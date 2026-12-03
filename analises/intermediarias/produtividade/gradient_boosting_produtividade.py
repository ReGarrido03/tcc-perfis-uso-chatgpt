"""
================================================================================
 TRABALHO: Impacto do uso do ChatGPT na autopercepcao de produtividade dos alunos
 ALGORITMO: Gradient Boosting
 BASE: Global ChatGPT Student Survey (final dataset.xlsx)
================================================================================

O QUE ESTE SCRIPT FAZ (na ordem):
  1. Carrega a planilha do questionario.
  2. Monta a VARIAVEL-ALVO (y): um indice de "autopercepcao de produtividade"
     construido a partir de 7 perguntas do questionario, depois transformado em
     3 classes -> baixa / media / alta.
  3. Monta as VARIAVEIS EXPLICATIVAS (X): todas as demais perguntas, exceto as
     que fazem parte do proprio alvo (senao o modelo "cola" na resposta).
  4. Treina um Gradient Boosting e avalia em dados que ele nunca viu (teste).
  5. Gera as saidas do trabalho:
       - matriz de confusao (NxN)  -> acertos e erros por classe
       - matriz de correlacao (NxN) -> relacao entre todas as variaveis
       - ranking de importancia das variaveis (o resultado principal!)

COMO RODAR:
    pip install pandas numpy scikit-learn matplotlib openpyxl
    python gradient_boosting_produtividade.py
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")            # nao precisa de janela grafica
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             classification_report, confusion_matrix)
from sklearn.utils.class_weight import compute_sample_weight

# =============================================================================
# 1. CONFIGURACAO
# =============================================================================

ARQUIVO_EXCEL = "../random forest/final dataset.xlsx"
PASTA_SAIDA = "resultados"

# --- As 7 perguntas que formam a autopercepcao de produtividade ---------------
# (todas na escala 1 = discordo totalmente ... 5 = concordo totalmente)
# Identicas as usadas no Random Forest para garantir comparabilidade
ITENS_ALVO = {
    "Q26e": "ChatGPT pode aumentar minha eficiencia de estudo",
    "Q26g": "ChatGPT pode facilitar a conclusao dos meus estudos",
    "Q26i": "ChatGPT pode melhorar minha capacidade de cumprir prazos",
    "Q26j": "ChatGPT pode melhorar a qualidade dos meus trabalhos",
    "Q27a": "ChatGPT pode melhorar minha preparacao para provas",
    "Q27b": "ChatGPT pode melhorar minhas notas",
    "Q27c": "ChatGPT pode facilitar atividades fora da sala de aula",
}

# Colunas que NAO entram como variavel explicativa:
#  - texto livre / identificacao (nao sao numericas e nao ajudam o modelo)
#  - todo o bloco Q26 e Q27, porque o alvo saiu de la (evita vazamento de dados)
COLUNAS_TEXTO = ["Q1", "Q4", "Q5", "Q13f_text"]

MINIMO_ITENS_RESPONDIDOS = 5   # o aluno precisa ter respondido ao menos 5 dos 7
SEMENTE = 42                   # deixa o resultado reproduzivel

# --- Parametros do modelo -----------------------------------------------------
N_ESTIMATORS    = 300   # numero de arvores (etapas de boosting)
LEARNING_RATE   = 0.1   # tamanho do passo a cada correcao
MAX_DEPTH       = 4     # profundidade maxima de cada arvore
SUBSAMPLE       = 0.8   # fracao dos dados usada em cada etapa (adiciona variacao)
MIN_SAMPLES_LEAF = 3    # evita folhas com poucos alunos (overfitting)
FOLDS_VALIDACAO = 3     # 0 = pula a validacao cruzada (mais rapido)
REPETICOES_PERMUTACAO = 3
AMOSTRA_PERMUTACAO    = 2500


# =============================================================================
# 2. CARREGAR OS DADOS
# =============================================================================

def carregar_dados(caminho):
    print(f"[1/6] Lendo a planilha: {caminho}")
    df = pd.read_excel(caminho)
    print(f"      -> {df.shape[0]} respostas e {df.shape[1]} colunas")
    return df


# =============================================================================
# 3. MONTAR A VARIAVEL-ALVO (y)
# =============================================================================

def construir_alvo(df):
    """
    Junta as 7 perguntas em um unico indice (a media das respostas) e depois
    transforma esse indice em 3 classes, que e o que o Gradient Boosting vai prever.

    Faixas usadas (identicas ao Random Forest para comparabilidade):
        media  < 3.0  -> baixa  (o aluno nao percebe ganho de produtividade)
        3.0 a 3.99    -> media
        media >= 4.0  -> alta   (o aluno percebe ganho claro)
    """
    print("[2/6] Montando a variavel-alvo (autopercepcao de produtividade)")

    itens = df[list(ITENS_ALVO.keys())].apply(pd.to_numeric, errors="coerce")

    # so mantem quem respondeu a maior parte do bloco
    respondidas = itens.notna().sum(axis=1)
    valido = respondidas >= MINIMO_ITENS_RESPONDIDOS

    indice = itens.mean(axis=1)
    classes = pd.cut(indice, bins=[0, 2.999, 3.999, 5.001],
                     labels=["baixa", "media", "alta"])

    df = df.loc[valido].copy()
    df["indice_produtividade"] = indice.loc[valido]
    df["produtividade_classe"] = classes.loc[valido]
    df = df.dropna(subset=["produtividade_classe"])

    alfa = alfa_de_cronbach(itens.loc[df.index])

    print(f"      -> {len(df)} respostas validas")
    print(f"      -> alfa de Cronbach do indice: {alfa:.3f}")
    print("      -> distribuicao das classes:")
    for classe, qtd in df["produtividade_classe"].value_counts().items():
        print(f"         {classe:<6} {qtd:>6}  ({qtd / len(df):.1%})")
    return df


def alfa_de_cronbach(itens):
    itens = itens.dropna()
    k = itens.shape[1]
    var_itens = itens.var(axis=0, ddof=1).sum()
    var_total = itens.sum(axis=1).var(ddof=1)
    return (k / (k - 1)) * (1 - var_itens / var_total)


# =============================================================================
# 4. MONTAR AS VARIAVEIS EXPLICATIVAS (X)
# =============================================================================

def preparar_features(df):
    print("[3/6] Preparando as variaveis explicativas")

    remover = set(COLUNAS_TEXTO)
    remover |= {c for c in df.columns if c.startswith("Q26") or c.startswith("Q27")}
    remover |= {"indice_produtividade", "produtividade_classe"}

    X = df.drop(columns=[c for c in remover if c in df.columns])

    # 'source' = idioma/versao do questionario. E texto, entao vira colunas 0/1.
    if "source" in X.columns:
        X = pd.get_dummies(X, columns=["source"], prefix="idioma")

    # tudo o mais e codigo numerico (1,2,3...) do questionario
    X = X.apply(pd.to_numeric, errors="coerce").astype(float)

    # Gradient Boosting do sklearn nao aceita valores faltantes -> preenche com a
    # mediana da coluna (a resposta "tipica" daquela pergunta)
    imputador = SimpleImputer(strategy="median")
    X = pd.DataFrame(imputador.fit_transform(X), columns=X.columns, index=X.index)

    y = df["produtividade_classe"].astype(str)
    print(f"      -> {X.shape[1]} variaveis explicativas")
    return X, y


# =============================================================================
# 5. TREINAR E AVALIAR O GRADIENT BOOSTING
# =============================================================================

def treinar_e_avaliar(X, y):
    print("[4/6] Treinando o Gradient Boosting")

    X_treino, X_teste, y_treino, y_teste = train_test_split(
        X, y, test_size=0.25, random_state=SEMENTE, stratify=y)

    # Gradient Boosting nao tem class_weight -> usa sample_weight equivalente
    pesos = compute_sample_weight("balanced", y_treino)

    modelo = GradientBoostingClassifier(
        n_estimators=N_ESTIMATORS,      # numero de etapas de correcao
        learning_rate=LEARNING_RATE,    # tamanho do passo a cada correcao
        max_depth=MAX_DEPTH,            # profundidade de cada arvore
        subsample=SUBSAMPLE,            # fracao dos dados por etapa
        min_samples_leaf=MIN_SAMPLES_LEAF,
        random_state=SEMENTE,
    )
    modelo.fit(X_treino, y_treino, sample_weight=pesos)

    y_prev = modelo.predict(X_teste)
    print("[5/6] Avaliando o modelo no conjunto de teste")
    print(f"      -> acuracia............: {accuracy_score(y_teste, y_prev):.3f}")
    print(f"      -> acuracia balanceada.: {balanced_accuracy_score(y_teste, y_prev):.3f}")

    if FOLDS_VALIDACAO:
        cv = cross_val_score(modelo, X, y,
                             cv=StratifiedKFold(FOLDS_VALIDACAO, shuffle=True,
                                                random_state=SEMENTE),
                             scoring="balanced_accuracy")
        print(f"      -> validacao cruzada {FOLDS_VALIDACAO}x: "
              f"{cv.mean():.3f} (+/- {cv.std():.3f})")

    print("\n--- Relatorio por classe ---")
    print(classification_report(y_teste, y_prev, digits=3))

    return modelo, X_teste, y_teste, y_prev


# =============================================================================
# 6. AS MATRIZES NxN E O RANKING DE IMPORTANCIA
# =============================================================================

def matriz_de_confusao(y_teste, y_prev, pasta):
    """Matriz NxN: linhas = classe real, colunas = classe prevista."""
    rotulos = ["baixa", "media", "alta"]
    mc = confusion_matrix(y_teste, y_prev, labels=rotulos)
    mc_df = pd.DataFrame(mc, index=[f"real: {r}" for r in rotulos],
                         columns=[f"previsto: {r}" for r in rotulos])
    print("--- Matriz de confusao ---")
    print(mc_df, "\n")

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(mc, cmap="Blues")
    ax.set_xticks(range(3), rotulos)
    ax.set_yticks(range(3), rotulos)
    ax.set_xlabel("Previsto pelo modelo")
    ax.set_ylabel("Classe real")
    ax.set_title("Matriz de confusao - Gradient Boosting")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, mc[i, j], ha="center", va="center",
                    color="white" if mc[i, j] > mc.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(os.path.join(pasta, "matriz_confusao.png"), dpi=150)
    plt.close(fig)
    return mc_df


def matriz_de_correlacao(df, pasta):
    """Matriz NxN de correlacao de Pearson entre todas as perguntas numericas."""
    numerico = df.apply(pd.to_numeric, errors="coerce")
    numerico = numerico.loc[:, numerico.notna().sum() > 0]
    corr = numerico.corr(method="pearson").round(4)

    ranking = (corr["indice_produtividade"]
               .drop(labels=["indice_produtividade"] + list(ITENS_ALVO),
                     errors="ignore")
               .sort_values(ascending=False))
    print("--- Perguntas mais correlacionadas com a produtividade percebida ---")
    print(ranking.head(10).round(3).to_string(), "\n")
    return corr, ranking


def importancia_das_variaveis(modelo, X_teste, y_teste, pasta):
    print("[6/6] Calculando a importancia das variaveis")

    mdi = pd.Series(modelo.feature_importances_,
                    index=X_teste.columns).sort_values(ascending=False)

    # permutacao: embaralha uma coluna por vez e mede o quanto o modelo piora.
    # E mais confiavel que a importancia interna (MDI).
    amostra = min(AMOSTRA_PERMUTACAO, len(X_teste))
    Xa = X_teste.sample(amostra, random_state=SEMENTE)
    ya = y_teste.loc[Xa.index]
    perm = permutation_importance(modelo, Xa, ya,
                                  n_repeats=REPETICOES_PERMUTACAO,
                                  random_state=SEMENTE,
                                  scoring="balanced_accuracy")
    perm_s = pd.Series(perm.importances_mean,
                       index=X_teste.columns).sort_values(ascending=False)

    tabela = pd.DataFrame({"importancia_mdi": mdi,
                           "importancia_permutacao": perm_s}).sort_values(
                               "importancia_permutacao", ascending=False)
    print("--- Top 15 variaveis mais importantes ---")
    print(tabela.head(15).round(4).to_string(), "\n")

    top = perm_s.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(top.index, top.values, color="#2e6f95")
    ax.set_xlabel("Queda na acuracia balanceada ao embaralhar a variavel")
    ax.set_title("Top 15 variaveis - Gradient Boosting")
    fig.tight_layout()
    fig.savefig(os.path.join(pasta, "importancia_variaveis.png"), dpi=150)
    plt.close(fig)
    return tabela


# =============================================================================
# PROGRAMA PRINCIPAL
# =============================================================================

def main():
    os.makedirs(PASTA_SAIDA, exist_ok=True)

    df = carregar_dados(ARQUIVO_EXCEL)
    df = construir_alvo(df)
    X, y = preparar_features(df)
    modelo, X_teste, y_teste, y_prev = treinar_e_avaliar(X, y)

    mc_df = matriz_de_confusao(y_teste, y_prev, PASTA_SAIDA)
    corr, ranking = matriz_de_correlacao(
        df.drop(columns=COLUNAS_TEXTO + ["source"], errors="ignore"), PASTA_SAIDA)
    tabela_imp = importancia_das_variaveis(modelo, X_teste, y_teste, PASTA_SAIDA)

    saida = os.path.join(PASTA_SAIDA, "resultados_gradient_boosting.xlsx")
    with pd.ExcelWriter(saida, engine="openpyxl") as writer:
        tabela_imp.to_excel(writer, sheet_name="Importancia das variaveis")
        mc_df.to_excel(writer, sheet_name="Matriz de confusao")
        ranking.to_frame("correlacao_com_produtividade").to_excel(
            writer, sheet_name="Correlacao com o alvo")
        corr.to_excel(writer, sheet_name="Matriz de correlacao NxN")
        df["produtividade_classe"].value_counts().to_frame("qtd").to_excel(
            writer, sheet_name="Distribuicao do alvo")

    print(f"Pronto! Arquivos gerados na pasta '{PASTA_SAIDA}':")
    print("  - resultados_gradient_boosting.xlsx")
    print("  - matriz_confusao.png")
    print("  - importancia_variaveis.png")


if __name__ == "__main__":
    main()
