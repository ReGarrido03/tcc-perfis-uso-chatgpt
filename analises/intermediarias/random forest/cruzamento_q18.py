"""
Cruzamento dos segmentos de uso do Q18 com as variaveis de perfil.

Entrada: final_dataset.xlsx e segmentos_q18.csv (gerado por analise_q18.py).

Variaveis cruzadas:
  Q1   pais de cidadania
  Q2   genero
  Q3   idade
  Q6   instituicao publica ou privada
  Q13  quais chatbots de IA ja usou (a..f, multipla escolha)
  Q36  area onde mora
  Q37  recebe assistencia financeira
  Q38  trabalha
  Q39  status economico autodeclarado

Para cada variavel sao reportados a distribuicao dos segmentos, o teste
qui-quadrado de independencia e o V de Cramer, que mede a forca da associacao
independentemente do tamanho da amostra (com 19 mil respostas quase tudo fica
significativo, entao o V e' o que separa achado real de ruido).

No fim, um Random Forest tenta prever o segmento a partir de todas essas
variaveis juntas. A importancia de cada variavel e' medida por permutacao em
bloco: as colunas de uma mesma pergunta sao embaralhadas juntas e mede-se a
queda de acerto. Isso evita o vies da importancia por impureza, que premiaria
o pais so por ele ter 155 categorias.
"""

import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

ARQUIVO, SEGMENTOS = "final_dataset.xlsx", "segmentos_q18.csv"
SEMENTE, MIN_PAIS, REPETICOES = 42, 150, 10

inicio = time.perf_counter()
rng = np.random.default_rng(SEMENTE)

# ---------------------------------------------------------------------------
# 1. Juncao dos segmentos com a base completa
# ---------------------------------------------------------------------------
base = pd.read_excel(ARQUIVO)
seg = pd.read_csv(SEGMENTOS).set_index("linha_original")
df = base.join(seg, how="inner").copy()
print(f"Respondentes com segmento definido: {len(df)}")

ALVO = "super usuarios"
df["super"] = (df["segmento"] == ALVO).astype(int)
taxa_geral = df["super"].mean()
print(f"Proporcao geral de super usuarios: {taxa_geral:.1%}")

# Rotulos das alternativas, conforme o questionario.
CATEGORIAS = {
    "Q2":  ("Genero", {1: "masculino", 2: "feminino", 3: "outro",
                       4: "prefere nao dizer"}),
    "Q6":  ("Instituicao", {1: "publica", 2: "privada"}),
    "Q36": ("Area onde mora", {1: "urbana", 2: "suburbana", 3: "rural"}),
    "Q37": ("Assistencia financeira", {1: "recebe", 2: "nao recebe"}),
    "Q38": ("Trabalha", {1: "sim, tempo integral", 2: "sim, meio periodo",
                         3: "nao"}),
    "Q39": ("Status economico", {1: "muito abaixo da media",
                                 2: "abaixo da media", 3: "na media",
                                 4: "acima da media",
                                 5: "muito acima da media"}),
}
FERRAMENTAS = {"Q13a": "ChatGPT", "Q13b": "Microsoft Copilot",
               "Q13c": "Google Gemini", "Q13d": "Perplexity AI",
               "Q13e": "Claude AI", "Q13f": "outra"}


def cramer_v(tabela):
    """V de Cramer a partir de uma tabela de contingencia."""
    qui, p, _, _ = stats.chi2_contingency(tabela)
    n = tabela.values.sum()
    return qui, p, np.sqrt(qui / (n * (min(tabela.shape) - 1)))


resumo = []


def cruzar(coluna, titulo, rotulos=None, ordenar_por_taxa=False, minimo=0):
    """Cruza uma variavel categorica com o segmento e imprime a tabela."""
    dados = df[[coluna, "super", "escore_q18"]].dropna(subset=[coluna]).copy()
    if rotulos:
        dados[coluna] = dados[coluna].map(rotulos).fillna("nao informado")
    contagem = dados[coluna].value_counts()
    dados = dados[dados[coluna].isin(contagem[contagem >= minimo].index)]

    tabela = pd.DataFrame({
        "n": dados.groupby(coluna)["super"].size(),
        "super usuarios": dados.groupby(coluna)["super"].mean(),
        "escore medio": dados.groupby(coluna)["escore_q18"].mean(),
    })
    tabela = (tabela.sort_values("super usuarios", ascending=False)
              if ordenar_por_taxa else tabela)

    contingencia = pd.crosstab(dados[coluna], dados["super"])
    qui, p, v = cramer_v(contingencia)

    print(f"\n{titulo} (n = {len(dados)})")
    print(tabela.assign(**{"super usuarios": (tabela["super usuarios"] * 100).round(1)})
          .round(2).to_string())
    print(f"qui-quadrado = {qui:.1f}, p = {p:.3g}, V de Cramer = {v:.3f}")
    resumo.append({"variavel": titulo, "n": len(dados), "p": p, "V de Cramer": v})
    return tabela


# ---------------------------------------------------------------------------
# 2. Variaveis categoricas
# ---------------------------------------------------------------------------
print("\n" + "=" * 72)
print("CRUZAMENTOS INDIVIDUAIS")
print("=" * 72)

for coluna, (titulo, rotulos) in CATEGORIAS.items():
    cruzar(coluna, f"{titulo} ({coluna})", rotulos)

# ---------------------------------------------------------------------------
# 3. Idade (Q3): variavel continua
# ---------------------------------------------------------------------------
idade = pd.to_numeric(df["Q3"], errors="coerce")
valido = idade.notna() & idade.between(18, 100)
rho, p_rho = stats.spearmanr(idade[valido], df.loc[valido, "escore_q18"])
print(f"\nIdade (Q3): correlacao de Spearman com o escore de uso = {rho:.3f} "
      f"(p = {p_rho:.3g})")

df["faixa_etaria"] = pd.cut(idade, [17, 20, 22, 25, 30, 100],
                            labels=["18-20", "21-22", "23-25", "26-30", "31+"])
cruzar("faixa_etaria", "Faixa etaria (Q3)")

# ---------------------------------------------------------------------------
# 4. Q13: chatbots ja utilizados (multipla escolha)
# ---------------------------------------------------------------------------
print("\nChatbots ja utilizados (Q13)")
print("A base so inclui quem usa ChatGPT, entao Q13a e' quase constante; o que "
      "informa aqui e' o uso das demais ferramentas.")
linhas = []
for coluna, nome in FERRAMENTAS.items():
    usa = df[coluna].fillna(0) == 1
    linhas.append({
        "ferramenta": nome, "n usa": int(usa.sum()), "usa (%)": usa.mean() * 100,
        "super usuarios entre quem usa (%)": df.loc[usa, "super"].mean() * 100,
        "super usuarios entre quem nao usa (%)": df.loc[~usa, "super"].mean() * 100,
    })
tabela_ia = pd.DataFrame(linhas).set_index("ferramenta").sort_values(
    "super usuarios entre quem usa (%)", ascending=False)
print(tabela_ia.round(1).to_string())
tabela_ia.to_csv("cruzamento_ferramentas.csv")

df["n_ferramentas"] = df[list(FERRAMENTAS)].fillna(0).sum(axis=1)
cruzar("n_ferramentas", "Quantidade de chatbots utilizados (Q13)")

# ---------------------------------------------------------------------------
# 5. Pais (Q1)
# ---------------------------------------------------------------------------
print("\n" + "=" * 72)
print(f"PAISES (Q1) - apenas os com pelo menos {MIN_PAIS} respondentes")
print("=" * 72)
paises = cruzar("Q1", "Pais de cidadania (Q1)", ordenar_por_taxa=True,
                minimo=MIN_PAIS)

# A coleta foi por conveniencia: em varios paises a amostra vem de uma unica
# universidade. A coluna abaixo mostra a fatia do pais concentrada na
# instituicao mais frequente; valores altos pedem cautela na leitura.
concentracao = (df.dropna(subset=["Q1", "Q5"]).groupby("Q1")["Q5"]
                .agg(lambda s: s.value_counts(normalize=True).iloc[0]))
paises["maior instituicao (%)"] = (concentracao * 100).round(1)
print("\nConcentracao da amostra na instituicao mais frequente de cada pais:")
print(paises["maior instituicao (%)"].sort_values(ascending=False)
      .head(8).to_string())
print("Acima de 50% a amostra do pais e' praticamente de uma unica "
      "universidade, e nao representa o pais.")
paises.to_csv("cruzamento_paises.csv")

plt.figure(figsize=(9, max(5, 0.25 * len(paises))))
(paises["super usuarios"] * 100).sort_values().plot(kind="barh", color="#4c72b0")
plt.axvline(taxa_geral * 100, color="#c44e52", linestyle="--",
            label=f"media geral ({taxa_geral:.0%})")
plt.xlabel("super usuarios (%)")
plt.title(f"Super usuarios por pais (paises com n >= {MIN_PAIS})")
plt.legend(); plt.tight_layout()
plt.savefig("super_usuarios_por_pais.png", dpi=150); plt.close()

# ---------------------------------------------------------------------------
# 6. Random Forest com todas as variaveis de perfil
# ---------------------------------------------------------------------------
print("\n" + "=" * 72)
print("RANDOM FOREST: PREVER O SEGMENTO A PARTIR DO PERFIL")
print("=" * 72)

modelo_df = df.copy()
modelo_df["Q3"] = idade.where(valido)

# Paises pouco frequentes sao agrupados para nao gerar centenas de colunas.
frequentes = modelo_df["Q1"].value_counts()
modelo_df["Q1"] = modelo_df["Q1"].where(
    modelo_df["Q1"].isin(frequentes[frequentes >= MIN_PAIS].index), "outros")

blocos, partes = {}, []
for coluna, (titulo, _) in CATEGORIAS.items():
    dummies = pd.get_dummies(modelo_df[coluna].astype("category"),
                             prefix=coluna, dummy_na=True)
    blocos[titulo] = list(dummies.columns); partes.append(dummies)

dummies_pais = pd.get_dummies(modelo_df["Q1"].astype("category"),
                              prefix="Q1", dummy_na=True)
blocos["Pais (Q1)"] = list(dummies_pais.columns); partes.append(dummies_pais)

ferramentas = modelo_df[list(FERRAMENTAS)].fillna(0)
blocos["Chatbots usados (Q13)"] = list(ferramentas.columns)
partes.append(ferramentas)

idade_col = modelo_df[["Q3"]].fillna(idade.median())
blocos["Idade (Q3)"] = ["Q3"]; partes.append(idade_col)

X = pd.concat(partes, axis=1).astype(float)
y = modelo_df["super"]

X_treino, X_teste, y_treino, y_teste = train_test_split(
    X, y, test_size=0.25, random_state=SEMENTE, stratify=y)

floresta = RandomForestClassifier(n_estimators=400, min_samples_leaf=5,
                                  class_weight="balanced", n_jobs=-1,
                                  random_state=SEMENTE).fit(X_treino, y_treino)

acerto = floresta.score(X_teste, y_teste)
base_acerto = max(taxa_geral, 1 - taxa_geral)
print(f"Acerto no conjunto de teste: {acerto:.3f} "
      f"(chute na classe maior: {base_acerto:.3f})")
print("A diferenca entre os dois e' o quanto o perfil sociodemografico "
      "realmente explica o uso do ChatGPT.")

# Importancia por permutacao em bloco: embaralha juntas as colunas de uma
# mesma pergunta e mede a queda de acerto.
perdas = {}
for nome, colunas in blocos.items():
    quedas = []
    for _ in range(REPETICOES):
        X_emb = X_teste.copy()
        ordem = rng.permutation(len(X_emb))
        X_emb[colunas] = X_emb[colunas].values[ordem]
        quedas.append(acerto - floresta.score(X_emb, y_teste))
    perdas[nome] = np.mean(quedas)

importancias = pd.Series(perdas).sort_values(ascending=False)
print("\nImportancia de cada variavel (queda de acerto ao embaralha-la):")
print(importancias.round(4).to_string())
importancias.to_csv("importancias_perfil.csv", header=["queda_de_acerto"])

plt.figure(figsize=(8, 5))
importancias.sort_values().plot(kind="barh", color="#4c72b0")
plt.xlabel("queda de acerto ao embaralhar a variavel")
plt.title("O que mais explica ser super usuario do ChatGPT")
plt.tight_layout(); plt.savefig("importancias_perfil.png", dpi=150); plt.close()

# ---------------------------------------------------------------------------
# 7. Resumo das associacoes
# ---------------------------------------------------------------------------
print("\n" + "=" * 72)
print("RESUMO: FORCA DA ASSOCIACAO DE CADA VARIAVEL COM O SEGMENTO")
print("=" * 72)
tabela_resumo = (pd.DataFrame(resumo).set_index("variavel")
                 .sort_values("V de Cramer", ascending=False))
print(tabela_resumo.round(4).to_string())
tabela_resumo.to_csv("resumo_associacoes.csv")
print("\nReferencia usual para o V de Cramer: 0,10 fraco; 0,20 moderado; "
      "0,30 forte.")

duracao = time.perf_counter() - inicio
print(f"\nTempo total de execucao: {duracao:.2f} segundos "
      f"({duracao / 60:.2f} minutos).")
