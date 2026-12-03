"""
Analise do bloco Q18 do "Global ChatGPT Student Survey" com Random Forest.

Escopo: apenas as colunas Q18a ... Q18l, que correspondem a pergunta
"How often do you use ChatGPT for the following tasks?", respondida em escala
de 1 (nunca) a 5 (sempre) para doze tarefas. Nenhuma outra pergunta da base
entra nesta etapa.

Objetivo: descrever a estrutura interna do bloco e separar os respondentes em
segmentos de intensidade de uso, entre eles o grupo de "super usuarios".
O arquivo segmentos_q18.csv guarda o segmento de cada respondente junto com o
indice da linha original da planilha, o que permite cruzar esses segmentos, em
uma etapa seguinte, com pais, idade ou qualquer outra variavel da base.

Etapas:
  1. leitura do bloco, estatisticas descritivas, consistencia interna e
     correlacao entre os itens
  2. Random Forest nao supervisionado (dados reais contra dados embaralhados)
     para verificar se o bloco tem estrutura real de associacao
  3. segmentacao dos respondentes por k-means, com o numero de grupos
     escolhido pela silhueta
  4. Random Forest supervisionado sobre os segmentos, para medir o quanto os
     grupos sao recuperaveis a partir dos itens e quais itens mais os separam
  5. perfil de cada segmento e gravacao dos resultados
"""

import re
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

# ----------------------------------------------------------------------------
# Configuracao
# ----------------------------------------------------------------------------
ARQUIVO = "final_dataset.xlsx"
SEMENTE = 42
SUBAMOSTRA = 5000        # respondentes usados nos calculos mais pesados
K_MINIMO, K_MAXIMO = 2, 6

inicio = time.perf_counter()
rng = np.random.default_rng(SEMENTE)

# ----------------------------------------------------------------------------
# 1. Bloco Q18: descritivas, consistencia e correlacao
# ----------------------------------------------------------------------------
bruto = pd.read_excel(ARQUIVO)
itens = sorted(c for c in bruto.columns if re.fullmatch(r"Q18[a-z]*", str(c)))
q18 = bruto[itens].apply(pd.to_numeric, errors="coerce")

# Q18 - "How often do you use ChatGPT for the following tasks?"
# escala: 1 = nunca, 2 = raramente, 3 = as vezes, 4 = frequentemente, 5 = sempre
ROTULOS = {
    "Q18a": "escrita academica",
    "Q18b": "escrita profissional (e-mails)",
    "Q18c": "escrita criativa",
    "Q18d": "revisao de texto",
    "Q18e": "brainstorming",
    "Q18f": "traducao",
    "Q18g": "resumo de textos",
    "Q18h": "ajuda com calculos",
    "Q18i": "apoio ao estudo (provas)",
    "Q18j": "assistencia pessoal",
    "Q18k": "apoio a pesquisa",
    "Q18l": "ajuda com programacao",
}

print(f"Itens do bloco Q18 ({len(itens)}): {', '.join(itens)}")
print(f"Respostas na planilha: {len(q18)}")

q18 = q18.dropna()
n_itens = len(itens)
print(f"Respostas completas no bloco: {len(q18)}")

descritivas = pd.DataFrame({
    "tarefa": [ROTULOS.get(i, i) for i in itens],
    "media": q18.mean(),
    "desvio": q18.std(),
    "mediana": q18.median(),
})
print("\nFrequencia de uso por tarefa (1 = nunca ... 5 = sempre):")
print(descritivas.sort_values("media", ascending=False).round(2).to_string())
descritivas.to_csv("descritivas_q18.csv")

alfa = (n_itens / (n_itens - 1)) * (
    1 - q18.var(ddof=1).sum() / q18.sum(axis=1).var(ddof=1)
)
print(f"\nAlfa de Cronbach do bloco: {alfa:.3f}")

correlacoes = q18.corr()
correlacoes.to_csv("correlacoes_q18.csv")
print(f"Correlacao media entre itens: "
      f"{correlacoes.values[np.triu_indices(n_itens, 1)].mean():.3f}")

plt.figure(figsize=(7, 6))
plt.imshow(correlacoes, cmap="Blues", vmin=0, vmax=1)
plt.colorbar(label="correlacao de Pearson")
plt.xticks(range(n_itens), [ROTULOS.get(i, i) for i in itens], rotation=90)
plt.yticks(range(n_itens), [ROTULOS.get(i, i) for i in itens])
plt.title("Correlacao entre as tarefas do bloco Q18")
plt.tight_layout()
plt.savefig("correlacoes_q18.png", dpi=150)
plt.close()

escalador = StandardScaler().fit(q18)
X = escalador.transform(q18)

pca = PCA().fit(X)
print(f"\nVariancia explicada pelo primeiro componente: "
      f"{pca.explained_variance_ratio_[0]:.1%}; pelo segundo: "
      f"{pca.explained_variance_ratio_[1]:.1%}")
print("Uma primeira dimensao dominante indica que o bloco mede sobretudo uma "
      "intensidade geral de uso.")

cargas = pd.DataFrame(
    pca.components_[:2].T, index=itens, columns=["CP1", "CP2"]
)
cargas.insert(0, "tarefa", [ROTULOS.get(i, i) for i in itens])
print("\nCargas dos dois primeiros componentes:")
print(cargas.round(2).to_string())
cargas.to_csv("componentes_q18.csv")

# ----------------------------------------------------------------------------
# 2. Random Forest nao supervisionado: o bloco tem estrutura?
# ----------------------------------------------------------------------------
# A floresta e' treinada para distinguir as respostas reais de uma copia com
# cada item embaralhado de forma independente, o que destroi a associacao entre
# eles mas preserva a distribuicao de cada um. Se a floresta consegue separar
# os dois conjuntos, e' porque existe estrutura conjunta a ser explorada.

indices = rng.choice(len(q18), size=min(SUBAMOSTRA, len(q18)), replace=False)
amostra = q18.iloc[indices]

sintetico = amostra.apply(lambda coluna: rng.permutation(coluna.values))
X_ns = np.vstack([amostra.values, sintetico.values])
y_ns = np.r_[np.ones(len(amostra)), np.zeros(len(sintetico))]

floresta_ns = RandomForestClassifier(
    n_estimators=300,
    min_samples_leaf=10,
    oob_score=True,
    n_jobs=-1,
    random_state=SEMENTE,
)
floresta_ns.fit(X_ns, y_ns)
print(f"\nAcerto da floresta nao supervisionada (OOB): "
      f"{floresta_ns.oob_score_:.3f}")
print("Acima de 0,500 (o acaso) o bloco nao e' um conjunto de respostas "
      "independentes: os itens se sustentam mutuamente.")

# ----------------------------------------------------------------------------
# 3. Segmentacao dos respondentes
# ----------------------------------------------------------------------------
X_amostra = escalador.transform(amostra)

print("\nEscolha do numero de segmentos:")
melhor_k, melhor_silhueta = None, -1.0
for k in range(K_MINIMO, K_MAXIMO + 1):
    rotulos_k = KMeans(n_clusters=k, n_init=10, random_state=SEMENTE
                       ).fit_predict(X_amostra)
    s = silhouette_score(X_amostra, rotulos_k)
    print(f"  k = {k}: silhueta = {s:.3f}")
    if s > melhor_silhueta:
        melhor_k, melhor_silhueta = k, s

print(f"Numero de segmentos escolhido: {melhor_k} "
      f"(silhueta {melhor_silhueta:.3f})")

kmeans = KMeans(n_clusters=melhor_k, n_init=10, random_state=SEMENTE).fit(X)
rotulos = kmeans.labels_

# ----------------------------------------------------------------------------
# 4. Random Forest supervisionado: recuperacao e importancia dos itens
# ----------------------------------------------------------------------------
floresta_seg = RandomForestClassifier(
    n_estimators=500,
    min_samples_leaf=5,
    class_weight="balanced",
    oob_score=True,
    n_jobs=-1,
    random_state=SEMENTE,
)
floresta_seg.fit(q18.values, rotulos)
print(f"\nAcerto da floresta ao reproduzir os segmentos (OOB): "
      f"{floresta_seg.oob_score_:.3f}")
print("Valores altos indicam segmentos coerentes, definidos por regras simples "
      "sobre os proprios itens.")

importancias = (
    pd.Series(floresta_seg.feature_importances_, index=itens)
    .sort_values(ascending=False)
)
tabela_importancias = pd.DataFrame({
    "tarefa": [ROTULOS.get(i, i) for i in importancias.index],
    "importancia": importancias.values,
}, index=importancias.index)
print("\nImportancia de cada tarefa na separacao dos segmentos:")
print(tabela_importancias.round(4).to_string())
tabela_importancias.to_csv("importancias_itens_q18.csv")

plt.figure(figsize=(9, 5))
importancias.rename(ROTULOS).sort_values().plot(kind="barh", color="#4c72b0")
plt.xlabel("Importancia (reducao media de impureza)")
plt.title("Tarefas que mais separam os segmentos de uso")
plt.tight_layout()
plt.savefig("importancias_itens_q18.png", dpi=150)
plt.close()

# ----------------------------------------------------------------------------
# 5. Perfil dos segmentos
# ----------------------------------------------------------------------------
resultado = q18.copy()
resultado["escore_q18"] = q18.mean(axis=1)
resultado["segmento_id"] = rotulos

perfil = resultado.groupby("segmento_id")[itens + ["escore_q18"]].mean()
ordem = perfil["escore_q18"].sort_values(ascending=False).index

if melhor_k == 2:
    nomes = ["super usuarios", "uso reservado"]
elif melhor_k == 3:
    nomes = ["super usuarios", "uso intermediario", "uso reservado"]
else:
    nomes = [f"nivel {i + 1}" for i in range(melhor_k)]
mapa_nomes = dict(zip(ordem, nomes))

resultado["segmento"] = resultado["segmento_id"].map(mapa_nomes)

perfil = perfil.loc[ordem].rename(index=mapa_nomes).round(2)
perfil["participacao"] = (
    resultado["segmento"].value_counts(normalize=True).round(3)
)
print("\nPerfil medio de cada segmento (do mais ao menos intenso):")
print(perfil.to_string())
perfil.to_csv("perfil_segmentos_q18.csv")

plt.figure(figsize=(9, 5))
for nome in perfil.index:
    plt.plot(range(n_itens), perfil.loc[nome, itens].values, marker="o",
             label=f"{nome} ({perfil.loc[nome, 'participacao']:.0%})")
plt.xticks(range(n_itens), [ROTULOS.get(i, i) for i in itens],
           rotation=45, ha="right")
plt.ylim(1, 5)
plt.ylabel("frequencia media de uso (1 = nunca, 5 = sempre)")
plt.title("Frequencia de uso por tarefa em cada segmento")
plt.legend()
plt.tight_layout()
plt.savefig("perfil_segmentos_q18.png", dpi=150)
plt.close()

# O indice da linha original permite juntar estes segmentos, depois, com pais,
# idade e demais variaveis da planilha completa.
saida = resultado[["escore_q18", "segmento"]].copy()
saida.insert(0, "linha_original", resultado.index)
saida.to_csv("segmentos_q18.csv", index=False)
print("\nArquivo segmentos_q18.csv gravado. Para cruzar com outras variaveis:")
print("  base = pd.read_excel(ARQUIVO)")
print("  seg = pd.read_csv('segmentos_q18.csv').set_index('linha_original')")
print("  base.join(seg).groupby('segmento')['Q1'].value_counts(normalize=True)")

# ----------------------------------------------------------------------------
# Tempo de execucao
# ----------------------------------------------------------------------------
duracao = time.perf_counter() - inicio
print(f"\nTempo total de execucao: {duracao:.2f} segundos "
      f"({duracao / 60:.2f} minutos).")
