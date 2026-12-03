"""
Contagem manual dos perfis de uso (Q18) e quanto cada algoritmo acertou: Gradient Boosting, Random Forest e K-means.

Regra manual (sem algoritmo): cada aluno recebe um nível pela média das suas 12 respostas da Q18
(1 = Nunca ... 5 = Sempre). RF e K-means criaram 4 perfis; os dois intermediários de cada um diferem
pelo tipo de uso, não pela intensidade, então entram juntos como "Moderado".
O K-means não salvou o perfil de cada aluno, então é refeito com os mesmos parâmetros do grupo
(k=4, dados padronizados, random_state=42), o que reproduz os números publicados.

Arquivos na mesma pasta do script: final_dataset.xlsx, dataset_com_perfis_gradient_boosting.csv, perfil_de_cada_estudante.xlsx
  python acerto_algoritmos.py
"""
import os
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# ---------------- Regra da contagem manual (ajuste aqui se o grupo definir outra) ----------------
LIMITE_BASICO, LIMITE_MODERADO = 2.0, 3.0

PASTA = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.join(PASTA, "final_dataset.xlsx")
ARQ_GB = os.path.join(PASTA, "dataset_com_perfis_gradient_boosting.csv")
ARQ_RF = os.path.join(PASTA, "perfil_de_cada_estudante.xlsx")

Q18 = [f"Q18{c}" for c in "abcdefghijkl"]
NIVEIS = ["Básico", "Moderado", "Super"]
# perfil de cada algoritmo -> nível usado na comparação
MAPA = {
    "Gradient Boosting": {"Usuário Básico / Esporádico": "Básico", "Usuário Moderado / Acadêmico": "Moderado", "Super Usuário Intensivo": "Super"},
    "Random Forest": {"Uso baixo e uniforme": "Básico", "Foco em resumos e geração de ideias": "Moderado",
                      "Uso moderado diversificado": "Moderado", "Super-usuário": "Super"},
    "K-means": {"Usuarios Esporadicos": "Básico", "Perfil Tecnico/Estudo": "Moderado", "Perfil Escrita/Ideacao": "Moderado", "Super-usuarios": "Super"},
}


def nivel_manual(X):
    return pd.cut(X.mean(axis=1), [0, LIMITE_BASICO, LIMITE_MODERADO, 5], labels=NIVEIS, include_lowest=True).astype(str)


def kmeans(X):
    lab = pd.Series(KMeans(n_clusters=4, random_state=42, n_init=10).fit_predict(StandardScaler().fit_transform(X)), index=X.index)
    ordem = X.mean(axis=1).groupby(lab).mean().sort_values(ascending=False).index.tolist()
    nomes = {ordem[0]: "Super-usuarios", ordem[3]: "Usuarios Esporadicos"}
    for c in ordem[1:3]:  # mesma regra de nomes do script do grupo
        nomes[c] = "Perfil Tecnico/Estudo" if X.loc[lab == c, "Q18f"].mean() >= X.loc[lab == c, "Q18j"].mean() else "Perfil Escrita/Ideacao"
    return lab.map(nomes)


# ---------------- Dados de cada algoritmo: (respostas Q18, perfil dado pelo algoritmo) ----------------
base = pd.read_excel(BASE)
X = base.loc[base[Q18].notna().all(axis=1), Q18].astype(float)
gb = pd.read_csv(ARQ_GB, low_memory=False)          # GB foi rodado com as mesmas respostas, em outra ordem de linhas
dados = {
    "Gradient Boosting": (gb[Q18].astype(float), gb["Perfil_GB"]),
    "Random Forest": (X, pd.read_excel(ARQ_RF, index_col=0)["Perfil"].reindex(X.index)),
    "K-means": (X, kmeans(X)),
}

# ---------------- Tabela única ----------------
manual = nivel_manual(X).value_counts()
linhas = {n: {"Nível": n, "Contagem manual": manual.get(n, 0)} for n in NIVEIS + ["Geral"]}
linhas["Geral"]["Contagem manual"] = len(X)
for nome, (Xa, perfil) in dados.items():
    nivel, man = perfil.map(MAPA[nome]), nivel_manual(Xa)
    acerto = nivel == man
    for n in NIVEIS:
        m = man == n
        linhas[n][f"{nome} - alunos"] = int((nivel == n).sum())
        linhas[n][f"{nome} - acerto (%)"] = round((acerto & m).sum() / m.sum() * 100, 1)
    linhas["Geral"][f"{nome} - alunos"] = len(Xa)
    linhas["Geral"][f"{nome} - acerto (%)"] = round(acerto.mean() * 100, 1)
tabela = pd.DataFrame(linhas.values())

print(f"Regra manual: média da Q18 <= {LIMITE_BASICO} Básico | <= {LIMITE_MODERADO} Moderado | > {LIMITE_MODERADO} Super")
print(f"Alunos com a Q18 completa: {len(X)}\n")
print(tabela.to_string(index=False))

saida = os.path.join(PASTA, "acerto_algoritmos.xlsx")
tabela.to_excel(saida, sheet_name="Acerto dos algoritmos", index=False)
print(f"\nTabela salva em: {saida}")
