import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import os

OUTPUT = os.path.dirname(os.path.abspath(__file__))  # pasta deste script
DATASET = os.path.join(OUTPUT, '..', '..', '..', 'dados', 'final_dataset.xlsx')

df = pd.read_excel(DATASET, sheet_name="final dataset")

COLS_Q18 = [f"Q18{c}" for c in "abcdefghijkl"]
X18 = df[COLS_Q18].apply(pd.to_numeric, errors='coerce').dropna()

scaler = StandardScaler()
Xs = scaler.fit_transform(X18)

k_escolhido = 4
kmeans = KMeans(n_clusters=k_escolhido, random_state=42, n_init=10)
cluster_labels = kmeans.fit_predict(Xs)

# Nomeia clusters pela intensidade geral (igual ao script principal)
medias_gerais = pd.Series(
    [X18.values[cluster_labels == c].mean() for c in range(k_escolhido)],
    index=range(k_escolhido)
).sort_values(ascending=False)

overall_intensity = medias_gerais

cluster_names = {}
ordered = overall_intensity.index.tolist()
cluster_names[ordered[0]] = "Super-usuarios"
cluster_names[ordered[3]] = "Usuarios esporadicos"
for c in ordered[1:3]:
    mf = X18.values[cluster_labels == c, COLS_Q18.index('Q18f')].mean()
    mj = X18.values[cluster_labels == c, COLS_Q18.index('Q18j')].mean()
    if mf >= mj:
        cluster_names[c] = "Perfil tecnico/de estudo"
    else:
        cluster_names[c] = "Perfil de escrita/ideacao"

# --- ACRESCIMO: grava o perfil de cada aluno desta execucao (nada mais foi alterado) ---
saida = df.loc[X18.index, ['Q1', 'Q2', 'Q3']].copy()
saida.insert(0, 'linha_excel', X18.index + 2)
saida['cluster_id'] = cluster_labels
saida['Perfil_KMeans_script'] = [cluster_names[c] for c in cluster_labels]
saida.to_excel(os.path.join(OUTPUT, 'kmeans_perfil_por_aluno.xlsx'), index=False)
print(saida['Perfil_KMeans_script'].value_counts())
print(pd.DataFrame(X18.values, columns=COLS_Q18).groupby(cluster_labels).mean().round(2).assign(nome=[cluster_names[c] for c in range(4)]).to_string())
# PCA
pca = PCA(n_components=2, random_state=42)
coords = pca.fit_transform(Xs)
var_exp = pca.explained_variance_ratio_ * 100

# Amostra 3000 pontos
rng = np.random.default_rng(42)
sample_idx = rng.choice(len(coords), size=min(3000, len(coords)), replace=False)

palette = sns.color_palette("colorblind", k_escolhido)

fig, ax = plt.subplots(figsize=(8, 6))
for i, c in enumerate(overall_intensity.index):
    mask = (cluster_labels[sample_idx] == c)
    ax.scatter(coords[sample_idx][mask, 0], coords[sample_idx][mask, 1],
               s=8, alpha=0.5, color=palette[i], label=cluster_names[c],
               rasterized=True)

ax.set_xlabel("PC1 ({:.1f}% da variancia)".format(var_exp[0]))
ax.set_ylabel("PC2 ({:.1f}% da variancia)".format(var_exp[1]))
ax.set_title("Clusters K-means (k=4) - Projecao PCA 2D\nQ18a a Q18l")
ax.legend(markerscale=2, fontsize=8, loc="best")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT, 'classificacao_pca_colorblind.png'), dpi=150, bbox_inches='tight')
plt.close()
print("classificacao_pca_colorblind.png salvo")
