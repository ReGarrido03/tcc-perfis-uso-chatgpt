import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

# ─── Configurações ───────────────────────────────────────────────────────────
ARQUIVO_EXCEL = "../random forest/final dataset.xlsx"
PASTA_RESULTADOS = "resultados"
os.makedirs(PASTA_RESULTADOS, exist_ok=True)

COLS_Q18 = [f"Q18{c}" for c in "abcdefghijkl"]

LABELS_Q18 = {
    "Q18a": "Escrita acadêmica",
    "Q18b": "Escrita profissional",
    "Q18c": "Escrita criativa",
    "Q18d": "Revisão de texto",
    "Q18e": "Brainstorming",
    "Q18f": "Tradução",
    "Q18g": "Resumo de textos",
    "Q18h": "Auxílio em cálculos",
    "Q18i": "Suporte para estudos",
    "Q18j": "Assistência pessoal",
    "Q18k": "Pesquisa acadêmica",
    "Q18l": "Auxílio em programação",
}

NOMES_PERFIS = {
    0: "A definir",  # nomes serão ajustados após ver os centróides
}

K_FINAL = 4

# ─── 1. Carregamento e preparação dos dados ───────────────────────────────────
print("Carregando dataset...")
try:
    df = pd.read_excel(ARQUIVO_EXCEL)
except Exception:
    df = pd.read_excel(ARQUIVO_EXCEL, sheet_name="final dataset")

print(f"Dataset carregado: {df.shape[0]} linhas x {df.shape[1]} colunas")

# Seleciona apenas Q18 e remove linhas com NaN nesse bloco
df18 = df[COLS_Q18].dropna()
print(f"Respondentes com Q18 completo: {len(df18)}")

# Padronização
scaler = StandardScaler()
X = scaler.fit_transform(df18)

# ─── 2. Escolha do k: cotovelo + silhueta ────────────────────────────────────
print("Calculando inércia e silhueta para k=2 a 8...")
inertias = []
silhouettes = []
ks = range(2, 9)

for k in ks:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X)
    inertias.append(km.inertia_)
    silhouettes.append(silhouette_score(X, labels, sample_size=5000, random_state=42))

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].plot(list(ks), inertias, marker='o', color='steelblue', linewidth=2)
axes[0].axvline(x=K_FINAL, color='red', linestyle='--', alpha=0.7, label=f'k={K_FINAL} escolhido')
axes[0].set_title("Método do Cotovelo", fontsize=13)
axes[0].set_xlabel("Número de clusters (k)")
axes[0].set_ylabel("Inércia")
axes[0].legend()
axes[0].grid(alpha=0.3)

axes[1].plot(list(ks), silhouettes, marker='s', color='darkorange', linewidth=2)
axes[1].axvline(x=K_FINAL, color='red', linestyle='--', alpha=0.7, label=f'k={K_FINAL} escolhido')
axes[1].set_title("Índice de Silhueta", fontsize=13)
axes[1].set_xlabel("Número de clusters (k)")
axes[1].set_ylabel("Silhueta média")
axes[1].legend()
axes[1].grid(alpha=0.3)

plt.suptitle("Seleção do número de clusters (K-means — Q18a–Q18l)", fontsize=13, y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(PASTA_RESULTADOS, "cotovelo_silhueta.png"), dpi=150, bbox_inches='tight')
plt.close()
print("Gráfico 1 salvo: cotovelo_silhueta.png")

# ─── 3. K-means final com k=4 ────────────────────────────────────────────────
print(f"Ajustando K-means com k={K_FINAL}...")
km_final = KMeans(n_clusters=K_FINAL, random_state=42, n_init=10)
df18 = df18.copy()
df18["cluster"] = km_final.fit_predict(X)

# Distribuição dos clusters
dist = df18["cluster"].value_counts().sort_index()
print("\nDistribuição dos clusters:")
print(dist)
print(dist / len(df18) * 100)

# ─── 4. Centróides na escala original ────────────────────────────────────────
centros_orig = pd.DataFrame(
    scaler.inverse_transform(km_final.cluster_centers_),
    columns=COLS_Q18
)
centros_orig.index = [f"Cluster {i}" for i in range(K_FINAL)]
centros_orig["Media_geral"] = centros_orig.mean(axis=1)
centros_orig["N"] = dist.values
centros_orig["Pct"] = (dist.values / len(df18) * 100).round(1)

print("\nCentróides (escala original 1–5):")
print(centros_orig.round(2))

# Nomes dos perfis com base na média geral (do maior para o menor)
ordem = centros_orig["Media_geral"].rank(ascending=False).astype(int)
nomes_perfis = {}
rotulos = {
    1: "Super-usuários",
    2: "Perfil técnico/estudo",
    3: "Perfil de escrita/ideação",
    4: "Usuários esporádicos",
}
for idx in range(K_FINAL):
    nomes_perfis[idx] = rotulos[ordem[f"Cluster {idx}"]]

df18["perfil"] = df18["cluster"].map(nomes_perfis)
centros_orig["Perfil"] = [nomes_perfis[i] for i in range(K_FINAL)]

# ─── 5. Heatmap dos centróides vs média geral ────────────────────────────────
media_global = df18[COLS_Q18].mean()
delta = centros_orig[COLS_Q18].subtract(media_global.values, axis=1)
delta.index = centros_orig["Perfil"].values

labels_plot = [LABELS_Q18[c] for c in COLS_Q18]

fig, ax = plt.subplots(figsize=(13, 5))
sns.heatmap(
    delta,
    annot=True, fmt=".2f",
    cmap="RdYlGn", center=0,
    linewidths=0.5,
    xticklabels=labels_plot,
    ax=ax
)
ax.set_title(
    "Desvio dos centróides em relação à média global (escala 1–5)\nK-means k=4 — Q18a–Q18l",
    fontsize=12
)
ax.set_xlabel("")
ax.set_ylabel("Perfil de uso")
plt.xticks(rotation=40, ha='right', fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(PASTA_RESULTADOS, "heatmap_perfis.png"), dpi=150, bbox_inches='tight')
plt.close()
print("Gráfico 2 salvo: heatmap_perfis.png")

# ─── 6. PCA 2D ───────────────────────────────────────────────────────────────
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X)
var_exp = pca.explained_variance_ratio_ * 100

sample_idx = np.random.RandomState(42).choice(len(X_pca), size=min(5000, len(X_pca)), replace=False)
cores = ["#e41a1c", "#377eb8", "#4daf4a", "#ff7f00"]
marcadores = ["o", "s", "^", "D"]

fig, ax = plt.subplots(figsize=(9, 7))
for i, perfil in enumerate(sorted(df18["perfil"].unique())):
    mask = (df18["perfil"].values[sample_idx] == perfil)
    ax.scatter(
        X_pca[sample_idx][mask, 0],
        X_pca[sample_idx][mask, 1],
        c=cores[i % 4], marker=marcadores[i % 4],
        alpha=0.35, s=20, label=perfil
    )

ax.set_xlabel(f"PC1 ({var_exp[0]:.1f}% da variância)", fontsize=11)
ax.set_ylabel(f"PC2 ({var_exp[1]:.1f}% da variância)", fontsize=11)
ax.set_title("Visualização PCA dos clusters K-means (k=4)\nQ18a–Q18l", fontsize=12)
ax.legend(title="Perfil", fontsize=9, title_fontsize=9)
ax.grid(alpha=0.25)
plt.tight_layout()
plt.savefig(os.path.join(PASTA_RESULTADOS, "pca_clusters.png"), dpi=150, bbox_inches='tight')
plt.close()
print(f"Gráfico 3 salvo: pca_clusters.png  (PC1={var_exp[0]:.1f}%, PC2={var_exp[1]:.1f}%)")

# ─── 7. Validação externa com Q15, Q16, Q10 ──────────────────────────────────
df_full = df.copy()
df_full = df_full.loc[df18.index]   # apenas respondentes com Q18 completo
df_full["perfil"] = df18["perfil"].values

val_externas = {}
for col in ["Q15", "Q16"]:
    if col in df_full.columns:
        tab = df_full.groupby("perfil")[col].mean().round(2)
        val_externas[col] = tab

if "Q10" in df_full.columns:
    tab_q10 = df_full.groupby(["perfil", "Q10"]).size().unstack(fill_value=0)
    tab_q10_pct = tab_q10.div(tab_q10.sum(axis=1), axis=0).round(3) * 100
else:
    tab_q10_pct = None

# ─── 8. Análise por país ──────────────────────────────────────────────────────
pais_col = None
for c in ["Q1", "Q4"]:
    if c in df_full.columns:
        pais_col = c
        break

tab_paises = None
if pais_col:
    paises_top = df_full[pais_col].value_counts().head(23).index
    df_pais = df_full[df_full[pais_col].isin(paises_top)]
    tab_paises = (
        df_pais.groupby([pais_col, "perfil"])
        .size()
        .unstack(fill_value=0)
    )
    tab_paises_pct = tab_paises.div(tab_paises.sum(axis=1), axis=0).round(3) * 100

# ─── 9. Gráfico de barras: distribuição dos perfis ───────────────────────────
dist_perfis = df18["perfil"].value_counts()
order_perfis = centros_orig.sort_values("Media_geral", ascending=False)["Perfil"].values

fig, ax = plt.subplots(figsize=(8, 4))
ax.barh(
    order_perfis,
    [dist_perfis.get(p, 0) / len(df18) * 100 for p in order_perfis],
    color=["#e41a1c", "#377eb8", "#4daf4a", "#ff7f00"]
)
for i, p in enumerate(order_perfis):
    pct = dist_perfis.get(p, 0) / len(df18) * 100
    n = dist_perfis.get(p, 0)
    ax.text(pct + 0.3, i, f"{pct:.1f}%  (n={n:,})", va='center', fontsize=9)
ax.set_xlabel("% dos respondentes")
ax.set_title("Distribuição dos perfis de uso (K-means k=4)", fontsize=12)
ax.set_xlim(0, 45)
ax.grid(axis='x', alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(PASTA_RESULTADOS, "distribuicao_perfis.png"), dpi=150, bbox_inches='tight')
plt.close()
print("Gráfico 4 salvo: distribuicao_perfis.png")

# ─── 10. Exportação Excel ─────────────────────────────────────────────────────
caminho_excel = os.path.join(PASTA_RESULTADOS, "resultados_kmeans.xlsx")

with pd.ExcelWriter(caminho_excel, engine='openpyxl') as writer:

    # Aba 1: distribuição dos perfis
    dist_df = pd.DataFrame({
        "Perfil": list(dist_perfis.index),
        "N": [dist_perfis[p] for p in dist_perfis.index],
        "Percentual (%)": [(dist_perfis[p] / len(df18) * 100).round(1) for p in dist_perfis.index],
        "Media_geral_centroide": [
            centros_orig.set_index("Perfil")["Media_geral"][p] for p in dist_perfis.index
        ],
    })
    dist_df.to_excel(writer, sheet_name="Distribuicao perfis", index=False)

    # Aba 2: centróides completos
    centros_export = centros_orig.copy()
    centros_export.columns = [LABELS_Q18.get(c, c) for c in centros_export.columns
                               if c not in ["Media_geral", "N", "Pct", "Perfil"]] + \
                              ["Media_geral", "N", "Pct (%)", "Perfil"]
    centros_orig.rename(columns={c: LABELS_Q18.get(c, c) for c in COLS_Q18}).to_excel(
        writer, sheet_name="Centroides", index=False
    )

    # Aba 3: inércia e silhueta
    pd.DataFrame({
        "k": list(ks),
        "Inercia": inertias,
        "Silhueta": [round(s, 4) for s in silhouettes],
    }).to_excel(writer, sheet_name="Cotovelo e Silhueta", index=False)

    # Aba 4: validação externa Q15 / Q16
    if val_externas:
        val_df = pd.DataFrame(val_externas)
        val_df.index.name = "Perfil"
        val_df.columns = ["Q15 - Extensão de uso (média)", "Q16 - Experiência (média)"][:len(val_df.columns)]
        val_df.to_excel(writer, sheet_name="Validacao externa Q15 Q16")

    # Aba 5: distribuição por área (Q10)
    if tab_q10_pct is not None:
        tab_q10_pct.to_excel(writer, sheet_name="Distribuicao por area Q10")

    # Aba 6: análise por país
    if tab_paises is not None:
        tab_paises.to_excel(writer, sheet_name="Analise por pais")
        tab_paises_pct.to_excel(writer, sheet_name="Paises (percentual)")

print(f"Excel salvo: {caminho_excel}")

# ─── Resumo final ─────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("RESUMO — K-MEANS k=4 sobre Q18a–Q18l")
print("=" * 60)
print(f"N total (Q18 completo): {len(df18):,}")
print(f"Variância PCA explicada: PC1={var_exp[0]:.1f}%, PC2={var_exp[1]:.1f}%")
print(f"Silhueta (k=4): {silhouettes[K_FINAL - 2]:.4f}")
print()
for idx in range(K_FINAL):
    perfil = nomes_perfis[idx]
    n = dist_perfis.get(perfil, 0)
    pct = n / len(df18) * 100
    media = centros_orig.set_index("Perfil")["Media_geral"][perfil]
    print(f"  {perfil:<30} n={n:>6,}  ({pct:.1f}%)  média={media:.2f}")
print("=" * 60)
print("Arquivos gerados em:", os.path.abspath(PASTA_RESULTADOS))
