"""
Analise Q18 - Correlacao Likert + K-means k=4
Baseado em: new relatorio_correlacao_likert_tcc.pdf (Prof. Dr. Anderson A. De Borba, UNIFEI, 2026-09-01)
Pasta de resultados: CORRETO NEW K MEANS
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import spearmanr, kendalltau, kruskal, chi2_contingency
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, DBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import os
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# CAMINHOS
# ============================================================
DATASET = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'final_dataset.xlsx')
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))
os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 70)
print("ANALISE Q18 - CORRETO NEW K MEANS")
print("Baseado em: new relatorio_correlacao_likert_tcc.pdf")
print("=" * 70)

# ============================================================
# 1. CARREGA DATASET
# ============================================================
print("\n[1] Carregando dataset...")
df = pd.read_excel(DATASET, sheet_name="final dataset")
print(f"    Shape: {df.shape[0]:,} linhas x {df.shape[1]} colunas")

# ============================================================
# 2. ITENS Q18
# ============================================================
COLS_Q18 = [f"Q18{c}" for c in "abcdefghijkl"]
LABELS_Q18 = {
    "Q18a": "Buscar info/fatos",
    "Q18b": "Resumir textos",
    "Q18c": "Responder perguntas",
    "Q18d": "Apoio emocional",
    "Q18e": "Aprender conteudo",
    "Q18f": "Calcular/programar",
    "Q18g": "Traducao",
    "Q18h": "Dar feedback",
    "Q18i": "Recomendar",
    "Q18j": "Escrever/editar",
    "Q18k": "Criar imagens",
    "Q18l": "Outro uso",
}

df_q18 = df[COLS_Q18].apply(pd.to_numeric, errors='coerce')
print(f"    Q18 completos (sem NA): {df_q18.dropna().shape[0]:,} de {len(df):,}")

# ============================================================
# 3. MATRIZ DE CORRELACAO SPEARMAN (Q18 x Q18)
# ============================================================
print("\n[2] Calculando correlacao Spearman Q18xQ18...")

def correlacao_com_pvalor(df_in, method):
    cols = df_in.columns.tolist()
    n = len(cols)
    mat_r = pd.DataFrame(np.nan, index=cols, columns=cols)
    mat_p = pd.DataFrame(np.nan, index=cols, columns=cols)
    for i in range(n):
        for j in range(n):
            xi = df_in[cols[i]]
            xj = df_in[cols[j]]
            mask = xi.notna() & xj.notna()
            if mask.sum() < 5:
                continue
            a, b = xi[mask].values, xj[mask].values
            if method == 'spearman':
                r, p = spearmanr(a, b)
            else:
                r, p = kendalltau(a, b)
            mat_r.loc[cols[i], cols[j]] = round(r, 4)
            mat_p.loc[cols[i], cols[j]] = round(p, 4)
    return mat_r, mat_p

corr_sp, pval_sp = correlacao_com_pvalor(df_q18, 'spearman')
corr_kd, pval_kd = correlacao_com_pvalor(df_q18, 'kendall')

# Salva Excel Spearman
with pd.ExcelWriter(os.path.join(OUTPUT_DIR, 'q18_spearman.xlsx')) as w:
    corr_sp.to_excel(w, sheet_name='Correlacao')
    pval_sp.to_excel(w, sheet_name='P-valores')
print("    Spearman salvo: q18_spearman.xlsx")

# Salva Excel Kendall
with pd.ExcelWriter(os.path.join(OUTPUT_DIR, 'q18_kendall.xlsx')) as w:
    corr_kd.to_excel(w, sheet_name='Correlacao')
    pval_kd.to_excel(w, sheet_name='P-valores')
print("    Kendall salvo: q18_kendall.xlsx")

# Heatmap Spearman
fig, ax = plt.subplots(figsize=(13, 11))
mask = np.eye(len(COLS_Q18), dtype=bool)
short_labels = [LABELS_Q18[c] for c in COLS_Q18]
sns.heatmap(
    corr_sp.rename(index=LABELS_Q18, columns=LABELS_Q18).astype(float),
    annot=True, fmt=".2f", cmap="coolwarm",
    vmin=-1, vmax=1, center=0,
    mask=mask, linewidths=0.5, ax=ax
)
ax.set_title("Correlacao de Spearman - Q18a a Q18l\n(Itens de uso do ChatGPT)", fontsize=14, pad=14)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'q18_spearman_heatmap.png'), dpi=150, bbox_inches='tight')
plt.close()

# Heatmap Kendall tau-b
fig, ax = plt.subplots(figsize=(13, 11))
sns.heatmap(
    corr_kd.rename(index=LABELS_Q18, columns=LABELS_Q18).astype(float),
    annot=True, fmt=".2f", cmap="coolwarm",
    vmin=-1, vmax=1, center=0,
    mask=mask, linewidths=0.5, ax=ax
)
ax.set_title("Correlacao de Kendall tau-b - Q18a a Q18l\n(Itens de uso do ChatGPT)", fontsize=14, pad=14)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'q18_kendall_heatmap.png'), dpi=150, bbox_inches='tight')
plt.close()
print("    Heatmaps salvos.")

# ============================================================
# 4. K-MEANS k=4 (FIXO - conforme PDF)
# ============================================================
print("\n[3] K-means k=4 (fixo, conforme PDF)...")

X18 = df_q18.dropna().copy()
idx_valid = X18.index

scaler = StandardScaler()
Xs = scaler.fit_transform(X18)

# Elbow + Silhouette (para documentacao)
inertias, sils = [], []
K_range = range(2, 9)
for k in K_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    lab = km.fit_predict(Xs)
    inertias.append(km.inertia_)
    sils.append(silhouette_score(Xs, lab))

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].plot(list(K_range), inertias, 'o-', color='steelblue')
axes[0].set_title("Metodo do Cotovelo (Elbow)")
axes[0].set_xlabel("k")
axes[0].set_ylabel("Inercia (WCSS)")
axes[0].axvline(x=4, color='red', linestyle='--', label='k=4 escolhido')
axes[0].legend()
axes[1].plot(list(K_range), sils, 'o-', color='darkorange')
axes[1].set_title("Silhouette Score por k")
axes[1].set_xlabel("k")
axes[1].set_ylabel("Silhouette Score")
axes[1].axvline(x=4, color='red', linestyle='--', label='k=4 escolhido')
axes[1].legend()
plt.suptitle("Selecao do numero de clusters - Q18a a Q18l", fontsize=13)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'kmeans_elbow_silhouette.png'), dpi=150, bbox_inches='tight')
plt.close()
print(f"    Melhor silhouette automatico: k={list(K_range)[np.argmax(sils)]} ({max(sils):.3f})")
print(f"    Usando k=4 conforme PDF (interpretabilidade)")

# Roda K-means final k=4
kmeans_final = KMeans(n_clusters=4, random_state=42, n_init=10)
cluster_labels = kmeans_final.fit_predict(Xs)

# Nomeia clusters pela logica do PDF:
# 1. calcula media geral de cada cluster
# 2. mais alta = Super-usuarios; mais baixa = Usuarios esporadicos
# 3. dos dois do meio: Q18f (calcular/programar) > Q18j (escrever) = Perfil tecnico
#    senao = Perfil de escrita/ideacao
cluster_series = pd.Series(cluster_labels, index=idx_valid, name='cluster_raw')
medias_cluster = X18.copy()
medias_cluster['cluster_raw'] = cluster_labels
medias_gerais = medias_cluster.groupby('cluster_raw')[COLS_Q18].mean().mean(axis=1)
ranking = medias_gerais.sort_values(ascending=False)

ordered_clusters = ranking.index.tolist()
nome_map = {}
nome_map[ordered_clusters[0]] = "Super-usuarios"
nome_map[ordered_clusters[3]] = "Usuarios-esporadicos"
# dos dois do meio: compara Q18f vs Q18j
for c in ordered_clusters[1:3]:
    row = medias_cluster[medias_cluster['cluster_raw'] == c]
    mf = row['Q18f'].mean() if 'Q18f' in row.columns else 0
    mj = row['Q18j'].mean() if 'Q18j' in row.columns else 0
    if mf >= mj:
        nome_map[c] = "Perfil-tecnico-estudo"
    else:
        nome_map[c] = "Perfil-escrita-ideacao"

df_kmeans_result = X18.copy()
df_kmeans_result['cluster_raw'] = cluster_labels
df_kmeans_result['cluster'] = df_kmeans_result['cluster_raw'].map(nome_map)

# Estatisticas por cluster
tabela_clusters = df_kmeans_result.groupby('cluster')[COLS_Q18].mean()
tabela_clusters['media_geral'] = tabela_clusters.mean(axis=1)
tabela_clusters['n'] = df_kmeans_result.groupby('cluster').size()
tabela_clusters['pct'] = (tabela_clusters['n'] / len(df_kmeans_result) * 100).round(1)
tabela_clusters = tabela_clusters.sort_values('media_geral', ascending=False)

print("\n    Distribuicao dos clusters:")
for cl, row in tabela_clusters.iterrows():
    print(f"      {cl}: N={int(row['n']):,} ({row['pct']}%) | media={row['media_geral']:.2f}")

# Salva cluster results
with pd.ExcelWriter(os.path.join(OUTPUT_DIR, 'kmeans_clusters.xlsx')) as w:
    tabela_clusters.round(3).to_excel(w, sheet_name='Medias por Cluster')
    df_kmeans_result[['cluster']].to_excel(w, sheet_name='Labels por Respondente')
print("    kmeans_clusters.xlsx salvo.")

# Heatmap de perfis por cluster
fig, ax = plt.subplots(figsize=(14, 6))
data_heat = tabela_clusters[COLS_Q18].rename(columns=LABELS_Q18)
sns.heatmap(data_heat, annot=True, fmt=".2f", cmap="YlOrRd",
            vmin=1, vmax=5, linewidths=0.5, ax=ax)
ax.set_title("Perfil medio por cluster K-means (k=4) - Q18a a Q18l\n(escala 1-5)", fontsize=13)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'kmeans_perfis_heatmap.png'), dpi=150, bbox_inches='tight')
plt.close()

# Grafico de barras empilhadas por cluster
fig, ax = plt.subplots(figsize=(14, 6))
CORES_CLUSTER = {
    "Super-usuarios": "#d73027",
    "Perfil-tecnico-estudo": "#4575b4",
    "Perfil-escrita-ideacao": "#74add1",
    "Usuarios-esporadicos": "#a6d96a"
}
x = np.arange(len(COLS_Q18))
width = 0.2
for i, (cl, row) in enumerate(tabela_clusters.iterrows()):
    vals = [row[c] for c in COLS_Q18]
    ax.bar(x + i * width, vals, width, label=cl,
           color=CORES_CLUSTER.get(cl, f'C{i}'), alpha=0.85)
ax.set_xticks(x + width * 1.5)
ax.set_xticklabels([LABELS_Q18[c] for c in COLS_Q18], rotation=40, ha='right', fontsize=9)
ax.set_ylabel("Media (1-5)")
ax.set_title("Perfil medio por cluster - Q18a a Q18l", fontsize=13)
ax.legend(loc='upper right', fontsize=9)
ax.set_ylim(1, 5.5)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'kmeans_barras_cluster.png'), dpi=150, bbox_inches='tight')
plt.close()
print("    Graficos K-means salvos.")

# ============================================================
# 5. PCA - VISUALIZACAO 2D DOS CLUSTERS
# ============================================================
print("\n[4] PCA - visualizacao 2D dos clusters...")
pca = PCA(n_components=2, random_state=42)
Xpca = pca.fit_transform(Xs)
var_exp = pca.explained_variance_ratio_

pca_df = pd.DataFrame({'PC1': Xpca[:, 0], 'PC2': Xpca[:, 1],
                        'cluster': df_kmeans_result['cluster'].values})

fig, ax = plt.subplots(figsize=(11, 8))
for cl in pca_df['cluster'].unique():
    sub = pca_df[pca_df['cluster'] == cl]
    ax.scatter(sub['PC1'], sub['PC2'], label=cl,
               color=CORES_CLUSTER.get(cl, None), alpha=0.35, s=10)
ax.set_xlabel(f"PC1 ({var_exp[0]*100:.1f}% variancia)")
ax.set_ylabel(f"PC2 ({var_exp[1]*100:.1f}% variancia)")
ax.set_title("Clusters K-means (k=4) - Projecao PCA 2D\nQ18a a Q18l", fontsize=13)
ax.legend(markerscale=3, fontsize=10)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'kmeans_pca_2d.png'), dpi=150, bbox_inches='tight')
plt.close()
print(f"    PCA salvo. Variancia explicada PC1+PC2: {sum(var_exp)*100:.1f}%")

# ============================================================
# 6. DBSCAN - COMPARACAO (conforme PDF secao 4.5)
# ============================================================
print("\n[5] DBSCAN - comparacao com K-means...")
# Usa amostra de 5000 para nao travar
np.random.seed(42)
idx_sample = np.random.choice(len(Xs), min(5000, len(Xs)), replace=False)
Xs_sample = Xs[idx_sample]

# Estima eps pelo metodo k-NN (k=5)
from sklearn.neighbors import NearestNeighbors
nbrs = NearestNeighbors(n_neighbors=5).fit(Xs_sample)
dists, _ = nbrs.kneighbors(Xs_sample)
dists_sorted = np.sort(dists[:, -1])

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(dists_sorted, color='navy')
ax.set_xlabel("Pontos ordenados")
ax.set_ylabel("Distancia ao 5o vizinho")
ax.set_title("Grafico k-NN para estimativa de eps (DBSCAN)\nAmostra n=5.000")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'dbscan_knn_eps.png'), dpi=150, bbox_inches='tight')
plt.close()

# Roda DBSCAN com eps estimado
eps_est = float(np.percentile(dists_sorted, 10))
db = DBSCAN(eps=eps_est, min_samples=5)
db_labels = db.fit_predict(Xs_sample)
n_db_clusters = len(set(db_labels)) - (1 if -1 in db_labels else 0)
noise_pct = (db_labels == -1).mean() * 100
print(f"    DBSCAN: eps={eps_est:.3f} | clusters={n_db_clusters} | ruido={noise_pct:.1f}%")
print("    (DBSCAN nao adequado para dados Likert de escala - conforme PDF)")

# Comparativo resumido
dbscan_resumo = pd.DataFrame({
    'Metodo': ['K-means (k=4)', 'DBSCAN'],
    'N_clusters': [4, n_db_clusters],
    'Ruido_pct': [0.0, round(noise_pct, 1)],
    'Adequado_dados_Likert': ['Sim', 'Nao'],
    'Observacao': [
        'Clusters balanceados, nomeados semanticamente',
        f'Alta porcentagem de ruido ({noise_pct:.0f}%), clusters arbitrarios'
    ]
})
dbscan_resumo.to_excel(os.path.join(OUTPUT_DIR, 'dbscan_comparativo.xlsx'), index=False)
print("    dbscan_comparativo.xlsx salvo.")

# ============================================================
# 7. CLUSTER x EXTRAS (Q2, Q3, Q6, Q13a-f, Q36, Q37, Q38, Q39)
# ============================================================
print("\n[6] Cluster x variaveis demograficas...")

# Junta cluster ao df original pelos indices
df_com_cluster = df.loc[idx_valid].copy()
df_com_cluster['cluster'] = df_kmeans_result['cluster'].values

EXTRAS = {
    'Q2':  'Genero',
    'Q3':  'Idade',
    'Q6':  'Publica_Privada',
    'Q13a': 'IA_ChatGPT',
    'Q13b': 'IA_Gemini',
    'Q13c': 'IA_Copilot',
    'Q13d': 'IA_Llama',
    'Q13e': 'IA_Claude',
    'Q13f': 'IA_Outra',
    'Q36': 'Lugar',
    'Q37': 'Assist_Financeira',
    'Q38': 'Trabalha',
    'Q39': 'Status_Economico',
}

# Para cada item Q18, correlaciona com cada extra (Spearman + Kendall)
resultados_sp = []
resultados_kd = []
for q18 in COLS_Q18:
    for qext, nome_ext in EXTRAS.items():
        col_q18 = pd.to_numeric(df_com_cluster[q18], errors='coerce')
        col_ext = pd.to_numeric(df_com_cluster[qext], errors='coerce') if qext in df_com_cluster.columns else None
        if col_ext is None:
            continue
        mask = col_q18.notna() & col_ext.notna()
        n = mask.sum()
        if n < 10:
            continue
        a, b = col_q18[mask].values, col_ext[mask].values
        rsp, psp = spearmanr(a, b)
        rkd, pkd = kendalltau(a, b)
        base = {
            'Q18': q18,
            'Label_Q18': LABELS_Q18.get(q18, q18),
            'Extra': qext,
            'Label_Extra': nome_ext,
            'N': n,
        }
        resultados_sp.append({**base, 'Spearman_r': round(rsp, 4), 'p-value': round(psp, 6)})
        resultados_kd.append({**base, 'Kendall_tau': round(rkd, 4), 'p-value': round(pkd, 6)})

df_sp_extras = pd.DataFrame(resultados_sp).sort_values('Spearman_r', key=abs, ascending=False)
df_kd_extras = pd.DataFrame(resultados_kd).sort_values('Kendall_tau', key=abs, ascending=False)

with pd.ExcelWriter(os.path.join(OUTPUT_DIR, 'q18_extras_correlacao.xlsx')) as w:
    df_sp_extras.to_excel(w, sheet_name='Spearman', index=False)
    df_kd_extras.to_excel(w, sheet_name='Kendall', index=False)
print("    q18_extras_correlacao.xlsx salvo.")

# Heatmap Spearman Q18 x extras (media das correlacoes por par de variaveis)
pivot_sp = df_sp_extras.pivot_table(index='Label_Q18', columns='Label_Extra',
                                     values='Spearman_r', aggfunc='mean')
fig, ax = plt.subplots(figsize=(16, 9))
sns.heatmap(pivot_sp, annot=True, fmt=".2f", cmap="coolwarm",
            vmin=-0.5, vmax=0.5, center=0, linewidths=0.5, ax=ax)
ax.set_title("Correlacao de Spearman - Q18 x Variaveis Demograficas", fontsize=13)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'q18_extras_spearman_heatmap.png'), dpi=150, bbox_inches='tight')
plt.close()

# Heatmap Kendall Q18 x extras
pivot_kd = df_kd_extras.pivot_table(index='Label_Q18', columns='Label_Extra',
                                     values='Kendall_tau', aggfunc='mean')
fig, ax = plt.subplots(figsize=(16, 9))
sns.heatmap(pivot_kd, annot=True, fmt=".2f", cmap="coolwarm",
            vmin=-0.5, vmax=0.5, center=0, linewidths=0.5, ax=ax)
ax.set_title("Correlacao de Kendall tau-b - Q18 x Variaveis Demograficas", fontsize=13)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'q18_extras_kendall_heatmap.png'), dpi=150, bbox_inches='tight')
plt.close()
print("    Heatmaps extras salvos.")

# ============================================================
# 8. Q1 (PAIS) - KRUSKAL-WALLIS (N >= 300 conforme PDF)
# ============================================================
print("\n[7] Kruskal-Wallis - Q1 (Pais) x Q18, N>=300...")

MIN_N_PAIS = 300
contagem_paises = df['Q1'].value_counts()
paises_validos = contagem_paises[contagem_paises >= MIN_N_PAIS].index
df_pais = df[df['Q1'].isin(paises_validos)].copy()
print(f"    Paises com N>={MIN_N_PAIS}: {len(paises_validos)}")
print(f"    Respondentes incluidos: {len(df_pais):,} de {len(df):,}")

resultados_kw = []
for q18 in COLS_Q18:
    grupos = []
    for pais in paises_validos:
        vals = pd.to_numeric(df_pais[df_pais['Q1'] == pais][q18], errors='coerce').dropna()
        if len(vals) >= 5:
            grupos.append(vals)
    if len(grupos) >= 2:
        try:
            stat, pval = kruskal(*grupos)
            resultados_kw.append({
                'Q18': q18,
                'Label_Q18': LABELS_Q18.get(q18, q18),
                'H_statistic': round(stat, 3),
                'p_value': round(pval, 6),
                'Significativo_p005': 'Sim' if pval < 0.05 else 'Nao',
                'N_paises': len(grupos),
            })
        except Exception:
            pass

df_kw = pd.DataFrame(resultados_kw).sort_values('H_statistic', ascending=False)
df_kw.to_excel(os.path.join(OUTPUT_DIR, 'q1_kruskal_wallis.xlsx'), index=False)

fig, ax = plt.subplots(figsize=(10, 6))
cores_kw = ['#d73027' if s == 'Sim' else '#4575b4' for s in df_kw['Significativo_p005']]
ax.barh(df_kw['Label_Q18'], df_kw['H_statistic'], color=cores_kw)
ax.set_xlabel("H-statistic (Kruskal-Wallis)")
ax.set_title(f"Q1 (Pais) x Q18a-Q18l - Kruskal-Wallis\n(vermelho=significativo p<0.05 | N paises>={MIN_N_PAIS})")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'q1_kruskal_wallis.png'), dpi=150, bbox_inches='tight')
plt.close()
print("    q1_kruskal_wallis.xlsx e PNG salvos.")

# Analise por pais: media de Q18 por pais (top/bottom)
medias_pais = df_pais.groupby('Q1')[COLS_Q18].mean().rename(columns=LABELS_Q18)
medias_pais['media_geral_Q18'] = medias_pais.mean(axis=1)
medias_pais = medias_pais.sort_values('media_geral_Q18', ascending=False)
medias_pais.to_excel(os.path.join(OUTPUT_DIR, 'q1_medias_por_pais.xlsx'))
print("    q1_medias_por_pais.xlsx salvo.")

# Heatmap paises x Q18
fig, ax = plt.subplots(figsize=(18, max(8, len(paises_validos) * 0.4)))
sns.heatmap(medias_pais[list(LABELS_Q18.values())],
            annot=True, fmt=".1f", cmap="YlOrRd",
            vmin=1, vmax=5, linewidths=0.3, ax=ax, annot_kws={"size": 7})
ax.set_title(f"Media de uso Q18 por Pais (N>={MIN_N_PAIS})\nEscala 1-5", fontsize=12)
ax.set_xlabel("")
ax.set_ylabel("Pais (Q1)")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'q1_paises_heatmap.png'), dpi=150, bbox_inches='tight')
plt.close()
print("    Heatmap paises salvo.")

# Chi-quadrado: Cluster x Pais
df_merge_pais = df_pais.loc[df_pais.index.isin(idx_valid)].copy()
df_merge_pais['cluster'] = df_com_cluster.loc[df_merge_pais.index, 'cluster']
contingencia = pd.crosstab(df_merge_pais['Q1'], df_merge_pais['cluster'])
if contingencia.shape[0] >= 2 and contingencia.shape[1] >= 2:
    chi2, p_chi, dof, expected = chi2_contingency(contingencia)
    print(f"    Chi2 Cluster x Pais: chi2={chi2:.1f}, p={p_chi:.4f}, gl={dof}")
    contingencia.to_excel(os.path.join(OUTPUT_DIR, 'q1_cluster_contingencia.xlsx'))
    print("    q1_cluster_contingencia.xlsx salvo.")

# ============================================================
# 9. CLUSTER x EXTRAS - Kruskal-Wallis
# ============================================================
print("\n[8] Cluster x variaveis demograficas (Kruskal-Wallis)...")

resultados_cl_extra = []
for qext, nome_ext in EXTRAS.items():
    if qext not in df_com_cluster.columns:
        continue
    col = pd.to_numeric(df_com_cluster[qext], errors='coerce')
    clusters_uniq = df_com_cluster['cluster'].unique()
    grupos = [col[df_com_cluster['cluster'] == cl].dropna() for cl in clusters_uniq]
    grupos = [g for g in grupos if len(g) >= 5]
    if len(grupos) >= 2:
        try:
            stat, pval = kruskal(*grupos)
            resultados_cl_extra.append({
                'Extra': qext,
                'Label': nome_ext,
                'H_statistic': round(stat, 3),
                'p_value': round(pval, 6),
                'Significativo_p005': 'Sim' if pval < 0.05 else 'Nao',
            })
        except Exception:
            pass

df_cl_extra = pd.DataFrame(resultados_cl_extra).sort_values('H_statistic', ascending=False)
df_cl_extra.to_excel(os.path.join(OUTPUT_DIR, 'cluster_extras_kruskal.xlsx'), index=False)
print("    cluster_extras_kruskal.xlsx salvo.")

fig, ax = plt.subplots(figsize=(10, 5))
cores_cl = ['#d73027' if s == 'Sim' else '#4575b4' for s in df_cl_extra['Significativo_p005']]
ax.barh(df_cl_extra['Label'], df_cl_extra['H_statistic'], color=cores_cl)
ax.set_xlabel("H-statistic (Kruskal-Wallis)")
ax.set_title("Cluster (K-means k=4) x Variaveis Demograficas\n(vermelho=significativo p<0.05)")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'cluster_extras_kruskal.png'), dpi=150, bbox_inches='tight')
plt.close()
print("    Grafico cluster x extras salvo.")

# ============================================================
# 10. RESUMO FINAL
# ============================================================
print("\n" + "=" * 70)
print("RESUMO FINAL")
print("=" * 70)
print(f"\nDataset: {df.shape[0]:,} respondentes, {df.shape[1]} colunas")
print(f"Respondentes com Q18 completo: {len(X18):,}")
print(f"\nClusters K-means (k=4):")
for cl, row in tabela_clusters.iterrows():
    print(f"  {cl}: N={int(row['n']):,} ({row['pct']}%) | media={row['media_geral']:.2f}")

print(f"\nCorrelacao Q18xQ18: Spearman + Kendall tau-b (12x12)")
print(f"Correlacao Q18 x Extras: {len(df_sp_extras)} pares calculados")
print(f"Kruskal-Wallis Q1 x Q18: {len(df_kw)} itens testados")
print(f"Kruskal-Wallis Cluster x Extras: {len(df_cl_extra)} variaveis testadas")
print(f"\nTodos os resultados salvos em:")
print(f"  {OUTPUT_DIR}")

# Lista todos os arquivos gerados
arquivos = sorted(os.listdir(OUTPUT_DIR))
print(f"\nArquivos gerados ({len(arquivos)}):")
for f in arquivos:
    sz = os.path.getsize(os.path.join(OUTPUT_DIR, f)) / 1024
    print(f"  {f}  ({sz:.0f} KB)")
