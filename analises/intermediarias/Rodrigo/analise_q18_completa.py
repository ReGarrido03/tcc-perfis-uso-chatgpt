import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import kendalltau, kruskal
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
import os
import shutil
import tempfile

# --- Caminhos ----------------------------------------------------------------
DATASET    = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'final_dataset.xlsx')
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))
TEMP_DIR   = os.path.join(tempfile.gettempdir(), 'analise_q18_output')
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(TEMP_DIR, exist_ok=True)

def out(filename):
    """Caminho temporário local para salvar o arquivo."""
    return os.path.join(TEMP_DIR, filename)

def flush(filename):
    """Copia do temp para o destino final (OneDrive) e imprime confirmação."""
    dst = os.path.join(OUTPUT_DIR, filename)
    shutil.copy2(os.path.join(TEMP_DIR, filename), dst)
    print(f'Arquivo salvo: {dst}')
    return dst

# --- Carrega dados ------------------------------------------------------------
df = pd.read_excel(DATASET)
df['Q3'] = pd.to_numeric(df['Q3'], errors='coerce')
print(f'Dataset carregado: {df.shape[0]} respondentes, {df.shape[1]} colunas\n')

# --- Definições ---------------------------------------------------------------
COLS_Q18 = ['Q18a','Q18b','Q18c','Q18d','Q18e','Q18f',
            'Q18g','Q18h','Q18i','Q18j','Q18k','Q18l']

LABELS_Q18 = {
    'Q18a': 'Q18a - Academic writing',
    'Q18b': 'Q18b - Professional writing',
    'Q18c': 'Q18c - Creative writing',
    'Q18d': 'Q18d - Proofreading',
    'Q18e': 'Q18e - Brainstorming',
    'Q18f': 'Q18f - Translating',
    'Q18g': 'Q18g - Summarizing',
    'Q18h': 'Q18h - Calculating',
    'Q18i': 'Q18i - Study assistance',
    'Q18j': 'Q18j - Personal assistance',
    'Q18k': 'Q18k - Research assistance',
    'Q18l': 'Q18l - Coding assistance',
}

EXTRAS_SPEARMAN = ['Q2','Q3','Q6','Q13a','Q13b','Q13c','Q13d','Q13e','Q13f',
                   'Q36','Q37','Q38','Q39']

LABELS_EXTRAS = {
    'Q2':   'Q2 - Genero',
    'Q3':   'Q3 - Idade',
    'Q6':   'Q6 - Inst. Publica/Privada',
    'Q13a': 'Q13a - ChatGPT',
    'Q13b': 'Q13b - MS Copilot',
    'Q13c': 'Q13c - Google Gemini',
    'Q13d': 'Q13d - Perplexity',
    'Q13e': 'Q13e - Claude AI',
    'Q13f': 'Q13f - Outra IA',
    'Q36':  'Q36 - Area (urbana/rural)',
    'Q37':  'Q37 - Auxilio financeiro',
    'Q38':  'Q38 - Trabalha',
    'Q39':  'Q39 - Status economico',
}

df_q18 = df[COLS_Q18].apply(pd.to_numeric, errors='coerce')
df_q18_clean = df_q18.dropna()
print(f'Respondentes com Q18 completo: {len(df_q18_clean)}')

# ===============================================================================
# ETAPA 1 - Correlacao Q18 x Q18
# ===============================================================================
print('\n-- ETAPA 1: Correlacao Q18 x Q18 --')

corr_sp = df_q18.corr(method='spearman')
corr_kd = df_q18.corr(method='kendall')

corr_sp.index   = [LABELS_Q18[c] for c in COLS_Q18]
corr_sp.columns = [LABELS_Q18[c] for c in COLS_Q18]
corr_kd.index   = [LABELS_Q18[c] for c in COLS_Q18]
corr_kd.columns = [LABELS_Q18[c] for c in COLS_Q18]

fname = 'etapa1_q18_correlacao.xlsx'
with pd.ExcelWriter(out(fname)) as writer:
    corr_sp.round(3).to_excel(writer, sheet_name='Spearman')
    corr_kd.round(3).to_excel(writer, sheet_name='Kendall tau-b')
flush(fname)

fig, axes = plt.subplots(1, 2, figsize=(20, 8))
for ax, corr, title, label in [
    (axes[0], corr_sp, 'Spearman (rho)', 'rho'),
    (axes[1], corr_kd, 'Kendall tau-b', 'tau-b'),
]:
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm',
                vmin=-1, vmax=1, square=True, ax=ax,
                cbar_kws={'label': label}, annot_kws={'size': 8})
    ax.set_title(f'Q18 x Q18 - {title}', fontsize=13, pad=10)
    ax.tick_params(axis='x', labelsize=7, rotation=45)
    ax.tick_params(axis='y', labelsize=7)
plt.tight_layout()
fname = 'etapa1_q18_heatmap.png'
fig.savefig(out(fname), dpi=150, bbox_inches='tight')
plt.close(fig)
flush(fname)

# ===============================================================================
# ETAPA 2 - K-means nos dados do Q18
# ===============================================================================
print('\n-- ETAPA 2: K-means --')

scaler = StandardScaler()
X = scaler.fit_transform(df_q18_clean)

inertias, silhouettes = [], []
K_RANGE = range(2, 9)
for k in K_RANGE:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = km.fit_predict(X)
    inertias.append(km.inertia_)
    silhouettes.append(silhouette_score(X, labels))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
ax1.plot(list(K_RANGE), inertias, 'o-', color='steelblue')
ax1.set_title('Elbow Method -Inercia por k', fontsize=12)
ax1.set_xlabel('Numero de clusters (k)')
ax1.set_ylabel('Inercia')
ax2.plot(list(K_RANGE), silhouettes, 'o-', color='tomato')
ax2.set_title('Silhouette Score por k', fontsize=12)
ax2.set_xlabel('Numero de clusters (k)')
ax2.set_ylabel('Silhouette Score')
plt.tight_layout()
fname = 'etapa2_kmeans_elbow.png'
fig.savefig(out(fname), dpi=150, bbox_inches='tight')
plt.close(fig)
flush(fname)

best_k = list(K_RANGE)[silhouettes.index(max(silhouettes))]
print(f'Melhor k pelo Silhouette: {best_k}')

km_final = KMeans(n_clusters=best_k, random_state=42, n_init=10)
df_q18_clean = df_q18_clean.copy()
df_q18_clean['cluster'] = km_final.fit_predict(X)

perfil = df_q18_clean.groupby('cluster')[COLS_Q18].mean().round(2)
perfil.index = [f'Cluster {i}' for i in perfil.index]
perfil.columns = [LABELS_Q18[c] for c in COLS_Q18]

print('\nPerfil dos clusters (media Q18, escala 1-5):')
print(perfil.to_string())

fig, ax = plt.subplots(figsize=(14, 4))
sns.heatmap(perfil, annot=True, fmt='.2f', cmap='YlOrRd',
            vmin=1, vmax=5, ax=ax, cbar_kws={'label': 'Media (1=Never, 5=Always)'})
ax.set_title(f'Perfil dos {best_k} clusters - Uso medio do ChatGPT (Q18)', fontsize=13, pad=10)
ax.tick_params(axis='x', labelsize=8, rotation=30)
plt.tight_layout()
fname = 'etapa2_kmeans_perfil.png'
fig.savefig(out(fname), dpi=150, bbox_inches='tight')
plt.close(fig)
flush(fname)

fname = 'etapa2_kmeans_perfil.xlsx'
perfil.to_excel(out(fname))
flush(fname)

df_com_cluster = df.loc[df_q18_clean.index].copy()
df_com_cluster['cluster_q18'] = df_q18_clean['cluster'].values

# ===============================================================================
# ETAPA 3 - Q18 x Perguntas Extras (Spearman + Kendall)
# ===============================================================================
print('\n-- ETAPA 3: Q18 x Perguntas Extras --')

df_extras = df[EXTRAS_SPEARMAN].apply(pd.to_numeric, errors='coerce')

res_sp, res_kd = {}, {}
for q18 in COLS_Q18:
    row_sp, row_kd = {}, {}
    for ext in EXTRAS_SPEARMAN:
        combined = pd.concat([df_q18[q18], df_extras[ext]], axis=1).dropna()
        if len(combined) < 10 or combined.iloc[:,0].nunique() < 2 or combined.iloc[:,1].nunique() < 2:
            row_sp[ext] = np.nan
            row_kd[ext] = np.nan
        else:
            row_sp[ext] = combined.iloc[:,0].corr(combined.iloc[:,1], method='spearman')
            tau, _       = kendalltau(combined.iloc[:,0], combined.iloc[:,1])
            row_kd[ext]  = tau
    res_sp[q18] = row_sp
    res_kd[q18] = row_kd
    print(f'  {q18} concluido')

mat_sp = pd.DataFrame(res_sp).T
mat_kd = pd.DataFrame(res_kd).T
mat_sp.index   = [LABELS_Q18[c] for c in COLS_Q18]
mat_kd.index   = [LABELS_Q18[c] for c in COLS_Q18]
mat_sp.columns = [LABELS_EXTRAS[e] for e in EXTRAS_SPEARMAN]
mat_kd.columns = [LABELS_EXTRAS[e] for e in EXTRAS_SPEARMAN]

fname = 'etapa3_q18_x_extras.xlsx'
with pd.ExcelWriter(out(fname)) as writer:
    mat_sp.round(3).to_excel(writer, sheet_name='Spearman')
    mat_kd.round(3).to_excel(writer, sheet_name='Kendall tau-b')
flush(fname)

fig, axes = plt.subplots(1, 2, figsize=(22, 8))
for ax, mat, title, label in [
    (axes[0], mat_sp, 'Spearman (rho)', 'rho'),
    (axes[1], mat_kd, 'Kendall tau-b', 'tau-b'),
]:
    sns.heatmap(mat, annot=True, fmt='.2f', cmap='coolwarm',
                vmin=-0.5, vmax=0.5, ax=ax,
                cbar_kws={'label': label}, annot_kws={'size': 8})
    ax.set_title(f'Q18 x Perguntas Extras - {title}', fontsize=13, pad=10)
    ax.tick_params(axis='x', labelsize=8, rotation=30)
    ax.tick_params(axis='y', labelsize=8)
plt.tight_layout()
fname = 'etapa3_q18_x_extras_heatmap.png'
fig.savefig(out(fname), dpi=150, bbox_inches='tight')
plt.close(fig)
flush(fname)

# Kruskal-Wallis: cluster_q18 x extras (Q1 incluido)
print('\n-- Kruskal-Wallis: clusters x perguntas extras --')
MIN_PAIS = 30
contagem_paises = df_com_cluster['Q1'].value_counts()
paises_validos  = contagem_paises[contagem_paises >= MIN_PAIS].index

extras_kw = EXTRAS_SPEARMAN + ['Q1']
res_kw = []
for ext in extras_kw:
    if ext == 'Q1':
        grupos = [df_com_cluster[df_com_cluster['cluster_q18'] == c]['Q1']
                  .map(lambda x: 1 if x in paises_validos else np.nan)
                  .dropna() for c in sorted(df_com_cluster['cluster_q18'].unique())]
        grupos = [g for g in grupos if len(g) >= 5]
    else:
        col = pd.to_numeric(df_com_cluster[ext], errors='coerce')
        grupos = [col[df_com_cluster['cluster_q18'] == c].dropna()
                  for c in sorted(df_com_cluster['cluster_q18'].unique())]
        grupos = [g for g in grupos if len(g) >= 5 and g.nunique() >= 2]

    if len(grupos) >= 2:
        try:
            stat, pvalue = kruskal(*grupos)
            res_kw.append({'Variavel': ext,
                           'H-statistic': round(stat, 3),
                           'p-value': round(pvalue, 4),
                           'Significativo (p<0.05)': 'Sim' if pvalue < 0.05 else 'Nao'})
        except:
            pass

df_kw = pd.DataFrame(res_kw).sort_values('H-statistic', ascending=False)
print(df_kw.to_string(index=False))

fname = 'etapa3_kruskal_cluster_x_extras.xlsx'
df_kw.to_excel(out(fname), index=False)
flush(fname)

# --- Resumo final -------------------------------------------------------------
print('\n==============================================')
print('ARQUIVOS GERADOS EM:')
print(OUTPUT_DIR)
for f in sorted(os.listdir(OUTPUT_DIR)):
    if f.endswith(('.xlsx', '.png')):
        print(f'  {f}')
print('==============================================')
