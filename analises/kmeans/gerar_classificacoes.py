import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import os

OUTPUT = os.path.dirname(os.path.abspath(__file__))  # pasta deste script

# Dados dos clusters
clusters_data = [
    ('Super-usuarios',         2963, 15.4, 3.85, '#d73027'),
    ('Perfil Escrita/Ideacao', 5257, 27.4, 2.95, '#74add1'),
    ('Perfil Tecnico/Estudo',  4860, 25.3, 2.51, '#4575b4'),
    ('Usuarios Esporadicos',   6099, 31.8, 1.71, '#a6d96a'),
]

# Ordena por media decrescente
clusters_data.sort(key=lambda x: x[3], reverse=True)
nomes  = [r[0] for r in clusters_data]
ns     = [r[1] for r in clusters_data]
pcts   = [r[2] for r in clusters_data]
medias = [r[3] for r in clusters_data]
cores  = [r[4] for r in clusters_data]

# ============================================================
# GRAFICO 1: Barras (distribuicao + media)
# ============================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
fig.suptitle('Classificacao de Perfis de Uso do ChatGPT\nK-means k=4  |  N=19.179 respondentes',
             fontsize=15, fontweight='bold', y=1.01)

bars1 = ax1.barh(nomes, ns, color=cores, edgecolor='white', height=0.55)
for bar, n, pct in zip(bars1, ns, pcts):
    label = "{:,}  ({:.1f}%)".format(n, pct)
    ax1.text(bar.get_width() + 80, bar.get_y() + bar.get_height()/2,
             label, va='center', fontsize=11, color='#333333')
ax1.set_xlabel('Numero de Respondentes', fontsize=11)
ax1.set_title('Distribuicao por Cluster', fontsize=12)
ax1.set_xlim(0, 9000)
ax1.invert_yaxis()
ax1.spines['top'].set_visible(False)
ax1.spines['right'].set_visible(False)

bars2 = ax2.barh(nomes, medias, color=cores, edgecolor='white', height=0.55)
for bar, m in zip(bars2, medias):
    ax2.text(bar.get_width() + 0.05, bar.get_y() + bar.get_height()/2,
             "{:.2f}".format(m), va='center', fontsize=12, fontweight='bold', color='#333333')
ax2.axvline(x=3, color='gray', linestyle='--', linewidth=0.8, alpha=0.6, label='Neutro (3)')
ax2.set_xlabel('Media Geral Q18 (escala 1-5)', fontsize=11)
ax2.set_title('Intensidade Media de Uso', fontsize=12)
ax2.set_xlim(0, 5.3)
ax2.legend(fontsize=9)
ax2.invert_yaxis()
ax2.spines['top'].set_visible(False)
ax2.spines['right'].set_visible(False)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT, 'classificacao_barras.png'), dpi=150, bbox_inches='tight')
plt.close()
print("classificacao_barras.png salvo")

# ============================================================
# GRAFICO 2: Pizza
# ============================================================
fig, ax = plt.subplots(figsize=(10, 8))
wedges, texts, autotexts = ax.pie(
    pcts, colors=cores, autopct='%1.1f%%',
    startangle=140, pctdistance=0.72,
    wedgeprops=dict(edgecolor='white', linewidth=2.5),
)
for at in autotexts:
    at.set_fontsize(13)
    at.set_fontweight('bold')
    at.set_color('white')
patches = [mpatches.Patch(color=cores[i], label="{} (N={:,})".format(nomes[i], ns[i]))
           for i in range(4)]
ax.legend(handles=patches, loc='lower center', bbox_to_anchor=(0.5, -0.12),
          fontsize=11, frameon=False)
ax.set_title('Distribuicao Percentual dos Perfis de Uso\nChatGPT - K-means k=4',
             fontsize=14, fontweight='bold', pad=16)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT, 'classificacao_pizza.png'), dpi=150, bbox_inches='tight')
plt.close()
print("classificacao_pizza.png salvo")

# ============================================================
# GRAFICO 3: Radar
# ============================================================
df_medias = pd.read_excel(
    os.path.join(OUTPUT, 'kmeans_clusters.xlsx'),
    sheet_name='Medias por Cluster', index_col=0
)

LABELS_Q18 = {
    "Q18a": "Buscar info", "Q18b": "Resumir",     "Q18c": "Responder",
    "Q18d": "Apoio emoc",  "Q18e": "Aprender",    "Q18f": "Calcular/prog",
    "Q18g": "Traducao",    "Q18h": "Feedback",    "Q18i": "Recomendar",
    "Q18j": "Escrever",    "Q18k": "Criar imagem","Q18l": "Outro",
}
COLS_Q18 = list(LABELS_Q18.keys())
short_labels = list(LABELS_Q18.values())

CORES_RADAR = {
    'Super-usuarios':         '#d73027',
    'Perfil-escrita-ideacao': '#74add1',
    'Perfil-tecnico-estudo':  '#4575b4',
    'Usuarios-esporadicos':   '#a6d96a',
}
DISPLAY_NAMES = {
    'Super-usuarios':         'Super-usuarios',
    'Perfil-escrita-ideacao': 'Perfil Escrita/Ideacao',
    'Perfil-tecnico-estudo':  'Perfil Tecnico/Estudo',
    'Usuarios-esporadicos':   'Usuarios Esporadicos',
}

N_ITEMS = len(COLS_Q18)
angles = np.linspace(0, 2 * np.pi, N_ITEMS, endpoint=False).tolist()
angles += angles[:1]

fig, ax = plt.subplots(figsize=(11, 10), subplot_kw=dict(polar=True))
for cl_raw in df_medias.index:
    if cl_raw not in CORES_RADAR:
        continue
    vals = [df_medias.loc[cl_raw, c] for c in COLS_Q18]
    vals += vals[:1]
    cor = CORES_RADAR[cl_raw]
    nome = DISPLAY_NAMES[cl_raw]
    ax.plot(angles, vals, 'o-', linewidth=2, color=cor, label=nome)
    ax.fill(angles, vals, alpha=0.12, color=cor)

ax.set_xticks(angles[:-1])
ax.set_xticklabels(short_labels, size=10)
ax.set_ylim(1, 5)
ax.set_yticks([1, 2, 3, 4, 5])
ax.set_yticklabels(['1', '2', '3', '4', '5'], size=8, color='gray')
ax.set_title('Perfil de Uso por Cluster - Q18a a Q18l\n(escala 1-5)',
             fontsize=13, fontweight='bold', pad=24)
ax.legend(loc='upper right', bbox_to_anchor=(1.38, 1.15), fontsize=10, frameon=True)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT, 'classificacao_radar.png'), dpi=150, bbox_inches='tight')
plt.close()
print("classificacao_radar.png salvo")

# ============================================================
# GRAFICO 4: Painel completo (todos os 3 em 1)
# ============================================================
fig = plt.figure(figsize=(18, 12))
gs = GridSpec(2, 2, figure=fig, hspace=0.40, wspace=0.35)

# Painel A: barras distribuicao
ax_a = fig.add_subplot(gs[0, 0])
b1 = ax_a.barh(nomes, ns, color=cores, edgecolor='white', height=0.5)
for bar, n, pct in zip(b1, ns, pcts):
    lbl = "{:,}  ({:.1f}%)".format(n, pct)
    ax_a.text(bar.get_width() + 60, bar.get_y() + bar.get_height()/2,
              lbl, va='center', fontsize=9.5)
ax_a.set_xlabel('Respondentes', fontsize=10)
ax_a.set_title('A. Distribuicao por Cluster', fontsize=11, fontweight='bold')
ax_a.set_xlim(0, 9500)
ax_a.invert_yaxis()
ax_a.spines['top'].set_visible(False)
ax_a.spines['right'].set_visible(False)

# Painel B: media
ax_b = fig.add_subplot(gs[0, 1])
b2 = ax_b.barh(nomes, medias, color=cores, edgecolor='white', height=0.5)
for bar, m in zip(b2, medias):
    ax_b.text(bar.get_width() + 0.05, bar.get_y() + bar.get_height()/2,
              "{:.2f}".format(m), va='center', fontsize=11, fontweight='bold')
ax_b.axvline(x=3, color='gray', linestyle='--', linewidth=0.8, alpha=0.7, label='Neutro (3)')
ax_b.set_xlabel('Media Q18 (1-5)', fontsize=10)
ax_b.set_title('B. Intensidade Media de Uso', fontsize=11, fontweight='bold')
ax_b.set_xlim(0, 5.3)
ax_b.legend(fontsize=9)
ax_b.invert_yaxis()
ax_b.spines['top'].set_visible(False)
ax_b.spines['right'].set_visible(False)

# Painel C: pizza
ax_c = fig.add_subplot(gs[1, 0])
wedges2, texts2, autotexts2 = ax_c.pie(
    pcts, colors=cores, autopct='%1.1f%%', startangle=140, pctdistance=0.72,
    wedgeprops=dict(edgecolor='white', linewidth=2),
)
for at in autotexts2:
    at.set_fontsize(10); at.set_fontweight('bold'); at.set_color('white')
ax_c.set_title('C. Proporcao dos Perfis (%)', fontsize=11, fontweight='bold')
ptchs = [mpatches.Patch(color=cores[i], label=nomes[i]) for i in range(4)]
ax_c.legend(handles=ptchs, loc='lower center', bbox_to_anchor=(0.5, -0.15),
            fontsize=9, frameon=False)

# Painel D: radar
ax_d = fig.add_subplot(gs[1, 1], polar=True)
for cl_raw in df_medias.index:
    if cl_raw not in CORES_RADAR:
        continue
    vals = [df_medias.loc[cl_raw, c] for c in COLS_Q18]
    vals += vals[:1]
    ax_d.plot(angles, vals, 'o-', linewidth=1.8,
              color=CORES_RADAR[cl_raw], label=DISPLAY_NAMES[cl_raw])
    ax_d.fill(angles, vals, alpha=0.10, color=CORES_RADAR[cl_raw])
ax_d.set_xticks(angles[:-1])
ax_d.set_xticklabels(short_labels, size=7.5)
ax_d.set_ylim(1, 5)
ax_d.set_yticks([2, 3, 4, 5])
ax_d.set_yticklabels(['2', '3', '4', '5'], size=7, color='gray')
ax_d.set_title('D. Perfil de Uso por Cluster\n(radar Q18a-Q18l)', fontsize=11,
               fontweight='bold', pad=18)
ax_d.legend(loc='upper right', bbox_to_anchor=(1.48, 1.12), fontsize=8, frameon=True)

fig.suptitle('Classificacao de Perfis de Uso do ChatGPT  |  K-means k=4  |  N=19.179',
             fontsize=14, fontweight='bold', y=1.01)
plt.savefig(os.path.join(OUTPUT, 'classificacao_painel_completo.png'), dpi=150, bbox_inches='tight')
plt.close()
print("classificacao_painel_completo.png salvo")

print("\nPasta:", OUTPUT)
print("Arquivos:", os.listdir(OUTPUT))
