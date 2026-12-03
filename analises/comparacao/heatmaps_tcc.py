# Mapas de calor das medias da Q18 por perfil - mesmo estilo para K-means, Gradient Boosting e Random Forest
# Uso: python heatmaps_tcc.py <dataset_com_perfis_KM_GB_RF.csv> <pasta_saida>
# Todas as medias e tamanhos sao calculados da base (coluna Perfil_KMeans, Perfil_GB e Perfil_RF).
import sys, os
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt, seaborn as sns

CSV, SAIDA = sys.argv[1:3]
os.makedirs(SAIDA, exist_ok=True)

Q18 = {'Q18a': 'Escrita acadêmica', 'Q18b': 'Escrita profissional', 'Q18c': 'Escrita criativa', 'Q18d': 'Revisão de textos',
       'Q18e': 'Geração de ideias', 'Q18f': 'Tradução', 'Q18g': 'Resumos', 'Q18h': 'Cálculos', 'Q18i': 'Apoio ao estudo',
       'Q18j': 'Assistência pessoal', 'Q18k': 'Apoio à pesquisa', 'Q18l': 'Programação'}
QC = list(Q18)

def br(x, casas=2): return f'{x:.{casas}f}'.replace('.', ',')
def milhar(n): return f'{n:,}'.replace(',', '.')

# ---------- os 3 algoritmos: calculados a partir da base com os perfis de cada aluno ----------
df = pd.read_csv(CSV, low_memory=False)
def tabela(col, ordem):
    t = df.groupby(col)[QC].mean().reindex(ordem)
    return t, df[col].value_counts().reindex(ordem)
# K-means (perfil oficial de cada aluno, kmeans_perfil_por_aluno.xlsx)
KM, KM_N = tabela('Perfil_KMeans', ['Uso esporádico', 'Textual, sem uso técnico', 'Estudo e uso técnico', 'Super-usuários'])
# Gradient Boosting v2 (4 perfis, escolhidos pela silhueta no pipeline do autor)
GB, GB_N = tabela('Perfil_GB', ['Usuário Básico / Esporádico', 'Usuário Moderado - foco em resumos de textos e brainstorming / ideias',
                                'Usuário Moderado - uso diversificado', 'Super Usuário Intensivo'])
GB.index = GB_N.index = ['Básico / Esporádico', 'Moderado - foco em\nresumos e ideias', 'Moderado - uso\ndiversificado', 'Super Usuário Intensivo']
RF, RF_N = tabela('Perfil_RF', ['Uso baixo e uniforme', 'Foco em resumos e geração de ideias', 'Uso moderado diversificado', 'Super-usuário'])
RF.index = RF_N.index = ['Uso baixo e uniforme', 'Foco em resumos e\ngeração de ideias', 'Uso moderado\ndiversificado', 'Super-usuário']

METODOS = [('K-means (k = 4)', KM, KM_N, 'kmeans'), ('Gradient Boosting (k = 4)', GB, GB_N, 'gradient_boosting'),
           ('Random Forest (k = 4)', RF, RF_N, 'random_forest')]

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 9, 'axes.edgecolor': 'white'})
LINHA = .62          # altura (pol.) de cada perfil, igual em todas as figuras

def desenhar(ax, t, n, cbar_ax=None, xlabels=True):
    tot = n.sum()
    rot_y = [f'{nome}\n(n = {milhar(v)}; {br(v / tot * 100, 1)}%)'
             for nome, v in zip(t.index, n)]
    annot = t.map(br) if hasattr(t, 'map') else t.applymap(br)
    sns.heatmap(t, annot=annot, fmt='', cmap='Blues', vmin=1, vmax=5, ax=ax, linewidths=1.5, linecolor='white',
                cbar=cbar_ax is not None, cbar_ax=cbar_ax, cbar_kws={'label': 'Média (1 = nunca, 5 = sempre)', 'ticks': [1, 2, 3, 4, 5]},
                annot_kws={'size': 8.5})
    ax.set_yticklabels(rot_y, rotation=0, fontsize=8.5, color='#3a3a3a', ha='right', linespacing=1.25)
    ax.set_ylabel(''); ax.set_xlabel('')
    if xlabels:
        ax.set_xticklabels([Q18[c] for c in QC], rotation=45, ha='right', fontsize=8.5, color='#3a3a3a', rotation_mode='anchor')
    else:
        ax.set_xticklabels([])
    ax.tick_params(length=3, color='#888888')

# ---------- 1 figura por metodo (mesmo tamanho de celula) ----------
for titulo, t, n, slug in METODOS:
    fig = plt.figure(figsize=(9.6, LINHA * len(t) + 1.55))
    ax = fig.add_axes([.2, 1.5 / (LINHA * len(t) + 1.55), .72, LINHA * len(t) / (LINHA * len(t) + 1.55)])
    cax = fig.add_axes([.935, ax.get_position().y0, .012, ax.get_position().height])
    desenhar(ax, t, n, cbar_ax=cax)
    fig.savefig(os.path.join(SAIDA, f'mapa_calor_Q18_{slug}.png'), dpi=300, bbox_inches='tight', facecolor='white')
    plt.close(fig)

# ---------- painel com os 3 metodos ----------
alturas = [len(t) for _, t, _, _ in METODOS]
fig, axs = plt.subplots(3, 1, figsize=(9.6, LINHA * sum(alturas) + 3.3),
                        gridspec_kw={'height_ratios': alturas, 'hspace': .32})
fig.subplots_adjust(left=.2, right=.92, top=.95, bottom=.13)
cax = fig.add_axes([.935, .35, .012, .45])
for i, (ax, (titulo, t, n, _)) in enumerate(zip(axs, METODOS)):
    desenhar(ax, t, n, cbar_ax=cax if i == 0 else None, xlabels=i == 2)
    ax.set_title(titulo, loc='left', fontsize=10, fontweight='bold', color='#1a1a1a', pad=6)
fig.savefig(os.path.join(SAIDA, 'mapa_calor_Q18_comparacao_3_metodos.png'), dpi=300, bbox_inches='tight', facecolor='white')
plt.close(fig)

# tabela com os valores
with pd.ExcelWriter(os.path.join(SAIDA, 'medias_Q18_por_perfil_3_metodos.xlsx')) as w:
    for titulo, t, n, slug in METODOS:
        out = t.rename(columns=Q18).round(2); out.index = [i.replace('\n', ' ') for i in out.index]
        out.insert(0, '%', (n / n.sum() * 100).round(1).values); out.insert(0, 'n', n.values)
        out['Média geral'] = t.mean(axis=1).round(2).values
        out.to_excel(w, sheet_name=slug[:31])
print('ok')
