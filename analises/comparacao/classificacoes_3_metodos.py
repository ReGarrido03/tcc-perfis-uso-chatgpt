# Mesmo painel do gerar_classificacoes.py (A distribuicao, B intensidade media, C pizza, D radar), feito com o
# MESMO codigo para K-means, Gradient Boosting e Random Forest. Os numeros saem dos perfis ja gerados por cada
# algoritmo (nada e re-executado). Correcoes em relacao ao script original:
#   - nomes dos perfis do K-means iguais aos do TCC (o script original trocava "tecnico" e "escrita");
#   - nomes das tarefas do radar conforme o questionario (Q18a = Escrita academica ... Q18l = Programacao).
# Uso: python classificacoes_3_metodos.py <dataset_com_perfis_KM_GB_RF.csv> <pasta_saida>
import sys, os, textwrap
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec

CSV, SAIDA = sys.argv[1:3]
os.makedirs(SAIDA, exist_ok=True)
df = pd.read_csv(CSV, low_memory=False)
N = len(df)

Q18 = {'Q18a': 'Escrita acadêmica', 'Q18b': 'Escrita profissional', 'Q18c': 'Escrita criativa', 'Q18d': 'Revisão de textos',
       'Q18e': 'Geração de ideias', 'Q18f': 'Tradução', 'Q18g': 'Resumos', 'Q18h': 'Cálculos', 'Q18i': 'Apoio ao estudo',
       'Q18j': 'Assistência pessoal', 'Q18k': 'Apoio à pesquisa', 'Q18l': 'Programação'}
QC = list(Q18)

# mesmas cores do painel original do K-means, atribuidas pelo PAPEL do perfil (igual nos 3 algoritmos)
COR = {'super': '#d73027', 'moderado': '#74add1', 'textual': '#4575b4', 'baixo': '#a6d96a'}
METODOS = [
    ('K-means', 'kmeans', 'Perfil_KMeans', {
        'Super-usuários': ('Super-usuários', 'super'),
        'Estudo e uso técnico': ('Estudo e uso técnico', 'moderado'),
        'Textual, sem uso técnico': ('Textual, sem uso técnico', 'textual'),
        'Uso esporádico': ('Uso esporádico', 'baixo')}),
    ('Gradient Boosting', 'gradient_boosting', 'Perfil_GB', {
        'Super Usuário Intensivo': ('Super Usuário Intensivo', 'super'),
        'Usuário Moderado - uso diversificado': ('Moderado - uso diversificado', 'moderado'),
        'Usuário Moderado - foco em resumos de textos e brainstorming / ideias': ('Moderado - foco em resumos e ideias', 'textual'),
        'Usuário Básico / Esporádico': ('Básico / Esporádico', 'baixo')}),
    ('Random Forest', 'random_forest', 'Perfil_RF', {
        'Super-usuário': ('Super-usuário', 'super'),
        'Uso moderado diversificado': ('Uso moderado diversificado', 'moderado'),
        'Foco em resumos e geração de ideias': ('Foco em resumos e geração de ideias', 'textual'),
        'Uso baixo e uniforme': ('Uso baixo e uniforme', 'baixo')})]

def br(x, c=1): return f'{x:.{c}f}'.replace('.', ',')
def milhar(n): return f'{int(n):,}'.replace(',', '.')
def quebra(t, w=22): return textwrap.fill(t, w)

plt.rcParams.update({'font.family': 'DejaVu Sans'})
labels_radar = [quebra(v, 14) for v in Q18.values()]
angles = np.linspace(0, 2 * np.pi, len(QC), endpoint=False).tolist(); angles += angles[:1]
resumo = []

def barras_dist(ax, nomes, ns, pcts, cores, fs=10, xmax=9500):
    b = ax.barh(nomes, ns, color=cores, edgecolor='white', height=0.5)
    for bar, n, pct in zip(b, ns, pcts):
        ax.text(bar.get_width() + 60, bar.get_y() + bar.get_height() / 2, f'{milhar(n)}  ({br(pct)}%)', va='center', fontsize=fs)
    ax.set_xlim(0, xmax); ax.invert_yaxis(); ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

def barras_media(ax, nomes, medias, cores, fs=11):
    b = ax.barh(nomes, medias, color=cores, edgecolor='white', height=0.5)
    for bar, m in zip(b, medias):
        ax.text(bar.get_width() + 0.05, bar.get_y() + bar.get_height() / 2, br(m, 2), va='center', fontsize=fs, fontweight='bold')
    ax.axvline(x=3, color='gray', linestyle='--', linewidth=0.8, alpha=0.7, label='Neutro (3)')
    ax.set_xlim(0, 5.3); ax.legend(fontsize=9); ax.invert_yaxis()
    ax.spines['top'].set_visible(False); ax.spines['right'].set_visible(False)

def pizza(ax, pcts, cores, fs=10):
    _, _, at = ax.pie(pcts, colors=cores, autopct=lambda p: br(p) + '%', startangle=140, pctdistance=0.72,
                      wedgeprops=dict(edgecolor='white', linewidth=2))
    for a in at: a.set_fontsize(fs); a.set_fontweight('bold'); a.set_color('white')

def radar(ax, tab, nomes, cores, lw=1.8, fs=7.5, alpha=.10):
    for nome, cor in zip(nomes, cores):
        v = tab.loc[nome, QC].tolist(); v += v[:1]
        ax.plot(angles, v, 'o-', linewidth=lw, color=cor, label=nome, markersize=4); ax.fill(angles, v, alpha=alpha, color=cor)
    ax.set_xticks(angles[:-1]); ax.set_xticklabels(labels_radar, size=fs)
    ax.set_ylim(1, 5); ax.set_yticks([2, 3, 4, 5]); ax.set_yticklabels(['2', '3', '4', '5'], size=7, color='gray')
    ax.tick_params(axis='x', pad=8)

for titulo, slug, col, mapa in METODOS:
    s = df[col].map({k: v[0] for k, v in mapa.items()}); papel = {v[0]: v[1] for v in mapa.values()}
    assert s.notna().all(), titulo
    tab = df[QC].groupby(s).mean(); tab['media'] = tab[QC].mean(axis=1)
    tab = tab.sort_values('media', ascending=False)            # mesma ordem do original: maior uso no topo
    nomes = tab.index.tolist(); ns = s.value_counts().reindex(nomes).values
    pcts = ns / N * 100; medias = tab['media'].values; cores = [COR[papel[n]] for n in nomes]
    nomes_q = [quebra(n) for n in nomes]
    k = len(nomes); sup = f'Classificação de Perfis de Uso do ChatGPT  |  {titulo} k={k}  |  N={milhar(N)}'
    for n, v, p, m in zip(nomes, ns, pcts, medias): resumo.append({'Algoritmo': titulo, 'Perfil': n, 'n': v, '%': round(p, 1), 'Média Q18': round(m, 2)})

    # 1 - barras (distribuicao + media)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 6))
    fig.suptitle(f'Classificação de Perfis de Uso do ChatGPT\n{titulo} k={k}  |  N={milhar(N)} respondentes', fontsize=15, fontweight='bold', y=1.01)
    barras_dist(a1, nomes_q, ns, pcts, cores, fs=11, xmax=9000); a1.set_xlabel('Número de Respondentes', fontsize=11); a1.set_title('Distribuição por Perfil', fontsize=12)
    barras_media(a2, nomes_q, medias, cores, fs=12); a2.set_xlabel('Média Geral Q18 (escala 1-5)', fontsize=11); a2.set_title('Intensidade Média de Uso', fontsize=12)
    plt.tight_layout(); fig.savefig(os.path.join(SAIDA, f'{slug}_barras.png'), dpi=150, bbox_inches='tight'); plt.close(fig)

    # 2 - pizza
    fig, ax = plt.subplots(figsize=(10, 8)); pizza(ax, pcts, cores, fs=13)
    ax.legend(handles=[mpatches.Patch(color=c, label=f'{n} (N={milhar(v)})') for n, v, c in zip(nomes, ns, cores)],
              loc='lower center', bbox_to_anchor=(0.5, -0.14), fontsize=11, frameon=False)
    ax.set_title(f'Distribuição Percentual dos Perfis de Uso\nChatGPT - {titulo} k={k}', fontsize=14, fontweight='bold', pad=16)
    plt.tight_layout(); fig.savefig(os.path.join(SAIDA, f'{slug}_pizza.png'), dpi=150, bbox_inches='tight'); plt.close(fig)

    # 3 - radar
    fig, ax = plt.subplots(figsize=(11, 10), subplot_kw=dict(polar=True)); radar(ax, tab, nomes, cores, lw=2, fs=9.5, alpha=.12)
    ax.set_yticks([1, 2, 3, 4, 5]); ax.set_yticklabels(['1', '2', '3', '4', '5'], size=8, color='gray')
    ax.set_title(f'Perfil de Uso por Perfil - Q18a a Q18l ({titulo})\n(escala 1-5)', fontsize=13, fontweight='bold', pad=30)
    ax.legend(loc='upper right', bbox_to_anchor=(1.45, 1.15), fontsize=10, frameon=True)
    plt.tight_layout(); fig.savefig(os.path.join(SAIDA, f'{slug}_radar.png'), dpi=150, bbox_inches='tight'); plt.close(fig)

    # 4 - painel completo (mesma estrutura do original)
    fig = plt.figure(figsize=(18, 12)); gs = GridSpec(2, 2, figure=fig, hspace=0.50, wspace=0.38)
    a = fig.add_subplot(gs[0, 0]); barras_dist(a, nomes_q, ns, pcts, cores, fs=9.5); a.set_xlabel('Respondentes', fontsize=10)
    a.set_title('A. Distribuição por Perfil', fontsize=11, fontweight='bold')
    b = fig.add_subplot(gs[0, 1]); barras_media(b, nomes_q, medias, cores); b.set_xlabel('Média Q18 (1-5)', fontsize=10)
    b.set_title('B. Intensidade Média de Uso', fontsize=11, fontweight='bold')
    c = fig.add_subplot(gs[1, 0]); pizza(c, pcts, cores); c.set_title('C. Proporção dos Perfis (%)', fontsize=11, fontweight='bold')
    c.legend(handles=[mpatches.Patch(color=cc, label=n) for n, cc in zip(nomes, cores)], loc='lower center', bbox_to_anchor=(0.5, -0.17), fontsize=9, frameon=False)
    d = fig.add_subplot(gs[1, 1], polar=True); radar(d, tab, nomes, cores)
    d.set_title('D. Perfil de Uso por Perfil\n(radar Q18a-Q18l)', fontsize=11, fontweight='bold', pad=22)
    d.legend(loc='upper right', bbox_to_anchor=(1.62, 1.14), fontsize=8, frameon=True)
    fig.suptitle(sup, fontsize=14, fontweight='bold', y=1.0)
    fig.savefig(os.path.join(SAIDA, f'{slug}_painel_completo.png'), dpi=150, bbox_inches='tight'); plt.close(fig)

pd.DataFrame(resumo).to_excel(os.path.join(SAIDA, 'resumo_perfis_3_algoritmos.xlsx'), index=False)
print(pd.DataFrame(resumo).to_string(index=False))
