"""07 - Figuras novas da versão 18 do artigo: fluxograma da metodologia (Figura 1), grupos naturais x contínuo (Figura 6) e
classificadores com protocolo comum (Figura 10). Lê os resultados dos scripts 02 e 06 e salva as figuras na pasta figuras.
Largura final de 16 cm (6,3 pol.), 600 dpi, no estilo das demais figuras do artigo.
Uso: python 07_figuras_novas.py   (segundos)"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from config import RESULTADOS as WORK, FIGURAS as OUT
TXT, TXT2, GRADE, FUNDO = '#0b0b0b', '#52514e', '#e5e4e0', '#ffffff'
AZUL, CINZA = '#2a5ea8', '#b8b6ae'
COR_GB, COR_RF, COR_KM = '#e87ba4', '#eda100', '#008300'
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7.5, 'axes.edgecolor': GRADE, 'axes.labelcolor': TXT2,
                     'xtick.color': TXT2, 'ytick.color': TXT2, 'axes.titlesize': 8, 'axes.titleweight': 'bold',
                     'axes.titlecolor': TXT, 'axes.grid': True, 'grid.color': GRADE, 'grid.linewidth': .5, 'axes.axisbelow': True,
                     'axes.spines.top': False, 'axes.spines.right': False, 'figure.facecolor': FUNDO, 'axes.facecolor': FUNDO,
                     'legend.frameon': False, 'axes.titlelocation': 'left'})
br = lambda v, c=2: f'{v:.{c}f}'.replace('.', ',')
W = 6.3

# ----------------------------------------------------------------------------- 1. fluxograma
def fluxograma():
    from matplotlib.font_manager import FontProperties, findSystemFonts
    def fonte(arquivo, negrito, tam):                       # DejaVu Sans Condensed; sem ela, a DejaVu Sans do matplotlib, menor
        for f in findSystemFonts():
            if os.path.basename(f) == arquivo: return FontProperties(fname=f, size=tam)
        return FontProperties(family='DejaVu Sans', weight='bold' if negrito else 'normal', size=tam * .9)
    FB, FR = fonte('DejaVuSansCondensed-Bold.ttf', True, 7.1), fonte('DejaVuSansCondensed.ttf', False, 6.5)
    fig = plt.figure(figsize=(W, 2.95)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 100); ax.set_ylim(0, 47); ax.axis('off')
    rend = fig.canvas.get_renderer(); larg_pt = lambda t, fp: ax.text(0, 0, t, fontproperties=fp).get_window_extent(rend).width / fig.dpi * 72
    excesso = []
    def caixa(x, y, w, h, titulo, linhas, chips=None):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=1.1', fc='#f6f5f2', ec=TXT2, lw=.8))
        disp = (w - 1.9) / 100 * W * 72
        for t, fp, extra in [(titulo, FB, 0)] + [(l, FR, 0) for l in linhas] + [(n, FR, 3.0 / 100 * W * 72) for _, n in (chips or [])]:
            if larg_pt(t, fp) + extra > disp: excesso.append((t, round(larg_pt(t, fp) + extra - disp, 1)))
        ax.text(x + 1.0, y + h - 2.2, titulo, fontproperties=FB, color=TXT, va='top')
        yy = y + h - 7.0
        for ln in linhas:
            ax.text(x + 1.0, yy, ln, fontproperties=FR, color='#2f2e2b', va='top'); yy -= 3.4
        for cor, nome in (chips or []):
            ax.add_patch(FancyBboxPatch((x + 1.3, yy - 2.0), 1.8, 1.8, boxstyle='round,pad=0,rounding_size=.35', fc=cor, ec='none'))
            ax.text(x + 4.0, yy - 1.1, nome, fontproperties=FR, color='#2f2e2b', va='center'); yy -= 3.4
    def seta(x0, y0, x1, y1):
        ax.annotate('', xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle='-|>', color=TXT2, lw=.9, mutation_scale=7, shrinkA=0, shrinkB=0))
    m, g1, g2 = .5, 2.2, 3.0
    w1 = (100 - 2 * m - 3 * g1) / 4; w2 = (100 - 2 * m - 2 * g2) / 3
    y1, h1 = 28.0, 18.4; xs = [m + i * (w1 + g1) for i in range(4)]
    caixa(xs[0], y1, w1, h1, '3.1 Base de dados', ['Global ChatGPT Student', 'Survey 2024–2025', '22.963 respostas, 155 países'])
    caixa(xs[1], y1, w1, h1, '3.2 Tratamento dos dados', ['Idade convertida em anos', 'Renda do país (Banco Mundial)', '19.179 com a Q18 completa'])
    caixa(xs[2], y1, w1, h1, '3.3 Análise exploratória', ['Perfil da amostra', 'Frequência e tarefas de uso', 'Percepções de ganho'])
    caixa(xs[3], y1, w1, h1, '3.4 Análise de correlação', ['Tau-b de Kendall (principal)', 'Spearman (verificação)', 'Matrizes completa e focal'])
    for i in range(3): seta(xs[i] + w1, y1 + h1 / 2, xs[i + 1], y1 + h1 / 2)
    y2, h2 = .6, 22.6; xs2 = [m + i * (w2 + g2) for i in range(3)]
    caixa(xs2[0], y2, w2, h2, '3.5 Construção dos perfis', ['Doze tarefas da Q18, quatro perfis'],
          chips=[(COR_KM, 'K-means'), (COR_GB, 'Gradient Boosting (real × sintético)'), (COR_RF, 'Random Forest (real × sintético)')])
    caixa(xs2[1], y2, w2, h2, '3.6 Validação dos perfis', ['Base Iris, de grupos conhecidos', 'Grupos naturais × base contínua', 'Estabilidade em cinco execuções', 'Análise sem a amostra colombiana'])
    caixa(xs2[2], y2, w2, h2, '3.7 Relação entre perfis e questões', ['Análise comum (V de Cramér)', 'Classificadores com protocolo comum', 'Regressões logística e linear'])
    for i in range(2): seta(xs2[i] + w2, y2 + h2 / 2, xs2[i + 1], y2 + h2 / 2)
    xm = xs[3] + w1 / 2; ymid = (y1 + y2 + h2) / 2
    ax.plot([xm, xm], [y1, ymid], color=TXT2, lw=.9, solid_capstyle='butt'); ax.plot([xm, xs2[0] + w2 / 2], [ymid, ymid], color=TXT2, lw=.9)
    seta(xs2[0] + w2 / 2, ymid, xs2[0] + w2 / 2, y2 + h2)
    for t in list(ax.texts):
        if t.get_position() == (0, 0): t.remove()
    print('textos que não cabem:', excesso)
    fig.savefig(os.path.join(OUT, 'fig_fluxograma.png'), dpi=600); plt.close(fig)

# ----------------------------------------------------------------------------- 2. grupos naturais x continuo
def grupos_naturais():
    r = json.load(open(os.path.join(WORK, 'modelo_nulo_estabilidade.json')))
    fig, axs = plt.subplots(1, 3, figsize=(W, 2.5), gridspec_kw={'width_ratios': [1.15, 1, 1], 'wspace': .38})
    ks = ['2', '3', '4', '5', '6']; real = [r['km_real'][k] for k in ks]; nulo = [np.mean([r[f'km_nulo{i}'][k] for i in range(3)]) for k in ks]
    ax = axs[0]; x = np.arange(len(ks))
    ax.plot(x, nulo, color=CINZA, lw=2, marker='s', ms=5, mec=FUNDO, mew=1.2, label='Base contínua simulada, sem grupos', zorder=2)
    ax.plot(x, real, color=AZUL, lw=2, marker='o', ms=5, mec=FUNDO, mew=1.2, label='Base real', zorder=3)
    ax.set_xticks(x, ks); ax.set_ylim(0, .27); ax.set_yticks([0, .05, .10, .15, .20, .25], ['0', '0,05', '0,10', '0,15', '0,20', '0,25'])
    ax.set_xlabel('Número de perfis (k)'); ax.set_title('(a) K-means:\nsilhueta'); ax.grid(axis='x', visible=False)
    for j, (ax, chave, tit, lim, fmt) in enumerate([(axs[1], 'sil', '(b) Gradient Boosting:\nsilhueta', .30, 2), (axs[2], 'ari', '(c) Gradient Boosting:\nestabilidade', 1.0, 2)]):
        kk = ['3', '4', '5']; xx = np.arange(3); bw = .34
        for s, (tag, cor) in enumerate([('gb_real', AZUL), ('gb_nulo0', CINZA)]):
            v = [r[tag][k][f'{chave}_mean'] for k in kk]; e = [r[tag][k][f'{chave}_sd'] for k in kk]
            pos = xx + (s - .5) * (bw + .07)
            ax.bar(pos, v, width=bw, color=cor, yerr=e, error_kw={'lw': .7, 'ecolor': TXT2, 'capsize': 1.6}, zorder=2)
            for p_, v_, e_ in zip(pos, v, e): ax.text(p_, v_ + e_ + lim * .02, br(v_, fmt), ha='center', fontsize=6.0, color=TXT)
        ax.set_xticks(xx, kk); ax.set_ylim(0, lim); ax.set_xlabel('Número de perfis (k)'); ax.set_title(tit); ax.grid(axis='x', visible=False)
        if chave == 'sil': ax.set_yticks([0, .1, .2, .3], ['0', '0,10', '0,20', '0,30'])
        else: ax.set_yticks([0, .25, .5, .75, 1], ['0', '0,25', '0,50', '0,75', '1'])
    axs[2].set_ylabel('ARI médio entre execuções', fontsize=6.8); axs[0].set_ylabel('Silhueta', fontsize=6.8); axs[1].set_ylabel('Silhueta média', fontsize=6.8)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h[::-1], l[::-1], loc='upper center', ncol=2, bbox_to_anchor=(.5, 1.01), fontsize=7, handlelength=2.2)
    fig.subplots_adjust(left=.075, right=.995, top=.76, bottom=.16)
    fig.savefig(os.path.join(OUT, 'fig_grupos_naturais.png'), dpi=600); plt.close(fig)

# ----------------------------------------------------------------------------- 3. classificadores
def classificadores():
    from matplotlib.lines import Line2D
    c = json.load(open(os.path.join(WORK, 'classificadores_protocolo_comum.json'))); m = pd.DataFrame(c['metricas']); im = pd.DataFrame(c['importancia'])
    alvos = ['Perfil_KMeans', 'Perfil_GB', 'Perfil_RF']; rot = ['K-means', 'Gradient\nBoosting', 'Random\nForest']
    fig = plt.figure(figsize=(W, 2.75)); gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.45], wspace=.5)
    ax = fig.add_subplot(gs[0]); xx = np.arange(3); bw = .34
    for s_, (clf, cor, nome) in enumerate([('GB', COR_GB, 'Gradient Boosting'), ('RF', COR_RF, 'Random Forest')]):
        v = [m[(m.alvo == a_) & (m.classificador == clf)]['acuracia_bal'].iloc[0] for a_ in alvos]
        pos = xx + (s_ - .5) * (bw + .08); ax.bar(pos, v, width=bw, color=cor, label=f'Classificador {nome}', zorder=2)
        for p_, v_ in zip(pos, v): ax.text(p_, v_ + .008, br(v_, 3), ha='center', fontsize=5.7, color=TXT)
    ax.axhline(.25, color=TXT2, lw=.9, ls='--', zorder=3)
    ax.set_xticks(xx, rot, fontsize=6.6); ax.set_xlabel('Perfis previstos', fontsize=6.8); ax.set_xlim(-.6, 2.6)
    ax.set_ylim(0, .45); ax.set_yticks([0, .1, .2, .3, .4], ['0', '0,10', '0,20', '0,30', '0,40'])
    ax.set_ylabel('Acurácia balanceada (teste)', fontsize=6.8); ax.grid(axis='x', visible=False); ax.set_title('(a) Desempenho')
    h, l = ax.get_legend_handles_labels(); h.append(Line2D([], [], color=TXT2, lw=.9, ls='--')); l.append('Acaso (0,25)')
    fig.legend(h, l, loc='upper center', ncol=3, bbox_to_anchor=(.5, 1.0), fontsize=6.8, handlelength=1.8)
    nomes_q = {'Q1': 'País (Q1)', 'Q13': 'Outras IAs (Q13)', 'Q2': 'Gênero (Q2)', 'Q3': 'Idade (Q3)', 'Q6': 'Instituição (Q6)',
               'Q39': 'Status econômico (Q39)', 'Q38': 'Trabalho (Q38)', 'Q37': 'Auxílio (Q37)', 'Q36': 'Moradia (Q36)'}
    piv = im.pivot_table(index='questao', columns=['alvo', 'classificador'], values='queda') * 100
    piv = piv[[(a_, k) for a_ in alvos for k in ('GB', 'RF')]]; piv = piv.loc[piv.mean(axis=1).sort_values(ascending=False).index]
    ax = fig.add_subplot(gs[1]); M = piv.values
    ax.imshow(np.clip(M, 0, None), cmap='Blues', vmin=0, vmax=7.5, aspect='auto')
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]; t = '0,0' if abs(v) < .05 else br(v, 1).replace('-', '−')
            ax.text(j, i, t, ha='center', va='center', fontsize=6.2, color='white' if v > 3.8 else TXT)
    ax.set_yticks(range(len(piv)), [nomes_q[q] for q in piv.index], fontsize=6.6)
    ax.set_xticks(range(6), ['GB', 'RF'] * 3, fontsize=6.4); ax.tick_params(length=0); ax.grid(False)
    for sp in ax.spines.values(): sp.set_visible(False)
    for j, t in enumerate(['K-means', 'Gradient Boosting', 'Random Forest']):
        ax.text(2 * j + .5, -.85, t, ha='center', va='bottom', fontsize=6.4, color=TXT2)
    for x in (1.5, 3.5): ax.axvline(x, color=FUNDO, lw=2.2)
    ax.set_title('(b) Importância de cada questão (p.p.)', pad=13)
    fig.subplots_adjust(left=.085, right=.995, top=.80, bottom=.17)
    fig.savefig(os.path.join(OUT, 'fig_classificadores.png'), dpi=600); plt.close(fig)

fluxograma(); grupos_naturais(); classificadores(); print('figuras salvas em', OUT)
