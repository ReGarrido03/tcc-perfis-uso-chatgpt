# Perfis de uso do ChatGPT (K-means, Gradient Boosting, Random Forest) x variaveis socioeconomicas
# Uso: python socioeconomico.py <dataset_com_perfis_KM_GB_RF.csv> <pasta_saida>
import sys, os, warnings
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from scipy.stats import chi2_contingency, norm
warnings.filterwarnings('ignore')

CSV, SAIDA = sys.argv[1:3]
DESC, REG = os.path.join(SAIDA, 'A_descritivo'), os.path.join(SAIDA, 'B_regressao')
for p in (DESC, REG): os.makedirs(p, exist_ok=True)

# ============================ ESTILO ==========================================
TXT, TXT2, GRADE, FUNDO = '#0b0b0b', '#52514e', '#e5e4e0', '#ffffff'
plt.rcParams.update({'font.size': 9, 'font.family': 'DejaVu Sans', 'axes.edgecolor': GRADE, 'axes.labelcolor': TXT2,
                     'xtick.color': TXT2, 'ytick.color': TXT2, 'axes.titlesize': 10.5, 'axes.titleweight': 'bold',
                     'axes.titlecolor': TXT, 'axes.grid': True, 'grid.color': GRADE, 'grid.linewidth': .6,
                     'axes.axisbelow': True, 'axes.spines.top': False, 'axes.spines.right': False,
                     'figure.facecolor': FUNDO, 'axes.facecolor': FUNDO, 'legend.frameon': False})
COR_PAPEL = {'baixo': '#2a78d6', 'textual': '#1baf7a', 'moderado': '#6250d6', 'super': '#eb6834'}
MET_KM, MET_GB, MET_RF = 'K-means (k=4)', 'Gradient Boosting (k=4)', 'Random Forest (k=4)'
COR_MET = {MET_KM: '#008300', MET_GB: '#e87ba4', MET_RF: '#eda100'}
MARC_MET = {MET_KM: 'o', MET_GB: 's', MET_RF: '^'}
SEQ = {2: ['#86b6ef', '#1c5cab'], 3: ['#9ec5f4', '#3987e5', '#104281'], 4: ['#b7d3f6', '#6da7ec', '#256abf', '#0d366b'],
       5: ['#cde2fb', '#86b6ef', '#3987e5', '#1c5cab', '#0d366b'], 6: ['#cde2fb', '#9ec5f4', '#6da7ec', '#3987e5', '#1c5cab', '#0d366b']}
DIV5 = ['#d95926', '#f3a77f', '#d9d8d4', '#86b6ef', '#1c5cab']          # abaixo da media = laranja, acima = azul
CAT = ['#eda100', '#e87ba4', '#008300', '#e34948']      # categorias nominais: evita as cores dos perfis
NEUTRO = '#d9d8d4'
DIVERG = LinearSegmentedColormap.from_list('div', ['#1c5cab', '#f0efec', '#d95926'])

def salvar(fig, pasta, nome): fig.savefig(os.path.join(pasta, nome), dpi=200, bbox_inches='tight'); plt.close(fig)
def br(x, c=1): return f'{x:.{c}f}'.replace('.', ',')
def milhar(n): return f'{int(n):,}'.replace(',', '.')
def cor_texto(hexc):
    r, g, b = to_rgb(hexc); return 'white' if (.2126 * r + .7152 * g + .0722 * b) < .55 else TXT

# ============================ DADOS ===========================================
df = pd.read_csv(CSV, low_memory=False)
N = len(df)

# --- perfis JA GERADOS pelos scripts do autor (nada e re-executado aqui) e papel de cada um
#     coluna no CSV -> [(rotulo no arquivo, nome exibido, papel)]
PERFIS_TODOS = {
    MET_KM: ('Perfil_KMeans', [('Uso esporádico', 'Uso esporádico', 'baixo'),
                               ('Textual, sem uso técnico', 'Textual, sem uso técnico', 'textual'),
                               ('Estudo e uso técnico', 'Estudo e uso técnico', 'moderado'),
                               ('Super-usuários', 'Super-usuários', 'super')]),
    MET_GB: ('Perfil_GB', [('Usuário Básico / Esporádico', 'Básico / Esporádico', 'baixo'),
                           ('Usuário Moderado - foco em resumos de textos e brainstorming / ideias', 'Moderado - foco em resumos e ideias', 'textual'),
                           ('Usuário Moderado - uso diversificado', 'Moderado - uso diversificado', 'moderado'),
                           ('Super Usuário Intensivo', 'Super Usuário Intensivo', 'super')]),
    MET_RF: ('Perfil_RF', [('Uso baixo e uniforme', 'Uso baixo e uniforme', 'baixo'),
                           ('Foco em resumos e geração de ideias', 'Foco em resumos e geração de ideias', 'textual'),
                           ('Uso moderado diversificado', 'Uso moderado diversificado', 'moderado'),
                           ('Super-usuário', 'Super-usuário', 'super')])}
PERFIS = {m: v for m, v in PERFIS_TODOS.items() if v[0] in df.columns}     # K-means entra quando a coluna existir
METODOS = list(PERFIS); NM = len(METODOS)
print('Métodos incluídos:', METODOS)
ORDEM, CORES, COL = {}, {}, {}
for m, (col, lst) in PERFIS.items():
    COL[m] = 'P_' + col
    df[COL[m]] = df[col].map({a: b for a, b, _ in lst})
    ORDEM[m] = [b for _, b, _ in lst]; CORES[m] = [COR_PAPEL[p] for _, _, p in lst]
    assert df[COL[m]].notna().all(), m

# --- renda do pais de cidadania (Q1): classificacao do Banco Mundial, ano fiscal 2027 (RNB per capita 2025)
RENDA = {
 'Baixa': ['Afghanistan', 'Burkina Faso', 'Congo Democratic Republic of', 'Eritrea', 'Ethiopia', 'Gambia', 'Guinea-Bissau',
           'Korea North', 'Malawi', 'Mali', 'Mozambique', 'Rwanda', 'Sierra Leone', 'South Sudan', 'Sudan', 'Syria', 'Uganda', 'Yemen'],
 'Média-baixa': ['Angola', 'Bangladesh', 'Cambodia', 'Cameroon', 'Congo', 'Cote d’Ivoire', 'Egypt', 'Swaziland', 'Ghana', 'Haiti',
                 'Honduras', 'India', 'Kenya', 'Kiribati', 'Kyrgyzstan', 'Lebanon', 'Lesotho', 'Mauritania', 'Morocco',
                 'Myanmar (Burma)', 'Namibia', 'Nepal', 'Nicaragua', 'Nigeria', 'Pakistan', 'Sao Tome & Principe', 'Senegal',
                 'Solomon Islands', 'Tajikistan', 'Tanzania', 'East Timor', 'Tunisia', 'Uzbekistan', 'Vanuatu', 'Venezuela',
                 'Palestinian State*', 'Zambia', 'Zimbabwe'],
 'Média-alta': ['Albania', 'Algeria', 'Argentina', 'Armenia', 'Azerbaijan', 'Belarus', 'Bosnia & Herzegovina', 'Botswana', 'Brazil',
                'Cape Verde', 'China', 'Colombia', 'Cuba', 'Dominica', 'Dominican Republic', 'Ecuador', 'El Salvador', 'Fiji',
                'Georgia', 'Guatemala', 'Indonesia', 'Iran', 'Iraq', 'Jamaica', 'Jordan', 'Kazakhstan', 'Kosovo', 'Malaysia',
                'Mexico', 'Moldova', 'Montenegro', 'Macedonia', 'Paraguay', 'Peru', 'The Philippines', 'Serbia', 'South Africa',
                'Sri Lanka', 'Thailand', 'Turkey', 'Turkmenistan', 'Ukraine', 'Vietnam'],
 'Alta': ['Andorra', 'Antigua & Barbuda', 'Australia', 'Austria', 'Bahrain', 'Belgium', 'Bulgaria', 'Canada', 'Chile', 'Costa Rica',
          'Croatia', 'Cyprus', 'Czech Republic', 'Estonia', 'Finland', 'France', 'Germany', 'Greece', 'Hungary', 'Iceland', 'Israel',
          'Italy', 'Japan', 'Korea South', 'Kuwait', 'Latvia', 'Liechtenstein', 'Lithuania', 'Luxembourg', 'The Netherlands',
          'New Zealand', 'Norway', 'Oman', 'Panama', 'Poland', 'Portugal', 'Qatar', 'Romania', 'Russia', 'Saudi Arabia',
          'Singapore', 'Slovakia', 'Slovenia', 'Spain', 'Sweden', 'Switzerland', 'Taiwan', 'United Arab Emirates',
          'United Kingdom', 'United States of America']}
mapa_renda = {p: g for g, ps in RENDA.items() for p in ps}
sem = sorted(set(df['Q1'].dropna()) - set(mapa_renda) - {'Other:'})
assert not sem, f'Paises sem classificacao: {sem}'
df['renda4'] = df['Q1'].map(mapa_renda)
df['renda'] = df['renda4'].replace({'Baixa': 'Baixa ou média-baixa', 'Média-baixa': 'Baixa ou média-baixa'})

# --- demais variaveis (codigos do questionario Global ChatGPT Student Survey)
df['idade'] = pd.cut(df['Q3_limpa'], [0, 20, 23, 26, 30, 40, 200], labels=['Até 20', '21-23', '24-26', '27-30', '31-40', '41 ou mais']).astype(object)
MAP = {'Q2': {1: 'Masculino', 2: 'Feminino', 3: 'Outro', 4: 'Prefiro não dizer'},
       'Q6': {1: 'Pública', 2: 'Privada'},
       'Q14': {1: 'Só gratuita', 2: 'Só paga (assinatura)', 3: 'Gratuita e paga'},
       'Q36': {1: 'Urbana', 2: 'Suburbana', 3: 'Rural'},
       'Q37': {1: 'Recebe auxílio', 2: 'Não recebe'},
       'Q38': {3: 'Não trabalha', 2: 'Meio período', 1: 'Tempo integral'},
       'Q39': {1: 'Muito abaixo da média', 2: 'Abaixo da média', 3: 'Na média', 4: 'Acima da média', 5: 'Muito acima da média'},
       'Q8': {1: 'Graduação', 2: 'Mestrado', 3: 'Doutorado'},
       'Q10': {1: 'Artes e Humanidades', 2: 'Ciências Sociais', 3: 'Ciências Aplicadas', 4: 'Ciências Naturais e da Vida'}}
for q, m in MAP.items(): df[q + '_t'] = df[q].map(m)
IAS = {'Q13b': 'Copilot', 'Q13c': 'Gemini', 'Q13d': 'Perplexity', 'Q13e': 'Claude', 'Q13f': 'Outra IA'}
df['nIA'] = df[list(IAS)].sum(axis=1, min_count=1)

# (titulo, coluna, ordem das categorias, paleta, tipo)
VARS = [('Renda do país de cidadania (Q1, Banco Mundial)', 'renda', ['Baixa ou média-baixa', 'Média-alta', 'Alta'], SEQ[3], '01_renda_do_pais'),
        ('Gênero (Q2)', 'Q2_t', list(MAP['Q2'].values()), CAT[:4], '02_genero'),
        ('Idade (Q3)', 'idade', ['Até 20', '21-23', '24-26', '27-30', '31-40', '41 ou mais'], SEQ[6], '03_idade'),
        ('Instituição (Q6)', 'Q6_t', ['Pública', 'Privada'], [NEUTRO, '#008300'], '04_instituicao'),
        ('Versão do ChatGPT usada (Q14)', 'Q14_t', list(MAP['Q14'].values()), [NEUTRO, '#008300', '#86c886'], '06_versao_chatgpt'),
        ('Área de moradia (Q36)', 'Q36_t', list(MAP['Q36'].values()), SEQ[3], '07_area_de_moradia'),
        ('Auxílio financeiro (Q37)', 'Q37_t', ['Recebe auxílio', 'Não recebe'], ['#008300', NEUTRO], '08_auxilio_financeiro'),
        ('Situação de trabalho (Q38)', 'Q38_t', ['Não trabalha', 'Meio período', 'Tempo integral'], SEQ[3], '09_trabalho'),
        ('Status econômico autodeclarado (Q39)', 'Q39_t', list(MAP['Q39'].values()), DIV5, '10_status_economico'),
        ('Nível de estudo (Q8)', 'Q8_t', list(MAP['Q8'].values()), SEQ[3], '11_nivel_de_estudo'),
        ('Área de estudo (Q10)', 'Q10_t', list(MAP['Q10'].values()), CAT[:4], '12_area_de_estudo')]

tabelas = {}

# ============================ GRAFICO POR VARIAVEL (composicao de cada perfil) =
def composicao(m, col, ordem):
    sub = df[df[col].notna()]
    ct = pd.crosstab(sub[COL[m]], sub[col]).reindex(index=ORDEM[m], columns=ordem).fillna(0)
    tot = sub[col].value_counts().reindex(ordem).fillna(0)
    ct.loc['Amostra total'] = tot
    ct = ct.reindex(['Amostra total'] + ORDEM[m])
    return ct.div(ct.sum(axis=1), axis=0) * 100, ct.sum(axis=1)

def grafico_variavel(tit, col, ordem, cores, arq):
    nperf = max(len(v) for v in ORDEM.values()) + 1
    fig, axs = plt.subplots(1, NM, figsize=(5.5 * NM, 1.25 + .5 * nperf), gridspec_kw={'wspace': .62}, squeeze=False); axs = axs[0]
    linhas = []
    for ax, m in zip(axs, METODOS):
        pct, n = composicao(m, col, ordem)
        y = np.arange(len(pct))[::-1].astype(float); y[0] += .35          # separa a barra da amostra total
        esq = np.zeros(len(pct))
        for j, c in enumerate(ordem):
            ax.barh(y, pct[c], left=esq, color=cores[j], height=.72, edgecolor=FUNDO, linewidth=1.2, label=c)
            for yi, v, e in zip(y, pct[c], esq):
                if v >= 6: ax.text(e + v / 2, yi, br(v, 0), ha='center', va='center', fontsize=7.5, color=cor_texto(cores[j]))
            esq += pct[c].values
        import textwrap
        rot = [f'{textwrap.fill(p, 24)}\n(n = {milhar(v)})' for p, v in zip(pct.index, n)]
        ax.set_yticks(y, rot, fontsize=7.8); ax.set_xlim(0, 100); ax.grid(False); ax.tick_params(axis='y', length=0, pad=11)
        ax.get_yticklabels()[0].set_fontweight('bold')
        for t, c in zip(ax.get_yticklabels()[1:], CORES[m]): t.set_color(TXT)
        for yi, c in zip(y[1:], CORES[m]): ax.add_patch(plt.Rectangle((-3.4, yi - .36), 1.9, .72, color=c, clip_on=False))
        ax.set_title(m, loc='left'); ax.set_xlabel('% dos estudantes do perfil')
        for p in pct.index:
            for c in ordem: linhas.append({'Método': m, 'Perfil': p, 'n válido': int(n[p]), 'Categoria': c, '%': round(pct.loc[p, c], 1)})
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=min(len(ordem), 6), bbox_to_anchor=(.5, -.1 - .015 * nperf), fontsize=8.5)
    fig.suptitle(f'{tit}: composição de cada perfil', fontsize=12, fontweight='bold', color=TXT, x=.06, ha='left', y=1.02)
    salvar(fig, DESC, f'{arq}.png')
    tabelas[arq[:31]] = pd.DataFrame(linhas)

for v in VARS: grafico_variavel(*v)

# ---------- Q13: outras IAs (multipla escolha -> % que usa cada IA, por perfil)
fig, axs = plt.subplots(1, NM, figsize=(5.5 * NM, 4.6), sharex=True, gridspec_kw={'wspace': .35}, squeeze=False); axs = axs[0]
linhas = []
ias = list(IAS.values())
for ax, m in zip(axs, METODOS):
    k = len(ORDEM[m]); h = .8 / (k + 1); y = np.arange(len(ias))[::-1]
    tot = [df[c].mean() * 100 for c in IAS]
    ax.barh(y + (k / 2) * h, tot, height=h * .9, color='#bdbcb6', label='Amostra total')
    for i, p in enumerate(ORDEM[m]):
        s = df[df[COL[m]] == p]; v = [s[c].mean() * 100 for c in IAS]
        ax.barh(y + (k / 2 - i - 1) * h, v, height=h * .9, color=CORES[m][i], label=p)
        for ia, val in zip(ias, v): linhas.append({'Método': m, 'Perfil': p, 'IA': ia, '% usa': round(val, 1)})
    for ia, val in zip(ias, tot): linhas.append({'Método': m, 'Perfil': 'Amostra total', 'IA': ia, '% usa': round(val, 1)})
    ax.set_yticks(y, ias); ax.grid(axis='y', visible=False); ax.set_title(m, loc='left'); ax.set_xlabel('% dos estudantes do perfil que usam')
    ax.legend(loc='lower right', fontsize=7.5)
fig.suptitle('Outras IAs usadas além do ChatGPT (Q13): % de cada perfil', fontsize=12, fontweight='bold', color=TXT, x=.06, ha='left', y=1.0)
salvar(fig, DESC, '05_outras_IAs.png'); tabelas['05_outras_IAs'] = pd.DataFrame(linhas)

# ---------- paises: 20 com mais respondentes, % do perfil de maior uso e do de menor uso
top = df['Q1'].value_counts().head(20).index
fig, axs = plt.subplots(1, 2, figsize=(14, 7.8), sharey=True)
linhas = []
for ax, idx, nome in [(axs[0], -1, 'perfil de MAIOR uso (super-usuário)'), (axs[1], 0, 'perfil de MENOR uso')]:
    base_ord = None
    for j, m in enumerate(METODOS):
        p = ORDEM[m][idx]; s = df[df['Q1'].isin(top)].groupby('Q1')[COL[m]].apply(lambda x: (x == p).mean() * 100)
        geral = (df[COL[m]] == p).mean() * 100; ind = (s / geral)
        if base_ord is None:
            ref = df[df['Q1'].isin(top)].groupby('Q1')[COL[METODOS[0]]].apply(lambda x: (x == ORDEM[METODOS[0]][-1]).mean())
            base_ord = ref.sort_values().index
        ind = ind.reindex(base_ord); yy = np.arange(len(ind))
        ax.scatter(ind, yy, marker=MARC_MET[m], s=46, color=COR_MET[m], edgecolor=FUNDO, linewidth=1, label=m, zorder=3)
        for c in ind.index: linhas.append({'País': c, 'Renda': mapa_renda.get(c), 'Método': m, 'Perfil': p, '% no país': round(s[c], 1),
                                            '% na amostra': round(geral, 1), 'Índice': round(ind[c], 2)})
    ax.axvline(1, color=TXT2, lw=.9, ls='--'); ax.grid(axis='y', visible=False)
    ax.set_xlabel('Índice = % do perfil no país ÷ % do perfil na amostra (1 = média)'); ax.set_title(f'Presença no {nome}', loc='left')
n_pais = df['Q1'].value_counts()
axs[0].set_yticks(np.arange(len(base_ord)), [f'{c} — {mapa_renda[c].lower()} (n = {milhar(n_pais[c])})' for c in base_ord], fontsize=8)
axs[0].legend(loc='lower right', fontsize=8)
fig.suptitle('20 países com mais respondentes (renda pelo Banco Mundial)', fontsize=12, fontweight='bold', color=TXT, x=.01, ha='left')
fig.tight_layout(); salvar(fig, DESC, '13_paises.png'); tabelas['13_paises'] = pd.DataFrame(linhas)

# ============================ RETRATO SOCIOECONOMICO (resumo) ================
IND = [('País de alta renda', lambda s: s['renda'] == 'Alta', 'renda'),
       ('País de renda baixa/média-baixa', lambda s: s['renda'] == 'Baixa ou média-baixa', 'renda'),
       ('Status econ. acima da média (Q39 4-5)', lambda s: s['Q39'] >= 4, 'Q39'),
       ('Status econ. abaixo da média (Q39 1-2)', lambda s: s['Q39'] <= 2, 'Q39'),
       ('Usa versão paga do ChatGPT (Q14)', lambda s: s['Q14'] >= 2, 'Q14'),
       ('Instituição privada (Q6)', lambda s: s['Q6'] == 2, 'Q6'),
       ('Recebe auxílio financeiro (Q37)', lambda s: s['Q37'] == 1, 'Q37'),
       ('Trabalha (Q38)', lambda s: s['Q38'] <= 2, 'Q38'),
       ('Mora em área rural (Q36)', lambda s: s['Q36'] == 3, 'Q36'),
       ('Mulheres (Q2)', lambda s: s['Q2'] == 2, 'Q2'),
       ('27 anos ou mais (Q3)', lambda s: s['Q3_limpa'] >= 27, 'Q3_limpa'),
       ('Pós-graduação (Q8)', lambda s: s['Q8'] >= 2, 'Q8'),
       ('Ciências Aplicadas (Q10)', lambda s: s['Q10'] == 3, 'Q10'),
       ('Usa outra IA além do ChatGPT (Q13)', lambda s: s['nIA'] >= 1, 'nIA')]
def pct_ind(s, f, col): s = s[s[col].notna()]; return f(s).mean() * 100
linhas_r, rotulos, grupos = [], [], []
geral = [pct_ind(df, f, c) for _, f, c in IND]
for m in METODOS:
    for p in ORDEM[m]:
        s = df[df[COL[m]] == p]; linhas_r.append([pct_ind(s, f, c) for _, f, c in IND]); rotulos.append(p); grupos.append(m)
R = pd.DataFrame(linhas_r, columns=[n for n, _, _ in IND]); D = R - geral
nrow = len(R) + 1
FIGH = 1.2 + .5 * (nrow + NM * .45) + 1.4
fig, ax = plt.subplots(figsize=(15.5, FIGH))
vals = np.vstack([np.zeros(len(geral)), D.values]); mat = np.vstack([geral, R.values])
yrows = [0] + [i + 1 + METODOS.index(g) * .45 for i, g in enumerate(grupos)]
lim = 12
for i, (yv, linha_d, linha_v) in enumerate(zip(yrows, vals, mat)):
    for j, (dv, vv) in enumerate(zip(linha_d, linha_v)):
        cor = '#f0efec' if i == 0 else DIVERG((np.clip(dv, -lim, lim) + lim) / (2 * lim))
        ax.add_patch(plt.Rectangle((j, yv), .96, .9, color=cor))
        txt = br(vv, 0) + '%' if i == 0 else f'{br(vv, 0)}%\n({"+" if dv >= 0 else "−"}{br(abs(dv), 0)})'
        ax.text(j + .48, yv + .45, txt, ha='center', va='center', fontsize=7.2,
                color=TXT if i == 0 else cor_texto('#%02x%02x%02x' % tuple(int(255 * c) for c in cor[:3])), fontweight='bold' if i == 0 else None)
ax.set_xlim(-.05, len(IND)); ax.set_ylim(max(yrows) + 1, -.15); ax.grid(False)
for s_ in ax.spines.values(): s_.set_visible(False)
ax.set_xticks(np.arange(len(IND)) + .48, [n for n, _, _ in IND], rotation=35, ha='right', fontsize=8, rotation_mode='anchor')
ax.xaxis.tick_top(); plt.setp(ax.get_xticklabels(), rotation=35, ha='left')
ax.set_yticks(np.array(yrows) + .45, ['Amostra total'] + rotulos, fontsize=8.2); ax.tick_params(length=0); ax.tick_params(axis='y', pad=16)
ax.get_yticklabels()[0].set_fontweight('bold')
for i, (yv, g) in enumerate(zip(yrows[1:], grupos)):
    ax.add_patch(plt.Rectangle((-.15, yv + .1), .09, .7, color=CORES[g][ORDEM[g].index(rotulos[i])], clip_on=False))
for m in METODOS:
    ys = [yv for yv, g in zip(yrows[1:], grupos) if g == m]
    ax.text(-4.3, (min(ys) + max(ys) + .9) / 2, m.replace(' (', '\n('), ha='center', va='center', fontsize=8.5, fontweight='bold', color=TXT, rotation=90)
fig.text(.12, .02, 'Cada célula: % do perfil com a característica; entre parênteses, diferença em pontos percentuais para a amostra total '
                   '(laranja = acima, azul = abaixo). Cada % usa só quem respondeu a pergunta.', fontsize=8, color=TXT2)
fig.suptitle('Retrato socioeconômico de cada perfil de uso', fontsize=12.5, fontweight='bold', color=TXT, x=.12, ha='left', y=.88 + 1.85 / FIGH)
salvar(fig, DESC, '00_retrato_socioeconomico_dos_perfis.png')
tabelas['00_retrato'] = pd.concat([pd.DataFrame([geral], columns=R.columns, index=[('Amostra total', '')]),
                                   R.set_index(pd.MultiIndex.from_arrays([grupos, rotulos]))]).round(1)

# ============================ ASSOCIACAO (V de Cramer) =========================
def cramer(s, lab):
    ct = pd.crosstab(s, lab); ct = ct[ct.sum(axis=1) >= 30]; chi2, p, _, _ = chi2_contingency(ct)
    return np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1))), p
AV = [('País (Q1)', 'Q1'), ('Renda do país (Q1)', 'renda'), ('Gênero (Q2)', 'Q2_t'), ('Idade (Q3)', 'idade'), ('Instituição (Q6)', 'Q6_t'),
      ('Nº de outras IAs (Q13)', 'nIA'), ('Versão do ChatGPT (Q14)', 'Q14_t'), ('Moradia (Q36)', 'Q36_t'), ('Auxílio (Q37)', 'Q37_t'),
      ('Trabalho (Q38)', 'Q38_t'), ('Status econômico (Q39)', 'Q39_t'), ('Nível de estudo (Q8)', 'Q8_t'), ('Área de estudo (Q10)', 'Q10_t')]
res = []
for nome, c in AV:
    for m in METODOS:
        v, p = cramer(df[c], df[COL[m]]); res.append({'Variável': nome, 'Método': m, 'V de Cramér': v, 'p-valor': p})
A = pd.DataFrame(res); tabelas['14_associacao'] = A.round(5)
piv = A.pivot(index='Variável', columns='Método', values='V de Cramér')[METODOS]; piv = piv.loc[piv.mean(axis=1).sort_values().index]
pp = A.pivot(index='Variável', columns='Método', values='p-valor').loc[piv.index]
fig, ax = plt.subplots(figsize=(9.5, 6.2)); yy = np.arange(len(piv))
for i in yy: ax.plot([piv.iloc[i].min(), piv.iloc[i].max()], [i, i], color=GRADE, lw=2.5, zorder=1)
for m in METODOS:
    sig = pp[m] < .05
    ax.scatter(piv[m][sig], yy[sig.values], marker=MARC_MET[m], s=50, color=COR_MET[m], edgecolor=FUNDO, lw=1, zorder=3, label=m)
    ax.scatter(piv[m][~sig], yy[~sig.values], marker=MARC_MET[m], s=50, facecolor=FUNDO, edgecolor=COR_MET[m], lw=1.4, zorder=3)
for x_, lb in [(.1, 'fraca'), (.3, 'moderada')]:
    ax.axvline(x_, color=TXT2, lw=.8, ls=':'); ax.text(x_, len(piv) - .35, f' {lb}', fontsize=7.5, color=TXT2)
ax.set_ylim(-.7, len(piv) + .1); ax.set_yticks(yy, piv.index); ax.grid(axis='y', visible=False)
ax.set_xlabel('V de Cramér (0 = nenhuma associação; marcador vazio = não significativo, p ≥ 0,05)')
ax.set_title('Quanto cada variável se associa ao perfil de uso', loc='left'); ax.legend(loc='lower right', fontsize=8)
fig.tight_layout(); salvar(fig, DESC, '14_forca_da_associacao.png')

with pd.ExcelWriter(os.path.join(DESC, 'tabelas_descritivas.xlsx')) as w:
    for aba in sorted(tabelas): tabelas[aba].to_excel(w, sheet_name=aba[:31])

# ============================ REGRESSAO (analise separada) ====================
# Erros-padrao robustos agrupados por pais (os alunos do mesmo pais nao sao independentes)
def dummies(s, ref, nome):
    d = pd.get_dummies(s, dtype=float); d = d.drop(columns=[ref]); d.columns = [f'{nome}: {c}' for c in d.columns]; return d
reg = df.copy()
reg['genero'] = reg['Q2_t'].replace({'Outro': 'Outro / prefere não dizer', 'Prefiro não dizer': 'Outro / prefere não dizer'})
reg['idade_r'] = reg['idade'].replace({'31-40': '31 ou mais', '41 ou mais': '31 ou mais'})
BLOCOS = [('Renda do país', 'renda', 'Alta'), ('Gênero', 'genero', 'Masculino'), ('Idade', 'idade_r', 'Até 20'),
          ('Instituição', 'Q6_t', 'Pública'), ('Versão do ChatGPT', 'Q14_t', 'Só gratuita'), ('Moradia', 'Q36_t', 'Urbana'),
          ('Auxílio', 'Q37_t', 'Não recebe'), ('Trabalho', 'Q38_t', 'Não trabalha'), ('Status econômico', 'Q39_t', 'Na média'),
          ('Nível', 'Q8_t', 'Graduação'), ('Área de estudo', 'Q10_t', 'Ciências Sociais')]
usar = [c for _, c, _ in BLOCOS] + ['nIA', 'Q1', 'Q18_media']
cc = reg.dropna(subset=usar).copy()
X = pd.concat([dummies(cc[c], ref, n) for n, c, ref in BLOCOS] + [cc[['nIA']].rename(columns={'nIA': 'Outras IAs: nº usadas (0 a 5)'})], axis=1)
X.insert(0, 'Intercepto', 1.0)
grupos_pais = cc['Q1'].values
REF_TXT = {n: ref for n, _, ref in BLOCOS}

def robusto(X, escore, Hinv, g):
    G = pd.Series(range(len(g))).groupby(pd.factorize(g)[0]).apply(list)
    meat = sum(np.outer(escore[i].sum(0), escore[i].sum(0)) for i in G)
    n, k = X.shape; ng = len(G); corr = ng / (ng - 1) * (n - 1) / (n - k)
    return corr * Hinv @ meat @ Hinv

def logit(X, y, g):
    Xv = X.values; b = np.zeros(Xv.shape[1])
    for _ in range(50):
        p = 1 / (1 + np.exp(-Xv @ b)); W = p * (1 - p); H = Xv.T @ (Xv * W[:, None]); step = np.linalg.solve(H, Xv.T @ (y - p)); b += step
        if np.abs(step).max() < 1e-9: break
    p = 1 / (1 + np.exp(-Xv @ b)); Hinv = np.linalg.inv(Xv.T @ (Xv * (p * (1 - p))[:, None]))
    V = robusto(Xv, Xv * (y - p)[:, None], Hinv, g); se = np.sqrt(np.diag(V))
    return pd.DataFrame({'coef': b, 'ep': se}, index=X.columns)

def ols(X, y, g):
    Xv = X.values; Hinv = np.linalg.inv(Xv.T @ Xv); b = Hinv @ Xv.T @ y; e = y - Xv @ b
    V = robusto(Xv, Xv * e[:, None], Hinv, g); se = np.sqrt(np.diag(V))
    r2 = 1 - (e ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return pd.DataFrame({'coef': b, 'ep': se}, index=X.columns), r2

out_reg, ns = {}, {}
for m in METODOS:
    alto, baixo = ORDEM[m][-1], ORDEM[m][0]
    msk = cc[COL[m]].isin([alto, baixo]).values
    y = (cc.loc[msk, COL[m]] == alto).astype(float).values
    r = logit(X[msk], y, grupos_pais[msk])
    r['OR'] = np.exp(r['coef']); r['IC95% inf'] = np.exp(r['coef'] - 1.96 * r['ep']); r['IC95% sup'] = np.exp(r['coef'] + 1.96 * r['ep'])
    r['p-valor'] = 2 * norm.sf(np.abs(r['coef'] / r['ep'])); out_reg[m] = r; ns[m] = (int(msk.sum()), int(y.sum()))
r_ols, r2 = ols(X, cc['Q18_media'].values, grupos_pais)
r_ols['IC95% inf'] = r_ols['coef'] - 1.96 * r_ols['ep']; r_ols['IC95% sup'] = r_ols['coef'] + 1.96 * r_ols['ep']
r_ols['p-valor'] = 2 * norm.sf(np.abs(r_ols['coef'] / r_ols['ep']))

termos = [c for c in X.columns if c != 'Intercepto']
def rotulo_termos():
    labs, ys, cab, y0 = [], [], [], 0
    atual = None
    for t in termos:
        bloco = t.split(':')[0]
        if bloco != atual:
            ref = REF_TXT.get(bloco); cab.append((y0, bloco + (f' (ref.: {ref})' if ref else ''))); y0 += 1; atual = bloco
        labs.append(t.split(': ', 1)[1]); ys.append(y0); y0 += 1
    return labs, ys, cab, y0

labs, ys, cab, ymax = rotulo_termos()
fig, ax = plt.subplots(figsize=(10, .3 * ymax + 1.6))
for j, m in enumerate(METODOS):
    r = out_reg[m].loc[termos]; yy = np.array(ys) + (j - (NM - 1) / 2) * .26
    ax.hlines(yy, r['IC95% inf'], r['IC95% sup'], color=COR_MET[m], lw=1.4)
    sig = (r['p-valor'] < .05).values
    ax.scatter(r['OR'][sig], yy[sig], marker=MARC_MET[m], s=38, color=COR_MET[m], edgecolor=FUNDO, lw=.8, zorder=3,
               label=f'{m} — n = {milhar(ns[m][0])}')
    ax.scatter(r['OR'][~sig], yy[~sig], marker=MARC_MET[m], s=38, facecolor=FUNDO, edgecolor=COR_MET[m], lw=1.3, zorder=3)
ax.axvline(1, color=TXT2, lw=1, ls='--'); ax.set_xscale('log')
from matplotlib.ticker import NullFormatter
ax.set_xticks([.125, .25, .5, 1, 2, 4, 8], ['0,125', '0,25', '0,5', '1', '2', '4', '8']); ax.xaxis.set_minor_formatter(NullFormatter()); ax.set_xlim(.1, 12)
ax.set_yticks(ys, labs, fontsize=8); ax.set_ylim(ymax, -1)
for yc, t in cab: ax.text(.103, yc + .1, t, fontsize=8.5, fontweight='bold', color=TXT, va='center')
ax.grid(axis='y', visible=False)
ax.set_xlabel('Razão de chances (odds ratio) de ser SUPER-USUÁRIO em vez do perfil de MENOR uso\n'
              '> 1 = mais chance; < 1 = menos chance; barra = IC 95%; marcador vazio = não significativo')
ax.legend(loc='upper center', bbox_to_anchor=(.45, -.085), ncol=3, fontsize=8)
ax.set_title('Regressão logística com todas as variáveis juntas (erros robustos por país)', loc='left')
fig.tight_layout(); salvar(fig, REG, 'R1_odds_ratio_super_vs_menor_uso.png')

fig, ax = plt.subplots(figsize=(9, .3 * ymax + 1.4))
r = r_ols.loc[termos]; sig = (r['p-valor'] < .05).values
ax.hlines(ys, r['IC95% inf'], r['IC95% sup'], color='#1c5cab', lw=1.6)
ax.scatter(r['coef'][sig], np.array(ys)[sig], s=40, color='#1c5cab', zorder=3)
ax.scatter(r['coef'][~sig], np.array(ys)[~sig], s=40, facecolor=FUNDO, edgecolor='#1c5cab', lw=1.4, zorder=3)
ax.axvline(0, color=TXT2, lw=1, ls='--'); ax.set_yticks(ys, labs, fontsize=8); ax.set_ylim(ymax, -1)
xl = ax.get_xlim(); ax.set_xlim(min(xl[0], -.45), max(xl[1], .45))
for yc, t in cab: ax.text(ax.get_xlim()[0], yc + .1, ' ' + t, fontsize=8.5, fontweight='bold', color=TXT, va='center')
ax.grid(axis='y', visible=False)
ax.set_xlabel('Diferença na média de uso da Q18 (escala 1 a 5) em relação à categoria de referência\n'
              'barra = IC 95%; marcador vazio = não significativo')
ax.set_title(f'Intensidade de uso (média das 12 tarefas da Q18) — não depende de nenhum algoritmo\n'
             f'Regressão linear, n = {milhar(len(cc))}, R² = {br(r2, 3)}', loc='left')
fig.tight_layout(); salvar(fig, REG, 'R2_intensidade_de_uso_sem_algoritmo.png')

with pd.ExcelWriter(os.path.join(REG, 'tabelas_regressao.xlsx')) as w:
    info = pd.DataFrame({'Método': METODOS, 'Comparação': [f'{ORDEM[m][-1]} (1) vs {ORDEM[m][0]} (0)' for m in METODOS],
                         'n': [ns[m][0] for m in METODOS], 'n perfil de maior uso': [ns[m][1] for m in METODOS]})
    info.loc[len(info)] = ['Regressão linear', 'Média Q18 (1 a 5)', len(cc), np.nan]
    info.to_excel(w, sheet_name='Resumo', index=False)
    for m in METODOS: out_reg[m][['OR', 'IC95% inf', 'IC95% sup', 'p-valor', 'coef', 'ep']].round(4).to_excel(w, sheet_name=f'Logit {m.split(" (")[0]}'[:31])
    r_ols[['coef', 'IC95% inf', 'IC95% sup', 'p-valor', 'ep']].round(4).to_excel(w, sheet_name='Linear intensidade Q18')

print('n completo para regressão:', len(cc), 'de', N); print(ns); print('R2', r2)
for m in METODOS: print(m); print(out_reg[m][['OR', 'IC95% inf', 'IC95% sup', 'p-valor']].round(3).to_string())
print(r_ols[['coef', 'IC95% inf', 'IC95% sup', 'p-valor']].round(3).to_string())
print(tabelas['00_retrato'].to_string())
print(piv.round(3).to_string())
