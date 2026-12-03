# Random Forest em 2 etapas - perfis de uso do ChatGPT criados pelo proprio Random Forest
#  Etapa 1: o Random Forest (modo nao supervisionado, Breiman 2001) aprende a estrutura da Q18 e mede a
#           semelhanca (proximidade) entre os estudantes; a partir dela sao formados os perfis de uso.
#           Um segundo Random Forest aprende esses perfis e classifica todos os estudantes.
#  Etapa 2: um Random Forest tenta prever o perfil a partir das perguntas extras
#           (Q1, Q2, Q3, Q6, Q13, Q36, Q37, Q38, Q39) e mostra o que mais se associa a cada perfil.
import os, warnings, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt, seaborn as sns
from scipy import sparse
from scipy.stats import chi2_contingency, kruskal
from sklearn.cluster import SpectralClustering
from sklearn.manifold import SpectralEmbedding
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score, cohen_kappa_score,
                             confusion_matrix, classification_report, adjusted_rand_score, RocCurveDisplay)
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance, PartialDependenceDisplay
warnings.filterwarnings('ignore')

# ============================ CONFIGURACAO =====================================
PASTA = os.path.dirname(os.path.abspath(__file__))
DATASET = os.environ.get('DATASET', os.path.join(PASTA, 'final_dataset.xlsx'))
SAIDA = os.environ.get('SAIDA', os.path.join(PASTA, 'Resultados_RF_perfis'))
N_PERFIS = 4                 # quantidade de perfis (o grafico 10 compara 3, 4 e 5 para ajudar na escolha)
K_COMPARAR = [3, 4, 5]
N_AMOSTRA = 3000             # estudantes usados para calcular a matriz de proximidade (N x N)
NOMES_PERFIS = None          # opcional: lista com nomes manuais, do menor para o maior uso medio
SEED, TEST_SIZE, MIN_PAIS = 42, 0.25, 100
RF_NS = dict(n_estimators=500, min_samples_leaf=5, max_features='sqrt', oob_score=True, n_jobs=-1)   # RF nao supervisionado
RF_PARAMS = dict(n_estimators=300, max_features='sqrt', min_samples_leaf=5, class_weight='balanced', random_state=SEED, n_jobs=-1)

# ============================ ROTULOS ===========================================
Q18 = {'Q18a': 'Escrita acadêmica', 'Q18b': 'Escrita profissional', 'Q18c': 'Escrita criativa', 'Q18d': 'Revisão de textos',
       'Q18e': 'Geração de ideias', 'Q18f': 'Tradução', 'Q18g': 'Resumos', 'Q18h': 'Cálculos', 'Q18i': 'Apoio ao estudo',
       'Q18j': 'Assistência pessoal', 'Q18k': 'Apoio à pesquisa', 'Q18l': 'Programação'}
IAS = {'Q13b': 'Copilot', 'Q13c': 'Gemini', 'Q13d': 'Perplexity', 'Q13e': 'Claude', 'Q13f': 'Outra IA'}
CAT = {'Q2': {1: 'Masculino', 2: 'Feminino', 3: 'Outro', 4: 'Prefiro não dizer'}, 'Q6': {1: 'Pública', 2: 'Privada'},
       'Q36': {1: 'Urbana', 2: 'Suburbana', 3: 'Rural'}, 'Q37': {1: 'Recebe auxílio', 2: 'Não recebe'},
       'Q38': {1: 'Trabalho integral', 2: 'Meio período', 3: 'Não trabalha'},
       'Q39': {1: 'Muito abaixo da média', 2: 'Abaixo da média', 3: 'Na média', 4: 'Acima da média', 5: 'Muito acima da média'}}
PERGUNTA = {'Q1': 'País (Q1)', 'Q2': 'Gênero (Q2)', 'Q3': 'Idade (Q3)', 'Q6': 'Instituição pública/privada (Q6)',
            'Q13': 'Outras IAs usadas (Q13)', 'Q36': 'Área de moradia (Q36)', 'Q37': 'Auxílio financeiro (Q37)',
            'Q38': 'Situação de trabalho (Q38)', 'Q39': 'Status econômico (Q39)'}

# ============================ ESTILO DOS GRAFICOS =============================
# cores por perfil, do menor ao maior uso (paleta validada para daltonismo); o maior uso e sempre laranja
CORES_BASE = ['#2a78d6', '#1baf7a', '#4a3aa7', '#e87ba4', '#008300']; COR_TOPO = '#eb6834'
TXT, TXT2, GRADE, FUNDO = '#0b0b0b', '#52514e', '#e5e4e0', '#ffffff'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': GRADE, 'axes.labelcolor': TXT2, 'xtick.color': TXT2, 'ytick.color': TXT2,
                     'axes.titlesize': 11, 'axes.titleweight': 'bold', 'axes.titlecolor': TXT, 'axes.grid': True,
                     'grid.color': GRADE, 'grid.linewidth': .6, 'axes.axisbelow': True, 'axes.spines.top': False,
                     'axes.spines.right': False, 'figure.facecolor': FUNDO, 'axes.facecolor': FUNDO, 'legend.frameon': False})

def salvar(fig, pasta, nome):
    fig.tight_layout(); fig.savefig(os.path.join(pasta, nome), dpi=200); plt.close(fig)

def barras_h(ax, rotulos, valores, cor, erro=None, fmt='{:.3f}'):
    y = np.arange(len(valores)); ax.barh(y, valores, xerr=erro, color=cor, height=.7, error_kw={'lw': .8, 'ecolor': TXT2})
    ax.set_yticks(y, rotulos); ax.grid(axis='y', visible=False)
    fim = np.asarray(valores) + (np.asarray(erro) if erro is not None else 0)
    for i, (v, f) in enumerate(zip(valores, fim)): ax.text(max(f, v, 0), i, '  ' + fmt.format(v), va='center', fontsize=7.5, color=TXT2)

def empilhado(ax, tab, cores, titulo, rotulo_min=6):
    """Barras 100% empilhadas: linhas = categorias, colunas = perfis (em %)."""
    esq = np.zeros(len(tab))
    for j, col in enumerate(tab.columns):
        ax.barh(range(len(tab)), tab[col], left=esq, color=cores[j], height=.72, edgecolor=FUNDO, linewidth=1.2, label=col)
        for i, (v, e) in enumerate(zip(tab[col], esq)):
            if v >= rotulo_min: ax.text(e + v / 2, i, f'{v:.0f}', ha='center', va='center', fontsize=7, color='white', fontweight='bold')
        esq += tab[col].values
    ax.set_yticks(range(len(tab)), tab.index); ax.set_xlim(0, 100); ax.grid(False); ax.set_title(titulo, fontsize=10)

# ============================ DADOS ===========================================
df = pd.read_excel(DATASET)
df['Q3'] = pd.to_numeric(df['Q3'], errors='coerce')
df = df[df[list(Q18)].notna().all(axis=1)].copy()          # quem respondeu toda a Q18
df['Q18_media'] = df[list(Q18)].mean(axis=1)
df['Q18_variacao'] = df[list(Q18)].std(axis=1)                # quanto as respostas variam entre as tarefas
df['nIA'] = df[list(IAS)].sum(axis=1, min_count=1)
XQ = df[list(Q18)].rename(columns=Q18)
print(f'Respondentes com Q18 completa: {len(df)}')

# ============================ ETAPA 1 - RF NAO SUPERVISIONADO =================
def rf_nao_supervisionado(seed):
    """Treina o RF para distinguir dados reais de dados sinteticos (colunas embaralhadas de forma independente).
    O RF so consegue separa-los aprendendo os padroes reais de resposta; essas regras definem a proximidade."""
    rng = np.random.RandomState(seed); X = XQ.values
    sint = np.column_stack([rng.permutation(X[:, j]) for j in range(X.shape[1])])
    rf = RandomForestClassifier(**RF_NS, random_state=seed).fit(np.vstack([X, sint]), np.r_[np.ones(len(X)), np.zeros(len(X))])
    amostra = np.sort(rng.choice(len(X), min(N_AMOSTRA, len(X)), replace=False))
    folhas = rf.apply(X[amostra])                       # folha em que cada estudante cai em cada arvore
    M = sparse.hstack([sparse.csr_matrix((np.ones(len(amostra)), (np.arange(len(amostra)), pd.factorize(folhas[:, t])[0])))
                       for t in range(folhas.shape[1])]).tocsr()
    prox = (M @ M.T).toarray() / folhas.shape[1]        # proximidade = fracao de arvores em que dois estudantes caem na mesma folha
    return rf, amostra, prox

def formar_perfis(prox, k, seed):
    lab = SpectralClustering(k, affinity='precomputed', random_state=seed).fit_predict(prox)
    return lab

def ordenar(lab, amostra):
    """Renumera os perfis do menor para o maior uso medio."""
    medias = pd.Series(df['Q18_media'].values[amostra]).groupby(lab).mean().sort_values()
    return pd.Series(lab).map({p: i for i, p in enumerate(medias.index)}).values

def nomear(medias_tarefa, variacao=None):
    """Nomes automaticos: menor uso, maior uso e, nos intermediarios, o foco (se houver).
    'uniforme' indica perfil em que o estudante da praticamente a mesma resposta para todas as tarefas."""
    k = len(medias_tarefa); nomes = []
    for i, (_, r) in enumerate(medias_tarefa.iterrows()):
        if i == 0: nomes.append('Uso baixo e uniforme' if variacao is not None and variacao.iloc[0] < .8 else 'Uso baixo')
        elif i == k - 1: nomes.append('Super-usuário')
        elif r.max() - r.min() >= 1.2: top = r.nlargest(2).index.str.lower(); nomes.append(f'Foco em {top[0]} e {top[1]}')
        else: nomes.append('Uso moderado diversificado')
    return [f'{n} ({j + 1})' if nomes.count(n) > 1 else n for j, n in enumerate(nomes)]

def atribuir(amostra, lab, seed):
    """RF supervisionado aprende os perfis na amostra e classifica todos os estudantes."""
    rf = RandomForestClassifier(n_estimators=300, min_samples_leaf=3, max_features='sqrt', oob_score=True, n_jobs=-1, random_state=seed)
    rf.fit(XQ.values[amostra], lab)
    return rf, rf.predict(XQ.values)

def etapa1(pasta):
    rf_ns, amostra, prox = rf_nao_supervisionado(SEED)
    print(f'RF nao supervisionado - acerto OOB real x sintetico: {rf_ns.oob_score_:.3f} (acaso = 0,5)')
    labs = {k: ordenar(formar_perfis(prox, k, SEED), amostra) for k in sorted(set(K_COMPARAR + [N_PERFIS]))}
    lab = labs[N_PERFIS]
    rf_at, perfil = atribuir(amostra, lab, SEED)
    medias_amostra = XQ.iloc[amostra].groupby(lab).mean()
    variacao = pd.Series(df['Q18_variacao'].values[amostra]).groupby(lab).mean()
    nomes = NOMES_PERFIS or nomear(medias_amostra, variacao)
    cores = CORES_BASE[:N_PERFIS - 1] + [COR_TOPO]
    p = pd.Series(perfil, index=df.index); pn = p.map(dict(enumerate(nomes)))
    # estabilidade: repete tudo com outra amostra/semente e compara as classificacoes finais
    _, am2, prox2 = rf_nao_supervisionado(SEED + 1)
    lab2 = ordenar(formar_perfis(prox2, N_PERFIS, SEED + 1), am2); _, perfil2 = atribuir(am2, lab2, SEED + 1)
    ari = adjusted_rand_score(perfil, perfil2)
    print(f'Estabilidade (ARI entre duas execucoes independentes): {ari:.3f}')

    perfil_tab = XQ.groupby(pn).mean().reindex(nomes)
    extra = df.groupby(pn)[['Q18_media', 'Q18_variacao']].mean().reindex(nomes).rename(columns={'Q18_media': 'Média geral', 'Q18_variacao': 'Variação entre tarefas (dp)'})
    tam = pn.value_counts().reindex(nomes)
    # 01 - mapa de proximidade (projecao em 2D da matriz de proximidade do RF, a mesma usada para formar os perfis)
    coord = SpectralEmbedding(2, affinity='precomputed', random_state=SEED).fit_transform(prox)
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for i in np.argsort(-np.bincount(lab)):
        nm = nomes[i]
        m = lab == i; ax.scatter(coord[m, 0], coord[m, 1], s=9, color=cores[i], alpha=.6, label=nm, edgecolor='none')
    ax.set(xlabel='Dimensão 1', ylabel='Dimensão 2', title='Mapa de proximidade do Random Forest\n(cada ponto é um estudante da amostra)')
    h_, l_ = ax.get_legend_handles_labels(); o_ = [l_.index(n) for n in nomes]
    ax.legend([h_[j] for j in o_], nomes, markerscale=2.5, loc='best'); ax.set_xticklabels([]); ax.set_yticklabels([])
    salvar(fig, pasta, '01_mapa_proximidade_rf.png')
    # 02 - mapa de calor dos perfis
    fig, ax = plt.subplots(figsize=(9.5, 1 + .55 * N_PERFIS))
    ordem_t = perfil_tab.mean().sort_values(ascending=False).index
    sns.heatmap(perfil_tab[ordem_t], annot=True, fmt='.2f', cmap='Blues', vmin=1, vmax=5, ax=ax, linewidths=2, linecolor=FUNDO,
                cbar_kws={'label': 'Média (1 a 5)'})
    ax.set_yticklabels([f'{n}\n(n = {t:,})'.replace(',', '.') for n, t in zip(nomes, tam)], rotation=0); ax.set_ylabel('')
    ax.tick_params(axis='x', rotation=40); plt.setp(ax.get_xticklabels(), ha='right'); ax.grid(False)
    ax.set_title('Perfis criados pelo Random Forest - frequência média por tarefa'); salvar(fig, pasta, '02_perfis_mapa_de_calor.png')
    # 03 - barras agrupadas por tarefa
    fig, ax = plt.subplots(figsize=(8, 7.5)); y_ = np.arange(len(ordem_t)); h = .8 / N_PERFIS
    for i, nm in enumerate(nomes):
        ax.barh(y_ + (i - (N_PERFIS - 1) / 2) * h, perfil_tab.loc[nm, ordem_t[::-1]], height=h * .92, color=cores[i], label=nm)
    ax.set_yticks(y_, ordem_t[::-1]); ax.set_xlim(1, 5); ax.grid(axis='y', visible=False)
    ax.set(xlabel='Frequência média (1 = nunca, 5 = sempre)', title='Frequência de uso por tarefa em cada perfil')
    ax.legend(loc='upper center', bbox_to_anchor=(.45, -.08), ncol=2); salvar(fig, pasta, '03_perfis_barras_por_tarefa.png')
    # 04 - radar (um painel por perfil, com o perfil medio de todos em cinza)
    tarefas = list(Q18.values()); ang = np.linspace(0, 2 * np.pi, len(tarefas), endpoint=False).tolist(); ang += ang[:1]
    geral = XQ.mean()[tarefas].tolist(); geral += geral[:1]
    cols = 2 if N_PERFIS == 4 else min(N_PERFIS, 3); rows = int(np.ceil(N_PERFIS / cols))
    fig, axs = plt.subplots(rows, cols, figsize=(4.6 * cols, 4.6 * rows), subplot_kw={'polar': True}); axs = list(np.atleast_1d(axs).flat)
    for i, (ax, nm) in enumerate(zip(axs, nomes)):
        v = perfil_tab.loc[nm, tarefas].tolist(); v += v[:1]
        ax.plot(ang, geral, color=TXT2, lw=1, ls='--', label='Média geral'); ax.plot(ang, v, color=cores[i], lw=2); ax.fill(ang, v, color=cores[i], alpha=.18)
        ax.set_xticks(ang[:-1], tarefas, fontsize=7); ax.set_ylim(1, 5); ax.set_yticks([2, 3, 4, 5]); ax.tick_params(axis='y', labelsize=6)
        ax.set_title(f'{nm}\n{tam[nm] / tam.sum():.0%} dos estudantes', fontsize=10, pad=14); ax.spines['polar'].set_color(GRADE)
    for ax in axs[N_PERFIS:]: ax.set_visible(False)
    salvar(fig, pasta, '04_perfis_radar.png')
    # 05 - tamanho dos perfis
    fig, ax = plt.subplots(figsize=(6.5, .9 + .55 * N_PERFIS))
    barras_h(ax, nomes[::-1], (tam / tam.sum() * 100).values[::-1], cores[::-1], fmt='{:.1f}%')
    for i, t in enumerate(tam.values[::-1]): ax.text(1, i, f'n = {t:,}'.replace(',', '.'), va='center', fontsize=7.5, color='white', fontweight='bold')
    ax.set(xlabel='% dos estudantes', title='Tamanho de cada perfil'); salvar(fig, pasta, '05_tamanho_perfis.png')
    # 06 - distribuicao das respostas (Likert) em cada perfil
    escala = ['Nunca', 'Raramente', 'Às vezes', 'Frequentemente', 'Sempre']; azuis = sns.color_palette('Blues', 5)
    fig, axs = plt.subplots(1, N_PERFIS, figsize=(3.6 * N_PERFIS + 1.5, 5), sharey=True)
    for ax, nm in zip(axs, nomes):
        dist = pd.DataFrame({Q18[c]: df.loc[pn == nm, c].value_counts(normalize=True).reindex(range(1, 6), fill_value=0) for c in Q18}).T.loc[ordem_t[::-1]] * 100
        esq = np.zeros(len(dist))
        for j in range(5):
            ax.barh(range(len(dist)), dist[j + 1], left=esq, color=azuis[j], height=.75, edgecolor=FUNDO, linewidth=1, label=escala[j]); esq += dist[j + 1].values
        ax.set_yticks(range(len(dist)), dist.index); ax.set_xlim(0, 100); ax.set_title(nm, fontsize=9.5); ax.set_xlabel('% das respostas'); ax.grid(False)
    fig.legend(*axs[0].get_legend_handles_labels(), loc='lower center', ncol=5)
    fig.subplots_adjust(left=.1, right=.99, top=.92, bottom=.17, wspace=.08)
    fig.savefig(os.path.join(pasta, '06_distribuicao_respostas_por_perfil.png'), dpi=200); plt.close(fig)
    # 07 - intensidade (media) e uniformidade (variacao entre tarefas) de cada perfil
    fig, axs = plt.subplots(1, 2, figsize=(11, 1.2 + .6 * N_PERFIS), sharey=True)
    for ax, col, xl, tit, lim in [(axs[0], 'Q18_media', 'Média de uso na Q18 (1 = nunca, 5 = sempre)', 'Intensidade de uso', (1, 5)),
                                  (axs[1], 'Q18_variacao', 'Desvio-padrão das 12 respostas do estudante', 'Variação entre as tarefas', (0, 2.2))]:
        bp = ax.boxplot([df.loc[pn == nm, col] for nm in nomes], vert=False, patch_artist=True, widths=.55, showfliers=False,
                        medianprops={'color': 'white', 'lw': 1.5})
        for b, c in zip(bp['boxes'], cores): b.set(facecolor=c, edgecolor=c)
        for el in ['whiskers', 'caps']: [w.set_color(TXT2) for w in bp[el]]
        ax.set_yticks(range(1, N_PERFIS + 1), nomes); ax.set_xlim(*lim); ax.grid(axis='y', visible=False); ax.set(xlabel=xl, title=tit)
    axs[1].text(.02, -.32, '0 = mesma resposta em todas as tarefas', transform=axs[1].transAxes, fontsize=7.5, color=TXT2)
    salvar(fig, pasta, '07_intensidade_e_variacao_por_perfil.png')
    # 08 - tarefas que mais definem os perfis (permutacao no RF de atribuicao, avaliado fora da amostra)
    fora = np.setdiff1d(np.arange(len(df)), amostra); rng = np.random.RandomState(SEED); aval = rng.choice(fora, min(4000, len(fora)), replace=False)
    perm = permutation_importance(rf_at, XQ.values[aval], perfil[aval], scoring='balanced_accuracy', n_repeats=10, random_state=SEED, n_jobs=-1)
    imp = pd.DataFrame({'Tarefa': list(Q18.values()), 'Permutação': perm.importances_mean, 'Permutação dp': perm.importances_std,
                        'Gini': rf_at.feature_importances_}).sort_values('Permutação')
    fig, ax = plt.subplots(figsize=(7, 5))
    barras_h(ax, imp.Tarefa, imp['Permutação'] * 100, COR_TOPO, erro=imp['Permutação dp'] * 100, fmt='{:.1f}')
    ax.set(xlabel='Queda na acurácia balanceada ao embaralhar a tarefa (p.p.)', title='Tarefas que mais definem os perfis'); salvar(fig, pasta, '08_importancia_tarefas.png')
    # 09 - matriz de confusao da atribuicao (estimativa fora da amostra de treino - OOB)
    oob = np.argmax(rf_at.oob_decision_function_, axis=1)
    cm = pd.DataFrame(confusion_matrix(lab, oob), index=nomes, columns=nomes); cmp = cm.div(cm.sum(axis=1), axis=0) * 100
    fig, ax = plt.subplots(figsize=(1.6 * N_PERFIS + 2.5, 1.3 * N_PERFIS + 1.5))
    sns.heatmap(cmp, annot=cm.astype(str) + '\n(' + cmp.round(0).astype(int).astype(str) + '%)', fmt='', cmap='Blues', cbar=False, ax=ax,
                linewidths=2, linecolor=FUNDO, annot_kws={'size': 8})
    ax.set(xlabel='Perfil previsto pelo RF', ylabel='Perfil formado', title=f'Consistência da classificação dos perfis (OOB = {rf_at.oob_score_:.1%})')
    ax.tick_params(axis='x', rotation=20); ax.tick_params(axis='y', rotation=0); ax.grid(False); salvar(fig, pasta, '09_matriz_confusao_atribuicao.png')
    # 10 - comparacao do numero de perfis
    fig, axs = plt.subplots(len(K_COMPARAR), 1, figsize=(10, 1.6 * sum(K_COMPARAR) * .55 + 1.2 * len(K_COMPARAR)))
    for ax, k in zip(np.atleast_1d(axs), K_COMPARAR):
        t = XQ.iloc[amostra].groupby(labs[k]).mean(); vk = pd.Series(df['Q18_variacao'].values[amostra]).groupby(labs[k]).mean()
        t.index = [f'{n} ({c / len(amostra):.0%})' for n, c in zip(nomear(t, vk), np.bincount(labs[k]))]
        sns.heatmap(t[ordem_t], annot=True, fmt='.1f', cmap='Blues', vmin=1, vmax=5, ax=ax, cbar=False, linewidths=1.5, linecolor=FUNDO, annot_kws={'size': 7})
        ax.set_title(f'{k} perfis', fontsize=10, loc='left'); ax.tick_params(axis='y', rotation=0, labelsize=8); ax.grid(False)
        ax.set_xticklabels([]) if k != K_COMPARAR[-1] else (ax.tick_params(axis='x', rotation=40), plt.setp(ax.get_xticklabels(), ha='right'))
    fig.suptitle('Comparação entre quantidades de perfis (média por tarefa)', fontsize=11, fontweight='bold', color=TXT)
    salvar(fig, pasta, '10_comparacao_numero_de_perfis.png')

    info = pd.Series({'Estudantes classificados': len(df), 'Amostra usada na proximidade': len(amostra), 'Número de perfis': N_PERFIS,
                      'Acerto OOB real x sintético (acaso = 0,5)': round(rf_ns.oob_score_, 4),
                      'Acerto OOB do RF que atribui os perfis': round(rf_at.oob_score_, 4),
                      'Estabilidade entre duas execuções (ARI)': round(ari, 4)}).to_frame('Valor')
    tab = pd.concat([perfil_tab, extra], axis=1).T.round(3); tab.index.name = 'Tarefa'
    res = {'Resumo': info, 'Perfil médio por tarefa': tab, 'Tamanho dos perfis': tam.to_frame('n').assign(**{'%': (tam / tam.sum() * 100).round(1)}),
           'Importância das tarefas': imp.sort_values('Permutação', ascending=False).round(5), 'Consistência (OOB)': cm}
    return pn, nomes, cores, res

# ============================ ETAPA 2 - PERGUNTAS EXTRAS -> PERFIL ============
def montar_X2(idx_tr):
    paises = df.loc[idx_tr, 'Q1'].value_counts(); manter = paises[paises >= MIN_PAIS].index
    pais = df['Q1'].where(df['Q1'].isin(manter), 'Outro').fillna('Sem resposta')
    partes = [pd.get_dummies(pais, prefix='Q1', dtype=float)]
    for q in ['Q2', 'Q36', 'Q38']: partes.append(pd.get_dummies(df[q].map(CAT[q]).fillna('Sem resposta'), prefix=q, dtype=float))
    num = pd.DataFrame({'Q3': df['Q3'], 'Q6_privada': (df['Q6'] == 2).where(df['Q6'].notna()).astype(float),
                        'Q37_recebe_auxilio': (df['Q37'] == 1).where(df['Q37'].notna()).astype(float), 'Q39': df['Q39'],
                        **{f'Q13_{n}': df[c] for c, n in IAS.items()}, 'Q13_qtd_outras_IAs': df['nIA']})
    return pd.concat([num] + partes, axis=1)

def grupo(col): return 'Q13' if col.startswith('Q13') else col.split('_')[0]

def nome_var(c):
    return c.replace('Q1_', 'País: ').replace('Q2_', 'Gênero: ').replace('Q36_', 'Moradia: ').replace('Q38_', 'Trabalho: ') \
        .replace('Q13_qtd_outras_IAs', 'Qtd. de outras IAs').replace('Q13_', 'Usa ').replace('Q6_privada', 'Instituição privada') \
        .replace('Q37_recebe_auxilio', 'Recebe auxílio').replace('Q39', 'Status econômico').replace('Q3', 'Idade')

def etapa2(pn, nomes, cores, pasta):
    y = pn.map({n: i for i, n in enumerate(nomes)}).astype(int); k = len(nomes)
    idx_tr, _ = train_test_split(df.index, test_size=TEST_SIZE, stratify=y, random_state=SEED)
    X = montar_X2(idx_tr)
    X = pd.DataFrame(SimpleImputer(strategy='median').fit(X.loc[idx_tr]).transform(X), index=X.index, columns=X.columns)
    X_tr, X_te, y_tr, y_te = X.loc[idx_tr], X.drop(idx_tr), y.loc[idx_tr], y.drop(idx_tr)
    rf = RandomForestClassifier(**RF_PARAMS)
    cv = cross_validate(rf, X_tr, y_tr, cv=StratifiedKFold(5, shuffle=True, random_state=SEED), scoring=['balanced_accuracy', 'roc_auc_ovr'])
    rf.fit(X_tr, y_tr); prob = rf.predict_proba(X_te); pred = prob.argmax(axis=1)
    m = pd.Series({'Acurácia': accuracy_score(y_te, pred), 'Acurácia balanceada': balanced_accuracy_score(y_te, pred),
                   'F1-macro': f1_score(y_te, pred, average='macro'), 'AUC-ROC (média um-contra-todos)': roc_auc_score(y_te, prob, multi_class='ovr'),
                   'Kappa de Cohen': cohen_kappa_score(y_te, pred), 'Acurácia balanceada CV (5-fold)': cv['test_balanced_accuracy'].mean(),
                   'AUC-ROC CV (5-fold)': cv['test_roc_auc_ovr'].mean()}).round(4)
    rel = pd.DataFrame(classification_report(y_te, pred, target_names=nomes, output_dict=True)).T.round(3)
    # 01 - metricas
    mm = m[['Acurácia', 'Acurácia balanceada', 'F1-macro', 'AUC-ROC (média um-contra-todos)']]
    ref = [y_te.value_counts(normalize=True).max(), 1 / k, np.nan, .5]
    fig, ax = plt.subplots(figsize=(7, 3.8)); x_ = np.arange(len(mm)); ax.bar(x_, mm.values, color=cores[0], width=.55)
    for i, (v, r) in enumerate(zip(mm.values, ref)):
        ax.text(i, v + .02, f'{v:.3f}', ha='center', fontsize=8.5, color=TXT)
        if not np.isnan(r): ax.plot([i - .3, i + .3], [r, r], color=TXT, lw=1.2, ls='--')
    ax.set_xticks(x_, ['Acurácia', 'Acurácia\nbalanceada', 'F1-macro', 'AUC-ROC']); ax.set_ylim(0, 1); ax.grid(axis='x', visible=False)
    ax.set_title('Desempenho ao prever o perfil pelas perguntas extras\n(tracejado = acerto ao acaso)'); salvar(fig, pasta, '01_metricas.png')
    # 02 - matriz de confusao
    cm = pd.DataFrame(confusion_matrix(y_te, pred), index=nomes, columns=nomes); cmp = cm.div(cm.sum(axis=1), axis=0) * 100
    fig, ax = plt.subplots(figsize=(1.6 * k + 2.5, 1.3 * k + 1.5))
    sns.heatmap(cmp, annot=cm.astype(str) + '\n(' + cmp.round(0).astype(int).astype(str) + '%)', fmt='', cmap='Blues', cbar=False, ax=ax,
                linewidths=2, linecolor=FUNDO, annot_kws={'size': 8})
    ax.set(xlabel='Perfil previsto', ylabel='Perfil real', title='Matriz de confusão (conjunto de teste)'); ax.tick_params(axis='x', rotation=20)
    ax.tick_params(axis='y', rotation=0); ax.grid(False); salvar(fig, pasta, '02_matriz_confusao.png')
    # 03 - curvas ROC um-contra-todos
    fig, ax = plt.subplots(figsize=(5.5, 5))
    for i, nm in enumerate(nomes): RocCurveDisplay.from_predictions(y_te == i, prob[:, i], ax=ax, name=nm, color=cores[i], lw=2)
    ax.plot([0, 1], [0, 1], ls='--', color=TXT2, lw=1, label='Acaso (AUC = 0,5)'); ax.legend(loc='lower right', fontsize=8)
    ax.set(title='Curvas ROC por perfil (um contra todos)', xlabel='Taxa de falsos positivos', ylabel='Taxa de verdadeiros positivos')
    salvar(fig, pasta, '03_curvas_roc.png')
    # 04 - importancia por pergunta (todas as colunas da pergunta embaralhadas juntas)
    rng = np.random.RandomState(SEED); ref_bac = balanced_accuracy_score(y_te, pred); grupos, linhas = {}, []
    for c in X.columns: grupos.setdefault(grupo(c), []).append(c)
    for gq, cols in grupos.items():
        qd = []
        for _ in range(10):
            Xp = X_te.copy(); Xp[cols] = X_te[cols].values[rng.permutation(len(X_te))]
            qd.append(ref_bac - balanced_accuracy_score(y_te, rf.predict(Xp)))
        linhas.append({'Pergunta': PERGUNTA[gq], 'Queda': np.mean(qd), 'dp': np.std(qd)})
    imp_q = pd.DataFrame(linhas).sort_values('Queda').round(5)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    barras_h(ax, imp_q.Pergunta, imp_q.Queda * 100, COR_TOPO, erro=imp_q.dp * 100, fmt='{:.2f}')
    ax.set(xlabel='Queda na acurácia balanceada ao embaralhar a pergunta (p.p.)', title='Importância de cada pergunta extra'); salvar(fig, pasta, '04_importancia_por_pergunta.png')
    # 05 / 06 - importancia por variavel
    perm = permutation_importance(rf, X_te, y_te, scoring='balanced_accuracy', n_repeats=10, random_state=SEED, n_jobs=-1)
    imp_v = pd.DataFrame({'Variável': X.columns, 'Pergunta': [PERGUNTA[grupo(c)] for c in X.columns], 'Permutação': perm.importances_mean,
                          'Permutação dp': perm.importances_std, 'Gini': rf.feature_importances_}).sort_values('Permutação', ascending=False).round(5)
    for col, arq, tit, xl, esc in [('Permutação', '05_importancia_variaveis_permutacao.png', '20 variáveis mais importantes (permutação)', 'Queda na acurácia balanceada (p.p.)', 100),
                                   ('Gini', '06_importancia_variaveis_gini.png', '20 variáveis mais importantes (Gini)', 'Importância Gini', 1)]:
        t = imp_v.nlargest(20, col).iloc[::-1]; fig, ax = plt.subplots(figsize=(7.5, 6))
        barras_h(ax, [nome_var(c) for c in t['Variável']], t[col] * esc, COR_TOPO, erro=t['Permutação dp'] * 100 if esc == 100 else None,
                 fmt='{:.2f}' if esc == 100 else '{:.3f}')
        ax.set(xlabel=xl, title=tit); salvar(fig, pasta, arq)
    # 07 - associacao estatistica direta entre cada pergunta e o perfil
    linhas = []
    def cramer(serie, nome):
        ct = pd.crosstab(serie, pn); ct = ct[ct.sum(axis=1) >= 30]; chi2, p, _, _ = chi2_contingency(ct)
        linhas.append({'Pergunta': nome, 'Medida': 'V de Cramér', 'Efeito': np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1))), 'p-valor': p})
    cramer(df['Q1'], PERGUNTA['Q1'])
    for q in ['Q2', 'Q6', 'Q36', 'Q37', 'Q38', 'Q39']: cramer(df[q].map(CAT[q]), PERGUNTA[q])
    for c, n in IAS.items(): cramer(df[c], f'Usa {n} (Q13)')
    for c, nome in [('Q3', PERGUNTA['Q3']), ('nIA', 'Qtd. de outras IAs (Q13)')]:
        g = [v.dropna().values for _, v in df[c].groupby(pn)]; H, p = kruskal(*g); n_ = sum(map(len, g))
        linhas.append({'Pergunta': nome, 'Medida': 'ε² (Kruskal-Wallis)', 'Efeito': max((H - k + 1) / (n_ - k), 0), 'p-valor': p})
    a = pd.DataFrame(linhas).sort_values('Efeito').round(4)
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    barras_h(ax, [f'{p} [ε²]' if 'ε' in md else p for p, md in zip(a.Pergunta, a.Medida)], a.Efeito, cores[0])
    for x_, lb in [(.1, 'fraca'), (.3, 'moderada')]: ax.axvline(x_, color=TXT2, lw=.8, ls=':'); ax.text(x_, len(a) - .4, f' {lb}', fontsize=7.5, color=TXT2)
    ax.set(xlabel='Tamanho do efeito (V de Cramér; ε² para idade e qtd. de IAs)', title='Associação direta de cada pergunta com o perfil')
    salvar(fig, pasta, '07_associacao_estatistica.png')
    # 08 - composicao dos perfis por categoria
    faixa = pd.cut(df['Q3'], [17, 20, 23, 26, 30, 40, 100], labels=['18-20', '21-23', '24-26', '27-30', '31-40', '41 ou mais']).astype(object)
    paineis = [(df['Q2'].map(CAT['Q2']), list(CAT['Q2'].values()), 'Gênero'), (faixa, ['18-20', '21-23', '24-26', '27-30', '31-40', '41 ou mais'], 'Idade'),
               (df['Q6'].map(CAT['Q6']), list(CAT['Q6'].values()), 'Instituição'), (df['Q36'].map(CAT['Q36']), list(CAT['Q36'].values()), 'Área de moradia'),
               (df['Q37'].map(CAT['Q37']), list(CAT['Q37'].values()), 'Auxílio financeiro'), (df['Q38'].map(CAT['Q38']), list(CAT['Q38'].values()), 'Situação de trabalho'),
               (df['Q39'].map(CAT['Q39']), list(CAT['Q39'].values()), 'Status econômico'), (df['nIA'], [0, 1, 2, 3, 4, 5], 'Qtd. de outras IAs usadas')]
    fig, axs = plt.subplots(4, 2, figsize=(12, 13)); comp = {}
    for ax, (s, ordem, tit) in zip(axs.flat, paineis):
        ct = pd.crosstab(s, pn); ct = ct[ct.sum(axis=1) >= 30].reindex([o for o in ordem if o in ct.index])[nomes]
        t = ct.div(ct.sum(axis=1), axis=0) * 100; t.index = [f'{i} (n = {n:,})'.replace(',', '.') for i, n in zip(t.index, ct.sum(axis=1))]
        empilhado(ax, t, cores, tit); comp[tit] = t.round(1)
    fig.legend(*axs.flat[0].get_legend_handles_labels(), loc='lower center', ncol=k)
    fig.suptitle('Composição dos perfis por categoria (% dos estudantes de cada categoria)', fontsize=12, fontweight='bold', color=TXT)
    fig.tight_layout(rect=(0, .03, 1, .97)); fig.savefig(os.path.join(pasta, '08_composicao_por_categoria.png'), dpi=200); plt.close(fig)
    # 09 - composicao por IA usada
    linhas_ia = {}
    for c, n in IAS.items():
        for v, r in [(1, 'usa'), (0, 'não usa')]: linhas_ia[f'{n} - {r}'] = pn[df[c] == v].value_counts(normalize=True).reindex(nomes).fillna(0) * 100
    t = pd.DataFrame(linhas_ia).T.iloc[::-1]; fig, ax = plt.subplots(figsize=(9, 5.5)); empilhado(ax, t, cores, '')
    ax.set_title('Composição dos perfis entre quem usa e quem não usa cada IA'); ax.set_xlabel('% dos estudantes')
    ax.legend(loc='upper center', bbox_to_anchor=(.5, -.1), ncol=k); salvar(fig, pasta, '09_composicao_por_ia.png'); comp['Outras IAs'] = t.round(1)
    # 10 - paises (25 com mais respondentes, ordenados pelo % do perfil de maior uso)
    ct = pd.crosstab(df['Q1'], pn)[nomes]; ct = ct.loc[ct.sum(axis=1).nlargest(25).index]
    t = ct.div(ct.sum(axis=1), axis=0) * 100; t = t.sort_values(nomes[-1])
    t.index = [f'{i} (n = {n:,})'.replace(',', '.') for i, n in zip(t.index, ct.loc[t.index].sum(axis=1))]
    fig, ax = plt.subplots(figsize=(9.5, 9)); empilhado(ax, t, cores, '')
    ax.set_title(f'Composição dos perfis nos 25 países com mais respondentes\n(ordenados pelo % de "{nomes[-1]}")'); ax.set_xlabel('% dos estudantes')
    ax.legend(loc='upper center', bbox_to_anchor=(.5, -.06), ncol=k); salvar(fig, pasta, '10_composicao_por_pais.png'); comp['País'] = t.round(1)
    # 11 - dependencia parcial: chance de cada perfil conforme idade, status economico e qtd. de IAs
    fig, axs = plt.subplots(1, 3, figsize=(12, 4))
    for i, nm in enumerate(nomes):
        PartialDependenceDisplay.from_estimator(rf, X_te, ['Q3', 'Q39', 'Q13_qtd_outras_IAs'], target=i, ax=axs, line_kw={'color': cores[i], 'lw': 2, 'label': nm})
    for ax, t_ in zip(axs, ['Idade', 'Status econômico (1 a 5)', 'Qtd. de outras IAs']): ax.set_xlabel(t_); ax.set_ylabel('Prob. prevista do perfil')
    lim = (min(a_.get_ylim()[0] for a_ in axs), max(a_.get_ylim()[1] for a_ in axs)); [a_.set_ylim(lim) for a_ in axs]
    h_, l_ = axs[0].get_legend_handles_labels(); [a_.get_legend().remove() for a_ in axs if a_.get_legend()]
    fig.legend(h_[:k], l_[:k], loc='lower center', ncol=k)
    fig.suptitle('Dependência parcial: efeito isolado de cada variável no modelo', fontsize=11, fontweight='bold', color=TXT)
    fig.tight_layout(rect=(0, .08, 1, 1)); fig.savefig(os.path.join(pasta, '11_dependencia_parcial.png'), dpi=200); plt.close(fig)
    out = {'Métricas': m.to_frame('Random Forest'), 'Relatório por classe': rel, 'Matriz de confusão': cm,
           'Importância por pergunta': imp_q.sort_values('Queda', ascending=False), 'Importância por variável': imp_v,
           'Associação estatística': a.sort_values('Efeito', ascending=False)}
    out.update({f'Composição - {kk}'[:31]: v for kk, v in comp.items()})
    return out

# ============================ EXECUCAO ========================================
p1, p2 = os.path.join(SAIDA, 'etapa1_perfis_Q18'), os.path.join(SAIDA, 'etapa2_perguntas_extras')
for p in (p1, p2): os.makedirs(p, exist_ok=True)
pn, nomes, cores, r1 = etapa1(p1)
print('Perfis:', pn.value_counts().reindex(nomes).to_dict())
r2 = etapa2(pn, nomes, cores, p2)
for nome, r, pasta in [('etapa1', r1, p1), ('etapa2', r2, p2)]:
    with pd.ExcelWriter(os.path.join(pasta, f'{nome}_resultados.xlsx')) as w:
        for aba, t in r.items(): t.to_excel(w, sheet_name=aba[:31])
pd.DataFrame({'Perfil': pn}).join(df[['Q1', 'Q2', 'Q3', 'Q18_media']]).to_excel(os.path.join(SAIDA, 'perfil_de_cada_estudante.xlsx'))
print('\nEtapa 1:\n', r1['Resumo'].to_string(), '\n', r1['Perfil médio por tarefa'].to_string(), '\n', r1['Importância das tarefas'].head(6).to_string(index=False))
print('\nEtapa 2:\n', r2['Métricas'].T.to_string(), '\n', r2['Importância por pergunta'].to_string(index=False))
print(r2['Associação estatística'][['Pergunta', 'Medida', 'Efeito']].to_string(index=False))
print('\nResultados salvos em', SAIDA)
