# Random Forest em 2 etapas - super-usuario x usuario comum do ChatGPT
#  Etapa 1: a partir da Q18 (frequencia de uso por tarefa), separa super-usuarios de usuarios comuns
#           e mostra quais tarefas mais distinguem os dois grupos.
#  Etapa 2: tenta prever esse rotulo pelas perguntas extras (Q1, Q2, Q3, Q6, Q13, Q36, Q37, Q38, Q39)
#           e mostra quais caracteristicas do aluno mais se associam a ser super-usuario.
# Super-usuario: estudante cuja media de uso na Q18 e >= LIMIAR (padrao 3,5 = entre "as vezes" e "frequentemente").
# Todo o processo usa apenas Random Forest (nao ha K-means nem outro agrupamento).
import os, warnings, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt, seaborn as sns
from scipy.stats import chi2_contingency, spearmanr
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score,
                             cohen_kappa_score, confusion_matrix, classification_report, RocCurveDisplay, PrecisionRecallDisplay)
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance, PartialDependenceDisplay
warnings.filterwarnings('ignore')

# ============================ CONFIGURACAO =====================================
PASTA = os.path.dirname(os.path.abspath(__file__))
DATASET = os.environ.get('DATASET', os.path.join(PASTA, 'final_dataset.xlsx'))
SAIDA = os.environ.get('SAIDA', os.path.join(PASTA, 'Resultados_RF_superusuario'))
LIMIAR = 3.5
SEED, TEST_SIZE, MIN_PAIS = 42, 0.25, 100
RF_PARAMS = dict(n_estimators=300, max_features='sqrt', min_samples_leaf=5, class_weight='balanced', random_state=SEED, n_jobs=-1)

# ============================ ROTULOS ===========================================
Q18 = {'Q18a': 'Escrita acadêmica', 'Q18b': 'Escrita profissional', 'Q18c': 'Escrita criativa', 'Q18d': 'Revisão de textos',
       'Q18e': 'Geração de ideias', 'Q18f': 'Tradução', 'Q18g': 'Resumos', 'Q18h': 'Cálculos', 'Q18i': 'Apoio ao estudo',
       'Q18j': 'Assistência pessoal', 'Q18k': 'Apoio à pesquisa', 'Q18l': 'Programação'}
IAS = {'Q13b': 'Copilot', 'Q13c': 'Gemini', 'Q13d': 'Perplexity', 'Q13e': 'Claude', 'Q13f': 'Outra IA'}
CAT = {'Q2': {1: 'Masculino', 2: 'Feminino', 3: 'Outro', 4: 'Prefiro não dizer'},
       'Q6': {1: 'Pública', 2: 'Privada'},
       'Q36': {1: 'Urbana', 2: 'Suburbana', 3: 'Rural'},
       'Q37': {1: 'Recebe auxílio', 2: 'Não recebe'},
       'Q38': {1: 'Trabalho integral', 2: 'Meio período', 3: 'Não trabalha'},
       'Q39': {1: 'Muito abaixo da média', 2: 'Abaixo da média', 3: 'Na média', 4: 'Acima da média', 5: 'Muito acima da média'}}
PERGUNTA = {'Q1': 'País (Q1)', 'Q2': 'Gênero (Q2)', 'Q3': 'Idade (Q3)', 'Q6': 'Instituição pública/privada (Q6)',
            'Q13': 'Outras IAs usadas (Q13)', 'Q36': 'Área de moradia (Q36)', 'Q37': 'Auxílio financeiro (Q37)',
            'Q38': 'Situação de trabalho (Q38)', 'Q39': 'Status econômico (Q39)'}
NOMES = {'comum': 'Usuário comum', 'super': 'Super-usuário'}

# ============================ ESTILO DOS GRAFICOS =============================
COR = {'comum': '#2a78d6', 'super': '#eb6834'}
TXT, TXT2, GRADE, FUNDO = '#0b0b0b', '#52514e', '#e5e4e0', '#ffffff'
plt.rcParams.update({'font.size': 9, 'axes.edgecolor': GRADE, 'axes.labelcolor': TXT2, 'xtick.color': TXT2, 'ytick.color': TXT2,
                     'axes.titlesize': 11, 'axes.titleweight': 'bold', 'axes.titlecolor': TXT, 'axes.grid': True,
                     'grid.color': GRADE, 'grid.linewidth': .6, 'axes.axisbelow': True, 'axes.spines.top': False,
                     'axes.spines.right': False, 'figure.facecolor': FUNDO, 'axes.facecolor': FUNDO, 'legend.frameon': False})

def salvar(fig, pasta, nome):
    fig.tight_layout(); fig.savefig(os.path.join(pasta, nome), dpi=200); plt.close(fig)

def wilson(k, n, z=1.96):
    if n == 0: return np.nan, np.nan
    p = k / n; d = 1 + z**2 / n; c = (p + z**2 / (2 * n)) / d; m = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / d
    return c - m, c + m

def barras_h(ax, rotulos, valores, cor, erro=None, fmt='{:.3f}'):
    y = np.arange(len(valores))
    ax.barh(y, valores, xerr=erro, color=cor, height=.7, error_kw={'lw': .8, 'ecolor': TXT2})
    ax.set_yticks(y, rotulos); ax.grid(axis='y', visible=False)
    fim = np.asarray(valores) + (np.asarray(erro) if erro is not None else 0)
    for i, (v, f) in enumerate(zip(valores, fim)): ax.text(max(f, v, 0), i, '  ' + fmt.format(v), va='center', fontsize=7.5, color=TXT2)

# ============================ DADOS ===========================================
df = pd.read_excel(DATASET)
df['Q3'] = pd.to_numeric(df['Q3'], errors='coerce')
df = df[df[list(Q18)].notna().all(axis=1)].copy()          # quem respondeu toda a Q18
df['Q18_media'] = df[list(Q18)].mean(axis=1)
df['nIA'] = df[list(IAS)].sum(axis=1, min_count=1)
print(f'Respondentes com Q18 completa: {len(df)}')

def rotular():
    """Rotulo: 1 = super-usuario (media da Q18 >= LIMIAR), 0 = usuario comum."""
    return (df['Q18_media'] >= LIMIAR).astype(int)

def metricas(y, pred, prob):
    return {'Acurácia': accuracy_score(y, pred), 'Acurácia balanceada': balanced_accuracy_score(y, pred),
            'F1-macro': f1_score(y, pred, average='macro'), 'AUC-ROC': roc_auc_score(y, prob), 'Kappa de Cohen': cohen_kappa_score(y, pred)}

def treinar(X, y, pasta, prefixo, rotulo_figura):
    """Treina o Random Forest, avalia e salva matriz de confusao. Devolve tudo o que as etapas precisam."""
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED)
    rf = RandomForestClassifier(**RF_PARAMS)
    cv = cross_validate(rf, X_tr, y_tr, cv=StratifiedKFold(5, shuffle=True, random_state=SEED), scoring=['balanced_accuracy', 'roc_auc'])
    rf.fit(X_tr, y_tr); prob = rf.predict_proba(X_te)[:, 1]; pred = (prob >= .5).astype(int)
    m = pd.Series(metricas(y_te, pred, prob)).round(4)
    m['Acurácia balanceada CV (5-fold)'] = round(cv['test_balanced_accuracy'].mean(), 4)
    m['AUC-ROC CV (5-fold)'] = round(cv['test_roc_auc'].mean(), 4)
    m['% super-usuários no teste (referência)'] = round(y_te.mean(), 4)
    rel = pd.DataFrame(classification_report(y_te, pred, target_names=list(NOMES.values()), output_dict=True)).T.round(3)
    cm = pd.DataFrame(confusion_matrix(y_te, pred), index=list(NOMES.values()), columns=list(NOMES.values()))
    fig, ax = plt.subplots(figsize=(4.8, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, ax=ax, annot_kws={'size': 11}, linewidths=2, linecolor=FUNDO)
    ax.set(xlabel='Classe prevista', ylabel='Classe real', title=f'Matriz de confusão - {rotulo_figura}'); ax.grid(False)
    salvar(fig, pasta, f'{prefixo}_matriz_confusao.png')
    return rf, X_tr, X_te, y_tr, y_te, prob, pred, m, rel, cm

# ============================ ETAPA 1 =========================================
def etapa1(y, pasta):
    g = y.map({0: 'comum', 1: 'super'})
    tarefas = list(Q18.values())
    # 01 - distribuicao da media da Q18 por grupo
    fig, ax = plt.subplots(figsize=(7, 3.8)); bins = np.arange(1, 5.01, 1 / 12)
    for k in ['comum', 'super']:
        ax.hist(df.loc[g == k, 'Q18_media'], bins=bins, color=COR[k], label=f'{NOMES[k]} (n = {(g == k).sum():,})'.replace(',', '.'), edgecolor=FUNDO, linewidth=.5)
    ax.axvline(LIMIAR, color=TXT, lw=1, ls='--'); ax.text(LIMIAR, ax.get_ylim()[1] * .95, f'  limiar = {LIMIAR}', fontsize=8, color=TXT2)
    ax.set(xlabel='Média de uso na Q18 (1 = nunca, 5 = sempre)', ylabel='Número de estudantes', title='Distribuição da intensidade de uso por grupo'); ax.legend()
    salvar(fig, pasta, '01_distribuicao_media_q18.png')
    # tabelas de perfil
    perfil = df.groupby(g)[list(Q18)].mean().rename(columns=Q18).T[['comum', 'super']]
    perfil.columns = [NOMES['comum'], NOMES['super']]; perfil['Diferença'] = perfil.iloc[:, 1] - perfil.iloc[:, 0]
    perfil = perfil.sort_values('Diferença')
    # 02 - barras agrupadas por tarefa
    fig, ax = plt.subplots(figsize=(7.5, 6)); y_ = np.arange(len(perfil)); h = .38
    for i, (k, col) in enumerate([('comum', NOMES['comum']), ('super', NOMES['super'])]):
        ax.barh(y_ + (i - .5) * (h + .02), perfil[col], height=h, color=COR[k], label=col)
    ax.set_yticks(y_, perfil.index); ax.set_xlim(1, 5); ax.set_xlabel('Frequência média (1 = nunca, 5 = sempre)')
    ax.set_title('Frequência média de uso por tarefa'); ax.legend(loc='lower right'); ax.grid(axis='y', visible=False)
    salvar(fig, pasta, '02_media_por_tarefa_barras.png')
    # 03 - mapa de calor do perfil
    fig, ax = plt.subplots(figsize=(9, 2.8))
    sns.heatmap(perfil.iloc[:, :2].T.loc[:, perfil.sort_values(NOMES['super'], ascending=False).index], annot=True, fmt='.2f', cmap='Blues',
                vmin=1, vmax=5, ax=ax, linewidths=2, linecolor=FUNDO, cbar_kws={'label': 'Média (1 a 5)'})
    ax.set_title('Perfil de uso por tarefa'); ax.tick_params(axis='y', rotation=0); ax.set_ylabel(''); ax.tick_params(axis='x', rotation=40); plt.setp(ax.get_xticklabels(), ha='right'); ax.grid(False)
    salvar(fig, pasta, '03_perfil_mapa_de_calor.png')
    # 04 - diferenca entre os grupos (grafico de halteres)
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    for i, (t, r) in enumerate(perfil.iterrows()):
        ax.plot([r[NOMES['comum']], r[NOMES['super']]], [i, i], color=GRADE, lw=3, zorder=1)
        ax.text(r[NOMES['super']] + .06, i, f'+{r["Diferença"]:.2f}', va='center', fontsize=7.5, color=TXT2)
    for k in ['comum', 'super']:
        ax.scatter(perfil[NOMES[k]], range(len(perfil)), s=60, color=COR[k], label=NOMES[k], zorder=2, edgecolor=FUNDO, linewidth=1.5)
    ax.set_yticks(range(len(perfil)), perfil.index); ax.set_xlim(1, 5.3); ax.grid(axis='y', visible=False)
    ax.set(xlabel='Frequência média (1 = nunca, 5 = sempre)', title='Distância entre os grupos em cada tarefa'); ax.legend(loc='lower right')
    salvar(fig, pasta, '04_diferenca_entre_grupos.png')
    # 05 - radar
    ang = np.linspace(0, 2 * np.pi, len(tarefas), endpoint=False).tolist(); ang += ang[:1]
    fig, ax = plt.subplots(figsize=(6.2, 6.2), subplot_kw={'polar': True})
    for k in ['comum', 'super']:
        v = perfil.loc[tarefas, NOMES[k]].tolist(); v += v[:1]
        ax.plot(ang, v, color=COR[k], lw=2, label=NOMES[k]); ax.fill(ang, v, color=COR[k], alpha=.12)
    ax.set_xticks(ang[:-1], tarefas, fontsize=8); ax.set_ylim(1, 5); ax.set_yticks([2, 3, 4, 5]); ax.set_title('Perfil de uso (radar)', pad=18)
    ax.legend(loc='upper right', bbox_to_anchor=(1.15, 1.1)); ax.spines['polar'].set_color(GRADE)
    salvar(fig, pasta, '05_perfil_radar.png')
    # 06 - distribuicao das respostas (escala Likert) em cada grupo
    escala = ['Nunca', 'Raramente', 'Às vezes', 'Frequentemente', 'Sempre']; cores = sns.color_palette('Blues', 5)
    fig, axs = plt.subplots(1, 2, figsize=(10, 5), sharey=True, gridspec_kw={'wspace': .06}); ordem = perfil.index
    for ax, k in zip(axs, ['comum', 'super']):
        dist = pd.DataFrame({Q18[c]: df.loc[g == k, c].value_counts(normalize=True).reindex(range(1, 6), fill_value=0) for c in Q18}).T.loc[ordem] * 100
        esq = np.zeros(len(dist))
        for j, nv in enumerate(range(1, 6)):
            ax.barh(range(len(dist)), dist[nv], left=esq, color=cores[j], height=.75, edgecolor=FUNDO, linewidth=1, label=escala[j]); esq += dist[nv].values
        ax.set_yticks(range(len(dist)), dist.index); ax.set_xlim(0, 100); ax.set_title(NOMES[k]); ax.set_xlabel('% das respostas'); ax.grid(axis='y', visible=False)
    fig.legend(*axs[0].get_legend_handles_labels(), loc='lower center', ncol=5, bbox_to_anchor=(.55, 0))
    fig.subplots_adjust(left=.17, right=.98, top=.93, bottom=.17, wspace=.06)
    fig.savefig(os.path.join(pasta, '06_distribuicao_respostas_por_grupo.png'), dpi=200); plt.close(fig)
    # Random Forest: Q18 -> super-usuario
    X = df[list(Q18)].rename(columns=Q18)
    rf, X_tr, X_te, y_tr, y_te, prob, pred, m, rel, cm = treinar(X, y, pasta, '07', 'Etapa 1 (Q18)')
    perm = permutation_importance(rf, X_te, y_te, scoring='balanced_accuracy', n_repeats=10, random_state=SEED, n_jobs=-1)
    imp = pd.DataFrame({'Tarefa': X.columns, 'Permutação': perm.importances_mean, 'Permutação dp': perm.importances_std,
                        'Gini': rf.feature_importances_}).sort_values('Permutação', ascending=False).round(5)
    # 08 / 09 - importancia das tarefas
    for col, arq, tit, xl in [('Permutação', '08_importancia_tarefas_permutacao.png', 'Tarefas que mais separam os grupos (permutação)',
                               'Queda na acurácia balanceada (p.p.)'),
                              ('Gini', '09_importancia_tarefas_gini.png', 'Tarefas que mais separam os grupos (Gini)', 'Importância Gini')]:
        t = imp.sort_values(col); esc = 100 if col == 'Permutação' else 1
        fig, ax = plt.subplots(figsize=(7, 5))
        barras_h(ax, t.Tarefa, t[col] * esc, COR['super'], erro=t['Permutação dp'] * 100 if col == 'Permutação' else None,
                 fmt='{:.1f}' if col == 'Permutação' else '{:.3f}')
        ax.set(xlabel=xl, title=tit); salvar(fig, pasta, arq)
    perfil_out = perfil.copy(); perfil_out.index.name = 'Tarefa'
    return {'Perfil por tarefa': perfil_out.round(3), 'Métricas': m.to_frame('Random Forest'), 'Relatório por classe': rel,
            'Matriz de confusão': cm, 'Importância das tarefas': imp,
            'Tamanho dos grupos': g.map(NOMES).value_counts().to_frame('n').assign(**{'%': lambda d: (d.n / d.n.sum() * 100).round(1)})}

# ============================ ETAPA 2 =========================================
def montar_X2(idx_tr):
    """Matriz de entrada da etapa 2 (so as perguntas extras). Paises raros e sem resposta viram categorias proprias."""
    paises = df.loc[idx_tr, 'Q1'].value_counts(); manter = paises[paises >= MIN_PAIS].index
    pais = df['Q1'].where(df['Q1'].isin(manter), 'Outro').fillna('Sem resposta')
    partes = [pd.get_dummies(pais, prefix='Q1', dtype=float)]
    for q in ['Q2', 'Q36', 'Q38']:
        partes.append(pd.get_dummies(df[q].map(CAT[q]).fillna('Sem resposta'), prefix=q, dtype=float))
    num = pd.DataFrame({'Q3': df['Q3'], 'Q6_privada': (df['Q6'] == 2).where(df['Q6'].notna()).astype(float),
                        'Q37_recebe_auxilio': (df['Q37'] == 1).where(df['Q37'].notna()).astype(float), 'Q39': df['Q39'],
                        **{f'Q13_{n}': df[c] for c, n in IAS.items()}, 'Q13_qtd_outras_IAs': df['nIA']})
    return pd.concat([num] + partes, axis=1)

def grupo(col): return 'Q13' if col.startswith('Q13') else col.split('_')[0]

def assoc(y):
    """Associacao estatistica direta entre cada pergunta extra e o rotulo (sem modelo)."""
    linhas = []
    def cramer(serie, nome, medida='V de Cramér'):
        ct = pd.crosstab(serie, y); ct = ct[ct.sum(axis=1) >= 30]
        chi2, p, _, _ = chi2_contingency(ct); v = np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1)))
        linhas.append({'Pergunta': nome, 'Medida': medida, 'Efeito': v, 'p-valor': p, 'n': int(ct.values.sum())})
    cramer(df['Q1'], PERGUNTA['Q1'])
    for q in ['Q2', 'Q6', 'Q36', 'Q37', 'Q38', 'Q39']: cramer(df[q].map(CAT[q]), PERGUNTA[q])
    for c, n in IAS.items(): cramer(df[c], f'Usa {n} (Q13)')
    for c, nome in [('Q3', PERGUNTA['Q3']), ('nIA', 'Qtd. de outras IAs (Q13)')]:
        x = df[[c]].assign(y=y).dropna(); r, p = spearmanr(x[c], x.y)
        linhas.append({'Pergunta': nome, 'Medida': '|ρ| de Spearman', 'Efeito': abs(r), 'p-valor': p, 'n': len(x)})
    a = pd.DataFrame(linhas)
    a['Força'] = pd.cut(a.Efeito, [-1, .1, .3, .5, 2], labels=['desprezível', 'fraca', 'moderada', 'forte'])
    return a.sort_values('Efeito', ascending=False).round(4)

def taxa(serie, y, ordem=None, min_n=30):
    t = pd.DataFrame({'c': serie, 'y': y}).dropna().groupby('c').y.agg(['sum', 'count'])
    t = t[t['count'] >= min_n]; ci = [wilson(k, n) for k, n in zip(t['sum'], t['count'])]
    t['%'] = t['sum'] / t['count'] * 100; t['ic_inf'] = [c[0] * 100 for c in ci]; t['ic_sup'] = [c[1] * 100 for c in ci]
    return t.reindex([o for o in ordem if o in t.index]) if ordem else t

def plot_taxa(ax, t, media, titulo):
    y_ = np.arange(len(t))
    ax.barh(y_, t['%'], xerr=[t['%'] - t.ic_inf, t.ic_sup - t['%']], color=COR['super'], height=.65, error_kw={'lw': .8, 'ecolor': TXT2})
    ax.axvline(media, color=TXT, lw=1, ls='--'); ax.set_yticks(y_, [f'{i} (n = {int(n):,})'.replace(',', '.') for i, n in zip(t.index, t['count'])])
    for i, (v, s) in enumerate(zip(t['%'], t.ic_sup)): ax.text(s, i, f' {v:.1f}%', va='center', fontsize=7.5, color=TXT2)
    ax.set_title(titulo, fontsize=10); ax.grid(axis='y', visible=False); ax.set_xlim(0, max(t.ic_sup.max(), media) * 1.25)

def etapa2(y, pasta):
    idx_tr, _ = train_test_split(df.index, test_size=TEST_SIZE, stratify=y, random_state=SEED)
    X = montar_X2(idx_tr)
    X = pd.DataFrame(SimpleImputer(strategy='median').fit(X.loc[idx_tr]).transform(X), index=X.index, columns=X.columns)
    rf, X_tr, X_te, y_tr, y_te, prob, pred, m, rel, cm = treinar(X, y, pasta, '02', 'Etapa 2 (perguntas extras)')
    base = y_te.mean()
    # 01 - metricas
    mm = m[['Acurácia', 'Acurácia balanceada', 'F1-macro', 'AUC-ROC']]
    ref = pd.Series({'Acurácia': max(base, 1 - base), 'Acurácia balanceada': .5, 'F1-macro': np.nan, 'AUC-ROC': .5})
    fig, ax = plt.subplots(figsize=(6.5, 3.8)); x_ = np.arange(len(mm))
    ax.bar(x_, mm.values, color=COR['comum'], width=.55)
    for i, (v, r) in enumerate(zip(mm.values, ref.values)):
        ax.text(i, v + .02, f'{v:.3f}', ha='center', fontsize=8.5, color=TXT)
        if not np.isnan(r): ax.plot([i - .3, i + .3], [r, r], color=TXT, lw=1.2, ls='--')
    ax.set_xticks(x_, mm.index); ax.set_ylim(0, 1); ax.grid(axis='x', visible=False)
    ax.set_title('Desempenho do modelo (tracejado = acerto ao acaso)'); salvar(fig, pasta, '01_metricas.png')
    # 03 / 04 - curvas ROC e precisao-revocacao
    fig, ax = plt.subplots(figsize=(4.8, 4.5))
    RocCurveDisplay.from_predictions(y_te, prob, ax=ax, name='Random Forest', color=COR['super'], lw=2)
    ax.plot([0, 1], [0, 1], ls='--', color=TXT2, lw=1, label='Acaso (AUC = 0,5)'); ax.legend(loc='lower right')
    ax.set(title='Curva ROC', xlabel='Taxa de falsos positivos', ylabel='Taxa de verdadeiros positivos'); salvar(fig, pasta, '03_curva_roc.png')
    fig, ax = plt.subplots(figsize=(4.8, 4.5))
    PrecisionRecallDisplay.from_predictions(y_te, prob, ax=ax, name='Random Forest', color=COR['super'], lw=2)
    ax.axhline(base, ls='--', color=TXT2, lw=1, label=f'Acaso ({base:.1%} super-usuários)'); ax.legend(loc='upper right')
    ax.set(title='Curva precisão-revocação', xlabel='Revocação', ylabel='Precisão'); salvar(fig, pasta, '04_curva_precisao_revocacao.png')
    # 05 - importancia por pergunta (embaralha todas as colunas da pergunta juntas)
    rng = np.random.RandomState(SEED); ref_bac = balanced_accuracy_score(y_te, pred); grupos = {}
    for c in X.columns: grupos.setdefault(grupo(c), []).append(c)
    linhas = []
    for gq, cols in grupos.items():
        qd = []
        for _ in range(10):
            Xp = X_te.copy(); Xp[cols] = X_te[cols].values[rng.permutation(len(X_te))]
            qd.append(ref_bac - balanced_accuracy_score(y_te, (rf.predict_proba(Xp)[:, 1] >= .5).astype(int)))
        linhas.append({'Pergunta': PERGUNTA[gq], 'Queda': np.mean(qd), 'dp': np.std(qd)})
    imp_q = pd.DataFrame(linhas).sort_values('Queda').round(5)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    barras_h(ax, imp_q.Pergunta, imp_q.Queda * 100, COR['super'], erro=imp_q.dp * 100, fmt='{:.2f}')
    ax.set(xlabel='Queda na acurácia balanceada ao embaralhar a pergunta (p.p.)', title='Importância de cada pergunta extra'); salvar(fig, pasta, '05_importancia_por_pergunta.png')
    # 06 / 07 - importancia por variavel individual
    perm = permutation_importance(rf, X_te, y_te, scoring='balanced_accuracy', n_repeats=10, random_state=SEED, n_jobs=-1)
    imp_v = pd.DataFrame({'Variável': X.columns, 'Pergunta': [PERGUNTA[grupo(c)] for c in X.columns], 'Permutação': perm.importances_mean,
                          'Permutação dp': perm.importances_std, 'Gini': rf.feature_importances_}).sort_values('Permutação', ascending=False).round(5)
    nome_v = lambda c: c.replace('Q1_', 'País: ').replace('Q2_', 'Gênero: ').replace('Q36_', 'Moradia: ').replace('Q38_', 'Trabalho: ') \
        .replace('Q13_qtd_outras_IAs', 'Qtd. de outras IAs').replace('Q13_', 'Usa ').replace('Q6_privada', 'Instituição privada') \
        .replace('Q37_recebe_auxilio', 'Recebe auxílio').replace('Q39', 'Status econômico').replace('Q3', 'Idade')
    for col, arq, tit, xl, esc in [('Permutação', '06_importancia_variaveis_permutacao.png', '20 variáveis mais importantes (permutação)', 'Queda na acurácia balanceada (p.p.)', 100),
                                   ('Gini', '07_importancia_variaveis_gini.png', '20 variáveis mais importantes (Gini)', 'Importância Gini', 1)]:
        t = imp_v.nlargest(20, col).iloc[::-1]
        fig, ax = plt.subplots(figsize=(7.5, 6))
        barras_h(ax, [nome_v(c) for c in t['Variável']], t[col] * esc, COR['super'], erro=t['Permutação dp'] * 100 if esc == 100 else None,
                 fmt='{:.2f}' if esc == 100 else '{:.3f}')
        ax.set(xlabel=xl, title=tit); salvar(fig, pasta, arq)
    # 08 - associacao estatistica direta (sem modelo)
    a = assoc(y); t = a.iloc[::-1]
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    barras_h(ax, [f'{p} [ρ]' if 'ρ' in m_ else p for p, m_ in zip(t.Pergunta, t.Medida)], t.Efeito, COR['comum'])
    for x_, lb in [(.1, 'fraca'), (.3, 'moderada')]: ax.axvline(x_, color=TXT2, lw=.8, ls=':'); ax.text(x_, len(t) - .4, f' {lb}', fontsize=7.5, color=TXT2)
    ax.set(xlabel='Tamanho do efeito (V de Cramér ou |ρ| de Spearman)', title='Associação direta com ser super-usuário'); salvar(fig, pasta, '08_associacao_estatistica.png')
    # 09 - % de super-usuarios por categoria (paineis)
    media = y.mean() * 100
    faixa = pd.cut(df['Q3'], [17, 20, 23, 26, 30, 40, 100], labels=['18-20', '21-23', '24-26', '27-30', '31-40', '41 ou mais'])
    paineis = [(df['Q2'].map(CAT['Q2']), list(CAT['Q2'].values()), 'Gênero'), (faixa.astype(object), list(faixa.cat.categories), 'Idade'),
               (df['Q6'].map(CAT['Q6']), list(CAT['Q6'].values()), 'Instituição'), (df['Q36'].map(CAT['Q36']), list(CAT['Q36'].values()), 'Área de moradia'),
               (df['Q37'].map(CAT['Q37']), list(CAT['Q37'].values()), 'Auxílio financeiro'), (df['Q38'].map(CAT['Q38']), list(CAT['Q38'].values()), 'Situação de trabalho'),
               (df['Q39'].map(CAT['Q39']), list(CAT['Q39'].values()), 'Status econômico'), (df['nIA'], [0, 1, 2, 3, 4, 5], 'Qtd. de outras IAs usadas')]
    fig, axs = plt.subplots(4, 2, figsize=(11, 11)); tabelas_taxa = {}
    for ax, (s, ordem, tit) in zip(axs.flat, paineis):
        t = taxa(s, y, ordem); tabelas_taxa[tit] = t; plot_taxa(ax, t, media, tit)
    fig.suptitle(f'% de super-usuários por categoria (tracejado = média geral, {media:.1f}%; barras = IC 95%)', fontsize=11, fontweight='bold', color=TXT)
    salvar(fig, pasta, '09_percentual_super_por_categoria.png')
    # 10 - por IA usada
    t = pd.concat({n: taxa(df[c].map({1: 'Usa', 0: 'Não usa'}), y, ['Usa', 'Não usa']) for c, n in IAS.items()})
    fig, ax = plt.subplots(figsize=(7.5, 4.5)); x_ = np.arange(len(IAS)); w = .38
    for i, (k, cor) in enumerate([('Não usa', COR['comum']), ('Usa', COR['super'])]):
        v = t.xs(k, level=1)['%'].reindex(IAS.values()); ax.bar(x_ + (i - .5) * (w + .02), v, width=w, color=cor, label=k)
        for xi, vi in zip(x_ + (i - .5) * (w + .02), v): ax.text(xi, vi + .5, f'{vi:.1f}%', ha='center', fontsize=7.5, color=TXT2)
    ax.axhline(media, color=TXT, lw=1, ls='--'); ax.set_xticks(x_, IAS.values()); ax.grid(axis='x', visible=False)
    ax.set(ylabel='% de super-usuários', title='% de super-usuários entre quem usa e quem não usa cada IA'); ax.legend()
    salvar(fig, pasta, '10_percentual_super_por_ia.png'); tabelas_taxa['Outras IAs'] = t
    # 11 - paises (15 maiores e 15 menores taxas, minimo de 100 respondentes)
    tp = taxa(df['Q1'], y, min_n=100).sort_values('%'); tabelas_taxa['País'] = tp
    sel = pd.concat([tp.head(15), tp.tail(15)])
    fig, ax = plt.subplots(figsize=(8, 9)); plot_taxa(ax, sel, media, '')
    ax.axhline(14.5, color=GRADE, lw=1); ax.set_title('% de super-usuários por país\n(15 maiores e 15 menores taxas; mínimo de 100 respondentes)')
    salvar(fig, pasta, '11_percentual_super_por_pais.png')
    # 12 - dependencia parcial (efeito isolado de idade, status economico e qtd. de IAs no modelo)
    fig, axs = plt.subplots(1, 3, figsize=(11, 4))
    PartialDependenceDisplay.from_estimator(rf, X_te, ['Q3', 'Q39', 'Q13_qtd_outras_IAs'], ax=axs, line_kw={'color': COR['super'], 'lw': 2})
    lim = (min(a.get_ylim()[0] for a in axs), max(a.get_ylim()[1] for a in axs))
    for ax, t in zip(axs, ['Idade', 'Status econômico (1 a 5)', 'Qtd. de outras IAs']): ax.set_xlabel(t); ax.set_ylabel('Prob. prevista de super-usuário'); ax.set_ylim(lim)
    fig.suptitle('Dependência parcial: efeito isolado de cada variável no modelo', fontsize=11, fontweight='bold', color=TXT)
    salvar(fig, pasta, '12_dependencia_parcial.png')
    out = {'Métricas': m.to_frame('Random Forest'), 'Relatório por classe': rel, 'Matriz de confusão': cm,
           'Importância por pergunta': imp_q.sort_values('Queda', ascending=False), 'Importância por variável': imp_v,
           'Associação estatística': a}
    out.update({f'% super - {k}'[:31]: v.round(2) for k, v in tabelas_taxa.items()})
    return out

# ============================ EXECUCAO ========================================
p1, p2 = os.path.join(SAIDA, 'etapa1_Q18'), os.path.join(SAIDA, 'etapa2_perguntas_extras')
for p in (p1, p2): os.makedirs(p, exist_ok=True)
y = rotular()
print(f'Super-usuarios (media Q18 >= {LIMIAR}): {y.sum()} ({y.mean():.1%}) | usuarios comuns: {(1 - y).sum()}')
r1 = etapa1(y, p1); r2 = etapa2(y, p2)
for nome, r, pasta in [('etapa1', r1, p1), ('etapa2', r2, p2)]:
    with pd.ExcelWriter(os.path.join(pasta, f'{nome}_resultados.xlsx')) as w:
        for aba, t in r.items(): t.to_excel(w, sheet_name=aba[:31])
print('\nEtapa 1:\n', r1['Métricas'].T.to_string(), '\n', r1['Importância das tarefas'].to_string(index=False))
print('\nEtapa 2:\n', r2['Métricas'].T.to_string(), '\n', r2['Importância por pergunta'].to_string(index=False))
print(r2['Associação estatística'][['Pergunta', 'Efeito', 'Força']].to_string(index=False))
print('\nResultados salvos em', SAIDA)
