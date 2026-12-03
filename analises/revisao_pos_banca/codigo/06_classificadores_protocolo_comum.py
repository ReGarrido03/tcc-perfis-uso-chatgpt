"""06 - Classificadores com protocolo comum (seções 3.7.2 e 4.6.6 do artigo; Figura 10).
Gradient Boosting e Random Forest preveem os perfis dos três algoritmos a partir das questões selecionadas (Q1, Q2, Q3, Q6, Q13,
Q36 a Q39) com o mesmo protocolo: mesmas variáveis, ausentes como a categoria "Sem resposta" (sem imputação), mesma partição
treino/teste (75/25), as mesmas 5 dobras de validação cruzada, pesos balanceados, as mesmas métricas e a mesma importância por
permutação (queda da acurácia balanceada no teste ao embaralhar todas as colunas de cada questão, 10 repetições).
Uso: python 06_classificadores_protocolo_comum.py [--base caminho/dataset_com_perfis_KM_GB_RF.csv]   (cerca de 3 minutos)"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import argparse, json, time, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split, KFold
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score, cohen_kappa_score
from config import RESULTADOS, BASE_PERFIS_NOME, achar

ap = argparse.ArgumentParser(); ap.add_argument('--base'); ap.add_argument('--saida', default=RESULTADOS / 'classificadores_protocolo_comum.json')
a = ap.parse_args(); b = pd.read_csv(a.base or achar(BASE_PERFIS_NOME), low_memory=False); SEED = 42
PAPEIS = {'Perfil_KMeans': ['Uso esporádico', 'Textual, sem uso técnico', 'Estudo e uso técnico', 'Super-usuários'],
          'Perfil_GB': ['Usuário Básico / Esporádico', 'Usuário Moderado - foco em resumos de textos e brainstorming / ideias',
                        'Usuário Moderado - uso diversificado', 'Super Usuário Intensivo'],
          'Perfil_RF': ['Uso baixo e uniforme', 'Foco em resumos e geração de ideias', 'Uso moderado diversificado', 'Super-usuário']}
idx_tr, idx_te = train_test_split(np.arange(len(b)), test_size=0.25, random_state=SEED)      # mesma partição para tudo
cv = list(KFold(5, shuffle=True, random_state=SEED).split(idx_tr))                            # mesmas 5 dobras
cont = b['Q1'].iloc[idx_tr].value_counts(); manter = set(cont[cont >= 100].index)            # países com 100+ estudantes no treino
cat = pd.DataFrame({
    'Q1': b['Q1'].where(b['Q1'].isin(manter), 'Outro').where(b['Q1'].notna(), 'Sem resposta'),
    'Q2': b['Q2'].map({1: 'Masculino', 2: 'Feminino', 3: 'Outro', 4: 'Prefere não dizer'}),
    'Q3': pd.cut(b['Q3_limpa'], [0, 20, 23, 26, 30, 40, 200], labels=['ate20', '21-23', '24-26', '27-30', '31-40', '41+']).astype(object),
    'Q6': b['Q6'].map({1: 'Pública', 2: 'Privada'}),
    'Q36': b['Q36'].map({1: 'Urbana', 2: 'Suburbana', 3: 'Rural'}), 'Q37': b['Q37'].map({1: 'Recebe', 2: 'Não recebe'}),
    'Q38': b['Q38'].map({1: 'Integral', 2: 'Meio período', 3: 'Não trabalha'}),
    'Q39': b['Q39'].map(lambda v: f'n{int(v)}' if v == v else np.nan)}).fillna('Sem resposta')
ias = b[['Q13b', 'Q13c', 'Q13d', 'Q13e', 'Q13f']].astype(float).add_prefix('Q13_')            # uso de outras IAs (0/1)
X = pd.concat([pd.get_dummies(cat[c], prefix=c, dtype=float) for c in cat] + [ias], axis=1); grupo = [c.split('_')[0] for c in X.columns]
print('variáveis:', X.shape[1], '| treino', len(idx_tr), 'teste', len(idx_te), '| países mantidos', len(manter), flush=True)

def ajustar(nome, Xa, ya):
    if nome == 'GB':
        m = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=SEED)
        return m.fit(Xa, ya, sample_weight=compute_sample_weight('balanced', ya))
    m = RandomForestClassifier(n_estimators=300, min_samples_leaf=5, max_features='sqrt', class_weight='balanced', n_jobs=-1, random_state=SEED)
    return m.fit(Xa, ya)

res, imp, Xv = [], [], X.values
for alvo, nomes in PAPEIS.items():
    y = b[alvo].map({n: i for i, n in enumerate(nomes)}).values; assert not np.isnan(y.astype(float)).any()
    for nome in ('GB', 'RF'):
        t = time.time(); bac_cv = []
        for tr, va in cv:
            m = ajustar(nome, Xv[idx_tr][tr], y[idx_tr][tr]); bac_cv.append(balanced_accuracy_score(y[idx_tr][va], m.predict(Xv[idx_tr][va])))
        m = ajustar(nome, Xv[idx_tr], y[idx_tr]); prob = m.predict_proba(Xv[idx_te]); pred = prob.argmax(1); yt = y[idx_te]
        r = dict(alvo=alvo, classificador=nome, acuracia=accuracy_score(yt, pred), acuracia_bal=balanced_accuracy_score(yt, pred),
                 f1_macro=f1_score(yt, pred, average='macro'), auc=roc_auc_score(yt, prob, multi_class='ovr'), kappa=cohen_kappa_score(yt, pred),
                 bac_cv=float(np.mean(bac_cv)), bac_cv_dp=float(np.std(bac_cv)), majoritaria=float(pd.Series(yt).value_counts(normalize=True).max()))
        res.append(r); rng = np.random.RandomState(SEED); ref = r['acuracia_bal']
        for g in dict.fromkeys(grupo):                                                         # importância por permutação, por questão
            cols = [i for i, gg in enumerate(grupo) if gg == g]; qd = []
            for _ in range(10):
                Xp = Xv[idx_te].copy(); Xp[:, cols] = Xp[rng.permutation(len(Xp))][:, cols]; qd.append(ref - balanced_accuracy_score(yt, m.predict(Xp)))
            imp.append(dict(alvo=alvo, classificador=nome, questao=g, queda=float(np.mean(qd)), dp=float(np.std(qd))))
        print(alvo, nome, {k: round(v, 3) for k, v in r.items() if isinstance(v, float)}, f'{time.time() - t:.0f}s', flush=True)
        json.dump({'metricas': res, 'importancia': imp}, open(a.saida, 'w'), indent=1)
print('Importância (queda da acurácia balanceada, em p.p.):')
print(pd.DataFrame(imp).pivot_table(index='questao', columns=['alvo', 'classificador'], values='queda').mul(100).round(2).to_string())
print('salvo em', a.saida)
