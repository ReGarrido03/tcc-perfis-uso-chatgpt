"""Teste dos tres metodos do artigo na base Iris (rotulos conhecidos), com a mesma configuracao do Quadro 2.
uso: python3 -I iris_test.py"""
import numpy as np
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.cluster import KMeans, SpectralClustering
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import adjusted_rand_score as ARI, silhouette_score
import sys
X, y = load_iris(return_X_y=True); Xs = StandardScaler().fit_transform(X); SEED = int(sys.argv[1])
def synth(X, rs):
    return np.column_stack([rs.permutation(X[:, j]) for j in range(X.shape[1])])
def real_vs_synth(X, seed):
    rs = np.random.RandomState(seed); Z = np.vstack([X, synth(X, rs)]); t = np.r_[np.ones(len(X)), np.zeros(len(X))]
    return Z, t
res = {}
# K-means: atributos padronizados, 10 inicializacoes
km = KMeans(3, n_init=10, random_state=SEED).fit(Xs); res['K-means'] = km.labels_
# Gradient Boosting: real x sintetico, 200 arvores prof. 3, 80% por arvore; folhas -> indicadoras -> SVD(10) -> K-means
Z, t = real_vs_synth(Xs, SEED)
gb = GradientBoostingClassifier(n_estimators=200, max_depth=3, subsample=0.8, random_state=SEED).fit(Z, t)
leaves = gb.apply(Xs).reshape(len(Xs), -1)
emb = TruncatedSVD(10, random_state=SEED).fit_transform(OneHotEncoder(handle_unknown='ignore').fit_transform(leaves))
gbk = {k: KMeans(k, n_init=10, random_state=SEED).fit(emb) for k in (2, 3, 4, 5)}
res['Gradient Boosting'] = gbk[3].labels_
# Random Forest: real x sintetico, 500 arvores; proximidade = fracao de arvores em que dois casos caem na mesma folha -> espectral
rf = RandomForestClassifier(n_estimators=500, oob_score=True, random_state=SEED, n_jobs=-1).fit(Z, t)
L = rf.apply(Xs); P = (L[:, None, :] == L[None, :, :]).mean(axis=2)
res['Random Forest'] = SpectralClustering(3, affinity='precomputed', random_state=SEED).fit_predict(P)
print('RF real x sintetico, acerto OOB: %.3f' % rf.oob_score_)
for k, lab in res.items():
    tab = np.array([[np.sum((lab == c) & (y == s)) for s in range(3)] for c in range(3)])
    print('%-18s ARI = %.3f | acerto (melhor correspondencia) = %.1f%% | setosa isolada: %s' % (
        k, ARI(y, lab), 100 * max(sum(tab[p[i], i] for i in range(3)) for p in __import__('itertools').permutations(range(3))) / 150,
        any(tab[c, 0] == 50 and tab[c].sum() == 50 for c in range(3))))
print('GB silhueta por k:', {k: round(silhouette_score(emb, m.labels_), 3) for k, m in gbk.items()})
print('K-means silhueta por k:', {k: round(silhouette_score(Xs, KMeans(k, n_init=10, random_state=SEED).fit(Xs).labels_), 3) for k in (2, 3, 4, 5)})
rng = np.random.RandomState(0); print('ARI de rotulos sorteados (media de 200): %.3f' % np.mean([ARI(y, rng.randint(0, 3, 150)) for _ in range(200)]))
