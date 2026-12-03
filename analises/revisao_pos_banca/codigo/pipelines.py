"""Reproduz os tres algoritmos de perfis do TCC (mesmos parametros dos scripts do grupo) como funcoes reutilizaveis.
K-means: tarefas padronizadas, k fixo, 10 inicializacoes (gerar_pca_com_exportacao.py).
Gradient Boosting: real x sintetico (Shi e Horvath), 200 arvores prof. 3, subamostra 0,8, folhas -> indicadoras -> SVD 10 -> K-means
  (pipeline_gradient_boosting.py). Random Forest: real x sintetico, 500 arvores, folha min. 5, proximidade numa amostra,
  agrupamento espectral e um 2o RF que estende os perfis (rf_perfis.py)."""
import numpy as np, pandas as pd
from scipy import sparse
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.cluster import KMeans, SpectralClustering
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import silhouette_score, adjusted_rand_score


def ordenar_por_media(X, lab):
    """Renumera os grupos do menor (0) para o maior uso medio."""
    medias = pd.Series(np.asarray(X).mean(axis=1)).groupby(np.asarray(lab)).mean().sort_values()
    mapa = {g: i for i, g in enumerate(medias.index)}
    return np.array([mapa[g] for g in lab])


def kmeans_perfis(X, k=4, seed=42, padronizar=True):
    Xs = StandardScaler().fit_transform(X) if padronizar else np.asarray(X, float)
    lab = KMeans(n_clusters=k, random_state=seed, n_init=10).fit_predict(Xs)
    return ordenar_por_media(X, lab), Xs


def gb_embedding(X, seed=42, arvores=200, prof=3, sub=0.8, svd=10):
    X = np.asarray(X, float)
    ordem = np.lexsort(X.T[::-1])                      # ordem canonica (como o sort_values do script original)
    Xr = X[ordem]
    rng = np.random.RandomState(seed)
    Xs = np.column_stack([rng.permutation(Xr[:, j]) for j in range(Xr.shape[1])])
    gb = GradientBoostingClassifier(n_estimators=arvores, max_depth=prof, subsample=sub, random_state=seed)
    gb.fit(np.vstack([Xr, Xs]), np.r_[np.zeros(len(Xr)), np.ones(len(Xs))])
    folhas = OneHotEncoder().fit_transform(gb.apply(Xr)[:, :, 0])
    emb = TruncatedSVD(n_components=min(svd, folhas.shape[1] - 1), random_state=seed).fit_transform(folhas)
    out = np.empty_like(emb); out[ordem] = emb                 # volta para a ordem original das linhas
    return out


def gb_perfis(X, ks=(3, 4, 5), seed=42, emb=None, emb2=None, sil_amostra=5000):
    emb = gb_embedding(X, seed) if emb is None else emb
    emb2 = gb_embedding(X, seed + 1) if emb2 is None else emb2
    res = {}
    for k in ks:
        lab = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(emb)
        lab2 = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(emb2)
        n = len(lab)
        sil = silhouette_score(emb, lab, sample_size=min(sil_amostra, n) if n > sil_amostra else None, random_state=seed)
        res[k] = dict(lab=ordenar_por_media(X, lab), sil=sil, ari=adjusted_rand_score(lab, lab2))
    kbest = max(res, key=lambda k: res[k]['sil'])
    return kbest, res, emb


def rf_proximidade(X, seed=42, n_amostra=3000, arvores=500):
    X = np.asarray(X, float); rng = np.random.RandomState(seed)
    sint = np.column_stack([rng.permutation(X[:, j]) for j in range(X.shape[1])])
    rf = RandomForestClassifier(n_estimators=arvores, min_samples_leaf=5, max_features='sqrt', oob_score=True, n_jobs=-1, random_state=seed)
    rf.fit(np.vstack([X, sint]), np.r_[np.ones(len(X)), np.zeros(len(X))])
    amostra = np.sort(rng.choice(len(X), min(n_amostra, len(X)), replace=False))
    folhas = rf.apply(X[amostra])
    M = sparse.hstack([sparse.csr_matrix((np.ones(len(amostra)), (np.arange(len(amostra)), pd.factorize(folhas[:, t])[0])))
                       for t in range(folhas.shape[1])]).tocsr()
    prox = (M @ M.T).toarray() / folhas.shape[1]
    return rf, amostra, prox


def rf_perfis(X, k=4, seed=42, n_amostra=3000, estender=True, prox_pack=None):
    X = np.asarray(X, float)
    rf, amostra, prox = rf_proximidade(X, seed, n_amostra) if prox_pack is None else prox_pack
    lab_am = SpectralClustering(k, affinity='precomputed', random_state=seed).fit_predict(prox)
    lab_am = ordenar_por_media(X[amostra], lab_am)
    if not estender or len(amostra) == len(X):
        full = np.empty(len(X), int); full[amostra] = lab_am
        return full, dict(oob=rf.oob_score_, amostra=amostra, prox=prox, lab_amostra=lab_am)
    rf2 = RandomForestClassifier(n_estimators=300, min_samples_leaf=3, max_features='sqrt', oob_score=True, n_jobs=-1, random_state=seed)
    rf2.fit(X[amostra], lab_am)
    return rf2.predict(X), dict(oob=rf.oob_score_, amostra=amostra, prox=prox, lab_amostra=lab_am, oob_atrib=rf2.oob_score_)


def copula_nula(X, seed=0):
    """Base nula continua: normal multivariada com a correlacao dos escores normais de X, devolvida a escala original
    pelos quantis empiricos de cada item (mesmas distribuicoes marginais e correlacoes, sem grupos)."""
    from scipy.stats import norm, rankdata
    X = np.asarray(X, float); n, p = X.shape
    Z = np.column_stack([norm.ppf((rankdata(X[:, j]) - 0.5) / n) for j in range(p)])
    R = np.corrcoef(Z, rowvar=False)
    rng = np.random.RandomState(seed)
    G = rng.multivariate_normal(np.zeros(p), R, size=n)
    U = norm.cdf(G)
    out = np.column_stack([np.quantile(X[:, j], U[:, j], method='inverted_cdf') for j in range(p)])
    return out
