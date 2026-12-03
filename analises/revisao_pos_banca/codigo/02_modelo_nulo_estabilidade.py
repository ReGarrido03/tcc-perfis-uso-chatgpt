"""02 - Grupos naturais ou recortes de um contínuo? (seções 3.6 e 4.5.2 do artigo; Figura 6)
Compara a silhueta dos perfis na base real com a de uma base de referência sem grupos: estudantes simulados com as mesmas
distribuições de resposta e as mesmas correlações entre as tarefas da Q18 (cópula gaussiana, função copula_nula). Mede também a
estabilidade do Gradient Boosting em cinco execuções (ARI médio entre os pares de sementes), com e sem a amostra colombiana.
Uso: python 02_modelo_nulo_estabilidade.py [--base caminho/dataset_com_perfis_KM_GB_RF.csv]   (cerca de 2 minutos)"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import argparse, json, time, itertools, numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score as ari
from config import RESULTADOS, BASE_PERFIS_NOME, Q18, achar
from pipelines import gb_embedding, copula_nula

ap = argparse.ArgumentParser(); ap.add_argument('--base'); ap.add_argument('--saida', default=RESULTADOS / 'modelo_nulo_estabilidade.json')
a = ap.parse_args(); base = pd.read_csv(a.base or achar(BASE_PERFIS_NOME), low_memory=False)
X = base[Q18].values.astype(float); col = (base.Q1 == 'Colombia').values

def km_sil(Xd, ks=(2, 3, 4, 5, 6)):
    Xs = StandardScaler().fit_transform(Xd)
    return {k: float(silhouette_score(Xs, KMeans(k, n_init=10, random_state=42).fit_predict(Xs), sample_size=5000, random_state=42)) for k in ks}

def gb_multi(Xd, sementes=(42, 43, 44, 45, 46), ks=(3, 4, 5)):
    embs = {s: gb_embedding(Xd, s) for s in sementes}; r = {}
    for k in ks:
        labs = {s: KMeans(k, n_init=10, random_state=42).fit_predict(embs[s]) for s in sementes}
        sils = [float(silhouette_score(embs[s], labs[s], sample_size=5000, random_state=42)) for s in sementes]
        aris = [float(ari(labs[x], labs[y])) for x, y in itertools.combinations(sementes, 2)]
        r[k] = dict(sil_mean=np.mean(sils), sil_sd=np.std(sils), ari_mean=np.mean(aris), ari_sd=np.std(aris), ari_min=min(aris), ari_max=max(aris))
    return r

res, t = {}, time.time(); salvar = lambda: json.dump(res, open(a.saida, 'w'), indent=1, default=float)
res['km_real'] = km_sil(X); res['km_real_semcol'] = km_sil(X[~col])
for r in range(3): res[f'km_nulo{r}'] = km_sil(copula_nula(X, seed=r))      # três bases simuladas
print(f'K-means: {time.time() - t:.0f}s', flush=True); salvar()
res['gb_real'] = gb_multi(X); print(f'GB, base real: {time.time() - t:.0f}s', flush=True); salvar()
res['gb_real_semcol'] = gb_multi(X[~col]); print(f'GB, sem a Colômbia: {time.time() - t:.0f}s', flush=True); salvar()
res['gb_nulo0'] = gb_multi(copula_nula(X, seed=0)); print(f'GB, base simulada: {time.time() - t:.0f}s', flush=True); salvar()

nulo = {k: np.mean([res[f'km_nulo{r}'][k] for r in range(3)]) for k in (2, 3, 4, 5, 6)}
print('K-means, silhueta real x simulada:', {k: f"{res['km_real'][k]:.3f} x {nulo[k]:.3f}" for k in nulo})
for k in (3, 4, 5):
    g, n, sc = res['gb_real'][k], res['gb_nulo0'][k], res['gb_real_semcol'][k]
    print(f"GB k={k}: silhueta {g['sil_mean']:.3f} x {n['sil_mean']:.3f} (simulada) | ARI {g['ari_mean']:.2f} x {n['ari_mean']:.2f} | sem Colômbia ARI {sc['ari_mean']:.2f}")
print('salvo em', a.saida)
