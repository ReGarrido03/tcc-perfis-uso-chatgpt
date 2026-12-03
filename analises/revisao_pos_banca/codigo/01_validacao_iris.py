"""01 - Validação na base Iris (seção 3.6 e 4.5.1 do artigo).
Aplica os três algoritmos, com a mesma configuração usada nos perfis, às 150 flores da base Iris (FISHER, 1936), que têm três
espécies conhecidas, e mede em 20 sementes o ARI entre os grupos formados e as espécies. Também registra a escolha do número de
grupos pela silhueta e a estabilidade do Gradient Boosting com três e quatro grupos.
Uso: python 01_validacao_iris.py   (cerca de 30 segundos)"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import argparse, json, numpy as np
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score as ari, silhouette_score
from config import RESULTADOS
from pipelines import kmeans_perfis, gb_perfis, rf_perfis

ap = argparse.ArgumentParser(); ap.add_argument('--saida', default=RESULTADOS / 'validacao_iris.json'); a = ap.parse_args()
X, y = load_iris(return_X_y=True); SEMENTES = range(42, 62)
out = {k: [] for k in ('km', 'gb', 'gb_k', 'gb_sil3', 'rf', 'rf_oob', 'gb_stab3', 'gb_stab4')}
for s in SEMENTES:
    lab, _ = kmeans_perfis(X, k=3, seed=s); out['km'].append(ari(y, lab))
    kbest, res, _ = gb_perfis(X, ks=(2, 3, 4, 5), seed=s)                 # GB: k escolhido pela silhueta entre 2 e 5
    out['gb'].append(ari(y, res[3]['lab'])); out['gb_k'].append(kbest); out['gb_sil3'].append(res[3]['sil'])
    out['gb_stab3'].append(res[3]['ari']); out['gb_stab4'].append(res[4]['ari'])   # ARI entre as sementes s e s+1
    labr, info = rf_perfis(X, k=3, seed=s, n_amostra=len(X), estender=False)      # RF: proximidade com as 150 flores
    out['rf'].append(ari(y, labr)); out['rf_oob'].append(info['oob'])
Xs = StandardScaler().fit_transform(X)                                       # silhueta do K-means para k de 2 a 5
out['km_sil'] = {k: float(silhouette_score(Xs, KMeans(k, n_init=10, random_state=42).fit_predict(Xs))) for k in (2, 3, 4, 5)}

for m, nome in (('km', 'K-means'), ('gb', 'Gradient Boosting'), ('rf', 'Random Forest')):
    print(f'{nome}: ARI médio {np.mean(out[m]):.2f} (de {min(out[m]):.2f} a {max(out[m]):.2f})')
print('Silhueta do K-means por k:', {k: round(v, 2) for k, v in out['km_sil'].items()})
print('Sementes em que a silhueta do GB escolheu 3 grupos:', sum(int(k) == 3 for k in out['gb_k']), 'de', len(SEMENTES))
print(f"Estabilidade do GB (ARI médio): 3 grupos {np.mean(out['gb_stab3']):.2f} | 4 grupos {np.mean(out['gb_stab4']):.2f}")
json.dump(out, open(a.saida, 'w'), default=float, indent=1); print('salvo em', a.saida)
