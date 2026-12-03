"""03 - Perfis sem a amostra colombiana (seções 3.6 e 4.5.3 do artigo).
Refaz os perfis dos três algoritmos com e sem os 249 estudantes da Colômbia, confere que a versão com todos reproduz os perfis
originais do grupo (ARI de 1,000 no K-means e no Random Forest e de 0,996 no Gradient Boosting) e compara, para os mesmos
estudantes, os perfis obtidos com e sem a Colômbia. O resumo vai para resultados/sensibilidade_colombia.json, e os rótulos, usados
pelo script 04, para resultados/rotulos.
Uso: python 03_sensibilidade_colombia.py [--base caminho/dataset_com_perfis_KM_GB_RF.csv]   (cerca de 1 minuto)"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import argparse, json, time, numpy as np, pandas as pd
from sklearn.metrics import adjusted_rand_score as ari
from config import RESULTADOS, ROTULOS, BASE_PERFIS_NOME, Q18, achar
from pipelines import kmeans_perfis, gb_perfis, rf_perfis

ap = argparse.ArgumentParser(); ap.add_argument('--base'); ap.add_argument('--saida', default=RESULTADOS / 'sensibilidade_colombia.json')
a = ap.parse_args(); base = pd.read_csv(a.base or achar(BASE_PERFIS_NOME), low_memory=False)
X = base[Q18].values.astype(float); col = (base.Q1 == 'Colombia').values; Xs = X[~col]
print(f'{len(X)} estudantes com a Q18 completa, {col.sum()} da Colômbia')
res = {'n': int(len(X)), 'n_colombia': int(col.sum())}

def registrar(alg, original, com, sem, extra=None):
    r = {'ari_com_x_original': ari(pd.factorize(base[original])[0], com), 'ari_sem_x_com': ari(com[~col], sem),
         'pct_com': list(np.bincount(com) / len(com) * 100), 'pct_sem': list(np.bincount(sem) / len(sem) * 100),
         'media_com': [X[com == g].mean() for g in range(4)], 'media_sem': [Xs[sem == g].mean() for g in range(4)], **(extra or {})}
    res[alg] = r
    print(f"{alg}: reproduz o original com ARI = {r['ari_com_x_original']:.3f} | sem x com, mesmos estudantes: ARI = {r['ari_sem_x_com']:.3f}")
    for q in ('com', 'sem'): print(f'  {q} Colômbia: % por perfil', np.round(r[f'pct_{q}'], 1), '| média de uso', np.round(r[f'media_{q}'], 2))

t = time.time(); km_com, _ = kmeans_perfis(X); km_sem, _ = kmeans_perfis(Xs)
registrar('K-means', 'Perfil_KMeans', km_com, km_sem); print(f'  ({time.time() - t:.0f}s)')

t = time.time(); k1, r1, _ = gb_perfis(X); k2, r2, _ = gb_perfis(Xs); gb_com, gb_sem = r1[4]['lab'], r2[4]['lab']
por_k = {k: {'silhueta_com': r1[k]['sil'], 'silhueta_sem': r2[k]['sil'], 'estabilidade_com': r1[k]['ari'], 'estabilidade_sem': r2[k]['ari']} for k in (3, 4, 5)}
registrar('Gradient Boosting', 'Perfil_GB', gb_com, gb_sem, {'k_silhueta_com': k1, 'k_silhueta_sem': k2, 'por_k': por_k})
for k, v in por_k.items(): print(f"  k={k}: silhueta com {v['silhueta_com']:.3f} / sem {v['silhueta_sem']:.3f} | estabilidade com {v['estabilidade_com']:.3f} / sem {v['estabilidade_sem']:.3f}")
print(f'  ({time.time() - t:.0f}s)')

t = time.time(); rf_com, i1 = rf_perfis(X); rf_sem, i2 = rf_perfis(Xs)
registrar('Random Forest', 'Perfil_RF', rf_com, rf_sem, {'oob_com': i1['oob'], 'oob_sem': i2['oob'], 'colombianos_por_perfil': list(np.bincount(rf_com[col], minlength=4))})
print(f"  OOB real x sintético: com {i1['oob']:.3f}, sem {i2['oob']:.3f} | colombianos por perfil: {res['Random Forest']['colombianos_por_perfil']} ({time.time() - t:.0f}s)")

for nome, lab in (('km_com', km_com), ('km_sem', km_sem), ('gb_com', gb_com), ('gb_sem', gb_sem), ('rf_com', rf_com), ('rf_sem', rf_sem)):
    np.save(ROTULOS / f'{nome}.npy', lab)
json.dump(res, open(a.saida, 'w'), indent=1, default=lambda v: v.item() if hasattr(v, 'item') else float(v))
print('resumo salvo em', a.saida, '| rótulos em', ROTULOS)
