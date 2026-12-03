# Monta a base unica com os perfis JA GERADOS pelos scripts do autor (nada e re-executado):
#  - Gradient Boosting v2: dataset_com_perfis_gradient_boosting.csv (mesma ordem das linhas do final_dataset com Q18 completa)
#  - Random Forest: perfil_de_cada_estudante.xlsx (1a coluna = indice da linha no final_dataset)
#  - K-means (opcional): arquivo com o perfil de cada aluno, se fornecido
# Uso: python montar_base_v2.py <final_dataset.xlsx> <csv_gb_v2> <perfil_de_cada_estudante.xlsx> <saida.csv>
import sys, pandas as pd, numpy as np
FINAL, GB, RF, SAIDA = sys.argv[1:5]
Q = [f'Q18{c}' for c in 'abcdefghijkl']
f = pd.read_excel(FINAL)
fc = f[f[Q].notna().all(axis=1)]
g = pd.read_csv(GB, low_memory=False)
assert len(fc) == len(g) and (fc[Q].values == g[Q].values).all(), 'GB v2 nao esta na mesma ordem do final_dataset'
rf = pd.read_excel(RF, index_col=0)
assert set(rf.index) == set(fc.index), 'RF nao corresponde as linhas do final_dataset'
g.insert(0, 'linha_final_dataset', fc.index.values + 2)          # numero da linha no Excel (com cabecalho)
g['Perfil_RF'] = rf['Perfil'].reindex(fc.index).values
g['Q18_media'] = g[Q].mean(axis=1)
assert g['Perfil_RF'].notna().all() and g['Perfil_GB'].notna().all()
g.to_csv(SAIDA, index=False)
print(g.shape); print(g['Perfil_GB'].value_counts()); print(g['Perfil_RF'].value_counts())
