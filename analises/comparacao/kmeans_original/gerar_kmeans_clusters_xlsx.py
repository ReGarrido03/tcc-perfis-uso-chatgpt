# Recria o kmeans_clusters.xlsx (aba 'Medias por Cluster') que o gerar_classificacoes.py original le,
# a partir do perfil de cada aluno. So e necessario para rodar o painel ORIGINAL do K-means.
# Uso: python gerar_kmeans_clusters_xlsx.py <final_dataset.xlsx> <kmeans_perfil_por_aluno.xlsx> <saida kmeans_clusters.xlsx>
import sys, pandas as pd
FINAL, KM, SAIDA = sys.argv[1:4]
Q = [f'Q18{c}' for c in 'abcdefghijkl']
f = pd.read_excel(FINAL); k = pd.read_excel(KM)
col = 'Nome_no_script_original' if 'Nome_no_script_original' in k.columns else 'Perfil_KMeans_script'
m = f.loc[k['linha_excel'] - 2, Q].groupby(k[col].values).mean()
m = m.rename(index={'Super-usuarios': 'Super-usuarios', 'Perfil de escrita/ideacao': 'Perfil-escrita-ideacao',
                    'Perfil tecnico/de estudo': 'Perfil-tecnico-estudo', 'Usuarios esporadicos': 'Usuarios-esporadicos'})
with pd.ExcelWriter(SAIDA) as w: m.to_excel(w, sheet_name='Medias por Cluster')
print(m.round(2))
