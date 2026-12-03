# Junta o perfil K-means de cada aluno (kmeans_perfil_por_aluno.xlsx) na base com GB e RF.
# Aceita o arquivo oficial (coluna Perfil_KMeans com os nomes do TCC) ou a saida direta do gerar_pca
# (coluna Perfil_KMeans_script com os nomes do script, que sao trocados para os nomes do TCC).
# Uso: python adicionar_kmeans.py <dataset_com_perfis_GB_RF.csv> <kmeans_perfil_por_aluno.xlsx> <saida.csv>
import sys, pandas as pd
BASE, KM, SAIDA = sys.argv[1:4]
b = pd.read_csv(BASE, low_memory=False); k = pd.read_excel(KM)
if 'Perfil_KMeans' not in k.columns:
    nomes = {'Usuarios esporadicos': 'Uso esporádico', 'Perfil tecnico/de estudo': 'Textual, sem uso técnico',
             'Perfil de escrita/ideacao': 'Estudo e uso técnico', 'Super-usuarios': 'Super-usuários'}
    k['Perfil_KMeans'] = k['Perfil_KMeans_script'].map(nomes)
b = b.merge(k[['linha_excel', 'Perfil_KMeans']], left_on='linha_final_dataset', right_on='linha_excel', how='left').drop(columns='linha_excel')
assert b['Perfil_KMeans'].notna().all(), 'Algum aluno ficou sem perfil K-means'
b.to_csv(SAIDA, index=False)
print(b['Perfil_KMeans'].value_counts())
