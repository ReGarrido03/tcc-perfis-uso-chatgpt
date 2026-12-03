# Roda todas as analises de comparacao (K-means, Gradient Boosting v2 e Random Forest) na ordem certa.
# NENHUM algoritmo e re-executado: os perfis vem dos arquivos que cada algoritmo ja gerou.
# Coloque os 4 arquivos de entrada na pasta "entradas" (ao lado deste script) e rode:  python rodar_tudo.py
import os, subprocess, sys
AQUI = os.path.dirname(os.path.abspath(__file__))
ENT, RES = os.path.join(AQUI, 'entradas'), os.path.join(AQUI, 'resultados')
ENTRADAS = {
    'final_dataset': os.path.join(ENT, 'final_dataset.xlsx'),                       # base original do questionario
    'gb':            os.path.join(ENT, 'dataset_com_perfis_gradient_boosting.csv'), # saida do pipeline_gradient_boosting.py (v2)
    'rf':            os.path.join(ENT, 'perfil_de_cada_estudante.xlsx'),            # saida do rf_perfis.py
    'kmeans':        os.path.join(ENT, 'kmeans_perfil_por_aluno.xlsx')}             # perfil K-means oficial de cada aluno
for nome, p in ENTRADAS.items():
    if not os.path.exists(p): sys.exit(f'Arquivo de entrada nao encontrado ({nome}): {p}')
os.makedirs(RES, exist_ok=True)
base_gb_rf = os.path.join(RES, 'dataset_com_perfis_GB_RF.csv')
base = os.path.join(RES, 'dataset_com_perfis_KM_GB_RF.csv')
PASSOS = [
    ('1. Base unica com GB e RF',        ['montar_base_v2.py', ENTRADAS['final_dataset'], ENTRADAS['gb'], ENTRADAS['rf'], base_gb_rf]),
    ('2. Acrescenta o K-means',          ['adicionar_kmeans.py', base_gb_rf, ENTRADAS['kmeans'], base]),
    ('3. Mapas de calor da Q18',         ['heatmaps_tcc.py', base, os.path.join(RES, '1_mapas_de_calor_Q18')]),
    ('4. Perfis x socioeconomico',       ['socioeconomico.py', base, os.path.join(RES, '2_perfis_x_socioeconomico')]),
    ('5. Paineis de classificacao',      ['classificacoes_3_metodos.py', base, os.path.join(RES, '3_paineis_classificacao')])]
for titulo, (script, *args) in PASSOS:
    print(f'\n===== {titulo} =====', flush=True)
    subprocess.run([sys.executable, os.path.join(AQUI, script), *args], check=True)
os.remove(base_gb_rf)
print(f'\nPronto. Resultados em: {RES}')
