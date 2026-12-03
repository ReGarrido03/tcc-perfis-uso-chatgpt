"""05 - Repete a análise socioeconômica do grupo (socioeconomico.py) na base sem a Colômbia, para conferir que as conclusões
se mantêm (seção 4.5.3 do artigo). As saídas têm a mesma organização das originais: A_descritivo e B_regressao.
Uso: python 05_socioeconomico_sem_colombia.py [--script caminho/socioeconomico.py]   (alguns segundos)"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import argparse, runpy
from config import RESULTADOS, BASE_SEM_COLOMBIA, achar

ap = argparse.ArgumentParser(); ap.add_argument('--script'); ap.add_argument('--base', default=BASE_SEM_COLOMBIA)
ap.add_argument('--saida', default=RESULTADOS / 'socioeconomico_sem_colombia'); a = ap.parse_args()
if not os.path.exists(a.base): sys.exit('Base sem a Colômbia não encontrada: rode antes os scripts 03 e 04.')
script = a.script or achar('socioeconomico.py')
sys.argv = [str(script), str(a.base), str(a.saida)]                       # o script do grupo lê a base e a pasta de saída da linha de comando
runpy.run_path(str(script), run_name='__main__'); print('saídas em', a.saida)
