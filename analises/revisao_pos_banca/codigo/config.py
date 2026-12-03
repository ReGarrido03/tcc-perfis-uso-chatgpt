"""Caminhos usados pelos scripts da revisão pós-banca.
Os arquivos de entrada são procurados dentro do próprio repositório, então os scripts rodam de qualquer pasta.
Para usar outro arquivo, passe o caminho com --base (ou --script, no 05)."""
from pathlib import Path

CODIGO = Path(__file__).resolve().parent            # analises/revisao_pos_banca/codigo
PASTA = CODIGO.parent                               # analises/revisao_pos_banca
RAIZ = next((p for p in PASTA.parents if (p / 'dados').is_dir() and (p / 'analises').is_dir()), PASTA.parent)   # raiz do repositório
RESULTADOS, FIGURAS, ROTULOS = PASTA / 'resultados', PASTA / 'figuras', PASTA / 'resultados' / 'rotulos'
for p in (RESULTADOS, FIGURAS, ROTULOS): p.mkdir(parents=True, exist_ok=True)

BASE_PERFIS_NOME = 'dataset_com_perfis_KM_GB_RF.csv'   # base com os perfis dos três algoritmos (saída do rodar_tudo.py do grupo)
BASE_SEM_COLOMBIA = RESULTADOS / 'base_sem_colombia.csv'
Q18 = [f'Q18{c}' for c in 'abcdefghijkl']               # as doze tarefas de uso do ChatGPT


def achar(nome):
    """Procura um arquivo no repositório, fora desta pasta."""
    for p in sorted(RAIZ.rglob(nome)):
        if PASTA not in p.parents: return p
    raise FileNotFoundError(f'{nome} não foi encontrado em {RAIZ}. Informe o caminho com --base.')
