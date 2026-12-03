"""04 - Monta a base sem a amostra colombiana, com os perfis refeitos pelo script 03 e os mesmos nomes de perfil da base original.
Os perfis do meio são identificados pelo padrão de uso: no K-means, o perfil textual é o que usa menos as tarefas técnicas
(Q18h, Q18l) em relação às de texto (Q18e, Q18g); no Gradient Boosting e no Random Forest, é o de maior contraste entre as tarefas.
Uso: python 04_base_sem_colombia.py [--base caminho/dataset_com_perfis_KM_GB_RF.csv]   (segundos)"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import argparse, numpy as np, pandas as pd
from config import ROTULOS, BASE_PERFIS_NOME, BASE_SEM_COLOMBIA, Q18, achar

ap = argparse.ArgumentParser(); ap.add_argument('--base'); ap.add_argument('--saida', default=BASE_SEM_COLOMBIA); a = ap.parse_args()
b = pd.read_csv(a.base or achar(BASE_PERFIS_NOME), low_memory=False)
s = b[(b.Q1 != 'Colombia').values].copy().reset_index(drop=True); X = s[Q18].values.astype(float)
NOMES = {'Perfil_KMeans': ['Uso esporádico', 'Textual, sem uso técnico', 'Estudo e uso técnico', 'Super-usuários'],
         'Perfil_GB': ['Usuário Básico / Esporádico', 'Usuário Moderado - foco em resumos de textos e brainstorming / ideias',
                       'Usuário Moderado - uso diversificado', 'Super Usuário Intensivo'],
         'Perfil_RF': ['Uso baixo e uniforme', 'Foco em resumos e geração de ideias', 'Uso moderado diversificado', 'Super-usuário']}
for coluna, arq in (('Perfil_KMeans', 'km_sem.npy'), ('Perfil_GB', 'gb_sem.npy'), ('Perfil_RF', 'rf_sem.npy')):
    lab = np.load(ROTULOS / arq); assert len(lab) == len(s), 'rode antes o script 03'
    m = pd.DataFrame(X, columns=Q18).groupby(lab).mean(); meio = [1, 2]       # perfis 0 e 3: menor e maior uso médio
    if coluna == 'Perfil_KMeans': textual = (m.loc[meio, ['Q18h', 'Q18l']].mean(axis=1) - m.loc[meio, ['Q18g', 'Q18e']].mean(axis=1)).idxmin()
    else: textual = (m.loc[meio].max(axis=1) - m.loc[meio].min(axis=1)).idxmax()
    papel = {0: 0, textual: 1, [g for g in meio if g != textual][0]: 2, 3: 3}
    s[coluna] = [NOMES[coluna][papel[g]] for g in lab]
    print(coluna, '| média de uso por perfil:', {NOMES[coluna][papel[g]][:28]: round(float(X[lab == g].mean()), 2) for g in range(4)})
s.to_csv(a.saida, index=False); print(s.shape, 'salvo em', a.saida)
