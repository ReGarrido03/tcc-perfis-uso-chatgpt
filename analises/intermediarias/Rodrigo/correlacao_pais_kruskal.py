import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import kruskal
import os

# Caminhos
DATASET = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'final_dataset.xlsx')
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Carrega os dados
df = pd.read_excel(DATASET)

# Filtra países com pelo menos 30 respondentes (evita grupos muito pequenos)
MIN_RESPONDENTES = 30
contagem_paises = df['Q1'].value_counts()
paises_validos = contagem_paises[contagem_paises >= MIN_RESPONDENTES].index
df_filtrado = df[df['Q1'].isin(paises_validos)].copy()

print(f'Total de países no dataset: {df["Q1"].nunique()}')
print(f'Países com >= {MIN_RESPONDENTES} respondentes: {len(paises_validos)}')
print(f'Respondentes incluídos: {len(df_filtrado)} de {len(df)}')

# Variáveis alvo (mesmas do script principal)
exclude = {'Q1','Q2','Q3','Q4','Q5','Q6','Q8','Q9','Q10','Q11','Q13a','Q13b',
           'Q13c','Q13d','Q13e','Q13f','Q13f_text','Q14','Q36','Q37','Q38','Q39','source'}
all_numeric = df.select_dtypes(include='number').columns.tolist()
targets = [c for c in all_numeric if c not in exclude]

print(f'Variáveis alvo: {len(targets)}')
print('\nCalculando Kruskal-Wallis para cada variável...')

# Roda Kruskal-Wallis: Q1 (país) vs cada variável alvo
resultados = []
for t in targets:
    grupos = []
    for pais in paises_validos:
        valores = df_filtrado[df_filtrado['Q1'] == pais][t].dropna()
        if len(valores) >= 5:
            grupos.append(valores)

    if len(grupos) >= 2:
        try:
            stat, pvalue = kruskal(*grupos)
            resultados.append({
                'Variável': t,
                'H-statistic': round(stat, 3),
                'p-value': round(pvalue, 4),
                'Significativo (p<0.05)': 'Sim' if pvalue < 0.05 else 'Não',
                'Significativo (p<0.01)': 'Sim' if pvalue < 0.01 else 'Não',
            })
        except Exception as e:
            resultados.append({'Variável': t, 'H-statistic': np.nan, 'p-value': np.nan,
                                'Significativo (p<0.05)': 'Erro', 'Significativo (p<0.01)': 'Erro'})

df_resultados = pd.DataFrame(resultados).sort_values('H-statistic', ascending=False)

print(f'Concluído. {len(df_resultados)} variáveis testadas.')
print(f'Significativas (p<0.05): {(df_resultados["Significativo (p<0.05)"] == "Sim").sum()}')
print(f'Significativas (p<0.01): {(df_resultados["Significativo (p<0.01)"] == "Sim").sum()}')

# Salva Excel
excel_path = os.path.join(OUTPUT_DIR, 'correlacao_pais_kruskal.xlsx')
df_resultados.to_excel(excel_path, index=False)
print(f'\nExcel salvo: {excel_path}')

# Gráfico: Top 30 variáveis com maior H-statistic
top30 = df_resultados.head(30).sort_values('H-statistic')
cores = ['#d73027' if s == 'Sim' else '#4575b4' for s in top30['Significativo (p<0.05)']]

fig, ax = plt.subplots(figsize=(10, 12))
bars = ax.barh(top30['Variável'], top30['H-statistic'], color=cores)
ax.set_xlabel('H-statistic (Kruskal-Wallis)', fontsize=11)
ax.set_title(f'Top 30 variáveis com maior diferença entre países (Q1)\n'
             f'(vermelho = p<0.05 | azul = não significativo)', fontsize=12, pad=12)
ax.axvline(x=0, color='black', linewidth=0.5)
plt.tight_layout()

png_path = os.path.join(OUTPUT_DIR, 'correlacao_pais_kruskal.png')
plt.savefig(png_path, dpi=150, bbox_inches='tight')
plt.close()
print(f'Gráfico salvo: {png_path}')

print('\nConcluído. Todos os arquivos salvos em:')
print(OUTPUT_DIR)
