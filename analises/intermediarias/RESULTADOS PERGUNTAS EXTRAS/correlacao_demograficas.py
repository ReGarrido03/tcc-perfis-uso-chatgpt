import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Caminhos
DATASET = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'final_dataset.xlsx')
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Carrega os dados
df = pd.read_excel(DATASET)

# Converte Q3 (idade) de texto para numérico
df['Q3'] = pd.to_numeric(df['Q3'], errors='coerce')

# Variáveis demográficas (perguntas extras)
extras = ['Q2','Q3','Q6','Q13a','Q13b','Q13c','Q13d','Q13e','Q13f','Q36','Q37','Q38','Q39']

labels_extras = {
    'Q2':   'Q2 - Gênero',
    'Q3':   'Q3 - Idade',
    'Q6':   'Q6 - Inst. Pública/Privada',
    'Q13a': 'Q13a - ChatGPT',
    'Q13b': 'Q13b - MS Copilot',
    'Q13c': 'Q13c - Google Gemini',
    'Q13d': 'Q13d - Perplexity',
    'Q13e': 'Q13e - Claude AI',
    'Q13f': 'Q13f - Outra IA',
    'Q36':  'Q36 - Área (urbana/rural)',
    'Q37':  'Q37 - Auxílio financeiro',
    'Q38':  'Q38 - Trabalha',
    'Q39':  'Q39 - Status econômico',
}

# Variáveis alvo (respostas do questionário — excluindo demográficas e texto livre)
exclude = set(extras + ['Q1','Q4','Q5','Q13f_text','source','Q8','Q9','Q10','Q11','Q14'])
all_numeric = df.select_dtypes(include='number').columns.tolist()
targets = [c for c in all_numeric if c not in exclude]

df_extras  = df[extras].apply(pd.to_numeric, errors='coerce')
df_targets = df[targets].apply(pd.to_numeric, errors='coerce')

print(f'Variáveis demográficas: {len(extras)}')
print(f'Variáveis alvo: {len(targets)}')
print(f'N total de respondentes: {len(df)}')

# --- Correlação de Spearman ---
print('\nCalculando Spearman...')
results_spearman = {}
for e in extras:
    row = {}
    for t in targets:
        combined = pd.concat([df_extras[e], df_targets[t]], axis=1).dropna()
        if len(combined) < 10 or combined.iloc[:,0].nunique() < 2 or combined.iloc[:,1].nunique() < 2:
            row[t] = np.nan
        else:
            row[t] = combined.iloc[:,0].corr(combined.iloc[:,1], method='spearman')
    results_spearman[e] = row
    print(f'  {e} concluído')

corr_spearman = pd.DataFrame(results_spearman).T
corr_spearman.index = [labels_extras[e] for e in extras]

# --- Correlação de Kendall tau-b ---
print('\nCalculando Kendall tau-b...')
results_kendall = {}
for e in extras:
    row = {}
    for t in targets:
        combined = pd.concat([df_extras[e], df_targets[t]], axis=1).dropna()
        if len(combined) < 10 or combined.iloc[:,0].nunique() < 2 or combined.iloc[:,1].nunique() < 2:
            row[t] = np.nan
        else:
            from scipy.stats import kendalltau
            tau, _ = kendalltau(combined.iloc[:,0], combined.iloc[:,1])
            row[t] = tau
    results_kendall[e] = row
    print(f'  {e} concluído')

corr_kendall = pd.DataFrame(results_kendall).T
corr_kendall.index = [labels_extras[e] for e in extras]

# --- Salva Excel (Spearman + Kendall em abas separadas) ---
excel_path = os.path.join(OUTPUT_DIR, 'correlacao_demograficas.xlsx')
with pd.ExcelWriter(excel_path) as writer:
    corr_spearman.round(3).to_excel(writer, sheet_name='Spearman')
    corr_kendall.round(3).to_excel(writer, sheet_name='Kendall tau-b')
print(f'\nExcel salvo: {excel_path}')

# --- Heatmap Spearman ---
fig, ax = plt.subplots(figsize=(40, 6))
sns.heatmap(corr_spearman, annot=False, cmap='coolwarm',
            vmin=-0.5, vmax=0.5, ax=ax,
            xticklabels=True, yticklabels=True,
            cbar_kws={'label': 'Spearman rho', 'shrink': 0.8})
ax.set_title('Correlação de Spearman: Variáveis Demográficas x Respostas do Questionário', fontsize=14, pad=12)
ax.tick_params(axis='x', labelsize=5, rotation=90)
ax.tick_params(axis='y', labelsize=9)
plt.tight_layout()
png_spearman = os.path.join(OUTPUT_DIR, 'correlacao_demograficas_spearman.png')
plt.savefig(png_spearman, dpi=150, bbox_inches='tight')
plt.close()
print(f'Heatmap Spearman salvo: {png_spearman}')

# --- Heatmap Kendall ---
fig, ax = plt.subplots(figsize=(40, 6))
sns.heatmap(corr_kendall, annot=False, cmap='coolwarm',
            vmin=-0.5, vmax=0.5, ax=ax,
            xticklabels=True, yticklabels=True,
            cbar_kws={'label': 'Kendall tau-b', 'shrink': 0.8})
ax.set_title("Correlação de Kendall tau-b: Variáveis Demográficas x Respostas do Questionário", fontsize=14, pad=12)
ax.tick_params(axis='x', labelsize=5, rotation=90)
ax.tick_params(axis='y', labelsize=9)
plt.tight_layout()
png_kendall = os.path.join(OUTPUT_DIR, 'correlacao_demograficas_kendall.png')
plt.savefig(png_kendall, dpi=150, bbox_inches='tight')
plt.close()
print(f'Heatmap Kendall salvo: {png_kendall}')

print('\nConcluído. Todos os arquivos salvos em:')
print(OUTPUT_DIR)
