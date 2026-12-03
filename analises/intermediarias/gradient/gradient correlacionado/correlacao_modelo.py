import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import cross_val_predict

# =====================================================================
# 1. Configurações Iniciais
# =====================================================================
# Diretórios e caminhos
DATA_FILE = '../final dataset.xlsx'
SHEET_NAME = 'final dataset'
RESULTS_DIR = 'graficos'
os.makedirs(RESULTS_DIR, exist_ok=True)

# Dicionário de mapeamento para as features do modelo
LABELS_Q18 = {
    'Q18a': 'Escrita acadêmica', 'Q18b': 'Escrita profissional',
    'Q18c': 'Escrita criativa', 'Q18d': 'Revisão de textos',
    'Q18e': 'Brainstorming', 'Q18f': 'Tradução',
    'Q18g': 'Resumos', 'Q18h': 'Ajuda com cálculos',
    'Q18i': 'Assistência nos estudos', 'Q18j': 'Assistência pessoal',
    'Q18k': 'Pesquisa', 'Q18l': 'Assistência em programação'
}

# Variáveis demográficas de interesse (Q13 desmembrada)
DEMO_VARS = [
    'Q1', 'Q2', 'Q3', 'Q6', 
    'Q13a', 'Q13b', 'Q13c', 'Q13d', 'Q13e', 'Q13f', 
    'Q36', 'Q37', 'Q38', 'Q39'
]

# Nomes legíveis para as variáveis demográficas na exportação/gráficos
DEMO_NAMES = {
    'Q1': 'País',
    'Q2': 'Gênero',
    'Q3': 'Idade',
    'Q6': 'Pública ou Privada',
    'Q13a': 'Qual IA - ChatGPT',
    'Q13b': 'Qual IA - Microsoft Copilot',
    'Q13c': 'Qual IA - Google Gemini',
    'Q13d': 'Qual IA - Perplexity AI',
    'Q13e': 'Qual IA - Claude AI',
    'Q13f': 'Qual IA - Outras',
    'Q36': 'Lugar',
    'Q37': 'Assistência Financeira',
    'Q38': 'Trabalha',
    'Q39': 'Status Econômico'
}

# =====================================================================
# 2. Carregamento e Preparação dos Dados
# =====================================================================
print("Carregando o dataset original...")
try:
    df = pd.read_excel(DATA_FILE, sheet_name=SHEET_NAME)
except FileNotFoundError:
    print(f"Erro: Arquivo '{DATA_FILE}' não encontrado.")
    exit()

features_cols = list(LABELS_Q18.keys())
target_col = 'Q16'

# Selecionar colunas de interesse
cols_to_keep = features_cols + [target_col] + DEMO_VARS
# Verificar colunas ausentes
missing = [c for c in cols_to_keep if c not in df.columns]
if missing:
    print(f"Aviso: as seguintes colunas não foram encontradas no dataset e serão ignoradas: {missing}")
    DEMO_VARS = [c for c in DEMO_VARS if c not in missing]
    cols_to_keep = [c for c in cols_to_keep if c not in missing]

df_model = df[cols_to_keep].copy()

# Remover nulos APENAS nas features (X) e target (y) para garantir que o modelo rode
df_model = df_model.dropna(subset=features_cols + [target_col])

X = df_model[features_cols]
y = df_model[target_col]

print(f"Total de amostras válidas para o modelo: {len(df_model)}")

# =====================================================================
# 3. Treinamento e Geração de Predições (Cross-Validation)
# =====================================================================
# Utilizaremos cross_val_predict para obter predições não viesadas para todo o dataset
print("Gerando predições com Gradient Boosting usando Cross-Validation (5 folds)...")
model = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, random_state=42)
y_pred = cross_val_predict(model, X, y, cv=5)

# Adicionar as predições e o acerto no dataframe para correlação
df_model['y_pred'] = y_pred
df_model['Acerto'] = (df_model[target_col] == df_model['y_pred']).astype(int)

# Dicionário de mapeamento de valores das categorias numéricas
VAL_MAPPING = {
    'Q2': {1.0: 'Masculino', 2.0: 'Feminino', 3.0: 'Outro', 4.0: 'Prefere não dizer'},
    'Q6': {1.0: 'Pública', 2.0: 'Privada'},
    'Q13a': {1.0: 'Selecionado', 0.0: 'Não Selecionado'},
    'Q13b': {1.0: 'Selecionado', 0.0: 'Não Selecionado'},
    'Q13c': {1.0: 'Selecionado', 0.0: 'Não Selecionado'},
    'Q13d': {1.0: 'Selecionado', 0.0: 'Não Selecionado'},
    'Q13e': {1.0: 'Selecionado', 0.0: 'Não Selecionado'},
    'Q13f': {1.0: 'Selecionado', 0.0: 'Não Selecionado'},
    'Q36': {1.0: 'Urbano', 2.0: 'Suburbano', 3.0: 'Rural'},
    'Q37': {1.0: 'Sim', 2.0: 'Não'},
    'Q38': {1.0: 'Trabalha (Tempo Integral)', 2.0: 'Trabalha (Meio Período)', 3.0: 'Não trabalha'},
    'Q39': {1.0: 'Muito abaixo da média', 2.0: 'Abaixo da média', 3.0: 'Na média', 4.0: 'Acima da média', 5.0: 'Muito acima da média'}
}

# Tratamento especial de Idade (Q3) antes do loop
if 'Q3' in df_model.columns:
    # Extrair apenas números (para lidar com textos como '20Years')
    df_model['Q3'] = pd.to_numeric(df_model['Q3'].astype(str).str.extract(r'(\d+)')[0], errors='coerce')
    # Se o valor for maior que 1900, assumir que é ano de nascimento e converter para idade
    df_model['Q3'] = df_model['Q3'].apply(lambda x: 2024 - x if pd.notnull(x) and x > 1900 else x)

# =====================================================================
# 4. Correlação e Visualização
# =====================================================================
print("Gerando gráficos e tabelas de correlação...")
excel_path = 'resultados_compilados.xlsx'
writer = pd.ExcelWriter(excel_path, engine='openpyxl')

# Calcular média geral do modelo para a linha tracejada
media_geral_pct = df_model['Acerto'].mean() * 100

for var in DEMO_VARS:
    var_name = DEMO_NAMES.get(var, var)
    
    # Mapear valores numéricos para texto legível, se aplicável
    if var in VAL_MAPPING:
        df_model[var] = df_model[var].map(VAL_MAPPING[var]).fillna(df_model[var])
        
    # Converter sempre para string e limpar casas decimais vazias (ex: 1.0 -> 1)
    df_model[var] = df_model[var].astype(str).str.replace(r'\.0$', '', regex=True)
    
    # Criar tabela agregada para a variável demográfica
    # Preencher NaN na demográfica para não perder a linha
    df_model[var] = df_model[var].replace('nan', 'Não Informado')
    
    agrupado = df_model.groupby(var).agg(
        Quantidade=('Acerto', 'count'),
        Acuracia=('Acerto', 'mean'),
        Media_Q16_Real=(target_col, 'mean'),
        Media_Q16_Predito=('y_pred', 'mean')
    ).reset_index()
    
    # Criar coluna em porcentagem para o gráfico
    agrupado['Acuracia_pct'] = agrupado['Acuracia'] * 100
    
    # Ordenar por Quantidade decrescente para tabela
    agrupado = agrupado.sort_values(by='Quantidade', ascending=False)
    
    # Remover caracteres inválidos para abas do Excel
    safe_sheet_title = f"{var} - {var_name}".replace('/', '_').replace('\\', '_').replace('?', '').replace('*', '').replace('[', '').replace(']', '')[:31]
    agrupado.to_excel(writer, sheet_name=safe_sheet_title, index=False)
    
    # Gerar Gráfico de Acurácia (Estilo solicitado: Barras azuis finas, linha vermelha de média)
    plt.figure(figsize=(10, 8))
    
    if var == 'Q3':
        # Para idade, precisamos ordenar numericamente a string
        grafico_data = agrupado[agrupado[var] != 'Não Informado'].copy()
        # Filtrar ruído (idades com pouquíssimos respondentes)
        grafico_data = grafico_data[grafico_data['Quantidade'] >= 10]
        # Converter temporariamente para numérico para ordenar
        grafico_data['Q3_num'] = pd.to_numeric(grafico_data[var].str.extract(r'(\d+)')[0], errors='coerce')
        # Invertendo a ordem para que os mais velhos fiquem na parte de baixo do gráfico
        grafico_data = grafico_data.sort_values(by='Q3_num', ascending=False).head(30)
    else:
        # Remover grupos muito pequenos (menos de 15 pessoas) para evitar que 1 único acerto resulte em 100% de acurácia no topo do gráfico
        grafico_data = agrupado[agrupado['Quantidade'] >= 15].copy()
        # Ordenar por Acurácia (maior para menor) para o gráfico, similar ao anexo
        grafico_data = grafico_data.sort_values(by='Acuracia_pct', ascending=False).head(30)
    
    # Criar barras (azul padrão do Seaborn/Matplotlib)
    # Definindo uma largura fixa para as barras para que gráficos com 2 itens não fiquem grossos demais
    ax = sns.barplot(x='Acuracia_pct', y=var, data=grafico_data, color='#4C72B0', label='acurácia', width=0.6)
    
    # Adicionar a % em texto no final de cada barrinha
    for i in ax.containers:
        ax.bar_label(i, fmt='%.1f%%', padding=3, fontsize=9, color='black')
    
    # Adicionar linha vertical de média geral
    plt.axvline(media_geral_pct, color='#C44E52', linestyle='--', label=f'média geral ({media_geral_pct:.1f}%)')
    
    plt.title(f'Acurácia do Modelo por {var_name}', fontsize=14)
    plt.xlabel('Acurácia (%)', fontsize=12)
    plt.ylabel(var_name, fontsize=12)
    
    # Forçar a escala do eixo X de 0 a 100
    plt.xlim(0, 100)
    plt.xticks(np.arange(0, 101, 20))
    
    # Adicionar legenda no canto inferior direito
    plt.legend(loc='lower right', fontsize=10)
    
    plt.tight_layout()
    # Nome seguro para arquivo
    safe_var_name = var_name.replace('/', '_').replace(' ', '_')
    plt.savefig(os.path.join(RESULTS_DIR, f'{var}_{safe_var_name}_acuracia.png'), dpi=300)
    plt.close()

writer.close()
print(f"Processo finalizado! Todos os resultados e gráficos foram salvos na pasta 'gradient correlacionado'.")
