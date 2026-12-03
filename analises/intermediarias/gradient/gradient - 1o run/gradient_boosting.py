import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# =====================================================================
# 1. Configurações
# =====================================================================
# Caminho do arquivo de dados e nome da aba
DATA_FILE = 'final dataset.xlsx'
SHEET_NAME = 'final dataset'

# Criação automática da pasta de resultados
RESULTS_DIR = 'resultados'
os.makedirs(RESULTS_DIR, exist_ok=True)

# Dicionário de mapeamento das vertentes da Questão 18
LABELS_Q18 = {
    'Q18a': 'Escrita acadêmica',
    'Q18b': 'Escrita profissional',
    'Q18c': 'Tradução de textos',
    'Q18d': 'Resumo de textos ou artigos',
    'Q18e': 'Geração de ideias/Brainstorming',
    'Q18f': 'Pesquisa de informações gerais',
    'Q18g': 'Auxílio em programação/código',
    'Q18h': 'Criação de imagens ou designs',
    'Q18i': 'Análise de dados',
    'Q18j': 'Aprendizado de novos idiomas',
    'Q18k': 'Entretenimento',
    'Q18l': 'Outros'
}

# =====================================================================
# 2. Preparação de Dados
# =====================================================================
print("Carregando os dados...")
try:
    df = pd.read_excel(DATA_FILE, sheet_name=SHEET_NAME)
except FileNotFoundError:
    print(f"Erro: Arquivo '{DATA_FILE}' não encontrado. Certifique-se de que ele está no mesmo diretório do script.")
    exit()

# Definindo as colunas de features (X) e target (y)
features_cols = list(LABELS_Q18.keys())
target_col = 'Q16'

# Verificando se as colunas existem no dataframe
missing_cols = [col for col in features_cols + [target_col] if col not in df.columns]
if missing_cols:
    print(f"Erro: As seguintes colunas não foram encontradas no dataset: {missing_cols}")
    exit()

# Filtrando apenas as colunas de interesse
df_model = df[features_cols + [target_col]].copy()

# Removendo linhas com valores nulos (NaN) em qualquer uma das colunas (X ou y)
df_model.dropna(inplace=True)

# Separando X e y
X = df_model[features_cols]
y = df_model[target_col]

print(f"Dados preparados. Total de amostras após remover nulos: {len(df_model)}")

# =====================================================================
# 3. Divisão Treino/Teste
# =====================================================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)
print(f"Divisão Treino/Teste concluída: Treino={len(X_train)} amostras, Teste={len(X_test)} amostras.")

# =====================================================================
# 4. Treinamento do Modelo
# =====================================================================
print("Treinando o modelo Gradient Boosting...")
model = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, random_state=42)
model.fit(X_train, y_train)

# =====================================================================
# 5. Avaliação do Modelo
# =====================================================================
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print("\n--- Avaliação do Modelo ---")
print(f"Acurácia: {accuracy:.4f}\n")
print("Classification Report:")
report_str = classification_report(y_test, y_pred, zero_division=0)
print(report_str)

# =====================================================================
# 6. Feature Importance
# =====================================================================
importances = model.feature_importances_

# Criando um DataFrame para facilitar a visualização e exportação
df_importance = pd.DataFrame({
    'Código': features_cols,
    'Tarefa (Uso da IA)': [LABELS_Q18[col] for col in features_cols],
    'Importância': importances
})

# Ordenando do maior para o menor impacto
df_importance = df_importance.sort_values(by='Importância', ascending=False).reset_index(drop=True)

print("\n--- Feature Importance ---")
print(df_importance)

# =====================================================================
# 7. Visualizações
# =====================================================================
print("\nGerando e salvando visualizações...")

# Gráfico 1: Feature Importance (Barras Horizontais)
plt.figure(figsize=(10, 8))
sns.barplot(
    x='Importância', 
    y='Tarefa (Uso da IA)', 
    data=df_importance, 
    palette='viridis',
    hue='Tarefa (Uso da IA)',
    legend=False
)
plt.title('Importância das Variáveis (Feature Importance) - Gradient Boosting', fontsize=14)
plt.xlabel('Importância Relativa', fontsize=12)
plt.ylabel('Tarefa (Uso da IA)', fontsize=12)
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, 'feature_importance.png'), dpi=300)
plt.close()

# Gráfico 2: Matriz de Confusão
plt.figure(figsize=(8, 6))
cm = confusion_matrix(y_test, y_pred)
# Obter as classes únicas (notas da Q16 que aparecem no teste/predição)
classes = np.unique(np.concatenate((y_test, y_pred)))

sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=classes, yticklabels=classes)
plt.title('Matriz de Confusão - Gradient Boosting (Q16)', fontsize=14)
plt.xlabel('Predito', fontsize=12)
plt.ylabel('Real', fontsize=12)
plt.tight_layout()
plt.savefig(os.path.join(RESULTS_DIR, 'matriz_confusao.png'), dpi=300)
plt.close()

# =====================================================================
# 8. Exportação Excel
# =====================================================================
print("Exportando resultados para Excel...")
excel_path = os.path.join(RESULTS_DIR, 'resultados_gradient_boosting.xlsx')

# Criando um dataframe para o classification report usando dict
report_dict = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
df_metrics = pd.DataFrame(report_dict).transpose()

# Salvar o Excel
with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
    df_importance.to_excel(writer, sheet_name='Feature Importance', index=False)
    df_metrics.to_excel(writer, sheet_name='Métricas de Avaliação', index=True)

print(f"Script finalizado com sucesso! Resultados salvos na pasta '{RESULTS_DIR}'.")
