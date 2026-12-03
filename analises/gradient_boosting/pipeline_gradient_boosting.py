import os
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH

# =====================================================================
# 1. Configurações de Diretórios e Estilo Visual
# =====================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Busca flexível pelo dataset original (no mesmo diretório ou no diretório pai)
_candidatos = [os.path.join(d, n) for d in (BASE_DIR, os.path.join(BASE_DIR, ".."))
               for n in ("final dataset.xlsx", "final_dataset.xlsx")]
EXCEL_PATH = next((c for c in _candidatos if os.path.exists(c)), _candidatos[0])

OUTPUT_GRAFICOS = os.path.join(BASE_DIR, "graficos")
os.makedirs(OUTPUT_GRAFICOS, exist_ok=True)

# Configuração estética acadêmica dos gráficos
sns.set_theme(style="whitegrid", font="sans-serif")
plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['axes.edgecolor'] = '#cccccc'
plt.rcParams['axes.linewidth'] = 0.8
plt.rcParams['figure.titlesize'] = 14
plt.rcParams['axes.titlesize'] = 13
plt.rcParams['axes.labelsize'] = 11

# Cores por perfil, do menor para o maior uso (o maior uso é sempre vermelho)
CORES_BASE = ['#4575b4', '#74add1', '#abd9e9', '#fdae61']
COR_SUPER = '#d73027'

LABELS_Q18 = {
    'Q18a': 'Escrita acadêmica',
    'Q18b': 'Escrita profissional',
    'Q18c': 'Escrita criativa',
    'Q18d': 'Revisão de textos',
    'Q18e': 'Brainstorming / Ideias',
    'Q18f': 'Tradução',
    'Q18g': 'Resumos de textos',
    'Q18h': 'Auxílio em cálculos',
    'Q18i': 'Assistência nos estudos',
    'Q18j': 'Assistência pessoal',
    'Q18k': 'Pesquisa de informações',
    'Q18l': 'Assistência em programação'
}

Q18_COLS = list(LABELS_Q18.keys())

# =====================================================================
# 2. Leitura e Limpeza dos Dados
# =====================================================================
print("Passo 1: Carregando e tratando dados do questionário...")
df_raw = pd.read_excel(EXCEL_PATH)
df = df_raw.copy()

# Garantir respostas completas nas 12 variáveis comportamentais Q18
df = df.dropna(subset=Q18_COLS).copy()

# Tratamento da Idade (Q3)
def limpar_idade(val):
    if pd.isna(val): return np.nan
    nums = re.findall(r'\d+', str(val))
    if not nums: return np.nan
    idade = int(nums[0])
    if idade > 1900: idade = 2024 - idade
    if idade < 15 or idade > 85: return np.nan
    return idade

df['Q3_limpa'] = df['Q3'].apply(limpar_idade)

VAL_MAPPING = {
    'Q2': {1.0: 'Masculino', 2.0: 'Feminino', 3.0: 'Outro', 4.0: 'Prefere não dizer'},
    'Q6': {1.0: 'Pública / Governamental', 2.0: 'Privada'},
    'Q13a': {1.0: 'Sim', 0.0: 'Não'},
    'Q13b': {1.0: 'Sim', 0.0: 'Não'},
    'Q13c': {1.0: 'Sim', 0.0: 'Não'},
    'Q13d': {1.0: 'Sim', 0.0: 'Não'},
    'Q13e': {1.0: 'Sim', 0.0: 'Não'},
    'Q13f': {1.0: 'Sim', 0.0: 'Não'},
    'Q36': {1.0: 'Urbana', 2.0: 'Suburbana', 3.0: 'Rural'},
    'Q37': {1.0: 'Sim (Possui Bolsa/Auxílio)', 2.0: 'Não possui auxílio'},
    'Q38': {1.0: 'Trabalha (Tempo Integral)', 2.0: 'Trabalha (Meio Período)', 3.0: 'Não trabalha'},
    'Q39': {1.0: '1. Muito abaixo da média', 2.0: '2. Abaixo da média', 3.0: '3. Na média', 4.0: '4. Acima da média', 5.0: '5. Muito acima da média'}
}

for col, mapping in VAL_MAPPING.items():
    if col in df.columns:
        df[col + '_desc'] = df[col].map(mapping).fillna('Não Informado')

# Tratamento de País (Q1): filtro de significância estatística N >= 15
counts_q1 = df['Q1'].value_counts()
paises_validos = counts_q1[counts_q1 >= 15].index
df['Q1_agrupado'] = df['Q1'].apply(lambda x: x if x in paises_validos else 'Outros')

print(f"Total de registros válidos para modelagem comportamental: {len(df)}")

# =====================================================================
# 3. Criação de Classes / Clusters Exclusivamente por Gradient Boosting
# =====================================================================
print("\nPasso 2: Criação de classes de pessoas pelo algoritmo Gradient Boosting...")
# Parâmetros da etapa 1
GB_ARVORES, GB_PROFUNDIDADE, GB_SUBAMOSTRA = 200, 3, 0.8   # 200 árvores, cada uma vê 80% dos dados
SVD_COMPONENTES = 10                                        # dimensões da representação das folhas
K_CANDIDATOS = [3, 4, 5]                                    # o próprio método escolhe entre 3, 4 ou 5 perfis
SEED = 42

# Ordem canônica das linhas: o resultado não depende da ordem em que a planilha está salva
ordem_canonica = df[Q18_COLS].sort_values(Q18_COLS, kind='mergesort').index

def embedding_gradient_boosting(seed):
    """O GB aprende a separar respostas reais de respostas embaralhadas (cada coluna permutada de forma
    independente). Para isso ele precisa aprender os padrões reais de resposta; as folhas em que cada
    estudante cai, em cada árvore, viram a representação usada para agrupar os estudantes."""
    X_real = df.loc[ordem_canonica, Q18_COLS].values
    rng = np.random.RandomState(seed)
    X_synth = np.column_stack([rng.permutation(X_real[:, j]) for j in range(X_real.shape[1])])
    gb = GradientBoostingClassifier(n_estimators=GB_ARVORES, max_depth=GB_PROFUNDIDADE, subsample=GB_SUBAMOSTRA, random_state=seed)
    gb.fit(np.vstack([X_real, X_synth]), np.r_[np.zeros(len(X_real)), np.ones(len(X_synth))])
    folhas = OneHotEncoder().fit_transform(gb.apply(X_real)[:, :, 0])
    return TruncatedSVD(n_components=SVD_COMPONENTES, random_state=seed).fit_transform(folhas)

leaf_embeddings = embedding_gradient_boosting(SEED)
leaf_embeddings_2 = embedding_gradient_boosting(SEED + 1)   # segunda execução independente, para medir estabilidade

escolha = []
labels_por_k = {}
for k in K_CANDIDATOS:
    lab = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit_predict(leaf_embeddings)
    lab2 = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit_predict(leaf_embeddings_2)
    sil = silhouette_score(leaf_embeddings, lab, sample_size=5000, random_state=SEED)
    escolha.append({'Número de perfis': k, 'Silhueta': round(sil, 3),
                    'Estabilidade (ARI entre duas execuções)': round(adjusted_rand_score(lab, lab2), 3)})
    labels_por_k[k] = lab
df_escolha = pd.DataFrame(escolha)
K_CLUSTERS = int(df_escolha.loc[df_escolha['Silhueta'].idxmax(), 'Número de perfis'])
ESTABILIDADE = float(df_escolha.loc[df_escolha['Número de perfis'] == K_CLUSTERS, 'Estabilidade (ARI entre duas execuções)'].iloc[0])
print(df_escolha.to_string(index=False))
print(f"Número de perfis escolhido pela maior silhueta: {K_CLUSTERS}")

df['Cluster_ID_GB'] = pd.Series(labels_por_k[K_CLUSTERS], index=ordem_canonica).reindex(df.index)

# Identificação e rotulação dos perfis: do menor para o maior uso médio na Q18
medias_cluster = df.groupby('Cluster_ID_GB')[Q18_COLS].mean()
ids_ordenados = medias_cluster.mean(axis=1).sort_values().index.tolist()

def nome_perfil(posicao, cid):
    if posicao == 0: return 'Usuário Básico / Esporádico'
    if posicao == K_CLUSTERS - 1: return 'Super Usuário Intensivo'
    r = medias_cluster.loc[cid].rename(LABELS_Q18)
    if r.max() - r.min() >= 1.2:   # perfil intermediário com foco claro em algumas tarefas
        top = r.nlargest(2).index.str.lower()
        return f'Usuário Moderado - foco em {top[0]} e {top[1]}'
    return 'Usuário Moderado - uso diversificado'

mapa_perfis = {cid: nome_perfil(i, cid) for i, cid in enumerate(ids_ordenados)}
ordem_perfis = [mapa_perfis[c] for c in ids_ordenados]
PALETA_PERFIS = dict(zip(ordem_perfis, CORES_BASE[:K_CLUSTERS - 1] + [COR_SUPER]))
df['Perfil_GB'] = df['Cluster_ID_GB'].map(mapa_perfis)

print("Distribuição das Classes formadas pelo Gradient Boosting:")
contagem_perfis = df['Perfil_GB'].value_counts()
for perfil, count in contagem_perfis.items():
    pct = (count / len(df)) * 100
    print(f" - {perfil}: {count:,} estudantes ({pct:.1f}%)")

# Salvar dataset com as classes identificadas
df.to_csv(os.path.join(BASE_DIR, "dataset_com_perfis_gradient_boosting.csv"), index=False)

# =====================================================================
# 4. Modelagem Supervisionada: Previsão dos Perfis por Demografia via Gradient Boosting
# =====================================================================
print("\nPasso 3: Treinamento do Modelo Preditivo Demográfico com Gradient Boosting...")

features_demograficas = [
    'Q1_agrupado', 'Q2_desc', 'Q3_limpa', 'Q6_desc',
    'Q13a_desc', 'Q13b_desc', 'Q13c_desc', 'Q13d_desc', 'Q13e_desc', 'Q13f_desc',
    'Q36_desc', 'Q37_desc', 'Q38_desc', 'Q39_desc'
]

df_model_gb = df.dropna(subset=['Q3_limpa', 'Q1_agrupado', 'Q6_desc', 'Q39_desc']).copy()
counts_idade = df_model_gb['Q3_limpa'].value_counts()
idades_validas = counts_idade[counts_idade >= 10].index
df_model_gb = df_model_gb[df_model_gb['Q3_limpa'].isin(idades_validas)].copy()

X_demo = df_model_gb[features_demograficas].copy()
y_target = df_model_gb['Perfil_GB']

cols_categoricas = [c for c in features_demograficas if c != 'Q3_limpa']
ct = ColumnTransformer([
    ('ohe', OneHotEncoder(handle_unknown='ignore', sparse_output=False), cols_categoricas)
], remainder='passthrough')

X_encoded = ct.fit_transform(X_demo)
feature_names_raw = ct.get_feature_names_out()

def traduzir_nome_feature(n):
    n = n.replace("ohe__", "").replace("remainder__", "")
    if n.startswith("Q1_agrupado_"): return "País: " + n.replace("Q1_agrupado_", "")
    if n.startswith("Q2_desc_"): return "Gênero: " + n.replace("Q2_desc_", "")
    if n.startswith("Q6_desc_"): return "Instituição: " + n.replace("Q6_desc_", "")
    ia_nomes = {
        'Q13a': 'ChatGPT', 'Q13b': 'Copilot', 'Q13c': 'Gemini',
        'Q13d': 'Perplexity', 'Q13e': 'Claude', 'Q13f': 'Outras IAs'
    }
    for q_code, ia_nome in ia_nomes.items():
        if n.startswith(f"{q_code}_desc_Sim"): return f"Usa {ia_nome}"
        if n.startswith(f"{q_code}_desc_Não"): return f"Não usa {ia_nome}"
    if n.startswith("Q36_desc_"): return "Área: " + n.replace("Q36_desc_", "")
    if n.startswith("Q37_desc_"): return "Bolsa: " + n.replace("Q37_desc_", "")
    if n.startswith("Q38_desc_"): return "Trabalho: " + n.replace("Q38_desc_", "")
    if n.startswith("Q39_desc_"): return "Status Econômico: " + n.replace("Q39_desc_", "")
    if n == "Q3_limpa": return "Idade do Estudante"
    return n

feature_names_traduzidos = [traduzir_nome_feature(f) for f in feature_names_raw]

X_train, X_test, y_train, y_test = train_test_split(
    X_encoded, y_target, test_size=0.20, random_state=42, stratify=y_target
)

gb_classifier = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, random_state=42)
gb_classifier.fit(X_train, y_train)

y_pred = gb_classifier.predict(X_test)
acc_global = accuracy_score(y_test, y_pred)
print(f"Acurácia Global do Gradient Boosting Demográfico: {acc_global*100:.2f}%")

# =====================================================================
# 5. Geração de Gráficos Ricos e Contextualizados (Padrão Acadêmico TCC)
# =====================================================================
print("\nPasso 4: Gerando gráficos explicativos e contextualizados...")

cores_lista = [PALETA_PERFIS[p] for p in ordem_perfis]

# GRÁFICO 1: Comportamento Médio de cada Cluster (Q18a-Q18l)
df_medias_plot = df.groupby('Perfil_GB')[Q18_COLS].mean().loc[ordem_perfis].T
df_medias_plot.index = [LABELS_Q18[c] for c in df_medias_plot.index]

plt.figure(figsize=(13, 4 + 2 * K_CLUSTERS))
ax = df_medias_plot.plot(
    kind='barh',
    figsize=(13, 4 + 2 * K_CLUSTERS),
    color=cores_lista,
    width=0.75,
    edgecolor='#333333',
    linewidth=0.5
)
plt.title(
    "Perfil Comportamental das Classes Geradas pelo Gradient Boosting\n"
    "Média da frequência de uso reportada (Escala Likert de 1 = Nunca a 5 = Sempre)",
    fontsize=14, pad=15, fontweight='bold'
)
plt.xlabel("Média de Frequência de Utilização", fontsize=12)
plt.ylabel("Atividade / Finalidade de Uso da IA", fontsize=12)
plt.xlim(1.0, 5.0)
plt.legend(title="Classe / Perfil Identificado", loc='upper center', bbox_to_anchor=(0.5, -0.08), ncol=2, frameon=False)

for container in ax.containers:
    ax.bar_label(container, fmt='%.2f', padding=3, fontsize=8, color='#222222')

plt.tight_layout()
grafico_1_path = os.path.join(OUTPUT_GRAFICOS, "01_comportamento_classes_gradient_boosting.png")
plt.savefig(grafico_1_path, dpi=300, bbox_inches='tight')
plt.close()

# GRÁFICO 2: Distribuição por País (Q1) - Top 10 países com N >= 15
top_10_paises = df[df['Q1_agrupado'] != 'Outros']['Q1_agrupado'].value_counts().nlargest(10).index
df_pais_top = df[df['Q1_agrupado'].isin(top_10_paises)].copy()

tab_pais = pd.crosstab(df_pais_top['Q1_agrupado'], df_pais_top['Perfil_GB'], normalize='index') * 100
tab_pais = tab_pais[ordem_perfis].loc[top_10_paises]

plt.figure(figsize=(14, 8))
ax = tab_pais.plot(
    kind='bar',
    stacked=True,
    figsize=(14, 8),
    color=cores_lista,
    edgecolor='#ffffff',
    linewidth=0.8
)
plt.title(
    "Distribuição Proporcional dos Perfis de Uso do ChatGPT por País (Top 10 Países)\n"
    "Proporção de cada perfil dentro da amostra nacional (Apenas países com N >= 15 respondentes)",
    fontsize=14, pad=15, fontweight='bold'
)
plt.xlabel("País de Origem do Estudante", fontsize=12)
plt.ylabel("Proporção (%) de Estudantes no País", fontsize=12)
plt.xticks(rotation=35, ha='right', fontsize=11)
plt.ylim(0, 100)
plt.legend(title="Perfil Identificado", bbox_to_anchor=(1.02, 1), loc='upper left', frameon=True)

for c in ax.containers:
    for bar in c:
        height = bar.get_height()
        if height >= 8.0:
            ax.annotate(
                f'{height:.1f}%',
                xy=(bar.get_x() + bar.get_width() / 2, bar.get_y() + height / 2),
                ha='center', va='center', fontsize=9, color='white', fontweight='bold'
            )

plt.tight_layout()
grafico_2_path = os.path.join(OUTPUT_GRAFICOS, "02_distribuicao_pais_por_perfil.png")
plt.savefig(grafico_2_path, dpi=300, bbox_inches='tight')
plt.close()

# GRÁFICO 3: Instituição Pública vs Privada (Q6) por Perfil
df_q6 = df[df['Q6_desc'].isin(['Pública / Governamental', 'Privada'])].copy()
tab_inst = pd.crosstab(df_q6['Q6_desc'], df_q6['Perfil_GB'], normalize='index') * 100
tab_inst = tab_inst[ordem_perfis]

plt.figure(figsize=(10, 6))
ax = tab_inst.plot(
    kind='bar',
    stacked=False,
    figsize=(10, 6),
    color=cores_lista,
    edgecolor='#333333',
    linewidth=0.6,
    width=0.7
)
plt.title(
    "Adesão aos Perfis de Uso por Tipo de Instituição de Ensino\n"
    "Comparativo percentual entre universidades mantidas pelo Poder Público e Universidades Privadas",
    fontsize=14, pad=15, fontweight='bold'
)
plt.xlabel("Tipo de Financiamento Institucional", fontsize=12)
plt.ylabel("Proporção (%) de Alunos na Categoria", fontsize=12)
plt.xticks(rotation=0, fontsize=11)
plt.ylim(0, 70)
plt.legend(title="Perfil de Uso", loc='upper right', frameon=True)

for container in ax.containers:
    ax.bar_label(container, fmt='%.1f%%', padding=3, fontsize=10, fontweight='bold')

plt.tight_layout()
grafico_3_path = os.path.join(OUTPUT_GRAFICOS, "03_instituicao_publica_privada_por_perfil.png")
plt.savefig(grafico_3_path, dpi=300, bbox_inches='tight')
plt.close()

# GRÁFICO 4: Situação Socioeconômica (Q39) por Perfil
df_q39 = df[df['Q39_desc'] != 'Não Informado'].sort_values('Q39_desc').copy()
tab_econ = pd.crosstab(df_q39['Q39_desc'], df_q39['Perfil_GB'], normalize='index') * 100
tab_econ = tab_econ[ordem_perfis]

plt.figure(figsize=(12, 7))
ax = tab_econ.plot(
    kind='bar',
    stacked=True,
    figsize=(12, 7),
    color=cores_lista,
    edgecolor='#ffffff',
    linewidth=0.8
)
plt.title(
    "Distribuição dos Perfis de Uso conforme o Status Socioeconômico do Estudante\n"
    "Proporção de cada perfil nos 5 níveis de renda autodeclarada (1 = Muito abaixo a 5 = Muito acima da média)",
    fontsize=14, pad=15, fontweight='bold'
)
plt.xlabel("Status Socioeconômico Familiar Autodeclarado", fontsize=12)
plt.ylabel("Composição (%) dos Estudantes", fontsize=12)
plt.xticks(rotation=15, ha='right', fontsize=11)
plt.ylim(0, 100)
plt.legend(title="Perfil Identificado", bbox_to_anchor=(1.02, 1), loc='upper left')

for c in ax.containers:
    for bar in c:
        height = bar.get_height()
        if height >= 8.0:
            ax.annotate(
                f'{height:.1f}%',
                xy=(bar.get_x() + bar.get_width() / 2, bar.get_y() + height / 2),
                ha='center', va='center', fontsize=9, color='white', fontweight='bold'
            )

plt.tight_layout()
grafico_4_path = os.path.join(OUTPUT_GRAFICOS, "04_situacao_economica_por_perfil.png")
plt.savefig(grafico_4_path, dpi=300, bbox_inches='tight')
plt.close()

# GRÁFICO 5: Distribuição por Faixa Etária (Q3)
df_idade_plot = df_model_gb.copy()
bins = [15, 20, 24, 29, 85]
labels_faixas = ['Até 20 anos', '21 a 24 anos', '25 a 29 anos', '30 anos ou mais']
df_idade_plot['Faixa_Etaria'] = pd.cut(df_idade_plot['Q3_limpa'], bins=bins, labels=labels_faixas, right=True)

tab_idade = pd.crosstab(df_idade_plot['Faixa_Etaria'], df_idade_plot['Perfil_GB'], normalize='index') * 100
tab_idade = tab_idade[ordem_perfis]

plt.figure(figsize=(11, 6))
ax = tab_idade.plot(
    kind='bar',
    figsize=(11, 6),
    color=cores_lista,
    edgecolor='#333333',
    linewidth=0.6,
    width=0.75
)
plt.title(
    "Distribuição dos Perfis de Uso do ChatGPT por Faixa Etária\n"
    "Comparativo geracional de intensidade e maturidade de utilização acadêmica",
    fontsize=14, pad=15, fontweight='bold'
)
plt.xlabel("Faixa Etária do Estudante", fontsize=12)
plt.ylabel("Proporção (%) dentro da Faixa Etária", fontsize=12)
plt.xticks(rotation=0, fontsize=11)
plt.ylim(0, 70)
plt.legend(title="Perfil de Uso", loc='upper right')

for container in ax.containers:
    ax.bar_label(container, fmt='%.1f%%', padding=3, fontsize=9, fontweight='bold')

plt.tight_layout()
grafico_5_path = os.path.join(OUTPUT_GRAFICOS, "05_faixa_etaria_por_perfil.png")
plt.savefig(grafico_5_path, dpi=300, bbox_inches='tight')
plt.close()

# GRÁFICO 6: Matriz de Confusão do Gradient Boosting Demográfico
cm = confusion_matrix(y_test, y_pred, labels=ordem_perfis)
cm_pct = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100

plt.figure(figsize=(9, 7))
sns.heatmap(
    cm_pct,
    annot=True,
    fmt='.1f',
    cmap='Blues',
    xticklabels=ordem_perfis,
    yticklabels=ordem_perfis,
    cbar_kws={'label': 'Taxa de Predição (%)'},
    annot_kws={'fontsize': 11, 'fontweight': 'bold'}
)
plt.title(
    f"Matriz de Confusão - Gradient Boosting Demográfico\n"
    f"Acurácia Global: {acc_global*100:.1f}% (Valores representam % da classe real)",
    fontsize=14, pad=15, fontweight='bold'
)
plt.ylabel("Perfil Real (Identificado pelo GB)", fontsize=12)
plt.xlabel("Perfil Previsto pelas Características Sociodemográficas", fontsize=12)
plt.xticks(rotation=15, ha='right')
plt.tight_layout()
grafico_6_path = os.path.join(OUTPUT_GRAFICOS, "06_matriz_confusao_gradient_boosting.png")
plt.savefig(grafico_6_path, dpi=300, bbox_inches='tight')
plt.close()

# GRÁFICO 7: Feature Importance do Gradient Boosting
importancias = gb_classifier.feature_importances_
top_idx = np.argsort(importancias)[::-1][:15]

top_features = [feature_names_traduzidos[i] for i in top_idx]
top_values = [importancias[i] for i in top_idx]

plt.figure(figsize=(12, 8))
plt.barh(range(len(top_features)), top_values[::-1], color='#2a9d8f', edgecolor='#1d6b62')
plt.yticks(range(len(top_features)), top_features[::-1], fontsize=11)
plt.title(
    "Importância das Variáveis Sociodemográficas no Modelo Gradient Boosting\n"
    "Top 15 características que mais diferenciam os perfis de estudantes",
    fontsize=14, pad=15, fontweight='bold'
)
plt.xlabel("Grau de Importância Relativa (Feature Importance)", fontsize=12)
plt.ylabel("Característica Sociodemográfica / Acadêmica", fontsize=12)

for idx, val in enumerate(top_values[::-1]):
    plt.text(val + 0.002, idx, f"{val*100:.1f}%", va='center', fontsize=9, fontweight='bold')

plt.xlim(0, max(top_values) * 1.15)
plt.tight_layout()
grafico_7_path = os.path.join(OUTPUT_GRAFICOS, "07_feature_importance_gradient_boosting.png")
plt.savefig(grafico_7_path, dpi=300, bbox_inches='tight')
plt.close()

# =====================================================================
# 6. Exportação para Excel e Relatório Word
# =====================================================================
print("\nPasso 5: Compilando planilha Excel e documento Word...")
EXCEL_OUTPUT = os.path.join(BASE_DIR, "analise_perfis_gradient_boosting.xlsx")

with pd.ExcelWriter(EXCEL_OUTPUT, engine='openpyxl') as writer:
    df_escolha.to_excel(writer, sheet_name='Escolha_numero_perfis', index=False)
    resumo_q18 = df.groupby('Perfil_GB')[Q18_COLS].agg(['mean', 'std']).T[ordem_perfis]
    resumo_q18.index = [f"{LABELS_Q18.get(c[0], c[0])} ({c[1]})" for c in resumo_q18.index]
    resumo_q18.to_excel(writer, sheet_name='Comportamento Q18')
    
    tabela_pais_full = pd.crosstab(df['Q1_agrupado'], df['Perfil_GB'], margins=True, margins_name='Total')
    tabela_pais_full.to_excel(writer, sheet_name='Paises_Contagem')
    
    tabela_q6 = pd.crosstab(df['Q6_desc'], df['Perfil_GB'], margins=True, margins_name='Total')
    tabela_q6.to_excel(writer, sheet_name='Instituicao_Q6')
    
    tabela_q39 = pd.crosstab(df['Q39_desc'], df['Perfil_GB'], margins=True, margins_name='Total')
    tabela_q39.to_excel(writer, sheet_name='Status_Economico_Q39')
    
    tabela_q37 = pd.crosstab(df['Q37_desc'], df['Perfil_GB'], margins=True, margins_name='Total')
    tabela_q37.to_excel(writer, sheet_name='Bolsa_Auxilio_Q37')
    
    df_fi = pd.DataFrame({
        'Característica': top_features,
        'Importância_Relativa': top_values,
        'Importância_Percentual': [f"{v*100:.2f}%" for v in top_values]
    })
    df_fi.to_excel(writer, sheet_name='Feature_Importance', index=False)
    
    rep_dict = classification_report(y_test, y_pred, output_dict=True)
    df_rep = pd.DataFrame(rep_dict).T
    df_rep.to_excel(writer, sheet_name='Metricas_Modelo_GB')

# Relatório Word
doc = Document()
for section in doc.sections:
    section.top_margin = Inches(1.0)
    section.bottom_margin = Inches(1.0)
    section.left_margin = Inches(1.0)
    section.right_margin = Inches(1.0)

title = doc.add_heading(level=0)
run_title = title.add_run("Identificação de Perfis de Utilização do ChatGPT via Gradient Boosting e Caracterização Sociodemográfica")
run_title.font.size = Pt(18)
run_title.font.bold = True
run_title.font.color.rgb = RGBColor(26, 54, 93)

p_sub = doc.add_paragraph()
r_sub = p_sub.add_run("Relatório Técnico-Científico para Trabalho de Conclusão de Curso (TCC)")
r_sub.font.size = Pt(12)
r_sub.font.italic = True
r_sub.font.color.rgb = RGBColor(100, 100, 100)

doc.add_paragraph("―" * 55)

doc.add_heading("1. Resumo Executivo e Escolha Metodológica", level=1)
doc.add_paragraph(
    "Este estudo realizou a segmentação e caracterização de perfis de utilização do ChatGPT entre estudantes "
    "do ensino superior a partir dos microdados do levantamento internacional Global ChatGPT Student Survey. "
    "A criação das classes de usuários foi conduzida integralmente pelo algoritmo Gradient Boosting. "
    f"O número de perfis não foi fixado: o método comparou {', '.join(map(str, K_CANDIDATOS[:-1]))} e {K_CANDIDATOS[-1]} perfis e escolheu "
    f"{K_CLUSTERS} pela maior silhueta. A estabilidade entre duas execuções independentes foi ARI = {ESTABILIDADE:.2f}.".replace("ARI = 0.", "ARI = 0,")
)

doc.add_heading("2. Metodologia: Segmentação pelo Gradient Boosting", level=1)
doc.add_paragraph(
    f"O Gradient Boosting ({GB_ARVORES} árvores de profundidade {GB_PROFUNDIDADE}, cada uma treinada com "
    f"{GB_SUBAMOSTRA:.0%} dos dados) foi treinado para distinguir as respostas reais da Q18 (Q18a a Q18l) de respostas "
    "sintéticas, obtidas embaralhando cada pergunta de forma independente. Para isso, o modelo precisa aprender os "
    "padrões reais de resposta. As folhas em que cada estudante cai nas árvores formam sua representação "
    f"(leaf embedding, reduzida a {SVD_COMPONENTES} dimensões por SVD), agrupada com K-means. As linhas foram colocadas "
    "em uma ordem canônica antes do treino, de modo que o resultado não depende da ordem da planilha. "
    f"Foram identificados {K_CLUSTERS} perfis:"
)

def br(v, casas=2): return f"{v:,.{casas}f}".replace(",", "X").replace(".", ",").replace("X", ".")

def descrever_perfil(p):
    r = df.loc[df['Perfil_GB'] == p, Q18_COLS].mean().rename(LABELS_Q18)
    top = r.nlargest(3)
    return (f"média geral {br(r.mean())} na escala de 1 a 5; tarefas mais frequentes: "
            + ", ".join(f"{t.lower()} ({br(v)})" for t, v in top.items()) + ".")

bullets = [(f"{p} ({br((df['Perfil_GB'] == p).mean() * 100, 1)}% da amostra, n = {br((df['Perfil_GB'] == p).sum(), 0)}): ",
            descrever_perfil(p)) for p in ordem_perfis]
for b_title, b_text in bullets:
    bp = doc.add_paragraph(style='List Bullet')
    r_bt = bp.add_run(b_title)
    r_bt.font.bold = True
    bp.add_run(b_text)

if os.path.exists(grafico_1_path):
    doc.add_paragraph()
    doc.add_picture(grafico_1_path, width=Inches(6.2))
    p_leg = doc.add_paragraph()
    p_leg.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_leg = p_leg.add_run(f"Figura 1: Perfil de utilização média das ferramentas nas {K_CLUSTERS} classes formadas pelo Gradient Boosting.")
    r_leg.font.size = Pt(9.5)
    r_leg.font.italic = True

doc.add_heading("3. Caracterização Sociodemográfica e Econômica", level=1)
doc.add_paragraph(
    "Para cada cluster, analisou-se a distribuição de países (com corte N >= 15), recursos econômicos e tipo de instituição:"
)

if os.path.exists(grafico_2_path):
    doc.add_picture(grafico_2_path, width=Inches(6.2))
    p_leg = doc.add_paragraph()
    p_leg.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_leg = p_leg.add_run("Figura 2: Proporção dos perfis de uso do ChatGPT entre os principais países com N >= 15 respondentes.")
    r_leg.font.size = Pt(9.5)
    r_leg.font.italic = True

if os.path.exists(grafico_4_path):
    doc.add_picture(grafico_4_path, width=Inches(6.2))
    p_leg = doc.add_paragraph()
    p_leg.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_leg = p_leg.add_run("Figura 3: Distribuição dos perfis de uso conforme o status socioeconômico autodeclarado do aluno.")
    r_leg.font.size = Pt(9.5)
    r_leg.font.italic = True

if os.path.exists(grafico_3_path):
    doc.add_picture(grafico_3_path, width=Inches(6.2))
    p_leg = doc.add_paragraph()
    p_leg.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_leg = p_leg.add_run("Figura 4: Comparativo da adesão entre universidades públicas e privadas.")
    r_leg.font.size = Pt(9.5)
    r_leg.font.italic = True

if os.path.exists(grafico_5_path):
    doc.add_picture(grafico_5_path, width=Inches(6.2))
    p_leg = doc.add_paragraph()
    p_leg.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_leg = p_leg.add_run("Figura 5: Relação entre faixa etária do estudante e perfil de uso do ChatGPT.")
    r_leg.font.size = Pt(9.5)
    r_leg.font.italic = True

doc.add_heading("4. Poder Preditivo e Importância dos Fatores Sociodemográficos", level=1)
doc.add_paragraph(
    f"O modelo de classificação obteve acurácia global de {br(acc_global * 100, 1)}% "
    f"(acaso: {br(100 / K_CLUSTERS, 1)}% com classes equilibradas). As características mais importantes foram "
    + ", ".join(f"{n} ({br(v * 100, 1)}%)" for n, v in zip(top_features[:3], top_values[:3])) + "."
)

if os.path.exists(grafico_7_path):
    doc.add_picture(grafico_7_path, width=Inches(6.2))
    p_leg = doc.add_paragraph()
    p_leg.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_leg = p_leg.add_run("Figura 6: Ranking das 15 características sociodemográficas mais importantes no Gradient Boosting.")
    r_leg.font.size = Pt(9.5)
    r_leg.font.italic = True

if os.path.exists(grafico_6_path):
    doc.add_picture(grafico_6_path, width=Inches(6.2))
    p_leg = doc.add_paragraph()
    p_leg.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r_leg = p_leg.add_run("Figura 7: Matriz de Confusão do modelo preditivo Gradient Boosting sobre os perfis de uso.")
    r_leg.font.size = Pt(9.5)
    r_leg.font.italic = True

DOCX_OUTPUT = os.path.join(BASE_DIR, "relatorio_tcc_gradient_boosting.docx")
doc.save(DOCX_OUTPUT)

print("\n=======================================================")
print("PROCESSAMENTO FINALIZADO COM SUCESSO!")
print(f"Diretório: {BASE_DIR}")
print(f"Gráficos: {OUTPUT_GRAFICOS}")
print(f"Excel: {EXCEL_OUTPUT}")
print(f"Relatório Word: {DOCX_OUTPUT}")
print("=======================================================")
