import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# 1. Carregar os dados
# O arquivo 'final dataset.xlsx' contém as respostas brutas do questionário acadêmico.
df = pd.read_excel('final dataset.xlsx')

# Limpeza de Idade (Q3)
# Lógica: Transforma respostas de texto em números e filtra valores inconsistentes.
def clean_numeric(val):
    if pd.isna(val): return np.nan
    nums = ''.join(filter(str.isdigit, str(val)))
    return int(nums) if nums else np.nan

df['Q3_age'] = df['Q3'].apply(clean_numeric)
df_idade_filtrada = df[(df['Q3_age'] >= 0) & (df['Q3_age'] <= 100)].copy()

# Configurações globais de estilo
sns.set_theme(style="whitegrid")
paleta_consistente = 'RdYlGn' # Escala semafórica (Vermelho-Amarelo-Verde) para percepção de impacto.

def criar_grafico(coluna, titulo, arquivo, mapeamento=None, ordem=None, paleta='viridis', histograma=False):
    plt.figure(figsize=(10, 6))
    
    if histograma:
        # LÓGICA: Histogramas são usados para variáveis contínuas (Idade).
        # Permite visualizar a concentração da amostra (ex: público majoritariamente jovem).
        sns.histplot(df_idade_filtrada[coluna], bins=50, kde=True, color='skyblue')
        plt.ylabel('Frequência (Contagem Absoluta)')
        plt.xlabel('Idade (anos)')
        plt.xlim(0, 100)
    else:
        # LÓGICA: Gráficos de barras para variáveis categóricas.
        # Facilitam a comparação percentual entre diferentes grupos de resposta.
        dados = df[coluna].map(mapeamento) if mapeamento else df[coluna]
        counts = dados.value_counts(normalize=True) * 100
        if ordem:
            counts = counts.reindex(ordem).fillna(0)
        
        sns.barplot(x=counts.index, y=counts.values, palette=paleta, hue=counts.index)
        plt.ylabel('Porcentagem (%)')
        plt.xticks(rotation=45)
        
        for i, v in enumerate(counts.values):
            plt.text(i, v + 0.5, f'{v:.1f}%', ha='center', fontweight='bold')

    plt.title(titulo, fontsize=14, pad=15)
    plt.tight_layout()
    plt.savefig(arquivo)
    plt.close()

# Mapeamentos (Dicionário de Dados)
q10_map = {1: 'Arts & Humanities', 2: 'Social Sciences', 3: 'Applied Sciences', 4: 'Natural Sciences'}
q15_map = {1: 'Rarely', 2: 'Occasionally', 3: 'Moderately', 4: 'Considerably', 5: 'Extensively'}
likert_map = {1: 'Str. Disagree', 2: 'Disagree', 3: 'Neutral', 4: 'Agree', 5: 'Str. Agree'}

q15_order = ['Rarely', 'Occasionally', 'Moderately', 'Considerably', 'Extensively']
likert_order = ['Str. Disagree', 'Disagree', 'Neutral', 'Agree', 'Str. Agree']

# --- Execução com Documentação das Questões ---

# GRÁFICO 1: Questão Q3 (Idade)
# LÓGICA: Caracterização demográfica. Essencial para verificar se a amostra representa 
# o público universitário pretendido (geralmente entre 18 e 30 anos).
criar_grafico('Q3_age', 'Distribuição de Idade (0 a 100 anos)', '1_idade.png', histograma=True)

# GRÁFICO 2: Questão Q10 (Área de Estudo)
# LÓGICA: Contextualização acadêmica. Permite entender se o uso de IA é um fenômeno 
# isolado de áreas tecnológicas ou se permeia as ciências humanas e sociais.
criar_grafico('Q10', 'Área de Estudo', '2_area.png', mapeamento=q10_map)

# GRÁFICO 3: Questão Q15 (Frequência de Uso)
# LÓGICA: Intensidade de adoção. Define o quão "presente" a ferramenta está na rotina. 
# Escala RdYlGn ajuda a destacar quem usa "Extensivamente" (Verde).
criar_grafico('Q15', 'Frequência de Uso do ChatGPT', '3_frequencia.png', mapeamento=q15_map, ordem=q15_order, paleta=paleta_consistente)

# GRÁFICO 4: Questão Q26e (Eficiência com IA)
# LÓGICA: Produtividade percebida. Foca no benefício quantitativo (fazer mais rápido). 
# A escala Likert mede o grau de satisfação do aluno com a ferramenta.
criar_grafico('Q26e', 'Aumento de Eficiência com IA', '4_eficiencia.png', mapeamento=likert_map, ordem=likert_order, paleta=paleta_consistente)

# GRÁFICO 5: Questão Q26j (Qualidade das Entregas)
# LÓGICA: Valor acadêmico. Verifica se o uso da IA se traduz em trabalhos melhores (qualitativo) 
# ou se é apenas um recurso de automação sem ganho técnico.
criar_grafico('Q26j', 'Melhoria na Qualidade das Entregas', '5_qualidade.png', mapeamento=likert_map, ordem=likert_order, paleta=paleta_consistente)


########################################################################################################################################

# Mapeamentos e Ordens Conforme Dicionário de Dados
# Q10 (Área de Estudo): Utilizada para segmentar a amostra e permitir a análise comparativa entre domínios acadêmicos.
q10_map = {1: 'Arts & Humanities', 2: 'Social Sciences', 3: 'Applied Sciences', 4: 'Natural Sciences'}

# Escala Likert: Mapeamento de valores numéricos para rótulos textuais, garantindo legibilidade nos eixos.
likert_map = {1: 'Str. Disagree', 2: 'Disagree', 3: 'Neutral', 4: 'Agree', 5: 'Str. Agree'}
likert_order = ['Str. Disagree', 'Disagree', 'Neutral', 'Agree', 'Str. Agree']

# Identificação das Variáveis de Impacto Percebido
# Q26e: "ChatGPT increases my efficiency" (Aumento de Eficiência).
# Q26j: "ChatGPT improved the quality of my work" (Melhoria na Qualidade).
# LÓGICA: Selecionamos estas duas variáveis para contrapor o ganho de velocidade (eficiência) 
# ao ganho de profundidade/técnica (qualidade), observando se andam juntos em cada área.
questoes_impacto = {
    'Q26e': 'Aumento de Eficiência',
    'Q26j': 'Melhoria na Qualidade'
}

# 2. Processamento e Segmentação
# Criar coluna auxiliar para transformar códigos numéricos em nomes de áreas legíveis nos títulos.
df['Area_Nome'] = df['Q10'].map(q10_map)
# Ordenar áreas para garantir que a numeração seja consistente
areas = sorted(df['Area_Nome'].dropna().unique())

# Configuração de estilo Seaborn para padronização acadêmica (fundo branco com linhas de grade).
sns.set_theme(style="whitegrid")

# 3. Geração de Gráficos Segmentados por Área (Q10)
for i, area in enumerate(areas, start=6):
    # Filtrar o dataset para a área específica do loop atual.
    df_area = df[df['Area_Nome'] == area].copy()
    
    # Preparar dados para o formato "long" (exigido pelo Seaborn barplot).
    plot_data = []
    for cod, nome_exibicao in questoes_impacto.items():
        # LÓGICA: O uso de normalize=True (porcentagem) é crucial, pois as áreas possuem 
        # números diferentes de respondentes. Assim, a comparação visual é estatisticamente justa.
        counts = df_area[cod].map(likert_map).value_counts(normalize=True) * 100
        counts = counts.reindex(likert_order).fillna(0)
        for label, pct in counts.items():
            plot_data.append({'Questão': nome_exibicao, 'Resposta': label, 'Porcentagem': pct})
    
    df_plot = pd.DataFrame(plot_data)
    
    # Plotagem
    plt.figure(figsize=(10, 6))
    
    # LÓGICA: Barras agrupadas (hue='Questão') permitem comparar diretamente os dois indicadores 
    # de impacto (Eficiência vs Qualidade) dentro do mesmo nível de concordância.
    sns.barplot(data=df_plot, x='Resposta', y='Porcentagem', hue='Questão', palette='viridis')
    
    plt.title(f'Impacto do ChatGPT: {area}', fontsize=14, pad=15)
    plt.ylabel('Porcentagem (%)')
    plt.xlabel('Nível de Concordância')
    
    # LÓGICA: Definir ylim fixo (0-70) permite que o leitor compare a magnitude entre 
    # diferentes áreas apenas batendo o olho nos gráficos, sem ser enganado por escalas automáticas.
    plt.ylim(0, 70) 
    plt.legend(title='Indicador de Impacto')
    
    # Adicionar rótulos numéricos sobre as barras para precisão na leitura dos dados.
    for p in plt.gca().patches:
        height = p.get_height()
        if height > 0:
            plt.gca().annotate(f'{height:.1f}%', 
                                (p.get_x() + p.get_width() / 2., height), 
                                ha='center', va='center', 
                                xytext=(0, 9), 
                                textcoords='offset points',
                                fontsize=9, fontweight='bold')

    plt.tight_layout()
    
    # Lógica de salvamento com prefixo numérico (6 a 9)
    # Substituímos espaços e '&' para manter compatibilidade com nomes de arquivos no LaTeX
    area_slug = area.replace(' & ', '_').replace(' ', '_')
    nome_arquivo = f"{i}_impacto_{area_slug}.png"
    
    plt.savefig(nome_arquivo)
    plt.close()

print(f"Gráficos de impacto gerados para as áreas: {', '.join(areas)}")


########################################################################################################################################


# Mapeamentos
q15_map = {1: 'Rarely', 2: 'Occasionally', 3: 'Moderately', 4: 'Considerably', 5: 'Extensively'}
likert_map = {1: 'Str. Disagree', 2: 'Disagree', 3: 'Neutral', 4: 'Agree', 5: 'Str. Agree'}
q15_order = ['Rarely', 'Occasionally', 'Moderately', 'Considerably', 'Extensively']
likert_order = ['Str. Disagree', 'Disagree', 'Neutral', 'Agree', 'Str. Agree']

# Configuração de Estilo
sns.set_theme(style="whitegrid")

# --- GRÁFICO 1: Frequência vs. Eficiência (Risco de Dependência) ---
# QUESTÕES UTILIZADAS:
# Q15: "How frequently do you use ChatGPT for academic purposes?" (Frequência de Uso)
# Q26e: "ChatGPT increases my efficiency" (Percepção de Eficiência)
# LÓGICA: O cruzamento identifica se usuários intensos (Extensively) também são os que mais 
# sentem ganho de eficiência, o que pode indicar um risco de dependência operacional.

plt.figure(figsize=(10, 6))
ct1 = pd.crosstab(df['Q15'].map(q15_map), df['Q26e'].map(likert_map), normalize='index') * 100
ct1 = ct1.reindex(index=q15_order, columns=likert_order).fillna(0)

sns.heatmap(ct1, annot=True, cmap='Greens', fmt='.1f')
plt.title('Frequência de Uso vs. Percepção de Eficiência\n(Relationship between usage and efficiency gains)', fontsize=13)
plt.ylabel('Frequency of Use (Q15)')
plt.xlabel('ChatGPT increases my efficiency (Q26e)')
plt.tight_layout()
plt.savefig('10_dependencia.png')
plt.show()


# --- GRÁFICO 2: Confiança (Risco de Alucinação/Informação Falsa) ---
# QUESTÃO UTILIZADA:
# Q26b: "I trust the information provided by ChatGPT" (Confiança nas Informações)
# LÓGICA: Medir o nível de confiança é essencial para entender o risco de o aluno aceitar 
# respostas da IA sem verificação crítica (alucinações).

plt.figure(figsize=(10, 6))
confianca_counts = df['Q26b'].map(likert_map).value_counts(normalize=True) * 100
confianca_counts = confianca_counts.reindex(likert_order).fillna(0)
colors = sns.color_palette('RdYlGn', n_colors=5)

confianca_counts.plot(kind='barh', color=colors)
plt.title('Nível de Confiança nas Informações do ChatGPT\n(Trust in AI-generated information)', fontsize=13)
plt.xlabel('Percentage of Responses (%)')
plt.ylabel('Trust Level (Q26b)')
plt.xlim(0, 70)
plt.tight_layout()
plt.savefig('11_confianca.png')
plt.show()


# --- GRÁFICO 3: Intensidade por Área (Risco de Desigualdade/Viés por Domínio) ---
# QUESTÕES UTILIZADAS:
# Q10: "What is your area of study?" (Área Acadêmica)
# Q15: "How frequently do you use ChatGPT..." (Intensidade de Uso)
# LÓGICA: Avalia se certas áreas estão "expostas" ao uso da IA mais do que outras, 
# indicando onde as diretrizes éticas e de riscos são mais urgentes.

plt.figure(figsize=(12, 6))
q10_map = {1: 'Arts & Humanities', 2: 'Social Sciences', 3: 'Applied Sciences', 4: 'Natural Sciences'}
df['Area_Acad'] = df['Q10'].map(q10_map)
freq_media_area = df.groupby('Area_Acad')['Q15'].mean().sort_values()

bars = plt.bar(freq_media_area.index, freq_media_area.values, color=sns.color_palette('viridis', len(freq_media_area)))
plt.axhline(df['Q15'].mean(), color='red', linestyle='--', label=f'Overall Average: {df["Q15"].mean():.2f}')

plt.title('Intensidade de Uso do ChatGPT por Área Acadêmica\n(Usage intensity across fields)', fontsize=13)
plt.ylabel('Frequency of Use (Mean Scale)')
plt.xlabel('Field of Study (Q10)')
plt.ylim(1, 5)
plt.yticks([1, 2, 3, 4, 5], ['1 (Rarely)', '2 (Occasionally)', '3 (Moderately)', '4 (Considerably)', '5 (Extensively)'])
plt.legend()
plt.tight_layout()
plt.savefig('12_freq_areas.png')
plt.show()