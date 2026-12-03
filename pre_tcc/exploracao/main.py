import pandas as pd
import re
from pypdf import PdfReader
import os

def extract_mapping(pdf_path):
    print(f"Lendo e extraindo mapeamento do arquivo: {pdf_path}...")
    try:
        reader = PdfReader(pdf_path)
        text = ""
        for page in reader.pages:
            text += page.extract_text() + "\n"
            
        mapping = {}
        # Encontra as perguntas na estrutura "Q1 - ...", "Q18a ...", etc.
        matches = re.finditer(r'(?m)^(Q\d+[a-z]?)\s*(?:-\s*(email\s*-\s*)?)?(.*)', text)
        for match in matches:
            q_code = match.group(1)
            q_desc = match.group(3).strip()
            if q_code not in mapping:
                mapping[q_code] = q_desc
        return mapping
    except Exception as e:
        print(f"Aviso: Não foi possível ler o PDF ({e}).")
        return {}


# Mapeamentos manuais baseados no PDF (já que as alternativas no PDF não seguem uma estrutura tão simples de regex)
MAPEAMENTOS_RESPOSTAS = {
    'Q2': {
        1.0: "Male",
        2.0: "Female",
        3.0: "Other",
        4.0: "Prefer not to say"
    },
    'Q8': {
        1.0: "Undergraduate (1st level)",
        2.0: "Postgraduate (2nd level)",
        3.0: "Doctoral degree (3rd level)"
    },
    'Q14': {
        1.0: "Free version",
        2.0: "With a subscription",
        3.0: "Both"
    },
    'Q16': {
        1.0: "Very bad",
        2.0: "Bad",
        3.0: "Neutral",
        4.0: "Good",
        5.0: "Very good"
    }
}


def analisar_base_dados(caminho_arquivo, pdf_path):
    print(f"\nIniciando a análise da base de dados: {caminho_arquivo}...")
    
    # Extrai o mapeamento das colunas
    mapeamento = extract_mapping(pdf_path)
    
    try:
        df = pd.read_excel(caminho_arquivo)
    except Exception as e:
        print(f"Ocorreu um erro ao ler o arquivo Excel: {e}")
        return

    print("\n" + "="*80)
    print("RESUMO DA BASE DE DADOS")
    print("="*80)

    num_linhas = df.shape[0]
    num_colunas = df.shape[1]
    print(f"Total de Linhas: {num_linhas}")
    print(f"Total de Colunas: {num_colunas}")
    print(f"Quantidade de colunas mapeadas no PDF: {len(mapeamento)}\n")

    # Mapeando os nomes completos das colunas para facilitar o entendimento
    novas_colunas = []
    # Mapeamento original para ajudar na hora do plot
    colunas_originais_para_novas = {}
    
    for col in df.columns:
        if col in mapeamento:
            novo_nome = f"{col} - {mapeamento[col][:55]}" # Limita a 55 caracteres pra não quebrar a tela
            if len(mapeamento[col]) > 55:
                novo_nome += "..."
            novas_colunas.append(novo_nome)
            colunas_originais_para_novas[col] = novo_nome
        else:
            novas_colunas.append(col)
            colunas_originais_para_novas[col] = col
            
    # Atualiza as colunas do DataFrame
    df.columns = novas_colunas

    print("-" * 80)
    print("NOME E TIPO DAS COLUNAS (COM MAPEAMENTO DO PDF)")
    print("-" * 80)

    info_colunas = pd.DataFrame({
        "Nome da Coluna (Descritivo)": df.columns,
        "Tipo de Dado": df.dtypes.astype(str).values
    })
    
    # Formatação alinhada
    for _, row in info_colunas.iterrows():
        print(f"{row['Nome da Coluna (Descritivo)']:<70} | {row['Tipo de Dado']}")


def create_correlation_sheet(input_excel_path, output_excel_path=None):
    print(f"\nGerando planilha de correlação completa a partir de: {input_excel_path}")
    try:
        all_sheets = pd.read_excel(input_excel_path, sheet_name=None)
    except Exception as e:
        print(f"Erro ao ler o arquivo Excel para gerar correlações: {e}")
        return

    # Use a primeira aba de dados como base para cálculo
    first_sheet_name = next(iter(all_sheets))
    df = all_sheets[first_sheet_name]

    # Converte todas as colunas possíveis para numérico
    numeric_df = df.apply(pd.to_numeric, errors='coerce')
    correlation_matrix = numeric_df.corr(method='pearson')

    if correlation_matrix.empty:
        print("Nenhuma coluna numérica válida encontrada para calcular correlação.")
        return

    correlation_pairs = []
    cols = correlation_matrix.columns.tolist()
    for i, col1 in enumerate(cols):
        for col2 in cols[i + 1:]:
            correlation_pairs.append({
                'Par de Colunas': f"{col1} x {col2}",
                'Correlação': correlation_matrix.at[col1, col2]
            })

    correlation_df = pd.DataFrame(correlation_pairs)
    correlation_df['Correlação'] = correlation_df['Correlação'].round(6)
    correlation_df = correlation_df.sort_values(by='Correlação', key=lambda x: x.abs(), ascending=False).reset_index(drop=True)

    if output_excel_path is None:
        base, ext = os.path.splitext(input_excel_path)
        output_excel_path = f"{base} - com correlacoes{ext}"

    try:
        with pd.ExcelWriter(output_excel_path, engine='openpyxl') as writer:
            for sheet_name, sheet_df in all_sheets.items():
                sheet_df.to_excel(writer, sheet_name=sheet_name, index=False)
            correlation_df.to_excel(writer, sheet_name='Correlação Total', index=False)
        print(f"Arquivo salvo com nova aba de correlação: {output_excel_path}")
    except Exception as e:
        print(f"Erro ao salvar o arquivo Excel com a aba de correlação: {e}")


if __name__ == "__main__":
    arquivo_excel = "final dataset.xlsx"
    arquivo_pdf = "questionnaire.pdf"
    analisar_base_dados(arquivo_excel, arquivo_pdf)
    create_correlation_sheet(arquivo_excel)
