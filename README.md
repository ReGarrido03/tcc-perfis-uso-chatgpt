# Perfis de uso do ChatGPT entre estudantes universitários

Trabalho de Conclusão de Curso da Faculdade de Computação e Informática (FCI) da Universidade Presbiteriana Mackenzie, São Paulo, 2026, com o título *Perfis de uso do ChatGPT entre estudantes universitários: uma comparação entre K-means, Gradient Boosting e Random Forest*. Autores: Nicolai Jeroshenko Ziminiani, Otto Martins Mota, Renan Garrido e Rodrigo Roveratti Guerrero. Orientador: Prof. Anderson Adaime de Borba.

## Sobre o trabalho

O trabalho usa a base Global ChatGPT Student Survey (2024–2025), com 22.963 respostas de estudantes de 155 países, para identificar perfis de uso do ChatGPT a partir da frequência de uso em doze tarefas acadêmicas e relacioná-los às características dos estudantes. Os perfis foram formados por três algoritmos de lógicas diferentes: o K-means e, sem rótulo, o Gradient Boosting e o Random Forest, que aprendem a separar os dados reais de uma cópia com as colunas embaralhadas (Shi e Horvath, 2006).

Os três algoritmos concordam nos extremos, o perfil de menor uso e o de super-usuários, e divergem nos perfis intermediários. O que mais distingue o super-usuário é o contexto do país e o comportamento tecnológico, como a versão paga e o uso de outras ferramentas de IA, e não a condição econômica do próprio estudante.

Na revisão pedida pela banca, a validação na base Iris mostrou que os três métodos reencontram grupos que de fato existem, e a comparação com uma base simulada sem grupos mostrou que os perfis recortam uma variação contínua da intensidade de uso, e não grupos naturais bem separados. Com os classificadores avaliados pelo mesmo protocolo, Gradient Boosting e Random Forest têm desempenho equivalente, e as conclusões se mantêm sem a amostra colombiana, cujo padrão de resposta é atípico.

## Estrutura do repositório

```
pre_tcc/                disciplina pré-TCC (2º semestre de 2025): proposta, pitch, pôster e exploração inicial
tcc1/                   TCC 1 (1º semestre de 2026): artigo, seções, gráficos e referências (PDFs de acesso aberto e links para os demais)
artigo/                 texto final do TCC (versão 18, revisada após a banca), em PDF e DOCX; a declaração de uso de IA (Anexo A) entra no PDF depois de assinada com o título novo
  versoes_anteriores/   versões anteriores do artigo, numeradas pela ordem em que foram criadas
dados/                  base do questionário (final_dataset.xlsx) e o questionário original
analises/
  kmeans/               scripts originais do K-means (PCA e painel de classificação) e figuras
  gradient_boosting/    pipeline do Gradient Boosting sem rótulo (versão 2, a do artigo), gráficos, perfil de cada estudante e relatório; a primeira versão fica em versao_1/
  random_forest/        pipeline do Random Forest sem rótulo e resultados das duas etapas
  comparacao/           une os perfis dos três algoritmos e gera mapas de calor, perfis × socioeconômico e regressões
  validacao_iris/       primeiro teste dos três métodos na base Iris, usado na apresentação
  revisao_pos_banca/    análises pedidas pela banca para a versão 18: validação na Iris do artigo, base simulada sem grupos, estabilidade, teste sem a amostra colombiana, classificadores com protocolo comum e figuras novas
  graficos_tcc2/        gráficos complementares
  intermediarias/       análises de agosto a outubro de 2026, anteriores à versão final (produtividade, Q18, perguntas extras, K-means consolidado, super-usuário e outras)
apresentacao/           slides da defesa (PPTX e PDF) e roteiro de fala, com a fala de cada apresentador
```

## Histórico do projeto

O repositório reúne o trabalho desde a disciplina pré-TCC, no segundo semestre de 2025, quando o tema era o impacto do uso do ChatGPT na autopercepção de produtividade acadêmica, passando pelo TCC 1, no primeiro semestre de 2026, até o TCC 2, em que o foco passou aos perfis de uso. As análises intermediárias do TCC 2 começam pela classificação da produtividade percebida e mostram o caminho até os perfis da versão final. Depois da defesa, em dezembro de 2026, a banca pediu, entre outras mudanças, uma seção sobre a validação na base Iris, a discussão sobre a existência de quatro perfis naturais, a investigação da amostra colombiana e a padronização dos classificadores; essas análises estão em `analises/revisao_pos_banca/`, e o artigo revisado é a versão 18, que também ganhou um título novo, mais fiel ao foco nos perfis de uso.

Os arquivos foram separados por fase pela data e pelo conteúdo, e cópias repetidas aparecem uma vez só, mesmo quando tinham nomes diferentes. Nos scripts das análises intermediárias, os caminhos de pastas pessoais foram trocados pela pasta do próprio script; para rodar um deles, copie `dados/final_dataset.xlsx` para a pasta do script.

## Como reproduzir

As análises foram feitas em Python 3 com scikit-learn. Os algoritmos usam semente aleatória fixa, então os resultados se repetem a cada execução. Instale as bibliotecas com o comando abaixo, a partir da pasta do repositório.

```bash
pip install -r requirements.txt
```

Cada algoritmo grava os resultados na própria pasta. O K-means lê a base direto da pasta `dados`. O Gradient Boosting e o Random Forest procuram o `final_dataset.xlsx` na pasta do script, então copie a base para lá antes de rodar (essas cópias ficam fora do Git pelo `.gitignore`).

```bash
# K-means: perfis oficiais e PCA; grava kmeans_perfil_por_aluno.xlsx na pasta do script
python analises/comparacao/kmeans_original/gerar_pca_com_exportacao.py

# Gradient Boosting sem rótulo
cp dados/final_dataset.xlsx analises/gradient_boosting/
python analises/gradient_boosting/pipeline_gradient_boosting.py

# Random Forest sem rótulo
cp dados/final_dataset.xlsx analises/random_forest/
python analises/random_forest/rf_perfis.py

# Comparação dos três algoritmos (detalhes em analises/comparacao/LEIA-ME.txt)
mkdir -p analises/comparacao/entradas
cp dados/final_dataset.xlsx \
   analises/gradient_boosting/dataset_com_perfis_gradient_boosting.csv \
   analises/random_forest/Resultados_RF_perfis/perfil_de_cada_estudante.xlsx \
   analises/comparacao/kmeans_original/kmeans_perfil_por_aluno.xlsx \
   analises/comparacao/entradas/
python analises/comparacao/rodar_tudo.py

# Teste dos três métodos na base Iris
python analises/validacao_iris/iris_test.py

# Análises pedidas pela banca (versão 18 do artigo; detalhes em analises/revisao_pos_banca/README.md)
python analises/revisao_pos_banca/codigo/rodar_tudo.py
```

As análises da revisão pós-banca leem a base com os perfis dos três algoritmos que já está em `analises/comparacao/resultados/`, então não é preciso copiar nada antes de rodá-las.

O Random Forest compara os estudantes par a par, por isso forma os perfis numa amostra aleatória de 3.000 estudantes e depois os estende a toda a base com um segundo Random Forest. O K-means e o Gradient Boosting usam os 19.179 estudantes que responderam às doze tarefas.

## Dados

A base é pública e está no Mendeley Data sob a licença CC BY 4.0, que permite redistribuí-la com atribuição: ARISTOVNIK, A.; RAVŠELJ, D.; KERŽIČ, D.; TOMAŽEVIČ, N.; UMEK, L.; BREZOVAR, N. et al. *Higher Education Students' Evolving Perceptions of ChatGPT: Global Survey Data from the Academic Year 2024–2025*. Mendeley Data, v. 1, 2025. DOI: [10.17632/nv2343nwsb.1](https://doi.org/10.17632/nv2343nwsb.1).

Nesta cópia, um endereço de e-mail que um respondente digitou no campo da instituição (Q5) foi substituído por "[e-mail removido]", também nas outras cópias e derivações da base que estão no repositório. O restante é idêntico ao original, e essa coluna não entra em nenhuma análise.

## Uso de inteligência artificial

O uso de ferramentas de inteligência artificial generativa no trabalho está declarado no Anexo A do artigo. Como o título mudou na versão 18, a declaração está sendo refeita para ser assinada de novo; até lá, a declaração anterior, com o título antigo, está no PDF da versão 17, em `artigo/versoes_anteriores/14_TCC2_v17.pdf`.

## Como citar

ZIMINIANI, N. J.; MOTA, O. M.; GARRIDO, R.; GUERRERO, R. R. *Perfis de uso do ChatGPT entre estudantes universitários*: uma comparação entre K-means, Gradient Boosting e Random Forest. 2026. Trabalho de Conclusão de Curso – Faculdade de Computação e Informática, Universidade Presbiteriana Mackenzie, São Paulo, 2026.
