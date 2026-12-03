# Revisão pós-banca (versão 18 do artigo)

Esta pasta reúne as análises feitas depois da defesa do TCC2, em dezembro de 2026, para atender aos comentários da banca. Os resultados entram na versão 18 do artigo.

## O que a banca pediu e onde está

| Pedido da banca | O que foi feito | Script | Resultado | No artigo |
|---|---|---|---|---|
| Incluir uma seção sobre a validação na base Iris | Os três algoritmos aplicados à Iris, com o ARI entre os grupos e as espécies em 20 sementes | `01_validacao_iris.py` | `resultados/validacao_iris.json` | 3.6 e 4.5.1 |
| Discutir se existem quatro perfis naturais ou se os algoritmos recortam um contínuo | Comparação com uma base simulada sem grupos e estabilidade do Gradient Boosting em cinco execuções | `02_modelo_nulo_estabilidade.py` | `resultados/modelo_nulo_estabilidade.json` | 3.6, 4.5.2 e Figura 6 |
| Aprofundar a investigação da amostra colombiana e testar a retirada | Perfis refeitos sem os 249 estudantes da Colômbia e análise socioeconômica repetida sem eles | `03`, `04` e `05` | `resultados/sensibilidade_colombia.json` e `resultados/socioeconomico_sem_colombia/` | 3.6 e 4.5.3 |
| Padronizar os experimentos de classificação | Gradient Boosting e Random Forest com as mesmas variáveis, partições, validação cruzada e métricas | `06_classificadores_protocolo_comum.py` | `resultados/classificadores_protocolo_comum.json` | 3.7.2, 4.6.6 e Figura 10 |
| Fluxograma no início da metodologia e gráficos maiores | Fluxograma das etapas e figuras novas na largura total da página | `07_figuras_novas.py` | `figuras/` | Figuras 1, 6 e 10 |

A adaptação do Random Forest e do Gradient Boosting ao agrupamento, que a banca pediu para detalhar, está explicada na seção 3.5 do artigo e implementada em `codigo/pipelines.py`.

## Como rodar

Requisitos: Python 3.10 ou mais recente e as bibliotecas abaixo.

```
pip install pandas numpy scipy scikit-learn matplotlib openpyxl
```

Para rodar tudo na ordem (cerca de 7 minutos), a partir da pasta do repositório:

```
python analises/revisao_pos_banca/codigo/rodar_tudo.py
```

Cada script também roda sozinho, e o `rodar_tudo.py` aceita os números das etapas (por exemplo, `python rodar_tudo.py 01 07`). Os scripts encontram sozinhos, dentro do repositório, a base com os perfis dos três algoritmos (`dataset_com_perfis_KM_GB_RF.csv`) e o `socioeconomico.py` do grupo. Para usar outro arquivo, passe o caminho com `--base`.

## Arquivos

| Arquivo | O que faz |
|---|---|
| `codigo/pipelines.py` | Os três algoritmos como funções, com os mesmos parâmetros dos scripts do grupo, e a geração da base simulada sem grupos |
| `codigo/config.py` | Caminhos das pastas e busca dos arquivos de entrada |
| `codigo/01_validacao_iris.py` | Validação na base Iris |
| `codigo/02_modelo_nulo_estabilidade.py` | Silhueta na base real e na simulada, estabilidade em cinco execuções, com e sem a Colômbia |
| `codigo/03_sensibilidade_colombia.py` | Perfis dos três algoritmos com e sem a Colômbia; confere que a versão completa reproduz os perfis originais (ARI de 1,000 no K-means e no Random Forest e de 0,996 no Gradient Boosting) |
| `codigo/04_base_sem_colombia.py` | Base sem a Colômbia com os perfis refeitos e os mesmos nomes de perfil |
| `codigo/05_socioeconomico_sem_colombia.py` | Roda o `socioeconomico.py` do grupo na base sem a Colômbia |
| `codigo/06_classificadores_protocolo_comum.py` | Classificadores com protocolo comum e importância de cada questão |
| `codigo/07_figuras_novas.py` | Figuras 1, 6 e 10 do artigo |
| `codigo/rodar_tudo.py` | Roda as etapas na ordem |

Os scripts 03 e 04 também geram `resultados/rotulos/` e `resultados/base_sem_colombia.csv`, que ficam fora do repositório (pelo `.gitignore`) porque são refeitos em um minuto.

## Como o Random Forest e o Gradient Boosting viram agrupamento

Os dois são métodos supervisionados, e foram adaptados pelo procedimento de Shi e Horvath (2006). Primeiro, cria-se uma cópia sintética da base embaralhando cada coluna separadamente, o que mantém a distribuição de cada tarefa mas desfaz a relação entre elas. Depois, o classificador aprende a separar os estudantes reais da cópia, e para isso usa justamente os padrões de resposta que existem nos dados reais. Por fim, os estudantes que caem nas mesmas folhas das árvores são considerados parecidos e formam os perfis. No Random Forest, a proximidade é a fração das 500 árvores em que dois estudantes caem na mesma folha, calculada em uma amostra de 3.000 estudantes, agrupada pelo agrupamento espectral e estendida aos demais por um segundo Random Forest. No Gradient Boosting, as folhas das 200 árvores viram variáveis indicadoras, reduzidas a 10 dimensões, e o K-means forma os grupos.

## Principais resultados

Na base Iris, os três algoritmos reencontraram as espécies: o ARI médio foi de 0,62 no K-means, 0,73 no Gradient Boosting e 0,72 no Random Forest, em 20 sementes.

Na comparação com a base simulada sem grupos, a silhueta do K-means com quatro perfis é praticamente igual (0,138 contra 0,136), ou seja, os perfis recortam uma variação contínua de intensidade de uso. No Gradient Boosting, os quatro perfis são um pouco mais separados (0,221 contra 0,192) e bem mais estáveis (ARI de 0,77 contra 0,52). Em cinco execuções, três e quatro perfis têm a mesma estabilidade (0,77), e sem a Colômbia as duas soluções também empatam (0,81).

A amostra colombiana tem um padrão de resposta atípico, e as conclusões se mantêm sem ela.

Com o protocolo comum, os classificadores ficam entre 0,343 e 0,365 de acurácia balanceada no teste, contra 0,25 ao acaso, e a diferença entre Gradient Boosting e Random Forest é de no máximo 0,007.

## Versões usadas

Python 3.13, scikit-learn 1.9.1, numpy 2.5.3, pandas 3.0.5, scipy 1.18.1 e matplotlib 3.11.2. Com outras versões, os números podem variar na terceira casa decimal.
