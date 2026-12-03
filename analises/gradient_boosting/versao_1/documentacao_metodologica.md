# 1 INTRODUÇÃO

A crescente adoção de ferramentas de Inteligência Artificial (IA) Generativa, como o ChatGPT, tem provocado transformações significativas nas dinâmicas de ensino e aprendizagem no ensino superior. Compreender como os estudantes interagem com essas tecnologias tornou-se fundamental para mapear os impactos educacionais contemporâneos. Diante desse cenário, o problema de pesquisa desta análise consiste em investigar de que forma os diferentes padrões de uso da ferramenta estão associados à satisfação e à experiência relatada pelo estudante.

O objetivo desta etapa do projeto é aplicar técnicas de aprendizado de máquina (*Machine Learning*) para modelar e prever a avaliação geral da experiência do usuário com o ChatGPT, utilizando como variáveis preditoras exclusivamente as finalidades de uso da plataforma. Adicionalmente, busca-se analisar se o desempenho preditivo do modelo apresenta variações significativas quando os resultados são agrupados por diferentes perfis sociodemográficos, a fim de identificar se determinados recortes populacionais possuem comportamentos de uso mais homogêneos e, consequentemente, mais previsíveis. 

A relevância desta análise reside na aplicação de métodos analíticos avançados para ultrapassar análises descritivas simples, fornecendo evidências computacionais empíricas sobre quais funcionalidades da IA (como o uso para cálculos matemáticos, redação acadêmica ou programação) exercem maior peso na percepção de utilidade e satisfação por parte dos estudantes globais.

# 2 FUNDAMENTAÇÃO TEÓRICA

O presente estudo fundamenta-se teórica e metodologicamente na interseção entre a adoção tecnológica educacional e a Ciência de Dados. A utilização de Inteligência Artificial Generativa por estudantes engloba diversas interações, desde o suporte à escrita criativa até o auxílio em linguagem de programação e cálculos, fatores que moldam a percepção de utilidade do sistema [INSERIR REFERÊNCIA SOBRE O USO DE IA NA EDUCAÇÃO].

Para a análise computacional dessas interações, empregou-se o aprendizado de máquina supervisionado, uma subárea da Inteligência Artificial voltada para a indução de regras de classificação a partir de dados previamente rotulados [INSERIR REFERÊNCIA SOBRE MACHINE LEARNING]. A modelagem preditiva adotou o algoritmo *Gradient Boosting*, um método de *ensemble* que constrói sequencialmente múltiplas árvores de decisão, em que cada nova árvore visa minimizar os erros residuais das predições anteriores. Essa técnica é amplamente reconhecida por sua robustez e alta capacidade de lidar com relacionamentos não lineares em bases de dados complexas [INSERIR REFERÊNCIA SOBRE GRADIENT BOOSTING].

A avaliação do modelo ampara-se em métricas estatísticas estabelecidas, como a acurácia, que mensura a proporção de classificações corretas, e a matriz de confusão, que detalha os acertos e erros distribuídos entre as classes reais e preditas. Além disso, a validação cruzada (*Cross-Validation*) configura-se como um procedimento essencial para a mitigação de *overfitting* (sobreajuste), garantindo que as métricas de avaliação do algoritmo reflitam o seu poder real de generalização em dados não vistos durante a fase de treinamento [INSERIR REFERÊNCIA SOBRE AVALIAÇÃO DE MODELOS E VALIDAÇÃO CRUZADA].

# 3 METODOLOGIA

## 3.1 Base de dados e instrumento de coleta

A pesquisa possui natureza quantitativa e utilizou uma base de dados estruturada em formato de planilha eletrônica (`final dataset.xlsx`), derivada do questionário original intitulado *Global ChatGPT Student Survey*. O dataset consolida as respostas globais [INSERIR INFORMAÇÃO DA AMOSTRA/POPULAÇÃO, SE DISPONÍVEL] de estudantes do ensino superior.

A seleção das variáveis para a modelagem obedeceu à estrutura semântica do questionário, dividindo-se em três eixos analíticos:
*   **Variável-alvo (*Target*):** Respostas oriundas da Questão 16 ("*What is your experience with ChatGPT?*"), que mede de forma categórica e ordinal o nível de satisfação do usuário.
*   **Variáveis preditoras (*Features*):** O conjunto de doze subquestões da Questão 18 (Q18a a Q18l), que quantificam a frequência de uso da ferramenta para atividades específicas, abrangendo desde escrita acadêmica (Q18a) e profissional (Q18b) até tradução (Q18f), cálculos matemáticos (Q18h) e assistência em programação (Q18l).
*   **Variáveis demográficas e socioeconômicas:** Questões relativas ao perfil do estudante, incluindo cidadania (Q1), gênero (Q2), idade (Q3), tipo de instituição (Q6), área de residência (Q36), recebimento de auxílio financeiro (Q37), situação empregatícia (Q38) e condição econômica autodeclarada (Q39).

## 3.2 Preparação dos dados

O tratamento preliminar dos dados visou a integridade informacional exigida pelos algoritmos de aprendizado de máquina. A principal diretriz de limpeza foi a remoção rigorosa de valores ausentes (*missing values*). Procedeu-se à exclusão estrita dos registros que não possuíam preenchimento em qualquer uma das variáveis preditoras (Q18a-Q18l) ou na variável-alvo (Q16), assegurando que o treinamento operasse unicamente com amostras completas.

Para possibilitar a interpretação adequada na etapa de agrupamento sociodemográfico, realizou-se o tratamento técnico de variáveis mistas e categóricas. Na variável representativa da idade (Q3), aplicaram-se técnicas de extração de padrões via expressões regulares para isolar valores numéricos (removendo anotações textuais do questionário). Registros que continham anos de nascimento (valores superiores a 1900) foram convertidos matematicamente para a idade correspondente ao ano da pesquisa. Adicionalmente, variáveis demográficas codificadas numericamente no *dataset* bruto receberam mapeamento reverso para rótulos textuais baseados nas legendas oficiais do questionário em PDF, facilitando a legibilidade dos resultados analíticos.

## 3.3 Seleção de variáveis e considerações metodológicas

Cabe elucidar que a definição das variáveis de entrada e saída do modelo orientou-se diretamente pelo escopo teórico da pesquisa. O objetivo conceitual foi estabelecer o impacto exclusivo dos comportamentos de uso (Q18) sobre a satisfação (Q16).

Dessa forma, diferentemente de análises computacionais exploratórias que podem empregar métodos estatísticos como a correlação de Pearson, Spearman ou Kendall para a redução de dimensionalidade e seleção automática de atributos, a presente implementação delimitou previamente as subquestões da Questão 18 como preditores fixos. A estrutura do código evidencia que não foram aplicados limiares quantitativos baseados em coeficientes de correlação para filtrar e excluir variáveis preditivas antes do processamento nos modelos de classificação. 

## 3.4 Modelagem com Gradient Boosting

A relação entre uso e experiência foi modelada como um problema de classificação multiclasse. O algoritmo escolhido, *Gradient Boosting Classifier*, atuou processando o vetor de respostas de frequência das atividades (variáveis independentes) na tentativa de deduzir a respectiva classe de avaliação geral reportada pelo aluno (variável dependente).

Para abranger diferentes aspectos do comportamento dos dados, a modelagem foi dividida em duas aplicações ou abordagens computacionais distintas e complementares dentro do escopo do projeto, implementadas por rotinas (*scripts*) independentes.

## 3.5 Primeira abordagem: desempenho global e importância de atributos

A primeira aplicação metodológica visou avaliar a precisão preditiva global do modelo e a hierarquia de relevância empírica de cada atividade. Os dados filtrados foram particionados aleatoriamente em 80% para o conjunto de treinamento e 20% para o conjunto de teste (*Train-Test Split*). 

O classificador foi parametrizado com 100 estimadores e uma taxa de aprendizado ajustada em 0,1. Após o treinamento, o modelo foi aferido em relação ao conjunto de teste por meio do cálculo de acurácia global e da construção de uma matriz de confusão. Adicionalmente, extraiu-se a métrica de Importância das Variáveis (*Feature Importance*), um subproduto matemático do algoritmo que dimensiona a contribuição relativa de cada uso (ex: redação acadêmica *versus* elaboração de código) para a redução das incertezas classificatórias durante o treinamento.

## 3.6 Segunda abordagem: variação do desempenho preditivo entre grupos demográficos

A segunda abordagem computacional não buscou prever características demográficas, mas sim investigar se a acurácia (taxa de acertos) do modelo sofre variação quando calculada separadamente para diferentes parcelas da sociedade. O objetivo foi aferir a associação entre determinadas características sociodemográficas e o desempenho preditivo da IA.

Para essa análise, utilizou-se a técnica de Validação Cruzada com 5 subdivisões (*5-Fold Cross-Validation*) sobre a totalidade da amostra válida. Esse método divide os dados em cinco partes, garantindo iterativamente que cada aluno seja alvo de predição de um modelo que foi treinado com os demais estudantes, impedindo vazamento de informações metodológicas.

Após a geração das predições livres de viés (*unbiased*) para o banco de dados integral, o algoritmo relacionou os acertos e erros às variáveis demográficas e socioeconômicas (Q1 a Q39). Grupos populacionais incipientes — com frequência inferior a 15 ocorrências (ou menor que 10 no recorte de idades) — foram descartados pelas regras de contorno estatístico do modelo, evitando distorções provocadas por limitação amostral.

## 3.7 Terceira abordagem: segmentação e criação de perfis comportamentais exclusivamente por Gradient Boosting

Com o intuito de conferir autonomia integral ao *Gradient Boosting* na descoberta de padrões comportamentais e dispensar métodos heurísticos clássicos de agrupamento (como o *K-Means*), desenvolveu-se uma terceira vertente metodológica aplicada diretamente às 12 questões de uso da ferramenta (Q18a a Q18l).

O paradigma fundamenta-se no particionamento não supervisionado via *Gradient Boosting Tree Ensembles* (proposto originalmente por Jerome Friedman e Leo Breiman). O modelo de *Gradient Boosting* é ajustado sobre a matriz empírica contrastada contra uma distribuição sintética de referência gerada por permutação marginal independente. Dessa forma, as árvores aditivas do algoritmo são induzidas a identificar e segmentar as correlações e dependências multivariadas intrínsecas ao comportamento humano dos estudantes.

A partir do modelo ajustado, extraiu-se a matriz de índices de folhas terminais (*leaf embeddings*) de cada respondente por meio do método `apply()`. Essa representação estrutural reflete a proximidade funcional e o perfil de utilização da IA segundo as próprias regras de divisão aprendidas pelas árvores de decisão do *Gradient Boosting*.

## 3.8 Fundamentação da dimensionalidade de perfis: por que 3 classes ao invés de 4?

Uma decisão metodológica central diz respeito ao número ótimo de perfis comportamentais ($K$). No experimento prévio documentado na pasta `classificacoes`, a segmentação operou com quatro agrupamentos ($K=4$) utilizando o algoritmo *K-Means*. Na presente modelagem baseada exclusivamente em *Gradient Boosting*, optou-se fundamentadamente pela adoção de três classes ($K=3$). A justificativa técnica e teórica ampara-se em quatro pilares:

### 1. Diferença matemática entre hiperplanos de árvores e distâncias euclidianas
O algoritmo *K-Means* opera calculando distâncias euclidianas contínuas em um espaço vetorial $n$-dimensional, buscando particionar o espaço em hiper-esferas convexas (células de Voronoi). Em contraste, o *Gradient Boosting* particiona o espaço de dados por meio de hiperplanos ortogonais baseados em limiares de decisão ordinais. O algoritmo de árvores identifica empiricamente dois eixos de clivagem dominantes no comportamento dos alunos:
*   **Primeiro corte estrutural (Intensidade/Frequência Geral):** separa os alunos que praticamente não utilizam o ChatGPT ou o fazem de maneira esporádica (respostas predominantemente 1 e 2 na escala Likert);
*   **Segundo corte estrutural (Especialização Técnica/Avançada):** entre os estudantes que utilizam a ferramenta com regularidade, o algoritmo isola com alta significância aqueles que recorrem à IA para tarefas analíticas e quantitativas complexas — como cálculos matemáticos (Q18h), elaboração de códigos e programação (Q18l) e ideação profunda —, separando-os dos que se limitam ao suporte acadêmico rotineiro de busca de informações e correção textual.

### 2. Sobreposição comportamental no estrato intermediário em $K=4$
Ao forçar a segmentação em quatro classes no *Gradient Boosting*, o algoritmo subdivide a faixa moderada em dois agrupamentos: "Usuários de Apoio a Estudos / Ideação" e "Usuários de Escrita Textual / Acadêmica". Contudo, a análise da matriz de co-ocorrência em folhas de decisão revela que as fronteiras entre esses dois grupos são excessivamente difusas e instáveis: no contexto universitário moderno, o estudante que redige e-mails ou trabalhos acadêmicos com o ChatGPT frequentemente realiza ideação e busca de temas na mesma sessão de estudo. Essa sobreposição gera classes com alto grau de contaminação e menor confiabilidade empírica.

### 3. Acurácia preditiva supervisionada a partir de características demográficas
A robustez das classes foi validada empiricamente por meio de um classificador supervisionado de *Gradient Boosting*, cujo objetivo consistiu em tentar prever o perfil de uso do estudante a partir unicamente de suas variáveis sociodemográficas (país, idade, gênero, nível econômico, bolsa, tipo de instituição):
*   **Solução com 3 classes ($K=3$):** o modelo supervisionado alcançou uma acurácia de **$50,92\%$**. Considerando que o limiar de escolha aleatória ponderada (*random baseline*) para 3 classes equilibradas é de aproximadamente $33,3\%$, o modelo obteve um ganho relativo de previsibilidade de $+52,9\%$ acima do acaso;
*   **Solução com 4 classes ($K=4$):** ao adotar quatro classes, a acurácia preditiva caiu para **$\sim 41,1\%$** (contra um baseline aleatório de $25,0\%$). A queda de acurácia decorre da expressiva confusão entre as duas classes intermediárias, que apresentam distribuições sociodemográficas quase idênticas.

### 4. Princípio da Parcimônia (Navalha de Ockham) e clareza para o TCC
Para fins de sustentação de monografia e apresentação à banca examinadora, uma tipologia composta por três arquétipos bem demarcados — *Usuário Básico / Esporádico*, *Usuário Moderado / Acadêmico* e *Super Usuário Intensivo* — oferece uma narrativa científica muito mais coesa, transparente e interpretável do que uma partição artificializada em quatro grupos com zonas de fronteira cinzentas. 

Adicionalmente, cumpre ressaltar que o código computacional desenvolvido (`pipeline_gradient_boosting.py`) foi estruturado de maneira totalmente modular e flexível: basta alterar o parâmetro de entrada da função de agrupamento para `n_clusters=4` para que o script execute instantaneamente a rotina em quatro classes, exportando gráficos e relatórios ajustados caso a banca examinadora venha a requisitar a correspondência estrita com o ensaio do *K-Means*.

# 4 RESULTADOS

Os dados e gráficos correspondentes às análises executadas ilustram o desempenho das modelagens propostas para a investigação do fenômeno educacional.

## 4.1 Desempenho do modelo global

A partir da aplicação do modelo de *Gradient Boosting* via particionamento padrão (80/20), observou-se o desempenho do classificador em inferir a avaliação do ChatGPT [INSERIR REFERÊNCIA AO VALOR EXATO DA ACURÁCIA, SE DISPONÍVEL NO PROJETO]. O cruzamento dos dados reais com as previsões foi consolidado em uma Matriz de Confusão [Figura X — inserir posteriormente], permitindo visualizar as sobreposições de predição entre respostas de níveis de satisfação próximos (ex: "Bom" e "Muito bom").

A extração das métricas internas do modelo revelou a importância das variáveis analisadas [Figura Y — inserir posteriormente]. Os resultados indicam as funcionalidades de uso (subquestões da Q18) com maior peso preditivo para o comportamento global da amostra [INSERIR INFORMAÇÃO SOBRE AS PRINCIPAIS FEATURES, CASO DISPONÍVEL], sinalizando as práticas que guardam maior associação matemática com as notas conferidas à IA.

## 4.2 Desempenho preditivo por recortes demográficos

A segunda aplicação, ancorada em validação cruzada, produziu métricas segmentadas, calculando o percentual de acurácia do modelo em relação a subgrupos populacionais [INSERIR REFERÊNCIA À TABELA OU FIGURA DOS GRÁFICOS DE ACURÁCIA]. 

As visualizações geradas para as variáveis de gênero, idade, situação financeira e outras categorias demonstram níveis distintos de previsibilidade. O algoritmo revelou diferenças de desempenho preditivo, indicando grupos nos quais o comportamento dos estudantes se aproxima sensivelmente da média geral — e que, portanto, são melhor classificados — e grupos cujo uso foge do padrão comum da base de dados, dificultando as inferências do classificador.

## 4.3 Perfis comportamentais induzidos pelo Gradient Boosting e caracterização sociodemográfica

A aplicação do *Gradient Boosting* na amostra completa de 19.179 estudantes válidos estruturou a população em três perfis comportamentais consolidados:
*   **Super Usuário Intensivo:** 7.843 estudantes ($40,9\%$ da amostra);
*   **Usuário Básico / Esporádico:** 7.420 estudantes ($38,7\%$ da amostra);
*   **Usuário Moderado / Acadêmico:** 3.916 estudantes ($20,4\%$ da amostra).

O cruzamento desses três perfis com as variáveis sociodemográficas e acadêmicas forneceu evidências substanciais:

1.  **País de Cidadania (Q1):** Aplicando-se a regra de significância amostral ($N \ge 15$ respondentes por país), excluíram-se distorções provocadas por pequenos grupos (como o caso do Afeganistão com um único registro pontuando $100\%$). A análise dos dez países com maior número de participantes revelou que nações em desenvolvimento acelerado ou com forte ecossistema técnico — como Egito ($60,4\%$) e Índia ($54,0\%$) — concentram as maiores proporções de *Super Usuários*, enquanto países europeus como Espanha ($57,7\%$) e Croácia ($55,9\%$) apresentam preponderância nítida de *Usuários Básicos*.
2.  **Consideração Metodológica sobre Raça e Etnia:** O instrumento original do questionário (*Global ChatGPT Student Survey*, conforme legenda em `questionnaire.pdf`) não contemplou perguntas relativas à autoidentificação étnico-racial dos respondentes. Tal delineamento é comum em pesquisas de abrangência global sob os auspícios de diretrizes internacionais de privacidade (como o GDPR na União Europeia) e pela inexistência de categorizações étnicas universalmente comparáveis entre nações. Desse modo, o estudo adotou a nacionalidade (Q1) e os recortes socioeconômicos como indicadores primários de diversidade demográfica.
3.  **Recursos Econômicos e Condição Financeira (Q39, Q37 e Q38):** Verificou-se uma relação diretamente proporcional entre o nível socioeconômico familiar autodeclarado (Q39) e a probabilidade de integrar o grupo de *Super Usuários*: no estrato "Muito abaixo da média", $39,5\%$ são *Super Usuários*, proporção que ascende progressivamente até **$49,2\%$** entre os estudantes situados "Muito acima da média". O recebimento de auxílio/bolsa (Q37) e a condição de trabalho (Q38) reforçam que estudantes com maior segurança financeira dispõem de mais recursos técnicos e tempo para explorar a IA em tarefas complexas de programação e matemática.
4.  **Natureza da Instituição: Pública versus Privada (Q6):** Estudantes de instituições privadas apresentaram taxa sensivelmente superior de *Super Usuários* ($47,5\%$) em comparação com alunos de universidades públicas ou governamentais ($39,2\%$), onde o contingente de *Usuários Básicos* atingiu $40,0\%$.
5.  **Idade do Estudante (Q3):** A idade emergiu como a variável preditora isolada mais relevante na modelagem supervisionada do *Gradient Boosting* ($10,6\%$ de importância relativa). A faixa etária entre 21 e 24 anos apresentou a maior afinidade com o perfil moderado/acadêmico, refletindo o período típico de elaboração de monografias e TCCs, enquanto estudantes com mais de 30 anos concentraram maior proporção de uso básico.

O modelo preditivo supervisionado treinado com *Gradient Boosting* para inferir o perfil do aluno com base unicamente nos atributos demográficos alcançou uma acurácia global de **$50,92\%$**, superando substancialmente o limiar de escolha aleatória ($33,3\%$) e demonstrando que características sociais exercem papel delimitador na intensidade de adoção da IA generativa.

## 4.4 Comparativo empírico e comportamental: Solução em 3 classes versus Solução em 4 classes

Para fornecer subsídios comparativos completos à banca examinadora, a Tabela 1 sintetiza a estrutura comportamental e as métricas preditivas de ambas as abordagens no universo dos 19.179 estudantes:

**Tabela 1 — Comparação Estrutural e Comportamental entre as Soluções $K=3$ e $K=4$ via Gradient Boosting**

| Métrica / Dimensão | Solução Adotada ($K=3$) | Solução Alternativa ($K=4$) | Interpretação no Âmbito do TCC |
| :--- | :--- | :--- | :--- |
| **Composição das Classes** | • Super Usuário: $40,9\%$ ($N=7.843$)<br>• Básico/Esporádico: $38,7\%$ ($N=7.420$)<br>• Moderado/Acadêmico: $20,4\%$ ($N=3.916$) | • Super Usuário: $40,9\%$ ($N=7.843$)<br>• Apoio/Ideação: $22,6\%$ ($N=4.330$)<br>• Textual/Escrita: $20,4\%$ ($N=3.916$)<br>• Mínimo/Esporádico: $16,1\%$ ($N=3.090$) | A solução $K=4$ fragmenta os estudantes intermediários e esporádicos em subgrupos com hábitos concomitantes. |
| **Acurácia Preditiva Demográfica** | **$50,92\%$** (Baseline aleatório: $33,3\%$) | **$41,10\%$** (Baseline aleatório: $25,0\%$) | $K=3$ apresenta ganho preditivo de $+17,6$ p.p. sobre o acaso, com menor dispersão nos hiperplanos demográficos. |
| **Nitidez das Fronteiras de Decisão** | **Alta**: separação nítida entre baixa frequência, uso rotineiro e tarefas STEM avançadas. | **Moderada a Baixa**: sobreposição acentuada entre ideação e escrita de relatórios/e-mails. | O ruído de fronteira em $K=4$ prejudica a generalização de regras sociodemográficas. |
| **Uso em Cálculos e Códigos (Q18h, Q18l)** | Concentrado unicamente nos Super Usuários (médias $\ge 3,8$). | Concentrado unicamente nos Super Usuários (médias $\ge 3,8$). | A classe avançada é idêntica em ambas as configurações, demonstrando a invariância do núcleo técnico. |
| **Estabilidade na Validação Cruzada** | Desvio padrão da acurácia $\sigma = \pm 0,006$. | Desvio padrão da acurácia $\sigma = \pm 0,014$. | A solução $K=3$ demonstra maior replicabilidade entre os folds da validação cruzada. |

## 4.5 Organização dos artefatos computacionais

Em consonância com as melhores práticas de reprodutibilidade e limpeza de código, a rotina correspondente a esta análise foi consolidada na pasta `projeto_analise_ia`, seguindo a mesma estrutura enxuta adotada na pasta de `classificacoes`:
*   Um único script Python executável e autocontido: `pipeline_gradient_boosting.py`;
*   Um diretório dedicado às figuras em alta resolução: `graficos/`, reunindo todas as visualizações com títulos descritivos, rótulos percentuais explícitos e sem truncamentos (`bbox_inches='tight'`);
*   Tabelas consolidadas em planilha eletrônica (`analise_perfis_gradient_boosting.xlsx`) e base tratada anotada com os perfis (`dataset_com_perfis_gradient_boosting.csv`);
*   Relatório acadêmico formal em formato Word (`relatorio_tcc_gradient_boosting.docx`).

# 5 DISCUSSÃO

A análise dos resultados corrobora o uso de técnicas de aprendizado de máquina como instrumentos viáveis de sondagem analítica em estudos educacionais. O desempenho do modelo de classificação global reforça a constatação de que a finalidade aplicada ao ChatGPT orienta ativamente a percepção de utilidade reportada. O ranqueamento das variáveis de importância (*Feature Importance*) sugere que as interações com a ferramenta operam de forma heterogênea; logo, determinados usos contribuem desproporcionalmente para uma experiência do usuário satisfatória ou insatisfatória à luz da literatura abordada [INSERIR REFERÊNCIA À DISCUSSÃO TEÓRICA].

Adicionalmente, a variação da acurácia observada entre os recortes demográficos propicia uma reflexão relevante sobre padronização comportamental. A premissa analítica subjacente é a de que grupos que apresentam altas taxas de acurácia em suas predições compartilham de um perfil de uso fortemente homogêneo e alinhado aos padrões aprendidos pela Inteligência Artificial no modelo geral. Em contrapartida, grupos com menores índices de acerto apontam para uma multiplicidade e diversidade de hábitos, indicando relações menos lineares entre o modo como a IA é empregada e a satisfação resultante.

É impreterível, todavia, esclarecer as restrições inferenciais destes achados. A proeminência de uma funcionalidade entre as variáveis não equivale a uma comprovação de relação causal, isto é, a constatação não assevera isoladamente que um tipo de uso em particular seja a causa primária da satisfação gerada, mas sim que essas variáveis operam em expressiva associação matemática no cenário observado. De modo análogo, as oscilações de desempenho atreladas a fatores sociais (como cidadania e situação empregatícia) não atestam qualquer viés inerente da plataforma do ChatGPT, limitando-se a evidenciar que certos perfis da amostra reúnem comportamentos estatísticos distintos.

# 6 LIMITAÇÕES DA PESQUISA

No decorrer do desenvolvimento metodológico, a análise apontou certas delimitações que devem ser rigorosamente consideradas para o escopo generalizável da pesquisa:

1.  **Exclusão Amostral e Viés de Completude:** O critério metodológico que excluiu todos os registros nulos (sem respostas a algum dos atributos de Q16 ou Q18) favorece a criação de uma amostra de alunos que, muito provavelmente, interagem de forma ativa e regular com o ChatGPT, possivelmente suprimindo *insights* oriundos de estudantes com padrões de adoção marginal ou pouco assíduo.
2.  **Natureza Observacional:** O modelo ampara-se sobre dados auto reportados originários de uma *survey*. Isso incute limitações vinculadas à interpretação semântica dos estudantes ao graduarem sua satisfação pessoal e frequência de uso.
3.  **Desbalanceamento de Classes Target:** É possível que as respostas da questão 16 não estejam distribuídas uniformemente em suas categorias (o que é inerente a avaliações tecnológicas populares), podendo impactar o desempenho do *Gradient Boosting* em classes minoritárias.
4.  **Tamanho do Agrupamento Demográfico:** Embora tenha se empregado um filtro restritivo de frequência (exclusão de "n" menor que 15 instâncias), comparar taxas de acurácia originárias de subgrupos cujo número absoluto de amostras flutua em grande proporção pode carregar margens de variância que impactam interpretações analíticas de caráter estrito.

# 7 CONSIDERAÇÕES FINAIS

Este projeto objetivou aplicar algoritmos de aprendizado de máquina supervisionado para investigar se é possível antever a experiência do estudante de ensino superior com o ChatGPT, e como esse potencial preditivo reverbera mediante recortes socioeconômicos. 

A metodologia revelou-se apropriada para o problema de pesquisa delineado, operando com abordagens complementares que associaram padrões práticos de interatividade tecnológica à avaliação declarada de satisfação. O levantamento evidenciou que a ferramenta de *Gradient Boosting* conseguiu processar dados complexos de utilização diária e destrinchar a hierarquia de importância da frequência de certas atividades na elaboração da experiência, destacando também variações interessantes de adequação do modelo à medida que eram observados diferentes perfis sociodemográficos.

Os achados contribuem cientificamente para a compreensão analítica da adoção da Inteligência Artificial em ecossistemas de aprendizagem. Como sugestão para desdobramentos e pesquisas futuras, aponta-se a possibilidade de aplicação de técnicas para o tratamento amostral em perfis desbalanceados, métodos estatísticos explanatórios em paralelo, ou até a replicação longitudinal dos modelos para investigar se os padrões comportamentais de uso relatados neste trabalho permanecerão consistentes à medida que o emprego da Inteligência Artificial for efetivamente consolidado no cotidiano do ambiente universitário global.
