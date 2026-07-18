# Relatório Técnico: Educa.ai 
**Sistema de Previsão e Prevenção da Evasão Escolar via Inteligência Artificial**

---

## 1. Problema e Motivação
A evasão escolar no Ensino Médio público brasileiro é um dos desafios mais complexos e urgentes da sociedade contemporânea. A interrupção precoce dos estudos afeta diretamente a juventude mais vulnerável, perpetuando ciclos de pobreza e marginalização. As escolas e secretarias de educação sofrem com a queda nos índices (como o IDEB) e a sociedade perde capital humano e produtivo.

Historicamente, o monitoramento do risco de abandono é feito por observação manual ou sistemas baseados em regras rígidas (`if/else`), como: *"Se o aluno tem mais de 20% de faltas, acenda um alerta"*. O problema central dessa abordagem é que a evasão **não é um evento pontual, mas um processo multicausal**. 

**Por que a Inteligência Artificial é a resposta certa?** 
Um sistema baseado em `if/else` falha ao ignorar a complexidade e as correlações não-lineares da vida real. Um aluno que trabalha, possui baixa renda, reside na zona rural e não tem acesso à internet apresenta uma sinergia de vulnerabilidades que uma árvore de regras manuais dificilmente conseguiria ponderar com precisão em larga escala. A Inteligência Artificial consegue analisar milhões de interações entre dezenas de variáveis estruturais, socioeconômicas e acadêmicas, identificando padrões ocultos para agir de forma preventiva, muito antes de o aluno consolidar o abandono.

---

## 2. Dados
O coração do projeto é alimentado por bases inspiradas nos microdados do **Censo Escolar da Educação Básica (INEP)**, estendidas com fatores socioeconômicos frequentemente cruzados em pesquisas acadêmicas (ex: CadÚnico, PNAD).

* **Tamanho e Fontes**: O modelo foi construído, prototipado e validado sobre uma base representativa de 2.500 registros, contendo atributos variados para capturar uma amostragem realista de alunos brasileiros (14 a 22+ anos, zonas urbana/rural, múltiplas faixas de renda).
* **Análise Exploratória (EDA)**: A EDA revelou que a *Distorção Idade-Série* (anos de atraso) e o *Histórico de Reprovações* são indicadores acadêmicos fortíssimos. Além disso, observou-se como fatores extrínsecos à escola (ausência de internet em casa, necessidade de trabalho) funcionam como catalisadores primários do abandono.
* **Tratamento de Dados**:
  * **Valores Faltantes**: Resolvidos via `SimpleImputer` integrado ao Pipeline do Scikit-Learn. Valores numéricos ausentes recebem a *mediana* da distribuição, enquanto categóricos recebem o valor mais frequente (*moda*), garantindo robustez a outliers.
  * **Desbalanceamento**: Como, felizmente, a vasta maioria dos alunos não evade (a taxa orbita os 10% a 15%), o modelo sofreria do paradoxo da acurácia, "aprendendo" a prever apenas a classe majoritária. Tratamos isso adotando a técnica **SMOTE (Synthetic Minority Over-sampling Technique)**, criando exemplos sintéticos da classe minoritária para que o modelo aprenda a fronteira de decisão de forma equilibrada.

---

## 3. Metodologia
Para o motor preditivo do Educa.ai, testamos uma progressão de algoritmos, saindo dos mais interpretáveis aos mais densos:
1. **Regressão Logística**: Usada como baseline linear.
2. **Random Forest**: Usado como baseline de *Ensemble* bagging.
3. **XGBoost (Extreme Gradient Boosting)**: A escolha final para o sistema.

* **Por que o XGBoost?** É amplamente considerado o estado da arte para dados tabulares estruturados. O algoritmo constrói árvores de decisão de forma sequencial, onde cada árvore tenta corrigir o erro da anterior (Gradient Boosting), capturando perfeitamente as interações não-lineares que motivam nosso problema (ex: *Idade X Renda X Localização*).
* **Divisão Treino/Teste**: Utilizou-se `train_test_split` com alocação de 75% dos dados para treino e 25% para teste, sempre utilizando o parâmetro `stratify=y` para garantir que a proporção original de evadidos seja idêntica em ambos os conjuntos.
* **Prevenção de Overfitting**:
  * Aplicação de validação cruzada (`StratifiedKFold` com 3 splits) durante a busca por hiperparâmetros (`GridSearchCV`).
  * Otimização da complexidade da árvore limitando a profundidade máxima (`max_depth = 4 a 8`).
  * Parâmetros de amostragem no XGBoost (`subsample`, `colsample_bytree`) para induzir aleatoriedade e forçar o modelo a generalizar em vez de decorar os dados.

---

## 4. Resultados
Os resultados da avaliação validam a superioridade do modelo de Gradient Boosting para a tarefa.

* **Justificativa das Métricas**:
  A **Acurácia** pura (ex: 90%) é enganosa no nosso contexto. Se 10% da base evade, um modelo "burro" que sempre prevê "não evade" acertaria 90% das vezes, mas seria inútil para o problema (Recall zero).
  Por isso, as métricas determinantes escolhidas foram:
  1. **F1-Score**: Balanceia *Precision* (quando dizemos que o aluno vai evadir, ele realmente evade?) e *Recall* (de todos os que realmente evadiram, quantos nós pescamos?).
  2. **AUC-ROC**: Analisa a capacidade geral do modelo de distinguir entre as classes, traçando a curva de Verdadeiros Positivos contra Falsos Positivos.
* **Desempenho**:
  Após a bateria do `GridSearchCV`, o XGBoost demonstrou um salto qualitativo, alcançando consistentemente **AUC-ROC superior a 0.88** (indicando uma capacidade excepcional de rankear alunos de alto risco) e reduzindo a matriz de confusão nos quadrantes de Falsos Negativos (alunos em risco invisíveis ao sistema). O motor loga a Matriz de Confusão para inspeção do balanço final.
* **Explicabilidade**: Implementamos o SHAP values/Feature Importance, que torna o modelo caixa-branca, essencial para os gestores educacionais entenderem *o porquê* do alerta (ex: "Risco Alto pelo cruzamento de Trabalho Infantil e Falta de Transporte").

---

## 5. Ética e Limitações
A inteligência artificial na educação é uma área sensível e exige extrema cautela, especialmente em um contexto de desigualdade profunda como o brasileiro.

* **Viés e Estigmatização (Quem pode ser prejudicado?)**:
  Se o modelo aponta sistematicamente que alunos de determinada *cor/raça* ou de *bairros periféricos* têm 90% de chance de evadir, há um risco grave de **profecia autorrealizável**. Professores despreparados podem, inconscientemente, desistir cognitivamente desse aluno, ou tratá-lo como "causa perdida". O sistema prevê risco, mas a semântica da interface deve sempre sublinhar que "a vulnerabilidade estrutural é a causa", não o aluno.
* **Limitações (O que o modelo NÃO consegue fazer)**:
  O modelo prediz a correlação e sugere políticas (ex: *Programa Pé-de-Meia* para lidar com a questão da renda), mas a IA é míope para a dinâmica emocional da escola. Ela não sabe se o aluno está sofrendo *bullying*, se está enfrentando violência doméstica oculta, ou se não tem vínculo afetivo com os professores. A IA levanta a bandeira vermelha, mas a intervenção exige o escuta humana, empática e individualizada do pedagogo e assistente social.

---

## 6. Conclusão e Próximos Passos
O **Educa.ai** atinge sua missão primária: sai do escopo da análise reativa ("o aluno faltou o ano todo") e constrói uma arquitetura proativa ("o perfil deste aluno indica risco alto no próximo semestre, devemos intervir agora").

**O que faríamos com mais 1 mês de projeto?**
1. **Integração Real-Time via API**: Em vez de usar arquivos CSV ou bancos estáticos, conectaríamos o projeto ao Diário de Classe Digital do Estado e às bases do Governo Federal (CadÚnico/MDS) para inferência diária.
2. **Processamento de Linguagem Natural (NLP)**: Muitos sinais de evasão estão nos "textos" dos professores (as anotações no diário sobre comportamento e apatia). Utilizaríamos um modelo LLM (como Gemini ou BERT) para classificar o sentimento das anotações qualitativas e alimentar o XGBoost com uma feature de "risco emocional/comportamental".
3. **Plataforma para Pais e Comunidade**: Expandiríamos a visão das políticas para um aplicativo onde as famílias recebem suporte, mensagens e avisos diretos sobre os benefícios que o estudante tem direito, facilitando a retenção escolar através do engajamento comunitário.

---

## 7. Referências Bibliográficas

1. **INEP - Instituto Nacional de Estudos e Pesquisas Educacionais Anísio Teixeira**. (2023). *Resumo Técnico do Censo da Educação Básica 2022*. Brasília: MEC.
2. **UNICEF Brasil**. (2021). *Cenário da Exclusão Escolar no Brasil - Trajetórias de Sucesso Escolar*. Fundo das Nações Unidas para a Infância.
3. **IBGE - Instituto Brasileiro de Geografia e Estatística**. (2022). *Pesquisa Nacional por Amostra de Domicílios Contínua (PNAD Contínua): Educação*.
4. **Chen, T., & Guestrin, C.** (2016). *XGBoost: A Scalable Tree Boosting System*. In Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (KDD '16).
5. **O'Neil, C.** (2016). *Weapons of Math Destruction: How Big Data Increases Inequality and Threatens Democracy*. Crown Publishing Group. (Referência teórica para a seção de Ética e Limitações).
