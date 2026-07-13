# 🎓 Educa.ai

> Sistema inteligente de previsão e prevenção da evasão escolar no ensino médio público brasileiro, utilizando aprendizado de máquina e análise de dados educacionais.

**Projeto final da disciplina de Inteligência Artificial — UNIFAP (Universidade Federal do Amapá)**

---

## 📋 Sobre o Projeto

O **Educa.ai** é uma plataforma que combina **Machine Learning** e **análise de dados** do Censo Escolar do INEP para:

1. **Prever** o risco de evasão escolar de alunos do ensino médio público
2. **Explicar** quais fatores mais contribuem para esse risco
3. **Recomendar** políticas públicas e intervenções baseadas em evidências
4. **Simular** o impacto de diferentes intervenções na redução da evasão

### 🎯 Problema

A evasão escolar no ensino médio é um dos maiores desafios educacionais do Brasil. Segundo o INEP, cerca de **5%** dos alunos do ensino médio abandonam a escola anualmente, com taxas significativamente maiores em populações vulneráveis.

### 💡 Solução

O sistema utiliza dados do **Censo Escolar 2022-2023** para treinar um modelo preditivo que identifica alunos em risco de evasão. A partir dessa identificação, o sistema propõe **28 políticas públicas** mapeadas a 7 categorias de fatores de risco, com evidências de eficácia de programas como:

- Busca Ativa Escolar (UNICEF)
- Programa de Correção de Fluxo
- PNATE (Transporte Escolar)
- Bolsa Família (condicionalidades educacionais)
- EJA Integrado ao Ensino Médio
- PRONATEC e Jovem Aprendiz

---

## 🏗️ Arquitetura

```
Educa.ai/
├── app/
│   ├── streamlit_app.py          # Aplicação principal (Streamlit)
│   └── pages/
│       ├── 1_📊_Visao_Geral.py   # Dashboard com indicadores
│       ├── 2_🔍_Analise_Individual.py  # Análise por aluno
│       ├── 3_📈_Analise_Fatores.py     # Importância de features
│       ├── 4_📋_Politicas_Publicas.py  # Catálogo de políticas
│       └── 5_🧪_Simulador_Impacto.py  # Simulador de cenários
├── src/
│   └── evasao_escolar/
│       ├── config.py             # Configurações e constantes
│       ├── data.py               # Processamento de dados do Censo
│       ├── model.py              # Treinamento e avaliação de modelos
│       ├── explain.py            # Explicabilidade (SHAP/importância)
│       ├── sample_data.py        # Geração de dados sintéticos
│       ├── recommendations.py    # Motor de recomendações de políticas
│       ├── simulator.py          # Simulador de cenários what-if
│       └── analytics.py          # Funções analíticas e métricas
├── scripts/
│   ├── build_dataset.py          # Construção da base de treino
│   ├── generate_sample_data.py   # Gera amostra sintética
│   └── train_model.py            # Treina e avalia modelos
├── requirements.txt
└── README.md
```

---

## 🚀 Como Executar

### Pré-requisitos

- Python 3.10+
- pip

### Instalação

```bash
# Clone o repositório
git clone https://github.com/seu-usuario/Educa.ai.git
cd Educa.ai

# Crie um ambiente virtual
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# .venv\Scripts\activate   # Windows

# Instale as dependências
pip install -r requirements.txt
```

### Execução

```bash
# Inicie a aplicação Streamlit
streamlit run app/streamlit_app.py
```

A aplicação estará disponível em `http://localhost:8501`

> **Nota**: Na primeira execução, o sistema treinará automaticamente um modelo demonstrativo com dados sintéticos. Para uso com dados reais, utilize os scripts de processamento.

### Uso com Dados Reais (Censo Escolar)

```bash
# 1. Baixe os microdados do Censo Escolar em https://www.gov.br/inep/pt-br/areas-de-atuacao/pesquisas-estatisticas-e-indicadores/censo-escolar/resultados

# 2. Construa a base de treino
python scripts/build_dataset.py --censo-2022 data/raw/censo_2022.csv --censo-2023 data/raw/censo_2023.csv

# 3. Treine o modelo
python scripts/train_model.py --dados data/processed/evasao_treino.csv --modelo random_forest
```

---

## 🤖 Modelo de Machine Learning

### Features Utilizadas

| Feature | Tipo | Descrição |
|---------|------|-----------|
| `idade` | Numérica | Idade do aluno |
| `serie` | Numérica | Série cursada (1ª, 2ª ou 3ª) |
| `distorcao_idade_serie` | Numérica | Anos de defasagem em relação à série esperada |
| `historico_reprovacoes` | Numérica | Quantidade de reprovações anteriores |
| `faixa_etaria` | Categórica | Faixa etária (até 15, 16-17, 18-19, 20+) |
| `localizacao_escola` | Categórica | Localização da escola (urbana/rural) |
| `dependencia_administrativa` | Categórica | Tipo de rede (federal/estadual/municipal) |
| `situacao_final_2022` | Categórica | Situação em 2022 (aprovado/reprovado/abandono/transferido) |

### Pipeline

1. **Pré-processamento**: StandardScaler (numéricas) + OneHotEncoder (categóricas)
2. **Balanceamento**: SMOTE para tratamento de desbalanceamento de classes
3. **Classificadores**: Random Forest, Logistic Regression, XGBoost
4. **Validação**: Stratified K-Fold Cross-Validation
5. **Métricas**: Acurácia, F1-Score, AUC-ROC

### Definição do Alvo (Evasão)

Um aluno é considerado **evadido** quando:
- Estava matriculado em 2022 (Censo Escolar)
- **Não** aparece no Censo de 2023
- **Não** foi classificado como concluinte ou transferido em 2022

---

## 📊 Funcionalidades do Dashboard

### 1. Visão Geral
Dashboard com indicadores-chave: total de alunos, taxa de evasão, risco médio, distribuição por faixa de risco e desempenho do modelo.

### 2. Análise Individual
Formulário para inserção de dados de um aluno com:
- **Gauge de risco** colorido (verde/amarelo/vermelho)
- **Explicação dos fatores** via feature importance
- **Recomendações personalizadas** de políticas públicas
- **Simulação de cenários** what-if com comparação visual

### 3. Análise de Fatores
- Importância global das variáveis
- Risco médio por variável categórica (tabs interativas)
- Perfil de vulnerabilidade (top 10 subgrupos)
- Mapa de correlação
- Distribuições por status de evasão

### 4. Políticas Públicas
Catálogo de **28 políticas públicas** com:
- Filtros por nível de atuação, prazo e categoria
- Cards detalhados com descrição, evidências e impacto estimado
- Gráficos analíticos por categoria e impacto

### 5. Simulador de Impacto
Simulação em lote de cenários de intervenção:
- 8 cenários pré-definidos (de correção de fluxo a pacote completo)
- Histograma antes/depois sobreposto
- Impacto por subgrupo
- Card de efetividade com métricas

---

## 📚 Referências

- **INEP** (2022). Censo Escolar da Educação Básica
- **UNICEF Brasil** (2022). Busca Ativa Escolar — Resultados
- **MEC/SECADI** (2021). Diretrizes Operacionais para EJA
- **IPEA** (2021). Impacto do Bolsa Família na Frequência Escolar
- **Instituto Ayrton Senna** (2019). Programa Acelera Brasil
- **Todos pela Educação** (2021). Anuário Brasileiro da Educação Básica

---

## 📄 Licença

Projeto acadêmico desenvolvido para a disciplina de Inteligência Artificial da UNIFAP.
