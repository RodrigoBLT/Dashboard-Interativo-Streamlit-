# B3 Analytics — Análise do Mercado de Ações Brasileiro

Dashboard interativo de análise e visualização de dados do Ibovespa, desenvolvido como projeto final da disciplina de **Análise e Visualização de Dados com Python**.

## Sobre o Projeto

Percorre o ciclo completo de um projeto de ciência de dados aplicado ao mercado financeiro brasileiro: desde a captura de dados em fontes públicas até um dashboard interativo com análise estatística, sentimento de mercado e previsão por Machine Learning.

**Fontes de dados:**
- [`fundamentus.com.br`](https://www.fundamentus.com.br) — indicadores fundamentalistas (P/L, P/VP, DY, ROE, ROIC) via scraping HTML
- [`infomoney.com.br`](https://www.infomoney.com.br) — manchetes financeiras via scraping HTML
- **Yahoo Finance** — histórico de preços ajustados dos últimos 2 anos via `yfinance`

## Funcionalidades

| Aba | Conteúdo |
|-----|----------|
| 📈 Visão Geral | Performance acumulada (base 100), retorno por setor, scatter Risco × Retorno |
| 📊 Análise Estatística | Correlação de Pearson, ANOVA por setor, distribuição de retornos, quartis, outliers |
| 📰 Sentimento de Mercado | Score léxico em PT-BR, feed de notícias, pizza de sentimento, termômetro de mercado |
| 🤖 Previsão ML | Random Forest Classifier, importância de features, acurácia cumulativa no teste |

## Estrutura do Repositório

```
├── app.py                      # Entry point — streamlit run app.py
├── requirements.txt
├── pipeline/
│   ├── scraper.py              # Fase 1: Web Scraping
│   ├── etl.py                  # Fase 2: ETL & Data Wrangling
│   └── analysis/
│       ├── stats.py            # Fase 3: Pearson, ANOVA, quartis, outliers
│       ├── sentiment.py        # Bônus: análise de sentimento (léxico PT-BR)
│       └── ml.py               # Bônus: Random Forest Classifier
└── data/
    ├── raw/                    # Dados brutos coletados pelo scraper
    └── processed/              # Dados processados pelo ETL
```

## Como Executar

**Pré-requisito:** Python 3.10+

```bash
# 1. Clone o repositório
git clone <url-do-repositório>
cd Dashboard-Interativo-Streamlit-

# 2. Instale as dependências
pip install -r requirements.txt

# 3. Inicie o dashboard
streamlit run app.py
```

> Os dados já estão incluídos no repositório (`data/`). O dashboard carrega na primeira execução sem necessidade de rodar o pipeline manualmente.

**Para atualizar os dados** (re-scraping + ETL):
```bash
python -m pipeline.scraper   # coleta dados brutos
python -m pipeline.etl       # processa e gera métricas
```

Ou clique em **🔄 Atualizar Dados** na sidebar do dashboard.

## Critérios Atendidos

| Critério | Peso | Implementação |
|----------|------|---------------|
| Engenharia de Dados | 2,5 | Scraping HTML (`fundamentus`, `infomoney`), `yfinance`, conversão de formato BR, forward-fill, remoção de nulos |
| Qualidade Analítica | 2,0 | Correlação de Pearson, ANOVA unidirecional, quartis + IQR, outliers por IQR e Z-Score |
| Design e Gestalt | 3,0 | Paleta coerente por setor, proximidade/similaridade/continuidade nos gráficos, KPI cards, CSS customizado |
| Implementação Streamlit | 2,5 | 4 abas interativas, sidebar com filtros, `@st.cache_data`, pipeline automático na 1ª execução |
| Bônus — Inovação | +1,0 | Análise de sentimento (léxico PT-BR financeiro) + Random Forest com feature engineering (RSI, MA ratio, volatilidade) |

## Dependências

```
streamlit      pandas       numpy
plotly         yfinance     requests
beautifulsoup4 scikit-learn scipy
lxml
```
