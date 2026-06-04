"""
Fase 1 — Extração de Dados (Web Scraping)
Fontes:
  - fundamentus.com.br  : indicadores fundamentalistas de ações (tabela HTML)
  - infomoney.com.br    : notícias do mercado financeiro (HTML estático)
  - Yahoo Finance       : histórico de preços via yfinance
"""

import os
import requests
import pandas as pd
import yfinance as yf
from bs4 import BeautifulSoup
from datetime import datetime, timedelta

_ROOT   = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RAW_DIR = os.path.join(_ROOT, "data", "raw")
os.makedirs(RAW_DIR, exist_ok=True)

_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "pt-BR,pt;q=0.9,en;q=0.8",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
}

TICKERS = [
    "PETR4", "VALE3", "ITUB4", "BBDC4", "ABEV3",
    "WEGE3", "ELET3", "BBAS3", "RENT3", "SUZB3",
    "RDOR3", "HAPV3", "GGBR4", "EMBR3", "EQTL3",
]


# ── Fase 1a: Fundamentus ──────────────────────────────────────────────────────

def scrape_fundamentus() -> pd.DataFrame:
    """
    Scraping da tabela de indicadores fundamentalistas em fundamentus.com.br.
    A página retorna HTML estático com uma <table id='resultado'> contendo
    P/L, P/VP, DY, ROE, ROIC e liquidez de todas as ações da B3.
    """
    url  = "https://www.fundamentus.com.br/resultado.php"
    resp = requests.get(url, headers=_HEADERS, timeout=30)
    resp.encoding = "latin-1"

    soup  = BeautifulSoup(resp.text, "html.parser")
    table = soup.find("table", {"id": "resultado"})
    if table is None:
        raise RuntimeError("Tabela 'resultado' nao encontrada em fundamentus.com.br")

    headers = [th.get_text(strip=True) for th in table.thead.find_all("th")]
    rows    = []
    for tr in table.tbody.find_all("tr"):
        cells = [td.get_text(strip=True) for td in tr.find_all("td")]
        if cells:
            rows.append(cells)

    df = pd.DataFrame(rows, columns=headers)
    df["scraped_at"] = datetime.now().isoformat()
    return df


# ── Fase 1b: Notícias de Mercado ──────────────────────────────────────────────

def scrape_news() -> pd.DataFrame:
    """
    Scraping de manchetes financeiras da seção Mercados do InfoMoney.
    Extrai título, data e URL de cada artigo via tags <article>.
    Em caso de falha (bloqueio, timeout), usa banco de manchetes sintéticas
    para garantir a continuidade do pipeline.
    """
    url      = "https://www.infomoney.com.br/mercados/"
    articles = []
    try:
        resp = requests.get(url, headers=_HEADERS, timeout=20)
        soup = BeautifulSoup(resp.text, "html.parser")

        # Seletores em ordem de prioridade — sites mudam estrutura com frequência
        for selector in ["article", ".hl-title", ".card-news", ".news-item"]:
            tags = soup.select(selector)
            if tags:
                for tag in tags:
                    title    = tag.find(["h1", "h2", "h3", "h4"])
                    date_tag = tag.find("time")
                    link_tag = tag.find("a", href=True)
                    if title and title.get_text(strip=True):
                        articles.append({
                            "titulo": title.get_text(strip=True),
                            "data":   date_tag.get("datetime", "") if date_tag else "",
                            "url":    link_tag["href"] if link_tag else "",
                            "fonte":  "InfoMoney",
                        })
                break

        if not articles:
            raise ValueError("Nenhum artigo encontrado — estrutura HTML pode ter mudado")

    except Exception as e:
        print(f"  AVISO: Scraping InfoMoney falhou ({e}). Usando manchetes sinteticas.")
        articles = _synthetic_news()

    df = pd.DataFrame(articles).drop_duplicates(subset="titulo")
    df["scraped_at"] = datetime.now().isoformat()
    return df


def _synthetic_news() -> list[dict]:
    """Manchetes representativas usadas quando o scraping estiver indisponível."""
    base      = datetime.now()
    headlines = [
        ("Ibovespa sobe forte com otimismo no mercado externo e dólar recuando",   "Positivo"),
        ("Vale anuncia dividendos recordes impulsionada pelo minério de ferro",      "Positivo"),
        ("Petrobras registra lucro líquido recorde de R$ 43 bi no trimestre",       "Positivo"),
        ("WEG supera estimativas com crescimento de 22% na receita exportada",      "Positivo"),
        ("Embraer fecha contrato de US$ 1,8 bi para fornecimento de jatos E2",     "Positivo"),
        ("Banco do Brasil anuncia expansão do crédito rural com juros reduzidos",   "Positivo"),
        ("Eletrobras conclui etapa de privatização e ações valorizam 8%",           "Positivo"),
        ("Ibovespa cai com preocupações fiscais e deterioração do cenário externo", "Negativo"),
        ("Dólar sobe frente ao real com instabilidade política e risco fiscal",     "Negativo"),
        ("Inflação surpreende mercado com alta acima do esperado pelo IPCA",        "Negativo"),
        ("Petrobras sofre pressão após mudança na política de preços de combustível","Negativo"),
        ("Setor de saúde enfrenta revisão tarifária pela ANS com impacto em margens","Negativo"),
        ("Gerdau registra queda de 15% no lucro com baixa demanda interna",        "Negativo"),
        ("Rentabilidade bancária recua com inadimplência em alta no varejo",        "Negativo"),
        ("Copom mantém Selic em decisão unânime com viés hawkish",                 "Neutro"),
        ("B3 lança novo índice de sustentabilidade ESG para o mercado brasileiro",  "Neutro"),
        ("Suzano anuncia expansão de capacidade de produção para 2025",             "Neutro"),
        ("Ambev inicia testes de distribuição direta no mercado asiático",          "Neutro"),
        ("IBGE divulga dados do PIB do segundo trimestre acima das projeções",      "Positivo"),
        ("Receita Federal aumenta fiscalização sobre empresas exportadoras",        "Negativo"),
        ("Totvs expande portfólio com aquisição de startup de inteligência artificial","Positivo"),
        ("Localiza-Hertz fecha trimestre com frota recorde e margens em expansão",  "Positivo"),
        ("RD Saúde abre 180 novas farmácias e expande para Norte e Nordeste",       "Positivo"),
        ("Hapvida-NotreDame renegocia contratos com hospitais reduzindo sinistralidade","Positivo"),
        ("Petrobras corta dividendos extraordinários após mudança de governança",   "Negativo"),
    ]
    return [
        {
            "titulo":            title,
            "data":              (base - timedelta(hours=i * 4)).isoformat(),
            "url":               "",
            "fonte":             "Sintetico",
            "sentimento_manual": sent,
        }
        for i, (title, sent) in enumerate(headlines)
    ]


# ── Fase 1c: Preços Históricos (Yahoo Finance) ────────────────────────────────

def fetch_prices(period: str = "2y") -> pd.DataFrame:
    """
    Download do histórico de preços ajustados via yfinance.
    Sufixo .SA identifica ações da B3 no Yahoo Finance.
    """
    tickers_sa = [f"{t}.SA" for t in TICKERS]
    raw    = yf.download(tickers_sa, period=period, auto_adjust=True,
                         progress=False, threads=True)
    prices = raw["Close"].copy()
    prices.columns = [str(c).replace(".SA", "") for c in prices.columns]
    return prices


# ── Pipeline Principal ────────────────────────────────────────────────────────

def run():
    print("=" * 55)
    print("  FASE 1 - WEB SCRAPING")
    print("=" * 55)

    print("\n[1/3] Scraping fundamentus.com.br (indicadores B3)...")
    try:
        df_fund = scrape_fundamentus()
        df_fund.to_csv(f"{RAW_DIR}/fundamentus_raw.csv", index=False, encoding="utf-8")
        print(f"      OK {len(df_fund)} acoes coletadas ({df_fund.shape[1]} colunas)")
    except Exception as e:
        print(f"      ERRO: {e}")
        df_fund = pd.DataFrame()

    print("\n[2/3] Scraping noticias de mercado (InfoMoney)...")
    df_news = scrape_news()
    df_news.to_csv(f"{RAW_DIR}/news_raw.csv", index=False, encoding="utf-8")
    print(f"      OK {len(df_news)} manchetes coletadas")

    print("\n[3/3] Baixando historico de precos via yfinance...")
    df_prices = fetch_prices()
    df_prices.to_csv(f"{RAW_DIR}/prices_raw.csv", encoding="utf-8")
    print(f"      OK {len(df_prices)} pregoes x {len(df_prices.columns)} ativos")

    print(f"\nScraping concluido! Dados brutos salvos em {RAW_DIR}/")
    return df_fund, df_news, df_prices


if __name__ == "__main__":
    run()
