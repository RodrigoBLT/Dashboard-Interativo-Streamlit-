"""
Fase 2 — ETL & Data Wrangling
Limpeza de valores nulos, tratamento de tipos (formato BR), normalização
e criação de métricas calculadas (retornos, volatilidade, Sharpe, drawdown).
"""

import os
import numpy as np
import pandas as pd

_ROOT    = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
RAW_DIR  = os.path.join(_ROOT, "data", "raw")
PROC_DIR = os.path.join(_ROOT, "data", "processed")
os.makedirs(PROC_DIR, exist_ok=True)

# Mapeamento ticker → setor (usado em análises por grupo e no dashboard)
SECTOR_MAP = {
    "PETR4": "Energia",
    "VALE3": "Mineração",
    "ITUB4": "Financeiro",
    "BBDC4": "Financeiro",
    "ABEV3": "Consumo",
    "WEGE3": "Industrial",
    "ELET3": "Energia",
    "BBAS3": "Financeiro",
    "RENT3": "Serviços",
    "SUZB3": "Papel/Celulose",
    "RDOR3": "Saúde",
    "HAPV3": "Saúde",
    "GGBR4": "Siderurgia",
    "EMBR3": "Aeronáutica",
    "EQTL3": "Energia",
}

# Colunas do Fundamentus → nomes internos padronizados
_FUND_COLS = {
    "Papel":               "ticker",
    "P/L":                 "p_l",
    "P/VP":                "p_vp",
    "PSR":                 "psr",
    "DY":                  "dy",
    "Mrg Liq.":            "margem_liquida",
    "Mrg EBIT":            "margem_ebit",
    "ROE":                 "roe",
    "ROIC":                "roic",
    "Liq. 2 meses":        "liquidez_2m",
    "Dív. Brut/Patrim.":   "div_patrim",
    "Cresc. Rec.5a":       "cresc_5a",
}


# ── Helpers ───────────────────────────────────────────────────────────────────

def _br_to_float(value: str) -> float:
    """
    Converte número no formato brasileiro para float.
    '1.234,56%' → 1234.56   |   '-2,30%' → -2.30
    """
    if not isinstance(value, str) or value.strip() in ("", "-", "N/A"):
        return np.nan
    cleaned = (
        value.replace(".", "")
             .replace(",", ".")
             .replace("%", "")
             .strip()
    )
    try:
        return float(cleaned)
    except ValueError:
        return np.nan


# ── Fase 2a: Limpeza de Fundamentos ──────────────────────────────────────────

def clean_fundamentals(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        return pd.DataFrame()

    df = pd.read_csv(path, encoding="utf-8")
    df = df.rename(columns={k: v for k, v in _FUND_COLS.items() if k in df.columns})

    valid_cols = [v for v in _FUND_COLS.values() if v in df.columns]
    df = df[valid_cols].copy()

    if "ticker" in df.columns:
        df = df[df["ticker"].isin(SECTOR_MAP.keys())].copy()

    num_cols = [c for c in df.columns if c != "ticker"]
    for col in num_cols:
        df[col] = df[col].apply(_br_to_float)

    df = df.dropna(subset=num_cols, how="all")
    df["setor"] = df["ticker"].map(SECTOR_MAP)
    return df.reset_index(drop=True)


# ── Fase 2b: Limpeza de Preços ────────────────────────────────────────────────

def clean_prices(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0, parse_dates=True, encoding="utf-8")

    # Remove colunas com mais de 10% de NaN
    min_valid = int(len(df) * 0.90)
    df = df.dropna(axis=1, thresh=min_valid)

    # Restringe ao universo de ativos definido
    df = df[[c for c in df.columns if c in SECTOR_MAP]]

    # Preenche fins de semana / feriados (forward-fill, depois back-fill)
    return df.ffill().bfill()


# ── Fase 2c: Métricas Calculadas ─────────────────────────────────────────────

def _max_drawdown(prices: pd.DataFrame) -> pd.Series:
    result = {}
    for col in prices.columns:
        s           = prices[col].dropna()
        rolling_max = s.cummax()
        dd          = (s - rolling_max) / rolling_max
        result[col] = round(dd.min() * 100, 2)
    return pd.Series(result)


def _sharpe_ratio(returns: pd.DataFrame, selic_anual: float = 0.1075) -> pd.Series:
    """Sharpe anualizado usando CDI/Selic como taxa livre de risco."""
    rf_daily = (1 + selic_anual) ** (1 / 252) - 1
    excess   = returns - rf_daily
    return ((excess.mean() / returns.std()) * np.sqrt(252)).round(3)


def compute_metrics(prices: pd.DataFrame) -> dict:
    """Deriva todas as métricas calculadas a partir do histórico de preços."""
    returns     = prices.pct_change().dropna()
    normalized  = (prices / prices.iloc[0]) * 100
    volatility  = returns.rolling(21).std() * np.sqrt(252) * 100
    ma20        = prices.rolling(20).mean()
    ma50        = prices.rolling(50).mean()
    cum_returns = (1 + returns).cumprod() - 1

    summary = pd.DataFrame({
        "retorno_total_pct":    (prices.iloc[-1] / prices.iloc[0] - 1) * 100,
        "volatilidade_anual":   returns.std() * np.sqrt(252) * 100,
        "retorno_medio_diario": returns.mean() * 100,
        "max_drawdown_pct":     _max_drawdown(prices),
        "sharpe_ratio":         _sharpe_ratio(returns),
        "setor":                pd.Series(SECTOR_MAP),
    }).round(4)
    summary = summary[summary.index.isin(prices.columns)]

    return {
        "prices":      prices,
        "returns":     returns,
        "normalized":  normalized,
        "volatility":  volatility,
        "ma20":        ma20,
        "ma50":        ma50,
        "cum_returns": cum_returns,
        "summary":     summary,
    }


# ── Fase 2d: Limpeza de Notícias ─────────────────────────────────────────────

def clean_news(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        return pd.DataFrame(columns=["titulo", "data", "url", "fonte"])

    df = pd.read_csv(path, encoding="utf-8")
    df = df.dropna(subset=["titulo"])
    df["titulo"] = df["titulo"].str.strip()
    df = df[df["titulo"].str.len() > 15]
    return df.drop_duplicates(subset="titulo").reset_index(drop=True)


# ── Pipeline Principal ────────────────────────────────────────────────────────

def run():
    print("=" * 55)
    print("  FASE 2 - ETL & DATA WRANGLING")
    print("=" * 55)

    print("\n[1/3] Processando indicadores fundamentalistas...")
    df_fund = clean_fundamentals(f"{RAW_DIR}/fundamentus_raw.csv")
    if not df_fund.empty:
        df_fund.to_csv(f"{PROC_DIR}/fundamentals.csv", index=False, encoding="utf-8")
        print(f"      OK {len(df_fund)} ativos x {df_fund.shape[1]} indicadores")
    else:
        print("      AVISO: Dados de fundamentos ausentes - pulando")

    print("\n[2/3] Processando historico de precos e calculando metricas...")
    prices_raw = clean_prices(f"{RAW_DIR}/prices_raw.csv")
    metrics    = compute_metrics(prices_raw)
    for name, df in metrics.items():
        df.to_csv(f"{PROC_DIR}/{name}.csv", encoding="utf-8")
    print(f"      OK {len(prices_raw)} pregoes | {len(prices_raw.columns)} ativos | 7 metricas derivadas")

    print("\n[3/3] Processando noticias de mercado...")
    df_news = clean_news(f"{RAW_DIR}/news_raw.csv")
    df_news.to_csv(f"{PROC_DIR}/news.csv", index=False, encoding="utf-8")
    print(f"      OK {len(df_news)} manchetes validas apos limpeza")

    print(f"\nETL concluido! Dados processados salvos em {PROC_DIR}/")
    return metrics, df_fund, df_news


if __name__ == "__main__":
    run()
