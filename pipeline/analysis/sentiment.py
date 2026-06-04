"""
Bônus — Análise de Sentimento (léxico financeiro em português)
Score: -1.0 (bearish) a +1.0 (bullish), baseado em palavras-sinal.
"""

import pandas as pd

# Léxico financeiro PT-BR
_POS = {
    "sobe", "subiu", "alta", "ganho", "lucro", "recorde", "crescimento",
    "valorização", "supera", "upgrade", "dividendo", "expansão", "forte",
    "positivo", "aprovação", "recuperação", "contrato", "aumento",
    "progresso", "melhora", "impulsionada", "recordes", "bateu",
}

_NEG = {
    "cai", "caiu", "queda", "baixa", "prejuízo", "perda", "declínio",
    "negativo", "fraco", "downgrade", "crise", "risco", "incerteza",
    "inflação", "déficit", "investigação", "multa", "pressão", "problema",
    "corte", "redução", "piora", "inadimplência", "recessão", "sofre",
}


def score_headline(text: str) -> float:
    """
    Score léxico: (positivas − negativas) / total de palavras-sinal.
    Retorna 0.0 se nenhuma palavra-sinal for encontrada.
    """
    tokens = set(str(text).lower().split())
    pos = len(tokens & _POS)
    neg = len(tokens & _NEG)
    total = pos + neg
    if total == 0:
        return 0.0
    return round((pos - neg) / total, 3)


def analyze_sentiment(news_df: pd.DataFrame) -> pd.DataFrame:
    """Adiciona colunas `score` e `sentimento` ao DataFrame de notícias."""
    df = news_df.copy()
    df["score"] = df["titulo"].apply(score_headline)
    df["sentimento"] = df["score"].apply(
        lambda x: "Positivo" if x > 0 else ("Negativo" if x < 0 else "Neutro")
    )
    return df


def sentiment_summary(news_df: pd.DataFrame) -> dict:
    """Agrega contagens e score médio do sentimento de mercado."""
    counts = news_df["sentimento"].value_counts()
    avg = news_df["score"].mean()
    return {
        "positivas":   int(counts.get("Positivo", 0)),
        "negativas":   int(counts.get("Negativo", 0)),
        "neutras":     int(counts.get("Neutro", 0)),
        "score_medio": round(float(avg), 3),
        "humor":       "Otimista" if avg > 0.1 else ("Pessimista" if avg < -0.1 else "Neutro"),
    }
