"""
Bônus — Machine Learning: previsão de direção de preço (Random Forest Classifier)
Features: retornos defasados, volatilidade, razão MA20/MA50 e RSI(14).
Target: preço sobe em 5 pregões? (1 = sobe, 0 = cai)
"""

import numpy as np
import pandas as pd

_FEATURES = ["ret_5d", "ret_10d", "ret_21d", "vol_21d", "ma_ratio", "rsi"]

_FEATURE_LABELS = {
    "ret_5d":    "Retorno 5d",
    "ret_10d":   "Retorno 10d",
    "ret_21d":   "Retorno 21d",
    "vol_21d":   "Volatilidade 21d",
    "ma_ratio":  "Razão MA20/MA50",
    "rsi":       "RSI(14)",
}


def _rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain  = delta.clip(lower=0).rolling(period).mean()
    loss  = (-delta.clip(upper=0)).rolling(period).mean()
    rs    = gain / loss.replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def prepare_features(prices: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """
    Engenharia de features a partir do histórico de preços de um ativo.
    Usa janelas de 5, 10 e 21 dias para capturar diferentes horizontes de momentum.
    """
    df = prices[[ticker]].rename(columns={ticker: "close"}).copy()

    df["ret_5d"]   = df["close"].pct_change(5)
    df["ret_10d"]  = df["close"].pct_change(10)
    df["ret_21d"]  = df["close"].pct_change(21)
    df["vol_21d"]  = df["close"].pct_change().rolling(21).std() * np.sqrt(252)
    df["ma_ratio"] = df["close"].rolling(20).mean() / df["close"].rolling(50).mean() - 1
    df["rsi"]      = _rsi(df["close"])

    # Target: fechar acima do preço atual em 5 pregões
    df["target"] = (df["close"].shift(-5) > df["close"]).astype(int)

    return df.dropna()


def train_model(prices: pd.DataFrame, ticker: str) -> dict:
    """
    Treina Random Forest Classifier com split temporal 75/25 para evitar data leakage.
    Retorna modelo, métricas de avaliação e DataFrame de teste com predições.
    """
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import accuracy_score, classification_report

    df = prepare_features(prices, ticker)
    X  = df[_FEATURES].values
    y  = df["target"].values

    split = int(len(df) * 0.75)
    X_tr, X_te = X[:split], X[split:]
    y_tr, y_te = y[:split], y[split:]

    scaler = StandardScaler()
    X_tr   = scaler.fit_transform(X_tr)
    X_te   = scaler.transform(X_te)

    model = RandomForestClassifier(
        n_estimators=200, max_depth=6, min_samples_leaf=5,
        random_state=42, n_jobs=-1,
    )
    model.fit(X_tr, y_tr)

    preds    = model.predict(X_te)
    accuracy = accuracy_score(y_te, preds)
    report   = classification_report(y_te, preds, output_dict=True, zero_division=0)

    importances = (
        pd.Series(model.feature_importances_, index=_FEATURES)
        .rename(index=_FEATURE_LABELS)
        .sort_values(ascending=False)
        .round(4)
    )

    test_df            = df.iloc[split:].copy()
    test_df["pred"]    = preds
    test_df["correto"] = (test_df["pred"] == test_df["target"]).astype(int)

    return {
        "model":       model,
        "scaler":      scaler,
        "accuracy":    round(accuracy * 100, 2),
        "report":      report,
        "importances": importances,
        "test_df":     test_df,
        "features":    _FEATURES,
    }
