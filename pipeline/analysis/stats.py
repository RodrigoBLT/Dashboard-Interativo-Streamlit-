"""
Fase 3 — Análise Estatística Exploratória
Correlação de Pearson, ANOVA, quartis, outliers e estatísticas descritivas.
"""

import numpy as np
import pandas as pd
from scipy import stats


def pearson_correlation(returns: pd.DataFrame) -> pd.DataFrame:
    """
    Matriz de correlação de Pearson dos retornos diários.
    Retornos (não preços) evitam correlação espúria por tendência comum.
    """
    return returns.corr(method="pearson").round(3)


def descriptive_stats(returns: pd.DataFrame) -> pd.DataFrame:
    """Estatísticas descritivas estendidas: inclui assimetria e curtose."""
    desc = returns.describe(percentiles=[0.05, 0.25, 0.5, 0.75, 0.95])
    desc.loc["skewness"] = returns.skew().round(4)
    desc.loc["kurtosis"] = returns.kurtosis().round(4)
    return desc


def quartile_analysis(series: pd.Series) -> pd.DataFrame:
    """
    Distribuição por quartis de uma métrica numérica.
    Inclui IQR para medir dispersão da metade central da distribuição.
    """
    q = series.quantile([0.0, 0.25, 0.5, 0.75, 1.0])
    iqr = q[0.75] - q[0.25]
    return pd.DataFrame({
        "Estatística": ["Mínimo", "Q1 (25%)", "Mediana (Q2)", "Q3 (75%)", "Máximo", "IQR"],
        "Valor":       [q[0.0], q[0.25], q[0.5], q[0.75], q[1.0], iqr],
    }).round(4)


def detect_outliers_iqr(series: pd.Series) -> pd.Series:
    """
    Regra de Tukey: outlier se x < Q1 − 1,5×IQR ou x > Q3 + 1,5×IQR.
    Retorna máscara booleana (True = outlier).
    """
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    return (series < q1 - 1.5 * iqr) | (series > q3 + 1.5 * iqr)


def detect_outliers_zscore(series: pd.Series, threshold: float = 3.0) -> pd.Series:
    """Outlier se |z| > threshold (padrão 3σ)."""
    clean = series.dropna()
    z = np.abs(stats.zscore(clean))
    mask = pd.Series(False, index=series.index)
    mask.loc[clean.index] = z > threshold
    return mask


def outlier_summary(summary: pd.DataFrame) -> pd.DataFrame:
    """Tabela consolidada de outliers por IQR e Z-score para métricas de ativos."""
    rows = []
    for metric in ["retorno_total_pct", "volatilidade_anual", "sharpe_ratio"]:
        if metric not in summary.columns:
            continue
        col = summary[metric].dropna()
        iqr_mask = detect_outliers_iqr(col)
        z_mask   = detect_outliers_zscore(col)
        for ticker in col[iqr_mask | z_mask].index:
            rows.append({
                "Ativo":   ticker,
                "Métrica": metric,
                "Valor":   round(col[ticker], 4),
                "IQR":     "Sim" if iqr_mask[ticker] else "Não",
                "Z-Score": "Sim" if z_mask[ticker]   else "Não",
                "Setor":   summary.loc[ticker, "setor"] if "setor" in summary.columns else "",
            })
    return pd.DataFrame(rows)


def anova_by_sector(summary: pd.DataFrame, metric: str = "retorno_total_pct") -> dict:
    """
    ANOVA unidirecional comparando `metric` entre setores.
    H₀: médias setoriais iguais. Rejeita se p < 0,05.
    """
    groups = [
        grp[metric].dropna().values
        for _, grp in summary.groupby("setor")
        if len(grp[metric].dropna()) >= 2
    ]
    if len(groups) < 2:
        return {"f_stat": np.nan, "p_value": np.nan, "significativo": False}

    f_stat, p_value = stats.f_oneway(*groups)
    return {
        "f_stat":        round(float(f_stat), 4),
        "p_value":       round(float(p_value), 6),
        "significativo": bool(p_value < 0.05),
    }
