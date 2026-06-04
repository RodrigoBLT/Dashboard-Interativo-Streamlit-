"""
pipeline.analysis — Análise estatística, sentimento e ML.
Re-exporta todas as funções públicas para permitir `import pipeline.analysis as analysis`.
"""

from .stats import (
    pearson_correlation,
    descriptive_stats,
    quartile_analysis,
    detect_outliers_iqr,
    detect_outliers_zscore,
    outlier_summary,
    anova_by_sector,
)
from .sentiment import (
    score_headline,
    analyze_sentiment,
    sentiment_summary,
)
from .ml import (
    prepare_features,
    train_model,
)

__all__ = [
    # stats
    "pearson_correlation",
    "descriptive_stats",
    "quartile_analysis",
    "detect_outliers_iqr",
    "detect_outliers_zscore",
    "outlier_summary",
    "anova_by_sector",
    # sentiment
    "score_headline",
    "analyze_sentiment",
    "sentiment_summary",
    # ml
    "prepare_features",
    "train_model",
]
