"""
Fase 5 — Dashboard Interativo (Streamlit)
B3 Analytics — Análise do Mercado de Ações Brasileiro

Aplica os princípios de Gestalt:
  Proximidade    → KPIs e gráficos relacionados agrupados no mesmo cartão
  Similaridade   → Cor consistente por setor em todos os gráficos
  Continuidade   → Séries temporais com linhas suaves (sem marcadores)
  Figura/Fundo   → Alto contraste: fundo escuro, anotações em branco
  Pregnância     → Layout limpo, hierarquia tipográfica clara
"""

import os
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from pipeline import scraper, etl
import pipeline.analysis as analysis

# ── Configuração da página ─────────────────────────────────────────────────────

st.set_page_config(
    page_title="B3 Analytics",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS personalizado ──────────────────────────────────────────────────────────

st.markdown("""
<style>
    /* Fundo principal */
    .stApp { background-color: #0e1117; }

    /* Cartão KPI */
    .kpi-card {
        background: linear-gradient(135deg, #1a1f2e, #252b3b);
        border: 1px solid #2d3748;
        border-radius: 12px;
        padding: 18px 22px;
        text-align: center;
    }
    .kpi-label  { font-size: 12px; color: #8892a4; text-transform: uppercase; letter-spacing: 1px; }
    .kpi-value  { font-size: 28px; font-weight: 700; margin: 4px 0; }
    .kpi-sub    { font-size: 12px; color: #8892a4; }
    .kpi-pos    { color: #00e676; }
    .kpi-neg    { color: #ff5252; }
    .kpi-neu    { color: #64b5f6; }

    /* Títulos de seção */
    .section-title {
        font-size: 15px;
        font-weight: 600;
        color: #90caf9;
        border-left: 3px solid #1565c0;
        padding-left: 10px;
        margin-bottom: 12px;
    }

    /* Badge de sentimento */
    .badge-pos { background:#1b5e20; color:#a5d6a7; padding:2px 10px; border-radius:20px; font-size:12px; }
    .badge-neg { background:#b71c1c; color:#ef9a9a; padding:2px 10px; border-radius:20px; font-size:12px; }
    .badge-neu { background:#1a237e; color:#90caf9; padding:2px 10px; border-radius:20px; font-size:12px; }

    /* Sidebar */
    [data-testid="stSidebar"] { background-color: #131720; border-right: 1px solid #1e2533; }

    /* Tabs */
    .stTabs [data-baseweb="tab"] { font-size: 14px; font-weight: 500; }
    .stTabs [aria-selected="true"] { color: #64b5f6 !important; border-bottom-color: #1565c0 !important; }
</style>
""", unsafe_allow_html=True)

# ── Paletas de cores ───────────────────────────────────────────────────────────

SECTOR_COLOR = {
    "Financeiro":    "#2196F3",
    "Energia":       "#FF9800",
    "Mineração":     "#8D6E63",
    "Consumo":       "#66BB6A",
    "Industrial":    "#AB47BC",
    "Varejo":        "#EF5350",
    "Serviços":      "#26C6DA",
    "Papel/Celulose":"#9CCC65",
    "Saúde":         "#EC407A",
    "Siderurgia":    "#78909C",
    "Aeronáutica":   "#5C6BC0",
}

TICKER_COLOR = {
    "PETR4": "#FF9800", "VALE3": "#8D6E63", "ITUB4": "#2196F3",
    "BBDC4": "#1E88E5", "ABEV3": "#66BB6A", "WEGE3": "#AB47BC",
    "ELET3": "#F4511E", "BBAS3": "#0D47A1", "RENT3": "#26C6DA",
    "SUZB3": "#9CCC65", "RDOR3": "#EC407A", "HAPV3": "#C2185B",
    "GGBR4": "#78909C", "EMBR3": "#5C6BC0", "EQTL3": "#FF7043",
}

_PLOTLY_LAYOUT = dict(
    paper_bgcolor="#0e1117",
    plot_bgcolor="#0e1117",
    font=dict(color="#e0e0e0", family="Inter, sans-serif"),
    margin=dict(l=40, r=20, t=40, b=40),
    legend=dict(
        bgcolor="rgba(30,35,50,0.8)",
        bordercolor="#2d3748",
        borderwidth=1,
    ),
)


# ── Carregamento de dados ─────────────────────────────────────────────────────

PROC = os.path.join(os.path.dirname(__file__), "data", "processed")
RAW  = os.path.join(os.path.dirname(__file__), "data", "raw")


@st.cache_data(ttl=3600, show_spinner=False)
def load_all() -> dict:
    """Carrega dados processados; executa o pipeline completo se necessário."""
    if not os.path.exists(f"{PROC}/prices.csv"):
        scraper.run()
        etl.run()

    def _read(name, **kw):
        path = f"{PROC}/{name}.csv"
        return pd.read_csv(path, **kw) if os.path.exists(path) else pd.DataFrame()

    prices     = _read("prices",     index_col=0, parse_dates=True)
    returns    = _read("returns",    index_col=0, parse_dates=True)
    normalized = _read("normalized", index_col=0, parse_dates=True)
    volatility = _read("volatility", index_col=0, parse_dates=True)
    summary    = _read("summary",    index_col=0)
    ma20       = _read("ma20",       index_col=0, parse_dates=True)
    ma50       = _read("ma50",       index_col=0, parse_dates=True)
    fundamentals = _read("fundamentals")
    news       = _read("news")

    news_sentiment = analysis.analyze_sentiment(news) if not news.empty else pd.DataFrame()

    return {
        "prices": prices, "returns": returns, "normalized": normalized,
        "volatility": volatility, "summary": summary, "ma20": ma20, "ma50": ma50,
        "fundamentals": fundamentals, "news": news_sentiment,
    }


# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## 📊 B3 Analytics")
    st.markdown("*Ibovespa — Análise Quantitativa*")
    st.divider()

    if st.button("🔄 Atualizar Dados", use_container_width=True, type="primary"):
        st.cache_data.clear()
        st.rerun()

    st.markdown("### Filtros")

    with st.spinner("Carregando dados..."):
        data = load_all()

    available_tickers = sorted(
        [c for c in data["prices"].columns if c in TICKER_COLOR]
    ) if not data["prices"].empty else list(TICKER_COLOR.keys())

    selected = st.multiselect(
        "Ativos", available_tickers,
        default=available_tickers[:8],
        help="Selecione os ativos para análise",
    )

    if not selected:
        selected = available_tickers[:5]

    all_sectors = sorted(etl.SECTOR_MAP[t] for t in selected if t in etl.SECTOR_MAP)
    all_sectors = sorted(set(all_sectors))
    sectors = st.multiselect("Setores", all_sectors, default=all_sectors)

    st.divider()
    st.markdown("**Sobre o projeto**")
    st.caption(
        "Análise quantitativa do mercado B3 com scraping em tempo real, "
        "estatística exploratória, análise de sentimento e Machine Learning."
    )


# ── Filtrar dados ─────────────────────────────────────────────────────────────

def _filter(df: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in selected if c in df.columns]
    return df[cols] if cols else df


prices     = _filter(data["prices"])
returns    = _filter(data["returns"])
normalized = _filter(data["normalized"])
volatility = _filter(data["volatility"])
ma20       = _filter(data["ma20"])
ma50       = _filter(data["ma50"])
summary    = (
    data["summary"].loc[
        data["summary"].index.isin(selected) &
        data["summary"]["setor"].isin(sectors)
    ]
    if not data["summary"].empty else pd.DataFrame()
)


# ── Header ────────────────────────────────────────────────────────────────────

st.markdown(
    "<h1 style='color:#e0e0e0; margin-bottom:0'>📈 B3 Analytics</h1>"
    "<p style='color:#8892a4; font-size:15px'>Análise Quantitativa do Mercado de Ações Brasileiro</p>",
    unsafe_allow_html=True,
)
st.divider()

# ── KPIs ──────────────────────────────────────────────────────────────────────

if not summary.empty:
    best   = summary["retorno_total_pct"].idxmax()
    worst  = summary["retorno_total_pct"].idxmin()
    avg_vol = summary["volatilidade_anual"].mean()
    avg_sh  = summary["sharpe_ratio"].mean()

    sentiment_data = analysis.sentiment_summary(data["news"]) if not data["news"].empty else {}
    humor = sentiment_data.get("humor", "—")
    score_medio = sentiment_data.get("score_medio", 0)

    k1, k2, k3, k4, k5 = st.columns(5)

    def _kpi(col, label, value, sub, cls):
        col.markdown(
            f"<div class='kpi-card'>"
            f"<div class='kpi-label'>{label}</div>"
            f"<div class='kpi-value {cls}'>{value}</div>"
            f"<div class='kpi-sub'>{sub}</div>"
            f"</div>",
            unsafe_allow_html=True,
        )

    _kpi(k1, "Melhor Ativo", best,
         f"+{summary.loc[best,'retorno_total_pct']:.1f}%", "kpi-pos")
    _kpi(k2, "Pior Ativo", worst,
         f"{summary.loc[worst,'retorno_total_pct']:.1f}%", "kpi-neg")
    _kpi(k3, "Volatilidade Média", f"{avg_vol:.1f}%",
         "Anualizada (21d)", "kpi-neu")
    _kpi(k4, "Sharpe Médio", f"{avg_sh:.2f}",
         "vs Selic 10,75% a.a.", "kpi-neu")
    _kpi(k5, "Humor do Mercado", humor,
         f"Score: {score_medio:+.2f}", "kpi-pos" if score_medio > 0 else "kpi-neg")

    st.markdown("")


# ── Tabs ──────────────────────────────────────────────────────────────────────

tab1, tab2, tab3, tab4 = st.tabs([
    "📈  Visão Geral",
    "📊  Análise Estatística",
    "📰  Sentimento de Mercado",
    "🤖  Previsão ML",
])


# ═══════════════════════════════════════════════════════════════
#  TAB 1 — VISÃO GERAL
# ═══════════════════════════════════════════════════════════════

with tab1:
    if normalized.empty:
        st.warning("Sem dados de preços. Clique em 'Atualizar Dados'.")
    else:
        # ── Gráfico 1: Preços Normalizados (Gestalt: Continuidade + Similaridade)
        st.markdown("<div class='section-title'>Performance Acumulada — Base 100</div>",
                    unsafe_allow_html=True)

        fig_norm = go.Figure()
        for ticker in normalized.columns:
            color = TICKER_COLOR.get(ticker, "#aaa")
            fig_norm.add_trace(go.Scatter(
                x=normalized.index,
                y=normalized[ticker],
                name=ticker,
                mode="lines",
                line=dict(width=2, color=color),
                hovertemplate=f"<b>{ticker}</b><br>%{{x|%d/%m/%Y}}<br>Índice: %{{y:.1f}}<extra></extra>",
            ))
        fig_norm.add_hline(y=100, line_dash="dot", line_color="#555", line_width=1)
        fig_norm.update_layout(
            **_PLOTLY_LAYOUT,
            height=380,
            xaxis=dict(gridcolor="#1e2533"),
            yaxis=dict(gridcolor="#1e2533", title="Índice (base 100)"),
            hovermode="x unified",
        )
        st.plotly_chart(fig_norm, use_container_width=True)

        st.divider()
        col_a, col_b = st.columns([1, 1])

        with col_a:
            # ── Gráfico 2: Retorno Total por Setor (Gestalt: Proximidade)
            st.markdown("<div class='section-title'>Retorno Total por Setor</div>",
                        unsafe_allow_html=True)
            if not summary.empty:
                sector_ret = (
                    summary.groupby("setor")["retorno_total_pct"]
                    .mean()
                    .sort_values()
                    .reset_index()
                )
                sector_ret.columns = ["setor", "retorno"]
                sector_ret["cor"] = sector_ret["setor"].map(SECTOR_COLOR)
                fig_bar = go.Figure(go.Bar(
                    x=sector_ret["retorno"],
                    y=sector_ret["setor"],
                    orientation="h",
                    marker_color=sector_ret["cor"].fillna("#aaa"),
                    text=sector_ret["retorno"].apply(lambda v: f"{v:+.1f}%"),
                    textposition="outside",
                    hovertemplate="<b>%{y}</b><br>Retorno médio: %{x:.2f}%<extra></extra>",
                ))
                fig_bar.update_layout(
                    **_PLOTLY_LAYOUT, height=320,
                    xaxis=dict(gridcolor="#1e2533", zeroline=True,
                               zerolinecolor="#444", title="Retorno (%)"),
                    yaxis=dict(gridcolor="rgba(0,0,0,0)"),
                )
                st.plotly_chart(fig_bar, use_container_width=True)

        with col_b:
            # ── Gráfico 3: Scatter Retorno × Risco (Gestalt: Figura/Fundo)
            st.markdown("<div class='section-title'>Risco × Retorno</div>",
                        unsafe_allow_html=True)
            if not summary.empty:
                s = summary.reset_index().rename(columns={"index": "ticker"})
                s["cor"] = s["setor"].map(SECTOR_COLOR)
                fig_scatter = go.Figure()
                for _, row in s.iterrows():
                    fig_scatter.add_trace(go.Scatter(
                        x=[row["volatilidade_anual"]],
                        y=[row["retorno_total_pct"]],
                        mode="markers+text",
                        marker=dict(
                            size=14,
                            color=TICKER_COLOR.get(row.get("ticker",""), "#aaa"),
                            line=dict(color="#fff", width=1),
                        ),
                        text=[row.get("ticker", "")],
                        textposition="top center",
                        textfont=dict(size=10, color="#e0e0e0"),
                        name=row.get("ticker", ""),
                        hovertemplate=(
                            f"<b>{row.get('ticker','')}</b><br>"
                            "Vol: %{x:.1f}%<br>"
                            "Retorno: %{y:.1f}%<extra></extra>"
                        ),
                        showlegend=False,
                    ))
                fig_scatter.add_hline(y=0, line_dash="dot", line_color="#555")
                fig_scatter.update_layout(
                    **_PLOTLY_LAYOUT, height=320,
                    xaxis=dict(gridcolor="#1e2533", title="Volatilidade Anual (%)"),
                    yaxis=dict(gridcolor="#1e2533", title="Retorno Total (%)"),
                )
                st.plotly_chart(fig_scatter, use_container_width=True)

        # ── Tabela: Resumo por Ativo ──────────────────────────────────────────
        st.markdown("<div class='section-title'>Resumo por Ativo</div>",
                    unsafe_allow_html=True)
        if not summary.empty:
            display_summary = summary.copy()
            display_summary.index.name = "Ativo"
            display_summary.columns = [
                "Retorno Total (%)", "Volatilidade Anual (%)",
                "Retorno Médio Diário (%)", "Max Drawdown (%)",
                "Sharpe Ratio", "Setor",
            ]

            def _style_row(val):
                if isinstance(val, (int, float)):
                    return "color:#00e676" if val > 0 else ("color:#ff5252" if val < 0 else "")
                return ""

            st.dataframe(
                display_summary.style.applymap(_style_row).format("{:.2f}", subset=display_summary.select_dtypes("number").columns),
                use_container_width=True,
                height=300,
            )


# ═══════════════════════════════════════════════════════════════
#  TAB 2 — ANÁLISE ESTATÍSTICA
# ═══════════════════════════════════════════════════════════════

with tab2:
    if returns.empty:
        st.warning("Sem dados de retornos.")
    else:
        col_left, col_right = st.columns([1.1, 0.9])

        with col_left:
            # ── Heatmap de Correlação de Pearson ─────────────────────────────
            st.markdown("<div class='section-title'>Correlação de Pearson — Retornos Diários</div>",
                        unsafe_allow_html=True)
            corr = analysis.pearson_correlation(returns)
            fig_corr = go.Figure(go.Heatmap(
                z=corr.values,
                x=corr.columns.tolist(),
                y=corr.index.tolist(),
                colorscale="RdBu_r",
                zmin=-1, zmax=1,
                text=corr.round(2).values,
                texttemplate="%{text}",
                hovertemplate="<b>%{y} × %{x}</b><br>r = %{z:.3f}<extra></extra>",
                colorbar=dict(title="r", tickfont=dict(color="#e0e0e0")),
            ))
            fig_corr.update_layout(
                **_PLOTLY_LAYOUT, height=420,
                xaxis=dict(tickfont=dict(size=10)),
                yaxis=dict(tickfont=dict(size=10)),
            )
            st.plotly_chart(fig_corr, use_container_width=True)

            # Interpretação ANOVA
            if not summary.empty and "setor" in summary.columns:
                anova = analysis.anova_by_sector(summary)
                sig = anova.get("significativo", False)
                st.info(
                    f"**ANOVA (retorno por setor):** F = {anova['f_stat']} | "
                    f"p-valor = {anova['p_value']} → "
                    f"{'✅ Diferença significativa entre setores (p < 0,05)' if sig else '⚠ Sem diferença significativa (p ≥ 0,05)'}"
                )

        with col_right:
            # ── Box Plot: Distribuição de Retornos por Setor ─────────────────
            st.markdown("<div class='section-title'>Distribuição de Retornos Diários por Setor</div>",
                        unsafe_allow_html=True)
            ret_long = returns.stack().reset_index()
            ret_long.columns = ["data", "ticker", "retorno"]
            ret_long["setor"] = ret_long["ticker"].map(etl.SECTOR_MAP)
            ret_long = ret_long[ret_long["setor"].isin(sectors)]

            fig_box = go.Figure()
            for setor in sorted(ret_long["setor"].dropna().unique()):
                vals = ret_long[ret_long["setor"] == setor]["retorno"].dropna() * 100
                fig_box.add_trace(go.Box(
                    y=vals,
                    name=setor,
                    marker_color=SECTOR_COLOR.get(setor, "#aaa"),
                    boxmean="sd",
                    hoverinfo="y+name",
                ))
            fig_box.update_layout(
                **_PLOTLY_LAYOUT, height=420,
                yaxis=dict(gridcolor="#1e2533", title="Retorno Diário (%)"),
                showlegend=False,
            )
            st.plotly_chart(fig_box, use_container_width=True)

        st.divider()
        col_c, col_d = st.columns(2)

        with col_c:
            # ── Histograma: Distribuição de Retornos ─────────────────────────
            st.markdown("<div class='section-title'>Distribuição de Retornos — Histograma</div>",
                        unsafe_allow_html=True)
            ticker_sel = st.selectbox("Ativo para histograma", options=returns.columns.tolist(), key="hist_sel")
            r = returns[ticker_sel].dropna() * 100
            fig_hist = go.Figure()
            fig_hist.add_trace(go.Histogram(
                x=r, nbinsx=50,
                marker_color=TICKER_COLOR.get(ticker_sel, "#2196F3"),
                opacity=0.8, name="Frequência",
                hovertemplate="Retorno: %{x:.2f}%<br>Freq: %{y}<extra></extra>",
            ))
            fig_hist.add_vline(x=r.mean(), line_dash="dash", line_color="#ff9800",
                               annotation_text=f"μ={r.mean():.2f}%", annotation_position="top right")
            fig_hist.add_vline(x=0, line_dash="dot", line_color="#555")
            fig_hist.update_layout(
                **_PLOTLY_LAYOUT, height=300,
                xaxis=dict(gridcolor="#1e2533", title="Retorno Diário (%)"),
                yaxis=dict(gridcolor="#1e2533", title="Frequência"),
            )
            st.plotly_chart(fig_hist, use_container_width=True)

        with col_d:
            # ── Análise de Quartis ────────────────────────────────────────────
            st.markdown("<div class='section-title'>Análise de Quartis — Retorno Total</div>",
                        unsafe_allow_html=True)
            if not summary.empty:
                q_table = analysis.quartile_analysis(summary["retorno_total_pct"])
                st.dataframe(
                    q_table.style.format({"Valor": "{:.2f}%"}),
                    use_container_width=True, height=260,
                )
                # Identificar em qual quartil cada ativo está
                q1 = summary["retorno_total_pct"].quantile(0.25)
                q3 = summary["retorno_total_pct"].quantile(0.75)
                top_q = summary[summary["retorno_total_pct"] >= q3]["retorno_total_pct"]
                bot_q = summary[summary["retorno_total_pct"] <= q1]["retorno_total_pct"]
                st.success(f"**Q4 (top 25%):** {', '.join(top_q.index)}")
                st.error(f"**Q1 (bottom 25%):** {', '.join(bot_q.index)}")

        # ── Outliers ──────────────────────────────────────────────────────────
        st.markdown("<div class='section-title'>Detecção de Outliers (IQR e Z-Score)</div>",
                    unsafe_allow_html=True)
        if not summary.empty:
            outliers_df = analysis.outlier_summary(summary)
            if outliers_df.empty:
                st.success("Nenhum outlier detectado nos ativos selecionados.")
            else:
                st.dataframe(outliers_df, use_container_width=True, height=200)
                st.caption(
                    "IQR: valores fora de [Q1 − 1,5×IQR, Q3 + 1,5×IQR]  |  "
                    "Z-Score: |z| > 3,0"
                )


# ═══════════════════════════════════════════════════════════════
#  TAB 3 — SENTIMENTO DE MERCADO (BÔNUS)
# ═══════════════════════════════════════════════════════════════

with tab3:
    st.markdown(
        "<div class='section-title'>Análise de Sentimento — Léxico Financeiro em Português</div>",
        unsafe_allow_html=True,
    )
    st.caption(
        "Score calculado por léxico financeiro: palavras positivas (alta, lucro, recorde…) "
        "vs negativas (queda, prejuízo, crise…). Intervalo: −1,0 (bearish) a +1,0 (bullish)."
    )

    news_df = data["news"]
    if news_df.empty:
        st.warning("Sem dados de notícias disponíveis.")
    else:
        sentiment = analysis.sentiment_summary(news_df)

        # ── KPIs de Sentimento ────────────────────────────────────────────────
        ks1, ks2, ks3, ks4 = st.columns(4)
        _kpi(ks1, "Manchetes Positivas", sentiment["positivas"], "bullish", "kpi-pos")
        _kpi(ks2, "Manchetes Negativas", sentiment["negativas"], "bearish", "kpi-neg")
        _kpi(ks3, "Manchetes Neutras", sentiment["neutras"], "neutro", "kpi-neu")
        _kpi(ks4, "Score Médio", f"{sentiment['score_medio']:+.3f}",
             sentiment["humor"],
             "kpi-pos" if sentiment["score_medio"] > 0 else "kpi-neg")

        st.markdown("")
        col_s1, col_s2 = st.columns([1.2, 0.8])

        with col_s1:
            # ── Feed de Notícias ──────────────────────────────────────────────
            st.markdown("<div class='section-title'>Feed de Notícias</div>",
                        unsafe_allow_html=True)
            for _, row in news_df.head(15).iterrows():
                badge_cls = {
                    "Positivo": "badge-pos",
                    "Negativo": "badge-neg",
                }.get(row.get("sentimento", ""), "badge-neu")
                label = row.get("sentimento", "Neutro")
                score_val = row.get("score", 0.0)
                st.markdown(
                    f"<div style='padding:8px 0; border-bottom:1px solid #1e2533;'>"
                    f"<span class='{badge_cls}'>{label} {score_val:+.2f}</span> "
                    f"<span style='color:#e0e0e0; font-size:13px; margin-left:8px'>"
                    f"{row.get('titulo','')}</span></div>",
                    unsafe_allow_html=True,
                )

        with col_s2:
            # ── Gráfico de Pizza: Distribuição de Sentimento ──────────────────
            st.markdown("<div class='section-title'>Distribuição do Sentimento</div>",
                        unsafe_allow_html=True)
            pie_data = pd.DataFrame({
                "Sentimento": ["Positivo", "Negativo", "Neutro"],
                "Contagem":   [sentiment["positivas"], sentiment["negativas"], sentiment["neutras"]],
            })
            fig_pie = go.Figure(go.Pie(
                labels=pie_data["Sentimento"],
                values=pie_data["Contagem"],
                marker_colors=["#00e676", "#ff5252", "#64b5f6"],
                hole=0.45,
                textinfo="label+percent",
                hovertemplate="<b>%{label}</b><br>%{value} manchetes (%{percent})<extra></extra>",
            ))
            fig_pie.update_layout(
                **_PLOTLY_LAYOUT, height=300,
                showlegend=False,
                annotations=[dict(
                    text=sentiment["humor"],
                    x=0.5, y=0.5,
                    font_size=14,
                    font_color="#e0e0e0",
                    showarrow=False,
                )],
            )
            st.plotly_chart(fig_pie, use_container_width=True)

            # ── Gauge de Sentimento ───────────────────────────────────────────
            st.markdown("<div class='section-title'>Termômetro do Mercado</div>",
                        unsafe_allow_html=True)
            score = sentiment["score_medio"]
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number+delta",
                value=score,
                delta={"reference": 0, "valueformat": ".3f"},
                number={"valueformat": ".3f", "font": {"color": "#e0e0e0"}},
                gauge={
                    "axis": {"range": [-1, 1], "tickcolor": "#8892a4"},
                    "bar":  {"color": "#64b5f6"},
                    "steps": [
                        {"range": [-1, -0.1], "color": "#b71c1c"},
                        {"range": [-0.1, 0.1], "color": "#1a237e"},
                        {"range": [0.1, 1],    "color": "#1b5e20"},
                    ],
                    "threshold": {
                        "line": {"color": "#fff", "width": 3},
                        "thickness": 0.75,
                        "value": score,
                    },
                },
            ))
            fig_gauge.update_layout(**_PLOTLY_LAYOUT, height=200)
            st.plotly_chart(fig_gauge, use_container_width=True)


# ═══════════════════════════════════════════════════════════════
#  TAB 4 — MACHINE LEARNING (BÔNUS)
# ═══════════════════════════════════════════════════════════════

with tab4:
    st.markdown(
        "<div class='section-title'>Previsão de Direção de Preço — Random Forest Classifier</div>",
        unsafe_allow_html=True,
    )
    st.caption(
        "Features: retornos defasados (5, 10, 21d), volatilidade histórica, "
        "razão MA20/MA50 e RSI(14). **Target:** preço sobe em 5 pregões? (1/0). "
        "Split temporal 75% treino / 25% teste para evitar data leakage."
    )

    if prices.empty:
        st.warning("Sem dados de preços para treinar o modelo.")
    else:
        ml_ticker = st.selectbox(
            "Ativo para treinar o modelo",
            options=[t for t in selected if t in prices.columns],
            key="ml_ticker",
        )

        if st.button("🚀 Treinar Modelo", type="primary"):
            with st.spinner(f"Treinando Random Forest para {ml_ticker}..."):
                result = analysis.train_model(prices, ml_ticker)
            st.session_state["ml_result"] = result
            st.session_state["ml_ticker"] = ml_ticker

        if "ml_result" in st.session_state:
            res    = st.session_state["ml_result"]
            ticker = st.session_state.get("ml_ticker", ml_ticker)
            acc    = res["accuracy"]

            # ── KPIs do Modelo ────────────────────────────────────────────────
            mk1, mk2, mk3 = st.columns(3)
            _kpi(mk1, "Acurácia no Teste", f"{acc}%",
                 "Direção correta", "kpi-pos" if acc > 55 else "kpi-neg")
            _kpi(mk2, "Algoritmo", "Random Forest",
                 "200 árvores, depth=6", "kpi-neu")
            _kpi(mk3, "Split Temporal", "75 / 25",
                 "sem data leakage", "kpi-neu")

            st.markdown("")
            col_m1, col_m2 = st.columns(2)

            with col_m1:
                # ── Importância das Features ──────────────────────────────────
                st.markdown("<div class='section-title'>Importância das Features</div>",
                            unsafe_allow_html=True)
                imp = res["importances"].reset_index()
                imp.columns = ["feature", "importance"]
                imp_labels = {
                    "ret_5d": "Retorno 5d", "ret_10d": "Retorno 10d",
                    "ret_21d": "Retorno 21d", "vol_21d": "Volatilidade 21d",
                    "ma_ratio": "Razão MA20/MA50", "rsi": "RSI(14)",
                }
                imp["feature"] = imp["feature"].map(imp_labels)
                fig_imp = go.Figure(go.Bar(
                    x=imp["importance"],
                    y=imp["feature"],
                    orientation="h",
                    marker_color=TICKER_COLOR.get(ticker, "#2196F3"),
                    text=imp["importance"].apply(lambda v: f"{v:.3f}"),
                    textposition="outside",
                ))
                fig_imp.update_layout(
                    **_PLOTLY_LAYOUT, height=320,
                    xaxis=dict(gridcolor="#1e2533", title="Importância"),
                    yaxis=dict(gridcolor="rgba(0,0,0,0)"),
                )
                st.plotly_chart(fig_imp, use_container_width=True)

            with col_m2:
                # ── Acurácia Acumulada no Período de Teste ────────────────────
                st.markdown("<div class='section-title'>Acurácia Acumulada no Período de Teste</div>",
                            unsafe_allow_html=True)
                tdf = res["test_df"].copy()
                tdf["acc_cumulativa"] = tdf["correto"].expanding().mean() * 100

                fig_acc = go.Figure()
                fig_acc.add_trace(go.Scatter(
                    x=tdf.index,
                    y=tdf["acc_cumulativa"],
                    mode="lines",
                    name="Acurácia cumulativa",
                    line=dict(color=TICKER_COLOR.get(ticker, "#2196F3"), width=2),
                    fill="tozeroy",
                    fillcolor=f"rgba(33,150,243,0.15)",
                ))
                fig_acc.add_hline(y=50, line_dash="dash", line_color="#ff5252",
                                  annotation_text="Random (50%)", annotation_position="bottom right")
                fig_acc.update_layout(
                    **_PLOTLY_LAYOUT, height=320,
                    xaxis=dict(gridcolor="#1e2533"),
                    yaxis=dict(gridcolor="#1e2533", title="Acurácia (%)", range=[0, 100]),
                )
                st.plotly_chart(fig_acc, use_container_width=True)

            # ── Preço Real + Sinal do Modelo ──────────────────────────────────
            st.markdown("<div class='section-title'>Sinal do Modelo × Preço Real</div>",
                        unsafe_allow_html=True)
            tdf_price = tdf.join(prices[[ticker]])
            tdf_correct   = tdf_price[tdf_price["correto"] == 1]
            tdf_incorrect = tdf_price[tdf_price["correto"] == 0]

            fig_signal = go.Figure()
            fig_signal.add_trace(go.Scatter(
                x=tdf_price.index, y=tdf_price[ticker],
                mode="lines", name="Preço",
                line=dict(color="#e0e0e0", width=1.5),
            ))
            fig_signal.add_trace(go.Scatter(
                x=tdf_correct.index, y=tdf_correct[ticker],
                mode="markers", name="Acerto",
                marker=dict(color="#00e676", size=5, symbol="circle"),
            ))
            fig_signal.add_trace(go.Scatter(
                x=tdf_incorrect.index, y=tdf_incorrect[ticker],
                mode="markers", name="Erro",
                marker=dict(color="#ff5252", size=5, symbol="x"),
            ))
            fig_signal.update_layout(
                **_PLOTLY_LAYOUT, height=300,
                xaxis=dict(gridcolor="#1e2533"),
                yaxis=dict(gridcolor="#1e2533", title="Preço (R$)"),
                hovermode="x unified",
            )
            st.plotly_chart(fig_signal, use_container_width=True)

            # Matriz de classificação simplificada
            report = res["report"]
            st.markdown("**Relatório de Classificação:**")
            st.json({
                "Classe 0 (Cai)":   {k: round(v, 3) for k, v in report.get("0", {}).items() if k != "support"},
                "Classe 1 (Sobe)":  {k: round(v, 3) for k, v in report.get("1", {}).items() if k != "support"},
                "Acurácia Geral":   round(report.get("accuracy", 0), 3),
            })
