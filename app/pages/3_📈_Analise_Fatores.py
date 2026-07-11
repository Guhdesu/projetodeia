"""
Educa.ai — Página 3: Análise de Fatores
Importância de features, subgrupos vulneráveis e distribuições por variável.
"""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from evasao_escolar.config import NUMERIC_FEATURES, CATEGORICAL_FEATURES, TARGET_COLUMN
from evasao_escolar.analytics import (
    compute_feature_importance,
    compute_risk_by_group,
    compute_vulnerability_profile,
    compute_risk_distribution,
)

# ---------------------------------------------------------------------------
# Reutiliza funções do app principal
# ---------------------------------------------------------------------------
sys.path.insert(0, str(PROJECT_ROOT / "app"))
from streamlit_app import inject_css, get_model, get_dataset

# ---------------------------------------------------------------------------
# CSS
# ---------------------------------------------------------------------------
inject_css()

COLORS = ["#6C63FF", "#00D4AA", "#FF6B6B", "#4ECDC4", "#FFE66D", "#A8E6CF"]
LABEL_MAP = {
    "sexo": "Sexo",
    "raca_cor": "Raça / Cor",
    "faixa_etaria": "Faixa Etária",
    "localizacao_escola": "Localização da Escola",
    "dependencia_administrativa": "Dep. Administrativa",
    "etapa_ensino": "Etapa de Ensino",
    "turno": "Turno",
    "regiao": "Região",
    "renda_per_capita_faixa": "Faixa de Renda",
    "escolaridade_pais": "Escol. dos Pais",
    "participacao_programas_sociais": "Prog. Sociais",
    "acesso_internet": "Internet",
    "trabalha": "Trabalha",
}

st.markdown(
    '<p class="gradient-header">📈 Análise de Fatores</p>',
    unsafe_allow_html=True,
)
st.markdown(
    '<p class="page-subtitle">'
    "Entenda quais variáveis mais influenciam o risco de evasão e identifique "
    "subgrupos em situação de maior vulnerabilidade."
    "</p>",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Dados
# ---------------------------------------------------------------------------
model = get_model()
df = get_dataset()
risk_df = compute_risk_distribution(model, df)

# ---------------------------------------------------------------------------
# 1. Importância das features
# ---------------------------------------------------------------------------
st.markdown("### 🏆 Importância das Variáveis")

importance_df = compute_feature_importance(model)

if importance_df is not None and not importance_df.empty:
    imp_sorted = importance_df.sort_values(
        "importance", ascending=True
    ).tail(15)

    fig_imp = go.Figure(
        go.Bar(
            x=imp_sorted["importance"],
            y=imp_sorted["feature"],
            orientation="h",
            marker=dict(
                color=imp_sorted["importance"],
                colorscale=[[0, "#6C63FF"], [1, "#00D4AA"]],
            ),
            text=[f"{v:.3f}" for v in imp_sorted["importance"]],
            textposition="outside",
        )
    )
    fig_imp.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        title="Top 15 — Importância das Variáveis (Feature Importance)",
        xaxis_title="Importância",
        yaxis_title="",
        height=500,
        font=dict(family="Inter"),
    )
    st.plotly_chart(fig_imp, use_container_width=True)
else:
    st.info("Não foi possível calcular a importância das features.")

st.divider()

# ---------------------------------------------------------------------------
# 2. Risco por variáveis categóricas
# ---------------------------------------------------------------------------
st.markdown("### 📊 Risco por Variáveis Categóricas")

available_cats = [c for c in CATEGORICAL_FEATURES if c in df.columns]

if available_cats:
    tabs = st.tabs([LABEL_MAP.get(c, c) for c in available_cats])

    for tab, col_name in zip(tabs, available_cats):
        with tab:
            group_df = compute_risk_by_group(model, df, col_name)
            x_col = "grupo" if "grupo" in group_df.columns else col_name
            y_col = "risco_medio" if "risco_medio" in group_df.columns else group_df.columns[1]

            fig = px.bar(
                group_df,
                x=x_col,
                y=y_col,
                color=x_col,
                color_discrete_sequence=COLORS,
                labels={x_col: LABEL_MAP.get(col_name, col_name), y_col: "Risco Medio"},
                title=f"Risco Medio por {LABEL_MAP.get(col_name, col_name)}",
                template="plotly_dark",
            )
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                showlegend=False,
                font=dict(family="Inter"),
            )
            st.plotly_chart(fig, use_container_width=True)
else:
    st.info("Nenhuma variável categórica disponível.")

st.divider()

# ---------------------------------------------------------------------------
# 3. Perfil de vulnerabilidade
# ---------------------------------------------------------------------------
st.markdown("### 🔴 Subgrupos Mais Vulneráveis")

vuln_df = compute_vulnerability_profile(model, df)

if vuln_df is not None and not vuln_df.empty:
    st.markdown(
        '<div class="glass-card">'
        "<p style='color:var(--text-muted);font-size:0.9rem;'>"
        "Os 10 subgrupos com maior risco médio de evasão. "
        "Cada linha representa uma combinação de características.</p>"
        "</div>",
        unsafe_allow_html=True,
    )
    st.dataframe(
        vuln_df.head(10),
        use_container_width=True,
        hide_index=True,
    )
else:
    st.info("Não foi possível calcular o perfil de vulnerabilidade.")

st.divider()

# ---------------------------------------------------------------------------
# 4. Correlação de features numéricas
# ---------------------------------------------------------------------------
st.markdown("### 🔗 Correlação entre Variáveis Numéricas")

available_nums = [c for c in NUMERIC_FEATURES if c in risk_df.columns]

if len(available_nums) >= 2:
    corr_cols = available_nums + (["risco_previsto"] if "risco_previsto" in risk_df.columns else [])
    corr_matrix = risk_df[corr_cols].corr()

    fig_corr = px.imshow(
        corr_matrix,
        text_auto=".2f",
        color_continuous_scale=["#FF6B6B", "#0E1117", "#4ECDC4"],
        title="Mapa de Correlação",
        template="plotly_dark",
        aspect="auto",
    )
    fig_corr.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        height=500,
        font=dict(family="Inter"),
    )
    st.plotly_chart(fig_corr, use_container_width=True)
else:
    st.info("Variáveis numéricas insuficientes para gerar a matriz de correlação.")

st.divider()

# ---------------------------------------------------------------------------
# 5. Distribuições numéricas por status de evasão
# ---------------------------------------------------------------------------
st.markdown("### 📉 Distribuição por Status de Evasão")

target = TARGET_COLUMN
if target in df.columns and available_nums:
    df_plot = df.copy()
    df_plot["status"] = df_plot[target].map({0: "Não evadido", 1: "Evadido"})

    selected_num = st.selectbox(
        "Selecione a variável numérica:",
        available_nums,
        format_func=lambda x: LABEL_MAP.get(x, x.replace("_", " ").title()),
    )

    fig_dist = px.histogram(
        df_plot,
        x=selected_num,
        color="status",
        barmode="overlay",
        color_discrete_map={"Não evadido": "#4ECDC4", "Evadido": "#FF6B6B"},
        labels={selected_num: LABEL_MAP.get(selected_num, selected_num), "status": "Status"},
        title=f"Distribuição de {LABEL_MAP.get(selected_num, selected_num)} por Status",
        template="plotly_dark",
        opacity=0.7,
        nbins=30,
    )
    fig_dist.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter"),
    )
    st.plotly_chart(fig_dist, use_container_width=True)
else:
    st.info("Coluna-alvo ou variáveis numéricas não encontradas.")

st.divider()
st.caption("Educa.ai · Análise de Fatores")
