"""
Educa.ai — Página 1: Visão Geral
Dashboard com indicadores-chave, distribuição de risco e desempenho do modelo.
"""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from evasao_escolar.analytics import (
    compute_risk_distribution,
    compute_model_metrics,
    compute_risk_by_group,
    compute_summary_stats,
)

# ---------------------------------------------------------------------------
# Reutiliza funções do app principal
# ---------------------------------------------------------------------------
sys.path.insert(0, str(PROJECT_ROOT / "app"))
from streamlit_app import inject_css, get_model, get_dataset

# ---------------------------------------------------------------------------
# CSS + configuração
# ---------------------------------------------------------------------------
inject_css()

COLORS = ["#6C63FF", "#00D4AA", "#FF6B6B", "#4ECDC4", "#FFE66D", "#A8E6CF"]
RISK_COLORS = {"baixo": "#4ECDC4", "medio": "#FFE66D", "alto": "#FF6B6B"}

st.markdown(
    '<p class="gradient-header">📊 Visão Geral</p>',
    unsafe_allow_html=True,
)
st.markdown(
    '<p class="page-subtitle">'
    "Panorama da base de alunos, distribuição de risco e desempenho do modelo preditivo."
    "</p>",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Dados
# ---------------------------------------------------------------------------
model = get_model()
df = get_dataset()
risk_df = compute_risk_distribution(model, df)
stats = compute_summary_stats(df)

total = len(risk_df)
taxa_evasao = stats.get("taxa_evasao", risk_df["risco_previsto"].mean()) if isinstance(stats, dict) else risk_df["risco_previsto"].mean()
risco_medio = risk_df["risco_previsto"].mean()
alto_risco = int((risk_df["faixa_risco"] == "alto").sum())

# ---------------------------------------------------------------------------
# Métricas
# ---------------------------------------------------------------------------
_metric_tpl = """
<div class="metric-card">
    <div class="metric-value">{value}</div>
    <div class="metric-label">{label}</div>
</div>
"""

c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown(_metric_tpl.format(value=f"{total:,}".replace(",", "."), label="Total de Alunos"), unsafe_allow_html=True)
with c2:
    st.markdown(_metric_tpl.format(value=f"{taxa_evasao*100:.1f}%", label="Taxa de Evasão"), unsafe_allow_html=True)
with c3:
    st.markdown(_metric_tpl.format(value=f"{risco_medio*100:.1f}%", label="Risco Médio"), unsafe_allow_html=True)
with c4:
    st.markdown(_metric_tpl.format(value=str(alto_risco), label="Alunos em Alto Risco"), unsafe_allow_html=True)

st.divider()

# ---------------------------------------------------------------------------
# Distribuição de risco
# ---------------------------------------------------------------------------
st.markdown("### 📉 Distribuição de Risco")

col_hist, col_pie = st.columns(2)

with col_hist:
    fig_hist = px.histogram(
        risk_df,
        x="risco_previsto",
        nbins=30,
        color_discrete_sequence=[COLORS[0]],
        labels={"risco_previsto": "Risco Previsto", "count": "Nº de Alunos"},
        title="Histograma de Risco Previsto",
        template="plotly_dark",
    )
    fig_hist.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter"),
        bargap=0.05,
    )
    st.plotly_chart(fig_hist, use_container_width=True)

with col_pie:
    counts = risk_df["faixa_risco"].value_counts().reset_index()
    counts.columns = ["Faixa de Risco", "Quantidade"]
    fig_pie = px.pie(
        counts,
        values="Quantidade",
        names="Faixa de Risco",
        color="Faixa de Risco",
        color_discrete_map=RISK_COLORS,
        title="Distribuição por Faixa de Risco",
        template="plotly_dark",
        hole=0.4,
    )
    fig_pie.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter"),
    )
    st.plotly_chart(fig_pie, use_container_width=True)

st.divider()

# ---------------------------------------------------------------------------
# Risco por grupos
# ---------------------------------------------------------------------------
st.markdown("### 🏫 Risco por Agrupamento")

group_cols = {
    "localizacao_escola": "Localização da Escola",
    "faixa_etaria": "Faixa Etária",
    "dependencia_administrativa": "Dependência Administrativa",
}

cols = st.columns(len(group_cols))

for idx, (col_name, label) in enumerate(group_cols.items()):
    if col_name not in risk_df.columns:
        continue
    group_df = compute_risk_by_group(model, df, col_name)
    with cols[idx]:
        x_col = "grupo" if "grupo" in group_df.columns else col_name
        y_col = "risco_medio" if "risco_medio" in group_df.columns else group_df.columns[1]
        fig = px.bar(
            group_df,
            x=x_col,
            y=y_col,
            color_discrete_sequence=[COLORS[idx % len(COLORS)]],
            labels={x_col: label, "risco_medio": "Risco Medio"},
            title=f"Risco por {label}",
            template="plotly_dark",
        )
        fig.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(family="Inter"),
        )
        st.plotly_chart(fig, use_container_width=True)

st.divider()

# ---------------------------------------------------------------------------
# Métricas do modelo
# ---------------------------------------------------------------------------
st.markdown("### 🎯 Desempenho do Modelo")

metrics = compute_model_metrics(model, df)

mc1, mc2, mc3 = st.columns(3)

metric_items = [
    ("Acurácia", metrics.get("accuracy", metrics.get("acuracia", 0))),
    ("F1-Score", metrics.get("f1", metrics.get("f1_score", 0))),
    ("AUC-ROC", metrics.get("auc_roc", metrics.get("roc_auc", 0))),
]

for col_obj, (name, val) in zip([mc1, mc2, mc3], metric_items):
    with col_obj:
        pct = val * 100 if val <= 1.0 else val
        color = "#4ECDC4" if pct >= 80 else ("#FFE66D" if pct >= 60 else "#FF6B6B")
        st.markdown(
            f"""
            <div class="glass-card" style="text-align:center;">
                <div style="font-size:2rem;font-weight:800;color:{color};">{pct:.1f}%</div>
                <div style="color:var(--text-muted);font-size:0.9rem;">{name}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.divider()
st.caption("Educa.ai · Visão Geral")
