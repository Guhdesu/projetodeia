"""
Educa.ai — Página 4: Políticas Públicas
Catálogo de intervenções baseadas em evidências para reduzir a evasão escolar.
"""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from evasao_escolar.recommendations import get_all_policies, filter_policies

# ---------------------------------------------------------------------------
# Reutiliza funções do app principal
# ---------------------------------------------------------------------------
sys.path.insert(0, str(PROJECT_ROOT / "app"))
from streamlit_app import inject_css

# ---------------------------------------------------------------------------
# CSS
# ---------------------------------------------------------------------------
inject_css()

COLORS = ["#6C63FF", "#00D4AA", "#FF6B6B", "#4ECDC4", "#FFE66D", "#A8E6CF"]

st.markdown(
    '<p class="gradient-header">📋 Políticas Públicas</p>',
    unsafe_allow_html=True,
)
st.markdown(
    '<p class="page-subtitle">'
    "Catálogo de intervenções e políticas públicas baseadas em evidências para "
    "combater a evasão escolar."
    "</p>",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Dados
# ---------------------------------------------------------------------------
all_policies = get_all_policies()

if not all_policies:
    st.warning("Nenhuma política cadastrada no sistema.")
    st.stop()

# Extrair opções únicas para filtros
all_niveis = sorted({getattr(p, "nivel_atuacao", "N/A") for p in all_policies})
all_prazos = sorted({getattr(p, "prazo", "N/A") for p in all_policies})
all_categorias = sorted({getattr(p, "categoria", "N/A") for p in all_policies})

# ---------------------------------------------------------------------------
# Filtros
# ---------------------------------------------------------------------------
st.markdown("### 🔎 Filtros")

fc1, fc2, fc3 = st.columns(3)

with fc1:
    sel_nivel = st.selectbox(
        "Nível de Atuação",
        ["Todos"] + all_niveis,
    )
with fc2:
    sel_prazo = st.selectbox(
        "Prazo",
        ["Todos"] + all_prazos,
    )
with fc3:
    sel_categoria = st.selectbox(
        "Categoria",
        ["Todos"] + all_categorias,
    )

# Aplicar filtros
filtered = filter_policies(
    all_policies,
    nivel=sel_nivel if sel_nivel != "Todos" else None,
    prazo=sel_prazo if sel_prazo != "Todos" else None,
    categoria=sel_categoria if sel_categoria != "Todos" else None,
)

st.divider()

# ---------------------------------------------------------------------------
# Métricas resumo
# ---------------------------------------------------------------------------
_metric_tpl = """
<div class="metric-card">
    <div class="metric-value">{value}</div>
    <div class="metric-label">{label}</div>
</div>
"""

# Contagens
cat_counts = {}
nivel_counts = {}
for p in filtered:
    cat = getattr(p, "categoria", "N/A")
    niv = getattr(p, "nivel_atuacao", "N/A")
    cat_counts[cat] = cat_counts.get(cat, 0) + 1
    nivel_counts[niv] = nivel_counts.get(niv, 0) + 1

mc1, mc2, mc3, mc4 = st.columns(4)
with mc1:
    st.markdown(_metric_tpl.format(value=str(len(filtered)), label="Políticas Encontradas"), unsafe_allow_html=True)
with mc2:
    st.markdown(_metric_tpl.format(value=str(len(cat_counts)), label="Categorias"), unsafe_allow_html=True)
with mc3:
    st.markdown(_metric_tpl.format(value=str(len(nivel_counts)), label="Níveis de Atuação"), unsafe_allow_html=True)
with mc4:
    avg_impact = 0
    impacts = [getattr(p, "impacto_estimado", 0) for p in filtered]
    if impacts:
        avg_impact = sum(impacts) / len(impacts)
    st.markdown(_metric_tpl.format(value=f"{avg_impact*100:.0f}%", label="Impacto Médio"), unsafe_allow_html=True)

st.divider()

# ---------------------------------------------------------------------------
# Gráfico: políticas por categoria e impacto
# ---------------------------------------------------------------------------
st.markdown("### 📊 Visão Analítica")

col_chart1, col_chart2 = st.columns(2)

with col_chart1:
    cat_df = pd.DataFrame(
        [{"Categoria": k, "Quantidade": v} for k, v in cat_counts.items()]
    )
    if not cat_df.empty:
        fig_cat = px.bar(
            cat_df,
            x="Categoria",
            y="Quantidade",
            color="Categoria",
            color_discrete_sequence=COLORS,
            title="Políticas por Categoria",
            template="plotly_dark",
        )
        fig_cat.update_layout(
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            showlegend=False,
            font=dict(family="Inter"),
        )
        st.plotly_chart(fig_cat, use_container_width=True)

with col_chart2:
    impact_data = []
    for p in filtered:
        impact_data.append(
            {
                "Política": getattr(p, "titulo", ""),
                "Impacto": getattr(p, "impacto_estimado", 0),
                "Categoria": getattr(p, "categoria", "N/A"),
            }
        )
    impact_df = pd.DataFrame(impact_data)

    if not impact_df.empty:
        impact_df = impact_df.sort_values("Impacto", ascending=True).tail(10)
        fig_imp = go.Figure(
            go.Bar(
                x=impact_df["Impacto"] * 100,
                y=impact_df["Política"],
                orientation="h",
                marker=dict(
                    color=impact_df["Impacto"],
                    colorscale=[[0, "#6C63FF"], [1, "#00D4AA"]],
                ),
                text=[f"{v*100:.0f}%" for v in impact_df["Impacto"]],
                textposition="outside",
            )
        )
        fig_imp.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            title="Top 10 — Impacto Estimado (%)",
            xaxis_title="Impacto (%)",
            yaxis_title="",
            height=400,
            font=dict(family="Inter"),
        )
        st.plotly_chart(fig_imp, use_container_width=True)

st.divider()

# ---------------------------------------------------------------------------
# Cards das políticas
# ---------------------------------------------------------------------------
st.markdown(f"### 📑 Catálogo ({len(filtered)} política{'s' if len(filtered) != 1 else ''})")

for pol in filtered:
    titulo = getattr(pol, "titulo", "Sem título")
    descricao = getattr(pol, "descricao", "")
    nivel = getattr(pol, "nivel_atuacao", "N/A")
    prazo = getattr(pol, "prazo", "N/A")
    impacto = getattr(pol, "impacto_estimado", 0)
    evidencia = getattr(pol, "evidencia", "")
    categoria = getattr(pol, "categoria", "N/A")
    publico = getattr(pol, "publico_alvo", "N/A")
    impacto_pct = int(impacto * 100) if impacto <= 1 else int(impacto)

    nivel_badge = {
        "escola": "badge-purple",
        "rede": "badge-teal",
        "municipal": "badge-yellow",
        "estadual": "badge-green",
        "federal": "badge-red",
    }.get(nivel.lower(), "badge-purple")

    prazo_badge = {
        "curto": "badge-green",
        "médio": "badge-yellow",
        "medio": "badge-yellow",
        "longo": "badge-red",
    }.get(prazo.lower(), "badge-purple")

    st.markdown(
        f"""
        <div class="rec-card">
            <div class="rec-title">{titulo}</div>
            <div class="rec-desc">{descricao}</div>
            <span class="badge {nivel_badge}">{nivel}</span>
            <span class="badge {prazo_badge}">Prazo: {prazo}</span>
            <span class="badge badge-purple">{categoria}</span>
            <span class="badge badge-teal">Público: {publico}</span>
            <div class="impact-bar-bg" style="margin-top:0.7rem;">
                <div class="impact-bar-fill" style="width:{impacto_pct}%;"></div>
            </div>
            <div style="font-size:0.78rem;color:var(--text-muted);margin-top:0.3rem;">
                Impacto estimado: {impacto_pct}%
            </div>
            <div class="rec-evidence">📚 {evidencia}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.divider()
st.caption("Educa.ai · Políticas Públicas")
