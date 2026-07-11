"""
Educa.ai — Página 5: Simulador de Impacto
Simula o impacto de cenários de intervenção sobre toda a base de alunos.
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

from evasao_escolar.simulator import SCENARIOS, simulate_batch
from evasao_escolar.analytics import compute_risk_distribution, compute_risk_by_group
from evasao_escolar.config import CATEGORICAL_FEATURES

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

st.markdown(
    '<p class="gradient-header">🧪 Simulador de Impacto</p>',
    unsafe_allow_html=True,
)
st.markdown(
    '<p class="page-subtitle">'
    "Simule cenários de intervenção sobre toda a base de alunos e avalie o impacto "
    "projetado na redução do risco de evasão."
    "</p>",
    unsafe_allow_html=True,
)

model = get_model()
df = get_dataset()

# ---------------------------------------------------------------------------
# Seleção de cenário
# ---------------------------------------------------------------------------
if not SCENARIOS:
    st.warning("Nenhum cenário de intervenção cadastrado.")
    st.stop()

st.markdown("### ⚙️ Selecione o Cenário")

scenario_names = [s.nome for s in SCENARIOS]
selected_name = st.selectbox(
    "Cenário de intervenção",
    scenario_names,
    help="Escolha um cenário para simular seu impacto na base completa de alunos.",
)

selected_scenario = next(s for s in SCENARIOS if s.nome == selected_name)

# Descrição do cenário
st.markdown(
    f"""
    <div class="glass-card">
        <strong>{selected_scenario.nome}</strong><br/>
        <span style="color:var(--text-muted);font-size:0.9rem;">
            {selected_scenario.descricao}
        </span>
        <br/><br/>
        <strong>Alterações simuladas:</strong>
        <ul style="color:var(--text-muted);font-size:0.88rem;">
            {"".join(f"<li><code>{k}</code>: {v}</li>" for k, v in selected_scenario.alteracoes.items())}
        </ul>
        <span style="font-size:0.85rem;color:var(--accent);">
            💡 {getattr(selected_scenario, 'impacto_descricao', '')}
        </span>
    </div>
    """,
    unsafe_allow_html=True,
)

st.divider()

# ---------------------------------------------------------------------------
# Simulação
# ---------------------------------------------------------------------------
run_sim = st.button("🚀 Executar Simulação", type="primary", use_container_width=True)

if run_sim:
    with st.spinner("Simulando cenário para toda a base…"):
        result = simulate_batch(model, df, selected_scenario)

    if result is None:
        st.error("Erro ao executar a simulação.")
        st.stop()

    # Extrair metricas
    risco_antes = result.get("risco_medio_antes", 0)
    risco_depois = result.get("risco_medio_depois", 0)
    reducao = result.get("reducao_media", risco_antes - risco_depois)
    alunos_migrados = result.get("alunos_saindo_alto_risco", 0)
    riscos_originais = result.get("riscos_originais", None)
    riscos_simulados = result.get("riscos_simulados", None)

    # ---- Métricas ----
    st.markdown("### 📊 Resultados da Simulação")

    _metric_tpl = """
    <div class="metric-card">
        <div class="metric-value" style="{style}">{value}</div>
        <div class="metric-label">{label}</div>
    </div>
    """

    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown(
            _metric_tpl.format(
                value=f"{risco_antes*100:.1f}%",
                label="Risco Médio (Antes)",
                style="",
            ),
            unsafe_allow_html=True,
        )
    with m2:
        st.markdown(
            _metric_tpl.format(
                value=f"{risco_depois*100:.1f}%",
                label="Risco Médio (Depois)",
                style="background:linear-gradient(135deg,#4ECDC4,#00D4AA);-webkit-background-clip:text;-webkit-text-fill-color:transparent;",
            ),
            unsafe_allow_html=True,
        )
    with m3:
        st.markdown(
            _metric_tpl.format(
                value=f"-{abs(reducao)*100:.1f} p.p.",
                label="Redução Absoluta",
                style="background:linear-gradient(135deg,#4ECDC4,#00D4AA);-webkit-background-clip:text;-webkit-text-fill-color:transparent;",
            ),
            unsafe_allow_html=True,
        )
    with m4:
        st.markdown(
            _metric_tpl.format(
                value=str(alunos_migrados),
                label="Saíram do Alto Risco",
                style="",
            ),
            unsafe_allow_html=True,
        )

    st.divider()

    # ---- Histograma antes / depois ----
    st.markdown("### 📉 Distribuição de Risco: Antes vs Depois")

    # Preparar dados para o histograma sobreposto
    # Preparar dados para o histograma sobreposto
    if riscos_originais is not None and riscos_simulados is not None:
        s_antes = pd.Series(riscos_originais)
        s_depois = pd.Series(riscos_simulados)
    else:
        # Fallback
        s_antes = compute_risk_distribution(model, df)["risco_previsto"]
        s_depois = s_antes * (risco_depois / max(risco_antes, 1e-9))
        s_depois = s_depois.clip(0, 1)

    hist_df = pd.DataFrame(
        {
            "Risco": pd.concat([s_antes, s_depois], ignore_index=True),
            "Cenario": ["Antes"] * len(s_antes) + ["Depois"] * len(s_depois),
        }
    )

    fig_hist = px.histogram(
        hist_df,
        x="Risco",
        color="Cenario",
        barmode="overlay",
        color_discrete_map={"Antes": "#FF6B6B", "Depois": "#4ECDC4"},
        nbins=30,
        opacity=0.65,
        template="plotly_dark",
        title="Distribuicao de Risco — Antes vs Depois da Intervencao",
        labels={"Risco": "Risco Previsto", "count": "N. de Alunos"},
    )
    fig_hist.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter"),
    )
    st.plotly_chart(fig_hist, use_container_width=True)

    st.divider()

    # ---- Impacto por subgrupo ----
    st.markdown("### 🏫 Impacto por Subgrupo")

    available_cats = [c for c in CATEGORICAL_FEATURES if c in df.columns]
    if available_cats:
        group_var = st.selectbox(
            "Agrupar por:",
            available_cats,
            format_func=lambda x: x.replace("_", " ").title(),
        )

        # Risco antes por grupo
        risk_before = compute_risk_distribution(model, df)
        before_group = risk_before.groupby(group_var)["risco_previsto"].mean().reset_index()
        before_group.columns = [group_var, "risco_antes"]

        if riscos_simulados is not None:
            after_df = df.copy()
            after_df["risco_previsto"] = riscos_simulados
            after_group = after_df.groupby(group_var)["risco_previsto"].mean().reset_index()
            after_group.columns = [group_var, "risco_depois"]
        else:
            after_group = before_group.copy()
            after_group["risco_depois"] = after_group["risco_antes"] * (risco_depois / max(risco_antes, 1e-9))
            after_group = after_group[[group_var, "risco_depois"]]

        merged = before_group.merge(after_group, on=group_var, how="left")

        fig_group = go.Figure()
        fig_group.add_trace(
            go.Bar(
                name="Antes",
                x=merged[group_var],
                y=merged["risco_antes"] * 100,
                marker_color="#FF6B6B",
            )
        )
        fig_group.add_trace(
            go.Bar(
                name="Depois",
                x=merged[group_var],
                y=merged["risco_depois"] * 100,
                marker_color="#4ECDC4",
            )
        )
        fig_group.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            barmode="group",
            title=f"Risco Médio por {group_var.replace('_', ' ').title()} — Antes vs Depois",
            yaxis_title="Risco (%)",
            font=dict(family="Inter"),
        )
        st.plotly_chart(fig_group, use_container_width=True)

    st.divider()

    # ---- Card resumo ----
    st.markdown("### ✅ Resumo do Cenário")

    efetividade = abs(reducao) / max(risco_antes, 1e-9)
    efet_pct = min(efetividade * 100, 100)

    st.markdown(
        f"""
        <div class="glass-card" style="border-left: 4px solid #4ECDC4;">
            <h4 style="margin-top:0;">{selected_scenario.nome}</h4>
            <p style="color:var(--text-muted);">{selected_scenario.descricao}</p>
            <hr style="border-color:var(--border);"/>
            <p>
                <strong>Efetividade estimada:</strong>
                <span style="color:#4ECDC4;font-weight:700;">{efet_pct:.1f}%</span>
                de redução relativa no risco médio.
            </p>
            <p>
                <strong>{alunos_migrados}</strong> aluno(s) deixariam a faixa de alto risco
                com esta intervenção.
            </p>
            <div class="impact-bar-bg">
                <div class="impact-bar-fill" style="width:{efet_pct:.0f}%;"></div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.divider()
st.caption("Educa.ai · Simulador de Impacto")
