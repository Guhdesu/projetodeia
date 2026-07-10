"""
Educa.ai — Página 2: Análise Individual
Avaliação de risco de um aluno, explicabilidade, recomendações e simulação de cenários.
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

from evasao_escolar.config import FEATURE_COLUMNS, NUMERIC_FEATURES, CATEGORICAL_FEATURES
from evasao_escolar.explain import predict_risk, explain_prediction
from evasao_escolar.recommendations import get_recommendations
from evasao_escolar.simulator import simulate_all_scenarios, SCENARIOS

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
    '<p class="gradient-header">🔍 Análise Individual</p>',
    unsafe_allow_html=True,
)
st.markdown(
    '<p class="page-subtitle">'
    "Preencha os dados de um aluno para calcular o risco de evasão, "
    "entender os fatores e receber recomendações."
    "</p>",
    unsafe_allow_html=True,
)

model_obj = get_model()
if isinstance(model_obj, tuple):
    model = model_obj[0]
else:
    model = model_obj
df_sample = get_dataset()

# ---------------------------------------------------------------------------
# Mapeamentos de opções (baseado nos dados de amostra)
# ---------------------------------------------------------------------------
def _unique_sorted(col: str):
    if col in df_sample.columns:
        return sorted(df_sample[col].dropna().unique().tolist())
    return []

CAT_OPTIONS: dict[str, list] = {}
for c in CATEGORICAL_FEATURES:
    CAT_OPTIONS[c] = _unique_sorted(c)

LABEL_MAP = {
    "sexo": "Sexo",
    "raca_cor": "Raça / Cor",
    "faixa_etaria": "Faixa Etária",
    "localizacao_escola": "Localização da Escola",
    "dependencia_administrativa": "Dependência Administrativa",
    "etapa_ensino": "Etapa de Ensino",
    "turno": "Turno",
    "regiao": "Região",
    "renda_per_capita_faixa": "Faixa de Renda Per Capita",
    "escolaridade_pais": "Escolaridade dos Pais",
    "taxa_reprovacao": "Taxa de Reprovação",
    "nota_media": "Nota Média",
    "frequencia": "Frequência (%)",
    "horas_estudo_semana": "Horas de Estudo / Semana",
    "distancia_escola_km": "Distância até a Escola (km)",
    "participacao_programas_sociais": "Participa de Programas Sociais",
    "acesso_internet": "Acesso à Internet",
    "trabalha": "Trabalha",
    "defasagem_idade_serie": "Defasagem Idade-Série",
    "qtd_mudancas_escola": "Qtd. Mudanças de Escola",
    "taxa_distorcao_turma": "Taxa de Distorção da Turma",
    "ideb_escola": "IDEB da Escola",
}

def _label(col: str) -> str:
    return LABEL_MAP.get(col, col.replace("_", " ").title())

# ---------------------------------------------------------------------------
# Formulário de entrada
# ---------------------------------------------------------------------------
st.markdown("### 📝 Dados do Aluno")

with st.form("student_form"):
    # -- Categóricos --
    st.markdown("#### Dados Demográficos e Escolares")
    cat_cols = st.columns(3)
    cat_values: dict[str, str] = {}

    for idx, col_name in enumerate(CATEGORICAL_FEATURES):
        options = CAT_OPTIONS.get(col_name, ["N/A"])
        if not options:
            options = ["N/A"]
        with cat_cols[idx % 3]:
            cat_values[col_name] = st.selectbox(
                _label(col_name), options, key=f"cat_{col_name}"
            )

    st.markdown("#### Indicadores Numéricos")
    num_cols = st.columns(3)
    num_values: dict[str, float] = {}

    # Defaults razoáveis para cada feature numérica
    num_defaults = {
        "taxa_reprovacao": (0.0, 0.0, 1.0, 0.05),
        "nota_media": (6.0, 0.0, 10.0, 0.1),
        "frequencia": (80.0, 0.0, 100.0, 1.0),
        "horas_estudo_semana": (5.0, 0.0, 40.0, 0.5),
        "distancia_escola_km": (3.0, 0.0, 100.0, 0.5),
        "defasagem_idade_serie": (0.0, 0.0, 8.0, 1.0),
        "qtd_mudancas_escola": (0.0, 0.0, 10.0, 1.0),
        "taxa_distorcao_turma": (0.15, 0.0, 1.0, 0.01),
        "ideb_escola": (5.0, 0.0, 10.0, 0.1),
    }

    for idx, col_name in enumerate(NUMERIC_FEATURES):
        default, mn, mx, step = num_defaults.get(col_name, (0.0, 0.0, 100.0, 0.1))
        with num_cols[idx % 3]:
            num_values[col_name] = st.number_input(
                _label(col_name),
                min_value=mn,
                max_value=mx,
                value=default,
                step=step,
                key=f"num_{col_name}",
            )

    submitted = st.form_submit_button(
        "🚀 Calcular Risco", use_container_width=True, type="primary"
    )

# ---------------------------------------------------------------------------
# Resultados
# ---------------------------------------------------------------------------
if submitted:
    # Monta a row como Series
    row_data = {**cat_values, **num_values}
    student_row = pd.DataFrame([row_data])
    student_row = student_row.reindex(columns=FEATURE_COLUMNS, fill_value=0)

    risk = predict_risk(model, student_row)
    explanation = explain_prediction(model, student_row)

    st.divider()

    # ---- Gauge de risco ----
    st.markdown("### 🎯 Resultado da Análise")

    col_gauge, col_info = st.columns([2, 1])

    with col_gauge:
        gauge_color = (
            "#4ECDC4" if risk < 0.3 else ("#FFE66D" if risk < 0.6 else "#FF6B6B")
        )
        risk_label = "Baixo" if risk < 0.3 else ("Médio" if risk < 0.6 else "Alto")

        fig_gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=risk * 100,
                number={"suffix": "%", "font": {"size": 48, "family": "Inter"}},
                title={"text": "Risco de Evasão", "font": {"size": 18, "family": "Inter"}},
                gauge={
                    "axis": {"range": [0, 100], "tickwidth": 1},
                    "bar": {"color": gauge_color, "thickness": 0.3},
                    "bgcolor": "rgba(0,0,0,0)",
                    "steps": [
                        {"range": [0, 30], "color": "rgba(78,205,196,0.15)"},
                        {"range": [30, 60], "color": "rgba(255,230,109,0.15)"},
                        {"range": [60, 100], "color": "rgba(255,107,107,0.15)"},
                    ],
                    "threshold": {
                        "line": {"color": gauge_color, "width": 4},
                        "thickness": 0.8,
                        "value": risk * 100,
                    },
                },
            )
        )
        fig_gauge.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            height=320,
            font=dict(family="Inter"),
        )
        st.plotly_chart(fig_gauge, use_container_width=True)

    with col_info:
        badge_class = (
            "badge-green" if risk < 0.3 else ("badge-yellow" if risk < 0.6 else "badge-red")
        )
        st.markdown(
            f"""
            <div class="glass-card" style="text-align:center;margin-top:1rem;">
                <span class="badge {badge_class}" style="font-size:1rem;padding:0.4rem 1rem;">
                    {risk_label}
                </span>
                <p style="margin-top:1rem;color:var(--text-muted);font-size:0.9rem;">
                    O aluno apresenta risco <strong>{risk_label.lower()}</strong> de evasão
                    com uma probabilidade estimada de <strong>{risk*100:.1f}%</strong>.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.divider()

    # ---- Fatores de risco ----
    st.markdown("### 📊 Fatores que Influenciam o Risco")

    if explanation is not None and not explanation.empty:
        exp_sorted = explanation.sort_values("impacto", key=abs, ascending=True).tail(10)

        colors = [
            "#FF6B6B" if d == "aumenta" else "#4ECDC4"
            for d in exp_sorted.get("direcao", ["aumenta"] * len(exp_sorted))
        ]

        fig_factors = go.Figure(
            go.Bar(
                x=exp_sorted["impacto"],
                y=exp_sorted["fator"],
                orientation="h",
                marker_color=colors,
                text=[f"{v:+.3f}" for v in exp_sorted["impacto"]],
                textposition="outside",
            )
        )
        fig_factors.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            title="Impacto dos Fatores no Risco",
            xaxis_title="Impacto",
            yaxis_title="",
            height=400,
            font=dict(family="Inter"),
        )
        st.plotly_chart(fig_factors, use_container_width=True)

        with st.expander("📋 Tabela completa de fatores"):
            st.dataframe(
                explanation.sort_values("impacto", key=abs, ascending=False),
                use_container_width=True,
                hide_index=True,
            )
    else:
        st.info("Não foi possível gerar a explicação dos fatores.")

    st.divider()

    # ---- Recomendações ----
    st.markdown("### 💡 Recomendações Personalizadas")

    recommendations = get_recommendations(explanation, student_row)

    if recommendations:
        for rec in recommendations:
            nivel_badge = {
                "escola": "badge-purple",
                "rede": "badge-teal",
                "municipal": "badge-yellow",
                "estadual": "badge-green",
                "federal": "badge-red",
            }.get(rec.nivel_atuacao.lower() if hasattr(rec, "nivel_atuacao") else "", "badge-purple")

            prazo_badge = {
                "curto": "badge-green",
                "médio": "badge-yellow",
                "medio": "badge-yellow",
                "longo": "badge-red",
            }.get(rec.prazo.lower() if hasattr(rec, "prazo") else "", "badge-purple")

            impacto = getattr(rec, "impacto_estimado", 0.5)
            impacto_pct = int(impacto * 100) if impacto <= 1 else int(impacto)

            st.markdown(
                f"""
                <div class="rec-card">
                    <div class="rec-title">{rec.titulo}</div>
                    <div class="rec-desc">{rec.descricao}</div>
                    <span class="badge {nivel_badge}">{getattr(rec, 'nivel_atuacao', 'N/A')}</span>
                    <span class="badge {prazo_badge}">Prazo: {getattr(rec, 'prazo', 'N/A')}</span>
                    <span class="badge badge-purple">{getattr(rec, 'categoria', '')}</span>
                    <div class="impact-bar-bg" style="margin-top:0.6rem;">
                        <div class="impact-bar-fill" style="width:{impacto_pct}%;"></div>
                    </div>
                    <div style="font-size:0.78rem;color:var(--text-muted);margin-top:0.3rem;">
                        Impacto estimado: {impacto_pct}%
                    </div>
                    <div class="rec-evidence">📚 {getattr(rec, 'evidencia', '')}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        st.info("Nenhuma recomendação gerada para este perfil.")

    st.divider()

    # ---- Simulação de cenários ----
    st.markdown("### 🧪 Simulação de Cenários de Intervenção")

    scenarios_df = simulate_all_scenarios(model, student_row)

    if scenarios_df is not None and not scenarios_df.empty:
        # Tabela resumo
        st.dataframe(
            scenarios_df.style.format(
                {
                    col: "{:.1%}"
                    for col in scenarios_df.columns
                    if any(k in col for k in ["risco", "reducao"])
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

        # Gráfico comparativo
        fig_sc = go.Figure()

        nome_col = "cenario" if "cenario" in scenarios_df.columns else ("nome" if "nome" in scenarios_df.columns else scenarios_df.columns[0])
        risco_orig = "risco_original" if "risco_original" in scenarios_df.columns else None
        risco_sim = "risco_simulado" if "risco_simulado" in scenarios_df.columns else None

        if risco_orig and risco_sim:
            fig_sc.add_trace(
                go.Bar(
                    name="Risco Original",
                    x=scenarios_df[nome_col],
                    y=scenarios_df[risco_orig] * 100,
                    marker_color="#FF6B6B",
                )
            )
            fig_sc.add_trace(
                go.Bar(
                    name="Risco Simulado",
                    x=scenarios_df[nome_col],
                    y=scenarios_df[risco_sim] * 100,
                    marker_color="#4ECDC4",
                )
            )
            fig_sc.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                barmode="group",
                title="Comparação de Risco por Cenário",
                yaxis_title="Risco (%)",
                height=400,
                font=dict(family="Inter"),
            )
            st.plotly_chart(fig_sc, use_container_width=True)

            # Melhor cenário
            best_idx = scenarios_df["reducao_absoluta"].idxmax() if "reducao_absoluta" in scenarios_df.columns else 0
            best = scenarios_df.iloc[best_idx] if isinstance(best_idx, (int, np.integer)) else scenarios_df.loc[best_idx]

            st.markdown(
                f"""
                <div class="glass-card" style="border-left: 4px solid #4ECDC4;">
                    <strong>✅ Melhor cenário:</strong> {best.get(nome_col, 'N/A')}<br/>
                    <span style="color:var(--text-muted);">
                        Redução estimada de
                        <strong style="color:#4ECDC4;">
                            {best.get('reducao_absoluta', 0)*100:.1f} p.p.
                        </strong>
                        no risco de evasão.
                    </span>
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        st.info("Não foi possível simular cenários para este aluno.")

    st.divider()
    st.caption("Educa.ai · Análise Individual")
