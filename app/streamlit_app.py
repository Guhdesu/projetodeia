"""Educa.ai - Sistema Inteligente de Previsao e Prevencao da Evasao Escolar."""

from pathlib import Path
import sys

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from evasao_escolar.config import FEATURE_COLUMNS, MODEL_DIR
from evasao_escolar.model import load_model, save_model, train_final_model
from evasao_escolar.sample_data import make_sample_dataset
from evasao_escolar.analytics import compute_summary_stats
from evasao_escolar.recommendations import get_all_policies

# ---------------------------------------------------------------------------
# CSS customizado
# ---------------------------------------------------------------------------

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

* { font-family: 'Inter', sans-serif; }

.main .block-container {
    padding-top: 2rem;
    max-width: 1200px;
}

/* Hero */
.hero-title {
    font-size: 3rem;
    font-weight: 800;
    background: linear-gradient(135deg, #6C63FF 0%, #00D4AA 50%, #4ECDC4 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin-bottom: 0.5rem;
    line-height: 1.2;
}

.hero-subtitle {
    font-size: 1.2rem;
    color: #A0AEC0;
    margin-bottom: 2rem;
    font-weight: 300;
}

/* Metric Cards */
.metric-card {
    background: linear-gradient(135deg, #1A1F2E 0%, #2D3348 100%);
    border: 1px solid rgba(108, 99, 255, 0.2);
    border-radius: 16px;
    padding: 1.5rem;
    text-align: center;
    transition: all 0.3s ease;
    box-shadow: 0 4px 15px rgba(0, 0, 0, 0.2);
}

.metric-card:hover {
    border-color: rgba(108, 99, 255, 0.5);
    transform: translateY(-2px);
    box-shadow: 0 8px 25px rgba(108, 99, 255, 0.15);
}

.metric-value {
    font-size: 2.2rem;
    font-weight: 700;
    background: linear-gradient(135deg, #6C63FF, #00D4AA);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}

.metric-label {
    font-size: 0.85rem;
    color: #A0AEC0;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-top: 0.5rem;
}

.metric-icon {
    font-size: 2rem;
    margin-bottom: 0.5rem;
}

/* Feature cards */
.feature-card {
    background: linear-gradient(135deg, #1A1F2E 0%, #252B3B 100%);
    border: 1px solid rgba(108, 99, 255, 0.15);
    border-radius: 12px;
    padding: 1.5rem;
    margin-bottom: 1rem;
    transition: all 0.3s ease;
}

.feature-card:hover {
    border-color: rgba(0, 212, 170, 0.4);
}

.feature-card h3 {
    color: #6C63FF;
    margin-bottom: 0.5rem;
    font-size: 1.1rem;
}

.feature-card p {
    color: #CBD5E0;
    font-size: 0.9rem;
    line-height: 1.6;
}

/* Badges */
.badge {
    display: inline-block;
    padding: 0.25rem 0.75rem;
    border-radius: 20px;
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.5px;
    margin-right: 0.5rem;
}

.badge-purple { background: rgba(108, 99, 255, 0.2); color: #6C63FF; }
.badge-teal { background: rgba(0, 212, 170, 0.2); color: #00D4AA; }
.badge-red { background: rgba(255, 107, 107, 0.2); color: #FF6B6B; }
.badge-yellow { background: rgba(255, 230, 109, 0.2); color: #FFE66D; }
.badge-green { background: rgba(78, 205, 196, 0.2); color: #4ECDC4; }

/* Recommendation cards */
.rec-card {
    background: linear-gradient(135deg, #1A1F2E 0%, #252B3B 100%);
    border-left: 4px solid #6C63FF;
    border-radius: 0 12px 12px 0;
    padding: 1.5rem;
    margin-bottom: 1rem;
}

.rec-card h4 {
    color: #FAFAFA;
    margin-bottom: 0.5rem;
}

.rec-card .evidencia {
    color: #718096;
    font-style: italic;
    font-size: 0.85rem;
    margin-top: 0.75rem;
    padding-top: 0.75rem;
    border-top: 1px solid rgba(255, 255, 255, 0.05);
}

/* Progress bar */
.impact-bar {
    background: rgba(255, 255, 255, 0.1);
    border-radius: 10px;
    height: 8px;
    margin-top: 0.5rem;
    overflow: hidden;
}

.impact-bar-fill {
    height: 100%;
    border-radius: 10px;
    background: linear-gradient(90deg, #6C63FF, #00D4AA);
    transition: width 0.5s ease;
}

/* Risk gauge colors */
.risk-low { color: #4ECDC4; }
.risk-medium { color: #FFE66D; }
.risk-high { color: #FF6B6B; }

/* Section headers */
.section-header {
    font-size: 1.5rem;
    font-weight: 700;
    color: #FAFAFA;
    margin: 2rem 0 1rem 0;
    padding-bottom: 0.5rem;
    border-bottom: 2px solid rgba(108, 99, 255, 0.3);
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0E1117 0%, #1A1F2E 100%);
}

/* Hide default header */
header[data-testid="stHeader"] {
    background: rgba(14, 17, 23, 0.8);
    backdrop-filter: blur(10px);
}

/* Tab styling */
.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
}

.stTabs [data-baseweb="tab"] {
    border-radius: 8px;
    padding: 8px 16px;
}
</style>
"""


@st.cache_resource
def get_model():
    """Carrega ou treina o modelo de previsao de evasao."""
    model_path = MODEL_DIR / "evasao_model.joblib"
    if model_path.exists():
        return load_model(model_path)

    sample = make_sample_dataset()
    model = train_final_model(sample, use_smote=True)
    save_model(model, model_path)
    return model


def _is_sample_model():
    """Verifica se o modelo foi treinado com dados sinteticos."""
    model_path = MODEL_DIR / "evasao_model.joblib"
    return not model_path.exists()


@st.cache_data
def get_dataset():
    """Retorna o dataset de amostra para analises."""
    return make_sample_dataset()


def inject_css():
    """Injeta o CSS customizado na pagina."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def render_metric_card(icon, value, label):
    """Renderiza um card de metrica estilizado."""
    return f"""
    <div class="metric-card">
        <div class="metric-icon">{icon}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-label">{label}</div>
    </div>
    """


def main():
    st.set_page_config(
        page_title="Educa.ai — Previsao de Evasao Escolar",
        page_icon="🎓",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    inject_css()

    # Sidebar
    with st.sidebar:
        st.markdown("# 🎓 Educa.ai")
        st.markdown(
            '<p style="color: #A0AEC0; font-size: 0.9rem;">'
            "Sistema inteligente de previsao e prevencao da evasao escolar"
            "</p>",
            unsafe_allow_html=True,
        )
        st.divider()

        used_sample = _is_sample_model()
        _model = get_model()
        if used_sample:
            st.info("🔬 Modelo demonstrativo treinado com amostra sintetica.")

        st.markdown(
            '<p style="color: #718096; font-size: 0.8rem;">'
            "📊 Modelo: Random Forest + SMOTE<br>"
            "📁 Dataset: 2.500 amostras sinteticas<br>"
            "🎯 Baseado no Censo Escolar INEP"
            "</p>",
            unsafe_allow_html=True,
        )
        st.divider()
        st.markdown(
            '<p style="color: #4A5568; font-size: 0.75rem;">'
            "Desenvolvido para a disciplina de IA — UNIFAP"
            "</p>",
            unsafe_allow_html=True,
        )

    # Hero section
    st.markdown('<h1 class="hero-title">Educa.ai</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="hero-subtitle">'
        "Plataforma inteligente que utiliza aprendizado de maquina para prever "
        "o risco de evasao escolar e recomendar politicas publicas baseadas em "
        "evidencias para manter os alunos na escola."
        "</p>",
        unsafe_allow_html=True,
    )

    # Metrics
    df = get_dataset()
    stats = compute_summary_stats(df)
    all_policies = get_all_policies()

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.markdown(
            render_metric_card("👥", f"{stats['total_alunos']:,}", "Total de Alunos"),
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            render_metric_card("⚠️", f"{stats['taxa_evasao']:.1%}", "Taxa de Evasao"),
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            render_metric_card(
                "📊", f"{stats['distorcao_media']:.1f}", "Distorcao Media"
            ),
            unsafe_allow_html=True,
        )
    with col4:
        st.markdown(
            render_metric_card("📋", f"{len(all_policies)}", "Politicas Disponiveis"),
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)
    st.divider()

    # Feature sections
    st.markdown(
        '<div class="section-header">🧭 Explore a Plataforma</div>',
        unsafe_allow_html=True,
    )

    col1, col2 = st.columns(2)

    with col1:
        st.markdown(
            """
            <div class="feature-card">
                <h3>📊 Visao Geral</h3>
                <p>Dashboard completo com distribuicao de risco, metricas do modelo
                e analises por perfil demografico.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            <div class="feature-card">
                <h3>📈 Analise de Fatores</h3>
                <p>Explore os fatores que mais influenciam a evasao escolar,
                com visualizacoes interativas e perfis de vulnerabilidade.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            <div class="feature-card">
                <h3>🧪 Simulador de Impacto</h3>
                <p>Simule o efeito de politicas publicas sobre toda a populacao
                estudantil e veja quantos alunos seriam beneficiados.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col2:
        st.markdown(
            """
            <div class="feature-card">
                <h3>🔍 Analise Individual</h3>
                <p>Insira os dados de um aluno e receba a previsao de risco,
                explicacao dos fatores e recomendacoes de intervencao personalizadas.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            <div class="feature-card">
                <h3>📋 Politicas Publicas</h3>
                <p>Catalogo completo de politicas publicas e intervencoes
                educacionais com evidencias de eficacia e estimativa de impacto.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown(
            """
            <div class="feature-card">
                <h3>🤖 Inteligencia Artificial</h3>
                <p>Modelo de Machine Learning treinado com dados do Censo Escolar
                INEP, utilizando Random Forest com SMOTE para balanceamento.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.divider()

    # About section
    st.markdown(
        '<div class="section-header">ℹ️ Sobre o Projeto</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="feature-card">
            <p>O <strong>Educa.ai</strong> e um projeto desenvolvido para a disciplina de
            Inteligencia Artificial da <strong>UNIFAP</strong> (Universidade Federal do Amapa).
            O sistema utiliza dados do <strong>Censo Escolar do INEP</strong> (2022-2023)
            para treinar um modelo preditivo de evasao escolar no ensino medio publico.</p>
            <br>
            <p>A partir da identificacao dos <strong>fatores de risco</strong>, o sistema
            propoe <strong>politicas publicas e intervencoes</strong> baseadas em evidencias
            que podem reduzir as chances de evasao, contribuindo para a tomada de decisao
            de gestores educacionais.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
