from pathlib import Path
import sys

import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from evasao_escolar.config import FEATURE_COLUMNS, MODEL_DIR
from evasao_escolar.explain import explain_prediction, predict_risk
from evasao_escolar.model import load_model, save_model, train_final_model
from evasao_escolar.sample_data import make_sample_dataset


@st.cache_resource
def get_model():
    model_path = MODEL_DIR / "evasao_model.joblib"
    if model_path.exists():
        return load_model(model_path), False

    sample = make_sample_dataset()
    model = train_final_model(sample, use_smote=True)
    save_model(model, model_path)
    return model, True


def build_student_row() -> pd.DataFrame:
    col1, col2 = st.columns(2)

    with col1:
        idade = st.number_input("Idade", min_value=10, max_value=30, value=17)
        serie = st.selectbox("Serie", [1, 2, 3], index=1)
        localizacao = st.selectbox("Localizacao da escola", ["urbana", "rural"])
        dependencia = st.selectbox("Dependencia administrativa", ["federal", "estadual", "municipal"])

    with col2:
        distorcao = st.number_input("Distorcao idade-serie", min_value=0, max_value=10, value=1)
        reprovacoes = st.number_input("Historico de reprovacoes", min_value=0, max_value=10, value=1)
        faixa = st.selectbox("Faixa etaria", ["ate_15", "16_17", "18_19", "20_mais"], index=1)
        situacao = st.selectbox("Situacao final em 2022", ["aprovado", "reprovado", "abandono", "transferido"])

    row = pd.DataFrame(
        [
            {
                "idade": idade,
                "serie": serie,
                "distorcao_idade_serie": distorcao,
                "historico_reprovacoes": reprovacoes,
                "faixa_etaria": faixa,
                "localizacao_escola": localizacao,
                "dependencia_administrativa": dependencia,
                "situacao_final_2022": situacao,
            }
        ]
    )

    return row[FEATURE_COLUMNS]


def main() -> None:
    st.set_page_config(page_title="Previsao de Evasao Escolar", layout="wide")
    st.title("Previsao de Evasao Escolar")

    model, used_sample = get_model()
    if used_sample:
        st.info("Modelo demonstrativo treinado com amostra sintetica. Substitua por dados processados do Censo Escolar para uso real.")

    row = build_student_row()

    if st.button("Calcular risco", type="primary"):
        risk = predict_risk(model, row)
        st.metric("Risco previsto de evasao", f"{risk:.1%}")

        explanation = explain_prediction(model, row)
        st.subheader("Principais fatores da predicao")
        st.dataframe(explanation, hide_index=True, use_container_width=True)


if __name__ == "__main__":
    main()
