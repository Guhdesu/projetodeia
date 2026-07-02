from __future__ import annotations

import numpy as np
import pandas as pd

from .config import FEATURE_COLUMNS


def predict_risk(model, row: pd.DataFrame) -> float:
    probability = model.predict_proba(row[FEATURE_COLUMNS])[:, 1]
    return float(probability[0])


def explain_prediction(model, row: pd.DataFrame, background: pd.DataFrame | None = None) -> pd.DataFrame:
    classifier = model.named_steps.get("classifier")

    if hasattr(classifier, "feature_importances_"):
        return explain_with_importance(model, row)

    if background is not None:
        try:
            return explain_with_shap(model, row, background)
        except Exception:
            return explain_with_coefficients(model, row)

    return explain_with_coefficients(model, row)


def explain_with_importance(model, row: pd.DataFrame) -> pd.DataFrame:
    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]
    feature_names = preprocessor.get_feature_names_out()
    transformed_row = preprocessor.transform(row[FEATURE_COLUMNS])
    values = transformed_row.toarray()[0] if hasattr(transformed_row, "toarray") else transformed_row[0]
    contributions = values * classifier.feature_importances_

    return summarize_contributions(feature_names, contributions)


def explain_with_coefficients(model, row: pd.DataFrame) -> pd.DataFrame:
    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]
    feature_names = preprocessor.get_feature_names_out()
    transformed_row = preprocessor.transform(row[FEATURE_COLUMNS])
    values = transformed_row.toarray()[0] if hasattr(transformed_row, "toarray") else transformed_row[0]

    if not hasattr(classifier, "coef_"):
        contributions = np.zeros(len(feature_names))
    else:
        contributions = values * classifier.coef_[0]

    return summarize_contributions(feature_names, contributions)


def explain_with_shap(model, row: pd.DataFrame, background: pd.DataFrame) -> pd.DataFrame:
    import shap

    explainer = shap.Explainer(model.predict_proba, background[FEATURE_COLUMNS])
    shap_values = explainer(row[FEATURE_COLUMNS])
    contributions = shap_values.values[0, :, 1]

    return summarize_contributions(FEATURE_COLUMNS, contributions)


def summarize_contributions(feature_names, contributions) -> pd.DataFrame:
    rows = []
    for feature, contribution in zip(feature_names, contributions):
        clean_feature = str(feature).split("__", 1)[-1]
        rows.append(
            {
                "fator": clean_feature,
                "impacto": float(contribution),
                "direcao": "aumenta risco" if contribution >= 0 else "reduz risco",
            }
        )

    explanation = pd.DataFrame(rows)
    explanation["impacto_abs"] = explanation["impacto"].abs()

    return (
        explanation.sort_values("impacto_abs", ascending=False)
        .drop(columns="impacto_abs")
        .head(8)
        .reset_index(drop=True)
    )
