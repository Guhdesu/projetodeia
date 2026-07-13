from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import CATEGORICAL_FEATURES, FEATURE_COLUMNS, MODEL_DIR, NUMERIC_FEATURES
from .data import split_features_target


@dataclass
class TrainingResult:
    name: str
    accuracy: float
    f1_score: float
    auc_roc: float


def build_preprocessor() -> ColumnTransformer:
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ]
    )


def build_model(model_name: str = "xgboost") -> Pipeline:
    if model_name == "logistic_regression":
        estimator = LogisticRegression(max_iter=1_000, class_weight="balanced")
    elif model_name == "xgboost":
        from xgboost import XGBClassifier

        estimator = XGBClassifier(
            n_estimators=250,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            eval_metric="logloss",
            random_state=42,
        )
    else:
        estimator = RandomForestClassifier(
            n_estimators=250,
            random_state=42,
            class_weight="balanced",
            n_jobs=-1,
        )

    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", estimator),
        ]
    )


def evaluate_baselines(df: pd.DataFrame, random_state: int = 42) -> list[TrainingResult]:
    x, y = split_features_target(df)
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.25,
        stratify=y,
        random_state=random_state,
    )

    results = []
    for name in ["logistic_regression", "random_forest"]:
        pipeline = build_model(name)
        pipeline.fit(x_train, y_train)
        prediction = pipeline.predict(x_test)
        probability = pipeline.predict_proba(x_test)[:, 1]
        results.append(
            TrainingResult(
                name=name,
                accuracy=accuracy_score(y_test, prediction),
                f1_score=f1_score(y_test, prediction),
                auc_roc=roc_auc_score(y_test, probability),
            )
        )

    return results


def train_final_model(
    df: pd.DataFrame,
    model_name: str = "xgboost",
    use_smote: bool = True,
    random_state: int = 42,
) -> Pipeline:
    x, y = split_features_target(df)

    if use_smote:
        from imblearn.over_sampling import SMOTE
        from imblearn.pipeline import Pipeline as ImbPipeline

        pipeline = ImbPipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("smote", SMOTE(random_state=random_state)),
                ("classifier", build_model(model_name).named_steps["classifier"]),
            ]
        )
    else:
        pipeline = build_model(model_name)

    pipeline.fit(x, y)
    return pipeline


def tune_xgboost(df: pd.DataFrame) -> GridSearchCV:
    x, y = split_features_target(df)
    
    # Base pipeline without classifier
    from imblearn.over_sampling import SMOTE
    from imblearn.pipeline import Pipeline as ImbPipeline
    from xgboost import XGBClassifier
    
    pipeline = ImbPipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("smote", SMOTE(random_state=42)),
            ("classifier", XGBClassifier(eval_metric="logloss", random_state=42)),
        ]
    )
    
    param_grid = {
        "classifier__n_estimators": [100, 250, 500],
        "classifier__max_depth": [4, 6, 8],
        "classifier__learning_rate": [0.01, 0.05, 0.1],
        "classifier__subsample": [0.8, 1.0],
    }
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

    search = GridSearchCV(
        pipeline,
        param_grid=param_grid,
        scoring="roc_auc",
        cv=cv,
        n_jobs=-1,
        verbose=1,
    )
    search.fit(x, y)
    return search


def save_model(model: Pipeline, path: str | Path | None = None) -> Path:
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_path = Path(path) if path else MODEL_DIR / "evasao_model.joblib"
    joblib.dump({"model": model, "features": FEATURE_COLUMNS}, model_path)
    return model_path


def load_model(path: str | Path | None = None) -> Pipeline:
    model_path = Path(path) if path else MODEL_DIR / "evasao_model.joblib"
    payload = joblib.load(model_path)
    return payload["model"]
