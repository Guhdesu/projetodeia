# -*- coding: utf-8 -*-
"""Funções analíticas para o dashboard do Educa.ai.

Fornece cálculos de distribuição de risco, métricas do modelo, importância
de features, análise por subgrupo e perfis de vulnerabilidade — tudo pronto
para ser consumido por interfaces Streamlit ou APIs.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from .config import (
    CATEGORICAL_FEATURES,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
)
from .data import split_features_target
from .explain import predict_risk


# ---------------------------------------------------------------------------
# 1. Distribuição de risco
# ---------------------------------------------------------------------------

def compute_risk_distribution(model, df: pd.DataFrame) -> pd.DataFrame:
    """Calcula o risco de evasão para cada aluno e classifica em faixas.

    Parameters
    ----------
    model : Pipeline
        Modelo treinado com ``predict_proba``.
    df : pd.DataFrame
        Base de dados com as colunas de features.

    Returns
    -------
    pd.DataFrame
        DataFrame original acrescido das colunas ``risco_previsto`` (float,
        0‑1) e ``faixa_risco`` (``"baixo"`` < 0.3, ``"medio"`` 0.3‑0.6,
        ``"alto"`` > 0.6).
    """
    features_present = [c for c in FEATURE_COLUMNS if c in df.columns]
    probabilities = model.predict_proba(df[features_present])[:, 1]

    result = df.copy()
    result["risco_previsto"] = probabilities
    result["faixa_risco"] = pd.cut(
        probabilities,
        bins=[-np.inf, 0.3, 0.6, np.inf],
        labels=["baixo", "medio", "alto"],
    )

    return result


# ---------------------------------------------------------------------------
# 2. Métricas do modelo
# ---------------------------------------------------------------------------

def compute_model_metrics(
    model,
    df: pd.DataFrame,
    test_size: float = 0.25,
    random_state: int = 42,
) -> dict[str, Any]:
    """Calcula métricas de desempenho do modelo via split treino/teste.

    Parameters
    ----------
    model : Pipeline
        Modelo treinado.
    df : pd.DataFrame
        Base de dados com features e coluna alvo (``evadido``).
    test_size : float
        Proporção do conjunto de teste (padrão 0.25).
    random_state : int
        Semente para reprodutibilidade.

    Returns
    -------
    dict
        Dicionário com: ``accuracy``, ``f1``, ``auc_roc``, ``precision``,
        ``recall``, ``confusion_matrix`` (lista de listas) e
        ``classification_report`` (string formatada).
    """
    X, y = split_features_target(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state,
    )

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(
        y_test, y_pred, target_names=["não evadido", "evadido"]
    )

    return {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "f1": round(float(f1_score(y_test, y_pred)), 4),
        "auc_roc": round(float(roc_auc_score(y_test, y_proba)), 4),
        "precision": round(float(precision_score(y_test, y_pred)), 4),
        "recall": round(float(recall_score(y_test, y_pred)), 4),
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
    }


# ---------------------------------------------------------------------------
# 3. Importância de features
# ---------------------------------------------------------------------------

def compute_feature_importance(model) -> pd.DataFrame:
    """Extrai a importância das features do modelo treinado.

    Suporta ``RandomForestClassifier`` (via ``feature_importances_``) e
    ``LogisticRegression`` (via ``coef_``).

    Parameters
    ----------
    model : Pipeline
        Pipeline sklearn com etapas ``preprocessor`` e ``classifier``.

    Returns
    -------
    pd.DataFrame
        DataFrame com colunas ``[feature, importance]``, ordenado por
        importância decrescente.
    """
    preprocessor = model.named_steps.get("preprocessor")
    classifier = model.named_steps.get("classifier")

    # Obter nomes das features transformadas
    if preprocessor is not None:
        feature_names = list(preprocessor.get_feature_names_out())
    else:
        feature_names = list(FEATURE_COLUMNS)

    # Extrair importâncias
    if hasattr(classifier, "feature_importances_"):
        importances = classifier.feature_importances_
    elif hasattr(classifier, "coef_"):
        importances = np.abs(classifier.coef_[0])
    else:
        importances = np.zeros(len(feature_names))

    df = pd.DataFrame({
        "feature": feature_names,
        "importance": importances,
    })

    return df.sort_values("importance", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# 4. Risco por grupo
# ---------------------------------------------------------------------------

def compute_risk_by_group(
    model,
    df: pd.DataFrame,
    group_col: str,
) -> pd.DataFrame:
    """Calcula estatísticas de risco agrupadas por uma coluna categórica.

    Parameters
    ----------
    model : Pipeline
        Modelo treinado.
    df : pd.DataFrame
        Base de dados com as features.
    group_col : str
        Nome da coluna para agrupar (ex.: ``"faixa_etaria"``).

    Returns
    -------
    pd.DataFrame
        DataFrame com colunas ``[<group_col>, risco_medio, total_alunos,
        percentual_alto_risco]``, ordenado por ``risco_medio`` decrescente.
    """
    risk_df = compute_risk_distribution(model, df)

    grouped = risk_df.groupby(group_col, observed=True).agg(
        risco_medio=("risco_previsto", "mean"),
        total_alunos=("risco_previsto", "count"),
        alto_risco=("faixa_risco", lambda s: (s == "alto").sum()),
    ).reset_index()

    grouped["percentual_alto_risco"] = (
        grouped["alto_risco"] / grouped["total_alunos"] * 100
    ).round(2)

    grouped = grouped.drop(columns=["alto_risco"])
    grouped["risco_medio"] = grouped["risco_medio"].round(4)

    return grouped.sort_values("risco_medio", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# 5. Perfil de vulnerabilidade
# ---------------------------------------------------------------------------

def compute_vulnerability_profile(
    model,
    df: pd.DataFrame,
    top_n: int = 10,
) -> pd.DataFrame:
    """Identifica os subgrupos mais vulneráveis cruzando múltiplas dimensões.

    Agrupa alunos por combinações de ``faixa_etaria``, ``localizacao_escola``
    e ``dependencia_administrativa`` e retorna os perfis com maior risco
    médio.

    Parameters
    ----------
    model : Pipeline
        Modelo treinado.
    df : pd.DataFrame
        Base de dados com as features.
    top_n : int
        Número de perfis mais vulneráveis a retornar (padrão 10).

    Returns
    -------
    pd.DataFrame
        DataFrame com colunas de agrupamento e métricas:
        ``risco_medio``, ``total_alunos``, ``percentual_alto_risco``.
    """
    risk_df = compute_risk_distribution(model, df)

    # Selecionar dimensões categóricas disponíveis
    group_cols = [
        c for c in ["faixa_etaria", "localizacao_escola", "dependencia_administrativa"]
        if c in risk_df.columns
    ]

    if not group_cols:
        return pd.DataFrame()

    grouped = risk_df.groupby(group_cols, observed=True).agg(
        risco_medio=("risco_previsto", "mean"),
        total_alunos=("risco_previsto", "count"),
        alto_risco=("faixa_risco", lambda s: (s == "alto").sum()),
    ).reset_index()

    # Filtrar subgrupos com representatividade mínima (≥ 5 alunos)
    grouped = grouped[grouped["total_alunos"] >= 5].copy()

    grouped["percentual_alto_risco"] = (
        grouped["alto_risco"] / grouped["total_alunos"] * 100
    ).round(2)
    grouped["risco_medio"] = grouped["risco_medio"].round(4)
    grouped = grouped.drop(columns=["alto_risco"])

    return (
        grouped.sort_values("risco_medio", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )


# ---------------------------------------------------------------------------
# 6. Estatísticas resumidas
# ---------------------------------------------------------------------------

def compute_summary_stats(df: pd.DataFrame) -> dict[str, Any]:
    """Calcula estatísticas descritivas gerais da base de dados.

    Parameters
    ----------
    df : pd.DataFrame
        Base de dados com as colunas do projeto.

    Returns
    -------
    dict
        Dicionário com:
        - ``total_alunos``: número total de registros.
        - ``taxa_evasao``: proporção de alunos evadidos (se coluna presente).
        - ``idade_media``: idade média dos alunos.
        - ``idade_min``: idade mínima.
        - ``idade_max``: idade máxima.
        - ``distorcao_media``: distorção idade‑série média.
        - ``reprovacoes_media``: média de reprovações.
        - ``distribuicao_serie``: contagem por série (dict).
        - ``distribuicao_faixa_etaria``: contagem por faixa etária (dict).
        - ``distribuicao_localizacao``: contagem por localização (dict).
        - ``distribuicao_dependencia``: contagem por dependência adm. (dict).
        - ``distribuicao_situacao``: contagem por situação final 2022 (dict).
    """
    stats: dict[str, Any] = {
        "total_alunos": len(df),
    }

    # Taxa de evasão
    if TARGET_COLUMN in df.columns:
        target = pd.to_numeric(df[TARGET_COLUMN], errors="coerce")
        stats["taxa_evasao"] = round(float(target.mean()), 4)
    else:
        stats["taxa_evasao"] = None

    # Estatísticas numéricas
    if "idade" in df.columns:
        idade = pd.to_numeric(df["idade"], errors="coerce")
        stats["idade_media"] = round(float(idade.mean()), 2)
        stats["idade_min"] = int(idade.min()) if pd.notna(idade.min()) else None
        stats["idade_max"] = int(idade.max()) if pd.notna(idade.max()) else None
    else:
        stats["idade_media"] = None
        stats["idade_min"] = None
        stats["idade_max"] = None

    if "distorcao_idade_serie" in df.columns:
        distorcao = pd.to_numeric(df["distorcao_idade_serie"], errors="coerce")
        stats["distorcao_media"] = round(float(distorcao.mean()), 2)
    else:
        stats["distorcao_media"] = None

    if "historico_reprovacoes" in df.columns:
        reprovacoes = pd.to_numeric(df["historico_reprovacoes"], errors="coerce")
        stats["reprovacoes_media"] = round(float(reprovacoes.mean()), 2)
    else:
        stats["reprovacoes_media"] = None

    # Distribuições categóricas
    categorical_maps = {
        "distribuicao_serie": "serie",
        "distribuicao_faixa_etaria": "faixa_etaria",
        "distribuicao_localizacao": "localizacao_escola",
        "distribuicao_dependencia": "dependencia_administrativa",
        "distribuicao_situacao": "situacao_final_2022",
    }

    for stat_key, col in categorical_maps.items():
        if col in df.columns:
            stats[stat_key] = df[col].value_counts().to_dict()
        else:
            stats[stat_key] = {}

    return stats
