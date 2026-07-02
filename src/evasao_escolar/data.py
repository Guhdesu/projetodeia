from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd

from .config import (
    COLUMN_ALIASES,
    CONCLUSION_OR_TRANSFER_CODES,
    FEATURE_COLUMNS,
    HIGH_SCHOOL_STAGE_CODES,
    ID_COLUMN,
    PUBLIC_DEPENDENCY_CODES,
    TARGET_COLUMN,
)


def normalize_column_names(columns: Iterable[str]) -> dict[str, str]:
    normalized = {str(column).strip().lower(): column for column in columns}
    rename_map = {}

    for canonical, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            if alias in normalized:
                rename_map[normalized[alias]] = canonical
                break

    return rename_map


def normalize_value(value: object) -> object:
    if pd.isna(value):
        return value
    if isinstance(value, str):
        return (
            value.strip()
            .lower()
            .replace("á", "a")
            .replace("à", "a")
            .replace("ã", "a")
            .replace("â", "a")
            .replace("é", "e")
            .replace("ê", "e")
            .replace("í", "i")
            .replace("ó", "o")
            .replace("ô", "o")
            .replace("õ", "o")
            .replace("ú", "u")
            .replace("ç", "c")
        )
    return value


def read_censo_chunks(
    csv_path: str | Path,
    chunksize: int = 200_000,
    encoding: str = "latin1",
    sep: str = ";",
) -> pd.DataFrame:
    frames = []

    for chunk in pd.read_csv(csv_path, chunksize=chunksize, encoding=encoding, sep=sep):
        chunk = chunk.rename(columns=normalize_column_names(chunk.columns))
        chunk = filter_high_school_public(chunk)
        frames.append(select_project_columns(chunk))

    if not frames:
        return pd.DataFrame(columns=[ID_COLUMN, *FEATURE_COLUMNS])

    return pd.concat(frames, ignore_index=True)


def filter_high_school_public(df: pd.DataFrame) -> pd.DataFrame:
    required = {"serie", "dependencia_administrativa"}
    if not required.issubset(df.columns):
        return df.copy()

    normalized_series = df["serie"].map(normalize_value)
    normalized_dependency = df["dependencia_administrativa"].map(normalize_value)

    is_high_school = normalized_series.isin(HIGH_SCHOOL_STAGE_CODES)
    is_public = normalized_dependency.isin(PUBLIC_DEPENDENCY_CODES)

    return df.loc[is_high_school & is_public].copy()


def select_project_columns(df: pd.DataFrame) -> pd.DataFrame:
    output = df.copy()

    for column in [ID_COLUMN, *FEATURE_COLUMNS, "situacao_final"]:
        if column not in output.columns:
            output[column] = np.nan

    output["faixa_etaria"] = output["idade"].apply(build_age_group)
    output["serie"] = output["serie"].apply(normalize_grade)
    output["localizacao_escola"] = output["localizacao_escola"].apply(normalize_location)
    output["dependencia_administrativa"] = output["dependencia_administrativa"].apply(
        normalize_dependency
    )
    output["situacao_final"] = output["situacao_final"].apply(normalize_value)
    output["distorcao_idade_serie"] = pd.to_numeric(
        output["distorcao_idade_serie"], errors="coerce"
    ).fillna(0)
    output["historico_reprovacoes"] = pd.to_numeric(
        output["historico_reprovacoes"], errors="coerce"
    ).fillna(0)
    output["idade"] = pd.to_numeric(output["idade"], errors="coerce")

    return output[[ID_COLUMN, *FEATURE_COLUMNS, "situacao_final"]]


def build_age_group(age: object) -> str:
    age = pd.to_numeric(age, errors="coerce")
    if pd.isna(age):
        return "nao_informada"
    if age <= 15:
        return "ate_15"
    if age <= 17:
        return "16_17"
    if age <= 19:
        return "18_19"
    return "20_mais"


def normalize_grade(value: object) -> float:
    normalized = normalize_value(value)
    if normalized in {25, "25", "1a serie ensino medio"}:
        return 1
    if normalized in {26, "26", "2a serie ensino medio"}:
        return 2
    if normalized in {27, "27", "3a serie ensino medio"}:
        return 3
    return pd.to_numeric(value, errors="coerce")


def normalize_location(value: object) -> str:
    normalized = normalize_value(value)
    if normalized in {1, "1", "urbana"}:
        return "urbana"
    if normalized in {2, "2", "rural"}:
        return "rural"
    return "nao_informada"


def normalize_dependency(value: object) -> str:
    normalized = normalize_value(value)
    if normalized in {1, "1", "federal"}:
        return "federal"
    if normalized in {2, "2", "estadual"}:
        return "estadual"
    if normalized in {3, "3", "municipal"}:
        return "municipal"
    if normalized in {4, "4", "privada"}:
        return "privada"
    return "nao_informada"


def infer_evasion_target(base_2022: pd.DataFrame, base_2023: pd.DataFrame) -> pd.DataFrame:
    required = {ID_COLUMN}
    if not required.issubset(base_2022.columns) or not required.issubset(base_2023.columns):
        raise ValueError("As bases precisam conter uma coluna de identificacao do aluno.")

    active_2023_ids = set(base_2023[ID_COLUMN].dropna().astype(str))
    output = base_2022.copy()
    output[ID_COLUMN] = output[ID_COLUMN].astype(str)
    status = output["situacao_final"].map(normalize_value)

    without_continuity = ~output[ID_COLUMN].isin(active_2023_ids)
    not_concluded_or_transferred = ~status.isin(CONCLUSION_OR_TRANSFER_CODES)

    output[TARGET_COLUMN] = (without_continuity & not_concluded_or_transferred).astype(int)
    output = output.rename(columns={"situacao_final": "situacao_final_2022"})

    return output[[ID_COLUMN, *FEATURE_COLUMNS, TARGET_COLUMN]].dropna(subset=[ID_COLUMN])


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    missing = [column for column in FEATURE_COLUMNS + [TARGET_COLUMN] if column not in df]
    if missing:
        raise ValueError(f"Colunas ausentes: {', '.join(missing)}")

    return df[FEATURE_COLUMNS].copy(), df[TARGET_COLUMN].astype(int)
