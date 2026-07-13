from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODEL_DIR = PROJECT_ROOT / "models"

TARGET_COLUMN = "evadido"
ID_COLUMN = "id_aluno"

NUMERIC_FEATURES = [
    "idade",
    "serie",
    "distorcao_idade_serie",
    "historico_reprovacoes",
    "distancia_escola_km",
]

CATEGORICAL_FEATURES = [
    "faixa_etaria",
    "localizacao_escola",
    "dependencia_administrativa",
    "situacao_final_2022",
    "renda_per_capita_faixa",
    "participacao_programas_sociais",
    "trabalha",
    "acesso_internet",
    "sexo",
    "raca_cor",
]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

PUBLIC_DEPENDENCY_CODES = {1, 2, 3, "1", "2", "3", "federal", "estadual", "municipal"}

HIGH_SCHOOL_STAGE_CODES = {
    25,
    26,
    27,
    28,
    29,
    30,
    31,
    32,
    33,
    34,
    35,
    36,
    37,
    38,
    "1a serie ensino medio",
    "2a serie ensino medio",
    "3a serie ensino medio",
    "ensino medio",
}

CONCLUSION_OR_TRANSFER_CODES = {
    4,
    5,
    "4",
    "5",
    "concluido",
    "concluinte",
    "transferido",
    "transferencia",
}

COLUMN_ALIASES = {
    "id_aluno": ["id_aluno", "id_matricula", "co_pessoa_fisica", "id_pessoa"],
    "idade": ["idade", "nu_idade", "idade_aluno"],
    "serie": ["serie", "tp_etapa_ensino", "etapa_ensino"],
    "situacao_final": ["situacao_final", "tp_situacao", "situacao_matricula"],
    "localizacao_escola": ["localizacao_escola", "tp_localizacao", "localizacao"],
    "dependencia_administrativa": [
        "dependencia_administrativa",
        "tp_dependencia",
        "dependencia",
    ],
    "distorcao_idade_serie": [
        "distorcao_idade_serie",
        "in_distorcao_idade_serie",
        "distorcao",
    ],
    "historico_reprovacoes": [
        "historico_reprovacoes",
        "qt_reprovacoes",
        "reprovacoes",
    ],
}
