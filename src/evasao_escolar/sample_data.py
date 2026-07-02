from __future__ import annotations

import numpy as np
import pandas as pd

from .config import FEATURE_COLUMNS, ID_COLUMN, TARGET_COLUMN


def make_sample_dataset(n_rows: int = 2_500, random_state: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(random_state)

    idade = rng.integers(14, 22, size=n_rows)
    serie = rng.choice([1, 2, 3], size=n_rows, p=[0.38, 0.34, 0.28])
    localizacao = rng.choice(["urbana", "rural"], size=n_rows, p=[0.78, 0.22])
    dependencia = rng.choice(["federal", "estadual", "municipal"], size=n_rows, p=[0.08, 0.82, 0.10])
    distorcao = np.maximum(0, idade - (14 + serie))
    historico = rng.poisson(lam=0.35 + distorcao * 0.18)
    situacao = rng.choice(
        ["aprovado", "reprovado", "abandono", "transferido"],
        size=n_rows,
        p=[0.72, 0.14, 0.09, 0.05],
    )

    risk_score = (
        -2.6
        + 0.42 * distorcao
        + 0.58 * historico
        + 0.55 * (localizacao == "rural")
        + 0.75 * (situacao == "reprovado")
        + 1.10 * (situacao == "abandono")
        + 0.12 * (serie == 1)
    )
    probability = 1 / (1 + np.exp(-risk_score))
    evadido = rng.binomial(1, probability)

    df = pd.DataFrame(
        {
            ID_COLUMN: [f"aluno_{i:05d}" for i in range(n_rows)],
            "idade": idade,
            "serie": serie,
            "distorcao_idade_serie": distorcao,
            "historico_reprovacoes": historico,
            "faixa_etaria": pd.cut(
                idade,
                bins=[0, 15, 17, 19, 99],
                labels=["ate_15", "16_17", "18_19", "20_mais"],
                right=True,
            ).astype(str),
            "localizacao_escola": localizacao,
            "dependencia_administrativa": dependencia,
            "situacao_final_2022": situacao,
            TARGET_COLUMN: evadido,
        }
    )

    return df[[ID_COLUMN, *FEATURE_COLUMNS, TARGET_COLUMN]]
