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
    
    # Novas Variáveis Socioeconômicas e Demográficas
    sexo = rng.choice(["Masculino", "Feminino"], size=n_rows, p=[0.49, 0.51])
    raca_cor = rng.choice(["Branca", "Preta", "Parda", "Amarela", "Indígena"], size=n_rows, p=[0.40, 0.12, 0.45, 0.02, 0.01])
    
    # Renda e Programas Sociais
    renda = rng.choice(["Ate 1/2 salario", "1/2 a 1 salario", "1 a 2 salarios", "Mais de 2 salarios"], size=n_rows, p=[0.3, 0.4, 0.2, 0.1])
    
    # Quem tem menos renda tende a participar mais de programas e trabalhar mais
    prob_programa = np.where(renda == "Ate 1/2 salario", 0.8, np.where(renda == "1/2 a 1 salario", 0.5, 0.1))
    participacao = rng.binomial(1, prob_programa)
    programas_sociais = np.where(participacao, "Sim", "Nao")
    
    prob_trabalha = np.where(renda == "Ate 1/2 salario", 0.6, np.where(renda == "1/2 a 1 salario", 0.4, 0.15))
    # Aumenta se tiver 16+
    prob_trabalha = prob_trabalha + np.where(idade >= 16, 0.2, 0.0)
    trabalha = np.where(rng.binomial(1, np.clip(prob_trabalha, 0, 1)), "Sim", "Nao")
    
    # Internet e Distância
    prob_internet = np.where(renda == "Ate 1/2 salario", 0.4, 0.9)
    # Rural tem menos internet
    prob_internet = prob_internet - np.where(localizacao == "rural", 0.2, 0.0)
    internet = np.where(rng.binomial(1, np.clip(prob_internet, 0, 1)), "Sim", "Nao")
    
    distancia = np.where(localizacao == "rural", rng.exponential(15, size=n_rows), rng.exponential(3, size=n_rows))
    distancia = np.clip(np.round(distancia, 1), 0.5, 60.0)

    # Risk Score atualizado com as novas features
    risk_score = (
        -3.5
        + 0.42 * distorcao
        + 0.58 * historico
        + 0.35 * (localizacao == "rural")
        + 0.75 * (situacao == "reprovado")
        + 1.10 * (situacao == "abandono")
        + 0.80 * (trabalha == "Sim")
        - 0.50 * (programas_sociais == "Sim")
        + 0.60 * (renda == "Ate 1/2 salario")
        - 0.40 * (internet == "Sim")
        + 0.03 * distancia
        + 0.20 * ((raca_cor == "Preta") | (raca_cor == "Parda"))
        + 0.15 * ((sexo == "Feminino") & (idade >= 16)) # proxy gravidez/afazeres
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
            "distancia_escola_km": distancia,
            "faixa_etaria": pd.cut(
                idade,
                bins=[0, 15, 17, 19, 99],
                labels=["ate_15", "16_17", "18_19", "20_mais"],
                right=True,
            ).astype(str),
            "localizacao_escola": localizacao,
            "dependencia_administrativa": dependencia,
            "situacao_final_2022": situacao,
            "renda_per_capita_faixa": renda,
            "participacao_programas_sociais": programas_sociais,
            "trabalha": trabalha,
            "acesso_internet": internet,
            "sexo": sexo,
            "raca_cor": raca_cor,
            TARGET_COLUMN: evadido,
        }
    )

    return df[[ID_COLUMN, *FEATURE_COLUMNS, TARGET_COLUMN]]
