# -*- coding: utf-8 -*-
"""Simulador de cenários what‑if para intervenções contra evasão escolar.

Permite avaliar o impacto potencial de diferentes políticas sobre o risco de
evasão de alunos individuais ou de toda a base, modificando variáveis do
perfil do estudante e recalculando a probabilidade prevista pelo modelo.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from .config import FEATURE_COLUMNS
from .explain import predict_risk


# ---------------------------------------------------------------------------
# Dataclass de cenário de intervenção
# ---------------------------------------------------------------------------

@dataclass
class InterventionScenario:
    """Descreve uma intervenção simulável sobre o perfil do aluno."""

    nome: str
    descricao: str
    alteracoes: dict[str, Any]
    impacto_descricao: str


# ---------------------------------------------------------------------------
# Cenários pré‑definidos
# ---------------------------------------------------------------------------

SCENARIOS: list[InterventionScenario] = [
    InterventionScenario(
        nome="Programa de Correção de Fluxo",
        descricao=(
            "Inscrição do aluno em turma de correção de fluxo, reduzindo a "
            "distorção idade‑série em 2 anos."
        ),
        alteracoes={"distorcao_idade_serie": -2},
        impacto_descricao="Reduz distorcao_idade_serie em 2 unidades (mínimo 0).",
    ),
    InterventionScenario(
        nome="Recuperação Contínua",
        descricao=(
            "Participação em programa de recuperação paralela ao longo do ano "
            "letivo, reduzindo o histórico de reprovações em 1."
        ),
        alteracoes={"historico_reprovacoes": -1},
        impacto_descricao="Reduz historico_reprovacoes em 1 unidade (mínimo 0).",
    ),
    InterventionScenario(
        nome="Transporte Escolar",
        descricao=(
            "Garantia de transporte escolar gratuito (PNATE), simulando o efeito "
            "de remover a barreira geográfica ao mudar a localização para urbana."
        ),
        alteracoes={"localizacao_escola": "urbana"},
        impacto_descricao="Altera localizacao_escola para 'urbana'.",
    ),
    InterventionScenario(
        nome="Aprovação com Reforço",
        descricao=(
            "Reforço escolar sistemático que leva o aluno à aprovação, alterando "
            "a situação final do ano anterior para 'aprovado'."
        ),
        alteracoes={"situacao_final_2022": "aprovado"},
        impacto_descricao="Altera situacao_final_2022 para 'aprovado'.",
    ),
    InterventionScenario(
        nome="Programa de Aceleração",
        descricao=(
            "Programa de aceleração que reduz a distorção idade‑série em 3 anos "
            "e avança a série do aluno em 1."
        ),
        alteracoes={"distorcao_idade_serie": -3, "serie": 1},
        impacto_descricao=(
            "Reduz distorcao_idade_serie em 3 (mínimo 0) e incrementa a série em 1 "
            "(máximo 3)."
        ),
    ),
    InterventionScenario(
        nome="Mentoria e Acompanhamento",
        descricao=(
            "Programa de tutoria e mentoria entre pares com acompanhamento "
            "pedagógico, reduzindo o histórico de reprovações em 2."
        ),
        alteracoes={"historico_reprovacoes": -2},
        impacto_descricao="Reduz historico_reprovacoes em 2 unidades (mínimo 0).",
    ),
    InterventionScenario(
        nome="EJA Integrado",
        descricao=(
            "Matrícula em EJA integrado ao Ensino Médio, que reduz a distorção "
            "idade‑série em 2 e ajusta a faixa etária para refletir acolhimento "
            "de alunos mais velhos."
        ),
        alteracoes={"distorcao_idade_serie": -2, "faixa_etaria": "16_17"},
        impacto_descricao=(
            "Reduz distorcao_idade_serie em 2 (mínimo 0) e altera faixa_etaria "
            "para '16_17'."
        ),
    ),
    InterventionScenario(
        nome="Pacote Completo de Intervenções",
        descricao=(
            "Combinação de múltiplas intervenções simultâneas: correção de fluxo, "
            "reforço escolar, transporte e aprovação. Simula o cenário ideal de "
            "suporte integral ao aluno."
        ),
        alteracoes={
            "distorcao_idade_serie": -3,
            "historico_reprovacoes": -2,
            "localizacao_escola": "urbana",
            "situacao_final_2022": "aprovado",
        },
        impacto_descricao=(
            "Reduz distorcao_idade_serie em 3 e historico_reprovacoes em 2, altera "
            "localizacao_escola para 'urbana' e situacao_final_2022 para 'aprovado'."
        ),
    ),
    InterventionScenario(
        nome="Inclusão no Programa Pé-de-Meia",
        descricao=(
            "Inclusão do aluno em programa de incentivo financeiro educacional, "
            "que exige frequência mínima e aprovação."
        ),
        alteracoes={"participacao_programas_sociais": "Sim"},
        impacto_descricao="Altera participacao_programas_sociais para 'Sim'.",
    ),
    InterventionScenario(
        nome="Conectividade e Inclusão Digital",
        descricao=(
            "Garantia de acesso à internet domiciliar (distribuição de chips/tablets) "
            "para inclusão digital e pesquisa."
        ),
        alteracoes={"acesso_internet": "Sim"},
        impacto_descricao="Altera acesso_internet para 'Sim'.",
    ),
    InterventionScenario(
        nome="Jovem Aprendiz Protegido",
        descricao=(
            "Se o aluno trabalha, garante que seja via Jovem Aprendiz com "
            "acompanhamento e carga horária adequada."
        ),
        # Simulamos que ele deixa de "trabalhar" informalmente e passa a ter a proteção do programa
        # (participacao_programas_sociais = Sim) e talvez reduz a carga horária se trabalhava demais
        alteracoes={"participacao_programas_sociais": "Sim"},
        impacto_descricao="Altera participacao_programas_sociais para 'Sim'.",
    ),
]


# ---------------------------------------------------------------------------
# Funções auxiliares
# ---------------------------------------------------------------------------

def _apply_changes(
    row: pd.DataFrame,
    alteracoes: dict[str, Any],
) -> pd.DataFrame:
    """Aplica as alterações do cenário a uma cópia da linha do aluno.

    Para campos numéricos, valores negativos no dicionário de alterações são
    interpretados como *deltas* (subtração), e o resultado é limitado a zero.
    Para campos categóricos, o valor é substituído diretamente.
    """
    modified = row.copy()

    for col, value in alteracoes.items():
        if col not in modified.columns:
            continue

        current = modified[col].values[0] if len(modified) == 1 else modified[col]

        # Se o valor atual é numérico E a alteração é numérica, tratar como delta
        numeric_current = pd.to_numeric(current, errors="coerce")
        if pd.notna(numeric_current) and isinstance(value, (int, float)) and value < 0:
            new_val = max(0, numeric_current + value)
            modified[col] = new_val
        elif isinstance(value, (int, float)) and value > 0 and col in (
            "serie", "idade"
        ):
            # Para incrementos em série/idade, somar (com teto)
            if col == "serie":
                new_val = min(3, numeric_current + value) if pd.notna(numeric_current) else value
            else:
                new_val = numeric_current + value if pd.notna(numeric_current) else value
            modified[col] = new_val
        else:
            # Substituição direta (categóricos ou valores absolutos)
            modified[col] = value

    return modified


# ---------------------------------------------------------------------------
# Funções públicas
# ---------------------------------------------------------------------------

def simulate_scenario(
    model,
    student_row: pd.DataFrame,
    scenario: InterventionScenario,
) -> dict[str, Any]:
    """Simula o impacto de um cenário de intervenção sobre um aluno.

    Parameters
    ----------
    model : Pipeline
        Modelo treinado (sklearn Pipeline com ``predict_proba``).
    student_row : pd.DataFrame
        DataFrame de 1 linha com os dados do aluno.
    scenario : InterventionScenario
        Cenário de intervenção a ser simulado.

    Returns
    -------
    dict
        Dicionário com as chaves:
        - ``risco_original`` (float): probabilidade de evasão original.
        - ``risco_simulado`` (float): probabilidade após a intervenção.
        - ``reducao_absoluta`` (float): diferença absoluta (original − simulado).
        - ``reducao_percentual`` (float): redução percentual em relação ao
          risco original (0‑100).
        - ``alteracoes_aplicadas`` (dict): alterações efetivamente aplicadas.
    """
    # Garantir DataFrame de 1 linha
    row = student_row.head(1).copy()

    risco_original = predict_risk(model, row)
    modified = _apply_changes(row, scenario.alteracoes)
    risco_simulado = predict_risk(model, modified)

    reducao_abs = risco_original - risco_simulado
    reducao_pct = (reducao_abs / risco_original * 100) if risco_original > 0 else 0.0

    return {
        "risco_original": round(risco_original, 4),
        "risco_simulado": round(risco_simulado, 4),
        "reducao_absoluta": round(reducao_abs, 4),
        "reducao_percentual": round(reducao_pct, 2),
        "alteracoes_aplicadas": scenario.alteracoes,
    }


def simulate_all_scenarios(
    model,
    student_row: pd.DataFrame,
) -> pd.DataFrame:
    """Simula todos os cenários pré‑definidos para um aluno.

    Parameters
    ----------
    model : Pipeline
        Modelo treinado.
    student_row : pd.DataFrame
        DataFrame de 1 linha com os dados do aluno.

    Returns
    -------
    pd.DataFrame
        DataFrame com colunas:
        ``[cenario, descricao, risco_original, risco_simulado,
        reducao_absoluta, reducao_percentual, alteracoes_aplicadas]``,
        ordenado por ``reducao_absoluta`` decrescente.
    """
    results: list[dict] = []

    for scenario in SCENARIOS:
        result = simulate_scenario(model, student_row, scenario)
        result["cenario"] = scenario.nome
        result["descricao"] = scenario.descricao
        results.append(result)

    df = pd.DataFrame(results)

    # Reordenar colunas para legibilidade
    col_order = [
        "cenario",
        "descricao",
        "risco_original",
        "risco_simulado",
        "reducao_absoluta",
        "reducao_percentual",
        "alteracoes_aplicadas",
    ]
    df = df[[c for c in col_order if c in df.columns]]

    return df.sort_values("reducao_absoluta", ascending=False).reset_index(drop=True)


def simulate_batch(
    model,
    dataset: pd.DataFrame,
    scenario: InterventionScenario,
) -> dict[str, Any]:
    """Simula o impacto de um cenário sobre toda a base de alunos.

    Parameters
    ----------
    model : Pipeline
        Modelo treinado.
    dataset : pd.DataFrame
        Base de dados com múltiplos alunos.
    scenario : InterventionScenario
        Cenário de intervenção a ser simulado.

    Returns
    -------
    dict
        Dicionário com estatísticas agregadas:
        - ``cenario`` (str): nome do cenário.
        - ``total_alunos`` (int): total de alunos na base.
        - ``risco_medio_antes`` (float): risco médio antes da intervenção.
        - ``risco_medio_depois`` (float): risco médio após a intervenção.
        - ``reducao_media_absoluta`` (float): redução média absoluta.
        - ``reducao_media_percentual`` (float): redução média percentual.
        - ``alto_risco_antes`` (int): nº de alunos com risco > 0.6 antes.
        - ``alto_risco_depois`` (int): nº de alunos com risco > 0.6 depois.
        - ``alunos_reclassificados`` (int): nº de alunos que saíram de alto
          risco (> 0.6) para risco menor após a intervenção.
    """
    features_cols = [c for c in FEATURE_COLUMNS if c in dataset.columns]

    # --- Risco original (vetorizado) ---
    probas_orig = model.predict_proba(dataset[features_cols])[:, 1]

    # --- Aplicar alterações a toda a base ---
    modified_dataset = dataset.copy()
    for col, value in scenario.alteracoes.items():
        if col not in modified_dataset.columns:
            continue

        numeric_col = pd.to_numeric(modified_dataset[col], errors="coerce")
        if isinstance(value, (int, float)) and value < 0:
            # Delta numérico
            modified_dataset[col] = np.maximum(0, numeric_col + value)
        elif isinstance(value, (int, float)) and value > 0 and col in ("serie", "idade"):
            if col == "serie":
                modified_dataset[col] = np.minimum(3, numeric_col + value)
            else:
                modified_dataset[col] = numeric_col + value
        else:
            modified_dataset[col] = value

    # --- Risco simulado (vetorizado) ---
    probas_sim = model.predict_proba(modified_dataset[features_cols])[:, 1]

    # --- Estatísticas ---
    alto_risco_antes = int((probas_orig > 0.6).sum())
    alto_risco_depois = int((probas_sim > 0.6).sum())
    reclassificados = int(((probas_orig > 0.6) & (probas_sim <= 0.6)).sum())

    reducao_abs = probas_orig - probas_sim
    risco_medio_antes = float(probas_orig.mean())
    risco_medio_depois = float(probas_sim.mean())
    reducao_media = float(reducao_abs.mean())

    # Evitar divisão por zero
    with np.errstate(divide="ignore", invalid="ignore"):
        reducao_pct_arr = np.where(
            probas_orig > 0, reducao_abs / probas_orig * 100, 0.0
        )
    reducao_media_pct = float(np.nanmean(reducao_pct_arr))

    return {
        "cenario": scenario.nome,
        "total_alunos": len(dataset),
        "risco_medio_antes": round(risco_medio_antes, 4),
        "risco_medio_depois": round(risco_medio_depois, 4),
        "reducao_media": round(reducao_media, 4),
        "reducao_media_percentual": round(reducao_media_pct, 2),
        "alto_risco_antes": alto_risco_antes,
        "alto_risco_depois": alto_risco_depois,
        "alunos_reclassificados": reclassificados,
        "alunos_saindo_alto_risco": reclassificados,
        "riscos_originais": probas_orig,
        "riscos_simulados": probas_sim,
    }
