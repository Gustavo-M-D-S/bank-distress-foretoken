# -*- coding: utf-8 -*-
"""Testes do esquema de tokens do TabFormer hierárquico.

Cobrimos a correção do bug dos valores não finitos (0,1): `nan`, `inf` e
`-inf` precisam virar TOKEN_AUSENTE (0) mesmo quando `zero_reservado=True`.
"""
from __future__ import annotations

import numpy as np
import polars as pl

from src.modeling.tabformer_core import (
    TOKEN_AUSENTE,
    TOKEN_ZERO_EXATO,
    ajustar_e_discretizar,
    discretizar_valores,
    tokens_do_quadro,
)


def test_valores_nao_finitos_sao_ausentes_sem_zero_reservado() -> None:
    """NaN/infinitos viram token 0; faixas válidas ficam em 2..n+1."""
    limites = np.array([0.0, 1.0, 2.0])
    valores = np.array([np.nan, np.inf, -np.inf, -1.0, 0.5, 5.0])
    tokens = discretizar_valores(valores, limites, n_faixas=4, mediana=1.0)

    assert tokens.dtype == np.int16
    assert tokens[0] == TOKEN_AUSENTE
    assert tokens[1] == TOKEN_AUSENTE
    assert tokens[2] == TOKEN_AUSENTE
    assert tokens[3] == 2
    assert tokens[4] in (2, 3)
    assert tokens[5] == 5  # n_faixas + 1


def test_valores_nao_finitos_sao_ausentes_com_zero_reservado() -> None:
    """Regressão do bug 0.1: clip não pode transformar 0 de volta em faixa."""
    limites = np.array([0.5, 1.5])
    valores = np.array([np.nan, np.inf, -np.inf, 0.0, 3.0])
    tokens = discretizar_valores(
        valores, limites, n_faixas=3, mediana=1.0, zero_reservado=True)

    assert tokens[0] == TOKEN_AUSENTE
    assert tokens[1] == TOKEN_AUSENTE
    assert tokens[2] == TOKEN_AUSENTE
    assert tokens[3] == TOKEN_ZERO_EXATO
    assert tokens[4] == 5  # n_faixas + 2


def test_tokens_do_quadro_usa_limites_salvos_sem_reajuste() -> None:
    """Inferência não pode recalibrar quantis: usa só os limites dos metadados."""
    meta = {
        "nomes_campos": ["trimestre", "ativo_total"],
        "campos": {
            "trimestre": {"tipo": "categorico", "n_faixas": 4},
            "ativo_total": {
                "tipo": "numerico",
                "n_faixas": 3,
                "limites": [1.0, 2.0],
                "mediana_imputacao": 1.5,
                "zero_reservado": False,
            },
        },
    }
    quadro = pl.DataFrame({
        "trimestre": [1, 4, None],
        "ativo_total": [0.5, 1.5, float("nan")],
    })

    tokens = tokens_do_quadro(quadro, ["ativo_total"], meta)

    assert tokens.shape == (3, 2)
    assert tokens[0, 0] == 2 and tokens[1, 0] == 5
    assert tokens[2, 0] == TOKEN_AUSENTE
    assert tokens[0, 1] == 2
    assert tokens[1, 1] == 3
    assert tokens[2, 1] == TOKEN_AUSENTE


def test_ajuste_de_faixas_usa_apenas_a_divisao_de_treino() -> None:
    """Limites e mediana vêm somente das linhas marcadas como treino."""
    quadro = pl.DataFrame({
        "divisao": ["treino", "treino", "teste"],
        "trimestre": [1, 2, 3],
        "ativo_total": [1.0, 3.0, 100.0],
    })

    tokens, campos = ajustar_e_discretizar(quadro, ["ativo_total"], faixas=2)

    limites = np.asarray(campos["ativo_total"]["limites"])
    assert limites.max() <= 3.0
    assert campos["ativo_total"]["mediana_imputacao"] == 2.0
    # O valor extremo do teste é clipado na última faixa, sem alterar os limites.
    assert tokens["ativo_total"][2] == campos["ativo_total"]["n_faixas"] + 1
