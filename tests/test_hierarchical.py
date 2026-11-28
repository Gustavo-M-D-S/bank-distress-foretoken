# -*- coding: utf-8 -*-
"""Testes do TabFormer hierárquico (dois níveis de Transformer).

Verificamos o contrato que o app e a robustez usam: uma única probabilidade por
sequência, com máscara temporal `M` e compatibilidade com o formato 2D (K=1).
"""
from __future__ import annotations

import numpy as np
import torch

from src.modeling.tabformer_core import (ModeloTabFormer,
                                         prever_probabilidades)


def _modelo_pequeno() -> ModeloTabFormer:
    """Modelo mínimo, determinístico e barato para testes de forma."""
    torch.manual_seed(42)
    return ModeloTabFormer(
        vocabularios={"trimestre": 6, "ativo_total": 8, "roa": 8},
        nomes_campos=["trimestre", "ativo_total", "roa"],
        d_field=8, d_seq=8,
        n_cabecas_field=2, n_cabecas_seq=2,
        camadas_field=1, camadas_seq=1,
        dropout=0.0,
    )


def test_logits_produzem_um_valor_por_sequencia() -> None:
    """`logits_classificacao` devolve (B,), nunca (B, K) nem (B, F)."""
    modelo = _modelo_pequeno()
    X = torch.randint(2, 8, (4, 3, 3), dtype=torch.long)
    M = torch.tensor([
        [1, 1, 1],
        [1, 1, 0],
        [1, 0, 0],
        [0, 0, 1],
    ], dtype=torch.bool)

    logits = modelo.logits_classificacao(X, M)

    assert logits.shape == (4,)
    assert torch.isfinite(logits).all()


def test_previsao_respeita_a_mascara_e_formato_3d() -> None:
    """A API pública devolve uma probabilidade por amostra, em [0, 1]."""
    modelo = _modelo_pequeno()
    X = np.random.default_rng(42).integers(2, 8, size=(5, 4, 3), dtype=np.int64)
    M = np.ones((5, 4), dtype=bool)
    M[2, 2:] = False
    M[4, :3] = False

    probabilidades = prever_probabilidades(
        modelo, X, torch.device("cpu"), mascara=M)

    assert probabilidades.shape == (5,)
    assert np.isfinite(probabilidades).all()
    assert ((probabilidades >= 0.0) & (probabilidades <= 1.0)).all()


def test_compatibilidade_com_formato_2d_k_igual_a_um() -> None:
    """Tokens 2D continuam valendo como sequência de um trimestre."""
    modelo = _modelo_pequeno()
    X = np.random.default_rng(7).integers(2, 8, size=(6, 3), dtype=np.int64)

    sem_mascara = prever_probabilidades(modelo, X, torch.device("cpu"))
    com_mascara = prever_probabilidades(
        modelo, X, torch.device("cpu"), mascara=np.ones((6, 1), dtype=bool))

    assert sem_mascara.shape == (6,)
    np.testing.assert_allclose(sem_mascara, com_mascara, rtol=1e-6, atol=1e-6)


def test_mudanca_da_mascara_altera_a_previsao() -> None:
    """A máscara precisa participar da inferência (não pode ser ignorada)."""
    modelo = _modelo_pequeno()
    X = np.random.default_rng(11).integers(2, 8, size=(3, 4, 3), dtype=np.int64)
    cheia = np.ones((3, 4), dtype=bool)
    curta = cheia.copy()
    curta[:, :3] = False

    prob_cheia = prever_probabilidades(modelo, X, torch.device("cpu"), mascara=cheia)
    prob_curta = prever_probabilidades(modelo, X, torch.device("cpu"), mascara=curta)

    assert not np.allclose(prob_cheia, prob_curta, rtol=1e-6, atol=1e-6)
