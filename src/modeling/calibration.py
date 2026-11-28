#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
calibration.py
==============
Calibração de probabilidades ajustada **somente na validação** do fold.

Nenhuma observação de teste participa do ajuste: as funções ajustam uma
transformação monotônica nas probabilidades (ou scores) de validação e a
aplicam cegamente ao conjunto de destino. A calibração afeta o Brier (e o
limiar de decisão, quando ele é escolhido na validação já calibrada), mas não
altera a ordenação das amostras — AUPRC e AUROC permanecem os mesmos.

Duas formas de uso são aceitas:

    # ajusta e devolve uma função reutilizável
    calibrar = calibrar_platt(y_validacao, p_validacao)
    p_teste_calibrada = calibrar(p_teste)

    # ajusta e já aplica ao destino
    p_teste_calibrada = calibrar_platt(y_validacao, p_validacao, p_teste)

Se a validação tiver uma única classe ou o ajuste falhar, a transformação de
identidade é devolvida (sem erro), em vez de inventar probabilidades.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression

EPS = 1e-6


def _preparar(y_validacao, p_validacao) -> tuple[np.ndarray, np.ndarray] | None:
    """Converte entradas e rejeita casos sem as duas classes ou com NaNs."""
    y = np.asarray(y_validacao).reshape(-1).astype(np.int8)
    p = np.asarray(p_validacao, dtype=np.float64).reshape(-1)
    if y.size == 0 or y.size != p.size or len(np.unique(y)) < 2:
        return None
    validos = np.isfinite(p)
    if validos.sum() < 2 or len(np.unique(y[validos])) < 2:
        return None
    return y[validos], np.clip(p[validos], EPS, 1.0 - EPS)


def calibrar_platt(y_validacao, p_validacao, p_destino=None):
    """Calibração Platt: regressão logística 1D sobre o logit da probabilidade.

    O ajuste é feito apenas em `(y_validacao, p_validacao)`. Com `p_destino`
    informado, devolve o array já calibrado; caso contrário devolve uma função
    `calibrar(p)` para aplicar a qualquer conjunto (por exemplo, teste).
    """
    preparado = _preparar(y_validacao, p_validacao)

    def identidade(p):
        return np.clip(np.asarray(p, dtype=np.float64), 0.0, 1.0)

    if preparado is None:
        return identidade(p_destino) if p_destino is not None else identidade

    y, p = preparado
    logits = np.log(p / (1.0 - p)).reshape(-1, 1)

    def transformar(p):
        p_destino = np.clip(np.asarray(p, dtype=np.float64), EPS, 1.0 - EPS)
        try:
            modelo = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
            modelo.fit(logits, y)
            return modelo.predict_proba(np.log(p_destino / (1.0 - p_destino))
                                        .reshape(-1, 1))[:, 1]
        except Exception:
            # Falha numérica: preserva a ordenação original em vez de inventar
            # probabilidades (a métrica Brier é reportada como aproximada).
            return p_destino

    return transformar(p_destino) if p_destino is not None else transformar


def calibrar_prior(y_validacao, p_validacao, p_destino=None, taxa_alvo=None):
    """Correção de prior (case-control) ajustada somente na validação.

    Converte probabilidades calibradas para uma prevalência alvo `taxa_alvo`
    (por exemplo, a prevalência do treino), sem consultar rótulos de teste:

        odds_alvo = odds_validacao * [pi_alvo/(1-pi_alvo)] * [(1-pi_val)/pi_val]

    Com `p_destino` informado, devolve o array já ajustado; caso contrário
    devolve uma função reutilizável. Se `taxa_alvo` for omitida, mantém a
    prevalência da validação (transformação identidade).
    """
    preparado = _preparar(y_validacao, p_validacao)

    def identidade(p):
        return np.clip(np.asarray(p, dtype=np.float64), 0.0, 1.0)

    if preparado is None or taxa_alvo is None:
        return identidade(p_destino) if p_destino is not None else identidade

    y, _ = preparado
    pi_validacao = float(np.clip(y.mean(), EPS, 1.0 - EPS))
    pi_alvo = float(np.clip(taxa_alvo, EPS, 1.0 - EPS))
    fator = (pi_alvo / (1.0 - pi_alvo)) * ((1.0 - pi_validacao) / pi_validacao)

    def transformar(p):
        p_destino = np.clip(np.asarray(p, dtype=np.float64), EPS, 1.0 - EPS)
        odds = (p_destino / (1.0 - p_destino)) * fator
        return odds / (1.0 + odds)

    return transformar(p_destino) if p_destino is not None else transformar


__all__ = ["calibrar_platt", "calibrar_prior"]
