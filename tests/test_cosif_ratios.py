# -*- coding: utf-8 -*-
"""Regressões das correções contábeis do COSIF (Plano B, item 1.3)."""
from __future__ import annotations

import polars as pl

from src.features import cosif_ratios


def test_desacumulacao_dre_subtrai_acumulado_semestral() -> None:
    """Em 06/12 o fluxo trimestral é F_t - F_{t-1}; sem anterior, F_t/2."""
    quadro = pl.DataFrame({
        "cod_inst": ["1", "1", "1", "1"],
        "periodo": ["200003", "200006", "200009", "200012"],
        "lucro_liquido": [10.0, 25.0, 12.0, 30.0],
    })
    resultado = cosif_ratios.desacumular_dre(
        quadro, colunas=["lucro_liquido"], divisor_fallback=2.0)
    assert resultado["lucro_liquido_tri"].to_list() == [10.0, 15.0, 12.0, 18.0]

    sem_anterior = pl.DataFrame({
        "cod_inst": ["1"], "periodo": ["200006"], "lucro_liquido": [25.0]})
    resultado = cosif_ratios.desacumular_dre(
        sem_anterior, colunas=["lucro_liquido"])
    assert resultado["lucro_liquido_tri"].to_list() == [12.5]


def test_indicadores_respeitam_patrimonio_liquido_nao_positivo() -> None:
    """ROE é nulo quando PL <= 0; `pl_negativo` sinaliza o caso."""
    base = {coluna: [100.0] for coluna in (
        "ativo_total", "carteira_liquida", "carteira_bruta", "pdd", "captacoes",
        "deposito_total", "disponibilidades", "aplic_interfinanceiras", "tvm",
        "desp_pessoal", "resultado_interm_fin", "lucro_liquido", "desp_captacao",
        "rendas_credito", "rendas_tarifas")}
    base["passivo_total"] = [80.0]
    base["pl"] = [-10.0]
    base["lucro_liquido_tri"] = [-2.0]
    resultado = cosif_ratios.adicionar_indicadores(pl.DataFrame(base))
    assert resultado["roe"][0] is None
    assert resultado["pl_negativo"][0] == 1
    assert resultado["pl_ativo"][0] < 0
    assert resultado["prejuizos_ultimos_4t"][0] == 2.0
