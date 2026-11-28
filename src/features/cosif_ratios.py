#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Ratios COSIF/IFData: desacumulação da DRE, LTM, common-size e deflator.

Correções metodológicas do Plano B
----------------------------------
* A DRE do IFData é **acumulada**: em 03 e 09 o saldo cobre 3 meses; em 06 e 12
  cobre 6 meses. O fluxo trimestral é ``F_tri = F_t - F_{t-1}`` em 06/12 —
  quando o acumulado anterior não existe, usa-se ``F_t / 2`` (nunca um zero
  inventado);
* indicadores de fluxo usam LTM (soma dos 4 trimestres) ou ``4 × F_tri`` quando
  a instituição ainda não tem 4 trimestres;
* common-size: contas sobre ``ativo_total``;
* tamanho real: ``ativo_total_real = ativo_total / (indice_ipca_dez2024/100)``
  e ``log_ativo_total_real = log(1 + ativo_total_real)``;
* alavancagem (``passivo_total/pl``) foi substituída por ``pl_ativo`` e pelo
  binário ``pl_negativo``; ``roe`` é nulo se ``pl <= 0``;
* novos sinais: ``segmento_institucional``, ``delta_pdd_carteira_yoy``,
  ``carteira_depositos`` e ``prejuizos_ultimos_4t``;
* ``lcr_proxy`` continua sendo calculado e **entra na winsorização por fold**
  (feita em ``src.features.splits``).

Todas as funções recebem/devolvem ``polars.DataFrame`` e não fazem I/O.
"""
from __future__ import annotations

from collections.abc import Iterable

import polars as pl

EPS = 1e-6

# Contas da DRE que chegam acumuladas no painel largo.
FLUXOS_DRE = (
    "lucro_liquido",
    "resultado_interm_fin",
    "desp_captacao",
    "desp_pessoal",
    "rendas_credito",
    "rendas_tarifas",
)

# Rubricas de balanço usadas no common-size (denominador: ativo_total).
CONTAS_COMMON_SIZE = (
    "carteira_bruta",
    "carteira_liquida",
    "pdd",
    "disponibilidades",
    "aplic_interfinanceiras",
    "tvm",
    "outros_creditos",
    "permanente",
    "captacoes",
    "deposito_total",
    "dep_vista",
    "dep_prazo",
    "dep_poupanca",
    "emprestimos_repasses",
    "pl",
    "passivo_total",
)


def razao(numerador: pl.Expr, denominador: pl.Expr) -> pl.Expr:
    """Divisão protegida: nulo quando o denominador é ~0."""
    return (pl.when(denominador.abs() > EPS)
            .then(numerador / denominador).otherwise(None))


def converter_numerico(quadro: pl.DataFrame, colunas: Iterable[str]) -> pl.DataFrame:
    """Converte colunas para float e transforma NaN/inf em nulo explícito."""
    for coluna in colunas:
        if coluna not in quadro.columns:
            raise KeyError(f"Coluna numérica ausente: {coluna}")
        quadro = quadro.with_columns(
            pl.when(pl.col(coluna).is_nan() | pl.col(coluna).is_infinite())
            .then(None).otherwise(pl.col(coluna)).cast(pl.Float64).alias(coluna))
    return quadro


def desacumular_dre(quadro: pl.DataFrame, colunas: Iterable[str] = FLUXOS_DRE,
                    coluna_periodo: str = "periodo",
                    divisor_fallback: float = 2.0) -> pl.DataFrame:
    """Acrescenta ``<conta>_tri`` com o fluxo de 3 meses de cada conta da DRE.

    Em março/setembro o valor informado já é trimestral. Em junho/dezembro o
    valor é semestral, então subtrai-se o acumulado do trimestre anterior da
    mesma instituição; se esse acumulado não existir, divide-se por 2. A ordem
    ``(cod_inst, periodo)`` é garantida dentro da função.
    """
    if divisor_fallback <= 0:
        raise ValueError("divisor_fallback deve ser positivo")
    quadro = quadro.sort(["cod_inst", coluna_periodo])
    auxiliar = "__mes_aux_desacumular"
    quadro = quadro.with_columns(
        pl.col(coluna_periodo).cast(pl.String).str.slice(4, 2)
        .cast(pl.Int32, strict=False).alias(auxiliar))
    semestre = pl.col(auxiliar).is_in([6, 12])
    for coluna in colunas:
        if coluna not in quadro.columns:
            raise KeyError(f"Conta DRE ausente para desacumular: {coluna}")
        anterior = pl.col(coluna).shift(1).over("cod_inst")
        fluxo = (pl.when(semestre & pl.col(coluna).is_not_null()
                         & anterior.is_not_null())
                 .then(pl.col(coluna) - anterior)
                 .when(semestre & pl.col(coluna).is_not_null())
                 .then(pl.col(coluna) / divisor_fallback)
                 .otherwise(pl.col(coluna)))
        quadro = quadro.with_columns(fluxo.alias(f"{coluna}_tri"))
    return quadro.drop(auxiliar)


def fluxo_ltm(quadro: pl.DataFrame, coluna: str, nome: str | None = None,
              minimo_trimestres: int = 4) -> pl.DataFrame:
    """Acrescenta a soma dos últimos 4 fluxos trimestrais (LTM).

    Se a instituição tem menos de 4 trimestres válidos, usa ``4 × F_tri`` —
    taxa anualizada explícita, sem preencher trimestres inexistentes com zero.
    """
    if coluna not in quadro.columns:
        raise KeyError(f"Fluxo trimestral ausente: {coluna}")
    destino = nome or f"{coluna}_ltm"
    valor = pl.col(coluna)
    soma = valor.fill_null(0.0).rolling_sum(4, min_periods=1).over("cod_inst")
    quantidade = (valor.is_not_null().cast(pl.Int32)
                  .rolling_sum(4, min_periods=1).over("cod_inst"))
    ltm = pl.when(quantidade >= minimo_trimestres).then(soma).otherwise(4.0 * valor)
    return quadro.with_columns(ltm.alias(destino))


def adicionar_common_size(quadro: pl.DataFrame,
                          colunas: Iterable[str] = CONTAS_COMMON_SIZE,
                          denominador: str = "ativo_total",
                          sufixo: str = "_sobre_ativo") -> pl.DataFrame:
    """Acrescenta ``conta/ativo_total`` para cada rubrica (common-size)."""
    for coluna in colunas:
        if coluna not in quadro.columns:
            raise KeyError(f"Conta ausente no common-size: {coluna}")
        quadro = quadro.with_columns(
            razao(pl.col(coluna), pl.col(denominador)).alias(f"{coluna}{sufixo}"))
    return quadro


def adicionar_deflator(quadro: pl.DataFrame,
                       coluna_indice: str = "indice_ipca_dez2024") -> pl.DataFrame:
    """Deflaciona o ativo pelo IPCA acumulado até dez/2024 e aplica ``log1p``."""
    if coluna_indice not in quadro.columns:
        raise KeyError(f"Índice IPCA ausente no painel: {coluna_indice}")
    indice = pl.col(coluna_indice)
    quadro = quadro.with_columns(
        pl.when(indice > EPS).then(pl.col("ativo_total") / indice)
        .otherwise(None).alias("ativo_total_real"))
    return quadro.with_columns(
        pl.when(pl.col("ativo_total_real") > 0)
        .then((pl.col("ativo_total_real") + 1.0).log())
        .otherwise(None).alias("log_ativo_total_real"))


def adicionar_segmento_institucional(quadro: pl.DataFrame,
                                     mapa_cnpj_para_segmento: dict[str, int]) -> pl.DataFrame:
    """Anexa o segmento institucional do REGESP (0 = sem correspondência)."""
    if not mapa_cnpj_para_segmento:
        return quadro.with_columns(pl.lit(0, dtype=pl.Int32).alias("segmento_institucional"))
    return quadro.with_columns(
        pl.col("cod_inst").replace_strict(mapa_cnpj_para_segmento, default=0,
                                          return_dtype=pl.Int32)
        .alias("segmento_institucional"))


def adicionar_indicadores(quadro: pl.DataFrame,
                          coluna_fluxo_trimestral: str = "lucro_liquido_tri") -> pl.DataFrame:
    """Calcula índices financeiros, crescimento YoY e os novos sinais do plano.

    Espera que as contas da DRE já tenham sido convertidas para LTM (os apelidos
    ``lucro_liquido``, ``desp_captacao`` etc. guardam o fluxo de 12 meses) e que
    ``<conta>_tri`` esteja disponível para ``prejuizos_ultimos_4t``.
    """
    necessarias = {
        "ativo_total", "pl", "passivo_total", "carteira_liquida", "carteira_bruta",
        "pdd", "captacoes", "deposito_total", "disponibilidades",
        "aplic_interfinanceiras", "tvm", "desp_pessoal", "resultado_interm_fin",
        "lucro_liquido", "desp_captacao", "rendas_credito", "rendas_tarifas",
        coluna_fluxo_trimestral,
    }
    faltantes = sorted(necessarias - set(quadro.columns))
    if faltantes:
        raise KeyError(f"Colunas ausentes nos indicadores COSIF: {faltantes}")

    quadro = quadro.with_columns(
        razao(pl.col("lucro_liquido"), pl.col("ativo_total")).alias("roa"),
        # ROE com PL não positivo não é interpretável: nulo, não infinito nem zero.
        pl.when(pl.col("pl") > 0)
        .then(pl.col("lucro_liquido") / pl.col("pl")).otherwise(None).alias("roe"),
        razao(pl.col("carteira_liquida"), pl.col("ativo_total")).alias("carteira_ativo"),
        razao(-pl.col("pdd"), pl.col("carteira_bruta")).alias("pdd_carteira"),
        razao(-pl.col("desp_captacao"), pl.col("captacoes")).alias("custo_funding"),
        razao(pl.col("deposito_total"), pl.col("captacoes")).alias("funding_depositos"),
        razao(pl.col("disponibilidades") + pl.col("aplic_interfinanceiras"),
              pl.col("captacoes")).alias("liquidez"),
        # Substitui a antiga alavancagem passivo/pl.
        razao(pl.col("pl"), pl.col("ativo_total")).alias("pl_ativo"),
        (pl.col("pl") < 0).fill_null(False).cast(pl.Int8).alias("pl_negativo"),
        razao(-pl.col("desp_pessoal"),
              pl.col("rendas_credito") + pl.col("rendas_tarifas"))
        .alias("desp_pessoal_rendas"),
        razao(pl.col("resultado_interm_fin"), pl.col("ativo_total")).alias("margem_interm"),
        razao(pl.col("carteira_liquida"), pl.col("deposito_total")).alias("carteira_depositos"),
        # LCR aproximado: HQLA proxy (disponibilidades + interfinanceiras + TVM)
        # sobre captações. Incluído na winsorização por fold em `splits.py`.
        razao(pl.col("disponibilidades") + pl.col("aplic_interfinanceiras")
              + pl.col("tvm"), pl.col("captacoes")).alias("lcr_proxy"),
    )

    pdd_anterior = pl.col("pdd_carteira").shift(4).over("cod_inst")
    quadro = quadro.with_columns(
        (100.0 * (pl.col("pdd_carteira") - pdd_anterior))
        .alias("delta_pdd_carteira_yoy"))

    # Prejuízo acumulado nos últimos 4 trimestres (valor positivo = perda).
    prejuizo_tri = (-pl.col(coluna_fluxo_trimestral).clip(upper=0.0)).fill_null(0.0)
    quadro = quadro.with_columns(
        prejuizo_tri.rolling_sum(4, min_periods=1).over("cod_inst")
        .alias("prejuizos_ultimos_4t"))

    for origem, destino in (("ativo_total_real", "g_ativo_yoy"),
                            ("carteira_liquida", "g_carteira_yoy"),
                            ("pl", "g_pl_yoy"),
                            ("deposito_total", "g_depositos_yoy")):
        anterior = pl.col(origem).shift(4).over("cod_inst")
        quadro = quadro.with_columns(
            razao(pl.col(origem) - anterior, anterior.abs()).alias(destino))
    return quadro
