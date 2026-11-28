#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Construção do rótulo de *distress* com defasagem de publicação (reporting lag).

Regra do professor (Plano B)
----------------------------
* ``data_referencia`` = último dia do trimestre de referência;
* ``data_disponivel = data_referencia + lag_publicacao_dias`` (padrão 60);
* ``rotulo = 1`` se ``data_disponivel < data_falencia <= data_disponivel + horizonte``;
* linhas cuja falência já ocorreu em ``data_disponivel`` (ou antes) são
  descartadas: não faz sentido prever um evento já consumado e disponível;
* regimes que não são distress e situações ``Situação normalizada`` já foram
  removidos em ``src.processing.parse_regesp``.

O campo auxiliar ``rotulo_saida`` (saída do painel em até 365 dias) é mantido
somente para compatibilidade com relatórios antigos; NÃO é o alvo do experimento.
"""
from __future__ import annotations

import polars as pl


def ultimo_dia_trimestre(periodo: pl.Expr) -> pl.Expr:
    """``AAAAMM`` -> último dia do trimestre (31/03, 30/06, 30/09, 31/12)."""
    ano = periodo.cast(pl.String).str.slice(0, 4).cast(pl.Int32, strict=False)
    mes = periodo.cast(pl.String).str.slice(4, 2).cast(pl.Int32, strict=False)
    fim = ((mes - 1) // 3) * 3 + 3
    dia = (pl.when(fim == 3).then(31)
           .when(fim == 6).then(30)
           .when(fim == 9).then(30)
           .otherwise(31))
    return pl.date(ano, fim, dia)


def adicionar_datas(quadro: pl.DataFrame,
                    lag_publicacao_dias: int = 60) -> pl.DataFrame:
    """Anexa ``data_referencia`` e ``data_disponivel`` (dia = referência + lag)."""
    if lag_publicacao_dias < 0:
        raise ValueError("lag_publicacao_dias não pode ser negativo")
    return quadro.with_columns(
        ultimo_dia_trimestre(pl.col("periodo")).alias("data_referencia"),
    ).with_columns(
        pl.col("data_referencia").dt.offset_by(f"{lag_publicacao_dias}d")
        .alias("data_disponivel"))


def construir_alvos(quadro: pl.DataFrame,
                    primeiros_eventos: pl.DataFrame,
                    horizonte_dias: int = 365,
                    lag_publicacao_dias: int = 60,
                    mapa_cod_inst_para_cnpj: dict[str, str] | None = None
                    ) -> pl.DataFrame:
    """Anexa rótulos e descarta linhas com falência já disponível na previsão.

    ``primeiros_eventos`` deve vir de ``primeiro_evento_por_instituicao`` e ter
    ``cnpj8`` e ``data_falencia``. O mapa opcional reconcilia ``cod_inst`` do
    IFData com ``cnpj8`` quando os códigos não coincidem.
    """
    if horizonte_dias <= 0:
        raise ValueError("horizonte_dias deve ser positivo")
    necessarias = {"cnpj8", "data_falencia"}
    if not necessarias.issubset(primeiros_eventos.columns):
        raise ValueError(f"Eventos sem {sorted(necessarias)}")

    if mapa_cod_inst_para_cnpj is None:
        eventos_cod = primeiros_eventos.rename({"cnpj8": "cod_inst"})
    else:
        pares = pl.DataFrame({
            "cod_inst": list(mapa_cod_inst_para_cnpj),
            "cnpj8": list(mapa_cod_inst_para_cnpj.values()),
        })
        eventos_cod = (pares.join(primeiros_eventos, on="cnpj8", how="inner")
                       .drop("cnpj8"))

    quadro = adicionar_datas(quadro, lag_publicacao_dias)
    quadro = (quadro.with_row_index("__ordem_alvos")
              .join(eventos_cod, on="cod_inst", how="left")
              .sort("__ordem_alvos").drop("__ordem_alvos"))

    dias = (pl.col("data_falencia") - pl.col("data_disponivel")).dt.total_days()
    quadro = quadro.with_columns(
        dias.alias("dias_ate_falencia"),
        dias.le(0).fill_null(False).alias("falencia_ja_ocorrida"),
        (dias.gt(0) & dias.le(horizonte_dias)).fill_null(False)
        .cast(pl.Int8).alias("rotulo"),
    )

    # Falência já ocorrida e conhecida antes da previsão: fora da amostra.
    descartadas = int(quadro["falencia_ja_ocorrida"].sum())
    quadro = quadro.filter(~pl.col("falencia_ja_ocorrida")).drop("falencia_ja_ocorrida")

    ultimo = ultimo_dia_trimestre(pl.col("periodo").max().over("cod_inst"))
    dias_fim = (ultimo - pl.col("data_referencia")).dt.total_days()
    return quadro.with_columns(
        (dias_fim.ge(0) & dias_fim.le(365)).cast(pl.Int8).alias("rotulo_saida"))
