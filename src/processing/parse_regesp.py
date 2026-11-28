#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Leitura e filtragem do REGESP (regimes especiais do Banco Central).

O arquivo cru traz uma linha por entrada em regime, com regimes de naturezas
diferentes. Para o rótulo de *distress* só interessam:

* ``Intervenção``;
* ``Liquidação extrajudicial``;
* ``Administração Especial Temporária (RAET)``.

Além disso, entradas com situação ``Encerrado (Situação normalizada.)`` são
sinalizadas (``situacao_normalizada=True``) e removidas por padrão na construção
do primeiro evento — uma situação normalizada não é falência. A coluna
``segmento_institucional`` é derivada do campo ``Segmento`` do REGESP e vira
código inteiro determinístico (ordem alfabética dos rótulos presentes).

USO
---
    python -m src.processing.parse_regesp
"""
from __future__ import annotations

import argparse
import sys
import unicodedata
from pathlib import Path

import polars as pl

RAIZ = Path(__file__).resolve().parents[2]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from config.paths import RAW_REGESP  # noqa: E402

ARQUIVO_PADRAO = RAW_REGESP / "Regesp_Internet_Exportar-1.csv"

# Comparação sem acento: o arquivo é UTF-8, mas a grafia varia ("Administração
# Especial Temporária (RAET)", "RAET", "Intervenção" etc.).
REGIMES_DISTRESS = (
    "intervencao",
    "liquidacao extrajudicial",
    "administracao especial temporaria",
    "raet",
)
SITUACAO_NORMALIZADA = "situacao normalizada"


def sem_acento(texto: str | None) -> str:
    """Remove acentos, pontuação e caixa para comparar rótulos do REGESP."""
    if texto is None:
        return ""
    bruto = unicodedata.normalize("NFKD", str(texto)).encode("ascii", "ignore").decode()
    return " ".join(bruto.replace("-", " ").split()).casefold()


def eh_regime_distress(valor: str | None) -> bool:
    """Verdadeiro para Intervenção, Liquidação extrajudicial e RAET."""
    texto = sem_acento(valor)
    return any(regime in texto for regime in REGIMES_DISTRESS)


def eh_situacao_normalizada(valor: str | None) -> bool:
    """Verdadeiro para ``Encerrado (Situação normalizada.)`` e variantes."""
    return SITUACAO_NORMALIZADA in sem_acento(valor)


def converter_data(expr: pl.Expr) -> pl.Expr:
    """Texto -> data, aceitando ISO (com/sem hora) e formato brasileiro."""
    return pl.coalesce([
        expr.str.to_datetime("%Y-%m-%d %H:%M:%S", strict=False),
        expr.str.to_datetime("%Y-%m-%d", strict=False),
        expr.str.to_datetime("%d/%m/%Y %H:%M:%S", strict=False),
        expr.str.to_datetime("%d/%m/%Y", strict=False),
    ]).dt.date()


def carregar_eventos(caminho: Path | str | None = None) -> pl.DataFrame:
    """Lê o REGESP e devolve eventos padronizados, com sinalizadores de filtro."""
    origem = Path(caminho) if caminho is not None else ARQUIVO_PADRAO
    if not origem.exists():
        raise FileNotFoundError(f"REGESP não encontrado em {origem}")
    eventos = pl.read_csv(origem, separator=";", encoding="utf8-lossy",
                          infer_schema_length=0, ignore_errors=True)
    eventos = eventos.rename(
        {c: c.replace("\ufeff", "").strip() for c in eventos.columns})
    necessarias = {"Cnpj", "DataInicioRegime", "DataFimRegime", "TipoRegime", "Situacao"}
    faltantes = sorted(necessarias - set(eventos.columns))
    if faltantes:
        raise ValueError(f"REGESP sem colunas {faltantes}: {origem}")

    eventos = eventos.with_columns(
        pl.col("Cnpj").fill_null("").cast(pl.String)
        .str.replace_all(r"\D", "").alias("_cnpj"),
        converter_data(pl.col("DataInicioRegime")).alias("data_inicio"),
        converter_data(pl.col("DataFimRegime")).alias("data_fim"),
    ).with_columns(
        pl.when(pl.col("_cnpj").str.len_chars() >= 8)
        .then(pl.col("_cnpj").str.slice(0, 8).str.zfill(8))
        .otherwise(None).alias("cnpj8"),
        pl.col("TipoRegime").map_elements(eh_regime_distress,
                                          return_dtype=pl.Boolean).alias("evento_distress"),
        pl.col("Situacao").map_elements(eh_situacao_normalizada,
                                        return_dtype=pl.Boolean).alias("situacao_normalizada"),
    )

    if "Segmento" in eventos.columns:
        rotulos = sorted({s for s in eventos["Segmento"].drop_nulls().to_list() if s})
        mapa = {rotulo: i + 1 for i, rotulo in enumerate(rotulos)}
        eventos = eventos.with_columns(
            pl.col("Segmento").map_elements(lambda v: mapa.get(v, 0),
                                            return_dtype=pl.Int32).alias("segmento_institucional"))
    else:
        eventos = eventos.with_columns(
            pl.lit(0, dtype=pl.Int32).alias("segmento_institucional"))

    colunas = ["Id", "NomeIf", "Segmento", "cnpj8", "data_inicio", "data_fim",
               "TipoRegime", "Situacao", "Uf", "evento_distress",
               "situacao_normalizada", "segmento_institucional"]
    return eventos.select([c for c in colunas if c in eventos.columns])


def mapa_segmentos_institucionais(eventos: pl.DataFrame) -> dict[str, int]:
    """Mapa ``cnpj8 -> segmento_institucional`` (1..N; 0 quando ausente)."""
    base = eventos.filter(pl.col("cnpj8").is_not_null()
                          & pl.col("segmento_institucional").gt(0))
    if not base.height:
        return {}
    base = base.sort(["cnpj8", "data_inicio"], nulls_last=True)
    return dict(zip(base["cnpj8"].to_list(),
                    base["segmento_institucional"].to_list()))


def primeiro_evento_por_instituicao(eventos: pl.DataFrame,
                                    excluir_normalizados: bool = True) -> pl.DataFrame:
    """Primeiro evento de distress por ``cnpj8``, já filtrado por regime/situação.

    Devolve ``cnpj8``, ``data_falencia``, ``data_fim``, ``tipo_regime``,
    ``situacao`` e ``segmento_institucional``. Com ``excluir_normalizados=True``,
    empresas cuja única situação foi normalizada não entram como falidas.
    """
    base = eventos.filter(pl.col("evento_distress") & pl.col("cnpj8").is_not_null()
                          & pl.col("data_inicio").is_not_null())
    if excluir_normalizados:
        base = base.filter(~pl.col("situacao_normalizada"))
    base = base.sort(["cnpj8", "data_inicio"])
    return (base.unique(subset=["cnpj8"], keep="first")
            .rename({"data_inicio": "data_falencia",
                     "TipoRegime": "tipo_regime",
                     "Situacao": "situacao"})
            .select("cnpj8", "data_falencia", "data_fim", "tipo_regime",
                    "situacao", "segmento_institucional"))


def principal() -> int:
    analisador = argparse.ArgumentParser(description="Resume os regimes do REGESP")
    analisador.add_argument("--arquivo", default=str(ARQUIVO_PADRAO))
    args = analisador.parse_args()
    eventos = carregar_eventos(args.arquivo)
    primeiros = primeiro_evento_por_instituicao(eventos)
    print(f"REGESP: {eventos.height} eventos | "
          f"{int(eventos['evento_distress'].sum())} de regimes de distress | "
          f"{eventos['cnpj8'].n_unique()} instituições")
    print(f"  situação normalizada: {int(eventos['situacao_normalizada'].sum())} eventos")
    print(f"  primeiro distress por instituição (após filtros): {primeiros.height}")
    print(f"  segmentos institucionais: {eventos['segmento_institucional'].max()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(principal())
