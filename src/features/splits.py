#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Divisões temporais, winsorização e segmento de porte — tudo ajustado no treino.

Rolling Origin Cross Validation (ROCV) com **duplo embargo**
-------------------------------------------------------------
Cada fold tem ``treino -> embargo1 -> validacao -> embargo2 -> teste``; os anos
de embargo são descartados por completo. O duplo embargo impede que a janela de
rótulos (365 dias + 60 dias de publicação) cruze as fronteiras entre blocos.

Os limites da winsorização [0,5%, 99,5%] e os cortes dos quintis de
``ativo_total_real`` são calculados **somente nas linhas de treino de cada fold**
e aplicados a todas as divisões daquele fold. Nenhuma estatística do teste é
usada para transformar o próprio teste.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import yaml

from config.paths import ARQUIVO_EXPERIMENTO


def carregar_config(caminho: Path | str | None = None) -> dict:
    """Lê ``config/experiment.yaml`` (fonte única dos números do experimento)."""
    origem = Path(caminho) if caminho is not None else ARQUIVO_EXPERIMENTO
    if not origem.exists():
        raise FileNotFoundError(f"Configuração do experimento não encontrada: {origem}")
    with origem.open(encoding="utf-8") as arquivo:
        config = yaml.safe_load(arquivo)
    if not isinstance(config, dict):
        raise ValueError(f"Configuração inválida (esperado dicionário): {origem}")
    return config


def obter_folds(config: dict) -> list[dict]:
    """Normaliza os folds do YAML, aceitando o formato legado de embargo único."""
    folds = []
    para_fold = config.get("folds") or []
    if not para_fold:
        raise ValueError("config/folds está vazio: não há protocolo de validação")
    for cfg in para_fold:
        embargo = tuple(cfg.get("embargo", (0, 0)))
        folds.append({
            "nome": str(cfg["nome"]),
            "treino": tuple(cfg["treino"]),
            "embargo_treino_validacao": tuple(cfg.get("embargo_treino_validacao", embargo)),
            "validacao": tuple(cfg["validacao"]),
            "embargo_validacao_teste": tuple(cfg.get("embargo_validacao_teste", embargo)),
            "teste": tuple(cfg["teste"]),
        })
    return folds


def atribuir_folds(quadro: pl.DataFrame, folds: list[dict],
                   coluna_ano: str = "ano") -> pl.DataFrame:
    """Anexa ``fold`` e ``divisao`` e **remove** os dois blocos de embargo.

    A atribuição é por ano: a mesma instituição pode aparecer em folds distintos,
    o que é intencional no ROCV (o regulador a observa em regimes diferentes).
    """
    for coluna in ("fold", "divisao"):
        if coluna not in quadro.columns:
            quadro = quadro.with_columns(pl.lit(None, dtype=pl.String).alias(coluna))
    ano = pl.col(coluna_ano)
    for cfg in folds:
        blocos = (
            (cfg["treino"], "treino"),
            (cfg["embargo_treino_validacao"], "embargo_treino_validacao"),
            (cfg["validacao"], "validacao"),
            (cfg["embargo_validacao_teste"], "embargo_validacao_teste"),
            (cfg["teste"], "teste"),
        )
        divisao_fold = pl.coalesce([
            pl.when(ano.ge(ini) & ano.le(fim)).then(pl.lit(rotulo))
            for (ini, fim), rotulo in blocos])
        quadro = quadro.with_columns(
            pl.coalesce([pl.when(divisao_fold.is_not_null()).then(pl.lit(cfg["nome"])),
                         pl.col("fold")]).alias("fold"),
            pl.coalesce([divisao_fold, pl.col("divisao")]).alias("divisao"))
    return quadro.filter(
        pl.col("divisao").is_not_null()
        & ~pl.col("divisao").is_in(["embargo_treino_validacao", "embargo_validacao_teste"]))


def dividir_instituicoes(quadro: pl.DataFrame, semente: int = 42) -> pl.DataFrame:
    """Split legado 70/15/15 por instituição (modo de comparação histórico)."""
    gerador = np.random.default_rng(semente)
    instituicoes = (quadro.group_by("cod_inst")
                    .agg(pl.col("rotulo").max().alias("tem_positivo"),
                         pl.col("ativo_total").median().alias("ativo"),
                         pl.len().alias("n"))
                    .sort("cod_inst"))
    ranks = instituicoes["ativo"].rank(method="ordinal").to_numpy()
    cortes = np.percentile(np.arange(1.0, len(ranks) + 1.0), [25, 50, 75])
    quartis = np.searchsorted(cortes, ranks, side="left").astype(np.int32)
    instituicoes = instituicoes.with_columns(pl.Series("quartil", quartis)).with_columns(
        (pl.col("tem_positivo").cast(pl.String) + "_"
         + pl.col("quartil").cast(pl.String)).alias("estrato"))
    mapa: dict[str, str] = {}
    for _, grupo in instituicoes.sort(["estrato", "cod_inst"]).group_by(
            "estrato", maintain_order=True):
        codigos = grupo["cod_inst"].to_numpy()
        gerador.shuffle(codigos)
        n = len(codigos)
        n_val = max(1, int(round(n * 0.15))) if n >= 7 else 0
        n_teste = max(1, int(round(n * 0.15))) if n >= 7 else 0
        n_treino = n - n_val - n_teste
        if n_treino <= 0:
            n_treino, n_val, n_teste = (max(1, n - 2), 1 if n >= 2 else 0,
                                        1 if n >= 3 else 0)
        for i, codigo in enumerate(codigos):
            mapa[str(codigo)] = ("treino" if i < n_treino else
                                 "validacao" if i < n_treino + n_val else "teste")
    return quadro.with_columns(
        pl.lit("unico").alias("fold"),
        pl.col("cod_inst").replace_strict(mapa, default=None, return_dtype=pl.String)
        .alias("divisao"))


def winsorizar_por_treino(quadro: pl.DataFrame, colunas: list[str],
                          limites: tuple[float, float] = (0.005, 0.995),
                          colunas_binarias: tuple[str, ...] = ("pl_negativo",),
                          ) -> tuple[pl.DataFrame, dict[str, dict[str, list[float]]]]:
    """Winsoriza ``colunas`` nos percentis pedidos, com cortes SÓ no treino.

    Quando existe a coluna ``fold``, cada fold tem seus próprios limites.
    Variáveis binárias não são cortadas (um limite 0/0 apagaria a divisão).
    Devolve ``(quadro_transformado, limites_por_grupo)`` para auditoria.
    """
    baixo, alto = limites
    if not (0.0 <= baixo < alto <= 1.0):
        raise ValueError(f"Percentis de winsorização inválidos: {limites}")
    usar_fold = "fold" in quadro.columns and quadro["fold"].not_null().any()
    grupos = (quadro["fold"].drop_nulls().unique().to_list() if usar_fold else [None])
    partes: list[pl.DataFrame] = []
    registro: dict[str, dict[str, list[float]]] = {}
    for grupo in grupos:
        bloco = quadro.filter(pl.col("fold") == grupo) if usar_fold else quadro
        treino = bloco.filter(pl.col("divisao") == "treino")
        cortes: dict[str, list[float]] = {}
        for coluna in colunas:
            if coluna in colunas_binarias or coluna not in bloco.columns:
                continue
            serie = treino[coluna].drop_nulls()
            if serie.is_empty():
                continue
            limite_baixo, limite_alto = serie.quantile(baixo), serie.quantile(alto)
            if (limite_baixo is None or limite_alto is None
                    or not np.isfinite([limite_baixo, limite_alto]).all()
                    or limite_baixo >= limite_alto):
                continue
            bloco = bloco.with_columns(
                pl.col(coluna).clip(limite_baixo, limite_alto))
            cortes[coluna] = [float(limite_baixo), float(limite_alto)]
        registro[str(grupo)] = cortes
        partes.append(bloco)
    return (partes[0] if len(partes) == 1 else pl.concat(partes, how="vertical_relaxed"),
            registro)


def atribuir_segmento_porte(quadro: pl.DataFrame,
                            coluna_ativo: str = "ativo_total_real",
                            n_segmentos: int = 5,
                            ) -> tuple[pl.DataFrame, dict[str, list[float]]]:
    """Segmento 1..N pelos quintis do ativo TOTAL REAL, cortados só no treino.

    Usa o ativo mediano de cada instituição nas linhas de treino do fold (ou do
    split único), calcula os cortes com ``np.percentile`` e classifica cada
    instituição com ``np.searchsorted(..., side='left') + 1``. Instituições que
    não aparecem no treino recebem o segmento mediano, sem vazamento.
    """
    if n_segmentos < 2:
        raise ValueError("n_segmentos deve ser >= 2")
    if coluna_ativo not in quadro.columns:
        raise KeyError(f"Coluna de ativo real ausente: {coluna_ativo}")
    usar_fold = "fold" in quadro.columns and quadro["fold"].not_null().any()
    grupos = (quadro["fold"].drop_nulls().unique().to_list() if usar_fold else [None])
    partes: list[pl.DataFrame] = []
    cortes_por_grupo: dict[str, list[float]] = {}
    padrao = int((n_segmentos + 1) // 2)
    percentis = np.linspace(0.0, 100.0, n_segmentos + 1)[1:-1]
    for grupo in grupos:
        bloco = quadro.filter(pl.col("fold") == grupo) if usar_fold else quadro
        treino = bloco.filter(pl.col("divisao") == "treino")
        ativos = (treino.group_by("cod_inst")
                  .agg(pl.col(coluna_ativo).median().alias("ativo_med"))
                  .filter(pl.col("ativo_med").is_not_null())
                  .sort("cod_inst"))
        valores = ativos["ativo_med"].to_numpy(dtype=np.float64)
        if valores.size:
            cortes = np.percentile(valores, percentis)
            segmentos = np.searchsorted(cortes, valores, side="left").astype(np.int32) + 1
            mapa = dict(zip(ativos["cod_inst"].to_list(),
                            [int(s) for s in segmentos]))
            bloco = bloco.with_columns(
                pl.col("cod_inst").replace_strict(mapa, default=padrao,
                                                  return_dtype=pl.Int32)
                .alias("segmento_porte"))
        else:
            cortes = np.array([], dtype=np.float64)
            bloco = bloco.with_columns(pl.lit(padrao, dtype=pl.Int32).alias("segmento_porte"))
        cortes_por_grupo[str(grupo)] = [float(x) for x in cortes]
        partes.append(bloco)
    return (partes[0] if len(partes) == 1 else pl.concat(partes, how="vertical_relaxed"),
            cortes_por_grupo)


# Nomes alternativos explícitos, para chamadas que falam em "fold".
winsorizar_por_fold = winsorizar_por_treino
segmentar_porte_por_fold = atribuir_segmento_porte
