# -*- coding: utf-8 -*-
"""Desempenho por subgrupo institucional e por porte.

Segmentos canônicos: Bancos, Cooperativas e Não-Bancos. Portes: S1 (menor
ativo) a S5 (maior ativo), definidos por quintis no treino de cada fold — aqui
reaproveitados quando a tabela já traz o porte; caso contrário, estimados pela
mediana do ativo por instituição (`src.robustness.utilidades`).

A AUPRC de cada subgrupo ganha intervalo de confiança por block bootstrap com
as instituições como unidade de reamostragem (`src.robustness.bootstrap`).

Uso:
    python -m src.robustness.subgroup_analysis \
        --previsoes outputs/tables/previsoes_teste.csv \
        --saida outputs/tables/robustez_subgrupos.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from config import paths
from src.evaluation.metrics import calcular_metricas, recall_top_k
from src.robustness.bootstrap import bootstrap_auprc
from src.robustness.utilidades import (adicionar_grupos, carregar_configuracao,
                                       carregar_previsoes)


def resumir_por_grupo(quadro, *, reamostragens: int = 1000,
                      semente: int = 42) -> pd.DataFrame:
    """Resumo por par (modelo, segmento, porte), com IC da AUPRC."""
    linhas = []
    for (modelo, segmento, porte), grupo in quadro.groupby(
            ["modelo", "segmento", "porte"], observed=True):
        if grupo.empty:
            continue
        y = grupo["y"].to_numpy()
        prob = grupo["prob"].to_numpy()
        limiar = 0.5
        if "limiar" in grupo.columns and grupo["limiar"].notna().any():
            limiar = float(grupo["limiar"].dropna().iloc[0])
        metricas = calcular_metricas(y, prob, limiar)
        intervalo = bootstrap_auprc(
            grupo["cod_inst"], y, prob,
            reamostragens=reamostragens, semente=semente)
        linhas.append({
            "modelo": str(modelo),
            "segmento": str(segmento),
            "porte": str(porte),
            "n": metricas["n"],
            "positivos": metricas["positivos"],
            "instituicoes": intervalo["instituicoes"],
            "auprc": metricas["auprc"],
            "auprc_ic_inferior": intervalo["ic_inferior"],
            "auprc_ic_superior": intervalo["ic_superior"],
            "auroc": metricas["auroc"],
            "brier": metricas["brier"],
            "f1": metricas["f1"],
            "precisao": metricas["precisao"],
            "revocacao": metricas["revocacao"],
            "recall_top_1": recall_top_k(y, prob, 0.01),
            "recall_top_5": recall_top_k(y, prob, 0.05),
            "taxa_base_auprc": metricas["taxa_base_auprc"],
        })
    colunas = [
        "modelo", "segmento", "porte", "n", "positivos", "instituicoes",
        "auprc", "auprc_ic_inferior", "auprc_ic_superior", "auroc", "brier",
        "f1", "precisao", "revocacao", "recall_top_1", "recall_top_5",
        "taxa_base_auprc",
    ]
    return pd.DataFrame(linhas, columns=colunas).sort_values(
        ["modelo", "segmento", "porte"]).reset_index(drop=True)


def executar_subgrupos(quadro, config: dict) -> pd.DataFrame:
    """Padroniza grupos e gera o resumo com parâmetros do protocolo AEA."""
    quadro_agrupado = adicionar_grupos(quadro)
    reamostragens = int(config["robustez"]["bootstrap_reamostragens"])
    semente = int(config["amostra"]["semente"])
    return resumir_por_grupo(quadro_agrupado, reamostragens=reamostragens,
                             semente=semente)


def principal() -> None:
    """CLI: grava o resumo por subgrupo em `outputs/tables/`."""
    analisador = argparse.ArgumentParser(
        description="Robustez por segmento (Bancos/Cooperativas/Não-Bancos) e porte S1-S5.")
    analisador.add_argument("--previsoes", required=True, type=Path,
                            help="CSV/Parquet com cod_inst, y, prob e atributos.")
    analisador.add_argument("--config", type=Path, default=paths.ARQUIVO_EXPERIMENTO)
    analisador.add_argument("--saida", type=Path,
                            default=paths.TABELAS / "robustez_subgrupos.csv")
    argumentos = analisador.parse_args()

    config = carregar_configuracao(argumentos.config)
    quadro = carregar_previsoes(argumentos.previsoes)
    resumo = executar_subgrupos(quadro, config)

    argumentos.saida.parent.mkdir(parents=True, exist_ok=True)
    resumo.to_csv(argumentos.saida, index=False, sep=";", encoding="utf-8-sig")
    print(f"Subgrupos concluídos: {argumentos.saida} ({len(resumo)} linhas)")


if __name__ == "__main__":
    principal()
