# -*- coding: utf-8 -*-
"""Ablação controlada da janela temporal, do horizonte e do lag.

A grid canônica vem de `config/experiment.yaml`: K ∈ {1, 4}, horizontes de
180/365/730 dias e lags de publicação de 60/90 dias. A CLI não treina modelos:
ela consome uma tabela de previsões já gerada (uma linha por instituição/
trimestre) e resume as configurações que nela estão presentes. Assim, o mesmo
código serve para comparar checkpoints K=4 e K=1 sem duplicar treinamento.

Uso:
    python -m src.robustness.ablation_pretraining \
        --previsoes outputs/tables/previsoes_teste.csv \
        --saida outputs/metrics/ablacao.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from config import paths
from src.evaluation.metrics import calcular_metricas, recall_top_k
from src.robustness.utilidades import (carregar_configuracao,
                                       carregar_previsoes)

DIMENSOES = {
    "janela_k": "janela_k",
    "horizonte_dias": "horizonte_dias",
    "lag_publicacao_dias": "lag_publicacao_dias",
}


def dimensoes_da_ablacao(config: dict) -> dict[str, list[int]]:
    """Lê a grid de ablação da configuração canônica (sem números mágicos)."""
    amostra = config["amostra"]
    robustez = config["robustez"]
    k_padrao = int(amostra["janela_k"])
    return {
        "janela_k": sorted({1, k_padrao}),
        "horizonte_dias": sorted(int(h) for h in robustez["horizontes_dias"]),
        "lag_publicacao_dias": sorted(
            int(l) for l in robustez["lags_publicacao_dias"]),
    }


def filtrar_configuracao(quadro, janela_k: int, horizonte_dias: int,
                         lag_publicacao_dias: int):
    """Seleciona as linhas de uma combinação da grid.

    Colunas ausentes são interpretadas como a configuração canônica: uma
    tabela sem `janela_k` é o baseline K=4, por exemplo. Combinações que não
    existem na tabela são devolvidas vazias e sinalizadas como `sem_dados`.
    """
    selecao = quadro
    valores = {
        "janela_k": int(janela_k),
        "horizonte_dias": int(horizonte_dias),
        "lag_publicacao_dias": int(lag_publicacao_dias),
    }
    for coluna, valor in valores.items():
        if coluna in selecao.columns:
            selecao = selecao[
                np.isclose(selecao[coluna], valor, equal_nan=False)]
    return selecao


def resumir_configuracao(quadro, janela_k: int, horizonte_dias: int,
                         lag_publicacao_dias: int,
                         limiar_padrao: float = 0.5) -> dict:
    """Métricas de uma combinação, com Recall@Top-1% e @Top-5%."""
    base = {
        "janela_k": int(janela_k),
        "horizonte_dias": int(horizonte_dias),
        "lag_publicacao_dias": int(lag_publicacao_dias),
    }
    selecao = filtrar_configuracao(quadro, **base)
    if selecao.empty:
        return {**base, "sem_dados": True}

    y = selecao["y"].to_numpy()
    prob = selecao["prob"].to_numpy()
    limiar = limiar_padrao
    if "limiar" in selecao.columns and selecao["limiar"].notna().any():
        limiar = float(selecao["limiar"].dropna().iloc[0])
    metricas = calcular_metricas(y, prob, limiar)
    metricas["recall_top_1"] = recall_top_k(y, prob, 0.01)
    metricas["recall_top_5"] = recall_top_k(y, prob, 0.05)
    return {**base, "sem_dados": False, **metricas}


def executar_ablacao(quadro, config: dict) -> dict:
    """Avalia todas as combinações da grid e APPENDs resultados por modelo."""
    grid = dimensoes_da_ablacao(config)
    resultados = []
    quadros_por_modelo = (
        quadro.groupby("modelo") if "modelo" in quadro.columns
        else [("tabformer", quadro)]
    )
    for modelo, grupo in quadros_por_modelo:
        for k in grid["janela_k"]:
            for horizonte in grid["horizonte_dias"]:
                for lag in grid["lag_publicacao_dias"]:
                    resumo = resumir_configuracao(grupo, k, horizonte, lag)
                    resumo["modelo"] = str(modelo)
                    resultados.append(resumo)
    return {
        "grid": grid,
        "configuracoes": resultados,
        "observacao": (
            "Combinações ausentes na tabela de previsões são marcadas com "
            "sem_dados=true; nenhum resultado é imputado."),
    }


def principal() -> None:
    """CLI: grava o resumo da ablação em `outputs/metrics/ablacao.json`."""
    analisador = argparse.ArgumentParser(
        description="Ablação K=4 vs K=1 × horizontes × lags de publicação.")
    analisador.add_argument("--previsoes", required=True, type=Path,
                            help="CSV/Parquet com cod_inst, y, prob e dimensões.")
    analisador.add_argument("--config", type=Path, default=paths.ARQUIVO_EXPERIMENTO)
    analisador.add_argument("--saida", type=Path,
                            default=paths.METRICAS / "ablacao.json")
    argumentos = analisador.parse_args()

    config = carregar_configuracao(argumentos.config)
    quadro = carregar_previsoes(argumentos.previsoes)
    resultado = executar_ablacao(quadro, config)

    argumentos.saida.parent.mkdir(parents=True, exist_ok=True)
    with open(argumentos.saida, "w", encoding="utf-8") as arquivo:
        json.dump(resultado, arquivo, ensure_ascii=False, indent=2)
    print(f"Ablação concluída: {argumentos.saida}")


if __name__ == "__main__":
    principal()
