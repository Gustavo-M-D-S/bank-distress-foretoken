# -*- coding: utf-8 -*-
"""Sensibilidade ao horizonte de previsão e ao lag de publicação.

Consome a tabela de previsões já gerada (uma linha por instituição/trimestre)
e resume o desempenho para cada combinação de ``horizonte_dias`` e
``lag_publicacao_dias`` declarada em ``config/experiment.yaml``. Nenhum modelo
é retreinado aqui: a grid é avaliada sobre previsões existentes, com a mesma
métrica usada no relatório principal (AUPRC, AUROC e Recall@Top-K).

Uso:
    python -m src.robustness.sensitivity_horizon \
        --previsoes outputs/tables/previsoes_teste.csv \
        --saida outputs/metrics/sensibilidade_horizonte.json
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from config import paths
from src.evaluation.metrics import calcular_metricas, recall_top_k
from src.robustness.utilidades import carregar_configuracao, carregar_previsoes


def resumir_combinacao(quadro, horizonte_dias: int, lag_publicacao_dias: int,
                       limiar_padrao: float = 0.5) -> dict:
    """Métricas de uma combinação horizonte × lag, sem imputar dados ausentes."""
    base = {"horizonte_dias": int(horizonte_dias),
            "lag_publicacao_dias": int(lag_publicacao_dias)}
    selecao = quadro
    for coluna, valor in base.items():
        if coluna in selecao.columns:
            selecao = selecao[
                np.isclose(selecao[coluna], valor, equal_nan=False)]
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


def executar_sensibilidade(quadro, config: dict) -> dict:
    """Avalia toda a grid de horizontes e lags da configuração canônica."""
    robustez = config["robustez"]
    horizontes = [int(h) for h in robustez["horizontes_dias"]]
    lags = [int(l) for l in robustez["lags_publicacao_dias"]]
    return {
        "horizontes_dias": horizontes,
        "lags_publicacao_dias": lags,
        "combinacoes": [
            resumir_combinacao(quadro, horizonte, lag)
            for horizonte in horizontes for lag in lags
        ],
        "observacao": "Combinações ausentes são marcadas com sem_dados=true.",
    }


def principal() -> None:
    analisador = argparse.ArgumentParser(
        description="Sensibilidade ao horizonte e ao lag de publicação.")
    analisador.add_argument("--config", default=str(paths.ARQUIVO_EXPERIMENTO))
    analisador.add_argument("--previsoes",
                            default=str(paths.TABELAS / "previsoes_teste.csv"))
    analisador.add_argument(
        "--saida", default=str(paths.METRICAS / "sensibilidade_horizonte.json"))
    argumentos = analisador.parse_args()
    config = carregar_configuracao(argumentos.config)
    quadro = carregar_previsoes(argumentos.previsoes)
    resultado = executar_sensibilidade(quadro, config)
    destino = paths.RAIZ / argumentos.saida
    destino.parent.mkdir(parents=True, exist_ok=True)
    with open(destino, "w", encoding="utf-8") as arquivo:
        json.dump(resultado, arquivo, ensure_ascii=False, indent=2)
    print(f"Sensibilidade salva em {destino}")


if __name__ == "__main__":
    principal()
