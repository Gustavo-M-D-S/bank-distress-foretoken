# -*- coding: utf-8 -*-
"""Intervalo de confiança da AUPRC e teste de diferença entre modelos.

A unidade de reamostragem é a INSTITUIÇÃO (`cod_inst`), não a linha: blocos
temporais completos são sorteados com reposição, preservando a dependência
entre trimestres da mesma instituição. O número padrão de reamostragens é 1000,
conforme `config/experiment.yaml`.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from config import paths
from src.evaluation.metrics import calcular_auprc_auroc
from src.robustness.utilidades import (carregar_configuracao,
                                       carregar_previsoes)


def _indices_por_instituicao(cod_inst: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
    """Devolve os índices de cada instituição e os códigos únicos ordenados."""
    codigos = np.asarray(cod_inst).astype(str)
    unicos = np.unique(codigos)
    blocos = [np.flatnonzero(codigos == codigo) for codigo in unicos]
    return blocos, unicos


def _indice_bootstrap(blocos: list[np.ndarray], gerador: np.random.Generator) -> np.ndarray:
    """Sorteia instituições com reposição e concatena seus blocos."""
    escolhidos = gerador.integers(0, len(blocos), size=len(blocos))
    return np.concatenate([blocos[i] for i in escolhidos])


def bootstrap_auprc(cod_inst, y, probabilidade, *, reamostragens: int = 1000,
                    semente: int = 42, nivel: float = 0.95) -> dict:
    """AUPRC observada, IC percentil e desvio via block bootstrap por `cod_inst`."""
    codigos = np.asarray(cod_inst)
    rotulos = np.asarray(y, dtype=np.int8)
    scores = np.asarray(probabilidade, dtype=float)
    if not (len(codigos) == len(rotulos) == len(scores)):
        raise ValueError("cod_inst, y e probabilidade precisam ter o mesmo tamanho.")
    if len(codigos) == 0:
        return {"n": 0, "positivos": 0, "auprc": float("nan"),
                "ic_inferior": float("nan"), "ic_superior": float("nan"),
                "desvio": float("nan"), "reamostragens": int(reamostragens)}

    blocos, _ = _indices_por_instituicao(codigos)
    gerador = np.random.default_rng(semente)
    valores = np.empty(int(reamostragens), dtype=float)
    for i in range(int(reamostragens)):
        indice = _indice_bootstrap(blocos, gerador)
        valores[i] = calcular_auprc_auroc(rotulos[indice], scores[indice])[0]

    observada = calcular_auprc_auroc(rotulos, scores)[0]
    alfa = (1.0 - nivel) / 2.0
    return {
        "n": int(len(rotulos)),
        "positivos": int(rotulos.sum()),
        "instituicoes": int(len(blocos)),
        "auprc": float(observada),
        "ic_inferior": float(np.quantile(valores, alfa)),
        "ic_superior": float(np.quantile(valores, 1.0 - alfa)),
        "desvio": float(np.std(valores, ddof=1)) if len(valores) > 1 else 0.0,
        "reamostragens": int(reamostragens),
        "semente": int(semente),
    }


def teste_diferenca_auprc(cod_inst, y, probabilidade_a, probabilidade_b, *,
                          reamostragens: int = 1000, semente: int = 42) -> dict:
    """Teste pareado: diferença de AUPRC A−B com IC e p-valor bootstrap.

    As mesmas instituições são sorteadas para os dois modelos em cada
    reamostragem, o que remove variabilidade comum e torna o teste mais
    poderoso. O p-valor usa a correção `(b+1)/(B+1)` para evitar zero.
    """
    codigos = np.asarray(cod_inst)
    rotulos = np.asarray(y, dtype=np.int8)
    scores_a = np.asarray(probabilidade_a, dtype=float)
    scores_b = np.asarray(probabilidade_b, dtype=float)
    if not (len(codigos) == len(rotulos) == len(scores_a) == len(scores_b)):
        raise ValueError("Todos os vetores precisam ter o mesmo tamanho.")

    blocos, _ = _indices_por_instituicao(codigos)
    gerador = np.random.default_rng(semente)
    diferencas = np.empty(int(reamostragens), dtype=float)
    for i in range(int(reamostragens)):
        indice = _indice_bootstrap(blocos, gerador)
        auprc_a = calcular_auprc_auroc(rotulos[indice], scores_a[indice])[0]
        auprc_b = calcular_auprc_auroc(rotulos[indice], scores_b[indice])[0]
        diferencas[i] = auprc_a - auprc_b

    observada = (calcular_auprc_auroc(rotulos, scores_a)[0]
                 - calcular_auprc_auroc(rotulos, scores_b)[0])
    extremos = np.abs(diferencas) >= abs(observada)
    p_valor = (int(extremos.sum()) + 1) / (int(reamostragens) + 1)
    return {
        "diferenca": float(observada),
        "ic_inferior": float(np.quantile(diferencas, 0.025)),
        "ic_superior": float(np.quantile(diferencas, 0.975)),
        "p_valor": float(p_valor),
        "reamostragens": int(reamostragens),
        "semente": int(semente),
    }


def principal() -> None:
    """CLI: calcula AUPRC com IC ou testa A contra B."""
    analisador = argparse.ArgumentParser(
        description="Block bootstrap por instituição para AUPRC e diferença entre modelos.")
    analisador.add_argument("--previsoes", required=True, type=Path,
                            help="CSV/Parquet com cod_inst, y, prob e modelo.")
    analisador.add_argument("--config", type=Path, default=paths.ARQUIVO_EXPERIMENTO)
    analisador.add_argument("--modelo-a", default="tabformer_k4")
    analisador.add_argument("--modelo-b", default="tabformer_k1")
    analisador.add_argument("--saida", type=Path,
                            default=paths.METRICAS / "bootstrap_auprc.json")
    argumentos = analisador.parse_args()

    config = carregar_configuracao(argumentos.config)
    reamostragens = int(config["robustez"]["bootstrap_reamostragens"])
    semente = int(config["amostra"]["semente"])
    quadro = carregar_previsoes(argumentos.previsoes)

    resultados = {}
    for modelo, grupo in quadro.groupby("modelo"):
        resultados[str(modelo)] = bootstrap_auprc(
            grupo["cod_inst"], grupo["y"], grupo["prob"],
            reamostragens=reamostragens, semente=semente)

    if argumentos.modelo_a in resultados and argumentos.modelo_b in resultados:
        a = quadro[quadro["modelo"] == argumentos.modelo_a]
        b = quadro[quadro["modelo"] == argumentos.modelo_b]
        resultados["comparacao"] = teste_diferenca_auprc(
            a["cod_inst"], a["y"], a["prob"], b["prob"],
            reamostragens=reamostragens, semente=semente)

    argumentos.saida.parent.mkdir(parents=True, exist_ok=True)
    import json
    with open(argumentos.saida, "w", encoding="utf-8") as arquivo:
        json.dump(resultados, arquivo, ensure_ascii=False, indent=2)
    print(f"Bootstrap concluído: {argumentos.saida}")


if __name__ == "__main__":
    principal()
