#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
04_relatorio_consolidado.py
===========================
Consolida os resultados dos modelos treinados nos MESMOS 3 folds do ROCV:

  * Logit Lasso L1, Random Forest, LightGBM, TabNet -> `metricas_baselines.json`
  * VAE tabular                                   -> `metricas_vae.json`
  * TabFormer pré-treinado                        -> `metricas_teste.json`
  * TabFormer sem pré-treino (ablação)            -> `metricas_teste_sem_pre.json`

Gera duas tabelas:
  1. Consolidada: paradigma, modelo, AUPRC média ± DP, AUROC média ± DP,
     F1, revocação, precisão, Brier e tempo;
  2. Por fold: AUPRC e AUROC de cada modelo em cada fold.

Saídas em `resultados/`: `comparacao_modelos.md` e `comparacao_modelos.tex`.

USO
---
    python 04_relatorio_consolidado.py
    python 04_relatorio_consolidado.py --pasta-dados dados/tabformer/folds
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

RAIZ = os.path.dirname(os.path.abspath(__file__))
PASTA_FOLDS_PADRAO = os.path.join(RAIZ, "dados", "tabformer", "folds")
PASTA_RESULTADOS = os.path.join(RAIZ, "resultados")
NOMES_FOLDS_PADRAO = ("fold_1", "fold_2", "fold_3")

# (paradigma, nome na tabela, origem, sufixo do arquivo, chave interna)
DEFINICOES_MODELOS = [
    ("Econômico", "Logit Lasso L1", "baselines", "", "Logit Lasso L1"),
    ("Ensemble", "Random Forest", "baselines", "", "Random Forest"),
    ("Boosting", "LightGBM", "baselines", "", "LightGBM"),
    ("Deep learning", "TabNet", "baselines", "", "TabNet"),
    ("Não supervisionado", "VAE tabular", "vae", "", None),
    ("Supervisionado", "TabFormer (pré-treino)", "tabformer", "", None),
    ("Ablação", "TabFormer sem pré-treino", "tabformer", "_sem_pre", None),
]

CAMPOS_CONSOLIDADOS = ("f1", "revocacao", "precisao", "brier", "tempo_segundos")


def numero(valor, casas: int = 4) -> str:
    if valor is None or (isinstance(valor, float) and not np.isfinite(valor)):
        return "—"
    return f"{valor:.{casas}f}".replace(".", ",")


def media_desvio(valores: list[float], casas: int = 4) -> str:
    if not valores:
        return "—"
    arr = np.asarray([v for v in valores if np.isfinite(v)], dtype=float)
    if arr.size == 0:
        return "—"
    return f"{numero(arr.mean(), casas)} ± {numero(arr.std(), casas)}"


def carregar_json(caminho: str):
    if not os.path.exists(caminho):
        return None
    with open(caminho, encoding="utf-8") as arquivo:
        return json.load(arquivo)


def coletar_metricas(pasta_folds: str, nome_fold: str):
    """Devolve um dicionário (origem, sufixo) -> métricas do fold."""
    diretorio = os.path.join(pasta_folds, nome_fold)
    return {
        ("baselines", ""): carregar_json(
            os.path.join(diretorio, "metricas_baselines.json")),
        ("vae", ""): carregar_json(os.path.join(diretorio, "metricas_vae.json")),
        ("tabformer", ""): carregar_json(
            os.path.join(diretorio, "metricas_teste.json")),
        ("tabformer", "_sem_pre"): carregar_json(
            os.path.join(diretorio, "metricas_teste_sem_pre.json")),
    }


def extrair(dados_por_fold: dict, definicao: tuple, nome_fold: str):
    """Extrai as métricas de um modelo em um fold (ou None se ausente)."""
    paradigma, nome, origem, sufixo, chave = definicao
    dados = dados_por_fold.get(nome_fold, {}).get((origem, sufixo))
    if dados is None:
        return None
    if origem == "baselines":
        modelos = dados.get("modelos", {})
        if chave not in modelos:
            return None
        return modelos[chave]
    return dados


def tempo_de(met: dict) -> float:
    if "tempo_segundos" in met:
        return float(met["tempo_segundos"])
    configuracao = met.get("configuracao", {})
    return float(configuracao.get("tempo_total_segundos", float("nan")))


def tabelas(pasta_folds: str, nomes_folds: list[str]):
    """Constroi as duas tabelas em formato Markdown e LaTeX."""
    dados = {nome: coletar_metricas(pasta_folds, nome)
             for nome in nomes_folds}

    # ---------------- Tabela 1: consolidada ----------------
    cabecalho_md = (
        "| Paradigma | Modelo | AUPRC (média ± DP) | AUROC (média ± DP) "
        "| F1 | Revocação | Precisão | Brier | Tempo (s) |")
    linhas_md = [cabecalho_md, "|" + "-" * (len(cabecalho_md) - 2) + "|"]
    cabecalho_tex = (
        "\\begin{tabular}{llcccccc}\n\\hline\n"
        "Paradigma & Modelo & AUPRC & AUROC & F1 & Rev. & Prec. & Brier \\\\ \\hline")
    linhas_tex = [cabecalho_tex]

    registros = []
    for definicao in DEFINICOES_MODELOS:
        metricas = [extrair(dados, definicao, nome) for nome in nomes_folds]
        metricas = [m for m in metricas if m is not None]
        if not metricas:
            continue
        paradigma, nome, *_ = definicao
        registro = {
            "paradigma": paradigma,
            "modelo": nome,
            "auprc": [m["auprc"] for m in metricas],
            "auroc": [m["auroc"] for m in metricas],
            "f1": [m["f1"] for m in metricas],
            "revocacao": [m["revocacao"] for m in metricas],
            "precisao": [m["precisao"] for m in metricas],
            "brier": [m["brier"] for m in metricas],
            "tempo": [tempo_de(m) for m in metricas],
        }
        registros.append(registro)
        tempos = [t for t in registro["tempo"] if np.isfinite(t)]
        tempo_str = numero(sum(tempos) / len(tempos), 1) if tempos else "—"
        linhas_md.append(
            f"| {paradigma} | {nome} "
            f"| {media_desvio(registro['auprc'])} | {media_desvio(registro['auroc'])} "
            f"| {numero(np.mean(registro['f1']))} "
            f"| {numero(np.mean(registro['revocacao']))} "
            f"| {numero(np.mean(registro['precisao']))} "
            f"| {numero(np.mean(registro['brier']))} | {tempo_str} |")
        linhas_tex.append(
            f"{paradigma} & {nome} & {media_desvio(registro['auprc'])} "
            f"& {media_desvio(registro['auroc'])} "
            f"& {numero(np.mean(registro['f1']))} "
            f"& {numero(np.mean(registro['revocacao']))} "
            f"& {numero(np.mean(registro['precisao']))} "
            f"& {numero(np.mean(registro['brier']))} \\\\")
    linhas_tex.append("\\hline\n\\end{tabular}")

    # ---------------- Tabela 2: por fold ----------------
    celulas = ["Fold"]
    for nome in nomes_folds:
        celulas += [f"{nome} AUPRC", f"{nome} AUROC"]
    cabecalho_folds_md = "| " + " | ".join(celulas) + " |"
    linhas_folds_md = [cabecalho_folds_md,
                       "|" + "-" * (len(cabecalho_folds_md) - 2) + "|"]
    for definicao in DEFINICOES_MODELOS:
        nome = definicao[1]
        celulas = [nome]
        for nome_fold in nomes_folds:
            met = extrair(dados, definicao, nome_fold)
            celulas += [numero(met["auprc"]) if met else "—",
                        numero(met["auroc"]) if met else "—"]
        if any(c != "—" for c in celulas[1:]):
            linhas_folds_md.append("| " + " | ".join(celulas) + " |")

    return "\n".join(linhas_md), "\n".join(linhas_tex), "\n".join(linhas_folds_md)


def main() -> None:
    analisador = argparse.ArgumentParser(
        description="Relatório consolidado de comparação de modelos")
    analisador.add_argument("--pasta-dados", "--pasta-folds", dest="pasta_folds",
                            type=str, default=PASTA_FOLDS_PADRAO)
    analisador.add_argument("--folds", nargs="+", default=list(NOMES_FOLDS_PADRAO))
    argumentos = analisador.parse_args()

    os.makedirs(PASTA_RESULTADOS, exist_ok=True)
    consolidada, tabela_tex, por_fold = tabelas(argumentos.pasta_folds,
                                                argumentos.folds)
    conteudo_md = (
        "# Comparação de modelos — Rolling Origin Cross Validation\n\n"
        "Protocolo comum aos modelos: três janelas expansivas com embargo de 1 "
        "ano, limiar θ* escolhido maximizando F1 apenas na validação de cada "
        "fold e aplicado cegamente no teste. AUPRC é a métrica principal porque "
        "a taxa base de distress é de aproximadamente 0,075%.\n\n"
        "## Tabela consolidada\n\n"
        + consolidada + "\n\n"
        "## Resultados por fold\n\n"
        + por_fold + "\n")
    caminho_md = os.path.join(PASTA_RESULTADOS, "comparacao_modelos.md")
    with open(caminho_md, "w", encoding="utf-8") as arquivo:
        arquivo.write(conteudo_md)

    caminho_tex = os.path.join(PASTA_RESULTADOS, "comparacao_modelos.tex")
    with open(caminho_tex, "w", encoding="utf-8") as arquivo:
        arquivo.write(
            "% Tabela consolidada — gerada por 04_relatorio_consolidado.py\n"
            + tabela_tex + "\n")

    print("=" * 78)
    print("COMPARAÇÃO DE MODELOS — RESULTADO CONSOLIDADO")
    print("=" * 78)
    print(consolidada)
    print("\nPor fold:")
    print(por_fold)
    print(f"\nTabelas gravadas em:\n  {caminho_md}\n  {caminho_tex}")


if __name__ == "__main__":
    main()
