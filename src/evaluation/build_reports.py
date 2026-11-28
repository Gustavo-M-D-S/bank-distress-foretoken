#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
build_reports.py
================
Consolida os resultados de TODOS os modelos nos mesmos folds do Rolling Origin
e grava tabelas e figuras em `outputs/`.

Substitui os antigos `04_relatorio_consolidado.py` e `04_relatorio_tabformer.py`:

  * `outputs/tables/comparacao_modelos.md|.tex` — média ± DP de AUPRC/AUROC,
    F1, revocação, precisão, Brier, tempo e Recall@Top-1%/5%;
  * `outputs/tables/resultados_por_fold.md|.tex` — resultado de cada modelo em
    cada fold;
  * `outputs/tables/resultados_pooled_oos.md|.tex` — métricas pooladas das
    previsões out-of-sample de todos os folds ( limiar escolhido na validação
    pooled, nunca no teste);
  * `outputs/tables/deteccao_instituicoes.md|.tex` — instituições falidas
    sinalizadas ao menos um trimestre antes;
  * `outputs/figures/*.png` — barras com AUPRC/Brier e curvas precisão-revocação.

Fontes: `outputs/metrics/metricas_*.json` e `outputs/metrics/previsoes_*.npz`,
com fallback para os arquivos dentro de `data/processed/folds/fold_N/`.

USO
---
    python src/evaluation/build_reports.py
    python src/evaluation/build_reports.py --pasta outputs/metrics \
        --pasta-folds data/processed/folds --folds fold_1 fold_2 fold_3
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.metrics import precision_recall_curve

RAIZ = Path(__file__).resolve().parents[2]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from config.paths import FIGURAS, FOLDS, METRICAS, TABELAS  # noqa: E402
from src.evaluation.metrics import (ajustar_limiar_f1, calcular_metricas,
                                    metricas_por_instituicao,
                                    recall_top_k)  # noqa: E402

NOMES_FOLDS_PADRAO = ("fold_1", "fold_2", "fold_3")

# (paradigma, nome na tabela, origem, slug das previsões)
DEFINICOES_MODELOS = [
    ("Econômico", "Logit Lasso L1", "baselines", "logit_lasso_l1"),
    ("Ensemble", "Random Forest", "baselines", "random_forest"),
    ("Boosting", "LightGBM", "baselines", "lightgbm"),
    ("Deep learning", "TabNet", "baselines", "tabnet"),
    ("Não supervisionado", "VAE tabular", "vae", "vae"),
    ("Supervisionado", "TabFormer (pré-treino)", "tabformer", "tabformer"),
    ("Ablação", "TabFormer sem pré-treino", "tabformer", "tabformer_sem_pre"),
]
NOMES_MODELOS = {definicao[1]: definicao for definicao in DEFINICOES_MODELOS}
SLUGS = {definicao[1]: definicao[3] for definicao in DEFINICOES_MODELOS}

CAMPOS_RESUMO = ("auprc", "auroc", "f1", "revocacao", "precisao", "brier")
LINHA_TEX = " \\\\"


# ----------------------------------------------------------------------------- #
# 0. Formatação (português: vírgula decimal, travessão para ausente)
# ----------------------------------------------------------------------------- #
def numero(valor, casas: int = 4) -> str:
    """Formata um número, devolvendo '—' para None/NaN/inf."""
    if valor is None:
        return "—"
    try:
        valor = float(valor)
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(valor):
        return "—"
    return f"{valor:.{casas}f}".replace(".", ",")


def media_desvio(valores, casas: int = 4) -> str:
    """Média ± desvio-padrão amostral dos valores finitos."""
    arr = np.asarray([v for v in valores if v is not None
                      and math.isfinite(float(v))], dtype=np.float64)
    if arr.size == 0:
        return "—"
    desvio = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
    return f"{numero(arr.mean(), casas)} ± {numero(desvio, casas)}"


def media_simples(valores, casas: int = 4) -> str:
    """Média dos valores finitos (sem desvio)."""
    arr = np.asarray([v for v in valores if v is not None
                      and math.isfinite(float(v))], dtype=np.float64)
    return numero(arr.mean(), casas) if arr.size else "—"


def tempo_de(met: dict):
    """Tempo em segundos, seja dos baselines/VAE ou do TabFormer."""
    if "tempo_segundos" in met:
        return met["tempo_segundos"]
    return (met.get("configuracao") or {}).get("tempo_total_segundos")


def valor_ou(met: dict, chave: str, padrao=None):
    """Lê uma métrica opcional, convertendo NaN em None."""
    valor = met.get(chave, padrao)
    if isinstance(valor, float) and not math.isfinite(valor):
        return None
    return valor


def escapar_tex(texto) -> str:
    """Escapa caracteres especiais do LaTeX (a barra é protegida primeiro)."""
    marca = "\x00"  # placeholder que não sofre escapes seguintes
    resultado = str(texto).replace("\\", marca)
    for antigo, novo in (("&", "\\&"), ("%", "\\%"), ("$", "\\$"),
                         ("#", "\\#"), ("_", "\\_"), ("{", "\\{"),
                         ("}", "\\}"), ("~", "\\textasciitilde{}"),
                         ("^", "\\textasciicircum{}")):
        resultado = resultado.replace(antigo, novo)
    return resultado.replace(marca, "\\textbackslash{}")


def linha_md(celulas) -> str:
    """Linha Markdown; '|' internos são escapados."""
    return "| " + " | ".join(str(c).replace("|", "\\|") for c in celulas) + " |"


def linha_tex(celulas) -> str:
    """Linha de tabela LaTeX."""
    return " & ".join(escapar_tex(c) for c in celulas) + LINHA_TEX


def separador_md(n_colunas: int) -> str:
    return "|" + "|".join("---" for _ in range(n_colunas)) + "|"


# ----------------------------------------------------------------------------- #
# 1. Descoberta dos arquivos de métricas e previsões
# ----------------------------------------------------------------------------- #
def carregar_json(caminho: Path):
    """Lê um JSON; arquivos ausentes/corrompidos são ignorados."""
    if not caminho.exists():
        return None
    try:
        with open(caminho, encoding="utf-8") as arquivo:
            return json.load(arquivo)
    except (json.JSONDecodeError, OSError):
        return None


def nome_fold_de(caminho: Path) -> str:
    """Infere fold_1/fold_2/... do nome do arquivo; '' quando não há fold."""
    encontrado = re.search(r"fold[_-]?\d+", str(caminho), flags=re.IGNORECASE)
    return encontrado.group(0).replace("-", "_").lower() if encontrado else ""


def adicionar(registros: dict, modelo: str, fold: str, metricas: dict,
              caminho: Path, preferir: bool = False) -> None:
    """Registra métricas de um modelo/fold, evitando duplicatas."""
    if modelo not in NOMES_MODELOS or not isinstance(metricas, dict):
        return
    alvo = registros.setdefault(modelo, {}).setdefault(fold, {})
    if alvo or not preferir:
        # Já existe (canonical primeiro) — não sobrescreve pelo arquivo do fold.
        return
    alvo["metricas"] = metricas
    alvo["caminho"] = str(caminho)


def descobrir_metricas(pasta_metricas: Path, pasta_folds: Path,
                       folds: list[str]) -> dict:
    """Varre `outputs/metrics` e as pastas dos folds; canônicos têm prioridade."""
    registros: dict[str, dict] = {}

    def processar(caminho: Path, preferir: bool) -> None:
        dados = carregar_json(caminho)
        if not isinstance(dados, dict):
            return
        nome = caminho.name
        fold = nome_fold_de(caminho) or dados.get("nome_fold") or "unico"
        if nome.startswith("metricas_baselines"):
            for modelo, metricas in (dados.get("modelos") or {}).items():
                adicionar(registros, modelo, fold, metricas, caminho, preferir)
        elif nome.startswith("metricas_vae"):
            adicionar(registros, "VAE tabular", fold, dados, caminho, preferir)
        elif nome.startswith("metricas_teste"):
            config = dados.get("configuracao") or {}
            eh_ablacao = (bool(config.get("sem_pre_treino"))
                          or "_sem_pre" in nome
                          or "sem pré" in str(dados.get("modelo", "")).lower())
            modelo = ("TabFormer sem pré-treino" if eh_ablacao else
                      "TabFormer (pré-treino)")
            adicionar(registros, modelo, fold, dados, caminho, preferir)

    if pasta_metricas.exists():
        for caminho in sorted(pasta_metricas.glob("metricas*.json")):
            processar(caminho, preferir=True)
    if pasta_folds.exists():
        for caminho in sorted(pasta_folds.rglob("metricas*.json")):
            if nome_fold_de(caminho) in folds or any(
                    f in str(caminho) for f in folds):
                processar(caminho, preferir=False)

    # Previsões (y/p por linha) associadas a cada modelo/fold.
    for modelo, por_fold in registros.items():
        slug = SLUGS[modelo]
        for fold, registro in por_fold.items():
            registro["previsoes"] = encontrar_previsoes(pasta_metricas, slug, fold)
    return registros


def encontrar_previsoes(pasta: Path, slug: str, fold: str) -> Path | None:
    """Localiza o NPZ de previsões de um modelo/fold."""
    if not pasta.exists():
        return None
    if slug == "tabformer":
        padroes = [f"previsoes_tabformer_{fold}.npz",
                   f"previsoes_tabformer*_{fold}.npz"]
    elif slug == "tabformer_sem_pre":
        padroes = [f"previsoes_tabformer_{fold}_sem_pre.npz",
                   f"previsoes_tabformer*_{fold}*sem_pre*.npz",
                   f"previsoes_tabformer_sem_pre_{fold}.npz"]
    else:
        padroes = [f"previsoes_{slug}_{fold}.npz",
                   f"previsoes_*_{slug}*_{fold}.npz",
                   f"previsoes_{slug}*_{fold}.npz"]
    for padrao in padroes:
        encontrados = sorted(pasta.glob(padrao))
        if slug == "tabformer":
            encontrados = [c for c in encontrados if "sem_pre" not in c.name]
        if encontrados:
            return encontrados[0]
    return None


def carregar_previsoes(caminho: Path | None) -> dict | None:
    """Lê um NPZ de previsões, devolvendo arrays NumPy básicos."""
    if caminho is None or not Path(caminho).exists():
        return None
    try:
        with np.load(caminho, allow_pickle=False) as arquivo:
            return {chave: np.asarray(arquivo[chave]) for chave in arquivo.files}
    except (OSError, ValueError):
        return None


# ----------------------------------------------------------------------------- #
# 2. Resumos e pooled OOS
# ----------------------------------------------------------------------------- #
def resumir(registro: dict) -> dict:
    """Média/desvio por campo e média de tempo a partir dos folds disponíveis."""
    resumo = {"n_folds": len(registro), "valores": {}, "tempo": None}
    for campo in CAMPOS_RESUMO + ("recall_top_1", "recall_top_5"):
        resumo["valores"][campo] = [
            valor_ou(met, campo) for met in
            (dado["metricas"] for dado in registro.values())]
    resumo["tempo"] = media_simples(
        [tempo_de(dado["metricas"]) for dado in registro.values()], 1)
    return resumo


def _concatenar(previsoes: list[dict], chave: str):
    arrays = [p[chave] for p in previsoes if chave in p]
    return np.concatenate(arrays) if arrays else None


def pooled_de(registro: dict, modelo: str) -> tuple[dict | None, bool]:
    """Métricas pooladas a partir das previsões OOS de todos os folds.

    O limiar é escolhido nas probabilidades de validação pooled; o teste é
    avaliado uma única vez. Se não houver previsões salvas, devolve uma
    aproximação ponderada dos JSONs e sinaliza `aproximado=True`.
    """
    previsoes = []
    for dado in registro.values():
        carregadas = carregar_previsoes(dado.get("previsoes"))
        if carregadas is not None and "y_teste" in carregadas:
            previsoes.append(carregadas)
    if previsoes and all("p_teste" in p and "p_validacao" in p
                         for p in previsoes):
        y_val = _concatenar(previsoes, "y_validacao")
        p_val = _concatenar(previsoes, "p_validacao")
        y_teste = _concatenar(previsoes, "y_teste")
        p_teste = _concatenar(previsoes, "p_teste")
        if y_val is None or p_val is None or y_teste is None or p_teste is None:
            return None, False
        limiar = ajustar_limiar_f1(y_val, p_val)
        metricas = calcular_metricas(y_teste, p_teste, limiar)
        metricas["recall_top_1"] = recall_top_k(y_teste, p_teste, 0.01)
        metricas["recall_top_5"] = recall_top_k(y_teste, p_teste, 0.05)
        metricas["n_folds"] = len(previsoes)
        metricas["aproximado"] = False
        codigos = _concatenar(previsoes, "cod_inst")
        if codigos is not None:
            alertas = p_teste >= limiar
            datas = _concatenar(previsoes, "data")
            if datas is None:
                datas = _concatenar(previsoes, "periodo")
            metricas["deteccao_instituicoes"] = metricas_por_instituicao(
                codigos, y_verdadeiro=y_teste, alerta=alertas, data=datas,
                data_falencia=_concatenar(previsoes, "data_falencia"))
        return metricas, False

    # Aproximação: média ponderada pelo n de teste de cada fold.
    pesos = [max(int(dado["metricas"].get("n", 0)), 1)
             for dado in registro.values()]
    total = sum(pesos)
    aproximado = {}
    for campo in ("auprc", "auroc", "f1", "revocacao", "precisao", "brier",
                  "recall_top_1", "recall_top_5"):
        valores = [(valor_ou(dado["metricas"], campo), peso)
                   for dado, peso in zip(registro.values(), pesos)]
        valores = [(v, p) for v, p in valores if v is not None]
        aproximado[campo] = (sum(v * p for v, p in valores) / sum(p for _, p in valores)
                             if valores else float("nan"))
    aproximado.update({
        "n": sum(int(dado["metricas"].get("n", 0)) for dado in registro.values()),
        "positivos": sum(int(dado["metricas"].get("positivos", 0))
                         for dado in registro.values()),
        "n_folds": len(registro),
        "aproximado": True,
    })
    return aproximado, True


# ----------------------------------------------------------------------------- #
# 3. Tabelas
# ----------------------------------------------------------------------------- #
def tabela_comparacao(resumos: dict, pooled: dict) -> tuple[str, str]:
    """Tabela consolidada (média ± DP) + versão LaTeX."""
    cabecalho = ["Paradigma", "Modelo", "AUPRC (média ± DP)",
                 "AUROC (média ± DP)", "F1", "Revocação", "Precisão",
                 "Brier", "Tempo (s)", "R@Top-1%", "R@Top-5%"]
    linhas_md = [linha_md(cabecalho), separador_md(len(cabecalho))]
    colunas_tex = "ll" + "c" * (len(cabecalho) - 2)
    linhas_tex = ["\\begin{tabular}{" + colunas_tex + "}", "\\hline",
                  linha_tex(cabecalho), "\\hline"]

    for paradigma, modelo, *_ in DEFINICOES_MODELOS:
        if modelo not in resumos:
            continue
        resumo = resumos[modelo]
        valores = resumo["valores"]
        linhas_md.append(linha_md([
            paradigma, modelo,
            media_desvio(valores["auprc"]), media_desvio(valores["auroc"]),
            media_simples(valores["f1"]), media_simples(valores["revocacao"]),
            media_simples(valores["precisao"]), media_simples(valores["brier"]),
            resumo["tempo"], media_simples(valores["recall_top_1"]),
            media_simples(valores["recall_top_5"]),
        ]))
        linhas_tex.append(linha_tex([
            paradigma, modelo,
            media_desvio(valores["auprc"]), media_desvio(valores["auroc"]),
            media_simples(valores["f1"]), media_simples(valores["revocacao"]),
            media_simples(valores["precisao"]), media_simples(valores["brier"]),
            resumo["tempo"], media_simples(valores["recall_top_1"]),
            media_simples(valores["recall_top_5"]),
        ]))
    linhas_tex += ["\\hline", "\\end{tabular}"]
    return "\n".join(linhas_md), "\n".join(linhas_tex)


def tabela_por_fold(registros: dict, folds: list[str]) -> tuple[str, str]:
    """Uma linha por (modelo, fold), com as métricas do teste daquele fold."""
    cabecalho = ["Fold", "Modelo", "n", "Positivos", "AUPRC", "AUROC",
                 "F1", "Revocação", "Precisão", "Brier", "R@Top-1%"]
    linhas_md = [linha_md(cabecalho), separador_md(len(cabecalho))]
    linhas_tex = ["\\begin{tabular}{llccccccccc}", "\\hline",
                  linha_tex(cabecalho), "\\hline"]
    for modelo, *_ in DEFINICOES_MODELOS:
        for fold in folds:
            met = (registros.get(modelo, {}).get(fold) or {}).get("metricas")
            if not met:
                continue
            celulas = [fold, modelo, numero(met.get("n"), 0),
                       numero(met.get("positivos"), 0), numero(met.get("auprc")),
                       numero(met.get("auroc")), numero(met.get("f1")),
                       numero(met.get("revocacao")), numero(met.get("precisao")),
                       numero(met.get("brier")),
                       numero(valor_ou(met, "recall_top_1"))]
            linhas_md.append(linha_md(celulas))
            linhas_tex.append(linha_tex(celulas))
    linhas_tex += ["\\hline", "\\end{tabular}"]
    return "\n".join(linhas_md), "\n".join(linhas_tex)


def tabela_pooled(pooled: dict) -> tuple[str, str]:
    """Métricas pooladas de OOS (todos os folds juntos)."""
    cabecalho = ["Modelo", "Folds", "n", "Positivos", "AUPRC", "AUROC", "F1",
                 "Revocação", "Precisão", "Brier", "R@Top-1%", "R@Top-5%"]
    linhas_md = [linha_md(cabecalho), separador_md(len(cabecalho))]
    linhas_tex = ["\\begin{tabular}{lcccccccccccc}", "\\hline",
                  linha_tex(cabecalho), "\\hline"]
    for modelo, *_ in DEFINICOES_MODELOS:
        met = pooled.get(modelo)
        if not met:
            continue
        celulas = [modelo + ("*" if met.get("aproximado") else ""),
                   numero(met.get("n_folds"), 0), numero(met.get("n"), 0),
                   numero(met.get("positivos"), 0), numero(met.get("auprc")),
                   numero(met.get("auroc")), numero(met.get("f1")),
                   numero(met.get("revocacao")), numero(met.get("precisao")),
                   numero(met.get("brier")),
                   numero(valor_ou(met, "recall_top_1")),
                   numero(valor_ou(met, "recall_top_5"))]
        linhas_md.append(linha_md(celulas))
        linhas_tex.append(linha_tex(celulas))
    linhas_tex += ["\\hline", "\\end{tabular}"]
    return "\n".join(linhas_md), "\n".join(linhas_tex)


def tabela_instituicoes(pooled: dict) -> tuple[str, str]:
    """Detecção precoce por instituição (pelo menos 1 trimestre antes)."""
    cabecalho = ["Modelo", "Instituições falidas", "Sinalizadas ≥1 tri antes",
                 "Taxa de detecção", "Antecedência média (trimestres)"]
    linhas_md = [linha_md(cabecalho), separador_md(len(cabecalho))]
    linhas_tex = ["\\begin{tabular}{lcccc}", "\\hline",
                  linha_tex(cabecalho), "\\hline"]
    for modelo, *_ in DEFINICOES_MODELOS:
        info = (pooled.get(modelo) or {}).get("deteccao_instituicoes")
        if not info:
            continue
        celulas = [modelo, numero(info.get("n_instituicoes_falidas"), 0),
                   numero(info.get("n_falidas_sinalizadas"), 0),
                   numero(info.get("taxa_deteccao_precoce")),
                   numero(info.get("antecedencia_media_trimestres"), 2)]
        linhas_md.append(linha_md(celulas))
        linhas_tex.append(linha_tex(celulas))
    linhas_tex += ["\\hline", "\\end{tabular}"]
    return "\n".join(linhas_md), "\n".join(linhas_tex)


def escrever_tabela(pasta: Path, nome: str, titulo: str, md: str,
                    tex: str, nota: str = "") -> None:
    """Grava a versão Markdown e a versão LaTeX de uma tabela."""
    pasta.mkdir(parents=True, exist_ok=True)
    conteudo_md = f"# {titulo}\n\n" + (nota + "\n\n" if nota else "") + md + "\n"
    with open(pasta / f"{nome}.md", "w", encoding="utf-8") as arquivo:
        arquivo.write(conteudo_md)
    conteudo_tex = (f"% {titulo} — gerado por src/evaluation/build_reports.py\n"
                    + tex + "\n")
    with open(pasta / f"{nome}.tex", "w", encoding="utf-8") as arquivo:
        arquivo.write(conteudo_tex)


# ----------------------------------------------------------------------------- #
# 4. Figuras
# ----------------------------------------------------------------------------- #
def gerar_figuras(resumos: dict, registros: dict, pooled: dict,
                  pasta: Path) -> list[str]:
    """Grava gráficos de AUPRC, Brier, AUPRC por fold e curvas P-R pooled."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("  [AVISO] matplotlib não instalado — figuras não geradas")
        return []

    pasta.mkdir(parents=True, exist_ok=True)
    criados = []
    modelos = [definicao[1] for definicao in DEFINICOES_MODELOS
               if definicao[1] in resumos]
    rotulos = [m.replace("TabFormer (pré-treino)", "TabFormer")
               .replace("TabFormer sem pré-treino", "TabFormer s/ pré") for m in modelos]

    if modelos:
        fig, eixo = plt.subplots(figsize=(10, 5))
        medias = [np.mean(resumos[m]["valores"]["auprc"]) if
                  resumos[m]["valores"]["auprc"] else 0.0 for m in modelos]
        desvios = [np.std(resumos[m]["valores"]["auprc"], ddof=1)
                   if len(resumos[m]["valores"]["auprc"]) > 1 else 0.0
                   for m in modelos]
        eixo.bar(rotulos, medias, yerr=desvios, capsize=4, color="#3b6ea5")
        eixo.set_ylabel("AUPRC média (± DP)")
        eixo.set_title("AUPRC por modelo — Rolling Origin")
        eixo.tick_params(axis="x", rotation=30)
        eixo.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        caminho = pasta / "auprc_medio.png"
        fig.savefig(caminho, dpi=150)
        plt.close(fig)
        criados.append(str(caminho))

        fig, eixo = plt.subplots(figsize=(10, 5))
        medias = [np.mean([v for v in resumos[m]["valores"]["brier"]
                           if v is not None]) if
                  any(v is not None for v in resumos[m]["valores"]["brier"])
                  else np.nan for m in modelos]
        eixo.bar(rotulos, medias, color="#a5453b")
        eixo.set_ylabel("Brier médio (menor é melhor)")
        eixo.set_title("Calibração por modelo")
        eixo.tick_params(axis="x", rotation=30)
        eixo.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        caminho = pasta / "brier_medio.png"
        fig.savefig(caminho, dpi=150)
        plt.close(fig)
        criados.append(str(caminho))

    folds_ordenados = sorted({f for por_fold in registros.values() for f in por_fold})
    if modelos and folds_ordenados:
        fig, eixo = plt.subplots(figsize=(10, 5))
        for modelo, rotulo in zip(modelos, rotulos):
            por_fold = registros[modelo]
            x = []
            y = []
            for fold in folds_ordenados:
                met = (por_fold.get(fold) or {}).get("metricas")
                if met and met.get("auprc") is not None:
                    x.append(fold)
                    y.append(float(met["auprc"]))
            if x:
                eixo.plot(x, y, marker="o", label=rotulo)
        eixo.set_ylabel("AUPRC")
        eixo.set_title("AUPRC por fold")
        eixo.grid(alpha=0.25)
        eixo.legend(fontsize=8)
        fig.tight_layout()
        caminho = pasta / "auprc_por_fold.png"
        fig.savefig(caminho, dpi=150)
        plt.close(fig)
        criados.append(str(caminho))

    curvas = 0
    fig, eixo = plt.subplots(figsize=(7, 6))
    for modelo, *_ in DEFINICOES_MODELOS:
        por_fold = registros.get(modelo, {})
        y_partes, p_partes = [], []
        for dado in por_fold.values():
            previsoes = carregar_previsoes(dado.get("previsoes"))
            if previsoes and "y_teste" in previsoes and "p_teste" in previsoes:
                y_partes.append(previsoes["y_teste"])
                p_partes.append(previsoes["p_teste"])
        if not y_partes:
            continue
        y = np.concatenate(y_partes)
        p = np.concatenate(p_partes)
        if len(np.unique(y)) < 2:
            continue
        precisao, revocacao, _ = precision_recall_curve(y, p)
        eixo.plot(revocacao, precisao,
                  label=modelo.replace("TabFormer (pré-treino)", "TabFormer"))
        curvas += 1
    if curvas:
        eixo.set_xlabel("Revocação")
        eixo.set_ylabel("Precisão")
        eixo.set_title("Curvas precisão-revocação — OOS poolado")
        eixo.grid(alpha=0.25)
        eixo.legend(fontsize=8)
        fig.tight_layout()
        caminho = pasta / "curvas_precisao_revocacao_pooled.png"
        fig.savefig(caminho, dpi=150)
        criados.append(str(caminho))
    plt.close(fig)
    return criados


# ----------------------------------------------------------------------------- #
# 5. Fluxo principal
# ----------------------------------------------------------------------------- #
def main() -> None:
    analisador = argparse.ArgumentParser(
        description="Consolida métricas, tabelas e figuras do experimento")
    analisador.add_argument("--pasta", "--pasta-metricas", dest="pasta_metricas",
                            type=str, default=str(METRICAS),
                            help="pasta com metricas_*.json e previsoes_*.npz")
    analisador.add_argument("--pasta-folds", type=str, default=str(FOLDS),
                            help="pasta com folds/fold_N (fallback das métricas)")
    analisador.add_argument("--folds", nargs="+", default=list(NOMES_FOLDS_PADRAO))
    analisador.add_argument("--saida-tabelas", type=str, default=str(TABELAS))
    analisador.add_argument("--saida-figuras", type=str, default=str(FIGURAS))
    argumentos = analisador.parse_args()

    pasta_metricas = Path(argumentos.pasta_metricas)
    pasta_folds = Path(argumentos.pasta_folds)
    pasta_tabelas = Path(argumentos.saida_tabelas)
    pasta_figuras = Path(argumentos.saida_figuras)

    registros = descobrir_metricas(pasta_metricas, pasta_folds,
                                   argumentos.folds)
    resumos = {modelo: resumir(por_fold)
               for modelo, por_fold in registros.items()}
    pooled = {}
    for modelo, por_fold in registros.items():
        metricas, _ = pooled_de(por_fold, modelo)
        if metricas:
            pooled[modelo] = metricas

    nota_protocolo = (
        "Protocolo Rolling Origin (3 janelas expansivas, embargo de 1 ano). "
        "θ* e a calibração são ajustados somente na validação de cada fold. "
        "AUPRC é a métrica principal; R@Top-1%/5% medem a capacidade de "
        "alertar com orçamento limitado de inspeção.")

    comparacao_md, comparacao_tex = tabela_comparacao(resumos, pooled)
    escrever_tabela(pasta_tabelas, "comparacao_modelos",
                    "Comparação de modelos — Rolling Origin",
                    comparacao_md, comparacao_tex, nota_protocolo)

    por_fold_md, por_fold_tex = tabela_por_fold(registros, argumentos.folds)
    escrever_tabela(pasta_tabelas, "resultados_por_fold",
                    "Resultados por fold (conjunto de teste)",
                    por_fold_md, por_fold_tex, nota_protocolo)

    pooled_md, pooled_tex = tabela_pooled(pooled)
    escrever_tabela(
        pasta_tabelas, "resultados_pooled_oos",
        "Resultados poolados — out-of-sample", pooled_md, pooled_tex,
        "Todas as previsões de teste dos folds são avaliadas em conjunto; "
        "o limiar vem das probabilidades de validação pooladas. "
        "Linhas marcadas com * são aproximações (média ponderada dos folds, "
        "sem previsões salvas).")

    inst_md, inst_tex = tabela_instituicoes(pooled)
    escrever_tabela(
        pasta_tabelas, "deteccao_instituicoes",
        "Detecção precoce por instituição", inst_md, inst_tex,
        "Contabiliza instituições falidas com pelo menos um alerta emitido "
        "ao menos um trimestre antes da entrada em regime especial.")

    figuras = gerar_figuras(resumos, registros, pooled, pasta_figuras)

    print("=" * 78)
    print("RELATÓRIOS — tabelas e figuras")
    print("=" * 78)
    print(comparacao_md)
    print("\nPooled OOS:")
    print(pooled_md)
    if not registros:
        print("\n[AVISO] Nenhuma métrica encontrada. Rode os treinos primeiro.")
    print(f"\nTabelas em {pasta_tabelas} | figuras em {pasta_figuras}")
    for caminho in figuras:
        print(f"  {caminho}")


if __name__ == "__main__":
    main()
