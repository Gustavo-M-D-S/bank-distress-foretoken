# -*- coding: utf-8 -*-
"""Resolução centralizada de caminhos usados pelo aplicativo Streamlit.

Toda localização de arquivo do app passa por aqui, e a origem de todos os
caminhos é `config.paths`. Os sufixos alternativos (`.csv`/`.csv.gz`) servem
apenas para continuar lendo os painéis já gerados em `data/interim/` enquanto
a migração para parquet não é concluída; a prioridade é sempre o caminho
canônico definido em `config/paths.py`.
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

from config import paths

NOME_REGESP = "Regesp_Internet_Exportar-1.csv"


def _primeiro_existente(candidatos: list[Path]) -> Path:
    """Devolve o primeiro caminho existente ou, se nenhum, o canônico."""
    for candidato in candidatos:
        if candidato.exists():
            return candidato
    return candidatos[0]


def _alternativas_csv(caminho: Path) -> list[Path]:
    """Caminho canônico seguido das versões CSV/CSV.GZ do mesmo prefixo."""
    return [caminho, caminho.with_suffix(".csv.gz"), caminho.with_suffix(".csv")]


def caminho_painel_longo() -> Path:
    """Painel longo (conta × instituição × período) em `data/interim/`."""
    return _primeiro_existente(_alternativas_csv(paths.IFDATA_LONG))


def caminho_painel_largo() -> Path:
    """Painel largo (instituição × período) em `data/interim/`."""
    return _primeiro_existente(_alternativas_csv(paths.IFDATA_WIDE))


def caminho_relatorio() -> Path:
    """Relatório de padronização em `data/interim/`."""
    return paths.RELATORIO_PADRONIZACAO


def caminho_regesp() -> Path:
    """Arquivo do REGESP dentro da pasta canônica `paths.RAW_REGESP`."""
    arquivos = sorted(paths.RAW_REGESP.glob("*.csv"))
    preferidos = [a for a in arquivos if "regesp" in a.name.lower()]
    if preferidos or arquivos:
        return (preferidos or arquivos)[0]
    return paths.RAW / NOME_REGESP


def pasta_tabformer() -> Path:
    """Pasta dos artefatos do TabFormer (`TABFORMER_PASTA` ou `paths.PROCESSED`)."""
    return Path(os.environ.get("TABFORMER_PASTA") or paths.PROCESSED)


def caminho_metadados() -> Path:
    """Metadados de tokens/rótulos do TabFormer (`metadata.json` é o canônico)."""
    return _primeiro_existente([
        pasta_tabformer() / "metadata.json",
        pasta_tabformer() / "metadados.json",
    ])


def caminho_classificador() -> Path:
    """Checkpoint do classificador TabFormer."""
    return pasta_tabformer() / "tabformer_classificador.pt"


def caminho_pre_treino() -> Path:
    """Checkpoint do pré-treino autossupervisionado."""
    return pasta_tabformer() / "tabformer_pre_treino.pt"


def caminho_metricas() -> Path:
    """Métricas oficiais em `paths.METRICAS`, com legado na pasta de artefatos."""
    return _primeiro_existente([
        paths.METRICAS / "metricas_teste.json",
        pasta_tabformer() / "metricas_teste.json",
    ])


def caminho_atributos() -> Path:
    """Atributos contínuos (Parquet canônico, com fallback para o CSV legado)."""
    return _primeiro_existente([
        pasta_tabformer() / "features_continuous.parquet",
        pasta_tabformer() / "atributos_continuos.csv",
    ])


def caminho_X_teste() -> Path:
    """Tokens de teste (podem ser `[N, F]` ou `[N, K, F]`)."""
    return pasta_tabformer() / "X_teste.npy"


def caminho_M_teste() -> Path:
    """Máscara temporal de teste `[N, K]` (esquema hierárquico)."""
    return pasta_tabformer() / "M_teste.npy"


def caminho_log_treino() -> Path:
    """Log do treinamento disparado pela interface (nunca em `/tmp`)."""
    return paths.OUTPUTS / "tabformer_app.log"


def ler_tabela(caminho: Path | str) -> pd.DataFrame:
    """Lê parquet (caminho canônico) ou CSV `;` (painéis legados)."""
    caminho = Path(caminho)
    if caminho.suffix == ".parquet":
        return pd.read_parquet(caminho)
    return pd.read_csv(caminho, sep=";", encoding="utf-8-sig", low_memory=False)


def carregar_regesp() -> pd.DataFrame:
    """Lê o REGESP e padroniza `cnpj8`, `data_inicio` e `data_fim`.

    Devolve um quadro vazio quando o arquivo ainda não foi depositado em
    `data/raw/regesp/`.
    """
    caminho = caminho_regesp()
    if not caminho.exists():
        return pd.DataFrame()
    reg = ler_tabela(caminho)
    reg["Cnpj"] = (reg["Cnpj"].astype(str)
                   .str.replace(r"\D", "", regex=True).str.zfill(14))
    reg["cnpj8"] = reg["Cnpj"].str[:8]
    reg["data_inicio"] = pd.to_datetime(reg["DataInicioRegime"], errors="coerce")
    reg["data_fim"] = pd.to_datetime(reg["DataFimRegime"], errors="coerce")
    return reg
