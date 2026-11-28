# -*- coding: utf-8 -*-
"""
Caminhos canônicos do projeto (única fonte de verdade).

Todos os módulos em `src/`, os scripts de reprodução e o app Streamlit devem
importar daqui, em vez de montar caminhos com `os.path.join` espalhados.
"""

from __future__ import annotations

from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]

CONFIG = RAIZ / "config"
DADOS = RAIZ / "data"
RAW = DADOS / "raw"
INTERIM = DADOS / "interim"
PROCESSED = DADOS / "processed"

RAW_IFDATA = RAW / "ifdata_olinda"
RAW_CADASTRO = RAW / "ifdata_cadastro"
RAW_HISTORICO = RAW / "ifdata_1994_1999"
RAW_REGESP = RAW / "regesp"
RAW_MACRO = RAW / "macro_sgs"

IFDATA_LONG = INTERIM / "ifdata_long.parquet"
IFDATA_WIDE = INTERIM / "ifdata_wide.parquet"
RELATORIO_PADRONIZACAO = INTERIM / "standardization_report.txt"

FEATURES_PANEL = PROCESSED / "features_panel.parquet"
FOLDS = PROCESSED / "folds"
INDICE_FOLDS = FOLDS / "fold_index.json"

OUTPUTS = RAIZ / "outputs"
MODELOS = OUTPUTS / "models"
METRICAS = OUTPUTS / "metrics"
TABELAS = OUTPUTS / "tables"
FIGURAS = OUTPUTS / "figures"

APP = RAIZ / "app"
DOCS = RAIZ / "docs"
TESTES = RAIZ / "tests"
ARQUIVO_EXPERIMENTO = CONFIG / "experiment.yaml"


def pasta_fold(nome: str) -> Path:
    """Pasta de um fold do Rolling Origin (ex.: `fold_1`)."""
    return FOLDS / nome


def arquivo_fold(nome: str, nome_arquivo: str) -> Path:
    """Arquivo dentro da pasta de um fold."""
    return pasta_fold(nome) / nome_arquivo


def garantir_diretorios() -> None:
    """Cria as pastas de saída que podem não existir num clone limpo."""
    for pasta in (INTERIM, PROCESSED, FOLDS, MODELOS, METRICAS, TABELAS, FIGURAS,
                  RAW_IFDATA, RAW_CADASTRO, RAW_HISTORICO, RAW_REGESP, RAW_MACRO):
        pasta.mkdir(parents=True, exist_ok=True)
