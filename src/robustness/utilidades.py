# -*- coding: utf-8 -*-
"""Utilitários compartilhados pelas CLIs de robustez.

A tabela de previsões esperada é um CSV/Parquet com, no mínimo:

| Coluna | Significado |
|---|---|
| `cod_inst` | identificador da instituição (unidade do block bootstrap) |
| `y`        | rótulo binário (1 = *distress*) |
| `prob`     | probabilidade/score do modelo |
| `modelo`   | nome do modelo (opcional; default `tabformer`) |
| `janela_k`, `horizonte_dias`, `lag_publicacao_dias` | dimensões da ablação (opcionais) |
| `segmento`, `porte`, `ativo_total` | usados na análise por subgrupos (opcionais) |
"""
from __future__ import annotations

import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from config import paths

NOMES_CANONICOS = {
    "cod_inst": ("cod_inst", "codigo", "id", "cnpj8", "instituicao"),
    "y": ("y", "rotulo", "alvo", "target", "distress"),
    "prob": ("prob", "probabilidade", "prob_distress", "score", "previsao"),
}

SEGMENTOS = ("Bancos", "Cooperativas", "Não-Bancos")
PORTES = ("S1", "S2", "S3", "S4", "S5")


def sem_acentos(texto) -> str:
    """Normaliza texto para comparar colunas e categorias sem acentos."""
    bruto = unicodedata.normalize("NFKD", str(texto))
    return "".join(c for c in bruto if not unicodedata.combining(c)).lower().strip()


def carregar_configuracao(caminho: str | Path | None = None) -> dict:
    """Lê `config/experiment.yaml` (caminho canônico de `config.paths`)."""
    alvo = Path(caminho) if caminho else paths.ARQUIVO_EXPERIMENTO
    with open(alvo, "r", encoding="utf-8") as arquivo:
        return yaml.safe_load(arquivo)


def carregar_previsoes(caminho: str | Path) -> pd.DataFrame:
    """Lê e padroniza uma tabela de previsões para as rotinas de robustez."""
    alvo = Path(caminho)
    if not alvo.exists():
        raise FileNotFoundError(f"Tabela de previsões não encontrada: {alvo}")
    if alvo.suffix.lower() in (".parquet", ".pq"):
        quadro = pd.read_parquet(alvo)
    else:
        quadro = pd.read_csv(alvo, sep=None, engine="python", encoding="utf-8-sig")

    quadro.columns = [sem_acentos(c).replace(" ", "_") for c in quadro.columns]
    renomes = {}
    for canonico, aliases in NOMES_CANONICOS.items():
        if canonico in quadro.columns:
            continue
        for alias in aliases:
            if alias in quadro.columns:
                renomes[alias] = canonico
                break
    quadro = quadro.rename(columns=renomes)

    faltantes = [c for c in ("cod_inst", "y", "prob") if c not in quadro.columns]
    if faltantes:
        raise ValueError(
            "A tabela de previsões precisa das colunas " + ", ".join(faltantes)
            + f". Colunas encontradas: {list(quadro.columns)}"
        )

    quadro["cod_inst"] = quadro["cod_inst"].astype(str).str.strip()
    quadro["y"] = pd.to_numeric(quadro["y"], errors="coerce").fillna(0).astype(np.int8)
    quadro["prob"] = pd.to_numeric(quadro["prob"], errors="coerce").fillna(0.0).astype(float)
    for dimensao in ("janela_k", "horizonte_dias", "lag_publicacao_dias"):
        if dimensao in quadro.columns:
            quadro[dimensao] = pd.to_numeric(quadro[dimensao], errors="coerce")
    if "modelo" not in quadro.columns:
        quadro["modelo"] = "tabformer"
    quadro["modelo"] = quadro["modelo"].astype(str)
    return quadro


def classificar_segmento(valor) -> str:
    """Mapeia a descrição do IFData para Bancos/Cooperativas/Não-Bancos."""
    texto = sem_acentos(valor)
    if "cooperativ" in texto:
        return "Cooperativas"
    if "banco" in texto or "bancaria" in texto or "banqueiro" in texto:
        return "Bancos"
    return "Não-Bancos"


def classificar_portes(quadro: pd.DataFrame,
                       coluna_ativo: str = "ativo_total") -> pd.Series:
    """Atribui S1 (menor ativo) a S5 (maior ativo) por quintis.

    Usa a mediana do ativo por instituição para não deixar que instituições com
    mais trimestres dominem os cortes. `rank(method='first')` evita erro do
    `qcut` quando há empates.
    """
    if "ativo_total" not in quadro.columns:
        return pd.Series(["S1"] * len(quadro), index=quadro.index, dtype=str)

    ativo = pd.to_numeric(quadro[coluna_ativo], errors="coerce")
    medio = ativo.fillna(ativo.groupby(quadro["cod_inst"]).transform("median"))
    medio = medio.fillna(0.0)
    faixas = pd.qcut(medio.rank(method="first"), 5,
                     labels=False, duplicates="drop")
    return faixas.map(lambda i: PORTES[int(i)] if pd.notna(i) else "S1").astype(str)


def adicionar_grupos(quadro: pd.DataFrame) -> pd.DataFrame:
    """Acrescenta `segmento` e `porte` padronizados ao quadro de previsões."""
    resultado = quadro.copy()

    origem_segmento = next(
        (c for c in ("segmento", "tipo_instituicao", "tipo", "descricao")
         if c in resultado.columns), None)
    if origem_segmento is None:
        resultado["segmento"] = "Não-Bancos"
    else:
        resultado["segmento"] = resultado[origem_segmento].map(classificar_segmento)
    resultado["segmento"] = pd.Categorical(
        resultado["segmento"], categories=SEGMENTOS, ordered=True)

    if "porte" in resultado.columns:
        portes = resultado["porte"].astype(str).str.strip().str.upper()
        resultado["porte"] = portes.where(portes.isin(PORTES), "S1")
    else:
        resultado["porte"] = classificar_portes(resultado)
    return resultado
