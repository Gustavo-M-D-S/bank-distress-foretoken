#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""verificar_conjunto_tabformer.py — valida o conjunto gerado pelo `02`.

Implementado em **polars** (mesmo motor do resto do pipeline).

Checagens:
  1. Formatos e faixas de tokens (0 = ausente, 1 = máscara, 2+ = faixas);
  2. Coerência entre metadados e arquivos (nº de campos, vocabulários);
  3. Ausência de vazamento de instituições entre treino/validação/teste;
  4. Contagem de positivos por divisão e cruzamento com o REGESP.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import polars as pl

# Raiz do projeto no PATH para executar tanto como script
# (`python src/evaluation/verify_dataset.py`) quanto como módulo
# (`python -m src.evaluation.verify_dataset`). O núcleo migrou de
# `tabformer_nucleo.py` para `src/modeling/tabformer_core.py`.
RAIZ_PROJETO = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
if RAIZ_PROJETO not in sys.path:
    sys.path.insert(0, RAIZ_PROJETO)

from src.modeling.tabformer_core import pasta_dados  # noqa: E402

PASTA = pasta_dados()
DIRETORIO_ARQUIVOS = os.path.dirname(os.path.abspath(__file__))
ARQUIVO_PARQUET = os.path.join(PASTA, "features_continuous.parquet")
ARQUIVO_CSV = os.path.join(PASTA, "atributos_continuos.csv")
ARQUIVO_ATRIBUTOS = (ARQUIVO_PARQUET if os.path.exists(ARQUIVO_PARQUET)
                     else ARQUIVO_CSV)
ARQUIVO_METADADOS = os.path.join(PASTA, "metadata.json")
if not os.path.exists(ARQUIVO_METADADOS):
    ARQUIVO_METADADOS = os.path.join(PASTA, "metadados.json")
ARQUIVO_REGESP = os.path.join(DIRETORIO_ARQUIVOS, "Regesp_Internet_Exportar-1.csv")
DIVISOES = ("treino", "validacao", "teste")


def _ler_atributos(colunas: list[str] | None = None) -> pl.DataFrame:
    """Lê as features contínuas (Parquet canônico ou CSV legado)."""
    if ARQUIVO_ATRIBUTOS.endswith(".parquet"):
        quadro = pl.read_parquet(ARQUIVO_ATRIBUTOS, columns=colunas)
    else:
        quadro = pl.read_csv(ARQUIVO_ATRIBUTOS, separator=";", columns=colunas,
                             schema_overrides={"cod_inst": pl.String,
                                               "periodo": pl.String})
    return quadro.with_columns(pl.col("cod_inst").cast(pl.String),
                               pl.col("periodo").cast(pl.String))


def _cnpjs_falidos() -> set[str]:
    """cnpj8 das instituições em regime especial na janela 2000-2024."""
    if not os.path.exists(ARQUIVO_REGESP):
        return set()
    reg = pl.read_csv(ARQUIVO_REGESP, separator=";", encoding="utf8-lossy",
                      infer_schema_length=0, ignore_errors=True)
    reg = reg.rename({c: c.replace("\ufeff", "").strip() for c in reg.columns})
    return set(reg["Cnpj"].fill_null("").str.replace_all(r"\D", "")
               .str.slice(0, 8).str.zfill(8).unique().to_list())


def principal() -> None:
    with open(ARQUIVO_METADADOS, encoding="utf-8") as arquivo:
        metadados = json.load(arquivo)

    nomes = metadados["nomes_campos"]
    vocabularios = metadados["vocabularios"]
    print(f"campos={metadados['n_campos']} | horizonte={metadados['horizonte_dias']} dias "
          f"| contadores={metadados['contadores']}")

    falhas: list[str] = []

# 1) tokens em faixa valida e formatos
    esquema = metadados.get("esquema_tokens", "v1")
    for divisao in DIVISOES:
        X = np.load(os.path.join(PASTA, f"X_{divisao}.npy"))
        y = np.load(os.path.join(PASTA, f"y_{divisao}.npy"))
        mascara_arquivo = None
        if esquema == "v2":
            M = np.load(os.path.join(PASTA, f"M_{divisao}.npy"))
            mascara_arquivo = M
            print()
            print(f"[{divisao}] X={X.shape} {X.dtype} | y={y.shape} {y.dtype} | ")
            print(f"      M={M.shape} | positivos={int(y.sum())} ({y.mean():.4%})")
            if X.shape[0] != y.shape[0] or X.shape[0] != M.shape[0]:
                falhas.append(f"{divisao}: X[{X.shape[0]}], y[{y.shape[0]}], "
                              f"M[{M.shape[0]}] danificados")
            V = X.reshape(X.shape[0] * X.shape[1], X.shape[2])
            mm = M.reshape(-1)
            Y = np.tile(y, X.shape[1])
            Xv, yv = V[mm == 1], Y[mm == 1]
            print(f"      aplainado: Xv={Xv.shape} (validos={int(mm.sum())})")
        else:
            print()
            print(f"[{divisao}] X={X.shape} {X.dtype} | y={y.shape} {y.dtype} | ")
            print(f"      positivos={int(y.sum())} ({y.mean():.4%})")
            Xv, yv = X, y
        if Xv.shape[1] != len(nomes):
            falhas.append(f"{divisao}: {Xv.shape[1]} colunas != {len(nomes)} campos")
        for i, campo in enumerate(nomes):
            coluna = Xv[:, i]
            if coluna.min() < 0 or coluna.max() >= vocabularios[campo]:
                falhas.append(f"{divisao}/{campo}: token fora de [0, "
                              f"{vocabularios[campo] - 1}] (min={coluna.min()}, "
                              f"max={coluna.max()})")
            if campo == "trimestre" and coluna.max() > 5:
                falhas.append(f"{divisao}/trimestre: token inesperado {coluna.max()}")
        mascara = Xv == 1
        if mascara.any():
            falhas.append(f"{divisao}: {int(mascara.sum())} tokens de [MASK] "
                          f"vazaram para o teste")
    # 2) vazamento de instituições entre divisões
    atributos = _ler_atributos(["cod_inst", "divisao", "rotulo"])
    conjuntos = {d: set(atributos.filter(pl.col("divisao") == d)["cod_inst"].unique().to_list())
                 for d in DIVISOES}
    for a, b in (("treino", "validacao"), ("treino", "teste"), ("validacao", "teste")):
        interseccao = conjuntos[a] & conjuntos[b]
        print(f"interseção {a} x {b}: {len(interseccao)} instituições")
        if interseccao:
            falhas.append(f"vazamento entre {a} e {b}: {sorted(interseccao)[:5]}")

    # 3) contagens de positivos vs arquivos
    for divisao in DIVISOES:
        no_csv = int(atributos.filter(pl.col("divisao") == divisao)["rotulo"].sum())
        y = np.load(os.path.join(PASTA, f"y_{divisao}.npy"))
        if no_csv != int(y.sum()):
            falhas.append(f"{divisao}: CSV={no_csv} != NPY={int(y.sum())}")

    # 4) cruzamento com o REGESP (informativo: quantas instituições falidas por divisão)
    falidos = _cnpjs_falidos()
    if falidos:
        print(f"\nREGESP: {len(falidos)} instituições em regime especial (2000-2024)")
        for divisao in DIVISOES:
            codigos = conjuntos[divisao]
            positivos = int(atributos.filter(pl.col("divisao") == divisao)["rotulo"].sum())
            print(f"  {divisao:9s}: {len(codigos & falidos):3d} instituições falidas no painel "
                  f"| {positivos:4d} linhas rotuladas como distress")
        if int(atributos["rotulo"].sum()) == 0:
            falhas.append("nenhum rótulo positivo: o cruzamento com o REGESP falhou")

    print("\n" + ("FALHAS: " + " | ".join(falhas) if falhas
                  else "VERIFICAÇÃO OK: sem falhas"))


if __name__ == "__main__":
    principal()
