#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Esqueleto de coleta do IFData (Banco Central do Brasil).

STATUS
------
Este módulo **não baixa arquivos de verdade**: os CSVs crus já estão versionados
em ``data/raw/ifdata_olinda`` (formato snake 2000-2013 e Pascal 2014-2024) e em
``data/raw/ifdata_1994_1999`` (semestral, fora do escopo). A implementação de um
download automático fica explícita em ``baixar_lote``, que levanta
``NotImplementedError`` em vez de silenciosamente inventar dados.

CRITÉRIOS DO PLANO QUE A COLETA/PADRONIZAÇÃO DEVE RESPEITAR
-----------------------------------------------------------
1. Período trimestral de 2000 a 2024; 1994-1999 (semestral) não entra no painel.
2. Relatórios Ativo, Passivo, Demonstração de Resultado (DRE) e **Resumo**.
   O Resumo de 2000-2012 NÃO pode ser descartado: é dele que vêm Índice de
   Basileia, Índice de Imobilização e PR/RWA.
3. Tokens textuais ``NA``, ``-``, ``null`` e ``""`` são nulos legítimos e devem
   ser contabilizados como tal **antes** da trava de 2% de perda na conversão
   numérica. Marcar ``-`` como zero inflaria contas e quebraria a taxa de erro.
4. O painel largo NÃO deve usar ``.fill_null(0.0)``: ausência de conta é
   diferente de saldo zero (principalmente em DRE acumulada).
5. ``cod_inst`` com 8 dígitos (é a raiz do CNPJ); chave de deduplicação
   ``(cod_inst, ano_mes, nome_relatorio, nome_coluna_completa)``.
6. Nunca somar a mesma rubrica de relatórios diferentes sem prefixo: o pivot
   antigo duplicava ``Ativo Total`` (Resumo + Ativo).

A padronização efetiva vive em ``src/processing/standardize_ifdata.py`` (arquivo
de outra frente). Os pontos 2-4 estão documentados aqui para auditoria; se o
código ainda não refletir isso, a correção deve ser feita lá.

USO
---
    python -m src.collection.download_ifdata            # valida o cache local
    python -m src.collection.download_ifdata --baixar   # reporta não implementado
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import polars as pl

RAIZ = Path(__file__).resolve().parents[2]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from config.paths import RAW_IFDATA, RAW_HISTORICO  # noqa: E402

# critérios legíveis por máquina (usados por `validar_cache` e pela documentação)
CRITERIOS_DOWNLOAD = {
    "ano_inicial": 2000,
    "ano_final": 2024,
    "frequencia": "trimestral",
    "relatorios": ("Ativo", "Passivo", "Resultado", "Resumo"),
    "manter_resumo_2000_2012": True,
    "tokens_nulos": ("NA", "-", "null", ""),
    "limite_perda_conversao": 0.02,
    "preencher_ausentes_com_zero": False,
    "cod_inst_digitos": 8,
}

RELATORIOS = {
    "Ativo": "Ativo",
    "Passivo": "Passivo",
    "Resultado": "Resultado",
    "Resumo": "Resumo",
}
PADRAO_ARQUIVO = re.compile(r"^IFDATA_(\d{6})_(Ativo|Passivo|Resultado|Resumo)\.(csv|txt)$")


def baixar_lote(pasta_destino: Path | str | None = None,
                ano_inicial: int = CRITERIOS_DOWNLOAD["ano_inicial"],
                ano_final: int = CRITERIOS_DOWNLOAD["ano_final"]) -> list[Path]:
    """Reservado ao download automático. Não implementado (dados já versionados).

    Levanta ``NotImplementedError`` com os critérios esperados: um download
    parcial geraria painel incompleto e um fallback silencioso é pior que erro.
    """
    raise NotImplementedError(
        "Download automático do IFData não implementado. Use os arquivos já "
        f"presentes em {RAW_IFDATA} (2000-2024, trimestral) e rode "
        "`python -m src.processing.standardize_ifdata`. Critérios: "
        f"{CRITERIOS_DOWNLOAD}")


def listar_arquivos(pasta: Path | str | None = None) -> list[Path]:
    """Lista os arquivos crus IFData com nome no padrão esperado."""
    origem = Path(pasta) if pasta is not None else RAW_IFDATA
    if not origem.exists():
        raise FileNotFoundError(f"Pasta IFData não encontrada: {origem}")
    return sorted(p for p in origem.iterdir()
                  if p.is_file() and PADRAO_ARQUIVO.match(p.name))


def validar_cache(pasta: Path | str | None = None) -> pl.DataFrame:
    """Resume o cache local por relatório e era contábil (2000-2013 / 2014-2024).

    Falha com erro claro se não houver arquivos: não há substituto para dados
    crus ausentes.
    """
    arquivos = listar_arquivos(pasta)
    if not arquivos:
        raise FileNotFoundError(
            f"Nenhum IFDATA_AAAAMM_<Relatorio>.csv em {pasta or RAW_IFDATA}. "
            "Os dados crus são pré-requisito do pipeline.")
    registros = []
    for caminho in arquivos:
        encontrado = PADRAO_ARQUIVO.match(caminho.name)
        if encontrado is None:
            continue
        periodo, relatorio = encontrado.group(1), encontrado.group(2)
        registros.append({
            "arquivo": caminho.name,
            "ano_mes": periodo,
            "ano": int(periodo[:4]),
            "relatorio": relatorio,
            "era": "2000-2013" if int(periodo[:4]) < 2014 else "2014-2024",
        })
    quadro = pl.DataFrame(registros)
    print(f"  {quadro.height} arquivos em {pasta or RAW_IFDATA}")
    for (relatorio, era), grupo in quadro.group_by(["relatorio", "era"],
                                                    maintain_order=True):
        print(f"    {relatorio:10s} {era:10s}: {grupo.height} arquivos")
    if not quadro.filter((pl.col("ano") >= 2000) & (pl.col("ano") <= 2012)
                         & (pl.col("relatorio") == "Resumo")).height:
        print("  [AVISO] Nenhum Resumo em 2000-2012 — verificar padronização "
              "(o Resumo desse período NÃO deve ser descartado).")
    return quadro


def principal() -> int:
    analisador = argparse.ArgumentParser(
        description="Valida o cache local de arquivos IFData (coleta sem rede)")
    analisador.add_argument("--pasta", default=str(RAW_IFDATA))
    analisador.add_argument("--baixar", action="store_true",
                            help="tentativa explícita de download (não implementada)")
    args = analisador.parse_args()
    if args.baixar:
        try:
            baixar_lote(args.pasta)
        except NotImplementedError as exc:
            print(f"[INFORMATIVO] {exc}")
        return 2
    try:
        validar_cache(args.pasta)
    except FileNotFoundError as exc:
        print(f"[ERRO] {exc}", file=sys.stderr)
        return 1
    print(f"  Arquivos semestrais 1994-1999 em {RAW_HISTORICO}: fora do escopo")
    return 0


if __name__ == "__main__":
    raise SystemExit(principal())
