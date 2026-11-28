#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Reconciliação entre o ``cod_inst`` do IFData e o CNPJ do REGESP.

O ``cod_inst`` do IFData é, em geral, a raiz de 8 dígitos do CNPJ; em bases
legadas podem aparecer códigos alternativos (``C0...``). A reconciliação é
audível: cada instituição recebe ``metodo`` e ``confianca``. Nunca se inventa
correspondência por proximidade baixa — abaixo do limiar o par fica sem match e
o rótulo simplemente não é aplicado.

USO
---
    python -m src.processing.reconcile_entities
    python -m src.processing.reconcile_entities --saida data/processed/mapeamento_entidades.csv
"""
from __future__ import annotations

import argparse
import difflib
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path

import polars as pl

RAIZ = Path(__file__).resolve().parents[2]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from config.paths import (INDICE_FOLDS, INTERIM, PROCESSED,  # noqa: E402
                          RAW_REGESP)
from src.processing.parse_regesp import ARQUIVO_PADRAO, carregar_eventos  # noqa: E402

ARQUIVO_MANUAL_PADRAO = PROCESSED / "mapeamento_manual_entidades.csv"
LIMIAR_NOME = 0.92
SUFIXOS_IGNORADOS = (
    "ltda", "sa", "s a", "sao", "s.a", "me", "eireli",
    "credito financiamento investimento", "administradora de consorcio",
)


def normalizar_cnpj(valor: object | None) -> str | None:
    """Extrai os 8 primeiros dígitos de um CNPJ; devolve nulo se inválido."""
    if valor is None:
        return None
    digitos = "".join(c for c in str(valor) if c.isdigit())
    return digitos[:8].zfill(8) if len(digitos) >= 8 else None


def normalizar_nome(valor: str | None) -> str:
    """Nome comparável: sem acento, pontuação ou sufixos societários comuns."""
    if valor is None:
        return ""
    bruto = unicodedata.normalize("NFKD", str(valor)).encode("ascii", "ignore").decode()
    texto = " ".join(bruto.lower().replace("-", " ").split())
    partes = [p for p in texto.split() if p not in SUFIXOS_IGNORADOS]
    return " ".join(partes)


def carregar_mapa_manual(caminho: Path | str | None = None) -> dict[str, str]:
    """Lê ``cod_inst;cnpj8`` de um CSV opcional de exceções auditáveis.

    Arquivo ausente significa "sem exceções" — não há aliases embutidos no código.
    """
    origem = Path(caminho) if caminho is not None else ARQUIVO_MANUAL_PADRAO
    if not origem.exists():
        return {}
    quadro = pl.read_csv(origem, separator=";", encoding="utf8-lossy",
                         schema_overrides={"cod_inst": pl.String, "cnpj8": pl.String})
    faltantes = {"cod_inst", "cnpj8"} - set(quadro.columns)
    if faltantes:
        raise ValueError(f"Mapa manual {origem} sem colunas {sorted(faltantes)}")
    quadro = quadro.select("cod_inst", "cnpj8")
    return {str(c).strip().zfill(8): normalizar_cnpj(cnpj)
            for c, cnpj in quadro.iter_rows() if normalizar_cnpj(cnpj)}


def reconciliar_entidades(codigos_ifdata: list[str] | set[str],
                          eventos: pl.DataFrame,
                          nomes_ifdata: dict[str, str] | None = None,
                          mapa_manual: dict[str, str] | None = None,
                          limiar_nome: float = LIMIAR_NOME) -> pl.DataFrame:
    """Devolve ``(cod_inst, cnpj8, metodo, confianca)`` para cada código do painel.

    Ordem de decisão: CNPJ exato -> mapa manual -> similaridade de nome (apenas
    se o melhor candidato for único e ``>= limiar_nome``) -> sem correspondência.
    """
    if not 0.0 < limiar_nome <= 1.0:
        raise ValueError(f"limiar_nome deve estar em (0, 1]; recebido {limiar_nome}")
    mapa_manual = dict(mapa_manual or {})
    nomes_ifdata = dict(nomes_ifdata or {})
    cnpjs = {c for c in eventos["cnpj8"].to_list() if c is not None}
    nomes_por_cnpj: dict[str, list[str]] = defaultdict(list)
    for cnpj, nome in eventos.select("cnpj8", "NomeIf").iter_rows():
        if cnpj is not None and nome:
            nomes_por_cnpj[cnpj].append(normalizar_nome(nome))
    candidatos = sorted({n for lista in nomes_por_cnpj.values() for n in lista if n})

    registros = []
    for codigo in sorted({str(c) for c in codigos_ifdata}):
        cod = codigo.strip().zfill(8) if codigo.strip().isdigit() else codigo.strip()
        if cod in cnpjs:
            metodo, cnpj, confianca = "exato", cod, 1.0
        elif cod in mapa_manual and mapa_manual[cod] in cnpjs:
            metodo, cnpj, confianca = "manual", mapa_manual[cod], 1.0
        elif normalizar_nome(nomes_ifdata.get(codigo) or nomes_ifdata.get(cod)):
            nome = normalizar_nome(nomes_ifdata.get(codigo) or nomes_ifdata.get(cod))
            pontuacoes = sorted(
                ((difflib.SequenceMatcher(None, nome, candidato).ratio(), candidato)
                 for candidato in candidatos), reverse=True)
            melhor, segundo = pontuacoes[0], pontuacoes[1] if len(pontuacoes) > 1 else (0.0, "")
            if melhor[0] >= limiar_nome and melhor[0] - segundo[0] > 0.01:
                destino = next(c for c, nomes in nomes_por_cnpj.items() if melhor[1] in nomes)
                metodo, cnpj, confianca = "nome", destino, round(melhor[0], 4)
            else:
                metodo, cnpj, confianca = "nenhum", None, 0.0
        else:
            metodo, cnpj, confianca = "nenhum", None, 0.0
        registros.append({"cod_inst": cod, "cnpj8": cnpj,
                          "metodo": metodo, "confianca": confianca})
    return pl.DataFrame(registros)


def mapa_codigo_para_cnpj(mapeamento: pl.DataFrame) -> dict[str, str]:
    """Mapa ``cod_inst -> cnpj8`` com apenas correspondências confiáveis."""
    return dict(zip(mapeamento["cod_inst"].to_list(),
                    mapeamento["cnpj8"].to_list()))


def carregar_codigos_painel(caminho: Path | str | None = None) -> list[str]:
    """Lê os ``cod_inst`` distintos do painel largo (parquet ou CSV legado)."""
    if caminho is not None:
        origem = Path(caminho)
    else:
        origem = INTERIM / "ifdata_wide.parquet"
        if not origem.exists():
            origem = INTERIM / "ifdata_wide.csv"
    if not origem.exists():
        raise FileNotFoundError(f"Painel IFData não encontrado: {origem}")
    if origem.suffix == ".parquet":
        quadro = pl.read_parquet(origem, columns=["cod_inst"])
    else:
        quadro = pl.read_csv(origem, separator=";", encoding="utf8-lossy",
                             schema_overrides={"cod_inst": pl.String},
                             columns=["cod_inst"])
    return [str(c).strip().zfill(8) for c in quadro["cod_inst"].unique().to_list()]


def principal() -> int:
    analisador = argparse.ArgumentParser(
        description="Reconcilia cod_inst do IFData com o CNPJ do REGESP")
    analisador.add_argument("--painel", default=None)
    analisador.add_argument("--regesp", default=str(ARQUIVO_PADRAO))
    analisador.add_argument("--mapa-manual", default=str(ARQUIVO_MANUAL_PADRAO))
    analisador.add_argument("--saida", default=str(PROCESSED / "mapeamento_entidades.csv"))
    analisador.add_argument("--limiar-nome", type=float, default=LIMIAR_NOME)
    args = analisador.parse_args()

    eventos = carregar_eventos(args.regesp)
    codigos = carregar_codigos_painel(args.painel)
    mapeamento = reconciliar_entidades(
        codigos, eventos, mapa_manual=carregar_mapa_manual(args.mapa_manual),
        limiar_nome=args.limiar_nome)
    print(f"  {mapeamento.height} instituições do painel | "
          f"{int(mapeamento['cnpj8'].is_not_null().sum())} reconciliadas")
    for metodo, grupo in mapeamento.group_by("metodo", maintain_order=True):
        print(f"    {metodo:8s}: {grupo.height}")
    destino = Path(args.saida)
    destino.parent.mkdir(parents=True, exist_ok=True)
    mapeamento.write_csv(destino, separator=";")
    print(f"  mapa gravado em {destino}")
    print(f"  (índice de folds: {INDICE_FOLDS}; não é usado nesta etapa)")
    return 0


if __name__ == "__main__":
    raise SystemExit(principal())
