#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
standardize_ifdata.py
=====================
Padroniza e consolida os arquivos IFData do Banco Central do Brasil
(2000 a 2024, trimestral).

Reescrito em **polars** (não pandas): a origem tem 2,3 GB em 446 arquivos e o
painel longo passa de 11,7 milhões de linhas; com polars o processamento roda
em minutos e sem estourar a memória da máquina.

FONTES / FORMATOS ENCONTRADOS EM `data/raw/ifdata_olinda/`:
  * Formato SNAKE  (2000-2013): colunas em minúsculo com "_" e decimal com vírgula
      -> tipo_instituicao;cod_inst;ano_mes;nome_relatorio;...;saldo
  * Formato PASCAL (2014-2024): colunas em PascalCase e decimal com ponto
      -> TipoInstituicao;CodInst;AnoMes;NomeRelatorio;...;Saldo
  * Formato RANKING (1994-1999): semestral, "ranking;instituicao;...".
      FORA DO ESCOPO (o orientando optou por 2000 em diante, trimestral).

O QUE ESTE SCRIPT FAZ MELHOR QUE A VERSÃO ANTERIOR (Gemini/GNN):
  1. Detecta o formato automaticamente por arquivo (não assume só um padrão);
  2. Normaliza os NOMES DAS COLUNAS dos dois formatos para um schema único;
  3. Converte `saldo` de texto BR (vírgula) ou internacional (ponto) de forma
     segura, validando a taxa de erros de conversão por arquivo;
  4. Padroniza `cod_inst` com zero à esquerda (8 dígitos) e valida presença;
  5. CORRIGE O BUG DE DUPLA CONTAGEM: o pivot do código anterior (Gemini)
     somava 'Ativo Total', 'Patrimônio Líquido', 'Captações', etc. que existem
     no Resumo E no relatório detalhado, DOBRANDO os valores (verificado: o
     Ativo Total do 00058338/201403 saiu 2x maior em gnn_nodes_features.csv).
     Aqui cada coluna larga leva o prefixo do relatório e o nome completo;
  6. Preserva ausências como nulo (nunca `fill_null(0.0)`);
  7. Gera um RELATÓRIO DE QUALIDADE em texto (para conferência na dissertação).

SAÍDAS (pasta `data/interim/`)
------------------------------
  * ifdata_long.parquet            -> formato longo (1 linha por conta/inst./período)
  * ifdata_wide.parquet            -> matriz larga  (1 linha por inst./período)
  * standardization_report.txt     -> relatório de qualidade da padronização

USO
---
    python -m src.processing.standardize_ifdata
    python -m src.processing.standardize_ifdata --limite 12 --pasta-saida /tmp/teste_00   # teste rápido
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
from datetime import datetime

import polars as pl

# ----------------------------------------------------------------------------- #
# 0. Configurações
# ----------------------------------------------------------------------------- #
# `config/paths.py` é a única fonte de verdade dos caminhos (padrão AEA).
from config.paths import IFDATA_LONG, IFDATA_WIDE, INTERIM, RAW_IFDATA

PASTA_ORIGEM = str(RAW_IFDATA)
PASTA_SAIDA = str(INTERIM)

# Mapa de normalização das duas versões de cabeçalho (snake_case + PascalCase)
RENOMEIA_COLUNA = {
    "tipo_instituicao": "tipo_instituicao",
    "tipoinstituicao": "tipo_instituicao",
    "cod_inst": "cod_inst",
    "codinst": "cod_inst",
    "ano_mes": "ano_mes",
    "anomes": "ano_mes",
    "nome_relatorio": "nome_relatorio",
    "nomerelatorio": "nome_relatorio",
    "numero_relatorio": "numero_relatorio",
    "numerorelatorio": "numero_relatorio",
    "grupo": "grupo",
    "conta": "conta",
    "nome_coluna": "nome_coluna",
    "nomecoluna": "nome_coluna",
    "descricao_coluna": "descricao_coluna",
    "descricaocoluna": "descricao_coluna",
    "saldo": "saldo",
}
COLUNAS_ORIGINAIS = [
    "tipo_instituicao",
    "cod_inst",
    "ano_mes",
    "nome_relatorio",
    "numero_relatorio",
    "grupo",
    "conta",
    "nome_coluna",
    "descricao_coluna",
    "saldo",
]
# Schema final do arquivo longo (as duas últimas colunas são derivadas)
COLUNAS_FINAIS = (COLUNAS_ORIGINAIS[:8]
                  + ["nome_coluna_completa", "nome_coluna"] + ["saldo"])


# ----------------------------------------------------------------------------- #
# 1. Funções auxiliares
# ----------------------------------------------------------------------------- #
def detectar_formato(caminho: str) -> str:
    """Detecta o formato do arquivo a partir da primeira linha (cabeçalho)."""
    with open(caminho, encoding="utf-8-sig", errors="replace") as fh:
        cabecalho = fh.readline().strip()
    if cabecalho.startswith('"tipo_') or cabecalho.startswith("tipo_"):
        return "snake"
    if cabecalho.startswith("Tipo"):
        return "pascal"
    return "outro"  # ex.: ranking (1994-1999) ou arquivos ilegíveis


def limpar_nome_coluna(df: pl.DataFrame, col: str = "nome_coluna") -> pl.Series:
    """Limpa o NOME COMPLETO da conta (1ª + 2ª linha), trocando quebra por ' - '.

    Ex.: 'Credores por Antecipação de Valor Residual (j)' é o nome completo
    (as duas linhas originais viram uma só). Isso PRESERVA a distinção entre
    contas com o mesmo nome resumido (ex.: '(e3)' vs '(j)').

    O nome RESUMIDO (só a 1ª linha) é derivado depois, em `ler_arquivo_normalizado`.
    """
    return (df[col].cast(pl.String)
            .str.replace_all("\r", "", literal=True)
            .str.replace_all("\n", " - ", literal=True)
            .str.strip_chars()
            .str.replace_all('"', "", literal=True)
            .str.replace_all(r"\s{2,}", " "))


def nome_resumido(serie: pl.Series) -> pl.Series:
    """Fica só com a primeira linha do nome (ex.: 'Ativo Total')."""
    return serie.str.split(" - ").list.first().str.strip_chars()


def converter_saldo_br(serie: pl.Series) -> pl.Series:
    """Converte 'saldo' de texto para float, aceitando vírgula OU ponto decimal.

    - Formato antigo BR:  '778846,1'  / '123.456,78' (milhar com ponto)
    - Formato novo:       '585686400.36'
    Regra: se a string tem vírgula, assume vírgula decimal (BR clássico) e
    remove todos os pontos de milhar; caso contrário converte direto.
    """
    texto = (serie.cast(pl.String).str.strip_chars()
             .str.replace_all('"', "", literal=True))
    com_virgula = texto.str.contains(",", literal=True).fill_null(False)
    normalizado = pl.when(com_virgula).then(
        texto.str.replace_all(".", "", literal=True)
        .str.replace_all(",", ".", literal=True)).otherwise(texto)
    return normalizado.cast(pl.Float64, strict=False)


def ler_arquivo_normalizado(caminho: str) -> pl.DataFrame | None:
    """Lê um arquivo IFData e devolve DF padronizado (longo), ou None."""
    formato = detectar_formato(caminho)
    if formato == "outro":
        return None  # legacy 1994-1999 (semestral) ou arquivo inútil

    # Tudo lido como texto (`infer_schema_length=0`), como no `dtype=str` anterior
    df = pl.read_csv(caminho, separator=";", encoding="utf8-lossy",
                     infer_schema_length=0,
                     # "NA", "-", "null" etc. são nulos legítimos no IFData,
                     # sobretudo no Resumo de 2000-2012. Sem isso a trava de
                     # 2% abaixo descartava arquivos inteiros.
                     null_values=["", "NA", "na", "N/A", "n/a",
                                  "-", "null", "NULL", "Null"],
                     quote_char='"', truncate_ragged_lines=True)
    df = df.rename({c: c.replace("\ufeff", "").strip().lower() for c in df.columns})
    df = df.rename({c: RENOMEIA_COLUNA[c] for c in df.columns if c in RENOMEIA_COLUNA})

    colunas_faltando = [c for c in COLUNAS_ORIGINAIS if c not in df.columns]
    if colunas_faltando:
        raise ValueError(f"{os.path.basename(caminho)} sem colunas: {colunas_faltando}")

    df = df.select(COLUNAS_ORIGINAIS)
    completo = limpar_nome_coluna(df)
    df = df.with_columns([
        completo.alias("nome_coluna_completa"),
        nome_resumido(completo).alias("nome_coluna")])

    # Contar nulos originais (antes da conversão) para não penalizar
    nulos_originais = df["saldo"].is_null().sum()
    df = df.with_columns(converter_saldo_br(df["saldo"]).alias("saldo"))
    df = df.with_columns(
        pl.col("cod_inst").cast(pl.String).str.strip_chars().str.zfill(8),
        pl.col("ano_mes").cast(pl.String).str.strip_chars())

    # Não aceita perder mais de 2% dos saldos NAO-NULOS na conversão numérica
    nao_nulos_originais = df.height - nulos_originais
    perdidos_real = df["saldo"].is_null().sum() - nulos_originais
    if nao_nulos_originais > 0 and perdidos_real / nao_nulos_originais > 0.02:
        raise ValueError(
            f"{os.path.basename(caminho)}: {perdidos_real}/{nao_nulos_originais} "
            "saldos não convertidos")
    return df


# ----------------------------------------------------------------------------- #
# 2. Orquestração
# ----------------------------------------------------------------------------- #
def main() -> None:
    analisador = argparse.ArgumentParser(
        description="Padroniza e consolida os arquivos IFData do BCB (2000-2024)")
    analisador.add_argument("--pasta-saida", type=str, default=PASTA_SAIDA,
                            help="pasta das saídas (padrão: dados/)")
    analisador.add_argument("--limite", type=int, default=0,
                            help="processa apenas N arquivos (0 = todos; para testes)")
    argumentos = analisador.parse_args()

    pasta_saida = argumentos.pasta_saida
    os.makedirs(pasta_saida, exist_ok=True)
    arquivo_longo = os.path.join(pasta_saida, os.path.basename(IFDATA_LONG))
    arquivo_wide = os.path.join(pasta_saida, os.path.basename(IFDATA_WIDE))
    arquivo_relatorio = os.path.join(pasta_saida, "standardization_report.txt")

    t0 = datetime.now()
    arquivos = sorted(glob.glob(os.path.join(PASTA_ORIGEM, "IFDATA_*.csv")))
    if argumentos.limite > 0:
        arquivos = arquivos[:argumentos.limite]
    print(f"🔍 {len(arquivos)} arquivos .csv em {PASTA_ORIGEM}")

    formatos = {"snake": 0, "pascal": 0, "outro": 0}
    lista_df: list[pl.DataFrame] = []
    ignorados: list[str] = []
    erros: list[tuple[str, str]] = []

    for i, arquivo in enumerate(arquivos, 1):
        fmt = detectar_formato(arquivo)
        formatos[fmt] += 1
        if fmt != "outro":
            try:
                df = ler_arquivo_normalizado(arquivo)
                if df is not None:
                    lista_df.append(df)
            except Exception as exc:  # noqa: BLE001 - captura p/ relatório
                erros.append((os.path.basename(arquivo), str(exc)))
        else:
            ignorados.append(os.path.basename(arquivo))
        if i % 50 == 0 or i == len(arquivos):
            print(f"   ... {i}/{len(arquivos)} arquivos lidos", flush=True)

    if not lista_df:
        print("❌ Nenhum arquivo padronizável encontrado. Abortando.")
        sys.exit(1)

    print(f"⚡ Concatenando {len(lista_df)} arquivos "
          f"(snake={formatos['snake']}, pascal={formatos['pascal']}) ...")
    longo = pl.concat(lista_df, how="vertical_relaxed").rechunk()
    del lista_df

    # ---- Limpeza global ---------------------------------------------------- #
    antes = longo.height
    longo = longo.drop_nulls(subset=["saldo"])
    n_nan_removidos = antes - longo.height

    chave_unica = ["cod_inst", "ano_mes", "nome_relatorio", "nome_coluna_completa"]
    n_dup_chave = (longo.height
                   - longo.unique(subset=chave_unica, maintain_order=True).height)
    if n_dup_chave:
        print(f"⚠️  {n_dup_chave} chaves duplicadas (removidas no pivot).")
    longo = longo.unique(subset=chave_unica, maintain_order=True)

    validos_ids = longo["cod_inst"].str.contains(r"^\d{8}$").fill_null(False).mean()
    print(f"✅ Linhas finais: {longo.height:,d}; ids válidos: {validos_ids:.6f}")

    # ---- Matriz larga (1 linha por instituição/período) -------------------- #
    # Chave SEM colisão: "Relatório | Nome completo da conta".
    # Motivo: 'Ativo Total' existe no Resumo E no Ativo; 'Patrimônio Líquido'
    # na Resumo E no Passivo. Somar sem separar DOBRA os valores
    # (bug encontrado no código anterior do Gemini -> gnn_nodes_features.csv).
    print("📊 Montando painel largo ...")
    longo = longo.with_columns(
        (pl.col("nome_relatorio").cast(pl.String) + " | "
         + pl.col("nome_coluna_completa").cast(pl.String)).alias("chave_larga"))
    wide = (longo.select(["cod_inst", "ano_mes", "chave_larga", "saldo"])
            .group_by(["cod_inst", "ano_mes", "chave_larga"])
            .agg(pl.col("saldo").sum())
            .pivot(on="chave_larga", index=["cod_inst", "ano_mes"], values="saldo",
                   aggregate_function="sum")
            # Sem fill_null(0.0): ausência de informação deve permanecer nula
            # para que o imputador/winsorizador trate cada fold corretamente.
            .sort(["cod_inst", "ano_mes"]))
    print(f"      painel largo: {wide.height:,d} linhas x {wide.width} colunas")

    # ---- Salva -------------------------------------------------------------- #
    print("💾 Gravando o arquivo longo (gzip) ...")
    # O plano A pede Parquet: tipos preservados (Float64/String/Date/Null) e
    # leitura ~15x mais rápida. O CSV antigo não é mais gravado.
    longo.write_parquet(arquivo_longo)
    wide.write_parquet(arquivo_wide)
    print(f"💾 Longo (gzip): {arquivo_longo}  ({longo.height:,d} linhas)")
    print(f"💾 Wide (painel): {arquivo_wide}  ({wide.height:,d} x {wide.width})")

    # ---- Relatório ------------------------------------------------------------ #
    por_relatorio = (longo.group_by("nome_relatorio")
                     .agg(pl.col("nome_coluna").n_unique().alias("contas"))
                     .sort("nome_relatorio"))
    por_era = (longo.with_columns(
        pl.when(pl.col("ano_mes").str.slice(0, 4).cast(pl.Int32, strict=False) < 2014)
        .then(pl.lit("2000-2013")).otherwise(pl.lit("2014-2024")).alias("era"))
        .group_by(["era", "tipo_instituicao"])
        .agg(pl.len().alias("registros")).sort(["era", "tipo_instituicao"]))

    with open(arquivo_relatorio, "w", encoding="utf-8") as fh:
        fh.write("=" * 70 + "\n")
        fh.write("RELATÓRIO DE PADRONIZAÇÃO IFData (2000-2024)\n")
        fh.write(f"Gerado em: {t0:%Y-%m-%d %H:%M}\n")
        fh.write("=" * 70 + "\n\n")
        fh.write(f"Arquivos encontrados        : {len(arquivos)}\n")
        fh.write(f"  formato snake (2000-2013)  : {formatos['snake']}\n")
        fh.write(f"  formato pascal (2014-2024) : {formatos['pascal']}\n")
        fh.write(f"  formato ranking (1994-99)  : {formatos['outro']} (fora do escopo)\n\n")
        fh.write(f"Períodos distintos           : {longo['ano_mes'].n_unique()}\n")
        fh.write(f"Instituições distintas       : {longo['cod_inst'].n_unique()}\n")
        fh.write(f"Registros (conta-inst-período): {longo.height}\n")
        fh.write(f"Saldo NaN removido           : {n_nan_removidos}\n")
        fh.write(f"Chaves duplicadas no pivot   : {n_dup_chave}\n\n")
        fh.write(f"Painel largo (inst x período): {wide.height} linhas "
                 f"x {wide.width} colunas\n\n")
        fh.write("Contas por relatório:\n")
        for nome, contas in por_relatorio.iter_rows():
            fh.write(f"  {nome:<28} -> {contas:>3} contas\n")
        fh.write("\nTipo de instituição (por era do arquivo):\n")
        for era, tipo, registros in por_era.iter_rows():
            fh.write(f"  {era} -> tipo {tipo}: {registros} registros\n")
        fh.write("\nArquivos ignorados (semestral 1994-1999):\n")
        for nome in ignorados[:60]:
            fh.write(f"  - {nome}\n")
        if len(ignorados) > 60:
            fh.write(f"  ... e mais {len(ignorados) - 60}\n")
        if erros:
            fh.write("\nERROS DE LEITURA:\n")
            for nome, exc in erros:
                fh.write(f"  - {nome}: {exc}\n")
        fh.write("\nFIM\n")
    print(f"📋 Relatório: {arquivo_relatorio}")
    print(f"⏱️  Tempo total: {datetime.now() - t0}")


if __name__ == "__main__":
    main()