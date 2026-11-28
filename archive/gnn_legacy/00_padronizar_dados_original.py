#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
00_padronizar_dados.py
======================
Padroniza e consolida os arquivos IFData do Banco Central do Brasil
(2000 a 2024, trimestral).

Reescrito em **polars** (n├úo pandas): a origem tem 2,3 GB em 446 arquivos e o
painel longo passa de 11,7 milh├╡es de linhas; com polars o processamento roda
em minutos e sem estourar a mem├│ria da m├íquina.

FONTES / FORMATOS ENCONTRADOS EM `dados_bcb_olinda/`:
  * Formato SNAKE  (2000-2013): colunas em min├║sculo com "_" e decimal com v├¡rgula
      -> tipo_instituicao;cod_inst;ano_mes;nome_relatorio;...;saldo
  * Formato PASCAL (2014-2024): colunas em PascalCase e decimal com ponto
      -> TipoInstituicao;CodInst;AnoMes;NomeRelatorio;...;Saldo
  * Formato RANKING (1994-1999): semestral, "ranking;instituicao;...".
      FORA DO ESCOPO (o orientando optou por 2000 em diante, trimestral).

O QUE ESTE SCRIPT FAZ MELHOR QUE A VERS├âO ANTERIOR (Gemini/GNN):
  1. Detecta o formato automaticamente por arquivo (n├úo assume s├│ um padr├úo);
  2. Normaliza os NOMES DAS COLUNAS dos dois formatos para um schema ├║nico;
  3. Converte `saldo` de texto BR (v├¡rgula) ou internacional (ponto) de forma
     segura, validando a taxa de erros de convers├úo por arquivo;
  4. Padroniza `cod_inst` com zero ├á esquerda (8 d├¡gitos) e valida presen├ºa;
  5. CORRIGE O BUG DE DUPLA CONTAGEM: o pivot do c├│digo anterior (Gemini)
     somava 'Ativo Total', 'Patrim├┤nio L├¡quido', 'Capta├º├╡es', etc. que existem
     no Resumo E no relat├│rio detalhado, DOBRANDO os valores (verificado: o
     Ativo Total do 00058338/201403 saiu 2x maior em gnn_nodes_features.csv).
     Aqui cada coluna larga leva o prefixo do relat├│rio e o nome completo;
  6. Gera um RELAT├ôRIO DE QUALIDADE em texto (para confer├¬ncia na disserta├º├úo).

SA├ìDAS (pasta `dados/`)
-----------------------
  * ifdata_longo_padronizado.csv.gz  -> formato longo (1 linha por conta/inst./per├¡odo)
  * ifdata_wide_panel.csv            -> matriz larga  (1 linha por inst./per├¡odo)
  * relatorio_padronizacao.txt       -> relat├│rio de qualidade da padroniza├º├úo

USO
---
    python 00_padronizar_dados.py
    python 00_padronizar_dados.py --limite 12 --pasta-saida /tmp/teste_00   # teste r├ípido
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
from datetime import datetime

import polars as pl

# ----------------------------------------------------------------------------- #
# 0. Configura├º├╡es
# ----------------------------------------------------------------------------- #
RAIZ = os.path.dirname(os.path.abspath(__file__))
PASTA_ORIGEM = os.path.join(RAIZ, "dados_bcb_olinda")
PASTA_SAIDA = os.path.join(RAIZ, "dados")

# Mapa de normaliza├º├úo das duas vers├╡es de cabe├ºalho (snake_case + PascalCase)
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
# Schema final do arquivo longo (as duas ├║ltimas colunas s├úo derivadas)
COLUNAS_FINAIS = (COLUNAS_ORIGINAIS[:8]
                  + ["nome_coluna_completa", "nome_coluna"] + ["saldo"])


# ----------------------------------------------------------------------------- #
# 1. Fun├º├╡es auxiliares
# ----------------------------------------------------------------------------- #
def detectar_formato(caminho: str) -> str:
    """Detecta o formato do arquivo a partir da primeira linha (cabe├ºalho)."""
    with open(caminho, encoding="utf-8-sig", errors="replace") as fh:
        cabecalho = fh.readline().strip()
    if cabecalho.startswith('"tipo_') or cabecalho.startswith("tipo_"):
        return "snake"
    if cabecalho.startswith("Tipo"):
        return "pascal"
    return "outro"  # ex.: ranking (1994-1999) ou arquivos ileg├¡veis


def limpar_nome_coluna(df: pl.DataFrame, col: str = "nome_coluna") -> pl.Series:
    """Limpa o NOME COMPLETO da conta (1┬¬ + 2┬¬ linha), trocando quebra por ' - '.

    Ex.: 'Credores por Antecipa├º├úo de Valor Residual (j)' ├⌐ o nome completo
    (as duas linhas originais viram uma s├│). Isso PRESERVA a distin├º├úo entre
    contas com o mesmo nome resumido (ex.: '(e3)' vs '(j)').

    O nome RESUMIDO (s├│ a 1┬¬ linha) ├⌐ derivado depois, em `ler_arquivo_normalizado`.
    """
    return (df[col].cast(pl.String)
            .str.replace_all("\r", "", literal=True)
            .str.replace_all("\n", " - ", literal=True)
            .str.strip_chars()
            .str.replace_all('"', "", literal=True)
            .str.replace_all(r"\s{2,}", " "))


def nome_resumido(serie: pl.Series) -> pl.Series:
    """Fica s├│ com a primeira linha do nome (ex.: 'Ativo Total')."""
    return serie.str.split(" - ").list.first().str.strip_chars()


def converter_saldo_br(serie: pl.Series) -> pl.Series:
    """Converte 'saldo' de texto para float, aceitando v├¡rgula OU ponto decimal.

    - Formato antigo BR:  '778846,1'  / '123.456,78' (milhar com ponto)
    - Formato novo:       '585686400.36'
    Regra: se a string tem v├¡rgula, assume v├¡rgula decimal (BR cl├íssico) e
    remove todos os pontos de milhar; caso contr├írio converte direto.
    """
    texto = (serie.cast(pl.String).str.strip_chars()
             .str.replace_all('"', "", literal=True))
    com_virgula = texto.str.contains(",", literal=True).fill_null(False)
    normalizado = pl.when(com_virgula).then(
        texto.str.replace_all(".", "", literal=True)
        .str.replace_all(",", ".", literal=True)).otherwise(texto)
    return normalizado.cast(pl.Float64, strict=False)


def ler_arquivo_normalizado(caminho: str) -> pl.DataFrame | None:
    """L├¬ um arquivo IFData e devolve DF padronizado (longo), ou None."""
    formato = detectar_formato(caminho)
    if formato == "outro":
        return None  # legacy 1994-1999 (semestral) ou arquivo in├║til

    # Tudo lido como texto (`infer_schema_length=0`), como no `dtype=str` anterior
    df = pl.read_csv(caminho, separator=";", encoding="utf8-lossy",
                     infer_schema_length=0, null_values=[""],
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

    # Contar nulos originais (antes da convers├úo) para n├úo penalizar
    nulos_originais = df["saldo"].is_null().sum()
    df = df.with_columns(converter_saldo_br(df["saldo"]).alias("saldo"))
    df = df.with_columns(
        pl.col("cod_inst").cast(pl.String).str.strip_chars().str.zfill(8),
        pl.col("ano_mes").cast(pl.String).str.strip_chars())

    # N├úo aceita perder mais de 2% dos saldos NAO-NULOS na convers├úo num├⌐rica
    nao_nulos_originais = df.height - nulos_originais
    perdidos_real = df["saldo"].is_null().sum() - nulos_originais
    if nao_nulos_originais > 0 and perdidos_real / nao_nulos_originais > 0.02:
        raise ValueError(
            f"{os.path.basename(caminho)}: {perdidos_real}/{nao_nulos_originais} "
            "saldos n├úo convertidos")
    return df


# ----------------------------------------------------------------------------- #
# 2. Orquestra├º├úo
# ----------------------------------------------------------------------------- #
def main() -> None:
    analisador = argparse.ArgumentParser(
        description="Padroniza e consolida os arquivos IFData do BCB (2000-2024)")
    analisador.add_argument("--pasta-saida", type=str, default=PASTA_SAIDA,
                            help="pasta das sa├¡das (padr├úo: dados/)")
    analisador.add_argument("--limite", type=int, default=0,
                            help="processa apenas N arquivos (0 = todos; para testes)")
    argumentos = analisador.parse_args()

    pasta_saida = argumentos.pasta_saida
    os.makedirs(pasta_saida, exist_ok=True)
    arquivo_longo = os.path.join(pasta_saida, "ifdata_longo_padronizado.csv.gz")
    arquivo_wide = os.path.join(pasta_saida, "ifdata_wide_panel.csv")
    arquivo_relatorio = os.path.join(pasta_saida, "relatorio_padronizacao.txt")

    t0 = datetime.now()
    arquivos = sorted(glob.glob(os.path.join(PASTA_ORIGEM, "IFDATA_*.csv")))
    if argumentos.limite > 0:
        arquivos = arquivos[:argumentos.limite]
    print(f"≡ƒöì {len(arquivos)} arquivos .csv em {PASTA_ORIGEM}")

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
            except Exception as exc:  # noqa: BLE001 - captura p/ relat├│rio
                erros.append((os.path.basename(arquivo), str(exc)))
        else:
            ignorados.append(os.path.basename(arquivo))
        if i % 50 == 0 or i == len(arquivos):
            print(f"   ... {i}/{len(arquivos)} arquivos lidos", flush=True)

    if not lista_df:
        print("Γ¥î Nenhum arquivo padroniz├ível encontrado. Abortando.")
        sys.exit(1)

    print(f"ΓÜí Concatenando {len(lista_df)} arquivos "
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
        print(f"ΓÜá∩╕Å  {n_dup_chave} chaves duplicadas (removidas no pivot).")
    longo = longo.unique(subset=chave_unica, maintain_order=True)

    validos_ids = longo["cod_inst"].str.contains(r"^\d{8}$").fill_null(False).mean()
    print(f"Γ£à Linhas finais: {longo.height:,d}; ids v├ílidos: {validos_ids:.6f}")

    # ---- Matriz larga (1 linha por institui├º├úo/per├¡odo) -------------------- #
    # Chave SEM colis├úo: "Relat├│rio | Nome completo da conta".
    # Motivo: 'Ativo Total' existe no Resumo E no Ativo; 'Patrim├┤nio L├¡quido'
    # na Resumo E no Passivo. Somar sem separar DOBRA os valores
    # (bug encontrado no c├│digo anterior do Gemini -> gnn_nodes_features.csv).
    print("≡ƒôè Montando painel largo ...")
    longo = longo.with_columns(
        (pl.col("nome_relatorio").cast(pl.String) + " | "
         + pl.col("nome_coluna_completa").cast(pl.String)).alias("chave_larga"))
    wide = (longo.select(["cod_inst", "ano_mes", "chave_larga", "saldo"])
            .group_by(["cod_inst", "ano_mes", "chave_larga"])
            .agg(pl.col("saldo").sum())
            .pivot(on="chave_larga", index=["cod_inst", "ano_mes"], values="saldo",
                   aggregate_function="sum")
            .fill_null(0.0)
            .sort(["cod_inst", "ano_mes"]))
    print(f"      painel largo: {wide.height:,d} linhas x {wide.width} colunas")

    # ---- Salva -------------------------------------------------------------- #
    print("≡ƒÆ╛ Gravando o arquivo longo (gzip) ...")
    longo.write_csv(arquivo_longo, separator=";", compression="gzip")
    wide.write_csv(arquivo_wide, separator=";", include_bom=True)
    print(f"≡ƒÆ╛ Longo (gzip): {arquivo_longo}  ({longo.height:,d} linhas)")
    print(f"≡ƒÆ╛ Wide (painel): {arquivo_wide}  ({wide.height:,d} x {wide.width})")

    # ---- Relat├│rio ------------------------------------------------------------ #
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
        fh.write("RELAT├ôRIO DE PADRONIZA├ç├âO IFData (2000-2024)\n")
        fh.write(f"Gerado em: {t0:%Y-%m-%d %H:%M}\n")
        fh.write("=" * 70 + "\n\n")
        fh.write(f"Arquivos encontrados        : {len(arquivos)}\n")
        fh.write(f"  formato snake (2000-2013)  : {formatos['snake']}\n")
        fh.write(f"  formato pascal (2014-2024) : {formatos['pascal']}\n")
        fh.write(f"  formato ranking (1994-99)  : {formatos['outro']} (fora do escopo)\n\n")
        fh.write(f"Per├¡odos distintos           : {longo['ano_mes'].n_unique()}\n")
        fh.write(f"Institui├º├╡es distintas       : {longo['cod_inst'].n_unique()}\n")
        fh.write(f"Registros (conta-inst-per├¡odo): {longo.height}\n")
        fh.write(f"Saldo NaN removido           : {n_nan_removidos}\n")
        fh.write(f"Chaves duplicadas no pivot   : {n_dup_chave}\n\n")
        fh.write(f"Painel largo (inst x per├¡odo): {wide.height} linhas "
                 f"x {wide.width} colunas\n\n")
        fh.write("Contas por relat├│rio:\n")
        for nome, contas in por_relatorio.iter_rows():
            fh.write(f"  {nome:<28} -> {contas:>3} contas\n")
        fh.write("\nTipo de institui├º├úo (por era do arquivo):\n")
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
    print(f"≡ƒôï Relat├│rio: {arquivo_relatorio}")
    print(f"ΓÅ▒∩╕Å  Tempo total: {datetime.now() - t0}")


if __name__ == "__main__":
    main()
