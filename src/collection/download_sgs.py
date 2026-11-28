#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Coleta das séries macroeconômicas do SGS/BCB com cache local obrigatório.

Séries usadas pelo experimento (Plano B do professor)
------------------------------------------------------
* ``432``  — Selic meta (% a.a., diária): média mensal e, depois, média trimestral;
* ``433``  — IPCA mensal (%): acumulado em índice com base 100 em dez/2024. Esse
  índice serve tanto para medir inflação quanto para deflacionar rubricas do IFData
  (``ativo_total_real``, cortes de ``segmento_porte``);
* ``24364`` — IBC-Br dessazonalizado (índice mensal): média trimestral seguida de
  variação interanual percentual. Substitui o antigo PIB (código 438), que era
  mensal e tinha valor aproximado por fallback.

REGRAS DE CACHE (sem constantes silenciosas)
---------------------------------------------
Os arquivos ficam em ``data/raw/macro_sgs/sgs_<codigo>.csv``, com colunas
``data;valor`` (data ``dd/mm/aaaa``, valor numérico com ponto decimal). As funções
de leitura **nunca** baixam dados implicitamente e **nunca** inventam números: se
o cache não existir, ``carregar_serie`` levanta ``FileNotFoundError`` com o
comando exato para gerá-lo. O download só acontece quando o usuário chama a CLI
ou ``baixar_serie`` explicitamente.

USO
---
    python -m src.collection.download_sgs                  # baixa/_atualiza_ as 3 séries
    python -m src.collection.download_sgs --verificar      # só valida o cache
    python -m src.collection.download_sgs --codigo 433 --forcar
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.request
from pathlib import Path

import numpy as np
import polars as pl

RAIZ = Path(__file__).resolve().parents[2]
if str(RAIZ) not in sys.path:  # permite `python src/collection/download_sgs.py`
    sys.path.insert(0, str(RAIZ))

from config.paths import RAW_MACRO  # noqa: E402

# Códigos oficiais SGS. A chave é o nome canônico usado nas features.
CODIGOS_SGS: dict[str, str] = {
    "selic_meta": "432",
    "ipca_mensal": "433",
    "ibc_br_dessazonalizado": "24364",
}
DATA_INICIAL = "01/01/2000"
DATA_FINAL = "31/12/2024"
BASE_IPCA = "2024-12"
PREFIXO_CACHE = "sgs_"
SEPARADOR = ";"
URL_SGS = (
    "https://api.bcb.gov.br/dados/serie/bcdata.sgs.{codigo}/dados"
    "?formato=json&dataInicial={inicio}&dataFinal={fim}"
)


def caminho_cache(codigo: str, pasta: Path | str | None = None) -> Path:
    """Caminho canônico do cache de uma série SGS."""
    destino = Path(pasta) if pasta is not None else RAW_MACRO
    return destino / f"{PREFIXO_CACHE}{codigo}.csv"


def url_serie(codigo: str, inicio: str = DATA_INICIAL,
              fim: str = DATA_FINAL) -> str:
    """Monta a URL da API SGS para o código e o intervalo pedidos."""
    return URL_SGS.format(codigo=str(codigo), inicio=inicio, fim=fim)


def _mes_de_data(valor: str) -> str:
    """Converte ``dd/mm/aaaa`` ou ``aaaa-mm-dd`` para ``aaaa-mm``."""
    partes = re.split(r"[-/]", str(valor).strip())
    if len(partes) < 3:
        raise ValueError(f"Data SGS inesperada: {valor!r}")
    if len(partes[0]) == 4:
        return f"{int(partes[0]):04d}-{int(partes[1]):02d}"
    return f"{int(partes[2]):04d}-{int(partes[1]):02d}"


def _deslocar_mes(mes: str, delta: int) -> str:
    """Soma ``delta`` meses a ``aaaa-mm`` (delta negativo volta no tempo)."""
    ano, numero = (int(x) for x in mes.split("-"))
    total = ano * 12 + (numero - 1) + delta
    return f"{total // 12:04d}-{total % 12 + 1:02d}"


def _padronizar_quadro(quadro: pl.DataFrame) -> pl.DataFrame:
    """Normaliza colunas ``data``/``valor`` e ordena cronologicamente."""
    faltantes = {"data", "valor"} - set(quadro.columns)
    if faltantes:
        raise ValueError(f"Cache SGS sem colunas {sorted(faltantes)}")
    quadro = quadro.select(
        pl.col("data").cast(pl.String),
        pl.col("valor").cast(pl.String).str.replace_all(",", ".")
        .cast(pl.Float64, strict=False).alias("valor"),
    )
    if quadro["valor"].null_count():
        raise ValueError("Cache SGS contém valores não numéricos")
    quadro = quadro.with_columns(
        pl.col("data").map_elements(_mes_de_data, return_dtype=pl.String).alias("mes"))
    return quadro.sort("data")


def baixar_serie(codigo: str, inicio: str = DATA_INICIAL,
                 fim: str = DATA_FINAL, pasta: Path | str | None = None,
                 timeout: int = 30) -> Path:
    """Baixa uma série SGS e grava no cache; devolve o caminho do arquivo.

    A gravação é atômica (arquivo temporário na mesma pasta + ``replace``), para
    que uma interrupção não deixe um cache pela metade.
    """
    destino = caminho_cache(codigo, pasta)
    destino.parent.mkdir(parents=True, exist_ok=True)
    url = url_serie(codigo, inicio, fim)
    try:
        with urllib.request.urlopen(url, timeout=timeout) as resposta:
            conteudo = resposta.read().decode("utf-8")
        registros = json.loads(conteudo)
    except Exception as exc:  # noqa: BLE001 - erro de rede precisa ser explícito
        raise RuntimeError(
            f"Falha ao baixar SGS {codigo} em {url}: {exc}. "
            "Sem cache válido o pipeline de features não pode rodar.") from exc
    if not isinstance(registros, list) or not registros:
        raise RuntimeError(f"SGS {codigo} devolveu série vazia: {url}")
    linhas = [(str(r["data"]), str(r["valor"])) for r in registros]
    quadro = pl.DataFrame({"data": [x[0] for x in linhas],
                           "valor": [x[1] for x in linhas]})
    _padronizar_quadro(quadro)  # valida antes de sobrescrever um cache bom
    temporario = destino.with_suffix(destino.suffix + ".tmp")
    quadro.write_csv(temporario, separator=SEPARADOR)
    temporario.replace(destino)
    return destino


def carregar_serie(codigo: str, pasta: Path | str | None = None) -> pl.DataFrame:
    """Lê uma série do cache. Nunca baixa; falha com mensagem clara se ausente."""
    caminho = caminho_cache(codigo, pasta)
    if not caminho.exists():
        raise FileNotFoundError(
            f"Cache SGS {codigo} não encontrado em {caminho}. "
            f"Execute: python -m src.collection.download_sgs --codigo {codigo}")
    try:
        return _padronizar_quadro(pl.read_csv(
            caminho, separator=SEPARADOR, encoding="utf8-lossy",
            schema_overrides={"data": pl.String, "valor": pl.String}))
    except Exception as exc:  # noqa: BLE001 - corrompido não é dado ausente
        raise ValueError(f"Cache SGS {codigo} inválido ({caminho}): {exc}") from exc


def serie_mensal(codigo: str, modo: str = "unico") -> pl.DataFrame:
    """Devolve ``(mes, valor)``; ``modo='media'`` agrega séries diárias (Selic)."""
    quadro = carregar_serie(codigo)
    if modo == "media":
        return quadro.group_by("mes").agg(pl.col("valor").mean()).sort("mes")
    duplicados = (quadro.group_by("mes").agg(pl.len().alias("n"))
                  .filter(pl.col("n") > 1))
    if duplicados.height:
        raise ValueError(
            f"SGS {codigo}: {duplicados.height} meses duplicados no cache; "
            "use modo='media' para séries diárias")
    return quadro.select("mes", "valor").sort("mes")


def indice_ipca_base(serie_ipca: pl.DataFrame, base: str = BASE_IPCA,
                     inicio: str = "2000-01") -> pl.DataFrame:
    """Acumula o IPCA mensal (%) em índice base 100 em ``base``.

    Para ``mes < base`` o índice é ``100 / produto(1 + IPCA/100)`` de ``mes+1``
    até ``base``: dividir o valor nominal por ``indice/100`` expressa a rubrica
    em reais de ``base``. Meses posteriores a ``base`` são acumulados para frente.
    """
    valores = dict(zip(serie_ipca["mes"].to_list(),
                       serie_ipca["valor"].to_list()))
    if base not in valores:
        raise ValueError(
            f"IPCA: mês base {base} ausente no cache; último mês disponível="
            f"{max(valores) if valores else 'nenhum'}")
    indice: dict[str, float] = {base: 100.0}
    atual = base
    while _deslocar_mes(atual, -1) >= inicio:
        anterior = _deslocar_mes(atual, -1)
        if anterior not in valores:
            raise ValueError(
                f"IPCA: mês {anterior} ausente entre {inicio} e {base}; "
                "o deflator exige série mensal contínua")
        indice[anterior] = indice[atual] / (1.0 + valores[anterior] / 100.0)
        atual = anterior
    atual = base
    for atual_seguinte in sorted(m for m in valores if m > base):
        if _deslocar_mes(atual, 1) != atual_seguinte:
            raise ValueError(f"IPCA: gap de meses após {atual}")
        indice[atual_seguinte] = indice[atual] * (1.0 + valores[atual_seguinte] / 100.0)
        atual = atual_seguinte
    quadro = pl.DataFrame({"mes": sorted(indice),
                           "indice_ipca_dez2024": [indice[m] for m in sorted(indice)]})
    return quadro.with_columns(
        (pl.col("indice_ipca_dez2024") / 100.0).alias("deflator_ipca"))


def variacao_interanual_trimestral(serie_mensal_ibc: pl.DataFrame,
                                   nome: str = "ibc_br_yoy") -> pl.DataFrame:
    """Variação interanual (%) do IBC-Br dessazonalizado, por trimestre.

    A média mensal dentro do trimestre suaviza o índice; a variação usa o
    trimestre quatro períodos antes (``t-4``). Os quatro primeiros trimestres da
    amostra ficam nulos — isso é ausência real de histórico, não um zero inventado.
    """
    quadro = (serie_mensal_ibc
              .with_columns(pl.col("mes").str.slice(0, 4).cast(pl.Int32).alias("ano"),
                            pl.col("mes").str.slice(5, 2).cast(pl.Int32).alias("mes_num"))
              .with_columns((((pl.col("mes_num") - 1) // 3) + 1).cast(pl.Int32).alias("tri")))
    trimestral = (quadro.group_by("ano", "tri")
                  .agg(pl.col("valor").mean().alias("valor_tri"))
                  .sort("ano", "tri"))
    anterior = trimestral["valor_tri"].shift(4).to_numpy()
    atual = trimestral["valor_tri"].to_numpy()
    variacao = (atual - anterior) / anterior * 100.0
    variacao = np.where(np.isfinite(variacao), variacao, np.nan)
    return pl.DataFrame({
        "periodo": (trimestral["ano"].to_numpy() * 100
                    + trimestral["tri"].to_numpy() * 3 - 2).astype(np.int64),
        nome: variacao,
    })


def selic_trimestral(serie_selic: pl.DataFrame) -> pl.DataFrame:
    """Média trimestral da Selic meta a partir da série diária agregada por mês."""
    mensal = (serie_selic
              .with_columns(pl.col("mes").str.slice(0, 4).cast(pl.Int32).alias("ano"),
                            pl.col("mes").str.slice(5, 2).cast(pl.Int32).alias("mes_num"))
              .with_columns((((pl.col("mes_num") - 1) // 3) + 1).cast(pl.Int32).alias("tri")))
    trimestral = (mensal.group_by("ano", "tri")
                  .agg(pl.col("valor").mean().alias("selic_tri"))
                  .sort("ano", "tri"))
    return trimestral.with_columns(
        (pl.col("ano") * 100 + pl.col("tri") * 3 - 2).cast(pl.Int64).alias("periodo")
    ).select("periodo", "selic_tri")


def inflacao_acumulada_12m(indice: pl.DataFrame) -> pl.DataFrame:
    """Inflação acumulada em 12 meses (%) derivada do índice IPCA base dez/2024."""
    return indice.with_columns(
        (100.0 * (pl.col("indice_ipca_dez2024")
                  / pl.col("indice_ipca_dez2024").shift(12) - 1.0)).alias("ipca_acum_12m")
    ).select("mes", "ipca_acum_12m")


def contexto_macro(periodos: list[str] | list[int] | None = None,
                   codigos: dict[str, str | int] | None = None,
                   base_ipca: str = BASE_IPCA) -> pl.DataFrame:
    """Monta o contexto macro trimestral a partir do cache SGS.

    Colunas: ``periodo`` (AAAAMM), ``selic_tri``, ``ibc_br_yoy``,
    ``indice_ipca_dez2024`` (base 100), ``deflator_ipca`` e ``ipca_acum_12m``.
    Qualquer série ausente no cache gera erro imediato. ``codigos`` e
    ``base_ipca`` podem vir de ``config/experiment.yaml``.
    """
    codigos_efetivos = {k: str(v) for k, v in (codigos or CODIGOS_SGS).items()}
    ipca = indice_ipca_base(serie_mensal(codigos_efetivos["ipca_mensal"]),
                            base=base_ipca)
    selic = selic_trimestral(serie_mensal(codigos_efetivos["selic_meta"],
                                          modo="media"))
    ibc = variacao_interanual_trimestral(
        serie_mensal(codigos_efetivos["ibc_br_dessazonalizado"]))
    inflacao = inflacao_acumulada_12m(ipca)

    ipca_tri = (ipca.with_columns(
        pl.col("mes").str.slice(0, 4).cast(pl.Int32).alias("ano"),
        pl.col("mes").str.slice(5, 2).cast(pl.Int32).alias("mes_num"))
        .with_columns((((pl.col("mes_num") - 1) // 3) + 1).cast(pl.Int32).alias("tri"))
        .group_by("ano", "tri")
        .agg(pl.col("indice_ipca_dez2024").mean().alias("indice_ipca_dez2024"),
             pl.col("deflator_ipca").mean().alias("deflator_ipca"))
        .with_columns((pl.col("ano") * 100 + pl.col("tri") * 3 - 2)
                      .cast(pl.Int64).alias("periodo"))
        .select("periodo", "indice_ipca_dez2024", "deflator_ipca"))
    inflacao_tri = (inflacao.with_columns(
        pl.col("mes").str.slice(0, 4).cast(pl.Int32).alias("ano"),
        pl.col("mes").str.slice(5, 2).cast(pl.Int32).alias("mes_num"))
        .with_columns((((pl.col("mes_num") - 1) // 3) + 1).cast(pl.Int32).alias("tri"))
        .group_by("ano", "tri").agg(pl.col("ipca_acum_12m").mean().alias("ipca_acum_12m"))
        .with_columns((pl.col("ano") * 100 + pl.col("tri") * 3 - 2)
                      .cast(pl.Int64).alias("periodo"))
        .select("periodo", "ipca_acum_12m"))

    contexto = (selic.join(ibc, on="periodo", how="full", coalesce=True)
                .join(ipca_tri, on="periodo", how="full", coalesce=True)
                .join(inflacao_tri, on="periodo", how="full", coalesce=True)
                .sort("periodo"))
    if periodos is not None:
        pedidos = sorted({int(str(p).replace("-", "").strip()) for p in periodos})
        contexto = contexto.filter(pl.col("periodo").is_in(pedidos))
    return contexto


def carregar_macro_trimestral(periodos: list[str] | list[int] | None = None) -> pl.DataFrame:
    """Alias preservado para chamadas ao antigo ``carregar_macro_trimestral``."""
    return contexto_macro(periodos)


def verificar_cache(pasta: Path | str | None = None) -> bool:
    """Valida se as três séries estão em cache; devolve ``True`` se completas."""
    completo = True
    for nome, codigo in CODIGOS_SGS.items():
        caminho = caminho_cache(codigo, pasta)
        if not caminho.exists():
            print(f"  [FALTA] {nome:26s} SGS {codigo}: {caminho}")
            completo = False
            continue
        serie = carregar_serie(codigo, pasta)
        print(f"  [OK]    {nome:26s} SGS {codigo}: {serie.height} linhas "
              f"({serie['data'].min()}..{serie['data'].max()})")
    return completo


def principal() -> int:
    analisador = argparse.ArgumentParser(
        description="Baixa séries SGS/BCB para o cache local (IPCA, IBC-Br, Selic)")
    analisador.add_argument("--codigo", action="append", choices=list(CODIGOS_SGS.values()),
                            help="código SGS; repetível (padrão: todos)")
    analisador.add_argument("--inicio", default=DATA_INICIAL)
    analisador.add_argument("--fim", default=DATA_FINAL)
    analisador.add_argument("--pasta-saida", default=str(RAW_MACRO))
    analisador.add_argument("--verificar", action="store_true",
                            help="apenas valida o cache, sem acessar a rede")
    analisador.add_argument("--forcar", action="store_true",
                            help="refaz o cache mesmo se o arquivo já existir")
    args = analisador.parse_args()

    codigos = args.codigo or list(CODIGOS_SGS.values())
    if args.verificar:
        return 0 if verificar_cache(args.pasta_saida) else 1

    for codigo in codigos:
        destino = caminho_cache(codigo, args.pasta_saida)
        if destino.exists() and not args.forcar:
            print(f"  [CACHE] SGS {codigo} já em {destino} (use --forcar para refazer)")
            continue
        try:
            caminho = baixar_serie(codigo, args.inicio, args.fim,
                                   args.pasta_saida)
            print(f"  [BAIXADO] SGS {codigo} -> {caminho}")
        except Exception as exc:  # noqa: BLE001 - CLI reporta e segue para o próximo
            print(f"  [ERRO] SGS {codigo}: {exc}", file=sys.stderr)
            return 1
    return 0 if verificar_cache(args.pasta_saida) else 1


if __name__ == "__main__":
    raise SystemExit(principal())
