#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Construção do painel de atributos, rótulos, folds e tokens do TabFormer.

Fluxo (Plano B do professor)
----------------------------
1. Painel largo IFData -> contas nomeadas (com Resumo 2000-2012 preservado pela
   etapa de padronização);
2. DRE desacumulada (03/09 = 3 meses; 06/12 = 6 meses -> ``F_t - F_{t-1}``,
   fallback ``F_t/2``) e fluxos em LTM;
3. Índice IPCA base dez/2024 -> ``ativo_total_real`` e ``log_ativo_total_real``;
   cortes de ``segmento_porte`` feitos SOMENTE no treino de cada fold;
4. SGS do BCB: IBC-Br dessazonalizado com variação interanual % trimestral no
   lugar do PIB 438; Selic e IPCA vindos do cache ``data/raw/macro_sgs`` —
   **cache ausente é erro**, nunca constante silenciosa;
5. REGESP filtrado (Intervenção, Liquidação extrajudicial, RAET; situações
   normalizadas excluídas) + reconciliação de entidades + reporting lag de 60
   dias -> rótulo com horizonte de 365 dias;
6. ROCTV com duplo embargo e winsorização [0,5%; 99,5%] ajustada no treino;
7. Tokens por campo (limites também ajustados no treino) e sequências de K
   trimestres com ``montar_sequencias`` (N sequências para N rótulos).

SAÍDAS
------
* ``data/processed/features_panel.parquet`` — painel contínuo com
  ``segmento_porte``, rótulos, datas e divisões (todos os folds);
* ``data/processed/folds/fold_N/`` — ``X_*.npy``, ``y_*.npy``, ``M_*.npy``,
  ``metadata.json`` e ``features_continuous.parquet`` (nomes canônicos);
* ``data/processed/folds/fold_index.json`` — índice dos folds e das colunas.

USO
---
    python -m src.features.build_dataset --config config/experiment.yaml
    python -m src.features.build_dataset --modo-divisao rolling_origin
    python -m src.features.build_dataset --horizonte-dias 365 --faixas 64
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import polars as pl

RAIZ = Path(__file__).resolve().parents[2]
if str(RAIZ) not in sys.path:  # permite `python src/features/build_dataset.py`
    sys.path.insert(0, str(RAIZ))

from config.paths import (  # noqa: E402
    ARQUIVO_EXPERIMENTO, FEATURES_PANEL, FOLDS, INDICE_FOLDS, INTERIM,
    PROCESSED, RAW_IFDATA, RAW_REGESP, garantir_diretorios,
)
from src.collection import download_sgs  # noqa: E402
from src.features import cosif_ratios, splits, target_builder  # noqa: E402
from src.processing import parse_regesp, reconcile_entities  # noqa: E402

EPS = cosif_ratios.EPS
CAMPOS_CATEGORICOS = ("segmento_porte", "segmento_institucional")

# Apelido -> nome exato da coluna no painel largo (prefixo do relatório preservado
# para não repetir rubricas que existem em mais de um relatório).
CAMPOS_NIVEL = {
    "ativo_total":            "Ativo | Ativo Total - (k) = (i) - (j)",
    "carteira_bruta":         "Ativo | Operaçoes de Crédito - (d1)",
    "carteira_liquida":       "Ativo | Operaçoes de Crédito Líquidas de Provisao - (d)",
    "pdd":                    "Ativo | Provisao sobre Operaçoes de Crédito - (d2)",
    "disponibilidades":       "Ativo | Disponibilidades - (a)",
    "aplic_interfinanceiras": "Ativo | Aplicaçoes Interfinanceiras de Liquidez - (b)",
    "tvm":                    "Ativo | TVM e Instrumentos Financeiros Derivativos - (c)",
    "outros_creditos":        "Ativo | Outros Créditos - Líquido de Provisao - (f)",
    "permanente":             "Ativo | Permanente Ajustado - (h)",
    "captacoes":              "Passivo | Captaçoes - (e) = (a) + (b) + (c) + (d)",
    "deposito_total":         "Passivo | Depósito Total - (a)",
    "dep_vista":              "Passivo | Depósitos à Vista - (a1)",
    "dep_prazo":              "Passivo | Depósitos a Prazo - (a4)",
    "dep_poupanca":           "Passivo | Depósitos de Poupança - (a2)",
    "emprestimos_repasses":   "Passivo | Obrigaçoes por Empréstimos e Repasses - (d)",
    "lucro_liquido":          "Demonstração de Resultado | Lucro Líquido - (j) = (g) + (h) + (i)",
    "resultado_interm_fin":   "Demonstração de Resultado | Resultado de Intermediaçao Financeira - (c) = (a) + (b)",
    "desp_captacao":          "Demonstração de Resultado | Despesas de Captaçao - (b1)",
    "desp_pessoal":           "Demonstração de Resultado | Despesas de Pessoal - (d3)",
    "rendas_credito":         "Demonstração de Resultado | Rendas de Operaçoes de Crédito - (a1)",
    "rendas_tarifas":         "Demonstração de Resultado | Rendas de Tarifas Bancárias - (d2)",
    "indice_basileia":        "Resumo | Indice de Basileia",
    "indice_imobilizacao":    "Resumo | Indice de Imobilizaçao",
    "pr_rwa":                 "Resumo | Patrimônio de Referência para Comparaçao com o RWA",
}
COL_PL_NOVO = "Passivo | Patrimônio Líquido - (i)"
COL_PL_ANTIGO = "Passivo | Patrimônio Líquido - (j)"
COL_PT_NOVO = "Passivo | Passivo Total - (j) = (h) + (i)"
COL_PT_ANTIGO = "Passivo | Passivo Total - (k) = (h) + (i) + (j)"

COLUNAS_ID = ["cod_inst", "periodo", "ano", "trimestre"]
COLUNAS_AUDITORIA = {
    "cod_inst", "periodo", "ano", "trimestre", "fold", "divisao",
    "data_referencia", "data_disponivel", "data_falencia", "dias_ate_falencia",
    "rotulo", "rotulo_saida", "segmento_porte", "segmento_institucional",
}
# Colunas do CSV contínuo que os baselines antigos sabem excluir.
COLUNAS_CSV = ["cod_inst", "periodo", "ano", "trimestre", "divisao",
               "rotulo", "rotulo_saida", "data_falencia"]
# Colunas macro que são contexto, não atributo da instituição (evita duplicação
# do índice já usado no deflator).
COLUNAS_MACRO_AUDITORIA = {"deflator_ipca"}


def coalescer(a: pl.Expr, b: pl.Expr) -> pl.Expr:
    """Usa ``a`` quando informada e ``b`` quando ``a`` é zero/ausente."""
    return pl.when(a.abs() > EPS).then(a).otherwise(b)


def carregar_painel(caminho: Path | str | None = None,
                    ano_inicial: int = 2000, ano_final: int = 2024) -> pl.DataFrame:
    """Carrega o painel largo (parquet quando existir; CSV legado como fallback)."""
    if caminho is not None:
        origem = Path(caminho)
    else:
        origem = INTERIM / "ifdata_wide.parquet"
        if not origem.exists():
            origem = INTERIM / "ifdata_wide.csv"
    if not origem.exists():
        raise FileNotFoundError(
            f"Painel largo IFData não encontrado ({origem}). Rode "
            "`python -m src.processing.standardize_ifdata` antes desta etapa.")
    if origem.suffix == ".parquet":
        painel = pl.read_parquet(origem)
    else:
        painel = pl.read_csv(origem, separator=";", encoding="utf8-lossy",
                             schema_overrides={"cod_inst": pl.String,
                                               "ano_mes": pl.String,
                                               "periodo": pl.String},
                             infer_schema_length=10000)
    painel = painel.rename({c: c.replace("\ufeff", "").strip() for c in painel.columns})
    if "periodo" not in painel.columns and "ano_mes" in painel.columns:
        painel = painel.rename({"ano_mes": "periodo"})
    painel = painel.with_columns(
        pl.col("cod_inst").cast(pl.String).str.strip_chars().str.zfill(8),
        pl.col("periodo").cast(pl.String).str.strip_chars())
    painel = painel.with_columns(
        pl.col("periodo").str.slice(0, 4).cast(pl.Int32, strict=False).alias("ano"),
        (((pl.col("periodo").str.slice(4, 2).cast(pl.Int32, strict=False) - 1) // 3) + 1)
        .cast(pl.Int32).alias("trimestre"))
    return painel.filter(pl.col("ano").is_between(ano_inicial, ano_final)).sort(
        ["cod_inst", "periodo"])


def selecionar_contas(painel: pl.DataFrame) -> pl.DataFrame:
    """Seleciona e nomeia as contas do painel, coalescendo a quebra de 2014."""
    faltantes = [c for c in CAMPOS_NIVEL.values()
                 if c not in painel.columns]
    faltantes += [c for c in (COL_PL_NOVO, COL_PL_ANTIGO, COL_PT_NOVO, COL_PT_ANTIGO)
                  if c not in painel.columns]
    if faltantes:
        raise KeyError(f"Colunas esperadas não encontradas no painel: {faltantes}")
    quadro = painel.select(
        [pl.col(c) for c in COLUNAS_ID]
        + [pl.col(coluna).cast(pl.Float64, strict=False).alias(apelido)
           for apelido, coluna in CAMPOS_NIVEL.items()]
        + [coalescer(pl.col(COL_PL_NOVO), pl.col(COL_PL_ANTIGO)).alias("pl"),
           coalescer(pl.col(COL_PT_NOVO), pl.col(COL_PT_ANTIGO)).alias("passivo_total")])
    numericas = [c for c in quadro.columns if c not in COLUNAS_ID]
    return cosif_ratios.converter_numerico(quadro, numericas)


def mapear_segmentos_institucionais(mapeamento: pl.DataFrame,
                                    eventos: pl.DataFrame) -> dict[str, int]:
    """Traduz ``cnpj8 -> segmento`` do REGESP para ``cod_inst -> segmento``."""
    por_codigo = reconcile_entities.mapa_codigo_para_cnpj(mapeamento)
    por_cnpj = parse_regesp.mapa_segmentos_institucionais(eventos)
    return {cod: por_cnpj[cnpj] for cod, cnpj in por_codigo.items()
            if cnpj in por_cnpj}


def construir_atributos(quadro: pl.DataFrame, macro: pl.DataFrame,
                        mapa_segmentos: dict[str, int], config: dict
                        ) -> tuple[pl.DataFrame, list[str]]:
    """Constrói as features contínuas e devolve ``(quadro, campos_numericos)``."""
    parametros = config.get("features") or {}
    divisor = float(parametros.get("divisor_fluxo_semestral", 2))
    minimo_ltm = int(parametros.get("minimo_trimestres_ltm", 4))

    macro_texto = macro.with_columns(pl.col("periodo").cast(pl.String))
    quadro = quadro.join(macro_texto, on="periodo", how="left")
    quadro = cosif_ratios.desacumular_dre(
        quadro, cosif_ratios.FLUXOS_DRE, divisor_fallback=divisor)
    for conta in cosif_ratios.FLUXOS_DRE:
        quadro = cosif_ratios.fluxo_ltm(
            quadro, f"{conta}_tri", nome=conta, minimo_trimestres=minimo_ltm)
    quadro = cosif_ratios.adicionar_deflator(quadro)
    quadro = cosif_ratios.adicionar_common_size(quadro)
    quadro = cosif_ratios.adicionar_segmento_institucional(quadro, mapa_segmentos)
    quadro = cosif_ratios.adicionar_indicadores(quadro)

    campos_numericos = [
        c for c in quadro.columns
        if c not in COLUNAS_AUDITORIA
        and c not in COLUNAS_MACRO_AUDITORIA
        and c not in CAMPOS_CATEGORICOS
        and not c.endswith("_tri")  # fluxo trimestral bruto é intermediário
    ]
    return quadro, campos_numericos


def carregar_regesp(caminho: Path | str | None = None,
                    excluir_normalizados: bool = True
                    ) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Compatibilidade com a API antiga: ``(primeiros_eventos, eventos)``."""
    eventos = parse_regesp.carregar_eventos(caminho)
    return (parse_regesp.primeiro_evento_por_instituicao(
        eventos, excluir_normalizados=excluir_normalizados), eventos)


def dividir_rolling_origin(quadro: pl.DataFrame, configuracao: dict) -> pl.DataFrame:
    """Compatibilidade com uma configuração antiga de fold isolado."""
    cfg = dict(configuracao)
    embargo = cfg.get("embargo", (0, 0))
    cfg.setdefault("embargo_treino_validacao", embargo)
    cfg.setdefault("embargo_validacao_teste", embargo)
    return splits.atribuir_folds(quadro, [cfg])


def atribuir_segmento_porte(quadro: pl.DataFrame, **kwargs) -> pl.DataFrame:
    """Compatibilidade: delegate para ``splits.atribuir_segmento_porte``."""
    return splits.atribuir_segmento_porte(quadro, **kwargs)[0]


def _nucleo():
    """Importa o núcleo TabFormer sob demanda (evita carregar torch na coleta)."""
    from src.modeling import tabformer_core
    return tabformer_core


def processar_plano(quadro_base: pl.DataFrame, campos_numericos: list[str],
                    plano: dict | None, configuracao: dict, argumentos,
                    faixas: int, janela_k: int) -> tuple[pl.DataFrame, dict, dict]:
    """Aplica divisão, winsorização, tokens e sequências a um plano/fold."""
    nome_plano = plano["nome"] if plano else "divisao_por_instituicao"
    if plano is None:
        pasta_plano = Path(argumentos.saida)  # modo legado: data/processed
    else:
        pasta_plano = Path(argumentos.saida) / "folds" / nome_plano
    pasta_plano.mkdir(parents=True, exist_ok=True)
    print("\n" + "=" * 78)
    print(f"PLANO: {nome_plano}")
    print("=" * 78)

    if plano is None:
        print("[4/7] Dividindo por instituição (70/15/15) ...")
        quadro = splits.dividir_instituicoes(quadro_base, semente=argumentos.semente)
        contexto_fold = None
    else:
        print("[4/7] Dividindo por janela expansiva com duplo embargo ...")
        print(f"      treino={plano['treino']} | embargo1="
              f"{plano['embargo_treino_validacao']} | validacao={plano['validacao']} | "
              f"embargo2={plano['embargo_validacao_teste']} | teste={plano['teste']}")
        quadro = splits.atribuir_folds(quadro_base, [plano])
        contexto_fold = plano

    amostra = configuracao.get("amostra") or {}
    limites = tuple(amostra.get("winsorizacao", (0.005, 0.995)))
    print(f"[5/7] Winsorização {limites} ajustada SOMENTE no treino "
          f"({len(campos_numericos)} campos, incluindo lcr_proxy) ...")
    quadro, limites_por_grupo = splits.winsorizar_por_treino(
        quadro, campos_numericos, limites=limites,
        colunas_binarias=tuple((configuracao.get("features") or {}).get(
            "variaveis_binarias", ("pl_negativo",))))

    n_segmentos = int((configuracao.get("features") or {}).get("n_segmentos_porte", 5))
    print(f"[6/7] Segmento de porte: quintis do ativo_total_real no treino ...")
    quadro, cortes_segmento = splits.atribuir_segmento_porte(
        quadro, coluna_ativo="ativo_total_real", n_segmentos=n_segmentos)
    print(f"      cortes: {cortes_segmento}")

    for divisao in ("treino", "validacao", "teste"):
        bloco = quadro.filter(pl.col("divisao") == divisao)
        print(f"      {divisao:10s}: {bloco.height:7,d} linhas | "
              f"positivos={int(bloco['rotulo'].sum()):5,d} | "
              f"inst={bloco['cod_inst'].n_unique():4,d}")

    quadro = quadro.sort(["cod_inst", "periodo"])
    nucleo = _nucleo()
    n_categorias_inst = max(2, int(quadro["segmento_institucional"].max() or 0))
    tokens, campos_meta = nucleo.ajustar_e_discretizar(
        quadro, campos_numericos, faixas,
        campos_categoricos=list(CAMPOS_CATEGORICOS),
        categorias={"segmento_porte": n_segmentos,
                    "segmento_institucional": n_categorias_inst},
        token_zero=argumentos.token_zero)
    nomes_campos = ["trimestre"] + campos_numericos + list(CAMPOS_CATEGORICOS)
    X = np.stack([tokens[c] for c in nomes_campos], axis=1).astype(np.int16)

    metadados = {
        "nomes_campos": nomes_campos,
        "campos": campos_meta,
        "vocabularios": {c: 2 + m["n_faixas"] for c, m in campos_meta.items()},
        "n_campos": len(nomes_campos),
        "faixas_objetivo": faixas,
        "horizonte_dias": argumentos.horizonte_dias,
        "lag_publicacao_dias": argumentos.lag_publicacao_dias,
        "semente": argumentos.semente,
        "janela_k": janela_k,
        "token_zero": bool(argumentos.token_zero),
        "esquema_tokens": "v2" if janela_k > 1 else "v1",
        "modo_divisao": argumentos.modo_divisao,
        "plano": nome_plano,
        "periodos_fold": contexto_fold,
        "winsorizacao": limites_por_grupo,
        "cortes_segmento_porte": cortes_segmento,
        "campos_categoricos": list(CAMPOS_CATEGORICOS),
        "contadores": {
            "linhas": int(quadro.height),
            "instituicoes": int(quadro["cod_inst"].n_unique()),
            "positivos": int(quadro["rotulo"].sum()),
            "periodo_min": str(quadro["periodo"].min()),
            "periodo_max": str(quadro["periodo"].max()),
        },
        "divisoes": {
            d: {"linhas": int(quadro.filter(pl.col("divisao") == d).height),
                "positivos": int(quadro.filter(pl.col("divisao") == d)["rotulo"].sum())}
            for d in ("treino", "validacao", "teste")
        },
    }

    print(f"[7/7] Gravando em {pasta_plano} ...")
    for divisao in ("treino", "validacao", "teste"):
        mascara = (quadro["divisao"] == divisao).to_numpy()
        parte = quadro.filter(pl.col("divisao") == divisao)
        rotulos = parte["rotulo"].cast(pl.Int8).to_numpy()
        if janela_k == 1:
            np.save(pasta_plano / f"X_{divisao}.npy", X[mascara])
        else:
            sequencias, rotulos_seq, mascaras = nucleo.montar_sequencias(
                X[mascara], rotulos, janela_k=janela_k,
                periodos_div=parte["periodo"].cast(pl.Int64).to_numpy(),
                cod_inst_div=parte["cod_inst"].to_numpy())
            np.save(pasta_plano / f"X_{divisao}.npy", sequencias)
            np.save(pasta_plano / f"y_{divisao}.npy", rotulos_seq)
            np.save(pasta_plano / f"M_{divisao}.npy", mascaras)
            print(f"      {divisao}: X={sequencias.shape}, y={rotulos_seq.shape}, "
                  f"M={mascaras.shape}")
            continue
        np.save(pasta_plano / f"y_{divisao}.npy", rotulos)

    with (pasta_plano / "metadata.json").open("w", encoding="utf-8") as arquivo:
        json.dump(metadados, arquivo, ensure_ascii=False, indent=1)
    # Nomes canônicos do plano A: features contínuas em Parquet e metadados em
    # `metadata.json`. O CSV legado não é mais gravado.
    quadro.select(COLUNAS_CSV + campos_numericos + list(CAMPOS_CATEGORICOS)).write_parquet(
        pasta_plano / "features_continuous.parquet")
    return quadro, metadados, {"nome": nome_plano, "pasta": str(pasta_plano)}


def principal() -> None:
    analisador = argparse.ArgumentParser(
        description="Prepara o painel de features/rótulos/tokens do TabFormer")
    analisador.add_argument("--config", default=str(ARQUIVO_EXPERIMENTO))
    analisador.add_argument("--painel", default=None,
                            help="painel largo alternativo (parquet ou CSV)")
    analisador.add_argument("--regesp", default=str(RAW_REGESP / "Regesp_Internet_Exportar-1.csv"))
    analisador.add_argument("--saida", default=str(PROCESSED))
    analisador.add_argument("--horizonte-dias", type=int, default=None)
    analisador.add_argument("--lag-publicacao-dias", type=int, default=None)
    analisador.add_argument("--faixas", type=int, default=None)
    analisador.add_argument("--semente", type=int, default=None)
    analisador.add_argument("--janela-k", type=int, default=None)
    analisador.add_argument("--token-zero", action="store_true", default=None)
    analisador.add_argument("--modo-divisao", choices=["rolling_origin", "instituicao"],
                            default="rolling_origin")
    analisador.add_argument("--sem-macro", action="store_true",
                            help="opção legada: contexto macro é obrigatório, "
                                 "a flag apenas avisa e é ignorada")
    argumentos = analisador.parse_args()
    if argumentos.sem_macro:
        print("[AVISO] --sem-macro é obsoleto: IBC-Br/IPCA/Selic vêm do cache "
              "SGS. Não há fallback numérico.")

    config = splits.carregar_config(argumentos.config)
    amostra = config.get("amostra") or {}
    argumentos.horizonte_dias = int(argumentos.horizonte_dias or amostra.get(
        "horizonte_dias", 365))
    argumentos.lag_publicacao_dias = int(argumentos.lag_publicacao_dias or amostra.get(
        "lag_publicacao_dias", 60))
    argumentos.faixas = int(argumentos.faixas or amostra.get("faixas_quantis", 64))
    argumentos.semente = int(argumentos.semente if argumentos.semente is not None
                             else amostra.get("semente", 42))
    argumentos.janela_k = int(argumentos.janela_k or amostra.get("janela_k", 4))
    argumentos.token_zero = (bool(amostra.get("token_zero", False))
                             if argumentos.token_zero is None else argumentos.token_zero)

    garantir_diretorios()
    print("[1/7] Carregando o painel largo IFData ...")
    painel = carregar_painel(argumentos.painel,
                            int(amostra.get("ano_inicial", 2000)),
                            int(amostra.get("ano_final", 2024)))
    print(f"      {painel.height:,d} linhas | {painel['cod_inst'].n_unique():,} inst | "
          f"{painel['periodo'].min()}..{painel['periodo'].max()}")

    print("[2/7] Lendo REGESP, filtrando regimes e reconciliando entidades ...")
    primeiros, eventos = carregar_regesp(argumentos.regesp)
    mapeamento = reconcile_entities.reconciliar_entidades(
        painel["cod_inst"].unique().to_list(), eventos,
        mapa_manual=reconcile_entities.carregar_mapa_manual())
    mapa_cod_cnpj = {cod: cnpj for cod, cnpj in
                     reconcile_entities.mapa_codigo_para_cnpj(mapeamento).items()
                     if cnpj is not None}
    mapa_segmentos = mapear_segmentos_institucionais(mapeamento, eventos)
    print(f"      {primeiros.height} falências elegíveis | "
          f"{len(mapa_cod_cnpj)} instituições reconciliadas | "
          f"{len(mapa_segmentos)} com segmento institucional")

    print("[3/7] Anexando contexto macro SGS (cache obrigatório) ...")
    macro_cfg = config.get("macro") or {}
    macro = download_sgs.contexto_macro(
        painel["periodo"].unique().to_list(),
        codigos=macro_cfg.get("codigos_sgs") or None,
        base_ipca=str(macro_cfg.get("base_ipca", "2024-12")))
    print(f"      {macro.height} trimestres | colunas: {macro.columns}")

    print("[3b/7] Desacumulando DRE, construindo LTM, deflator e índices ...")
    quadro, campos_numericos = construir_atributos(
        selecionar_contas(painel), macro, mapa_segmentos, config)
    print(f"      {len(campos_numericos)} campos contínuos "
          f"(lcr_proxy incluído: {'lcr_proxy' in campos_numericos})")

    print("[3c/7] Aplicando reporting lag e rótulo REGESP ...")
    quadro = target_builder.construir_alvos(
        quadro, primeiros, horizonte_dias=argumentos.horizonte_dias,
        lag_publicacao_dias=argumentos.lag_publicacao_dias,
        mapa_cod_inst_para_cnpj=mapa_cod_cnpj)
    print(f"      {int(quadro['rotulo'].sum())} positivos em {quadro.height} linhas")

    if argumentos.modo_divisao == "rolling_origin":
        planos = splits.obter_folds(config)
    else:
        planos = [None]

    frames: list[pl.DataFrame] = []
    registros: list[dict] = []
    janela_k = max(1, int(argumentos.janela_k))
    for plano in planos:
        parte, metadados, registro = processar_plano(
            quadro, campos_numericos, plano, config, argumentos,
            argumentos.faixas, janela_k)
        frames.append(parte)
        registros.append(registro)

    painel_features = pl.concat(frames, how="vertical_relaxed")
    FEATURES_PANEL.parent.mkdir(parents=True, exist_ok=True)
    painel_features.write_parquet(FEATURES_PANEL)
    print(f"\nPainel de features: {FEATURES_PANEL} "
          f"({painel_features.height:,d} linhas x {painel_features.width} colunas)")
    print(f"  segmento_porte presente: {'segmento_porte' in painel_features.columns}")

    indice = {
        "modo_divisao": argumentos.modo_divisao,
        "horizonte_dias": argumentos.horizonte_dias,
        "lag_publicacao_dias": argumentos.lag_publicacao_dias,
        "faixas": argumentos.faixas,
        "janela_k": janela_k,
        "folds": registros,
        "colunas_continuas": campos_numericos,
        "campos_categoricos": list(CAMPOS_CATEGORICOS),
        "painel_features": str(FEATURES_PANEL),
    }
    INDICE_FOLDS.parent.mkdir(parents=True, exist_ok=True)
    with INDICE_FOLDS.open("w", encoding="utf-8") as arquivo:
        json.dump(indice, arquivo, ensure_ascii=False, indent=1)
    print(f"Índice de folds: {INDICE_FOLDS}")


if __name__ == "__main__":
    principal()
