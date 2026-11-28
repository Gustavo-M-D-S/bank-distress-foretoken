#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
03_treinar_baselines.py
=======================
Baselines tabulares para comparação com o TabFormer, no MESMO protocolo de
Rolling Origin Cross Validation (3 folds, embargo de 1 ano):

  1. Logit Lasso L1 — grade C = [0,01; 0,1; 1,0] escolhida por AUPRC de validação;
  2. Random Forest — ensemble não linear;
  3. LightGBM — boosting com `scale_pos_weight`, NaN nativo e parada antecipada
     por AUPRC de validação (SEM imputação artificial);
  4. TabNet — opcional (`--com-tabnet`, requer pytorch-tabnet).

Regras metodológicas:
  * as features vêm de `data/processed/features_panel.parquet` (inclui as
    variáveis de trajetória: lags, variações e estatísticas móveis). Se o
    parquet não existir, usa o CSV legado `atributos_continuos.csv` do fold;
  * imputação/padronização são ajustadas SOMENTE no treino de cada fold —
    LightGBM recebe NaN nativo, sem imputação;
  * θ* é escolhido maximizando F1 SOMENTE na validação; a calibração
    (Platt ou prior) também é ajustada apenas na validação, antes do Brier;
  * AUPRC é a métrica principal, complementada por AUROC, Brier, F1,
    precisão, revocação e Recall@Top-1%/5%.

SAÍDAS: `metricas_baselines.json` em cada fold, cópia em `outputs/metrics/` e
previsões em `outputs/metrics/previsoes_baselines_<modelo>_<fold>.npz`.

USO
---
    python src/modeling/train_baselines.py
    python src/modeling/train_baselines.py --folds fold_1 fold_2
    python src/modeling/train_baselines.py --com-tabnet --sem-lgbm
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

# Raiz no PATH para permitir execução como script ou como módulo.
RAIZ = Path(__file__).resolve().parents[2]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from config.paths import FEATURES_PANEL, FOLDS, METRICAS  # noqa: E402
from src.evaluation.metrics import (ajustar_limiar_f1, calcular_auprc_auroc,
                                    calcular_metricas,
                                    recall_top_k)  # noqa: E402
from src.modeling.calibration import calibrar_platt, calibrar_prior  # noqa: E402

try:
    from lightgbm import LGBMClassifier
    import lightgbm as lgb
    LGBM_DISPONIVEL = True
except (ImportError, AttributeError):
    lgb = None
    LGBM_DISPONIVEL = False

PASTA_DADOS_PADRAO = str(FOLDS.parent)
NOMES_FOLDS_PADRAO = ("fold_1", "fold_2", "fold_3")
DIVISOES = ("treino", "validacao", "teste")
GRADE_C = (0.01, 0.1, 1.0)

# Colunas de identificação/controle — NÃO são atributos do modelo.
COLUNAS_EXCLUIR = {
    "cod_inst", "cnpj", "cnpj8", "periodo", "data", "ano", "trimestre",
    "divisao", "fold", "rotulo", "rotulo_saida", "data_falencia",
    "nome_instituicao", "segmento_porte", "horizonte_dias", "janela_k",
    "semente", "n_campos", "modo_divisao", "esquema_tokens",
}
PREFIXOS_EXCLUIR = (
    "data", "periodo", "ano", "trimestre", "divisao", "fold", "rotulo",
    "cnpj", "nome", "token", "esquema", "modo_divisao", "horizonte",
)


# ----------------------------------------------------------------------------- #
# 0. Utilidades
# ----------------------------------------------------------------------------- #
def limpar_json(valor):
    """Converte tipos NumPy/NaN para valores serializáveis em JSON."""
    if isinstance(valor, dict):
        return {str(c): limpar_json(v) for c, v in valor.items()}
    if isinstance(valor, (list, tuple)):
        return [limpar_json(v) for v in valor]
    if isinstance(valor, (np.bool_, bool)):
        return bool(valor)
    if isinstance(valor, (np.integer, int)):
        return int(valor)
    if isinstance(valor, (np.floating, float)):
        return float(valor) if math.isfinite(float(valor)) else None
    if isinstance(valor, np.ndarray):
        return limpar_json(valor.tolist())
    return valor


def salvar_json(caminho: str, conteudo: dict) -> None:
    """Grava JSON UTF-8, criando a pasta quando necessário."""
    os.makedirs(os.path.dirname(os.path.abspath(caminho)), exist_ok=True)
    with open(caminho, "w", encoding="utf-8") as arquivo:
        json.dump(limpar_json(conteudo), arquivo, ensure_ascii=False, indent=1)


def slug(texto: str) -> str:
    """Nome de arquivo seguro a partir de um nome de modelo."""
    substituicoes = str.maketrans("áéíóúâêôãõç ", "aeiouaeoaoc_")
    return texto.lower().translate(substituicoes).replace("-", "_")


# ----------------------------------------------------------------------------- #
# 1. Dados (parquet com trajetórias; CSV legado como fallback)
# ----------------------------------------------------------------------------- #
def colunas_atributos(quadro: pl.DataFrame) -> list[str]:
    """Seleciona colunas numéricas de features, excluindo metadados e rótulos."""
    selecionadas = []
    for coluna in quadro.columns:
        if coluna in COLUNAS_EXCLUIR or coluna.startswith(PREFIXOS_EXCLUIR):
            continue
        if coluna.endswith("_falencia"):
            continue
        tipo = quadro.schema[coluna]
        if not (tipo.is_numeric() or tipo == pl.Boolean):
            continue
        valores = quadro[coluna].cast(pl.Float64, strict=False).to_numpy()
        if np.isfinite(valores).sum() >= 2:
            selecionadas.append(coluna)
    if not selecionadas:
        raise ValueError("Nenhuma coluna numérica de atributos encontrada.")
    return selecionadas


def _partes_do_quadro(quadro: pl.DataFrame):
    """Separa as três divisões em (X, y, info_de_linhas)."""
    colunas = colunas_atributos(quadro)
    partes = {}
    for divisao in DIVISOES:
        bloco = quadro.filter(pl.col("divisao") == divisao)
        if bloco.is_empty():
            raise ValueError(f"Divisão '{divisao}' vazia no fold.")
        X = bloco.select([pl.col(c).cast(pl.Float64, strict=False)
                          for c in colunas]).to_numpy().astype(np.float64)
        y = bloco["rotulo"].cast(pl.Int8).to_numpy()
        info = {}
        for nome in ("cod_inst", "periodo", "data", "data_falencia"):
            if nome in bloco.columns:
                info[nome] = bloco[nome].to_numpy()
        partes[divisao] = (X, y, info)
    return partes, colunas


def carregar_fold(pasta_dados: str, nome_fold: str,
                  caminho_parquet: str | None = None):
    """Lê as features de um fold do parquet (ou do CSV legado)."""
    if caminho_parquet is None:
        por_fold = os.path.join(pasta_dados, "folds", nome_fold,
                                "features_continuous.parquet")
        caminho_parquet = (por_fold if os.path.exists(por_fold)
                           else str(FEATURES_PANEL))
    if os.path.exists(caminho_parquet):
        quadro = pl.read_parquet(caminho_parquet)
        if "fold" in quadro.columns:
            digitos = "".join(c for c in nome_fold if c.isdigit())
            if digitos:
                quadro = quadro.filter(
                    pl.col("fold").cast(pl.String)
                    .str.replace_all(r"\D", "") == digitos)
        if "divisao" not in quadro.columns:
            raise ValueError(
                f"{caminho_parquet} não tem coluna 'divisao' para separar os folds.")
        return _partes_do_quadro(quadro)

    caminho_csv = os.path.join(pasta_dados, "folds", nome_fold,
                               "atributos_continuos.csv")
    if not os.path.exists(caminho_csv):
        raise FileNotFoundError(
            f"Nem {caminho_parquet} nem {caminho_csv} foram encontrados — "
            "rode a preparação de dados primeiro.")
    quadro = pl.read_csv(caminho_csv, separator=";", encoding="utf8-lossy",
                         infer_schema_length=10000,
                         schema_overrides={"cod_inst": pl.String,
                                           "periodo": pl.String})
    return _partes_do_quadro(quadro)


def preparar_atributos(partes: dict, escalar: bool = False,
                       imputar: bool = True) -> dict:
    """Imputação (mediana) e padronização ajustadas SOMENTE no treino.

    Com `imputar=False` (LightGBM), não há preenchimento artificial: infinitos
    viram NaN para o modelo tratar como ausência nativamente.
    """
    X_treino = partes["treino"][0]
    if imputar:
        imputador = SimpleImputer(strategy="median")
        X_base = imputador.fit_transform(X_treino)
        def transformar(X):
            return imputador.transform(X)
    else:
        X_base = np.asarray(X_treino, dtype=np.float64, copy=True)
        X_base[~np.isfinite(X_base)] = np.nan
        def transformar(X):
            copia = np.asarray(X, dtype=np.float64, copy=True)
            copia[~np.isfinite(copia)] = np.nan
            return copia

    normalizador = None
    if escalar:
        normalizador = StandardScaler()
        X_base = normalizador.fit_transform(X_base)

    def aplicar(X):
        resultado = transformar(X)
        if normalizador is not None:
            resultado = normalizador.transform(resultado)
        return resultado

    return {
        divisao: (aplicar(partes[divisao][0]), partes[divisao][1], partes[divisao][2])
        for divisao in DIVISOES
    }


# ----------------------------------------------------------------------------- #
# 2. Modelos
# ----------------------------------------------------------------------------- #
def definir_modelos(semente: int, usar_lgbm: bool, usar_tabnet: bool) -> list:
    """Lista (nome, especificação, escalar, imputar) dos baselines."""
    modelos = [
        ("Logit Lasso L1", "logit_l1", True, True),
        ("Random Forest", RandomForestClassifier(
            n_estimators=300, min_samples_leaf=5, max_features="sqrt",
            class_weight="balanced_subsample", n_jobs=-1,
            random_state=semente), False, True),
    ]
    if usar_lgbm and LGBM_DISPONIVEL:
        modelos.append(("LightGBM", "lightgbm", False, False))
    elif usar_lgbm:
        print("  [AVISO] lightgbm não instalado — pulando LightGBM")
    if usar_tabnet:
        modelos.append(("TabNet", "tabnet", True, True))
    return modelos


def _construir_lgbm(semente: int, peso_positivo: float):
    """LightGBM com parada antecipada por AUPRC (compatível com v3/v4)."""
    parametros = dict(
        n_estimators=2000, learning_rate=0.05, num_leaves=31,
        min_child_samples=20, subsample=0.9, colsample_bytree=0.9,
        scale_pos_weight=peso_positivo, eval_metric="average_precision",
        n_jobs=-1, verbosity=-1, random_state=semente)
    if lgb is not None:
        try:
            return LGBMClassifier(
                callbacks=[lgb.early_stopping(30, verbose=False),
                           lgb.log_evaluation(0)], **parametros)
        except TypeError:
            pass
    return LGBMClassifier(early_stopping_rounds=30, **parametros)


def treinar_modelo(especificacao, dados: dict, semente: int):
    """Ajusta o modelo no treino e devolve (p_val, p_teste, info)."""
    X_treino, y_treino, _ = dados["treino"]
    X_val, y_val, _ = dados["validacao"]
    X_teste, _, _ = dados["teste"]
    info: dict = {}

    if isinstance(especificacao, str) and especificacao == "logit_l1":
        melhor = None
        for valor_C in GRADE_C:
            candidato = LogisticRegression(
                penalty="l1", solver="liblinear", C=valor_C,
                class_weight="balanced", max_iter=2000, random_state=semente)
            candidato.fit(X_treino, y_treino)
            p_candidato = candidato.predict_proba(X_val)[:, 1]
            auprc, _ = calcular_auprc_auroc(y_val, p_candidato)
            if melhor is None or auprc > melhor[0]:
                melhor = (auprc, valor_C, candidato)
        modelo = melhor[2]
        info = {"C": melhor[1], "auprc_selecao": float(melhor[0]),
                "grade_C": list(GRADE_C)}

    elif isinstance(especificacao, str) and especificacao == "lightgbm":
        n_pos = max(float(np.asarray(y_treino).sum()), 1.0)
        n_neg = max(float(len(y_treino) - np.asarray(y_treino).sum()), 1.0)
        modelo = _construir_lgbm(semente, min(50.0, n_neg / n_pos))
        try:
            modelo.fit(X_treino, y_treino, eval_set=[(X_val, y_val)])
        except TypeError:
            # Versões antigas exigem eval_metric no fit, não no construtor.
            modelo = LGBMClassifier(
                n_estimators=2000, learning_rate=0.05, num_leaves=31,
                min_child_samples=20, subsample=0.9, colsample_bytree=0.9,
                scale_pos_weight=min(50.0, n_neg / n_pos),
                n_jobs=-1, verbosity=-1, random_state=semente,
                early_stopping_rounds=30)
            modelo.fit(X_treino, y_treino, eval_set=[(X_val, y_val)],
                       eval_metric="average_precision")
        info = {"melhor_iteracao": int(getattr(modelo, "best_iteration_", 0) or 0),
                "scale_pos_weight": round(min(50.0, n_neg / n_pos), 3)}

    elif isinstance(especificacao, str) and especificacao == "tabnet":
        from pytorch_tabnet.tab_model import TabNetClassifier
        modelo = TabNetClassifier(
            seed=semente, n_d=16, n_a=16, n_steps=3, gamma=1.3,
            verbose=0, device_name="cpu")
        modelo.fit(X_treino, y_treino, max_epochs=60, batch_size=256,
                   patience=10)
    else:
        modelo = especificacao
        modelo.fit(X_treino, y_treino)

    p_val = modelo.predict_proba(X_val)[:, 1]
    p_teste = modelo.predict_proba(X_teste)[:, 1]
    return p_val, p_teste, info


# ----------------------------------------------------------------------------- #
# 3. Calibração e avaliação (só na validação)
# ----------------------------------------------------------------------------- #
def calibrar_na_validacao(y_val, p_val, p_teste, taxa_alvo=None):
    """Escolhe Platt ou prior pelo Brier da própria validação.

    Nenhum rótulo de teste entra no ajuste. Devolve as probabilidades
    calibradas de validação/teste e o nome do método escolhido.
    """
    candidatos = [
        ("nenhuma", np.asarray(p_val), np.asarray(p_teste)),
        ("platt", calibrar_platt(y_val, p_val, p_val),
         calibrar_platt(y_val, p_val, p_teste)),
        ("prior", calibrar_prior(y_val, p_val, p_val, taxa_alvo=taxa_alvo),
         calibrar_prior(y_val, p_val, p_teste, taxa_alvo=taxa_alvo)),
    ]
    avaliados = []
    for metodo, pv, pt in candidatos:
        pv = np.clip(np.asarray(pv, dtype=np.float64), 0.0, 1.0)
        pt = np.clip(np.asarray(pt, dtype=np.float64), 0.0, 1.0)
        if np.isfinite(pv).all() and np.isfinite(pt).all():
            avaliados.append((float(np.mean((pv - np.asarray(y_val)) ** 2)),
                              metodo, pv, pt))
    if not avaliados:
        return np.asarray(p_val), np.asarray(p_teste), "nenhuma"
    _, metodo, pv, pt = min(avaliados, key=lambda item: item[0])
    return pv, pt, metodo


def avaliar(y_val, p_val, y_teste, p_teste, informacao_modelo: dict) -> dict:
    """Escolhe θ* na validação calibrada e calcula métricas no teste."""
    limiar = ajustar_limiar_f1(y_val, p_val)
    metricas = calcular_metricas(y_teste, p_teste, limiar)
    metricas["brier_validacao"] = float(np.mean(
        (np.asarray(p_val, dtype=np.float64) - np.asarray(y_val)) ** 2))
    metricas["recall_top_1"] = recall_top_k(y_teste, p_teste, 0.01)
    metricas["recall_top_5"] = recall_top_k(y_teste, p_teste, 0.05)
    metricas["configuracao_modelo"] = informacao_modelo
    return metricas


def salvar_previsoes(caminho: str, partes: dict, p_val, p_teste,
                     limiar: float) -> None:
    """Grava y/p de validação e teste para consolidação posterior."""
    os.makedirs(os.path.dirname(os.path.abspath(caminho)), exist_ok=True)
    info_teste = partes["teste"][2]
    conteudo = {
        "y_teste": np.asarray(partes["teste"][1], dtype=np.float32),
        "p_teste": np.asarray(p_teste, dtype=np.float32),
        "y_validacao": np.asarray(partes["validacao"][1], dtype=np.float32),
        "p_validacao": np.asarray(p_val, dtype=np.float32),
        "limiar": np.float32(limiar),
    }
    for chave in ("cod_inst", "periodo", "data", "data_falencia"):
        if chave in info_teste:
            conteudo[chave] = np.asarray(info_teste[chave]).astype(str)
    np.savez_compressed(caminho, **conteudo)


# ----------------------------------------------------------------------------- #
# 4. Fluxo principal
# ----------------------------------------------------------------------------- #
def main() -> None:
    analisador = argparse.ArgumentParser(
        description="Baselines tabulares no protocolo ROCV")
    analisador.add_argument("--pasta-dados", type=str, default=PASTA_DADOS_PADRAO,
                            help="raiz com folds/ e/ou features_panel.parquet")
    analisador.add_argument("--parquet", type=str, default=str(FEATURES_PANEL),
                            help="parquet de features (padrão: data/processed/features_panel.parquet)")
    analisador.add_argument("--folds", nargs="+", default=list(NOMES_FOLDS_PADRAO))
    analisador.add_argument("--semente", type=int, default=42)
    analisador.add_argument("--sem-lgbm", action="store_true")
    analisador.add_argument("--com-tabnet", action="store_true",
                            help="inclui TabNet (requer pytorch-tabnet)")
    argumentos = analisador.parse_args()

    print("=" * 78)
    print("BASELINES — ROCV, θ* e calibração ajustados SOMENTE na validação")
    print("=" * 78)
    if not argumentos.sem_lgbm:
        print(f"  LightGBM disponível: {LGBM_DISPONIVEL}")
    if argumentos.com_tabnet:
        try:
            import pytorch_tabnet  # noqa: F401
        except ImportError:
            print("  [AVISO] pytorch-tabnet não instalado — TabNet será ignorado")
    os.makedirs(METRICAS, exist_ok=True)

    for nome_fold in argumentos.folds:
        print("\n" + "=" * 78)
        print(f"FOLD: {nome_fold}")
        print("=" * 78)
        partes, campos = carregar_fold(argumentos.pasta_dados, nome_fold,
                                       argumentos.parquet)
        print(f"  {len(campos)} atributos | "
              + " | ".join(f"{d}={len(partes[d][1]):,d} "
                           f"({int(partes[d][1].sum()):,} positivos)"
                           for d in DIVISOES))

        # Prior alvo = prevalência do treino (não consultamos o teste).
        y_treino = partes["treino"][1]
        taxa_alvo = float(np.clip(y_treino.mean(), 1e-6, 1 - 1e-6))
        resultados = {}
        for nome_modelo, especificacao, escalar, imputar in definir_modelos(
                argumentos.semente, not argumentos.sem_lgbm,
                argumentos.com_tabnet):
            if nome_modelo == "TabNet":
                try:
                    import pytorch_tabnet  # noqa: F401
                except ImportError:
                    print(f"  [pulado] {nome_modelo}: biblioteca ausente")
                    continue
            inicio = time.time()
            dados = preparar_atributos(partes, escalar=escalar, imputar=imputar)
            p_val, p_teste, info_modelo = treinar_modelo(
                especificacao, dados, argumentos.semente)
            p_val_cal, p_teste_cal, metodo = calibrar_na_validacao(
                partes["validacao"][1], p_val, p_teste, taxa_alvo=taxa_alvo)
            metricas = avaliar(partes["validacao"][1], p_val_cal,
                               partes["teste"][1], p_teste_cal, info_modelo)
            metricas["tempo_segundos"] = round(time.time() - inicio, 1)
            metricas["calibracao"] = metodo
            metricas["n_atributos"] = len(campos)
            resultados[nome_modelo] = metricas

            salvar_previsoes(
                str(METRICAS / f"previsoes_baselines_{slug(nome_modelo)}_{nome_fold}.npz"),
                partes, p_val_cal, p_teste_cal, metricas["limiar"])
            print(f"  {nome_modelo:18s} AUPRC={metricas['auprc']:.4f} "
                  f"AUROC={metricas['auroc']:.4f} Brier={metricas['brier']:.4f} "
                  f"F1={metricas['f1']:.4f} θ={metricas['limiar']:.4f} "
                  f"[{metodo}] ({metricas['tempo_segundos']}s)")

        conteudo = {"modelos": resultados, "n_atributos": len(campos),
                    "origem": "baselines", "nome_fold": nome_fold,
                    "calibracao": "Platt ou prior, ajustada na validação"}
        caminho_fold = os.path.join(argumentos.pasta_dados, "folds", nome_fold,
                                    "metricas_baselines.json")
        salvar_json(caminho_fold, conteudo)
        salvar_json(str(METRICAS / f"metricas_baselines_{nome_fold}.json"), conteudo)
        print(f"  gravado: {caminho_fold}")

    print("\nConcluído. Rode src/evaluation/build_reports.py para as tabelas finais.")


if __name__ == "__main__":
    main()
