#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
03_treinar_tabformer.py
=======================
Treina o **TabFormer hierárquico** (Padhi et al., 2021, "Tabular Transformers
for Modeling Multivariate Time Series") para prever distress bancário a partir
do painel trimestral do IFData (2000-2024).

Diferente da versão antiga (uma predição por trimestre achatado), o modelo ora
trabalha com uma sequência por instituição:

    X [N, K, F]  ->  tokens dos K trimestres para F campos;
    M [N, K]     ->  1 apenas nos trimestres realmente observados;
    y [N]        ->  UM rótulo por sequência.

O núcleo (modelo, máscara PEM e inferência) está em `src/modeling/tabformer_core.py`;
as métricas e o limiar, em `src/evaluation/metrics.py`.

TREINAMENTO EM DUAS FASES
-------------------------
  * Fase 1 - PRÉ-TREINO AUTOSSUPERVISIONADO: mascara 15% dos campos elegíveis
    (token != 0 e M == 1) com o esquema 80/10/10 e reconstrói cada campo com
    `logits_mtf` sobre [B, K, vocabulário]. Alvos -100 são ignorados.
  * Fase 2 - AJUSTE FINO: BCE com `pos_weight`, uma predição por sequência via
    `logits_classificacao(tokens, M)`, seleção do melhor estado por AUPRC de
    validação e parada antecipada. O limiar θ* é escolhido na validação.

SAÍDAS
------
  * checkpoints ao lado dos dados (compatíveis com `carregar_classificador`) e
    em `outputs/models/`;
  * `metricas_teste{sufixo}.json` ao lado dos dados e `outputs/metrics/`;
  * `outputs/metrics/previsoes_tabformer_<pasta>{sufixo}.npz` (y e p de
    validação/teste) para consolidação e métricas de portfólio.

USO
---
    python src/modeling/train_tabformer.py
    python src/modeling/train_tabformer.py --teste-rapido
    python src/modeling/train_tabformer.py --sem-pre-treino --sufixo _sem_pre
    python src/modeling/train_tabformer.py \
        --pasta-dados data/processed/folds/fold_1
    python src/modeling/train_tabformer.py \
        --pasta-dados data/processed/folds/fold_2 \
        --pre-treino-origem outputs/models/tabformer_pre_treino_fold_1.pt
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
import torch
import torch.nn as nn
import torch.nn.functional as F

# Permite executar como script (`python src/modeling/train_tabformer.py`) e como
# módulo (`python -m src.modeling.train_tabformer`): a raiz precisa estar no PATH.
RAIZ = Path(__file__).resolve().parents[2]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from config.paths import METRICAS, MODELOS  # noqa: E402
from src.evaluation.metrics import (ajustar_limiar_f1, calcular_auprc_auroc,
                                    calcular_metricas,
                                    recall_top_k)  # noqa: E402
from src.modeling.tabformer_core import (TAXA_MASCARA,
                                         ModeloTabFormer, aplicar_mascara,
                                         escolher_dispositivo, gerar_lotes,
                                         pasta_dados,
                                         prever_probabilidades)  # noqa: E402

PASTA_DADOS = pasta_dados()

# Saída em tempo real mesmo sob nohup (> log)
sys.stdout.reconfigure(line_buffering=True)


# ----------------------------------------------------------------------------- #
# 0. Caminhos e serialização
# ----------------------------------------------------------------------------- #
def caminho_metadados(pasta: str) -> str:
    """Metadados canônicos (`metadata.json`), com fallback legado."""
    canonico = os.path.join(pasta, "metadata.json")
    if os.path.exists(canonico):
        return canonico
    legado = os.path.join(pasta, "metadados.json")
    return legado if os.path.exists(legado) else canonico


def caminhos_pasta(pasta: str, sufixo: str = "") -> dict:
    """Caminhos locais e canônicos dos artefatos de uma pasta/fold.

    Os arquivos ao lado dos dados mantêm a conven histórica (necessária para
    `carregar_classificador`); as cópias em `outputs/` alimentam o relatório.
    """
    nome = os.path.basename(os.path.normpath(pasta)) or "conjunto"
    return {
        "dados": pasta,
        "nome": nome,
        "metadados": caminho_metadados(pasta),
        "pre_treino": os.path.join(pasta, f"tabformer_pre_treino{sufixo}.pt"),
        "classificador": os.path.join(pasta, f"tabformer_classificador{sufixo}.pt"),
        "metricas": os.path.join(pasta, f"metricas_teste{sufixo}.json"),
        "pre_treino_canonico": str(MODELOS / f"tabformer_pre_treino_{nome}{sufixo}.pt"),
        "classificador_canonico": str(MODELOS /
                                      f"tabformer_classificador_{nome}{sufixo}.pt"),
        "metricas_canonica": str(METRICAS / f"metricas_teste_{nome}{sufixo}.json"),
        "previsoes": str(METRICAS / f"previsoes_tabformer_{nome}{sufixo}.npz"),
    }


def limpar_json(valor):
    """Converte tipos NumPy/NaN para valores serializáveis em JSON."""
    if isinstance(valor, dict):
        return {str(chave): limpar_json(item) for chave, item in valor.items()}
    if isinstance(valor, (list, tuple)):
        return [limpar_json(item) for item in valor]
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
    """Grava JSON em UTF-8 (sem BOM), com números não finitos convertidos."""
    os.makedirs(os.path.dirname(os.path.abspath(caminho)), exist_ok=True)
    with open(caminho, "w", encoding="utf-8") as arquivo:
        json.dump(limpar_json(conteudo), arquivo, ensure_ascii=False, indent=1)


# ----------------------------------------------------------------------------- #
# 1. Dados
# ----------------------------------------------------------------------------- #
def carregar_conjuntos(pasta: str, teste_rapido: bool = False):
    """Carrega X [N, K, F], y [N] e M [N, K] das três divisões.

    Compatibilidade: esquema v1 (X plano) vira K=1 com máscara toda 1; se o
    rótulo vier achatado por trimestre (N*K), toma o rótulo do ÚLTIMO trimestre
    válido de cada sequência. Nunca devolve o modelo achatado para o treino.
    """
    with open(caminho_metadados(pasta), encoding="utf-8") as arquivo:
        metadados = json.load(arquivo)
    esquema = metadados.get("esquema_tokens", "v1")
    janelas = int(metadados.get("janela_k", 1) or 1)
    conjuntos: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    for divisao in ("treino", "validacao", "teste"):
        X = np.load(os.path.join(pasta, f"X_{divisao}.npy")).astype(np.int64)
        y = np.load(os.path.join(pasta, f"y_{divisao}.npy")).astype(np.float32).reshape(-1)
        if X.ndim == 2:
            X = X[:, None, :]
        n, k, _ = X.shape

        caminho_mascara = os.path.join(pasta, f"M_{divisao}.npy")
        if os.path.exists(caminho_mascara):
            M = np.load(caminho_mascara).astype(bool)
            if M.shape != (n, k):
                raise ValueError(f"{divisao}: M{M.shape} não casa com X{X.shape}")
        else:
            if esquema == "v2" and janelas > 1 and k > 1:
                raise ValueError(f"{divisao}: esquema v2 exige M_{divisao}.npy")
            M = np.ones((n, k), dtype=bool)

        if y.size == n * k:
            # Formato antigo: um rótulo por trimestre -> rótulo da sequência.
            ultimo = M.sum(axis=1).astype(np.int64).clip(min=1) - 1
            y = y.reshape(n, k)[np.arange(n), ultimo]
        if y.size != n:
            raise ValueError(f"{divisao}: y[{y.size}] não casa com X[{X.shape}]")
        if not M.any():
            raise ValueError(f"{divisao}: máscara temporal sem posições válidas")
        conjuntos[divisao] = (X, y, M)

    if teste_rapido:
        gerador = np.random.default_rng(0)
        reduzidos = {}
        for divisao, (X, y, M) in conjuntos.items():
            positivos = np.where(y == 1)[0]
            negativos = np.where(y == 0)[0]
            n_neg = min(len(negativos), max(3 * len(positivos), 200))
            escolhidos = np.concatenate([
                positivos,
                gerador.choice(negativos, n_neg, replace=False) if n_neg else negativos,
            ])
            escolhidos = np.sort(escolhidos.astype(np.int64))
            reduzidos[divisao] = (X[escolhidos], y[escolhidos], M[escolhidos])
        conjuntos = reduzidos
    return metadados, conjuntos


# ----------------------------------------------------------------------------- #
# 2. Fase 1: pré-treino autossupervisionado (previsão de campo mascarado)
# ----------------------------------------------------------------------------- #
def fase_pre_treino(modelo: ModeloTabFormer, X_treino: np.ndarray,
                    M_treino: np.ndarray, metadados: dict,
                    dispositivo: torch.device, epocas: int, tamanho_lote: int,
                    taxa: float, taxa_mascara: float, semente: int,
                    caminho_checkpoint: str) -> list[float]:
    """Reconstrói campos mascarados respeitando a máscara temporal M.

    A perda é entropia cruzada sobre `[B, K, vocabulário]` por campo, com
    `ignore_index=-100` — apenas as posições efetivamente mascaradas contam.
    """
    nomes_campos = metadados["nomes_campos"]
    vocabularios = metadados["vocabularios"]
    gerador = np.random.default_rng(semente)
    otimizador = torch.optim.AdamW(modelo.parameters(), lr=taxa, weight_decay=0.01)
    historico: list[float] = []

    for epoca in range(1, epocas + 1):
        modelo.train()
        momento = time.time()
        soma_perda, n_lotes = 0.0, 0
        for indices in gerar_lotes(len(X_treino), tamanho_lote, gerador):
            entrada, alvos = aplicar_mascara(
                X_treino[indices], nomes_campos, vocabularios, gerador,
                taxa=taxa_mascara, mascara_tempo=M_treino[indices])
            tensor_entrada = torch.from_numpy(
                np.ascontiguousarray(entrada)).to(dispositivo)
            tensor_alvos = torch.from_numpy(
                np.ascontiguousarray(alvos)).to(dispositivo)
            tensor_mascara = torch.from_numpy(
                np.ascontiguousarray(M_treino[indices])).to(dispositivo)

            _, estados_campos = modelo(tensor_entrada, tensor_mascara)
            perda = torch.zeros((), device=dispositivo)
            n_campos_ativos = 0
            for i in range(len(nomes_campos)):
                alvo_campo = tensor_alvos[:, :, i]
                if not bool((alvo_campo >= 0).any()):
                    continue
                logits = modelo.logits_mtf(estados_campos, i)  # [B,K,V]
                perda = perda + F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    alvo_campo.reshape(-1), ignore_index=-100)
                n_campos_ativos += 1
            if n_campos_ativos == 0:
                continue
            perda = perda / n_campos_ativos

            otimizador.zero_grad(set_to_none=True)
            perda.backward()
            torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
            otimizador.step()
            soma_perda += float(perda.detach())
            n_lotes += 1
        media = soma_perda / max(n_lotes, 1)
        historico.append(media)
        print(f"  [pre-treino] epoca {epoca:02d}/{epocas:02d} | perda_mtf={media:.4f} "
              f"| {time.time() - momento:5.1f}s | {n_lotes} lotes", flush=True)
        torch.save({"estado": modelo.state_dict(), "vocabularios": vocabularios,
                    "nomes_campos": nomes_campos, "epoca": epoca,
                    "historico": list(historico)}, caminho_checkpoint)
    return historico


# ----------------------------------------------------------------------------- #
# 3. Fase 2: ajuste fino supervisionado
# ----------------------------------------------------------------------------- #
def fase_ajuste_fino(modelo: ModeloTabFormer, conjuntos: dict,
                     dispositivo: torch.device, epocas: int, tamanho_lote: int,
                     taxa: float, teto_peso_positivo: float, paciencia: int,
                     semente: int, caminho_checkpoint: str,
                     configuracao: dict | None = None) -> dict:
    """BCE ponderada + parada antecipada por AUPRC de validação.

    Todas as chamadas de `logits_classificacao` e `prever_probabilidades`
    recebem a máscara M da divisão correspondente.
    """
    X_treino, y_treino, M_treino = conjuntos["treino"]
    X_val, y_val, M_val = conjuntos["validacao"]
    n_positivos = max(float(y_treino.sum()), 1.0)
    n_negativos = float(len(y_treino) - y_treino.sum())
    peso_positivo = min(teto_peso_positivo, n_negativos / n_positivos)
    print(f"  desbalanceamento treino: {n_negativos:.0f} negativos / "
          f"{n_positivos:.0f} positivos -> pos_weight={peso_positivo:.1f} "
          f"(teto {teto_peso_positivo:.0f})")
    criterio = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(peso_positivo, dtype=torch.float32, device=dispositivo))
    otimizador = torch.optim.AdamW(modelo.parameters(), lr=taxa, weight_decay=0.01)
    gerador = np.random.default_rng(semente)

    melhor_auprc, melhor_epoca = -1.0, 0
    melhor_estado = {c: t.detach().clone() for c, t in modelo.state_dict().items()}
    epocas_sem_melhora = 0
    historico: list[dict] = []

    for epoca in range(1, epocas + 1):
        modelo.train()
        momento = time.time()
        soma_perda, n_lotes = 0.0, 0
        for indices in gerar_lotes(len(X_treino), tamanho_lote, gerador):
            tensor_X = torch.from_numpy(
                np.ascontiguousarray(X_treino[indices])).to(dispositivo)
            tensor_y = torch.from_numpy(
                np.ascontiguousarray(y_treino[indices])).to(dispositivo)
            tensor_M = torch.from_numpy(
                np.ascontiguousarray(M_treino[indices])).to(dispositivo)
            logits = modelo.logits_classificacao(tensor_X, tensor_M)  # [B]
            perda = criterio(logits, tensor_y)
            otimizador.zero_grad(set_to_none=True)
            perda.backward()
            torch.nn.utils.clip_grad_norm_(modelo.parameters(), 1.0)
            otimizador.step()
            soma_perda += float(perda.detach())
            n_lotes += 1
        media = soma_perda / max(n_lotes, 1)

        probabilidades_val = prever_probabilidades(modelo, X_val, dispositivo,
                                                   mascara=M_val)
        auprc_val, auroc_val = calcular_auprc_auroc(y_val, probabilidades_val)
        historico.append({"epoca": epoca, "perda": round(media, 5),
                          "auprc_validacao": round(auprc_val, 5),
                          "auroc_validacao": round(auroc_val, 5)})
        marcador = ""
        if auprc_val > melhor_auprc + 1e-5:
            melhor_auprc, melhor_epoca = auprc_val, epoca
            melhor_estado = {c: t.detach().clone()
                             for c, t in modelo.state_dict().items()}
            epocas_sem_melhora = 0
            marcador = "  <- melhor"
        else:
            epocas_sem_melhora += 1
        print(f"  [ajuste] epoca {epoca:02d}/{epocas:02d} | perda={media:.4f} "
              f"| auprc_val={auprc_val:.4f} | auroc_val={auroc_val:.4f} "
              f"| {time.time() - momento:5.1f}s{marcador}", flush=True)
        torch.save({"estado": melhor_estado, "epoca_melhor": melhor_epoca,
                    "auprc_validacao": melhor_auprc, "historico": historico,
                    "peso_positivo": peso_positivo,
                    "configuracao": configuracao or {}},
                   caminho_checkpoint)
        if epocas_sem_melhora >= paciencia:
            print(f"  parada antecipada: sem melhora por {paciencia} epocas")
            break

    modelo.load_state_dict(melhor_estado)
    return {"melhor_epoca": melhor_epoca, "melhor_auprc_validacao": melhor_auprc,
            "peso_positivo": peso_positivo, "historico": historico}


# ----------------------------------------------------------------------------- #
# 4. Fluxo principal
# ----------------------------------------------------------------------------- #
def principal() -> None:
    analisador = argparse.ArgumentParser(
        description="Treina o TabFormer hierárquico para distress bancário (IFData)")
    # Arquitetura hierárquica (valores do config/experiment.yaml).
    analisador.add_argument("--d-field", dest="d_field", type=int, default=32)
    analisador.add_argument("--d-seq", dest="d_seq", type=int, default=64)
    analisador.add_argument("--n-cabecas-field", dest="n_cabecas_field", type=int,
                            default=4)
    analisador.add_argument("--n-cabecas-seq", dest="n_cabecas_seq", type=int,
                            default=4)
    analisador.add_argument("--camadas-field", dest="camadas_field", type=int,
                            default=1)
    analisador.add_argument("--camadas-seq", dest="camadas_seq", type=int, default=2)
    # Legados: continuam valendo como fallback em checkpoints antigos.
    analisador.add_argument("--oculto", type=int, default=128)
    analisador.add_argument("--cabecas", type=int, default=8)
    analisador.add_argument("--camadas", type=int, default=4)
    analisador.add_argument("--dropout", type=float, default=0.1)
    analisador.add_argument("--tamanho-lote", type=int, default=64)
    analisador.add_argument("--epocas-pre-treino", type=int, default=20)
    analisador.add_argument("--epocas-ajuste", type=int, default=30)
    analisador.add_argument("--taxa-mascara", type=float, default=TAXA_MASCARA)
    analisador.add_argument("--taxa-pre-treino", type=float, default=1e-3)
    analisador.add_argument("--taxa-aprendizado", type=float, default=1e-4)
    analisador.add_argument("--teto-peso-positivo", type=float, default=50.0)
    analisador.add_argument("--paciencia", type=int, default=5)
    analisador.add_argument("--dispositivo", type=str, default="auto",
                            help="auto | cpu | cuda | mps")
    analisador.add_argument("--semente", type=int, default=42)
    analisador.add_argument("--pasta-dados", type=str, default=None,
                            help="pasta com X/y/M e metadados (padrão: data/processed "
                                 "ou $TABFORMER_PASTA); use folds/fold_N no ROCV")
    analisador.add_argument("--sufixo", type=str, default="",
                            help="sufixo nos artefatos, ex.: '_sem_pre' para a ablação")
    analisador.add_argument("--pre-treino-origem", type=str, default=None,
                            help="checkpoint de pré-treino de outro fold para "
                                 "warm-start (fase 1 continua sendo executada)")
    analisador.add_argument("--sem-pre-treino", action="store_true",
                            help="ablação verdadeira: sem fase 1 e sem checkpoint — "
                                 "ajuste fino a partir de pesos aleatórios")
    analisador.add_argument("--teste-rapido", action="store_true",
                            help="subconjunto pequeno + poucas épocas (depuração)")
    argumentos = analisador.parse_args()

    pasta = os.path.abspath(argumentos.pasta_dados or PASTA_DADOS)
    caminhos = caminhos_pasta(pasta, argumentos.sufixo)
    os.makedirs(MODELOS, exist_ok=True)
    os.makedirs(METRICAS, exist_ok=True)

    inicio_total = time.time()
    torch.manual_seed(argumentos.semente)
    np.random.seed(argumentos.semente)

    print("=" * 78)
    print("TabFormer hierárquico - distress financeiro bancário (IFData 2000-2024)")
    print("=" * 78)
    print(f"  pasta de dados: {pasta}")
    if argumentos.sufixo:
        print(f"  sufixo dos artefatos: {argumentos.sufixo}")

    metadados, conjuntos = carregar_conjuntos(pasta, argumentos.teste_rapido)
    if metadados.get("modo_divisao") == "rolling_origin":
        periodos = metadados.get("periodos_fold") or {}
        print(f"  plano: {metadados.get('plano')} | "
              f"treino {periodos.get('treino')} | val {periodos.get('validacao')} | "
              f"embargo {periodos.get('embargo')} | teste {periodos.get('teste')}")
    for divisao in ("treino", "validacao", "teste"):
        X, y, M = conjuntos[divisao]
        print(f"  {divisao:10s} X={X.shape} M={M.shape} | positivos={int(y.sum()):6,d} "
              f"({y.mean():.3%}) | trimestres válidos/{linha}={M.sum(1).mean():.2f}")
    if argumentos.teste_rapido:
        print("  [MODO RÁPIDO] subconjunto estratificado + poucas épocas")

    dispositivo = escolher_dispositivo(argumentos.dispositivo)
    modelo = ModeloTabFormer(
        metadados["vocabularios"], metadados["nomes_campos"],
        oculto=argumentos.oculto, cabecas=argumentos.cabecas,
        camadas=argumentos.camadas, dropout=argumentos.dropout,
        d_field=argumentos.d_field, d_seq=argumentos.d_seq,
        n_cabecas_field=argumentos.n_cabecas_field,
        n_cabecas_seq=argumentos.n_cabecas_seq,
        camadas_field=argumentos.camadas_field,
        camadas_seq=argumentos.camadas_seq)
    modelo = modelo.to(dispositivo)
    n_parametros = sum(p.numel() for p in modelo.parameters())
    print(f"  arquitetura: d_field={modelo.d_field} d_seq={modelo.d_seq} "
          f"cabecas_field={modelo.n_cabecas_field} cabecas_seq={modelo.n_cabecas_seq} "
          f"camadas_field={modelo.camadas_field} camadas_seq={modelo.camadas_seq} "
          f"dropout={argumentos.dropout}")
    print(f"  {n_parametros:,d} parâmetros | dispositivo: {dispositivo} | "
          f"campos: {metadados['n_campos']} | horizonte: "
          f"{metadados['horizonte_dias']} dias")

    # A arquitetura vai no checkpoint para a inferência remontar o modelo sem
    # depender do JSON de métricas (inclui as novas chaves hierárquicas).
    configuracao_base = {
        "oculto": argumentos.oculto, "cabecas": argumentos.cabecas,
        "camadas": argumentos.camadas, "dropout": argumentos.dropout,
        "d_field": argumentos.d_field, "d_seq": argumentos.d_seq,
        "n_cabecas_field": argumentos.n_cabecas_field,
        "n_cabecas_seq": argumentos.n_cabecas_seq,
        "camadas_field": argumentos.camadas_field,
        "camadas_seq": argumentos.camadas_seq,
        "taxa_mascara": argumentos.taxa_mascara,
        "tamanho_lote": argumentos.tamanho_lote,
        "taxa_pre_treino": argumentos.taxa_pre_treino,
        "taxa_aprendizado": argumentos.taxa_aprendizado,
        "teto_peso_positivo": argumentos.teto_peso_positivo,
        "semente": argumentos.semente, "dispositivo": str(dispositivo),
        "n_parametros": n_parametros, "teste_rapido": argumentos.teste_rapido,
        "horizonte_dias": metadados["horizonte_dias"],
        "n_campos": metadados["n_campos"],
        "janela_k": int(metadados.get("janela_k", conjuntos["treino"][0].shape[1])),
    }

    # ------------------------------------------------ Fase 1: pré-treino
    epocas_pre = min(argumentos.epocas_pre_treino, 2) if argumentos.teste_rapido \
        else argumentos.epocas_pre_treino
    # --sem-pre-treino é ablação de verdade: nenhum checkpoint é carregado.
    if argumentos.pre_treino_origem and not argumentos.sem_pre_treino:
        origem = argumentos.pre_treino_origem
        if not os.path.exists(origem):
            raise FileNotFoundError(
                f"checkpoint de pré-treino não encontrado: {origem}")
        checkpoint_origem = torch.load(origem, map_location="cpu", weights_only=True)
        try:
            modelo.load_state_dict(checkpoint_origem["estado"])
        except RuntimeError as erro:
            print(f"  [AVISO] warm-start parcial (arquitetura diferente): {erro}")
            modelo.load_state_dict(checkpoint_origem["estado"], strict=False)
        print(f"\n[FASE 1] warm-start carregado de {origem} "
              f"(época {checkpoint_origem.get('epoca_melhor', '?')})")

    if argumentos.sem_pre_treino:
        print("\n[FASE 1] ablação: sem pré-treino, pesos aleatórios")
    else:
        print(f"\n[FASE 1] pré-treino autossupervisionado ({epocas_pre} épocas, "
              f"máscara {argumentos.taxa_mascara:.0%}) ...")
        historico_pre = fase_pre_treino(
            modelo, conjuntos["treino"][0], conjuntos["treino"][2], metadados,
            dispositivo, epocas_pre, argumentos.tamanho_lote,
            argumentos.taxa_pre_treino, argumentos.taxa_mascara,
            argumentos.semente, caminhos["pre_treino"])
        torch.save(torch.load(caminhos["pre_treino"], map_location="cpu",
                              weights_only=True),
                   caminhos["pre_treino_canonico"])
        if historico_pre:
            print(f"  perda MTF: {historico_pre[0]:.4f} -> {historico_pre[-1]:.4f}")

    # ------------------------------------------- Fase 2: ajuste fino
    epocas_ajuste = min(argumentos.epocas_ajuste, 3) if argumentos.teste_rapido \
        else argumentos.epocas_ajuste
    print(f"\n[FASE 2] ajuste fino supervisionado ({epocas_ajuste} épocas, "
          f"lr={argumentos.taxa_aprendizado:g}) ...")
    info_ajuste = fase_ajuste_fino(
        modelo, conjuntos, dispositivo, epocas_ajuste, argumentos.tamanho_lote,
        argumentos.taxa_aprendizado, argumentos.teto_peso_positivo,
        argumentos.paciencia, argumentos.semente, caminhos["classificador"],
        configuracao=configuracao_base)
    print(f"  melhor época: {info_ajuste['melhor_epoca']} "
          f"(AUPRC validação={info_ajuste['melhor_auprc_validacao']:.4f})")

    # ------------------------------------------- Avaliação final
    print("\n[AVALIAÇÃO] probabilidades e métricas ...")
    X_val, y_val, M_val = conjuntos["validacao"]
    probabilidades_val = prever_probabilidades(modelo, X_val, dispositivo,
                                               mascara=M_val)
    limiar = ajustar_limiar_f1(y_val, probabilidades_val)
    metricas_val = calcular_metricas(y_val, probabilidades_val, limiar)
    metricas_val["recall_top_1"] = recall_top_k(y_val, probabilidades_val, 0.01)
    metricas_val["recall_top_5"] = recall_top_k(y_val, probabilidades_val, 0.05)

    X_teste, y_teste, M_teste = conjuntos["teste"]
    probabilidades_teste = prever_probabilidades(modelo, X_teste, dispositivo,
                                                 mascara=M_teste)
    metricas_teste = calcular_metricas(y_teste, probabilidades_teste, limiar)
    metricas_teste["recall_top_1"] = recall_top_k(y_teste, probabilidades_teste, 0.01)
    metricas_teste["recall_top_5"] = recall_top_k(y_teste, probabilidades_teste, 0.05)

    np.savez_compressed(
        caminhos["previsoes"], y_teste=y_teste.astype(np.float32),
        p_teste=probabilidades_teste.astype(np.float32),
        y_validacao=y_val.astype(np.float32),
        p_validacao=probabilidades_val.astype(np.float32),
        limiar=np.float32(limiar))

    tempo_total = time.time() - inicio_total
    configuracao = dict(configuracao_base)
    configuracao.update({
        "epocas_pre_treino": epocas_pre, "epocas_ajuste": epocas_ajuste,
        "melhor_epoca": info_ajuste["melhor_epoca"],
        "peso_positivo": info_ajuste["peso_positivo"],
        "tempo_total_segundos": round(tempo_total, 1),
        "sem_pre_treino": bool(argumentos.sem_pre_treino),
        "pre_treino_origem": argumentos.pre_treino_origem,
        "sufixo": argumentos.sufixo,
    })
    metricas_teste["validacao"] = metricas_val
    metricas_teste["configuracao"] = configuracao
    metricas_teste["origem"] = "tabformer"
    metricas_teste["modelo"] = ("TabFormer sem pré-treino"
                                if argumentos.sem_pre_treino else
                                "TabFormer (pré-treino)")
    metricas_teste["nome_fold"] = caminhos["nome"]
    metricas_teste["modo_divisao"] = metadados.get("modo_divisao")
    metricas_teste["plano"] = metadados.get("plano")
    metricas_teste["periodos_fold"] = metadados.get("periodos_fold")
    salvar_json(caminhos["metricas"], metricas_teste)
    salvar_json(caminhos["metricas_canonica"], metricas_teste)

    # Limiar e arquitetura no checkpoint para o app Streamlit.
    checkpoint = torch.load(caminhos["classificador"], map_location="cpu",
                            weights_only=True)
    checkpoint["limiar"] = float(limiar)
    checkpoint["configuracao"] = configuracao
    torch.save(checkpoint, caminhos["classificador"])
    torch.save(checkpoint, caminhos["classificador_canonico"])

    print("\n" + "=" * 78)
    print("RESULTADO NO CONJUNTO DE TESTE")
    print("=" * 78)
    print(f"  referência (validação, n={metricas_val['n']:,d}): "
          f"AUROC={metricas_val['auroc']:.4f} | AUPRC={metricas_val['auprc']:.4f} "
          f"| F1={metricas_val['f1']:.4f}")
    print(f"  n={metricas_teste['n']:,d} | positivos={metricas_teste['positivos']:,d} "
          f"| taxa-base (AUPRC aleatória)={metricas_teste['taxa_base_auprc']:.4f}")
    print(f"  AUROC = {metricas_teste['auroc']:.4f} | "
          f"AUPRC = {metricas_teste['auprc']:.4f} "
          f"({metricas_teste['auprc'] / max(metricas_teste['taxa_base_auprc'], 1e-9):.1f}x a base)")
    print(f"  Brier = {metricas_teste['brier']:.4f} | "
          f"limiar(escolhido na validação) = {limiar:.4f}")
    print(f"  F1 = {metricas_teste['f1']:.4f} | precisao = {metricas_teste['precisao']:.4f} "
          f"| revocacao = {metricas_teste['revocacao']:.4f}")
    print(f"  Recall@Top-1% = {metricas_teste['recall_top_1']:.4f} | "
          f"Recall@Top-5% = {metricas_teste['recall_top_5']:.4f}")
    matriz = metricas_teste["matriz"]
    print(f"  matriz de confusão: VP={matriz['VP']} FP={matriz['FP']} "
          f"FN={matriz['FN']} VN={matriz['VN']}")
    print(f"  tempo total: {tempo_total / 60:.1f} min")
    print(f"\nMétricas gravadas em:\n  {caminhos['metricas']}\n"
          f"  {caminhos['metricas_canonica']}")


if __name__ == "__main__":
    principal()
