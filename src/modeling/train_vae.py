#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
03_treinar_vae.py
=================
VAE tabular para detecção de anomalias — abordagem não supervisionada do plano
de comparação com o TabFormer.

Arquitetura:
    encoder: n -> 64 -> 32 -> 16 (mu e logvar)
    decoder: 16 -> 32 -> 64 -> n
O número de entradas é lido das features (parquet com trajetórias; CSV legado
como fallback).

Treinamento:
  * SOMENTE instituições saudáveis (rotulo == 0) da partição de treino;
  * perda = MSE de reconstrução + beta * KL;
  * padronização/imputação ajustadas apenas nessas linhas de treino;
  * parada antecipada pelo MSE de reconstrução na validação saudável.

Pontuação:
  * score = MSE de reconstrução, normalizado com estatísticas da VALIDAÇÃO;
  * calibração Platt (regressão logística 1D sobre o MSE) ajustada SOMENTE na
    validação. Se não houver as duas classes ou o ajuste falhar, o Brier é
    reportado como N/A (em vez de um número enganoso);
  * θ* é escolhido maximizando F1 na validação, nunca no teste.

SAÍDAS: `metricas_vae.json` em cada fold, cópia em `outputs/metrics/` e
previsões em `outputs/metrics/previsoes_vae_<fold>.npz`.

USO
---
    python src/modeling/train_vae.py
    python src/modeling/train_vae.py --folds fold_1 --epocas 60 --beta 0.5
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
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler

RAIZ = Path(__file__).resolve().parents[2]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from config.paths import FEATURES_PANEL, FOLDS, METRICAS  # noqa: E402
from src.evaluation.metrics import (ajustar_limiar_f1, calcular_metricas,
                                    metricas_por_instituicao,
                                    recall_top_k)  # noqa: E402
from src.modeling.calibration import calibrar_platt  # noqa: E402

PASTA_DADOS_PADRAO = str(FOLDS.parent)
NOMES_FOLDS_PADRAO = ("fold_1", "fold_2", "fold_3")
DIVISOES = ("treino", "validacao", "teste")
COLUNAS_EXCLUIR = {
    "cod_inst", "cnpj", "cnpj8", "periodo", "data", "ano", "trimestre",
    "divisao", "fold", "rotulo", "rotulo_saida", "data_falencia",
    "nome_instituicao", "segmento_porte", "horizonte_dias", "janela_k",
    "semente", "n_campos", "modo_divisao", "esquema_tokens",
}
PREFIXOS_EXCLUIR = (
    "data", "periodo", "ano", "trimestre", "divisao", "fold", "rotulo",
    "cnpj", "nome", "token", "esquema", "horizonte",
)


class VAEtabular(nn.Module):
    """VAE tabular simples: n -> 64 -> 32 -> 16 -> 32 -> 64 -> n."""

    def __init__(self, n_entradas: int, latente: int = 16):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(n_entradas, 64), nn.ReLU(),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, latente), nn.ReLU(),
        )
        self.mu = nn.Linear(latente, latente)
        self.logvar = nn.Linear(latente, latente)
        self.decoder = nn.Sequential(
            nn.Linear(latente, 32), nn.ReLU(),
            nn.Linear(32, 64), nn.ReLU(),
            nn.Linear(64, n_entradas),
        )

    def reparameterizar(self, mu, logvar):
        if not self.training:
            return mu
        desvio = torch.exp(0.5 * logvar)
        return mu + desvio * torch.randn_like(desvio)

    def forward(self, x):
        representacao = self.encoder(x)
        mu = self.mu(representacao)
        logvar = self.logvar(representacao)
        z = self.reparameterizar(mu, logvar)
        return self.decoder(z), mu, logvar


# ----------------------------------------------------------------------------- #
# 0. Utilidades e dados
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


def _colunas_atributos(quadro: pl.DataFrame) -> list[str]:
    """Seleciona colunas numéricas, descartando identificadores e rótulos."""
    selecionadas = []
    for coluna in quadro.columns:
        if coluna in COLUNAS_EXCLUIR or coluna.startswith(PREFIXOS_EXCLUIR):
            continue
        if coluna.endswith("_falencia"):
            continue
        if not quadro.schema[coluna].is_numeric():
            continue
        valores = quadro[coluna].cast(pl.Float64, strict=False).to_numpy()
        if np.isfinite(valores).sum() >= 2:
            selecionadas.append(coluna)
    if not selecionadas:
        raise ValueError("Nenhuma coluna numérica de atributos encontrada.")
    return selecionadas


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
    else:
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

    colunas = _colunas_atributos(quadro)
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


def preparar_dados(partes: dict):
    """Imputação e padronização ajustadas só nas linhas saudáveis de treino."""
    X_treino, y_treino, _ = partes["treino"]
    saudaveis = y_treino == 0
    mediana = np.nanmedian(X_treino[saudaveis], axis=0)
    mediana = np.where(np.isfinite(mediana), mediana, 0.0)

    def imputar(X):
        X = X.copy()
        onde = ~np.isfinite(X)
        indices = np.where(onde)
        X[indices] = mediana[indices[1]]
        return X

    padronizador = StandardScaler()
    base = padronizador.fit_transform(imputar(X_treino[saudaveis]))
    return {
        "treino_saudavel": base,
        "validacao": padronizador.transform(imputar(partes["validacao"][0])),
        "teste": padronizador.transform(imputar(partes["teste"][0])),
    }, base.shape[1]


def erros_reconstrucao(modelo, X: np.ndarray, dispositivo,
                       tamanho_lote: int = 1024):
    """MSE por observação (média sobre os atributos)."""
    modelo.eval()
    erros = np.zeros(len(X), dtype=np.float64)
    with torch.no_grad():
        for inicio in range(0, len(X), tamanho_lote):
            lote = torch.from_numpy(
                np.ascontiguousarray(X[inicio:inicio + tamanho_lote])).to(dispositivo)
            reconstrucao, _, _ = modelo(lote)
            erro = F.mse_loss(reconstrucao, lote, reduction="none").mean(dim=1)
            erros[inicio:inicio + len(lote)] = erro.cpu().numpy()
    return erros


def gerar_lotes(n: int, tamanho: int, gerador):
    """Embaralha os índices e devolve lotes."""
    indices = gerador.permutation(n)
    for inicio in range(0, n, tamanho):
        yield indices[inicio:inicio + tamanho]


def treinar_vae(X_saudavel, X_val_saudavel, n_entradas, epocas, lote,
                taxa, beta, paciencia, semente, dispositivo):
    """Treina o VAE só com saudáveis e devolve o melhor estado."""
    torch.manual_seed(semente)
    np.random.seed(semente)
    modelo = VAEtabular(n_entradas).to(dispositivo)
    otimizador = torch.optim.AdamW(modelo.parameters(), lr=taxa, weight_decay=1e-5)
    gerador = np.random.default_rng(semente)
    melhor_perda, melhor_estado, sem_melhora = float("inf"), None, 0

    for epoca in range(1, epocas + 1):
        modelo.train()
        total, n_lotes = 0.0, 0
        for indices in gerar_lotes(len(X_saudavel), lote, gerador):
            tensor = torch.from_numpy(
                np.ascontiguousarray(X_saudavel[indices])).to(dispositivo)
            reconstrucao, mu, logvar = modelo(tensor)
            mse = F.mse_loss(reconstrucao, tensor, reduction="none").mean(dim=1)
            kl = -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(dim=1)
            perda = (mse + beta * kl).mean()
            otimizador.zero_grad(set_to_none=True)
            perda.backward()
            torch.nn.utils.clip_grad_norm_(modelo.parameters(), 5.0)
            otimizador.step()
            total += float(perda.detach())
            n_lotes += 1

        erro_val = float(np.mean(erros_reconstrucao(
            modelo, X_val_saudavel, dispositivo)))
        if erro_val < melhor_perda - 1e-5:
            melhor_perda = erro_val
            melhor_estado = {k: v.detach().clone()
                             for k, v in modelo.state_dict().items()}
            sem_melhora = 0
            destaque = "  <- melhor"
        else:
            sem_melhora += 1
            destaque = ""
        print(f"  [VAE] época {epoca:02d}/{epocas:02d} | "
              f"perda={total / max(n_lotes, 1):.4f} "
              f"| MSE_val_saudavel={erro_val:.4f}{destaque}", flush=True)
        if sem_melhora >= paciencia:
            print(f"  parada antecipada: sem melhora por {paciencia} épocas")
            break
    if melhor_estado is not None:
        modelo.load_state_dict(melhor_estado)
    return modelo, melhor_perda


def salvar_previsoes(caminho: str, partes: dict, score_val, score_teste,
                     limiar: float) -> None:
    """Grava scores/y por linha para consolidação e detecção precoce."""
    os.makedirs(os.path.dirname(os.path.abspath(caminho)), exist_ok=True)
    info_teste = partes["teste"][2]
    conteudo = {
        "y_teste": np.asarray(partes["teste"][1], dtype=np.float32),
        "p_teste": np.asarray(score_teste, dtype=np.float32),
        "y_validacao": np.asarray(partes["validacao"][1], dtype=np.float32),
        "p_validacao": np.asarray(score_val, dtype=np.float32),
        "limiar": np.float32(limiar),
    }
    for chave in ("cod_inst", "periodo", "data", "data_falencia"):
        if chave in info_teste:
            conteudo[chave] = np.asarray(info_teste[chave]).astype(str)
    np.savez_compressed(caminho, **conteudo)


# ----------------------------------------------------------------------------- #
# 3. Fluxo principal
# ----------------------------------------------------------------------------- #
def main() -> None:
    analisador = argparse.ArgumentParser(
        description="VAE tabular para distress bancário (ROCV)")
    analisador.add_argument("--pasta-dados", type=str, default=PASTA_DADOS_PADRAO)
    analisador.add_argument("--parquet", type=str, default=str(FEATURES_PANEL))
    analisador.add_argument("--folds", nargs="+", default=list(NOMES_FOLDS_PADRAO))
    analisador.add_argument("--epocas", type=int, default=60)
    analisador.add_argument("--lote", type=int, default=512)
    analisador.add_argument("--taxa", type=float, default=1e-3)
    analisador.add_argument("--beta", type=float, default=1.0,
                            help="peso da divergência KL (beta-VAE)")
    analisador.add_argument("--paciencia", type=int, default=10)
    analisador.add_argument("--semente", type=int, default=42)
    analisador.add_argument("--dispositivo", type=str, default="auto",
                            help="auto | cpu | cuda | mps")
    argumentos = analisador.parse_args()

    if argumentos.dispositivo == "auto":
        dispositivo = torch.device(
            "cuda" if torch.cuda.is_available() else
            "mps" if getattr(torch.backends, "mps", None) and
            torch.backends.mps.is_available() else "cpu")
    else:
        dispositivo = torch.device(argumentos.dispositivo)
    os.makedirs(METRICAS, exist_ok=True)

    print("=" * 78)
    print("VAE TABULAR — detecção de anomalias (ROCV, θ* na validação)")
    print("=" * 78)
    print(f"  dispositivo: {dispositivo} | beta={argumentos.beta}")

    for nome_fold in argumentos.folds:
        print("\n" + "=" * 78)
        print(f"FOLD: {nome_fold}")
        print("=" * 78)
        partes, campos = carregar_fold(argumentos.pasta_dados, nome_fold,
                                       argumentos.parquet)
        dados, n_entradas = preparar_dados(partes)
        print(f"  {len(campos)} atributos | treino saudáveis="
              f"{len(dados['treino_saudavel']):,d} "
              f"| val={len(partes['validacao'][1]):,d} "
              f"({int(partes['validacao'][1].sum()):,} positivos) "
              f"| teste={len(partes['teste'][1]):,d} "
              f"({int(partes['teste'][1].sum()):,} positivos)")

        inicio = time.time()
        modelo, erro_val = treinar_vae(
            dados["treino_saudavel"],
            dados["validacao"][partes["validacao"][1] == 0],
            n_entradas, argumentos.epocas, argumentos.lote, argumentos.taxa,
            argumentos.beta, argumentos.paciencia, argumentos.semente,
            dispositivo)

        # Normalização com estatísticas da VALIDAÇÃO (nunca do teste).
        erros_val = erros_reconstrucao(modelo, dados["validacao"], dispositivo)
        minimo, maximo = float(erros_val.min()), float(erros_val.max())
        intervalo = max(maximo - minimo, 1e-12)

        def normalizar(erros):
            return np.clip((erros - minimo) / intervalo, 0.0, 1.0)

        score_val = normalizar(erros_val)
        score_teste = normalizar(
            erros_reconstrucao(modelo, dados["teste"], dispositivo))

        y_val = partes["validacao"][1]
        # Calibração 1D do MSE: só na validação; sem duas classes -> Brier N/A.
        calibrado = len(np.unique(y_val)) >= 2
        if calibrado:
            p_val = calibrar_platt(y_val, score_val, score_val)
            p_teste = calibrar_platt(y_val, score_val, score_teste)
            calibrado = (np.isfinite(p_val).all() and np.isfinite(p_teste).all()
                         and len(np.unique(p_val)) >= 2)
        if calibrado:
            limiar = ajustar_limiar_f1(y_val, p_val)
            metricas = calcular_metricas(partes["teste"][1], p_teste, limiar)
            metricas["calibracao"] = "Platt (MSE -> probabilidade, ajuste na validação)"
            scores_para_previsao = p_teste
            scores_val_para_previsao = p_val
            brier_texto = f"{metricas['brier']:.4f}"
        else:
            limiar = ajustar_limiar_f1(y_val, score_val)
            metricas = calcular_metricas(partes["teste"][1], score_teste, limiar)
            metricas["brier"] = None
            metricas["brier_observacao"] = "N/A — sem calibração (validação com classe única)"
            metricas["calibracao"] = "nenhuma"
            scores_para_previsao = score_teste
            scores_val_para_previsao = score_val
            brier_texto = "N/A"

        metricas["recall_top_1"] = recall_top_k(
            partes["teste"][1], scores_para_previsao, 0.01)
        metricas["recall_top_5"] = recall_top_k(
            partes["teste"][1], scores_para_previsao, 0.05)
        info_teste = partes["teste"][2]
        if "cod_inst" in info_teste:
            metricas["deteccao_instituicoes"] = metricas_por_instituicao(
                info_teste["cod_inst"],
                y_verdadeiro=partes["teste"][1],
                alerta=scores_para_previsao >= limiar,
                data=info_teste.get("data", info_teste.get("periodo")),
                data_falencia=info_teste.get("data_falencia"))
        metricas["tempo_segundos"] = round(time.time() - inicio, 1)
        metricas["configuracao"] = {
            "arquitetura": [n_entradas, 64, 32, 16, 32, 64, n_entradas],
            "epocas": argumentos.epocas, "beta": argumentos.beta,
            "semente": argumentos.semente,
            "erro_validacao_saudavel": round(erro_val, 6),
            "limiar": round(float(limiar), 6),
        }
        metricas["origem"] = "vae"
        metricas["modelo"] = "VAE tabular"
        metricas["nome_fold"] = nome_fold

        salvar_previsoes(
            str(METRICAS / f"previsoes_vae_{nome_fold}.npz"),
            partes, scores_val_para_previsao, scores_para_previsao, limiar)
        print(f"  VAE: AUPRC={metricas['auprc']:.4f} AUROC={metricas['auroc']:.4f} "
              f"Brier={brier_texto} F1={metricas['f1']:.4f} "
              f"θ={limiar:.4f} ({metricas['tempo_segundos']}s)")

        caminho_fold = os.path.join(argumentos.pasta_dados, "folds", nome_fold,
                                    "metricas_vae.json")
        salvar_json(caminho_fold, metricas)
        salvar_json(str(METRICAS / f"metricas_vae_{nome_fold}.json"), metricas)
        print(f"  gravado: {caminho_fold}")

    print("\nConcluído. Rode src/evaluation/build_reports.py para as tabelas finais.")


if __name__ == "__main__":
    main()
