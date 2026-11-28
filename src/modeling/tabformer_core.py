#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
src/modeling/tabformer_core.py
===================
Núcleo compartilhado do TabFormer (modelo, tokens, métricas e inferência).

Este módulo existe para **não duplicar** o Transformer e o esquema de tokens
entre os scripts de linha de comando e o aplicativo Streamlit:

  * `src/features/build_dataset.py`  -> disco: `ajustar_e_discretizar`
  * `src/modeling/train_tabformer.py` -> modelo, máscara PEM, métricas, limiar
  * `app/pagina_tabformer.py`        -> `carregar_classificador` + previsão

CONVENÇÃO DE TOKENS (idêntica à gravada em `metadados.json`)
------------------------------------------------------------
    0          -> ausente (campo sem valor naquele período)
    1          -> [MASK] (só no pré-treino; nunca aparece em treino/teste)
    2..(n+1)   -> faixas de quantis (n = nº de faixas ajustadas no treino)
    trimestre  -> 2..5 para 1º..4º trimestre (campo categórico)

VARIÁVEL DE AMBIENTE
--------------------
    TABFORMER_PASTA -> troca a pasta de artefatos (útil para testes isolados);
                       por padrão usa `data/processed`.
"""
from __future__ import annotations

import json
import os

import numpy as np
import polars as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
# As métricas e o limiar são definidos UMA única vez em `src/evaluation/metrics.py`,
# para que TabFormer, baselines e VAE usem exatamente o mesmo cálculo.
from src.evaluation.metrics import (ajustar_limiar_f1, calcular_auprc_auroc,
                                    calcular_metricas)

# A raiz do projeto é o pai de `src/`, conforme `config/paths.py`.
RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PASTA_PADRAO = os.path.join(RAIZ, "data", "processed")

TOKEN_AUSENTE, TOKEN_MASCARA = 0, 1
TAXA_MASCARA = 0.15     # fração de campos mascarados na fase 1 (PEM)
EPS_DENOMINADOR = 1e-6  # limiar de denominador nos índices financeiros


def pasta_dados(padrao: str | None = None) -> str:
    """Pasta dos artefatos do TabFormer (respeita `TABFORMER_PASTA`)."""
    return os.environ.get("TABFORMER_PASTA") or padrao or PASTA_PADRAO


# ----------------------------------------------------------------------------- #
# 1. Modelo TabFormer HIERÁRQUICO (Padhi et al., 2021)
# ----------------------------------------------------------------------------- #
class ModeloTabFormer(nn.Module):
    """TabFormer com dois níveis de Transformer.

    Nível 1 (Field Transformer): roda uma vez por trimestre e produz um estado
    por campo; o estado do token `[CLS_field]` resume aquele trimestre.
    Nível 2 (Sequence Transformer): roda sobre os K trimestres, com máscara de
    padding, e produz **uma única predição por sequência** — nunca uma predição
    por campo nem por trimestre.

    Formatos aceitos:
        tokens [B, K, F] e máscara M [B, K] (K > 1, caso normal);
        tokens [B, F] (K = 1 implícito, compatibilidade com o modelo antigo).
    """

    def __init__(self, vocabularios: dict[str, int], nomes_campos: list[str],
                 oculto: int = 128, cabecas: int = 8, camadas: int = 4,
                 dropout: float = 0.15,
                 d_field: int | None = None, d_seq: int | None = None,
                 n_cabecas_field: int | None = None,
                 n_cabecas_seq: int | None = None,
                 camadas_field: int | None = None,
                 camadas_seq: int | None = None):
        super().__init__()
        self.nomes_campos = list(nomes_campos)
        self.vocabularios = {c: int(vocabularios[c]) for c in self.nomes_campos}
        # Argumentos antigos (oculto/cabecas/camadas) continuam valendo como
        # fallback para checkpoints e chamadas legadas.
        self.d_field = int(d_field or oculto)
        self.d_seq = int(d_seq or oculto)
        self.n_cabecas_field = int(n_cabecas_field or min(cabecas, self.d_field))
        self.n_cabecas_seq = int(n_cabecas_seq or min(cabecas, self.d_seq))
        self.camadas_field = int(camadas_field or camadas)
        self.camadas_seq = int(camadas_seq or camadas)
        n_campos = len(self.nomes_campos)

        self.embeddings_campos = nn.ModuleList([
            nn.Embedding(self.vocabularios[c], self.d_field)
            for c in self.nomes_campos])
        self.token_cls_field = nn.Parameter(torch.zeros(1, 1, 1, self.d_field))
        self.posicao_campo = nn.Parameter(
            torch.zeros(1, 1, n_campos + 1, self.d_field))
        camada_campo = nn.TransformerEncoderLayer(
            d_model=self.d_field, nhead=self.n_cabecas_field,
            dim_feedforward=4 * self.d_field, dropout=dropout,
            activation="gelu", batch_first=True, norm_first=True)
        self.codificador_campo = nn.TransformerEncoder(
            camada_campo, num_layers=self.camadas_field,
            enable_nested_tensor=False)
        self.norm_campo = nn.LayerNorm(self.d_field)

        self.proj_campo_seq = nn.Linear(self.d_field, self.d_seq)
        self.proj_seq_campo = nn.Linear(self.d_seq, self.d_field)
        # Posição temporal: índices 8-K..7, então o último trimestre é sempre 7.
        self.posicao_tempo = nn.Embedding(8, self.d_seq)
        camada_seq = nn.TransformerEncoderLayer(
            d_model=self.d_seq, nhead=self.n_cabecas_seq,
            dim_feedforward=4 * self.d_seq, dropout=dropout,
            activation="gelu", batch_first=True, norm_first=True)
        self.codificador_seq = nn.TransformerEncoder(
            camada_seq, num_layers=self.camadas_seq,
            enable_nested_tensor=False)
        self.norm_seq = nn.LayerNorm(self.d_seq)

        self.cabeca_classificacao = nn.Sequential(
            nn.Linear(self.d_seq, self.d_seq), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(self.d_seq, 1))
        self.dropout = nn.Dropout(dropout)
        self._inicializar_pesos()

    def _inicializar_pesos(self) -> None:
        for embedding in self.embeddings_campos:
            nn.init.normal_(embedding.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.token_cls_field, std=0.02)
        nn.init.normal_(self.posicao_campo, std=0.02)
        nn.init.normal_(self.posicao_tempo.weight, std=0.02)
        for modulo in self.modules():
            if isinstance(modulo, nn.Linear):
                nn.init.xavier_uniform_(modulo.weight)
                if modulo.bias is not None:
                    nn.init.zeros_(modulo.bias)

    def forward(self, tokens: torch.Tensor, mascara: torch.Tensor | None = None):
        """Devolve `(estados_seq, estados_campos)`.

        estados_seq    : [B, K, d_seq]
        estados_campos : [B, K, F, d_field] (já com o contexto temporal somado)
        """
        if tokens.ndim == 2:
            tokens = tokens.unsqueeze(1)
        batch, k, n_campos = tokens.shape
        if mascara is None:
            mascara = torch.ones(batch, k, dtype=torch.bool, device=tokens.device)
        mascara = mascara.to(dtype=torch.bool)

        # ---- Nível 1: um Field Transformer por trimestre --------------------
        emb_campos = torch.stack(
            [self.embeddings_campos[i](tokens[:, :, i])
             for i in range(n_campos)], dim=2)  # [B,K,F,d_field]
        cls = self.token_cls_field.expand(batch, k, 1, -1)
        sequencia_campo = torch.cat([cls, emb_campos], dim=2) + self.posicao_campo
        sequencia_campo = self.dropout(self.norm_campo(sequencia_campo))
        estados = self.codificador_campo(
            sequencia_campo.reshape(batch * k, n_campos + 1, self.d_field))
        estados = estados.reshape(batch, k, n_campos + 1, self.d_field)
        h_tri = estados[:, :, 0]                       # [B,K,d_field]
        estados_campos = estados[:, :, 1:]             # [B,K,F,d_field]

        # ---- Nível 2: Sequence Transformer sobre os K trimestres ----------
        indice_tempo = torch.arange(8 - k, 8, device=tokens.device)
        sequencia_seq = (self.proj_campo_seq(h_tri)
                         + self.posicao_tempo(indice_tempo))
        sequencia_seq = self.dropout(self.norm_seq(sequencia_seq))
        estados_seq = self.codificador_seq(
            sequencia_seq, src_key_padding_mask=(~mascara))
        # O contexto temporal volta para os estados de campo (usado no MTF).
        contexto = self.proj_seq_campo(estados_seq).unsqueeze(2)
        estados_campos = estados_campos + contexto
        return estados_seq, estados_campos

    def logits_classificacao(self, tokens: torch.Tensor,
                             mascara: torch.Tensor | None = None) -> torch.Tensor:
        """UM logit por sequência, lido do último trimestre válido (M==1)."""
        estados_seq, _ = self.forward(tokens, mascara)
        batch = estados_seq.size(0)
        if mascara is None:
            mascara = torch.ones(batch, estados_seq.size(1), dtype=torch.bool,
                                 device=estados_seq.device)
        ultimo = mascara.to(dtype=torch.long).sum(dim=1).clamp(min=1) - 1
        indice = torch.arange(batch, device=estados_seq.device)
        estado_final = estados_seq[indice, ultimo]
        return self.cabeca_classificacao(estado_final).squeeze(-1)  # [B]

    def logits_mtf(self, estados_campos: torch.Tensor,
                   indice_campo: int) -> torch.Tensor:
        """Logits de reconstrução do campo: [B, K, vocabulário do campo]."""
        return F.linear(estados_campos[:, :, indice_campo, :],
                        self.embeddings_campos[indice_campo].weight)


def escolher_dispositivo(preferido: str = "auto") -> torch.device:
    """Resolve o dispositivo (CPU/CUDA/MPS)."""
    if preferido != "auto":
        return torch.device(preferido)
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ----------------------------------------------------------------------------- #
# 2. Amostragem e máscara (pré-treino autossupervisionado)
# ----------------------------------------------------------------------------- #
def gerar_lotes(n_linhas: int, tamanho_lote: int, gerador: np.random.Generator):
    """Índices embaralhados, entregues em lotes de tamanho fixo."""
    indices = gerador.permutation(n_linhas)
    for inicio in range(0, n_linhas, tamanho_lote):
        yield indices[inicio:inicio + tamanho_lote]


def aplicar_mascara(tokens: np.ndarray, nomes_campos: list[str],
                    vocabularios: dict[str, int], gerador: np.random.Generator,
                    taxa: float = TAXA_MASCARA,
                    mascara_tempo: np.ndarray | None = None):
    """Esquema BERT (80% [MASK], 10% aleatório, 10% inalterado) para [B,K,F].

    Respeita a máscara temporal: só mascarar campos de trimestres com M==1 e
    cujo token não seja TOKEN_AUSENTE. Aceita também tokens 2D (K=1 implícito).
    Devolve `(entrada_mascarada, alvos)`; os alvos valem -100 fora das posições
    mascaradas, para serem ignorados pela perda de entropia cruzada.
    """
    achatado = tokens.ndim == 2
    if achatado:
        tokens = tokens[:, None, :]
    alvos = np.full(tokens.shape, -100, dtype=np.int64)
    entrada = tokens.copy()
    n, k, _ = tokens.shape
    tempo = (np.ones((n, k), dtype=bool) if mascara_tempo is None
             else mascara_tempo.astype(bool))
    for i, campo in enumerate(nomes_campos):
        coluna = tokens[:, :, i]
        elegiveis = np.argwhere((coluna != TOKEN_AUSENTE) & tempo)
        if elegiveis.size == 0:
            continue
        n_mascarar = int(round(elegiveis.shape[0] * taxa))
        if n_mascarar == 0:
            continue
        escolhidos = gerador.choice(elegiveis.shape[0], size=n_mascarar,
                                    replace=False)
        linhas, trimestres = elegiveis[escolhidos].T
        alvos[linhas, trimestres, i] = coluna[linhas, trimestres]
        sorteio = gerador.random(n_mascarar)
        para_mascara = sorteio < 0.80
        para_aleatorio = (sorteio >= 0.80) & (sorteio < 0.90)
        entrada[linhas[para_mascara], trimestres[para_mascara], i] = TOKEN_MASCARA
        if para_aleatorio.any():
            entrada[linhas[para_aleatorio], trimestres[para_aleatorio], i] = (
                gerador.integers(2, vocabularios[campo],
                                 size=int(para_aleatorio.sum())))
    if achatado:
        return entrada[:, 0, :], alvos[:, 0, :]
    return entrada, alvos


# ----------------------------------------------------------------------------- #
# 3. Avaliação e inferência
# ----------------------------------------------------------------------------- #
@torch.no_grad()
def prever_probabilidades(modelo: ModeloTabFormer, X: np.ndarray,
                          dispositivo: torch.device,
                          mascara: np.ndarray | None = None,
                          tamanho_lote: int = 4096) -> np.ndarray:
    """Probabilidades de distress: UMA por sequência (amostra), não por campo."""
    modelo.eval()
    probabilidades = np.empty(len(X), dtype=np.float32)
    for inicio in range(0, len(X), tamanho_lote):
        lote = torch.from_numpy(np.ascontiguousarray(X[inicio:inicio + tamanho_lote]))
        lote = lote.to(dispositivo)
        mascara_lote = None
        if mascara is not None:
            mascara_lote = torch.from_numpy(
                np.ascontiguousarray(mascara[inicio:inicio + tamanho_lote])
            ).to(dispositivo)
        logits = modelo.logits_classificacao(lote, mascara_lote)
        probabilidades[inicio:inicio + len(lote)] = torch.sigmoid(logits).cpu().numpy()
    return probabilidades


# `ajustar_limiar_f1`, `calcular_metricas` e `calcular_auprc_auroc`: definições
# únicas em `src/evaluation/metrics.py` (importadas no topo deste arquivo).


# ----------------------------------------------------------------------------- #
# 4. Discretização por quantis (esquema de tokens)
# ----------------------------------------------------------------------------- #
TOKEN_ZERO_EXATO, LIMIAR_ZERO_EXATO = 2, 1e-9


def discretizar_valores(valores: np.ndarray, limites: np.ndarray,
                         n_faixas: int, mediana: float,
                         zero_reservado: bool = False) -> np.ndarray:
    """Converte valores contínuos em tokens; 0 quando ausente.

    Esquema padrão: tokens 2..(n+1) por faixas de quantis. A imputação pela
    mediana posiciona o valor na faixa; não finitos (NaN/inf) ficam com o
    token AUSENTE (0). Com `zero_reservado=True`, o valor exatamente 0
    (|x| <= 1e-9) ganha o token 2 e as faixas deslocam +1 (3..(n+2)); o
    vocabulário do campo cresce em 1. Neutraliza empates de quantis em
    rubricas esparsas (ex.: PDD zerada em boa parte do mercado).
    """
    valores = np.asarray(valores, dtype=np.float64)
    finitos = np.isfinite(valores)
    imputados = np.where(finitos, valores, mediana)
    codigos = np.searchsorted(limites, imputados, side="right").astype(np.int64) + 2
    if zero_reservado:
        zeros = finitos & (np.abs(valores) <= LIMIAR_ZERO_EXATO)
        codigos = np.clip(codigos + 1, 3, n_faixas + 2)
        codigos = np.where(zeros, TOKEN_ZERO_EXATO, codigos)
    else:
        codigos = np.clip(codigos, 2, n_faixas + 1)
    # O token AUSENTE (0) é atribuído DEPOIS do clip. Fazê-lo antes faria com
    # que np.clip convertesse 0 em 2, destruindo a distinção entre ausente e
    # a menor faixa válida — exatamente o vazamento corrigido aqui.
    codigos[~finitos] = TOKEN_AUSENTE
    return codigos.astype(np.int16)


def _tokens_categorico(serie: pl.Series, n_categorias: int) -> np.ndarray:
    """Categorias inteiras 1..C -> tokens 2..C+1 (0 quando fora da faixa)."""
    valores = serie.cast(pl.Int64, strict=False).to_numpy()
    codigos = np.where(np.isin(valores, np.arange(1, n_categorias + 1)),
                       valores + 1, TOKEN_AUSENTE)
    return codigos.astype(np.int16)
def _tokens_do_trimestre(serie: pl.Series) -> np.ndarray:
    """Trimestre 1..4 -> tokens 2..5 (categórico, sem faixas)."""
    trimestre = serie.cast(pl.Int64).to_numpy()
    codigos = np.where(np.isin(trimestre, (1, 2, 3, 4)),
                       trimestre + 1, TOKEN_AUSENTE)
    return codigos.astype(np.int16)


def ajustar_e_discretizar(quadro: pl.DataFrame, campos_numericos: list[str],
                           faixas: int, coluna_divisao: str = "divisao",
                           valor_treino: str = "treino",
                           campos_categoricos: list[str] | None = None,
                           categorias: dict[str, int] | None = None,
                           token_zero: bool = False,
                           ) -> tuple[dict[str, np.ndarray], dict]:
    """Ajusta os limites (SOMENTE no treino) e tokeniza TODAS as linhas.

    Devolve (tokens por campo, metadados dos campos). Campos categóricos
    (valores inteiros 1..C) vão para tokens 2..C+1 sem faixas de quantis.
    Com `token_zero=True`, o valor numérico 0 exato (|x| <= 1e-9) ganha o
    token reservado 2 e os quantis valem só para a cauda estritamente positiva;
    cada campo registra `zero_reservado: True` nos metadados.
    """
    marcador = (quadro[coluna_divisao] == valor_treino).to_numpy()
    if not marcador.any():
        raise ValueError("Divisão de treino vazia: não há como ajustar as faixas.")

    tokens: dict[str, np.ndarray] = {"trimestre": _tokens_do_trimestre(quadro["trimestre"])}
    campos_meta: dict[str, dict] = {"trimestre": {"tipo": "categorico", "n_faixas": 4}}

    _cats = set(campos_categoricos or [])
    _ncats = dict(categorias or {})
    for campo in sorted(_cats):
        ncat = int(_ncats.get(campo, 0))
        if ncat < 2:
            raise ValueError(f"campo categórico '{campo}' precisa de C>=2.")
        tokens[campo] = _tokens_categorico(quadro[campo], ncat)
        campos_meta[campo] = {"tipo": "categorico", "n_faixas": ncat}

    for campo in campos_numericos:
        if campo in _cats:
            continue
        valores = quadro[campo].cast(pl.Float64).to_numpy()
        no_treino = valores[marcador]
        no_treino = no_treino[np.isfinite(no_treino)]
        if token_zero:
            no_treino = no_treino[np.abs(no_treino) > LIMIAR_ZERO_EXATO]
        if no_treino.size == 0:
            limites = np.array([], dtype=np.float64)
        else:
            quantis = np.linspace(0.0, 1.0, faixas + 1)[1:-1]
            limites = np.unique(np.quantile(no_treino, quantis))
        mediana = float(np.median(no_treino)) if no_treino.size else 0.0
        n_faixas = int(limites.size) + 1
        tokens[campo] = discretizar_valores(valores, limites, n_faixas, mediana,
                                            zero_reservado=token_zero)
        campos_meta[campo] = {
            "tipo": "numerico",
            "n_faixas": n_faixas,
            "limites": [float(x) for x in limites],
            "mediana_imputacao": mediana,
            "zero_reservado": bool(token_zero),
        }
    return tokens, campos_meta







def montar_sequencias(tokens_div: np.ndarray, rotulos_div: np.ndarray,
                      janela_k: int = 4,
                      periodos_div: np.ndarray | None = None,
                      cod_inst_div: np.ndarray | None = None
                      ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Monta sequências de K trimestres **sem achatar nem repetir rótulos**.

    Para cada posição ``t`` (uma predição, um rótulo) devolve a janela
    ``[t-K+1..t]``. A janela só é válida se as K linhas pertencerem à **mesma
    instituição** (``cod_inst_div[pos] == cod_inst_div[prox]``) e os trimestres
    forem consecutivos (diferença de 1, detectada pelos tokens de trimestre e,
    quando informado, pelo período ``AAAAMM``). Posições inválidas viram token 0
    e recebem máscara 0.

    Devolve ``(X_seq [N, K, F], y_seq [N], M_seq [N, K])`` com ``N`` igual ao
    número de rótulos de entrada. ``cod_inst_div`` é opcional para manter
    compatibilidade com chamadas antigas; sem ele a checagem de instituição é
    pulada (a de trimestre continua).
    """
    janela_k = max(1, int(janela_k))
    rotulos = np.asarray(rotulos_div).reshape(len(tokens_div)).astype(np.int8)
    n, n_campos = tokens_div.shape
    if janela_k == 1:
        return (tokens_div.astype(np.int16), rotulos,
                np.ones((n, 1), dtype=np.int8))

    periodos = (np.zeros(n, dtype=np.int64) if periodos_div is None
                else np.asarray(periodos_div).reshape(n))
    codigos = (None if cod_inst_div is None
               else np.asarray(cod_inst_div).reshape(n))
    tri = tokens_div[:, 0].astype(np.int64) - 1  # tokens 2..5 -> trimestres 1..4

    def passo_periodo_valido(anterior: int, proximo: int) -> bool:
        """Valida o salto de período; aceita AAAAMM (3 meses) e códigos legados."""
        if not anterior or not proximo:
            return True  # sem período informado, decide só o token de trimestre
        atual, seguinte = int(anterior), int(proximo)
        if 10000 <= atual <= 999999 and 10000 <= seguinte <= 999999:
            delta_meses = ((seguinte // 100 - atual // 100) * 12
                           + (seguinte % 100 - atual % 100))
            return delta_meses in (1, 2, 3)
        return seguinte - atual in (1, 2, 3, 88, 89, 90, 91)

    saidas = np.zeros((n, janela_k, n_campos), dtype=np.int16)
    mascaras = np.zeros((n, janela_k), dtype=np.int8)
    for fim in range(n):
        blocos: list[np.ndarray] = []
        validos: list[int] = []
        for recuo in range(janela_k - 1, -1, -1):
            pos = fim - recuo
            valido = pos >= 0
            if valido and recuo < janela_k - 1:
                prox = pos + 1
                mesma_instituicao = (codigos is None
                                     or codigos[pos] == codigos[prox])
                trimestres_validos = tri[pos] in (1, 2, 3, 4) and tri[prox] in (1, 2, 3, 4)
                passo_trimestre = (trimestres_validos
                                   and (tri[prox] - tri[pos]) % 4 == 1)
                valido = (mesma_instituicao and passo_trimestre
                          and passo_periodo_valido(periodos[pos], periodos[prox]))
            blocos.append(tokens_div[pos] if valido
                          else np.zeros(n_campos, dtype=np.int16))
            validos.append(1 if valido else 0)
        saidas[fim] = np.stack(blocos).astype(np.int16)
        mascaras[fim] = np.asarray(validos, dtype=np.int8)
    return saidas, rotulos, mascaras

def tokens_do_quadro(quadro: pl.DataFrame, campos_numericos: list[str],
                     metadados: dict) -> np.ndarray:
    """Tokeniza um quadro novo usando os limites JÁ gravados em `metadados`.

    Usado na inferência (Streamlit): garante exatamente o mesmo esquema de
    tokens do treino, sem reajustar faixas.
    """
    colunas = [_tokens_do_trimestre(quadro["trimestre"])]
    for campo in campos_numericos:
        info = metadados["campos"][campo]
        limites = np.asarray(info["limites"], dtype=np.float64)
        valores = quadro[campo].cast(pl.Float64).to_numpy()
        colunas.append(discretizar_valores(valores, limites, int(info["n_faixas"]),
                                           float(info["mediana_imputacao"]),
                                           zero_reservado=bool(info.get(
                                               "zero_reservado", False))))
    return np.stack(colunas, axis=1)


# ----------------------------------------------------------------------------- #
# 5. Carregamento de artefatos treinados
# ----------------------------------------------------------------------------- #
def _caminho_metadados(pasta: str) -> str:
    """Metadados canônicos (`metadata.json`), com fallback legado."""
    canonico = os.path.join(pasta, "metadata.json")
    if os.path.exists(canonico):
        return canonico
    legado = os.path.join(pasta, "metadados.json")
    return legado if os.path.exists(legado) else canonico


def carregar_metadados(caminho: str | None = None) -> dict:
    """Lê `metadata.json` (campos, vocabulários, divisão, contadores)."""
    caminho = caminho or _caminho_metadados(pasta_dados())
    with open(caminho, encoding="utf-8") as arquivo:
        return json.load(arquivo)


def carregar_metricas(caminho: str | None = None) -> dict | None:
    """Lê `metricas_teste.json` (None se o treino ainda não terminou)."""
    caminho = caminho or os.path.join(pasta_dados(), "metricas_teste.json")
    if not os.path.exists(caminho):
        return None
    with open(caminho, encoding="utf-8") as arquivo:
        return json.load(arquivo)


def carregar_classificador(caminho: str | None = None, pasta: str | None = None,
                           dispositivo: torch.device | None = None):
    """Carrega o classificador treinado.

    Devolve `(modelo, metadados, limiar, informacoes)`. A arquitetura vem do
    próprio checkpoint; se ele for antigo (sem `configuracao`), cai para o
    `metricas_teste.json`.
    """
    pasta = pasta or pasta_dados()
    caminho = caminho or os.path.join(pasta, "tabformer_classificador.pt")
    if not os.path.exists(caminho):
        raise FileNotFoundError(
            f"Classificador não encontrado em {caminho}. Treine com "
            "`python -m src.modeling.train_tabformer` ou pela aba 'Treinar' do app.")

    metadados = carregar_metadados(_caminho_metadados(pasta))
    checkpoint = torch.load(caminho, map_location="cpu", weights_only=True)
    configuracao = dict(checkpoint.get("configuracao") or {})
    metricas = carregar_metricas(os.path.join(pasta, "metricas_teste.json")) or {}
    if not configuracao:
        configuracao = dict(metricas.get("configuracao") or {})

    # A arquitetura hierárquica é lida da configuração salva no checkpoint.
    # Para checkpoints antigos, os valores padrão restauram o modelo legado.
    modelo = ModeloTabFormer(
        metadados["vocabularios"], metadados["nomes_campos"],
        oculto=int(configuracao.get("oculto", 128)),
        cabecas=int(configuracao.get("cabecas", 8)),
        camadas=int(configuracao.get("camadas", 4)),
        dropout=float(configuracao.get("dropout", 0.15)),
        d_field=configuracao.get("d_field"),
        d_seq=configuracao.get("d_seq"),
        n_cabecas_field=configuracao.get("n_cabecas_field"),
        n_cabecas_seq=configuracao.get("n_cabecas_seq"),
        camadas_field=configuracao.get("camadas_field"),
        camadas_seq=configuracao.get("camadas_seq"))
    modelo.load_state_dict(checkpoint["estado"])
    dispositivo = dispositivo or escolher_dispositivo("auto")
    modelo = modelo.to(dispositivo).eval()

    limiar = float(checkpoint.get("limiar", metricas.get("limiar", 0.5)))
    informacoes = {
        "epoca_melhor": checkpoint.get("epoca_melhor"),
        "auprc_validacao": checkpoint.get("auprc_validacao"),
        "peso_positivo": checkpoint.get("peso_positivo"),
        "historico": checkpoint.get("historico", []),
        "configuracao": configuracao,
        "dispositivo": str(dispositivo),
    }
    return modelo, metadados, limiar, informacoes
