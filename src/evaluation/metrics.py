# -*- coding: utf-8 -*-
"""
metricas_comuns.py
==================
Definições ÚNICAS de métricas e do limiar de decisão usadas por TODOS os
modelos do projeto (TabFormer, Logit, Random Forest, LightGBM e VAE).

Fica separado de `tabformer_nucleo.py` para que os baselines e o VAE possam
calcular as mesmas métricas sem precisar importar PyTorch.

Regra metodológica (comum aos dois planos do professor):
    O limiar theta* é escolhido SOMENTE na validação do fold, maximizando F1,
    e aplicado cegamente no teste. Nenhuma métrica do teste entra na escolha.

Além das métricas clássicas, há duas avaliações complementares:
    * `recall_top_k` — Recall@Top-1% e Recall@Top-5% (operação de alerta
      limitada a uma fração pequena do portfólio);
    * `metricas_por_instituicao` — quantas instituições falidas foram
      sinalizadas ao menos um trimestre ANTES da entrada em regime especial.
"""
from __future__ import annotations

import math

import numpy as np
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score,
                             precision_recall_curve, roc_auc_score)


def ajustar_limiar_f1(y_verdadeiro: np.ndarray,
                      probabilidades: np.ndarray) -> float:
    """Limiar que maximiza o F1 na validação (escolhido fora do teste)."""
    y_verdadeiro = np.asarray(y_verdadeiro)
    probabilidades = np.asarray(probabilidades)
    if len(np.unique(y_verdadeiro)) < 2:
        # Sem as duas classes, qualquer limiar daria F1 degenerado: usa 0,5.
        return 0.5
    precisao, revocacao, limiares = precision_recall_curve(y_verdadeiro,
                                                             probabilidades)
    f1 = 2 * precisao * revocacao / np.maximum(precisao + revocacao, 1e-12)
    indice = int(np.argmax(f1[:-1]))
    return float(limiares[indice])


def calcular_auprc_auroc(y_verdadeiro: np.ndarray,
                         probabilidades: np.ndarray) -> tuple[float, float]:
    """Devolve (AUPRC, AUROC) — usado também para selecionar épocas/hiperparâmetros."""
    y_verdadeiro = np.asarray(y_verdadeiro)
    probabilidades = np.asarray(probabilidades)
    if len(np.unique(y_verdadeiro)) < 2:
        return float(y_verdadeiro.mean()), 0.5
    return (float(average_precision_score(y_verdadeiro, probabilidades)),
            float(roc_auc_score(y_verdadeiro, probabilidades)))


def calcular_metricas(y_verdadeiro: np.ndarray, probabilidades: np.ndarray,
                      limiar: float) -> dict:
    """AUROC, AUPRC, Brier, F1/precisão/revocação (com limiar) e taxa-base.

    `probabilidades` pode ser uma probabilidade calibrada (modelos
    supervisionados) ou um score de anomalia normalizado em [0, 1] (VAE).
    Nesse caso o Brier é uma medida de calibração aproximada do score.
    """
    y_verdadeiro = np.asarray(y_verdadeiro)
    probabilidades = np.asarray(probabilidades, dtype=np.float64)
    predicoes = (probabilidades >= limiar).astype(np.int8)
    verdadeiro_positivo = int(((predicoes == 1) & (y_verdadeiro == 1)).sum())
    falso_positivo = int(((predicoes == 1) & (y_verdadeiro == 0)).sum())
    falso_negativo = int(((predicoes == 0) & (y_verdadeiro == 1)).sum())
    verdadeiro_negativo = int(((predicoes == 0) & (y_verdadeiro == 0)).sum())
    precisao = verdadeiro_positivo / max(verdadeiro_positivo + falso_positivo, 1)
    revocacao = verdadeiro_positivo / max(verdadeiro_positivo + falso_negativo, 1)
    auprc, auroc = calcular_auprc_auroc(y_verdadeiro, probabilidades)
    brier = (float(brier_score_loss(y_verdadeiro, probabilidades))
             if len(np.unique(y_verdadeiro)) >= 2 else
             float(np.mean((probabilidades - y_verdadeiro) ** 2)))
    return {
        "n": int(len(y_verdadeiro)),
        "positivos": int(y_verdadeiro.sum()),
        "taxa_base_auprc": float(y_verdadeiro.mean()),
        "auroc": auroc,
        "auprc": auprc,
        "brier": brier,
        "f1": float(f1_score(y_verdadeiro, predicoes, zero_division=0)),
        "precisao": float(precisao),
        "revocacao": float(revocacao),
        "especificidade": float(verdadeiro_negativo
                                / max(verdadeiro_negativo + falso_positivo, 1)),
        "acuracia": float((verdadeiro_positivo + verdadeiro_negativo)
                          / max(len(y_verdadeiro), 1)),
        "limiar": float(limiar),
        "matriz": {"VP": verdadeiro_positivo, "FP": falso_positivo,
                   "FN": falso_negativo, "VN": verdadeiro_negativo},
    }


def recall_top_k(y_verdadeiro: np.ndarray, pontuacoes: np.ndarray,
                 k_pct: float = 0.01) -> float:
    """Recall@k%: fração dos distresses entre as k% maiores pontuações.

    Métrica operacional: se o regulador pode inspecionar apenas 1% (ou 5%) das
    instituições por trimestre, qual fração das falências é flagrada?

    Parâmetros
    ----------
    y_verdadeiro : array-like binário
        Rótulos (1 = distress) na mesma ordem das pontuações.
    pontuacoes : array-like
        Probabilidade calibrada ou score de anomalia (maior = mais suspeito).
    k_pct : float
        Fração do portfólio a inspecionar. Tanto `0.01` (1%) quanto `1.0`
        (interpretado como 1%) e `5.0` (interpretado como 5%) são aceitos.

    Retorno
    -------
    float
        Recall no topo. `nan` quando não há positivos ou o conjunto está vazio
        (métrica indefinida) — nunca uma divisão por zero silenciosa.
    """
    y = np.asarray(y_verdadeiro).reshape(-1).astype(np.int8)
    s = np.asarray(pontuacoes, dtype=np.float64).reshape(-1)
    if y.size == 0 or y.size != s.size:
        return float("nan")
    n_positivos = int(y.sum())
    if n_positivos == 0:
        return float("nan")

    fracao = float(k_pct)
    if fracao > 1.0:            # 1.0 -> 1%, 5.0 -> 5%
        fracao /= 100.0
    fracao = min(max(fracao, 0.0), 1.0)
    n_top = max(1, int(math.ceil(y.size * fracao)))
    ordem = np.argsort(-np.nan_to_num(s, nan=-np.inf), kind="stable")[:n_top]
    return float(y[ordem].sum() / n_positivos)


def _converter_data(valor) -> np.datetime64 | None:
    """Converte datas comuns do painel ('AAAAMM', ISO, date) para `datetime64[D]`."""
    if valor is None:
        return None
    if isinstance(valor, np.datetime64):
        return valor.astype("datetime64[D]")
    texto = str(valor).strip()
    if texto in ("", "None", "NaT", "nan", "NaN"):
        return None
    digitos = texto.replace("-", "").replace("/", "")
    if digitos.isdigit():
        if len(digitos) == 6:
            return np.datetime64(f"{digitos[:4]}-{digitos[4:6]}-01", "D")
        if len(digitos) >= 8:
            return np.datetime64(f"{digitos[:4]}-{digitos[4:6]}-{digitos[6:8]}", "D")
    try:
        return np.datetime64(texto[:10], "D")
    except (ValueError, TypeError):
        return None


def metricas_por_instituicao(cod_instituicao, y_verdadeiro=None, alerta=None,
                             data=None, data_falencia=None, limiar: float = 0.5,
                             trimestres_minimos: int = 1) -> dict:
    """Detecta instituições falidas sinalizadas ao menos um trimestre antes.

    A unidade de análise é a INSTITUIÇÃO, não a linha/trimestre. Uma instituição
    é contabilizada como sinalizada precocemente quando existe pelo menos uma
    linha com alerta (decisão binária ou score >= `limiar`) cuja data antecede a
    primeira falência em `trimestres_minimos` trimestres (≈91 dias por trimestre).
    Se datas não estiverem disponíveis, usa a ordem das linhas: o alerta deve
    ocorrer em pelo menos uma posição anterior à primeira linha positiva.

    Parâmetros
    ----------
    cod_instituicao : array-like
        Identificador da instituição por linha (`cod_inst`/`cnpj8`).
    y_verdadeiro : array-like binário, opcional
        Rótulos por linha. Usado para definir as instituições falidas quando
        `data_falencia` não é informado.
    alerta : array-like
        Decisões binárias (bool/0-1) ou scores/probabilidades por linha.
    data : array-like, opcional
        Data de observação de cada linha ('AAAAMM', ISO ou datetime).
    data_falencia : array-like, opcional
        Data de entrada em regime especial (pode ser nula nas linhas saudáveis).
    limiar : float
        Limiar aplicado a `alerta` quando ele contém scores contínuos.
    trimestres_minimos : int
        Antecedência mínima exigida (padrão: 1 trimestre).

    Retorno
    -------
    dict
        Contagens, taxa de detecção precoce, antecedência média em trimestres e
        detalhe por instituição. Com uma única classe (ou nenhuma falha), as
        taxas são `nan` em vez de gerar divisões inválidas.
    """
    ids = np.asarray(cod_instituicao).reshape(-1).astype(str)
    if alerta is None:
        raise ValueError("`alerta` é obrigatório para medir detecção precoce.")
    brutos = np.asarray(alerta).reshape(-1)
    if brutos.size != ids.size:
        raise ValueError("`alerta` e `cod_instituicao` têm tamanhos diferentes.")
    if brutos.dtype.kind == "b":
        decididos = brutos.astype(bool)
    else:
        scores = np.nan_to_num(brutos.astype(np.float64), nan=-np.inf)
        decididos = scores >= float(limiar)

    y = (None if y_verdadeiro is None else
         np.asarray(y_verdadeiro).reshape(-1).astype(np.int8))
    if y is not None and y.size != ids.size:
        raise ValueError("`y_verdadeiro` e `cod_instituicao` têm tamanhos diferentes.")
    datas = (None if data is None else
             [_converter_data(v) for v in np.asarray(data).reshape(-1)])
    falhas = (None if data_falencia is None else
              [_converter_data(v) for v in np.asarray(data_falencia).reshape(-1)])

    grupos: dict[str, list[int]] = {}
    for posicao, identificador in enumerate(ids):
        grupos.setdefault(identificador, []).append(posicao)

    n_falidas = 0
    n_sinalizadas = 0
    antecedencias: list[float] = []
    detalhes: list[dict] = []
    dias_minimos = 91 * max(1, int(trimestres_minimos))

    for identificador, posicoes in grupos.items():
        positivos = ([p for p in posicoes if y[p] == 1] if y is not None else [])
        indice_falha = positivos[0] if positivos else None

        datas_falha = []
        if falhas is not None:
            datas_falha = [falhas[p] for p in posicoes
                           if falhas[p] is not None]
        if not datas_falha and datas is not None and positivos:
            datas_falha = [datas[p] for p in positivos
                           if datas[p] is not None]
        data_falha = min(datas_falha) if datas_falha else None

        if indice_falha is None and data_falha is None:
            continue  # instituição saudável (ou sem informação de falência)
        n_falidas += 1

        melh_antecedencia = 0.0
        sinalizada = False
        for posicao in posicoes:
            if not decididos[posicao]:
                continue
            if (data_falha is not None and datas is not None
                    and datas[posicao] is not None):
                dias = int((data_falha - datas[posicao])
                           .astype("timedelta64[D]").astype(int))
                if dias >= dias_minimos:
                    sinalizada = True
                    melh_antecedencia = max(melh_antecedencia, dias / 91.0)
            elif indice_falha is not None:
                recuo = indice_falha - posicao
                if recuo >= max(1, int(trimestres_minimos)):
                    sinalizada = True
                    melh_antecedencia = max(melh_antecedencia, float(recuo))

        if sinalizada:
            n_sinalizadas += 1
            antecedencias.append(melh_antecedencia)
        detalhes.append({
            "cod_instituicao": identificador,
            "sinalizada_antes": bool(sinalizada),
            "antecedencia_trimestres": round(melh_antecedencia, 2),
        })

    return {
        "n_instituicoes": int(len(grupos)),
        "n_instituicoes_falidas": int(n_falidas),
        "n_falidas_sinalizadas": int(n_sinalizadas),
        "taxa_deteccao_precoce": (float(n_sinalizadas / n_falidas)
                                  if n_falidas else float("nan")),
        "antecedencia_media_trimestres": (float(np.mean(antecedencias))
                                          if antecedencias else float("nan")),
        "antecedencia_max_trimestres": (float(np.max(antecedencias))
                                        if antecedencias else float("nan")),
        "trimestres_minimos": int(trimestres_minimos),
        "por_instituicao": detalhes,
    }


__all__ = ["ajustar_limiar_f1", "calcular_auprc_auroc", "calcular_metricas",
           "recall_top_k", "metricas_por_instituicao"]
