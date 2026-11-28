# -*- coding: utf-8 -*-
"""
app/pagina_tabformer.py
=======================
Visualização e inferência do TabFormer hierárquico no aplicativo Streamlit.

Os caminhos vêm de `config.paths` (via `app.caminhos`) e a inferência usa a API
pública de `src.modeling.tabformer_core`: `carregar_classificador` e
`prever_probabilidades(modelo, X, dispositivo, mascara=M)`.
"""
from __future__ import annotations

import os
import subprocess
import sys

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import polars as pl
import streamlit as st
import torch

_RAIZ_PROJETO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _RAIZ_PROJETO not in sys.path:
    sys.path.insert(0, _RAIZ_PROJETO)

from app import caminhos
from config import paths
from src.modeling.tabformer_core import (carregar_classificador,
                                         carregar_metadados,
                                         carregar_metricas,
                                         prever_probabilidades,
                                         tokens_do_quadro)

RAIZ = str(paths.RAIZ)
PASTA_TABFORMER = caminhos.pasta_tabformer()
ARQ_MODELO = caminhos.caminho_classificador()
ARQ_PRE_TREINO = caminhos.caminho_pre_treino()
ARQ_METADADOS = caminhos.caminho_metadados()
ARQ_METRICAS = caminhos.caminho_metricas()
ARQ_ATRIBUTOS = caminhos.caminho_atributos()
ARQ_X_TESTE = caminhos.caminho_X_teste()
ARQ_M_TESTE = caminhos.caminho_M_teste()
ARQ_Y_TESTE = PASTA_TABFORMER / "y_teste.npy"
LOG_TREINO = caminhos.caminho_log_treino()


@st.cache_data(ttl=600)
def carregar_dados_tabformer():
    """Carrega os atributos contínuos e o mapa de nomes do REGESP."""
    if not ARQ_ATRIBUTOS.exists():
        return None, None
    if ARQ_ATRIBUTOS.suffix == ".parquet":
        df = pl.read_parquet(str(ARQ_ATRIBUTOS))
    else:
        df = pl.read_csv(
            str(ARQ_ATRIBUTOS),
            separator=";",
            encoding="utf8-lossy",
            schema_overrides={
                "cod_inst": pl.String,
                "periodo": pl.String,
                "ano": pl.Int32,
                "trimestre": pl.Int32,
            },
        )
    df = df.with_columns(pl.col("cod_inst").cast(pl.String),
                         pl.col("periodo").cast(pl.String))
    mapa_nomes = {}
    reg = caminhos.carregar_regesp()
    if not reg.empty and "NomeIf" in reg.columns:
        mapa_nomes = dict(zip(reg["cnpj8"].astype(str), reg["NomeIf"].astype(str)))
    return df, mapa_nomes


@st.cache_resource
def obter_classificador():
    """Carrega o classificador PyTorch em cache de recurso."""
    if not ARQ_MODELO.exists():
        return None, None, None, None
    try:
        return carregar_classificador(
            caminho=str(ARQ_MODELO),
            pasta=str(PASTA_TABFORMER),
            dispositivo=torch.device("cpu"),
        )
    except Exception as e:
        st.error(f"Erro ao carregar classificador TabFormer: {e}")
        return None, None, None, None


@st.cache_data(ttl=600)
def calcular_previsoes_teste():
    """Inferência no conjunto de teste via `prever_probabilidades` do núcleo."""
    if not (ARQ_MODELO.exists() and ARQ_X_TESTE.exists() and ARQ_ATRIBUTOS.exists()):
        return None

    modelo, _, limiar, info = obter_classificador()
    if modelo is None:
        return None

    df_full, mapa_nomes = carregar_dados_tabformer()
    if df_full is None:
        return None
    df_teste = df_full.filter(pl.col("divisao") == "teste")

    X_teste = np.load(ARQ_X_TESTE).astype(np.int64)
    if X_teste.ndim == 2:
        M_teste = np.ones((len(X_teste), 1), dtype=bool)
    elif ARQ_M_TESTE.exists():
        M_teste = np.load(ARQ_M_TESTE).astype(bool)
        if M_teste.shape[0] != len(X_teste):
            M_teste = np.ones((len(X_teste), X_teste.shape[1]), dtype=bool)
    else:
        M_teste = np.ones(X_teste.shape[:2], dtype=bool)

    dispositivo = torch.device((info or {}).get("dispositivo", "cpu"))
    probs = prever_probabilidades(modelo, X_teste, dispositivo, mascara=M_teste)

    if len(df_teste) != probs.shape[0]:
        return None

    df_pred = df_teste.with_columns([
        pl.Series("prob_distress", probs),
        pl.Series("pred_alerta", (probs >= float(limiar)).astype(int)),
        pl.col("cod_inst").map_elements(
            lambda c: mapa_nomes.get(str(c), f"Inst. {c}"),
            return_dtype=pl.String,
        ).alias("nome_instituicao"),
    ])
    return df_pred.to_pandas()


def exibir_metricas(metricas: dict):
    """Exibe cards e gráficos das métricas de avaliação do modelo."""
    st.markdown("### Desempenho no Conjunto de Teste (Out-of-Time & Out-of-Sample)")
    
    col1, col2, col3, col4, col5 = st.columns(5)
    auroc = metricas.get("auroc", 0.0)
    auprc = metricas.get("auprc", 0.0)
    taxa_base = metricas.get("taxa_base_auprc", 0.0)
    f1 = metricas.get("f1", 0.0)
    limiar = metricas.get("limiar", 0.5)

    col1.metric("AUROC", f"{auroc:.4f}", help="Área sob a curva ROC")
    col2.metric("AUPRC", f"{auprc:.4f}", delta=f"{(auprc - taxa_base):+.4f} vs base", help="Área sob a curva Precision-Recall")
    col3.metric("F1-Score", f"{f1:.4f}", help="F1 no limiar de validação")
    col4.metric("Limiar Decisão", f"{limiar:.4f}", help="Limiar otimizado na validação")
    col5.metric("Acurácia", f"{metricas.get('acuracia', 0.0):.2%}")

    st.markdown("---")
    c_mat, c_val = st.columns(2)

    with c_mat:
        st.markdown("#### Matriz de Confusão (Teste)")
        mat = metricas.get("matriz", {})
        vp = mat.get("VP", 0)
        fp = mat.get("FP", 0)
        fn = mat.get("FN", 0)
        vn = mat.get("VN", 0)

        z = [[vn, fp], [fn, vp]]
        x = ["Não Distress (Pred)", "Distress (Pred)"]
        y = ["Não Distress (Real)", "Distress (Real)"]

        fig_mat = go.Figure(
            data=go.Heatmap(
                z=z,
                x=x,
                y=y,
                text=[[str(val) for val in row] for row in z],
                texttemplate="%{text}",
                colorscale="Blues",
                reversescale=False,
            )
        )
        fig_mat.update_layout(
            margin=dict(l=40, r=40, t=20, b=20),
            height=280,
            xaxis_title="Predito",
            yaxis_title="Real",
        )
        st.plotly_chart(fig_mat, use_container_width=True)

    with c_val:
        st.markdown("#### Comparativo Validação vs. Teste")
        val_met = metricas.get("validacao", {})
        comp_df = pd.DataFrame([
            {"Conjunto": "Validação", "AUROC": val_met.get("auroc", 0.0), "AUPRC": val_met.get("auprc", 0.0), "F1": val_met.get("f1", 0.0)},
            {"Conjunto": "Teste", "AUROC": auroc, "AUPRC": auprc, "F1": f1},
        ])
        fig_comp = px.bar(
            comp_df,
            x="Conjunto",
            y=["AUROC", "AUPRC", "F1"],
            barmode="group",
            title="Métricas Chave por Split",
        )
        fig_comp.update_layout(margin=dict(l=20, r=20, t=40, b=20), height=280)
        st.plotly_chart(fig_comp, use_container_width=True)


# Campos sugeridos na edição manual (aba de detecção interativa).
CAMPOS_EDICAO_PADRAO = [
    "ativo_total", "pl", "roa", "indice_basileia", "liquidez",
    "carteira_bruta", "pdd", "deposito_total", "margem_interm", "alavancagem",
]


def tokens_da_linha(quadro: pl.DataFrame) -> np.ndarray | None:
    """Tokens atuais (2D) das linhas do quadro, usando os limites do treino."""
    _, meta, _, _ = obter_classificador()
    if meta is None:
        return None
    nomes = meta["nomes_campos"]
    campos_numericos = [c for c in nomes if c != "trimestre"]
    if any(c not in quadro.columns for c in nomes):
        return None
    return tokens_do_quadro(quadro.select(nomes), campos_numericos, meta)


def _montar_sequencias(tokens: np.ndarray, janela_k: int):
    """Devolve X [N,K,F] e M [N,K] a partir de tokens 2D já calculados.

    A janela é sempre alinhada à direita: a última posição corresponde ao
    trimestre atual. Trimestres anteriores só entram na máscara quando formam
    uma sequência contígua; caso contrário, recebem token 0 e M=0.
    """
    tokens = np.asarray(tokens, dtype=np.int64)
    n_linhas, n_campos = tokens.shape
    k = max(1, int(janela_k or 1))
    X = np.zeros((n_linhas, k, n_campos), dtype=np.int64)
    M = np.zeros((n_linhas, k), dtype=bool)
    for i in range(n_linhas):
        inicio = max(0, i - k + 1)
        bloco = tokens[inicio:i + 1]
        tri = bloco[:, 0].astype(int) - 1  # tokens 2..5 -> trimestres 1..4
        validos = np.ones(len(bloco), dtype=bool)
        for j in range(len(bloco) - 1, 0, -1):
            if not (1 <= tri[j] <= 4 and 1 <= tri[j - 1] <= 4):
                validos[j:] = False
                break
            if (tri[j] - tri[j - 1]) % 4 != 1:
                validos[j:] = False
                break
        destino = k - len(bloco)
        X[i, destino:] = bloco
        M[i, destino:] = validos
        if not validos[-1]:
            X[i, :] = 0
            M[i, :] = False
            X[i, -1] = tokens[i]
            M[i, -1] = True
    return X, M


def _substituir_ultima_linha(historico, quadro_novo):
    """Troca o último trimestre do histórico pelo cenário editado pelo usuário."""
    if historico is None or historico.is_empty():
        return quadro_novo
    colunas = list(historico.columns)
    novo = quadro_novo.select([pl.lit(None).cast(tipo).alias(c)
                               for c, tipo in historico.schema.items()])
    for campo in colunas:
        if campo in quadro_novo.columns:
            novo = novo.with_columns(quadro_novo[campo].alias(campo))
    return pl.concat([historico.slice(0, historico.height - 1), novo],
                     how="vertical_relaxed")


def prever_probabilidade_quadro(quadro: pl.DataFrame,
                                janela_k: int | None = None) -> np.ndarray | None:
    """P(distress) por linha via API pública do núcleo (com máscara temporal)."""
    modelo, meta, _, info = obter_classificador()
    if modelo is None or meta is None:
        return None
    nomes = meta["nomes_campos"]
    campos_numericos = [c for c in nomes if c != "trimestre"]
    if any(c not in quadro.columns for c in nomes):
        return None
    tokens = tokens_do_quadro(quadro.select(nomes), campos_numericos, meta)
    k = int(janela_k or meta.get("janela_k", 1) or 1)
    X, M = _montar_sequencias(tokens, k)
    dispositivo = torch.device((info or {}).get("dispositivo", "cpu"))
    return prever_probabilidades(modelo, X, dispositivo, mascara=M)


def _rotulo_faixa(campo: str, token: int, meta: dict) -> str:
    """Descrição legível da faixa associada ao token (convenção do núcleo)."""
    if token <= 0:
        return "ausente"
    if campo == "trimestre":
        return f"{token - 1}º trimestre"
    info = meta["campos"].get(campo, {})
    return f"faixa {token - 1}/{info.get('n_faixas', '?')}"


def _mudou(valor_a, valor_b) -> bool:
    """Compara dois valores tratando None/NaN como equivalentes (campo ausente)."""
    ausente_a = valor_a is None or (isinstance(valor_a, float) and np.isnan(valor_a))
    ausente_b = valor_b is None or (isinstance(valor_b, float) and np.isnan(valor_b))
    if ausente_a or ausente_b:
        return ausente_a != ausente_b
    return float(valor_a) != float(valor_b)


def _tabela_caso(tokens_linha: np.ndarray, valores: dict, meta: dict) -> pd.DataFrame:
    """Tabela campo | valor contínuo | token | faixa para uma linha de entrada."""
    linhas = []
    for i, campo in enumerate(meta["nomes_campos"]):
        bruto = valores.get(campo)
        finito = bruto is not None and np.isfinite(float(bruto))
        linhas.append({
            "campo": campo,
            "valor": float(bruto) if finito else None,
            "token": int(tokens_linha[i]),
            "faixa": _rotulo_faixa(campo, int(tokens_linha[i]), meta),
        })
    return pd.DataFrame(linhas)


def _grafico_medidor(prob: float, limiar: float, titulo: str) -> go.Figure:
    """Medidor de probabilidade com marcação explícita do limiar de decisão."""
    figura = go.Figure(go.Indicator(
        mode="gauge+number",
        value=prob * 100,
        number={"suffix": "%", "valueformat": ".2f"},
        title={"text": titulo, "font": {"size": 14}},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": "#c0392b" if prob >= limiar else "#27ae60"},
            "threshold": {"line": {"color": "black", "width": 3}, "thickness": 0.9,
                          "value": limiar * 100},
        },
    ))
    figura.update_layout(height=250, margin=dict(l=30, r=30, t=40, b=10))
    return figura


def _exibir_caso_painel(df_full: pl.DataFrame, info_base: dict, tokens_base: np.ndarray,
                        prob_base: float, limiar: float, meta: dict, rotulos_inst: dict):
    """Modo 1: detecção em um caso real (score, decisão, trajetória e tokens)."""
    inst_sel = info_base.get("cod_inst")
    per_sel = info_base.get("periodo")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Probabilidade de Distress", f"{prob_base:.2%}",
              help=f"Horizonte de {meta.get('horizonte_dias', 365)} dias")
    c2.metric("Decisão", "ALERTA" if prob_base >= limiar else "NORMAL",
              help=f"Limiar de decisão escolhido na validação: {limiar:.2%}")
    c3.metric("Distress Real no Horizonte", "SIM (1)" if info_base.get("rotulo") == 1 else "NÃO (0)",
              help="Rótulo observado no painel (regime especial/falência em até 12 meses)")
    c4.metric("Conjunto", str(info_base.get("divisao", "-")),
              help="Divisão em que o período caiu no protocolo out-of-time")

    if info_base.get("divisao") in ("treino", "validacao"):
        st.info(
            f"Este período pertence ao conjunto de **{info_base.get('divisao')}**: o modelo já viu "
            "esta linha durante o ajuste. O score serve para inspeção, não para medir desempenho."
        )

    c_gauge, c_hist = st.columns([1, 2])
    with c_gauge:
        st.plotly_chart(_grafico_medidor(prob_base, limiar, "Risco de Distress"),
                        use_container_width=True)
        st.caption(f"Desfecho registrado: `rotulo`={info_base.get('rotulo', '-')} | "
                   f"`rotulo_saida`={info_base.get('rotulo_saida', '-')} | "
                   f"falência: {info_base.get('data_falencia', '-')}")
    with c_hist:
        historico = df_full.filter(pl.col("cod_inst") == inst_sel).sort("periodo")
        probs_hist = prever_probabilidade_quadro(historico)
        if probs_hist is None:
            st.warning("Não foi possível calcular a trajetória desta instituição.")
        else:
            trajeto = historico.select(["periodo", "rotulo", "divisao"]).to_pandas()
            trajeto["prob_distress"] = probs_hist
            fig = px.line(
                trajeto, x="periodo", y="prob_distress", color="divisao", markers=True,
                title=f"Trajetória do risco — {rotulos_inst.get(inst_sel, inst_sel)}",
                labels={"prob_distress": "P(distress)", "periodo": "Período", "divisao": "Conjunto"},
            )
            fig.add_hline(y=limiar, line_dash="dash", line_color="black",
                          annotation_text=f"Limiar ({limiar:.2%})")
            alvo = trajeto[trajeto["periodo"] == per_sel]
            if not alvo.empty:
                fig.add_scatter(
                    x=alvo["periodo"], y=alvo["prob_distress"], mode="markers",
                    name="período detectado",
                    marker=dict(size=16, symbol="circle-open", color="black",
                                line=dict(width=3, color="black")),
                )
            eventos = trajeto[trajeto["rotulo"] == 1]
            if not eventos.empty:
                fig.add_scatter(
                    x=eventos["periodo"], y=eventos["prob_distress"], mode="markers",
                    name="distress real",
                    marker=dict(size=11, symbol="x", color="darkred"),
                )
            fig.update_layout(height=330, margin=dict(l=20, r=20, t=45, b=20), yaxis_range=[0, 1])
            st.plotly_chart(fig, use_container_width=True)

    with st.expander("Como o modelo leu este caso (41 campos → tokens/faixas)"):
        st.dataframe(_tabela_caso(tokens_base[0], info_base, meta),
                     use_container_width=True, hide_index=True)
        st.caption(" convenção: 0 = ausente (NaN/inf também); 1 = `[MASK]` (só pré-treino); "
                   "2..(n+1) = faixas de quantis do treino; trimestre 2..5 = "
                   "1º..4º trimestre. A imputação usa a mediana do treino.")


def _exibir_simulacao(info_base: dict, prob_base: float, limiar: float, meta: dict, historico=None):
    """Modo 2: edita indicadores do caso base e mede o efeito no score."""
    st.markdown("#### Simulação: e se os indicadores fossem outros?")
    st.write(
        "Os indicadores do caso base são carregados por padrão. Altere o que quiser e o score é "
        "recalculado na hora — útil para análise contrafactual (por exemplo, o efeito de reduzir a "
        "inadimplência ou elevar o índice de Basileia). Campos sem valor podem ser marcados como ausentes."
    )

    nomes = meta["nomes_campos"]
    campos_numericos = [c for c in nomes if c != "trimestre"]
    c_sel, c_aus = st.columns([3, 2])
    campos_edicao = c_sel.multiselect(
        "Indicadores para editar", campos_numericos,
        default=[c for c in CAMPOS_EDICAO_PADRAO if c in campos_numericos],
        key="det_campos_edicao")
    ausentes_forcados = c_aus.multiselect(
        "Marcar campos como não informados", campos_numericos,
        help="Simula instituições que não reportam o campo. Token 0 = ausente "
             "(NaN/inf também recebem 0); o trimestre ausente também vira 0.",
        key="det_campos_ausentes")

    valores = {campo: info_base.get(campo) for campo in nomes}
    colunas = st.columns(3)
    for i, campo in enumerate(campos_edicao):
        bruto = info_base.get(campo)
        finito = bruto is not None and np.isfinite(float(bruto))
        with colunas[i % 3]:
            novo = st.number_input(campo, value=float(bruto) if finito else 0.0,
                                   format="%.6g", key=f"det_novo_{campo}")
            marcar_ausente = st.checkbox("manter ausente", value=not finito,
                                         key=f"det_ausente_{campo}")
        valores[campo] = None if marcar_ausente else novo
    for campo in ausentes_forcados:
        valores[campo] = None

    quadro_novo = pl.DataFrame({campo: [valores[campo]] for campo in nomes})
    tokens_novo = tokens_da_linha(quadro_novo)
    historico_editado = _substituir_ultima_linha(historico, quadro_novo)
    probs_novo = prever_probabilidade_quadro(historico_editado)
    if tokens_novo is None or probs_novo is None:
        st.warning("Não foi possível pontuar o cenário editado (verifique modelo e metadados).")
        return
    prob_novo = float(probs_novo[0])

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Probabilidade (caso base)", f"{prob_base:.2%}")
    c2.metric("Probabilidade (cenário)", f"{prob_novo:.2%}",
              delta=f"{(prob_novo - prob_base) * 100:+.2f} p.p.")
    c3.metric("Variação relativa",
              "—" if prob_base <= 0 else f"{(prob_novo / prob_base - 1):+.1%}")
    c4.metric("Decisão", "ALERTA" if prob_novo >= limiar else "NORMAL",
              help=f"Limiar de decisão: {limiar:.2%}")

    c_g, c_b = st.columns([1, 1])
    with c_g:
        st.plotly_chart(_grafico_medidor(prob_novo, limiar, "Cenário editado"),
                        use_container_width=True)
    with c_b:
        comparativo = pd.DataFrame({
            "Cenário": ["Caso base", "Cenário editado", "Limiar"],
            "prob": [prob_base, prob_novo, limiar],
        })
        fig_cmp = px.bar(
            comparativo, x="Cenário", y="prob", color="Cenário",
            text=[f"{v:.2%}" for v in comparativo["prob"]],
            title="Caso base vs. cenário editado",
            labels={"prob": "P(distress)"},
        )
        fig_cmp.update_layout(height=250, margin=dict(l=20, r=20, t=50, b=20),
                              showlegend=False, yaxis_range=[0, 1])
        st.plotly_chart(fig_cmp, use_container_width=True)

    alterados = [c for c in nomes if _mudou(info_base.get(c), valores[c])]
    if not alterados:
        st.info("Nenhum campo foi alterado em relação ao caso base.")
        return

    st.markdown(f"#### Campos alterados ({len(alterados)})")
    linhas = []
    for campo in alterados:
        base_campo = info_base.get(campo)
        base_finito = base_campo is not None and np.isfinite(float(base_campo))
        novo_campo = valores[campo]
        token = int(tokens_novo[0][nomes.index(campo)])
        linhas.append({
            "campo": campo,
            "valor base": float(base_campo) if base_finito else None,
            "valor novo": None if novo_campo is None else float(novo_campo),
            "token novo": token,
            "faixa nova": _rotulo_faixa(campo, token, meta),
        })
    st.dataframe(pd.DataFrame(linhas), use_container_width=True, hide_index=True)


def exibir_atencao_xai(info_base: dict, tokens_base: np.ndarray,
                       prob_base: float, limiar: float, meta: dict) -> None:
    """Fase A: XAI MVP. Decompõe o score do caso base em tokens e direção.

    Léxica: 0 = ausente, 1 = [MASK], 2..k = faixa de quantil (limites no
    `metadados.json`). Mostra, por campo, o valor, o token fixo e uma
    estimativa de risco baseada na posição relativa da variável no treino.
    """
    st.markdown("### Explicabilidade (XAI) — caso base")
    st.write(
        "Para cada campo, a tabela abaixo mostra o valor de entrada, o token "
        "fixo (esquema do treino) e a posição do valor dentro das faixas de "
        "quantil calculadas no treino. A leitura de risco é heurística e "
        "referente à direção expectativa da métrica em relação ao distress:"
    )

    nomes = meta["nomes_campos"]
    linhas: list[dict] = []
    for i, campo in enumerate(nomes):
        token = int(tokens_base[i])
        info = meta["campos"].get(campo, {})
        limites = info.get("limites", [])
        valor = info_base.get(campo)
        finito = valor is not None and np.isfinite(float(valor)) if valor is not None else False

        if campo == "trimestre":
            faixa = f"trimestre {token - 1}"
        elif not finito:
            faixa = "ausente"
        else:
            v = float(valor)
            if limites.size == 0:
                faixa = "sem faixa"
            else:
                pos = int(np.searchsorted(limites, v))
                lb = limites[pos - 1] if pos > 0 else None
                ub = limites[pos] if pos < limites.size else None
                faixa = (f"quantil {pos}/{len(limites)}"
                         f" ({lb:.3g}..{ub:.3g})" if pos < len(limites)
                         else f"acima de {ub:.3g}")

        linhas.append({
            "campo": campo,
            "valor": float(valor) if finito else None,
            "token": token,
            "faixa": faixa,
        })

    df = pd.DataFrame(linhas)
    st.dataframe(df, use_container_width=True, hide_index=True)

    # Leitura heurística: combina posição da faixa com o sentido esperado de
    # cada indicador no distress bancário.
    risk_fields = {
        # alto valor -> risco
        "alavancagem", "emprestimos_repasses", "tvm", "crypto", "derivativos",
        "carteira_bruta", "resultado_interm_fin", "desp_captacao",
        # baixo valor -> risco
        "roa", "roe", "liquidez", "pdd_carteira", "funding_depositos",
    }
    senso = {}
    for n in risk_fields:
        senso[n] = ("alto risco" if n not in {"roa", "roe", "liquidez",
                                              "pdd_carteira", "funding_depositos"}
                    else "baixo risco")
    st.markdown("#### Leitura de direção")
    leit = []
    for _, r in df.iterrows():
        campo = r["campo"]
        token = r["token"]
        if campo == "trimestre":
            continue
        if campo in senso:
            nivel = "—"
            if token <= 1:
                nivel = "ausente"
            else:
                info = meta["campos"].get(campo, {})
                limites = info.get("limites", [])
                if limites.size:
                    pos = int(np.searchsorted(limites,
                                              float(r["valor"])))
                    if pos >= len(limites):
                        nivel = "acima"
                    elif pos >= len(limites) // 2:
                        nivel = "meio"
                    else:
                        nivel = "abaixo"
            leit.append({"campo": campo, "token": token,
                         "posicao": nivel, "leitura": senso[campo]})
        else:
            leit.append({"campo": campo, "token": token,
                         "posicao": "—", "leitura": "neutral"})
    dfl = pd.DataFrame(leit)
    st.dataframe(dfl, use_container_width=True, hide_index=True)

    st.caption(
        f"Score base: {prob_base:.2%} | limiar: {limiar:.2%} | "
        f"decisão: {'ALERTA' if prob_base >= limiar else 'NORMAL'}. "
        "A leitura acima é ilustrativa; o score do modelo é determinístico "
        "dado o checkpoint e os limites fixos do treino."
    )


def _exibir_lote(meta: dict, limiar: float):
    """Modo 3: pontua um lote de casos enviado pelo usuário em CSV."""
    st.markdown("#### Detecção em lote (CSV)")
    nomes = meta["nomes_campos"]
    st.write(
        f"Envie um CSV com uma linha por caso. São necessárias as **{len(nomes)} colunas de entrada** "
        "do modelo (separador `;` ou `,`). Colunas extras como `cod_inst` e `periodo` são preservadas "
        "na saída; colunas ausentes são tratadas como campo sem valor (token 0)."
    )
    modelo_csv = pd.DataFrame(columns=["cod_inst", "periodo"] + nomes)
    st.download_button(
        "Baixar modelo de CSV (só cabeçalho)",
        modelo_csv.to_csv(index=False, sep=";").encode("utf-8"),
        "modelo_lote_tabformer.csv", "text/csv",
    )

    arquivo = st.file_uploader("CSV de casos para detecção", type=["csv"], key="det_upload")
    if arquivo is None:
        return

    bruto = arquivo.getvalue()
    tentativas = []
    for separador in (";", ","):
        try:
            tentativas.append(pl.read_csv(bruto, separator=separador, infer_schema_length=500))
        except Exception:
            continue

    quadro, faltantes = None, []
    for tentativa in tentativas:
        faltantes = [c for c in nomes if c not in tentativa.columns]
        if not faltantes:
            quadro = tentativa
            break
    if quadro is None:
        if faltantes:
            listados = ", ".join(faltantes[:15]) + ("..." if len(faltantes) > 15 else "")
            st.error(f"O CSV não contém todas as colunas exigidas ({len(faltantes)} faltando): {listados}")
        else:
            st.error("Não foi possível ler o CSV enviado (verifique o separador e o conteúdo).")
        return

    probs = prever_probabilidade_quadro(quadro)
    if probs is None:
        st.error("Falha ao tokenizar/pontuar o lote enviado.")
        return

    resultado = quadro.with_columns([
        pl.Series("prob_distress", probs),
        pl.Series("pred_alerta", (probs >= limiar).astype(int)),
    ])
    c1, c2, c3 = st.columns(3)
    c1.metric("Casos pontuados", f"{len(resultado):,}")
    c2.metric("Alertas (>= limiar)", f"{int(resultado['pred_alerta'].sum()):,}",
              help=f"Limiar de decisão: {limiar:.2%}")
    c3.metric("Probabilidade média", f"{float(probs.mean()):.2%}")

    st.dataframe(resultado.head(200).to_pandas(), use_container_width=True)
    if len(resultado) > 200:
        st.caption("Exibindo as 200 primeiras linhas — o download inclui o lote completo.")
    st.download_button(
        "Baixar previsões (CSV)",
        resultado.to_pandas().to_csv(index=False, sep=";").encode("utf-8"),
        "previsoes_tabformer.csv", "text/csv",
    )

    fig_hist = px.histogram(resultado.to_pandas(), x="prob_distress", nbins=40,
                            title="Distribuição das probabilidades no lote",
                            labels={"prob_distress": "P(distress)"})
    fig_hist.add_vline(x=limiar, line_dash="dash", line_color="black",
                       annotation_text=f"Limiar ({limiar:.2%})")
    fig_hist.update_layout(height=300, margin=dict(l=20, r=20, t=40, b=20))
    st.plotly_chart(fig_hist, use_container_width=True)


@st.cache_data(ttl=600)
def _caso_padrao():
    """Caso sugerido: maior probabilidade no trimestre mais recente do painel."""
    df_full, _ = carregar_dados_tabformer()
    if df_full is None:
        return None, None
    ultimo = df_full["periodo"].max()
    quadro = df_full.filter(pl.col("periodo") == ultimo)
    if quadro.is_empty():
        return None, None
    _, meta, _, _ = obter_classificador()
    if meta is None:
        return None, None
    melhores = []
    for codigo in quadro["cod_inst"].unique().to_list():
        historico = df_full.filter(pl.col("cod_inst") == codigo).sort("periodo")
        probabilidades = prever_probabilidade_quadro(historico)
        if probabilidades is not None and len(probabilidades) > 0:
            melhores.append((codigo, float(probabilidades[-1])))
    if not melhores:
        return None, None
    codigo, _ = max(melhores, key=lambda item: item[1])
    return codigo, str(ultimo)


def exibir_deteccao_interativa(df_full: pl.DataFrame, mapa_nomes: dict,
                               meta: dict, limiar: float):
    """Aba de uso direto do TabFormer: caso do painel, cenário editado ou lote CSV."""
    st.markdown("### Detecção de Distress com o TabFormer (MVP)")
    st.write(
        "Rode o modelo em um caso específico do painel, teste cenários contrafactuais editando os "
        "indicadores ou pontue um lote de casos em CSV. Alvo: entrar em regime especial ou falência "
        f"em até **{meta.get('horizonte_dias', 365)} dias**."
    )

    codigos = sorted(df_full["cod_inst"].unique().to_list())
    rotulos_inst = {c: f"{mapa_nomes.get(c, 'Inst.')} ({c})" for c in codigos}

    inst_sugerida, periodo_sugerido = _caso_padrao()
    indice_inst = codigos.index(inst_sugerida) if inst_sugerida in codigos else 0
    c_inst, c_per = st.columns([3, 1])
    inst_sel = c_inst.selectbox("Instituição (caso base)", codigos, index=indice_inst,
                                format_func=lambda c: rotulos_inst.get(c, c), key="det_inst")
    periodos = sorted(df_full.filter(pl.col("cod_inst") == inst_sel)["periodo"].unique().to_list())
    indice_per = len(periodos) - 1
    if inst_sel == inst_sugerida and periodo_sugerido in periodos:
        indice_per = periodos.index(periodo_sugerido)
    per_sel = c_per.selectbox("Período", periodos, index=max(indice_per, 0), key="det_per")
    if inst_sugerida and inst_sel == inst_sugerida and per_sel == periodo_sugerido:
        st.caption(f"Sugestão automática: instituição de maior probabilidade de distress no "
                   f"trimestre mais recente do painel (**{periodo_sugerido}**).")

    quadro_base = df_full.filter((pl.col("cod_inst") == inst_sel) & (pl.col("periodo") == per_sel))
    if quadro_base.is_empty():
        st.info("Sem observações para a instituição/período selecionados.")
        return
    historico = df_full.filter(pl.col("cod_inst") == inst_sel).sort("periodo")
    info_base = quadro_base.row(0, named=True)
    tokens_base = tokens_da_linha(quadro_base)
    probs_base = prever_probabilidade_quadro(historico)
    if tokens_base is None or probs_base is None or len(probs_base) == 0:
        st.warning("Não foi possível tokenizar/pontuar o caso base (verifique metadados e checkpoint).")
        return
    prob_base = float(probs_base[-1])

    st.caption(f"Caso base: **{rotulos_inst.get(inst_sel, inst_sel)}** | período **{per_sel}** | "
               f"P(distress) = **{prob_base:.2%}** | limiar = **{limiar:.2%}**")

    modo = st.radio("Modo de detecção",
                    ["Caso do painel", "Simulação (e se...)",
                     "Lote (CSV)", "Explicabilidade (XAI)"],
                    horizontal=True, key="det_modo")
    st.markdown("---")

    if modo == "Caso do painel":
        _exibir_caso_painel(df_full, info_base, tokens_base, prob_base,
                            limiar, meta, rotulos_inst)
    elif modo == "Simulação (e se...)":
        _exibir_simulacao(info_base, prob_base, limiar, meta, historico)
    elif modo == "Lote (CSV)":
        _exibir_lote(meta, limiar)
    else:
        exibir_atencao_xai(info_base, tokens_base[0], prob_base, limiar, meta)

def exibir_radar_risco(df_pred: pd.DataFrame, limiar: float):
    """Exibe o radar de risco e ranking das instituições com maior score."""
    st.markdown("### Radar de Risco Sistêmico (Instituições em Alerta)")
    st.write("Identificação preditiva de distress bancário em até 365 dias antes de regime especial/falência.")

    col1, col2 = st.columns([3, 1])
    with col2:
        filtro_alerta = st.checkbox("Exibir apenas alertas (Prob >= Limiar)", value=True)
        top_n = st.slider("Quantidade de instituições", min_value=5, max_value=50, value=15)

    df_view = df_pred.copy()
    if filtro_alerta:
        df_view = df_view[df_view["prob_distress"] >= limiar]

    df_top = (
        df_view.sort_values(by="prob_distress", ascending=False)
        .drop_duplicates(subset=["cod_inst"])
        .head(top_n)
    )

    if df_top.empty:
        st.info("Nenhuma instituição acima do limiar selecionado.")
        return

    colunas_exibir = [
        "cod_inst", "nome_instituicao", "periodo", "prob_distress", "pred_alerta", "rotulo",
        "ativo_total", "pl", "roa", "indice_basileia", "liquidez",
    ]
    colunas_existentes = [c for c in colunas_exibir if c in df_top.columns]

    st.dataframe(
        df_top[colunas_existentes].style.format({
            "prob_distress": "{:.2%}",
            "ativo_total": "R$ {:,.0f}",
            "pl": "R$ {:,.0f}",
            "roa": "{:.2%}",
            "indice_basileia": "{:.2f}",
            "liquidez": "{:.2f}",
        }),
        use_container_width=True,
    )

    fig_bar = px.bar(
        df_top,
        x="prob_distress",
        y="nome_instituicao",
        orientation="h",
        color="prob_distress",
        color_continuous_scale="Reds",
        title=f"Top {len(df_top)} Instituições com Maior Probabilidade de Distress",
        labels={"prob_distress": "Probabilidade de Distress", "nome_instituicao": "Instituição"},
    )
    fig_bar.add_vline(x=limiar, line_dash="dash", line_color="black", annotation_text=f"Limiar ({limiar:.2%})")
    fig_bar.update_layout(yaxis=dict(autorange="reversed"), height=400, margin=dict(l=20, r=20, t=40, b=20))
    st.plotly_chart(fig_bar, use_container_width=True)


def exibir_diagnostico_individual(df_pred: pd.DataFrame, limiar: float):
    """Permite inspecionar a trajetória temporal de risco de uma instituição específica."""
    st.markdown("### Diagnóstico Individual e Trajetória de Risco")

    df_full, mapa_nomes = carregar_dados_tabformer()
    if df_pred is None or df_pred.empty:
        st.warning("Previsões não disponíveis.")
        return

    instituicoes = sorted(df_pred["cod_inst"].unique())
    opcoes = {c: f"{mapa_nomes.get(c, 'Inst.')} ({c})" for c in instituicoes}

    inst_sel = st.selectbox(
        "Selecione a Instituição Financeira:",
        instituicoes,
        format_func=lambda x: opcoes.get(x, x),
    )

    dados_inst = df_pred[df_pred["cod_inst"] == inst_sel].sort_values("periodo")

    if dados_inst.empty:
        st.info("Sem observações no conjunto de teste para a instituição selecionada.")
        return

    c1, c2, c3, c4 = st.columns(4)
    prob_max = dados_inst["prob_distress"].max()
    prob_ult = dados_inst["prob_distress"].iloc[-1]
    falencia_real = dados_inst["rotulo"].max() == 1

    c1.metric("Probabilidade Atual", f"{prob_ult:.2%}")
    c2.metric("Probabilidade Máxima", f"{prob_max:.2%}")
    c3.metric("Status Alerta", "CRÍTICO" if prob_ult >= limiar else "NORMAL")
    c4.metric("Distress Real Ocorrido?", "SIM (1)" if falencia_real else "NÃO (0)")

    fig_evol = px.line(
        dados_inst,
        x="periodo",
        y="prob_distress",
        markers=True,
        title=f"Evolução da Probabilidade de Distress - {opcoes.get(inst_sel)}",
        labels={"prob_distress": "Probabilidade", "periodo": "Trimestre"},
    )
    fig_evol.add_hline(y=limiar, line_dash="dash", line_color="red", annotation_text=f"Limiar ({limiar:.2%})")
    fig_evol.update_layout(height=320, margin=dict(l=20, r=20, t=40, b=20), yaxis_range=[0, 1])
    st.plotly_chart(fig_evol, use_container_width=True)

    indicadores = ["ativo_total", "pl", "roa", "indice_basileia", "liquidez"]
    ind_disponiveis = [c for c in indicadores if c in dados_inst.columns]
    if ind_disponiveis:
        st.markdown("#### Indicadores Contábeis / Prudenciais Relevantes")
        ind_escolhido = st.selectbox("Selecione o Indicador para Comparar:", ind_disponiveis, index=0)
        fig_ind = px.line(
            dados_inst,
            x="periodo",
            y=ind_escolhido,
            markers=True,
            title=f"Trajetória de {ind_escolhido.upper()}",
        )
        fig_ind.update_layout(height=280, margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(fig_ind, use_container_width=True)


def _resumo_parametros(modelo):
    """Conta parametros por bloco (lido do modelo real, sem hardcode)."""
    total = sum(p.numel() for p in modelo.parameters())
    por_bloco = {}
    for nome, p in modelo.named_parameters():
        bloco = nome.split(".")[0]
        por_bloco[bloco] = por_bloco.get(bloco, 0) + int(p.numel())
    return total, por_bloco


def _diagrama_arquitetura(d_field, d_seq, camadas_field, camadas_seq,
                          n_campos, vocabs, n_total, janela_k):
    """Fluxograma da arquitetura hierárquica (Plotly, sem dependência nova)."""
    etapas = [
        (f"ENTRADA<br>{janela_k} trimestres<br>{n_campos} campos", "#1f77b4"),
        (f"FIELD TRANSFORMER<br>{camadas_field}x, d={d_field}", "#2ca02c"),
        ("CLS por trimestre<br>+ máscara M", "#9467bd"),
        (f"SEQUENCE TRANSFORMER<br>{camadas_seq}x, d={d_seq}", "#ff7f0e"),
        ("CABEÇA CLS<br>último trimestre válido", "#d62728"),
        ("SAÍDA<br>P(distress)", "#17becf"),
    ]
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=list(range(len(etapas))), y=[1] * len(etapas), mode="markers+text",
        marker=dict(size=72, color=[c for _, c in etapas],
                    line=dict(width=2, color="white")),
        text=[t for t, _ in etapas], textposition="middle center",
        textfont=dict(size=10, color="white"),
        hovertext=[
            f"X: [B, {janela_k}, {n_campos}]; M: [B, {janela_k}].",
            f"Cada trimestre passa por {camadas_field} bloco(s) Pre-LN.",
            "O token [CLS] resume cada trimestre; M ignora padding.",
            f"{camadas_seq} bloco(s) sobre a sequência de {janela_k} trimestres.",
            "UM logit por sequência, lido do último trimestre com M=1.",
            "Sigmoid do logit; limiar escolhido na validação.",
        ],
        hoverinfo="text", showlegend=False,
    ))
    for i in range(len(etapas) - 1):
        fig.add_annotation(x=i + 0.62, y=1, ax=i + 0.38, ay=1,
                           xref="x", yref="y", axref="x", ayref="y",
                           showarrow=True, arrowhead=2, arrowsize=1.4,
                           arrowwidth=2, arrowcolor="#333333")
    fig.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10),
                      xaxis=dict(showgrid=False, zeroline=False,
                                 showticklabels=False, range=[-0.7, 5.7]),
                      yaxis=dict(showgrid=False, zeroline=False,
                                 showticklabels=False, range=[0.6, 1.4]))
    return fig


def exibir_arquitetura():
    """Mostra a arquitetura hierárquica real lida do checkpoint e dos metadados."""
    st.markdown("### Arquitetura do Modelo (ao vivo: lê o checkpoint real)")
    if not ARQ_METADADOS.exists():
        st.error("`metadados.json` não encontrado em `data/processed/`.")
        return
    try:
        meta = carregar_metadados(str(ARQ_METADADOS))
    except Exception as e:
        st.error(f"Falha ao ler metadados.json: {e}")
        return
    nomes = list(meta.get("nomes_campos", []))
    vocabs = dict(meta.get("vocabularios", {}))
    n_campos = int(meta.get("n_campos", len(nomes)))
    janela_k = int(meta.get("janela_k", 1) or 1)
    horizonte = meta.get("horizonte_dias", 365)
    modelo, _, limiar, info = obter_classificador()
    cfg = dict(info.get("configuracao", {})) if info else {}
    d_field = int(cfg.get("d_field", cfg.get("oculto", 128)))
    d_seq = int(cfg.get("d_seq", cfg.get("oculto", 128)))
    camadas_field = int(cfg.get("camadas_field", cfg.get("camadas", 4)))
    camadas_seq = int(cfg.get("camadas_seq", cfg.get("camadas", 4)))
    cabecas_field = int(cfg.get("n_cabecas_field", cfg.get("cabecas", 8)))
    cabecas_seq = int(cfg.get("n_cabecas_seq", cfg.get("cabecas", 8)))
    dropout = float(cfg.get("dropout", 0.15))
    if modelo is None:
        st.warning("Checkpoint não encontrado —Showing configuration from metadata.")
        total_params, detalhe = None, {}
    else:
        total_params, detalhe = _resumo_parametros(modelo)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Campos (tokens)", f"{n_campos}")
    c2.metric("Janela K", f"{janela_k}")
    c3.metric("d_field / d_seq", f"{d_field}/{d_seq}")
    c4.metric("Parâmetros",
              f"{total_params:,}".replace(",", ".") if total_params else "-")
    st.plotly_chart(
        _diagrama_arquitetura(d_field, d_seq, camadas_field, camadas_seq,
                              n_campos, vocabs, total_params or 0, janela_k),
        use_container_width=True)
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("#### Parâmetros por bloco (pesos reais do `.pt`)")
        if detalhe and total_params:
            df_p = pd.DataFrame(
                [{"bloco": k, "params": v, "fracao": v / total_params}
                 for k, v in sorted(detalhe.items(), key=lambda kv: -kv[1])])
            st.dataframe(df_p.style.format({"params": "{:,}".format,
                                            "fracao": "{:.1%}".format}),
                         use_container_width=True, hide_index=True)
        else:
            st.info("Disponível após o treinamento.")
        with st.expander("Nível 1 — Field Transformer (por trimestre)"):
            st.markdown(
                f"- {camadas_field} bloco(s) Pre-LN, {cabecas_field} cabeça(s), d={d_field}.\n"
                f"- {n_campos} embeddings próprios + `[CLS]`; máscara M ignora padding.\n"
                "- O estado `[CLS]` de cada trimestre é projetado para a sequência.")
        with st.expander("Nível 2 — Sequence Transformer (ao longo de K trimestres)"):
            st.markdown(
                f"- {camadas_seq} bloco(s) Pre-LN, {cabecas_seq} cabeça(s), d={d_seq}.\n"
                "- O logit de classificação vem do último trimestre com M=1.\n"
                f"- Horizonte de {horizonte} dias; limiar = max F1 na validação;\n"
                "  dropout usado no treino: "
                f"{dropout:.2f}.")
    with col_b:
        st.markdown("#### Vocabulário por campo (tokens do treino)")
        df_v = pd.DataFrame(
            [{"campo": c, "vocab": int(vocabs.get(c, 0)),
              "tipo": "trimestre (2..5)" if c == "trimestre" else "numérico (faixas)"}
             for c in nomes])
        st.dataframe(df_v, use_container_width=True, hide_index=True, height=420)
        with st.expander("Convenção de tokens (= `metadados.json`)"):
            st.markdown(
                "- 0 = ausente (inclui NaN/inf — corrigido); 1 = `[MASK]` (só pré-treino).\n"
                "- 2..(n+1) = faixas de quantis ajustadas somente no treino.\n"
                "- Trimestre: 2..5 para 1º..4º trimestre.\n"
                "- Inferência reaproveita os limites, sem reajuste.")
        with st.expander(f"Traço de formas (B amostras, K={janela_k})"):
            st.code(
                f"tokens           : (B, {janela_k}, {n_campos}) int64\n"
                f"máscara M        : (B, {janela_k}) bool\n"
                f"field encoder    : (B*{janela_k}, {n_campos + 1}, {d_field})\n"
                f"CLS por trimestre: (B, {janela_k}, {d_field}) -> (B, {janela_k}, {d_seq})\n"
                f"seq encoder      : (B, {janela_k}, {d_seq}) [Pre-LN]\n"
                f"logit CLS        : (B,) -> sigmoid -> P({horizonte}d)",
                language="text")
    st.caption(f"Checkpoint: {cfg if cfg else '-'} | limiar={limiar:.3f} | "
               f"dispositivo={(info or {}).get('dispositivo', '-')}")


def exibir_treinamento():
    """Painel de controle e monitoramento do treino hierárquico do TabFormer."""
    st.markdown("### Treinamento e ajuste fino do TabFormer hierárquico")
    st.write(
        "Fase 1: pré-treino mascarado (MTF) no Field Transformer. "
        "Fase 2: classificação de *distress* no estado do último trimestre válido "
        "do Sequence Transformer. A configuração canônica está em `config/experiment.yaml`."
    )

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### Parâmetros de Treinamento")
        epocas_pre = st.number_input("Épocas de Pré-Treino (MTF)", min_value=1, max_value=50, value=2)
        epocas_cls = st.number_input("Épocas de Classificação", min_value=1, max_value=50, value=3)
        lr = st.number_input("Taxa de Aprendizado (LR)", min_value=1e-5, max_value=1e-2, value=3e-4, format="%.5f")
        tamanho_lote = st.selectbox("Tamanho do Lote (Batch Size)", [64, 128, 256, 512], index=0)
        teste_rapido = st.checkbox(
            "Modo teste rápido (todos os positivos + amostra de negativos, poucas épocas)",
            value=True,
        )

    with col2:
        st.markdown("#### Ações")
        st.write("Inicie o treino em segundo plano. O log fica em `outputs/tabformer_app.log`.")

        btn_treinar = st.button("Iniciar Treinamento do Modelo", type="primary")
        if btn_treinar:
            comando = [
                sys.executable, "-m", "src.modeling.train_tabformer",
                "--epocas-pre-treino", str(epocas_pre),
                "--epocas-ajuste", str(epocas_cls),
                "--taxa-aprendizado", str(lr),
                "--tamanho-lote", str(tamanho_lote),
            ]
            if teste_rapido:
                comando.append("--teste-rapido")
            caminhos.caminho_log_treino().parent.mkdir(parents=True, exist_ok=True)
            with open(LOG_TREINO, "w", encoding="utf-8") as log_file:
                subprocess.Popen(comando, stdout=log_file, stderr=subprocess.STDOUT,
                                 cwd=str(paths.RAIZ))
            st.success("Treinamento iniciado em segundo plano! Acompanhe o log abaixo.")

        btn_atualizar = st.button("Atualizar Log de Treinamento")

    st.markdown("---")
    st.markdown("#### Log de Execução Atual")
    if LOG_TREINO.exists():
        with open(LOG_TREINO, "r", encoding="utf-8", errors="replace") as f:
            linhas = f.readlines()
            conteudo_log = "".join(linhas[-50:])
        st.text_area("Últimas 50 linhas do log:", conteudo_log, height=300)
    else:
        st.info("Nenhum log de treinamento encontrado no momento.")


def pagina_tabformer(lf=None, wf=None, regesp=None):
    """Ponto de entrada da aba TabFormer no Streamlit."""
    st.markdown("## TabFormer hierárquico: detecção de *distress* bancário")
    st.markdown(
        "*Field Transformer por trimestre + Sequence Transformer com máscara temporal — "
        "IFData 2000–2024, horizontes de 180/365/730 dias e *reporting lag* de 60 dias.*"
    )

    tem_modelo = ARQ_MODELO.exists()
    metricas = carregar_metricas(str(ARQ_METRICAS)) or {}

    abas = st.tabs([
        "Métricas & Desempenho",
        "Detecção Interativa",
        "Radar de Risco",
        "Diagnóstico Individual",
        "Arquitetura",
        "Treinar Modelo",
    ])

    with abas[0]:
        if metricas:
            exibir_metricas(metricas)
        else:
            st.warning("Métricas de teste ainda não geradas. Treine o modelo na aba correspondente.")

    with abas[1]:
        if tem_modelo:
            df_full, mapa_nomes = carregar_dados_tabformer()
            modelo, meta, limiar_ckpt, _ = obter_classificador()
            if df_full is not None and meta is not None:
                limiar_det = limiar_ckpt if limiar_ckpt is not None else (
                    metricas.get("limiar", 0.5) if metricas else 0.5)
                exibir_deteccao_interativa(df_full, mapa_nomes, meta, limiar_det)
            else:
                st.warning("Atributos contínuos (`features_continuous.parquet`) ou metadados não encontrados.")
        else:
            st.warning("Classificador TabFormer não encontrado. Execute o treinamento primeiro.")

    with abas[2]:
        if tem_modelo:
            limiar = metricas.get("limiar", 0.5) if metricas else 0.5
            df_pred = calcular_previsoes_teste()
            if df_pred is not None:
                exibir_radar_risco(df_pred, limiar)
            else:
                st.warning("Não foi possível carregar as previsões de teste.")
        else:
            st.warning("Classificador TabFormer não encontrado. Execute o treinamento primeiro.")

    with abas[3]:
        if tem_modelo:
            limiar = metricas.get("limiar", 0.5) if metricas else 0.5
            df_pred = calcular_previsoes_teste()
            if df_pred is not None:
                exibir_diagnostico_individual(df_pred, limiar)
            else:
                st.warning("Não foi possível carregar as previsões.")
        else:
            st.warning("Classificador TabFormer não encontrado.")

    with abas[4]:
        exibir_arquitetura()

    with abas[5]:
        exibir_treinamento()