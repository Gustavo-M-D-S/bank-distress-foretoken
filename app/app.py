# -*- coding: utf-8 -*-
"""IFData — análise exploratória com destaque de falidas e comparação entre bancos."""
import os
import sys
import warnings
from datetime import datetime
import numpy as np
import pandas as pd
import streamlit as st

# A raiz entra no sys.path para que o app funcione tanto com
# `streamlit run app/app.py` quanto com `python -m app.app`.
_RAIZ_PROJETO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _RAIZ_PROJETO not in sys.path:
    sys.path.insert(0, _RAIZ_PROJETO)

from app import caminhos
from app.pagina_tabformer import pagina_tabformer
from app.pagina_comportamento import pagina_comportamento
warnings.filterwarnings("ignore")

st.set_page_config(page_title="IFData EDA", page_icon="", layout="wide", initial_sidebar_state="expanded")

ARQ_LONGO = caminhos.caminho_painel_longo()
ARQ_WIDE = caminhos.caminho_painel_largo()
ARQ_RELATORIO = caminhos.caminho_relatorio()
ARQ_REGESP = caminhos.caminho_regesp()

@st.cache_data(ttl=3600, show_spinner="Carregando...")
def carregar_dados():
    longo = caminhos.ler_tabela(ARQ_LONGO)
    wide = caminhos.ler_tabela(ARQ_WIDE)
    longo["data"] = pd.to_datetime(longo["ano_mes"].astype(str), format="%Y%m")
    longo["ano"] = longo["data"].dt.year
    longo["trimestre"] = longo["data"].dt.quarter
    wide["data"] = pd.to_datetime(wide["ano_mes"].astype(str), format="%Y%m")
    wide["ano"] = wide["data"].dt.year
    wide["trimestre"] = wide["data"].dt.quarter
    # Filtrar de 2000 em diante.
    # IMPORTANTE: o campo tipo_instituicao TEM codificação diferente por fonte:
    #   BacenR (2000-2013) grava "2" e API Olinda (2014-2024) grava "1",
    #   mas ambos representam as MESMAS instituições financeiras creditárias
    #   baixadas pelo usuário. Portanto NÃO filtramos por tipo_instituicao.
    longo = longo[longo["ano"] >= 2000].copy()
    wide = wide[wide["ano"] >= 2000].copy()
    # Filtra o painel largo pelos códigos presentes no longo (qualquer tipo/fonte)
    codigos = set(longo["cod_inst"].unique())
    wide = wide[wide["cod_inst"].isin(codigos)].copy()
    return longo, wide

@st.cache_data(ttl=3600)
def carregar_regesp():
    """REGESP agregado por instituição, pronto para os gráficos do app."""
    reg = caminhos.carregar_regesp()
    if reg.empty:
        return pd.DataFrame()
    reg = reg[(reg["data_inicio"].dt.year >= 2000) &
              (reg["data_inicio"].dt.year <= 2024)].copy()
    if reg.empty:
        return pd.DataFrame()
    coluna_situacao = ("Situacao" if "Situacao" in reg.columns
                       else "Situação")
    infos = reg.groupby("cnpj8").agg(
        nome_falida=("NomeIf", "first"),
        data_falencia=("data_inicio", "min"),
        data_fim=("data_fim", "max"),
        tipo_regime=("TipoRegime", "first"),
        situacao=(coluna_situacao, "first"),
        total_registros=("Id", "count"),
    ).reset_index()
    return infos

@st.cache_data(ttl=3600)
def carregar_relatorio():
    """Relatório de padronização em `data/interim/`."""
    caminho = caminhos.caminho_relatorio()
    if caminho.exists():
        with open(caminho, "r", encoding="utf-8", errors="replace") as f:
            return f.read()
    return "Relatório não encontrado."

def fmt_brl(v):
    if pd.isna(v): return "N/A"
    if abs(v) >= 1e9: return f"R$ {v/1e9:,.2f} bi"
    if abs(v) >= 1e6: return f"R$ {v/1e6:,.2f} mi"
    if abs(v) >= 1e3: return f"R$ {v/1e3:,.2f} mil"
    return f"R$ {v:,.2f}"

def fmt_num(v):
    if pd.isna(v): return "N/A"
    if isinstance(v, float): return f"{v:,.4f}"
    return f"{v:,}"

def aplicar_filtros(longo, wide):
    st.sidebar.markdown("## Filtros")
    st.sidebar.info("Instituições Financeiras Creditárias | 2000-2024\n(combinação BacenR 2000-2013 + API Olinda 2014-2024)")
    anos = sorted(longo["ano"].unique())
    ano_min = st.sidebar.selectbox("Ano inicial", anos, index=0)
    ano_max = st.sidebar.selectbox("Ano final", anos, index=len(anos) - 1)
    rels = sorted(longo["nome_relatorio"].unique())
    rel_sel = st.sidebar.multiselect("Relatório", rels, default=rels)
    mask = (longo["ano"] >= ano_min) & (longo["ano"] <= ano_max) & (longo["nome_relatorio"].isin(rel_sel))
    lf = longo[mask].copy()
    chaves = set(zip(lf["cod_inst"], lf["ano_mes"]))
    wf = wide[wide.apply(lambda r: (r["cod_inst"], r["ano_mes"]) in chaves, axis=1)].copy()
    st.sidebar.markdown(f"**Registros:** {len(lf):,}")
    st.sidebar.markdown(f"**Instituições:** {lf['cod_inst'].nunique():,}")
    st.sidebar.markdown(f"**Períodos:** {lf['ano_mes'].nunique()}")
    return lf, wf

def pagina_visao_geral(longo, wide, regesp):
    st.markdown("# Visão Geral dos Dados")
    st.markdown("---")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Instituições", f"{longo['cod_inst'].nunique():,}")
    c2.metric("Períodos", f"{longo['ano_mes'].nunique()}")
    c3.metric("Registros", f"{len(longo):,}")
    c4.metric("Ano inicio", f"{longo['ano'].min()}")
    c5.metric("Ano fim", f"{longo['ano'].max()}")
    # Destaque falidas
    if len(regesp) > 0:
        falidas_no_painel = set(regesp["cnpj8"]) & set(longo["cod_inst"].unique())
        st.error(f"**{len(falidas_no_painel)} instituição(ões) falidas/regime especial detectadas no painel**")
        with st.expander("Ver instituições falidas no painel"):
            for _, r in regesp[regesp["cnpj8"].isin(falidas_no_painel)].iterrows():
                st.markdown(f"- **{r['cnpj8']}** | {r['nome_falida']} | Falência: {str(r['data_falencia'])[:10]} | {r['tipo_regime']}")
    st.markdown("---")
    st.markdown("### Contas por Relatório")
    resumo = longo.groupby("nome_relatorio").agg(contas=("nome_coluna", "nunique"), registros=("saldo", "count"), insts=("cod_inst", "nunique")).reset_index().rename(columns={"nome_relatorio": "Relatório"})
    st.dataframe(resumo, use_container_width=True, hide_index=True)
    st.markdown("### Cobertura Temporal")
    cob = longo.groupby("ano_mes").agg(inst=("cod_inst", "nunique"), regs=("saldo", "count")).reset_index().sort_values("ano_mes")
    cob["período"] = cob["ano_mes"].astype(str)
    ca, cb = st.columns(2)
    ca.markdown("**Instituições por período**")
    ca.bar_chart(cob.set_index("período")["inst"])
    cb.markdown("**Registros por período**")
    cb.bar_chart(cob.set_index("período")["regs"])

def pagina_qualidade(longo, wide, regesp):
    st.markdown("# Qualidade dos Dados")
    st.markdown("---")
    with st.expander("Relatório de Padronização", expanded=False):
        st.text(carregar_relatorio())
    st.markdown("---")
    st.markdown("### Dados Faltantes")
    nulos = longo.isnull().sum().reset_index()
    nulos.columns = ["Coluna", "Nulos"]
    nulos["%"] = (nulos["Nulos"] / len(longo) * 100).round(4)
    nulos = nulos[nulos["Nulos"] > 0].sort_values("Nulos", ascending=False)
    if len(nulos) > 0:
        st.dataframe(nulos, use_container_width=True, hide_index=True)
    else:
        st.success("Nenhum dado faltante!")
    st.markdown("---")
    st.markdown("### Distribuição de Saldos")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Saldos > 0", f"{(longo['saldo'] > 0).sum():,}")
    c2.metric("Saldos = 0", f"{(longo['saldo'] == 0).sum():,}")
    c3.metric("Saldos < 0", f"{(longo['saldo'] < 0).sum():,}")
    c4.metric("Saldos NaN", f"{longo['saldo'].isna().sum():,}")
    st.markdown("### Histograma de Saldos (amostra 50k)")
    import matplotlib.pyplot as plt
    amostra = longo["saldo"].dropna().sample(min(50000, len(longo)), random_state=42)
    q99, q01 = amostra.quantile(0.99), amostra.quantile(0.01)
    af = amostra[(amostra >= q01) & (amostra <= q99)]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.hist(af, bins=100, edgecolor="black", alpha=0.7, color="#2196F3")
    ax.set_xlabel("Saldo (R$ mil)")
    ax.set_ylabel("Frequência")
    ax.set_title("Distribuição dos Saldos (percentil 1-99)")
    ax.axvline(0, color="red", linestyle="--", label="Zero")
    ax.legend()
    st.pyplot(fig)
    plt.close()

def pagina_temporal(longo, wide, regesp):
    st.markdown("# Análise Temporal com Destaque de Falidas")
    st.markdown("---")
    contas = sorted(longo["nome_coluna_completa"].unique())
    conta = st.selectbox("Conta para análise:", contas, index=0)
    dc = longo[longo["nome_coluna_completa"] == conta].copy()
    if len(dc) == 0:
        st.warning("Nenhum dado para esta conta.")
        return
    # Identificar falidas
    codigos_falidos = set(regesp["cnpj8"]) if len(regesp) > 0 else set()
    dc["falida"] = dc["cod_inst"].isin(codigos_falidos)
    dc["is_falida"] = dc["falida"].map({True: "FALIDA", False: "Normal"})
    st.markdown(f"**Conta:** {conta} | **Registros:** {len(dc):,}")
    if dc["falida"].any():
        st.warning(f"{dc[dc['falida']]['cod_inst'].nunique()} instituição(ões) falidas detectadas neste gráfico")
    st.markdown("### Evolução Temporal - Todas as Instituições")
    import matplotlib.pyplot as plt
    import plotly.express as px
    stats = dc.groupby("ano_mes")["saldo"].agg(["mean", "median"]).reset_index().sort_values("ano_mes")
    stats.columns = ["Período", "Média", "Mediana"]
    ca, cb = st.columns(2)
    ca.markdown("**Média e Mediana (todas)**")
    ca.line_chart(stats.set_index("Período")[["Média", "Mediana"]])
    cb.markdown("**Instituições falidas vs normais**")
    por_tipo = dc.groupby(["ano_mes", "is_falida"])["saldo"].mean().reset_index()
    por_tipo.columns = ["Período", "Tipo", "Saldo"]
    pivot = por_tipo.pivot(index="Período", columns="Tipo", values="Saldo").fillna(0)
    cb.line_chart(pivot)
    st.markdown("### Comparação: Falidas vs Normais (Boxplot)")
    fig, ax = plt.subplots(figsize=(10, 5))
    normais = dc[~dc["falida"]]["saldo"].dropna()
    falidas = dc[dc["falida"]]["saldo"].dropna()
    if len(normais) > 0:
        ax.boxplot([normais], positions=[1], widths=0.6, patch_artist=True,
                   boxprops=dict(facecolor="#2196F3", alpha=0.7), labels=["Normais"])
    if len(falidas) > 0:
        ax.boxplot([falidas], positions=[2], widths=0.6, patch_artist=True,
                   boxprops=dict(facecolor="red", alpha=0.7), labels=["Falidas"])
    ax.set_ylabel("Saldo (R$ mil)")
    ax.set_title("Distribuição: Normais (azul) vs Falidas (vermelho)")
    ax.grid(True, alpha=0.3)
    st.pyplot(fig)
    plt.close()
    st.markdown("### Detalhamento por Instituição Falida")
    if dc["falida"].any():
        for cod in dc[dc["falida"]]["cod_inst"].unique():
            inst_data = dc[dc["cod_inst"] == cod]
            nome = regesp[regesp["cnpj8"] == cod]["nome_falida"].values[0] if len(regesp[regesp["cnpj8"] == cod]) > 0 else cod
            data_fal = regesp[regesp["cnpj8"] == cod]["data_falencia"].values[0] if len(regesp[regesp["cnpj8"] == cod]) > 0 else "N/A"
            tipo_reg = regesp[regesp["cnpj8"] == cod]["tipo_regime"].values[0] if len(regesp[regesp["cnpj8"] == cod]) > 0 else "N/A"
            situacao = regesp[regesp["cnpj8"] == cod]["situacao"].values[0] if len(regesp[regesp["cnpj8"] == cod]) > 0 else "N/A"
            with st.expander(f"{cod} - {nome[:50]} | Falência: {str(data_fal)[:10]} | {tipo_reg}"):
                st.markdown(f"**CNPJ raiz:** {cod}")
                st.markdown(f"**Nome:** {nome}")
                st.markdown(f"**Data falência:** {str(data_fal)[:10]}")
                st.markdown(f"**Tipo regime:** {tipo_reg}")
                st.markdown(f"**Situação:** {situacao}")
                st.markdown("**Evolução do saldo:**")
                st.line_chart(inst_data.set_index("ano_mes")["saldo"])
    st.markdown("### Top 10 (período mais recente)")
    pr = dc["ano_mes"].max()
    top = dc[dc["ano_mes"] == pr].nlargest(10, "saldo")[["cod_inst", "saldo", "is_falida"]].reset_index(drop=True)
    top.columns = ["Cod Inst", "Saldo", "Status"]
    top["Saldo"] = top["Saldo"].apply(fmt_brl)
    st.dataframe(top, use_container_width=True, hide_index=True)

def pagina_comparar(longo, wide, regesp):
    st.markdown("# Comparar Instituições Financeiras")
    st.markdown("---")
    codigos = sorted(longo["cod_inst"].unique())
    # Marcar falidas no select
    codigos_falidos = set(regesp["cnpj8"]) if len(regesp) > 0 else set()
    labels = []
    for c in codigos:
        if c in codigos_falidos:
            nome = regesp[regesp["cnpj8"] == c]["nome_falida"].values[0][:40] if len(regesp[regesp["cnpj8"] == c]) > 0 else c
            labels.append(f"{c} - {nome} (FALIDA)")
        else:
            labels.append(f"{c}")
    mapa = dict(zip(labels, codigos))
    selecionados_labels = st.multiselect("Selecione 2 a 5 instituições para comparar:", labels, default=labels[:2] if len(labels) >= 2 else labels)
    if len(selecionados_labels) < 2:
        st.info("Selecione pelo menos 2 instituições para comparar.")
        return
    if len(selecionados_labels) > 5:
        st.warning("Máximo 5 instituições para melhor visualização.")
        selecionados_labels = selecionados_labels[:5]
    selecionados = [mapa[l] for l in selecionados_labels]
    # Info das selecionadas
    st.markdown("### Instituições Selecionadas")
    for cod in selecionados:
        is_falida = cod in codigos_falidos
        if is_falida:
            nome = regesp[regesp["cnpj8"] == cod]["nome_falida"].values[0]
            data_fal = regesp[regesp["cnpj8"] == cod]["data_falencia"].values[0]
            tipo_reg = regesp[regesp["cnpj8"] == cod]["tipo_regime"].values[0]
            st.error(f"**{cod}** - {nome} | **FALIDA** em {str(data_fal)[:10]} | {tipo_reg}")
        else:
            st.info(f"**{cod}** - Instituição normal")
    # Selecionar conta para comparar
    contas = sorted(longo["nome_coluna_completa"].unique())
    conta = st.selectbox("Conta para comparação:", contas, index=0)
    dc = longo[(longo["nome_coluna_completa"] == conta) & (longo["cod_inst"].isin(selecionados))].copy()
    if len(dc) == 0:
        st.warning("Nenhum dado para as instituições selecionadas.")
        return
    st.markdown("### Evolução Comparada")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(12, 6))
    cores = ["#2196F3", "#4CAF50", "#FF9800", "#9C27B0", "#F44336"]
    for i, cod in enumerate(selecionados):
        inst = dc[dc["cod_inst"] == cod].sort_values("ano_mes")
        cor = "red" if cod in codigos_falidos else cores[i % len(cores)]
        estilo = "--" if cod in codigos_falidos else "-"
        ax.plot(inst["ano_mes"], inst["saldo"], color=cor, linestyle=estilo, linewidth=2, label=cod, marker="o", markersize=3)
    ax.set_xlabel("Período")
    ax.set_ylabel("Saldo (R$ mil)")
    ax.set_title(f"Comparação: {conta[:50]}")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()
    st.markdown("### Tabela Comparativa (último período)")
    ultimo_periodo = dc["ano_mes"].max()
    comp = dc[dc["ano_mes"] == ultimo_periodo][["cod_inst", "saldo"]].copy()
    comp.columns = ["Cod Inst", "Saldo"]
    comp["Saldo (R$)"] = comp["Saldo"].apply(fmt_brl)
    comp["Status"] = comp["Cod Inst"].apply(lambda x: "FALIDA" if x in codigos_falidos else "Normal")
    st.dataframe(comp[["Cod Inst", "Status", "Saldo (R$)"]], use_container_width=True, hide_index=True)
    st.markdown("### Estatísticas Comparativas")
    stats_list = []
    for cod in selecionados:
        inst = dc[dc["cod_inst"] == cod]["saldo"].dropna()
        if len(inst) > 0:
            stats_list.append({
                "Cod Inst": cod,
                "Status": "FALIDA" if cod in codigos_falidos else "Normal",
                "N": len(inst),
                "Média": fmt_brl(inst.mean()),
                "Mediana": fmt_brl(inst.median()),
                "Min": fmt_brl(inst.min()),
                "Max": fmt_brl(inst.max()),
                "Desvio": fmt_brl(inst.std())
            })
    if stats_list:
        st.dataframe(pd.DataFrame(stats_list), use_container_width=True, hide_index=True)

def pagina_indicadores(longo, wide, regesp):
    st.markdown("# Indicadores Financeiros")
    st.markdown("---")
    cols = [c for c in wide.columns if c not in ["cod_inst", "ano_mes", "data", "ano", "trimestre"]]
    st.markdown(f"**{len(cols)} colunas disponíveis.**")
    with st.expander("Ver colunas"):
        for c in cols:
            st.code(c)
    st.markdown("---")
    ca = [c for c in cols if "Ativo Total" in c and "Ajustado" not in c]
    cp = [c for c in cols if "Patrim" in c and "Liqu" in c]
    cl = [c for c in cols if "Lucro" in c or "Resultado" in c]
    cr = [c for c in cols if "Receitas de Intermedia" in c]
    cd = [c for c in cols if "Despesas de Intermedia" in c]
    cc = [c for c in cols if "Opera" in c and "Credito" in c and "Liqu" in c]
    wc = wide.copy()
    if ca: wc["ativo"] = wc[ca[0]]
    if cp: wc["pat"] = wc[cp[0]]
    if cl: wc["res"] = wc[cl[0]]
    if cr: wc["rec"] = wc[cr[0]]
    if cd: wc["des"] = wc[cd[0]]
    if cc: wc["oc"] = wc[cc[0]]
    inds = []
    if "ativo" in wc and "pat" in wc:
        wc["alav"] = np.where(wc["pat"] != 0, wc["ativo"] / wc["pat"], np.nan); inds.append("alav")
    if "res" in wc and "pat" in wc:
        wc["roe"] = np.where(wc["pat"] != 0, wc["res"] / wc["pat"] * 100, np.nan); inds.append("roe")
    if "res" in wc and "ativo" in wc:
        wc["roa"] = np.where(wc["ativo"] != 0, wc["res"] / wc["ativo"] * 100, np.nan); inds.append("roa")
    if "rec" in wc and "des" in wc:
        wc["marg"] = np.where(wc["rec"] != 0, (wc["rec"] + wc["des"]) / wc["rec"] * 100, np.nan); inds.append("marg")
    if "oc" in wc and "ativo" in wc:
        wc["pcred"] = np.where(wc["ativo"] != 0, wc["oc"] / wc["ativo"] * 100, np.nan); inds.append("pcred")
    if not inds:
        st.warning("Não foi possivel calcular indicadores.")
        return
    st.markdown("### Estatísticas")
    st.dataframe(wc[inds].describe().T, use_container_width=True)
    st.markdown("### Evolução")
    ev = wc.groupby("ano")[inds].mean().reset_index()
    ip = st.selectbox("Indicador:", inds)
    ca, cb = st.columns(2)
    ca.line_chart(ev.set_index("ano")[[ip]])
    cb.dataframe(ev[["ano", ip]].rename(columns={"ano": "Ano"}), use_container_width=True, hide_index=True)
    # Gráfico com destaque falidas
    st.markdown("### Indicador: Falidas vs Normais ao longo do tempo")
    codigos_falidos = set(regesp["cnpj8"]) if len(regesp) > 0 else set()
    if codigos_falidos and ip in wc.columns:
        wc_temp = wc.copy()
        wc_temp["tipo"] = wc_temp["cod_inst"].apply(lambda x: "FALIDA" if x in codigos_falidos else "Normal")
        ev_tipo = wc_temp.groupby(["ano", "tipo"])[ip].mean().reset_index()
        pivot = ev_tipo.pivot(index="ano", columns="tipo", values=ip).fillna(0)
        st.line_chart(pivot)

def pagina_correlacao(longo, wide, regesp):
    st.markdown("# Correlação")
    st.markdown("---")
    cols = [c for c in wide.columns if c not in ["cod_inst", "ano_mes", "data", "ano", "trimestre"]]
    sel = st.multiselect("Colunas:", cols, default=cols[:8] if len(cols) >= 8 else cols)
    if len(sel) < 2:
        st.warning("Selecione pelo menos 2 colunas.")
        return
    dc = wide[sel].dropna()
    st.markdown(f"**{len(dc):,} observações validas.**")
    cm = dc.corr()
    import matplotlib.pyplot as plt
    import seaborn as sns
    fig, ax = plt.subplots(figsize=(max(8, len(sel)), max(6, len(sel) * 0.7)))
    sns.heatmap(cm, annot=True, fmt=".2f", cmap="RdBu_r", center=0, vmin=-1, vmax=1, square=True, linewidths=0.5, ax=ax)
    ax.set_title("Correlação de Pearson")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()
    pares = []
    for i in range(len(cm.columns)):
        for j in range(i + 1, len(cm.columns)):
            pares.append({"V1": cm.columns[i], "V2": cm.columns[j], "R": cm.iloc[i, j]})
    pdf = pd.DataFrame(pares)
    pdf["A"] = pdf["R"].abs()
    pdf = pdf.sort_values("A", ascending=False).head(20).drop(columns=["A"])
    st.dataframe(pdf, use_container_width=True, hide_index=True)

def pagina_distribuicao(longo, wide, regesp):
    st.markdown("# Distribuição")
    st.markdown("---")
    rels = sorted(longo["nome_relatorio"].unique())
    rel = st.selectbox("Relatório:", rels)
    contas = sorted(longo[longo["nome_relatorio"] == rel]["nome_coluna_completa"].unique())
    conta = st.selectbox("Conta:", contas)
    dados = longo[(longo["nome_relatorio"] == rel) & (longo["nome_coluna_completa"] == conta)]["saldo"].dropna()
    inc = st.checkbox("Incluir zeros", value=True)
    if not inc:
        dados = dados[dados != 0]
    if len(dados) == 0:
        st.warning("Sem dados.")
        return
    q99, q01 = dados.quantile(0.99), dados.quantile(0.01)
    q95, q05 = dados.quantile(0.95), dados.quantile(0.05)
    ls = st.slider("Limite sup", int(q05), int(q99 * 1.5), int(q95))
    li = st.slider("Limite inf", int(q01 * 1.5), int(q95), int(q05))
    df_ = dados[(dados >= li) & (dados <= ls)]
    import matplotlib.pyplot as plt
    from scipy import stats as sp
    c1, c2 = st.columns(2)
    with c1:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.hist(df_, bins=80, edgecolor="black", alpha=0.7, color="#4CAF50", density=True)
        ax.set_xlabel("Saldo (R$ mil)")
        ax.set_ylabel("Densidade")
        ax.set_title(f"Histograma - {conta[:40]}")
        ax.axvline(df_.mean(), color="red", linestyle="--", label=f"Média: {fmt_brl(df_.mean())}")
        ax.axvline(df_.median(), color="blue", linestyle="--", label=f"Mediana: {fmt_brl(df_.median())}")
        ax.legend(fontsize=8)
        st.pyplot(fig)
        plt.close()
    with c2:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.boxplot(df_, vert=True)
        ax.set_ylabel("Saldo (R$ mil)")
        ax.set_title(f"Boxplot - {conta[:40]}")
        st.pyplot(fig)
        plt.close()
    st.markdown("### Estatísticas")
    ca, cb, cc, cd, ce = st.columns(5)
    ca.metric("N", fmt_num(len(df_)))
    cb.metric("Média", fmt_brl(df_.mean()))
    cc.metric("Mediana", fmt_brl(df_.median()))
    cd.metric("Desvio", fmt_brl(df_.std()))
    cv = f"{df_.std()/df_.mean()*100:.2f}%" if df_.mean() != 0 else "N/A"
    ce.metric("CV", cv)
    cf, cg = st.columns(2)
    cf.metric("Skew", f"{sp.skew(df_):.4f}")
    cg.metric("Kurt", f"{sp.kurtosis(df_):.4f}")
    if len(df_) >= 20:
        sw_s, sw_p = sp.shapiro(df_.sample(min(5000, len(df_)), random_state=42))
        st.markdown(f"**Shapiro-Wilk:** stat={sw_s:.4f}, p={sw_p:.6f}")
        st.info("NÃO normal (p<0.05)" if sw_p < 0.05 else "Normal (p>=0.05)")

def pagina_concentracao(longo, wide, regesp):
    st.markdown("# Concentração")
    st.markdown("---")
    cols = [c for c in wide.columns if c not in ["cod_inst", "ano_mes", "data", "ano", "trimestre"]]
    var = st.selectbox("Variável:", cols, index=0)
    per = sorted(wide["ano_mes"].unique())
    período = st.selectbox("Período:", per, index=len(per) - 1)
    dp = wide[wide["ano_mes"] == período][["cod_inst", var]].dropna()
    dp = dp[dp[var] > 0].sort_values(var, ascending=False)
    if len(dp) == 0:
        st.warning("Sem dados.")
        return
    st.markdown(f"**{período} | {len(dp):,} instituições**")
    st.markdown("### Top 20")
    t20 = dp.head(20).reset_index(drop=True)
    t20.index = t20.index + 1
    t20.columns = ["Cod", var]
    st.dataframe(t20, use_container_width=True)
    vals = dp[var].values
    total = vals.sum()
    st.markdown("### Índices")
    if total > 0:
        cr4 = vals[:4].sum() / total * 100 if len(vals) >= 4 else 100
        cr8 = vals[:8].sum() / total * 100 if len(vals) >= 8 else 100
        cr20 = vals[:20].sum() / total * 100 if len(vals) >= 20 else 100
        hhi = ((vals / total) ** 2).sum() * 10000
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("CR4", f"{cr4:.2f}%")
        c2.metric("CR8", f"{cr8:.2f}%")
        c3.metric("CR20", f"{cr20:.2f}%")
        c4.metric("HHI", f"{hhi:,.0f}")
        st.caption("HHI: <1500 pouco | 1500-2500 moderado | >2500 alto")
    import matplotlib.pyplot as plt
    st.markdown("### Curva de Lorenz")
    n = len(vals)
    lorenz = np.cumsum(np.sort(vals)) / total
    pct = np.arange(1, n + 1) / n
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(pct, lorenz, label="Lorenz", color="#2196F3")
    ax.plot([0, 1], [0, 1], "r--", label="Igualdade")
    ax.fill_between(pct, lorenz, pct, alpha=0.2, color="gray")
    ax.set_xlabel("% Instituições")
    ax.set_ylabel("% Variável")
    ax.set_title(f"Lorenz - {var[:50]} ({período})")
    ax.legend()
    ax.grid(True, alpha=0.3)
    st.pyplot(fig)
    plt.close()
    st.markdown("### Evolução")
    evc = []
    for p in per:
        dp2 = wide[wide["ano_mes"] == p][["cod_inst", var]].dropna()
        dp2 = dp2[dp2[var] > 0].sort_values(var, ascending=False)
        v = dp2[var].values
        t = v.sum()
        if t > 0 and len(v) >= 4:
            evc.append({"P": p, "CR4": v[:4].sum() / t * 100, "HHI": ((v / t)**2).sum() * 10000})
    if evc:
        ef = pd.DataFrame(evc)
        cx, cy = st.columns(2)
        cx.line_chart(ef.set_index("P")[["CR4"]])
        cy.line_chart(ef.set_index("P")[["HHI"]])

def pagina_dados_brutos(longo, wide, regesp):
    st.markdown("# Dados Brutos")
    st.markdown("---")
    aba = st.radio("Formato:", ["Wide", "Longo"], horizontal=True)
    if aba == "Wide":
        st.markdown(f"**{wide.shape[0]:,} x {wide.shape[1]}**")
        cls = list(wide.columns)
        sel = st.multiselect("Colunas:", cls, default=cls[:15])
        if not sel: sel = cls[:15]
        fi = st.text_input("Filtrar cod_inst:")
        d = wide[sel].copy()
        if fi: d = d[wide["cod_inst"].astype(str).str.contains(fi)]
        st.dataframe(d, use_container_width=True, height=500)
        st.download_button("CSV", d.to_csv(index=False, sep=";").encode("utf-8"), "wide.csv", "text/csv")
    else:
        st.markdown(f"**{longo.shape[0]:,} x {longo.shape[1]}**")
        r1, r2 = st.columns(2)
        fr = r1.multiselect("Relatório:", sorted(longo["nome_relatorio"].unique()))
        fi = r2.text_input("Filtrar cod_inst:")
        d = longo.copy()
        if fr: d = d[d["nome_relatorio"].isin(fr)]
        if fi: d = d[d["cod_inst"].astype(str).str.contains(fi)]
        if len(d) > 100000:
            st.warning(f"100k de {len(d):,}")
            d = d.head(100000)
        st.dataframe(d, use_container_width=True, height=500)
        st.download_button("CSV", d.to_csv(index=False, sep=";").encode("utf-8"), "longo.csv", "text/csv")

def pagina_sobre():
    st.markdown("# Sobre")
    st.markdown(""" **IFData - Análise Exploratória (BCB 2000-2024)**
    - 2000-2013: BacenR (`tipo_instituicao=2` no CSV cru) + 2014-2024: API Olinda (`TipoInstituicao=1`) — mesmo conjunto de instituições, **codificação diferente por fonte**, por isso não filtramos por tipo
    - A análise cobre **Instituições Financeiras Creditárias** (bancos, financeiras, sociedades de crédito, cooperativas, corretoras e distribuidoras que reportam ao IFDATA)
    - 1994-1999: Semestral (fora do escopo)
    - Ativo: 16 contas | Passivo: 23 | Resultado: 30
    - **Falidas**: dados do REGESP (Regimes Especiais do BCB) cruzados por CNPJ raiz
    """)

def main():
    st.markdown("## IFData - Análise Exploratória + Falidas")
    st.markdown("*BCB 2000-2024 | Dados a partir de 2000*")
    st.caption("Versão inicial de testes (MVP): interface simplificada, sem icones.")
    try:
        longo, wide = carregar_dados()
        regesp = carregar_regesp()
    except Exception as e:
        st.error(f"Erro: {e}")
        return
    st.sidebar.markdown("---")
    st.sidebar.markdown("## Navegação")
    # Pedido de troca de pagina vindo do atalho da area principal: precisa ser
    # aplicado ANTES de o radio existir, para poder alterar a chave do widget.
    if "ir_para_tabformer" in st.session_state and st.session_state["ir_para_tabformer"]:
        st.session_state["ir_para_tabformer"] = False
        st.session_state["pagina_atual"] = "TabFormer"
    pags = {"Visão Geral": pagina_visao_geral, "Qualidade": pagina_qualidade,
            "Temporal": pagina_temporal, "Comparar": pagina_comparar,
            "Indicadores": pagina_indicadores,
            "Comportamento": pagina_comportamento,
            "Correlação": pagina_correlacao, "Distribuição": pagina_distribuicao,
            "Concentração": pagina_concentracao, "Dados Brutos": pagina_dados_brutos,
            "TabFormer": pagina_tabformer,
            "Sobre": pagina_sobre}
    # Atalho fixo e visível para a página do TabFormer (deep learning): evita
    # que a aba passe despercebida no rádio de navegação.
    tem_tabformer = caminhos.caminho_metadados().exists()
    rotulo_atalho = ("TabFormer (Deep Learning)"
                     if tem_tabformer else "TabFormer (não treinado ainda)")
    if st.sidebar.button(rotulo_atalho, use_container_width=True,
                          help="Abre a página do modelo TabFormer: métricas, radar de risco, "
                              "detecção interativa, arquitetura e treino."):
        st.session_state["pagina_atual"] = "TabFormer"
        st.rerun()
    pag = st.sidebar.radio("Ir para:", list(pags.keys()), key="pagina_atual")
    if pag not in ("TabFormer", "Sobre"):
        # Aviso na área principal: garante que a página do TabFormer seja
        # encontrada mesmo com a barra lateral recolhida ou a lista cortada.
        col_aviso, col_atalho = st.columns([5, 1])
        col_aviso.caption("O modelo **TabFormer (deep learning)** está na navegação "
                          "lateral — métricas, radar de risco, detecção interativa, arquitetura e treino.")
        if col_atalho.button("Abrir TabFormer", key="atalho_tabformer_principal",
                             use_container_width=True):
            st.session_state["ir_para_tabformer"] = True
            st.rerun()
    if pag == "Sobre":
        pagina_sobre()
    elif pag == "TabFormer":
        pagina_tabformer(longo, wide, regesp)
    else:
        lf, wf = aplicar_filtros(longo, wide)
        pags[pag](lf, wf, regesp)
    st.sidebar.markdown("---")
    st.sidebar.markdown(f"{datetime.now().strftime('%H:%M:%S')} | v2.0")

if __name__ == "__main__":
    main()