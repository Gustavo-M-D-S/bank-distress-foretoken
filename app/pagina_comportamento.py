# -*- coding: utf-8 -*-
"""
pagina_comportamento.py
=======================
Análise de comportamento financeiro das instituições financeiras creditárias:
evolução do VALOR MÉDIO de ativo, passivo, resultado e resumo, comparando
as instituições que faliram (REGESP) com as que não faliram.

As funções são puras — recebem DataFrames e devolvem figuras/tabelas — para
poderem ser reutilizadas em scripts e testes fora do Streamlit.
"""

from __future__ import annotations

import unicodedata

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

COR_FALIDA = "#d62728"
COR_NORMAL = "#1f77b4"

# Colunas de identificação que NÃO são contas financeiras.
COLUNAS_ID = ("cod_inst", "ano_mes", "data", "ano", "trimestre")


def remover_acentos(texto: str) -> str:
    """Remove acentos para comparar nomes de colunas de fontes diferentes."""
    return "".join(
        caractere
        for caractere in unicodedata.normalize("NFD", str(texto))
        if unicodedata.category(caractere) != "Mn"
    ).lower()


def localizar_coluna(colunas, prefixo: str, termos, excluir=()):
    """
    Localiza uma coluna do painel largo pelo prefixo do relatório e por termos.

    Exemplo: localizar_coluna(cols, "Ativo |", ["Ativo Total"],
                              excluir=["Ajustado"]) encontra
    "Ativo | Ativo Total - (k) = (i) - (j)" e ignora a versão ajustada.
    """
    pre = remover_acentos(prefixo)
    termos_norm = [remover_acentos(t) for t in termos]
    excluidos_norm = [remover_acentos(t) for t in excluir]
    for coluna in colunas:
        nome = remover_acentos(coluna)
        if not nome.startswith(pre):
            continue
        if any(termo not in nome for termo in termos_norm):
            continue
        if any(termo in nome for termo in excluidos_norm):
            continue
        return coluna
    return None


def colunas_financeiras(wide):
    """Mapeia os conceitos financeiros para colunas reais do painel largo."""
    colunas = [c for c in wide.columns if c not in COLUNAS_ID]
    mapa = {
        "Ativo total": localizar_coluna(colunas, "Ativo |", ["Ativo Total"],
                                        excluir=["Ajustado"]),
        "Passivo total": localizar_coluna(colunas, "Passivo |", ["Passivo Total"]),
        "Lucro líquido": localizar_coluna(
            colunas, "Demonstração de Resultado |", ["Lucro", "Líquido"]),
        "Patrimônio líquido": localizar_coluna(
            colunas, "Passivo |", ["Patrimônio", "Líquido"]),
    }
    resumo = [c for c in colunas if remover_acentos(c).startswith("resumo |")]
    return mapa, resumo


def marcar_grupos(wide, regesp):
    """
    Classifica cada instituição como FALIDA ou NORMAL pelo CNPJ-raiz (8
    primeiros dígitos), cruzando o painel com o REGESP.

    Devolve também o conjunto de códigos falidos encontrados no painel.
    """
    codigos_falidos = (set(regesp["cnpj8"].dropna())
                       if "cnpj8" in regesp.columns else set())
    df = wide[["cod_inst", "ano_mes"]].copy()
    if "ano" in wide.columns:
        df["ano"] = wide["ano"].values
    else:
        df["ano"] = df["ano_mes"] // 100
    # ano_mes termina em 01, 04, 07 ou 10 -> trimestre 1 a 4
    df["trimestre"] = (df["ano_mes"] % 100) // 3 + 1
    df["periodo"] = (df["ano"].astype(str) + "/T"
                     + df["trimestre"].astype(str))
    df["grupo"] = np.where(
        df["cod_inst"].isin(codigos_falidos), "Falidas", "Normais")
    return df, codigos_falidos


def serie_media(df, coluna: str, chave: str = "ano", indice_base: bool = False):
    """Média da coluna por período e grupo; opcionalmente índice base 100."""
    serie = (df.groupby([chave, "grupo"])[coluna]
               .mean().unstack("grupo").sort_index())
    serie = serie.reindex(columns=["Falidas", "Normais"])
    if indice_base:
        # Cada grupo começa em 100 no primeiro período em que tem dados.
        primeiro = serie.apply(
            lambda s: s.dropna().iloc[0] if s.notna().any() else np.nan)
        serie = serie / primeiro * 100
    return serie


def grafico_comparativo(serie, titulo: str, rotulo_y: str, rotulo_x: str,
                        altura: int = 380):
    """Gráfico de linhas com as duas séries (falidas em vermelho)."""
    figura = go.Figure()
    for grupo, cor in (("Falidas", COR_FALIDA), ("Normais", COR_NORMAL)):
        figura.add_trace(go.Scatter(
            x=serie.index,
            y=serie[grupo],
            name=grupo,
            mode="lines+markers",
            line=dict(color=cor, width=2),
            marker=dict(size=5),
            connectgaps=True,
            hovertemplate="%{x} | " + grupo + ": %{y:,.2f}<extra></extra>",
        ))
    figura.update_layout(
        title=titulo,
        xaxis_title=rotulo_x,
        yaxis_title=rotulo_y,
        hovermode="x unified",
        template="plotly_white",
        height=altura,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        margin=dict(l=70, r=30, t=85, b=55),
    )
    return figura


def fmt_valor(valor) -> str:
    """Formata valores financeiros em mil/mi/bi para as tabelas."""
    if pd.isna(valor):
        return "—"
    sinal = "-" if valor < 0 else ""
    abs_valor = abs(valor)
    if abs_valor >= 1e9:
        return f"{sinal}{abs_valor / 1e9:,.2f} bi"
    if abs_valor >= 1e6:
        return f"{sinal}{abs_valor / 1e6:,.2f} mi"
    if abs_valor >= 1e3:
        return f"{sinal}{abs_valor / 1e3:,.1f} mil"
    return f"{sinal}{abs_valor:,.2f}"


def tabela_media(serie):
    """Tabela com as médias dos dois grupos e a razão falidas/normais."""
    razao = np.where(
        np.abs(serie["Normais"]) > 0,
        serie["Falidas"] / serie["Normais"],
        np.nan,
    )
    return pd.DataFrame({
        "Período": serie.index.astype(str),
        "Falidas": [fmt_valor(v) for v in serie["Falidas"]],
        "Normais": [fmt_valor(v) for v in serie["Normais"]],
        "Falidas/Normais": [f"{v:,.2f}x" if pd.notna(v) else "—"
                            for v in razao],
    })


def tabela_contagens(df, chave: str):
    """Número de instituições de cada grupo por período (para interpretar as médias)."""
    contagens = (df.groupby([chave, "grupo"])["cod_inst"]
                   .nunique().unstack("grupo")
                   .reindex(columns=["Falidas", "Normais"])
                   .fillna(0).astype(int))
    contagens.columns = ["Falidas", "Normais"]
    return contagens.reset_index().rename(columns={chave: "Período"})


def pagina_comportamento(longo, wide, regesp):
    """Página do app: comportamento financeiro falidas vs. normais."""
    st.markdown("# Comportamento financeiro: falidas vs. normais")
    st.markdown(
        "Evolução do **valor médio** de ativo, passivo, resultado e resumo das "
        "**instituições financeiras creditárias** do IFData (2000–2024), "
        "comparando as que faliram (REGESP) com as que não faliram."
    )

    if wide is None or wide.empty:
        st.warning("Não há dados no painel largo para o filtro selecionado.")
        return

    mapa, resumo = colunas_financeiras(wide)
    if not resumo:
        st.warning("Não foram encontradas colunas de resumo no painel largo.")
        return

    df, codigos_falidos = marcar_grupos(wide, regesp)
    st.info(
        f"**{len(codigos_falidos)} instituições falidas** identificadas no painel "
        f"pelo CNPJ-raiz do REGESP | {df['cod_inst'].nunique():,} instituições "
        f"no total | {len(df):,} observações-trimestre"
    )

    col_a, col_b, col_c = st.columns([1, 1, 2])
    granularidade = col_a.radio("Granularidade:", ["Anual", "Trimestral"],
                                horizontal=True)
    chave = "ano" if granularidade == "Anual" else "periodo"
    rotulo_x = "Ano" if granularidade == "Anual" else "Ano/Trimestre"
    escala = col_b.radio("Escala:", ["Valores absolutos", "Índice base 100"],
                         horizontal=True)
    indice_base = escala == "Índice base 100"
    rotulo_y = ("Índice (primeiro período = 100)" if indice_base
                else "Valor médio (R$)")

    padrao_resumo = next(
        (i for i, c in enumerate(resumo)
         if remover_acentos(c) == "resumo | ativo total"), 0)
    conta_resumo = col_c.selectbox(
        "Conta de resumo:",
        resumo,
        index=padrao_resumo,
        format_func=lambda c: c.split("|")[-1].strip(),
    )

    series = [
        ("Ativo total", mapa["Ativo total"], "Ativo | Ativo Total"),
        ("Passivo total", mapa["Passivo total"], "Passivo | Passivo Total"),
        ("Resultado — lucro líquido", mapa["Lucro líquido"],
         "Demonstração de Resultado | Lucro Líquido"),
        ("Resumo — " + conta_resumo.split("|")[-1].strip(), conta_resumo,
         "Resumo | " + conta_resumo.split("|")[-1].strip()),
    ]

    for titulo, coluna, origem in series:
        if coluna is None or coluna not in wide.columns:
            st.warning(f"Coluna não encontrada para **{titulo}** "
                       f"(esperado: `{origem}`).")
            continue
        dados = df.copy()
        dados["valor"] = pd.to_numeric(wide[coluna].values, errors="coerce")
        serie = serie_media(dados, "valor", chave, indice_base)

        st.markdown(f"## {titulo}")
        st.caption(f"Conta de origem: `{coluna}`")
        st.plotly_chart(
            grafico_comparativo(serie, titulo, rotulo_y, rotulo_x),
            use_container_width=True,
        )
        with st.expander("Tabela de valores médios"):
            st.dataframe(tabela_media(serie), use_container_width=True,
                         hide_index=True)
        with st.expander("Quantidade de instituições em cada período"):
            st.dataframe(tabela_contagens(dados, chave), use_container_width=True,
                         hide_index=True)

    # ------------------------------------------------------------------ #
    # Indicadores derivados: um pouco de lógica financeira além dos níveis
    # ------------------------------------------------------------------ #
    st.markdown("## Indicadores financeiros derivados")
    st.markdown(
        "Além dos valores absolutos, comparamos dois indicadores que ajudam a "
        "ler o comportamento: **ROA** (lucro líquido / ativo total) e "
        "**autonomia de capital** (patrimônio líquido / ativo total)."
    )
    ativo = mapa["Ativo total"]
    patrimonio = mapa["Patrimônio líquido"]
    lucro = mapa["Lucro líquido"]
    if ativo and patrimonio and lucro and all(
            c in wide.columns for c in (ativo, patrimonio, lucro)):
        aux = df.copy()
        base = pd.to_numeric(wide[ativo].values, errors="coerce").replace(0, np.nan)
        aux["ROA (%)"] = pd.to_numeric(wide[lucro].values, errors="coerce") / base * 100
        aux["Autonomia de capital (%)"] = (
            pd.to_numeric(wide[patrimonio].values, errors="coerce") / base * 100)
        for indicador in ("ROA (%)", "Autonomia de capital (%)"):
            serie = serie_media(aux, indicador, chave)
            st.plotly_chart(
                grafico_comparativo(serie, indicador, "%", rotulo_x),
                use_container_width=True,
            )
    else:
        st.warning("Não foi possível calcular os indicadores derivados: "
                   "faltam colunas de ativo, passivo/patrimônio ou resultado.")

    with st.expander("Como ler estes gráficos (ressalvas importantes)"):
        st.markdown("""
        - **Universo**: instituições financeiras creditárias reportantes ao
          IFData — bancos, financeiras, sociedades de crédito, cooperativas,
          corretoras e distribuidoras —, e não apenas bancos comerciais.
        - **Falidas**: instituições cujo CNPJ-raiz (8 dígitos) aparece no
          REGESP (regimes especiais do Banco Central) entre 2000 e 2024.
          O restante é tratado como "normal" — ou seja, sem registro de falência
          nesse período, o que não significa ausência de dificuldades.
        - **Efeito sobrevivência**: uma instituição deixa de reportar depois
          da liquidação. Assim, o grupo "falidas" encolhe ao longo do tempo e
          as médias seguintes são calculadas sobre poucas instituições —
          sempre confira a tabela de contagens antes de interpretar a linha.
        - **Estoques x fluxos**: ativo, passivo e patrimônio são posições na
          data do balanço; o lucro líquido é acumulado no exercício. Por isso
          o ROA calculado aqui é uma aproximação (lucro acumulado / ativo
          do fim do trimestre), não o indicador regulatório oficial.
        - **Identidade contábil**: ativo total = passivo total + patrimônio
          líquido. Comparar as duas primeiras linhas mostra se a instituição
          crescia financiada por dívidas (passivo) ou por capital próprio.
        - **Índice base 100**: normaliza cada grupo pelo seu primeiro valor
          válido, facilitando comparar a *trajetória* quando os níveis absolutos
          são muito diferentes (as falidas costumam ser menores).
        """)
