# -*- coding: utf-8 -*-
"""Análises de robustez do pipeline de *distress* bancário.

O pacote reúne:

* ablação da janela temporal (K=4 versus K=1) e dos horizontes/lags;
* análise por subgrupos (Bancos, Cooperativas, Não-Bancos e porte S1–S5);
* intervalo de confiança da AUPRC por *block bootstrap* em `cod_inst`;
* teste de diferença entre modelos com reamostragem pareada por instituição.

Todas as saídas usam `config.paths` como única fonte de verdade para caminhos.
"""

from .ablacao import dimensoes_da_ablacao, executar_ablacao
from .bootstrap import bootstrap_auprc, teste_diferenca_auprc
from .subgrupos import executar_subgrupos, resumir_por_grupo
from .utilidades import (adicionar_grupos, carregar_configuracao,
                         carregar_previsoes, classificar_portes,
                         classificar_segmento)

__all__ = [
    "adicionar_grupos",
    "bootstrap_auprc",
    "carregar_configuracao",
    "carregar_previsoes",
    "classificar_portes",
    "classificar_segmento",
    "dimensoes_da_ablacao",
    "executar_ablacao",
    "executar_subgrupos",
    "resumir_por_grupo",
    "teste_diferenca_auprc",
]
