# Orquestração reprodutível do pipeline (AEA / Cookiecutter Data Science).
# Uso: make all   (ou make <alvo> para executar apenas uma etapa)
#
# `config/paths.py` é a única fonte de verdade para caminhos. Os alvos de
# robustez consomem a tabela de previsões definida em PREVISOES; nenhuma
# etapa escreve em `dados/` ou em caminhos absolutos.

PYTHON ?= python
CONFIG ?= config/experiment.yaml
PREVISOES ?= outputs/tables/previsoes_teste.csv

.PHONY: collect data features train robustness ablacao sensibilidade subgrupos bootstrap report test app all

collect:
	$(PYTHON) -m src.collection.bcb_ifdata
	$(PYTHON) -m src.collection.bcb_macro

data:
	$(PYTHON) -m src.processing.standardize_ifdata

features:
	$(PYTHON) -m src.features.build_dataset --config $(CONFIG)

train:
	$(PYTHON) -m src.modeling.train_baselines
	$(PYTHON) -m src.modeling.train_vae
	$(PYTHON) -m src.modeling.train_tabformer

# Ablação K=4 vs K=1 × horizontes 180/365/730 × lags 60/90.
ablacao:
	$(PYTHON) -m src.robustness.ablation_pretraining --config $(CONFIG) --previsoes $(PREVISOES)

# Horizontes 180/365/730 dias × lags 60/90 dias.
sensibilidade:
	$(PYTHON) -m src.robustness.sensitivity_horizon --config $(CONFIG) --previsoes $(PREVISOES)

# Bancos / Cooperativas / Não-Bancos e porte S1–S5, com IC por bootstrap.
subgrupos:
	$(PYTHON) -m src.robustness.subgroup_analysis --config $(CONFIG) --previsoes $(PREVISOES)

# IC da AUPRC e teste pareado de diferença entre modelos (1000 reamostragens).
bootstrap:
	$(PYTHON) -m src.robustness.statistical_tests --config $(CONFIG) --previsoes $(PREVISOES)

robustness: ablacao sensibilidade subgrupos bootstrap

report:
	$(PYTHON) -m src.evaluation.build_reports

test:
	$(PYTHON) -m pytest tests/ -v

app:
	$(PYTHON) -m streamlit run app/app.py

all: test collect data features train report
