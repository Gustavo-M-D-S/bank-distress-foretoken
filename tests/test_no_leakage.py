# -*- coding: utf-8 -*-
"""Testes do protocolo de validação sem vazamento.

A referência é `config/experiment.yaml`, conforme o padrão AEA: os números do
protocolo ficam fora do código. Aqui verificamos o duplo embargo (treino →
validação e validação → teste), o reporting lag e a fronteira por instituição.
"""
from __future__ import annotations

from datetime import date

import yaml

from config import paths


def _carregar_config() -> dict:
    """Lê a configuração canônica do experimento."""
    with open(paths.ARQUIVO_EXPERIMENTO, "r", encoding="utf-8") as arquivo:
        return yaml.safe_load(arquivo)


def test_existe_duplo_embargo_em_todos_os_folds() -> None:
    """Cada fronteira temporal precisa ter um ano de embargo."""
    config = _carregar_config()
    folds = config["folds"]

    assert len(folds) >= 3

    for fold in folds:
        treino_fim = int(fold["treino"][1])
        embargo1_ini, embargo1_fim = map(int, fold["embargo_treino_validacao"])
        validacao_ini, validacao_fim = map(int, fold["validacao"])
        embargo2_ini, embargo2_fim = map(int, fold["embargo_validacao_teste"])
        teste_ini = int(fold["teste"][0])

        # Ordem estrita: treino < embargo1 < validação < embargo2 < teste.
        assert treino_fim < embargo1_ini <= embargo1_fim < validacao_ini
        assert validacao_fim < embargo2_ini <= embargo2_fim < teste_ini

        # Um ano exato de embargo cobre o horizonte de 365 dias do rótulo.
        assert embargo1_ini == treino_fim + 1
        assert embargo1_fim == embargo1_ini
        assert embargo2_ini == validacao_fim + 1
        assert embargo2_fim == embargo2_ini


def test_embarro_cobre_o_horizonte_e_os_blocos_nao_se_sobrepoem() -> None:
    """A janela de rotulação não pode cruzar a fronteira entre divisões."""
    config = _carregar_config()
    horizonte = int(config["amostra"]["horizonte_dias"])

    for fold in config["folds"]:
        treino_fim = date(int(fold["treino"][1]), 12, 31)
        validacao_ini = date(int(fold["validacao"][0]), 1, 1)
        validacao_fim = date(int(fold["validacao"][1]), 12, 31)
        teste_ini = date(int(fold["teste"][0]), 1, 1)

        assert (validacao_ini - treino_fim).days >= horizonte
        assert (teste_ini - validacao_fim).days >= horizonte

        anos_treino = set(range(int(fold["treino"][0]), int(fold["treino"][1]) + 1))
        anos_validacao = set(range(int(fold["validacao"][0]),
                                   int(fold["validacao"][1]) + 1))
        anos_teste = set(range(int(fold["teste"][0]), int(fold["teste"][1]) + 1))
        assert anos_treino.isdisjoint(anos_validacao)
        assert anos_validacao.isdisjoint(anos_teste)
        assert anos_treino.isdisjoint(anos_teste)


def test_reporting_lag_e_semente_estao_no_protocolo() -> None:
    """A defasagem de publicação e a semente são parte da cadeia de custódia."""
    config = _carregar_config()
    amostra = config["amostra"]

    assert amostra["semente"] == 42
    assert amostra["lag_publicacao_dias"] == 60
    assert amostra["janela_k"] in (1, 4)
    assert 60 in config["robustez"]["lags_publicacao_dias"]
    assert set(config["robustez"]["horizontes_dias"]) == {180, 365, 730}
    assert config["robustez"]["bootstrap_reamostragens"] == 1000


def test_divisao_por_instituicao_esta_documentada_no_protocolo() -> None:
    """O protocolo declara explicitamente que a divisão é por `cod_inst`."""
    config = _carregar_config()
    texto = str(config).lower()

    assert "cod_inst" in texto or "institui" in texto
