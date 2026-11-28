# Reprodutibilidade

Este documento descreve como reproduzir o experimento AEA de ponta a ponta, com
cadeia de custódia dos dados, sementes, versões declaradas e comandos canônicos.

## 1. Ambiente

- Python ≥ 3.10 (declarado em `pyproject.toml`).
- Dependências mínimas declaradas: numpy ≥ 1.24, pandas ≥ 2.0, polars ≥ 0.20,
  scikit-learn ≥ 1.3, scipy ≥ 1.10, torch ≥ 2.0, pyyaml ≥ 6.0, matplotlib ≥ 3.7,
  streamlit ≥ 1.30, plotly ≥ 5.18, seaborn ≥ 0.12. Opcionais: lightgbm ≥ 4.0,
  pytorch-tabnet ≥ 4.0; testes: pytest ≥ 7.4.

As versões **efetivamente instaladas** devem ser registradas no início de cada
execução e anexadas ao relatório:

```bash
python --version
python -m pip freeze > outputs/tables/versoes.txt
```

O dispositivo padrão é `auto` (CPU neste ambiente de referência). Para fixar,
use `--dispositivo cpu` em `train_tabformer.py`.

## 2. Sementes

| Elemento | Valor | Onde está |
|---|---|---|
| Semente geral | 42 | `config/experiment.yaml` → `amostra.semente` |
| Amostragem/tokenização | 42 | propagada por `build_dataset.py` e `train_tabformer.py` |
| Bootstrap de robustez | 42 (padrão) | lido de `config/experiment.yaml` pelas CLIs |
| Testes do modelo | 42 | `tests/test_hierarchical.py` |

Para reproduzir com outra semente, altere `config/experiment.yaml` e passe
`--semente` aos scripts que aceitam o argumento. Nenhum resultado de teste pode
ser usado para escolher hiperparâmetros ou limiar: o limiar vem da validação.

## 3. Cadeia de custódia dos dados

1. **Coleta** — `make collect` (ou `src.collection.download_ifdata` e
   `src.collection.download_sgs`) grava em `data/raw/`. A ausência de cache
   macro é erro explícito: não há fallback numérico.
2. **Padronização** — `make data` (`src.processing.standardize_ifdata`) gera
   `data/interim/ifdata_long.parquet`, `ifdata_wide.parquet` e
   `standardization_report.txt`. Os painéis intermediários canônicos são
   gravados em Parquet; CSV/CSV.GZ antigos servem apenas como fallback de leitura.
3. **REGESP** — `src/processing/parse_regesp.py` + `reconcile_entities.py`
   cruzam regimes especiais pelo `cod_inst` (raiz do CNPJ, 8 dígitos).
4. **Rótulo e janelas** — `make features` (`src/features/build_dataset.py`)
   aplica horizonte de 365 dias, **reporting lag de 60 dias**, 64 faixas de
   quantis ajustadas somente no treino de cada fold e grava
   `data/processed/features_panel.parquet` + `data/processed/folds/`.
5. **Modelo** — `make train` grava checkpoints em `outputs/models/` e métricas
   em `outputs/metrics/`. Os arrays `X_*.npy`, `y_*.npy`, `M_*.npy` e
   `metadata.json` ficam ao lado dos dados de cada fold.
6. **Relatórios** — `make report` consolida tabelas em `outputs/tables/` e
   figuras em `outputs/figures/`.

Registre os checksums das fontes e dos artefatos finais para auditoria:

```bash
# Linux/macOS
sha256sum data/raw/regesp/* data/interim/ifdata_long.parquet \
  data/interim/ifdata_wide.parquet outputs/metrics/*.json > outputs/tables/checksums.txt
# Windows PowerShell
Get-FileHash -Algorithm SHA256 data\interim\ifdata_long.parquet, `
  data\interim\ifdata_wide.parquet, outputs\metrics\*.json | Format-Table Path, Hash
```

`config/paths.py` é a única fonte de verdade para caminhos. Nenhuma etapa
escreve em `/tmp`, `dados/` ou `resultados/`.

## 4. Protocolo de validação

Três folds *rolling origin* com **duplo embargo** (1 ano entre treino e
validação e 1 ano entre validação e teste). As fronteiras exatas estão em
`config/experiment.yaml`; a tabela em `docs/methodology_tabformer.md` resume.
A constante `FOLDS_ROLLING_ORIGIN` em `src/features/build_dataset.py` é legada e
divergente — não é a referência canônica.

## 5. Comandos de reprodução

```bash
# 0) ambiente
python -m pip install -e ".[testes]"
python -m pip freeze > outputs/tables/versoes.txt

# 1) cadeia completa
make test
make collect
make data
make features
make train
make report

# 2) robustez (requer uma tabela de previsões)
make ablacao PREVISOES=outputs/tables/previsoes_teste.csv
make subgrupos PREVISOES=outputs/tables/previsoes_teste.csv
make bootstrap PREVISOES=outputs/tables/previsoes_teste.csv
# ou: make robustness

# 3) interface
make app
```

`make all` executa `test + collect + data + features + train + report`. A
ablação e os subgrupos são etapas explícitas porque dependem de previsões já
consolidadas.

Todas as CLIs aceitam `--config config/experiment.yaml`, `--previsoes` e
`--saida`. As dimensões da ablação (K ∈ {1,4}, horizontes 180/365/730, lags
60/90) e o número de reamostragens (1000) são lidos do YAML — não são
argumentos mágicos no código.

## 6. Legado

O diretório `old codes/` foi parcialmente perdido na mudança de pasta. Resta
apenas `archive/gnn_legacy`, cujo artefato principal é o script R `teste.r`;
os demais arquivos podem ser recuperados dos blobs git em
`C:\Users\gusta\AppData\Local\Temp\opencode\blobs`. Esse material é histórico e
não participa da reprodução descrita aqui.
