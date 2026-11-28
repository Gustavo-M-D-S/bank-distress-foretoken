# bank-distress-foretoken

Detecção de *distress* em instituições financeiras creditárias brasileiras
(IFData, 2000–2024) com um **TabFormer hierárquico** — Field Transformer por
trimestre + Sequence Transformer com máscara temporal — e benchmarks
supervisionados/não supervisionados. O protocolo é o padrão AEA: configuração
declarativa, cadeia de custódia dos dados, validação com duplo embargo e
resultados reprodutíveis.

## Visão geral

- **Alvo:** regime especial/falência registrado no REGESP do BCB, com
  horizonte de 365 dias e *reporting lag* de 60 dias.
- **Modelo:** tokens por campo (quantis ajustados somente no treino), `[CLS]`
  por trimestre, sequência de K=4 trimestres e um único logit por instituição.
- **Validação:** três folds *rolling origin*, com 1 ano de embargo entre
  treino→validação e validação→teste; limiar escolhido por F1 na validação.
- **Avaliação:** AUPRC/AUROC, Brier, F1, Recall@Top-1%/Top-5% e IC da AUPRC por
  *block bootstrap* em `cod_inst`.
- **Robustez:** ablação K=4 vs K=1, horizontes 180/365/730, lags 60/90,
  segmentos Bancos/Cooperativas/Não-Bancos e porte S1–S5.
- **Caminhos:** `config/paths.py` é a única fonte de verdade. Nenhum módulo
  monta caminhos com `os.path.join` espalhados ou usa `/tmp`.

## Estrutura

```
config/                  paths.py (caminhos) + experiment.yaml (protocolo)
data/raw/                REGESP publicado; demais crus locais (não versionados)
data/interim/            painéis padronizados + relatório
data/processed/          features, folds, tokens e artefatos do modelo
src/collection/          download de IFData e SGS
src/processing/          padronização, REGESP, reconciliação de entidades
src/features/            rótulo, janelas e divisões sem vazamento
src/modeling/            baselines, VAE e TabFormer hierárquico
src/evaluation/          métricas e consolidação de relatórios
src/robustness/          ablação, subgrupos e bootstrap
app/                     interface Streamlit (EDA + aba TabFormer)
tests/                   tokenização, arquitetura e vazamento
outputs/                 models/, metrics/, tables/, figures/
docs/                    metodologia e reprodutibilidade
archive/gnn_legacy/      legado preservado (fora do pipeline atual)
```

## Execução

Requer Python ≥ 3.10 e dependências de `pyproject.toml` (ou
`app/requirements.txt` para o app).

```bash
make data       # padroniza IFData -> data/interim/
make features   # rótulos, folds e painel -> data/processed/
make train      # baselines, VAE e TabFormer -> outputs/models/
make report     # tabelas e figuras -> outputs/tables/, outputs/figures/
make test       # pytest tests/ -v
```

Comandos opcionais:

```bash
make collect                 # baixa/cacheia fontes brutas
make app                     # streamlit run app/app.py
make ablacao PREVISOES=...   # K=4 vs K=1 × horizontes × lags
make subgrupos PREVISOES=... # segmentos e porte S1-S5 com IC
make bootstrap PREVISOES=... # IC da AUPRC e teste de diferença
make robustness              # os três anteriores
make all                     # test + collect + data + features + train + report
```

As CLIs de robustez consomem uma tabela de previsões com `cod_inst`, `y`,
`prob` e, opcionalmente, `modelo`, `janela_k`, `horizonte_dias` e
`lag_publicacao_dias`. O padrão é `outputs/tables/previsoes_teste.csv`.

## Documentação

- [Metodologia do TabFormer](docs/methodology_tabformer.md) — arquitetura,
  tokenização, duplo embargo, reporting lag e Recall@Top-K.
- [Reprodutibilidade](docs/reproducibility.md) — sementes, versões, cadeia de
  custódia dos dados e sequência de comandos.
- [App](app/README.md) — páginas e integração com o classificador.

## Aviso sobre o legado GNN

O diretório `old codes/` foi **parcialmente perdido** na mudança de pasta.
Resta apenas `archive/gnn_legacy`, cujo artefato principal é o script R
`teste.r`; ele é mantido como registro histórico e **não** faz parte do
pipeline AEA atual. Os demais arquivos do legado podem ser recuperados dos
blobs git em:

```
C:\Users\gusta\AppData\Local\Temp\opencode\blobs
```

O README original (em português) foi reescrito; o histórico relevante está
documentado em `docs/reproducibility.md`.
