# Data Availability Statement (DCAS)

**Artigo:** `[TÍTULO DO ARTIGO]`
**Autores:** `[AUTORES]`
**Ano:** `[ANO]`

Este pacote acompanha o artigo acima e segue a política de dados e código da
American Economic Association (DCAS 1.0).

## 1. Dados utilizados

| Fonte | Conteúdo | Local no pacote | Citação |
|---|---|---|---|
| IFData/Olinda (Banco Central do Brasil) | Balanços trimestrais de instituições financeiras, `TipoInstituicao=2`, 2000-2024 | `data/raw/ifdata_olinda/` (101 CSVs, locais; não versionados conforme Plano A) | Banco Central do Brasil, Sistema IFData/Olinda, <https://www.bcb.gov.br/estabilidadefinanceira/ifdata> |
| REGESP (Banco Central do Brasil) | Regimes especiais e datas de falência/liquidação | `data/raw/regesp/` (coletado manualmente, **publicado**) | Banco Central do Brasil, REGESP, <https://www.bcb.gov.br/estabilidadefinanceira/regesp> |
| IFData 1994-1999 (Banco Central do Brasil) | Séries semestrais anteriores | `data/raw/ifdata_1994_1999/` (local, pendente de publicação) | Banco Central do Brasil, IFData |
| SGS (Banco Central do Brasil) | Selic (432), IPCA (433), IBC-Br dessazonalizado (24364) | `data/raw/macro_sgs/` (cache local, gerado sob demanda) | Banco Central do Brasil, SGS, <https://www.bcb.gov.br/estatisticas/sgs> |

Não foram usados dados confidenciais nem dados de pessoas naturais
identificáveis. As séries são públicas e de acesso não discriminatório.

**Acesso legítimo e direito de redistribuição:** os dados foram obtidos de
fontes públicas do Banco Central do Brasil. A redistribuição dos arquivos crus
neste repositório pressupõe que os termos de uso do BCB a permitem;
`[CONFIRMAR ANTES DA SUBMISSÃO À AEA]`.

## 2. Dados de análise e reprodutibilidade

Os arquivos crus mantidos em `data/raw/ifdata_olinda/` são imutáveis no
computador que executa o pipeline, mas **não são versionados**: o Plano A exige
que `data/raw/` fique fora do Git e que a coleta seja reproduzida por
`make collect`. Os painéis derivados
(`data/interim/ifdata_long.parquet`, `ifdata_wide.parquet`) e as features/folds
(`data/processed/`) **não são publicados** por excederem o limite de tamanho
do GitHub, mas são reconstruídos com:

```bash
make data
make features
```

A coleta completa é reproduzida com `make collect`: o cache SGS vem de
`python -m src.collection.download_sgs --forcar` e os CSVs IFData de
`python -m src.collection.download_ifdata --baixar` (Olinda OData para
2014-2024 e API legada `arqleg` para 2000-2013, com retomada dos arquivos já
presentes). Nenhum dado é inventado; falhas são reportadas para nova execução.

## 3. Mapeamento programa → resultado

| Programa | Resultado |
|---|---|
| `src/processing/standardize_ifdata.py` | `data/interim/ifdata_long.parquet`, `ifdata_wide.parquet`, `standardization_report.txt` |
| `src/processing/parse_regesp.py`, `reconcile_entities.py` | REGESP filtrado e reconciliado (em memória) |
| `src/features/*.py` | `data/processed/features_panel.parquet`, `folds/fold_N/` |
| `src/modeling/train_*.py` | `outputs/models/` |
| `src/evaluation/build_reports.py` | `outputs/tables/`, `outputs/figures/` |
| `src/robustness/*.py` | tabelas de ablação, subgrupos e bootstrap |

## 4. Ambiente e tempo estimado

Python ≥ 3.10; dependências em `pyproject.toml` (numpy, polars, scikit-learn,
torch, matplotlib; LightGBM e TabNet opcionais). Execução prevista em CPU.
Tempo total estimado: `[PREENCHER APÓS EXECUÇÃO EM MÁQUINA COM PYTHON]`.

## 5. Limitações conhecidas

- Pelo Plano A, os dados crus não são versionados, com uma exceção: o REGESP,
  coletado manualmente, está publicado em `data/raw/regesp/`. IFData e histórico
  1994-1999 precisam estar presentes localmente antes de `make data`.
- `outputs/tables/` e `outputs/figures/` estão vazios até `make report`.
- O repositório é GitHub público, sem DOI nem depósito no OpenICPSR (DCAS #14).
