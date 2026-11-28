# Metodologia — TabFormer hierárquico

Documento metodológico do modelo de *distress* bancário com o **TabFormer
hierárquico** (Padhi et al., 2021) aplicado ao painel trimestral do IFData
(2000–2024). O código correspondente está em `src/modeling/tabformer_core.py`,
`src/features/build_dataset.py` e `src/modeling/train_tabformer.py`.

> Todo caminho abaixo vem de `config/paths.py`. Os números do protocolo vêm de
> `config/experiment.yaml`. Nenhum módulo usa `dados/`, `resultados/` ou
> `old codes/`.

## 1. Fluxo do pipeline

```
data/raw/regesp/ + data/raw/ifdata_olinda/   (cadeia de custódia)
        │
        ├─ src/processing/standardize_ifdata.py ─► data/interim/
        └─ src/features/build_dataset.py ────────► data/processed/
                                                    (features_panel, folds, tokens)
                                                          │
                           src/modeling/train_tabformer.py ─┤
                                                          ├─► outputs/models/
                                                          └─► outputs/metrics/
```

Comandos canônicos:

```bash
make data
make features
make train
make report
```

## 2. Construção do conjunto

`src/features/build_dataset.py` gera 41 campos a partir do IFData: níveis
contábeis (24), índices financeiros (10), variações interanuais (4) e o
trimestre (1). `pl` e `passivo_total` são coalescidos por causa da mudança do
plano de contas em 2014.

- **Rótulo:** `y = 1` se a instituição entra em regime especial no REGESP nos
  365 dias seguintes ao trimestre. O cruzamento usa `cod_inst` (raiz do CNPJ,
  8 dígitos) — ver `src/processing/parse_regesp.py`.
- **Reporting lag de 60 dias:** o trimestre `t` só pode usar campos publicados
  até `t + 60 dias`. Isso impede que informação divulgada depois do evento
  contaminе o rótulo e é parte integrante da cadeia de custódia. A ablação de
  robustez repete o protocolo com lags de 60 e 90 dias.
- **Discretização:** 64 faixas de quantis por campo, com limites e mediana de
  imputação ajustados **somente no treino de cada fold**; winsorização nos
  percentis 0,5% e 99,5%. Inferência reaproveita os limites salvos em
  `metadados.json`, sem reajuste.
- **Tokens:** `0` = ausente (também `NaN`/`inf`), `1` = `[MASK]` (somente
  pré-treino), `2..(n+1)` = faixas; trimestre usa `2..5`. Quando
  `token_zero=true`, o zero exato ganha o token `2` e as faixas deslocam-se.
- **Sequências:** `montar_sequencias` devolve `X [N,K,F]`, `y [N]` e `M [N,K]`,
  com K=4 trimestres contíguos da mesma instituição. Com K=1, `X` é 2D e a
  máscara é ones — formato legado ainda aceito pelo modelo.

Saídas em `data/processed/`: `features_panel.parquet`, `folds/`, `X_*.npy`,
`y_*.npy`, `M_*.npy`, `features_continuous.parquet` e `metadata.json`.

## 3. Arquitetura de dois níveis

| Nível | Entrada | Operação | Saída |
|---|---|---|---|
| 1 — Field Transformer | `(B·K, F+1, d_field)` | Embeddings próprios por campo + `[CLS]`, posição por campo; `camadas_field` blocos Pre-LN, GELU, `n_cabecas_field` | estado `[CLS]` por trimestre `(B, K, d_field)` e estados de campo |
| 2 — Sequence Transformer | `(B, K, d_seq)` | projeção do `[CLS]`, posição temporal (último trimestre = índice 7), `camadas_seq` blocos Pre-LN com `src_key_padding_mask=~M` | `(B, K, d_seq)` |
| Cabeça | último trimestre com `M=1` | Linear → GELU → Dropout → Linear | **um logit por sequência** `(B,)` |

O contexto temporal volta aos estados de campo por uma projeção reversa, de modo
que a cabeça MTF enxerga tanto o campo quanto o trimestre. A probabilidade final
é `sigmoid(logit)`, calculada por
`prever_probabilidades(modelo, X, dispositivo, mascara=M)` — uma probabilidade
por instituição/trimestre, nunca por campo nem por trimestre da sequência.

Parâmetros padrão (`config/experiment.yaml`): `d_field=32`, `d_seq=64`,
`n_cabecas_field=4`, `n_cabecas_seq=4`, `camadas_field=1`, `camadas_seq=2`,
`dropout=0.1`, lote 64, `taxa_aprendizado=1e-4`.

### Fase 1 — pré-treino mascarado (MTF)

Mascara 15% dos campos não ausentes por linha (esquema 80/10/10: token de
máscara / token aleatório / inalterado) e minimiza a entropia cruzada de
reconstrução com amarração de pesos (o logit de cada campo usa o próprio
embedding). Checkpoint: `outputs/models/tabformer_pre_treino_<nome>.pt`.

### Fase 2 — ajuste fino supervisionado

BCE com `pos_weight` limitado a 50. Seleção do melhor estado pela AUPRC de
validação e parada antecipada. O limiar θ* é escolhido maximizando F1 **na
validação** e aplicado cegamente no teste. Checkpoint:
`outputs/models/tabformer_classificador_<nome>.pt`; métricas em
`outputs/metrics/metricas_teste_<nome>.json`.

```bash
python -m src.modeling.train_tabformer --teste-rapido
python -m src.modeling.train_tabformer --pasta-dados data/processed/folds/fold_1 \
    --pre-treino-origem outputs/models/tabformer_pre_treino_fold_1.pt
```

`--sem-pre-treino` é ablação verdadeira (pesos aleatórios); `--pre-treino-origem`
faz *warm-start* entre folds; `--sufixo` evita sobrescrever artefatos.

## 4. Protocolo AEA: duplo embargo

O split aleatório vaza informação do futuro para o passado. O protocolo canônico
está em `config/experiment.yaml`: três janelas **expansivas**, cada uma com
**dois** embargos de 1 ano — entre treino e validação e entre validação e teste.
O embargo cobre a janela de rotulação de 365 dias somada ao reporting lag.

| Fold | Treino | Embargo 1 | Validação | Embargo 2 | Teste |
|---|---|---|---|---|---|
| 1 | 2000–2005 | 2006 | 2007–2008 | 2009 | 2010–2013 |
| 2 | 2000–2009 | 2010 | 2011–2012 | 2013 | 2014–2018 |
| 3 | 2000–2014 | 2015 | 2016–2017 | 2018 | 2019–2024 |

Limites de quantis, mediana de imputação e porte por quintis são recalibrados
**no treino de cada fold**. O limiar de decisão é escolhido somente na validação
do fold. `src/features/build_dataset.py` contém uma constante
`FOLDS_ROLLING_ORIGIN` legada com fronteiras diferentes; ela **não** é a fonte
canônica — use sempre `config/experiment.yaml`.

## 5. Avaliação

`src/evaluation/metrics.py` é a única definição de métricas do projeto:

- **AUPRC** (métrica principal, dado o desbalanceamento ~1:1000) e AUROC;
- **Brier** (calibração), F1, precisão, revocação, especificidade e acurácia;
- **Recall@Top-K** — fração dos *distresses* capturados ao inspecionar as 1% e
  as 5% instituições com maior probabilidade. É a métrica operacional: reflete
  a capacidade de priorizar alertas sob orçamento limitado de fiscalização;
- **IC da AUPRC** por *block bootstrap* com 1000 reamostragens, sorteado por
  `cod_inst` (`src/robustness/bootstrap.py`), com teste pareado de diferença
  entre modelos.

Resultados da antiga divisão aleatória 70/15/15 ficam apenas como registro
histórico e **não** devem ser citados como resultado final; a referência é o
protocolo de duplo embargo acima e o relatório consolidado em `outputs/`.

## 6. Limitações

- Apenas parte das instituições do REGESP possui IFData reportado; a taxa base
  de positivos é muito baixa, tornando a AUPRC mais informativa que a AUROC.
- O rótulo "entrou em regime especial" aproxima, mas não equivale, a falência.
- O ambiente de referência é CPU; a ablação completa (K, horizonte, lag)
  multiplica o custo do treino. Use `--teste-rapido` para depuração.
- O legado GNN não faz parte deste pipeline; ver aviso no `README.md`.
