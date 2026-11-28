# Dicionário de dados

Este arquivo descreve as variáveis usadas no painel analítico e nos modelos. As
definições executáveis estão em `src/features/cosif_ratios.py`,
`src/features/build_dataset.py`, `src/features/target_builder.py` e
`src/collection/download_sgs.py`; os nomes exatos das colunas do painel largo
estão mapeados em `CAMPOS_NIVEL` em `build_dataset.py`.

## Identificação e auditoria

| Variável | Tipo | Descrição |
|---|---|---|
| `cod_inst` | texto | Código da instituição (CNPJ de 8 dígitos, `zfill(8)`). Chave de junção com o REGESP. |
| `periodo` | inteiro | Trimestre no formato `AAAAMM` (003, 006, 009, 012). |
| `ano`, `trimestre` | inteiro | Ano e trimestre derivados de `periodo`. |
| `data_referencia` | data | Último dia do trimestre de referência. |
| `data_disponivel` | data | `data_referencia + 60 dias` (`lag_publicacao_dias` em `config/experiment.yaml`). |
| `data_falencia` | data | Data do primeiro evento de falência no REGESP (nulo para instituições sem evento). |
| `dias_ate_falencia` | inteiro | Dias entre `data_disponivel` e `data_falencia`. |
| `divisao` | texto | `treino`, `validacao` ou `teste` no fold corrente. |
| `fold` | texto | `fold_1`, `fold_2` ou `fold_3`. |
| `rotulo` | binário | `1` se `data_disponivel < data_falencia <= data_disponivel + 365 dias`; `0` caso contrário. |
| `rotulo_saida` | binário | Rótulo legado (saída da janela), mantido apenas para auditoria. |

## Saldos contábeis (níveis)

Valores em milhares de reais nominais. Rubricas do ativo, passivo, DRE e Resumo
do IFData: `ativo_total`, `carteira_bruta`, `carteira_liquida`, `pdd`,
`disponibilidades`, `aplic_interfinanceiras`, `tvm`, `outros_creditos`,
`permanente`, `captacoes`, `deposito_total`, `dep_vista`, `dep_prazo`,
`dep_poupanca`, `emprestimos_repasses`, `pl`, `passivo_total`, `lucro_liquido`,
`resultado_interm_fin`, `desp_captacao`, `desp_pessoal`, `rendas_credito`,
`rendas_tarifas`, `indice_basileia`, `indice_imobilizacao`, `pr_rwa`.

`pl` e `passivo_total` são coalescidos entre o layout novo e o antigo do IFData.
Valores ausentes permanecem nulos: **não há `fill_null(0.0)`**.

## Fluxos desacumulados e LTM

A DRE do IFData é acumulada no ano: em 03/09 cobre 3 meses e em 06/12 cobre 6
meses. Para cada rubrica em `FLUXOS_DRE`, o fluxo trimestral é
`<rubrica>_tri = F_t - F_{t-1}` em 06/12, com fallback `F_t / 2` quando o
acumulado anterior não existe. As variáveis `<rubrica>` (sem sufixo) são o LTM:
soma dos 4 trimestres, ou `4 × <rubrica>_tri` quando a instituição ainda não tem
4 trimestres.

## Indicadores derivados

| Variável | Definição |
|---|---|
| `ativo_total_real` | `ativo_total / (indice_ipca_dez2024 / 100)` — valor em reais de dez/2024. |
| `log_ativo_total_real` | `log1p(ativo_total_real)`. |
| `roa` | `lucro_liquido / ativo_total`. |
| `roe` | `lucro_liquido / pl`, nulo se `pl <= 0`. |
| `carteira_ativo` | `carteira_liquida / ativo_total`. |
| `pdd_carteira` | `-pdd / carteira_bruta`. |
| `custo_funding` | `-desp_captacao / captacoes`. |
| `funding_depositos` | `deposito_total / captacoes`. |
| `liquidez` | `(disponibilidades + aplic_interfinanceiras + tvm) / captacoes`. |
| `pl_ativo` | `pl / ativo_total` (substitui a antiga alavancagem). |
| `pl_negativo` | `1` se `pl < 0`, `0` caso contrário. |
| `desp_pessoal_rendas` | `desp_pessoal / (rendas_credito + rendas_tarifas)`. |
| `margem_interm` | `resultado_interm_fin / ativo_total`. |
| `carteira_depositos` | `carteira_liquida / deposito_total`. |
| `lcr_proxy` | `(disponibilidades + aplic_interfinanceiras + tvm) / (deposito_total + captacoes)`; entra na winsorização por fold. |
| `delta_pdd_carteira_yoy` | Variação interanual de `pdd / carteira_bruta`. |
| `prejuizos_ultimos_4t` | Soma de prejuízos nos últimos 4 trimestres. |

As colunas terminadas em `_cs` são versões *common-size* das rubricas listadas
em `CONTAS_COMMON_SIZE` (cada uma dividida por `ativo_total`).

## Contexto macroeconômico (SGS/BCB)

| Variável | Código SGS | Descrição |
|---|---|---|
| `selic_tri` | 432 | Meta Selic média no trimestre. |
| `ipca_acum_12m` | 433 | Inflação acumulada em 12 meses (índice base dez/2024). |
| `indice_ipca_dez2024` | 433 | Índice de preços com base 100 em dez/2024 (auditoria/deflator). |
| `deflator_ipca` | 433 | `indice_ipca_dez2024 / 100` (auditoria, não usado como atributo). |
| `ibc_br_yoy` | 24364 | Variação interanual % do IBC-Br dessazonalizado (substitui o PIB 438). |

O cache em `data/raw/macro_sgs/sgs_<codigo>.csv` é obrigatório: sem ele, o
código falha com erro explícito em vez de inventar valores.

## Variáveis categóricas e tokenização

| Variável | Descrição |
|---|---|
| `trimestre` | Token 2..5 para 1º..4º trimestre. |
| `segmento_porte` | Quintil (0..4) do `ativo_total_real`, calculado com `np.searchsorted` nos cortes do treino de cada fold. |
| `segmento_institucional` | Segmento institucional derivado das características cadastrais/REGESP. |

Tokens: `0` = ausente, `1` = `[MASK]` (somente no pré-treino), `2..` = faixas de
quantis. Com `token_zero=true`, o valor zero exato recebe o token reservado `2`
e os quantis valem apenas para a cauda estritamente positiva. As faixas e a
winsorização `[0,5%; 99,5%]` são ajustadas somente nas linhas de treino do fold.

## Matriz de modelo

`X` tem formato `[N, K, F]` (K=4 trimestres, F = número de campos em
`nomes_campos`), `y` tem formato `[N]` e `M` (máscara de presença) tem formato
`[N, K]`. Sequências só são formadas dentro da mesma instituição e com
trimestres consecutivos. Cada sequência produz **uma** predição.
