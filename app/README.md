# Aplicativo Streamlit (IFData)

Interface para exploração do painel IFData (2000–2024) e para inferência com o
**TabFormer hierárquico**. Todas as páginas leem caminhos de `config/paths.py`
por intermédio de `app/caminhos.py`; não há caminhos absolutos, `/tmp` nem
referências a `dados/` ou `eda_app/`.

## Como rodar

```bash
pip install -r app/requirements.txt
make app
# equivalente: python -m streamlit run app/app.py
```

## Páginas

| Página | Conteúdo |
|--------|----------|
| Visão Geral | Indicadores com destaque das instituições em regime especial (REGESP) |
| Qualidade | Relatório de padronização, nulos e histogramas |
| Temporal | Evolução no tempo com as falidas em vermelho |
| Comparar | Comparação lado a lado de 2 a 5 instituições |
| Indicadores | Alavancagem, ROE, ROA e contraste falidas vs. normais |
| Comportamento | Médias de ativo/passivo/resultado e indicadores derivados (ROA, autonomia de capital) |
| Correlação | Mapa de calor e principais pares |
| Distribuição | Histograma, boxplot e Shapiro-Wilk |
| Concentração | Top 20, CR4/8/20, HHI e curva de Lorenz |
| Dados Brutos | Tabelas wide/longo com download em CSV |
| **TabFormer** | Métricas, detecção interativa, radar de risco, diagnóstico individual, arquitetura e treino |

## TabFormer

A integração usa somente a API pública de `src/modeling/tabformer_core.py`:

```python
carregar_classificador(caminho, pasta, dispositivo)  # -> (modelo, metadados, limiar, info)
prever_probabilidades(modelo, X, dispositivo, mascara=M)  # -> (B,)
```

- `X` tem forma `(B, K, F)`; com K=1 o formato `(B, F)` é aceito.
- `M` é a máscara temporal `(B, K)`; o logit vem do último trimestre válido.
- Tokens 0 = ausente (inclusive `NaN`/`inf`), 1 = `[MASK]` (pré-treino), 2.. = faixas.
- O limite de decisão vem do checkpoint (escolhido na validação), nunca do teste.
- A aba de treino executa `python -m src.modeling.train_tabformer` e grava o log
  em `outputs/tabformer_app.log`.

Sem checkpoint, a página mostra avisos em vez de quebrar; as páginas de EDA
continuam funcionando normalmente.

## Fontes de dados

| Uso | Caminho canônico |
|-----|------------------|
| Painel longo | `data/interim/ifdata_long.parquet` (aceita `.csv.gz` legado) |
| Painel largo | `data/interim/ifdata_wide.parquet` (aceita `.csv` legado) |
| Padronização | `data/interim/standardization_report.txt` |
| REGESP | `data/raw/regesp/Regesp_Internet_Exportar-1.csv` |
| Modelo e metadados | `data/processed/` |
| Métricas e log | `outputs/metrics/`, `outputs/tabformer_app.log` |

O cruzamento com o REGESP usa a raiz do CNPJ (8 dígitos). Detalhes do protocolo
em `docs/methodology_tabformer.md` e `docs/reproducibility.md`.
