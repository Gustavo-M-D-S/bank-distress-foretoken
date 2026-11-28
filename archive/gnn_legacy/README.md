# Arquivo histórico — abordagem GNN (NÃO utilizada)

Este diretório guarda, apenas para referência histórica, os artefatos da
primeira tentativa de detecção de *distress* com **GNN (GCNConv,
torch_geometric)**. **Nada aqui é executado no pipeline atual**, que usa
TabFormer (BERT tabular) — veja `src/` e `docs/methodology_tabformer.md`.

## Arquivos recuperados

| Arquivo | O que era | Estado |
|---------|-----------|--------|
| `teste .ipynb` | Notebook de treinamento da GNN (GCNConv, torch_geometric) | Recuperado do histórico do Git |
| `teste.r` | Download BacenR (R) 2000–2014 | Recuperado |
| `scaler_normalizacao.pth` | Scaler do pipeline GNN | Recuperado do histórico do Git |
| `00_padronizar_dados_original.py` | Versão antiga da padronização (pré-polars) | Recuperado do histórico do Git |

## Arquivos que não foram recuperados

Os seguintes arquivos constavam no diretório original e **não estão mais no
filesystem** (a cópia integral não cabe no histórico disponível):

- `dadosfuncionapfv.py` — scraper da API JSON do BCB (endpoint já inativo);
- `baixardados.ipynb` — download IFData 2014–2024 via API Olinda;
- `códigosartigo.ipynb` — padronização + CAMELS + pivot do artigo;
- `gnn_nodes_features.csv` (~95 MB), `gnn_edges_index_temporal.csv` (~30 MB),
  `gnn_dataset_final_labeled.csv` (~95 MB);
- `modelo_gnn_falencias.pth` e `IFDATA_202103202103_1_artefacto_residual.csv`.

## Por que o legado foi abandonado

O pivot antigo (`gnn_nodes_features.csv`) somava duas vezes contas presentes
tanto no Resumo quanto no relatório detalhado (por exemplo, o Ativo Total da
instituição `00058338` em `201403` saía com o dobro do valor). A padronização
atual corrige essa contagem dupla — use sempre os dados em `data/interim/`.
