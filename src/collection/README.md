# Coleta de dados (frente 0 do protocolo)

## `download_sgs.py`

Séries do SGS/BCB com cache local obrigatório em `data/raw/macro_sgs/`:

| série | código SGS | uso |
|---|---|---|
| Selic meta | 432 | média mensal -> média trimestral |
| IPCA mensal | 433 | índice base 100 em dez/2024 (inflação **e** deflator) |
| IBC-Br dessazonalizado | 24364 | média trimestral -> variação interanual % (substitui o PIB 438) |

Os arquivos seguem o padrão `sgs_<codigo>.csv` com colunas `data;valor`
(`dd/mm/aaaa`; valor com ponto decimal). A leitura **nunca** baixa e **nunca**
usa constantes de fallback: sem cache, `carregar_serie` levanta
`FileNotFoundError` com o comando exato para gerá-lo.

```bash
python -m src.collection.download_sgs            # baixa/atualiza as 3 séries
python -m src.collection.download_sgs --verificar # só valida o cache
python -m src.collection.download_sgs --codigo 433 --forcar
```

`src.collection.bcb_macro` é um alias fino para `make collect`.

## `download_ifdata.py`

Coleta real do IFData, reproduzindo o notebook original. Segundo o Plano A, os
CSVs crus não são versionados: ficam em `data/raw/ifdata_olinda` (2000-2024) e
`data/raw/ifdata_1994_1999` (semestral, fora do escopo) no computador que executa
o pipeline. Num clone limpo, rode `python -m src.collection.download_ifdata
--baixar` (ou `make collect`) para reconstruir o cache; a rotina usa Olinda
OData para 2014-2024 e a API legada `arqleg` para 2000-2013, pula arquivos já
presentes e reporta falhas sem inventar dados. A padronização real está em
`src/processing/standardize_ifdata.py`.

### Nota sobre `standardize_ifdata.py` (requisito 1.2)

A padronização deve:

1. **manter o Resumo de 2000-2012** — é dele que vêm Índice de Basileia,
   Índice de Imobilização e PR/RWA. Descartar esse período remove informação
   decisiva do início da amostra;
2. tratar `NA`, `-`, `null` e `""` como **nulos legítimos antes** da trava de
   2% de perda na conversão numérica. Contar `-` como conversão bem-sucedida
   (zero) infla rubricas e esconde a perda real;
3. **não** usar `.fill_null(0.0)` no painel largo: ausência de conta é diferente
   de saldo zero, principalmente na DRE acumulada.

Este arquivo é de outra frente e **não foi editado aqui**; a nota existe para
auditoria cruzada entre as frentes de coleta e processamento.
