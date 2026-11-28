#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Coleta do IFData (Banco Central do Brasil) reproduzindo o notebook do autor.

O Plano A exige que os dados crus fiquem **locais e não versionados**, então um
clone limpo precisa desta rotina para reconstruir ``data/raw/ifdata_olinda``.
A implementação abaixo segue exatamente a forma usada no notebook original:

* 2014-2024: API OData Olinda, ``IfDataValores``, 4 relatórios por trimestre;
* 2000-2013: API legada ``arqleg`` (TXT ``Top50...P.txt`` convertido para CSV
  com ``;`` e ``utf-8-sig``, mantendo apenas linhas cujo ranking é numérico);
* arquivos já existentes são pulados (retomada de downloads interrompidos).

CRITÉRIOS QUE A PADRONIZAÇÃO DEVE RESPEITAR
-------------------------------------------
1. Período trimestral de 2000 a 2024; 1994-1999 é semestral e fica em
   ``data/raw/ifdata_1994_1999`` (fora do painel principal).
2. Relatórios Ativo, Passivo, Resultado e **Resumo**. O Resumo de 2000-2012
   não pode ser descartado: dele vêm Índice de Basileia, de Imobilização e
   PR/RWA.
3. Tokens ``NA``, ``-``, ``null`` e ``""`` são nulos legítimos e devem ser
   contados como tal **antes** da trava de 2% na conversão numérica.
4. O painel largo não usa ``.fill_null(0.0)``: ausência não é saldo zero.
5. ``cod_inst`` com 8 dígitos; chave ``(cod_inst, ano_mes, relatorio, conta)``.
6. Nunca somar rubricas de relatórios diferentes sem prefixo (o pivot antigo
   duplicava ``Ativo Total`` entre Resumo e Ativo).

USO
---
    python -m src.collection.download_ifdata                 # valida o cache
    python -m src.collection.download_ifdata --baixar        # Olinda + legado
    python -m src.collection.download_ifdata --baixar --sem-legado
    python -m src.collection.download_ifdata --baixar --tipo-inst 2
"""
from __future__ import annotations

import argparse
import re
import sys
import time
from pathlib import Path

import pandas as pd
import polars as pl
import requests

RAIZ = Path(__file__).resolve().parents[2]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from config.paths import RAW_IFDATA, RAW_HISTORICO  # noqa: E402

CRITERIOS_DOWNLOAD = {
    "ano_inicial": 2000,
    "ano_final": 2024,
    "frequencia": "trimestral",
    "relatorios": ("Ativo", "Passivo", "Resultado", "Resumo"),
    "manter_resumo_2000_2012": True,
    "tokens_nulos": ("NA", "-", "null", ""),
    "limite_perda_conversao": 0.02,
    "preencher_ausentes_com_zero": False,
    "cod_inst_digitos": 8,
}

# Códigos exatamente como no notebook: 1=Resumo, 2=Ativo, 3=Passivo, 4=Resultado.
RELATORIOS_OLINDA = {
    "1": "Resumo",
    "2": "Ativo",
    "3": "Passivo",
    "4": "Resultado",
}
# No legado ``arqleg`` o notebook usava 1=Ativo, 2=Passivo, 3=Resultado.
# O código 4 (Resumo) é tentado para preservar 2000-2012; se o BCB não o
# fornecer, a ausência é REPORTADA, nunca inventada.
RELATORIOS_LEGADOS = {
    "1": "Ativo",
    "2": "Passivo",
    "3": "Resultado",
    "4": "Resumo",
}
TRIMESTRES = ("03", "06", "09", "12")
URL_OLINDA = (
    "https://olinda.bcb.gov.br/olinda/servico/IFDATA/versao/v1/odata/"
    "IfDataValores(AnoMes=@AnoMes,TipoInstituicao=@TipoInstituicao,Relatorio=@Relatorio)"
    "?@AnoMes={ano_mes}&@TipoInstituicao={tipo_inst}&@Relatorio='{codigo}'&$format=json"
)
URL_ARQLEG = "https://www3.bcb.gov.br/ifdata/rest/arqleg"
PADRAO_ARQUIVO = re.compile(r"^IFDATA_(\d{6})_(Ativo|Passivo|Resultado|Resumo)\.(csv|txt)$")


def _sessao() -> requests.Session:
    sessao = requests.Session()
    sessao.headers.update({"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"})
    return sessao


def _requisitar(sessao: requests.Session, url: str, *, params: dict | None = None,
                tentativas: int = 3, tempo_limite: int = 120):
    """Repete a requisição como no notebook: HTTP 3s, timeout/rede 5s."""
    for tentativa in range(1, max(1, tentativas) + 1):
        try:
            resposta = sessao.get(url, params=params, timeout=tempo_limite)
            if resposta.status_code == 200:
                return resposta
            print(f"  [Erro {resposta.status_code}] tentativa {tentativa}/{tentativas}")
            time.sleep(3)
        except requests.exceptions.ReadTimeout:
            print(f"  [Timeout] BCB lento na tentativa {tentativa}/{tentativas}; retentando...")
            time.sleep(5)
        except requests.exceptions.RequestException as exc:
            print(f"  [Falha de rede] tentativa {tentativa}/{tentativas}: {exc}")
            time.sleep(5)
    return None


def _salvar_csv(dados: list[dict], caminho: Path) -> None:
    quadro = pd.DataFrame(dados)
    quadro.to_csv(caminho, index=False, sep=";", encoding="utf-8-sig")


def _converter_txt_legado(texto: str, ano_mes: str, relatorio: str,
                          caminho: Path) -> bool:
    """Converte ``csvContent`` do arqleg no CSV usado pelo padronizador."""
    texto = texto.replace("<br>", "\n").replace("<BR>", "\n")
    linhas = [[parte.strip() for parte in linha.split(";")]
              for linha in texto.splitlines()]
    # Regra do notebook: só linhas cujo ranking é numérico (bancos, não totais).
    linhas = [linha for linha in linhas if linha and linha[0].isdigit()]
    if not linhas:
        return False
    n_colunas = max(len(linha) for linha in linhas)
    linhas = [linha + [""] * (n_colunas - len(linha)) for linha in linhas]
    quadro = pd.DataFrame(linhas)
    # Metadados explícitos mantêm a rastreabilidade do arquivo convertido.
    quadro["ano_mes"] = ano_mes
    quadro["relatorio"] = relatorio
    quadro.to_csv(caminho, index=False, sep=";", encoding="utf-8-sig")
    return True


def baixar_olinda(pasta_destino: Path, *, ano_inicial: int, ano_final: int,
                  tipo_inst: int, sessao: requests.Session, tentativas: int,
                  tempo_limite: int, pausa: float) -> tuple[list[Path], list[str]]:
    """Baixa 2014-2024 pela API Olinda, 4 relatórios por trimestre."""
    criados: list[Path] = []
    falhas: list[str] = []
    inicio = max(2014, ano_inicial)
    if inicio > ano_final:
        return criados, falhas
    print(f"  API Olinda: {inicio}-{ano_final} | tipo_instituicao={tipo_inst}")
    for ano in range(inicio, ano_final + 1):
        for trimestre in TRIMESTRES:
            ano_mes = int(f"{ano}{trimestre}")
            for codigo, nome in RELATORIOS_OLINDA.items():
                caminho = pasta_destino / f"IFDATA_{ano_mes}_{nome}.csv"
                if caminho.exists():
                    continue
                url = URL_OLINDA.format(ano_mes=ano_mes, tipo_inst=tipo_inst,
                                        codigo=codigo)
                resposta = _requisitar(sessao, url, tentativas=tentativas,
                                       tempo_limite=tempo_limite)
                if resposta is None:
                    falhas.append(caminho.name)
                    print(f"  [DESISTENCIA] {caminho.name}; tente em outro horário.")
                else:
                    registros = resposta.json().get("value", [])
                    if registros:
                        _salvar_csv(registros, caminho)
                        criados.append(caminho)
                        print(f"  [OK] {ano_mes} {nome}: {len(registros)} linhas")
                    else:
                        falhas.append(caminho.name)
                        print(f"  [VAZIO] {ano_mes} {nome}")
                time.sleep(pausa)
    return criados, falhas


def baixar_legado(pasta_destino: Path, *, ano_inicial: int, ano_final: int,
                  sessao: requests.Session, tentativas: int, tempo_limite: int,
                  pausa: float) -> tuple[list[Path], list[str]]:
    """Baixa 2000-2013 pela API antiga e converte o TXT para CSV."""
    criados: list[Path] = []
    falhas: list[str] = []
    fim = min(2013, ano_final)
    if ano_inicial > fim:
        return criados, falhas
    print(f"  API legada arqleg: {ano_inicial}-{fim}")
    for ano in range(ano_inicial, fim + 1):
        for trimestre in TRIMESTRES:
            mes = int(trimestre)
            mes2 = f"{mes:02d}"
            ano_mes = f"{ano}{mes2}"
            for codigo, nome in RELATORIOS_LEGADOS.items():
                caminho = pasta_destino / f"IFDATA_{ano_mes}_{nome}.csv"
                if caminho.exists():
                    continue
                arquivo = f"{ano}{mes2}/Top50{ano}{mes2}{codigo}P.txt"
                resposta = _requisitar(
                    sessao, URL_ARQLEG, params={"nomeArquivo": arquivo},
                    tentativas=tentativas, tempo_limite=tempo_limite)
                if resposta is None:
                    falhas.append(caminho.name)
                    print(f"  [DESISTENCIA] {arquivo}")
                else:
                    conteudo = resposta.json().get("csvContent")
                    if not conteudo:
                        falhas.append(caminho.name)
                        print(f"  [SEM CONTEUDO] {arquivo}")
                    elif _converter_txt_legado(conteudo, ano_mes, nome, caminho):
                        criados.append(caminho)
                        print(f"  [OK] {ano_mes} {nome}")
                    else:
                        falhas.append(caminho.name)
                        print(f"  [SEM BANCOS] {arquivo}")
                time.sleep(pausa)
    return criados, falhas


def baixar_lote(pasta_destino: Path | str | None = None,
                ano_inicial: int = CRITERIOS_DOWNLOAD["ano_inicial"],
                ano_final: int = CRITERIOS_DOWNLOAD["ano_final"],
                tipo_inst: int = 1, *, incluir_olinda: bool = True,
                incluir_legado: bool = True, tentativas: int = 3,
                tempo_limite: int = 120, pausa: float = 0.5
                ) -> tuple[list[Path], list[str]]:
    """Baixa os CSVs crus para ``pasta_destino`` e devolve ``(criados, falhas)``."""
    destino = Path(pasta_destino) if pasta_destino is not None else RAW_IFDATA
    destino.mkdir(parents=True, exist_ok=True)
    sessao = _sessao()
    criados: list[Path] = []
    falhas: list[str] = []
    print(f"Coletando IFData em {destino}")
    if incluir_legado:
        parciais, falhas_parciais = baixar_legado(
            destino, ano_inicial=ano_inicial, ano_final=ano_final,
            sessao=sessao, tentativas=tentativas,
            tempo_limite=tempo_limite, pausa=pausa)
        criados += parciais
        falhas += falhas_parciais
    if incluir_olinda:
        parciais, falhas_parciais = baixar_olinda(
            destino, ano_inicial=ano_inicial, ano_final=ano_final,
            tipo_inst=tipo_inst, sessao=sessao, tentativas=tentativas,
            tempo_limite=tempo_limite, pausa=pausa)
        criados += parciais
        falhas += falhas_parciais
    print(f"  Concluído: {len(criados)} arquivos novos, {len(falhas)} falhas")
    return criados, falhas


def listar_arquivos(pasta: Path | str | None = None) -> list[Path]:
    """Lista os arquivos crus IFData com nome no padrão esperado."""
    origem = Path(pasta) if pasta is not None else RAW_IFDATA
    if not origem.exists():
        raise FileNotFoundError(f"Pasta IFData não encontrada: {origem}")
    return sorted(p for p in origem.iterdir()
                  if p.is_file() and PADRAO_ARQUIVO.match(p.name))


def validar_cache(pasta: Path | str | None = None) -> pl.DataFrame:
    """Resume o cache local por relatório e era contábil (2000-2013 / 2014-2024)."""
    arquivos = listar_arquivos(pasta)
    if not arquivos:
        raise FileNotFoundError(
            f"Nenhum IFDATA_AAAAMM_<Relatorio>.csv em {pasta or RAW_IFDATA}. "
            "Rode `python -m src.collection.download_ifdata --baixar`.")
    registros = []
    for caminho in arquivos:
        encontrado = PADRAO_ARQUIVO.match(caminho.name)
        if encontrado is None:
            continue
        periodo, relatorio = encontrado.group(1), encontrado.group(2)
        registros.append({
            "arquivo": caminho.name,
            "ano_mes": periodo,
            "ano": int(periodo[:4]),
            "relatorio": relatorio,
            "era": "2000-2013" if int(periodo[:4]) < 2014 else "2014-2024",
        })
    quadro = pl.DataFrame(registros)
    print(f"  {quadro.height} arquivos em {pasta or RAW_IFDATA}")
    for (relatorio, era), grupo in quadro.group_by(["relatorio", "era"],
                                                     maintain_order=True):
        print(f"    {relatorio:10s} {era:10s}: {grupo.height} arquivos")
    if not quadro.filter((pl.col("ano") >= 2000) & (pl.col("ano") <= 2012)
                         & (pl.col("relatorio") == "Resumo")).height:
        print("  [AVISO] Nenhum Resumo em 2000-2012 — verificar coleta/padronização.")
    return quadro


def principal() -> int:
    analisador = argparse.ArgumentParser(
        description="Coleta e validação do cache local de arquivos IFData")
    analisador.add_argument("--pasta", default=str(RAW_IFDATA))
    analisador.add_argument("--baixar", action="store_true",
                            help="baixa Olinda (2014-2024) e arqleg (2000-2013)")
    analisador.add_argument("--tipo-inst", type=int, default=1,
                            help="TipoInstituicao da API Olinda (padrão 1, do notebook)")
    analisador.add_argument("--ano-inicial", type=int,
                            default=CRITERIOS_DOWNLOAD["ano_inicial"])
    analisador.add_argument("--ano-final", type=int,
                            default=CRITERIOS_DOWNLOAD["ano_final"])
    analisador.add_argument("--sem-olinda", action="store_true")
    analisador.add_argument("--sem-legado", action="store_true")
    analisador.add_argument("--tentativas", type=int, default=3)
    analisador.add_argument("--timeout", type=int, default=120)
    analisador.add_argument("--pausa", type=float, default=0.5)
    args = analisador.parse_args()

    if args.baixar:
        _, falhas = baixar_lote(
            args.pasta, ano_inicial=args.ano_inicial, ano_final=args.ano_final,
            tipo_inst=args.tipo_inst, incluir_olinda=not args.sem_olinda,
            incluir_legado=not args.sem_legado, tentativas=args.tentativas,
            tempo_limite=args.timeout, pausa=args.pausa)
        if falhas:
            print(f"[AVISO] {len(falhas)} combinações não baixadas; reexecute para retomar.",
                  file=sys.stderr)
    try:
        validar_cache(args.pasta)
    except FileNotFoundError as exc:
        print(f"[ERRO] {exc}", file=sys.stderr)
        return 1
    print(f"  Arquivos semestrais 1994-1999 em {RAW_HISTORICO}: fora do escopo")
    return 1 if args.baixar and falhas else 0


if __name__ == "__main__":
    raise SystemExit(principal())
