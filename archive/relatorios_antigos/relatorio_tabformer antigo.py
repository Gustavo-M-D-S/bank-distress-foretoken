#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
04_relatorio_tabformer.py
=========================
Lê as métricas gravadas pelo `03_treinar_tabformer.py`, imprime um relatório
legível no terminal e ATUALIZA a tabela de resultados do `README_tabformer.md`.

Dois modos:
  * `unico`  (padrão): lê `metricas_teste.json` de uma única divisão e mantém
    o comportamento original do projeto;
  * `rolling`: lê `metricas_teste.json` dos três folds do Rolling Origin,
    imprime a tabela por fold e a média, e grava um relatório em `resultados/`.

Por padrão, não sobrescreve o README quando as métricas vieram de treino em
modo rápido (`--teste-rapido`); use `--forcar` para atualizar de qualquer forma.

USO
---
    python 04_relatorio_tabformer.py                       # modo único
    python 04_relatorio_tabformer.py --modo rolling        # 3 folds + média
    python 04_relatorio_tabformer.py --modo rolling \
        --pasta-dados dados/tabformer --sufixo _sem_pre    # ablação
    python 04_relatorio_tabformer.py --forcar              # aceita modo rápido
"""
from __future__ import annotations

import argparse
import json
import os
import re

RAIZ = os.path.dirname(os.path.abspath(__file__))
PASTA_DADOS_PADRAO = os.path.join(RAIZ, "dados", "tabformer")
PASTA_RESULTADOS = os.path.join(RAIZ, "resultados")
ARQUIVO_README = os.path.join(RAIZ, "README_tabformer.md")

NOMES_FOLDS_PADRAO = ("fold_1", "fold_2", "fold_3")
CAMPOS_MEDIA = ("auroc", "auprc", "taxa_base_auprc", "f1", "precisao",
                "revocacao", "brier")


def numero(valor: float, casas: int = 4) -> str:
    """Formata número decimal com vírgula (padrão dos textos em português)."""
    if valor is None:
        return "—"
    return f"{valor:.{casas}f}".replace(".", ",")


def inteiro(valor: int) -> str:
    """Formata inteiro com ponto de milhar (padrão dos textos em português)."""
    return f"{valor:,d}".replace(",", ".")


def linha_tabela(rotulo: str, metricas: dict) -> str:
    return (f"| {rotulo} | {inteiro(metricas['n'])} | {inteiro(metricas['positivos'])} "
            f"| {numero(metricas['auroc'])} | {numero(metricas['auprc'])} "
            f"| {numero(metricas['taxa_base_auprc'], 5)} | {numero(metricas['f1'])} "
            f"| {numero(metricas['precisao'])} | {numero(metricas['revocacao'])} |")


def imprimir_bloco(rotulo: str, bloco: dict) -> None:
    """Imprime um bloco de métricas (validação ou teste)."""
    if not bloco:
        return
    print(f"\n  [{rotulo}] n={bloco['n']:,d} | positivos={bloco['positivos']:,d} "
          f"| taxa-base={bloco['taxa_base_auprc']:.5f}")
    print(f"      AUROC={bloco['auroc']:.4f} | AUPRC={bloco['auprc']:.4f} "
          f"({bloco['auprc'] / max(bloco['taxa_base_auprc'], 1e-9):.1f}x base) "
          f"| limiar={bloco['limiar']:.4f}")
    print(f"      F1={bloco['f1']:.4f} | precisão={bloco['precisao']:.4f} "
          f"| revocação={bloco['revocacao']:.4f} "
          f"| Brier={bloco.get('brier', float('nan')):.4f} "
          f"| especificidade={bloco['especificidade']:.4f} "
          f"| acurácia={bloco['acuracia']:.4f}")
    matriz = bloco["matriz"]
    print(f"      matriz: VP={matriz['VP']} FP={matriz['FP']} "
          f"FN={matriz['FN']} VN={matriz['VN']}")


def imprimir_configuracao(configuracao: dict) -> None:
    """Imprime os hiperparâmetros e o aviso de modo rápido."""
    if not configuracao:
        return
    print(f"  modelo: oculto={configuracao.get('oculto')} "
          f"camadas={configuracao.get('camadas')} "
          f"cabecas={configuracao.get('cabecas')} "
          f"dropout={configuracao.get('dropout')} "
          f"({configuracao.get('n_parametros', 0):,d} parâmetros)")
    print(f"  treino: {configuracao.get('epocas_pre_treino')} épocas pré-treino + "
          f"{configuracao.get('epocas_ajuste')} épocas de ajuste | "
          f"peso_positivo={configuracao.get('peso_positivo', 0):.1f} | "
          f"tempo={configuracao.get('tempo_total_segundos', 0) / 60:.1f} min")
    if configuracao.get("sem_pre_treino"):
        print("  ablação: SEM pré-treino (pesos aleatórios)")
    if configuracao.get("teste_rapido"):
        print("  [ATENÇÃO] métricas de MODO RÁPIDO (subconjunto) — "
              "não usar como resultado final")


def atualizar_readme(metricas: dict, validacao: dict) -> None:
    """Substitui as linhas da tabela única em README_tabformer.md."""
    with open(ARQUIVO_README, encoding="utf-8") as arquivo:
        conteudo = arquivo.read()
    novas_linhas = [linha_tabela("Teste (completo)", metricas)]
    if validacao:
        novas_linhas.insert(0, linha_tabela("Validação", validacao))
    bloco_novo = "\n".join(novas_linhas)
    padrao = re.compile(r"^\| (?:Validação|Teste \(completo\)) \|.*$", re.MULTILINE)
    if not padrao.search(conteudo):
        print("AVISO: tabela de resultados não encontrada no README_tabformer.md")
        return
    conteudo = padrao.sub("", conteudo)  # remove as linhas antigas de dados
    linhas: list[str] = []
    for linha in conteudo.splitlines():
        if linha.strip() == "" and linhas and linhas[-1].strip() == "":
            continue  # colapsa linhas vazias consecutivas, preservando uma
        linhas.append(linha)
    while linhas and linhas[-1].strip() == "":
        linhas.pop()
    for i, linha in enumerate(linhas):
        if linha.startswith("| Conjunto |"):  # insere após cabeçalho + separador
            linhas.insert(i + 2, bloco_novo)
            break
    with open(ARQUIVO_README, "w", encoding="utf-8") as arquivo:
        arquivo.write("\n".join(linhas) + "\n")
    print(f"\nTabela de resultados atualizada em {ARQUIVO_README}")


def relatorio_rolling(pasta: str, sufixo: str) -> None:
    """Relatório dos três folds do Rolling Origin com média simples."""
    pasta_folds = os.path.join(pasta, "folds")
    caminho_indice = os.path.join(pasta_folds, "indice_folds.json")
    if os.path.exists(caminho_indice):
        with open(caminho_indice, encoding="utf-8") as arquivo:
            folds = json.load(arquivo)["folds"]
    else:
        folds = [{
            "nome": nome,
            "pasta": os.path.join("folds", nome),
        } for nome in NOMES_FOLDS_PADRAO]

    print("=" * 78)
    print("RELATÓRIO TABFORMER — ROLLING ORIGIN CROSS VALIDATION")
    print("=" * 78)
    registros = []
    for configuracao_fold in folds:
        nome = configuracao_fold["nome"]
        caminho = os.path.join(
            pasta, configuracao_fold.get("pasta", os.path.join("folds", nome)),
            f"metricas_teste{sufixo}.json")
        if not os.path.exists(caminho):
            print(f"\n  [AVISO] {nome}: sem métricas em {caminho} — fold ignorado")
            continue
        with open(caminho, encoding="utf-8") as arquivo:
            metricas = json.load(arquivo)
        print(f"\n--- {nome} ---")
        print(f"  teste: {configuracao_fold.get('teste')} | "
              f"validação: {configuracao_fold.get('validacao')} | "
              f"embargo: {configuracao_fold.get('embargo')}")
        imprimir_configuracao(metricas.get("configuracao", {}))
        imprimir_bloco("validação", metricas.get("validacao", {}))
        imprimir_bloco("teste", metricas)
        registros.append((nome, configuracao_fold, metricas))

    if not registros:
        print("\nNenhum fold com métricas encontrado. Rode o treino dos folds primeiro.")
        return

    cabecalho = ("| Fold | Treino | Validação | Embargo | Teste | n | Positivos "
                 "| AUROC | AUPRC | Base | Precisão | Revocação | F1 | Brier |")
    separador = "|" + "-" * (len(cabecalho) - 2) + "|"
    linhas = [cabecalho, separador]
    for nome, cfg, met in registros:
        linhas.append(
            f"| {nome} | {cfg.get('treino')} | {cfg.get('validacao')} "
            f"| {cfg.get('embargo')} | {cfg.get('teste')} "
            f"| {inteiro(met['n'])} | {inteiro(met['positivos'])} "
            f"| {numero(met['auroc'])} | {numero(met['auprc'])} "
            f"| {numero(met['taxa_base_auprc'], 5)} | {numero(met['precisao'])} "
            f"| {numero(met['revocacao'])} | {numero(met['f1'])} "
            f"| {numero(met.get('brier', float('nan')))} |")

    medias = {campo: sum(m.get(campo, 0.0) or 0.0 for _, _, m in registros)
              / len(registros) for campo in CAMPOS_MEDIA}
    linhas.append(
        "| **Média** | — | — | — | — "
        f"| {inteiro(round(sum(m['n'] for _, _, m in registros) / len(registros)))} "
        f"| {inteiro(round(sum(m['positivos'] for _, _, m in registros) / len(registros)))} "
        + "".join(f"| **{numero(medias[campo], 5 if campo == 'taxa_base_auprc' else 4)}** "
                  for campo in CAMPOS_MEDIA) + "|")

    print("\n" + "=" * 78)
    print("RESULTADO CONSOLIDADO (teste, limiar escolhido na validação de cada fold)")
    print("=" * 78)
    tabela = "\n".join(linhas)
    print(tabela)

    os.makedirs(PASTA_RESULTADOS, exist_ok=True)
    caminho_saida = os.path.join(
        PASTA_RESULTADOS, f"tabformer_rolling{sufixo}.md")
    with open(caminho_saida, "w", encoding="utf-8") as arquivo:
        arquivo.write(
            "# TabFormer — Rolling Origin Cross Validation\n\n"
            "Validação temporal com três janelas expansivas e embargo de 1 ano. "
            "O limiar de decisão de cada fold foi escolhido maximizando o F1 "
            "apenas na validação daquele fold.\n\n"
            + tabela + "\n")
    print(f"\nRelatório gravado em: {caminho_saida}")


def principal() -> None:
    analisador = argparse.ArgumentParser(description="Relatório do TabFormer")
    analisador.add_argument("--modo", choices=["unico", "rolling"], default="unico",
                            help="unico: divisão única (padrão); rolling: 3 folds")
    analisador.add_argument("--pasta-dados", type=str, default=PASTA_DADOS_PADRAO,
                            help="pasta raiz dos artefatos")
    analisador.add_argument("--sufixo", type=str, default="",
                            help="sufixo do arquivo de métricas, ex.: _sem_pre")
    analisador.add_argument("--forcar", action="store_true",
                            help="atualiza o README mesmo em modo rápido")
    argumentos = analisador.parse_args()

    if argumentos.modo == "rolling":
        relatorio_rolling(argumentos.pasta_dados, argumentos.sufixo)
        return

    caminho = os.path.join(
        argumentos.pasta_dados, f"metricas_teste{argumentos.sufixo}.json")
    if not os.path.exists(caminho):
        print(f"Métricas não encontradas: {caminho}")
        return
    with open(caminho, encoding="utf-8") as arquivo:
        metricas = json.load(arquivo)
    validacao = metricas.get("validacao", {})
    configuracao = metricas.get("configuracao", {})
    teste_rapido = bool(configuracao.get("teste_rapido", False))

    print("=" * 78)
    print("RELATÓRIO TABFORMER — CONJUNTO DE TESTE")
    print("=" * 78)
    imprimir_configuracao(configuracao)
    imprimir_bloco("validação", validacao)
    imprimir_bloco("teste", metricas)

    if teste_rapido and not argumentos.forcar:
        print("\nREADME não atualizado (modo rápido). Use --forcar se for intencional.")
        return
    atualizar_readme(metricas, validacao)


if __name__ == "__main__":
    principal()
