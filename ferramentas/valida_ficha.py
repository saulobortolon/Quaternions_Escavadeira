"""
Valida as fichas de máquina (esquema e coerência) e confronta o modelo gerado
com os dados publicados. Grava referencias/validacao_<id>.md para cada ficha
com dados de validação e termina com erro se algo sair das tolerâncias.

    python ferramentas/valida_ficha.py            # todas as fichas
    python ferramentas/valida_ficha.py volvo_ec200d
"""
import pathlib
import sys

import numpy as np

RAIZ = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

from escavadeira.ficha import carregar_ficha, listar_fichas  # noqa: E402
from escavadeira.validacao import metricas, relatorio  # noqa: E402

TOLERANCIA = {"massa": 0.5, "faixas": 3.0, "dimensoes": 3.0, "forcas": 5.0}      # erro relativo máximo, %
TOL_TABELA = 5.0                                               # erro absoluto mediano máximo, %


def main(ids):
    falhas = []
    for fid in ids:
        f = carregar_ficha(fid)                                # levanta erro se a ficha não for válida
        print(f"{f.id}: ficha válida; {len(f.entradas())} valores; fontes {f.resumo_procedencia()}")
        if not f.existe("validacao.tabela_elevacao") or len(f.arquivos) > 1:
            continue                                           # fichas derivadas (herda): validadas pela base
        v, itens, tab, _ = metricas(f)
        for grupo, nome, pub, mod in itens:
            e = abs(mod - pub)/pub*100
            if e > TOLERANCIA[grupo]:
                falhas.append(f"{f.id}: {nome}: erro {e:.1f}% > {TOLERANCIA[grupo]}%")
        e = np.median([abs(r["modelo"] - r["tabela"])/r["tabela"]*100 for r in tab])
        if e > TOL_TABELA:
            falhas.append(f"{f.id}: tabela de elevação: erro mediano {e:.1f}% > {TOL_TABELA}%")
        saida = RAIZ / "referencias" / f"validacao_{f.id}.md"
        saida.write_text(relatorio(f) + "\n", encoding="utf-8")
        print(f"  relatório em {saida.relative_to(RAIZ)}; tabela de elevação: erro mediano {e:.1f}%")
    for x in falhas:
        print("FALHA:", x)
    return 1 if falhas else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:] or listar_fichas()))
