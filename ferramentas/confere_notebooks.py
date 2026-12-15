"""
Confere se os notebooks de colab/ e local/ estão em dia com as fontes
(ferramentas/fonte_XX_*.py), comparando só o que é conteúdo: o tipo e o texto
de cada célula (markdown e código Python).

Saídas de execução, contadores, ids e metadados são ignorados: um notebook
executado e salvo pelo Colab ou pelo Jupyter continua "em dia" se ninguém
mudou o texto das células. Espaços no fim das linhas também são ignorados
(o Colab os remove ao salvar).

Uso:
    python ferramentas/confere_notebooks.py      # sai com código 1 se algo divergir
"""
import importlib
import pathlib
import sys
import tempfile

import nbformat

AQUI = pathlib.Path(__file__).resolve().parent
RAIZ = AQUI.parent
sys.path.insert(0, str(AQUI))


def celulas(caminho):
    nb = nbformat.read(caminho, as_version=4)
    return [(c.cell_type, "\n".join(l.rstrip() for l in c.source.strip("\n").splitlines()))
            for c in nb.cells]


def main():
    problemas = []
    fontes = sorted(AQUI.glob("fonte_*.py"))
    with tempfile.TemporaryDirectory() as tmp:
        for fonte in fontes:
            mod = importlib.import_module(fonte.stem)
            nome = fonte.stem.removeprefix("fonte_") + ".ipynb"
            for variante in ("colab", "local"):
                gerado = pathlib.Path(tmp) / f"{variante}_{nome}"
                mod.nb.salvar(gerado, variante)
                versionado = RAIZ / variante / nome
                if not versionado.exists():
                    problemas.append(f"{variante}/{nome}: não existe (rode python ferramentas/{fonte.name})")
                    continue
                a, b = celulas(gerado), celulas(versionado)
                if a == b:
                    continue
                if len(a) != len(b):
                    problemas.append(f"{variante}/{nome}: {len(b)} células, a fonte gera {len(a)}")
                    continue
                difs = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
                problemas.append(f"{variante}/{nome}: células diferentes da fonte: {difs}")
    if problemas:
        print("Notebooks fora de dia com as fontes (edite a fonte e rode-a, não o notebook):")
        print("  " + "\n  ".join(problemas))
        sys.exit(1)
    print(f"Notebooks em dia com as fontes ({len(fontes)} fontes, colab e local; saídas ignoradas)")


if __name__ == "__main__":
    main()
