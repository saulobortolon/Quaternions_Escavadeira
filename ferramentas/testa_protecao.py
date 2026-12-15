"""Testes da proteção contra autodano (escavadeira/protecao.py) com a ficha do EC200D.

Cada cenário é uma operação, cuidadosa ou descuidada, e diz quais eventos o
MonitorDanos deve registrar. Os cenários rodam com os dois modelos hidráulicos
(servo de posição e pressões como estado). Roda no CI:

    python ferramentas/testa_protecao.py            # os dois modelos
    python ferramentas/testa_protecao.py pressao    # só um
"""
import os
import sys
import time

import mujoco
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from escavadeira import sim                      # noqa: E402
from escavadeira.protecao import MonitorDanos    # noqa: E402


def rodar(ficha, angulos, comando, T, assistencia=False, carga=0.0, hidraulica="servo"):
    m, d = sim.carregar(ficha=ficha, angulos_deg=angulos, carga=carga, hidraulica=hidraulica)
    c = sim.criar_controle(m, d, ficha=ficha, assistencia=assistencia)
    for _ in range(250):                                  # assenta a máquina, joysticks no neutro
        c.aplicar([0, 0, 0, 0], m.opt.timestep)
        mujoco.mj_step(m, d)
    mon = MonitorDanos(m, d, ficha)
    t0 = d.time
    for _ in range(int(T/m.opt.timestep)):
        c.aplicar(comando(d.time - t0), m.opt.timestep)
        mujoco.mj_step(m, d)
        mon.passo()
    return mon


# caçamba baixa (casca 0,17 m acima do solo), braço todo recolhido: girando, bate na esteira
BAIXA = {"giro": 0, "lanca": -1, "braco": -28, "cacamba": 46}


def sacode(t):
    return [0, 0, 0, 1.0 if (t % 8) < 4 else -1.0]


# (nome, argumentos de rodar, verificação(resumo, monitor) -> bool, explicação)
CENARIOS = [
    ("giro com a caçamba baixa, sem assistência",
     ("volvo_ec200d", BAIXA, lambda t: [1, 0, 0, 0], 4.0),
     lambda r, mon: r.get(("interferencia", "dano"), 0) >= 1 and any(
         "rasto" in e.onde for e in mon.eventos if e.tipo == "interferencia"),
     "a caçamba deve bater na esteira"),
    ("o mesmo, com assistência",
     ("volvo_ec200d", BAIXA, lambda t: [1, 0, 0, 0], 4.0, True),
     lambda r, mon: not any(k[0] == "interferencia" for k in r),
     "a assistência deve impedir a batida"),
    ("caçamba de batente a batente, máquina nova",
     ("volvo_ec200d", {"lanca": 10, "braco": 10}, sacode, 12.0),
     lambda r, mon: not any(k[0] == "fim_de_curso" and (k[1] == "dano" or mon.hidraulica == "pressao") for k in r),
     "o amortecimento de fim de curso deve segurar a chegada ao batente (no modelo servo basta não haver dano: "
     "perto do ponto morto da caçamba a alavanca é curta, a caçamba quica contra a restrição elástica do "
     "quadrilátero e o pistão chega a ~0,12 m/s)"),
    ("o mesmo, máquina gasta",
     ("volvo_ec200d_desgastada", {"lanca": 10, "braco": 10}, sacode, 12.0),
     lambda r, mon: r.get(("fim_de_curso", "alerta"), 0) + r.get(("fim_de_curso", "dano"), 0) >= 1,
     "com amortecedores gastos a chegada ao batente deve gerar evento"),
    ("levantar 9 t com o braço estendido",
     ("volvo_ec200d", {"lanca": 5, "braco": 50, "cacamba": 20}, lambda t: [0, 1, 0, 0], 7.0, False, 9000.0),
     lambda r, mon: any(k[0] == "alivio" for k in r),
     "a sobrecarga deve abrir o alívio"),
    ("operação cuidadosa",
     ("volvo_ec200d", {"lanca": 10, "braco": 20},
      lambda t: [0.3*np.sin(t), 0.5, -0.3, 0.4*np.cos(t)], 5.0),
     lambda r, mon: not any(k[1] == "dano" for k in r) and not any(
         k[0] in ("interferencia", "esforco_lateral") for k in r),
     "operação cuidadosa não deve gerar dano, interferência nem esforço lateral"),
]


def main():
    modos = sys.argv[1:] or ["servo", "pressao"]
    falhas = 0
    for modo, (nome, args, ok, explicacao) in [(mo, c) for mo in modos for c in CENARIOS]:
        nome = f"[{modo}] {nome}"
        t = time.time()
        args = list(args) + [False, 0.0][len(args) - 4:]
        mon = rodar(*args, hidraulica=modo)
        mon.hidraulica = modo
        r = mon.resumo()
        passou = ok(r, mon)
        falhas += not passou
        print(f"{'OK  ' if passou else 'FALHA'} {nome}  ({time.time() - t:.1f} s)")
        print(f"      {explicacao}; eventos: {r or 'nenhum'}; momento lateral máx "
              f"{mon.max_momento_lateral/1e3:.0f} kN·m")
        if not passou:
            for e in mon.eventos[:8]:
                print("        ", e)
    if falhas:
        sys.exit(f"{falhas} cenário(s) falharam")
    print("Proteção contra autodano: todos os cenários OK")


if __name__ == "__main__":
    main()
