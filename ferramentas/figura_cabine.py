"""Gera referencias/vista_cabine.png: vista do operador (câmera 'cabine') com o
painel de instrumentos, no modelo de pressões, subindo a lança com 3 t e girando.
Uso:  python ferramentas/figura_cabine.py"""
import os
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import mediapy as media      # noqa: E402
import mujoco                # noqa: E402

from escavadeira import sim                       # noqa: E402
from escavadeira.painel import Painel             # noqa: E402
from escavadeira.protecao import MonitorDanos     # noqa: E402

FICHA = "volvo_ec200d"
m, d = sim.carregar(ficha=FICHA, hidraulica="pressao", angulos_deg={"lanca": -15, "braco": 30, "cacamba": 70}, carga=3000)
c = sim.criar_controle(m, d, ficha=FICHA)
mon = MonitorDanos(m, d, FICHA)
painel = Painel(m, d, c, FICHA, monitor=mon)
R = sim.Renderizador(m, 1080, 720)
for k in range(int(2.2/m.opt.timestep)):
    c.aplicar([0.4, 1.0, 0, 0] if k*m.opt.timestep > 0.3 else [0, 0, 0, 0], m.opt.timestep)
    mujoco.mj_step(m, d)
    mon.passo()
    painel.passo()
destino = os.path.join(os.path.dirname(__file__), "..", "referencias", "vista_cabine.png")
media.write_image(destino, R.cabine(d, painel))
print("gerado:", os.path.normpath(destino))
