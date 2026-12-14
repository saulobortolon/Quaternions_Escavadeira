"""Gera referencias/curvas_vazao.png: curvas de vazão das válvulas e a resposta da lança
(modelo de pressões), como nas Figs. 3 e 11 de Jaiswal et al. 2024.  Uso: python ferramentas/figura_curvas_vazao.py"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.chdir(os.path.join(os.path.dirname(__file__), ".."))
import numpy as np, mujoco, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from escavadeira import sim
from escavadeira.ficha import carregar_ficha
from escavadeira.comando import curva_vazao
f0 = carregar_ficha("volvo_ec200d")
formas = [("abertura_rapida", "abertura rápida", "#257de0", "-"), ("linear", "linear", "#f47230", "--"), ("igual_porcentagem", "igual porcentagem", "#00b894", "-.")]
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666"})
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=200)
u = np.linspace(0, 1, 200)
for chave, nome, cor, ls in formas:
    fx = f0.alterar("comando.caracteristica_vazao.forma", chave)
    q = curva_vazao(fx)(u)
    a1.plot(100*u, 100*q, color=cor, lw=2, ls=ls)
    i = 60 if chave != "igual_porcentagem" else 150
    a1.annotate(nome, (100*u[i], 100*q[i]), xytext=(-8, 8) if chave=="abertura_rapida" else (8, -12) if chave=="igual_porcentagem" else (8,-4), textcoords="offset points", color="#191919", fontsize=9)
    m, d = sim.carregar(ficha=fx, hidraulica="pressao", angulos_deg={"lanca": -7, "braco": 25, "cacamba": 78},
                        cacamba_no_solo=False)
    c = sim.criar_controle(m, d, ficha=fx)
    for _ in range(250): c.aplicar([0,0,0,0], 0.002); mujoco.mj_step(m, d)
    t, v = [], []
    for n in range(int(2.0/0.002)):
        tt = n*0.002; c.aplicar([0, min(tt/1.5, 1), 0, 0], 0.002); mujoco.mj_step(m, d)
        t.append(tt); v.append(1e3*d.ten_velocity[m.tendon("cil_lanca").id])
    a2.plot(t, v, color=cor, lw=2, ls=ls, label=nome)
a1.set(xlabel="abertura do carretel (%)", ylabel="vazão relativa (%)", xlim=(0,100), ylim=(0,102))
a1.set_title("Característica de vazão (Jaiswal et al. 2024, Fig. 3)", fontsize=10, color="#191919", loc="left")
a2.set(xlabel="tempo (s)  —  joystick da lança em rampa de 0 a 100% em 1,5 s", ylabel="velocidade do pistão da lança (mm/s)", xlim=(0,2))
a2.set_title("Resposta no modelo de pressões (cf. Fig. 11 do artigo)", fontsize=10, color="#191919", loc="left")
a2.legend(frameon=False, loc="lower right")
for a in (a1, a2): a.grid(True, color="#e5e5e5", lw=0.6); a.set_axisbelow(True)
fig.text(0.01, 0.005, "Volvo EC200D (ficha volvo_ec200d), lança sozinha, sem carga. Abertura rápida: 1−(1−u)^4,5; igual porcentagem: (20^u−1)/19.", fontsize=8, color="#666666")
fig.tight_layout(rect=(0,0.03,1,1))
fig.savefig("referencias/curvas_vazao.png")
