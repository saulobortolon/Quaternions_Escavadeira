"""Testes da casca da caçamba (geometria.cacamba_casca da ficha do EC200D):

- volume: rasa e coroada (SAE J296, 1:1) contra a capacidade do prospecto;
- filtros de contato: a casca toca o solo e objetos soltos, não a própria máquina;
- pedras: caem dentro, ficam ao levantar e girar, saem ao abrir a caçamba;
- apoio: com a caçamba no chão, baixar a lança ergue a frente da máquina, sem
  a casca afundar no solo.
Roda no CI:  python ferramentas/testa_cacamba.py
"""
import os
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from escavadeira import mjcf, sim                    # noqa: E402
from escavadeira.ficha import carregar_ficha         # noqa: E402

FICHA = "volvo_ec200d"
BOCA_PARA_CIMA = {"lanca": 15, "braco": 10, "cacamba": 10}
PERTO_DO_CHAO = {"lanca": 10, "braco": 40, "cacamba": 90}
LADO_PEDRA = 0.22                                    # m (≈ 28 kg de granito)


def verifica(nome, ok, detalhe):
    print(f"{'OK  ' if ok else 'FALHA'} {nome}: {detalhe}")
    return 0 if ok else 1


def centro_volume(ger):
    """Centroide do perfil da caçamba, no referencial do corpo 'cacamba'."""
    pts, _, _ = ger.perfil_cacamba()
    x, z = pts[:, 0], pts[:, 2]
    cr = x*np.roll(z, -1) - np.roll(x, -1)*z
    A = cr.sum()/2
    c = np.array([((x + np.roll(x, -1))*cr).sum()/(6*A), 0.0, ((z + np.roll(z, -1))*cr).sum()/(6*A)])
    return c - mjcf._xyz(ger.g.pinos[ger.g.corpos["cacamba"]["pivo"]])


def correr(m, d, c, T, joystick):
    for _ in range(int(T/m.opt.timestep)):
        c.aplicar(joystick, m.opt.timestep)
        mujoco.mj_step(m, d)


def pedras(modo, ficha, local):
    """Solta 5 pedras na caçamba; devolve as distâncias ao centro do volume
    depois de assentar, de levantar e de girar, e as alturas depois de abrir."""
    m0, d0 = sim.carregar(ficha=ficha, angulos_deg=BOCA_PARA_CIMA, hidraulica=modo)
    b = m0.body("cacamba").id
    c0 = d0.xpos[b] + d0.xmat[b].reshape(3, 3) @ local
    a = LADO_PEDRA
    objs = "".join(
        f'<body name="pedra{i}" pos="{_f(c0 + dp)}"><freejoint/>'
        f'<geom type="box" size="{a/2} {a/2} {a/2}" density="2600" contype="4" conaffinity="5" '
        f'rgba="0.5 0.5 0.55 1"/></body>\n'
        for i, dp in enumerate([(-0.15, -0.2, 0.5), (0.15, -0.2, 0.5), (-0.15, 0.2, 0.5), (0.15, 0.2, 0.5), (0, 0, 0.9)]))
    m, d = sim.carregar(ficha=ficha, angulos_deg=BOCA_PARA_CIMA, hidraulica=modo, objetos=objs)
    c = sim.criar_controle(m, d, ficha=ficha)
    ids = [m.body(f"pedra{i}").id for i in range(5)]

    def dist():
        centro = d.xpos[b] + d.xmat[b].reshape(3, 3) @ local
        return np.linalg.norm(d.xpos[ids] - centro, axis=1)

    correr(m, d, c, 2.0, [0, 0, 0, 0])
    r = {"assentou": dist()}
    correr(m, d, c, 2.5, [0, 1, 0, 0])
    r["levantou"] = dist()
    correr(m, d, c, 1.0, [0.6, 0, 0, 0])
    correr(m, d, c, 1.0, [0, 0, 0, 0])
    r["girou"] = dist()
    correr(m, d, c, 3.0, [0, 0, 0, -1])
    r["abriu"] = dist()
    correr(m, d, c, 1.0, [0, 0, 0, 0])                 # tempo para as pedras chegarem ao chão
    r["z_final"] = d.xpos[ids][:, 2]
    return r


def _f(v):
    return " ".join(f"{x:.4f}" for x in v)


def apoio(modo, ficha):
    """Caçamba a 0,6 m do chão, lança para baixo por 3 s: penetração e arfagem."""
    m, d = sim.carregar(ficha=ficha, angulos_deg=PERTO_DO_CHAO, hidraulica=modo)
    c = sim.criar_controle(m, d, ficha=ficha)
    ch = m.body("chassi").id
    pen, arf = 0.0, 0.0
    for n in range(int(3.0/m.opt.timestep)):
        c.aplicar([0, -1 if n*m.opt.timestep > 0.3 else 0, 0, 0], m.opt.timestep)
        mujoco.mj_step(m, d)
        pen = max(pen, -sim.folga_cacamba_solo(m, d))
        arf = max(arf, np.rad2deg(np.arcsin(d.xmat[ch].reshape(3, 3)[2, 0])))   # + = frente sobe
    return pen, arf


def main():
    f = carregar_ficha(FICHA)
    ger = mjcf.GeradorMJCF(f)
    falhas = 0

    # 1. volume
    rasa, coroada = ger.volume_cacamba()
    alvo = f["geometria.cacamba_casca.capacidade_coroada"]
    falhas += verifica("volume", abs(coroada/alvo - 1) < 0.05 and 0.5*alvo < rasa < coroada,
                       f"rasa {rasa:.3f} m³, coroada {coroada:.3f} m³ (prospecto {alvo} m³)")

    # 2. filtros de contato
    m, d = sim.carregar(ficha=FICHA, angulos_deg=BOCA_PARA_CIMA)
    casca = sim.geoms_casca(m)

    def toca(i, j):
        return bool((m.geom_contype[i] & m.geom_conaffinity[j]) or (m.geom_contype[j] & m.geom_conaffinity[i]))
    maquina = [i for i in range(m.ngeom) if m.geom_bodyid[i] != 0 and i not in casca]
    ok = len(casca) >= 8 and all(toca(i, m.geom("solo").id) for i in casca) \
        and not any(toca(i, j) for i in casca for j in maquina)
    falhas += verifica("filtros de contato", ok,
                       f"{len(casca)} geoms na casca; tocam o solo e objetos, não a máquina "
                       "(caçamba × esteira continua pelos pares monitorados)")

    # 3. pedras, nos dois modelos hidráulicos
    local = centro_volume(ger)
    for modo in ("servo", "pressao"):
        r = pedras(modo, FICHA, local)
        dentro = {k: float(r[k].max()) for k in ("assentou", "levantou", "girou")}
        ok = max(dentro.values()) < 0.8 and r["abriu"].min() > 1.0 and r["z_final"].max() < 0.4
        falhas += verifica(f"pedras ({modo})", ok,
                           "maior distância ao centro do volume: " +
                           ", ".join(f"{k} {v:.2f} m" for k, v in dentro.items()) +
                           f"; depois de abrir: menor {r['abriu'].min():.1f} m, altura máx {r['z_final'].max():.2f} m")

    # 4. apoio no chão
    for modo in ("servo", "pressao"):
        pen, arf = apoio(modo, FICHA)
        falhas += verifica(f"apoio no chão ({modo})", pen < 0.03 and arf > 2.0,
                           f"penetração máx {1e3*pen:.0f} mm; a frente sobe {arf:.1f}°")

    print(f"{falhas} verificação(ões) falharam" if falhas else "Caçamba: todas as verificações OK")
    return 1 if falhas else 0


if __name__ == "__main__":
    sys.exit(main())
