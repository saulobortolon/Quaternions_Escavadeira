"""
Reconstrói a geometria e as massas desconhecidas da EC200D a partir do prospecto
(mínimos quadrados). É a fonte "ajuste_prospecto" da ficha volvo_ec200d.json.

Hoje os pinos da ficha vêm dos desenhos do prospecto (ferramentas/mede_prospecto.py),
e daqui vêm só as massas (etapa D) e a base do cilindro da lança (etapa E, com a
haste medida fixa). As etapas A..C e P ficam como exemplo de
ajuste sem desenho: reproduzem o prospecto com erro de ~3% e, mesmo assim, punham o
ressalto do cilindro da lança 1,3 m fora do lugar (identificabilidade). Não rode a
etapa P para a EC200D: ela substituiria os pinos medidos.

O prospecto não traz posições de pinos, centros de massa nem a divisão de massas
entre chassi e estrutura superior. Ele traz, porém, resultados que dependem
deles: faixas de trabalho, forças ISO 6015, cursos dos cilindros e a tabela de
elevação ISO 10567. As etapas:

  A. envelope: pé da lança e faixas angulares das juntas -> faixas de trabalho
  B. cilindro do braço: pinos -> curso do prospecto + força ISO 6015 do braço
  C. quadrilátero da caçamba: balancim, biela e pinos -> curso, 175° e força ISO 6015 da caçamba
  D. massas: material rodante e CG da estrutura superior -> pontos da tabela limitados por tombamento
  E. base do cilindro da lança (haste medida fixa, a partir da base do desenho) ->
     pontos da tabela limitados pela hidráulica, mantendo a faixa de ângulos da lança

A..C são independentes da ficha; D e E usam a ficha atual (rodar nesta ordem e
copiar os resultados para a ficha entre as etapas). O problema tem mais
incógnitas do que dados: priors fracos escolhem uma solução plausível entre
muitas. Isso é parte do que se ensina: identificabilidade.

Precisa de scipy (não é dependência dos notebooks):
    pip install scipy
    python ferramentas/ajusta_geometria.py A      # ou B, C, P (pinos para a ficha), D, E
"""
import pathlib
import sys

import numpy as np
from scipy.optimize import least_squares

RAIZ = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ))

BASE_CIL_LANCA_DESENHO = [0.580, 0.222]  # medida no desenho (mede_prospecto.py), referencial do giro
L1, L2, L3 = 5.7, 2.9, 1.468            # lança, braço (prospecto) e raio da caçamba (ISO 6015)
P_ALIVIO = 32.4e6
ALVO = dict(A=9.88, B=9.74, C=6.72, F=9.41, G=6.53, H=3.65)
H_GIRO = 1.00                           # altura do plano do rolamento de giro (estimativa)
POSE_REF = np.deg2rad([15, -110, -120])  # lança (absoluto), braço e caçamba (relativos); só referencial, não pose física
LARGURA_BRACO = 105                     # prior da faixa do braço [°]: o envelope não a determina


def _u(a):
    return np.array([np.cos(a), np.sin(a)])


def _rot(a):
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


# ---------------- A. envelope ----------------
def _pontos(p, n):
    xf, zf, a1n, a1x, b2n, b2x, b3n = p
    a1 = np.linspace(a1n, a1x, n)[:, None, None]
    b2 = np.linspace(b2n, b2x, n)[None, :, None]
    b3 = np.linspace(b3n, b3n + np.deg2rad(175), n)[None, None, :]
    a2, a3 = a1 + b2, a1 + b2 + b3
    xb, zb = xf + L1*np.cos(a1), zf + L1*np.sin(a1)
    xa, za = xb + L2*np.cos(a2), zb + L2*np.sin(a2)
    x, z = xa + L3*np.cos(a3), za + L3*np.sin(a3)
    return [np.broadcast_to(v, (n, n, n)) for v in (xb, zb, xa, za, x, z, a3)]


def _metricas(p, n=61):
    xb, zb, xa, za, x, z, a3 = _pontos(p, n)
    out = dict(A=x.max(), C=-z.min(), F=z.max())
    m = np.abs(z) < 0.06
    out["B"] = x[m].max() if m.any() else 0
    m = np.abs(a3 + np.pi/2) < np.deg2rad(4)            # descarga: caçamba apontando para baixo
    out["G"] = z[m].max() if m.any() else 0
    frente = np.maximum(np.maximum(xb, xa), x)
    m = (z > 0) & (za > 0)
    out["H"] = frente[m].min() if m.any() else 9
    return out


def etapa_A():
    pri = np.array([0.15, 1.7, np.deg2rad(-40), np.deg2rad(62), np.deg2rad(-155), np.deg2rad(-30), np.deg2rad(-150)])
    esc = np.array([0.15, 0.25, 0.1, 0.1, 0.15, 0.15, 0.3])
    w = dict(A=1, B=1, C=1, F=1, G=1, H=0.3)

    def res(p):
        mm = _metricas(p)
        return np.r_[[w[k]*(mm[k] - ALVO[k])/0.02 for k in ALVO], 0.05*(p - pri)/esc,
                     (np.rad2deg(p[5] - p[4]) - LARGURA_BRACO)/0.5]
    best = None
    for k in range(12):
        s = least_squares(res, pri + np.random.default_rng(k).normal(0, 0.5, 7)*esc, diff_step=2e-3)
        if best is None or s.cost < best.cost:
            best = s
    p = best.x
    mm = _metricas(p, 121)
    print("pé da lança (x, z do solo):", p[:2].round(3))
    print("faixas absolutas [°]: lança", np.rad2deg(p[2:4]).round(1), "braço (rel.)", np.rad2deg(p[4:6]).round(1),
          "caçamba (rel.)", np.rad2deg([p[6], p[6] + np.deg2rad(175)]).round(1))
    print({k: (round(float(mm[k]), 3), ALVO[k]) for k in ALVO})
    np.save(RAIZ / "ferramentas" / "_envelope.npy", p)
    return p


def _envelope():
    arq = RAIZ / "ferramentas" / "_envelope.npy"
    return np.load(arq) if arq.exists() else etapa_A()


# ---------------- B. cilindro do braço ----------------
def etapa_B():
    p = _envelope()
    b2r = np.linspace(p[4], p[5], 401)
    A = np.pi*0.13**2/4

    def comp(x):                                       # x = haste (s, n) no braço, base (s, n) na lança
        pb = np.einsum("ijk,j->ik", np.array([[np.cos(b2r), -np.sin(b2r)], [np.sin(b2r), np.cos(b2r)]]), x[:2])
        pb = pb + np.array([L1, 0])[:, None]
        return np.linalg.norm(pb - x[2:4][:, None], axis=0)
    pri, esc = np.array([-0.6, 0.35, 2.9, 0.8]), np.array([0.2, 0.2, 0.4, 0.2])

    def res(x):
        L = comp(x)
        dl = np.abs(np.gradient(L, b2r))
        return np.r_[(L.max() - L.min() - 1.54)/0.003, (P_ALIVIO*A*dl.max()/(L2 + L3) - 92e3)/300,
                     np.minimum(dl.min() - 0.30, 0)/0.01, 0.3*(x - pri)/esc]
    best = min((least_squares(res, pri + np.random.default_rng(k).normal(0, .5, 4)*esc) for k in range(20)),
               key=lambda s: s.cost)
    x = best.x
    L = comp(x)
    print("braço: haste (s, n) no braço", x[:2].round(3), "base (s, n) na lança", x[2:].round(3))
    print(f"  recolhido {L.min():.3f} m, curso {L.max() - L.min():.3f} m, "
          f"força {P_ALIVIO*A*np.abs(np.gradient(L, b2r)).max()/(L2 + L3)/1e3:.1f} kN")
    return x


# ---------------- C. quadrilátero da caçamba ----------------
def _cadeia(x, b3):
    sB, nB, sR, nR, lr, lh, lq, psi = x
    O, Rp, B = np.array([L2, 0.]), np.array([sR, nR]), np.array([sB, nB])
    Q = O[:, None] + lq*_u(b3 + psi)
    d = Q - Rp[:, None]
    D = np.linalg.norm(d, axis=0)
    a = (lr**2 - lh**2 + D**2)/(2*D)
    h2 = lr**2 - a**2
    e = d/D
    P = Rp[:, None] + a*e + np.sqrt(np.maximum(h2, 0))*np.array([-e[1], e[0]])
    L = np.linalg.norm(P - B[:, None], axis=0)

    def ang(v1, v2):
        c = np.abs((v1*v2).sum(0))/np.linalg.norm(v1, axis=0)/np.linalg.norm(v2, axis=0)
        return np.rad2deg(np.arccos(np.clip(c, 0, 1)))
    return L, h2 > 0, ang(Q - P, Q - O[:, None]), ang(P - B[:, None], P - Rp[:, None]), P, Q


def etapa_C():
    p = _envelope()
    b3r = np.linspace(p[6], p[6] + np.deg2rad(175), 351)
    A = np.pi*0.115**2/4
    pri = np.array([0.45, 0.50, 2.45, 0.12, 0.55, 0.50, 0.42, np.deg2rad(150)])
    esc = np.array([0.2, 0.15, 0.15, 0.1, 0.15, 0.15, 0.1, 0.6])

    def res(x):
        L, ok, t1, t2, *_ = _cadeia(x, b3r)
        d = np.gradient(L, b3r)
        return np.r_[(L.max() - L.min() - 1.065)/0.003, (P_ALIVIO*A*np.abs(d).max()/L3 - 126e3)/300,
                     (L.min() - 1.60)/0.05, np.minimum(-d.max() - 0.05, 0)/0.005, (~ok).sum()*10.0,
                     np.minimum(t1.min() - 20, 0), np.minimum(t2.min() - 20, 0), 0.3*(x - pri)/esc]
    sols = []
    for k in range(60):
        try:
            sols.append(least_squares(res, pri + np.random.default_rng(k).normal(0, .6, 8)*esc))
        except ValueError:
            pass
    x = min(sols, key=lambda s: s.cost).x
    L, ok, t1, t2, *_ = _cadeia(x, b3r)
    print("caçamba: base do cilindro (s, n)", x[:2].round(3), "pivô do balancim (s, n)", x[2:4].round(3))
    print(f"  balancim {x[4]:.3f} m, biela {x[5]:.3f} m, manivela {x[6]:.3f} m a {np.rad2deg(x[7]):.1f}°")
    print(f"  recolhido {L.min():.3f} m, curso {L.max() - L.min():.3f} m, "
          f"ângulos de transmissão mín. {t1.min():.0f}° e {t2.min():.0f}°")
    return x


def etapa_P():
    """Pinos de A..C no referencial do giro, na pose de referência (os da lança vêm da etapa E)."""
    xb, xc = etapa_B(), etapa_C()
    p = _envelope()
    pe = np.array([p[0], p[1] - H_GIRO])
    a1, b2, b3 = POSE_REF
    a2, a3 = a1 + b2, a1 + b2 + b3
    pl = pe + _rot(a1) @ [L1, 0]
    pb = pl + _rot(a2) @ [L2, 0]
    P = {"pe_lanca": pe, "cil_braco_base": pe + _rot(a1) @ xb[2:4], "ponta_lanca": pl, "cil_braco_haste": pl + _rot(a2) @ xb[:2],
         "cil_cacamba_base": pl + _rot(a2) @ xc[:2], "pivo_balancim": pl + _rot(a2) @ xc[2:4], "pino_cacamba": pb}
    _, _, _, _, PP, QQ = _cadeia(xc, np.array([b3]))
    P["articulacao_biela"] = pl + _rot(a2) @ PP[:, 0]
    P["pino_biela_cacamba"] = pl + _rot(a2) @ QQ[:, 0]
    P["dente"] = pb + _rot(a3) @ [L3, 0]
    for k, v in P.items():
        print(f'      "{k}": [{v[0]:.3f}, {v[1]:.3f}],')
    return P


# ---------------- D. massas (tabela de elevação, pontos de tombamento) ----------------
def _pontos_tabela(f, hidraulicos):
    from escavadeira.validacao import Validador
    v = Validador(f)
    tab = [dict(zip(f["validacao.tabela_elevacao.colunas"], ln)) for ln in f["validacao.tabela_elevacao.linhas"]]
    pts = [(r["altura"], r["raio"], lado, r[lado]) for r in tab for lado in ("longitudinal", "transversal")
           if r[lado] is not None and bool(r[f"{lado}_hidraulico"]) == hidraulicos]
    return [q for q in pts if v._pose_elevacao(q[1], q[0]) is not None]


def etapa_D():
    from escavadeira.ficha import carregar_ficha
    from escavadeira.validacao import Validador
    f0 = carregar_ficha("volvo_ec200d")
    pts = _pontos_tabela(f0, hidraulicos=False)
    fixas = sum(f0[c] for c in ("massas.corpos.giro.componentes.1.massa", "massas.corpos.lanca.massa",
                                "massas.corpos.braco.massa", "massas.corpos.balancim.massa",
                                "massas.corpos.biela.massa", "massas.corpos.cacamba.massa"))
    total = f0["massas.massa_operacional"]
    cm0 = list(f0["massas.corpos.giro.componentes.0.cm"])

    def ficha(x):
        f = f0.alterar("massas.corpos.chassi.componentes.0.massa", float(x[0]))
        f = f.alterar("massas.corpos.giro.componentes.0.massa", float(total - x[0] - fixas))
        return f.alterar("massas.corpos.giro.componentes.0.cm", [float(x[1]), *cm0[1:]])

    def res(x):
        v = Validador(ficha(x))
        return np.array([(0.75*v.elevacao(R, h, lado == "transversal")[0] - val)/val for h, R, lado, val in pts])
    s = least_squares(lambda x: np.r_[res(x)/0.01, (x - [6900, -0.6])/[600, 0.5]], [6900, -0.35],
                      diff_step=[1e-3, 1e-2])
    r = res(s.x)
    print(f"material rodante {s.x[0]:.0f} kg; estrutura superior {total - s.x[0] - fixas:.0f} kg com CG em x = {s.x[1]:.3f} m")
    print(f"  {len(pts)} pontos: erro médio {r.mean()*100:+.1f}%, absoluto mediano {np.median(np.abs(r))*100:.1f}%")


# ---------------- E. cilindro da lança (tabela de elevação, pontos hidráulicos) ----------------
def etapa_E():
    import mujoco
    from escavadeira.ficha import carregar_ficha
    from escavadeira.sim import fechar_cadeia
    from escavadeira.validacao import G, Validador
    f = carregar_ficha("volvo_ec200d")
    v = Validador(f)
    m, d, g = v.m, v.d, v.g
    dados = []
    for h, R, lado, val in _pontos_tabela(f, hidraulicos=True):
        pose = v._pose_elevacao(R, h)
        tomb, _ = v.elevacao(R, h, lado == "transversal")
        m.body_mass[m.body("cacamba").id] = 0
        mujoco.mj_resetData(m, d)
        d.qpos[m.jnt_qposadr[m.joint("lanca").id]], d.qpos[m.jnt_qposadr[m.joint("braco").id]] = pose
        fechar_cadeia(m, d)
        mujoco.mj_forward(m, d)
        jp = np.zeros((3, m.nv))
        mujoco.mj_jac(m, d, jp, None, d.site("pino_cacamba").xpos, m.body("braco").id)
        TJ = np.zeros((m.ntendon, m.nv))
        mujoco.mju_sparse2dense(TJ, d.ten_J, m.ten_J_rownnz, m.ten_J_rowadr, m.ten_J_colind)
        dof = m.jnt_dofadr[m.joint("braco").id]
        ell = TJ[m.tendon("cil_braco").id, dof]
        a, b, c = d.qfrc_bias[dof]/ell, G*jp[2, dof]/ell, g.cilindros["braco"]
        cap_b = (P_ALIVIO*c["A_cab"] - a)/b if b > 0 else (-P_ALIVIO*c["A_haste"] - a)/b
        dl = m.jnt_dofadr[m.joint("lanca").id]
        dados.append(dict(val=val, th=pose[0], bias=d.qfrc_bias[dl], jz=jp[2, dl], cap_b=cap_b, tomb=tomb))
    pe = g.pinos["pe_lanca"]
    Fmax = P_ALIVIO*g.cilindros["lanca"]["A_cab"]*g.cilindros["lanca"]["n"]
    lo, hi = g.faixa_junta("lanca")
    ths = np.linspace(lo, hi, 200)

    def comp(x, th):
        th = np.atleast_1d(th)
        ph = pe[:, None] + np.einsum("ijk,j->ik", np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]), x[2:] - pe)
        return np.linalg.norm(ph - x[:2, None], axis=0)

    def prev(x):
        return np.array([min(0.87*min((Fmax*(comp(x, q["th"] + 1e-5) - comp(x, q["th"] - 1e-5))[0]/2e-5 - q["bias"])
                                      / (G*q["jz"]), q["cap_b"]), 0.75*q["tomb"]) for q in dados])
    val = np.array([q["val"] for q in dados])
    x0 = np.array(BASE_CIL_LANCA_DESENHO)                 # prior: base medida no desenho
    haste = g.pinos["cil_lanca_haste"]

    def comp_base(x, th):
        return comp(np.r_[x, haste], th)

    def prev_base(x):
        return prev(np.r_[x, haste])

    def res(x):
        L = comp_base(x, ths)
        el = np.gradient(L, ths)
        return np.r_[(prev_base(x) - val)/val/0.03, (L.max() - L.min() - 1.235)/0.002,
                     np.minimum(el.min() - 0.3, 0)/0.01, (x - x0)/0.10]
    x = least_squares(res, x0).x
    L = comp_base(x, ths)
    e0 = (prev_base(x0) - val)/val*100
    e = (prev_base(x) - val)/val*100
    print(f"  base do desenho {x0}: erro mediano {np.median(np.abs(e0)):.1f}%, máximo {np.abs(e0).max():.1f}%")
    print(f'lança: "cil_lanca_base": [{x[0]:.3f}, {x[1]:.3f}] (desloc. {np.linalg.norm(x - x0):.3f} m); '
          f"recolhido {L.min():.3f} m, curso {L.max() - L.min():.3f} m")
    print(f"  {len(val)} pontos hidráulicos: erro absoluto mediano {np.median(np.abs(e)):.1f}%, máximo {np.abs(e).max():.1f}%")


if __name__ == "__main__":
    etapa = (sys.argv[1:] or ["A"])[0].upper()
    {"A": etapa_A, "B": etapa_B, "C": etapa_C, "P": etapa_P, "D": etapa_D, "E": etapa_E}[etapa]()
