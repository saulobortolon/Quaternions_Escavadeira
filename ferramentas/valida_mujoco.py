"""Valida o RNEA em quaternions (escavadeira/rnea.py) contra o MuJoCo (base fixa)
e testa a biblioteca de quaternions contra as identidades de Graf.
Uso:  python ferramentas/valida_mujoco.py"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
import numpy as np, mujoco
from escavadeira import quaternion as Q
from escavadeira.rnea import Escavadeira, escavadeira_mujoco
from escavadeira.sim import XML_ESCAVADEIRA

rng = np.random.default_rng(0)
# --- identidades de Graf
for _ in range(100):
    q = Q.normalize(rng.normal(size=4)); qd = rng.normal(size=4); qd -= (qd @ q)*q
    v = rng.normal(size=3)
    assert np.allclose(Q.to_matrix(q) @ v, Q.rotate(q, v))                      # R = E Gᵀ (19)
    assert np.allclose(Q.E(q) @ Q.E(q).T, np.eye(3)) and np.allclose(Q.G(q) @ q, 0)
    assert np.allclose(2*Q.E(q) @ qd, Q.omega_fixed(q, qd))                    # (15)
    assert np.allclose(2*Q.G(q) @ qd, Q.omega_body(q, qd))                     # (17)
    assert np.allclose(Q.from_matrix(Q.to_matrix(q)), q*np.sign(q[0]))
    assert Q.angle_between(Q.from_euler_zyx(*Q.to_euler_zyx(q)), q) < 1e-6   # q ≡ −q
    r = np.zeros(4); mujoco.mju_mulQuat(r, q, Q.normalize(qd)); assert np.allclose(r, Q.mul(q, Q.normalize(qd)))
print("identidades de Graf: OK (100 quaternions aleatórios); produto igual ao do MuJoCo")

# --- RNEA × MuJoCo
xml = XML_ESCAVADEIRA.read_text().replace('<freejoint name="base"/>', '')
mm = mujoco.MjModel.from_xml_string(xml); mm.dof_damping[:] = 0
mm.body_mass[mm.body("carga").id] = 0; mm.body_inertia[mm.body("carga").id] = 0   # caçamba vazia
d = mujoco.MjData(mm)
mod = Escavadeira(escavadeira_mujoco(), atrito=(0, 0, 0, 0))
pior_b = pior_M = 0
for _ in range(20):
    th, thd = rng.uniform(-0.6, 0.6, 4), rng.uniform(-0.6, 0.6, 4)
    d.qpos[:] = th; d.qvel[:] = thd; mujoco.mj_forward(mm, d)
    M = np.zeros((4, 4)); mujoco.mj_fullM(mm, d, M)
    pior_b = max(pior_b, np.abs(d.qfrc_bias - mod.rnea(th, thd, np.zeros(4))).max()/np.abs(d.qfrc_bias).max())
    pior_M = max(pior_M, np.abs(M - mod.massa(th)).max()/np.abs(M).max())
print(f"RNEA × MuJoCo (20 estados): erro relativo máx. bias {pior_b:.1e}, M {pior_M:.1e}")
assert pior_b < 1e-6 and pior_M < 1e-6

# --- dual-quaternions (Notebook 7)
from escavadeira import dualquat as DQ, descarga as DC
from escavadeira import sim as _sim
pior = 0.0
for _ in range(100):
    q1, q2 = Q.normalize(rng.normal(size=4)), Q.normalize(rng.normal(size=4))
    t1, t2 = rng.normal(size=3)*3, rng.normal(size=3)*3
    X1, X2 = DQ.de_pose(q1, t1), DQ.de_pose(q2, t2)
    qz, tz = DQ.pose(DQ.mul(X1, X2))
    pior = max(pior, Q.angle_between(qz, Q.mul(q1, q2)), np.abs(tz - (t1 + Q.rotate(q1, t2))).max())
    D = X1 if X1[0] >= 0 else -X1
    pior = max(pior, np.abs(DQ.exp(DQ.log(D)) - D).max(), *np.abs(DQ.restricoes(DQ.sclerp(X1, X2, 0.37))))
    T = DQ.translacao(rng.normal(size=3))                       # ScLERP não depende do ponto escolhido
    pior = max(pior, np.abs(DQ.sclerp(DQ.mul(X1, T), DQ.mul(X2, T), 0.6) - DQ.mul(DQ.sclerp(X1, X2, 0.6), T)).max())
X = DQ.exp(0.5*12*np.array([0, 0, -0.05, 0.4, 0, 0]))          # esteiras: arco de raio v/|ω| = 8 m
th, dd, n, p = DQ.parafuso(X)
pior = max(pior, abs(th - 0.6), abs(dd), np.abs(n - [0, 0, -1]).max(), np.abs(p - [0, -8, 0]).max(),
           np.abs(DQ.pose(X)[1] - [8*np.sin(0.6), -8*(1 - np.cos(0.6)), 0]).max())
m7, d7 = _sim.carregar(ficha="volvo_ec200d", angulos_deg={"giro": -60, "lanca": 20, "braco": 30, "cacamba": 50},
                       cacamba_no_solo=False)
d7.qpos[0:3] = [3.0, -1.0, 0.5]; d7.qpos[3:7] = Q.from_axis_angle([0, 0, 1], -0.4)
_sim.fechar_cadeia(m7, d7); mujoco.mj_forward(m7, d7)
for corpo in ("chassi", "giro", "lanca", "braco", "cacamba", "balancim", "biela"):
    qc, tc = DQ.pose(DC.pose_corpo(m7, d7.qpos, corpo))
    i = m7.body(corpo).id
    pior = max(pior, np.abs(tc - d7.xpos[i]).max(), Q.angle_between(qc, d7.xquat[i]))
print(f"dual-quaternions: composição, exp/log, ScLERP, parafuso e cadeia da EC200D × MuJoCo: erro máx. {pior:.1e}")
assert pior < 1e-9
