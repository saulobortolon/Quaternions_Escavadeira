"""
Cenário do Notebook 7: escavadeira andando (esteiras) e girando enquanto
descarrega a caçamba num vagão em movimento.

- pose_corpo: cinemática direta da cadeia do MuJoCo em dual-quaternions;
- Esteiras: tração simplificada (velocidade imposta por força, limitada pela aderência);
- Vagao: corpo com junta prismática e velocidade imposta (a locomotiva não sente a carga);
- pedras_mjcf / vagao_mjcf: objetos soltos para sim.carregar(objetos=...);
- ServoJuntas: ângulos de junta desejados -> referências dos servos (giro e cilindros).

⚠️ Operar o implemento com a máquina em translação não é prática segura: os
manuais de operação pedem implemento baixo e parado durante o deslocamento.
O cenário é um exercício de cinemática e de controle, não um procedimento.
"""
import mujoco
import numpy as np

from . import dualquat as DQ
from . import quaternion as Q

ATIVAS = ("giro", "lanca", "braco", "cacamba")


# ---------------------------------------------------------------- cinemática
def _junta_dq(m, j, th):
    """Rotação de θ em torno do eixo da junta, que passa por jnt_pos (no corpo)."""
    p = m.jnt_pos[j]
    R = DQ.rotacao(Q.from_axis_angle(m.jnt_axis[j], th))
    return DQ.mul(DQ.mul(DQ.translacao(p), R), DQ.translacao(-p))


def pose_corpo(m, qpos, corpo, ponto=None):
    """Pose (dual-quaternion) do corpo no mundo, compondo a cadeia do modelo:
    X = Π (montagem do corpo ∘ juntas do corpo). Junta livre: a pose vem toda de
    qpos (o MuJoCo ignora body_pos/body_quat desse corpo). ponto: origem de uma
    ferramenta, no referencial do corpo."""
    cadeia, b = [], m.body(corpo).id
    while b != 0:
        cadeia.insert(0, b)
        b = m.body_parentid[b]
    X = DQ.UM
    for b in cadeia:
        juntas = range(m.body_jntadr[b], m.body_jntadr[b] + m.body_jntnum[b])
        if any(m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE for j in juntas):
            a = m.jnt_qposadr[juntas[0]]
            X = DQ.mul(X, DQ.de_pose(qpos[a + 3:a + 7], qpos[a:a + 3]))
            continue
        X = DQ.mul(X, DQ.de_pose(m.body_quat[b], m.body_pos[b]))
        for j in juntas:
            if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE:
                X = DQ.mul(X, _junta_dq(m, j, qpos[m.jnt_qposadr[j]]))
            elif m.jnt_type[j] == mujoco.mjtJoint.mjJNT_SLIDE:
                X = DQ.mul(X, DQ.translacao(m.jnt_axis[j]*qpos[m.jnt_qposadr[j]]))
    if ponto is not None:
        X = DQ.mul(X, DQ.translacao(ponto))
    return X


# ---------------------------------------------------------------- objetos
def vagao_mjcf(x0, y0, comprimento=6.0, largura=2.6, altura_piso=1.1, altura_parede=1.0,
               espessura=0.08, nome="vagao"):
    """Vagão aberto (gôndola) sobre trilhos paralelos a x, com junta prismática.
    Contato: contype/conaffinity 4 -> toca pedras e a casca da caçamba, não a máquina."""
    c, w, h, e = comprimento/2, largura/2, altura_parede/2, espessura/2
    est = 'contype="4" conaffinity="4" friction="0.8 0.01 0.001"'
    cor = 'rgba="0.35 0.45 0.55 1"'
    zc = altura_piso + h                                  # centro das paredes (mundo)
    paredes = [(0, 0, -h + e, c, w, e),                   # piso (posições relativas ao centro)
               (0, w - e, 0, c, e, h), (0, -w + e, 0, c, e, h),       # laterais
               (c - e, 0, 0, e, w, h), (-c + e, 0, 0, e, w, h)]       # cabeceiras
    geoms = "\n".join(f'      <geom type="box" pos="{px:.4g} {py:.4g} {pz:.4g}" size="{sx:.4g} {sy:.4g} {sz:.4g}" {est} {cor}/>'
                      for px, py, pz, sx, sy, sz in paredes)
    z0, z1 = 0.3, altura_piso                             # truque (só visual): rodas e longarinas
    return f'''<body name="{nome}" pos="{x0:.4g} {y0:.4g} {zc:.4g}">
      <joint name="{nome}" type="slide" axis="1 0 0"/>
      <inertial pos="0 0 0" mass="20000" diaginertia="2e4 6e4 6e4"/>
{geoms}
      <geom type="box" pos="0 0 {(z0 + z1)/2 - zc:.4g}" size="{c*0.85:.4g} {w*0.6:.4g} {(z1 - z0)/2:.4g}" contype="0" conaffinity="0" rgba="0.2 0.2 0.22 1"/>
      <site name="{nome}_centro" pos="0 0 {h:.4g}" size="0.05"/>
    </body>
'''


def pedras_mjcf(centros, lado=0.22, densidade=2600, prefixo="pedra"):
    """Cubos soltos (contype 4, conaffinity 5: tocam solo, casca, vagão e entre si)."""
    a = lado/2
    return "".join(f'<body name="{prefixo}{i}" pos="{c[0]:.4f} {c[1]:.4f} {c[2]:.4f}"><freejoint/>'
                   f'<geom type="box" size="{a} {a} {a}" density="{densidade}" contype="4" conaffinity="5" '
                   f'rgba="0.5 0.5 0.55 1"/></body>\n' for i, c in enumerate(centros))


# ---------------------------------------------------------------- acionamentos
class Vagao:
    """Velocidade imposta ao longo dos trilhos (a locomotiva não sente a carga)."""

    def __init__(self, m, d, velocidade, nome="vagao"):
        self.m, self.d, self.v = m, d, velocidade
        j = m.joint(nome).id
        self.qadr, self.dof = m.jnt_qposadr[j], m.jnt_dofadr[j]
        self.body = m.body(nome).id
        self.site = m.site(f"{nome}_centro").id

    def aplicar(self):
        self.d.qvel[self.dof] = self.v

    def pose(self):
        """Pose do referencial do vagão (centro do topo das paredes) como dual-quaternion."""
        return DQ.de_pose(self.d.xquat[self.body], self.d.site_xpos[self.site])


class Esteiras:
    """Tração simplificada das esteiras (sem patinar até o limite de aderência).

    A esteira rola sem escorregar: o chassi segue uma pose de referência que
    avança com a velocidade comandada no próprio referencial (avanço v e guinada ω),
        X_ref ← X_ref ∘ exp(½ ξ Δt),   ξ = (0, 0, ω, v, 0, 0)   (dual-quaternion),
    e qualquer desvio no plano (avanço, deriva lateral, guinada) gera uma força
    e um torque de mola-amortecedor rígidos (frequência f_n). A força fica limitada
    pela aderência μ·N e o torque de guinada pela resistência ao giro da esteira,
    μ·N·L/4 (L: comprimento de contato); acima disso a esteira patina.
    O atrito de deslizamento entre esteira e solo no MuJoCo deve ficar baixo
    (use sim.carregar(mu=...)): é este modelo que faz o papel da esteira."""

    def __init__(self, m, d, v=0.0, omega=0.0, f_n=2.0, zeta=1.0, mu_aderencia=0.7, corpo="chassi"):
        self.m, self.d, self.v, self.omega = m, d, v, omega
        self.b = m.body(corpo).id
        j = m.body_jntadr[self.b]
        self.qadr, self.dof = m.jnt_qposadr[j], m.jnt_dofadr[j]
        M = m.body_subtreemass[self.b]
        Iz = _inercia_z_total(m, d, self.b)
        wn = 2*np.pi*f_n
        self.k = np.array([M*wn**2, M*wn**2, Iz*wn**2])
        self.c = np.array([2*zeta*M*wn, 2*zeta*M*wn, 2*zeta*Iz*wn])
        Lc = 2*m.geom_size[m.geom("esteira_e").id][0]
        self.F_max = mu_aderencia*M*9.81
        self.T_max = self.F_max*Lc/4
        self.X_ref = self.pose()
        self.patinou = 0                                 # passos no limite de aderência

    def pose(self):
        return DQ.de_pose(self.d.qpos[self.qadr + 3:self.qadr + 7], self.d.qpos[self.qadr:self.qadr + 3])

    def aplicar(self):
        m, d = self.m, self.d
        dt = m.opt.timestep
        self.X_ref = DQ.normalizar(DQ.mul(self.X_ref, DQ.exp(0.5*dt*np.array([0, 0, self.omega, self.v, 0, 0]))))
        q = d.qpos[self.qadr + 3:self.qadr + 7]
        e = DQ.erro(self.pose(), self.X_ref)                         # eixos do chassi
        _, t_e = DQ.pose(DQ.mul(DQ.conj(self.pose()), self.X_ref))    # deslocamento até a referência
        v_b = Q.rotate_inv(q, d.qvel[self.dof:self.dof + 3])
        w_b = d.qvel[self.dof + 3:self.dof + 6]
        erro_pl = np.array([t_e[0], t_e[1], e[2]])                    # avanço, lateral, guinada
        erro_v = np.array([self.v - v_b[0], -v_b[1], self.omega - w_b[2]])
        u = self.k*erro_pl + self.c*erro_v
        F_b = np.array([u[0], u[1], 0.0])
        n = np.linalg.norm(F_b)
        sat = n > self.F_max or abs(u[2]) > self.T_max
        if n > self.F_max:
            F_b *= self.F_max/n
        T_b = np.array([0.0, 0.0, np.clip(u[2], -self.T_max, self.T_max)])
        if sat:                                          # patinando: a referência vem junto
            self.patinou += 1
            self.X_ref = DQ.mul(self.pose(), DQ.de_pose(Q.from_axis_angle([0, 0, 1], np.clip(e[2], -0.01, 0.01)),
                                                         np.r_[np.clip(t_e[:2], -0.01, 0.01), 0.0]))
        d.xfrc_applied[self.b, :3] = Q.rotate(q, F_b)
        d.xfrc_applied[self.b, 3:] = Q.rotate(q, T_b)


def _inercia_z_total(m, d, b):
    """Momento de inércia em torno do eixo vertical pelo CG da subárvore do corpo b."""
    mujoco.mj_forward(m, d)
    c = d.subtree_com[b]
    Iz = 0.0
    for k in range(m.nbody):
        a, ok = k, False
        while a != 0:
            if a == b:
                ok = True
                break
            a = m.body_parentid[a]
        if not ok:
            continue
        R = d.ximat[k].reshape(3, 3)
        I = R @ np.diag(m.body_inertia[k]) @ R.T
        r = d.xipos[k] - c
        Iz += I[2, 2] + m.body_mass[k]*(r[0]**2 + r[1]**2)
    return Iz


class ServoJuntas:
    """Ângulos de junta desejados -> referências dos servos do modelo "servo":
    giro (ângulo) e comprimentos dos cilindros (tabela L(θ) de Geometria2D).
    Limita a taxa das referências às velocidades máximas das bombas (vmax do
    modelo) e soma o adiantamento τ·L̇ do servo (como em sim.ControleTaxa)."""

    def __init__(self, m, d, ficha):
        from .geometria import Geometria2D
        from .sim import _numerico
        self.m, self.d = m, d
        self.g = Geometria2D(ficha)
        self.tab = {}
        for c in ATIVAS[1:]:
            th, L = self.g.varredura_cache(c, 1441)
            lo, hi = self.g.faixa_junta(c)
            ok = np.isfinite(L) & (th >= lo - 1e-9) & (th <= hi + 1e-9)
            self.tab[c] = (th[ok], L[ok])
        self.faixas = {c: self.g.faixa_junta(c) for c in ATIVAS[1:]}
        self.vmax = np.asarray(_numerico(m, "vmax", np.array([0.9, 0.2, 0.25, 0.3])), float)
        kp = m.actuator_gainprm[:, 0]
        self.tau = np.where(kp > 0, -m.actuator_biasprm[:, 2]/np.maximum(kp, 1e-9), 0.0)
        self.ref = d.ctrl.copy()
        # anti-windup (como em sim.ControleTaxa): a referência fica a no máximo
        # F_máx/k da posição real (a compressão do óleo até abrir o alívio)
        self.folga = np.abs(m.actuator_forcerange).max(axis=1)/np.maximum(kp, 1e-9)
        self.tendao = [m.actuator_trnid[i, 0] if m.actuator_trntype[i] == mujoco.mjtTrn.mjTRN_TENDON else -1
                       for i in range(m.nu)]
        self.passos = 0
        self.saturados = np.zeros(m.nu, int)           # passos com a taxa da referência no limite

    def _estado(self):
        m, d = self.m, self.d
        pos, vel = np.empty(m.nu), np.empty(m.nu)
        for i, k in enumerate(self.tendao):
            if k >= 0:
                pos[i], vel[i] = d.ten_length[k], d.ten_velocity[k]
            else:
                j = m.actuator_trnid[i, 0]
                pos[i], vel[i] = d.qpos[m.jnt_qposadr[j]], d.qvel[m.jnt_dofadr[j]]
        return pos, vel

    def comprimentos(self, ang):
        """ang: [giro, lanca, braco, cacamba] (rad) -> [giro, L_lanca, L_braco, L_cacamba]."""
        out = [ang[0]]
        for c, a in zip(ATIVAS[1:], ang[1:]):
            th, L = self.tab[c]
            out.append(np.interp(a, th, L))
        return np.array(out)

    def aplicar(self, ang, ang_ponto, dt):
        alvo = self.comprimentos(ang)
        h = 1e-4
        taxa = (self.comprimentos(np.asarray(ang) + h*np.asarray(ang_ponto)) - alvo)/h
        passo = np.clip(alvo - self.ref, -self.vmax*dt, self.vmax*dt)
        self.passos += 1
        self.saturados += np.abs(alvo - self.ref) > self.vmax*dt*1.0001 + 1e-6
        pos, vel = self._estado()
        folga = self.folga + self.tau*np.abs(vel)
        self.ref = np.clip(self.ref + passo, pos - folga, pos + folga)
        self.d.ctrl[:] = self.ref + self.tau*np.clip(taxa, -self.vmax, self.vmax)
