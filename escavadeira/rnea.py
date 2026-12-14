"""
Modelo dinâmico de base fixa da escavadeira (4 GDL: giro, lança, braço, caçamba)
por Newton-Euler recursivo, com TODA a orientação em quaternions
(sem matrizes de rotação).

Dinâmica:  M(θ) θ̈ + C(θ,θ̇) θ̇ + G(θ) + B θ̇ = τ + Jᵀ F_ext
  - rnea(θ, θ̇, θ̈)  -> τ (dinâmica inversa)
  - massa(θ)        -> M(θ), coluna a coluna via RNEA
  - dinamica_direta -> θ̈ = M⁻¹ (τ − h)

Validado contra o MuJoCo (ver ferramentas/valida_mujoco.py).
"""
import numpy as np
from .quaternion import QI, mul as qmul, normalize as qnormalize, \
    from_axis_angle as qaxis, rotate as qrot, rotate_inv as qrot_inv

# --------------------------------------------------------------------------
# Parâmetros (ordem de grandeza de uma escavadeira de ~20 t)
# --------------------------------------------------------------------------
class Corpo:
    def __init__(self, nome, m, Ic, c, r_junta, eixo, q_off=QI):
        self.nome = nome
        self.m = m                          # massa [kg]
        self.Ic = np.diag(Ic)               # inércia no CM, eixos do corpo [kg m²]
        self.c = np.asarray(c, float)       # CM relativo à própria junta (frame do corpo)
        self.r = np.asarray(r_junta, float) # posição da junta no frame do corpo pai
        self.a = np.asarray(eixo, float)    # eixo da junta (frame do corpo)
        self.q_off = q_off                  # orientação fixa relativa ao pai

def barra(m, L, h):
    """Inércia aproximada de uma viga caixão de comprimento L, seção h×h, ao longo de x."""
    Ixx = m*(2*h*h)/12
    Iyy = Izz = m*(L*L + h*h)/12
    return [Ixx, Iyy, Izz]

def escavadeira_padrao():
    return [
        Corpo("giro",    12000, [1.2e4, 2.4e4, 2.8e4], [-0.9, 0, 0.9], [0, 0, 1.0], [0, 0, 1]),
        Corpo("lanca",    1900, barra(1900, 5.7, 0.7), [2.6, 0, 0.3],  [0.3, 0, 0.9], [0, 1, 0]),
        Corpo("braco",     950, barra(950, 2.9, 0.5),  [1.3, 0, 0.0],  [5.7, 0, 0.0], [0, 1, 0]),
        Corpo("cacamba",   800, barra(800, 1.5, 1.0),  [0.7, 0, -0.2], [2.9, 0, 0.0], [0, 1, 0]),
    ]

# --------------------------------------------------------------------------
# Modelo
# --------------------------------------------------------------------------
class Escavadeira:
    def __init__(self, corpos=None, Q0=QI, g=9.81, atrito=(8e3, 6e3, 3e3, 1e3)):
        self.c = corpos or escavadeira_padrao()
        self.n = len(self.c)
        self.Q0 = qnormalize(np.asarray(Q0, float))  # inclinação do chassi (terreno)
        self.g = np.array([0, 0, -g])
        self.B = np.diag(atrito)                     # amortecimento viscoso nas juntas

    # ---------------- cinemática direta (só quaternions) ----------------
    def cinematica(self, th):
        """Retorna listas: Q_i (orientação), p_i (origem da junta), z_i (eixo no mundo)."""
        Q, p = self.Q0, np.zeros(3)
        Qs, ps, zs = [], [], []
        for i, b in enumerate(self.c):
            p = p + qrot(Q, b.r)
            Q = qmul(qmul(Q, b.q_off), qaxis(b.a, th[i]))
            Q = qnormalize(Q)
            Qs.append(Q); ps.append(p); zs.append(qrot(Q, b.a))
        return Qs, ps, zs

    def ponta_cacamba(self, th, L_dente=1.5):
        Qs, ps, _ = self.cinematica(th)
        return ps[-1] + qrot(Qs[-1], np.array([L_dente, 0, 0]))

    # ---------------- Newton-Euler recursivo ----------------
    def rnea(self, th, thd, thdd, gravidade=True):
        Qs, ps, zs = self.cinematica(th)
        n = self.n
        w = np.zeros(3); dw = np.zeros(3)
        a_o = -self.g if gravidade else np.zeros(3)   # truque: base acelerada para cima
        p_prev = np.zeros(3)
        F, N, cm = [None]*n, [None]*n, [None]*n
        for i, b in enumerate(self.c):
            r = ps[i] - p_prev
            a_o = a_o + np.cross(dw, r) + np.cross(w, np.cross(w, r))
            z = zs[i]
            dw = dw + z*thdd[i] + np.cross(w, z*thd[i])
            w = w + z*thd[i]
            rc = qrot(Qs[i], b.c)
            a_c = a_o + np.cross(dw, rc) + np.cross(w, np.cross(w, rc))
            # Inércia via quaternion: I_w x = Q ⊗ (I_c (Q* ⊗ x ⊗ Q)) ⊗ Q*
            Iw = lambda x, Q=Qs[i], I=b.Ic: qrot(Q, I @ qrot_inv(Q, x))
            F[i] = b.m*a_c
            N[i] = Iw(dw) + np.cross(w, Iw(w))
            cm[i] = rc
            p_prev = ps[i]
        tau = np.zeros(n)
        f = np.zeros(3); nn = np.zeros(3)
        for i in reversed(range(n)):
            d = (ps[i+1] - ps[i]) if i+1 < n else np.zeros(3)
            nn = N[i] + np.cross(cm[i], F[i]) + nn + np.cross(d, f)
            f = F[i] + f
            tau[i] = zs[i] @ nn
        return tau

    def massa(self, th):
        n = self.n
        M = np.zeros((n, n))
        for j in range(n):
            e = np.zeros(n); e[j] = 1
            M[:, j] = self.rnea(th, np.zeros(n), e, gravidade=False)
        return 0.5*(M + M.T)

    def gravidade(self, th):
        return self.rnea(th, np.zeros(self.n), np.zeros(self.n))

    def dinamica_direta(self, th, thd, tau, f_ext=None):
        h = self.rnea(th, thd, np.zeros(self.n)) + self.B @ thd
        if f_ext is not None:            # força na ponta da caçamba (escavação)
            h = h - self.jacobiano_ponta(th).T @ f_ext
        return np.linalg.solve(self.massa(th), tau - h)

    def jacobiano_ponta(self, th):
        Qs, ps, zs = self.cinematica(th)
        pt = self.ponta_cacamba(th)
        return np.column_stack([np.cross(zs[i], pt - ps[i]) for i in range(self.n)])

    # ---------------- energia (verificação) ----------------
    def energia(self, th, thd):
        Qs, ps, zs = self.cinematica(th)
        w = np.zeros(3); v_o = np.zeros(3); p_prev = np.zeros(3)
        T = V = 0.0
        for i, b in enumerate(self.c):
            v_o = v_o + np.cross(w, ps[i] - p_prev)
            w = w + zs[i]*thd[i]
            rc = qrot(Qs[i], b.c)
            v_c = v_o + np.cross(w, rc)
            wb = qrot_inv(Qs[i], w)
            T += 0.5*b.m*v_c @ v_c + 0.5*wb @ b.Ic @ wb
            V += -b.m*self.g @ (ps[i] + rc)
            p_prev = ps[i]
        return T, V



def rk4(f, x, dt):
    k1 = f(x); k2 = f(x + dt/2*k1); k3 = f(x + dt/2*k2); k4 = f(x + dt*k3)
    return x + dt/6*(k1 + 2*k2 + 2*k3 + k4)


def escavadeira_mujoco():
    """Parâmetros idênticos aos de modelos/escavadeira.xml (base fixa)."""
    return [
        Corpo("giro", 12000, [12000, 24000, 28000], [-0.9, 0, 0.9], [0, 0, 1.0], [0, 0, 1]),
        Corpo("lanca", 1900, [155, 5222, 5222], [2.6, 0, 0.3], [0.3, 0, 0.9], [0, 1, 0],
              qaxis([0, 1, 0], np.deg2rad(-20))),
        Corpo("braco", 950, [40, 670, 670], [1.3, 0, 0], [5.7, 0, 0], [0, 1, 0],
              qaxis([0, 1, 0], np.deg2rad(60))),
        Corpo("cacamba", 800, [133, 217, 217], [0.7, 0, -0.2], [2.9, 0, 0], [0, 1, 0],
              qaxis([0, 1, 0], np.deg2rad(40))),
    ]
