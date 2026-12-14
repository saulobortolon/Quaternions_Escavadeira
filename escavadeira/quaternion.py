"""
Álgebra de quaternions para dinâmica de corpos rígidos.

Notação e numeração de equações seguem B. Graf, "Quaternions and Dynamics"
(EPFL, 2007; arXiv:0811.2889):

    q = (q0, q⃗) = [w, x, y, z]       (parte real primeiro, como no MuJoCo)
    x  = q ∘ x' ∘ q̄                   (corpo -> referencial fixo)   eq. (8)
    x' = q̄ ∘ x ∘ q                    (fixo -> corpo)               eq. (8)

Todas as funções aceitam e devolvem numpy arrays.
"""
import numpy as np

QI = np.array([1.0, 0.0, 0.0, 0.0])   # quaternion identidade


# ---------------------------------------------------------------- álgebra
def mul(q, p):
    """Produto de Hamilton q ∘ p  — eq. (3):
    q∘p = (p0 q0 − q⃗·p⃗,  q0 p⃗ + p0 q⃗ + q⃗ × p⃗)"""
    q0, qv = q[0], np.asarray(q[1:])
    p0, pv = p[0], np.asarray(p[1:])
    return np.concatenate(([q0*p0 - qv @ pv], q0*pv + p0*qv + np.cross(qv, pv)))


def conj(q):
    """Conjugado q̄ = (q0, −q⃗)."""
    return np.array([q[0], -q[1], -q[2], -q[3]])


def norm(q):
    return float(np.linalg.norm(q))


def normalize(q):
    return np.asarray(q, float) / norm(q)


def pure(v):
    """Vetor 3D -> quaternion puro (0, v⃗)."""
    return np.concatenate(([0.0], v))


# ---------------------------------------------------------------- rotações
def from_axis_angle(axis, angle):
    """q = (cos φ/2, sin φ/2 · n̂)."""
    n = np.asarray(axis, float)
    n = n / np.linalg.norm(n)
    return np.concatenate(([np.cos(angle/2)], np.sin(angle/2)*n))


def to_axis_angle(q):
    q = normalize(q)
    if q[0] < 0:
        q = -q                         # q e −q representam a mesma rotação
    s = np.linalg.norm(q[1:])
    ang = 2*np.arctan2(s, q[0])
    eixo = q[1:]/s if s > 1e-12 else np.array([1.0, 0, 0])
    return eixo, ang


def rotate(q, v):
    """x = q ∘ (0,v⃗) ∘ q̄  (corpo -> fixo), eq. (8)."""
    return mul(mul(q, pure(v)), conj(q))[1:]


def rotate_inv(q, v):
    """x' = q̄ ∘ (0,v⃗) ∘ q  (fixo -> corpo), eq. (8)."""
    return mul(mul(conj(q), pure(v)), q)[1:]


def angle_between(q1, q2):
    """Ângulo da rotação relativa q̄1 ∘ q2 (em rad), insensível ao sinal."""
    r = mul(conj(q1), q2)
    return 2*np.arctan2(np.linalg.norm(r[1:]), abs(r[0]))   # preciso também p/ ângulos pequenos


# ---------------------------------------------------------------- matrizes de Graf
def E(q):
    """Matriz E (3×4) — §1.5.3:  ω⃗ = 2 E q̇  (ω no referencial fixo)."""
    q0, q1, q2, q3 = q
    return np.array([[-q1,  q0, -q3,  q2],
                     [-q2,  q3,  q0, -q1],
                     [-q3, -q2,  q1,  q0]])


def G(q):
    """Matriz G (3×4) — §1.5.4:  ω⃗' = 2 G q̇  (ω no referencial do corpo)."""
    q0, q1, q2, q3 = q
    return np.array([[-q1,  q0,  q3, -q2],
                     [-q2, -q3,  q0,  q1],
                     [-q3,  q2, -q1,  q0]])


def to_matrix(q):
    """Matriz de rotação R = E Gᵀ — eq. (19)."""
    return E(q) @ G(q).T


def from_matrix(R):
    """Matriz de rotação -> quaternion (método de Shepperd, numericamente estável)."""
    R = np.asarray(R, float)
    tr = np.trace(R)
    cand = [tr, R[0, 0], R[1, 1], R[2, 2]]
    i = int(np.argmax(cand))
    if i == 0:
        w = np.sqrt(1 + tr)/2
        q = [w, (R[2, 1]-R[1, 2])/(4*w), (R[0, 2]-R[2, 0])/(4*w), (R[1, 0]-R[0, 1])/(4*w)]
    elif i == 1:
        x = np.sqrt(1 + 2*R[0, 0] - tr)/2
        q = [(R[2, 1]-R[1, 2])/(4*x), x, (R[0, 1]+R[1, 0])/(4*x), (R[0, 2]+R[2, 0])/(4*x)]
    elif i == 2:
        y = np.sqrt(1 + 2*R[1, 1] - tr)/2
        q = [(R[0, 2]-R[2, 0])/(4*y), (R[0, 1]+R[1, 0])/(4*y), y, (R[1, 2]+R[2, 1])/(4*y)]
    else:
        z = np.sqrt(1 + 2*R[2, 2] - tr)/2
        q = [(R[1, 0]-R[0, 1])/(4*z), (R[0, 2]+R[2, 0])/(4*z), (R[1, 2]+R[2, 1])/(4*z), z]
    q = np.array(q)
    return q if q[0] >= 0 else -q


def from_euler_zyx(psi, theta, phi):
    """Ângulos de Euler (guinada ψ em z, arfagem θ em y, rolagem φ em x),
    R = Rz(ψ) Ry(θ) Rx(φ)  ->  q = qψ ∘ qθ ∘ qφ   (cf. Graf, Ap. C — ATENÇÃO à ordem!)."""
    return mul(mul(from_axis_angle([0, 0, 1], psi), from_axis_angle([0, 1, 0], theta)),
               from_axis_angle([1, 0, 0], phi))


def to_euler_zyx(q):
    """Inversa de from_euler_zyx. Singular em θ = ±90° (gimbal lock)."""
    R = to_matrix(q)
    theta = -np.arcsin(np.clip(R[2, 0], -1, 1))
    psi = np.arctan2(R[1, 0], R[0, 0])
    phi = np.arctan2(R[2, 1], R[2, 2])
    return psi, theta, phi


# ---------------------------------------------------------------- cinemática
def qdot_fixed(q, omega):
    """q̇ = ½ ω ∘ q  — eq. (12), ω no referencial fixo."""
    return 0.5*mul(pure(omega), q)


def qdot_body(q, omega_b):
    """q̇ = ½ q ∘ ω'  — eq. (14), ω' no referencial do corpo."""
    return 0.5*mul(q, pure(omega_b))


def omega_fixed(q, qdot):
    """ω = 2 q̇ ∘ q̄  — eq. (11)."""
    return 2*mul(qdot, conj(q))[1:]


def omega_body(q, qdot):
    """ω' = 2 q̄ ∘ q̇  — eq. (13)."""
    return 2*mul(conj(q), qdot)[1:]


def exp(v):
    """Exponencial de um quaternion puro (0, v⃗/2·2): rotação de |v| em torno de v/|v|.
    Útil para integrar q_{k+1} = q_k ∘ exp(ω' Δt) sem sair da esfera unitária."""
    ang = np.linalg.norm(v)
    if ang < 1e-12:
        return normalize(np.concatenate(([1.0], v/2)))
    return from_axis_angle(v/ang, ang)


# ---------------------------------------------------------------- dinâmica (Graf §1.6)
def rigid_body_rhs(state, J, torque_body=np.zeros(3)):
    """Lado direito da eq. (29) para o estado [q (4), ω' (3)]:
        ω̇' = J⁻¹ (T' − ω' × J ω')
        q̇  = ½ Gᵀ ω'"""
    q, w = state[:4], state[4:]
    wdot = np.linalg.solve(J, torque_body - np.cross(w, J @ w))
    qd = 0.5*G(q).T @ w
    return np.concatenate((qd, wdot))
