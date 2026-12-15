"""
Dual-quaternions para poses (atitude + posição) de corpos rígidos.

Um dual-quaternion é  X = r + ε s,  com r, s quaternions e ε² = 0 (ε ≠ 0).
Representação aqui: array de 8 números [r0 r1 r2 r3 s0 s1 s2 s3].

Pose de um corpo (atitude q, posição t no referencial pai):
    X = q + ε ½ t∘q          (t como quaternion puro)
Unitário: |q| = 1 e q·s = 0 (duas restrições, 6 graus de liberdade).

Convenções iguais às de escavadeira/quaternion.py e do MuJoCo: [w, x, y, z],
X leva do referencial do corpo para o do pai. Composição: X_02 = X_01 ∘ X_12.

Referências: W. K. Clifford (1873); K. Daniilidis, Hand-eye calibration using
dual quaternions, IJRR 18(3), 1999; L. Kavan et al., Dual quaternions for rigid
transformation blending, Trinity College Dublin, TCD-CS-2006-46 (ScLERP);
B. V. Adorno, Robot kinematic modeling and control based on dual quaternion
algebra, HAL 01646624 (2017).
"""
import numpy as np

from . import quaternion as Q

UM = np.array([1.0, 0, 0, 0, 0, 0, 0, 0])


def partes(X):
    X = np.asarray(X, float)
    return X[:4], X[4:]


def juntar(r, s):
    return np.concatenate([r, s])


def mul(X, Y):
    """(r1 + ε s1)(r2 + ε s2) = r1 r2 + ε (r1 s2 + s1 r2)   (ε² = 0)."""
    r1, s1 = partes(X)
    r2, s2 = partes(Y)
    return juntar(Q.mul(r1, r2), Q.mul(r1, s2) + Q.mul(s1, r2))


def conj(X):
    """Conjugado quaternion das duas partes: inverso de um dual-quaternion unitário."""
    r, s = partes(X)
    return juntar(Q.conj(r), Q.conj(s))


def de_pose(q, t):
    """Atitude q e posição t -> X = q + ε ½ t∘q."""
    q = np.asarray(q, float)
    return juntar(q, 0.5*Q.mul(Q.pure(t), q))


def pose(X):
    """X -> (q, t), com t = 2 s∘q̄."""
    r, s = partes(X)
    return r.copy(), 2*Q.mul(s, Q.conj(r))[1:]


def rotacao(q):
    return de_pose(q, np.zeros(3))


def translacao(t):
    return de_pose(Q.QI, t)


def transformar(X, p):
    """Ponto p (no referencial do corpo) -> referencial do pai: q p q̄ + t."""
    q, t = pose(X)
    return Q.rotate(q, p) + t


def normalizar(X):
    """Projeta de volta nos dual-quaternions unitários (|r| = 1 e r·s = 0)."""
    r, s = partes(X)
    n = np.linalg.norm(r)
    r, s = r/n, s/n
    return juntar(r, s - (r @ s)*r)


def restricoes(X):
    """(|r|² − 1, r·s): os dois números que precisam ser zero."""
    r, s = partes(X)
    return r @ r - 1.0, r @ s


def exp(xi):
    """Exponencial de um dual-vetor puro ξ = a + ε b (a, b ∈ R³), dado como
    array de 6 números [a, b]. Para ξ = ½ θ (n̂ + ε(m + d n̂)) o resultado é
    o movimento de parafuso: giro θ em torno da reta de direção n̂ e momento m,
    com avanço d ao longo dela."""
    a, b = np.asarray(xi[:3], float), np.asarray(xi[3:], float)
    th = np.linalg.norm(a)
    if th < 1e-9:
        return normalizar(juntar(np.r_[1.0, a], np.r_[-(a @ b), b]))
    n = a/th
    p = n @ b
    s, c = np.sin(th), np.cos(th)
    r = np.r_[c, s*n]
    d = np.r_[-p*s, (s/th)*(b - p*n) + p*c*n]
    return juntar(r, d)


def log(X):
    """Inverso de exp para X unitário (com r0 ≥ 0 dá o menor parafuso):
    devolve [a, b] (6 números)."""
    r, s = partes(X)
    v = r[1:]
    sn = np.linalg.norm(v)
    th = np.arctan2(sn, r[0])
    if sn < 1e-9:
        return np.r_[v, s[1:]]
    n = v/sn
    p = (s[1:] @ n)*np.cos(th) - s[0]*np.sin(th)
    bp = s[1:] - (s[1:] @ n)*n
    return np.r_[th*n, bp*th/np.sin(th) + p*n]


def potencia(X, u):
    """X^u = exp(u log X)."""
    return exp(u*log(X))


def sclerp(X0, X1, u):
    """Interpolação de parafuso (ScLERP): X(u) = X0 ∘ (X0* ∘ X1)^u, u ∈ [0, 1].
    O corpo segue o movimento de parafuso único que leva X0 a X1, com velocidade
    angular e de avanço constantes. Escolhe o menor caminho (q e −q)."""
    D = mul(conj(X0), X1)
    if D[0] < 0:
        D = -D
    return mul(X0, potencia(D, u))


def torcao(X, X_ponto):
    """Velocidade no referencial do corpo a partir de Ẋ = ½ X ξ:
    devolve (ω, v) do corpo (v = velocidade da origem, nos eixos do corpo)."""
    xi = 2*mul(conj(X), X_ponto)
    return xi[1:4], xi[5:8]


def erro(X_atual, X_desejado):
    """Erro de pose como dual-vetor de 6 números, nos eixos do corpo atual:
    2 log(X_atual* ∘ X_desejado) = (θ n̂, deslocamento ao longo do parafuso)."""
    D = mul(conj(X_atual), X_desejado)
    if D[0] < 0:
        D = -D
    return 2*log(D)


def parafuso(X):
    """Parâmetros de Chasles do deslocamento X (unitário): giro θ em torno da reta
    de direção n̂ que passa pelo ponto p (o mais próximo da origem), com avanço d
    ao longo dela. Devolve (θ, d, n̂, p). Para translação pura, θ = 0 e n̂ é a
    direção da translação (p fica indefinido: devolve zeros)."""
    D = X if X[0] >= 0 else -np.asarray(X)
    xi = 2*log(D)                       # ξ = θ n̂ + ε (θ m + d n̂),  m = p × n̂
    a, b = xi[:3], xi[3:]
    th = np.linalg.norm(a)
    if th < 1e-9:
        dist = np.linalg.norm(b)
        return 0.0, dist, (b/dist if dist > 0 else np.zeros(3)), np.zeros(3)
    n = a/th
    dd = b @ n
    mom = (b - dd*n)/th
    return th, dd, n, np.cross(n, mom)
