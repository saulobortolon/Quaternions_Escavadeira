"""Fonte do Notebook 7 — Dual-quaternions e ScLERP: descarga com a máquina em movimento."""
from notebook_util import Notebook, setup_colab, SETUP_LOCAL

nb = Notebook("07 — Dual-quaternions: descarga em movimento")

# =====================================================================
nb.md(r"""
# Notebook 7 — Dual-quaternions e ScLERP
### Descarregar num vagão em movimento com a escavadeira andando e girando

**Série *Quaternions_Escavadeira*:** treinador virtual de operação de escavadeiras.

| # | Notebook | Pergunta central |
|---|---|---|
| 1 | Quaternions e dinâmica de rotação | Como descrever e integrar rotações 3D sem singularidades? |
| 2 | Modelo multicorpo e parametrização realista | Que forças o braço exige, e quanto a máquina levanta antes de tombar? |
| 3 | Hidráulica e não linearidades | Como o óleo, as válvulas e as folgas mudam o movimento? |
| 4 | Objetos discretos | Como pegar, levantar e soltar toras e pedras? |
| 5 | Escavação em argila e areia | Como cortar o solo, encher a caçamba e carregar o caminhão? |
| 6 | Treinador virtual | Como avaliar a operação de um aluno-operador? |
| **7** | **Dual-quaternions: descarga em movimento** | **Como coordenar três referenciais que se movem ao mesmo tempo?** |

**Pré-requisitos:** Notebook 1 (quaternions, composição de rotações) e Notebook 2 (ficha da EC200D, cadeia de corpos).

---
#### O desafio
A Volvo EC200D anda devagar para a frente sobre as esteiras, fazendo uma **curva para a direita** (sentido horário visto de cima). Enquanto isso, a superestrutura **gira no sentido horário**, e lança, braço e caçamba levam 6 pedras até um **vagão** que passa em linha reta, e as soltam dentro dele.

São três referenciais em movimento ao mesmo tempo:

| Referencial | Movimento | Ferramenta deste notebook |
|---|---|---|
| chassi | arco de círculo (esteiras) | exponencial de dual-quaternion |
| vagão | translação retilínea | composição de poses |
| caçamba | o que o plano mandar | ScLERP no referencial do vagão + cinemática inversa |

> ⚠️ **Isto não se faz na máquina real.** Os manuais de operação pedem o implemento baixo e parado durante o deslocamento. Andar e operar ao mesmo tempo soma cargas dinâmicas, tira a atenção do operador, reduz a estabilidade e, na hidráulica real, divide a vazão das bombas entre a translação e o implemento. Aqui o cenário é um **exercício de cinemática e de controle**: um controlador automático faz o que nenhum operador deveria tentar. No Notebook 6, o treinador vai **penalizar** quem andar operando o implemento.

Marcações, como nos outros notebooks: 🔰 nivelamento · exercícios 🟢 básico, 🟡 intermediário, 🔴 avançado · 🚜 na escavadeira.
""")

nb.md("## 0. Preparação do ambiente")
nb.code(setup_colab(), so="colab")
nb.code(SETUP_LOCAL, so="local")
nb.code(r"""
import time
import numpy as np
import matplotlib.pyplot as plt
from escavadeira import sim            # primeiro: escolhe o backend gráfico do MuJoCo
from escavadeira import quaternion as Q
from escavadeira import dualquat as DQ
from escavadeira import descarga as DC
from escavadeira.ficha import carregar_ficha
from escavadeira.mjcf import GeradorMJCF
import mujoco
import mediapy as media
np.set_printoptions(precision=4, suppress=True)
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
FICHA = "volvo_ec200d"
f = carregar_ficha(FICHA)
""")

# =====================================================================
nb.md(r"""
## 1. Da atitude à pose: dual-quaternions

No Notebook 1, um quaternion unitário $q$ descreveu a **atitude** de um corpo. A **pose** completa precisa também da **posição** $\vec t$. Até aqui guardamos o par $(q, \vec t)$, e a composição de duas poses foi
$$ q_{02} = q_{01}\circ q_{12}, \qquad \vec t_{02} = \vec t_{01} + q_{01}\circ\vec t_{12}\circ\bar q_{01}. $$
O dual-quaternion junta as duas coisas num objeto só, com **uma** regra de composição: o produto.

> 🔰 **Nivelamento: números duais.** Um número dual é $a + \varepsilon b$, com $\varepsilon^2 = 0$ mas $\varepsilon \ne 0$ (W. K. Clifford, 1873). Parece estranho, mas tem uma propriedade útil: expandindo em série,
> $$ f(a + \varepsilon b) = f(a) + \varepsilon\, b\, f'(a), $$
> pois todos os termos com $\varepsilon^2$ somem. Avaliar uma função num número dual devolve o valor **e a derivada**. É o princípio da diferenciação automática.
""")
nb.code(r"""
class Dual:
    # número dual a + ε b
    def __init__(self, a, b=0.0):
        self.a, self.b = a, b
    def __add__(self, o):
        o = o if isinstance(o, Dual) else Dual(o)
        return Dual(self.a + o.a, self.b + o.b)
    __radd__ = __add__
    def __mul__(self, o):
        o = o if isinstance(o, Dual) else Dual(o)
        return Dual(self.a*o.a, self.a*o.b + self.b*o.a)      # ε² = 0
    __rmul__ = __mul__
    def __repr__(self):
        return f"{self.a:.6g} + ε·{self.b:.6g}"

eps = Dual(0.0, 1.0)
print("ε·ε =", eps*eps)
x = Dual(0.7, 1.0)                       # "x = 0,7, com dx = 1"
p = 3*x*x*x + 2*x + 1
print("3x³ + 2x + 1 em x = 0,7:", p, "   derivada exata:", 9*0.7**2 + 2)
""")
nb.md(r"""
Um **dual-quaternion** é $X = r + \varepsilon s$, com $r$ e $s$ quaternions (8 números). A pose de um corpo com atitude $q$ e posição $\vec t$ é
$$ X = q + \varepsilon\,\tfrac12\,\vec t\circ q. $$
Ele é **unitário** quando $|r| = 1$ e $r\cdot s = 0$: duas restrições, sobrando 6 graus de liberdade (3 de atitude, 3 de posição). Com isso:

| Operação | Fórmula |
|---|---|
| produto | $(r_1 + \varepsilon s_1)(r_2 + \varepsilon s_2) = r_1 r_2 + \varepsilon(r_1 s_2 + s_1 r_2)$ |
| composição de poses | $X_{02} = X_{01}\circ X_{12}$ |
| inverso (unitário) | $X^* = \bar r + \varepsilon\,\bar s$ |
| posição de volta | $\vec t = 2\,s\circ\bar r$ |
| ponto do corpo no pai | $\vec p = q\,\vec p\,'\,\bar q + \vec t$ |

A biblioteca `escavadeira/dualquat.py` implementa isso em poucas linhas. Conferimos contra o par $(q, \vec t)$:
""")
nb.code(r"""
q1, t1 = Q.from_axis_angle([0, 0, 1], np.deg2rad(30)), np.array([2.0, 1.0, 0.5])
q2, t2 = Q.from_axis_angle([0, 1, 0], np.deg2rad(-40)), np.array([5.5, 0.0, 1.5])
X1, X2 = DQ.de_pose(q1, t1), DQ.de_pose(q2, t2)
print("X1 =", X1)
print("restrições de X1 (|r|²−1, r·s):", np.round(DQ.restricoes(X1), 15))

q12, t12 = DQ.pose(DQ.mul(X1, X2))                    # composição por produto
print("composição por dual-quaternion:", q12, t12)
print("composição pelo par (q, t):    ", Q.mul(q1, q2), t1 + Q.rotate(q1, t2))
print("inverso: X1*∘X1 =", DQ.mul(DQ.conj(X1), X1).round(15))
""")
nb.md(r"""
#### Exercícios
* 🟢 **1.1** Mostre a partir da definição que $X^*$ é o inverso de um dual-quaternion unitário: calcule $X^*\circ X$ com $r\cdot s = 0$.
* 🟢 **1.2** Escreva o dual-quaternion de uma **translação pura** e de uma **rotação pura**. Verifique que $X = T(\vec t)\circ R(q)$: "primeiro gira, depois transla".
* 🟡 **1.3** Avalie `Dual` em $\sin$ (defina `seno(x) = Dual(np.sin(x.a), x.b*np.cos(x.a))`) e use-o para derivar $\sin(x^2)$. Por que o resultado é exato e não uma diferença finita?
""")
nb.code(r"""
# Espaço para os exercícios 1.1 – 1.3
""")

# =====================================================================
nb.md(r"""
## 2. A cadeia da escavadeira em dual-quaternions

🚜 A pose da caçamba no mundo é o produto das poses ao longo da cadeia chassi → giro → lança → braço → caçamba. Cada corpo contribui com:
* a **montagem** no corpo pai (`body_pos`, `body_quat` do MuJoCo);
* as **juntas**. Uma junta de rotação gira de $\theta$ em torno de um eixo que passa pelo ponto $\vec a$: $\;X_{\text{junta}} = T(\vec a)\circ R(\hat e, \theta)\circ T(-\vec a)$.

O chassi tem **junta livre**: a pose dele vem inteira do estado, `qpos[0:7]`. É assim que a máquina anda e tomba.

Como ponto de interesse usamos o **centro do volume da caçamba**, por onde passa o conteúdo, e não o pino. A pose dessa "ferramenta" é $X_{\text{ferr}} = X_{\text{caçamba}}\circ T(\vec c)$.
""")
nb.code(r"""
def pose_corpo(m, qpos, corpo, ponto=None):
    cadeia, b = [], m.body(corpo).id
    while b != 0:                                        # sobe até o mundo
        cadeia.insert(0, b)
        b = m.body_parentid[b]
    X = DQ.UM
    for b in cadeia:
        juntas = range(m.body_jntadr[b], m.body_jntadr[b] + m.body_jntnum[b])
        if any(m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE for j in juntas):
            a = m.jnt_qposadr[juntas[0]]                 # junta livre: pose = estado
            X = DQ.mul(X, DQ.de_pose(qpos[a + 3:a + 7], qpos[a:a + 3]))
            continue
        X = DQ.mul(X, DQ.de_pose(m.body_quat[b], m.body_pos[b]))           # montagem
        for j in juntas:
            if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE:
                a, e, th = m.jnt_pos[j], m.jnt_axis[j], qpos[m.jnt_qposadr[j]]
                Xj = DQ.mul(DQ.mul(DQ.translacao(a), DQ.rotacao(Q.from_axis_angle(e, th))), DQ.translacao(-a))
                X = DQ.mul(X, Xj)
    return X if ponto is None else DQ.mul(X, DQ.translacao(ponto))

# máquina numa pose qualquer, com o chassi fora do lugar (como se estivesse andando)
m, d = sim.carregar(ficha=FICHA, angulos_deg={"giro": -60, "lanca": 20, "braco": 30, "cacamba": 50},
                    cacamba_no_solo=False)
d.qpos[0:3] = [3.0, -1.0, 0.5]
d.qpos[3:7] = Q.from_axis_angle([0, 0, 1], np.deg2rad(-25))
sim.fechar_cadeia(m, d); mujoco.mj_forward(m, d)
for corpo in ("chassi", "giro", "lanca", "braco", "cacamba", "balancim", "biela"):
    q_, t_ = DQ.pose(pose_corpo(m, d.qpos, corpo))
    i = m.body(corpo).id
    print(f"{corpo:9s} |Δposição| = {np.linalg.norm(t_ - d.xpos[i]):.1e} m   "
          f"Δatitude = {np.rad2deg(Q.angle_between(q_, d.xquat[i])):.1e}°")
centro = GeradorMJCF(f).centro_volume_cacamba()
print("\ncentro do volume da caçamba (no corpo 'cacamba'):", centro.round(3), "m")
""")
nb.md(r"""
O produto de dual-quaternions reproduz o MuJoCo até o arredondamento. O balancim e a biela também batem: eles fecham o quadrilátero por restrição, mas cada um tem a sua própria cadeia de juntas até o mundo.

#### Exercícios
* 🟢 **2.1** Calcule com `pose_corpo` a posição dos dentes (o site `dente` do modelo, `m.site_pos`, no corpo da caçamba) e compare com `d.site_xpos`.
* 🟡 **2.2** Conte as multiplicações reais de um produto de dual-quaternions e de uma composição pelo par $(q, \vec t)$. Qual é mais barata? *(É por isso que muitos programas guardam o par e usam o dual-quaternion só onde ele ajuda.)*
""")
nb.code(r"""
# Espaço para os exercícios 2.1 – 2.2
""")

# =====================================================================
nb.md(r"""
## 3. Movimento de parafuso: as esteiras fazem uma curva

> 🔰 **Teorema de Chasles (1830).** Todo deslocamento de um corpo rígido é um **movimento de parafuso**: uma rotação $\theta$ em torno de uma reta (o eixo do parafuso) somada a uma translação $d$ **ao longo da mesma reta**.

O dual-quaternion guarda exatamente isso. Escrevendo a reta pela direção $\hat n$ e pelo momento $\vec m = \vec p\times\hat n$ (com $\vec p$ um ponto da reta),
$$ X = \exp\!\Big(\tfrac12\,\hat\xi\Big),\qquad \hat\xi = \theta\,\hat n + \varepsilon\,(\theta\,\vec m + d\,\hat n). $$
`DQ.exp` e `DQ.log` passam de um para o outro; `DQ.parafuso` devolve $(\theta, d, \hat n, \vec p)$.

🚜 **As esteiras.** Comandadas com avanço $v$ e guinada $\omega$ constantes, as esteiras impõem ao chassi a velocidade $\hat\xi_c = \omega\hat z + \varepsilon\,v\hat x$ **no referencial do chassi**. A cinemática $\dot X = \tfrac12 X\hat\xi_c$ (a mesma forma de $\dot q = \tfrac12 q\circ\omega'$ do Notebook 1) tem solução exata:
$$ X_{\text{chassi}}(t) = X_{\text{chassi}}(0)\circ\exp\!\big(\tfrac12\,t\,\hat\xi_c\big). $$
Com $\omega < 0$ (sentido horário), a trajetória é um arco de raio $R = v/|\omega|$, e o eixo do parafuso é a reta vertical pelo centro da curva.
""")
nb.code(r"""
CENA = dict(v=0.4, omega=-0.05,              # esteiras: 0,4 m/s (1,4 km/h), curva para a direita
            v_vagao=0.8, y_vagao=-6.5,       # vagão: 0,8 m/s em +x, na linha y = −6,5 m
            comprimento_vagao=4.5,           # vagão curto (vagonete de minério), 2,6 m de largura
            x_descarga=0.8,                  # x do centro do vagão no início da descarga
            t1=1.0, td=11.0, t_descarga=5.5, T=18.0,   # instantes [s]: plano, descarga, fim
            altura=1.5,                      # centro do conteúdo acima da borda do vagão [m]
            inclina=25.0, abre=100.0)        # caçamba: inclinação no transporte e giro na descarga [°]

xi_c = np.array([0, 0, CENA["omega"], CENA["v"], 0, 0])
ts = np.linspace(0, CENA["T"], 181)
caminho = np.array([DQ.pose(DQ.exp(0.5*t*xi_c))[1] for t in ts])
th, dd, n_, p_ = DQ.parafuso(DQ.exp(0.5*CENA["T"]*xi_c))
print(f"depois de {CENA['T']:.0f} s: giro θ = {np.rad2deg(th):.1f}° em torno de n = {n_}, avanço d = {dd:.2e} m")
print(f"eixo do parafuso passa por p = {p_.round(3)};  v/|ω| = {CENA['v']/abs(CENA['omega']):.1f} m")

plt.figure(figsize=(6, 4))
plt.plot(caminho[:, 0], caminho[:, 1], label="chassi (exp do dual-quaternion)")
plt.plot(*p_[:2], "k+", ms=12, label="eixo do parafuso")
plt.gca().set_aspect("equal"); plt.xlabel("x [m]"); plt.ylabel("y [m]"); plt.legend()
plt.title("Esteiras com v e ω constantes"); plt.show()
""")
nb.md(r"""
#### Exercícios
* 🟢 **3.1** Faça $\omega = 0$. O que `DQ.parafuso` devolve? E com $v = 0$ (a máquina gira no lugar, uma esteira para a frente e a outra para trás)?
* 🟡 **3.2** Integre $\dot X = \tfrac12 X\hat\xi_c$ com Euler explícito e $\Delta t = 0{,}1$ s e compare com a exponencial. O que acontece com as restrições $|r| = 1$ e $r\cdot s = 0$? (Use `DQ.restricoes`.)
* 🔴 **3.3** Mostre que $\exp$ de $\hat\xi = \tfrac12\theta(\hat n + \varepsilon\,\vec p\times\hat n)$ é a rotação de $\theta$ em torno da reta por $\vec p$, isto é, $T(\vec p)\circ R(\hat n,\theta)\circ T(-\vec p)$.
""")
nb.code(r"""
# Espaço para os exercícios 3.1 – 3.3
""")

# =====================================================================
nb.md(r"""
## 4. ScLERP: interpolar poses

Para levar a caçamba de uma pose $X_0$ a outra $X_1$, precisamos das poses intermediárias. A **interpolação de parafuso** (ScLERP, de *screw linear interpolation*) segue o movimento de parafuso único que leva uma à outra, com giro e avanço uniformes:
$$ X(u) = X_0\circ\big(X_0^*\circ X_1\big)^u = X_0\circ\exp\!\big(u\,\log(X_0^*\circ X_1)\big),\qquad u\in[0,1]. $$
É a generalização da SLERP (interpolação esférica de quaternions) para poses.

A alternativa ingênua é interpolar **separadamente**: SLERP na atitude e reta (LERP) na posição. O problema é que o resultado **depende do ponto** escolhido como origem do corpo. Interpolar a posição do **pino** ou a do **centro do conteúdo** dá movimentos diferentes da mesma caçamba. A ScLERP não tem esse defeito:
$$ \text{ScLERP}(X_0\circ T, X_1\circ T, u) = \text{ScLERP}(X_0, X_1, u)\circ T $$
para qualquer troca de ponto $T$, porque $(T^*DT)^u = T^*D^uT$.

Vamos conferir com duas poses da caçamba: carregando à frente, e descarregando ao lado com a boca para baixo.
""")
nb.code(r"""
def slerp(q0, q1, u):
    dq = Q.mul(Q.conj(q0), q1)
    if dq[0] < 0:
        dq = -dq
    eixo, ang = Q.to_axis_angle(dq)
    return Q.mul(q0, Q.from_axis_angle(eixo, u*ang))

def separado(X0, X1, u):                     # SLERP na atitude + reta na posição
    (qa, ta), (qb, tb) = DQ.pose(X0), DQ.pose(X1)
    return DQ.de_pose(slerp(qa, qb, u), (1 - u)*ta + u*tb)

def pose_cacamba(ang):
    m_, d_ = sim.carregar(ficha=FICHA, angulos_deg=ang, cacamba_no_solo=False)
    return pose_corpo(m_, d_.qpos, "cacamba")

Xa = pose_cacamba({"giro": 0, "lanca": 15, "braco": 10, "cacamba": 10})
Xb = pose_cacamba({"giro": -90, "lanca": 35, "braco": 10, "cacamba": 130})
Tc = DQ.translacao(centro)
us = np.linspace(0, 1, 41)
caminhos = {
    "ScLERP do centro":        [DQ.sclerp(DQ.mul(Xa, Tc), DQ.mul(Xb, Tc), u) for u in us],
    "ScLERP do pino → centro": [DQ.mul(DQ.sclerp(Xa, Xb, u), Tc) for u in us],
    "separado, pelo centro":   [separado(DQ.mul(Xa, Tc), DQ.mul(Xb, Tc), u) for u in us],
    "separado, pelo pino → centro": [DQ.mul(separado(Xa, Xb, u), Tc) for u in us]}
P = {k: np.array([DQ.pose(X)[1] for X in v]) for k, v in caminhos.items()}
print("ScLERP: diferença máxima entre escolher o pino ou o centro:",
      f"{np.abs(np.array(caminhos['ScLERP do centro']) - np.array(caminhos['ScLERP do pino → centro'])).max():.1e}")
print("separado: diferença máxima entre pino e centro:",
      f"{np.linalg.norm(P['separado, pelo centro'] - P['separado, pelo pino → centro'], axis=1).max():.2f} m")

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for (k, p), est in zip(P.items(), ("-", "o", "--", ":")):
    ax[0].plot(p[:, 0], p[:, 1], est, ms=3, label=k); ax[1].plot(np.hypot(p[:, 0], p[:, 1]), p[:, 2], est, ms=3)
ax[0].set(title="centro do conteúdo, vista de cima", xlabel="x [m]", ylabel="y [m]"); ax[0].set_aspect("equal")
ax[1].set(title="distância ao eixo de giro × altura", xlabel="r [m]", ylabel="z [m]")
ax[0].legend(fontsize=7); plt.tight_layout(); plt.show()
""")
nb.md(r"""
As duas ScLERP coincidem até o arredondamento; as interpolações separadas não. Num treinador, "o caminho que a caçamba faz" não pode depender de onde o programador pôs a origem do corpo.

Isso não quer dizer que a ScLERP seja sempre o caminho que queremos. Ela é o caminho **mais simples entre duas poses**, sem saber nada da máquina: pode passar por fora do alcance do braço ou exigir uma junta além do fim de curso. Quem decide se o caminho é viável é a cinemática inversa (Seção 6).

#### Exercícios
* 🟢 **4.1** Mostre que a ScLERP de duas translações puras é uma reta, e de duas rotações em torno da origem é a SLERP.
* 🟡 **4.2** Com `DQ.parafuso(DQ.mul(DQ.conj(Xa), Xb))`, encontre o eixo do parafuso entre as duas poses. Ele passa perto de alguma junta da máquina? Por quê?
""")
nb.code(r"""
# Espaço para os exercícios 4.1 – 4.2
""")

# =====================================================================
nb.md(r"""
## 5. Planejar no referencial certo

Com o vagão andando e a máquina andando e girando, **em que referencial** a ScLERP deve ser feita?

O que importa é a caçamba **em relação ao vagão**. Por isso o plano é escrito no referencial do vagão, e a composição de dual-quaternions leva para o mundo:
$$ X_{\text{ferr}}^{\text{desejada}}(t) = X_{\text{vagão}}(t)\circ X_{\text{rel}}(t),\qquad X_{\text{rel}}(t) = \text{ScLERP}\big(X_{\text{rel}}(t_1),\, X_{\text{transporte}},\, s(t)\big). $$
* $X_{\text{rel}}(t_1) = X^*_{\text{vagão}}(t_1)\circ X_{\text{ferr}}(t_1)$: onde a caçamba está, vista do vagão, quando o plano começa;
* $X_{\text{transporte}}$: centro do conteúdo a 1,5 m acima da borda, com a boca para cima (inclinada 25°). A guinada é a da direção em que a lança vai apontar no instante $t_d$, calculada **prevendo a pose do chassi** com a exponencial da Seção 3;
* na descarga, outra ScLERP leva de $X_{\text{transporte}}$ a $X_{\text{descarga}} = X_{\text{transporte}}\circ R(\hat e_{\text{caçamba}}, 100°)$: um giro em torno do eixo da caçamba **passando pelo centro do conteúdo**. Como a ScLERP segue o parafuso, o conteúdo fica parado sobre o vagão enquanto a caçamba vira;
* $s(t)$ é um polinômio de grau 5 que começa e termina com velocidade e aceleração nulas.

Para comparar, o **plano B** faz o que um operador desatento faria: calcula onde o vagão vai estar, mas fixa o alvo **no referencial da máquina** do instante $t_1$, como se a máquina estivesse parada:
$$ X_{\text{ferr}}^{\text{desejada}}(t) = X_{\text{chassi}}(t)\circ\text{ScLERP}\big(X^*_{\text{chassi}}(t_1)\,X_{\text{ferr}}(t_1),\; X^*_{\text{chassi}}(t_1)\,X_{\text{vagão}}(t_d)\,X_{\text{transporte}},\; s(t)\big). $$
""")
nb.code(r"""
ANG0 = {"giro": 0, "lanca": 15, "braco": 10, "cacamba": 10}    # caçamba cheia, boca para cima
m0, d0 = sim.carregar(ficha=FICHA, angulos_deg=ANG0)
q_ferr0 = DQ.pose(pose_corpo(m0, d0.qpos, "cacamba"))[0]     # atitude da caçamba com a boca para cima
EIXO_CAC = m0.jnt_axis[m0.joint("cacamba").id]               # eixo da junta da caçamba (no corpo)
POS_GIRO = m0.body_pos[m0.body("giro").id]                   # eixo de giro, no chassi

def suave(u):
    u = np.clip(u, 0.0, 1.0)
    return u**3*(10 - 15*u + 6*u**2)

def vagao_em(W, t, tau):                                     # pose prevista do vagão no instante tau
    return DQ.mul(DQ.translacao([CENA["v_vagao"]*(tau - t), 0, 0]), W)

def poses_alvo(psi):
    q = Q.mul(Q.mul(Q.from_axis_angle([0, 0, 1], psi), q_ferr0), Q.from_axis_angle(EIXO_CAC, np.deg2rad(CENA["inclina"])))
    X_tr = DQ.de_pose(q, [0, 0, CENA["altura"]])                                   # no referencial do vagão
    X_de = DQ.mul(X_tr, DQ.rotacao(Q.from_axis_angle(EIXO_CAC, np.deg2rad(CENA["abre"]))))
    return X_tr, X_de

def rumo(X_ch, W):                                           # direção do eixo de giro até o vagão
    a = DQ.transformar(X_ch, POS_GIRO); b = DQ.pose(W)[1]
    return np.arctan2(b[1] - a[1], b[0] - a[0])

class PlanoVagao:
    # plano A: ScLERP no referencial do vagão
    def iniciar(self, t, X_ch, W, X_ferr):
        td = CENA["td"]
        X_ch_td = DQ.mul(X_ch, DQ.exp(0.5*(td - t)*xi_c))     # previsão das esteiras (Seção 3)
        self.tr, self.de = poses_alvo(rumo(X_ch_td, vagao_em(W, t, td)))
        self.rel0 = DQ.mul(DQ.conj(W), X_ferr)

    def alvo(self, t, X_ch, W):
        t1, td, tdes = CENA["t1"], CENA["td"], CENA["t_descarga"]
        if t < td:
            rel = DQ.sclerp(self.rel0, self.tr, suave((t - t1)/(td - t1)))
        else:
            rel = DQ.sclerp(self.tr, self.de, suave((t - td)/tdes))
        return DQ.mul(W, rel)

class PlanoMaquinaParada(PlanoVagao):
    # plano B: alvo fixo no referencial da máquina em t1 (ignora que ela anda)
    def iniciar(self, t, X_ch, W, X_ferr):
        td = CENA["td"]
        W_td = vagao_em(W, t, td)
        tr, de = poses_alvo(rumo(X_ch, W_td))
        self.tr, self.de = [DQ.mul(DQ.conj(X_ch), DQ.mul(W_td, X)) for X in (tr, de)]
        self.rel0 = DQ.mul(DQ.conj(X_ch), X_ferr)

    def alvo(self, t, X_ch, W):
        return DQ.mul(X_ch, PlanoVagao.alvo(self, t, X_ch, DQ.UM))
""")

# =====================================================================
nb.md(r"""
## 6. Quatro juntas para seis graus de liberdade

O plano pede uma **pose** (6 números), mas o implemento tem só **4 juntas**: giro, lança, braço e caçamba. A caçamba pode ir a qualquer ponto do alcance e escolher a sua **arfagem**, mas não a **guinada** nem a **rolagem**: a guinada é a do giro, e a rolagem é a do chassi.

A cinemática inversa resolve isso em duas etapas:
1. **descarta a guinada do alvo**: gira $X^{\text{desejada}}$ em torno da vertical que passa pela ferramenta, até a guinada coincidir com a atual. O eixo da caçamba (o seu $\hat y$ local) define a guinada, porque fica na horizontal em qualquer pose;
2. **mínimos quadrados ponderados** no erro de pose $\hat e = 2\log(X^*_{\text{atual}}\circ X^{\text{desejada}})$, um vetor de 6 números (giro e deslocamento, nos eixos da ferramenta), com o método de Gauss-Newton:
$$ \Delta\boldsymbol\theta = -\big(J^TWJ + \lambda I\big)^{-1}J^TW\,\hat e,\qquad J = \frac{\partial\hat e}{\partial\boldsymbol\theta}. $$
Os pesos $W$ valem 1 na posição, 2 na arfagem e 0,1 na rolagem e na guinada. As juntas ficam dentro das faixas dos cilindros (Notebook 2).

As juntas calculadas viram referências para os servos hidráulicos (`DC.ServoJuntas`): o ângulo do giro e os comprimentos dos cilindros, que saem da tabela $L(\theta)$ do Notebook 2. As referências respeitam as velocidades máximas das bombas.
""")
nb.code(r"""
PESOS = np.r_[0.1, 2.0, 0.1, 1.0, 1.0, 1.0]**2

def guinada(q):
    a = Q.rotate(q, EIXO_CAC)
    return np.arctan2(-a[0], a[1])

def sem_guinada(X_des, X_atual):
    (qd, td), (qa, _) = DQ.pose(X_des), DQ.pose(X_atual)
    return DQ.de_pose(Q.mul(Q.from_axis_angle([0, 0, 1], guinada(qa) - guinada(qd)), qd), td)

def cinematica_inversa(m, qpos, ang, X_des, adr, faixas, iteracoes=4):
    qp = qpos.copy()
    def erro(a):
        qp[adr] = a
        X = pose_corpo(m, qp, "cacamba", centro)
        return DQ.erro(X, sem_guinada(X_des, X))
    for _ in range(iteracoes):
        e = erro(ang)
        J = np.column_stack([(erro(ang + 1e-6*u) - e)/1e-6 for u in np.eye(4)])
        H = J.T @ (PESOS[:, None]*J) + 1e-4*np.eye(4)
        ang = np.clip(ang - np.linalg.solve(H, J.T @ (PESOS*e)), faixas[:, 0], faixas[:, 1])
    return ang, erro(ang)
""")

# =====================================================================
nb.md(r"""
## 7. A simulação completa

Agora tudo junto no MuJoCo, com a dinâmica da EC200D (Notebook 2):
* **esteiras** (`DC.Esteiras`): seguem a pose de referência $X_{\text{ref}}\leftarrow X_{\text{ref}}\circ\exp(\tfrac12\hat\xi_c\Delta t)$ com uma mola-amortecedor rígida, limitada pela aderência $\mu N$ e pela resistência ao giro da esteira, $\mu N L/4$. Acima disso a esteira patina. É um modelo simplificado: não há motores de translação nem rodas dentadas;
* **vagão** (`DC.Vagao`): vagonete aberto de 4,5 m × 2,6 m sobre trilhos, com velocidade imposta;
* **pedras**: 6 cubos de granito de 22 cm (28 kg cada) na caçamba;
* **controle**: a cada 20 ms o plano dá a pose desejada, a cinemática inversa dá as juntas e os servos seguem.

O plano começa em $t_1 = 1$ s. A descarga começa em $t_d = 11$ s e dura 5,5 s. Cada simulação leva perto de um minuto.
""")
nb.code(r"""
ATIVAS = DC.ATIVAS

def montar_cena():
    m0, d0 = sim.carregar(ficha=FICHA, angulos_deg=ANG0)
    c0 = DQ.transformar(pose_corpo(m0, d0.qpos, "cacamba", centro), np.zeros(3))
    desloc = [(-0.15, -0.2, 0.5), (0.15, -0.2, 0.5), (-0.15, 0.2, 0.5), (0.15, 0.2, 0.5), (0, 0, 0.85), (0, -0.25, 0.85)]
    pedras = DC.pedras_mjcf([c0 + np.array(p) for p in desloc])
    x0 = CENA["x_descarga"] - CENA["v_vagao"]*CENA["td"]
    vag = DC.vagao_mjcf(x0, CENA["y_vagao"], comprimento=CENA["comprimento_vagao"])
    # atrito baixo entre esteira e solo: quem segura a máquina é o modelo das esteiras
    m, d = sim.carregar(mu=0.05, ficha=FICHA, angulos_deg=ANG0, objetos=pedras + vag)
    return m, d, [m.body(f"pedra{i}").id for i in range(len(desloc))]

def simular(plano, video=False, dt_controle=0.02):
    m, d, ids = montar_cena()
    esteiras, vagao, servo = DC.Esteiras(m, d), DC.Vagao(m, d, CENA["v_vagao"]), DC.ServoJuntas(m, d, f)
    adr = [m.jnt_qposadr[m.joint(n).id] for n in ATIVAS]
    faixas = np.array([[-np.pi, np.pi]] + [servo.faixas[c] for c in ATIVAS[1:]]) + np.deg2rad([2, -2])
    ang = d.qpos[adr].copy(); ang_ant = ang.copy()
    n_sub = int(round(dt_controle/m.opt.timestep))
    r = None
    if video:
        r = sim.Renderizador(m, 640, 400)
        r.cam.lookat[:] = [3.0, -4.5, 1.5]
    H = {k: [] for k in ("t", "chassi", "vagao", "ferr", "ferr_des", "ang", "ang_des", "erro")}
    quadros, iniciou = [], False
    while d.time < CENA["T"]:
        t = d.time
        esteiras.v, esteiras.omega = (CENA["v"], CENA["omega"]) if t >= 0.3 else (0.0, 0.0)
        W, X_ch = vagao.pose(), esteiras.pose()
        X_ferr = pose_corpo(m, d.qpos, "cacamba", centro)
        if not iniciou and t >= CENA["t1"]:
            plano.iniciar(t, X_ch, W, X_ferr); iniciou = True
        if iniciou:
            X_des = plano.alvo(t, X_ch, W)
            ang, e = cinematica_inversa(m, d.qpos, ang, X_des, adr, faixas)
        else:
            X_des, e = X_ferr, np.zeros(6)
        ang_ponto = (ang - ang_ant)/dt_controle; ang_ant = ang.copy()
        for _ in range(n_sub):
            servo.aplicar(ang, ang_ponto, m.opt.timestep)
            esteiras.aplicar(); vagao.aplicar()
            mujoco.mj_step(m, d)
        q_ch, t_ch = DQ.pose(esteiras.pose())
        H["t"].append(t); H["chassi"].append([*t_ch[:2], np.arctan2(*Q.rotate(q_ch, [1, 0, 0])[1::-1])])
        H["vagao"].append(DQ.pose(W)[1]); H["erro"].append(e)
        H["ferr"].append(DQ.transformar(pose_corpo(m, d.qpos, "cacamba", centro), np.zeros(3)))
        H["ferr_des"].append(DQ.transformar(X_des, np.zeros(3)))
        H["ang"].append(d.qpos[adr].copy()); H["ang_des"].append(ang.copy())
        if r is not None and len(quadros) < d.time*15:
            quadros.append(r.quadro(d, seguir=None, azimute=120, distancia=19, elevacao=-22))
    H = {k: np.array(v) for k, v in H.items()}
    qv, tv = DQ.pose(vagao.pose())
    H["pedras_vagao"] = np.array([Q.rotate_inv(qv, d.xpos[i] - tv) for i in ids])
    H["pedras"] = d.xpos[ids].copy()
    H["saturacao"] = servo.saturados/servo.passos
    H["patinou"] = esteiras.patinou*m.opt.timestep
    return H, quadros

def dentro_do_vagao(H):
    p = H["pedras_vagao"]               # referencial do vagão: origem no centro da borda
    return int(((np.abs(p[:, 0]) < CENA["comprimento_vagao"]/2) & (np.abs(p[:, 1]) < 1.3)
                & (p[:, 2] < 0) & (p[:, 2] > -1.05)).sum())

t0 = time.time()
HA, quadros = simular(PlanoVagao(), video=True)
print(f"plano A (referencial do vagão): {dentro_do_vagao(HA)} de 6 pedras no vagão   ({time.time() - t0:.0f} s)")
media.show_video(quadros, fps=15)
""")
nb.md(r"""
### O que aconteceu, quadro a quadro

Os gráficos mostram a vista de cima (chassi, vagão, caçamba) e as juntas desejadas × reais.
""")
nb.code(r"""
fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
pred = np.array([DQ.pose(DQ.exp(0.5*max(t - 0.3, 0)*xi_c))[1] for t in HA["t"]])
ax[0].plot(pred[:, 0], pred[:, 1], "k:", label="chassi previsto (exp)")
ax[0].plot(HA["chassi"][:, 0], HA["chassi"][:, 1], "k", label="chassi simulado")
ax[0].plot(HA["vagao"][:, 0], HA["vagao"][:, 1], "C0", lw=3, alpha=0.5, label="centro do vagão")
ax[0].plot(HA["ferr_des"][:, 0], HA["ferr_des"][:, 1], "C1--", label="conteúdo: desejado")
ax[0].plot(HA["ferr"][:, 0], HA["ferr"][:, 1], "C1", label="conteúdo: simulado")
ax[0].plot(HA["pedras"][:, 0], HA["pedras"][:, 1], "s", c="0.4", label="pedras no fim")
ax[0].set_aspect("equal"); ax[0].legend(fontsize=7); ax[0].set(xlabel="x [m]", ylabel="y [m]", title="vista de cima")
for i, (nome, c) in enumerate(zip(ATIVAS, ("C0", "C1", "C2", "C3"))):
    ax[1].plot(HA["t"], np.rad2deg(HA["ang_des"][:, i]), "--", c=c)
    ax[1].plot(HA["t"], np.rad2deg(HA["ang"][:, i]), c=c, label=nome)
ax[1].axvline(CENA["t1"], c="k", lw=0.5); ax[1].axvline(CENA["td"], c="k", lw=0.5)
ax[1].set(xlabel="t [s]", ylabel="ângulo [°]", title="juntas: desejado (--) × simulado"); ax[1].legend(fontsize=8)
plt.tight_layout(); plt.show()

err = np.linalg.norm(HA["ferr"] - HA["ferr_des"], axis=1)
fases = {"aproximação": (CENA["t1"], CENA["td"]), "descarga": (CENA["td"], CENA["td"] + CENA["t_descarga"]),
         "depois": (CENA["td"] + CENA["t_descarga"], CENA["T"])}
for nome, (a, b) in fases.items():
    s = (HA["t"] >= a) & (HA["t"] < b)
    print(f"{nome:12s} erro de posição do conteúdo: mediana {np.median(err[s]):.2f} m, máximo {err[s].max():.2f} m; "
          f"erro de arfagem máx. {np.rad2deg(np.abs(HA['erro'][s, 1]).max()):.1f}°")
print("fração do tempo com a referência no limite de velocidade:", dict(zip(ATIVAS, HA["saturacao"].round(2))))
print(f"tempo com a esteira patinando: {HA['patinou']:.2f} s")
""")
nb.md(r"""
**Leitura dos resultados:**
* o chassi simulado segue a trajetória prevista pela exponencial. As esteiras seguram a reação do giro: o torque máximo de giro (69 kN·m) fica abaixo da resistência ao giro da esteira, $\mu N L/4 \approx 125$ kN·m;
* no mundo, o caminho do conteúdo faz uma volta larga e passa além da linha do vagão antes de alcançá-lo. A ScLERP é o parafuso mais simples **no referencial do vagão**: visto de lá, a caçamba começa 12 m à frente e vai até ele. Visto do chão, esse caminho se soma ao movimento do vagão;
* na aproximação, o conteúdo fica a uns 15 cm do alvo. É o atraso dos servos, que seguem uma referência sempre em movimento. Na descarga, a caçamba chega ao fim de curso e o erro sobe;
* depois da descarga, a máquina continua andando na direção do vagão. O braço se dobra até o limite e o erro cresce. Uma máquina real pararia aqui.

Agora o **plano B**, com o alvo fixo no referencial da máquina:
""")
nb.code(r"""
t0 = time.time()
HB, _ = simular(PlanoMaquinaParada())
print(f"plano B (máquina 'parada'): {dentro_do_vagao(HB)} de 6 pedras no vagão   ({time.time() - t0:.0f} s)")
fim = HB["t"] >= CENA["td"]
falta = np.linalg.norm(HB["ferr_des"][fim][0, :2] - HB["vagao"][fim][0, :2])
print(f"no início da descarga, o alvo do plano B estava a {falta:.2f} m do centro do vagão")
for nome, H in (("A", HA), ("B", HB)):
    print(f"plano {nome}: pedras a {np.abs(H['pedras_vagao'][:, 0]).round(1)} m do centro do vagão, ao longo dele")

plt.figure(figsize=(6.5, 4.6))
plt.plot(HB["vagao"][:, 0], HB["vagao"][:, 1], "C0", lw=3, alpha=0.5, label="centro do vagão")
plt.plot(HB["ferr"][:, 0], HB["ferr"][:, 1], "C3", label="conteúdo (plano B)")
plt.plot(HA["ferr"][:, 0], HA["ferr"][:, 1], "C1", alpha=0.6, label="conteúdo (plano A)")
plt.plot(HB["pedras"][:, 0], HB["pedras"][:, 1], "s", c="C3", label="pedras (plano B)")
plt.plot(HB["chassi"][:, 0], HB["chassi"][:, 1], "k", label="chassi")
plt.gca().set_aspect("equal"); plt.legend(fontsize=7); plt.xlabel("x [m]"); plt.ylabel("y [m]")
plt.title("O referencial errado"); plt.show()
""")
nb.md(r"""
O plano B acerta onde o vagão vai estar, mas esquece que a máquina também se move: entre $t_1$ e $t_d$ ela anda 4 m e gira 29°, e o alvo, preso ao chassi, vai junto. Na composição $X_{\text{chassi}}(t)\circ X_{\text{rel}}$, o primeiro fator muda e o segundo não acompanha.

Por que então ele erra **só** uns 80 cm? A resposta está no eixo do parafuso das esteiras (Seção 3). O deslocamento do chassi entre $t_1$ e $t_d$, visto do mundo, é $D = X_{\text{chassi}}(t_d)\circ X^*_{\text{chassi}}(t_1)$: um giro em torno da reta vertical pelo centro da curva. Um ponto preso ao chassi a uma distância $r$ desse eixo anda $2r\sin(\theta/2)$. E o vagão passa perto do centro da curva:
""")
nb.code(r"""
X1 = DQ.exp(0.5*(CENA["t1"] - 0.3)*xi_c)                  # chassi previsto (as esteiras partem em 0,3 s)
X2 = DQ.exp(0.5*(CENA["td"] - 0.3)*xi_c)
th, dd, n_, p_ = DQ.parafuso(DQ.mul(X2, DQ.conj(X1)))     # deslocamento visto do mundo
alvo = HB["vagao"][fim][0]
r = np.linalg.norm(alvo[:2] - p_[:2])
print(f"o chassi gira {np.rad2deg(th):.1f}° em torno da vertical por ({p_[0]:.1f}; {p_[1]:.1f}) m")
print(f"o centro do vagão em t_d fica a {r:.1f} m desse eixo -> um ponto preso ao chassi ali anda "
      f"2 r sen(θ/2) = {2*r*np.sin(th/2):.2f} m")
""")
nb.md(r"""
Foi sorte: a curva para a direita põe o eixo do parafuso perto do vagão. Em linha reta o eixo vai para o infinito, o deslocamento vira uma translação pura de 4 m, e o plano B erra feio (exercício 7.2).

#### Exercícios
* 🟢 **7.1** Mude `CENA["v_vagao"]` para 1,2 m/s e rode de novo o plano A. Até que velocidade do vagão as pedras ainda caem dentro?
* 🟢 **7.2** Faça a máquina andar em linha reta (`CENA["omega"] = 0` e `xi_c[2] = 0`) e rode os planos A e B. Onde caem as pedras do plano B? Onde fica agora o eixo do parafuso?
* 🟡 **7.3** **Plano C:** sem medir o vagão durante o movimento. Escreva um plano no referencial da máquina que use a **previsão** das duas poses: $X_{\text{chassi}}(t) = X_{\text{chassi}}(t_1)\circ\exp(\tfrac12(t - t_1)\hat\xi_c)$ e $X_{\text{vagão}}(t) = T\big(v_v(t - t_1)\hat x\big)\circ X_{\text{vagão}}(t_1)$. Ele é tão bom quanto o plano A? O que acontece se as esteiras patinarem?
* 🟡 **7.4** Troque a ScLERP do plano A pela interpolação separada da Seção 4, feita (a) no centro do conteúdo e (b) no pino. Quantas pedras caem no vagão em cada caso? Por quê?
* 🟡 **7.5** Faça a ScLERP da aproximação no referencial do **chassi** (prevendo as duas poses em $t_d$ como no plano C) e compare o caminho do conteúdo no mundo com o do plano A. Qual exige menos do giro?
* 🔴 **7.6** O controle usa só a **posição** desejada a cada 20 ms. Derive $\dot X_{\text{desejada}}$ do plano (regra do produto em $X_{\text{vagão}}\circ X_{\text{rel}}$, com $\tfrac{d}{du}X_0(X_0^*X_1)^u = X_0(X_0^*X_1)^u\log(X_0^*X_1)$) e use a velocidade como alimentação direta na cinemática inversa diferencial. O erro da aproximação cai?
""")
nb.code(r"""
# Espaço para os exercícios 7.1 – 7.6
""")

# =====================================================================
nb.md(r"""
## 8. Por que isto não se faz na máquina real

O controlador automático deu conta: com o vagão medido e o plano no referencial certo, as pedras caem dentro. Mesmo assim, nenhum procedimento de operação manda fazer isso. Os motivos:

1. **Estabilidade.** Com a máquina andando, a margem de tombamento já é menor (solavancos, desníveis), e o implemento estendido de lado soma momento. A tabela de capacidade de elevação (Notebook 2) vale com a máquina **parada** em terreno firme e plano.
2. **Hidráulica.** Na máquina real, os motores de translação e os cilindros dividem a vazão das mesmas bombas. Andar e mexer o implemento ao mesmo tempo deixa os dois mais lentos e menos previsíveis. O modelo "servo" usado aqui ignora isso (o Notebook 3 trata a divisão de vazão).
3. **O operador.** Coordenar quatro alavancas, dois pedais e dois alvos em movimento passa da capacidade de atenção de qualquer pessoa, e o vagão tem gente por perto.
4. **Os limites do nosso modelo.** As esteiras são uma mola rígida com patinagem, não motores e sapatas. A lança e o braço não têm contato com o solo nem com o vagão; só a casca da caçamba e as pedras têm.

🚜 **No treinador (Notebook 6):** translação com o implemento em movimento é um erro de procedimento, registrado e penalizado, mesmo quando a tarefa dá certo.

#### Exercício
* 🔴 **8.1** Escreva uma regra para o treinador que detecte "andar operando": a partir do histórico (`HA["chassi"]`, `HA["ang"]`), sinalize os trechos em que a velocidade do chassi passa de 0,1 m/s **e** alguma junta do implemento se move mais de 5°/s. Quantos segundos o plano A acumula?
""")
nb.code(r"""
# Espaço para o exercício 8.1
""")

# =====================================================================
nb.md(r"""
## 9. Resumo

| Conceito | Fórmula | Uso neste notebook |
|---|---|---|
| número dual | $f(a + \varepsilon b) = f(a) + \varepsilon\, b f'(a)$ | base da álgebra; diferenciação automática |
| pose | $X = q + \varepsilon\tfrac12\vec t\circ q$ | chassi, giro, lança, braço, caçamba, vagão |
| composição | $X_{02} = X_{01}\circ X_{12}$ | cadeia da escavadeira; plano no referencial do vagão |
| parafuso (Chasles) | $X = \exp\big(\tfrac12(\theta\hat n + \varepsilon(\theta\vec m + d\hat n))\big)$ | curva das esteiras, eixo pelo centro da curva |
| cinemática | $\dot X = \tfrac12 X\hat\xi$ | previsão do chassi: $X(t) = X(0)\exp(\tfrac12 t\hat\xi)$ |
| ScLERP | $X(u) = X_0(X_0^*X_1)^u$ | aproximação e descarga, independente do ponto escolhido |
| erro de pose | $\hat e = 2\log(X^*_{\text{atual}}X_{\text{desejada}})$ | cinemática inversa ponderada (4 juntas, 6 GDL) |

**Quando vale a pena trocar o par $(q,\vec t)$ por dual-quaternions?** Quando há vários referenciais em movimento compostos entre si, interpolação de poses e erros de pose num só objeto, como aqui. Para integrar a dinâmica de uma cadeia com juntas de rotação (Notebook 2), o par continua mais simples e mais barato.

---
*Referências:* W. K. Clifford, *Preliminary sketch of biquaternions*, Proc. London Math. Soc. (1873) · K. Daniilidis, *Hand-eye calibration using dual quaternions*, IJRR 18(3), 1999 · L. Kavan, S. Collins, C. O'Sullivan, J. Žára, *Dual quaternions for rigid transformation blending*, relatório TCD-CS-2006-46, Trinity College Dublin (2006) · B. V. Adorno, *Robot kinematic modeling and control based on dual quaternion algebra*, HAL 01646624 (2017) · B. Graf, *Quaternions and Dynamics*, arXiv:0811.2889 (2007) · prospecto da Volvo EC200D.
""")

if __name__ == "__main__":
    import pathlib
    raiz = pathlib.Path(__file__).resolve().parent.parent
    nb.salvar(raiz / "colab" / "07_descarga_dq.ipynb", "colab")
    nb.salvar(raiz / "local" / "07_descarga_dq.ipynb", "local")
    print("gerados: colab/07_descarga_dq.ipynb, local/07_descarga_dq.ipynb")
