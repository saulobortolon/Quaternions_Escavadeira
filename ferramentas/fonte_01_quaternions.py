"""Fonte do Notebook 1 — Quaternions e dinâmica de rotação (base: Graf, 2007)."""
from notebook_util import Notebook, setup_colab, SETUP_LOCAL

nb = Notebook("01 — Quaternions")

# =====================================================================
nb.md(r"""
# Notebook 1 — Quaternions e dinâmica de rotação
### Escavadeira hidráulica como aplicação real da teoria

**Série *Quaternions_Escavadeira*:** treinador virtual de operação de escavadeiras.

| # | Notebook | Pergunta central |
|---|---|---|
| **1** | **Quaternions e dinâmica de rotação** | Como descrever e integrar rotações 3D sem singularidades? |
| 2 | Modelo multicorpo e parametrização realista | Que forças o braço exige, e quanto a máquina levanta antes de tombar? |
| 3 | Hidráulica e não linearidades | Como o óleo, as válvulas e as folgas mudam o movimento? |
| 4 | Objetos discretos | Como pegar, levantar e soltar toras e pedras? |
| 5 | Escavação em argila e areia | Como cortar o solo, encher a caçamba e carregar o caminhão? |
| 6 | Treinador virtual | Como avaliar a operação de um aluno-operador? |
| 7 | Dual-quaternions: descarga em movimento | Como coordenar três referenciais que se movem ao mesmo tempo? |

**Referência principal deste notebook:** B. Graf, *Quaternions and Dynamics*, EPFL, 2007 (arXiv:0811.2889).
As equações são citadas com a numeração do artigo, por exemplo **(G-8)** para a equação (8) de Graf.

---
#### Como usar em grupo
Os grupos misturam colegas que já viram dinâmica de corpo rígido com colegas que ainda não viram. Por isso o notebook usa três marcações:

* 🔰 **Nivelamento**: revisão curta de um pré-requisito. Quem já domina o assunto explica para o grupo.
* Exercícios graduados: 🟢 básico · 🟡 intermediário · 🔴 avançado.
* 🚜 **Na escavadeira**: onde o conceito aparece na máquina real.
""")

nb.md("## 0. Preparação do ambiente")
nb.code(setup_colab(), so="colab")
nb.code(SETUP_LOCAL, so="local")
nb.code(r"""
import numpy as np
import matplotlib.pyplot as plt
from escavadeira import sim            # primeiro: escolhe o backend gráfico do MuJoCo
from escavadeira import quaternion as Q
import mujoco
import mediapy as media
np.set_printoptions(precision=4, suppress=True)
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
print("MuJoCo", mujoco.__version__)
""")

# =====================================================================
nb.md(r"""
## 1. Por que quaternions numa escavadeira?

Entre 2009 e 2015, a Coreia registrou 632 mortes em acidentes com máquinas de construção. As escavadeiras causaram 121 delas, a maior parcela entre os tipos de máquina, e uma das causas citadas é o **tombamento em terreno instável** (Lee et al., *Sensors* 19, 4853, 2019). Um treinador virtual precisa reproduzir esse evento com fidelidade.

Quando a máquina tomba, o chassi deixa de estar preso ao solo: vira um **corpo rígido livre em 3D**, que pode girar 90° ou mais.

* Com **ângulos de Euler**, essa rotação passa por uma **singularidade** (*gimbal lock*). As equações de velocidade divergem, e o integrador numérico falha exatamente no instante que mais importa.
* Com **quaternions**, a atitude é descrita por 4 números com uma única restrição, $|q| = 1$. **Não há singularidade.**

Os quaternions também aparecem em outros pontos da máquina:
* Cada **IMU** (sensor inercial) instalada nos elos da escavadeira entrega a atitude como quaternion.
* O **MuJoCo**, o motor de física que usamos, guarda a orientação de todos os corpos como quaternion `[w, x, y, z]`.

Vamos ver primeiro o problema e depois a teoria. Abaixo, uma Volvo EC200D (20 t) parada de frente para um declive de 30°, com a lança erguida morro abaixo e 5 t penduradas na caçamba. A máquina é a mesma de todos os notebooks: geometria, massas e cilindros vêm da ficha `modelos/fichas/volvo_ec200d.json` (Notebook 2). A simulação leva alguns segundos.
""")
nb.code(r"""
FICHA = "volvo_ec200d"

def simular(rampa=30, carga=5000, T=3.5, video=True):
    qr = sim.quat_rampa(rampa, "frontal")                  # morro abaixo = +x (frente do chassi)
    m, d = sim.carregar(rampa, "frontal", carga=carga, ficha=FICHA,
                        angulos_deg={"giro": 0, "lanca": 40, "braco": 0, "cacamba": 60})
    r = sim.Renderizador(m, 480, 360) if video else None
    t, qc, quadros = [], [], []
    while d.time < T:
        mujoco.mj_step(m, d)
        t.append(d.time); qc.append(d.qpos[3:7].copy())     # quaternion do chassi
        if video and len(quadros) < d.time*20:
            quadros.append(r.quadro(d, azimute=60, distancia=22))
    return np.array(t), np.array(qc), quadros, qr

t_tomb, q_tomb, quadros, q_rampa = simular()
media.show_video(quadros, fps=20)
""")
nb.md(r"""
O MuJoCo integrou o quaternion do chassi, `d.qpos[3:7]`, sem nenhum problema. Agora vamos converter essa mesma trajetória para **ângulos de Euler**, a forma "intuitiva" de rolagem, arfagem e guinada, e comparar com a inclinação calculada pelo quaternion relativo $q_{rel} = \bar q_{rampa} \circ q_{chassi}$.
""")
nb.code(r"""
euler = np.rad2deg([Q.to_euler_zyx(q) for q in q_tomb])
incl = np.rad2deg([Q.angle_between(q_rampa, q) for q in q_tomb])

fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
ax[0].plot(t_tomb, euler, label=["guinada ψ", "arfagem θ", "rolagem φ"])
ax[0].set(title="Ângulos de Euler do chassi", xlabel="t [s]", ylabel="[°]"); ax[0].legend()
ax[1].plot(t_tomb, incl, "k")
ax[1].set(title="Inclinação relativa ao terreno (via quaternion)", xlabel="t [s]", ylabel="[°]")
plt.tight_layout(); plt.show()
""")
nb.md(r"""
**Observe:** quando a arfagem $\theta$ passa por 90°, a guinada e a rolagem **saltam** 180° de uma vez, mas a inclinação calculada pelo quaternion varia de forma suave. Os saltos não são físicos: são um defeito da parametrização. Em Euler, a mesma atitude tem várias representações, e em $\theta = \pm 90°$ ela fica singular. Um tombamento **para a frente** passa exatamente por esse ponto.

> ⚠️ **Limite do modelo.** Só as esteiras e a casca da caçamba tocam o solo; a lança e o braço não têm geometria de contato. Por isso a simulação para em 3,5 s, logo depois de a máquina passar da vertical apoiada na caçamba: dali em diante a lança atravessaria o terreno.

Ao fim deste notebook você vai saber **por que** isso acontece e como o MuJoCo integra o quaternion. As equações são exatamente as de Graf, eq. (29).
""")

# =====================================================================
nb.md(r"""
## 2. Álgebra dos quaternions (Graf §1.1–1.3)

> 🔰 **Nivelamento: números complexos.** Um número complexo $z = a + bi$ com $|z| = 1$ representa uma rotação **no plano**: multiplicar por $e^{i\varphi}$ gira de $\varphi$. Os quaternions generalizam essa ideia para **3D**, mas precisam de *três* unidades imaginárias.

Toda a álgebra sai de uma única regra:
$$ i^2 = j^2 = k^2 = ijk = -1 \qquad \text{(G-1)}$$
Multiplicando (G-1) pela esquerda e pela direita, obtemos
$$ ij = k,\; jk = i,\; ki = j, \qquad ji = -k,\; kj = -i,\; ik = -j \qquad \text{(G-2)}$$
Portanto o produto **não é comutativo**. Escrevendo $q = (q_0, \vec q)$, com parte real $q_0$ e parte vetorial $\vec q$, o produto de Hamilton fica
$$ q \circ p = \big(q_0 p_0 - \vec q\cdot\vec p,\;\; q_0\vec p + p_0\vec q + \vec q\times\vec p\big) \qquad \text{(G-3)}$$
O termo $\vec q \times \vec p$ é a origem da não comutatividade.
""")
nb.code(r"""
i, j, k = np.eye(4)[1], np.eye(4)[2], np.eye(4)[3]
print("i∘j =", Q.mul(i, j), "  (= k)")
print("j∘i =", Q.mul(j, i), "  (= −k)")
print("i∘j∘k =", Q.mul(Q.mul(i, j), k), "  (= −1)")

rng = np.random.default_rng(42)
q, p = rng.normal(size=4), rng.normal(size=4)
print("\n|q∘p| =", Q.norm(Q.mul(q, p)), "   |q|·|p| =", Q.norm(q)*Q.norm(p), "   (G-7)")
print("q∘q̄ =", Q.mul(q, Q.conj(q)), "  = (|q|², 0⃗)  (G-4)")
""")
nb.md(r"""
#### Exercícios
* 🟢 **1.1** Verifique numericamente que $\overline{q\circ p} = \bar p \circ \bar q$ (G-6). Note que a ordem se inverte, como na transposta de um produto de matrizes.
* 🟢 **1.2** Escreva sua própria função `mul_componentes(q, p)` expandindo $(q_0+q_1i+q_2j+q_3k)(p_0+p_1i+p_2j+p_3k)$ termo a termo, como Graf faz na p. 4, e compare com `Q.mul`.
* 🟡 **1.3** Mostre que o produto pode ser escrito como $q\circ p = [Q_L(q)]\,\mathbf p$, com $Q_L(q)$ uma matriz $4\times4$. Implemente $Q_L$ e verifique. *(Essa forma matricial reaparece nas matrizes $E$ e $G$ da Seção 5.)*
""")
nb.code(r"""
# Espaço para os exercícios 1.1 – 1.3
""")

# =====================================================================
nb.md(r"""
## 3. Quaternions e rotações espaciais (Graf §1.4)

Coloque um vetor $\vec x$ na parte imaginária de um quaternion, $x = (0, \vec x)$. Para um quaternion **unitário**
$$ q = \Big(\cos\tfrac{\varphi}{2},\; \sin\tfrac{\varphi}{2}\,\hat n\Big), $$
Graf mostra (p. 5) que
$$ x = q\circ x'\circ\bar q \quad\Longleftrightarrow\quad x' = \bar q\circ x\circ q \qquad \text{(G-8)}$$
é a **rotação de $\varphi$ em torno de $\hat n$**: o vetor $\vec x'$, fixo no corpo, aparece como $\vec x$ no referencial fixo. Expandindo, obtém-se a fórmula de Rodrigues:
$$ \vec x = (1-\cos\varphi)(\hat n\cdot\vec x')\,\hat n + \cos\varphi\,\vec x' + \sin\varphi\,(\hat n\times\vec x') $$

> ⚠️ **Convenções.** Neste curso, no artigo de Graf e no MuJoCo, o quaternion é escrito $[w, x, y, z]$ (parte real primeiro) e $q\circ x'\circ\bar q$ leva do **corpo** para o **mundo**. Algumas bibliotecas, como `scipy` e ROS, escrevem $[x, y, z, w]$. Confira sempre antes de trocar dados entre programas.
""")
nb.code(r"""
n, phi = np.array([1.0, 2.0, 2.0])/3, np.deg2rad(70)
q = Q.from_axis_angle(n, phi)
x_corpo = np.array([5.7, 0, 0])            # ponta da lança no referencial do corpo

rodrigues = (1-np.cos(phi))*(n @ x_corpo)*n + np.cos(phi)*x_corpo + np.sin(phi)*np.cross(n, x_corpo)
print("q∘x'∘q̄ :", Q.rotate(q, x_corpo))
print("Rodrigues:", rodrigues)
print("−q gira igual:", Q.rotate(-q, x_corpo), " → q e −q são a MESMA rotação (cobertura dupla)")
""")
nb.md(r"""
### 🚜 Interativo: girando a escavadeira com um quaternion

Escolha um eixo e um ângulo; o quaternion resultante é aplicado ao chassi no MuJoCo. Compare o quaternion, a matriz de rotação $R = EG^T$ (G-19) e os ângulos de Euler.
""")
nb.code(r"""
import ipywidgets as W

m_vis, d_vis = sim.carregar(ficha=FICHA, angulos_deg={"lanca": 20, "braco": 30, "cacamba": 60})
r_vis = sim.Renderizador(m_vis, 560, 380)

def mostrar_atitude(q, titulo=""):
    d_vis.qpos[3:7] = Q.normalize(q)
    d_vis.qpos[0:3] = [0, 0, 3.0]                # suspensa no ar, só cinemática
    mujoco.mj_forward(m_vis, d_vis)
    media.show_image(r_vis.quadro(d_vis, azimute=35, distancia=20, elevacao=-15), title=titulo)

def girar(eixo_x=0.0, eixo_y=0.0, eixo_z=1.0, angulo=45):
    eixo = np.array([eixo_x, eixo_y, eixo_z])
    if np.linalg.norm(eixo) < 1e-9:
        print("Escolha um eixo não nulo."); return
    q = Q.from_axis_angle(eixo, np.deg2rad(angulo))
    psi, th, ph = np.rad2deg(Q.to_euler_zyx(q))
    print(f"q = {np.round(q, 4)}\nR =\n{np.round(Q.to_matrix(q), 3)}")
    print(f"Euler ZYX: ψ={psi:.1f}°, θ={th:.1f}°, φ={ph:.1f}°")
    mostrar_atitude(q)

W.interact(girar, eixo_x=(-1.0, 1.0, 0.1), eixo_y=(-1.0, 1.0, 0.1), eixo_z=(-1.0, 1.0, 0.1),
           angulo=(-180, 180, 5));
""")
nb.md(r"""
#### Exercícios
* 🟢 **2.1** Gire 90° em torno de $z$ e depois 90° em torno de $x$ (do corpo) e compare com a ordem inversa. Use `Q.mul` e `mostrar_atitude`. As posições finais são iguais? Por quê?
* 🟡 **2.2** Prove, a partir de (G-3), que a parte real de $q\circ x\circ\bar q$ é nula quando $x$ é puro (Graf, p. 5).
* 🔴 **2.3** Implemente a conversão $R \to q$ e compare com `Q.from_matrix`. Por que o método de Shepperd escolhe o maior entre $\mathrm{tr}R, R_{11}, R_{22}, R_{33}$?
""")
nb.code(r"""
# Espaço para os exercícios 2.1 – 2.3
""")

# =====================================================================
nb.md(r"""
## 4. Ângulos de Euler e o *gimbal lock* (Graf, Ap. C)

Com a convenção ZYX (guinada $\psi$, arfagem $\theta$, rolagem $\varphi$), temos $R = R_z(\psi)R_y(\theta)R_x(\varphi)$ e, em quaternions, $q = q_\psi\circ q_\theta\circ q_\varphi$.

Graf alerta que o resultado **depende da ordem e da convenção** escolhidas. O problema mais sério, porém, aparece em $\theta = \pm 90°$. Nessa posição, os eixos de $\psi$ e de $\varphi$ **coincidem**: perde-se um grau de liberdade, e a relação entre $(\dot\psi, \dot\theta, \dot\varphi)$ e $\vec\omega$ deixa de ser inversível.

Experimente: com a arfagem em 90°, mova a guinada e depois a rolagem.
""")
nb.code(r"""
def euler(guinada=0, arfagem=90, rolagem=0):
    q = Q.from_euler_zyx(*np.deg2rad([guinada, arfagem, rolagem]))
    print("q =", np.round(q, 4))
    mostrar_atitude(q)

W.interact(euler, guinada=(-180, 180, 5), arfagem=(-90, 90, 5), rolagem=(-180, 180, 5));
""")
nb.md(r"""
Com $\theta = 90°$, guinada e rolagem produzem **o mesmo movimento**, pois só a diferença $\psi - \varphi$ importa.

Para ver o efeito numericamente, considere a matriz $T(\theta,\varphi)$ que leva as taxas de Euler para a velocidade angular no corpo, $\vec\omega' = T\,(\dot\psi, \dot\theta, \dot\varphi)^T$. O número de condição de $T$ mostra quão perto estamos da singularidade.
""")
nb.code(r"""
def T_euler(theta, phi):
    # ω' (corpo) = T · [ψ̇, θ̇, φ̇]  para R = Rz(ψ) Ry(θ) Rx(φ)
    return np.array([[-np.sin(theta),              0,            1],
                     [ np.cos(theta)*np.sin(phi),  np.cos(phi),  0],
                     [ np.cos(theta)*np.cos(phi), -np.sin(phi),  0]])

th = np.deg2rad(np.linspace(0, 89.9, 400))
cond = [np.linalg.cond(T_euler(a, 0.3)) for a in th]
plt.figure(figsize=(6, 3.2))
plt.semilogy(np.rad2deg(th), cond)
plt.xlabel("arfagem θ [°]"); plt.ylabel("cond(T)"); plt.title("Euler: condicionamento → ∞ em θ = 90°")
plt.show()
""")
nb.md(r"""
Para obter $(\dot\psi,\dot\theta,\dot\varphi)$ a partir de $\vec\omega'$, é preciso inverter $T$, e perto de 90° isso dá taxas **infinitas**.

🚜 **Na escavadeira:** o tombamento para a frente da Seção 1 passa por 90° de arfagem. Um integrador baseado em Euler explodiria exatamente aí, e os saltos do gráfico da Seção 1 são o mesmo fenômeno. (Num capotamento **lateral** a singularidade da convenção ZYX não aparece em 90° de rolagem, mas basta trocar a ordem dos eixos para que apareça: toda convenção de 3 ângulos tem a sua.)

Os quaternions trocam as 3 coordenadas singulares por 4 coordenadas com uma restrição, $q^Tq = 1$, e **nunca** ficam singulares.

#### Exercícios
* 🟢 **3.1** Deduza a matriz `T_euler` derivando $R = R_z R_y R_x$ ou compondo as três velocidades angulares (Graf, Ap. B).
* 🟡 **3.2** Para uma rotação com $\theta = 90°$ exatos, mostre que `Q.to_euler_zyx` devolve *uma* das infinitas soluções. Qual combinação $\psi \pm \varphi$ fica determinada?
""")
nb.code(r"""
# Espaço para os exercícios 3.1 – 3.2
""")

# =====================================================================
nb.md(r"""
## 5. Composição de rotações: a cadeia da escavadeira (Graf, Ap. B)

Sejam três referenciais: 0 (inercial), 1 (girante) e 2 (do corpo). Com $q_{01}$ a atitude de 1 em relação a 0 e $q_{12}$ a de 2 em relação a 1, Graf mostra que
$$ q_{02} = q_{01}\circ q_{12} \qquad \text{(G-41)}$$
$$ \omega^{2}_{02} = \bar q_{12}\circ\omega^{1}_{01}\circ q_{12} + \omega^{2}_{12} $$
Em palavras: **atitudes se compõem por produto, e velocidades angulares se somam quando expressas no mesmo referencial.**

🚜 A escavadeira é uma cadeia: mundo → chassi → giro (superestrutura) → lança → braço → caçamba. Cada junta é uma rotação em torno de um eixo fixo no elo anterior, e cada elo tem uma orientação de montagem $q_{\text{off}}$ (a do corpo quando o ângulo de junta é zero). Então
$$ q_{\text{caçamba}} = q_{\text{chassi}}\circ q_{\text{giro}}(\theta_1)\circ q^{\text{off}}_{\text{lança}}\circ q_{\text{lança}}(\theta_2)\circ q^{\text{off}}_{\text{braço}}\circ q_{\text{braço}}(\theta_3)\circ q^{\text{off}}_{\text{caçamba}}\circ q_{\text{caçamba}}(\theta_4)$$

Vamos calcular isso à mão e comparar com o MuJoCo, que guarda a atitude de cada corpo em `d.xquat`. Os eixos e as orientações de montagem saem do próprio modelo (`m.jnt_axis`, `m.body_quat`).

No modelo gerado da ficha, $\theta = 0$ é a **pose de referência** dos desenhos, e todos os elos são montados alinhados ao chassi: $q_{\text{off}} = 1$. As juntas da lança, do braço e da caçamba giram em torno de $-y$, para que $\theta > 0$ levante o elo. O balancim e a biela do quadrilátero não entram na conta: a caçamba é filha do braço, e o quadrilátero é fechado por uma restrição.
""")
nb.code(r"""
theta = {"giro": 35, "lanca": -15, "braco": 20, "cacamba": 30}      # graus
m_c, d_c = sim.carregar(rampa_deg=10, ficha=FICHA, angulos_deg=theta,
                        cacamba_no_solo=False)                      # só cinemática
elos = ("giro", "lanca", "braco", "cacamba")
eixo  = {e: m_c.jnt_axis[m_c.joint(e).id].copy() for e in elos}
q_off = {e: m_c.body_quat[m_c.body(e).id].copy() for e in elos}
for e in elos:
    print(f"{e:8s} eixo = {eixo[e]}   q_off = {q_off[e]}")
print()

q = d_c.qpos[3:7].copy()                                           # q_chassi
for elo in elos:
    q = Q.mul(Q.mul(q, q_off[elo]), Q.from_axis_angle(eixo[elo], np.deg2rad(theta[elo])))  # (G-41)
    q_mj = d_c.xquat[m_c.body(elo).id]
    print(f"{elo:8s} à mão: {np.round(q, 5)}   MuJoCo: {np.round(q_mj, 5)}   "
          f"diferença: {np.rad2deg(Q.angle_between(q, q_mj)):.1e}°")
""")
nb.md(r"""
### 🚜 Aplicação: ângulos de junta a partir de IMUs (Lee et al., 2019)

No sistema de Lee et al., cada elo tem uma IMU MEMS que mede a **atitude absoluta** do elo. O ângulo de junta não é medido diretamente: ele sai da **atitude relativa** entre elos vizinhos, por (G-41) invertida:
$$ q_{rel} = \bar q_{i-1}\circ q_i = q^{\text{off}}_i\circ q_{\text{junta}}(\theta_i) \;\Rightarrow\; q_{\text{junta}} = \bar q^{\text{off}}_i\circ\bar q_{i-1}\circ q_i,\qquad \theta_i = 2\,\mathrm{atan2}(\vec q_{\text{junta}}\cdot\hat a_i,\; q_{\text{junta},0})$$

A seguir simulamos um movimento do braço, geramos leituras de IMU **com ruído** (rotações aleatórias de cerca de 0,5° de desvio padrão) e recuperamos os ângulos.
""")
nb.code(r"""
rng = np.random.default_rng(7)
def ruido_imu(q, sigma_graus=0.5):
    return Q.mul(q, Q.exp(rng.normal(scale=np.deg2rad(sigma_graus), size=3)))

ts = np.linspace(0, 10, 200)
verdade = {"lanca": -15 + 20*np.sin(0.6*ts), "braco": 20 + 35*np.sin(0.9*ts + 1),
           "cacamba": 50 + 60*np.sin(1.3*ts)}                 # dentro dos cursos dos cilindros
estimado = {e: [] for e in verdade}
m_c2, d_c2 = sim.carregar(rampa_deg=10, ficha=FICHA, angulos_deg={"giro": 35}, cacamba_no_solo=False)
for n_ in range(len(ts)):
    for e, v in verdade.items():                       # pose do braço (só cinemática)
        d_c2.qpos[m_c2.jnt_qposadr[m_c2.joint(e).id]] = np.deg2rad(v[n_])
    mujoco.mj_forward(m_c2, d_c2)
    imu = {e: ruido_imu(d_c2.xquat[m_c2.body(e).id]) for e in ("giro", "lanca", "braco", "cacamba")}
    pai = {"lanca": "giro", "braco": "lanca", "cacamba": "braco"}
    for e in verdade:
        qj = Q.mul(Q.conj(q_off[e]), Q.mul(Q.conj(imu[pai[e]]), imu[e]))
        estimado[e].append(np.rad2deg(2*np.arctan2(qj[1:] @ eixo[e], qj[0])))

fig, ax = plt.subplots(1, 3, figsize=(13, 3.2), sharex=True)
for a, e in zip(ax, verdade):
    a.plot(ts, verdade[e], "k", lw=2, label="real")
    a.plot(ts, estimado[e], ".", ms=3, label="IMU → quaternion relativo")
    a.set(title=e, xlabel="t [s]", ylabel="θ [°]")
ax[0].legend(); plt.tight_layout(); plt.show()
for e in verdade:
    print(f"{e:8s} erro RMS = {np.sqrt(np.mean((np.array(estimado[e]) - verdade[e])**2)):.2f}°")
""")
nb.md(r"""
#### Exercícios
* 🟢 **4.1** Por que o erro do ângulo de junta é maior que o ruído de uma única IMU? *(Dica: quantas IMUs entram em cada $q_{rel}$?)*
* 🟡 **4.2** Lee et al. atualizam a atitude a 5 Hz. Reamostre o sinal acima a 5 Hz e discuta o que se perde num movimento rápido da caçamba.
* 🔴 **4.3** Proponha um filtro (média de quaternions, SLERP ou filtro complementar com giroscópio) para reduzir o ruído. Atenção: a **média componente a componente** de quaternions só é aceitável se todos estiverem no mesmo hemisfério ($q$ e $-q$!).
""")
nb.code(r"""
# Espaço para os exercícios 4.1 – 4.3
""")

# =====================================================================
nb.md(r"""
## 6. Velocidade angular e a derivada do quaternion (Graf §1.5)

Derivando $x = q\circ x'\circ\bar q$ com $\vec x'$ constante no corpo, e usando $q\circ\bar q = 1 \Rightarrow \dot q\circ\bar q = -\,q\circ\dot{\bar q}$, Graf chega a
$$ \omega = (0,\vec\omega) = 2\,\dot q\circ\bar q \;\Rightarrow\; \dot q = \tfrac12\,\omega\circ q \qquad\text{(G-11, G-12; } \vec\omega \text{ no referencial fixo)}$$
$$ \omega' = 2\,\bar q\circ\dot q \;\Rightarrow\; \dot q = \tfrac12\, q\circ\omega' \qquad\text{(G-13, G-14; } \vec\omega' \text{ no corpo)}$$
Em forma matricial, com as matrizes $3\times4$ $E(q)$ e $G(q)$:
$$ \vec\omega = 2E\dot{\mathbf q},\quad \vec\omega' = 2G\dot{\mathbf q},\quad \dot{\mathbf q} = \tfrac12 G^T\vec\omega',\quad R = EG^T,\quad EE^T = GG^T = I_3,\quad E\mathbf q = G\mathbf q = 0 \qquad\text{(G-15 a G-20)}$$

> 🔰 **Nivelamento: velocidade angular.** Para um ponto fixo num corpo que gira, $\dot{\vec x} = \vec\omega\times\vec x$. O vetor $\vec\omega$ é o mesmo para todos os pontos do corpo. A mesma grandeza física pode ser escrita no referencial fixo ($\vec\omega$) ou no do corpo ($\vec\omega' = R^T\vec\omega$).
""")
nb.code(r"""
q = Q.normalize(rng.normal(size=4))
qd = rng.normal(size=4); qd -= (qd @ q)*q              # q̇ ⟂ q  (preserva |q| = 1)
Eq, Gq = Q.E(q), Q.G(q)
print("ω  = 2Eq̇   :", 2*Eq @ qd, "  = Im(2 q̇∘q̄):", Q.omega_fixed(q, qd))
print("ω' = 2Gq̇   :", 2*Gq @ qd, "  = Im(2 q̄∘q̇):", Q.omega_body(q, qd))
print("ω  = R ω'  :", Q.to_matrix(q) @ (2*Gq @ qd))
print("EEᵀ = I ?", np.allclose(Eq @ Eq.T, np.eye(3)), "|  Gq = 0 ?", np.allclose(Gq @ q, 0),
      "|  R = EGᵀ ortogonal ?", np.allclose(Q.to_matrix(q) @ Q.to_matrix(q).T, np.eye(3)))
""")
nb.md(r"""
### Integrando $\dot q = \tfrac12 q\circ\omega'$: a deriva da norma

A equação diferencial preserva $|q| = 1$ **exatamente**. Um integrador numérico, porém, preserva só aproximadamente. Comparemos três esquemas para um giro constante de 0,8 rad/s, como o da superestrutura, com $\Delta t = 50$ ms:

1. Euler explícito: $q_{k+1} = q_k + \Delta t\,\dot q_k$;
2. Euler explícito com **renormalização** a cada passo;
3. **Mapa exponencial**: $q_{k+1} = q_k\circ\exp(\vec\omega'\Delta t)$, que é exato para $\omega'$ constante.
""")
nb.code(r"""
w_b = np.array([0.1, 0.2, 0.8]); dt, N = 0.05, 600
q1 = q2 = q3 = Q.QI.copy()
hist = {"Euler": [], "Euler + normalização": [], "Mapa exponencial": []}
for kk in range(1, N+1):
    q1 = q1 + dt*Q.qdot_body(q1, w_b)
    q2 = Q.normalize(q2 + dt*Q.qdot_body(q2, w_b))
    q3 = Q.mul(q3, Q.exp(w_b*dt))
    exato = Q.exp(w_b*dt*kk)
    for nome, qq in zip(hist, (q1, q2, q3)):
        hist[nome].append((Q.norm(qq) - 1, np.rad2deg(Q.angle_between(qq, exato))))

fig, ax = plt.subplots(1, 2, figsize=(11, 3.4))
for nome, h in hist.items():
    h = np.array(h); tt = dt*np.arange(1, N+1)
    ax[0].plot(tt, h[:, 0], label=nome); ax[1].semilogy(tt, h[:, 1] + 1e-16, label=nome)
ax[0].set(title="|q| − 1", xlabel="t [s]"); ax[1].set(title="erro de atitude [°]", xlabel="t [s]")
ax[0].legend(); plt.tight_layout(); plt.show()
""")
nb.md(r"""
Sem renormalização, $|q|$ cresce e $q\circ x\circ\bar q$ passa a **esticar** os vetores, o que leva a uma escavadeira que "cresce". Renormalizar corrige a norma, mas o erro de **fase** continua. O mapa exponencial é exato para $\omega'$ constante.

O MuJoCo usa uma variante do mapa exponencial seguida de normalização.

#### Exercícios
* 🟢 **5.1** Reduza $\Delta t$ para 5 ms. Como escala o erro de cada método?
* 🟡 **5.2** Verifique (G-38): $G^TG = E^TE = I_4 - \mathbf q\mathbf q^T$. Qual o significado geométrico de $I_4 - \mathbf{qq}^T$?
* 🔴 **5.3** Mostre que $\frac{d}{dt}|q|^2 = 2\,\mathbf q^T\dot{\mathbf q} = 0$ para $\dot{\mathbf q} = \tfrac12 G^T\vec\omega'$, usando $G\mathbf q = 0$.
""")
nb.code(r"""
# Espaço para os exercícios 5.1 – 5.3
""")

# =====================================================================
nb.md(r"""
## 7. Dinâmica do corpo rígido livre (Graf §1.6)

> 🔰 **Nivelamento: Lagrange com restrição.** Se as coordenadas $\mathbf c$ estão sujeitas a $C(\mathbf c) = 0$, as equações são $\frac{d}{dt}\frac{\partial L}{\partial\dot{\mathbf c}} - \frac{\partial L}{\partial\mathbf c} = \mathbf F_{\mathbf c} + \lambda\frac{\partial C}{\partial\mathbf c}$. O multiplicador $\lambda$ é a "força" que mantém a restrição satisfeita.

Graf usa as 4 componentes de $\mathbf q$ como coordenadas, com a restrição $C = \mathbf q^T\mathbf q - 1 = 0$ e a energia cinética
$$ L = \tfrac12\,\vec\omega'^T J\,\vec\omega' = 2\,\dot{\mathbf q}^T G^TJG\,\dot{\mathbf q} \qquad\text{(G-22)}$$
O torque aplicado entra como força generalizada $\mathbf F_{\mathbf q} = 2G^T\vec T'$ (G-28). Depois de multiplicar tudo por $G$, o multiplicador $\lambda$ desaparece ($G\mathbf q = 0$) e resta a **equação de Euler** acompanhada da cinemática do quaternion:
$$ \boxed{\;\dot{\vec\omega}' = J^{-1}\big(\vec T' - \vec\omega'\times J\vec\omega'\big),\qquad \dot{\mathbf q} = \tfrac12 G^T\vec\omega'\;} \qquad\text{(G-29)}$$

Este é exatamente o modelo do **chassi solto** da escavadeira; no Notebook 3 somam-se as forças de contato com o solo.

### O efeito da raquete de tênis (Dzhanibekov)

Um corpo com $J_1 < J_2 < J_3$ gira de forma estável em torno dos eixos de menor e de maior inércia, mas é **instável** em torno do eixo intermediário. Usaremos a inércia da superestrutura da EC200D (contrapeso, motor e cabine) e integraremos (G-29) com RK4 e com o MuJoCo, sem gravidade.
""")
nb.code(r"""
# superestrutura da EC200D: momentos principais de inércia (kg·m²) e massa, tirados do modelo
J = np.diag(np.sort(m_vis.body("giro").inertia))
massa_sup = float(m_vis.body("giro").mass[0])
print("J =", np.diag(J).round(0), "kg·m²   massa =", round(massa_sup), "kg")
w0 = np.array([0.05, 2.0, 0.05])                    # quase todo em torno do eixo INTERMEDIÁRIO
dt, T = 1e-3, 20.0

def rk4(f, x, h):
    k1 = f(x); k2 = f(x + h/2*k1); k3 = f(x + h/2*k2); k4 = f(x + h*k3)
    return x + h/6*(k1 + 2*k2 + 2*k3 + k4)

x = np.concatenate((Q.QI, w0)); hist_q, hist_w = [], []
for _ in range(int(T/dt)):
    x = rk4(lambda s: Q.rigid_body_rhs(s, J), x, dt)
    x[:4] = Q.normalize(x[:4])
    hist_q.append(x[:4].copy()); hist_w.append(x[4:].copy())
hist_q, hist_w = np.array(hist_q), np.array(hist_w)

# O mesmo corpo no MuJoCo: <freejoint>, sem gravidade
xml_corpo = f'''<mujoco><option gravity="0 0 0" timestep="{dt}" integrator="RK4"/>
  <worldbody><light pos="0 0 10"/>
    <body name="corpo"><freejoint/>
      <inertial pos="0 0 0" mass="{massa_sup}" diaginertia="{J[0,0]} {J[1,1]} {J[2,2]}"/>
      <geom type="box" size="2.0 1.3 0.5" rgba="0.95 0.7 0.1 1"/>
      <geom type="box" size="0.5 0.45 0.55" pos="0.6 0.7 1.0" rgba="0.2 0.3 0.4 1"/>
    </body></worldbody></mujoco>'''
mf = mujoco.MjModel.from_xml_string(xml_corpo); df = mujoco.MjData(mf)
df.qvel[3:6] = w0                       # no <freejoint>, ω de qvel está no referencial do CORPO
rf = mujoco.Renderer(mf, 360, 480); camf = mujoco.MjvCamera(); camf.distance = 12
mj_q, quadros_f = [], []
for n_ in range(int(T/dt)):
    mujoco.mj_step(mf, df); mj_q.append(df.qpos[3:7].copy())
    if n_ % 100 == 0:
        rf.update_scene(df, camf); quadros_f.append(rf.render())
mj_q = np.array(mj_q)

tt = dt*np.arange(1, len(hist_q)+1)
Ec = 0.5*np.einsum("ni,ij,nj->n", hist_w, J, hist_w)
Lw = np.linalg.norm([Q.rotate(qq, J @ ww) for qq, ww in zip(hist_q, hist_w)], axis=1)
dif = np.rad2deg([Q.angle_between(a, b) for a, b in zip(hist_q, mj_q)])

fig, ax = plt.subplots(1, 3, figsize=(14, 3.4))
ax[0].plot(tt, hist_w, label=["ω'₁", "ω'₂ (intermediário)", "ω'₃"]); ax[0].legend()
ax[0].set(title="velocidade angular no corpo [rad/s]", xlabel="t [s]")
ax[1].plot(tt, Ec/Ec[0] - 1, label="energia"); ax[1].plot(tt, Lw/Lw[0] - 1, label="|L| (no mundo)")
ax[1].set(title="conservação (variação relativa)", xlabel="t [s]"); ax[1].legend()
ax[2].semilogy(tt, dif + 1e-14); ax[2].set(title="nosso RK4 × MuJoCo: diferença de atitude [°]", xlabel="t [s]")
plt.tight_layout(); plt.show()
media.show_video(quadros_f, fps=10)
""")
nb.md(r"""
A rotação em torno do eixo intermediário se **inverte periodicamente**, embora nenhum torque seja aplicado. Energia e $|\vec L|$ se conservam até o erro de integração. O mesmo corpo simulado com o MuJoCo segue praticamente a mesma trajetória de atitude: os dois integram (G-29).

#### Exercícios
* 🟢 **6.1** Troque a condição inicial para girar em torno do eixo de **maior** inércia, $\vec\omega'_0 = (0{,}01;\ 0{,}01;\ 2)$. O movimento é estável?
* 🟡 **6.2** Integre (G-29) com Euler explícito e $\Delta t = 10$ ms. O que acontece com a energia? Compare com o RK4.
* 🔴 **6.3** Graf (Ap. B, eq. 42) trata um referencial **não inercial**. Reescreva (G-29) para a superestrutura vista do chassi, que gira com $\vec\omega_0$. Que termos aparecem? *(É o acoplamento giro↔chassi do Notebook 2.)*
""")
nb.code(r"""
# Espaço para os exercícios 6.1 – 6.3
""")

# =====================================================================
nb.md(r"""
## 8. Explorando o tombamento 🚜

Agora você tem as ferramentas para interpretar a cena da Seção 1. O MuJoCo integra o chassi com (G-29), mais as forças de contato das esteiras e da caçamba com o solo e as forças transmitidas pela superestrutura. O atrito é de Coulomb, com coeficiente $\mu$. Os cilindros seguram a pose como servos de posição (Notebook 3).

Varie a rampa (de frente, `frontal`, ou de lado, `lateral`), a carga e o atrito. Em cada caso, responda: a máquina **tomba**, **escorrega** ou **fica estável**?

Lembre o limite do modelo (Seção 1): a lança e o braço não tocam o solo, então o que acontece depois de a máquina passar de uns 60° de inclinação não é confiável. O critério abaixo decide antes disso.

Os ângulos são relativos à pose de referência da ficha e as faixas dos controles seguem os cursos dos cilindros: lança de −60° a +44°, braço de −35° a +80°, caçamba de −30° a +144°. Se a caçamba começar enterrada, o simulador avisa.
""")
nb.code(r"""
def experimento(rampa=30, direcao="frontal", carga_t=3.0, mu=0.7, giro=0, lanca=40, braco=0, cacamba=60):
    qr = sim.quat_rampa(rampa, direcao)
    m, d = sim.carregar(rampa, direcao, mu=mu, carga=carga_t*1000, ficha=FICHA,
                        angulos_deg={"giro": giro, "lanca": lanca, "braco": braco, "cacamba": cacamba})
    p0 = d.qpos[0:3].copy(); r = sim.Renderizador(m, 420, 300); quadros, incl = [], []
    while d.time < 5.0:
        mujoco.mj_step(m, d)
        incl.append(np.rad2deg(Q.angle_between(qr, d.qpos[3:7])))
        if len(quadros) < d.time*15:
            quadros.append(r.quadro(d, azimute=60, distancia=22))
        if incl[-1] > 60:                     # já tombou; daqui em diante o modelo não vale
            break
    desl = np.linalg.norm(d.qpos[0:3] - p0)
    estado = "TOMBOU" if max(incl) > 30 else ("ESCORREGOU" if desl > 0.3 else "estável")
    print(f"inclinação máx. = {max(incl):.1f}° | deslocamento = {desl:.2f} m  →  {estado}")
    media.show_video(quadros, fps=15)

W.interact_manual(experimento, rampa=(0, 35, 1), direcao=["frontal", "lateral"], carga_t=(0.0, 6.0, 0.5),
                  mu=(0.1, 1.0, 0.05), giro=(-180, 180, 15), lanca=(-60, 44, 2), braco=(-35, 80, 5),
                  cacamba=(-30, 140, 10));
""")
nb.md(r"""
#### Exercícios
* 🟢 **7.1** Na rampa frontal de 30°, com a lança erguida e 4 t de carga, para quais ângulos de **giro** a máquina tomba? Por que apontar o braço morro **acima** é mais seguro?
* 🟡 **7.2** Mantenha 0 t de carga e reduza $\mu$. A partir de que valor a máquina escorrega? Compare com a previsão estática $\mu < \tan(\text{rampa})$.
* 🔴 **7.3** Estime o limite de tombamento **estaticamente**: o momento do peso total em torno da aresta de apoio morro abaixo (a ponta da esteira, na rampa frontal) deve ser restaurador. Tire as massas e os CGs do modelo (`m.body_subtreemass`, `d.subtree_com`) ou da ficha `modelos/fichas/volvo_ec200d.json` e compare com a simulação. *(A tabela de capacidade de elevação do Notebook 2 faz a mesma conta em terreno plano.)*
""", )
nb.code(r"""
# Espaço para os exercícios 7.1 – 7.3
""")

# =====================================================================
nb.md(r"""
## 9. Visualizador 3D interativo (somente Jupyter local)

Abra o visualizador do MuJoCo e gire a escavadeira pelo teclado, compondo pequenos quaternions:

| Tecla | Ação |
|---|---|
| ← → | rolagem ±5° |
| ↑ ↓ | arfagem ±5° |
| Q E | guinada ±5° |
| M | alterna **eixos do corpo** ($q\leftarrow q\circ\Delta q$) / **eixos do mundo** ($q\leftarrow\Delta q\circ q$) |
| R | volta à atitude inicial |

Compare os dois modos: é a diferença entre (G-12) e (G-14).

> No macOS, o visualizador interativo exige iniciar o Python com `mjpython` (veja o README).
""", so="local")
nb.code(r"""
import os, sys, time
import mujoco.viewer

def visualizador_atitude():
    m, d = sim.carregar(ficha=FICHA, angulos_deg={"lanca": 20, "braco": 30, "cacamba": 60})
    m.opt.gravity[:] = 0
    estado = {"q": Q.QI.copy(), "corpo": True}
    passo = np.deg2rad(5)
    teclas = {263: ([1, 0, 0], -1), 262: ([1, 0, 0], 1), 265: ([0, 1, 0], -1), 264: ([0, 1, 0], 1),
              81: ([0, 0, 1], 1), 69: ([0, 0, 1], -1)}
    def tecla(k):
        if k in teclas:
            eixo, s = teclas[k]; dq = Q.from_axis_angle(eixo, s*passo)
            estado["q"] = Q.mul(estado["q"], dq) if estado["corpo"] else Q.mul(dq, estado["q"])
            psi, th, ph = np.rad2deg(Q.to_euler_zyx(estado["q"]))
            print(f"q={np.round(estado['q'], 3)}  Euler ψ={psi:6.1f} θ={th:6.1f} φ={ph:6.1f}", flush=True)
        elif k == 77:
            estado["corpo"] = not estado["corpo"]
            print("modo:", "eixos do CORPO (q∘Δq)" if estado["corpo"] else "eixos do MUNDO (Δq∘q)", flush=True)
        elif k == 82:
            estado["q"] = Q.QI.copy()
    with mujoco.viewer.launch_passive(m, d, key_callback=tecla) as v:
        while v.is_running():
            d.qpos[3:7] = estado["q"]; d.qpos[0:3] = [0, 0, 3]
            mujoco.mj_forward(m, d); v.sync(); time.sleep(1/60)

if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
    print("Sem tela disponível: o visualizador interativo só abre num computador com interface gráfica.")
else:
    visualizador_atitude()
""", so="local")

# =====================================================================
nb.md(r"""
## 10. Resumo e próximos passos

| Conceito | Equação (Graf) | Onde aparece na escavadeira |
|---|---|---|
| Produto de Hamilton | (G-3) | composição da cadeia de elos |
| Rotação $x = q\circ x'\circ\bar q$ | (G-8) | posição de pinos, CGs e dentes da caçamba |
| Composição $q_{02} = q_{01}\circ q_{12}$ | (G-41) | cinemática direta; ângulos de junta por IMU |
| $\dot q = \tfrac12 q\circ\omega'$, $R = EG^T$ | (G-14, G-19) | integração da atitude do chassi |
| Euler + quaternion | (G-29) | chassi solto: tombamento |

**Notebook 2:** dinâmica do braço (giro, lança, braço e caçamba) por **Newton-Euler recursivo em quaternions**, validada contra o MuJoCo até a precisão de máquina. Nesse modelo de base fixa, a composição de velocidades de (G-41) é aplicada a todos os elos.

---
*Referências:* B. Graf, *Quaternions and Dynamics*, arXiv:0811.2889 (2007) · J. Lee et al., *Development of Unmanned Excavator Vehicle System for Performing Dangerous Construction Work*, *Sensors* 19, 4853 (2019) · E. Todorov et al., *MuJoCo: A physics engine for model-based control*, IROS 2012.
""")

if __name__ == "__main__":
    import pathlib
    raiz = pathlib.Path(__file__).resolve().parent.parent
    nb.salvar(raiz / "colab" / "01_quaternions.ipynb", "colab")
    nb.salvar(raiz / "local" / "01_quaternions.ipynb", "local")
    print("gerados: colab/01_quaternions.ipynb, local/01_quaternions.ipynb")
