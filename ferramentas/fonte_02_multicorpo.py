"""Fonte do Notebook 2 — Modelo multicorpo e parametrização realista (Volvo EC200D)."""
from notebook_util import Notebook, setup_colab, SETUP_LOCAL

nb = Notebook("02 — Multicorpo")

# =====================================================================
nb.md(r"""
# Notebook 2 — Modelo multicorpo e parametrização realista
### Da escavadeira genérica à Volvo EC200D

**Série *Quaternions_Escavadeira*:** treinador virtual de operação de escavadeiras.

| # | Notebook | Pergunta central |
|---|---|---|
| 1 | Quaternions e dinâmica de rotação | Como descrever e integrar rotações 3D sem singularidades? |
| **2** | **Modelo multicorpo e parametrização realista** | **Que forças o braço exige, e quanto a máquina levanta antes de tombar?** |
| 3 | Hidráulica e não linearidades | Como o óleo, as válvulas e as folgas mudam o movimento? |
| 4 | Objetos discretos | Como pegar, levantar e soltar toras e pedras? |
| 5 | Escavação em argila e areia | Como cortar o solo, encher a caçamba e carregar o caminhão? |
| 6 | Treinador virtual | Como avaliar a operação de um aluno-operador? |
| 7 | Dual-quaternions: descarga em movimento | Como coordenar três referenciais que se movem ao mesmo tempo? |

**Neste notebook:**
1. o **Newton-Euler recursivo em quaternions**, conferido contra o MuJoCo até a precisão de máquina;
2. uma máquina **real**, a Volvo EC200D, descrita por uma **ficha** com a fonte de cada número;
3. os **cilindros e o quadrilátero da caçamba**: trabalho virtual e braço de alavanca;
4. as **faixas de trabalho** e as **forças de escavação ISO 6015** do prospecto;
5. a **estabilidade estática** e a **tabela de capacidade de elevação ISO 10567**;
6. um exercício de **caça aos erros** num código de dinâmica gerado por IA.

Marcações, como no Notebook 1: 🔰 nivelamento · exercícios 🟢 básico, 🟡 intermediário, 🔴 avançado · 🚜 na escavadeira.
""")

nb.md("## 0. Preparação do ambiente")
nb.code(setup_colab(), so="colab")
nb.code(SETUP_LOCAL, so="local")
nb.code(r"""
import numpy as np
import matplotlib.pyplot as plt
from escavadeira import sim            # primeiro: escolhe o backend gráfico do MuJoCo
from escavadeira import quaternion as Q
from escavadeira.rnea import Escavadeira, escavadeira_mujoco
from escavadeira.ficha import carregar_ficha
from escavadeira.geometria import Geometria2D
from escavadeira.validacao import Validador, metricas
import mujoco
import mediapy as media
np.set_printoptions(precision=4, suppress=True)
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
print("MuJoCo", mujoco.__version__)
""")

# =====================================================================
nb.md(r"""
## 1. Newton-Euler recursivo em quaternions

No Notebook 1 integramos **um** corpo rígido livre. O implemento da escavadeira é uma **cadeia** de corpos: giro → lança → braço → caçamba. A dinâmica da cadeia tem a forma

$$M(\theta)\,\ddot\theta + h(\theta,\dot\theta) = \tau,$$

com $M$ a matriz de massa e $h$ os termos de Coriolis, centrífugos e de gravidade. O **algoritmo de Newton-Euler recursivo** (RNEA) calcula $\tau$ para um dado $(\theta, \dot\theta, \ddot\theta)$ em duas passadas, com custo proporcional ao número de corpos.

🔰 **Nivelamento: as duas passadas**

**Para frente (da base à ponta):** velocidades e acelerações. Para a junta $i$, com eixo unitário $z_i$ no mundo:
$$\omega_i = \omega_{i-1} + z_i\dot\theta_i,\qquad
\dot\omega_i = \dot\omega_{i-1} + z_i\ddot\theta_i + \omega_{i-1}\times z_i\dot\theta_i,$$
$$a_{O,i} = a_{O,i-1} + \dot\omega_{i-1}\times r_i + \omega_{i-1}\times(\omega_{i-1}\times r_i),\qquad
a_{C,i} = a_{O,i} + \dot\omega_i\times c_i + \omega_i\times(\omega_i\times c_i).$$

**Para trás (da ponta à base):** forças e momentos. Cada corpo recebe o que o corpo seguinte faz nele:
$$f_i = m_i a_{C,i} + f_{i+1},\qquad
n_i = I_i\dot\omega_i + \omega_i\times I_i\omega_i + c_i\times m_i a_{C,i} + n_{i+1} + d_i\times f_{i+1},\qquad
\tau_i = z_i\cdot n_i.$$

**Onde entram os quaternions.** A orientação de cada corpo é o produto (G-41) $Q_i = Q_{i-1}\circ q_{\text{fixo},i}\circ q(z, \theta_i)$, e toda grandeza do corpo é levada ao mundo pela rotação (G-8), $x = Q\circ x'\circ\bar Q$. Até a inércia é aplicada assim, sem matriz de rotação:
$$I_i\,x = Q_i\circ\big(I_c\,(\bar Q_i\circ x\circ Q_i)\big)\circ\bar Q_i .$$

**Gravidade de graça:** dar à base uma aceleração $-g$ (para cima) equivale a aplicar o peso em todos os corpos.
""")
nb.code(r"""
import inspect
print(inspect.getsource(Escavadeira.rnea))
""")
nb.md(r"""
### Conferência contra o MuJoCo
O MuJoCo calcula $h$ (`qfrc_bias`) e $M$ (`mj_fullM`) com algoritmos próprios, em matrizes. Se o nosso RNEA em quaternions estiver certo, os dois resultados coincidem até o erro de arredondamento. Usamos o protótipo genérico `modelos/escavadeira.xml`, com a base presa ao chão: a caçamba dele é acionada direto, sem quadrilátero, e a cadeia aberta é o caso que o RNEA recursivo resolve sem restrições.
""")
nb.code(r"""
xml = sim.XML_ESCAVADEIRA.read_text().replace('<freejoint name="base"/>', '')
mm = mujoco.MjModel.from_xml_string(xml)
mm.dof_damping[:] = 0
mm.body_mass[mm.body("carga").id] = 0; mm.body_inertia[mm.body("carga").id] = 0
dd = mujoco.MjData(mm)
modelo = Escavadeira(escavadeira_mujoco(), atrito=(0, 0, 0, 0))

rng = np.random.default_rng(1)
erros_h, erros_M = [], []
for _ in range(50):
    th, thd = rng.uniform(-0.6, 0.6, 4), rng.uniform(-0.8, 0.8, 4)
    dd.qpos[:], dd.qvel[:] = th, thd
    mujoco.mj_forward(mm, dd)
    M = np.zeros((4, 4)); mujoco.mj_fullM(mm, dd, M)
    erros_h.append(np.abs(dd.qfrc_bias - modelo.rnea(th, thd, np.zeros(4))).max()/np.abs(dd.qfrc_bias).max())
    erros_M.append(np.abs(M - modelo.massa(th)).max()/np.abs(M).max())
print(f"erro relativo máximo em 50 estados: h {max(erros_h):.1e}, M {max(erros_M):.1e}")
print("torques de junta no último estado [kN·m]:", (modelo.rnea(th, thd, np.zeros(4))/1e3).round(2))
""")
nb.md(r"""
Erros da ordem de $10^{-15}$: os dois modelos são **o mesmo**, escritos de formas diferentes.

🟢 **Exercício 1.1.** Confira que $M(\theta)$ é simétrica e positiva definida em 100 poses aleatórias (`np.linalg.eigvalsh`). O que significaria fisicamente um autovalor negativo?

🟡 **Exercício 1.2.** Sem atrito e sem torque, a energia $T+V$ (`modelo.energia`) se conserva. Integre `modelo.dinamica_direta` com `rk4` (de `escavadeira.rnea`) por 5 s, a partir do repouso numa pose qualquer, e mostre o desvio de energia para passos de 10, 5 e 2 ms. Qual é a ordem do integrador?

🔴 **Exercício 1.3.** O giro gira a $\dot\theta_0 = 0{,}5$ rad/s constante, com o braço estendido. Calcule com `rnea` o torque que o motor de giro precisa só para manter a lança parada contra a **força centrífuga**. Compare com o torque de gravidade da lança. 🚜 Por que operadores experientes recolhem o braço antes de girar?
""")

# =====================================================================
nb.md(r"""
## 2. Uma máquina real: a ficha da Volvo EC200D

O protótipo da Seção 1 tem números "típicos da classe". Para treinar operadores, o modelo precisa ser **de uma máquina**. Escolhemos a **Volvo EC200D** (19,8 t, lança de 5,7 m, braço de 2,9 m), pelo prospecto publicado pelo fabricante.

O prospecto **não** traz uma tabela com o que um modelo dinâmico precisa: posições dos pinos, centros de massa, inércias. Traz duas coisas que ajudam:
- **desenhos em escala**: o desenho das faixas de trabalho é vetorial, sobre uma grade de 1 m, e os furos dos pinos são círculos do PDF. Os pinos da lança e do braço foram **medidos** nele (`ferramentas/mede_prospecto.py`), com incerteza de uns 2 cm; o pé da lança e a base do cilindro da lança ficam atrás da cabine e saem da geometria de duas poses;
- **resultados** que dependem da geometria e das massas: faixas de trabalho, forças de escavação, cursos dos cilindros e a tabela de capacidade de elevação. Com os pinos medidos, eles viram **verificação independente**, com uma exceção: a base do cilindro da lança, escondida e mal determinada pelo desenho, foi baixada 11 cm para acertar os pontos da tabela de elevação limitados pela hidráulica (Seção 6).

A ficha guarda cada número com sua **fonte** e sua **faixa** plausível:

| Fonte | Significado |
|---|---|
| `catalogo` | lido do prospecto (texto, tabelas ou medido nos desenhos) |
| `ajuste` | calculado para reproduzir resultados do prospecto (mínimos quadrados) |
| `estimativa` | ordem de grandeza da classe, de engenharia |
| `artigo`, `software` | literatura e programas abertos |
| `hipotese` | escolha a ser testada |
""")
nb.code(r"""
f = carregar_ficha("volvo_ec200d")
print("ficha:", f.id, "|", len(f.entradas()), "valores")
print("procedência:", f.resumo_procedencia())
for caminho in ("massas.massa_operacional", "geometria.pinos.pino_cacamba", "massas.corpos.lanca.massa",
                "geometria.cilindros.lanca.diametro", "hidraulica.funcoes.lanca.pressao_alivio"):
    p = f.procedencia(caminho)[0]
    print(f"  {caminho:42s} = {str(f[caminho]):16s} fonte: {p['fonte']} ({p['tipo_fonte']})")
""")
nb.md(r"""
O modelo do MuJoCo é **gerado** da ficha: corpos, inércias, cilindros (como tendões entre os pinos) e o **quadrilátero da caçamba** (balancim e biela, fechado por restrições). Sem ângulos, a máquina começa na **pose de transporte** do prospecto: braço e caçamba recolhidos, caçamba apoiada no chão.
""")
nb.code(r"""
m, d = sim.carregar(ficha="volvo_ec200d")
R = sim.Renderizador(m, 640, 400)
trabalho = {"lanca": 10, "braco": 30, "cacamba": 60}
m2, d2 = sim.carregar(ficha="volvo_ec200d", angulos_deg=trabalho)
media.show_images([R.quadro(d, azimute=90, distancia=14, elevacao=-5),
                   sim.Renderizador(m2, 640, 400).quadro(d2, azimute=90, distancia=16, elevacao=-5)],
                  titles=["pose de transporte", "pose de trabalho"])
print("corpos:", [m.body(i).name for i in range(1, m.nbody)])
print("restrições de fechamento (quadrilátero):", m.neq, "| cilindros:", [m.tendon(i).name for i in range(m.ntendon)])
""")
nb.md(r"""
🚜 **Confira com o prospecto:** na pose de transporte, o comprimento total e a altura da lança do modelo batem com os do prospecto (célula abaixo). Esses números não foram ajustados: são uma verificação independente.
""")
nb.code(r"""
dims, _ = Validador(f).dimensoes_transporte()
pub = f["validacao.dimensoes_transporte"]
for k in ("comprimento_total", "altura_lanca"):
    print(f"{k:18s}: modelo {dims[k]:.2f} m | prospecto {pub[k]:.2f} m")
""")

# =====================================================================
nb.md(r"""
## 3. Cilindros, quadrilátero e trabalho virtual

Os cilindros hidráulicos não aplicam torque nas juntas: aplicam **força ao longo da própria linha**, entre dois pinos. Se o comprimento do cilindro é $L(\theta)$, a potência que ele entrega é $F\,\dot L = F\,\frac{dL}{d\theta}\,\dot\theta$. Pelo **trabalho virtual**,

$$\tau = F\,\frac{dL}{d\theta} \quad\Longleftrightarrow\quad F = \frac{\tau}{\ell(\theta)},\qquad \ell(\theta) = \frac{dL}{d\theta}\ \text{(braço de alavanca efetivo)}.$$

🔰 **Lei dos cossenos.** Se o cilindro liga um pino fixo a distância $a$ do pivô a um pino móvel a distância $b$, com ângulo $\varphi(\theta)$ entre eles,
$L = \sqrt{a^2+b^2-2ab\cos\varphi}$ e $\ell = \dfrac{ab\sin\varphi}{L}$: o braço de alavanca é a **distância do pivô à linha do cilindro**.

Na **caçamba** o cilindro não age direto: age pelo **quadrilátero** (balancim e biela). O braço de alavanca deixa de ter fórmula fechada simples e muda muito ao longo do curso.
""")
nb.code(r"""
g = Geometria2D(f)
fig, ax = plt.subplots(1, 3, figsize=(12, 3.2))
for a, corpo in zip(ax, ("lanca", "braco", "cacamba")):
    th, ell = g.braco_alavanca(corpo)
    a.plot(np.rad2deg(th), np.abs(ell))
    a.set_title(f"{corpo}: |dL/dθ|"); a.set_xlabel("θ [°] (relativo à referência)"); a.set_ylabel("m")
plt.tight_layout(); plt.show()

# conferência da lei dos cossenos na lança (cilindro entre o giro e a lança: triângulo simples)
pe = g.pinos["pe_lanca"]; base = g.pinos["cil_lanca_base"]; haste = g.pinos["cil_lanca_haste"]
a_, b_ = np.linalg.norm(base - pe), np.linalg.norm(haste - pe)
phi0 = np.arctan2(*(haste - pe)[::-1]) - np.arctan2(*(base - pe)[::-1])
L0 = np.sqrt(a_**2 + b_**2 - 2*a_*b_*np.cos(phi0))
print(f"lança na referência: L = {L0:.4f} m (geometria: {g.comprimento('lanca', {}):.4f} m); "
      f"ℓ = ab·sen φ / L = {a_*b_*np.sin(phi0)/L0:.4f} m")
th, ell = g.braco_alavanca("cacamba")
print(f"caçamba: |ℓ| de {np.abs(ell).min():.2f} a {np.abs(ell).max():.2f} m; "
      f"nos fins de curso {abs(ell[0]):.2f} m (fechada) e {abs(ell[-1]):.2f} m (aberta)")
""")
nb.md(r"""
O braço de alavanca da caçamba varia de uns 0,1 m (caçamba toda fechada, perto do **ponto morto** do quadrilátero) a quase 0,5 m; o da lança e o do braço variam bem menos. 🚜 É por isso que a força de arrancamento depende da posição da caçamba, e o prospecto informa o **máximo** (ISO 6015, seção 5).

### Conferência: força no cilindro da lança parada
Com a máquina parada, $\tau$ é só o termo de gravidade de $h$. O MuJoCo resolve a cadeia fechada com multiplicadores de Lagrange; como o quadrilátero fica todo além da lança, as forças internas dele não fazem trabalho na junta da lança, e vale $F_{\text{lança}} = h_{\text{lança}}/\ell$.
""")
nb.code(r"""
from escavadeira.hidraulica import forcas_estaticas
mp, dp = sim.carregar(ficha="volvo_ec200d", hidraulica="pressao", angulos_deg=trabalho)
F_mujoco = forcas_estaticas(mp, dp)                         # mínimos quadrados com as restrições
dof = mp.jnt_dofadr[mp.joint("lanca").id]
TJ = np.zeros((mp.ntendon, mp.nv))
mujoco.mju_sparse2dense(TJ, dp.ten_J, mp.ten_J_rownnz, mp.ten_J_rowadr, mp.ten_J_colind)
ell = TJ[mp.tendon("cil_lanca").id, dof]                     # dL/dθ da lança nesta pose
F_virtual = dp.qfrc_bias[dof]/ell
cil = g.cilindros["lanca"]
print(f"força nos 2 cilindros da lança: trabalho virtual {F_virtual/1e3:.1f} kN, "
      f"MuJoCo com restrições {F_mujoco[1]/1e3:.1f} kN")
print(f"pressão no lado do pistão: {F_virtual/(cil['A_cab']*cil['n'])/1e6:.1f} MPa "
      f"(alívio {f['hidraulica.funcoes.lanca.pressao_alivio']/1e6:.1f} MPa)")
""")
nb.md(r"""
🟢 **Exercício 3.1.** Repita para o cilindro do braço. Por que o sinal da força pode ficar negativo (cilindro puxando) em algumas poses?

🟡 **Exercício 3.2.** Ponha 2 t na caçamba (`sim.carregar(..., carga=2000)`) e recalcule a pressão da lança. Em que carga ela chega ao alívio nesta pose?
""")

# =====================================================================
nb.md(r"""
## 4. Faixas de trabalho e identificabilidade

Os pinos foram **medidos** no desenho do prospecto. Dois retoques: o quadrilátero da caçamba (até 6 cm), para dar o giro de 175° e a força ISO 6015 da caçamba, e a base do cilindro da lança (11 cm), pela tabela de elevação (Seção 6). A figura mostra todas as posições alcançáveis pelo dente, combinando os cursos dos três cilindros.
""")
nb.code(r"""
v = Validador(f)
faixas, ang, pts, ponta = g.envelope(41)
hg = f["geometria.material_rodante.altura_rolamento_giro"]
plt.figure(figsize=(7, 5))
plt.plot(ponta[0].ravel(), ponta[1].ravel() + hg, ",", alpha=0.3)
plt.axhline(0, color="k", lw=1)
pub = {k: f[f"validacao.faixas_trabalho.{k}"] for k in ("alcance_max", "profundidade_max", "altura_corte_max")}
plt.axvline(pub["alcance_max"], ls="--", c="C1", label="alcance máximo (prospecto)")
plt.axhline(-pub["profundidade_max"], ls="--", c="C2", label="profundidade máxima (prospecto)")
plt.axhline(pub["altura_corte_max"], ls="--", c="C3", label="altura de corte máxima (prospecto)")
plt.gca().set_aspect("equal"); plt.xlabel("x [m] (a partir do centro de giro)"); plt.ylabel("z [m] (solo = 0)")
plt.legend(fontsize=8, loc="lower left"); plt.title("Envelope de trabalho do dente"); plt.show()

_, itens, tabela, _ = metricas(f)
print(f"{'grandeza':48s} {'prospecto':>10s} {'modelo':>10s} {'erro':>7s}")
for grupo, nome, publicado, modelado in itens:
    print(f"{nome:48s} {publicado:10.4g} {modelado:10.4g} {(modelado - publicado)/publicado*100:+6.1f}%")
""")
nb.md(r"""
Todos os erros ficam abaixo de 3%, sem que esses números tenham entrado na geometria.

Antes de medir os desenhos, a ficha tinha pinos **ajustados** por mínimos quadrados (`ferramentas/ajusta_geometria.py`) às mesmas faixas, forças e tabela de elevação, e também acertava tudo com erro de ~3%. Só que o ressalto do cilindro da lança estava **1,3 m** fora do lugar. O ajuste tinha **mais incógnitas do que dados**: várias geometrias diferentes reproduzem o mesmo prospecto, e o ajuste escolhe uma delas com "palpites fracos" (*priors*). É o problema da **identificabilidade**: acertar os resultados não prova que o modelo está certo.

🟡 **Exercício 4.1.** A largura angular da faixa do braço não é determinada pelo prospecto. Use `f.alterar("geometria.pinos.cil_braco_base", [x, z])` para deslocar 5 cm o pino da base do cilindro do braço e veja quais grandezas da tabela mudam. Quais dados de medição resolveriam a ambiguidade?
""")

# =====================================================================
nb.md(r"""
## 5. Forças de escavação (ISO 6015)

A ISO 6015 define as forças de escavação como a força **na ponta do dente**, tangente ao arco do dente, com a pressão de **alívio** no cilindro:
- **caçamba** (*breakout*): só o cilindro da caçamba age, e o raio é o do pino da caçamba ao dente;
- **braço** (*tearout*): só o cilindro do braço age, e o raio vai do pino da lança-braço ao dente.

$$F_{\text{ISO}} = \frac{p_{\text{alívio}}\,A_{\text{pistão}}\,\max|\ell(\theta)|}{r} .$$
""")
nb.code(r"""
F = v.forcas_iso6015()
for k in ("cacamba", "braco"):
    print(f"{k:8s}: modelo {F[k]/1e3:6.1f} kN | prospecto {f[f'validacao.forcas_iso6015.{k}']/1e3:6.1f} kN")
""")
nb.md(r"""
🟢 **Exercício 5.1.** Refaça a conta da caçamba "à mão" com os números de `g.cilindros["cacamba"]`, o máximo de `g.braco_alavanca("cacamba")` e o raio `f["validacao.forcas_iso6015.raio_cacamba"]`.

🚜 A força de escavação **não** é a força que a caçamba aplica no solo durante o trabalho: é um número de catálogo, numa pose padronizada. Na operação real, a máquina pode tombar ou escorregar antes de chegar a ela (Notebook 5).
""")

# =====================================================================
nb.md(r"""
## 6. Estabilidade estática e capacidade de elevação (ISO 10567)

A tabela de elevação do prospecto diz quanto a máquina levanta, pendurado no pino da caçamba (sem caçamba), em cada **raio** e **altura**. Cada valor é o **menor** de dois limites:
- **75% da carga de tombamento**: a carga que faz a soma de momentos em torno da **linha de tombamento** se anular;
- **87% da capacidade hidráulica**: a carga que leva um cilindro à pressão de alívio.

🔰 **Linha de tombamento.** Com o implemento para a frente, a máquina tomba em torno da borda da esteira em contato, a $L_c/2$ do centro (rolete dianteiro). De lado, em torno da borda da esteira, a meia bitola. A carga de tombamento é

$$W_{\text{tomb}} = \frac{\sum_i m_i\,(d - x_i)}{R - d},$$

com $d$ a distância da linha de tombamento ao centro de giro, $x_i$ a posição horizontal do centro de massa de cada corpo e $R$ o raio da carga.
""")
nb.code(r"""
raio, altura = 6.0, 1.5
tomb, cap = v.elevacao(raio, altura, transversal=False)
print(f"raio {raio} m, altura {altura} m, para a frente:")
print(f"  carga de tombamento {tomb:7.0f} kg -> 75% = {0.75*tomb:6.0f} kg")
print(f"  capacidade hidráulica {cap:5.0f} kg -> 87% = {0.87*cap:6.0f} kg")
print(f"  valor da tabela (modelo): {min(0.75*tomb, 0.87*cap):.0f} kg, limitado por "
      f"{'hidráulica' if 0.87*cap < 0.75*tomb else 'tombamento'}")

tab = np.array([(r["raio"], r["altura"], r["tabela"], r["modelo"], r["lado"] == "transversal") for r in tabela])
erro = (tab[:, 3] - tab[:, 2])/tab[:, 2]*100
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for lado, mk in ((0, "o"), (1, "s")):
    s = tab[:, 4] == lado
    ax[0].scatter(tab[s, 2], tab[s, 3], marker=mk, label=["para a frente", "de lado"][lado])
lim = [0, tab[:, 2:4].max()*1.05]
ax[0].plot(lim, lim, "k--", lw=1); ax[0].set_xlabel("prospecto [kg]"); ax[0].set_ylabel("modelo [kg]")
ax[0].legend(); ax[0].set_title("Tabela de elevação ISO 10567")
sc = ax[1].scatter(tab[:, 0], tab[:, 1], c=erro, cmap="coolwarm", vmin=-10, vmax=10, s=40)
plt.colorbar(sc, ax=ax[1], label="erro [%]"); ax[1].set_xlabel("raio [m]"); ax[1].set_ylabel("altura [m]")
ax[1].set_title("Erro por ponto"); plt.tight_layout(); plt.show()
print(f"erro absoluto mediano: {np.median(np.abs(erro)):.1f}% em {len(erro)} pontos")
""")
nb.md(r"""
**Um dado usado, outro conferido.** Os 23 pontos limitados por tombamento são verificação independente: só as massas foram ajustadas a eles. Os 22 pontos limitados pela hidráulica **foram usados** para posicionar a base do cilindro da lança, que fica atrás da cabine e o desenho deixa incerta em uns 10 cm. Com a base do desenho, o erro mediano desses pontos era de 7% (máximo de 21%, e em quatro pontos o limite apontado era o errado); com a base baixada 11 cm, ficou em 1,6%, e o limite (hidráulica ou tombamento) passou a coincidir com o do prospecto em quase todos os pontos. A faixa de ângulos da lança não mudou: o comprimento recolhido do cilindro foi refeito para a nova base.

Com o implemento **de lado**, a linha de tombamento fica mais perto (meia bitola, 1,1 m, contra metade do comprimento em contato, 1,7 m) e a capacidade cai: é o lado perigoso.

🟢 **Exercício 6.1.** Para o ponto (6 m, 1,5 m), calcule a carga de tombamento **de lado** e compare.

🟡 **Exercício 6.2.** Aumente o contrapeso em 10% (`f.alterar("massas.corpos.giro.componentes.1.massa", ...)` e um novo `Validador`) e veja quanto sobe a capacidade a 6 m. Por que os pontos limitados pela hidráulica não mudam?

🔴 **Exercício 6.3.** A tabela é **estática**. Com `sim.carregar(..., carga=...)` e o controle do Notebook 3, gire a máquina com a carga da tabela a 6 m e veja a margem que sobra. Por que a norma usa só 75% da carga de tombamento?
""")

# =====================================================================
nb.md(r"""
## 7. Caça aos erros: dinâmica gerada por IA

Ao preparar esta série, pedimos a um assistente de IA (Gemini) um "Newton-Euler em dual quaternions" para escavadeira. O código **não executava** (chamadas erradas da biblioteca `dqrobotics`), e, depois de corrigido para executar, tinha erros de física (detalhes em `referencias/estudo_referencias.md`). Os trechos abaixo foram **reescritos** por nós em NumPy para reproduzir **dois tipos de erro** que encontramos, sem depender daquela biblioteca. Validar código gerado por IA é uma competência profissional hoje.

**Trecho A: dinâmica inversa.** A cinemática está certa; procure o erro na recursão.
""")
nb.code(r"""
def rnea_ia(mod, th, thd, thdd):
    Qs, ps, zs = mod.cinematica(th)
    n = mod.n
    w = np.zeros(3); dw = np.zeros(3); a_o = -mod.g; p_prev = np.zeros(3)
    F, N, cm = [None]*n, [None]*n, [None]*n
    for i, b in enumerate(mod.c):
        r = ps[i] - p_prev
        a_o = a_o + np.cross(dw, r) + np.cross(w, np.cross(w, r))
        z = Q.rotate(Qs[i], np.array([0.0, 0.0, 1.0]))      # eixo da junta
        dw = dw + z*thdd[i] + np.cross(w, z*thd[i])
        w = w + z*thd[i]
        rc = Q.rotate(Qs[i], b.c)
        a_c = a_o + np.cross(dw, rc) + np.cross(w, np.cross(w, rc))
        Iw = lambda x, Qi=Qs[i], I=b.Ic: Q.rotate(Qi, I @ Q.rotate_inv(Qi, x))
        F[i], N[i], cm[i] = b.m*a_c, Iw(dw) + np.cross(w, Iw(w)), rc
        p_prev = ps[i]
    tau = np.zeros(n); f_ = np.zeros(3); nn = np.zeros(3)
    for i in reversed(range(n)):
        dlt = (ps[i+1] - ps[i]) if i + 1 < n else np.zeros(3)
        nn = N[i] + np.cross(cm[i], F[i]) + nn + np.cross(dlt, f_)
        f_ = F[i] + f_
        tau[i] = Q.rotate(Qs[i], np.array([0.0, 0.0, 1.0])) @ nn
    return tau

th, thd = np.array([0.3, 0.2, -0.4, 0.5]), np.array([0.5, 0.1, 0.2, -0.3])
print("IA  :", (rnea_ia(modelo, th, thd, np.zeros(4))/1e3).round(2), "kN·m")
print("nós :", (modelo.rnea(th, thd, np.zeros(4))/1e3).round(2), "kN·m")
""")
nb.md(r"""
🟡 **Exercício 7.1.** Os torques da IA saem praticamente **nulos**, embora a lança segure o peso do implemento (−172 kN·m no nosso modelo). Encontre o erro e corrija; com a correção, a diferença para `modelo.rnea` deve ser zero. Dica: em que referencial está o eixo de cada junta (`b.a`)? No código original, que usava parâmetros de Denavit-Hartenberg, o mesmo tipo de erro aparecia no **giro**: o eixo da junta $i$ é $z_{i-1}$, não $z_i$.

**Trecho B: tombamento.** A IA calculou a carga de tombamento pelo momento no **pino do pé da lança**.
""")
nb.code(r"""
def carga_tombamento_ia(v, raio, altura):
    m, d = v.m, v.d
    t1, t2 = v._pose_elevacao(raio, altura)
    mujoco.mj_resetData(m, d)
    d.qpos[m.jnt_qposadr[m.joint("lanca").id]] = t1
    d.qpos[m.jnt_qposadr[m.joint("braco").id]] = t2
    sim.fechar_cadeia(m, d); mujoco.mj_forward(m, d)
    x_pe = v.g.pinos["pe_lanca"][0]                          # pé da lança (giro a 0°)
    implemento = [m.body(n).id for n in ("lanca", "braco", "balancim", "biela")]
    momento = sum(m.body_mass[i]*(d.xipos[i, 0] - x_pe) for i in implemento)
    contrapeso = m.body_mass[m.body("giro").id]*(x_pe - d.xipos[m.body("giro").id, 0])
    return (contrapeso - momento)/(raio - x_pe)

print(f"IA : {carga_tombamento_ia(v, 6.0, 1.5):7.0f} kg")
print(f"nós: {v.elevacao(6.0, 1.5, False)[0]:7.0f} kg")
""")
nb.md(r"""
🟡 **Exercício 7.2.** Liste o que falta ou está errado no trecho B (há pelo menos três problemas físicos). Dica: em torno de que linha a máquina gira quando tomba, e quais massas entram na soma?

🔴 **Exercício 7.3.** O trecho B só vale com a máquina **parada**. Escreva o critério dinâmico: a reação do solo precisa ficar dentro do polígono de apoio das esteiras (ponto de momento zero, ZMP). Por que ele também falha quando a máquina já começou a tombar, e o chassi vira um corpo livre como no Notebook 1?
""")

# =====================================================================
nb.md(r"""
## 8. Resumo e próximos passos

| Conceito | Onde está | Conferido contra |
|---|---|---|
| Newton-Euler recursivo em quaternions | `escavadeira/rnea.py` | MuJoCo, erro ~$10^{-15}$ |
| Ficha da máquina, com a fonte de cada número | `modelos/fichas/volvo_ec200d.json` | prospecto da EC200D |
| Trabalho virtual $F = \tau/\ell$ e quadrilátero da caçamba | `escavadeira/geometria.py` | restrições do MuJoCo |
| Pinos medidos nos desenhos do prospecto | `ferramentas/mede_prospecto.py` | três vistas concordam em ~4 cm |
| Faixas de trabalho, forças ISO 6015, dimensões de transporte | `escavadeira/validacao.py` | prospecto, erro ≤ 3% |
| Estabilidade estática e tabela ISO 10567 | `Validador.elevacao` | prospecto, erro mediano ~3% |

**Notebook 3:** a força nos cilindros vem do **óleo**. Bombas com limite de potência, válvulas com zona morta, histerese e tempo morto, compressibilidade, cavitação e alívio: o que separa o modelo "servo" ideal da máquina real.

---
*Referências:* B. Graf, *Quaternions and Dynamics*, arXiv:0811.2889 (2007) · R. Featherstone, *Rigid Body Dynamics Algorithms*, Springer (2008) · ISO 6015 (forças de escavação) e ISO 10567 (capacidade de elevação de escavadeiras hidráulicas) · prospecto da Volvo EC200D (Volvo Construction Equipment) · E. Todorov et al., *MuJoCo*, IROS 2012.
""")

if __name__ == "__main__":
    import pathlib
    raiz = pathlib.Path(__file__).resolve().parent.parent
    nb.salvar(raiz / "colab" / "02_multicorpo.ipynb", "colab")
    nb.salvar(raiz / "local" / "02_multicorpo.ipynb", "local")
    print("gerados: colab/02_multicorpo.ipynb, local/02_multicorpo.ipynb")
