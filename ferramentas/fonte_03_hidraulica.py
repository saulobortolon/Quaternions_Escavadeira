"""Fonte do Notebook 3 — Hidráulica e não linearidades."""
from notebook_util import Notebook, setup_colab, SETUP_LOCAL

nb = Notebook("03 — Hidráulica e não linearidades")

# =====================================================================
nb.md(r"""
# Notebook 3 — Hidráulica e não linearidades
### Do joystick ao cilindro: válvulas, bombas, óleo compressível e atrito na Volvo EC200D

**Série *Quaternions_Escavadeira*:** treinador virtual de operação de escavadeiras.

| # | Notebook | Pergunta central |
|---|---|---|
| 1 | Quaternions e dinâmica de rotação | Como descrever e integrar rotações 3D sem singularidades? |
| 2 | Modelo multicorpo e parametrização realista | Que forças o braço exige, e quanto a máquina levanta antes de tombar? |
| **3** | **Hidráulica e não linearidades** | **Como o óleo, as válvulas e as bombas mudam o movimento?** |
| 4 | Objetos discretos | Como pegar, levantar e soltar toras e pedras? |
| 5 | Escavação em argila e areia | Como cortar o solo, encher a caçamba e carregar o caminhão? |
| 6 | Treinador virtual | Como avaliar a operação de um aluno-operador? |
| 7 | Dual-quaternions: descarga em movimento | Como coordenar três referenciais que se movem ao mesmo tempo? |

**Pré-requisitos:** Notebook 2 (ficha da EC200D, cilindros, trabalho virtual). Ajuda ter visto mecânica dos fluidos (Bernoulli) e sistemas de 1ª e 2ª ordem; os 🔰 revisam o necessário.

---
#### O que muda neste notebook
Nos Notebooks 1, 2 e 7, cada cilindro foi um **servo de posição**: o joystick pede uma velocidade, uma referência de comprimento avança, e uma mola-amortecedor puxa o pistão para ela. É rápido e estável, mas esconde quase tudo o que o operador sente na máquina real:

| O operador sente… | Causa física | Seção |
|---|---|---|
| a máquina "demora" a responder | tempo morto e atrasos da pilotagem hidráulica | 2 |
| o começo do curso do joystick não faz nada | zona morta (sobreposição do carretel) | 2 |
| a lança "balança" ao parar | o óleo é uma mola | 4 |
| com carga pesada, tudo fica lento | limite de potência do motor diesel | 5 |
| mexer três alavancas juntas divide a velocidade | divisão de vazão das bombas | 5 |
| a lança desce mais rápido do que sobe | carga que puxa, cavitação | 6 |
| a lança cai devagar parada | vazamento interno | 6 |
| o giro "ricocheteia" ao frear | mola de óleo do motor de giro, válvula antirricochete | 7 |
| um tranco no começo do movimento | atrito estático (Stribeck) | 8 |

O modelo usado aqui é o **modelo de pressões** de `escavadeira/hidraulica.py`, que segue Jaiswal et al. (2024): as pressões das câmaras de cada cilindro são variáveis de estado, integradas junto com a mecânica do MuJoCo. Na seção 4 mostramos que o servo dos outros notebooks é a **linearização** deste modelo.

Marcações: 🔰 nivelamento · exercícios 🟢 básico, 🟡 intermediário, 🔴 avançado · 🚜 na escavadeira.
""")

nb.md("## 0. Preparação do ambiente")
nb.code(setup_colab(), so="colab")
nb.code(SETUP_LOCAL, so="local")
nb.code(r"""
import numpy as np
import matplotlib.pyplot as plt
from escavadeira import sim            # primeiro: escolhe o backend gráfico do MuJoCo
from escavadeira.ficha import carregar_ficha
from escavadeira.mjcf import GeradorMJCF
from escavadeira.comando import CadeiaComando, curva_vazao, FUNCOES
from escavadeira.hidraulica import modulo_efetivo
import mujoco
import mediapy as media
np.set_printoptions(precision=4, suppress=True)
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": 0.3})
FICHA = "volvo_ec200d"
f = carregar_ficha(FICHA)
DT = 0.002
POSE = {"lanca": -7, "braco": 25, "cacamba": 78}      # meio dos cursos, implemento no ar

def preparar(modo="pressao", ficha=FICHA, carga=0.0, pose=POSE):
    # máquina parada, implemento no ar (a caçamba não toca o chão), 0,5 s para assentar
    m, d = sim.carregar(ficha=ficha, hidraulica=modo, angulos_deg=pose, carga=carga, cacamba_no_solo=False)
    c = sim.criar_controle(m, d, ficha=ficha)
    for _ in range(250):
        c.aplicar([0, 0, 0, 0], DT)
        mujoco.mj_step(m, d)
    return m, d, c

def rodar(m, d, c, joystick, T):
    # joystick(t) -> [giro, lança, braço, caçamba]; devolve o histórico
    H = {k: [] for k in ("t", "x", "v", "pa", "pb", "p_bomba", "Q_bomba", "q_reg", "u")}
    for n in range(int(round(T/DT))):
        t = n*DT
        c.aplicar(joystick(t), DT)
        mujoco.mj_step(m, d)
        H["t"].append(t); H["x"].append(c.posicoes()); H["v"].append(c.velocidades())
        if hasattr(c, "p"):
            H["pa"].append(c.p[:, 0].copy()); H["pb"].append(c.p[:, 1].copy())
            H["p_bomba"].append(c.p_bomba); H["Q_bomba"].append(c.Q_bomba); H["q_reg"].append(c.q_reg.copy())
        if getattr(c, "cadeia", None) is not None:
            H["u"].append(c.cadeia.x_carretel.copy())
    return {k: np.array(v) for k, v in H.items()}
""")

# =====================================================================
nb.md(r"""
## 1. Do joystick ao cilindro: a arquitetura da EC200D

🚜 O circuito da Volvo EC200D, simplificado:

```
 joystick ──(pilotagem hidráulica 3,9 MPa)──► carretel da válvula de controle
                                                     │
 motor diesel 115 kW ─► 2 bombas de pistões ─────────┤ load sensing:
                        (2 × 200 L/min)              │ bomba = maior carga + 2 MPa
                                                     ▼
                          ┌──────────── compensador + carretel ────────────┐
                          ▼               ▼               ▼                ▼
                    motor de giro   cil. da lança (2)  cil. do braço  cil. da caçamba
                                                     │
                                   alívio 32,4 MPa (giro: 28,4) e anticavitação
```

* **Pilotagem hidráulica.** O joystick não move o carretel diretamente: ele abre uma pequena válvula redutora que manda óleo a 3,9 MPa para a ponta do carretel. Essa linha piloto tem **atraso**.
* **Carretel de centro fechado.** No neutro, as duas câmaras do cilindro ficam **fechadas**: o cilindro trava, preso pelo óleo.
* **Load sensing (LS).** A bomba ajusta o seu deslocamento para manter a pressão de saída um pouco acima (a *margem*, ≈ 2 MPa) da **maior** pressão de carga entre as funções acionadas. Um **compensador** antes de cada carretel faz a vazão depender só da abertura, não da carga.
* **Duas bombas e confluxo.** São duas bombas iguais, P1 e P2, cada uma com o seu load sensing. No modelo, P1 alimenta a lança e a caçamba, P2 o braço e o giro. A lança e o braço recebem também a outra bomba (**confluxo**), metade da vazão de cada uma.
* **Prioridades.** A lança subindo tem prioridade sobre o braço em P1, e o giro sobre o braço em P2: o braço só recebe o que sobra. Entre funções de mesma prioridade, todas recebem a mesma fração do que pediram (como na válvula LUDV).
* **Limite de potência.** O motor diesel tem 115 kW. As bombas reduzem a vazão quando $p_1Q_1 + p_2Q_2$ chega ao que o motor dá (controle de potência total).
* **Alívio e anticavitação.** Uma válvula abre se a pressão passa do limite; outra deixa entrar óleo do tanque se a pressão cai a zero.

O prospecto da Volvo confirma o confluxo e as prioridades (lança, braço, giro), mas não diz qual bomba alimenta qual carretel: a divisão acima é uma **hipótese** da ficha (seção `hidraulica.circuito`), típica de escavadeiras desta classe. A **regeneração** da lança e do braço está na seção 6. Ainda faltam as válvulas de retenção da lança e as folgas (seção 11).

> 🔰 **Nivelamento: pressão, vazão e potência.**
> * Pressão $p$ [Pa = N/m²]: 1 MPa = 10 bar ≈ 10 kgf/cm². A força num pistão de área $A$ é $F = pA$.
> * Vazão $Q$ [m³/s]: 1 L/min = $1{,}667\cdot10^{-5}$ m³/s. A velocidade de um pistão é $v = Q/A$.
> * Potência hidráulica $P = p\,Q$ (de $P = Fv = pA\cdot Q/A$).
> * Orifício (Bernoulli com perda): $Q = C_d A_o\sqrt{2\Delta p/\rho}$. A vazão cresce com a **raiz** da queda de pressão.
> * Cilindro **diferencial**: a câmara do pistão (lado $a$) tem área $A_a$; a do lado da haste, $A_b = A_a - A_{\text{haste}} < A_a$. Com a mesma vazão, o recolhimento é mais rápido e o avanço tem mais força.
""")
nb.code(r"""
g = GeradorMJCF(f).g                        # geometria 2D (Notebook 2)
Qb = f["hidraulica.bombas.vazao_max"]
nb_bombas = f["hidraulica.bombas.quantidade"]
P_motor = f["hidraulica.bombas.potencia_motor"]*f["hidraulica.bombas.rendimento_global"]
print(f"bombas: {nb_bombas} × {Qb*6e4:.0f} L/min; alívio {f['hidraulica.bombas.pressao_alivio']/1e6:.1f} MPa; "
      f"potência disponível {P_motor/1e3:.0f} kW")
print(f"{'função':8s} {'n':>2s} {'A_a (cm²)':>10s} {'A_b (cm²)':>10s} {'bombas':>7s} {'v_avanço (m/s)':>15s} {'F_máx (kN)':>11s}")
for fn in ("lanca", "braco", "cacamba"):
    c = g.cilindros[f[f"hidraulica.funcoes.{fn}.cilindro"]]
    Aa, Ab = c["n"]*c["A_cab"], c["n"]*c["A_haste"]
    nbf = f[f"hidraulica.funcoes.{fn}.bombas"]
    p_al = f[f"hidraulica.funcoes.{fn}.pressao_alivio"]
    print(f"{fn:8s} {c['n']:2d} {1e4*Aa:10.1f} {1e4*Ab:10.1f} {nbf:7d} {nbf*Qb/Aa:15.3f} {p_al*Aa/1e3:11.0f}")

p_al = f["hidraulica.bombas.pressao_alivio"]
print(f"\nvazão total no alívio: p·Q = {p_al*nb_bombas*Qb/1e3:.0f} kW  >  {P_motor/1e3:.0f} kW disponíveis")
print(f"vazão máxima que o motor sustenta no alívio: {P_motor/p_al*6e4:.0f} L/min")
""")
nb.md(r"""
A última linha já mostra a principal não linearidade da máquina: as bombas dão 400 L/min, mas só em pressão baixa. Com 32,4 MPa, o motor diesel sustenta menos de metade disso. Uma lança carregada sobe mais devagar que uma vazia (seção 5).

#### Exercícios
* 🟢 **1.1** Com os dados acima, calcule a velocidade de **recolhimento** de cada cilindro com a mesma vazão, $v = Q/A_b$. Quantas vezes ela é maior que a de avanço?
* 🟢 **1.2** Qual a pressão no cilindro da lança para segurar uma força de 200 kN (Notebook 2, §4)? E a potência para movê-la a 0,1 m/s?
* 🟡 **1.3** Converta para bar, L/min e cv os números da tabela acima. Por que os catálogos de máquinas preferem essas unidades?
""")
nb.code(r"""
# Espaço para os exercícios 1.1 – 1.3
""")

# =====================================================================
nb.md(r"""
## 2. A cadeia de comando: zona morta, histerese e tempo morto

Entre a mão do operador e a abertura do carretel, `escavadeira/comando.py` aplica, nesta ordem:

| Etapa | Modelo | Valor (ficha) | De onde vem |
|---|---|---|---|
| histerese | operador *play* de meia largura $w$ | 4% do curso (giro 3%) | atrito do carretel e da válvula piloto |
| tempo morto | atraso puro $T_m$ | 0,15 s (faixa 0,1–0,6) | Yamamoto et al. (2025), escavadeira de 13 t |
| linha piloto | 1ª ordem, $\tau_p$ | 50 ms | óleo de pilotagem até a ponta do carretel |
| carretel | 1ª ordem, $\tau_c$ | 12 ms | massa e mola do carretel |
| zona morta | sobreposição do carretel | 5% (giro 4%) | o carretel anda antes de abrir passagem |
| característica de vazão | curva $q(u)$ | linear | desenho das ranhuras do carretel (seção 3) |

> 🔰 **Nivelamento: o operador *play* (histerese).** A saída $y$ só se move quando a entrada $u$ se afasta mais de $w$: se $u > y + w$, então $y = u - w$; se $u < y - w$, então $y = u + w$; senão $y$ fica parado. É o modelo de uma folga: um pino numa fenda de largura $2w$.

Vamos excitar a cadeia do braço com um degrau e com uma onda triangular lenta.
""")
nb.code(r"""
def cadeia(sinal, T, ficha=f, k=2):
    # resposta da cadeia de comando da função k a um sinal de joystick
    cad = CadeiaComando(ficha, DT)
    t = np.arange(0, T, DT)
    saida = np.array([cad.passo(np.eye(4)[k]*sinal(tt))[k] for tt in t])
    return t, np.array([sinal(tt) for tt in t]), saida

fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8))
t, u, y = cadeia(lambda t: 0.6*(t > 0.2), 1.0)
a1.plot(t, u, "k--", label="joystick")
a1.plot(t, y, label="abertura do carretel")
T_m = f["comando.tempo_morto"]
a1.axvspan(0.2, 0.2 + T_m, color="C3", alpha=0.15, label=f"tempo morto {T_m:.2f} s")
i63 = np.argmax(y >= 0.63*y[-1])
a1.set(xlabel="t (s)", ylabel="fração", title="degrau de 60% no braço")
a1.legend(loc="lower right", fontsize=8)
print(f"abertura chega a 63% do final em {t[i63] - 0.2:.3f} s depois do degrau; "
      f"final = {y[-1]:.3f}")
w, zm = f["comando.histerese"], f["comando.zona_morta"]
print(f"esperado: a histerese tira w = {w}, a zona morta tira {zm} e reescala: (0,6 − {w} − {zm})/(1 − {zm}) = {(0.6 - w - zm)/(1 - zm):.3f}")

lenta = lambda t: 0.3*np.sin(2*np.pi*t/40)          # 40 s por ciclo: os atrasos quase não aparecem
t, u, y = cadeia(lenta, 60.0)
a2.plot(u[t > 10], y[t > 10])
a2.set(xlabel="joystick", ylabel="abertura do carretel", title="onda lenta: zona morta + histerese")
a2.axvspan(-0.05, 0.05, color="0.85", label="±zona morta")
a2.legend(fontsize=8)
plt.tight_layout(); plt.show()
""")
nb.md(r"""
À esquerda, nada acontece durante o tempo morto; depois a abertura segue as duas 1ªs ordens em série (piloto e carretel). À direita, o laço: subindo, o carretel só abre com o joystick além de zona morta + histerese; descendo, fecha antes. O operador sente isso como **folga na alavanca**.

🚜 **Por que o tempo morto importa no treinador?** Um operador que reage a algo que vê só começa a corrigir 0,15 s (máquina nova) a 0,6 s (máquina mais velha, óleo frio) depois. Para movimentos finos, como nivelar ou encaixar uma tora, isso gera **oscilação induzida pelo operador**, como no "PIO" da aviação.

#### Exercícios
* 🟢 **2.1** Troque `T_m` com `f.alterar("comando.tempo_morto", 0.5)` e repita o degrau. O que muda na forma da resposta, além do deslocamento?
* 🟡 **2.2** A ficha exige histerese < zona morta. Faça histerese 0,08 e zona morta 0,03 e veja a abertura com o joystick **de volta a zero** depois de ir a +0,3. Por que isso seria perigoso?
* 🔴 **2.3** Modele um operador como um controlador proporcional que tenta levar o braço a um ângulo alvo, com o seu próprio atraso de reação de 0,25 s, somado ao tempo morto da máquina. Ache o maior ganho sem oscilação para $T_m$ = 0,15 e 0,6 s.
""")
nb.code(r"""
# Espaço para os exercícios 2.1 – 2.3
""")

# =====================================================================
nb.md(r"""
## 3. Característica de vazão da válvula

O carretel tem ranhuras usinadas que definem como a área de passagem cresce com o curso. Jaiswal et al. (2024, Fig. 3) compararam três formas no seu jogo de treinamento:

* **linear** $q = u$;
* **abertura rápida** $q = 1 - (1-u)^{4{,}5}$: muita vazão logo no começo, resposta brusca;
* **igual porcentagem** $q = (R^u - 1)/(R - 1)$, $R = 20$: pouca vazão no começo, controle fino.
""")
nb.code(r"""
formas = {"abertura_rapida": "abertura rápida", "linear": "linear", "igual_porcentagem": "igual porcentagem"}
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8))
uu = np.linspace(0, 1, 200)
for chave, nome in formas.items():
    fx = f.alterar("comando.caracteristica_vazao.forma", chave)
    a1.plot(100*uu, 100*curva_vazao(fx)(uu), label=nome)
    m, d, c = preparar(ficha=fx)
    H = rodar(m, d, c, lambda t: [0, min(t/1.5, 1.0), 0, 0], 2.0)
    a2.plot(H["t"], 1e3*H["v"][:, 1], label=nome)
a1.set(xlabel="abertura do carretel (%)", ylabel="vazão relativa (%)", title="Fig. 3 de Jaiswal et al.")
a2.set(xlabel="t (s): joystick da lança em rampa 0 → 100% em 1,5 s", ylabel="velocidade do pistão (mm/s)",
       title="resposta da lança (modelo de pressões)")
a1.legend(fontsize=8); a2.legend(fontsize=8)
plt.tight_layout(); plt.show()
""")
nb.md(r"""
#### Exercícios
* 🟢 **3.1** Para cada curva, que fração do curso do joystick dá 10% da velocidade máxima? Qual você escolheria para **nivelar um terreno**? E para **cavar rápido**?
* 🟡 **3.2** A ficha aceita `mistura` entre 0 e 1 (da reta à forma escolhida), como o controle deslizante do jogo de Jaiswal et al. Faça um gráfico da vazão para mistura 0; 0,5 e 1 na abertura rápida.
""")
nb.code(r"""
# Espaço para os exercícios 3.1 – 3.2
""")

# =====================================================================
nb.md(r"""
## 4. O óleo é uma mola: pressões nas câmaras

Cada câmara é um **volume concentrado**. Conservando a massa de óleo com $\rho\,\mathrm{d}V = -V\,\mathrm{d}\rho$ e a definição do módulo volumétrico $\beta = \rho\,\mathrm{d}p/\mathrm{d}\rho$:
$$ \dot p = \frac{\beta}{V}\left(\sum Q - \dot V\right) \qquad\text{(Jaiswal et al., eq. 12)} $$

Para o cilindro, com o pistão na posição $x$ (comprimento do cilindro):
$$ V_a = V_0 + A_a(x - x_{\min}),\quad \dot p_a = \frac{\beta}{V_a}(Q_a - A_a\dot x);\qquad V_b = V_0 + A_b(x_{\max} - x),\quad \dot p_b = \frac{\beta}{V_b}(Q_b + A_b\dot x) $$
$$ F = p_a A_a - p_b A_b \qquad\text{(eq. 17)} $$

> 🔰 **Nivelamento: módulo volumétrico.** $\beta$ diz quanto a pressão sobe quando se comprime o óleo: $\Delta p = \beta\,\Delta V/V$. Para óleo mineral sem ar, $\beta \approx$ 1,4–1,8 GPa; com um pouco de ar dissolvido cai para ~1 GPa. As **mangueiras** incham com a pressão e ficam em série com o óleo (eq. 13):
> $$ \frac{1}{\beta_{\text{ef}}} = \frac{1}{\beta_{\text{óleo}}} + \frac{V_0/V}{\beta_{\text{mangueira}}}. $$

**A mola de óleo.** Com o carretel no neutro, $Q_a = Q_b = 0$. Derivando $F$:
$$ \dot F = A_a\dot p_a - A_b\dot p_b = -\underbrace{\left(\frac{\beta A_a^2}{V_a} + \frac{\beta A_b^2}{V_b}\right)}_{k}\dot x. $$
O cilindro parado é uma **mola** de rigidez $k$. Com o carretel aberto e a entrada compensada, $Q_a = A_a v_{\text{cmd}}$ e (com a saída livre) $\dot F \approx k\,(v_{\text{cmd}} - \dot x)$. Integrando,
$$ F = k\,(x_{\text{ref}} - x),\qquad \dot x_{\text{ref}} = v_{\text{cmd}}. $$
**É exatamente o servo de posição dos Notebooks 1, 2 e 7** (`sim.ControleTaxa`): a referência avança com a vazão, e a "mola do servo" é a mola de óleo. O servo é a linearização do modelo de pressões em torno de um ponto, com $k$ calculado a meio curso. O amortecimento `kv` do servo é um ajuste ($\zeta$ = 0,25 na ficha), não vem da física.
""")
nb.code(r"""
ger = GeradorMJCF(f)
beta_o, beta_m = f["hidraulica.fluido.modulo_volumetrico"], f["hidraulica.fluido.modulo_mangueiras"]
print(f"β óleo = {beta_o/1e9:.1f} GPa, β mangueiras = {beta_m/1e9:.1f} GPa")
for fn in ("lanca", "braco", "cacamba"):
    c = g.cilindros[fn]
    V0 = f[f"hidraulica.funcoes.{fn}.volume_morto"]
    y = c["curso"]/2                                  # meio curso
    Va, Vb = V0 + c["A_cab"]*y, V0 + c["A_haste"]*(c["curso"] - y)
    ba, bb = modulo_efetivo(f, V0, Va), modulo_efetivo(f, V0, Vb)
    k = c["n"]*(ba*c["A_cab"]**2/Va + bb*c["A_haste"]**2/Vb)
    k_oleo = c["n"]*beta_o*(c["A_cab"]**2/Va + c["A_haste"]**2/Vb)
    print(f"{fn:8s} V_a = {1e3*Va:5.1f} L, V_b = {1e3*Vb:5.1f} L, β_ef = {ba/1e9:.2f}/{bb/1e9:.2f} GPa  "
          f"k = {k/1e6:5.1f} MN/m (só óleo: {k_oleo/1e6:5.1f}; no modelo servo: {ger.rigidez_cilindro(fn)/1e6:5.1f})")
""")
nb.md(r"""
A massa efetiva vista por cada cilindro (Notebook 2, $1/m_{\text{ef}} = J P J^\top$, com $P$ a inversa da matriz de massa projetada nas restrições do quadrilátero) dá a frequência natural da mola de óleo, $f_n = \frac{1}{2\pi}\sqrt{k/m_{\text{ef}}}$. Mas **qual** massa efetiva? Depende do que as outras juntas fazem:
* com o braço e a caçamba **livres**, eles "dobram" quando a lança acelera, e a lança sente pouca massa;
* com as câmaras deles **fechadas** (joysticks no neutro), eles se movem com a lança como um corpo só, e toda a massa do implemento e da carga pesa no braço de alavanca.

Vamos medir: levantamos a lança com 3 t na caçamba por 0,6 s e soltamos o joystick. O carretel fecha e a carga fica pendurada na mola de óleo.
""")
nb.code(r"""
m, d, c = preparar(carga=3000)
mef_livre = ger.massas_efetivas(m, d)["lanca"]
mef = ger.massas_efetivas(m, d, travar_outros=True)["lanca"]
x0 = c.posicoes()[1]
Va, Vb = c.volumes(c.posicoes())
k_aqui = c.Aa[1]**2/Va[1]/(1/c.beta + (c.V0[1]/Va[1])/c.beta_m) + c.Ab[1]**2/Vb[1]/(1/c.beta + (c.V0[1]/Vb[1])/c.beta_m)
fn_teo = np.sqrt(k_aqui/mef)/(2*np.pi)
fn_livre = np.sqrt(k_aqui/mef_livre)/(2*np.pi)
H = rodar(m, d, c, lambda t: [0, 1.0 if t < 0.6 else 0, 0, 0], 3.0)

# frequência medida: cruzamentos da pressão p_a pela média, depois de o carretel fechar
sel = H["t"] > 1.0
pa = H["pa"][sel, 1]; tt = H["t"][sel]
z = tt[np.where(np.diff(np.sign(pa - pa[-250:].mean())) != 0)[0]]
fn_med = 1/(2*np.mean(np.diff(z)[:6]))
print(f"k = {k_aqui/1e6:.1f} MN/m no curso atual")
print(f"massa efetiva na lança: {mef_livre/1e3:.0f} t com braço e caçamba livres -> f_n = {fn_livre:.2f} Hz")
print(f"                        {mef/1e3:.0f} t com braço e caçamba travados -> f_n = {fn_teo:.2f} Hz")
print(f"medida na pressão: {fn_med:.2f} Hz")

fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8))
a1.plot(H["t"], H["pa"][:, 1]/1e6, label="$p_a$ (pistão)")
a1.plot(H["t"], H["pb"][:, 1]/1e6, label="$p_b$ (haste)")
a1.axhline(c.p_alivio[1]/1e6, color="C3", ls=":", label="alívio")
a1.set(xlabel="t (s)", ylabel="MPa", title="pressões da lança (3 t na caçamba)"); a1.legend(fontsize=8)
a2.plot(H["t"], 1e3*(H["x"][:, 1] - x0))
a2.set(xlabel="t (s)", ylabel="mm", title="curso do cilindro da lança")
for a in (a1, a2):
    a.axvspan(0, 0.6, color="0.9")
plt.tight_layout(); plt.show()
""")
nb.md(r"""
Três coisas aparecem:
1. **O golpe ao parar.** Quando o carretel fecha, a carga continua subindo pela inércia: a câmara do pistão se expande e $p_a$ **cai**. Depois a carga volta, comprime o óleo e $p_a$ sobe até o **alívio**. É o "golpe de aríete" da escavadeira; na máquina real ele aparece como solavanco na cabine.
2. **A oscilação** na frequência da mola de óleo. A conta linear com o implemento **travado** acerta; com braço e caçamba livres, erra por um fator ~2. A pequena diferença que resta vem do alívio (não linear), do atrito e de $k$ variar com o curso.
3. **O amortecimento é pequeno**: vem só do atrito dos cilindros e do vazamento. Por isso a lança "balança" ao parar.

> 🔎 **Achado ao escrever este notebook.** A primeira conta usou a massa efetiva com as outras juntas livres (é a que `mjcf.py` usa para o amortecimento `kv` do servo) e previu 2,4 Hz, quase o dobro do medido. A massa certa para esta pergunta é a com as outras câmaras fechadas: `massas_efetivas(m, d, travar_outros=True)`.

#### Exercícios
* 🟢 **4.1** Refaça a conta de $k$ com $\beta$ = 1,6 GPa e sem mangueiras (`f.alterar("hidraulica.fluido.modulo_mangueiras", 1e15)`). A frequência sobe quanto?
* 🟡 **4.2** Mostre que $k$ é **mínimo** perto do meio do curso e cresce muito nas pontas. (Dica: $k(y) = \beta A_a^2/(V_0 + A_a y) + \beta A_b^2/(V_0 + A_b(L - y))$.) Em que ponto do curso a lança balança mais devagar?
* 🔴 **4.3** O hydrasim usa $\beta$ = 0,1 GPa "por conveniência numérica". Rode o experimento com esse valor. Que erro isso causaria num treinador? Qual o maior passo de tempo estável com $\beta$ = 1 GPa para a caçamba? (Pense em $\Delta t < 2/\omega_n$.)
""")
nb.code(r"""
# Espaço para os exercícios 4.1 – 4.3
""")

# =====================================================================
nb.md(r"""
## 5. A bomba: limite de potência e divisão de vazão

Em cada passo, o modelo faz o que o regulador da bomba faz:
$$ p_{\text{bomba}} = \max_i p_{\text{carga},i} + \Delta p_{LS},\qquad Q_{\text{disp}} = \min\left(Q_{\max},\ \frac{P_{\text{motor}}}{p_{\text{bomba}}}\right),\qquad \text{fração} = \min\left(1,\ \frac{Q_{\text{disp}}}{\sum_i Q_{\text{pedida},i}}\right). $$

**Experimento 1: levantar a lança com cargas crescentes**, joystick todo. Mede a velocidade em regime e a pressão.
""")
nb.code(r"""
cargas = [0, 1000, 2000, 3000, 4000, 5000, 6000, 7000, 8000]
res = []
for carga in cargas:
    m, d, c = preparar(carga=carga)
    H = rodar(m, d, c, lambda t: [0, 1, 0, 0], 1.0)
    j = H["t"] > 0.6
    res.append((H["v"][j, 1].mean(), H["p_bomba"][j].mean(), H["Q_bomba"][j].mean(), c.no_alivio[1]))
v, p, Q, al = map(np.array, zip(*res))
for carga, vi, pi, Qi, ai in zip(cargas, v, p, Q, al):
    print(f"{carga/1e3:3.0f} t: v = {vi:+.3f} m/s, p_bomba = {pi/1e6:5.1f} MPa, Q = {Qi*6e4:4.0f} L/min, "
          f"p·Q = {pi*Qi/1e3:4.0f} kW{'  ALÍVIO: a carga desce!' if ai else ''}")

fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8))
a1.plot(np.array(cargas)/1e3, v, "o-"); a1.axhline(0, color="k", lw=0.8)
a1.set(xlabel="carga na caçamba (t)", ylabel="velocidade do pistão da lança (m/s)", title="a lança fica lenta com carga")
pp = np.linspace(5e6, 35e6, 200)
a2.plot(pp/1e6, np.minimum(nb_bombas*Qb, P_motor/pp)*6e4, "k--", label="limite: $\\min(Q_{máx}, P/p)$")
a2.scatter(p/1e6, Q*6e4, c=cargas, cmap="viridis", zorder=3, label="medido (cor = carga)")
a2.set(xlabel="pressão da bomba (MPa)", ylabel="vazão (L/min)", title="curva de potência constante")
a2.legend(fontsize=8)
plt.tight_layout(); plt.show()
""")
nb.md(r"""
Até ~2 t a bomba dá quase a vazão toda; daí em diante a vazão segue a **hipérbole** $Q = P/p$. A velocidade não cai porque "falta força": cai porque **falta potência**. Com 8 t a pressão necessária passa do alívio: a válvula abre e **a carga desce** mesmo com o joystick mandando subir.

**Experimento 2: divisão de vazão.** Lança sozinha; depois lança + braço + caçamba ao mesmo tempo, sem carga.
""")
nb.code(r"""
nomes = ["giro", "lança", "braço", "caçamba"]
casos = {"lança sozinha": [0, 1, 0, 0], "lança + braço": [0, 1, 1, 0], "lança + braço + caçamba": [0, 1, 1, 1]}
fig, ax = plt.subplots(figsize=(7, 3.5))
for i, (rot, js) in enumerate(casos.items()):
    m, d, c = preparar()
    H = rodar(m, d, c, lambda t: js, 1.0)
    j = H["t"] > 0.6
    vr = np.abs(H["v"][j].mean(axis=0))/c.VMAX           # fração da velocidade nominal
    print(f"{rot:25s} Q = {H['Q_bomba'][j].mean()*6e4:4.0f} L/min; velocidades/nominal: "
          + ", ".join(f"{nomes[k]} {vr[k]:.2f}" for k in range(1, 4) if js[k]))
    ax.bar(np.arange(1, 4) + 0.25*(i - 1), [vr[k] if js[k] else 0 for k in range(1, 4)], 0.25, label=rot)
ax.set_xticks([1, 2, 3], nomes[1:]); ax.set_ylabel("velocidade / nominal"); ax.legend(fontsize=8)
ax.set_title("divisão de vazão entre as duas bombas")
plt.tight_layout(); plt.show()
""")
nb.md(r"""
Com duas bombas, a divisão não é a mesma para todos. A lança subindo tem prioridade em P1, e a caçamba só tem P1: as duas perdem velocidade. O braço tem P2 inteira (o giro está parado) e quase não perde.

**Experimento 3: prioridade do giro sobre o braço.** O operador gira e recolhe o braço ao mesmo tempo (o movimento de voltar ao caminhão), com 1 t na caçamba. Rodamos com a ficha da EC200D e com uma cópia **sem a regra de prioridade do giro**. Para cada bomba, olhamos a vazão e a pressão.
""")
nb.code(r"""
SEM_PRIO_GIRO = f.alterar("hidraulica.circuito.prioridades",
                          [r for r in f["hidraulica.circuito.prioridades"] if r["funcao"] != "giro"])

def rodar_bombas(ficha, js, T=1.5):
    m, d, c = preparar(ficha=ficha, carga=1000.0)
    t, v, Q, p = [], [], [], []
    for n in range(int(round(T/DT))):
        c.aplicar(js, DT); mujoco.mj_step(m, d)
        t.append(n*DT); v.append(c.velocidades()); Q.append(c.Q_por_bomba.copy()); p.append(c.p_bombas.copy())
    return c, np.array(t), np.array(v), np.array(Q), np.array(p)

c0 = preparar()[2]
print("bombas:", "; ".join(f"{b}: " + ", ".join(fn for fn, k in zip(FUNCOES, c0.fracao_bomba[:, j]) if k > 0) for j, b in enumerate(c0.nomes_bombas)))
fig, ax = plt.subplots(1, 3, figsize=(12, 3.5))
for rot, fx, est in (("com prioridade do giro", f, "-"), ("sem prioridade", SEM_PRIO_GIRO, "--")):
    c, t, v, Q, p = rodar_bombas(fx, [1, 0, 1, 0])
    j = t > 1.0
    print(f"{rot:24s} giro {v[j, 0].mean():.2f} rad/s, braço {v[j, 2].mean():.2f} m/s; "
          + "; ".join(f"{b} {Q[j, k].mean()*6e4:.0f} L/min a {p[j, k].mean()/1e6:.0f} MPa"
                      for k, b in enumerate(c.nomes_bombas)))
    ax[0].plot(t, v[:, 0], "C0" + est, label=rot)
    ax[1].plot(t, v[:, 2], "C1" + est, label=rot)
    for k, b in enumerate(c.nomes_bombas):
        ax[2].plot(t, Q[:, k]*6e4, f"C{k+2}" + est, label=f"{b}, {rot}")
ax[0].set_title("giro [rad/s]"); ax[1].set_title("braço [m/s]"); ax[2].set_title("vazão das bombas [L/min]")
for a in ax: a.set_xlabel("t [s]"); a.legend(fontsize=7)
plt.tight_layout(); plt.show()
""")
nb.md(r"""
Enquanto o giro acelera, a pressão em P2 fica perto do alívio do giro, e as duas bombas ficam no limite de potência ($p_1Q_1 + p_2Q_2 \approx P$, por isso $Q_1 = Q_2$ bem abaixo do máximo). Com prioridade, o giro é servido primeiro e o braço fica com o resto; sem ela, os dois dividem pela mesma fração. A diferença é pequena aqui porque o giro, perto do alívio, não consegue usar a vazão extra (o compensador estrangula). Note também que P1 trabalha mesmo sem nenhuma função própria acionada: é o confluxo para o braço.

#### Exercícios
* 🟢 **5.1** Com os números da tabela, calcule a carga máxima que a lança levanta nesta pose antes do alívio, e compare com a simulação.
* 🟡 **5.2** Modo econômico: a Volvo tem modos de trabalho que limitam a rotação do motor. Rode o experimento 1 com `f.alterar("hidraulica.bombas.potencia_motor", 80e3)`. Qual o tempo de subida a mais com 3 t?
* 🔴 **5.3** Outra hipótese de circuito: tire o confluxo do braço (`f.alterar("hidraulica.circuito.confluxo", {"lanca": "P2"})`) e mude as bombas do braço na ficha para 1 (`hidraulica.funcoes.braco.bombas`). Repita os experimentos 2 e 3. Quanto o braço perde sozinho? E com o giro? Qual arranjo você acha que a Volvo usou, pelos tempos de ciclo do prospecto?
""")
nb.code(r"""
# Espaço para os exercícios 5.1 – 5.3
""")

# =====================================================================
nb.md(r"""
## 6. Carga que puxa, cavitação, vazamento

**Descer a lança com carga.** Descendo, o peso **ajuda** o movimento: a velocidade não é mais definida pela vazão da bomba na entrada, mas pelo **orifício de saída**, $Q = C\,u\sqrt{p_a}$, por onde o peso expulsa o óleo da câmara do pistão. Se o óleo sai mais rápido do que a bomba enche o outro lado, a pressão da câmara de entrada cai a zero: **cavitação** (o óleo libera ar e vapor; na máquina, ruído e erosão). A válvula anticavitação deixa entrar óleo do tanque.

A EC200D tem uma válvula de regeneração da lança justamente para isso. Primeiro vamos vê-la desligada, para entender o problema que ela resolve.
""")
nb.code(r"""
R = "hidraulica.funcoes.lanca.regeneracao"
SEM_REG_LANCA = (f.alterar(f"{R}.razao_orificio", 0.0).alterar(f"{R}.fracao_bomba", 1.0)
                  .alterar(f"{R}.abertura_retorno", 1.0))          # a válvula de regeneração desligada
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8))
for carga in (0, 3000):
    m, d, c = preparar(ficha=SEM_REG_LANCA, carga=carga)
    H = rodar(m, d, c, lambda t: [0, -1, 0, 0], 1.5)
    cav = (H["pb"][:, 1] <= 0).sum()*DT
    print(f"{carga/1e3:.0f} t: velocidade mínima {H['v'][:, 1].min():+.3f} m/s "
          f"(nominal de recolhimento {-c.Qb_max[1]/c.Ab[1]:+.3f}); lado da haste a 0 MPa durante {cav:.2f} s")
    a1.plot(H["t"], H["v"][:, 1], label=f"{carga/1e3:.0f} t")
    a2.plot(H["t"], H["pa"][:, 1]/1e6, label=f"$p_a$, {carga/1e3:.0f} t")
    a2.plot(H["t"], H["pb"][:, 1]/1e6, "--", label=f"$p_b$, {carga/1e3:.0f} t")
a1.axhline(-c.Qb_max[1]/c.Ab[1], color="k", ls=":", label="nominal")
a1.set(xlabel="t (s)", ylabel="m/s", title="lança descendo, sem regeneração"); a1.legend(fontsize=8)
a2.set(xlabel="t (s)", ylabel="MPa", title="pressões"); a2.legend(fontsize=8)
plt.tight_layout(); plt.show()
""")
nb.md(r"""
Com 3 t, a lança desce bem acima da velocidade nominal e o lado da haste fica sem pressão: está cavitando. A máquina real evita isso com a **regeneração** e com uma válvula de **retenção da lança**, que estrangula a saída.

### Regeneração da lança

🚜 Descendo, a câmara do pistão está cheia de óleo sob pressão (é ela que segura a lança) e a da haste precisa de óleo. A **regeneração da lança** liga as duas: uma retenção deixa o óleo do pistão passar para a haste, o retorno ao tanque é estrangulado, e o carretel pede à bomba só uma fração da vazão (`fracao_bomba` = 30%). A lança desce quase só com o próprio óleo, e a vazão que sobra vai para o giro e o braço.

A válvula é pilotada pela pressão **do pistão** (`pressao_ativacao`, 5 MPa): enquanto a carga puxa, ela regenera; quando a lança **empurra o chão** (para levantar a frente da máquina, por exemplo), a pressão do pistão cai a zero, a regeneração corta e a força toda volta.
""")
nb.code(r"""
fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(13, 3.6))
for fx, rot in ((f, "com regeneração"), (SEM_REG_LANCA, "sem regeneração")):
    m, d, c = preparar(ficha=fx, carga=3000)
    H = rodar(m, d, c, lambda t: [0, -1, 0, 0], 1.4)
    j = H["t"] > 0.6
    cav = (H["pb"][:, 1] <= 0).sum()*DT
    print(f"{rot:16s}: velocidade {H['v'][j, 1].mean():+.3f} m/s; haste a 0 MPa durante {cav:.2f} s; "
          f"vazão da bomba {H['Q_bomba'][j].mean()*6e4:3.0f} L/min; regenerada {H['q_reg'][j, 1].mean()*6e4:3.0f} L/min")
    l, = a1.plot(H["t"], H["v"][:, 1], label=rot)
    a2.plot(H["t"], H["pa"][:, 1]/1e6, color=l.get_color(), label=f"$p_a$, {rot}")
    a2.plot(H["t"], H["pb"][:, 1]/1e6, "--", color=l.get_color(), label=f"$p_b$, {rot}")
    a3.plot(H["t"], H["Q_bomba"]*6e4, color=l.get_color(), label=f"bomba, {rot}")
    if fx is f:
        a3.plot(H["t"], H["q_reg"][:, 1]*6e4, ":", color=l.get_color(), label="regenerada (do pistão)")
a1.axhline(-c.Qb_max[1]/c.Ab[1], color="k", ls=":", label="nominal")
a1.set(xlabel="t (s)", ylabel="m/s", title="lança descendo com 3 t"); a1.legend(fontsize=7)
a2.set(xlabel="t (s)", ylabel="MPa", title="pressões da lança"); a2.legend(fontsize=7)
a3.set(xlabel="t (s)", ylabel="L/min", title="vazões"); a3.legend(fontsize=7)
plt.tight_layout(); plt.show()
""")
nb.md(r"""
Com a regeneração, a haste não cavita, a lança desce perto da velocidade nominal em vez de disparar, e a bomba manda menos de um terço da vazão. Repare no começo do movimento: enquanto a lança ainda acelera, a pressão do pistão cai abaixo do piloto e a regeneração fica desligada por uns 0,25 s, com a bomba dando a vazão toda.

### Regeneração do braço

O outro caso comum de carga que puxa é **recolher o braço** a partir dele estendido: o cilindro do braço avança, e o peso do braço, da caçamba e da carga ajuda até o braço passar da vertical. Sem nada especial, a bomba não acompanha e a câmara do pistão **cavita**. A **regeneração do braço** é a mesma ideia no sentido oposto:

```
                         retorno ao tanque (estrangulado: r × orifício)
   câmara da haste (b) ──┬───────────────►  tanque
                         │ retenção (só se p_b > p_a)
                         ▼
   câmara do pistão (a) ◄── bomba (vazão compensada)
```

* com a regeneração ativa, o orifício de retorno fica com uma fração $r$ da abertura (`abertura_retorno`), e a pressão da haste sobe;
* uma passagem com **retenção** leva o óleo da haste para o pistão sempre que $p_b > p_a$: $q_{\text{reg}} = C_{\text{reg}}\,u\sqrt{p_b - p_a}$;
* quando a pressão do pistão passa de `pressao_corte` (12 MPa: o braço está **cavando**), a válvula volta ao normal, porque a regeneração tira força: com $p_a \approx p_b$, a força fica $p\,(A_a - A_b)$ em vez de $p\,A_a$.

Nos dois casos as câmaras ficam acopladas pela passagem; o modelo resolve as duas pressões juntas, de forma implícita (`ControleHidraulico._regenerativo`).
""")
nb.code(r"""
POSE_ESTENDIDO = {"lanca": 0, "braco": 70, "cacamba": 60}      # braço estendido para a frente
fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(13, 3.6))
k_reg = f["hidraulica.funcoes.braco.regeneracao.razao_orificio"]
for k, rot in ((k_reg, "com regeneração"), (0.0, "sem regeneração")):
    fx = f.alterar("hidraulica.funcoes.braco.regeneracao.razao_orificio", k)
    m, d, c = preparar(ficha=fx, carga=2000, pose=POSE_ESTENDIDO)
    jb = m.jnt_qposadr[m.joint("braco").id]
    a0 = d.qpos[jb]
    H = rodar(m, d, c, lambda t: [0, 0, 1, 0], 1.5)
    cav = (H["pa"][:, 2] <= 0).sum()*DT
    print(f"{rot:16s}: em 1,5 s o braço recolhe {np.rad2deg(a0 - d.qpos[jb]):4.0f}°, "
          f"velocidade média do pistão {H['v'][H['t'] > 0.3, 2].mean():.3f} m/s; "
          f"câmara do pistão a 0 MPa durante {cav:.2f} s; vazão média da bomba {H['Q_bomba'].mean()*6e4:.0f} L/min")
    l, = a1.plot(H["t"], H["v"][:, 2], label=rot)
    a2.plot(H["t"], H["pa"][:, 2]/1e6, color=l.get_color(), label=f"$p_a$, {rot}")
    a2.plot(H["t"], H["pb"][:, 2]/1e6, "--", color=l.get_color(), label=f"$p_b$, {rot}")
    if k > 0:
        a3.plot(H["t"], H["Q_bomba"]*6e4, label="da bomba")
        a3.plot(H["t"], H["q_reg"][:, 2]*6e4, label="regenerada (da haste)")
        a3.plot(H["t"], (H["Q_bomba"] + H["q_reg"][:, 2])*6e4, "k", lw=1, label="total no pistão")
a1.axhline(c.VMAX[2], color="k", ls=":", label="nominal ($Q/A_a$)")
a1.set(xlabel="t (s)", ylabel="m/s", title="pistão do braço (2 t na caçamba)"); a1.legend(fontsize=7)
a2.set(xlabel="t (s)", ylabel="MPa", title="pressões do braço"); a2.legend(fontsize=7)
a3.set(xlabel="t (s)", ylabel="L/min", title="óleo que entra no pistão (com regeneração)"); a3.legend(fontsize=7)
plt.tight_layout(); plt.show()
""")
nb.md(r"""
Com a regeneração, a câmara do pistão não cavita e o braço recolhe mais rápido **com a mesma vazão da bomba**: o óleo da haste completa o que a bomba não dá. É a razão de ser da válvula: ciclo mais rápido sem gastar mais potência.

O preço aparece quando o peso **não** ajuda: o retorno estrangulado sobe a pressão da haste, e a bomba precisa vencê-la. Por isso a válvula corta a regeneração quando a pressão do pistão sobe.

**Segurar parado: o vazamento.** Um cilindro em serviço tem vazamento interno pelas vedações do pistão, $q = C_{\text{vaz}}(p_a - p_b)$. Com a carga pendurada, o óleo passa devagar da câmara carregada para a outra e a lança **cai**. Comparamos um cilindro em serviço ($10^{-13}$ m³/s/Pa, ficha) com um de vedação gasta (100×).
""")
nb.code(r"""
for C, rot in ((1e-13, "em serviço"), (1e-11, "vedação gasta")):
    fx = f.alterar("hidraulica.vazamento_interno", C)
    m, d, c = preparar(ficha=fx, carga=2000)
    z0 = d.site("dente").xpos.copy()
    H = rodar(m, d, c, lambda t: [0, 0, 0, 0], 10.0)
    dz = d.site("dente").xpos - z0
    print(f"{rot:14s}: em 10 s o dente se moveu {1e3*np.linalg.norm(dz):6.1f} mm (vertical {1e3*dz[2]:+6.1f} mm); "
          f"vazamento a 20 MPa = {C*20e6*6e4:.3f} L/min")
""")
nb.md(r"""
🚜 O **teste de deriva** é um ensaio de manutenção real: o fabricante especifica quantos milímetros por minuto a ponta da caçamba pode descer com carga e o motor desligado.

#### Exercícios
* 🟢 **6.1** Sem regeneração, qual a velocidade de descida da lança vazia? Por que ela também passa da nominal?
* 🟡 **6.2** Aumente `hidraulica.valvulas.queda_pressao_saida` (orifício de saída menor). A cavitação some? O que piora?
* 🟡 **6.3** Varie `pressao_corte` e `abertura_retorno` da regeneração do braço (faixas na ficha). Recolha o braço a partir de `{"lanca": 30, "braco": 20, "cacamba": 60}`, onde o peso **não** ajuda: quanto a regeneração custa em pressão da bomba? Qual combinação evita a cavitação no caso estendido e custa menos no outro?
* 🔴 **6.4** A regeneração da lança libera vazão. Desça a lança e gire ao mesmo tempo (joystick `[1, -1, 0, 0]`, sem carga) com `f` e com `SEM_REG_LANCA`. Quanto o giro ganha em velocidade? Relacione com a divisão de vazão da seção 5.
""")
nb.code(r"""
# Espaço para os exercícios 6.1 – 6.4
""")

# =====================================================================
nb.md(r"""
## 7. Estudo de caso: o giro (inspirado em Sepehri et al., 1996)

O giro é a função de maior inércia da máquina (~10⁵ kg·m²). O motor hidráulico de giro tem deslocamento equivalente $D$ [m³/rad no eixo de giro], torque $T = D\,(p_a - p_b)$ e velocidade $\omega = Q/D$.

* **Partida:** a vazão de uma bomba levaria o giro a 13,1 rpm, mas a inércia é tão grande que a pressão bate no **alívio** (28,4 MPa) e o giro acelera com torque constante, $\dot\omega = T_{\max}/J$.
* **Parada:** com o carretel fechado, o motor vira bomba: a câmara de saída é comprimida até o alívio, que **freia** o giro com o mesmo torque.
* **Ricochete:** ao parar, a câmara de saída está a 28 MPa e a outra quase a zero. Essa mola de óleo comprimida empurra a superestrutura **de volta**. A **válvula antirricochete** liga as duas câmaras por um instante, logo depois da parada, e dissipa essa energia.

Sepehri et al. (1996) mediram o giro de uma escavadeira e concluíram que o atrito **stick-slip** e o vazamento explicam o atraso da partida e as pressões medidas, mais que as folgas.

Vamos girar com o joystick todo por 2,5 s e soltar, com e sem a válvula antirricochete.
""")
nb.code(r"""
fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8))
G_ar = f["hidraulica.valvulas.condutancia_antirricochete"]
for G, rot in ((G_ar, "com antirricochete"), (0.0, "sem antirricochete")):
    fx = f.alterar("hidraulica.valvulas.condutancia_antirricochete", G)
    m, d, c = preparar(ficha=fx)
    H = rodar(m, d, c, lambda t: [1 if t < 2.5 else 0, 0, 0, 0], 8.0)
    w, th = H["v"][:, 0], np.rad2deg(H["x"][:, 0])
    i_par = np.argmax((H["t"] > 2.6) & (w <= 0))
    volta = th[i_par] - th[i_par:].min()
    print(f"{rot:20s}: ω máx {w.max():.2f} rad/s ({w.max()*30/np.pi:.1f} rpm); para em {H['t'][i_par]:.2f} s "
          f"a {th[i_par]:.1f}°; volta {volta:.1f}° e oscila ±{np.ptp(th[H['t'] > 6.5])/2:.2f}° no fim")
    a1.plot(H["t"], w, label=rot)
    a2.plot(H["t"], (H["pa"][:, 0] - H["pb"][:, 0])/1e6, label=rot)
J = ger.massas_efetivas(m, d, travar_outros=True)["giro"]
T_max = c.p_alivio[0]*c.Aa[0]
j = (H["t"] > 0.5) & (H["t"] < 1.5)
acel = np.polyfit(H["t"][j], H["v"][j, 0], 1)[0]
print(f"\nJ = {J:.3g} kg·m² (cilindros travados), T = D·p_alívio = {T_max/1e3:.1f} kN·m "
      f"-> aceleração prevista {T_max/J:.2f} rad/s², medida {acel:.2f} rad/s²")
print(f"de 0 a {c.VMAX[0]:.3f} rad/s (13,1 rpm) com essa aceleração: {c.VMAX[0]/acel:.1f} s e "
      f"{np.rad2deg(c.VMAX[0]**2/(2*acel)):.0f}°")
a1.set(xlabel="t (s)", ylabel="ω (rad/s)", title="velocidade de giro"); a1.legend(fontsize=8)
a2.set(xlabel="t (s)", ylabel="$p_a - p_b$ (MPa)", title="pressão diferencial no motor de giro")
for a in (a1, a2):
    a.axvspan(0, 2.5, color="0.92")
plt.tight_layout(); plt.show()
""")
nb.md(r"""
Em 2,5 s o giro ainda não chegou aos 13,1 rpm nominais: ele passou o tempo todo acelerando com a pressão no alívio. Só atingiria a velocidade máxima depois de girar uns 100°, e um ciclo de carregamento típico gira 90°. Na prática, o giro de uma escavadeira trabalha quase sempre **limitado pelo torque**, não pela vazão. A frenagem também acontece com a pressão no alívio, e é um pouco mais curta que a partida porque agora o atrito do giro ajuda.

> 🔎 **Achado ao escrever este notebook.** A primeira versão do modelo abria a válvula antirricochete por 1 s **a partir do neutro do joystick**. Mas a frenagem a partir de 1,2 rad/s dura quase 2 s: a válvula fechava antes de o giro parar e não fazia efeito nenhum. A válvula real dispara **quando o motor para** e a pressão tenta devolvê-lo. O modelo foi corrigido (`escavadeira/hidraulica.py`, `t_parada`). É um bom exemplo de como o tempo de um evento depende do estado e não do relógio.

#### Exercícios
* 🟢 **7.1** Calcule o tempo para ir de 0 a 1,372 rad/s com aceleração constante $T_{\max}/J$, e o ângulo percorrido. Compare com a ficha técnica (13,1 rpm).
* 🟡 **7.2** Varie a condutância antirricochete na faixa da ficha (3·10⁻¹²–3·10⁻¹¹ m³/s/Pa). Qual minimiza o ângulo de volta? O que acontece com valores muito altos?
* 🔴 **7.3** Ponha 3 t na caçamba e o braço todo estendido. Quanto cresce $J$? Quanto tempo e quantos graus o giro leva para frear? Por que os manuais mandam começar a frear o giro **antes** de chegar sobre o caminhão?
""")
nb.code(r"""
# Espaço para os exercícios 7.1 – 7.3
""")

# =====================================================================
nb.md(r"""
## 8. Atrito: Coulomb, viscoso e Stribeck

O atrito nas vedações de um cilindro depende da velocidade. A curva de Stribeck junta três efeitos:
$$ F_{\text{at}}(v) = \Big[F_C + (F_S - F_C)\,e^{-(v/v_S)^2}\Big]\operatorname{sgn}(v) + c_v\,v $$
* $F_S$: atrito **estático**, para começar a mover;
* $F_C$: atrito de **Coulomb**, em movimento;
* $v_S$: velocidade de Stribeck, onde o atrito cai de $F_S$ para $F_C$;
* $c_v$: atrito **viscoso** do filme de óleo.

O trecho em que o atrito **cai** com a velocidade é um amortecimento negativo: com uma mola em série (a mola de óleo!), ele gera **stick-slip**, o movimento aos trancos que Sepehri et al. (1996) mediram no giro.
""")
nb.code(r"""
a = "hidraulica.atrito_cilindros"
FS, FC, vS, cv = f[f"{a}.estatico"], f[f"{a}.coulomb"], f[f"{a}.velocidade_stribeck"], f[f"{a}.viscoso"]
vv = np.linspace(-0.15, 0.15, 601)
stribeck = (FC + (FS - FC)*np.exp(-(vv/vS)**2))*np.sign(vv) + cv*vv
coulomb_visc = FC*np.sign(vv) + cv*vv
plt.figure(figsize=(7, 3.5))
plt.plot(vv, stribeck/1e3, label="Stribeck (ficha)")
plt.plot(vv, coulomb_visc/1e3, "--", label="Coulomb + viscoso (modelo MuJoCo atual)")
plt.xlabel("velocidade do pistão (m/s)"); plt.ylabel("força de atrito (kN)"); plt.legend(fontsize=8)
plt.title(f"atrito num cilindro: F_S = {FS/1e3:.1f} kN, F_C = {FC/1e3:.1f} kN, v_S = {vS*1e3:.0f} mm/s")
plt.tight_layout(); plt.show()
print(f"comparação: força para segurar a lança ~200 kN; atrito estático ≈ {100*FS/200e3:.1f}% dela")
""")
nb.md(r"""
**Situação atual do modelo:** o MuJoCo aplica no tendão de cada cilindro um atrito de Coulomb (`frictionloss`) e um viscoso (`damping`). O pico estático de Stribeck **ainda não está** no modelo; os parâmetros já estão na ficha. Como o atrito é ~2% da força de trabalho da lança, ele pouco muda os movimentos grandes, mas domina os **movimentos finos** (nivelar, encostar a caçamba numa tora).

#### Exercícios
* 🟡 **8.1** Simule um bloco de massa $M$ = 10 t, preso por uma mola $k$ (a mola de óleo da seção 4) cuja outra ponta anda a 5 mm/s, com o atrito de Stribeck acima. Integre com passo pequeno (10⁻⁴ s). Aparece stick-slip? E com o atrito Coulomb + viscoso?
* 🔴 **8.2** Ache a velocidade de arrasto abaixo da qual o stick-slip aparece, e compare com a condição de estabilidade linear: amortecimento total $c_v + \mathrm{d}F_{\text{at}}/\mathrm{d}v < 0$.
""")
nb.code(r"""
# Espaço para os exercícios 8.1 – 8.2
""")

# =====================================================================
nb.md(r"""
## 9. Servo × pressões: o mesmo operador, dois modelos

Uma sequência típica de carregamento: levanta a lança com 3 t e, no meio, abre o braço e começa a girar. Comparamos o servo (Notebooks 1, 2 e 7) com o modelo de pressões.
""")
nb.code(r"""
def operador(t):
    return [0.8*(t > 1.0), 1.0, 0.7*(t > 0.5), 0]

fig, axs = plt.subplots(1, 3, figsize=(13, 3.6))
for modo, ls in (("servo", "--"), ("pressao", "-")):
    m, d, c = preparar(modo, carga=3000)
    H = rodar(m, d, c, operador, 2.5)
    x0 = H["x"][0]
    axs[0].plot(H["t"], 1e3*(H["x"][:, 1] - x0[1]), ls, label=modo)
    axs[1].plot(H["t"], 1e3*(H["x"][:, 2] - x0[2]), ls, label=modo)
    axs[2].plot(H["t"], np.rad2deg(H["x"][:, 0] - x0[0]), ls, label=modo)
    print(f"{modo:8s}: em 2,5 s a lança andou {1e3*(H['x'][-1, 1] - x0[1]):4.0f} mm, o braço "
          f"{1e3*(H['x'][-1, 2] - x0[2]):4.0f} mm e o giro {np.rad2deg(H['x'][-1, 0] - x0[0]):4.1f}°")
for a, tit, u in zip(axs, ("cilindro da lança", "cilindro do braço", "giro"), ("mm", "mm", "graus")):
    a.set(title=tit, xlabel="t (s)", ylabel=u); a.legend(fontsize=8)
plt.tight_layout(); plt.show()
""")
nb.md(r"""
O servo move cada função na velocidade pedida, como se houvesse vazão e potência infinitas. No modelo de pressões, as três funções disputam a potência do motor e a lança carregada fica bem mais lenta.

| | Servo (`ControleTaxa`) | Pressões (`ControleHidraulico`) |
|---|---|---|
| estado hidráulico | nenhum (referência de posição) | 2 pressões por função |
| rigidez | $k$ fixo a meio curso | $\beta A^2/V$, varia com o curso e com $\beta_{\text{ef}}$ |
| velocidade × carga | não cai (até o limite de força) | cai pela potência; inverte no alívio |
| funções simultâneas | independentes | dividem a vazão |
| carga que puxa | velocidade nominal | orifício de saída, cavitação |
| regeneração (braço e lança) | não tem | retenção saída → entrada, com corte por pressão |
| golpe ao parar, ricochete do giro | amortecido pelo `kv` ajustado | aparecem |
| custo e robustez | baixo; estável com qualquer passo | maior; precisa de integração implícita das pressões |

**Para que serve cada um?** O servo basta quando o interesse é a cinemática e as forças de equilíbrio (Notebooks 2 e 7). O treinador (Notebook 6) usa o modelo de pressões, porque o operador precisa **sentir** a máquina lenta com carga, o tranco ao parar e o ricochete do giro.

#### Exercício
* 🟡 **9.1** Ajuste o `kv` do servo da lança (`f.alterar("hidraulica.funcoes.lanca.amortecimento_relativo", ...)`) para que o servo, sem carga, pare a lança com a mesma oscilação do modelo de pressões da seção 4.
""")
nb.code(r"""
# Espaço para o exercício 9.1
""")

# ---------------------------------------------------------------------
nb.md(r"""
### Painel de instrumentos da cabine

🚜 O operador real não vê essas curvas; ele vê o monitor da cabine. `escavadeira/painel.py` mostra a pressão da bomba, a de pilotagem, a carga do motor e, para o ensino, as pressões das câmaras. Abaixo, a vista da cabine depois de 1 s levantando 3 t.
""")
nb.code(r"""
from escavadeira.painel import Painel
m, d, c = preparar(carga=3000)
painel = Painel(m, d, c, FICHA)
for _ in range(500):
    c.aplicar([0, 1, 0, 0], DT); mujoco.mj_step(m, d); painel.passo()
r = sim.Renderizador(m, 720, 480)
media.show_image(r.cabine(d, painel))
L = painel.leitura()
print(f"bomba {L['p_bomba']/1e6:.1f} MPa; motor a {L['carga_motor']:.0%}")
""")

# ---------------------------------------------------------------------
nb.md(r"""
## 10. Experimente (Colab)

Escolha a carga, o tempo morto, a curva de vazão e o módulo das mangueiras, e veja a lança subir 1 s e parar.
""", so="colab")
nb.code(r"""
import ipywidgets as W

def experimento(carga_t=3.0, tempo_morto=0.15, curva="linear", beta_mangueiras_GPa=0.5, potencia_kW=115):
    fx = (f.alterar("comando.tempo_morto", tempo_morto)
           .alterar("comando.caracteristica_vazao.forma", curva)
           .alterar("hidraulica.fluido.modulo_mangueiras", beta_mangueiras_GPa*1e9)
           .alterar("hidraulica.bombas.potencia_motor", potencia_kW*1e3))
    m, d, c = preparar(ficha=fx, carga=1e3*carga_t)
    x0 = c.posicoes()[1]
    H = rodar(m, d, c, lambda t: [0, 1.0 if t < 1.0 else 0, 0, 0], 2.5)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.5))
    a1.plot(H["t"], 1e3*(H["x"][:, 1] - x0)); a1.set(xlabel="t (s)", ylabel="mm", title="curso da lança")
    a2.plot(H["t"], H["pa"][:, 1]/1e6, label="$p_a$"); a2.plot(H["t"], H["pb"][:, 1]/1e6, label="$p_b$")
    a2.plot(H["t"], H["p_bomba"]/1e6, ":", label="bomba")
    a2.set(xlabel="t (s)", ylabel="MPa", title="pressões"); a2.legend(fontsize=8)
    for a in (a1, a2):
        a.axvspan(0, 1.0, color="0.92")
    plt.tight_layout(); plt.show()

W.interact_manual(experimento, carga_t=(0.0, 8.0, 0.5), tempo_morto=(0.0, 0.6, 0.05),
                  curva=["linear", "abertura_rapida", "igual_porcentagem"],
                  beta_mangueiras_GPa=(0.2, 2.0, 0.1), potencia_kW=(60, 150, 5));
""", so="colab")

nb.md(r"""
## 10. Dirigir pelo teclado (somente Jupyter local)

Abra o visualizador do MuJoCo com o **modelo de pressões** e o painel impresso no terminal. Cada tecla dá um toque de 0,3 s no joystick (segure para repetir):

| Tecla | Função |
|---|---|
| A / D | giro esquerda / direita |
| W / S | lança sobe / desce |
| I / K | braço recolhe / estende |
| J / L | caçamba fecha / abre |
| 1 … 6 | carga na caçamba, em toneladas (aplica na hora) |

Repare na lança lenta com carga, no golpe ao soltar a tecla e no ricochete do giro.

> No macOS, o visualizador interativo exige iniciar o Python com `mjpython` (veja o README).
""", so="local")
nb.code(r"""
import os, sys, time
import mujoco.viewer

def dirigir():
    m, d, c = preparar(carga=0)
    teclas = {65: (0, -1), 68: (0, 1), 87: (1, 1), 83: (1, -1), 73: (2, -1), 75: (2, 1), 74: (3, -1), 76: (3, 1)}
    js, ate = np.zeros(4), np.zeros(4)
    def tecla(k):
        if k in teclas:
            i, s = teclas[k]; js[i] = s; ate[i] = d.time + 0.3
        elif 49 <= k <= 54:
            m.body_mass[m.body("carga").id] = 1e3*(k - 48)
            print(f"carga: {k - 48} t", flush=True)
    ultimo = 0.0
    with mujoco.viewer.launch_passive(m, d, key_callback=tecla) as v:
        while v.is_running():
            t0 = time.time()
            for _ in range(8):                         # 16 ms de simulação por quadro
                js[d.time > ate] = 0
                c.aplicar(js, DT); mujoco.mj_step(m, d)
            v.sync()
            if d.time - ultimo > 0.5:
                ultimo = d.time
                print(f"t={d.time:5.1f} s  bomba {c.p_bomba/1e6:5.1f} MPa  "
                      + "  ".join(f"{n} {pa/1e6:4.1f}/{pb/1e6:4.1f}" for n, (pa, pb) in zip(FUNCOES, c.p))
                      + ("  ALÍVIO" if c.no_alivio.any() else ""), flush=True)
            time.sleep(max(0, 0.016 - (time.time() - t0)))

if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
    print("Sem tela disponível: o visualizador interativo só abre num computador com interface gráfica.")
else:
    dirigir()
""", so="local")

# =====================================================================
nb.md(r"""
## 11. Resumo e o que vem na próxima versão

| Fenômeno | Modelo | Onde |
|---|---|---|
| cadeia de comando | histerese → tempo morto → 2 × 1ª ordem → zona morta → $q(u)$ | `comando.py` |
| câmaras | $\dot p = \frac{\beta_{\text{ef}}}{V}(\sum Q - \dot V)$, $\beta_{\text{ef}}$ com mangueiras | `hidraulica.py` |
| servo | $F = k(x_{\text{ref}} - x)$, $k = \beta A_a^2/V_a + \beta A_b^2/V_b$ | `sim.ControleTaxa`, `mjcf.py` |
| bombas | duas, cada uma com LS: $p_k = \max p_{\text{carga}} + \Delta p_{LS}$; $Q_k \le \min(Q_{\max}, P/(p_1+p_2))$; confluxo da lança e do braço; prioridades lança e giro sobre o braço, proporcional no mesmo nível | `hidraulica.py`, `hidraulica.circuito` |
| saída | orifício $Q = C u \sqrt{\Delta p}$ | `hidraulica.py` |
| alívio, anticavitação | $0 \le p \le p_{\text{alívio}}$ | `hidraulica.py` |
| regeneração | retenção saída → entrada, $q = C_{\text{reg}}u\sqrt{\Delta p}$; retorno estrangulado; braço: corte pela pressão de entrada; lança: só com a carga puxando, e menos vazão da bomba | `hidraulica.py` |
| vazamento | $q = C_{\text{vaz}}(p_a - p_b)$ | `hidraulica.py` |
| giro | motor $T = D\Delta p$, antirricochete depois da parada | `hidraulica.py` |
| atrito | Coulomb + viscoso no tendão (Stribeck na ficha, ainda não no modelo) | `mjcf.py` |

**Previsto para as próximas versões deste notebook** (plano em `referencias/plano_realismo.md`):
- válvulas de **retenção da lança** (sem vazamento com a lança parada);
- atrito de **Stribeck** no modelo e o stick-slip do giro;
- **folgas** nos pinos: um estudo offline com o contato de Lankarani-Nikravesh numa junta, para calibrar um modelo reduzido que caiba no passo de 2 ms;
- **tempos de ciclo** da ficha técnica como validação;
- exercício de análise de sinais com o *dataset* UCI *Condition Monitoring of Hydraulic Systems* (bancada de testes).

---
*Referências:* V. Jaiswal et al., *Gamification of control valves in real-time multibody simulation of an excavator*, Multibody Syst. Dyn. 65 (2024) · N. Sepehri, F. Sassani, P. D. Lawrence, A. Ghasempoor, *Simulation and experimental studies of gear backlash and stick-slip friction in hydraulic excavator swing motion*, ASME J. Dyn. Sys., Meas., Control 118(3), 463–467 (1996) · Yamamoto et al., *A position controller for hydraulic excavators with deadtime and regenerative pipelines*, IEEE Trans. Autom. Sci. Eng. 22 (2025) · H. E. Merritt, *Hydraulic Control Systems*, Wiley (1967) · N. Helwig, E. Pignanelli, A. Schütze, *Condition monitoring of a complex hydraulic system using multivariate statistics*, I2MTC (2015) · prospecto da Volvo EC200D.
""")

if __name__ == "__main__":
    import pathlib
    raiz = pathlib.Path(__file__).resolve().parent.parent
    nb.salvar(raiz / "colab" / "03_hidraulica.ipynb", "colab")
    nb.salvar(raiz / "local" / "03_hidraulica.ipynb", "local")
    print("gerados: colab/03_hidraulica.ipynb, local/03_hidraulica.ipynb")
