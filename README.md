# Quaternions_Escavadeira

**Dinâmica de uma escavadeira hidráulica com quaternions, do primeiro princípio ao treinador virtual de operação.**

Série de notebooks para Engenharia Mecânica que usa uma máquina real como aplicação da teoria de quaternions e de dinâmica de corpos rígidos. O objetivo final é um **treinador virtual de operação** que avalia quatro aspectos:
- **tombamento**;
- **escorregamento**;
- **excesso de tensão** (cilindros, válvulas de alívio, pinos);
- **suavidade de operação**.

A física é simulada com o [MuJoCo](https://mujoco.org), que representa as atitudes internamente como quaternions `[w, x, y, z]`. Ao longo da série, os alunos comparam o MuJoCo com o modelo que eles mesmos escrevem.

## Notebooks

Cada notebook existe em duas versões com o **mesmo conteúdo**:
- **`colab/`**: roda no navegador, com controles interativos (*widgets*) e vídeos;
- **`local/`**: Jupyter na própria máquina, com o **visualizador 3D interativo do MuJoCo** controlado por teclado ou joystick.

| # | Tema | Colab | Local | Situação |
|---|---|---|---|---|
| 1 | Quaternions e dinâmica de rotação (Graf, 2007) | [![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/saulobortolon/Quaternions_Escavadeira/blob/main/colab/01_quaternions.ipynb) | [`local/01_quaternions.ipynb`](local/01_quaternions.ipynb) | ✅ |
| 2 | Modelo multicorpo e parametrização realista: Newton-Euler em quaternions × MuJoCo, ficha da Volvo EC200D, trabalho virtual nos cilindros, ISO 6015, estabilidade estática e tabela de elevação (ISO 10567), caça aos erros em código gerado por IA | [![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/saulobortolon/Quaternions_Escavadeira/blob/main/colab/02_multicorpo.ipynb) | [`local/02_multicorpo.ipynb`](local/02_multicorpo.ipynb) | 📝 1ª versão |
| 3 | Hidráulica e não linearidades: cadeia de comando (zona morta, histerese, tempo morto), característica de vazão, o óleo como mola (o servo como linearização), duas bombas com *load sensing*, limite de potência, confluxo e prioridades, carga que puxa e cavitação, vazamento, regeneração da lança e do braço, giro com antirricochete, atrito de Stribeck. Próximas versões: retenção da lança, folgas | [![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/saulobortolon/Quaternions_Escavadeira/blob/main/colab/03_hidraulica.ipynb) | [`local/03_hidraulica.ipynb`](local/03_hidraulica.ipynb) | 📝 1ª versão |
| 4 | Objetos discretos: toras, pedras e blocos de meio-fio na caçamba (pegar, levantar, girar, soltar, empilhar) | — | — | 🚧 |
| 5 | Escavação em argila e areia: corte do solo, enchimento, bota-fora ao lado da vala e carregamento de caminhão | — | — | 🚧 |
| 6 | Treinador virtual: tarefas em níveis, tombamento e escorregamento, esforços e fadiga, suavidade, máquina nova × gasta, *replay* de operador real | — | — | 🚧 |
| 7 | Dual-quaternions e ScLERP: a máquina anda em curva e gira enquanto descarrega pedras num vagão em movimento (composição de poses em três referenciais, movimento de parafuso das esteiras, cinemática inversa com 4 juntas para 6 GDL). ⚠️ Exercício de cinemática: não se opera assim na máquina real | [![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/saulobortolon/Quaternions_Escavadeira/blob/main/colab/07_descarga_dq.ipynb) | [`local/07_descarga_dq.ipynb`](local/07_descarga_dq.ipynb) | 📝 1ª versão |

Plano detalhado e avaliação das fontes: [`referencias/plano_realismo.md`](referencias/plano_realismo.md).

### Turmas mistas
Os notebooks foram pensados para grupos que misturam alunos que já viram a teoria com alunos que ainda não viram:
- 🔰 **Nivelamento**: revisões curtas de pré-requisitos (complexos, velocidade angular, Lagrange com restrição...);
- exercícios graduados: 🟢 básico, 🟡 intermediário e 🔴 avançado;
- 🚜 **Na escavadeira**: onde cada conceito aparece na máquina.

## Uso local

```bash
git clone https://github.com/saulobortolon/Quaternions_Escavadeira.git
cd Quaternions_Escavadeira
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab local/
```

* **macOS:** o visualizador interativo do MuJoCo precisa do Python iniciado com `mjpython`. Abra o Jupyter com `mjpython -m jupyter lab local/`.
* **Linux sem interface gráfica:** defina `export MUJOCO_GL=egl` (renderização sem tela). O visualizador interativo não abre nesse caso; o restante funciona.

## Estrutura

```
colab/          notebooks para o Google Colab        (gerados)
local/          notebooks para Jupyter local         (gerados)
escavadeira/    biblioteca comum
  quaternion.py   álgebra, matrizes E e G, cinemática e dinâmica de Graf
  dualquat.py     dual-quaternions: pose, composição, exp/log, parafuso (Chasles), ScLERP, erro de pose
  rnea.py         Newton-Euler recursivo da escavadeira, todo em quaternions
  sim.py          utilitários MuJoCo: rampa, atrito, carga, renderização, controle por taxa
  ficha.py        leitura, herança, procedência e sorteio das fichas de máquina
  geometria.py    cinemática plana do implemento (faixas de junta, envelope, braços de alavanca)
  mjcf.py         gera o modelo MuJoCo a partir de uma ficha
  comando.py      joystick -> carretel: histerese, tempo morto, linha piloto, zona morta
  validacao.py    modelo × prospecto: faixas de trabalho, ISO 6015, tabela de elevação ISO 10567
  protecao.py     autodano: interferências, fim de curso, alívio, esforço lateral; assistente anticolisão
  hidraulica.py   modelo de pressões (volumes concentrados): bombas LS, orifícios, alívio, divisão de vazão
  painel.py       painel da cabine: manômetros da bomba e do piloto, pressões das câmaras, carga do motor, avisos
  descarga.py     cenário do Notebook 7: cinemática em dual-quaternions, esteiras, vagão, pedras, servos por junta
modelos/
  fichas/         fichas de máquina em JSON (formato em fichas/FORMATO.md)
  esquema/        esquema JSON das fichas
  escavadeira.xml protótipo genérico (cadeia aberta): teste do RNEA × MuJoCo
ferramentas/
  fonte_XX_*.py   FONTE de cada notebook (gera as versões colab/ e local/)
  confere_notebooks.py  confere se colab/ e local/ têm o mesmo texto de células que as fontes (ignora saídas)
  valida_mujoco.py  testes: identidades de Graf e RNEA × MuJoCo (precisão de máquina)
  valida_ficha.py   testes: fichas válidas e modelo × dados publicados
  testa_protecao.py cenários de operação cuidadosa e descuidada × eventos de autodano (nos dois modelos hidráulicos)
  testa_hidraulica.py velocidades, carga parada, limite de potência, divisão de vazão, curvas de vazão
  figura_curvas_vazao.py gera referencias/curvas_vazao.png
  figura_cabine.py  gera referencias/vista_cabine.png (vista do operador com o painel)
  mede_prospecto.py    mede os pinos nos desenhos vetoriais do prospecto (precisa de pdfplumber, scipy e do PDF)
  ajusta_geometria.py  ajusta pinos e massas aos resultados do prospecto (precisa de scipy); hoje só as massas vêm dele
referencias/    estudo crítico das referências e relatórios de validação
```

**Para editar um notebook, edite a fonte e regenere as duas versões:**

```bash
cd ferramentas && for f in fonte_*.py; do python "$f"; done
```

Executar um notebook e salvá-lo com as saídas (pelo Colab, por exemplo) não atrapalha: a conferência compara só o texto das células. Mas uma edição feita **no notebook** e não na fonte é apagada na próxima regeneração; o teste automático acusa a diferença.

O teste automático (GitHub Actions) verifica sete coisas:
- os notebooks estão em dia com as fontes (texto das células; as saídas de execução não contam);
- a biblioteca reproduz o MuJoCo;
- as fichas de máquina são válidas e o modelo gerado confere com os dados publicados;
- a proteção contra autodano detecta (ou evita) os danos dos cenários de teste;
- os dois modelos hidráulicos (servo e pressões) têm as velocidades, os limites e a divisão de vazão esperados;
- a casca da caçamba tem o volume do prospecto, segura pedras e se apoia no chão;
- todos os notebooks locais executam sem erro.

## Modelo da máquina: fichas em JSON

Cada máquina é descrita por uma **ficha JSON** com:
- geometria dos pinos e massas;
- hidráulica;
- atrasos e não linearidades do comando;
- folgas;
- os dados publicados que servem para validar o modelo.

Cada valor traz a sua **fonte** (catálogo, norma, artigo, software, ajuste, estimativa ou hipótese) e uma **faixa** plausível. O modelo MuJoCo é **gerado** da ficha. Formato e regras: [`modelos/fichas/FORMATO.md`](modelos/fichas/FORMATO.md).

```python
from escavadeira import sim
m, d = sim.carregar(ficha="volvo_ec200d", rampa_deg=10, carga=1500)
c = sim.ControleTaxa(m, d, ficha="volvo_ec200d")      # joystick com tempo morto, histerese e zona morta da ficha

# hidráulica com as pressões das câmaras como estado (Jaiswal et al. 2024)
m, d = sim.carregar(ficha="volvo_ec200d", hidraulica="pressao")
c = sim.criar_controle(m, d, ficha="volvo_ec200d")   # mesma interface: c.aplicar(joystick, dt)
```

Há dois modelos hidráulicos:
- **servo** (padrão): cada cilindro é uma mola de óleo amortecida, a linearização;
- **pressão**: as pressões são o estado, como no método dos volumes concentrados de Jaiswal et al., *Multibody System Dynamics* 65 (2024).

No segundo aparecem fenômenos que o primeiro não tem:
- a velocidade cai com carga pesada quando falta potência;
- as funções disputam a vazão das bombas;
- a lança desce mais rápido carregada;
- o giro freia pela pressão.

### Vista da cabine e painel de instrumentos

O modelo gerado da ficha tem uma câmera no olho do operador. O painel desenha sobre ela os instrumentos de uma escavadeira:
- pressão da bomba, com a faixa vermelha no alívio;
- pressão de pilotagem;
- pressões das câmaras de cada cilindro e do motor de giro (na máquina real, só no menu de serviço);
- carga do motor;
- avisos de alívio, cavitação e dano.

No modelo servo as pressões são **estimadas** pela força do atuador, e o painel marca isso com "≈".

```python
from escavadeira.painel import Painel
R = sim.Renderizador(m, 1080, 720)
painel = Painel(m, d, c, "volvo_ec200d")
# no laço: c.aplicar(...); mujoco.mj_step(m, d); painel.passo()
img = R.cabine(d, painel)
```

![Vista da cabine](referencias/vista_cabine.png)

### Casca da caçamba e objetos soltos

A caçamba do modelo gerado é uma **casca côncava de placas**, com o volume do prospecto (0,8 m³ coroada). Ela toca o solo e objetos soltos, que entram com `objetos=`:

```python
pedra = '<body name="pedra" pos="5.4 0 2.5"><freejoint/>' \
        '<geom type="box" size="0.11 0.11 0.11" density="2600" contype="4" conaffinity="5"/></body>'
m, d = sim.carregar(ficha="volvo_ec200d", angulos_deg={"lanca": 15, "braco": 10, "cacamba": 10}, objetos=pedra)
```

É a base dos Notebooks 4 (toras e pedras) e 5 (escavação). Se a pose inicial enterra a caçamba, `carregar` avisa; `cacamba_no_solo=False` desliga esse contato.

A ficha também traz a **característica de vazão** das válvulas (linear, abertura rápida ou igual porcentagem), que muda a suavidade da operação ([figura](referencias/curvas_vazao.png)).

A primeira ficha é a **Volvo EC200D** (19,8 t), feita com os dados do prospecto do fabricante. As posições dos pinos e as massas que o prospecto não traz foram **ajustadas** aos resultados que ele publica. O modelo gerado reproduz:
- as faixas de trabalho e as forças ISO 6015 com erro de até 3%;
- a tabela de elevação ISO 10567 com erro mediano de 2–3%.

Veja o relatório completo em [`referencias/validacao_volvo_ec200d.md`](referencias/validacao_volvo_ec200d.md).

### Proteção contra autodano

O treinador precisa mostrar quando uma operação descuidada danifica a própria máquina:

```python
from escavadeira.protecao import MonitorDanos
mon = MonitorDanos(m, d, "volvo_ec200d")
# no laço: c.aplicar(joystick, dt); mujoco.mj_step(m, d); mon.passo()
print(mon.relatorio())
```

O monitor registra quatro tipos de evento:
- o implemento bate na esteira, na cabine, na estrutura ou na haste do cilindro da lança;
- o cilindro chega ao batente rápido demais;
- o alívio fica aberto por tempo demais;
- o implemento sofre esforço lateral (varrer com o giro).

Com `ControleTaxa(..., assistencia=True)` um assistente impede as interferências.

Com a caçamba padrão da EC200D, a cabine fica **fora de alcance**, como mostra o raio mínimo de giro frontal de 3,65 m do prospecto. O dano realista é a caçamba bater na esteira ao girar com o implemento baixo. Detalhes em [`modelos/fichas/FORMATO.md`](modelos/fichas/FORMATO.md).

A ficha `volvo_ec200d_desgastada` herda a anterior e muda só folgas, vazamento, atrito e histerese: é o cenário "máquina gasta" do treinador.

Todos os notebooks usam a ficha da EC200D. O protótipo genérico `modelos/escavadeira.xml` (caçamba de acionamento direto, sem quadrilátero, parâmetros típicos da classe) ficou só para a conferência do RNEA em quaternions contra o MuJoCo (`valida_mujoco.py` e Notebook 2, Seção 1), que precisa de uma cadeia aberta sem restrições.

## Referências

* B. Graf, *Quaternions and Dynamics*, EPFL (2007), [arXiv:0811.2889](https://arxiv.org/abs/0811.2889).
* J. Lee, B. Kim, D. Sun, C. Han, Y. Ahn, *Development of Unmanned Excavator Vehicle System for Performing Dangerous Construction Work*, *Sensors* **19**, 4853 (2019), doi:10.3390/s19224853.
* E. Todorov, T. Erez, Y. Tassa, *MuJoCo: A physics engine for model-based control*, IROS 2012.
* F. F. A. Silva, J. J. Quiroz-Omaña, B. V. Adorno, *Dynamics of Mobile Manipulators using Dual Quaternion Algebra*, [arXiv:2007.08444](https://arxiv.org/abs/2007.08444).

Veja também [`referencias/estudo_referencias.md`](referencias/estudo_referencias.md).
