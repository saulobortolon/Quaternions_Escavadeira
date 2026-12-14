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
| 2 | Modelo multicorpo e parametrização realista: Newton-Euler em quaternions × MuJoCo, ficha técnica, ISO 6015, estabilidade estática e tabela de elevação (ISO 10567) | — | — | 🚧 |
| 3 | Hidráulica e não linearidades: bomba e divisão de vazão, zona morta, histerese, tempo morto, compressibilidade, vazamento, atrito, folgas | — | — | 🚧 |
| 4 | Treinador virtual: contato e escavação, tombamento e escorregamento, esforços e fadiga, suavidade, máquina nova × gasta, *replay* de operador real | — | — | 🚧 |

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
  rnea.py         Newton-Euler recursivo da escavadeira, todo em quaternions
  sim.py          utilitários MuJoCo: rampa, atrito, carga, renderização, controle por taxa
modelos/
  escavadeira.xml escavadeira de ~20 t em MJCF: chassi livre, cilindros como tendões, válvulas de alívio
ferramentas/
  fonte_XX_*.py   FONTE de cada notebook (gera as versões colab/ e local/)
  valida_mujoco.py  testes: identidades de Graf e RNEA × MuJoCo (precisão de máquina)
referencias/    estudo crítico das referências
```

**Para editar um notebook, edite a fonte e regenere as duas versões:**

```bash
cd ferramentas && python fonte_01_quaternions.py
```

O teste automático (GitHub Actions) verifica três coisas:
- os notebooks estão em dia com as fontes;
- a biblioteca reproduz o MuJoCo;
- todos os notebooks locais executam sem erro.

## Modelo da máquina

Os parâmetros são típicos da classe de 20–22 t e **não correspondem a nenhum modelo comercial específico**.

| Elo | Massa | Comprimento |
|---|---|---|
| Chassi e esteiras | 7,5 t | — |
| Superestrutura | 12 t | — |
| Lança | 1,9 t | 5,7 m |
| Braço | 0,95 t | 2,9 m |
| Caçamba | 0,8 t, mais a carga | — |

Os cilindros hidráulicos são tendões espaciais entre pinos, e o comprimento do tendão é o curso do cilindro. A válvula de alívio é modelada como limite de força: 34,3 MPa × área do pistão.

Duas simplificações atuais:
- a caçamba é acionada diretamente pelo cilindro, sem o quadrilátero articulado;
- só as esteiras colidem com o solo.

## Referências

* B. Graf, *Quaternions and Dynamics*, EPFL (2007), [arXiv:0811.2889](https://arxiv.org/abs/0811.2889).
* J. Lee, B. Kim, D. Sun, C. Han, Y. Ahn, *Development of Unmanned Excavator Vehicle System for Performing Dangerous Construction Work*, *Sensors* **19**, 4853 (2019), doi:10.3390/s19224853.
* E. Todorov, T. Erez, Y. Tassa, *MuJoCo: A physics engine for model-based control*, IROS 2012.
* F. F. A. Silva, J. J. Quiroz-Omaña, B. V. Adorno, *Dynamics of Mobile Manipulators using Dual Quaternion Algebra*, [arXiv:2007.08444](https://arxiv.org/abs/2007.08444).

Veja também [`referencias/estudo_referencias.md`](referencias/estudo_referencias.md).
