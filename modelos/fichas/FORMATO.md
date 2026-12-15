# Fichas de máquina (`ficha-escavadeira/1`)

Uma ficha é um arquivo JSON com **tudo o que distingue uma escavadeira de outra**: geometria, massas, hidráulica, atrasos de comando, folgas e os dados publicados que servem para validar o modelo. O código não guarda números de máquina; ele lê uma ficha:

```python
from escavadeira import sim
m, d = sim.carregar(ficha="volvo_ec200d")                 # modelo MuJoCo gerado da ficha
c = sim.ControleTaxa(m, d, ficha="volvo_ec200d")          # joystick com os atrasos da ficha
```

- Esquema formal: [`../esquema/ficha_escavadeira.schema.json`](../esquema/ficha_escavadeira.schema.json) (JSON Schema 2020-12).
- Leitura e verificação: `escavadeira/ficha.py`.
- Geração do MJCF: `escavadeira/mjcf.py`.
- Confronto com os dados publicados: `python ferramentas/valida_ficha.py`.

## Convenções

- **Unidades SI** (m, kg, s, N, Pa, m³), **ângulos em graus**.
- **Referencial do chassi:** origem no solo, sobre o eixo de giro; x para a frente, y para a esquerda, z para cima.
- **Referencial do giro:** origem no eixo de giro, no plano do rolamento.
- **Pinos do implemento:** coordenadas `[x, z]` no referencial do giro, com a máquina parada na **pose de referência** (o plano de simetria é y = 0).
  - É assim que se mede uma máquina real: fotografia lateral ou trena numa única pose.
  - No modelo, essa pose corresponde a todos os ângulos de junta iguais a zero.

## Valores e procedência

Todo valor numérico pode ser escrito de duas formas:

```json
"bitola": 2.20,
"tempo_morto": {"valor": 0.15, "faixa": [0.10, 0.60], "fonte": "yamamoto2025", "nota": "medido numa máquina de 13 t"}
```

- **`fonte`** aponta para a seção `fontes`. Sem `fonte`, vale a `fonte_padrao` da seção mais próxima.
  - Toda fonte declara um **`tipo`**: `catalogo`, `manual`, `norma`, `artigo`, `software`, `medicao`, `ajuste`, `estimativa` ou `hipotese`.
  - `f.resumo_procedencia()` conta os valores por tipo: mostra quanto do modelo é dado e quanto é suposição.
- **`faixa`** é o intervalo plausível.
  - `f.amostrar(rng, ["comando.*"])` sorteia dentro das faixas, o que serve para aleatorizar cenários e fazer análise de sensibilidade.
  - A verificação acusa valores fora da própria faixa.

## Seções

| Seção | Conteúdo | Usada por |
|---|---|---|
| `maquina`, `convencoes`, `fontes` | identificação, convenções, referências | documentação, procedência |
| `geometria.material_rodante` | bitola, sapata, comprimento de contato, alturas | contato com o solo, tombamento |
| `geometria.estrutura_superior` | largura, raio traseiro, alturas; `olho_operador` [x, y, z] e `inclinacao_olhar` (graus) | visual; câmera `cabine` (vista do operador) |
| `geometria.cacamba_casca` | `perfil` lateral [[u, v], ...] (u = fração do eixo pino_cacamba→dente, v = metros para o lado do pino da biela), `largura_interna`, `espessura`, `numero_dentes`, `raio_dentes`, `capacidade_coroada` | casca de placas (fundo e costas em caixas, laterais em malha convexa, dentes em cápsulas) com `contype=4 conaffinity=4`: toca o solo (`conaffinity=5`) e objetos soltos (`contype=4 conaffinity=5`), não a própria máquina. `sim.carregar(objetos=...)` põe objetos; `cacamba_no_solo=False` desliga o contato com o chão |
| `geometria.pose_referencia` | ângulos da pose em que os pinos são dados | **só referencial**, não pose física. A pose física padrão de `sim.carregar` é a de transporte (`sim.pose_transporte`) |
| `geometria.colisao` | formas simplificadas para colisão: `capsula` entre dois pinos, `caixa` fixa no corpo, `caixa_eixo` alinhada a dois pinos | geoms `col_*` e pares de contato |
| `geometria.pinos` | nome → `[x, z]` na pose de referência | corpos, sites, cilindros |
| `geometria.corpos` | árvore: `pai`, `pivo` (pino da junta), `pinos` presos ao corpo | juntas e sites do MJCF |
| `geometria.fechamentos` | laços fechados (quadrilátero da caçamba): dois corpos que compartilham um pino | `<connect>` |
| `geometria.cilindros` | pinos de base e haste, diâmetros, curso, comprimento recolhido, quantidade | tendões com limites = curso. A validação exige recolhido − curso ≥ 0,35 m (olhais, fundo, pistão e guia), senão o pistão não cabe na camisa. No desenho (`sim.desenhar_cilindros`, usado pelo `Renderizador`), a camisa sai do pino da base e a haste do pino da ponta, ambas com `recolhido − 0,12 m`, sobre a linha entre os pinos; o par da lança fica um de cada lado |
| `massas.corpos` | massa, CG e caixa equivalente (ou `inercia` explícita), por corpo ou por componentes | `<inertial>` |
| `hidraulica` | arquitetura, fluido (β do óleo e das mangueiras), bombas, funções (alívio, volumes mortos, ζ, `regeneracao`), motor de giro, circuito (`circuito`: bomba principal e de confluxo de cada função, regras de prioridade `{bomba, funcao, sentido, sobre}`, controle de potência), válvulas (`valvulas`: margem do load sensing, Δp de saída, razão de velocidade de recolhimento, antirricochete), vazamento, atritos | rigidez e amortecimento dos atuadores, forças máximas, velocidades; modelo de pressões |
| `comando` | tempo morto, constantes de tempo (linha piloto e carretel), zona morta, histerese, característica de vazão das válvulas; `por_funcao` sobrepõe | `escavadeira/comando.py` |
| `folgas` | folga diametral dos pinos (nova e limite de desgaste), folgas do giro | Notebook 3 (ainda não entram no MJCF) |
| `protecao` | pares que não podem se tocar, distâncias de alerta, amortecimento e velocidades de fim de curso, tempos de alívio, momento lateral no pé da lança | `escavadeira/protecao.py`, `sim.ControleTaxa` |
| `validacao` | faixas de trabalho, dimensões de transporte (comprimento total e altura da lança, na pose `sim.pose_transporte`), forças ISO 6015, giro, tabela de elevação ISO 10567 | `ferramentas/valida_ficha.py` |

### Regras da geometria

- Cada corpo do implemento gira em torno do seu `pivo`, com o eixo perpendicular ao plano lateral.
- Um pino listado em `pinos` fica preso a esse corpo.
- Um cilindro aciona o corpo **de mesmo nome** (`lanca`, `braco`, `cacamba`).
- Os limites das juntas **não** são dados: saem dos cilindros, que vão de `comprimento_recolhido` a `comprimento_recolhido + curso`. É assim na máquina real, em que o fim de curso do cilindro é o batente.
- Corpos que não estão na cadeia até a `ponta` (balancim e biela) são passivos e fecham o laço por `fechamentos`.

### Como as grandezas físicas viram parâmetros do MuJoCo

- **Rigidez do óleo:** `k = n·(β_cab·A²/V_cab + β_haste·A_a²/V_haste)` a meio curso, com `V = volume_morto + área × curso/2`. O β de cada câmara é o **efetivo** de óleo + mangueiras (eq. 13 de Jaiswal et al. 2024): `1/β_ef = 1/β_óleo + (V_morto/V)/β_mangueira`.
- **Amortecimento:** `kv = 2ζ·√(k·m_ef)`. A massa efetiva `m_ef` vista pelo cilindro é calculada no próprio modelo, com o quadrilátero fechado.
- **Força máxima:** pressão de alívio × área do pistão (avanço) e × área anular (retorno).
- **Atrito do cilindro:** a parte viscosa vira o `damping` do tendão e a de Coulomb, o `frictionloss`.
- **Velocidades máximas em vazio:** `vazão das bombas da função / área`.

### Dois modelos hidráulicos

`sim.carregar(ficha=..., hidraulica=...)` gera um de dois modelos. `sim.criar_controle(m, d, ficha=...)` devolve o controle certo para cada um, com a mesma interface `aplicar(joystick, dt)`.

| | `"servo"` (padrão) | `"pressao"` |
|---|---|---|
| Atuador | servo de posição (`kp`, `kv` acima) | força `p_a·A_a − p_b·A_b` |
| Estado hidráulico | nenhum (a referência integra a velocidade) | pressão de cada câmara |
| Controle | `sim.ControleTaxa` | `escavadeira/hidraulica.py`, `ControleHidraulico` |
| Velocidade × carga | não depende da carga até o alívio | cai quando falta potência; descer com carga é mais rápido |
| Funções simultâneas | independentes | dividem a vazão das bombas |
| Custo (EC200D) | ~30× o tempo real | ~14× o tempo real |

O modelo de pressões segue o método dos volumes concentrados de Jaiswal et al. (2024):
- `ṗ = β_ef/V·(−dV/dt + ΣQ)`;
- entrada compensada (load sensing), com a vazão pedida = abertura × vazão nominal, que cai perto do alívio;
- saída por orifício `Q = C·u·√Δp`, dimensionado por `queda_pressao_saida`;
- divisão de vazão quando a soma passa da vazão ou da potência das bombas;
- alívio e anticavitação por câmara;
- vazamento interno;
- válvula antirricochete do giro.

O modelo servo é a linearização desse: `k` é a derivada da força em relação ao curso com as câmaras fechadas.

### Característica de vazão das válvulas

`comando.caracteristica_vazao` dá a curva vazão relativa × abertura do carretel, aplicada depois da zona morta (Jaiswal et al. 2024, Fig. 3):

| `forma` | `q(u)` | Efeito na operação |
|---|---|---|
| `linear` | `u` | |
| `abertura_rapida` | `1 − (1 − u)^k`, `k = expoente_abertura_rapida` | resposta brusca, pouca resolução no início |
| `igual_porcentagem` | `(R^u − 1)/(R − 1)`, `R = razao_igual_porcentagem` | controle fino perto do neutro |

`mistura` (0..1) leva da reta à forma escolhida, como o controle deslizante do artigo. `pontos: [[u, q], ...]` substitui a fórmula por uma tabela, por exemplo a curva medida de uma válvula. `por_funcao.<f>.caracteristica_vazao` vale só para uma função. A figura [`referencias/curvas_vazao.png`](../../referencias/curvas_vazao.png) mostra as três curvas e a resposta da lança a uma rampa do joystick.

### Proteção contra autodano (`protecao`)

O monitor (`escavadeira/protecao.py`, classe `MonitorDanos`) registra quatro tipos de evento. Cada evento tem o nível `alerta` ou `dano`.

| Evento | O que mede | Parâmetros da ficha |
|---|---|---|
| `interferencia` | contato entre as formas de `geometria.colisao` listadas em `interferencias.pares` (caçamba × esteiras, cabine, estrutura, lança; braço × esteiras, cabine, estrutura). Também a caçamba encostando na haste exposta de um cilindro. | `pares`, `cilindros_expostos`, `raio_haste`, `forca_dano` |
| `fim_de_curso` | velocidade do cilindro ao chegar ao batente | `velocidade_alerta`, `velocidade_dano` |
| `alivio` | tempo seguido com a força no limite do alívio (alavanca mantida contra o batente ou contra a carga) | `tempo_alerta`, `tempo_dano` |
| `esforco_lateral` | momento fora do plano no pino do pé da lança: varrer com o giro ou bater de lado. É filtrado com a constante de tempo da estrutura flexível. | `momento_alerta`, `momento_dano`, `constante_tempo_filtro` |

Dois parâmetros mudam a dinâmica, e não só a contagem de eventos:
- **Amortecimento de fim de curso:** nos últimos `comprimento_amortecimento` do curso, mesmo com a força no alívio, a velocidade do cilindro não passa de `fator_velocidade_residual × vmax` no batente. Numa máquina gasta o fator é maior, e o batente é atingido mais rápido. Em direção ao batente, o amortecedor vira amortecimento do tendão, integrado de forma implícita pelo MuJoCo:
  - no modelo servo é `c = F_alívio/v_perm`;
  - no de pressões é o orifício da cavidade do cabeçote, `F = A·(A·v/C)²`, com a pressão na cavidade limitada a `pressao_pico_relativa × alívio`. Sem esse limite, a caçamba carregada chega ao batente com forças de mais de 10× a do alívio, e a restrição do quadrilátero cede (a caçamba salta para a outra montagem e a simulação diverge).

  Com a máquina nova, o cilindro chega ao batente a ~0,06 m/s, abaixo de `velocidade_alerta`. A exceção é a caçamba no fim do fechamento, no modelo servo: ali a alavanca é curta (~0,1 m/rad), e a caçamba quica contra a restrição elástica do quadrilátero; o pistão chega a ~0,12 m/s.
- **Assistente anticolisão** (`ControleTaxa(..., assistencia=True)`): reduz só os comandos que aproximam o implemento de uma interferência. Prevê a distância de parada `v·t_resposta + v²/2a`, com `a = desaceleracao_frenagem`, e escala o comando entre `distancia_alerta` e `distancia_minima`. É um recurso do treinador, inspirado nos limitadores de altura e de alcance do mercado. A EC200D de série não o tem.

Os limiares são **hipóteses** (`"tipo": "hipotese"`) com faixa, à espera de dados do fabricante ou de medição.

## Herança: variantes de uma máquina

Uma ficha com `"herda": "<id>"` contém **só o que muda** e é aplicada sobre a base como *JSON Merge Patch* (RFC 7386):

- objetos se mesclam;
- listas são substituídas;
- `null` apaga.

Exemplo: [`volvo_ec200d_desgastada.json`](volvo_ec200d_desgastada.json), a mesma máquina com folgas, vazamento e histerese de uma máquina gasta. Outros usos: outro braço, outra caçamba, a mesma máquina medida pelos alunos.

## Fichas disponíveis

| Ficha | O que é | Validação |
|---|---|---|
| `volvo_ec200d` | Volvo EC200D (19,8 t), lança 5,7 m, braço 2,9 m | [`referencias/validacao_volvo_ec200d.md`](../../referencias/validacao_volvo_ec200d.md) |
| `volvo_ec200d_desgastada` | cenário "máquina gasta" sobre a anterior | herda a da base |

## Como criar a ficha de outra máquina

1. **Copie** `volvo_ec200d.json` e troque o `id`, a `maquina` e as `fontes`.
2. **Preencha** com a ficha técnica da nova máquina:
   - dimensões, massa operacional e massas dos componentes;
   - cilindros (diâmetro e curso);
   - bombas, pressões, giro;
   - faixas de trabalho, forças e a tabela de elevação, em `validacao`.
3. **Pinos:** se o prospecto tiver desenhos vetoriais em escala (faixas de trabalho, vista lateral), meça os furos dos pinos, como faz `ferramentas/mede_prospecto.py` para a EC200D. Assim as faixas, as forças e a tabela de elevação ficam como verificação independente. Sem desenho, ajuste os pinos com `ferramentas/ajusta_geometria.py`, adaptando os alvos, sabendo que o ajuste não é único. As massas desconhecidas saem do ajuste (etapa D). Se puder medir a máquina, use a medição, com `"tipo": "medicao"`.
4. **Rode `python ferramentas/valida_ficha.py <id>`** até a validação ficar dentro das tolerâncias.
