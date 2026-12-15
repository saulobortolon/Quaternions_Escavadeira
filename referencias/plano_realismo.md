# Realismo do simulador: avaliação das referências e plano revisado

## 1. Avaliação do levantamento sobre folgas, histerese e datasets

Cada referência foi conferida por busca na web em dez/2026, lendo os resumos; os textos completos não foram lidos.

| Referência citada | Existe? | O que o levantamento diz × o que a fonte diz |
|---|---|---|
| Sepehri, Sassani, Lawrence & Ghasempoor, *ASME JDSMC* 118(3), 1996 | ✅ (pp. 463–467, não 469) | **Conclusão invertida.** O resumo afirma que o modelo convencional de folga foi **ineficiente e desnecessário**, tanto no custo computacional quanto no resultado final. Os efeitos observados (atraso no início do giro e *overshoot* no controle de velocidade) são atribuídos ao **atrito *stick-slip***. Além disso, **atrito seco e vazamento** pesam tanto quanto a folga nas pressões das linhas. |
| Tafazoli, Lawrence & Salcudean, *IEEE T-RA*, 1999 (+ ICRA 1996) | ✅ (referência clássica da UBC) | Coerente: identificação de atrito nos cilindros de uma miniescavadeira. |
| Egli & Hutter, *RA-L* 7(2), 2022 | ✅ | Coerente; a máquina é uma Menzi Muck M545 de 12 t, com hidráulica de dois estágios. |
| Werner et al., *High Precision Hydraulic Excavator Control for Heavy-Duty Grading*, RSS 2026 | ✅ | O artigo trata de máquinas *Load Sensing* e *Negative Flow Control*. Não confirmei a parte do "modelo de 2ª ordem com tempo morto". |
| Yamamoto et al., *A Position Controller for Hydraulic Excavators With Deadtime and Regenerative Pipelines*, *IEEE TASE* 22, 2025 | ✅ (o levantamento dá o ano como "2024/2026") | **Tempo morto de 0,1–0,6 s confirmado**, medido numa escavadeira de 13 t. |
| Gruetter et al., arXiv:2509.17683 (2025) | ✅ | Escavação de rochas por aprendizado por reforço, numa máquina de 12 t. Não confirmei a "zona morta dependente da direção". |
| arXiv:2609.29750 (2026) | ✅ | A carga média é de **6,5 kg por ciclo**: é uma plataforma de pequena escala, pouco útil para parâmetros de uma máquina de 20 t. |
| Chen et al., *Lubricants* 12(4), 113, 2024 | ✅ (título ligeiramente diferente) | Os esforços nos pinos vêm de protótipo virtual, conferido com extensômetros; o desgaste é estimado pela lei de Archard por elementos finitos. |
| *Performance Improvement of a Two-Stage Proportional Valve*, *ASME JDSMC* 143(7) 071005 | ❌ **não encontrado** | Os números de histerese (5,3% → 2,6%) **não têm fonte verificável**. O mais próximo é Bu & Yao, *Performance Improvement of Proportional Directional Control Valves*, IMECE 2000, um anais de congresso e não um periódico. |
| FlywheelAI `excavator-dataset` (Hugging Face) | ✅ | É de uma **Volvo EC380 (38 t)**, não da classe de 20 t. Tem **só joysticks a 25 Hz e vídeo**: nenhum ângulo de junta, pressão ou força. As convenções de sinal diferem entre páginas, e é preciso conferir no README oficial. |
| UCI *Condition Monitoring of Hydraulic Systems* (Helwig et al., 2015) | ✅ (conhecido; DOI não reconferido) | É uma **bancada de testes**, não uma escavadeira. Serve para análise de sinais, não para transferir parâmetros. |

### Críticas principais
1. **A tabela de "valores reais de manutenção" não tem nenhuma fonte por linha.** O formato tabular dá uma autoridade que os números não têm. Os valores são plausíveis em ordem de grandeza, mas devem ser tratados como **hipóteses** até serem confrontados com manuais de manutenção (OEM), normas ou medições.
2. **Ênfase errada na folga.** O próprio estudo experimental mais citado (Sepehri 1996) aponta atrito *stick-slip* e vazamento como dominantes, e o modelo detalhado de folga como dispensável. A folga importa para **precisão, impactos e fadiga**, não para a dinâmica de resposta.
3. **Mistura de arquiteturas.** A "saturação magnética da bobina" só existe em válvulas **eletro-hidráulicas**. Muitas máquinas de 20 t usam joystick de **pilotagem hidráulica**. A arquitetura (pilotagem hidráulica ou eletro-hidráulica; *Load Sensing*, *Negative Flow Control* ou controle positivo) precisa ser escolhida explicitamente.
4. **Lankarani-Nikravesh no treinador é inviável em tempo real.** O contato pino-bucha é muito rígido e exige passos de cerca de 10⁻⁵ s, enquanto o treinador usa 2·10⁻³ s. O modelo de contato serve como **referência offline** para calibrar um modelo reduzido.
5. **Lacunas importantes que o levantamento não cobre:**
   - **limite de potência da bomba e divisão de vazão** entre funções simultâneas, como subir a lança enquanto gira (é o que o operador mais sente);
   - **vazamento interno**;
   - **ISO 10567 (capacidade de elevação)**, que dá validação direta do tombamento;
   - **ISO 6015 (forças de escavação)**;
   - **fichas técnicas públicas** da classe de 20 t.

### Correção de uma estimativa minha anterior
Eu havia estimado **43 mm** na ponta para "0,3° de folga na coroa de giro". Esse ângulo é exagerado. A folga entre pinhão e coroa é **linear**, medida no primitivo. Com raio primitivo da coroa de ≈ 0,5 m:

| Folga pinhão–coroa | Folga angular | Deslocamento na ponta (8 m de alcance) |
|---|---|---|
| 0,3 mm | 0,034° | **≈ 5 mm** |
| 0,8 mm | 0,09° | ≈ 13 mm |

A folga do redutor, refletida pelo pinhão, é da mesma ordem. Já a **folga de basculamento do rolamento de giro** (2 mm num diâmetro de ≈ 1,2 m, ou ≈ 0,1°) dá **≈ 14 mm na vertical** na ponta.

---

## 2. Princípios do plano revisado

1. **Ancorar em dados públicos verificáveis antes de tudo:**
   - **fichas técnicas** de uma máquina de referência da classe de 20 t: massa operacional, dimensões, forças de escavação pela ISO 6015, velocidade e torque de giro, vazão da bomba e pressão de alívio;
   - **tabelas de capacidade de elevação pela ISO 10567**, em que a carga nominal é o menor entre 75% da carga de tombamento e 87% da capacidade hidráulica.

   As tabelas de elevação são a **validação mais forte** do modelo de tombamento e estão publicadas nos catálogos.
2. **Hierarquia de fidelidade:**
   - modelo **de tempo real** para o treinador (MuJoCo, Δt = 2 ms, não linearidades em forma reduzida);
   - modelos **de referência offline** para calibrá-lo (contato pino-bucha de Lankarani-Nikravesh, dinâmica das pressões com Δt pequeno).

   Isso é em si um conteúdo de engenharia: como e por que reduzir modelos.
3. **Prioridades da hidráulica, na ordem de impacto na experiência do operador:**
   1. tempo morto e atraso da válvula;
   2. limite de potência e divisão de vazão;
   3. zona morta;
   4. compressibilidade;
   5. atrito *stick-slip* e vazamento;
   6. folgas.
4. **Parâmetros como faixas, não números únicos.** Cada parâmetro incerto entra como intervalo, com **origem documentada**: norma, ficha técnica, artigo ou hipótese. Os cenários "máquina nova" e "máquina gasta" e a aleatorização sorteiam dentro dessas faixas.
5. **Dados reais com escopo honesto:**
   - FlywheelAI → estatísticas de comando de operadores e *replay*, reescalados para a máquina de 20 t;
   - UCI → exercício de análise de sinais;
   - nenhum dos dois valida a dinâmica.

## 3. Plano revisado (6 notebooks + 1 extensão)

| # | Notebook | Conteúdo | Validação / dado real |
|---|---|---|---|
| 1 | Quaternions e dinâmica de rotação | ✅ pronto | Identidades de Graf; RNEA × MuJoCo |
| 2 | **Modelo multicorpo e parametrização realista** (📝 1ª versão: `local/02_multicorpo.ipynb`) | <ul><li>Newton-Euler em quaternions × MuJoCo</li><li>geometria e massas ajustadas à ficha técnica da máquina de referência</li><li>forças de escavação pela ISO 6015</li><li>**estabilidade estática e tabela de elevação pela ISO 10567**</li><li>exercício: corrigir o código do Gemini</li></ul> | Tabela de elevação do catálogo; alcance e forças da ficha técnica |
| 3 | **Hidráulica e não linearidades** (📝 1ª versão: `local/03_hidraulica.ipynb`) | <ul><li>✅ arquitetura da EC200D: pilotagem hidráulica + *Load Sensing* com duas bombas (P1: lança e caçamba; P2: braço e giro; hipótese da ficha)</li><li>✅ limite de potência total, confluxo (lança e braço nas duas bombas) e prioridades (lança subindo e giro sobre o braço; proporcional tipo LUDV no mesmo nível)</li><li>✅ válvula com zona morta, histerese e tempo morto de 0,1–0,6 s; característica de vazão</li><li>✅ pressões nas câmaras (β, mangueiras), o servo como linearização, vazamento, cavitação</li><li>🔶 atrito de Stribeck nos cilindros e no giro (curva e exercícios; o modelo ainda usa Coulomb + viscoso)</li><li>✅ regeneração do braço (retenção haste → pistão, retorno estrangulado, corte pela pressão de entrada) e da lança (pistão → haste na descida, só com a carga puxando, 30% da vazão da bomba)</li><li>⏳ folgas em modelo reduzido, calibrado por um estudo offline de Lankarani-Nikravesh numa junta</li><li>✅ estudo de caso do giro inspirado em Sepehri (1996): partida e frenagem no alívio, antirricochete</li></ul> | Tempos de ciclo e velocidade de giro da ficha técnica; tempo morto de Yamamoto (2025); exercício com o dataset UCI |
| 4 | **Objetos discretos** | <ul><li>toras de madeira (cilindros), pedras (paralelepípedos, cubos) e blocos de meio-fio grandes em relação à caçamba</li><li>corpos rígidos com massa e atrito da ficha do material; contato com a casca da caçamba, o solo e entre si</li><li>pegar, levantar, girar e soltar sem deixar cair; empilhar</li><li>carga fora do centro: tombamento e esforço lateral</li><li>variante com garra (*grapple*) para toras</li></ul> | Massas específicas e atritos de tabela; tempos de ciclo medidos pelos alunos |
| 5 | **Escavação em argila e areia, bota-fora e caminhão** | <ul><li>solo híbrido: *heightfield* editável (o MuJoCo segue as mudanças de `hfield_data` na colisão) + material dentro da caçamba como massa concentrada (ou poucas partículas)</li><li>força de corte pela equação fundamental de movimentação de terra (Reece; McKyes)</li><li>empolamento, fator de enchimento da caçamba, ângulo de repouso do monte</li><li>adesão da argila (material que gruda e não sai ao despejar)</li><li>estabilidade da parede da vala (Rankine/Culmann) e borda que cede sob a esteira</li><li>bota-fora ao lado da vala e carregamento de caminhão (volume, derramamento, distribuição)</li></ul> | Parâmetros de solo de tabela (coesão, atrito interno, densidade); produtividade nominal de catálogo |
| 6 | **Treinador virtual** | <ul><li>tarefas dos Notebooks 4 e 5 como níveis</li><li>tombamento e escorregamento dinâmicos</li><li>métricas:<ul><li>margem de estabilidade;</li><li>uso do atrito;</li><li>picos de pressão e esforço nos pinos;</li><li>contagem de ciclos de fadiga (*rainflow*);</li><li>*jerk*;</li><li>impactos nas folgas;</li></ul></li><li>cenários máquina nova × gasta e teleoperação com latência (Lee 2019)</li><li>*replay* de operador real (FlywheelAI)</li><li>pontuação</li></ul> | Estatísticas de comando do dataset FlywheelAI |

| 7 | **Dual-quaternions e ScLERP** (📝 1ª versão: `local/07_descarga_dq.ipynb`) | <ul><li>números duais, pose como dual-quaternion, composição</li><li>cadeia da EC200D em dual-quaternions × MuJoCo</li><li>movimento de parafuso (Chasles): exponencial da velocidade das esteiras, eixo no centro da curva</li><li>ScLERP × interpolação separada (dependência do ponto escolhido)</li><li>cenário: máquina em curva e girando no sentido horário descarrega pedras num vagão em movimento; plano no referencial do vagão × no da máquina; cinemática inversa ponderada (4 juntas, 6 GDL)</li><li>⚠️ exercício de cinemática: andar operando o implemento é erro de procedimento (o Notebook 6 penaliza)</li></ul> | Cadeia em dual-quaternions × MuJoCo (precisão de máquina); modelo de esteira simplificado (mola rígida com patinagem por aderência), sem divisão de vazão com a translação |

**Pré-requisito comum dos Notebooks 4 e 5: a casca da caçamba** (✅ feita; ver §4, "Casca da caçamba").

**Protótipos já medidos** (para escolher a técnica dos Notebooks 4 e 5):
- **Partículas** (esferas de 6 cm, passo de 2 ms): 125 partículas → 5,5× o tempo real; 500 → 1,2–1,4×; 1000 → 0,7×; 2000 → 0,4×. Uma caçamba de 0,8 m³ com esferas de 6 cm teria ~5000 partículas, ou seja, não roda em tempo real. Por isso o solo é híbrido.
- **Heightfield editável:** alterar `m.hfield_data` durante a simulação muda a colisão no passo seguinte (verificado: uma esfera passa a repousar na nova altura). A imagem exige reenviar o *heightfield* ao renderizador.

## 4. Parâmetros do hydrasim e fichas de máquina

### O que dá para aproveitar do hydrasim
O [hydrasim](https://github.com/LoneWolfDog/hydrasim) (MIT) tem um arquivo de parâmetros para a classe PC200 e um documento que diz a origem de cada um (`docs/physics_constants.md`). Ele serve como **fonte de faixas da literatura**, não como dado de máquina.

| Parâmetro do hydrasim | Uso na ficha | Motivo |
|---|---|---|
| zona morta 4–6% e histerese 3–4% da válvula; constante de tempo do carretel 12 ms | ✅ valor e faixa | Valores típicos de catálogo de válvulas proporcionais; o próprio hydrasim diz que não foram medidos |
| atrito de Stribeck dos cilindros (3,5 kN estático, 2,2 kN de Coulomb, 8 kN·s/m) | ✅ valor e faixa | Ordem de grandeza coerente |
| vazamento interno 10⁻¹³ m³/(s·Pa) | ✅ com faixa de 1,4·10⁻¹⁶ (novo, ISO 10100) a 10⁻¹² | A faixa importa mais do que o valor |
| torque do freio de giro 65 kN·m | ✅ | Coerente com os 69,2 kN·m do prospecto da EC200D |
| diâmetros de haste da PC200-8 | ✅ como estimativa | O prospecto da EC200D não traz as hastes |
| β = 10⁸ Pa | ❌ | Escolha numérica: o próprio documento admite que deixa a frequência hidráulica 3,7 vezes mais baixa. A ficha usa 10⁹ Pa, com faixa de 3·10⁸ a 1,6·10⁹ |
| geometria dos cilindros (`cyl_geom`) | ❌ | Documentada como "valor inicial não conferido". O braço fica fora da faixa empírica, a caçamba não tem quadrilátero e o cilindro da lança está do lado errado |
| inércias concentradas (lança 8·10⁴ kg·m²) | ❌ | Inconsistentes com as próprias massas: 2500 kg a 2,85 m dão cerca de 2,7·10⁴ kg·m² |
| tempo morto, folga de pinos e de giro | — | **O hydrasim não tem.** A "backlash" dele é a histerese do comando da válvula, não folga mecânica |

### Fichas de máquina
A escolha da máquina deixou de bloquear o projeto:
- **Formato:** cada máquina é uma ficha JSON ([`modelos/fichas/FORMATO.md`](../modelos/fichas/FORMATO.md)) com geometria, massas, hidráulica, comando (atrasos e não linearidades), folgas e dados de validação. Cada valor tem fonte e faixa.
- **Modelo:** o MuJoCo é gerado da ficha.
- **Primeira ficha:** **Volvo EC200D**.
  - **Do prospecto:** dimensões, massas da lança, do braço, da caçamba e do contrapeso, cilindros, bombas, pressões e giro.
  - **Medido nos desenhos do prospecto** (`ferramentas/mede_prospecto.py`): os pinos da lança, do braço e do quadrilátero. O desenho das faixas de trabalho (pág. 12) é vetorial e está em escala sobre uma grade de 1 m; os furos dos pinos são círculos do PDF.
    - a lança aparece em duas poses, o braço em três; as distâncias entre pinos do mesmo corpo se repetem entre poses (na lança, ao milímetro);
    - o pé da lança, escondido atrás da cabine, é o centro da rotação entre as duas poses da lança; a vista de transporte (pág. 11) dá o mesmo ponto a 4 cm;
    - a base do cilindro da lança, também escondida, é o ponto mais próximo dos eixos da haste em três poses (incerteza ~0,1 m); depois foi baixada 11 cm, dentro dessa incerteza, para acertar os 22 pontos da tabela de elevação limitados pela hidráulica (o recolhido do cilindro foi refeito para manter a faixa de ângulos da lança);
    - o quadrilátero da caçamba foi retocado em até 6 cm (os elos são curtos: 1 pt do desenho vale 57 mm, e a biela desenhada varia 7 cm entre as poses) para dar o giro de 175° e a força ISO 6015 da caçamba;
    - a caçamba (pinos e casca) e as massas continuam as do ajuste.
  - **Ajustado aos resultados publicados** (`ferramentas/ajusta_geometria.py`): divisão de massa entre chassi e estrutura superior e CG da estrutura → pontos de tombamento da tabela ISO 10567. Esse ajuste foi feito com a geometria anterior.
  - **Resultado, agora como verificação independente:** faixas, forças e dimensões de transporte com erro ≤ 2,4%; tabela de elevação com erro mediano de 2,1% nos pontos limitados por tombamento, que continuam independentes ([relatório](validacao_volvo_ec200d.md)). Os pontos limitados pela hidráulica deixaram de ser verificação: com a base do cilindro da lança do desenho, davam 7% (máx. 21%); usados para posicioná-la, ficam em 1,6%.
- **Lições para os alunos:**
  - antes de medir os desenhos, os pinos eram **ajustados** ao prospecto e também acertavam tudo com erro de ~3%, com o ressalto do cilindro da lança 1,3 m fora do lugar: o ajuste tem mais incógnitas do que dados (**identificabilidade**);
  - o próprio prospecto tem inconsistências: duas massas para a caçamba de 0,8 m³ e colunas de alcance máximo da tabela de elevação 0,1–0,2 m além do envelope.

### Proteção contra autodano
A máquina não pode se danificar por operação descuidada. Por isso a ficha ganhou formas de colisão (`geometria.colisao`) e a seção `protecao`, e a biblioteca ganhou `escavadeira/protecao.py`.

**Achados geométricos** (varredura de todas as poses alcançáveis):
- **Cabine:** a caçamba padrão não alcança a cabine. A menor folga é 0,6–0,9 m, coerente com o raio mínimo de giro frontal de 3,65 m do prospecto.
- **Esteiras:** com o giro a ~30° e o implemento baixo e recolhido, a caçamba invade a esteira em até 0,34 m. É o autodano realista.
- **Engate rápido** (+0,35 m na caçamba): a haste do cilindro da lança passa a ficar a 0,10 m, e a interferência com a esteira chega a 0,64 m.

**Duas correções na física do controle por taxa (só nos modelos de ficha):**
- **Anti-windup físico:** a referência fica no máximo `F_alívio/k` à frente da posição real, que é a compressão da coluna de óleo até abrir o alívio. Sem isso, a referência integrada "acumulava" movimento contra um obstáculo e o despejava depois. Também por isso a referência pode passar até `F_alívio/k` do batente: com a alavanca mantida no fim de curso, o pistão encosta e o alívio abre, como na máquina real.
- **Amortecimento de fim de curso:** é um amortecimento do tendão, ligado só na zona do amortecedor e só em direção ao batente, integrado de forma implícita pelo MuJoCo. Com a força no alívio, a chegada ao batente fica em `fator_velocidade_residual × vmax`. Resultado: a máquina nova chega a ~0,06 m/s, sem alerta (limiar 0,10 m/s), e a gasta a ~0,15 m/s, com alerta.

**Limitação:** o modelo é de corpos rígidos, então um impacto gera picos de momento irreais (MN·m em 2 ms). O momento lateral é filtrado com τ = 0,05 s, o 1º modo estimado da estrutura (~3 Hz). Modelar a flexibilidade da lança fica como extensão possível do Notebook 3.

**Correção posterior (casca da caçamba):** a caixa de colisão da caçamba (`caixa_eixo` entre o pino da caçamba e o dente) estava do lado errado da corda pino→dente. O volume fica do lado do pino da biela. A caixa foi corrigida e aumentada para envolver a casca (0,90 m de altura). Refeita a varredura de interferências, as conclusões não mudam: caçamba × esteira esquerda −0,35 m (giro 30°), todo o resto com folga ≥ 0,28 m. A caixa continua conservadora: invade a esteira ~0,2 m antes da casca, o que funciona como margem de alerta.

**Limiares:** são hipóteses com faixa. O momento lateral de alerta, 80 kN·m, fica logo acima do que o giro livre com a alavanca toda produz (~67 kN·m, perto do torque de giro do prospecto).

### Casca da caçamba
Até aqui a caçamba era uma caixa só visual; nada a tocava. A casca (`geometria.cacamba_casca`, gerada em `mjcf.py`) é côncava, feita de placas:
- fundo e costas: 6 caixas finas ao longo de um perfil lateral;
- laterais: 2 malhas convexas (o perfil fechado pela boca é convexo);
- lâmina e 5 dentes em cápsulas.

**Perfil:** forma típica, com a profundidade escalada para a capacidade coroada do prospecto. A largura interna é 0,95 m, a rasa 0,572 m³ e a coroada 0,800 m³ (coroa 1:1, `W·b²/4 − b³/12`, de acordo com a SAE J296; fórmula a confirmar na norma). A profundidade máxima fica em 0,74 m. É estimativa: um desenho da caçamba substituiria o perfil.

**Filtros de contato:** `contype=4, conaffinity=4` na casca, `conaffinity=5` no solo, e objetos soltos com `contype=4, conaffinity=5`. A casca toca o solo e os objetos, mas não a própria máquina; caçamba × esteira continua pelos pares monitorados de §4.

**Teste** (`ferramentas/testa_cacamba.py`, no CI), nos dois modelos hidráulicos:
- 5 pedras de 0,22 m caem na caçamba, ficam dentro ao levantar e girar (≤ 0,55 m do centro do volume) e saem ao abrir;
- com a caçamba no chão, baixar a lança ergue a frente da máquina (como na real), com a casca afundando no máximo 14–16 mm.

**Consequências para os outros testes:**
- Várias poses de teste deixavam a caçamba abaixo do nível do chão, o que antes não importava. Agora o contato empurra a máquina, e `sim.carregar` avisa quando a pose começa enterrada.
- Os cenários de proteção passaram a usar poses acima do solo, e continuam todos OK.
- Os testes da hidráulica medem "no ar" (`cacamba_no_solo=False`), com os mesmos números de antes.
- **Pose de referência × pose física (resolvido):** na pose de referência da ficha (caçamba a 99% do curso, pino a 0,27 m do chão) o fundo da casca ficava 0,14 m abaixo do solo. A pose de referência é só o referencial em que o ajuste lista os pinos, não uma pose física. A ficha a descrevia como "pose de repouso", o que estava errado.
  - A pose física padrão de `sim.carregar` passou a ser a **pose de transporte** (`sim.pose_transporte`): braço e caçamba recolhidos e lança baixada até a caçamba apoiar no chão, também em rampa.
  - Nessa pose o modelo reproduz as dimensões do prospecto, agora no relatório de validação: comprimento total 9,53 × 9,56 m (−0,3%) e altura da lança 2,98 × 2,92 m (+2,0%), com os pinos medidos. As medidas usam os pinos mais um raio de olhal de 0,08 m (estimativa, faixa de 0,05 a 0,15 m).
  - Essa conferência confirma os pinos e a pose, mas **não** a profundidade da casca: ±20% de profundidade mudam a altura em só 1–2 cm, menos do que a incerteza do olhal. A profundidade continua fixada pela capacidade de 0,8 m³.
- Mantendo a lança para baixo com a caçamba apoiada, a máquina continua girando sobre a traseira até capotar. É físico (a força no alívio sobra para isso) e deve virar evento de tombamento no Notebook 6.

## 5. Contribuições de Jaiswal et al. (2024)
**Referência:** Jaiswal, Jiang, Xiang, Nikitina, Khadim e Mikkola, "Gamification of control valves in real-time multibody simulation of an excavator", *Multibody System Dynamics* 65:357–375, 2024. [doi:10.1007/s11044-024-10041-1](https://doi.org/10.1007/s11044-024-10041-1); CC-BY 4.0.

O grupo da LUT (Mikkola) simulou uma Hitachi ZX240G (22,4 t):
- **mecânica:** modelo multicorpo semirrecursivo;
- **hidráulica:** volumes concentrados;
- **jogo:** 3 níveis (carregar 1 t, carregar 3 t, deslocar e carregar 3 t), pontos, ranking e escolha da curva de vazão das válvulas.

**Críticas:**
- a amostra é pequena (16 alunos, 44 sessões) e as curvas foram sorteadas, e os próprios autores não tiram conclusão sobre a melhor curva;
- não publicam a fórmula da pontuação, o código nem os dados;
- a pontuação não considera segurança nem autodano.

**Incorporado ao nosso modelo:**
1. **Módulo efetivo com mangueiras (eq. 13):** `hidraulica.fluido.modulo_mangueiras`. Entra nos dois modelos e baixa a rigidez, sobretudo a do giro, cujo volume é quase todo de mangueira.
2. **Modelo de pressões (eqs. 12–17):** `escavadeira/hidraulica.py`, como alternativa ao servo. Além do artigo, acrescentamos:
   - load sensing com limite de potência e divisão de vazão;
   - compensador que reduz a vazão perto do alívio, o que evita um ciclo-limite numérico;
   - razão de velocidade de recolhimento;
   - amortecedor de fim de curso na cavidade do cabeçote;
   - antirricochete do giro.

   O servo continua como padrão do Notebook 2. O Notebook 3 deriva o servo como linearização deste modelo.
3. **Característica de vazão das válvulas (Fig. 3, eq. 18):** `comando.caracteristica_vazao`. O teste `ferramentas/testa_hidraulica.py` reproduz o resultado qualitativo da Fig. 11: com o joystick em rampa, a abertura rápida chega a meia velocidade em 0,57 s, a linear em 1,06 s e a igual porcentagem em 1,49 s.

**Para o Notebook 6 (treinador):**
- níveis progressivos com objetivos mensuráveis, como os do artigo;
- pontuação = produtividade e tempo **menos penalidades** de tombamento, escorregamento e eventos de autodano;
- ranking da turma;
- trajetória da caçamba em relação ao material rodante como medida de precisão (Fig. 10);
- curva de vazão como escolha do jogador, agora com efeito medido.

**Achados ao implementar:**
- Com a entrada como fonte de vazão ideal e o alívio como corte seco, o recolhimento entra em ciclo-limite. A vazão pedida Q/A_haste exigiria 20 MPa na saída. Isso se corrige com a razão de recolhimento e com o compensador suave.
- O assistente anticolisão precisa prever o curso a mais da mola de óleo depois que o carretel fecha (≈ 1,5·v/ω). Com β efetivo menor, o giro oscila a ~0,7 Hz ao parar.
- **Antirricochete (achado no Notebook 3):** a válvula abria por 1 s contado do neutro do joystick, mas a frenagem do giro a 1,2 rad/s dura ~1,8 s; ela fechava antes da parada e não tinha efeito. Agora dispara quando o giro para (a velocidade troca de sinal com o carretel fechado), como a válvula real. O ricochete cai de 5,6° para 3,5° e a oscilação final de ±2,1° para ±0,35°.
- **Massa efetiva da mola de óleo (achado no Notebook 3):** com as outras juntas livres, a lança sente 114 t (com 3 t na caçamba) e a conta prevê 2,4 Hz; a oscilação medida é de 1,25 Hz. Com as câmaras do braço e da caçamba fechadas, a massa é 346 t e a previsão 1,37 Hz. `massas_efetivas(..., travar_outros=True)` dá essa massa. O `kv` do servo continua com a massa livre (limite inferior).
- No modelo servo, o anti-windup tem de descontar o atraso por amortecimento (`kv/kp·|v|`). Sem isso, o giro ficava limitado a 0,48 rad/s.

## 6. Operação, imersão e instrumentos
O plano cobria bem a máquina (física, hidráulica, estabilidade, autodano) e pouco do que fica em volta dela e da tarefa. Os itens abaixo vêm da revisão "o que um iniciante esqueceria". As normas citadas ainda serão conferidas antes de entrarem nos notebooks.

### Já feito
- **Câmera interna** (`cabine`, no olho do operador, ~2,5 m acima do solo):
  - moldura da cabine (colunas, teto, peitoril);
  - recorte da plataforma sob a cabine;
  - céu.
- **Painel de instrumentos** (`escavadeira/painel.py`):
  - manômetros da bomba e do piloto;
  - pressões das câmaras;
  - carga do motor;
  - avisos;
  - ponteiros amortecidos (τ = 0,15 s), como manômetros com glicerina.

  Funciona nos dois modelos hidráulicos; no servo as pressões são estimadas. Um achado didático: no modelo servo, a carga do motor passa de 100% (chegou a 120%), porque o servo não tem limite de potência. O painel deixa isso visível.

### A fazer (Notebooks 3 a 6)
| Item | Por que importa | Como entra no modelo |
|---|---|---|
| **Mapeamento dos joysticks** (ISO × SAE/"Caterpillar" e variantes) | quem aprende num padrão erra no outro; movimentos combinados são a habilidade central | configuração do treinador; métrica de simultaneidade dos comandos |
| **Translação sobre as esteiras** | posicionar a máquina é metade do trabalho; com a cabine girada 180° os pedais se invertem | motores de translação no chassi, direção por diferença de velocidade; aviso de pedal invertido |
| **Entorno** | os acidentes reais são com o que está em volta | pares de colisão e zonas proibidas no monitor:<ul><li>raio traseiro do contrapeso (2,86 m);</li><li>pessoas e caminhão;</li><li>linhas aéreas;</li><li>borda de vala, em que o solo cede sob a esteira (o tombamento hoje supõe chão rígido)</li></ul> |
| **Tarefas e produtividade** | o jogo precisa de objetivo | carregar caminhão (ângulo de giro, ciclo, derramamento), vala no greide; exige o contato com o solo |
| **Motor diesel** | a rotação cai sob carga, há modos de potência; consumo pontuado como "operação econômica" | 1ª ordem com curva de torque; consumo pela potência que o modelo de pressões já calcula |
| **Vibração da cabine** (em camadas) | tremor da imagem; saúde do operador | ver abaixo |
| **Som** | o operador trabalha pelo ouvido | ver abaixo |
| **Içamento** | carga pendurada balança e muda o tombamento; normas exigem alarme de sobrecarga e válvula de ruptura de mangueira | pêndulo (cabo + gancho); eventos de sobrecarga pela tabela ISO 10567 |
| **Procedimentos** | baratos e valem pontos | alavanca de bloqueio, buzina antes de girar ou deslocar, caçamba no chão ao estacionar, não passar carga sobre pessoas |
| **Controle contra descida passiva** | a lança desce ao dobro da velocidade comandada, cavitando 63–78% do tempo | ✅ regeneração da lança no modelo de pressões (3 t: 0,43 m/s sem cavitar, contra 0,60 m/s cavitando); ⏳ evento "cavitação" no treinador |
| **Currículo** | legitimidade do treinador | níveis baseados em norma de treinamento de operadores (ISO, a confirmar) e na regulamentação brasileira (NRs, a confirmar) |

### Vibração em camadas
O tremor de baixa frequência já sai do modelo atual:
- o multicorpo rígido mais a mola de óleo e a flexibilidade do contato com o solo;
- medido na cabeça do operador: modos de 3–5 Hz e ~3 m/s² rms ao parar a lança.

As amplitudes **não estão calibradas**: a flexibilidade do contato foi escolhida para estabilidade numérica, e os impactos são rígidos.

Camadas:
1. **Corpo rígido:** o que já existe; a câmera `cabine` já o mostra.
2. **Coxins da cabine e suspensão do assento:** massa-mola-amortecedor de poucos graus de liberdade, excitado pela aceleração do giro. Roda em Python, sem alterar a dinâmica; é a transmissibilidade de 1 grau de liberdade.
3. **Fontes sintéticas:** ordem de ignição do motor (rotação que cai sob carga), ondulação das bombas, garras da sapata (velocidade ÷ passo), impactos a partir dos eventos do monitor.
4. **Lança flexível:** opcional; redução modal de 1–2 modos por membro, para calibrar as camadas anteriores.

**Calibração:** rigidez e amortecimento do solo sob a esteira na ficha, e vibração medida na cabine (literatura ou medição dos alunos).

**Métrica:** dose de vibração de corpo inteiro (ISO 2631-1, A(8)), com valores de ação e limite (Diretiva 2002/44/CE; NR-15, Anexo 8), a conferir.

**Na tela:** o tremor da imagem precisa de escala ajustável, para evitar o enjoo de simulador.

### Som
Os mesmos sinais da vibração alimentam o som:
- ronco do motor;
- assobio das bombas;
- chiado do alívio, proporcional a Δp·Q;
- pancadas de batente e de dente.

O Colab não toca áudio interativo em tempo real, então o som fica nos replays (vídeo com áudio). No Jupyter local pode ser ao vivo.

## 7. O que ainda depende de decisão ou de dados
- **Máquina de referência:** a EC200D é a primeira ficha. Outra máquina entra como outra ficha, sem mudar o código.
- **Arquitetura hidráulica:** a EC200D tem pilotagem hidráulica a 3,9 MPa e *Load Sensing* com confluxo e prioridades. O limite de potência e a divisão de vazão já estão no modelo de pressões (§5), com duas bombas, confluxo da lança e do braço, prioridades da lança e do giro sobre o braço e a regeneração da lança e do braço. O prospecto confirma o confluxo e as prioridades, mas não o arranjo das bombas: a seção `hidraulica.circuito` da ficha é uma hipótese. O Notebook 3 os explora.
- **Folgas e tempos de válvula reais:** continuam como faixas. Uma campanha de medição dos alunos numa máquina real (IMUs, pressões de pilotagem, relógio comparador nos pinos) viraria uma ficha derivada com `"tipo": "medicao"`.
