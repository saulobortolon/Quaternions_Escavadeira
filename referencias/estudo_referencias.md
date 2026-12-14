# Estudo das referências: escavadeira com quaternions → treinador virtual

Este documento analisa três fontes:

1. **Conversa com o Gemini**: "Simulador de Operação de Escavadeiras: Geometria, Dual Quaternions e Dinâmica Recursiva".
2. **B. Graf**, *Quaternions and Dynamics* (EPFL, 2007; arXiv:0811.2889).
3. **J. Lee et al.**, *Development of Unmanned Excavator Vehicle System for Performing Dangerous Construction Work*, *Sensors* 19, 4853 (2019).

---

## 1. Graf: *Quaternions and Dynamics*

O texto é curto e autocontido, com dedução completa da dinâmica de corpo rígido em quaternions. É ótimo como espinha dorsal teórica do notebook.

| Seção | Resultado | Uso na escavadeira |
|---|---|---|
| 1.1–1.3 | Produto de Hamilton: q∘p = (p₀q₀ − q⃗·p⃗, q₀p⃗ + p₀q⃗ + q⃗×p⃗) e \|q∘p\| = \|q\|\|p\| | Composição das juntas ao longo da cadeia |
| 1.4, eq. (8) | Rotação: x = q∘x′∘q̄ (corpo → fixo) e x′ = q̄∘x∘q | É exatamente o `qrot` do nosso código (mesma convenção) |
| 1.5, eqs. (11)–(14) | ω = 2q̇∘q̄ ⇒ q̇ = ½ω∘q (fixo) e q̇ = ½q∘ω′ (corpo) | Integração da atitude do chassi |
| 1.5.3–1.5.5 | Matrizes E e G (3×4): ω⃗ = 2Eq̇, ω⃗′ = 2Gq̇, R = EGᵀ, EEᵀ = GGᵀ = I, Eq = Gq = 0 | Forma matricial (útil para Jacobianos e exercícios) |
| 1.6, eqs. (22)–(29) | Lagrange com q como coordenada e restrição qᵀq = 1. A força generalizada é F_q = 2GᵀT′, e daí sai a equação de Euler: Jω̇′ = T′ − ω′×Jω′, q̇ = ½Gᵀω′ | **Dinâmica do chassi flutuante**, que é onde aparecem tombamento e escorregamento |
| Ap. A | Derivadas de formas quadráticas em R(q): Δ[v⃗, w⃗] | Lagrangianas mais complexas (opcional/avançado) |
| Ap. B, eq. (41) | q₀₂ = q₀₁∘q₁₂ e ω₀₂² = q̄₁₂∘ω₀₁∘q₁₂ + ω₁₂² | **Propagação recursiva de velocidades** do Newton-Euler da escavadeira |
| Ap. C | Ângulos de Euler → quaternion (depende da convenção) | Ler os sensores (IMU/inclinômetro) e mostrar o gimbal lock |

**Leitura pedagógica.** Nas juntas do braço, cada uma de 1 GDL, os quaternions são elegantes mas não indispensáveis. Eles se tornam **necessários** quando a **base deixa de ser fixa**. Uma máquina que tomba ou escorrega numa rampa é um corpo rígido livre em 3D, e é exatamente o problema da eq. (29) de Graf. Esse é o gancho que justifica o tema para os alunos.

**Atenção à convenção.** Graf e o nosso código usam x = q∘x′∘q̄ (operador ativo do corpo para o mundo). Muitas bibliotecas de visão e de aeroespaço usam a convenção inversa ou a ordem [x, y, z, w]. Vale um quadro de alerta no notebook.

---

## 2. Conversa com o Gemini: o que aproveitar e o que corrigir

### Aproveitável
- **Tabela de massas e CGs da classe 20–22 t:** chassi 7–8 t, superestrutura 9,5–11 t, lança 1,8–2,2 t (L ≈ 5,7 m), braço 1,0–1,3 t (L ≈ 2,9 m), caçamba 0,7–0,95 t. Os valores batem com os que usei e servem como intervalo plausível. **Não são dados de um modelo real.**
- **Padrão de comandos ISO:** joystick esquerdo = braço (frente/trás) e giro; joystick direito = lança e caçamba. Está correto.
- **Cilindro por lei dos cossenos:** y(θ) = √(a² + b² − 2ab·cos(φ₀ ± θ)), com braço de alavanca r = dy/dθ e τ = n_cil·F·r. A ideia é boa.
- **Dinâmica direta pelo método da matriz composta** (bias + colunas de M). É o mesmo que já fizemos.
- **Massa variável da caçamba** (0,85 → 2,5 t) e **tombamento pelo wrench residual na base**. A ideia é certa, mas está incompleta (ver abaixo).
- **Referências que valem conferir:**
  - Silva, Quiroz-Omaña & Adorno, *Dynamics of Mobile Manipulators using Dual Quaternion Algebra* (arXiv:2007.08444);
  - Adorno & Marinho, *DQ Robotics* (arXiv:1910.11612).

  Não verifiquei os datasets citados (fuxi-robot, FlywheelAI, GOOSE-Ex, rsl_heap, TERA); é preciso confirmar se existem antes de citá-los aos alunos.

### Erros encontrados (testados com `dqrobotics` instalado)
1. **O código não executa.**
   - `DQ_SerialManipulatorDH(dh_matrix)` com matriz 4×4 dá o erro *"dh_matrix should be 5xn"*. A biblioteca espera os parâmetros nas linhas, as juntas nas colunas e uma 5ª linha com o tipo de junta.
   - `robot.fkm(q[:i+1], i)` dá o erro *"Input vector must have size 4"*. O correto é `fkm(q, i)`.
2. **Não é Newton-Euler "em dual quaternions".** O DQ só é usado para a cinemática direta. Depois tudo é convertido em matriz de rotação e o RNEA é o clássico, matricial. O título promete mais do que o código entrega.
3. **Eixo errado da junta de giro.**
   - No DH padrão, a junta i gira em torno de z₍ᵢ₋₁₎, mas o código usa z = (0, 0, 1) no frame i.
   - Para as juntas planares (α = 0) dá no mesmo. No giro, com α = π/2, o eixo correto expresso no frame 1 é (0, 1, 0). Logo **ω, ω̇ e o torque de giro saem errados**, assim como o acoplamento giro↔braço (forças centrífugas no giro com carga).
4. **O tombamento está incompleto.**
   - O wrench que sobra no fim do laço está no frame 1 (pino da lança), não no contato com o solo.
   - Falta somar o peso do material rodante e transportar o momento até o polígono de apoio das esteiras.
   - Além disso, o ZMP só é válido com a base fixa. Para mostrar o tombamento *acontecendo*, é preciso a base flutuante (Graf, eq. 29).
5. **Detalhes menores.**
   - O cilindro da caçamba age por um quadrilátero articulado, e o triângulo simples é só uma aproximação (deveria ser dito).
   - Não há atrito, limites de pressão nem válvula de alívio, que são essenciais para avaliar "excesso de tensão".

**Ideia didática.** Usar o código do Gemini como **exercício de "caça aos erros"**: os alunos rodam, veem falhar, corrigem e comparam o torque de giro com o do modelo em quaternions. Isso ensina a validar código gerado por IA, uma competência real hoje.

---

## 3. Lee et al. (2019): escavadeira não tripulada

O artigo é de mecatrônica e teleoperação, não de dinâmica. Mesmo assim, fornece motivação e parâmetros realistas para o treinador.

- **Motivação de segurança:** na Coreia (2009–2015), 121 das 632 mortes envolvendo máquinas de construção foram causadas por escavadeiras, a maior parcela entre os tipos de máquina. Entre as causas citadas estão o **tombamento em terreno instável**, o colapso do solo e as cargas dinâmicas irregulares. É exatamente o que o treinador deve ensinar a evitar.
- **Controle por taxa:** a deflexão do joystick comanda *velocidade*, dv = k·(r − r₀). Sinal de 8 bits, neutro em 128 e faixa de 0 a 255, com zona morta. É o modelo de operador que devemos simular, não o controle de posição.
- **Latências medidas** (útil para um "modo teleoperação" no treinador):
  - total de 0,357 s, sendo ≈ 50 ms de comunicação, 100–200 ms de câmera e ≈ 150 ms de **histerese hidráulica**;
  - atitude atualizada a 5 Hz.
- **Sensores:** RTK-GPS (posição e giro do corpo) e **IMUs MEMS em cada elo**, com posição da caçamba por cinemática direta e precisão de ±1,8 cm.
  - Ponte direta com quaternions: cada IMU entrega a atitude q_i do elo, e o ângulo de junta sai de q_rel = q̄₍ᵢ₋₁₎∘q_i (Graf, Ap. B).
  - Excelente exercício com dados ruidosos.

---

## 4. Como as fontes se encaixam no treinador

| Requisito do treinador | Física necessária | Fonte |
|---|---|---|
| Tombamento | Chassi como corpo livre (quaternion + Euler), contatos esteira-solo unilaterais, margem de estabilidade / ZMP | Graf §1.6 + nosso RNEA |
| Escorregamento | Cone de atrito em cada contato (\|F_t\| ≤ μN), rampas, solo molhado | Contato esteira-solo |
| Excesso de tensão | Força e pressão nos cilindros (lei dos cossenos), válvula de alívio, esforços nos pinos | Gemini (corrigido) + RNEA |
| Suavidade | Jerk, picos de pressão, oscilação da carga, histerese | Lee et al. (rate control, latência) |
| Interface | Joystick ISO, rate control com zona morta | Gemini + Lee et al. |
