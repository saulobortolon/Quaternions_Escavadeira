"""
Hidráulica com as pressões das câmaras como variáveis de estado (método dos
volumes concentrados), seguindo Jaiswal et al., "Gamification of control valves in
real-time multibody simulation of an excavator", Multibody Syst. Dyn. 65 (2024):

    ṗ = β_ef/V · (−dV/dt + ΣQ)                                    (eq. 12)
    1/β_ef = 1/β_óleo + Σ (V_k/V)/β_k     (óleo + mangueiras)       (eq. 13)
    Q = C·u·sgn(Δp)·√|Δp|                 (orifício da válvula)     (eq. 14)
    F = p_a·A_a − p_b·A_b − F_atrito                                (eq. 17)

O carretel (eq. 15) e a curva de vazão (Fig. 3) estão em escavadeira/comando.py.

É a alternativa ao servo de posição de sim.ControleTaxa. O servo é a
LINEARIZAÇÃO deste modelo: k = β·(A_a²/V_a + A_b²/V_b) é a derivada da força em
relação ao curso com as câmaras fechadas. Aqui aparecem fenômenos que o servo não
tem:
- a velocidade cai com a carga quando a potência das bombas não basta;
- as funções disputam a vazão das bombas (divisão de vazão do load sensing);
- o alívio limita a pressão, não a força;
- a câmara de entrada pode cavitar numa carga que puxa (lança descendo);
- o amortecimento de fim de curso é um orifício na cavidade do cabeçote,
  cuja força cresce com o quadrado da velocidade;
- o giro freia pela pressão na câmara de saída; quando para, a válvula
  antirricochete liga as câmaras por um instante e evita o ricochete.

Arquitetura (simplificada) da EC200D:
- carretel de centro fechado, com a entrada compensada: a vazão pedida é
  abertura × vazão nominal, independente da carga (load sensing);
- duas bombas com confluxo e prioridades (seção "hidraulica.circuito" da ficha):
  cada função tem uma bomba principal e, se tiver, uma de confluxo, e a vazão
  pedida se divide igualmente entre elas. Cada bomba tem o seu load sensing (maior
  carga entre as funções que ela alimenta + margem) e o controle de potência é
  total: as duas têm o limite de vazão P_motor/(p1 + p2). Em cada bomba a vazão
  vai por níveis: funções que a têm como principal (nível 0) antes das que só a
  usam em confluxo (nível −1); uma regra de prioridade ativa ("giro sobre braço
  na P2") rebaixa as funções listadas para o nível −0,5. Dentro de um nível, se
  não dá para todos, todos recebem a mesma fração (tipo LUDV). Sem a seção na
  ficha, uma bomba só, com todas as funções no mesmo nível;
- a saída para o tanque é um orifício com a mesma abertura do carretel;
- regeneração (funções com "regeneracao" na ficha; na EC200D, braço e lança):
  num sentido do movimento ("sentido" na ficha), uma retenção deixa o óleo da
  câmara de saída passar para a de entrada, e o retorno ao tanque é estrangulado;
  a válvula fecha quando a pressão de entrada sobe. Evita a cavitação quando o
  peso ajuda: braço recolhendo (cilindro avança, haste -> pistão) e lança
  descendo (cilindro recolhe, pistão -> haste);
- alívio por câmara (pressão máxima) e anticavitação (pressão mínima zero).
"""
import numpy as np
import mujoco

from .comando import FUNCOES, CadeiaComando


def modulo_efetivo(ficha, V_morto, V):
    """β efetivo da câmara (eq. 13 de Jaiswal et al.): óleo em série com as
    mangueiras, que ocupam o volume morto. Sem 'modulo_mangueiras', só o óleo."""
    beta = ficha["hidraulica.fluido.modulo_volumetrico"]
    c = "hidraulica.fluido.modulo_mangueiras"
    if not ficha.existe(c):
        return beta
    return 1.0/(1.0/beta + (V_morto/V)/ficha[c])


def _orificio(C, dp, dp_t):
    """Vazão Q = C·sgn(Δp)·√|Δp| e a derivada dQ/dΔp; laminar abaixo de dp_t."""
    a = abs(dp)
    if a >= dp_t:
        r = np.sqrt(a)
        return C*np.sign(dp)*r, C/(2*r)
    k = C/np.sqrt(dp_t)
    return k*dp, k


def forcas_estaticas(m, d):
    """Forças dos atuadores que seguram o implemento parado na pose atual
    (gravidade), com o quadrilátero fechado: Jᵀ·F + Gᵀ·λ = viés, por mínimos quadrados."""
    from .mjcf import _denso_efc
    m.opt.jacobian = mujoco.mjtJacobian.mjJAC_DENSE
    mujoco.mj_forward(m, d)
    # só as juntas da máquina: fora o chassi e objetos soltos (juntas livres)
    sel = np.array([i for i in range(m.nv) if m.jnt_type[m.dof_jntid[i]] != mujoco.mjtJoint.mjJNT_FREE])
    J = np.zeros((m.nu, m.nv))
    TJ = np.zeros((m.ntendon, m.nv))
    if m.ntendon:
        mujoco.mju_sparse2dense(TJ, d.ten_J, m.ten_J_rownnz, m.ten_J_rowadr, m.ten_J_colind)
    for i in range(m.nu):
        if m.actuator_trntype[i] == mujoco.mjtTrn.mjTRN_JOINT:
            J[i, m.jnt_dofadr[m.actuator_trnid[i, 0]]] = 1.0
        else:
            J[i] = TJ[m.actuator_trnid[i, 0]]
    eq = d.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY
    G = _denso_efc(m, d)[eq] if d.nefc else np.zeros((0, m.nv))
    A = np.vstack([J, G])[:, sel].T
    x = np.linalg.lstsq(A, d.qfrc_bias[sel], rcond=None)[0]
    return x[:m.nu]


class ControleHidraulico:
    """Joystick (−1..1 por eixo: giro, lança, braço, caçamba) -> carretéis ->
    vazões -> pressões -> forças dos atuadores. Mesma interface de
    sim.ControleTaxa: aplicar(joystick, dt) a cada passo, antes de mj_step.

    Precisa de um modelo gerado com hidraulica="pressao" (atuadores de força).
    Estado: p[i] = [p_a, p_b] de cada função (Pa); a = lado do pistão (ou porta A
    do motor de giro), b = lado da haste."""

    def __init__(self, m, d, ficha, latencia_extra=0.0, assistencia=False):
        from .ficha import carregar_ficha
        from .geometria import Geometria2D
        f = self.f = carregar_ficha(ficha)
        self.m, self.d = m, d
        self.dt = m.opt.timestep
        self.cadeia = CadeiaComando(f, self.dt, latencia_extra=latencia_extra)
        self.assistente = None
        if assistencia:
            from .protecao import Assistente
            self.assistente = Assistente(m, d, f)
        g = Geometria2D(f)
        h, v = "hidraulica", "hidraulica.valvulas"
        self.beta = f[f"{h}.fluido.modulo_volumetrico"]
        cm = f"{h}.fluido.modulo_mangueiras"
        self.beta_m = f[cm] if f.existe(cm) else np.inf
        Qb = f[f"{h}.bombas.vazao_max"]
        self.Q_bombas = f[f"{h}.bombas.quantidade"]*Qb
        self.P_motor = f[f"{h}.bombas.potencia_motor"]*f[f"{h}.bombas.rendimento_global"]
        self.p_alivio_principal = f[f"{h}.bombas.pressao_alivio"]
        self.margem = f[f"{v}.margem_load_sensing"]
        dp_saida = f[f"{v}.queda_pressao_saida"]
        k_rec = f[f"{v}.razao_velocidade_recolhimento"]
        self.dp_t = f[f"{v}.pressao_transicao_orificio"]
        self.t_ar = f[f"{v}.tempo_antirricochete"]
        self.G_ar = f[f"{v}.condutancia_antirricochete"]
        self.C_vaz = f[f"{h}.vazamento_interno"]
        fc = "protecao.fim_de_curso"
        self.Lc = f[f"{fc}.comprimento_amortecimento"] if f.existe(fc) else 0.0
        r = f[f"{fc}.fator_velocidade_residual"] if f.existe(fc) else 1.0
        self.pico_am = f[f"{fc}.pressao_pico_relativa"] if f.existe(f"{fc}.pressao_pico_relativa") else np.inf

        n = m.nu
        self._circuito(f, Qb)
        self.Aa, self.Ab = np.zeros(n), np.zeros(n)
        self.V0, self.Qmax, self.p_alivio = np.zeros(n), np.zeros(n), np.zeros(n)
        self.xmin, self.xmax = np.full(n, -np.inf), np.full(n, np.inf)
        self.tendao, self.dof, self.qadr = np.full(n, -1), np.full(n, -1), np.full(n, -1)
        self.Ca, self.Cb = np.zeros(n), np.zeros(n)          # orifícios de saída (carretel todo aberto)
        self.Qa_max, self.Qb_max = np.zeros(n), np.zeros(n)  # vazão de entrada pedida, por lado
        self.Ca_fim, self.Cb_fim = np.full(n, np.inf), np.full(n, np.inf)   # amortecedores
        self.C_reg = np.zeros(n)                           # regeneração saída -> entrada (0 = sem)
        self.sentido_reg = np.zeros(n, int)                # +1 no avanço, −1 no recolhimento
        self.p_corte_reg = np.full(n, np.inf)              # entrada acima disto: fecha
        self.p_ativa_reg = np.zeros(n)                     # saída abaixo disto: fecha
        self.ret_reg = np.ones(n)
        self.bomba_reg = np.ones(n)                        # fração da vazão da bomba com a regeneração ativa
        for i, fn in enumerate(FUNCOES):
            assert m.actuator(i).name == fn, "ordem dos atuadores: giro, lanca, braco, cacamba"
            ff = f"{h}.funcoes.{fn}"
            self.p_alivio[i] = f[f"{ff}.pressao_alivio"]
            if fn == "giro":
                D = f[f"{ff}.deslocamento_equivalente"]
                self.Aa[i] = self.Ab[i] = D
                self.V0[i] = f[f"{ff}.volume_morto"]
                self.Qmax[i] = f[f"{ff}.bombas"]*Qb
                j = m.actuator_trnid[i, 0]
                self.dof[i], self.qadr[i] = m.jnt_dofadr[j], m.jnt_qposadr[j]
            else:
                c = g.cilindros[f[f"{ff}.cilindro"]]
                self.Aa[i], self.Ab[i] = c["n"]*c["A_cab"], c["n"]*c["A_haste"]
                self.V0[i] = c["n"]*f[f"{ff}.volume_morto"]
                self.Qmax[i] = f[f"{ff}.bombas"]*Qb
                t = m.actuator_trnid[i, 0]
                self.tendao[i] = t
                self.xmin[i], self.xmax[i] = m.tendon_range[t]
            # vazões e orifícios com o carretel todo aberto:
            #   avanço: entra Qmax no lado a (v_nom = Qmax/A_a), sai A_b·v_nom pelo lado b
            #   recolhimento: v_rec = k_rec·v_nom; entra A_b·v_rec no lado b, sai A_a·v_rec
            #   cada orifício de saída dá a vazão nominal com Δp = queda_pressao_saida
            v_nom = self.Qmax[i]/self.Aa[i]
            v_rec = v_nom*(k_rec if fn != "giro" else 1.0)
            self.Qa_max[i], self.Qb_max[i] = self.Qmax[i], self.Ab[i]*v_rec
            self.Cb[i] = self.Ab[i]*v_nom/np.sqrt(dp_saida)
            self.Ca[i] = self.Aa[i]*v_rec/np.sqrt(dp_saida)
            rg = f"{ff}.regeneracao"
            if fn != "giro" and f.existe(rg):
                sentido = f.valor(f"{rg}.sentido", "avanco")
                assert sentido in ("avanco", "recolhimento"), f"{rg}.sentido: {sentido}"
                self.sentido_reg[i] = 1 if sentido == "avanco" else -1
                self.C_reg[i] = f[f"{rg}.razao_orificio"]*(self.Cb[i] if sentido == "avanco" else self.Ca[i])
                self.p_corte_reg[i] = f.valor(f"{rg}.pressao_corte", np.inf)
                self.p_ativa_reg[i] = f.valor(f"{rg}.pressao_ativacao", 0.0)
                self.ret_reg[i] = f[f"{rg}.abertura_retorno"]
                self.bomba_reg[i] = f.valor(f"{rg}.fracao_bomba", 1.0)
            if fn != "giro" and self.Lc > 0:
                # amortecedor: no batente, com a entrada no alívio, a velocidade cai a r·v_nom
                pb_fim = self.p_alivio[i]*self.Aa[i]/self.Ab[i]
                self.Cb_fim[i] = r*v_nom*self.Ab[i]/np.sqrt(pb_fim)
                pa_fim = self.p_alivio[i]*self.Ab[i]/self.Aa[i]
                self.Ca_fim[i] = r*v_nom*self.Aa[i]/np.sqrt(pa_fim)
        # pressões iniciais: seguram a pose atual (forças em d.ctrl, ver sim.travar_comandos)
        self.p = np.zeros((n, 2))
        p0 = 2.0e6                                         # pressão de base nas duas câmaras
        for i in range(n):
            F = d.ctrl[i]
            if F >= 0:
                self.p[i] = [(F + p0*self.Ab[i])/self.Aa[i], p0]
            else:
                self.p[i] = [p0, (p0*self.Aa[i] - F)/self.Ab[i]]
            self.p[i] = np.clip(self.p[i], 0, self.p_alivio[i])
        self.t_neutro = np.full(n, np.inf)                 # tempo desde que o carretel fechou
        self.t_parada = np.full(n, np.inf)                 # giro: tempo desde que parou com o carretel fechado
        self.damping_base = m.tendon_damping.copy()
        self.v_neutro = np.zeros(n)                        # velocidade quando o carretel fechou
        self.q_reg = np.zeros(n)                           # vazão regenerada (saída -> entrada), m³/s
        self.no_alivio = np.zeros(n, bool)
        self.cavitando = np.zeros(n, bool)
        self.p_bomba = 0.0
        self.Q_bomba = 0.0
        self.VMAX = self.Qmax/self.Aa                      # para o Assistente e os gráficos
        self._aplicar_forcas()

    def _circuito(self, f, Qb):
        """Bombas, divisão das vazões pedidas entre elas e níveis de prioridade."""
        n, ci = len(FUNCOES), "hidraulica.circuito"
        if f.existe(ci):
            principal = f[f"{ci}.principal"]
            confluxo = f.valor(f"{ci}.confluxo", {})
            regras = f.valor(f"{ci}.prioridades", [])
            controle = f.valor(f"{ci}.controle_potencia", "total")
            assert controle == "total", f"{ci}.controle_potencia: só 'total' está implementado"
            self.nomes_bombas = sorted(set(principal.values()) | set(confluxo.values()))
            Qk = np.full(len(self.nomes_bombas), Qb)
        else:                                    # uma bomba equivalente, sem prioridades
            principal, confluxo, regras = {fn: "P" for fn in FUNCOES}, {}, []
            self.nomes_bombas = ["P"]
            Qk = np.array([self.Q_bombas])
        K = len(self.nomes_bombas)
        assert len(self.nomes_bombas) == 1 or K == f["hidraulica.bombas.quantidade"], "bombas do circuito × hidraulica.bombas.quantidade"
        self.Qmax_bomba = Qk
        self.fracao_bomba = np.zeros((n, K))     # parte da vazão pedida que vai a cada bomba
        self.nivel_base = np.full((n, K), -np.inf)
        for i, fn in enumerate(FUNCOES):
            ks = [self.nomes_bombas.index(principal[fn])]
            self.nivel_base[i, ks[0]] = 0
            if fn in confluxo:
                ks.append(self.nomes_bombas.index(confluxo[fn]))
                self.nivel_base[i, ks[1]] = -1
            if len(self.nomes_bombas) > 1:
                assert len(ks) == f[f"hidraulica.funcoes.{fn}.bombas"], f"circuito × hidraulica.funcoes.{fn}.bombas"
            self.fracao_bomba[i, ks] = 1.0/len(ks)
        self.prioridades = []        # (bomba, função, sentido: +1, −1 ou 0 = os dois, funções rebaixadas)
        for r in regras:
            k, i = self.nomes_bombas.index(r["bomba"]), FUNCOES.index(r["funcao"])
            assert self.nivel_base[i, k] > -np.inf, f"prioridade de {r['funcao']} em {r['bomba']}, que não a alimenta"
            sobre = [FUNCOES.index(fn) for fn in r["sobre"]]
            self.prioridades.append((k, i, {"avanco": 1, "recolhimento": -1}.get(r.get("sentido"), 0), sobre))
        self.p_bombas = np.zeros(K)
        self.Q_por_bomba = np.zeros(K)
        self.potencia = 0.0

    def _dividir_vazao(self, u, Q_ped):
        """Vazão que cada função recebe, pelas bombas, prioridades e potência."""
        K = len(self.nomes_bombas)
        R = Q_ped[:, None]*self.fracao_bomba
        nivel = self.nivel_base.copy()
        for k, i, s, sobre in self.prioridades:
            if R[i, k] > 0 and (s == 0 or u[i]*s > 0):
                for j in sobre:
                    nivel[j, k] = min(nivel[j, k], -0.5)
        # load sensing de cada bomba; parada, fica na pressão de espera (a margem)
        p_carga = np.where(u > 0, self.p[:, 0], self.p[:, 1])
        p = np.full(K, self.margem)
        for k in range(K):
            usam = R[:, k] > 0
            if usam.any():
                p[k] = min(p_carga[usam].max() + self.margem, self.p_alivio_principal + self.margem)
        Qlim = np.minimum(self.Qmax_bomba, self.P_motor/p.sum())     # controle de potência total
        G = np.zeros_like(R)
        for k in range(K):
            A = Qlim[k]
            usam = R[:, k] > 0
            for L in sorted(set(nivel[usam, k]), reverse=True):
                idx = usam & (nivel[:, k] == L)
                D = R[idx, k].sum()
                G[idx, k] = R[idx, k]*min(1.0, A/D)
                A = max(A - G[idx, k].sum(), 0.0)
        self.p_bombas, self.Q_por_bomba, self.Q_lim_bomba = p, G.sum(axis=0), Qlim
        self.p_bomba = p.max()
        self.potencia = float(p @ self.Q_por_bomba)
        return G.sum(axis=1)

    # ---------- estado mecânico ----------
    def posicoes(self):
        out = np.empty(self.m.nu)
        for i in range(self.m.nu):
            out[i] = self.d.ten_length[self.tendao[i]] if self.tendao[i] >= 0 else self.d.qpos[self.qadr[i]]
        return out

    def velocidades(self):
        out = np.empty(self.m.nu)
        for i in range(self.m.nu):
            out[i] = self.d.ten_velocity[self.tendao[i]] if self.tendao[i] >= 0 else self.d.qvel[self.dof[i]]
        return out

    def volumes(self, x):
        Va, Vb = self.V0.copy(), self.V0.copy()
        cil = self.tendao >= 0
        Va[cil] += self.Aa[cil]*np.clip(x[cil] - self.xmin[cil], 0, None)
        Vb[cil] += self.Ab[cil]*np.clip(self.xmax[cil] - x[cil], 0, None)
        return Va, Vb

    def forcas(self):
        """F = p_a·A_a − p_b·A_b (eq. 17; o atrito fica no tendão do MuJoCo)."""
        return self.p[:, 0]*self.Aa - self.p[:, 1]*self.Ab

    def _aplicar_forcas(self):
        F = self.forcas()
        lo, hi = self.m.actuator_ctrlrange[:, 0], self.m.actuator_ctrlrange[:, 1]
        self.d.ctrl[:] = np.clip(F, lo, hi)

    # ---------- um passo ----------
    def aplicar(self, joystick, dt=None):
        dt = dt or self.dt
        u = self.cadeia.passo(np.clip(np.asarray(joystick, float), -1, 1))
        if self.assistente is not None:
            u = self.assistente.filtrar(u)
        x, xd = self.posicoes(), self.velocidades()
        Va, Vb = self.volumes(x)
        n = self.m.nu
        # vazão pedida por função; as bombas dividem (_dividir_vazao)
        Q_ped = np.abs(u)*np.where(u >= 0, self.Qa_max, self.Qb_max)
        for i in np.nonzero((self.C_reg > 0) & (u*self.sentido_reg > 0))[0]:
            # com a regeneração ativa, o carretel dá só uma fração da vazão da bomba
            pe, ps = self.p[i] if u[i] > 0 else self.p[i, ::-1]
            Q_ped[i] *= 1 - self._sigma_reg(i, pe, ps)*(1 - self.bomba_reg[i])
        # o compensador de uma função perto do alívio não deixa passar a vazão toda
        # (_entrada: Q·√((p_alívio − p)/margem)); na divisão, as bombas só reservam
        # o que ela absorve, e o resto fica para as outras funções. A vazão de
        # entrada volta à escala do carretel, sem passar do pedido nem do limite
        # das bombas que alimentam a função (uma função sozinha: como sem divisão)
        p_ent = np.where(u > 0, self.p[:, 0], self.p[:, 1])
        absorve = np.sqrt(np.clip((self.p_alivio - p_ent)/self.margem, 1e-4, 1.0))
        G = self._dividir_vazao(u, Q_ped*absorve)
        teto = (self.fracao_bomba > 0) @ self.Q_lim_bomba
        Q_ent = np.minimum(np.minimum(G/absorve, Q_ped), teto)
        self.Q_bomba = self.Q_por_bomba.sum()
        self.q_reg[:] = 0.0
        for i in range(n):
            a = abs(u[i])
            if a > 1e-6:
                self.t_neutro[i] = self.t_parada[i] = np.inf
                self.v_neutro[i] = 0.0
            elif not np.isfinite(self.t_neutro[i]):
                self.t_neutro[i] = 0.0
                self.v_neutro[i] = xd[i]
            else:
                self.t_neutro[i] += dt
            # giro: a válvula antirricochete dispara quando o motor para (a velocidade
            # chega a zero ou troca de sinal) e a pressão da frenagem tenta devolvê-lo
            if np.isfinite(self.t_parada[i]):
                self.t_parada[i] += dt
            elif np.isfinite(self.t_neutro[i]) and xd[i]*self.v_neutro[i] <= 0:
                self.t_parada[i] = 0.0
            pa, pb = self.p[i]
            # vazamento interno entre as câmaras
            q_vaz = self.C_vaz*(pa - pb)
            # antirricochete do giro: liga as câmaras por t_ar depois da parada
            if self.tendao[i] < 0 and self.t_parada[i] < self.t_ar:
                q_vaz += self.G_ar*(pa - pb)
            Qa = -q_vaz - self.Aa[i]*xd[i]                  # entradas líquidas (sem a válvula)
            Qb = +q_vaz + self.Ab[i]*xd[i]
            # h = β_ef·dt/V de cada câmara (eq. 13: óleo + mangueiras no volume morto)
            ha = dt/Va[i]/(1/self.beta + (self.V0[i]/Va[i])/self.beta_m)
            hb = dt/Vb[i]/(1/self.beta + (self.V0[i]/Vb[i])/self.beta_m)
            pmax = self.p_alivio[i]
            if a > 1e-6:
                # entrada: vazão compensada; saída: orifício. Os dois implícitos na
                # pressão da própria câmara (estável com orifícios muito "duros").
                if self.C_reg[i] > 0 and u[i]*self.sentido_reg[i] > 0:
                    if u[i] > 0:                             # entra em a, sai de b
                        pa_n, pb_n = self._regenerativo(i, a, self.Cb[i], pa, pb, Qa, Qb, ha, hb, Q_ent[i], pmax)
                    else:                                    # entra em b, sai de a
                        pb_n, pa_n = self._regenerativo(i, a, self.Ca[i], pb, pa, Qb, Qa, hb, ha, Q_ent[i], pmax)
                elif u[i] > 0:
                    q, dq = _orificio(a*self.Cb[i], pb, self.dp_t)
                    pb_n = pb + hb*(Qb - q)/(1 + hb*dq)
                    qe, dqe = self._entrada(Q_ent[i], pa, pmax)
                    pa_n = pa + ha*(Qa + qe)/(1 + ha*dqe)
                else:
                    q, dq = _orificio(a*self.Ca[i], pa, self.dp_t)
                    pa_n = pa + ha*(Qa - q)/(1 + ha*dq)
                    qe, dqe = self._entrada(Q_ent[i], pb, pmax)
                    pb_n = pb + hb*(Qb + qe)/(1 + hb*dqe)
            else:
                pa_n, pb_n = pa + ha*Qa, pb + hb*Qb               # câmaras fechadas
            self.no_alivio[i] = max(pa_n, pb_n) >= pmax
            self.cavitando[i] = min(pa_n, pb_n) <= 0.0
            self.p[i] = np.clip([pa_n, pb_n], 0.0, pmax)
        self._amortecer(x, xd)
        self._aplicar_forcas()

    def _sigma_reg(self, i, pe, ps):
        """Abertura da regeneração (0..1). Dois pilotos, cada um com uma rampa de 20%:
        fecha com a pressão de ENTRADA acima de pressao_corte (braço cavando) e com
        a pressão de SAÍDA abaixo de pressao_ativacao (a carga não está puxando:
        lança empurrando o chão)."""
        s = 1.0
        pc = self.p_corte_reg[i]
        if np.isfinite(pc):
            s = min(s, (pc - pe)/(0.2*pc))
        pa = self.p_ativa_reg[i]
        if pa > 0:
            s = min(s, (ps - 0.8*pa)/(0.2*pa))
        return float(np.clip(s, 0.0, 1.0))

    def _regenerativo(self, i, a, C_saida, pe, ps, Qe, Qs, he, hs, Q_ent, pmax):
        """Movimento com regeneração, com e = câmara de entrada e s = de saída (no
        avanço e = pistão; no recolhimento e = haste). σ = 1 com a pressão de entrada
        baixa e 0 acima do corte (rampa nos 20% abaixo dele). Saída ao tanque:
        orifício a·C_saida·(1 − σ(1 − r)); passagem s -> e: orifício σ·a·C_reg com
        retenção (só se p_s > p_e). As duas câmaras ficam acopladas pela passagem:
        as vazões são linearizadas nas pressões novas e o sistema 2×2 é resolvido
        (implícito, como nos outros casos). Devolve (p_e, p_s) novas."""
        sig = self._sigma_reg(i, pe, ps)
        q, dq = _orificio(a*C_saida*(1 - sig*(1 - self.ret_reg[i])), ps, self.dp_t)
        qe, dqe = self._entrada(Q_ent, pe, pmax)
        qr, dqr = (_orificio(sig*a*self.C_reg[i], ps - pe, self.dp_t) if (sig > 0 and ps > pe) else (0.0, 0.0))
        # Δe = he(Qe + qe − dqe·Δe + qr + dqr(Δs − Δe));  Δs = hs(Qs − q − dq·Δs − qr − dqr(Δs − Δe))
        M = np.array([[1 + he*(dqe + dqr), -he*dqr],
                      [-hs*dqr, 1 + hs*(dq + dqr)]])
        r = np.array([he*(Qe + qe + qr), hs*(Qs - q - qr)])
        de, ds = np.linalg.solve(M, r)
        self.q_reg[i] = max(qr + dqr*(ds - de), 0.0)
        return pe + de, ps + ds

    def _entrada(self, Q, p, pmax):
        """Vazão de entrada com o compensador: igual à pedida enquanto sobra
        pressão; perto do alívio cai como um orifício, Q·√((pmax − p)/margem).
        Devolve a vazão e −dQ/dp (≥ 0)."""
        if Q <= 0:
            return 0.0, 0.0
        s = (pmax - p)/self.margem
        if s >= 1:
            return Q, 0.0
        s = max(s, 1e-4)
        return Q*np.sqrt(s), Q/(2*self.margem*np.sqrt(s))

    def _amortecer(self, x, xd):
        """Amortecimento de fim de curso. Nos últimos Lc do curso a lança do
        amortecedor entra no furo do cabeçote e o óleo de saída fica preso numa
        cavidade pequena (rígida, sem as mangueiras), que escoa por um orifício
        C_am que vai fechando: C_am = C_fim/(1 − resto/Lc). A força no pistão é
        F = A_saída·Δp = A·(A·v/C_am)², quadrática na velocidade. Ela entra como
        amortecimento secante do tendão, c = F/|v| = A³·|v|/C_am², que o MuJoCo
        integra de forma implícita (estável). A pressão na cavidade fica limitada a
        pressao_pico_relativa × alívio (vedações e tubo cedem antes): sem limite, a
        inércia da caçamba carregada dá forças de mais de 10× a do alívio, e as
        restrições do quadrilátero cedem. Indo para fora do batente uma retenção
        libera o óleo: sem amortecimento."""
        m = self.m
        for i in range(m.nu):
            t = self.tendao[i]
            if t < 0:
                continue
            c = self.damping_base[t]
            v = xd[i]
            if v != 0 and self.Lc > 0:
                if v > 0:
                    resto, A, Cf = self.xmax[i] - x[i], self.Ab[i], self.Cb_fim[i]
                else:
                    resto, A, Cf = x[i] - self.xmin[i], self.Aa[i], self.Ca_fim[i]
                if resto < self.Lc:
                    C_am = Cf/max(1 - max(resto, 0.0)/self.Lc, 1e-6)
                    c += min(A**3*abs(v)/C_am**2, A*self.pico_am*self.p_alivio[i]/abs(v))
            m.tendon_damping[t] = c
