"""
Proteção da máquina contra a própria operação descuidada.

O que danifica uma escavadeira sem que ela bata em nada externo:

1. **Interferência:** caçamba ou braço batendo na cabine, na estrutura, nas
   esteiras, na própria lança ou na haste do cilindro da lança.
2. **Batida de fim de curso:** cilindro chegando ao batente com velocidade.
   Exemplo: "sacudir" a caçamba contra o fim de curso para soltar material.
3. **Alívio aberto por muito tempo:** forçar um cilindro parado. A potência vira
   calor no óleo.
4. **Esforço lateral:** varrer com o giro ou bater o implemento de lado. Isso
   cria um momento fora do plano no pé da lança, para o qual a estrutura não foi feita.

Os limites vêm da seção "protecao" da ficha. Cada evento tem dois níveis:
'alerta' (ensina) e 'dano' (conta contra o operador).

    mon = MonitorDanos(m, d, ficha)
    ... a cada passo: mujoco.mj_step(m, d); mon.passo()
    mon.eventos, mon.resumo()

A assistência (Assistente) imita os sistemas de prevenção de interferência
oferecidos por alguns fabricantes: desacelera e para o movimento que aproxima
o implemento da máquina. É uma opção do treinador, não um item da EC200D.
"""
from dataclasses import dataclass, field

import mujoco
import numpy as np

from .ficha import carregar_ficha


@dataclass
class Evento:
    tempo: float
    tipo: str            # interferencia, fim_de_curso, alivio, esforco_lateral
    nivel: str           # alerta ou dano
    onde: str
    valor: float
    unidade: str
    extra: dict = field(default_factory=dict)

    def __str__(self):
        return f"{self.tempo:7.2f} s  {self.nivel:6s} {self.tipo:16s} {self.onde:28s} {self.valor:10.3g} {self.unidade}"


def _dist_segmento(p, a, b):
    """Distância dos pontos p (n×3) ao segmento ab."""
    ab = b - a
    t = np.clip(((p - a) @ ab)/max(ab @ ab, 1e-12), 0, 1)
    return np.linalg.norm(p - (a + t[:, None]*ab), axis=1)


def _cantos_caixa(m, d, gid):
    meia = m.geom_size[gid]
    s = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)])*meia
    return d.geom_xpos[gid] + s @ d.geom_xmat[gid].reshape(3, 3).T


class Interferencias:
    """Distâncias entre as formas monitoradas (pares de contato do modelo e hastes expostas)."""

    def __init__(self, m, ficha):
        self.m, self.f = m, ficha
        self.pares = [(m.pair_geom1[i], m.pair_geom2[i], m.pair(i).name.replace("__", " × "))
                      for i in range(m.npair)]
        self.hastes = []
        if ficha.existe("protecao.interferencias.cilindros_expostos"):
            for nome in ficha["protecao.interferencias.cilindros_expostos"]:
                t = m.tendon(f"cil_{nome}").id
                adr = m.tendon_adr[t]
                s1, s2 = m.wrap_objid[adr], m.wrap_objid[adr + 1]
                self.hastes.append((s1, s2, f"haste do cilindro da {nome}"))
        self.raio_haste = ficha.valor("protecao.interferencias.raio_haste", 0.06)
        self.g_cacamba = m.geom("col_cacamba").id if "col_cacamba" in [m.geom(i).name for i in range(m.ngeom)] else None
        self.alerta = ficha["protecao.interferencias.distancia_alerta"]

    def distancias_hastes(self, d, distmax=0.05):
        saida = []
        if self.g_cacamba is not None:
            pts = np.vstack([_cantos_caixa(self.m, d, self.g_cacamba), d.site("dente").xpos])
            for s1, s2, nome in self.hastes:
                dist = _dist_segmento(pts, d.site_xpos[s1], d.site_xpos[s2]).min() - self.raio_haste
                saida.append((min(dist, distmax), f"cacamba × {nome}"))
        return saida

    def distancias(self, d, distmax=None):
        """Lista de (distância, descrição); só calcula até distmax (padrão: distância de alerta)."""
        distmax = self.alerta if distmax is None else distmax
        fromto = np.zeros(6)
        saida = []
        for g1, g2, nome in self.pares:
            saida.append((mujoco.mj_geomDistance(self.m, d, g1, g2, distmax, fromto), nome))
        if self.g_cacamba is not None:
            pts = np.vstack([_cantos_caixa(self.m, d, self.g_cacamba), d.site("dente").xpos])
            for s1, s2, nome in self.hastes:
                dist = _dist_segmento(pts, d.site_xpos[s1], d.site_xpos[s2]).min() - self.raio_haste
                saida.append((min(dist, distmax), f"cacamba × {nome}"))
        return saida


class MonitorDanos:
    def __init__(self, m, d, ficha):
        self.m, self.d = m, d
        self.f = f = carregar_ficha(ficha)
        self.eventos = []
        self.interf = Interferencias(m, f)
        self.forca_dano = f["protecao.interferencias.forca_dano"]
        fc = "protecao.fim_de_curso"
        self.v_alerta, self.v_dano = f[f"{fc}.velocidade_alerta"], f[f"{fc}.velocidade_dano"]
        self.t_alerta, self.t_dano = f["protecao.alivio.tempo_alerta"], f["protecao.alivio.tempo_dano"]
        el = "protecao.esforco_lateral"
        self.M_alerta, self.M_dano = f[f"{el}.momento_alerta"], f[f"{el}.momento_dano"]
        self.cil = [(m.actuator(i).name, m.actuator_trnid[i, 0], i) for i in range(m.nu)
                    if m.actuator_trntype[i] == mujoco.mjtTrn.mjTRN_TENDON]
        self.v_ant = np.zeros(m.ntendon)
        self.no_batente = np.zeros(m.ntendon, bool)
        self.t_alivio = np.zeros(m.nu)
        self.nivel_alivio = [None]*m.nu
        self.contato_ativo = {}                           # nome -> último instante em contato
        self.contato_evento = {}
        self.nivel_lateral = None
        self.t_lateral = 0.0
        self.max_momento_lateral = 0.0                    # filtrado
        self.max_momento_lateral_bruto = 0.0
        self.M_filtrado = 0.0
        self.tau_lateral = f.valor(f"{el}.constante_tempo_filtro", 0.05)
        self.id_lanca = m.body("lanca").id
        self.j_lanca = m.joint("lanca").id
        self.pares = {(m.pair_geom1[i], m.pair_geom2[i]): m.pair(i).name.replace("__", " × ") for i in range(m.npair)}
        self.pares.update({(b, a): n for (a, b), n in list(self.pares.items())})

    def _evento(self, *args, **extra):
        e = Evento(self.d.time, *args, extra=extra)
        self.eventos.append(e)
        return e

    def passo(self):
        m, d = self.m, self.d
        dt = m.opt.timestep
        # 1. interferência: contatos nos pares monitorados
        f6 = np.zeros(6)
        agora = {}
        for i in range(d.ncon):
            c = d.contact[i]
            nome = self.pares.get((c.geom1, c.geom2))
            if nome is None:
                continue
            mujoco.mj_contactForce(m, d, i, f6)
            agora[nome] = max(agora.get(nome, 0.0), abs(f6[0]))
        for nome, F in agora.items():
            ant = self.contato_ativo.get(nome)
            nivel = "dano" if F >= self.forca_dano else "alerta"
            if ant is None:
                self.contato_evento[nome] = self._evento("interferencia", nivel, nome, F, "N")
            else:                                         # mesma batida (quiques): atualiza o pico
                e = self.contato_evento[nome]
                e.valor = max(e.valor, F)
                if e.valor >= self.forca_dano:
                    e.nivel = "dano"
            self.contato_ativo[nome] = d.time
        for nome in list(self.contato_ativo):            # batida termina após 0,3 s sem contato
            if nome not in agora and d.time - self.contato_ativo[nome] > 0.3:
                del self.contato_ativo[nome]
        # haste do cilindro (não é contato do MuJoCo: distância geométrica)
        for dist, nome in self.interf.distancias_hastes(d):
            if dist <= 0 and nome not in self.contato_ativo:
                self.contato_evento[nome] = self._evento("interferencia", "dano", nome, -dist, "m de penetração")
            if dist <= 0:
                self.contato_ativo[nome] = d.time
        # 2. fim de curso: chegada ao batente com velocidade
        for nome, t, _ in self.cil:
            lo, hi = m.tendon_range[t]
            L, v = d.ten_length[t], d.ten_velocity[t]
            no = L <= lo + 1e-3 or L >= hi - 1e-3
            if no and not self.no_batente[t]:
                vc = abs(self.v_ant[t])
                if vc >= self.v_alerta:
                    self._evento("fim_de_curso", "dano" if vc >= self.v_dano else "alerta",
                                 f"cilindro {nome} ({'estendido' if L > (lo + hi)/2 else 'recolhido'})", vc, "m/s")
            self.no_batente[t] = no
            self.v_ant[t] = v
        # 3. alívio aberto: força do atuador no limite
        for i in range(m.nu):
            lo, hi = m.actuator_forcerange[i]
            F = d.actuator_force[i]
            if F >= 0.98*hi or F <= 0.98*lo:
                self.t_alivio[i] += dt
                nivel = "dano" if self.t_alivio[i] >= self.t_dano else ("alerta" if self.t_alivio[i] >= self.t_alerta else None)
                if nivel and nivel != self.nivel_alivio[i]:
                    self._evento("alivio", nivel, f"função {m.actuator(i).name}", self.t_alivio[i], "s")
                    self.nivel_alivio[i] = nivel
            else:
                self.t_alivio[i] = 0.0
                self.nivel_alivio[i] = None
        # 4. esforço lateral: momento fora do plano no pé da lança
        # filtro de 1ª ordem: a estrutura real é flexível e não sente o pico de
        # um contato rígido de poucos ms (ver ficha, constante_tempo_filtro)
        bruto = self.momento_fora_plano()
        self.max_momento_lateral_bruto = max(self.max_momento_lateral_bruto, bruto)
        a = m.opt.timestep/(self.tau_lateral + m.opt.timestep)
        self.M_filtrado += a*(bruto - self.M_filtrado)
        Mf = self.M_filtrado
        self.max_momento_lateral = max(self.max_momento_lateral, Mf)
        if Mf >= self.M_alerta:
            if self.nivel_lateral is None:
                self.nivel_lateral = self._evento("esforco_lateral", "alerta", "pé da lança", Mf, "N·m")
            e = self.nivel_lateral
            e.valor = max(e.valor, Mf)
            if e.valor >= self.M_dano:
                e.nivel = "dano"
            self.t_lateral = d.time
        elif self.nivel_lateral is not None and d.time - self.t_lateral > 0.5:
            self.nivel_lateral = None                     # episódio termina após 0,5 s abaixo do alerta

    def momento_fora_plano(self):
        """|momento| perpendicular ao eixo da junta da lança, no pino do pé da lança [N·m]."""
        m, d = self.m, self.d
        mujoco.mj_rnePostConstraint(m, d)
        cf = d.cfrc_int[self.id_lanca]                       # [torque, força] no CG da árvore
        c = d.subtree_com[m.body_rootid[self.id_lanca]]
        p = d.xanchor[self.j_lanca]
        tau = cf[:3] + np.cross(c - p, cf[3:])
        eixo = d.xaxis[self.j_lanca]
        return float(np.linalg.norm(tau - (tau @ eixo)*eixo))

    def resumo(self):
        r = {}
        for e in self.eventos:
            r.setdefault((e.tipo, e.nivel), 0)
            r[(e.tipo, e.nivel)] += 1
        return r

    def relatorio(self):
        if not self.eventos:
            return "nenhum evento de dano ou alerta"
        return "\n".join(str(e) for e in self.eventos)


class Assistente:
    """Prevenção de interferência: escala cada comando que aproxima o implemento da
    máquina quando a menor distância fica abaixo da distância de alerta; zera na
    distância mínima. Comandos que afastam passam livres."""

    FUNCOES = ("giro", "lanca", "braco", "cacamba")

    def __init__(self, m, d, ficha):
        from .geometria import Geometria2D
        self.m, self.d = m, d
        f = carregar_ficha(ficha)
        self.interf = Interferencias(m, f)
        self.d_alerta = f["protecao.interferencias.distancia_alerta"]
        self.d_min = f["protecao.interferencias.distancia_minima"]
        g = Geometria2D(f)
        # sentido da junta para comando positivo (cilindro estendendo)
        self.sentido = {"giro": 1.0}
        for c in ("lanca", "braco", "cacamba"):
            _, dl = g.braco_alavanca(c)
            self.sentido[c] = float(np.sign(np.median(dl)))
        self.qadr = {c: m.jnt_qposadr[m.joint(c).id] for c in self.FUNCOES}
        self.d2 = mujoco.MjData(m)
        self.atuando = False
        self.a_frear = f["protecao.interferencias.desaceleracao_frenagem"]
        self.t_resposta = f["comando.constante_tempo_carretel"]
        self.dist_ant = None
        # a coluna de óleo é uma mola: depois que o carretel fecha, a máquina ainda
        # anda ≈ v/ω (mais o atraso de seguimento). ω = √(k/m_ef) da função mais macia
        # (em geral o giro), com k do óleo + mangueiras e a massa efetiva na pose atual.
        from .mjcf import GeradorMJCF
        ger = GeradorMJCF(f)
        mef = ger.massas_efetivas(m, self._copia(m, d))
        k = {"giro": ger.rigidez_giro(), **{c: ger.rigidez_cilindro(c) for c in ("lanca", "braco", "cacamba")}}
        self.escala = 1.0
        self.tau_liberar = 1.0       # s: o fator cai na hora e volta devagar (não "ricocheteia")
        self.omega = min(np.sqrt(k[c]/mef[c]) for c in self.FUNCOES)

    @staticmethod
    def _copia(m, d):
        d2 = mujoco.MjData(m)
        d2.qpos[:], d2.qvel[:] = d.qpos, 0.0
        return d2

    def filtrar(self, comando, delta=0.01):
        """Aplicar DEPOIS da cadeia de comando (age sobre o carretel, como um sistema
        eletro-hidráulico). Usa a distância menos a distância de parada prevista."""
        comando = np.array(comando, float)
        alcance = 3*self.d_alerta
        dist = min(x for x, _ in self.interf.distancias(self.d, alcance))
        dt = self.m.opt.timestep
        v_ap = 0.0 if self.dist_ant is None else max(0.0, (self.dist_ant - dist)/dt)
        self.dist_ant = dist
        d_parada = v_ap*(self.t_resposta + 1.5/self.omega) + v_ap**2/(2*self.a_frear)
        dist_ef = dist - d_parada
        self.atuando = False
        alvo = float(np.clip((dist_ef - self.d_min)/(self.d_alerta - self.d_min), 0.0, 1.0))
        if alvo < self.escala:
            self.escala = alvo
        else:
            self.escala += dt/self.tau_liberar*(alvo - self.escala)
        if self.escala >= 0.999:
            return comando
        escala = self.escala
        d2 = self.d2
        for k, fn in enumerate(self.FUNCOES):
            if abs(comando[k]) < 1e-6:
                continue
            d2.qpos[:] = self.d.qpos
            d2.qpos[self.qadr[fn]] += delta*np.sign(comando[k])*self.sentido[fn]
            mujoco.mj_kinematics(self.m, d2)
            if min(x for x, _ in self.interf.distancias(d2, alcance)) < dist:   # este comando aproxima
                comando[k] *= escala
                self.atuando = True
        return comando
