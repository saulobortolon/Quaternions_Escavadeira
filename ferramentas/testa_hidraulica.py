"""Testes dos dois modelos hidráulicos gerados da ficha do EC200D:

- servo:   cada cilindro é um servo de posição (linearização do modelo de pressões);
- pressao: pressões das câmaras como estado (escavadeira/hidraulica.py), seguindo
           Jaiswal et al., Multibody Syst. Dyn. 65 (2024).

Verifica velocidades em vazio, carga parada, limite de potência, divisão de vazão
e o efeito da característica de vazão das válvulas (Fig. 11 do artigo),
o antirricochete do giro, a regeneração do braço e da lança, o circuito
de duas bombas (confluxo e prioridades) e as massas efetivas.
Roda no CI:  python ferramentas/testa_hidraulica.py
"""
import os
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from escavadeira import sim                          # noqa: E402
from escavadeira.comando import curva_vazao          # noqa: E402
from escavadeira.ficha import carregar_ficha         # noqa: E402

FICHA = "volvo_ec200d"
POSE = {"lanca": -7, "braco": 25, "cacamba": 78}     # meio dos cursos (caçamba abaixo do nível do solo)
FUNCOES = ("giro", "lanca", "braco", "cacamba")


def preparar(modo, ficha=FICHA, carga=0.0, pose=POSE):
    # hidráulica "no ar": a casca não toca o chão
    m, d = sim.carregar(ficha=ficha, hidraulica=modo, angulos_deg=pose, carga=carga, cacamba_no_solo=False)
    c = sim.criar_controle(m, d, ficha=ficha)
    for _ in range(250):
        c.aplicar([0, 0, 0, 0], m.opt.timestep)
        mujoco.mj_step(m, d)
    return m, d, c


def velocidade(m, d, k):
    if k == 0:
        return d.qvel[m.jnt_dofadr[m.joint("giro").id]]
    return d.ten_velocity[m.tendon("cil_" + FUNCOES[k]).id]


def correr(modo, joystick, T=1.0, janela=(0.6, 1.0), k=None, **kw):
    """Velocidade média da função k na janela de tempo; joystick pode ser função de t."""
    m, d, c = preparar(modo, **kw)
    k = int(np.argmax(np.abs(joystick))) if k is None else k
    vs, info = [], {}
    for n in range(int(T/m.opt.timestep)):
        t = n*m.opt.timestep
        c.aplicar(joystick(t) if callable(joystick) else joystick, m.opt.timestep)
        mujoco.mj_step(m, d)
        if janela[0] <= t <= janela[1]:
            vs.append(velocidade(m, d, k))
    if modo == "pressao":
        info = {"p_bomba": c.p_bomba, "Q_bomba": c.Q_bomba, "alivio": c.no_alivio.copy()}
    return float(np.mean(vs)), info


def verifica(nome, ok, detalhe):
    print(f"{'OK  ' if ok else 'FALHA'} {nome}: {detalhe}")
    return 0 if ok else 1


def main():
    f = carregar_ficha(FICHA)
    falhas = 0

    # 1. curvas de vazão (Fig. 3 do artigo): extremos e ordem
    curvas = {forma: curva_vazao(f.alterar("comando.caracteristica_vazao.forma", forma))
              for forma in ("linear", "abertura_rapida", "igual_porcentagem")}
    u = np.linspace(0, 1, 101)
    ok = all(abs(q(0.0)) < 1e-12 and abs(q(1.0) - 1) < 1e-12 and np.all(np.diff(q(u)) >= 0) for q in curvas.values())
    q3 = {k: float(q(1/3)) for k, q in curvas.items()}
    ok &= q3["abertura_rapida"] > q3["linear"] > q3["igual_porcentagem"]
    falhas += verifica("curvas de vazão", ok, "q(1/3) = " + ", ".join(f"{k} {v:.2f}" for k, v in q3.items()))

    # 2. velocidades em vazio a pleno comando: as do modelo (servo) e as nominais (pressões)
    m, _, cp = preparar("pressao")
    vmax_servo = sim._numerico(m, "vmax", None)
    k_rec = f["hidraulica.valvulas.razao_velocidade_recolhimento"]
    for k, fn in enumerate(FUNCOES):
        for s in (1, -1):
            j = np.zeros(4)
            j[k] = s
            T, jan = (2.5, (2.0, 2.5)) if fn == "giro" else (1.0, (0.6, 1.0))
            vs, _ = correr("servo", j, T, jan)
            vp, _ = correr("pressao", j, T, jan)
            nominal_p = cp.VMAX[k]*(k_rec if (s < 0 and fn != "giro") else 1.0)
            # o giro ainda acelera (limitado pelo torque): só confere a ordem de grandeza
            tol = 0.5 if fn == "giro" else 0.15
            # descendo, a lança vai mais rápido que o nominal: o peso empurra o óleo
            # pelo orifício de saída (é o que a válvula de saída controla)
            acima = 0.35 if (fn == "lanca" and s < 0) else tol
            # recolhendo o braço (cilindro avançando), a regeneração soma a vazão da haste
            if fn == "braco" and s > 0 and f.existe("hidraulica.funcoes.braco.regeneracao"):
                acima = 0.6
            # descendo a lança com regeneração, a bomba dá só uma fração da vazão
            # (o óleo do pistão completa a haste): a lança vazia desce mais devagar
            abaixo = tol
            if fn == "lanca" and s < 0 and f.existe("hidraulica.funcoes.lanca.regeneracao"):
                abaixo = 0.3
            r = abs(vp)/nominal_p
            ok = abs(abs(vs)/vmax_servo[k] - 1) < tol and 1 - abaixo < r < 1 + acima and np.sign(vp) == s
            falhas += verifica(f"velocidade {fn} {'+' if s > 0 else '−'}", ok,
                               f"servo {vs:+.3f} (vmax {vmax_servo[k]:.3f}); pressões {vp:+.3f} (nominal {nominal_p:.3f})")

    # 3. carga parada: o implemento não pode cair com os joysticks no neutro
    for modo in ("servo", "pressao"):
        m, d, c = preparar(modo, carga=2000)
        p0 = d.site("dente").xpos.copy()
        for _ in range(1500):
            c.aplicar([0, 0, 0, 0], m.opt.timestep)
            mujoco.mj_step(m, d)
        deriva = np.linalg.norm(d.site("dente").xpos - p0)
        falhas += verifica(f"segura 2 t parado 3 s ({modo})", deriva < 0.02, f"deriva {1e3*deriva:.1f} mm")

    # 4. limite de potência (só no modelo de pressões): carga pesada sobe mais devagar
    v0, i0 = correr("pressao", [0, 1, 0, 0])
    v6, i6 = correr("pressao", [0, 1, 0, 0], carga=6000)
    P = i6["p_bomba"]*i6["Q_bomba"]
    Pmax = f["hidraulica.bombas.potencia_motor"]*f["hidraulica.bombas.rendimento_global"]
    falhas += verifica("limite de potência", v6 < 0.8*v0 and P <= 1.02*Pmax,
                       f"lança sobe a {v0:.3f} m/s vazia e {v6:.3f} m/s com 6 t; "
                       f"p·Q = {P/1e3:.0f} kW (limite {Pmax/1e3:.0f} kW)")

    # 5. divisão de vazão: três funções juntas pedem mais que as bombas dão
    vj, ij = correr("pressao", [0, 1, 1, 1], k=1)
    Qb = f["hidraulica.bombas.quantidade"]*f["hidraulica.bombas.vazao_max"]
    falhas += verifica("divisão de vazão", vj < 0.8*v0 and ij["Q_bomba"] <= 1.001*Qb,
                       f"lança sozinha {v0:.3f} m/s, com braço e caçamba {vj:.3f} m/s; "
                       f"Q = {ij['Q_bomba']*6e4:.0f} L/min (máx {Qb*6e4:.0f})")

    # 6. Fig. 11 do artigo: com o joystick em rampa, a abertura rápida acelera antes
    def rampa(t):
        return [0, min(t/1.5, 1.0), 0, 0]
    t50 = {}
    for forma in ("abertura_rapida", "linear", "igual_porcentagem"):
        fx = f.alterar("comando.caracteristica_vazao.forma", forma)
        m, d, c = preparar("pressao", ficha=fx)
        v_alvo, t50[forma] = 0.5*c.VMAX[1], np.inf
        for n in range(int(2.0/m.opt.timestep)):
            c.aplicar(rampa(n*m.opt.timestep), m.opt.timestep)
            mujoco.mj_step(m, d)
            if velocidade(m, d, 1) >= v_alvo:
                t50[forma] = n*m.opt.timestep
                break
    ok = t50["abertura_rapida"] < t50["linear"] < t50["igual_porcentagem"]
    falhas += verifica("característica de vazão × resposta", ok,
                       "tempo até meia velocidade com o joystick em rampa: "
                       + ", ".join(f"{k} {v:.2f} s" for k, v in t50.items()))

    # 7. painel de instrumentos: leituras coerentes nos dois modelos (lança subindo com 3 t)
    from escavadeira.painel import Painel
    for modo in ("servo", "pressao"):
        m, d, c = preparar(modo, carga=3000)
        p = Painel(m, d, c, FICHA)
        for _ in range(500):
            c.aplicar([0, 1, 0, 0], m.opt.timestep)
            mujoco.mj_step(m, d)
            p.passo()
        L = p.leitura()
        pa, pb = L["p_camaras"]["lanca"]
        img = p.desenhar(np.zeros((480, 720, 3), np.uint8))
        ok = (pa > pb and L["p_bomba"] >= 0.99*pa and 5e6 < L["p_bomba"] < 40e6
              and img.shape == (480, 720, 3) and img.any() and L["estimado"] == (modo == "servo"))
        falhas += verifica(f"painel ({modo})", ok, f"bomba {L['p_bomba']/1e6:.1f} MPa, lança "
                           f"{pa/1e6:.1f}/{pb/1e6:.1f} MPa (pistão/haste), motor {L['carga_motor']:.0%}")

    # 8. giro: a válvula antirricochete dispara na parada e reduz o ricochete
    volta = {}
    for G in (f["hidraulica.valvulas.condutancia_antirricochete"], 0.0):
        fx = f.alterar("hidraulica.valvulas.condutancia_antirricochete", G)
        m, d, c = preparar("pressao", ficha=fx)
        jq, th = m.jnt_qposadr[m.joint("giro").id], []
        for n in range(int(8.0/m.opt.timestep)):
            c.aplicar([1 if n*m.opt.timestep < 2.5 else 0, 0, 0, 0], m.opt.timestep)
            mujoco.mj_step(m, d)
            th.append(d.qpos[jq])
        th = np.rad2deg(th)
        i = int(np.argmax(th))
        volta[G > 0] = (th[i] - th[i:].min(), np.ptp(th[-750:])/2)
    ok = volta[True][0] < 0.8*volta[False][0] and volta[True][1] < 0.5*volta[False][1]
    falhas += verifica("antirricochete do giro", ok,
                       f"volta {volta[True][0]:.1f}° com a válvula, {volta[False][0]:.1f}° sem; "
                       f"oscilação final ±{volta[True][1]:.2f}° × ±{volta[False][1]:.2f}°")

    # 9. regeneração do braço: recolhendo a partir do braço estendido com 2 t, o peso
    #    ajuda e, sem regeneração, a câmara do pistão cavita
    res = {}
    for k_reg in (f["hidraulica.funcoes.braco.regeneracao.razao_orificio"], 0.0):
        fx = f.alterar("hidraulica.funcoes.braco.regeneracao.razao_orificio", k_reg)
        m, d, c = preparar("pressao", ficha=fx, carga=2000, pose={"lanca": 0, "braco": 70, "cacamba": 60})
        jq = m.jnt_qposadr[m.joint("braco").id]
        a0, cav, qr = d.qpos[jq], 0, 0.0
        for _ in range(int(1.5/m.opt.timestep)):
            c.aplicar([0, 0, 1, 0], m.opt.timestep)
            mujoco.mj_step(m, d)
            cav += c.cavitando[2]
            qr = max(qr, c.q_reg[2])
        res[k_reg > 0] = (cav*m.opt.timestep, np.rad2deg(a0 - d.qpos[jq]), qr)
    ok = res[True][0] < 0.05 and res[False][0] > 0.3 and res[True][1] > 1.2*res[False][1] and res[False][2] == 0
    falhas += verifica("regeneração do braço", ok,
                       f"cavitação {res[True][0]:.2f} s com, {res[False][0]:.2f} s sem; braço recolhe "
                       f"{res[True][1]:.0f}° × {res[False][1]:.0f}° em 1,5 s; vazão regenerada máx {res[True][2]*6e4:.0f} L/min")

    # 10. regeneração da lança: descendo com 3 t, sem cavitar, com menos vazão da bomba;
    #     empurrando o chão (a carga não puxa) a regeneração corta e a força é a mesma
    R = "hidraulica.funcoes.lanca.regeneracao"
    sem = (f.alterar(f"{R}.razao_orificio", 0.0).alterar(f"{R}.fracao_bomba", 1.0)
            .alterar(f"{R}.abertura_retorno", 1.0))
    res = {}
    for rot, fx in (("com", f), ("sem", sem)):
        m, d, c = preparar("pressao", ficha=fx, carga=3000)
        cav, V, Qb = 0, [], []
        for n in range(int(1.4/m.opt.timestep)):
            c.aplicar([0, -1, 0, 0], m.opt.timestep)
            mujoco.mj_step(m, d)
            cav += c.cavitando[1]
            if n*m.opt.timestep > 0.6:
                V.append(velocidade(m, d, 1)); Qb.append(c.Q_bomba)
        m, d = sim.carregar(ficha=fx, hidraulica="pressao")            # caçamba no chão
        c = sim.criar_controle(m, d, ficha=fx)
        q0 = d.qpos[3:7].copy()
        for _ in range(1750):
            c.aplicar([0, -1, 0, 0] if _ >= 250 else [0, 0, 0, 0], m.opt.timestep)
            mujoco.mj_step(m, d)
        incl = np.rad2deg(2*np.arccos(min(1.0, abs(float(np.dot(q0, d.qpos[3:7]))))))
        res[rot] = (cav*m.opt.timestep, -np.mean(V), np.mean(Qb), incl)
    ok = (res["com"][0] < 0.05 and res["sem"][0] > 0.3 and res["com"][1] < res["sem"][1]
          and res["com"][2] < 0.5*res["sem"][2] and abs(res["com"][3] - res["sem"][3]) < 1.0 and res["com"][3] > 10)
    falhas += verifica("regeneração da lança", ok,
                       f"3 t descendo: cavitação {res['com'][0]:.2f} s com, {res['sem'][0]:.2f} s sem; "
                       f"{res['com'][1]:.2f} × {res['sem'][1]:.2f} m/s; bomba {res['com'][2]*6e4:.0f} × {res['sem'][2]*6e4:.0f} L/min; "
                       f"empurrando o chão levanta a máquina {res['com'][3]:.1f}° × {res['sem'][3]:.1f}°")

    # 11. circuito de duas bombas: o giro sozinho usa só a P2 (a P1 fica na espera);
    #     com o braço junto, a prioridade do giro na P2 empurra o braço para a P1;
    #     a potência das duas bombas não passa do motor
    def media_bombas(fx, js, T=1.5):
        m, d, c = preparar("pressao", ficha=fx, carga=1000)
        V, Q, P = [], [], []
        for n in range(int(T/m.opt.timestep)):
            c.aplicar(js, m.opt.timestep)
            mujoco.mj_step(m, d)
            if n*m.opt.timestep > 1.0:
                V.append(c.velocidades()); Q.append(c.Q_por_bomba.copy()); P.append(c.potencia)
        return np.mean(V, axis=0), np.mean(Q, axis=0), max(P)
    sem_prio = f.alterar("hidraulica.circuito.prioridades",
                         [r for r in f["hidraulica.circuito.prioridades"] if r["funcao"] != "giro"])
    _, Qg, Pg = media_bombas(f, [1, 0, 0, 0])
    Vp, Qp, Pp = media_bombas(f, [1, 0, 1, 0])
    Vs, Qs, _ = media_bombas(sem_prio, [1, 0, 1, 0])
    Pmax = f["hidraulica.bombas.potencia_motor"]*f["hidraulica.bombas.rendimento_global"]
    ok = (Qg[0] < 1e-6 and Qg[1] > 0 and Vp[0] >= Vs[0] and Vp[2] < Vs[2] and max(Pg, Pp) <= 1.001*Pmax)
    falhas += verifica("circuito: confluxo e prioridades", ok,
                       f"giro sozinho: P1/P2 = {Qg[0]*6e4:.0f}/{Qg[1]*6e4:.0f} L/min; giro + braço com/sem prioridade "
                       f"do giro: giro {Vp[0]:.3f}/{Vs[0]:.3f} rad/s, braço {Vp[2]:.3f}/{Vs[2]:.3f} m/s; "
                       f"potência máx {max(Pg, Pp)/1e3:.0f} kW (limite {Pmax/1e3:.0f})")

    # 12. massa efetiva com os outros atuadores travados (mola de óleo, Notebook 3 §4)
    from escavadeira.mjcf import GeradorMJCF
    m, d, c = preparar("pressao", carga=3000)
    ger = GeradorMJCF(f)
    livre, trav = ger.massas_efetivas(m, d), ger.massas_efetivas(m, d, travar_outros=True)
    ok = all(0 < livre[k] <= trav[k]*1.0001 for k in livre)
    falhas += verifica("massas efetivas", ok, ", ".join(f"{k} {livre[k]/1e3:.0f}/{trav[k]/1e3:.0f} t" for k in livre)
                       + " (livres/travados; giro em t·m²)")

    if falhas:
        sys.exit(f"{falhas} verificação(ões) falharam")
    print("Hidráulica: todas as verificações OK")


if __name__ == "__main__":
    main()
