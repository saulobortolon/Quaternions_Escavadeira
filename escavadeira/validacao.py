"""
Confronta o modelo gerado de uma ficha com os dados publicados da máquina:
massa operacional, faixas de trabalho, forças ISO 6015, giro e tabela de
capacidade de elevação ISO 10567.

    from escavadeira.validacao import relatorio
    print(relatorio("volvo_ec200d"))
"""
import numpy as np
import mujoco

from .ficha import carregar_ficha
from .geometria import Geometria2D
from .mjcf import gerar_mjcf, _denso_efc

G = 9.81


def _ang_reta(a, b):
    return np.arctan2(b[1] - a[1], b[0] - a[0])


class Validador:
    def __init__(self, ficha):
        self.f = carregar_ficha(ficha)
        self.g = Geometria2D(self.f)
        self.hg = self.f["geometria.material_rodante.altura_rolamento_giro"]
        self.m = mujoco.MjModel.from_xml_string(gerar_mjcf(self.f))
        self.d = mujoco.MjData(self.m)
        self.m.opt.jacobian = mujoco.mjtJacobian.mjJAC_DENSE

    # ---------------- massa ----------------
    def massa(self):
        return float(sum(self.m.body_mass)) - 0.001          # menos a carga fictícia

    # ---------------- faixas de trabalho ----------------
    def faixas_trabalho(self, n=81):
        g, hg = self.g, self.hg
        faixas, ang, pts, p = g.envelope(n)
        x, z = p[0], p[1] + hg
        a_ponta = sum(ang[c] for c in g.ativos)
        a_ref = _ang_reta(g.pinos[g.corpos[g.ponta_corpo]["pivo"]], g.pinos[g.ponta_pino])
        a_abs = a_ref + a_ponta                                 # direção pino da caçamba -> dente
        r = {"alcance_max": x.max(), "profundidade_max": -z.min(), "altura_corte_max": z.max()}
        m = np.abs(z) < 0.06
        r["alcance_max_solo"] = x[m].max() if m.any() else np.nan
        m = np.abs(np.angle(np.exp(1j*(a_abs + np.pi/2)))) < np.deg2rad(4)
        r["altura_descarga_max"] = z[m].max() if m.any() else np.nan
        frente = np.max([v[0] for k, v in pts.items() if np.ndim(v[0])] + [x], axis=0)
        zs = np.min([v[1] for k, v in pts.items() if np.ndim(v[1])] + [p[1]], axis=0) + hg
        m = zs > 0
        r["raio_giro_frontal_min"] = frente[m].min() if m.any() else np.nan
        a, b = faixas[-1]
        r["rotacao_cacamba"] = np.rad2deg(b - a)
        return r

    # ---------------- dimensões de transporte ----------------
    def dimensoes_transporte(self):
        """Comprimento total e altura da lança na pose de transporte (sim.pose_transporte):
        pinos do implemento mais o raio dos olhais (geometria.colisao.raio_olhal) e a casca
        da caçamba; a traseira é o raio de giro traseiro. Devolve também os ângulos da pose.
        As cápsulas de colisão não servem aqui: envolvem a estrutura com folga."""
        from . import sim
        m, d = self.m, self.d
        ang = sim.pose_transporte(m)
        d.qpos[:] = m.qpos0
        d.qpos[0:3] = [0, 0, sim._numerico(m, "altura_chassi", 0.46)]
        d.qpos[3:7] = [1, 0, 0, 0]
        for j, a in ang.items():
            d.qpos[m.jnt_qposadr[m.joint(j).id]] = np.deg2rad(a)
        sim.fechar_cadeia(m, d)
        mujoco.mj_forward(m, d)
        r = self.f["geometria.colisao.raio_olhal"]
        giro = m.body("giro").id
        pinos = np.array([d.site_xpos[i] for i in range(m.nsite)
                          if m.site_bodyid[i] not in (0, giro, m.body("chassi").id)])
        frente, topo = pinos[:, 0].max() + r, pinos[:, 2].max() + r
        for i in sim.geoms_casca(m):
            R = d.geom_xmat[i].reshape(3, 3)
            cen = d.geom_xpos[i] + R @ m.geom_aabb[i][:3]
            ext = np.abs(R) @ m.geom_aabb[i][3:]
            frente, topo = max(frente, cen[0] + ext[0]), max(topo, cen[2] + ext[2])
        tras = self.f["geometria.estrutura_superior.raio_giro_traseiro"]
        return {"comprimento_total": tras + frente, "altura_lanca": topo}, ang

    # ---------------- forças ISO 6015 ----------------
    def forcas_iso6015(self):
        g = self.g
        raio = self.f["validacao.forcas_iso6015.raio_cacamba"]
        out = {}
        c = g.cilindros["cacamba"]
        p = self.f["hidraulica.funcoes.cacamba.pressao_alivio"]
        _, dL = g.braco_alavanca("cacamba")
        out["cacamba"] = p*c["A_cab"]*c["n"]*np.abs(dL).max()/raio
        c = g.cilindros["braco"]
        p = self.f["hidraulica.funcoes.braco.pressao_alivio"]
        _, dL = g.braco_alavanca("braco")
        pino_c = g.corpos[g.ponta_corpo]["pivo"]
        L2 = np.linalg.norm(g.pinos[pino_c] - g.pinos[g.corpos["braco"]["pivo"]])
        out["braco"] = p*c["A_cab"]*c["n"]*np.abs(dL).max()/(L2 + raio)
        return out

    # ---------------- tabela de elevação ----------------
    def _pose_elevacao(self, raio, altura):
        """Ângulos (lança, braço) que levam o pino da caçamba a (raio, altura do solo)."""
        g = self.g
        pe, pl = g.pinos[g.corpos["lanca"]["pivo"]], g.pinos[g.corpos["braco"]["pivo"]]
        pc = g.pinos[g.corpos[g.ponta_corpo]["pivo"]]
        L1, L2 = np.linalg.norm(pl - pe), np.linalg.norm(pc - pl)
        a1r, a2r = _ang_reta(pe, pl), _ang_reta(pl, pc)
        alvo = np.array([raio, altura - self.hg]) - pe
        r = np.linalg.norm(alvo)
        cg = (L1**2 + L2**2 - r**2)/(2*L1*L2)
        if abs(cg) > 1:
            return None
        faixas = {c: g.faixa_junta(c) for c in ("lanca", "braco")}
        for s in (1, -1):
            rel = s*(np.pi - np.arccos(cg))                     # ângulo braço − lança
            a1 = np.arctan2(alvo[1], alvo[0]) - np.arctan2(L2*np.sin(rel), L1 + L2*np.cos(rel))
            t1, t2 = a1 - a1r, rel - (a2r - a1r)
            t1, t2 = np.angle(np.exp(1j*t1)), np.angle(np.exp(1j*t2))
            if faixas["lanca"][0] <= t1 <= faixas["lanca"][1] and faixas["braco"][0] <= t2 <= faixas["braco"][1]:
                return t1, t2
        return None

    def elevacao(self, raio, altura, transversal):
        """(carga de tombamento, capacidade hidráulica) em kg na ponta do braço sem caçamba."""
        m, d, g = self.m, self.d, self.g
        pose = self._pose_elevacao(raio, altura)
        if pose is None:
            return None
        massa_orig = m.body_mass.copy()
        m.body_mass[m.body("cacamba").id] = 0.0
        m.body_mass[m.body("carga").id] = 0.0
        mujoco.mj_resetData(m, d)
        d.qpos[m.jnt_qposadr[m.joint("lanca").id]] = pose[0]
        d.qpos[m.jnt_qposadr[m.joint("braco").id]] = pose[1]
        from .sim import fechar_cadeia
        fechar_cadeia(m, d)
        mujoco.mj_forward(m, d)
        # ---- tombamento: momentos em torno da linha de tombamento ----
        mr = "geometria.material_rodante"
        dist = self.f[f"{mr}.comprimento_contato"]/2 if not transversal else self.f[f"{mr}.bitola"]/2
        M = m.body_mass.copy()
        pos = d.xipos.copy()                                   # x = direção do implemento
        s = np.array([pos[i, 0] for i in range(m.nbody)])
        if transversal:                                        # implemento de lado: o chassi não gira
            ic = m.body("chassi").id
            s[ic] = d.xipos[ic, 1]
        momento = sum(M[i]*(dist - s[i]) for i in range(m.nbody))
        tomb = momento/(raio - dist) if raio > dist + 1e-6 else np.inf   # carga dentro da linha: não tomba
        # ---- capacidade hidráulica: forças nos cilindros da lança e do braço ----
        nv = m.nv
        jp = np.zeros((3, nv))
        mujoco.mj_jac(m, d, jp, None, d.site(g.corpos[g.ponta_corpo]["pivo"]).xpos, m.body("braco").id)
        TJ = np.zeros((m.ntendon, nv))
        mujoco.mju_sparse2dense(TJ, d.ten_J, m.ten_J_rownnz, m.ten_J_rowadr, m.ten_J_colind)
        cap = np.inf
        for nome in ("lanca", "braco"):
            dof = m.jnt_dofadr[m.joint(nome).id]
            ell = TJ[m.tendon(f"cil_{nome}").id, dof]
            a = d.qfrc_bias[dof]/ell                           # força só com o peso próprio
            b = G*jp[2, dof]/ell                               # por kg de carga
            c = g.cilindros[nome]
            p = self.f[f"hidraulica.funcoes.{nome}.pressao_alivio"]
            fmax, fmin = p*c["A_cab"]*c["n"], -p*c["A_haste"]*c["n"]
            lim = (fmax - a)/b if b > 0 else (fmin - a)/b
            cap = min(cap, lim)
        m.body_mass[:] = massa_orig
        return tomb, cap

    def tabela_elevacao(self):
        cols = self.f["validacao.tabela_elevacao.colunas"]
        linhas = self.f["validacao.tabela_elevacao.linhas"]
        saida = []
        for ln in linhas:
            r = dict(zip(cols, ln))
            for lado in ("longitudinal", "transversal"):
                if r[lado] is None:
                    continue
                e = self.elevacao(r["raio"], r["altura"], lado == "transversal")
                if e is None:
                    continue
                tomb, cap = e
                nominal = min(0.75*tomb, 0.87*cap)
                saida.append(dict(altura=r["altura"], raio=r["raio"], lado=lado, tabela=r[lado],
                                  tabela_hidraulico=r[f"{lado}_hidraulico"], modelo=nominal,
                                  modelo_hidraulico=0.87*cap < 0.75*tomb,
                                  tombamento=tomb, hidraulica=cap))
        return saida


def metricas(ficha="volvo_ec200d"):
    """Comparação modelo × publicado: lista de (grupo, nome, publicado, modelo) e a tabela de elevação."""
    v = Validador(ficha)
    f = v.f
    itens = [("massa", "massa operacional [kg]", f["massas.massa_operacional"], v.massa())]
    for k, val in v.faixas_trabalho().items():
        if f.existe(f"validacao.faixas_trabalho.{k}"):
            un = "°" if k == "rotacao_cacamba" else "m"
            itens.append(("faixas", f"{k.replace('_', ' ')} [{un}]", f[f"validacao.faixas_trabalho.{k}"], val))
    if f.existe("validacao.dimensoes_transporte"):
        dims, _ = v.dimensoes_transporte()
        for k, val in dims.items():
            itens.append(("dimensoes", f"{k.replace('_', ' ')} (transporte) [m]", f[f"validacao.dimensoes_transporte.{k}"], val))
    for k, val in v.forcas_iso6015().items():
        itens.append(("forcas", f"força ISO 6015 {k} [kN]", f[f"validacao.forcas_iso6015.{k}"]/1e3, val/1e3))
    from .mjcf import GeradorMJCF
    mef = GeradorMJCF(f).massas_efetivas(v.m, v.d)
    return v, itens, v.tabela_elevacao(), mef


def relatorio(ficha="volvo_ec200d"):
    v, itens, tab, mef = metricas(ficha)
    f = v.f
    lin = [f"# Validação da ficha `{f.id}`", "",
           "Gerado por `ferramentas/valida_ficha.py`. Modelo MuJoCo gerado da ficha × dados publicados.", "",
           "| Grandeza | Publicado | Modelo | Erro |", "|---|---|---|---|"]
    for _, nome, pub, mod in itens:
        lin.append(f"| {nome} | {pub:.4g} | {mod:.4g} | {(mod - pub)/pub*100:+.1f}% |")
    lin += ["", f"Inércia de giro na pose de referência (sem publicação para comparar): "
                f"{mef['giro']:.3g} kg·m² (o hydrasim usa 1,5·10⁵ kg·m² para a classe PC200).", "",
            "## Tabela de elevação (ISO 10567), kg na ponta do braço sem caçamba", "",
            "| Altura | Raio | Lado | Tabela | Modelo | Erro | Limite tabela / modelo |", "|---|---|---|---|---|---|---|"]
    erros = {"tombamento": [], "hidráulica": []}
    for r in tab:
        e = (r["modelo"] - r["tabela"])/r["tabela"]*100
        lt = "hidr." if r["tabela_hidraulico"] else "tomb."
        lm = "hidr." if r["modelo_hidraulico"] else "tomb."
        erros["hidráulica" if r["tabela_hidraulico"] else "tombamento"].append(e)
        lin.append(f"| {r['altura']:+.1f} m | {r['raio']:.1f} m | {r['lado']} | {r['tabela']:.0f} | {r['modelo']:.0f} | {e:+.0f}% | {lt} / {lm} |")
    lin.append("")
    for k, es in erros.items():
        if es:
            es = np.array(es)
            lin.append(f"- valores limitados por **{k}** na tabela: erro médio {es.mean():+.1f}%, "
                       f"erro absoluto mediano {np.median(np.abs(es)):.1f}% ({len(es)} pontos)")
    cols = f["validacao.tabela_elevacao.colunas"]
    fora = [dict(zip(cols, ln)) for ln in f["validacao.tabela_elevacao.linhas"]]
    fora = sorted({(r["altura"], r["raio"]) for r in fora if v._pose_elevacao(r["raio"], r["altura"]) is None})
    if fora:
        lin.append("- pontos da tabela **fora do alcance** do modelo (ponta do braço): "
                   + ", ".join(f"{h:+.1f} m / {r:.1f} m" for h, r in fora)
                   + ". Nas colunas de alcance máximo o prospecto dá 0,1–0,2 m a mais do que a geometria que reproduz as faixas de trabalho; "
                   "os pontos junto da máquina pedem o braço mais recolhido do que a faixa ajustada. Os dois casos mostram o que o prospecto não determina.")
    return "\n".join(lin)
