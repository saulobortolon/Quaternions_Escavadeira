"""
Gera o modelo MuJoCo (MJCF) de uma escavadeira a partir de uma ficha de máquina.

Correspondência ficha -> MuJoCo:
- pinos (pose de referência)      -> posições dos corpos e sites; θ = 0 na pose de referência
- cilindros                       -> tendões espaciais entre os pinos; limites = recolhido .. recolhido+curso
- atrito dos cilindros            -> damping (viscoso) e frictionloss (Coulomb) do tendão
- pressão de alívio × área        -> forcerange assimétrico (avanço: área do pistão; retorno: área anular)
- compressibilidade do óleo       -> rigidez kp do atuador de posição: k = n·β·(A²/V_cab + A_a²/V_haste)
- amortecimento relativo ζ        -> kv = 2ζ√(kp·m_ef), com a massa efetiva calculada no próprio modelo
- quadrilátero da caçamba         -> restrição <connect> entre biela e caçamba
- massas por componentes          -> <inertial> com inércia de caixa equivalente (teorema dos eixos paralelos)

Os nomes (chassi, giro, lanca, braco, cacamba, carga, dente, esteira_e, esteira_d,
solo, cil_*) são os mesmos de modelos/escavadeira.xml, para que sim.carregar
funcione com os dois.
"""
import numpy as np

from .geometria import Geometria2D

RAIO_VISUAL = {"lanca": 0.24, "braco": 0.17, "balancim": 0.05, "biela": 0.05, "cacamba": 0.08}
# chapas laterais (só visual): contorno convexo dos pinos do corpo, arredondado nos
# olhais -> lança e braço ficam aproximadamente triangulares vistos de lado.
# (raio do olhal, largura) em m, estimativas da classe de 20 t
CHAPA_VISUAL = {"lanca": (0.22, 0.55), "braco": (0.18, 0.45)}
FOLGA_CILINDRO = 0.12        # do centro do pino ao fundo da camisa e ao pistão [m]
VAO_LANCA = (-0.5, 0.45)     # vão central da plataforma (y, m) onde ficam o pé da lança e os cilindros


def _f(v):
    return " ".join(f"{x:.6g}" for x in np.atleast_1d(v))


def _xyz(p2):
    p2 = np.asarray(p2, float)
    return np.array([p2[0], 0.0, p2[1]]) if p2.size == 2 else p2


def _inercia_caixa(m, dims, ang_y=0.0):
    """Tensor de inércia (3×3) de uma caixa sólida, com o comprimento girado de ang_y
    no plano x-z (ângulo da reta, positivo levantando)."""
    a, b, c = dims
    I = m/12*np.diag([b*b + c*c, a*a + c*c, a*a + b*b])
    ca, sa = np.cos(ang_y), np.sin(ang_y)
    R = np.array([[ca, 0, -sa], [0, 1, 0], [sa, 0, ca]])   # leva x̂ para (cos, 0, sen)
    return R @ I @ R.T


def _inercia_completa(I):
    return np.array([I[0, 0], I[1, 1], I[2, 2], I[0, 1], I[0, 2], I[1, 2]])


def _compor(componentes):
    """[(m, cm(3), I_cm(3×3))] -> (m_total, cm, I no cm)."""
    M = sum(m for m, _, _ in componentes)
    cm = sum(m*np.asarray(c) for m, c, _ in componentes)/M
    I = np.zeros((3, 3))
    for m, c, Ic in componentes:
        d = np.asarray(c) - cm
        I += Ic + m*(np.dot(d, d)*np.eye(3) - np.outer(d, d))
    return M, cm, I


class GeradorMJCF:
    def __init__(self, ficha):
        self.f = ficha
        self.g = Geometria2D(ficha)
        mr = "geometria.material_rodante"
        self.hg = ficha[f"{mr}.altura_rolamento_giro"]

    # ---------- massas ----------
    def _componentes(self, corpo):
        f = self.f
        base = f"massas.corpos.{corpo}"
        dados = f["massas.corpos"][corpo]
        lista = []
        itens = [(f"{base}.componentes.{i}", c) for i, c in enumerate(dados["componentes"])] \
            if "componentes" in dados else [(base, dados)]
        for pre, c in itens:
            m = f[f"{pre}.massa"]
            cm = _xyz(f[f"{pre}.cm"])
            if "inercia" in c:
                v = c["inercia"]
                I = np.array([[v[0], v[3], v[4]], [v[3], v[1], v[5]], [v[4], v[5], v[2]]])
            else:
                ang = 0.0
                if "eixo_caixa" in c:
                    pa, pb = (self.g.pinos[p] for p in c["eixo_caixa"])
                    ang = np.arctan2(pb[1] - pa[1], pb[0] - pa[0])
                I = _inercia_caixa(m, f[f"{pre}.caixa"], ang)
            lista.append((m, cm, I))
        return lista

    def inercial(self, corpo, origem):
        """<inertial> no referencial do corpo (origem = posição do pivô no referencial do giro)."""
        M, cm, I = _compor(self._componentes(corpo))
        return (f'<inertial pos="{_f(cm - origem)}" mass="{M:.6g}" '
                f'fullinertia="{_f(_inercia_completa(I))}"/>')

    # ---------- hidráulica ----------
    def rigidez_cilindro(self, nome):
        """k = n·(β_cab·A_cab²/V_cab + β_haste·A_haste²/V_haste) a meio curso [N/m],
        com β efetivo de óleo + mangueiras (escavadeira/hidraulica.py, eq. 13 de Jaiswal 2024)."""
        from .hidraulica import modulo_efetivo
        c = self.g.cilindros[nome]
        V0 = self.f[f"hidraulica.funcoes.{nome}.volume_morto"]
        y = c["curso"]/2
        Va, Vb = V0 + c["A_cab"]*y, V0 + c["A_haste"]*(c["curso"] - y)
        ba, bb = modulo_efetivo(self.f, V0, Va), modulo_efetivo(self.f, V0, Vb)
        return c["n"]*(ba*c["A_cab"]**2/Va + bb*c["A_haste"]**2/Vb)

    def rigidez_giro(self):
        from .hidraulica import modulo_efetivo
        D = self.f["hidraulica.funcoes.giro.deslocamento_equivalente"]
        V0 = self.f["hidraulica.funcoes.giro.volume_morto"]
        return modulo_efetivo(self.f, V0, V0)*D**2*(2/V0)

    def velocidades_max(self):
        """Velocidades em vazio: giro [rad/s] e cilindros [m/s], com a vazão das bombas da função."""
        Q = self.f["hidraulica.bombas.vazao_max"]
        v = [self.f["hidraulica.funcoes.giro.velocidade_max"]]
        for nome in ("lanca", "braco", "cacamba"):
            c = self.g.cilindros[nome]
            v.append(self.f[f"hidraulica.funcoes.{nome}.bombas"]*Q/(c["n"]*c["A_cab"]))
        return np.array(v)

    def plataforma(self, x0, x1, larg):
        """Visual da estrutura superior: caixa de 1 m de altura com um recorte no
        lugar da cabine (que fica sobre um piso baixo), para a vista interna."""
        f = self.f
        if not f.existe("geometria.colisao.cabine.centro"):
            return [f'<geom type="box" size="{(x1 - x0)/2:.4g} {larg/2:.4g} 0.5" pos="{(x0 + x1)/2:.4g} 0 0.5"/>']
        c = np.asarray(f["geometria.colisao.cabine.centro"], float)
        h = np.asarray(f["geometria.colisao.cabine.meia"], float)
        cx0, cy0, zp = c[0] - h[0], c[1] - h[1], c[2] - h[2]
        # vão central da lança: pé da lança e base dos cilindros ficam à vista
        ve, vd = max(cy0, VAO_LANCA[1]), VAO_LANCA[0]
        caixas = [((x0, -larg/2, 0.0), (cx0, larg/2, 1.0)),          # atrás da cabine (motor, capô)
                  ((cx0, -larg/2, 0.0), (x1, vd, 1.0)),              # à direita do vão (tanques, caixa)
                  ((cx0, vd, -0.25), (x1, ve, 0.0)),                 # fundo do vão (chassi giratório)
                  ((cx0, ve, 0.0), (x1, larg/2, zp))]                # piso da cabine
        return [f'<geom type="box" size="{_f((np.array(b) - np.array(a))/2)}" pos="{_f((np.array(a) + np.array(b))/2)}"/>'
                for a, b in caixas]

    # ---------- caçamba: casca de placas ----------
    def perfil_cacamba(self):
        """Pontos do perfil lateral da caçamba no referencial do giro (pose de
        referência), a ponta dos dentes, o eixo y e a largura interna."""
        f, g = self.f, self.g
        c = "geometria.cacamba_casca"
        pa, pb = _xyz(g.pinos["pino_cacamba"]), _xyz(g.pinos["dente"])
        L = np.linalg.norm(pb - pa)
        ax = (pb - pa)/L
        nz = np.array([-ax[2], 0.0, ax[0]])            # lado do volume (o do pino da biela)
        pts = np.array([pa + u*L*ax + v*nz for u, v in f[f"{c}.perfil"]])
        return pts, pb, f[f"{c}.largura_interna"]

    def volume_cacamba(self):
        """(rasa, coroada) em m³: área do perfil × largura; coroa 1:1 da SAE J296,
        W·b²/4 − b³/12, com b = abertura entre a borda de cima e a lâmina."""
        pts, _, W = self.perfil_cacamba()
        x, z = pts[:, 0], pts[:, 2]
        A = 0.5*abs(np.dot(x, np.roll(z, -1)) - np.dot(z, np.roll(x, -1)))
        b = np.linalg.norm(pts[-1] - pts[0])
        return A*W, A*W + W*b**2/4 - b**3/12

    def centro_volume_cacamba(self):
        """Centroide do perfil da caçamba (centro do conteúdo), no referencial do corpo 'cacamba'."""
        pts, _, _ = self.perfil_cacamba()
        x, z = pts[:, 0], pts[:, 2]
        cr = x*np.roll(z, -1) - np.roll(x, -1)*z
        A = cr.sum()/2
        c = np.array([((x + np.roll(x, -1))*cr).sum()/(6*A), 0.0, ((z + np.roll(z, -1))*cr).sum()/(6*A)])
        return c - _xyz(self.g.pinos[self.g.corpos["cacamba"]["pivo"]])

    def casca_cacamba(self, origem):
        """(malhas, geoms) da casca: fundo e costas em placas, laterais em malha
        convexa (o perfil fechado pela boca é convexo), lâmina e dentes.
        Contato: contype=4, conaffinity=4 -> toca o solo (conaffinity 5) e objetos,
        mas não as esteiras nem o resto da máquina (isso é dos pares monitorados)."""
        f = self.f
        c = "geometria.cacamba_casca"
        if not f.existe(c):
            return [], []
        pts, dente, W = self.perfil_cacamba()
        pts = pts - origem
        dente = dente - origem
        t = f[f"{c}.espessura"]
        est = 'contype="4" conaffinity="4" condim="4" friction="0.5 0.02 0.002" rgba="0.85 0.6 0.1 1"'
        geoms, malhas = [], []
        for a, b in zip(pts, pts[1:]):
            dlt = b - a
            comp = np.linalg.norm(dlt)
            ang = -np.rad2deg(np.arctan2(dlt[2], dlt[0]))
            geoms.append(f'<geom class="casca" type="box" pos="{_f((a + b)/2)}" euler="0 {ang:.5g} 0" '
                         f'size="{comp/2 + t/2:.4g} {W/2 + t:.4g} {t/2:.4g}" {est}/>')
        for lado, sy in (("e", 1), ("d", -1)):
            y0 = sy*(W/2 + t/2)
            vert = [(p[0], y0 + dy, p[2]) for p in pts for dy in (-t/2, t/2)]
            malhas.append(f'<mesh name="lado_cacamba_{lado}" vertex="{" ".join(f"{v:.4f}" for p in vert for v in p)}"/>')
            geoms.append(f'<geom class="casca" type="mesh" mesh="lado_cacamba_{lado}" {est}/>')
        n = int(f.valor(f"{c}.numero_dentes", 5))
        r = f.valor(f"{c}.raio_dentes", 0.035)
        base = pts[-2] + 0.7*(pts[-1] - pts[-2])          # dentes saem um pouco antes da lâmina
        for k in range(n):
            y = (k - (n - 1)/2)*(W - 2*r)/max(n - 1, 1)
            geoms.append(f'<geom class="casca" type="capsule" fromto="{_f(base + [0, y, 0])} {_f(dente + [0, y, 0])}" '
                         f'size="{r:.3g}" {est}/>')
        return malhas, geoms

    # ---------- cabine: câmera do operador e moldura ----------
    def cabine_interna(self):
        """Câmera 'cabine' no olho do operador, olhando para a frente (+x) e um pouco
        para baixo, e uma moldura simples (colunas, teto, peitoril) que aparece na
        vista interna. O vidro (group 2) é escondido nessa vista."""
        f = self.f
        es = "geometria.estrutura_superior"
        if not f.existe(f"{es}.olho_operador"):
            return []
        olho = np.asarray(f[f"{es}.olho_operador"], float)
        a = np.deg2rad(f.valor(f"{es}.inclinacao_olhar", 15.0))
        # eixos da câmera: x = direita do operador (−y), y = para cima, inclinado
        y = np.array([np.sin(a), 0.0, np.cos(a)])
        linhas = [f'<camera name="cabine" pos="{_f(olho)}" xyaxes="0 -1 0 {_f(y)}" fovy="80"/>']
        if f.existe("geometria.colisao.cabine.centro"):
            c = np.asarray(f["geometria.colisao.cabine.centro"], float)
            h = np.asarray(f["geometria.colisao.cabine.meia"], float)
            est = 'group="1" rgba="0.12 0.12 0.12 1"'
            x0, x1, y0, y1, z0, z1 = c[0]-h[0], c[0]+h[0], c[1]-h[1], c[1]+h[1], c[2]-h[2], c[2]+h[2]
            zp = z0 + 0.95                                   # peitoril do vidro dianteiro
            for xx in (x0, x1):
                for yy in (y0, y1):
                    linhas.append(f'<geom type="capsule" fromto="{xx:.3f} {yy:.3f} {zp:.3f} {xx:.3f} {yy:.3f} {z1:.3f}" size="0.035" {est}/>')
            for p, q in (((x0, y0, z1), (x1, y0, z1)), ((x0, y1, z1), (x1, y1, z1)),
                         ((x1, y0, z1), (x1, y1, z1)), ((x1, y0, zp), (x1, y1, zp))):
                linhas.append(f'<geom type="capsule" fromto="{_f(np.array(p))} {_f(np.array(q))}" size="0.035" {est}/>')
            # painel de instrumentos à direita (console), abaixo do peitoril
            linhas.append(f'<geom type="box" size="0.18 0.10 0.04" pos="{x1-0.45:.3f} {y0+0.12:.3f} {zp-0.05:.3f}" '
                          f'euler="0 -25 0" {est}/>')
        return linhas

    # ---------- colisão ----------
    def formas_colisao(self):
        """{nome: (corpo, texto do <geom>)} no referencial do corpo (pose de referência)."""
        f, g = self.f, self.g
        saida = {}
        if not f.existe("geometria.colisao"):
            return saida
        estilo = 'contype="0" conaffinity="0" group="3" rgba="0.9 0.2 0.2 0.35"'
        for nome, s in f["geometria.colisao"].items():
            if not isinstance(s, dict) or "tipo" not in s:
                continue
            pre = f"geometria.colisao.{nome}"
            corpo = s["corpo"]
            origem = np.zeros(3) if corpo in ("giro", "chassi") else _xyz(g.pinos[g.corpos[corpo]["pivo"]])
            if s["tipo"] == "capsula":
                a, b = (_xyz(g.pinos[s[k]]) - origem for k in ("de", "para"))
                geom = f'<geom name="col_{nome}" type="capsule" fromto="{_f(a)} {_f(b)}" size="{f[pre + ".raio"]:.4g}" {estilo}/>'
            elif s["tipo"] == "caixa":
                geom = (f'<geom name="col_{nome}" type="box" pos="{_f(np.asarray(f[pre + ".centro"]) - origem)}" '
                        f'size="{_f(f[pre + ".meia"])}" {estilo}/>')
            elif s["tipo"] == "caixa_eixo":
                pa, pb = (_xyz(g.pinos[k]) for k in s["eixo"])
                ax = (pb - pa)/np.linalg.norm(pb - pa)
                nz = np.array([-ax[2], 0.0, ax[0]])
                dv = f[pre + ".desvio"]
                c = (pa + pb)/2 + dv[0]*ax + dv[1]*np.array([0, 1.0, 0]) + dv[2]*nz - origem
                ang = -np.rad2deg(np.arctan2(ax[2], ax[0]))
                geom = (f'<geom name="col_{nome}" type="box" pos="{_f(c)}" euler="0 {ang:.5g} 0" '
                        f'size="{_f(f[pre + ".meia"])}" {estilo}/>')
            else:
                raise ValueError(f"{pre}: tipo '{s['tipo']}' desconhecido")
            saida[nome] = (corpo, geom)
        return saida

    def pares_contato(self):
        f = self.f
        if not f.existe("protecao.interferencias.pares"):
            return []
        nomes = set(self.formas_colisao()) | {"rasto_e", "rasto_d", "esteira_e", "esteira_d"}
        linhas = []
        for a, b in f["protecao.interferencias.pares"]:
            for x in (a, b):
                if x not in nomes:
                    raise ValueError(f"protecao.interferencias.pares: forma '{x}' não existe em geometria.colisao")
            ga = a if a.startswith(("rasto", "esteira")) else f"col_{a}"
            gb = b if b.startswith(("rasto", "esteira")) else f"col_{b}"
            linhas.append(f'    <pair name="{a}__{b}" geom1="{ga}" geom2="{gb}" condim="3" '
                          f'friction="0.3 0.3 0.005 0.0001 0.0001" solref="0.004 1"/>')
        return linhas

    # ---------- XML ----------
    def xml(self, kv=None, hidraulica="servo"):
        """hidraulica="servo": atuadores de posição (k e kv da linearização);
        "pressao": atuadores de força, comandados por escavadeira/hidraulica.py."""
        f, g = self.f, self.g
        mr = "geometria.material_rodante"
        bitola, sapata = f[f"{mr}.bitola"], f[f"{mr}.largura_sapata"]
        Lc, Le, he = f[f"{mr}.comprimento_contato"], f[f"{mr}.comprimento_esteira"], f[f"{mr}.altura_esteira"]
        es = "geometria.estrutura_superior"
        larg, rtras = f[f"{es}.largura"], f[f"{es}.raio_giro_traseiro"]
        hcab, hcp = f[f"{es}.altura_cabine"], f[f"{es}.altura_livre_contrapeso"]
        hg = self.hg
        kv = kv or {}
        self._malhas = []
        atr = "hidraulica.atrito_cilindros"
        visc, coul = f[f"{atr}.viscoso"], f[f"{atr}.coulomb"]

        # sites: primeiro corpo que lista o pino fica com o nome do pino
        sites, usados = {c: [] for c in ["giro", *g.ordem]}, set()
        for p, dono in g.dono.items():
            if dono == "giro" and any(cc["pivo"] == p for cc in g.corpos.values()):
                continue
            sites[dono].append((p, p))
            usados.add(p)
        for c in g.ordem:
            for p in g.corpos[c].get("pinos", []):
                if g.dono[p] != c:
                    sites[c].append((f"{p}_{c}", p))
        site_de = {p: p for p in usados}

        filhos = {c: [k for k in g.ordem if g.corpos[k]["pai"] == c] for c in ["giro", *g.ordem]}
        formas = self.formas_colisao()
        geoms_giro = [geom for corpo_f, geom in formas.values() if corpo_f == "giro"]
        geoms_chassi = [geom for corpo_f, geom in formas.values() if corpo_f == "chassi"]

        def corpo_xml(c, pai_origem, nivel):
            ind = "  "*nivel
            piv = _xyz(g.pinos[g.corpos[c]["pivo"]])
            linhas = [f'{ind}<body name="{c}" pos="{_f(piv - pai_origem)}">',
                      f'{ind}  <joint name="{c}" type="hinge" axis="0 -1 0"/>',
                      f'{ind}  {self.inercial(c, piv)}']
            r = RAIO_VISUAL.get(c, 0.06)
            com_casca = c == g.ponta_corpo and self.f.existe("geometria.cacamba_casca")
            if c in CHAPA_VISUAL:
                ro, larg = CHAPA_VISUAL[c]
                qs = [np.zeros(3)] + [_xyz(g.pinos[p]) - piv for _, p in sites[c]]
                ang = np.linspace(0, 2*np.pi, 16, endpoint=False)
                vert = [(q[0] + ro*np.cos(a), y, q[2] + ro*np.sin(a))
                        for q in qs for a in ang for y in (-larg/2, larg/2)]
                self._malhas.append(f'<mesh name="chapa_{c}" vertex="{" ".join(f"{v:.4f}" for p in vert for v in p)}"/>')
                linhas.append(f'{ind}  <geom name="chapa_{c}" type="mesh" mesh="chapa_{c}"/>')
            for nome_site, p in sites[c]:
                q = _xyz(g.pinos[p]) - piv
                if not (com_casca and p == g.ponta_pino) and c not in CHAPA_VISUAL:
                    linhas.append(f'{ind}  <geom type="capsule" fromto="0 0 0 {_f(q)}" size="{r:.3g}"/>')
                linhas.append(f'{ind}  <site name="{nome_site}" pos="{_f(q)}"/>')
            for corpo_f, geom in formas.values():
                if corpo_f == c:
                    linhas.append(f"{ind}  {geom}")
            if c == g.ponta_corpo:
                ps = [_xyz(g.pinos[p]) - piv for _, p in sites[c]]
                for a, b in zip(ps, ps[1:]) if not com_casca else ():
                    linhas.append(f'{ind}  <geom type="capsule" fromto="{_f(a)} {_f(b)}" size="{r:.3g}"/>')
                d = _xyz(g.pinos[g.ponta_pino]) - piv
                M, cm, _ = _compor(self._componentes(c))
                malhas, casca = self.casca_cacamba(piv)
                if casca:
                    self._malhas += malhas
                    linhas += [f"{ind}  {x}" for x in casca]
                else:
                    linhas.append(f'{ind}  <geom type="box" size="{np.linalg.norm(d)/2:.3g} 0.5 0.03" '
                                  f'pos="{_f(cm - piv)}" euler="0 {-np.rad2deg(np.arctan2(d[2], d[0])):.4g} 0"/>')
                linhas.append(f'{ind}  <body name="carga" pos="{_f(cm - piv)}">')
                linhas.append(f'{ind}    <inertial pos="0 0 0" mass="0.001" diaginertia="0.001 0.001 0.001"/>')
                linhas.append(f'{ind}  </body>')
            for k in filhos[c]:
                linhas += corpo_xml(k, piv, nivel + 1)
            linhas.append(f"{ind}</body>")
            return linhas

        giro_inercial = self.inercial("giro", np.zeros(3))
        implemento = []
        for k in filhos["giro"]:
            implemento += corpo_xml(k, np.zeros(3), 4)

        x0, x1 = -(rtras - 0.6), 1.3                    # estrutura (visual)
        z_cp0 = hcp - hg
        tendoes, atuadores, sensores, desenhos = [], [], [], []
        for nome, c in g.cilindros.items():
            L0, L1 = c["L_min"], c["L_min"] + c["curso"]
            tendoes.append(f'    <spatial name="cil_{nome}" range="{L0:.6g} {L1:.6g}" solreflimit="0.005 1" '
                           f'damping="{c["n"]*visc:.6g}" frictionloss="{c["n"]*coul:.6g}">'
                           f'<site site="{site_de[c["base"]]}"/><site site="{site_de[c["haste"]]}"/></spatial>')
            # desenho (sim.desenhar_cilindros): diâmetros, comprimentos e afastamento do par
            dc, dh = f[f"geometria.cilindros.{nome}.diametro"], f[f"geometria.cilindros.{nome}.diametro_haste"]
            afast = (CHAPA_VISUAL["lanca"][1]/2 + dc/2 + 0.03) if c["n"] > 1 else 0.0   # par ao lado da lança
            desenhos.append(f'    <numeric name="cil_{nome}_desenho" data="{dc:.4g} {dh:.4g} {L0:.5g} {c["curso"]:.5g} '
                            f'{c["n"]} {afast:.4g} {FOLGA_CILINDRO}"/>')
            p = f[f"hidraulica.funcoes.{nome}.pressao_alivio"]
            fmax, fmin = p*c["A_cab"]*c["n"], -p*c["A_haste"]*c["n"]
            if hidraulica == "pressao":
                atuadores.append(f'    <motor name="{nome}" tendon="cil_{nome}" gear="1" '
                                 f'ctrlrange="{fmin:.6g} {fmax:.6g}" forcerange="{fmin:.6g} {fmax:.6g}"/>')
            else:
                atuadores.append(f'    <position name="{nome}" tendon="cil_{nome}" kp="{self.rigidez_cilindro(nome):.6g}" '
                                 f'kv="{kv.get(nome, 0.0):.6g}" forcerange="{fmin:.6g} {fmax:.6g}"/>')
            sensores += [f'    <actuatorfrc name="F_{nome}" actuator="{nome}"/>',
                         f'    <tendonpos name="curso_{nome}" tendon="cil_{nome}"/>']
        tg = f["hidraulica.funcoes.giro.torque_max"]
        if hidraulica == "pressao":
            atuadores.insert(0, f'    <motor name="giro" joint="giro" gear="1" '
                                f'ctrlrange="{-tg:.6g} {tg:.6g}" forcerange="{-tg:.6g} {tg:.6g}"/>')
        else:
            atuadores.insert(0, f'    <position name="giro" joint="giro" kp="{self.rigidez_giro():.6g}" '
                                f'kv="{kv.get("giro", 0.0):.6g}" forcerange="{-tg:.6g} {tg:.6g}"/>')
        conexoes = []
        for fc in g.fechamentos:
            a = fc["corpo_a"]
            anc = _xyz(g.pinos[fc["pino"]]) - _xyz(g.pinos[g.corpos[a]["pivo"]])
            conexoes.append(f'    <connect name="fecha_{a}_{fc["corpo_b"]}" body1="{a}" body2="{fc["corpo_b"]}" anchor="{_f(anc)}" solref="0.004 1" solimp="0.99 0.999 0.001"/>')
        m = f.dados.get("maquina", {})
        vmax = self.velocidades_max()

        return f"""<!-- Gerado por escavadeira/mjcf.py a partir da ficha '{f.id}' ({m.get('fabricante', '')} {m.get('modelo', '')}).
     Não edite: altere a ficha em modelos/fichas/ e gere de novo. -->
<mujoco model="{f.id}">
  <compiler angle="degree" autolimits="true"/>
  <option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="10"/>
  <visual><global offwidth="1280" offheight="720"/><quality shadowsize="4096"/></visual>
  <custom>
    <numeric name="altura_chassi" data="0.005"/>
    <numeric name="vmax" data="{_f(vmax)}"/>
    <numeric name="hidraulica_pressao" data="{1 if hidraulica == "pressao" else 0}"/>
{chr(10).join(desenhos)}
  </custom>
  <default>
    <geom contype="0" conaffinity="0" density="0" rgba="0.95 0.7 0.1 1"/>
    <default class="casca">
      <geom density="0" solref="0.004 1" solimp="0.95 0.99 0.001"/>
    </default>
    <default class="esteira">
      <geom contype="1" conaffinity="1" friction="0.7 0.01 0.001" rgba="0.15 0.15 0.15 1"/>
    </default>
    <site size="0.05" rgba="0.8 0.1 0.1 1"/>
    <tendon width="0.06" rgba="0.6 0.6 0.65 1"/>
  </default>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.45 0.38 0.28" rgb2="0.5 0.43 0.32" width="512" height="512"/>
    <material name="solo" texture="grid" texrepeat="8 8"/>
{chr(10).join("    " + x for x in self._malhas)}
    <texture name="ceu" type="skybox" builtin="gradient" rgb1="0.55 0.7 0.9" rgb2="0.9 0.93 0.97" width="256" height="256"/>
  </asset>
  <worldbody>
    <light pos="5 -5 12" dir="-0.3 0.3 -1" directional="true" castshadow="true"/>
    <geom name="solo" type="plane" size="40 40 0.1" material="solo" contype="1" conaffinity="5" friction="0.7 0.01 0.001"/>
    <body name="chassi" pos="0 0 0.005">
      <freejoint name="base"/>
      {self.inercial("chassi", np.zeros(3))}
      <geom class="esteira" name="esteira_e" type="box" size="{Lc/2:.4g} {sapata/2:.4g} {he/2:.4g}" pos="0 {bitola/2:.4g} {he/2:.4g}"/>
      <geom class="esteira" name="esteira_d" type="box" size="{Lc/2:.4g} {sapata/2:.4g} {he/2:.4g}" pos="0 {-bitola/2:.4g} {he/2:.4g}"/>
      <geom name="rasto_e" type="box" size="{Le/2:.4g} {sapata/2:.4g} {he/2*0.8:.4g}" pos="0 {bitola/2:.4g} {he/2:.4g}" rgba="0.2 0.2 0.2 1"/>
      <geom name="rasto_d" type="box" size="{Le/2:.4g} {sapata/2:.4g} {he/2*0.8:.4g}" pos="0 {-bitola/2:.4g} {he/2:.4g}" rgba="0.2 0.2 0.2 1"/>
{chr(10).join("      " + x for x in geoms_chassi)}
      <geom type="box" size="1.0 {bitola/2 - sapata/2:.4g} 0.2" pos="0 0 {he/2:.4g}" rgba="0.3 0.3 0.3 1"/>
      <body name="giro" pos="0 0 {hg:.6g}">
        <joint name="giro" type="hinge" axis="0 0 1" damping="{f['hidraulica.atrito_giro.viscoso']:.6g}" frictionloss="{f['hidraulica.atrito_giro.coulomb']:.6g}"/>
        {giro_inercial}
{chr(10).join("        " + x for x in self.plataforma(x0, x1, larg))}
        <geom type="box" size="0.3 {larg/2:.4g} {(1.3 - z_cp0)/2:.4g}" pos="{-(rtras - 0.3):.4g} 0 {(1.3 + z_cp0)/2:.4g}" rgba="0.3 0.3 0.3 1"/>
        <geom name="vidro_cabine" type="box" size="0.5 0.45 {(hcab - hg - 1.0)/2:.4g}" pos="0.75 0.75 {1.0 + (hcab - hg - 1.0)/2:.4g}" rgba="0.2 0.3 0.4 0.6" group="2"/>
{chr(10).join("        " + x for x in self.cabine_interna())}
{chr(10).join(f'        <site name="{n}" pos="{_f(_xyz(g.pinos[p]))}"/>' for n, p in sites["giro"])}
{chr(10).join("        " + x for x in geoms_giro)}
{chr(10).join(implemento)}
      </body>
    </body>
  </worldbody>
  <contact>
{chr(10).join(self.pares_contato())}
  </contact>
  <equality>
{chr(10).join(conexoes)}
  </equality>
  <tendon>
{chr(10).join(tendoes)}
  </tendon>
  <actuator>
{chr(10).join(atuadores)}
  </actuator>
  <sensor>
    <framequat name="atitude_chassi" objtype="body" objname="chassi"/>
    <framepos name="pos_dente" objtype="site" objname="dente"/>
{chr(10).join(sensores)}
  </sensor>
</mujoco>
"""

    # ---------- massa efetiva e amortecimento ----------
    def massas_efetivas(self, m, d, travar_outros=False):
        """Massa (ou inércia) efetiva vista por cada atuador na pose atual, com o chassi
        parado e as restrições de fechamento respeitadas: 1/m_ef = J·P·Jᵀ, onde P é a
        inversa de M projetada nas restrições.

        travar_outros=False: as outras juntas ficam livres (limite inferior; é o que
        dá o kv do servo). True: os outros atuadores ficam travados, como quando as
        suas câmaras estão fechadas; é a massa que a mola de óleo de um cilindro
        sente com os outros parados (Notebook 3, §4)."""
        import mujoco
        m.opt.jacobian = mujoco.mjtJacobian.mjJAC_DENSE
        mujoco.mj_forward(m, d)
        nv = m.nv
        M = np.zeros((nv, nv))
        mujoco.mj_fullM(m, d, M)
        sel = np.arange(6, nv)                       # chassi parado
        Minv0 = np.linalg.inv(M[np.ix_(sel, sel)])
        eq = d.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY
        G0 = _denso_efc(m, d)[eq][:, sel] if d.nefc else np.zeros((0, len(sel)))
        TJ = np.zeros((m.ntendon, nv))
        if m.ntendon:
            mujoco.mju_sparse2dense(TJ, d.ten_J, m.ten_J_rownnz, m.ten_J_rowadr, m.ten_J_colind)
        Ja = np.zeros((m.nu, nv))
        for i in range(m.nu):
            if m.actuator_trntype[i] == mujoco.mjtTrn.mjTRN_JOINT:
                Ja[i, m.jnt_dofadr[m.actuator_trnid[i, 0]]] = 1.0
            else:
                Ja[i] = TJ[m.actuator_trnid[i, 0]]

        def projetada(G):
            if not len(G):
                return Minv0
            A = G @ Minv0 @ G.T
            # rcond: linhas quase nulas (a componente fora do plano do fechamento,
            # com o resíduo numérico de µm da restrição) não podem travar o giro
            return Minv0 - Minv0 @ G.T @ np.linalg.pinv(A, rcond=1e-9, hermitian=True) @ G @ Minv0

        P = projetada(G0)
        saida = {}
        for i in range(m.nu):
            if travar_outros:
                outros = [k for k in range(m.nu) if k != i]
                P = projetada(np.vstack([G0, Ja[outros][:, sel]]))
            saida[m.actuator(i).name] = 1.0/float(Ja[i, sel] @ P @ Ja[i, sel])
        return saida


def _denso_efc(m, d):
    """Jacobiana das restrições em forma densa (o MuJoCo 4 pode guardá-la esparsa)."""
    import mujoco
    if d.efc_J.size == d.nefc*m.nv:
        return d.efc_J.reshape(d.nefc, m.nv).copy()
    J = np.zeros((d.nefc, m.nv))
    mujoco.mju_sparse2dense(J, d.efc_J, d.efc_J_rownnz, d.efc_J_rowadr, d.efc_J_colind)
    return J


def gerar_mjcf(ficha, hidraulica="servo"):
    """Texto MJCF da ficha. hidraulica="servo": kv calculado pela massa efetiva na
    pose de referência; "pressao": atuadores de força para escavadeira/hidraulica.py."""
    import mujoco
    from .ficha import carregar_ficha
    ficha = carregar_ficha(ficha)
    ger = GeradorMJCF(ficha)
    if hidraulica == "pressao":
        return ger.xml(hidraulica="pressao")
    m = mujoco.MjModel.from_xml_string(ger.xml())
    d = mujoco.MjData(m)
    mef = ger.massas_efetivas(m, d)
    kv = {}
    for i in range(m.nu):
        nome = m.actuator(i).name
        zeta = ficha[f"hidraulica.funcoes.{nome}.amortecimento_relativo"]
        kv[nome] = 2*zeta*np.sqrt(m.actuator_gainprm[i, 0]*mef[nome])
    return ger.xml(kv)
