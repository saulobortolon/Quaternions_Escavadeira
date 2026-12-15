"""
Mede a geometria da EC200D nos desenhos vetoriais do prospecto. É a fonte
"desenho_prospecto" da ficha volvo_ec200d.json.

O desenho das faixas de trabalho (pág. 12) está em escala sobre uma grade de
1 m: o alcance máximo medido nele dá 9,857 m (prospecto: 9,84–9,88 m). Os
furos dos pinos são círculos do PDF, e o centro de cada um sai exato. O desenho
mostra a lança em duas poses e o braço em três; as distâncias entre pinos do
mesmo corpo se repetem de uma pose para outra (a lança, ao milímetro), o que
confirma a identificação dos pinos.

  * pé da lança: escondido atrás da cabine; é o centro da rotação que leva a
    lança de uma pose à outra.
  * base do cilindro da lança: também escondida; é o ponto mais próximo dos
    eixos da haste do cilindro em três poses (duas da pág. 12 e a de transporte
    da pág. 11), com o curso do prospecto (1,235 m) entre as poses extremas.
    A ficha usa esse ponto baixado 11 cm (ajuste aos pontos hidráulicos da
    tabela de elevação, ferramentas/ajusta_geometria.py etapa E, com a haste
    fixa), e por isso o relatório difere dela nesse pino e no recolhido.
  * vista de transporte (pág. 11): conferência independente do pé da lança.

O que o desenho não fixa sai das poses desenhadas: os comprimentos recolhidos
dos cilindros da lança e do braço (a lança baixada da pose de profundidade
máxima e o braço estendido da pose de alcance máximo são fins de curso). O
quadrilátero da caçamba tem elos curtos (1 pt do desenho vale 57 mm, e a biela
desenhada varia de 0,50 a 0,57 m entre as poses): ele é retocado em até 6 cm
para dar o giro de 175° e a força ISO 6015 de 126 kN (veja _quadrilatero). A
caçamba (pinos e casca) é a da ficha.

Os desenhos isolados da lança e do braço (pág. 11) não são usados: são
ilustrativos (o ressalto da lança fica ~0,2 m fora do lugar).

Precisa de pdfplumber e scipy (não são dependências dos notebooks) e do PDF do
fabricante, que não é redistribuído neste repositório:
    python ferramentas/mede_prospecto.py PROSPECTO_EC200D.pdf
"""
import json
import pathlib
import sys

import numpy as np
from scipy.optimize import least_squares

RAIZ = pathlib.Path(__file__).resolve().parent.parent
H_GIRO = 1.00                       # altura do plano do rolamento de giro (estimativa da ficha)
POSE_REF = dict(lanca=15, braco=-95, cacamba=-215)   # ângulos absolutos da pose de referência da ficha [°]
CURSO = dict(lanca=1.235, braco=1.540, cacamba=1.065)
GIRO_CACAMBA = 175                  # ângulo de rotação da caçamba [°] (prospecto)
FORCA_CACAMBA = 126e3               # força de escavação ISO 6015 da caçamba [N] (prospecto)
P_ALIVIO = 32.4e6                   # pressão de alívio [Pa] (prospecto)
DIAMETRO_CACAMBA = 0.115            # diâmetro do cilindro da caçamba [m] (prospecto)
RAIO_CACAMBA = 1.468                # raio da caçamba na norma ISO 6015 [m] (prospecto)
TRANSMISSAO_MIN = 25                # ângulo de transmissão mínimo no quadrilátero [°] (longe do ponto morto)

# Pág. 12: grade de 1 m, eixo de giro na borda direita da grade, solo na linha grossa.
P12 = dict(pagina=11, m=17.5536, x0=385.55, y0=328.57)
# Pág. 11, vista lateral: escala pelas cotas G (3370 mm) e H (4170 mm); solo = topo da linha grossa.
P11 = dict(pagina=10, m=1/0.03530, x0=262.00, y0=209.59)

# Centros aproximados [pt] dos furos (identificados à mão sobre a página renderizada).
# Lança: S = pose de alcance/altura máxima (lança em cima), I = profundidade máxima (embaixo).
# Braço: U1 = braço estendido (alto), U2 = braço recolhido (alto), L1 = braço recolhido (embaixo).
PINOS12 = {
    "S_ponta": (334.08, 211.93), "S_ressalto": (380.57, 255.28), "S_olhal": (375.64, 239.22),
    "I_ponta": (315.47, 369.23), "I_ressalto": (345.55, 313.23), "I_olhal": (331.27, 322.08),
    "U1_pino": (290.20, 186.60), "U1_base_cac": (334.94, 199.01), "U1_calcanhar": (349.90, 213.99),
    "U1_balancim": (297.10, 189.99), "U1_art": (307.24, 186.60), "U1_biela_cac": (298.34, 184.68),
    "U2_pino": (339.25, 262.33), "U2_base_cac": (323.11, 218.80), "U2_calcanhar": (326.48, 197.91),
    "U2_balancim": (337.90, 254.77), "U2_art": (335.80, 265.21), "U2_biela_cac": (345.44, 267.96),
    "L1_pino": (362.55, 350.49), "L1_base_cac": (325.08, 377.91), "L1_calcanhar": (304.06, 380.37),
    "L1_balancim": (355.61, 353.81), "L1_art": (358.02, 364.22), "L1_biela_cac": (364.69, 358.58),
}
PIVO_BRACO = dict(U1="S_ponta", U2="S_ponta", L1="I_ponta")
OLHAL = dict(U1="S_olhal", U2="S_olhal", L1="I_olhal")
# Eixos da haste do cilindro da lança: dois pontos [pt] sobre a linha de centro.
HASTE12 = dict(S=((380.48, 256.50), (379.05, 277.30)), I=((346.77, 312.90), (357.25, 310.20)))
PINOS11 = {"ponta": (99.86, 172.05), "ressalto": (195.86, 136.05)}
HASTE11 = ((197.46, 137.30), (211.24, 148.04))


def _circulos(pagina):
    out = []
    for c in pagina.curves:
        w, h = c["x1"] - c["x0"], c["bottom"] - c["top"]
        if 0.8 < w < 6 and abs(w - h) < 0.2 and len(c["pts"]) >= 5:
            out.append(((c["x0"] + c["x1"])/2, (c["top"] + c["bottom"])/2))
    return np.array(out)


def _centros(pagina, aprox, tol=0.5):
    cs = _circulos(pagina)
    res = {}
    for k, xy in aprox.items():
        dd = np.linalg.norm(cs - xy, axis=1)
        if dd.min() > tol:
            raise ValueError(f"{k}: nenhum círculo a menos de {tol} pt de {xy} (outro PDF?)")
        res[k] = cs[dd.argmin()]
    return res


def _metros(esc, xy):
    """[pt] -> [m]: x para a frente do eixo de giro (a máquina olha para a esquerda), z acima do solo."""
    return np.array([(esc["x0"] - xy[0])/esc["m"], (esc["y0"] - xy[1])/esc["m"]])


def _quadro(o, a):
    u = (a - o)/np.linalg.norm(a - o)
    return u, np.array([-u[1], u[0]])            # normal anti-horária (lado de cima da lança)


def _local(o, a, q, sinal=1):
    u, n = _quadro(o, a)
    return np.array([np.dot(q - o, u), sinal*np.dot(q - o, n)])


def _rot(a):
    return np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])


def _pe_por_rotacao(a1, a2, b1, b2):
    """Centro da rotação que leva a1 -> a2 e b1 -> b2 (bissetrizes perpendiculares)."""
    def bis(p, q):
        t = q - p
        return (p + q)/2, np.array([-t[1], t[0]])
    m1, n1 = bis(a1, a2)
    m2, n2 = bis(b1, b2)
    s = np.linalg.solve(np.c_[n1, -n2], m2 - m1)
    return m1 + s[0]*n1


def medir(pdf):
    import pdfplumber
    with pdfplumber.open(pdf) as doc:
        p12 = {k: _metros(P12, v) for k, v in _centros(doc.pages[P12["pagina"]], PINOS12).items()}
        p11 = {k: _metros(P11, v) for k, v in _centros(doc.pages[P11["pagina"]], PINOS11).items()}
    M = {}
    # ---- lança
    pe = _pe_por_rotacao(p12["S_ponta"], p12["I_ponta"], p12["S_ressalto"], p12["I_ressalto"])
    M["pe_lanca"] = pe
    L1 = np.linalg.norm(p12["S_ponta"] - pe)
    M["lanca"] = {"ponta_lanca": np.array([L1, 0.0])}
    for k, pin in (("ressalto", "cil_lanca_haste"), ("olhal", "cil_braco_base")):
        s, i = (_local(pe, p12[f"{x}_ponta"], p12[f"{x}_{k}"]) for x in "SI")
        M["lanca"][pin] = (s + i)/2
        M.setdefault("dispersao", {})[pin] = float(np.linalg.norm(s - i))
    M["angulos_lanca"] = {x: float(np.degrees(np.arctan2(*(p12[f"{x}_ponta"] - pe)[::-1]))) for x in "SI"}
    # conferência: vista de transporte (pág. 11)
    A, B = M["lanca"]["ponta_lanca"], M["lanca"]["cil_lanca_haste"]
    v, w = p11["ponta"] - p11["ressalto"], A - B
    R = _rot(np.arctan2(v[1], v[0]) - np.arctan2(w[1], w[0]))
    M["pe_lanca_transporte"] = p11["ponta"] - R @ A
    M["transporte_ressalto"], M["transporte_lanca"] = p11["ressalto"], np.degrees(np.arctan2(*(R @ A)[::-1]))
    # eixos da haste do cilindro da lança
    eixos = [(p12[f"{x}_ressalto"], _metros(P12, b) - _metros(P12, a)) for x, (a, b) in HASTE12.items()]
    eixos.append((p11["ressalto"], _metros(P11, HASTE11[1]) - _metros(P11, HASTE11[0])))
    M["eixos_cil_lanca"] = [(a, u/np.linalg.norm(u)) for a, u in eixos]
    # ---- braço (três poses)
    poses = {}
    for x in ("U1", "U2", "L1"):
        o, a = p12[PIVO_BRACO[x]], p12[f"{x}_pino"]
        sinal = 1 if np.dot(p12[f"{x}_base_cac"] - o, _quadro(o, a)[1]) > 0 else -1
        loc = {k: _local(o, a, p12[f"{x}_{k}"], sinal) for k in ("pino", "base_cac", "calcanhar", "balancim", "art", "biela_cac")}
        loc["L_cil_braco"] = np.linalg.norm(p12[OLHAL[x]] - p12[f"{x}_calcanhar"])
        loc["L_cil_cacamba"] = np.linalg.norm(p12[f"{x}_base_cac"] - p12[f"{x}_art"])
        loc["balancim_len"] = np.linalg.norm(p12[f"{x}_balancim"] - p12[f"{x}_art"])
        loc["biela_len"] = np.linalg.norm(p12[f"{x}_art"] - p12[f"{x}_biela_cac"])
        loc["pino_biela"] = np.linalg.norm(p12[f"{x}_pino"] - p12[f"{x}_biela_cac"])
        poses[x] = loc
    M["poses_braco"] = poses
    med = lambda k: np.mean([poses[x][k] for x in poses], axis=0)
    M["braco"] = {"pino_cacamba": np.array([med("pino")[0], 0.0]), "cil_braco_haste": med("calcanhar"),
                  "cil_cacamba_base": med("base_cac"), "pivo_balancim": med("balancim")}
    M["balancim"] = float(med("balancim_len"))
    M["biela_desenho"] = [float(poses[x]["biela_len"]) for x in poses]
    return M


def _base_cil_lanca(M):
    """Base do cilindro da lança: perto dos três eixos da haste, com o curso do prospecto
    entre as poses extremas da pág. 12 (lança em cima e embaixo)."""
    pe, L = M["pe_lanca"], M["lanca"]
    hs = [pe + _rot(np.radians(M["angulos_lanca"][x])) @ L["cil_lanca_haste"] for x in "SI"]
    A = sum(np.eye(2) - np.outer(u, u) for _, u in M["eixos_cil_lanca"])
    b = sum((np.eye(2) - np.outer(u, u)) @ a for a, u in M["eixos_cil_lanca"])
    x0 = np.linalg.solve(A, b)

    def res(x):
        dist = [abs((x - a)[0]*u[1] - (x - a)[1]*u[0])/0.05 for a, u in M["eixos_cil_lanca"]]
        return np.r_[dist, (np.linalg.norm(x - hs[0]) - np.linalg.norm(x - hs[1]) - CURSO["lanca"])/0.005]
    x = least_squares(res, x0).x
    return x0, x, np.linalg.norm(x - hs[1]), [abs((x - a)[0]*u[1] - (x - a)[1]*u[0]) for a, u in M["eixos_cil_lanca"]]


def _ficha():
    return json.loads((RAIZ / "modelos" / "fichas" / "volvo_ec200d.json").read_text())


def _quadrilatero(M, P, velhos, a2, a3):
    """Quadrilátero da caçamba (braço - balancim - biela - caçamba).

    Os elos são curtos: 1 pt da pág. 12 vale 57 mm, e a biela desenhada varia de 0,50 a
    0,57 m entre as poses. Com as medidas exatas, a força ISO 6015 da caçamba não passa de
    ~116 kN (prospecto: 126). Por isso a base do cilindro, o pivô e o comprimento do
    balancim, a biela e o recolhido do cilindro são ajustados ao giro de 175° e aos 126 kN,
    presos ao desenho com desvio padrão de 3 cm (a caçamba, pinos e casca, é a da ficha)."""
    from scipy.optimize import minimize
    O = P["pino_cacamba"]
    rot = _rot(a2)
    lq = np.linalg.norm(velhos["pino_biela_cacamba"] - velhos["pino_cacamba"])
    psi = (np.arctan2(*(velhos["pino_biela_cacamba"] - velhos["pino_cacamba"])[::-1])
           - np.arctan2(*(velhos["dente"] - velhos["pino_cacamba"])[::-1]))
    ths = a3 + np.radians(np.linspace(-200, 200, 2401))
    i0 = 1200
    Q = O[:, None] + lq*np.array([np.cos(ths + psi), np.sin(ths + psi)])
    bd = M["biela_desenho"]
    Ld = [M["poses_braco"][x]["L_cil_cacamba"] for x in M["poses_braco"]]
    x0 = np.r_[M["braco"]["cil_cacamba_base"], M["braco"]["pivo_balancim"], M["balancim"], np.mean(bd), min(Ld)]
    sig = np.r_[0.03, 0.03, 0.03, 0.03, 0.03, np.std(bd) + 0.03, 0.05]

    def calcula(x):
        B = P["ponta_lanca"] + rot @ x[:2]
        R = P["ponta_lanca"] + rot @ x[2:4]
        lr, lh, Lmin = x[4:]
        d = Q - R[:, None]
        D = np.linalg.norm(d, axis=0)
        a = (lr**2 - lh**2 + D**2)/(2*D)
        h2 = lr**2 - a**2
        e = d/D
        J = R[:, None] + a*e + np.sqrt(np.maximum(h2, 0))*np.array([-e[1], e[0]])   # ramo do desenho: para fora
        L = np.where(h2 >= 0, np.linalg.norm(J - B[:, None], axis=0), np.nan)

        def angulo(v1, v2):                      # ângulo de transmissão (0 = ponto morto)
            c = np.abs((v1*v2).sum(0))/np.linalg.norm(v1, axis=0)/np.linalg.norm(v2, axis=0)
            return np.degrees(np.arccos(np.clip(c, 0, 1)))
        trans = np.minimum(angulo(Q - J, Q - O[:, None]), angulo(J - B[:, None], J - R[:, None]))
        ok = (trans >= TRANSMISSAO_MIN) & (L >= Lmin) & (L <= Lmin + CURSO["cacamba"])
        if not ok[i0]:
            return None
        lo = hi = i0
        while lo > 0 and ok[lo - 1]:
            lo -= 1
        while hi < len(ths) - 1 and ok[hi + 1]:
            hi += 1
        dL = np.abs(np.gradient(L[lo:hi + 1], ths[lo:hi + 1]))
        forca = P_ALIVIO*np.pi*DIAMETRO_CACAMBA**2/4*dL.max()/RAIO_CACAMBA
        return dict(giro=float(np.degrees(ths[hi] - ths[lo])), forca=float(forca), B=B, R=R, J=J[:, i0],
                    alavanca_fim=float(min(dL[0], dL[-1])))

    def custo(x):
        r = calcula(x)
        if r is None:
            return 1e6
        fora = sum(max(x[6] - l, 0, l - x[6] - CURSO["cacamba"])**2 for l in Ld)/0.03**2
        return ((r["giro"] - GIRO_CACAMBA)/1.0)**2 + ((r["forca"] - FORCA_CACAMBA)/1e3)**2 + fora \
            + (((x - x0)/sig)**2).sum()
    s = min((minimize(custo, x0 + np.random.default_rng(k).normal(0, 0.5, 7)*sig*(k > 0), method="Nelder-Mead",
                      options=dict(maxiter=4000, xatol=1e-4, fatol=1e-3)) for k in range(6)), key=lambda s: s.fun)
    x = s.x
    r, r0 = calcula(x), calcula(x0)
    return dict(pinos={"cil_cacamba_base": r["B"], "pivo_balancim": r["R"], "articulacao_biela": r["J"]},
                recolhido=float(x[6]), balancim=float(x[4]), biela=float(x[5]), giro=r["giro"], forca=r["forca"], alavanca_fim=r["alavanca_fim"],
                desvio=(x - x0)[:5], medido=r0)


def pinos(M):
    """Pinos no referencial do giro, na pose de referência da ficha, e cilindros."""
    f = _ficha()
    velhos = {k: np.array(v["valor"] if isinstance(v, dict) else v) for k, v in f["geometria"]["pinos"].items()}
    a1, a2, a3 = (np.radians(POSE_REF[c]) for c in ("lanca", "braco", "cacamba"))
    P = {"pe_lanca": M["pe_lanca"] - [0, H_GIRO]}
    for k, v in M["lanca"].items():
        P[k] = P["pe_lanca"] + _rot(a1) @ v
    for k, v in M["braco"].items():
        P[k] = P["ponta_lanca"] + _rot(a2) @ v
    # caçamba da ficha: mesma orientação absoluta, transladada para o novo pino
    desl = P["pino_cacamba"] - velhos["pino_cacamba"]
    for k in ("pino_biela_cacamba", "dente"):
        P[k] = velhos[k] + desl
    # base do cilindro da lança
    base_mq, base, L_rec_lanca, dist = _base_cil_lanca(M)
    P["cil_lanca_base"] = base - [0, H_GIRO]
    # quadrilátero da caçamba (veja _quadrilatero)
    q = _quadrilatero(M, P, velhos, a2, a3)
    P.update(q["pinos"])
    # cilindro do braço: recolhido na pose U1 (braço estendido)
    L_rec_braco = float(M["poses_braco"]["U1"]["L_cil_braco"])
    cil = dict(lanca=float(L_rec_lanca), braco=L_rec_braco, cacamba=q["recolhido"])
    extra = dict(base_mq=base_mq, dist=dist, desl=desl, quad=q,
                 L_desenho=[float(M["poses_braco"][x]["L_cil_cacamba"]) for x in M["poses_braco"]])
    return P, cil, extra, velhos


def _centroide_poligono(pts):
    pts = np.asarray(pts, float)
    x, y = pts[:, 0], pts[:, 1]
    x1, y1 = np.roll(x, -1), np.roll(y, -1)
    cr = x*y1 - x1*y
    A = cr.sum()/2
    return np.array([((x + x1)*cr).sum(), ((y + y1)*cr).sum()])/(6*A)


def massas(M, P, velhos):
    """CGs no referencial do giro, na pose de referência (estimativas, não medidas):
    lança = centroide da viga dobrada pé -> ressalto -> ponta; braço = centroide da chapa
    lateral (pivô, calcanhar, base do cilindro da caçamba, pino da caçamba); caçamba
    transladada com o pino; balancim e biela no meio dos pinos."""
    f = _ficha()
    mc = f["massas"]["corpos"]
    a1, a2 = np.radians(POSE_REF["lanca"]), np.radians(POSE_REF["braco"])
    L = M["lanca"]
    seg = [(np.zeros(2), L["cil_lanca_haste"]), (L["cil_lanca_haste"], L["ponta_lanca"])]
    comp = np.array([np.linalg.norm(b - a) for a, b in seg])
    cl = sum(c*(a + b)/2 for c, (a, b) in zip(comp, seg))/comp.sum()
    B = M["braco"]
    cb = _centroide_poligono([np.zeros(2), B["pino_cacamba"], B["cil_cacamba_base"], B["cil_braco_haste"]])
    cm = {"lanca": P["pe_lanca"] + _rot(a1) @ cl, "braco": P["ponta_lanca"] + _rot(a2) @ cb}
    cm["cacamba"] = np.array(mc["cacamba"]["cm"]) + (P["pino_cacamba"] - velhos["pino_cacamba"])
    cm["balancim"] = (P["pivo_balancim"] + P["articulacao_biela"])/2
    cm["biela"] = (P["articulacao_biela"] + P["pino_biela_cacamba"])/2
    return cm, dict(lanca=cl, braco=cb)


def relatorio(pdf):
    M = medir(pdf)
    f = _ficha()
    P, cil, extra, velhos = pinos(M)
    cm, local = massas(M, P, velhos)
    r = lambda v: np.round(np.asarray(v, float), 3).tolist()
    print("Pé da lança (x à frente do eixo de giro, z acima do solo)")
    print("  pág. 12 (rotação entre poses):", r(M["pe_lanca"]), "  pág. 11 (transporte):", r(M["pe_lanca_transporte"]))
    print("Lança (pé -> ponta, + para cima):", {k: r(v) for k, v in M["lanca"].items()})
    print("  diferença entre as duas poses [m]:", {k: round(v, 4) for k, v in M["dispersao"].items()})
    print("  ângulos desenhados [°]:", {k: round(v, 1) for k, v in M["angulos_lanca"].items()},
          " transporte:", round(float(M["transporte_lanca"]), 1))
    print("Braço (pivô -> pino da caçamba, + para o lado do cilindro da caçamba):", {k: r(v) for k, v in M["braco"].items()})
    for x, v in M["poses_braco"].items():
        print(f"  {x}: pino {r(v['pino'])}, base {r(v['base_cac'])}, calcanhar {r(v['calcanhar'])}, "
              f"balancim {r(v['balancim'])}; cil. braço {v['L_cil_braco']:.3f}, cil. caçamba {v['L_cil_cacamba']:.3f}")
    q = extra["quad"]
    m0 = q["medido"]
    print(f"Quadrilátero medido: balancim {M['balancim']:.3f} m, biela {r(M['biela_desenho'])} m"
          + (f"; giro {m0['giro']:.1f}°, força ISO 6015 {m0['forca']/1e3:.1f} kN" if m0 else ""))
    print(f"  ajustado: balancim {q['balancim']:.3f} m, biela {q['biela']:.3f} m, desvios base/pivô/balancim {r(q['desvio'])} m; "
          f"alavanca nos fins de curso {q['alavanca_fim']:.3f} m/rad; giro {q['giro']:.1f}° (prospecto {GIRO_CACAMBA}°), força {q['forca']/1e3:.1f} kN (prospecto {FORCA_CACAMBA/1e3:.0f})")
    print(f"  cilindro da caçamba: {cil['cacamba']:.3f}–{cil['cacamba'] + CURSO['cacamba']:.3f} m; no desenho", r(extra["L_desenho"]))
    print("Base do cilindro da lança: mínimos quadrados", r(extra["base_mq"]), "com o curso", r(P["cil_lanca_base"] + [0, H_GIRO]),
          "; distância aos eixos", r(extra["dist"]))
    print("Comprimentos recolhidos:", {k: round(v, 3) for k, v in cil.items()})
    print("Caçamba transladada de", r(extra["desl"]))
    print("\nPinos para a ficha (referencial do giro, pose de referência):")
    for k in f["geometria"]["pinos"]:
        print(f'      "{k}": [{P[k][0]:.3f}, {P[k][1]:.3f}],   (na ficha {r(velhos[k])})')
    print("CGs:", {k: r(v) for k, v in cm.items()}, " no próprio corpo:", {k: r(v) for k, v in local.items()})
    return P, cil, extra, cm


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    relatorio(sys.argv[1])
