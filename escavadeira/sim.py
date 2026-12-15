"""
Utilitários MuJoCo comuns aos notebooks (Colab e local).

- carregar(): compila modelos/escavadeira.xml com rampa, atrito e carga
- Renderizador: imagens/vídeos sem tela (Colab) com câmera que segue a máquina
- ControleTaxa: joystick -> velocidade dos cilindros -> referência de curso
  (controle por taxa, como em Lee et al., Sensors 2019)
"""
import os
import pathlib
import warnings
import numpy as np

if "MUJOCO_GL" not in os.environ and not os.environ.get("DISPLAY"):
    os.environ["MUJOCO_GL"] = "egl"          # renderização sem tela (Colab / servidor)

import mujoco  # noqa: E402

try:  # vídeos: usa o ffmpeg do sistema; se não houver, o que vem com o pip (imageio-ffmpeg)
    import shutil
    import mediapy as _media
    if not shutil.which("ffmpeg"):
        import imageio_ffmpeg
        _media.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe())
except ImportError:
    pass

RAIZ = pathlib.Path(__file__).resolve().parent.parent
XML_ESCAVADEIRA = RAIZ / "modelos" / "escavadeira.xml"

JUNTAS = ("giro", "lanca", "braco", "cacamba")
CILINDROS = ("cil_lanca", "cil_braco", "cil_cacamba")


def em_colab():
    try:
        import google.colab  # noqa: F401
        return True
    except ImportError:
        return False


def quat_rampa(rampa_deg, direcao="lateral"):
    """Quaternion do plano do terreno. 'lateral' inclina em torno de x
    (morro abaixo = −y), 'frontal' em torno de y (morro abaixo = +x)."""
    a = np.deg2rad(rampa_deg)/2
    return np.array([np.cos(a), np.sin(a), 0, 0]) if direcao == "lateral" \
        else np.array([np.cos(a), 0, np.sin(a), 0])


def _numerico(m, nome, padrao):
    try:
        i = m.numeric(nome).id
    except KeyError:
        return padrao
    a, n = m.numeric_adr[i], m.numeric_size[i]
    v = m.numeric_data[a:a + n].copy()
    return v[0] if n == 1 else v


def carregar(rampa_deg=0.0, direcao="lateral", mu=0.7, carga=0.0, angulos_deg=None,
             xml=XML_ESCAVADEIRA, ficha=None, hidraulica="servo", objetos="",
             cacamba_no_solo=True):
    """Compila o modelo e devolve (model, data) com a máquina apoiada no terreno.

    ficha: id ou objeto Ficha (modelos/fichas/); se dada, o modelo é gerado dela
    em vez de usar o arquivo xml.
    hidraulica (só com ficha): "servo" (cilindros como servos de posição, a
    linearização) ou "pressao" (pressões como estado, escavadeira/hidraulica.py).
    Use criar_controle() para ter o controle certo para cada caso.
    objetos: texto MJCF de corpos soltos (com <freejoint/>) a pôr no mundo, depois
    da máquina; para tocar a casca da caçamba e o solo use contype="4" conaffinity="5".
    cacamba_no_solo: False desliga o contato da casca com o solo (hidráulica "no ar",
    poses abaixo do nível do chão); com True, avisa se a pose começa enterrada.
    angulos_deg: dict opcional {"giro":..., "lanca":..., "braco":..., "cacamba":...}
    (ângulos de junta em graus, relativos à pose de referência do modelo). Sem ele,
    um modelo de ficha começa na pose de transporte (pose_transporte: caçamba
    apoiada no chão); a pose de referência da ficha é só um referencial."""
    qr = quat_rampa(rampa_deg, direcao)
    if ficha is not None:
        from .mjcf import gerar_mjcf
        texto = gerar_mjcf(ficha, hidraulica=hidraulica)
    else:
        texto = pathlib.Path(xml).read_text()
    # geometria estática do mundo: a inclinação precisa estar no XML antes de compilar
    texto = texto.replace('<geom name="solo" type="plane"',
                          '<geom name="solo" quat="%.10g %.10g %.10g %.10g" type="plane"' % tuple(qr))
    if objetos:
        i = texto.rindex("</worldbody>")
        texto = texto[:i] + objetos + "\n  " + texto[i:]
    m = mujoco.MjModel.from_xml_string(texto)
    d = mujoco.MjData(m)
    for g in ("solo", "esteira_e", "esteira_d"):
        m.geom_friction[m.geom(g).id][0] = mu
    m.body_mass[m.body("carga").id] = max(carga, 1e-3)
    # chassi apoiado no plano inclinado: atitude = atitude da rampa
    d.qpos[3:7] = qr
    pos = np.zeros(3)
    mujoco.mju_rotVecQuat(pos, np.array([0, 0, _numerico(m, "altura_chassi", 0.46)]), qr)
    d.qpos[0:3] = pos
    if angulos_deg is None and ficha is not None and geoms_casca(m):
        angulos_deg = pose_transporte(m)
    for j, a in (angulos_deg or {}).items():
        d.qpos[m.jnt_qposadr[m.joint(j).id]] = np.deg2rad(a)
    fechar_cadeia(m, d)
    mujoco.mj_forward(m, d)
    if not cacamba_no_solo:
        cacamba_atravessa_solo(m)
    elif (h := folga_cacamba_solo(m, d)) < -0.02:
        warnings.warn(f"a casca da caçamba começa {-h:.2f} m abaixo do solo: o contato vai "
                      "empurrar a máquina. Use uma pose mais alta ou cacamba_no_solo=False.", stacklevel=2)
    travar_comandos(m, d)
    return m, d


def fracao_curso(m, d, cilindro):
    """Posição do cilindro ('lanca', 'braco', 'cacamba') entre 0 (recolhido) e 1 (estendido)."""
    k = m.tendon("cil_" + cilindro).id
    lo, hi = m.tendon_range[k]
    return (d.ten_length[k] - lo)/(hi - lo)


def pose_transporte(m, folga=0.005, curso=0.995):
    """Ângulos (graus, relativos à pose de referência) da pose de transporte dos
    desenhos de prospecto: braço e caçamba recolhidos até `curso` (fração dos
    cilindros, logo antes do batente) e lança baixada até a casca ficar a `folga`
    metros do chão. É também a pose de estacionamento (caçamba no chão).
    Precisa de um modelo gerado de ficha (com casca)."""
    d = mujoco.MjData(m)
    qr = m.geom_quat[m.geom("solo").id].copy()           # máquina apoiada no plano (rampa)
    pos = np.zeros(3)
    mujoco.mju_rotVecQuat(pos, np.array([0, 0, _numerico(m, "altura_chassi", 0.46)]), qr)
    ang = {"lanca": 0.0, "braco": 0.0, "cacamba": 0.0}

    def aplicar():
        d.qpos[:] = m.qpos0
        d.qpos[0:3] = pos
        d.qpos[3:7] = qr
        for j, a in ang.items():
            d.qpos[m.jnt_qposadr[m.joint(j).id]] = np.deg2rad(a)
        fechar_cadeia(m, d)
        mujoco.mj_forward(m, d)

    def bissecao(junta, erro, a, b):
        def e(x):
            ang[junta] = x
            aplicar()
            return erro()
        ea = e(a)
        for _ in range(40):
            c = (a + b)/2
            ec = e(c)
            a, ea, b = (c, ec, b) if np.sign(ec) == np.sign(ea) else (a, ea, c)
        ang[junta] = (a + b)/2

    # braço: ângulo negativo recolhe (estende o cilindro); caçamba idem
    bissecao("braco", lambda: fracao_curso(m, d, "braco") - curso, -60.0, 30.0)
    bissecao("cacamba", lambda: fracao_curso(m, d, "cacamba") - curso, -60.0, 60.0)
    bissecao("lanca", lambda: folga_cacamba_solo(m, d) - folga, -40.0, 40.0)
    aplicar()
    return dict(ang)


def geoms_casca(m):
    """Geoms de contato da casca da caçamba (contype 4); vazio sem casca."""
    if "cacamba" not in [m.body(i).name for i in range(m.nbody)]:
        return []
    b = m.body("cacamba").id
    return [i for i in range(m.ngeom) if m.geom_bodyid[i] == b and m.geom_contype[i] & 4]


def folga_cacamba_solo(m, d):
    """Menor distância (m) da casca ao solo; negativa = penetração."""
    solo = m.geom("solo").id
    return min((mujoco.mj_geomDistance(m, d, i, solo, 5.0, None) for i in geoms_casca(m)), default=np.inf)


def cacamba_atravessa_solo(m, atravessa=True):
    """Liga/desliga o contato da casca da caçamba (e de objetos soltos) com o solo.
    Útil para medir a hidráulica 'no ar' em poses que levariam a caçamba ao chão."""
    m.geom_conaffinity[m.geom("solo").id] = 1 if atravessa else 5


def fechar_cadeia(m, d, iteracoes=20):
    """Ajusta as juntas passivas (balancim, biela) para fechar o quadrilátero da
    caçamba depois de mudar os ângulos à mão (Newton sobre as restrições <connect>)."""
    if m.neq == 0:
        return
    from .mjcf import _denso_efc
    ativos = {"base", "giro", "lanca", "braco", "cacamba"}
    js = [j for j in range(m.njnt) if m.joint(j).name not in ativos
          and m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE]          # fora objetos soltos
    passivos = [m.jnt_dofadr[j] for j in js]
    qadr = [m.jnt_qposadr[j] for j in js]
    if not passivos:
        return
    for _ in range(iteracoes):
        mujoco.mj_forward(m, d)
        eq = d.efc_type == mujoco.mjtConstraint.mjCNSTR_EQUALITY
        r = d.efc_pos[eq]
        if np.linalg.norm(r) < 1e-10:
            break
        G = _denso_efc(m, d)[eq][:, passivos]
        d.qpos[qadr] -= np.linalg.lstsq(G, r, rcond=None)[0]


def travar_comandos(m, d):
    """Joysticks em neutro: referências = estado atual (cilindros travados).
    No modelo de pressões, os comandos são as forças que seguram a pose."""
    if _numerico(m, "hidraulica_pressao", 0) == 1:
        from .hidraulica import forcas_estaticas
        d.ctrl[:] = np.clip(forcas_estaticas(m, d), m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1])
        return
    d.ctrl[0] = d.qpos[m.jnt_qposadr[m.joint("giro").id]]
    d.ctrl[1:] = [d.ten_length[m.tendon(t).id] for t in CILINDROS]


def criar_controle(m, d, ficha=None, **kw):
    """Controle adequado ao modelo: ControleHidraulico (pressões) ou ControleTaxa (servo)."""
    if _numerico(m, "hidraulica_pressao", 0) == 1:
        from .hidraulica import ControleHidraulico
        return ControleHidraulico(m, d, ficha, **kw)
    return ControleTaxa(m, d, ficha=ficha, **kw)


class ControleTaxa:
    """Joystick (−1..1 por eixo) -> velocidade -> referência integrada.

    Sem ficha: zona morta simples e velocidades típicas da classe 20 t.
    Com ficha:
    - as velocidades vêm do modelo gerado (vazão das bombas);
    - o joystick passa pela cadeia de comando da ficha (histerese, tempo morto,
      linha piloto, carretel e zona morta: ver escavadeira/comando.py);
    - os cilindros têm amortecimento de fim de curso (protecao.fim_de_curso);
    - assistencia=True liga a prevenção de interferência (escavadeira/protecao.py)."""
    VMAX = np.array([0.9, 0.20, 0.25, 0.30])   # giro [rad/s]; cilindros [m/s]

    def __init__(self, m, d, zona_morta=0.05, ficha=None, latencia_extra=0.0, assistencia=False):
        self.m, self.d, self.zm = m, d, zona_morta
        self.VMAX = np.asarray(_numerico(m, "vmax", self.VMAX), float)   # modelos gerados de ficha
        self.cadeia = self.assistente = None
        self.amortecimento = None
        if ficha is not None:
            from .comando import CadeiaComando
            from .ficha import carregar_ficha
            ficha = carregar_ficha(ficha)
            self.cadeia = CadeiaComando(ficha, m.opt.timestep, latencia_extra=latencia_extra)
            if ficha.existe("protecao.fim_de_curso"):
                self.amortecimento = (ficha["protecao.fim_de_curso.comprimento_amortecimento"],
                                      ficha["protecao.fim_de_curso.fator_velocidade_residual"])
            if assistencia:
                from .protecao import Assistente
                self.assistente = Assistente(m, d, ficha)
        # limites das referências: cursos dos cilindros (tendões com range)
        self.lim = np.full((m.nu, 2), [-np.inf, np.inf])
        self.tendao = np.full(m.nu, -1)
        # anti-windup: a referência fica a no máximo F_alívio/k da posição real
        # (compressão da coluna de óleo até abrir o alívio); só para modelos de ficha
        kp = m.actuator_gainprm[:, 0]
        self.folga_ref = np.where(m.actuator_forcelimited.astype(bool) & (kp > 0) & (ficha is not None),
                                  np.abs(m.actuator_forcerange).max(axis=1)/np.maximum(kp, 1e-9), np.inf)
        self.damping_base = m.tendon_damping.copy()      # o amortecedor de fim de curso soma a isto
        # τ = kv/kp: a referência também se adianta τ·v por causa do amortecimento do servo
        self.tau_servo = np.where(kp > 0, -m.actuator_biasprm[:, 2]/np.maximum(kp, 1e-9), 0.0)
        for i in range(m.nu):
            if m.actuator_trntype[i] == mujoco.mjtTrn.mjTRN_TENDON:
                t = m.actuator_trnid[i, 0]
                self.tendao[i] = t
                if m.tendon_limited[t]:
                    self.lim[i] = m.tendon_range[t]

    def aplicar(self, joystick, dt):
        j = np.clip(np.asarray(joystick, float), -1, 1)
        if self.cadeia is not None:
            j = self.cadeia.passo(j)
        else:
            j = np.where(np.abs(j) < self.zm, 0.0, j)
        if self.assistente is not None:
            j = self.assistente.filtrar(j)
        taxa = j*self.VMAX
        pos = self.posicoes()
        folga = self.folga_ref + self.tau_servo*np.abs(self.velocidades())
        ref = np.clip(self.d.ctrl + taxa*dt, pos - folga, pos + folga)
        if self.amortecimento is not None:
            self._amortecer(pos)
        # A referência pode passar do batente até folga_ref: com a alavanca
        # mantida no fim de curso o pistão encosta no batente e a pressão sobe
        # até o alívio (como na máquina). Sem ficha, para no batente.
        alem = np.where(np.isfinite(self.folga_ref), self.folga_ref, 0.0)
        self.d.ctrl[:] = np.clip(ref, self.lim[:, 0] - alem, self.lim[:, 1] + alem)

    def _amortecer(self, pos):
        """Amortecimento de fim de curso: nos últimos Lc do curso a saída de óleo
        passa por um orifício (a lança do amortecedor entra no furo). Aqui ele vira
        um amortecimento viscoso do tendão, c = F_alívio/v_perm, com
        v_perm = vmax·(r + (1−r)·resto/Lc): mesmo com a força máxima a velocidade não
        passa de v_perm. Só vale indo PARA o batente (na saída uma retenção libera o
        óleo). O MuJoCo integra o amortecimento do tendão de forma implícita, então
        ele é estável mesmo muito alto."""
        Lc, r = self.amortecimento
        m, d = self.m, self.d
        for i, t in enumerate(self.tendao):
            if t < 0:
                continue
            v = d.ten_velocity[t]
            c = self.damping_base[t]
            if v != 0:
                resto = self.lim[i, 1] - pos[i] if v > 0 else pos[i] - self.lim[i, 0]
                if resto < Lc:
                    v_perm = self.VMAX[i]*(r + (1 - r)*max(resto, 0.0)/Lc)
                    F = m.actuator_forcerange[i, 1] if v > 0 else -m.actuator_forcerange[i, 0]
                    c += F/v_perm
            m.tendon_damping[t] = c

    def velocidades(self):
        m, d = self.m, self.d
        out = np.empty(m.nu)
        for i in range(m.nu):
            out[i] = d.ten_velocity[self.tendao[i]] if self.tendao[i] >= 0 else d.qvel[m.jnt_dofadr[m.actuator_trnid[i, 0]]]
        return out

    def posicoes(self):
        """Posição atual de cada atuador (ângulo da junta ou comprimento do tendão)."""
        m, d = self.m, self.d
        out = np.empty(m.nu)
        for i in range(m.nu):
            if self.tendao[i] >= 0:
                out[i] = d.ten_length[self.tendao[i]]
            else:
                out[i] = d.qpos[m.jnt_qposadr[m.actuator_trnid[i, 0]]]
        return out


def desenhar_cilindros(m, d, scn):
    """Acrescenta à cena os cilindros hidráulicos: camisa presa ao pino da base e
    haste presa ao pino da ponta, sobre a linha entre os pinos (o tendão do modelo).
    Os comprimentos vêm da ficha: a camisa vai até L_min − folga e a haste também
    tem L_min − folga, então o pistão fica dentro da camisa em todo o curso.
    Só desenho: não muda a dinâmica. Usa os <numeric> cil_*_desenho dos modelos
    gerados de ficha; outros tendões ficam como estão."""
    try:
        ey = d.xmat[m.body("giro").id].reshape(3, 3)[:, 1]
    except KeyError:
        ey = np.array([0.0, 1.0, 0.0])
    camisa, haste = np.array([0.62, 0.45, 0.06, 1.0]), np.array([0.85, 0.87, 0.9, 1.0])
    for k in range(m.ntendon):
        dados = _numerico(m, f"{m.tendon(k).name}_desenho", None)
        if dados is None:
            continue
        dc, dh, Lmin, _, n, afast, folga = dados
        adr = m.tendon_adr[k]
        p0, p1 = d.site_xpos[m.wrap_objid[adr]], d.site_xpos[m.wrap_objid[adr + 1]]
        u = (p1 - p0)/np.linalg.norm(p1 - p0)
        lados = (-1, 1) if n > 1 else (0,)
        for s in lados:
            o = s*afast*ey
            for a, b, raio, cor in ((p0 + o, p0 + o + u*(Lmin - folga), dc/2 + 0.02, camisa),
                                    (p1 + o, p1 + o - u*(Lmin - folga), dh/2, haste),
                                    (p0 + o - u*0.07, p0 + o + u*0.07, dc/2 + 0.02, camisa),   # olhal da base
                                    (p1 + o - u*0.06, p1 + o + u*0.06, dh/2 + 0.02, haste)):  # olhal da haste
                if scn.ngeom >= scn.maxgeom:
                    return
                gg = scn.geoms[scn.ngeom]
                mujoco.mjv_initGeom(gg, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.eye(3).ravel(), cor)
                mujoco.mjv_connector(gg, mujoco.mjtGeom.mjGEOM_CAPSULE, raio, a, b)
                scn.ngeom += 1


class Renderizador:
    def __init__(self, m, largura=640, altura=480):
        self.m = m
        self.r = mujoco.Renderer(m, altura, largura)
        # nos modelos de ficha os cilindros são desenhados por desenhar_cilindros
        self.opcao = mujoco.MjvOption()
        self.cilindros = any(_numerico(m, f"{m.tendon(k).name}_desenho", None) is not None for k in range(m.ntendon))
        if self.cilindros:
            self.opcao.flags[mujoco.mjtVisFlag.mjVIS_TENDON] = 0
        self.cam = mujoco.MjvCamera()
        self.cam.distance, self.cam.azimuth, self.cam.elevation = 22, 20, -15

    def quadro(self, d, seguir="chassi", azimute=None, distancia=None, elevacao=None):
        if seguir:
            self.cam.lookat[:] = d.xpos[self.m.body(seguir).id] + [0, 0, 1.0]
        if azimute is not None:
            self.cam.azimuth = azimute
        if distancia is not None:
            self.cam.distance = distancia
        if elevacao is not None:
            self.cam.elevation = elevacao
        self.r.update_scene(d, self.cam, scene_option=self.opcao)
        if self.cilindros:
            desenhar_cilindros(self.m, d, self.r.scene)
        return self.r.render()

    def cabine(self, d, painel=None):
        """Vista do operador (câmera 'cabine' dos modelos gerados de ficha), sem o
        vidro; com painel (escavadeira/painel.py), desenha os instrumentos."""
        op = mujoco.MjvOption()
        op.flags[:] = self.opcao.flags
        op.geomgroup[2] = 0
        self.r.update_scene(d, camera="cabine", scene_option=op)
        if self.cilindros:
            desenhar_cilindros(self.m, d, self.r.scene)
        img = self.r.render()
        return painel.desenhar(img) if painel is not None else img


def inclinacao_relativa(m, d, rampa_q):
    """Ângulo (graus) entre a atitude do chassi e a do terreno: q_rel = q̄_rampa ∘ q_chassi."""
    from .quaternion import angle_between
    return np.rad2deg(angle_between(rampa_q, d.qpos[3:7]))
