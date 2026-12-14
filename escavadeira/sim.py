"""
Utilitários MuJoCo comuns aos notebooks (Colab e local).

- carregar(): compila modelos/escavadeira.xml com rampa, atrito e carga
- Renderizador: imagens/vídeos sem tela (Colab) com câmera que segue a máquina
- ControleTaxa: joystick -> velocidade dos cilindros -> referência de curso
  (controle por taxa, como em Lee et al., Sensors 2019)
"""
import os
import pathlib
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
             xml=XML_ESCAVADEIRA, ficha=None):
    """Compila o modelo e devolve (model, data) com a máquina apoiada no terreno.

    ficha: id ou objeto Ficha (modelos/fichas/); se dada, o modelo é gerado dela
    em vez de usar o arquivo xml.
    angulos_deg: dict opcional {"giro":..., "lanca":..., "braco":..., "cacamba":...}
    (ângulos de junta em graus, relativos à pose de referência do modelo)."""
    qr = quat_rampa(rampa_deg, direcao)
    if ficha is not None:
        from .mjcf import gerar_mjcf
        texto = gerar_mjcf(ficha)
    else:
        texto = pathlib.Path(xml).read_text()
    # geometria estática do mundo: a inclinação precisa estar no XML antes de compilar
    texto = texto.replace('<geom name="solo" type="plane"',
                          '<geom name="solo" quat="%.10g %.10g %.10g %.10g" type="plane"' % tuple(qr))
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
    for j, a in (angulos_deg or {}).items():
        d.qpos[m.jnt_qposadr[m.joint(j).id]] = np.deg2rad(a)
    fechar_cadeia(m, d)
    mujoco.mj_forward(m, d)
    travar_comandos(m, d)
    return m, d


def fechar_cadeia(m, d, iteracoes=20):
    """Ajusta as juntas passivas (balancim, biela) para fechar o quadrilátero da
    caçamba depois de mudar os ângulos à mão (Newton sobre as restrições <connect>)."""
    if m.neq == 0:
        return
    from .mjcf import _denso_efc
    ativos = {"base", "giro", "lanca", "braco", "cacamba"}
    passivos = [m.jnt_dofadr[j] for j in range(m.njnt) if m.joint(j).name not in ativos]
    qadr = [m.jnt_qposadr[j] for j in range(m.njnt) if m.joint(j).name not in ativos]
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
    """Joysticks em neutro: referências = estado atual (cilindros travados)."""
    d.ctrl[0] = d.qpos[m.jnt_qposadr[m.joint("giro").id]]
    d.ctrl[1:] = [d.ten_length[m.tendon(t).id] for t in CILINDROS]


class ControleTaxa:
    """Joystick (−1..1 por eixo) -> velocidade -> referência integrada.

    Sem ficha: zona morta simples e velocidades típicas da classe 20 t.
    Com ficha: as velocidades vêm do modelo gerado (vazão das bombas) e o
    joystick passa pela cadeia de comando da ficha (histerese, tempo morto,
    linha piloto, carretel e zona morta: ver escavadeira/comando.py)."""
    VMAX = np.array([0.9, 0.20, 0.25, 0.30])   # giro [rad/s]; cilindros [m/s]

    def __init__(self, m, d, zona_morta=0.05, ficha=None, latencia_extra=0.0):
        self.m, self.d, self.zm = m, d, zona_morta
        self.VMAX = np.asarray(_numerico(m, "vmax", self.VMAX), float)   # modelos gerados de ficha
        self.cadeia = None
        if ficha is not None:
            from .comando import CadeiaComando
            from .ficha import carregar_ficha
            self.cadeia = CadeiaComando(carregar_ficha(ficha), m.opt.timestep, latencia_extra=latencia_extra)
        # limites das referências: cursos dos cilindros (tendões com range)
        self.lim = np.full((m.nu, 2), [-np.inf, np.inf])
        for i in range(m.nu):
            if m.actuator_trntype[i] == mujoco.mjtTrn.mjTRN_TENDON:
                t = m.actuator_trnid[i, 0]
                if m.tendon_limited[t]:
                    self.lim[i] = m.tendon_range[t]

    def aplicar(self, joystick, dt):
        j = np.clip(np.asarray(joystick, float), -1, 1)
        if self.cadeia is not None:
            j = self.cadeia.passo(j)
        else:
            j = np.where(np.abs(j) < self.zm, 0.0, j)
        self.d.ctrl[:] = np.clip(self.d.ctrl + j*self.VMAX*dt, self.lim[:, 0], self.lim[:, 1])


class Renderizador:
    def __init__(self, m, largura=640, altura=480):
        self.m = m
        self.r = mujoco.Renderer(m, altura, largura)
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
        self.r.update_scene(d, self.cam)
        return self.r.render()


def inclinacao_relativa(m, d, rampa_q):
    """Ângulo (graus) entre a atitude do chassi e a do terreno: q_rel = q̄_rampa ∘ q_chassi."""
    from .quaternion import angle_between
    return np.rad2deg(angle_between(rampa_q, d.qpos[3:7]))
