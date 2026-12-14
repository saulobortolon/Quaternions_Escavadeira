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


def carregar(rampa_deg=0.0, direcao="lateral", mu=0.7, carga=0.0, angulos_deg=None,
             xml=XML_ESCAVADEIRA):
    """Compila o modelo e devolve (model, data) com a máquina apoiada no terreno.

    angulos_deg: dict opcional {"giro":..., "lanca":..., "braco":..., "cacamba":...}
    (ângulos de junta em graus, relativos à pose de montagem do XML)."""
    qr = quat_rampa(rampa_deg, direcao)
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
    mujoco.mju_rotVecQuat(pos, np.array([0, 0, 0.46]), qr)
    d.qpos[0:3] = pos
    for j, a in (angulos_deg or {}).items():
        d.qpos[m.jnt_qposadr[m.joint(j).id]] = np.deg2rad(a)
    mujoco.mj_forward(m, d)
    travar_comandos(m, d)
    return m, d


def travar_comandos(m, d):
    """Joysticks em neutro: referências = estado atual (cilindros travados)."""
    d.ctrl[0] = d.qpos[m.jnt_qposadr[m.joint("giro").id]]
    d.ctrl[1:] = [d.ten_length[m.tendon(t).id] for t in CILINDROS]


class ControleTaxa:
    """Joystick (−1..1 por eixo) -> velocidade -> referência integrada.
    Inclui zona morta e limites de velocidade típicos da classe 20 t."""
    VMAX = np.array([0.9, 0.20, 0.25, 0.30])   # giro [rad/s]; cilindros [m/s]

    def __init__(self, m, d, zona_morta=0.05):
        self.m, self.d, self.zm = m, d, zona_morta

    def aplicar(self, joystick, dt):
        j = np.asarray(joystick, float)
        j = np.where(np.abs(j) < self.zm, 0.0, j)
        self.d.ctrl[:] += np.clip(j, -1, 1)*self.VMAX*dt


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
