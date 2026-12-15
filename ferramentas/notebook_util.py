"""Gera as versões Colab e local de cada notebook a partir de uma única fonte.

Cada célula é marcada como comum, só-Colab ou só-local; assim as duas
versões nunca divergem no conteúdo didático."""
import nbformat as nbf

REPO_URL = "https://github.com/saulobortolon/Quaternions_Escavadeira"
REPO_RAW = "saulobortolon/Quaternions_Escavadeira"


class Notebook:
    def __init__(self, titulo):
        self.titulo = titulo
        self.celulas = []          # (tipo, texto, variante)  variante ∈ {None, "colab", "local"}

    def md(self, texto, so=None):
        self.celulas.append(("md", texto.strip("\n"), so))

    def code(self, texto, so=None):
        self.celulas.append(("code", texto.strip("\n"), so))

    def salvar(self, caminho, variante):
        nb = nbf.v4.new_notebook()
        nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
        nb.metadata["language_info"] = {"name": "python"}
        if variante == "colab":
            nb.metadata["colab"] = {"provenance": [], "toc_visible": True}
        for tipo, texto, so in self.celulas:
            if so and so != variante:
                continue
            texto = texto.replace("{{REPO_URL}}", REPO_URL).replace("{{REPO}}", REPO_RAW)
            cel = nbf.v4.new_markdown_cell(texto) if tipo == "md" else nbf.v4.new_code_cell(texto)
            cel["id"] = f"c{len(nb.cells):03d}"          # ids fixos: regenerar não gera diff
            nb.cells.append(cel)
        nbf.write(nb, caminho)


def setup_colab(extra_pip=""):
    return f'''# ⚙️ Preparação do ambiente (Colab) — execute uma vez
import os, subprocess, sys
!pip -q install mujoco mediapy{(" " + extra_pip) if extra_pip else ""}
if not os.path.isdir("/content/Quaternions_Escavadeira"):
    !git clone -q {{{{REPO_URL}}}}.git /content/Quaternions_Escavadeira
sys.path.insert(0, "/content/Quaternions_Escavadeira")

# Renderização sem tela: tenta EGL; se não houver, instala e usa OSMesa
teste = "import mujoco;m=mujoco.MjModel.from_xml_string('<mujoco/>');mujoco.Renderer(m,8,8)"
for backend in ("egl", "osmesa"):
    if backend == "osmesa":
        !apt-get -qq install -y libosmesa6 > /dev/null
    env = dict(os.environ, MUJOCO_GL=backend, PYOPENGL_PLATFORM=backend)
    if subprocess.run([sys.executable, "-c", teste], env=env, capture_output=True).returncode == 0:
        os.environ.update(MUJOCO_GL=backend, PYOPENGL_PLATFORM=backend)
        break
print("Backend gráfico:", os.environ.get("MUJOCO_GL"))'''


SETUP_LOCAL = '''# ⚙️ Preparação do ambiente (Jupyter local)
# Pré-requisito, uma vez, na raiz do repositório:  pip install -r requirements.txt
import sys, pathlib
RAIZ = pathlib.Path.cwd().resolve().parent
if not (RAIZ / "escavadeira").is_dir():          # notebook aberto fora de local/
    RAIZ = pathlib.Path.cwd().resolve()
sys.path.insert(0, str(RAIZ))
print("Repositório em:", RAIZ)'''
