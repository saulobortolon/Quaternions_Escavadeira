"""
Painel de instrumentos da cabine (simplificado).

Escavadeiras de 20 t mostram ao operador, no monitor da cabine ou em manômetros:
- a pressão das bombas (P1 e P2): com load sensing, ela segue a maior carga;
- a pressão de pilotagem (circuito dos joysticks, ~3,9 MPa na EC200D);
- a carga do motor (aqui: potência hidráulica ÷ potência disponível);
- luzes de aviso.

Para o ensino acrescentamos as pressões das câmaras de cada cilindro e do motor
de giro, que na máquina real só aparecem no menu de serviço ou com manômetros
de teste.

Funciona com os dois modelos hidráulicos:
- pressões (escavadeira/hidraulica.py): lê as pressões do estado;
- servo (sim.ControleTaxa): ESTIMA as pressões pela força do atuador
  (F > 0 -> p_a = F/A_a; F < 0 -> p_b = −F/A_b; a outra câmara a zero; o painel
  mostra "≈" no título das câmaras), e a
  bomba como a maior carga ativa + margem do load sensing.

Os ponteiros têm amortecimento de 1ª ordem (manômetros com glicerina), τ = 0,15 s.
Uso:
    painel = Painel(m, d, controle, "volvo_ec200d")
    # a cada passo: painel.passo()
    img = painel.desenhar(img_da_camera)
"""
import numpy as np

from .comando import FUNCOES

TAU_PONTEIRO = 0.15


def _fonte(tamanho):
    """DejaVu Sans (vem com o matplotlib, tem acentos); senão a fonte padrão do PIL."""
    from PIL import ImageFont
    try:
        import matplotlib
        import os
        return ImageFont.truetype(os.path.join(matplotlib.get_data_path(), "fonts", "ttf", "DejaVuSans.ttf"), tamanho)
    except (ImportError, OSError):
        return ImageFont.load_default(size=tamanho)


class Painel:
    def __init__(self, m, d, controle, ficha, monitor=None):
        from .ficha import carregar_ficha
        from .geometria import Geometria2D
        f = carregar_ficha(ficha)
        self.m, self.d, self.c, self.monitor = m, d, controle, monitor
        self.dt = m.opt.timestep
        h = "hidraulica"
        self.p_piloto = f[f"{h}.bombas.pressao_piloto"]
        self.p_alivio = f[f"{h}.bombas.pressao_alivio"]
        self.margem = f.valor(f"{h}.valvulas.margem_load_sensing", 2.0e6)
        self.P_disp = f[f"{h}.bombas.potencia_motor"]*f[f"{h}.bombas.rendimento_global"]
        g = Geometria2D(f)
        self.Aa, self.Ab = np.zeros(m.nu), np.zeros(m.nu)
        for i, fn in enumerate(FUNCOES):
            if fn == "giro":
                self.Aa[i] = self.Ab[i] = f[f"{h}.funcoes.giro.deslocamento_equivalente"]
            else:
                c = g.cilindros[f[f"{h}.funcoes.{fn}.cilindro"]]
                self.Aa[i], self.Ab[i] = c["n"]*c["A_cab"], c["n"]*c["A_haste"]
        self.pressao_real = hasattr(controle, "p")           # modelo de pressões?
        self.p_bomba = self.margem
        self.p_camaras = np.zeros((m.nu, 2))
        self.carga_motor = 0.0
        self.avisos = {}
        self.passo(filtrar=False)

    # ---------- leitura ----------
    def _ler(self):
        m, d, c = self.m, self.d, self.c
        if self.pressao_real:
            pc = c.p.copy()
            pb = c.p_bomba
            potencia = getattr(c, "potencia", c.p_bomba*c.Q_bomba)
            alivio = bool(np.any(c.no_alivio))
            cavit = bool(np.any(c.cavitando))
        else:
            F = d.actuator_force.copy()
            pc = np.zeros((m.nu, 2))
            pc[:, 0] = np.where(F > 0, F/self.Aa, 0.0)
            pc[:, 1] = np.where(F < 0, -F/self.Ab, 0.0)
            v = c.velocidades()
            ativos = np.abs(v) > 1e-3
            cargas = [pc[i, 0] if v[i] > 0 else pc[i, 1] for i in range(m.nu) if ativos[i]]
            pb = min(max(cargas, default=0.0) + self.margem, self.p_alivio + self.margem)
            potencia = float(np.sum(np.abs(F*v)))
            lim = np.abs(m.actuator_forcerange).max(axis=1)
            alivio = bool(np.any(np.abs(F) >= 0.98*lim))
            cavit = False
        return pc, pb, min(potencia/self.P_disp, 1.2), alivio, cavit

    def passo(self, filtrar=True):
        pc, pb, carga, alivio, cavit = self._ler()
        a = self.dt/(TAU_PONTEIRO + self.dt) if filtrar else 1.0
        self.p_camaras += a*(pc - self.p_camaras)
        self.p_bomba += a*(pb - self.p_bomba)
        self.carga_motor += a*(carga - self.carga_motor)
        ultimo = self.monitor.eventos[-1] if (self.monitor is not None and self.monitor.eventos) else None
        self.avisos = {"ALÍVIO": alivio, "CAVITAÇÃO": cavit,
                       "DANO": bool(ultimo is not None and ultimo.nivel == "dano" and self.d.time - ultimo.tempo < 2.0)}

    def leitura(self):
        """Valores atuais dos instrumentos (Pa, fração), para gráficos e testes."""
        return {"p_bomba": self.p_bomba, "p_piloto": self.p_piloto,
                "p_camaras": {fn: tuple(self.p_camaras[i]) for i, fn in enumerate(FUNCOES)},
                "carga_motor": self.carga_motor, "avisos": dict(self.avisos),
                "estimado": not self.pressao_real}

    # ---------- desenho ----------
    def desenhar(self, img, escala=1.0):
        """Desenha o painel no canto inferior direito da imagem (array H×W×3)."""
        from PIL import Image, ImageDraw, ImageFont
        im = Image.fromarray(np.asarray(img))
        W, H = im.size
        s = escala*W/720
        pw, ph = int(330*s), int(190*s)
        x0, y0 = W - pw - int(8*s), H - ph - int(8*s)
        cam = Image.new("RGBA", im.size, (0, 0, 0, 0))
        dr = ImageDraw.Draw(cam)
        dr.rounded_rectangle([x0, y0, x0 + pw, y0 + ph], radius=int(10*s), fill=(20, 22, 26, 225))
        fp = _fonte(max(9, int(11*s)))
        branco, cinza, vermelho, ambar = (235, 235, 235), (150, 150, 150), (230, 60, 50), (245, 170, 0)

        def manometro(cx, cy, r, valor, vmax, rotulo, vermelho_de=None):
            a0, a1 = 135, 405                                   # arco de 270°
            dr.arc([cx - r, cy - r, cx + r, cy + r], a0, a1, fill=cinza, width=max(2, int(3*s)))
            if vermelho_de is not None:
                ar = a0 + (a1 - a0)*min(vermelho_de/vmax, 1)
                dr.arc([cx - r, cy - r, cx + r, cy + r], ar, a1, fill=vermelho, width=max(2, int(4*s)))
            for k in range(0, int(vmax/1e6) + 1, 10):
                ang = np.deg2rad(a0 + (a1 - a0)*k*1e6/vmax)
                p, q = (cx + 0.82*r*np.cos(ang), cy + 0.82*r*np.sin(ang)), (cx + r*np.cos(ang), cy + r*np.sin(ang))
                dr.line([p, q], fill=cinza, width=max(1, int(2*s)))
            ang = np.deg2rad(a0 + (a1 - a0)*np.clip(valor/vmax, 0, 1))
            dr.line([(cx, cy), (cx + 0.85*r*np.cos(ang), cy + 0.85*r*np.sin(ang))], fill=ambar, width=max(2, int(3*s)))
            dr.ellipse([cx - 4*s, cy - 4*s, cx + 4*s, cy + 4*s], fill=ambar)
            if r > 30*s:
                dr.text((cx, cy + 0.42*r), f"{valor/1e6:4.1f} MPa", font=fp, fill=branco, anchor="mm")
                dr.text((cx, cy + r + 9*s), rotulo, font=fp, fill=cinza, anchor="mm")
            else:                                               # pequeno: rótulo e valor ao lado
                dr.text((cx + r + 8*s, cy - 6*s), rotulo, font=fp, fill=cinza, anchor="lm")
                dr.text((cx + r + 8*s, cy + 8*s), f"{valor/1e6:.1f} MPa", font=fp, fill=branco, anchor="lm")

        r = 46*s
        manometro(x0 + 62*s, y0 + 66*s, r, self.p_bomba, 40e6, "BOMBA", vermelho_de=self.p_alivio)
        manometro(x0 + 40*s, y0 + 158*s, 20*s, self.p_piloto, 6e6, "PILOTO")
        # barras: pressões das câmaras (lado do pistão / lado da haste)
        bx, by, bh = x0 + 135*s, y0 + 22*s, 110*s
        dr.text((bx, y0 + 6*s), "CÂMARAS" + (" ≈" if not self.pressao_real else ""),
                font=fp, fill=cinza)
        lx = x0 + pw - 10*s
        dr.text((lx, y0 + 6*s), "haste", font=fp, fill=(170, 200, 230), anchor="ra")
        dr.text((lx - dr.textlength("haste ", font=fp), y0 + 6*s), "pistão", font=fp, fill=branco, anchor="ra")
        nomes = {"giro": "GIR", "lanca": "LAN", "braco": "BRA", "cacamba": "CAÇ"}
        for i, fn in enumerate(FUNCOES):
            for j in range(2):
                x = bx + (i*2 + j)*22*s
                dr.rectangle([x, by, x + 14*s, by + bh], outline=cinza, width=1)
                fr = np.clip(self.p_camaras[i, j]/40e6, 0, 1)
                cor = vermelho if self.p_camaras[i, j] >= 0.97*self.p_alivio else (branco if j == 0 else (170, 200, 230))
                dr.rectangle([x + 2*s, by + bh*(1 - fr), x + 12*s, by + bh], fill=cor)
            dr.text((bx + i*44*s + 15*s, by + bh + 8*s), nomes[fn], font=fp, fill=cinza, anchor="mm")
        # carga do motor
        cy = by + bh + 26*s
        dr.text((bx, cy), "MOTOR", font=fp, fill=cinza, anchor="lm")
        L = 120*s
        dr.rectangle([bx + 45*s, cy - 5*s, bx + 45*s + L, cy + 5*s], outline=cinza, width=1)
        dr.rectangle([bx + 45*s, cy - 5*s, bx + 45*s + L*min(self.carga_motor, 1), cy + 5*s],
                     fill=vermelho if self.carga_motor > 0.98 else ambar)
        # avisos
        ax = bx
        for nome, aceso in self.avisos.items():
            w = dr.textlength(nome, font=fp) + 10*s
            dr.rounded_rectangle([ax, cy + 12*s, ax + w, cy + 28*s], radius=int(4*s),
                                 fill=vermelho if aceso else (55, 55, 60))
            dr.text((ax + w/2, cy + 20*s), nome, font=fp, fill=branco if aceso else cinza, anchor="mm")
            ax += w + 6*s
        im = Image.alpha_composite(im.convert("RGBA"), cam).convert("RGB")
        return np.asarray(im)
