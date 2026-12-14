"""
Cinemática plana do implemento a partir de uma ficha de máquina.

Todos os pinos do implemento ficam no plano de simetria (x, z) do referencial
do giro. Cada corpo gira em torno do seu pivô; o ângulo de junta é medido a
partir da pose de referência da ficha (θ = 0 nela), positivo levantando
(anti-horário visto com x à direita e z para cima).

Usos: faixas de junta a partir dos cursos dos cilindros, envelope de trabalho,
braços de alavanca dos cilindros (forças ISO 6015), cinemática inversa da
ponta do braço (tabela de elevação ISO 10567) e fechamento do quadrilátero da
caçamba.
"""
import numpy as np


def _rot(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]])


def _xz(v):
    v = np.asarray(v, float)
    return v[[0, 2]] if v.size == 3 else v


class Geometria2D:
    def __init__(self, ficha):
        self.f = ficha
        g = ficha["geometria"]
        self.pinos = {k: _xz(ficha[f"geometria.pinos.{k}"]) for k in g["pinos"]}
        self.corpos = {k: v for k, v in g["corpos"].items() if k != "giro"}
        # ordem topológica (pais antes dos filhos)
        self.ordem, pend = [], dict(self.corpos)
        while pend:
            for k, v in list(pend.items()):
                if v["pai"] in ("giro", "chassi") or v["pai"] in self.ordem:
                    self.ordem.append(k)
                    pend.pop(k)
        self.ponta_corpo = g["ponta"]["corpo"]
        self.ponta_pino = g["ponta"]["pino"]
        cadeia, c = [], self.ponta_corpo
        while c in self.corpos:
            cadeia.insert(0, c)
            c = self.corpos[c]["pai"]
        self.ativos = cadeia                        # ex.: lanca, braco, cacamba
        self.passivos = [c for c in self.ordem if c not in cadeia]
        self.fechamentos = g.get("fechamentos", [])
        # dono de cada pino: o primeiro corpo que o lista; senão o pai do corpo
        # de que ele é pivô; senão o giro
        self.dono = {}
        for c in self.ordem:
            for p in self.corpos[c].get("pinos", []):
                self.dono.setdefault(p, c)
        for c in self.ordem:
            self.dono.setdefault(self.corpos[c]["pivo"], self.corpos[c]["pai"])
        for p in self.pinos:
            self.dono.setdefault(p, "giro")
        self.cilindros = {}
        for nome, cil in g["cilindros"].items():
            pre = f"geometria.cilindros.{nome}"
            dc, dh = ficha[f"{pre}.diametro"], ficha[f"{pre}.diametro_haste"]
            n = ficha.valor(f"{pre}.quantidade", 1)
            self.cilindros[nome] = dict(
                base=cil["base"], haste=cil["haste"], n=n,
                A_cab=np.pi*dc**2/4, A_haste=np.pi*(dc**2 - dh**2)/4,
                L_min=ficha[f"{pre}.comprimento_recolhido"], curso=ficha[f"{pre}.curso"])
        self._passivo0 = np.zeros(len(self.passivos))

    # ---------------- transformações ----------------
    def transformacoes(self, ang):
        """ang: dict corpo -> ângulo [rad] (escalar ou array). Devolve
        dict corpo -> (φ_abs, origem): ponto x vai para origem + R(φ)(x − pivô_ref)."""
        T = {"giro": (0.0, None)}
        for c in self.ordem:
            pai = self.corpos[c]["pai"]
            piv = self.pinos[self.corpos[c]["pivo"]]
            phi_p, _ = T.get(pai, (0.0, None))
            pos = self.ponto(piv, pai, T)
            T[c] = (phi_p + ang.get(c, 0.0), pos)
        return T

    def ponto(self, p_ref, corpo, T):
        phi, _ = T.get(corpo, (0.0, None))
        if corpo in ("giro", "chassi"):
            return np.array(p_ref, float).reshape(2, *np.shape(phi)) if np.ndim(phi) else np.array(p_ref, float)
        piv = self.pinos[self.corpos[corpo]["pivo"]]
        phi, origem = T[corpo]
        d = np.asarray(p_ref) - piv
        c, s = np.cos(phi), np.sin(phi)
        return np.stack([origem[0] + c*d[0] - s*d[1], origem[1] + s*d[0] + c*d[1]])

    def posicao(self, pino, ang, corpo=None):
        T = self.transformacoes(ang)
        return self.ponto(self.pinos[pino], corpo or self.dono[pino], T)

    # ---------------- fechamento do quadrilátero ----------------
    def fechar(self, ang, chute=None):
        """Resolve os ângulos dos corpos passivos (Newton) para ângulos escalares.
        Devolve (dict de ângulos completo, convergiu)."""
        if not self.fechamentos:
            return dict(ang), True
        x = np.array(chute if chute is not None else self._passivo0, float)

        def resid(x):
            a = dict(ang)
            a.update(zip(self.passivos, x))
            T = self.transformacoes(a)
            r = []
            for fc in self.fechamentos:
                p = self.pinos[fc["pino"]]
                r.append(self.ponto(p, fc["corpo_a"], T) - self.ponto(p, fc["corpo_b"], T))
            return np.concatenate(r)

        for _ in range(30):
            r = resid(x)
            if np.linalg.norm(r) < 1e-10:
                break
            J = np.column_stack([(resid(x + 1e-7*e) - r)/1e-7 for e in np.eye(len(x))])
            x = x - np.linalg.lstsq(J, r, rcond=None)[0]
        a = dict(ang)
        a.update(zip(self.passivos, x))
        return a, bool(np.linalg.norm(resid(x)) < 1e-6)

    # ---------------- cilindros ----------------
    def comprimento(self, nome, ang):
        c = self.cilindros[nome]
        T = self.transformacoes(ang)
        pb = self.ponto(self.pinos[c["base"]], self.dono[c["base"]], T)
        ph = self.ponto(self.pinos[c["haste"]], self.dono[c["haste"]], T)
        return np.linalg.norm(np.asarray(ph) - np.asarray(pb), axis=0)

    def varredura(self, corpo, n=721, faixa_deg=(-180, 180)):
        """L(θ) do cilindro de mesmo nome do corpo, só esse corpo se movendo.
        Devolve (θ, L) no trecho contínuo que contém θ = 0 e onde o fechamento converge."""
        th = np.deg2rad(np.linspace(*faixa_deg, n))
        L = np.full(n, np.nan)
        i0 = int(np.argmin(np.abs(th)))
        for direcao in (range(i0, n), range(i0, -1, -1)):
            chute = None
            for i in direcao:
                a, ok = self.fechar({corpo: th[i]}, chute)
                if not ok:
                    break
                chute = [a[p] for p in self.passivos]
                L[i] = self.comprimento(corpo, a)
        return th, L

    def varredura_cache(self, corpo, n):
        cache = self.__dict__.setdefault("_cache_varredura", {})
        if (corpo, n) not in cache:
            cache[(corpo, n)] = self.varredura(corpo, n)
        return cache[(corpo, n)]

    def faixa_junta(self, corpo, n=1441):
        """Faixa de θ [rad] em que o cilindro do corpo fica entre recolhido e estendido."""
        th, L = self.varredura_cache(corpo, n)
        c = self.cilindros[corpo]
        ok = (L >= c["L_min"] - 1e-9) & (L <= c["L_min"] + c["curso"] + 1e-9)
        i0 = int(np.argmin(np.abs(th)))
        if not ok[i0]:
            raise ValueError(f"{corpo}: a pose de referência está fora do curso do cilindro "
                             f"(L = {L[i0]:.3f} m, faixa {c['L_min']:.3f}–{c['L_min'] + c['curso']:.3f} m)")
        lo = hi = i0
        while lo > 0 and ok[lo - 1]:
            lo -= 1
        while hi < len(th) - 1 and ok[hi + 1]:
            hi += 1
        return th[lo], th[hi]

    def braco_alavanca(self, corpo, n=721):
        """(θ, dL/dθ) dentro da faixa da junta."""
        a, b = self.faixa_junta(corpo)
        th, L = self.varredura_cache(corpo, 4*n + 1)
        m = (th >= a) & (th <= b)
        return th[m], np.gradient(L[m], th[m])

    # ---------------- ponta e envelope ----------------
    def envelope(self, n=61):
        """Faixas de trabalho (referencial do giro; somar a altura do rolamento para o solo)."""
        faixas = [self.faixa_junta(c) for c in self.ativos]
        grades = np.meshgrid(*[np.linspace(a, b, n) for a, b in faixas], indexing="ij")
        ang = dict(zip(self.ativos, grades))
        T = self.transformacoes(ang)
        pts = {p: self.ponto(self.pinos[p], self.dono[p], T) for p in self.pinos
               if self.dono[p] in self.ativos or self.dono[p] == "giro"}
        ponta = self.ponto(self.pinos[self.ponta_pino], self.ponta_corpo, T)
        return faixas, ang, pts, ponta
