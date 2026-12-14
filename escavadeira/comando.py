"""
Cadeia de comando joystick -> carretel, com os atrasos e as não linearidades da ficha:

    joystick -> histerese (operador play) -> tempo morto -> 1ª ordem (linha piloto)
             -> 1ª ordem (carretel) -> zona morta (sobreposição do carretel) -> abertura (−1..1)

A zona morta vem por último porque é a sobreposição do carretel principal: ela
também esconde o resto de histerese que sobra com o joystick no neutro
(por isso a ficha deve ter histerese < zona morta).

Os parâmetros vêm da seção "comando" da ficha (com "por_funcao" sobrepondo o
valor geral). Funções: giro, lanca, braco, cacamba (a ordem dos atuadores).
"""
import numpy as np

FUNCOES = ("giro", "lanca", "braco", "cacamba")


def parametros_comando(ficha, funcao):
    """Dicionário com tempo_morto, constante_tempo_piloto, constante_tempo_carretel,
    zona_morta e histerese da função (valor específico ou geral)."""
    nomes = ("tempo_morto", "constante_tempo_piloto", "constante_tempo_carretel", "zona_morta", "histerese")
    out = {}
    for n in nomes:
        esp = f"comando.por_funcao.{funcao}.{n}"
        out[n] = ficha[esp] if ficha.existe(esp) else ficha[f"comando.{n}"]
    return out


class CadeiaComando:
    """Uma instância por máquina; passo(joystick, dt) devolve as aberturas dos carretéis."""

    def __init__(self, ficha, dt, funcoes=FUNCOES, latencia_extra=0.0):
        self.p = [parametros_comando(ficha, f) for f in funcoes]
        self.dt = dt
        n = len(funcoes)
        self.y_hist = np.zeros(n)                          # estado do operador play
        atrasos = [int(round((pp["tempo_morto"] + latencia_extra)/dt)) for pp in self.p]
        self.fila = [np.zeros(max(a, 1)) for a in atrasos]  # tempo morto (fila circular)
        self.atraso = atrasos
        self.i = 0
        self.x_piloto = np.zeros(n)
        self.x_carretel = np.zeros(n)

    def passo(self, joystick):
        u = np.clip(np.asarray(joystick, float), -1, 1)
        saida = np.zeros_like(u)
        for k, pp in enumerate(self.p):
            # histerese: operador play de meia largura w
            w = pp["histerese"]
            if u[k] > self.y_hist[k] + w:
                self.y_hist[k] = u[k] - w
            elif u[k] < self.y_hist[k] - w:
                self.y_hist[k] = u[k] + w
            v = self.y_hist[k]
            # tempo morto: fila circular
            if self.atraso[k] > 0:
                fila = self.fila[k]
                j = self.i % len(fila)
                v, fila[j] = fila[j], v
            # duas primeiras ordens em série (linha piloto e carretel)
            self.x_piloto[k] += self.dt/max(pp["constante_tempo_piloto"], self.dt)*(v - self.x_piloto[k])
            self.x_carretel[k] += self.dt/max(pp["constante_tempo_carretel"], self.dt)*(self.x_piloto[k] - self.x_carretel[k])
            # zona morta com reescala (±1 continua dando abertura total)
            x, zm = self.x_carretel[k], pp["zona_morta"]
            saida[k] = 0.0 if abs(x) <= zm else np.sign(x)*(abs(x) - zm)/(1 - zm)
        self.i += 1
        return saida
