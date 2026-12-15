"""
Fichas de máquina: dados de uma escavadeira em JSON, com a origem de cada valor.

Formato "ficha-escavadeira/1" (esquema em modelos/esquema/ficha_escavadeira.schema.json):

- todo valor é um número (ou lista de números) ou um objeto
  {"valor": ..., "fonte": "<id em fontes>", "faixa": [mín, máx], "nota": "..."};
- sem "fonte", vale a "fonte_padrao" da seção mais próxima;
- "herda": "<id ou arquivo>" aplica a ficha como correção sobre outra
  (mesclagem JSON Merge Patch, RFC 7386: objetos se mesclam, listas se substituem,
  null apaga).

Uso:
    from escavadeira.ficha import carregar_ficha
    f = carregar_ficha("volvo_ec200d")
    f["hidraulica.bombas.vazao_max"]          # 0.003333
    f.info("comando.tempo_morto")             # valor, fonte, faixa, nota, tipo da fonte
    f.procedencia()                           # tabela de todos os valores e suas fontes
    g = f.amostrar(np.random.default_rng(1), ["comando.*"])   # sorteio dentro das faixas
"""
import copy
import fnmatch
import json
import pathlib

RAIZ = pathlib.Path(__file__).resolve().parent.parent
DIR_FICHAS = RAIZ / "modelos" / "fichas"
ESQUEMA = RAIZ / "modelos" / "esquema" / "ficha_escavadeira.schema.json"
FORMATO = "ficha-escavadeira/1"

# chaves de texto ou de estrutura que não são valores numéricos
_CHAVES_META = {"fonte_padrao", "nota", "descricao", "fonte", "ref", "url", "tipo"}


# menor comprimento morto de um cilindro (recolhido − curso) que acomoda olhais,
# fundo, pistão e guia da haste [m]; estimativa para cilindros de 100–150 mm
COMPRIMENTO_MORTO_MIN = 0.35


def _eh_numero(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _eh_folha(x):
    """Valor numérico: número, lista de números ou objeto {"valor": ...}."""
    if _eh_numero(x):
        return True
    if isinstance(x, list):
        return len(x) > 0 and all(_eh_numero(v) for v in x)
    return isinstance(x, dict) and "valor" in x


def _mesclar(base, correcao):
    """JSON Merge Patch (RFC 7386)."""
    if not isinstance(correcao, dict):
        return copy.deepcopy(correcao)
    saida = copy.deepcopy(base) if isinstance(base, dict) else {}
    for k, v in correcao.items():
        if v is None:
            saida.pop(k, None)
        else:
            saida[k] = _mesclar(saida.get(k), v)
    return saida


def _arquivo(ref, relativo_a=None):
    p = pathlib.Path(ref)
    if p.suffix == ".json":
        if not p.is_absolute() and relativo_a is not None and (relativo_a / p).exists():
            return relativo_a / p
        return p if p.is_absolute() or p.exists() else DIR_FICHAS / p
    return DIR_FICHAS / f"{ref}.json"


def ler_dados(ref, _visitados=None):
    """Lê a ficha e resolve a herança. Devolve (dados, lista de arquivos lidos)."""
    caminho = _arquivo(ref) if not isinstance(ref, pathlib.Path) else ref
    _visitados = list(_visitados or [])
    if caminho.resolve() in _visitados:
        raise ValueError(f"herança circular em {caminho}")
    _visitados.append(caminho.resolve())
    dados = json.loads(caminho.read_text(encoding="utf-8"))
    pai = dados.pop("herda", None)
    if pai:
        base, _visitados = ler_dados(_arquivo(pai, caminho.parent), _visitados)
        dados = _mesclar(base, dados)
    return dados, _visitados


class Ficha:
    def __init__(self, dados, arquivos=()):
        self.dados = dados
        self.arquivos = list(arquivos)

    # ---------- acesso ----------
    @property
    def id(self):
        return self.dados.get("id", "?")

    def _no(self, caminho):
        no = self.dados
        for parte in caminho.split("."):
            if isinstance(no, list):
                no = no[int(parte)]
            else:
                no = no[parte]
        return no

    def existe(self, caminho):
        try:
            self._no(caminho)
            return True
        except (KeyError, IndexError, ValueError):
            return False

    def valor(self, caminho, padrao=KeyError):
        try:
            no = self._no(caminho)
        except (KeyError, IndexError, ValueError):
            if padrao is KeyError:
                raise KeyError(f"{self.id}: '{caminho}' não existe na ficha")
            return padrao
        return no["valor"] if isinstance(no, dict) and "valor" in no else no

    def __getitem__(self, caminho):
        return self.valor(caminho)

    def info(self, caminho):
        """Valor com sua procedência: valor, fonte, tipo da fonte, faixa, nota."""
        partes = caminho.split(".")
        fonte = None
        no = self.dados
        for parte in partes:
            if isinstance(no, dict) and "fonte_padrao" in no:
                fonte = no["fonte_padrao"]
            no = no[int(parte)] if isinstance(no, list) else no[parte]
        r = {"caminho": caminho, "valor": no, "fonte": fonte, "faixa": None, "nota": None}
        if isinstance(no, dict) and "valor" in no:
            r.update(valor=no["valor"], fonte=no.get("fonte", fonte),
                     faixa=no.get("faixa"), nota=no.get("nota"))
        r["tipo_fonte"] = self.dados.get("fontes", {}).get(r["fonte"], {}).get("tipo")
        return r

    def entradas(self):
        """Todos os caminhos de valores numéricos da ficha (exceto as tabelas de validação)."""
        saida = []

        def visitar(no, prefixo):
            if isinstance(no, dict):
                if "valor" in no:
                    saida.append(prefixo)
                    return
                for k, v in no.items():
                    if k in _CHAVES_META or k == "fontes" or k == "linhas":
                        continue
                    visitar(v, f"{prefixo}.{k}" if prefixo else k)
            elif _eh_folha(no):
                saida.append(prefixo)
            elif isinstance(no, list):
                for i, v in enumerate(no):
                    if isinstance(v, (dict, list)):
                        visitar(v, f"{prefixo}.{i}")

        visitar(self.dados, "")
        return saida

    def procedencia(self, filtro="*"):
        """Lista de dicionários (caminho, valor, fonte, tipo_fonte, faixa) para os
        caminhos que casam com o filtro (padrão glob, ex.: 'hidraulica.*')."""
        return [self.info(c) for c in self.entradas() if fnmatch.fnmatch(c, filtro)]

    def resumo_procedencia(self):
        """Quantos valores vêm de cada tipo de fonte."""
        cont = {}
        for i in self.procedencia():
            t = i["tipo_fonte"] or "sem fonte"
            cont[t] = cont.get(t, 0) + 1
        return dict(sorted(cont.items(), key=lambda kv: -kv[1]))

    # ---------- alteração e sorteio ----------
    def alterar(self, caminho, valor):
        """Cópia da ficha com um valor trocado (mantém fonte e faixa, marca a nota)."""
        nova = Ficha(copy.deepcopy(self.dados), self.arquivos)
        partes = caminho.split(".")
        pai = nova._no(".".join(partes[:-1])) if len(partes) > 1 else nova.dados
        chave = int(partes[-1]) if isinstance(pai, list) else partes[-1]
        atual = pai[chave]
        if isinstance(atual, dict) and "valor" in atual:
            atual["valor"] = valor
        else:
            pai[chave] = valor
        return nova

    def amostrar(self, rng, filtros=("*",), fator=1.0):
        """Cópia com os valores que têm faixa sorteados uniformemente dentro dela.
        fator < 1 encolhe a faixa em torno do valor nominal."""
        nova = self
        for c in self.entradas():
            if not any(fnmatch.fnmatch(c, f) for f in filtros):
                continue
            i = self.info(c)
            if not i["faixa"] or not _eh_numero(i["valor"]):
                continue
            lo, hi = i["faixa"]
            v0 = i["valor"]
            lo, hi = v0 + fator*(lo - v0), v0 + fator*(hi - v0)
            v = float(rng.uniform(lo, hi))
            nova = nova.alterar(c, int(round(v)) if isinstance(v0, int) else v)
        return nova

    # ---------- verificação ----------
    def validar(self, esquema=True):
        """Verifica o esquema JSON (se jsonschema estiver instalado) e a coerência
        interna. Devolve a lista de problemas (vazia = ok)."""
        problemas = []
        if self.dados.get("formato") != FORMATO:
            problemas.append(f"formato '{self.dados.get('formato')}' != '{FORMATO}'")
        if esquema:
            try:
                import jsonschema
                val = jsonschema.Draft202012Validator(json.loads(ESQUEMA.read_text(encoding="utf-8")))
                for e in val.iter_errors(self.dados):
                    problemas.append(f"esquema: {'.'.join(map(str, e.absolute_path))}: {e.message}")
            except ImportError:
                pass
        fontes = self.dados.get("fontes", {})
        for c in self.entradas():
            f = self.info(c)["fonte"]
            if f is None:
                problemas.append(f"{c}: sem fonte")
            elif f not in fontes:
                problemas.append(f"{c}: fonte '{f}' não declarada em 'fontes'")
            faixa = self.info(c)["faixa"]
            v = self.info(c)["valor"]
            if faixa and _eh_numero(v) and not (faixa[0] <= v <= faixa[1]):
                problemas.append(f"{c}: valor {v} fora da faixa {faixa}")
        g = self.dados.get("geometria", {})
        pinos = g.get("pinos", {})
        corpos = g.get("corpos", {})
        for nome, cp in corpos.items():
            if cp.get("pai") not in ("chassi", *corpos):
                problemas.append(f"corpo {nome}: pai '{cp.get('pai')}' desconhecido")
            for p in [cp.get("pivo")] + cp.get("pinos", []):
                if p is not None and p not in pinos:
                    problemas.append(f"corpo {nome}: pino '{p}' não está em geometria.pinos")
        for nome, cil in g.get("cilindros", {}).items():
            for lado in ("base", "haste"):
                if cil.get(lado) not in pinos:
                    problemas.append(f"cilindro {nome}: pino '{cil.get(lado)}' desconhecido")
            # o pistão corre dentro da camisa: recolhido = curso + comprimento morto
            # (olhais, fundo, pistão e guia da haste); abaixo de ~0,35 m não cabe
            pre = f"geometria.cilindros.{nome}"
            if self.existe(f"{pre}.comprimento_recolhido") and self.existe(f"{pre}.curso"):
                morto = self[f"{pre}.comprimento_recolhido"] - self[f"{pre}.curso"]
                if morto < COMPRIMENTO_MORTO_MIN:
                    problemas.append(f"cilindro {nome}: recolhido − curso = {morto:.3f} m < "
                                     f"{COMPRIMENTO_MORTO_MIN} m: o pistão não cabe na camisa")
        if "comando" in self.dados:
            from .comando import FUNCOES, parametros_comando
            for fn in FUNCOES:
                try:
                    pc = parametros_comando(self, fn)
                except KeyError:
                    continue
                if pc["histerese"] >= pc["zona_morta"]:
                    problemas.append(f"comando ({fn}): histerese {pc['histerese']} >= zona morta {pc['zona_morta']}: "
                                     "o carretel não volta ao neutro")
        for nome in self.dados.get("massas", {}).get("corpos", {}):
            if nome not in corpos and nome != "chassi":
                problemas.append(f"massas: corpo '{nome}' não está em geometria.corpos")
        return problemas

    def __repr__(self):
        m = self.dados.get("maquina", {})
        return f"<Ficha {self.id}: {m.get('fabricante', '')} {m.get('modelo', '')}>"


def carregar_ficha(ref="volvo_ec200d", validar=True):
    """Lê uma ficha por id (arquivo em modelos/fichas/) ou caminho .json."""
    if isinstance(ref, Ficha):
        return ref
    dados, arquivos = ler_dados(ref)
    f = Ficha(dados, arquivos)
    if validar:
        problemas = f.validar()
        if problemas:
            raise ValueError(f"ficha {f.id} com problemas:\n  " + "\n  ".join(problemas))
    return f


def listar_fichas():
    return sorted(p.stem for p in DIR_FICHAS.glob("*.json"))
