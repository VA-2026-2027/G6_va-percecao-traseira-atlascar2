"""
textos.py — como se escreve o que a perceção deteta, num só sítio.

As mensagens ROS e os CSV vão sem acentos ("VEICULO ATRAS A 10 m"), para não dependerem da
codificação de quem as lê. O que as pessoas leem (vídeo, janelas, mapa) passa por aqui.
"""
import re

ACENTOS = {"veiculo": "veículo", "veiculos": "veículos", "atras": "atrás", "angulo": "ângulo", "peao": "peão",
           "peoes": "peões", "colisao": "colisão", "obstaculo": "obstáculo"}
_PALAVRAS = re.compile(r"\b(" + "|".join(sorted(ACENTOS, key=len, reverse=True)) + r")\b")

CLASSES = {"car": "carro", "truck": "camião", "bus": "autocarro", "bicycle": "bicicleta",
           "motorcycle": "mota", "person": "peão", "stop sign": "STOP"}
MARCACOES = {"passadeira": "passadeira", "guias": "guias de abrandamento", "linha_paragem": "linha de paragem"}
LINHAS = {"continua": "contínua", "tracejada": "tracejada", "estimada": "estimada"}


def frase(txt):
    """'VEICULO ATRAS A 10 m (< 31 m)' -> 'Veículo atrás a 10 m (< 31 m)'."""
    txt = _PALAVRAS.sub(lambda m: ACENTOS[m.group(1)], str(txt).lower())
    txt = re.sub(r"(\d)\.(\d)", r"\1,\2", re.sub(r"\bttc\b", "TTC", txt))
    return txt[:1].upper() + txt[1:]


def num(v, casas=1):
    """12.34 -> '12,3'"""
    return f"{v:.{casas}f}".replace(".", ",")


def distancia(m):
    return f"{num(m / 1000, 2)} km" if m >= 1000 else f"{m:.0f} m"


def duracao(s):
    s = int(round(s))
    if s < 60:
        return f"{s} s"
    if s < 3600:
        return f"{s // 60} min {s % 60:02d} s"
    return f"{s // 3600} h {s % 3600 // 60:02d} min"


def relogio(s):
    """Posição num vídeo: 83.4 -> '1:23'"""
    return f"{int(s) // 60}:{int(s) % 60:02d}"


def linhas(lin):
    """'2 (esq: tracejada, dir: contínua)'"""
    lin = lin or {}
    tipos = [f"{lado}: {LINHAS.get(lin[lado].get('tipo'), '?')}" for lado in ("esq", "dir") if lin.get(lado)]
    return f"{lin.get('n', 0)}" + (f" ({', '.join(tipos)})" if tipos else "")


def marcacoes(marcs):
    """Lista de marcações do pavimento -> '3× guias de abrandamento, passadeira'."""
    n = {}
    for m in marcs:
        n[m["tipo"]] = n.get(m["tipo"], 0) + 1
    return ", ".join((f"{k}× " if k > 1 else "") + MARCACOES.get(t, t.replace("_", " ")) for t, k in n.items())


def contagens(res):
    """Quantos objetos há de cada grupo, os mesmos que se desenham (confirmados no tempo)."""
    est = res.get("estab") or {}
    return {g: len((est.get(g) or res.get(g) or {}).get("bb", [])) for g in ("veic", "duas_rodas", "peoes", "sinais")}
