"""
movimento.py — cada veículo está PARADO ou EM MOVIMENTO?

Um carro estacionado fica no mesmo sítio do chão enquanto nós andamos. Por isso guarda-se a posição de
cada objeto num referencial fixo ao chão (a nossa velocidade e rotação integradas) e mede-se a que
velocidade essa posição muda nos últimos segundos. Ao contrário da velocidade de aproximação, isto conta
com as curvas e serve mais longe.

A velocidade sai de duas medidas: a distância pela base da caixa e a variação da altura da caixa (uma caixa
que encolhe para metade está ao dobro da distância). Só anda quem anda nas duas: a base falha quando está
tapada por outro carro ou por uma sebe, a altura quando o objeto roda.

Conta a mediana das velocidades de 0,3 em 0,3 s, e não a reta do princípio ao fim: numa fila de
estacionados o seguidor salta de carro em carro, mas entre dois saltos a caixa está parada no chão. A
incerteza vem da distância: um píxel de erro na base vale d²/(f·h) metros (0,5 m a 30 m, 2 m a 60 m).
"""
import math

import numpy as np

PARAMS = dict(
    janela=2.0,        # s de história e
    min_duracao=0.6,   # s
    passo=0.3,         # s entre as duas imagens de cada medida, ao perto. Ao longe a posição treme mais:
    d_perto=15.0,      #   daqui (m) para lá, a história e o passo crescem com a distância,
    fator_max=2.0,     #   até este número de vezes
    d_max=60.0,        # m
    v_parado=1.5,      # m/s: abaixo disto, ou desta parte da nossa velocidade, está parado. A parte é
    escala=0.30,       #   grande porque a distância monocular tem erro de escala, e folgada: quem nos
                       #   segue anda à nossa velocidade e quem vem em contrário afasta-se ao dobro
    escala_anda=0.50,  # m/s por m/s: acima desta parte da nossa velocidade anda; entre as duas não se diz
    pixeis=2.0,        # erro da base e da altura da caixa
    z=2.5,             # sigmas para dizer que anda
    constancia=0.5,    # e em pelo menos esta parte de cada medida: aos saltos é o seguidor a trocar de carro
    firmeza=0.5,       # s: um estado novo só substitui o anterior se durar isto
    memoria=2.0,       # s que o estado vale sem medida
    camara_x=-1.26,    # m: a câmara no base_link
)


class Movimento:
    def __init__(self, par=None):
        self.p = dict(PARAMS, **(par or {}))
        self._odo = np.zeros(3)       # x, y, rumo do nosso carro no referencial do chão
        self._t = None
        self._obj = {}                # chave -> dict(hist, visto, medido, estado, novo, desde)

    def carro(self, t, v, w):
        """Avança a pose do nosso carro. Sem velocidade, as posições antigas deixam de servir."""
        dt = None if self._t is None else t - self._t
        self._t = t
        if v is None or dt is None or not 0 <= dt < 1.0:
            self._obj = {}
            return
        w = w or 0.0
        th = self._odo[2] + 0.5 * w * dt
        self._odo += (v * math.cos(th) * dt, v * math.sin(th) * dt, w * dt)
        self._obj = {c: o for c, o in self._obj.items() if t - o["visto"] <= self.p["memoria"]}

    def objeto(self, chave, d, lat, altura, v_ego, fh, medir=True):
        """'parado' | 'segue' | 'contrario' | '' (ainda não se sabe). d e lat = posição vista da câmara
        traseira (lat > 0 = esquerda da imagem = direita do carro); altura da caixa em píxeis;
        fh = distância focal (px) x altura da câmara (m); medir=False se a caixa está cortada."""
        p, t = self.p, self._t
        o = self._obj.setdefault(chave, dict(hist=[], medido=-math.inf, estado="", novo="", desde=t))
        o["visto"] = t
        if medir and v_ego is not None and 0 < d <= p["d_max"] and altura > 0:
            o["hist"] = [a for a in o["hist"] if t - a[0] <= p["janela"] * self._fator(d)]
            o["hist"].append((t, d, lat, altura, *self._odo))
            novo = self._decidir(np.asarray(o["hist"]), fh)
            if novo:
                o["medido"] = t
                if novo != o["novo"]:
                    o["novo"], o["desde"] = novo, t
                if not o["estado"] or t - o["desde"] >= p["firmeza"]:
                    o["estado"] = novo
        return o["estado"] if t - o["medido"] <= p["memoria"] else ""

    def _decidir(self, h, fh):
        p, d = self.p, h[:, 1]
        dur = h[-1, 0] - h[0, 0]
        if len(h) < 6 or dur < p["min_duracao"]:
            return ""
        medidas = [m for m in (self._velocidades(h, d),
                               self._velocidades(h, float(np.median(d * h[:, 3])) / h[:, 3])) if m is not None]
        if not medidas:
            return ""
        rapidez, frente = min((math.hypot(*np.median(m, axis=0)), np.median(m[:, 0])) for m in medidas)
        # a nossa velocidade nos mesmos segundos: ao arrancar, a de agora já é maior do que a que se mediu
        nossa = float(np.hypot(np.diff(h[:, 4]), np.diff(h[:, 5])).sum()) / dur
        parado, anda = (max(p["v_parado"], p[e] * nossa) for e in ("escala", "escala_anda"))
        passo = p["passo"] * self._fator(float(np.median(d)))
        sigma = p["pixeis"] * float(np.median(d)) ** 2 / fh * math.sqrt(2.0 / max(dur / passo, 1.0)) / passo
        if rapidez < parado and sigma < 1.5 * parado:
            return "parado"
        if rapidez > anda + p["z"] * sigma and min(
                np.mean(np.hypot(m[:, 0], m[:, 1]) > anda) for m in medidas) >= p["constancia"]:
            return "contrario" if frente < 0 else "segue"
        return ""

    def _fator(self, d):
        return min(max(d / self.p["d_perto"], 1.0), self.p["fator_max"])

    def _velocidades(self, h, d):
        """Velocidades no chão (para a frente, para a esquerda do nosso carro), uma por cada par de
        imagens a um passo, com o objeto à distância d na direção em que se viu."""
        t, (ox, oy, th) = h[:, 0], h[:, 4:7].T
        x, y = self.p["camara_x"] - d, -h[:, 2] * d / h[:, 1]
        X, Y = ox + np.cos(th) * x - np.sin(th) * y, oy + np.sin(th) * x + np.cos(th) * y
        passo = self.p["passo"] * self._fator(float(np.median(h[:, 1])))
        j = np.searchsorted(t, t + passo - 0.02)
        i = np.flatnonzero(j < len(t))
        i = i[t[j[i]] - t[i] < 1.6 * passo]
        if len(i) < 4:
            return None
        dt = t[j[i]] - t[i]
        vx, vy = (X[j[i]] - X[i]) / dt, (Y[j[i]] - Y[i]) / dt
        c, s = math.cos(th[-1]), math.sin(th[-1])
        return np.column_stack([c * vx + s * vy, -s * vx + c * vy])
