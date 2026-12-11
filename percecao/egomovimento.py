"""
egomovimento.py — velocidade do próprio carro estimada pela câmara (odometria visual).

Sem a velocidade do carro, o sistema não distingue um carro estacionado de um carro que
nos segue: os dois aparecem atrás, na mesma posição. Mas o chão está parado: se o carro
anda, o chão visto pela câmara traseira afasta-se à mesma velocidade. Com o modelo de
chão plano das linhas (altura da câmara + horizonte + campo de visão), a imagem do chão
pode ser vista de cima (BEV, como o birdsEyeView do MATLAB), em metros. Entre duas imagens
seguidas, essa vista de cima desliza: o deslizamento é o deslocamento do carro.

  1. vista de cima do chão entre 3 e 10 m atrás do carro (onde o modelo é preciso),
     30 píxeis por metro, sem as caixas dos agentes (que se mexem por si);
  2. só a textura do asfalto: tira-se a iluminação lenta (filtro passa-alto) e tapa-se a
     sombra do próprio carro, que acompanha a câmara e "diria" que o carro está parado;
     as arestas fortes (linhas pintadas) são comprimidas para não dominarem o grão;
  3. correlação de fase (cv2.phaseCorrelate) com a imagem anterior e com a de há duas
     imagens: as duas têm de concordar, o que rejeita os picos falsos; uma correlação
     fraca não conta;
  4. v = deslizamento ao longo do eixo do carro / dt (positivo = para a frente; negativo =
     marcha-atrás), e a mediana das medidas do último meio segundo;
  5. ROTAÇÃO (velocidade angular w, rad/s): quando o carro curva, o chão visto atrás desliza
     de LADO. O carro roda em torno do eixo de trás; um ponto do chão a X m da câmara anda
     de lado dY = dθ (braço - X), com braço = distância da câmara ao eixo de trás (0,74 m no
     ATLASCAR2). No centro da zona (6,5 m), w = deslizamento lateral / ((6,5 - braço) dt).
     Serve ao estacionamento quando não há o ângulo do volante (CAN) nem o rumo (GNSS):
     curva as linhas-guia (curvatura = w / v) e a memória dos obstáculos.

Medido na volta 5 (11/12): com o carro parado, a resposta da correlação está quase sempre
acima de 0,85; nos troços em que o asfalto aparece "lavado" pelo sol ou tapado pela sombra
do carro, fica abaixo de 0,2 e a velocidade é dada como desconhecida (None), em vez de um
valor errado. É aproximada (depende da altura da câmara e do horizonte, como a distância),
mas chega para saber se o carro está parado, em marcha-atrás, devagar ou depressa, e para
separar os objetos parados dos que se movem. Quando houver a velocidade verdadeira
(CAN/odometria/GPS de outro grupo), o Pipeline usa essa e esta fica só como reserva.
"""
import cv2
import numpy as np

PARAMS = dict(
    ppm=30.0,              # píxeis por metro da vista de cima
    d_min=3.0,             # m: zona do chão usada (atrás da câmara)
    d_max=10.0,
    lat_max=4.0,           # m: meia largura da zona
    sombra=0.65,           # mais escuro do que isto x a mediana = sombra do carro (tapada)
    resp_min=0.25,         # resposta mínima da correlação de fase
    resp_parado=0.5,       # para dizer "parado" exige-se mais (o chão tem de se ver bem)
    concordancia=1.0,      # m/s: diferença máxima entre a medida a 1 e a 2 imagens
    janela=0.5,            # s: mediana das medidas aceites neste intervalo
    validade=1.0,          # s: sem medidas aceites há mais do que isto -> desconhecida
    dt_max=0.5,            # s: com um intervalo maior não se compara (imagem perdida)
    v_max=40.0,            # m/s
    braco=0.74,            # m: da câmara ao eixo de trás (rotação do carro em torno dele)
    w_max=1.0,             # rad/s
    desloc_max=0.35,       # fração da altura da vista de cima: além disto não se confia
)


class EgoMovimento:
    def __init__(self, par=None):
        self.p = dict(PARAMS)
        if par:
            self.p.update(par)
        self._mapas = None
        self.reiniciar()

    def reiniciar(self):
        self._hist = []            # [(bev, t)] das últimas imagens
        self._aceites = []         # [(t, v)]
        self._aceites_w = []       # [(t, w)]
        self.ultimo = dict(v=None, w=None, resp=0.0, fonte="visual")

    # ------------------------------------------------------------------
    def atualizar(self, frame, t, g, excluir=()):
        """frame BGR, t (s), g = geometria das linhas (mesma resolução do frame),
        excluir = caixas [x,y,w,h] dos agentes. Devolve dict(v=m/s ou None, resp, fonte)."""
        p = self.p
        b = self._bev(frame, g, excluir)
        if self._hist and not (0.0 < t - self._hist[-1][1] <= p["dt_max"]):
            self._hist = []
        self._hist = (self._hist + [(b, t)])[-3:]
        resp = 0.0
        if len(self._hist) >= 2:
            med, resp, w = self._medir(t)
            if med is not None:
                self._aceites.append((t, med))
                if w is not None:
                    self._aceites_w.append((t, w))
        self._aceites = [(ta, va) for ta, va in self._aceites if t - ta <= p["validade"]]
        self._aceites_w = [(ta, wa) for ta, wa in self._aceites_w if t - ta <= p["validade"]]
        recentes = [va for ta, va in self._aceites if t - ta <= p["janela"]]
        if recentes:
            v = float(np.median(recentes))
        elif self._aceites:
            v = self._aceites[-1][1]
        else:
            v = None
        ws = [wa for ta, wa in self._aceites_w if t - ta <= p["janela"]]
        w = float(np.median(ws)) if ws else None
        self.ultimo = dict(v=v, w=w, resp=float(resp), fonte="visual")
        return self.ultimo

    # ------------------------------------------------------------------
    def _medir(self, t):
        p = self.p
        b1, t1 = self._hist[-2]
        b = self._hist[-1][0]
        altura = b.shape[0]
        (c1, d1), r1 = cv2.phaseCorrelate(b1, b)
        dt1 = t - t1
        if r1 < p["resp_min"] or abs(d1) > p["desloc_max"] * altura:
            return None, r1, None
        v1 = -d1 / p["ppm"] / dt1        # linha 0 = longe: o chão a afastar-se sobe na BEV
        # rotação: coluna 0 = esquerda da imagem (Y = lat_max); dY = -dcol / ppm
        braco = 0.5 * (p["d_min"] + p["d_max"]) - p["braco"]
        w1 = (c1 / p["ppm"]) / (braco * dt1)
        if len(self._hist) == 3 and 2 * abs(d1) <= p["desloc_max"] * altura:
            b2, t2 = self._hist[0]
            (c2, d2), r2 = cv2.phaseCorrelate(b2, b)
            v2 = -d2 / p["ppm"] / (t - t2)
            if r2 < p["resp_min"] or abs(v1 - v2) > p["concordancia"]:
                return None, r1, None
            v = 0.5 * (v1 + v2)
            w2 = (c2 / p["ppm"]) / (braco * (t - t2))
            w = 0.5 * (w1 + w2) if abs(w1 - w2) < 0.15 else None
        else:
            # deslocamento grande (andar depressa ou poucas imagens por segundo): confirma
            # com a estimativa anterior em vez de com a imagem de há duas
            ant = [va for ta, va in self._aceites if t - ta <= p["validade"]]
            if not ant or abs(v1 - ant[-1]) > p["concordancia"] + 4.0 * dt1:
                return None, r1, None
            v, w = v1, w1
        if (abs(v) < 0.3 and r1 < p["resp_parado"]) or abs(v) > p["v_max"]:
            return None, r1, None
        if w is not None and abs(w) > p["w_max"]:
            w = None
        return float(v), r1, None if w is None else float(w)

    def _bev(self, frame, g, excluir):
        p = self.p
        H, W = frame.shape[:2]
        chave = (W, H, round(g["y_h"], 1), g["f"], g["h"])
        if self._mapas is None or self._mapas[0] != chave:
            xs = np.arange(p["d_max"], p["d_min"], -1.0 / p["ppm"])     # linha 0 = longe
            ys = np.arange(p["lat_max"], -p["lat_max"], -1.0 / p["ppm"])
            xx, yy = np.meshgrid(xs, ys, indexing="ij")
            zc = xx * g["c"] + g["h"] * g["s"]
            mx = (g["cx"] - g["f"] * yy / zc).astype(np.float32)
            my = (g["cy"] + g["f"] * (g["h"] * g["c"] - xx * g["s"]) / zc).astype(np.float32)
            dentro = ((mx >= 0) & (mx <= W - 1) & (my >= 0) & (my <= H - 1)).astype(np.float32)
            jan = cv2.createHanningWindow(mx.shape[::-1], cv2.CV_32F)
            self._mapas = (chave, mx, my, dentro, jan)
            self._hist = []
        _, mx, my, dentro, jan = self._mapas
        cinz = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        bv = cv2.remap(cinz, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        livre = dentro.copy()
        if len(excluir):
            m = np.full((H, W), 255, np.uint8)
            for (x, y, w, h) in excluir:
                mg = 0.15 * w
                m[int(max(0, y)):int(min(H, y + 1.1 * h)), int(max(0, x - mg)):int(min(W, x + w + mg))] = 0
            livre *= cv2.remap(m, mx, my, cv2.INTER_NEAREST, borderValue=255).astype(np.float32) / 255.0
        val = bv[livre > 0]
        if val.size:
            sombra = (bv < p["sombra"] * np.median(val)).astype(np.uint8)
            livre *= 1.0 - cv2.dilate(sombra, np.ones((7, 7), np.uint8)).astype(np.float32)
        peso = cv2.GaussianBlur(livre, (0, 0), 3) * jan
        hp = bv - cv2.GaussianBlur(bv, (0, 0), 3)
        s = np.percentile(np.abs(hp[livre > 0]), 80) + 1e-3 if (livre > 0).any() else 1.0
        return np.tanh(hp / s) * peso
