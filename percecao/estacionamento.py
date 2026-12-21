"""
estacionamento.py — assistente de estacionamento em marcha-atrás (como o dos carros de série).

Liga-se sozinho quando o carro anda para trás e mostra, como os sensores de estacionamento:
  - a distância do para-choques ao obstáculo mais perto em 3 SETORES (esquerda, centro,
    direita do carro), com níveis verde / amarelo / vermelho e um BIP cada vez mais rápido
    (contínuo no vermelho);
  - as LINHAS-GUIA do trajeto previsto, que curvam com o ângulo do volante (CAN do G7):
    modelo de bicicleta em torno do eixo de trás, curvatura = tan(ângulo das rodas) / entre-eixos.
    Sem o CAN, o ângulo vem da rotação do carro vista pela câmara (egomovimento.py);
  - a distância ATÉ TOCAR seguindo esse trajeto (o que conta para o "PARE").

De onde vêm os obstáculos (no base_link: x para a frente, y para a esquerda):
  - CÂMARA: os veículos, peões e duas rodas do YOLO, pela base da caixa no chão (o modelo de
    chão plano das linhas);
  - LiDAR (grupo G04): a nuvem de obstáculos (tudo o que não é solo: muros, pilaretes,
    carros), quando houver. É a fonte que vê o que o YOLO não conhece;
  - MEMÓRIA com odometria: a câmara está a 1,45 m de altura e só vê o chão a partir de ~1,5 m
    do para-choques. Um obstáculo visto a 3 m deixa de se ver quando o carro se aproxima. Os
    pontos ficam guardados num referencial fixo ao chão e andam com o carro (velocidade do G7
    ou da câmara; rotação pelo rumo do GNSS, pelo volante ou pela câmara): a distância
    continua a descer até ao toque. Um
    ponto que volte a cair na zona que a sua fonte vê e não seja visto outra vez é apagado.
    As distâncias que vêm só da memória são marcadas como ESTIMADAS.

Testado na volta 5 (11/12/2026): manobras de 360-385 s (junto à carrinha) e 938-973 s (entre
carros). A câmara sozinha não vê muros nem pilaretes (não são classes do YOLO): é o LiDAR que
os dá. A tentativa de os ver pela paralaxe do chão (protótipo) falhou nas manobras reais: o
carro roda ao recuar e o resíduo aparecia nas linhas pintadas e no lancil, não nos obstáculos.
"""
import math

import numpy as np

from .linhas import horizonte_em, img_para_chao, veic_para_img

PARAMS = dict(
    # carro (base_link: centro do retângulo das 4 rodas, como no URDF comum)
    x_para_choques=-1.70,   # m: para-choques de trás (Mitsubishi i-MiEV: 3,40 m, entre-eixos 2,55 m)
    x_eixo_tras=-1.2375,    # m: eixo de trás (URDF do G04)
    entre_eixos=2.55,       # m
    largura=1.50,           # m (largura do carro, sem espelhos)
    margem=0.10,            # m de folga de cada lado para o "vai tocar"
    camara_xy=(-0.50, 0.0), # m: posição da câmara no base_link (CAM_X, CAM_Y do .env)
    # quando ligar
    v_ligar=-0.15,          # m/s: marcha-atrás a partir disto...
    t_ligar=0.3,            # s ...durante este tempo
    v_ligar_visual=-0.35,   # m/s e s: com a velocidade só da câmara exige-se mais. Com o carro parado
    t_ligar_visual=0.8,     #   dentro do edifício (21/12) o ruído dela chegava a -0,2 m/s e ligava-o
    v_desligar=2.0,         # m/s: a andar para a frente mais depressa do que isto -> desliga
    t_manter=15.0,          # s: parado ou devagar, fica ligado até este tempo depois do último recuo
    d_frente=3.0,           # m: sem o sinal da marcha, desliga depois de andar isto para a frente
                            # (as idas para a frente de uma manobra são mais curtas; no bag do G04
                            # ficava ligado a seguir em frente a 1 m/s)
    # níveis (distância do para-choques, m) e bip (período em s; 0 = contínuo)
    d_verde=3.0, d_amarelo=1.5, d_vermelho=0.6,
    bip=dict(verde=0.8, amarelo=0.35, vermelho=0.0),
    canto=0.5,              # m: um setor de canto só conta obstáculos até isto para o lado
    alcance=6.0,            # m: trajeto previsto e obstáculos considerados
    # memória
    vida_camara=12.0,       # s: um ponto da câmara fora da vista vive isto
    vida_lidar=6.0,         # s
    camara_d_max=10.0,      # m (do pé da câmara): até onde a câmara "vê" o chão com confiança
    hfov=66.0,              # graus
    # LiDAR do G04: pose do URDF comum (calibração do G04) para saber o que ele vê. O VLP-16
    # só olha até 15° para baixo: atrás do carro, o chão só aparece a ~2,2 m do para-choques
    # (medido no bag do G04 de 19/11). Mais perto, um obstáculo baixo deixa de ser visto e
    # fica na memória em vez de ser apagado.
    lidar_xyz=(-1.12, 0.45, 1.755),     # m: x, y no base_link; altura ao chão (1,45 + 0,305)
    lidar_rpy=(-0.262, -0.027, 1.7951958020513104),
    lidar_fov_v=(-15.0, 15.0),          # graus (VLP-16)
    lidar_h_min=0.3,                    # m: altura que um obstáculo baixo tem de ter para ser visto
    lidar_alcance_max=15.0,             # m (do base_link)
    max_pontos=4000,
    # um obstáculo a sério dá vários pontos juntos (um pilarete de 10 cm a 6 m: ~10). Os restos do
    # chão que a segmentação do G04 deixa passar vêm soltos
    vizinhos_min=5, raio_vizinhos=0.3,  # pontos (com o próprio) neste raio (m)
)

NIVEIS = ("livre", "verde", "amarelo", "vermelho")
SETORES = ("esquerda", "centro", "direita")


def _rpy_para_matriz(r, p, y):
    """rpy do URDF (eixos fixos X, Y, Z) -> matriz de rotação (sensor -> carro)."""
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return (np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]) @ np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
            @ np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]]))


def _nivel(d, p):
    if d is None:
        return "livre"
    if d <= p["d_vermelho"]:
        return "vermelho"
    if d <= p["d_amarelo"]:
        return "amarelo"
    if d <= p["d_verde"]:
        return "verde"
    return "livre"


class Estacionamento:
    def __init__(self, par=None):
        self.p = dict(PARAMS)
        if par:
            self.p.update(par)
        self.reiniciar()

    def reiniciar(self):
        self.ativo = False
        self._t_recuo = None         # desde quando recua
        self._t_ultimo_recuo = None
        self._t = None
        self._odo = np.zeros(3)      # pose do carro (x, y, rumo) no referencial da memória
        self._pts = np.zeros((0, 2))  # pontos no referencial da memória
        self._info = np.zeros((0, 4))  # (instante, fonte: 0 câmara 1 lidar, vida s, altura m ou nan)
        self._d_frente = 0.0         # m andados para a frente desde o último recuo
        self._rumo_ant = None
        self._cam = (0.0, 0.0)       # posição lateral (m) e guinada (graus) da câmara
        self._d_vis = 3.0            # m (do pé da câmara) onde começa o chão visível

    # ------------------------------------------------------------------
    def atualizar(self, t, res, g, forma, v=None, direcao=None, rumo=None, marcha_atras=None,
                  lidar_xy=None, w=None, lidar_z=None, visual=False):
        """t (s); res = resultado da perceção (já com 'dist'/'lat' da segurança); g = geometria
        das linhas da imagem; forma = (H, W); v = velocidade do carro (m/s, <0 = trás);
        direcao = ângulo das rodas (rad, + esquerda); rumo = rumo do GNSS (rad) para a
        odometria; marcha_atras = sinal do carro (bool) se houver; lidar_xy = pontos de
        obstáculo do LiDAR no base_link (N, 2); lidar_z = a altura de cada um ao chão (N,),
        se houver; w = rotação do carro medida pela câmara (rad/s); visual = v é a estimada
        pela câmara (com mais ruído). Devolve res['estac']."""
        p = self.p
        dt = 0.0 if self._t is None or not (0.0 < t - self._t < 1.0) else t - self._t
        if self._t is not None and t < self._t - 1.0:
            self.reiniciar()
        self._t = t
        self._ligar(t, v, marcha_atras, dt, visual)
        if not self.ativo:
            self._pts, self._info = np.zeros((0, 2)), np.zeros((0, 4))
            self._rumo_ant = None
            return dict(ativo=False)
        self._odometria(dt, v, direcao, rumo, w)
        cam, cam_vida = self._pontos_camara(res, g, forma)
        self._memorizar(t, cam, 0, cam_vida)
        if lidar_xy is not None:            # mesmo vazia: o que o LiDAR deixou de ver sai
            xy = np.asarray(lidar_xy, float).reshape(-1, 2)
            z = np.asarray(lidar_z, float) if lidar_z is not None and len(lidar_z) == len(xy) else None
            juntos = self._sem_soltos(xy[:, :2])
            self._memorizar(t, xy[juntos, :2], 1, alturas=None if z is None else z[juntos])
        pts, info = self._no_carro(), self._info
        estimado = (t - info[:, 0]) > 0.15 if len(info) else np.zeros(0, bool)
        setores = self._setores(pts, estimado)
        trajeto, d_toque, est_toque = self._trajeto(pts, estimado, direcao)
        # o que dispara o bip: o toque no trajeto previsto, ou qualquer coisa já muito perto
        cand = [] if d_toque is None else [d_toque]
        cand += [s["d"] for s in setores.values() if s["d"] is not None and s["d"] <= p["d_vermelho"]]
        d_min = min(cand) if cand else None
        nivel = _nivel(d_min, p)
        bip = p["bip"].get(nivel) if nivel != "livre" else None
        fontes = sorted({"camara" if f == 0 else "lidar" for f in info[:, 1]}) if len(info) else []
        return dict(ativo=True, setores=setores, d_toque=d_toque, toque_estimado=est_toque,
                    d_min=d_min, nivel=nivel, bip=bip, trajeto=trajeto, direcao=direcao,
                    pontos=pts, estimados=estimado, fontes=fontes,
                    x_para_choques=p["x_para_choques"], largura=p["largura"])

    # ------------------------------------------------------------------
    def _sem_soltos(self, xy):
        """Máscara dos pontos do LiDAR com vizinhos suficientes (só perto do carro interessa)."""
        from scipy.spatial import cKDTree
        p = self.p
        m = np.hypot(xy[:, 0] - p["x_para_choques"], xy[:, 1]) <= p["alcance"] + 6
        if m.any():
            q = xy[m]
            m[m] = cKDTree(q).query_ball_point(q, p["raio_vizinhos"], return_length=True) >= p["vizinhos_min"]
        return m

    def _ligar(self, t, v, marcha_atras, dt=0.0, visual=False):
        p = self.p
        v_lig, t_lig = (p["v_ligar_visual"], p["t_ligar_visual"]) if visual else (p["v_ligar"], p["t_ligar"])
        if self.ativo:                 # já ligado: qualquer recuo conta para o manter
            v_lig = p["v_ligar"]
        recua = (marcha_atras is True) or (v is not None and v <= v_lig)
        if recua:
            self._t_recuo = self._t_recuo if self._t_recuo is not None else t
            self._t_ultimo_recuo = t
            self._d_frente = 0.0
            if t - self._t_recuo >= t_lig or marcha_atras is True:
                self.ativo = True
        else:
            self._t_recuo = None
            if v is not None and v > 0:
                self._d_frente += v * dt
        if self.ativo:
            frente = v is not None and v >= p["v_desligar"] and marcha_atras is not True
            velho = self._t_ultimo_recuo is None or t - self._t_ultimo_recuo > p["t_manter"]
            longe = self._d_frente > p["d_frente"] and marcha_atras is not True
            if frente or velho or longe or marcha_atras is False and v is not None and v > 0.5:
                self.ativo = False

    def _odometria(self, dt, v, direcao, rumo, w=None):
        """Integra a pose do carro (x, y, rumo) no referencial da memória. A rotação vem do
        rumo do GNSS, senão da rotação medida pela câmara, senão do modelo do volante."""
        if dt <= 0 or v is None:
            if rumo is not None:
                self._rumo_ant = rumo
            return
        x, y, th = self._odo
        if rumo is not None and self._rumo_ant is not None:
            dth = math.atan2(math.sin(rumo - self._rumo_ant), math.cos(rumo - self._rumo_ant))
        elif w is not None:
            dth = w * dt
        elif direcao is not None:
            dth = v * math.tan(direcao) / self.p["entre_eixos"] * dt
        else:
            dth = 0.0
        self._rumo_ant = rumo
        # o modelo de bicicleta é em torno do eixo de trás: anda-se com esse ponto
        xr = self.p["x_eixo_tras"]
        ds = v * dt
        thm = th + dth / 2.0
        # o base_link está à frente do eixo de trás: compõe a deslocação do eixo + a rotação
        ex, ey = x + xr * math.cos(th), y + xr * math.sin(th)       # eixo de trás no mundo
        ex, ey = ex + ds * math.cos(thm), ey + ds * math.sin(thm)
        th += dth
        self._odo = np.array([ex - xr * math.cos(th), ey - xr * math.sin(th), th])

    def _no_carro(self):
        """Pontos da memória -> base_link atual."""
        if not len(self._pts):
            return np.zeros((0, 2))
        x, y, th = self._odo
        c, s = math.cos(th), math.sin(th)
        d = self._pts - (x, y)
        return np.column_stack([d[:, 0] * c + d[:, 1] * s, -d[:, 0] * s + d[:, 1] * c])

    def _para_memoria(self, xy):
        x, y, th = self._odo
        c, s = math.cos(th), math.sin(th)
        return np.column_stack([x + xy[:, 0] * c - xy[:, 1] * s, y + xy[:, 0] * s + xy[:, 1] * c])

    def _visivel(self, xy, fonte, alturas=None):
        """Que pontos (base_link) caem na zona que a fonte vê agora. LiDAR: um ponto à altura
        z (lidar_h_min se não se souber) vê-se se o raio até ele está no campo vertical."""
        p = self.p
        if fonte == 0:
            cx, cy = p["camara_xy"]
            X, Y = cx - xy[:, 0], cy - xy[:, 1] + self._cam[0]     # a partir da própria câmara
            ang = np.abs(np.degrees(np.arctan2(Y, np.maximum(X, 1e-6))) - self._cam[1])
            return (X >= self._d_vis + 0.3) & (X <= p["camara_d_max"]) & (ang <= p["hfov"] / 2 - 3)
        # o raio do LiDAR até ao ponto, a lidar_h_min do chão, tem de estar no campo vertical
        R = _rpy_para_matriz(*p["lidar_rpy"])
        h = np.full(len(xy), p["lidar_h_min"])
        if alturas is not None:
            h = np.where(np.isfinite(alturas), alturas, h)
        q = (np.column_stack([xy, h]) - np.asarray(p["lidar_xyz"])) @ R
        el = np.degrees(np.arctan2(q[:, 2], np.hypot(q[:, 0], q[:, 1])))
        r = np.hypot(xy[:, 0], xy[:, 1])
        return (el >= p["lidar_fov_v"][0]) & (el <= p["lidar_fov_v"][1]) & (r <= p["lidar_alcance_max"])

    def _memorizar(self, t, novos_xy, fonte, vidas=None, alturas=None):
        p = self.p
        vida = p["vida_camara"] if fonte == 0 else p["vida_lidar"]
        if vidas is None:
            vidas = np.full(len(novos_xy), vida)
        if len(self._pts):
            atuais = self._no_carro()
            da_fonte = self._info[:, 1] == fonte
            idade = t - self._info[:, 0]
            # na zona que a fonte vê, um ponto que não voltou a ser visto (0,3 s) já lá não está
            apagar = da_fonte & ((self._visivel(atuais, fonte, self._info[:, 3]) & (idade > 0.3))
                                 | (idade > self._info[:, 2]))
            # quem está longe do carro já não interessa
            apagar |= np.hypot(atuais[:, 0] - p["x_para_choques"], atuais[:, 1]) > p["alcance"] + 6
            self._pts, self._info = self._pts[~apagar], self._info[~apagar]
        if len(novos_xy):
            if alturas is None:
                alturas = np.full(len(novos_xy), np.nan)
            if fonte == 1:                                # LiDAR: uma amostra por 10 cm, a mais alta
                chave = np.round(novos_xy / 0.1).astype(np.int64)
                _, idx, inv = np.unique(chave, axis=0, return_index=True, return_inverse=True)
                alto = np.full(len(idx), -np.inf)
                np.maximum.at(alto, inv.ravel(), np.where(np.isfinite(alturas), alturas, -np.inf))
                novos_xy, vidas = novos_xy[idx], vidas[idx]
                alturas = np.where(np.isfinite(alto), alto, np.nan)
            self._pts = np.vstack([self._pts, self._para_memoria(novos_xy)])
            self._info = np.vstack([self._info, np.column_stack([np.full(len(novos_xy), t),
                                                                 np.full(len(novos_xy), fonte),
                                                                 vidas[:len(novos_xy)],
                                                                 alturas[:len(novos_xy)]])])
        if len(self._pts) > 1:                           # um ponto por 10 cm (o mais recente)
            chave = np.round(self._pts / 0.1).astype(np.int64)
            ordem = np.argsort(-self._info[:, 0], kind="stable")
            _, idx = np.unique(chave[ordem], axis=0, return_index=True)
            manter = ordem[idx]
            self._pts, self._info = self._pts[manter], self._info[manter]
        if len(self._pts) > p["max_pontos"]:
            mais_recentes = np.argsort(self._info[:, 0])[-p["max_pontos"]:]
            self._pts, self._info = self._pts[mais_recentes], self._info[mais_recentes]

    def _pontos_camara(self, res, g, forma):
        """A base (no chão) de cada agente detetado -> pontos no base_link, e a vida de cada
        ponto na memória. O que se mexe por si (peões, veículos a andar) não fica na memória.

        A linha de baixo da caixa é o ponto do objeto mais perto, mas não a toda a largura da
        caixa: um carro visto de esguelha (estacionado ao lado do caminho) tem a FRENTE (ou a
        traseira) do lado de FORA da caixa; o lado de DENTRO é o fundo do carro, mais longe.
        Projetar a largura toda à distância da base punha o carro dentro do nosso caminho
        (na volta 5 eram estes os alarmes falsos). Por isso:
          - caixa que atravessa o meio da imagem: o objeto está atrás de nós, largura toda;
          - caixa de um lado: só a largura típica do objeto (2 m num carro), a partir da
            aresta de fora;
          - caixa ao LADO do carro (desce até ao fundo da imagem e encosta à borda): é um
            carro paralelo a nós, visto de lado; só uma faixa de 0,5 m junto à aresta de fora;
          - caixa cortada por baixo (mais perto do que o chão visível): só se atravessa o
            meio da imagem; senão está ao lado e já ficou na memória quando se via inteira."""
        p = self.p
        H, W = forma[:2]
        cx, cy = p["camara_xy"]
        self._cam = (g["lateral"], g["guinada"])
        X_vis, _ = img_para_chao(W / 2.0, H - 1.0, g)
        self._d_vis = X_vis if math.isfinite(X_vis) else 3.0
        largura = {"veic": 2.0, "duas_rodas": 0.8, "peoes": 0.6}
        pts, vidas = [], []
        for grupo in ("veic", "duas_rodas", "peoes"):
            gr = res.get(grupo) or {}
            movs = gr.get("mov") or []
            for i, (x, y, w, h) in enumerate(gr.get("bb", [])):
                v = min(y + h, H - 1.0)
                if v <= horizonte_em(x + w / 2.0, g) + 3:
                    continue
                # coluna do eixo do carro à distância da base da caixa (o meio da imagem, com a
                # câmara ao centro e alinhada)
                Xb = img_para_chao(x + w / 2.0, float(v), g)[0]
                u_eixo = veic_para_img(Xb, 0.0, g)[0] if math.isfinite(Xb) else W / 2.0
                meio = x <= u_eixo <= x + w
                cortada = y + h >= H - 3
                if cortada and not meio:
                    continue
                X, Y0 = img_para_chao(float(x), float(v), g)         # aresta esquerda (imagem)
                X1, Y1 = img_para_chao(float(x + w), float(v), g)    # aresta direita
                if not (math.isfinite(X) and 0 < X <= p["camara_d_max"]):
                    continue
                if not meio:                         # só a largura do objeto, a partir de fora
                    lw = largura[grupo]
                    ao_lado = y + h >= 0.93 * H and (x <= 0.06 * W or x + w >= 0.94 * W)
                    if ao_lado:
                        lw = min(lw, 0.5)
                    if x + w / 2.0 < u_eixo:        # à esquerda da imagem: fora = esquerda (Y0)
                        Y1 = max(Y1, Y0 - lw)
                    else:
                        Y0 = min(Y0, Y1 + lw)
                mexe = grupo == "peoes" or (i < len(movs) and movs[i] in ("segue", "contrario"))
                for Y in np.linspace(Y0, Y1, max(2, int(abs(Y0 - Y1) / 0.15) + 1)):
                    pts.append((cx - X, cy - Y))
                    vidas.append(0.5 if mexe else p["vida_camara"])
        if not pts:
            return np.zeros((0, 2)), np.zeros(0)
        return np.array(pts), np.array(vidas)

    # ------------------------------------------------------------------
    def _setores(self, pts, estimado):
        """Distância do para-choques ao obstáculo mais perto em cada setor (lado do CARRO)."""
        p = self.p
        xb, meia = p["x_para_choques"], p["largura"] / 2.0
        out = {s: dict(d=None, nivel="livre", estimado=False) for s in SETORES}
        if not len(pts):
            return out
        atras = pts[:, 0] < xb + 0.05
        lim = {"esquerda": (meia / 3, meia + p["canto"]), "centro": (-meia / 3, meia / 3),
               "direita": (-meia - p["canto"], -meia / 3)}
        for s, (y0, y1) in lim.items():
            m = atras & (pts[:, 1] >= y0) & (pts[:, 1] <= y1) & (xb - pts[:, 0] <= p["alcance"])
            if not m.any():
                continue
            # distância ao troço do para-choques desse setor
            yb = np.clip(pts[m, 1], max(y0, -meia), min(y1, meia))
            d = np.hypot(xb - pts[m, 0], pts[m, 1] - yb)
            k = int(np.argmin(d))
            out[s] = dict(d=float(d[k]), nivel=_nivel(float(d[k]), p), estimado=bool(estimado[m][k]))
        return out

    def _trajeto(self, pts, estimado, direcao, passo=0.05):
        """Trajeto previsto em marcha-atrás (bordas do carro, base_link) e a distância a
        percorrer até o carro tocar num obstáculo (None se não toca até ao alcance)."""
        p = self.p
        L, xr, xb = p["entre_eixos"], p["x_eixo_tras"], p["x_para_choques"]
        meia = p["largura"] / 2.0 + p["margem"]
        kappa = math.tan(direcao) / L if direcao is not None else 0.0
        ss = np.arange(0.0, p["alcance"] + 1e-9, passo)
        # pose do eixo de trás depois de recuar s metros (rumo th = -kappa * s)
        th = -kappa * ss
        if abs(kappa) > 1e-6:
            ex, ey = -np.sin(kappa * ss) / kappa, (1 - np.cos(kappa * ss)) / kappa
        else:
            ex, ey = -ss, np.zeros_like(ss)
        ex = ex + xr
        c, s = np.cos(th), np.sin(th)
        bordas = {}
        for lado, yy in (("esquerda", meia), ("direita", -meia)):
            bx, by = xb - xr, yy                      # canto do para-choques em relação ao eixo
            bordas[lado] = np.column_stack([ex + bx * c - by * s, ey + bx * s + by * c])
        d_toque, est = None, False
        if len(pts):
            perto = np.hypot(pts[:, 0] - xb, pts[:, 1]) <= p["alcance"] + 1.0
            P = pts[perto]
            E = estimado[perto]
            if len(P):
                for i in range(len(ss)):
                    # pontos no referencial do carro nessa pose: dentro do retângulo do carro?
                    dx, dy = P[:, 0] - ex[i], P[:, 1] - ey[i]
                    lx = dx * c[i] + dy * s[i] + xr
                    ly = -dx * s[i] + dy * c[i]
                    dentro = (lx <= xb + 0.02) & (lx >= xb - passo - 0.02) & (np.abs(ly) <= meia)
                    if dentro.any():
                        d_toque, est = float(ss[i]), bool(E[dentro].all())
                        break
        return bordas, d_toque, est
