"""
fusao_lidar.py — junta os objetos do LiDAR traseiro (grupo G04, Velodyne VLP-16) às deteções
da câmara, objeto a objeto.

O que fica de cada sensor (estudado na volta 5 e na geometria das duas instalações):

  DISTÂNCIA   até ao alcance do LiDAR (ROI do G04: 18 m atrás, ±6 m) é a do LiDAR: mede-a
              em metros, ao centímetro. A da câmara (monocular, chão plano) erra ±10-20 %
              e treme com a base da caixa. Mais longe, continua a da câmara (o LiDAR não vê).
  TTC         pela variação dessa distância medida no tempo (a do LiDAR quando há). O
              crescimento da caixa (looming, câmara) passa a só CONFIRMAR.
  CLASSE      a da câmara (o YOLO distingue carro, mota, bicicleta, peão; o LiDAR só
              "peão" ou "veículo" pelas dimensões).
  LADO/FAIXA  a da câmara (as linhas pintadas só ela as vê); a posição lateral do LiDAR
              é mais exata e substitui a da câmara quando há associação.
  SÓ LiDAR    objetos que a câmara não deteta (de noite, à contraluz, muito perto - a
              câmara não vê o chão a menos de ~1,5 m do para-choques): entram como
              obstáculos, com seguimento e TTC próprios.
  SÓ CÂMARA   dentro do alcance do LiDAR e sem confirmação: baixa a confiança (o perigo
              precisa de 5 confirmações seguidas em vez de 2).

ASSOCIAÇÃO: cada objeto do LiDAR (caixa no base_footprint) é projetado na imagem pelo modelo
da câmara (pegada da caixa no chão -> colunas u da imagem). Custo = 1 - sobreposição
horizontal com a caixa da câmara + diferença de distâncias / tolerância (a da câmara erra
mais ao longe). Atribuição gulosa pelo menor custo, com limiares.

SINCRONIZAÇÃO: o LiDAR roda a 10 Hz e a câmara a 15 fps. Usa-se a nuvem mais recente com
menos de `atraso_max` s e compensa-se o movimento do carro nesse intervalo (os objetos
parados ficam no sítio certo; para os que se mexem, o erro é a velocidade relativa x 0,1 s).

Convenções: base_link/base_footprint com x para a FRENTE, y para a ESQUERDA; câmara traseira
em camara_xy, a olhar para trás: X_câmara = cam_x - x, Y_imagem = cam_y - y.
"""
import math

import numpy as np

from .aproximacao import declive_robusto
from .linhas import horizonte_em, img_para_chao, veic_para_img

PARAMS = dict(
    camara_xy=(-0.50, 0.0),     # m: posição da câmara no base_link (CAM_X, CAM_Y)
    alcance=(-18.0, 0.5, -6.0, 6.0),   # ROI do G04 no base_link: x_min, x_max, y_min, y_max
    atraso_max=0.25,            # s: objetos do LiDAR mais velhos do que isto não se usam
    sobrep_min=0.25,            # fração mínima de sobreposição horizontal na imagem
    tol_dist=(2.0, 0.25),       # m: tolerância da distância = max(a, b x distância monocular)
    custo_max=1.6,
    # distância pelos pontos do LiDAR que caem dentro da caixa da câmara, quando o G04 não
    # classificou o objeto (na volta de 21/12: 3 em cada 4 carros perto, sobretudo estacionados
    # em fila, que ele junta ou rejeita pelas dimensões)
    pontos_min=5,               # pontos do grupo escolhido
    salto_grupo=0.8,            # m: intervalo na distância que separa dois objetos
    # seguimento dos objetos só do LiDAR
    gate=2.0,                   # m: associação entre nuvens seguidas
    janela_vel=1.5, min_duracao_vel=0.4,
    vida=0.6,                   # s sem ser visto até ser esquecido
    # nuvem de obstáculos para o estacionamento: o que está acima disto (ramos, tetos) passa
    # por cima do carro (1,61 m de altura)
    # e abaixo do outro são restos do chão que a segmentação deixou passar (no estacionamento de
    # 21/12 davam "obstáculo a 0,9 m" num passeio livre); um lancil também não toca no para-choques
    nuvem_z_min=0.15,
    nuvem_z_max=2.0,            # m acima do chão (base_footprint)
    # "peão" do G04 que a câmara devia ver e não vê: o G04 classifica só pelas dimensões e
    # postes ou pilaretes com a altura de uma pessoa passam por peões. Se o YOLO não vê pessoa
    # nenhuma ali durante n_sem_camara imagens, passa a obstáculo (sem os avisos de peão; o
    # estacionamento continua a contar com ele pela nuvem)
    camara_ve=(2.0, 15.0),      # m (à frente da câmara) onde o YOLO vê bem uma pessoa
    peao_largura_min=0.25,      # m: os ombros de uma pessoa dão mais do que isto, mesmo de lado
    n_sem_camara=8,             # imagens (~0,5 s a 15 fps)
    brilho_min=40.0,            # nível médio (0-255) abaixo do qual a imagem não desmente o LiDAR
)


def caixa_no_chao(obj):
    """Os 4 cantos (x, y) da caixa do objeto do G04, no base_footprint."""
    cx, cy = obj["centro_caixa"][:2]
    dx, dy = obj["dimensoes"][:2]
    c, s = math.cos(obj["yaw"]), math.sin(obj["yaw"])
    cantos = []
    for a, b in ((dx / 2, dy / 2), (dx / 2, -dy / 2), (-dx / 2, -dy / 2), (-dx / 2, dy / 2)):
        cantos.append((cx + a * c - b * s, cy + a * s + b * c))
    return np.array(cantos)


def ler_objetos_g04(info):
    """O JSON de /g04/classificacao (dict já lido) -> lista de objetos com a caixa."""
    objs = []
    for o in (info or {}).get("objetos", []):
        try:
            obj = dict(id=int(o.get("id", -1)), classe=str(o.get("classe", "")),
                       centro_caixa=[float(v) for v in o["centro_caixa"]],
                       dimensoes=[float(v) for v in o["dimensoes"]], yaw=float(o.get("yaw", 0.0)),
                       n_pontos=int(o.get("n_pontos", 0)))
        except (KeyError, TypeError, ValueError):
            continue
        obj["cantos"] = caixa_no_chao(obj)
        objs.append(obj)
    return objs


class FusaoLidar:
    def __init__(self, par=None):
        self.p = dict(PARAMS)
        if par:
            self.p.update(par)
        self.reiniciar()

    def reiniciar(self):
        self._objs, self._t_objs = [], None
        self._nuvem, self._t_nuvem = None, None
        self._trilhos = {}            # id -> dict(x, y, t, hist=[(t, d)], classe, dims)
        self._prox_id = 0

    # ------------------------------------------------------------------ entradas
    def objetos(self, t, objs):
        """Objetos do G04 (lista de ler_objetos_g04) medidos no instante t."""
        self._objs, self._t_objs = list(objs or []), t

    def nuvem(self, t, xyz):
        """Nuvem de obstáculos do G04 (N, 3) no base_footprint, medida em t."""
        self._nuvem, self._t_nuvem = (None if xyz is None else np.asarray(xyz, float)), t

    @property
    def ativo(self):
        return self._t_objs is not None

    # ------------------------------------------------------------------ fusão
    def associar(self, res, g, t, v_ego=None, camara=True):
        """Antes da segurança: escreve em cada grupo da câmara 'dist_lidar', 'lat_lidar' e
        'confirmado', e devolve res['lidar'] = dict(objetos, so_lidar, nuvem_xy, nuvem_z, ativo)."""
        p = self.p
        out = dict(ativo=False, objetos=[], so_lidar=[], nuvem_xy=None, nuvem_z=None, camara=bool(camara))
        for grupo in ("veic", "duas_rodas", "peoes"):
            gr = res.get(grupo)
            if gr:
                n = len(gr.get("bb", []))
                gr["dist_lidar"], gr["lat_lidar"], gr["confirmado"] = [None] * n, [None] * n, [None] * n
        res["lidar"] = out
        # a nuvem de obstáculos (estacionamento) não depende da lista de objetos
        if self._nuvem is not None and self._t_nuvem is not None and abs(t - self._t_nuvem) <= p["atraso_max"]:
            nuv = self._nuvem
            if nuv.shape[1] > 2:
                nuv = nuv[(nuv[:, 2] >= p["nuvem_z_min"]) & (nuv[:, 2] <= p["nuvem_z_max"])]
            out["nuvem_xy"] = nuv[:, :2] - (v_ego * (t - self._t_nuvem) if v_ego else 0.0, 0.0)
            out["nuvem_z"] = nuv[:, 2] if nuv.shape[1] > 2 else None      # altura ao chão
        if self._t_objs is None or abs(t - self._t_objs) > p["atraso_max"]:
            return out
        out["ativo"] = True
        dt = t - self._t_objs
        desloc = 0.0 if v_ego is None else v_ego * dt     # o carro andou: os parados recuam
        cx, cy = p["camara_xy"]
        objs = []
        for o in self._objs:
            cantos = o["cantos"] - (desloc, 0.0)
            X = cx - cantos[:, 0]                          # à frente da câmara (para trás)
            Y = cy - cantos[:, 1]
            near = int(np.argmin(X))
            us = []
            for Xi, Yi in zip(X, Y):
                if Xi > 0.3:
                    us.append(veic_para_img(float(Xi), float(Yi), g)[0])
            u = (min(us), max(us)) if len(us) == len(X) else None     # inteiro à frente da câmara
            em_vista = (camara and o["classe"] == "peao" and u is not None and u[0] >= 0
                        and u[1] <= g["W"] and p["camara_ve"][0] <= X.min() <= p["camara_ve"][1])
            objs.append(dict(o, X=float(X.min()), Y=float(Y.mean()), Y_perto=float(Y[near]), em_vista=em_vista,
                             X_medido=float((cx - o["cantos"][:, 0]).min()),
                             x=float(cantos[:, 0].max()), y=float(cantos[:, 1].mean()),
                             u=(min(us), max(us)) if us else None))
        out["objetos"] = objs
        # posição monocular de cada deteção da câmara (base da caixa no chão)
        mono = {}
        for grupo in ("veic", "duas_rodas", "peoes"):
            for i, bb in enumerate((res.get(grupo) or {}).get("bb", [])):
                mono[(grupo, i)] = _monocular(bb, g)
        # custos câmara x LiDAR
        pares = []
        for grupo in ("veic", "duas_rodas", "peoes"):
            gr = res.get(grupo) or {}
            for i, (x, y, w, h) in enumerate(gr.get("bb", [])):
                d_mono = mono[(grupo, i)][0]
                for j, o in enumerate(objs):
                    if o["u"] is None or (grupo == "peoes") != (o["classe"] == "peao"):
                        continue
                    sob = max(0.0, min(x + w, o["u"][1]) - max(x, o["u"][0]))
                    sob /= max(1.0, min(w, o["u"][1] - o["u"][0]))
                    if sob < p["sobrep_min"]:
                        continue
                    custo = 1.0 - sob
                    if d_mono is not None and math.isfinite(d_mono):
                        tol = max(p["tol_dist"][0], p["tol_dist"][1] * d_mono)
                        custo += abs(d_mono - o["X"]) / tol
                    if custo <= p["custo_max"]:
                        pares.append((custo, grupo, i, j))
        usados_c, usados_l = set(), set()
        for custo, grupo, i, j in sorted(pares):
            if (grupo, i) in usados_c or j in usados_l:
                continue
            usados_c.add((grupo, i))
            usados_l.add(j)
            gr, o = res[grupo], objs[j]
            gr["dist_lidar"][i], gr["lat_lidar"][i], gr["confirmado"][i] = o["X"], o["Y"], True
            o["camara"] = (grupo, i)
        self._distancia_pela_nuvem(res, mono, objs, usados_l, v_ego, t, g)
        # câmara dentro do alcance do LiDAR e sem par: não confirmado
        x0, x1, y0, y1 = p["alcance"]
        for grupo in ("veic", "duas_rodas", "peoes"):
            gr = res.get(grupo) or {}
            for i in range(len(gr.get("bb", []))):
                if gr["confirmado"][i]:
                    continue
                d_mono, l_mono = mono[(grupo, i)]
                if d_mono is None:
                    continue
                xb, yb = cx - d_mono, cy - l_mono
                if x0 + 1.0 <= xb <= x1 and y0 + 0.5 <= yb <= y1 - 0.5:
                    gr["confirmado"][i] = False
        # o que a câmara confirmou deixa de ser "poste": se voltar a ficar só no LiDAR, recomeça
        for j in usados_l:
            for tr in self._trilhos.values():
                if math.hypot(objs[j]["x"] - tr["x"], objs[j]["y"] - tr["y"]) < p["gate"]:
                    tr["sem_cam"], tr["poste"] = 0, False
        # os que só o LiDAR vê: seguimento próprio (os IDs do G04 mudam de nuvem para nuvem)
        out["so_lidar"] = self._seguir(t, [o for j, o in enumerate(objs) if j not in usados_l])
        return out

    def _distancia_pela_nuvem(self, res, mono, objs, usados_l, v_ego, t, g):
        """Deteções da câmara sem par no G04: a distância é a do grupo de pontos do LiDAR dentro
        da caixa que melhor bate com a distância monocular. Acrescenta a usados_l os objetos do
        G04 que são o mesmo (para não aparecerem também como "só LiDAR")."""
        p = self.p
        if self._nuvem is None or self._nuvem.shape[1] < 3 or abs(t - self._t_nuvem) > p["atraso_max"]:
            return
        n = self._nuvem
        n = n[(n[:, 2] >= p["nuvem_z_min"]) & (n[:, 2] <= p["nuvem_z_max"])]
        cx, cy = p["camara_xy"]
        X = cx - (n[:, 0] - (v_ego * (t - self._t_nuvem) if v_ego else 0.0))
        Y = cy - n[:, 1]
        k = X > 0.8
        X, Y, Z = X[k], Y[k], n[k, 2]
        if len(X) < p["pontos_min"]:
            return
        u, v = veic_para_img(X, Y, g, Z)
        for grupo in ("veic", "duas_rodas", "peoes"):
            gr = res.get(grupo) or {}
            for i, (x, y, w, h) in enumerate(gr.get("bb", [])):
                d_mono = mono[(grupo, i)][0]
                if gr["confirmado"][i] or d_mono is None or not math.isfinite(d_mono):
                    continue
                m = np.flatnonzero((u > x + 0.1 * w) & (u < x + 0.9 * w) & (v > y) & (v < y + h))
                if len(m) < p["pontos_min"]:
                    continue
                m = m[np.argsort(X[m])]
                grupos = np.split(m, np.flatnonzero(np.diff(X[m]) > p["salto_grupo"]) + 1)
                tol = max(p["tol_dist"][0], p["tol_dist"][1] * d_mono)
                cortada = y + h >= g["H"] - 3          # a base saiu da imagem: está mais perto
                melhor = None
                for q in grupos:
                    if len(q) < max(p["pontos_min"], 0.15 * len(m)):
                        continue
                    d = float(np.percentile(X[q], 10))
                    erro = max(0.0, d - d_mono) if cortada else abs(d - d_mono)
                    if erro <= tol and (melhor is None or erro < melhor[0]):
                        melhor = (erro, d, q)
                if melhor is None:
                    continue
                _, d, q = melhor
                y0, y1 = np.percentile(Y[q], (5, 95))
                gr["dist_lidar"][i], gr["lat_lidar"][i], gr["confirmado"][i] = d, float(y0 + y1) / 2, True
                for j, o in enumerate(objs):
                    if j not in usados_l and abs(o["X"] - d) < 1.5 and y0 - 1.0 <= o["Y"] <= y1 + 1.0:
                        usados_l.add(j)

    def _seguir(self, t, objs):
        p = self.p
        livres = dict(self._trilhos)
        saida = []
        for o in sorted(objs, key=lambda o: o["X"]):
            melhor, dmin = None, p["gate"]
            for k, tr in livres.items():
                dd = math.hypot(o["x"] - tr["x"], o["y"] - tr["y"])
                if dd < dmin:
                    melhor, dmin = k, dd
            if melhor is None:
                melhor = self._prox_id
                self._prox_id += 1
                tr = dict(hist=[])
            else:
                tr = livres.pop(melhor)
            # a história guarda a distância MEDIDA no instante da nuvem: a mesma nuvem usada em
            # várias imagens (câmara 15 fps, LiDAR 10 Hz) não conta duas vezes na velocidade
            hist = [a for a in tr["hist"] if t - a[0] <= p["janela_vel"]]
            if not hist or self._t_objs > hist[-1][0]:
                hist.append((self._t_objs, o["X_medido"]))
            sem_cam = tr.get("sem_cam", 0) + (1 if o.get("em_vista") else 0)
            poste = tr.get("poste", False) or sem_cam >= p["n_sem_camara"]
            tr = dict(x=o["x"], y=o["y"], t=t, hist=hist, sem_cam=sem_cam, poste=poste)
            self._trilhos[melhor] = tr
            # um "peão" onde a câmara vê bem e não vê ninguém: até se decidir não dá aviso
            o = dict(o, por_confirmar=bool(o.get("em_vista")) and not poste)
            if o["classe"] == "peao" and max(o["dimensoes"][:2]) < p["peao_largura_min"]:
                poste = True              # fino demais: um tubo, um poste, um resto de parede
            if poste:                     # a câmara não vê pessoa nenhuma ali: é um obstáculo
                o = dict(o, classe_g04=o["classe"], classe="obstaculo")
            vrel = None
            if len(hist) >= 4 and hist[-1][0] - hist[0][0] >= p["min_duracao_vel"]:
                vrel = -declive_robusto([a[0] - hist[0][0] for a in hist], [a[1] for a in hist])
            ttc = o["X"] / vrel if vrel is not None and vrel > 0.5 else float("inf")
            saida.append(dict(o, id=melhor, vrel=vrel, ttc=ttc))
        for k in [k for k, tr in self._trilhos.items() if t - tr["t"] > p["vida"]]:
            del self._trilhos[k]
        return saida


def _monocular(bb, g):
    """(X, Y) no chão da base da caixa, pelo modelo da câmara; (None, None) sem chão."""
    x, y, w, h = bb
    if y + h <= horizonte_em(x + w / 2.0, g) + 3:
        return None, None
    X, Y = img_para_chao(x + w / 2.0, min(y + h, g["H"] - 1.0), g)
    return (X, Y) if math.isfinite(X) and X > 0 else (None, None)
