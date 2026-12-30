"""
seguranca.py — o que o sistema DIZ ao condutor a partir do que deteta.

Responde às colunas do plano de trabalho (grupo G6, Tema 2):
  - Ações de navegação:   DISTÂNCIA DE SEGURANÇA ao veículo de trás; ESTACIONAMENTO
                          (espaço livre atrás + guias de distância no chão)
  - Planeamento:          pode MUDAR DE FAIXA para a esquerda/direita? (faixa ao lado
                          livre? a linha é contínua?)
  - Info. de segurança:   avisos de risco de colisão traseira (TTC), peão atrás,
                          duas-rodas a aproximar-se, veículo no ângulo morto

Como se obtém a DISTÂNCIA só com uma câmara (monocular): o fundo da caixa de um
objeto toca no chão; com o modelo pinhole de chão plano das linhas (horizonte +
altura da câmara + campo de visão) a linha da imagem v corresponde a uma distância
x no chão (é o mesmo modelo do birdsEyeView). É APROXIMADA (depende da altura da
câmara e do horizonte): serve para níveis (perto/longe), não para metrologia.

VELOCIDADE DO CARRO (res['ego']: a verdadeira, de outro sensor, ou a estimada pela
câmara em egomovimento.py). Com ela, cada objeto tem uma velocidade própria
    v_objeto = v_carro + velocidade de aproximação
e classifica-se o seu MOVIMENTO:
  - 'parado'    (estacionado, ou parado como nós): não segue o carro — não conta para a
                distância de segurança, o ângulo morto nem a mudança de faixa (na volta 5,
                quase todos os avisos de ângulo morto eram carros estacionados);
  - 'contrario' (afasta-se mais depressa do que o chão: sentido oposto): idem;
  - 'segue'     (anda no nosso sentido): é com estes que há risco;
  - ''          (ainda não se sabe: objeto novo ou longe): conta, por precaução.
A distância mínima passa a ser a regra dos 2 segundos com a velocidade do seguidor, e em
MARCHA-ATRÁS os obstáculos parados aproximam-se à velocidade do carro: TTC = d / |v|.

TTC: o do crescimento da caixa (aproximacao.py, independente da calibração) cruzado com o
da distância (d / velocidade de aproximação): se a distância diz que o objeto se afasta,
o crescimento da caixa era da deteção e não conta; se os dois concordam, usa-se a média.
O PERIGO tem histerese: entra com TTC <= ttc_risco em três atualizações seguidas e só sai
com TTC > 1,5 x ttc_risco (não pisca).

LiDAR (grupo G04, fusao_lidar.py): quando um objeto da câmara tem par no LiDAR, a distância
e a posição lateral passam a ser as do LiDAR (métricas) e o TTC é o da variação dessa
distância (o crescimento da caixa só confirma). Um objeto dentro do alcance do LiDAR que ele
não confirma precisa de 5 atualizações seguidas para dar PERIGO. Os objetos que só o LiDAR
vê entram também (seguidor, faixa ao lado, corredor de marcha-atrás, peão atrás).

Lados: numa câmara TRASEIRA a imagem está "espelhada" em relação ao condutor —
a faixa à ESQUERDA da imagem é a faixa à DIREITA do carro. Os avisos usam o lado
do CARRO; os campos internos usam o lado da imagem ('img_esq'/'img_dir').
"""
import math
import re

import numpy as np

from .aproximacao import declive_robusto
from .linhas import PARAMS as PARAMS_LINHAS, geometria_da_imagem, horizonte_em, img_para_chao, lateral_da_linha
from .movimento import Movimento

PARAMS = dict(
    largura_carro=1.8,      # m: com os retrovisores (a carroçaria do i-MiEV tem 1,475 m)
    para_choques=0.0,       # m: do pé da câmara ao para-choques de trás. Desconta-se no TTC e no que se
                            #   diz ao condutor (o Pipeline calcula-o de CAM_X)
    largura_faixa=3.5,      # m, quando não há linhas para a medir
    dist_seguranca=10.0,    # m: seguidor mais perto do que isto -> "a colar" (sem velocidade)
    vel_ego_kmh=None,       # velocidade fixa do carro (km/h), se não vier em res['ego']
    tempo_seguranca=2.0,    # s (regra dos 2 segundos)
    dist_min_abs=3.0,       # m: distância mínima mesmo devagar
    dist_peao=8.0,          # m: peão atrás, no corredor do carro
    dist_angulo_morto=12.0, # m: veículo na faixa ao lado mais perto do que isto = ocupada
    ttc_risco=1.0,          # s: PERIGO (risco de colisão) só com TTC <= isto
    dist_parados=25.0,      # m: até aqui, um veículo parado ao lado conta para dizer se a faixa está livre
    ttc_mudanca=4.0,        # s: veículo na faixa ao lado com TTC <= isto -> mudar é inseguro
    ttc_marcha_atras=2.0,   # s: obstáculo atrás em marcha-atrás com TTC <= isto -> atenção
    dist_max=80.0,          # m: além disto a distância monocular não vale nada
    janela_vel=2.0,         # s: história da distância para a velocidade de aproximação
    min_duracao_vel=0.4,    # s: duração mínima dessa história
    vrel_max=25.0,          # m/s: aproximação máxima plausível quando só a caixa a indica
    duracao_ttc_dist=0.8,   # s: história mínima para usar o TTC da distância
    dist_vel_max=25.0,      # m: além disto a distância monocular é ruidosa demais para
                            #   derivar uma velocidade (a 40 m, ±3 m em 0,8 s = ±13 km/h)
    duracao_ttc_lidar=0.5,  # s: história mínima para o TTC da distância do LiDAR
    t_aviso=0.3,            # s: um aviso de atenção só aparece se durar isto (e fica mais isto)
    # Quem vem de trás passa primeiro pela câmara. Um "veículo" que só o LiDAR vê e que não estava
    # perto de um que a câmara viu a andar é uma sebe, um muro ou um carro estacionado que ficou
    # para trás: não é o seguidor nem está no ângulo morto (na volta de 21/12 dava "veículo atrás a
    # 1 m" numa rua vazia). Para o espaço livre atrás continua a contar
    memoria_marcha=2.0,     # s
    # um veículo ao lado, cortado pela borda: quanto temos de andar, com ele sempre ali, para se saber que
    # vem connosco (um estacionado já tinha ficado para trás)
    avanco_ao_lado=8.0,     # m
    movimento=None,         # dict: altera os PARAMS de movimento.py
    v_parado=1.5,           # m/s: |v_objeto| abaixo disto (+25 % de |v_carro|) = parado
    v_contrario=-2.0,       # m/s: v_objeto abaixo disto = sentido contrário
    traseira=True,          # câmara TRASEIRA (imagem espelhada). False p/ vídeos de câmara frontal
)

LADO_CARRO = {"img_esq": "direita", "img_dir": "esquerda"}
INF = float("inf")


def _finito(v):
    return v is not None and math.isfinite(v)


class AnaliseSeguranca:
    def __init__(self, par=None, linhas_params=None):
        self.p = dict(PARAMS)
        if par:
            self.p.update(par)
        self.lp = dict(PARAMS_LINHAS)
        if linhas_params:
            self.lp.update(linhas_params)
        self._hist = {}           # (grupo, id) -> lista de (t, d)
        self._d = {}              # (grupo, id) -> (distância suavizada, t)
        self._perigo = {}         # (grupo, id) -> (nº de atualizações seguidas com TTC baixo, t)
        self._t = 0.0             # instante da imagem atual
        self._em_perigo = set()   # objetos em perigo (histerese)
        self._faixa_ant = {}      # (grupo, id) -> (faixa, t)
        self._mov_ant = {}        # (grupo, id) -> ((mov, vrel), t), medido com a caixa inteira
        self._ao_lado = {}        # (grupo, id) -> (([(t, d)], avanço nosso), t), enquanto cortado pela borda
        self.movimento = Movimento(self.p["movimento"])
        self._avanco = {}         # (grupo, id) -> (metros que andámos desde que o vemos, t)
        self._em_marcha = []      # [(t, X, Y)] dos veículos que a câmara viu a andar connosco
        self._larg = None         # largura da faixa medida (EMA), m
        self._avisos = {}         # tipo -> [desde, último instante, texto, mostrado] (_firmes)

    # ------------------------------------------------------------------
    def velocidade_carro(self, res):
        """(v em m/s ou None, fonte): a de res['ego'] ou a fixa dos parâmetros."""
        ego = res.get("ego") or {}
        if ego.get("v") is not None:
            return float(ego["v"]), ego.get("fonte") or "externa"
        if self.p["vel_ego_kmh"] is not None:
            return self.p["vel_ego_kmh"] / 3.6, "fixa"
        return None, None

    def analisar(self, shape, res, t):
        """Acrescenta a cada grupo 'dist', 'lat', 'faixa', 'vrel', 'cortada', 'mov' e
        devolve o resumo res['seg'] (também guardado em res)."""
        H, W = shape[:2]
        p = self.p
        self._t = t
        lin = res.get("linhas") or {}
        g = geometria_da_imagem(W, H, lin, self.lp)
        v_ego, fonte_v = self.velocidade_carro(res)
        self.movimento.carro(t, v_ego, (res.get("ego") or {}).get("w"))
        esq, dir_ = lin.get("esq"), lin.get("dir")
        div = lin.get("divisoria")
        if div and not (esq or dir_):
            # sem linhas pintadas: a divisória estimada separa a nossa faixa da do lado
            # (tipo "estimada": não é tinta, por isso não proíbe mudar de faixa)
            if np.polyval(div["coef"], 1.0) >= (g["bw"] - 1) / 2.0:
                dir_ = div
            else:
                esq = div

        objs = []
        for grupo in ("veic", "duas_rodas", "peoes"):
            gr = res.get(grupo)
            if not gr:
                continue
            n = len(gr.get("bb", []))
            for chave in ("dist", "lat", "faixa", "vrel", "mov"):
                gr[chave] = [None] * n
            gr["cortada"] = [False] * n
            gr["fonte_dist"] = [None] * n
            ttc_caixa = list(gr.get("ttc") or [None] * n)
            gr["ttc"] = [INF] * n
            d_lidar = gr.get("dist_lidar") or [None] * n
            l_lidar = gr.get("lat_lidar") or [None] * n
            confirmado = gr.get("confirmado") or [None] * n
            for i, (x, y, w, h) in enumerate(gr["bb"]):
                v = y + h
                if d_lidar[i] is not None:                 # distância medida pelo LiDAR
                    X, Y, fonte = float(d_lidar[i]), float(l_lidar[i]), "lidar"
                else:
                    if v <= horizonte_em(x + w / 2.0, g) + 3:   # acima do horizonte: sem chão
                        continue
                    X, Y = img_para_chao(x + w / 2.0, v, g)
                    fonte = "camara"
                if not np.isfinite(X) or X > p["dist_max"] or X <= 0:
                    continue
                cortada = v >= H - 3 and fonte == "camara"  # sai por baixo: está AINDA mais perto
                borda = x <= 0.01 * W or x + w >= 0.99 * W  # cortada pela borda lateral
                faixa = self._faixa(X, Y, esq, dir_, g)
                oid = gr["id"][i] if i < len(gr.get("id", [])) else -1
                if oid is not None and oid >= 0:
                    # a sair pela borda lateral só se vê um canto, que parece mais ao centro: quem
                    # estava na faixa ao lado continua lá (não passa a "veículo atrás")
                    ant = self._faixa_ant.get((grupo, oid))
                    if borda and faixa == "ego" and ant and 0 <= t - ant[1] < 0.6 and ant[0] in ("img_esq", "img_dir"):
                        faixa = ant[0]
                    self._faixa_ant[(grupo, oid)] = (faixa, t)
                # quanto andámos desde que o vemos: um estacionado fica esse tanto para trás
                avanco, ta = self._avanco.get((grupo, oid), (0.0, t))
                avanco += max(v_ego or 0.0, 0.0) * max(t - ta, 0.0)
                if oid is not None and oid >= 0:
                    self._avanco[(grupo, oid)] = (avanco, t)
                # parado ou em movimento, pela posição da caixa no chão (movimento.py)
                no_chao = ""
                if grupo != "peoes" and oid is not None and oid >= 0:
                    u = x + w / 2.0
                    xc, yc = img_para_chao(u, v, g) if v > horizonte_em(u, g) + 3 else (0.0, 0.0)
                    no_chao = self.movimento.objeto(
                        (grupo, oid), xc, yc, h, v_ego, g["f"] * g["h"],
                        medir=not borda and v < H - 3 and bool(np.isfinite(xc)))
                # cortado pela borda, com o nosso carro a andar: o pedaço que se vê muda de imagem para
                # imagem e "acompanha-nos", e um estacionado parecia vir connosco (_cortado). Na nossa
                # faixa, só para quem nunca se viu inteiro: um seguidor colado continua a ser medido
                if (borda and v_ego is not None and v_ego > 0.8
                        and (faixa != "ego" or (grupo, oid) not in self._mov_ant)):
                    mov, vrel = self._cortado((grupo, oid), t, X, v_ego)
                    dur = 0.0
                else:
                    self._ao_lado.pop((grupo, oid), None)
                    vrel, dur = self._vel(grupo, oid, t, X, fonte)
                    mov = self._movimento(v_ego, vrel)
                    if grupo != "peoes":        # a aproximação só serve de recurso, e para "parado"
                        mov = no_chao or (mov if mov == "parado" else "")
                    if mov == "parado" and grupo != "peoes" and (vrel or 0.0) > 0.5 and (v_ego or 0.0) > 1.5:
                        mov = ""                # nós a andar para a frente e ele a aproximar-se: não está parado
                        self._mov_ant.pop((grupo, oid), None)
                    if oid is not None and oid >= 0 and mov:
                        self._mov_ant[(grupo, oid)] = ((mov, vrel), t)
                    elif not mov:               # já longe demais para medir: há pouco estava parado
                        ant = self._mov_ant.get((grupo, oid))
                        if ant is not None and ant[0][0] == "parado" and 0 <= t - ant[1] < 2.0:
                            mov = "parado"
                if fonte == "camara":
                    X = self._suaviza_d(grupo, oid, t, X)
                ttc = self._ttc(grupo, ttc_caixa[i], X, vrel, dur, v_ego, mov, fonte, Y)
                if vrel is None and _finito(ttc) and ttc > 0 and grupo != "peoes":
                    vrel = X / ttc          # pelo crescimento da caixa: não depende da escala
                ttc = self._ao_para_choques(ttc, X)
                gr["dist"][i], gr["lat"][i], gr["faixa"][i] = X, Y, faixa
                gr["vrel"][i], gr["cortada"][i], gr["mov"][i], gr["ttc"][i] = vrel, cortada, mov, ttc
                gr["fonte_dist"][i] = fonte
                objs.append(dict(grupo=grupo, i=i, d=X, lat=Y, faixa=faixa, vrel=vrel,
                                 ttc=ttc, cortada=cortada, id=oid, mov=mov, borda=borda,
                                 fonte=fonte, confirmado=confirmado[i], avanco=avanco))
                if grupo != "peoes" and mov == "segue":
                    self._em_marcha.append((t, X, Y))
        self._em_marcha = [a for a in self._em_marcha if 0 <= t - a[0] <= p["memoria_marcha"]]
        # objetos que só o LiDAR vê (seguimento e velocidade em fusao_lidar.py)
        lidar = res.get("lidar") or {}
        for k, o in enumerate(lidar.get("so_lidar", [])):
            X, Y = o["X"], o["Y"]
            if not (0 < X <= p["dist_max"]) or o["classe"] not in ("peao", "veiculo"):
                continue                  # obstáculos (postes...) são do estacionamento
            faixa = self._faixa(X, Y, esq, dir_, g)
            mov = self._movimento(v_ego, o.get("vrel"))
            ttc = o.get("ttc", INF)
            if (v_ego is not None and v_ego < -0.3 and mov in ("parado", "")
                    and abs(Y) < p["largura_carro"] / 2.0 + 0.3):
                ttc = min(ttc, X / -v_ego)
            ttc = self._ao_para_choques(ttc, X)
            o.update(faixa=faixa, mov=mov, ttc=ttc, d=X, lat=Y)
            objs.append(dict(grupo="lidar_peao" if o["classe"] == "peao" else "lidar_veic", i=k,
                             d=X, lat=Y, faixa=faixa, vrel=o.get("vrel"), ttc=ttc, cortada=False,
                             id=o["id"], mov=mov, borda=False, fonte="lidar", confirmado=True,
                             conhecido=not lidar.get("camara", False) or any(
                                 math.hypot(X - a[1], Y - a[2]) < 4.0 for a in self._em_marcha),
                             por_confirmar=o.get("por_confirmar", False)))
        self._limpar(t)
        seg = self._resumo(objs, esq, dir_, v_ego)
        seg["alertas"] = self._firmes(seg["alertas"], t)
        seg["v_ego"], seg["fonte_vel"] = v_ego, fonte_v
        seg["centro_faixa_img"] = self._centro_faixa(esq, dir_, g)
        seg["n_lidar"] = sum(1 for o in objs if o.get("fonte") == "lidar")
        seg["chave"] = tuple(lin["chave"]) if lin.get("chave") else \
            g["chave"]
        res["seg"] = seg
        return seg

    def _firmes(self, alertas, t):
        """Os avisos de atenção sem os que piscam: só aparece o que dura t_aviso, e fica outro tanto
        depois de acabar. Os de perigo passam logo (o do TTC já tem a sua confirmação)."""
        d = self.p["t_aviso"]
        vistos = set()
        for nivel, txt in alertas:
            if nivel == "perigo":
                continue
            k = re.sub(r"[\d.,]+", "#", txt)
            vistos.add(k)
            a = self._avisos.get(k)
            if a is None or t < a[1]:
                a = self._avisos[k] = [t, t, txt, False]
            a[1], a[2] = t, txt
            a[3] = a[3] or t - a[0] >= d
        for k in [k for k, a in self._avisos.items() if k not in vistos and not 0 <= t - a[1] <= d]:
            del self._avisos[k]
        return [a for a in alertas if a[0] == "perigo"] + [("atencao", a[2]) for a in self._avisos.values() if a[3]]

    def lado_carro(self, lado_img):
        """'img_esq'/'img_dir' -> 'direita'/'esquerda' do CARRO (trocado se traseira)."""
        if self.p["traseira"]:
            return LADO_CARRO[lado_img]
        return {"img_esq": "esquerda", "img_dir": "direita"}[lado_img]

    # ------------------------------------------------------------------
    def _faixa(self, X, Y, esq, dir_, g):
        """Em que faixa está o objeto: 'ego' | 'img_esq' | 'img_dir' | 'fora'."""
        ye = lateral_da_linha(esq, X, g) if esq else None
        yd = lateral_da_linha(dir_, X, g) if dir_ else None
        if ye is not None and yd is not None and ye > yd:
            larg = ye - yd
            if 2.4 < larg < 5.0:                          # medição plausível -> aprende
                self._larg = larg if self._larg is None else 0.9 * self._larg + 0.1 * larg
        L = self._larg or self.p["largura_faixa"]
        if ye is None and yd is None:
            ye, yd = L / 2.0, -L / 2.0
        elif ye is None:
            ye = yd + L
        elif yd is None:
            yd = ye - L
        if yd <= Y <= ye:
            return "ego"
        if ye < Y <= ye + L:
            return "img_esq"
        if yd - L <= Y < yd:
            return "img_dir"
        return "fora"

    def _centro_faixa(self, esq, dir_, g, x=6.0):
        """Posição lateral (m, + = esquerda da imagem) do centro da faixa do carro, a x m."""
        L = self._larg or self.p["largura_faixa"]
        ye = lateral_da_linha(esq, x, g) if esq else None
        yd = lateral_da_linha(dir_, x, g) if dir_ else None
        if ye is not None and yd is not None:
            return (ye + yd) / 2.0
        if ye is not None:
            return ye - L / 2.0
        if yd is not None:
            return yd + L / 2.0
        return None

    def _vel(self, grupo, oid, t, d, fonte="camara"):
        """Velocidade de aproximação (m/s, >0 = a aproximar-se) por declive robusto da
        distância numa janela de tempo. Devolve (vrel ou None, duração da história).
        As histórias da câmara e do LiDAR são separadas (misturá-las dava saltos)."""
        p = self.p
        if oid is None or oid < 0:
            return None, 0.0
        chave = (grupo, oid) if fonte == "camara" else (grupo, oid, fonte)
        hist = [a for a in self._hist.get(chave, []) if t - a[0] <= p["janela_vel"]]
        hist.append((t, d))
        self._hist[chave] = hist
        dur = hist[-1][0] - hist[0][0]
        if len(hist) < 4 or dur < p["min_duracao_vel"] or (fonte == "camara" and d > p["dist_vel_max"]):
            return None, dur
        return -declive_robusto([a[0] - hist[0][0] for a in hist], [a[1] for a in hist]), dur

    def _cortado(self, chave, t, d, v_ego):
        """(movimento, velocidade de aproximação) de um veículo ao lado cortado pela borda: o que se
        mediu enquanto a caixa esteve inteira (quem ultrapassa vem do meio da imagem) ou, se nunca
        esteve, o declive da distância no último segundo, só depois de termos andado `avanco_ao_lado`
        com ele sempre ali (o seguidor troca de número entre estacionados seguidos)."""
        if chave[1] is None or chave[1] < 0:
            return "", None
        (hist, avanco), ta = self._ao_lado.get(chave, (([], 0.0), t))
        avanco += v_ego * max(t - ta, 0.0)
        hist = [a for a in hist if t - a[0] <= 1.0] + [(t, d)]
        self._ao_lado[chave] = ((hist, avanco), t)
        ant = self._mov_ant.get(chave)
        if ant is not None and t - ant[1] < 1.0:
            self._mov_ant[chave] = (ant[0], t)            # vale enquanto não se perder de vista
            return ant[0]
        if avanco >= self.p["avanco_ao_lado"] and len(hist) >= 4:
            vrel = -declive_robusto([a[0] - hist[0][0] for a in hist], [a[1] for a in hist])
            return self._movimento(v_ego, vrel), vrel
        return "", None

    def _movimento(self, v_ego, vrel):
        """'parado' | 'contrario' | 'segue' | '' (sem a velocidade do carro ou do objeto)."""
        if v_ego is None or vrel is None:
            return ""
        v_obj = v_ego + vrel
        if abs(v_obj) < self.p["v_parado"] + 0.25 * abs(v_ego):
            return "parado"
        if v_obj < self.p["v_contrario"]:
            return "contrario"
        return "segue"

    def _ttc(self, grupo, ttc_caixa, d, vrel, dur, v_ego, mov, fonte="camara", lat=0.0):
        """TTC final de um objeto: crescimento da caixa x distância x velocidade do carro."""
        p = self.p
        ttc = ttc_caixa if (_finito(ttc_caixa) and ttc_caixa > 0 and grupo != "peoes") else INF
        if vrel is None and _finito(ttc) and d / ttc > p["vrel_max"]:
            ttc = INF                         # impossível: a caixa cresceu por o objeto se destapar
        ttc_d = d / vrel if (vrel is not None and vrel > 0.5 and dur >= p["duracao_ttc_dist"]) else INF
        if fonte == "lidar" and vrel is not None and dur >= p["duracao_ttc_lidar"]:
            # distância métrica: o TTC é d / velocidade de aproximação; a caixa só confirmava
            ttc = d / vrel if vrel > 0.3 else INF
        elif _finito(ttc):
            if vrel is not None and vrel < -1.0:
                ttc = INF                     # a distância diz que se afasta: era a caixa
            elif _finito(ttc_d) and 0.5 <= ttc / ttc_d <= 2.0:
                ttc = math.sqrt(ttc * ttc_d)  # concordam: média geométrica
        # em marcha-atrás os obstáculos parados NO CORREDOR do carro aproximam-se à velocidade
        # do carro (os de lado não: o carro passa por eles)
        if (v_ego is not None and v_ego < -0.3 and mov in ("parado", "")
                and abs(lat) < p["largura_carro"] / 2.0 + 0.3):
            ttc = min(ttc, d / -v_ego)
        return ttc

    def _folga(self, d):
        """Do para-choques, não da câmara (que está mais à frente)."""
        return max(0.0, d - self.p["para_choques"])

    def _ao_para_choques(self, ttc, d):
        """O TTC medido até à câmara -> até ao para-choques, onde o embate acontece antes."""
        return ttc * self._folga(d) / d if _finito(ttc) else ttc

    def _suaviza_d(self, grupo, oid, t, d):
        """Distância suavizada por objeto: a base da caixa treme alguns píxeis, o que ao
        longe são metros. Mais suavização longe (onde o ruído é maior) do que perto."""
        if oid is None or oid < 0:
            return d
        ant = self._d.get((grupo, oid))
        if ant is not None and t - ant[1] < 0.5 and abs(d - ant[0]) < 0.4 * max(ant[0], 5.0):
            a = 0.5 if d < 10 else 0.25
            d = a * d + (1 - a) * ant[0]
        self._d[(grupo, oid)] = (d, t)
        return d

    def _limpar(self, t):
        for k in [k for k, h in self._hist.items() if t - h[-1][0] > 5.0]:
            del self._hist[k]
        for k in [k for k, (_, tk) in self._perigo.items() if t - tk > 5.0]:
            del self._perigo[k]
            self._em_perigo.discard(k)
        for guardado in (self._d, self._faixa_ant, self._mov_ant, self._ao_lado, self._avanco):
            for k in [k for k, (_, tk) in guardado.items() if t - tk > 5.0]:
                del guardado[k]

    def _histerese(self, o):
        """Perigo com histerese: entra com TTC <= ttc_risco em 3 atualizações seguidas,
        sai com TTC > 1,5 x ttc_risco."""
        k = (o["grupo"], o["id"])
        lim = self.p["ttc_risco"]
        ttc = o["ttc"]
        n = self._perigo.get(k, (0, 0.0))[0]
        if k in self._em_perigo:
            if not (_finito(ttc) and ttc <= 1.5 * lim):
                self._em_perigo.discard(k)
                n = 0
        elif _finito(ttc) and ttc <= lim:
            n += 1
            # dentro do alcance do LiDAR e sem confirmação dele: mais confirmações
            precisa = 5 if o.get("confirmado") is False else 3
            if n >= precisa:
                self._em_perigo.add(k)
        else:
            n = 0
        self._perigo[k] = (n, self._t)
        return k in self._em_perigo

    # ------------------------------------------------------------------
    def _resumo(self, objs, esq, dir_, v_ego):
        p = self.p
        alertas = []
        veics = [o for o in objs if o["grupo"] in ("veic", "duas_rodas", "lidar_veic")]
        # os parados e os de sentido contrário não seguem o carro. Com o carro a andar para a
        # frente, um veículo ainda sem movimento conhecido e cortado pela borda lateral é um
        # estacionado (ou em sentido contrário) a ser ultrapassado: quem nos ultrapassa vem
        # do meio da imagem e já tem o movimento medido quando lá chega
        a_andar = v_ego is not None and v_ego > 0.5
        # Nas faixas ao lado, sem movimento medido só conta o que se está a aproximar: um carro
        # que aparece já perto, com o nosso a andar, veio da frente (está parado e fomos nós que
        # o passámos). E o que fica rapidamente para trás também não impede a mudança.
        # Na nossa faixa, ao longe, espera-se por termos andado `avanco_ao_lado` com ele lá: numa fila
        # de estacionados o seguidor vai dando números novos, e cada um parecia um veículo atrás.
        def a_passar(o):
            if not a_andar or (o["faixa"] == "ego" and (
                    o["mov"] or (o["d"] > 15.0 and o.get("avanco", np.inf) >= p["avanco_ao_lado"]))):
                return False
            if o["mov"] == "":
                return not (_finito(o["ttc"]) and o["ttc"] <= p["ttc_mudanca"])
            return o["vrel"] is not None and o["vrel"] < -max(1.0, 0.25 * v_ego)
        moveis = [o for o in veics if o["mov"] not in ("parado", "contrario") and not a_passar(o)
                  and not (a_andar and o["mov"] == "" and o["borda"]) and o.get("conhecido", True)]

        # --- distância de segurança: o seguidor = o mais perto na NOSSA faixa ---
        atras = moveis
        if v_ego is not None and abs(v_ego) < 0.5:
            # nós parados (semáforo, passadeira): quem parou atrás de nós continua a ser o seguidor
            atras = moveis + [o for o in veics if o["mov"] == "parado" and not o["borda"]]
        seguidores = sorted((o for o in atras if o["faixa"] == "ego"), key=lambda o: o["d"])
        seg = seguidores[0] if seguidores else None
        estado = "livre"
        dist_min = p["dist_seguranca"]
        if seg is not None:
            if v_ego is not None:                          # regra dos 2 s (vel. do seguidor)
                v_seg = max(0.0, v_ego + (seg["vrel"] or 0.0))
                dist_min = max(p["dist_min_abs"], p["tempo_seguranca"] * v_seg)
            em_perigo = self._histerese(seg)
            if em_perigo:
                estado = "perigo"
                ttc = seg["ttc"]
                alertas.append(("perigo", "RISCO DE COLISAO TRASEIRA" +
                                (f"  TTC {ttc:.1f} s" if _finito(ttc) else "")))
            elif self._folga(seg["d"]) < dist_min or seg["cortada"]:
                estado = "atencao"
                alertas.append(("atencao", f"VEICULO ATRAS A {self._folga(seg['d']):.0f} m (< {dist_min:.0f} m)"))
            else:
                estado = "ok"
        for o in veics:                                   # a histerese dos outros também anda
            if o is not seg:
                self._histerese(o)

        # --- mudança de faixa (lado do CARRO) ---
        mudanca = {}
        for lado_img, linha in (("img_esq", esq), ("img_dir", dir_)):
            lado = self.lado_carro(lado_img)
            ocup = [o for o in moveis if o["faixa"] == lado_img and (
                o["d"] < p["dist_angulo_morto"] or o["cortada"] or
                (_finito(o["ttc"]) and o["ttc"] <= p["ttc_mudanca"]))]
            if ocup:
                o = min(ocup, key=lambda o: o["d"])
                mudanca[lado] = ("ocupado", f"veiculo a {o['d']:.0f} m")
                if o["d"] < 0.6 * p["dist_angulo_morto"] or o["cortada"]:
                    alertas.append(("atencao", f"VEICULO NO ANGULO MORTO ({lado.upper()})"))
            elif linha is not None and linha.get("tipo") == "continua":
                mudanca[lado] = ("proibido", "linha continua")
            else:
                mudanca[lado] = ("livre", "")

        # --- duas rodas a aproximar-se (vulneráveis, difíceis de ver nos espelhos) ---
        for o in moveis:
            if o["grupo"] == "duas_rodas" and o["d"] < 20 and (o["vrel"] or 0) > 1.0:
                alertas.append(("atencao", f"DUAS RODAS A APROXIMAR-SE ({o['d']:.0f} m)"))
                break

        # --- estacionamento / marcha-atrás: o que está no corredor do carro ---
        meia = p["largura_carro"] / 2.0 + 0.3
        corredor = [o for o in objs if abs(o["lat"]) < meia]
        folga = lambda o: self._folga(o["d"])
        livre = min((folga(o) for o in corredor), default=None)
        # um peão que fica para trás com o carro a andar para a frente não está em perigo
        a_afastar = lambda o: a_andar and o["vrel"] is not None and o["vrel"] < -0.3
        peoes = [o for o in corredor if o["grupo"] in ("peoes", "lidar_peao") and folga(o) < p["dist_peao"]
                 and not o.get("por_confirmar") and not a_afastar(o)]
        if peoes:
            alertas.insert(0, ("perigo", f"PEAO ATRAS A {min(folga(o) for o in peoes):.1f} m"))
        marcha_atras = v_ego is not None and v_ego < -0.3
        ttc_ma = None
        if marcha_atras and corredor:
            ttc_ma = livre / -v_ego
            if ttc_ma <= p["ttc_marcha_atras"] and not peoes:
                alertas.append(("atencao", f"MARCHA-ATRAS: OBSTACULO A {livre:.1f} m"))

        tipos = {self.lado_carro("img_esq"): (esq or {}).get("tipo"),
                 self.lado_carro("img_dir"): (dir_ or {}).get("tipo")}
        if seg is not None:
            seg = dict(seg, d=folga(seg))
        amarelas = {self.lado_carro(l) for l, linha in (("img_esq", esq), ("img_dir", dir_)) if (linha or {}).get("amarela")}
        # veículos parados numa faixa ao lado: não vêm contra nós, mas a fila pode continuar à nossa frente
        parados = {self.lado_carro(o["faixa"]) for o in veics if o["mov"] == "parado"
                   and o["faixa"] in ("img_esq", "img_dir") and o["d"] < p["dist_parados"]}
        return dict(seguidor=seg, estado_dist=estado, tipos_linha=tipos, amarelas=amarelas, parados=parados, dist_min=dist_min,
                    mudanca=mudanca, alertas=alertas, livre_atras=livre,
                    marcha_atras=marcha_atras, ttc_marcha_atras=ttc_ma,
                    larg_faixa=self._larg or p["largura_faixa"], larg_medida=self._larg)
