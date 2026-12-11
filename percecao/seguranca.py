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
O PERIGO tem histerese: entra com TTC <= ttc_risco em duas atualizações seguidas e só sai
com TTC > 1,5 x ttc_risco (não pisca).

Lados: numa câmara TRASEIRA a imagem está "espelhada" em relação ao condutor —
a faixa à ESQUERDA da imagem é a faixa à DIREITA do carro. Os avisos usam o lado
do CARRO; os campos internos usam o lado da imagem ('img_esq'/'img_dir').
"""
import math

import numpy as np

from .aproximacao import declive_robusto
from .linhas import PARAMS as PARAMS_LINHAS, chave_ipm, geometria_da_imagem, img_para_chao, lateral_da_linha

PARAMS = dict(
    largura_carro=1.8,      # m (ATLASCAR2 ~1.75 m)
    largura_faixa=3.5,      # m, quando não há linhas para a medir
    dist_seguranca=10.0,    # m: seguidor mais perto do que isto -> "a colar" (sem velocidade)
    vel_ego_kmh=None,       # velocidade fixa do carro (km/h), se não vier em res['ego']
    tempo_seguranca=2.0,    # s (regra dos 2 segundos)
    dist_min_abs=3.0,       # m: distância mínima mesmo devagar
    dist_peao=8.0,          # m: peão atrás, no corredor do carro
    dist_angulo_morto=12.0, # m: veículo na faixa ao lado mais perto do que isto = ocupada
    ttc_risco=1.0,          # s: PERIGO (risco de colisão) só com TTC <= isto
    ttc_mudanca=4.0,        # s: veículo na faixa ao lado com TTC <= isto -> mudar é inseguro
    ttc_marcha_atras=2.0,   # s: obstáculo atrás em marcha-atrás com TTC <= isto -> atenção
    dist_max=80.0,          # m: além disto a distância monocular não vale nada
    janela_vel=2.0,         # s: história da distância para a velocidade de aproximação
    min_duracao_vel=0.4,    # s: duração mínima dessa história
    duracao_ttc_dist=0.8,   # s: história mínima para usar o TTC da distância
    dist_vel_max=25.0,      # m: além disto a distância monocular é ruidosa demais para
                            #   derivar uma velocidade (a 40 m, ±3 m em 0,8 s = ±13 km/h)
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
        self._perigo = {}         # (grupo, id) -> nº de atualizações seguidas com TTC baixo
        self._em_perigo = set()   # objetos em perigo (histerese)
        self._larg = None         # largura da faixa medida (EMA), m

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
        lin = res.get("linhas") or {}
        g = geometria_da_imagem(W, H, lin, self.lp)
        v_ego, fonte_v = self.velocidade_carro(res)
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
            ttc_caixa = list(gr.get("ttc") or [None] * n)
            gr["ttc"] = [INF] * n
            for i, (x, y, w, h) in enumerate(gr["bb"]):
                v = y + h
                if v <= g["y_h"] + 3:                      # acima do horizonte: sem chão
                    continue
                X, Y = img_para_chao(x + w / 2.0, v, g)
                if not np.isfinite(X) or X > p["dist_max"] or X <= 0:
                    continue
                cortada = v >= H - 3                       # sai por baixo: está AINDA mais perto
                borda = x <= 0.01 * W or x + w >= 0.99 * W  # cortada pela borda lateral
                faixa = self._faixa(X, Y, esq, dir_, g)
                oid = gr["id"][i] if i < len(gr.get("id", [])) else -1
                vrel, dur = self._vel(grupo, oid, t, X)
                X = self._suaviza_d(grupo, oid, t, X)
                mov = self._movimento(v_ego, vrel)
                ttc = self._ttc(grupo, ttc_caixa[i], X, vrel, dur, v_ego, mov)
                if vrel is None and _finito(ttc) and ttc > 0 and grupo != "peoes":
                    vrel = X / ttc          # pelo crescimento da caixa: não depende da escala
                gr["dist"][i], gr["lat"][i], gr["faixa"][i] = X, Y, faixa
                gr["vrel"][i], gr["cortada"][i], gr["mov"][i], gr["ttc"][i] = vrel, cortada, mov, ttc
                objs.append(dict(grupo=grupo, i=i, d=X, lat=Y, faixa=faixa, vrel=vrel,
                                 ttc=ttc, cortada=cortada, id=oid, mov=mov, borda=borda))
        self._limpar(t)
        seg = self._resumo(objs, esq, dir_, v_ego)
        seg["v_ego"], seg["fonte_vel"] = v_ego, fonte_v
        seg["chave"] = tuple(lin["chave"]) if lin.get("chave") else \
            chave_ipm(W, H, g["y_h"], self.lp)
        res["seg"] = seg
        return seg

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

    def _vel(self, grupo, oid, t, d):
        """Velocidade de aproximação (m/s, >0 = a aproximar-se) por declive robusto da
        distância numa janela de tempo. Devolve (vrel ou None, duração da história)."""
        p = self.p
        if oid is None or oid < 0:
            return None, 0.0
        hist = [a for a in self._hist.get((grupo, oid), []) if t - a[0] <= p["janela_vel"]]
        hist.append((t, d))
        self._hist[(grupo, oid)] = hist
        dur = hist[-1][0] - hist[0][0]
        if len(hist) < 4 or dur < p["min_duracao_vel"] or d > p["dist_vel_max"]:
            return None, dur
        return -declive_robusto([a[0] - hist[0][0] for a in hist], [a[1] for a in hist]), dur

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

    def _ttc(self, grupo, ttc_caixa, d, vrel, dur, v_ego, mov):
        """TTC final de um objeto: crescimento da caixa x distância x velocidade do carro."""
        p = self.p
        ttc = ttc_caixa if (_finito(ttc_caixa) and ttc_caixa > 0 and grupo != "peoes") else INF
        ttc_d = d / vrel if (vrel is not None and vrel > 0.5 and dur >= p["duracao_ttc_dist"]) else INF
        if _finito(ttc):
            if vrel is not None and vrel < -1.0:
                ttc = INF                     # a distância diz que se afasta: era a caixa
            elif _finito(ttc_d) and 0.5 <= ttc / ttc_d <= 2.0:
                ttc = math.sqrt(ttc * ttc_d)  # concordam: média geométrica
        # em marcha-atrás os obstáculos parados aproximam-se à velocidade do carro
        if v_ego is not None and v_ego < -0.3 and mov in ("parado", ""):
            ttc = min(ttc, d / -v_ego)
        return ttc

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
            self._perigo.pop(k, None)
            self._em_perigo.discard(k)
        for k in [k for k, (_, tk) in self._d.items() if t - tk > 5.0]:
            del self._d[k]

    def _histerese(self, o):
        """Perigo com histerese: entra com TTC <= ttc_risco em 2 atualizações seguidas,
        sai com TTC > 1,5 x ttc_risco."""
        k = (o["grupo"], o["id"])
        lim = self.p["ttc_risco"]
        ttc = o["ttc"]
        if k in self._em_perigo:
            if not (_finito(ttc) and ttc <= 1.5 * lim):
                self._em_perigo.discard(k)
                self._perigo[k] = 0
        elif _finito(ttc) and ttc <= lim:
            self._perigo[k] = self._perigo.get(k, 0) + 1
            if self._perigo[k] >= 2 or o["id"] is None or o["id"] < 0:
                self._em_perigo.add(k)
        else:
            self._perigo[k] = 0
        return k in self._em_perigo

    # ------------------------------------------------------------------
    def _resumo(self, objs, esq, dir_, v_ego):
        p = self.p
        alertas = []
        veics = [o for o in objs if o["grupo"] in ("veic", "duas_rodas")]
        # os parados e os de sentido contrário não seguem o carro. Com o carro a andar para a
        # frente, um veículo ainda sem movimento conhecido e cortado pela borda lateral é um
        # estacionado (ou em sentido contrário) a ser ultrapassado: quem nos ultrapassa vem
        # do meio da imagem e já tem o movimento medido quando lá chega
        a_andar = v_ego is not None and v_ego > 2.0
        moveis = [o for o in veics if o["mov"] not in ("parado", "contrario")
                  and not (a_andar and o["mov"] == "" and o["borda"])]

        # --- distância de segurança: o seguidor = o mais perto na NOSSA faixa ---
        seguidores = sorted((o for o in moveis if o["faixa"] == "ego"), key=lambda o: o["d"])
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
            elif seg["d"] < dist_min or seg["cortada"]:
                estado = "atencao"
                alertas.append(("atencao", f"VEICULO ATRAS A {seg['d']:.0f} m (< {dist_min:.0f} m)"))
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
        livre = min((o["d"] for o in corredor), default=None)
        peoes = [o for o in corredor if o["grupo"] == "peoes" and o["d"] < p["dist_peao"]]
        if peoes:
            alertas.insert(0, ("perigo", f"PEAO ATRAS A {min(o['d'] for o in peoes):.1f} m"))
        marcha_atras = v_ego is not None and v_ego < -0.3
        ttc_ma = None
        if marcha_atras and corredor:
            ttc_ma = min(o["d"] for o in corredor) / -v_ego
            if ttc_ma <= p["ttc_marcha_atras"] and not peoes:
                alertas.append(("atencao", f"MARCHA-ATRAS: OBSTACULO A {livre:.1f} m"))

        tipos = {self.lado_carro("img_esq"): (esq or {}).get("tipo"),
                 self.lado_carro("img_dir"): (dir_ or {}).get("tipo")}
        return dict(seguidor=seg, estado_dist=estado, tipos_linha=tipos, dist_min=dist_min,
                    mudanca=mudanca, alertas=alertas, livre_atras=livre,
                    marcha_atras=marcha_atras, ttc_marcha_atras=ttc_ma,
                    larg_faixa=self._larg or p["largura_faixa"])
