"""
pipeline.py — o processamento de UMA imagem, de ponta a ponta.

É o núcleo partilhado por:
  - a aplicação off-line (main.py: vídeo / pasta / rosbag -> player, CSV, gráficos)
  - o nó ROS 2 (src/va_g06: subscreve a câmara, publica deteções e a grelha local)

    pipe = Pipeline(Config(...))
    res  = pipe.processar(frame_bgr, t)      # t em segundos (tempo da imagem)
    linha_csv = pipe.estatisticas(res, idx)  # resumo dessa frame

res é um dict com os grupos 'veic', 'duas_rodas', 'peoes', 'sinais' (caixas, IDs,
distância, faixa, TTC, movimento), 'linhas' (faixa + marcações no pavimento), 'ego'
(velocidade do carro e de onde vem), 'seg' (avisos de segurança) e 'sinais_vistos'
(memória dos últimos sinais).

Velocidade do carro: pipe.velocidade(v_ms) com a velocidade verdadeira (CAN, odometria,
GPS de outro grupo); enquanto não houver (ou com velocidade(None)), a estimada pela
câmara (egomovimento.py).

Parte 2 (integração com os grupos G7 e G04):
  pipe.navegacao(pose=(lat, lon, rumo ENU), direcao=ângulo das rodas, marcha_atras=bool,
                 pisca='esquerda'|'direita'|None)        <- GNSS/INS e CAN do G7
  pipe.lidar(t, objetos=[...], nuvem=xyz)                <- objetos e obstáculos do G04
e o res ganha 'lidar' (fusão objeto a objeto, fusao_lidar.py), 'nav' (percurso para o
minimapa, localizacao.py), 'estac' (assistente de estacionamento em marcha-atrás,
estacionamento.py) e 'manobras' (candidatas de mudança de faixa em Frenet, manobras.py).
"""
import os
from dataclasses import dataclass, field, replace

import numpy as np


@dataclass
class Config:
    modelo: str = "modelos/yolo11m.pt"       # YOLO (veículos/duas rodas/peões)
    imgsz: int = 1280
    conf: float = 0.25
    usar_track: bool = True          # ByteTrack (IDs estáveis) — preciso para o TTC
    estabilizar: bool = True         # caixas suavizadas no tempo PARA O DESENHO (estabilizar.py)
    linhas: bool = True
    linhas_params: dict = field(default_factory=dict)
    sinais_det: str = "modelos/sinais_det.pt"
    sinais_cls: str = "modelos/sinais_cls.pt"
    sinais_pt: str = "modelos/sinais_pt_cls.pt"   # sinais PORTUGUESES (treino/sinais_pt.py)
    sinais_classico: bool = True     # se não houver modelos treinados
    # legenda "Orbbec RGB" que a gravação da câmara escreve no canto superior esquerdo
    # (x0, y0, x1, y1 em frações da imagem). As letras ("O", "bb") eram lidas como sinais
    # redondos e como STOP: na volta real, 30 dos 146 sinais "vistos" eram letras da legenda.
    # Só nas imagens de 480 linhas dessa gravação: as do usb_cam (720) não têm legenda. None = nunca
    zona_legenda: tuple = (0.0, 0.0, 0.30, 0.105)
    ttc: bool = True
    ego_visual: bool = True          # velocidade do carro pela câmara quando não vem de fora
    ego_params: dict = field(default_factory=dict)
    limiar_risco: float = 1.0        # TTC (s): perigo se TTC <= isto
    seguranca: bool = True
    seguranca_params: dict = field(default_factory=dict)
    # parte 2
    camara_xy: tuple = (-0.50, 0.0)  # m: posição da câmara no base_link (CAM_X, CAM_Y); os
                                     # ângulos vão em linhas_params (percecao/montagem.py)
    lidar_params: dict = field(default_factory=dict)
    estacionamento: bool = True      # assistente de estacionamento em marcha-atrás
    estacionamento_params: dict = field(default_factory=dict)
    manobras: bool = True            # candidatas de mudança de faixa (Frenet)
    manobras_params: dict = field(default_factory=dict)
    rota: str = ""                   # CSV lat,lon (va_g07.rota): a estrada das manobras
    dispositivo: str = None          # None = automático (GPU se houver); "cpu", "0", ...


class Pipeline:
    def __init__(self, cfg=None, log=print):
        from . import detecao

        cfg = cfg or Config()
        # a geometria do chão mede y a partir do EIXO do carro (a posição lateral da câmara entra
        # na projeção): para o resto do código a origem é (CAM_X, 0)
        lp = dict(cfg.linhas_params or {})
        lp.setdefault("lateral", float(cfg.camara_xy[1]))
        self.cfg = cfg = replace(cfg, linhas_params=lp)
        self.origem_chao = (float(cfg.camara_xy[0]), 0.0)
        self.log = log
        self.det = detecao.Detetor(cfg.modelo, conf=cfg.conf, imgsz=cfg.imgsz,
                                   usar_track=cfg.usar_track, dispositivo=cfg.dispositivo, log=log)

        self.rec_sinais = None
        if cfg.sinais_det and _ponteiro_lfs(cfg.sinais_det):
            log(f"AVISO: {cfg.sinais_det} é um ponteiro do Git LFS, não o modelo (falta "
                "'git lfs pull' antes do 'docker compose build'): sinais pelo detetor clássico")
        elif cfg.sinais_det and os.path.isfile(cfg.sinais_det):
            from .sinais_treinados import ReconhecedorSinais
            self.rec_sinais = ReconhecedorSinais(cfg.sinais_det, cfg.sinais_cls, cfg.sinais_pt,
                                                 imgsz=cfg.imgsz, dispositivo=cfg.dispositivo)
            log("Sinais: modelos TREINADOS (deteção GTSDB + 43 tipos GTSRB"
                + (" + sinais portugueses)" if self.rec_sinais.pt is not None else ")"))
        elif cfg.sinais_classico:
            log("Sinais: YOLO + detetor clássico (cor + forma)")

        self._t_ant = None
        self._vel_ext = None          # velocidade verdadeira do carro (m/s), se vier de fora
        self._pose = self._direcao = self._marcha_atras = self._pisca = None
        self._rota = _ler_rota(cfg.rota, log) if cfg.rota else None
        v_fixa = (cfg.seguranca_params or {}).get("vel_ego_kmh")
        if v_fixa is not None:        # velocidade dada à mão (--vel-kmh, app): conta como externa
            self._vel_ext = float(v_fixa) / 3.6
        self._estado_temporal()

    def _estado_temporal(self):
        """(Re)cria tudo o que guarda história no tempo. Chamado de novo quando o tempo volta
        para trás (um bag reproduzido com --loop recomeça 20 min antes): sem isto, a memória
        dos sinais não expirava e o TTC misturava instantes de duas passagens."""
        from . import aproximacao, desenho
        from .egomovimento import EgoMovimento
        from .estabilizar import Estabilizador
        from .linhas import DetetorLinhas
        from .seguranca import AnaliseSeguranca
        cfg = self.cfg
        self.det_linhas = DetetorLinhas(cfg.linhas_params) if cfg.linhas else None
        self.aprox = aproximacao.Aproximacao(limiar_risco=cfg.limiar_risco) if cfg.ttc else None
        from .estacionamento import PARAMS as PE, Estacionamento
        pe = dict(PE, **(cfg.estacionamento_params or {}))
        eixo = pe["x_eixo_tras"]
        self.seguranca = AnaliseSeguranca(
            dict(dict(para_choques=max(0.0, self.origem_chao[0] - pe["x_para_choques"]),
                      movimento=dict(camara_x=self.origem_chao[0])),
                 **dict(cfg.seguranca_params or {}, ttc_risco=cfg.limiar_risco)),
            cfg.linhas_params) if cfg.seguranca else None
        self.ego = EgoMovimento(dict(dict(braco=self.origem_chao[0] - eixo), **(cfg.ego_params or {}))) \
            if cfg.ego_visual else None
        from .fusao_lidar import FusaoLidar
        from .localizacao import Trajeto
        from .manobras import Manobras
        self.fusao = FusaoLidar(dict(cfg.lidar_params, camara_xy=self.origem_chao))
        self.estac = Estacionamento(dict(cfg.estacionamento_params, camara_xy=self.origem_chao)) \
            if cfg.estacionamento else None
        self.manobras = Manobras(cfg.manobras_params, camara_xy=self.origem_chao) \
            if cfg.manobras else None
        self.trajeto = Trajeto()
        self._rumos = []              # [(t, rumo)] recentes, para a rotação do carro
        self._w = None                # rotação pelo rumo do INS (rad/s) ou None
        self._rota_en = None          # a rota no plano local do trajeto (depois da 1.ª pose)
        self.memoria_sinais = desenho.MemoriaSinais()
        if self.rec_sinais is not None:
            from .sinais_treinados import Votacao
            self.rec_sinais.votacao = Votacao()
        self.estab = Estabilizador() if cfg.estabilizar else None
        pred = getattr(getattr(self.det, "model", None), "predictor", None)
        for tr in getattr(pred, "trackers", None) or []:     # IDs do ByteTrack recomeçam
            tr.reset()

    # ------------------------------------------------------------------
    def velocidade(self, v_ms):
        """Velocidade verdadeira do carro (m/s; negativa = marcha-atrás), de outro sensor.
        None = deixou de haver (volta a estimada pela câmara). Quem chama é que decide
        quando a velocidade está velha demais (o nó ROS usa um tempo limite)."""
        self._vel_ext = None if v_ms is None else float(v_ms)

    def navegacao(self, pose=None, direcao=None, marcha_atras=None, pisca=None):
        """Do G7 (e do carro): pose = (lat, lon, rumo ENU em rad ou None) do base_link;
        direcao = ângulo das rodas da frente (rad, + = esquerda); marcha_atras = bool do
        carro; pisca = 'esquerda'/'direita' (a manobra pedida). None = não há."""
        self._pose, self._direcao, self._marcha_atras, self._pisca = pose, direcao, marcha_atras, pisca

    def lidar(self, t, objetos=None, nuvem=None):
        """Do G04: objetos (fusao_lidar.ler_objetos_g04) e/ou nuvem de obstáculos (N, 3)
        no base_footprint, medidos no instante t."""
        if objetos is not None:
            self.fusao.objetos(t, objetos)
        if nuvem is not None:
            self.fusao.nuvem(t, nuvem)

    def processar(self, frame, t):
        from . import sinais as msinais
        cfg = self.cfg
        if self._t_ant is not None and t < self._t_ant - 1.0:
            self.log("O tempo das imagens voltou para trás (bag reiniciado?): a recomeçar o rastreio")
            self._estado_temporal()
        self._t_ant = t
        res = self.det.detetar(frame)
        if self.rec_sinais is not None:
            # com os modelos treinados, o STOP vem do GTSRB (B2): o "stop sign" genérico do COCO
            # dava sobretudo falsos positivos (letras da legenda, costas de sinais, candeeiros)
            res["sinais"] = self.rec_sinais.detetar(frame, t)
        elif cfg.sinais_classico:
            res["sinais"] = msinais.combinar(res["sinais"], msinais.detetar(frame))
        if cfg.zona_legenda and frame.shape[0] < 700:
            res["sinais"] = _fora_da_legenda(res["sinais"], frame.shape, cfg.zona_legenda)
        if self.det_linhas is not None:
            # as caixas dos agentes não são linhas
            res["linhas"] = self.det_linhas.detetar(
                frame, excluir=res["veic"]["bb"] + res["duas_rodas"]["bb"] + res["peoes"]["bb"])

        agentes = res["veic"]["bb"] + res["duas_rodas"]["bb"] + res["peoes"]["bb"]
        res["ego"] = self._velocidade_carro(frame, t, res, agentes)
        # a rotação do carro: a do rumo do INS é melhor do que a da imagem
        self._w = self._rotacao_do_rumo(t, self._pose[2] if self._pose is not None else None)
        if self._w is not None:
            res["ego"]["w"] = self._w
        self._linhas_nas_manobras(res)
        from .linhas import PARAMS as LP, geometria_da_imagem
        geo = geometria_da_imagem(frame.shape[1], frame.shape[0], res.get("linhas"),
                                  dict(LP, **(cfg.linhas_params or {})))
        res["geo"] = geo
        # LiDAR do G04, se houver. Com a imagem escura (noite) o YOLO falha pessoas: aí a câmara
        # não serve para desmentir um peão do LiDAR
        self.fusao.associar(res, geo, t, res["ego"]["v"],
                            camara=float(frame[::8, ::8].mean()) >= self.fusao.p["brilho_min"])
        if self.aprox is not None:
            for g in ("veic", "duas_rodas"):
                res[g]["ttc"] = self.aprox.atualizar(res[g], t, g, frame.shape)
        if self.seguranca is not None:     # cruza o TTC da caixa com a distância e a velocidade
            self.seguranca.analisar(frame.shape, res, t)
            self._parte2(res, frame.shape, t, geo)
        res["ttc_min"] = ttc_minimo(res)
        res["sinais_vistos"] = self.memoria_sinais.atualizar(frame, res["sinais"], t)
        if self.estab is not None:            # só para o desenho (os dados ficam medidos)
            res["estab"] = self.estab.atualizar(res)
        res["t"] = t
        return res

    def _linhas_nas_manobras(self, res, w_max=0.15):
        """A divisória ESTIMADA supõe uma estrada a direito atrás do carro: a virar numa esquina,
        a inverter a marcha ou a recuar não há essa estrada, e ela atravessava passeios. A recuar
        também não há faixa nem linhas de paragem para respeitar: eram lancis e barras de passadeira."""
        lin, ego = res.get("linhas"), res["ego"]
        w = ego.get("w")
        if not lin:
            return
        recuar = ((ego["v"] is not None and ego["v"] < -0.3)
                  or (self.estac is not None and self.estac.ativo))
        if lin.get("divisoria") and (recuar or (w is not None and abs(w) > w_max)):
            lin["divisoria"] = None
        if recuar:                                # a nossa faixa também não: era o passeio ou o lugar
            lin.update(n=0, esq=None, dir=None, outras=[])
        if recuar and lin.get("marcacoes"):
            lin["marcacoes"] = [m for m in lin["marcacoes"] if m["tipo"] != "linha_paragem"]

    def _parte2(self, res, forma, t, geo):
        """Percurso (minimapa), estacionamento em marcha-atrás e manobras de mudança de faixa."""
        seg = res["seg"]
        v = res["ego"]["v"]
        rumo = None
        # --- percurso (GNSS do G7) ---
        tr = self.trajeto
        if self._pose is not None:
            lat, lon, rumo = self._pose
            tr.atualizar(t, lat, lon, rumo, v=v)
        nav = dict(camara_xy=self.origem_chao, atual=None)
        res["nav"] = nav
        # --- estacionamento em marcha-atrás (câmara + nuvem de obstáculos do LiDAR) ---
        if self.estac is not None:
            direcao, fonte_dir = self._direcao, "can"
            w = res["ego"].get("w")
            fonte_w = "ins" if self._w is not None else "camara"
            if direcao is None and w is not None and v is not None and abs(v) > 0.25:
                # sem o volante (CAN): o ângulo das rodas que explica a rotação medida pelo INS ou
                # vista pela câmara (modelo de bicicleta: w = v tan(delta) / L)
                L = self.estac.p["entre_eixos"]
                direcao = float(np.clip(np.arctan(L * w / v), -0.6, 0.6))
                fonte_dir = fonte_w
            est = self.estac.atualizar(t, res, geo, forma, v=v, direcao=direcao, rumo=rumo,
                                       marcha_atras=self._marcha_atras,
                                       w=w if self._direcao is None else None,
                                       lidar_xy=(res.get("lidar") or {}).get("nuvem_xy"),
                                       lidar_z=(res.get("lidar") or {}).get("nuvem_z"),
                                       visual=res["ego"].get("fonte") == "visual")
            est["fonte_direcao"] = fonte_dir if direcao is not None else None
            res["estac"] = est
            if est.get("ativo"):
                self._avisos_a_estacionar(seg, est)
        # --- manobras (candidatas em Frenet, invalidadas pelo que vem atrás) ---
        if self.manobras is not None and not (self.estac is not None and res.get("estac", {}).get("ativo")):
            cx, cy = self.origem_chao
            alvos_l = [dict(x=o["x"], y=o["y"], vrel=o.get("vrel"), id=o["id"])
                       for o in (res.get("lidar") or {}).get("so_lidar", []) if o["classe"] == "veiculo"]
            man = self.manobras.atualizar(res, seg, v, self._rota_base_link(), lado_pedido=self._pisca,
                                          lidar_alvos=alvos_l)
            man["camara_xy"] = (cx, cy)
            res["manobras"] = man
            if man.get("ativo"):
                seg["mudanca_linhas"] = seg.get("mudanca")
                seg["mudanca"] = dict(man["lados"])
            if seg.get("mudanca"):
                seg["mudanca"] = self.manobras.segurar(seg["mudanca"], t, man)
                seg["mudanca"] = self.manobras.confirmar(seg["mudanca"], seg, t, man)
        # --- avisos no percurso: no fim, já com os do estacionamento (PARE, ...) ---
        if tr.atual is not None:
            for nivel, txt in seg.get("alertas", []):
                tr.evento(t, nivel, txt)
            nav.update(trajeto=tr, atual=tr.atual, n=len(tr._pts), n_ev=len(tr.eventos),
                       comprimento=tr.comprimento(), latlon=tr.latlon)

    @staticmethod
    def _avisos_a_estacionar(seg, est):
        """Com o assistente ligado, o espaço livre atrás é o dele (o trajeto pelo volante, com a
        memória do que já saiu da imagem e o LiDAR), para o painel e a reação dizerem o mesmo. Os
        avisos de condução (distância ao seguidor, ângulo morto) saem: medem outra coisa e
        contradiziam-no. Ficam o risco de colisão e o peão."""
        # o menor dos dois: o nível pode vir de um obstáculo ao lado do trajeto (d_min)
        seg["livre_atras"] = min((d for d in (est.get("d_toque"), est.get("d_min")) if d is not None),
                                 default=None)
        seg["marcha_atras"] = True
        al = [a for a in seg["alertas"] if not a[1].startswith(("MARCHA-ATRAS", "VEICULO ATRAS", "VEICULO NO ANGULO"))]
        if seg.get("estado_dist") != "perigo":
            seg["seguidor"], seg["estado_dist"] = None, "livre"
        if est["nivel"] == "vermelho":
            al.insert(0, ("perigo", f"PARE: OBSTACULO A {est['d_min']:.1f} m"))
        elif est["nivel"] == "amarelo":
            al.append(("atencao", f"MARCHA-ATRAS: OBSTACULO A {est['d_min']:.1f} m"))
        seg["alertas"] = al

    def _rotacao_do_rumo(self, t, rumo, janela=0.6):
        """Velocidade de rotação do carro (rad/s, + = esquerda) pelo rumo do G7, ou None."""
        h = self._rumos
        if rumo is None or not np.isfinite(rumo) or (h and not 0 <= t - h[-1][0] < 0.5):
            h.clear()
        if rumo is None or not np.isfinite(rumo):
            return None
        h.append((t, float(rumo)))
        while t - h[0][0] > janela:
            h.pop(0)
        if t - h[0][0] < 0.5 * janela:
            return None
        d = float(rumo) - h[0][1]
        w = float(np.arctan2(np.sin(d), np.cos(d))) / (t - h[0][0])
        return w if abs(w) < 1.0 else None         # um salto do rumo (o INS a alinhar) não é rotação

    def _rota_base_link(self):
        """O troço da rota (CSV do G7) à volta do carro, no base_link; None sem rota/pose."""
        tr = self.trajeto
        if self._rota is None or tr.atual is None or tr.atual[2] is None:
            return None
        if self._rota_en is None or self._rota_en[0] != tr.origem:     # a origem pode mudar
            from .localizacao import para_en
            self._rota_en = (tr.origem, np.column_stack(para_en(self._rota[:, 0], self._rota[:, 1], *tr.origem)))
        from .manobras import troco_da_rota
        return troco_da_rota(self._rota_en[1], tr.atual)

    def _velocidade_carro(self, frame, t, res, agentes):
        """A velocidade verdadeira, se houver; senão a estimada pela câmara. A estimativa
        visual corre sempre (barata), para estar pronta quando a verdadeira faltar."""
        vis = None
        if self.ego is not None:
            from .linhas import PARAMS as LP, geometria_da_imagem
            lp = dict(LP, **(self.cfg.linhas_params or {}))
            g = geometria_da_imagem(frame.shape[1], frame.shape[0], res.get("linhas"), lp)
            vis = self.ego.atualizar(frame, t, g, excluir=agentes)
        w = None if vis is None else vis.get("w")       # rotação do carro (rad/s), pela câmara
        if self._vel_ext is not None:
            return dict(v=self._vel_ext, fonte="externa", w=w,
                        v_visual=None if vis is None else vis["v"])
        if vis is not None and vis["v"] is not None:
            return dict(v=vis["v"], fonte="visual", v_visual=vis["v"], w=w)
        return dict(v=None, fonte=None, v_visual=None, w=w)

    def estatisticas(self, res, idx):
        """Uma linha de resumo da frame (para CSV/gráficos)."""
        seg = res.get("seg") or {}
        seguidor = seg.get("seguidor") or {}
        mud = seg.get("mudanca", {})
        lin = res.get("linhas") or {}
        ttc_min = res.get("ttc_min", float("inf"))
        ego = res.get("ego") or {}
        nav = res.get("nav") or {}
        est = res.get("estac") or {}
        man = res.get("manobras") or {}
        latlon = nav.get("latlon") or (None, None)
        return dict(frame=idx,
                    t=res.get("t", 0.0),
                    nlinhas=lin.get("n", 0),
                    tipo_esq=(lin.get("esq") or {}).get("tipo"),     # aula 5, ex. 4a
                    tipo_dir=(lin.get("dir") or {}).get("tipo"),
                    marcacoes="+".join(m["tipo"] for m in lin.get("marcacoes", [])),
                    nveic=len(res["veic"]["bb"]),
                    nduas=len(res["duas_rodas"]["bb"]),
                    npeoes=len(res["peoes"]["bb"]),
                    nsinais=len(res["sinais"]["bb"]),
                    v_ego_kmh=None if ego.get("v") is None else 3.6 * ego["v"],
                    fonte_vel=ego.get("fonte"),
                    ttc_min=ttc_min,
                    risco=seg.get("estado_dist") == "perigo",
                    dist_atras=seguidor.get("d"),
                    estado_dist=seg.get("estado_dist"),
                    mudar_esq=mud.get("esquerda", (None,))[0],
                    mudar_dir=mud.get("direita", (None,))[0],
                    livre_atras=seg.get("livre_atras"),
                    lat=latlon[0], lon=latlon[1],
                    n_lidar=seg.get("n_lidar", 0),
                    larg_faixa=seg.get("larg_medida") if lin.get("esq") and lin.get("dir") else None,
                    estac=bool(est.get("ativo")),
                    estac_nivel=est.get("nivel") if est.get("ativo") else None,
                    estac_d=est.get("d_min") if est.get("ativo") else None,
                    man_validas=(sum(c["valida"] for c in man["candidatas"])
                                 if man.get("ativo") else None),
                    man_invalida_por="+".join(sorted({c["motivo"].split(" ")[0] for c in man["candidatas"]
                                                      if not c["valida"]})) if man.get("ativo") else None,
                    alertas=" | ".join(a for _, a in seg.get("alertas", [])))


def ttc_minimo(res):
    """O menor TTC de quem vem na nossa faixa: um carro que passa na faixa ao lado também chega a 0 s,
    mas não colide. Sem a análise de segurança não há faixas, e contam todos."""
    ttcs = []
    for g in ("veic", "duas_rodas"):
        gr = res[g]
        faixas = gr.get("faixa") or ["ego"] * len(gr["bb"])
        ttcs += [v for v, f in zip(gr.get("ttc") or [], faixas) if f == "ego" and v is not None]
    return min(ttcs, default=float("inf"))


def _ler_rota(caminho, log=print):
    """Rota do G7 (CSV com colunas lat,lon, como va_g07.rota) -> array (N, 2)."""
    import csv
    try:
        with open(caminho, newline="", encoding="utf-8") as f:
            linhas = list(csv.reader(f))
    except OSError as e:
        log(f"AVISO: rota {caminho} não lida ({e})")
        return None
    pts = []
    for ln in linhas:
        try:
            pts.append((float(ln[0]), float(ln[1])))
        except (ValueError, IndexError):
            continue                       # cabeçalho
    log(f"Rota: {len(pts)} pontos de {caminho}")
    return np.array(pts) if len(pts) >= 2 else None


def _ponteiro_lfs(caminho):
    """True se o ficheiro é só o ponteiro de texto do Git LFS (o modelo não foi descarregado)."""
    try:
        with open(caminho, "rb") as f:
            return f.read(40).startswith(b"version https://git-lfs")
    except OSError:
        return False


def _fora_da_legenda(gr, forma, zona, max_sobrep=0.3):
    """Tira as caixas que estão sobretudo dentro da legenda gravada na imagem."""
    H, W = forma[:2]
    zx0, zy0, zx1, zy1 = zona[0] * W, zona[1] * H, zona[2] * W, zona[3] * H
    manter = []
    for i, (x, y, w, h) in enumerate(gr.get("bb", [])):
        ix = max(0.0, min(x + w, zx1) - max(x, zx0))
        iy = max(0.0, min(y + h, zy1) - max(y, zy0))
        if ix * iy <= max_sobrep * max(w * h, 1e-6):
            manter.append(i)
    return {k: ([v[i] for i in manter] if isinstance(v, list) and len(v) == len(gr.get("bb", [])) else v)
            for k, v in gr.items()}
