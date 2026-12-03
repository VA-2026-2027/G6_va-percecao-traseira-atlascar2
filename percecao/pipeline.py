"""
pipeline.py — o processamento de UMA imagem, de ponta a ponta.

É o núcleo partilhado por:
  - a aplicação off-line (main.py: vídeo / pasta / rosbag -> player, CSV, gráficos)
  - o nó ROS 2 (src/va_g06: subscreve a câmara, publica deteções e a grelha local)

    pipe = Pipeline(Config(...))
    res  = pipe.processar(frame_bgr, t)      # t em segundos (tempo da imagem)
    linha_csv = pipe.estatisticas(res, idx)  # resumo dessa frame

res é um dict com os grupos 'veic', 'duas_rodas', 'peoes', 'sinais' (caixas, IDs,
distância, faixa, TTC), 'linhas' (faixa + marcações no pavimento), 'seg' (avisos
de segurança) e 'sinais_vistos' (memória dos últimos sinais).
"""
import os
from dataclasses import dataclass, field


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
    # None = sem legenda (por exemplo, a imagem do usb_cam em direto).
    zona_legenda: tuple = (0.0, 0.0, 0.30, 0.105)
    ttc: bool = True
    limiar_risco: float = 1.0        # TTC (s): perigo se TTC <= isto
    seguranca: bool = True
    seguranca_params: dict = field(default_factory=dict)
    dispositivo: str = None          # None = automático (GPU se houver); "cpu", "0", ...


class Pipeline:
    def __init__(self, cfg=None, log=print):
        from . import detecao

        self.cfg = cfg = cfg or Config()
        self.log = log
        self.det = detecao.Detetor(cfg.modelo, conf=cfg.conf, imgsz=cfg.imgsz,
                                   usar_track=cfg.usar_track, dispositivo=cfg.dispositivo)

        self.rec_sinais = None
        if cfg.sinais_det and _ponteiro_lfs(cfg.sinais_det):
            log(f"AVISO: {cfg.sinais_det} é um ponteiro do Git LFS, não o modelo (falta "
                "'git lfs pull' antes do 'docker compose build'): sinais pelo detetor clássico")
        elif cfg.sinais_det and os.path.isfile(cfg.sinais_det):
            from .sinais_treinados import ReconhecedorSinais
            self.rec_sinais = ReconhecedorSinais(cfg.sinais_det, cfg.sinais_cls, cfg.sinais_pt,
                                                 imgsz=cfg.imgsz)
            log("Sinais: modelos TREINADOS (deteção GTSDB + 43 tipos GTSRB"
                + (" + sinais portugueses)" if self.rec_sinais.pt is not None else ")"))
        elif cfg.sinais_classico:
            log("Sinais: YOLO + detetor clássico (cor + forma)")

        self._t_ant = None
        self._vel_kmh = None
        self._estado_temporal()

    def _estado_temporal(self):
        """(Re)cria tudo o que guarda história no tempo. Chamado de novo quando o tempo volta
        para trás (um bag reproduzido com --loop recomeça 20 min antes): sem isto, a memória
        dos sinais não expirava e o TTC misturava instantes de duas passagens."""
        from . import aproximacao, desenho
        from .estabilizar import Estabilizador
        from .linhas import DetetorLinhas
        from .seguranca import AnaliseSeguranca
        cfg = self.cfg
        self.det_linhas = DetetorLinhas(cfg.linhas_params) if cfg.linhas else None
        self.aprox = aproximacao.Aproximacao(limiar_risco=cfg.limiar_risco) if cfg.ttc else None
        self.seguranca = AnaliseSeguranca(dict(cfg.seguranca_params, ttc_risco=cfg.limiar_risco),
                                          cfg.linhas_params) if cfg.seguranca else None
        if self.seguranca is not None and self._vel_kmh is not None:
            self.seguranca.p["vel_ego_kmh"] = self._vel_kmh
        self.memoria_sinais = desenho.MemoriaSinais()
        self.estab = Estabilizador() if cfg.estabilizar else None
        pred = getattr(getattr(self.det, "model", None), "predictor", None)
        for tr in getattr(pred, "trackers", None) or []:     # IDs do ByteTrack recomeçam
            tr.reset()

    # ------------------------------------------------------------------
    def velocidade(self, v_ms):
        """Velocidade do carro (m/s), se conhecida -> regra dos 2 segundos."""
        self._vel_kmh = None if v_ms is None else 3.6 * float(v_ms)
        if self.seguranca is not None:
            self.seguranca.p["vel_ego_kmh"] = self._vel_kmh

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
            res["sinais"] = self.rec_sinais.detetar(frame)
        elif cfg.sinais_classico:
            res["sinais"] = msinais.combinar(res["sinais"], msinais.detetar(frame))
        if cfg.zona_legenda:
            res["sinais"] = _fora_da_legenda(res["sinais"], frame.shape, cfg.zona_legenda)
        if self.det_linhas is not None:
            # as caixas dos agentes não são linhas
            res["linhas"] = self.det_linhas.detetar(
                frame, excluir=res["veic"]["bb"] + res["duas_rodas"]["bb"] + res["peoes"]["bb"])

        res["ttc_min"] = float("inf")
        if self.aprox is not None:
            for g in ("veic", "duas_rodas"):
                res[g]["ttc"] = self.aprox.atualizar(res[g], t, g, frame.shape)
            res["ttc_min"] = self.aprox.ttc_minimo(res["veic"]["ttc"] + res["duas_rodas"]["ttc"])
        if self.seguranca is not None:
            self.seguranca.analisar(frame.shape, res, t)
        res["sinais_vistos"] = self.memoria_sinais.atualizar(frame, res["sinais"], t)
        if self.estab is not None:            # só para o desenho (os dados ficam medidos)
            res["estab"] = self.estab.atualizar(res)
        res["t"] = t
        return res

    def estatisticas(self, res, idx):
        """Uma linha de resumo da frame (para CSV/gráficos)."""
        seg = res.get("seg") or {}
        seguidor = seg.get("seguidor") or {}
        mud = seg.get("mudanca", {})
        lin = res.get("linhas") or {}
        ttc_min = res.get("ttc_min", float("inf"))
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
                    ttc_min=ttc_min,
                    risco=bool(ttc_min <= self.cfg.limiar_risco),
                    dist_atras=seguidor.get("d"),
                    estado_dist=seg.get("estado_dist"),
                    mudar_esq=mud.get("esquerda", (None,))[0],
                    mudar_dir=mud.get("direita", (None,))[0],
                    livre_atras=seg.get("livre_atras"),
                    alertas=" | ".join(a for _, a in seg.get("alertas", [])))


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
