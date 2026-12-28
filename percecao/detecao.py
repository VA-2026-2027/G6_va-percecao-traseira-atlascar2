"""
detecao.py — deteção de agentes com YOLO (Ultralytics) + RASTREIO (IDs).

Deteta e segue num só passo: o modo .track() do Ultralytics (ByteTrack) dá um
ID estável a cada objeto — essencial para o TTC e para a distância ao seguidor.

detetar(frame) devolve um dict por grupo (os 4 do plano de trabalho):
  {'veic':       {'bb':[[x,y,w,h],...], 'sc':[...], 'id':[...], 'tipo':[...]},
   'duas_rodas': {...},   # bicicletas e motas (o condutor é fundido na caixa)
   'peoes':      {...},   # só pessoas A PÉ
   'sinais':     {...}}
bb = [x, y, w, h] com (x,y) no canto superior esquerdo (píxeis).
"""
import importlib.util

import numpy as np
from ultralytics import YOLO

from .acelerar import forma_rede, opcoes, pesos_normais

# COCO (nomes do YOLO) -> grupos do projeto
GRUPO = {
    "car": "veic", "truck": "veic", "bus": "veic",
    "bicycle": "duas_rodas", "motorcycle": "duas_rodas",
    "person": "peoes",
    "stop sign": "sinais",
}
GRUPOS = ("veic", "duas_rodas", "peoes", "sinais")


def _vazio():
    return {"bb": [], "sc": [], "id": [], "tipo": []}


def _sobreposicao(a, b):
    """Fração da caixa a (x1,y1,x2,y2) que está dentro de b."""
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    area = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    return ix * iy / area


class Detetor:
    def __init__(self, modelo="modelos/yolo11n.pt", conf=0.25, imgsz=640,
                 usar_track=True, tracker="bytetrack.yaml", dispositivo=None, log=print):
        self.log = log
        self.extra = {} if dispositivo in (None, "") else {"device": dispositivo}
        self.conf = conf
        self.imgsz = imgsz
        self.usar_track = usar_track
        self.tracker = tracker
        self._cruas = None
        self._engine = str(modelo).endswith(".engine")     # TensorRT (percecao/acelerar.py)
        if self._engine:
            try:
                if dispositivo == "cpu" or importlib.util.find_spec("tensorrt") is None:
                    raise RuntimeError("precisa de uma GPU NVIDIA e do pacote tensorrt")
                self._abrir(modelo)
                # uma imagem vazia: carrega-o já, e diz o tamanho para que foi feito
                self.model.predict(np.zeros((720, 1280, 3), np.uint8), verbose=False, **self.extra)
                self._forma = tuple(self.model.predictor.model.imgsz)
                self.log(f"YOLO em TensorRT: {modelo}")
            except Exception as e:    # outra placa, outro driver, ficheiro em falta...
                self._modelo_normal(modelo, e)
        else:
            self._abrir(modelo)
        self._por_confirmar = modelo if self._engine else None

    def _abrir(self, modelo):
        self.model = YOLO(modelo, task="detect")
        if not self._engine:
            self.extra = opcoes(self.extra.get("device"))
        self.names = self.model.names
        if self.usar_track:           # antes de o seguidor trocar as caixas pelas dele
            self.model.add_callback("on_predict_postprocess_end", self._guardar_cruas)

    def _modelo_normal(self, engine, motivo):
        """O .engine não serve aqui: usa o .pt com o mesmo nome (mais lento, mesmas deteções)."""
        pt = pesos_normais(engine)
        if pt is None:
            raise RuntimeError(f"{engine} não pode ser usado ({motivo}) e não há o .pt com o mesmo nome")
        self.log(f"AVISO: TensorRT não usado ({motivo}); a usar {pt}")
        self._engine = False
        self._abrir(pt)

    def _confirmar_forma(self, frame):
        """O .engine tem um tamanho de imagem fixo: com outro formato perdia resolução."""
        engine, self._por_confirmar = self._por_confirmar, None
        tem, quer = self._forma, forma_rede(*frame.shape[:2], self.imgsz)
        if tem != quer:
            self._modelo_normal(engine, f"feito para {tem[1]}x{tem[0]}, esta imagem pede {quer[1]}x{quer[0]}")

    def _guardar_cruas(self, predictor):
        b = predictor.results[0].boxes
        self._cruas = None if b is None else b.xyxy.cpu().numpy().copy()

    def _caixas_medidas(self, xyxy, ids):
        """As caixas que o YOLO mediu nesta imagem, com os IDs do ByteTrack. As do seguidor saem
        de um filtro que quase não deixa mudar a proporção: um carro que entra pela borda da
        imagem ficava com metade da largura, e com isso no sítio (e na faixa) errado."""
        try:
            indice = {int(s.track_id): int(s.idx) for s in self.model.predictor.trackers[0].tracked_stracks}
        except (AttributeError, IndexError, TypeError):
            return xyxy
        if self._cruas is None:
            return xyxy
        out = xyxy.copy()
        for i, oid in enumerate(ids):
            k = indice.get(int(oid), -1)
            if 0 <= k < len(self._cruas):
                out[i] = self._cruas[k]
        return out

    def detetar(self, frame):
        if self._por_confirmar:
            self._confirmar_forma(frame)
        if self.usar_track:
            r = self.model.track(frame, persist=True, conf=self.conf, imgsz=self.imgsz,
                                 tracker=self.tracker, verbose=False, **self.extra)[0]
        else:
            r = self.model.predict(frame, conf=self.conf, imgsz=self.imgsz,
                                   verbose=False, **self.extra)[0]

        grupos = {g: _vazio() for g in GRUPOS}
        if r.boxes is None or len(r.boxes) == 0:
            return grupos

        xyxy = r.boxes.xyxy.cpu().numpy()
        cls = r.boxes.cls.cpu().numpy().astype(int)
        conf = r.boxes.conf.cpu().numpy()
        if r.boxes.id is not None:
            ids = r.boxes.id.cpu().numpy().astype(int)
            xyxy = self._caixas_medidas(xyxy, ids)
        else:
            ids = [-1] * len(cls)

        dets = []
        for i in range(len(cls)):
            nome = self.names[int(cls[i])]
            g = GRUPO.get(nome)
            if g is not None:
                dets.append([g, nome, [float(v) for v in xyxy[i]], float(conf[i]), int(ids[i])])

        # Condutor de bicicleta/mota: o YOLO vê "person" + "bicycle". Não é um peão:
        # a pessoa é absorvida na caixa da duas-rodas (fica uma só caixa: o ciclista).
        rodas = [d for d in dets if d[0] == "duas_rodas"]
        manter = []
        for d in dets:
            if d[0] == "peoes":
                p = d[2]
                pe = [p[0], p[1] + 0.5 * (p[3] - p[1]), p[2], p[3]]   # metade de baixo
                dono = next((r for r in rodas if _sobreposicao(pe, r[2]) > 0.35), None)
                if dono is not None:
                    b = dono[2]
                    dono[2] = [min(b[0], p[0]), min(b[1], p[1]), max(b[2], p[2]), max(b[3], p[3])]
                    continue
            manter.append(d)

        # O mesmo veículo detetado 2x (ex. "truck" + "car", ou só a caixa de carga):
        # uma caixa quase toda DENTRO de outra do mesmo grupo e de altura parecida
        # é duplicada -> fica a de maior confiança.
        manter.sort(key=lambda d: -d[3])
        unicos = []
        for d in manter:
            a = d[2]
            dup = any(u[0] == d[0] != "sinais" and
                      (_sobreposicao(a, u[2]) > 0.85 or _sobreposicao(u[2], a) > 0.85) and
                      min(a[3] - a[1], u[2][3] - u[2][1]) > 0.7 * max(a[3] - a[1], u[2][3] - u[2][1])
                      for u in unicos)
            if not dup:
                unicos.append(d)

        for g, nome, (x1, y1, x2, y2), sc, oid in unicos:
            grupos[g]["bb"].append([x1, y1, x2 - x1, y2 - y1])
            grupos[g]["sc"].append(sc)
            grupos[g]["id"].append(oid)
            grupos[g]["tipo"].append(nome)
        return grupos
