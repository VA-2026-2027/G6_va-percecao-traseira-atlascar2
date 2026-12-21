"""
sinais_treinados.py — reconhecimento de sinais com modelos TREINADOS (2 fases).

  1) DETETOR (YOLO treinado no GTSDB): encontra os sinais na imagem e dá a
     categoria (proibição / perigo / obrigação / outros);
  2) CLASSIFICADOR (YOLO-cls treinado no GTSRB, 43 tipos): para cada sinal
     encontrado, diz QUAL é (limite 50, cedência, STOP, rotunda, obras...).

Os dois datasets seguem a convenção europeia de Viena (a mesma dos sinais
portugueses). Os modelos geram-se com treino/treinar_sinais.py.

3) (opcional) CLASSIFICADOR PORTUGUÊS (YOLO-cls treinado com imagens sintéticas dos
   159 sinais A/B/C/D do Regulamento de Sinalização do Trânsito; treino/sinais_pt.py).
   Os dois classificadores combinam-se assim:
     - nos tipos que o GTSRB conhece (41 com equivalente PT) manda o GTSRB — treinado
       com fotografias reais, acerta ~97%; o nome passa ao código PT ("B2 Stop");
     - nos sinais portugueses que o GTSRB NÃO conhece (lomba, estacionamento
       proibido, proibido virar...), manda o classificador português, se confiante.
   Medido em 5760 fotografias reais (GTSRB, 41 tipos comuns): só GTSRB 96,7%; só o
   português 62%; a combinação (conf_pt = 0,80) 93,9% — e passa a reconhecer os
   ~115 sinais portugueses que o GTSRB não tem (83% em imagens sintéticas novas).

ReconhecedorSinais(det_pt, cls_pt, pt_pt).detetar(frame) -> {'bb':[...], 'sc':[...], 'tipo':[...]}
(mesmo formato do detetor clássico, para o resto do pipeline não mudar).

NOME PELA VOTAÇÃO (classe Votacao). Uma imagem só engana: na volta de 21/12, dos 83 sinais
etiquetados à mão, a regra de cima acertava 37 e trocava 34 (um "estacionamento proibido"
desbotado saía "D3a Obrigação de contornar..."). Agora, para cada sinal seguido no tempo:
  - somam-se as probabilidades dos dois classificadores em todas as vistas, só das classes da
    categoria que o detetor viu (um sinal de perigo não pode dar um limite de velocidade);
  - a cor e a forma decidem o que os classificadores confundem ou não conhecem: o aro dos
    C15/C16 (não azul, mesmo desbotado) e a passadeira H7 (azul e quadrada);
  - sem maioria clara diz-se só a categoria ("Sinal de obrigação").
Nos mesmos 83: 39 certos, 14 trocados e 30 só com a categoria.
"""
import json
import math
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

# 43 classes do GTSRB/GTSDB (índice = ClassId oficial), em português
NOMES_PT = [
    "limite 20", "limite 30", "limite 50", "limite 60", "limite 70",
    "limite 80", "fim limite 80", "limite 100", "limite 120",
    "proibido ultrapassar", "proibido ultrapassar (pesados)",
    "cruzamento c/ prioridade", "estrada com prioridade", "cedência de passagem",
    "STOP", "trânsito proibido", "proibido pesados", "sentido proibido",
    "perigo", "curva à esquerda", "curva à direita", "curva dupla",
    "piso irregular", "piso escorregadio", "estreitamento à direita", "obras",
    "semáforos", "passadeira", "crianças", "ciclistas", "gelo/neve",
    "animais selvagens", "fim de proibições", "virar à direita",
    "virar à esquerda", "seguir em frente", "frente ou direita",
    "frente ou esquerda", "manter a direita", "manter a esquerda", "rotunda",
    "fim proibição ultrapassar", "fim proib. ultrapassar (pesados)",
]

# GTSRB (índice) -> código PT equivalente (Regulamento de Sinalização do Trânsito)
GTSRB_PARA_PT = {
    0: "C13-20", 1: "C13-30", 2: "C13-50", 3: "C13-60", 4: "C13-70", 5: "C13-80",
    7: "C13-100", 8: "C13-120", 9: "C14a", 10: "C14b", 11: "B8", 12: "B3", 13: "B1", 14: "B2",
    15: "C2", 16: "C3b", 17: "C1", 18: "A29", 19: "A1b", 20: "A1a", 21: "A1d", 22: "A2c",
    23: "A5", 25: "A23", 26: "A22", 27: "A16a", 28: "A14", 29: "A17", 30: "A11", 31: "A19b",
    32: "C20a", 33: "D1e", 34: "D1d", 35: "D1c", 36: "D2b", 37: "D2a", 38: "D3a", 39: "D3b",
    40: "D4", 41: "C20c", 42: "C20d",
}
COBERTOS_GTSRB = set(GTSRB_PARA_PT.values())

# categorias do benchmark GTSDB
CATEGORIAS_PT = ["proibição", "perigo", "obrigação", "outros"]
_PROIBICAO = {0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 15, 16}
_PERIGO = {11, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31}
_OBRIGACAO = {33, 34, 35, 36, 37, 38, 39, 40}
CATEGORIA = {c: (0 if c in _PROIBICAO else 1 if c in _PERIGO else 2 if c in _OBRIGACAO else 3)
             for c in range(43)}


GENERICO = ["Sinal de proibição", "Sinal de perigo", "Sinal de obrigação", "Sinal"]
# sinais que quase não existem na rua: pesam menos na votação (ganhavam ao D7a das ciclovias)
RAROS = {"D5c", "D6a", "D7c", "D7d", "D9", "D17"}
EXTRA_PT = {"H7": "Passagem para peões"}        # reconhecido pela cor e pela forma
_CATEGORIAS = {"A": (1,), "B": (3,), "C": (0, 3), "D": (2,)}       # letra do código -> detetor


def _da_categoria(cod, c):
    """O código português é possível na categoria c do detetor?"""
    return (c in _CATEGORIAS.get(cod[0], (0, 1, 2, 3)) or cod in ("C15", "C16")   # azuis por dentro
            or (c == 1 and cod[:2] in ("B8", "B9")))                              # triângulos


def forma_azul(rec, margem=0.15):
    """(azul por dentro, azul no aro, azul nos cantos, azul em cada diagonal e na horizontal), 0..1, do recorte
    de um sinal com `margem` de folga à volta da caixa. None com a imagem escura (sem cor)."""
    im = cv2.resize(rec, (96, 96))
    if im.mean() < 40:
        return None
    hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
    m = (hsv[..., 0] >= 92) & (hsv[..., 0] <= 135) & (hsv[..., 1] >= 70)
    c, r0 = 47.5, 48.0 / (1 + 2 * margem)

    def em(r, a):
        i = np.clip(np.round(c + r * r0 * np.sin(a)).astype(int), 0, 95)
        return float(m[i, np.clip(np.round(c + r * r0 * np.cos(a)).astype(int), 0, 95)].mean())
    volta = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    k0, k1 = int(c - 0.7 * r0), int(c + 0.7 * r0)
    quinas = np.pi / 4 + np.arange(4) * np.pi / 2
    raio = np.concatenate([np.arange(-0.6, -0.25, 0.03), np.arange(0.25, 0.6, 0.03)])
    return (float(m[k0:k1, k0:k1].mean()), em(0.88, volta),
            # quadrado (rodado): azul nas quinas e não à volta (senão é o céu atrás do sinal)
            max(em(1.12, quinas + g) - em(1.25, quinas + np.pi / 4 + g)
                for g in np.radians(range(-15, 16, 5))),
            em(raio, np.pi / 4), em(raio, -np.pi / 4), em(raio, 0.0))


class Votacao:
    """Segue os sinais entre imagens (pela posição e categoria) e dá a cada um o código mais
    votado, o nome da categoria (sem maioria) ou None (não é um sinal)."""

    def __init__(self, peso_pt=0.6, maioria=0.45, vida=0.6, lado_min=18):
        self.peso_pt, self.maioria, self.vida, self.lado_min = peso_pt, maioria, vida, lado_min
        self._vivos = []

    def atualizar(self, lidos, t):
        self._vivos = [s for s in self._vivos if 0 <= t - s["t"] <= self.vida]
        livres, out = list(self._vivos), []
        for d in lidos:
            x, y, w, h = d["bb"]
            cx, cy = x + w / 2, y + h / 2
            perto = [(math.hypot(cx - s["cx"], cy - s["cy"]), k) for k, s in enumerate(livres)
                     if s["c"] == d["c"] and math.hypot(cx - s["cx"], cy - s["cy"]) < max(w, s["w"]) + 8
                     and 0.6 < w / max(s["w"], 1.0) < 1.7]
            if perto:
                s = livres.pop(min(perto)[1])
            else:
                s = dict(c=d["c"], votos=Counter(), peso=0.0, formas=[], lados=[])
                self._vivos.append(s)
            s.update(cx=cx, cy=cy, w=w, t=t)
            self._somar(s, d)
            out.append(self._nome(s))
        return out

    def _somar(self, s, d):
        w = min(d["bb"][2], 40.0) / 40.0                 # as vistas maiores valem mais
        s["peso"] += w
        pesos = (1 - self.peso_pt, self.peso_pt) if d["g"] and d["p"] else (1.0, 1.0)
        for i, c in d["g"]:
            cod = GTSRB_PARA_PT.get(i)
            if cod and _da_categoria(cod, d["c"]):
                s["votos"][cod] += w * c * pesos[0]
        for cod, c in d["p"]:
            if _da_categoria(cod, d["c"]):
                s["votos"][cod] += w * c * pesos[1] * (0.4 if cod in RAROS else 1.0)
        if d["c"] == 2:
            f = forma_azul(d["rec"])
            if f is not None:
                s["formas"] = (s["formas"] + [f])[-60:]
                s["lados"] = (s["lados"] + [d["bb"][2]])[-60:]

    def _nome(self, s):
        seta_deitada = False
        if s["formas"]:
            dentro, aro, cantos, d1, d2, hor = np.median(s["formas"], axis=0)
            if dentro < 0.12:
                return None
            if dentro >= 0.25 and np.median(s["lados"]) >= self.lado_min:
                if cantos >= 0.5 and dentro < 0.92 and len(s["formas"]) >= 3:
                    return "H7"
                if aro <= 0.12:                          # C16: as duas diagonais cortadas (X)
                    return "C16" if max(d1, d2) < 0.8 else "C15"
            seta_deitada = hor < min(d1, d2) - 0.1       # D1a/D1b; no D3a/D3b está na diagonal
        if s["votos"]:
            cod, v = s["votos"].most_common(1)[0]
            if v / s["peso"] >= self.maioria:
                if seta_deitada and cod in ("D3a", "D3b"):    # o GTSRB não tem o D1a nem o D1b
                    return {"D3a": "D1a", "D3b": "D1b"}[cod]
                return cod
        return GENERICO[s["c"]] if 0 <= s["c"] < 4 else GENERICO[3]


class ReconhecedorSinais:
    def __init__(self, det_pt, cls_pt=None, pt_pt=None, conf=0.50, imgsz=1280,
                 conf_cls=0.50, conf_pt=0.80, margem=0.15):
        from ultralytics import YOLO
        self.det = YOLO(det_pt)
        self.cls = YOLO(cls_pt) if cls_pt and Path(cls_pt).is_file() else None
        self.pt = YOLO(pt_pt) if pt_pt and Path(pt_pt).is_file() else None
        self.nomes_pt = {}
        if self.pt is not None:
            fich = Path(pt_pt).with_name("sinais_pt_nomes.json")
            if fich.is_file():
                self.nomes_pt = json.loads(fich.read_text(encoding="utf-8"))
        self.conf_pt = conf_pt
        self.conf, self.imgsz = conf, imgsz
        self.conf_cls, self.margem = conf_cls, margem
        self.votacao = Votacao()

    def detetar(self, frame, t=None):
        """Sinais da imagem. Com o instante t, o nome sai da votação ao longo do tempo (Votacao);
        sem ele, cada imagem decide sozinha."""
        out = {"bb": [], "sc": [], "tipo": []}
        lidos = self._ler(frame)
        votos = self.votacao if t is not None else Votacao()
        for d, tipo in zip(lidos, votos.atualizar(lidos, 0.0 if t is None else t)):
            if tipo is None:
                continue                       # azul que não é azul: roda de carro, arbusto...
            out["bb"].append(d["bb"])
            out["sc"].append(d["sc"])
            out["tipo"].append(self._nome_pt(tipo) if tipo in self.nomes_pt or tipo in EXTRA_PT
                               else tipo)
        return out

    def _ler(self, frame):
        """Deteções com o recorte e as 5 classes mais prováveis de cada classificador."""
        r = self.det.predict(frame, imgsz=self.imgsz, conf=self.conf, verbose=False)[0]
        h, w = frame.shape[:2]
        out = []
        for b in (r.boxes if r.boxes is not None else []):
            x1, y1, x2, y2 = [float(v) for v in b.xyxy[0]]
            mx, my = (x2 - x1) * self.margem, (y2 - y1) * self.margem
            rec = frame[max(0, int(y1 - my)):min(h, int(y2 + my)),
                        max(0, int(x1 - mx)):min(w, int(x2 + mx))]
            if rec.size:
                out.append(dict(bb=[x1, y1, x2 - x1, y2 - y1], c=int(b.cls[0]), sc=float(b.conf[0]),
                                rec=rec, g=[], p=[]))
        recs = [d["rec"] for d in out]
        top = lambda p: zip(p.probs.top5, p.probs.top5conf)
        if recs and self.cls is not None:
            for d, q in zip(out, self.cls.predict(recs, imgsz=64, verbose=False)):
                d["g"] = [(self._indice_gtsrb(int(i)), float(c)) for i, c in top(q)]
        if recs and self.pt is not None:
            for d, q in zip(out, self.pt.predict(recs, imgsz=64, verbose=False)):
                d["p"] = [(self._codigo_pt(int(i)), float(c)) for i, c in top(q)]
        return out

    def classificar(self, recortes):
        """Nome de cada recorte (ou None): GTSRB nos tipos que conhece, português nos
        restantes (ver o topo do ficheiro)."""
        if not recortes:
            return []
        out = [None] * len(recortes)
        g = self.cls.predict(recortes, imgsz=64, verbose=False) if self.cls is not None else []
        p = self.pt.predict(recortes, imgsz=64, verbose=False) if self.pt is not None else []
        for k in range(len(recortes)):
            if p:
                cod = self._codigo_pt(int(p[k].probs.top1))
                if cod not in COBERTOS_GTSRB and float(p[k].probs.top1conf) >= self.conf_pt:
                    out[k] = self._nome_pt(cod)          # sinal que o GTSRB não conhece
                    continue
            if g and float(g[k].probs.top1conf) >= self.conf_cls:
                gi = self._indice_gtsrb(int(g[k].probs.top1))
                if self.pt is not None and gi in GTSRB_PARA_PT:
                    out[k] = self._nome_pt(GTSRB_PARA_PT[gi])
                else:
                    out[k] = NOMES_PT[gi] if 0 <= gi < len(NOMES_PT) else None
        return out

    def _codigo_pt(self, i):
        """pasta '012_C13-50__limite...' -> 'C13-50'."""
        pasta = str(self.pt.names[i])
        return pasta.split("_", 1)[1].split("__")[0] if "__" in pasta else pasta

    def _nome_pt(self, cod):
        nome = self.nomes_pt.get(cod) or EXTRA_PT.get(cod)
        return f"{cod} {nome}" if nome else cod

    def _indice_gtsrb(self, i):
        nome = self.cls.names.get(i, str(i)) if isinstance(self.cls.names, dict) else self.cls.names[i]
        try:                                   # pastas "14_stop" -> índice 14
            return int(str(nome).split("_")[0])
        except ValueError:
            return -1
