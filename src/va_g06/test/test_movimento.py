"""Velocidade do carro pela câmara, TTC e movimento dos objetos, com dados sintéticos
(sem YOLO nem ROS): o que mudou para usar a velocidade do carro."""
import math

import cv2
import numpy as np

from percecao.aproximacao import Aproximacao, declive_robusto
from percecao.egomovimento import EgoMovimento
from percecao.linhas import PARAMS as LP, geometria_da_imagem, veic_para_img
from percecao.seguranca import AnaliseSeguranca

W, H = 1280, 720
LPAR = dict(LP, inclinacao=7.98, altura=1.45)
G = geometria_da_imagem(W, H, None, LPAR)


def _chao(desloc_x, textura, ppm=40.0):
    """Imagem da câmara de um chão texturado deslocado desloc_x metros (para trás)."""
    v, u = np.mgrid[0:H, 0:W].astype(np.float32)
    t = (v - G["cy"]) / G["f"]
    den = t * G["c"] + G["s"]
    ok = den > 1e-3
    x = np.where(ok, G["h"] * (G["c"] - t * G["s"]) / np.where(ok, den, 1), 0)
    zc = x * G["c"] + G["h"] * G["s"]
    y = -(u - G["cx"]) * zc / G["f"]
    mx = ((y + 10.0) * ppm).astype(np.float32)
    my = ((x - desloc_x) * ppm).astype(np.float32)
    img = cv2.remap(textura, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    img[~ok] = 200
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def _textura():
    rng = np.random.default_rng(1)
    ruido = rng.integers(0, 255, (1600, 800), dtype=np.uint8)
    return cv2.GaussianBlur(ruido, (0, 0), 1.5)


def _velocidade(v_real, n=12, fps=15.0):
    tex = _textura()
    ego = EgoMovimento()
    out = None
    for k in range(n):
        out = ego.atualizar(_chao(v_real * k / fps, tex), k / fps, G)
    return out["v"]


def test_velocidade_visual_frente_atras_parado():
    assert abs(_velocidade(5.0) - 5.0) < 0.5
    assert abs(_velocidade(-2.0) + 2.0) < 0.4          # marcha-atrás: negativa
    assert abs(_velocidade(0.0)) < 0.2


def test_declive_robusto_ignora_um_valor_mau():
    t = np.arange(10) * 0.1
    y = 2.0 * t
    y[4] = 50.0
    assert abs(declive_robusto(t, y) - 2.0) < 1e-6


def test_ttc_pelo_crescimento_da_caixa():
    """Carro a 20 m a aproximar-se a 5 m/s: TTC ~ d / v."""
    ap = Aproximacao()
    f = G["f"]
    ttc = None
    for k in range(20):
        t = k / 15.0
        d = 20.0 - 5.0 * t
        h, w = f * 1.5 / d, f * 1.8 / d
        ttc = ap.atualizar({"bb": [[600.0, 300.0, w, h]], "id": [1]}, t, forma=(H, W))[0]
    assert math.isfinite(ttc) and abs(ttc - d / 5.0) < 0.4


def _caixa(d, lat=0.0):
    u, v = veic_para_img(d, lat, G)
    w = G["f"] * 1.8 / (d * G["c"] + G["h"] * G["s"])
    return [u - w / 2.0, v - 0.8 * w, w, 0.8 * w]


def _res(d, oid=1, ttc=float("inf")):
    return {"veic": {"bb": [_caixa(d)], "id": [oid], "ttc": [ttc]},
            "duas_rodas": {"bb": [], "id": [], "ttc": []},
            "peoes": {"bb": [], "id": []}, "linhas": {}}


def test_carro_estacionado_nao_e_seguidor():
    """O carro anda a 8 m/s; um carro parado atrás afasta-se a 8 m/s: é 'parado' e não conta
    para a distância de segurança (antes dava 'VEICULO ATRAS')."""
    an = AnaliseSeguranca(dict(traseira=True), LPAR)
    seg = None
    for k in range(15):
        t = k / 15.0
        res = _res(6.0 + 8.0 * t)
        res["ego"] = {"v": 8.0, "fonte": "externa"}
        seg = an.analisar((H, W), res, t)
    assert res["veic"]["mov"][0] == "parado"
    assert seg["seguidor"] is None and seg["estado_dist"] == "livre"


def test_seguidor_regra_dos_2_segundos():
    """Os dois a 10 m/s, o de trás a 12 m: segue, e a distância mínima é 2 s x 10 m/s."""
    an = AnaliseSeguranca(dict(traseira=True), LPAR)
    seg = None
    for k in range(15):
        t = k / 15.0
        res = _res(12.0)
        res["ego"] = {"v": 10.0, "fonte": "visual"}
        seg = an.analisar((H, W), res, t)
    assert res["veic"]["mov"][0] == "segue"
    assert abs(seg["dist_min"] - 20.0) < 1.0 and seg["estado_dist"] == "atencao"


def test_marcha_atras_ttc_ao_obstaculo():
    """Em marcha-atrás a 1 m/s, um obstáculo parado a 3 m: TTC ~ 3 s, e avisa."""
    an = AnaliseSeguranca(dict(traseira=True), LPAR)
    seg = None
    for k in range(15):
        t = k / 15.0
        res = _res(4.0 - 1.0 * t)
        res["ego"] = {"v": -1.0, "fonte": "visual"}
        seg = an.analisar((H, W), res, t)
    d = res["veic"]["dist"][0]
    assert seg["marcha_atras"] and abs(seg["ttc_marcha_atras"] - d / 1.0) < 0.3
    assert abs(res["veic"]["ttc"][0] - d) < 0.5


def test_perigo_com_histerese():
    """Um TTC baixo isolado não dá PERIGO; três seguidos dão."""
    an = AnaliseSeguranca(dict(traseira=True), LPAR)
    estados = []
    for k, ttc in enumerate([5.0, 0.8, 5.0, 0.8, 0.8, 0.8, 1.2, 2.0]):
        res = _res(8.0, ttc=ttc)
        estados.append(an.analisar((H, W), res, k / 15.0)["estado_dist"])
    assert estados[1] != "perigo" and estados[2] != "perigo"
    assert estados[4] != "perigo"
    assert estados[5] == "perigo" and estados[6] == "perigo"   # 1,2 s < 1,5 x 1 s: mantém
    assert estados[7] != "perigo"
