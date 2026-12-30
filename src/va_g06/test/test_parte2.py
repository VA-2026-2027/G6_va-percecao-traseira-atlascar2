"""Parte 2 (integração com o G7 e o G04), com dados sintéticos (sem YOLO nem ROS):
fusão câmara + LiDAR, estacionamento em marcha-atrás, manobras em Frenet, percurso GNSS,
mapa da volta e rotação do carro pela câmara."""
import math
import os

import cv2
import numpy as np
import pytest

from percecao.egomovimento import EgoMovimento
from percecao.estacionamento import Estacionamento
from percecao.fusao_lidar import FusaoLidar, ler_objetos_g04
from percecao.linhas import PARAMS as LP, geometria_da_imagem, veic_para_img
from percecao.localizacao import Trajeto, de_en, para_en, rumo_de_azimute, velocidade_longitudinal
from percecao.manobras import Estrada, Manobras, perfil_lateral, troco_da_rota
from percecao.seguranca import AnaliseSeguranca
from percecao.sincronizacao import LATENCIA_CAMARA

RAIZ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

W, H = 1280, 720
LPAR = dict(LP, inclinacao=7.98, altura=1.45)
G = geometria_da_imagem(W, H, None, LPAR)
CAM_X = -0.50          # câmara no base_link
X_PARA_CHOQUES = -1.70


def _caixa(X, Y, larg=1.8, alt=150):
    """Caixa na imagem de um carro cuja frente está a X m da câmara, centrado em Y."""
    u0, v = veic_para_img(X, Y + larg / 2, G)
    u1, _ = veic_para_img(X, Y - larg / 2, G)
    return [u0, v - alt, u1 - u0, alt]


# ------------------------------------------------------------------ fusão com o LiDAR
def _obj_lidar(x_frente, y, classe="veiculo", comp=4.0, larg=1.8):
    """Objeto como o /g04/classificacao: x_frente = x (base_link) da face virada para nós."""
    return {"id": 7, "classe": classe, "centro_caixa": [x_frente - comp / 2, y, 0.8],
            "dimensoes": [comp, larg, 1.5], "yaw": 0.0, "n_pontos": 200}


def test_fusao_usa_distancia_do_lidar_e_guarda_os_so_lidar():
    f = FusaoLidar()
    X_real = 10.0
    obj = _obj_lidar(CAM_X - X_real, 0.0)
    peao = _obj_lidar(CAM_X - 5.0, -2.5, "peao", 0.4, 0.4)
    f.objetos(0.0, ler_objetos_g04({"objetos": [obj, peao]}))
    # a câmara vê o carro a 12 m (erro monocular de 20 %)
    res = {"veic": {"bb": [_caixa(12.0, 0.0)]}, "duas_rodas": {"bb": []}, "peoes": {"bb": []}}
    out = f.associar(res, G, 0.05, v_ego=0.0)
    assert out["ativo"]
    assert abs(res["veic"]["dist_lidar"][0] - X_real) < 0.05
    assert res["veic"]["confirmado"][0] is True
    assert len(out["so_lidar"]) == 1 and out["so_lidar"][0]["classe"] == "peao"


def test_fusao_nao_associa_lidar_velho_nem_noutro_sitio():
    f = FusaoLidar()
    f.objetos(0.0, ler_objetos_g04({"objetos": [_obj_lidar(CAM_X - 10.0, 0.0)]}))
    res = {"veic": {"bb": [_caixa(10.0, 0.0)]}, "duas_rodas": {"bb": []}, "peoes": {"bb": []}}
    assert not f.associar(res, G, 1.0)["ativo"]                 # 1 s depois: velho demais
    f.objetos(1.0, ler_objetos_g04({"objetos": [_obj_lidar(CAM_X - 10.0, 6.0)]}))
    res = {"veic": {"bb": [_caixa(10.0, -3.0)]}, "duas_rodas": {"bb": []}, "peoes": {"bb": []}}
    f.associar(res, G, 1.0)
    assert res["veic"]["dist_lidar"][0] is None                 # lados opostos: sem par
    assert res["veic"]["confirmado"][0] is False                # no alcance do LiDAR e não visto


def test_fusao_so_lidar_velocidade_conta_cada_nuvem_uma_vez():
    """Peão só do LiDAR a aproximar-se a 2 m/s; a câmara (15 fps) reusa cada nuvem (10 Hz)."""
    f = FusaoLidar()
    vazio = lambda: {"veic": {"bb": []}, "duas_rodas": {"bb": []}, "peoes": {"bb": []}}
    out = None
    for k in range(30):                                    # 2 s de câmara
        t = k / 15.0
        t_nuvem = math.floor(t * 10.0) / 10.0              # a nuvem mais recente
        X = 12.0 - 2.0 * t_nuvem
        f.objetos(t_nuvem, ler_objetos_g04({"objetos": [_obj_lidar(CAM_X - X, 0.0, "peao", 0.4, 0.4)]}))
        out = f.associar(vazio(), G, t, v_ego=0.0)
    o = out["so_lidar"][0]
    assert abs(o["vrel"] - 2.0) < 0.05
    assert all(b[0] > a[0] for a, b in zip(f._trilhos[o["id"]]["hist"], f._trilhos[o["id"]]["hist"][1:]))


def test_fusao_nuvem_sem_lista_de_objetos_chega_ao_estacionamento():
    f = FusaoLidar()
    f.nuvem(0.0, np.array([[-3.0, 0.2, 0.3], [-3.5, -0.4, 0.5]]))
    vazio = {"veic": {"bb": []}, "duas_rodas": {"bb": []}, "peoes": {"bb": []}}
    out = f.associar(vazio, G, 0.1, v_ego=-1.0)       # a recuar 1 m/s: 0.1 m mais perto
    assert out["nuvem_xy"] is not None and abs(out["nuvem_xy"][0, 0] - (-2.9)) < 1e-9


def test_seguranca_ttc_pela_distancia_do_lidar():
    """Com a distância do LiDAR, o TTC é d / velocidade de aproximação (métrico)."""
    seg = AnaliseSeguranca(linhas_params=LPAR)
    ttc = None
    for k in range(15):
        t = k / 10.0
        d = 12.0 - 4.0 * t                                     # aproxima-se a 4 m/s
        res = {"veic": {"bb": [_caixa(14.0, 0.0)], "id": [1], "ttc": [None],
                        "dist_lidar": [d], "lat_lidar": [0.0], "confirmado": [True]},
               "duas_rodas": {"bb": []}, "peoes": {"bb": []}, "linhas": None,
               "ego": {"v": 10.0, "fonte": "externa"}}
        seg.analisar((H, W), res, t)
        ttc = res["veic"]["ttc"][0]
        assert res["veic"]["fonte_dist"][0] == "lidar"
    assert abs(ttc - d / 4.0) < 0.3


# ------------------------------------------------------------------ estacionamento
def _res_carro_atras(d_para_choques):
    Xc = d_para_choques + (CAM_X - X_PARA_CHOQUES)
    bb = [_caixa(Xc, 0.0)] if Xc > G["x_near"] - 0.3 else []
    return {"veic": {"bb": bb, "mov": ["parado"] * len(bb)}, "duas_rodas": {}, "peoes": {}}


def test_estacionamento_liga_em_marcha_atras_e_mede_ate_ao_toque():
    est = Estacionamento()
    r = est.atualizar(0.0, _res_carro_atras(4.0), G, (H, W), v=1.0)
    assert not r["ativo"]                                      # a andar para a frente
    niveis = []
    for k in range(57):                                        # até 0,2 m
        t = k / 15.0
        d = 4.0 - 1.0 * t                                      # recua a 1 m/s
        r = est.atualizar(t, _res_carro_atras(d), G, (H, W), v=-1.0)
        if r["ativo"] and r["d_toque"] is not None:
            # a câmara deixa de ver o chão a ~1,5 m: depois disso é a memória a contar
            assert abs(r["d_toque"] - d) < 0.25
            niveis.append(r["nivel"])
    assert niveis[0] in ("livre", "verde") and niveis[-1] == "vermelho"
    assert "amarelo" in niveis
    assert r["bip"] == 0.0                                    # contínuo no vermelho


def test_estacionamento_trajeto_curva_com_o_volante():
    est = Estacionamento()
    est.atualizar(0.0, _res_carro_atras(8.0), G, (H, W), v=-1.0)
    r = est.atualizar(0.5, _res_carro_atras(7.5), G, (H, W), v=-1.0, direcao=math.radians(25))
    fim = r["trajeto"]["esquerda"][-1]
    # rodas para a esquerda em marcha-atrás: a traseira vai para a ESQUERDA (y > 0), como
    # quem estaciona: volante para o lado do lugar, a traseira entra nesse lado
    assert fim[1] > 1.0
    r = est.atualizar(1.0, _res_carro_atras(7.0), G, (H, W), v=-1.0, direcao=0.0)
    assert abs(r["trajeto"]["esquerda"][-1][1] - 0.85) < 0.05      # a direito


def test_estacionamento_carro_ao_lado_nao_entra_no_caminho():
    """Um carro estacionado AO LADO (caixa encostada à borda e ao fundo da imagem) não é um
    obstáculo no caminho (era o alarme falso da volta 5, aos 942 s)."""
    est = Estacionamento()
    bb = [826, 363, 385, 352]                                 # a caixa real (volta 5, 938,5 s)
    res = {"veic": {"bb": [bb], "mov": ["parado"]}, "duas_rodas": {}, "peoes": {}}
    for k in range(20):
        r = est.atualizar(k / 15.0, res, G, (H, W), v=-0.5)
    assert r["d_toque"] is None or r["d_toque"] > 2.0


# ------------------------------------------------------------------ manobras (Frenet)
def _res_alvo(X, Y, vrel, mov="segue"):
    return {"veic": {"bb": [[0, 0, 1, 1]], "dist": [X], "lat": [Y], "vrel": [vrel],
                     "mov": [mov], "id": [1]}, "duas_rodas": {}}


SEG = {"larg_faixa": 3.5, "centro_faixa_img": 0.0,
       "mudanca": {"esquerda": ("livre", ""), "direita": ("livre", "")}}


def test_perfil_lateral_sem_saltos():
    t = np.linspace(0, 4, 41)
    d = perfil_lateral(0.0, 3.5, 4.0, t)
    assert d[0] == 0.0 and abs(d[-1] - 3.5) < 1e-9
    v = np.gradient(d, t)
    assert abs(v[0]) < 1e-2 and abs(v[-1]) < 1e-2              # começa e acaba sem velocidade lateral


def test_frenet_estrada_ida_e_volta():
    e = Estrada([0, 10, 20], [0, 0, 10])
    for s, d in ((5.0, 1.0), (15.0, -0.5), (25.0, 0.3)):
        x, y = e.de_frenet(s, d)
        s2, d2 = e.para_frenet(float(x), float(y))
        assert abs(s2 - s) < 1e-6 and abs(d2 - d) < 1e-6


def test_manobras_invalidam_a_faixa_ocupada():
    m = Manobras()
    v = 13.9                                                   # 50 km/h
    r = m.atualizar(_res_alvo(80.0, 0.0, None, ""), SEG, v)
    assert r["lados"]["esquerda"][0] == "livre" and r["lados"]["direita"][0] == "livre"
    # na faixa da ESQUERDA do carro (= direita da imagem: Y < 0), a 20 m e mais rápido 8 m/s
    r = m.atualizar(_res_alvo(20.0, -3.5, 8.0), SEG, v)
    assert r["lados"]["esquerda"][0] == "ocupado" and r["lados"]["direita"][0] == "livre"
    # colado ao nosso lado à mesma velocidade: não se corta a frente
    r = m.atualizar(_res_alvo(3.0, -3.5, 0.0), SEG, v)
    assert r["lados"]["esquerda"][0] == "ocupado"
    # estacionado na faixa da direita: ficamos para trás dele num instante, não conta
    r = m.atualizar(_res_alvo(2.0, 3.5, -v, "parado"), SEG, v)
    assert r["lados"]["direita"][0] == "livre"


def test_manobras_pisca_escolhe_o_lado_pedido_e_linha_continua_proibe():
    m = Manobras()
    sem = {"veic": {"bb": []}, "duas_rodas": {}}
    r = m.atualizar(sem, SEG, 13.9, lado_pedido="esquerda")
    assert r["escolhida"]["lado"] == "esquerda"
    seg = dict(SEG, mudanca={"esquerda": ("proibido", "linha continua"), "direita": ("livre", "")})
    r = m.atualizar(sem, seg, 13.9, lado_pedido="esquerda")
    assert r["lados"]["esquerda"][0] == "proibido" and r["escolhida"]["lado"] == "ficar"


def test_manobras_sem_pisca_fica_na_faixa_mesmo_fora_do_centro():
    m = Manobras()
    sem = {"veic": {"bb": []}, "duas_rodas": {}}
    # o centro da faixa estimado a 1,6 m do carro (para a esquerda da imagem): voltar ao centro
    # custa mais do que mudar de faixa em 5 s, mas sem pisca não se muda de faixa
    seg = dict(SEG, centro_faixa_img=1.6)
    r = m.atualizar(sem, seg, 13.9)
    assert r["escolhida"]["lado"] == "ficar"
    assert r["lados"]["esquerda"][0] == "livre" and r["lados"]["direita"][0] == "livre"


def test_manobras_rota_degenerada_usa_as_linhas():
    m = Manobras()
    sem = {"veic": {"bb": []}, "duas_rodas": {}}
    r = m.atualizar(sem, SEG, 13.9, rota_base_link=(np.zeros(3), np.zeros(3)))
    assert r["ativo"] and r["fonte_estrada"] == "camara"


def test_trajeto_rumo_pelo_movimento_em_marcha_atras():
    tr = Trajeto()
    lat0, lon0 = 40.63, -8.66
    for k in range(5):                     # recua para norte: o carro está virado para sul
        lat, lon = de_en(0.0, 1.0 * k, lat0, lon0)
        tr.atualizar(float(k), float(lat), float(lon), None, v=-1.0)
    assert abs(tr.atual[2] - (-math.pi / 2)) < 1e-3


def test_troco_da_rota_no_sentido_do_carro():
    rota = np.column_stack([np.linspace(0, 200, 101), np.zeros(101)])     # para Este
    xs, ys = troco_da_rota(rota, (100.0, 2.0, 0.0))                       # carro para Este
    assert xs[0] < xs[-1] and abs(ys[0] + 2.0) < 1e-6
    xs, ys = troco_da_rota(rota, (100.0, 2.0, math.pi))                   # para Oeste: invertida
    assert xs[0] < xs[-1]
    assert troco_da_rota(rota, (100.0, 50.0, 0.0)) is None                # longe da rota


# ------------------------------------------------------------------ percurso (G7)
def test_para_en_e_volta():
    lat0, lon0 = 40.6303, -8.6575
    e, n = para_en(40.6312, -8.6560, lat0, lon0)
    lat, lon = de_en(e, n, lat0, lon0)
    assert abs(lat - 40.6312) < 1e-9 and abs(lon + 8.6560) < 1e-9
    assert 90 < n < 110 and 120 < e < 135                     # ~100 m N, ~127 m E


def test_rumo_e_velocidade_do_ins():
    assert abs(rumo_de_azimute(0.0) - math.pi / 2) < 1e-9     # norte
    assert abs(rumo_de_azimute(90.0)) < 1e-9                  # este
    rumo = rumo_de_azimute(90.0)
    assert velocidade_longitudinal(0.0, 5.0, rumo) == 5.0     # para a frente
    assert velocidade_longitudinal(0.0, -2.0, rumo) == -2.0   # marcha-atrás


def test_trajeto_guarda_percurso_e_avisos_sem_repetir():
    tr = Trajeto()
    lat0, lon0 = 40.63, -8.65
    for k in range(200):
        lat, lon = de_en(k * 1.0, 0.0, lat0, lon0)            # 1 m/s para Este
        tr.atualizar(float(k), float(lat), float(lon), None)
        tr.evento(float(k), "atencao", f"VEICULO ATRAS A {5 + k % 3} m (< 10 m)")
    assert abs(tr.comprimento() - 199.0) < 1.0
    assert abs(tr.atual[2]) < 1e-6                            # rumo pelo movimento: Este
    assert 10 <= len(tr.eventos) <= 20                        # um aviso por ~15 m, não 200
    xb, yb = tr.para_base_link(np.array([199.0 + 10]), np.array([0.0]))
    assert abs(xb[0] - 10.0) < 0.1                            # 10 m à frente


def test_mapa_da_volta(tmp_path):
    from percecao import mapa
    tr = Trajeto()
    for k in range(50):
        lat, lon = de_en(k * 2.0, k * 1.0, 40.63, -8.65)
        tr.atualizar(float(k), float(lat), float(lon), None)
        if k == 20:
            tr.evento(float(k), "perigo", "RISCO DE COLISAO TRASEIRA")
    fich = mapa.exportar(tr, str(tmp_path))
    html = open(fich[0], encoding="utf-8").read()
    assert "Risco de colisão traseira" in html and "L.polyline" in html


# ------------------------------------------------------------------ rotação pela câmara
def _chao_rodado(theta, desloc, textura, ppm=40.0, x_eixo=-1.2375):
    """Imagem do chão com o carro rodado theta (rad, em torno do eixo de trás) e recuado."""
    v, u = np.mgrid[0:H, 0:W].astype(np.float32)
    t = (v - G["cy"]) / G["f"]
    den = t * G["c"] + G["s"]
    ok = den > 1e-3
    X = np.where(ok, G["h"] * (G["c"] - t * G["s"]) / np.where(ok, den, 1), 0)
    zc = X * G["c"] + G["h"] * G["s"]
    Y = -(u - G["cx"]) * zc / G["f"]
    xb, yb = CAM_X - X, -Y                                    # base_link
    c, s = math.cos(theta), math.sin(theta)
    # carro rodado em torno do eixo de trás e deslocado ao longo do seu rumo
    xw = x_eixo + (xb - x_eixo) * c - yb * s + desloc * c
    yw = (xb - x_eixo) * s + yb * c + desloc * s
    mx = ((yw + 10.0) * ppm).astype(np.float32)
    my = ((-xw + 2.0) * ppm).astype(np.float32)
    img = cv2.remap(textura, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    img[~ok] = 200
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def test_rotacao_do_carro_pela_camara():
    rng = np.random.default_rng(3)
    tex = cv2.GaussianBlur(rng.integers(0, 255, (1600, 1000), dtype=np.uint8), (0, 0), 1.5)
    for w_real in (0.15, -0.15):
        ego = EgoMovimento()
        out = None
        for k in range(14):
            t = k / 15.0
            out = ego.atualizar(_chao_rodado(w_real * t, -1.5 * t, tex), t, G)
        assert out["v"] is not None and out["v"] < -1.0
        assert out["w"] is not None and abs(out["w"] - w_real) < 0.05


# ------------------------------------------------------------------ bag com LiDAR, marcha e pisca
_HDR = """================================================================================
MSG: std_msgs/Header
builtin_interfaces/Time stamp
string frame_id
================================================================================
MSG: builtin_interfaces/Time
int32 sec
uint32 nanosec"""
_DEF = {
    "sensor_msgs/msg/CompressedImage": "std_msgs/Header header\nstring format\nuint8[] data\n" + _HDR,
    "sensor_msgs/msg/PointCloud2": (
        "std_msgs/Header header\nuint32 height\nuint32 width\nPointField[] fields\nbool is_bigendian\n"
        "uint32 point_step\nuint32 row_step\nuint8[] data\nbool is_dense\n" + _HDR +
        "\n================================================================================\n"
        "MSG: sensor_msgs/PointField\nuint8 INT8=1\nuint8 UINT8=2\nuint8 INT16=3\nuint8 UINT16=4\n"
        "uint8 INT32=5\nuint8 UINT32=6\nuint8 FLOAT32=7\nuint8 FLOAT64=8\nstring name\nuint32 offset\n"
        "uint8 datatype\nuint32 count"),
    "std_msgs/msg/String": "string data",
    "std_msgs/msg/Bool": "bool data",
}


def _bag_lidar(caminho):
    """Bag sintético: 10 imagens a 10 Hz, objetos e nuvens do G04 a 5 Hz, marcha-atrás
    engatada aos 0.45 s e pisca à esquerda aos 0.65 s."""
    import json

    from mcap_ros2.writer import Writer
    jpg = cv2.imencode(".jpg", np.zeros((48, 64, 3), np.uint8))[1].tobytes()
    with open(caminho, "wb") as f:
        w = Writer(f)
        sch = {k: w.register_msgdef(k, v) for k, v in _DEF.items()}
        hdr = lambda t: {"stamp": {"sec": int(t), "nanosec": int((t % 1) * 1e9)}, "frame_id": "x"}
        ns = lambda t: int(1_000_000_000 + t * 1e9)
        for k in range(10):
            t = k * 0.1
            w.write_message("/atlascar2/camera_tras/image_raw/compressed", sch["sensor_msgs/msg/CompressedImage"],
                            {"header": hdr(t), "format": "jpeg", "data": jpg},
                            log_time=ns(t + LATENCIA_CAMARA), publish_time=ns(t))
        for k in range(5):
            t = k * 0.2 + 0.05
            info = {"objetos": [_obj_lidar(CAM_X - (10.0 - k), 0.0)]}
            w.write_message("/g04/classificacao", sch["std_msgs/msg/String"], {"data": json.dumps(info)},
                            log_time=ns(t), publish_time=ns(t))
            pts = np.array([[-3.0 - k, 0.5, 0.2], [-4.0, -1.0, 0.4]], np.float32)
            campos = [{"name": n, "offset": 4 * i, "datatype": 7, "count": 1} for i, n in enumerate("xyz")]
            w.write_message("/g04/obstaculos", sch["sensor_msgs/msg/PointCloud2"],
                            {"header": hdr(t), "height": 1, "width": 2, "fields": campos, "is_bigendian": False,
                             "point_step": 12, "row_step": 24, "data": pts.tobytes(), "is_dense": True},
                            log_time=ns(t), publish_time=ns(t))
        for t, v in ((0.0, False), (0.45, True)):
            w.write_message("/atlascar2/marcha_atras", sch["std_msgs/msg/Bool"], {"data": v},
                            log_time=ns(t), publish_time=ns(t))
        for t, v in ((0.0, ""), (0.65, "esquerda")):
            w.write_message("/atlascar2/pisca", sch["std_msgs/msg/String"], {"data": v},
                            log_time=ns(t), publish_time=ns(t))
        w.finish()


def test_fonte_le_lidar_marcha_e_pisca_do_bag(tmp_path):
    import pytest
    pytest.importorskip("mcap_ros2")
    from percecao.app import _entregar_lidar
    from percecao.fontes import Fonte
    bag = str(tmp_path / "b.mcap")
    _bag_lidar(bag)
    fonte = Fonte(bag, avi_cache=str(tmp_path / "b.avi"))
    assert fonte.n == 10
    assert [fonte.marcha_atras_em(k) for k in (3, 4, 5)] == [False, False, True]
    assert [fonte.pisca_em(k) for k in (6, 7)] == [None, "esquerda"]
    l3 = fonte.lidar_em(3)                    # 0.3 s: a mensagem de 0.25 s (k=1)
    assert l3["objetos"][0] == 1 and abs(l3["objetos"][1] - 0.25) < 1e-6
    assert np.allclose(l3["nuvem"][2], [[-4.0, 0.5, 0.2], [-4.0, -1.0, 0.4]])
    assert fonte.lidar_em(0)["objetos"] is None          # antes da primeira

    class P:                                   # só regista o que o pipeline receberia
        def __init__(self):
            self.chamadas = []

        def lidar(self, t, objetos=None, nuvem=None):
            self.chamadas.append(("obj" if objetos is not None else "nuv", round(t, 2)))
    p, ja = P(), dict(objetos=-1, nuvem=-1)
    for k in range(10):
        _entregar_lidar(p, fonte.lidar_em(k), ja)
    assert [c for c in p.chamadas if c[0] == "obj"] == [("obj", t) for t in (0.05, 0.25, 0.45, 0.65, 0.85)]
    fonte.fechar()


# ------------------------------------------------------------------ zona cega do LiDAR (bag do G04)
def _tf_velodyne_do_urdf():
    from percecao.lidar_g04 import tf_velodyne
    return tf_velodyne()


def test_estacionamento_pose_do_lidar_igual_ao_urdf():
    from percecao.estacionamento import PARAMS, _rpy_para_matriz
    R, t = _tf_velodyne_do_urdf()
    assert np.allclose(PARAMS["lidar_xyz"], t, atol=1e-6)
    assert np.allclose(_rpy_para_matriz(*PARAMS["lidar_rpy"]), R, atol=1e-9)


def test_estacionamento_lidar_nao_ve_obstaculo_baixo_junto_ao_para_choques():
    est = Estacionamento()
    atras = lambda d: np.array([[X_PARA_CHOQUES - d, 0.0]])
    assert not est._visivel(atras(1.0), 1)[0]          # 1 m: abaixo do campo do VLP-16
    assert est._visivel(atras(3.0), 1)[0]              # 3 m: já se vê


def test_estacionamento_guarda_o_pilarete_que_entra_na_zona_cega():
    """O carro recua 1 m/s para um pilarete de 0,3 m: o LiDAR vê-o enquanto está no campo do
    VLP-16 (até ~1,8 m do para-choques) e depois não; a memória guarda-o."""
    est = Estacionamento()
    d0, r, vistos = 4.0, None, []
    for k in range(31):                                  # 3 s: acaba a 1,0 m
        t = k / 10.0
        d = d0 - 1.0 * t
        xy = np.repeat([[X_PARA_CHOQUES - d, 0.0]], 8, axis=0)      # ~8 pontos, como um pilarete real
        visto = bool(est._visivel(xy, 1, np.full(8, 0.3))[0])
        vistos.append(visto)
        r = est.atualizar(t, {"veic": {"bb": []}, "duas_rodas": {}, "peoes": {}}, G, (H, W), v=-1.0,
                          direcao=0.0, marcha_atras=True, lidar_xy=xy if visto else np.zeros((0, 2)),
                          lidar_z=np.full(8, 0.3) if visto else np.zeros(0))
    assert vistos[0] and not vistos[-1]
    assert r["setores"]["centro"]["d"] is not None and abs(r["setores"]["centro"]["d"] - 1.0) < 0.1
    assert r["setores"]["centro"]["estimado"]


def test_fusao_nuvem_sem_o_que_passa_por_cima_do_carro():
    f = FusaoLidar()
    # pilarete, um ramo e um resto de chão (z ~ 0)
    f.nuvem(0.0, np.array([[-3.0, 0.0, 0.5], [-3.0, 1.0, 2.6], [-2.8, 0.3, -0.04]]))
    out = f.associar({"veic": {"bb": []}, "duas_rodas": {"bb": []}, "peoes": {"bb": []}}, G, 0.0)
    assert len(out["nuvem_xy"]) == 1 and out["nuvem_xy"][0, 1] == 0.0


def test_estacionamento_esquece_objeto_alto_que_saiu_e_guarda_o_baixo():
    """Ambos a 1,2 m do para-choques e depois desaparecem: o alto (1,5 m) o LiDAR veria se
    lá estivesse -> sai; o baixo (0,3 m) está na zona cega -> fica (estimado)."""
    est = Estacionamento()
    vazio = {"veic": {"bb": []}, "duas_rodas": {}, "peoes": {}}
    alto, baixo = [X_PARA_CHOQUES - 1.2, 0.0], [X_PARA_CHOQUES - 1.2, -0.6]
    est.atualizar(0.0, vazio, G, (H, W), v=0.0, marcha_atras=True,
                  lidar_xy=np.repeat([alto, baixo], 8, axis=0), lidar_z=np.repeat([1.5, 0.3], 8))
    for k in range(1, 6):
        r = est.atualizar(k / 10.0, vazio, G, (H, W), v=0.0, marcha_atras=True,
                          lidar_xy=np.zeros((0, 2)), lidar_z=np.zeros(0))
    assert r["setores"]["centro"]["d"] is None
    assert r["setores"]["direita"]["d"] is not None


def test_estacionamento_sem_sinal_da_marcha_desliga_a_andar_para_a_frente():
    est = Estacionamento()
    vazio = {"veic": {"bb": []}, "duas_rodas": {}, "peoes": {}}
    for k in range(10):                                   # recua 1 s
        r = est.atualizar(k / 10.0, vazio, G, (H, W), v=-1.0)
    assert r["ativo"]
    for k in range(10, 30):                               # 2 s em frente a 1 m/s: ainda ligado
        r = est.atualizar(k / 10.0, vazio, G, (H, W), v=1.0)
    assert r["ativo"]
    for k in range(30, 45):                               # passa dos 3 m
        r = est.atualizar(k / 10.0, vazio, G, (H, W), v=1.0)
    assert not r["ativo"]


# ------------------------------------------------------------------ postes que o G04 dá como peões
def _poste(t, f, camara=True, caixa_pessoa=False):
    """Um "peão" do G04 a 6 m atrás da câmara, no corredor; a câmara vê-o (ou não) como pessoa."""
    f.objetos(t, ler_objetos_g04({"objetos": [_obj_lidar(CAM_X - 6.0, 0.0, "peao", 0.3, 0.3)]}))
    bb = [_caixa(6.0, 0.0, larg=0.5, alt=300)] if caixa_pessoa else []
    res = {"veic": {"bb": []}, "duas_rodas": {"bb": []}, "peoes": {"bb": bb}, "linhas": None,
           "ego": {"v": 0.0, "fonte": "externa"}}
    return res, f.associar(res, G, t, v_ego=0.0, camara=camara)


def test_fusao_peao_do_lidar_que_a_camara_nao_ve_passa_a_obstaculo():
    f, seg = FusaoLidar(), AnaliseSeguranca(linhas_params=LPAR)
    classes, alertas = [], []
    for k in range(15):
        res, out = _poste(k / 15.0, f)
        seg.analisar((H, W), res, k / 15.0)
        classes.append(out["so_lidar"][0]["classe"])
        alertas.append(any("PEAO" in a for _, a in res["seg"]["alertas"]))
    assert classes[0] == "peao" and classes[-1] == "obstaculo"
    assert not alertas[-1]


def test_fusao_sem_camara_o_peao_do_lidar_fica_peao():
    f = FusaoLidar()
    for k in range(15):
        _, out = _poste(k / 15.0, f, camara=False)
    assert out["so_lidar"][0]["classe"] == "peao"


def test_fusao_peao_que_a_camara_volta_a_ver_deixa_de_ser_poste():
    """Uma pessoa que o YOLO falhou 0,7 s e depois viu: quando volta a ficar só no LiDAR, é peão."""
    f = FusaoLidar()
    for k in range(10):
        _, out = _poste(k / 15.0, f)
    assert out["so_lidar"][0]["classe"] == "obstaculo"
    _poste(10 / 15.0, f, caixa_pessoa=True)
    _, out = _poste(11 / 15.0, f)
    assert out["so_lidar"][0]["classe"] == "peao"


def test_fusao_peao_que_a_camara_ve_fica_com_a_camara():
    f = FusaoLidar()
    for k in range(15):
        res, out = _poste(k / 15.0, f, caixa_pessoa=True)
    assert out["so_lidar"] == [] and res["peoes"]["confirmado"][0] is True


def test_g04_poste_com_altura_de_pessoa_mas_topo_alto_nao_e_peao():
    """Poste de 0,3 m de lado cuja base a remoção do solo cortou: 1,8 m de altura medida (como uma
    pessoa) mas o topo a 2,8 m. Uma pessoa de 1,75 m continua a ser peão."""
    import pytest
    pytest.importorskip("scipy")
    from percecao.lidar_g04 import parametros_g04, _importar_g04
    _, cls = _importar_g04()
    p = parametros_g04()[1]
    g = np.random.default_rng(0)
    coluna = lambda z0, z1: np.column_stack([g.uniform(-6.15, -5.85, 300), g.uniform(-0.15, 0.15, 300),
                                             g.uniform(z0, z1, 300)]).astype(np.float32)
    for c, esperado in ((coluna(1.0, 2.8), None), (coluna(0.05, 1.75), "peao")):
        det = cls.classificar_grupo(c, c.mean(axis=0, dtype=np.float64), p)
        assert (det and det["classe"]) == esperado


# ------------------------------------------------------------------ pacotes do Velodyne (sem ROS)
def _pacotes_vlp16(cena, n_pacotes=75, voltas=1):
    """Pacotes VLP-16 sintéticos (1206 bytes) de 'voltas' voltas: cena(origem (N, 3), direção
    (N, 3)) -> distância (N,) em m (0 = sem retorno), no referencial velodyne. O azimute avança
    0,4° por bloco, como a 600 rpm."""
    from percecao.velodyne import DESLOC_V, ELEVACAO, T_BLOCO, T_DISPARO, T_LASER
    el = np.radians(ELEVACAO)
    pacotes = []
    for k in range(n_pacotes * voltas):
        buf = bytearray()
        for b in range(12):
            az = ((k * 12 + b) * 40) % 36000
            buf += bytes([0xFF, 0xEE]) + int(az).to_bytes(2, "little")
            for disparo in range(2):
                rot = np.radians(((az + 40 * (np.arange(16) * T_LASER + disparo * T_DISPARO) / T_BLOCO) % 36000) * 0.01)
                u = np.column_stack([np.cos(el) * np.cos(rot), -np.cos(el) * np.sin(rot), np.sin(el)])
                n = np.column_stack([-np.sin(el) * np.cos(rot), np.sin(el) * np.sin(rot), np.cos(el)])
                d = cena(DESLOC_V[:, None] * n, u)
                for di in d:
                    buf += int(round(di / 0.002)).to_bytes(2, "little") + bytes([100])
        buf += bytes(6)
        pacotes.append(bytes(buf))
    return pacotes


def test_velodyne_descodifica_os_pacotes():
    from percecao.velodyne import descodificar
    paredes = lambda o, u: np.where(np.abs(u[:, 2]) < 0.2, 10.0, 0.0)   # só os lasers de ±1..11°
    xyz, anel = descodificar(_pacotes_vlp16(paredes))
    assert len(xyz) == 75 * 12 * 2 * 12 and set(anel) == set(range(2, 14))
    assert np.allclose(np.linalg.norm(xyz, axis=1), 10.0, atol=0.02)        # a 10 m em toda a volta
    el = np.degrees(np.arcsin(xyz[:, 2] / np.linalg.norm(xyz, axis=1)))
    assert np.allclose(el, np.array([-11, -9, -7, -5, -3, -1, 1, 3, 5, 7, 9, 11])[anel - 2], atol=0.1)
    az = np.degrees(np.arctan2(-xyz[:, 1], xyz[:, 0])) % 360
    assert az.max() - az.min() > 359                                        # a volta toda


def test_fonte_corre_o_g04_sobre_os_pacotes_do_bag(tmp_path):
    """Bag só com câmara e /velodyne_packets (sem /g04/*): a aplicação corre o G04 e encontra
    o carro estacionado 5,5 a 10 m atrás."""
    import pytest
    pytest.importorskip("mcap_ros2")
    pytest.importorskip("scipy")
    from mcap_ros2.writer import Writer

    from percecao.fontes import Fonte
    from percecao.lidar_g04 import tf_velodyne
    R, t = tf_velodyne()
    caixa = np.array([[-10.0, -0.9, 0.3], [-5.5, 0.9, 1.5]])

    def cena(o, u):                       # chão (z = 0) e a caixa, no base_footprint
        o = o @ R.T + t
        u = u @ R.T
        with np.errstate(divide="ignore", invalid="ignore"):
            d_chao = np.where(u[:, 2] < -1e-6, -o[:, 2] / u[:, 2], np.inf)
            t0 = (caixa[0] - o) / u
            t1 = (caixa[1] - o) / u
        tn = np.nanmax(np.minimum(t0, t1), axis=1)
        tf = np.nanmin(np.maximum(t0, t1), axis=1)
        d_caixa = np.where((tf >= tn) & (tn > 0), tn, np.inf)
        d = np.minimum(d_chao, d_caixa)
        return np.where(d < 100, d, 0.0)

    pac = _pacotes_vlp16(cena, voltas=1)
    defs = dict(_DEF)
    defs["velodyne_msgs/msg/VelodyneScan"] = (
        "std_msgs/Header header\nVelodynePacket[] packets\n" + _HDR
        + "\n================================================================================\n"
        "MSG: velodyne_msgs/VelodynePacket\nbuiltin_interfaces/Time stamp\nuint8[1206] data\n")
    jpg = cv2.imencode(".jpg", np.zeros((48, 64, 3), np.uint8))[1].tobytes()
    bag = str(tmp_path / "v.mcap")
    with open(bag, "wb") as f:
        w = Writer(f)
        sch = {k: w.register_msgdef(k, v) for k, v in defs.items()
               if k in ("sensor_msgs/msg/CompressedImage", "velodyne_msgs/msg/VelodyneScan")}
        ns = lambda s: int(1_000_000_000 + s * 1e9)
        hdr = lambda s: {"stamp": {"sec": int(s), "nanosec": int((s % 1) * 1e9)}, "frame_id": "velodyne"}
        for k in range(6):
            s = k * 0.1
            w.write_message("/atlascar2/camera_tras/image_raw/compressed", sch["sensor_msgs/msg/CompressedImage"],
                            {"header": hdr(s), "format": "jpeg", "data": jpg},
                            log_time=ns(s + LATENCIA_CAMARA), publish_time=ns(s))
        for k in range(3):
            s = k * 0.2 + 0.05
            w.write_message("/velodyne_packets", sch["velodyne_msgs/msg/VelodyneScan"],
                            {"header": hdr(s), "packets": [{"stamp": hdr(s)["stamp"], "data": p} for p in pac]},
                            log_time=ns(s), publish_time=ns(s))
        w.finish()
    fonte = Fonte(bag, avi_cache=str(tmp_path / "v.avi"))
    l = fonte.lidar_em(3)
    assert l["objetos"][0] == 1 and abs(l["objetos"][1] - 0.25) < 1e-6
    import json
    objs = json.loads(l["objetos"][2])["objetos"]
    assert [o["classe"] for o in objs] == ["veiculo"]
    # o LiDAR vê a face virada para nós e parte do tejadilho: a caixa começa nos -5,5 m
    assert -7.75 < objs[0]["centro_caixa"][0] < -5.5 and abs(objs[0]["centro_caixa"][1]) < 0.2
    nuv = l["nuvem"][2]
    assert len(nuv) and (nuv[:, 0] < -5.4).all()           # obstáculos = a frente da caixa
    fonte.fechar()


# ------------------------------------------------- montagem, relógio e INS (volta de 21/12/2026)
def _geo_montada(W=1280, H=720):
    from percecao.linhas import PARAMS, geometria_da_imagem
    from percecao.montagem import MONTAGENS, linhas_params
    return geometria_da_imagem(W, H, None, dict(PARAMS, **linhas_params(MONTAGENS["20261221"]["camara"])))


def test_geometria_com_a_camara_virada_e_inclinada():
    """A projeção tem de ser a do URDF (rpy da câmara no base_link), e o inverso voltar ao chão."""
    from percecao.estacionamento import _rpy_para_matriz
    from percecao.linhas import horizonte_em, img_para_chao, veic_para_img
    from percecao.montagem import MONTAGENS
    g, cam = _geo_montada(), MONTAGENS["20261221"]["camara"]
    R = _rpy_para_matriz(cam["roll"], cam["pitch"], cam["yaw"])
    for x, y in ((-6.0, 0.0), (-12.0, 2.0), (-20.0, -4.0)):          # chão, no base_link
        p = R.T @ (np.array([x, y, 0.0]) - [cam["x"], cam["y"], cam["z"]])
        u, v = g["cx"] - g["f"] * p[1] / p[0], g["cy"] - g["f"] * p[2] / p[0]
        uu, vv = veic_para_img(cam["x"] - x, -y, g)
        assert abs(u - uu) < 0.5 and abs(v - vv) < 1.5           # o horizonte é arredondado a 2 px
        X, Y = img_para_chao(uu, vv, g)
        assert abs(X - (cam["x"] - x)) < 1e-6 and abs(Y + y) < 1e-6
    # o eixo do carro foge para a esquerda da imagem (câmara virada para dentro) e o horizonte
    # está inclinado com a câmara
    assert veic_para_img(1e6, 0.0, g)[0] < 500
    for u in (0.0, 640.0, 1279.0):
        assert not math.isfinite(img_para_chao(u, horizonte_em(u, g) - 1, g)[0])
        assert math.isfinite(img_para_chao(u, horizonte_em(u, g) + 1, g)[0])


def test_geometria_sem_montagem_fica_como_era():
    """Câmara ao centro e alinhada: as fórmulas da Parte 1, píxel a píxel."""
    from percecao.linhas import PARAMS, geometria_da_imagem, img_para_chao, veic_para_img
    g = geometria_da_imagem(1280, 720, None, dict(PARAMS, inclinacao=7.98))
    for x, y in ((3.0, 1.0), (10.0, -2.0), (30.0, 4.0)):
        zc = x * g["c"] + g["h"] * g["s"]
        u, v = veic_para_img(x, y, g)
        assert abs(u - (g["cx"] - g["f"] * y / zc)) < 1e-6
        assert abs(v - (g["cy"] + g["f"] * (g["h"] * g["c"] - x * g["s"]) / zc)) < 1e-6
        assert np.allclose(img_para_chao(u, v, g), (x, y))


def test_montagem_do_bag_e_prioridade_dos_parametros():
    from percecao.montagem import MONTAGENS, aplicar, do_bag
    from percecao.pipeline import Config
    m = do_bag("data/bags_ros2/g06_atlascar2_20261221_112741_percurso1/")
    assert m is MONTAGENS["20261221"] and do_bag("g00_velodyne_20261119_113314_teste") is None
    cfg = aplicar(Config(linhas_params={"altura": 1.6}), m)
    assert cfg.linhas_params["altura"] == 1.6 and cfg.linhas_params["guinada"] < -5
    assert aplicar(Config(), None).linhas_params == {}


def test_ins_por_alinhar_nao_da_marcha_atras_falsa():
    """Arranque dentro do edifício: rumo do INS errado, mas o Doppler do GNSS vê o movimento."""
    from percecao.localizacao import NavegacaoINS, rumo_de_azimute
    ins = NavegacaoINS()
    ins.inspva(0.0, 7, 40.63, -8.66, 90.0, 0.0, -3.0)            # diz "para trás" a 3 m/s
    assert abs(ins.estado(0.0)[0] + 3.0) < 1e-6                  # sem desvios padrão: vale o estado
    ins.inspvax(0.0, 21.6, 2000.0)
    assert ins.estado(0.0) == (None, None)                       # nem rumo, nem posição
    ins.bestvel(0.0, 3.0, 270.0, True)
    ins.fix(0.0, 40.6305, -8.6601, True, 3.0)
    v, (lat, _, rumo) = ins.estado(0.1)
    assert v == 3.0 and lat == 40.6305 and abs(rumo - rumo_de_azimute(270.0)) < 1e-9
    ins.bestvel(0.2, 0.9, 10.0, True)                            # devagar: pode ser a recuar
    assert ins.estado(0.2)[0] is None
    ins.bestvel(0.3, 0.05, 10.0, True)
    assert ins.estado(0.3)[0] == 0.0
    ins.inspvax(0.4, 0.5, 1.0)                                   # alinhou
    ins.inspva(0.4, 3, 40.64, -8.66, 90.0, 0.0, -1.0)
    v, (lat, _, _) = ins.estado(0.4)
    assert abs(v + 1.0) < 1e-6 and lat == 40.64
    assert ins.estado(5.0) == (None, None)                       # deixou de chegar


def test_relogio_da_camara_atrasado():
    from percecao.sincronizacao import RelogioCamara
    r = RelogioCamara()
    for k in range(40):                                          # carimbo certo: não se mexe
        assert r.camara(k / 15 + 0.22, k / 15) == k / 15
    r = RelogioCamara()
    ts = [r.camara(k / 15 + LATENCIA_CAMARA, k / 15 - 0.98) for k in range(40)]
    assert np.allclose(ts, np.arange(40) / 15) and np.all(np.diff(ts) > 0)
    r = RelogioCamara()                                          # bag reproduzido mais tarde
    assert r.camara(5000.0, 10.0) == 10.0                        # sem LiDAR não há com que comparar
    for k in range(10):
        r.lidar(5000.0 + k / 10 + 0.15, 10.0 + k / 10)
    t = [r.camara(5000.0 + k / 15 + 0.21, 10.0 + k / 15 - 0.98) for k in range(1, 40)][-1]
    assert abs(t - (10.0 + 39 / 15)) < 0.02


def test_compose_nao_passa_argumentos_vazios_ao_launch():
    """'ros2 launch ... nome:=' (vazio) termina com "malformed launch argument": um .env com a
    variável vazia não pode chegar ao launch como argumento."""
    import re
    for f in ("compose.yaml", "compose.windows.yaml"):
        caminho = os.path.join(RAIZ, f)
        if not os.path.isfile(caminho):                          # na imagem Docker não vai o compose
            continue
        txt = open(caminho, encoding="utf-8").read()
        for bloco in re.findall(r"ros2 launch(?:.*\n)(?:      \S.*\n)*", txt):
            assert not re.search(r"\w+:=\$\{\w+:-\}", bloco), bloco


def test_topico_anunciado_mas_vazio_nao_conta(tmp_path):
    """O ESKF do G7 anunciou os tópicos mas não publicou: a navegação tem de vir do INS."""
    import pytest
    pytest.importorskip("mcap_ros2")
    from mcap.reader import make_reader
    from mcap_ros2.writer import Writer
    from percecao.fontes import _topicos_com_mensagens
    bag = str(tmp_path / "vazio.mcap")
    with open(bag, "wb") as f:
        w = Writer(f)
        s = w.register_msgdef("std_msgs/msg/Bool", _DEF["std_msgs/msg/Bool"])
        w.write_message("/com", s, {"data": True}, log_time=1, publish_time=1)
        w._writer.register_channel(topic="/sem", message_encoding="cdr", schema_id=s.id)
        w.finish()
    with open(bag, "rb") as f:
        assert _topicos_com_mensagens(make_reader(f).get_summary()) == {"/com"}


def test_parados_no_semaforo_o_carro_de_tras_continua_a_ser_o_seguidor():
    seg = AnaliseSeguranca(None, LPAR)
    for k in range(20):
        res = {"veic": {"bb": [_caixa(7.0, 0.0)], "id": [1]}, "ego": dict(v=0.0, fonte="externa")}
        r = seg.analisar((H, W), res, k / 15)
    assert res["veic"]["mov"][0] == "parado"
    assert r["seguidor"] is not None and r["estado_dist"] == "ok" and not r["alertas"]


def _nuvem_da_traseira(x, y0, y1, n=40):
    """Pontos do LiDAR (base_footprint) na face de um carro a x m, entre y0 e y1."""
    y = np.linspace(y0, y1, n)
    return np.c_[np.full(n, x), y, np.tile([0.4, 0.7, 1.0, 1.3], n // 4)]


def test_fusao_distancia_pelos_pontos_do_lidar_dentro_da_caixa():
    """O G04 não classificou o carro (nenhum objeto), mas o LiDAR vê-o: a distância vem daí."""
    f = FusaoLidar()
    parede = _nuvem_da_traseira(CAM_X - 25.0, -6.0, 6.0)
    f.nuvem(0.0, np.vstack([_nuvem_da_traseira(CAM_X - 9.4, -0.9, 0.9), parede]))
    res = {"veic": {"bb": [_caixa(10.0, 0.0), _caixa(10.0, 4.0)]}, "duas_rodas": {"bb": []}, "peoes": {"bb": []}}
    f.objetos(0.0, [])
    f.associar(res, G, 0.0)
    assert abs(res["veic"]["dist_lidar"][0] - 9.4) < 0.1 and res["veic"]["confirmado"][0] is True
    assert abs(res["veic"]["lat_lidar"][0]) < 0.3
    assert res["veic"]["dist_lidar"][1] is None                # ali o LiDAR só vê a parede ao fundo


def _angulo_morto(vrel, n=20, v=10.0):
    seg = AnaliseSeguranca(linhas_params=LPAR)
    for k in range(n):
        t = k / 15.0
        d = 6.0 + vrel * (n - 1 - k) / 15.0             # acaba a 6 m; vrel > 0 = a aproximar-se
        res = {"veic": {"bb": [_caixa(d, 3.4)], "id": [1], "ttc": [None], "dist_lidar": [d], "lat_lidar": [3.4],
                        "confirmado": [True]},
               "duas_rodas": {"bb": []}, "peoes": {"bb": []}, "linhas": None, "ego": {"v": v, "fonte": "externa"}}
        r = seg.analisar((H, W), res, t)
    return any("ANGULO MORTO" in a for _, a in r["alertas"])


def test_angulo_morto_so_com_quem_acompanha_ou_se_aproxima():
    assert _angulo_morto(0.0)                      # ao nosso lado, à nossa velocidade
    assert _angulo_morto(2.0)                      # a ultrapassar-nos
    assert not _angulo_morto(-10.0, n=8)           # estacionado: fomos nós que o passámos
    assert not _angulo_morto(-10.0, n=2)           # e logo que aparece, ainda sem movimento medido


def _ao_lado(caixa_de, v=9.0, n=8):
    """Avisos com um veículo na faixa ao lado; caixa_de(k) -> (caixa, distância medida)."""
    seg = AnaliseSeguranca(linhas_params=LPAR)
    avisos = []
    for k in range(n):
        bb, d = caixa_de(k)
        res = {"veic": {"bb": [bb], "id": [1], "ttc": [None], "dist_lidar": [d], "lat_lidar": [3.0], "confirmado": [True]},
               "duas_rodas": {"bb": []}, "peoes": {"bb": []}, "linhas": None, "ego": {"v": v, "fonte": "externa"}}
        avisos += [a for _, a in seg.analisar((H, W), res, k / 15.0)["alertas"]]
    return any("ANGULO MORTO" in a for a in avisos)


def test_estacionado_cortado_pela_borda_nao_esta_no_angulo_morto():
    # entra na imagem pela borda: o pedaço que se vê quase não se afasta, com o carro a 9 m/s
    assert not _ao_lado(lambda k: ([0.0, 130.0, 60.0 + 12 * k, 200.0], 6.0 + 0.05 * k), n=12)
    # mas quem lá fica depois de andarmos vários comprimentos de carro vem mesmo connosco
    assert _ao_lado(lambda k: ([0.0, 130.0, 150.0, 200.0], 6.0), n=30)
    # e quem foi medido inteiro e só depois chegou à borda (a ultrapassar) conta logo
    assert _ao_lado(lambda k: ([40.0 if k < 12 else 0.0, 130.0, 150.0, 200.0], 7.5 - 0.05 * k), n=20)


def test_peao_que_fica_para_tras_nao_e_perigo():
    def corre(vrel, v):
        seg = AnaliseSeguranca(linhas_params=LPAR)
        o = dict(X=2.0, Y=0.0, classe="peao", id=1, vrel=vrel, ttc=float("inf"), dimensoes=[0.4, 0.4, 1.7])
        res = {"veic": {"bb": []}, "duas_rodas": {"bb": []}, "peoes": {"bb": []}, "linhas": None,
               "ego": {"v": v, "fonte": "externa"}, "lidar": {"so_lidar": [o]}}
        return any("PEAO" in a for _, a in seg.analisar((H, W), res, 0.0)["alertas"])
    assert not corre(-0.8, 0.8)                                  # o carro sai da oficina e afasta-se dele
    assert corre(-0.8, 0.0) and corre(0.5, 0.8) and corre(None, 0.8) and corre(1.0, -1.0)


def test_ttc_minimo_so_da_nossa_faixa():
    from percecao.pipeline import ttc_minimo
    veic = dict(bb=[0, 0, 0], ttc=[0.1, 4.0, None], faixa=["img_dir", "ego", "ego"])
    assert ttc_minimo(dict(veic=veic, duas_rodas=dict(bb=[]))) == 4.0
    assert ttc_minimo(dict(veic=dict(bb=[0], ttc=[2.0]), duas_rodas=dict(bb=[]))) == 2.0      # sem faixas


def test_duas_linhas_juntas_de_mais_nao_sao_uma_faixa():
    from percecao.linhas import PARAMS as PL, DetetorLinhas, chave_ipm, geometria
    ch = chave_ipm(1280, 720, 222, dict(PL))
    det, g = DetetorLinhas(), geometria(tuple(ch))[0]
    c = lambda col, cob: dict(coef=[0.0, 0.0, col], rn_min=0.0, rn_max=1.0, tipo="continua", cobertura=cob)
    for _ in range(8):
        r = det._saida(ch, g, {"esq": c(100.0, 0.9), "dir": c(260.0, 0.8)}, [], 222)
    assert r["n"] == 2
    for _ in range(12):
        r = det._saida(ch, g, {"esq": c(130.0, 0.9), "dir": c(150.0, 0.5)}, [], 222)
    assert r["n"] == 1 and r["esq"] is not None


def test_linhas_so_nao_nascem_com_a_passadeira_perto():
    from percecao.linhas import PARAMS as PL, DetetorLinhas, chave_ipm, geometria
    ch = chave_ipm(1280, 720, 222, dict(PL))
    g = geometria(tuple(ch))[0]
    linha = dict(coef=[0.0, 0.0, 100.0], rn_min=0.0, rn_max=1.0, tipo="continua", cobertura=0.9)

    def nasce(dist):                                         # passadeira a esta distância da câmara
        det, r1 = DetetorLinhas(), (g["x_far"] - dist) * (PL["bev_h"] - 1.0) / (g["x_far"] - g["x_near"])
        det._marc_brutas = [("passadeira", r1 - 40, r1, 40, 240)]
        for _ in range(8):
            r = det._saida(ch, g, {"esq": linha, "dir": None}, [], 222)
        return r["esq"] is not None
    assert nasce(12.0) and not nasce(6.0)


def test_rotacao_do_carro_pelo_rumo_do_g7():
    from percecao.pipeline import Pipeline
    p = Pipeline.__new__(Pipeline)
    p._rumos = []
    w = [p._rotacao_do_rumo(k / 15.0, math.pi - 0.05 + 0.2 * k / 15.0) for k in range(20)]   # passa por +-pi
    assert w[0] is None and abs(w[-1] - 0.2) < 1e-6
    assert p._rotacao_do_rumo(20 / 15.0, None) is None and p._rumos == []
    assert p._rotacao_do_rumo(1.4, 0.0) is None                 # recomeça do zero


def test_desenho_aceita_objetos_mais_finos_do_que_um_pixel():
    from percecao.desenho import desenhar
    res = {"veic": {"bb": []}, "duas_rodas": {"bb": []}, "peoes": {"bb": []}, "ego": {"v": 5.0, "fonte": "externa"}}
    seg = AnaliseSeguranca(linhas_params=LPAR)
    f = FusaoLidar()
    f.objetos(0.0, ler_objetos_g04({"objetos": [_obj_lidar(-8.0, 3.0, "obstaculo", 0.02, 0.02)]}))
    f.associar(res, G, 0.0)
    seg.analisar((H, W), res, 0.0)
    assert desenhar(np.zeros((H, W, 3), np.uint8), res).shape == (H, W, 3)


def test_calibracao_encontra_a_pose_da_camara_pela_tinta():
    """Tinta sintética vista pelo LiDAR e desenhada na imagem com uma pose conhecida."""
    import importlib.util
    caminho = os.path.join(RAIZ, "tools", "calibrar_montagem.py")
    if not os.path.isfile(caminho):                              # na imagem Docker não vão as tools
        return
    spec = importlib.util.spec_from_file_location("calibrar", caminho)
    cal = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cal)
    pose = np.array([math.radians(-10), math.radians(9.5), math.radians(-7), -1.2, -0.6, 1.7])
    rng, cenas = np.random.default_rng(3), []
    for k in range(12):
        riscas = [(rng.uniform(-4, 4), rng.uniform(-0.9, 0.9)) for _ in range(5)]     # y = a + b (x + 6)
        im = np.zeros((720, 1280), np.uint8)
        for a, b in riscas:
            x = np.linspace(-14, -2.6, 60)
            P = [np.c_[x, a + b * (x + 6) + s, 0 * x] for s in (-0.08, 0.08)]
            u0, v0, _ = cal.projetar(P[0], pose)
            u1, v1, _ = cal.projetar(P[1], pose)
            cv2.fillPoly(im, [np.round(np.r_[np.c_[u0, v0], np.c_[u1, v1][::-1]]).astype(np.int32)], 255)
        X, Y = np.meshgrid([-3.8, -4.4, -5.2, -6.3, -8.0, -10.5], np.arange(-5, 5, 0.04))
        X, Y = X.ravel(), Y.ravel()
        na_tinta = np.any([np.abs(Y - a - b * (X + 6)) < 0.08 for a, b in riscas], axis=0)
        d = np.minimum(cv2.distanceTransform(1 - (im > 0).astype(np.uint8), cv2.DIST_L2, 3), 60)[::2, ::2]
        cenas.append((d.astype(np.float32), np.c_[X, Y, 0 * X], np.where(na_tinta, 3.0, 0.0)))
    eixo = cal._rpy_para_matriz(pose[2], pose[1], pose[0])[0]
    foe = (cal.CX - cal.F * eixo[1] / eixo[0], cal.CY - cal.F * eixo[2] / eixo[0])
    x, nota = cal.ajustar_camara(cenas, foe, -7.0, n=1500)
    assert nota > 0.6
    assert np.abs(x[3:] - pose[3:]).max() < 0.08 and np.degrees(np.abs(x[:3] - pose[:3])).max() < 0.6


def test_a_estacionar_so_ficam_os_avisos_do_assistente():
    from percecao.pipeline import Pipeline
    seg = dict(seguidor={"d": 2.0}, estado_dist="atencao", livre_atras=2.0,
               alertas=[("perigo", "PEAO ATRAS A 2.0 m"), ("atencao", "VEICULO ATRAS A 2 m (< 3 m)"),
                        ("atencao", "VEICULO NO ANGULO MORTO (DIREITA)")])
    Pipeline._avisos_a_estacionar(seg, dict(d_toque=1.2, d_min=1.2, nivel="amarelo"))
    assert [a for _, a in seg["alertas"]] == ["PEAO ATRAS A 2.0 m", "MARCHA-ATRAS: OBSTACULO A 1.2 m"]
    assert seg["livre_atras"] == 1.2 and seg["estado_dist"] == "livre"
    seg = dict(seguidor={"d": 3.0}, estado_dist="perigo", alertas=[("perigo", "RISCO DE COLISAO TRASEIRA")])
    Pipeline._avisos_a_estacionar(seg, dict(d_toque=None, d_min=None, nivel="livre"))
    assert seg["alertas"] and seg["seguidor"] is not None


def test_estacionamento_ignora_pontos_soltos_do_lidar():
    """Restos do chão (1 a 4 pontos soltos) não são um obstáculo; um pilarete é."""
    vazio = {"veic": {"bb": []}, "duas_rodas": {}, "peoes": {}}
    for n, ha in ((2, False), (8, True)):
        est = Estacionamento()
        r = est.atualizar(0.0, vazio, G, (H, W), v=-0.5, marcha_atras=True, direcao=0.0,
                          lidar_xy=np.repeat([[X_PARA_CHOQUES - 2.0, 0.0]], n, axis=0),
                          lidar_z=np.full(n, 0.42))
        assert (r["d_min"] is not None) is ha


def test_estacionamento_nao_liga_com_o_ruido_da_velocidade_da_camara():
    vazio = {"veic": {"bb": []}, "duas_rodas": {}, "peoes": {}}
    def liga(v, visual, dur):
        est = Estacionamento()
        for k in range(int(dur * 15) + 1):
            r = est.atualizar(k / 15.0, vazio, G, (H, W), v=v, direcao=0.0, visual=visual)
        return r["ativo"]
    assert not liga(-0.2, True, 3.0) and not liga(-0.6, True, 0.5)     # ruído
    assert liga(-0.6, True, 1.5) and liga(-0.2, False, 1.0)            # a recuar mesmo


def test_seguranca_distancias_atras_sao_do_para_choques():
    from percecao.seguranca import AnaliseSeguranca
    o = dict(grupo="peoes", i=0, d=3.0, lat=0.0, faixa="ego", vrel=None, ttc=float("inf"),
             cortada=False, id=1, mov="", borda=False)
    s = AnaliseSeguranca(dict(para_choques=0.44))._resumo([o], None, None, 0.0)
    assert abs(s["livre_atras"] - 2.56) < 1e-9 and s["alertas"][0][1] == "PEAO ATRAS A 2.6 m"


def test_ttc_e_distancia_do_seguidor_sao_do_para_choques():
    seg = AnaliseSeguranca(dict(para_choques=1.2), LPAR)
    for k in range(15):
        t = k / 10.0
        d = 12.0 - 4.0 * t                                     # à câmara; 1,2 m a menos ao para-choques
        res = {"veic": {"bb": [_caixa(14.0, 0.0)], "id": [1], "ttc": [None],
                        "dist_lidar": [d], "lat_lidar": [0.0], "confirmado": [True]},
               "ego": {"v": 10.0, "fonte": "externa"}}
        r = seg.analisar((H, W), res, t)
    assert abs(res["veic"]["ttc"][0] - (d - 1.2) / 4.0) < 0.3
    assert abs(r["seguidor"]["d"] - (d - 1.2)) < 1e-6 and res["veic"]["dist"][0] == d
    assert f"ATRAS A {d - 1.2:.0f} m" in r["alertas"][0][1]


def test_perigo_nao_se_perde_quando_a_distancia_passa_para_o_lidar():
    seg = AnaliseSeguranca()
    seg._hist = {("veic", 1): [(0.0, 9.0)], ("veic", 1, "lidar"): [(5.9, 3.0)]}
    seg._perigo, seg._em_perigo, seg._t = {("veic", 1): (3, 5.9)}, {("veic", 1)}, 6.0
    seg._limpar(6.0)
    assert ("veic", 1) in seg._em_perigo
    seg._limpar(12.0)                                          # desapareceu mesmo
    assert not seg._em_perigo and not seg._perigo


def test_lado_pedido_impossivel_fica_pela_candidata_mais_barata():
    seg = dict(SEG, mudanca={"esquerda": ("proibido", "linha continua"), "direita": ("livre", "")})
    r = Manobras().atualizar({"veic": {"bb": []}}, seg, 13.9, lado_pedido="esquerda")
    ficar = [c for c in r["candidatas"] if c["lado"] == "ficar" and c["valida"]]
    assert r["escolhida"]["custo"] == min(c["custo"] for c in ficar)


def test_lado_ocupado_so_abre_ao_fim_de_um_tempo_livre():
    m = Manobras()
    livre, ocup = {"esquerda": ("livre", ""), "direita": ("livre", "")}, {"esquerda": ("ocupado", "veic 1"), "direita": ("livre", "")}
    assert m.segurar(ocup, 0.0)["esquerda"][0] == "ocupado"            # fecha logo
    man = m.atualizar({"veic": {"bb": []}}, SEG, 13.9, lado_pedido="esquerda")
    assert man["escolhida"]["lado"] == "esquerda"
    r = m.segurar(man["lados"], 0.2, man)                               # o veículo falhou nesta imagem
    assert r == ocup and man["lados"] == ocup and man["escolhida"]["lado"] == "ficar"
    assert not any(c["valida"] for c in man["candidatas"] if c["lado"] == "esquerda")
    assert m.segurar(livre, 0.8) == livre                               # 0,8 s seguidos sem ninguém
    m.segurar(ocup, 5.0)
    assert m.segurar(livre, 1.0) == livre                               # o bag recomeçou


def _ver(m, lados, seg, t0, t1, dt=0.1):
    for k in range(int(round((t1 - t0) / dt)) + 1):
        r = m.confirmar(lados, seg, t0 + k * dt)
    return r["esquerda"]


def test_lado_so_e_livre_se_houver_faixa():
    m, livre = Manobras(), {"esquerda": ("livre", ""), "direita": ("ocupado", "veic 1")}
    seg = lambda tipo, **k: dict(tipos_linha={"esquerda": tipo}, **k)
    man = m.atualizar({"veic": {"bb": []}}, SEG, 13.9, lado_pedido="esquerda")
    r = m.confirmar(livre, seg("estimada"), 0.0, man)                       # só o passeio ao lado
    assert r == {"esquerda": ("incerto", "faixa nao vista"), "direita": ("ocupado", "veic 1")}
    assert man["lados"] == r and man["escolhida"]["lado"] == "ficar"
    assert _ver(m, livre, seg("tracejada"), 1.0, 2.5)[0] == "incerto"       # um risco que aparece um instante
    assert _ver(m, livre, seg("tracejada"), 10.0, 12.2)[0] == "livre"
    assert _ver(m, livre, seg(None), 12.3, 15.0)[0] == "livre"              # a linha falha, a faixa continua lá
    assert _ver(m, livre, seg(None), 15.1, 17.0)[0] == "incerto"
    assert _ver(m, livre, seg("tracejada", amarelas={"esquerda"}), 20.0, 23.0)[0] == "incerto"   # a do passeio
    _ver(m, livre, seg("tracejada"), 30.0, 33.0)
    assert m.confirmar(livre, seg("continua"), 33.1)["esquerda"][0] == "incerto"


def test_fila_de_carros_parados_nao_e_faixa_livre():
    m, livre = Manobras(), {"esquerda": ("livre", ""), "direita": ("livre", "")}
    seg = lambda *p: dict(tipos_linha={"esquerda": "tracejada"}, parados=set(p))
    assert _ver(m, livre, seg(), 0.0, 3.0)[0] == "livre"
    assert _ver(m, livre, seg("esquerda"), 3.1, 3.5) == ("ocupado", "parados ao lado")
    assert _ver(m, livre, seg(), 3.6, 6.0)[0] == "ocupado"                  # espaço entre dois carros da fila
    assert _ver(m, livre, seg(), 6.1, 7.5)[0] == "livre"


def test_linha_amarela_do_passeio():
    from percecao.linhas import PARAMS, _tipo_linha
    canal = lambda: np.full((100, 100), 40.0, np.float32)
    branco, amarelo = canal(), canal() * 0
    branco[:, 49:52], amarelo[:, 49:52] = 100.0, 20.0
    marcas = branco > 90
    g = dict(ppm=20.0, x_far=20.0, x_near=3.0)
    for am, esperado in ((amarelo, True), (amarelo * 0, False)):
        c = dict(coef=[0.0, 0.0, 50.0], rn_min=0.0, rn_max=1.0)
        assert _tipo_linha(c, marcas, marcas, g, PARAMS, (branco, am))[0] == "continua"
        assert c["amarela"] is esperado


def test_resumo_das_manobras():
    from percecao.manobras import resumo
    linha = lambda v, por, e, d, L=None: dict(man_validas=v, man_invalida_por=por, mudar_esq=e, mudar_dir=d, larg_faixa=L)
    r = resumo([linha(None, None, "livre", "livre"), linha(9, "", "livre", "livre", 3.2),
                linha(3, "lidar+veic", "ocupado", "ocupado"), linha(6, "linha", "proibido", "livre")])
    assert r["ciclos"] == 3 and r["com_valida"] == 100.0 and r["larg_faixa"] == 3.2
    assert set(r["invalidadas"]) == {"câmara (G6)", "LiDAR (G04)", "linha contínua"}
    assert abs(r["lados"]["direita"]["livre"] - 200 / 3) < 1e-9
    assert resumo([linha(None, None, "livre", "livre")]) is None


def test_opcoes_do_yolo_no_processador():
    pytest.importorskip("ultralytics")
    from percecao.acelerar import opcoes
    assert opcoes("cpu") == {"device": "cpu"}                           # 16 bits só na placa gráfica


def test_imagem_do_ros_yuv_e_linhas_com_enchimento():
    import cv2
    from types import SimpleNamespace
    from percecao.imagem import descodificar
    bgr = np.zeros((4, 6, 3), np.uint8)
    bgr[:] = (30, 60, 200)
    y, u, v = cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV)[0, 0]
    yuyv = np.tile(np.array([y, u, y, v], np.uint8), (4, 3))
    uyvy = np.tile(np.array([u, y, v, y], np.uint8), (4, 3))
    enche = lambda a: np.hstack([a, np.full((4, 5), 255, np.uint8)])
    for cod, a in (("yuv422", uyvy), ("yuv422_yuy2", yuyv), ("bgr8", bgr.reshape(4, 18)),
                   ("rgb8", bgr[:, :, ::-1].reshape(4, 18))):
        m = SimpleNamespace(height=4, width=6, encoding=cod, step=a.shape[1] + 5, data=enche(a).tobytes())
        assert np.abs(descodificar(m).astype(int) - bgr).max() <= 45, cod
    assert descodificar(SimpleNamespace(data=b"", encoding="bayer")) is None


def test_mensagens_da_parte_2():
    pytest.importorskip("va_percecao_msgs")
    from std_msgs.msg import Header
    from va_g06 import conversao
    est = dict(ativo=True, d_toque=3.0, d_min=0.4)
    assert abs(conversao.seguranca({"estac": est}, Header()).espaco_livre_atras - 0.4) < 1e-6
    c = dict(lado="esquerda", T=4.0, valida=True, motivo="", custo=1.0, x=np.arange(5.0), y=np.arange(5.0))
    _, caminho = conversao.manobras({"manobras": dict(ativo=True, candidatas=[c], escolhida=c)}, Header())
    q = caminho.poses[2].pose.orientation                      # a 45 graus
    assert abs(2 * math.atan2(q.z, q.w) - math.pi / 4) < 1e-6


def test_rotulos_nao_ficam_por_baixo_dos_cartoes():
    from percecao import desenho
    cartao = (0, 0, 400, 300)
    img = np.zeros((720, 1280, 3), np.uint8)
    ocup = [cartao]
    desenho._rotulos(img, [([50, 100, 60, 400], (0, 200, 0), "carro 1")], [], ocup, 1.0)
    r = ocup[-1]
    assert len(ocup) == 2 and r[1] >= cartao[3]            # passou para baixo da caixa
    assert not img[:300, :400].any()


def test_avisos_de_atencao_nao_piscam():
    from percecao.seguranca import AnaliseSeguranca
    s = AnaliseSeguranca()
    um = lambda d: [("atencao", f"VEICULO ATRAS A {d} m (< 20 m)")]
    assert s._firmes(um(9), 0.0) == []                               # acabou de aparecer
    assert s._firmes([], 0.1) == [] and s._firmes([], 0.6) == []     # uma só imagem: nunca se vê
    for k in range(5):
        r = s._firmes(um(9 - k), 1.0 + 0.1 * k)
    assert r == um(5)                                                # dura: mostra-se, atualizado
    assert s._firmes([], 1.5) == um(5) and s._firmes([], 1.8) == []  # e não desaparece logo
    assert s._firmes([("perigo", "X")], 2.0) == [("perigo", "X")]    # o perigo não espera


def _so_lidar(visto_antes, camara=True):
    """Um "veículo" que só o LiDAR vê, a 6 m na nossa faixa, com o carro a andar."""
    from percecao.seguranca import AnaliseSeguranca
    s = AnaliseSeguranca(linhas_params=LPAR)
    for k in range(10):
        o = dict(id=3, classe="veiculo", X=6.0, Y=0.0, vrel=0.0, ttc=float("inf"))
        res = {"veic": {"bb": []}, "duas_rodas": {"bb": []}, "peoes": {"bb": []}, "linhas": None,
               "ego": {"v": 8.0, "fonte": "externa"}, "lidar": dict(so_lidar=[o], camara=camara)}
        if visto_antes:
            s._em_marcha.append((k / 15.0, 7.0, 0.0))
        r = s.analisar((H, W), res, k / 15.0)
    return r


def test_veiculo_so_do_lidar_conta_se_a_camara_o_viu_a_andar():
    assert _so_lidar(False)["seguidor"] is None and not _so_lidar(False)["alertas"]
    assert _so_lidar(True)["seguidor"] is not None
    assert _so_lidar(False, camara=False)["seguidor"] is not None    # de noite vale o LiDAR
    assert _so_lidar(False)["livre_atras"] is not None               # como obstáculo conta sempre


def test_passadeira_grande_nao_sobe_o_limiar_acima_do_branco():
    from percecao.linhas import PARAMS as PL, DetetorLinhas, chave_ipm, geometria
    g = geometria(tuple(chave_ipm(1280, 720, 222, dict(PL))))[0]
    det = DetetorLinhas()
    bh, bw = 360, 280
    img = np.full((bh, bw), 110.0, np.float32)
    passo = int(1.0 * g["ppm"])
    for c in range(10, bw - passo, passo):                           # barras de 0,5 m, metade da imagem
        img[120:330, c:c + passo // 2] = 245.0
    for _ in range(3):
        r = det._marcacoes(img, np.ones((bh, bw), bool), g)
    assert [m["tipo"] for m in r] == ["passadeira"]


def _marcas(pinta, luz=False):
    """Tipos das marcações numa vista de cima sintética; pinta(img, m_lateral, m_fundo)."""
    from percecao.linhas import PARAMS as PL, DetetorLinhas, chave_ipm, geometria
    g = geometria(tuple(chave_ipm(1280, 720, 222, dict(PL))))[0]
    bh, bw = 360, 280
    img = np.random.default_rng(0).normal(110.0, 4.0, (bh, bw)).astype(np.float32)
    if luz:                                                          # chão molhado a contraluz
        img += np.clip((np.arange(bw) - 170) / 60.0, 0, 1)[None, :].astype(np.float32) * 135.0
    pinta(img, g["ppm"], (bh - 1.0) / (g["x_far"] - g["x_near"]))
    det = DetetorLinhas()
    for _ in range(3):
        r = det._marcacoes(np.clip(img, 0, 255), np.ones((bh, bw), bool), g)
    return [m["tipo"] for m in r]


def test_passadeira_em_lomba_com_xadrez_e_contraluz():
    def lomba(img, p, q):
        for c in range(3):                                           # só 3 barras fora do clarão
            img[int(5 * q):int(9 * q), int((0.3 + c) * p):int((0.8 + c) * p)] = 240.0
        for k in range(6):                                           # rampa em xadrez, dos dois lados
            for y in (3.5, 10.5):
                a = y + 0.5 * (k % 2)
                img[int(a * q):int((a + 0.5) * q), int(k * 0.5 * p):int((k + 1) * 0.5 * p)] = 240.0
    assert _marcas(lomba, luz=True) == ["passadeira"]


def _transversais(*inicios, esp=0.45):
    def pinta(img, p, q):
        for y in inicios:
            img[int(y * q):int((y + esp) * q), int(0.5 * p):int(3.7 * p)] = 245.0
    return pinta


def test_guias_de_abrandamento_nao_sao_passadeira():
    assert _marcas(_transversais(9.0, 9.7)) == ["guias"]
    assert _marcas(_transversais(3.0, 3.7, 7.5, 8.2, 12.0, 12.7)) == ["guias"] * 3
    assert _marcas(_transversais(6.0, 7.2, 8.4, 9.6)) == ["passadeira"]     # atravessada, à saída da garagem
    assert _marcas(_transversais(9.0)) == ["linha_paragem"]


def _sinal(cor_aro, azul=(200, 80, 10)):
    import cv2
    im = np.full((78, 78, 3), 200, np.uint8)
    cv2.circle(im, (39, 39), 30, cor_aro, -1, cv2.LINE_AA)
    cv2.circle(im, (39, 39), 24, azul, -1, cv2.LINE_AA)
    return im


def test_sinais_votacao_no_tempo_e_na_categoria():
    from percecao.sinais_treinados import GENERICO, Votacao
    d = lambda c, g, rec, x=100.0: dict(bb=[x, 50.0, 60.0, 60.0], c=c, sc=0.9, g=g, p=[], rec=rec)
    branco = np.full((78, 78, 3), 230, np.uint8)
    v = Votacao()
    for k in range(4):
        r = v.atualizar([d(0, [(2, 0.8)], branco)], k / 15.0)
    r = v.atualizar([d(0, [(1, 0.9)], branco)], 4 / 15.0)            # uma leitura errada não troca o nome
    assert r == ["C13-50"]
    assert Votacao().atualizar([d(1, [(2, 0.9)], branco)], 0.0) == [GENERICO[1]]   # 50 não é de perigo
    assert Votacao().atualizar([d(2, [(38, 0.9)], _sinal((230, 230, 230)))], 0.0) == ["C15"]
    assert Votacao().atualizar([d(2, [(40, 0.9)], _sinal((200, 80, 10)))], 0.0) == ["D4"]
    assert Votacao().atualizar([d(2, [(40, 0.9)], branco)], 0.0) == [None]         # não é azul


def test_a_recuar_nao_ha_linhas_de_paragem_nem_divisoria():
    from types import SimpleNamespace
    from percecao.pipeline import Pipeline

    def corre(v, w=0.0, ativo=False):
        res = dict(ego=dict(v=v, w=w), linhas=dict(n=1, esq=object(), dir=None, outras=[], divisoria=object(), marcacoes=[
            dict(tipo="passadeira"), dict(tipo="linha_paragem")]))
        Pipeline._linhas_nas_manobras(SimpleNamespace(estac=SimpleNamespace(ativo=ativo)), res)
        return res["linhas"]["divisoria"] is not None, [m["tipo"] for m in res["linhas"]["marcacoes"]]

    tudo = ["passadeira", "linha_paragem"]
    assert corre(8.0) == (True, tudo)
    assert corre(4.0, w=0.4) == (False, tudo)                         # a virar numa esquina
    assert corre(-1.0) == corre(0.0, ativo=True) == (False, ["passadeira"])


def test_ttc_so_da_caixa_impossivel_nao_conta():
    from percecao.seguranca import AnaliseSeguranca
    s = AnaliseSeguranca()
    ttc = lambda t, d: s._ttc("veic", t, d, None, 0.0, 0.5, "")
    assert math.isinf(ttc(0.44, 15.0))                       # 34 m/s: um carro a destapar-se atrás da porta
    assert ttc(0.8, 6.0) == 0.8                              # 7,5 m/s: possível


def test_carro_a_sair_pela_borda_continua_na_faixa_ao_lado():
    from percecao.seguranca import AnaliseSeguranca
    s, faixas = AnaliseSeguranca(linhas_params=LPAR), []
    for k in range(10):
        lat = -3.2 if k < 5 else -1.4                        # o canto que se vê parece mais ao centro
        res = {"veic": {"bb": [[W - 400, 60, 399, 600]], "id": [7], "ttc": [None],
                        "dist_lidar": [2.8], "lat_lidar": [lat]},
               "duas_rodas": {"bb": []}, "peoes": {"bb": []}, "linhas": None,
               "ego": {"v": 8.0, "fonte": "externa"}}
        s.analisar((H, W), res, k / 15.0)
        faixas.append(res["veic"]["faixa"][0])
    assert set(faixas) == {"img_dir"}


def _avisos_atras(passos, v):
    """Avisos de "veículo atrás" com um só veículo na nossa faixa: passos = [(id, distância, caixa)]."""
    from percecao.seguranca import AnaliseSeguranca
    s, n = AnaliseSeguranca(linhas_params=LPAR), 0
    for k, (oid, d, bb) in enumerate(passos):
        res = {"veic": {"bb": [bb], "id": [oid], "ttc": [None], "dist_lidar": [d], "lat_lidar": [0.0]},
               "duas_rodas": {"bb": []}, "peoes": {"bb": []}, "linhas": None,
               "ego": {"v": v, "fonte": "externa"}}
        n += any("VEICULO ATRAS" in a for _, a in s.analisar((H, W), res, k / 15.0)["alertas"])
    return n


def test_fila_de_estacionados_nao_e_veiculo_atras():
    inteira, v = [W // 2 - 40, 200, 80, 60], 13.0
    # o seguidor dá um número novo ao carro que está a ~24 m de cinco em cinco imagens
    assert _avisos_atras([(k // 5, 23.0 + 0.8 * (k % 5), inteira) for k in range(60)], v) == 0
    assert _avisos_atras([(7, 23.0, inteira)] * 60, v) > 30             # e quem vem mesmo atrás conta


def test_estacionado_a_entrar_pela_borda_na_nossa_faixa():
    v = 4.7                                                  # a caixa cresce e parece aproximar-se
    d = [3.8] * 5 + [1.5 + 0.28 * k for k in range(25)]
    assert _avisos_atras([(3, x, [0, 130, 60 + 9 * k, 350]) for k, x in enumerate(d)], v) == 0
    # quem já se viu inteiro atrás de nós e depois toca na borda continua a contar
    assert _avisos_atras([(3, 4.0, [200 if k < 20 else 0, 130, 300, 350]) for k in range(50)], v) > 35


def _volta_pequena():
    tr = Trajeto()
    for k in range(200):
        tr.atualizar(k * 0.5, 40.63 + 2e-5 * k, -8.65 + 1e-5 * k)
        if k in (50, 120):
            tr.evento(k * 0.5, "atencao" if k == 50 else "perigo", "VEICULO ATRAS A 9 m (< 12 m)")
    return tr


def test_quadro_do_mapa_da_volta():
    from percecao import mapa
    tr = _volta_pequena()
    img = mapa.quadro(tr, 640, 360)
    assert img.shape == (360, 640, 3) and img.dtype == np.uint8
    azul = (np.abs(img[:, 200:].astype(int) - (255, 190, 120)).max(axis=2) < 40)
    assert azul.sum() > 100                                  # o percurso está lá (BGR)
    assert mapa.do_resultado([dict(nav=dict(trajeto=tr)), dict(nav=None)]) is tr
    assert mapa.do_resultado([dict(nav=None)]) is None and mapa.do_resultado([]) is None


# ------------------------------------------------------------------ textos e resumo da aplicação
def test_textos_para_ler_tem_acentos_e_virgula():
    from percecao import textos
    assert textos.frase("VEICULO ATRAS A 9.5 m (< 31 m)") == "Veículo atrás a 9,5 m (< 31 m)"
    assert textos.frase("VEICULO NO ANGULO MORTO (DIREITA)") == "Veículo no ângulo morto (direita)"
    marcs = [dict(tipo="guias"), dict(tipo="guias"), dict(tipo="passadeira")]
    assert textos.marcacoes(marcs) == "2× guias de abrandamento, passadeira"
    assert textos.relogio(83.4) == "1:23" and textos.duracao(3700) == "1 h 01 min"
    assert textos.linhas(dict(n=1, dir=dict(tipo="continua"))) == "1 (dir: contínua)"


def test_veiculos_diferentes_so_conta_os_seguidos_um_segundo():
    from percecao.app import contar_diferentes
    # o 1 vê-se sempre; de 5 em 5 imagens aparece um número novo, de relance
    rs = [dict(veic=dict(id=[1, 100 + k // 5, -1, None]), duas_rodas=dict(id=[]), peoes={}) for k in range(60)]
    assert contar_diferentes(rs, fps=15.0) == dict(veic=1, duas_rodas=0, peoes=0)


def test_graficos_da_analise(tmp_path):
    pytest.importorskip("matplotlib")         # só na aplicação: a imagem Docker não o traz
    from percecao import graficos
    st = [dict(frame=k, t=k / 15, nlinhas=2, nveic=k % 4, nduas=0, npeoes=1, nsinais=0, estado_dist="ok",
               ttc_min=float("inf") if k % 2 else 4.0, dist_atras=None if k < 10 else 12.0) for k in range(1500)]
    graficos.desenhar(st, False, 1.0, str(tmp_path))
    assert sorted(f.name for f in tmp_path.iterdir()) == ["graf_deteccoes.png", "graf_distancia.png", "graf_ttc.png"]
    x, y = graficos._por_segundo(np.arange(1500) / 15, np.arange(1500.0))
    assert len(x) == 100 and y[0] == 14                      # o máximo de cada segundo


# ------------------------------------------------------------------ passadeiras gastas e lancis
def _chao_zebra(contrastes, ppm=58, ppm_r=24):
    """Vista de cima com barras de 0,5 m de 1 em 1 m; contrastes = níveis acima do asfalto."""
    im = np.full((360, 280), 150, np.uint8)
    for k, c in enumerate(contrastes):
        im[200:270, 20 + k * ppm:20 + k * ppm + 29] = 150 + c
    im[20:60, 240:270] = 255                                      # tinta de referência na imagem
    return im, np.ones(im.shape, bool), 150.0, 255.0, float(ppm), float(ppm_r)


def test_passadeira_com_barras_gastas():
    from percecao.linhas import DetetorLinhas
    z = lambda *c: len(DetetorLinhas._zebra(*_chao_zebra(c)))
    assert z(100, 100, 100, 100) == 1
    assert z(100, 100, 26, 26) == 1                               # duas certas, duas quase apagadas
    assert z(100, 100, 0, 100) == 1                               # três certas, uma sumida
    assert z(100, 100, 0, 0) == 0 and z(100, 0, 100, 0) == 0      # só duas barras: não chega


def test_calcada_nao_e_guia_de_abrandamento():
    from percecao.linhas import DetetorLinhas
    d, val = DetetorLinhas(), np.ones((400, 300), np.uint8)
    marca = ("guias", 200, 230, 80, 220)
    estrada = np.random.default_rng(1).normal(170, 12, (400, 300)).astype(np.float32)
    estrada[200:231] = 245.0
    d._bruto = (estrada, None)
    assert not d._e_calcada(marca, val, 24.0)
    d._bruto = (np.where(estrada > 240, 200.0, estrada).astype(np.float32), None)      # pedra pouco mais clara
    assert d._e_calcada(marca, val, 24.0)
    pedras = np.random.default_rng(2).normal(170, 50, (400, 300)).astype(np.float32)   # chão irregular
    pedras[200:231] = 245.0
    d._bruto = (pedras, None)
    assert d._e_calcada(marca, val, 24.0)


def test_lancil_nao_e_linha_de_paragem():
    from percecao.linhas import DetetorLinhas
    d, val = DetetorLinhas(), np.ones((360, 280), bool)
    marca = ("linha_paragem", 150, 160, 40, 240)
    chao = np.full((360, 280), 100, np.float32)
    d._bruto = (chao, chao)
    assert not d._e_lancil(marca, val, 24.0)                      # estrada dos dois lados
    chao[:150] = 160                                              # calçada do lado de lá
    assert d._e_lancil(marca, val, 24.0)


def test_tensorrt_so_quando_serve(monkeypatch, tmp_path):
    """Sem o TensorRT, ou com um .engine feito para outro formato de imagem, usa-se o .pt."""
    import importlib.util
    import sys
    import types

    from percecao import acelerar
    from percecao.acelerar import forma_rede
    assert forma_rede(720, 1280, 1280) == (736, 1280) and forma_rede(480, 640, 1280) == (960, 1280)

    class Falso:
        names = {0: "person"}
        predictor = types.SimpleNamespace(model=types.SimpleNamespace(imgsz=[736, 1280]))

        def __init__(self, modelo, task=None):
            self.modelo = str(modelo)

        add_callback = predict = lambda *a, **k: None
        track = lambda *a, **k: [types.SimpleNamespace(boxes=None)]

    # o detetor carregado à parte, com um YOLO falso: não mexe no que os outros testes usam
    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(YOLO=Falso))
    spec = importlib.util.spec_from_file_location(
        "percecao.detecao_isolado", os.path.join(os.path.dirname(acelerar.__file__), "detecao.py"))
    detecao = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(detecao)
    monkeypatch.setattr(detecao, "opcoes", lambda dispositivo=None: {})
    (tmp_path / "m.pt").touch()
    engine, avisos = str(tmp_path / "m.engine"), []
    monkeypatch.setattr(detecao.importlib.util, "find_spec", lambda nome: None)
    assert detecao.Detetor(engine, imgsz=1280, log=avisos.append).model.modelo.endswith("m.pt")
    assert "AVISO" in avisos[0]
    monkeypatch.setattr(detecao.importlib.util, "find_spec", lambda nome: True)
    d = detecao.Detetor(engine, imgsz=1280, log=avisos.append)
    d.detetar(np.zeros((720, 1280, 3), np.uint8))
    assert d.model.modelo == engine                               # serve: fica
    d = detecao.Detetor(engine, imgsz=1280, log=avisos.append)
    d.detetar(np.zeros((480, 640, 3), np.uint8))
    assert d.model.modelo.endswith("m.pt") and "1280x960" in avisos[-1]
