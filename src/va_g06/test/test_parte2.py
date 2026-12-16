"""Parte 2 (integração com o G7 e o G04), com dados sintéticos (sem YOLO nem ROS):
fusão câmara + LiDAR, estacionamento em marcha-atrás, manobras em Frenet, percurso GNSS,
mapa da volta e rotação do carro pela câmara."""
import math

import cv2
import numpy as np

from percecao.egomovimento import EgoMovimento
from percecao.estacionamento import Estacionamento
from percecao.fusao_lidar import FusaoLidar, ler_objetos_g04
from percecao.linhas import PARAMS as LP, geometria_da_imagem, veic_para_img
from percecao.localizacao import Trajeto, de_en, para_en, rumo_de_azimute, velocidade_longitudinal
from percecao.manobras import Estrada, Manobras, perfil_lateral, troco_da_rota
from percecao.seguranca import AnaliseSeguranca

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
    assert "RISCO DE COLISAO TRASEIRA" in html and "L.polyline" in html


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
                            {"header": hdr(t), "format": "jpeg", "data": jpg}, log_time=ns(t), publish_time=ns(t))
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
        xy = np.array([[X_PARA_CHOQUES - d, 0.0]])
        visto = bool(est._visivel(xy, 1, np.array([0.3]))[0])
        vistos.append(visto)
        r = est.atualizar(t, {"veic": {"bb": []}, "duas_rodas": {}, "peoes": {}}, G, (H, W), v=-1.0,
                          direcao=0.0, marcha_atras=True, lidar_xy=xy if visto else np.zeros((0, 2)),
                          lidar_z=np.array([0.3]) if visto else np.zeros(0))
    assert vistos[0] and not vistos[-1]
    assert r["setores"]["centro"]["d"] is not None and abs(r["setores"]["centro"]["d"] - 1.0) < 0.1
    assert r["setores"]["centro"]["estimado"]


def test_fusao_nuvem_sem_o_que_passa_por_cima_do_carro():
    f = FusaoLidar()
    f.nuvem(0.0, np.array([[-3.0, 0.0, 0.5], [-3.0, 1.0, 2.6]]))   # pilarete e um ramo
    out = f.associar({"veic": {"bb": []}, "duas_rodas": {"bb": []}, "peoes": {"bb": []}}, G, 0.0)
    assert len(out["nuvem_xy"]) == 1 and out["nuvem_xy"][0, 1] == 0.0


def test_estacionamento_esquece_objeto_alto_que_saiu_e_guarda_o_baixo():
    """Ambos a 1,2 m do para-choques e depois desaparecem: o alto (1,5 m) o LiDAR veria se
    lá estivesse -> sai; o baixo (0,3 m) está na zona cega -> fica (estimado)."""
    est = Estacionamento()
    vazio = {"veic": {"bb": []}, "duas_rodas": {}, "peoes": {}}
    alto, baixo = [X_PARA_CHOQUES - 1.2, 0.0], [X_PARA_CHOQUES - 1.2, -0.6]
    est.atualizar(0.0, vazio, G, (H, W), v=0.0, marcha_atras=True,
                  lidar_xy=np.array([alto, baixo]), lidar_z=np.array([1.5, 0.3]))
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
                            {"header": hdr(s), "format": "jpeg", "data": jpg}, log_time=ns(s), publish_time=ns(s))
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
