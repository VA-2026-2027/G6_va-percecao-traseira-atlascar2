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
