"""Vigia dos sensores (sem ROS): va_g06/sensores.py e tools/verificar_gravacao.py."""
import pytest
from va_g06.sensores import LENTO, OK, PARADO, SEM_DADOS, Vigia, buracos, escolher

CAM, LID = "/atlascar2/camera_tras/image_raw/compressed", "/velodyne_packets"


def _enviar(v, topico, t0, t1, hz):
    for k in range(int((t1 - t0) * hz)):
        v.chegou(topico, t0 + k / hz)


def test_escolher_sensores():
    s = escolher("camara, percecao", grupo="g09")
    assert list(s) == ["camara", "percecao"] and s["percecao"][0] == "/g09/percecao/seguranca"
    for errado in ("camara,radar", ""):
        with pytest.raises(ValueError):
            escolher(errado)


def test_estados_da_vigia():
    v = Vigia(escolher("camara,gnss,lidar"), 0.0)
    _enviar(v, CAM, 0.0, 30.0, 15)
    _enviar(v, LID, 0.0, 30.0, 3)                 # o VLP-16 dá 10 Hz
    e = v.estado(30.0)
    assert [e[n][0] for n in ("camara", "gnss", "lidar")] == [OK, SEM_DADOS, LENTO]
    assert abs(e["camara"][1] - 15.0) < 1.0
    bem, texto = v.resumo(30.0)
    assert not bem and texto.startswith("FALTA gnss, lidar | camara 15 Hz")
    assert v.estado(33.0)["camara"][0] == PARADO


def test_avisos_so_quando_muda():
    v = Vigia(escolher("camara,lidar"), 0.0)
    _enviar(v, CAM, 0.0, 60.0, 15)
    assert v.mudancas(5.0) == []                  # ainda a arrancar: o LiDAR tem tempo
    [(grave, texto)] = v.mudancas(21.0)
    assert grave and texto.startswith("lidar: SEM DADOS") and "Velodyne" in texto
    assert v.mudancas(22.0) == []                 # não repete
    _enviar(v, LID, 23.0, 30.0, 10)
    assert v.mudancas(30.0) == [(False, "lidar: voltou")]
    [(grave, texto)] = v.mudancas(40.0)
    assert grave and "lidar: PAROU há 10 s" in texto


def test_sensor_que_acabou_de_ligar_nao_e_lento():
    v = Vigia(escolher("lidar"), 0.0)
    _enviar(v, LID, 29.0, 30.0, 10)
    assert v.estado(30.0)["lidar"][0] == OK


def test_buracos():
    t = [k / 10 for k in range(720)] + [157 + k / 10 for k in range(100)]
    [(a, b)] = buracos(t, 1.0, 0.0, 167.0)
    assert abs(a - 71.9) < 1e-6 and b == 157.0
    assert buracos([], 1.0, 0.0, 5.0) == [(0.0, 5.0)]
