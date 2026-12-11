"""Testes do ESKF 3D partilhado (va_g07/eskf3d.py) com mensagens sintéticas: só numpy, sem ROS."""
import math
from types import SimpleNamespace as NS

import pytest

from va_g07.eskf3d import GRAVIDADE, R_TERRA, LocalizadorTempoReal, ParametrosCarro, RelogioSensores

LAT0, LON0, ALT0 = 40.63, -8.66, 10.0
V = 5.0                                    # m/s, sempre para Este


def header(t):
    return NS(stamp=NS(sec=int(t), nanosec=int(round((t - int(t)) * 1e9))))


def latlon(e, n):
    return LAT0 + math.degrees(n / R_TERRA), LON0 + math.degrees(e / (R_TERRA * math.cos(math.radians(LAT0))))


def mensagens(duracao=30.0, ins_desde=0.0):
    """Carro a andar a V m/s para Este, em linha reta e plano. Devolve [(t, tipo, msg, t_sem_header)] por ordem."""
    c = ParametrosCarro()
    ea, eg = c.escala_acel, c.escala_giro
    msgs = []
    for i in range(int(duracao * 200)):                      # IMU 200 Hz: só a gravidade (veículo: z = +g)
        t = i / 200
        # inverso de EIXOS_IMU: veículo x = y_acc, y = z_acc, z = -x_acc (contagens)
        msgs.append((t, 'imu', NS(header=header(t), x_acc=-GRAVIDADE / ea, y_acc=0.0, z_acc=0.0,
                                  x_gyro=0.0, y_gyro=0.0, z_gyro=0.0), None))
    for i in range(int(duracao * 10)):                       # GNSS 10 Hz
        t = i / 10
        lat, lon = latlon(V * t, 0.0)
        msgs.append((t, 'fix', NS(header=header(t), status=NS(status=0), latitude=lat, longitude=lon,
                                  altitude=ALT0, position_covariance=[0.01] + [0.0] * 3 + [0.01] + [0.0] * 4,
                                  position_covariance_type=2), None))
        msgs.append((t, 'vel', NS(header=header(t), sol_status=NS(status=0), vel_type=NS(type=50),
                                  hor_speed=V, trk_gnd=90.0, ver_speed=0.0), None))
    for i in range(int(duracao * 50)):                       # INSPVA 50 Hz, alinhado a partir de ins_desde
        t = i / 50
        msgs.append((t, 'ins', NS(header=header(t), status=NS(status=3 if t >= ins_desde else 1),
                                  azimuth=90.0, roll=0.0, pitch=0.0), None))
    for i in range(int(duracao)):                            # INSPVAX 1 Hz
        msgs.append((float(i), 'insx', NS(header=header(i), azimuth_stdev=0.5), None))
    for i in range(int(duracao * 80)):                       # encoder 80 Hz, sem header
        t = i / 80
        msgs.append((t, 'odo', NS(data=int(round(V * t / c.enc_m_por_contagem))), t))
    for i in range(int(duracao * 100)):                      # CAN 100 Hz: rodas direitas
        t = i / 100
        msgs.append((t, 'can', NS(header=header(t), drive=NS(steering_angle=0.0)), None))
    msgs.sort(key=lambda m: m[0])
    return msgs


def correr(msgs, **kw):
    loc = LocalizadorTempoReal(**kw)
    saidas = []
    for _, tipo, msg, t_sem in msgs:
        saidas += loc.mensagem(tipo, msg, t_sem)
    saidas += loc.terminar()
    return loc, saidas


def test_linha_reta_segue_o_gnss():
    loc, saidas = correr(mensagens())
    assert loc.estado == 'ativo'
    assert len(saidas) > 1000
    s = saidas[-1]
    lat, lon = latlon(V * s.t, 0.0)
    assert s.lat == pytest.approx(lat, abs=0.5 / 111e3)      # < ~0,5 m
    assert s.lon == pytest.approx(lon, abs=0.5 / 85e3)
    assert math.degrees(s.yaw) == pytest.approx(0.0, abs=1.0)   # ENU: 0 = Este
    assert abs(math.degrees(s.roll)) < 1.0 and abs(math.degrees(s.pitch)) < 1.0
    assert s.k == pytest.approx(1.0, abs=0.02)
    assert all(b.t >= a.t for a, b in zip(saidas, saidas[1:]))
    assert loc.contagens['tardias'] == 0


def test_espera_pelo_ins_alinhado():
    loc, saidas = correr(mensagens(ins_desde=8.0))
    assert loc.estado == 'ativo'
    assert loc.t_inicio >= 8.0
    assert saidas[0].t >= 8.0


def test_mensagem_atrasada_e_ignorada():
    loc, _ = correr(mensagens(duracao=5.0))
    antiga = NS(header=header(1.0), x_acc=0.0, y_acc=0.0, z_acc=0.0, x_gyro=0.0, y_gyro=0.0, z_gyro=0.0)
    loc.mensagem('imu', antiga)
    assert loc.contagens['tardias'] == 1


def test_bag_em_loop_reinicia_o_filtro():
    msgs = mensagens(duracao=12.0)
    loc, _ = correr(msgs + msgs)             # o bag recomeça: o tempo volta 12 s para trás
    assert loc.contagens['reinicios'] == 1
    assert loc.estado == 'ativo'


def test_encoder_sem_referencia_de_tempo_e_ignorado():
    loc = LocalizadorTempoReal()
    assert loc.mensagem('odo', NS(data=0), RelogioSensores().converter(123.0)) == []
    assert loc._t_max == -math.inf           # não estragou o relógio do localizador


def test_relogio_sensores_alinha_mensagens_sem_header():
    r = RelogioSensores()
    for i in range(100):                                     # bag reproduzido: stamps 1000 s atrás de agora
        chegada = 5000.0 + i * 0.005
        r.referencia(chegada - 1000.0 - (0.003 if i % 2 else 0.0), chegada)
    assert r.converter(5000.6) == pytest.approx(4000.6, abs=1e-6)
