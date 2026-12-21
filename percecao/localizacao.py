"""
localizacao.py — onde está o carro (GNSS + odometria do grupo G7) e o percurso feito.

O grupo G7 dá a pose do carro: a posição (latitude, longitude) do base_link, o rumo e a
velocidade, do ESKF 3D que funde GNSS, IMU, odómetro e ângulo do volante
(/localizacao/eskf3d e /localizacao/eskf3d/odom), ou diretamente do INS da NovAtel
(/novatel/oem7/inspva). Aqui:

  - para_en(): (lat, lon) -> (Este, Norte) em metros num plano local, com origem no primeiro
    ponto (projeção equirretangular, a do guia da parte 2 e do va_g07.rota: erro < 1 cm a
    1 km da origem);
  - Trajeto: o percurso feito (um ponto a cada `passo` metros), a pose atual e os EVENTOS
    (avisos da perceção) no sítio onde aconteceram. É o que o minimapa desenha e o que o
    mapa da volta (mapa.py) exporta;
  - rumo_de_azimute(): o azimute da NovAtel (graus, a partir do norte, sentido horário) ->
    rumo ENU (radianos, a partir do este, sentido anti-horário), o do /tf e do Odometry.

Sem ROS: o mesmo código serve o nó e a aplicação fora de linha.
"""
import math
import re

import numpy as np

RAIO_TERRA = 6378137.0          # m (WGS84, semieixo maior), o mesmo do va_g07.rota


def para_en(lat, lon, lat0, lon0):
    """(lat, lon) em graus -> (Este, Norte) em metros à volta de (lat0, lon0)."""
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    n = np.radians(lat - lat0) * RAIO_TERRA
    e = np.radians(lon - lon0) * RAIO_TERRA * math.cos(math.radians(lat0))
    return e, n


def de_en(e, n, lat0, lon0):
    """Inverso de para_en: (Este, Norte) em metros -> (lat, lon) em graus."""
    lat = lat0 + np.degrees(np.asarray(n, float) / RAIO_TERRA)
    lon = lon0 + np.degrees(np.asarray(e, float) / (RAIO_TERRA * math.cos(math.radians(lat0))))
    return lat, lon


def rumo_de_azimute(azimute_graus):
    """Azimute NovAtel (graus, do norte, horário) -> rumo ENU (rad, do este, anti-horário)."""
    return math.atan2(math.cos(math.radians(azimute_graus)), math.sin(math.radians(azimute_graus)))


def velocidade_longitudinal(v_norte, v_este, rumo_enu):
    """Velocidade ao longo do eixo do carro (m/s; negativa = marcha-atrás)."""
    return v_este * math.cos(rumo_enu) + v_norte * math.sin(rumo_enu)


def yaw_de_quaternion(qx, qy, qz, qw):
    return math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))


class NavegacaoINS:
    """Velocidade e pose do carro diretamente do recetor do G7 (NovAtel), quando não há ESKF.

    O INSPVA sozinho engana no arranque: enquanto o INS não alinhou (dentro de um edifício, sem
    GNSS) o estado pode já dizer "bom", mas o rumo está errado em dezenas de graus e a posição
    em quilómetros. Na volta de 21/12 isso dava marcha-atrás falsa (-2,3 m/s) com o carro a
    andar para a frente. Por isso, a cada instante:
      rumo         o do INS se o desvio padrão (INSPVAX) for pequeno; senão a direção do
                   movimento pelo Doppler do GNSS (BESTVEL), a andar; senão nenhum
      velocidade   a do INS, com sinal, se o rumo for bom; senão a do Doppler (a andar, para a
                   frente) ou zero (parado); entre os dois nenhuma: fica a da câmara, com sinal
      posição      a do INS se for boa; senão a do GNSS (/novatel/oem7/fix), se for boa
    """

    def __init__(self, sigma_rumo=3.0, sigma_pos=5.0, sigma_fix=8.0, v_rumo=1.5, v_parado=0.3,
                 validade=0.6):
        self.sigma_rumo, self.sigma_pos, self.sigma_fix = sigma_rumo, sigma_pos, sigma_fix
        self.v_rumo, self.v_parado, self.validade = v_rumo, v_parado, validade
        self._ins = self._sigma = self._vel = self._fix = None

    def inspva(self, t, estado, lat, lon, azimute, v_norte, v_este):
        ok = estado in (3, 6, 7) and not (abs(lat) < 1e-6 and abs(lon) < 1e-6)
        self._ins = (t, float(lat), float(lon), rumo_de_azimute(float(azimute)),
                     float(v_norte), float(v_este)) if ok else None

    def inspvax(self, t, sigma_azimute, sigma_lat):
        """Desvios padrão (graus, m), a 1 Hz. Sem esta mensagem no bag, vale o estado do INSPVA."""
        self._sigma = (t, float(sigma_azimute), float(sigma_lat))

    def bestvel(self, t, v_horizontal, rota_graus, valido):
        self._vel = (t, float(v_horizontal), rumo_de_azimute(float(rota_graus))) if valido else None

    def fix(self, t, lat, lon, valido, sigma):
        ok = valido and math.isfinite(lat) and not (abs(lat) < 1e-6 and abs(lon) < 1e-6)
        self._fix = (t, float(lat), float(lon)) if ok and 0 < sigma <= self.sigma_fix else None

    def _fresco(self, x, t, limite=None):
        return x if x is not None and abs(t - x[0]) <= (limite or self.validade) else None

    def estado(self, t):
        """(v m/s ou None, (lat, lon, rumo ENU ou nan) ou None) no instante t."""
        ins, vel, fix = (self._fresco(x, t) for x in (self._ins, self._vel, self._fix))
        if self._sigma is None:
            rumo_bom = pos_boa = ins is not None
        else:
            sg = self._fresco(self._sigma, t, 2.5)
            rumo_bom = ins is not None and sg is not None and sg[1] <= self.sigma_rumo
            pos_boa = ins is not None and sg is not None and sg[2] <= self.sigma_pos
        v, rumo = None, math.nan
        if rumo_bom:
            rumo = ins[3]
            v = velocidade_longitudinal(ins[4], ins[5], rumo)
        elif vel is not None:
            if vel[1] >= self.v_rumo:
                v, rumo = vel[1], vel[2]
            elif vel[1] <= self.v_parado:
                v = 0.0
        pos = ins[1:3] if pos_boa else fix[1:3] if fix is not None else None
        return v, None if pos is None else (pos[0], pos[1], rumo)


class Trajeto:
    """O percurso do carro num plano local (origem no primeiro ponto) + eventos.

        tr = Trajeto()
        tr.atualizar(t, lat, lon, rumo)        # rumo ENU (rad) ou None (pelo movimento)
        tr.evento(t, "atencao", "VEICULO NO ANGULO MORTO (ESQUERDA)")
        tr.pontos  -> array (N, 2) Este/Norte;  tr.atual -> (e, n, rumo) ou None
    """

    def __init__(self, passo=0.5, max_pontos=50000, dist_evento=15.0, tempo_evento=10.0):
        self.passo = passo
        self.max_pontos = max_pontos
        self.dist_evento = dist_evento          # o mesmo aviso a menos disto não se repete...
        self.tempo_evento = tempo_evento        # ...a menos que tenha passado este tempo
        self.reiniciar()

    def reiniciar(self):
        self.origem = None                      # (lat0, lon0)
        self._pts = []                          # [(e, n, t)]
        self._comp = 0.0                        # m percorridos
        self.atual = None                       # (e, n, rumo)
        self.latlon = None
        self.t = None
        self.eventos = []                       # [dict(e, n, t, nivel, texto)]

    @property
    def pontos(self):
        return np.array([(e, n) for e, n, _ in self._pts]) if self._pts else np.zeros((0, 2))

    @property
    def tempos(self):
        return np.array([t for _, _, t in self._pts])

    def comprimento(self):
        return self._comp

    def atualizar(self, t, lat, lon, rumo=None, v=None):
        """rumo ENU (rad) do G7, ou None (sai do movimento; v < 0 = marcha-atrás, em que o
        carro anda ao contrário do rumo)."""
        if lat is None or lon is None or not (math.isfinite(lat) and math.isfinite(lon)):
            return
        if abs(lat) < 1e-6 and abs(lon) < 1e-6:          # recetor sem solução
            return
        if self.t is not None and t < self.t - 1.0:      # o tempo voltou para trás (bag em loop)
            self.reiniciar()
        if self.origem is None:
            self.origem = (float(lat), float(lon))
        e, n = (float(a) for a in para_en(lat, lon, *self.origem))
        if rumo is not None and not math.isfinite(rumo):
            rumo = None
        if rumo is None:                                  # pelo movimento (só a andar)
            if self._pts and math.hypot(e - self._pts[-1][0], n - self._pts[-1][1]) > 0.3:
                rumo = math.atan2(n - self._pts[-1][1], e - self._pts[-1][0])
                if v is not None and v < -0.2:
                    rumo = math.atan2(-math.sin(rumo), -math.cos(rumo))
            elif self.atual is not None:
                rumo = self.atual[2]
        self.atual = (e, n, rumo)
        self.latlon = (float(lat), float(lon))
        self.t = t
        if not self._pts or math.hypot(e - self._pts[-1][0], n - self._pts[-1][1]) >= self.passo:
            if self._pts:
                self._comp += math.hypot(e - self._pts[-1][0], n - self._pts[-1][1])
            self._pts.append((e, n, t))
            if len(self._pts) > self.max_pontos:
                self._pts = self._pts[::2]                # mantém a forma, metade dos pontos

    def evento(self, t, nivel, texto):
        """Marca um aviso na posição atual (sem repetir o mesmo aviso no mesmo sítio)."""
        if self.atual is None:
            return
        e, n, _ = self.atual
        tipo = re.sub(r"[\d.,]+", "#", texto)          # "A 7 m" e "A 6 m" são o mesmo aviso
        for ev in reversed(self.eventos[-50:]):
            if ev["tipo"] == tipo and (math.hypot(ev["e"] - e, ev["n"] - n) < self.dist_evento
                                       or t - ev["t"] < self.tempo_evento):
                return
        lat, lon = self.latlon
        self.eventos.append(dict(e=e, n=n, t=t, nivel=nivel, texto=texto, tipo=tipo, lat=lat, lon=lon))

    def para_base_link(self, e, n):
        """Pontos (Este, Norte) -> (x à frente, y à esquerda) no base_link, com a pose atual."""
        if self.atual is None or self.atual[2] is None:
            return None
        e0, n0, rumo = self.atual
        de, dn = np.asarray(e, float) - e0, np.asarray(n, float) - n0
        c, s = math.cos(rumo), math.sin(rumo)
        return de * c + dn * s, -de * s + dn * c
