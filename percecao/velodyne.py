"""
velodyne.py — pacotes do Velodyne VLP-16 (/velodyne_packets) -> nuvem de pontos, sem ROS.

Os bags passam a guardar só os pacotes do sensor (o dado bruto: ~3 GB/h a 10 Hz, contra ~23 GB/h
da nuvem /velodyne_points, que se refaz deles). No ROS, quem os converte é o velodyne_pointcloud
(serviço velodyne_nuvem); fora do ROS (aplicação no Windows) é este módulo, com as mesmas contas
do velodyne_pointcloud (rawdata.cc, unpack_vlp16) e a calibração de fábrica do VLP-16:

  pacote UDP de 1206 bytes = 12 blocos de 100 bytes (0xFFEE, azimute em 0,01°, 2 disparos de
  16 lasers com 3 bytes: distância em 2 mm e refletividade) + instante + modo de retorno.
  O azimute de cada laser é interpolado com os tempos de disparo (2,304 µs entre lasers,
  55,296 µs entre disparos). No referencial velodyne: x = d cos(el) cos(az), y = -d cos(el) sin(az),
  z = d sin(el), com o deslocamento vertical de fábrica de cada laser.

Confirmado no bag do G04 de 19/11/2026, que tem os pacotes e as nuvens do driver: os mesmos pontos.
"""
import numpy as np

TAM_PACOTE = 1206
ELEVACAO = np.array([-15, 1, -13, 3, -11, 5, -9, 7, -7, 9, -5, 11, -3, 13, -1, 15], float)  # graus
# deslocamento vertical de cada laser (m), da calibração de fábrica (VLP16db.yaml do velodyne_pointcloud)
DESLOC_V = np.array([11.2, -0.7, 9.7, -2.2, 8.1, -3.7, 6.6, -5.1, 5.1, -6.6, 3.7, -8.1, 2.2, -9.7, 0.7, -11.2]) / 1000
ANEL = np.argsort(np.argsort(ELEVACAO))      # anel 0 = o laser mais baixo (como o 'ring' do ROS)
T_LASER, T_DISPARO, T_BLOCO = 2.304, 55.296, 110.592      # µs
RESOLUCAO = 0.002                            # m por unidade de distância
ALCANCE = (0.9, 130.0)                       # m (min_range / max_range do launch VLP16 do velodyne_pointcloud)

# tudo em float de 32 bits, como no velodyne_pointcloud (tabelas de seno e cosseno a 0,01°)
_F = np.float32
_SIN_EL = np.sin(np.radians(ELEVACAO).astype(_F)).astype(_F)
_COS_EL = np.cos(np.radians(ELEVACAO).astype(_F)).astype(_F)
_DV = DESLOC_V.astype(_F)
_ANG = np.radians((np.arange(36000, dtype=_F) * _F(0.01)).astype(np.float64))
_COS_ROT, _SIN_ROT = np.cos(_ANG).astype(_F), np.sin(_ANG).astype(_F)
_S = (np.arange(2, dtype=_F)[:, None] * _F(T_DISPARO) + np.arange(16, dtype=_F)[None, :] * _F(T_LASER))


def _diferencas(az):
    """Diferença de azimute de cada bloco, pelas regras do velodyne_pointcloud: para o bloco
    seguinte do mesmo pacote; se essa for negativa (salto do sensor) usa a anterior e, sem
    anterior, o bloco é ignorado; o último bloco usa a do penúltimo. (P, 12) -> (dif, valido)."""
    dif = np.zeros(az.shape, np.int64)
    ok = np.ones(az.shape, bool)
    ultima = np.zeros(len(az), np.int64)
    for b in range(az.shape[1] - 1):
        raw = az[:, b + 1] - az[:, b]
        d = (36000 + raw) % 36000
        neg = raw < 0
        d = np.where(neg, ultima, d)
        ok[:, b] = ~neg | (ultima > 0)
        dif[:, b] = d
        ultima = np.where(ok[:, b], d, ultima)
    dif[:, -1] = ultima
    return dif, ok


def descodificar(pacotes, alcance=ALCANCE, intensidade=False):
    """Lista de pacotes (bytes de 1206) de uma volta -> (xyz (N, 3) float32, anel (N,) uint16),
    no referencial velodyne, só os pontos válidos (sem os de distância 0 ou fora do alcance),
    pela ordem da nuvem do ROS (disparo a disparo, cada um do anel 0 ao 15). Com intensidade,
    devolve também a refletividade (0-255) de cada ponto (para a calibração)."""
    if not len(pacotes):
        vazio = np.zeros((0, 3), np.float32), np.zeros(0, np.uint16)
        return vazio + (np.zeros(0, np.uint8),) if intensidade else vazio
    buf = np.frombuffer(b"".join(bytes(p)[:TAM_PACOTE] for p in pacotes), np.uint8)
    blocos = buf.reshape(len(pacotes), TAM_PACOTE)[:, :1200].reshape(len(pacotes), 12, 100)
    az = blocos[:, :, 2].astype(np.int64) | (blocos[:, :, 3].astype(np.int64) << 8)    # 0,01°
    dif, ok = _diferencas(az)
    ok &= (blocos[:, :, 0] == 0xFF) & (blocos[:, :, 1] == 0xEE)
    ok = ok.ravel()
    blocos, az, dif = blocos.reshape(-1, 100)[ok], az.ravel()[ok], dif.ravel()[ok]
    canais = blocos[:, 4:].reshape(-1, 2, 16, 3)
    dist = (canais[..., 0].astype(np.uint16) | (canais[..., 1].astype(np.uint16) << 8)).astype(_F) * _F(RESOLUCAO)
    azf = az[:, None, None].astype(_F) + dif[:, None, None].astype(_F) * _S[None] / _F(T_BLOCO)
    azc = np.floor(azf + _F(0.5)).astype(np.int64) % 36000                         # round() do C
    xy = dist * _COS_EL - _DV * _SIN_EL
    x, y, z = xy * _COS_ROT[azc], -(xy * _SIN_ROT[azc]), dist * _SIN_EL + _DV * _COS_EL
    valido = (dist >= alcance[0]) & (dist <= alcance[1])
    anel = np.broadcast_to(ANEL, dist.shape)
    coluna = np.broadcast_to(np.arange(dist.shape[0] * 2).reshape(-1, 2, 1), dist.shape)
    # pela ordem da nuvem organizada do ROS: o RANSAC do G04 sorteia pontos pela posição
    ordem = np.lexsort((anel[valido], coluna[valido]))
    xyz = np.stack([x, y, z], -1)[valido][ordem].astype(np.float32)
    aneis = anel[valido][ordem].astype(np.uint16)
    return (xyz, aneis, canais[..., 2][valido][ordem]) if intensidade else (xyz, aneis)
