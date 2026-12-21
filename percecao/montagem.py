"""
montagem.py — a pose da câmara e do Velodyne no carro em cada gravação.

A câmara e o LiDAR não ficam presos ao tejadilho exatamente no mesmo sítio em todas as
gravações. A geometria do chão (distâncias, faixas, estacionamento) e a fusão com o LiDAR
precisam da pose verdadeira: 10° de erro na guinada são 1,8 m para o lado a 10 m.

  em direto     a pose vem do .env (CAM_X ... CAM_YAW, VELO_X ... VELO_YAW)
  fora de linha a que estiver em MONTAGENS para a data do bag; sem entrada, a de sempre
                (câmara ao centro e alinhada com o carro, LiDAR do URDF do G04)

Convenções (as do URDF): x para a frente, y para a esquerda, z para cima, ângulos rpy em rad.
Câmara: z = altura ao chão; yaw = pi é a olhar a direito para trás; pitch > 0 é para baixo.
"""
import math
import os
import re
from dataclasses import replace

# Data (AAAAMMDD) no nome do bag -> pose medida
MONTAGENS = {
    # Volta com os três sensores: câmara do lado direito, virada para dentro, à altura do Velodyne,
    # que está do lado esquerdo. Medida com tools/calibrar_montagem.py: a tinta da estrada vista
    # pelo LiDAR em cima da tinta da imagem (metades dos dados a 7 cm e 0,4 graus uma da outra).
    "20261221": dict(
        camara=dict(x=-1.26, y=-0.63, z=1.72, roll=-0.1220, pitch=0.1650, yaw=2.9637),
        velodyne=dict(xyz=(-1.12, 0.45, 1.417), rpy=(-0.2491, -0.0703, 1.5266))),
}
# A volta 5 (20261211) não está aqui de propósito: a câmara mudou de posição a meio, na paragem dos
# ~400 s (a direção de marcha passa de v = -28 para v = 141 px na imagem), e sem LiDAR não dá
# para medir as duas posições.


def do_bag(caminho):
    """A montagem da gravação com este nome (ou None: a de sempre)."""
    m = re.search(r"(20\d{6})_\d{6}", os.path.basename(str(caminho).rstrip("/\\")))
    return MONTAGENS.get(m.group(1)) if m else None


def linhas_params(camara):
    """Pose da câmara (URDF) -> parâmetros da geometria do chão (percecao/linhas.py)."""
    guinada = math.degrees(math.atan2(math.sin(camara["yaw"] - math.pi), math.cos(camara["yaw"] - math.pi)))
    return dict(altura=float(camara["z"]), inclinacao=math.degrees(camara["pitch"]), guinada=guinada,
                rolamento=math.degrees(camara["roll"]), lateral=float(camara["y"]),
                horizonte_conhecido={})      # o horizonte sai da inclinação, em qualquer resolução


def do_ambiente(pose, altura=1.45, inclinacao=7.98):
    """[x, y, z, roll, pitch, yaw] do .env -> parâmetros da geometria do chão. Um pitch a zero
    quer dizer "por medir": fica a inclinação do horizonte medido na 1.ª volta."""
    x, y, z, roll, pitch, yaw = (float(v) for v in pose)
    p = linhas_params(dict(x=x, y=y, z=z or altura, roll=roll, pitch=pitch, yaw=yaw))
    if abs(pitch) < 1e-6:
        p["inclinacao"] = inclinacao
    return p


def estacionamento_params(velodyne):
    """Pose do Velodyne no base_link -> parâmetros do assistente (altura ao chão)."""
    x, y, z = velodyne["xyz"]
    return dict(lidar_xyz=(x, y, z + 0.305), lidar_rpy=tuple(velodyne["rpy"]))


def aplicar(cfg, montagem):
    """Config do Pipeline com a montagem. O que já vier pedido à mão em cfg tem prioridade."""
    if not montagem:
        return cfg
    lin = dict(linhas_params(montagem["camara"]), **(cfg.linhas_params or {}))
    est = dict(estacionamento_params(montagem["velodyne"]), **(cfg.estacionamento_params or {}))
    return replace(cfg, linhas_params=lin, estacionamento_params=est,
                   camara_xy=(montagem["camara"]["x"], montagem["camara"]["y"]))
