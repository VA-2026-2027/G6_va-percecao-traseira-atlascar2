#!/usr/bin/env python3
"""
Converte uma gravação em vídeo (por exemplo, a volta de 20/11, gravada em AVI com a cor e a
profundidade lado a lado) num bag ROS 2 em MCAP, igual ao que o `ros2 bag record` grava no carro:

  /atlascar2/camera_tras/image_raw/compressed   sensor_msgs/msg/CompressedImage (JPEG)
  /atlascar2/camera_tras/camera_info            sensor_msgs/msg/CameraInfo
  /tf_static                                    tf2_msgs/msg/TFMessage (pose da câmara, URDF)

O instante de cada imagem vem do ficheiro de telemetria (frame_id, timestamp_epoch_ms), se
existir; senão, do fps do vídeo. A pasta de saída leva o .mcap e o metadata.yaml do rosbag2,
pelo que se reproduz como qualquer outro bag:

  docker compose --profile reproduzir up        (com BAG=<pasta> no .env)
  ros2 bag play data/<pasta>

Não precisa de ROS: usa as bibliotecas mcap e mcap-ros2-support. Os tipos das mensagens (e o
QoS de cada tópico) estão em tools/ros2_esquemas.json, extraídos de um bag gravado no carro.

  python tools/video_para_mcap.py data/passeio_20261120_091854/viagem_lado_a_lado.avi \\
      --telemetria data/passeio_20261120_091854/telemetria.csv \\
      --saida data/bags_ros2/g06_camtras_20261120_091854_volta --metade esquerda

A profundidade gravada no AVI é só uma imagem colorida (sem os valores em mm) e não é incluída.
"""
import argparse
import csv
import json
import math
import os
import sys
import time

import cv2
from mcap.writer import CompressionType, Writer
from mcap_ros2._dynamic import serialize_dynamic

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ESQUEMAS = os.path.join(RAIZ, "tools", "ros2_esquemas.json")
TOPICO_IMG = "/atlascar2/camera_tras/image_raw/compressed"
TOPICO_INFO = "/atlascar2/camera_tras/camera_info"
FRAME_OTICO = "camera_tras_optical_frame"


def extrair_esquemas(bag):
    """Guarda os esquemas (msg) e os metadados (QoS, hash) dos tópicos de um bag MCAP real."""
    from mcap.reader import make_reader
    with open(bag, "rb") as f:
        s = make_reader(f).get_summary()
    out = {}
    for c in s.channels.values():
        sc = s.schemas[c.schema_id]
        out[c.topic] = dict(tipo=sc.name, esquema=sc.data.decode(), metadados=dict(c.metadata))
    with open(ESQUEMAS, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print(f"{len(out)} tópicos guardados em {ESQUEMAS}")


def quaternion(roll, pitch, yaw):
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return dict(x=sr * cp * cy - cr * sp * sy, y=cr * sp * cy + sr * cp * sy,
                z=cr * cp * sy - sr * sp * cy, w=cr * cp * cy + sr * sp * sy)


def stamp(ns):
    return dict(sec=int(ns // 1_000_000_000), nanosec=int(ns % 1_000_000_000))


def instantes(telemetria, n, fps, inicio_ns):
    """Instante (ns desde a época) de cada imagem do vídeo."""
    if telemetria:
        with open(telemetria, newline="") as f:
            t = {int(r["frame_id"]): int(r["timestamp_epoch_ms"]) * 1_000_000 for r in csv.DictReader(f)}
        if len(t) >= n:
            return [t[k] for k in range(n)]
        print(f"[aviso] a telemetria tem {len(t)} instantes para {n} imagens: uso o fps do vídeo")
    return [inicio_ns + int(round(k * 1e9 / fps)) for k in range(n)]


def metadata_yaml(nome_mcap, inicio, fim, contagens, esquemas):
    """metadata.yaml do rosbag2 (versão 9, Jazzy), como o escreve o ros2 bag record."""
    total = sum(contagens.values())
    linhas = ["rosbag2_bagfile_information:", "  version: 9", "  storage_identifier: mcap",
              "  duration:", f"    nanoseconds: {fim - inicio}", "  starting_time:",
              f"    nanoseconds_since_epoch: {inicio}", f"  message_count: {total}",
              "  topics_with_message_count:"]
    for topico, n in contagens.items():
        e = esquemas[topico]
        md = e["metadados"]
        linhas += ["    - topic_metadata:", f"        name: {topico}", f"        type: {e['tipo']}",
                   "        serialization_format: cdr", "        offered_qos_profiles:"]
        linhas += ["          " + l for l in md["offered_qos_profiles"].splitlines()]
        linhas += [f"        type_description_hash: {md['topic_type_hash']}", f"      message_count: {n}"]
    linhas += ['  compression_format: ""', '  compression_mode: ""', "  relative_file_paths:",
               f"    - {nome_mcap}", "  files:", f"    - path: {nome_mcap}", "      starting_time:",
               f"        nanoseconds_since_epoch: {inicio}", "      duration:",
               f"        nanoseconds: {fim - inicio}", f"      message_count: {total}",
               "  custom_data: ~", "  ros_distro: jazzy"]
    return "\n".join(linhas) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", nargs="?")
    ap.add_argument("--telemetria", default="", help="CSV com frame_id e timestamp_epoch_ms")
    ap.add_argument("--saida", default="", help="pasta do bag (por omissão, ao lado do vídeo)")
    ap.add_argument("--metade", choices=["nenhuma", "esquerda", "direita"], default="nenhuma",
                    help="vídeos lado a lado: esquerda = a cor da Orbbec")
    ap.add_argument("--qualidade", type=int, default=90, help="JPEG (o usb_cam no carro usa 40)")
    ap.add_argument("--passo", type=int, default=1, help="1 = todas as imagens; 2 = 1 em cada 2")
    ap.add_argument("--hfov", type=float, default=66.0, help="campo de visão horizontal (camera_info)")
    ap.add_argument("--pose", type=float, nargs=6, metavar=("X", "Y", "Z", "ROLL", "PITCH", "YAW"),
                    default=[float(os.environ.get(k, v)) for k, v in (
                        ("CAM_X", -0.50), ("CAM_Y", 0.0), ("CAM_Z", 1.45),
                        ("CAM_ROLL", 0.0), ("CAM_PITCH", 0.0), ("CAM_YAW", 3.14159))],
                    help="pose da câmara no base_link (como no .env)")
    ap.add_argument("--max", type=int, default=0, help="só as primeiras N imagens (teste)")
    ap.add_argument("--extrair_esquemas", default="", metavar="BAG.mcap",
                    help="atualiza tools/ros2_esquemas.json a partir de um bag real e sai")
    a = ap.parse_args()
    if a.extrair_esquemas:
        return extrair_esquemas(a.extrair_esquemas)
    if not a.video:
        ap.error("falta o vídeo")

    with open(ESQUEMAS, encoding="utf-8") as f:
        esquemas = json.load(f)
    cap = cv2.VideoCapture(a.video)
    n_video = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = min(n_video, a.max) if a.max else n_video
    ts = instantes(a.telemetria, n_video, fps, int(os.path.getmtime(a.video) * 1e9))

    saida = a.saida or os.path.splitext(a.video)[0] + "_bag"
    os.makedirs(saida, exist_ok=True)
    nome = os.path.basename(os.path.normpath(saida)) + "_0.mcap"
    caminho = os.path.join(saida, nome)

    f = open(caminho, "wb")
    w = Writer(f, chunk_size=4 * 1024 * 1024, compression=CompressionType.NONE)
    w.start(profile="ros2", library="va_g06 video_para_mcap")
    canais, enc = {}, {}
    for topico in (TOPICO_IMG, TOPICO_INFO, "/tf_static"):
        e = esquemas[topico]
        sid = w.register_schema(name=e["tipo"], encoding="ros2msg", data=e["esquema"].encode())
        canais[topico] = w.register_channel(topic=topico, message_encoding="cdr", schema_id=sid,
                                            metadata=e["metadados"])
        enc[topico] = serialize_dynamic(e["tipo"], e["esquema"])[e["tipo"]]
    contagens = {TOPICO_IMG: 0, TOPICO_INFO: 0, "/tf_static": 0}

    def escrever(topico, msg, t_ns):
        w.add_message(channel_id=canais[topico], log_time=t_ns, publish_time=t_ns,
                      data=enc[topico](msg), sequence=contagens[topico])
        contagens[topico] += 1

    # pose da câmara (URDF): base_link -> camera_tras_link -> camera_tras_optical_frame
    x, y, z, roll, pitch, yaw = a.pose
    t0 = ts[0]
    tf = lambda pai, filho, xyz, q: dict(  # noqa: E731
        header=dict(stamp=stamp(t0), frame_id=pai), child_frame_id=filho,
        transform=dict(translation=dict(zip("xyz", xyz)), rotation=q))
    escrever("/tf_static", dict(transforms=[
        tf("base_link", "camera_tras_link", (x, y, z), quaternion(roll, pitch, yaw)),
        tf("camera_tras_link", FRAME_OTICO, (0.0, 0.0, 0.0), quaternion(-math.pi / 2, 0.0, -math.pi / 2)),
    ]), t0)

    info = None
    t_ini, k, escritas = time.time(), 0, 0
    fim = t0
    while k < n:
        ok, fr = cap.read()
        if not ok:
            break
        if k % a.passo == 0:
            Hf, Wf = fr.shape[:2]
            if a.metade == "esquerda":
                fr = fr[:, :Wf // 2]
            elif a.metade == "direita":
                fr = fr[:, Wf // 2:]
            H, W = fr.shape[:2]
            if info is None:
                fx = (W / 2.0) / math.tan(math.radians(a.hfov) / 2.0)
                info = dict(height=H, width=W, distortion_model="plumb_bob", d=[0.0] * 5,
                            k=[fx, 0.0, W / 2.0, 0.0, fx, H / 2.0, 0.0, 0.0, 1.0],
                            r=[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
                            p=[fx, 0.0, W / 2.0, 0.0, 0.0, fx, H / 2.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                            binning_x=0, binning_y=0,
                            roi=dict(x_offset=0, y_offset=0, height=0, width=0, do_rectify=False))
            ok, jpg = cv2.imencode(".jpg", fr, [cv2.IMWRITE_JPEG_QUALITY, a.qualidade])
            cab = dict(stamp=stamp(ts[k]), frame_id=FRAME_OTICO)
            escrever(TOPICO_IMG, dict(header=cab, format="jpeg", data=jpg.tobytes()), ts[k])
            escrever(TOPICO_INFO, dict(info, header=cab), ts[k])
            fim = ts[k]
            escritas += 1
            if escritas % 500 == 0:
                v = escritas / max(time.time() - t_ini, 1e-6)
                print(f"[mcap] {k + 1}/{n} imagens ({v:.0f}/s)", end="\r", flush=True)
        k += 1
    print()

    meta = metadata_yaml(nome, t0, fim, contagens, esquemas)
    w.add_metadata("rosbag2", {"serialized_metadata": meta.split("rosbag2_bagfile_information:\n", 1)[1]
                               .replace("\n  ", "\n")[2:]})
    w.finish()
    f.close()
    with open(os.path.join(saida, "metadata.yaml"), "w", encoding="utf-8", newline="\n") as fm:
        fm.write(meta)
    dur = (fim - t0) / 1e9
    print(f"{escritas} imagens ({dur / 60:.1f} min) -> {caminho} "
          f"({os.path.getsize(caminho) / 1e9:.2f} GB)")


if __name__ == "__main__":
    sys.exit(main())
