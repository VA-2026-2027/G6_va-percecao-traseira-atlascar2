"""
fontes.py — abstrai a origem das imagens (vídeo / pasta de imagens / rosbag MCAP).

Dá uma classe Fonte com:
  .n, .fps, .largura, .altura, .tipo
  .iterar()  -> gera (idx, frame_BGR) por ordem (para o processamento)
  .ler(k)    -> devolve a k-ésima frame (acesso aleatório, para o player)

Para um rosbag MCAP, as frames são exportadas UMA vez para um .avi em
data/cache/<nome do bag>.avi e a partir daí é tratado como vídeo — assim o player
pode recuar/saltar sem ROS. Se a cache já existir (e for mais recente que o bag),
é reutilizada: abrir o mesmo bag uma 2.ª vez é imediato.

ler_imagem/gravar_imagem: o cv2.imread/imwrite do Windows falha em caminhos com
acentos (ex. "5º ano"); estas versões funcionam com qualquer caminho.
"""
import glob
import json
import os

import cv2
import numpy as np

from . import montagem
from .sincronizacao import LATENCIA_CAMARA


# ------------------------- imagens (caminhos com acentos) -------------------------
def ler_imagem(caminho, flags=cv2.IMREAD_COLOR):
    """cv2.imread que aceita caminhos com acentos (Windows). None se falhar."""
    try:
        buf = np.fromfile(str(caminho), dtype=np.uint8)
    except OSError:
        return None
    return cv2.imdecode(buf, flags) if buf.size else None


def gravar_imagem(caminho, img, params=()):
    """cv2.imwrite que aceita caminhos com acentos (Windows). Devolve True/False."""
    ok, buf = cv2.imencode(os.path.splitext(str(caminho))[1] or ".png", img, list(params))
    if ok:
        buf.tofile(str(caminho))
    return bool(ok)


# ------------------------- rosbag MCAP -------------------------
def encontrar_mcap(fonte):
    if os.path.isfile(fonte) and fonte.lower().endswith(".mcap"):
        return fonte
    if os.path.isdir(fonte):
        achados = sorted(glob.glob(os.path.join(fonte, "*.mcap")))
        if len(achados) > 1:
            print(f"AVISO: o bag tem {len(achados)} ficheiros .mcap; só se lê o primeiro "
                  f"({os.path.basename(achados[0])}). Para os outros, indicar o ficheiro")
        if achados:
            return achados[0]
    return None


def _topico_imagem(mcap_path):
    from mcap.reader import make_reader
    with open(mcap_path, "rb") as f:
        summary = make_reader(f).get_summary()
        schemas = {sid: s.name for sid, s in summary.schemas.items()}
        cands = []
        for c in summary.channels.values():
            nome = schemas.get(c.schema_id, "")
            if nome.endswith("CompressedImage"):
                cands.append((0, c.topic))
            elif nome.endswith("msg/Image"):
                cands.append((1, c.topic))
    assert cands, "Nenhum tópico de imagem no bag."
    cands.sort()
    return cands[0][1]


def _fps_do_mcap(mcap_path, topico):
    """fps médio do tópico (n.º de imagens / duração do bag); 0 se não der para saber."""
    from mcap.reader import make_reader
    try:
        with open(mcap_path, "rb") as f:
            s = make_reader(f).get_summary()
        cid = next(c.id for c in s.channels.values() if c.topic == topico)
        n = s.statistics.channel_message_counts.get(cid, 0)
        dur = (s.statistics.message_end_time - s.statistics.message_start_time) / 1e9
        return float(min(max((n - 1) / dur, 1.0), 60.0)) if n > 1 and dur > 0 else 0.0
    except Exception:
        return 0.0


def _tempos_do_mcap(mcap_path, topico):
    """Instante (s) de cada imagem do bag, sem descodificar as imagens."""
    from mcap.reader import make_reader
    with open(mcap_path, "rb") as f:
        return np.array([m.log_time / 1e9 for _, c, m in make_reader(f).iter_messages(topics=[topico])])


# Navegação gravada no bag (grupo G7 e afins), por ordem de preferência:
#   velocidade: /localizacao/eskf3d/odom (ESKF do G7, Odometry: twist no corpo, com sinal)
#               > /novatel/oem7/inspva (velocidades N/E projetadas no rumo: com sinal)
#               > std_msgs/Float32 num tópico "velocidade"/"speed" > outro Odometry/TwistStamped
#   pose:       /localizacao/eskf3d/odom + /localizacao/eskf3d (lat/lon do base_link)
#               > /novatel/oem7/inspva (lat/lon do base_link: a origem do SETINSOFFSET)
#   direção:    /can/steering_angle (ackermann_msgs/AckermannDriveStamped, rad, + = esquerda)
#   marcha:     /atlascar2/marcha_atras (std_msgs/Bool) -> 1/0
#   pisca:      /atlascar2/pisca (std_msgs/String) -> +1 esquerda, -1 direita, 0 nenhum
# LiDAR (G04): /g04/classificacao (JSON) e /g04/obstaculos (PointCloud2), para fusao_lidar.
# O /novatel/oem7/odom do driver não serve: a velocidade vem a zero.
PERIODO_NAV = 0.1     # s: chega para a perceção (a 15 fps) e poupa memória (o INS dá 50 Hz)


def _decimar(ts, periodo=PERIODO_NAV):
    ultimo, manter = -1e18, []
    for i, t in enumerate(ts):
        if t - ultimo >= periodo:
            manter.append(i)
            ultimo = t
    return manter


def _topicos_com_mensagens(s):
    """Tópicos do bag com pelo menos uma mensagem. Um nó que corre sem publicar deixa o tópico
    no bag, vazio (e fora das contagens): na volta de 21/12 o ESKF do G7, sem o encoder."""
    n = s.statistics.channel_message_counts if s.statistics else None
    return {c.topic for cid, c in s.channels.items() if n is None or n.get(cid, 0) > 0}


def _navegacao_do_mcap(mcap_path):
    """dict com 'velocidade' (t, v), 'pose' (t, lat, lon, rumo ENU) e 'direcao' (t, rad),
    cada um um array ou None, do que o bag tiver."""
    import math

    from mcap.reader import make_reader
    from mcap_ros2.decoder import DecoderFactory

    from .localizacao import NavegacaoINS, yaw_de_quaternion
    with open(mcap_path, "rb") as f:
        r = make_reader(f, decoder_factories=[DecoderFactory()])
        s = r.get_summary()
        sch = {sid: x.name for sid, x in s.schemas.items()}
        com_msgs = _topicos_com_mensagens(s)
        canais = {c.topic: sch.get(c.schema_id, "") for c in s.channels.values() if c.topic in com_msgs}
        tem = canais.__contains__
        vel, pose, dirc, marcha, pisca = [], [], [], [], []
        fix_eskf = []
        ins, t_ins = NavegacaoINS(), -1e18
        topicos = [t for t in ("/localizacao/eskf3d/odom", "/localizacao/eskf3d",
                               "/novatel/oem7/inspva", "/can/steering_angle") if tem(t)]
        extra = [t for t in (TOPICO_MARCHA, TOPICO_PISCA) if tem(t)]
        float_vel = next((t for t, n in canais.items() if n == "std_msgs/msg/Float32"
                          and any(k in t.lower() for k in ("veloc", "speed"))), None)
        if float_vel and not (tem("/localizacao/eskf3d/odom") or tem("/novatel/oem7/inspva")):
            topicos.append(float_vel)
        if not topicos and not extra:
            outro = next((t for t, n in canais.items() if n in ("nav_msgs/msg/Odometry",
                         "geometry_msgs/msg/TwistStamped") and "novatel" not in t), None)
            if outro is None:
                return {}
            topicos = [outro]
        usa_eskf = tem("/localizacao/eskf3d/odom")
        if tem("/novatel/oem7/inspva") and not usa_eskf:
            topicos += [t for t in TOPICOS_INS if tem(t)]
        for _, c, m, d in r.iter_decoded_messages(topics=topicos + extra):
            t, tp = m.log_time / 1e9, c.topic
            if tp == TOPICO_MARCHA:
                marcha.append((t, 1.0 if d.data else 0.0))
            elif tp == TOPICO_PISCA:
                pisca.append((t, PISCA_COD.get(str(d.data).strip().lower(), 0.0)))
            elif tp == "/can/steering_angle":
                dirc.append((t, float(d.drive.steering_angle)))
            elif tp == "/localizacao/eskf3d":
                fix_eskf.append((t, float(d.latitude), float(d.longitude)))
            elif tp == "/novatel/oem7/inspva":
                if usa_eskf or t - t_ins < 0.999 * PERIODO_NAV:
                    continue
                t_ins = t
                ins.inspva(t, d.status.status, d.latitude, d.longitude, d.azimuth,
                           d.north_velocity, d.east_velocity)
                v, p = ins.estado(t)
                if v is not None:
                    vel.append((t, v))
                if p is not None:
                    pose.append((t, *p))
            elif tp in TOPICOS_INS:
                entregar_ins(ins, tp, t, d)
            elif hasattr(d, "twist") and hasattr(d.twist, "twist"):           # Odometry
                q = d.pose.pose.orientation
                vel.append((t, float(d.twist.twist.linear.x)))
                pose.append((t, math.nan, math.nan, yaw_de_quaternion(q.x, q.y, q.z, q.w)))
            elif hasattr(d, "twist"):                                         # TwistStamped
                vel.append((t, float(d.twist.linear.x)))
            elif hasattr(d, "data"):                                          # Float32
                vel.append((t, float(d.data)))
    if usa_eskf and fix_eskf and pose:
        # o Odometry do ESKF tem o rumo; o NavSatFix do ESKF, a lat/lon (os mesmos instantes)
        tf_, la, lo = (np.array(v) for v in zip(*fix_eskf))
        pt = np.array([p[0] for p in pose])
        j = np.clip(np.searchsorted(tf_, pt), 0, len(tf_) - 1)
        pose = [(p[0], float(la[k]), float(lo[k]), p[3]) for p, k in zip(pose, j)
                if abs(tf_[k] - p[0]) < 0.2]
    elif fix_eskf:
        # só o NavSatFix do ESKF (sem o Odometry): a posição do ESKF, que continua sem GNSS
        # (parques subterrâneos), com o rumo do INSPVA mais próximo, se houver (senão, o
        # percurso estima-o pelo movimento)
        tf_ = np.array([f[0] for f in fix_eskf])
        rumo = np.full(len(tf_), math.nan)
        if pose:
            pt = np.array([p[0] for p in pose])
            k = np.clip(np.searchsorted(pt, tf_), 0, len(pt) - 1)
            perto = np.abs(pt[k] - tf_) < 0.2
            rumo[perto] = [pose[i][3] for i in k[perto]]
        pose = [(f[0], f[1], f[2], float(r)) for f, r in zip(fix_eskf, rumo)]
    pose = [p for p in pose if math.isfinite(p[1])]
    out = {}
    for nome, lst in (("velocidade", vel), ("pose", pose), ("direcao", dirc)):
        if lst:
            lst.sort(key=lambda a: a[0])
            arr = np.array(lst, dtype=float)
            out[nome] = arr[_decimar(arr[:, 0])]
    for nome, lst in (("marcha", marcha), ("pisca", pisca)):     # estados: só as mudanças
        if lst:
            lst.sort(key=lambda a: a[0])
            out[nome] = np.array([a for i, a in enumerate(lst) if i == 0 or a[1] != lst[i - 1][1]]
                                 + [lst[-1]], dtype=float)
    if out:
        print("[fontes] navegação no bag: " + ", ".join(f"{k} ({len(v)})" for k, v in out.items())
              + f" de {', '.join(topicos + extra)}")
    return out


# o que o recetor do G7 diz da qualidade do INS, a velocidade Doppler e a posição GNSS
TOPICOS_INS = ("/novatel/oem7/inspvax", "/novatel/oem7/bestvel", "/novatel/oem7/fix")


def entregar_ins(ins, topico, t, d):
    """Mensagem do driver da NovAtel (já descodificada, do bag ou do ROS) -> NavegacaoINS."""
    if topico.endswith("inspvax"):
        ins.inspvax(t, d.azimuth_stdev, d.latitude_stdev)
    elif topico.endswith("bestvel"):
        ins.bestvel(t, d.hor_speed, d.trk_gnd, d.sol_status.status == 0 and d.vel_type.type != 0)
    elif topico.endswith("fix"):
        ins.fix(t, d.latitude, d.longitude, d.status.status >= 0, max(d.position_covariance[0], 0.0) ** 0.5)
    else:
        ins.inspva(t, d.status.status, d.latitude, d.longitude, d.azimuth, d.north_velocity, d.east_velocity)


TOPICO_MARCHA, TOPICO_PISCA = "/atlascar2/marcha_atras", "/atlascar2/pisca"
PISCA_COD = {"esquerda": 1.0, "direita": -1.0}
NAV_FICHEIROS = ("velocidade", "pose", "direcao", "marcha", "pisca")
TOPICO_LIDAR_OBJ, TOPICO_LIDAR_NUVEM = "/g04/classificacao", "/g04/obstaculos"
VERSAO_EXTRAS = 5       # sobe quando os extras mudam: as caches antigas refazem-se sozinhas


def xyz_de_pointcloud2(d):
    """(N, 3) float32 de um sensor_msgs/PointCloud2 já descodificado (sem ROS), sem NaN."""
    campos = {f.name: f for f in d.fields}
    if not all(k in campos for k in "xyz") or d.point_step <= 0:
        return np.zeros((0, 3), np.float32)
    n = int(d.width) * int(d.height)
    buf = np.frombuffer(bytes(d.data), dtype=np.uint8)[: n * d.point_step]
    n = len(buf) // d.point_step
    tipo = {7: "f4", 8: "f8"}                       # FLOAT32, FLOAT64
    ordem = ">" if d.is_bigendian else "<"
    cols = []
    for k in "xyz":
        f = campos[k]
        if f.datatype not in tipo:
            return np.zeros((0, 3), np.float32)
        dt = np.dtype(ordem + tipo[f.datatype])
        linhas = buf[: n * d.point_step].reshape(n, d.point_step)[:, f.offset:f.offset + dt.itemsize]
        cols.append(np.ascontiguousarray(linhas).view(dt).ravel())
    xyz = np.column_stack(cols).astype(np.float32)
    return xyz[np.isfinite(xyz).all(axis=1)]


def _lidar_do_mcap(mcap_path):
    """O LiDAR do G04: dict(obj_t, obj_json, nuvem_t, nuvem_idx, nuvem_xyz), ou None.
    Se o bag tem os /g04/* (o que os nós deles publicaram ao vivo), usa-os; senão, e se tem o
    Velodyne (/velodyne_packets ou /velodyne_points), corre o G04 aqui (lidar_g04.py), com os
    parâmetros atuais. Instantes = log_time (os mesmos das imagens). A nuvem fica toda junta
    (nuvem_xyz) e nuvem_idx[i]:nuvem_idx[i+1] são os pontos da mensagem i."""
    from mcap.reader import make_reader
    from mcap_ros2.decoder import DecoderFactory
    with open(mcap_path, "rb") as f:
        r = make_reader(f, decoder_factories=[DecoderFactory()])
        s = r.get_summary()
        todos = _topicos_com_mensagens(s)
        topicos = [t for t in (TOPICO_LIDAR_OBJ, TOPICO_LIDAR_NUVEM) if t in todos]
        if not topicos:
            return _lidar_g04_do_velodyne(mcap_path, todos)
        obj_t, obj_json, nuv_t, nuv = [], [], [], []
        for _, c, m, d in r.iter_decoded_messages(topics=topicos):
            if c.topic == TOPICO_LIDAR_OBJ:
                obj_t.append(m.log_time / 1e9)
                obj_json.append(str(d.data))
            else:
                nuv_t.append(m.log_time / 1e9)
                nuv.append(xyz_de_pointcloud2(d))
    return _juntar_lidar(obj_t, obj_json, nuv_t, nuv, "no bag")


def _lidar_g04_do_velodyne(mcap_path, topicos):
    """Corre o G04 sobre o Velodyne gravado (sem os /g04/* no bag); None se não houver."""
    from .lidar_g04 import TOPICO, TOPICO_PACOTES, nuvens_g04
    if TOPICO not in topicos and TOPICO_PACOTES not in topicos:
        return None
    print("[fontes] sem /g04/* no bag: a correr o G04 sobre o Velodyne (uma vez; fica em cache)...")
    obj_t, obj_json, nuv_t, nuv = [], [], [], []
    for t, obst, info, _ in nuvens_g04(mcap_path, absoluto=True):
        obj_t.append(t)
        obj_json.append(json.dumps(info, separators=(",", ":")))
        nuv_t.append(t)
        nuv.append(obst)
    return _juntar_lidar(obj_t, obj_json, nuv_t, nuv, "calculado do Velodyne")


def _juntar_lidar(obj_t, obj_json, nuv_t, nuv, origem):
    if not obj_t and not nuv_t:
        return None
    o = np.argsort(obj_t, kind="stable")
    k = np.argsort(nuv_t, kind="stable")
    nuv = [nuv[i] for i in k]
    idx = np.concatenate([[0], np.cumsum([len(a) for a in nuv])]).astype(np.int64)
    print(f"[fontes] LiDAR (G04) {origem}: {len(obj_t)} listas de objetos, {len(nuv_t)} nuvens")
    return dict(obj_t=np.asarray(obj_t, float)[o], obj_json=np.asarray(obj_json, dtype=str)[o],
                nuvem_t=np.asarray(nuv_t, float)[k], nuvem_idx=idx,
                nuvem_xyz=np.concatenate(nuv) if nuv else np.zeros((0, 3), np.float32))


def _extras_do_mcap(mcap_path, avi):
    """Ficheiros ao lado da cache .avi: instantes das imagens e a navegação (velocidade,
    pose e direção do carro), se o bag a tiver."""
    topico = _topico_imagem(mcap_path)
    np.save(avi + ".tempos.npy", _tempos_do_mcap(mcap_path, topico))
    nav = _navegacao_do_mcap(mcap_path)
    for nome in NAV_FICHEIROS:
        fich = f"{avi}.{nome}.npy"
        if nome in nav:
            np.save(fich, nav[nome])
        elif os.path.isfile(fich):
            os.remove(fich)
    lid = _lidar_do_mcap(mcap_path)
    if lid is not None:
        np.savez(avi + ".lidar.npz", **lid)
    elif os.path.isfile(avi + ".lidar.npz"):
        os.remove(avi + ".lidar.npz")
    with open(avi + ".extras", "w") as f:
        f.write(str(VERSAO_EXTRAS))


def _extras_em_dia(mcap_path, avi):
    try:
        with open(avi + ".extras") as f:
            versao = int(f.read().strip() or 0)
    except (OSError, ValueError):
        return False
    return (versao >= VERSAO_EXTRAS and os.path.isfile(avi + ".tempos.npy")
            and os.path.getmtime(avi + ".tempos.npy") >= os.path.getmtime(mcap_path))


def _frames_do_mcap(mcap_path, topico):
    from mcap_ros2.reader import read_ros2_messages
    ant = None
    for m in read_ros2_messages(mcap_path, topics=[topico]):
        msg = m.ros_msg
        tipo = m.schema.name
        if tipo.endswith("CompressedImage"):
            buf = np.frombuffer(bytes(msg.data), dtype=np.uint8)
            img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        else:
            h, w = int(msg.height), int(msg.width)
            data = np.frombuffer(bytes(msg.data), dtype=np.uint8)
            enc = getattr(msg, "encoding", "rgb8")
            if enc in ("rgb8", "bgr8"):
                img = data.reshape(h, w, 3)
                if enc == "rgb8":
                    img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
            elif enc == "mono8":
                img = cv2.cvtColor(data.reshape(h, w), cv2.COLOR_GRAY2BGR)
            else:
                img = data.reshape(h, w, -1)[:, :, :3]
        # log_time é um datetime no mcap_ros2; log_time_ns é o inteiro (ns)
        t = getattr(m, "log_time_ns", None)
        t = t / 1e9 if t is not None else None
        if img is None:            # imagem estragada: repete a anterior, para o vídeo e os instantes
            img = ant              # (tempos.npy, um por mensagem) continuarem certos
        if img is not None:
            ant = img
            yield img, t


def exportar_mcap_para_avi(mcap_path, avi_saida, fps=0.0):
    """Descodifica o bag e grava as frames num .avi MJPG. Devolve (caminho, fps, n)."""
    os.makedirs(os.path.dirname(os.path.abspath(avi_saida)), exist_ok=True)
    topico = _topico_imagem(mcap_path)
    print(f"[fontes] rosbag: {mcap_path}  topico={topico}")
    if fps <= 0:
        fps = _fps_do_mcap(mcap_path, topico)
    vw = None
    t0 = None
    prim = None
    n = 0
    fps_real = fps
    for img, t in _frames_do_mcap(mcap_path, topico):
        if vw is None and prim is None and fps <= 0:
            t0, prim = t, img
        elif vw is None:
            if fps > 0:
                fps_real = fps
                vw = _abrir_writer(avi_saida, img, fps_real)
                vw.write(img)
            else:
                dt = (t - t0) if (t is not None and t0 is not None) else None
                fps_real = (1.0 / dt) if (dt and dt > 0) else 15.0
                fps_real = float(min(max(fps_real, 1.0), 60.0))
                vw = _abrir_writer(avi_saida, prim, fps_real)
                vw.write(prim)
                vw.write(img)
        else:
            vw.write(img)
        n += 1
        if n % 200 == 0:
            print(f"[fontes] {n} frames exportadas...", flush=True)
    if vw is None and prim is not None:
        fps_real = 15.0
        vw = _abrir_writer(avi_saida, prim, fps_real)
        vw.write(prim)
    if vw is not None:
        vw.release()
    print(f"[fontes] vídeo exportado: {avi_saida} ({n} frames, {fps_real:.1f} fps)")
    return avi_saida, fps_real, n


def _abrir_writer(caminho, img, fps):
    h, w = img.shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    vw = cv2.VideoWriter(caminho, fourcc, float(fps), (int(w), int(h)))
    if not vw.isOpened():
        raise RuntimeError(f"Não consegui abrir o VideoWriter em {caminho}")
    return vw


# ------------------------- classe Fonte -------------------------
EXT_VIDEO = (".avi", ".mp4", ".mov", ".mkv", ".ogg", ".m4v", ".wmv", ".mpg", ".mpeg")


class Fonte:
    def __init__(self, caminho, topico=None, avi_cache=None):
        self.caminho = caminho
        self.tipo = None
        self._cap = None
        self._ficheiros = None
        self.tempos = None         # instante (s) de cada imagem, se a fonte o tiver (bag)
        self.velocidade = None     # [(t, v m/s)] da velocidade do carro, se o bag a tiver
        self.pose = None           # [(t, lat, lon, rumo ENU)] do carro (GNSS/INS do G7)
        self.direcao = None        # [(t, ângulo das rodas rad)] (CAN do G7)
        self.marcha = None         # [(t, 1/0)] marcha-atrás engatada (só as mudanças)
        self.pisca = None          # [(t, +1 esq / -1 dir / 0)] (só as mudanças)
        self.montagem = montagem.do_bag(caminho)     # pose da câmara e do LiDAR nesta gravação
        self.lidar = None          # dict do _lidar_do_mcap (objetos e nuvens do G04)

        ext = os.path.splitext(str(caminho))[1].lower()
        mcap = encontrar_mcap(caminho) if os.path.isdir(caminho) or ext == ".mcap" else None

        if mcap:                                   # rosbag -> exporta para .avi (cache)
            if avi_cache is None:
                nome = os.path.splitext(os.path.basename(mcap))[0]
                avi_cache = os.path.join("data", "cache", nome + ".avi")
            if (os.path.isfile(avi_cache) and os.path.getsize(avi_cache) > 0
                    and os.path.getmtime(avi_cache) >= os.path.getmtime(mcap)):
                print(f"[fontes] a usar a cache {avi_cache}")
                fps = 0.0
            else:
                avi_cache, fps, _ = exportar_mcap_para_avi(mcap, avi_cache)
            if not _extras_em_dia(mcap, avi_cache):
                _extras_do_mcap(mcap, avi_cache)
            # o bag guarda o instante em que a imagem CHEGOU ao PC; foi tirada antes disso
            self.tempos = np.load(avi_cache + ".tempos.npy") - LATENCIA_CAMARA
            for nome in NAV_FICHEIROS:
                if os.path.isfile(f"{avi_cache}.{nome}.npy"):
                    setattr(self, nome, np.load(f"{avi_cache}.{nome}.npy"))
            if os.path.isfile(avi_cache + ".lidar.npz"):
                with np.load(avi_cache + ".lidar.npz") as z:
                    self.lidar = {k: z[k] for k in z.files}
            self.caminho = avi_cache
            self._abrir_video(self.caminho)
            if fps > 0:
                self.fps = fps
        elif ext in EXT_VIDEO:                      # vídeo
            self._abrir_video(caminho)
        elif os.path.isdir(caminho):               # pasta de imagens
            self._abrir_imagens(caminho)
        else:
            raise ValueError(f"Fonte não suportada: {caminho}")

    # ---- vídeo ----
    def _abrir_video(self, caminho):
        self.tipo = "video"
        self._cap = cv2.VideoCapture(caminho)
        if not self._cap.isOpened():
            raise RuntimeError(f"Não consegui abrir o vídeo: {caminho}")
        self._pos = 0                      # próxima frame que o cap vai devolver
        self.n = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.fps = self._cap.get(cv2.CAP_PROP_FPS) or 15.0
        self.largura = int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.altura = int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # ---- pasta de imagens ----
    def _abrir_imagens(self, pasta):
        self.tipo = "imagens"
        fich = []
        for padrao in ("*.jpg", "*.jpeg", "*.png", "*.bmp"):
            fich += glob.glob(os.path.join(pasta, padrao))
        self._ficheiros = sorted(fich)
        if not self._ficheiros:
            raise RuntimeError(f"Sem imagens em {pasta}")
        im0 = ler_imagem(self._ficheiros[0])
        if im0 is None:
            raise RuntimeError(f"Não consegui ler {self._ficheiros[0]}")
        self.n = len(self._ficheiros)
        self.fps = 15.0
        self.altura, self.largura = im0.shape[:2]

    # ---- API ----
    def tempo(self, k):
        """Instante (s) da imagem k: o do bag, se houver; senão k / fps."""
        if self.tempos is not None and 0 <= k < len(self.tempos):
            return float(self.tempos[k] - self.tempos[0])
        return k / (self.fps or 15.0)

    def _no_instante(self, arr, k, tol):
        """Linha de arr (coluna 0 = tempo) no instante da imagem k: interpolada entre as duas
        vizinhas (a última coluna, se for um ângulo, vem da mais próxima). None se não houver."""
        if arr is None or self.tempos is None or not (0 <= k < len(self.tempos)):
            return None
        t = self.tempos[k]
        ta = arr[:, 0]
        j = int(np.searchsorted(ta, t))
        viz = [i for i in (j - 1, j) if 0 <= i < len(ta) and abs(ta[i] - t) <= tol]
        if not viz:
            return None
        if len(viz) == 2 and ta[viz[1]] > ta[viz[0]]:
            a = (t - ta[viz[0]]) / (ta[viz[1]] - ta[viz[0]])
            return arr[viz[0]] * (1 - a) + arr[viz[1]] * a, arr[min(viz, key=lambda i: abs(ta[i] - t))]
        return arr[viz[0]], arr[viz[0]]

    def velocidade_em(self, k, tol=1.0):
        """Velocidade do carro (m/s) gravada no bag no instante da imagem k, ou None."""
        r = self._no_instante(self.velocidade, k, tol)
        return None if r is None else float(r[0][1])

    def pose_em(self, k, tol=1.0):
        """(lat, lon, rumo ENU rad) do carro no instante da imagem k, ou None."""
        r = self._no_instante(self.pose, k, tol)
        return None if r is None else (float(r[0][1]), float(r[0][2]), float(r[1][3]))

    def direcao_em(self, k, tol=0.5):
        """Ângulo das rodas da frente (rad, + = esquerda) no instante da imagem k, ou None."""
        r = self._no_instante(self.direcao, k, tol)
        return None if r is None else float(r[0][1])

    def _estado_em(self, arr, k):
        """Valor de um estado gravado só nas mudanças (a última até à imagem k), ou None."""
        if arr is None or self.tempos is None or not (0 <= k < len(self.tempos)):
            return None
        j = int(np.searchsorted(arr[:, 0], self.tempos[k], side="right")) - 1
        return None if j < 0 else float(arr[j, 1])

    def marcha_atras_em(self, k):
        """True/False (marcha-atrás engatada) no instante da imagem k, ou None."""
        v = self._estado_em(self.marcha, k)
        return None if v is None else v > 0.5

    def pisca_em(self, k):
        """'esquerda'/'direita' (pisca ligado) no instante da imagem k, ou None."""
        v = self._estado_em(self.pisca, k)
        return None if not v else ("esquerda" if v > 0 else "direita")

    def lidar_em(self, k, atraso_max=0.5):
        """O que o G04 publicou por último até à imagem k: dict(objetos=(i, t, json) ou None,
        nuvem=(i, t, xyz) ou None). i = índice da mensagem (para não a entregar duas vezes);
        t no relógio de tempo(k). Mensagens com mais de atraso_max s ficam de fora."""
        L = self.lidar
        out = dict(objetos=None, nuvem=None)
        if L is None or self.tempos is None or not (0 <= k < len(self.tempos)):
            return out
        tk, t0 = self.tempos[k], self.tempos[0]
        i = int(np.searchsorted(L["obj_t"], tk, side="right")) - 1
        if i >= 0 and tk - L["obj_t"][i] <= atraso_max:
            out["objetos"] = (i, float(L["obj_t"][i] - t0), str(L["obj_json"][i]))
        j = int(np.searchsorted(L["nuvem_t"], tk, side="right")) - 1
        if j >= 0 and tk - L["nuvem_t"][j] <= atraso_max:
            a, b = L["nuvem_idx"][j], L["nuvem_idx"][j + 1]
            out["nuvem"] = (j, float(L["nuvem_t"][j] - t0), L["nuvem_xyz"][a:b])
        return out

    def ler(self, k):
        """Frame k (0-based), acesso aleatório. Devolve BGR ou None.
        Em reprodução sequencial (k == posição atual) NÃO salta no ficheiro,
        o que torna o play fluido; só procura quando há um salto."""
        k = max(0, min(int(k), self.n - 1))
        if self.tipo == "video":
            if k != self._pos:
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, k)
                self._pos = k
            ok, frame = self._cap.read()
            if ok:
                self._pos += 1
                return frame
            if k > 0:                              # última frame pode falhar -> tenta a anterior
                self._cap.set(cv2.CAP_PROP_POS_FRAMES, k - 1)
                ok, frame = self._cap.read()
                self._pos = k if ok else self._pos
                return frame if ok else None
            return None
        return ler_imagem(self._ficheiros[k])

    def iterar(self):
        """Gera (idx, frame) por ordem, para o processamento."""
        if self.tipo == "video":
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            self._pos = 0
            idx = 0
            while True:
                ok, frame = self._cap.read()
                if not ok:
                    break
                self._pos += 1
                yield idx, frame
                idx += 1
        else:
            for idx, f in enumerate(self._ficheiros):
                img = ler_imagem(f)
                if img is not None:
                    yield idx, img

    def fechar(self):
        if self._cap is not None:
            self._cap.release()
