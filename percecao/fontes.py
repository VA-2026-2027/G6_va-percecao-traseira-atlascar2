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
import os

import cv2
import numpy as np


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


# velocidade do carro num bag: std_msgs/Float32 (m/s) num tópico "velocidade"/"speed",
# nav_msgs/Odometry ou geometry_msgs/TwistStamped (linear.x)
def _velocidade_do_mcap(mcap_path):
    """(t, v) da velocidade do carro gravada no bag, ou None se não houver."""
    from mcap.reader import make_reader
    from mcap_ros2.decoder import DecoderFactory
    with open(mcap_path, "rb") as f:
        r = make_reader(f, decoder_factories=[DecoderFactory()])
        s = r.get_summary()
        sch = {sid: x.name for sid, x in s.schemas.items()}
        topico = None
        for c in s.channels.values():
            nome = sch.get(c.schema_id, "")
            if (nome == "std_msgs/msg/Float32" and any(k in c.topic.lower() for k in ("veloc", "speed"))) \
                    or nome in ("nav_msgs/msg/Odometry", "geometry_msgs/msg/TwistStamped"):
                topico = c.topic
                break
        if topico is None:
            return None
        ts, vs = [], []
        for _, c, m, d in r.iter_decoded_messages(topics=[topico]):
            if hasattr(d, "data"):
                v = d.data
            elif hasattr(d, "twist") and hasattr(d.twist, "twist"):
                v = d.twist.twist.linear.x
            else:
                v = d.twist.linear.x
            ts.append(m.log_time / 1e9)
            vs.append(float(v))
    print(f"[fontes] velocidade do carro no bag: {topico} ({len(ts)} medidas)")
    return np.column_stack([ts, vs]) if ts else None


def _extras_do_mcap(mcap_path, avi):
    """Ficheiros ao lado da cache .avi: instantes das imagens e velocidade do carro."""
    topico = _topico_imagem(mcap_path)
    np.save(avi + ".tempos.npy", _tempos_do_mcap(mcap_path, topico))
    vel = _velocidade_do_mcap(mcap_path)
    if vel is not None:
        np.save(avi + ".velocidade.npy", vel)
    elif os.path.isfile(avi + ".velocidade.npy"):
        os.remove(avi + ".velocidade.npy")


def _frames_do_mcap(mcap_path, topico):
    from mcap_ros2.reader import read_ros2_messages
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
        if img is not None:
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
            if not os.path.isfile(avi_cache + ".tempos.npy") or \
                    os.path.getmtime(avi_cache + ".tempos.npy") < os.path.getmtime(mcap):
                _extras_do_mcap(mcap, avi_cache)
            self.tempos = np.load(avi_cache + ".tempos.npy")
            if os.path.isfile(avi_cache + ".velocidade.npy"):
                self.velocidade = np.load(avi_cache + ".velocidade.npy")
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

    def velocidade_em(self, k, tol=1.0):
        """Velocidade do carro (m/s) gravada no bag no instante da imagem k, ou None."""
        if self.velocidade is None or self.tempos is None or not (0 <= k < len(self.tempos)):
            return None
        t = self.tempos[k]
        tv, vv = self.velocidade[:, 0], self.velocidade[:, 1]
        j = int(np.searchsorted(tv, t))
        viz = [i for i in (j - 1, j) if 0 <= i < len(tv) and abs(tv[i] - t) <= tol]
        if not viz:
            return None
        if len(viz) == 2 and tv[viz[1]] > tv[viz[0]]:
            return float(np.interp(t, tv[viz], vv[viz]))
        return float(vv[viz[0]])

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
