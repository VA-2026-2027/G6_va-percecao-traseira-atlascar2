#!/usr/bin/env python3
"""
Nó 'percecao' — a perceção da câmara traseira, AO VIVO, em ROS 2.

SUBSCREVE
  <image_topic>  (sensor_msgs/CompressedImage ou sensor_msgs/Image)
                 por omissão /atlascar2/camera_tras/image_raw/compressed (o driver usb_cam)
  <velocidade_topic> (std_msgs/Float32, m/s, OPCIONAL; negativa = marcha-atrás) velocidade
                 do carro -> regra dos 2 segundos, objetos parados/em movimento, TTC em
                 marcha-atrás. Sem ela (ou parada há mais de velocidade_timeout_s), usa-se
                 a velocidade estimada pela própria câmara (percecao/egomovimento.py).

PUBLICA (no namespace do grupo, por omissão /g06/...)
  grelha_local         nav_msgs/OccupancyGrid           grelha de ocupação no base_link
                                                       (contrato comum da aula 10)
  agentes              va_percecao_msgs/Agentes        veículos, duas rodas, peões e sinais
                                                       com ID, distância, faixa, TTC
  deteccoes            vision_msgs/Detection2DArray    o mesmo em tipos normalizados
  pavimento            va_percecao_msgs/Pavimento      linhas da faixa (+tipo), passadeiras,
                                                       linhas de paragem
  seguranca            va_percecao_msgs/EstadoSeguranca distância ao veículo de trás, mudança
                                                       de faixa, espaço livre, avisos
  (todos estes, exceto a grelha, em percecao/...)

Só PROCESSA e publica dados: a representação visual (imagem anotada, marcadores 3D) é
do nó 'visualizador', que subscreve estes tópicos.

O processamento é o MESMO da aplicação off-line (pacote Python 'percecao',
classe Pipeline). Corre numa thread à parte e trata sempre a imagem MAIS RECENTE:
se o modelo for mais lento que a câmara, as imagens intermédias são saltadas
(nunca se acumula atraso).
"""
import json
import math
import os
import sys
import threading
import time

import numpy as np
import rclpy
from nav_msgs.msg import OccupancyGrid
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage, Image
from std_msgs.msg import Float32, Header
from va_percecao_msgs.msg import Agentes, EstadoSeguranca, Pavimento
from vision_msgs.msg import Detection2DArray


def _importar_percecao(pasta):
    """O pacote Python 'percecao' vem do projeto (instalado com pip, ou na pasta dada)."""
    try:
        import percecao  # noqa: F401
    except ImportError:
        if pasta and os.path.isdir(os.path.join(pasta, "percecao")):
            sys.path.insert(0, pasta)
        else:
            raise


class NoPercecao(Node):
    def __init__(self):
        super().__init__("percecao")
        P = self.declare_parameter
        P("image_topic", "/atlascar2/camera_tras/image_raw/compressed")
        P("comprimida", True)                 # False -> sensor_msgs/Image (raw)
        P("velocidade_topic", "/atlascar2/velocidade")
        P("velocidade_timeout_s", 1.0)        # sem mensagens há mais do que isto -> câmara
        P("velocidade_visual", True)          # estimar a velocidade pela câmara (reserva)
        P("pasta_projeto", os.environ.get("VA_PROJETO", "/ws/projeto"))
        P("modelo", "modelos/yolo11m.pt")     # sem GPU: modelos/yolo11n.pt + imgsz 640
        P("imgsz", 1280)
        P("conf", 0.25)
        P("dispositivo", "")                  # "" automático | "cpu" | "0"
        P("sinais_det", "modelos/sinais_det.pt")
        P("sinais_cls", "modelos/sinais_cls.pt")
        P("sinais_pt", "modelos/sinais_pt_cls.pt")    # sinais portugueses ("" desliga)
        P("linhas", True)
        P("linhas_params", "{}")              # JSON, ex. '{"altura": 1.45}'
        P("seguranca_params", "{}")           # JSON, ex. '{"dist_seguranca": 15}'
        P("limiar_risco", 1.0)                # TTC (s): perigo se <= isto
        P("camara_traseira", True)            # False em vídeos de câmara frontal
        P("altura_camara", 1.45)              # m (escala das distâncias)
        # inclinação da câmara para baixo (graus): dá o horizonte em QUALQUER resolução (o usb_cam
        # dá 1280x720; a calibração foi feita a 640x480). horizonte_auto=true -> ponto de fuga
        # (vídeos de outras câmaras, por exemplo na câmara simulada)
        P("inclinacao_camara", 7.98)
        P("horizonte_auto", False)
        P("frame_imagem", "camera_tras_optical_frame")   # se a imagem vier sem frame_id
        P("frame_corpo", "camera_tras_link")  # corpo da câmara (para a pose na grelha)
        # grelha local (aula 10)
        P("publicar_grelha", True)
        P("frame_grelha", "base_link")
        P("resolucao", 0.2)
        P("x_min", -35.0)
        P("x_max", 5.0)
        P("y_min", -10.0)
        P("y_max", 10.0)
        P("alcance_livre", 30.0)
        P("hfov", 66.0)
        P("linhas_continuas_ocupadas", True)
        P("pose_camara_omissao", [-0.5, 0.0, math.pi])   # (x, y, yaw) se não houver /tf
        g = lambda n: self.get_parameter(n).value

        pasta = g("pasta_projeto")
        _importar_percecao(pasta)
        from percecao.pipeline import Config, Pipeline
        from va_g06 import conversao, grelha
        self.conv, self.grelha = conversao, grelha

        def no_projeto(p):
            return p if (not p or os.path.isabs(p) or os.path.exists(p)) else os.path.join(pasta, p)

        linhas_params = json.loads(g("linhas_params"))
        linhas_params.setdefault("altura", float(g("altura_camara")))
        if not bool(g("horizonte_auto")):
            linhas_params.setdefault("inclinacao", float(g("inclinacao_camara")))
        seg_params = json.loads(g("seguranca_params"))
        seg_params["traseira"] = bool(g("camara_traseira"))
        self.limiar = float(g("limiar_risco"))
        self.frame_imagem, self.frame_corpo = g("frame_imagem"), g("frame_corpo")
        self.grelha_on, self.frame_grelha = bool(g("publicar_grelha")), g("frame_grelha")
        self.par_grelha = dict(resolucao=float(g("resolucao")), x_min=float(g("x_min")),
                               x_max=float(g("x_max")), y_min=float(g("y_min")),
                               y_max=float(g("y_max")), alcance_livre=float(g("alcance_livre")),
                               hfov=float(g("hfov")),
                               linhas_continuas=bool(g("linhas_continuas_ocupadas")))
        self.pose_omissao = tuple(float(v) for v in g("pose_camara_omissao"))
        from tf2_ros import Buffer, TransformListener
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.get_logger().info(f"a carregar os modelos ({g('modelo')}, imgsz {g('imgsz')})...")
        self.pipe = Pipeline(Config(
            modelo=no_projeto(g("modelo")), imgsz=int(g("imgsz")), conf=float(g("conf")),
            dispositivo=g("dispositivo") or None,
            linhas=bool(g("linhas")), linhas_params=linhas_params,
            sinais_det=no_projeto(g("sinais_det")), sinais_cls=no_projeto(g("sinais_cls")),
            sinais_pt=no_projeto(g("sinais_pt")),
            limiar_risco=self.limiar, seguranca_params=seg_params,
            ego_visual=bool(g("velocidade_visual"))),
            log=lambda m: self.get_logger().info(m))
        self.lado_carro = (self.pipe.seguranca.lado_carro if self.pipe.seguranca else
                           (lambda l: {"img_esq": "direita", "img_dir": "esquerda"}[l]))

        # ---- publicadores ----
        q = 10
        self.pub_agentes = self.create_publisher(Agentes, "percecao/agentes", q)
        self.pub_det = self.create_publisher(Detection2DArray, "percecao/deteccoes", q)
        self.pub_pav = self.create_publisher(Pavimento, "percecao/pavimento", q)
        self.pub_seg = self.create_publisher(EstadoSeguranca, "percecao/seguranca", q)
        self.pub_grelha = self.create_publisher(OccupancyGrid, "grelha_local", q)

        # ---- subscrições ----
        tipo = CompressedImage if g("comprimida") else Image
        self.create_subscription(tipo, g("image_topic"), self._on_imagem, qos_profile_sensor_data)
        if g("velocidade_topic"):
            self.create_subscription(Float32, g("velocidade_topic"), self._on_velocidade, 10)

        self._vel = None                      # (m/s, instante de chegada)
        self.vel_timeout = float(g("velocidade_timeout_s"))

        # ---- thread de processamento (sempre a imagem mais recente) ----
        self._ultima = None
        self._cv = threading.Condition()
        self._parar = False
        self._n_rec = self._n_proc = 0
        self._t_stat = time.time()
        self._thread = threading.Thread(target=self._ciclo, daemon=True)
        self._thread.start()
        self.get_logger().info(f"perceção pronta — a ouvir {g('image_topic')}")

    # ------------------------------------------------------------------
    def _on_imagem(self, msg):
        with self._cv:
            self._ultima = msg            # substitui a anterior se ainda não foi tratada
            self._n_rec += 1
            self._cv.notify()

    def _on_velocidade(self, msg):
        self._vel = (float(msg.data), time.monotonic())

    def _descodificar(self, msg):
        import cv2
        if isinstance(msg, CompressedImage):
            return cv2.imdecode(np.frombuffer(bytes(msg.data), np.uint8), cv2.IMREAD_COLOR)
        buf = np.frombuffer(bytes(msg.data), np.uint8)
        if msg.encoding in ("bgr8", "rgb8"):
            img = buf.reshape(msg.height, msg.step // 3, 3)[:, :msg.width]
            return img[:, :, ::-1].copy() if msg.encoding == "rgb8" else img.copy()
        if msg.encoding == "mono8":
            return cv2.cvtColor(buf.reshape(msg.height, msg.step)[:, :msg.width], cv2.COLOR_GRAY2BGR)
        if msg.encoding in ("yuv422", "yuv422_yuy2", "yuyv"):
            yuv = buf.reshape(msg.height, msg.width, 2)
            return cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_YUYV)
        self.get_logger().warn(f"encoding não suportado: {msg.encoding}", throttle_duration_sec=5)
        return None

    def _ciclo(self):
        while rclpy.ok() and not self._parar:
            with self._cv:
                while self._ultima is None and not self._parar:
                    self._cv.wait(timeout=0.5)
                msg, self._ultima = self._ultima, None
            if msg is None:
                continue
            try:
                self._processar(msg)
            except Exception as e:                       # nunca deixa o nó morrer
                self.get_logger().error(f"erro a processar a imagem: {e!r}",
                                        throttle_duration_sec=2)

    def _processar(self, msg):
        frame = self._descodificar(msg)
        if frame is None:
            return
        st = msg.header.stamp
        t = st.sec + st.nanosec * 1e-9 or self.get_clock().now().nanoseconds * 1e-9
        # a velocidade verdadeira só vale enquanto chegar; depois, a estimada pela câmara
        v = self._vel
        fresca = v is not None and time.monotonic() - v[1] <= self.vel_timeout
        self.pipe.velocidade(v[0] if fresca else None)
        res = self.pipe.processar(frame, t)
        h = msg.header
        if not h.frame_id:
            h.frame_id = self.frame_imagem

        C = self.conv
        ag = C.agentes(res, h, self.lado_carro)
        self.pub_agentes.publish(ag)
        self.pub_det.publish(C.deteccoes(ag))
        self.pub_pav.publish(C.pavimento(res, h, self.lado_carro))
        self.pub_seg.publish(C.seguranca(res, h))
        if self.grelha_on:
            gr = self.grelha.construir(res, self._pose_camara(), self.par_grelha)
            # cabeçalho PRÓPRIO: mesmo instante da imagem, outro referencial (não mexer no h,
            # que é o das outras mensagens)
            self.pub_grelha.publish(gr.para_msg(Header(stamp=h.stamp, frame_id=self.frame_grelha)))

        self._n_proc += 1
        agora = time.time()
        if agora - self._t_stat >= 10.0:
            dt = agora - self._t_stat
            self.get_logger().info(
                f"{self._n_proc / dt:.1f} fps processadas de {self._n_rec / dt:.1f} recebidas | "
                f"{len(ag.agentes)} agentes | seguranca: {res.get('seg', {}).get('estado_dist')}")
            self._n_rec = self._n_proc = 0
            self._t_stat = agora

    def _pose_camara(self):
        """(x, y, yaw) do corpo da câmara no base_link, do /tf_static (URDF). Sem TF
        (p. ex. um bag sem /tf_static) usa a pose por omissão do parâmetro."""
        from rclpy.time import Time
        from tf2_ros import TransformException
        try:
            tf = self.tf_buffer.lookup_transform(self.frame_grelha, self.frame_corpo, Time())
        except TransformException as e:
            self.get_logger().warn(f"sem TF {self.frame_grelha} <- {self.frame_corpo} ({e}); "
                                   "a usar a pose por omissão", throttle_duration_sec=10.0)
            return self.pose_omissao
        q = tf.transform.rotation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        return tf.transform.translation.x, tf.transform.translation.y, yaw

    def destroy_node(self):
        self._parar = True
        with self._cv:
            self._cv.notify_all()
        self._thread.join(timeout=2.0)
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    no = NoPercecao()
    try:
        rclpy.spin(no)
    except KeyboardInterrupt:
        pass
    finally:
        no.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
