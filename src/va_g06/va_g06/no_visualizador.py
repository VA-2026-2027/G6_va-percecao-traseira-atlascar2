#!/usr/bin/env python3
"""
Nó 'visualizador' — a REPRESENTAÇÃO VISUAL da perceção, separada do processamento.

Não deteta nada: só usa o que o nó 'percecao' publica (e a imagem da câmara, para
desenhar por cima). Assim a perceção pode ser usada por outros sem o desenho, e o
desenho pode correr noutra máquina.

SUBSCREVE
  <image_topic>          sensor_msgs/CompressedImage (ou Image)   a câmara
  percecao/agentes       va_percecao_msgs/Agentes
  percecao/pavimento     va_percecao_msgs/Pavimento
  percecao/seguranca     va_percecao_msgs/EstadoSeguranca
  percecao/estacionamento, percecao/manobras   (parte 2; opcionais)
  <gnss_topic>, <odom_topic>   posição e rumo do G7 -> minimapa do percurso

PUBLICA (no namespace do grupo, por omissão /g06/...)
  visualizacao/imagem_anotada/compressed  sensor_msgs/CompressedImage
        a imagem com o painel, as caixas, as linhas, a faixa do carro e a vista de cima
        (o mesmo desenho da aplicação off-line, percecao/desenho.py)
  visualizacao/marcadores                 visualization_msgs/MarkerArray
        os agentes no chão em 3D (camera_tras_link), para o rviz/Foxglove

Ao terminar (Ctrl+C), se houve GNSS e pasta_mapa não for "", grava o mapa da volta (HTML com
o percurso e os avisos, e PNG) em <pasta_mapa>/mapa_<data>_<hora>/.

As quatro mensagens de uma imagem têm o MESMO carimbo de tempo (a perceção copia o da
imagem): o nó junta-as por esse carimbo e desenha quando tem as quatro.
"""
import math
import os
import sys
import time
from collections import OrderedDict

import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage, Image, NavSatFix
from va_percecao_msgs.msg import Agentes, Estacionamento, EstadoSeguranca, Manobras, Pavimento
from visualization_msgs.msg import MarkerArray


def _importar_percecao(pasta):
    try:
        import percecao  # noqa: F401
    except ImportError:
        if pasta and os.path.isdir(os.path.join(pasta, "percecao")):
            sys.path.insert(0, pasta)
        else:
            raise


class NoVisualizador(Node):
    def __init__(self):
        super().__init__("visualizador")
        P = self.declare_parameter
        P("image_topic", "/atlascar2/camera_tras/image_raw/compressed")
        P("comprimida", True)
        P("pasta_projeto", os.environ.get("VA_PROJETO", "/ws/projeto"))
        P("altura_camara", 1.45)              # m (marcadores 3D e geometria das linhas)
        P("frame_corpo", "camera_tras_link")  # referencial dos marcadores 3D
        P("limiar_risco", 1.0)                # TTC (s): caixa vermelha se <= isto
        P("camara_traseira", True)
        P("estacionamento", False)            # guias de estacionamento no desenho
        P("jpeg_qualidade", 80)
        P("linhas_params", "{}")              # o mesmo JSON da perceção (horizonte, ...)
        P("camara", [-0.5, 0.0, 1.45, 0.0, 0.0, math.pi])   # a mesma da perceção (.env)
        P("inclinacao_camara", 7.98)          # se o CAM_PITCH for 0 (por medir)
        P("gnss_reserva_topic", "/novatel/oem7/fix")    # minimapa sem o ESKF do G7
        P("gnss_topic", "/localizacao/eskf3d")          # G7: minimapa ("" desliga)
        P("odom_topic", "/localizacao/eskf3d/odom")
        P("pasta_mapa", "")                   # mapa da volta ao terminar ("" = não grava)
        g = lambda n: self.get_parameter(n).value
        _importar_percecao(g("pasta_projeto"))
        import json
        from percecao import desenho
        from percecao.estabilizar import Estabilizador
        from va_g06 import conversao, reconstrucao
        self.desenho, self.conv, self.rec = desenho, conversao, reconstrucao
        self.memoria_sinais = desenho.MemoriaSinais()
        self.estab = Estabilizador()          # caixas suaves no tempo (só no desenho)
        self._t_ant = None
        self.altura = float(g("altura_camara"))
        self.frame_corpo = g("frame_corpo")
        self.limiar = float(g("limiar_risco"))
        self.traseira = bool(g("camara_traseira"))
        self.estacionamento = bool(g("estacionamento"))
        self.jpeg_q = int(g("jpeg_qualidade"))
        self.linhas_params = json.loads(g("linhas_params"))
        from percecao.montagem import do_ambiente
        cam = list(g("camara"))
        self.linhas_params = dict(do_ambiente(cam, self.altura, float(g("inclinacao_camara"))),
                                  **self.linhas_params)
        self.camara_xy = (float(cam[0]), 0.0)      # origem do chão: o eixo do carro (ver Pipeline)
        self.rot_camara = [float(v) for v in cam[3:6]]
        self.lateral = float(cam[1])
        self._t_eskf = -1e18
        self.pasta_mapa = g("pasta_mapa")
        from percecao.localizacao import Trajeto
        self.trajeto = Trajeto()
        self._rumo = None                     # (rumo ENU, instante) do ESKF do G7
        self._parte2 = {"estac": OrderedDict(), "man": OrderedDict()}

        self.pub_img = self.create_publisher(CompressedImage,
                                             "visualizacao/imagem_anotada/compressed", 10)
        self.pub_mk = self.create_publisher(MarkerArray, "visualizacao/marcadores", 10)

        self._pend = OrderedDict()            # carimbo -> {img, ag, pav, seg}
        tipo = CompressedImage if g("comprimida") else Image
        self.create_subscription(tipo, g("image_topic"), lambda m: self._junta(m, "img"),
                                 qos_profile_sensor_data)
        self.create_subscription(Agentes, "percecao/agentes", self._on_agentes, 10)
        self.create_subscription(Pavimento, "percecao/pavimento", lambda m: self._junta(m, "pav"), 10)
        self.create_subscription(EstadoSeguranca, "percecao/seguranca", self._on_seg, 10)
        self.create_subscription(Estacionamento, "percecao/estacionamento",
                                 lambda m: self._guarda(m, "estac"), 10)
        self.create_subscription(Manobras, "percecao/manobras", lambda m: self._guarda(m, "man"), 10)
        if g("gnss_topic"):
            self.create_subscription(NavSatFix, g("gnss_topic"), self._on_gnss, 10)
        if g("gnss_reserva_topic"):
            self.create_subscription(NavSatFix, g("gnss_reserva_topic"), self._on_gnss_reserva,
                                     qos_profile_sensor_data)
        if g("odom_topic"):
            self.create_subscription(Odometry, g("odom_topic"), self._on_odom, 10)
        self.get_logger().info("visualizador pronto — a juntar a câmara e a perceção")

    # ------------------------------------------------------------------
    def _on_agentes(self, msg):
        # os marcadores 3D só precisam dos agentes
        self.pub_mk.publish(self.conv.marcadores(msg, self.altura, self.frame_corpo, self.limiar,
                                             rpy=self.rot_camara, lateral=self.lateral))
        self._junta(msg, "ag")

    def _guarda(self, msg, tipo):
        """Estacionamento/manobras: chegam antes das outras (a perceção publica-as primeiro)."""
        st = msg.header.stamp
        cache = self._parte2[tipo]
        cache[(st.sec, st.nanosec)] = msg
        while len(cache) > 60:
            cache.popitem(last=False)

    def _on_odom(self, msg):
        q = msg.pose.pose.orientation
        self._rumo = (math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)),
                      time.monotonic())

    def _on_gnss_reserva(self, msg):
        """A posição do recetor, enquanto o ESKF do G7 não publicar (precisa do encoder)."""
        if time.monotonic() - self._t_eskf > 2.0 and 0 < msg.position_covariance[0] <= 64.0:
            self._percurso(msg)

    def _on_gnss(self, msg):
        self._t_eskf = time.monotonic()
        self._percurso(msg)

    def _percurso(self, msg):
        if msg.status.status < 0 or not math.isfinite(msg.latitude):
            return
        st = msg.header.stamp
        rumo = self._rumo[0] if self._rumo and time.monotonic() - self._rumo[1] < 1.0 else None
        self.trajeto.atualizar(st.sec + st.nanosec * 1e-9, msg.latitude, msg.longitude, rumo)

    def _on_seg(self, msg):
        if self.trajeto.atual is not None:    # os avisos ficam marcados no percurso
            st = msg.header.stamp
            for a in msg.avisos:
                self.trajeto.evento(st.sec + st.nanosec * 1e-9, a.nivel, a.texto)
        self._junta(msg, "seg")

    def _junta(self, msg, tipo):
        st = msg.header.stamp
        k = (st.sec, st.nanosec)
        d = self._pend.setdefault(k, {})
        d[tipo] = msg
        while len(self._pend) > 60:           # imagens que a perceção saltou: esquecem-se
            self._pend.popitem(last=False)
        if len(d) == 4:
            del self._pend[k]
            for velho in [c for c in self._pend if c < k]:   # mais antigos já não chegam
                del self._pend[velho]
            if self.pub_img.get_subscription_count() > 0:
                try:
                    self._desenhar(d)
                except Exception as e:        # nunca deixa o nó morrer
                    self.get_logger().error(f"erro a desenhar: {e!r}", throttle_duration_sec=2)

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
            return cv2.cvtColor(buf.reshape(msg.height, msg.width, 2), cv2.COLOR_YUV2BGR_YUYV)
        return None

    def _desenhar(self, d):
        import cv2
        frame = self._descodificar(d["img"])
        if frame is None:
            return
        res = self.rec.resultados(d["ag"], d["pav"], d["seg"], frame.shape,
                                  self.linhas_params, self.traseira)
        st = d["img"].header.stamp
        t = st.sec + st.nanosec * 1e-9
        k = (st.sec, st.nanosec)
        res["estac"] = self.rec.estacionamento(self._parte2["estac"].pop(k, None))
        res["manobras"] = self.rec.manobras(self._parte2["man"].pop(k, None), self.camara_xy)
        tr = self.trajeto
        res["nav"] = dict(camara_xy=self.camara_xy, atual=tr.atual)
        if tr.atual is not None:
            res["nav"].update(trajeto=tr, n=len(tr._pts), n_ev=len(tr.eventos),
                              comprimento=tr.comprimento())
        if self._t_ant is not None and t < self._t_ant - 1.0:   # bag reiniciado (--loop)
            self.memoria_sinais = self.desenho.MemoriaSinais()
            self.estab = type(self.estab)()
        self._t_ant = t
        res["estab"] = self.estab.atualizar(res)   # números de exibição pequenos incluídos
        res["sinais_vistos"] = self.memoria_sinais.atualizar(frame, res["sinais"], t)
        anot = self.desenho.desenhar(frame, res, ttc_risco=self.limiar,
                                     estacionamento=self.estacionamento)
        ok, enc = cv2.imencode(".jpg", anot, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_q])
        if ok:
            self.pub_img.publish(CompressedImage(header=d["img"].header, format="jpeg",
                                                 data=enc.tobytes()))


    def gravar_mapa(self):
        if not self.pasta_mapa or len(self.trajeto.pontos) < 2:
            return
        from percecao import mapa
        pasta = os.path.join(self.pasta_mapa, time.strftime("mapa_%Y%m%d_%H%M%S"))
        try:
            os.makedirs(pasta, exist_ok=True)
            for f in mapa.exportar(self.trajeto, pasta):
                self.get_logger().info(f"mapa da volta: {f}")
        except Exception as e:
            self.get_logger().error(f"não consegui gravar o mapa da volta: {e!r}")


def main(args=None):
    rclpy.init(args=args)
    no = NoVisualizador()
    try:
        rclpy.spin(no)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        no.gravar_mapa()
        no.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
