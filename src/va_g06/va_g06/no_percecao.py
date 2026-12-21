#!/usr/bin/env python3
"""
Nó 'percecao' — a perceção da câmara traseira, AO VIVO, em ROS 2.

SUBSCREVE
  <image_topic>  (sensor_msgs/CompressedImage ou sensor_msgs/Image)
                 por omissão /atlascar2/camera_tras/image_raw/compressed (o driver usb_cam)
  Parte 2 (todos OPCIONAIS: sem eles, ou parados há mais de nav_timeout_s, usa-se o que a
  própria câmara estima; "" no parâmetro desliga a subscrição):
  <odom_topic>   nav_msgs/Odometry   /localizacao/eskf3d/odom (G7, ESKF 3D): velocidade do
                 carro (twist.linear.x, <0 = marcha-atrás) e rumo -> regra dos 2 s, objetos
                 parados/em movimento, TTC, estacionamento e manobras
  <gnss_topic>   sensor_msgs/NavSatFix /localizacao/eskf3d (G7): posição -> percurso e rota
  <direcao_topic> ackermann_msgs/AckermannDriveStamped /can/steering_angle (G7, CAN): ângulo
                 das rodas -> as guias de estacionamento curvam com o volante
  <velocidade_topic> std_msgs/Float32 (m/s): velocidade vinda de outro sensor qualquer
  <marcha_atras_topic> std_msgs/Bool, <pisca_topic> std_msgs/String (esquerda|direita|"")
  <lidar_objetos_topic> std_msgs/String /g04/classificacao (G04, JSON): peões e veículos do
                 LiDAR -> distância e TTC medidos, objetos que a câmara não vê
  <lidar_nuvem_topic> sensor_msgs/PointCloud2 /g04/obstaculos (G04): obstáculos -> estacionamento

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
  estacionamento       va_percecao_msgs/Estacionamento  marcha-atrás: setores, distância ao toque,
                                                       bip, trajeto previsto pelo volante
  manobras             va_percecao_msgs/Manobras        candidatas de mudança de faixa (Frenet)
  (todos estes, exceto a grelha, em percecao/...)
  trajetoria           nav_msgs/Path                    a candidata escolhida (base_link)
  candidatas           visualization_msgs/MarkerArray   as candidatas (só se alguém subscrever)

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
from nav_msgs.msg import Odometry, Path
from sensor_msgs.msg import CompressedImage, Image, NavSatFix, PointCloud2
from std_msgs.msg import Bool, Float32, Header, String
from va_percecao_msgs.msg import Agentes, Estacionamento, EstadoSeguranca, Manobras, Pavimento
from vision_msgs.msg import Detection2DArray
from visualization_msgs.msg import MarkerArray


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
        # --- parte 2: G7 (localização), G04 (LiDAR) e o carro ---
        P("odom_topic", "/localizacao/eskf3d/odom")
        P("gnss_topic", "/localizacao/eskf3d")
        P("direcao_topic", "/can/steering_angle")
        P("marcha_atras_topic", "/atlascar2/marcha_atras")
        P("pisca_topic", "/atlascar2/pisca")
        P("lidar_objetos_topic", "/g04/classificacao")
        P("lidar_nuvem_topic", "/g04/obstaculos")
        P("nav_timeout_s", 1.0)               # pose, volante, marcha-atrás e pisca
        P("lidar_z", [0.15, 2.2])             # m acima do chão: pontos da nuvem que contam
        P("lidar_max_pontos", 3000)
        P("estacionamento", True)
        P("estacionamento_params", "{}")      # JSON, ex. '{"x_para_choques": -1.70}'
        P("manobras", True)
        P("manobras_params", "{}")
        P("lidar_params", "{}")
        P("rota", "")                         # CSV lat,lon da rota global (G7); "" = sem rota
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
        # pose da câmara no carro (x, y, z ao chão, roll, pitch, yaw), do .env (CAM_X ... CAM_YAW)
        P("camara", [-0.5, 0.0, 1.45, 0.0, 0.0, math.pi])
        P("lidar_pose", [0.0])                # x, y, z, roll, pitch, yaw do Velodyne (VELO_*)
        P("corrigir_relogio", True)           # carimbo da câmara errado (percecao/sincronizacao.py)
        P("ins_topicos", "/novatel/oem7")     # G7: INS/GNSS direto, se faltar o ESKF ("" desliga)
        g = lambda n: self.get_parameter(n).value

        pasta = g("pasta_projeto")
        _importar_percecao(pasta)
        from percecao.pipeline import Config, Pipeline
        from va_g06 import conversao, grelha
        self.conv, self.grelha = conversao, grelha

        def no_projeto(p):
            return p if (not p or os.path.isabs(p) or os.path.exists(p)) else os.path.join(pasta, p)

        linhas_params = json.loads(g("linhas_params"))
        from percecao.montagem import do_ambiente, estacionamento_params
        from percecao.localizacao import NavegacaoINS
        from percecao.sincronizacao import RelogioCamara
        cam = list(g("camara"))
        linhas_params = dict(do_ambiente(cam, float(g("altura_camara")), float(g("inclinacao_camara"))),
                             **linhas_params)
        if bool(g("horizonte_auto")):
            linhas_params.pop("inclinacao", None)
        estac_params = json.loads(g("estacionamento_params"))
        if len(g("lidar_pose")) == 6:
            lp = list(g("lidar_pose"))
            estac_params = dict(estacionamento_params(dict(xyz=lp[:3], rpy=lp[3:])), **estac_params)
        self.relogio = RelogioCamara() if bool(g("corrigir_relogio")) else None
        self.ins = NavegacaoINS()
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
        self.get_logger().info(f"a carregar os modelos ({g('modelo')}, imgsz {g('imgsz')})...")
        self.pipe = Pipeline(Config(
            modelo=no_projeto(g("modelo")), imgsz=int(g("imgsz")), conf=float(g("conf")),
            dispositivo=g("dispositivo") or None,
            linhas=bool(g("linhas")), linhas_params=linhas_params,
            sinais_det=no_projeto(g("sinais_det")), sinais_cls=no_projeto(g("sinais_cls")),
            sinais_pt=no_projeto(g("sinais_pt")),
            limiar_risco=self.limiar, seguranca_params=seg_params,
            ego_visual=bool(g("velocidade_visual")),
            camara_xy=(float(cam[0]), float(cam[1])),
            estacionamento=bool(g("estacionamento")),
            estacionamento_params=estac_params,
            manobras=bool(g("manobras")), manobras_params=json.loads(g("manobras_params")),
            lidar_params=json.loads(g("lidar_params")), rota=no_projeto(g("rota"))),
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
        self.pub_estac = self.create_publisher(Estacionamento, "percecao/estacionamento", q)
        self.pub_man = self.create_publisher(Manobras, "percecao/manobras", q)
        self.pub_traj = self.create_publisher(Path, "trajetoria", q)
        self.pub_cand = self.create_publisher(MarkerArray, "candidatas", q)

        # ---- subscrições ----
        tipo = CompressedImage if g("comprimida") else Image
        self.create_subscription(tipo, g("image_topic"), self._on_imagem, qos_profile_sensor_data)
        # o mais recente de cada entrada externa: (valor, instante de chegada)
        self._ext = {}
        self._lidar_obj = self._lidar_nuvem = None      # (t, dados) ainda por entregar
        self.vel_timeout = float(g("velocidade_timeout_s"))
        self.nav_timeout = float(g("nav_timeout_s"))
        self.lidar_z = tuple(float(v) for v in g("lidar_z"))
        self.lidar_max = int(g("lidar_max_pontos"))
        guardar = lambda chave, f: (lambda m: self._ext.__setitem__(chave, (f(m), time.monotonic())))
        entradas = (
            ("velocidade_topic", Float32, guardar("vel", lambda m: float(m.data))),
            ("odom_topic", Odometry, guardar("odom", self._de_odometria)),
            ("gnss_topic", NavSatFix, guardar("gnss", self._de_navsatfix)),
            ("direcao_topic", None, None),          # tipo do CAN do G7: importado só se pedido
            ("marcha_atras_topic", Bool, guardar("marcha", lambda m: bool(m.data))),
            ("pisca_topic", String, guardar("pisca", lambda m: m.data.strip().lower() or None)),
            ("lidar_objetos_topic", String, self._on_lidar_objetos),
            ("lidar_nuvem_topic", PointCloud2, self._on_lidar_nuvem),
        )
        for par, tipo_msg, cb in entradas:
            topico = g(par)
            if not topico:
                continue
            # "best effort" aceita os dois tipos de publicador (o CAN do G7 publica best effort)
            qos = qos_profile_sensor_data if tipo_msg in (None, PointCloud2) else 10
            if par == "direcao_topic":
                try:
                    from ackermann_msgs.msg import AckermannDriveStamped
                except ImportError:
                    self.get_logger().warn("ackermann_msgs não instalado: sem o ângulo do volante")
                    continue
                tipo_msg = AckermannDriveStamped
                cb = guardar("direcao", lambda m: float(m.drive.steering_angle))
            self.create_subscription(tipo_msg, topico, cb, qos)

        self._subscrever_ins(g("ins_topicos").rstrip("/"))

        # ---- thread de processamento (sempre a imagem mais recente) ----
        self._ultima = None
        self._t_imagem = 0.0
        self._cv = threading.Condition()
        self._parar = False
        self._n_rec = self._n_proc = 0
        self._t_stat = time.time()
        self._thread = threading.Thread(target=self._ciclo, daemon=True)
        self._thread.start()
        self.get_logger().info(f"perceção pronta — a ouvir {g('image_topic')}")

    # ------------------------------------------------------------------
    def _on_imagem(self, msg):
        agora = self.get_clock().now().nanoseconds * 1e-9
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        t = agora if t <= 0 else self.relogio.camara(agora, t) if self.relogio else t
        with self._cv:
            self._t_imagem = t
            self._ultima = msg            # substitui a anterior se ainda não foi tratada
            self._n_rec += 1
            self._cv.notify()

    @staticmethod
    def _de_odometria(m):
        """(velocidade longitudinal com sinal, rumo ENU) do ESKF 3D do G7."""
        q = m.pose.pose.orientation
        rumo = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        return float(m.twist.twist.linear.x), rumo

    def _subscrever_ins(self, base):
        """INS/GNSS diretos do recetor do G7: só se usam quando o ESKF não publica (ele precisa
        do encoder da roda; sem ele nunca dá saída)."""
        if not base:
            return
        try:
            from novatel_oem7_msgs.msg import BESTVEL, INSPVA, INSPVAX
        except ImportError:
            self.get_logger().warn("novatel_oem7_msgs não instalado: sem o INS direto do G7")
            return
        from percecao.fontes import entregar_ins

        def cb(topico):
            def f(m):
                entregar_ins(self.ins, topico, time.monotonic(), m)
            return f
        for nome, tipo in (("inspva", INSPVA), ("inspvax", INSPVAX), ("bestvel", BESTVEL),
                           ("fix", NavSatFix)):
            self.create_subscription(tipo, f"{base}/{nome}", cb(f"{base}/{nome}"), qos_profile_sensor_data)

    @staticmethod
    def _de_navsatfix(m):
        if m.status.status < 0 or not (math.isfinite(m.latitude) and math.isfinite(m.longitude)):
            return None
        return float(m.latitude), float(m.longitude)

    def _fresco(self, chave, limite):
        v = self._ext.get(chave)
        return v[0] if v is not None and time.monotonic() - v[1] <= limite else None

    def _on_lidar_objetos(self, msg):
        from percecao.fusao_lidar import ler_objetos_g04
        try:
            info = json.loads(msg.data)
        except ValueError:
            return
        st = info.get("stamp") or {}
        t = st.get("sec", 0) + st.get("nanosec", 0) * 1e-9
        if t and self.relogio:
            self.relogio.lidar(self.get_clock().now().nanoseconds * 1e-9, t)
        # só se guarda aqui (thread do executor); entra no Pipeline no thread do processamento
        self._lidar_obj = (t or self.get_clock().now().nanoseconds * 1e-9, ler_objetos_g04(info))

    def _on_lidar_nuvem(self, msg):
        from sensor_msgs_py import point_cloud2
        xyz = point_cloud2.read_points_numpy(msg, field_names=("x", "y", "z"), skip_nans=True)
        z0, z1 = self.lidar_z
        xyz = xyz[(xyz[:, 2] >= z0) & (xyz[:, 2] <= z1)]
        if len(xyz) > self.lidar_max:
            xyz = xyz[np.random.default_rng(0).choice(len(xyz), self.lidar_max, replace=False)]
        st = msg.header.stamp
        self._lidar_nuvem = (st.sec + st.nanosec * 1e-9, xyz)

    def _entradas_externas(self):
        """Passa ao Pipeline o que chegou dos outros grupos (só o que ainda é recente).
        Corre no thread do processamento: o Pipeline nunca é mexido por dois threads."""
        obj, self._lidar_obj = self._lidar_obj, None
        nuv, self._lidar_nuvem = self._lidar_nuvem, None
        if obj is not None:
            self.pipe.lidar(obj[0], objetos=obj[1])
        if nuv is not None:
            self.pipe.lidar(nuv[0], nuvem=nuv[1])
        odom = self._fresco("odom", self.vel_timeout)
        v = odom[0] if odom is not None else self._fresco("vel", self.vel_timeout)
        v_ins, pose_ins = self.ins.estado(time.monotonic())
        v = v_ins if v is None else v
        self.pipe.velocidade(v)
        gnss = self._fresco("gnss", self.nav_timeout)
        rumo = odom[1] if odom is not None else None
        self.pipe.navegacao(pose=pose_ins if gnss is None else (gnss[0], gnss[1], rumo),
                            direcao=self._fresco("direcao", self.nav_timeout),
                            marcha_atras=self._fresco("marcha", 2.0 * self.nav_timeout),
                            pisca=self._fresco("pisca", 2.0 * self.nav_timeout))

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
                t = self._t_imagem
            if msg is None:
                continue
            try:
                self._processar(msg, t)
            except Exception as e:                       # nunca deixa o nó morrer
                self.get_logger().error(f"erro a processar a imagem: {e!r}",
                                        throttle_duration_sec=2)

    def _processar(self, msg, t):
        frame = self._descodificar(msg)
        if frame is None:
            return
        # a velocidade verdadeira só vale enquanto chegar; depois, a estimada pela câmara
        self._entradas_externas()
        res = self.pipe.processar(frame, t)
        h = msg.header
        if not h.frame_id:
            h.frame_id = self.frame_imagem

        C = self.conv
        # parte 2 primeiro: o visualizador junta-as às outras pelo carimbo de tempo
        h_base = Header(stamp=h.stamp, frame_id=self.frame_grelha)
        self.pub_estac.publish(C.estacionamento(res, h_base))
        man, caminho = C.manobras(res, h_base)
        self.pub_man.publish(man)
        if man.ativo:
            self.pub_traj.publish(caminho)
        if self.pub_cand.get_subscription_count():
            self.pub_cand.publish(C.marcadores_candidatas(man))
        ag = C.agentes(res, h, self.lado_carro)
        self.pub_agentes.publish(ag)
        self.pub_det.publish(C.deteccoes(ag))
        self.pub_pav.publish(C.pavimento(res, h, self.lado_carro))
        self.pub_seg.publish(C.seguranca(res, h))
        if self.grelha_on:
            gr = self.grelha.construir(res, par=self.par_grelha)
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
