"""Nó do grupo 07: ESKF 3D em TEMPO REAL (o mesmo filtro do Interpretação_dados.py, em va_g07/eskf3d.py).

Subscreve (nomes nos parâmetros topico_*)
  /novatel/oem7/rawimusx   novatel_oem7_msgs/RAWIMUSX           IMU em bruto (200 Hz): previsão
  /novatel/oem7/fix        sensor_msgs/NavSatFix                 posição GNSS: correção
  /novatel/oem7/bestvel    novatel_oem7_msgs/BESTVEL             velocidade GNSS: correção
  /novatel/oem7/inspva     novatel_oem7_msgs/INSPVA              rumo do INS: só para iniciar o filtro
  /novatel/oem7/inspvax    novatel_oem7_msgs/INSPVAX             σ do rumo do INS: só para iniciar o filtro
  /encoder/posicao         std_msgs/Int64                        contagem do encoder (odómetro): correção
  /can/steering_angle      ackermann_msgs/AckermannDriveStamped  ângulo das rodas (CAN): correção
  /tf_static               tf2_msgs/TFMessage                    posição do IMU no carro (base_link -> imu_link)
Publica
  /localizacao/eskf3d       sensor_msgs/NavSatFix  posição do base_link + σ (o mesmo tópico e formato do
                                                   _eskf3d.mcap do offline: o mesmo layout do Foxglove serve)
  /localizacao/eskf3d/odom  nav_msgs/Odometry      posição no referencial local ENU (origem no 1.º fix), atitude
                                                   (roll/pitch/yaw) e velocidade no corpo
  /tf                       frame_local -> base_link (parâmetro publicar_tf; acrescentado na integração com o
                                                   G6: no projeto conjunto frame_local = map, a TF do guia da parte 2)
O header.stamp de cada estimativa é o instante da medição do odómetro que a deu (relógio dos sensores).

As mensagens são ordenadas pelo header.stamp e processadas com `atraso` s de espera (as que chegam ainda mais
tarde são ignoradas e contadas). O filtro só arranca com o INS alinhado (rumo com σ < 2º) e um /fix válido.
"""
import math

import numpy as np
import rclpy
from ackermann_msgs.msg import AckermannDriveStamped
from nav_msgs.msg import Odometry
from novatel_oem7_msgs.msg import BESTVEL, INSPVA, INSPVAX, RAWIMUSX
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import NavSatFix, NavSatStatus
from geometry_msgs.msg import TransformStamped
from std_msgs.msg import Int64
from tf2_msgs.msg import TFMessage
from tf2_ros import TransformBroadcaster

from .eskf3d import (LocalizadorTempoReal, ParametrosCarro, RelogioSensores, quat_de_euler, quat_para_R,
                     tempo_header)

# QoS das entradas: o driver NovAtel e o encoder publicam "reliable"; o CAN (can_direcao.py) "best effort".
# Uma subscrição best effort aceita os dois. Fila grande: a IMU chega a 200 Hz e o Python pode atrasar-se um pouco.
QOS_SENSOR = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=500, reliability=ReliabilityPolicy.BEST_EFFORT)
QOS_FIAVEL = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=500, reliability=ReliabilityPolicy.RELIABLE)
QOS_TF_STATIC = QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=10, reliability=ReliabilityPolicy.RELIABLE,
                           durability=DurabilityPolicy.TRANSIENT_LOCAL)

# (parâmetro, tópico por omissão, tipo ROS, tipo no LocalizadorTempoReal, QoS)
ENTRADAS = (
    ('topico_imu', '/novatel/oem7/rawimusx', RAWIMUSX, 'imu', QOS_FIAVEL),
    ('topico_fix', '/novatel/oem7/fix', NavSatFix, 'fix', QOS_FIAVEL),
    ('topico_vel', '/novatel/oem7/bestvel', BESTVEL, 'vel', QOS_FIAVEL),
    ('topico_ins', '/novatel/oem7/inspva', INSPVA, 'ins', QOS_FIAVEL),
    ('topico_insx', '/novatel/oem7/inspvax', INSPVAX, 'insx', QOS_FIAVEL),
    ('topico_encoder', '/encoder/posicao', Int64, 'odo', QOS_FIAVEL),
    ('topico_direcao', '/can/steering_angle', AckermannDriveStamped, 'can', QOS_SENSOR),
    ('topico_tf_static', '/tf_static', TFMessage, 'tf', QOS_TF_STATIC),
)


def para_stamp(t, msg_stamp):
    ns = int(round(t * 1e9))
    msg_stamp.sec, msg_stamp.nanosec = ns // 10 ** 9, ns % 10 ** 9


class NoESKF3D(Node):

    def __init__(self):
        super().__init__('eskf3d')
        self.declare_parameter('atraso', 0.1)                       # s de espera pelas mensagens atrasadas
        self.declare_parameter('topico_saida', '/localizacao/eskf3d')
        self.declare_parameter('topico_odom', '/localizacao/eskf3d/odom')   # '' = não publica
        self.declare_parameter('frame_id', 'base_link')
        self.declare_parameter('frame_local', 'enu_local')          # referencial do Odometry (origem no 1.º fix)
        self.declare_parameter('publicar_tf', False)                # TF frame_local -> frame_id (no plano, z = 0)
        for nome, omissao, *_ in ENTRADAS:
            self.declare_parameter(nome, omissao)
        # adaptação ao carro (por omissão, os valores do Interpretação_dados.py)
        c = ParametrosCarro()
        self.declare_parameter('wheel_base', c.wheel_base)
        self.declare_parameter('pos_imu', list(c.pos_imu))          # substituído pelo /tf_static, se houver
        self.declare_parameter('enc_m_por_contagem', c.enc_m_por_contagem)
        self.declare_parameter('enc_vel_max', c.enc_vel_max)
        self.declare_parameter('y_encoder', c.y_encoder)
        self.declare_parameter('relacao_direcao', c.relacao_direcao)
        self.declare_parameter('sigma_max_fix', c.sigma_max_fix)
        self.declare_parameter('sigma_rumo_ins_max_graus', math.degrees(c.sigma_rumo_ins_max))
        gp = lambda n: self.get_parameter(n).value  # noqa: E731
        c.wheel_base = float(gp('wheel_base'))
        c.pos_imu = tuple(float(x) for x in gp('pos_imu'))
        c.enc_m_por_contagem = float(gp('enc_m_por_contagem'))
        c.enc_vel_max = float(gp('enc_vel_max'))
        c.y_encoder = float(gp('y_encoder'))
        c.relacao_direcao = float(gp('relacao_direcao'))
        c.sigma_max_fix = float(gp('sigma_max_fix'))
        c.sigma_rumo_ins_max = math.radians(float(gp('sigma_rumo_ins_max_graus')))

        self.frame_id, self.frame_local = gp('frame_id'), gp('frame_local')
        self.loc = LocalizadorTempoReal(c, float(gp('atraso')), frame_base=self.frame_id)
        self.relogio = RelogioSensores()
        self.pub_fix = self.create_publisher(NavSatFix, gp('topico_saida'), 50)
        self.pub_odom = self.create_publisher(Odometry, gp('topico_odom'), 50) if gp('topico_odom') else None
        self.tf_pub = TransformBroadcaster(self) if gp('publicar_tf') else None
        for nome, _, tipo_ros, tipo, qos in ENTRADAS:
            self.create_subscription(tipo_ros, gp(nome), self._callback(tipo), qos)
        self._estado = None
        self._n_saidas_ant = 0
        self.create_timer(5.0, self._relatorio)
        self.get_logger().info(f'ESKF 3D em tempo real: publica {gp("topico_saida")}; atraso {gp("atraso")} s')

    def _callback(self, tipo):
        def cb(msg):
            chegada = self.get_clock().now().nanoseconds * 1e-9
            t_sem_header = None
            if tipo == 'imu':                       # relógio dos sensores (para o encoder, que não tem header)
                t = tempo_header(msg)
                if t is not None:
                    self.relogio.referencia(t, chegada)
            elif tipo == 'odo':
                t_sem_header = self.relogio.converter(chegada)
            for s in self.loc.mensagem(tipo, msg, t_sem_header):
                self._publicar(s)
            if self.loc.estado != self._estado:
                self._estado = self.loc.estado
                extra = ''
                if self.loc.origem is not None:
                    extra = ' (origem do referencial local: lat %.7f, lon %.7f)' % self.loc.origem[:2]
                self.get_logger().info(f'ESKF 3D: {self._estado}{extra}')
        return cb

    def _publicar(self, s):
        m = NavSatFix()
        para_stamp(s.t, m.header.stamp)
        m.header.frame_id = self.frame_id
        m.status.status = NavSatStatus.STATUS_FIX
        m.latitude, m.longitude = float(s.lat), float(s.lon)
        m.altitude = 0.0                                # só 2D, como o _eskf3d.mcap do offline
        m.position_covariance = [float(s.sig_e) ** 2, 0.0, 0.0, 0.0, float(s.sig_n) ** 2, 0.0, 0.0, 0.0, 1e6]
        m.position_covariance_type = NavSatFix.COVARIANCE_TYPE_DIAGONAL_KNOWN
        self.pub_fix.publish(m)
        if self.pub_odom is None:
            return
        o = Odometry()
        o.header.stamp = m.header.stamp
        o.header.frame_id = self.frame_local
        o.child_frame_id = self.frame_id
        o.pose.pose.position.x, o.pose.pose.position.y, o.pose.pose.position.z = float(s.e), float(s.n), float(s.u)
        q = quat_de_euler(s.roll, s.pitch, s.yaw)       # [w, x, y, z]
        o.pose.pose.orientation.w, o.pose.pose.orientation.x = float(q[0]), float(q[1])
        o.pose.pose.orientation.y, o.pose.pose.orientation.z = float(q[2]), float(q[3])
        cov = [0.0] * 36
        cov[0], cov[7] = float(s.sig_e) ** 2, float(s.sig_n) ** 2
        o.pose.covariance = cov
        vb = quat_para_R(q).T @ np.asarray(s.v_nav)    # velocidade no corpo (frente, esquerda, cima)
        o.twist.twist.linear.x, o.twist.twist.linear.y, o.twist.twist.linear.z = (float(x) for x in vb)
        self.pub_odom.publish(o)
        if self.tf_pub is not None:
            # TF para o RViz/Foxglove e para quem precise da pose (p. ex. a rota em base_link): no plano
            # (z = 0) e só com o rumo, para o carro não "flutuar" com a deriva da altitude
            tf = TransformStamped()
            tf.header.stamp, tf.header.frame_id, tf.child_frame_id = m.header.stamp, self.frame_local, self.frame_id
            tf.transform.translation.x, tf.transform.translation.y = float(s.e), float(s.n)
            tf.transform.rotation.z, tf.transform.rotation.w = math.sin(s.yaw / 2.0), math.cos(s.yaw / 2.0)
            self.tf_pub.sendTransform(tf)

    def _relatorio(self):
        n = self.loc.contagens['saidas']
        f = self.loc.filtro
        if f is None:
            self.get_logger().info(f'ESKF 3D: {self.loc.estado}')
            return
        sig = math.sqrt(max(f.P[0, 0], 0.0) + max(f.P[1, 1], 0.0))
        self.get_logger().info(
            f'ESKF 3D: {(n - self._n_saidas_ant) / 5.0:.0f} estimativas/s | σ {sig * 100:.0f} cm | '
            f'escala do odómetro {f.k:.4f} | atrasadas (ignoradas) {self.loc.contagens["tardias"]} | '
            f'GNSS rejeitado {self.loc.contagens["fix_rejeitados"]}')
        self._n_saidas_ant = n


def main(args=None):
    rclpy.init(args=args)
    no = NoESKF3D()
    try:
        rclpy.spin(no)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        no.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
