#!/usr/bin/env python3
"""
Nó 'sensores' — vê se todos os sensores estão a enviar dados, antes e durante a gravação.

PARÂMETROS
  esperados   nomes separados por vírgulas (SENSORES no .env): camara,gnss,can,encoder,lidar,percecao
  grupo       namespace da perceção (g06)
  arranque_s  tempo dado aos contentores para subirem antes de avisar

PUBLICA
  sensores/estado   std_msgs/String   linha com o estado de todos, a cada 5 s
  sensores/aviso    std_msgs/String   só quando um sensor falha ou volta

As mensagens não são descodificadas (subscrição em bruto): basta saber que chegaram.
"""
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rosidl_runtime_py.utilities import get_message
from std_msgs.msg import String

from va_g06.sensores import Vigia, escolher


class NoSensores(Node):
    def __init__(self):
        super().__init__("sensores")
        esperados = self.declare_parameter("esperados", "camara,gnss,can,encoder,lidar,percecao").value
        grupo = self.declare_parameter("grupo", "g06").value
        self.arranque = float(self.declare_parameter("arranque_s", 20.0).value)
        self.vigia = Vigia(escolher(esperados, grupo), time.monotonic())
        self.por_ligar = set(self.vigia.topicos)
        self.pub_estado = self.create_publisher(String, "sensores/estado", 10)
        self.pub_aviso = self.create_publisher(String, "sensores/aviso", 10)
        self.create_timer(1.0, self._ver)
        self.create_timer(5.0, self._resumo)
        self.get_logger().info(f"a vigiar: {', '.join(self.vigia.sensores)}")

    def _ligar(self):
        """Subscreve cada tópico quando ele aparece, com o tipo que ele anuncia."""
        for nome, tipos in self.get_topic_names_and_types():
            if nome not in self.por_ligar:
                continue
            self.por_ligar.discard(nome)
            try:
                tipo = get_message(tipos[0])
            except (AttributeError, ModuleNotFoundError, ValueError) as e:
                self.get_logger().error(f"{nome}: tipo {tipos[0]} desconhecido nesta imagem ({e})")
                continue
            self.create_subscription(tipo, nome, lambda _, n=nome: self.vigia.chegou(n, time.monotonic()),
                                     qos_profile_sensor_data, raw=True)

    def _ver(self):
        if self.por_ligar:
            self._ligar()
        for grave, texto in self.vigia.mudancas(time.monotonic(), self.arranque):
            if grave:
                self.get_logger().error(texto)
            else:
                self.get_logger().info(texto)
            self.pub_aviso.publish(String(data=texto))

    def _resumo(self):
        t = time.monotonic()
        if t - self.vigia.t0 < self.arranque:
            return
        bem, texto = self.vigia.resumo(t)
        self.pub_estado.publish(String(data=texto))
        if bem:
            self.get_logger().info(texto)
        else:
            self.get_logger().warning(texto)


def main():
    rclpy.init()
    no = NoSensores()
    try:
        rclpy.spin(no)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        no.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
