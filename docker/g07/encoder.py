#!/usr/bin/env python3
"""Encoder da roda (Arduino ATmega328P Xplained Mini, USB série 115200 baud) -> ROS 2.

O Arduino escreve linhas de texto (~90/s), p. ex.:
    position = 0
    0
    0 0 0 0
    CAN BUS sendMsgBuf ok!
Publica:
    /encoder/raw      std_msgs/String  todas as linhas, tal como vêm (para descodificar depois)
    /encoder/posicao  std_msgs/Int64   o N de "position = N"
O instante de cada mensagem fica no bag (log_time), com o mesmo relógio do GNSS e do CAN.
Porta: a de ENCODER_DEVICE, no .env; vazio (ou se essa não existir) = a porta USB/série que escrever
"position = N", tirando a do recetor NovAtel (ver portas_serie.py). ENCODER_BAUD (115200).
"""
import os
import time

import rclpy
from std_msgs.msg import Int64, String

from portas_serie import POSICAO, abrir, candidatas, ler, portas, procurar


def encontrar(baud, log):
    """Nome da porta do encoder, ou None (e escreve no registo o que viu em cada porta)."""
    dev = os.environ.get('ENCODER_DEVICE', '').strip()
    if dev and os.path.exists(dev):
        return dev
    if dev:
        log.warn(f'ENCODER_DEVICE={dev} não existe; a procurar nas outras portas', throttle_duration_sec=30)
    todas = portas()
    gnss, rede = os.environ.get('OEM7_DEVICE', '').strip(), bool(os.environ.get('OEM7_IP', '').strip())
    cands = candidatas(todas, gnss, rede)
    achada, visto = procurar(cands, baud)
    if achada:
        return achada
    if not todas:
        log.warn('Nenhuma porta USB/série no portátil: ver o cabo do encoder.', throttle_duration_sec=10)
    else:
        linhas = [f'  {n}: {visto.get(n, "não lida: é a do GNSS (ou falta o OEM7_DEVICE no .env)")}'
                  for n, _ in todas]
        log.warn('Encoder não encontrado. Portas:\n' + '\n'.join(linhas), throttle_duration_sec=10)
    return None


def main():
    rclpy.init()
    no = rclpy.create_node('encoder')
    log = no.get_logger()
    pub_raw = no.create_publisher(String, '/encoder/raw', 100)
    pub_pos = no.create_publisher(Int64, '/encoder/posicao', 100)
    baud = int(os.environ.get('ENCODER_BAUD', '115200') or 115200)

    dev = None
    while rclpy.ok() and dev is None:
        dev = encontrar(baud, log)
        if dev is None:
            time.sleep(1)
    if dev is None:                                      # Ctrl+C durante a procura
        return
    fd = abrir(dev, baud)
    log.info(f'Encoder em {dev} a {baud} baud')

    buf, n, ultimo, t_info = b'', 0, None, time.time()
    try:
        while rclpy.ok():
            dados = ler(fd)                              # não bloqueia: o Ctrl+C para logo o nó
            buf += dados
            *linhas, buf = buf.split(b'\n')
            for linha in linhas:
                texto = linha.decode('ascii', 'replace').strip()
                if not texto:
                    continue
                pub_raw.publish(String(data=texto))
                m = POSICAO.search(texto)
                if m:
                    ultimo = int(m.group(1))
                    pub_pos.publish(Int64(data=ultimo))
                    n += 1
            if time.time() - t_info > 10:
                if n:
                    log.info(f'{n} posições em 10 s; última = {ultimo}')
                else:
                    log.warn(f'{dev} aberta, mas sem posições há 10 s (alimentação do Arduino? baud {baud}?)')
                n, t_info = 0, time.time()
    except OSError as e:
        log.error(f'Encoder: {e} (USB desligado?). O serviço volta a arrancar.')
    except KeyboardInterrupt:
        pass
    finally:
        os.close(fd)
        no.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
