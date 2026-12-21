"""
sincronizacao.py — o instante verdadeiro das imagens da câmara.

Uma imagem chega ao PC LATENCIA_CAMARA depois de ter sido tirada (exposição + USB + JPEG).
Medido na volta de 21/12/2026: o atraso que melhor alinha a rotação vista na imagem com a do
INS do G7 é 0,21 s. A 30 km/h são 1,8 m.

O carimbo do usb_cam pode, além disso, estar muito errado: o driver acerta o relógio da câmara
pelo do PC UMA vez, ao arrancar; se o PC acertar a hora depois disso (NTP), o erro fica até ao
fim. Nessa volta o carimbo das imagens estava ~1 s atrasado em relação à realidade, e o LiDAR
(carimbo certo) nunca seria associado. RelogioCamara corrige-o em direto.
"""
from collections import deque

import numpy as np

LATENCIA_CAMARA = 0.21      # s
LATENCIA_LIDAR = 0.15       # s: volta de 0,1 s + processamento do G04 até chegar aqui


class RelogioCamara:
    """Carimbo da câmara -> instante verdadeiro, pelos instantes de chegada das mensagens."""

    def __init__(self, latencia=LATENCIA_CAMARA, tolerancia=0.10, histerese=0.05):
        self.latencia, self.tolerancia, self.histerese = latencia, tolerancia, histerese
        self._cam, self._lid = deque(maxlen=60), deque(maxlen=40)
        self._erro = 0.0

    def lidar(self, chegada, carimbo):
        self._lid.append(chegada - carimbo)

    def camara(self, chegada, carimbo):
        """Devolve o instante corrigido da imagem que chegou agora."""
        self._cam.append(chegada - carimbo)
        atraso = float(np.median(self._cam))
        if abs(atraso) > 30.0:                 # bag reproduzido: a chegada é a de hoje
            if len(self._lid) < 5:
                return carimbo                 # sem outro sensor com que comparar
            atraso -= float(np.median(self._lid)) - LATENCIA_LIDAR
        erro = atraso - self.latencia
        erro = erro if abs(erro) > self.tolerancia else 0.0
        if abs(erro - self._erro) > self.histerese:      # aos degraus: o tempo não treme
            self._erro = erro
        return carimbo + self._erro
