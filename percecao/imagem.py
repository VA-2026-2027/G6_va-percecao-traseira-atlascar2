"""imagem.py — sensor_msgs/Image ou CompressedImage -> imagem BGR.

Sem ROS: só usa os campos da mensagem. Serve aos nós e à leitura dos bags (fontes.py)."""
import cv2
import numpy as np


def descodificar(msg):
    """A imagem BGR (uint8) da mensagem, ou None se o formato não for conhecido."""
    buf = np.frombuffer(bytes(msg.data), np.uint8)
    cod = getattr(msg, "encoding", None)
    if cod is None:                                        # CompressedImage
        return cv2.imdecode(buf, cv2.IMREAD_COLOR)
    canais = {"bgr8": 3, "rgb8": 3, "mono8": 1, "yuv422": 2, "yuv422_yuy2": 2, "yuyv": 2, "uyvy": 2}.get(cod)
    if canais is None:
        return None
    # cada linha tem msg.step bytes: pode trazer enchimento no fim
    img = buf.reshape(msg.height, msg.step)[:, :msg.width * canais].reshape(msg.height, msg.width, canais)
    if cod == "bgr8":
        return img.copy()
    # no ROS, "yuv422" é UYVY; o YUYV é "yuv422_yuy2" ("yuyv" nos drivers antigos)
    return cv2.cvtColor(img, {"rgb8": cv2.COLOR_RGB2BGR, "mono8": cv2.COLOR_GRAY2BGR, "yuv422": cv2.COLOR_YUV2BGR_UYVY,
                              "uyvy": cv2.COLOR_YUV2BGR_UYVY}.get(cod, cv2.COLOR_YUV2BGR_YUYV))
