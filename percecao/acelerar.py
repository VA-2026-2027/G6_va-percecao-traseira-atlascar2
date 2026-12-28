"""
YOLO em TensorRT (GPU NVIDIA): a mesma rede compilada para esta placa, cerca de 3x mais rápida.

    python -m percecao.acelerar modelos/yolo11m.pt --saida data/tensorrt

O ficheiro .engine só serve na placa, no driver e no formato de imagem com que foi feito: gera-se em
cada computador e não vai para o GitHub. Usa-se no lugar do modelo (--modelo, ou MODELO no .env). Se não
puder ser usado, o Detetor volta sozinho ao .pt com o mesmo nome (ver Detetor em detecao.py).
"""
import argparse
import os
import shutil
import tempfile


def forma_rede(altura, largura, imgsz, passo=32):
    """(altura, largura) a que o YOLO reduz a imagem: o lado maior a imgsz e o outro ao múltiplo de 32."""
    r = imgsz / max(altura, largura)
    return tuple(-(-int(round(v * r)) // passo) * passo for v in (altura, largura))


def pesos_normais(engine):
    """O .pt que corresponde a um .engine: na mesma pasta ou em modelos/. None se não houver."""
    nome = os.path.splitext(os.path.basename(engine))[0] + ".pt"
    for pasta in (os.path.dirname(engine), os.path.join(os.environ.get("VA_PROJETO", ""), "modelos"), "modelos"):
        if os.path.isfile(os.path.join(pasta, nome)):
            return os.path.join(pasta, nome)
    return None


def opcoes(dispositivo=None):
    """Opções do YOLO (.pt) para este computador: numa GPU NVIDIA corre em 16 bits (na volta de 21/12, 17 ms
    por imagem em vez de 27, e 927 de 935 objetos iguais)."""
    import torch
    from ultralytics.cfg import DEFAULT_CFG_DICT
    op = {} if dispositivo in (None, "") else {"device": dispositivo}
    if str(dispositivo).lower() != "cpu" and torch.cuda.is_available():
        op.update({"quantize": 16} if "quantize" in DEFAULT_CFG_DICT else {"half": True})
    return op


def gerar(modelo, saida, imgsz=1280, imagem=(1280, 720)):
    """Compila o modelo e devolve o caminho do .engine."""
    from ultralytics import YOLO
    os.makedirs(saida, exist_ok=True)
    destino = os.path.join(saida, os.path.splitext(os.path.basename(modelo))[0] + ".engine")
    with tempfile.TemporaryDirectory() as tmp:         # o ONNX intermédio não fica em modelos/
        pt = shutil.copy(modelo, tmp)
        feito = YOLO(pt).export(format="engine", imgsz=forma_rede(imagem[1], imagem[0], imgsz),
                                quantize=16, device=0)
        shutil.move(feito, destino)
    return destino


def main():
    ap = argparse.ArgumentParser(description="Compila um modelo YOLO para TensorRT nesta placa NVIDIA.")
    ap.add_argument("modelo", nargs="?", default="modelos/yolo11m.pt")
    ap.add_argument("--saida", default="data/tensorrt", help="pasta do .engine")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--imagem", default="1280x720", help="tamanho da imagem da câmara (LARGURAxALTURA)")
    a = ap.parse_args()
    destino = gerar(a.modelo, a.saida, a.imgsz, tuple(int(v) for v in a.imagem.lower().split("x")))
    print(f"Feito: {destino}\nPara o usar: --modelo {destino}   (no Docker: MODELO={destino} no .env)")


if __name__ == "__main__":
    main()
