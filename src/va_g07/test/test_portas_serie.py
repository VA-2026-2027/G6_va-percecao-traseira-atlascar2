"""Procura do encoder pelas portas série (docker/g07/portas_serie.py) e da interface CAN (can_interface.sh)."""
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

pytest.importorskip("termios")          # só Linux: corre na imagem e no portátil do carro
RAIZ = Path(__file__).resolve().parents[3]
SCRIPTS = next(p for p in (RAIZ / "docker" / "g07", Path("/usr/local/bin")) if (p / "portas_serie.py").exists())
sys.path.insert(0, str(SCRIPTS))
import portas_serie  # noqa: E402

GNSS = ("/dev/serial/by-id/usb-FTDI_UC232R_FTF91LQC-if00-port0", "/dev/ttyUSB0")
ADAPTADOR = ("/dev/serial/by-id/usb-1a86_USB_Serial-if00-port0", "/dev/ttyUSB1")
ARDUINO = ("/dev/serial/by-id/usb-Atmel_mEDBG_CMSIS-DAP-if01", "/dev/ttyACM0")


def test_a_porta_do_gnss_nunca_e_candidata():
    todas = [GNSS, ADAPTADOR, ARDUINO]
    assert portas_serie.candidatas(todas, GNSS[1]) == [ARDUINO, ADAPTADOR]
    assert portas_serie.candidatas(todas) == [ARDUINO]             # sem OEM7_DEVICE: só pelo nome
    assert portas_serie.candidatas(todas, gnss_por_rede=True) == [ARDUINO, GNSS, ADAPTADOR]


def test_encontra_o_encoder_pelo_que_ele_escreve():
    pares = [os.openpty() for _ in range(3)]                       # encoder, outro aparelho, calado
    cands = [(n, os.ttyname(s)) for n, (_, s) in zip(("encoder", "outro", "calado"), pares)]
    fim = threading.Event()

    def escrever():
        while not fim.is_set():
            os.write(pares[0][0], b"0 0 0 0\r\nposition = -12\r\n")
            os.write(pares[1][0], b"\xaa\x44\x12\x1c")
            time.sleep(0.02)

    fio = threading.Thread(target=escrever)
    fio.start()
    try:
        assert portas_serie.procurar(cands[:1], 115200, 3.0)[0] == "encoder"
        achada, visto = portas_serie.procurar(cands[1:], 115200, 0.6)
        assert achada is None
        assert visto["calado"] == "não enviou nada" and "não são do encoder" in visto["outro"]
        fd = portas_serie.abrir(cands[0][1], 115200)
        assert b"position" in b"".join(portas_serie.ler(fd) for _ in range(5))
        os.close(fd)
    finally:
        fim.set()
        fio.join()
        for par in pares:
            for fd in par:
                os.close(fd)


def test_interface_can_com_outro_nome_e_motivo_da_falta(tmp_path):
    usb, rede = tmp_path / "bus/usb/devices/1-2", tmp_path / "class/net"
    usb.mkdir(parents=True)
    rede.mkdir(parents=True)

    def correr():
        try:
            return subprocess.run(["bash", str(SCRIPTS / "can_interface.sh")], capture_output=True, text=True,
                                  timeout=2, env=dict(os.environ, SYS=str(tmp_path), CAN_IF="can0")).stdout
        except subprocess.TimeoutExpired as e:                     # fica à espera da interface
            return (e.stdout or b"").decode()

    assert "não aparece no USB" in correr()
    (usb / "idVendor").write_text("0483\n")
    (usb / "idProduct").write_text("1234\n")
    assert "modprobe usb_8dev" in correr()
    (rede / "can_teste").mkdir()
    (rede / "can_teste/type").write_text("280\n")
    assert "a usar can_teste" in correr()
