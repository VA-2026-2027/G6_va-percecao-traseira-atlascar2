"""Encontra o encoder entre as portas USB/série pelo que ele escreve, e não só pelo nome.

O nome em /dev/serial/by-id é o do chip USB: com um adaptador pelo meio deixa de ser "mEDBG" ou "Arduino".
Só se lê (nunca se escreve) e a porta do recetor NovAtel fica sempre de fora.
"""
import glob
import os
import re
import select
import termios
import time

BAUDS = {9600: termios.B9600, 57600: termios.B57600, 115200: termios.B115200, 230400: termios.B230400}
POSICAO = re.compile(r'position\s*=\s*(-?\d+)')
NOMES_ENCODER = ('medbg', 'arduino')


def portas(raiz='/dev'):
    """[(nome, porta real)] das portas USB/série: o nome é o de by-id, se houver."""
    nomes = {os.path.realpath(p): p for p in sorted(glob.glob(f'{raiz}/serial/by-id/*'))}
    reais = sorted(glob.glob(f'{raiz}/ttyACM*') + glob.glob(f'{raiz}/ttyUSB*'))
    return [(nomes.get(os.path.realpath(p), p), os.path.realpath(p)) for p in reais]


def candidatas(lista, gnss='', gnss_por_rede=False):
    """Portas onde o encoder pode estar, as que têm nome de encoder primeiro. Sem se saber qual é a do
    recetor (OEM7_DEVICE vazio e ligação que não é por rede), só essas: ler outra estragava o baud do GNSS."""
    real = os.path.realpath(gnss) if gnss else ''
    livres = [(n, p) for n, p in lista if p != real and 'novatel' not in n.lower()]
    certas = [c for c in livres if any(x in c[0].lower() for x in NOMES_ENCODER)]
    return certas + [c for c in livres if c not in certas] if gnss or gnss_por_rede else certas


def abrir(dev, baud):
    fd = os.open(dev, os.O_RDONLY | os.O_NOCTTY | os.O_NONBLOCK)
    try:
        a = termios.tcgetattr(fd)
        a[0] = 0                                             # iflag: em bruto
        a[1] = 0                                             # oflag
        a[2] = termios.CS8 | termios.CREAD | termios.CLOCAL  # cflag: 8N1
        a[3] = 0                                             # lflag: sem eco nem modo canónico
        a[4] = a[5] = BAUDS[baud]
        a[6][termios.VMIN], a[6][termios.VTIME] = 1, 0
        termios.tcsetattr(fd, termios.TCSANOW, a)
        termios.tcflush(fd, termios.TCIFLUSH)
    except (OSError, termios.error):
        os.close(fd)
        raise
    return fd


def ler(fd, espera=0.5):
    """Bytes recebidos em até `espera` s (b'' se nada chegou). OSError se a porta desapareceu."""
    if not select.select([fd], [], [], espera)[0]:
        return b''
    try:
        dados = os.read(fd, 512)
    except BlockingIOError:
        return b''
    if not dados:
        raise OSError('porta fechada')
    return dados


def procurar(cands, baud, segundos=4.0):
    """(porta do encoder ou None, {porta: o que se viu}). Ouve todas ao mesmo tempo; a primeira que
    escrever "position = N" é a do encoder. O Arduino pode reiniciar ao abrir a porta (~2 s)."""
    abertas, visto = {}, {}
    try:
        for nome, dev in cands:
            try:
                abertas[abrir(dev, baud)] = nome
                visto[nome] = 'não enviou nada'
            except (OSError, termios.error) as e:
                visto[nome] = f'não abre ({e})'
        lido, fim = dict.fromkeys(abertas, b''), time.monotonic() + segundos
        while abertas and time.monotonic() < fim:
            for fd in select.select(list(abertas), [], [], 0.2)[0]:
                nome = abertas[fd]
                try:
                    dados = os.read(fd, 512)
                except BlockingIOError:
                    continue
                except OSError:
                    dados = b''
                if not dados:
                    visto[nome] = 'desligou-se'
                    del abertas[fd]
                    os.close(fd)
                    continue
                lido[fd] = (lido[fd] + dados)[-2048:]
                visto[nome] = 'envia dados, mas não são do encoder (ou o baud é outro)'
                if POSICAO.search(lido[fd].decode('ascii', 'replace')):
                    visto[nome] = 'encoder'
                    return nome, visto
    finally:
        for fd in abertas:
            os.close(fd)
    return None, visto
