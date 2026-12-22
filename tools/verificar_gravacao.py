#!/usr/bin/env python3
"""
verificar_gravacao.py — diz se um bag ficou completo: sensores sem mensagens, paragens e frequências.
Correr logo a seguir à volta, ainda no carro (não precisa de ROS):

  python tools/verificar_gravacao.py data/<bag>
  python tools/verificar_gravacao.py data/<bag> --esperados camara,gnss,lidar

Sai com código 1 se faltar alguma coisa.
"""
import argparse
import os
import sys

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [RAIZ, os.path.join(RAIZ, "src", "va_g06")]

from percecao.fontes import encontrar_mcap  # noqa: E402
from va_g06.sensores import SENSORES, buracos, escolher  # noqa: E402


def analisar(mcap, sensores):
    """(duração em s, {nome: [instantes]}), com os instantes contados do início do bag."""
    from mcap.reader import make_reader
    topicos = {s[0]: n for n, s in sensores.items()}
    tempos = {n: [] for n in sensores}
    with open(mcap, "rb") as f:
        r = make_reader(f)
        est = r.get_summary().statistics
        t0, t1 = est.message_start_time / 1e9, est.message_end_time / 1e9
        for _, canal, msg in r.iter_messages(topics=list(topicos)):
            tempos[topicos[canal.topic]].append(msg.log_time / 1e9 - t0)
    return t1 - t0, tempos


def diagnostico(tempos, dur, hz_min, silencio):
    """(Hz enquanto enviou, texto do problema ou 'ok')."""
    if not tempos:
        return 0.0, "SEM MENSAGENS"
    paragens = buracos(tempos, silencio, 0.0, dur)
    parado = sum(b - a for a, b in paragens)
    hz = len(tempos) / max(dur - parado, 1e-3)
    if paragens:
        maiores = sorted(sorted(paragens, key=lambda p: p[0] - p[1])[:3])
        return hz, (f"parou {len(paragens)}x, {parado:.0f} s ao todo ("
                    + ", ".join(f"{a:.0f}-{b:.0f} s" for a, b in maiores) + ")")
    return hz, "ok" if hz >= hz_min else f"devagar demais (mínimo {hz_min:.0f} Hz)"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bag", help="pasta do bag ou ficheiro .mcap")
    ap.add_argument("--esperados", default=",".join(SENSORES), help="sensores que tinham de lá estar")
    ap.add_argument("--grupo", default="g06")
    a = ap.parse_args(argv)
    mcap = encontrar_mcap(a.bag)
    if not mcap:
        ap.error(f"não há nenhum .mcap em {a.bag}")
    sensores = escolher(a.esperados, a.grupo)
    dur, tempos = analisar(mcap, sensores)
    print(f"{os.path.basename(mcap)}: {dur:.0f} s")
    mal = 0
    for n, (_, hz_min, silencio, dica) in sensores.items():
        hz, texto = diagnostico(tempos[n], dur, hz_min, silencio)
        mal += texto != "ok"
        print(f"  {n:<9} {len(tempos[n]):>7} mensagens {hz:6.1f} Hz  {texto}")
        if not tempos[n]:
            print(f"            verificar: {dica}")
    print(f"{mal} de {len(sensores)} com problemas." if mal else "Gravação completa.")
    return int(mal > 0)


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")
    sys.exit(main())
