"""
lidar_g04_offline.py — corre o processamento do LiDAR do G04 sem ROS sobre um bag MCAP
(percecao/lidar_g04.py) e guarda os resultados para análise.

Uso:
  python tools/lidar_g04_offline.py data/bags_ros2/<bag> --saida resultados/lidar_g04 [--passo 1]
Escreve resumo.csv (uma linha por volta do LiDAR) e objetos.jsonl (o JSON do G04 por volta) e,
com --npz, obstaculos.npz (as nuvens de obstáculos). Serve bags com /velodyne_points ou só com
/velodyne_packets.
"""
import argparse
import csv
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from percecao.lidar_g04 import nuvens_g04  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bag")
    ap.add_argument("--saida", default=os.path.join("resultados", "lidar_g04"))
    ap.add_argument("--passo", type=int, default=1)
    ap.add_argument("--inicio", type=float, default=0.0)
    ap.add_argument("--fim", type=float, default=math.inf)
    ap.add_argument("--npz", action="store_true", help="guarda também as nuvens de obstáculos")
    a = ap.parse_args()
    os.makedirs(a.saida, exist_ok=True)
    nuvens_t, nuvens = [], []
    n = 0
    with open(os.path.join(a.saida, "resumo.csv"), "w", newline="", encoding="utf-8") as fc, \
            open(os.path.join(a.saida, "objetos.jsonl"), "w", encoding="utf-8") as fj:
        w = None
        for t, obst, info, diag in nuvens_g04(a.bag, a.passo, a.inicio, a.fim):
            objs = info["objetos"]
            linha = dict(t=round(t, 3), **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in diag.items()},
                         n_peoes=sum(o["classe"] == "peao" for o in objs),
                         n_veic=sum(o["classe"] == "veiculo" for o in objs),
                         d_min=round(min((o["distancia_min"] for o in objs), default=math.nan), 3))
            if w is None:
                w = csv.DictWriter(fc, fieldnames=list(linha) + ["declive_x", "declive_y"], extrasaction="ignore")
                w.writeheader()
            w.writerow(linha)
            fj.write(json.dumps(dict(t=round(t, 3), **info), separators=(",", ":")) + "\n")
            if a.npz:
                nuvens_t.append(t)
                nuvens.append(obst)
            n += 1
            if n % 500 == 0:
                print(f"... {n} nuvens ({t:.0f} s)", flush=True)
    if a.npz and nuvens:
        idx = np.concatenate([[0], np.cumsum([len(x) for x in nuvens])])
        np.savez_compressed(os.path.join(a.saida, "obstaculos.npz"), t=np.array(nuvens_t),
                            idx=idx, xyz=np.concatenate(nuvens))
    print(f"{n} nuvens processadas -> {a.saida}")


if __name__ == "__main__":
    main()
