"""
Figura das trajetórias candidatas sobre dados reais: em cada instante, a imagem da câmara traseira e, ao
lado, a vista de cima com as candidatas (verde a escolhida, cinzento as válidas, vermelho as invalidadas)
e os veículos que as invalidam. As matrículas ficam desfocadas.

    python tools/figura_manobras.py data/bags_ros2/g06_atlascar2_20261221_112741_percurso1 300 390 --saida docs/img/manobras.png

Os instantes são segundos desde o início da gravação. Processa 6 s antes de cada um: a velocidade dos
veículos precisa de história.
"""
import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from percecao import fontes, montagem  # noqa: E402
from percecao.app import _entregar_lidar  # noqa: E402
from percecao.pipeline import Config, Pipeline  # noqa: E402

COR = {"veic": "#1f7fd6", "duas_rodas": "#c25e00", "lidar": "#7a3fb0"}
NOME = {"veic": "câmara", "duas_rodas": "câmara", "lidar": "LiDAR"}


def ate(fonte, t, antes=6.0):
    """O resultado do pipeline no instante t (s desde o início) e a imagem."""
    pipe = Pipeline(montagem.aplicar(Config(), fonte.montagem), log=lambda *a: None)
    t0, ja, res, img = fonte.tempo(0), dict(objetos=-1, nuvem=-1), None, None
    for k in range(fonte.n):
        tk = fonte.tempo(k) - t0
        if tk < t - antes:
            continue
        if tk > t:
            break
        img = fonte.ler(k)
        pipe.velocidade(fonte.velocidade_em(k))
        pipe.navegacao(pose=fonte.pose_em(k))
        _entregar_lidar(pipe, fonte.lidar_em(k), ja)
        res = pipe.processar(img, fonte.tempo(k))
    return res, img


def desfocar(img, res):
    """Desfoca a metade de baixo de cada veículo (é onde está a matrícula)."""
    out = img.copy()
    H, W = img.shape[:2]
    for g in ("veic", "duas_rodas"):
        for x, y, w, h in res[g]["bb"]:
            x0, x1, y0, y1 = max(int(x), 0), min(int(x + w), W), max(int(y + 0.4 * h), 0), min(int(y + h), H)
            if x1 - x0 > 4 and y1 - y0 > 4:
                k = max(9, (x1 - x0) // 6) | 1
                out[y0:y1, x0:x1] = cv2.GaussianBlur(out[y0:y1, x0:x1], (k, k), 0)
    return out


def vista_de_cima(ax, man):
    """Como na imagem: para cima é para trás do carro, e a esquerda do carro fica à direita."""
    from matplotlib.patches import Rectangle
    larg = man["larg"]
    centro = float(man["estrada"][1][0]) if len(man["estrada"][1]) else 0.0
    for k in (-1.5, -0.5, 0.5, 1.5):
        ax.axvline(centro + k * larg, color="#c9c9c9", lw=1.2, ls="-" if abs(k) > 1 else (0, (6, 5)), zorder=0)
    for c in man["candidatas"]:
        if c is man["escolhida"]:
            est = dict(color="#4f8a10", lw=3.2, zorder=4)
        elif c["valida"]:
            est = dict(color="#8c8c8c", lw=1.6, zorder=2)
        else:
            est = dict(color="#d62f2f", lw=1.6, ls=(0, (4, 2)), zorder=3)
        ax.plot(c["y"], -np.asarray(c["x"]), **est)
    culpados = {c["motivo"] for c in man["candidatas"] if not c["valida"]}
    for a in man["alvos"]:
        culpa = f"{a['grupo']} {a['id']}" in culpados
        cor = COR.get(a["grupo"], "#1f7fd6")
        y, x = a["y"], -a["x"]                            # a frente do veículo; o resto está para trás
        ax.add_patch(Rectangle((y - a["larg"] / 2, x), a["larg"], a["comp"], fc=cor, ec=cor,
                               alpha=0.85 if culpa else 0.25, zorder=5))
        if culpa and -35 < -x:
            ax.annotate(f"{NOME.get(a['grupo'], a['grupo'])}, {x:.0f} m", (y, x + a["comp"]), xytext=(0, 3),
                        textcoords="offset points", ha="center", fontsize=8, color="#1a1a1a", zorder=6)
    ax.add_patch(Rectangle((-0.75, -1.7), 1.5, 3.4, fc="#1a1a1a", zorder=6))
    ax.set_xlim(centro - 1.8 * larg, centro + 1.8 * larg)
    ax.set_ylim(-30, 34)
    ax.set_ylabel("metros atrás do carro", fontsize=8.5, color="#5f5f5f")
    ax.set_xticks([centro - larg, centro + larg], ["direita\ndo carro", "esquerda\ndo carro"])
    ax.tick_params(colors="#5f5f5f", labelsize=8, length=0)
    for s in ax.spines.values():
        s.set_visible(False)


def legenda(man):
    por_lado = [f"{lado}: {st}" + {"linha continua": " (linha contínua)", "faixa nao vista": " (faixa não vista)",
                                 "parados ao lado": " (parados ao lado)"}.get(m, "") for lado, (st, m) in man["lados"].items()]
    return " · ".join(por_lado)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fonte")
    ap.add_argument("instantes", nargs="+", type=float)
    ap.add_argument("--saida", default="resultados/manobras.png")
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fonte = fontes.Fonte(a.fonte)
    n = len(a.instantes)
    fig, eixos = plt.subplots(n, 2, figsize=(11, 4.3 * n), width_ratios=(2.5, 1), squeeze=False)
    for (ax_i, ax_c), t in zip(eixos, a.instantes):
        res, img = ate(fonte, t)
        ax_i.imshow(cv2.cvtColor(desfocar(img, res), cv2.COLOR_BGR2RGB))
        ax_i.axis("off")
        man = res.get("manobras") or {}
        if not man.get("ativo"):
            ax_c.text(0.5, 0.5, f"sem candidatas\n({man.get('motivo', 'a estacionar')})", ha="center")
            ax_c.axis("off")
            continue
        ax_i.set_title(f"{int(t) // 60}:{int(t) % 60:02d}   {legenda(man)}", loc="left", fontsize=11, fontweight="bold")
        vista_de_cima(ax_c, man)
    fonte.fechar()
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(a.saida)), exist_ok=True)
    fig.savefig(a.saida, dpi=110, bbox_inches="tight", facecolor="white")
    print(f"Figura em {a.saida}")


if __name__ == "__main__":
    main()
