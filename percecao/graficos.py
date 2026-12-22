"""
graficos.py — os gráficos de uma análise (PNG na pasta dos resultados).

O eixo é o tempo da gravação (min:s), para se ir ao vídeo ver o que lá aconteceu, e cada tipo de objeto
tem a cor que tem no vídeo (aqui mais escura, para se ler em fundo branco).
"""
import os

import numpy as np

SERIES = (("nveic", "Veículos", "#1f7fd6"), ("nduas", "Duas rodas", "#c25e00"), ("npeoes", "Peões", "#8a6d00"),
          ("nsinais", "Sinais", "#b02fb0"), ("nlinhas", "Linhas da faixa", "#4f8a10"))
ESTADOS = (("ok", "distância segura", "#4f8a10"), ("atencao", "perto demais", "#c97700"),
           ("perigo", "em risco", "#d62f2f"))
TINTA, TINTA2, GRELHA = "#1a1a1a", "#5f5f5f", "#e6e6e6"


def _tempo(stats):
    """Segundos desde o início da gravação; sem tempos, o número da imagem."""
    t = np.array([s.get("t") or 0.0 for s in stats], float)
    if len(t) > 1 and t[-1] > t[0]:
        return t - t[0], "tempo da gravação (min:s)"
    return np.array([s["frame"] for s in stats], float), "imagem"


def _por_segundo(x, y):
    """O valor mais alto de cada segundo: 10 mil imagens numa figura de mil pontos só fazem ruído."""
    seg = np.floor(x).astype(int)
    if len(x) < 600 or seg[-1] - seg[0] < 60:
        return x, y
    ini = np.flatnonzero(np.r_[True, np.diff(seg) > 0])
    return x[ini], np.maximum.reduceat(y, ini)


def _eixo(ax, legenda_x, titulo, unidade=None):
    from matplotlib.ticker import FuncFormatter, MultipleLocator
    ax.set_title(titulo, loc="left", fontsize=10.5, fontweight="bold", color=TINTA)
    if unidade:
        ax.set_ylabel(unidade, color=TINTA2, fontsize=9)
    ax.grid(axis="y", color=GRELHA, lw=0.8)
    ax.set_axisbelow(True)
    for lado in ("top", "right", "left"):
        ax.spines[lado].set_visible(False)
    ax.spines["bottom"].set_color("#bdbdbd")
    ax.tick_params(colors=TINTA2, labelsize=8.5, length=0)
    ax.margins(x=0.01)
    if legenda_x and legenda_x.startswith("tempo"):
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{int(v) // 60}:{int(v) % 60:02d}"))
        passo = next((p for p in (2, 5, 10, 30, 60, 120, 300, 600) if np.ptp(ax.dataLim.intervalx) / p <= 12), 1200)
        ax.xaxis.set_major_locator(MultipleLocator(passo))


def desenhar(stats, mostrar, limiar_risco=1.0, pasta=".", bloquear=True):
    """Grava os gráficos na pasta. mostrar=True abre-os também (bloquear=False: dentro de uma app Qt)."""
    if not stats:
        return
    import matplotlib
    if not mostrar:
        matplotlib.use("Agg")                          # sem janela, só grava
    import matplotlib.pyplot as plt
    os.makedirs(pasta, exist_ok=True)
    x, leg_x = _tempo(stats)

    def gravar(fig, nome):
        fig.axes[-1].set_xlabel(leg_x, color=TINTA2, fontsize=9)
        fig.savefig(os.path.join(pasta, nome), dpi=130, bbox_inches="tight", facecolor="white")

    # um painel por tipo, com o mesmo eixo do tempo: cinco linhas sobrepostas não se liam
    f1, eixos = plt.subplots(len(SERIES), 1, figsize=(11, 8), sharex=True, num="Deteções por imagem")
    for ax, (chave, nome, cor) in zip(eixos, SERIES):
        xs, ys = _por_segundo(x, np.array([s.get(chave) or 0 for s in stats], float))
        ax.fill_between(xs, ys, color=cor, alpha=0.18, lw=0, step="mid")
        ax.step(xs, ys, color=cor, lw=1.4, where="mid")
        ax.set_ylim(0, max(2.0, 1.12 * float(ys.max())))
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3, integer=True))
        _eixo(ax, leg_x, nome)
    f1.suptitle("Quantos se veem ao mesmo tempo", x=0.01, ha="left", fontsize=13, fontweight="bold", color=TINTA)
    f1.tight_layout()
    gravar(f1, "graf_deteccoes.png")

    y = np.array([s["ttc_min"] if np.isfinite(s["ttc_min"]) else np.nan for s in stats], float)
    if np.isfinite(y).any():
        f2, ax = plt.subplots(figsize=(11, 4.6), num="Tempo até à colisão")
        ax.plot(x, y, ".", ms=3.5, color="#1f7fd6")
        ax.axhline(limiar_risco, color="#d62f2f", ls="--", lw=1.4)
        ax.annotate(f"risco: menos de {limiar_risco:g} s".replace(".", ","), (1.0, limiar_risco), xytext=(-4, 5),
                    xycoords=("axes fraction", "data"), textcoords="offset points", ha="right", fontsize=9, color=TINTA)
        ax.set_ylim(0, max(1.5 * limiar_risco, min(1.05 * np.nanmax(y), 10.0)))     # acima de 10 s não há pressa
        _eixo(ax, leg_x, "Tempo até à colisão com quem se aproxima na nossa faixa", "segundos")
        gravar(f2, "graf_ttc.png")

    d = np.array([np.nan if s.get("dist_atras") is None else s["dist_atras"] for s in stats], float)
    if np.isfinite(d).any():
        f3, ax = plt.subplots(figsize=(11, 4.6), num="Distância ao veículo de trás")
        estado = np.array([s.get("estado_dist") or "" for s in stats])
        for chave, nome, cor in ESTADOS:
            m = (estado == chave) & np.isfinite(d)
            if m.any():
                ax.plot(x[m], d[m], ".", ms=4, color=cor, label=nome)
        ax.set_ylim(bottom=0)
        _eixo(ax, leg_x, "Distância ao veículo de trás, na nossa faixa", "metros")
        if ax.get_legend_handles_labels()[0]:
            ax.legend(frameon=False, fontsize=9, labelcolor=TINTA, markerscale=2.5, ncols=3,
                      loc="lower right", bbox_to_anchor=(1.0, 1.0), borderaxespad=0.1)
        gravar(f3, "graf_distancia.png")

    if mostrar:
        plt.show(block=bloquear)
    else:
        plt.close("all")
