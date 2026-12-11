"""
mapa.py — o MAPA DA VOLTA: o percurso do carro (GNSS/INS do grupo G7) com os avisos da
perceção no sítio onde aconteceram.

  - mapa_volta.html: mapa interativo (Leaflet + OpenStreetMap; o fundo precisa de internet,
    o percurso e os avisos não), com um popup por aviso (instante e texto);
  - mapa_volta.png: a mesma coisa sem fundo (matplotlib), para o relatório.
"""
import html
import json
import os

import numpy as np

from .localizacao import de_en

COR = {"perigo": "#e8492a", "atencao": "#f3b21b"}


def _latlon(tr):
    pts = tr.pontos
    lat, lon = de_en(pts[:, 0], pts[:, 1], *tr.origem)
    return np.column_stack([lat, lon])


def exportar(tr, pasta, nome="mapa_volta", t0=None):
    """Escreve <nome>.html e <nome>.png na pasta. Devolve a lista de ficheiros escritos."""
    if tr is None or tr.origem is None or len(tr.pontos) < 2:
        return []
    os.makedirs(pasta, exist_ok=True)
    ll = _latlon(tr)
    t0 = tr.tempos[0] if t0 is None else t0
    eventos = [dict(lat=ev["lat"], lon=ev["lon"], cor=COR.get(ev["nivel"], "#f3b21b"),
                    txt=f"{ev['t'] - t0:.0f} s · {html.escape(ev['texto'])}") for ev in tr.eventos]
    comp = tr.comprimento()
    dur = float(tr.tempos[-1] - tr.tempos[0])
    pagina = _HTML.replace("__PERCURSO__", json.dumps(ll.round(7).tolist())) \
        .replace("__EVENTOS__", json.dumps(eventos)) \
        .replace("__RESUMO__", html.escape(
            f"{comp / 1000:.2f} km · {dur / 60:.1f} min · {len(tr.eventos)} avisos"))
    fich_html = os.path.join(pasta, nome + ".html")
    with open(fich_html, "w", encoding="utf-8") as f:
        f.write(pagina)
    escritos = [fich_html]
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        p = tr.pontos
        fig, ax = plt.subplots(figsize=(7, 7), dpi=130)
        ax.plot(p[:, 0], p[:, 1], color="#1e88e5", lw=2, label="percurso")
        ax.plot(*p[0], "o", color="#2e7d32", ms=8, label="início")
        ax.plot(*p[-1], "s", color="#222", ms=7, label="fim")
        for nivel, cor in COR.items():
            evs = [ev for ev in tr.eventos if ev["nivel"] == nivel]
            if evs:
                ax.scatter([ev["e"] for ev in evs], [ev["n"] for ev in evs], s=28, color=cor,
                           edgecolor="k", lw=0.5, zorder=3,
                           label={"perigo": "perigo", "atencao": "atenção"}[nivel])
        ax.set_aspect("equal")
        ax.set_xlabel("Este (m)")
        ax.set_ylabel("Norte (m)")
        ax.set_title(f"Volta: {comp / 1000:.2f} km, {dur / 60:.1f} min, {len(tr.eventos)} avisos")
        ax.grid(alpha=0.3)
        ax.legend(loc="best", fontsize=8)
        fig.tight_layout()
        fich_png = os.path.join(pasta, nome + ".png")
        fig.savefig(fich_png)
        plt.close(fig)
        escritos.append(fich_png)
    except ImportError:
        pass
    return escritos


_HTML = """<!DOCTYPE html>
<html lang="pt"><head><meta charset="utf-8">
<title>Mapa da volta — ATLASCAR2 (G6 + G7)</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css">
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>
  html, body, #mapa { height: 100%; margin: 0; font-family: system-ui, sans-serif; }
  #info { position: absolute; top: 10px; left: 50px; z-index: 1000; background: #111d;
          color: #eee; padding: 8px 12px; border-radius: 8px; font-size: 14px; }
  #info b { color: #92d400; }
</style></head>
<body><div id="mapa"></div>
<div id="info"><b>Câmara traseira (G6) + GNSS (G7)</b><br>__RESUMO__</div>
<script>
const percurso = __PERCURSO__;
const eventos = __EVENTOS__;
const mapa = L.map('mapa');
L.tileLayer('https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png',
            {maxZoom: 20, attribution: '&copy; OpenStreetMap'}).addTo(mapa);
const linha = L.polyline(percurso, {color: '#1e88e5', weight: 4}).addTo(mapa);
L.circleMarker(percurso[0], {radius: 7, color: '#2e7d32', fillOpacity: 1}).addTo(mapa).bindPopup('início');
L.circleMarker(percurso[percurso.length - 1], {radius: 7, color: '#222', fillOpacity: 1}).addTo(mapa).bindPopup('fim');
for (const e of eventos) {
  L.circleMarker([e.lat, e.lon], {radius: 6, color: '#000', weight: 1, fillColor: e.cor, fillOpacity: 0.95})
    .addTo(mapa).bindPopup(e.txt);
}
mapa.fitBounds(linha.getBounds(), {padding: [20, 20]});
</script></body></html>
"""
