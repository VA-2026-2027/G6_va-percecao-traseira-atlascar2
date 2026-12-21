"""
mapa.py — o MAPA DA VOLTA: o percurso do carro (GNSS/INS do grupo G7) com os avisos da
perceção no sítio onde aconteceram.

  - mapa_volta.html: mapa interativo (Leaflet + OpenStreetMap; o fundo precisa de internet,
    o percurso e os avisos não), com um popup por aviso (instante e texto);
  - mapa_volta.png: a mesma coisa sem fundo (matplotlib), para o relatório;
  - quadro(): a imagem que fecha a volta na aplicação (resultados, player e fim do vídeo).
"""
import collections
import html
import json
import os
import re

import numpy as np

from .localizacao import de_en

# os avisos vão sem acentos nas mensagens ROS; no mapa leem-se com eles
ACENTOS = {"veiculo": "veículo", "atras": "atrás", "angulo": "ângulo", "peao": "peão", "colisao": "colisão"}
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
        # sem o pyplot: mudar o backend aqui impedia as janelas dos gráficos (app.py) de abrir
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        p = tr.pontos
        fig = Figure(figsize=(7, 7), dpi=130)
        FigureCanvasAgg(fig)
        ax = fig.subplots()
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
        escritos.append(fich_png)
    except ImportError:
        pass
    return escritos


def do_resultado(resultados):
    """O percurso (Trajeto) no fim de uma análise, ou None sem GNSS."""
    tr = next((r["nav"]["trajeto"] for r in reversed(resultados)
               if (r.get("nav") or {}).get("trajeto") is not None), None)
    return tr if tr is not None and tr.origem is not None and len(tr.pontos) >= 2 else None


def quadro(tr, w=1280, h=720):
    """O mapa da volta numa imagem BGR w x h, no estilo da aplicação: o percurso inteiro (norte
    para cima), o início, o fim, os avisos onde aconteceram e o resumo. Não precisa de internet."""
    from PIL import Image, ImageDraw
    from .desenho import P_AMBAR, P_BRANCO, P_TEXTO2, P_VERMELHO, UA_VERDE, _fonte
    s = 2                                                 # desenha-se ao dobro: linhas lisas
    k = min(w / 1280.0, h / 720.0) * s
    W, H = w * s, h * s
    tela = Image.new("RGB", (W, H), (15, 15, 15))
    d = ImageDraw.Draw(tela)
    cor_ev = {"perigo": P_VERMELHO, "atencao": P_AMBAR}
    azul, larg = (120, 190, 255), int(330 * k)
    f = lambda tam, neg=False: _fonte(int(tam * k), neg)

    # --- percurso, com margem, na mesma escala nos dois eixos
    p = tr.pontos
    x0, y0, x1, y1 = larg + int(45 * k), int(45 * k), W - int(45 * k), H - int(60 * k)
    mi, ma = p.min(axis=0), p.max(axis=0)
    esc = min((x1 - x0) / max(ma[0] - mi[0], 20.0), (y1 - y0) / max(ma[1] - mi[1], 20.0))
    cx, cy = (mi + ma) / 2.0
    P = lambda e, n: ((x0 + x1) / 2 + (e - cx) * esc, (y0 + y1) / 2 - (n - cy) * esc)
    pts = [P(*q) for q in p]
    d.line(pts, fill=(52, 70, 88), width=int(9 * k), joint="curve")
    d.line(pts, fill=azul, width=int(4 * k), joint="curve")

    def ponto(x, y, cor, r=6.0, quadrado=False):
        r *= k
        (d.rectangle if quadrado else d.ellipse)([x - r, y - r, x + r, y + r], fill=cor,
                                                 outline=(0, 0, 0), width=max(1, int(1.5 * k)))
    for nivel in ("atencao", "perigo"):                   # os de perigo por cima
        for ev in tr.eventos:
            if ev["nivel"] == nivel:
                ponto(*P(ev["e"], ev["n"]), cor_ev[nivel])
    ponto(*pts[0], UA_VERDE, 9)
    ponto(*pts[-1], P_BRANCO, 8, True)

    # --- escala e norte
    m = next((v for v in (1000, 500, 200, 100, 50, 20, 10) if v * esc < 0.3 * (x1 - x0)), 10)
    yb = H - int(28 * k)
    d.line([(x0, yb), (x0 + m * esc, yb)], fill=P_BRANCO, width=int(3 * k))
    d.text((x0 + m * esc + 10 * k, yb), f"{m} m" if m < 1000 else "1 km", font=f(15), fill=P_TEXTO2, anchor="lm")
    d.text((W - 24 * k, 20 * k), "N ↑", font=f(18, True), fill=P_BRANCO, anchor="ra")

    # --- resumo
    d.rectangle([0, 0, larg, H], fill=(24, 24, 24))
    d.rectangle([larg - int(4 * k), 0, larg, H], fill=UA_VERDE)
    x, y = 26 * k, 30 * k
    d.text((x, y), "MAPA DA VOLTA", font=f(22, True), fill=UA_VERDE)
    y += 54 * k
    comp, dur = tr.comprimento(), int(round(tr.tempos[-1] - tr.tempos[0]))
    for valor, leg in ((f"{comp / 1000:.2f} km".replace(".", ",") if comp >= 1000 else f"{comp:.0f} m", "percorridos"),
                       (f"{dur // 60} min {dur % 60:02d} s", "com posição GNSS"),
                       (str(len(tr.eventos)), "avisos")):
        d.text((x, y), valor, font=f(28, True), fill=P_BRANCO)
        d.text((x, y + 37 * k), leg, font=f(14), fill=P_TEXTO2)
        y += 74 * k
    y += 6 * k
    for cor, quad, leg in ((UA_VERDE, False, "início"), (P_BRANCO, True, "fim"),
                           (P_AMBAR, False, "aviso de atenção"), (P_VERMELHO, False, "aviso de perigo")):
        ponto(x + 8 * k, y + 11 * k, cor, 7, quad)
        d.text((x + 28 * k, y + 11 * k), leg, font=f(15), fill=P_BRANCO, anchor="lm")
        y += 28 * k
    tipos = collections.Counter()
    for ev in tr.eventos:
        txt = re.split(r"\s+A\s+[\d.,]|\s+TTC|\s*\(<", ev["texto"])[0].lower()
        for a, b in ACENTOS.items():
            txt = re.sub(rf"\b{a}\b", b, txt)
        tipos[txt.capitalize()] += 1
    y += 16 * k
    for txt, n in tipos.most_common(6):
        if y > H - 30 * k:
            break
        d.text((x, y), f"{n}×", font=f(14, True), fill=P_BRANCO)
        d.text((x + 34 * k, y), txt, font=f(14), fill=P_TEXTO2)
        y += 24 * k
    img = tela.resize((w, h), Image.LANCZOS)
    return np.ascontiguousarray(np.asarray(img)[:, :, ::-1])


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
