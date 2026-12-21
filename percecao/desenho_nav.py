"""
desenho_nav.py — as camadas da parte 2 (navegação), por cima do desenho da perceção:

  - MINIMAPA (canto inferior direito): o percurso feito pelo carro (GNSS/INS do grupo G7),
    a posição e o rumo atuais e os avisos no sítio onde aconteceram, com o norte para cima;
  - ESTACIONAMENTO (no lugar da vista de cima, em marcha-atrás): o carro visto de cima com os
    3 setores (esquerda, centro, direita) a verde / amarelo / vermelho, a distância de cada
    um, o trajeto previsto pelo volante, os obstáculos (câmara, LiDAR, estimados pela
    memória) e o aviso PARE; na imagem, as linhas-guia que curvam com o volante;
  - MANOBRAS: as trajetórias candidatas de mudança de faixa (Frenet) na vista de cima:
    a escolhida a verde, as válidas a branco, as inválidas a vermelho tracejado.
"""
import math

import cv2
import numpy as np

from .desenho import P_AMBAR, P_BRANCO, P_CINZA, P_TEXTO2, P_VERMELHO, UA_VERDE, _fonte

COR_NIVEL = {"livre": (90, 90, 90), "verde": UA_VERDE, "amarelo": P_AMBAR, "vermelho": P_VERMELHO}
COR_EVENTO = {"perigo": P_VERMELHO, "atencao": P_AMBAR}


def _cartao(pw, ph, k, titulo):
    from PIL import Image, ImageDraw
    tela = Image.new("RGBA", (pw, ph), (0, 0, 0, 0))
    d = ImageDraw.Draw(tela)
    d.rounded_rectangle([0, 0, pw - 1, ph - 1], radius=int(12 * k), fill=(12, 12, 12, 245),
                        outline=(255, 255, 255, 30))
    d.rounded_rectangle([pw - int(4 * k) - 1, 0, pw - 1, ph - 1], radius=int(2 * k),
                        fill=UA_VERDE + (255,))
    d.text((int(12 * k), int(10 * k)), titulo, font=_fonte(int(11 * k), True), fill=UA_VERDE)
    return tela


def _colar(img, tela, x0, y0):
    H, W = img.shape[:2]
    x1, y1 = min(W, x0 + tela.width), min(H, y0 + tela.height)
    if x1 <= x0 or y1 <= y0:
        return
    rgba = np.asarray(tela)[: y1 - y0, : x1 - x0].astype(np.float32)
    a = rgba[:, :, 3:4] / 255.0
    roi = img[y0:y1, x0:x1].astype(np.float32)
    roi[:] = roi * (1 - a) + rgba[:, :, 2::-1] * a
    img[y0:y1, x0:x1] = roi.astype(np.uint8)


# ================================ minimapa ================================
def minimapa(img, nav, e, janela=160.0):
    """Cartão com o percurso (norte para cima), centrado no carro, `janela` m de lado."""
    from PIL import Image, ImageDraw
    tr = (nav or {}).get("trajeto")
    if tr is None or nav.get("atual") is None:
        return
    H, W = img.shape[:2]
    k = max(e, 0.72)
    pw, ph = int(230 * k), int(210 * k)
    tela = _cartao(pw, ph, k, "PERCURSO (GNSS)")
    d = ImageDraw.Draw(tela)
    pad, topo = int(12 * k), int(30 * k)
    ax0, ax1, ay0, ay1 = pad, pw - pad - int(4 * k), topo, ph - int(26 * k)
    e0, n0, rumo = nav["atual"]
    esc = min(ax1 - ax0, ay1 - ay0) / janela
    cxp, cyp = (ax0 + ax1) / 2, (ay0 + ay1) / 2

    def P(e_, n_):
        return cxp + (e_ - e0) * esc, cyp - (n_ - n0) * esc

    pts = tr.pontos[: nav.get("n", None)]
    percurso = Image.new("RGBA", tela.size, (0, 0, 0, 0))     # à parte: não passa por cima do título
    dp = ImageDraw.Draw(percurso)
    if len(pts) >= 2:
        perto = np.max(np.abs(pts - (e0, n0)), axis=1) < janela * 0.75
        segs, atual = [], []
        for p_, ok in zip(pts, perto):              # só os troços dentro da janela
            if ok:
                atual.append(P(*p_))
            elif atual:
                segs.append(atual)
                atual = []
        if atual:
            segs.append(atual)
        for s in segs:
            if len(s) >= 2:
                dp.line(s, fill=(255, 255, 255, 60), width=max(5, int(7 * k)), joint="curve")
                dp.line(s, fill=(120, 190, 255, 255), width=max(2, int(3 * k)), joint="curve")
    caixa = (ax0, ay0, ax1, ay1)
    tela.alpha_composite(percurso.crop(caixa), (ax0, ay0))
    for ev in tr.eventos[: nav.get("n_ev", None)]:
        x, y = P(ev["e"], ev["n"])
        if ax0 <= x <= ax1 and ay0 <= y <= ay1:
            r = int(4 * k)
            d.ellipse([x - r, y - r, x + r, y + r], fill=COR_EVENTO.get(ev["nivel"], P_AMBAR) + (255,),
                      outline=(0, 0, 0, 255))
    # o carro: seta no rumo
    if rumo is not None:
        c, s = math.cos(rumo), math.sin(rumo)
        L, Wd = 9 * k, 6 * k
        pts_s = [(cxp + L * c, cyp - L * s), (cxp - L * 0.6 * c - Wd * s, cyp + L * 0.6 * s - Wd * c),
                 (cxp - L * 0.25 * c, cyp + L * 0.25 * s), (cxp - L * 0.6 * c + Wd * s, cyp + L * 0.6 * s + Wd * c)]
        d.polygon(pts_s, fill=UA_VERDE + (255,), outline=(0, 0, 0, 255))
    else:
        r = int(5 * k)
        d.ellipse([cxp - r, cyp - r, cxp + r, cyp + r], fill=UA_VERDE + (255,))
    # norte, escala, distância percorrida
    f_pq = _fonte(int(10 * k))
    d.text((ax1, ay0), "N ↑", font=_fonte(int(10 * k), True), fill=P_BRANCO, anchor="ra")
    barra = 50.0 * esc
    yb = ph - int(14 * k)
    d.line([(ax0, yb), (ax0 + barra, yb)], fill=P_BRANCO, width=max(1, int(2 * k)))
    d.text((ax0 + barra + int(5 * k), yb), "50 m", font=f_pq, fill=P_TEXTO2, anchor="lm")
    comp = nav.get("comprimento")
    if comp is not None:
        txt = f"{comp / 1000:.2f} km" if comp >= 1000 else f"{comp:.0f} m"
        nev = len(tr.eventos[: nav.get("n_ev", None)])
        d.text((ax1, yb), f"{txt} · {nev} avisos", font=f_pq, fill=P_TEXTO2, anchor="rm")
    _colar(img, tela, W - pw - int(12 * k), H - ph - int(12 * k))
    return W - pw - int(12 * k), H - ph - int(12 * k), W, H


# ================================ estacionamento ================================
def estacionamento(img, est, e):
    """Cartão do assistente de estacionamento (no lugar da vista de cima)."""
    from PIL import ImageDraw
    if not est or not est.get("ativo"):
        return
    H, W = img.shape[:2]
    k = max(e, 0.72)
    pw, ph = int(230 * k), int(352 * k)
    tela = _cartao(pw, ph, k, "ESTACIONAMENTO")
    d = ImageDraw.Draw(tela)
    pad = int(12 * k)
    larg, xb = est["largura"], est["x_para_choques"]
    # zona: 4 m atrás do para-choques (para cima) e o carro em baixo
    alc, lado = 4.0, 2.6
    ax0, ax1 = pad, pw - pad - int(4 * k)
    ay0, ay_b = int(40 * k), ph - int(140 * k)        # ay_b = para-choques
    esc = min((ax1 - ax0) / (2 * lado), (ay_b - ay0) / alc)
    cxp = (ax0 + ax1) / 2

    def P(x, y):           # base_link (x frente, y esquerda) -> px: atrás = para cima;
        # vista de cima a olhar para trás, como a imagem da câmara: a esquerda do carro fica à direita
        return cxp + y * esc, ay_b + (x - xb) * esc

    # anéis de distância (do para-choques)
    for dist, cor in ((0.6, P_VERMELHO), (1.5, P_AMBAR), (3.0, UA_VERDE)):
        r = dist * esc
        d.arc([cxp - larg / 2 * esc - r, ay_b - r, cxp + larg / 2 * esc + r, ay_b + r], 180, 360,
              fill=cor + (70,), width=1)
    # setores: arcos grossos com a cor do nível (como os sensores dos carros de série)
    ang = {"direita": (180, 230), "centro": (235, 305), "esquerda": (310, 360)}   # ecrã: dir. do carro à esq.
    for s, (a0, a1) in ang.items():
        st = est["setores"][s]
        nivel = st["nivel"]
        cor = COR_NIVEL[nivel]
        dd = st["d"] if st["d"] is not None else 3.2
        r = min(max(dd, 0.25), 3.2) * esc
        alfa = 255 if nivel != "livre" else 90
        for rr, w in ((r, max(4, int(7 * k))),):
            d.arc([cxp - larg / 2 * esc - rr, ay_b - rr, cxp + larg / 2 * esc + rr, ay_b + rr], a0, a1,
                  fill=cor + (alfa,), width=w)
    # trajeto previsto (bordas do carro), com a cor do toque
    for lado_, borda in (est.get("trajeto") or {}).items():
        pts = [P(x, y) for x, y in borda if ay0 - 5 <= P(x, y)[1] <= ay_b + 2]
        if len(pts) >= 2:
            d.line(pts, fill=(255, 255, 255, 170), width=max(1, int(2 * k)))
    # obstáculos
    pts = est.get("pontos")
    if pts is not None and len(pts):
        est_m = est.get("estimados")
        r = max(1.5, 2.2 * k)
        for (x, y), estim in zip(pts, est_m if est_m is not None else [False] * len(pts)):
            px, py = P(x, y)
            if ax0 <= px <= ax1 and ay0 <= py <= ay_b:
                d.ellipse([px - r, py - r, px + r, py + r],
                          fill=(255, 255, 255, 110) if estim else (255, 255, 255, 240))
    # o carro (traseira para cima)
    cw, cl = larg * esc, 1.6 * esc
    d.rounded_rectangle([cxp - cw / 2, ay_b, cxp + cw / 2, ay_b + cl], radius=int(6 * k),
                        fill=(235, 235, 235, 255))
    d.rounded_rectangle([cxp - cw / 2 + 3, ay_b + 0.15 * cl, cxp + cw / 2 - 3, ay_b + 0.4 * cl],
                        radius=int(2 * k), fill=(60, 60, 60, 255))
    # texto: distância ao toque e nível
    f_big, f_lab, f_pq = _fonte(int(24 * k), True), _fonte(int(12 * k)), _fonte(int(10 * k))
    y = ay_b + cl + int(8 * k)
    nivel = est.get("nivel", "livre")
    cor = COR_NIVEL[nivel] if nivel != "livre" else P_BRANCO
    dt = est.get("d_toque")
    dmin = est.get("d_min")
    if nivel == "vermelho":
        txt = "PARE"
    elif dmin is not None:
        txt = f"{dmin:.1f} m"
    else:
        txt = "livre"
    d.text((pad + int(4 * k), y), txt, font=f_big, fill=cor)
    det = []
    if dt is not None:
        det.append(("~" if est.get("toque_estimado") else "") + f"toca a {dt:.1f} m")
    dirc = est.get("direcao")
    if dirc is not None and abs(math.degrees(dirc)) > 1.0:
        det.append(f"volante {'esq' if dirc > 0 else 'dir'} {abs(math.degrees(dirc)):.0f}°")
    if det:
        d.text((pad + int(4 * k), y + int(32 * k)), "  ·  ".join(det), font=f_lab, fill=P_TEXTO2)
    fontes = est.get("fontes") or []
    nomes = {"camara": "câmara", "lidar": "LiDAR"}
    d.text((pad + int(4 * k), y + int(52 * k)),
           "obstáculos: " + (" + ".join(nomes[f] for f in fontes) if fontes else "nenhum"),
           font=f_pq, fill=P_CINZA)
    # bip: ondas a sair do altifalante, mais quanto mais perto
    bip = est.get("bip")
    if bip is not None:
        xs, ys = pw - pad - int(40 * k), y + int(12 * k)
        d.polygon([(xs, ys - 5 * k), (xs + 6 * k, ys - 5 * k), (xs + 13 * k, ys - 11 * k),
                   (xs + 13 * k, ys + 11 * k), (xs + 6 * k, ys + 5 * k), (xs, ys + 5 * k)], fill=cor)
        n = {"verde": 1, "amarelo": 2, "vermelho": 3}.get(nivel, 0)
        for i in range(n):
            r = (8 + 6 * i) * k
            d.arc([xs + 10 * k - r, ys - r, xs + 10 * k + r, ys + r], -45, 45, fill=cor,
                  width=max(1, int(2 * k)))
    _colar(img, tela, W - pw - int(12 * k), int(12 * k))
    if nivel == "vermelho":
        cv2.rectangle(img, (0, 0), (W - 1, H - 1), (50, 50, 240), max(4, int(6 * e)))
    return W - pw - int(12 * k), int(12 * k), W, int(12 * k) + ph


def guias_dinamicas(img, est, g, f, camara_xy):
    """Linhas-guia na imagem: as bordas do trajeto previsto (curvam com o volante), com as
    cores dos níveis pela distância ao para-choques, e traços transversais a 0,6/1,5/3 m."""
    from .linhas import horizonte_em, veic_para_img
    if not est or not est.get("ativo") or not est.get("trajeto"):
        return
    H = img.shape[0]
    cx, cy = camara_xy
    esp = max(2, int(3 * H / 720))

    def img_pt(x, y):
        X, Y = cx - x, cy - y
        if X < 0.5:
            return None
        u, v = veic_para_img(X, Y, g)
        if not (np.isfinite(u) and np.isfinite(v)) or v <= horizonte_em(u, g) + 2:
            return None
        return int(u * f), int(v * f)

    limites = ((0.0, 0.6, (50, 50, 240)), (0.6, 1.5, (0, 170, 255)), (1.5, 3.0, (90, 200, 60)),
               (3.0, 5.0, (200, 200, 200)))
    bordas = est["trajeto"]
    camada = img.copy()
    for lado, borda in bordas.items():
        # distância percorrida ao longo da borda (passo constante na construção)
        s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(borda, axis=0).T))]
        for s0, s1, cor in limites:
            m = (s >= s0) & (s <= s1)
            pts = [img_pt(x, y) for x, y in borda[m]]
            pts = [p for p in pts if p is not None and -img.shape[1] < p[0] < 2 * img.shape[1]
                   and 0 <= p[1] <= H]
            if len(pts) >= 2:
                cv2.polylines(camada, [np.array(pts, np.int32)], False, cor, esp, cv2.LINE_AA)
    for s_t, cor in ((0.6, (50, 50, 240)), (1.5, (0, 170, 255)), (3.0, (90, 200, 60))):
        a, b = [bordas[l][min(int(round(s_t / 0.05)), len(bordas[l]) - 1)] for l in ("esquerda", "direita")]
        pa, pb = img_pt(*a), img_pt(*b)
        if pa and pb:
            cv2.line(camada, pa, pb, cor, max(1, esp - 1), cv2.LINE_AA)
    cv2.addWeighted(camada, 0.8, img, 0.2, 0, dst=img)


# ================================ manobras (Frenet) ================================
def candidatas_no_radar(d, man, P, k, camara_xy):
    """Desenha as candidatas (base_link) na vista de cima já aberta (P = função de px)."""
    if not man or not man.get("ativo"):
        return
    cx, cy = camara_xy
    esc = man.get("escolhida")
    for c in man["candidatas"]:
        pts = [P(cx - x, cy - y) for x, y in zip(c["x"], c["y"])]
        if c is esc:
            continue
        if c["valida"]:
            d.line(pts, fill=(255, 255, 255, 120), width=max(1, int(2 * k)))
        else:
            for i in range(0, len(pts) - 1, 2):
                d.line([pts[i], pts[i + 1]], fill=P_VERMELHO + (200,), width=max(1, int(2 * k)))
    if esc is not None:
        pts = [P(cx - x, cy - y) for x, y in zip(esc["x"], esc["y"])]
        d.line(pts, fill=UA_VERDE + (255,), width=max(3, int(4 * k)), joint="curve")
