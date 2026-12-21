"""
calibrar_montagem.py — mede a pose da câmara e do Velodyne no carro a partir de uma volta
gravada com os três sensores, sem alvos de calibração. Correr sempre que se remontem.

  python tools/calibrar_montagem.py data/bags_ros2/<bag>

Velodyne   inclinação e altura: o plano do chão atrás do carro. Guinada: a direção em que o carro
           anda em linha reta, por alinhamento de nuvens (ICP 2D).
Câmara     a tinta da estrada reflete mais no LiDAR e é clara na imagem: a pose certa é a que põe
           os pontos de tinta do LiDAR em cima da tinta da imagem. Duas medidas independentes
           ajudam: a direção de marcha vista na imagem (matriz essencial) e o rolamento das
           arestas verticais (postes, prédios).
Não se medem (ficam os do URDF): x e y do Velodyne, de que a posição da câmara depende.

No fim repete o ajuste com metade das imagens de cada vez: a diferença entre as metades é a
incerteza. Escreve as linhas para o .env, a entrada para percecao/montagem.py e uma imagem de
verificação (os pontos vermelhos têm de cair em cima da tinta da estrada).
"""
import argparse
import math
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from percecao.fontes import Fonte, gravar_imagem  # noqa: E402
from percecao.lidar_g04 import _rpy_para_matriz, tf_velodyne, voltas_do_bag  # noqa: E402

F, CX, CY = 640 / math.tan(math.radians(33.0)), 640.0, 360.0       # 1280 px, 66 graus
K = np.array([[F, 0, CX], [0, F, CY], [0, 0, 1.0]])


# ------------------------------------------------------------------ dados
def ler_navegacao(fonte):
    """(t, velocidade, rumo contínuo) da navegação do bag, no relógio da fonte."""
    if fonte.pose is None or fonte.velocidade is None:
        sys.exit("O bag não tem velocidade e rumo do G7: não dá para medir as guinadas.")
    p = fonte.pose[np.isfinite(fonte.pose[:, 3])]
    t = p[:, 0]
    return t, np.interp(t, fonte.velocidade[:, 0], fonte.velocidade[:, 1]), np.unwrap(p[:, 3])


def escolher(fonte, nav):
    """Imagens com o carro devagar em sítios diferentes, e troços retos a andar."""
    t, v, r = nav
    ti = fonte.tempos
    vi, ri = np.interp(ti, t, v), np.interp(ti, t, r)
    dentro = (ti > t[0]) & (ti < t[-1])
    s = np.cumsum(np.abs(vi) * np.gradient(ti))
    devagar, ult = [], None
    for k in range(10, len(ti) - 10):
        if dentro[k] and np.abs(vi[k - 5:k + 5]).max() < 3.5:
            if ult is None or s[k] - ult[0] > 1.5 or abs(ri[k] - ult[1]) > 0.15:
                devagar.append(k)
                ult = (s[k], ri[k])
    retos = [k for k in range(10, len(ti) - 10)
             if dentro[k] and vi[k] > 5 and abs(ri[k + 4] - ri[k]) < 0.012]
    return devagar[::max(1, len(devagar) // 150)], retos[::max(1, len(retos) // 150)]


# ------------------------------------------------------------------ Velodyne
def plano_do_chao(p, rng):
    g = p[(np.abs(p[:, 2]) < 0.6) & (p[:, 0] < -2.5) & (p[:, 0] > -11) & (np.abs(p[:, 1]) < 4)]
    if len(g) < 300:
        return None
    melhor = None
    for _ in range(150):
        a = g[rng.choice(len(g), 3, replace=False)]
        n = np.cross(a[1] - a[0], a[2] - a[0])
        q = np.linalg.norm(n)
        if q < 0.3 or abs(n[2]) / q < 0.98:
            continue
        n = n / q * np.sign(n[2])
        d = np.abs((g - a[0]) @ n) < 0.03
        if melhor is None or d.sum() > melhor.sum():
            melhor = d
    if melhor is None:
        return None
    c = g[melhor].mean(0)
    n = np.linalg.svd(g[melhor] - c, full_matrices=False)[2][2]
    return n * np.sign(n[2]), c


def direcao_do_movimento(a, b, v, dt):
    """Ângulo (graus) do deslocamento b -> a no plano, por ICP 2D; None se não alinhar."""
    from scipy.spatial import cKDTree
    arv, melhor = cKDTree(a), None
    for g0 in (-20, 0, 20):
        th, tr = 0.0, v * dt * np.array([math.cos(math.radians(g0)), math.sin(math.radians(g0))])
        for it in range(30):
            c, s = math.cos(th), math.sin(th)
            d, i = arv.query(b @ np.array([[c, s], [-s, c]]) + tr)
            ok = d < max(0.25, 1.2 * 0.85 ** it)
            A, B = b[ok], a[i[ok]]
            if len(A) < 100:
                break
            ma, mb = A.mean(0), B.mean(0)
            H = (A - ma).T @ (B - mb)
            th = math.atan2(H[0, 1] - H[1, 0], H[0, 0] + H[1, 1])
            c, s = math.cos(th), math.sin(th)
            tr = mb - ma @ np.array([[c, s], [-s, c]])
        n = float((d < 0.2).mean())
        if melhor is None or n > melhor[0]:
            melhor = (n, th, tr)
    n, th, tr = melhor
    if n < 0.65 or abs(np.hypot(*tr) / dt - v) > 0.12 * v or abs(math.degrees(th)) > 0.4:
        return None
    return math.degrees(math.atan2(tr[1], tr[0]))


def calibrar_velodyne(voltas, nav, R0, t0):
    """(R, t) do Velodyne no base_footprint. voltas = [(t, xyz)]."""
    rng = np.random.default_rng(0)
    t, v, r = nav
    normais, alturas, direcoes = [], [], []
    for tv, xyz in voltas[::12]:
        q = plano_do_chao(xyz @ R0.T + t0, rng)
        if q is not None:
            normais.append(q[0])
            alturas.append((t0 - q[1]) @ q[0])
    n = np.median(normais, 0)
    n /= np.linalg.norm(n)
    eixo = np.cross(n, [0, 0, 1])
    s = np.linalg.norm(eixo)
    Rn = cv2.Rodrigues(eixo / max(s, 1e-9) * math.asin(min(s, 1.0)))[0]

    def fatia(xyz):
        p = xyz @ (Rn @ R0).T
        d = np.hypot(p[:, 0], p[:, 1])
        p = p[(p[:, 2] > -1.2) & (p[:, 2] < 0.8) & (d > 2.6) & (d < 35), :2]
        return p[np.unique(np.round(p / 0.1), axis=0, return_index=True)[1]]
    retas = [i for i in range(len(voltas) - 3)
             if voltas[i + 3][0] - voltas[i][0] < 0.4 and np.interp(voltas[i][0], t, v) > 4
             and abs(np.interp(voltas[i + 3][0], t, r) - np.interp(voltas[i][0], t, r)) < 0.008]
    for i in retas[::max(1, len(retas) // 150)]:
        (ta, a), (tb, b) = voltas[i], voltas[i + 3]
        g = direcao_do_movimento(fatia(a), fatia(b), float(np.interp(ta, t, v)), tb - ta)
        if g is not None:
            direcoes.append(g)
    if len(direcoes) < 8:
        sys.exit("Poucos troços retos com o LiDAR: não dá para medir a guinada do Velodyne.")
    g = float(np.median(direcoes))
    print(f"Velodyne: chão {len(normais)} voltas, {len(direcoes)} troços retos, correção da guinada "
          f"{-g:+.1f} graus (dispersão {np.median(np.abs(np.array(direcoes) - g)):.1f}), altura {np.median(alturas):.2f} m")
    return _rpy_para_matriz(0, 0, math.radians(-g)) @ Rn @ R0, np.array([t0[0], t0[1], np.median(alturas)])


# ------------------------------------------------------------------ câmara
def rolamento_das_verticais(imagens):
    """Rolamento (graus) que melhor explica as arestas quase verticais."""
    from scipy.optimize import minimize
    S = []
    for im in imagens:
        s = cv2.createLineSegmentDetector().detect(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))[0]
        if s is None:
            continue
        s = s.reshape(-1, 4)
        d = s[:, 2:] - s[:, :2]
        S.append(s[(np.hypot(*d.T) > 45) & (np.degrees(np.arctan2(np.abs(d[:, 0]), np.abs(d[:, 1]))) < 22)])
    S = np.vstack(S)
    d, m = S[:, 2:] - S[:, :2], (S[:, 2:] + S[:, :2]) / 2
    n = np.hypot(*d.T)

    def custo(x):
        r, p = np.radians(x)
        up = (-math.sin(r) * math.cos(p), -math.cos(r) * math.cos(p), -math.sin(p))
        a, b = (m[:, 0] - CX) / F, (m[:, 1] - CY) / F
        e = np.c_[up[0] - a * up[2], up[1] - b * up[2]]
        e /= np.hypot(*e.T)[:, None]
        an = np.degrees(np.arcsin(np.clip((e[:, 0] * d[:, 1] - e[:, 1] * d[:, 0]) / n, -1, 1)))
        return -(n * np.exp(-(an / 1.2) ** 2)).sum() / n.sum()
    x0 = min((custo((r, p)), r, p) for r in range(-12, 13) for p in range(0, 17, 2))[1:]
    return float(minimize(custo, x0, method="Nelder-Mead").x[0])


def ponto_de_fuga(ler, ks, passos=7):
    """(u, v, dispersão em u, n) do ponto de onde a cena se afasta a andar em frente: a direção da
    translação entre imagens, pela matriz essencial (não precisa do INS)."""
    D = []
    for k in ks:
        g = [cv2.cvtColor(ler(k + j), cv2.COLOR_BGR2GRAY) for j in range(passos + 1)]
        masc = np.full(g[0].shape, 255, np.uint8)
        masc[660:] = 0
        a = cv2.goodFeaturesToTrack(g[0], 600, 0.005, 8, mask=masc)
        if a is None:
            continue
        q, ok = a, np.ones(len(a), bool)
        for x, y in zip(g[:-1], g[1:]):
            q2, s, _ = cv2.calcOpticalFlowPyrLK(x, y, q, None, winSize=(21, 21), maxLevel=3)
            volta = cv2.calcOpticalFlowPyrLK(y, x, q2, None, winSize=(21, 21), maxLevel=3)[0]
            ok &= (s.ravel() > 0) & (np.abs(volta - q).max((1, 2)) < 0.7)
            q = q2
        if ok.sum() < 60:
            continue
        E, m = cv2.findEssentialMat(a[ok], q[ok], K, cv2.USAC_MAGSAC, 0.999, 0.8)
        if E is None or E.shape != (3, 3):
            continue
        n, R, t, _ = cv2.recoverPose(E, a[ok], q[ok], K, mask=m)
        t = t.ravel()
        if n > 40 and abs(t[2]) > 0.8 and np.linalg.norm(cv2.Rodrigues(R)[0]) < 0.035:
            D.append((CX + F * t[0] / t[2], CY + F * t[1] / t[2]))
    D = np.array(D)
    u, v = np.median(D, 0)
    return float(u), float(v), float(np.median(np.abs(D[:, 0] - u))), len(D)


def projetar(P, x):
    """x = (guinada, inclinação, rolamento em rad, x, y, z) da câmara; P no base_footprint.
    Devolve (u, v, distância)."""
    a = (P - x[3:6]) * (-1, -1, 1) @ _rpy_para_matriz(x[2], x[1], x[0])
    f = np.maximum(a[:, 0], 1e-3)
    return CX - F * a[:, 1] / f, CY - F * a[:, 2] / f, a[:, 0]


def tinta(im):
    """Distância (px, meia resolução) de cada pixel à tinta da estrada; None se não houver."""
    g = cv2.GaussianBlur(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    fundo = cv2.medianBlur(cv2.resize(g, (320, 180)), 21).repeat(4, 0).repeat(4, 1)
    m = cv2.morphologyEx(((cv2.subtract(g, fundo) > 28) & (g > 110)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3)))
    if not 0.003 < m[250:].mean() < 0.18:
        return None
    return np.minimum(cv2.distanceTransform(1 - m, cv2.DIST_L2, 3), 60)[::2, ::2].astype(np.float32)


def pontos_do_chao(P, anel, refl):
    """(pontos do chão, tinta?): a refletividade de cada anel comparada com a vizinhança."""
    from scipy.ndimage import median_filter
    ok = (np.abs(P[:, 2]) < 0.12) & (P[:, 0] < -2.5) & (P[:, 0] > -16) & (np.abs(P[:, 1]) < 9)
    P, anel, refl = P[ok], anel[ok], refl[ok].astype(float)
    Q, Z = [np.zeros((0, 3))], [np.zeros(0)]
    for a in range(16):
        i = np.flatnonzero(anel == a)
        if len(i) < 60:
            continue
        i = i[np.argsort(np.arctan2(P[i, 1], -P[i, 0]))]
        z = np.clip(refl[i] - median_filter(refl[i], 41), -10, 40)
        if z.std() > 2.5:
            Q.append(P[i])
            Z.append((z - z.mean()) / z.std())
    return np.vstack(Q), np.concatenate(Z)


def ajustar_camara(cenas, foe, rol, n=2500):
    """Pose da câmara que põe a tinta do LiDAR na tinta da imagem. cenas = [(mapa da tinta,
    pontos, z da refletividade)]. Devolve (pose, fração de acertos acima do acaso)."""
    from scipy.optimize import minimize
    rng = np.random.default_rng(0)
    P, W, I = [], [], []
    for k, (_, p, z) in enumerate(cenas):
        a, b = np.flatnonzero(z > 1.6), np.flatnonzero(z < 0.3)
        b = rng.choice(b, min(len(a), len(b)), replace=False)      # asfalto: não pode cair na tinta
        P += [p[a], p[b]]
        W += [np.ones(len(a)), -np.ones(len(b))]
        I += [np.full(len(a) + len(b), k)]
    P, W, I, D = np.vstack(P), np.concatenate(W), np.concatenate(I), np.array([c[0] for c in cenas])

    def acerto(x, s):
        u, v, _ = projetar(P, x)
        ok = (u > 1) & (u < 1278) & (v > 1) & (v < 718)
        d = D[I[ok], (v[ok] / 2).astype(int), (u[ok] / 2).astype(int)]
        m = max(int((W[ok] > 0).sum()), 1)
        return float((np.exp(-d * d / (2 * s * s)) * W[ok]).sum() / m * min(1.0, m / (0.35 * (W > 0).sum())))

    def penal(x):
        a = _rpy_para_matriz(x[2], x[1], x[0])[0]                  # para onde fica "a direito"
        u, v = CX - F * a[1] / a[0], CY - F * a[2] / a[0]
        return 0.004 * (((math.degrees(x[2]) - rol) / 1.5) ** 2 + ((u - foe[0]) / 12) ** 2 + ((v - foe[1]) / 12) ** 2)
    g = math.pi / 180
    lo, hi = np.array([-20 * g, 0, (rol - 2) * g, -1.7, -1, 1.2]), np.array([20 * g, 16 * g, (rol + 2) * g, 0, 1, 2.0])
    lo[0], hi[0] = math.atan((foe[0] - CX) / F) - 4 * g, math.atan((foe[0] - CX) / F) + 4 * g
    X = sorted((rng.uniform(lo, hi) for _ in range(n)), key=lambda x: penal(x) - acerto(x, 16))[:8]
    esc, melhor = np.array([g, g, g, 0.12, 0.12, 0.05]), None
    for x in X:
        for s in (14, 8, 5):
            q = x / esc
            o = minimize(lambda q, s=s: penal(q * esc) - acerto(q * esc, s), q, method="Nelder-Mead",
                         options=dict(initial_simplex=np.vstack([q, q + np.eye(6)]), maxfev=400))
            x = o.x * esc
        if melhor is None or o.fun < melhor[0]:
            melhor = (o.fun, x)
    return melhor[1], acerto(melhor[1], 5)


# ------------------------------------------------------------------ principal
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bag")
    ap.add_argument("--saida", default=os.path.join("resultados", "montagem.jpg"))
    a = ap.parse_args()
    fonte = Fonte(a.bag)
    if (fonte.largura, fonte.altura) != (1280, 720):
        sys.exit("Só para gravações a 1280x720 (usb_cam).")
    nav = ler_navegacao(fonte)
    devagar, retos = escolher(fonte, nav)
    alvo = fonte.tempos[devagar]
    voltas, pares = [], {}
    for t, xyz, anel, refl in voltas_do_bag(a.bag, absoluto=True, intensidade=True):
        voltas.append((t, xyz))
        j = int(np.argmin(np.abs(alvo - (t - 0.05))))            # meio da volta do LiDAR
        d = abs(alvo[j] - (t - 0.05))
        if d < 0.055 and (j not in pares or d < pares[j][0]):
            pares[j] = (d, xyz, anel, refl)
    if len(pares) < 10:
        sys.exit("O bag tem poucas imagens com o carro devagar e o Velodyne a funcionar.")
    R, tv = calibrar_velodyne(voltas, nav, *tf_velodyne())

    ordem = sorted(pares)
    imagens = [fonte.ler(devagar[j]) for j in ordem]
    rol = rolamento_das_verticais(imagens[::3])
    foe = ponto_de_fuga(fonte.ler, retos)
    print(f"Câmara: rolamento {rol:.1f} graus (verticais); direção de marcha em u, v = {foe[0]:.0f}, {foe[1]:.0f} "
          f"({foe[3]} pares de imagens)")
    cenas, vistas = [], []
    for j, im in zip(ordem, imagens):
        d, (p, z) = tinta(im), pontos_do_chao(pares[j][1] @ R.T + tv, *pares[j][2:])
        if d is not None and (z > 1.6).sum() >= 15:
            cenas.append((d, p, z))
            vistas.append(im)
    if len(cenas) < 10:
        sys.exit("Poucas imagens com tinta na estrada ao alcance do LiDAR: não dá para medir a câmara.")
    x, nota = ajustar_camara(cenas, foe, rol)
    m1, m2 = (ajustar_camara(cenas[i::2], foe, rol, 1500)[0] for i in (0, 1))
    dif = np.abs(m1 - m2)
    print(f"{len(cenas)} imagens com tinta; acerto {nota:.2f} (acaso = 0; bom acima de 0,3). Diferença entre metades: "
          f"{np.degrees(dif[:3]).max():.1f} graus, {dif[3:].max() * 100:.0f} cm")

    quadros, usados = [], []
    for i in np.argsort([-(c[2] > 1.6).sum() for c in cenas]):
        if len(quadros) < 4 and all(abs(i - q) > 5 for q in usados):
            usados.append(i)
            im = vistas[i].copy()
            u, v, _ = projetar(cenas[i][1], x)
            for uu, vv, z in zip(u, v, cenas[i][2]):
                if 0 <= uu < 1280 and 0 <= vv < 720:
                    cv2.circle(im, (int(uu), int(vv)), 3, (0, 0, 255) if z > 1.2 else (200, 120, 0), -1)
            quadros.append(im)
    quadros += [np.zeros_like(quadros[0])] * (4 - len(quadros))
    os.makedirs(os.path.dirname(a.saida) or ".", exist_ok=True)
    gravar_imagem(a.saida, cv2.resize(np.vstack([np.hstack(quadros[:2]), np.hstack(quadros[2:])]), None, fx=0.6, fy=0.6))

    vr = (math.atan2(R[2, 1], R[2, 2]), math.asin(-R[2, 0]), math.atan2(R[1, 0], R[0, 0]))
    cam = dict(x=x[3], y=x[4], z=x[5], roll=x[2], pitch=x[1], yaw=math.pi + x[0])
    vel = dict(zip(("x", "y", "z", "roll", "pitch", "yaw"), (tv[0], tv[1], tv[2] - 0.305, *vr)))
    print(f"\nCâmara: x {x[3]:.2f}, y {x[4]:.2f}, z {x[5]:.2f} m; guinada {math.degrees(x[0]):.1f}, inclinação "
          f"{math.degrees(x[1]):.1f}, rolamento {math.degrees(x[2]):.1f} graus\n\n# .env")
    for pref, d in (("CAM", cam), ("VELO", vel)):
        for k, val in d.items():
            print(f"{pref}_{k.upper()}={val:.4f}")
    print("\n# percecao/montagem.py (MONTAGENS, com a data do bag)\ndict(camara=dict("
          + ", ".join(f"{k}={v:.4f}" for k, v in cam.items()) + "),\n     velodyne=dict(xyz=(%.3f, %.3f, %.3f), "
          "rpy=(%.4f, %.4f, %.4f)))" % tuple(vel.values()))
    print(f"\nVerificação: {a.saida}")


if __name__ == "__main__":
    main()
