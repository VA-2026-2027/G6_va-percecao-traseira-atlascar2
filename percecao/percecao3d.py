"""
percecao3d.py — perceção 3D (RGB-D) para apoio ao estacionamento, com Open3D.

Pipeline das teses do ATLASCAR:
  1) VOXEL GRID            (voxel_down_sample)
  2) PLANO DO CHÃO (RANSAC)(segment_plane) -> separa chão de obstáculos
  3) SEGMENTAÇÃO           (cluster_dbscan) -> obstáculos
  4) LUGAR DE ESTACIONAMENTO -> verifica se uma zona do chão atrás do carro está LIVRE

A nuvem vem no referencial ÓTICO da câmara (como a de profundidade.nuvem_de_profundidade):
x para a direita da imagem, y para baixo, z para a frente da câmara. Como a câmara está
inclinada, o lugar define-se em relação ao CHÃO encontrado no passo 2, não aos eixos da
câmara: posição lateral e distância medidas ao longo do chão, e altura acima dele.

  roi_lugar = [lat_min, lat_max, dist_min, dist_max] (m)
      lat  = para a direita da IMAGEM (numa câmara traseira, a esquerda do carro)
      dist = ao longo do chão, a partir da vertical da câmara
  altura_obst = (h_min, h_max): só contam pontos entre estas alturas acima do chão

Uso:
  from percecao import percecao3d
  s = percecao3d.analisar('demo')                 # cena sintética
  s = percecao3d.analisar('nuvem.ply')            # ficheiro
  s = percecao3d.analisar({'depth': D, 'K': K})   # profundidade + intrínsecos
  s = percecao3d.analisar(pontos_Nx3)             # array numpy
"""
import numpy as np
import open3d as o3d

CFG = dict(voxel=0.10, dist_chao=0.08, max_dist=20.0,
           min_pts_cluster=30, dist_cluster=0.5,
           # por omissão: um lugar de 2,5 x 5 m logo atrás do carro, a partir de 2,5 m (com a
           # câmara no tejadilho a ~1,45 m e inclinada ~8°, o chão só aparece a ~2,4 m)
           roi_lugar=None, altura_obst=(0.15, 2.0), max_pts_livre=40, mostrar=True)
ROI_OMISSAO = [-1.25, 1.25, 2.5, 7.5]


def referencial_do_chao(plano):
    """A partir do plano ax+by+cz+d=0 (RANSAC), devolve (n, f, r, h0): normal unitária a
    apontar para a câmara, direção 'para a frente' e 'para a direita' ao longo do chão e
    a altura da câmara acima do chão (m)."""
    a, b, c, d = plano
    n = np.array([a, b, c], float)
    k = np.linalg.norm(n)
    n, d = n / k, d / k
    if d < 0:                                   # a câmara (origem) fica do lado positivo
        n, d = -n, -d
    f = np.array([0.0, 0.0, 1.0]) - n[2] * n    # eixo ótico projetado no chão
    f /= np.linalg.norm(f)
    r = np.cross(f, n)                          # perpendicular, no chão
    if r[0] < 0:                                # para a direita da imagem (x ótico)
        r = -r
    return n, f, r, d


def analisar(entrada, cfg=None):
    c = dict(CFG)
    if cfg:
        c.update(cfg)
    eh_demo = isinstance(entrada, str) and entrada.lower() == "demo"
    if eh_demo and c["roi_lugar"] is None:
        c["roi_lugar"] = [0.5, 3.5, 5.2, 6.8]    # o espaço vazio entre os dois carros da demo

    pc = _obter_nuvem(entrada)

    # 1) voxel + distância
    pc = pc.voxel_down_sample(c["voxel"])
    pts = np.asarray(pc.points)
    if len(pts):
        d = np.linalg.norm(pts, axis=1)
        pc = pc.select_by_index(np.where(d <= c["max_dist"])[0])

    # 2) plano do chão (RANSAC)
    plano, idx_chao = pc.segment_plane(c["dist_chao"], ransac_n=3, num_iterations=1000)
    obst = pc.select_by_index(idx_chao, invert=True)
    chao = pc.select_by_index(idx_chao)
    n, f, r, altura_cam = referencial_do_chao(plano)

    # 3) clustering de obstáculos
    obstaculos = []
    L = np.asarray(obst.points)
    if len(L):
        lab = np.array(obst.cluster_dbscan(eps=c["dist_cluster"],
                                           min_points=c["min_pts_cluster"]))
        for cl in range(lab.max() + 1 if lab.size else 0):
            P = L[lab == cl]
            if len(P) < c["min_pts_cluster"]:
                continue
            obstaculos.append(dict(centro=P.mean(0).tolist(),
                                   bbox=np.concatenate([P.min(0), P.max(0)]).tolist(),
                                   n=len(P), dist=float((P @ f).min()), lat=float(np.median(P @ r))))

    # 4) lugar de estacionamento: pontos de obstáculo dentro da zona do chão e da faixa de altura
    roi = list(c["roi_lugar"] or ROI_OMISSAO)
    h0, h1 = c["altura_obst"]
    n_roi = 0
    if len(L):
        lat, dist, h = L @ r, L @ f, L @ n + altura_cam
        dentro = ((lat >= roi[0]) & (lat <= roi[1]) & (dist >= roi[2]) & (dist <= roi[3]) &
                  (h >= h0) & (h <= h1))
        n_roi = int(dentro.sum())
    livre = n_roi <= c["max_pts_livre"]

    print(f"percecao3d: chão a {altura_cam:.2f} m da câmara | {len(obstaculos)} obstaculos | "
          f"lugar tem {n_roi} pontos -> {'LIVRE' if livre else 'OCUPADO'}")

    if c["mostrar"]:
        _desenhar(chao, obst, obstaculos, _cantos_roi(roi, (h0, h1), n, f, r, altura_cam), livre)

    return dict(plano=plano, altura_camara=altura_cam, nuvem_obst=obst, obstaculos=obstaculos,
                lugar_livre=livre, roi=roi, n_pontos_roi=n_roi)


def _cantos_roi(roi, alturas, n, f, r, altura_cam):
    """Os 8 cantos da zona do lugar, no referencial da câmara (para desenhar)."""
    return [la * r + di * f + (h - altura_cam) * n
            for h in alturas for di in roi[2:4] for la in roi[0:2]]


# ------------------------- entrada -------------------------
def _obter_nuvem(entrada):
    if isinstance(entrada, o3d.geometry.PointCloud):
        return entrada
    if isinstance(entrada, str):
        if entrada.lower() == "demo":
            return _nuvem_demo()
        return o3d.io.read_point_cloud(entrada)
    if isinstance(entrada, dict) and "depth" in entrada and "K" in entrada:
        from .profundidade import nuvem_de_profundidade
        return _pc(nuvem_de_profundidade(entrada["depth"], entrada["K"]))
    if isinstance(entrada, np.ndarray):
        return _pc(entrada)
    raise ValueError("Entrada 3D não suportada (usa PointCloud, ficheiro, dict depth+K, array ou 'demo').")


def _pc(arr):
    pc = o3d.geometry.PointCloud()
    pc.points = o3d.utility.Vector3dVector(np.asarray(arr, dtype=np.float64))
    return pc


def _nuvem_demo():
    rng = np.random.default_rng(0)
    gx, gz = np.meshgrid(np.arange(-4, 6, 0.05), np.arange(0, 12, 0.05))
    # referencial ótico: y para baixo, chão 1,45 m abaixo da câmara
    chao = np.stack([gx.ravel(), 1.45 + 0.01 * rng.standard_normal(gx.size), gz.ravel()], 1)
    car1 = _caixa([2, 1.45, 3], [1.6, 1.4, 4.0], 1500, rng)
    car2 = _caixa([2, 1.45, 9], [1.6, 1.4, 4.0], 1500, rng)
    return _pc(np.vstack([chao, car1, car2]))


def _caixa(centro, dim, n, rng):
    P = (rng.random((n, 3)) - 0.5) * np.array(dim) + np.array(centro)
    P[:, 1] -= dim[1] / 2                      # assente no chão, a subir (y ótico para baixo)
    return P


# ------------------------- visualização -------------------------
def _desenhar(chao, obst, obstaculos, roi, livre):
    chao.paint_uniform_color([0.5, 0.5, 0.5])
    geoms = [chao]
    if len(np.asarray(obst.points)):
        obst.paint_uniform_color([1.0, 0.3, 0.3])
        geoms.append(obst)
    for o in obstaculos:
        geoms.append(_caixa_linhas(o["bbox"], [1, 1, 0]))
    geoms.append(_linhas_cantos(roi, [0, 1, 0] if livre else [1, 0, 0]))
    o3d.visualization.draw_geometries(geoms, window_name="Percecao 3D - estacionamento")


def _caixa_linhas(bbox, cor):
    mn, mx = bbox[:3], bbox[3:]
    V = [[x, y, z] for z in (mn[2], mx[2]) for y in (mn[1], mx[1]) for x in (mn[0], mx[0])]
    return _linhas_cantos(V, cor)


def _linhas_cantos(V, cor):
    """Caixa a partir de 8 cantos ordenados (x, depois y, depois z / lat, dist, altura)."""
    E = [[0, 1], [2, 3], [4, 5], [6, 7], [0, 2], [1, 3], [4, 6], [5, 7],
         [0, 4], [1, 5], [2, 6], [3, 7]]
    ls = o3d.geometry.LineSet(o3d.utility.Vector3dVector(np.asarray(V, float)),
                              o3d.utility.Vector2iVector(E))
    ls.colors = o3d.utility.Vector3dVector([cor] * len(E))
    return ls


if __name__ == "__main__":
    analisar("demo")
