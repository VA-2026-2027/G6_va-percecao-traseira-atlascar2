"""
conversao.py — resultado do Pipeline (dict Python) -> mensagens ROS 2 (nó 'percecao'),
e mensagens Agentes -> marcadores 3D (nó 'visualizador'). Parte 2: estacionamento,
manobras (candidatas em Frenet, trajetória escolhida) e a nuvem de obstáculos do G04.

Separado dos nós para se poder testar sem a câmara. Os tipos de mensagem são
importados aqui; os nós só chamam as funções. O inverso (mensagens -> dicionário para
o desenho) está em reconstrucao.py.
"""
import math

import numpy as np
from geometry_msgs.msg import Point, Point32, PoseStamped, Vector3
from nav_msgs.msg import Path
from std_msgs.msg import ColorRGBA
from va_percecao_msgs.msg import (Agente, Agentes, Aviso, Candidata, Estacionamento, EstadoSeguranca,
                                  LinhaFaixa, Manobras, Marcacao, Pavimento)
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose
from visualization_msgs.msg import Marker, MarkerArray

NAN = float("nan")
INF = float("inf")

CATEGORIA = {"veic": Agente.VEICULO, "duas_rodas": Agente.DUAS_RODAS,
             "peoes": Agente.PEAO, "sinais": Agente.SINAL}
NOME_PT = {"car": "carro", "truck": "camiao", "bus": "autocarro", "bicycle": "bicicleta",
           "motorcycle": "mota", "person": "peao", "stop sign": "STOP"}
# cores dos marcadores no rviz (r, g, b) — as mesmas do overlay
COR = {"veic": (0.12, 0.63, 1.0), "duas_rodas": (1.0, 0.5, 0.0), "peoes": (1.0, 0.9, 0.0)}
# tamanho aproximado no chão (comprimento, largura, altura) em m
from .grelha import TAMANHO  # noqa: E402  (o mesmo tamanho na grelha e no rviz)


def _f(v, padrao=NAN):
    return padrao if v is None else float(v)


def _get(gr, chave, i, padrao=None):
    lst = gr.get(chave)
    return lst[i] if lst is not None and i < len(lst) else padrao


def _faixa_carro(faixa_img, lado_carro):
    """'ego'/'img_esq'/'img_dir'/'fora' -> 'nossa'/'esquerda'/'direita'/'fora' (lado do CARRO)."""
    if faixa_img is None:
        return ""
    if faixa_img == "ego":
        return "nossa"
    if faixa_img in ("img_esq", "img_dir"):
        return lado_carro(faixa_img)
    return faixa_img


# ---------------------------------------------------------------------------
def agentes(res, header, lado_carro):
    msg = Agentes(header=header)
    for grupo, cat in CATEGORIA.items():
        gr = res.get(grupo) or {}
        for i, (x, y, w, h) in enumerate(gr.get("bb", [])):
            tipo = _get(gr, "tipo", i, "")
            a = Agente()
            a.categoria = cat
            a.classe = NOME_PT.get(tipo, str(tipo))
            oid = _get(gr, "id", i, -1)
            a.id = int(oid if oid is not None else -1)
            a.confianca = _f(_get(gr, "sc", i), 0.0)
            a.x, a.y, a.largura, a.altura = float(x), float(y), float(w), float(h)
            a.distancia = _f(_get(gr, "dist", i))
            a.lateral = _f(_get(gr, "lat", i))
            a.faixa = _faixa_carro(_get(gr, "faixa", i), lado_carro)
            a.cortada = bool(_get(gr, "cortada", i, False))
            a.ttc = _f(_get(gr, "ttc", i), INF)
            a.vel_aproximacao = _f(_get(gr, "vrel", i))
            a.movimento = _get(gr, "mov", i, "") or ""
            a.fonte_distancia = _get(gr, "fonte_dist", i, "") or ""
            conf = _get(gr, "confirmado", i)
            a.confirmado_lidar = -1 if conf is None else int(bool(conf))
            msg.agentes.append(a)
    return msg


def deteccoes(msg_agentes):
    """Versão normalizada (vision_msgs) — para quem só conhece tipos standard."""
    out = Detection2DArray(header=msg_agentes.header)
    for a in msg_agentes.agentes:
        d = Detection2D(header=msg_agentes.header)
        d.id = str(a.id) if a.id >= 0 else ""
        d.bbox.center.position.x = a.x + a.largura / 2.0
        d.bbox.center.position.y = a.y + a.altura / 2.0
        d.bbox.size_x, d.bbox.size_y = a.largura, a.altura
        hip = ObjectHypothesisWithPose()
        hip.hypothesis.class_id = f"{a.categoria}/{a.classe}"
        hip.hypothesis.score = a.confianca
        if math.isfinite(a.distancia):
            hip.pose.pose.position.x = a.distancia
            hip.pose.pose.position.y = a.lateral
        d.results.append(hip)
        out.detections.append(d)
    return out


def _p32(pts):
    return [Point32(x=float(u), y=float(v), z=0.0) for u, v in pts]


def _linha(seg, lado):
    """Uma linha do detetor -> LinhaFaixa (com os traços reais, se for tracejada)."""
    m = LinhaFaixa(lado=lado, tipo=seg.get("tipo", ""), pontos=_p32(seg["pts"]))
    for t in seg.get("tracos") or []:
        m.tracos.extend(_p32(t))
        m.tracos_n.append(len(t))
    return m


def pavimento(res, header, lado_carro):
    lin = res.get("linhas") or {}
    msg = Pavimento(header=header)
    msg.n_linhas = int(lin.get("n", 0))
    # sem o detetor de linhas, o horizonte usado nas distâncias está na chave da segurança
    chave_seg = (res.get("seg") or {}).get("chave")
    msg.horizonte = _f(lin.get("horizonte", chave_seg[2] if chave_seg else None))
    for chave, lado_img in (("esq", "img_esq"), ("dir", "img_dir")):
        seg = lin.get(chave)
        if seg:
            msg.linhas.append(_linha(seg, lado_carro(lado_img)))
    if lin.get("divisoria"):                      # sem linhas pintadas: divisória estimada
        msg.linhas.append(_linha(dict(lin["divisoria"], tipo="estimada"), "divisoria"))
    for o in lin.get("outras", []):
        msg.linhas.append(_linha(o, "outra"))
    for m in lin.get("marcacoes", []):
        msg.marcacoes.append(Marcacao(tipo=m["tipo"], distancia=_f(m.get("dist")),
                                      contorno=[Point32(x=float(u), y=float(v), z=0.0)
                                                for u, v in m["pts"]]))
    return msg


def seguranca(res, header):
    seg = res.get("seg") or {}
    s = seg.get("seguidor") or {}
    mud = seg.get("mudanca", {})
    msg = EstadoSeguranca(header=header)
    msg.estado_distancia = seg.get("estado_dist") or "livre"
    msg.distancia_atras = _f(s.get("d"))
    msg.distancia_minima = _f(seg.get("dist_min"))
    msg.ttc_atras = _f(s.get("ttc"), INF)
    msg.vel_aproximacao = _f(s.get("vrel"))
    msg.mudar_esquerda = mud.get("esquerda", ("livre", ""))[0]
    msg.mudar_direita = mud.get("direita", ("livre", ""))[0]
    msg.espaco_livre_atras = _f(seg.get("livre_atras"))
    msg.marcha_atras = bool(seg.get("marcha_atras", False))
    est = res.get("estac") or {}
    if est.get("ativo"):              # o assistente de estacionamento mede melhor (câmara + LiDAR)
        msg.marcha_atras = True
        msg.espaco_livre_atras = _f(est.get("d_min"))
    msg.ttc_marcha_atras = _f(seg.get("ttc_marcha_atras"), INF)
    msg.vel_ego = _f(seg.get("v_ego"))
    msg.fonte_velocidade = seg.get("fonte_vel") or ""
    msg.avisos = [Aviso(nivel=n, texto=t) for n, t in seg.get("alertas", [])]
    return msg


def marcadores(msg_agentes, altura_camara, frame_corpo="camera_tras_link", limiar_risco=1.0,
               vida_s=0.3, rpy=(0.0, 0.0, math.pi), lateral=0.0):
    """Agentes no chão (a partir da mensagem Agentes), no referencial do CORPO da câmara
    (camera_tras_link: x para onde a câmara olha = para trás do carro, y à esquerda da
    imagem, z para cima; o chão está a -altura_camara) — para ver no rviz/Foxglove.
    rpy e lateral = pose da câmara no carro (.env): as distâncias são medidas ao longo do
    carro, e a câmara pode estar virada."""
    import numpy as np
    from percecao.estacionamento import _rpy_para_matriz
    # chão (x para trás, y a partir do eixo do carro) -> corpo da câmara
    R = _rpy_para_matriz(rpy[0], rpy[1], rpy[2] - math.pi)
    tr = 1.0 + R[0][0] + R[1][1] + R[2][2]
    qw = math.sqrt(max(tr, 1e-9)) / 2.0                     # rotação inversa (R transposta)
    q = [(R[1][2] - R[2][1]) / (4 * qw), (R[2][0] - R[0][2]) / (4 * qw), (R[0][1] - R[1][0]) / (4 * qw)]

    def ponto(x, y, z):
        p = np.array([x, y + lateral, z - altura_camara]) @ R
        return Point(x=float(p[0]), y=float(p[1]), z=float(p[2]))
    from std_msgs.msg import Header
    header = Header(stamp=msg_agentes.header.stamp, frame_id=frame_corpo)
    out = MarkerArray()
    out.markers.append(Marker(header=header, action=Marker.DELETEALL))
    k = 0
    grupo_de = {v: g for g, v in CATEGORIA.items()}
    for a in msg_agentes.agentes:
        grupo = grupo_de.get(a.categoria)
        if grupo not in COR or not math.isfinite(a.distancia) or not math.isfinite(a.lateral):
            continue
        comp, larg, alt = TAMANHO[grupo]
        r, g, b = COR[grupo]
        risco = math.isfinite(a.ttc) and a.ttc <= limiar_risco
        m = Marker(header=header, ns=grupo, id=k, type=Marker.CUBE, action=Marker.ADD)
        m.pose.position = ponto(float(a.distancia) + comp / 2.0, float(a.lateral), alt / 2.0)
        m.pose.orientation.x, m.pose.orientation.y, m.pose.orientation.z = (float(v) for v in q)
        m.pose.orientation.w = float(qw)
        m.scale = Vector3(x=comp, y=larg, z=alt)
        m.color = ColorRGBA(r=1.0, g=0.15, b=0.15, a=0.85) if risco else \
            ColorRGBA(r=r, g=g, b=b, a=0.75)
        m.lifetime.nanosec = int(vida_s * 1e9)
        out.markers.append(m)
        k += 1
        t = Marker(header=header, ns=grupo + "_txt", id=k, type=Marker.TEXT_VIEW_FACING,
                   action=Marker.ADD)
        t.pose.position = ponto(float(a.distancia) + comp / 2.0, float(a.lateral), alt + 0.4)
        t.pose.orientation.w = 1.0
        t.scale.z = 0.5
        t.color = ColorRGBA(r=1.0, g=1.0, b=1.0, a=1.0)
        txt = f"{a.classe} {a.distancia:.0f} m"
        if math.isfinite(a.ttc) and a.ttc <= 10.0:
            txt += f"  TTC {a.ttc:.1f}s"
        t.text = txt
        t.lifetime.nanosec = int(vida_s * 1e9)
        out.markers.append(t)
        k += 1
    return out


# --------------------------------------------------------------------------- parte 2
SETORES = ("esquerda", "centro", "direita")


def _pontos3(xy, z=None):
    if xy is None:
        return []
    zz = [0.0] * len(xy) if z is None else [float(v) for v in z]
    return [Point(x=float(x), y=float(y), z=zz[i]) for i, (x, y) in enumerate(xy)]


def estacionamento(res, header):
    """res['estac'] (percecao/estacionamento.py) -> Estacionamento (header no base_link)."""
    est = res.get("estac") or {}
    msg = Estacionamento(header=header)
    msg.ativo = bool(est.get("ativo"))
    msg.nivel = est.get("nivel") or Estacionamento.LIVRE
    msg.distancia_minima = _f(est.get("d_min"))
    msg.distancia_toque = _f(est.get("d_toque"))
    msg.toque_estimado = bool(est.get("toque_estimado", False))
    msg.periodo_bip = _f(est.get("bip"))
    setores = est.get("setores") or {}
    msg.distancia_setor = [_f((setores.get(s) or {}).get("d")) for s in SETORES]
    msg.nivel_setor = [(setores.get(s) or {}).get("nivel") or "livre" for s in SETORES]
    msg.setor_estimado = [bool((setores.get(s) or {}).get("estimado", False)) for s in SETORES]
    msg.direcao = _f(est.get("direcao"))
    msg.fonte_direcao = est.get("fonte_direcao") or ""
    msg.fontes = list(est.get("fontes") or [])
    msg.x_para_choques = _f(est.get("x_para_choques"))
    msg.largura = _f(est.get("largura"))
    tr = est.get("trajeto") or {}
    msg.borda_esquerda = _pontos3(tr.get("esquerda"))
    msg.borda_direita = _pontos3(tr.get("direita"))
    pts = est.get("pontos")
    if pts is not None and len(pts):
        estim = est.get("estimados")
        msg.obstaculos = _pontos3(pts, None if estim is None else [1.0 if e else 0.0 for e in estim])
    return msg


def manobras(res, header):
    """res['manobras'] -> (Manobras, Path da escolhida). Header no base_link."""
    man = res.get("manobras") or {}
    msg = Manobras(header=header, escolhida=-1)
    msg.ativo = bool(man.get("ativo"))
    msg.fonte_estrada = man.get("fonte_estrada") or ""
    caminho = Path(header=header)
    esc = man.get("escolhida")
    for i, c in enumerate(man.get("candidatas") or []):
        msg.candidatas.append(Candidata(lado=c["lado"], duracao=float(c["T"]), valida=bool(c["valida"]),
                                        motivo=c.get("motivo") or "", custo=_f(c.get("custo")),
                                        pontos=_pontos3(list(zip(c["x"], c["y"])))))
        if c is esc:
            msg.escolhida = i
            rumo = np.arctan2(np.gradient(c["y"]), np.gradient(c["x"]))
            for x, y, a in zip(c["x"], c["y"], rumo):
                ps = PoseStamped(header=header)
                ps.pose.position.x, ps.pose.position.y = float(x), float(y)
                ps.pose.orientation.z, ps.pose.orientation.w = math.sin(a / 2), math.cos(a / 2)
                caminho.poses.append(ps)
    return msg, caminho


def marcadores_candidatas(msg_man):
    """Manobras -> MarkerArray: válidas a branco, invalidadas a vermelho, a escolhida a verde."""
    out = MarkerArray()
    out.markers.append(Marker(header=msg_man.header, action=Marker.DELETEALL))
    for i, c in enumerate(msg_man.candidatas if msg_man.ativo else []):
        m = Marker(header=msg_man.header, ns="candidatas", id=i, type=Marker.LINE_STRIP,
                   action=Marker.ADD)
        m.pose.orientation.w = 1.0
        m.points = list(c.pontos)
        if i == msg_man.escolhida:
            m.scale.x, m.color = 0.25, ColorRGBA(r=0.55, g=0.78, b=0.25, a=1.0)
        elif c.valida:
            m.scale.x, m.color = 0.06, ColorRGBA(r=1.0, g=1.0, b=1.0, a=0.6)
        else:
            m.scale.x, m.color = 0.06, ColorRGBA(r=1.0, g=0.2, b=0.2, a=0.6)
        m.lifetime.nanosec = int(0.5e9)
        out.markers.append(m)
    return out
