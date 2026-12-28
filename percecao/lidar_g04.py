"""
lidar_g04.py — o processamento do LiDAR do grupo G04, SEM ROS (aplicação fora de linha).

Usa as funções do G04 tal como estão em src/lidar_traseiro (ajuste do solo, segmentação,
agrupamento e classificação), pelos mesmos passos dos nós deles:

  /velodyne_points (ou /velodyne_packets, descodificados em velodyne.py), referencial velodyne
      --TF do URDF comum--> base_footprint
      -> segmentacao_solo_obst: pontos válidos, exclusão do carro, ROI, superfície, solo
      -> obstáculos (o que não é solo, float32, como o create_cloud_xyz32)
      -> classificacao_objetos: detetar() -> JSON igual ao /g04/classificacao

Se a montagem do Velodyne nessa gravação foi medida (montagem.py), usa-se essa pose.

Assim os bags não precisam de guardar os /g04/* (refazem-se aqui, com os parâmetros atuais).
O /tf_static dos bags do G04 tem uma pose provisória do Velodyne (0, 0, 1.6 m, sem rotação):
como no run.sh deles, a pose vem sempre do URDF calibrado.
"""
import json
import math
import os
import re
import sys
import time
import types

import numpy as np

from . import montagem

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # a raiz do repositório
# a pasta src: ao lado de percecao/ no repositório; na imagem Docker é /ws/src (o percecao fica
# instalado em dist-packages). VA_SRC no ambiente escolhe outra.
SRC = next((s for s in (os.environ.get("VA_SRC", ""), os.path.join(RAIZ, "src"),
                        os.path.join(os.path.dirname(RAIZ), "src"), os.path.join(os.getcwd(), "src"), "/ws/src")
            if s and os.path.isdir(os.path.join(s, "lidar_traseiro"))), os.path.join(RAIZ, "src"))
PASTA_G04 = os.path.join(SRC, "lidar_traseiro")
URDF = os.path.join(SRC, "va_g06", "urdf", "atlascar2.urdf.xacro")
PARAMS = os.path.join(PASTA_G04, "lidar_traseiro", "params.yaml")
TOPICO = "/velodyne_points"
TOPICO_PACOTES = "/velodyne_packets"


# ------------------------------------------------------------------ o código do G04, sem ROS
def _importar_g04():
    """Importa os dois módulos do G04. Sem ROS instalado, os módulos de ROS que eles importam
    no topo são substituídos por módulos vazios: só se usam as funções de geometria."""
    try:
        import rclpy  # noqa: F401
    except ImportError:
        class _Qualquer:
            def __init__(self, *a, **k):
                pass

            def __getattr__(self, nome):
                return _Qualquer

        def atributo(nome):
            if nome.startswith("__"):          # __file__, __path__...: o torch e o inspect leem-nos
                raise AttributeError(nome)
            return _Qualquer
        for nome in ("rclpy", "rclpy.node", "rclpy.qos", "rclpy.time", "rcl_interfaces",
                     "rcl_interfaces.msg", "sensor_msgs", "sensor_msgs.msg", "sensor_msgs_py",
                     "sensor_msgs_py.point_cloud2", "std_msgs", "std_msgs.msg", "tf2_ros",
                     "visualization_msgs", "visualization_msgs.msg"):
            if nome not in sys.modules:
                mod = types.ModuleType(nome)
                mod.__getattr__ = atributo
                sys.modules[nome] = mod
        sys.modules["sensor_msgs_py"].point_cloud2 = sys.modules["sensor_msgs_py.point_cloud2"]
        sys.modules["rclpy"].node = sys.modules["rclpy.node"]
    if PASTA_G04 not in sys.path:
        sys.path.insert(0, PASTA_G04)
    from lidar_traseiro import classificacao_objetos as cls
    from lidar_traseiro import segmentacao_solo_obst as seg
    return seg, cls


def parametros_g04(caminho=PARAMS):
    """(parâmetros da segmentação, parâmetros da classificação) do params.yaml do G04, com o
    que o launch deles muda (continuidade_por_anel:=true)."""
    import yaml
    with open(caminho, encoding="utf-8") as f:
        y = yaml.safe_load(f)
    ps = dict(y["segmentacao_solo"]["ros__parameters"], continuidade_por_anel=True)
    pc = dict(y["classificacao_objetos"]["ros__parameters"])
    return ps, pc


def _rpy_para_matriz(r, p, y):
    """rpy do URDF (eixos fixos X, Y, Z) -> matriz de rotação (a do tf2)."""
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def tf_velodyne(urdf=URDF, pose=None):
    """(R, t) do velodyne no base_footprint, das juntas do URDF comum (o que o tf2 daria).
    pose = dict(xyz, rpy) no base_link: a montagem medida desta gravação (montagem.py)."""
    txt = open(urdf, encoding="utf-8").read()
    # os argumentos do xacro ($(arg velo_x)...) com os valores por omissão
    omissao = dict(re.findall(r'<xacro:arg name="(\w+)" default="([^"]*)"/>', txt))
    txt = re.sub(r"\$\(arg (\w+)\)", lambda m: omissao.get(m.group(1), m.group(0)), txt)

    def junta(pai, filho):
        m = re.search(r"<parent link=\"%s\"/>\s*<child link=\"%s\"/>\s*<origin xyz=\"([^\"]+)\" rpy=\"([^\"]+)\"" % (pai, filho), txt)
        assert m, f"junta {pai} -> {filho} não encontrada em {urdf}"
        xyz = np.array([float(v) for v in m.group(1).split()])
        rpy = [float(v) for v in m.group(2).split()]
        return _rpy_para_matriz(*rpy), xyz
    if pose is None:
        R_v, t_v = junta("base_link", "velodyne")      # velodyne no base_link
    else:
        R_v, t_v = _rpy_para_matriz(*pose["rpy"]), np.array(pose["xyz"], float)
    R_f, t_f = junta("base_link", "base_footprint")    # base_footprint no base_link
    # base_footprint <- base_link <- velodyne
    R = R_f.T @ R_v
    t = R_f.T @ (t_v - t_f)
    return R, t


# ------------------------------------------------------------------ PointCloud2 sem ROS
_TIPOS = {1: "i1", 2: "u1", 3: "i2", 4: "u2", 5: "i4", 6: "u4", 7: "f4", 8: "f8"}


def campos_pointcloud2(d, nomes):
    """dict nome -> array dos campos pedidos de um sensor_msgs/PointCloud2 descodificado
    (como o read_points(..., skip_nans=False) do sensor_msgs_py)."""
    n = int(d.width) * int(d.height)
    buf = np.frombuffer(bytes(d.data), dtype=np.uint8)[: n * d.point_step].reshape(n, d.point_step)
    ordem = ">" if d.is_bigendian else "<"
    campos = {f.name: f for f in d.fields}
    out = {}
    for nome in nomes:
        f = campos[nome]
        dt = np.dtype(ordem + _TIPOS[f.datatype])
        out[nome] = np.ascontiguousarray(buf[:, f.offset:f.offset + dt.itemsize]).view(dt).ravel()
    return out


# ------------------------------------------------------------------ os dois nós, em sequência
class ProcessadorG04:
    """O que os nós segmentacao_solo e classificacao_objetos fazem a cada nuvem."""

    def __init__(self, params=None, tf=None):
        self.seg, self.cls = _importar_g04()
        self.ps, self.pc = params or parametros_g04()
        erro = self.cls.validar_completo(self.pc)
        assert not erro, erro
        self.R, self.t = tf or tf_velodyne()
        self.rng = np.random.default_rng(42)          # a mesma semente do nó deles
        self.coef_anterior = None

    def preparar(self, xyz, anel=None):
        """= SegmentacaoSolo.preparar: pontos no referencial velodyne (N, 3) e o anel de cada
        um (ou None) -> (pontos no base_footprint, anel), já filtrados."""
        p, seg = self.ps, self.seg
        pts = np.asarray(xyz, np.float64)
        ok = np.isfinite(pts).all(axis=1) & (np.linalg.norm(pts, axis=1) > p["distancia_min"])
        pts = pts[ok]
        anel = (np.asarray(anel)[ok].astype(np.int32) if anel is not None
                else seg.anel_por_elevacao(pts, p["passo_elevacao"]))
        pts = pts @ self.R.T + self.t
        manter = np.ones(len(pts), dtype=bool)
        if p["excluir_veiculo"]:
            manter &= ~seg.dentro_caixa(pts, p, "veiculo_")
        if p["ativar_roi"]:
            manter &= seg.dentro_caixa(pts, p)
        return pts[manter], anel[manter]

    def processar(self, xyz, anel=None, stamp=(0, 0)):
        """Uma volta do LiDAR (referencial velodyne) -> (obstáculos (N, 3) float32 no
        base_footprint, info JSON do G04, diagnóstico). info é exatamente o que o
        /g04/classificacao publicaria."""
        seg, cls, p = self.seg, self.cls, self.ps
        pts, anel = self.preparar(xyz, anel)
        diag = dict(n_pts=len(pts), estrada=0, solo=0, obst=0, coef_ok=False, z_chao=math.nan)
        info = {"frame": "base_footprint", "stamp": {"sec": int(stamp[0]), "nanosec": int(stamp[1])},
                "objetos": []}
        if len(pts) == 0:
            return np.zeros((0, 3), np.float32), info, diag
        coef = seg.ajustar_superficie(pts, p, self.rng)
        diag["coef_ok"] = coef is not None
        if coef is None:
            coef = self.coef_anterior
        self.coef_anterior = coef
        estrada, solo = seg.segmentar(pts, anel, coef, p, self.t[:2])
        obst = pts[~solo].astype(np.float32)          # create_cloud_xyz32
        dets = cls.detetar(obst, self.pc)
        info["objetos"] = [cls.objeto_json(f, i) for i, f in enumerate(dets)]
        info = json.loads(json.dumps(info, allow_nan=False, separators=(",", ":")))
        diag.update(estrada=int(estrada.sum()), solo=int(solo.sum()), obst=len(obst))
        if coef is not None:
            diag["z_chao"] = float(coef[0])          # altura da superfície por baixo do carro
            diag["declive_x"] = float(coef[1] / p["alcance"])
            diag["declive_y"] = float(coef[2] / p["alcance"])
        return obst, info, diag


def voltas_do_bag(bag, inicio=0.0, fim=math.inf, passo=1, topico=None, absoluto=False, intensidade=False):
    """Gera (t, xyz, anel, stamp) de cada volta do LiDAR no bag: do /velodyne_points se houver,
    senão dos pacotes (/velodyne_packets, descodificados em velodyne.py). t = log_time (como
    as imagens na aplicação), em s desde a 1.ª volta ou, com absoluto, desde 1970. Com
    intensidade, o último elemento é a refletividade de cada ponto em vez do stamp."""
    from mcap.reader import make_reader
    from mcap_ros2.decoder import DecoderFactory

    from .velodyne import descodificar
    if os.path.isdir(bag):
        bag = sorted(f for f in (os.path.join(bag, n) for n in os.listdir(bag)) if f.endswith(".mcap"))[0]
    with open(bag, "rb") as f:
        r = make_reader(f, decoder_factories=[DecoderFactory()])
        topicos = {c.topic for c in r.get_summary().channels.values()}
        if topico is None:
            topico = TOPICO if TOPICO in topicos else TOPICO_PACOTES if TOPICO_PACOTES in topicos else None
        if topico is None:
            return
        t0 = None
        for k, (_, _, m, d) in enumerate(r.iter_decoded_messages(topics=[topico])):
            t0 = m.log_time / 1e9 if t0 is None else t0
            t = m.log_time / 1e9 - t0
            if t < inicio or k % passo:
                continue
            if t > fim:
                break
            stamp = (d.header.stamp.sec, d.header.stamp.nanosec)
            ts = m.log_time / 1e9 if absoluto else t
            if topico == TOPICO:
                tem_ring = any(c.name == "ring" for c in d.fields)
                a = campos_pointcloud2(d, ("x", "y", "z") + (("ring",) if tem_ring else ())
                                       + (("intensity",) if intensidade else ()))
                yield ts, np.column_stack([a[c] for c in "xyz"]), a.get("ring"), a["intensity"] if intensidade else stamp
            else:
                xyz, anel, *refl = descodificar([p.data for p in d.packets], intensidade=intensidade)
                yield ts, xyz, anel, refl[0] if intensidade else stamp


def nuvens_g04(bag, passo=1, inicio=0.0, fim=math.inf, proc=None, topico=None, absoluto=False):
    """Gera (t, obstáculos, info, diag) para as voltas do LiDAR do bag. passo=k usa uma em cada k."""
    if proc is None:
        m = montagem.do_bag(bag)                 # onde estava o Velodyne nesta gravação
        proc = ProcessadorG04(tf=tf_velodyne(pose=m["velodyne"] if m else None))
    for t, xyz, anel, stamp in voltas_do_bag(bag, inicio, fim, passo, topico, absoluto):
        a = time.perf_counter()
        obst, info, diag = proc.processar(xyz, anel, stamp)
        diag["ms"] = (time.perf_counter() - a) * 1000
        yield t, obst, info, diag
