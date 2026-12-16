#!/usr/bin/env python3
"""Deteção geométrica de peões e veículos com VLP-16 (ROS 2 Jazzy).

Entrada: /percecao/obstaculos, em base_footprint.
Saídas: /percecao/classificacao_markers e /percecao/classificacao (JSON).
As dimensões são as observadas, não as dimensões físicas completas.
Parâmetros: ver params.yaml (secção classificacao_objetos).
"""
import json
from time import perf_counter

import numpy as np
import rclpy
from rcl_interfaces.msg import SetParametersResult
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import String
from visualization_msgs.msg import Marker, MarkerArray

REFERENCIAL = 'base_footprint'
# classe -> prefixo dos seus parâmetros
PREFIXOS = {'peao': 'peao', 'veiculo': 'veic'}
COR = {'peao': (1.0, 0.1, 0.1), 'veiculo': (0.1, 0.4, 1.0)}


def validar(p):
    """Devolve '' se os parâmetros forem coerentes, ou a descrição do erro."""
    if not all(np.isfinite(v) for v in p.values()):
        return 'Todos os parametros devem ser finitos.'
    for eixo in 'xy':
        if not p[f'area_{eixo}_min'] <= p[f'roi_{eixo}_min'] < p[f'roi_{eixo}_max'] <= p[f'area_{eixo}_max']:
            return f'ROI {eixo} invalida ou fora da area de agrupamento.'
    if p['roi_z_min'] >= p['roi_z_max']:
        return 'Limites Z invalidos.'
    if p['voxel'] != 0 and p['voxel'] < 0.001:
        return 'voxel deve ser 0 (desativado) ou >= 0.001 m.'
    if p['tolerancia'] <= 0 or p['escala_z'] <= 0 or p['min_pontos'] < 3:
        return 'tolerancia e escala_z devem ser positivas; min_pontos >= 3.'
    for pre in PREFIXOS.values():
        for dim in ('major', 'h'):
            if not 0 < p[f'{pre}_{dim}_min'] <= p[f'{pre}_{dim}_max']:
                return f'Limites invalidos: {pre}_{dim}.'
        if not 0 < p[f'{pre}_minor_max'] <= p[f'{pre}_major_max']:
            return f'Limite minor invalido: {pre}.'
        if not p['roi_z_min'] <= p[f'{pre}_z_max_min'] <= p['roi_z_max']:
            return f'Altura do topo fora da ROI: {pre}.'
        if p.get(f'{pre}_z_topo_max', np.inf) < p[f'{pre}_z_max_min']:
            return f'Topo maximo abaixo do minimo: {pre}.'
    if p['peao_major_max'] >= p['veic_major_min']:
        return 'Os intervalos major de peao e veiculo nao devem sobrepor-se.'
    if p['diagnostico_cada'] < 0:
        return 'diagnostico_cada deve ser >= 0.'
    return ''


def validar_completo(p):
    """Como validar(), mas com mensagem clara se faltar um parâmetro no YAML."""
    if not p:
        return 'Sem parametros: lancar com --ros-args --params-file params.yaml'
    try:
        return validar(p)
    except KeyError as falta:
        return f'Falta o parametro {falta} no params.yaml.'


# ----------------------------------------------------------------------
# Deteção
# ----------------------------------------------------------------------
def ler_xyz(msg):
    dados = point_cloud2.read_points(msg, field_names=('x', 'y', 'z'), skip_nans=False)
    return np.column_stack([dados[k].reshape(-1) for k in 'xyz']).astype(np.float32, copy=False)


def voxel_downsample(pts, voxel):
    if voxel == 0 or len(pts) == 0:
        return pts
    chaves = np.floor(pts / voxel).astype(np.int64)
    chaves -= chaves.min(axis=0)
    nx, ny, nz = (int(v) + 1 for v in chaves.max(axis=0))
    if nx * ny * nz <= np.iinfo(np.int64).max:  # codificação 1D sem colisões
        _, idx = np.unique((chaves[:, 0] * ny + chaves[:, 1]) * nz + chaves[:, 2], return_index=True)
    else:
        _, idx = np.unique(chaves, axis=0, return_index=True)
    return pts[idx]


def agrupamento_euclidiano(pts, tol):
    pares = cKDTree(pts).query_pairs(r=tol, output_type='ndarray')
    if len(pares) == 0:
        return np.arange(len(pts))
    grafo = coo_matrix((np.ones(len(pares), dtype=bool), (pares[:, 0], pares[:, 1])),
                       shape=(len(pts), len(pts))).tocsr()
    return connected_components(grafo, directed=False, return_labels=True)[1]


def classificar_grupo(c, cen, p):
    z_min, z_max = float(c[:, 2].min()), float(c[:, 2].max())
    h = z_max - z_min
    # Rejeitar pela altura antes de calcular a caixa orientada.
    candidatas = [(classe, pre) for classe, pre in PREFIXOS.items()
                  if p[f'{pre}_h_min'] <= h <= p[f'{pre}_h_max'] and z_max >= p[f'{pre}_z_max_min']
                  and z_max <= p.get(f'{pre}_z_topo_max', np.inf)]
    if not candidatas:
        return None

    # PCA em XY: a matriz 2x2 não precisa de normalização para obter os eixos.
    xy = c[:, :2].astype(np.float64) - cen[:2]
    u = np.linalg.eigh(xy.T @ xy)[1][:, 1]
    R = np.array([[u[0], -u[1]], [u[1], u[0]]])
    loc = xy @ R
    lo, hi = loc.min(axis=0), loc.max(axis=0)
    dx, dy = map(float, hi - lo)
    major, minor = max(dx, dy), min(dx, dy)

    for classe, pre in candidatas:
        if p[f'{pre}_major_min'] <= major <= p[f'{pre}_major_max'] and minor <= p[f'{pre}_minor_max']:
            centro_xy = cen[:2] + R @ ((lo + hi) / 2)
            return {
                'classe': classe, 'centroide': cen,
                'centro_caixa': np.array([*centro_xy, (z_min + z_max) / 2]),
                'yaw': float(np.arctan2(u[1], u[0])),
                'dimensoes': (dx, dy, h),
                'distancia_min': float(np.sqrt(np.min(np.sum(c[:, :2] ** 2, axis=1)))),
                'n_pontos': len(c),
            }
    return None


def detetar(pts, p):
    m = (np.isfinite(pts).all(axis=1)
         & (pts[:, 0] >= p['area_x_min']) & (pts[:, 0] <= p['area_x_max'])
         & (pts[:, 1] >= p['area_y_min']) & (pts[:, 1] <= p['area_y_max'])
         & (pts[:, 2] >= p['roi_z_min']) & (pts[:, 2] <= p['roi_z_max']))
    pts = voxel_downsample(pts[m], p['voxel'])
    if len(pts) < p['min_pontos']:
        return []

    escala = np.array([1.0, 1.0, p['escala_z']], dtype=np.float32)
    rotulos = agrupamento_euclidiano(pts * escala, p['tolerancia'])

    # Índices dos grupos com pontos suficientes, agrupados por rótulo.
    validos = np.flatnonzero(np.bincount(rotulos)[rotulos] >= p['min_pontos'])
    validos = validos[np.argsort(rotulos[validos], kind='stable')]
    grupos = np.split(validos, np.flatnonzero(np.diff(rotulos[validos])) + 1) if len(validos) else []

    dets = []
    for idx in grupos:
        c = pts[idx]
        cen = c.mean(axis=0, dtype=np.float64)
        if p['roi_x_min'] <= cen[0] <= p['roi_x_max'] and p['roi_y_min'] <= cen[1] <= p['roi_y_max']:
            det = classificar_grupo(c, cen, p)
            if det is not None:
                dets.append(det)
    return dets


# ----------------------------------------------------------------------
# Saídas
# ----------------------------------------------------------------------
def novo_marker(header, ns, i, tipo, cor, alfa):
    m = Marker(header=header, ns=ns, id=i, type=tipo, action=Marker.ADD)
    m.color.r, m.color.g, m.color.b, m.color.a = (*cor, alfa)
    m.pose.orientation.w = 1.0
    m.lifetime.nanosec = 500_000_000
    return m


def marcadores(header, dets):
    marcas = [Marker(header=header, action=Marker.DELETEALL)]
    for i, f in enumerate(dets):
        cx, cy, cz = map(float, f['centro_caixa'])
        cor = COR[f['classe']]
        h = f['dimensoes'][2]

        caixa = novo_marker(header, 'caixa', i, Marker.CUBE, cor, 0.4)
        caixa.pose.position.x, caixa.pose.position.y, caixa.pose.position.z = cx, cy, cz
        caixa.pose.orientation.z = float(np.sin(f['yaw'] / 2))
        caixa.pose.orientation.w = float(np.cos(f['yaw'] / 2))
        caixa.scale.x, caixa.scale.y, caixa.scale.z = (max(v, 0.05) for v in f['dimensoes'])

        texto = novo_marker(header, 'texto', i, Marker.TEXT_VIEW_FACING, cor, 1.0)
        texto.pose.position.x, texto.pose.position.y, texto.pose.position.z = cx, cy, cz + h / 2 + 0.25
        texto.scale.z = 0.28
        texto.text = f"{f['classe']} {f['distancia_min']:.1f}m"

        marcas += [caixa, texto]
    return MarkerArray(markers=marcas)


def objeto_json(f, i):
    return {'id': i, 'classe': f['classe'],
            'centroide': f['centroide'].tolist(),
            'centro_caixa': f['centro_caixa'].tolist(),
            'yaw': f['yaw'], 'dimensoes': f['dimensoes'],
            'distancia_min': f['distancia_min'], 'n_pontos': f['n_pontos']}


# ----------------------------------------------------------------------
# Nó
# ----------------------------------------------------------------------
class ClassificacaoObjetos(Node):
    def __init__(self):
        # Os parâmetros vêm todos do params.yaml.
        super().__init__('classificacao_objetos', automatically_declare_parameters_from_overrides=True)
        erro = validar_completo(self.parametros())
        if erro:
            raise ValueError(erro)
        self.add_on_set_parameters_callback(self.validar_alteracoes)

        self.tempos = []
        self.contador = 0
        self.last_stamp = None
        self.gaps = 0
        qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT,
                         durability=DurabilityPolicy.VOLATILE)
        self.pub_markers = self.create_publisher(MarkerArray, '/percecao/classificacao_markers', 1)
        self.pub_info = self.create_publisher(String, '/percecao/classificacao', 1)
        self.create_subscription(PointCloud2, '/percecao/obstaculos', self.cb, qos)
        self.get_logger().info('Classificacao por dimensoes iniciada.')

    def parametros(self):
        return {nome: par.value for nome, par in self.get_parameters_by_prefix('').items()}

    def validar_alteracoes(self, alteracoes):
        p = self.parametros()
        p.update({par.name: par.value for par in alteracoes if par.name in p})
        erro = validar_completo(p)
        return SetParametersResult(successful=not erro, reason=erro)

    def publicar(self, header, dets):
        if self.pub_markers.get_subscription_count():
            self.pub_markers.publish(marcadores(header, dets))
        if self.pub_info.get_subscription_count():
            info = {'frame': header.frame_id,
                    'stamp': {'sec': header.stamp.sec, 'nanosec': header.stamp.nanosec},
                    'objetos': [objeto_json(f, i) for i, f in enumerate(dets)]}
            self.pub_info.publish(String(data=json.dumps(info, allow_nan=False, separators=(',', ':'))))

    def diagnosticar(self, stamp, t0, dets, cada):
        ns = stamp.sec * 10**9 + stamp.nanosec
        if self.last_stamp is not None and ns - self.last_stamp > 60_000_000:
            self.gaps += 1
        self.last_stamp = ns
        self.contador += 1

        if not cada:
            self.tempos.clear()
            return
        self.tempos.append((perf_counter() - t0) * 1000)
        if len(self.tempos) >= cada:
            med, p95 = np.percentile(self.tempos, [50, 95])
            n_peoes = sum(f['classe'] == 'peao' for f in dets)
            self.get_logger().info(
                f'Frames={self.contador} | callback p50={med:.2f}ms p95={p95:.2f}ms '
                f'max={max(self.tempos):.2f}ms | intervalos>60ms={self.gaps} '
                f'| ultimo frame: {n_peoes} peoes, {len(dets) - n_peoes} veiculos')
            self.tempos.clear()

    def cb(self, msg):
        t0 = perf_counter()
        if msg.header.frame_id != REFERENCIAL:
            self.get_logger().warn(f'Esperado {REFERENCIAL}; nuvem ignorada.', throttle_duration_sec=5.0)
            return
        p = self.parametros()
        try:
            pts = ler_xyz(msg)
        except (ValueError, AssertionError, TypeError, KeyError) as exc:
            self.get_logger().warn(f'Nuvem invalida: {exc}', throttle_duration_sec=5.0)
            return
        dets = detetar(pts, p)
        self.publicar(msg.header, dets)
        self.diagnosticar(msg.header.stamp, t0, dets, p['diagnostico_cada'])


def main():
    rclpy.init()
    no = None
    try:
        no = ClassificacaoObjetos()
        rclpy.spin(no)
    except KeyboardInterrupt:
        pass
    finally:
        if no is not None:
            no.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
