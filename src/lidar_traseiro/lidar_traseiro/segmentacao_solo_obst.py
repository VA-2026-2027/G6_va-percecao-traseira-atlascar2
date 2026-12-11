"""Segmentação de ESTRADA, SOLO e OBSTÁCULOS a partir de um Velodyne.

Saídas (todas em base_footprint):
  /percecao/estrada         só a estrada (troço contínuo que contém o eixo do veículo)
  /percecao/solo            todo o terreno: estrada + passeio + o que está a cota baixa
  /percecao/obstaculos      tudo o que não é solo
  /percecao/nuvem_filtrada  nuvem depois de distância mínima + exclusão do veículo + ROI (debug)

Parâmetros: ver params.yaml (secção segmentacao_solo).

Pipeline (baseado em segmentacao_solo_v3 / QUAD):
  1. Pré-processamento: pontos inválidos/próximos, TF, exclusão do veículo, ROI.
  2. Superfície da estrada: RANSAC de plano no corredor central, refinado por
     mínimos quadrados e, opcionalmente, quádrica (com travão se divergir do plano).
  3. dz = altura acima da superfície. Estrada: dz pequeno. Solo: janela mais larga
     (apanha o passeio a ~10-15 cm).
  4. Por anel, a estrada é o troço contínuo de candidatos que contém o eixo do veículo.
"""
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Header
from tf2_ros import Buffer, TransformException, TransformListener

REFERENCIAL = 'base_footprint'
SAIDAS = ('estrada', 'solo', 'obstaculos', 'nuvem_filtrada')


# ----------------------------------------------------------------------
# Geometria
# ----------------------------------------------------------------------
def base_quadrica(x, y, alcance):
    """z = c0 + c1 x + c2 y + c3 x² + c4 y² + c5 xy (coordenadas normalizadas)."""
    xn, yn = x / alcance, y / alcance
    return np.column_stack([np.ones_like(xn), xn, yn, xn * xn, yn * yn, xn * yn])


def dentro_alcance(pts, alcance):
    return (np.abs(pts[:, 0]) < alcance) & (np.abs(pts[:, 1]) < alcance)


def dentro_caixa(pts, p, prefixo=''):
    """Máscara dos pontos dentro da caixa p['<prefixo>{x,y,z}_{min,max}']."""
    m = np.ones(len(pts), dtype=bool)
    for i, eixo in enumerate('xyz'):
        m &= (pts[:, i] > p[f'{prefixo}{eixo}_min']) & (pts[:, i] < p[f'{prefixo}{eixo}_max'])
    return m


def anel_por_elevacao(pts, passo):
    elevacao = np.degrees(np.arctan2(pts[:, 2], np.hypot(pts[:, 0], pts[:, 1])))
    return np.round(elevacao / passo).astype(np.int32)


# ----------------------------------------------------------------------
# Superfície da estrada
# ----------------------------------------------------------------------
def ransac_plano(corredor, alcance, p, rng):
    """Plano z = c0 + c1 xn + c2 yn. Devolve 6 coeficientes (quádricos a 0) ou None."""
    A = base_quadrica(corredor[:, 0], corredor[:, 1], alcance)[:, :3]
    z = corredor[:, 2]
    declive_max = p['inclinacao_max'] * alcance  # coef em unidades normalizadas
    melhor, melhor_n = None, 0

    for _ in range(int(p['ransac_iter'])):
        i = rng.choice(len(z), 3, replace=False)
        try:
            c = np.linalg.solve(A[i], z[i])
        except np.linalg.LinAlgError:
            continue
        if np.abs(c[1:]).max() > declive_max:
            continue
        sel = np.abs(z - A @ c) < p['ransac_tol']
        k = int(np.count_nonzero(sel))
        if k > melhor_n:
            melhor, melhor_n = sel, k

    if melhor is None or melhor_n < 30:
        return None
    coef3 = np.linalg.lstsq(A[melhor], z[melhor], rcond=None)[0]
    return np.concatenate([coef3, np.zeros(3)])


def refinar_quadrica(pr, plano, alcance, p):
    """Refina o plano para quádrica; volta ao plano se falhar ou se extrapolar."""
    D = base_quadrica(pr[:, 0], pr[:, 1], alcance)
    reg = np.diag([0.0, 0.0, 0.0, 1.0, 1.0, 1.0])
    c6 = plano
    for _ in range(3):
        sel = np.abs(pr[:, 2] - D @ c6) < 0.05
        m = int(np.count_nonzero(sel))
        if m < 100:
            return plano
        Ds = D[sel]
        try:
            c6 = np.linalg.solve(Ds.T @ Ds + 1e-3 * m * reg, Ds.T @ pr[sel, 2])
        except np.linalg.LinAlgError:
            return plano

    # A quádrica não pode afastar-se muito do plano nos pontos que a suportam.
    desvio = np.abs(D[sel] @ (c6 - plano)).max()
    return plano if desvio > p['desvio_quadrica_max'] else c6


def ajustar_superficie(pts, p, rng):
    alcance = p['alcance']
    pr = pts[dentro_alcance(pts, alcance) & (np.abs(pts[:, 2]) < p['z_candidatos'])]
    corredor = pr[np.abs(pr[:, 1]) < p['semente_y_max']]  # o veículo está na estrada
    if len(corredor) < 50:
        return None
    plano = ransac_plano(corredor, alcance, p, rng)
    if plano is None or not p['usar_quadrica']:
        return plano
    return refinar_quadrica(pr, plano, alcance, p)


# ----------------------------------------------------------------------
# Estrada = troço contínuo por anel que contém o eixo do veículo
# ----------------------------------------------------------------------
def estrada_por_anel(pts, anel, candidato, centro, p):
    mascara = np.zeros(len(pts), dtype=bool)
    dx, dy = pts[:, 0] - centro[0], pts[:, 1] - centro[1]
    angulo = np.arctan2(dy, np.abs(dx))

    for r in np.unique(anel):
        for lado in (dx > 0, dx <= 0):  # à frente / atrás do veículo
            idx = np.flatnonzero((anel == r) & lado)
            if len(idx) < 5:
                continue
            idx = idx[candidato[idx]]
            if len(idx) < 5:
                continue
            idx = idx[np.argsort(angulo[idx])]

            salto = np.linalg.norm(np.diff(pts[idx, :2], axis=0), axis=1)
            troco = np.concatenate(([0], np.cumsum(salto > p['lacuna_max'])))

            y_eixo = np.abs(pts[idx, 1])
            k = int(np.argmin(y_eixo))
            if y_eixo[k] <= p['semente_y_max']:
                mascara[idx[troco == troco[k]]] = True
    return mascara


def segmentar(pts, anel, coef, p, centro):
    """Devolve (mascara_estrada, mascara_solo)."""
    if coef is None:
        vazia = np.zeros(len(pts), dtype=bool)
        return vazia, vazia
    alcance = p['alcance']
    dz = pts[:, 2] - base_quadrica(pts[:, 0], pts[:, 1], alcance) @ coef
    acima_do_limite = dentro_alcance(pts, alcance) & (dz > -p['dz_abaixo'])

    candidatos = acima_do_limite & (dz < p['dz_acima'])
    estrada = (estrada_por_anel(pts, anel, candidatos, centro, p)
               if p['continuidade_por_anel'] else candidatos)
    solo = (acima_do_limite & (dz < p['dz_solo_acima'])) | estrada
    return estrada, solo


# ----------------------------------------------------------------------
# Nó
# ----------------------------------------------------------------------
class SegmentacaoSolo(Node):
    def __init__(self):
        # Os parâmetros vêm todos do params.yaml.
        super().__init__('segmentacao_solo', automatically_declare_parameters_from_overrides=True)
        if not self.parametros():
            raise ValueError('Sem parametros: lancar com --ros-args --params-file params.yaml')

        self.rng = np.random.default_rng(42)
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.pubs = {n: self.create_publisher(PointCloud2, f'/percecao/{n}', 10) for n in SAIDAS}
        self.create_subscription(PointCloud2, '/velodyne_points', self.processar_nuvem,
                                 qos_profile_sensor_data)
        self.contador = 0
        self.avisou_tf = False
        self.avisou_ring = False
        self.coef_anterior = None
        self.get_logger().info('Segmentacao iniciada. A aguardar nuvens e TF...')

    def parametros(self):
        return {nome: par.value for nome, par in self.get_parameters_by_prefix('').items()}

    def obter_tf(self, msg):
        """TF no instante da nuvem; reserva: a última disponível (bags / relógios desfasados)."""
        for instante in (Time.from_msg(msg.header.stamp), Time()):
            try:
                tf = self.tf_buffer.lookup_transform(REFERENCIAL, msg.header.frame_id, instante)
                self.avisou_tf = False
                return tf
            except TransformException as erro:
                ultimo_erro = erro
        if not self.avisou_tf:
            self.get_logger().warn(f'A aguardar TF: {ultimo_erro}')
            self.avisou_tf = True
        return None

    def preparar(self, msg, tf, p):
        """Nuvem -> (pontos em base_footprint, anel, posição do sensor), já filtrada."""
        tem_ring = any(f.name == 'ring' for f in msg.fields)
        campos = ('x', 'y', 'z') + (('ring',) if tem_ring else ())
        dados = point_cloud2.read_points(msg, field_names=campos, skip_nans=False)
        pts = np.column_stack([dados[k].reshape(-1) for k in 'xyz']).astype(np.float64)

        ok = np.isfinite(pts).all(axis=1) & (np.linalg.norm(pts, axis=1) > p['distancia_min'])
        pts = pts[ok]
        if tem_ring:
            anel = np.asarray(dados['ring']).reshape(-1)[ok].astype(np.int32)
        else:
            if not self.avisou_ring:
                self.get_logger().warn("Nuvem sem campo 'ring': a estimar o anel pela elevacao.")
                self.avisou_ring = True
            anel = anel_por_elevacao(pts, p['passo_elevacao'])

        t, q = tf.transform.translation, tf.transform.rotation
        translacao = np.array([t.x, t.y, t.z])
        rotacao = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
        pts = pts @ rotacao.T + translacao

        manter = np.ones(len(pts), dtype=bool)
        if p['excluir_veiculo']:
            manter &= ~dentro_caixa(pts, p, 'veiculo_')
        if p['ativar_roi']:
            manter &= dentro_caixa(pts, p)
        return pts[manter], anel[manter], translacao

    def processar_nuvem(self, msg):
        tf = self.obter_tf(msg)
        if tf is None:
            return
        p = self.parametros()
        pts, anel, translacao = self.preparar(msg, tf, p)
        if len(pts) == 0:
            return

        coef = ajustar_superficie(pts, p, self.rng)
        if coef is None:
            coef = self.coef_anterior
        self.coef_anterior = coef

        estrada, solo = segmentar(pts, anel, coef, p, translacao[:2])

        cab = Header(stamp=msg.header.stamp, frame_id=REFERENCIAL)
        mascaras = {'estrada': estrada, 'solo': solo, 'obstaculos': ~solo,
                    'nuvem_filtrada': slice(None)}
        for nome, m in mascaras.items():
            self.pubs[nome].publish(
                point_cloud2.create_cloud_xyz32(cab, pts[m].astype(np.float32)))

        self.contador += 1
        if self.contador % 20 == 0:
            self.get_logger().info(
                f'Nuvem {self.contador}: {int(estrada.sum())} estrada | '
                f'{int(solo.sum())} solo | {int((~solo).sum())} obstaculos')


def main():
    rclpy.init()
    no = None
    try:
        no = SegmentacaoSolo()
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
