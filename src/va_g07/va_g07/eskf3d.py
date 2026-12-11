"""ESKF 3D (GNSS/INS loosely-coupled, estilo INSPVA): o filtro partilhado pelos dois modos de funcionamento.

  - OFFLINE:     outros/Código/Interpretação_dados.py lê o MCAP gravado e entrega as medições a Eskf3D, por ordem.
  - TEMPO REAL:  o nó ROS 2 va_g07/eskf3d_no.py recebe as mensagens dos sensores e entrega-as a
                 LocalizadorTempoReal, que as ordena no tempo, inicializa o filtro e chama Eskf3D.

Só usa numpy (sem ROS nem matplotlib): corre no Windows, no Linux e dentro do Docker.
Os parâmetros do filtro (E3D_*) estão AQUI e valem para os dois modos: afina-se uma vez, num só sítio.

Estado nominal [p(3), v(3), quaternião, b_a(3), b_g(3), k]; erro-estado de 16 [δp, δv, δθ, δb_a, δb_g, δk].
Referencial de navegação local ENU (x = Este, y = Norte, z = Cima), com origem no 1.º fix GNSS.
Previsão strapdown com a IMU (compensa a gravidade); correções: posição 3D do /fix (no base_link), velocidade
GNSS 3D (/bestvel), odómetro (longitudinal k·v_odo + não-holonómica lateral e vertical, no centro do eixo traseiro),
auxílio do CAN (taxa de guinada do modelo bicicleta) e nivelamento pelo acelerómetro. O estado p é a posição do IMU.
"""
import bisect
import heapq
import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np

# ##########################################################################################
#                       PARÂMETROS DO ESKF 3D (offline e tempo real)
# ##########################################################################################
# A "nossa solução". Filtro de erro-estado 3D: atitude completa (roll/pitch/yaw) do giroscópio, COM compensação
# da gravidade (o ESKF 2D, no script Interpretação_dados_ESKF2D.py, não a tem).
# k = fator de escala do odómetro (como no EKF): sem ele o odómetro, que mede ~9 % a mais, fazia o filtro "andar"
# demais na cave.
GRAVIDADE = 9.80665         # m/s² (referencial de navegação ENU: g = [0, 0, -GRAVIDADE])
E3D_SIGMA_ACEL = 0.05       # ruído do acelerómetro (m/s²/√Hz -> m/s² por amostra) na previsão da velocidade
E3D_SIGMA_GIRO = 0.002      # ruído do giroscópio (rad/s) na previsão da atitude
E3D_SIGMA_BIAS_A = 1e-3     # random-walk do bias do acelerómetro (m/s² por √s)
E3D_SIGMA_BIAS_G = 1e-6     # random-walk do bias do giroscópio (rad/s por √s), igual ao EKF (EKF_SIGMA_BIAS). Com
                            # 1e-5 o bias z "derivava" no minuto antes da cave (0,147 º/s vs 0,106 real a céu aberto)
                            # e, sem GNSS, esse erro tirava ~5º de rotação: −5 m de erro lateral à saída do túnel.
E3D_SIGMA_ESCALA = 1e-5     # random-walk do fator de escala do odómetro (por √s), igual ao EKF
E3D_SIGMA_POS_V = 2.0       # erro da posição vertical GNSS (m; a altura GNSS é pior que a horizontal)
E3D_SIGMA_VEL = 0.1         # erro da velocidade GNSS /bestvel (m/s)
E3D_SIGMA_ODO = 0.5         # erro da velocidade longitudinal do odómetro (m/s) por amostra. O odómetro entra a
                            # ~70 Hz e os seus erros (escala, glitches do encoder, modelo da roda) não são
                            # independentes de amostra para amostra: com 0.15 o filtro ficava confiante demais
                            # (σ ≈ 0.1 m), ignorava o GNSS no arranque e afastava-se ~10 m. 0.5-1.0 dá o mesmo.
E3D_SIGMA_NOHOLO = 0.2      # restrição não-holonómica: velocidade lateral/vertical do corpo ≈ 0 (m/s)
E3D_SIGMA_CAN = 0.05        # auxílio do CAN: ruído da taxa de guinada do modelo bicicleta (rad/s)
E3D_SIGMA_NIVEL = 3.0       # nivelamento pelo acelerómetro: fixa roll/pitch à gravidade. σ grande (m/s²) para
                            # tolerar a aceleração real do movimento e só corrigir a inclinação a longo prazo
# σ inicial: pos E,N (m, do GNSS), pos U (m), vel (m/s, ×3), atitude roll/pitch/yaw (rad), b_a (m/s², ×3),
# b_g (rad/s, ×3), escala do odómetro
E3D_P0 = (0.3, 0.3, 3.0, 1.0, 1.0, 1.0, math.radians(2), math.radians(2), math.radians(3),
          0.1, 0.1, 0.1, 0.01, 0.01, 0.01, 0.05)
E3D_LIMIAR_NIS = 16.3       # portão de outliers do GNSS (posição 3D, χ² 3 g.l. a 0,1 %)
E3D_SIGMA_POS_DIST = 0.02   # sem GNSS, o σ horizontal da posição cresce esta fração da distância percorrida desde o
                            # último fix aceite (~2 %: erro de escala do odómetro + rumo). O modelo do filtro só vê o
                            # ruído branco das medições e fica otimista (σ ~0,7 m à saída da cave, erro real ~5 m);
                            # com isto o σ acompanha o erro e, quando o GNSS volta, o filtro aceita a correção logo

R_TERRA = 6378137.0


# ##########################################################################################
#                                  QUATERNIÕES E ROTAÇÕES
# ##########################################################################################
# Quaternião q = [w, x, y, z], unitário, rotação CORPO -> NAVEGAÇÃO (v_nav = R(q)·v_corpo). Erro de atitude
# global: R_verdadeiro = (I + [δθ]×)·R  -> injeção por multiplicação à esquerda. Convenções validadas
# numericamente contra o INSPVA (roll/pitch/yaw) - ver a janela de atitude do Interpretação_dados.py.
def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def quat_mult(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                     w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                     w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def quat_para_R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def quat_de_euler(roll, pitch, yaw):             # ZYX (nav = Rz(yaw)·Ry(pitch)·Rx(roll))
    cr, sr = math.cos(roll / 2), math.sin(roll / 2)
    cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
    cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
    return np.array([cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
                     cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy])


def R_para_euler(R):                             # -> (roll, pitch, yaw) em rad
    yaw = math.atan2(R[1, 0], R[0, 0])
    pitch = math.atan2(-R[2, 0], math.hypot(R[2, 1], R[2, 2]))
    roll = math.atan2(R[2, 1], R[2, 2])
    return roll, pitch, yaw


def quat_de_rotvec(v):                           # vetor de rotação (rad) -> quaternião
    th = float(np.linalg.norm(v))
    if th < 1e-9:
        return np.array([1.0, 0.5 * v[0], 0.5 * v[1], 0.5 * v[2]])
    e = v / th
    return np.array([math.cos(th / 2), *(math.sin(th / 2) * e)])


def inclinacao_de_acel(a0):
    """Roll e pitch (rad) a partir da força específica medida com o carro parado (só gravidade)."""
    return math.atan2(a0[1], a0[2]), math.atan2(-a0[0], math.hypot(a0[1], a0[2]))


# ##########################################################################################
#                                        O FILTRO
# ##########################################################################################
@dataclass
class Saida:
    """Uma estimativa do ESKF 3D (dada a cada amostra do odómetro), no base_link."""
    t: float                    # s (relógio dos sensores)
    e: float                    # posição Este / Norte / Cima (m, referencial local)
    n: float
    u: float
    sig_e: float                # σ da posição Este / Norte (m)
    sig_n: float
    roll: float                 # atitude (rad); yaw ENU (0 = Este, anti-horário)
    pitch: float
    yaw: float
    v_nav: tuple                # velocidade E, N, Cima (m/s)
    k: float                    # fator de escala do odómetro
    lat: float = float('nan')   # preenchidos pelo LocalizadorTempoReal (posição em graus)
    lon: float = float('nan')


class Eskf3D:
    """ESKF 3D incremental: iniciar() uma vez e depois uma chamada por medição, POR ORDEM DE TEMPO.
    Cada chamada propaga primeiro o estado com a última amostra da IMU até ao instante da medição."""
    NE = 16                                                      # n.º de erro-estados

    def __init__(self, pos_imu, wheel_base, rejeicao_max_s=0.5, reabrir_p_m=5.0):
        self.L = -np.asarray(pos_imu, float)                     # IMU -> base_link no corpo (frente, esq., cima)
        # IMU -> centro do eixo traseiro (onde o odómetro mede e não há derrapagem lateral nem vertical); o eixo
        # está meia distância entre eixos atrás do base_link e 10 cm abaixo dele (o base_link está 10 cm acima dos eixos)
        self.D_EIXO = np.array([-wheel_base / 2, 0.0, -0.1]) - np.asarray(pos_imu, float)
        self.wheel_base = wheel_base
        self.rejeicao_max_s = rejeicao_max_s     # GNSS rejeitado seguido durante mais do que isto volta a ser aceite
        self.reabrir_p_m = reabrir_p_m           # ... e a incerteza da posição sobe para pelo menos isto (m)
        self.g_nav = np.array([0.0, 0.0, -GRAVIDADE])
        self.I_NE = np.eye(self.NE)
        self.Qc_a, self.Qc_g = E3D_SIGMA_ACEL ** 2, E3D_SIGMA_GIRO ** 2
        self.Qc_ba, self.Qc_bg, self.Qc_k = E3D_SIGMA_BIAS_A ** 2, E3D_SIGMA_BIAS_G ** 2, E3D_SIGMA_ESCALA ** 2
        self.iniciado = False

    # ------------------------------------------------------------------ inicialização
    def iniciar(self, t, pos_base, var_pos, roll, pitch, yaw, v0, a_atual, w_atual):
        """pos_base: posição do base_link (E, N, Cima) no instante t (o 1.º fix); var_pos: variância do fix (m²);
        roll/pitch/yaw: atitude inicial (rad); v0: velocidade E, N, Cima; a_atual, w_atual: última amostra da IMU."""
        self.q = quat_de_euler(roll, pitch, yaw)
        R = quat_para_R(self.q)
        self.p = np.asarray(pos_base, float) - R @ self.L        # posição do IMU = base_link - braço (em nav)
        self.v = np.array(v0, dtype=float)
        self.b_a = np.zeros(3)
        self.b_g = np.zeros(3)
        self.k = 1.0                                             # escala do odómetro
        self.P = np.diag(np.square(E3D_P0))
        self.P[0, 0] = self.P[1, 1] = var_pos + E3D_P0[0] ** 2
        self.cur_a = np.array(a_atual, dtype=float)
        self.cur_w = np.array(w_atual, dtype=float)
        self.t = t
        self.t_rej = None                                        # início da sequência atual de rejeições do GNSS
        self.d_sem_gnss, self.t_odo_ant = 0.0, None              # distância desde o último fix GNSS aceite
        self.iniciado = True

    # ------------------------------------------------------------------ previsão e correção
    def _prever(self, dt):
        if dt <= 0:
            return
        p, v, q, P = self.p, self.v, self.q, self.P
        R = quat_para_R(q)
        f = self.cur_a - self.b_a                                # força específica (corpo)
        a_nav = R @ f + self.g_nav
        p = p + v * dt + 0.5 * a_nav * dt * dt
        v = v + a_nav * dt
        q = quat_mult(q, quat_de_rotvec((self.cur_w - self.b_g) * dt))
        q = q / np.linalg.norm(q)
        NE = self.NE
        F = np.zeros((NE, NE))
        F[0:3, 3:6] = np.eye(3)
        F[3:6, 6:9] = -skew(R @ f)
        F[3:6, 9:12] = -R
        F[6:9, 12:15] = -R
        Phi = self.I_NE + F * dt
        Q = np.zeros((NE, NE))
        Q[3:6, 3:6] = np.eye(3) * (self.Qc_a * dt * dt)
        Q[6:9, 6:9] = np.eye(3) * (self.Qc_g * dt * dt)
        Q[9:12, 9:12] = np.eye(3) * (self.Qc_ba * dt)
        Q[12:15, 12:15] = np.eye(3) * (self.Qc_bg * dt)
        Q[15, 15] = self.Qc_k * dt
        self.p, self.v, self.q, self.P = p, v, q, Phi @ P @ Phi.T + Q

    def _avancar(self, t):
        """Propaga o estado até t com a última amostra da IMU."""
        self._prever(t - self.t)
        self.t = max(self.t, t)

    def _aplicar(self, H, resid, Rm):
        P = self.P
        S = H @ P @ H.T + Rm
        K = P @ H.T @ np.linalg.inv(S)
        dx = K @ resid
        self.p = self.p + dx[0:3]
        self.v = self.v + dx[3:6]
        q = quat_mult(quat_de_rotvec(dx[6:9]), self.q)           # erro global -> multiplica à esquerda
        self.q = q / np.linalg.norm(q)
        self.b_a = self.b_a + dx[9:12]
        self.b_g = self.b_g + dx[12:15]
        self.k = self.k + dx[15]
        self.P = (self.I_NE - K @ H) @ P
        return S

    # ------------------------------------------------------------------ medições
    def imu(self, t, a, w):
        """Nova amostra da IMU (eixos do veículo: m/s², rad/s): passa a ser usada na previsão a partir de t."""
        self._avancar(t)
        self.cur_a, self.cur_w = a, w

    def fix(self, t, pos_base, var):
        """Posição GNSS 3D do base_link (E, N, Cima, m) com variância horizontal var (m²).
        Devolve (inovação E/N, σ da inovação E/N, aceite)."""
        self._avancar(t)
        R = quat_para_R(self.q)
        hx = self.p + R @ self.L
        H = np.zeros((3, self.NE))
        H[:, 0:3] = np.eye(3)
        H[:, 6:9] = -skew(R @ self.L)
        Rm = np.diag([var, var, E3D_SIGMA_POS_V ** 2])
        resid = np.array([pos_base[0], pos_base[1], pos_base[2]]) - hx
        S = H @ self.P @ H.T + Rm
        nis = float(resid @ np.linalg.inv(S) @ resid)
        ok = nis <= E3D_LIMIAR_NIS
        if not ok:
            self.t_rej = t if self.t_rej is None else self.t_rej
            ok = t - self.t_rej > self.rejeicao_max_s
            if ok:                       # o filtro divergiu: reabre P para poder voltar ao GNSS
                self.P[0, 0] = max(self.P[0, 0], self.reabrir_p_m ** 2)
                self.P[1, 1] = max(self.P[1, 1], self.reabrir_p_m ** 2)
        if ok:
            self.t_rej, self.d_sem_gnss = None, 0.0
            S = self._aplicar(H, resid, Rm)
        return resid[:2], np.sqrt(np.diag(S)[:2]), ok

    def velocidade(self, t, v_nav):
        """Velocidade GNSS 3D (E, N, Cima, m/s), do /bestvel."""
        self._avancar(t)
        H = np.zeros((3, self.NE))
        H[:, 3:6] = np.eye(3)
        resid = np.array([v_nav[0], v_nav[1], v_nav[2]]) - self.v
        self._aplicar(H, resid, np.eye(3) * E3D_SIGMA_VEL ** 2)

    def odometro(self, t, v_odo, delta=None):
        """Velocidade do centro do eixo traseiro (m/s) e ângulo das rodas da frente (rad, opcional, do CAN).
        Inclui o nivelamento pelo acelerómetro. Devolve a estimativa (Saida) neste instante."""
        self._avancar(t)
        R = quat_para_R(self.q)
        # incerteza da posição proporcional à distância sem GNSS: σ_extra = E3D_SIGMA_POS_DIST·d. Soma-se a
        # diferença das variâncias (d_novo² − d²), para o total acumulado ser (rel·d)² e não a soma de passos
        if self.t_odo_ant is not None:
            d_novo = self.d_sem_gnss + abs(v_odo) * (t - self.t_odo_ant)
            dvar = E3D_SIGMA_POS_DIST ** 2 * (d_novo ** 2 - self.d_sem_gnss ** 2)
            self.P[0, 0] += dvar
            self.P[1, 1] += dvar
            self.d_sem_gnss = d_novo
        self.t_odo_ant = t
        # velocidade do centro do eixo traseiro no corpo: v_IMU + ω × (eixo - IMU)
        vb = R.T @ self.v + np.cross(self.cur_w - self.b_g, self.D_EIXO)
        H = np.zeros((3, self.NE))
        H[:, 3:6] = R.T
        H[:, 6:9] = R.T @ skew(self.v)
        H[0, 15] = -v_odo                                        # h_x = vb_x - k·v_odo
        resid = np.array([self.k * v_odo, 0.0, 0.0]) - vb
        Rm = np.diag([E3D_SIGMA_ODO ** 2, E3D_SIGMA_NOHOLO ** 2, E3D_SIGMA_NOHOLO ** 2])
        self._aplicar(H, resid, Rm)
        if delta is not None:                                    # auxílio do CAN: fixa o bias do giroscópio em z
            vb = quat_para_R(self.q).T @ self.v + np.cross(self.cur_w - self.b_g, self.D_EIXO)
            w_can = vb[0] * math.tan(delta) / self.wheel_base
            H = np.zeros((1, self.NE))
            H[0, 14] = 1.0
            resid = np.array([self.cur_w[2] - w_can]) - self.b_g[2]
            self._aplicar(H, resid, np.array([[E3D_SIGMA_CAN ** 2]]))
        # nivelamento pelo acelerómetro: ao parar, a força específica = gravidade no corpo -> observa roll/pitch.
        # σ grande (E3D_SIGMA_NIVEL) ignora a aceleração dinâmica e só fixa a inclinação a longo prazo.
        Rq = quat_para_R(self.q)
        u_g = np.array([0.0, 0.0, GRAVIDADE])
        h_lvl = Rq.T @ u_g + self.b_a
        H = np.zeros((3, self.NE))
        H[:, 6:9] = Rq.T @ skew(u_g)
        H[:, 9:12] = np.eye(3)
        resid = self.cur_a - h_lvl
        self._aplicar(H, resid, np.eye(3) * E3D_SIGMA_NIVEL ** 2)
        R = quat_para_R(self.q)
        ant = self.p + R @ self.L                                # base_link
        sig = np.sqrt(np.clip(np.diag(self.P)[:2], 0, None))
        roll, pitch, yaw = R_para_euler(R)
        return Saida(t, ant[0], ant[1], ant[2], sig[0], sig[1], roll, pitch, yaw, tuple(self.v), self.k)


# ##########################################################################################
#                       TEMPO REAL: mensagens soltas -> medições ordenadas
# ##########################################################################################
@dataclass
class ParametrosCarro:
    """Adaptação ao carro usada no tempo real. Os valores por omissão são os do Interpretação_dados.py
    (secção "ADAPTAÇÃO AO CARRO" e "PROCESSAMENTO"): se mudares um lá, muda-o também aqui
    (ou no config/params.yaml, que se sobrepõe a estes no nó ROS 2)."""
    wheel_base: float = 2.7                 # distância entre eixos (m)
    pos_imu: tuple = (-1.3, -0.5, 0.5)      # IMU do SPAN em relação ao base_link (m); substituído pelo /tf_static
    imu_taxa: float = 200.0                 # Hz do RAWIMUSX (ADIS16488)
    # eixos do VEÍCULO a partir dos eixos do IMU: {eixo do veículo: (eixo do IMU, sinal)}
    eixos_imu: dict = field(default_factory=lambda: {'x': ('y', -1), 'y': ('z', +1), 'z': ('x', -1)})
    enc_m_por_contagem: float = 0.000486    # metros por unidade da contagem do encoder
    enc_vel_max: float = 30.0               # m/s: saltos do encoder acima disto são glitches
    enc_dt_min: float = 1e-3                # s: Δt mínimo entre amostras do encoder
    y_encoder: float = 0.72                 # posição lateral da roda do encoder (m, + = esquerda)
    relacao_direcao: float = 1.0            # 1: o /can/steering_angle já é o ângulo das RODAS
    sigma_gps_omissao: float = 1.0          # σ do /fix quando não traz covariância (m)
    sigma_max_fix: float = 5.0              # /fix com σ acima disto é o INS em modo livre, não GNSS (m)
    bestvel_tipos_rejeitados: tuple = (0, 19)   # 0 = NONE, 19 = PROPAGATED
    ins_estados_validos: tuple = (3, 7)     # INS_SOLUTION_GOOD, INS_ALIGNMENT_COMPLETE
    sigma_rumo_ins_max: float = math.radians(2.0)   # rumo do INS só serve para iniciar com σ menor que isto
    rejeicao_max_s: float = 0.5             # EKF_REJEICAO_MAX_S
    reabrir_p_m: float = 5.0                # EKF_REABRIR_P_M

    @property
    def escala_acel(self):                  # contagem -> m/s²
        return 200 / 2 ** 31 * self.imu_taxa

    @property
    def escala_giro(self):                  # contagem -> rad/s
        return math.radians(720 / 2 ** 31) * self.imu_taxa


def tempo_header(msg):
    """header.stamp em segundos, ou None se a mensagem não tiver header (ou o stamp for 0)."""
    h = getattr(msg, 'header', None)
    if h is None:
        return None
    t = h.stamp.sec + h.stamp.nanosec * 1e-9
    return t if t > 0 else None


class RelogioSensores:
    """Dá um instante, no relógio dos header.stamp, a mensagens sem header (o /encoder/posicao é std_msgs/Int64).
    Guarda a diferença (stamp - hora de chegada) das mensagens com header nos últimos `janela` s e usa a maior
    (a de menor atraso). No carro é ~0 (o driver carimba com a hora do portátil); num bag reproduzido é a
    diferença entre a hora da gravação e a de agora, e assim o encoder fica alinhado com os outros sensores."""

    def __init__(self, janela=2.0, salto=5.0):
        self.janela = janela
        self.salto = salto                  # s: uma diferença que muda mais do que isto é um salto do relógio
        self._d = deque()                   # (chegada, diferença), diferenças decrescentes (máximo à esquerda)

    def referencia(self, stamp, chegada):
        d = stamp - chegada
        if self._d and abs(d - self._d[0][1]) > self.salto:
            self._d.clear()                 # o bag recomeçou (--loop) ou o relógio saltou
        while self._d and self._d[-1][1] <= d:
            self._d.pop()
        self._d.append((chegada, d))
        while self._d[0][0] < chegada - self.janela:
            self._d.popleft()

    def converter(self, chegada):
        """Instante no relógio dos sensores, ou None enquanto não houver referência (ainda sem IMU)."""
        return chegada + self._d[0][1] if self._d else None


class LocalizadorTempoReal:
    """Recebe as mensagens dos sensores tal como chegam (objetos ROS 2 ou mensagens lidas de um MCAP: os campos têm
    os mesmos nomes), aplica as mesmas conversões e filtros do Interpretação_dados.py, ordena-as pelo instante de
    medição (espera `atraso` s pelas que chegam atrasadas) e alimenta o Eskf3D.

    Tipos de mensagem: 'imu' (RAWIMUSX), 'fix' (NavSatFix), 'vel' (BESTVEL), 'odo' (Int64, contagem do encoder),
    'can' (AckermannDriveStamped), 'ins' (INSPVA), 'insx' (INSPVAX), 'tf' (TFMessage do /tf_static).

    Inicialização: espera por 1 s de IMU (roll/pitch pela gravidade), pelo INS alinhado (INSPVA no estado 3/7 com o
    σ do rumo do INSPVAX < sigma_rumo_ins_max) e por um /fix válido; arranca nesse fix com o rumo do INS.
    (O offline começa logo no 1.º fix, com o rumo do INS projetado para trás; em tempo real não se sabe o futuro.)"""
    # ordem das medições com o mesmo instante (a mesma do offline: IMU, posição, velocidade, odómetro)
    _ORDEM = {'imu': 0, 'fix': 1, 'vel': 2, 'odo': 3, 'ins': 4, 'insx': 5}
    SALTO_TEMPO = 5.0                       # s: a IMU a saltar mais do que isto no tempo reinicia o filtro

    def __init__(self, carro=None, atraso=0.1, frame_base='base_link', frame_imu='imu_link'):
        self.c = carro or ParametrosCarro()
        self.atraso = atraso
        self.frame_base, self.frame_imu = frame_base, frame_imu
        self.contagens = {'tardias': 0, 'futuras': 0, 'fix_rejeitados': 0, 'enc_glitch': 0, 'saidas': 0,
                          'reinicios': 0}
        self._reiniciar()

    def _reiniciar(self):
        """Estado inicial (também depois de um salto no tempo: bag reproduzido com --loop, relógio acertado)."""
        self.filtro = None
        self.t_inicio = None
        self._fila = []                     # heap (t, ordem, seq, tipo, dados)
        self._seq = 0
        self._t_max = -math.inf             # maior instante de medição recebido
        self._t_proc = -math.inf            # instante da última medição processada
        self._can_t, self._can_d = [], []   # histórico do ângulo da roda (ordenado)
        self._enc_ant = None                # (t, contagem) da amostra anterior do encoder
        self._delta_odo_ant = None          # ângulo da roda na amostra válida anterior do odómetro
        self._imu_ini = []                  # acelerações do 1.º segundo (inclinação inicial)
        self._t_imu0 = None
        self._imu_ult = None                # última amostra da IMU (a, w)
        self._vel_ult = None                # (t, v) última velocidade GNSS válida
        self._sig_rumo = None               # σ do rumo do último INSPVAX (rad)
        self._ins_ult = None                # (t, yaw ENU) último rumo válido do INS
        self.origem = None                  # (lat0, lon0, alt0) = 1.º fix usado

    # ------------------------------------------------------------------ estado
    @property
    def estado(self):
        if self.filtro is not None:
            return 'ativo'
        if self._t_imu0 is None:
            return 'à espera da IMU'
        if self._ins_ult is None:
            return 'à espera do INS alinhado (rumo com σ < %.1fº)' % math.degrees(self.c.sigma_rumo_ins_max)
        return 'à espera de um /fix válido'

    # ------------------------------------------------------------------ entrada
    def mensagem(self, tipo, msg, t_sem_header=None):
        """Entrega uma mensagem. t_sem_header: instante a usar se a mensagem não tiver header (encoder).
        Devolve a lista de estimativas (Saida) que ficaram prontas."""
        if tipo == 'tf':
            self._tf(msg)
            return []
        t = tempo_header(msg)
        if t is None:
            t = t_sem_header
        if t is None:
            return []
        if self._t_max > -math.inf and not (self._t_proc - self.SALTO_TEMPO <= t <= self._t_max + self.SALTO_TEMPO):
            if tipo != 'imu':               # instante muito longe do dos outros sensores
                self.contagens['futuras' if t > self._t_max else 'tardias'] += 1
                return []
            self.contagens['reinicios'] += 1    # a própria IMU saltou: o tempo mudou mesmo -> recomeça
            self._reiniciar()
        dados = self._converter(tipo, msg)
        if dados is None:
            return []
        if tipo == 'can':                   # o ângulo da roda é só interpolado: vai para o histórico
            i = bisect.bisect_right(self._can_t, t)
            self._can_t.insert(i, t)
            self._can_d.insert(i, dados)
        elif t < self._t_proc:              # chegou depois de o filtro já ter passado este instante
            self.contagens['tardias'] += 1
        else:
            heapq.heappush(self._fila, (t, self._ORDEM[tipo], self._seq, tipo, dados))
            self._seq += 1
        self._t_max = max(self._t_max, t)
        return self._processar(self._t_max - self.atraso)

    def terminar(self):
        """Processa tudo o que está na fila (fim do ficheiro / paragem do nó)."""
        return self._processar(math.inf)

    # ------------------------------------------------------------------ conversões (iguais às do offline)
    def _converter(self, tipo, msg):
        c = self.c
        if tipo == 'imu':
            # RAWIMUSX traz -Y (y_acc, y_gyro com sinal trocado), por isso troca-se o sinal aqui
            bruto_a = {'x': msg.x_acc, 'y': -msg.y_acc, 'z': msg.z_acc}
            bruto_g = {'x': msg.x_gyro, 'y': -msg.y_gyro, 'z': msg.z_gyro}
            ea, eg = c.escala_acel, c.escala_giro
            a = np.array([sn * bruto_a[e] * ea for e, sn in (c.eixos_imu[k] for k in 'xyz')])
            w = np.array([sn * bruto_g[e] * eg for e, sn in (c.eixos_imu[k] for k in 'xyz')])
            return a, w
        if tipo == 'fix':
            if msg.status.status < 0 or not (math.isfinite(msg.latitude) and math.isfinite(msg.longitude)):
                return None                 # sem solução (cave, túnel)
            cov = msg.position_covariance
            var = (max(cov[0], cov[4]) if msg.position_covariance_type > 0 and cov[0] > 0
                   else c.sigma_gps_omissao ** 2)
            if math.sqrt(var) > c.sigma_max_fix:
                return None                 # posição do INS em modo livre, não é GNSS
            return msg.latitude, msg.longitude, msg.altitude, var
        if tipo == 'vel':
            if msg.sol_status.status != 0:  # 0 = SOL_COMPUTED
                return None
            if getattr(msg.vel_type, 'type', msg.vel_type) in c.bestvel_tipos_rejeitados:
                return None                 # PROPAGATED: velocidade extrapolada pelo INS livre
            trk = math.radians(msg.trk_gnd)
            return msg.hor_speed * math.sin(trk), msg.hor_speed * math.cos(trk), msg.ver_speed
        if tipo == 'odo':
            return int(msg.data)
        if tipo == 'can':
            return msg.drive.steering_angle / c.relacao_direcao
        if tipo == 'ins':
            if msg.status.status not in c.ins_estados_validos:
                return None
            az = math.radians(msg.azimuth)  # graus a partir do Norte, horário -> rumo ENU (0 = Este, anti-horário)
            return math.atan2(math.cos(az), math.sin(az))
        if tipo == 'insx':
            return math.radians(msg.azimuth_stdev)
        raise ValueError(f'tipo de mensagem desconhecido: {tipo}')

    def _tf(self, msg):
        for tr in msg.transforms:
            if (tr.header.frame_id == self.frame_base and tr.child_frame_id == self.frame_imu
                    and self.filtro is None):
                tl = tr.transform.translation
                self.c.pos_imu = (tl.x, tl.y, tl.z)

    def _angulo_roda(self, t):
        """Ângulo da roda no instante t, interpolado (como o np.interp do offline); None sem CAN."""
        ts, ds = self._can_t, self._can_d
        if not ts:
            return None
        i = bisect.bisect_right(ts, t)
        if i == 0:
            return ds[0]
        if i == len(ts):
            return ds[-1]
        t0, t1 = ts[i - 1], ts[i]
        return ds[i - 1] + (ds[i] - ds[i - 1]) * (t - t0) / (t1 - t0) if t1 > t0 else ds[i]

    # ------------------------------------------------------------------ processamento por ordem
    def _processar(self, limite):
        saidas = []
        while self._fila and self._fila[0][0] <= limite:
            t, _, _, tipo, dados = heapq.heappop(self._fila)
            self._t_proc = t
            s = self._medicao(t, tipo, dados)
            if s is not None:
                saidas.append(s)
        # o histórico do CAN só é preciso à volta do instante que está a ser processado
        if len(self._can_t) > 2000:
            k = max(0, bisect.bisect_left(self._can_t, self._t_proc - 2.0) - 1)
            del self._can_t[:k], self._can_d[:k]
        self.contagens['saidas'] += len(saidas)
        return saidas

    def _medicao(self, t, tipo, dados):
        c, f = self.c, self.filtro
        if tipo == 'imu':
            a, w = dados
            if self._t_imu0 is None:
                self._t_imu0 = t
            if t < self._t_imu0 + 1.0:
                self._imu_ini.append(a)
            self._imu_ult = (a, w)
            if f is not None:
                f.imu(t, a, w)
        elif tipo == 'insx':
            self._sig_rumo = dados
        elif tipo == 'ins':
            if self._sig_rumo is not None and self._sig_rumo <= c.sigma_rumo_ins_max:
                self._ins_ult = (t, dados)
        elif tipo == 'vel':
            self._vel_ult = (t, dados)
            if f is not None:
                f.velocidade(t, dados)
        elif tipo == 'fix':
            lat, lon, alt, var = dados
            if f is None:
                self._iniciar(t, lat, lon, alt, var)
                return None
            _, _, ok = f.fix(t, self._local(lat, lon, alt), var)
            if not ok:
                self.contagens['fix_rejeitados'] += 1
        elif tipo == 'odo':
            return self._odometro(t, dados)
        return None

    def _odometro(self, t, contagem):
        """Velocidade do encoder (Δcontagem/Δt, sem glitches) -> centro do eixo traseiro -> filtro."""
        c, ant = self.c, self._enc_ant
        self._enc_ant = (t, contagem)
        if ant is None:
            return None
        dt = t - ant[0]
        if dt < c.enc_dt_min:
            self.contagens['enc_glitch'] += 1
            return None
        v = abs(contagem - ant[1]) * c.enc_m_por_contagem / dt
        if v > c.enc_vel_max:
            self.contagens['enc_glitch'] += 1
            return None
        delta = self._angulo_roda(t)
        if delta is not None:
            # velocidade da roda do encoder -> velocidade do centro do eixo traseiro (Y_ENCODER), com o ângulo médio
            # do intervalo
            d_ant = self._delta_odo_ant if self._delta_odo_ant is not None else delta
            u = (delta + d_ant) / 2
            v = v / (1 - c.y_encoder * math.tan(u) / c.wheel_base)
            self._delta_odo_ant = delta
        if self.filtro is None:
            return None
        s = self.filtro.odometro(t, v, delta)
        s.lat, s.lon = self._latlon(s.e, s.n)
        return s

    # ------------------------------------------------------------------ inicialização e referencial local
    def _iniciar(self, t, lat, lon, alt, var):
        if not self._imu_ini or self._t_imu0 is None or t < self._t_imu0 + 1.0:
            return                          # ainda não há 1 s de IMU
        if self._ins_ult is None or t - self._ins_ult[0] > 1.0:
            return                          # o INS ainda não deu um rumo fiável
        self.origem = (lat, lon, alt)
        roll0, pitch0 = inclinacao_de_acel(np.mean(self._imu_ini, axis=0))
        v0 = self._vel_ult[1] if self._vel_ult is not None and t - self._vel_ult[0] <= 0.5 else (0.0, 0.0, 0.0)
        a, w = self._imu_ult
        self.filtro = Eskf3D(self.c.pos_imu, self.c.wheel_base, self.c.rejeicao_max_s, self.c.reabrir_p_m)
        self.filtro.iniciar(t, (0.0, 0.0, 0.0), var, roll0, pitch0, self._ins_ult[1], v0, a, w)
        self.t_inicio = t

    def _local(self, lat, lon, alt):
        lat0, lon0, alt0 = self.origem
        return (math.radians(lon - lon0) * R_TERRA * math.cos(math.radians(lat0)),
                math.radians(lat - lat0) * R_TERRA, alt - alt0)

    def _latlon(self, e, n):
        lat0, lon0, _ = self.origem
        return (lat0 + math.degrees(n / R_TERRA),
                lon0 + math.degrees(e / (R_TERRA * math.cos(math.radians(lat0)))))
