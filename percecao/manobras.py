"""
manobras.py — MUDANÇA DE FAIXA / ULTRAPASSAGEM com trajetórias candidatas em Frenet
(guia da parte 2, passos 2 a 4; teórica 11).

A estrada é uma linha de centro da faixa no base_link:
  - com GNSS (grupo G7): a rota gravada (CSV lat,lon) posta no base_link pela pose do carro;
  - sem GNSS: uma reta ao longo do carro, deslocada para o centro da faixa medido pela câmara
    (as linhas da faixa, atrás do carro, dão o afastamento do carro ao centro).
Sobre ela geram-se CANDIDATAS: partem do carro e acabam, ao fim de T segundos, com um
afastamento lateral d_final (0 = ficar; +L = faixa da esquerda; -L = da direita), sem
velocidade nem aceleração lateral no início e no fim (polinómio de 5.º grau, 10u³-15u⁴+6u⁵),
a velocidade constante. Custo = pico da aceleração lateral + 0,1 x |d_final| (o do guia).

O trabalho do grupo (câmara traseira) e do G04 (LiDAR traseiro) é INVALIDAR: cada veículo
atrás ou ao lado é um ALVO previsto ao longo da estrada (s avança à sua velocidade =
velocidade do carro + velocidade de aproximação medida; d fica constante, como no guia: numa
curva, uma previsão em linha reta tirava o alvo da estrada). Uma candidata é inválida se, num
mesmo instante, o carro e o alvo se sobrepõem (retângulos em s e d, com margem que cresce com
a distância: a câmara é monocular) ou se o alvo de trás fica a menos de 1 s de nós na faixa
de destino (o intervalo de 1 s à velocidade dele, depois de entrarmos na faixa: a regra do
"não cortar a frente"). Uma linha contínua proíbe as candidatas para esse lado. A manobra escolhida é a
válida de menor custo do lado pedido (pisca); sem pisca, ficar na faixa (se ficar for inválida, a de
menor custo de todas).

Convenções: base_link com x para a FRENTE e y para a ESQUERDA do carro; d positivo = esquerda.
"""
import math

import numpy as np

PARAMS = dict(
    horizonte=6.0, dt=0.2,
    duracoes=(3.0, 4.0, 5.0),      # s: duração da mudança de faixa
    largura_faixa=3.5,             # m (a medida pela câmara substitui esta)
    comp_carro=3.4, larg_carro=1.5,
    comp_alvo={"veic": 4.5, "duas_rodas": 2.0, "lidar": 4.5},
    larg_alvo={"veic": 1.8, "duas_rodas": 0.8, "lidar": 1.8},
    margem_s=1.0, margem_d=0.3,    # m
    incerteza_d=0.06,              # m de margem por m de distância (câmara monocular)
    tempo_seguranca=1.0,           # s: intervalo mínimo ao de trás na faixa de destino
    v_alvo_desconhecida=2.0,       # m/s a mais do que nós, se a do alvo não se sabe (prudente)
    v_min=1.0,                     # m/s: abaixo disto não há manobra a avaliar
    peso_lateral=0.1,
    espera_livre=0.7,              # s: um lado só volta a "livre" depois de o estar este tempo seguido
    prova_faixa=(5.0, 2.0),        # s: e só com uma linha tracejada vista nesse lado (2 s nos últimos 5 s;
                                   #   na volta de 21/12 os reflexos tomados por linhas duram < 2 s)
    prova_parados=(3.0, 0.2),      # s: e sem veículos parados nesse lado (0,2 s nos últimos 3 s)
)

ESTADOS_LADO = ("livre", "ocupado", "proibido", "incerto")


class Estrada:
    """Linha de centro (polilinha) e coordenadas de Frenet (s ao longo, d à esquerda)."""

    def __init__(self, xs, ys):
        xs, ys = np.asarray(xs, float), np.asarray(ys, float)
        keep = np.r_[True, np.hypot(np.diff(xs), np.diff(ys)) > 1e-6]
        self.x, self.y = xs[keep], ys[keep]
        seg = np.hypot(np.diff(self.x), np.diff(self.y))
        self.s = np.r_[0.0, np.cumsum(seg)]
        self.tx = np.diff(self.x) / seg
        self.ty = np.diff(self.y) / seg

    @classmethod
    def reta(cls, y_centro=0.0, atras=60.0, frente=120.0, passo=2.0):
        xs = np.arange(-atras, frente + passo, passo)
        return cls(xs, np.full_like(xs, y_centro))

    def de_frenet(self, s, d):
        """(s, d) -> (x, y). Fora da polilinha, prolonga o primeiro/último troço."""
        s, d = np.asarray(s, float), np.asarray(d, float)
        i = np.clip(np.searchsorted(self.s, s, side="right") - 1, 0, len(self.tx) - 1)
        ds = s - self.s[i]
        x = self.x[i] + ds * self.tx[i] - d * self.ty[i]
        y = self.y[i] + ds * self.ty[i] + d * self.tx[i]
        return x, y

    def para_frenet(self, x, y):
        """(x, y) -> (s, d): projeção no troço mais próximo."""
        px, py = float(x), float(y)
        ax, ay = self.x[:-1], self.y[:-1]
        seg = np.diff(self.s)
        u = np.clip(((px - ax) * self.tx + (py - ay) * self.ty), 0.0, seg)
        qx, qy = ax + u * self.tx, ay + u * self.ty
        k = int(np.argmin(np.hypot(px - qx, py - qy)))
        if k == 0 or k == len(seg) - 1:                    # extremos: prolonga a reta
            u_k = (px - ax[k]) * self.tx[k] + (py - ay[k]) * self.ty[k]
        else:
            u_k = u[k]
        d = -(px - ax[k]) * self.ty[k] + (py - ay[k]) * self.tx[k]
        return float(self.s[k] + u_k), float(d)


def troco_da_rota(rota_en, atual, atras=40.0, frente=150.0):
    """O troço da rota (Este, Norte; plano local) à volta do carro, no base_link e no sentido
    em que o carro anda. atual = (e, n, rumo). None se o carro estiver longe da rota (> 15 m)."""
    e0, n0, rumo = atual
    d = np.hypot(rota_en[:, 0] - e0, rota_en[:, 1] - n0)
    k = int(np.argmin(d))
    if d[k] > 15.0:
        return None
    seg = np.hypot(*np.diff(rota_en, axis=0).T)
    s = np.r_[0.0, np.cumsum(seg)]
    j = min(k + 1, len(rota_en) - 1)
    i = max(j - 1, 0)
    tang = math.atan2(rota_en[j, 1] - rota_en[i, 1], rota_en[j, 0] - rota_en[i, 0])
    sentido = 1 if math.cos(tang - rumo) >= 0 else -1      # a rota pode estar ao contrário
    ds = (s - s[k]) * sentido
    m = (ds >= -atras) & (ds <= frente)
    pts = rota_en[m][:: sentido]
    if len(pts) < 2:
        return None
    c, s_ = math.cos(rumo), math.sin(rumo)
    de, dn = pts[:, 0] - e0, pts[:, 1] - n0
    return de * c + dn * s_, -de * s_ + dn * c


def perfil_lateral(d_inicial, d_final, T, t):
    """Afastamento lateral em cada instante (polinómio de 5.º grau do guia)."""
    u = np.clip(np.asarray(t, float) / T, 0.0, 1.0)
    return d_inicial + (d_final - d_inicial) * (10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5)


def gerar_candidatas(estrada, s_carro, d_carro, v, larg, p=PARAMS):
    t = np.arange(0.0, p["horizonte"] + 1e-9, p["dt"])
    cands = []
    for d_final, lado in ((0.0, "ficar"), (larg, "esquerda"), (-larg, "direita")):
        for T in p["duracoes"]:     # ficar também: voltar ao centro da faixa com calma
            d = perfil_lateral(d_carro, d_final, T, t)
            s = s_carro + v * t
            x, y = estrada.de_frenet(s, d)
            acel = np.gradient(np.gradient(d, p["dt"]), p["dt"])
            custo = float(np.max(np.abs(acel)) + p["peso_lateral"] * abs(d_final))
            cands.append(dict(t=t, s=s, d=d, x=x, y=y, T=T, d_final=d_final, lado=lado,
                              custo=custo, valida=True, motivo=""))
    return cands


def bate_em_alvo(c, alvo, p=PARAMS):
    """O carro (candidata c) e o alvo (previsto em Frenet) sobrepõem-se num mesmo instante?
    E, se o alvo está noutra faixa, ficamos à frente dele com menos de tempo_seguranca de
    intervalo (à velocidade dele) quando entramos na faixa dele?"""
    sa = alvo["s"] + alvo["v"] * c["t"]
    ds = c["s"] - sa                                        # > 0: o alvo está atrás de nós
    dd = np.abs(c["d"] - alvo["d"])
    m_d = (p["larg_carro"] + alvo["larg"]) / 2.0 + p["margem_d"] + alvo["incerteza"]
    m_s = (p["comp_carro"] + alvo["comp"]) / 2.0 + p["margem_s"] + alvo["incerteza"]
    mesma = dd < m_d
    if np.any(mesma & (np.abs(ds) < m_s)):
        return True
    if abs(alvo["d"] - c["d"][0]) < m_d:     # já está na nossa faixa (o seguidor): só colisão
        return False
    folga = ds - m_s - p["tempo_seguranca"] * max(0.0, alvo["v"])
    return bool(np.any(mesma & (ds > 0) & (folga < 0)))


def bate_em_pontos(c, pontos_xy, raio=1.5):
    """Obstáculos parados (células ocupadas, pontos de um LiDAR), como no guia."""
    if pontos_xy is None or not len(pontos_xy):
        return False
    for xo, yo in pontos_xy:
        if np.hypot(c["x"] - xo, c["y"] - yo).min() < raio:
            return True
    return False


def avaliar(estrada, s_carro, d_carro, v, alvos, larg, proibido=(), pontos=None, lado_pedido=None,
            p=PARAMS):
    """Gera, invalida e escolhe. alvos: [dict(s, d, v, comp, larg, incerteza, id, grupo)].
    proibido: lados com linha contínua. Devolve dict(candidatas, escolhida, lados).
    Ficar na faixa nunca é invalidado pelo que vem atrás (não se foge a quem vem atrás
    ficando: esse risco é o do TTC, na segurança)."""
    cands = gerar_candidatas(estrada, s_carro, d_carro, v, larg, p)
    for c in cands:
        c["v"] = v
        if c["lado"] in proibido:
            c["valida"], c["motivo"] = False, "linha continua"
            continue
        for a in alvos:
            if c["lado"] == "ficar" and a["s"] < s_carro:
                continue
            if bate_em_alvo(c, a, p):
                c["valida"], c["motivo"] = False, f"{a['grupo']} {a.get('id', '')}".strip()
                c["alvo"] = a
                break
        if c["valida"] and bate_em_pontos(c, pontos):
            c["valida"], c["motivo"] = False, "obstaculo"
    lados = {}
    for lado in ("esquerda", "direita"):
        do_lado = [c for c in cands if c["lado"] == lado]
        if any(c["valida"] for c in do_lado):
            lados[lado] = ("livre", "")
        elif any(c["motivo"] == "linha continua" for c in do_lado):
            lados[lado] = ("proibido", "linha continua")
        else:
            motivo = next((c["motivo"] for c in do_lado if c["motivo"]), "")
            lados[lado] = ("ocupado", motivo)
    validas = [c for c in cands if c["valida"] and (lado_pedido is None or c["lado"] == lado_pedido)]
    if lado_pedido is None and any(c["lado"] == "ficar" for c in validas):
        # sem pisca, o sistema não muda de faixa por iniciativa própria: fica (os lados dizem
        # se a mudança seria possível). Antes, com o centro da faixa mal estimado, mudar em 5 s
        # "custava" menos do que voltar ao centro e escolhia-se mudar sem ninguém o pedir.
        validas = [c for c in validas if c["lado"] == "ficar"]
    escolhida = min(validas, key=lambda c: c["custo"]) if validas else None
    if escolhida is None and lado_pedido is not None:      # o lado pedido não dá: fica na faixa
        escolhida = _melhor_ficar(cands)
    return dict(candidatas=cands, escolhida=escolhida, lados=lados)


def _melhor_ficar(cands):
    """A candidata de ficar na faixa mais barata, ou None."""
    return min((c for c in cands if c["valida"] and c["lado"] == "ficar"), key=lambda c: c["custo"], default=None)


class Manobras:
    """Liga a perceção (res) às candidatas: estrada, carro em Frenet e alvos."""

    def __init__(self, par=None, camara_xy=(-0.50, 0.0)):
        self.p = dict(PARAMS)
        if par:
            self.p.update(par)
        self.camara_xy = camara_xy
        self._vistos = {}              # (o quê, lado) -> instantes em que se viu lá
        self._fechado = {}             # lado -> ((estado, motivo), t) da última vez que não esteve livre

    def atualizar(self, res, seg, v_ego, rota_base_link=None, lado_pedido=None, lidar_alvos=()):
        """res: grupos com 'dist'/'lat'/'vrel'/'mov' (já da segurança); seg: res['seg'];
        rota_base_link: (xs, ys) da linha de centro vinda do GNSS, se houver."""
        p = self.p
        if v_ego is None or v_ego < p["v_min"]:
            return dict(ativo=False, motivo="sem velocidade" if v_ego is None else "parado")
        larg = float(seg.get("larg_faixa") or p["largura_faixa"])
        cx, cy = self.camara_xy
        fonte = "gnss"
        estrada = None
        if rota_base_link is not None and len(rota_base_link[0]) >= 2:
            estrada = Estrada(*rota_base_link)
            if len(estrada.tx) == 0:                    # pontos repetidos: não há troço
                estrada = None
        if estrada is None and seg.get("centro_faixa_img") is not None:
            fonte = "camara"
            estrada = Estrada.reta(y_centro=self._centro_da_faixa(seg, cy))
        if estrada is None:
            # sem rota nem linhas (parques, ruas sem marcas) não há faixas para mudar: fica a
            # regra simples da segurança (veículo ao lado / a aproximar-se nessa zona)
            return dict(ativo=False, motivo="sem estrada")
        s0, d0 = estrada.para_frenet(0.0, 0.0)
        alvos = []
        for grupo in ("veic", "duas_rodas"):
            gr = res.get(grupo) or {}
            for i in range(len(gr.get("bb", []))):
                X, Y = _get(gr, "dist", i), _get(gr, "lat", i)
                if X is None or Y is None or not np.isfinite(X) or X > 60:
                    continue
                mov = _get(gr, "mov", i) or ""
                vrel = _get(gr, "vrel", i)
                if mov == "parado":
                    va = 0.0
                elif vrel is not None and np.isfinite(vrel):
                    va = v_ego + vrel
                else:
                    va = v_ego + p["v_alvo_desconhecida"]
                # (X, Y) é a frente do alvo (a base da caixa); o centro está comp/2 mais atrás
                comp = p["comp_alvo"][grupo]
                sa, da = estrada.para_frenet(cx - X, cy - Y)
                alvos.append(dict(s=sa - comp / 2, d=da, v=va, grupo=grupo, id=_get(gr, "id", i, -1),
                                  comp=comp, larg=p["larg_alvo"][grupo],
                                  incerteza=p["incerteza_d"] * X if _get(gr, "fonte_dist", i) != "lidar"
                                  else 0.1, x=cx - X, y=cy - Y))
        for a in lidar_alvos:                                  # alvos só do LiDAR (base_link)
            comp = p["comp_alvo"]["lidar"]
            sa, da = estrada.para_frenet(a["x"], a["y"])
            alvos.append(dict(s=sa - comp / 2, d=da, v=v_ego + (a.get("vrel") or 0.0), grupo="lidar",
                              id=a.get("id", -1), comp=comp,
                              larg=p["larg_alvo"]["lidar"], incerteza=0.1, x=a["x"], y=a["y"]))
        proibido = [lado for lado, (st, _) in (seg.get("mudanca") or {}).items() if st == "proibido"]
        r = avaliar(estrada, s0, d0, float(v_ego), alvos, larg, proibido=proibido,
                    lado_pedido=lado_pedido, p=p)
        r.update(ativo=True, fonte_estrada=fonte, larg=larg, alvos=alvos,
                 estrada=estrada.de_frenet(np.linspace(s0 - 30, s0 + 40, 36), np.zeros(36)))
        return r

    def segurar(self, lados, t, man=None):
        """Fecha logo, abre só ao fim de `espera_livre` s: um veículo que falha numa ou duas imagens não abre a
        faixa a quem vai mudar. lados: {lado: (estado, motivo)}. As candidatas de um lado ainda fechado
        ficam inválidas, com o mesmo motivo."""
        lados = dict(lados)
        for lado, st in lados.items():
            if st[0] != "livre":
                self._fechado[lado] = (tuple(st), t)
                continue
            ant, ta = self._fechado.get(lado, (None, 0.0))
            if ant is None or not 0 <= t - ta < self.p["espera_livre"]:
                continue
            lados[lado] = ant
            self._invalidar(man, lado, ant[1])
        if man and man.get("ativo"):
            man["lados"] = lados
        return lados

    def confirmar(self, lados, seg, t, man=None):
        """Não vir ninguém de trás não chega para "livre": ao lado pode só haver o passeio ou uma fila de
        carros estacionados. Com veículos parados nesse lado passa a "ocupado"; sem se ter visto lá uma linha
        tracejada branca, a "incerto". seg: tipos_linha, amarelas e parados, por lado do carro."""
        lados = dict(lados)
        tipos = seg.get("tipos_linha") or {}
        for lado, st in lados.items():
            amarela = lado in (seg.get("amarelas") or ())
            if amarela or tipos.get(lado) == "continua":
                self._vistos.pop(("faixa", lado), None)
            faixa = self._visto("faixa", lado, tipos.get(lado) == "tracejada" and not amarela, t)
            parados = self._visto("parados", lado, lado in (seg.get("parados") or ()), t)
            if st[0] != "livre" or (faixa and not parados):
                continue
            lados[lado] = ("ocupado", "parados ao lado") if parados else ("incerto", "faixa nao vista")
            self._invalidar(man, lado, lados[lado][1])
        if man and man.get("ativo"):
            man["lados"] = lados
        return lados

    def _visto(self, que, lado, agora, t):
        """Viu-se isto nesse lado durante tempo suficiente, na janela dos parâmetros?"""
        janela, minimo = self.p["prova_" + que]
        v = [a for a in self._vistos.get((que, lado), ()) if 0 <= t - a < janela]
        if agora:
            v.append(t)
        self._vistos[(que, lado)] = v
        return sum(min(b - a, 0.2) for a, b in zip(v, v[1:])) >= minimo - 1e-6

    @staticmethod
    def _invalidar(man, lado, motivo):
        if not (man and man.get("ativo")):
            return
        for c in man["candidatas"]:
            if c["lado"] == lado and c["valida"]:
                c["valida"], c["motivo"] = False, motivo
        if man["escolhida"] is not None and man["escolhida"]["lado"] == lado:
            man["escolhida"] = _melhor_ficar(man["candidatas"])

    @staticmethod
    def _centro_da_faixa(seg, cy):
        """y (base_link) do centro da faixa do carro, pelas linhas vistas atrás."""
        c = seg.get("centro_faixa_img")            # Y (à esquerda da imagem) do centro
        return 0.0 if c is None else cy - c


def resumo(stats):
    """As métricas do guia (passo 5) a partir de uma linha por imagem (Pipeline.estatisticas); None se nunca
    houve candidatas. Percentagens dos ciclos com candidatas; um ciclo pode ter mais de uma fonte."""
    ciclos = [s for s in stats if s.get("man_validas") is not None]
    if not ciclos:
        return None
    pct = lambda n: 100.0 * n / len(ciclos)
    fontes = {"veic": "câmara (G6)", "duas_rodas": "câmara (G6)", "veiculo": "câmara (G6)", "lidar": "LiDAR (G04)",
              "linha": "linha contínua", "faixa": "faixa não vista",
              "parados": "veículos parados ao lado", "obstaculo": "obstáculo"}
    por = {}
    for s in ciclos:
        for f in {fontes.get(m, m) for m in (s.get("man_invalida_por") or "").split("+") if m}:
            por[f] = por.get(f, 0) + 1
    larg = sorted(s["larg_faixa"] for s in stats if s.get("larg_faixa"))
    lados = {nome: {e: pct(sum(s.get(c) == e for s in ciclos)) for e in ESTADOS_LADO}
             for nome, c in (("esquerda", "mudar_esq"), ("direita", "mudar_dir"))}
    return dict(ciclos=len(ciclos), com_valida=pct(sum(s["man_validas"] > 0 for s in ciclos)),
                invalidadas={f: pct(n) for f, n in sorted(por.items(), key=lambda a: -a[1])}, lados=lados,
                larg_faixa=larg[len(larg) // 2] if larg else None)


def _get(gr, chave, i, padrao=None):
    v = gr.get(chave)
    return v[i] if v is not None and i < len(v) else padrao
