"""
Vigia dos sensores: diz quais não enviam nada, quais se calaram a meio e quais vêm devagar demais.

Na volta de 21/12/2026 o encoder e o CAN gravaram tópicos vazios, o LiDAR parou 86 s e a perceção não
arrancou, e só se deu por isso ao abrir o bag em casa. Este módulo não depende do ROS: serve o nó
`sensores` (antes e durante a gravação) e o `tools/verificar_gravacao.py` (num bag já gravado).
"""

# nome -> (tópico, Hz mínimos, segundos sem mensagens até dar como parado, o que verificar)
# Na volta de 21/12: câmara 15 Hz, inspva 50 Hz, LiDAR 10 Hz. O CAN e o encoder ainda não têm gravação
# nossa: os limites são largos (o encoder pode só enviar quando a roda anda)
SENSORES = {
    "camara": ("/atlascar2/camera_tras/image_raw/compressed", 8.0, 1.0,
               "cabo USB da câmara; docker compose logs camera"),
    "gnss": ("/novatel/oem7/inspva", 20.0, 1.0,
             "alimentação e USB do recetor NovAtel; docker compose logs driver"),
    "can": ("/can/steering_angle", 1.0, 2.0,
            "ignição ligada e USB2CAN; docker compose logs can"),
    "encoder": ("/encoder/posicao", 0.0, 30.0,
                "Arduino do encoder; docker compose logs encoder"),
    "lidar": ("/velodyne_packets", 6.0, 1.0,
              "alimentação e cabo de rede do Velodyne; docker compose logs velodyne"),
    "percecao": ("/{grupo}/percecao/seguranca", 1.0, 5.0,
                 "docker compose logs percecao"),
}

OK, SEM_DADOS, PARADO, LENTO = "ok", "sem dados", "parado", "lento"


def escolher(nomes, grupo="g06"):
    """{nome: (tópico, Hz, silêncio, dica)} dos sensores pedidos ('camara,gnss' ou lista)."""
    if isinstance(nomes, str):
        nomes = [n.strip() for n in nomes.split(",") if n.strip()]
    errados = [n for n in nomes if n not in SENSORES]
    if errados or not nomes:
        raise ValueError(f"sensores desconhecidos: {', '.join(errados) or '(nenhum)'} (há: {', '.join(SENSORES)})")
    return {n: (SENSORES[n][0].format(grupo=grupo),) + SENSORES[n][1:] for n in nomes}


class Vigia:
    """Junta os instantes das mensagens e diz o estado de cada sensor. Tempos em segundos."""

    def __init__(self, sensores, t0, janela=5.0):
        self.sensores, self.t0, self.janela = sensores, t0, janela
        self.topicos = {s[0]: n for n, s in sensores.items()}
        self._t = {n: [] for n in sensores}           # instantes dentro da janela
        self._ultimo = {}
        self._antes = {}                              # último estado avisado

    def chegou(self, topico, t):
        n = self.topicos[topico]
        self._t[n].append(t)
        self._ultimo[n] = t

    def estado(self, t):
        """{nome: (estado, Hz na janela, segundos desde a última mensagem ou None)}."""
        r = {}
        for n, (_, hz_min, silencio, _) in self.sensores.items():
            v = self._t[n] = [a for a in self._t[n] if t - a <= self.janela]
            ultimo = self._ultimo.get(n)
            hz = len(v) / max(min(self.janela, t - self.t0), 1e-3)
            if ultimo is None:
                e = SEM_DADOS
            elif t - ultimo > silencio:
                e = PARADO
            # a frequência só conta com uma janela inteira de dados (e não ao arrancar ou ao voltar)
            elif hz < hz_min and v and v[0] <= t - self.janela + 1.0:
                e = LENTO
            else:
                e = OK
            r[n] = (e, hz, None if ultimo is None else t - ultimo)
        return r

    def mudancas(self, t, arranque=20.0):
        """[(grave, texto)] do que mudou desde a última chamada. Nos primeiros `arranque` segundos ninguém
        é dado como sem dados: os contentores ainda estão a subir."""
        r = []
        for n, (e, hz, falta) in self.estado(t).items():
            antes = self._antes.get(n)
            if e == antes or (e == SEM_DADOS and t - self.t0 < arranque):
                continue
            self._antes[n] = e
            _, hz_min, _, dica = self.sensores[n]
            if e == OK:
                if antes is not None:
                    r.append((False, f"{n}: voltou"))
                continue
            texto = {SEM_DADOS: "SEM DADOS desde o arranque", PARADO: f"PAROU há {falta or 0:.0f} s",
                     LENTO: f"só {hz:.1f} Hz (mínimo {hz_min:.0f})"}[e]
            r.append((True, f"{n}: {texto}. Verificar: {dica}"))
        return r

    def resumo(self, t):
        """(tudo bem?, linha única com todos os sensores)."""
        est = self.estado(t)
        mal = [n for n, (e, _, _) in est.items() if e != OK]
        partes = [f"{n} {hz:.0f} Hz" if e == OK else f"{n} {e.upper()}" for n, (e, hz, _) in est.items()]
        return not mal, ("FALTA " + ", ".join(mal) if mal else "TUDO OK") + " | " + " · ".join(partes)


def buracos(tempos, silencio, t0, t1):
    """[(início, fim)] dos períodos sem mensagens maiores do que `silencio`, dentro de [t0, t1]."""
    pontos = [t0] + sorted(tempos) + [t1]
    return [(a, b) for a, b in zip(pontos, pontos[1:]) if b - a > silencio]
