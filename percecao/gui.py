"""
gui.py — a APLICAÇÃO de janela: escolher a gravação, analisar, ver os resultados.

Abrir:  atalho "Perceção Traseira" no ambiente de trabalho
        ou  python -m percecao.gui   (a partir da pasta do projeto)

Três ecrãs:
  1) Início     — arrastar/escolher a gravação (vídeo, rosbag .mcap ou pasta) + opções
  2) A analisar — pré-visualização ao vivo, progresso, contagens e avisos
  3) Resultados — resumo em cartões + player, gráficos, pasta dos CSV, vídeo anotado
O processamento é o mesmo do main.py (percecao.pipeline), numa thread à parte.
"""
import collections
import datetime
import os
import sys
import time
import traceback

from PySide6 import QtCore, QtGui, QtWidgets

from . import estilo, manobras, textos
from .estilo import QSS, botao, cartao, repolir, rotulo, sombra

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PASTA_RESULTADOS = os.path.join(RAIZ, "resultados")
EXT_VIDEO = (".mp4", ".avi", ".mov", ".mkv", ".mcap", ".m4v", ".wmv")


# ============================================================================
# peças da interface
# ============================================================================
class Segmentado(QtWidgets.QWidget):
    """Botões de escolha única lado a lado (ex.: Rápida | Precisa)."""
    mudou = QtCore.Signal(str)

    def __init__(self, opcoes, atual):
        super().__init__()
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        self.grupo = QtWidgets.QButtonGroup(self)
        self.botoes = {}
        for chave, txt, *ico in opcoes:
            b = QtWidgets.QPushButton(f" {txt}" if ico else txt)
            b.setObjectName("seg")
            if ico:
                b.setIcon(estilo.icone(ico[0], "#b5b5b5", 18, cor_ligado=estilo.UA_PRETO))
            b.setCheckable(True)
            b.setCursor(QtCore.Qt.PointingHandCursor)
            b.clicked.connect(lambda _=False, c=chave: self.mudou.emit(c))
            self.grupo.addButton(b)
            self.botoes[chave] = b
            lay.addWidget(b)
        lay.addStretch(1)
        self.definir(atual)

    def valor(self):
        return next(k for k, b in self.botoes.items() if b.isChecked())

    def definir(self, chave):
        if chave in self.botoes:
            self.botoes[chave].setChecked(True)


class Chip(QtWidgets.QFrame):
    """Número grande e legenda: contagens ao vivo e resultados. compacto = lado a lado."""

    def __init__(self, legenda, cor=None, compacto=False):
        super().__init__()
        self.setObjectName("cartao")
        lay = (QtWidgets.QHBoxLayout if compacto else QtWidgets.QVBoxLayout)(self)
        lay.setContentsMargins(16, 10, 16, 10)
        lay.setSpacing(12 if compacto else 0)
        self.num = rotulo("—", "chipnum")
        if cor:
            self.num.setStyleSheet(f"color:{cor};")
        if compacto:
            self.num.setMinimumWidth(34)
        lay.addWidget(self.num)
        lay.addWidget(rotulo(legenda, "chiplab", wrap=True), 1)

    def definir(self, valor):
        self.num.setText(str(valor))


class Aviso(QtWidgets.QFrame):
    """Faixa com ícone e texto: verde sem avisos, âmbar em atenção, vermelha em perigo."""
    CORES = {"ok": ("visto", estilo.UA_VERDE), "atencao": ("aviso", estilo.AMBAR), "perigo": ("aviso", estilo.VERMELHO)}

    def __init__(self):
        super().__init__()
        self.setObjectName("aviso")
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(12, 8, 12, 8)
        self.ico, self.txt = rotulo(), rotulo()
        lay.addWidget(self.ico)
        lay.addWidget(self.txt, 1)
        self._nivel = None
        self.definir("ok", "Sem avisos")

    def definir(self, nivel, txt):
        self.txt.setText(txt)
        if nivel != self._nivel:
            self._nivel = nivel
            nome, cor = self.CORES.get(nivel, self.CORES["atencao"])
            self.ico.setPixmap(estilo.pixmap(nome, cor, 18))
            self.setProperty("nivel", nivel)
            repolir(self)


class Mapa(QtWidgets.QLabel):
    """Imagem do mapa da volta, ajustada ao espaço; clicar abre o mapa interativo."""
    clicado = QtCore.Signal()

    def __init__(self):
        super().__init__()
        self.setAlignment(QtCore.Qt.AlignCenter)
        self.setCursor(QtCore.Qt.PointingHandCursor)
        self.setToolTip("Clicar para abrir o mapa interativo")
        self.setMinimumSize(420, 236)
        self.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Ignored)
        self._pix = None

    def definir(self, img):
        self._pix = QtGui.QPixmap.fromImage(img)
        self._ajustar()

    def _ajustar(self):
        if self._pix is not None:
            self.setPixmap(self._pix.scaled(self.size(), QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation))

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._ajustar()

    def mousePressEvent(self, e):
        self.clicado.emit()


class ZonaFicheiro(QtWidgets.QFrame):
    """Zona para arrastar a gravação (ou clicar para escolher)."""
    escolhida = QtCore.Signal(str)

    def __init__(self):
        super().__init__()
        self.setObjectName("zona")
        self.setAcceptDrops(True)
        self.setCursor(QtCore.Qt.PointingHandCursor)
        self.setMinimumHeight(170)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setAlignment(QtCore.Qt.AlignCenter)
        lay.setSpacing(6)
        self.icone = rotulo()
        self.icone.setPixmap(estilo.pixmap("carregar", "#8a8a8a", 36))
        self.icone.setAlignment(QtCore.Qt.AlignCenter)
        self.texto = rotulo("Arrasta para aqui a gravação", None)
        self.texto.setStyleSheet("font-size: 16px; font-weight: 600;")
        self.texto.setAlignment(QtCore.Qt.AlignCenter)
        self.detalhe = rotulo("vídeo (.mp4, .avi…), rosbag (.mcap) ou pasta de imagens", "muted")
        self.detalhe.setAlignment(QtCore.Qt.AlignCenter)
        for w in (self.icone, self.texto, self.detalhe):
            lay.addWidget(w)
        bts = QtWidgets.QHBoxLayout()
        bts.setAlignment(QtCore.Qt.AlignCenter)
        self.bt_fich = botao("Escolher ficheiro…", "video", slot=self.escolher_ficheiro)
        self.bt_pasta = botao("Escolher pasta…", "pasta", slot=self.escolher_pasta)
        bts.addWidget(self.bt_fich)
        bts.addWidget(self.bt_pasta)
        lay.addSpacing(6)
        lay.addLayout(bts)

    def _inicio(self):
        p = os.path.join(RAIZ, "data")
        return p if os.path.isdir(p) else RAIZ

    def escolher_ficheiro(self):
        f, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Escolhe a gravação", self._inicio(),
            "Gravações (*.mp4 *.avi *.mov *.mkv *.m4v *.wmv *.mcap);;Todos os ficheiros (*)")
        if f:
            self.escolhida.emit(f)

    def escolher_pasta(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Escolhe a pasta (rosbag ou imagens)", self._inicio())
        if d:
            self.escolhida.emit(d)

    def mostrar(self, caminho):
        nome = os.path.basename(caminho.rstrip("/\\")) or caminho
        self.icone.setPixmap(estilo.pixmap("visto", estilo.UA_VERDE, 36))
        self.texto.setText(nome)
        self.detalhe.setText(descrever_fonte(caminho))
        self.setProperty("escolhida", True)
        repolir(self)

    def mousePressEvent(self, e):
        if e.button() == QtCore.Qt.LeftButton:
            self.escolher_ficheiro()

    def dragEnterEvent(self, e):
        if e.mimeData().hasUrls():
            e.acceptProposedAction()
            self.setProperty("ativa", True)
            repolir(self)

    def dragLeaveEvent(self, e):
        self.setProperty("ativa", False)
        repolir(self)

    def dropEvent(self, e):
        self.setProperty("ativa", False)
        repolir(self)
        urls = [u.toLocalFile() for u in e.mimeData().urls() if u.isLocalFile()]
        if urls:
            self.escolhida.emit(urls[0])


def descrever_fonte(caminho):
    if os.path.isdir(caminho):
        fs = os.listdir(caminho)
        if any(f.endswith(".mcap") for f in fs):
            return "rosbag (pasta com .mcap)"
        n = sum(f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")) for f in fs)
        return f"pasta com {n} imagens" if n else "pasta"
    tam = os.path.getsize(caminho) / 1e6 if os.path.isfile(caminho) else 0
    tipo = "rosbag" if caminho.lower().endswith(".mcap") else "vídeo"
    return f"{tipo} · {tam:.0f} MB"


def para_qimage(bgr, largura=None):
    import cv2
    if largura and bgr.shape[1] > largura:
        bgr = cv2.resize(bgr, (largura, int(bgr.shape[0] * largura / bgr.shape[1])),
                         interpolation=cv2.INTER_AREA)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    return QtGui.QImage(rgb.data, w, h, 3 * w, QtGui.QImage.Format_RGB888).copy()


# ============================================================================
# processamento numa thread
# ============================================================================
class Trabalhador(QtCore.QThread):
    estado = QtCore.Signal(str)
    progresso = QtCore.Signal(int, int, float, object, object)   # k, n, fps, QImage|None, info
    terminado = QtCore.Signal(object)
    erro = QtCore.Signal(str)

    def __init__(self, caminho, opcoes):
        super().__init__()
        self.caminho, self.op = caminho, opcoes
        self._parar = False

    def parar(self):
        self._parar = True

    def run(self):
        try:
            self._run()
        except Exception:
            self.erro.emit(traceback.format_exc())

    def _run(self):
        from . import app, desenho, fontes
        from .pipeline import Config
        op = self.op
        if self.caminho.lower().endswith(".mcap") or (
                os.path.isdir(self.caminho) and any(f.endswith(".mcap") for f in os.listdir(self.caminho))):
            self.estado.emit("A preparar o rosbag (só demora na 1.ª vez)…")
        else:
            self.estado.emit("A abrir a gravação…")
        fonte = fontes.Fonte(self.caminho)

        pasta = app.nova_pasta_resultados(self.caminho)
        seg = {"traseira": op["camara"] == "traseira"}
        if op["vel_kmh"]:
            seg["vel_ego_kmh"] = float(op["vel_kmh"])
        rapida = op["qualidade"] == "rapida"
        cfg = Config(modelo="modelos/yolo11n.pt" if rapida else "modelos/yolo11m.pt",
                     imgsz=640 if rapida else 1280, seguranca_params=seg)
        self.estado.emit("A carregar os modelos de deteção…")

        t0 = time.time()
        ultimo_prev = [0.0]
        estacionamento = op["estacionamento"]

        def progresso(k, n, res, frame):
            agora = time.time()
            img = None
            if agora - ultimo_prev[0] > 0.25:          # pré-visualização ~4x/s
                ultimo_prev[0] = agora
                img = para_qimage(desenho.desenhar(frame, res, ttc_risco=cfg.limiar_risco,
                                                   estacionamento=estacionamento), 960)
            seg_ = res.get("seg") or {}
            info = dict(textos.contagens(res), alertas=seg_.get("alertas", []),
                        linhas=(res.get("linhas") or {}).get("n", 0))
            self.progresso.emit(k, n, (k + 1) / max(agora - t0, 1e-6), img, info)

        primeira = [True]

        def log(msg):
            if primeira[0] and msg.startswith("Sinais"):
                primeira[0] = False
                self.estado.emit("A analisar…")

        video = os.path.join(pasta, "video_anotado.mp4") if op["gravar_video"] else None
        resultados, stats = app.processar(
            fonte, cfg, progresso=progresso, parar=lambda: self._parar,
            gravar_video=bool(video), fich_video=video or "", max_frames=op["max_frames"],
            estacionamento=estacionamento, log=log)
        dt = time.time() - t0
        if not resultados:
            raise RuntimeError("A gravação não tem imagens que se consigam ler.")
        self.estado.emit("A guardar os resultados…")
        app.exportar(resultados, stats, cfg, pasta)
        app.desenhar_graficos(stats, False, cfg.limiar_risco, pasta=pasta)
        self.terminado.emit(dict(fonte=fonte, resultados=resultados, stats=stats, pasta=pasta,
                                 video=video, dt=dt, cfg=cfg, cancelado=self._parar,
                                 caminho=self.caminho, estacionamento=estacionamento))


# ============================================================================
# janela principal
# ============================================================================
class Janela(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Perceção Traseira — ATLASCAR2")
        if os.path.isfile(estilo.ICONE):
            self.setWindowIcon(QtGui.QIcon(estilo.ICONE))
        self.resize(1120, 800)
        self.cfg = QtCore.QSettings("G6-VA", "PercecaoTraseira")
        self.caminho = None
        self.trab = None
        self.res = None
        self._janelas = []                # player/gráficos abertos (não deixar o GC fechar)

        raiz = QtWidgets.QWidget()
        raiz.setObjectName("raiz")
        self.setCentralWidget(raiz)
        externo = QtWidgets.QVBoxLayout(raiz)
        externo.setContentsMargins(0, 0, 0, 0)
        externo.setSpacing(0)

        # cabeçalho preto com a faixa verde (estilo UA)
        cabecalho = QtWidgets.QFrame()
        cabecalho.setObjectName("cabecalho")
        cab = QtWidgets.QHBoxLayout(cabecalho)
        cab.setContentsMargins(36, 18, 36, 18)
        tit = QtWidgets.QVBoxLayout()
        tit.setSpacing(2)
        tit.addWidget(rotulo("UNIVERSIDADE DE AVEIRO  ·  DEPARTAMENTO DE ENGENHARIA MECÂNICA", "marca"))
        tit.addWidget(rotulo("Perceção Traseira", "titulo"))
        tit.addWidget(rotulo("ATLASCAR2 · Veículos Autónomos · grupo G6 — veículos, peões, linhas, "
                             "sinais e avisos de segurança", "subtitulo"))
        cab.addLayout(tit, 1)
        self.lbl_gpu = rotulo("a verificar a GPU…", "muted")
        cab.addWidget(self.lbl_gpu, 0, QtCore.Qt.AlignTop)
        externo.addWidget(cabecalho)

        corpo = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(corpo)
        lay.setContentsMargins(36, 22, 36, 26)
        lay.setSpacing(18)
        externo.addWidget(corpo, 1)

        self.pilha = QtWidgets.QStackedWidget()
        lay.addWidget(self.pilha, 1)
        self.pilha.addWidget(self._pagina_inicio())
        self.pilha.addWidget(self._pagina_progresso())
        self.pilha.addWidget(self._pagina_resultados())
        QtCore.QTimer.singleShot(150, self._verificar_gpu)

    # ------------------------------------------------------------ página 1
    def _pagina_inicio(self):
        p = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(p)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(16)

        self.zona = ZonaFicheiro()
        self.zona.escolhida.connect(self._escolher)
        sombra(self.zona, 24, 70)
        lay.addWidget(self.zona)

        self.caixa_recentes = QtWidgets.QHBoxLayout()
        self.caixa_recentes.setSpacing(4)
        lay.addLayout(self.caixa_recentes)
        self._atualizar_recentes()

        op, dentro = cartao("OPÇÕES", (22, 16, 22, 20))
        sombra(op, 24, 70)
        g = QtWidgets.QGridLayout()
        g.setHorizontalSpacing(36)
        g.setVerticalSpacing(20)
        g.setColumnStretch(0, 1)
        g.setColumnStretch(1, 1)
        dentro.addSpacing(4)
        dentro.addLayout(g)

        self.seg_qual = Segmentado([("rapida", "Rápida", "rapida"), ("precisa", "Precisa", "precisa")],
                                   self.cfg.value("qualidade", "precisa"))
        self.lbl_qual = rotulo("", "muted", wrap=True)
        self.seg_qual.mudou.connect(lambda _: self._texto_qualidade())
        g.addWidget(_campo("Qualidade", self.seg_qual, self.lbl_qual), 0, 0)

        self.seg_cam = Segmentado([("traseira", "Traseira"), ("frontal", "Frontal")],
                                  self.cfg.value("camara", "traseira"))
        g.addWidget(_campo("Câmara", self.seg_cam, "Frontal: vídeos de teste com a câmara virada para a frente"), 0, 1)

        self.sp_vel = QtWidgets.QSpinBox()
        self.sp_vel.setRange(0, 200)
        self.sp_vel.setSuffix(" km/h")
        self.sp_vel.setSpecialValueText("desconhecida")
        self.sp_vel.setValue(int(self.cfg.value("vel_kmh", 0)))
        g.addWidget(_campo("Velocidade do carro", self.sp_vel, "Se a gravação já a trouxer, usa-se essa"), 1, 0)

        self.seg_dur = Segmentado([("tudo", "Tudo"), ("parte", "Só o início")],
                                  self.cfg.value("duracao", "tudo"))
        self.sp_frames = QtWidgets.QSpinBox()
        self.sp_frames.setRange(10, 100000)
        self.sp_frames.setSingleStep(100)
        self.sp_frames.setSuffix(" imagens")
        self.sp_frames.setValue(int(self.cfg.value("max_frames", 300)))
        self.seg_dur.mudou.connect(lambda c: self.sp_frames.setEnabled(c == "parte"))
        self.sp_frames.setEnabled(self.seg_dur.valor() == "parte")
        dur = QtWidgets.QWidget()
        ld = QtWidgets.QHBoxLayout(dur)
        ld.setContentsMargins(0, 0, 0, 0)
        ld.addWidget(self.seg_dur)
        ld.addWidget(self.sp_frames)
        ld.addStretch(1)
        g.addWidget(_campo("Analisar", dur, "15 imagens são cerca de 1 segundo de gravação"), 1, 1)

        self.ck_video = QtWidgets.QCheckBox("Gravar vídeo anotado (.mp4)")
        self.ck_video.setChecked(self.cfg.value("gravar_video", "false") == "true")
        self.ck_estac = QtWidgets.QCheckBox("Guias de estacionamento no vídeo")
        self.ck_estac.setChecked(self.cfg.value("estacionamento", "false") == "true")
        g.addWidget(self.ck_video, 2, 0)
        g.addWidget(self.ck_estac, 2, 1)
        lay.addWidget(op)
        self._texto_qualidade()

        lay.addStretch(1)
        fundo = QtWidgets.QHBoxLayout()
        fundo.addWidget(rotulo("Os resultados ficam em  Projeto\\resultados\\", "muted"))
        fundo.addStretch(1)
        self.bt_analisar = botao("Analisar", "play", "primario", self._analisar)
        self.bt_analisar.setEnabled(False)
        sombra(self.bt_analisar, 22, 90)
        fundo.addWidget(self.bt_analisar)
        lay.addLayout(fundo)
        return p

    def _texto_qualidade(self):
        if self.seg_qual.valor() == "rapida":
            self.lbl_qual.setText("YOLO11n a 640 px: para computadores sem placa gráfica")
        else:
            self.lbl_qual.setText("YOLO11m a 1280 px: apanha objetos pequenos (precisa de GPU)")

    def _recentes(self):
        rec = self.cfg.value("recentes", []) or []
        return [rec] if isinstance(rec, str) else list(rec)   # o Qt devolve uma lista de 1 como texto

    def _atualizar_recentes(self):
        while self.caixa_recentes.count():
            w = self.caixa_recentes.takeAt(0).widget()
            if w:
                w.deleteLater()
        rec = [r for r in self._recentes() if os.path.exists(r)][:4]
        if not rec:
            return
        self.caixa_recentes.addWidget(rotulo("Recentes:", "muted"))
        for r in rec:
            b = QtWidgets.QPushButton(os.path.basename(r.rstrip("/\\")))
            b.setObjectName("recente")
            b.setToolTip(r)
            b.setCursor(QtCore.Qt.PointingHandCursor)
            b.clicked.connect(lambda _=False, c=r: self._escolher(c))
            self.caixa_recentes.addWidget(b)
        self.caixa_recentes.addStretch(1)

    def _escolher(self, caminho):
        ok = os.path.isdir(caminho) or caminho.lower().endswith(EXT_VIDEO)
        if not ok:
            QtWidgets.QMessageBox.warning(self, "Ficheiro não suportado",
                                          "Escolhe um vídeo, um rosbag (.mcap) ou uma pasta.")
            return
        self.caminho = caminho
        self.zona.mostrar(caminho)
        self.bt_analisar.setEnabled(True)

    def _verificar_gpu(self):
        class Gpu(QtCore.QThread):
            pronto = QtCore.Signal(str)

            def run(self):
                try:
                    import torch
                    self.pronto.emit(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
                except Exception:
                    self.pronto.emit("")
        self._gpu = Gpu()
        self._gpu.pronto.connect(self._gpu_pronta)
        self._gpu.start()

    def _gpu_pronta(self, nome):
        if nome:
            self.lbl_gpu.setText(f"<span style='color:{estilo.UA_VERDE}'>●</span>  GPU: {nome}")
        else:
            self.lbl_gpu.setText("○  sem GPU NVIDIA: usa a qualidade Rápida")
            if self.cfg.value("qualidade") is None:
                self.seg_qual.definir("rapida")
                self._texto_qualidade()

    # ------------------------------------------------------------ página 2
    def _pagina_progresso(self):
        p = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(p)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(14)
        topo = QtWidgets.QHBoxLayout()
        self.lbl_nome = rotulo("", "titulo2")
        topo.addWidget(self.lbl_nome, 1)
        self.lbl_estado = rotulo("", "muted")
        topo.addWidget(self.lbl_estado)
        lay.addLayout(topo)

        meio = QtWidgets.QHBoxLayout()
        meio.setSpacing(16)
        self.preview = QtWidgets.QLabel()
        self.preview.setObjectName("preview")
        self.preview.setAlignment(QtCore.Qt.AlignCenter)
        self.preview.setMinimumSize(560, 320)
        self.preview.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)
        self._ultima_img = None
        meio.addWidget(self.preview, 1)

        lado = QtWidgets.QVBoxLayout()
        lado.setSpacing(10)
        lado.addWidget(rotulo("NESTA IMAGEM", "seccao"))
        self.chips = {}
        for chave, leg in (("veic", "veículos"), ("duas_rodas", "duas rodas"), ("peoes", "peões"),
                           ("sinais", "sinais"), ("linhas", "linhas da faixa")):
            c = Chip(leg, estilo.COR[chave], compacto=True)
            c.setFixedWidth(180)
            self.chips[chave] = c
            lado.addWidget(c)
        lado.addStretch(1)
        meio.addLayout(lado)
        lay.addLayout(meio, 1)

        self.aviso = Aviso()
        lay.addWidget(self.aviso)

        self.barra = QtWidgets.QProgressBar()
        self.barra.setRange(0, 0)
        lay.addWidget(self.barra)
        fundo = QtWidgets.QHBoxLayout()
        self.lbl_prog = rotulo("", "muted")
        fundo.addWidget(self.lbl_prog, 1)
        self.bt_cancelar = botao("Parar e ver o que já foi analisado", nome="perigo", slot=self._cancelar)
        fundo.addWidget(self.bt_cancelar)
        lay.addLayout(fundo)
        return p

    def _analisar(self):
        if not self.caminho:
            return
        op = dict(qualidade=self.seg_qual.valor(), camara=self.seg_cam.valor(),
                  vel_kmh=self.sp_vel.value(),
                  max_frames=self.sp_frames.value() if self.seg_dur.valor() == "parte" else 0,
                  gravar_video=self.ck_video.isChecked(), estacionamento=self.ck_estac.isChecked())
        for k, v in (("qualidade", op["qualidade"]), ("camara", op["camara"]),
                     ("vel_kmh", op["vel_kmh"]), ("duracao", self.seg_dur.valor()),
                     ("max_frames", self.sp_frames.value()),
                     ("gravar_video", str(op["gravar_video"]).lower()),
                     ("estacionamento", str(op["estacionamento"]).lower())):
            self.cfg.setValue(k, v)
        rec = [self.caminho] + [r for r in self._recentes() if r != self.caminho]
        self.cfg.setValue("recentes", rec[:6])

        self._fechar_fonte()
        self.lbl_nome.setText(os.path.basename(self.caminho.rstrip("/\\")))
        self.lbl_estado.setText("A preparar…")
        self.barra.setRange(0, 0)
        self.lbl_prog.setText("")
        self.preview.clear()
        self.preview.setText("A preparar…")
        self._ultima_img = None
        self.bt_cancelar.setEnabled(True)
        self.pilha.setCurrentIndex(1)

        self.trab = Trabalhador(self.caminho, op)
        self.trab.estado.connect(self.lbl_estado.setText)
        self.trab.progresso.connect(self._progresso)
        self.trab.terminado.connect(self._terminado)
        self.trab.erro.connect(self._erro)
        self.trab.start()

    def _progresso(self, k, n, fps, img, info):
        if self.lbl_estado.text() != "A analisar…":
            self.lbl_estado.setText("A analisar…")
        if n:
            self.barra.setRange(0, n)
            self.barra.setValue(k + 1)
            falta = (n - k - 1) / max(fps, 1e-6)
            self.lbl_prog.setText(f"{100 * (k + 1) / n:.0f} %  ·  imagem {k + 1} de {n}  ·  {textos.num(fps)} imagens/s"
                                  f"  ·  faltam {textos.duracao(falta)}")
        else:
            self.lbl_prog.setText(f"{k + 1} imagens  ·  {textos.num(fps)} imagens/s")
        for chave, chip in self.chips.items():
            chip.definir(info[chave])
        al = info["alertas"]
        if al:
            self.aviso.definir(al[0][0], textos.frase(al[0][1]))
        else:
            self.aviso.definir("ok", "Sem avisos")
        if img is not None:
            self._ultima_img = img
            self._mostrar_preview()

    def _mostrar_preview(self):
        if self._ultima_img is not None:
            pix = QtGui.QPixmap.fromImage(self._ultima_img)
            self.preview.setPixmap(pix.scaled(self.preview.size() - QtCore.QSize(4, 4),
                                              QtCore.Qt.KeepAspectRatio,
                                              QtCore.Qt.SmoothTransformation))

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._mostrar_preview()

    def _cancelar(self):
        if self.trab is not None:
            self.trab.parar()
            self.bt_cancelar.setEnabled(False)
            self.lbl_estado.setText("A terminar…")

    def _erro(self, tb):
        self.pilha.setCurrentIndex(0)
        caixa = QtWidgets.QMessageBox(self)
        caixa.setIcon(QtWidgets.QMessageBox.Critical)
        caixa.setWindowTitle("Não foi possível analisar")
        ultima = tb.strip().splitlines()[-1]
        caixa.setText(f"Ocorreu um erro durante a análise:\n\n{ultima}")
        caixa.setDetailedText(tb)
        caixa.exec()

    # ------------------------------------------------------------ página 3
    def _pagina_resultados(self):
        p = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(p)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(14)
        self.lbl_res_tit = rotulo("Análise concluída", "titulo2")
        lay.addWidget(self.lbl_res_tit)
        self.lbl_res_sub = rotulo("", "muted", wrap=True)
        lay.addWidget(self.lbl_res_sub)

        grelha = QtWidgets.QGridLayout()
        grelha.setSpacing(12)
        self.cards = {}
        defs = [("frames", "imagens analisadas", None), ("linhas", "com as 2 linhas da faixa", estilo.COR["linhas"]),
                ("veic", "veículos diferentes (seguidos 1 s ou mais)", estilo.COR["veic"]),
                ("duas_rodas", "duas rodas diferentes", estilo.COR["duas_rodas"]),
                ("peoes", "peões diferentes", estilo.COR["peoes"]),
                ("sinais", "tipos de sinal reconhecidos", estilo.COR["sinais"]),
                ("avisos", "das imagens com avisos", estilo.AMBAR),
                ("ttc", "tempo até à colisão mínimo, na nossa faixa", estilo.VERMELHO)]
        for i, (k, leg, cor) in enumerate(defs):
            c = Chip(leg, cor)
            sombra(c, 18, 60)
            self.cards[k] = c
            grelha.addWidget(c, i // 4, i % 4)
        lay.addLayout(grelha)

        det, dl = cartao("DETALHES")
        self.lbl_det = rotulo("", None, wrap=True)
        self.lbl_det.setTextFormat(QtCore.Qt.RichText)
        dl.addWidget(self.lbl_det)
        dl.addStretch(1)
        self.cartao_mapa, ml = cartao(margens=(14, 14, 14, 14))     # só com GNSS; a imagem já traz título
        self.mapa = Mapa()
        self.mapa.clicado.connect(self._abrir_mapa)
        ml.addWidget(self.mapa, 1)
        meio = QtWidgets.QHBoxLayout()
        meio.setSpacing(12)
        meio.addWidget(det, 1)
        meio.addWidget(self.cartao_mapa, 1)
        lay.addLayout(meio, 1)

        bts = QtWidgets.QHBoxLayout()
        bts.setSpacing(10)
        self.bt_player = botao("Abrir o player", "play", "primario", self._abrir_player)
        self.bt_graf = botao("Gráficos", "grafico", slot=self._abrir_graficos)
        self.bt_mapa = botao("Mapa da volta", "mapa", slot=self._abrir_mapa)
        self.bt_pasta = botao("Pasta dos resultados", "pasta", slot=lambda: _abrir(self.res["pasta"]))
        self.bt_video = botao("Vídeo anotado", "video", slot=lambda: _abrir(self.res["video"]))
        self.bt_nova = botao("Nova análise", "nova", slot=self._nova)
        for b in (self.bt_player, self.bt_graf, self.bt_mapa, self.bt_pasta, self.bt_video):
            bts.addWidget(b)
        bts.addStretch(1)
        bts.addWidget(self.bt_nova)
        sombra(self.bt_player, 22, 90)
        lay.addLayout(bts)
        return p

    def _terminado(self, r):
        from . import app, mapa
        self.res = r
        st, rs = r["stats"], r["resultados"]
        n = len(st)
        sinais = {s["nome"] for res in rs for s in res.get("sinais_vistos", [])}
        ttcs = [s["ttc_min"] for s in st if s["ttc_min"] != float("inf")]
        valores = dict(app.contar_diferentes(rs, r["fonte"].fps), frames=n, sinais=len(sinais),
                       linhas=f"{100 * sum(s.get('nlinhas') == 2 for s in st) / n:.0f} %",
                       avisos=f"{100 * sum(bool(s.get('alertas')) for s in st) / n:.0f} %",
                       ttc=f"{textos.num(min(ttcs))} s" if ttcs else "—")
        for chave, v in valores.items():
            self.cards[chave].definir(v)
        self.lbl_det.setText(_detalhes(st, sinais))

        fps = n / max(r["dt"], 1e-6)
        self.lbl_res_tit.setText("Análise interrompida: resultados parciais" if r["cancelado"]
                                 else "Análise concluída")
        nome = os.path.basename(r["caminho"].rstrip("/").rstrip(os.sep))
        self.lbl_res_sub.setText(f"{nome}  ·  analisado em {textos.duracao(r['dt'])} ({textos.num(fps)} imagens/s)")
        self.bt_pasta.setToolTip(r["pasta"])
        self.bt_mapa.setVisible(os.path.isfile(os.path.join(r["pasta"], "mapa_volta.html")))
        tr = mapa.do_resultado(rs)
        self.cartao_mapa.setVisible(tr is not None)
        if tr is not None:
            self.mapa.definir(para_qimage(mapa.quadro(tr)))
        self.bt_video.setVisible(bool(r["video"]) and os.path.isfile(r["video"] or ""))
        self.pilha.setCurrentIndex(2)
        QtWidgets.QApplication.alert(self)

    def _abrir_mapa(self):
        _abrir(os.path.join(self.res["pasta"], "mapa_volta.html"))

    def _abrir_player(self):
        from . import player
        r = self.res
        w = player.reproduzir(r["fonte"], r["resultados"], r["stats"], fps=r["fonte"].fps,
                              ttc_risco=r["cfg"].limiar_risco, estacionamento=r["estacionamento"],
                              bloquear=False)
        if w is not None:
            if os.path.isfile(estilo.ICONE):
                w.setWindowIcon(QtGui.QIcon(estilo.ICONE))
            self._janelas.append(w)

    def _abrir_graficos(self):
        d = QtWidgets.QDialog(self)
        d.setWindowTitle("Gráficos")
        d.resize(980, 720)
        tabs = QtWidgets.QTabWidget()
        for fich, nome in (("graf_deteccoes.png", "Deteções por imagem"),
                           ("graf_distancia.png", "Distância ao veículo de trás"),
                           ("graf_ttc.png", "Tempo até à colisão")):
            p = os.path.join(self.res["pasta"], fich)
            if os.path.isfile(p):
                l = QtWidgets.QLabel()
                l.setAlignment(QtCore.Qt.AlignCenter)
                l.setPixmap(QtGui.QPixmap(p).scaled(940, 640, QtCore.Qt.KeepAspectRatio,
                                                    QtCore.Qt.SmoothTransformation))
                l.setStyleSheet("background: white; border-radius: 10px;")
                tabs.addTab(l, nome)
        QtWidgets.QVBoxLayout(d).addWidget(tabs)
        d.show()
        self._janelas.append(d)

    def _nova(self):
        self.pilha.setCurrentIndex(0)
        self._atualizar_recentes()

    def _fechar_fonte(self):
        if self.res and self.res.get("fonte"):
            try:
                self.res["fonte"].fechar()
            except Exception:
                pass
        self.res = None

    def closeEvent(self, e):
        if self.trab is not None and self.trab.isRunning():
            self.trab.parar()
            self.trab.wait(3000)
        self._fechar_fonte()
        for w in self._janelas:
            try:
                w.close()
            except Exception:
                pass
        super().closeEvent(e)


# ============================================================================
def _campo(nome, controlo, ajuda=None):
    """Uma opção: nome, controlo e a explicação por baixo."""
    w = QtWidgets.QWidget()
    lay = QtWidgets.QVBoxLayout(w)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(7)
    lay.addWidget(rotulo(nome, "campo"))
    lay.addWidget(controlo, 0, QtCore.Qt.AlignLeft)
    if ajuda is not None:
        lay.addWidget(rotulo(ajuda, "muted", wrap=True) if isinstance(ajuda, str) else ajuda)
    lay.addStretch(1)
    return w


def _detalhes(stats, sinais):
    """O resumo escrito dos resultados (HTML), um tema por linha."""
    n = len(stats)
    avisos = collections.Counter(_tipo_aviso(a) for s in stats
                                 for a in filter(None, (s.get("alertas") or "").split(" | ")))
    est = collections.Counter(s.get("estado_dist") for s in stats)
    temas = []
    if sinais:
        temas.append(("Sinais", ", ".join(sorted(sinais))))
    if avisos:
        temas.append(("Avisos mais frequentes", "<br>".join(f"{a} ({c} imagens)" for a, c in avisos.most_common(4))))
    if est.get("ok") or est.get("atencao") or est.get("perigo"):
        temas.append(("Veículo atrás na nossa faixa", " · ".join(f"{nome} {100 * est.get(k, 0) / n:.0f} %" for k, nome in
                      (("ok", "a distância segura"), ("atencao", "perto demais"), ("perigo", "em risco")))))
    man = manobras.resumo(stats)
    if man:
        temas.append(("Mudança de faixa possível, nos ciclos com faixa visível", " · ".join(
            f"{lado} {v['livre']:.0f} %" for lado, v in man["lados"].items())))
    tipos = [(lado, [s[c] for s in stats if s.get(c)]) for lado, c in (("esquerda", "tipo_esq"), ("direita", "tipo_dir"))]
    if any(t for _, t in tipos):
        temas.append(("Linhas (lados da imagem)", " · ".join(f"{lado}: {_maioria(t)}" for lado, t in tipos if t)))
    temas.append(("Ficheiros", "deteccoes.csv, linhas.csv, seguranca.csv e gráficos, na pasta dos resultados"))
    return "".join(f"<p style='margin:0 0 9px 0'><span style='color:{estilo.TEXTO2}'>{a}</span><br>{b}</p>" for a, b in temas)


def _maioria(lista):
    tipo, vezes = collections.Counter(lista).most_common(1)[0]
    return f"{textos.LINHAS.get(tipo, tipo)} ({100 * vezes / len(lista):.0f} %)"


def _tipo_aviso(txt):
    """'VEICULO ATRAS A 10 m (< 31 m)' -> 'Veículo atrás perto demais' (agrupa por tipo)."""
    t = txt.upper()
    for chave, nome in (("COLISAO", "Risco de colisão traseira"), ("VEICULO ATRAS", "Veículo atrás perto demais"),
                        ("ANGULO MORTO", "Veículo no ângulo morto"), ("DUAS RODAS", "Duas rodas a aproximar-se"),
                        ("PEAO", "Peão atrás"), ("PARE", "Marcha-atrás: parar"),
                        ("MARCHA-ATRAS", "Marcha-atrás: obstáculo perto")):
        if chave in t:
            return nome
    return textos.frase(txt)


def _abrir(caminho):
    if caminho and os.path.exists(caminho):
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(caminho))


def _excecao(tipo, valor, tb):
    texto = "".join(traceback.format_exception(tipo, valor, tb))
    try:
        os.makedirs(PASTA_RESULTADOS, exist_ok=True)
        with open(os.path.join(PASTA_RESULTADOS, "erros.log"), "a", encoding="utf-8") as f:
            f.write(f"\n=== {datetime.datetime.now()} ===\n{texto}")
    except Exception:
        pass
    if QtWidgets.QApplication.instance():
        QtWidgets.QMessageBox.critical(None, "Erro inesperado", f"{valor}\n\n(ver resultados/erros.log)")


def main():
    os.chdir(RAIZ)                         # modelos/ e pesos YOLO relativos ao projeto
    sys.excepthook = _excecao
    if sys.platform == "win32":            # ícone próprio na barra de tarefas
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("G6.VA.PercecaoTraseira")
        except Exception:
            pass
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    app.setApplicationName("Perceção Traseira")
    app.setStyleSheet(QSS)
    if os.path.isfile(estilo.ICONE):
        app.setWindowIcon(QtGui.QIcon(estilo.ICONE))
    j = Janela()
    j.show()
    if len(sys.argv) > 1 and os.path.exists(sys.argv[1]):   # abrir com um ficheiro (arrastar p/ o atalho)
        j._escolher(os.path.abspath(sys.argv[1]))
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
