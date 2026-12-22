"""
player.py — player interativo para rever o vídeo COM as deteções.

Interface principal em Qt (PySide6): janela com tema escuro, barra de transporte
(início / recuar / play-pausa / avançar / fim), barra do tempo com os avisos marcados,
seletor de velocidade e estado da imagem (contagens, pavimento, aviso ou TTC). O aspeto
vem de estilo.py. Se o PySide6 não estiver disponível, recai para um player em OpenCV.

Controlos (Qt e OpenCV):
  ESPAÇO play/pausa · A/D ou ←/→ recuar/avançar · +/- velocidade ·
  HOME/END início/fim · G guias de estacionamento · V vista de cima · M mapa da volta ·
  Q/ESC sair. Com GNSS, o mapa da volta aparece sozinho quando o vídeo chega ao fim.

Como as deteções já estão calculadas, recuar/saltar é instantâneo.
"""
import time

from . import desenho, mapa, textos


def reproduzir(fonte, resultados, stats=None, fps=15.0, ttc_risco=1.0, estacionamento=False,
               bloquear=True):
    """bloquear=False: dentro de uma app Qt já a correr — devolve a janela (guarda-a!)."""
    if not resultados:
        print("Sem frames para mostrar."); return None
    opc = {"ttc_risco": ttc_risco, "estacionamento": estacionamento, "vista_cima": True}
    try:
        return _reproduzir_qt(fonte, resultados, stats, fps, opc, bloquear)
    except ImportError:
        print("(PySide6 indisponível — a usar o player simples em OpenCV)")
        _reproduzir_cv2(fonte, resultados, stats, fps, opc)


# ============================ player Qt (principal) ============================
def _reproduzir_qt(fonte, resultados, stats, fps, opc, bloquear=True):
    import cv2
    import numpy as np
    from PySide6 import QtCore, QtGui, QtWidgets

    from . import estilo

    if not fps or fps <= 0:
        fps = 15.0
    n = len(resultados)
    traj = mapa.do_resultado(resultados)

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    marcas = _marcas_de_avisos(resultados)

    class Barra(QtWidgets.QSlider):
        """Barra do tempo: em cima, um traço onde houve avisos (âmbar) ou perigo (vermelho). Clicar
        leva logo a esse sítio."""

        def __init__(self):
            super().__init__(QtCore.Qt.Horizontal)
            self.setRange(0, max(n - 1, 1))
            self.setMinimumHeight(30)
            self.setFocusPolicy(QtCore.Qt.NoFocus)
            self.setToolTip("Os traços por cima da barra são os avisos" if marcas else "")

        def _x(self, k):
            return 7 + (self.width() - 14) * k / max(n - 1, 1)

        def paintEvent(self, e):
            super().paintEvent(e)
            p = QtGui.QPainter(self)
            for nivel in ("atencao", "perigo"):                    # o perigo por cima
                cor = QtGui.QColor(estilo.COR_NIVEL[nivel])
                for a, b, nv in marcas:
                    if nv == nivel:
                        x = self._x(a)
                        p.fillRect(QtCore.QRectF(x, 1, max(self._x(b) - x, 2.0), 5), cor)
            p.end()

        def mousePressEvent(self, e):
            if e.button() == QtCore.Qt.LeftButton:
                f = (e.position().x() - 7) / max(self.width() - 14, 1)
                self.setValue(int(round(min(max(f, 0.0), 1.0) * (n - 1))))
            super().mousePressEvent(e)

    def transporte(nome, dica, slot, largo=False):
        b = estilo.botao("", nome, "primario" if largo else "transporte", slot, dica)
        b.setStyleSheet("padding: 0;")
        b.setFixedSize(60 if largo else 42, 38)
        b.setFocusPolicy(QtCore.Qt.NoFocus)
        return b

    def camada(txt, valor, slot):
        c = QtWidgets.QCheckBox(txt)
        c.setChecked(bool(valor))
        c.setFocusPolicy(QtCore.Qt.NoFocus)
        c.toggled.connect(slot)
        return c

    class Player(QtWidgets.QWidget):
        def __init__(self):
            super().__init__()
            self.setObjectName("raiz")
            self.setAttribute(QtCore.Qt.WA_StyledBackground, True)
            self.setWindowTitle("Perceção Traseira — player")
            self.resize(1180, 820)
            self.k = 0
            self.playing = False
            self.vel = 1.0
            self._sync = False
            self._ultimo_rgb = None
            self._rgb_mapa = None
            self.no_mapa = False

            # --- vídeo ---
            self.lbl = QtWidgets.QLabel(alignment=QtCore.Qt.AlignCenter)
            self.lbl.setMinimumSize(640, 360)
            self.lbl.setObjectName("video")

            # --- barra de estado (contagens + TTC) ---
            self.lblInfo = QtWidgets.QLabel("—")
            self.lblInfo.setObjectName("info")
            self.lblTTC = QtWidgets.QLabel("")
            self.lblTTC.setObjectName("ttc")

            # --- transporte ---
            self.btIni = transporte("inicio", "Início (Home)", self.ir_inicio)
            self.btRec = transporte("recuar", "Recuar uma imagem (A / ←)", lambda: self.passo(-1))
            self.btPlay = transporte("play", "Reproduzir / pausa (Espaço)", self.play_pausa, largo=True)
            self.btAva = transporte("avancar", "Avançar uma imagem (D / →)", lambda: self.passo(1))
            self.btFim = transporte("fim", "Fim (End)", self.ir_fim)

            self.cboVel = QtWidgets.QComboBox()
            self.cboVel.addItems(["0,25×", "0,5×", "1×", "2×", "4×"])
            self.cboVel.setToolTip("Velocidade (+ / −)")
            self.cboVel.setFocusPolicy(QtCore.Qt.NoFocus)
            self.cboVel.setCurrentText("1×")
            self.cboVel.currentTextChanged.connect(self.mudar_vel)

            self.slider = Barra()
            self.slider.valueChanged.connect(self.on_slider)

            self.lblPos = QtWidgets.QLabel("0 / 0")
            self.lblPos.setObjectName("pos")

            # --- camadas (liga/desliga) ---
            self.chkGuias = camada("Guias de estacionamento (G)", opc["estacionamento"], self._camadas)
            self.chkVista = camada("Vista de cima (V)", opc["vista_cima"], self._camadas)

            self.btMapa = estilo.botao("Mapa da volta", "mapa", None, self.ver_mapa, "Mapa da volta (M)")
            self.btMapa.setFocusPolicy(QtCore.Qt.NoFocus)
            self.btMapa.setVisible(traj is not None)

            # --- layout ---
            barra = QtWidgets.QHBoxLayout()
            for b in (self.btIni, self.btRec, self.btPlay, self.btAva, self.btFim):
                barra.addWidget(b)
            barra.addWidget(self.cboVel)
            barra.addSpacing(8)
            barra.addWidget(self.lblPos)
            barra.addStretch(1)
            for c in (self.chkGuias, self.chkVista, self.btMapa):
                barra.addWidget(c)
                barra.addSpacing(6)

            estado = QtWidgets.QHBoxLayout()
            estado.addWidget(self.lblInfo)
            estado.addStretch(1)
            estado.addWidget(self.lblTTC)

            lay = QtWidgets.QVBoxLayout(self)
            lay.setContentsMargins(14, 14, 14, 12)
            lay.setSpacing(8)
            lay.addWidget(self.lbl, 1)
            lay.addLayout(estado)
            lay.addWidget(self.slider)
            lay.addLayout(barra)

            self.setStyleSheet(estilo.QSS)

            self.timer = QtCore.QTimer(self)
            self.timer.timeout.connect(self._tick)

            self.render()

        def _camadas(self, *_):
            opc["estacionamento"] = self.chkGuias.isChecked()
            opc["vista_cima"] = self.chkVista.isChecked()
            self.render()

        # ---- render ----
        def ver_mapa(self):
            """Mostra o mapa da volta no lugar do vídeo; outra vez, volta ao vídeo."""
            if self.playing:
                self.play_pausa()
            if self.no_mapa or traj is None:
                self.render()
                return
            if self._rgb_mapa is None:
                self._rgb_mapa = cv2.cvtColor(mapa.quadro(traj), cv2.COLOR_BGR2RGB)
            self.no_mapa, self._ultimo_rgb = True, self._rgb_mapa
            self._mostrar()

        def render(self):
            self.no_mapa = False
            self.k = max(0, min(self.k, n - 1))
            frame = fonte.ler(self.k)
            if frame is not None:
                out = desenho.desenhar(frame, resultados[self.k], **opc)
                self._ultimo_rgb = cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
            self._mostrar()
            self._sync = True
            self.slider.setValue(self.k)
            self._sync = False
            self._atualizar_info()

        def _mostrar(self):
            if self._ultimo_rgb is None:
                return
            rgb = np.ascontiguousarray(self._ultimo_rgb)
            h, w, ch = rgb.shape
            qimg = QtGui.QImage(rgb.data, w, h, ch * w, QtGui.QImage.Format_RGB888)
            pix = QtGui.QPixmap.fromImage(qimg.copy())
            self.lbl.setPixmap(pix.scaled(self.lbl.size(), QtCore.Qt.KeepAspectRatio,
                                          QtCore.Qt.SmoothTransformation))

        def _atualizar_info(self):
            r = resultados[self.k]
            cont = textos.contagens(r)
            lin = r.get("linhas") or {}
            chao = textos.marcacoes(lin.get("marcacoes", []))
            partes = [f"<b>Linhas</b> {textos.linhas(lin)}"] + ([f"<b>Pavimento</b> {chao}"] if chao else [])
            partes += [f"<span style='color:{estilo.COR[g]}'>■</span> <b>{nome}</b> {cont[g]}" for g, nome in
                       (("veic", "Veículos"), ("duas_rodas", "2 rodas"), ("peoes", "Peões"), ("sinais", "Sinais"))]
            self.lblInfo.setText("&nbsp;&nbsp;&nbsp;".join(partes))
            alertas = (r.get("seg") or {}).get("alertas", [])
            t = stats[self.k].get("ttc_min", float("inf")) if stats is not None and self.k < len(stats) else float("inf")
            if alertas:
                nivel, txt = alertas[0]
                txt, cor = "⚠ " + textos.frase(txt), estilo.COR_NIVEL.get(nivel, estilo.AMBAR)
            elif t != float("inf"):
                txt, cor = f"TTC {textos.num(t)} s", "#36d399"
            else:
                txt, cor = "Sem riscos", estilo.TEXTO2
            self.lblTTC.setText(txt)
            self.lblTTC.setStyleSheet(f"color:{cor}; font-weight:700;")
            self.lblPos.setText(f"<b style='color:#ffffff'>{textos.relogio(self.k / fps)}</b> / "
                                f"{textos.relogio((n - 1) / fps)}  ·  imagem {self.k + 1} de {n}")

        # ---- controlo ----
        def play_pausa(self):
            self.playing = not self.playing
            self.btPlay.setIcon(estilo.icone("pausa" if self.playing else "play", estilo.UA_PRETO))
            if self.playing:
                if self.k >= n - 1:
                    self.k = 0
                self._t_tick, self._saldo = time.monotonic(), 0.0
                self.timer.start(self._intervalo())
            else:
                self.timer.stop()

        def _intervalo(self):
            return max(int(1000.0 / (fps * self.vel)), 1)

        def _tick(self):
            if self.k >= n - 1:
                self.play_pausa()
                if traj is not None:                      # fim da volta: o mapa
                    self.ver_mapa()
                return
            # pelo relógio: se desenhar demorar mais do que uma imagem, salta-se (não fica em câmara lenta)
            agora = time.monotonic()
            self._saldo = min(self._saldo + (agora - self._t_tick) * fps * self.vel, 8.0)
            self._t_tick = agora
            salto = int(self._saldo)
            if salto < 1:
                return
            self._saldo -= salto
            self.k = min(self.k + salto, n - 1)
            self.render()

        def passo(self, d):
            if self.playing:
                self.play_pausa()
            self.k += d
            self.render()

        def ir_inicio(self):
            if self.playing:
                self.play_pausa()
            self.k = 0; self.render()

        def ir_fim(self):
            if self.playing:
                self.play_pausa()
            self.k = n - 1; self.render()

        def mudar_vel(self, txt):
            try:
                self.vel = float(txt.replace("×", "").replace(",", "."))
            except ValueError:
                self.vel = 1.0
            if self.playing:
                self.timer.start(self._intervalo())

        def on_slider(self, v):
            if self._sync:
                return
            if self.playing:
                self.play_pausa()
            self.k = v
            self.render()

        def resizeEvent(self, e):
            self._mostrar()
            super().resizeEvent(e)

        def keyPressEvent(self, e):
            K = QtCore.Qt
            if e.key() == K.Key_Space:
                self.play_pausa()
            elif e.key() in (K.Key_Right, K.Key_D):
                self.passo(1)
            elif e.key() in (K.Key_Left, K.Key_A):
                self.passo(-1)
            elif e.key() in (K.Key_Plus, K.Key_Equal):
                self._mudar_vel_passo(+1)
            elif e.key() == K.Key_Minus:
                self._mudar_vel_passo(-1)
            elif e.key() == K.Key_Home:
                self.ir_inicio()
            elif e.key() == K.Key_End:
                self.ir_fim()
            elif e.key() == K.Key_G:
                self.chkGuias.toggle()
            elif e.key() == K.Key_V:
                self.chkVista.toggle()
            elif e.key() == K.Key_M:
                self.ver_mapa()
            elif e.key() in (K.Key_Q, K.Key_Escape):
                self.close()
            else:
                super().keyPressEvent(e)

        def _mudar_vel_passo(self, d):
            i = min(max(self.cboVel.currentIndex() + d, 0), self.cboVel.count() - 1)
            self.cboVel.setCurrentIndex(i)

    w = Player()
    w.show()
    if not bloquear:
        return w
    app.exec()
    return None


def _marcas_de_avisos(resultados):
    """[(primeira imagem, última, nível)] de cada aviso seguido, para a barra do tempo."""
    marcas = []
    for k, r in enumerate(resultados):
        al = (r.get("seg") or {}).get("alertas") or []
        if not al:
            continue
        nivel = "perigo" if any(n == "perigo" for n, _ in al) else "atencao"
        if marcas and marcas[-1][1] == k - 1 and marcas[-1][2] == nivel:
            marcas[-1][1] = k
        else:
            marcas.append([k, k, nivel])
    return marcas


# ======================== player OpenCV (fallback) ========================
def _reproduzir_cv2(fonte, resultados, stats, fps, opc):
    import cv2
    n = len(resultados)
    if not fps or fps <= 0:
        fps = 15.0
    win = "Percecao - player (ESPACO play | a/d frame | +/- veloc | q sair)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, min(fonte.largura, 1280), min(fonte.altura, 720))
    est = {"k": 0, "play": False, "vel": 1.0, "mapa": False}
    traj = mapa.do_resultado(resultados)
    img_mapa = mapa.quadro(traj) if traj is not None else None

    def on_tb(v):
        est["k"] = max(0, min(v, n - 1))
    cv2.createTrackbar("frame", win, 0, max(n - 1, 1), on_tb)

    while True:
        k = est["k"]
        frame = None if est["mapa"] else fonte.ler(k)
        if est["mapa"]:
            cv2.imshow(win, img_mapa)
        if frame is not None:
            out = desenho.desenhar(frame, resultados[k], **opc)
            cv2.imshow(win, out)
        if cv2.getTrackbarPos("frame", win) != k:
            cv2.setTrackbarPos("frame", win, k)
        espera = max(int(1000.0 / (fps * est["vel"])), 1) if est["play"] else 30
        tecla = cv2.waitKey(espera) & 0xFF
        if tecla == ord("q") or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break
        if tecla == ord("m") and img_mapa is not None:
            est["mapa"], est["play"] = not est["mapa"], False
        elif tecla != 255:
            est["mapa"] = False
        if tecla == ord(" "):
            est["play"] = not est["play"]
        elif tecla in (ord("d"), 83):
            est["play"] = False; est["k"] = min(k + 1, n - 1)
        elif tecla in (ord("a"), 81):
            est["play"] = False; est["k"] = max(k - 1, 0)
        elif tecla in (ord("+"), ord("=")):
            est["vel"] = min(est["vel"] * 2, 8.0)
        elif tecla == ord("-"):
            est["vel"] = max(est["vel"] / 2, 0.25)
        elif tecla == ord("g"):
            opc["estacionamento"] = not opc["estacionamento"]
        elif tecla == ord("v"):
            opc["vista_cima"] = not opc["vista_cima"]
        elif est["play"]:
            est["k"] = k + 1
        if est["k"] >= n:
            est["k"], est["mapa"] = n - 1, est["play"] and img_mapa is not None    # fim: o mapa
            est["play"] = False
    cv2.destroyWindow(win)
