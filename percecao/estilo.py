"""
estilo.py — o aspeto das janelas (aplicação e player), num só sítio: cores, folha de estilo, ícones
e as peças que as duas usam.

Cores da Universidade de Aveiro: preto e branco como base, verde UA (#92D400) como destaque. Cada tipo
de objeto tem sempre a mesma cor: no vídeo, na aplicação, no player e nos gráficos.
"""
import os

from PySide6 import QtCore, QtGui, QtSvg, QtWidgets

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ICONE = os.path.join(RAIZ, "assets", "icone.ico")
_ICONES = os.path.join(RAIZ, "assets", "icones").replace("\\", "/")

UA_VERDE = "#92D400"
UA_VERDE_HOVER = "#a6e21a"
UA_PRETO = "#000000"
BRANCO, TEXTO, TEXTO2 = "#ffffff", "#ececec", "#9a9a9a"
AMBAR, VERMELHO = "#f3b21b", "#ff6b5e"
COR = {"veic": "#4aa8ff", "duas_rodas": "#ff9a3c", "peoes": "#ffe14d", "sinais": "#e77be7", "linhas": UA_VERDE}
COR_NIVEL = {"perigo": VERMELHO, "atencao": AMBAR}

QSS = f"""
* {{ font-family: 'Segoe UI', 'Ubuntu', sans-serif; }}
QMainWindow, QDialog, QWidget#raiz {{ background: #0f0f0f; }}
QWidget {{ color: {TEXTO}; font-size: 13px; }}
QLabel, QCheckBox {{ background: transparent; }}
QFrame#cabecalho {{ background: {UA_PRETO}; border-bottom: 4px solid {UA_VERDE}; }}
QLabel#marca {{ color: {BRANCO}; font-size: 12px; font-weight: 600; letter-spacing: 1px; }}
QLabel#titulo {{ font-size: 26px; font-weight: 700; color: {BRANCO}; }}
QLabel#titulo2 {{ font-size: 18px; font-weight: 700; color: {BRANCO}; }}
QLabel#subtitulo {{ color: #a3a3a3; }}
QLabel#seccao {{ color: {UA_VERDE}; font-size: 11px; font-weight: 700; letter-spacing: 1px; }}
QLabel#campo {{ font-weight: 600; }}
QLabel#muted {{ color: {TEXTO2}; }}
QFrame#cartao {{ background: #1a1a1a; border: 1px solid #2a2a2a; border-radius: 14px; }}
QFrame#zona {{ background: #151515; border: 2px dashed #3a3a3a; border-radius: 16px; }}
QFrame#zona:hover {{ border-color: #5a5a5a; }}
QFrame#zona[ativa="true"] {{ border-color: {UA_VERDE}; background: #1a2210; }}
QFrame#zona[escolhida="true"] {{ border-style: solid; border-color: {UA_VERDE}; background: #182010; }}
QPushButton {{ background: #262626; border: 1px solid #383838; border-radius: 9px;
              padding: 8px 16px; font-weight: 600; color: #f2f2f2; }}
QPushButton:hover {{ background: #303030; border-color: #4a4a4a; }}
QPushButton:pressed {{ background: #3a3a3a; }}
QPushButton:focus {{ border-color: {UA_VERDE}; }}
QPushButton:disabled {{ color: #5f5f5f; background: #1b1b1b; border-color: #262626; }}
QPushButton#primario {{ background: {UA_VERDE}; border: none; color: {UA_PRETO}; font-size: 15px;
                       font-weight: 700; padding: 12px 26px; border-radius: 11px; }}
QPushButton#primario:hover {{ background: {UA_VERDE_HOVER}; }}
QPushButton#primario:disabled {{ background: #2c3320; color: #6b7358; }}
QPushButton#perigo {{ background: #3a1d1d; border-color: #5a2a2a; color: #ff8a8a; }}
QPushButton#perigo:hover {{ background: #472424; }}
QPushButton#seg {{ background: #1f1f1f; border: 1px solid #333333; border-radius: 8px;
                  padding: 7px 14px; color: #b5b5b5; }}
QPushButton#seg:hover {{ border-color: #555555; }}
QPushButton#seg:checked {{ background: {UA_VERDE}; border-color: {UA_VERDE}; color: {UA_PRETO}; }}
QPushButton#recente {{ background: transparent; border: none; text-align: left; color: {UA_VERDE};
                      padding: 3px 4px; font-weight: 500; }}
QPushButton#recente:hover {{ color: {BRANCO}; text-decoration: underline; }}
QPushButton#transporte {{ padding: 0; }}
QCheckBox {{ spacing: 8px; color: #d0d0d0; }}
QCheckBox::indicator {{ width: 18px; height: 18px; border-radius: 5px; border: 1px solid #4a4a4a;
                        background: #1f1f1f; }}
QCheckBox::indicator:hover {{ border-color: {UA_VERDE}; }}
QCheckBox::indicator:checked {{ background: {UA_VERDE}; border-color: {UA_VERDE};
                                image: url("{_ICONES}/visto.svg"); }}
QSpinBox, QComboBox {{ background: #1f1f1f; border: 1px solid #333333; border-radius: 8px; padding: 6px 8px; }}
QSpinBox {{ min-width: 110px; }}
QSpinBox:focus, QComboBox:focus {{ border-color: {UA_VERDE}; }}
QSpinBox:disabled {{ color: #5f5f5f; }}
QSpinBox::up-button, QSpinBox::down-button {{ background: transparent; border: none; width: 22px; }}
QSpinBox::up-button:hover, QSpinBox::down-button:hover {{ background: #303030; border-radius: 4px; }}
QSpinBox::up-arrow {{ image: url("{_ICONES}/cima.svg"); width: 11px; height: 11px; }}
QSpinBox::down-arrow, QComboBox::down-arrow {{ image: url("{_ICONES}/baixo.svg"); width: 11px; height: 11px; }}
QComboBox::drop-down {{ border: none; width: 22px; }}
QComboBox QAbstractItemView {{ background: #262626; selection-background-color: #3a3a3a; }}
QProgressBar {{ background: #232323; border: none; border-radius: 6px; height: 12px;
               text-align: center; color: transparent; }}
QProgressBar::chunk {{ background: {UA_VERDE}; border-radius: 6px; }}
QSlider::groove:horizontal {{ height: 6px; background: #2a2a2a; border-radius: 3px; }}
QSlider::sub-page:horizontal {{ background: {UA_VERDE}; border-radius: 3px; }}
QSlider::handle:horizontal {{ background: #eaecf2; width: 14px; margin: -5px 0; border-radius: 7px; }}
QSlider::handle:horizontal:hover {{ background: {BRANCO}; }}
QLabel#preview, QLabel#video {{ background: #000000; border: 1px solid #2a2a2a; border-radius: 12px; }}
QLabel#chipnum {{ font-size: 22px; font-weight: 700; color: {BRANCO}; }}
QLabel#chiplab {{ color: {TEXTO2}; font-size: 11px; }}
QLabel#info {{ font-size: 14px; }}
QLabel#pos {{ color: #b5b5b5; }}
QFrame#aviso {{ border-radius: 8px; background: #1a240b; }}
QFrame#aviso QLabel {{ color: {UA_VERDE}; font-weight: 600; }}
QFrame#aviso[nivel="atencao"] {{ background: #3a2c0c; }}
QFrame#aviso[nivel="atencao"] QLabel {{ color: {AMBAR}; }}
QFrame#aviso[nivel="perigo"] {{ background: #3d1a14; }}
QFrame#aviso[nivel="perigo"] QLabel {{ color: {VERMELHO}; }}
QTabWidget::pane {{ border: none; }}
QTabBar::tab {{ background: #1a1a1a; padding: 8px 16px; border-radius: 8px; margin-right: 4px; }}
QTabBar::tab:selected {{ background: {UA_VERDE}; color: {UA_PRETO}; }}
QToolTip {{ background: #000000; color: {BRANCO}; border: 1px solid {UA_VERDE}; }}
"""

# ícones de traço, 24 x 24; {c} é a cor
_TRACO = 'fill="none" stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"'
_SVG = {
    "play": '<path d="M7 4.5v15l12.5-7.5z" fill="{c}"/>',
    "pausa": '<path d="M7 5h3.6v14H7zM13.4 5H17v14h-3.6z" fill="{c}"/>',
    "recuar": f'<path d="M15 5l-7 7 7 7" {_TRACO}/>',
    "avancar": f'<path d="M9 5l7 7-7 7" {_TRACO}/>',
    "inicio": f'<path d="M18 5l-7 7 7 7M6.5 5v14" {_TRACO}/>',
    "fim": f'<path d="M6 5l7 7-7 7M17.5 5v14" {_TRACO}/>',
    "mapa": f'<path d="M9 4L3 6.5V20l6-2.5 6 2.5 6-2.5V4l-6 2.5zM9 4v13.5M15 6.5V20" {_TRACO}/>',
    "grafico": f'<path d="M4 4v16h16M8 15l4-5 3 3 5-7" {_TRACO}/>',
    "pasta": f'<path d="M3 6h6l2 2.5h10V19H3z" {_TRACO}/>',
    "video": f'<rect x="3" y="5" width="18" height="14" rx="2" {_TRACO}/><path d="M10 9v6l5-3z" fill="{{c}}"/>',
    "nova": f'<path d="M12 5v14M5 12h14" {_TRACO}/>',
    "rapida": '<path d="M13.5 2.5L5 14h5.6l-1.1 7.5L18.5 10h-6z" fill="{c}"/>',
    "precisa": f'<circle cx="12" cy="12" r="8" {_TRACO}/><circle cx="12" cy="12" r="2.6" fill="{{c}}"/>',
    "carregar": f'<path d="M12 15V4M7.5 8.5L12 4l4.5 4.5M4 15v5h16v-5" {_TRACO}/>',
    "visto": f'<path d="M5 12.5l4.5 4.5L19 7.5" {_TRACO}/>',
    "aviso": f'<path d="M12 4L2.8 20h18.4zM12 10.5v4M12 17.2v.1" {_TRACO}/>',
}


def pixmap(nome, cor=TEXTO, tam=20):
    """Ícone como imagem, nítido em ecrãs de alta densidade."""
    app = QtWidgets.QApplication.instance()
    esc = max(app.devicePixelRatio(), 1.0) if app else 1.0
    pm = QtGui.QPixmap(int(tam * esc), int(tam * esc))
    pm.fill(QtCore.Qt.transparent)
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">{_SVG[nome].format(c=cor)}</svg>'
    p = QtGui.QPainter(pm)
    QtSvg.QSvgRenderer(svg.encode()).render(p)
    p.end()
    pm.setDevicePixelRatio(esc)
    return pm


def icone(nome, cor=TEXTO, tam=20, cor_ligado=None):
    """QIcon; cor_ligado = a cor quando o botão está escolhido."""
    ic = QtGui.QIcon(pixmap(nome, cor, tam))
    if cor_ligado:
        ic.addPixmap(pixmap(nome, cor_ligado, tam), QtGui.QIcon.Normal, QtGui.QIcon.On)
    return ic


def rotulo(txt="", nome=None, wrap=False):
    l = QtWidgets.QLabel(txt)
    if nome:
        l.setObjectName(nome)
    l.setWordWrap(wrap)
    return l


def botao(txt="", ico=None, nome=None, slot=None, dica="", cor=None):
    b = QtWidgets.QPushButton(f" {txt}" if ico and txt else txt)     # folga entre o ícone e o texto
    if nome:
        b.setObjectName(nome)
    if ico:
        b.setIcon(icone(ico, cor or (UA_PRETO if nome == "primario" else TEXTO)))
        b.setIconSize(QtCore.QSize(18, 18))
    b.setCursor(QtCore.Qt.PointingHandCursor)
    b.setToolTip(dica)
    if slot:
        b.clicked.connect(lambda *_: slot())
    return b


def cartao(titulo=None, margens=(20, 14, 20, 16)):
    """Cartão com título: devolve (moldura, layout vertical)."""
    f = QtWidgets.QFrame()
    f.setObjectName("cartao")
    lay = QtWidgets.QVBoxLayout(f)
    lay.setContentsMargins(*margens)
    lay.setSpacing(8)
    if titulo:
        lay.addWidget(rotulo(titulo, "seccao"))
    return f, lay


def sombra(w, raio=28, alfa=110):
    ef = QtWidgets.QGraphicsDropShadowEffect(w)
    ef.setBlurRadius(raio)
    ef.setOffset(0, 6)
    ef.setColor(QtGui.QColor(0, 0, 0, alfa))
    w.setGraphicsEffect(ef)


def repolir(w):
    """Volta a aplicar a folha de estilo depois de mudar uma propriedade."""
    w.style().unpolish(w)
    w.style().polish(w)
    for f in w.findChildren(QtWidgets.QLabel):
        w.style().unpolish(f)
        w.style().polish(f)
