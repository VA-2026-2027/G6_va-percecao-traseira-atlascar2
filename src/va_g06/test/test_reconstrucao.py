"""Mensagens da perceção -> dados do desenho (nó visualizador), sem ROS."""
import math
from types import SimpleNamespace as NS

import numpy as np

from va_g06 import reconstrucao as R

NAN, INF = float("nan"), float("inf")


def _agente(cat, classe, i, x, faixa, d=NAN, ttc=INF):
    return NS(categoria=cat, classe=classe, id=i, confianca=0.9, x=x, y=200.0, largura=60.0,
              altura=40.0, distancia=d, lateral=0.5, faixa=faixa, cortada=False, ttc=ttc,
              vel_aproximacao=NAN)


def _p(u, v):
    return NS(x=float(u), y=float(v), z=0.0)


def test_grupos_e_faixas():
    msg = NS(agentes=[_agente("veiculo", "carro", 7, 100.0, "nossa", d=12.0),
                      _agente("peao", "peao", 3, 300.0, "esquerda"),
                      _agente("sinal", "STOP", -1, 400.0, "")])
    res = R.grupos(msg, traseira=True)
    assert res["veic"]["bb"] == [[100.0, 200.0, 60.0, 40.0]]
    assert res["veic"]["faixa"] == ["ego"] and res["veic"]["dist"] == [12.0]
    # câmara traseira: a esquerda do CARRO aparece à direita da imagem
    assert res["peoes"]["faixa"] == ["img_dir"] and res["peoes"]["dist"] == [None]
    assert res["sinais"]["tipo"] == ["STOP"]


def test_linhas_tracos_e_seguidor():
    H, W = 480, 640
    # uma linha à direita do carro (esquerda da imagem): reta na metade de baixo
    pts = [_p(200 - 40 * k, 300 + 30 * k) for k in range(6)]
    tracos = pts[:2] + pts[3:5]
    linha = NS(lado="direita", tipo="tracejada", pontos=pts, tracos=tracos, tracos_n=[2, 2])
    div = NS(lado="divisoria", tipo="estimada", pontos=[_p(420 + 30 * k, 300 + 30 * k) for k in range(6)],
             tracos=[], tracos_n=[])
    pav = NS(n_linhas=1, horizonte=175.0, linhas=[linha, div], marcacoes=[])
    lin = R.linhas(pav, (H, W, 3))
    assert lin["esq"] is not None and lin["dir"] is None
    assert lin["esq"]["tracos"] == [[[200.0, 300.0], [160.0, 330.0]], [[80.0, 390.0], [40.0, 420.0]]]
    assert len(lin["esq"]["coef"]) == 3 and np.all(np.isfinite(lin["esq"]["coef"]))
    assert lin["divisoria"] is not None and lin["divisoria"]["estimada"]

    ag = NS(agentes=[_agente("veiculo", "carro", 1, 100.0, "nossa", d=20.0),
                     _agente("veiculo", "carro", 2, 300.0, "nossa", d=9.0)])
    seg = NS(estado_distancia="atencao", distancia_atras=9.0, distancia_minima=10.0,
             ttc_atras=INF, vel_aproximacao=NAN, mudar_esquerda="livre", mudar_direita="ocupado",
             espaco_livre_atras=NAN, avisos=[NS(nivel="atencao", texto="VEICULO ATRAS")])
    res = R.resultados(ag, pav, seg, (H, W, 3))
    s = res["seg"]
    assert s["seguidor"]["grupo"] == "veic" and s["seguidor"]["i"] == 1     # o de 9 m
    assert s["mudanca"]["direita"][0] == "ocupado" and s["livre_atras"] is None
    assert s["tipos_linha"] == {"direita": "tracejada"}
    assert math.isclose(res["linhas"]["horizonte"], 175.0)


# ------------------------------------------------------------------ parte 2 (visualizador)
def _pts3(xy, z=0.0):
    return [NS(x=float(x), y=float(y), z=z) for x, y in xy]


def test_estacionamento_volta_ao_desenho():
    borda = [(-1.70 - 0.05 * k, 0.85) for k in range(80)]
    msg = NS(ativo=True, nivel="amarelo", distancia_minima=1.2, distancia_toque=1.3, toque_estimado=False,
             periodo_bip=0.35, distancia_setor=[NAN, 1.2, 2.5], nivel_setor=["livre", "amarelo", "verde"],
             setor_estimado=[False, False, True], direcao=0.1, fonte_direcao="can", fontes=["camara", "lidar"],
             x_para_choques=-1.70, largura=1.5, borda_esquerda=_pts3(borda),
             borda_direita=_pts3([(x, -y) for x, y in borda]),
             obstaculos=_pts3([(-3.0, 0.0)]) + _pts3([(-3.2, 0.3)], z=1.0))
    est = R.estacionamento(msg)
    assert est["ativo"] and est["nivel"] == "amarelo"
    assert est["setores"]["esquerda"]["d"] is None and est["setores"]["centro"]["d"] == 1.2
    assert est["trajeto"]["esquerda"].shape == (80, 2)
    assert list(est["estimados"]) == [False, True]
    assert R.estacionamento(NS(ativo=False)) == {"ativo": False}


def test_manobras_volta_ao_desenho():
    reta = _pts3([(0.5 * k, 0.0) for k in range(40)])
    esq = _pts3([(0.5 * k, 3.5 * min(1, k / 30)) for k in range(40)])
    msg = NS(ativo=True, fonte_estrada="camara", escolhida=0,
             candidatas=[NS(lado="ficar", duracao=4.0, valida=True, motivo="", custo=0.0, pontos=reta),
                         NS(lado="esquerda", duracao=4.0, valida=False, motivo="veic 3", custo=1.0, pontos=esq),
                         NS(lado="direita", duracao=4.0, valida=False, motivo="linha continua", custo=1.0,
                            pontos=esq)])
    man = R.manobras(msg, (-0.5, 0.0))
    assert man["escolhida"] is man["candidatas"][0]          # o desenho compara por identidade
    assert man["lados"] == {"esquerda": ("ocupado", "veic 3"), "direita": ("proibido", "linha continua")}


def test_desenho_com_a_parte2_reconstruida():
    """O visualizador desenha o cartão de estacionamento e as candidatas sem rebentar."""
    from percecao import desenho
    H, W = 720, 1280
    frame = np.full((H, W, 3), 90, np.uint8)
    res = R.resultados(NS(agentes=[]), None, None, frame.shape)
    borda = [(-1.70 - 0.05 * k, 0.85) for k in range(80)]
    res["estac"] = R.estacionamento(NS(
        ativo=True, nivel="vermelho", distancia_minima=0.4, distancia_toque=0.4, toque_estimado=True,
        periodo_bip=0.0, distancia_setor=[NAN, 0.4, NAN], nivel_setor=["livre", "vermelho", "livre"],
        setor_estimado=[False, True, False], direcao=NAN, fonte_direcao="", fontes=["camara"],
        x_para_choques=-1.70, largura=1.5, borda_esquerda=_pts3(borda),
        borda_direita=_pts3([(x, -y) for x, y in borda]), obstaculos=_pts3([(-2.1, 0.0)], z=1.0)))
    out = desenho.desenhar(frame, res)
    assert out.shape == frame.shape and not np.array_equal(out, frame)
