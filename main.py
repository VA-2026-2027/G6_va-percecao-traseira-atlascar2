#!/usr/bin/env python3
"""
main.py — aplicação fora de linha da perceção traseira do ATLASCAR2 (Projeto 2).

Basta dar Run (ou: python main.py). Faz, numa só passagem sobre a fonte:
  - deteção + rastreio (YOLO) de veículos / duas rodas / peões / sinais
  - marcações no pavimento: linhas da faixa (+ tipo), passadeiras, guias de abrandamento, linhas de paragem
  - sinais (modelos treinados: 43 tipos GTSRB + 159 sinais portugueses; ou clássico cor + forma)
  - tempo-para-colisão (TTC) dos veículos que seguem atrás
  - distância (monocular) a cada objeto e AVISOS: distância de segurança,
    mudança de faixa (faixa ao lado livre? linha contínua?), ângulo morto,
    peão atrás, espaço livre atrás (estacionamento)
  - estatísticas, gráficos e exportação para CSV
  - player interativo no fim (recuar, avançar, velocidade, seek)
Para o apoio ao estacionamento (3D/RGB-D) ver percecao/percecao3d.py.

Edita o bloco CONFIG abaixo e corre, ou dá a gravação na linha de comandos:
    python main.py [gravação]
(Também aceita variáveis de ambiente VA_FONTE, VA_MAX_FRAMES, VA_MOSTRAR, VA_GRAFICOS,
úteis para testes rápidos. Para mais opções: python -m percecao --help)
"""
import argparse
import os

# ========================= CONFIG (edita e dá Run) =========================
# >>> METE AQUI o caminho do que queres analisar (entre as aspas, depois do r):
FONTE = r"data\videos_teste\videoplayback.mp4"   # relativo à pasta do projeto
#   -> vídeo .avi/.mp4, pasta de imagens, OU pasta/.mcap de um rosbag (converte sozinho)
#   Exemplos (Windows):
#     FONTE = r"C:\Users\tomas\Desktop\o_meu_video.mp4"
#     FONTE = r"data\bags_ros2\g02_camtras_20261104_160818_percurso1"   # pasta do bag
FONTE = os.environ.get("VA_FONTE", FONTE)   # (permite também definir por variável de ambiente)
MODELO = "modelos/yolo11m.pt"  # modelo YOLO (descarregado na 1.ª vez). 'm' = bom equilíbrio
                           #   precisão/velocidade com GPU. Sem GPU: "modelos/yolo11n.pt" + IMGSZ=640.
IMGSZ = 1280               # resolução de inferência: 1280 apanha objetos PEQUENOS
                           #   (sinais ao longe) muito melhor que 640 — testado: 16x mais STOP
CONF = 0.25                # confiança mínima do YOLO
USAR_TRACK = True          # rastreio com IDs (ByteTrack) — preciso para o TTC
LINHAS = True              # deteção das linhas da faixa (método da aula 5, sem calibração)
# Afinar as linhas para ESTE vídeo (opcional; ver PARAMS em percecao/linhas.py). Ex.:
#   {"v_base": 0.82}     -> a câmara apanha o carro/capô em baixo (ex. Argoverse)
#   {"horizonte": 0.40}  -> fixar o horizonte (fração da altura). Por omissão é fixo
#                           em 0.356 nos vídeos 640x480 da câmara do ATLASCAR2 e estimado
#                           pelo ponto de fuga nos outros
LINHAS_PARAMS = {}
SINAIS_CLASSICO = True     # YOLO (stop) + detetor clássico (restantes sinais PT)
# Sinais TREINADOS (gerados por treino/treinar_sinais.py). Se existirem, substituem o
# detetor clássico e reconhecem 43 tipos (limite 50, cedência, rotunda, obras...).
SINAIS_DET = "modelos/sinais_det.pt"
SINAIS_CLS = "modelos/sinais_cls.pt"
SINAIS_PT = "modelos/sinais_pt_cls.pt"   # sinais PORTUGUESES (treino/sinais_pt.py); "" desliga
ANALISAR_APROX = True      # TTC dos veículos atrás
LIMIAR_RISCO = 1.0         # TTC (s): PERIGO só com 1 s ou menos até à colisão
SEGURANCA = True           # distâncias + avisos (ver percecao/seguranca.py)
SEGURANCA_PARAMS = {}      # ex.: {"vel_ego_kmh": 50} -> regra dos 2 s; {"traseira": False}
                           #      para vídeos de câmara FRONTAL (lados não espelhados);
                           #      {"dist_seguranca": 15}; LINHAS_PARAMS {"altura": 1.0}
                           #      (altura da câmara, em m) acerta a escala das distâncias
ESTACIONAMENTO = False     # guias de distância no chão (também: tecla G no player)
MOSTRAR = os.environ.get("VA_MOSTRAR", "1") != "0"     # abrir o player no fim
GRAFICOS = os.environ.get("VA_GRAFICOS", "1") != "0"   # mostrar gráficos
GRAVAR_VIDEO = os.environ.get("VA_GRAVAR_VIDEO", "0") != "0"  # gravar vídeo anotado (mp4)
FICH_VIDEO = None           # None = resultados/<gravação>_<data>/video_anotado.mp4
MAX_FRAMES = int(os.environ.get("VA_MAX_FRAMES", "0")) # 0 = todas (ex. 50 p/ testar)
FICH_GT = ""               # ground truth .json (opcional) -> avaliação de métricas
# ==========================================================================


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("fonte", nargs="?", help="gravação a analisar (omissão: FONTE, no bloco CONFIG)")
    a = ap.parse_args()
    fonte = os.path.abspath(a.fonte) if a.fonte else FONTE
    os.chdir(os.path.dirname(os.path.abspath(__file__)))   # corre a partir do Projeto/
    from percecao.app import executar
    from percecao.pipeline import Config
    executar(fonte,
             Config(modelo=MODELO, imgsz=IMGSZ, conf=CONF, usar_track=USAR_TRACK,
                    linhas=LINHAS, linhas_params=LINHAS_PARAMS,
                    sinais_det=SINAIS_DET, sinais_cls=SINAIS_CLS, sinais_pt=SINAIS_PT,
                    sinais_classico=SINAIS_CLASSICO, ttc=ANALISAR_APROX,
                    limiar_risco=LIMIAR_RISCO, seguranca=SEGURANCA,
                    seguranca_params=SEGURANCA_PARAMS),
             mostrar=MOSTRAR, graficos=GRAFICOS, gravar_video=GRAVAR_VIDEO,
             fich_video=FICH_VIDEO, max_frames=MAX_FRAMES, fich_gt=FICH_GT,
             estacionamento=ESTACIONAMENTO)


if __name__ == "__main__":
    main()
