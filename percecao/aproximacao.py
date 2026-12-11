"""
aproximacao.py — tempo-para-colisão (TTC) dos veículos que seguem atrás, pelo crescimento
aparente da caixa (looming).

Se um objeto se aproxima a velocidade constante, o seu tamanho na imagem s cresce e
TTC = s / (ds/dt) = 1 / (d ln s / dt). Não depende da calibração da câmara (nem da altura,
nem do horizonte): só do tamanho da caixa em píxeis.

Contra o ruído (caixa a "respirar", carros parados, câmara a tremer):
  - janela em SEGUNDOS (não em imagens): o mesmo comportamento a 15 ou a 7 imagens/s;
  - declive robusto (Theil-Sen: mediana dos declives entre pares) de ln(altura): uma
    caixa má não estraga a estimativa, como acontecia com a regressão linear;
  - a largura tem de crescer também (uma caixa que só cresce em altura é a deteção a
    mudar, por exemplo o tejadilho a entrar, não o carro a aproximar-se);
  - crescimento relativo mínimo (5 %/s -> TTC até 20 s) e confirmação em várias
    atualizações seguidas; caixas cortadas pela borda não contam (crescem sem se aproximar);
  - o declive mede o meio da janela: o TTC é corrigido para o instante atual (sem isto
    vinha atrasado meia janela, ~0,6 s, o que perto do limiar de 1 s é muito).

A segurança (seguranca.py) cruza este TTC com o da distância (d / velocidade de
aproximação) e com a velocidade do carro.
"""
import numpy as np


def declive_robusto(t, y):
    """Declive de Theil-Sen: mediana dos declives entre todos os pares (t crescente)."""
    t = np.asarray(t, float)
    y = np.asarray(y, float)
    i, j = np.triu_indices(len(t), 1)
    dt = t[j] - t[i]
    ok = dt > 1e-6
    if not ok.any():
        return 0.0
    return float(np.median((y[j] - y[i])[ok] / dt[ok]))


class Aproximacao:
    def __init__(self, janela_s=1.2, min_amostras=5, min_duracao=0.5, cres_rel_min=0.05,
                 confirmar=2, limiar_risco=1.0, frac_largura=0.3):
        self.janela_s = janela_s
        self.min_amostras = min_amostras
        self.min_duracao = min_duracao
        self.cres_rel_min = cres_rel_min   # 5 %/s: TTC até ~20 s; abaixo disto é ruído
        self.confirmar = confirmar
        self.limiar_risco = limiar_risco
        self.frac_largura = frac_largura
        self._hist = {}       # (grupo, id) -> lista de (t, altura, largura)
        self._seguidos = {}   # (grupo, id) -> nº de atualizações seguidas a aproximar-se

    def atualizar(self, veic, t, grupo="veic", forma=None):
        """veic: dict com 'bb' e 'id'. Devolve a lista de TTC (s) alinhada às caixas
        (inf = não se aproxima ou não se sabe)."""
        bbs = veic.get("bb", [])
        ids = veic.get("id", [])
        ttc = [float("inf")] * len(bbs)
        for k, (x, y, w, h) in enumerate(bbs):
            oid = ids[k] if k < len(ids) else -1
            if oid is None or oid < 0:     # sem rastreio não há histórico fiável
                continue
            chave = (grupo, oid)
            if forma is not None:
                H, W = forma[:2]
                m = 0.02 * W
                if x <= m or x + w >= W - m or y + h >= H - 3:
                    self._hist.pop(chave, None)
                    self._seguidos.pop(chave, None)
                    continue
            hist = [a for a in self._hist.get(chave, []) if t - a[0] <= self.janela_s]
            hist.append((t, max(h, 1.0), max(w, 1.0)))
            self._hist[chave] = hist
            if len(hist) < self.min_amostras or hist[-1][0] - hist[0][0] < self.min_duracao:
                continue
            tt = np.array([a[0] for a in hist]) - hist[0][0]
            kh = declive_robusto(tt, np.log([a[1] for a in hist]))
            kw = declive_robusto(tt, np.log([a[2] for a in hist]))
            if kh >= self.cres_rel_min and kw >= self.frac_largura * kh:
                n = self._seguidos[chave] = self._seguidos.get(chave, 0) + 1
                if n >= self.confirmar:
                    # o declive mede o crescimento a MEIO da janela; a velocidade constante o
                    # TTC desce 1 s por segundo: corrige-se para o instante atual
                    ttc[k] = float(max(0.05, 1.0 / kh - (tt[-1] - float(np.median(tt)))))
            else:
                self._seguidos[chave] = 0
        # esquece objetos que já não se veem há muito (memória não cresce sem fim)
        for c in [c for c, h in self._hist.items() if t - h[-1][0] > 5.0]:
            del self._hist[c]
            self._seguidos.pop(c, None)
        return ttc

    def ttc_minimo(self, ttc):
        finitos = [v for v in ttc if np.isfinite(v)]
        return min(finitos) if finitos else float("inf")
