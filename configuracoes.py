"""
configuracoes.py — método em duas etapas: configurações de mão -> sinais.

IDEIA
O método original (comum.py + 2_treinar.py) entrega ao modelo de sinais os 21 pontos de cada mão
"crus" (forma relativa ao punho). O modelo precisa descobrir sozinho, a partir de ~50 vídeos por
sinal, que formatos de mão importam. Aqui dividimos o problema como a fonologia da Libras divide:

  1) Um CLASSIFICADOR DE CONFIGURAÇÕES DE MÃO, treinado no LIBRAS-HC-RGBDS-2011 (61 configurações
     da tabela de Pimenta e Quadros, 6 pessoas), olha UMA mão em UM frame e diz qual configuração é.
  2) O MODELO DE SINAIS recebe, a cada frame: posição do rosto, posição e orientação de cada mão e a
     configuração de cada mão (as 61 probabilidades do classificador). Ele aprende o sinal como uma
     SEQUÊNCIA de configurações em lugares e movimentos específicos.

Isso é "transferência de conhecimento": o que o classificador aprendeu com 61 x ~10 vídeos de
configurações vira uma representação compacta e já com significado, que o modelo de sinais não
precisa reaprender.

POR QUE A ORIENTAÇÃO ENTRA SEPARADA
No LIBRAS-HC cada pessoa gira a mão durante a gravação (dissertação, Figura 4.4), e a forma é
descrita num referencial PRÓPRIO DA MÃO (forma_canonica): o classificador aprende a configuração
independentemente de para onde a palma aponta. Mas a orientação da palma é outro parâmetro da Libras
e distingue sinais; por isso o modelo de sinais recebe a orientação em separado (eixos_mao).

ESPELHO / MÃO ESQUERDA
Uma configuração vale para as duas mãos (a esquerda é o espelho da direita). No referencial da mão,
espelhar = trocar o sinal da coordenada z (ver forma_canonica); o classificador é treinado com esse
espelhamento aleatório e reconhece a configuração em qualquer uma das mãos.

PROFUNDIDADE
O MediaPipe dá x em frações da largura da imagem e z "na mesma escala de x". O comum.limpar()
multiplica x pela razão de aspecto (largura/altura) e deixa z como está; aqui z também é multiplicado
(mao_metrica), senão a profundidade teria escalas diferentes no LIBRAS-HC (4:3) e nos vídeos 16:9.
A razão vai em seq["aspecto"] (um valor por frame, para acompanhar os recortes no tempo).
"""
import numpy as np
import torch
import torch.nn as nn

from comum import (DIST_SEM_CONTATO, POSE_IDX, R_LARG_A, R_LARG_B, R_NARIZ, _referencial)

N_CONFIGURACOES = 61
SLOTS = (("mao_esq", "cm_esq"), ("mao_dir", "cm_dir"))   # slot da mão -> chave da configuração
DEDOS = [[0, 1, 2, 3, 4], [0, 5, 6, 7, 8], [0, 9, 10, 11, 12], [0, 13, 14, 15, 16], [0, 17, 18, 19, 20]]
PONTAS = [4, 8, 12, 16, 20]
R_OLHO_A, R_OLHO_B = 6, 7   # cantos externos dos olhos em ROSTO_IDX (inclinação da cabeça)


def nome_configuracao(z):
    """Índice do dataset (0-60) -> número na Figura 1.1 da dissertação (1-61), conferido visualmente."""
    return f"CM {z + 1}"


# ----------------------------------------------------------------------------
# Representação de UMA mão
# ----------------------------------------------------------------------------
def mao_metrica(mao, aspecto):
    """mao (T, 21, 3) com x já corrigido; aspecto escalar ou (T, 1). Devolve cópia com z também corrigido."""
    m = mao.copy()
    m[..., 2] = m[..., 2] * aspecto
    return m


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-6)


def eixos_mao(mao):
    """
    Referencial da mão a partir de (N, 21, 3):
      y = punho -> base do dedo médio (para onde a mão "aponta")
      x = base do indicador -> base do mindinho, sem a componente em y (atravessa a palma)
    Os dois são DIFERENÇAS de pontos, então espelham junto com a imagem: a orientação da mão
    esquerda espelhada é o espelho da orientação da direita (não usamos produto vetorial aqui,
    porque ele inverteria o sentido da normal da palma ao espelhar).
    """
    y = _unit(mao[:, 9] - mao[:, 0])
    xp = mao[:, 5] - mao[:, 17]
    x = _unit(xp - (xp * y).sum(-1, keepdims=True) * y)
    return x, y


def forma_canonica(mao):
    """
    (N, 21, 3) -> (N, 85): a FORMA da mão, sem posição, tamanho nem orientação.
      - 60: os 20 pontos (sem o punho) no referencial da mão (x, y, z = x × y), em tamanhos de mão
      - 15: cosseno do ângulo em cada articulação (3 por dedo): quanto o dedo está dobrado
      - 10: distâncias entre as 5 pontas dos dedos (pinça, dedos juntos ou abertos)
    Ângulos e distâncias não mudam ao espelhar; nas coordenadas, espelhar = trocar o sinal de z
    (colunas 2, 5, ..., 59), que é o que o treino do classificador faz aleatoriamente.
    Linhas com NaN (mão ausente) saem NaN.
    """
    N = len(mao)
    x, y = eixos_mao(mao)
    z = np.cross(x, y)
    base = np.stack([x, y, z], axis=-1)                       # (N, 3, 3), colunas = eixos
    tam = np.maximum(np.linalg.norm(mao[:, 9] - mao[:, 0], axis=-1), 1e-6)[:, None, None]
    can = np.einsum("nkd,nde->nke", mao - mao[:, :1], base) / tam
    angulos = []
    for d in DEDOS:
        ossos = _unit(np.diff(mao[:, d], axis=1))             # (N, 4, 3)
        angulos.append((ossos[:, :-1] * ossos[:, 1:]).sum(-1))  # (N, 3)
    pontas = mao[:, PONTAS]
    dist = np.linalg.norm(pontas[:, :, None] - pontas[:, None], axis=-1) / tam[:, :, 0, None]
    iu = np.triu_indices(5, 1)
    return np.concatenate([can[:, 1:].reshape(N, -1), np.concatenate(angulos, 1),
                           dist[:, iu[0], iu[1]]], axis=1).astype(np.float32)


N_ENTRADA_CM = 60 + 15 + 10
COLUNAS_Z = np.arange(2, 60, 3)   # coordenadas z do referencial da mão (trocam de sinal no espelho)


class ClassificadorCM(nn.Module):
    """MLP: forma canônica de uma mão -> embedding (oculto) -> 61 configurações."""

    def __init__(self, n_entrada=N_ENTRADA_CM, n_classes=N_CONFIGURACOES, oculto=256, emb=128,
                 dropout=0.2):
        super().__init__()
        self.corpo = nn.Sequential(
            nn.LayerNorm(n_entrada),
            nn.Linear(n_entrada, oculto), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(oculto, oculto), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(oculto, emb), nn.GELU())
        self.saida = nn.Sequential(nn.Dropout(dropout), nn.Linear(emb, n_classes))

    def forward(self, x):
        return self.saida(self.corpo(x))


class ReconhecedorCM:
    """
    Usa o classificador treinado para anotar as mãos de uma sequência.
    repr = "prob": as 61 probabilidades (interpretável: "qual configuração, com que certeza");
    repr = "emb":  o vetor interno de 128 valores (mais rico; mantém semelhanças entre configurações).
    """

    def __init__(self, checkpoint, repr="prob"):
        ck = torch.load(checkpoint, map_location="cpu") if isinstance(checkpoint, str) else checkpoint
        self.checkpoint = ck
        self.modelo = ClassificadorCM(**ck["config"])
        self.modelo.load_state_dict(ck["estado"])
        self.modelo.eval()
        self.repr = repr
        self.dim = ck["config"]["n_classes"] if repr == "prob" else ck["config"]["emb"]

    @torch.no_grad()
    def representar(self, mao):
        """(N, 21, 3) já métrica -> (N, dim); mão ausente (NaN) -> zeros."""
        out = np.zeros((len(mao), self.dim), np.float32)
        ok = ~np.isnan(mao.reshape(len(mao), -1)).any(axis=1)
        if ok.any():
            # Simetrização: avalia a mão E o seu espelho (z trocado no referencial da mão) e tira a
            # média. O treino com espelho aleatório só deixa o classificador APROXIMADAMENTE igual
            # para as duas mãos (88% de concordância medida); a média torna isso exato.
            x = forma_canonica(mao[ok])
            xe = x.copy()
            xe[:, COLUNAS_Z] *= -1
            h = self.modelo.corpo(torch.from_numpy(np.concatenate([x, xe])))
            r = self.modelo.saida(h).softmax(-1) if self.repr == "prob" else h
            out[ok] = ((r[:len(x)] + r[len(x):]) / 2).numpy()
        return out

    def anotar(self, seq):
        """Acrescenta seq["cm_esq"] e seq["cm_dir"] (T, dim). Precisa de seq["aspecto"]."""
        seq = dict(seq)
        for slot, chave in SLOTS:
            seq[chave] = self.representar(mao_metrica(seq[slot], seq["aspecto"][:, None]))
        return seq


# ----------------------------------------------------------------------------
# Features do modelo de sinais (por frame)
# ----------------------------------------------------------------------------
def features_cm_por_frame(seq):
    """
    Sequência limpa (aspecto corrigido, com "aspecto", "cm_esq", "cm_dir") -> (T, 44 + 2*dim).
      corpo (14): nariz, ombros, cotovelos, punhos no referencial dos ombros (igual ao comum.py)
      rosto (6):  posição do nariz e tamanho do rosto no referencial do corpo, inclinação da
                  cabeça (cos, sen da linha dos olhos), presença
      cada mão (12 + dim): presença; punho no referencial do corpo (ponto de articulação);
                  centro da mão no referencial do rosto + menor distância mão-rosto;
                  orientação (eixos x e y da mão, 3D); CONFIGURAÇÃO (dim valores)
    O movimento vem depois, da velocidade (diferença entre frames) de tudo isso.
    """
    pose, rosto = seq["pose"], seq["rosto"]
    T = len(pose)
    oe, od = pose[:, 11, :2], pose[:, 12, :2]
    centro, escala = _referencial((oe + od) / 2, np.linalg.norm(oe - od, axis=1))
    if centro is None:
        centro, escala = np.full((T, 2), 0.5, np.float32), np.full((T, 1), 0.3, np.float32)
    partes = [((pose[:, POSE_IDX, :2] - centro[:, None]) / escala[:, None]).reshape(T, -1)]

    tem_rosto = ~np.isnan(rosto[:, 0, 0])
    nariz = rosto[:, R_NARIZ, :2]
    larg = np.linalg.norm(rosto[:, R_LARG_A, :2] - rosto[:, R_LARG_B, :2], axis=1)
    olhos = rosto[:, R_OLHO_B, :2] - rosto[:, R_OLHO_A, :2]
    ang = np.arctan2(olhos[:, 1], olhos[:, 0])
    partes += [(nariz - centro) / escala, (larg / escala[:, 0])[:, None],
               np.cos(ang)[:, None], np.sin(ang)[:, None], tem_rosto[:, None].astype(np.float32)]
    c_rosto, e_rosto = _referencial(nariz, larg)
    if c_rosto is None:
        c_rosto, e_rosto = np.full((T, 2), np.nan, np.float32), np.ones((T, 1), np.float32)

    for slot, chave in SLOTS:
        mao = seq[slot]
        presente = ~np.isnan(mao[:, 0, 0])
        punho = (mao[:, 0, :2] - centro) / escala
        no_rosto = (mao[:, 9, :2] - c_rosto) / e_rosto
        dif = mao[:, :, None, :2] - rosto[:, None, :, :2]
        dist = np.linalg.norm(dif, axis=-1).reshape(T, -1)
        dist = np.where(np.isnan(dist), np.inf, dist).min(axis=1) / e_rosto[:, 0]
        dist = np.minimum(np.where(np.isfinite(dist), dist, DIST_SEM_CONTATO), DIST_SEM_CONTATO)
        x, y = eixos_mao(mao_metrica(mao, seq["aspecto"][:, None]))
        cm = seq[chave] * presente[:, None]
        partes += [presente[:, None].astype(np.float32), punho, no_rosto, dist[:, None], x, y, cm]

    return np.nan_to_num(np.concatenate(partes, axis=1), nan=0.0).astype(np.float32)
