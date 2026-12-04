"""
Método CM, passo 4 — reconhecimento em tempo real com o modelo de CONFIGURAÇÕES DE MÃO.

Uso:  python cm_4_tempo_real.py --modelo modelo_sinais_cm.pt [--camera 0 | --camera video.mp4]
Teclas: q = sair, c = limpar a frase

Mesma lógica do 3_tempo_real.py (janela deslizante + suavização das predições); muda só o
pré-processamento da janela, que é EXATAMENTE o do treino (cm_3_treinar_sinais.preparar):
    limpar -> aspecto -> configurações de mão (ReconhecedorCM.anotar) -> features -> 32 passos
O classificador de configurações vem DENTRO do modelo de sinais (salvo pelo cm_3), então os dois
estão sempre emparelhados: não dá para usar um classificador diferente do usado no treino.

Na tela, ao lado de cada mão: a configuração que o classificador vê naquele frame (número da
Figura 1.1 da dissertação do LIBRAS-HC; ver dados/brutos/LIBRAS-HC-RGBDS-2011/
configuracoes_de_mao_fig1.1.png). Ajuda a entender o que o modelo de sinais está recebendo.
"""
import argparse
import importlib.util
import os
import time
from collections import deque

import cv2
import numpy as np
import torch

from cm_3_treinar_sinais import preparar
from comum import ExtratorLandmarks, ModeloSinais, empilhar, limpar
from configuracoes import SLOTS, ReconhecedorCM, mao_metrica, nome_configuracao

# Funções de desenho do 3_tempo_real.py (não importável pelo nome: começa com dígito).
_spec = importlib.util.spec_from_file_location(
    "tempo_real_base", os.path.join(os.path.dirname(os.path.abspath(__file__)), "3_tempo_real.py"))
base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(base)

CORES = {"mao_esq": (0, 200, 255), "mao_dir": (255, 120, 0)}


def escrever(img, texto, pos, escala=0.6, cor=(255, 255, 255)):
    cv2.putText(img, texto, pos, cv2.FONT_HERSHEY_SIMPLEX, escala, (0, 0, 0), 4)
    cv2.putText(img, texto, pos, cv2.FONT_HERSHEY_SIMPLEX, escala, cor, 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--modelo", default="modelo_sinais_cm.pt")
    ap.add_argument("--camera", default="0", help="índice da webcam ou caminho de um vídeo")
    ap.add_argument("--limiar", type=float, default=0.7, help="confiança mínima para aceitar um sinal")
    ap.add_argument("--estabilidade", type=int, default=4, help="predições seguidas iguais exigidas")
    ap.add_argument("--sem-janela", action="store_true",
                    help="não abre janela; imprime as predições (teste com vídeo, sem monitor)")
    args = ap.parse_args()

    ck = torch.load(args.modelo, map_location="cpu")
    if ck.get("metodo") != "cm":
        raise SystemExit(f"[erro] {args.modelo} não é um modelo do método CM (cm_3_treinar_sinais.py). "
                         f"Para o modelo original use o 3_tempo_real.py.")
    classes = ck["classes"]
    modelo = ModeloSinais(ck["n_features"], len(classes))
    modelo.load_state_dict(ck["estado"])
    modelo.eval()
    janela_s = ck["duracao_janela_s"]
    rec = ReconhecedorCM(ck["configuracoes"], ck["cm_repr"])          # o mesmo do treino
    rec_tela = rec if ck["cm_repr"] == "prob" else ReconhecedorCM(ck["configuracoes"], "prob")
    print(f"{len(classes)} sinais | configurações como '{ck['cm_repr']}'"
          + (" + features originais" if ck["com_originais"] else "") + f" | janela {janela_s:.2f}s")

    fonte = int(args.camera) if args.camera.isdigit() else args.camera
    cap = cv2.VideoCapture(fonte)
    eh_video = not isinstance(fonte, int)
    fps_video = cap.get(cv2.CAP_PROP_FPS) or 30.0
    ext = ExtratorLandmarks()
    buffer = deque()
    historico = deque(maxlen=args.estabilidade)
    frase, ultimo_aceito, t0, n_frame = [], None, time.time(), 0
    texto_atual = ""

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        # Num vídeo, o tempo é o do vídeo (senão a janela dependeria da velocidade da máquina).
        agora = n_frame / fps_video if eh_video else time.time() - t0
        h, w = frame.shape[:2]
        atual = ext.processar(frame, agora * 1000)        # frame SEM espelhar, como no treino
        buffer.append((agora, atual))
        while buffer and agora - buffer[0][0] > janela_s:
            buffer.popleft()

        n_frame += 1
        tem_mao = sum(not np.isnan(f["mao_esq"][0, 0]) or not np.isnan(f["mao_dir"][0, 0])
                      for _, f in buffer)
        if n_frame % 2 == 0 and len(buffer) >= 8 and tem_mao > 0.6 * len(buffer):
            # O MESMO pré-processamento do treino: limpar, aspecto, configurações, features.
            seq = limpar(empilhar([f for _, f in buffer]), w, h)
            seq["aspecto"] = np.full(len(seq["pose"]), w / h, np.float32)
            seq = rec.anotar(seq)
            x = torch.from_numpy(preparar(seq, ck["com_originais"]))[None]
            if x.shape[2] != ck["n_features"]:
                raise SystemExit(f"[erro] o modelo espera {ck['n_features']} features e o "
                                 f"pré-processamento atual gera {x.shape[2]}. Re-treine com o cm_3.")
            with torch.no_grad():
                prob = torch.softmax(modelo(x), dim=1)[0].numpy()
            k = int(prob.argmax())
            historico.append(k)
            texto_atual = f"{classes[k]} {prob[k]:.0%}"
            estavel = len(historico) == historico.maxlen and len(set(historico)) == 1
            if estavel and prob[k] >= args.limiar:
                nome = classes[k]
                if not nome.startswith("_") and nome != ultimo_aceito:
                    frase.append(nome)
                    if args.sem_janela:
                        print(f"[{agora:6.2f}s] aceito: {nome} ({prob[k]:.0%})")
                    buffer.clear()
                    historico.clear()
                ultimo_aceito = nome
        elif tem_mao == 0:
            ultimo_aceito = None

        if args.sem_janela:
            continue
        # Configuração de cada mão NESTE frame (só para exibir).
        rotulos = {}
        for slot, _ in SLOTS:
            if not np.isnan(atual[slot][0, 0]):
                m = atual[slot].copy()[None]
                m[..., 0] *= w / h
                p = rec_tela.representar(mao_metrica(m, w / h))[0]
                rotulos[slot] = (f"{nome_configuracao(int(p.argmax()))} {p.max():.0%}",
                                 atual[slot][:, 0].max(), atual[slot][:, 1].min())
        tela = frame.copy()
        for slot, cor in CORES.items():
            base.desenhar_mao(tela, atual[slot], cor)
        base.desenhar_rosto(tela, atual["rosto"])
        tela = cv2.flip(tela, 1)
        for slot, (texto, x_max, y_min) in rotulos.items():
            # acima da mão; na imagem espelhada, a borda esquerda da mão é 1 - (maior x)
            escrever(tela, texto, (max(int((1 - x_max) * w), 0), max(int(y_min * h) - 10, 90)), 0.6,
                     CORES[slot])
        cv2.rectangle(tela, (0, 0), (w, 70), (0, 0, 0), -1)
        cv2.putText(tela, texto_atual, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
        cv2.putText(tela, " ".join(frase[-6:]), (10, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    (255, 255, 255), 2)
        cv2.imshow("Libras (configurações de mão)", tela)
        tecla = cv2.waitKey(1) & 0xFF
        if tecla == ord("q"):
            break
        if tecla == ord("c"):
            frase.clear()

    if args.sem_janela:
        print(f"Frase final: {' '.join(frase)} | última predição: {texto_atual}")
    cap.release()
    ext.fechar()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
