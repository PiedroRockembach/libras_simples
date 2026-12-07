"""
Método CM, passo 2 — treina o classificador das 61 configurações de mão (LIBRAS-HC-RGBDS-2011).

Cada FRAME com a mão detectada é um exemplo (a configuração é estática; o que muda ao longo do
vídeo é a orientação, que o referencial da mão remove). A divisão é por PESSOA: as de
--pessoas-teste nunca entram no treino, então o número medido é "configuração de alguém novo".
Para o modelo final (o que o passo 3 usa), treine com todas: --pessoas-teste (vazio).

Augmentation, a cada época:
  - ruído nos pontos (tremor do detector) e escala aleatória da profundidade (o z do MediaPipe é
    a coordenada menos confiável);
  - espelho (troca o sinal de z no referencial da mão) em metade dos exemplos: a mesma
    configuração feita com a outra mão.

Uso:
  python cm_2_treinar_configuracoes.py                       # mede com a pessoa 6 fora
  python cm_2_treinar_configuracoes.py --pessoas-teste       # modelo final, todas as pessoas
"""
import argparse
import collections
import glob
import os
import time

import numpy as np
import torch
import torch.nn as nn

from progresso import Progresso
from configuracoes import (COLUNAS_Z, N_CONFIGURACOES, ClassificadorCM, forma_canonica,
                           mao_metrica, nome_configuracao)


def carregar(pasta, margem):
    """
    Devolve maos (N, 21, 3) métricas, rótulo (N,), pessoa (N,), id do vídeo (N,).
    margem: fração inicial/final dos frames COM MÃO que é descartada (a mão subindo para a
    posição e descendo no fim ainda não está na configuração).
    """
    maos, rot, pes, vid = [], [], [], []
    arquivos = sorted(glob.glob(os.path.join(pasta, "*.npz")))
    if not arquivos:
        raise SystemExit(f"nada em {pasta}: rode o cm_1_extrair_hc.py")
    for v, f in enumerate(arquivos):
        d = np.load(f)
        m = d["mao"].copy()
        r = float(d["largura"]) / float(d["altura"])
        m[..., 0] *= r                                   # mesmo que comum.corrigir_aspecto
        m = mao_metrica(m, r)                            # e o z na mesma escala
        idx = np.where(~np.isnan(m[:, 0, 0]))[0]
        if len(idx) < 5:
            continue
        a, b = int(len(idx) * margem), int(np.ceil(len(idx) * (1 - margem)))
        idx = idx[a:b]
        maos.append(m[idx]); rot += [int(d["config"])] * len(idx)
        pes += [int(d["pessoa"])] * len(idx); vid += [v] * len(idx)
    return np.concatenate(maos), np.array(rot), np.array(pes), np.array(vid)


def aumentar(maos, rng):
    m = maos.copy()
    tam = np.linalg.norm(m[:, 9] - m[:, 0], axis=-1)[:, None, None]
    m += rng.normal(0, 0.03, m.shape).astype(np.float32) * tam          # ~3% do tamanho da mão
    m[..., 2] *= rng.uniform(0.7, 1.3, (len(m), 1)).astype(np.float32)
    x = forma_canonica(m)
    esp = rng.random(len(m)) < 0.5
    x[np.ix_(esp, COLUNAS_Z)] *= -1
    return x


@torch.no_grad()
def prever(modelo, x, device):
    modelo.eval()
    return torch.cat([modelo(torch.from_numpy(x[i:i + 8192]).to(device)).softmax(-1).cpu()
                      for i in range(0, len(x), 8192)]).numpy()


def relatorio(prob, y, vid):
    """Acurácia por frame (top-1/top-3) e por vídeo (média das probabilidades dos frames)."""
    top = np.argsort(-prob, axis=1)[:, :3]
    f1, f3 = (top[:, 0] == y).mean(), (top == y[:, None]).any(1).mean()
    vids = np.unique(vid)
    pv = np.stack([prob[vid == v].mean(0) for v in vids])
    yv = np.array([y[vid == v][0] for v in vids])
    v1 = (pv.argmax(1) == yv).mean()
    return f1, f3, v1, pv, yv


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--landmarks", default="dados/landmarks_hc")
    ap.add_argument("--saida", default="modelo_configuracoes.pt")
    ap.add_argument("--pessoas-teste", nargs="*", type=int, default=[6])
    ap.add_argument("--margem", type=float, default=0.1)
    ap.add_argument("--epocas", type=int, default=60)
    ap.add_argument("--lote", type=int, default=512)
    ap.add_argument("--dispositivo", default="auto")
    args = ap.parse_args()
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    device = torch.device("cuda" if args.dispositivo == "auto" and torch.cuda.is_available()
                          else "cpu" if args.dispositivo == "auto" else args.dispositivo)

    maos, y, pessoa, vid = carregar(args.landmarks, args.margem)
    teste = np.isin(pessoa, args.pessoas_teste)
    tr = ~teste
    print(f"{len(y)} frames de {len(np.unique(vid))} vídeos | treino: {tr.sum()} frames "
          f"(pessoas {sorted(int(p) for p in set(pessoa[tr]))}) | teste: {teste.sum()} (pessoas {sorted(int(p) for p in set(pessoa[teste]))})")
    x_teste = forma_canonica(maos[teste]) if teste.any() else None

    # Peso por exemplo = 1 / frames da classe: classes com vídeos mais longos não dominam.
    cont = np.bincount(y[tr], minlength=N_CONFIGURACOES)
    pesos = torch.tensor(cont.sum() / np.maximum(cont, 1) / N_CONFIGURACOES, dtype=torch.float32)

    modelo = ClassificadorCM().to(device)
    otim = torch.optim.AdamW(modelo.parameters(), lr=2e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(otim, T_max=args.epocas)
    perda_fn = nn.CrossEntropyLoss(weight=pesos.to(device), label_smoothing=0.1)
    yt = torch.from_numpy(y[tr])
    t0 = time.time()
    prog = Progresso(f"configurações {os.path.splitext(os.path.basename(args.saida))[0]}", args.epocas)
    for ep in range(1, args.epocas + 1):
        modelo.train()
        x = torch.from_numpy(aumentar(maos[tr], rng))
        ordem = torch.randperm(len(x))
        tot = 0.0
        for i in range(0, len(x), args.lote):
            j = ordem[i:i + args.lote]
            logits = modelo(x[j].to(device))
            perda = perda_fn(logits, yt[j].to(device))
            otim.zero_grad(); perda.backward(); otim.step()
            tot += perda.item() * len(j)
        sched.step()
        metricas = {"perda": tot / len(x)}
        if x_teste is not None:
            f1, f3, v1, _, _ = relatorio(prever(modelo, x_teste, device), y[teste], vid[teste])
            metricas.update({"teste: frame top-1": f1, "frame top-3": f3, "vídeo top-1": v1})
        prog.epoca(ep, metricas)
    prog.fim()

    estado = {k: v.detach().cpu() for k, v in modelo.state_dict().items()}
    torch.save({"estado": estado, "config": dict(n_entrada=x.shape[1], n_classes=N_CONFIGURACOES,
                                                 oculto=256, emb=128),
                "pessoas_treino": sorted(int(p) for p in set(pessoa[tr])), "margem": args.margem},
               args.saida)
    print(f"\nSalvo em {args.saida} (treinado com as pessoas {sorted(int(p) for p in set(pessoa[tr]))})")

    if x_teste is not None:
        prob = prever(modelo, x_teste, device)
        f1, f3, v1, pv, yv = relatorio(prob, y[teste], vid[teste])
        print(f"\nTeste (pessoas {args.pessoas_teste}, nunca vistas): frame top-1 {f1:.1%}, "
              f"top-3 {f3:.1%} | vídeo top-1 {v1:.1%} ({len(yv)} vídeos)")
        pred = prob.argmax(1)
        por_classe = [(np.mean(pred[y[teste] == c] == c), c) for c in range(N_CONFIGURACOES)
                      if (y[teste] == c).any()]
        print("Piores configurações (acerto por frame):",
              ", ".join(f"{nome_configuracao(c)} {a:.0%}" for a, c in sorted(por_classe)[:10]))
        pares = collections.Counter((nome_configuracao(a), nome_configuracao(b))
                                    for a, b in zip(y[teste], pred) if a != b)
        print("Mais confundidas (frames):",
              ", ".join(f"{a}->{b} {n}" for (a, b), n in pares.most_common(10)))


if __name__ == "__main__":
    main()
