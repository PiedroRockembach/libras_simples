"""
Método CM, passo 3 — treina o modelo de sinais sobre CONFIGURAÇÕES DE MÃO (ver configuracoes.py).

Mesmo cache de landmarks (dados/landmarks), mesma divisão treino/teste, mesmo balanceamento e o
mesmo modelo temporal do 2_treinar.py (reaproveitados de lá, sem alteração); muda o que o modelo vê
em cada frame:
    posição do rosto + posição, orientação e CONFIGURAÇÃO de cada mão (+ corpo, para contexto)
em vez dos 21 pontos crus de cada mão. A configuração vem do classificador do passo 2
(modelo_configuracoes.pt), aplicado UMA vez em cada frame de cada vídeo ao carregar.

Comparação justa com o método original: rode os dois com os mesmos argumentos e compare o
"pessoas novas" do relatório final. --com-originais acrescenta as features do método original
(as 344 por frame do comum.py), para medir se as configurações AJUDAM além delas.

Uso:
  python cm_3_treinar_sinais.py                         # configurações como 61 probabilidades
  python cm_3_treinar_sinais.py --cm-repr emb           # vetor interno (128) do classificador
  python cm_3_treinar_sinais.py --com-originais         # configurações + features originais
"""
import argparse
import collections
import importlib.util
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from comum import (CLASSES_ATIVAS, PONTOS, VERSAO_CACHE, ModeloSinais, adicionar_velocidade,
                   carregar_npz, fatiar, features_por_frame, ler_classes_ativas, limpar,
                   reamostrar, recortar_parado, recortar_sem_maos)
from configuracoes import ReconhecedorCM, features_cm_por_frame
from progresso import Progresso

# O 2_treinar.py não é importável pelo nome (começa com dígito): carregamos o arquivo como módulo
# para REUSAR divisão, espelhamento, balanceamento e relatório exatamente como estão.
_spec = importlib.util.spec_from_file_location(
    "treinar_base", os.path.join(os.path.dirname(os.path.abspath(__file__)), "2_treinar.py"))
base = importlib.util.module_from_spec(_spec)
sys.modules["treinar_base"] = base
_spec.loader.exec_module(base)


# ----------------------------------------------------------------------------
# Carregamento: igual ao base.carregar + "aspecto" + configurações de mão por frame
# ----------------------------------------------------------------------------
def carregar(pasta, reconhecedor, excluir_fontes=(), sinalizadores=None, ativas=None):
    sinalizadores = sinalizadores or {}
    brutas, antigos = [], 0
    t0 = time.time()
    for classe in sorted(c for c in os.listdir(pasta) if os.path.isdir(os.path.join(pasta, c))
                         and (ativas is None or c in ativas)):
        for nome in sorted(os.listdir(os.path.join(pasta, classe))):
            if not nome.endswith(".npz") or nome.split(base.SEP, 1)[0] in excluir_fontes:
                continue
            seq, meta = carregar_npz(os.path.join(pasta, classe, nome))
            antigos += meta["versao"] < VERSAO_CACHE
            seq = limpar(seq, meta["largura"], meta["altura"])
            seq["aspecto"] = np.full(len(seq["pose"]), meta["largura"] / meta["altura"], np.float32)
            seq = recortar_parado(recortar_sem_maos(seq))
            seq = reconhecedor.anotar(seq)
            if len(brutas) % 250 == 249:
                print(f"  carregando: {len(brutas) + 1} vídeos ({time.time() - t0:.0f}s, classe '{classe}')", flush=True)
            brutas.append((seq, classe, len(seq["pose"]) / meta["fps"],
                           f"{classe}/{nome}", sinalizadores.get(os.path.splitext(nome)[0])))
    if antigos:
        print(f"[aviso] {antigos} vídeos com cache antigo (sem rosto). Rode o 1_extrair.py.")
    classes = sorted({a[1] for a in brutas})
    idx = {c: i for i, c in enumerate(classes)}
    return classes, [(a[0], idx[a[1]], *a[2:]) for a in brutas]


# ----------------------------------------------------------------------------
# Augmentation: a do 2_treinar.py, com as configurações acompanhando as mãos
# ----------------------------------------------------------------------------
def aumentar(seq, rng):
    """
    Igual ao base.aumentar, com uma diferença: ao espelhar, as mãos trocam de slot, então as
    configurações (cm_esq/cm_dir) trocam junto. Rotação e esticamento não mudam a configuração
    (ela é calculada no referencial da mão); a orientação é recalculada dos pontos já girados.
    Mão apagada num frame: features_cm_por_frame zera a configuração pela flag de presença.
    """
    if rng.random() < 0.5:
        seq = base.espelhar(seq)
        seq["cm_esq"], seq["cm_dir"] = seq["cm_dir"], seq["cm_esq"]
    T = len(seq["pose"])
    if T > 8:
        n = max(int(T * rng.uniform(0.75, 1.0)), 4)
        a = rng.randint(0, T - n)
        seq = fatiar(seq, a, a + n)
    ang = np.deg2rad(rng.uniform(-12, 12))
    R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]], np.float32)
    S = np.diag([rng.uniform(0.9, 1.1), rng.uniform(0.9, 1.1)]).astype(np.float32)
    M = R @ S
    centro = np.nanmean(seq["pose"][:, [11, 12], :2], axis=(0, 1))
    if np.isnan(centro).any():
        centro = np.array([0.5, 0.5], np.float32)
    seq = dict(seq)
    for k in PONTOS:
        arr = seq[k].copy()
        arr[..., :2] = (arr[..., :2] - centro) @ M.T + centro
        arr[..., :2] += np.random.normal(0, base.RUIDO[k], arr[..., :2].shape)
        seq[k] = arr
    for k in ("mao_esq", "mao_dir"):
        for t in range(len(seq[k])):
            if rng.random() < 0.05:
                seq[k][t] = np.nan
    for t in range(len(seq["rosto"])):
        if rng.random() < 0.03:
            seq["rosto"][t] = np.nan
    return seq


def preparar(seq, com_originais):
    """Features por frame -> 32 passos -> + velocidade (o movimento), como no método original."""
    f = features_cm_por_frame(seq)
    if com_originais:
        f = np.concatenate([f, features_por_frame(seq)], axis=1)
    return adicionar_velocidade(reamostrar(f))


class DatasetCM(base.DatasetSinais):
    """Mesmo balanceamento por classe do DatasetSinais; só troca augmentation e features."""

    def __init__(self, amostras, indices, aumentar_dados, repeticoes=1, seed=0, com_originais=False):
        super().__init__(amostras, indices, aumentar_dados, repeticoes, seed)
        self.com_originais = com_originais

    def __getitem__(self, k):
        videos, j = self.itens[k]
        i = videos[j % len(videos)] if len(videos) <= self.alvo else self.rng.choice(videos)
        seq, rotulo = self.amostras[i][:2]
        if self.aug:
            seq = aumentar(seq, self.rng)
        return torch.from_numpy(preparar(seq, self.com_originais)), rotulo


# ----------------------------------------------------------------------------
# Treino (mesmo laço do 2_treinar.py)
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--landmarks", default="dados/landmarks")
    ap.add_argument("--configuracoes", default="modelo_configuracoes.pt",
                    help="classificador do cm_2_treinar_configuracoes.py")
    ap.add_argument("--cm-repr", choices=["prob", "emb"], default="prob",
                    help="prob = 61 probabilidades; emb = vetor interno de 128 do classificador")
    ap.add_argument("--com-originais", action="store_true",
                    help="acrescenta as features do método original (comum.features_por_frame)")
    ap.add_argument("--saida", default="modelo_sinais_cm.pt")
    ap.add_argument("--epocas", type=int, default=150)
    ap.add_argument("--frac-val", type=float, default=0.2)
    ap.add_argument("--repeticoes", type=int, default=32)
    ap.add_argument("--manifestos", default="dados/manifestos")
    ap.add_argument("--val-sinalizadores", nargs="*", default=["minds_12"])
    ap.add_argument("--excluir-fontes", nargs="*", default=["minds_libras_rgbd"])
    ap.add_argument("--paciencia", type=int, default=30)
    ap.add_argument("--lote", type=int, default=32)
    ap.add_argument("--workers", type=int, default=min(8, max(0, (os.cpu_count() or 1) - 1)))
    ap.add_argument("--dispositivo", default="auto")
    ap.add_argument("--classes", default=CLASSES_ATIVAS)
    ap.add_argument("--videos-por-classe", type=int, default=50)
    ap.add_argument("--epocas-fixas", action="store_true",
                    help="treina todas as --epocas e salva o ÚLTIMO modelo (o teste não escolhe "
                         "o checkpoint; igual ao 2_treinar.py)")
    args = ap.parse_args()
    torch.manual_seed(0); np.random.seed(0); random.seed(0)
    device = torch.device("cuda" if args.dispositivo == "auto" and torch.cuda.is_available()
                          else "cpu" if args.dispositivo == "auto" else args.dispositivo)
    print(f"Dispositivo: {device} | workers: {args.workers}")

    rec = ReconhecedorCM(args.configuracoes, args.cm_repr)
    ativas = ler_classes_ativas(args.classes)
    t0 = time.time()
    classes, amostras = carregar(args.landmarks, rec, args.excluir_fontes,
                                 base.ler_sinalizadores(args.manifestos), ativas)
    print(f"{len(classes)} classes, {len(amostras)} vídeos (carregados e anotados com as "
          f"configurações em {time.time() - t0:.0f}s)")
    if args.videos_por_classe > 0:
        treino, val = base.dividir_fixo(amostras, args.videos_por_classe, args.val_sinalizadores)
    else:
        treino, val = base.dividir(amostras, args.frac_val, args.val_sinalizadores)
    grupos = base.grupos_teste(amostras, val, args.val_sinalizadores)
    nova = next(iter(grupos.values()))
    print(f"Treino: {len(treino)} vídeos | teste: {len(val)} ({nova.sum()} de pessoas novas)")

    # Quantas configurações diferentes aparecem por vídeo? Ajuda a ler o que o modelo recebe.
    if args.cm_repr == "prob":
        exemplo = collections.Counter()
        for seq, *_ in amostras[:200]:
            for ch, sl in (("cm_dir", "mao_dir"), ("cm_esq", "mao_esq")):
                ok = ~np.isnan(seq[sl][:, 0, 0])
                exemplo.update((seq[ch][ok].argmax(1) + 1).tolist())
        print("Configurações mais frequentes (200 vídeos, frames com mão):",
              ", ".join(f"CM {c} {n}" for c, n in exemplo.most_common(8)))

    extra = dict(num_workers=args.workers, persistent_workers=args.workers > 0,
                 pin_memory=device.type == "cuda",
                 worker_init_fn=base.semear_worker if args.workers > 0 else None)
    dl_treino = DataLoader(DatasetCM(amostras, treino, True, args.repeticoes,
                                     com_originais=args.com_originais),
                           batch_size=args.lote, shuffle=True, **extra)
    dl_val = DataLoader(DatasetCM(amostras, val, False, com_originais=args.com_originais),
                        batch_size=256, **{**extra, "num_workers": min(args.workers, 2)}) if val else None
    n_features = dl_treino.dataset[0][0].shape[1]
    print(f"{n_features} features por passo de tempo | {len(dl_treino.dataset)} amostras por época")

    modelo = ModeloSinais(n_features, len(classes)).to(device)
    otim = torch.optim.AdamW(modelo.parameters(), lr=1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(otim, T_max=args.epocas)
    perda_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    melhor, ep_melhor, sem_melhora = float("inf"), 0, 0
    duracao_janela = float(np.median([a[2] for a in amostras]))
    t_inicio = time.time()
    prog = Progresso(f"treino {os.path.splitext(os.path.basename(args.saida))[0]}",
                     args.epocas, None if args.epocas_fixas else args.paciencia)
    for ep in range(1, args.epocas + 1):
        modelo.train()
        tot, certos, n = 0.0, 0, 0
        for x, y in dl_treino:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            logits = modelo(x)
            perda = perda_fn(logits, y)
            otim.zero_grad(); perda.backward(); otim.step()
            tot += perda.item() * len(y); n += len(y)
            certos += (logits.argmax(1) == y).sum().item()
        sched.step()
        if dl_val:
            perda_val, top, yv = base.avaliar(modelo, dl_val, perda_fn, device)
            a1, a5 = base.acertos(top, yv)
        else:
            perda_val = tot / n
        melhorou = perda_val < melhor
        prog.epoca(ep, {"perda": tot / n, "acc treino": certos / n,
                        **({"teste: perda": perda_val, "top-1": a1, "top-5": a5} if dl_val else {})},
                   melhorou, 0 if melhorou else sem_melhora + 1)
        if melhorou:
            melhor, ep_melhor, sem_melhora = perda_val, ep, 0
        else:
            sem_melhora += 1
        if (melhorou and not args.epocas_fixas) or (args.epocas_fixas and ep == args.epocas):
            estado = {k: v.detach().cpu() for k, v in modelo.state_dict().items()}
            torch.save({"estado": estado, "classes": classes, "n_features": n_features,
                        "duracao_janela_s": duracao_janela, "metodo": "cm",
                        "cm_repr": args.cm_repr, "com_originais": args.com_originais,
                        "configuracoes": rec.checkpoint}, args.saida)
        if not args.epocas_fixas and sem_melhora >= args.paciencia:
            print(f"Parando: {args.paciencia} épocas sem melhora (early stopping).")
            break

    prog.fim()
    print(f"\nTempo total de treino: {(time.time() - t_inicio) / 60:.1f} min ({ep} épocas)")
    if args.epocas_fixas:
        print(f"Último modelo (época {ep}) -> {args.saida} | menor perda "
              f"{'teste' if dl_val else 'treino'}: {melhor:.3f} na época {ep_melhor} (só informativo)")
    else:
        print(f"Melhor perda {'val' if dl_val else 'treino'}: {melhor:.3f} (época {ep_melhor}) -> {args.saida}")
    if dl_val:
        ck = torch.load(args.saida, map_location=device)
        modelo.load_state_dict(ck["estado"])
        _, top, yv = base.avaliar(modelo, dl_val, perda_fn, device)
        print("\nValidação do checkpoint salvo:")
        base.relatorio_final(top, yv, grupos, classes)


if __name__ == "__main__":
    main()
