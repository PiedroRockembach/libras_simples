"""
Compara os checkpoints GRU x Transformer gerados por rodar.sh.
Uso (da raiz do projeto):  .venv/bin/python experimentos/gru_vs_transformer/comparar.py

Para cada rodada (par de pessoas na validação), avalia os dois modelos nos MESMOS vídeos e mostra:
top-1/top-5, confiança, quantos acertos passam do limiar da câmera e acerto por classe.
"""
import collections
import glob
import importlib.util
import math
import os
import re
import sys

import numpy as np
import torch

E = os.path.dirname(os.path.abspath(__file__))
RAIZ = os.path.dirname(os.path.dirname(E))
os.chdir(RAIZ)
sys.path.insert(0, RAIZ)                 # comum.py e 2_treinar.py ficam na raiz do projeto
sys.argv = [sys.argv[0]]
spec = importlib.util.spec_from_file_location("treinar", "2_treinar.py")
t = importlib.util.module_from_spec(spec)
spec.loader.exec_module(t)

classes, am = t.carregar("dados/landmarks", ["minds_libras_rgbd"],
                         t.ler_sinalizadores("dados/manifestos"))


def prever(ck_path, idx):
    ck = torch.load(ck_path, map_location="cpu")
    assert ck["classes"] == classes, "checkpoint treinado com outras classes"
    m = t.criar_modelo(ck.get("arquitetura", "gru"), ck["n_features"], len(classes))
    m.load_state_dict(ck["estado"])
    m.eval()
    if not idx:
        return np.zeros((0, len(classes)))
    x = torch.stack([torch.from_numpy(t.preparar_sequencia(*am[i][:3])) for i in idx])
    with torch.no_grad():
        return torch.softmax(m(x), 1).numpy()


def info_log(path):
    s = open(path, encoding="utf-8", errors="replace").read() if os.path.exists(path) else ""
    ep = re.search(r"Melhor perda val: ([\d.]+) \(época (\d+)\)", s)
    tempos = [float(v) for v in re.findall(r"\((\d+\.\d)s\)\n", s)[1:]]   # sem a 1ª época
    total = re.search(r"Tempo total de treino: ([\d.]+) min", s)
    return {"perda": float(ep.group(1)) if ep else float("nan"),
            "ep_melhor": int(ep.group(2)) if ep else -1,
            "s_epoca": float(np.median(tempos)) if tempos else float("nan"),
            "min": float(total.group(1)) if total else float("nan")}


linhas = []
oks = {}
por_classe = collections.defaultdict(lambda: collections.defaultdict(list))
tags = sorted({re.sub(r"^(gru|transformer)_", "", os.path.basename(p))[:-3]
               for p in glob.glob(f"{E}/*_v*.pt")})
if not tags:
    sys.exit(f"nenhum checkpoint em {E}: rode antes o rodar.sh")
for tag in tags:
    a, b = tag[1:3], tag[3:5]
    _, va = t.dividir(am, 0.2, [f"minds_{a}", f"minds_{b}"])
    pessoas = [i for i in va if am[i][6]]
    outros = [i for i in va if not am[i][6]]
    y = np.array([am[i][3] for i in pessoas])
    yo = np.array([am[i][3] for i in outros])
    for arq in ("gru", "transformer"):
        ck = f"{E}/{arq}_{tag}.pt"
        if not os.path.exists(ck):
            print(f"[falta] {ck}")
            continue
        p = prever(ck, pessoas)
        pr, conf = p.argmax(1), p.max(1)
        ok = pr == y
        top5 = (np.argsort(-p, 1)[:, :5] == y[:, None]).any(1)
        po = prever(ck, outros)
        for i, c in enumerate(y):
            por_classe[classes[c]][arq].append(bool(ok[i]))
        oks[(tag, arq)] = ok
        linhas.append({"rodada": f"{a}+{b}", "arq": arq, "top1": ok.mean(), "top5": top5.mean(),
                       "conf_ok": conf[ok].mean() if ok.any() else 0.0,
                       "conf_erro": conf[~ok].mean() if (~ok).any() else 0.0,
                       "aceitos07": (ok & (conf >= 0.7)).mean(),
                       "aceitos05": (ok & (conf >= 0.5)).mean(),
                       # erro com confiança acima do limiar = a câmera mostraria o sinal errado
                       "falsos07": (~ok & (conf >= 0.7)).mean(),
                       "falsos05": (~ok & (conf >= 0.5)).mean(),
                       "outros": f"{int((po.argmax(1) == yo).sum())}/{len(yo)}",
                       **info_log(ck[:-3] + ".log")})

print(f"\n{'rodada':7s} {'modelo':12s} {'top-1':>6s} {'top-5':>6s} {'conf✓':>6s} {'conf✗':>6s} "
      f"{'ok≥.7':>6s} {'ok≥.5':>6s} {'Incl.':>6s} {'perda':>6s} {'ép.':>4s} {'s/ép':>5s} {'min':>5s}")
for l in linhas:
    print(f"{l['rodada']:7s} {l['arq']:12s} {l['top1']:6.1%} {l['top5']:6.1%} {l['conf_ok']:6.2f} "
          f"{l['conf_erro']:6.2f} {l['aceitos07']:6.1%} {l['aceitos05']:6.1%} {l['outros']:>6s} "
          f"{l['perda']:6.3f} {l['ep_melhor']:4d} {l['s_epoca']:5.1f} {l['min']:5.1f}")

print("\nMédia das rodadas (± desvio):")
for arq in ("gru", "transformer"):
    ls = [l for l in linhas if l["arq"] == arq]
    if ls:
        def f(k):
            v = [l[k] for l in ls]
            return f"{np.mean(v):.1%} ± {np.std(v):.1%}"
        print(f"  {arq:12s} top-1 {f('top1')} | top-5 {f('top5')} | aceitos≥0.7 {f('aceitos07')} "
              f"| aceitos≥0.5 {f('aceitos05')} ({len(ls)} rodadas)")
        print(f"  {'':12s} falsos aceitos≥0.7 {f('falsos07')} | falsos aceitos≥0.5 {f('falsos05')}")
dif = [l2["top1"] - l1["top1"] for l1 in linhas for l2 in linhas
       if l1["rodada"] == l2["rodada"] and l1["arq"] == "gru" and l2["arq"] == "transformer"]
if dif:
    print(f"  Transformer − GRU (top-1, pareado por rodada): {[f'{d:+.1%}' for d in dif]}")

# Teste de McNemar exato: só os vídeos em que os modelos DISCORDAM informam qual é melhor.
# Sob a hipótese de empate, cada discordância é cara ou coroa (binomial com p = 0,5).
so_gru = sum(int((oks[(t_, "gru")] & ~oks[(t_, "transformer")]).sum()) for t_ in tags
             if (t_, "gru") in oks and (t_, "transformer") in oks)
so_tr = sum(int((~oks[(t_, "gru")] & oks[(t_, "transformer")]).sum()) for t_ in tags
            if (t_, "gru") in oks and (t_, "transformer") in oks)
n = so_gru + so_tr
if n:
    k = min(so_gru, so_tr)
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)
    print(f"  Vídeos que só o GRU acerta: {so_gru} | só o Transformer: {so_tr} | "
          f"McNemar exato p = {p:.2f}")

print("\nAcerto por classe (somando as rodadas; ordenado pela vantagem do GRU):")
print(f"  {'classe':12s} {'GRU':>9s} {'Transf.':>9s}")
for c in sorted(por_classe, key=lambda c: np.mean(por_classe[c]["gru"] or [0])
                - np.mean(por_classe[c]["transformer"] or [0])):
    g, tr = por_classe[c]["gru"], por_classe[c]["transformer"]
    print(f"  {c:12s} {sum(g):4d}/{len(g):<4d} {sum(tr):4d}/{len(tr):<4d}")
