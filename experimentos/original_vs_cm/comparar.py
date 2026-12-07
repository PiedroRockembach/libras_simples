"""
Resume os logs gerados por rodar.sh (método original x 3 variantes do CM).
Uso (de qualquer pasta):
    python experimentos/original_vs_cm/comparar.py        # 20 classes do MINDS
    python experimentos/original_vs_cm/comparar.py 65     # 20 do MINDS + 45 da EQT-UECE
    python experimentos/original_vs_cm/comparar.py 65 fixo   # rodadas com --epocas-fixas (rodar.sh 65 fixo)

Mostra, por variante: top-1/top-5 de cada pessoa nunca vista em cada rodada, a média das rodadas,
épocas/tempo e o acerto por classe (teste todo, somado nas rodadas). No vocabulário de 65, também
o acerto em grupos de sinais parecidos.
"""
import collections
import os
import re
import sys

E = os.path.dirname(os.path.abspath(__file__))
VARIANTES = ["original", "cm_prob", "cm_emb", "cm_orig"]
VOCAB = sys.argv[1] if len(sys.argv) > 1 else "20"
MODO = sys.argv[2] if len(sys.argv) > 2 else ""
if VOCAB == "65":
    PRE, RODADAS = "c65_", {"r1": "minds_12 + eqt_5", "r2": "minds_01 + eqt_1", "r3": "minds_05 + eqt_3",
                       "r4": "minds_02 + eqt_2", "r5": "minds_06 + eqt_4"}
else:
    PRE, RODADAS = "", {p: p for p in ("minds_12", "minds_01", "minds_05")}
if MODO == "fixo":
    PRE += "fixo_"
# Grupos de sinais parecidos (só os que existirem no log entram).
GRUPOS = {"números (dez/quinze/trinta)": ["dez", "quinze", "trinta"],
          "energia/luz/religar": ["energia", "luz", "religar"],
          "tempo (já/ainda/anterior/próxima)": ["já", "ainda", "anterior", "próxima"]}


def ler(path):
    if not os.path.exists(path):
        return None
    s = open(path, encoding="utf-8", errors="replace").read()
    final = s.split("Validação do checkpoint salvo:")[-1] if "checkpoint salvo" in s else ""
    grupos = {}
    for nome, a1, a5 in re.findall(r"^\s+(pessoas novas|só \S+|outros|total)\b.*?top-1\s+([\d.]+)%\s+top-5\s+([\d.]+)%",
                                   final, re.M):
        grupos[re.sub(r"^só ", "", nome)] = (float(a1), float(a5))
    tempo = re.search(r"Tempo total de treino: ([\d.]+) min \((\d+) épocas\)", s)
    conf = {}
    m = re.search(r"Acerto por classe \(teste todo\): (.*)", final)
    if m:
        for parte in m.group(1).split("; "):
            c, an = parte.rsplit("=", 1)
            a, n = an.split("/")
            conf[c] = (int(a), int(n))
    elif "Matriz de confusão" in final:                       # logs antigos (20 classes)
        linhas = [l for l in final.split("Matriz de confusão")[1].splitlines()[1:] if l.strip()]
        for i, l in enumerate(linhas):
            partes = l.split()
            nums = list(map(int, partes[-len(linhas):]))
            conf[" ".join(partes[:-len(linhas)])] = (nums[i], sum(nums))
    return {"grupos": grupos, "min": float(tempo.group(1)) if tempo else float("nan"),
            "epocas": int(tempo.group(2)) if tempo else -1, "conf": conf}


res = {(v, r): ler(f"{E}/{PRE}{v}_{r}.log") for v in VARIANTES for r in RODADAS}
feitos = [k for k, r in res.items() if r and r["grupos"]]
if not feitos:
    sys.exit("Nenhum log com resultado ainda.")

# Colunas: cada pessoa nunca vista (separada por base) + total do teste.
pessoas = sorted({g for r in res.values() if r for g in r["grupos"]} - {"pessoas novas", "outros", "total"})
bases = sorted({p.split("_")[0] for p in pessoas}) or ["pessoas novas"]


def por_base(r, b):
    """top-1/top-5 da pessoa nova da base b nesta rodada (ou o grupo único 'pessoas novas')."""
    if b == "pessoas novas":
        return r["grupos"].get("pessoas novas")
    return next((v for k, v in r["grupos"].items() if k.startswith(b + "_")), None)


print(f"Vocabulário {VOCAB}{' (épocas fixas, sem early stopping)' if MODO else ''} | top-1 / top-5 (%) da pessoa NUNCA VISTA, por base e rodada\n")
cab = f"{'variante':10s}" + "".join(f" | {n} ({RODADAS[n]})".ljust(3 + 13 * len(bases)) for n in RODADAS)
print(cab + " | média por base")
print(f"{'':10s}" + (" | " + "".join(f"{b:13s}" for b in bases)) * len(RODADAS)
      + " | " + "".join(f"{b:15s}" for b in bases))
print("-" * (len(cab) + 16 * len(bases)))
for v in VARIANTES:
    linha, acum = f"{v:10s}", collections.defaultdict(list)
    for n in RODADAS:
        r = res[(v, n)]
        linha += " | "
        for b in bases:
            x = por_base(r, b) if r else None
            if x:
                acum[b].append(x)
            linha += f"{x[0]:5.1f}/{x[1]:5.1f}  " if x else f"{'-':13s}"
    linha += " | " + "".join(
        (f"{sum(a[0] for a in acum[b]) / len(acum[b]):5.1f}/{sum(a[1] for a in acum[b]) / len(acum[b]):5.1f}    "
         if acum[b] else f"{'-':15s}") for b in bases)
    print(linha)

print("\nÉpocas até parar e minutos de treino")
for v in VARIANTES:
    print(f"{v:10s}" + "".join(f"  {n}: {res[(v, n)]['epocas']:3d} ep {res[(v, n)]['min']:5.1f} min"
                                if res[(v, n)] and res[(v, n)]["epocas"] > 0 else f"  {n}: -" for n in RODADAS))

soma = {v: collections.Counter() for v in VARIANTES}
tot = {v: collections.Counter() for v in VARIANTES}
for (v, n), r in res.items():
    for c, (a, k) in (r["conf"] if r else {}).items():
        soma[v][c] += a; tot[v][c] += k
classes = sorted(set().union(*[tot[v] for v in VARIANTES]))

if VOCAB == "65":
    print("\nGrupos de sinais parecidos (acerto no teste todo, rodadas somadas)")
    for g, membros in GRUPOS.items():
        membros = [c for c in membros if c in classes]
        print(f"  {g:36s}" + "".join(
            f"{v}: {sum(soma[v][c] for c in membros):3d}/{sum(tot[v][c] for c in membros):<3d}  "
            for v in VARIANTES))

print("\nAcerto por classe (teste todo, rodadas somadas)" + ("; só as que alguma variante errou" if len(classes) > 30 else ""))
print(f"{'classe':16s}" + "".join(f"{v:>10s}" for v in VARIANTES))
for c in classes:
    if len(classes) > 30 and all(soma[v][c] == tot[v][c] for v in VARIANTES):
        continue
    print(f"{c:16s}" + "".join(f"{soma[v][c]:>5d}/{tot[v][c]:<4d}" if tot[v][c] else f"{'-':>10s}"
                               for v in VARIANTES))
