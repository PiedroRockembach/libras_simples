"""
Gera eqt_por_pessoa.svg: top-1 na pessoa nova da EQT-UECE, original x CM prob, por pessoa.
Dados de `python experimentos/original_vs_cm/comparar.py 65` (2026-12-07).
    python relatorios/apresentacao/grafico_eqt.py
"""
import os

# (pessoa de teste, original, CM prob), em ordem crescente do original
DADOS = [("eqt_1", 68.5, 79.3), ("eqt_5", 73.1, 81.8), ("eqt_3", 78.6, 81.9),
         ("eqt_4", 83.0, 88.3), ("eqt_2", 90.6, 90.2)]
W, H, X0, X1, LO, HI = 1100, 380, 170, 1040, 60, 95
CINZA, OCRE, TINTA, SUAVE, GRADE, HASTE = "#7a808b", "#a8581a", "#14213d", "#5b6270", "#e3e5e8", "#c9ccd2"


def x(v):
    return X0 + (v - LO) / (HI - LO) * (X1 - X0)


def pct(v):
    return f"{v:.1f}".replace(".", ",")


s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
     f'font-family="Fira Sans, sans-serif">']
for t in (60, 70, 80, 90):
    s.append(f'<line x1="{x(t):.1f}" y1="40" x2="{x(t):.1f}" y2="{H - 40}" stroke="{GRADE}"/>')
    s.append(f'<text x="{x(t):.1f}" y="{H - 14}" font-size="18" fill="{SUAVE}" text-anchor="middle">{t}%</text>')
for i, (p, o, c) in enumerate(DADOS):
    y = 70 + i * 62
    s.append(f'<text x="{X0 - 24}" y="{y + 6}" font-size="22" fill="{TINTA}" text-anchor="end">{p}</text>')
    s.append(f'<line x1="{x(o):.1f}" y1="{y}" x2="{x(c):.1f}" y2="{y}" stroke="{HASTE}" stroke-width="4"/>')
    s.append(f'<circle cx="{x(o):.1f}" cy="{y}" r="9" fill="{CINZA}"/>')
    s.append(f'<circle cx="{x(c):.1f}" cy="{y}" r="9" fill="{OCRE}"/>')
    (vb, cb), (va, ca) = sorted([(o, CINZA), (c, OCRE)])
    s.append(f'<text x="{x(vb) - 16:.1f}" y="{y + 6}" font-size="19" font-weight="600" fill="{cb}" '
             f'text-anchor="end">{pct(vb)}</text>')
    s.append(f'<text x="{x(va) + 16:.1f}" y="{y + 6}" font-size="19" font-weight="600" fill="{ca}">{pct(va)}</text>')
    if i == 0:   # legenda direta na primeira linha
        s.append(f'<text x="{x(o):.1f}" y="{y - 20}" font-size="18" fill="{CINZA}" text-anchor="middle">original</text>')
        s.append(f'<text x="{x(c):.1f}" y="{y - 20}" font-size="18" font-weight="600" fill="{OCRE}" '
                 f'text-anchor="middle">CM prob</text>')
s.append("</svg>")
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "eqt_por_pessoa.svg"), "w") as f:
    f.write("\n".join(s))
