"""
Gera o PDF da apresentação a partir de slides.md (Markdown, slides separados por uma linha "---").

    uv run --no-project --with markdown python relatorios/apresentacao/gerar_pdf.py

O slides.md também abre no Marp (extensão "Marp for VS Code") para pré-visualizar, mas o PDF oficial
sai daqui, com o visual de estilo.css. Recursos aceitos em cada slide:
  - Markdown comum (títulos, listas, tabelas, imagens, blocos de código);
  - <!-- _class: nome --> no slide aplica a classe CSS "nome" (ex.: titulo);
  - <div class="cols" markdown="1"> ... </div> para colunas (cada filho <div markdown="1"> é uma).
Precisa do Google Chrome ou Chromium (impressão em PDF sem janela).
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile

import markdown

PASTA = os.path.dirname(os.path.abspath(__file__))
ENTRADA = os.path.join(PASTA, "slides.md")
SAIDA = os.path.join(PASTA, "..", "2026-12-07_apresentacao_orientador.pdf")


def slides(texto):
    if texto.startswith("---\n"):                       # front matter do Marp
        texto = texto.split("\n---\n", 1)[1]
    return [s.strip() for s in re.split(r"\n---\n", texto) if s.strip()]


def main():
    texto = open(ENTRADA, encoding="utf-8").read()
    secoes = []
    for i, s in enumerate(slides(texto), 1):
        m = re.search(r"<!--\s*_class:\s*([\w -]+?)\s*-->", s)
        classe = m.group(1) if m else ""
        corpo = markdown.markdown(s, extensions=["tables", "fenced_code", "md_in_html"])
        secoes.append(f'<section class="{classe}"><div class="conteudo">{corpo}</div>'
                      f'<footer>{i}</footer></section>')
    css = open(os.path.join(PASTA, "estilo.css"), encoding="utf-8").read()
    html = (f'<!DOCTYPE html><html lang="pt-BR"><head><meta charset="utf-8">'
            f'<base href="file://{PASTA}/"><style>{css}</style></head><body>'
            + "".join(secoes) + "</body></html>")
    chrome = next((c for c in ("google-chrome-stable", "google-chrome", "chromium", "chromium-browser")
                   if shutil.which(c)), None)
    if not chrome:
        sys.exit("Chrome/Chromium não encontrado.")
    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, encoding="utf-8") as f:
        f.write(html)
    try:
        subprocess.run([chrome, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                        "--allow-file-access-from-files", f"--print-to-pdf={os.path.abspath(SAIDA)}",
                        f"file://{f.name}"], check=True, capture_output=True)
    finally:
        os.unlink(f.name)
    print(f"{len(secoes)} slides -> {os.path.abspath(SAIDA)}")


if __name__ == "__main__":
    main()
