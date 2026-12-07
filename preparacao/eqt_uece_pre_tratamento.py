"""
Adaptador da base LIBRAS-EQT-UECE (UECE, 2026; CC BY-NC 4.0, citar a publicação) para a pasta unificada.

178 glosas de um atendimento de companhia de energia, 5 informantes, ~6 repetições por informante
(~30 vídeos por glosa, 1080p 30 fps). Só o pacote RGB é usado (os frames 256x256 e os landmarks
prontos do pacote -T ficam de fora: o pipeline roda o próprio MediaPipe).

    <num>_<Glosa>/INFORMANTE <n>/IMG_<k>.mp4  ->  dados/videos/<glosa>/eqt_uece__g<num>_i<n>_img_<k>.mp4

Específico desta base:
  - ORIGEM INTACTA: repositório bruto compartilhado (/mnt/hd1tb/libras-data/raw), então LINKA (padrão).
  - SINAIS ISOLADOS x FRASES: 46 glosas são uma palavra ("Energia.", "JÁ", "Não sei.") e o resto são
    frases ("Eu estou sem luz."). Por padrão só as palavras (ISOLADAS); --com-frases traz tudo.
    Frase é outra tarefa (classificar sentença, durações maiores), por isso fica opcional.
  - "Oscilar." aparece duas vezes (99 e 114): as duas caem na mesma classe pela normalização.
  - Os nomes IMG_<k> se repetem entre glosas: o id leva o número da glosa e o informante.
  - Pastas com quebra de linha ou espaço no fim ("INFORMANTE 5 "): tratadas aqui.
  - sinalizador = "eqt_<n>" (global entre bases, como "minds_<NN>"): o 2_treinar.py usa para
    deixar uma pessoa inteira só no teste.
  - Mesmo nome de classe que outra base (ex.: "energia" da Incluir) = mesma pasta, pela regra do
    projeto; o organizar() avisa. Na Incluir/V-LIBRASIL essas classes têm 1-4 vídeos.

Uso (a partir da raiz do projeto):
    python preparacao/eqt_uece_pre_tratamento.py               # dry run, só palavras isoladas
    python preparacao/eqt_uece_pre_tratamento.py --executar
    python preparacao/eqt_uece_pre_tratamento.py --com-frases --executar
"""
import argparse
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from base_unificada import Item, organizar  # noqa: I001

FONTE = "eqt_uece"
ORIGEM = "/mnt/hd1tb/libras-data/raw/libras_eqt_uece_v4/extracted/Libras-EQT-UECE (RGB)"

# Números das glosas de uma palavra (conferidos pela lista de pastas em 2026-12-06).
ISOLADAS = {2, 7, 23, 24, *range(91, 116), *range(146, 156), 180, 181, *range(204, 209)}

PADRAO_GLOSA = re.compile(r"(\d+)_(.+)", re.S)
PADRAO_INFORMANTE = re.compile(r"INFORMANTE\s*(\d+)\s*", re.I)
PADRAO_VIDEO = re.compile(r"IMG_(\d+)\.mp4", re.I)


def ler_base(origem, com_frases):
    """Devolve (itens, arquivos não reconhecidos)."""
    itens, estranhos = [], []
    for glosa in sorted(os.listdir(origem)):
        m = PADRAO_GLOSA.fullmatch(glosa)
        if not m:
            estranhos.append(glosa)
            continue
        num, rotulo = int(m.group(1)), re.sub(r"\s+", " ", m.group(2))
        if not com_frases and num not in ISOLADAS:
            continue
        for inf in sorted(os.listdir(os.path.join(origem, glosa))):
            mi = PADRAO_INFORMANTE.fullmatch(inf)
            pasta = os.path.join(origem, glosa, inf)
            if not mi or not os.path.isdir(pasta):
                estranhos.append(f"{glosa}/{inf}")
                continue
            for nome in sorted(os.listdir(pasta)):
                mv = PADRAO_VIDEO.fullmatch(nome)
                if not mv:
                    estranhos.append(f"{glosa}/{inf}/{nome}")
                    continue
                itens.append(Item(
                    rotulo_original=rotulo,
                    id=f"g{num:03d}_i{int(mi.group(1))}_img_{mv.group(1)}",
                    arquivo_original=f"{glosa}/{inf}/{nome}".replace("\n", " "),
                    candidatos=[os.path.join(pasta, nome)],
                    linha={"sinalizador": f"eqt_{int(mi.group(1))}", "glosa_num": num,
                           "isolada": int(num in ISOLADAS)}))
    return itens, estranhos


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--origem", default=ORIGEM, help="pasta extraída do pacote RGB")
    ap.add_argument("--com-frases", action="store_true", help="inclui as ~130 glosas de frase")
    ap.add_argument("--modo", choices=["link", "copiar", "mover"], default="link")
    ap.add_argument("--executar", action="store_true", help="cria os links (sem isso: dry run)")
    ap.add_argument("--remover-orfaos", action="store_true",
                    help="apaga vídeos desta base na pasta unificada que o plano atual não gera")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    if not os.path.isdir(args.origem):
        sys.exit(f"[erro] pasta não encontrada: {args.origem} (o HD de dados está montado?)")
    itens, estranhos = ler_base(args.origem, args.com_frases)
    if estranhos:
        print(f"[atenção] {len(estranhos)} itens fora do padrão ignorados: {estranhos[:5]}")
    organizar(FONTE, itens, executar=args.executar, remover_orfaos=args.remover_orfaos, modo=args.modo)


if __name__ == "__main__":
    main()
