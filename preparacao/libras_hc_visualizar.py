"""
Visualizar o LIBRAS-HC-RGBDS-2011 (configurações de mão, gravadas com Kinect).

Os vídeos estão em .oni (formato OpenNI 1.0 do Kinect), que nenhum player abre. Mas o
canal RGB é gravado como uma sequência de JPEGs (640x480) dentro do arquivo: basta
achar cada JPEG pelos marcadores de início (FF D8 FF) e fim (FF D9) e decodificar com
o OpenCV. Assim não é preciso instalar o OpenNI. O canal de profundidade é ignorado.

Lê direto dos .tar.gz (C<pessoa>_<sessão>.tar.gz), sem extrair tudo no disco.

Exemplos:
    # mosaico com as 61 configurações da pessoa 1, sessão 1 (um frame do meio de cada)
    python preparacao/libras_hc_visualizar.py --arquivos C1_1 --mosaico
    # converte para mp4 as configurações 1 a 5 de todas as pessoas
    python preparacao/libras_hc_visualizar.py --configs 1 2 3 4 5
"""
import argparse
import re
import tarfile
from pathlib import Path

import cv2
import numpy as np

FPS = 30  # taxa do Kinect


def frames_do_oni(dados: bytes):
    """Devolve a lista de frames RGB (BGR, como o OpenCV usa) guardados como JPEG no .oni."""
    frames = []
    for m in re.finditer(rb"\xff\xd8\xff", dados):
        fim = dados.find(b"\xff\xd9", m.start())
        if fim < 0:
            break
        img = cv2.imdecode(np.frombuffer(dados[m.start():fim + 2], np.uint8), cv2.IMREAD_COLOR)
        # alguns "FF D8 FF" são coincidência no meio de outros dados: não decodificam e são pulados
        if img is not None:
            frames.append(img)
    return frames


def iterar_onis(origem: Path, arquivos, configs):
    """Gera (nome, bytes) de cada .oni pedido, lendo dos .tar.gz da pasta de origem."""
    for tgz in sorted(origem.glob("C*_*.tar.gz")):
        sessao = tgz.name.split(".")[0]                  # ex.: C1_1
        if arquivos and sessao not in arquivos:
            continue
        with tarfile.open(tgz, "r:gz") as tar:
            for membro in tar:
                if not membro.name.endswith(".oni"):
                    continue
                nome = Path(membro.name).stem             # ex.: C1_1_23
                config = int(nome.rsplit("_", 1)[1])
                if configs and config not in configs:
                    continue
                yield nome, tar.extractfile(membro).read()


def legenda(img, texto):
    cv2.putText(img, texto, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 4)
    cv2.putText(img, texto, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--origem", type=Path, default=Path("dados/brutos/LIBRAS-HC-RGBDS-2011"),
                    help="pasta com os C<n>_<m>.tar.gz")
    ap.add_argument("--saida", type=Path, default=Path("dados/brutos/LIBRAS-HC-RGBDS-2011/visualizar"))
    ap.add_argument("--arquivos", nargs="*", default=[], help="ex.: C1_1 C3_2 (padrão: todos)")
    ap.add_argument("--configs", nargs="*", type=int, default=[], help="nº das configurações (padrão: 1-61)")
    ap.add_argument("--mosaico", action="store_true",
                    help="em vez de mp4, uma imagem por sessão com um frame do meio de cada configuração")
    args = ap.parse_args()
    args.saida.mkdir(parents=True, exist_ok=True)

    if not list(args.origem.glob("C*_*.tar.gz")):
        raise SystemExit(f"nenhum C<n>_<m>.tar.gz em {args.origem}")
    miniaturas = {}  # sessão -> lista de (config, imagem)
    for nome, dados in iterar_onis(args.origem, set(args.arquivos), set(args.configs)):
        frames = frames_do_oni(dados)
        if not frames:
            print(f"[aviso] {nome}: nenhum frame RGB encontrado")
            continue
        sessao, config = nome.rsplit("_", 1)
        if args.mosaico:
            mini = cv2.resize(frames[len(frames) // 2], (320, 240))
            miniaturas.setdefault(sessao, []).append((int(config), legenda(mini, f"CM {config}")))
            continue
        destino = args.saida / f"{nome}.mp4"
        h, w = frames[0].shape[:2]
        video = cv2.VideoWriter(str(destino), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (w, h))
        for f in frames:
            video.write(legenda(f.copy(), nome))
        video.release()
        print(f"{destino}  ({len(frames)} frames, {len(frames) / FPS:.1f} s)")

    for sessao, itens in miniaturas.items():
        itens.sort()
        colunas = 8
        vazio = np.zeros_like(itens[0][1])
        imgs = [img for _, img in itens]
        imgs += [vazio] * (-len(imgs) % colunas)
        linhas = [np.hstack(imgs[i:i + colunas]) for i in range(0, len(imgs), colunas)]
        destino = args.saida / f"mosaico_{sessao}.jpg"
        cv2.imwrite(str(destino), np.vstack(linhas))
        print(destino)


if __name__ == "__main__":
    main()
