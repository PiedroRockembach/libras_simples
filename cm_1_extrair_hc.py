"""
Método CM, passo 1 — landmarks das mãos do LIBRAS-HC-RGBDS-2011 (configurações de mão).

Lê os frames RGB direto dos .oni dentro dos C<pessoa>_<tomada>.tar.gz (sem OpenNI: ver
preparacao/libras_hc_visualizar.py) e roda só o HandLandmarker do MediaPipe (pose e rosto não
interessam para a configuração). Salva dados/landmarks_hc/C<X>_<Y>_<Z>.npz com:
    mao (T, 21, 3)   a mão que está fazendo a configuração (NaN = não detectada)
    largura, altura, pessoa (X), tomada (Y), config (Z: 0-60 = figura Z+1 da dissertação)

Qual mão? Os atores fazem a configuração com a mão direita, levantada no centro da imagem
(dissertação, p. 37); a outra fica abaixada. Com duas mãos detectadas, fica a MAIS ALTA (menor y do
punho), e só se estiver acima de 85% da altura da imagem (descarta a mão em repouso sozinha).

Uso:  python cm_1_extrair_hc.py [--origem dados/brutos/LIBRAS-HC-RGBDS-2011] [--processos 12]
"""
import argparse
import os
import sys
import tarfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from comum import baixar_modelos

sys.path.insert(0, str(Path(__file__).parent / "preparacao"))
from libras_hc_visualizar import FPS, frames_do_oni  # noqa: E402

VERSAO_HC = 1
LIMITE_Y = 0.85


def extrair_tar(tgz, saida):
    """Processa um C<X>_<Y>.tar.gz inteiro (roda num processo separado). Devolve resumos."""
    import cv2
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision
    modelo = baixar_modelos()["mao"]
    resumos = []
    with tarfile.open(tgz, "r:gz") as tar:
        for membro in tar:
            if not membro.name.endswith(".oni"):
                continue
            nome = Path(membro.name).stem                       # C1_1_23
            destino = os.path.join(saida, nome + ".npz")
            if os.path.exists(destino):
                continue
            frames = frames_do_oni(tar.extractfile(membro).read())
            if not frames:
                resumos.append((nome, None, "vazio ou sem frames RGB"))
                continue
            # Um detector novo por vídeo, em modo VIDEO (rastreia a mão entre frames).
            det = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=modelo),
                running_mode=vision.RunningMode.VIDEO, num_hands=2))
            h, w = frames[0].shape[:2]
            mao = np.full((len(frames), 21, 3), np.nan, np.float32)
            for t, f in enumerate(frames):
                img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
                res = det.detect_for_video(img, int(t * 1000 / FPS))
                maos = [np.array([[p.x, p.y, p.z] for p in lms], np.float32) for lms in res.hand_landmarks]
                maos = [m for m in maos if m[0, 1] < LIMITE_Y]
                if maos:
                    mao[t] = min(maos, key=lambda m: m[0, 1])
            det.close()
            x, y, z = (int(v) for v in nome[1:].split("_"))
            tmp = destino + ".tmp"
            with open(tmp, "wb") as fh:
                np.savez_compressed(fh, mao=mao, largura=w, altura=h, pessoa=x, tomada=y, config=z,
                                    versao=VERSAO_HC)
            os.replace(tmp, destino)
            resumos.append((nome, (len(frames), float(np.mean(~np.isnan(mao[:, 0, 0])))), None))
    return resumos


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--origem", default="dados/brutos/LIBRAS-HC-RGBDS-2011")
    ap.add_argument("--saida", default="dados/landmarks_hc")
    ap.add_argument("--processos", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    args = ap.parse_args()
    tars = sorted(Path(args.origem).glob("C*_*.tar.gz"))
    if not tars:
        raise SystemExit(f"nenhum C<n>_<m>.tar.gz em {args.origem}")
    os.makedirs(args.saida, exist_ok=True)
    baixar_modelos()
    print(f"{len(tars)} pacotes, {args.processos} processos...")
    t0, ok, vazios = time.time(), 0, []
    with ProcessPoolExecutor(max_workers=min(args.processos, len(tars))) as pool:
        futuros = {pool.submit(extrair_tar, str(t), args.saida): t.name for t in tars}
        for fut in as_completed(futuros):
            for nome, res, erro in fut.result():
                if erro:
                    vazios.append(nome)
                    continue
                ok += 1
                n, taxa = res
                if taxa < 0.5:
                    print(f"  [aviso] {nome}: mão em só {taxa:.0%} de {n} frames")
            print(f"  {futuros[fut]} concluído ({(time.time() - t0) / 60:.1f} min)")
    print(f"\n{ok} vídeos extraídos para {args.saida}; {len(vazios)} sem frames: {sorted(vazios)}")


if __name__ == "__main__":
    main()
