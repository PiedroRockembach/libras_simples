#!/usr/bin/env bash
# Extração das 65 classes (pula o que já está no cache) + comparação original x CM em 65 classes.
# Feito para rodar FORA do VS Code, como unidade do systemd com teto de memória (ver README do
# experimento / CLAUDE.md): em 2026-12-06 a extração com 16 processos levou a máquina (15 GB de RAM)
# ao limite e o systemd-oomd matou o VS Code inteiro, com tudo que rodava dentro dele.
#   systemd-run --user --unit=libras-65 -p MemoryMax=10G -p MemorySwapMax=1G \
#     --working-directory="$PWD" bash experimentos/original_vs_cm/retomar_65.sh
set -u
E="$(cd "$(dirname "$0")" && pwd)"
cd "$E/../.."
export GLOG_minloglevel=2
PROC="${PROC:-6}"
echo "[$(date +%H:%M)] extração das 65 classes com $PROC processos..."
.venv/bin/python -u 1_extrair.py --classes classes_ativas_65.txt --processos "$PROC" > "$E/extrair_65.log" 2>&1 \
  || { echo "extração falhou (ver extrair_65.log)"; exit 1; }
grep -E "^Concluído|Nada a fazer" "$E/extrair_65.log"
WORKERS="${WORKERS:-4}" bash "$E/rodar.sh" 65
