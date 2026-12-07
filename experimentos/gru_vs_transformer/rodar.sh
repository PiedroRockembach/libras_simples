#!/usr/bin/env bash
# Comparação pareada GRU x Transformer: 3 rodadas, cada uma com outro par de pessoas do MINDS
# só na validação. Em cada rodada os dois modelos usam a mesma divisão e a mesma seed.
# Uso (de qualquer pasta):  bash experimentos/gru_vs_transformer/rodar.sh
# Saída: <arq>_v<AB>.pt e .log nesta pasta; progresso em ~/.cache/claude-progress/.
set -u
E="$(cd "$(dirname "$0")" && pwd)"
RAIZ="$(cd "$E/../.." && pwd)"
P=~/.cache/claude-progress/libras-gru-vs-transformer.json
mkdir -p ~/.cache/claude-progress
cd "$RAIZ"
INICIO=$(date -Iseconds); FEITOS=0
progresso() {
  printf '{"name":"GRU x Transformer (libras_simples)","done":%d,"total":6,"unit":"treinos","started_at":"%s","updated_at":"%s","status":"%s"}\n' \
    "$FEITOS" "$INICIO" "$(date -Iseconds)" "$1" > "$P"
}
progresso running
seed=0
for par in "11 12" "01 02" "05 06"; do
  set -- $par; tag="v$1$2"
  echo "[$(date +%H:%M)] rodada $tag (seed $seed): gru e transformer em paralelo..."
  for arq in gru transformer; do
    # 2 treinos ao mesmo tempo, 8 workers cada (16 de 24 núcleos): o gargalo é a CPU, não a GPU
    GLOG_minloglevel=2 .venv/bin/python 2_treinar.py --landmarks dados/landmarks --lote 128 \
      --workers 8 --arquitetura "$arq" --seed "$seed" --val-sinalizadores "minds_$1" "minds_$2" \
      --saida "$E/${arq}_${tag}.pt" > "$E/${arq}_${tag}.log" 2>&1 &
  done
  wait
  FEITOS=$((FEITOS + 2)); progresso running; seed=$((seed + 1))
  grep -h "pessoas novas" "$E"/*_"${tag}".log
done
progresso done
echo "Pronto. Agora: .venv/bin/python experimentos/gru_vs_transformer/comparar.py"
