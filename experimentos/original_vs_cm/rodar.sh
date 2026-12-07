#!/usr/bin/env bash
# Comparação pareada método original x método CM (3 variantes), em 3 rodadas (5 no vocabulário 65), cada uma com outra(s)
# pessoa(s) só no teste. Dentro de uma rodada todas as variantes usam a mesma divisão e as mesmas
# seeds de treino; só as features mudam.
#
#   bash experimentos/original_vs_cm/rodar.sh       # 20 classes do MINDS (50 vídeos/classe no treino)
#   bash experimentos/original_vs_cm/rodar.sh 65    # 20 do MINDS + 45 da EQT-UECE (classes_ativas_65.txt)
#   bash experimentos/original_vs_cm/rodar.sh 65 fixo   # idem, com --epocas-fixas: sem early stopping, o
#                                                       # teste não escolhe o checkpoint (logs c65_fixo_*)
#
# No vocabulário de 65, cada rodada tira 1 pessoa do MINDS e 1 da EQT-UECE, inteiras, e o resto
# todo vai para o treino (--videos-por-classe 0; o DatasetSinais já equilibra as classes por época).
# Antes: LIBRAS-HC em dados/brutos/LIBRAS-HC-RGBDS-2011 e cache das classes extraído (1_extrair.py).
# Acompanhar: cada treino escreve uma linha por época no seu .log (tail -f experimentos/original_vs_cm/*.log)
# e aparece na barra do task-progress (~/.cache/claude-progress/libras-treino-*.json).
set -u
E="$(cd "$(dirname "$0")" && pwd)"
RAIZ="$(cd "$E/../.." && pwd)"
PY=("$RAIZ/.venv/bin/python" -u)          # -u: logs sem buffer, dá para seguir com tail -f
export GLOG_minloglevel=2
VOCAB="${1:-20}"
MODO="${2:-}"
case $VOCAB in
  20) CLASSES=classes_ativas.txt;    DIV=(--videos-por-classe 50); PRE=""
      RODADAS=("minds_12" "minds_01" "minds_05"); NOMES=("minds_12" "minds_01" "minds_05") ;;
  65) CLASSES=classes_ativas_65.txt; DIV=(--videos-por-classe 0);  PRE="c65_"
      # 5 rodadas = validação cruzada nas 5 pessoas da EQT-UECE (r4 e r5 adicionadas em 2026-12-07)
      RODADAS=("minds_12 eqt_5" "minds_01 eqt_1" "minds_05 eqt_3" "minds_02 eqt_2" "minds_06 eqt_4")
      NOMES=("r1" "r2" "r3" "r4" "r5") ;;
  *)  echo "uso: $0 [20|65] [fixo]"; exit 2 ;;
esac
case $MODO in
  "")   FIXAS=() ;;
  fixo) FIXAS=(--epocas-fixas); PRE="${PRE}fixo_" ;;
  *)    echo "uso: $0 [20|65] [fixo]"; exit 2 ;;
esac
P=~/.cache/claude-progress/libras-original-vs-cm-$VOCAB${MODO:+-$MODO}.json
mkdir -p ~/.cache/claude-progress
cd "$RAIZ"
INICIO=$(date -Iseconds); FEITOS=0; TOTAL=$((2 + 4 * ${#RODADAS[@]}))
progresso() {
  printf '{"name":"Original x CM, %s classes %s","done":%d,"total":%d,"unit":"etapas","started_at":"%s","updated_at":"%s","status":"%s"}\n' \
    "$VOCAB" "$MODO" "$FEITOS" "$TOTAL" "$INICIO" "$(date -Iseconds)" "$1" > "$P"
}
progresso running

# 1) Mãos do LIBRAS-HC e classificador de configurações (pula o que já existe: não depende do vocabulário).
if [ ! -d dados/landmarks_hc ] || [ -z "$(ls -A dados/landmarks_hc 2>/dev/null)" ]; then
  echo "[$(date +%H:%M)] extraindo mãos do LIBRAS-HC..."
  "${PY[@]}" cm_1_extrair_hc.py > "$E/cm1_extrair_hc.log" 2>&1 || { progresso failed; exit 1; }
fi
if [ ! -f "$E/configuracoes.pt" ]; then
  echo "[$(date +%H:%M)] classificador de configurações (pessoa 6 fora, só medida)..."
  "${PY[@]}" cm_2_treinar_configuracoes.py --saida "$E/configuracoes_medida.pt" > "$E/cm2_medida.log" 2>&1
  echo "[$(date +%H:%M)] classificador de configurações final (6 pessoas do HC)..."
  "${PY[@]}" cm_2_treinar_configuracoes.py --pessoas-teste --saida "$E/configuracoes.pt" \
    > "$E/cm2_final.log" 2>&1 || { progresso failed; exit 1; }
fi
FEITOS=2; progresso running

# 2) 4 variantes x 3 rodadas, 2 treinos por vez (o gargalo é a CPU).
# WORKERS: processos de dados POR treino (2 treinos em paralelo). Cada um carrega o PyTorch e uma
# cópia dos dados: com 8, os 2 treinos de 65 classes passaram de 10 GB de RAM (2026-12-06).
COMUM=(--landmarks dados/landmarks --lote 128 --workers "${WORKERS:-8}" --classes "$CLASSES" "${DIV[@]}" "${FIXAS[@]}")
treinar() {  # variante nome pessoas...
  local v=$1 nome=$2; shift 2
  local saida="$E/${PRE}${v}_${nome}"
  if grep -q "Acerto por classe" "$saida.log" 2>/dev/null; then   # já terminou: retomada
    echo "    $v: já feito ($(grep -m1 'pessoas novas \[' "$saida.log" | sed 's/  */ /g'))"; return
  fi
  local cm=(cm_3_treinar_sinais.py "${COMUM[@]}" --configuracoes "$E/configuracoes.pt")
  case $v in
    original) "${PY[@]}" 2_treinar.py "${COMUM[@]}" --val-sinalizadores "$@" --saida "$saida.pt" ;;
    cm_prob)  "${PY[@]}" "${cm[@]}" --cm-repr prob --val-sinalizadores "$@" --saida "$saida.pt" ;;
    cm_emb)   "${PY[@]}" "${cm[@]}" --cm-repr emb --val-sinalizadores "$@" --saida "$saida.pt" ;;
    cm_orig)  "${PY[@]}" "${cm[@]}" --cm-repr prob --com-originais --val-sinalizadores "$@" --saida "$saida.pt" ;;
  esac > "$saida.log" 2>&1
  echo "    $v: $(grep -m1 'pessoas novas \[' "$saida.log" | sed 's/  */ /g')"
}
for i in "${!RODADAS[@]}"; do
  nome=${NOMES[$i]}; pessoas=${RODADAS[$i]}
  for par in "original cm_prob" "cm_emb cm_orig"; do
    set -- $par
    echo "[$(date +%H:%M)] rodada $nome (teste: $pessoas): $1 e $2 em paralelo..."
    treinar "$1" "$nome" $pessoas & treinar "$2" "$nome" $pessoas &
    wait
    FEITOS=$((FEITOS + 2)); progresso running
  done
done
progresso done
echo "Pronto. Agora: ${PY[0]} experimentos/original_vs_cm/comparar.py $VOCAB $MODO"
