#!/usr/bin/env bash
# ./selfplay/launch_v4.sh : train the v4 RBY OU neural net in two resumable stages.
# Starts itself in the background and returns; run it again after a stop to resume.
#   0. distill: online self-play distillation from BASE into a fresh v4 model (extra_features, damage_matrix,
#               gated_memory, new_value_head, emb=32, belief_heads) until matching BASE (>= GATE) -> $OUT/distill/best.pt
#   1. rl:      long v4 R-NaD + AIVAT(events+HP) + PFSP opponent pool + cosine LR decay run -> $OUT/rl
# To skip/end stage 0 early and proceed to stage 1: ./selfplay/launch_v4.sh stage1
# Follow: tail -f $LOG (or $OUT/distill/log.txt, $OUT/rl/log.txt)
BASE=${BASE:-selfplay/models/soup_second_half.pt}
OUT=${OUT:-/root/work/v4}
WIDTH=${WIDTH:-288}; LAYERS=${LAYERS:-7}; FF=${FF:-864}; EMB=${EMB:-32}
GATE=${GATE:-0.495}; DISTILL_ITERS=${DISTILL_ITERS:-300}
GAMES=${GAMES:-8192}; TURNS=${TURNS:-16}; CHUNK=${CHUNK:-16}
BATCH_CHUNKS=${BATCH_CHUNKS:-256}; ACCUM=${ACCUM:-8}   # ~32k decisions/step early; bump ACCUM=16 on resume at plateau
FILTER_Q=${FILTER_Q:-0.25}       # set to winner from run_v4_ablation.sh (0.0 / 0.25 / 0.5)
LR_MAX=${LR_MAX:-5e-5}; LR_MIN=${LR_MIN:-3e-6}; TOTAL_DEC=${TOTAL_DEC:-30e9}
REF_KL=${REF_KL:-0.02}; REF_EVERY=${REF_EVERY:-500}
POOL_FRAC=${POOL_FRAC:-0.20}; POOL_SIZE=${POOL_SIZE:-16}; POOL_EVERY=${POOL_EVERY:-200}
TARGET_ENT=${TARGET_ENT:-0.38}
EVAL_GAMES=${EVAL_GAMES:-2000}; EVAL_EVERY=${EVAL_EVERY:-200}
TEAMS_A=${TEAMS_A:-selfplay/teams/superpool/gen1ou}
TEAMS_B=${TEAMS_B:-selfplay/data/teams/hl_05_26/gen1ou}
SHARE_A=${SHARE_A:-0.85}
PYTHON=${PYTHON:-python}; LOG=${LOG:-$OUT/v4.log}

mkdir -p "$OUT"
if [ -z "${BG:-}" ] && [ "${1:-}" = stage1 ]; then
  set --
  if [ -f "$OUT/distill/gate_passed.json" ]; then
    echo "stage 0 already done: $(cat "$OUT/distill/gate_passed.json")"
  else
    for p in $(pgrep -f launch_v4.sh); do [ "$p" != $$ ] && kill -TERM "$p" 2>/dev/null; done
    T=$(pgrep -f "distill_v4.py $OUT/distill")
    [ -n "$T" ] && kill -TERM $T
    echo "stopping stage 0 (distill_v4 saves latest.pt + best.pt first)..."
    while pgrep -f "distill_v4.py $OUT/distill" >/dev/null; do sleep 2; done
    [ -f "$OUT/distill/best.pt" ] || { echo "no $OUT/distill/best.pt: nothing to start stage 1 from"; exit 1; }
    echo "{\"forced\": true, \"at\": \"$(date '+%F %T')\"}" > "$OUT/distill/gate_passed.json"
  fi
fi
[ -z "${BG:-}" ] && { BG=1 nohup "$0" "$@" >> "$LOG" 2>&1 & echo "started; follow: tail -f $LOG"; exit; }
set -uo pipefail
cd "$(dirname "$0")/.."
say() { echo "$(date '+%F %T') $*"; }
[ -f "$BASE" ] || { say "no base/teacher model at $BASE (set BASE=...)"; exit 1; }

# 0. online distillation into fresh v4 architecture
if [ ! -f "$OUT/distill/gate_passed.json" ]; then
  say "stage 0: online distillation from $BASE into v4 (d=$WIDTH L=$LAYERS ff=$FF emb=$EMB) -> $OUT/distill"
  $PYTHON selfplay/py/distill_v4.py "$OUT/distill" --teacher "$BASE" \
    --width "$WIDTH" --layers "$LAYERS" --ff "$FF" --emb "$EMB" \
    --games 2048 --turns 32 --chunk "$CHUNK" --batch-chunks "$BATCH_CHUNKS" \
    --iterations "$DISTILL_ITERS" --belief-weight 0.1 --dagger-prob 0.5 --dagger-start 30 \
    --eval-every 25 --eval-games "$EVAL_GAMES" --stop-score "$GATE" --stop-confirm 2 \
    --tables selfplay/data/tables --teams-a "$TEAMS_A" --teams-b "$TEAMS_B" --share-a "$SHARE_A" || exit 1
  if [ ! -f "$OUT/distill/gate_passed.json" ] && [ -f "$OUT/distill/best.pt" ]; then
    echo "{\"completed_iters\": $DISTILL_ITERS, \"at\": \"$(date '+%F %T')\"}" > "$OUT/distill/gate_passed.json"
  fi
fi
say "stage 0 done: $(cat "$OUT/distill/gate_passed.json")"

# 1. long v4 RL run (R-NaD + AIVAT events+HP + PFSP pool + cosine LR decay + adaptive target entropy)
say "stage 1: v4 RL from $OUT/distill/best.pt -> $OUT/rl"
$PYTHON selfplay/py/train_selfplay.py "$OUT/rl" --init "$OUT/distill/best.pt" \
  --games "$GAMES" --turns "$TURNS" --chunk "$CHUNK" --batch-chunks "$BATCH_CHUNKS" --accum "$ACCUM" \
  --value-warmup 3 --value-all --value-weight 2 --belief-weight 0.05 \
  --luck --luck-hp --luck-k 4 \
  --adv-cap-quantile 0.95 --adv-norm --adv-z-clip 4.0 --adv-target-rms 0.25 --filter-quantile "$FILTER_Q" \
  --lr-schedule cosine --lr-max "$LR_MAX" --lr-min "$LR_MIN" --lr-warmup-iters 50 --lr-total-decisions "$TOTAL_DEC" \
  --weight-decay 1e-4 \
  --ref-kl "$REF_KL" --ref-every "$REF_EVERY" \
  --pool-frac "$POOL_FRAC" --pool-size "$POOL_SIZE" --pool-every "$POOL_EVERY" \
  --target-entropy "$TARGET_ENT" --magnet-scale 0.5 \
  --ema 0.999 --ema-extra 0.9995,0.9999 --ema-extra-start 50 \
  --eval-opponent "base=sp:$BASE" --eval-opponent "w10000=pv:selfplay/models/weights_10000.pt" --no-eval-init \
  --eval-every "$EVAL_EVERY" --eval-games "$EVAL_GAMES" \
  --tables selfplay/data/tables --teams-a "$TEAMS_A" --teams-b "$TEAMS_B" --share-a "$SHARE_A"
say "stage 1 stopped (run this script again to resume it)"
