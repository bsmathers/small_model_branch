#!/usr/bin/env bash
# ./selfplay/launch_v4.sh : train the v4 RBY OU neural net end-to-end in resumable stages.
# Starts itself in the background and returns; run it again after a stop to resume.
#   -1. ablation (default ON, RUN_ABLATION=1): runs run_v4_ablation.sh -> $ABLATION_OUT/best_params.env,
#       selecting adv-norm / filter-quantile (0.0 vs 0.25 vs 0.5), luck-hp, pool/R-NaD, and starting ACCUM.
#    0. distill: online self-play distillation from BASE into a fresh v4 model (extra_features, damage_matrix,
#       gated_memory, new_value_head, emb=32, belief_heads) until matching BASE (>= GATE) -> $OUT/distill/best.pt
#    1. rl: long v4 RL run using the ablation-selected parameters (cosine LR, AdamW weight decay, multi-EMA) -> $OUT/rl
# Skip ablation: RUN_ABLATION=0 ./selfplay/launch_v4.sh
# End stage 0 early and proceed to stage 1: ./selfplay/launch_v4.sh stage1
# Follow: tail -f $LOG (or $OUT/ablation/ablation.log, $OUT/distill/log.txt, $OUT/rl/log.txt)
BASE=${BASE:-selfplay/models/soup_second_half.pt}
OUT=${OUT:-/root/work/v4}
RUN_ABLATION=${RUN_ABLATION:-1}
ABLATION_OUT=${ABLATION_OUT:-$OUT/ablation}
ABLATION_ENV=${ABLATION_ENV:-$ABLATION_OUT/best_params.env}
ABLATION_ITERS=${ABLATION_ITERS:-600}
ABLATION_ARMS=${ABLATION_ARMS:-"control norm_f50 norm_f25 norm_f00 luck_hp pool_rnad big_batch"}
WIDTH=${WIDTH:-288}; LAYERS=${LAYERS:-7}; FF=${FF:-864}; EMB=${EMB:-32}
GATE=${GATE:-0.46}; DISTILL_ITERS=${DISTILL_ITERS:-1000}
DISTILL_OPT=${DISTILL_OPT:-muon}; DISTILL_MUON_RATIO=${DISTILL_MUON_RATIO:-1.5}
DISTILL_KATAGO=${DISTILL_KATAGO:-0.15}; INIT_STUDENT=${INIT_STUDENT:-}
GAMES=${GAMES:-8192}; TURNS=${TURNS:-16}; CHUNK=${CHUNK:-16}
BATCH_CHUNKS=${BATCH_CHUNKS:-256}
RL_OPT=${RL_OPT:-adamw}; RL_MUON_RATIO=${RL_MUON_RATIO:-1.0}
LR_MAX=${LR_MAX:-5e-5}; LR_MIN=${LR_MIN:-3e-6}; TOTAL_DEC=${TOTAL_DEC:-30e9}
LR_MULT_MAX=${LR_MULT_MAX:-2.0}; KL_EARLY_STOP=${KL_EARLY_STOP:-2.0}
VALUE_TRUNK_SCALE=${VALUE_TRUNK_SCALE:-0.25}; KATAGO_WEIGHT=${KATAGO_WEIGHT:-0.12}
ADV_TARGET_RMS=${ADV_TARGET_RMS:-0.15}
WEIGHT_DECAY=${WEIGHT_DECAY:-1e-4}
REF_EVERY=${REF_EVERY:-500}; POOL_SIZE=${POOL_SIZE:-16}; POOL_EVERY=${POOL_EVERY:-200}
EVAL_GAMES=${EVAL_GAMES:-2000}; EVAL_EVERY=${EVAL_EVERY:-200}
TEAMS_A=${TEAMS_A:-selfplay/teams/superpool/gen1ou}
TEAMS_B=${TEAMS_B:-selfplay/data/teams/hl_05_26/gen1ou}
SHARE_A=${SHARE_A:-0.85}
PYTHON=${PYTHON:-$(command -v python || command -v python3)}; LOG=${LOG:-$OUT/v4.log}
DEPS_DIR=${DEPS_DIR:-$OUT/deps}
# Note: ablation-tuned parameters (USE_ADV_NORM, FILTER_Q, USE_LUCK_HP, REF_KL, POOL_FRAC, TARGET_ENT, ACCUM)
# are loaded from $ABLATION_ENV after Stage -1 unless explicitly overridden in the environment.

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
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
say() { echo "$(date '+%F %T') $*"; }
[ -f "$BASE" ] || { say "no base/teacher model at $BASE (set BASE=...)"; exit 1; }

# -2. install dependencies (PyTorch cu128, Zig 0.16.0, pkmn/engine, libpkrl.so, tables, hl_05_26 teams)
DEPS_DIR="$DEPS_DIR" PYTHON="$PYTHON" ./selfplay/bootstrap.sh || { say "bootstrap failed"; exit 1; }

# -1. run ablation first and feed winning parameters into stage 1
if [ "$RUN_ABLATION" = "1" ] && [ ! -f "$ABLATION_ENV" ]; then
  say "stage -1: running v4 ablation ($ABLATION_ITERS iters/arm: $ABLATION_ARMS) -> $ABLATION_OUT"
  BG=1 SKIP_SETUP=1 BASE="$BASE" OUT="$ABLATION_OUT" ITERS="$ABLATION_ITERS" ARMS="$ABLATION_ARMS" \
    BATCH_CHUNKS="$BATCH_CHUNKS" EVAL_GAMES="$EVAL_GAMES" \
    TEAMS_A="$TEAMS_A" TEAMS_B="$TEAMS_B" SHARE_A="$SHARE_A" PYTHON="$PYTHON" \
    ./selfplay/run_v4_ablation.sh || { say "ablation failed; re-run launch_v4.sh to resume"; exit 1; }
fi
if [ -f "$ABLATION_ENV" ]; then
  say "loading ablation-selected parameters from $ABLATION_ENV"
  # shellcheck disable=SC1090
  source "$ABLATION_ENV"
fi
# Fallbacks (used when RUN_ABLATION=0 and no ABLATION_ENV exists)
USE_ADV_NORM=${USE_ADV_NORM:-1}
FILTER_Q=${FILTER_Q:-0.25}
USE_LUCK_HP=${USE_LUCK_HP:-1}
REF_KL=${REF_KL:-0.02}
POOL_FRAC=${POOL_FRAC:-0.20}
TARGET_ENT=${TARGET_ENT:-0.38}
ACCUM=${ACCUM:-8}
say "stage 1 config: USE_ADV_NORM=$USE_ADV_NORM FILTER_Q=$FILTER_Q USE_LUCK_HP=$USE_LUCK_HP REF_KL=$REF_KL POOL_FRAC=$POOL_FRAC TARGET_ENT=$TARGET_ENT ACCUM=$ACCUM"

# 0. online distillation into fresh (or warm-started) v4 architecture with Muon + KataGo end-state aux
if [ ! -f "$OUT/distill/gate_passed.json" ]; then
  DISTILL_EXTRA=""
  if [ -n "$INIT_STUDENT" ]; then
    DISTILL_EXTRA="--init-student $INIT_STUDENT"
    DAGGER_START=${DAGGER_START:-5}
  else
    DAGGER_START=${DAGGER_START:-30}
  fi
  say "stage 0: online distillation from $BASE into v4 (d=$WIDTH L=$LAYERS ff=$FF emb=$EMB opt=$DISTILL_OPT katago=$DISTILL_KATAGO gate=$GATE) -> $OUT/distill"
  $PYTHON selfplay/py/distill_v4.py "$OUT/distill" --teacher "$BASE" $DISTILL_EXTRA \
    --width "$WIDTH" --layers "$LAYERS" --ff "$FF" --emb "$EMB" \
    --optimizer "$DISTILL_OPT" --muon-lr-ratio "$DISTILL_MUON_RATIO" \
    --games 2048 --turns 32 --chunk "$CHUNK" --batch-chunks "$BATCH_CHUNKS" \
    --iterations "$DISTILL_ITERS" --belief-weight 0.1 --katago-weight "$DISTILL_KATAGO" \
    --dagger-prob 0.5 --dagger-start "$DAGGER_START" \
    --eval-every 25 --eval-games "$EVAL_GAMES" --stop-score "$GATE" --stop-confirm 2 \
    --tables selfplay/data/tables --teams-a "$TEAMS_A" --teams-b "$TEAMS_B" --share-a "$SHARE_A" || exit 1
  if [ ! -f "$OUT/distill/gate_passed.json" ] && [ -f "$OUT/distill/best.pt" ]; then
    echo "{\"completed_iters\": $DISTILL_ITERS, \"at\": \"$(date '+%F %T')\"}" > "$OUT/distill/gate_passed.json"
  fi
fi
say "stage 0 done: $(cat "$OUT/distill/gate_passed.json")"

# 1. long v4 RL run using ablation-optimized parameters + trunk-scale + KataGo aux + KL early-stop
EXTRA_RL_ARGS=""
[ "$USE_ADV_NORM" = "1" ] && EXTRA_RL_ARGS="$EXTRA_RL_ARGS --adv-norm --adv-z-clip 4.0 --adv-target-rms $ADV_TARGET_RMS"
[ "$USE_LUCK_HP" = "1" ] && EXTRA_RL_ARGS="$EXTRA_RL_ARGS --luck-hp"

say "stage 1: v4 RL from $OUT/distill/best.pt (opt=$RL_OPT trunk_scale=$VALUE_TRUNK_SCALE katago=$KATAGO_WEIGHT accum=$ACCUM) -> $OUT/rl"
RL_CMD="$PYTHON selfplay/py/train_selfplay.py $OUT/rl --init $OUT/distill/best.pt
  --games $GAMES --turns $TURNS --chunk $CHUNK --batch-chunks $BATCH_CHUNKS --accum $ACCUM
  --optimizer $RL_OPT --muon-lr-ratio $RL_MUON_RATIO
  --value-warmup 3 --value-all --value-weight 2 --value-trunk-scale $VALUE_TRUNK_SCALE
  --belief-weight 0.05 --katago-weight $KATAGO_WEIGHT
  --luck --luck-k 4 --adv-cap-quantile 0.95 --adv-rescale rms --filter-quantile $FILTER_Q
  --lr-schedule cosine --lr-max $LR_MAX --lr-min $LR_MIN --lr-warmup-iters 50 --lr-total-decisions $TOTAL_DEC
  --lr-mult-max $LR_MULT_MAX --kl-early-stop $KL_EARLY_STOP
  --weight-decay $WEIGHT_DECAY
  --ref-kl $REF_KL --ref-every $REF_EVERY
  --pool-frac $POOL_FRAC --pool-size $POOL_SIZE --pool-every $POOL_EVERY
  --target-entropy $TARGET_ENT --magnet-scale 0.5
  --ema 0.999 --ema-extra 0.9995,0.9999 --ema-extra-start 50
  --eval-opponent base=sp:$BASE --eval-opponent w10000=pv:selfplay/models/weights_10000.pt --no-eval-init
  --eval-every $EVAL_EVERY --eval-games $EVAL_GAMES
  --tables selfplay/data/tables --teams-a $TEAMS_A --teams-b $TEAMS_B --share-a $SHARE_A
  $EXTRA_RL_ARGS"
$RL_CMD --overlap || { say "stage 1 failed with --overlap: resuming without it"; $RL_CMD; }
say "stage 1 stopped (run this script again to resume it)"
