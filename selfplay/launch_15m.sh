#!/usr/bin/env bash
# ./selfplay/launch_15m.sh : the 15M model, from the best 7.5M weights, in two stages. Starts itself in the background and
# returns; run it again after a stop and it resumes where it was.
#   0. grow: the 7.5M model's 7 trunk blocks (and its log-encoder block, heads, embeddings) kept, 8 new randomly initialized
#      trunk blocks inserted above them, under the heads (grow_depth.py) -> $OUT/grown.pt (14.9M parameters)
#   1. stage 1: only the new blocks train, plain PPO (no luck correction), until the EMA scores >= GATE against the 7.5M
#      model in 2 evaluations in a row -> $OUT/stage1 (gate_passed.json)
#   2. stage 2: every parameter trains, luck-corrected PPO as in v3run (value weight 2, magnet x0.5, EMAs 0.999, 0.9995,
#      0.9999) -> $OUT/stage2, until stopped
# Both stages play the next iteration's games while the current one trains (--overlap); if that ever fails, the stage
# resumes without it. Follow: tail -f /root/work/m15.log; the stages' own logs: $OUT/stage{1,2}/log.txt
# Settings (override like: GATE=0.5 ./selfplay/launch_15m.sh):
BASE=${BASE:-$(ls -d /root/work/soup_* 2>/dev/null | sort -V | tail -1)/soup_second_half.pt}   # the 7.5M model
OUT=${OUT:-/root/work/m15}
LAYERS=${LAYERS:-15}          # trunk blocks of the grown model (7 trained + 8 new: 14.9M parameters)
GATE=${GATE:-0.50}            # stage 1 ends at this score against BASE (the random start already scores ~46%: 0.50 = the new
                              # blocks no longer cost anything)
BATCH_CHUNKS=${BATCH_CHUNKS:-256}; ACCUM=${ACCUM:-12}   # 3,072 chunks of 16 per gradient step, as v3run; halve BATCH_CHUNKS and double ACCUM on out-of-memory
GAMES=${GAMES:-8192}; TURNS=${TURNS:-16}; CHUNK=${CHUNK:-16}; EVAL_GAMES=${EVAL_GAMES:-2000}
PYTHON=${PYTHON:-python}; LOG=${LOG:-/root/work/m15.log}
[ -z "${BG:-}" ] && { BG=1 nohup "$0" "$@" >> "$LOG" 2>&1 & echo "started; follow: tail -f $LOG"; exit; }
set -uo pipefail
cd "$(dirname "$0")/.."
say() { echo "$(date '+%F %T') $*"; }
[ -f "$BASE" ] || { say "no 7.5M model at $BASE (set BASE=...)"; exit 1; }
mkdir -p "$OUT"
COMMON="--games $GAMES --turns $TURNS --chunk $CHUNK --batch-chunks $BATCH_CHUNKS --accum $ACCUM --start-iteration 513
  --adv-cap-quantile 0.95 --adv-rescale rms --value-all --value-weight 2 --magnet-scale 0.5 --value-warmup 0
  --eval-opponent base=sp:$BASE --no-eval-init --eval-games $EVAL_GAMES
  --tables selfplay/data/tables --teams-a selfplay/teams/superpool/gen1ou --teams-b selfplay/data/teams/hl_05_26/gen1ou --share-a 0.7"
train() {  # OUT_DIR ARGS...: with --overlap; after a failure, the same run resumed without it
  local dir=$1; shift
  $PYTHON selfplay/py/train_selfplay.py "$dir" "$@" --overlap && return 0
  say "$dir failed with --overlap (see $dir/log.txt): resuming without it"
  $PYTHON selfplay/py/train_selfplay.py "$dir" "$@"
}

# 0. grow
if [ ! -f "$OUT/grown.pt" ]; then
  $PYTHON selfplay/py/grow_depth.py "$BASE" "$OUT/grown.pt" --layers "$LAYERS" || exit 1
fi
FROM=$($PYTHON -c "import torch; print(torch.load('$OUT/grown.pt', map_location='cpu', weights_only=True)['grown_from']['layers'])")

# 1. the new blocks only, plain PPO, until the gate
if [ ! -f "$OUT/stage1/gate_passed.json" ]; then
  say "stage 1: trunk blocks $FROM-$((LAYERS - 1)) train (the rest frozen) until >= $GATE against $BASE"
  train "$OUT/stage1" --init "$OUT/grown.pt" --train-blocks-from "$FROM" --ema 0.99 --lr-scale 1.0 \
    --eval-every 50 --stop-at-score base=$GATE --stop-confirm 2 $COMMON
  [ -f "$OUT/stage1/gate_passed.json" ] || { say "stage 1 stopped before the gate; run this script again to resume it"; exit 1; }
fi
say "stage 1 done: $(cat $OUT/stage1/gate_passed.json)"

# 2. everything, luck-corrected PPO
say "stage 2: every parameter trains, with the luck correction"
train "$OUT/stage2" --init "$OUT/stage1/latest.pt" --luck --lr-scale 0.5 --ema-extra 0.9995,0.9999 --ema-extra-start 50 \
  --eval-every 200 $COMMON
say "stage 2 stopped (run this script again to resume it)"
