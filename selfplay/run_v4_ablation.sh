#!/usr/bin/env bash
# ./selfplay/run_v4_ablation.sh : controlled ablations of the v4 RL levers (including head-to-head
# --filter-quantile 0.0 / 0.25 / 0.5 with --adv-norm), writing $OUT/summary.json and $OUT/best_params.env
# for launch_v4.sh. Starts in the background and returns; re-run to resume.
# Override any setting inline, e.g.:
#   ITERS=1000 ARMS="control norm_f50 norm_f25 norm_f00 luck_hp pool_rnad" ./selfplay/run_v4_ablation.sh
BASE=${BASE:-selfplay/models/soup_second_half.pt}
OUT=${OUT:-/root/work/v4_ablation}
ITERS=${ITERS:-600}
GAMES=${GAMES:-4096}; TURNS=${TURNS:-32}; CHUNK=${CHUNK:-16}
BATCH_CHUNKS=${BATCH_CHUNKS:-256}; ACCUM=${ACCUM:-6}; DEFAULT_V4_ACCUM=${DEFAULT_V4_ACCUM:-8}
EVAL_GAMES=${EVAL_GAMES:-2000}; EVAL_EVERY=${EVAL_EVERY:-200}
TEAMS_A=${TEAMS_A:-selfplay/teams/superpool/gen1ou}
TEAMS_B=${TEAMS_B:-selfplay/data/teams/hl_05_26/gen1ou}
SHARE_A=${SHARE_A:-0.85}
ARMS=${ARMS:-"control norm_f50 norm_f25 norm_f00 luck_hp pool_rnad big_batch"}
PYTHON=${PYTHON:-$(command -v python || command -v python3)}; LOG=${LOG:-$OUT/ablation.log}
DEPS_DIR=${DEPS_DIR:-$OUT/deps}

mkdir -p "$OUT"
[ -z "${BG:-}" ] && { BG=1 nohup "$0" "$@" >> "$LOG" 2>&1 & echo "started; follow: tail -f $LOG"; exit; }
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
say() { echo "$(date '+%F %T') $*"; }
[ -f "$BASE" ] || { say "no base model at $BASE (set BASE=...)"; exit 1; }
DEPS_DIR="$DEPS_DIR" PYTHON="$PYTHON" ./selfplay/bootstrap.sh || { say "bootstrap failed"; exit 1; }

COMMON="--init $BASE --iterations $ITERS --games $GAMES --turns $TURNS --chunk $CHUNK
  --batch-chunks $BATCH_CHUNKS --start-iteration 513 --value-warmup 0
  --luck --adv-cap-quantile 0.95 --adv-rescale rms --value-all --value-weight 2 --magnet-scale 0.5
  --ema 0.999 --ema-extra 0.9995 --eval-opponent base=sp:$BASE --no-eval-init
  --eval-every $EVAL_EVERY --eval-games $EVAL_GAMES
  --tables selfplay/data/tables --teams-a $TEAMS_A --teams-b $TEAMS_B --share-a $SHARE_A"

run_arm() {
  local name=$1; shift
  local dir="$OUT/$name"
  if [ -f "$dir/done.json" ]; then
    say "arm $name: already done, skipping"
    return 0
  fi
  say "arm $name: starting ($*)"
  if $PYTHON selfplay/py/train_selfplay.py "$dir" $COMMON "$@" --overlap; then
    :
  else
    say "arm $name: retrying without --overlap"
    $PYTHON selfplay/py/train_selfplay.py "$dir" $COMMON "$@" || { say "arm $name: FAILED"; return 1; }
  fi
  echo "{\"arm\": \"$name\", \"iters\": $ITERS, \"at\": \"$(date '+%F %T')\"}" > "$dir/done.json"
  say "arm $name: finished"
}

for arm in $ARMS; do
  case "$arm" in
    control)   run_arm control   --accum "$ACCUM" --filter-quantile 0.5 ;;
    norm_f50)  run_arm norm_f50  --accum "$ACCUM" --adv-norm --adv-z-clip 4.0 --adv-target-rms 0.10 --filter-quantile 0.5 ;;
    norm_f25)  run_arm norm_f25  --accum "$ACCUM" --adv-norm --adv-z-clip 4.0 --adv-target-rms 0.10 --filter-quantile 0.25 ;;
    norm_f00)  run_arm norm_f00  --accum "$ACCUM" --adv-norm --adv-z-clip 4.0 --adv-target-rms 0.10 --filter-quantile 0.0 ;;
    luck_hp)   run_arm luck_hp   --accum "$ACCUM" --filter-quantile 0.5 --luck-hp ;;
    pool_rnad) run_arm pool_rnad --accum "$ACCUM" --filter-quantile 0.5 --pool-frac 0.2 --pool-size 16 --pool-every 100 --ref-kl 0.02 --ref-every 250 --target-entropy 0.38 ;;
    big_batch) run_arm big_batch --accum "$((ACCUM * 2))" --filter-quantile 0.5 ;;
    *) say "unknown arm: $arm"; exit 1 ;;
  esac
done

say "all arms finished; evaluating against $BASE ($EVAL_GAMES paired games each) and selecting best params..."
$PYTHON selfplay/py/select_v4_ablation.py "$OUT" --base "$BASE" --arms "$ARMS" \
  --iters "$ITERS" --default-accum "$DEFAULT_V4_ACCUM" --eval-games "$EVAL_GAMES" \
  --tables selfplay/data/tables --teams-a "$TEAMS_A" --teams-b "$TEAMS_B" --share-a "$SHARE_A" || exit 1
say "v4 ablation complete -> $OUT/best_params.env"
