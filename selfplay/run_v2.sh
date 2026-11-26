#!/usr/bin/env bash
# The v2 self-play run (V2_PLAN.md section 8): v1's final model trained on with the v2 recipe.
#
#   nohup selfplay/run_v2.sh > /root/work/v2run.log 2>&1 &
#
#   1. selfplay/run_v2_forks.sh's checks (CHECK_ONLY): git pull, the environment library rebuilt, on every team pool the
#      hidden-information check, its control and determinism, then test_branch.py and test_damage.py; stops on a failure
#   2. train_selfplay.py into $OUT, until stopped (Ctrl-C / SIGTERM save the latest state first). Run again to resume: it
#      continues from $OUT/latest.pt. Evaluations every 30 minutes against selfplay_v1.pt (init) and w10000.
#
# The recipe, on top of v1's final settings (4,096 games x 16 turns, accumulation 3, learning rate x0.5, advantages capped
# at the 95th percentile and rescaled):
#   --value-all                     the value loss on every decision
#   --chunk 16 --batch-chunks 512   training sequences of 16 decisions (the same decisions per batch)
#   --damage-matrix                 M: every own Pokemon against every revealed opponent, both ways, as inputs
#   --new-value-head --value-layers 3 --value-warmup 30 --warmup-lr-mult 10
#                                   V: a new value head (3 x 512), trained alone for 30 iterations at 10x the learning
#                                   rate (the network, the damage projections and so the policy fixed) before the policy
#                                   trains
# The advantage filter stays v1's (the top half: --filter-quantile 0.5). Keeping 3/4 (0.25) was tried on 2026-11-25 and
# reverted: entropy rose 0.46 -> 0.54, and the run scored 48.5% +- 0.6 against the 250-iteration --value-all control.
# from selfplay/models/selfplay_v1.pt, the schedules continuing from v1's end (--start-iteration 307).
# Settings: OUT (default /root/work/v2run), PYTHON, V2_FLAGS (replaces the recipe), EXTRA_ARGS (appended).
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=${OUT:-/root/work/v2run}
PY=${PYTHON:-python}
V2_FLAGS=${V2_FLAGS:-"--games 4096 --turns 16 --chunk 16 --batch-chunks 512 --accum 3 --lr-scale 0.5 --adv-cap-quantile 0.95 --adv-rescale rms --start-iteration 307 --value-all --damage-matrix --new-value-head --value-layers 3 --value-warmup 30 --warmup-lr-mult 10"}
say() { echo "$(date +%H:%M:%S) run_v2: $*"; }

CHECK_ONLY=1 PYTHON="$PY" selfplay/run_v2_forks.sh
# a run folder holds one recipe: refuse to resume a run started with another (e.g. an aborted earlier attempt)
mkdir -p "$OUT"
if [ -f "$OUT/recipe.txt" ]; then
  [ "$(cat "$OUT/recipe.txt")" = "$V2_FLAGS" ] || { say "$OUT holds a run with another recipe ($(cat "$OUT/recipe.txt")): move it away, or set OUT=..."; exit 1; }
elif [ -f "$OUT/latest.pt" ]; then
  say "$OUT holds a run from before this script recorded its recipe: move it away (e.g. mv $OUT $OUT.old), or set OUT=..."; exit 1
else
  echo "$V2_FLAGS" > "$OUT/recipe.txt"
fi
[ -f "$OUT/latest.pt" ] && say "resuming from $OUT/latest.pt" || say "starting from selfplay/models/selfplay_v1.pt"
say "recipe: $V2_FLAGS ${EXTRA_ARGS:-}"
# shellcheck disable=SC2086
exec $PY selfplay/py/train_selfplay.py "$OUT" --init selfplay/models/selfplay_v1.pt $V2_FLAGS \
    --tables selfplay/data/tables --teams-a duel/teamset --teams-b selfplay/data/teams/hl_05_26/gen1ou ${EXTRA_ARGS:-}
