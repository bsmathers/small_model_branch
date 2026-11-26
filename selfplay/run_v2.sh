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
# Settings: OUT (default /root/work/v2run), PYTHON, V2_FLAGS (replaces the recipe), EXTRA_ARGS (appended),
#   FROM: a run folder whose latest.pt a new run starts from (continuing it: weights, optimizer, iteration count), instead
#         of selfplay_v1.pt;
#   RECIPE=v2b: the second stage, from /root/work/v2run's latest state into /root/work/v2run_b: the same recipe with the
#         teams 70% from the super pool (925 teams) and 30% from the metamon high-ladder pool (9,368), and the magnet
#         halved (--magnet-scale 0.5); the batch unchanged.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
V2_BASE="--games 4096 --turns 16 --chunk 16 --batch-chunks 512 --accum 3 --lr-scale 0.5 --adv-cap-quantile 0.95 --adv-rescale rms --start-iteration 307 --value-all --damage-matrix --new-value-head --value-layers 3 --value-warmup 30 --warmup-lr-mult 10"
if [ "${RECIPE:-v2}" = "v2b" ]; then
  OUT=${OUT:-/root/work/v2run_b}
  FROM=${FROM:-/root/work/v2run}
  V2_FLAGS=${V2_FLAGS:-"$V2_BASE --teams-a selfplay/teams/superpool/gen1ou --teams-b selfplay/data/teams/hl_05_26/gen1ou --share-a 0.7 --magnet-scale 0.5"}
fi
OUT=${OUT:-/root/work/v2run}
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
  if [ -n "${FROM:-}" ]; then
    [ -f "$FROM/latest.pt" ] || { say "no $FROM/latest.pt to start from"; rm -f "$OUT/recipe.txt"; exit 1; }
    cp "$FROM/latest.pt" "$OUT/latest.pt"
    say "starting from $FROM/latest.pt (its weights, optimizer and iteration count)"
  fi
fi
[ -f "$OUT/latest.pt" ] && say "resuming from $OUT/latest.pt" || say "starting from selfplay/models/selfplay_v1.pt"
say "recipe: $V2_FLAGS ${EXTRA_ARGS:-}"
# shellcheck disable=SC2086
# (the default tables and team pools first: the recipe's own --teams-a / --teams-b, coming after them, win)
exec $PY selfplay/py/train_selfplay.py "$OUT" --init selfplay/models/selfplay_v1.pt \
    --tables selfplay/data/tables --teams-a duel/teamset --teams-b selfplay/data/teams/hl_05_26/gen1ou $V2_FLAGS ${EXTRA_ARGS:-}
