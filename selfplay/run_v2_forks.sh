#!/usr/bin/env bash
# v2 smoke test: each v2 feature trained from v1's final weights (selfplay/models/selfplay_v1.pt) for 250 iterations, then
# its win rate against those starting weights. Then it STOPS: no further training.
#
#   nohup selfplay/run_v2_forks.sh > /root/work/v2_forks.log 2>&1 &
#
#   1. refuses to start next to a running training (one GPU, one run)
#   2. git pull; rebuilds the environment library (v2 changed env.zig: required); test_branch.py
#   3. for each feature: a fresh run from selfplay_v1.pt (iteration 0, fresh optimizer) for 250 iterations, then 4,000 games
#      against selfplay_v1.pt. Results: $WORK/forks.md (a table, updated after each feature).
#
# Settings (environment variables):
#   VARIANTS    the features (default: H_oppact C_belief A_critic B_dice G_lookahead D_burnin D_chunk16 K_cumulants M_damage V_newvalue)
#   ITERATIONS  per feature (default 250)
#   WORK        the output folder (default /root/work/forks_v2)
#   BASE        the starting weights (default selfplay/models/selfplay_v1.pt)
#   BASE_FLAGS  the settings every feature shares (default below: v1's final ones plus --value-all; the schedules start where
#               v1's ended, --start-iteration 307; no value-only warm-up)
#   SKIP_PULL=1, SKIP_BUILD=1
#   CHECK_ONLY=1  pull, rebuild and run the checks, then exit (selfplay/run_v2.sh runs them before the v2 run)
# Resumable: run it again and finished features are not rerun.
set -euo pipefail
cd "$(dirname "$0")/.."
REPO=$(pwd)
BASE=${BASE:-$REPO/selfplay/models/selfplay_v1.pt}
WORK=${WORK:-/root/work/forks_v2}
VARIANTS=${VARIANTS:-"H_oppact C_belief A_critic B_dice G_lookahead D_burnin D_chunk16 K_cumulants M_damage V_newvalue"}
ITERATIONS=${ITERATIONS:-250}
BASE_FLAGS=${BASE_FLAGS:-"--games 4096 --turns 16 --batch-chunks 1024 --accum 3 --lr-scale 0.5 --adv-cap-quantile 0.95 --adv-rescale rms --start-iteration 307 --value-warmup 0 --value-all"}
PY=${PYTHON:-python}
say() { echo "$(date +%H:%M:%S) run_v2_forks: $*"; }

if pgrep -f "train_selfplay.py" > /dev/null; then
  say "a training is running ($(pgrep -af train_selfplay.py | head -1 | cut -c1-100)): stop it first"; exit 1
fi
[ -f "$BASE" ] || { say "no weights at $BASE"; exit 1; }

# a work folder holds one set of results: refuse to mix in runs with other settings (e.g. an aborted earlier attempt)
SETTINGS="base=$BASE iterations=$ITERATIONS flags=$BASE_FLAGS"
if [ -n "${CHECK_ONLY:-}" ]; then
  :
elif [ -f "$WORK/settings.txt" ]; then
  [ "$(cat "$WORK/settings.txt")" = "$SETTINGS" ] || { say "$WORK holds runs with other settings: delete it, or set WORK=..."; exit 1; }
elif [ -n "$(ls -A "$WORK" 2>/dev/null)" ]; then
  say "$WORK has data from an earlier attempt: delete it (rm -rf $WORK), or set WORK=..."; exit 1
else
  mkdir -p "$WORK" && echo "$SETTINGS" > "$WORK/settings.txt"
fi

if [ -z "${SKIP_PULL:-}" ]; then
  git pull --ff-only
  say "code: $(git log -1 --format='%h %s' | cut -c1-100)"
fi
if [ -z "${SKIP_BUILD:-}" ]; then
  ZIG=${ZIG:-$(ls -d /root/work/selfplay/zig-*/zig 2>/dev/null | head -1)}
  [ -n "$ZIG" ] || ZIG=$(command -v zig || true)
  [ -n "$ZIG" ] || { say "no Zig 0.16 found (set ZIG=/path/to/zig)"; exit 1; }
  (cd selfplay/zig && "$ZIG" build -Doptimize=ReleaseFast)
  say "environment library rebuilt ($ZIG)"
fi
# no hidden information in the model's input: the engine's own check, on this machine's build, on every team pool
BENCH=selfplay/zig/zig-out/bin/pkrl-bench
TABLES=selfplay/data/tables
NT=$(nproc 2>/dev/null || sysctl -n hw.ncpu)
[ -x "$BENCH" ] || { say "no $BENCH (the environment build makes it)"; exit 1; }
for POOL in duel/teamset selfplay/data/teams/hl_05_26/gen1ou selfplay/teams/superpool/gen1ou; do
  [ -d "$POOL" ] || { say "no team pool $POOL"; exit 1; }
  # (leak: an observation that changes when only the opponent's hidden state changes, input or damage matrix: must be 0)
  OUT=$("$BENCH" leak 512 300 "$NT" "$TABLES" "$POOL" 2>&1 | grep "hidden information")
  read -r CHANGED TOTAL < <(echo "$OUT" | sed -E 's/.*: ([0-9]+) of ([0-9]+) observations.*/\1 \2/')
  if [ "$CHANGED" != "0" ] || [ "${TOTAL:-0}" -lt 10000 ]; then say "LEAK CHECK FAILED on $POOL: $OUT"; exit 1; fi
  # (control: a public change must show, or the check above proves nothing)
  OUT_C=$("$BENCH" leak-control 512 300 "$NT" "$TABLES" "$POOL" 2>&1 | grep "hidden information")
  read -r SEEN TOTAL_C < <(echo "$OUT_C" | sed -E 's/.*: ([0-9]+) of ([0-9]+) observations.*/\1 \2/')
  if [ $((SEEN * 100)) -lt $((TOTAL_C * 90)) ]; then say "LEAK CHECK CONTROL FAILED on $POOL (a public change did not show): $OUT_C"; exit 1; fi
  # (determinization, ExIt's search: the same sample from a game and from its hidden-altered twin; its control must differ)
  OUT_T=$("$BENCH" det-leak 256 200 "$NT" "$TABLES" "$POOL" 2>&1 | grep "determinization")
  read -r DIFF_T TOTAL_T < <(echo "$OUT_T" | sed -E 's/.*: ([0-9]+) of ([0-9]+) determinized.*/\1 \2/')
  if [ "$DIFF_T" != "0" ] || [ "${TOTAL_T:-0}" -lt 5000 ]; then say "DETERMINIZATION LEAK CHECK FAILED on $POOL: $OUT_T"; exit 1; fi
  # (determinism: the same seed and actions give the same buffers)
  OUT_D=$("$BENCH" check 256 300 "$NT" "$TABLES" "$POOL" 2>&1 | grep "determinism")
  case "$OUT_D" in "determinism: 0 of "*) ;; *) say "DETERMINISM CHECK FAILED on $POOL: $OUT_D"; exit 1;; esac
  say "leak check $POOL: $CHANGED of $TOTAL observations changed with the hidden state (control: $SEEN of $TOTAL_C); $OUT_D"
done
$PY selfplay/py/test_branch.py
$PY selfplay/py/test_damage.py
say "environment checks passed"
[ -n "${CHECK_ONLY:-}" ] && exit 0

say "each feature: $ITERATIONS iterations from $BASE, then played against it ($VARIANTS)"
say "shared settings: $BASE_FLAGS"
# shellcheck disable=SC2086
$PY selfplay/py/fork_tests.py --base "$BASE" --work "$WORK" --iterations "$ITERATIONS" --variants $VARIANTS \
    --base-flags "$BASE_FLAGS" ${EXTRA_ARGS:-}
say "done; stopped. Results: $WORK/forks.md (the 'vs base' column: the win rate against $BASE; 'vs control': against the control)"
cat "$WORK/forks.md"
