#!/usr/bin/env bash
# Why has the v2 run plateaued? A battery of diagnostics on the run's own snapshots, one hypothesis each; everything goes to
# $OUT/report.txt. Run with the training stopped (the GPU's memory; and clean timings). About 20-30 minutes.
#
#   nohup selfplay/run_v2_diagnostics.sh > /root/work/v2_diagnostics.log 2>&1 &
#
#   1. progress:     the latest EMA snapshot against the run's earlier ones (ema_1000 ... ema_6000) and selfplay_v1. Still
#                    beating its recent past = still learning (the score against v1 is just noisy); ~50% against the
#                    last few thousand iterations = a real plateau. Beating old snapshots but not v1 = cycling.
#   2. feature use:  the latest snapshot against itself with the damage matrix zeroed (@nodmg), without memory (@nomem),
#                    without the battle log (@nolog). Near 50% = the model ignores that input. v1: no memory -5.3, no log -11.5
#   3. teams:        the latest snapshot against selfplay_v1 on the training pools and on the 925 super-pool teams (never
#                    trained on). A much smaller edge on new teams = it learned the pool rather than the game.
#   4. gradient:     signal-to-noise per step, critical batch, policy/value interference, at ema_1000 and the latest
#                    (grad_diagnostics.py with v2's chunk 16 and --value-all). Signal shrinking = noise-limited.
#   5. luck:         how much of the advantage is luck, by |advantage| band (luck_diagnostics.py), at ema_1000 and the
#                    latest; v1's top 1%: R^2 0.59. Growing = the gradient increasingly fits luck.
# Settings: RUN (default /root/work/v2run), OUT (default /root/work/v2_diagnostics), GAMES (per match, default 2000),
# LADDER (default "1000 2000 3000 4000 5000 6000"), PYTHON, FORCE=1 (run next to a training).
set -euo pipefail
cd "$(dirname "$0")/.."
RUN=${RUN:-/root/work/v2run}
OUT=${OUT:-/root/work/v2_diagnostics}
GAMES=${GAMES:-2000}
LADDER=${LADDER:-"1000 2000 3000 4000 5000 6000"}
PY=${PYTHON:-python}
DIAG_ARGS=${DIAG_ARGS:-}
mkdir -p "$OUT"
R="$OUT/report.txt"
say() { echo "$(date +%H:%M:%S) $*" | tee -a "$R"; }
if [ -z "${FORCE:-}" ] && pgrep -f "train_selfplay.py" > /dev/null; then
  echo "a training is running: stop it first (or FORCE=1)"; exit 1
fi
LATEST_IT=$(ls "$RUN" | sed -n 's/^ema_\([0-9]*\)\.pt$/\1/p' | sort -n | tail -1)
[ -n "$LATEST_IT" ] || { echo "no ema_*.pt in $RUN"; exit 1; }
L="$RUN/ema_$LATEST_IT.pt"
V1=selfplay/models/selfplay_v1.pt
match() { $PY selfplay/py/evaluate.py "$@" --games "$GAMES" 2>&1 | tail -1 | tee -a "$R"; }
: > "$R"
say "diagnostics of $RUN: the latest snapshot is ema_$LATEST_IT ($GAMES games per match, +-$(python3 -c "print(round(50 / $GAMES ** 0.5 * 1.1, 1))"))"

say "== 1. progress: ema_$LATEST_IT against the run's earlier snapshots and selfplay_v1"
for it in $LADDER; do
  [ -f "$RUN/ema_$it.pt" ] && [ "$it" != "$LATEST_IT" ] && match "sp:$L" "sp:$RUN/ema_$it.pt"
done
match "sp:$L" "sp:$V1"

say "== 2. feature use: ema_$LATEST_IT against itself with an input removed (below 50% for the ablated side = the input matters)"
for opt in nodmg nomem nolog; do
  match "sp:$L@$opt" "sp:$L"
done

say "== 3. teams: ema_$LATEST_IT against selfplay_v1 on the training pools, then on the super pool (not trained on)"
match "sp:$L" "sp:$V1" --teams-a duel/teamset --teams-b selfplay/data/teams/hl_05_26/gen1ou
match "sp:$L" "sp:$V1" --teams-a selfplay/teams/superpool/gen1ou --teams-b selfplay/teams/superpool/gen1ou

say "== 4. gradient: signal-to-noise per step, critical batch, policy/value interference"
EARLY=""
[ -f "$RUN/ema_1000.pt" ] && [ "$LATEST_IT" != "1000" ] && EARLY="sp:$RUN/ema_1000.pt"
# shellcheck disable=SC2086
$PY selfplay/py/grad_diagnostics.py $EARLY "sp:$L" --chunk 16 --value-all --batch-chunks 64 --run-batch-chunks 1536 \
    --adv-cap-quantile 0.95 --adv-rescale rms --magnet 0.008 $DIAG_ARGS 2>&1 | grep -v "^  \[" | tee -a "$R"

say "== 5. luck in the advantages, by |advantage| band"
for c in $EARLY "sp:$L"; do
  # shellcheck disable=SC2086
  $PY selfplay/py/luck_diagnostics.py "$c" ${LUCK_ARGS:-} 2>&1 | grep -v "^  \[" | tee -a "$R"
done
say "done: $R"
