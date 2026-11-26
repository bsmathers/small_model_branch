#!/usr/bin/env bash
# Phase 0 of the ExIt plan: how much does a cheap depth-1 search (search_player.py) add over the plain network?
# Each configuration: the search player against the same network playing its own policy, GAMES games (+-~1.6 at 1,000).
# Phase 0 uses the true game state and the opponent's true policy (the ceiling: information the player does not have).
#   nohup selfplay/run_search_sweep.sh /root/work/v2run_b/ema_8300.pt > /root/work/search_sweep.log 2>&1 &
# Results: /root/work/search_sweep.txt. Runs next to a training (small batches; it slows the training somewhat).
set -euo pipefail
cd "$(dirname "$0")/.."
CK=${1:?usage: run_search_sweep.sh CHECKPOINT}
GAMES=${GAMES:-1000}
OUT=${OUT:-/root/work/search_sweep.txt}
PY=${PYTHON:-python}
: > "$OUT"
run() { $PY selfplay/py/search_player.py "$CK" --games "$GAMES" "$@" 2>&1 | tail -2 | tee -a "$OUT"; }
# the prior mode: how hard to push (eta), how many opponent replies (k), how many dice seeds
for eta in 0.03 0.05 0.1 0.2; do run --mode prior --k 4 --eta $eta; done
run --mode prior --k 2 --eta 0.05
run --mode prior --k 6 --eta 0.05
run --mode prior --k 4 --eta 0.05 --seeds 2
# the regularized equilibrium (the opponent reacts to the player's mix)
for eta in 0.05 0.1; do run --mode rnash --k 4 --eta $eta; done
echo "done: $OUT"
