#!/usr/bin/env bash
# The v2 fork tests on the GPU machine, in one command (V2_PLAN.md section 7):
#
#   nohup selfplay/run_v2_forks.sh --wait > /root/work/v2_forks.log 2>&1 &
#
#   1. waits for any running training (--wait; without it, refuses to start next to one: one GPU, one run)
#   2. git pull; rebuilds the environment library (v2 changed env.zig: required)
#   3. checks:
#      - test_branch.py: the privileged labels and the counterfactual steps (CPU)
#      - a GPU smoke test: every variant for 2 iterations from the base state, into $WORK/smoke. Catches what only the GPU
#        shows (compilation with the new heads, memory, CUDA). Stops on any failure, before the long run.
#   4. the fork tests: each variant $ITERATIONS iterations from the base state, then checked and played against the base,
#      the control fork and the 1.3M reference. Results: $WORK/forks.md (a table, updated after each variant).
#
# Settings (environment variables):
#   BASE        the run state to fork from (default /root/work/selfplay/run/latest.pt: v1's final state)
#   WORK        the output folder (default /root/work/forks_v2)
#   VARIANTS    which fork_tests.py variants (default: the v2 ones; the E flag variants ran in v1's forks)
#   CONTROL     the control every variant is compared with (default /root/work/selfplay/fork_valueall/latest.pt: v1's
#               flag fork with --value-all, trained from the same base with exactly these shared settings, to iteration
#               11,300); CONTROL=none: train a control variant in this run instead
#   ITERATIONS  per fork (default: the control's own length, its iteration minus the base's, read from the two checkpoints,
#               so every comparison is equal-length; 1000 when CONTROL=none)
#   SKIP_PULL=1, SKIP_BUILD=1, SKIP_SMOKE=1   skip those steps
#   BASE_FLAGS  the forks' shared settings (default: v1's final ones plus --value-all, which won the v1 flag forks: 54.7% vs
#               v1's final model, against the control's 50.1%; every v2 variant adds its one change to these)
#   EXTRA_ARGS  more fork_tests.py options for the long run (e.g. "--eval-games 2000")
# Resumable: run it again and finished variants are not rerun.
set -euo pipefail
cd "$(dirname "$0")/.."
REPO=$(pwd)
BASE=${BASE:-/root/work/selfplay/run/latest.pt}
WORK=${WORK:-/root/work/forks_v2}
VARIANTS=${VARIANTS:-"H_oppact C_belief A_critic B_dice G_lookahead D_burnin D_chunk16"}
CONTROL=${CONTROL:-/root/work/selfplay/fork_valueall/latest.pt}
ITERATIONS=${ITERATIONS:-}
BASE_FLAGS=${BASE_FLAGS:-"--games 4096 --turns 16 --batch-chunks 1024 --accum 3 --lr-scale 0.5 --adv-cap-quantile 0.95 --adv-rescale rms --start-iteration 50 --value-all"}
PY=${PYTHON:-python}
say() { echo "$(date +%H:%M:%S) run_v2_forks: $*"; }

# 1. one run at a time on the GPU
if pgrep -f "train_selfplay.py" > /dev/null; then
  if [ "${1:-}" = "--wait" ]; then
    say "waiting for the running training to finish: $(pgrep -af train_selfplay.py | head -1 | cut -c1-120)"
    while pgrep -f "train_selfplay.py" > /dev/null; do sleep 60; done
    # (the v1 fork driver evaluates each fork after its training: let it finish too)
    while pgrep -f "selfplay/py/evaluate.py" > /dev/null; do sleep 30; done
    sleep 30
    if pgrep -f "train_selfplay.py" > /dev/null; then say "another training started meanwhile: run again with --wait"; exit 1; fi
  else
    say "a training is running ($(pgrep -af train_selfplay.py | head -1 | cut -c1-100)): wait for it, or pass --wait"
    exit 1
  fi
fi
[ -f "$BASE" ] || { say "no base state at $BASE (set BASE=...)"; exit 1; }
CTRL=()
if [ "$CONTROL" != "none" ]; then
  [ -f "$CONTROL" ] || { say "no control at $CONTROL (set CONTROL=..., or CONTROL=none to train one)"; exit 1; }
  CTRL=(--control "$CONTROL")
  case " $VARIANTS " in *" control "*) say "VARIANTS includes control but CONTROL is set: drop one"; exit 1;; esac
  read -r BASE_IT CTRL_IT < <($PY -c 'import sys, torch; print(*(torch.load(p, map_location="cpu", weights_only=False)["state"]["iteration"] for p in sys.argv[1:3]))' "$BASE" "$CONTROL")
  say "base at iteration $BASE_IT, control at iteration $CTRL_IT"
  if [ -z "$ITERATIONS" ]; then
    ITERATIONS=$((CTRL_IT - BASE_IT))
    [ "$ITERATIONS" -gt 0 ] || { say "the control is not ahead of the base: wrong CONTROL or BASE"; exit 1; }
    say "each fork runs $ITERATIONS iterations, the control's own length"
  fi
fi
ITERATIONS=${ITERATIONS:-1000}

# 2. the code and the environment library
if [ -z "${SKIP_PULL:-}" ]; then
  git pull --ff-only
  say "code: $(git log -1 --format='%h %s' | cut -c1-100)"
fi
if [ -z "${SKIP_BUILD:-}" ]; then
  ZIG=${ZIG:-$(ls -d /root/work/selfplay/zig-*/zig 2>/dev/null | head -1)}
  [ -n "$ZIG" ] || ZIG=$(command -v zig || true)
  [ -n "$ZIG" ] || { say "no Zig 0.16 found (set ZIG=/path/to/zig; selfplay/launch.py downloads one into WORK)"; exit 1; }
  (cd selfplay/zig && "$ZIG" build -Doptimize=ReleaseFast)
  say "environment library rebuilt ($ZIG)"
fi

# 3. checks
$PY selfplay/py/test_branch.py
say "environment checks passed"
FLAGS=(--base-flags "$BASE_FLAGS")
say "shared settings of every fork: $BASE_FLAGS"
if [ -z "${SKIP_SMOKE:-}" ]; then
  say "GPU smoke test: every variant for 2 iterations ($VARIANTS)"
  # shellcheck disable=SC2086
  $PY selfplay/py/fork_tests.py --base "$BASE" --work "$WORK/smoke" --iterations 2 --eval-games 40 --ref-games 20 \
      --variants $VARIANTS ${FLAGS[@]+"${FLAGS[@]}"}
  $PY - "$WORK/smoke" $VARIANTS <<'EOF'
import json, sys, os
work, names = sys.argv[1], sys.argv[2:]
recs = {json.loads(l)["variant"]: json.loads(l) for l in open(os.path.join(work, "forks.jsonl"))}
bad = []
for n in names:
    r = recs.get(n)
    if r is None:
        bad.append(f"{n}: no result")
    elif r.get("error") or r["run"].get("stopped") or r["run"].get("iterations", 0) < 2:
        bad.append(f"{n}: {r.get('error') or 'the run stopped or did not complete 2 iterations'} (see {work}/fork_{n}/train.log)")
if bad:
    print("SMOKE TEST FAILED:\n  " + "\n  ".join(bad))
    sys.exit(1)
print(f"smoke test passed: {len(names)} variants ran 2 iterations, saved and played")
EOF
fi

# 4. the fork tests
say "fork tests: $ITERATIONS iterations per variant ($VARIANTS) -> $WORK/forks.md"
# shellcheck disable=SC2086
say "control: ${CONTROL}"
$PY selfplay/py/fork_tests.py --base "$BASE" --work "$WORK" --iterations "$ITERATIONS" --variants $VARIANTS ${FLAGS[@]+"${FLAGS[@]}"} ${CTRL[@]+"${CTRL[@]}"} ${EXTRA_ARGS:-}
say "done: $WORK/forks.md"
