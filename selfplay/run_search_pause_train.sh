#!/usr/bin/env bash
# Gracefully pause v13 training (SIGTERM -> clean latest.pt save), run the full-GPU OOS search
# benchmark (v13p + 6 search variants vs base), and ALWAYS restart training on exit.
#
# Usage:
#   bash selfplay/run_search_pause_train.sh [EXTRA eval_oak_search.py ARGS...]
#
# Examples:
#   bash selfplay/run_search_pause_train.sh
#   bash selfplay/run_search_pause_train.sh --games 200 --budget 256
#   bash selfplay/run_search_pause_train.sh --variants oak_exmmd,spreek_robust_mmd --games 600
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

TRAIN_CFG="selfplay/configs/v13_oak_v3_adaptive.toml"
SEARCH_CKPT="/root/work/v13_pure_oak/rl/swa.pt"
OPPONENT="sp:selfplay/models/soup_second_half.pt"
OUT_LOG="/root/work/v13_pure_oak/search_oos_vs_base.log"
OUT_JSONL="/root/work/v13_pure_oak/search_oos_vs_base.jsonl"

PYTHON="$(command -v python || command -v python3 || true)"
[ -n "$PYTHON" ] || { echo "ERROR: no python or python3 found"; exit 1; }
[ -f "$SEARCH_CKPT" ] || { echo "ERROR: search checkpoint not found: $SEARCH_CKPT"; exit 1; }
[ -f "$TRAIN_CFG" ] || { echo "ERROR: training config not found: $TRAIN_CFG"; exit 1; }

export PYTHONUNBUFFERED=1
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export TORCHINDUCTOR_CACHE_DIR="/root/work/inductor_cache"
export TRITON_CACHE_DIR="/root/work/triton_cache"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"

say() { echo "$(date '+%F %T') [search-bench] $*"; }

# Resolve training output dir from TOML
TRAIN_OUT="$("$PYTHON" - "$TRAIN_CFG" <<'PY'
import sys, tomllib
with open(sys.argv[1], "rb") as f:
    raw = tomllib.load(f)
print(raw.get("paths", {}).get("out_dir", "/root/work/v13_oak_v2"))
PY
)"
TRAIN_RL_DIR="$TRAIN_OUT/rl"

RESTARTED=0
restart_training() {
  if [ "$RESTARTED" = "1" ]; then
    return
  fi
  RESTARTED=1
  say "Restarting training from $TRAIN_CFG (auto-resumes $TRAIN_RL_DIR/latest.pt)..."
  bash selfplay/launch_v13_vast.sh run "$TRAIN_CFG" || true
}
trap restart_training EXIT

# --------------------------------------------------------------------------- #
# 1. Gracefully Stop Training (SIGTERM saves latest.pt before exiting)
# --------------------------------------------------------------------------- #
PIDS="$(pgrep -f "train_v13_oak\.py ($TRAIN_RL_DIR|$TRAIN_OUT/distill)" || true)"
if [ -n "$PIDS" ]; then
  say "Sending SIGTERM to training ($PIDS) so it finishes current iter & saves latest.pt..."
  kill -TERM $PIDS 2>/dev/null || true
  for _ in $(seq 1 60); do
    if ! pgrep -f "train_v13_oak\.py ($TRAIN_RL_DIR|$TRAIN_OUT/distill)" >/dev/null 2>&1; then
      break
    fi
    sleep 1
  done
  if pgrep -f "train_v13_oak\.py ($TRAIN_RL_DIR|$TRAIN_OUT/distill)" >/dev/null 2>&1; then
    say "Training still alive after 60s -> forcing stop via launch_v13_vast.sh stop..."
    bash selfplay/launch_v13_vast.sh stop "$TRAIN_CFG"
  else
    say "Training stopped cleanly and saved latest.pt."
  fi
else
  say "No active training process found for $TRAIN_OUT (continuing to benchmark)."
fi

# Give CUDA driver a moment to release VRAM cleanly
sleep 2
nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader 2>/dev/null || true

# --------------------------------------------------------------------------- #
# 2. Ensure libpkrl.so is up-to-date (rebuilds if env.zig is newer, e.g. pkrl_tree_root_belief)
# --------------------------------------------------------------------------- #
LIB_SO="selfplay/zig/zig-out/lib/libpkrl.so"
if [ ! -f "$LIB_SO" ] || [ "selfplay/zig/src/env.zig" -nt "$LIB_SO" ]; then
  ZIG_BIN="${ZIG:-/root/work/deps/zig-x86_64-linux-0.16.0/zig}"
  if [ ! -x "$ZIG_BIN" ]; then
    ZIG_BIN="$(command -v zig || true)"
  fi
  [ -x "$ZIG_BIN" ] || { echo "ERROR: zig binary not found to rebuild $LIB_SO"; exit 1; }
  say "Rebuilding libpkrl.so (env.zig updated) using $ZIG_BIN..."
  (cd selfplay/zig && "$ZIG_BIN" build -Doptimize=ReleaseFast)
fi

# --------------------------------------------------------------------------- #
# 3. Run Full-GPU OOS Search Benchmark (v13p + belief-backed variants vs base)
# --------------------------------------------------------------------------- #
mkdir -p "$(dirname "$OUT_LOG")"
say "Starting full-GPU search benchmark -> log: $OUT_LOG | jsonl: $OUT_JSONL"
"$PYTHON" selfplay/py/eval_oak_search.py \
  --ckpt "$SEARCH_CKPT" \
  --opponent "$OPPONENT" \
  --variants belief \
  --games 400 \
  --eval-batch 4096 \
  --out-jsonl "$OUT_JSONL" \
  "$@" 2>&1 | tee -a "$OUT_LOG"

say "Search benchmark complete!"
# EXIT trap will now automatically restart training
