#!/usr/bin/env bash
# Standalone full-GPU OOS Search Benchmark for all 6 Round-5 (40-50ms/dec) search variants.
# DOES NOT start, stop, or touch any training process.
#
# Usage:
#   bash selfplay/run_search_bench.sh [EXTRA eval_oak_search.py ARGS...]
#
# Examples (default: v13_pure_oak/rl/swa.pt vs base soup_second_half.pt):
#   bash selfplay/run_search_bench.sh --no-plain
#
# Swap candidate model or opponent to test generality:
#   bash selfplay/run_search_bench.sh --opponent sp:selfplay/models/v11_swa.pt
#   bash selfplay/run_search_bench.sh --opponent self --variants r5_super_stack
#   bash selfplay/run_search_bench.sh --ckpt /root/work/v13_oak_v2/rl/swa.pt --opponent sp:selfplay/models/soup_second_half.pt
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

SEARCH_CKPT="${SEARCH_CKPT:-/root/work/v13_pure_oak/rl/swa.pt}"
if [ -z "${OPPONENT:-}" ]; then
  if [ -f "/root/work/v11/rl/swa.pt" ]; then
    OPPONENT="sp:/root/work/v11/rl/swa.pt"
    OPP_TAG="v11"
  else
    echo "WARNING: /root/work/v11/rl/swa.pt not found; falling back to base (soup_second_half.pt)"
    OPPONENT="sp:selfplay/models/soup_second_half.pt"
    OPP_TAG="base"
  fi
else
  OPP_TAG="custom"
fi
OUT_LOG="/root/work/v13_pure_oak/search_oos_vs_${OPP_TAG}.log"
OUT_JSONL="/root/work/v13_pure_oak/search_oos_vs_${OPP_TAG}.jsonl"

PYTHON="$(command -v python || command -v python3 || true)"
[ -n "$PYTHON" ] || { echo "ERROR: no python or python3 found"; exit 1; }
[ -f "$SEARCH_CKPT" ] || { echo "ERROR: search checkpoint not found: $SEARCH_CKPT"; exit 1; }

unset PYTORCH_ALLOC_CONF
export PYTHONUNBUFFERED=1
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export TORCHINDUCTOR_CACHE_DIR="/root/work/inductor_cache"
export TRITON_CACHE_DIR="/root/work/triton_cache"
mkdir -p "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "$(dirname "$OUT_LOG")"

say() { echo "$(date '+%F %T') [search-bench] $*"; }

# Ensure libpkrl.so is built and up-to-date (auto-rebuilds if env.zig is newer or missing)
LIB_SO="selfplay/zig/zig-out/lib/libpkrl.so"
if [ ! -f "$LIB_SO" ] || [ "selfplay/zig/src/env.zig" -nt "$LIB_SO" ]; then
  ZIG_BIN="${ZIG:-/root/work/deps/zig-x86_64-linux-0.16.0/zig}"
  if [ ! -x "$ZIG_BIN" ]; then
    ZIG_BIN="$(command -v zig || true)"
  fi
  if [ -x "$ZIG_BIN" ]; then
    say "Building libpkrl.so using $ZIG_BIN..."
    (cd selfplay/zig && "$ZIG_BIN" build -Doptimize=ReleaseFast)
  else
    say "Bootstrapping Zig + libpkrl.so via selfplay/launch.py..."
    "$PYTHON" selfplay/launch.py --work /root/work/deps --build-only
  fi
fi

nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader 2>/dev/null || true

say "Running Round-5 search variants vs $OPPONENT (40-50ms/dec) -> log: $OUT_LOG | jsonl: $OUT_JSONL"
"$PYTHON" selfplay/py/eval_oak_search.py \
  --ckpt "$SEARCH_CKPT" \
  --opponent "$OPPONENT" \
  --variants round5 \
  --games 400 \
  --eval-batch 4096 \
  --out-jsonl "$OUT_JSONL" \
  "$@" 2>&1 | tee -a "$OUT_LOG"

say "Search benchmark complete! (Training was NOT started.)"
