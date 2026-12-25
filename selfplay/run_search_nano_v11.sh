#!/usr/bin/env bash
# Standalone full-GPU 100x-200x Search Benchmark: OakNano-1M (+ GPU-parallel search) vs v11 (LoxiasModel, T=0).
# DOES NOT start, stop, or touch any training process.
#
# Suite (`nano_v11`, 6 GPU-parallel 10,000+-leaf & <=65ms/dec variants + plain_T0 / plain_T1):
#   1. nano_d3_expectimax_10k : 100%-vectorized Depth-3 Expectimax tree (~10k-14k leaves, ~14k evals, ~20-30ms/dec)
#   2. nano_d3_epistemic_10k  : Depth-3 Expectimax tree + Dual-POV Epistemic LCB (~10k-14k leaves, ~30-45ms/dec)
#   3. nano_d2_expectimax_16k : Wide Depth-2 Expectimax tree (~12k-20k leaves, quiesce_v2 + Epistemic LCB, ~22-35ms/dec)
#   4. nano_d1_sub_d3_10k     : Exact D1 branching + bandit reply pruning -> 10,240 D=2 sub-rollouts (3-ply, ~35-50ms/dec)
#   5. nano_ataraxos_d2_10k   : R5 Bayes-v2 SH Ataraxos (W=32, B=10,240, R=2, D=2, ~35-48ms/dec)
#   6. nano_ataraxos_d3_10k   : R5 Bayes-v2 SH Ataraxos (W=32, B=10,240, R=2, D=3, ~50-65ms/dec)
#
# Quick 15-second speed check across all 6 variants before full benchmark:
#   bash selfplay/run_search_nano_v11.sh --bench-speed
#
# Usage:
#   bash selfplay/run_search_nano_v11.sh                          # default: 200 paired games, 32k GPU batch
#   bash selfplay/run_search_nano_v11.sh --games 400              # 400 paired games
#   bash selfplay/run_search_nano_v11.sh --variants nano_d2_parallel_nash,nano_r5_bayes_100x
#   SEARCH_CKPT=/root/work/oak_nano_1m/distill/best.pt bash selfplay/run_search_nano_v11.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

if [ -z "${SEARCH_CKPT:-}" ]; then
  if [ -f "/root/work/oak_nano_1m/rl/ema_150.pt" ]; then
    SEARCH_CKPT="/root/work/oak_nano_1m/rl/ema_150.pt"
  elif [ -f "/root/work/oak_nano_1m/rl/swa.pt" ]; then
    SEARCH_CKPT="/root/work/oak_nano_1m/rl/swa.pt"
  elif [ -f "/root/work/oak_nano_1m/rl/latest.pt" ]; then
    SEARCH_CKPT="/root/work/oak_nano_1m/rl/latest.pt"
  elif [ -f "/root/work/oak_nano_1m/distill/best.pt" ]; then
    SEARCH_CKPT="/root/work/oak_nano_1m/distill/best.pt"
  else
    echo "ERROR: no OakNano-1M checkpoint found under /root/work/oak_nano_1m/ (set SEARCH_CKPT=... to override)"
    exit 1
  fi
fi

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

OUT_LOG="/root/work/oak_nano_1m/search_nano_vs_${OPP_TAG}.log"
OUT_JSONL="/root/work/oak_nano_1m/search_nano_vs_${OPP_TAG}.jsonl"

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

say() { echo "$(date '+%F %T') [nano-search] $*"; }

# Ensure libpkrl.so is built with pkrl_set_skip_tree_damage (auto-rebuilds if env.zig is newer or missing)
LIB_SO="selfplay/zig/zig-out/lib/libpkrl.so"
if [ ! -f "$LIB_SO" ] || [ "selfplay/zig/src/env.zig" -nt "$LIB_SO" ]; then
  ZIG_BIN="${ZIG:-/root/work/deps/zig-x86_64-linux-0.16.0/zig}"
  if [ ! -x "$ZIG_BIN" ]; then
    ZIG_BIN="$(command -v zig || true)"
  fi
  if [ -x "$ZIG_BIN" ]; then
    say "Rebuilding libpkrl.so (skip_tree_damage fast path) using $ZIG_BIN..."
    (cd selfplay/zig && "$ZIG_BIN" build -Doptimize=ReleaseFast)
  else
    say "Bootstrapping Zig + libpkrl.so via selfplay/launch.py..."
    "$PYTHON" selfplay/launch.py --work /root/work/deps --build-only
  fi
fi

nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv,noheader 2>/dev/null || true

say "Running OakNano-1M ($SEARCH_CKPT) 100x-200x GPU-parallel search suite vs $OPPONENT"
say "  log: $OUT_LOG | jsonl: $OUT_JSONL"
"$PYTHON" selfplay/py/eval_oak_search.py \
  --ckpt "$SEARCH_CKPT" \
  --opponent "$OPPONENT" \
  --variants nano_v11 \
  --games 200 \
  --eval-batch 32768 \
  --max-rollouts 65536 \
  --log-every 1 \
  --log-secs 15 \
  --out-jsonl "$OUT_JSONL" \
  "$@" 2>&1 | tee "$OUT_LOG"

say "OakNano-1M search benchmark complete! (Training was NOT started.)"
