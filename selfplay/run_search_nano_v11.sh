#!/usr/bin/env bash
# Standalone full-GPU 100x-200x Search Benchmark: OakNano-1M (+ GPU-parallel search) vs v11 (LoxiasModel, T=0).
# DOES NOT start, stop, or touch any training process.
#
# Suite (`nano_v11`, 8 GPU-parallel high-budget variants + plain_T0 / plain_T1):
#   1. nano_r5_bayes_100x       : R5 Bayes-LCB Ataraxos scaled 100x (W=32, B=25,600, R=2, D=4)
#   2. nano_r5_epistemic_100x   : R5 Epistemic-LCB + quiesce_v2 + info_hide scaled 100x (W=32, B=25,600, D=4)
#   3. nano_r5_bayes_200x       : 200x budget deeper Ataraxos (W=32, B=51,200, R=3 SH, D=5)
#   4. nano_d2_parallel_nash    : Exhaustive D1 x top-4x4 D2 GPU-parallel matrix tree + exact backward reg-Nash
#   5. nano_d2_epistemic_tree   : Depth-2 GPU-parallel tree + 1-step quiesce_v2 + Dual-POV Epistemic LCB + reg-Nash
#   6. nano_d1_parallel_rollout : Exact D1 branching + bandit subtree pruning -> 25.6k parallel D=3 subtree rollouts
#   7. nano_batched_puct_vl     : 32-wave x 800-leaf GPU-batched simultaneous-move PUCT-MCTS with virtual loss (D=6)
#   8. nano_gumbel_sh_100x      : 3-round parallel Gumbel Sequential Halving + online opponent best-response (25.6k)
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
