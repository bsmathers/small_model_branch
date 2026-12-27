#!/usr/bin/env bash
# End-to-end JEPA experiment runner:
#   1. Gracefully pauses v4 (`SIGTERM` so current iter saves latest.pt cleanly; SIGKILL fallback).
#   2. Runs Arm B: Offline counterfactual JEPA world model + strictly-public 1-ply search arena
#      on existing OakNano-1M control (`/root/work/oak_nano_1m/rl/ema_150.pt`).
#   3. Runs Arm A: Online K=2 SPR/EfficientZero/TD-MPC2 JEPA+PPO (`oak_nano_jepa.toml`, 250 iters).
#   4. Runs Arm C: Offline counterfactual JEPA world model + 1-ply search arena on Arm A's ema_250.pt.
#   5. Runs the on-policy & off-policy value diagnostic comparing Control vs Arm A (if diag script present).
#
# Usage (on Vast):
#   bash selfplay/run_jepa_experiment.sh
#   # Or in background with log:
#   nohup bash selfplay/run_jepa_experiment.sh > /root/work/oak_nano_jepa_exp.log 2>&1 &
#   tail -f /root/work/oak_nano_jepa_exp.log
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

unset PYTORCH_ALLOC_CONF
export PYTHONUNBUFFERED=1
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-/root/work/inductor_cache}
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-/root/work/triton_cache}

PYTHON=${PYTHON:-$(command -v python3 || command -v python)}
V4_RL_DIR="/root/work/v13_oak_v4_midgame/rl"
CTRL_CKPT="/root/work/oak_nano_1m/rl/ema_150.pt"
DISTILL_INIT="/root/work/oak_nano_1m/distill/best.pt"
JEPA_OUT="/root/work/oak_nano_jepa"
JEPA_CFG="selfplay/configs/oak_nano_jepa.toml"
OPP_CKPT="/root/work/v11/rl/swa.pt"

mkdir -p "$JEPA_OUT/rl" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"

say() { echo ""; echo "========================================================================"; echo "$(date '+%F %T') [JEPA-EXP] $*"; echo "========================================================================"; }

# 1. Gracefully pause v4 (wait up to 150s for current iter to finish & save latest.pt)
say "Step 1/4: Pausing v4 gracefully..."
V4_PIDS=$(pgrep -f "train_v13_oak\.py $V4_RL_DIR" || true)
if [ -n "$V4_PIDS" ]; then
  echo "Sending SIGTERM to v4 ($V4_PIDS) so current iteration saves latest.pt..."
  kill -TERM $V4_PIDS 2>/dev/null || true
  for _ in $(seq 1 150); do
    if ! pgrep -f "train_v13_oak\.py $V4_RL_DIR" >/dev/null 2>&1; then
      echo "v4 paused cleanly."
      break
    fi
    sleep 1
  done
  if pgrep -f "train_v13_oak\.py $V4_RL_DIR" >/dev/null 2>&1; then
    echo "v4 still running after 150s; falling back to launch_v13_vast.sh stop..."
    bash selfplay/launch_v13_vast.sh stop selfplay/configs/v13_oak_v4_stage2.toml
  fi
else
  echo "v4 is not currently running."
fi

# Ensure Zig / libpkrl / tables are ready
DEPS_DIR="/root/work/deps" PYTHON="$PYTHON" bash selfplay/bootstrap.sh

# 2. Arm B: Offline counterfactual JEPA world model + strictly-public 1-ply arena on Control ema_150.pt
say "Step 2/4 [Arm B]: Offline Counterfactual JEPA World Model on Control ($CTRL_CKPT)..."
if [ -f "$JEPA_OUT/armB_ctrl_jepa_wm.pt" ]; then
  echo "Arm B already completed ($JEPA_OUT/armB_ctrl_jepa_wm.pt exists); skipping to Arm A."
elif [ -f "$CTRL_CKPT" ]; then
  "$PYTHON" selfplay/py/train_jepa_search.py \
    --ckpt "$CTRL_CKPT" \
    --opp "$OPP_CKPT" \
    --out "$JEPA_OUT/armB_ctrl_jepa_wm.pt" \
    --pairs 4000 --mc-rollouts 16 --eval-games 1000
else
  echo "WARNING: $CTRL_CKPT not found; skipping Arm B."
fi

# 3. Arm A: Online K=2 SPR/EfficientZero/TD-MPC2 JEPA+PPO on OakNano-1M (250 iters)
say "Step 3/4 [Arm A]: Online JEPA+PPO ($JEPA_CFG, 250 iters)..."
INIT_ARG=()
if [ ! -f "$JEPA_OUT/rl/latest.pt" ]; then
  if [ -f "$DISTILL_INIT" ]; then
    INIT_ARG=(--init "$DISTILL_INIT")
  elif [ -f "$CTRL_CKPT" ]; then
    echo "Note: $DISTILL_INIT not found; initializing Arm A from $CTRL_CKPT."
    INIT_ARG=(--init "$CTRL_CKPT")
  fi
fi
"$PYTHON" selfplay/py/train_v13_oak.py "$JEPA_OUT/rl" \
  --config "$REPO_ROOT/$JEPA_CFG" --mode rl ${INIT_ARG[@]+"${INIT_ARG[@]}"}

# 4. Arm C: Offline counterfactual JEPA world model + 1-ply arena on Arm A's finished checkpoint
ARMA_CKPT="$JEPA_OUT/rl/ema_250.pt"
[ -f "$ARMA_CKPT" ] || ARMA_CKPT="$JEPA_OUT/rl/latest.pt"
say "Step 4/4 [Arm C]: Offline Counterfactual JEPA World Model on Arm A ($ARMA_CKPT)..."
"$PYTHON" selfplay/py/train_jepa_search.py \
  --ckpt "$ARMA_CKPT" \
  --opp "$OPP_CKPT" \
  --out "$JEPA_OUT/armC_arma_jepa_wm.pt" \
  --pairs 4000 --mc-rollouts 16 --eval-games 1000

say "JEPA EXPERIMENT COMPLETE!"
echo "Outputs:"
echo "  Arm B world model : $JEPA_OUT/armB_ctrl_jepa_wm.pt"
echo "  Arm A RL ckpts    : $JEPA_OUT/rl/ema_250.pt (logs: $JEPA_OUT/rl/log.txt)"
echo "  Arm C world model : $JEPA_OUT/armC_arma_jepa_wm.pt"
echo ""
echo "To relaunch v4:"
echo "  bash selfplay/launch_v13_vast.sh stage1 selfplay/configs/v13_oak_v4_stage2.toml"
echo "  tail -f /root/work/v13_oak_v4_midgame/vast.log"
