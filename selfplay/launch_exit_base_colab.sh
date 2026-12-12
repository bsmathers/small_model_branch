#!/usr/bin/env bash
# Single-command Pure-ExIt launcher starting from SOFTENED soup_second_half.pt (base, ~50% strength)
# with an enforced batch-mean entropy lower bound so searchability (+50-70 Elo) stays alive!
#
# Pipeline:
#   Stage -1 : Bootstrap Zig 0.16 + libpkrl.so + tables + hl_05_26 + strong_teams2 (cached on /content/deps)
#   Stage  0 : Softened distillation from selfplay/models/soup_second_half.pt (target_temp=2.25 lifts
#              target H from 0.25 -> ~0.46, landing stateless LoxiasModel at H ~ 0.55-0.65 while matching
#              base at T=0; gates on T=0 >= 48.5% vs base, ~20-30 min on Colab L4)
#   Stage  1 : Pure ExIt (pdeep_qre Depth-2, VALUE_SCALE=60, enforced batch-mean entropy floor H >= 0.48
#              with ENTROPY_FLOOR_W=2.0, PFSP anchors base/v1/w10000, eval + litmus every 50 iters)
#
# Usage:
#   bash selfplay/launch_exit_base_colab.sh                 # start or resume full pipeline
#   bash selfplay/launch_exit_base_colab.sh stage1          # skip remaining Stage 0 early -> Stage 1
#   bash selfplay/launch_exit_base_colab.sh cooldown [400]  # WSD LR cooldown + automatic SWA
#   bash selfplay/launch_exit_base_colab.sh swa [8]         # build swa.pt from last K ema_*.pt
#   bash selfplay/launch_exit_base_colab.sh eval [CKPT]     # 4000-game plain eval vs base, v1, w10000
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

if [ -z "${OUT:-}" ]; then
  if [ -d /content/drive/MyDrive ]; then
    export OUT="/content/drive/MyDrive/metamon_exit/base_soft_qre"
  elif [ -d /content ]; then
    export OUT="/content/metamon_exit/base_soft_qre"
  else
    export OUT="$(cd "$SCRIPT_DIR/.." && pwd)/runs/exit_base_soft_qre"
  fi
fi

# Stage 0: Softened distillation from soup_second_half.pt (preserves exact argmax, restores wide entropy!)
export TEACHER="${TEACHER:-selfplay/models/soup_second_half.pt}"
export TEACHER_NAME="${TEACHER_NAME:-base}"
export DISTILL_TARGET_TEMP="${DISTILL_TARGET_TEMP:-2.25}"
export DISTILL_TEACHER_TEMP="${DISTILL_TEACHER_TEMP:-1.35}"
export DISTILL_EVAL_TEMP="${DISTILL_EVAL_TEMP:-0.0}"
export GATE="${GATE:-0.485}"
export GATE_CONFIRM="${GATE_CONFIRM:-2}"
export DISTILL_ITERS="${DISTILL_ITERS:-150}"

# Stage 1: Depth-2 pdeep_qre Pure ExIt + Enforced Batch-Mean Entropy Lower Bound (H >= 0.48)
export SEARCH_PRESET="${SEARCH_PRESET:-pdeep_qre}"
export PDEEP_DEPTH="${PDEEP_DEPTH:-2}"
export DEPTH_RAMP_ITER="${DEPTH_RAMP_ITER:-0}"
export QRE_ALPHA="${QRE_ALPHA:-0.40}"
export VALUE_SCALE="${VALUE_SCALE:-60.0}"
export ENTROPY_FLOOR="${ENTROPY_FLOOR:-0.48}"
export ENTROPY_FLOOR_W="${ENTROPY_FLOOR_W:-2.0}"
export FAST_TEMP="${FAST_TEMP:-0.65}"
export FAST_DIR_EPS="${FAST_DIR_EPS:-0.05}"
export SEARCH_TEMP="${SEARCH_TEMP:-0.75}"
export EVAL_EVERY="${EVAL_EVERY:-50}"
export SAVE_EVERY="${SAVE_EVERY:-50}"

exec bash "$SCRIPT_DIR/launch_exit_colab.sh" "$@"
