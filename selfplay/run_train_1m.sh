#!/usr/bin/env bash
# End-to-end Stage-0 200-step Distillation + Stage-1 ~1M-game RL + SWA + Final Eval runner
# for the two ~1.0M-parameter search-optimized Transformer students:
#   1. nano      -> selfplay/configs/oak_nano_1m.toml      (OakNano-1M, 1.04M params, 18-token L=5)
#   2. perceiver -> selfplay/configs/oak_perceiver_1m.toml (OakPerceiver-1M, 1.07M params, 18->4 latent core)
#   3. both      -> runs nano then perceiver sequentially
#
# By default, wipes each target working folder (/root/work/oak_nano_1m, /root/work/oak_perceiver_1m)
# clean before starting. Pass --resume to keep existing checkpoints instead.
#
# Usage:
#   bash selfplay/run_train_1m.sh both --bg --eval
#   bash selfplay/run_train_1m.sh nano --bg --eval
#   bash selfplay/run_train_1m.sh perceiver --teacher /root/work/v13_oak_v4_midgame/rl/ema_800.pt --bg --eval
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

PYTHON="$(command -v python || command -v python3 || true)"
[ -n "$PYTHON" ] || { echo "ERROR: no python or python3 found"; exit 1; }

TARGET="${1:-both}"
shift || true

TEACHER_OVERRIDE=""
RUN_EVAL=0
RUN_BG=0
DISTILL_ONLY=0
RL_ONLY=0
KEEP_EXISTING=0

while [ $# -gt 0 ]; do
  case "$1" in
    --teacher)
      TEACHER_OVERRIDE="${2:-}"
      [ -n "$TEACHER_OVERRIDE" ] || { echo "ERROR: --teacher requires a checkpoint path"; exit 1; }
      shift 2
      ;;
    --eval)
      RUN_EVAL=1
      shift
      ;;
    --bg)
      RUN_BG=1
      shift
      ;;
    --distill-only)
      DISTILL_ONLY=1
      shift
      ;;
    --rl-only)
      RL_ONLY=1
      shift
      ;;
    --resume)
      KEEP_EXISTING=1
      shift
      ;;
    -h|--help)
      sed -n '2,15p' "$0"
      exit 0
      ;;
    *)
      echo "ERROR: unknown argument '$1'"
      exit 1
      ;;
  esac
done

case "$TARGET" in
  nano)      CONFIGS=("selfplay/configs/oak_nano_1m.toml") ;;
  perceiver) CONFIGS=("selfplay/configs/oak_perceiver_1m.toml") ;;
  both)      CONFIGS=("selfplay/configs/oak_nano_1m.toml" "selfplay/configs/oak_perceiver_1m.toml") ;;
  *)
    echo "Usage: bash selfplay/run_train_1m.sh [nano|perceiver|both] [--teacher PATH] [--eval] [--bg] [--resume] [--distill-only|--rl-only]"
    exit 1
    ;;
esac

if [ -n "$TEACHER_OVERRIDE" ] && [ ! -f "$TEACHER_OVERRIDE" ]; then
  echo "ERROR: --teacher checkpoint not found: $TEACHER_OVERRIDE"
  exit 1
fi

if [ "$RUN_BG" = "1" ] && [ -z "${_TRAIN_1M_BG:-}" ]; then
  LOG_DIR="/root/work"
  [ -w "$LOG_DIR" ] || LOG_DIR="$REPO_ROOT/.work"
  mkdir -p "$LOG_DIR"
  BG_LOG="$LOG_DIR/train_1m_${TARGET}.log"
  ARGS=("$TARGET")
  [ -n "$TEACHER_OVERRIDE" ] && ARGS+=(--teacher "$TEACHER_OVERRIDE")
  [ "$RUN_EVAL" = "1" ] && ARGS+=(--eval)
  [ "$DISTILL_ONLY" = "1" ] && ARGS+=(--distill-only)
  [ "$RL_ONLY" = "1" ] && ARGS+=(--rl-only)
  [ "$KEEP_EXISTING" = "1" ] && ARGS+=(--resume)
  _TRAIN_1M_BG=1 nohup bash "$0" "${ARGS[@]}" > "$BG_LOG" 2>&1 &
  echo "started 1M training pipeline ($TARGET) in background (PID $!)"
  echo "  logs: tail -f $BG_LOG"
  exit 0
fi

say() { echo "$(date '+%F %T') [train-1m] $*"; }

for CFG in "${CONFIGS[@]}"; do
  [ -f "$CFG" ] || { echo "ERROR: config not found: $CFG"; exit 1; }

  eval "$("$PYTHON" - "$CFG" "$REPO_ROOT" <<'PY'
import os, shlex, sys, tomllib
p = tomllib.load(open(sys.argv[1], "rb")).get("paths", {})
out_d = str(p.get("out_dir", ""))
deps_d = str(p.get("deps_dir", "/root/work/deps"))
if out_d.startswith("/root") and not os.access("/root", os.W_OK):
    fb = os.path.join(sys.argv[2], ".work")
    out_d = out_d.replace("/root/work", fb, 1)
    deps_d = deps_d.replace("/root/work", fb, 1)
print(f"OUT_DIR={shlex.quote(out_d)}")
print(f"DEPS_DIR_CFG={shlex.quote(deps_d)}")
PY
)"

  # Safety check before wiping target working folder
  if [ -z "$OUT_DIR" ] || [ "$OUT_DIR" = "/" ] || [ "$OUT_DIR" = "/root" ] || [ "$OUT_DIR" = "/root/work" ]; then
    echo "ERROR: refusing to clean unsafe out_dir='$OUT_DIR'"
    exit 1
  fi

  # Stop any old process targeting this specific out_dir
  OLD_PIDS=$(pgrep -f "train_v13_oak\.py $OUT_DIR/(rl|distill)" || true)
  if [ -n "$OLD_PIDS" ]; then
    say "Stopping existing process for $OUT_DIR ($OLD_PIDS)..."
    kill -KILL $OLD_PIDS 2>/dev/null || true
    sleep 1
  fi

  if [ "$KEEP_EXISTING" != "1" ]; then
    say "Wiping target working folder: $OUT_DIR"
    rm -rf "$OUT_DIR"
    mkdir -p "$OUT_DIR"
  fi

  # Build a temporary foreground config (and apply optional --teacher / --rl-only overrides)
  TMP_CFG="$(mktemp /tmp/oak_1m_cfg.XXXXXX.toml)"
  trap '[ -n "${TMP_CFG:-}" ] && rm -f "$TMP_CFG"' EXIT
  "$PYTHON" - "$CFG" "$TMP_CFG" "$TEACHER_OVERRIDE" "$RL_ONLY" <<'PY'
import re, sys
src, dst, teacher, rl_only = sys.argv[1:]
txt = open(src, "r", encoding="utf-8").read()
txt = re.sub(r'(?m)^background\s*=\s*true\s*$', 'background = false', txt)
if teacher:
    txt = re.sub(r'(?m)^teacher\s*=\s*"[^"]*"\s*$', f'teacher = "{teacher}"', txt)
if rl_only == "1":
    txt = re.sub(r'(?m)^enabled\s*=\s*true\s*$', 'enabled = false', txt)
open(dst, "w", encoding="utf-8").write(txt)
PY

  if [ "$DISTILL_ONLY" = "1" ]; then
    say "Stage 0 distill-only: $CFG -> $OUT_DIR/distill"
    DEPS_DIR="$DEPS_DIR_CFG" PYTHON="$PYTHON" bash selfplay/bootstrap.sh
    mkdir -p "$OUT_DIR/distill"
    "$PYTHON" selfplay/py/train_v13_oak.py "$OUT_DIR/distill" --config "$TMP_CFG" --mode distill
  else
    say "Running Stage 0 (200-iter distill) + Stage 1 (~1M-game RL + cooldown + SWA) for $CFG..."
    bash selfplay/launch_v13_vast.sh run "$TMP_CFG"
    if [ "$RUN_EVAL" = "1" ]; then
      say "Running paired final eval (4000g, T=1 & T=0) for $CFG..."
      bash selfplay/launch_v13_vast.sh eval "" "$TMP_CFG"
    fi
  fi

  rm -f "$TMP_CFG"
  TMP_CFG=""
done

say "ALL DONE ($TARGET)."
