#!/usr/bin/env bash
# ./selfplay/launch_v6_soup_v65.sh : stop v6 (if running), find the best v6 checkpoint / weight soup via
# soup_tournament.py, and launch v6.5 (launch_v65.sh) on top of the winner ($TOURNEY_OUT/best.pt).
#
# Starts itself in the background and returns; run it again after a stop or reboot to resume safely.
#   -1. Stop any running launch_v6.sh / train_v6.py cleanly so latest.pt is saved and the GPU is free.
#    0. Run bootstrap.sh + fetch_strong_teams2.py (ensures libpkrl.so, tables, hl_05_26, strong_teams2).
#    1. Run selfplay/py/soup_tournament.py on $V6_RL -> $TOURNEY_OUT/best.pt (resumable via matches.jsonl;
#       skipped if best.pt and summary.json already exist unless FORCE_TOURNEY=1).
#    2. Hand off to ./selfplay/launch_v65.sh with TEACHER=$TOURNEY_OUT/best.pt TEACHER_NAME=soup (all v6.5
#       env overrides such as OUT, LR_MAX, COOLDOWN_FROM, etc. are passed through).
#
# Subcommands forwarded directly to launch_v65.sh (once $TOURNEY_OUT/best.pt exists):
#   ./selfplay/launch_v6_soup_v65.sh stage1
#   ./selfplay/launch_v6_soup_v65.sh cooldown [ITERS]
#   ./selfplay/launch_v6_soup_v65.sh swa [LAST_K]
#
# Follow: tail -f $LOG (and $OUT/distill/log.txt, $OUT/rl/log.txt once v6.5 starts)

V6_RL=${V6_RL:-/root/work/v6/rl}
TOURNEY_OUT=${TOURNEY_OUT:-/root/work/v6/soup_tourney}
OUT=${OUT:-/root/work/v65}
TEACHER_NAME=${TEACHER_NAME:-soup}

DEPS_DIR=${DEPS_DIR:-/root/work/v5/deps}
if [ ! -d "$DEPS_DIR" ] && [ -d /root/work/v6/deps ]; then
  DEPS_DIR=/root/work/v6/deps
fi
[ -d "$DEPS_DIR" ] || DEPS_DIR="$OUT/deps"

STOP_V6=${STOP_V6:-1}
FORCE_TOURNEY=${FORCE_TOURNEY:-0}
V5_ANCHOR=${V5_ANCHOR:-}
STRIDE=${STRIDE:-200}
SCREEN_GAMES=${SCREEN_GAMES:-400}
FINAL_GAMES=${FINAL_GAMES:-2000}
H2H_GAMES=${H2H_GAMES:-1000}
FINALISTS=${FINALISTS:-4}
TOURNEY_TEMP=${TOURNEY_TEMP:-1.0}
TOURNEY_SEED=${TOURNEY_SEED:-777}
EXTRA_CKPTS=${EXTRA_CKPTS:-}
TOURNEY_ARGS=${TOURNEY_ARGS:-}

PYTHON=${PYTHON:-$(command -v python || command -v python3)}
LOG=${LOG:-$OUT/v6_soup_v65.log}

mkdir -p "$OUT"

# Forward v6.5 subcommands directly so launch_v65.sh's foreground pre-hooks run cleanly.
if [ -z "${BG:-}" ]; then
  case "${1:-}" in
    stage1|cooldown|swa)
      [ -f "$TOURNEY_OUT/best.pt" ] || { echo "no $TOURNEY_OUT/best.pt yet; run without arguments first"; exit 1; }
      cd "$(dirname "$0")/.."
      export TEACHER="$TOURNEY_OUT/best.pt" TEACHER_NAME OUT DEPS_DIR PYTHON
      exec ./selfplay/launch_v65.sh "$@"
      ;;
  esac
fi

[ -z "${BG:-}" ] && { BG=1 nohup "$0" "$@" >> "$LOG" 2>&1 & echo "started; follow: tail -f $LOG"; exit; }
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
say() { echo "$(date '+%F %T') $*"; }

# -1. Stop any running v6 trainer cleanly so it saves latest.pt and frees GPU memory.
if [ "$STOP_V6" = "1" ]; then
  for p in $(pgrep -f "launch_v6\.sh" || true); do
    [ "$p" != "$$" ] && kill -TERM "$p" 2>/dev/null || true
  done
  for pat in "distill_v6\.py" "train_v6\.py"; do
    pids=$(pgrep -f "$pat" || true)
    if [ -n "$pids" ]; then
      say "stopping running v6 ($pat: $pids)..."
      kill -TERM $pids 2>/dev/null || true
      while pgrep -f "$pat" >/dev/null 2>&1; do sleep 2; done
    fi
  done
fi

# 0. Ensure libpkrl, tables, hl_05_26, and strong_teams2 exist before running the tournament.
DEPS_DIR="$DEPS_DIR" PYTHON="$PYTHON" ./selfplay/bootstrap.sh || { say "bootstrap failed"; exit 1; }
"$PYTHON" selfplay/py/fetch_strong_teams2.py || { say "fetch_strong_teams2 failed"; exit 1; }

# 1. Identify the best v6 checkpoint or weight soup via soup_tournament.py (resumable via matches.jsonl).
if [ "$FORCE_TOURNEY" != "1" ] && [ -f "$TOURNEY_OUT/best.pt" ] && [ -f "$TOURNEY_OUT/summary.json" ]; then
  say "soup tournament already complete: reusing $TOURNEY_OUT/best.pt (set FORCE_TOURNEY=1 to re-run)"
else
  [ -d "$V6_RL" ] || { say "missing v6 checkpoint dir $V6_RL (set V6_RL=...)"; exit 1; }
  ANCHOR_ARGS=()
  if [ "${V5_ANCHOR:-}" = "none" ]; then
    :
  elif [ -n "$V5_ANCHOR" ]; then
    ANCHOR_ARGS+=(--anchor "$V5_ANCHOR")
  elif [ -f /root/work/v5/rl/ema_4000.pt ]; then
    ANCHOR_ARGS+=(--anchor "v5=sp:/root/work/v5/rl/ema_4000.pt")
  else
    LATEST_V5=$(ls -v /root/work/v5/rl/ema_[0-9]*.pt 2>/dev/null | tail -n 1 || true)
    if [ -n "$LATEST_V5" ] && [ -f "$LATEST_V5" ]; then
      ANCHOR_ARGS+=(--anchor "v5=sp:$LATEST_V5")
    elif [ -f /root/work/v5/rl/latest.pt ]; then
      ANCHOR_ARGS+=(--anchor "v5=sp:/root/work/v5/rl/latest.pt")
    fi
  fi
  EXTRA_ARGS=()
  for ck in $EXTRA_CKPTS; do
    EXTRA_ARGS+=(--extra "$ck")
  done
  say "running soup_tournament on $V6_RL -> $TOURNEY_OUT (stride=$STRIDE screen=$SCREEN_GAMES final=$FINAL_GAMES h2h=$H2H_GAMES)"
  # shellcheck disable=SC2086
  "$PYTHON" selfplay/py/soup_tournament.py "$V6_RL" --out "$TOURNEY_OUT" \
    --stride "$STRIDE" \
    --screen-games "$SCREEN_GAMES" --final-games "$FINAL_GAMES" --h2h-games "$H2H_GAMES" \
    --finalists "$FINALISTS" --temperature "$TOURNEY_TEMP" --seed "$TOURNEY_SEED" \
    ${ANCHOR_ARGS[@]+"${ANCHOR_ARGS[@]}"} \
    ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} \
    $TOURNEY_ARGS || { say "soup_tournament failed"; exit 1; }
  [ -f "$TOURNEY_OUT/best.pt" ] || { say "soup_tournament finished without $TOURNEY_OUT/best.pt"; exit 1; }
fi

# 2. Run v6.5 (Stage 0 Born-Again DAgger -> Stage 1 WSD PPO -> Cooldown + SWA) on top of the winner.
say "handing off to launch_v65.sh with TEACHER=$TOURNEY_OUT/best.pt TEACHER_NAME=$TEACHER_NAME -> $OUT"
BG=1 SKIP_SETUP=1 TEACHER="$TOURNEY_OUT/best.pt" TEACHER_NAME="$TEACHER_NAME" \
  OUT="$OUT" DEPS_DIR="$DEPS_DIR" PYTHON="$PYTHON" \
  exec ./selfplay/launch_v65.sh
