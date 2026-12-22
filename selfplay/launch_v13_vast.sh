#!/usr/bin/env bash
# Production Vast.ai / Linux GPU launcher for v13 (OakRby5Model ~19.4M + clean oak Expected-SARSA PPO):
#   Architecture:
#     - 18-token Pre-RMSNorm SwiGLU Transformer (d=512, L=6, H=8, ff=1024, 64d species/move emb, 15-bucket SLP/REST)
#     - ALL v11/v12 Gen 1 physics (FLOATS=592, 6x6 damage/speed/races, K=16 set posterior, L200 crits, 3x11 ring)
#     - 2D pair_bias on 18x18 attention (~0.02M params, zero aux loss)
#     - L6 3-class W/D/L value head + Q.K policy + non-dueling Expected SARSA q_move/q_switch
#     - Gradient-budgeted Dual PP aux head (aux_trunk_scale=0.10, pp_w=0.08) + detached L6 belief head (0.00 trunk grad)
#   Training (clean oak recipe):
#     - Stage 0: 50-iter half-hearted distill from base (soup_second_half.pt) @ target_T=1.5 (override TEACHER=... or FROM_SCRATCH=1)
#     - Stage 1: 100% latest SP (optional POOL_FRAC), raw unnormalized A in [-2,+2], oak q_spread 50% filter,
#                kl_coef=0.10, attack_switch magnet clamp(0.05/i^0.3, 0.005, 0.10), AdamW (wd=0, fused, power decay),
#                per-iter EMA=0.98, TeamExp3 over 3-way 18.6k teams, live g_trunk(p,v,q,pp,bel) every 50 iters.
#
# Subcommands:
#   bash selfplay/launch_v13_vast.sh                   # start or resume (Stage 0 50-iter distill -> Stage 1 RL)
#   bash selfplay/launch_v13_vast.sh stage1            # jump straight to Stage 1 RL (uses distill/best.pt or INIT)
#   bash selfplay/launch_v13_vast.sh status            # show PID, GPU, eval history, and latest iters
#   bash selfplay/launch_v13_vast.sh stop              # SIGKILL train_v13_oak.py for $OUT
#   bash selfplay/launch_v13_vast.sh cooldown [ITERS]  # stop plateau, run sqrt cooldown (default 400) + auto SWA
#   bash selfplay/launch_v13_vast.sh swa [LAST_K]      # average last K (default 8) ema_*.pt -> $OUT/rl/swa.pt
#   bash selfplay/launch_v13_vast.sh eval [CKPT]       # 4,000-game plain eval (T=1 & T=0) vs v11, base, v1, w10000
set -euo pipefail

SCRIPT_PATH="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

unset PYTORCH_ALLOC_CONF
export PYTHONUNBUFFERED=1
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}

PYTHON=${PYTHON:-$(command -v python || command -v python3)}
[ -n "$PYTHON" ] || { echo "ERROR: no python or python3 found"; exit 1; }

# --------------------------------------------------------------------------- #
# 1. Vast.ai / NVMe Paths & Caches
# --------------------------------------------------------------------------- #
WORK_BASE="/root/work"
[ -w /root ] 2>/dev/null || WORK_BASE="$REPO_ROOT/.work"
OUT=${OUT:-$WORK_BASE/v13}
DEPS_DIR=${DEPS_DIR:-$WORK_BASE/deps}
export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-$WORK_BASE/inductor_cache}
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$WORK_BASE/triton_cache}
mkdir -p "$OUT" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"

DISTILL_DIR="$OUT/distill"
RL_DIR="$OUT/rl"
LOG=${LOG:-$OUT/vast.log}
BG=${BG:-1}

# --------------------------------------------------------------------------- #
# 2. v13 Architecture & Hyperparameters (override any via env vars)
# --------------------------------------------------------------------------- #
WIDTH=${WIDTH:-512}; LAYERS=${LAYERS:-6}; HEADS=${HEADS:-8}; FF=${FF:-1024}; EMB=${EMB:-64}
PAIR_BIAS=${PAIR_BIAS:-1}; Q_HEAD=${Q_HEAD:-1}; PP_AUX=${PP_AUX:-1}; BELIEF_HEAD=${BELIEF_HEAD:-1}
AUX_TRUNK_SCALE=${AUX_TRUNK_SCALE:-0.10}

BASE=${BASE:-selfplay/models/soup_second_half.pt}
V1=${V1:-selfplay/models/v1_ema_5500.pt}
W10000=${W10000:-selfplay/models/weights_10000.pt}

# Auto-detect best v11 checkpoint on Vast as an eval benchmark (Stage 0 defaults to BASE, not v11!)
V11_AUTO=""
if [ -f "$WORK_BASE/v11/rl/swa.pt" ]; then
  V11_AUTO="$WORK_BASE/v11/rl/swa.pt"
else
  V11_AUTO=$(ls -v "$WORK_BASE/v11/rl"/ema_[0-9]*.pt 2>/dev/null | tail -n 1 || true)
fi
V11_CKPT=${V11_CKPT:-$V11_AUTO}

# Recommend short 50-iter half-hearted distill from BASE (recurrent soup_second_half.pt); override via TEACHER=... or FROM_SCRATCH=1
TEACHER=${TEACHER:-$BASE}
INIT=${INIT:-}
FROM_SCRATCH=${FROM_SCRATCH:-0}

TEAMS_A=${TEAMS_A:-selfplay/teams/superpool/gen1ou}
TEAMS_B=${TEAMS_B:-selfplay/data/teams/hl_05_26/gen1ou}
TEAMS_C=${TEAMS_C:-selfplay/teams/strong_teams2/gen1ou}
SHARES=${SHARES:-1,1,1}

# Stage 0: 50-iter half-hearted distill from BASE (~10 min on RTX 3090)
DISTILL_ITERS=${DISTILL_ITERS:-50}
DISTILL_GAMES_SET=0; [ -n "${DISTILL_GAMES:-}" ] && DISTILL_GAMES_SET=1
DISTILL_GAMES=${DISTILL_GAMES:-6144}; DISTILL_TURNS=${DISTILL_TURNS:-32}; DISTILL_BS=${DISTILL_BS:-4096}
DISTILL_LR=${DISTILL_LR:-3e-4}; DISTILL_LR_MIN=${DISTILL_LR_MIN:-3e-5}
DISTILL_TEACHER_TEMP=${DISTILL_TEACHER_TEMP:-1.25}
DISTILL_TARGET_TEMP=${DISTILL_TARGET_TEMP:-1.5}
DISTILL_EVAL_TEMP=${DISTILL_EVAL_TEMP:-0.0}
DISTILL_GATE=${DISTILL_GATE:-0.480}; DISTILL_GATE_CONFIRM=${DISTILL_GATE_CONFIRM:-1}

# Stage 1: clean oak Expected-SARSA PPO
GAMES_SET=0; [ -n "${GAMES:-}" ] && GAMES_SET=1
GAMES=${GAMES:-6144}; TURNS=${TURNS:-32}; LANES=${LANES:-2}; THREADS=${THREADS:-0}; MAX_TURNS=${MAX_TURNS:-300}
MINIBATCH=${MINIBATCH:-12288}
MICROBATCH_SET=0; [ -n "${MICROBATCH:-}" ] && MICROBATCH_SET=1
MICROBATCH=${MICROBATCH:-4096}

OPT=${OPT:-adamw}; WEIGHT_DECAY=${WEIGHT_DECAY:-0.0}; MUON_LR_RATIO=${MUON_LR_RATIO:-0.5}
MAX_GRAD_NORM=${MAX_GRAD_NORM:-0.267}
LR_SCHEDULE=${LR_SCHEDULE:-oak}
LR_COEF=${LR_COEF:-0.003}; LR_DECAY=${LR_DECAY:-0.6}; LR_CEIL=${LR_CEIL:-3e-4}; LR_FLOOR=${LR_FLOOR:-5e-6}
SCHEDULE_DECISIONS=${SCHEDULE_DECISIONS:-5000000}

if [ "$FROM_SCRATCH" = "1" ] && [ -z "$INIT" ]; then
  START_STEP=${START_STEP:-1.0}
  LR_WARMUP=${LR_WARMUP:-0}
else
  START_STEP=${START_STEP:-50.0}
  LR_WARMUP=${LR_WARMUP:-15}
fi

MAGNET_KIND=${MAGNET_KIND:-attack_switch}
MAGNET_COEF=${MAGNET_COEF:-0.05}; MAGNET_DECAY=${MAGNET_DECAY:-0.3}
MAGNET_CEIL=${MAGNET_CEIL:-0.10}; MAGNET_FLOOR=${MAGNET_FLOOR:-0.005}; MAGNET_FIXED=${MAGNET_FIXED:--1.0}

CLIP=${CLIP:-0.20}; POLICY_COEF=${POLICY_COEF:-1.0}; VF_COEF=${VF_COEF:-1.0}
KL_COEF=${KL_COEF:-0.10}; Q_COEF=${Q_COEF:-1.0}; Q_TD_MIX=${Q_TD_MIX:-0.0}
PP_W=${PP_W:-0.08}; BEL_W=${BEL_W:-0.08}

GAMMA=${GAMMA:-0.9998}; TD_LAMBDA=${TD_LAMBDA:-0.60}; GAE_LAMBDA=${GAE_LAMBDA:-0.50}
TIMEOUT_LOSS=${TIMEOUT_LOSS:-1}; ADV_WINSOR=${ADV_WINSOR:-0.0}

ADV_FILT_MODE=${ADV_FILT_MODE:-q_spread}
Q_SPREAD_KEEP=${Q_SPREAD_KEEP:-0.50}; Q_SPREAD_FLOOR=${Q_SPREAD_FLOOR:-0.12}; Q_SPREAD_WARMUP=${Q_SPREAD_WARMUP:-15}
HT_TOP_FRAC=${HT_TOP_FRAC:-0.35}; HT_LOW_FRAC=${HT_LOW_FRAC:-0.25}
ADV_FILT_RATE=${ADV_FILT_RATE:-0.50}; ADV_FILT_THRESH=${ADV_FILT_THRESH:-0.0}

# Pure oak 100% latest self-play by default (set POOL_FRAC=0.15 for a light recent pool)
POOL_FRAC=${POOL_FRAC:-0.0}; POOL_SIZE=${POOL_SIZE:-8}; POOL_EVERY=${POOL_EVERY:-50}; POOL_SWITCH_EVERY=${POOL_SWITCH_EVERY:-2}

TEAM_EXP3=${TEAM_EXP3:-1}; TEAM_EXP3_GAMMA=${TEAM_EXP3_GAMMA:-0.20}
TEAM_EXP3_FLOOR=${TEAM_EXP3_FLOOR:-0.08}; TEAM_EXP3_TAU=${TEAM_EXP3_TAU:-200000}

EMA=${EMA:-0.98}
COOLDOWN_FROM=${COOLDOWN_FROM:-0}; COOLDOWN_ITERS=${COOLDOWN_ITERS:-400}
COOLDOWN_SAVE_EVERY=${COOLDOWN_SAVE_EVERY:-50}; STOP_AFTER_COOLDOWN=${STOP_AFTER_COOLDOWN:-1}; SWA_LAST=${SWA_LAST:-8}
ITERATIONS=${ITERATIONS:-100000}; SAVE_EVERY=${SAVE_EVERY:-100}
EVAL_EVERY=${EVAL_EVERY:-200}; EVAL_GAMES=${EVAL_GAMES:-2000}
LOG_GRAD_SPLIT_EVERY=${LOG_GRAD_SPLIT_EVERY:-50}
COMPILE=${COMPILE:-auto}; SEED=${SEED:-0}

say() { echo "$(date '+%F %T') [v13-vast] $*"; }

stop_running() {
  local pids
  pids=$(pgrep -f "train_v13_oak\.py ($RL_DIR|$DISTILL_DIR)" || true)
  if [ -n "$pids" ]; then
    echo "sending SIGKILL to v13 process ($pids)..."
    kill -KILL $pids 2>/dev/null || true
    sleep 1
  fi
}

# --------------------------------------------------------------------------- #
# 3. Utility Subcommands (always foreground, never daemonized)
# --------------------------------------------------------------------------- #
CMD="${1:-run}"
case "$CMD" in
  status)
    echo "=== OUT=$OUT ==="
    pgrep -af "train_v13_oak\.py ($RL_DIR|$DISTILL_DIR)" || echo "(no active v13 training process for $OUT)"
    nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader 2>/dev/null || true
    if [ -f "$RL_DIR/log.txt" ]; then
      echo "--- RL Eval History ---"
      grep "eval iter" "$RL_DIR/log.txt" | tail -n 20 || true
      echo "--- Latest RL Iterations ---"
      tail -n 5 "$RL_DIR/log.txt"
    elif [ -f "$DISTILL_DIR/log.txt" ]; then
      echo "--- Stage 0 Distillation ---"
      tail -n 10 "$DISTILL_DIR/log.txt"
    elif [ -f "$LOG" ]; then
      echo "--- Latest Log ($LOG) ---"
      tail -n 10 "$LOG"
    fi
    exit 0
    ;;
  stop)
    stop_running
    echo "stopped cleanly."
    exit 0
    ;;
  swa)
    K="${2:-$SWA_LAST}"
    say "building SWA checkpoint ($RL_DIR/swa.pt) from last $K ema_*.pt checkpoints..."
    exec "$PYTHON" selfplay/py/swa_ckpts.py "$RL_DIR/swa.pt" \
      --dir "$RL_DIR" --pattern "ema_*.pt" --last "$K" --overwrite
    ;;
  eval)
    DEPS_DIR="$DEPS_DIR" PYTHON="$PYTHON" bash selfplay/bootstrap.sh
    if [ "$TEAMS_C" != "none" ] && [ ! -d "$TEAMS_C" ]; then
      "$PYTHON" selfplay/py/fetch_strong_teams2.py || { TEAMS_C="none"; SHARES="1,1"; }
    fi
    CKPT="${2:-}"
    if [ -z "$CKPT" ]; then
      if [ -f "$RL_DIR/swa.pt" ]; then CKPT="$RL_DIR/swa.pt"
      elif [ -f "$RL_DIR/latest.pt" ]; then CKPT="$RL_DIR/latest.pt"
      else echo "ERROR: no $RL_DIR/swa.pt or $RL_DIR/latest.pt found"; exit 1
      fi
    fi
    EVAL_OPPS=()
    [ -n "$V11_CKPT" ] && [ -f "$V11_CKPT" ] && EVAL_OPPS+=(--opponent "v11=sp:$V11_CKPT")
    [ -f "$BASE" ] && EVAL_OPPS+=(--opponent "base=sp:$BASE")
    [ -f "$V1" ] && EVAL_OPPS+=(--opponent "v1=sp:$V1")
    [ -f "$W10000" ] && EVAL_OPPS+=(--opponent "w10000=pv:$W10000")
    EC="$TEAMS_C"; ES="$SHARES"
    if [ "$EC" = "none" ] || [ ! -d "$EC" ]; then EC="$TEAMS_A"; ES="1,1,0"; fi
    say "evaluating $CKPT (${EVAL_GAMES_FINAL:-4000} games per matchup, T=1.0 & T=0.0)..."
    exec "$PYTHON" selfplay/py/eval_v7_swa.py --ckpt "$CKPT" \
      --games "${EVAL_GAMES_FINAL:-4000}" --temps 1.0 0.0 \
      --teams-a "$TEAMS_A" --teams-b "$TEAMS_B" --teams-c "$EC" --shares "$ES" \
      "${EVAL_OPPS[@]}"
    ;;
  cooldown)
    CD_LEN="${2:-$COOLDOWN_ITERS}"
    stop_running
    [ -f "$RL_DIR/latest.pt" ] || { echo "ERROR: no $RL_DIR/latest.pt to cool down from"; exit 1; }
    CUR_IT=$("$PYTHON" - "$RL_DIR/latest.pt" <<'PY'
import sys, torch
ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
print(int(ck["state"]["iteration"]))
PY
)
    export COOLDOWN_FROM=$((CUR_IT + 1))
    export COOLDOWN_ITERS="$CD_LEN"
    export STOP_AFTER_COOLDOWN=1
    say "launching sqrt cooldown: iters $COOLDOWN_FROM..$((COOLDOWN_FROM + COOLDOWN_ITERS - 1)) -> auto SWA($SWA_LAST)"
    CMD="stage1"
    ;;
  stage1|run)
    ;;
  *)
    echo "Usage: bash selfplay/launch_v13_vast.sh [run|stage1|status|stop|cooldown [ITERS]|swa [LAST_K]|eval [CKPT]]"
    exit 1
    ;;
esac

# Detach into background by default on Vast (set BG=0 for foreground / tmux)
if [ "$BG" = "1" ] && [ -z "${_IN_BG:-}" ]; then
  if pgrep -f "train_v13_oak\.py ($RL_DIR|$DISTILL_DIR)" >/dev/null 2>&1; then
    echo "ERROR: v13 job is already running for $OUT (run 'OUT=$OUT bash selfplay/launch_v13_vast.sh status' or 'stop' first)"
    exit 1
  fi
  _IN_BG=1 nohup "$SCRIPT_PATH" "$CMD" >> "$LOG" 2>&1 &
  echo "started v13 in background (PID $!); follow: tail -f $LOG"
  echo "status check: OUT=$OUT bash selfplay/launch_v13_vast.sh status"
  exit 0
fi

if [ "$BG" != "1" ] && [ -z "${_LOG_TEE:-}" ]; then
  export _LOG_TEE=1
  exec > >(tee -a "$LOG") 2>&1
fi

# --------------------------------------------------------------------------- #
# 4. Hardware Probe & VRAM Auto-Tuning
# --------------------------------------------------------------------------- #
GPU_INFO=$("$PYTHON" - <<'PY'
import os, torch
cpus = os.cpu_count() or 2
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print(f"cuda|{p.name}|{p.total_memory / (1024**3):.1f}|{cpus}")
else:
    print(f"cpu|none|0.0|{cpus}")
PY
)
IFS='|' read -r DEV_TYPE GPU_NAME GPU_GB CPU_CNT <<< "$GPU_INFO"
say "host: dev=$DEV_TYPE gpu='$GPU_NAME' (${GPU_GB} GiB) cpus=$CPU_CNT | OUT=$OUT | DEPS_DIR=$DEPS_DIR"

if [ "$DEV_TYPE" = "cuda" ] && [ "$MICROBATCH_SET" = "0" ]; then
  GPU_INT=${GPU_GB%.*}
  if [ "$GPU_INT" -lt 18 ]; then
    MICROBATCH=2048; DISTILL_BS=2048
    [ "$GAMES_SET" = "0" ] && GAMES=4096
    [ "$DISTILL_GAMES_SET" = "0" ] && DISTILL_GAMES=4096
    say "detected <18 GiB GPU -> auto-tuned GAMES=$GAMES MICROBATCH=$MICROBATCH"
  else
    MICROBATCH=4096; DISTILL_BS=4096
    say "detected >=18 GiB GPU -> GAMES=$GAMES MINIBATCH=$MINIBATCH MICROBATCH=$MICROBATCH (lean 19.4M OakRby5Model)"
  fi
fi

# --------------------------------------------------------------------------- #
# 5. Stage -1: Bootstrap Zig + libpkrl (FLOATS=592) + Tables + Teams
# --------------------------------------------------------------------------- #
DEPS_DIR="$DEPS_DIR" PYTHON="$PYTHON" bash selfplay/bootstrap.sh

if [ "$TEAMS_C" != "none" ] && [ ! -d "$TEAMS_C" ]; then
  say "fetching strong_teams2 (8,294 Gen 1 OU ladder teams)..."
  "$PYTHON" selfplay/py/fetch_strong_teams2.py || {
    say "WARNING: fetch_strong_teams2 failed; falling back to 2-way teams"
    TEAMS_C="none"; SHARES="1,1"
  }
fi

ARCH_ARGS=(
  --d "$WIDTH" --layers "$LAYERS" --heads "$HEADS" --ff "$FF" --emb "$EMB"
  --aux-trunk-scale "$AUX_TRUNK_SCALE"
)
[ "$PAIR_BIAS" != "1" ] && ARCH_ARGS+=(--no-pair-bias)
[ "$Q_HEAD" != "1" ] && ARCH_ARGS+=(--no-q-head)
[ "$PP_AUX" != "1" ] && ARCH_ARGS+=(--no-pp-aux)
[ "$BELIEF_HEAD" != "1" ] && ARCH_ARGS+=(--no-belief-head)

# --------------------------------------------------------------------------- #
# 6. Stage 0: 50-iter Half-Hearted Distill from BASE -> $DISTILL_DIR/best.pt
# --------------------------------------------------------------------------- #
RL_INIT="$INIT"
if [ -f "$RL_DIR/latest.pt" ]; then
  IS_V13_CK=$("$PYTHON" - "$RL_DIR/latest.pt" <<'PY'
import sys, torch
ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
print("1" if ck.get("cfg", {}).get("arch") == "oak_rby5" else "0")
PY
)
  if [ "$IS_V13_CK" != "1" ]; then
    say "ERROR: $RL_DIR/latest.pt is NOT a v13 oak_rby5 checkpoint (check OUT=$OUT)"
    exit 1
  fi
  say "Stage 0 skipped: resuming v13 RL directly from $RL_DIR/latest.pt"
elif [ -n "$RL_INIT" ]; then
  [ -f "$RL_INIT" ] || { say "ERROR: INIT='$RL_INIT' not found"; exit 1; }
  say "Stage 0 skipped: starting v13 RL from INIT=$RL_INIT"
elif [ "$FROM_SCRATCH" = "1" ]; then
  say "Stage 0 skipped: starting v13 RL from scratch (FROM_SCRATCH=1)"
elif [ "$CMD" = "stage1" ] && [ -f "$DISTILL_DIR/best.pt" ]; then
  RL_INIT="$DISTILL_DIR/best.pt"
  say "Stage 0 skipped (stage1): starting from $RL_INIT"
elif [ -f "$DISTILL_DIR/gate_passed.json" ] && [ -f "$DISTILL_DIR/best.pt" ]; then
  RL_INIT="$DISTILL_DIR/best.pt"
  say "Stage 0 already complete (gate_passed.json); starting from $RL_INIT"
else
  [ -f "$TEACHER" ] || { say "ERROR: TEACHER='$TEACHER' not found"; exit 1; }
  say "Stage 0: half-hearted ${DISTILL_ITERS}-iter distill from $TEACHER (target_T=$DISTILL_TARGET_TEMP, gate=$DISTILL_GATE) -> $DISTILL_DIR"
  "$PYTHON" selfplay/py/train_v13_oak.py "$DISTILL_DIR" \
    --mode distill \
    --teacher "$TEACHER" \
    --tables selfplay/data/tables \
    --teams-a "$TEAMS_A" --teams-b "$TEAMS_B" --teams-c "$TEAMS_C" --shares "$SHARES" \
    ${ARCH_ARGS[@]+"${ARCH_ARGS[@]}"} \
    --games "$DISTILL_GAMES" --turns "$DISTILL_TURNS" --lanes "$LANES" --threads "$THREADS" --max-turns "$MAX_TURNS" \
    --microbatch "$DISTILL_BS" --optimizer "$OPT" --muon-lr-ratio "$MUON_LR_RATIO" \
    --distill-lr "$DISTILL_LR" --distill-lr-min "$DISTILL_LR_MIN" \
    --teacher-temp "$DISTILL_TEACHER_TEMP" --target-temp "$DISTILL_TARGET_TEMP" --eval-temp "$DISTILL_EVAL_TEMP" \
    --pp-w "$PP_W" --bel-w "$BEL_W" --ema "$EMA" \
    --iterations "$DISTILL_ITERS" --eval-every 25 --eval-games 2000 \
    --stop-score "$DISTILL_GATE" --stop-confirm "$DISTILL_GATE_CONFIRM" \
    --compile "$COMPILE" --seed "$SEED"
  RL_INIT="$DISTILL_DIR/best.pt"
  [ -f "$RL_INIT" ] || RL_INIT="$DISTILL_DIR/latest.pt"
  [ -f "$RL_INIT" ] || { say "ERROR: Stage 0 did not produce a checkpoint"; exit 1; }
fi

# --------------------------------------------------------------------------- #
# 7. Stage 1: v13 Clean oak Expected-SARSA PPO
# --------------------------------------------------------------------------- #
mkdir -p "$RL_DIR"

INIT_ARGS=()
[ -n "$RL_INIT" ] && [ ! -f "$RL_DIR/latest.pt" ] && INIT_ARGS+=(--init "$RL_INIT")

EVAL_ARGS=()
[ -n "$V11_CKPT" ] && [ -f "$V11_CKPT" ] && EVAL_ARGS+=(--eval-opponent "v11=sp:$V11_CKPT")
[ -f "$BASE" ] && EVAL_ARGS+=(--eval-opponent "base=sp:$BASE")
[ -f "$V1" ] && EVAL_ARGS+=(--eval-opponent "v1=sp:$V1")
[ -f "$W10000" ] && EVAL_ARGS+=(--eval-opponent "w10000=pv:$W10000")

EXTRA_ARGS=()
[ "$TIMEOUT_LOSS" = "0" ] && EXTRA_ARGS+=(--no-timeout-loss)
[ "$TEAM_EXP3" = "0" ] && EXTRA_ARGS+=(--no-team-exp3)
[ "$STOP_AFTER_COOLDOWN" = "1" ] && EXTRA_ARGS+=(--stop-after-cooldown)

say "Stage 1: starting/resuming v13 clean oak RL -> $RL_DIR"
say "  arch: d=$WIDTH L=$LAYERS H=$HEADS ff=$FF emb=$EMB pair_bias=$PAIR_BIAS qh=$Q_HEAD pp_aux=$PP_AUX@$AUX_TRUNK_SCALE bel_detach=$BELIEF_HEAD"
say "  rl:   opt=$OPT sched=$LR_SCHEDULE mb=$MINIBATCH/ub=$MICROBATCH kl=$KL_COEF vf=$VF_COEF q=$Q_COEF pp_w=$PP_W bel_w=$BEL_W filt=$ADV_FILT_MODE pool=$POOL_FRAC ema=$EMA"

"$PYTHON" selfplay/py/train_v13_oak.py "$RL_DIR" \
  --mode rl \
  ${INIT_ARGS[@]+"${INIT_ARGS[@]}"} \
  --tables selfplay/data/tables \
  --teams-a "$TEAMS_A" --teams-b "$TEAMS_B" --teams-c "$TEAMS_C" --shares "$SHARES" \
  ${ARCH_ARGS[@]+"${ARCH_ARGS[@]}"} \
  --games "$GAMES" --turns "$TURNS" --lanes "$LANES" --threads "$THREADS" --max-turns "$MAX_TURNS" \
  --optimizer "$OPT" --weight-decay "$WEIGHT_DECAY" --muon-lr-ratio "$MUON_LR_RATIO" \
  --minibatch "$MINIBATCH" --microbatch "$MICROBATCH" --max-grad-norm "$MAX_GRAD_NORM" \
  --lr-schedule "$LR_SCHEDULE" --start-step "$START_STEP" --schedule-decisions "$SCHEDULE_DECISIONS" \
  --lr-coef "$LR_COEF" --lr-decay "$LR_DECAY" --lr-ceil "$LR_CEIL" --lr-floor "$LR_FLOOR" --lr-warmup-iters "$LR_WARMUP" \
  --magnet-kind "$MAGNET_KIND" --magnet-coef "$MAGNET_COEF" --magnet-decay "$MAGNET_DECAY" \
  --magnet-ceil "$MAGNET_CEIL" --magnet-floor "$MAGNET_FLOOR" --magnet-fixed "$MAGNET_FIXED" \
  --clip "$CLIP" --policy-coef "$POLICY_COEF" --vf-coef "$VF_COEF" --kl-coef "$KL_COEF" \
  --q-coef "$Q_COEF" --q-td-mix "$Q_TD_MIX" --pp-w "$PP_W" --bel-w "$BEL_W" \
  --gamma "$GAMMA" --td-lambda "$TD_LAMBDA" --gae-lambda "$GAE_LAMBDA" --adv-winsor "$ADV_WINSOR" \
  --adv-filt-mode "$ADV_FILT_MODE" --q-spread-keep "$Q_SPREAD_KEEP" --q-spread-floor "$Q_SPREAD_FLOOR" --q-spread-warmup "$Q_SPREAD_WARMUP" \
  --ht-top-frac "$HT_TOP_FRAC" --ht-low-frac "$HT_LOW_FRAC" --adv-filt-rate "$ADV_FILT_RATE" --adv-filt-thresh "$ADV_FILT_THRESH" \
  --pool-frac "$POOL_FRAC" --pool-size "$POOL_SIZE" --pool-every "$POOL_EVERY" --pool-switch-every "$POOL_SWITCH_EVERY" \
  --team-exp3-gamma "$TEAM_EXP3_GAMMA" --team-exp3-floor "$TEAM_EXP3_FLOOR" --team-exp3-tau "$TEAM_EXP3_TAU" \
  --ema "$EMA" \
  --cooldown-from "$COOLDOWN_FROM" --cooldown-iters "$COOLDOWN_ITERS" --cooldown-save-every "$COOLDOWN_SAVE_EVERY" \
  --iterations "$ITERATIONS" --save-every "$SAVE_EVERY" \
  --eval-every "$EVAL_EVERY" --eval-games "$EVAL_GAMES" \
  --log-grad-split-every "$LOG_GRAD_SPLIT_EVERY" \
  ${EVAL_ARGS[@]+"${EVAL_ARGS[@]}"} \
  ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} \
  --compile "$COMPILE" --seed "$SEED"

if [ "$COOLDOWN_FROM" != "0" ] && [ "$STOP_AFTER_COOLDOWN" = "1" ]; then
  say "cooldown finished -> building SWA checkpoint ($RL_DIR/swa.pt, last $SWA_LAST ema_*.pt)..."
  "$PYTHON" selfplay/py/swa_ckpts.py "$RL_DIR/swa.pt" \
    --dir "$RL_DIR" --pattern "ema_*.pt" --last "$SWA_LAST" --overwrite
  say "DONE! SWA checkpoint saved to $RL_DIR/swa.pt"
fi
