#!/usr/bin/env bash
# Production Vast.ai / Linux GPU launcher for v11:
#   - All v10 Lever-2 architecture (~17.6M SwiGLU + Pre-RMSNorm + QK-Norm + Q.K policy + CLS-only leaf path)
#   - v11 Gen 1 Hand-Made Features & Set-Guess Priors (--gen1-priors):
#       * True opp_act_mask fix everywhere (opp slots in rnative.zig are species-sorted, not active-first!)
#       * Shared S_6 opponent role symmetry + true active opponent token in matchup-query pol_q
#       * Static Gen 1 move metadata (exact accuracy, recovery/explosion/Hyper Beam/sleep/para/freeze/trap/high-crit/setup)
#       * Exact 0.85x min-roll vs max-roll KO/2HKO/breaks-50%, Hyper Beam clean-KO, accuracy-weighted dmg, crit rates
#       * Full 6x6 effective speed-order matrix (base speed + boosts + paralysis /4)
#       * Baked RBY OU unrevealed-move threat prior (fixes 0.0 incoming threat blind spot) + conditioned role/team priors
#       * Dueling Expected SARSA Q(s,a) = logit(V_det(s)) + A_q(g_det, act_tok)
#   - v11 Systems Speed Pack (~1.8x-2.0x faster on 1x RTX 3090):
#       * Unbiased 1/p Horvitz-Thompson advantage subsampling (35% top |adv| + 25% random rest -> ~52% rows, -40% learner)
#       * 2-slot in-process rollout/learner overlap on a secondary CUDA stream (zero MPS=OFF context-switch tax)
#       * Exact invalid & forced-single-action actor skip (--forced-skip)
#       * gc.freeze() after compile warmup + unset PYTORCH_ALLOC_CONF + expandable_segments:True
#
# Subcommands:
#   bash selfplay/launch_v11_vast.sh                   # start or resume (Stage 0 auto-distill -> Stage 1 RL) in background
#   bash selfplay/launch_v11_vast.sh status            # show PID, GPU, eval history, and latest iters
#   bash selfplay/launch_v11_vast.sh stop              # SIGKILL train_v9.py / distill_v65.py
#   bash selfplay/launch_v11_vast.sh cooldown [ITERS]  # stop plateau, run WSD cooldown (default 400) + auto SWA
#   bash selfplay/launch_v11_vast.sh swa [LAST_K]      # average last K (default 8) ema_*.pt -> $OUT/rl/swa.pt
#   bash selfplay/launch_v11_vast.sh eval [CKPT]       # 4,000-game plain eval (T=1 & T=0) vs base, v1, w10000
#   bash selfplay/launch_v11_vast.sh search [CKPT]     # 1,000-game unseen-seed search eval (plain, d=1, d=2, d=3)
set -euo pipefail

SCRIPT_PATH="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

# Per PyTorch 2.13+ allocator rule: unset PYTORCH_ALLOC_CONF so it never overrides PYTORCH_CUDA_ALLOC_CONF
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
OUT=${OUT:-$WORK_BASE/v11}
DEPS_DIR=${DEPS_DIR:-$WORK_BASE/deps}
export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-$WORK_BASE/inductor_cache}
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$WORK_BASE/triton_cache}
mkdir -p "$OUT" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"

DISTILL_DIR="$OUT/distill"
RL_DIR="$OUT/rl"
LOG=${LOG:-$OUT/vast.log}
BG=${BG:-1}

# --------------------------------------------------------------------------- #
# 2. v11 Architecture & Hyperparameters (override any via env vars)
# --------------------------------------------------------------------------- #
WIDTH=${WIDTH:-384}; LAYERS=${LAYERS:-8}; FF=${FF:-1024}; EMB=${EMB:-32}
BELIEF_LAYER=${BELIEF_LAYER:-3}; SOFTCAP=${SOFTCAP:-30.0}
SWIGLU=${SWIGLU:-1}; EQUIVARIANT_ROLES=${EQUIVARIANT_ROLES:-1}; GEN1_FEATURES=${GEN1_FEATURES:-1}
GEN1_PRIORS=${GEN1_PRIORS:-1}; QK_POLICY=${QK_POLICY:-1}; SARSA_Q=${SARSA_Q:-1}

BASE=${BASE:-selfplay/models/soup_second_half.pt}
V1=${V1:-selfplay/models/v1_ema_5500.pt}
W10000=${W10000:-selfplay/models/weights_10000.pt}
TEACHER=${TEACHER:-$BASE}
INIT=${INIT:-}
FROM_SCRATCH=${FROM_SCRATCH:-0}

TEAMS_A=${TEAMS_A:-selfplay/teams/superpool/gen1ou}
TEAMS_B=${TEAMS_B:-selfplay/data/teams/hl_05_26/gen1ou}
TEAMS_C=${TEAMS_C:-selfplay/teams/strong_teams2/gen1ou}
SHARES=${SHARES:-1,1,1}

# Stage 0: Softened DAgger warm-start into v11 (~20 min on RTX 3090)
DISTILL_ITERS=${DISTILL_ITERS:-120}
DISTILL_GAMES=${DISTILL_GAMES:-4096}; DISTILL_TURNS=${DISTILL_TURNS:-32}; DISTILL_BS=${DISTILL_BS:-4096}
DISTILL_TEACHER_TEMP=${DISTILL_TEACHER_TEMP:-1.25}
DISTILL_TARGET_TEMP=${DISTILL_TARGET_TEMP:-2.0}
DISTILL_EVAL_TEMP=${DISTILL_EVAL_TEMP:-0.0}
DISTILL_GATE=${DISTILL_GATE:-0.480}; DISTILL_GATE_CONFIRM=${DISTILL_GATE_CONFIRM:-2}

# Stage 1: v11 Searchless PPO + HT Subsampling + Async 2-Stream Overlap + Exp3 Teams
GAMES=${GAMES:-4096}; TURNS=${TURNS:-32}
BS_SET_BY_USER=0; [ -n "${BS:-}" ] && BS_SET_BY_USER=1
HT_TOP_FRAC=${HT_TOP_FRAC:-0.35}; HT_LOW_FRAC=${HT_LOW_FRAC:-0.25}
# FORCED_SKIP=0 avoids 256 GPU->CPU boolean-index sync stalls/iter (~7s faster act);
# ASYNC_COLLECT=0 keeps strict 0-lag on-policy PPO with Muon + kl_behavior (no period-2 lag bounce).
FORCED_SKIP=${FORCED_SKIP:-0}; ASYNC_COLLECT=${ASYNC_COLLECT:-0}
KL_BEHAVIOR=${KL_BEHAVIOR:-0.05}
# Under HT 35%/25% (~52% rows kept), BS=4096x2 keeps ~15.8k effective full-rollout decisions/step (~7 steps/iter)
BS=${BS:-4096}; ACCUM=${ACCUM:-2}; EPOCHS=${EPOCHS:-1}; LANES=${LANES:-2}
THREADS=${THREADS:-0}

TEMP_MIN=${TEMP_MIN:-0.4}; TEMP_MAX=${TEMP_MAX:-1.6}
UNIF_FRAC=${UNIF_FRAC:-0.40}; PFSP_FRAC=${PFSP_FRAC:-0.40}; PFSP_POWER=${PFSP_POWER:-2.0}
POOL_SIZE=${POOL_SIZE:-32}; POOL_EVERY=${POOL_EVERY:-50}; POOL_SWITCH_EVERY=${POOL_SWITCH_EVERY:-2}
POOL_WR_CAP=${POOL_WR_CAP:-0.62}
POOL_ANCHORS=${POOL_ANCHORS:-none}

ENTROPY_FLOOR=${ENTROPY_FLOOR:-0.25}; ENTROPY_FLOOR_W=${ENTROPY_FLOOR_W:-0.5}
ATTACK_SWITCH_MAGNET=${ATTACK_SWITCH_MAGNET:-0.0}
OPP_DROPOUT_FRAC=${OPP_DROPOUT_FRAC:-0.20}; OPP_LOGIT_NOISE=${OPP_LOGIT_NOISE:-0.75}
OPP_PARAM_NOISE=${OPP_PARAM_NOISE:-0.15}

MC_RAND_FRAC=${MC_RAND_FRAC:-0.20}
MC_RAND_START_MIN=${MC_RAND_START_MIN:-0}; MC_RAND_START_MAX=${MC_RAND_START_MAX:-25}
MC_RAND_MIN=${MC_RAND_MIN:-4}; MC_RAND_MAX=${MC_RAND_MAX:-10}
MC_RAND_TEMP=${MC_RAND_TEMP:-3.0}; MC_WEIGHT=${MC_WEIGHT:-1.0}; MC_POST_WEIGHT=${MC_POST_WEIGHT:-2.0}
MC_HEADS=${MC_HEADS:-4}; MC_PRIOR_SCALE=${MC_PRIOR_SCALE:-0.35}; MC_BOOT_PROB=${MC_BOOT_PROB:-0.50}

CONS_WEIGHT=${CONS_WEIGHT:-0.5}; CONS_KS=${CONS_KS:-1,2,4}
CF_FRAC=${CF_FRAC:-0.01}; CF_MAX_PER_STEP=${CF_MAX_PER_STEP:-16}; CF_K=${CF_K:-4}; CF_WEIGHT=${CF_WEIGHT:-0.5}
EXIT_GAME_FRAC=${EXIT_GAME_FRAC:-0.0}; EXIT_WORLDS=${EXIT_WORLDS:-2}; EXIT_SKIP_PRIOR=${EXIT_SKIP_PRIOR:-0.96}
EXIT_ACT_TEMP=${EXIT_ACT_TEMP:-0.75}; EXIT_QRE_ALPHA=${EXIT_QRE_ALPHA:-0.40}; EXIT_VALUE_SCALE=${EXIT_VALUE_SCALE:-12.0}
EXIT_PI_WEIGHT=${EXIT_PI_WEIGHT:-0.0}

Q_WEIGHT=${Q_WEIGHT:-1.0}
Q_FILTER_KEEP=${Q_FILTER_KEEP:-0.0}; Q_FILTER_FLOOR=${Q_FILTER_FLOOR:-0.15}; Q_FILTER_WARMUP=${Q_FILTER_WARMUP:-20}
TEAM_EXP3=${TEAM_EXP3:-1}; TEAM_EXP3_GAMMA=${TEAM_EXP3_GAMMA:-0.20}
TEAM_EXP3_FLOOR=${TEAM_EXP3_FLOOR:-0.08}; TEAM_EXP3_TAU=${TEAM_EXP3_TAU:-200000}

OPT=${OPT:-muon}; MUON_LR_RATIO=${MUON_LR_RATIO:-0.5}
LR_SCHEDULE=${LR_SCHEDULE:-wsd}; LR_MAX=${LR_MAX:-1e-4}; LR_MIN=${LR_MIN:-3e-6}; LR_WARMUP=${LR_WARMUP:-50}
VALUE_WARMUP=${VALUE_WARMUP:-20}; VALUE_WEIGHT=${VALUE_WEIGHT:-2.0}; VALUE_TRUNK_SCALE=${VALUE_TRUNK_SCALE:-0.5}
FILTER_QUANTILE=${FILTER_QUANTILE:-0.0}; FILTER_MIN=${FILTER_MIN:-0.0}; MAX_TURNS=${MAX_TURNS:-300}
OPPACT_W=${OPPACT_W:-0.10}; KATAGO_W=${KATAGO_W:-0.12}; BELIEF_W=${BELIEF_W:-0.08}
SCENARIO_FRAC=${SCENARIO_FRAC:-0.10}; EG_RESCORE=${EG_RESCORE:-10000}; OVO_PER_STEP=${OVO_PER_STEP:-32}
MMD_KL=${MMD_KL:-0.0}; MMD_EMA=${MMD_EMA:-0.9995}; EMA=${EMA:-0.999}

COOLDOWN_FROM=${COOLDOWN_FROM:-0}; COOLDOWN_ITERS=${COOLDOWN_ITERS:-400}; COOLDOWN_SHAPE=${COOLDOWN_SHAPE:-sqrt}
COOLDOWN_SAVE_EVERY=${COOLDOWN_SAVE_EVERY:-50}; STOP_AFTER_COOLDOWN=${STOP_AFTER_COOLDOWN:-1}; SWA_LAST=${SWA_LAST:-8}
ITERATIONS=${ITERATIONS:-100000}; SAVE_EVERY=${SAVE_EVERY:-100}
EVAL_EVERY=${EVAL_EVERY:-200}; EVAL_GAMES=${EVAL_GAMES:-2000}
COMPILE=${COMPILE:-auto}; SEED=${SEED:-0}

say() { echo "$(date '+%F %T') [v11-vast] $*"; }

stop_running() {
  local pids
  pids=$(pgrep -f "train_v9\.py $RL_DIR|distill_v65\.py $DISTILL_DIR" || true)
  if [ -n "$pids" ]; then
    echo "sending SIGKILL to v11 process ($pids)..."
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
    pgrep -af "train_v9\.py $RL_DIR|distill_v65\.py $DISTILL_DIR" || echo "(no active training process for $OUT)"
    nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader 2>/dev/null || true
    if [ -f "$RL_DIR/log.txt" ]; then
      echo "--- RL Eval History ---"
      grep "eval iter" "$RL_DIR/log.txt" | tail -n 18 || true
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
  search)
    DEPS_DIR="$DEPS_DIR" PYTHON="$PYTHON" bash selfplay/bootstrap.sh
    if [ "$TEAMS_C" != "none" ] && [ ! -d "$TEAMS_C" ]; then
      "$PYTHON" selfplay/py/fetch_strong_teams2.py || { TEAMS_C="none"; SHARES="1,1"; }
    fi
    CKPT="${2:-}"
    if [ -z "$CKPT" ]; then
      if [ -f "$RL_DIR/swa.pt" ]; then CKPT="$RL_DIR/swa.pt"
      else CKPT=$(ls -v "$RL_DIR"/ema_[0-9]*.pt 2>/dev/null | tail -n 1 || true)
      fi
    fi
    [ -n "$CKPT" ] && [ -f "$CKPT" ] || { echo "ERROR: no checkpoint found (pass path explicitly)"; exit 1; }
    SG="${SEARCH_GAMES:-1000}"; SS="${SEARCH_SEED:-77777}"; SMB="${SEARCH_MAX_BATCH:-2048}"
    SLOG="$OUT/search_eval_$(basename "$CKPT" .pt).log"
    say "running search scaling eval (plain, d=1 w=4, d=2 w=4, d=3 w=8, d=2 MC-LCB) on $CKPT ($SG games, seed=$SS) -> $SLOG"
    {
      echo "=== $(date '+%F %T') search eval: $CKPT ==="
      "$PYTHON" selfplay/py/eval_exit_search.py --ckpt "$CKPT" --preset pdeep_qre --depth 1 --worlds 4 --games "$SG" --seed "$SS" --max-batch "$SMB" --also-plain
      "$PYTHON" selfplay/py/eval_exit_search.py --ckpt "$CKPT" --preset pdeep_qre --depth 2 --worlds 4 --games "$SG" --seed "$SS" --max-batch "$SMB"
      "$PYTHON" selfplay/py/eval_exit_search.py --ckpt "$CKPT" --preset pdeep_qre --depth 2 --worlds 4 --use-mc-value --mc-lcb-c 0.5 --games "$SG" --seed "$SS" --max-batch "$SMB"
      "$PYTHON" selfplay/py/eval_exit_search.py --ckpt "$CKPT" --preset pdeep_qre --depth 3 --worlds 8 --games "$SG" --seed "$SS" --max-batch "$SMB"
    } 2>&1 | tee -a "$SLOG"
    exit 0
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
    say "launching WSD cooldown: iters $COOLDOWN_FROM..$((COOLDOWN_FROM + COOLDOWN_ITERS - 1)) -> auto SWA($SWA_LAST)"
    CMD="stage1"
    ;;
  stage1|run)
    ;;
  *)
    echo "Usage: bash selfplay/launch_v11_vast.sh [run|stage1|status|stop|cooldown [ITERS]|swa [LAST_K]|eval [CKPT]|search [CKPT]]"
    exit 1
    ;;
esac

# Detach into background by default on Vast (set BG=0 for foreground / tmux)
if [ "$BG" = "1" ] && [ -z "${_IN_BG:-}" ]; then
  if pgrep -f "train_v9\.py $RL_DIR|distill_v65\.py $DISTILL_DIR" >/dev/null 2>&1; then
    echo "ERROR: v11 job is already running for $OUT (run 'OUT=$OUT bash selfplay/launch_v11_vast.sh status' or 'stop' first)"
    exit 1
  fi
  _IN_BG=1 nohup "$SCRIPT_PATH" "$CMD" >> "$LOG" 2>&1 &
  echo "started v11 in background (PID $!); follow: tail -f $LOG"
  echo "status check: OUT=$OUT bash selfplay/launch_v11_vast.sh status"
  exit 0
fi

if [ "$BG" != "1" ] && [ -z "${_LOG_TEE:-}" ]; then
  export _LOG_TEE=1
  exec > >(tee -a "$LOG") 2>&1
fi

# --------------------------------------------------------------------------- #
# 4. Hardware Probe & VRAM Auto-Tuning (RTX 3090 / 4080 / 4090 / 5090)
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

if [ "$DEV_TYPE" = "cuda" ] && [ "$BS_SET_BY_USER" = "0" ]; then
  GPU_INT=${GPU_GB%.*}
  if [ "$GPU_INT" -lt 14 ]; then
    BS=2048; ACCUM=4; DISTILL_BS=2048
    say "detected <14 GiB GPU -> auto-tuned BS=$BS ACCUM=$ACCUM DISTILL_BS=$DISTILL_BS"
  elif [ "$GPU_INT" -ge 30 ]; then
    BS=4096; ACCUM=2; DISTILL_BS=4096
    say "detected >=30 GiB GPU -> auto-tuned BS=$BS ACCUM=$ACCUM"
  else
    BS=4096; ACCUM=2; DISTILL_BS=4096
    say "detected 14-29 GiB GPU -> auto-tuned BS=$BS ACCUM=$ACCUM (HT effective batch ~16k)"
  fi
fi

# --------------------------------------------------------------------------- #
# 5. Stage -1: Bootstrap Zig + libpkrl + Tables + Teams
# --------------------------------------------------------------------------- #
DEPS_DIR="$DEPS_DIR" PYTHON="$PYTHON" bash selfplay/bootstrap.sh

if [ "$TEAMS_C" != "none" ] && [ ! -d "$TEAMS_C" ]; then
  say "fetching strong_teams2 (8,294 Gen 1 OU ladder teams)..."
  "$PYTHON" selfplay/py/fetch_strong_teams2.py || {
    say "WARNING: fetch_strong_teams2 failed; falling back to 2-way teams"
    TEAMS_C="none"; SHARES="1,1"
  }
fi

ARCH_ARGS=()
[ "$SWIGLU" = "1" ] && ARCH_ARGS+=(--swiglu)
[ "$EQUIVARIANT_ROLES" = "1" ] && ARCH_ARGS+=(--equivariant-roles)
[ "$GEN1_FEATURES" = "1" ] && ARCH_ARGS+=(--gen1-features)
[ "$GEN1_PRIORS" = "1" ] && ARCH_ARGS+=(--gen1-priors)
[ "$QK_POLICY" = "1" ] && ARCH_ARGS+=(--qk-policy)
[ "$SARSA_Q" = "1" ] && ARCH_ARGS+=(--sarsa-q)

# --------------------------------------------------------------------------- #
# 6. Stage 0: Softened DAgger Distillation -> $DISTILL_DIR/best.pt
# --------------------------------------------------------------------------- #
RL_INIT="$INIT"
if [ -f "$RL_DIR/latest.pt" ]; then
  say "Stage 0 skipped: resuming v11 RL directly from $RL_DIR/latest.pt"
elif [ -n "$RL_INIT" ]; then
  [ -f "$RL_INIT" ] || { say "ERROR: INIT='$RL_INIT' not found"; exit 1; }
  say "Stage 0 skipped: starting v11 RL from INIT=$RL_INIT"
elif [ "$FROM_SCRATCH" = "1" ]; then
  say "Stage 0 skipped: starting v11 RL from scratch (FROM_SCRATCH=1)"
elif [ "$CMD" = "stage1" ] && [ -f "$DISTILL_DIR/best.pt" ]; then
  RL_INIT="$DISTILL_DIR/best.pt"
  say "Stage 0 skipped (stage1): starting from $RL_INIT"
elif [ -f "$DISTILL_DIR/gate_passed.json" ] && [ -f "$DISTILL_DIR/best.pt" ]; then
  RL_INIT="$DISTILL_DIR/best.pt"
  say "Stage 0 already complete (gate_passed.json); starting from $RL_INIT"
else
  [ -f "$TEACHER" ] || { say "ERROR: TEACHER='$TEACHER' not found"; exit 1; }
  say "Stage 0: distilling $TEACHER (target_T=$DISTILL_TARGET_TEMP) into v11 (d=$WIDTH L=$LAYERS ff=$FF priors=$GEN1_PRIORS) -> $DISTILL_DIR"
  "$PYTHON" selfplay/py/distill_v65.py "$DISTILL_DIR" \
    --teacher "$TEACHER" \
    --tables selfplay/data/tables \
    --teams-a "$TEAMS_A" --teams-b "$TEAMS_B" --teams-c "$TEAMS_C" --shares "$SHARES" \
    --width "$WIDTH" --layers "$LAYERS" --ff "$FF" --emb "$EMB" \
    --belief-layer "$BELIEF_LAYER" --softcap "$SOFTCAP" \
    ${ARCH_ARGS[@]+"${ARCH_ARGS[@]}"} \
    --games "$DISTILL_GAMES" --turns "$DISTILL_TURNS" --batch-size "$DISTILL_BS" \
    --optimizer muon --muon-lr-ratio 1.5 --lr 3e-4 --lr-min 3e-5 \
    --teacher-temp "$DISTILL_TEACHER_TEMP" --target-temp "$DISTILL_TARGET_TEMP" --eval-temp "$DISTILL_EVAL_TEMP" \
    --iterations "$DISTILL_ITERS" --eval-every 25 --eval-games 2000 \
    --stop-score "$DISTILL_GATE" --stop-confirm "$DISTILL_GATE_CONFIRM" \
    --compile "$COMPILE" --seed "$SEED"
  RL_INIT="$DISTILL_DIR/best.pt"
  [ -f "$RL_INIT" ] || RL_INIT="$DISTILL_DIR/latest.pt"
  [ -f "$RL_INIT" ] || { say "ERROR: Stage 0 did not produce a checkpoint"; exit 1; }
fi

# --------------------------------------------------------------------------- #
# 7. Stage 1: v11 Searchless PPO + HT Subsampling + Async 2-Stream Overlap
# --------------------------------------------------------------------------- #
mkdir -p "$RL_DIR"

INIT_ARGS=()
[ -n "$RL_INIT" ] && [ ! -f "$RL_DIR/latest.pt" ] && INIT_ARGS+=(--init "$RL_INIT")

EVAL_ARGS=()
[ -f "$BASE" ] && EVAL_ARGS+=(--eval-opponent "base=sp:$BASE")
[ -f "$V1" ] && EVAL_ARGS+=(--eval-opponent "v1=sp:$V1")
[ -f "$W10000" ] && EVAL_ARGS+=(--eval-opponent "w10000=pv:$W10000")

ANCHOR_ARGS=()
if [ -n "$POOL_ANCHORS" ] && [ "$POOL_ANCHORS" != "none" ]; then
  IFS=',' read -ra _ANCHORS <<< "$POOL_ANCHORS"
  for _a in "${_ANCHORS[@]}"; do
    [ -z "$_a" ] && continue
    _ap="${_a#*=}"; _ap="${_ap#*:}"; _ap="${_ap%@*}"
    [ -f "$_ap" ] && ANCHOR_ARGS+=(--pool-anchor "$_a")
  done
fi

CD_ARGS=()
[ "$STOP_AFTER_COOLDOWN" = "1" ] && CD_ARGS+=(--stop-after-cooldown)

EXP3_ARGS=()
if [ "$TEAM_EXP3" = "1" ]; then
  EXP3_ARGS+=(--team-exp3 --team-exp3-gamma "$TEAM_EXP3_GAMMA" --team-exp3-floor "$TEAM_EXP3_FLOOR" --team-exp3-tau "$TEAM_EXP3_TAU")
fi

SYS_ARGS=(--ht-top-frac "$HT_TOP_FRAC" --ht-low-frac "$HT_LOW_FRAC")
[ "$FORCED_SKIP" = "1" ] && SYS_ARGS+=(--forced-skip)
[ "$ASYNC_COLLECT" = "1" ] && SYS_ARGS+=(--async-collect)

say "Stage 1: starting/resuming v11 PPO -> $RL_DIR"
say "  arch: d=$WIDTH L=$LAYERS ff=$FF swiglu=$SWIGLU eq=$EQUIVARIANT_ROLES gen1=$GEN1_FEATURES priors=$GEN1_PRIORS qkp=$QK_POLICY sarsa_q=$SARSA_Q"
say "  sys:  ht=${HT_TOP_FRAC}/${HT_LOW_FRAC} fskip=${FORCED_SKIP} async=${ASYNC_COLLECT} games=${GAMES}x${TURNS} bs=${BS}x${ACCUM} lr_max=${LR_MAX} T=[$TEMP_MIN,$TEMP_MAX] exp3=${TEAM_EXP3}"

"$PYTHON" selfplay/py/train_v9.py "$RL_DIR" \
  ${INIT_ARGS[@]+"${INIT_ARGS[@]}"} \
  --tables selfplay/data/tables \
  --teams-a "$TEAMS_A" --teams-b "$TEAMS_B" --teams-c "$TEAMS_C" --shares "$SHARES" \
  --width "$WIDTH" --layers "$LAYERS" --ff "$FF" --emb "$EMB" \
  --belief-layer "$BELIEF_LAYER" --softcap "$SOFTCAP" \
  ${ARCH_ARGS[@]+"${ARCH_ARGS[@]}"} \
  ${SYS_ARGS[@]+"${SYS_ARGS[@]}"} \
  --q-weight "$Q_WEIGHT" --q-filter-keep "$Q_FILTER_KEEP" --q-filter-floor "$Q_FILTER_FLOOR" --q-filter-warmup "$Q_FILTER_WARMUP" \
  --attack-switch-magnet "$ATTACK_SWITCH_MAGNET" \
  ${EXP3_ARGS[@]+"${EXP3_ARGS[@]}"} \
  --games "$GAMES" --turns "$TURNS" --batch-size "$BS" --accum "$ACCUM" --epochs "$EPOCHS" --lanes "$LANES" \
  --threads "$THREADS" \
  --temp-min "$TEMP_MIN" --temp-max "$TEMP_MAX" \
  --unif-frac "$UNIF_FRAC" --pfsp-frac "$PFSP_FRAC" --pfsp-power "$PFSP_POWER" \
  --pool-size "$POOL_SIZE" --pool-every "$POOL_EVERY" --pool-switch-every "$POOL_SWITCH_EVERY" \
  --pool-wr-cap "$POOL_WR_CAP" ${ANCHOR_ARGS[@]+"${ANCHOR_ARGS[@]}"} \
  --entropy-floor "$ENTROPY_FLOOR" --entropy-floor-w "$ENTROPY_FLOOR_W" \
  --opp-dropout-frac "$OPP_DROPOUT_FRAC" --opp-logit-noise "$OPP_LOGIT_NOISE" \
  --mc-rand-frac "$MC_RAND_FRAC" --mc-rand-start-min "$MC_RAND_START_MIN" --mc-rand-start-max "$MC_RAND_START_MAX" \
  --mc-rand-min "$MC_RAND_MIN" --mc-rand-max "$MC_RAND_MAX" \
  --mc-rand-temp "$MC_RAND_TEMP" --mc-weight "$MC_WEIGHT" --mc-heads "$MC_HEADS" --mc-prior-scale "$MC_PRIOR_SCALE" --mc-boot-prob "$MC_BOOT_PROB" --mc-post-weight "$MC_POST_WEIGHT" \
  --cons-weight "$CONS_WEIGHT" --cons-ks "$CONS_KS" \
  --cf-frac "$CF_FRAC" --cf-max-per-step "$CF_MAX_PER_STEP" --cf-k "$CF_K" --cf-weight "$CF_WEIGHT" \
  --exit-game-frac "$EXIT_GAME_FRAC" --exit-worlds "$EXIT_WORLDS" --exit-skip-prior "$EXIT_SKIP_PRIOR" \
  --exit-act-temp "$EXIT_ACT_TEMP" --exit-qre-alpha "$EXIT_QRE_ALPHA" --exit-value-scale "$EXIT_VALUE_SCALE" --exit-pi-weight "$EXIT_PI_WEIGHT" \
  --opp-param-noise "$OPP_PARAM_NOISE" \
  --scenario-frac "$SCENARIO_FRAC" --eg-rescore "$EG_RESCORE" --ovo-per-step "$OVO_PER_STEP" \
  --optimizer "$OPT" --muon-lr-ratio "$MUON_LR_RATIO" \
  --lr-schedule "$LR_SCHEDULE" --lr-max "$LR_MAX" --lr-min "$LR_MIN" --lr-warmup-iters "$LR_WARMUP" \
  --cooldown-from "$COOLDOWN_FROM" --cooldown-iters "$COOLDOWN_ITERS" --cooldown-shape "$COOLDOWN_SHAPE" \
  --cooldown-save-every "$COOLDOWN_SAVE_EVERY" ${CD_ARGS[@]+"${CD_ARGS[@]}"} \
  --value-warmup "$VALUE_WARMUP" --value-weight "$VALUE_WEIGHT" --value-trunk-scale "$VALUE_TRUNK_SCALE" \
  --kl-behavior "$KL_BEHAVIOR" \
  --filter-quantile "$FILTER_QUANTILE" --filter-min "$FILTER_MIN" --max-turns "$MAX_TURNS" \
  --oppact-weight "$OPPACT_W" --katago-weight "$KATAGO_W" --belief-weight "$BELIEF_W" \
  --mmd-kl "$MMD_KL" --mmd-ema "$MMD_EMA" --ema "$EMA" \
  --iterations "$ITERATIONS" --save-every "$SAVE_EVERY" \
  --eval-every "$EVAL_EVERY" --eval-games "$EVAL_GAMES" \
  ${EVAL_ARGS[@]+"${EVAL_ARGS[@]}"} \
  --compile "$COMPILE" --seed "$SEED"

if [ "$COOLDOWN_FROM" != "0" ] && [ "$STOP_AFTER_COOLDOWN" = "1" ]; then
  say "cooldown finished -> building SWA checkpoint ($RL_DIR/swa.pt, last $SWA_LAST ema_*.pt)..."
  "$PYTHON" selfplay/py/swa_ckpts.py "$RL_DIR/swa.pt" \
    --dir "$RL_DIR" --pattern "ema_*.pt" --last "$SWA_LAST" --overwrite
  say "DONE! SWA checkpoint saved to $RL_DIR/swa.pt"
fi
