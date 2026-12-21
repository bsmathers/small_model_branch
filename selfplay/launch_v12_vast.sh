#!/usr/bin/env bash
# Production Vast.ai / Linux GPU launcher for v12:
#   Stage 1 (Inputs):
#     - Backward-compatible libpkrl ABI extension (FLOATS=592): own_revealed_mon[6], own_revealed_move[6,4],
#       turns_since_progress, own_unrevealed_frac, 3-update public history ring buffer (3x11 + depth)
#     - Pure-PyTorch v12 Gen 1 features: log(stats), switch-in-aware 6x6 1v1 races + max_dmg_before_fainting,
#       2-hit switch safety + free status-absorber (incl. Gen 1 Normal Body Slam para immunity), Hyper Beam
#       KO-skips-recharge, crit-ignores-boosts delta, partial-trapping lock, 1-boost breakpoints, PP-war features,
#       dual-POV role priors injected into belin@3
#   Stage 2 (Architecture & Heads):
#     - Wider-shallower trunk (d=512, L=6, ff=1536) + manual Q@K^T attention (faster than SDPA on L=24)
#     - Policy-layers-after-value split (val_layer=4 -> 33% faster EMA/search leaves + stop-grad val->pol feedback)
#     - Multi-granularity side pooling (5*d value/MC, 6*d policy query) + 5 dedicated S_5 switch action tokens
#     - Single-pass dual-player opp_pol_10 + HL-Gauss 51-bin distributional value head
#     - Pairwise rank-32 dueling bilinear Q(s, i, j) [9x10] matrix head + 4 training-only aux heads + detached V_priv
#   Stage 3 (RL, oak q_spread & Speedups):
#     - oak-style pre-transition q_spread row subsampling (r_keep=0.50, p_floor=0.12, warmup=15, zero IPS weights)
#     - Decoupled critic/Q extra minibatch steps (bs=2048, 2 epochs on detached trunk -> crisp q_spread & Q(s,i,j))
#     - TD-lambda/SARSA Q-target blend (0.5), gamma=0.9998, TD lam=0.6, GAE lam=0.7, Adv Winsor +/-3.0, timeout-as-loss
#     - Hall-of-Fame league (12 HoF + 12 recent + 8 historical), MMD KL=0.04@0.9995, AS magnet=0.005
#     - Early resignation (V<0.03 w/ 20% no-resign safeguard), batched CF (cf_every=4 + compiled dynamic EMA),
#       random-lead (15%), late-turn offset (10%), detached privileged GAE critic, 50-iter half-hearted up-distill
#
# Subcommands:
#   bash selfplay/launch_v12_vast.sh                   # start or resume (Stage 0 50-iter distill -> Stage 1 RL)
#   bash selfplay/launch_v12_vast.sh diag [CKPT]       # run Stage 0 diagnostic + team sanitizer on v11 or v12 ckpt
#   bash selfplay/launch_v12_vast.sh status            # show PID, GPU, eval history, and latest iters
#   bash selfplay/launch_v12_vast.sh stop              # SIGKILL train_v9.py / distill_v65.py
#   bash selfplay/launch_v12_vast.sh cooldown [ITERS]  # stop plateau, run WSD cooldown (default 400) + auto SWA
#   bash selfplay/launch_v12_vast.sh swa [LAST_K]      # average last K (default 8) ema_*.pt -> $OUT/rl/swa.pt
#   bash selfplay/launch_v12_vast.sh eval [CKPT]       # 4,000-game plain eval (T=1 & T=0) vs v11, base, v1, w10000
#   bash selfplay/launch_v12_vast.sh search [CKPT]     # 1,000-game unseen-seed search eval (plain, d=1, d=2, d=3)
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
OUT=${OUT:-$WORK_BASE/v12}
DEPS_DIR=${DEPS_DIR:-$WORK_BASE/deps}
export TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR:-$WORK_BASE/inductor_cache}
export TRITON_CACHE_DIR=${TRITON_CACHE_DIR:-$WORK_BASE/triton_cache}
mkdir -p "$OUT" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"

DISTILL_DIR="$OUT/distill"
RL_DIR="$OUT/rl"
LOG=${LOG:-$OUT/vast.log}
BG=${BG:-1}

# --------------------------------------------------------------------------- #
# 2. v12 Architecture & Hyperparameters (override any via env vars)
# --------------------------------------------------------------------------- #
WIDTH=${WIDTH:-512}; LAYERS=${LAYERS:-6}; FF=${FF:-1536}; EMB=${EMB:-32}
BELIEF_LAYER=${BELIEF_LAYER:-3}; VAL_LAYER=${VAL_LAYER:-4}; SOFTCAP=${SOFTCAP:-30.0}
SWIGLU=${SWIGLU:-1}; EQUIVARIANT_ROLES=${EQUIVARIANT_ROLES:-1}; GEN1_FEATURES=${GEN1_FEATURES:-1}
GEN1_PRIORS=${GEN1_PRIORS:-1}; QK_POLICY=${QK_POLICY:-1}; SARSA_Q=${SARSA_Q:-1}
MANUAL_ATTN=${MANUAL_ATTN:-1}; V12_FEATURES=${V12_FEATURES:-1}; SIDE_POOL=${SIDE_POOL:-1}
SWITCH_TOKENS=${SWITCH_TOKENS:-1}; OPP_POL_HEAD=${OPP_POL_HEAD:-1}
HL_GAUSS_BINS=${HL_GAUSS_BINS:-51}; JOINT_Q_HEAD=${JOINT_Q_HEAD:-1}; V12_AUX_HEADS=${V12_AUX_HEADS:-1}

BASE=${BASE:-selfplay/models/soup_second_half.pt}
V1=${V1:-selfplay/models/v1_ema_5500.pt}
W10000=${W10000:-selfplay/models/weights_10000.pt}

# Auto-detect best v11 checkpoint on Vast as teacher & eval benchmark if present
V11_AUTO=""
if [ -f "$WORK_BASE/v11/rl/swa.pt" ]; then
  V11_AUTO="$WORK_BASE/v11/rl/swa.pt"
else
  V11_AUTO=$(ls -v "$WORK_BASE/v11/rl"/ema_[0-9]*.pt 2>/dev/null | tail -n 1 || true)
fi
V11_CKPT=${V11_CKPT:-$V11_AUTO}
TEACHER=${TEACHER:-${V11_CKPT:-$BASE}}
INIT=${INIT:-}
FROM_SCRATCH=${FROM_SCRATCH:-0}

TEAMS_A=${TEAMS_A:-selfplay/teams/superpool/gen1ou}
TEAMS_B=${TEAMS_B:-selfplay/data/teams/hl_05_26/gen1ou}
TEAMS_C=${TEAMS_C:-selfplay/teams/strong_teams2/gen1ou}
SHARES=${SHARES:-1,1,1}

# Stage 0: 150-iter up-distillation from v11 (~18-22 min on RTX 3090 with compiled 50%-slice DAgger)
DISTILL_ITERS=${DISTILL_ITERS:-150}
DISTILL_GAMES_SET=0; [ -n "${DISTILL_GAMES:-}" ] && DISTILL_GAMES_SET=1
DISTILL_GAMES=${DISTILL_GAMES:-6144}; DISTILL_TURNS=${DISTILL_TURNS:-32}; DISTILL_BS=${DISTILL_BS:-4096}
DISTILL_TEACHER_TEMP=${DISTILL_TEACHER_TEMP:-1.25}
DISTILL_TARGET_TEMP=${DISTILL_TARGET_TEMP:-1.5}
DISTILL_EVAL_TEMP=${DISTILL_EVAL_TEMP:-0.0}
DISTILL_GATE=${DISTILL_GATE:-0.490}; DISTILL_GATE_CONFIRM=${DISTILL_GATE_CONFIRM:-2}

# Stage 1: v12 RL + oak q_spread row subsampling + decoupled critic/Q + speedups
GAMES_SET=0; [ -n "${GAMES:-}" ] && GAMES_SET=1
GAMES=${GAMES:-6144}; TURNS=${TURNS:-32}
BS_SET_BY_USER=0; [ -n "${BS:-}" ] && BS_SET_BY_USER=1
BS=${BS:-4096}; ACCUM=${ACCUM:-2}; EPOCHS=${EPOCHS:-1}; LANES=${LANES:-2}
THREADS=${THREADS:-0}

# Unbiased Horvitz-Thompson top-|adv| subsampling (~52% rows kept; replaces low-signal q_spread)
Q_SPREAD_KEEP=${Q_SPREAD_KEEP:-0.0}; Q_SPREAD_FLOOR=${Q_SPREAD_FLOOR:-0.12}; Q_SPREAD_WARMUP=${Q_SPREAD_WARMUP:-15}
HT_TOP_FRAC=${HT_TOP_FRAC:-0.35}; HT_LOW_FRAC=${HT_LOW_FRAC:-0.25}
FORCED_SKIP=${FORCED_SKIP:-0}; ASYNC_COLLECT=${ASYNC_COLLECT:-0}

# Decoupled critic/Q extra minibatches on detached trunk features (wakes up q_spread & Q(s,i,j) fast!)
CRITIC_STEPS=${CRITIC_STEPS:-1}; CRITIC_BS=${CRITIC_BS:-4096}; CRITIC_LR_MULT=${CRITIC_LR_MULT:-2.0}
Q_WEIGHT=${Q_WEIGHT:-1.0}; Q_TD_MIX=${Q_TD_MIX:-0.50}
OPP_POL_W=${OPP_POL_W:-0.15}; JOINT_Q_W=${JOINT_Q_W:-0.25}
V12_AUX_W=${V12_AUX_W:-0.10}; PRIV_CRITIC_W=${PRIV_CRITIC_W:-0.50}; USE_PRIV_GAE=${USE_PRIV_GAE:-1}

# RL stability, discounting, curriculum, & league (oak-matched advantage scale, clean T=1.0 self-play, tight recent pool)
GAMMA=${GAMMA:-0.9998}; LAMBDA_ADV=${LAMBDA_ADV:-0.55}; LAMBDA_VALUE=${LAMBDA_VALUE:-0.60}
TIMEOUT_LOSS=${TIMEOUT_LOSS:-1}; ADV_WINSOR=${ADV_WINSOR:-3.0}; ADV_TARGET_RMS=${ADV_TARGET_RMS:-0.45}
KL_BEHAVIOR=${KL_BEHAVIOR:-0.10}; TARGET_KL=${TARGET_KL:-0.010}; KL_EARLY_STOP=${KL_EARLY_STOP:-2.0}
if [ -n "$INIT" ]; then
  TEACHER_KL=${TEACHER_KL:-0.0}; TEACHER_KL_ITERS=${TEACHER_KL_ITERS:-0}
else
  TEACHER_KL=${TEACHER_KL:-0.02}; TEACHER_KL_ITERS=${TEACHER_KL_ITERS:-200}
fi

TEMP_MIN=${TEMP_MIN:-1.0}; TEMP_MAX=${TEMP_MAX:-1.0}
UNIF_FRAC=${UNIF_FRAC:-0.15}; PFSP_FRAC=${PFSP_FRAC:-0.15}; PFSP_POWER=${PFSP_POWER:-3.0}; PFSP_EPS=${PFSP_EPS:-0.01}
POOL_SIZE=${POOL_SIZE:-8}; HOF_SIZE=${HOF_SIZE:-3}; POOL_EVERY=${POOL_EVERY:-50}; POOL_SWITCH_EVERY=${POOL_SWITCH_EVERY:-2}
POOL_WR_CAP=${POOL_WR_CAP:-0.55}; POOL_MIN_ITER=${POOL_MIN_ITER:-0}; POOL_ANCHORS=${POOL_ANCHORS:-none}

ENTROPY_FLOOR=${ENTROPY_FLOOR:-0.25}; ENTROPY_FLOOR_W=${ENTROPY_FLOOR_W:-0.5}
ATTACK_SWITCH_MAGNET=${ATTACK_SWITCH_MAGNET:-0.003}
OPP_DROPOUT_FRAC=${OPP_DROPOUT_FRAC:-0.0}; OPP_LOGIT_NOISE=${OPP_LOGIT_NOISE:-0.75}
OPP_PARAM_NOISE=${OPP_PARAM_NOISE:-0.0}

MC_RAND_FRAC=${MC_RAND_FRAC:-0.05}
MC_RAND_START_MIN=${MC_RAND_START_MIN:-0}; MC_RAND_START_MAX=${MC_RAND_START_MAX:-25}
MC_RAND_MIN=${MC_RAND_MIN:-4}; MC_RAND_MAX=${MC_RAND_MAX:-10}
MC_RAND_TEMP=${MC_RAND_TEMP:-3.0}; MC_WEIGHT=${MC_WEIGHT:-1.0}; MC_POST_WEIGHT=${MC_POST_WEIGHT:-2.0}
MC_HEADS=${MC_HEADS:-4}; MC_PRIOR_SCALE=${MC_PRIOR_SCALE:-0.35}; MC_BOOT_PROB=${MC_BOOT_PROB:-0.50}

CONS_WEIGHT=${CONS_WEIGHT:-0.5}; CONS_KS=${CONS_KS:-1,2,4}
CF_FRAC=${CF_FRAC:-0.01}; CF_MAX_PER_STEP=${CF_MAX_PER_STEP:-16}; CF_K=${CF_K:-4}; CF_WEIGHT=${CF_WEIGHT:-0.5}; CF_EVERY=${CF_EVERY:-4}
EXIT_GAME_FRAC=${EXIT_GAME_FRAC:-0.0}; EXIT_WORLDS=${EXIT_WORLDS:-2}; EXIT_SKIP_PRIOR=${EXIT_SKIP_PRIOR:-0.96}
EXIT_ACT_TEMP=${EXIT_ACT_TEMP:-0.75}; EXIT_QRE_ALPHA=${EXIT_QRE_ALPHA:-0.40}; EXIT_VALUE_SCALE=${EXIT_VALUE_SCALE:-12.0}
EXIT_PI_WEIGHT=${EXIT_PI_WEIGHT:-0.0}

# Keep early resignation OFF when opp uses policy_only=True (1-sided resign creates asymmetric survival bias)
RESIGN_THRESH=${RESIGN_THRESH:-0.0}; RESIGN_KEEP_FRAC=${RESIGN_KEEP_FRAC:-0.20}
RANDOM_LEAD_FRAC=${RANDOM_LEAD_FRAC:-0.15}; TURN_OFFSET_FRAC=${TURN_OFFSET_FRAC:-0.10}

TEAM_EXP3=${TEAM_EXP3:-1}; TEAM_EXP3_GAMMA=${TEAM_EXP3_GAMMA:-0.20}
TEAM_EXP3_FLOOR=${TEAM_EXP3_FLOOR:-0.08}; TEAM_EXP3_TAU=${TEAM_EXP3_TAU:-200000}

OPT=${OPT:-muon}; MUON_LR_RATIO=${MUON_LR_RATIO:-0.5}
POLICY_LR_MULT=${POLICY_LR_MULT:-1.0}; EMB_LR_MULT=${EMB_LR_MULT:-1.5}
LR_SCHEDULE=${LR_SCHEDULE:-wsd}; LR_MAX=${LR_MAX:-6e-5}; LR_MIN=${LR_MIN:-3e-6}; LR_WARMUP=${LR_WARMUP:-20}
if [ -n "$INIT" ]; then
  VALUE_WARMUP=${VALUE_WARMUP:-0}
else
  VALUE_WARMUP=${VALUE_WARMUP:-10}
fi
VALUE_WEIGHT=${VALUE_WEIGHT:-2.0}
VALUE_TRUNK_SCALE=${VALUE_TRUNK_SCALE:-0.5}; AUX_TRUNK_SCALE=${AUX_TRUNK_SCALE:-0.35}
FILTER_QUANTILE=${FILTER_QUANTILE:-0.0}; FILTER_MIN=${FILTER_MIN:-0.0}; MAX_TURNS=${MAX_TURNS:-300}
OPPACT_W=${OPPACT_W:-0.10}; KATAGO_W=${KATAGO_W:-0.12}; BELIEF_W=${BELIEF_W:-0.08}
SCENARIO_FRAC=${SCENARIO_FRAC:-0.10}; EG_RESCORE=${EG_RESCORE:-10000}; OVO_PER_STEP=${OVO_PER_STEP:-32}
MMD_KL=${MMD_KL:-0.0}; MMD_EMA=${MMD_EMA:-0.9995}; EMA=${EMA:-0.999}
LOG_GRAD_SPLIT_EVERY=${LOG_GRAD_SPLIT_EVERY:-50}

COOLDOWN_FROM=${COOLDOWN_FROM:-0}; COOLDOWN_ITERS=${COOLDOWN_ITERS:-400}; COOLDOWN_SHAPE=${COOLDOWN_SHAPE:-sqrt}
COOLDOWN_SAVE_EVERY=${COOLDOWN_SAVE_EVERY:-50}; STOP_AFTER_COOLDOWN=${STOP_AFTER_COOLDOWN:-1}; SWA_LAST=${SWA_LAST:-8}
ITERATIONS=${ITERATIONS:-100000}; SAVE_EVERY=${SAVE_EVERY:-100}
EVAL_EVERY=${EVAL_EVERY:-200}; EVAL_GAMES=${EVAL_GAMES:-2000}
COMPILE=${COMPILE:-auto}; SEED=${SEED:-0}

say() { echo "$(date '+%F %T') [v12-vast] $*"; }

stop_running() {
  local pids
  pids=$(pgrep -f "train_v9\.py $RL_DIR|distill_v65\.py $DISTILL_DIR" || true)
  if [ -n "$pids" ]; then
    echo "sending SIGKILL to v12 process ($pids)..."
    kill -KILL $pids 2>/dev/null || true
    sleep 1
  fi
}

# --------------------------------------------------------------------------- #
# 3. Utility Subcommands (always foreground, never daemonized)
# --------------------------------------------------------------------------- #
CMD="${1:-run}"
case "$CMD" in
  diag)
    DEPS_DIR="$DEPS_DIR" PYTHON="$PYTHON" bash selfplay/bootstrap.sh
    CKPT="${2:-}"
    if [ -z "$CKPT" ]; then
      if [ -f "$RL_DIR/latest.pt" ]; then CKPT="$RL_DIR/latest.pt"
      elif [ -n "$V11_CKPT" ] && [ -f "$V11_CKPT" ]; then CKPT="$V11_CKPT"
      elif [ -f "$BASE" ]; then CKPT="$BASE"
      else echo "ERROR: pass a checkpoint path: bash selfplay/launch_v12_vast.sh diag /path/to/ema.pt"; exit 1
      fi
    fi
    CKPTS_ARGS=()
    CK_DIR="$(dirname "$CKPT")"
    mapfile -t _ALL_EMA < <(ls -v "$CK_DIR"/ema_[0-9]*.pt 2>/dev/null || true)
    if [ "${#_ALL_EMA[@]}" -ge 3 ]; then
      N_E="${#_ALL_EMA[@]}"
      CKPTS_ARGS=(--ckpts "${_ALL_EMA[0]}" "${_ALL_EMA[$((N_E/2))]}" "${_ALL_EMA[$((N_E-1))]}")
    fi
    say "running Stage 0 diagnostics on $CKPT..."
    exec "$PYTHON" selfplay/py/diag_v11_v12.py --ckpt "$CKPT" \
      ${CKPTS_ARGS[@]+"${CKPTS_ARGS[@]}"} \
      --teams-a "$TEAMS_A" --teams-b "$TEAMS_B" --teams-c "$TEAMS_C" \
      --json-out "$OUT/diag_$(basename "$CKPT" .pt).json"
    ;;
  status)
    echo "=== OUT=$OUT ==="
    pgrep -af "train_v9\.py $RL_DIR|distill_v65\.py $DISTILL_DIR" || echo "(no active training process for $OUT)"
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
    echo "Usage: bash selfplay/launch_v12_vast.sh [run|stage1|diag [CKPT]|status|stop|cooldown [ITERS]|swa [LAST_K]|eval [CKPT]|search [CKPT]]"
    exit 1
    ;;
esac

# Detach into background by default on Vast (set BG=0 for foreground / tmux)
if [ "$BG" = "1" ] && [ -z "${_IN_BG:-}" ]; then
  if pgrep -f "train_v9\.py $RL_DIR|distill_v65\.py $DISTILL_DIR" >/dev/null 2>&1; then
    echo "ERROR: v12 job is already running for $OUT (run 'OUT=$OUT bash selfplay/launch_v12_vast.sh status' or 'stop' first)"
    exit 1
  fi
  _IN_BG=1 nohup "$SCRIPT_PATH" "$CMD" >> "$LOG" 2>&1 &
  echo "started v12 in background (PID $!); follow: tail -f $LOG"
  echo "status check: OUT=$OUT bash selfplay/launch_v12_vast.sh status"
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
  if [ "$GPU_INT" -lt 18 ]; then
    BS=2048; ACCUM=4; DISTILL_BS=2048
    [ "$GAMES_SET" = "0" ] && GAMES=4096
    [ "$DISTILL_GAMES_SET" = "0" ] && DISTILL_GAMES=4096
    say "detected <18 GiB GPU -> auto-tuned GAMES=$GAMES BS=$BS ACCUM=$ACCUM DISTILL_BS=$DISTILL_BS"
  else
    BS=4096; ACCUM=2; DISTILL_BS=4096
    say "detected >=18 GiB GPU -> auto-tuned GAMES=$GAMES DISTILL_GAMES=$DISTILL_GAMES BS=$BS ACCUM=$ACCUM (high SM occupancy + oak q_spread 50%)"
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

ARCH_ARGS=()
[ "$SWIGLU" = "1" ] && ARCH_ARGS+=(--swiglu)
[ "$EQUIVARIANT_ROLES" = "1" ] && ARCH_ARGS+=(--equivariant-roles)
[ "$GEN1_FEATURES" = "1" ] && ARCH_ARGS+=(--gen1-features)
[ "$GEN1_PRIORS" = "1" ] && ARCH_ARGS+=(--gen1-priors)
[ "$QK_POLICY" = "1" ] && ARCH_ARGS+=(--qk-policy)
[ "$SARSA_Q" = "1" ] && ARCH_ARGS+=(--sarsa-q)
[ "$MANUAL_ATTN" = "1" ] && ARCH_ARGS+=(--manual-attn)
[ "$V12_FEATURES" = "1" ] && ARCH_ARGS+=(--v12-features)
[ "$SIDE_POOL" = "1" ] && ARCH_ARGS+=(--side-pool)
[ "$VAL_LAYER" != "0" ] && ARCH_ARGS+=(--val-layer "$VAL_LAYER")
[ "$SWITCH_TOKENS" = "1" ] && ARCH_ARGS+=(--switch-tokens)
[ "$OPP_POL_HEAD" = "1" ] && ARCH_ARGS+=(--opp-pol-head)
[ "$HL_GAUSS_BINS" != "0" ] && ARCH_ARGS+=(--hl-gauss-bins "$HL_GAUSS_BINS")
[ "$JOINT_Q_HEAD" = "1" ] && ARCH_ARGS+=(--joint-q-head)
[ "$V12_AUX_HEADS" = "1" ] && ARCH_ARGS+=(--v12-aux-heads)

# --------------------------------------------------------------------------- #
# 6. Stage 0: 50-iter Half-Hearted Up-Distillation from v11 -> $DISTILL_DIR/best.pt
# --------------------------------------------------------------------------- #
RL_INIT="$INIT"
if [ -f "$RL_DIR/latest.pt" ]; then
  IS_V12_CK=$("$PYTHON" - "$RL_DIR/latest.pt" <<'PY'
import sys, torch
ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
print("1" if ck.get("cfg", {}).get("v12_features", False) else "0")
PY
)
  if [ "$IS_V12_CK" != "1" ]; then
    say "ERROR: $RL_DIR/latest.pt is NOT a v12 checkpoint (did you leave OUT=/root/work/v11 exported? Run 'unset OUT' or set OUT=/root/work/v12)"
    exit 1
  fi
  say "Stage 0 skipped: resuming v12 RL directly from $RL_DIR/latest.pt"
elif [ -n "$RL_INIT" ]; then
  [ -f "$RL_INIT" ] || { say "ERROR: INIT='$RL_INIT' not found"; exit 1; }
  say "Stage 0 skipped: starting v12 RL from INIT=$RL_INIT"
elif [ "$FROM_SCRATCH" = "1" ]; then
  say "Stage 0 skipped: starting v12 RL from scratch (FROM_SCRATCH=1)"
elif [ "$CMD" = "stage1" ] && [ -f "$DISTILL_DIR/best.pt" ]; then
  RL_INIT="$DISTILL_DIR/best.pt"
  say "Stage 0 skipped (stage1): starting from $RL_INIT"
elif [ -f "$DISTILL_DIR/gate_passed.json" ] && [ -f "$DISTILL_DIR/best.pt" ]; then
  RL_INIT="$DISTILL_DIR/best.pt"
  say "Stage 0 already complete (gate_passed.json); starting from $RL_INIT"
else
  [ -f "$TEACHER" ] || { say "ERROR: TEACHER='$TEACHER' not found"; exit 1; }
  say "Stage 0: half-hearted ${DISTILL_ITERS}-iter up-distill from $TEACHER (target_T=$DISTILL_TARGET_TEMP) -> $DISTILL_DIR"
  "$PYTHON" selfplay/py/distill_v65.py "$DISTILL_DIR" \
    --teacher "$TEACHER" \
    --tables selfplay/data/tables \
    --teams-a "$TEAMS_A" --teams-b "$TEAMS_B" --teams-c "$TEAMS_C" --shares "$SHARES" \
    --width "$WIDTH" --layers "$LAYERS" --ff "$FF" --emb "$EMB" \
    --belief-layer "$BELIEF_LAYER" --softcap "$SOFTCAP" \
    --aux-trunk-scale "$AUX_TRUNK_SCALE" \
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
# 7. Stage 1: v12 RL + oak q_spread + Decoupled Critic/Q + Speedups
# --------------------------------------------------------------------------- #
mkdir -p "$RL_DIR"

INIT_ARGS=()
[ -n "$RL_INIT" ] && [ ! -f "$RL_DIR/latest.pt" ] && INIT_ARGS+=(--init "$RL_INIT")

EVAL_ARGS=()
[ -n "$V11_CKPT" ] && [ -f "$V11_CKPT" ] && EVAL_ARGS+=(--eval-opponent "v11=sp:$V11_CKPT")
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

V12_RL_ARGS=(
  --q-spread-keep "$Q_SPREAD_KEEP" --q-spread-floor "$Q_SPREAD_FLOOR" --q-spread-warmup "$Q_SPREAD_WARMUP"
  --ht-top-frac "$HT_TOP_FRAC" --ht-low-frac "$HT_LOW_FRAC"
  --critic-steps "$CRITIC_STEPS" --critic-bs "$CRITIC_BS" --critic-lr-mult "$CRITIC_LR_MULT"
  --q-td-mix "$Q_TD_MIX"
  --opp-pol-weight "$OPP_POL_W" --joint-q-weight "$JOINT_Q_W"
  --v12-aux-weight "$V12_AUX_W" --priv-critic-weight "$PRIV_CRITIC_W"
  --aux-trunk-scale "$AUX_TRUNK_SCALE"
  --policy-lr-mult "$POLICY_LR_MULT" --emb-lr-mult "$EMB_LR_MULT"
  --gamma "$GAMMA" --lambda-adv "$LAMBDA_ADV" --lambda-value "$LAMBDA_VALUE"
  --adv-winsor "$ADV_WINSOR" --adv-target-rms "$ADV_TARGET_RMS" --hof-size "$HOF_SIZE"
  --cf-every "$CF_EVERY"
  --resign-thresh "$RESIGN_THRESH" --resign-keep-frac "$RESIGN_KEEP_FRAC"
  --random-lead-frac "$RANDOM_LEAD_FRAC" --turn-offset-frac "$TURN_OFFSET_FRAC"
  --target-kl "$TARGET_KL" --kl-early-stop "$KL_EARLY_STOP"
  --log-grad-split-every "$LOG_GRAD_SPLIT_EVERY"
)
[ "$FORCED_SKIP" = "1" ] && V12_RL_ARGS+=(--forced-skip)
[ "$ASYNC_COLLECT" = "1" ] && V12_RL_ARGS+=(--async-collect)
[ "$TIMEOUT_LOSS" = "1" ] && V12_RL_ARGS+=(--timeout-loss)
[ "$USE_PRIV_GAE" = "1" ] && V12_RL_ARGS+=(--use-priv-gae)
if [ -n "$TEACHER" ] && [ -f "$TEACHER" ] && [ "$TEACHER_KL" != "0" ] && [ "$TEACHER_KL" != "0.0" ]; then
  V12_RL_ARGS+=(--teacher-ckpt "$TEACHER" --teacher-kl "$TEACHER_KL" --teacher-kl-iters "$TEACHER_KL_ITERS")
fi

say "Stage 1: starting/resuming v12 PPO -> $RL_DIR"
say "  arch: d=$WIDTH L=$LAYERS ff=$FF val_layer=$VAL_LAYER manual_attn=$MANUAL_ATTN v12f=$V12_FEATURES side_pool=$SIDE_POOL sw_tok=$SWITCH_TOKENS opp_pol=$OPP_POL_HEAD hl_bins=$HL_GAUSS_BINS jq=$JOINT_Q_HEAD aux=$V12_AUX_HEADS"
say "  rl:   oak_qsp=${Q_SPREAD_KEEP}(fl=${Q_SPREAD_FLOOR}@it${Q_SPREAD_WARMUP}) csteps=${CRITIC_STEPS}xbs${CRITIC_BS} gamma=${GAMMA} td=${LAMBDA_VALUE} gae=${LAMBDA_ADV} mmd=${MMD_KL}@${MMD_EMA} hof=${HOF_SIZE} resign=${RESIGN_THRESH} cf_every=${CF_EVERY}"

"$PYTHON" selfplay/py/train_v9.py "$RL_DIR" \
  ${INIT_ARGS[@]+"${INIT_ARGS[@]}"} \
  --tables selfplay/data/tables \
  --teams-a "$TEAMS_A" --teams-b "$TEAMS_B" --teams-c "$TEAMS_C" --shares "$SHARES" \
  --width "$WIDTH" --layers "$LAYERS" --ff "$FF" --emb "$EMB" \
  --belief-layer "$BELIEF_LAYER" --softcap "$SOFTCAP" \
  ${ARCH_ARGS[@]+"${ARCH_ARGS[@]}"} \
  ${V12_RL_ARGS[@]+"${V12_RL_ARGS[@]}"} \
  --q-weight "$Q_WEIGHT" \
  --attack-switch-magnet "$ATTACK_SWITCH_MAGNET" \
  ${EXP3_ARGS[@]+"${EXP3_ARGS[@]}"} \
  --games "$GAMES" --turns "$TURNS" --batch-size "$BS" --accum "$ACCUM" --epochs "$EPOCHS" --lanes "$LANES" \
  --threads "$THREADS" \
  --temp-min "$TEMP_MIN" --temp-max "$TEMP_MAX" \
  --unif-frac "$UNIF_FRAC" --pfsp-frac "$PFSP_FRAC" --pfsp-power "$PFSP_POWER" --pfsp-eps "$PFSP_EPS" \
  --pool-size "$POOL_SIZE" --pool-every "$POOL_EVERY" --pool-switch-every "$POOL_SWITCH_EVERY" \
  --pool-wr-cap "$POOL_WR_CAP" --pool-min-iter "$POOL_MIN_ITER" ${ANCHOR_ARGS[@]+"${ANCHOR_ARGS[@]}"} \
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
