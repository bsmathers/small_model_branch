#!/usr/bin/env bash
# Single-command, idempotent v9 PPO training launcher for Google Colab (L4 / A100) and Linux GPUs.
# Runs in the FOREGROUND by default so Colab stays active and streams live logs (also saved to $OUT/colab.log).
# Every stage is resumable: if Colab disconnects, simply re-run this exact script!
#
# Implements the 7-part v9 PPO recipe (train_v9.py):
#   1. Ataraxos-style stateless Muon PPO (gamma=1, GAE) + random per-game temp T in [0.7, 1.8]
#   2. League matchmaking: 40% uniform historical / 40% exploitability PFSP / 20% latest self-play
#   3. Normalized entropy floor: L_H = lambda * max(0, 0.25 - E[H(pi)/log|A|]) (excl. forced)
#   4. Opponent dropout: 20% of games add Gaussian noise to opponent logits at each decision
#   5. Aux MC search critic: separate mc_value_head; 20% of games play T=3 for 4-10 turns then resume
#   6. Multistep EMA value consistency: E[(V(s_t) - sg[V_EMA(s_{t+k})])^2], k in {1,2,4}, terminal when reached
#   7. Persistent parameter noise: per-game Gaussian perturbation on opponent policy-head weights
#
# Usage:
#   # Start directly from an existing distilled LoxiasModel checkpoint (recommended on Colab):
#   INIT=/content/drive/MyDrive/metamon_exit/base_soft_qre/distill/best.pt bash selfplay/launch_v9_colab.sh
#
#   # Or start from scratch (no distillation):
#   FROM_SCRATCH=1 bash selfplay/launch_v9_colab.sh
#
#   # Or auto-distill softened soup_second_half.pt -> train_v9.py:
#   bash selfplay/launch_v9_colab.sh
#
# Subcommands:
#   bash selfplay/launch_v9_colab.sh cooldown [ITERS]   # WSD LR cooldown (default 400 iters) + auto SWA
#   bash selfplay/launch_v9_colab.sh swa [LAST_K]       # build $OUT/rl/swa.pt from last K ema_*.pt
#   bash selfplay/launch_v9_colab.sh eval [CKPT]        # 4000-game T=1/T=0 eval vs base, v1, w10000
set -euo pipefail

SCRIPT_PATH="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

export PYTHONUNBUFFERED=1
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"

PYTHON=${PYTHON:-$(command -v python || command -v python3)}
[ -n "$PYTHON" ] || { echo "ERROR: no python or python3 found"; exit 1; }

# --------------------------------------------------------------------------- #
# 1. Colab / Storage / Cache Auto-Detection
# --------------------------------------------------------------------------- #
IS_COLAB=0
[ -d /content ] && IS_COLAB=1

if [ -z "${OUT:-}" ]; then
  if [ -d /content/drive/MyDrive ]; then
    OUT="/content/drive/MyDrive/metamon_v9/run1"
  elif [ "$IS_COLAB" = "1" ]; then
    OUT="/content/metamon_v9/run1"
  else
    OUT="$REPO_ROOT/runs/v9_run1"
  fi
fi

# Keep Zig/pkmn deps and torch.compile cache on FAST local SSD (never on Drive FUSE)
if [ -z "${DEPS_DIR:-}" ]; then
  if [ "$IS_COLAB" = "1" ]; then
    DEPS_DIR="/content/deps"
  else
    DEPS_DIR="/root/work/deps"
    [ -w /root ] 2>/dev/null || DEPS_DIR="$REPO_ROOT/.deps"
  fi
fi
if [ -z "${TORCHINDUCTOR_CACHE_DIR:-}" ] && [ "$IS_COLAB" = "1" ]; then
  export TORCHINDUCTOR_CACHE_DIR="/content/inductor_cache"
  mkdir -p "$TORCHINDUCTOR_CACHE_DIR"
fi

# --------------------------------------------------------------------------- #
# 2. Model & Recipe Hyperparameters (override any via env vars)
# --------------------------------------------------------------------------- #
WIDTH=${WIDTH:-320}; LAYERS=${LAYERS:-8}; FF=${FF:-896}; EMB=${EMB:-32}
BELIEF_LAYER=${BELIEF_LAYER:-3}; SOFTCAP=${SOFTCAP:-30.0}
POLICY_EXPERTS=${POLICY_EXPERTS:-0}; POLICY_HIDDEN=${POLICY_HIDDEN:-0}; POLICY_LR_MULT=${POLICY_LR_MULT:-1.0}

# Checkpoints & initialization
BASE=${BASE:-selfplay/models/soup_second_half.pt}
V1=${V1:-selfplay/models/v1_ema_5500.pt}
W10000=${W10000:-selfplay/models/weights_10000.pt}
TEACHER=${TEACHER:-$BASE}
TEACHER_NAME=${TEACHER_NAME:-base}
INIT=${INIT:-}
FROM_SCRATCH=${FROM_SCRATCH:-0}

# Team mixture (3-way equal: superpool / hl_05_26 / strong_teams2)
TEAMS_A=${TEAMS_A:-selfplay/teams/superpool/gen1ou}
TEAMS_B=${TEAMS_B:-selfplay/data/teams/hl_05_26/gen1ou}
TEAMS_C=${TEAMS_C:-selfplay/teams/strong_teams2/gen1ou}
SHARES=${SHARES:-1,1,1}

# Optional Stage 0 distillation (only runs if INIT="" and FROM_SCRATCH=0)
DISTILL_ITERS=${DISTILL_ITERS:-120}
DISTILL_GAMES=${DISTILL_GAMES:-4096}; DISTILL_TURNS=${DISTILL_TURNS:-32}; DISTILL_BS=${DISTILL_BS:-4096}
DISTILL_TEACHER_TEMP=${DISTILL_TEACHER_TEMP:-1.25}
DISTILL_TARGET_TEMP=${DISTILL_TARGET_TEMP:-2.0}
DISTILL_EVAL_TEMP=${DISTILL_EVAL_TEMP:-0.0}
DISTILL_GATE=${DISTILL_GATE:-0.475}; DISTILL_GATE_CONFIRM=${DISTILL_GATE_CONFIRM:-2}

# Stage 1: v9.5 Hybrid PPO + Active 1-Ply QRE Searched Games (Option 2B)
GAMES=${GAMES:-2048}; TURNS=${TURNS:-64}
BS_SET_BY_USER=0; [ -n "${BS:-}" ] && BS_SET_BY_USER=1
BS=${BS:-4096}; ACCUM=${ACCUM:-4}; EPOCHS=${EPOCHS:-1}; LANES=${LANES:-2}

# 1) Random game temperature
TEMP_MIN=${TEMP_MIN:-0.4}; TEMP_MAX=${TEMP_MAX:-1.6}
# 2) Elo-gated league matchmaking (40% uniform / 40% PFSP / 20% latest self-play + cross-lineage anchors)
UNIF_FRAC=${UNIF_FRAC:-0.40}; PFSP_FRAC=${PFSP_FRAC:-0.40}; PFSP_POWER=${PFSP_POWER:-2.0}
POOL_SIZE=${POOL_SIZE:-32}; POOL_EVERY=${POOL_EVERY:-50}; POOL_SWITCH_EVERY=${POOL_SWITCH_EVERY:-2}
POOL_WR_CAP=${POOL_WR_CAP:-0.62}
# Optional comma-separated strong external league anchors (avoid weak anchors like v1; keep base held out for eval!)
POOL_ANCHORS=${POOL_ANCHORS:-none}
# 3) Normalized entropy floor
ENTROPY_FLOOR=${ENTROPY_FLOOR:-0.25}; ENTROPY_FLOOR_W=${ENTROPY_FLOOR_W:-0.5}
# 4) Opponent dropout
OPP_DROPOUT_FRAC=${OPP_DROPOUT_FRAC:-0.20}; OPP_LOGIT_NOISE=${OPP_LOGIT_NOISE:-0.75}
# 5) Aux MC search critic (random T=3 burst throughout game + K=4 Randomized Prior ensemble)
MC_RAND_FRAC=${MC_RAND_FRAC:-0.20}
MC_RAND_START_MIN=${MC_RAND_START_MIN:-0}; MC_RAND_START_MAX=${MC_RAND_START_MAX:-25}
MC_RAND_MIN=${MC_RAND_MIN:-4}; MC_RAND_MAX=${MC_RAND_MAX:-10}
MC_RAND_TEMP=${MC_RAND_TEMP:-3.0}; MC_WEIGHT=${MC_WEIGHT:-1.0}; MC_POST_WEIGHT=${MC_POST_WEIGHT:-2.0}
MC_HEADS=${MC_HEADS:-4}; MC_PRIOR_SCALE=${MC_PRIOR_SCALE:-0.35}; MC_BOOT_PROB=${MC_BOOT_PROB:-0.50}
# 6) Multistep EMA value consistency + Active 1-ply QRE searched games (Option 2B) + PPO counterfactuals
CONS_WEIGHT=${CONS_WEIGHT:-0.5}; CONS_KS=${CONS_KS:-1,2,4}
CF_FRAC=${CF_FRAC:-0.015}; CF_MAX_PER_STEP=${CF_MAX_PER_STEP:-32}; CF_K=${CF_K:-4}; CF_WEIGHT=${CF_WEIGHT:-0.5}
EXIT_GAME_FRAC=${EXIT_GAME_FRAC:-0.12}; EXIT_WORLDS=${EXIT_WORLDS:-4}; EXIT_SKIP_PRIOR=${EXIT_SKIP_PRIOR:-0.96}
EXIT_ACT_TEMP=${EXIT_ACT_TEMP:-0.75}; EXIT_QRE_ALPHA=${EXIT_QRE_ALPHA:-0.40}; EXIT_VALUE_SCALE=${EXIT_VALUE_SCALE:-12.0}
EXIT_PI_WEIGHT=${EXIT_PI_WEIGHT:-0.25}
# 7) Persistent opponent policy-head parameter noise
OPP_PARAM_NOISE=${OPP_PARAM_NOISE:-0.15}

# Optimizer, schedule, aux heads (oak-main: filter_quantile=0 avoids hax/accuracy bias; max_turns=300 prevents stall loops)
OPT=${OPT:-muon}; MUON_LR_RATIO=${MUON_LR_RATIO:-0.5}
LR_SCHEDULE=${LR_SCHEDULE:-wsd}; LR_MAX=${LR_MAX:-1e-4}; LR_MIN=${LR_MIN:-3e-6}; LR_WARMUP=${LR_WARMUP:-50}
VALUE_WARMUP=${VALUE_WARMUP:-20}; VALUE_WEIGHT=${VALUE_WEIGHT:-2.0}; VALUE_TRUNK_SCALE=${VALUE_TRUNK_SCALE:-0.5}
FILTER_QUANTILE=${FILTER_QUANTILE:-0.0}; FILTER_MIN=${FILTER_MIN:-0.0}; MAX_TURNS=${MAX_TURNS:-300}
OPPACT_W=${OPPACT_W:-0.10}; KATAGO_W=${KATAGO_W:-0.12}; BELIEF_W=${BELIEF_W:-0.08}
SCENARIO_FRAC=${SCENARIO_FRAC:-0.10}; EG_RESCORE=${EG_RESCORE:-10000}; OVO_PER_STEP=${OVO_PER_STEP:-32}
MMD_KL=${MMD_KL:-0.0}; EMA=${EMA:-0.999}

# Cooldown, SWA, checkpointing & eval
COOLDOWN_FROM=${COOLDOWN_FROM:-0}; COOLDOWN_ITERS=${COOLDOWN_ITERS:-400}; COOLDOWN_SHAPE=${COOLDOWN_SHAPE:-sqrt}
COOLDOWN_SAVE_EVERY=${COOLDOWN_SAVE_EVERY:-50}; STOP_AFTER_COOLDOWN=${STOP_AFTER_COOLDOWN:-1}; SWA_LAST=${SWA_LAST:-8}
ITERATIONS=${ITERATIONS:-100000}; SAVE_EVERY=${SAVE_EVERY:-100}
EVAL_EVERY=${EVAL_EVERY:-200}; EVAL_GAMES=${EVAL_GAMES:-2000}
COMPILE=${COMPILE:-auto}; SEED=${SEED:-0}

mkdir -p "$OUT"
LOG=${LOG:-$OUT/colab.log}
DISTILL_DIR="$OUT/distill"
RL_DIR="$OUT/rl"

say() { echo "$(date '+%F %T') [v9-colab] $*"; }

# Optional background mode (for SSH VMs; keep BG=0 on Colab)
if [ "${BG:-0}" = "1" ] && [ -z "${_IN_BG:-}" ]; then
  _IN_BG=1 nohup "$SCRIPT_PATH" "$@" >> "$LOG" 2>&1 &
  echo "started in background (PID $!); follow: tail -f $LOG"
  exit 0
fi

# --------------------------------------------------------------------------- #
# 3. Utility Subcommands: swa / eval / stage1 / cooldown
# --------------------------------------------------------------------------- #
CMD="${1:-run}"
case "$CMD" in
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
  cooldown)
    CD_LEN="${2:-$COOLDOWN_ITERS}"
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
    say "starting WSD cooldown: iters $COOLDOWN_FROM..$((COOLDOWN_FROM + COOLDOWN_ITERS - 1)) -> auto SWA($SWA_LAST)"
    CMD="stage1"
    ;;
  stage1|run)
    ;;
  *)
    echo "Usage: bash selfplay/launch_v9_colab.sh [run|stage1|cooldown [ITERS]|swa [LAST_K]|eval [CKPT]]"
    exit 1
    ;;
esac

# Mirror output to $LOG in foreground mode
if [ "${BG:-0}" != "1" ] && [ -z "${_LOG_TEE:-}" ]; then
  export _LOG_TEE=1
  exec > >(tee -a "$LOG") 2>&1
fi

# --------------------------------------------------------------------------- #
# 4. Hardware Probe & Auto-Tuning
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
    BS=2048; ACCUM=8
    say "detected <18 GiB GPU -> auto-tuned BS=$BS ACCUM=$ACCUM"
  fi
fi

# --------------------------------------------------------------------------- #
# 5. Stage -1: Bootstrap Zig + libpkrl + Tables + Teams
# --------------------------------------------------------------------------- #
DEPS_DIR="$DEPS_DIR" PYTHON="$PYTHON" bash selfplay/bootstrap.sh

if [ "$TEAMS_C" != "none" ] && [ ! -d "$TEAMS_C" ]; then
  say "fetching strong_teams2 (8,294 Gen 1 OU ladder teams)..."
  "$PYTHON" selfplay/py/fetch_strong_teams2.py || {
    say "WARNING: fetch_strong_teams2 failed; falling back to 2-way teams (superpool + hl_05_26)"
    TEAMS_C="none"; SHARES="1,1"
  }
fi

# --------------------------------------------------------------------------- #
# 6. Stage 0: Optional Softened Distillation -> $DISTILL_DIR/best.pt
# --------------------------------------------------------------------------- #
RL_INIT="$INIT"
if [ -f "$RL_DIR/latest.pt" ]; then
  say "Stage 0 skipped: resuming train_v9 directly from $RL_DIR/latest.pt"
elif [ -n "$RL_INIT" ]; then
  [ -f "$RL_INIT" ] || { say "ERROR: INIT='$RL_INIT' not found"; exit 1; }
  say "Stage 0 skipped: starting train_v9 from INIT=$RL_INIT"
elif [ "$FROM_SCRATCH" = "1" ]; then
  say "Stage 0 skipped: starting train_v9 from scratch (FROM_SCRATCH=1)"
elif [ "$CMD" = "stage1" ] && [ -f "$DISTILL_DIR/best.pt" ]; then
  RL_INIT="$DISTILL_DIR/best.pt"
  say "Stage 0 skipped (stage1): starting from $RL_INIT"
elif [ -f "$DISTILL_DIR/gate_passed.json" ] && [ -f "$DISTILL_DIR/best.pt" ]; then
  RL_INIT="$DISTILL_DIR/best.pt"
  say "Stage 0 already complete (gate_passed.json); starting from $RL_INIT"
else
  [ -f "$TEACHER" ] || { say "ERROR: TEACHER='$TEACHER' not found"; exit 1; }
  say "Stage 0: distilling $TEACHER (target_T=$DISTILL_TARGET_TEMP) -> $DISTILL_DIR"
  "$PYTHON" selfplay/py/distill_v65.py "$DISTILL_DIR" \
    --teacher "$TEACHER" --teacher-name "$TEACHER_NAME" \
    --tables selfplay/data/tables \
    --teams-a "$TEAMS_A" --teams-b "$TEAMS_B" --teams-c "$TEAMS_C" --shares "$SHARES" \
    --width "$WIDTH" --layers "$LAYERS" --ff "$FF" --emb "$EMB" \
    --belief-layer "$BELIEF_LAYER" --softcap "$SOFTCAP" \
    --games "$DISTILL_GAMES" --turns "$DISTILL_TURNS" --batch-size "$DISTILL_BS" \
    --optimizer muon --muon-lr-ratio 1.5 --lr 3e-4 --min-lr 3e-5 \
    --teacher-temp "$DISTILL_TEACHER_TEMP" --target-temp "$DISTILL_TARGET_TEMP" --eval-temp "$DISTILL_EVAL_TEMP" \
    --iterations "$DISTILL_ITERS" --eval-every 25 --eval-games 2000 \
    --gate "$DISTILL_GATE" --gate-confirm "$DISTILL_GATE_CONFIRM" \
    --compile "$COMPILE" --seed "$SEED"
  RL_INIT="$DISTILL_DIR/best.pt"
  [ -f "$RL_INIT" ] || RL_INIT="$DISTILL_DIR/latest.pt"
  [ -f "$RL_INIT" ] || { say "ERROR: Stage 0 did not produce a checkpoint"; exit 1; }
fi

# --------------------------------------------------------------------------- #
# 7. Stage 1: v9 PPO Training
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

say "Stage 1: starting/resuming train_v9.py (v9.5 Option 2B) -> $RL_DIR"
say "  T=[$TEMP_MIN,$TEMP_MAX] league=${UNIF_FRAC}/${PFSP_FRAC}/SP(cap=${POOL_WR_CAP}) ent_floor=${ENTROPY_FLOOR}(w=${ENTROPY_FLOOR_W}) opp_drop=${OPP_DROPOUT_FRAC}(sig=${OPP_LOGIT_NOISE})"
say "  mc_rand=${MC_RAND_FRAC}(start=${MC_RAND_START_MIN}-${MC_RAND_START_MAX},len=${MC_RAND_MIN}-${MC_RAND_MAX}t@T=${MC_RAND_TEMP},heads=${MC_HEADS},prior=${MC_PRIOR_SCALE}) cons(k=${CONS_KS},w=${CONS_WEIGHT}) exit1p(g=${EXIT_GAME_FRAC},w=${EXIT_WORLDS},pi=${EXIT_PI_WEIGHT},cf=${CF_WEIGHT}) param_noise=${OPP_PARAM_NOISE}"

"$PYTHON" selfplay/py/train_v9.py "$RL_DIR" \
  ${INIT_ARGS[@]+"${INIT_ARGS[@]}"} \
  --tables selfplay/data/tables \
  --teams-a "$TEAMS_A" --teams-b "$TEAMS_B" --teams-c "$TEAMS_C" --shares "$SHARES" \
  --width "$WIDTH" --layers "$LAYERS" --ff "$FF" --emb "$EMB" \
  --belief-layer "$BELIEF_LAYER" --softcap "$SOFTCAP" \
  --policy-experts "$POLICY_EXPERTS" --policy-hidden "$POLICY_HIDDEN" --policy-lr-mult "$POLICY_LR_MULT" \
  --games "$GAMES" --turns "$TURNS" --batch-size "$BS" --accum "$ACCUM" --epochs "$EPOCHS" --lanes "$LANES" \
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
  --filter-quantile "$FILTER_QUANTILE" --filter-min "$FILTER_MIN" --max-turns "$MAX_TURNS" \
  --oppact-weight "$OPPACT_W" --katago-weight "$KATAGO_W" --belief-weight "$BELIEF_W" \
  --mmd-kl "$MMD_KL" --ema "$EMA" \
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
