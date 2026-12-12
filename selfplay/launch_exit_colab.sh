#!/usr/bin/env bash
# Single-command, idempotent Pure-ExIt training launcher for Google Colab (L4 / A100) and Linux GPUs.
# Runs in the FOREGROUND by default so Colab keeps the runtime active and streams live logs.
# Every stage is resumable: if Colab disconnects, simply re-run this exact script!
#
# Pipeline:
#   Stage -1 : Bootstrap Zig 0.16 + libpkrl.so + tables + hl_05_26 + strong_teams2 (all cached on local SSD)
#   Stage  0 : Born-Again distillation from selfplay/models/v1_ema_5500.pt -> stateless LoxiasModel
#              (skipped automatically once $OUT/distill/gate_passed.json or $OUT/exit/latest.pt exists)
#   Stage  1 : Pure ExIt training (train_exit.py, zero PPO policy loss, pdeep_eq equilibrium search,
#              KataGo playout-cap fast_frac=0.75, PFSP pool, built-in EMA+search vs EMA litmus eval)
#
# Usage:
#   bash selfplay/launch_exit_colab.sh                     # start or resume full pipeline (default ~8.74M)
#   SIZE=4m bash selfplay/launch_exit_colab.sh             # faster ~4.2M LoxiasModel variant
#   bash selfplay/launch_exit_colab.sh stage1              # skip remaining Stage 0 early -> Stage 1
#   bash selfplay/launch_exit_colab.sh cooldown [ITERS]    # WSD LR cooldown (default 400 iters) + auto SWA
#   bash selfplay/launch_exit_colab.sh swa [LAST_K]        # build $OUT/exit/swa.pt from last K ema_*.pt
#   bash selfplay/launch_exit_colab.sh eval [CKPT]         # 4000-game T=1/T=0 eval vs v1, w10000, base
#
# Common env overrides:
#   OUT=/content/drive/MyDrive/metamon_exit/run1           # persistent output dir (Google Drive on Colab)
#   SIZE=8m|4m                                             # model preset (or set WIDTH/LAYERS/FF/EMB)
#   GAMES=1024 POL_BS=1024 VAL_BS=2048 MAX_BATCH=4096      # throughput / batch sizing
#   SEARCH_PRESET=pdeep_eq DEPTH_RAMP_ITER=400             # search operator & depth 2 -> 3 ramp
#   TEACHER=selfplay/models/v1_ema_5500.pt                 # starting teacher checkpoint
#   INIT=/path/to/loxias.pt                                # skip Stage 0 and start from a LoxiasModel ckpt
#   BG=1                                                   # run in background (for SSH VMs, NOT Colab)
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
    OUT="/content/drive/MyDrive/metamon_exit/v1_ema5500"
  elif [ "$IS_COLAB" = "1" ]; then
    OUT="/content/metamon_exit/v1_ema5500"
  else
    OUT="$REPO_ROOT/runs/exit_v1_ema5500"
  fi
fi

# Keep Zig/pkmn deps and torch.compile cache on FAST local SSD (never on Google Drive FUSE!)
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
# 2. Model Size Preset & Hyperparameters (override any via env vars)
# --------------------------------------------------------------------------- #
SIZE=${SIZE:-8m}
case "$SIZE" in
  8m|8M|default)
    WIDTH=${WIDTH:-320}; LAYERS=${LAYERS:-8}; FF=${FF:-896}; EMB=${EMB:-32}
    ;;
  4m|4M|small|fast)
    WIDTH=${WIDTH:-256}; LAYERS=${LAYERS:-6}; FF=${FF:-640}; EMB=${EMB:-24}
    ;;
  *)
    echo "ERROR: unknown SIZE='$SIZE' (use '8m' or '4m', or set WIDTH/LAYERS/FF/EMB directly)"
    exit 1
    ;;
esac
BELIEF_LAYER=${BELIEF_LAYER:-3}
SOFTCAP=${SOFTCAP:-30.0}

# Checkpoints
TEACHER=${TEACHER:-selfplay/models/v1_ema_5500.pt}
TEACHER_NAME=${TEACHER_NAME:-v1}
BASE=${BASE:-selfplay/models/soup_second_half.pt}
W10000=${W10000:-selfplay/models/weights_10000.pt}
INIT=${INIT:-}

# Team mixture (3-way equal: superpool / hl_05_26 / strong_teams2)
TEAMS_A=${TEAMS_A:-selfplay/teams/superpool/gen1ou}
TEAMS_B=${TEAMS_B:-selfplay/data/teams/hl_05_26/gen1ou}
TEAMS_C=${TEAMS_C:-selfplay/teams/strong_teams2/gen1ou}
SHARES=${SHARES:-1,1,1}

# Stage 0: Born-Again Distillation from v1_ema_5500.pt -> stateless LoxiasModel
DISTILL_ITERS=${DISTILL_ITERS:-150}
DISTILL_GAMES=${DISTILL_GAMES:-4096}
DISTILL_TURNS=${DISTILL_TURNS:-32}
DISTILL_BS=${DISTILL_BS:-4096}
DISTILL_OPT=${DISTILL_OPT:-muon}
DISTILL_MUON_RATIO=${DISTILL_MUON_RATIO:-1.5}
DISTILL_TEACHER_TEMP=${DISTILL_TEACHER_TEMP:-1.0}
DISTILL_TARGET_TEMP=${DISTILL_TARGET_TEMP:-1.0}
DISTILL_EVAL_TEMP=${DISTILL_EVAL_TEMP:-1.0}
DISTILL_SCEN_FRAC=${DISTILL_SCEN_FRAC:-0.10}
DISTILL_BEL_MIX=${DISTILL_BEL_MIX:-0.30}
DISTILL_BEL_MIX_ITERS=${DISTILL_BEL_MIX_ITERS:-80}
GATE=${GATE:-0.495}
GATE_CONFIRM=${GATE_CONFIRM:-2}

# Stage 1: Pure ExIt (Zero PPO policy loss)
SEARCH_PRESET=${SEARCH_PRESET:-pdeep_qre}
WORLDS=${WORLDS:-4}
K_OWN=${K_OWN:-4}
K_OPP=${K_OPP:-4}
PDEEP_DEPTH=${PDEEP_DEPTH:-2}
DEPTH_RAMP_ITER=${DEPTH_RAMP_ITER:-400}
TAU=${TAU:-0.02}
QRE_ALPHA=${QRE_ALPHA:-0.40}
VALUE_SCALE=${VALUE_SCALE:-50.0}
SKIP_PRIOR=${SKIP_PRIOR:-0.98}

GAMES_SET_BY_USER=0
[ -n "${GAMES:-}" ] && GAMES_SET_BY_USER=1
GAMES=${GAMES:-1024}
TURNS=${TURNS:-32}
LANES=${LANES:-2}
FAST_FRAC=${FAST_FRAC:-0.75}
FAST_MODE=${FAST_MODE:-policy}
FAST_TEMP=${FAST_TEMP:-0.65}
FAST_DIR_EPS=${FAST_DIR_EPS:-0.05}
SEARCH_TEMP=${SEARCH_TEMP:-0.75}
MAX_BATCH=${MAX_BATCH:-4096}
SCENARIO_FRAC=${SCENARIO_FRAC:-0.15}
EG_RESCORE=${EG_RESCORE:-10000}
OVO_PER_STEP=${OVO_PER_STEP:-32}

# Replay buffers & minibatches (Drive-friendly: latest.pt ~850 MB, ema_*.pt ~35 MB)
POL_BUF_CAP=${POL_BUF_CAP:-150000}
VAL_BUF_CAP=${VAL_BUF_CAP:-300000}
POL_BS=${POL_BS:-1024}
VAL_BS=${VAL_BS:-2048}
REPLAY_RATIO=${REPLAY_RATIO:-2.0}
STEPS_PER_ITER=${STEPS_PER_ITER:-0}

# Pure-ExIt optimization & regularization
OPT=${OPT:-muon}
MUON_LR_RATIO=${MUON_LR_RATIO:-0.8}
LR_SCHEDULE=${LR_SCHEDULE:-wsd}
LR_MAX=${LR_MAX:-1e-4}
LR_MIN=${LR_MIN:-1e-5}
LR_WARMUP=${LR_WARMUP:-40}
EMA=${EMA:-0.998}
VALUE_WARMUP=${VALUE_WARMUP:-5}
VALUE_WEIGHT=${VALUE_WEIGHT:-1.5}
VALUE_TRUNK_SCALE=${VALUE_TRUNK_SCALE:-0.5}
OPPACT_W=${OPPACT_W:-0.10}
KATAGO_W=${KATAGO_W:-0.12}
BELIEF_W=${BELIEF_W:-0.08}
QADV_W=${QADV_W:-0.15}
MMD_KL=${MMD_KL:-0.008}
MMD_EMA=${MMD_EMA:-0.9995}
ENTROPY_FLOOR=${ENTROPY_FLOOR:-0.35}
ENTROPY_FLOOR_W=${ENTROPY_FLOOR_W:-0.05}

# PFSP opponent pool
POOL_FRAC=${POOL_FRAC:-0.30}
POOL_SIZE=${POOL_SIZE:-20}
POOL_EVERY=${POOL_EVERY:-50}

# Cooldown & SWA (enabled via `cooldown` subcommand or COOLDOWN_FROM > 0)
COOLDOWN_FROM=${COOLDOWN_FROM:-0}
COOLDOWN_ITERS=${COOLDOWN_ITERS:-400}
COOLDOWN_SHAPE=${COOLDOWN_SHAPE:-sqrt}
COOLDOWN_SAVE_EVERY=${COOLDOWN_SAVE_EVERY:-50}
STOP_AFTER_COOLDOWN=${STOP_AFTER_COOLDOWN:-1}
SWA_LAST=${SWA_LAST:-8}

# Checkpointing & evaluation
ITERATIONS=${ITERATIONS:-100000}
SAVE_EVERY=${SAVE_EVERY:-50}
EVAL_EVERY=${EVAL_EVERY:-100}
EVAL_GAMES=${EVAL_GAMES:-2000}
EVAL_SEARCH_GAMES=${EVAL_SEARCH_GAMES:-200}
COMPILE=${COMPILE:-auto}
SEED=${SEED:-0}

mkdir -p "$OUT"
LOG=${LOG:-$OUT/colab.log}
DISTILL_DIR="$OUT/distill"
EXIT_DIR="$OUT/exit"

say() { echo "$(date '+%F %T') [exit-colab] $*"; }

# Optional background mode (for SSH VMs; keep BG=0 on Colab!)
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
    say "building SWA checkpoint ($EXIT_DIR/swa.pt) from last $K ema_*.pt checkpoints..."
    exec "$PYTHON" selfplay/py/swa_ckpts.py "$EXIT_DIR/swa.pt" \
      --dir "$EXIT_DIR" --pattern "ema_*.pt" --last "$K" --overwrite
    ;;
  eval)
    DEPS_DIR="$DEPS_DIR" PYTHON="$PYTHON" bash selfplay/bootstrap.sh
    if [ "$TEAMS_C" != "none" ] && [ ! -d "$TEAMS_C" ]; then
      "$PYTHON" selfplay/py/fetch_strong_teams2.py || { TEAMS_C="none"; SHARES="1,1"; }
    fi
    CKPT="${2:-}"
    if [ -z "$CKPT" ]; then
      if [ -f "$EXIT_DIR/swa.pt" ]; then
        CKPT="$EXIT_DIR/swa.pt"
      elif [ -f "$EXIT_DIR/latest.pt" ]; then
        CKPT="$EXIT_DIR/latest.pt"
      else
        echo "ERROR: no $EXIT_DIR/swa.pt or $EXIT_DIR/latest.pt found (pass checkpoint path explicitly)"
        exit 1
      fi
    fi
    EVAL_OPPS=()
    [ -f "$TEACHER" ] && EVAL_OPPS+=(--opponent "${TEACHER_NAME}=sp:$TEACHER")
    [ "$TEACHER" != "selfplay/models/v1_ema_5500.pt" ] && [ -f "selfplay/models/v1_ema_5500.pt" ] && EVAL_OPPS+=(--opponent "v1=sp:selfplay/models/v1_ema_5500.pt")
    [ -f "$W10000" ] && EVAL_OPPS+=(--opponent "w10000=pv:$W10000")
    [ "$TEACHER" != "$BASE" ] && [ -f "$BASE" ] && EVAL_OPPS+=(--opponent "base=sp:$BASE")
    EC="$TEAMS_C"
    ES="$SHARES"
    if [ "$EC" = "none" ] || [ ! -d "$EC" ]; then
      EC="$TEAMS_A"
      ES="1,1,0"
    fi
    say "evaluating $CKPT (${EVAL_GAMES_FINAL:-4000} games per matchup, T=1.0 & T=0.0)..."
    exec "$PYTHON" selfplay/py/eval_v7_swa.py --ckpt "$CKPT" \
      --games "${EVAL_GAMES_FINAL:-4000}" --temps 1.0 0.0 \
      --teams-a "$TEAMS_A" --teams-b "$TEAMS_B" --teams-c "$EC" --shares "$ES" \
      "${EVAL_OPPS[@]}"
    ;;
  stage1)
    if [ -f "$DISTILL_DIR/gate_passed.json" ]; then
      say "Stage 0 already marked complete: $(cat "$DISTILL_DIR/gate_passed.json")"
    else
      [ -f "$DISTILL_DIR/best.pt" ] || { echo "ERROR: no $DISTILL_DIR/best.pt found; run Stage 0 first"; exit 1; }
      echo "{\"forced\": true, \"at\": \"$(date '+%F %T')\"}" > "$DISTILL_DIR/gate_passed.json"
      say "marked Stage 0 complete -> proceeding to Stage 1 from $DISTILL_DIR/best.pt"
    fi
    ;;
  cooldown)
    CD_LEN="${2:-$COOLDOWN_ITERS}"
    [ -f "$EXIT_DIR/latest.pt" ] || { echo "ERROR: no $EXIT_DIR/latest.pt to cool down from"; exit 1; }
    CUR_IT=$("$PYTHON" - "$EXIT_DIR/latest.pt" <<'PY'
import sys, torch
ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
print(int(ck["state"]["iteration"]))
PY
)
    COOLDOWN_FROM=$((CUR_IT + 1))
    COOLDOWN_ITERS="$CD_LEN"
    STOP_AFTER_COOLDOWN=1
    say "launching WSD cooldown: iters $COOLDOWN_FROM..$((COOLDOWN_FROM + COOLDOWN_ITERS)) -> auto SWA($SWA_LAST)"
    ;;
  run|"")
    ;;
  *)
    echo "Usage: bash selfplay/launch_exit_colab.sh [run|stage1|cooldown [ITERS]|swa [LAST_K]|eval [CKPT]]"
    exit 1
    ;;
esac

# --------------------------------------------------------------------------- #
# 4. Run Pipeline (tee stdout/stderr to $LOG in foreground)
# --------------------------------------------------------------------------- #
run_pipeline() {
  say "================================================================"
  say "Pure-ExIt Launcher | OUT=$OUT"
  say "Model: SIZE=$SIZE (d=$WIDTH L=$LAYERS ff=$FF emb=$EMB belin@L$BELIEF_LAYER)"
  say "Teacher: $TEACHER | Search: $SEARCH_PRESET (depth=$PDEEP_DEPTH -> ramp@$DEPTH_RAMP_ITER, w=$WORLDS, tau=$TAU)"
  say "================================================================"

  if [ "$IS_COLAB" = "1" ] && [ ! -d /content/drive/MyDrive ]; then
    say "WARNING: Google Drive is NOT mounted at /content/drive/MyDrive!"
    say "WARNING: Checkpoints in $OUT will be LOST if Colab disconnects!"
    say "WARNING: Mount Drive first with: from google.colab import drive; drive.mount('/content/drive')"
  fi

  # GPU & hardware probe
  GPU_INFO=$("$PYTHON" - <<'PY'
import os, torch
cpus = os.cpu_count() or 1
if not torch.cuda.is_available():
    print(f"NONE|0|0|{cpus}|0")
else:
    name = torch.cuda.get_device_name(0)
    cc_maj, cc_min = torch.cuda.get_device_capability(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    bf16 = int(torch.cuda.is_bf16_supported())
    print(f"{name}|{vram_gb:.1f}|{cc_maj}{cc_min}|{cpus}|{bf16}")
PY
)
  IFS='|' read -r GPU_NAME GPU_VRAM GPU_CC CPU_COUNT GPU_BF16 <<< "$GPU_INFO"
  say "Hardware: GPU=$GPU_NAME (${GPU_VRAM} GB, sm_${GPU_CC}, bf16=${GPU_BF16}) | CPUs=$CPU_COUNT"
  if [ "$GPU_NAME" = "NONE" ]; then
    say "WARNING: No CUDA GPU detected! On Colab, go to Runtime -> Change runtime type -> L4 or A100 GPU."
  elif echo "$GPU_NAME" | grep -qi "T4"; then
    say "WARNING: Tesla T4 detected (sm_75, no native bf16, slow CPUs). L4 or A100 is strongly recommended."
    if [ "$GAMES_SET_BY_USER" = "0" ]; then
      GAMES=512
      DISTILL_GAMES=2048
      say "Auto-adjusted GAMES=$GAMES, DISTILL_GAMES=$DISTILL_GAMES for T4."
    fi
  fi

  # Stage -1: Bootstrap Zig + libpkrl.so + tables + hl_05_26 + strong_teams2
  say "Stage -1: bootstrapping dependencies in DEPS_DIR=$DEPS_DIR ..."
  DEPS_DIR="$DEPS_DIR" PYTHON="$PYTHON" bash selfplay/bootstrap.sh

  if [ "$TEAMS_C" != "none" ] && [ ! -d "$TEAMS_C" ]; then
    say "fetching strong_teams2 (8,294 Gen 1 OU ladder teams)..."
    if ! "$PYTHON" selfplay/py/fetch_strong_teams2.py; then
      say "WARNING: fetch_strong_teams2.py failed; falling back to 2-way team mix (superpool + hl_05_26)"
      TEAMS_C="none"
      SHARES="1,1"
    fi
  fi

  # Stage 0: Distill v1_ema_5500.pt -> stateless LoxiasModel (auto-skipped if already done)
  STAGE1_INIT="$DISTILL_DIR/best.pt"
  if [ -n "$INIT" ]; then
    [ -f "$INIT" ] || { say "ERROR: missing INIT checkpoint at $INIT"; exit 1; }
    STAGE1_INIT="$INIT"
    say "Stage 0 skipped: using explicit INIT=$INIT"
  elif [ -f "$EXIT_DIR/latest.pt" ]; then
    say "Stage 0 skipped: resuming Stage 1 directly from $EXIT_DIR/latest.pt"
  elif [ -f "$DISTILL_DIR/gate_passed.json" ] && [ -f "$DISTILL_DIR/best.pt" ]; then
    say "Stage 0 already complete ($(cat "$DISTILL_DIR/gate_passed.json")): using $DISTILL_DIR/best.pt"
  else
    [ -f "$TEACHER" ] || { say "ERROR: missing teacher checkpoint at $TEACHER"; exit 1; }
    DISTILL_EXTRA_EVAL=()
    [ "$TEACHER" != "$BASE" ] && [ -f "$BASE" ] && DISTILL_EXTRA_EVAL+=(--eval-opponent "base=sp:$BASE")
    [ -f "$W10000" ] && DISTILL_EXTRA_EVAL+=(--eval-opponent "w10000=pv:$W10000")

    say "Stage 0: distilling $TEACHER -> $DISTILL_DIR (d=$WIDTH L=$LAYERS ff=$FF, target_T=$DISTILL_TARGET_TEMP, act_T=$DISTILL_TEACHER_TEMP, eval_T=$DISTILL_EVAL_TEMP, max $DISTILL_ITERS iters, stop@$GATE)"
    "$PYTHON" selfplay/py/distill_v65.py "$DISTILL_DIR" \
      --teacher "$TEACHER" --teacher-temp "$DISTILL_TEACHER_TEMP" \
      --target-temp "$DISTILL_TARGET_TEMP" --eval-temp "$DISTILL_EVAL_TEMP" \
      --width "$WIDTH" --layers "$LAYERS" --ff "$FF" --emb "$EMB" \
      --belief-layer "$BELIEF_LAYER" --softcap "$SOFTCAP" \
      --belief-mix-start "$DISTILL_BEL_MIX" --belief-mix-end 0.0 --belief-mix-iters "$DISTILL_BEL_MIX_ITERS" \
      --scenario-frac "$DISTILL_SCEN_FRAC" \
      --optimizer "$DISTILL_OPT" --muon-lr-ratio "$DISTILL_MUON_RATIO" \
      --games "$DISTILL_GAMES" --turns "$DISTILL_TURNS" --batch-size "$DISTILL_BS" \
      --iterations "$DISTILL_ITERS" --value-trunk-scale "$VALUE_TRUNK_SCALE" \
      --oppact-weight "$OPPACT_W" --katago-weight "$KATAGO_W" --belief-weight "$BELIEF_W" \
      --dagger-prob 0.5 --dagger-start 15 \
      --eval-every 25 --eval-games "$EVAL_GAMES" \
      --stop-score "$GATE" --stop-confirm "$GATE_CONFIRM" \
      --compile "$COMPILE" --seed "$SEED" \
      ${DISTILL_EXTRA_EVAL[@]+"${DISTILL_EXTRA_EVAL[@]}"} \
      --tables selfplay/data/tables \
      --teams-a "$TEAMS_A" --teams-b "$TEAMS_B" --teams-c "$TEAMS_C" --shares "$SHARES"

    if [ ! -f "$DISTILL_DIR/gate_passed.json" ] && [ -f "$DISTILL_DIR/best.pt" ]; then
      echo "{\"completed_iters\": $DISTILL_ITERS, \"at\": \"$(date '+%F %T')\"}" > "$DISTILL_DIR/gate_passed.json"
    fi
    [ -f "$DISTILL_DIR/best.pt" ] || { say "ERROR: Stage 0 finished without $DISTILL_DIR/best.pt"; exit 1; }
  fi

  # Stage 1: Pure ExIt Training (Zero PPO policy loss)
  V1_CKPT=${V1_CKPT:-selfplay/models/v1_ema_5500.pt}
  POOL_ANCHOR_ARGS=()
  [ -f "$TEACHER" ] && POOL_ANCHOR_ARGS+=(--pool-anchor "${TEACHER_NAME}=sp:$TEACHER")
  [ "$TEACHER" != "$V1_CKPT" ] && [ -f "$V1_CKPT" ] && POOL_ANCHOR_ARGS+=(--pool-anchor "v1=sp:$V1_CKPT")
  [ -f "$W10000" ] && POOL_ANCHOR_ARGS+=(--pool-anchor "w10000=pv:$W10000")

  EVAL_OPP_ARGS=()
  [ -f "$TEACHER" ] && EVAL_OPP_ARGS+=(--eval-opponent "${TEACHER_NAME}=sp:$TEACHER")
  [ "$TEACHER" != "$V1_CKPT" ] && [ -f "$V1_CKPT" ] && EVAL_OPP_ARGS+=(--eval-opponent "v1=sp:$V1_CKPT")
  [ -f "$W10000" ] && EVAL_OPP_ARGS+=(--eval-opponent "w10000=pv:$W10000")
  [ "$TEACHER" != "$BASE" ] && [ -f "$BASE" ] && EVAL_OPP_ARGS+=(--eval-opponent "base=sp:$BASE")

  INIT_ARGS=()
  if [ ! -f "$EXIT_DIR/latest.pt" ]; then
    INIT_ARGS+=(--init "$STAGE1_INIT")
  fi

  CD_ARGS=()
  if [ "$COOLDOWN_FROM" -gt 0 ]; then
    CD_ARGS+=(--cooldown-from "$COOLDOWN_FROM" --cooldown-iters "$COOLDOWN_ITERS" \
              --cooldown-shape "$COOLDOWN_SHAPE" --cooldown-save-every "$COOLDOWN_SAVE_EVERY")
    [ "$STOP_AFTER_COOLDOWN" = "1" ] && CD_ARGS+=(--stop-after-cooldown)
  fi

  say "Stage 1: starting/resuming train_exit.py -> $EXIT_DIR"
  say "  search=$SEARCH_PRESET(d=$PDEEP_DEPTH,ramp=$DEPTH_RAMP_ITER,w=$WORLDS,k=${K_OWN}x${K_OPP},tau=$TAU,qre_a=$QRE_ALPHA,vs=$VALUE_SCALE) fast_frac=$FAST_FRAC(T=$FAST_TEMP,dir=$FAST_DIR_EPS) sr_T=$SEARCH_TEMP"
  say "  games=${GAMES}x${TURNS} lanes=$LANES pol_bs=$POL_BS val_bs=$VAL_BS buf=${POL_BUF_CAP}/${VAL_BUF_CAP} save_every=$SAVE_EVERY"

  "$PYTHON" selfplay/py/train_exit.py "$EXIT_DIR" \
    ${INIT_ARGS[@]+"${INIT_ARGS[@]}"} \
    --search-preset "$SEARCH_PRESET" \
    --worlds "$WORLDS" --k-own "$K_OWN" --k-opp "$K_OPP" \
    --pdeep-depth "$PDEEP_DEPTH" --depth-ramp-iter "$DEPTH_RAMP_ITER" \
    --tau "$TAU" --qre-alpha "$QRE_ALPHA" --value-scale "$VALUE_SCALE" --skip-prior "$SKIP_PRIOR" \
    --games "$GAMES" --turns "$TURNS" --lanes "$LANES" \
    --fast-frac "$FAST_FRAC" --fast-mode "$FAST_MODE" --fast-temp "$FAST_TEMP" --fast-dir-eps "$FAST_DIR_EPS" \
    --search-temp "$SEARCH_TEMP" \
    --max-batch "$MAX_BATCH" --scenario-frac "$SCENARIO_FRAC" \
    --eg-rescore "$EG_RESCORE" --ovo-per-step "$OVO_PER_STEP" \
    --pol-buf-cap "$POL_BUF_CAP" --val-buf-cap "$VAL_BUF_CAP" \
    --pol-batch-size "$POL_BS" --val-batch-size "$VAL_BS" \
    --steps-per-iter "$STEPS_PER_ITER" --replay-ratio "$REPLAY_RATIO" \
    --optimizer "$OPT" --muon-lr-ratio "$MUON_LR_RATIO" \
    --lr-schedule "$LR_SCHEDULE" --lr-max "$LR_MAX" --lr-min "$LR_MIN" --lr-warmup-iters "$LR_WARMUP" \
    --ema "$EMA" --value-warmup "$VALUE_WARMUP" \
    --value-weight "$VALUE_WEIGHT" --value-trunk-scale "$VALUE_TRUNK_SCALE" \
    --oppact-weight "$OPPACT_W" --katago-weight "$KATAGO_W" --belief-weight "$BELIEF_W" \
    --qadv-w "$QADV_W" --mmd-kl "$MMD_KL" --mmd-ema "$MMD_EMA" \
    --entropy-floor "$ENTROPY_FLOOR" --entropy-floor-w "$ENTROPY_FLOOR_W" \
    --pool-frac "$POOL_FRAC" --pool-size "$POOL_SIZE" --pool-every "$POOL_EVERY" \
    ${POOL_ANCHOR_ARGS[@]+"${POOL_ANCHOR_ARGS[@]}"} \
    ${EVAL_OPP_ARGS[@]+"${EVAL_OPP_ARGS[@]}"} \
    ${CD_ARGS[@]+"${CD_ARGS[@]}"} \
    --iterations "$ITERATIONS" \
    --save-every "$SAVE_EVERY" --eval-every "$EVAL_EVERY" \
    --eval-games "$EVAL_GAMES" --eval-search-games "$EVAL_SEARCH_GAMES" \
    --compile "$COMPILE" --seed "$SEED" \
    --tables selfplay/data/tables \
    --teams-a "$TEAMS_A" --teams-b "$TEAMS_B" --teams-c "$TEAMS_C" --shares "$SHARES"

  if [ "$STOP_AFTER_COOLDOWN" = "1" ] && [ "$COOLDOWN_FROM" -gt 0 ]; then
    say "cooldown completed: building SWA checkpoint ($EXIT_DIR/swa.pt from last $SWA_LAST checkpoints >= iter $COOLDOWN_FROM)..."
    "$PYTHON" selfplay/py/swa_ckpts.py "$EXIT_DIR/swa.pt" \
      --dir "$EXIT_DIR" --pattern "ema_*.pt" \
      --from-iter "$COOLDOWN_FROM" --last "$SWA_LAST" --overwrite
    say "SWA checkpoint ready: $EXIT_DIR/swa.pt"
  fi
  say "Pure-ExIt run finished cleanly (re-run this script anytime to resume)."
}

run_pipeline 2>&1 | tee -i -a "$LOG"
