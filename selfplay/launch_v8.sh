#!/usr/bin/env bash
# ./selfplay/launch_v8.sh : v8 ~8.7M LoxiasModel via Selective Shrink-and-Perturb + Heat-then-Cool + Exploiter Pool (ExIt Off).
# Defaults to /root/work/v7/rl/ema_3199.pt (falls back to latest v7 / v5 / v6, or override SRC_CKPT=...).
#   -1. bootstrap.sh + fetch_strong_teams2.py (3-way equal teams)
#    0. perturb_ckpt.py: shrink-and-perturb upper blocks/value_head (+ upgrade v5->v6.5 if needed) -> $OUT/perturbed.pt
#    1. exploiter (EXPLOITER_ITERS=250): fast frozen-target RL exploiter vs SRC_CKPT -> $OUT/exploiter
#    2. train_v65: 32k dec/step Muon PPO (no ExIt, fixed role/katago) with Heat (250 iters) -> Cool + Exploiter PFSP + WSD -> $OUT/rl
#
# Subcommands:
#   ./selfplay/launch_v8.sh                   # start or resume Stage 0 -> Exploiter -> Main RL
#   ./selfplay/launch_v8.sh stage2            # stop Exploiter early and launch Main RL
#   ./selfplay/launch_v8.sh cooldown [ITERS]  # start WSD cooldown from current iter (default 600) + auto-SWA
#   ./selfplay/launch_v8.sh swa [LAST_K]      # build $OUT/rl/swa.pt from last K (default 8) ema_*.pt checkpoints
#
# Follow: tail -f $LOG (or $OUT/exploiter/log.txt, $OUT/rl/log.txt)
BASE=${BASE:-selfplay/models/soup_second_half.pt}
OUT=${OUT:-/root/work/v8}

LATEST_V5_EMA=$(ls -v /root/work/v5/rl/ema_[0-9]*.pt 2>/dev/null | tail -n 1 || true)
LATEST_V6_EMA=$(ls -v /root/work/v6/rl/ema_[0-9]*.pt 2>/dev/null | tail -n 1 || true)
LATEST_V7_EMA=$(ls -v /root/work/v7/rl/ema_[0-9]*.pt 2>/dev/null | tail -n 1 || true)

V7_REF=""
if [ -f /root/work/v7/rl/ema_3199.pt ]; then
  V7_REF=/root/work/v7/rl/ema_3199.pt
elif [ -n "$LATEST_V7_EMA" ] && [ -f "$LATEST_V7_EMA" ]; then
  V7_REF="$LATEST_V7_EMA"
elif [ -f /root/work/v7/rl/swa.pt ]; then
  V7_REF=/root/work/v7/rl/swa.pt
elif [ -f /Users/macuser/model_weights/ema_3199.pt ]; then
  V7_REF=/Users/macuser/model_weights/ema_3199.pt
fi

if [ -z "${SRC_CKPT:-}" ]; then
  if [ -n "${INIT:-}" ]; then
    SRC_CKPT="$INIT"; SRC_NAME="init"
  elif [ -n "$V7_REF" ] && [ -f "$V7_REF" ]; then
    SRC_CKPT="$V7_REF"; SRC_NAME="v7"
  elif [ -n "$LATEST_V5_EMA" ] && [ -f "$LATEST_V5_EMA" ]; then
    SRC_CKPT="$LATEST_V5_EMA"; SRC_NAME="v5"
  elif [ -f /root/work/v5/rl/latest.pt ]; then
    SRC_CKPT=/root/work/v5/rl/latest.pt; SRC_NAME="v5"
  elif [ -f /root/work/v6/rl/ema0.9999_3000.pt ]; then
    SRC_CKPT=/root/work/v6/rl/ema0.9999_3000.pt; SRC_NAME="v6"
  elif [ -n "$LATEST_V6_EMA" ] && [ -f "$LATEST_V6_EMA" ]; then
    SRC_CKPT="$LATEST_V6_EMA"; SRC_NAME="v6"
  else
    SRC_CKPT=""
  fi
fi
SRC_CKPT=${SRC_CKPT:-}
SRC_NAME=${SRC_NAME:-src}

DEPS_DIR=${DEPS_DIR:-/root/work/v5/deps}
if [ ! -d "$DEPS_DIR" ] && [ -d /root/work/v6/deps ]; then
  DEPS_DIR=/root/work/v6/deps
fi
if [ ! -d "$DEPS_DIR" ] && [ -d /root/work/v7/deps ]; then
  DEPS_DIR=/root/work/v7/deps
fi
[ -d "$DEPS_DIR" ] || DEPS_DIR="$OUT/deps"

# 3-way equal team mixture
TEAMS_A=${TEAMS_A:-selfplay/teams/superpool/gen1ou}
TEAMS_B=${TEAMS_B:-selfplay/data/teams/hl_05_26/gen1ou}
TEAMS_C=${TEAMS_C:-selfplay/teams/strong_teams2/gen1ou}
SHARES=${SHARES:-1,1,1}

# Stage 0: Selective Shrink-and-Perturb (+ v5 -> v6.5 upgrade)
UPGRADE_V65=${UPGRADE_V65:-1}
BELIEF_LAYER=${BELIEF_LAYER:-3}; SOFTCAP=${SOFTCAP:-30.0}
TRUNK_FROM=${TRUNK_FROM:-4}
KEEP_LOW=${KEEP_LOW:-0.92}; KEEP_UPPER=${KEEP_UPPER:-0.55}
KEEP_VALUE=${KEEP_VALUE:-0.35}; KEEP_POLICY=${KEEP_POLICY:-0.70}; KEEP_AUX=${KEEP_AUX:-0.50}
PERTURB_SEED=${PERTURB_SEED:-42}

# Stage 1: Adversarial Exploiter vs unperturbed SRC_CKPT (0 disables)
EXPLOITER_ITERS=${EXPLOITER_ITERS:-250}
EXPLOITER_GAMES=${EXPLOITER_GAMES:-4096}; EXPLOITER_TURNS=${EXPLOITER_TURNS:-32}
EXPLOITER_BS=${EXPLOITER_BS:-4096}; EXPLOITER_ACCUM=${EXPLOITER_ACCUM:-4}

# Stage 2: Main v8 Big-Batch RL (32k dec/step, Heat -> Cool, fixed Muon + KataGo, ExIt Off)
GAMES=${GAMES:-8192}; TURNS=${TURNS:-32}; BS=${BS:-4096}; ACCUM=${ACCUM:-8}; EPOCHS=${EPOCHS:-1}
RL_OPT=${RL_OPT:-muon}; RL_MUON_RATIO=${RL_MUON_RATIO:-0.5}
POLICY_LOSS=${POLICY_LOSS:-ppo}
LR_SCHEDULE=${LR_SCHEDULE:-wsd}
LR_MAX=${LR_MAX:-3.5e-5}; LR_MIN=${LR_MIN:-3e-6}; LR_WARMUP=${LR_WARMUP:-50}; TOTAL_DEC=${TOTAL_DEC:-10e9}
COOLDOWN_FROM=${COOLDOWN_FROM:-1800}; COOLDOWN_ITERS=${COOLDOWN_ITERS:-600}; COOLDOWN_SHAPE=${COOLDOWN_SHAPE:-sqrt}
COOLDOWN_SAVE_EVERY=${COOLDOWN_SAVE_EVERY:-50}; STOP_AFTER_COOLDOWN=${STOP_AFTER_COOLDOWN:-1}; SWA_LAST=${SWA_LAST:-8}
LR_MULT_MAX=${LR_MULT_MAX:-1.0}; KL_EARLY_STOP=${KL_EARLY_STOP:-2.0}
VALUE_WARMUP=${VALUE_WARMUP:-20}; VALUE_TRUNK_SCALE=${VALUE_TRUNK_SCALE:-0.5}
OPPACT_W=${OPPACT_W:-0.10}; KATAGO_W=${KATAGO_W:-0.12}; BELIEF_W=${BELIEF_W:-0.08}
SCENARIO_FRAC=${SCENARIO_FRAC:-0.15}; EG_RESCORE=${EG_RESCORE:-10000}; OVO_PER_STEP=${OVO_PER_STEP:-32}
RESIGN_THRESH=${RESIGN_THRESH:-0.03}; RESIGN_STREAK=${RESIGN_STREAK:-2}; RESIGN_CAL_FRAC=${RESIGN_CAL_FRAC:-0.10}; RESIGN_MIN_TURN=${RESIGN_MIN_TURN:-6}
PRIV_CRITIC=${PRIV_CRITIC:-0}; CRITIC_WARMUP=${CRITIC_WARMUP:-100}; CRITIC_EPOCHS=${CRITIC_EPOCHS:-2}; CRITIC_LR=${CRITIC_LR:-3e-4}
HEAT_ITERS=${HEAT_ITERS:-250}; HEAT_MMD_KL=${HEAT_MMD_KL:-0.002}; HEAT_TARGET_ENT=${HEAT_TARGET_ENT:-0.40}
MMD_KL=${MMD_KL:-0.02}; MMD_EMA=${MMD_EMA:-0.9999}; TARGET_ENT=${TARGET_ENT:-0.28}
POOL_FRAC=${POOL_FRAC:-0.40}; POOL_SIZE=${POOL_SIZE:-24}; POOL_EVERY=${POOL_EVERY:-100}
POOL_ANCHOR=${POOL_ANCHOR:-v1=sp:selfplay/models/selfplay_v1.pt}

SAVE_EVERY=${SAVE_EVERY:-200}
EVAL_GAMES=${EVAL_GAMES:-2000}; EVAL_EVERY=${EVAL_EVERY:-200}
PYTHON=${PYTHON:-$(command -v python || command -v python3)}; LOG=${LOG:-$OUT/v8.log}

mkdir -p "$OUT"

if [ -z "${BG:-}" ] && [ "${1:-}" = swa ]; then
  cd "$(dirname "$0")/.."
  K=${2:-$SWA_LAST}
  exec "$PYTHON" selfplay/py/swa_ckpts.py "$OUT/rl/swa.pt" --dir "$OUT/rl" --pattern "ema_*.pt" --last "$K" --overwrite
fi

if [ -z "${BG:-}" ] && [ "${1:-}" = stage2 ]; then
  set --
  for p in $(pgrep -f launch_v8.sh || true); do [ "$p" != $$ ] && kill -TERM "$p" 2>/dev/null; done
  T=$(pgrep -f "train_v65.py $OUT/exploiter" || true)
  [ -n "$T" ] && kill -TERM $T
  echo "stopping exploiter..."
  while pgrep -f "train_v65.py $OUT/exploiter" >/dev/null; do sleep 2; done
  touch "$OUT/exploiter.done"
fi

if [ -z "${BG:-}" ] && [ "${1:-}" = cooldown ]; then
  CD_LEN=${2:-$COOLDOWN_ITERS}
  for p in $(pgrep -f launch_v8.sh || true); do [ "$p" != $$ ] && kill -TERM "$p" 2>/dev/null; done
  T=$(pgrep -f "train_v65.py $OUT/rl" || true)
  if [ -n "$T" ]; then
    echo "stopping train_v65 cleanly to start WSD cooldown..."
    kill -TERM $T
    while pgrep -f "train_v65.py $OUT/rl" >/dev/null; do sleep 2; done
  fi
  [ -f "$OUT/rl/latest.pt" ] || { echo "no $OUT/rl/latest.pt to cool down from"; exit 1; }
  CUR_IT=$("$PYTHON" - "$OUT/rl/latest.pt" <<'PY'
import sys, torch
ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
print(int(ck["state"]["iteration"]))
PY
)
  export COOLDOWN_FROM=$((CUR_IT + 1))
  export COOLDOWN_ITERS="$CD_LEN"
  export STOP_AFTER_COOLDOWN=1
  echo "launching WSD cooldown: iters $COOLDOWN_FROM..$((COOLDOWN_FROM + COOLDOWN_ITERS - 1)) -> auto SWA($SWA_LAST)"
  set --
fi

[ -z "${BG:-}" ] && { BG=1 nohup "$0" "$@" >> "$LOG" 2>&1 & echo "started; follow: tail -f $LOG"; exit; }
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
say() { echo "$(date '+%F %T') $*"; }

[ -n "$SRC_CKPT" ] && [ -f "$SRC_CKPT" ] || { say "no starting LoxiasModel checkpoint found (set SRC_CKPT=/path/to/ckpt.pt)"; exit 1; }

# -1. ensure deps + strong_teams2
DEPS_DIR="$DEPS_DIR" PYTHON="$PYTHON" ./selfplay/bootstrap.sh || { say "bootstrap failed"; exit 1; }
"$PYTHON" selfplay/py/fetch_strong_teams2.py || { say "fetch_strong_teams2 failed"; exit 1; }

# 0. Selective Shrink-and-Perturb (+ optional v5 -> v6.5 upgrade)
PERTURBED="$OUT/perturbed.pt"
if [ ! -f "$PERTURBED" ]; then
  UPG_FLAG="--upgrade-v65"
  [ "$UPGRADE_V65" = "0" ] && UPG_FLAG="--no-upgrade-v65"
  say "stage 0: perturb_ckpt $SRC_CKPT -> $PERTURBED ($UPG_FLAG low=$KEEP_LOW upper=$KEEP_UPPER val=$KEEP_VALUE pol=$KEEP_POLICY aux=$KEEP_AUX)"
  $PYTHON selfplay/py/perturb_ckpt.py "$SRC_CKPT" "$PERTURBED" \
    "$UPG_FLAG" --belief-layer "$BELIEF_LAYER" --softcap "$SOFTCAP" \
    --trunk-from "$TRUNK_FROM" --keep-low "$KEEP_LOW" --keep-upper "$KEEP_UPPER" \
    --keep-value "$KEEP_VALUE" --keep-policy "$KEEP_POLICY" --keep-aux "$KEEP_AUX" \
    --seed "$PERTURB_SEED" || exit 1
fi

# 1. Fast Adversarial Exploiter vs unperturbed SRC_CKPT (skipped if EXPLOITER_ITERS=0 or exploiter.done exists)
EXP_CKPT="$OUT/exploiter/ema_${EXPLOITER_ITERS}.pt"
if [ "$EXPLOITER_ITERS" -gt 0 ] && [ ! -f "$OUT/exploiter.done" ] && [ ! -f "$OUT/rl/latest.pt" ]; then
  say "stage 1: training adversarial exploiter ($EXPLOITER_ITERS iters) vs $SRC_NAME=$SRC_CKPT -> $OUT/exploiter"
  $PYTHON selfplay/py/train_v65.py "$OUT/exploiter" --init "$SRC_CKPT" \
    --no-overlap --iterations "$EXPLOITER_ITERS" \
    --games "$EXPLOITER_GAMES" --turns "$EXPLOITER_TURNS" --batch-size "$EXPLOITER_BS" --accum "$EXPLOITER_ACCUM" \
    --belief-layer "$BELIEF_LAYER" --softcap "$SOFTCAP" \
    --scenario-frac "$SCENARIO_FRAC" --eg-rescore "$EG_RESCORE" --ovo-per-step "$OVO_PER_STEP" \
    --resign-thresh "$RESIGN_THRESH" --resign-streak "$RESIGN_STREAK" \
    --resign-cal-frac "$RESIGN_CAL_FRAC" --resign-min-turn "$RESIGN_MIN_TURN" \
    --optimizer "$RL_OPT" --muon-lr-ratio "$RL_MUON_RATIO" --policy-loss "$POLICY_LOSS" \
    --value-warmup 3 --value-weight 2.0 --value-trunk-scale "$VALUE_TRUNK_SCALE" \
    --oppact-weight "$OPPACT_W" --katago-weight "$KATAGO_W" --belief-weight "$BELIEF_W" \
    --no-priv-critic --aux-every 0 \
    --filter-quantile 0.25 --adv-cap-quantile 0.95 --adv-target-rms 0.15 \
    --lr-schedule wsd --lr-max 3e-5 --lr-min 3e-6 --lr-warmup-iters 25 --lr-total-decisions "$TOTAL_DEC" \
    --anchor-iters 0 --mmd-kl 0.01 --mmd-ema 0.9995 --target-entropy 0.28 --magnet-scale 0.5 \
    --exploiter --pool-frac 1.0 --pool-every 0 --pool-anchor "${SRC_NAME}=sp:$SRC_CKPT" \
    --eval-opponent "${SRC_NAME}=sp:$SRC_CKPT" --eval-every "$EXPLOITER_ITERS" --eval-games "$EVAL_GAMES" \
    --save-every "$EXPLOITER_ITERS" \
    --tables selfplay/data/tables --teams-a "$TEAMS_A" --teams-b "$TEAMS_B" --teams-c "$TEAMS_C" --shares "$SHARES" || exit 1
  touch "$OUT/exploiter.done"
fi

# Resolve best exploiter checkpoint if Stage 1 produced one
EXP_FOUND=$(ls -v "$OUT"/exploiter/ema_[0-9]*.pt 2>/dev/null | tail -n 1 || true)
[ -z "$EXP_FOUND" ] && [ -f "$OUT/exploiter/latest.pt" ] && EXP_FOUND="$OUT/exploiter/latest.pt"

# 2. Main v8 Big-Batch RL (Heat -> Cool, ExIt Off)
POOL_ANCHOR_ARGS=()
if [ -n "$POOL_ANCHOR" ] && [ "$POOL_ANCHOR" != "none" ]; then
  anchor_path="${POOL_ANCHOR#*=}"
  anchor_path="${anchor_path#*:}"
  anchor_path="${anchor_path%@*}"
  if [ -f "$anchor_path" ]; then
    POOL_ANCHOR_ARGS+=(--pool-anchor "$POOL_ANCHOR")
  fi
fi
POOL_ANCHOR_ARGS+=(--pool-anchor "${SRC_NAME}=sp:$SRC_CKPT")
if [ -n "$EXP_FOUND" ] && [ -f "$EXP_FOUND" ]; then
  POOL_ANCHOR_ARGS+=(--pool-anchor "exploiter=sp:$EXP_FOUND")
fi
if [ -n "$V7_REF" ] && [ -f "$V7_REF" ] && [ "$V7_REF" != "$SRC_CKPT" ]; then
  POOL_ANCHOR_ARGS+=(--pool-anchor "v7=sp:$V7_REF")
fi

RL_EVAL_ARGS=(--eval-opponent "base=sp:$BASE" --eval-opponent "w10000=pv:selfplay/models/weights_10000.pt" --eval-opponent "${SRC_NAME}=sp:$SRC_CKPT")
if [ -n "$V7_REF" ] && [ -f "$V7_REF" ] && [ "$V7_REF" != "$SRC_CKPT" ]; then
  RL_EVAL_ARGS+=(--eval-opponent "v7=sp:$V7_REF")
fi

CRITIC_ARGS=(--no-priv-critic)
if [ "$PRIV_CRITIC" = "1" ]; then
  CRITIC_ARGS=(--priv-critic --critic-warmup "$CRITIC_WARMUP" --critic-epochs "$CRITIC_EPOCHS" --critic-lr "$CRITIC_LR")
fi
CD_EXTRA_ARGS=()
if [ "$STOP_AFTER_COOLDOWN" = "1" ]; then
  CD_EXTRA_ARGS+=(--stop-after-cooldown)
fi

say "stage 2: train_v65 (v8 perturb-shrink, exit=off, src=$SRC_CKPT) -> $OUT/rl (bs=${BS}x${ACCUM}=$((BS * ACCUM)) heat=${HEAT_ITERS}@mmd=${HEAT_MMD_KL},ent=${HEAT_TARGET_ENT} -> mmd=${MMD_KL},ent=${TARGET_ENT})"
$PYTHON selfplay/py/train_v65.py "$OUT/rl" --init "$PERTURBED" \
  --no-overlap --games "$GAMES" --turns "$TURNS" --batch-size "$BS" --accum "$ACCUM" --epochs "$EPOCHS" \
  --belief-layer "$BELIEF_LAYER" --softcap "$SOFTCAP" \
  --scenario-frac "$SCENARIO_FRAC" --eg-rescore "$EG_RESCORE" --ovo-per-step "$OVO_PER_STEP" \
  --resign-thresh "$RESIGN_THRESH" --resign-streak "$RESIGN_STREAK" \
  --resign-cal-frac "$RESIGN_CAL_FRAC" --resign-min-turn "$RESIGN_MIN_TURN" \
  --optimizer "$RL_OPT" --muon-lr-ratio "$RL_MUON_RATIO" --policy-loss "$POLICY_LOSS" \
  --value-warmup "$VALUE_WARMUP" --value-weight 2.0 --value-trunk-scale "$VALUE_TRUNK_SCALE" \
  --oppact-weight "$OPPACT_W" --katago-weight "$KATAGO_W" --belief-weight "$BELIEF_W" \
  "${CRITIC_ARGS[@]}" --aux-every 0 \
  --filter-quantile 0.25 --adv-cap-quantile 0.95 --adv-target-rms 0.15 \
  --lr-schedule "$LR_SCHEDULE" --lr-max "$LR_MAX" --lr-min "$LR_MIN" --lr-warmup-iters "$LR_WARMUP" \
  --lr-total-decisions "$TOTAL_DEC" \
  --cooldown-from "$COOLDOWN_FROM" --cooldown-iters "$COOLDOWN_ITERS" --cooldown-shape "$COOLDOWN_SHAPE" \
  --cooldown-save-every "$COOLDOWN_SAVE_EVERY" \
  ${CD_EXTRA_ARGS[@]+"${CD_EXTRA_ARGS[@]}"} \
  --lr-mult-max "$LR_MULT_MAX" --kl-early-stop "$KL_EARLY_STOP" --weight-decay 1e-4 \
  --anchor-iters 0 --mmd-kl "$MMD_KL" --mmd-ema "$MMD_EMA" --target-entropy "$TARGET_ENT" --magnet-scale 0.5 \
  --heat-iters "$HEAT_ITERS" --heat-mmd-kl "$HEAT_MMD_KL" --heat-target-entropy "$HEAT_TARGET_ENT" \
  --pool-frac "$POOL_FRAC" --pool-size "$POOL_SIZE" --pool-every "$POOL_EVERY" \
  ${POOL_ANCHOR_ARGS[@]+"${POOL_ANCHOR_ARGS[@]}"} \
  "${RL_EVAL_ARGS[@]}" \
  --save-every "$SAVE_EVERY" --eval-every "$EVAL_EVERY" --eval-games "$EVAL_GAMES" \
  --tables selfplay/data/tables --teams-a "$TEAMS_A" --teams-b "$TEAMS_B" --teams-c "$TEAMS_C" --shares "$SHARES"
RC=$?

if [ "$RC" = "0" ] && [ "$STOP_AFTER_COOLDOWN" = "1" ] && [ "$COOLDOWN_FROM" -gt 0 ]; then
  say "cooldown done: building SWA checkpoint ($OUT/rl/swa.pt from last $SWA_LAST checkpoints >= iter $COOLDOWN_FROM)..."
  $PYTHON selfplay/py/swa_ckpts.py "$OUT/rl/swa.pt" --dir "$OUT/rl" --pattern "ema_*.pt" \
    --from-iter "$COOLDOWN_FROM" --last "$SWA_LAST" --overwrite
fi
say "stage 2 stopped (exit $RC; run this script again to resume it)"
