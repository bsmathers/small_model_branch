#!/usr/bin/env bash
# ./selfplay/launch_v7_5.sh : train v7.5 on top of v7 (ataraxos_eb ExIt + value surprise + RGSC playout cap + OptPolicyHead).
# Starts itself in the background and returns; run it again after a stop to resume.
#   -1. bootstrap.sh + fetch_strong_teams2.py (3-way equal teams: superpool / hl_05_26 / strong_teams2)
#    0. Warm-start from v7 checkpoint (auto-detected /root/work/v7/rl/{ema_3199,ema_*,swa,latest}.pt or INIT=...)
#       (falls back to distill_v65 only if no v7 checkpoint exists and INIT is unset)
#    1. train_v7:   Muon PPO (lr=2.5e-5, r=0.5, mmd=0.012@0.9999, ent=0.28) + ataraxos_eb online ExIt
#                   (W=4, S=4, depth=4, paired, eb=1.0, roll_temp=0.5..1.0, whole_teams, particles, score_util=0.10,
#                    vcoef=0.25, fast_frac=0.35, rgsc=0.5, opt_w=0.05/opt_mix=0.15) -> $OUT/rl
#
# Subcommands:
#   ./selfplay/launch_v7_5.sh                   # start or resume v7.5 -> WSD plateau + cooldown
#   ./selfplay/launch_v7_5.sh stage1            # stop Stage 0 early (if running) and proceed to Stage 1
#   ./selfplay/launch_v7_5.sh cooldown [ITERS]  # start WSD cooldown from current iter (default 400 iters) + auto-SWA
#   ./selfplay/launch_v7_5.sh swa [LAST_K]      # build $OUT/rl/swa.pt from last K (default 8) ema_*.pt checkpoints
#
# Follow: tail -f $LOG (or $OUT/rl/log.txt)
BASE=${BASE:-selfplay/models/soup_second_half.pt}
OUT=${OUT:-/root/work/v75}
LATEST_V7_EMA=$(ls -v /root/work/v7/rl/ema_[0-9]*.pt 2>/dev/null | tail -n 1 || true)
V7_REF=""
if [ -f /root/work/v7/rl/ema_3199.pt ]; then
  V7_REF=/root/work/v7/rl/ema_3199.pt
elif [ -n "$LATEST_V7_EMA" ] && [ -f "$LATEST_V7_EMA" ]; then
  V7_REF="$LATEST_V7_EMA"
elif [ -f /root/work/v7/rl/swa.pt ]; then
  V7_REF=/root/work/v7/rl/swa.pt
elif [ -f /root/work/v7/rl/latest.pt ]; then
  V7_REF=/root/work/v7/rl/latest.pt
fi
if [ -z "${INIT:-}" ] && [ ! -f "$OUT/rl/latest.pt" ] && [ -n "$V7_REF" ]; then
  INIT="$V7_REF"; INIT_NAME="v7"
fi
INIT=${INIT:-}
INIT_NAME=${INIT_NAME:-init}
TEACHER=${TEACHER:-${INIT:-$BASE}}
TEACHER_NAME=${TEACHER_NAME:-v7}

DEPS_DIR=${DEPS_DIR:-/root/work/v7/deps}
if [ ! -d "$DEPS_DIR" ] && [ -d /root/work/v6/deps ]; then
  DEPS_DIR=/root/work/v6/deps
fi
if [ ! -d "$DEPS_DIR" ] && [ -d /root/work/v5/deps ]; then
  DEPS_DIR=/root/work/v5/deps
fi
[ -d "$DEPS_DIR" ] || DEPS_DIR="$OUT/deps"

# ~8.74M LoxiasModel (d=320, L=8, ff=896, emb=32, last_token + qk_norm + belin@L3 + softcap=30)
WIDTH=${WIDTH:-320}; LAYERS=${LAYERS:-8}; FF=${FF:-896}; EMB=${EMB:-32}
BELIEF_LAYER=${BELIEF_LAYER:-3}; SOFTCAP=${SOFTCAP:-30.0}

# 3-way equal team mixture
TEAMS_A=${TEAMS_A:-selfplay/teams/superpool/gen1ou}
TEAMS_B=${TEAMS_B:-selfplay/data/teams/hl_05_26/gen1ou}
TEAMS_C=${TEAMS_C:-selfplay/teams/strong_teams2/gen1ou}
SHARES=${SHARES:-1,1,1}

# Stage 0 Born-Again fallback (skipped automatically when INIT is detected/provided)
GATE=${GATE:-0.495}; DISTILL_ITERS=${DISTILL_ITERS:-400}
DISTILL_GAMES=${DISTILL_GAMES:-4096}; DISTILL_TURNS=${DISTILL_TURNS:-32}; DISTILL_BS=${DISTILL_BS:-4096}
DISTILL_OPT=${DISTILL_OPT:-muon}; DISTILL_MUON_RATIO=${DISTILL_MUON_RATIO:-1.5}
DISTILL_SCEN_FRAC=${DISTILL_SCEN_FRAC:-0.10}
DISTILL_BEL_MIX=${DISTILL_BEL_MIX:-0.30}; DISTILL_BEL_MIX_ITERS=${DISTILL_BEL_MIX_ITERS:-100}

# Stage 1 v7.5 RL (warm-started on top of v7; slightly gentler LR + faster WSD schedule)
GAMES=${GAMES:-4096}; TURNS=${TURNS:-32}; BS=${BS:-4096}; ACCUM=${ACCUM:-4}; EPOCHS=${EPOCHS:-1}
RL_OPT=${RL_OPT:-muon}; RL_MUON_RATIO=${RL_MUON_RATIO:-0.5}
POLICY_LOSS=${POLICY_LOSS:-ppo}
LR_SCHEDULE=${LR_SCHEDULE:-wsd}
LR_MAX=${LR_MAX:-2.5e-5}; LR_MIN=${LR_MIN:-3e-6}; LR_WARMUP=${LR_WARMUP:-50}; TOTAL_DEC=${TOTAL_DEC:-10e9}
COOLDOWN_FROM=${COOLDOWN_FROM:-1200}; COOLDOWN_ITERS=${COOLDOWN_ITERS:-400}; COOLDOWN_SHAPE=${COOLDOWN_SHAPE:-sqrt}
COOLDOWN_SAVE_EVERY=${COOLDOWN_SAVE_EVERY:-50}; STOP_AFTER_COOLDOWN=${STOP_AFTER_COOLDOWN:-1}; SWA_LAST=${SWA_LAST:-8}
LR_MULT_MAX=${LR_MULT_MAX:-1.0}; KL_EARLY_STOP=${KL_EARLY_STOP:-2.0}
VALUE_TRUNK_SCALE=${VALUE_TRUNK_SCALE:-0.5}; OPPACT_W=${OPPACT_W:-0.10}; KATAGO_W=${KATAGO_W:-0.12}; BELIEF_W=${BELIEF_W:-0.08}
SCENARIO_FRAC=${SCENARIO_FRAC:-0.15}; EG_RESCORE=${EG_RESCORE:-10000}; OVO_PER_STEP=${OVO_PER_STEP:-32}
RESIGN_THRESH=${RESIGN_THRESH:-0.03}; RESIGN_STREAK=${RESIGN_STREAK:-2}; RESIGN_CAL_FRAC=${RESIGN_CAL_FRAC:-0.10}; RESIGN_MIN_TURN=${RESIGN_MIN_TURN:-6}
ANCHOR_ITERS=${ANCHOR_ITERS:-200}; ANCHOR_START=${ANCHOR_START:-0.5}; ANCHOR_END=${ANCHOR_END:-0.005}
MMD_KL=${MMD_KL:-0.012}; MMD_EMA=${MMD_EMA:-0.9999}; TARGET_ENT=${TARGET_ENT:-0.28}
POOL_FRAC=${POOL_FRAC:-0.40}; POOL_SIZE=${POOL_SIZE:-24}; POOL_EVERY=${POOL_EVERY:-100}
POOL_ANCHOR=${POOL_ANCHOR:-v1=sp:selfplay/models/selfplay_v1.pt}

# v7.5 ataraxos_eb Online ExIt + Sections 3-5 Training Upgrades
EXIT_GAMES=${EXIT_GAMES:-128}; EXIT_TURNS=${EXIT_TURNS:-8}; EXIT_EVERY=${EXIT_EVERY:-1}
EXIT_CAP=${EXIT_CAP:-200000}; EXIT_BS=${EXIT_BS:-512}
EXIT_MODE=${EXIT_MODE:-ataraxos}; EXIT_ATA_ROOT=${EXIT_ATA_ROOT:-paired}
EXIT_WORLDS=${EXIT_WORLDS:-4}; EXIT_DICE=${EXIT_DICE:-4}; EXIT_ATA_DEPTH=${EXIT_ATA_DEPTH:-4}
EXIT_ATA_BETA=${EXIT_ATA_BETA:-0.04}; EXIT_ATA_ALPHA=${EXIT_ATA_ALPHA:-0.004}; EXIT_EB_SHRINK=${EXIT_EB_SHRINK:-1.0}
EXIT_ROLL_TEMP=${EXIT_ROLL_TEMP:-0.5}; EXIT_ROLL_TEMP_HI=${EXIT_ROLL_TEMP_HI:-1.0}
EXIT_WHOLE_TEAMS=${EXIT_WHOLE_TEAMS:-1}; EXIT_PARTICLES=${EXIT_PARTICLES:-1}
EXIT_SKIP_PRIOR=${EXIT_SKIP_PRIOR:-0.98}; EXIT_SCENARIO_FRAC=${EXIT_SCENARIO_FRAC:-0.20}
EXIT_SCORE_UTIL_W=${EXIT_SCORE_UTIL_W:-0.10}; EXIT_SCORE_UTIL_SCALE=${EXIT_SCORE_UTIL_SCALE:-0.25}
EXIT_KL=${EXIT_KL:-reverse}; EXIT_WEIGHT=${EXIT_WEIGHT:-0.35}
EXIT_REGRET_W=${EXIT_REGRET_W:-2.0}; EXIT_QADV_W=${EXIT_QADV_W:-0.15}; EXIT_SWING_W=${EXIT_SWING_W:-0.10}; EXIT_ANCHOR_W=${EXIT_ANCHOR_W:-0.05}
EXIT_VCOEF=${EXIT_VCOEF:-0.25}; EXIT_VAL_SURPRISE_W=${EXIT_VAL_SURPRISE_W:-1.0}
EXIT_FAST_FRAC=${EXIT_FAST_FRAC:-0.35}; EXIT_FAST_WORLDS=${EXIT_FAST_WORLDS:-2}; EXIT_RGSC_W=${EXIT_RGSC_W:-0.5}
EXIT_OPT_W=${EXIT_OPT_W:-0.05}; EXIT_OPT_MIX=${EXIT_OPT_MIX:-0.15}; EXIT_REGRET_WARM=${EXIT_REGRET_WARM:-0.15}

SAVE_EVERY=${SAVE_EVERY:-200}
EVAL_GAMES=${EVAL_GAMES:-2000}; EVAL_EVERY=${EVAL_EVERY:-200}
PYTHON=${PYTHON:-$(command -v python || command -v python3)}; LOG=${LOG:-$OUT/v75.log}

mkdir -p "$OUT"

if [ -z "${BG:-}" ] && [ "${1:-}" = swa ]; then
  cd "$(dirname "$0")/.."
  K=${2:-$SWA_LAST}
  exec "$PYTHON" selfplay/py/swa_ckpts.py "$OUT/rl/swa.pt" --dir "$OUT/rl" --pattern "ema_*.pt" --last "$K" --overwrite
fi

if [ -z "${BG:-}" ] && [ "${1:-}" = stage1 ]; then
  set --
  if [ -f "$OUT/distill/gate_passed.json" ]; then
    echo "stage 0 already done: $(cat "$OUT/distill/gate_passed.json")"
  else
    for p in $(pgrep -f launch_v7_5.sh || true); do [ "$p" != $$ ] && kill -TERM "$p" 2>/dev/null; done
    T=$(pgrep -f "distill_v65.py $OUT/distill" || true)
    [ -n "$T" ] && kill -TERM $T
    echo "stopping stage 0..."
    while pgrep -f "distill_v65.py $OUT/distill" >/dev/null; do sleep 2; done
    [ -f "$OUT/distill/best.pt" ] || { echo "no $OUT/distill/best.pt: nothing to start stage 1 from"; exit 1; }
    echo "{\"forced\": true, \"at\": \"$(date '+%F %T')\"}" > "$OUT/distill/gate_passed.json"
  fi
fi

if [ -z "${BG:-}" ] && [ "${1:-}" = cooldown ]; then
  CD_LEN=${2:-$COOLDOWN_ITERS}
  for p in $(pgrep -f launch_v7_5.sh || true); do [ "$p" != $$ ] && kill -TERM "$p" 2>/dev/null; done
  T=$(pgrep -f "train_v7.py $OUT/rl" || true)
  if [ -n "$T" ]; then
    echo "stopping train_v7 cleanly to start WSD cooldown..."
    kill -TERM $T
    while pgrep -f "train_v7.py $OUT/rl" >/dev/null; do sleep 2; done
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

# -1. ensure deps + strong_teams2
DEPS_DIR="$DEPS_DIR" PYTHON="$PYTHON" ./selfplay/bootstrap.sh || { say "bootstrap failed"; exit 1; }
"$PYTHON" selfplay/py/fetch_strong_teams2.py || { say "fetch_strong_teams2 failed"; exit 1; }

# 0. Warm-start from v7 INIT if present, else Born-Again distill_v65 -> $OUT/distill/best.pt
STAGE1_INIT="$OUT/distill/best.pt"
INIT_ARG=()
if [ -f "$OUT/rl/latest.pt" ]; then
  say "resuming v7.5 from existing $OUT/rl/latest.pt"
elif [ -n "$INIT" ]; then
  [ -f "$INIT" ] || { say "missing INIT checkpoint at $INIT"; exit 1; }
  STAGE1_INIT="$INIT"
  INIT_ARG=(--init "$STAGE1_INIT")
  say "stage 0 skipped: warm-starting v7.5 from INIT=$INIT"
elif [ ! -f "$OUT/distill/gate_passed.json" ]; then
  [ -f "$TEACHER" ] || { say "no teacher model at $TEACHER (set TEACHER=... or INIT=...)"; exit 1; }
  DISTILL_EXTRA_EVAL=()
  if [ "$TEACHER" != "$BASE" ] && [ -f "$BASE" ]; then
    DISTILL_EXTRA_EVAL+=(--eval-opponent "base=sp:$BASE")
  fi
  say "stage 0: distill_v65 from $TEACHER -> $OUT/distill"
  $PYTHON selfplay/py/distill_v65.py "$OUT/distill" --teacher "$TEACHER" \
    --width "$WIDTH" --layers "$LAYERS" --ff "$FF" --emb "$EMB" \
    --belief-layer "$BELIEF_LAYER" --softcap "$SOFTCAP" \
    --belief-mix-start "$DISTILL_BEL_MIX" --belief-mix-end 0.0 --belief-mix-iters "$DISTILL_BEL_MIX_ITERS" \
    --scenario-frac "$DISTILL_SCEN_FRAC" \
    --optimizer "$DISTILL_OPT" --muon-lr-ratio "$DISTILL_MUON_RATIO" \
    --games "$DISTILL_GAMES" --turns "$DISTILL_TURNS" --batch-size "$DISTILL_BS" \
    --iterations "$DISTILL_ITERS" --value-trunk-scale "$VALUE_TRUNK_SCALE" \
    --oppact-weight "$OPPACT_W" --katago-weight "$KATAGO_W" --belief-weight "$BELIEF_W" \
    --dagger-prob 0.5 --dagger-start 15 \
    --eval-every 25 --eval-games "$EVAL_GAMES" --stop-score "$GATE" --stop-confirm 2 \
    ${DISTILL_EXTRA_EVAL[@]+"${DISTILL_EXTRA_EVAL[@]}"} \
    --tables selfplay/data/tables --teams-a "$TEAMS_A" --teams-b "$TEAMS_B" --teams-c "$TEAMS_C" --shares "$SHARES" || exit 1
  INIT_ARG=(--init "$STAGE1_INIT")
  if [ ! -f "$OUT/distill/gate_passed.json" ] && [ -f "$OUT/distill/best.pt" ]; then
    echo "{\"completed_iters\": $DISTILL_ITERS, \"at\": \"$(date '+%F %T')\"}" > "$OUT/distill/gate_passed.json"
  fi
else
  INIT_ARG=(--init "$STAGE1_INIT")
fi

# 1. v7.5 Muon PPO + ataraxos_eb Online ExIt + Sections 3-5 Search/Value Upgrades
POOL_ANCHOR_ARGS=()
if [ -n "$POOL_ANCHOR" ] && [ "$POOL_ANCHOR" != "none" ]; then
  anchor_path="${POOL_ANCHOR#*=}"
  anchor_path="${anchor_path#*:}"
  anchor_path="${anchor_path%@*}"
  if [ -f "$anchor_path" ]; then
    POOL_ANCHOR_ARGS+=(--pool-anchor "$POOL_ANCHOR")
  else
    say "skipping missing pool anchor: $POOL_ANCHOR"
  fi
fi

RL_EVAL_ARGS=(--eval-opponent "base=sp:$BASE" --eval-opponent "w10000=pv:selfplay/models/weights_10000.pt")
if [ -n "$INIT" ] && [ -f "$INIT" ] && [ "$INIT" != "$BASE" ]; then
  RL_EVAL_ARGS+=(--eval-opponent "${INIT_NAME}=sp:$INIT")
elif [ -n "$V7_REF" ] && [ -f "$V7_REF" ] && [ "$V7_REF" != "$BASE" ]; then
  RL_EVAL_ARGS+=(--eval-opponent "v7=sp:$V7_REF")
elif [ "$TEACHER" != "$BASE" ] && [ -f "$TEACHER" ]; then
  RL_EVAL_ARGS+=(--eval-opponent "${TEACHER_NAME}=sp:$TEACHER")
fi

CD_EXTRA_ARGS=()
if [ "$STOP_AFTER_COOLDOWN" = "1" ]; then
  CD_EXTRA_ARGS+=(--stop-after-cooldown)
fi

EXIT_BOOL_ARGS=()
if [ "$EXIT_WHOLE_TEAMS" = "1" ]; then
  EXIT_BOOL_ARGS+=(--exit-whole-teams)
else
  EXIT_BOOL_ARGS+=(--no-exit-whole-teams)
fi
if [ "$EXIT_PARTICLES" = "1" ]; then
  EXIT_BOOL_ARGS+=(--exit-particles)
fi

say "stage 1: train_v7 (v7.5 ataraxos_eb) -> $OUT/rl (init=${STAGE1_INIT}, opt=$RL_OPT@r=$RL_MUON_RATIO lr=$LR_MAX mmd=$MMD_KL@$MMD_EMA exit=${EXIT_MODE}/${EXIT_ATA_ROOT} W=${EXIT_WORLDS} S=${EXIT_DICE} d=${EXIT_ATA_DEPTH} eb=${EXIT_EB_SHRINK} ${EXIT_GAMES}x${EXIT_TURNS}@bs=$EXIT_BS)"
$PYTHON selfplay/py/train_v7.py "$OUT/rl" ${INIT_ARG[@]+"${INIT_ARG[@]}"} \
  --no-overlap --games "$GAMES" --turns "$TURNS" --batch-size "$BS" --accum "$ACCUM" --epochs "$EPOCHS" \
  --belief-layer "$BELIEF_LAYER" --softcap "$SOFTCAP" \
  --scenario-frac "$SCENARIO_FRAC" --eg-rescore "$EG_RESCORE" --ovo-per-step "$OVO_PER_STEP" \
  --resign-thresh "$RESIGN_THRESH" --resign-streak "$RESIGN_STREAK" \
  --resign-cal-frac "$RESIGN_CAL_FRAC" --resign-min-turn "$RESIGN_MIN_TURN" \
  --optimizer "$RL_OPT" --muon-lr-ratio "$RL_MUON_RATIO" --policy-loss "$POLICY_LOSS" \
  --value-warmup 3 --value-weight 2.0 --value-trunk-scale "$VALUE_TRUNK_SCALE" \
  --oppact-weight "$OPPACT_W" --katago-weight "$KATAGO_W" --belief-weight "$BELIEF_W" \
  --no-priv-critic --aux-every 0 \
  --filter-quantile 0.25 --adv-cap-quantile 0.95 --adv-target-rms 0.15 \
  --lr-schedule "$LR_SCHEDULE" --lr-max "$LR_MAX" --lr-min "$LR_MIN" --lr-warmup-iters "$LR_WARMUP" \
  --lr-total-decisions "$TOTAL_DEC" \
  --cooldown-from "$COOLDOWN_FROM" --cooldown-iters "$COOLDOWN_ITERS" --cooldown-shape "$COOLDOWN_SHAPE" \
  --cooldown-save-every "$COOLDOWN_SAVE_EVERY" \
  ${CD_EXTRA_ARGS[@]+"${CD_EXTRA_ARGS[@]}"} \
  --lr-mult-max "$LR_MULT_MAX" --kl-early-stop "$KL_EARLY_STOP" --weight-decay 1e-4 \
  --anchor-iters "$ANCHOR_ITERS" --anchor-start "$ANCHOR_START" --anchor-end "$ANCHOR_END" \
  --mmd-kl "$MMD_KL" --mmd-ema "$MMD_EMA" --target-entropy "$TARGET_ENT" --magnet-scale 0.5 \
  --pool-frac "$POOL_FRAC" --pool-size "$POOL_SIZE" --pool-every "$POOL_EVERY" \
  ${POOL_ANCHOR_ARGS[@]+"${POOL_ANCHOR_ARGS[@]}"} \
  --exit-games "$EXIT_GAMES" --exit-turns "$EXIT_TURNS" --exit-every "$EXIT_EVERY" \
  --exit-cap "$EXIT_CAP" --exit-bs "$EXIT_BS" --exit-skip-prior "$EXIT_SKIP_PRIOR" \
  --exit-scenario-frac "$EXIT_SCENARIO_FRAC" --exit-kl "$EXIT_KL" \
  --exit-weight "$EXIT_WEIGHT" --exit-regret-w "$EXIT_REGRET_W" \
  --exit-qadv-w "$EXIT_QADV_W" --exit-swing-w "$EXIT_SWING_W" --exit-anchor-w "$EXIT_ANCHOR_W" \
  --exit-mode "$EXIT_MODE" --exit-ata-root "$EXIT_ATA_ROOT" \
  --exit-worlds "$EXIT_WORLDS" --exit-dice "$EXIT_DICE" --exit-ata-depth "$EXIT_ATA_DEPTH" \
  --exit-ata-beta "$EXIT_ATA_BETA" --exit-ata-alpha "$EXIT_ATA_ALPHA" --exit-eb-shrink "$EXIT_EB_SHRINK" \
  --exit-roll-temp "$EXIT_ROLL_TEMP" --exit-roll-temp-hi "$EXIT_ROLL_TEMP_HI" \
  ${EXIT_BOOL_ARGS[@]+"${EXIT_BOOL_ARGS[@]}"} \
  --exit-score-util-w "$EXIT_SCORE_UTIL_W" --exit-score-util-scale "$EXIT_SCORE_UTIL_SCALE" \
  --exit-vcoef "$EXIT_VCOEF" --exit-val-surprise-w "$EXIT_VAL_SURPRISE_W" \
  --exit-fast-frac "$EXIT_FAST_FRAC" --exit-fast-worlds "$EXIT_FAST_WORLDS" --exit-rgsc-w "$EXIT_RGSC_W" \
  --exit-opt-w "$EXIT_OPT_W" --exit-opt-mix "$EXIT_OPT_MIX" --exit-regret-warm "$EXIT_REGRET_WARM" \
  "${RL_EVAL_ARGS[@]}" \
  --save-every "$SAVE_EVERY" --eval-every "$EVAL_EVERY" --eval-games "$EVAL_GAMES" \
  --tables selfplay/data/tables --teams-a "$TEAMS_A" --teams-b "$TEAMS_B" --teams-c "$TEAMS_C" --shares "$SHARES"
RC=$?

if [ "$RC" = "0" ] && [ "$STOP_AFTER_COOLDOWN" = "1" ] && [ "$COOLDOWN_FROM" -gt 0 ]; then
  say "cooldown done: building SWA checkpoint ($OUT/rl/swa.pt from last $SWA_LAST checkpoints >= iter $COOLDOWN_FROM)..."
  $PYTHON selfplay/py/swa_ckpts.py "$OUT/rl/swa.pt" --dir "$OUT/rl" --pattern "ema_*.pt" \
    --from-iter "$COOLDOWN_FROM" --last "$SWA_LAST" --overwrite
fi
say "stage 1 stopped (exit $RC; run this script again to resume it)"
