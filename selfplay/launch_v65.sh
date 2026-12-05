#!/usr/bin/env bash
# ./selfplay/launch_v65.sh : train v6.5 (~8.74M stateless Gen 1 OU Transformer: Items 2-5 + 3-way equal team mix).
# Starts itself in the background and returns; run it again after a stop to resume.
#   -1. bootstrap.sh + fetch_strong_teams2.py (3-way equal teams: superpool / hl_05_26 / strong_teams2)
#    0. distill_v65: Born-Again Muon DAgger distillation into v6.5 LoxiasModel (belin + softcap + 3-way teams)
#    1. train_v65:   Stateless Muon PPO with WSD plateau, belin, scenarios + exact 1v1 rescoring, early resignation +
#                    10% calibration audit, logit softcap, PFSP league + recurrent v1 anchor
#
# Subcommands:
#   ./selfplay/launch_v65.sh                  # start or resume Stage 0 -> Stage 1 (WSD plateau)
#   ./selfplay/launch_v65.sh stage1           # stop Stage 0 early and proceed to Stage 1
#   ./selfplay/launch_v65.sh cooldown [ITERS] # start WSD cooldown from current iter (default 400 iters) + auto-SWA
#   ./selfplay/launch_v65.sh swa [LAST_K]     # build $OUT/rl/swa.pt from last K (default 5) ema_*.pt checkpoints
#
# Follow: tail -f $LOG (or $OUT/distill/log.txt, $OUT/rl/log.txt)
BASE=${BASE:-selfplay/models/soup_second_half.pt}
if [ -z "${TEACHER:-}" ]; then
  LATEST_V6_EMA=$(ls -v /root/work/v6/rl/ema_[0-9]*.pt 2>/dev/null | tail -n 1 || true)
  LATEST_V5_EMA=$(ls -v /root/work/v5/rl/ema_[0-9]*.pt 2>/dev/null | tail -n 1 || true)
  if [ -f /root/work/v6/rl/ema0.9999_3000.pt ]; then
    TEACHER=/root/work/v6/rl/ema0.9999_3000.pt; TEACHER_NAME="v6"
  elif [ -n "$LATEST_V6_EMA" ] && [ -f "$LATEST_V6_EMA" ]; then
    TEACHER="$LATEST_V6_EMA"; TEACHER_NAME="v6"
  elif [ -f /root/work/v6/rl/latest.pt ]; then
    TEACHER=/root/work/v6/rl/latest.pt; TEACHER_NAME="v6"
  elif [ -n "$LATEST_V5_EMA" ] && [ -f "$LATEST_V5_EMA" ]; then
    TEACHER="$LATEST_V5_EMA"; TEACHER_NAME="v5"
  elif [ -f /root/work/v5/rl/latest.pt ]; then
    TEACHER=/root/work/v5/rl/latest.pt; TEACHER_NAME="v5"
  else
    TEACHER="$BASE"; TEACHER_NAME="base"
  fi
fi
TEACHER_NAME=${TEACHER_NAME:-teacher}
OUT=${OUT:-/root/work/v65}
DEPS_DIR=${DEPS_DIR:-/root/work/v5/deps}
[ -d "$DEPS_DIR" ] || DEPS_DIR="$OUT/deps"

# Default ~8.74M v6.5 LoxiasModel (d=320, L=8, ff=896, emb=32, last_token + qk_norm + belin@L3 + softcap=30)
WIDTH=${WIDTH:-320}; LAYERS=${LAYERS:-8}; FF=${FF:-896}; EMB=${EMB:-32}
BELIEF_LAYER=${BELIEF_LAYER:-3}; SOFTCAP=${SOFTCAP:-30.0}

# 3-way equal team mixture (33.3% superpool / 33.3% hl_05_26 / 33.3% strong_teams2)
TEAMS_A=${TEAMS_A:-selfplay/teams/superpool/gen1ou}
TEAMS_B=${TEAMS_B:-selfplay/data/teams/hl_05_26/gen1ou}
TEAMS_C=${TEAMS_C:-selfplay/teams/strong_teams2/gen1ou}
SHARES=${SHARES:-1,1,1}

# Stage 0 Born-Again distillation
GATE=${GATE:-0.495}; DISTILL_ITERS=${DISTILL_ITERS:-400}
DISTILL_GAMES=${DISTILL_GAMES:-4096}; DISTILL_TURNS=${DISTILL_TURNS:-32}; DISTILL_BS=${DISTILL_BS:-4096}
DISTILL_OPT=${DISTILL_OPT:-muon}; DISTILL_MUON_RATIO=${DISTILL_MUON_RATIO:-1.5}
DISTILL_SCEN_FRAC=${DISTILL_SCEN_FRAC:-0.10}
DISTILL_BEL_MIX=${DISTILL_BEL_MIX:-0.30}; DISTILL_BEL_MIX_ITERS=${DISTILL_BEL_MIX_ITERS:-100}

# Stage 1 v6.5 RL (Items 2-5; VRAM-safe bs=4096x4, ~9 GiB on 15.5 GiB GPU)
GAMES=${GAMES:-4096}; TURNS=${TURNS:-32}; BS=${BS:-4096}; ACCUM=${ACCUM:-4}; EPOCHS=${EPOCHS:-1}
# Anti-oscillation defaults (v6 orbited Nash with a ~1,600-iter period: 54.7% peak -> 50.9% trough). Four stacked damping layers:
#   (1) slow tether: MMD magnet on ema_0.9999 (lag ~ the orbit period, so the magnet sits at the orbit CENTER) with 5x the weight
#   (2) entropy floor: a policy that cannot go near-deterministic cannot chase pure best-response cycles
#   (3) smaller steps: lower LR and Muon ratio (Muon's unit-spectral-norm update is the step that overshoots)
#   (4) a league that remembers: bigger, more frequently refreshed PFSP pool (snapshots every 100 iters)
# plus a scheduled WSD cooldown + SWA: annealing the LR to ~0 is what makes the final iterate stop moving at all.
RL_OPT=${RL_OPT:-muon}; RL_MUON_RATIO=${RL_MUON_RATIO:-0.25}
POLICY_LOSS=${POLICY_LOSS:-ppo}
LR_SCHEDULE=${LR_SCHEDULE:-wsd}
LR_MAX=${LR_MAX:-2.5e-5}; LR_MIN=${LR_MIN:-2e-6}; LR_WARMUP=${LR_WARMUP:-100}; TOTAL_DEC=${TOTAL_DEC:-10e9}
COOLDOWN_FROM=${COOLDOWN_FROM:-2400}; COOLDOWN_ITERS=${COOLDOWN_ITERS:-800}; COOLDOWN_SHAPE=${COOLDOWN_SHAPE:-sqrt}
COOLDOWN_SAVE_EVERY=${COOLDOWN_SAVE_EVERY:-50}; STOP_AFTER_COOLDOWN=${STOP_AFTER_COOLDOWN:-1}; SWA_LAST=${SWA_LAST:-8}
LR_MULT_MAX=${LR_MULT_MAX:-1.0}; KL_EARLY_STOP=${KL_EARLY_STOP:-2.0}
VALUE_TRUNK_SCALE=${VALUE_TRUNK_SCALE:-0.5}; OPPACT_W=${OPPACT_W:-0.10}; KATAGO_W=${KATAGO_W:-0.12}; BELIEF_W=${BELIEF_W:-0.08}
SCENARIO_FRAC=${SCENARIO_FRAC:-0.15}; EG_RESCORE=${EG_RESCORE:-10000}; OVO_PER_STEP=${OVO_PER_STEP:-32}
RESIGN_THRESH=${RESIGN_THRESH:-0.03}; RESIGN_STREAK=${RESIGN_STREAK:-2}; RESIGN_CAL_FRAC=${RESIGN_CAL_FRAC:-0.10}; RESIGN_MIN_TURN=${RESIGN_MIN_TURN:-6}
ANCHOR_ITERS=${ANCHOR_ITERS:-200}; ANCHOR_START=${ANCHOR_START:-0.5}; ANCHOR_END=${ANCHOR_END:-0.005}
MMD_KL=${MMD_KL:-0.025}; MMD_EMA=${MMD_EMA:-0.9999}; TARGET_ENT=${TARGET_ENT:-0.35}
POOL_FRAC=${POOL_FRAC:-0.40}; POOL_SIZE=${POOL_SIZE:-24}; POOL_EVERY=${POOL_EVERY:-100}
POOL_ANCHOR=${POOL_ANCHOR:-v1=sp:selfplay/models/selfplay_v1.pt}
EVAL_GAMES=${EVAL_GAMES:-2000}; EVAL_EVERY=${EVAL_EVERY:-200}
PYTHON=${PYTHON:-$(command -v python || command -v python3)}; LOG=${LOG:-$OUT/v65.log}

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
    for p in $(pgrep -f launch_v65.sh); do [ "$p" != $$ ] && kill -TERM "$p" 2>/dev/null; done
    T=$(pgrep -f "distill_v65.py $OUT/distill" || true)
    [ -n "$T" ] && kill -TERM $T
    echo "stopping stage 0 (distill_v65 saves latest.pt + best.pt first)..."
    while pgrep -f "distill_v65.py $OUT/distill" >/dev/null; do sleep 2; done
    [ -f "$OUT/distill/best.pt" ] || { echo "no $OUT/distill/best.pt: nothing to start stage 1 from"; exit 1; }
    echo "{\"forced\": true, \"at\": \"$(date '+%F %T')\"}" > "$OUT/distill/gate_passed.json"
  fi
fi

if [ -z "${BG:-}" ] && [ "${1:-}" = cooldown ]; then
  CD_LEN=${2:-$COOLDOWN_ITERS}
  for p in $(pgrep -f launch_v65.sh); do [ "$p" != $$ ] && kill -TERM "$p" 2>/dev/null; done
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
[ -f "$TEACHER" ] || { say "no teacher model at $TEACHER (set TEACHER=...)"; exit 1; }

# -1. ensure deps + strong_teams2 (Scheibo Elo >= 1400, 8,294 teams)
DEPS_DIR="$DEPS_DIR" PYTHON="$PYTHON" ./selfplay/bootstrap.sh || { say "bootstrap failed"; exit 1; }
"$PYTHON" selfplay/py/fetch_strong_teams2.py || { say "fetch_strong_teams2 failed"; exit 1; }

# 0. Born-Again Muon distillation into v6.5 LoxiasModel (belin + softcap + 3-way teams)
DISTILL_EXTRA_EVAL=()
if [ "$TEACHER" != "$BASE" ] && [ -f "$BASE" ]; then
  DISTILL_EXTRA_EVAL+=(--eval-opponent "base=sp:$BASE")
fi
if [ ! -f "$OUT/distill/gate_passed.json" ]; then
  say "stage 0: Born-Again distill_v65 from $TEACHER into v6.5 LoxiasModel (d=$WIDTH L=$LAYERS ff=$FF belin@L$BELIEF_LAYER softcap=$SOFTCAP teams=1:1:1) -> $OUT/distill"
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
  if [ ! -f "$OUT/distill/gate_passed.json" ] && [ -f "$OUT/distill/best.pt" ]; then
    echo "{\"completed_iters\": $DISTILL_ITERS, \"at\": \"$(date '+%F %T')\"}" > "$OUT/distill/gate_passed.json"
  fi
fi
say "stage 0 done: $(cat "$OUT/distill/gate_passed.json")"

# 1. v6.5 stateless Muon PPO (Items 2-5 + 3-way equal teams)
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
if [ "$TEACHER" != "$BASE" ] && [ -f "$TEACHER" ]; then
  RL_EVAL_ARGS+=(--eval-opponent "${TEACHER_NAME}=sp:$TEACHER")
fi
CD_EXTRA_ARGS=()
if [ "$STOP_AFTER_COOLDOWN" = "1" ]; then
  CD_EXTRA_ARGS+=(--stop-after-cooldown)
fi

say "stage 1: train_v65 from $OUT/distill/best.pt (opt=$RL_OPT@r=$RL_MUON_RATIO sched=$LR_SCHEDULE cd=$COOLDOWN_FROM+$COOLDOWN_ITERS ${GAMES}x${TURNS} bs=${BS}x${ACCUM}x${EPOCHS}ep scen=$SCENARIO_FRAC eg1v1=$EG_RESCORE@$OVO_PER_STEP res=${RESIGN_THRESH}x${RESIGN_STREAK} softcap=$SOFTCAP teams=$SHARES) -> $OUT/rl"
$PYTHON selfplay/py/train_v65.py "$OUT/rl" --init "$OUT/distill/best.pt" \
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
  "${RL_EVAL_ARGS[@]}" \
  --eval-every "$EVAL_EVERY" --eval-games "$EVAL_GAMES" \
  --tables selfplay/data/tables --teams-a "$TEAMS_A" --teams-b "$TEAMS_B" --teams-c "$TEAMS_C" --shares "$SHARES"
RC=$?

if [ "$RC" = "0" ] && [ "$STOP_AFTER_COOLDOWN" = "1" ] && [ "$COOLDOWN_FROM" -gt 0 ]; then
  say "cooldown done: building SWA checkpoint ($OUT/rl/swa.pt from last $SWA_LAST checkpoints >= iter $COOLDOWN_FROM)..."
  $PYTHON selfplay/py/swa_ckpts.py "$OUT/rl/swa.pt" --dir "$OUT/rl" --pattern "ema_*.pt" \
    --from-iter "$COOLDOWN_FROM" --last "$SWA_LAST" --overwrite
fi
say "stage 1 stopped (exit $RC; run this script again to resume it)"
