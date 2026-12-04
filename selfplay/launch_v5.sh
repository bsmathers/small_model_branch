#!/usr/bin/env bash
# ./selfplay/launch_v5.sh : train the Loxias-style ~8.4M stateless Gen 1 OU Transformer end-to-end.
# Starts itself in the background and returns; run it again after a stop to resume.
#   0. distill_v5: fast stateless online DAgger distillation (Muon + KataGo + oppact) from TEACHER -> $OUT/distill/best.pt
#   1. train_v5:   high-throughput stateless PPO with async --overlap, Phase 1 Anchored PPO (KL 1.0 -> 0.02) ->
#                  Phase 2 Continuous MMD slow-EMA magnet (ema_0.9999, 0.02) + adaptive entropy magnet + PFSP pool -> $OUT/rl
#
# End stage 0 early and proceed to stage 1: ./selfplay/launch_v5.sh stage1
# Follow: tail -f $LOG (or $OUT/distill/log.txt, $OUT/rl/log.txt)
BASE=${BASE:-selfplay/models/soup_second_half.pt}
TEACHER=${TEACHER:-$BASE}
OUT=${OUT:-/root/work/v5}
DEPS_DIR=${DEPS_DIR:-$OUT/deps}
# Default ~8.47M LoxiasModel (d=320, L=8, ff=896, emb=32, pair_bias=True, oppact+katago)
WIDTH=${WIDTH:-320}; LAYERS=${LAYERS:-8}; FF=${FF:-896}; EMB=${EMB:-32}
# Stage 0 distillation
GATE=${GATE:-0.48}; DISTILL_ITERS=${DISTILL_ITERS:-800}
DISTILL_GAMES=${DISTILL_GAMES:-4096}; DISTILL_TURNS=${DISTILL_TURNS:-32}; DISTILL_BS=${DISTILL_BS:-4096}
DISTILL_OPT=${DISTILL_OPT:-muon}; DISTILL_MUON_RATIO=${DISTILL_MUON_RATIO:-1.5}
# Stage 1 stateless PPO + Anchored/MMD anti-cycling magnet
GAMES=${GAMES:-4096}; TURNS=${TURNS:-32}; BS=${BS:-8192}; ACCUM=${ACCUM:-4}
RL_OPT=${RL_OPT:-adamw}; RL_MUON_RATIO=${RL_MUON_RATIO:-1.0}
LR_MAX=${LR_MAX:-4e-5}; LR_MIN=${LR_MIN:-3e-6}; TOTAL_DEC=${TOTAL_DEC:-10e9}
LR_MULT_MAX=${LR_MULT_MAX:-1.5}; KL_EARLY_STOP=${KL_EARLY_STOP:-2.0}
VALUE_TRUNK_SCALE=${VALUE_TRUNK_SCALE:-0.5}; OPPACT_W=${OPPACT_W:-0.10}; KATAGO_W=${KATAGO_W:-0.12}
ANCHOR_ITERS=${ANCHOR_ITERS:-400}; ANCHOR_START=${ANCHOR_START:-1.0}; ANCHOR_END=${ANCHOR_END:-0.02}
MMD_KL=${MMD_KL:-0.005}; MMD_EMA=${MMD_EMA:-0.9995}; TARGET_ENT=${TARGET_ENT:-0.24}
POOL_FRAC=${POOL_FRAC:-0.30}; POOL_SIZE=${POOL_SIZE:-16}; POOL_EVERY=${POOL_EVERY:-200}
# Optional fixed external pool anchor (non-eval recurrent opponent; keeps base & w10000 held out)
POOL_ANCHOR=${POOL_ANCHOR:-v1=sp:selfplay/models/selfplay_v1.pt}
EVAL_GAMES=${EVAL_GAMES:-2000}; EVAL_EVERY=${EVAL_EVERY:-200}
# Teams: default 50% superpool + 50% hl_05_26 (or point TEAMS_A at generated Smogon usage-stats teams!)
TEAMS_A=${TEAMS_A:-selfplay/teams/superpool/gen1ou}
TEAMS_B=${TEAMS_B:-selfplay/data/teams/hl_05_26/gen1ou}
SHARE_A=${SHARE_A:-0.50}
PYTHON=${PYTHON:-$(command -v python || command -v python3)}; LOG=${LOG:-$OUT/v5.log}

mkdir -p "$OUT"
if [ -z "${BG:-}" ] && [ "${1:-}" = stage1 ]; then
  set --
  if [ -f "$OUT/distill/gate_passed.json" ]; then
    echo "stage 0 already done: $(cat "$OUT/distill/gate_passed.json")"
  else
    for p in $(pgrep -f launch_v5.sh); do [ "$p" != $$ ] && kill -TERM "$p" 2>/dev/null; done
    T=$(pgrep -f "distill_v5.py $OUT/distill")
    [ -n "$T" ] && kill -TERM $T
    echo "stopping stage 0 (distill_v5 saves latest.pt + best.pt first)..."
    while pgrep -f "distill_v5.py $OUT/distill" >/dev/null; do sleep 2; done
    [ -f "$OUT/distill/best.pt" ] || { echo "no $OUT/distill/best.pt: nothing to start stage 1 from"; exit 1; }
    echo "{\"forced\": true, \"at\": \"$(date '+%F %T')\"}" > "$OUT/distill/gate_passed.json"
  fi
fi
[ -z "${BG:-}" ] && { BG=1 nohup "$0" "$@" >> "$LOG" 2>&1 & echo "started; follow: tail -f $LOG"; exit; }
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
say() { echo "$(date '+%F %T') $*"; }
[ -f "$TEACHER" ] || { say "no teacher model at $TEACHER (set TEACHER=...)"; exit 1; }

# -1. ensure deps (skips instantly when DEPS_DIR already has Zig 0.16.0 & libpkrl.so)
DEPS_DIR="$DEPS_DIR" PYTHON="$PYTHON" ./selfplay/bootstrap.sh || { say "bootstrap failed"; exit 1; }

# 0. fast stateless online distillation into LoxiasModel (~8.47M)
if [ ! -f "$OUT/distill/gate_passed.json" ]; then
  say "stage 0: stateless distill_v5 from $TEACHER into LoxiasModel (d=$WIDTH L=$LAYERS ff=$FF emb=$EMB opt=$DISTILL_OPT gate=$GATE) -> $OUT/distill"
  $PYTHON selfplay/py/distill_v5.py "$OUT/distill" --teacher "$TEACHER" \
    --width "$WIDTH" --layers "$LAYERS" --ff "$FF" --emb "$EMB" \
    --optimizer "$DISTILL_OPT" --muon-lr-ratio "$DISTILL_MUON_RATIO" \
    --games "$DISTILL_GAMES" --turns "$DISTILL_TURNS" --batch-size "$DISTILL_BS" \
    --iterations "$DISTILL_ITERS" --oppact-weight "$OPPACT_W" --katago-weight "$KATAGO_W" \
    --dagger-prob 0.5 --dagger-start 25 \
    --eval-every 25 --eval-games "$EVAL_GAMES" --stop-score "$GATE" --stop-confirm 2 \
    --tables selfplay/data/tables --teams-a "$TEAMS_A" --teams-b "$TEAMS_B" --share-a "$SHARE_A" || exit 1
  if [ ! -f "$OUT/distill/gate_passed.json" ] && [ -f "$OUT/distill/best.pt" ]; then
    echo "{\"completed_iters\": $DISTILL_ITERS, \"at\": \"$(date '+%F %T')\"}" > "$OUT/distill/gate_passed.json"
  fi
fi
say "stage 0 done: $(cat "$OUT/distill/gate_passed.json")"

# 1. high-throughput stateless PPO with Anchored PPO (1.0 -> 0.02) -> Continuous MMD slow-EMA magnet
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
say "stage 1: train_v5 from $OUT/distill/best.pt (opt=$RL_OPT ${GAMES}x${TURNS} bs=${BS}x${ACCUM} mmd=${MMD_KL}@${MMD_EMA} ent=${TARGET_ENT} pool=${POOL_FRAC}) -> $OUT/rl"
$PYTHON selfplay/py/train_v5.py "$OUT/rl" --init "$OUT/distill/best.pt" \
  --games "$GAMES" --turns "$TURNS" --batch-size "$BS" --accum "$ACCUM" \
  --optimizer "$RL_OPT" --muon-lr-ratio "$RL_MUON_RATIO" \
  --value-warmup 3 --value-weight 2.0 --value-trunk-scale "$VALUE_TRUNK_SCALE" \
  --oppact-weight "$OPPACT_W" --katago-weight "$KATAGO_W" \
  --filter-quantile 0.25 --adv-cap-quantile 0.95 --adv-target-rms 0.15 \
  --lr-schedule cosine --lr-max "$LR_MAX" --lr-min "$LR_MIN" --lr-warmup-iters 50 --lr-total-decisions "$TOTAL_DEC" \
  --lr-mult-max "$LR_MULT_MAX" --kl-early-stop "$KL_EARLY_STOP" --weight-decay 1e-4 \
  --anchor-iters "$ANCHOR_ITERS" --anchor-start "$ANCHOR_START" --anchor-end "$ANCHOR_END" \
  --mmd-kl "$MMD_KL" --mmd-ema "$MMD_EMA" --target-entropy "$TARGET_ENT" --magnet-scale 0.5 \
  --pool-frac "$POOL_FRAC" --pool-size "$POOL_SIZE" --pool-every "$POOL_EVERY" \
  ${POOL_ANCHOR_ARGS[@]+"${POOL_ANCHOR_ARGS[@]}"} \
  --eval-opponent "base=sp:$BASE" --eval-opponent "w10000=pv:selfplay/models/weights_10000.pt" \
  --eval-every "$EVAL_EVERY" --eval-games "$EVAL_GAMES" \
  --tables selfplay/data/tables --teams-a "$TEAMS_A" --teams-b "$TEAMS_B" --share-a "$SHARE_A"
say "stage 1 stopped (run this script again to resume it)"
