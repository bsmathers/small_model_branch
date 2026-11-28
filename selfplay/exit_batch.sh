#!/usr/bin/env bash
# ExIt batch: (1) how far search beats the network (the gap ExIt should close), (2) one pure ExIt round from it
# (chatgpt/exit_train.py: full-width expectimax, crossfit Q, lr 1e-6), the student against its parent, v2b, and the
# search gap again, (3) the hybrid forks F1_fw / F2_fw44 (luck-corrected PPO + the full-width critic) against L1_luck.
#   ./selfplay/exit_batch.sh                    (starts in the background; results: $OUT/summary.txt)
#   BEST=/path/to/model.pt FORKS=0 ./selfplay/exit_batch.sh
# It stops v3run first (it saves) and resumes it at the end (RESUME=0: not), rebuilding the engine library with the
# checks before anything else (the hidden-duration fix must be in it).
BEST=${BEST:-$(ls -td /root/work/tourney_*/ 2>/dev/null | head -1)best.pt}   # (the newest tournament's winner)
REF=${REF:-/root/work/v2run_b/ema_8300.pt}
OUT=${OUT:-/root/work/exit_batch}
GAMES=${GAMES:-4000}                 # per match (pieces of 2,000)
FORKS=${FORKS:-1}
RESUME=${RESUME:-1}
[ -z "${BG:-}" ] && { BG=1 nohup "$0" > /root/work/exit_batch.log 2>&1 & echo "started; follow: cat $OUT/summary.txt"; exit; }
set -uo pipefail
cd /root/small_model_branch
mkdir -p $OUT
TEAMS="--teams-a selfplay/teams/superpool/gen1ou --teams-b selfplay/data/teams/hl_05_26/gen1ou"
say() { echo "$(date +%H:%M:%S) $*" | tee -a $OUT/summary.txt; }
match() {  # candidate opponent label: pieces of 2,000 games, summed
  for s in $(seq 1 $((GAMES / 2000))); do
    python selfplay/py/evaluate.py sp:$1 sp:$2 $TEAMS --games 2000 --seed $s 2>&1 | grep -o '([0-9]*-[0-9]*-[0-9]*)' | tr -d '()'
  done | awk -F- -v l="$3" '{w+=$1; lo+=$2; t+=$3} END {n=w+lo+t; p=(n ? (w+t/2)/n : 0);
    printf "%s: %.1f%% +- %.1f (%d games)\n", l, 100*p, n ? 100*sqrt(p*(1-p)/n) : 0, n}' | tee -a $OUT/summary.txt
}
gap() {  # the honest search (8 simulations, 4 particles) with model $1 against the same model plain
  python selfplay/py/search_player.py $1 --games 2000 --mode teacher --sims 8 --m 4 --particles 4 $TEAMS 2>&1 |
    grep "vs the plain" | sed "s|^|$2: |" | tee -a $OUT/summary.txt
}

[ -f "$BEST" ] || { say "no $BEST: set BEST=..."; exit 1; }
pkill -f "train_selfplay[.]py /root/work/v3run" && { while pgrep -f "train_selfplay[.]py /root/work/v3run" > /dev/null; do sleep 2; done; say "v3run stopped (saved)"; }
CHECK_ONLY=1 selfplay/run_v2_forks.sh > $OUT/checks.log 2>&1 || { say "the checks FAILED: $OUT/checks.log"; exit 1; }
# (the hidden-duration fix on this machine's build: the 20 engine contracts and the real-game duration posterior)
ZDIR=$(dirname "$(ls -d /root/work/selfplay/zig-*/zig 2>/dev/null | head -1)")
for t in test_engine_contracts test_duration_posterior; do
  PATH=$ZDIR:$PATH python3 chatgpt/$t.py > $OUT/$t.log 2>&1 || { say "$t FAILED: $OUT/$t.log"; exit 1; }
done
say "code $(git log --oneline -1 | cut -c1-60); engine rebuilt; leak checks, 20 engine contracts, duration posterior passed; BEST $BEST"

# 1. the search gap before
gap $BEST "search gap BEFORE (search with BEST vs BEST plain)"

# 2. one ExIt round
X=$OUT/exit_round1
if [ ! -f $X/report.json ]; then
  python chatgpt/exit_train.py $BEST --out $X --rounds 1 --games 256 --collect-steps 192 --search-fraction 0.1 \
    --max-labels-per-step 64 --worlds 4 --chance-samples 4 --validation-samples 4 --epochs 2 --eval-games 0 \
    --tables selfplay/data/tables $TEAMS --share-a 0.7 > $OUT/exit_round1.log 2>&1 || say "ExIt round FAILED: $OUT/exit_round1.log"
fi
if [ -f $X/round_001.pt ]; then
  python3 -c "import json; r = json.load(open('$X/report.json'))[0]; print(f\"ExIt round: {r['labels']} labels; held-out policy loss {r['heldout_before']['policy_loss']:.4f} -> {r['heldout_after']['policy_loss']:.4f}\")" | tee -a $OUT/summary.txt
  match $X/round_001.pt $BEST "ExIt student vs its parent (BEST)"
  match $X/round_001.pt $REF "ExIt student vs v2b"
  gap $X/round_001.pt "search gap AFTER (search with the student vs the student plain)"
fi

# 3. the hybrid: luck-corrected PPO + the full-width critic, 750 iterations each, against L1_luck
if [ "$FORKS" = 1 ]; then
  say "forks F1_fw, F2_fw44 (750 iterations each; results: /root/work/forks_v3_750/forks.md)"
  WORK=/root/work/forks_v3_750 ITERATIONS=750 VARIANTS="control L1_luck F1_fw F2_fw44" SKIP_PULL=1 SKIP_BUILD=1 \
    selfplay/run_v3_forks.sh > $OUT/forks.log 2>&1
  grep -E "^\| (control|L1_luck|F1_fw|F2_fw44) " /root/work/forks_v3_750/forks.md | tee -a $OUT/summary.txt
fi

if [ "$RESUME" = 1 ]; then ./launch.sh > /dev/null && say "v3run resumed"; fi
say "done"
