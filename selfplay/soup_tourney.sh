#!/usr/bin/env bash
# ./selfplay/soup_tourney.sh : stop the run, average the second half of its EMAs, and play the average against INIT.
#   1. a hardware report while the run still trains (its throughput history, CPU quota and throttling, steal, GPU clocks,
#      competing processes) -> $OUT/hardware.txt
#   2. stops the run (it saves on the way out; ./launch.sh resumes it)
#   3. averages its EMA snapshots from the second half of its iterations -> $OUT/soup_second_half.pt
#   4. GAMES games of the average against INIT (pieces of 2,000, seeds 1, 2, ...) -> $OUT/summary.txt
# It starts itself in the background and returns. Follow: cat /root/work/soup_<N>/summary.txt
# Settings (override like: GAMES=8000 ./selfplay/soup_tourney.sh):
RUN=${RUN:-/root/work/v3run}                  # the run
INIT=${INIT:-/root/work/soups/B_forks4.pt}    # what the average plays (the run's starting weights)
GAMES=${GAMES:-16000}
KINDS=${KINDS:-ema}                           # EMA series averaged: ema (0.999); add ema0.9995 ema0.9999 for those too
[ -z "${BG:-}" ] && { BG=1 nohup "$0" "$@" > /root/work/soup_tourney.log 2>&1 & echo "started; log /root/work/soup_tourney.log, results /root/work/soup_<N>/summary.txt"; exit; }
set -uo pipefail
cd "$(dirname "$0")/.."
TEAMS="--teams-a selfplay/teams/superpool/gen1ou --teams-b selfplay/data/teams/hl_05_26/gen1ou"
iters() { ls "$RUN" | sed -n "s/^${1//./\\.}_\([0-9]*\)\.pt$/\1/p" | sort -n; }

N=$(iters ema | tail -1)
[ -n "$N" ] || { echo "no ema_N.pt in $RUN"; exit 1; }
OUT=/root/work/soup_$N; mkdir -p "$OUT"
say() { echo "$(date +%H:%M:%S) $*" | tee -a "$OUT/summary.txt"; }

# 1. the hardware, while the run trains
if pgrep -f "train_selfplay[.]py $RUN" > /dev/null; then
  {
    echo "== $(date)"; echo "nproc $(nproc)"; uptime
    echo "== the container's CPU quota (cgroup cpu.max: quota period; 'max' = none) and throttling over 20 s"
    cat /sys/fs/cgroup/cpu.max 2>/dev/null || cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us 2>/dev/null
    s0=$(cat /sys/fs/cgroup/cpu.stat 2>/dev/null); sleep 20; s1=$(cat /sys/fs/cgroup/cpu.stat 2>/dev/null)
    paste <(echo "$s0") <(echo "$s1") | awk '{printf "%-24s %s -> %s (+%s)\n", $1, $2, $4, $4 - $2}'
    echo "== CPU use, incl. steal (st: time the host gave to other tenants)"; top -bn1 | head -5
    echo "== GPU"; nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,power.draw,power.limit,clocks.sm,clocks.max.sm,temperature.gpu --format=csv
    nvidia-smi -q -d PERFORMANCE | grep -iE "throttle|slowdown|event reasons|active|idle" | head -20
    echo "== GPU per second for 30 s (sm %)"; timeout 35 nvidia-smi dmon -s u -c 30
    echo "== GPU processes"; nvidia-smi --query-compute-apps=pid,used_memory,process_name --format=csv
    echo "== the busiest processes"; ps -eo pid,pcpu,pmem,etime,args --sort=-pcpu | head -15 | cut -c1-200
    echo "== the trainer"; pgrep -af "train_selfplay[.]py $RUN" | cut -c1-600
    echo "== its throughput by 100 iterations"; python selfplay/py/throughput_report.py "$RUN/log.txt"
  } > "$OUT/hardware.txt" 2>&1
  say "hardware report: $OUT/hardware.txt"
fi

# 2. stop the run
pkill -f "train_selfplay[.]py $RUN"; while pgrep -f "train_selfplay[.]py $RUN" > /dev/null; do sleep 2; done
N=$(iters ema | tail -1)
say "stopped $RUN at its EMA snapshot $N (resume later with ./launch.sh)"

# 3. the second half's EMAs, averaged
FIRST=$(iters ema | head -1); MID=$(( (FIRST + N) / 2 ))
FILES=$(for k in $KINDS; do for i in $(iters "$k"); do [ "$i" -ge "$MID" ] && echo "$RUN/${k}_$i.pt"; done; done)
say "averaging $(echo "$FILES" | wc -l) snapshots ($KINDS, iterations $MID-$N of $FIRST-$N)"
SOUP=$OUT/soup_second_half.pt
[ -f "$SOUP" ] || python selfplay/py/average_weights.py "$SOUP" $FILES | tee -a "$OUT/summary.txt"

# 4. the average against INIT
pieces=$(( (GAMES + 1999) / 2000 ))
: > "$OUT/pieces.txt"
for s in $(seq 1 $pieces); do
  python selfplay/py/evaluate.py sp:$SOUP sp:$INIT $TEAMS --games 2000 --seed $s 2>&1 | grep " over " | tee -a "$OUT/pieces.txt"
done
sed -n 's/.*: \([0-9.]*\)% ± \([0-9.]*\) over \([0-9]*\) games (\([0-9]*\)-\([0-9]*\)-\([0-9]*\)).*/\2 \3 \4 \5 \6/p' "$OUT/pieces.txt" |
  awk -v a=soup_second_half -v b=$(basename $INIT .pt) '{v += ($1 / 100 * $2) ^ 2; n += $2; w += $3; l += $4; t += $5}
    END {if (!n) {print a " vs " b ": FAILED (see the log)"; exit} p = (w + t / 2) / n;
         printf "%s vs %s: %.1f%% +- %.1f over %d games (%d-%d-%d)\n", a, b, 100 * p, 100 * sqrt(v) / n, n, w, l, t}' |
  while read -r line; do say "$line"; done
say "done"
