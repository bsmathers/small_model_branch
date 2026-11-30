"""A training run's throughput over time, from its log.txt (train_selfplay.py's per-iteration lines), in buckets of
iterations: where each iteration's time goes and how busy the GPU was, so a slowdown shows when it started and which
phase grew.

Columns (bucket means): decisions and games per iteration; act (playing the games: the CPU engine and the acting forward),
train (the gradient steps), other (the rest of the iteration: targets, the luck correction, the EMA...), luck (the luck
correction's share of other), gap (wall time between iterations outside them: evaluations, checkpoint writes, stalls), then
decisions per second over the wall time and the GPU's busy share (nvidia-smi) in act, train and the whole iteration.

    python selfplay/py/throughput_report.py /root/work/v3run/log.txt [--every 100]
"""
from __future__ import annotations

import argparse
import re

ITER = re.compile(r"^(?:(\d\d):(\d\d):(\d\d) )?iter (\d+)\b")
DEC = re.compile(r"decisions ([\d,]+) \(kept")
GAMES = re.compile(r"\) games (\d+)")
TIMES = re.compile(r"act ([\d.]+)s train ([\d.]+)s other ([\d.]+)s \(([\d,]+) decisions/s\) mem ([\d.]+) GiB")
GPU = re.compile(r"GPU busy ([^|]*)")
LUCK = re.compile(r"\| luck: ([^|]*)")


def parse(path: str):
    rows, notes = [], []
    last_clock = None
    for line in open(path, errors="replace"):
        line = line.rstrip("\n")
        m = ITER.match(line)
        t = TIMES.search(line)
        if not (m and t):
            if re.search(r"resum|eager|compile|batch:|error|Error|nan", line):
                notes.append(line[:200])
            continue
        clock = None
        if m.group(1):
            clock = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3))
        wall = None
        if clock is not None and last_clock is not None:
            wall = (clock - last_clock) % 86400
        last_clock = clock
        act, train, other = float(t.group(1)), float(t.group(2)), float(t.group(3))
        gpu = {k: float(v) for k, v in re.findall(r"(act|train|iteration) (\d+)%", GPU.search(line).group(1))} if GPU.search(line) else {}
        luck = None
        if (lm := LUCK.search(line)) and (ls := re.search(r"([\d.]+)s\s*$", lm.group(1).strip())):
            luck = float(ls.group(1))
        d = DEC.search(line)
        g = GAMES.search(line)
        rows.append(dict(it=int(m.group(4)), dec=int(d.group(1).replace(",", "")) if d else None,
                         games=int(g.group(1)) if g else None, act=act, train=train, other=other, luck=luck,
                         inside=act + train + other, wall=wall, mem=float(t.group(5)), gpu=gpu))
    return rows, notes


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def fmt(x, spec):
    return format(x, spec) if x is not None else "-"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log")
    ap.add_argument("--every", type=int, default=100)
    args = ap.parse_args()
    rows, notes = parse(args.log)
    if not rows:
        raise SystemExit(f"{args.log}: no iteration lines")
    print(f"{'iters':>11} {'n':>4} {'dec/it':>7} {'games':>6} {'act s':>6} {'train s':>7} {'other s':>7} {'luck s':>6} "
          f"{'gap s':>6} {'dec/s':>7} {'GPU act':>7} {'GPU train':>9} {'GPU iter':>8} {'mem GiB':>7}")
    buckets: dict[int, list] = {}
    for r in rows:
        buckets.setdefault(r["it"] // args.every * args.every, []).append(r)
    for b in sorted(buckets):
        rs = buckets[b]
        walls = [r["wall"] for r in rs if r["wall"] is not None and r["wall"] < 3600]
        gap = mean([r["wall"] - r["inside"] for r in rs if r["wall"] is not None and r["wall"] < 3600])
        dps = sum(r["dec"] or 0 for r in rs if r["wall"] is not None and r["wall"] < 3600) / sum(walls) if walls and sum(walls) else None
        print(f"{b:>5}-{b + args.every - 1:<5} {len(rs):>4} {fmt(mean([r['dec'] for r in rs]), ',.0f'):>7} "
              f"{fmt(mean([r['games'] for r in rs]), '.0f'):>6} {fmt(mean([r['act'] for r in rs]), '.2f'):>6} "
              f"{fmt(mean([r['train'] for r in rs]), '.2f'):>7} {fmt(mean([r['other'] for r in rs]), '.2f'):>7} "
              f"{fmt(mean([r['luck'] for r in rs]), '.2f'):>6} {fmt(gap, '.2f'):>6} {fmt(dps, ',.0f'):>7} "
              f"{fmt(mean([r['gpu'].get('act') for r in rs]), '.0f'):>7} {fmt(mean([r['gpu'].get('train') for r in rs]), '.0f'):>9} "
              f"{fmt(mean([r['gpu'].get('iteration') for r in rs]), '.0f'):>8} {fmt(mean([r['mem'] for r in rs]), '.1f'):>7}")
    if notes:
        print("\nother log lines (resumes, compile fallbacks, errors), the last 15:")
        for n in notes[-15:]:
            print("  " + n)


if __name__ == "__main__":
    main()
