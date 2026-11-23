"""The Showdown-log converter (showdown_events.py) against the engine: random engine games (pkrl-bench dump) replayed in
Pokémon Showdown with the same seed and choices (tools/ps_log.js); every update's rows from the engine's own log
(events.zig) must equal the converter's rows from Showdown's spectator lines, for both viewers.

    python test_showdown_events.py SHOWDOWN_DIR [GAMES] [SEED]
"""
from __future__ import annotations

import collections
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from showdown_events import KIND, ShowdownLog  # noqa: E402

NAMES = {v: k for k, v in KIND.items()}


def main() -> None:
    showdown = sys.argv[1]
    games = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    bench = ROOT / "selfplay" / "zig" / "zig-out" / "bin" / "pkrl-bench"
    with tempfile.TemporaryDirectory() as tmp:
        dump = Path(tmp) / "dump.jsonl"
        with open(dump, "w") as f:
            subprocess.run([str(bench), "dump", str(games), "1000", str(seed), "-", str(ROOT / "duel" / "teamset"),
                            str(ROOT / "selfplay" / "data" / "teams" / "hl_05_26" / "gen1ou")], stderr=f, check=True)
        ps = subprocess.run(["node", str(ROOT / "selfplay" / "tools" / "ps_log.js"), showdown, str(dump)], capture_output=True, text=True, check=True)
        engine = {}
        for line in open(dump):
            m = json.loads(line)
            if m["type"] == "step":
                engine[(m["game"], m["update"])] = m
    compared = same = diverged_games = 0
    bad = collections.Counter()
    examples = []
    logs = {}
    stopped = set()
    for line in ps.stdout.splitlines():
        m = json.loads(line)
        g, u = m["game"], m["update"]
        if g in stopped:
            continue
        e = engine[(g, u)]
        if not m["ok"] or m["result"] != e["result"] or (e["result"] == "None" and m["turn"] != e["turn"]):
            diverged_games += 1  # (Showdown and the engine disagree on the game itself: nothing to compare from here)
            stopped.add(g)
            continue
        log = logs.setdefault(g, ShowdownLog())
        rows = {v: log.update(m["lines"], v) for v in ("p1", "p2")}
        for k, v in enumerate(("p1", "p2")):
            compared += 1
            got, want = rows[v], e["rows"][k]
            if got == want:
                same += 1
                continue
            # the first differing row and field
            i = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), min(len(got), len(want)))
            if i < min(len(got), len(want)):
                a, b = got[i], want[i]
                field = next(j for j in range(12) if a[j] != b[j])
                key = f"{NAMES.get(b[0], b[0])} field {field}"
            else:
                key = f"row count (converter {len(got)}, engine {len(want)})"
            bad[key] += 1
            if len(examples) < 12 and key not in [x[0] for x in examples]:
                examples.append((key, g, u, v, m["lines"], got, want))
    print(f"{len(logs)} games compared ({diverged_games} stopped where Showdown and the engine diverged); {compared} update views: "
          f"{same} identical, {compared - same} different")
    for k, n in bad.most_common():
        print(f"  {n:6d}  {k}")
    for key, g, u, v, lines, got, want in examples:
        print(f"\n--- {key}: game {g} update {u} viewer {v}")
        print("   showdown:", [l for l in lines if l.startswith("|") and not l.startswith(("|t:", "|upkeep", "|c|", "|j|"))][:16])
        print("   converter:", got)
        print("   engine:   ", want)


if __name__ == "__main__":
    main()
