"""Soup tournament: pick the best checkpoint / weight-soup of a finished run to start the next generation (v6.5) from.

Self-play RL orbits Nash instead of converging (v6 cycled with a ~1,600-iteration period), so the best *single* checkpoint
is a noisy pick (+-1.1% per 2,000 games) and averaging weights across the orbit usually beats every member. This script
makes that choice by measurement instead of by eye:

  stage 0  screen every saved checkpoint (EMA snapshots of the run) against fixed held-out anchors
  stage 1  build candidate soups (uniform top-k, sliding windows, whole-orbit, greedy soup) and screen them the same way
  stage 2  finalists (top-F by anchor score) play more games against the anchors AND head-to-head round robin;
           a Bradley-Terry fit over all stage-2 games picks the winner

Every match uses the same seed and team mixture, so candidates face identical team pairings (paired, low variance).
Results are cached in OUT/matches.jsonl, so an interrupted run resumes and a re-run with more games only plays the delta.
The winner is copied to OUT/best.pt and the exact launch command is printed.

    python selfplay/py/soup_tournament.py /root/work/v6/rl --out /root/work/v6/soup_tourney \\
        --anchor v5=sp:/root/work/v5/rl/ema_4000.pt
    TEACHER=/root/work/v6/soup_tourney/best.pt ./selfplay/launch_v65.sh
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import re
import shutil
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evaluate as evalmod  # noqa: E402
from cpus import available_cpus  # noqa: E402
from swa_ckpts import average_checkpoints  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]


def iter_of(p: Path) -> int:
    m = re.search(r"(\d+)(?=\.pt$)", p.name)
    return int(m.group(1)) if m else -1


class Arena:
    """Cached, seed-paired match runner. Players are loaded lazily and kept (the models are ~9M parameters)."""

    def __init__(self, a: argparse.Namespace, out: Path):
        self.a, self.out = a, out
        self.device = torch.device(a.device)
        self.threads = a.threads or available_cpus()
        self.cache_path = out / "matches.jsonl"
        self.cache: dict[tuple, dict] = {}
        if self.cache_path.exists():
            for line in self.cache_path.read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    self.cache[(r["a"], r["b"], r["games"], r["seed"], r["temperature"])] = r
        self.players: dict[str, object] = {}
        self.teams = tuple(a.teams)
        self.shares = tuple(float(x) for x in a.shares.split(","))
        if len(self.shares) != len(self.teams):
            raise SystemExit("--shares must have one weight per --teams directory")

    def player(self, spec: str):
        if spec not in self.players:
            self.players[spec] = evalmod.make_player(spec, self.device)
        return self.players[spec]

    def match(self, a_name: str, a_spec: str, b_name: str, b_spec: str, games: int) -> dict:
        key = (a_name, b_name, games, self.a.seed, self.a.temperature)
        if key in self.cache:
            return self.cache[key]
        # a bigger cached run of the same pairing is strictly better evidence: reuse it
        for (an, bn, g, sd, tp), r in self.cache.items():
            if (an, bn, sd, tp) == (a_name, b_name, self.a.seed, self.a.temperature) and g >= games:
                return r
        t0 = time.time()
        r = evalmod.play(self.player(a_spec), self.player(b_spec), games=games, tables=self.a.tables, teams=self.teams,
                         shares=self.shares, threads=self.threads, seed=self.a.seed, temperature=self.a.temperature,
                         device=self.device, max_turns=self.a.max_turns)
        rec = {"a": a_name, "b": b_name, "games": r["games"], "seed": self.a.seed, "temperature": self.a.temperature,
               "score": r["score"], "se": r["se"], "wins": r["wins"], "losses": r["losses"], "ties": r["ties"],
               "seconds": round(time.time() - t0, 1)}
        self.cache[(a_name, b_name, games, self.a.seed, self.a.temperature)] = rec
        with open(self.cache_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        return rec


def anchor_score(arena: Arena, name: str, spec: str, anchors: list[tuple[str, str]], games: int, tag: str = "") -> dict:
    per, scores, ses = {}, [], []
    for an, asp in anchors:
        r = arena.match(name, spec, an, asp, games)
        per[an] = r["score"]
        scores.append(r["score"])
        ses.append(r["se"])
    mean = sum(scores) / len(scores)
    se = math.sqrt(sum(s * s for s in ses)) / len(ses)
    print(f"  {tag}{name:<34s} mean {100 * mean:5.1f}% +- {100 * se:3.1f}  " +
          "  ".join(f"{k} {100 * v:5.1f}" for k, v in per.items()), flush=True)
    return {"name": name, "mean": mean, "se": se, "per": per}


def bradley_terry(players: list[str], results: list[tuple[str, str, float, int]], iters: int = 500) -> dict[str, float]:
    """Elo from pairwise (a, b, score_of_a, games) by the MM algorithm (ties count half). Anchored to mean 0."""
    w = {p: 1e-3 for p in players}
    n = {(p, q): 0.0 for p in players for q in players if p != q}
    for a, b, s, g in results:
        w[a] += s * g
        w[b] += (1 - s) * g
        n[(a, b)] += g
        n[(b, a)] += g
    skill = {p: 1.0 for p in players}
    for _ in range(iters):
        new = {}
        for p in players:
            den = sum(n[(p, q)] / (skill[p] + skill[q]) for q in players if q != p and n[(p, q)] > 0)
            new[p] = w[p] / den if den > 0 else skill[p]
        g = math.exp(sum(math.log(max(v, 1e-12)) for v in new.values()) / len(new))
        skill = {p: v / g for p, v in new.items()}
    return {p: 400.0 * math.log10(max(v, 1e-12)) for p, v in skill.items()}


def build_soup(out_dir: Path, name: str, members: list[Path]) -> Path | None:
    path = out_dir / "soups" / f"{name}.pt"
    if path.exists():
        return path
    try:
        average_checkpoints(members, path, overwrite=True)
    except SystemExit as e:  # architecture / key mismatch among members
        print(f"  skip soup {name}: {e}", flush=True)
        return None
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", help="RL run directory holding ema_*.pt / ema0.9995_*.pt / ema0.9999_*.pt snapshots")
    ap.add_argument("--out", default="", help="output dir (default: RUN_DIR/../soup_tourney)")
    ap.add_argument("--pattern", action="append", default=[], help="glob(s) of single checkpoints (default: ema_*.pt ema0.9999_*.pt)")
    ap.add_argument("--extra", action="append", default=[], help="extra checkpoint(s) to enter as singles (e.g. latest.pt)")
    ap.add_argument("--from-iter", type=int, default=0)
    ap.add_argument("--to-iter", type=int, default=10**9)
    ap.add_argument("--stride", type=int, default=200, help="keep singles whose iteration is a multiple of N (0: all)")
    ap.add_argument("--anchor", action="append", default=[], help="NAME=SPEC held-out opponent (spec: sp:PATH or pv:PATH). "
                    "Default: base + w10000. Keep these OUT of the next run's training pool!")
    ap.add_argument("--screen-games", type=int, default=400)
    ap.add_argument("--final-games", type=int, default=2000)
    ap.add_argument("--h2h-games", type=int, default=1000)
    ap.add_argument("--finalists", type=int, default=4)
    ap.add_argument("--topk", default="3,5,8", help="uniform soups of the top-k singles by screen score")
    ap.add_argument("--windows", default="3,5", help="sliding-window soup widths (in consecutive saved snapshots)")
    ap.add_argument("--no-greedy", action="store_true", help="skip the greedy soup (Wortsman et al.)")
    ap.add_argument("--temperature", type=float, default=1.0, help="sampling temperature of both sides (training eval uses 1.0)")
    ap.add_argument("--seed", type=int, default=777, help="shared by all matches (paired team draws); differs from training eval seed")
    ap.add_argument("--tables", default=str(ROOT / "selfplay" / "data" / "tables"))
    ap.add_argument("--teams", nargs="+", default=[str(ROOT / "selfplay" / "teams" / "superpool" / "gen1ou"),
                    str(ROOT / "selfplay" / "data" / "teams" / "hl_05_26" / "gen1ou"),
                    str(ROOT / "selfplay" / "teams" / "strong_teams2" / "gen1ou")])
    ap.add_argument("--shares", default="1,1,1", help="team-pool weights (default: the v6.5 3-way equal mixture)")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--max-turns", type=int, default=1000)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dry-run", action="store_true", help="list the candidates and exit")
    a = ap.parse_args()

    run = Path(a.run_dir)
    out = Path(a.out) if a.out else run.parent / "soup_tourney"
    out.mkdir(parents=True, exist_ok=True)

    anchors = []
    for spec in a.anchor:
        name, _, sp = spec.partition("=")
        anchors.append((name, sp) if sp else (os.path.basename(spec.split(":", 1)[-1]), spec))
    if not any(n == "base" for n, _ in anchors):
        anchors.insert(0, ("base", f"sp:{ROOT / 'selfplay' / 'models' / 'soup_second_half.pt'}"))
    if not any(n == "w10000" for n, _ in anchors):
        anchors.insert(1, ("w10000", f"pv:{ROOT / 'selfplay' / 'models' / 'weights_10000.pt'}"))

    pats = a.pattern or ["ema_*.pt", "ema0.9999_*.pt"]
    singles: list[Path] = []
    for pat in pats:
        for p in run.glob(pat):
            it = iter_of(p)
            if a.from_iter <= it <= a.to_iter and (a.stride <= 0 or it % a.stride == 0):
                singles.append(p)
    singles = sorted(set(singles), key=lambda p: (p.name.split("_")[0], iter_of(p)))
    singles += [Path(x) for x in a.extra]
    if not singles:
        raise SystemExit(f"no checkpoints matched {pats} in {run} (iters {a.from_iter}..{a.to_iter}, stride {a.stride})")
    print(f"{len(singles)} singles, {len(anchors)} anchors ({', '.join(n for n, _ in anchors)}); "
          f"teams {a.shares} T={a.temperature} seed={a.seed} device={a.device}")
    if a.dry_run:
        for p in singles:
            print("  ", p)
        return

    arena = Arena(a, out)
    spec_of = {p.stem: f"sp:{p}" for p in singles}
    path_of = {p.stem: p for p in singles}
    results: dict[str, dict] = {}

    print(f"\n== stage 0: singles vs anchors ({a.screen_games} games each) ==", flush=True)
    for p in singles:
        results[p.stem] = anchor_score(arena, p.stem, spec_of[p.stem], anchors, a.screen_games)
    ranked = sorted(singles, key=lambda p: -results[p.stem]["mean"])

    print("\n== stage 1: soups ==", flush=True)
    soups: dict[str, list[Path]] = {}
    for k in [int(x) for x in a.topk.split(",") if x]:
        if k <= len(ranked):
            soups[f"top{k}"] = ranked[:k]
    ema_main = sorted([p for p in singles if p.name.startswith("ema_")], key=iter_of)
    for w in [int(x) for x in a.windows.split(",") if x]:
        for i in range(0, max(0, len(ema_main) - w + 1)):
            soups[f"win{w}_{iter_of(ema_main[i])}-{iter_of(ema_main[i + w - 1])}"] = ema_main[i:i + w]
    if len(ema_main) >= 2:
        soups[f"orbit_{iter_of(ema_main[0])}-{iter_of(ema_main[-1])}"] = ema_main
    for name, members in soups.items():
        path = build_soup(out, name, members)
        if path is None:
            continue
        spec_of[name], path_of[name] = f"sp:{path}", path
        results[name] = anchor_score(arena, name, spec_of[name], anchors, a.screen_games, "soup ")

    if not a.no_greedy:
        # greedy soup: add ingredients in screen-score order, keep one only if the soup's anchor score does not drop
        print("\n== greedy soup ==", flush=True)
        keep = [ranked[0]]
        best = results[ranked[0].stem]["mean"]
        for cand in ranked[1:min(len(ranked), 12)]:
            tpath = out / "soups" / "greedy_trial.pt"
            try:
                average_checkpoints(keep + [cand], tpath, overwrite=True)
            except SystemExit:
                continue
            arena.players.pop(f"sp:{tpath}", None)  # the file is overwritten each trial: drop the stale loaded model
            tname = "greedy_trial_" + "+".join(m.stem for m in keep + [cand])  # unique per trial: safe cache key
            sc = anchor_score(arena, tname, f"sp:{tpath}", anchors, a.screen_games, "try  ")
            if sc["mean"] >= best:
                keep.append(cand)
                best = sc["mean"]
        gname = f"greedy{len(keep)}"
        gpath = build_soup(out, gname, keep)
        if gpath is not None:
            spec_of[gname], path_of[gname] = f"sp:{gpath}", gpath
            results[gname] = anchor_score(arena, gname, spec_of[gname], anchors, a.screen_games, "soup ")

    order = sorted(results, key=lambda n: -results[n]["mean"])
    finalists = order[:a.finalists]
    print(f"\n== stage 2: finalists {finalists} ==", flush=True)
    fin_res = {}
    for n in finalists:
        fin_res[n] = anchor_score(arena, n, spec_of[n], anchors, a.final_games, "final ")
    pair_results = []
    for n in finalists:
        for an, _ in anchors:
            pair_results.append((n, an, fin_res[n]["per"][an], a.final_games))
    for x, y in itertools.combinations(finalists, 2):
        r = arena.match(x, spec_of[x], y, spec_of[y], a.h2h_games)
        print(f"  h2h {x} vs {y}: {100 * r['score']:.1f}% +- {100 * r['se']:.1f} ({r['games']}g)", flush=True)
        pair_results.append((x, y, r["score"], r["games"]))
    players = finalists + [an for an, _ in anchors]
    elo = bradley_terry(players, pair_results)
    winner = max(finalists, key=lambda n: elo[n])

    best_path = out / "best.pt"
    shutil.copyfile(path_of[winner], best_path)
    lines = ["# Soup tournament", "", f"run `{run}`  teams {a.shares}  T={a.temperature}  seed {a.seed}", "",
             "| candidate | screen mean | final mean | BT Elo |", "|---|---:|---:|---:|"]
    for n in order:
        fm = f"{100 * fin_res[n]['mean']:.1f}%" if n in fin_res else ""
        el = f"{elo[n]:+.0f}" if n in elo else ""
        lines.append(f"| {n}{' **(winner)**' if n == winner else ''} | {100 * results[n]['mean']:.1f}% | {fm} | {el} |")
    lines += ["", "anchors BT Elo: " + ", ".join(f"{an} {elo[an]:+.0f}" for an, _ in anchors)]
    (out / "report.md").write_text("\n".join(lines) + "\n")
    (out / "summary.json").write_text(json.dumps({"winner": winner, "elo": elo, "screen": results, "final": fin_res,
                                                    "sources": {n: [str(m) for m in soups.get(n, [path_of[n]])] for n in finalists}}, indent=1))
    print(f"\nWINNER: {winner}  (BT Elo {elo[winner]:+.0f}; anchors {', '.join(f'{an} {elo[an]:+.0f}' for an, _ in anchors)})")
    print(f"copied to {best_path}\nstart v6.5 from it:\n  TEACHER={best_path} TEACHER_NAME=soup ./selfplay/launch_v65.sh")


if __name__ == "__main__":
    main()
