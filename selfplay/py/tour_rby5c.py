#!/usr/bin/env python3
"""Run 2000-game paired tournament vs oak rby5c at T=0, T=1, and T=1 (top-3).

If mean score < 48% and --auto-swap is passed, replaces v11 in selfplay/configs/v13_v5.toml
with rby5c=oak:<rby5c_path>.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import evaluate as evalmod  # noqa: E402

HF_URL = "https://huggingface.co/opencover/ataraxos-runs/resolve/main/rby5c/ckpt5400.pt"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cand", default="/root/work/v14_cooldown/rl/ema_1000.pt")
    ap.add_argument("--rby5c", default="/root/work/rby5c_ckpt5400.pt")
    ap.add_argument("--games", type=int, default=2000)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--device", default=None)
    ap.add_argument("--auto-swap", action="store_true")
    ap.add_argument("--config", default=str(REPO / "selfplay" / "configs" / "v13_v5.toml"))
    args = ap.parse_args()

    rby_p = Path(args.rby5c)
    if not rby_p.is_file():
        rby_p.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading rby5c checkpoint -> {rby_p} ...", flush=True)
        subprocess.run(["curl", "-fL", "-o", str(rby_p), HF_URL], check=True)

    dev = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    cand_spec = args.cand if ":" in args.cand else f"sp:{args.cand}"
    opp_spec = args.rby5c if ":" in args.rby5c else f"oak:{args.rby5c}"
    cand = evalmod.make_player(cand_spec, dev)
    opp = evalmod.make_player(opp_spec, dev)

    teams = (
        str(REPO / "selfplay" / "teams" / "superpool" / "gen1ou"),
        str(REPO / "selfplay" / "data" / "teams" / "hl_05_26" / "gen1ou"),
        str(REPO / "selfplay" / "teams" / "strong_teams2" / "gen1ou"),
    )
    tables = str(REPO / "selfplay" / "data" / "tables")

    modes = [
        ("T=0", 0.0, 0),
        ("T=1", 1.0, 0),
        ("T=1 top-3", 1.0, 3),
    ]
    scores = []
    for i, (label, temp, tk) in enumerate(modes):
        r = evalmod.play(
            cand, opp, games=args.games, tables=tables, teams=teams, shares=(1.0, 1.0, 1.0),
            threads=args.threads, seed=args.seed + i * 100, temperature=temp, topk=tk, device=dev,
        )
        scores.append(r["score"])
        print(
            f"[{label:9s}] {100*r['score']:.1f}% ± {100*r['se']:.1f} "
            f"({r['wins']}-{r['losses']}-{r['ties']} of {r['games']}, {r['seconds']:.1f}s; "
            f"cut={r['cut_off']}, inv={r['invalid_actions']})",
            flush=True,
        )

    mean_sc = sum(scores) / len(scores)
    print(f"\nMean vs rby5c across 3 modes: {100*mean_sc:.2f}%", flush=True)
    if mean_sc < 0.48:
        print("RESULT: < 48.0% -> rby5c is stronger; replacing v11 with rby5c in eval pool.", flush=True)
        if args.auto_swap:
            cfg_p = Path(args.config)
            txt = cfg_p.read_text()
            old = '  "v11=sp:/root/work/v11/rl/swa.pt",'
            new = f'  "rby5c=oak:{rby_p}",'
            if old in txt:
                cfg_p.write_text(txt.replace(old, new, 1))
                print(f"Updated {cfg_p}: v11 -> rby5c=oak:{rby_p}", flush=True)
            else:
                print(f"Note: {old!r} not found in {cfg_p} (already swapped?)", flush=True)
    else:
        print("RESULT: >= 48.0% -> keeping existing eval opponents.", flush=True)


if __name__ == "__main__":
    main()
