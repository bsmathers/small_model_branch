"""Generate a diverse Gen 1 OU team pool using poke-env's Smogon usage-stats teambuilder (Loxias 50/50 team recipe).

Writes Showdown-format `.gen1ou_team` files directly readable by libpkrl (`--teams-a OUT_DIR`).

Usage:
    python selfplay/py/generate_smogon_teams.py selfplay/data/teams/smogon_gen1ou --count 10000
"""
from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", help="output directory for .gen1ou_team files")
    ap.add_argument("--format", default="gen1ou")
    ap.add_argument("--count", type=int, default=10000)
    args = ap.parse_args()

    try:
        from poke_env.teambuilder import generate_team
    except ImportError as e:
        raise SystemExit(
            f"poke_env.teambuilder.generate_team not found ({e}); upgrade poke-env >= 0.16 (`pip install -U poke-env`)."
        )

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    wrote = 0
    for i in range(args.count):
        team = generate_team(args.format)
        text = "\n\n".join(p.formatted for p in team) + "\n"
        (out / f"team_{i:06d}.{args.format}_team").write_text(text)
        wrote += 1
        if wrote % 1000 == 0:
            print(f"generated {wrote:,}/{args.count:,} {args.format} teams -> {out}", flush=True)
    print(f"done: {wrote:,} teams in {out}")


if __name__ == "__main__":
    main()
