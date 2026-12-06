"""Evaluate a plain v7 checkpoint (e.g. swa.pt) on the 3-way training team mix.

Examples:
    python selfplay/py/eval_v7_swa.py
    python selfplay/py/eval_v7_swa.py --ckpt /root/work/v7/rl/swa.pt --games 4000 --temps 1.0 0.0
    python selfplay/py/eval_v7_swa.py --ckpt /root/work/v7/rl/ema_3199.pt --opponent base=sp:selfplay/models/soup_second_half.pt
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import evaluate as evalmod  # noqa: E402


DEFAULT_TEAMS = (
    str(REPO / "selfplay" / "teams" / "superpool" / "gen1ou"),
    str(REPO / "selfplay" / "data" / "teams" / "hl_05_26" / "gen1ou"),
    str(REPO / "selfplay" / "teams" / "strong_teams2" / "gen1ou"),
)
DEFAULT_TABLES = str(REPO / "selfplay" / "data" / "tables")
DEFAULT_OPPONENTS = [
    f"base=sp:{REPO / 'selfplay' / 'models' / 'soup_second_half.pt'}",
    f"w10000=pv:{REPO / 'selfplay' / 'models' / 'weights_10000.pt'}",
    "v6=sp:/root/work/v6/rl/ema0.9999_3000.pt",
]


def normalize_spec(spec: str) -> str:
    """Prefix bare checkpoint paths with `sp:` so evaluate.make_player accepts them."""
    return spec if spec.startswith(("sp:", "pv:")) else f"sp:{spec}"


def parse_opponents(specs: list[str]) -> list[tuple[str, str]]:
    """Parse `name=spec` or bare `spec` strings into `(label, normalized_spec)` pairs."""
    out: list[tuple[str, str]] = []
    for raw in specs:
        if "=" in raw:
            name, spec = raw.split("=", 1)
        else:
            spec = raw
            name = Path(spec.split(":", 1)[-1].split("@", 1)[0]).stem
        out.append((name, normalize_spec(spec)))
    return out


def parse_shares(raw: str, n_teams: int) -> tuple[float, ...]:
    """Parse comma-separated team sampling shares matching `n_teams` directories."""
    shares = tuple(float(x) for x in raw.split(","))
    if len(shares) != n_teams:
        raise SystemExit(f"Expected {n_teams} shares matching teams A/B/C, got {raw!r}")
    return shares


def format_result(prefix: str, res: dict) -> str:
    """Format an `evaluate.play` result dictionary consistently."""
    return (
        f"{prefix}: {100 * res['score']:.1f}% ± {100 * res['se']:.1f} "
        f"({res['wins']}-{res['losses']}-{res['ties']} of {res['games']}, {res['seconds']} s; "
        f"cut={res['cut_off']}, invalid={res['invalid_actions']})"
    )


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default="/root/work/v7/rl/swa.pt", help="Candidate checkpoint path or sp:/pv: spec")
    ap.add_argument("--opponent", action="append", default=None,
                    help="Opponent as name=spec (repeatable); defaults to base, w10000, and v6")
    ap.add_argument("--games", type=int, default=4000, help="Paired games per matchup (rounded to multiple of 4 by evaluate)")
    ap.add_argument("--temps", type=float, nargs="+", default=[1.0, 0.0], help="Temperatures to evaluate")
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--max-turns", type=int, default=1000)
    ap.add_argument("--tables", default=DEFAULT_TABLES)
    ap.add_argument("--teams-a", default=DEFAULT_TEAMS[0])
    ap.add_argument("--teams-b", default=DEFAULT_TEAMS[1])
    ap.add_argument("--teams-c", default=DEFAULT_TEAMS[2])
    ap.add_argument("--shares", default="1,1,1", help="Comma-separated sampling weights for teams A,B,C")
    ap.add_argument("--device", default=None)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    teams = (args.teams_a, args.teams_b, args.teams_c)
    shares = parse_shares(args.shares, len(teams))

    cand_spec = normalize_spec(args.ckpt)
    opps = parse_opponents(args.opponent or DEFAULT_OPPONENTS)

    print(f"candidate: {cand_spec} | device={device} | games={args.games} | temps={args.temps} | shares={shares}", flush=True)
    cand = evalmod.make_player(cand_spec, device)
    loaded_opps = [(name, spec, evalmod.make_player(spec, device)) for name, spec in opps]

    for temp in args.temps:
        for name, _spec, opp in loaded_opps:
            res = evalmod.play(
                cand, opp, games=args.games, tables=args.tables, teams=teams, shares=shares,
                threads=args.threads, seed=args.seed, temperature=temp, device=device, max_turns=args.max_turns,
            )
            print(format_result(f"T={temp:g} vs {name}", res), flush=True)


if __name__ == "__main__":
    main()
