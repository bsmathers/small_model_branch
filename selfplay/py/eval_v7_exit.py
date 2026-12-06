"""Evaluate a v7 checkpoint with GPU-batched ExIt search (`ExItEvalPlayer`) on the 3-way mix.

Defaults to the verified `exp_c1_w4s1` 2-ply expectimax preset on `/root/work/v7/rl/swa.pt`.

Examples:
    python selfplay/py/eval_v7_exit.py
    python selfplay/py/eval_v7_exit.py --ckpt /root/work/v7/rl/swa.pt --games 1000 --opp-temps 1.0 0.0
    python selfplay/py/eval_v7_exit.py --mode nash --worlds 4 --cont-steps 1 --games 1000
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
from eval_v7_swa import (  # noqa: E402
    DEFAULT_TABLES,
    DEFAULT_TEAMS,
    format_result,
    parse_opponents,
    parse_shares,
)
from exit_search import ExItEvalPlayer, ExItSearchConfig, ModelRunner  # noqa: E402


DEFAULT_OPPONENTS = [
    f"base=sp:{REPO / 'selfplay' / 'models' / 'soup_second_half.pt'}",
]


def _resolve_dtype(name: str, device: torch.device) -> torch.dtype:
    if name == "auto":
        return torch.bfloat16 if device.type == "cuda" else torch.float32
    return {"f32": torch.float32, "f16": torch.float16, "bf16": torch.bfloat16}[name]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default="/root/work/v7/rl/swa.pt", help="Candidate checkpoint path")
    ap.add_argument("--opponent", action="append", default=None,
                    help="Opponent as name=spec (repeatable); defaults to base (soup_second_half.pt)")
    ap.add_argument("--games", type=int, default=1000)
    ap.add_argument("--cand-temp", type=float, default=0.0, help="Candidate sampling temperature after search (0: argmax)")
    ap.add_argument("--opp-temps", type=float, nargs="+", default=[1.0, 0.0], help="Opponent temperatures to evaluate")
    ap.add_argument("--dtype", choices=["auto", "f32", "f16", "bf16"], default="auto")
    ap.add_argument("--max-batch", type=int, default=2048)

    # Search parameters (default matches exp_c1_w4s1)
    ap.add_argument("--mode", choices=["expectimax", "nash", "gumbel", "beam2", "puct"], default="expectimax")
    ap.add_argument("--worlds", type=int, default=4)
    ap.add_argument("--dice", type=int, default=1)
    ap.add_argument("--k-own", type=int, default=4)
    ap.add_argument("--k-opp", type=int, default=3)
    ap.add_argument("--mass-own", type=float, default=0.98)
    ap.add_argument("--mass-opp", type=float, default=0.96)
    ap.add_argument("--cont-steps", type=int, default=1)
    ap.add_argument("--cont-blend", type=float, default=1.0)
    ap.add_argument("--tau", type=float, default=0.08)
    ap.add_argument("--search-opp-temp", type=float, default=1.0)
    ap.add_argument("--skip-prior", type=float, default=0.98)
    ap.add_argument("--whole-teams", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--particles", action="store_true")
    ap.add_argument("--beam-cells", type=int, default=6)
    ap.add_argument("--puct-sims", type=int, default=32)

    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--max-turns", type=int, default=1000)
    ap.add_argument("--tables", default=DEFAULT_TABLES)
    ap.add_argument("--teams-a", default=DEFAULT_TEAMS[0])
    ap.add_argument("--teams-b", default=DEFAULT_TEAMS[1])
    ap.add_argument("--teams-c", default=DEFAULT_TEAMS[2])
    ap.add_argument("--shares", default="1,1,1")
    ap.add_argument("--device", default=None)
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    dtype = _resolve_dtype(args.dtype, device)
    teams = (args.teams_a, args.teams_b, args.teams_c)
    shares = parse_shares(args.shares, len(teams))

    ckpt_path = args.ckpt[3:] if args.ckpt.startswith("sp:") else args.ckpt
    model = evalmod.load_selfplay(ckpt_path, "cpu")
    runner = ModelRunner(model, device, dtype=dtype, max_batch=args.max_batch)
    scfg = ExItSearchConfig(
        mode=args.mode,
        worlds=args.worlds,
        dice=args.dice,
        k_own=args.k_own,
        k_opp=args.k_opp,
        mass_own=args.mass_own,
        mass_opp=args.mass_opp,
        opp_temp=args.search_opp_temp,
        tau=args.tau,
        skip_prior=args.skip_prior,
        whole_teams=args.whole_teams,
        particles=args.particles,
        cont_steps=args.cont_steps,
        cont_blend=args.cont_blend,
        beam_cells=args.beam_cells,
        puct_sims=args.puct_sims,
    )
    cand = ExItEvalPlayer(runner, scfg, seed=args.seed + 1, temperature=args.cand_temp)
    opps = [(n, s, evalmod.make_player(s, device)) for n, s in parse_opponents(args.opponent or DEFAULT_OPPONENTS)]

    print(
        f"candidate: {ckpt_path} + ExIt({scfg.mode}, W={scfg.worlds}, S={scfg.dice}, "
        f"k={scfg.k_own}x{scfg.k_opp}, cont={scfg.cont_steps}, skip={scfg.skip_prior}, "
        f"whole_teams={scfg.whole_teams}) | cand_temp={args.cand_temp:g} | dtype={dtype} | device={device}",
        flush=True,
    )

    for opp_temp in args.opp_temps:
        for name, _spec, opp in opps:
            cand.searcher.reset_stats()
            res = evalmod.play(
                cand, opp, games=args.games, tables=args.tables, teams=teams, shares=shares,
                threads=args.threads, seed=args.seed, temperature=opp_temp, device=device, max_turns=args.max_turns,
            )
            st = cand.searcher.stats
            tot = max(1, st["total_decisions"])
            searched = max(1, st["searched_decisions"])
            print(
                f"{format_result(f'opp_T={opp_temp:g} vs {name}', res)} | "
                f"searched {st['searched_decisions']}/{st['total_decisions']} ({100 * st['skipped_decisions'] / tot:.1f}% skip), "
                f"flips {100 * st['argmax_flips'] / searched:.1f}%, kl {st['kl_sum'] / searched:.4f}, "
                f"evals/dec {st['evals'] / searched:.1f}, t_srch={st['search_s']:.1f}s "
                f"(env={st['env_s']:.1f}s gpu={st['gpu_s']:.1f}s solve={st['solve_s']:.1f}s)",
                flush=True,
            )


if __name__ == "__main__":
    main()
