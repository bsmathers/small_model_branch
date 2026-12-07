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


CANDIDATE_PRESETS: dict[str, dict] = {
    "puct_kt_forced": dict(
        mode="puct", worlds=4, puct_sims=48, whole_teams=True, particles=True,
        puct_forced_k=2.0, puct_prune_target=True, score_util_w=0.10, score_util_scale=0.25, skip_prior=0.98,
    ),
    "puct_mmd_kt": dict(
        mode="puct", worlds=4, puct_sims=48, puct_select="mmd", puct_mmd_beta=0.06, puct_mmd_alpha=0.008,
        puct_forced_k=1.5, puct_prune_target=True, whole_teams=True, particles=True,
        score_util_w=0.10, score_util_scale=0.25, skip_prior=0.98,
    ),
    "gumbel_eq": dict(
        mode="gumbel_eq", worlds=4, dice=2, gumbel_m=4, gumbel_sims=16, gumbel_opp_mode="nash",
        cont_steps=1, tau=0.12, eb_shrink=1.0, whole_teams=True, particles=True,
        score_util_w=0.10, score_util_scale=0.25, skip_prior=0.98,
    ),
    "nash_adapt_eb": dict(
        mode="nash", worlds=6, dice=2, dice_adaptive=6, dice_var_thresh=0.12, eb_shrink=1.0,
        cont_steps=1, tau=0.12, whole_teams=True, particles=True,
        score_util_w=0.10, score_util_scale=0.25, skip_prior=0.98,
    ),
    "ataraxos_eb": dict(
        mode="ataraxos", ata_root="paired", worlds=4, dice=4, ata_depth=4, ata_beta=0.04, ata_alpha=0.004,
        ata_eb_shrink=1.0, roll_temp=0.5, roll_temp_hi=1.0, whole_teams=True, particles=True,
        score_util_w=0.10, score_util_scale=0.25, skip_prior=0.98,
    ),
    "ataraxos_sh": dict(
        mode="ataraxos", ata_root="halve", worlds=4, dice=2, k_own=5, k_opp=3, mass_own=0.99,
        ata_halve_m=2, ata_halve_d1=3, ata_halve_s1=2, ata_depth=5, ata_halve_solver="mmd_mix",
        ata_val_mode="td", ata_td_lambda=0.7, ata_beta=0.04, ata_alpha=0.004, ata_eb_shrink=1.0,
        belief_world_w=1.0, roll_temp=0.5, roll_temp_hi=1.0, whole_teams=True, particles=True,
        score_util_w=0.10, score_util_scale=0.25, skip_prior=0.98,
    ),
    "ataraxos_iter_bel": dict(
        mode="ataraxos", ata_root="iter", ata_rounds=2, ata_eta=15.0, worlds=4, dice=3, ata_depth=4,
        ata_val_mode="td", ata_td_lambda=0.7, ata_beta=0.04, ata_alpha=0.004, ata_eb_shrink=1.0,
        belief_world_w=1.0, roll_temp=0.5, roll_temp_hi=1.0, whole_teams=True, particles=True,
        score_util_w=0.10, score_util_scale=0.25, skip_prior=0.98,
    ),
    "hybrid_ata_puct": dict(
        mode="puct", worlds=4, dice=4, puct_sims=48, puct_batch=8, puct_select="mmd",
        puct_mmd_beta=0.06, puct_mmd_alpha=0.008, puct_forced_k=0.0, puct_prune_target=False,
        puct_adaptive_prior=0.65, puct_tier1="ataraxos", ata_root="paired", ata_depth=4,
        ata_val_mode="td", ata_beta=0.04, ata_alpha=0.004, ata_eb_shrink=1.0,
        roll_temp=0.5, roll_temp_hi=1.0, belief_world_w=1.0, whole_teams=True, particles=True,
        score_util_w=0.10, score_util_scale=0.25, skip_prior=0.98,
    ),
    "gumbel_eq_cal": dict(
        mode="gumbel_eq", worlds=4, dice=2, gumbel_m=4, gumbel_sims=32, gumbel_cscale=0.5,
        gumbel_rescale=False, gumbel_opp_mode="nash", cont_steps=1, tau=0.06, eb_shrink=1.0,
        belief_world_w=1.0, whole_teams=True, particles=True,
        score_util_w=0.10, score_util_scale=0.25, skip_prior=0.98,
    ),
}
NEW_SUITE_PRESETS = ["puct_mmd_kt", "ataraxos_eb", "ataraxos_sh", "ataraxos_iter_bel", "hybrid_ata_puct", "gumbel_eq_cal"]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default="/root/work/v7/rl/swa.pt", help="Candidate checkpoint path")
    ap.add_argument("--aux-ckpt", default=None, help="Optional latest.pt with v7_aux (qadv/opt_head) weights")
    ap.add_argument("--opponent", action="append", default=None,
                    help="Opponent as name=spec (repeatable); defaults to base (soup_second_half.pt)")
    ap.add_argument("--preset", nargs="+", default=None, choices=sorted(CANDIDATE_PRESETS),
                    help="Named search preset(s) to evaluate sequentially")
    ap.add_argument("--suite", action="store_true", help="Run all candidate presets sequentially")
    ap.add_argument("--new-suite", action="store_true", help="Run new methodologies vs puct_mmd_kt & ataraxos_eb controls")
    ap.add_argument("--games", type=int, default=1000)
    ap.add_argument("--cand-temp", type=float, default=0.0, help="Candidate sampling temperature after search (0: argmax)")
    ap.add_argument("--opp-temps", type=float, nargs="+", default=[1.0, 0.0], help="Opponent temperatures to evaluate")
    ap.add_argument("--dtype", choices=["auto", "f32", "f16", "bf16"], default="auto")
    ap.add_argument("--max-batch", type=int, default=2048)

    # Search parameters (default matches exp_c1_w4s1 when neither --preset nor --suite is set)
    ap.add_argument("--mode", choices=["expectimax", "nash", "gumbel", "gumbel_eq", "beam2", "puct", "ataraxos"], default="expectimax")
    ap.add_argument("--worlds", type=int, default=4)
    ap.add_argument("--dice", type=int, default=1)
    ap.add_argument("--dice-adaptive", type=int, default=0)
    ap.add_argument("--dice-var-thresh", type=float, default=0.12)
    ap.add_argument("--eb-shrink", type=float, default=0.0)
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
    ap.add_argument("--puct-batch", type=int, default=4)
    ap.add_argument("--puct-select", choices=["ucb", "mmd"], default="ucb")
    ap.add_argument("--puct-forced-k", type=float, default=0.0)
    ap.add_argument("--puct-prune", action="store_true")
    ap.add_argument("--puct-adaptive-prior", type=float, default=0.0)
    ap.add_argument("--puct-tier1", choices=["exp_c1", "fast_puct", "ataraxos", "none"], default="exp_c1")
    ap.add_argument("--gumbel-sims", type=int, default=16)
    ap.add_argument("--gumbel-m", type=int, default=4)
    ap.add_argument("--gumbel-cscale", type=float, default=0.1)
    ap.add_argument("--gumbel-rescale", action="store_true")
    ap.add_argument("--gumbel-opp-mode", choices=["nash", "expectimax"], default="nash")
    ap.add_argument("--ata-root", choices=["paired", "matrix", "iter", "halve"], default="paired")
    ap.add_argument("--ata-depth", type=int, default=4)
    ap.add_argument("--ata-val-mode", choices=["leaf", "tail", "all_post1", "td"], default="leaf")
    ap.add_argument("--belief-world-w", type=float, default=0.0)
    ap.add_argument("--score-util-w", type=float, default=0.0)
    ap.add_argument("--score-util-scale", type=float, default=0.25)
    ap.add_argument("--regret-warm", type=float, default=0.0)
    ap.add_argument("--opt-mix", type=float, default=0.0)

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
    qadv_head = opt_head = None
    if args.aux_ckpt:
        from lora_good_play import ActionAdvHead
        from train_v7 import OptimisticPolicyHead
        aux_ck = torch.load(args.aux_ckpt, map_location="cpu", weights_only=False).get("v7_aux", {})
        if "qadv" in aux_ck:
            qadv_head = ActionAdvHead(model.cfg.d)
            qadv_head.load_state_dict(aux_ck["qadv"])
        if "opt_head" in aux_ck:
            opt_head = OptimisticPolicyHead(model.cfg.d)
            opt_head.load_state_dict(aux_ck["opt_head"])

    runner = ModelRunner(
        model, device, dtype=dtype, max_batch=args.max_batch,
        score_util_w=args.score_util_w, score_util_scale=args.score_util_scale,
        qadv_head=qadv_head, opt_head=opt_head, opt_mix=args.opt_mix,
    )
    opps = [(n, s, evalmod.make_player(s, device)) for n, s in parse_opponents(args.opponent or DEFAULT_OPPONENTS)]

    if args.suite:
        runs = [(name, ExItSearchConfig(**CANDIDATE_PRESETS[name])) for name in CANDIDATE_PRESETS]
    elif args.new_suite:
        runs = [(name, ExItSearchConfig(**CANDIDATE_PRESETS[name])) for name in NEW_SUITE_PRESETS]
    elif args.preset:
        runs = [(name, ExItSearchConfig(**CANDIDATE_PRESETS[name])) for name in args.preset]
    else:
        runs = [(
            args.mode,
            ExItSearchConfig(
                mode=args.mode,
                worlds=args.worlds,
                dice=args.dice,
                dice_adaptive=args.dice_adaptive,
                dice_var_thresh=args.dice_var_thresh,
                eb_shrink=args.eb_shrink,
                ata_eb_shrink=args.eb_shrink,
                ata_root=args.ata_root,
                ata_depth=args.ata_depth,
                ata_val_mode=args.ata_val_mode,
                belief_world_w=args.belief_world_w,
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
                puct_batch=args.puct_batch,
                puct_select=args.puct_select,
                puct_forced_k=args.puct_forced_k,
                puct_prune_target=args.puct_prune,
                puct_adaptive_prior=args.puct_adaptive_prior,
                puct_tier1=args.puct_tier1,
                gumbel_sims=args.gumbel_sims,
                gumbel_m=args.gumbel_m,
                gumbel_cscale=args.gumbel_cscale,
                gumbel_rescale=args.gumbel_rescale,
                gumbel_opp_mode=args.gumbel_opp_mode,
                score_util_w=args.score_util_w,
                score_util_scale=args.score_util_scale,
                regret_warm_w=args.regret_warm,
            ),
        )]

    summary = []
    for label, scfg in runs:
        runner.score_util_w = float(scfg.score_util_w)
        runner.score_util_scale = float(scfg.score_util_scale)
        cand = ExItEvalPlayer(runner, scfg, seed=args.seed + 1, temperature=args.cand_temp)
        print(
            f"[{label}] {ckpt_path} + ExIt({scfg.mode}, W={scfg.worlds}, S={scfg.dice}"
            f"{f'->{scfg.dice_adaptive}' if scfg.dice_adaptive > scfg.dice else ''}, "
            f"whole={scfg.whole_teams}, part={scfg.particles}, su={scfg.score_util_w:g}, "
            f"eb={max(scfg.eb_shrink, scfg.ata_eb_shrink):g}) | cand_temp={args.cand_temp:g} | dtype={dtype} | device={device}",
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
                summary.append((label, opp_temp, name, res["score"], res["se"], res["seconds"]))
                print(
                    f"{format_result(f'[{label}] opp_T={opp_temp:g} vs {name}', res)} | "
                    f"searched {st['searched_decisions']}/{st['total_decisions']} ({100 * st['skipped_decisions'] / tot:.1f}% skip), "
                    f"flips {100 * st['argmax_flips'] / searched:.1f}%, kl {st['kl_sum'] / searched:.4f}, "
                    f"evals/dec {st['evals'] / searched:.1f}, t_srch={st['search_s']:.1f}s "
                    f"(env={st['env_s']:.1f}s gpu={st['gpu_s']:.1f}s solve={st['solve_s']:.1f}s)",
                    flush=True,
                )

    if len(summary) > 1:
        print("\n=== Ranked Summary ===", flush=True)
        for label, opp_temp, name, sc, se, sec in sorted(summary, key=lambda x: x[3], reverse=True):
            print(f"  {label:16s} opp_T={opp_temp:g} vs {name:6s}: {100 * sc:.1f}% ± {100 * se:.1f} ({sec} s)", flush=True)


if __name__ == "__main__":
    main()
