"""Out-of-sample search benchmark: evaluate v13p (OakRby5Model / LoxiasModel) + 6 search variants vs base.

Runs paired, team-swapped matches (`env.set_paired(True)`) with identical seeds/teams across:
  - `plain_T0` / `plain_T1` (no search baselines)
  - `vanilla_ataraxos`      (Ataraxos paper rollout search)
  - `oak_exmmd`             (oak multi-round Joint Bayesian Extragradient MMD)
  - `oak_rd_matrix`         (oak empirical-matrix Bayesian Replicator Dynamics)
  - `spreek_robust_mmd`     (@Spreek opponent-model uncertainty penalties + asymmetric foe ExMMD)
  - `support_cfr1p`         (full-width 1-ply Equilibrium-in-Support + exhaustive-foe KL-CFR+ + 1v1 solver)
  - `safe_exploit_exmmd`    (3-type behavioral foe mixture + Safe epsilon-Exploitation + 1v1 solver)

Example (on Vast GPU):
    python selfplay/py/eval_oak_search.py \
        --ckpt /root/work/v13_pure_oak/rl/swa.pt \
        --opponent sp:selfplay/models/soup_second_half.pt \
        --games 400 --worlds 4 --budget 256 --depth 4
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import belief_sampler as bmod  # noqa: E402
import evaluate as evalmod  # noqa: E402
import oak_search as osrch  # noqa: E402
import pkrl  # noqa: E402
from cpus import available_cpus  # noqa: E402
from distill_v65 import parse_team_mix  # noqa: E402


@torch.no_grad()
def run_paired_match(
    runner: osrch.StatelessNetRunner,
    scfg: osrch.OakSearchConfig | None,
    opp_player,
    tables: str,
    team_dirs: tuple[str, ...],
    team_shares: tuple[float, ...],
    device: torch.device,
    *,
    games: int,
    seed: int,
    threads: int,
    max_turns: int = 300,
    plain_temp: float = 0.0,
    opp_temp: float = 0.0,
    log_every: int = 40,
    log_secs: float = 15.0,
    belief_model: bmod.TrajectoryBeliefModel | None = None,
    leaf_runner: osrch.StatelessNetRunner | None = None,
) -> dict:
    """Run `games` paired games (even = cand P1, odd = cand P2; same teams swapped per pair)."""
    if games % 2 != 0:
        raise ValueError(f"paired eval requires even --games, got {games}")
    amp = device.type == "cuda"
    opp_stateless = bool(getattr(opp_player, "stateless", False))
    opp_needs_events = bool(getattr(opp_player, "needs_events", (not opp_stateless) and (not isinstance(opp_player, evalmod.PolicyValuePlayer))))

    searcher = (
        osrch.BatchedOakSearcher(runner, scfg, seed=seed + 77, leaf_runner=leaf_runner)
        if scfg is not None
        else None
    )
    belief_tracker = (
        bmod.BatchedBeliefTracker(
            games, device, tables_dir=tables,
            track_own=(scfg.own_types > 1 or scfg.info_hide_lam > 0.0),
            model=belief_model,
        )
        if (scfg is not None and scfg.use_belief)
        else None
    )
    runner.eval_calls = 0
    runner.eval_rows = 0

    env = pkrl.Env(games, min(threads, 64), seed, tables, team_dirs, shares=team_shares, max_turns=max_turns)
    env.set_paired(True)
    if scfg is not None:
        env.set_team_det(scfg.whole_teams)
    env.set_skip_events(not opp_needs_events)

    try:
        obs = env.reset()
        done = torch.zeros(games, dtype=torch.bool)
        game_scores = np.full((games,), 0.5, dtype=np.float64)
        h_opp = None if opp_stateless else torch.zeros((2 * games, opp_player.d), dtype=torch.float32, device=device)

        g_idx = torch.arange(games)
        c_row = torch.where((g_idx % 2) == 0, 2 * g_idx, 2 * g_idx + 1)
        o_row = torch.where((g_idx % 2) == 0, 2 * g_idx + 1, 2 * g_idx)
        cand_is_p1 = ((g_idx % 2) == 0).numpy()
        gen = torch.Generator().manual_seed(seed + 999)

        wins = losses = ties = 0
        decisions = 0
        searched_total = 0
        solved_1v1_total = 0
        search_sec = 0.0
        t0 = time.perf_counter()
        last_log_t = t0

        for turn in range(max_turns + 4):
            if bool(done.all()):
                break
            valid = obs["valid"].bool()
            first = obs["first"].bool()
            act = torch.zeros(2 * games, dtype=torch.uint8)

            c_act = c_row[valid[c_row] & (~done)]
            o_act = o_row[valid[o_row] & (~done)]

            if c_act.numel() > 0:
                decisions += int(c_act.numel())
                ts = time.perf_counter()
                if belief_tracker is not None:
                    belief_tracker.update_from_obs(obs, c_act)
                if searcher is not None:
                    if opp_needs_events:
                        env.set_skip_events(True)
                    try:
                        c_picks, sinfo = searcher.search(env, obs, c_act, belief=belief_tracker)
                    finally:
                        if opp_needs_events:
                            env.set_skip_events(False)
                    act[c_act] = c_picks
                    searched_total += int(sinfo.get("searched", 0))
                    solved_1v1_total += int(sinfo.get("solved_1v1", 0))
                else:
                    lg = runner.policy(obs["ids"][c_act], obs["floats"][c_act], obs["legal"][c_act])
                    leg = obs["legal"][c_act] > 0
                    lg = lg.masked_fill(~leg, float("-inf"))
                    if plain_temp <= 0.0:
                        act[c_act] = lg.argmax(dim=-1).to(torch.uint8)
                    else:
                        pr = torch.softmax(lg / float(plain_temp), dim=-1)
                        act[c_act] = torch.multinomial(pr.clamp_min(1e-12), 1, generator=gen).squeeze(-1).to(torch.uint8)
                search_sec += time.perf_counter() - ts

            if o_act.numel() > 0:
                o_dev = {
                    k: (v.to(device, non_blocking=True) if k in ("ids", "floats", "legal", "events", "n_events") else v)
                    for k, v in obs.items()
                }
                o_idx_d = o_act.to(device)
                if h_opp is not None:
                    h_in = torch.where(first[o_act].to(device)[:, None], torch.zeros_like(h_opp[o_idx_d]), h_opp[o_idx_d])
                else:
                    h_in = torch.zeros((o_act.numel(), 1), device=device)
                lg_o, h_new = opp_player(o_dev, o_idx_d, h_in, amp=amp)
                if h_opp is not None:
                    h_opp[o_idx_d] = h_new
                leg_o = (obs["legal"][o_act] > 0).to(device)
                lg_o = lg_o.float().masked_fill(~leg_o, float("-inf"))
                if opp_temp <= 0.0:
                    act[o_act] = lg_o.argmax(dim=-1).to(torch.uint8).cpu()
                else:
                    pr_o = torch.softmax(lg_o / float(opp_temp), dim=-1).cpu()
                    act[o_act] = torch.multinomial(pr_o.clamp_min(1e-12), 1, generator=gen).squeeze(-1).to(torch.uint8)

            obs = env.step(act)
            ended = obs["ended"].bool() & (~done)
            if bool(ended.any()):
                out = obs["outcome"].numpy()  # P1 perspective: +1, -1, 0
                e_idx = torch.nonzero(ended, as_tuple=False).squeeze(1).numpy()
                for g in e_idx:
                    o_p1 = int(out[g])
                    c_out = o_p1 if cand_is_p1[g] else -o_p1
                    if c_out > 0:
                        wins += 1
                        game_scores[g] = 1.0
                    elif c_out < 0:
                        losses += 1
                        game_scores[g] = 0.0
                    else:
                        ties += 1
                        game_scores[g] = 0.5
                done |= ended

            now_t = time.perf_counter()
            hit_turn = (log_every > 0 and (turn + 1) % log_every == 0)
            hit_time = (log_secs > 0.0 and (now_t - last_log_t) >= log_secs)
            if (hit_turn or hit_time) and (log_every > 0 or log_secs > 0.0):
                n_fin = int(done.sum())
                dt = now_t - t0
                ms_d = 1000.0 * search_sec / max(decisions, 1)
                ev_ks = runner.eval_rows / max(search_sec, 1e-6) / 1e3
                print(
                    f"    turn {turn+1:3d}: {n_fin:3d}/{games} finished ({wins}-{losses}-{ties}) | "
                    f"dec={decisions:5d} | {ms_d:6.1f} ms/dec | {ev_ks:6.1f}k evals/s | {dt:.1f}s elapsed",
                    flush=True,
                )
                last_log_t = now_t

        # Any game still open at max_turns+4 counts as tie
        still = ~done
        if bool(still.any()):
            ties += int(still.sum())

        # Paired SE (variance across team pairs cancels matchup strength variance!)
        pair_means = 0.5 * (game_scores[0::2] + game_scores[1::2])
        score = float(pair_means.mean())
        n_pairs = len(pair_means)
        se = float(pair_means.std(ddof=1) / math.sqrt(n_pairs)) if n_pairs > 1 else 0.0
        elapsed = time.perf_counter() - t0
        ms_per_dec = 1000.0 * search_sec / max(decisions, 1)

        return {
            "score": score,
            "se": se,
            "wins": wins,
            "losses": losses,
            "ties": ties,
            "games": games,
            "decisions": decisions,
            "searched": searched_total,
            "solved_1v1": solved_1v1_total,
            "eval_rows": runner.eval_rows,
            "ms_per_dec": ms_per_dec,
            "seconds": elapsed,
        }
    finally:
        env.close()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", default="/root/work/v13_pure_oak/rl/swa.pt", help="Candidate stateless model checkpoint (v13p / v13_oak_v2 / v11)")
    ap.add_argument("--use-search-val-head", action="store_true", help="If --ckpt has a separate trained `search_value_head`, swap it onto value_head for search")
    ap.add_argument("--leaf-ckpt", default="auto", help="Optional secondary model for cross-architecture leaf ensemble ('auto', 'none', or path)")
    ap.add_argument("--opponent", default="sp:selfplay/models/soup_second_half.pt", help="Opponent spec (sp:PATH, pv:PATH, or 'self' for same --ckpt)")
    ap.add_argument(
        "--variants",
        default="round5",
        help=f"Variant suite ('nano_v11', 'round5', 'round4', 'round3', 'belief', 'round2', 'round1', 'all') or comma-separated names from {','.join(osrch.ALL_VARIANTS)}",
    )
    ap.add_argument("--belief", action="store_true", help="Force causal belief-model determinization on all selected variants")
    ap.add_argument("--games", type=int, default=400, help="Paired games per variant (must be even; 400 -> SE ~2.2%%)")
    ap.add_argument("--worlds", type=int, default=0, help="Override determinized worlds W (0 = use variant preset)")
    ap.add_argument("--budget", type=int, default=0, help="Override total rollouts per root B (0 = use variant preset)")
    ap.add_argument("--depth", type=int, default=0, help="Override rollout depth D in turns (0 = use variant preset)")
    ap.add_argument("--clip-k", type=float, default=None, help="Override uniform-threshold clipping k (0=off, 1.0=prune <1/N, -1=argmax)")
    ap.add_argument("--sample-temp", type=float, default=None, help="Override search root sampling temp (0=argmax, 1.0=sample)")
    ap.add_argument("--opp-temp", type=float, default=0.0, help="Opponent sampling temperature (0.0=argmax strongest base, 1.0=stochastic)")
    ap.add_argument("--no-plain", action="store_true", help="Skip plain T=0 and T=1 no-search baselines")
    ap.add_argument("--bench-speed", action="store_true", help="Run a 15-second speed benchmark (32g x 3 turns) for all selected variants and exit")
    ap.add_argument("--tables", default="selfplay/data/tables")
    ap.add_argument("--teams-a", default="selfplay/teams/superpool/gen1ou")
    ap.add_argument("--teams-b", default="selfplay/data/teams/hl_05_26/gen1ou")
    ap.add_argument("--teams-c", default="selfplay/teams/strong_teams2/gen1ou")
    ap.add_argument("--shares", default="1,1,1")
    ap.add_argument("--max-turns", type=int, default=300)
    ap.add_argument("--eval-batch", type=int, default=4096)
    ap.add_argument("--max-rollouts", type=int, default=65536, help="Max concurrent rollouts per search wave (caps peak RAM)")
    ap.add_argument("--compile", choices=["auto", "on", "off"], default="auto", help="torch.compile policy/value fast paths (3-4x faster on CUDA)")
    ap.add_argument("--log-every", type=int, default=15, help="Print progress every N turns during search")
    ap.add_argument("--log-secs", type=float, default=15.0, help="Also print progress whenever >= S seconds elapsed since last log")
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--device", default="")
    ap.add_argument("--out-jsonl", default="", help="Optional path to append JSONL results")
    args = ap.parse_args(argv)

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    threads = args.threads if args.threads > 0 else available_cpus()

    teams_c = args.teams_c if (args.teams_c != "none" and Path(args.teams_c).is_dir()) else "none"
    shares_s = args.shares if teams_c != "none" else "1,1"
    teams, shares = parse_team_mix(args.teams_a, args.teams_b, teams_c, shares_s)

    print(f"Loading candidate: {args.ckpt} on {device} (compile={args.compile})...", flush=True)
    cand_model = evalmod.load_selfplay(args.ckpt, device)
    if args.use_search_val_head:
        import train_search_value as tsv
        ck_raw = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        if tsv.attach_search_value_head(cand_model, ck_raw):
            print("Attached dedicated `search_value_head` onto candidate model for leaf evaluation.", flush=True)
        else:
            print("WARNING: --use-search-val-head set, but no `search_value_head` found in checkpoint.", flush=True)
    runner = osrch.StatelessNetRunner(cand_model, device, batch_size=args.eval_batch, compile_mode=args.compile)
    if runner.use_compile:
        t_wu = time.perf_counter()
        print("Warming up dynamic torch.compile kernels (one-time)...", flush=True)
        runner.warmup()
        print(f"Warmup complete in {time.perf_counter() - t_wu:.1f}s.", flush=True)

    opp_spec = f"sp:{args.ckpt}" if args.opponent.strip().lower() == "self" else args.opponent
    print(f"Loading opponent : {opp_spec} (opp_temp={args.opp_temp})...", flush=True)
    opp_player = evalmod.make_player(opp_spec, device)

    v_arg = args.variants.strip()
    if v_arg == "all":
        variant_names = list(osrch.ALL_VARIANTS)
    elif v_arg == "nano_v11":
        variant_names = list(osrch.NANO_V11_VARIANTS)
    elif v_arg == "round5":
        variant_names = list(osrch.ROUND5_VARIANTS)
    elif v_arg == "round4":
        variant_names = list(osrch.ROUND4_VARIANTS)
    elif v_arg == "round3":
        variant_names = list(osrch.ROUND3_VARIANTS)
    elif v_arg == "belief":
        variant_names = list(osrch.BELIEF_VARIANTS)
    elif v_arg == "round1":
        variant_names = list(osrch.ROUND1_VARIANTS)
    elif v_arg == "round2":
        variant_names = list(osrch.ROUND2_VARIANTS)
    else:
        variant_names = [v.strip() for v in v_arg.split(",") if v.strip()]
    for v in variant_names:
        if v not in osrch.ALL_VARIANTS:
            raise ValueError(f"Unknown variant {v!r}; valid: {osrch.ALL_VARIANTS}")

    # Load optional secondary leaf-value ensemble model (distinct architecture/checkpoint)
    leaf_runner = None
    need_leaf_ens = any(osrch.make_variant_config(v).leaf_ensemble for v in variant_names)
    if need_leaf_ens and args.leaf_ckpt.lower() != "none":
        leaf_path = None
        cand_real = str(Path(args.ckpt).resolve()) if Path(args.ckpt).exists() else args.ckpt
        if args.leaf_ckpt.lower() == "auto":
            for cand_leaf in (
                "/root/work/v13_oak_v2/rl/swa.pt",
                "/root/work/v13_oak_v2/rl/latest.pt",
                "/root/work/v11/rl/swa.pt",
                "/root/work/v11/rl/best.pt",
                "selfplay/models/v11_swa.pt",
                "selfplay/models/v11_best.pt",
            ):
                if Path(cand_leaf).is_file() and str(Path(cand_leaf).resolve()) != cand_real:
                    leaf_path = cand_leaf
                    break
        elif Path(args.leaf_ckpt).is_file():
            leaf_path = args.leaf_ckpt
        if leaf_path is not None:
            print(f"Loading leaf ensemble model: {leaf_path} on {device}...", flush=True)
            leaf_model = evalmod.load_selfplay(leaf_path, device)
            leaf_runner = osrch.StatelessNetRunner(leaf_model, device, batch_size=args.eval_batch, compile_mode=args.compile)
        else:
            print("Leaf ensemble: no distinct secondary checkpoint found; falling back to Dual-POV leaf averaging.", flush=True)

    # Load belief GRU once on device if any selected variant uses belief determinization
    belief_model = None
    need_belief = bool(args.belief) or any(osrch.make_variant_config(v).use_belief for v in variant_names)
    if need_belief:
        print(f"Loading causal belief GRU: {bmod.DEFAULT_BELIEF_DIR} on {device}...", flush=True)
        belief_model = bmod.TrajectoryBeliefModel().to(device)

    w_lbl = str(args.worlds) if args.worlds > 0 else "preset"
    b_lbl = str(args.budget) if args.budget > 0 else "preset"
    d_lbl = str(args.depth) if args.depth > 0 else "preset"
    print(
        f"\nOOS Search Benchmark: {Path(args.ckpt).name} vs {opp_spec} | "
        f"suite={v_arg} games={args.games} (paired) W={w_lbl} B={b_lbl} D={d_lbl} opp_T={args.opp_temp} threads={threads}\n",
        flush=True,
    )

    results: list[tuple[str, dict]] = []
    out_fp = Path(args.out_jsonl) if args.out_jsonl else None
    if out_fp is not None:
        out_fp.parent.mkdir(parents=True, exist_ok=True)

    def _record(label: str, res: dict, cfg_dict: dict | None = None):
        results.append((label, res))
        print(
            f"==> {label:22s}: {100*res['score']:5.1f}% ± {100*res['se']:4.1f} "
            f"({res['wins']}-{res['losses']}-{res['ties']} of {res['games']}) | "
            f"{res['ms_per_dec']:5.2f} ms/dec | 1v1={res['solved_1v1']:4d} | {res['seconds']:6.1f}s",
            flush=True,
        )
        if out_fp is not None:
            with out_fp.open("a") as f:
                f.write(json.dumps({"label": label, "ckpt": args.ckpt, "opponent": args.opponent, "cfg": cfg_dict, **res}) + "\n")

    if args.bench_speed:
        print(f"\n{'Variant':24s} | {'ms/dec':9s} | {'evals/dec':10s} | {'k evals/s':10s} | {'Status (<=70ms)':15s}")
        print("-" * 80)
        for vname in variant_names:
            scfg = osrch.make_variant_config(vname, worlds=args.worlds, budget=args.budget, depth=args.depth)
            scfg.eval_batch = args.eval_batch
            scfg.max_rollouts = args.max_rollouts
            if args.belief:
                scfg.use_belief = True
            res = run_paired_match(
                runner, scfg, opp_player, args.tables, teams, shares, device,
                games=32, seed=args.seed, threads=threads, max_turns=3,
                opp_temp=args.opp_temp, log_every=0, log_secs=0.0,
                belief_model=belief_model, leaf_runner=leaf_runner,
            )
            ms_d = res["ms_per_dec"]
            ev_d = res["eval_rows"] / max(res["decisions"], 1)
            ev_ks = res["eval_rows"] / max(res["seconds"], 1e-6) / 1e3
            status = "PASS" if ms_d <= 70.0 else "OVER 70ms!"
            print(f"{vname:24s} | {ms_d:7.2f}ms | {ev_d:10.0f} | {ev_ks:9.1f}k | {status}", flush=True)
        return

    plain_t0_score = None
    if not args.no_plain:
        for lbl, pt in (("plain_T0", 0.0), ("plain_T1", 1.0)):
            print(f"Running {lbl}...", flush=True)
            res = run_paired_match(
                runner, None, opp_player, args.tables, teams, shares, device,
                games=args.games, seed=args.seed, threads=threads, max_turns=args.max_turns,
                plain_temp=pt, opp_temp=args.opp_temp, log_every=0, log_secs=0.0,
            )
            if lbl == "plain_T0":
                plain_t0_score = res["score"]
            _record(lbl, res, None)

    for vname in variant_names:
        scfg = osrch.make_variant_config(vname, worlds=args.worlds, budget=args.budget, depth=args.depth)
        scfg.eval_batch = args.eval_batch
        scfg.max_rollouts = args.max_rollouts
        if args.belief:
            scfg.use_belief = True
        if args.clip_k is not None:
            scfg.clip_k = args.clip_k
        if args.sample_temp is not None:
            scfg.sample_temp = args.sample_temp
        bel_tag = f" belief(A={scfg.own_types}xB={scfg.worlds})" if scfg.use_belief else f" {scfg.worlds}w"
        print(f"\nRunning {vname} ({bel_tag.strip()}, B={scfg.budget}, R={scfg.rounds}, D={scfg.depth})...", flush=True)
        res = run_paired_match(
            runner, scfg, opp_player, args.tables, teams, shares, device,
            games=args.games, seed=args.seed, threads=threads, max_turns=args.max_turns,
            opp_temp=args.opp_temp, log_every=args.log_every, log_secs=args.log_secs,
            belief_model=belief_model, leaf_runner=leaf_runner,
        )
        _record(vname, res, asdict(scfg))

    # Ranked final summary table
    print("\n" + "=" * 98)
    print(f"{'Variant':24s} | {'Winrate vs Opp':15s} | {'Delta vs T=0':12s} | {'W-L-T':13s} | {'ms/dec':7s} | {'1v1':5s} | {'Time':7s}")
    print("-" * 98)
    for lbl, r in sorted(results, key=lambda kv: kv[1]["score"], reverse=True):
        delta = f"{100*(r['score'] - plain_t0_score):+5.1f}%" if plain_t0_score is not None else "   n/a"
        wlt = f"{r['wins']}-{r['losses']}-{r['ties']}"
        print(
            f"{lbl:24s} | {100*r['score']:5.1f}% ± {100*r['se']:4.1f}% | {delta:12s} | {wlt:13s} | "
            f"{r['ms_per_dec']:6.2f}ms | {r['solved_1v1']:5d} | {r['seconds']:6.1f}s"
        )
    print("=" * 98)


if __name__ == "__main__":
    main()
