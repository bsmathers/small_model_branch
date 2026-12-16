"""Evaluate a stateless LoxiasModel checkpoint + ExIt search directly against any opponent (e.g. base/v2 soup).

Examples:
    python selfplay/py/eval_exit_search.py \
        --ckpt /content/drive/MyDrive/metamon_exit/v1_ema5500_qre/exit/ema_500.pt \
        --opponent base=sp:selfplay/models/soup_second_half.pt \
        --games 400 --preset pdeep_qre --depth 3 --also-plain
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import evaluate as evalmod  # noqa: E402
import exit_search as es  # noqa: E402
import pkrl  # noqa: E402
from cpus import available_cpus  # noqa: E402
from distill_v65 import parse_team_mix  # noqa: E402


def build_search_cfg(args: argparse.Namespace) -> es.ExItSearchConfig:
    common = dict(
        mode="pdeep",
        worlds=args.worlds,
        k_own=args.k_own,
        k_opp=args.k_opp,
        mass_own=0.98,
        mass_opp=0.98,
        two_sided=False,
        whole_teams=True,
        skip_prior=args.skip_prior,
        opp_temp=args.search_opp_temp,
        pdeep_depth=args.depth,
        pdeep_s1=1,
        pdeep_s2=1,
        pdeep_lazy_s_fine=3,
        pdeep_lazy_delta=0.12,
        pdeep_exp_slot=args.exp_slot,
        pdeep_keep_own=2,
        pdeep_keep_opp=3,
        pdeep_margin1=0.14,
        pdeep_margin2=0.06,
        pdeep_k2_own=2,
        pdeep_k2_opp=2,
        pdeep_k3_own=2,
        pdeep_k3_opp=2,
        pdeep_pv3_cells=2,
        pdeep_lam=0.75,
        pdeep_world_cvar=args.world_cvar,
        belief_world_w=args.belief_world_w,
        belief_oversample=args.belief_oversample,
        belief_final_layer=args.belief_final_layer,
        solve_1v1_budget=args.solve_1v1_budget,
    )
    tau_opp = args.tau if args.tau_opp is None else args.tau_opp
    if args.preset == "pdeep_qre":
        return es.ExItSearchConfig(
            **common,
            pdeep_root_solver="qre_blend",
            pdeep_inner_solver="qre_blend",
            pdeep_minimax_alpha=args.qre_alpha,
            puct_value_scale=args.value_scale,
        )
    if args.preset == "pdeep_eq":
        return es.ExItSearchConfig(
            **common,
            pdeep_root_solver="mmd_eq",
            pdeep_inner_solver="mmd_eq",
            tau=args.tau,
            tau_opp=tau_opp,
            pdeep_tau_inner=max(args.tau, 0.08),
        )
    if args.preset == "pdeep_nash":
        return es.ExItSearchConfig(
            **common,
            pdeep_root_solver="nash",
            pdeep_inner_solver="nash",
            tau=args.tau,
            tau_opp=tau_opp,
            pdeep_tau_inner=max(args.tau, 0.08),
        )
    if args.preset == "pdeep_minimax":
        return es.ExItSearchConfig(
            **common,
            pdeep_root_solver="minimax_blend",
            pdeep_inner_solver="minimax_blend",
            pdeep_minimax_alpha=args.qre_alpha,
            tau=args.tau,
            pdeep_tau_inner=max(args.tau, 0.08),
        )
    if args.preset == "pdeep_logit_qre":
        return es.ExItSearchConfig(
            **common,
            pdeep_root_solver="logit_qre",
            pdeep_inner_solver="logit_qre",
            tau=args.tau,
            tau_opp=tau_opp,
            pdeep_tau_inner=max(args.tau, 0.08),
        )
    raise ValueError(f"Unknown --preset: {args.preset!r}")


def build_robust_sweep(args: argparse.Namespace) -> list[tuple[str, es.ExItSearchConfig]]:
    """12 non-self-exploiting equilibrium / risk-averse / variance-shrunk search setups."""
    base = dict(
        mode="pdeep",
        worlds=args.worlds,
        k_own=args.k_own,
        k_opp=args.k_opp,
        mass_own=0.98,
        mass_opp=0.98,
        two_sided=False,
        whole_teams=True,
        skip_prior=args.skip_prior,
        opp_temp=0.5,
        pdeep_depth=args.depth,
        pdeep_s1=1,
        pdeep_s2=1,
        pdeep_lazy_s_fine=3,
        pdeep_lazy_delta=0.12,
        pdeep_exp_slot=False,
        pdeep_keep_own=2,
        pdeep_keep_opp=3,
        pdeep_margin1=0.14,
        pdeep_margin2=0.06,
        pdeep_k2_own=2,
        pdeep_k2_opp=2,
        pdeep_k3_own=2,
        pdeep_k3_opp=2,
        pdeep_pv3_cells=2,
        pdeep_lam=0.75,
        solve_1v1_budget=args.solve_1v1_budget,
    )
    two_sided_base = dict(base)
    two_sided_base["two_sided"] = True
    return [
        # 1-6: Core non-exploiting pdeep equilibrium / CVaR / belief / minimax variants
        (
            "qre_nash_clean",
            es.ExItSearchConfig(
                **base, pdeep_root_solver="qre_blend", pdeep_inner_solver="qre_blend",
                pdeep_minimax_alpha=1.0, puct_value_scale=40.0,
            ),
        ),
        (
            "qre_nash_cvar",
            es.ExItSearchConfig(
                **base, pdeep_root_solver="qre_blend", pdeep_inner_solver="qre_blend",
                pdeep_minimax_alpha=1.0, puct_value_scale=35.0, pdeep_world_cvar=0.30,
            ),
        ),
        (
            "qre_nash_bel",
            es.ExItSearchConfig(
                **base, pdeep_root_solver="qre_blend", pdeep_inner_solver="qre_blend",
                pdeep_minimax_alpha=1.0, puct_value_scale=40.0,
                belief_world_w=1.5, belief_oversample=3, belief_final_layer=True,
            ),
        ),
        (
            "asym_mmd_pikl",
            es.ExItSearchConfig(
                **base, pdeep_root_solver="mmd_eq", pdeep_inner_solver="mmd_eq",
                tau=0.035, tau_opp=0.008, pdeep_tau_inner=0.06,
            ),
        ),
        (
            "pdeep_nash",
            es.ExItSearchConfig(
                **base, pdeep_root_solver="nash", pdeep_inner_solver="nash",
                tau=0.035, tau_opp=0.01, pdeep_tau_inner=0.06,
            ),
        ),
        (
            "minimax_cvar",
            es.ExItSearchConfig(
                **base, pdeep_root_solver="minimax_blend", pdeep_inner_solver="minimax_blend",
                pdeep_minimax_alpha=0.60, tau=0.04, pdeep_tau_inner=0.08, pdeep_world_cvar=0.25,
            ),
        ),
        # 7-12: Orthogonal anti-exploitation families (two-sided critic, prior-free QRE, log-odds belief, MMDS-PUCT, EB-Gumbel, Ataraxos-Halve)
        (
            "two_sided_nash",
            es.ExItSearchConfig(
                **two_sided_base, pdeep_root_solver="qre_blend", pdeep_inner_solver="qre_blend",
                pdeep_minimax_alpha=1.0, puct_value_scale=40.0,
            ),
        ),
        (
            "pure_logit_qre",
            es.ExItSearchConfig(
                **base, pdeep_root_solver="logit_qre", pdeep_inner_solver="logit_qre",
                tau=0.05, tau_opp=0.02, pdeep_tau_inner=0.08,
            ),
        ),
        (
            "bel_logodds_mmd",
            es.ExItSearchConfig(
                **base, pdeep_root_solver="mmd_eq", pdeep_inner_solver="mmd_eq",
                tau=0.04, tau_opp=0.01, pdeep_tau_inner=0.06,
                belief_world_w=2.0, belief_oversample=3, belief_logodds=True, belief_final_layer=True,
            ),
        ),
        (
            "puct_kl_nash",
            es.ExItSearchConfig(
                mode="puct", worlds=args.worlds, k_own=args.k_own, k_opp=args.k_opp,
                whole_teams=True, skip_prior=args.skip_prior, opp_temp=0.5,
                puct_sims=48, puct_batch=8, puct_select="mmd",
                puct_mmd_beta=0.04, puct_mmd_alpha=0.002,
                puct_root_rule="kl_nash", puct_kl_tau=0.03, puct_kl_tau_opp=0.01,
                puct_root_equal_worlds=True, puct_root_crn=True,
                solve_1v1_budget=args.solve_1v1_budget,
            ),
        ),
        (
            "gumbel_nash_eb",
            es.ExItSearchConfig(
                mode="gumbel_eq", worlds=args.worlds, dice=1, k_own=args.k_own, k_opp=args.k_opp,
                whole_teams=True, skip_prior=args.skip_prior, opp_temp=0.5,
                gumbel_sims=16, gumbel_m=args.k_own, gumbel_opp_mode="nash",
                cont_steps=1, cont_blend=0.65, tau=0.03, tau_opp=0.01, eb_shrink=1.5,
                solve_1v1_budget=args.solve_1v1_budget,
            ),
        ),
        (
            "ata_mmd_div",
            es.ExItSearchConfig(
                mode="ataraxos", worlds=args.worlds, dice=1, k_own=args.k_own, k_opp=args.k_opp,
                whole_teams=True, skip_prior=args.skip_prior, opp_temp=0.5,
                ata_root="halve", ata_halve_m=2, ata_halve_d1=3, ata_halve_s1=2,
                ata_halve_solver="mmd_eq", ata_beta=0.035, ata_alpha=0.0,
                ata_beta_opp=0.01, ata_alpha_opp=0.0,
                roll_temp=0.5, roll_temp_hi=0.9, roll_top_p=0.90,
                ata_val_mode="td", ata_eb_shrink=1.0,
                solve_1v1_budget=args.solve_1v1_budget,
            ),
        ),
    ]


@torch.inference_mode()
def run_match(
    runner: es.ModelRunner,
    scfg: es.ExItSearchConfig | None,
    opp_player,
    tables: str,
    team_dirs: tuple[str, ...],
    team_shares: tuple[float, ...],
    device: torch.device,
    *,
    games: int,
    seed: int,
    threads: int,
    max_turns: int,
    cand_temp: float = 0.0,
    opp_temp: float = 0.0,
) -> dict:
    amp = device.type == "cuda"
    opp_stateless = bool(getattr(opp_player, "stateless", False))
    opp_needs_events = (not opp_stateless) and (not isinstance(opp_player, evalmod.PolicyValuePlayer))
    searcher = es.BatchedExItSearcher(runner, scfg, seed=seed) if scfg is not None else None
    runner.evals = 0

    env = pkrl.Env(games, min(threads, 16), seed, tables, team_dirs, shares=team_shares, max_turns=max_turns)
    env.set_skip_events(not opp_needs_events)
    obs = env.reset()
    done = torch.zeros(games, dtype=torch.bool)
    h_opp = None if opp_stateless else torch.zeros((2 * games, opp_player.d), dtype=torch.float32, device=device)

    g_idx = torch.arange(games)
    c_row = torch.where((g_idx % 2) == 0, 2 * g_idx, 2 * g_idx + 1)
    o_row = torch.where((g_idx % 2) == 0, 2 * g_idx + 1, 2 * g_idx)
    gen = torch.Generator().manual_seed(seed + 999)

    wins = losses = ties = 0
    t0 = time.time()
    for _ in range(max_turns):
        valid = obs["valid"].bool()
        first = obs["first"].bool()
        act = torch.zeros(2 * games, dtype=torch.uint8)
        c_act = c_row[valid[c_row] & (~done)]
        o_act = o_row[valid[o_row] & (~done)]

        if c_act.numel() > 0:
            lg, vv, _ = runner.forward(obs["ids"][c_act], obs["floats"][c_act], obs["legal"][c_act])
            if searcher is not None:
                if opp_needs_events:
                    env.set_skip_events(True)
                out = searcher.search(env, obs, c_act, lg, vv, None)
                if opp_needs_events:
                    env.set_skip_events(False)
                pol = out["policy"]
                if cand_temp <= 0.0:
                    act[c_act] = pol.argmax(-1).cpu().to(torch.uint8)
                else:
                    if cand_temp != 1.0:
                        leg_c = obs["legal"][c_act].bool().to(device)
                        pol = torch.softmax((pol.clamp_min(1e-12).log() / cand_temp).masked_fill(~leg_c, float("-inf")), dim=-1)
                    act[c_act] = torch.multinomial(pol.cpu().clamp_min(1e-12), 1, generator=gen).squeeze(-1).to(torch.uint8)
            else:
                leg_c = obs["legal"][c_act].bool().to(device)
                lg_m = lg.masked_fill(~leg_c, float("-inf"))
                if cand_temp <= 0.0:
                    act[c_act] = lg_m.argmax(-1).cpu().to(torch.uint8)
                else:
                    p_c = torch.softmax(lg_m / cand_temp, dim=-1).cpu().clamp_min(1e-12)
                    act[c_act] = torch.multinomial(p_c, 1, generator=gen).squeeze(-1).to(torch.uint8)

        if o_act.numel() > 0:
            ob_o = {
                "ids": obs["ids"].to(device),
                "floats": obs["floats"].to(device),
                "legal": obs["legal"].to(device),
            }
            if opp_needs_events:
                ob_o["events"] = obs["events"].to(device)
                ob_o["n_events"] = obs["n_events"].to(device)
            ho = (
                torch.zeros((o_act.numel(), opp_player.d), device=device)
                if h_opp is None
                else torch.where(first[o_act, None].to(device), torch.zeros_like(h_opp[o_act]), h_opp[o_act])
            )
            lg_o, hn_o = opp_player(ob_o, o_act.to(device), ho, amp)
            if h_opp is not None and hn_o is not None:
                h_opp[o_act] = hn_o.float()
            leg_o = obs["legal"][o_act].bool().to(device)
            lg_om = lg_o.float().masked_fill(~leg_o, float("-inf"))
            if opp_temp <= 0.0:
                act[o_act] = lg_om.argmax(-1).cpu().to(torch.uint8)
            else:
                p_o = torch.softmax(lg_om / opp_temp, dim=-1).cpu().clamp_min(1e-12)
                act[o_act] = torch.multinomial(p_o, 1, generator=gen).squeeze(-1).to(torch.uint8)

        obs = env.step(act)
        newly = obs["ended"].bool() & (~done)
        if bool(newly.any()):
            for gi in torch.nonzero(newly).reshape(-1).tolist():
                oc = int(obs["outcome"][gi])
                sc = oc if (gi % 2 == 0) else -oc
                if sc > 0:
                    wins += 1
                elif sc < 0:
                    losses += 1
                else:
                    ties += 1
            done |= newly
            if bool(done.all()):
                break

    env.close()
    cut = int((~done).sum().item())
    tot = wins + losses + ties
    score = (wins + 0.5 * ties) / max(1, tot)
    se = math.sqrt(max(score * (1.0 - score), 1e-9) / max(1, tot))
    elo = 400.0 * math.log10(max(score, 1e-4) / max(1.0 - score, 1e-4))
    ev_per_dec = round(runner.evals / max(1, searcher.stats.get("total_decisions", 1)), 1) if searcher is not None else 1.0
    return {
        "games": tot,
        "cut": cut,
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "score": score,
        "se": se,
        "elo": elo,
        "ev_per_dec": ev_per_dec,
        "seconds": time.time() - t0,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="Stateless LoxiasModel checkpoint path")
    ap.add_argument("--opponent", action="append", default=None,
                    help="Opponent as name=spec (e.g. base=sp:selfplay/models/soup_second_half.pt or self)")
    ap.add_argument("--games", type=int, default=200)
    ap.add_argument("--preset", choices=("pdeep_qre", "pdeep_eq", "pdeep_nash", "pdeep_minimax", "pdeep_logit_qre"), default="pdeep_qre")
    ap.add_argument("--sweep-robust", action="store_true",
                    help="Run plain + 12 non-self-exploiting search setups back-to-back (reusing compiled model)")
    ap.add_argument("--only", default="",
                    help="Optional comma-separated subset of --sweep-robust config names to run")
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--worlds", type=int, default=4)
    ap.add_argument("--k-own", type=int, default=4)
    ap.add_argument("--k-opp", type=int, default=4)
    ap.add_argument("--skip-prior", type=float, default=0.98)
    ap.add_argument("--search-opp-temp", type=float, default=1.0,
                    help="Temperature applied to internal opponent prior q0 inside search (<1 sharpens opponent beam)")
    ap.add_argument("--qre-alpha", type=float, default=0.40)
    ap.add_argument("--value-scale", type=float, default=50.0)
    ap.add_argument("--tau", type=float, default=0.02)
    ap.add_argument("--tau-opp", type=float, default=None,
                    help="Opponent KL anchor tau in pdeep_eq/pdeep_nash (smaller = more adversarial opponent)")
    ap.add_argument("--world-cvar", type=float, default=0.0,
                    help="Risk-averse weight on worst half of determinized worlds (e.g. 0.30)")
    ap.add_argument("--belief-world-w", type=float, default=0.0,
                    help="Belief-head log-likelihood temperature for weighting W worlds (0=uniform)")
    ap.add_argument("--belief-oversample", type=int, default=1)
    ap.add_argument("--belief-final-layer", action="store_true")
    ap.add_argument("--exp-slot", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--solve-1v1-budget", type=int, default=4000)
    ap.add_argument("--cand-temp", type=float, default=0.0)
    ap.add_argument("--opp-temp", type=float, default=0.0)
    ap.add_argument("--also-plain", action="store_true", help="Also run candidate without search on identical seed/teams")
    ap.add_argument("--max-batch", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--max-turns", type=int, default=350)
    ap.add_argument("--tables", default=str(REPO / "selfplay" / "data" / "tables"))
    ap.add_argument("--teams-a", default=str(REPO / "selfplay" / "teams" / "superpool" / "gen1ou"))
    ap.add_argument("--teams-b", default=str(REPO / "selfplay" / "data" / "teams" / "hl_05_26" / "gen1ou"))
    ap.add_argument("--teams-c", default=str(REPO / "selfplay" / "teams" / "strong_teams2" / "gen1ou"))
    ap.add_argument("--shares", default="1,1,1")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    ap.add_argument("--use-mc-value", action="store_true", help="swap value_head with v9 mc_value_head(s) for search leaf evaluation")
    ap.add_argument("--mc-lcb-c", type=float, default=0.5, help="LCB pessimism weight c in mu - c*sigma when using ensemble mc_value_heads")
    args = ap.parse_args()

    device = torch.device(args.device)
    threads = args.threads or available_cpus()
    dt = torch.bfloat16 if device.type == "cuda" else (torch.float16 if device.type == "mps" else torch.float32)

    teams_c = args.teams_c if (args.teams_c.lower() != "none" and os.path.isdir(args.teams_c)) else "none"
    shares_s = args.shares if teams_c != "none" else "1,1"
    team_dirs, team_shares = parse_team_mix(args.teams_a, args.teams_b, teams_c, shares_s)

    model = evalmod.load_selfplay(args.ckpt, device).eval().requires_grad_(False)
    if args.use_mc_value:
        mc_heads = getattr(model, "mc_value_heads", None)
        mc_priors = getattr(model, "mc_prior_heads", None)
        mc_prior_scale = float(getattr(model.cfg, "mc_prior_scale", 0.0))
        mc_single = getattr(model, "mc_value_head", None)
        if mc_heads is not None:
            class _ConservativeMCValueHead(torch.nn.Module):
                def __init__(self, heads, priors, prior_scale: float, lcb_c: float):
                    super().__init__()
                    self.heads = heads
                    self.priors = priors
                    self.prior_scale = float(prior_scale)
                    self.lcb_c = float(lcb_c)

                def forward(self, vx: torch.Tensor) -> torch.Tensor:
                    if self.priors is not None and self.prior_scale > 0.0:
                        logits = torch.stack(
                            [h(vx).float() + self.prior_scale * p(vx).float() for h, p in zip(self.heads, self.priors)],
                            dim=1,
                        )
                    else:
                        logits = torch.stack([h(vx).float() for h in self.heads], dim=1)
                    probs = torch.softmax(logits, dim=-1)  # [B, K, 3]
                    v = probs[..., 0] - probs[..., 1]  # [B, K] in [-1, 1]
                    mu = v.mean(dim=1)
                    if self.lcb_c > 0.0 and v.shape[1] > 1:
                        sig = v.std(dim=1, unbiased=False)
                        v_eff = (mu - self.lcb_c * sig).clamp(-0.999, 0.999)
                    else:
                        v_eff = mu.clamp(-0.999, 0.999)
                    pw = 0.5 * (1.0 + v_eff)
                    pl = 1.0 - pw
                    return torch.stack([pw.log(), pl.log(), torch.full_like(pw, -20.0)], dim=-1)

            model.value_head = _ConservativeMCValueHead(mc_heads, mc_priors, mc_prior_scale, args.mc_lcb_c)
        elif mc_single is not None:
            model.value_head = mc_single
        else:
            raise SystemExit("--use-mc-value requested, but checkpoint has no mc_value_head(s)")
    runner = es.ModelRunner(model, device, dtype=dt, max_batch=args.max_batch, compile_model=(device.type == "cuda"))

    raw_opps = args.opponent or [f"base=sp:{REPO / 'selfplay' / 'models' / 'soup_second_half.pt'}"]
    opps = []
    for raw in raw_opps:
        if raw == "self":
            opps.append(("self", evalmod.make_player(f"sp:{args.ckpt}", device)))
            continue
        if "=" in raw:
            name, spec = raw.split("=", 1)
        else:
            spec = raw
            name = Path(spec.split(":", 1)[-1]).stem
        if not spec.startswith(("sp:", "pv:")):
            spec = f"sp:{spec}"
        opps.append((name, evalmod.make_player(spec, device)))

    configs = build_robust_sweep(args) if args.sweep_robust else [(args.preset, build_search_cfg(args))]
    if args.only:
        want = {x.strip() for x in args.only.split(",") if x.strip()}
        configs = [(n, c) for n, c in configs if n in want]
        if not configs:
            raise SystemExit(f"--only={args.only!r} matched no configs")

    print(
        f"eval_exit_search: ckpt={args.ckpt} | mode={'sweep-robust' if args.sweep_robust else args.preset}"
        f"(d={args.depth},w={args.worlds}) | games={args.games} | cand_T={args.cand_temp:g} opp_T={args.opp_temp:g} | device={device} ({dt})",
        flush=True,
    )
    for name, opp in opps:
        if args.also_plain or args.sweep_robust:
            rp = run_match(
                runner, None, opp, args.tables, team_dirs, team_shares, device,
                games=args.games, seed=args.seed, threads=threads, max_turns=args.max_turns,
                cand_temp=args.cand_temp, opp_temp=args.opp_temp,
            )
            print(
                f"  {'plain':16s} vs {name:8s}: {100 * rp['score']:5.1f}% ± {100 * rp['se']:3.1f} "
                f"({rp['wins']}-{rp['losses']}-{rp['ties']}, cut={rp['cut']}, Elo={rp['elo']:+5.1f}, {rp['seconds']:.1f}s)",
                flush=True,
            )
        for cname, cfg_i in configs:
            rs = run_match(
                runner, cfg_i, opp, args.tables, team_dirs, team_shares, device,
                games=args.games, seed=args.seed, threads=threads, max_turns=args.max_turns,
                cand_temp=args.cand_temp, opp_temp=args.opp_temp,
            )
            print(
                f"  {cname:16s} vs {name:8s}: {100 * rs['score']:5.1f}% ± {100 * rs['se']:3.1f} "
                f"({rs['wins']}-{rs['losses']}-{rs['ties']}, cut={rs['cut']}, Elo={rs['elo']:+5.1f}, "
                f"ev/d={rs['ev_per_dec']}, {rs['seconds']:.1f}s)",
                flush=True,
            )


if __name__ == "__main__":
    main()
