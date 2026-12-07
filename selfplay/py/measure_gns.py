"""Measure empirical Gradient Noise Scale / critical batch size (McCandlish et al. 2018).

Runs real StatelessCollectorV65 self-play rollouts from a LoxiasModel checkpoint and
prints G(B) = E[||g_B||^2] across batch sizes (2k -> 4k -> 8k -> 16k -> 32k -> ...),
along with the unbiased critical batch size B_crit = S / |G|^2 for total, policy, and value.

Usage:
    python selfplay/py/measure_gns.py /root/work/v8/rl/latest.pt
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from cpus import available_cpus  # noqa: E402
from distill_v65 import parse_team_mix  # noqa: E402
from loxias_model import LoxiasConfig, LoxiasModel  # noqa: E402
from model import katago_targets  # noqa: E402
from train_selfplay import NEG, cap_and_filter, make_envs, targets  # noqa: E402
from train_v65 import StatelessCollectorV65, _act_forward, _act_forward_feat, flat_ppo_step_v65  # noqa: E402


def _gns_pair(b1: float, g1: float, b2: float, g2: float) -> tuple[float, float, float]:
    """Unbiased McCandlish et al. estimators: (|G|^2, S, B_crit = S / |G|^2)."""
    g_true_sq = (b2 * g2 - b1 * g1) / (b2 - b1)
    s_scale = (g1 - g2) / (1.0 / b1 - 1.0 / b2)
    b_crit = s_scale / g_true_sq if g_true_sq > 0 else float("inf")
    return g_true_sq, s_scale, b_crit


def _flat_grad(params: list[torch.nn.Parameter]) -> torch.Tensor:
    parts = [
        torch.zeros(p.numel(), dtype=torch.float32, device=p.device)
        if p.grad is None else p.grad.detach().reshape(-1).float()
        for p in params
    ]
    return torch.cat(parts)


def measure_mode(
    mode: str,
    model: LoxiasModel,
    mmd_model: LoxiasModel | None,
    step_fn,
    ref_fn,
    batches: list[dict[str, torch.Tensor]],
    *,
    b_small: int,
    amp: bool,
    clip: float,
    mmd_kl: float,
    value_weight: float,
    oppact_weight: float,
    katago_weight: float,
    belief_weight: float,
    seed: int,
) -> dict:
    """Measure G(B) across dyadic batch sizes B = b_small * 2^j and critical batch size."""
    if mode == "total":
        pw, vw, ow, kw, bw, rw = 1.0, value_weight, oppact_weight, katago_weight, belief_weight, mmd_kl
    elif mode == "policy":
        pw, vw, ow, kw, bw, rw = 1.0, 0.0, 0.0, 0.0, 0.0, mmd_kl
    elif mode == "value":
        pw, vw, ow, kw, bw, rw = 0.0, value_weight, 0.0, 0.0, 0.0, 0.0
    else:
        raise ValueError(f"unknown mode: {mode!r}")

    device = next(model.parameters()).device
    params = [p for p in model.parameters() if p.requires_grad]
    n_params = sum(p.numel() for p in params)
    model.train()

    t_pol_w = torch.tensor(1.0 if pw > 0 else 0.0, dtype=torch.float32, device=device)
    t_magnet = torch.zeros((), dtype=torch.float32, device=device)
    t_ref_kl = torch.tensor(rw if (rw > 0 and mmd_model is not None) else 0.0, dtype=torch.float32, device=device)
    t_bel_mix = torch.zeros((), dtype=torch.float32, device=device)

    # Dyadic chunk accumulators: level j aggregates 2^j microbatches (= b_small * 2^j decisions)
    levels = (1, 2, 4, 8, 16, 32, 64)
    buf = {m: torch.zeros(n_params, dtype=torch.float32, device=device) for m in levels if m > 1}
    sum_sq = {m: 0.0 for m in levels}
    cnt = {m: 0 for m in levels}
    g_all = torch.zeros(n_params, dtype=torch.float64, device=device)
    n_micro_total = 0
    keep_sum = 0.0

    gen = torch.Generator(device=device).manual_seed(seed)
    for b in batches:
        n_dec = int(b["ids"].shape[0])
        k_max = n_dec // b_small
        if k_max < 2:
            continue
        perm = torch.randperm(n_dec, generator=gen, device=device)
        keep_sum += float(b["keep"][perm[: k_max * b_small]].float().mean())
        for k in range(k_max):
            ix = perm[k * b_small : (k + 1) * b_small]
            model.zero_grad(set_to_none=True)
            if rw > 0 and mmd_model is not None:
                with torch.no_grad():
                    rl, _ = ref_fn(mmd_model, b["ids"][ix], b["floats"][ix].float(), b["legal"][ix], amp)
                    ref_lp = torch.log_softmax(rl.float().masked_fill(b["legal"][ix] == 0, NEG), -1).clamp_min(NEG)
            else:
                ref_lp = b["logp"][ix].float()

            loss, *_ = step_fn(
                model, b["ids"][ix], b["floats"][ix], b["legal"][ix], b["action"][ix],
                b["logp"][ix], b["logp"][ix], b["adv"][ix], b["tgt_v"][ix], b["keep"][ix],
                b["oppact"][ix], b["priv_ids"][ix], b["priv_floats"][ix], ref_lp,
                b["kt_own"][ix], b["kt_own_m"][ix], b["kt_opp"][ix], b["kt_opp_m"][ix],
                b["kt_margin"][ix], b["kt_ok"][ix],
                amp, False, clip, 0.0, t_magnet, t_pol_w, vw, False, ow, kw, bw, t_ref_kl, t_bel_mix,
            )
            loss.backward()
            gk = _flat_grad(params)
            sum_sq[1] += float(gk.double().dot(gk.double()))
            cnt[1] += 1
            g_all += gk.double()
            n_micro_total += 1
            for m in levels:
                if m == 1:
                    continue
                buf[m] += gk
                if n_micro_total % m == 0:
                    gm = (buf[m] / m).double()
                    sum_sq[m] += float(gm.dot(gm))
                    cnt[m] += 1
                    buf[m].zero_()

    if n_micro_total < 2:
        raise SystemExit(f"need >= 2 microbatches of size {b_small}, got {n_micro_total}")

    ladder = [(m * b_small, sum_sq[m] / cnt[m], cnt[m]) for m in levels if cnt[m] >= 2]
    b_big = n_micro_total * b_small
    g_big = float((g_all / n_micro_total).pow(2).sum())
    if b_big > ladder[-1][0]:
        ladder.append((b_big, g_big, 1))
    keep_frac = keep_sum / max(len(batches), 1)
    b1, g1, _ = ladder[0]
    b2, g2, _ = ladder[-1]
    g2_est, s_est, b_crit = _gns_pair(b1, g1, b2, g2)
    b_crit_mid = None
    for bm, gm, cm in ladder:
        if bm >= 8 * b_small and bm < b2 and cm >= 2:
            _, _, b_crit_mid = _gns_pair(bm, gm, b2, g2)
            break
    return {
        "mode": mode, "ladder": ladder, "keep_frac": keep_frac,
        "g2": g2_est, "s": s_est, "b_crit": b_crit, "b_crit_mid": b_crit_mid,
    }


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpt", help="LoxiasModel checkpoint (latest.pt, ema_*.pt, perturbed.pt)")
    ap.add_argument("--tables", default=str(root / "selfplay" / "data" / "tables"))
    ap.add_argument("--teams-a", default=str(root / "selfplay" / "teams" / "superpool" / "gen1ou"))
    ap.add_argument("--teams-b", default=str(root / "selfplay" / "data" / "teams" / "hl_05_26" / "gen1ou"))
    ap.add_argument("--teams-c", default=str(root / "selfplay" / "teams" / "strong_teams2" / "gen1ou"))
    ap.add_argument("--shares", default="1,1,1")
    ap.add_argument("--games", type=int, default=4096)
    ap.add_argument("--turns", type=int, default=32)
    ap.add_argument("--rollouts", type=int, default=2, help="number of independent collector rollouts")
    ap.add_argument("--micro-bs", type=int, default=2048, help="smallest microbatch B_small")
    ap.add_argument("--modes", default="total,policy,value", help="comma-separated loss modes")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--lanes", type=int, default=2)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--mmd-kl", type=float, default=0.02)
    ap.add_argument("--value-weight", type=float, default=2.0)
    ap.add_argument("--oppact-weight", type=float, default=0.10)
    ap.add_argument("--katago-weight", type=float, default=0.12)
    ap.add_argument("--belief-weight", type=float, default=0.08)
    ap.add_argument("--filter-quantile", type=float, default=0.25)
    ap.add_argument("--adv-cap-quantile", type=float, default=0.95)
    ap.add_argument("--adv-target-rms", type=float, default=0.15)
    ap.add_argument("--scenario-frac", type=float, default=0.15)
    ap.add_argument("--eg-rescore", type=int, default=10000)
    ap.add_argument("--ovo-per-step", type=int, default=32)
    ap.add_argument("--resign-thresh", type=float, default=0.03)
    ap.add_argument("--resign-streak", type=int, default=2)
    ap.add_argument("--resign-cal-frac", type=float, default=0.10)
    ap.add_argument("--resign-min-turn", type=int, default=6)
    ap.add_argument("--compile", choices=("off", "auto", "on"), default="off")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    amp = device.type == "cuda"
    threads = args.threads or available_cpus()
    torch.manual_seed(args.seed)

    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = LoxiasConfig(**ck["cfg"])
    model = LoxiasModel(cfg).to(device)
    model.value_trunk_scale = 0.5
    model.load_state_dict(ck["model"], strict=False)

    mmd_model = None
    if args.mmd_kl > 0:
        mmd_model = LoxiasModel(cfg).to(device).eval().requires_grad_(False)
        mmd_model.load_state_dict(ck.get("ema") or ck["model"], strict=False)

    use_compile = args.compile == "on" or (args.compile == "auto" and device.type == "cuda")
    step_fn = torch.compile(flat_ppo_step_v65, dynamic=False) if use_compile else flat_ppo_step_v65
    act_fn = torch.compile(_act_forward, dynamic=False) if use_compile else _act_forward
    act_feat_fn = torch.compile(_act_forward_feat, dynamic=False) if use_compile else _act_forward_feat
    ref_fn = torch.compile(_act_forward, dynamic=False) if use_compile else _act_forward

    team_dirs, team_shares = parse_team_mix(args.teams_a, args.teams_b, args.teams_c, args.shares)
    envs = make_envs(args.games, threads, args.seed, args.tables, team_dirs,
                     lanes=args.lanes, shares=team_shares, max_turns=1000, scenario_frac=args.scenario_frac)
    collector = StatelessCollectorV65(
        envs, device, args.turns, cfg, act_fn=act_fn, act_feat_fn=act_feat_fn,
        collect_priv=(cfg.belief_heads or cfg.belief_input), use_critic=False, double_buffer=False,
        eg_rescore=args.eg_rescore, ovo_per_step=args.ovo_per_step,
        resign_thresh=args.resign_thresh, resign_streak=args.resign_streak,
        resign_cal_frac=args.resign_cal_frac, resign_min_turn=args.resign_min_turn, seed=args.seed,
    )

    gen = torch.Generator(device=device).manual_seed(args.seed + 11)
    batches: list[dict[str, torch.Tensor]] = []
    for _ in range(args.rollouts):
        b = collector.run(model, amp, gen)
        adv_v, tgt_v = targets(b, collector.boot, 0.95, 0.98, probs_key="probs")
        eg_mask = b["eg_ok"] & b["valid"]
        if int(eg_mask.sum()) > 0:
            ev = b["eg_val"][eg_mask].float().clamp(0.0, 1.0)
            tgt_v = tgt_v.clone()
            tgt_v[eg_mask] = torch.stack([ev, 1.0 - ev, torch.zeros_like(ev)], dim=-1)
        adv, keep, *_ = cap_and_filter(
            adv_v, b["valid"] & ~b["forced"], args.adv_cap_quantile, args.filter_quantile, 0.0,
            "rms", adv_norm="batch", adv_z_clip=4.0, adv_target_rms=args.adv_target_rms,
        )
        kt = katago_targets(b["ids"], b["floats"], b["valid"], b["first"], b["ended"], b["outcome"],
                            resigned=b["resigned"]) if (args.katago_weight > 0 and cfg.katago_heads) else None
        v = b["valid"]
        n_dec = int(v.sum())
        z = torch.zeros(n_dec, device=device)
        batches.append({
            "ids": b["ids"][v].clone(), "floats": b["floats"][v].clone(),
            "legal": b["legal"][v].clone(), "action": b["action"][v].clone(),
            "logp": b["logp"][v].clone(), "adv": adv[v].clone(), "tgt_v": tgt_v[v].clone(),
            "keep": keep[v].clone(), "oppact": b["oppact"][v].clone(),
            "priv_ids": b["priv_ids"][v].clone() if collector.collect_priv else torch.zeros(n_dec, 36, dtype=torch.int16, device=device),
            "priv_floats": b["priv_floats"][v].clone() if collector.collect_priv else torch.zeros(n_dec, 18, dtype=torch.float16, device=device),
            "kt_own": kt["kt_own"][v].clone() if kt is not None else z,
            "kt_own_m": kt["kt_own_m"][v].clone() if kt is not None else z,
            "kt_opp": kt["kt_opp"][v].clone() if kt is not None else z,
            "kt_opp_m": kt["kt_opp_m"][v].clone() if kt is not None else z,
            "kt_margin": kt["kt_margin"][v].clone() if kt is not None else z,
            "kt_ok": kt["kt_ok"][v].clone() if kt is not None else z,
        })

    tot_dec = sum(int(x["ids"].shape[0]) for x in batches)
    print(f"GNS from {args.ckpt}: {tot_dec:,} decisions across {len(batches)} rollout(s) (B_small={args.micro_bs:,})")
    for m in [x.strip() for x in args.modes.split(",") if x.strip()]:
        res = measure_mode(
            m, model, mmd_model, step_fn, ref_fn, batches,
            b_small=args.micro_bs, amp=amp, clip=args.clip, mmd_kl=args.mmd_kl,
            value_weight=args.value_weight, oppact_weight=args.oppact_weight,
            katago_weight=args.katago_weight, belief_weight=args.belief_weight, seed=args.seed + 23,
        )
        bc = res["b_crit"]
        mid_s = f" | B_crit(mid)={res['b_crit_mid']:,.0f}" if res["b_crit_mid"] else ""
        print(f"  [{m:6s}] |G|^2={res['g2']:.3e} | S={res['s']:.3e} | B_crit={bc:,.0f} dec ({bc * res['keep_frac']:,.0f} kept){mid_s}")
        lad = "  ".join(f"{bs // 1000 if bs >= 2000 else bs}{'k' if bs >= 2000 else ''}:{g:.3f}" for bs, g, _ in res["ladder"])
        print(f"           E[||g_B||^2]: {lad}")
        if 0 < bc < float("inf"):
            eff = "  ".join(f"{bs // 1000}k:{100 * bc / (bc + bs):.0f}%" for bs in (4096, 8192, 16384, 32768, 65536, 131072))
            print(f"           step eff (B_crit/(B_crit+B)): {eff}")


if __name__ == "__main__":
    main()
