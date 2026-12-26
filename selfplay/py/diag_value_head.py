"""Value-head diagnostic: true MC outcome BCE, calibration (ECE), zero-sum consistency |V_me + V_opp|,
and off-policy counterfactual leaf error across v4 / v13p / v11 / OakNano-1M.

Runs two benchmarks on the same GPU in ~20 seconds:
  1. On-Policy MC Trajectory Eval : 200 paired Gen 1 OU games played by a reference policy (T=1.0).
     Tracks true recurrent hidden states `h_t` for `hist_gru_d > 0` models (v4) so recurrent models are
     evaluated cleanly without h=0 handicap.
  2. Off-Policy Counterfactual Leaf Eval : From midgame states (turn 8..45), takes 1 off-policy random
     legal move (simulating counterfactual search-tree branches) and plays the rest of the game to
     completion to measure true MC outcome BCE & zero-sum error specifically on off-policy leaves!

Usage (on Vast):
    python selfplay/py/diag_value_head.py
    python selfplay/py/diag_value_head.py --games 400 --ckpt v4_swa=/root/work/v13_oak_v4_midgame/rl/swa.pt
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import evaluate as ev  # noqa: E402
import pkrl  # noqa: E402
from cpus import available_cpus  # noqa: E402


DEFAULT_CKPTS: tuple[tuple[str, str], ...] = (
    ("v4_latest", "/root/work/v13_oak_v4_midgame/rl/latest.pt"),
    ("v4_2600",   "/root/work/v13_oak_v4_midgame/rl/ema_2600.pt"),
    ("v4_swa",    "/root/work/v13_oak_v4_midgame/rl/swa.pt"),
    ("v13p_swa",  "/root/work/v13_pure_oak/rl/swa.pt"),
    ("v11_swa",   "/root/work/v11/rl/swa.pt"),
    ("nano_150",  "/root/work/oak_nano_1m/rl/ema_150.pt"),
    ("nano_swa",  "/root/work/oak_nano_1m/rl/swa.pt"),
)


def _eval_batch_vals(model, ids, floats, legal, dev, amp, h_in=None, return_h=False):
    with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
        i_d = ids.to(dev, non_blocking=True)
        f_d = floats.to(dev, non_blocking=True)
        f_d = f_d.bfloat16() if amp else f_d.float()
        l_d = legal.to(dev, non_blocking=True)
        if return_h:
            _, v, h_new = model(i_d, f_d, l_d, h_in=h_in, seq_len=1, return_h=True)
            return torch.softmax(v.float(), dim=-1).cpu().numpy(), h_new
        if getattr(model.cfg, "arch", "") in ("oak_rby5", "oak_nano", "oak_perceiver") and int(getattr(model.cfg, "hist_gru_d", 0)) == 0:
            v = model(i_d, f_d, l_d, value_only=True)
        else:
            _, v = model(i_d, f_d, l_d)
        return torch.softmax(v.float(), dim=-1).cpu().numpy(), None


def _compute_metrics(p: np.ndarray, z: np.ndarray, tt: np.ndarray, sy: np.ndarray) -> dict[str, float]:
    p = np.clip(p, 1e-6, 1.0 - 1e-6)
    bce = -(z * np.log(p) + (1.0 - z) * np.log(1.0 - p))
    bins = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    for a, b in zip(bins[:-1], bins[1:]):
        m = (p >= a) & (p < b) if b < 1.0 else (p >= a) & (p <= b)
        if m.any():
            ece += float(abs(p[m].mean() - z[m].mean()) * m.mean())

    def _m(mask):
        return float(bce[mask].mean()) if mask.any() else float("nan")

    return {
        "n": int(len(p)),
        "bce": float(bce.mean()),
        "early": _m(tt < 10),
        "mid": _m((tt >= 10) & (tt < 40)),
        "late": _m(tt >= 40),
        "brier": float(((p - z) ** 2).mean()),
        "ece": float(ece),
        "sym": float(sy.mean()),
        "sym_p90": float(np.percentile(sy, 90)),
    }


@torch.no_grad()
def collect_episodes(
    ref_model,
    *,
    games: int,
    seed: int,
    tables: str,
    team_dirs: tuple[str, ...],
    shares: tuple[float, ...],
    threads: int,
    max_turns: int,
    device: torch.device,
    amp: bool,
    perturb_turn: int = -1,
) -> tuple[list[dict], np.ndarray]:
    """Play `games` complete games with `ref_model (T=1.0)`.

    When `perturb_turn >= 0`, forces 1 uniformly random legal counterfactual move by P1 on turn `perturb_turn`
    (for games still alive & unforced then) so we directly measure off-policy search-leaf value accuracy!
    """
    env = pkrl.Env(games, min(threads, 32), seed, tables, team_dirs, shares=shares, max_turns=max_turns)
    env.set_paired(True)
    env.set_skip_events(True)
    gen = torch.Generator(device=device).manual_seed(seed + 17)
    cpu_gen = torch.Generator().manual_seed(seed + 91)

    steps: list[dict] = []
    outcomes = np.zeros(games, dtype=np.float32)
    done = torch.zeros(games, dtype=torch.bool)
    perturbed = np.zeros(games, dtype=bool)
    ref_hist_d = int(getattr(ref_model.cfg, "hist_gru_d", 0))
    h_ref = torch.zeros((2 * games, ref_hist_d), device=device) if ref_hist_d > 0 else None

    try:
        obs = env.reset()
        for t in range(max_turns + 4):
            if bool(done.all()):
                break
            valid = obs["valid"].bool()
            forced = obs["forced"].bool()
            first = obs["first"].bool()
            active_rows = valid & (~done.repeat_interleave(2))
            idx = torch.nonzero(active_rows, as_tuple=False).squeeze(1)

            # Record full step snapshot (both sides) so recurrent models can step cleanly through every turn
            steps.append({
                "turn": t,
                "ids": obs["ids"].clone(),
                "floats": obs["floats"].clone(),
                "legal": obs["legal"].clone(),
                "valid": valid.clone(),
                "first": first.clone(),
                "alive_g": (~done).numpy().copy(),
                "is_pert": (t == perturb_turn + 1),
            })

            act = torch.zeros(2 * games, dtype=torch.uint8)
            if idx.numel() > 0:
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                    i_d = obs["ids"][idx].to(device, non_blocking=True)
                    f_d = obs["floats"][idx].to(device, non_blocking=True)
                    f_d = f_d.bfloat16() if amp else f_d.float()
                    l_d = obs["legal"][idx].to(device, non_blocking=True)
                    if h_ref is not None:
                        h_in = torch.where(first[idx].to(device)[:, None], torch.zeros_like(h_ref[idx]), h_ref[idx])
                        lg, _, h_new = ref_model(i_d, f_d, l_d, h_in=h_in, seq_len=1, return_h=True)
                        h_ref[idx] = h_new.float()
                    else:
                        lg, _ = ref_model(i_d, f_d, l_d, policy_only=True)
                pr = torch.softmax(lg.float(), dim=-1).clamp_min(1e-12)
                picks = torch.multinomial(pr, 1, generator=gen).squeeze(-1).to(torch.uint8).cpu()
                act[idx] = picks

            # Optional off-policy counterfactual move on P1 at `perturb_turn`
            if perturb_turn >= 0 and t == perturb_turn:
                p1_rows = torch.arange(0, 2 * games, 2)
                cand_p1 = valid[p1_rows] & (~forced[p1_rows]) & (~done)
                if bool(cand_p1.any()):
                    g_p = torch.nonzero(cand_p1, as_tuple=False).squeeze(1)
                    leg_p = obs["legal"][2 * g_p].float()
                    # Uniform random legal counterfactual action (distinct from argmax when possible!)
                    rand_a = torch.multinomial(leg_p.clamp_min(0.0), 1, generator=cpu_gen).squeeze(-1).to(torch.uint8)
                    act[2 * g_p] = rand_a
                    perturbed[g_p.numpy()] = True

            obs = env.step(act)
            ended = obs["ended"].bool() & (~done)
            if bool(ended.any()):
                e_np = ended.numpy()
                outcomes[e_np] = obs["outcome"].numpy()[e_np].astype(np.float32)
                done |= ended
    finally:
        env.close()

    if perturb_turn >= 0:
        # Keep only games that actually received the off-policy perturbation and finished decisively
        outcomes = np.where(perturbed, outcomes, 0.0)
    return steps, outcomes


def evaluate_model_on_episodes(
    model,
    steps: list[dict],
    outcomes: np.ndarray,
    device: torch.device,
    amp: bool,
    *,
    only_perturbed: bool = False,
    stride: int = 2,
) -> dict[str, float]:
    games = len(outcomes)
    hist_d = int(getattr(model.cfg, "hist_gru_d", 0))
    h_buf = torch.zeros((2 * games, hist_d), device=device) if hist_d > 0 else None
    decisive_g = np.abs(outcomes) > 0.5

    ps, zs, ts, syms = [], [], [], []
    for st in steps:
        t = st["turn"]
        valid = st["valid"]
        first = st["first"]
        if h_buf is not None:
            # Must step recurrent hidden state on every valid turn to avoid h=0 bias!
            idx = torch.nonzero(valid & torch.from_numpy(st["alive_g"]).repeat_interleave(2), as_tuple=False).squeeze(1)
            if idx.numel() == 0:
                continue
            h_in = torch.where(first[idx].to(device)[:, None], torch.zeros_like(h_buf[idx]), h_buf[idx])
            pr_idx, h_new = _eval_batch_vals(
                model, st["ids"][idx], st["floats"][idx], st["legal"][idx],
                device, amp, h_in=h_in, return_h=True,
            )
            h_buf[idx] = h_new.float()

            want_this_step = st["is_pert"] if only_perturbed else (t % stride == 0)
            if not want_this_step:
                continue
            # Map back to full [2*games, 3]
            pr_full = np.full((2 * games, 3), np.nan, dtype=np.float32)
            pr_full[idx.numpy()] = pr_idx
            both_g = st["alive_g"] & decisive_g & valid[0::2].numpy() & valid[1::2].numpy()
            if not np.any(both_g):
                continue
            g_sel = np.flatnonzero(both_g)
            p0 = pr_full[2 * g_sel]
            p1 = pr_full[2 * g_sel + 1]
        else:
            want_this_step = st["is_pert"] if only_perturbed else (t % stride == 0)
            if not want_this_step:
                continue
            both_g = st["alive_g"] & decisive_g & valid[0::2].numpy() & valid[1::2].numpy()
            if not np.any(both_g):
                continue
            g_sel = np.flatnonzero(both_g)
            r0 = torch.from_numpy(2 * g_sel)
            r1 = torch.from_numpy(2 * g_sel + 1)
            p0, _ = _eval_batch_vals(model, st["ids"][r0], st["floats"][r0], st["legal"][r0], device, amp)
            p1, _ = _eval_batch_vals(model, st["ids"][r1], st["floats"][r1], st["legal"][r1], device, amp)

        z = (outcomes[g_sel] > 0.0).astype(np.float64)
        pw0 = p0[:, 0] + 0.5 * p0[:, 2]
        vm = p0[:, 0] - p0[:, 1]
        vo = p1[:, 0] - p1[:, 1]
        ps.append(pw0)
        zs.append(z)
        ts.append(np.full_like(z, float(t)))
        syms.append(np.abs(vm + vo))

    if not ps:
        return {"n": 0, "bce": float("nan"), "early": float("nan"), "mid": float("nan"), "late": float("nan"),
                "brier": float("nan"), "ece": float("nan"), "sym": float("nan"), "sym_p90": float("nan")}
    return _compute_metrics(np.concatenate(ps), np.concatenate(zs), np.concatenate(ts), np.concatenate(syms))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", action="append", default=[], help="Model spec `name=path` (repeatable; defaults to auto-detected v4/v13p/v11/nano)")
    ap.add_argument("--ref", default="/root/work/v13_pure_oak/rl/swa.pt", help="Reference rollout policy for generating trajectories")
    ap.add_argument("--games", type=int, default=200, help="Paired games for on-policy & off-policy MC eval")
    ap.add_argument("--perturb-turns", default="12,24,36", help="Comma-separated midgame turns for off-policy counterfactual leaf eval")
    ap.add_argument("--tables", default="selfplay/data/tables")
    ap.add_argument("--teams-a", default="selfplay/teams/superpool/gen1ou")
    ap.add_argument("--teams-b", default="selfplay/data/teams/hl_05_26/gen1ou")
    ap.add_argument("--max-turns", type=int, default=250)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--device", default="")
    args = ap.parse_args(argv)

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    amp = device.type == "cuda"
    threads = args.threads if args.threads > 0 else available_cpus()

    team_dirs = tuple(d for d in (args.teams_a, args.teams_b) if Path(d).is_dir())
    shares = tuple(1.0 / len(team_dirs) for _ in team_dirs)

    models_list: list[tuple[str, str]] = []
    if args.ckpt:
        for spec in args.ckpt:
            if "=" in spec:
                n, p = spec.split("=", 1)
            else:
                n, p = Path(spec).stem, spec
            if not Path(p).is_file():
                raise FileNotFoundError(f"Checkpoint not found: {p}")
            models_list.append((n, p))
    else:
        for n, p in DEFAULT_CKPTS:
            if Path(p).is_file():
                models_list.append((n, p))
    if not models_list:
        raise RuntimeError("No checkpoints found! Pass --ckpt name=path")

    ref_path = args.ref if Path(args.ref).is_file() else models_list[0][1]
    t0 = time.perf_counter()
    print(f"Loading reference rollout policy: {ref_path} on {device}...", flush=True)
    ref_model = ev.load_selfplay(ref_path, device).eval()

    print(f"Collecting {args.games} on-policy paired games (T=1.0)...", flush=True)
    on_steps, on_out = collect_episodes(
        ref_model, games=args.games, seed=args.seed, tables=args.tables,
        team_dirs=team_dirs, shares=shares, threads=threads, max_turns=args.max_turns,
        device=device, amp=amp, perturb_turn=-1,
    )

    pturns = [int(x) for x in args.perturb_turns.split(",") if x.strip()]
    off_bundles = []
    for k, pt in enumerate(pturns):
        print(f"Collecting {args.games} off-policy counterfactual games (random move at turn {pt})...", flush=True)
        off_bundles.append(
            collect_episodes(
                ref_model, games=args.games, seed=args.seed + 1000 * (k + 1), tables=args.tables,
                team_dirs=team_dirs, shares=shares, threads=threads, max_turns=args.max_turns,
                device=device, amp=amp, perturb_turn=pt,
            )
        )
    del ref_model

    print("\n" + "=" * 96)
    print(f"1. ON-POLICY TRUE MC OUTCOME VALUE DIAGNOSTIC ({args.games} paired games, random=0.6931)")
    print(f"{'Model':12s} | {'MC BCE':7s} | {'Early':7s} | {'Mid':7s} | {'Late':7s} | {'Brier':6s} | {'ECE':6s} | {'|Vm+Vo|':7s} | {'p90|V+|':7s}")
    print("-" * 96)

    off_rows: list[tuple[str, dict[str, float]]] = []
    for name, path in models_list:
        m = ev.load_selfplay(path, device).eval()
        r_on = evaluate_model_on_episodes(m, on_steps, on_out, device, amp, only_perturbed=False, stride=2)
        print(
            f"{name:12s} | {r_on['bce']:7.4f} | {r_on['early']:7.4f} | {r_on['mid']:7.4f} | {r_on['late']:7.4f} | "
            f"{r_on['brier']:6.4f} | {r_on['ece']:6.4f} | {r_on['sym']:7.4f} | {r_on['sym_p90']:7.4f}",
            flush=True,
        )

        # Evaluate on all off-policy counterfactual leaf turns
        p_all, z_all, t_all, s_all = [], [], [], []
        for off_steps, off_out in off_bundles:
            # Reuse evaluate_model_on_episodes helper via raw collection
            r_sub = evaluate_model_on_episodes(m, off_steps, off_out, device, amp, only_perturbed=True)
            if r_sub["n"] > 0:
                p_all.append(r_sub)
        # Aggregate weighted by sample count n
        tot_n = sum(x["n"] for x in p_all)
        if tot_n > 0:
            agg = {
                "n": tot_n,
                "bce": sum(x["bce"] * x["n"] for x in p_all) / tot_n,
                "brier": sum(x["brier"] * x["n"] for x in p_all) / tot_n,
                "ece": sum(x["ece"] * x["n"] for x in p_all) / tot_n,
                "sym": sum(x["sym"] * x["n"] for x in p_all) / tot_n,
                "sym_p90": max(x["sym_p90"] for x in p_all),
            }
            off_rows.append((name, agg))
        del m

    print("\n" + "=" * 96)
    print(f"2. OFF-POLICY COUNTERFACTUAL SEARCH-LEAF DIAGNOSTIC (random legal move at turns {pturns})")
    print(f"{'Model':12s} | {'N_leaf':6s} | {'Leaf BCE':8s} | {'Brier':6s} | {'ECE':6s} | {'|Vm+Vo|':7s} | {'p90|V+|':7s}")
    print("-" * 96)
    for name, r in off_rows:
        print(
            f"{name:12s} | {r['n']:6d} | {r['bce']:8.4f} | {r['brier']:6.4f} | "
            f"{r['ece']:6.4f} | {r['sym']:7.4f} | {r['sym_p90']:7.4f}",
            flush=True,
        )
    print("=" * 96)
    print(f"Done in {time.perf_counter() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
