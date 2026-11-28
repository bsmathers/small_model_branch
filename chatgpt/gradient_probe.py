#!/usr/bin/env python3
"""Frozen-policy gradients from independent environment collections; no training saved.

Run from any directory: python chatgpt/gradient_probe.py RUN/latest.pt --out /root/work/snr
Needs the repository's existing torch environment, built libpkrl, and team/feature data.
"""
from __future__ import annotations

import argparse
import copy
import math
import sys
import time
from pathlib import Path

from common import REPO, checkpoint_args, digest, jackknife_signal, path_options, save_json, validate_paths


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--weights", choices=["live", "ema", "both"], default="live")
    p.add_argument("--repeats", type=int, default=8, help="Independent collections PER batch size; 16+ for confirmation")
    p.add_argument("--scales", type=int, nargs="+", default=[1, 2, 4])
    p.add_argument("--base-decisions", type=int, default=None, help="Nominal decisions; default checkpoint batch×chunk×accum")
    p.add_argument("--turns", type=int, default=None, help="Default checkpoint collection length; kept constant across sizes")
    p.add_argument("--warmup-iterations", type=int, default=8)
    p.add_argument("--micro-chunks", type=int, default=64, help="Lower this on CUDA OOM; does not change statistical batch")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--seed", type=int, default=71001)
    p.add_argument("--device", default="cuda")
    p.add_argument("--base-objective-only", action="store_true", help="Explicitly omit active auxiliary/teacher/luck/critic objectives")
    path_options(p)
    args = p.parse_args()
    if args.repeats < 4 or min(args.scales) < 1 or args.micro_chunks < 1 or args.threads < 1:
        p.error("repeats >= 4, positive scales/micro-chunks/threads required")
    if args.out.exists():
        p.error("--out already exists; use a new directory (no results are overwritten)")

    import torch
    sys.path.insert(0, str(REPO / "selfplay/py"))
    import train_selfplay as ts
    from model import Config, SelfPlayModel

    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        p.error("CUDA unavailable; use the GPU machine, or --device cpu for a tiny smoke test")
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    a = checkpoint_args(ck, {k: getattr(args, k) for k in ["tables", "teams_a", "teams_b", "share_a"]})
    validate_paths(a)
    active = [k for k in ["oppact_weight", "belief_weight", "critic", "dice_k", "look_frac", "cumulant_weight",
                         "exit_frac", "luck", "frozen_opponent"] if getattr(a, k, 0)]
    if active and not args.base_objective_only:
        p.error(f"Checkpoint has active {active}. Probe currently measures base self-play PPO only. "
                "Use --base-objective-only to explicitly run that restricted diagnostic; batch_sweep preserves these flags.")
    if args.weights in ("ema", "both") and "ema" not in ck:
        p.error("Checkpoint has no separate EMA weights")
    turns = args.turns or a.turns
    nominal = args.base_decisions or a.batch_chunks * a.chunk * a.accum
    if nominal <= 0 or turns <= 0:
        p.error("Checkpoint has auto/zero batch size; specify positive --base-decisions and --turns")
    args.out.mkdir(parents=True)
    report = (args.out / "report.txt").open("w", buffering=1)

    def say(s):
        print(s, flush=True)
        report.write(s + "\n")

    state = ck.get("state", {})
    lr, magnet = ts.lr_schedule(state.get("seen", 0), a.batch_chunks * a.chunk * a.accum or nominal, a.start_iteration)
    lr *= a.lr_scale * state.get("lr_mult", 1.0)
    if getattr(a, "lr_cooldown", 0):
        lr *= max(getattr(a, "lr_cooldown_floor", 0.05), min(1.0,
                  (a.iterations - state.get("iteration", 0) - 1) / a.lr_cooldown))
    magnet *= a.magnet_scale
    metadata = dict(checkpoint=str(args.checkpoint.resolve()), sha256=digest(args.checkpoint),
                    probe_args={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                    training_args=vars(a), omitted_objectives=active, lr=lr, magnet=magnet,
                    torch_version=torch.__version__, gpu=torch.cuda.get_device_name() if device.type == "cuda" else "CPU")
    save_json(args.out / "manifest.json", metadata)
    say("Independent frozen-policy collections; each includes both players and all chunks of its battles.")
    say("These whole-game groups differ from production's shuffled chunk batches; confirm findings with continuation forks.")
    say("Policy terms use global decision-weighted means, avoiding microbatch/padding artifacts. This differs slightly from")
    say("the trainer's equally weighted microbatch means. No re-training occurs. Raw policy = unfiltered, uncapped GAE.")
    say("Intervals are approximate delete-one collection jackknife intervals; near-zero signals need more repetitions.")
    say("Adam alignment is a first-order held-out surrogate estimate, not measured win-rate improvement.")
    if active:
        say(f"RESTRICTED BASE-OBJECTIVE PROBE: omitted {active}; not the current full training update.")
    if "args" not in ck:
        say("WEIGHTS-ONLY CHECKPOINT: recipe defaults used; inspect manifest.json before interpreting results.")
    results = []
    kinds = ["policy", "raw_policy", "magnet", "behavior_kl", "value"]
    modes = ["live", "ema"] if args.weights == "both" else [args.weights]

    for mode in modes:
        model = SelfPlayModel(Config(**ck["cfg"])).to(device)
        model.load_state_dict(ck["ema"] if mode == "ema" else ck["model"])
        model.eval()
        params = list(model.parameters())
        base_weights = [p.detach().clone() for p in params]
        new_ids = {id(p) for p in model.new_head_parameters()}
        base_params = [p for p in params if id(p) not in new_ids]
        new_params = [p for p in params if id(p) in new_ids]
        amp = device.type == "cuda"
        vv = ts.V2Options(burn_in=a.burn_in)
        used_params = set()

        def flat_grad():
            return torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).detach().flatten().float().cpu() for p in params])

        def gradient(b, adv, target, keep, eligible, chunks, kind):
            model.zero_grad(set_to_none=True)
            sel = eligible if kind == "raw_policy" else keep
            aa = adv[0] if kind == "raw_policy" else adv[1]
            if kind not in ("policy", "raw_policy"):
                aa = torch.zeros_like(aa)
            av = copy.copy(a)
            av.value_weight = a.value_weight if kind == "value" else 0.0
            av.kl_behavior = a.kl_behavior if kind == "behavior_kl" else 0.0
            denom = int((b["valid"] if a.value_all else sel).sum()) if kind == "value" else int(sel.sum())
            for start in range(0, len(chunks), args.micro_chunks):
                ix = chunks[start:start + args.micro_chunks]
                real = ix[..., 0] >= 0
                tt, rr = ix[..., 0].clamp_min(0), ix[..., 1].clamp_min(0)
                local_n = int(real.sum()) if kind == "value" and a.value_all else int((sel[tt, rr] & real).sum())
                if not local_n or not denom:
                    continue
                loss, _, _ = ts.chunk_loss(model, b, ix, aa, target, sel, av,
                    magnet if kind == "magnet" else 0.0, amp, policy_weight=0.0 if kind == "value" else 1.0, v2=vv)
                (loss * (local_n / denom)).backward()
            used_params.update(id(p) for p in params if p.grad is not None)
            return flat_grad()

        def adam_delta(g):
            # Always reset the optimizer to the same saved state; never reuse a trial step's moments.
            opt = torch.optim.Adam(params, lr=lr, fused=False)
            opt.load_state_dict(copy.deepcopy(ck["opt"]))
            for group in opt.param_groups:
                group.update(lr=lr, fused=False, capturable=False, foreach=False)
            offset = 0
            for param in params:
                param.grad = (g[offset:offset + param.numel()].reshape_as(param).to(device).clone()
                              if id(param) in used_params else None)
                offset += param.numel()
            nb = float(torch.nn.utils.clip_grad_norm_(base_params, a.grad_clip))
            nn = float(torch.nn.utils.clip_grad_norm_(new_params, a.grad_clip)) if new_params else 0.0
            opt.step()
            delta = torch.cat([(p.detach() - w).flatten().cpu() for p, w in zip(params, base_weights)])
            with torch.no_grad():
                for param, w in zip(params, base_weights):
                    param.copy_(w)
            model.zero_grad(set_to_none=True)
            return delta, dict(base_norm_before_clip=nb, new_norm_before_clip=nn)

        for scale in args.scales:
            vectors = {k: [] for k in kinds + ["total", "adam_delta"]}
            observations = []
            games = max(2, math.ceil(nominal * scale / (2 * turns)))
            for rep in range(args.repeats):
                # No environment/game streams are reused between sizes or repetitions.
                seed = args.seed + scale * 1_000_003 + rep * 10_007
                torch.manual_seed(seed)
                envs = ts.make_envs(games, args.threads, seed, a.tables, (a.teams_a, a.teams_b),
                                    lanes=1, share_a=a.share_a, max_turns=a.max_turns)
                col = ts.Collector(envs, device, model.cfg.d, turns, cfg=model.cfg)
                gen = torch.Generator(device=device).manual_seed(seed)
                t0 = time.time()
                try:
                    for _ in range(args.warmup_iterations):
                        col.run(model, amp, gen)
                    b = col.run(model, amp, gen)
                    raw, target = ts.targets(b, col.boot, a.lambda_adv, a.lambda_value)
                    eligible = b["valid"] & ~b["forced"]
                    filtered, keep, thr, cap, rescale = ts.cap_and_filter(raw, eligible, a.adv_cap_quantile,
                                                                        a.filter_quantile, a.filter_min, a.adv_rescale)
                    if a.burn_in:
                        b["prev"] = ts.prev_decisions(b["valid"], b["first"])
                    chunks = ts.make_chunks_gpu(b["valid"], b["first"], a.chunk)
                    used_params.clear()
                    gs = {k: gradient(b, (raw, filtered), target, keep, eligible, chunks, k) for k in kinds}
                    gs["total"] = gs["policy"] + gs["magnet"] + gs["behavior_kl"] + gs["value"]
                    clip = {}
                    if mode == "live" and "opt" in ck:
                        gs["adam_delta"], clip = adam_delta(gs["total"])
                    for k, g in gs.items():
                        if not bool(torch.isfinite(g).all()):
                            raise RuntimeError(f"Nonfinite {k} gradient at {mode}/{scale}/{rep}")
                        vectors[k].append(g)
                    observations.append(dict(seed=seed, games=games, valid=int(b["valid"].sum()),
                        eligible=int(eligible.sum()), kept=int(keep.sum()), chunks=len(chunks), threshold=thr,
                        cap=cap if math.isfinite(cap) else None, advantage_rescale=rescale,
                        engine_stats=col.stats(), seconds=round(time.time() - t0, 2), **clip))
                finally:
                    col.close()
                say(f"{mode} batch×{scale} collection {rep+1}/{args.repeats}: {observations[-1]['valid']:,} decisions, "
                    f"{observations[-1]['kept']:,} policy decisions, {observations[-1]['seconds']}s")

            stats, grams = {}, {}
            # Float64 dot accumulation without a float64 copy of the entire N×parameters matrix.
            def gram(xs, ys):
                out = torch.zeros(len(xs), len(ys), dtype=torch.float64)
                for j in range(0, xs[0].numel(), 262144):
                    x = torch.stack([v[j:j+262144] for v in xs]).double()
                    y = torch.stack([v[j:j+262144] for v in ys]).double()
                    out += x @ y.T
                return out

            for k, vs in vectors.items():
                if not vs:
                    continue
                g = gram(vs, vs)
                grams[k] = g.tolist()
                stats[k] = jackknife_signal(g.tolist())
            n = args.repeats
            cross = {}
            for x, y in [("policy", "raw_policy"), ("policy", "value"), ("policy", "magnet")]:
                g = gram(vectors[x], vectors[y])
                cross[x + "_vs_" + y] = dict(independent_mean_dot=float((g.sum() - g.diag().sum()) / (n*(n-1))), gram=g.tolist())
            if vectors["adam_delta"]:
                for key in ("policy", "raw_policy", "total"):
                    g = -gram(vectors["adam_delta"], vectors[key])
                    # Off-diagonal only: a proposed update must never validate on its own games.
                    cross["adam_vs_" + key] = dict(first_order_improvement=float((g.sum()-g.diag().sum())/(n*(n-1))),
                                                   gram=g.tolist(), positive_means="lower independent surrogate loss")
            row = dict(weights=mode, scale=scale, nominal_decisions=games*2*turns, observations=observations,
                       statistics=stats, grams=grams, cross=cross)
            results.append(row)
            save_json(args.out / "results.json", results)
            say(f"\n{mode}, batch×{scale}: component | signal² [approx 95% interval] | variance | pair cosine | SNR")
            for k, s in stats.items():
                lo, hi = s["approximate_95_interval"]
                snr = f"{s['snr']:.4g}" if s["snr"] is not None else "unresolved"
                say(f"  {k:13s} {s['signal_squared']:.4g} [{lo:.4g}, {hi:.4g}]  {s['gradient_variance']:.4g}  "
                    f"{s['mean_pair_cosine']:+.4f}  {snr}")
            for k, s in cross.items():
                say(f"  {k}: {s.get('first_order_improvement', s.get('independent_mean_dot')):+.5g}")
            del vectors, gs
        del model, params, base_weights
    say("\nCompare observed variance across batch sizes, independent policy alignment and clipping; do not infer a precise")
    say("critical batch from unresolved signal. Confirm promising batch sizes with batch_sweep.py and fresh matches.")
    report.close()


if __name__ == "__main__":
    main()
