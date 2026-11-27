"""Gradient diagnostics for self-play checkpoints: the policy / value balance and the gradient noise.

For each checkpoint: plays fresh self-play games with it (train_selfplay's collector, its targets and filter), then computes
the policy term's and the value term's gradients separately on K independent minibatches of B chunks, and reports:
  - each term's gradient norm per minibatch, and the cosine between the two (interference: negative = they fight);
  - the noise: tr(Sigma_B) = mean ||g_i - g_mean||^2 over the K minibatches, and the signal |G|^2 = ||g_mean||^2 - tr(Sigma_B)/K
    (an unbiased estimate of the true gradient's squared norm); their ratio scaled to the run's batch (--run-batch-chunks;
    the variance scales as 1/batch): the signal-to-noise ratio of one training step;
  - the critical batch (McCandlish et al. 2018, B_simple = B tr(Sigma_B) / |G|^2, in decisions): above it, a bigger batch
    gains little; well below it, steps are noise-dominated;
  - the expected total gradient norm at the run's batch, against the run's clip (0.267).
Runs next to a training run (small minibatches: the noise figures are scaled to the run's batch).

    python selfplay/py/grad_diagnostics.py sp:selfplay/models/distill_7.5m_10k.pt sp:/root/work/selfplay/run/ema_2700.pt
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evaluate as evalmod  # noqa: E402
import train_selfplay as ts  # noqa: E402
from cpus import available_cpus  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


HEADS = ("value_head", "query", "move_key", "switch_key", "critic", "oppact", "belief", "cumulant")  # (not shared)
PARAMS = "all"  # (--params: all / trunk (shared by the policy and the value: everything but the heads) / blocks)


def keep_param(name: str) -> bool:
    top = name.split(".")[0]
    if PARAMS == "trunk":
        return not any(top.startswith(h) for h in HEADS)
    if PARAMS == "blocks":
        return top == "blocks"
    return True


def flat_grad(model) -> torch.Tensor:
    return torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).flatten().float()
                      for n, p in model.named_parameters() if keep_param(n)])


def diagnose(path: str, args, device) -> dict:
    model = evalmod.load_selfplay(path, device)
    threads = args.threads or max(1, available_cpus() // 2)
    envs = ts.make_envs(args.games, threads, args.seed, args.tables, (args.teams_a, args.teams_b), lanes=2)
    col = ts.Collector(envs, device, model.cfg.d, args.turns)
    amp = device.type == "cuda"
    gen = torch.Generator(device=device).manual_seed(args.seed)
    for _ in range(args.warmup_iterations):  # (games past their starts: the mix of game phases a running training sees)
        col.run(model, amp, gen)
    b = col.run(model, amp, gen)
    adv, tgt = ts.targets(b, col.boot, args.lambda_adv, args.lambda_value)
    eligible = b["valid"] & ~b["forced"]
    adv, keep, thr, _, _ = ts.cap_and_filter(adv, eligible, args.adv_cap_quantile, args.filter_quantile, args.filter_min, args.adv_rescale)
    chunks = ts.make_chunks_gpu(b["valid"], b["first"], args.chunk)
    chunks = chunks[torch.randperm(len(chunks), device=device, generator=torch.Generator(device=device).manual_seed(1))]
    B, K = args.batch_chunks, args.minibatches
    if len(chunks) < B * K:
        K = len(chunks) // B
        if K < 2:
            raise SystemExit(f"{path}: only {len(chunks)} chunks; use more --games or --turns")
    targs = argparse.Namespace(value_all=args.value_all, clip=0.2, kl_behavior=0.1, value_weight=1.0)
    model.train()
    # (running sums, not every gradient: sum g, sum ||g||^2 per term, and the per-minibatch cosine)
    acc = {t: {"sum": None, "sq": 0.0, "norm": 0.0, "loss": 0.0} for t in ("policy", "value")}
    cos = 0.0
    for k in range(K):
        idx = chunks[k * B:(k + 1) * B]
        g = {}
        for term in ("policy", "value"):
            model.zero_grad(set_to_none=True)
            targs.value_weight = 1.0 if term == "value" else 0.0
            loss, _, _ = ts.chunk_loss(model, b, idx, adv, tgt, keep, targs, args.magnet, amp, policy_weight=1.0 if term == "policy" else 0.0)
            loss.backward()
            g[term] = flat_grad(model)
            a_ = acc[term]
            a_["sum"] = g[term].clone() if a_["sum"] is None else a_["sum"] + g[term]
            n2 = float(g[term].pow(2).sum())
            a_["sq"] += n2
            a_["norm"] += math.sqrt(n2)
            a_["loss"] += float(loss.detach())
        cos += float(torch.nn.functional.cosine_similarity(g["policy"], g["value"], 0))
    model.zero_grad(set_to_none=True)
    col.close()
    decisions_per_batch = B * args.chunk
    run_decisions = args.run_batch_chunks * args.chunk

    def stats(a_: dict) -> dict:
        mean = a_["sum"] / K
        m2 = float(mean.pow(2).sum())
        noise = (a_["sq"] / K - m2) * K / (K - 1)  # tr(Sigma_B) = E||g_i - mean||^2, unbiased
        signal = m2 - noise / K  # |G|^2, unbiased (can come out <= 0 when the noise hides it)
        # (the estimate's own spread, roughly ~ noise / (K sqrt(K/2)); below ~2 of these the signal is not resolved)
        resolution = 2 * noise / (K * math.sqrt(K / 2))
        noise_run = noise * decisions_per_batch / run_decisions
        ok = signal > resolution and noise_run > 0
        tiny = 1e-30  # (a term with no gradient at all, e.g. no decision kept: no noise, no signal; reported as not resolved)
        return {"norm": a_["norm"] / K, "signal": max(signal, 0.0), "noise": noise, "noise_run": noise_run, "resolved": ok,
                "snr_run": signal / noise_run if ok else None, "snr_max": resolution / max(noise_run, tiny),
                "critical": decisions_per_batch * noise / signal if ok else None,
                "critical_min": decisions_per_batch * noise / max(resolution, tiny), "mean": mean, "loss": a_["loss"] / K}

    sp, sv = stats(acc["policy"]), stats(acc["value"])
    cos_mean = float(torch.nn.functional.cosine_similarity(sp["mean"], sv["mean"], 0))
    # the total gradient at the run's batch: E||g||^2 = |G_p + G_v|^2 + (noise_p + noise_v) at that batch (cross-noise ~ 0)
    total_signal = float((sp["mean"] + sv["mean"]).pow(2).sum()) - (sp["noise"] + sv["noise"]) / K
    total_run = math.sqrt(max(total_signal, 0.0) + sp["noise_run"] + sv["noise_run"])
    return {"path": path, "decisions": int(b["valid"].sum()), "kept": int(keep.sum()), "thr": thr, "K": K, "B": decisions_per_batch,
            "policy": sp, "value": sv, "cos": cos / K, "cos_mean": cos_mean, "total_run": total_run,
            "pol_loss": sp["loss"], "val_loss": sv["loss"]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoints", nargs="+", help="sp:PATH (a SelfPlayModel checkpoint: its EMA when it has one)")
    ap.add_argument("--games", type=int, default=1024)
    ap.add_argument("--turns", type=int, default=64)
    ap.add_argument("--warmup-iterations", type=int, default=3)
    ap.add_argument("--chunk", type=int, default=8, help="decisions per chunk (the run's --chunk; v2: 16)")
    ap.add_argument("--value-all", action="store_true", help="the value term on every decision (the run's --value-all)")
    ap.add_argument("--batch-chunks", type=int, default=128, help="chunks per minibatch (--chunk decisions each)")
    ap.add_argument("--minibatches", type=int, default=64, help="independent minibatches (more: small signals resolved)")
    ap.add_argument("--run-batch-chunks", type=int, default=1024, help="the training run's chunks per gradient step, accumulation "
                                                                       "included (the noise is scaled to it; v2: 512 x 3 = 1536)")
    ap.add_argument("--magnet", type=float, default=0.013)
    ap.add_argument("--lambda-adv", type=float, default=0.5)
    ap.add_argument("--lambda-value", type=float, default=0.8)
    ap.add_argument("--filter-quantile", type=float, default=0.5)
    ap.add_argument("--filter-min", type=float, default=0.01)
    ap.add_argument("--adv-cap-quantile", type=float, default=1.0, help="as train_selfplay.py (1: no cap)")
    ap.add_argument("--adv-rescale", choices=("none", "rms"), default="none", help="as train_selfplay.py")
    ap.add_argument("--clip", type=float, default=0.267, help="the run's gradient-norm clip (for the report)")
    ap.add_argument("--threads", type=int, default=0, help="environment threads (0: half the CPUs, leaving the rest to a running training)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--tables", default=os.path.join(REPO, "selfplay", "data", "tables"))
    ap.add_argument("--teams-a", default=os.path.join(REPO, "duel", "teamset"))
    ap.add_argument("--teams-b", default=os.path.join(REPO, "selfplay", "data", "teams", "hl_05_26", "gen1ou"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--params", choices=("all", "trunk", "blocks"), default="all",
                    help="the gradients measured: every parameter, the trunk the policy and value share (no heads), or the "
                         "transformer blocks only (is the value loss taking over the shared trunk?)")
    args = ap.parse_args()
    global PARAMS
    PARAMS = args.params
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    rows = []
    for spec in args.checkpoints:
        path = spec.split(":", 1)[1] if spec.startswith("sp:") else spec
        t0 = time.time()
        r = diagnose(path, args, device)
        rows.append(r)
        p, v = r["policy"], r["value"]
        print(f"\n== {os.path.basename(path)} [{args.params} parameters] ({r['decisions']:,} decisions, kept {r['kept']:,} at |A| >= {r['thr']:.4f}; "
              f"{r['K']} minibatches of {r['B']} decisions; {time.time() - t0:.0f} s)")
        print(f"  loss            policy {r['pol_loss']:.4f}   value {r['val_loss']:.4f}")
        print(f"  gradient norm   policy {p['norm']:.3f}   value {v['norm']:.3f}   (per minibatch of {r['B']})")
        tot = max(p["signal"] + v["signal"], 1e-30)
        share = (f"policy {p['signal'] / tot:.0%}   value {v['signal'] / tot:.0%}" if p["resolved"] and v["resolved"]
                 else "not resolved (more --minibatches)")
        print(f"  share of signal {share}   (|G|^2: the part of the gradient that is not noise)")
        print(f"  cosine          per minibatch {r['cos']:+.3f}   of the mean gradients {r['cos_mean']:+.3f}   (negative: the terms fight)")
        def snr(x):
            return f"{x['snr_run']:.3f}" if x["resolved"] else f"< {x['snr_max']:.3f} (not resolved)"

        def crit(x):
            return f"{x['critical']:,.0f}" if x["resolved"] else f"> {x['critical_min']:,.0f} (not resolved)"

        print(f"  signal / noise  policy {snr(p)}   value {snr(v)}   (one training step of {args.run_batch_chunks * args.chunk:,} "
              f"decisions; < 1: the step is mostly noise)")
        print(f"  critical batch  policy {crit(p)}   value {crit(v)} decisions   (the run uses {args.run_batch_chunks * args.chunk:,})")
        print(f"  total norm      ~{r['total_run']:.3f} at the run's batch (clip {args.clip}: "
              f"{'mostly scaled down' if r['total_run'] > args.clip else 'mostly not clipped'})")
    if len(rows) > 1:
        a, z = rows[0], rows[-1]
        print(f"\n== change from {os.path.basename(a['path'])} to {os.path.basename(z['path'])}")
        def f(x, key, fmt):
            return format(x[key], fmt) if x["resolved"] else "n/r"

        for term in ("policy", "value"):
            print(f"  {term:6s}  signal/noise {f(a[term], 'snr_run', '.3f')} -> {f(z[term], 'snr_run', '.3f')}   "
                  f"critical batch {f(a[term], 'critical', ',.0f')} -> {f(z[term], 'critical', ',.0f')}   "
                  f"noise per step {a[term]['noise_run']:.2e} -> {z[term]['noise_run']:.2e}   "
                  f"signal {a[term]['signal']:.2e} -> {z[term]['signal']:.2e}   (n/r: not resolved; more --minibatches)")


if __name__ == "__main__":
    main()
