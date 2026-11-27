"""Average the weights of several checkpoints (a "model soup", Wortsman et al. 2022; over one run's later checkpoints,
stochastic weight averaging / Polyak averaging): their independent training noise partly cancels.

Inputs: {cfg, model} files (ema_N.pt), run states (latest.pt: their EMA weights), or run folders (their latest.pt's EMA).
All must have the same architecture (the same cfg and parameter shapes). Every input is read with weights_only=True.
Output: a {cfg, model} file that evaluate.py plays as sp:PATH.

    python selfplay/py/average_weights.py OUT.pt /root/work/v2run_b/ema_{7400..8300..100}.pt
    python selfplay/py/average_weights.py OUT.pt /root/work/forks_v3/fork_control /root/work/forks_v3_750/fork_L1_luck
"""
from __future__ import annotations

import argparse
import os

import torch


def weights_of(path: str) -> tuple[dict, dict]:
    p = os.path.join(path, "latest.pt") if os.path.isdir(path) else path
    ck = torch.load(p, map_location="cpu", weights_only=True)
    return ck["cfg"], (ck.get("ema") or ck["model"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", help="the averaged {cfg, model} file to write")
    ap.add_argument("inputs", nargs="+", help="ema_N.pt / latest.pt files or run folders")
    ap.add_argument("--weights", default=None, help="comma-separated weights, one per input (default: equal)")
    args = ap.parse_args()
    if os.path.exists(args.out):
        raise SystemExit(f"{args.out} exists: choose another name")
    w = [float(x) for x in args.weights.split(",")] if args.weights else [1.0] * len(args.inputs)
    if len(w) != len(args.inputs):
        raise SystemExit(f"{len(w)} weights for {len(args.inputs)} inputs")
    total = sum(w)
    cfg0, acc = None, None
    for path, wi in zip(args.inputs, w):
        cfg, sd = weights_of(path)
        if cfg0 is None:
            cfg0 = cfg
            acc = {k: v.double() * (wi / total) if v.is_floating_point() else v.clone() for k, v in sd.items()}
            continue
        if cfg != cfg0:
            diff = {k: (cfg0.get(k), cfg.get(k)) for k in set(cfg0) | set(cfg) if cfg0.get(k) != cfg.get(k)}
            raise SystemExit(f"{path}: another architecture (first input vs this one: {diff})")
        if set(sd) != set(acc):
            raise SystemExit(f"{path}: other parameters ({sorted(set(sd) ^ set(acc))[:5]})")
        for k, v in sd.items():
            if v.shape != acc[k].shape:
                raise SystemExit(f"{path}: {k} has shape {tuple(v.shape)}, not {tuple(acc[k].shape)}")
            if v.is_floating_point():
                acc[k] += v.double() * (wi / total)
            elif not torch.equal(v, acc[k]):
                raise SystemExit(f"{path}: the integer buffer {k} differs")
    _, first = weights_of(args.inputs[0])
    model = {k: (v.to(first[k].dtype) if v.is_floating_point() else v) for k, v in acc.items()}
    torch.save({"cfg": cfg0, "model": model}, args.out)
    # (how far apart the inputs were: each one's distance from the average, relative to the average's norm)
    norm = sum(float(v.double().pow(2).sum()) for v in model.values() if v.is_floating_point()) ** 0.5
    for path in args.inputs:
        _, sd = weights_of(path)
        dist = sum(float((sd[k].double() - model[k].double()).pow(2).sum()) for k in model if model[k].is_floating_point()) ** 0.5
        print(f"  {path}: distance from the average {dist:.3f} ({dist / norm:.2%} of its norm)")
    print(f"wrote {args.out}: the average of {len(args.inputs)} checkpoints (weights {', '.join(f'{x / total:.3f}' for x in w)})")


if __name__ == "__main__":
    main()
