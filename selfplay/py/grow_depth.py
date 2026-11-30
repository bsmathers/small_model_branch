"""A deeper SelfPlayModel from a trained one: the trained network's every weight kept, and new trunk blocks inserted after its
own (between the last trained block and final_norm, so the heads stay on top of the stack). The new blocks are freshly
initialized (the model's own initialization, seeded); with --zero-out their two residual outputs (attention proj and ff2)
start at zero instead, so the deeper network computes exactly what the trained one does until they learn.

The output is a {cfg, model} file (cfg.layers the new depth) that train_selfplay.py --init and evaluate.py sp:PATH take;
train_selfplay.py --train-blocks-from N (N = the trained depth, recorded here as grown_from.layers) trains only the new
blocks. Inputs are read with weights_only=True; a run state (latest.pt) gives its EMA weights.

    python selfplay/py/grow_depth.py /root/work/soup_3700/soup_second_half.pt /root/work/m15/grown.pt --layers 15
"""
from __future__ import annotations

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import Config, SelfPlayModel, count_parameters  # noqa: E402


def grow(base: dict, cfg: dict, layers: int, seed: int, zero_out: bool) -> tuple[dict, dict, list]:
    """(the new cfg, the new state dict, the names of the new parameters)"""
    if layers <= cfg["layers"]:
        raise SystemExit(f"--layers {layers}: the trained model already has {cfg['layers']} trunk blocks")
    new_cfg = {**cfg, "layers": layers}
    torch.manual_seed(seed)
    model = SelfPlayModel(Config(**new_cfg))
    sd = model.state_dict()
    missing = [k for k in base if k not in sd]
    if missing:
        raise SystemExit(f"the trained weights have parameters the deeper model lacks: {missing[:5]}")
    for k, v in base.items():
        if sd[k].shape != v.shape:
            raise SystemExit(f"{k}: shape {tuple(v.shape)} in the trained weights, {tuple(sd[k].shape)} in the deeper model")
        sd[k] = v.clone()
    new = [k for k in sd if k not in base]
    bad = [k for k in new if not (k.startswith("blocks.") and int(k.split(".")[1]) >= cfg["layers"])]
    if bad:
        raise SystemExit(f"parameters outside the new blocks have no trained value: {bad[:5]}")
    if zero_out:
        for k in new:
            if k.split(".")[2] in ("proj", "ff2"):
                sd[k] = torch.zeros_like(sd[k])
    return new_cfg, sd, new


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("base", help="the trained model: a {cfg, model} file (ema_N.pt, a soup) or a run's latest.pt (its EMA)")
    ap.add_argument("out")
    ap.add_argument("--layers", type=int, required=True, help="the deeper model's trunk blocks")
    ap.add_argument("--seed", type=int, default=0, help="the new blocks' initialization")
    ap.add_argument("--zero-out", action="store_true", help="the new blocks' residual outputs start at zero (the same function)")
    args = ap.parse_args()
    if os.path.exists(args.out):
        raise SystemExit(f"{args.out} exists: choose another name")
    ck = torch.load(args.base, map_location="cpu", weights_only=True)
    cfg, base = ck["cfg"], (ck.get("ema") or ck["model"])
    new_cfg, sd, new = grow(base, cfg, args.layers, args.seed, args.zero_out)
    model = SelfPlayModel(Config(**new_cfg))
    model.load_state_dict(sd)  # (strict: every parameter accounted for)
    n_new = sum(sd[k].numel() for k in new)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save({"cfg": new_cfg, "model": sd, "grown_from": {"path": os.path.abspath(args.base), "layers": cfg["layers"],
                                                             "seed": args.seed, "zero_out": args.zero_out}}, args.out)
    print(f"{args.out}: {count_parameters(model):,} parameters ({cfg['layers']} -> {args.layers} trunk blocks; "
          f"{n_new:,} new, {'zero residual outputs' if args.zero_out else 'randomly initialized'}; the rest from {args.base})")


if __name__ == "__main__":
    main()
