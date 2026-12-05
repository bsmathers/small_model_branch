"""Stochastic Weight Averaging (SWA) over cooldown checkpoints (v6.5 Item 5).

Averages the weights of the final K checkpoints from a training/cooldown run into a single clean
`{"cfg": ..., "model": ...}` checkpoint loadable directly by `evaluate.py sp:PATH` and `train_v65.py --init`.

Supports both explicit checkpoint paths and automatic selection of the last K checkpoints from a run directory:
    python selfplay/py/swa_ckpts.py /root/work/v65/rl/swa.pt --dir /root/work/v65/rl --last 5
    python selfplay/py/swa_ckpts.py /root/work/v65/rl/swa.pt --dir /root/work/v65/rl --from-iter 2000 --last 6
    python selfplay/py/swa_ckpts.py OUT.pt ckpt1.pt ckpt2.pt ckpt3.pt ckpt4.pt
"""
from __future__ import annotations

import argparse
import os
import re
from pathlib import Path

import torch


def _iter_num(path: Path) -> int:
    m = re.search(r"(\d+)(?=\.pt$)", path.name)
    return int(m.group(1)) if m else -1


def select_checkpoints(
    inputs: list[str],
    run_dir: str = "",
    pattern: str = "ema_*.pt",
    from_iter: int = 0,
    last: int = 5,
) -> list[Path]:
    if inputs:
        return [Path(p) for p in inputs]
    if not run_dir:
        raise SystemExit("Provide either explicit checkpoint paths or --dir RUN_DIR")
    d = Path(run_dir)
    cands = [p for p in d.glob(pattern) if _iter_num(p) >= from_iter]
    cands.sort(key=_iter_num)
    if not cands:
        raise SystemExit(f"No checkpoints matching {pattern!r} with iter >= {from_iter} in {d}")
    if last > 0:
        cands = cands[-last:]
    return cands


def load_weights(path: Path, key: str = "auto") -> tuple[dict, dict]:
    p = path / "latest.pt" if path.is_dir() else path
    ck = torch.load(p, map_location="cpu", weights_only=False)
    if "cfg" not in ck:
        raise SystemExit(f"{p}: checkpoint missing 'cfg'")
    if key == "auto":
        sd = ck.get("ema") or ck["model"]
    elif key == "ema":
        sd = ck["ema"]
    elif key == "model":
        sd = ck["model"]
    else:
        raise ValueError(f"Unknown key={key!r}")
    return ck["cfg"], sd


def average_checkpoints(
    paths: list[Path],
    out_path: Path,
    weights: list[float] | None = None,
    key: str = "auto",
    overwrite: bool = False,
) -> dict:
    if not paths:
        raise ValueError("No input checkpoints provided")
    if out_path.exists() and not overwrite:
        raise SystemExit(f"{out_path} already exists (pass --overwrite to replace)")
    w = weights if weights is not None else [1.0] * len(paths)
    if len(w) != len(paths):
        raise SystemExit(f"{len(w)} weights for {len(paths)} checkpoints")
    total = float(sum(w))
    if total <= 0.0:
        raise SystemExit("Sum of weights must be positive")

    cfg0: dict | None = None
    acc: dict[str, torch.Tensor] | None = None
    first_dtypes: dict[str, torch.dtype] = {}
    loaded_sds: list[tuple[Path, dict]] = []

    for p, wi in zip(paths, w):
        cfg, sd = load_weights(p, key=key)
        loaded_sds.append((p, sd))
        if cfg0 is None:
            cfg0 = cfg
            first_dtypes = {k: v.dtype for k, v in sd.items()}
            acc = {k: v.double() * (wi / total) if v.is_floating_point() else v.clone() for k, v in sd.items()}
            continue
        if cfg != cfg0:
            diff = {k: (cfg0.get(k), cfg.get(k)) for k in set(cfg0) | set(cfg) if cfg0.get(k) != cfg.get(k)}
            raise SystemExit(f"{p}: architecture mismatch vs {paths[0]}: {diff}")
        if set(sd) != set(acc):
            raise SystemExit(f"{p}: key mismatch vs {paths[0]}: {sorted(set(sd) ^ set(acc))[:5]}")
        for k, v in sd.items():
            if v.shape != acc[k].shape:
                raise SystemExit(f"{p}: {k} shape {tuple(v.shape)} != {tuple(acc[k].shape)}")
            if v.is_floating_point():
                acc[k] += v.double() * (wi / total)
            elif not torch.equal(v, acc[k]):
                raise SystemExit(f"{p}: non-float buffer {k} differs")

    assert cfg0 is not None and acc is not None
    avg_model = {k: (v.to(first_dtypes[k]) if v.is_floating_point() else v) for k, v in acc.items()}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    payload = {
        "cfg": cfg0,
        "model": avg_model,
        "swa_sources": [str(p) for p in paths],
        "swa_weights": [wi / total for wi in w],
    }
    torch.save(payload, tmp)
    os.replace(tmp, out_path)

    norm = sum(float(v.double().pow(2).sum()) for v in avg_model.values() if v.is_floating_point()) ** 0.5
    dists = []
    for p, sd in loaded_sds:
        dist = sum(float((sd[k].double() - avg_model[k].double()).pow(2).sum())
                   for k in avg_model if avg_model[k].is_floating_point()) ** 0.5
        rel = dist / max(norm, 1e-12)
        dists.append((str(p), dist, rel))
        print(f"  {p}: dist={dist:.4f} ({rel:.2%} of norm)", flush=True)
    print(f"wrote {out_path}: SWA of {len(paths)} checkpoints (norm={norm:.2f})", flush=True)
    return {"out": str(out_path), "count": len(paths), "norm": norm, "dists": dists}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", help="output SWA checkpoint path (.pt)")
    ap.add_argument("inputs", nargs="*", help="explicit checkpoint paths (optional if --dir is given)")
    ap.add_argument("--dir", default="", help="run directory to auto-select cooldown checkpoints from")
    ap.add_argument("--pattern", default="ema_*.pt", help="glob pattern inside --dir (default: ema_*.pt)")
    ap.add_argument("--from-iter", type=int, default=0, help="only include checkpoints with iter >= N")
    ap.add_argument("--last", type=int, default=5, help="number of latest matching checkpoints to average (0 = all)")
    ap.add_argument("--key", choices=("auto", "ema", "model"), default="auto")
    ap.add_argument("--weights", default="", help="optional comma-separated weights matching selected checkpoints")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    paths = select_checkpoints(args.inputs, run_dir=args.dir, pattern=args.pattern, from_iter=args.from_iter, last=args.last)
    weights = [float(x) for x in args.weights.split(",") if x.strip()] if args.weights else None
    average_checkpoints(paths, Path(args.out), weights=weights, key=args.key, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
