"""Branches a self-play run from an earlier snapshot: its weights become both the training weights and the EMA of the run's
latest.pt; the optimizer state and the run's counters (iteration, decisions seen, learning-rate multiplier) are kept, so the
schedules continue and no snapshot of the abandoned stretch is overwritten. Run with the training stopped. The previous
latest.pt is kept as latest_before_branch_<iteration>.pt.

    python selfplay/py/restart_from.py /root/work/selfplay/run /root/work/selfplay/run/ema_3900.pt
"""
from __future__ import annotations

import argparse
import os
import shutil
import time
from pathlib import Path

import torch


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="the run's folder (with latest.pt)")
    ap.add_argument("snapshot", help="an ema_<iteration>.pt (or any checkpoint with 'model' weights of the same size)")
    args = ap.parse_args()
    run, snap = Path(args.run), Path(args.snapshot)
    latest = run / "latest.pt"
    ck = torch.load(latest, map_location="cpu", weights_only=False)
    sn = torch.load(snap, map_location="cpu", weights_only=False)
    weights = sn.get("ema") or sn["model"]
    if sn.get("cfg") != ck["cfg"]:
        raise SystemExit(f"the snapshot's size {sn.get('cfg')} differs from the run's {ck['cfg']}")
    if set(weights) != set(ck["model"]) or any(weights[k].shape != ck["model"][k].shape for k in weights):
        raise SystemExit("the snapshot's parameters do not match the run's")
    if not all(bool(torch.isfinite(v).all()) for v in weights.values()):
        raise SystemExit("the snapshot's weights are not finite")
    it = ck["state"]["iteration"]
    backup = run / f"latest_before_branch_{it}.pt"
    shutil.copy2(latest, backup)
    ck["model"] = {k: v.clone() for k, v in weights.items()}
    ck["ema"] = {k: v.clone() for k, v in weights.items()}
    ck["state"]["branched_from"] = str(snap)
    torch.save(ck, latest.with_suffix(".tmp"))
    os.replace(latest.with_suffix(".tmp"), latest)
    line = (f"{time.strftime('%H:%M:%S')} branched: the weights of {snap.name} (training weights and EMA) at iteration {it}; "
            f"optimizer and counters kept; previous latest.pt kept as {backup.name}")
    with open(run / "log.txt", "a") as f:
        f.write(line + "\n")
    print(line)


if __name__ == "__main__":
    main()
