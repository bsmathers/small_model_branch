#!/usr/bin/env python3
"""Safely rewind a v13 RL directory to an earlier `ema_<iter>.pt` checkpoint.

Archives `latest.pt` and any `ema_<k>.pt` with `k > target_iter` into
`archive_pre<target_iter>/`, then rebuilds `latest.pt` from `ema_<target_iter>.pt`
(preserving `team_exp3` from the previous `latest.pt` if present, resetting AdamW
moments and KL patience streaks).
"""
from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

import torch


def rewind_rl_dir(rl_dir: Path, target_iter: int, *, warmup_iters: int = 50) -> Path:
    src = rl_dir / f"ema_{target_iter}.pt"
    if not src.is_file():
        raise FileNotFoundError(f"Target checkpoint not found: {src}")

    archive_dir = rl_dir / f"archive_pre{target_iter}"
    archive_dir.mkdir(parents=True, exist_ok=True)

    latest = rl_dir / "latest.pt"
    old_latest = None
    if latest.is_file():
        dst_latest = archive_dir / "latest.pt"
        shutil.move(str(latest), str(dst_latest))
        old_latest = torch.load(dst_latest, map_location="cpu", weights_only=False)

    moved_emas: list[str] = []
    for p in sorted(rl_dir.iterdir()):
        m = re.match(r"^ema_(\d+)\.pt$", p.name)
        if m and int(m.group(1)) > target_iter:
            shutil.move(str(p), str(archive_dir / p.name))
            moved_emas.append(p.name)

    ck = torch.load(src, map_location="cpu", weights_only=False)
    st = dict(ck.get("state", {}))
    st["iteration"] = int(target_iter)
    st["kl_low_streak"] = 0
    st["kl_high_streak"] = 0
    st["opt_warmup_total"] = max(0, int(warmup_iters))
    st["opt_warmup_done"] = 0

    payload = {
        "cfg": ck["cfg"],
        "model": ck["model"],
        "ema": ck["model"],
        "state": st,
    }
    if old_latest is not None and "team_exp3" in old_latest:
        payload["team_exp3"] = old_latest["team_exp3"]

    tmp = rl_dir / "latest.pt.tmp"
    torch.save(payload, tmp)
    tmp.replace(latest)

    print(
        f"Rewound {rl_dir} -> ema_{target_iter}.pt "
        f"(archived {len(moved_emas)} newer ema checkpoints into {archive_dir.name}; "
        f"preserved_exp3={'team_exp3' in payload}; state={st})"
    )
    return latest


def main() -> None:
    ap = argparse.ArgumentParser(description="Rewind a v13 RL output directory to ema_<iter>.pt")
    ap.add_argument("rl_dir", type=Path, help="Path to RL checkpoint directory (e.g. /root/work/.../rl)")
    ap.add_argument("target_iter", type=int, help="Target EMA iteration to rewind to (e.g. 4200)")
    ap.add_argument("--warmup-iters", type=int, default=50, help="Linear LR warmup iterations to warm up fresh AdamW moments (default: 50)")
    args = ap.parse_args()
    rewind_rl_dir(args.rl_dir, args.target_iter, warmup_iters=args.warmup_iters)


if __name__ == "__main__":
    main()
