#!/usr/bin/env python3
"""Safely rewind a v13 RL directory to an earlier checkpoint iteration.

Archives `latest.pt` and any `ema_<k>.pt` / `latest_<k>.pt` with `k > target_iter`
into `archive_pre<target_iter>/`, then rebuilds `latest.pt`:
  - If `latest_<target_iter>.pt` exists (and `--fresh-opt` is not set), restores
    the exact full training state (`model`, `ema`, `opt`, `ref_model`, `team_exp3`)
    with zero warmup needed.
  - Otherwise falls back to `ema_<target_iter>.pt`, preserving `team_exp3` from
    the archived `latest.pt` and scheduling `--warmup-iters` (default 50) of
    fresh-AdamW LR warmup.
"""
from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

import torch


def rewind_rl_dir(
    rl_dir: Path,
    target_iter: int,
    *,
    warmup_iters: int = 50,
    fresh_opt: bool = False,
) -> Path:
    src_latest = rl_dir / f"latest_{target_iter}.pt"
    src_ema = rl_dir / f"ema_{target_iter}.pt"
    use_full = src_latest.is_file() and not fresh_opt
    src = src_latest if use_full else src_ema
    if not src.is_file():
        raise FileNotFoundError(f"Target checkpoint not found: {src_latest} or {src_ema}")

    archive_dir = rl_dir / f"archive_pre{target_iter}"
    archive_dir.mkdir(parents=True, exist_ok=True)

    latest = rl_dir / "latest.pt"
    old_latest = None
    if latest.is_file():
        dst_latest = archive_dir / "latest.pt"
        shutil.move(str(latest), str(dst_latest))
        old_latest = torch.load(dst_latest, map_location="cpu", weights_only=False)

    moved: list[str] = []
    for p in sorted(rl_dir.iterdir()):
        m = re.match(r"^(?:ema|latest)_(\d+)\.pt$", p.name)
        if m and int(m.group(1)) > target_iter:
            shutil.move(str(p), str(archive_dir / p.name))
            moved.append(p.name)

    ck = torch.load(src, map_location="cpu", weights_only=False)
    st = dict(ck.get("state", {}))
    st["iteration"] = int(target_iter)
    st["kl_low_streak"] = 0
    st["kl_high_streak"] = 0

    if use_full:
        payload = dict(ck)
        payload["state"] = st
        mode = "full"
    else:
        st["opt_warmup_total"] = max(0, int(warmup_iters))
        st["opt_warmup_done"] = 0
        ema_sd = ck.get("ema") or ck["model"]
        payload = {
            "cfg": ck["cfg"],
            "model": ema_sd,
            "ema": ema_sd,
            "state": st,
        }
        if old_latest is not None and "team_exp3" in old_latest:
            payload["team_exp3"] = old_latest["team_exp3"]
        mode = f"ema+fresh_opt(warmup={st['opt_warmup_total']})"

    tmp = rl_dir / "latest.pt.tmp"
    torch.save(payload, tmp)
    tmp.replace(latest)

    print(
        f"Rewound {rl_dir} -> {src.name} [{mode}] "
        f"(archived {len(moved)} newer checkpoints into {archive_dir.name}; "
        f"has_opt={'opt' in payload}; has_exp3={'team_exp3' in payload}; state={st})"
    )
    return latest


def main() -> None:
    ap = argparse.ArgumentParser(description="Rewind a v13 RL output directory to latest_<iter>.pt or ema_<iter>.pt")
    ap.add_argument("rl_dir", type=Path, help="Path to RL checkpoint directory (e.g. /root/work/.../rl)")
    ap.add_argument("target_iter", type=int, help="Target iteration to rewind to (e.g. 4200)")
    ap.add_argument("--warmup-iters", type=int, default=50, help="Linear LR warmup iterations when rewinding without opt state (default: 50)")
    ap.add_argument("--fresh-opt", action="store_true", help="Force fresh AdamW + warmup even if latest_<iter>.pt exists")
    args = ap.parse_args()
    rewind_rl_dir(args.rl_dir, args.target_iter, warmup_iters=args.warmup_iters, fresh_opt=args.fresh_opt)


if __name__ == "__main__":
    main()
