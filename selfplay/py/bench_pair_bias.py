"""Measure (1) the Elo impact of stripping pair_bias from a trained LoxiasModel checkpoint, and
(2) the exact GPU forward+backward throughput of pair_bias=True vs pair_bias=False (FlashAttention).

Usage:
    python selfplay/py/bench_pair_bias.py /root/work/v5/rl/ema_3600.pt
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import evaluate as evalmod  # noqa: E402
from loxias_model import LoxiasConfig, LoxiasModel  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("ckpt", help="path to a LoxiasModel checkpoint (e.g. /root/work/v5/rl/ema_3600.pt)")
    ap.add_argument("--games", type=int, default=2000)
    ap.add_argument("--teams-a", default=str(REPO / "selfplay" / "teams" / "superpool" / "gen1ou"))
    ap.add_argument("--teams-b", default=str(REPO / "selfplay" / "data" / "teams" / "hl_05_26" / "gen1ou"))
    ap.add_argument("--tables", default=str(REPO / "selfplay" / "data" / "tables"))
    ap.add_argument("--skip-bench", action="store_true")
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    sd = ck.get("ema") or ck["model"]
    if "pair_bias.weight" in sd:
        w = sd["pair_bias.weight"].float()
        print(f"pair_bias.weight: shape={tuple(w.shape)} abs_mean={float(w.abs().mean()):.5f} abs_max={float(w.abs().max()):.5f}", flush=True)
    else:
        print("checkpoint has no pair_bias.weight", flush=True)

    # 1. Elo ablation: stripped pair_bias vs original checkpoint
    with tempfile.TemporaryDirectory() as td:
        nopb = os.path.join(td, "nopb.pt")
        ck2 = {
            "cfg": {**ck["cfg"], "pair_bias": False},
            "model": {k: v for k, v in sd.items() if not k.startswith("pair_bias.")},
        }
        torch.save(ck2, nopb)
        p_nopb = evalmod.SelfPlayPlayer(evalmod.load_selfplay(nopb, dev))
        p_orig = evalmod.SelfPlayPlayer(evalmod.load_selfplay(args.ckpt, dev))
        r = evalmod.play(p_nopb, p_orig, games=args.games, tables=args.tables,
                         teams=(args.teams_a, args.teams_b), device=dev)
        print(f"Elo ablation (nopb vs orig): {100 * r['score']:.1f}% +/- {100 * r['se']:.1f}% "
              f"({r['wins']}-{r['losses']}-{r['ties']} of {r['games']}, {r['seconds']} s)", flush=True)
        del p_nopb, p_orig
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    if args.skip_bench or dev.type != "cuda":
        return

    # 2. GPU forward+backward speed: pair_bias=True vs pair_bias=False (FlashAttention)
    print("\nGPU forward+backward speed (bfloat16, torch.compile):", flush=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    for pb in (True, False):
        for bs in (2048, 4096):
            try:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(dev)
                m = LoxiasModel(LoxiasConfig(pair_bias=pb)).to(dev)
                fn = torch.compile(lambda ids, fl, leg: m(ids, fl, leg, features=True), dynamic=False)
                ids = torch.randint(0, 8, (bs, 78), dtype=torch.int16, device=dev)
                fl = torch.randn(bs, 526, device=dev)
                leg = torch.ones(bs, 9, dtype=torch.uint8, device=dev)
                for _ in range(3):
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        lg, v, x = fn(ids, fl, leg)
                        (lg.sum() + v.sum() + x.sum()).backward()
                    m.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                t0 = time.time()
                iters = 15
                for _ in range(iters):
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        lg, v, x = fn(ids, fl, leg)
                        (lg.sum() + v.sum() + x.sum()).backward()
                    m.zero_grad(set_to_none=True)
                torch.cuda.synchronize()
                dt = (time.time() - t0) / iters
                peak = torch.cuda.max_memory_allocated(dev) / 2**30
                print(f"  pair_bias={str(pb):5s} bs={bs:4d}: {dt * 1000:6.1f} ms/batch  ({bs / dt:9,.0f} dec/s)  peak={peak:.2f} GiB", flush=True)
                del m, fn, ids, fl, leg
            except Exception as e:  # noqa: BLE001
                print(f"  pair_bias={str(pb):5s} bs={bs:4d}: FAILED ({type(e).__name__}: {str(e)[:120]})", flush=True)
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
