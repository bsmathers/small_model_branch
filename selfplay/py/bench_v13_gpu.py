"""Pure-BF16 RTX 3090 systems profiler for OakRby5Model (100% identical math, BF16+FP32-accum ONLY).

Measures exact ms/batch, projected 860k-row iter time, and peak VRAM across:
  1. Component breakdown: pure-physics features vs token MLPs+GRU vs 6x OakSwiGLUBlock vs full fwd vs policy_only
  2. Pure-BF16 compile/kernel options:
       - bf16 default (current baseline)
       - bf16 max-autotune-no-cudagraphs
       - bf16 SDPA (manual_attn=False) default & max-autotune
       - bf16 B=8192 default & max-autotune

Usage on Vast (takes ~60s, does NOT touch any checkpoints):
  python selfplay/py/bench_v13_gpu.py --ckpt /root/work/v13_oak_v4_midgame/rl/ema_4000.pt
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import FLOAT_SPLITS, ID_SPLITS  # noqa: E402
from oak_rby5_model import OakRby5Config, OakRby5Model, _safe_policy_probs  # noqa: E402

IDS_DIM = sum(v for _, v in ID_SPLITS)
FLOATS_DIM = sum(v for _, v in FLOAT_SPLITS)


def make_inputs(B: int, seq_len: int, hist_d: int, device: torch.device, seed: int = 42):
    g = torch.Generator().manual_seed(seed)
    ids = torch.zeros(B, IDS_DIM, dtype=torch.int16)
    floats = torch.zeros(B, FLOATS_DIM, dtype=torch.float16)
    legal = torch.zeros(B, 9, dtype=torch.uint8)
    ids[:, 0:6] = torch.randint(1, 150, (B, 6), generator=g, dtype=torch.int16)
    ids[:, 6:12] = torch.randint(0, 6, (B, 6), generator=g, dtype=torch.int16)
    ids[:, 12:36] = torch.randint(1, 165, (B, 24), generator=g, dtype=torch.int16)
    ids[:, 36:42] = torch.randint(1, 150, (B, 6), generator=g, dtype=torch.int16)
    ids[:, 42:48] = torch.randint(0, 6, (B, 6), generator=g, dtype=torch.int16)
    ids[:, 48:72] = torch.randint(1, 165, (B, 24), generator=g, dtype=torch.int16)
    ids[:, 72:78] = torch.randint(0, 10, (B, 6), generator=g, dtype=torch.int16)
    fl32 = torch.zeros(B, FLOATS_DIM, dtype=torch.float32)
    for s in range(6):
        fl32[:, s * 10] = torch.rand(B, generator=g) * 0.8 + 0.2
        fl32[:, s * 10 + 6 : s * 10 + 10] = torch.rand(B, 4, generator=g) * 0.9 + 0.1
        off = 60 + s * 7
        fl32[:, off] = 1.0
        fl32[:, off + 1] = torch.rand(B, generator=g) * 0.8 + 0.2
        fl32[:, off + 2] = 1.0 if s == 0 else 0.0
    fl32[:, 175:592] = torch.rand(B, 592 - 175, generator=g) * 0.6
    floats.copy_(fl32.half())
    legal[:, :8] = 1
    action = torch.randint(0, 8, (B,), generator=g, dtype=torch.int16)
    _, slp, _ = _safe_policy_probs(torch.randn(B, 9, generator=g), legal > 0)
    adv = torch.randn(B, generator=g) * 0.25
    tgt_v = F.softmax(torch.randn(B, 3, generator=g), dim=-1)
    q_tgt = torch.rand(B, generator=g)
    row_w = (torch.rand(B, generator=g) > 0.5).float()
    val_w = torch.ones(B, dtype=torch.float32)
    h_in = torch.randn(B // seq_len, hist_d, generator=g, dtype=torch.float16) if hist_d > 0 else None
    return {
        "ids": ids.to(device),
        "floats": floats.to(device),
        "legal": legal.to(device),
        "action": action.to(device),
        "slp": slp.to(device),
        "ref_slp": slp.half().to(device),
        "adv": adv.to(device),
        "tgt_v": tgt_v.to(device),
        "q_tgt": q_tgt.to(device),
        "row_w": row_w.to(device),
        "val_w": val_w.to(device),
        "h_in": h_in.to(device) if h_in is not None else None,
    }


def _sync(device: torch.device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def bench_fn(fn, device: torch.device, warmup: int = 3, iters: int = 12) -> tuple[float, float]:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    for _ in range(warmup):
        fn()
    _sync(device)
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    _sync(device)
    dt_ms = 1000.0 * (time.perf_counter() - t0) / iters
    mem_gb = (torch.cuda.max_memory_allocated(device) / (1024 ** 3)) if device.type == "cuda" else 0.0
    return dt_ms, mem_gb


def run_step_bf16(model, ids, floats, legal_u8, action, slp, ref_slp, adv, tgt_v, q_tgt, row_w, val_w, h_in, seq_len: int):
    legal = legal_u8 > 0
    amp = ids.device.type == "cuda"
    with torch.autocast(ids.device.type, dtype=torch.bfloat16, enabled=amp):
        logits, val_logits, q_taken = model(
            ids, floats.bfloat16() if amp else floats.float(), legal_u8,
            with_q=True, taken_action=action, return_aux=False, hard_mask=False,
            h_in=h_in, seq_len=seq_len,
        )
    _, safe_logp, p = _safe_policy_probs(logits, legal)
    w = row_w.float()
    wn = (w / w.mean().clamp_min(1e-6)) * (w.sum() > 1e-6).float()
    wv = val_w.float()
    wn_v = wv / wv.mean().clamp_min(1e-6)
    a_col = action.long().unsqueeze(1)
    ratio = torch.exp((safe_logp.gather(1, a_col).squeeze(1) - slp.gather(1, a_col).squeeze(1)).clamp(-10.0, 10.0))
    A = adv.float()
    surr = torch.min(A * ratio, A * torch.clamp(ratio, 0.8, 1.2))
    surr = torch.where(A < 0.0, torch.maximum(surr, 3.0 * A), surr)
    pol_l = -(surr * wn).mean()
    kl_d = ((p * (safe_logp - slp)).sum(-1) * wn).mean()
    kl_r = ((p * (safe_logp - ref_slp.float())).sum(-1) * wn).mean()
    val_l = (-(tgt_v * F.log_softmax(val_logits.float(), dim=-1)).sum(-1) * wn_v).mean()
    q_l = (F.binary_cross_entropy_with_logits(q_taken.float(), q_tgt, reduction="none") * wn_v).mean()
    return pol_l + val_l + q_l + 0.10 * kl_d + 0.02 * kl_r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--iters", type=int, default=12)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    device = torch.device(args.device)
    amp = device.type == "cuda"
    if amp:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        print(f"GPU: {torch.cuda.get_device_name(device)} | PyTorch {torch.__version__} | STRICT BF16 ONLY")

    if args.ckpt and os.path.isfile(args.ckpt):
        ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        cfg = OakRby5Config(**ck["cfg"])
        model = OakRby5Model(cfg).to(device)
        model.load_state_dict(ck.get("ema") or ck["model"])
    else:
        cfg = OakRby5Config(
            d=512, layers=6, heads=8, ff=1024, emb=64, pair_bias=True,
            extra_obs_v2=True, hist_gru_d=128, q_head=True, pp_aux=False, belief_head=False,
        )
        model = OakRby5Model(cfg).to(device)

    B = 128 if args.quick else 4096
    seq_len = 8
    N_ITER = 860_000
    inp = make_inputs(B, seq_len, cfg.hist_gru_d, device)
    iters = 2 if args.quick else args.iters
    warmup = 1 if args.quick else 4

    print(f"\n=== 1. STRICT BF16 COMPONENT BREAKDOWN (compiled, B={B}) ===")
    model.eval()
    with torch.no_grad():
        def _enc():
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                return model._encode_tokens(
                    inp["ids"], inp["floats"].bfloat16() if amp else inp["floats"].float(),
                    inp["legal"], h_in=inp["h_in"], seq_len=seq_len,
                )
        x0, bias0, _, _ = _enc()

        def _blks():
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                x = x0
                for blk in model.blocks:
                    x = blk(x, bias0)
                return x

        def _full_fwd():
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                return model(
                    inp["ids"], inp["floats"].bfloat16() if amp else inp["floats"].float(),
                    inp["legal"], with_q=True, hard_mask=False, h_in=inp["h_in"], seq_len=seq_len,
                )

        def _pol_fwd():
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                return model(
                    inp["ids"], inp["floats"].bfloat16() if amp else inp["floats"].float(),
                    inp["legal"], policy_only=True, hard_mask=False, h_in=inp["h_in"], seq_len=seq_len,
                )

        enc_c = torch.compile(_enc) if amp else _enc
        blks_c = torch.compile(_blks) if amp else _blks
        fwd_c = torch.compile(_full_fwd) if amp else _full_fwd
        pol_c = torch.compile(_pol_fwd) if amp else _pol_fwd

        for name, fn in [("_encode_tokens", enc_c), ("6x OakSwiGLUBlock", blks_c), ("full_fwd (act)", fwd_c), ("policy_only (ref)", pol_c)]:
            ms, mem = bench_fn(fn, device, warmup=warmup, iters=iters)
            proj = (ms / 1000.0) * (N_ITER / B)
            print(f"  {name:22s}: {ms:6.2f} ms/batch | proj 860k = {proj:5.2f} s | mem {mem:4.1f} GiB")

    print(f"\n=== 2. STRICT BF16 KERNEL / COMPILE / BATCH SWEEP (100% IDENTICAL MATH) ===")
    configs = [
        ("bf16 default B=4096", "default", True, B),
        ("bf16 autotune B=4096", "max-autotune-no-cudagraphs", True, B),
        ("bf16 sdpa default B=4096", "default", False, B),
        ("bf16 sdpa autotune B=4096", "max-autotune-no-cudagraphs", False, B),
    ]
    if not args.quick and amp:
        configs.extend([
            ("bf16 default B=8192", "default", True, 8192),
            ("bf16 autotune B=8192", "max-autotune-no-cudagraphs", True, 8192),
        ])

    for label, mode, man_attn, b_cur in configs:
        for blk in model.blocks:
            blk.manual_attn = man_attn
        inp_c = inp if b_cur == B else make_inputs(b_cur, seq_len, cfg.hist_gru_d, device)

        def _fwd(m=model, ic=inp_c):
            with torch.no_grad(), torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                return m(
                    ic["ids"], ic["floats"].bfloat16() if amp else ic["floats"].float(),
                    ic["legal"], with_q=True, hard_mask=False, h_in=ic["h_in"], seq_len=seq_len,
                )

        def _step(m, ids, floats, legal, action, slp, ref_slp, adv, tgt_v, q_tgt, row_w, val_w, h_in):
            return run_step_bf16(m, ids, floats, legal, action, slp, ref_slp, adv, tgt_v, q_tgt, row_w, val_w, h_in, seq_len)

        try:
            fwd_fn = torch.compile(_fwd, mode=mode) if amp else _fwd
            step_fn = torch.compile(_step, mode=mode) if amp else _step

            model.eval()
            fwd_ms, _ = bench_fn(fwd_fn, device, warmup=warmup, iters=iters)

            model.train()
            def _bwd_call():
                model.zero_grad(set_to_none=True)
                loss = step_fn(
                    model, inp_c["ids"], inp_c["floats"], inp_c["legal"], inp_c["action"],
                    inp_c["slp"], inp_c["ref_slp"], inp_c["adv"], inp_c["tgt_v"], inp_c["q_tgt"],
                    inp_c["row_w"], inp_c["val_w"], inp_c["h_in"],
                )
                loss.backward()

            bwd_ms, mem_gb = bench_fn(_bwd_call, device, warmup=warmup, iters=iters)
            proj_fwd = (fwd_ms / 1000.0) * (N_ITER / b_cur)
            proj_bwd = (bwd_ms / 1000.0) * (N_ITER / b_cur)
            proj_tot = 2.0 * proj_fwd + proj_bwd
            print(
                f"  {label:28s}: fwd={fwd_ms:6.2f}ms ({proj_fwd:4.1f}s) | bwd={bwd_ms:6.2f}ms ({proj_bwd:4.1f}s) "
                f"| 2fwd+bwd={proj_tot:5.1f}s | mem={mem_gb:4.1f}G"
            )
        except Exception as e:
            print(f"  {label:28s}: FAILED ({type(e).__name__}: {e})")


if __name__ == "__main__":
    main()
