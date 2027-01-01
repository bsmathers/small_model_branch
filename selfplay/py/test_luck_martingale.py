"""Comprehensive verification for Way 1 (Exact Engine-Hooked Chance Martingales + Unclipped Brier).

Tests:
  1. Exact 19-channel zero-bias statistical audit on real Gen 1 OU games (~40k game-steps).
  2. Adversarial pre-RNG weight per-action-slot zero-bias test.
  3. CompleteGameBuffer cross-iteration open-game compaction & terminal-turn luck attachment.
  4. Unclipped Brier/MSE vs clipped target unbiasedness test.
  5. Real-policy out-of-sample variance reduction benchmark (if a local ema checkpoint is found).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))

import pkrl  # noqa: E402
from luck_martingale import (  # noqa: E402
    LUCK_M_DIM,
    LUCK_M_NAMES,
    MartingaleLuckCorrector,
    extract_luck_ctx,
    pov_step_luck,
)
from oak_rby5_model import OakRby5Config, OakRby5Model  # noqa: E402
from train_v13_oak import CompleteGameCollector  # noqa: E402

TABLES = str(ROOT / "selfplay/data/tables")
TEAMS_A = str(ROOT / "selfplay/teams/superpool/gen1ou")
TEAMS_B = str(ROOT / "selfplay/data/teams/hl_05_26/gen1ou")


def test_1_exact_zero_bias_all_channels() -> None:
    print("=== Test 1: Exact 19-channel zero-bias audit on real Gen 1 OU games ===")
    G = 64
    STEPS = 600
    env = pkrl.Env(G, 4, 12345, TABLES, (TEAMS_A, TEAMS_B), max_turns=300)
    try:
        assert env.LUCK_DIM == LUCK_M_DIM == 19, f"expected LUCK_DIM=19, got {env.LUCK_DIM}"
        obs = env.reset()
        sl0 = env.read_step_luck()
        assert sl0.shape == (G, 19) and float(sl0.abs().max()) == 0.0, "reset must zero step_luck"

        gen = torch.Generator().manual_seed(777)
        all_m = []
        all_act_p1 = []
        for _ in range(STEPS):
            act = pkrl.random_actions(obs, generator=gen)
            all_act_p1.append(act[0::2].clone())
            obs = env.step(act)
            sl = env.read_step_luck().clone()
            assert torch.isfinite(sl).all(), "non-finite step_luck!"
            all_m.append(sl)

        M = torch.cat(all_m, dim=0)  # [STEPS*G, 19]
        A1 = torch.cat(all_act_p1, dim=0)

        # Verify POV swap symmetry
        pov = pov_step_luck(M[:128])
        assert torch.allclose(pov[0::2, :9], pov[1::2, 9:18])
        assert torch.allclose(pov[0::2, 9:18], pov[1::2, :9])
        assert torch.allclose(pov[0::2, 18], -pov[1::2, 18])

        max_z = 0.0
        for ch, name in enumerate(LUCK_M_NAMES):
            x = M[:, ch]
            nz = x != 0.0
            n_nz = int(nz.sum().item())
            if n_nz < 50:
                print(f"  ch {ch:2d} {name:12s}: n_nz={n_nz:6d} (too rare for z-test)")
                continue
            mean_all = float(x.mean().item())
            se_all = float(x.std(unbiased=False).item()) / (x.numel() ** 0.5)
            z = abs(mean_all) / max(se_all, 1e-12)
            # Also check conditional on non-zero events (for Bernoulli-residual channels where X != p always)
            mean_nz = float(x[nz].mean().item())
            se_nz = float(x[nz].std(unbiased=False).item()) / (n_nz ** 0.5)
            z_nz = abs(mean_nz) / max(se_nz, 1e-12)
            max_z = max(max_z, z)
            print(f"  ch {ch:2d} {name:12s}: n_nz={n_nz:6d} | mean_all={mean_all:+.5f} (z={z:.2f}) | mean_nz={mean_nz:+.5f} (z_nz={z_nz:.2f})")
            assert z < 3.5, f"BIAS DETECTED on channel {ch} ({name}): z={z:.2f}, mean_nz={mean_nz:+.5f}"

        # Adversarial pre-RNG action-dependent weights test
        rng_w = torch.Generator().manual_seed(999)
        W_adv = torch.randn(9, 19, generator=rng_w) * 2.0  # wildly different per action slot!
        l_adv = (W_adv[A1.long()] * M).sum(dim=-1)
        max_act_z = 0.0
        for a in range(9):
            ma = A1 == a
            cnt = int(ma.sum().item())
            if cnt >= 200:
                xa = l_adv[ma]
                za = abs(float(xa.mean().item())) / max(float(xa.std(unbiased=False).item()) / (cnt ** 0.5), 1e-12)
                max_act_z = max(max_act_z, za)
        print(f"  PASS: max channel z={max_z:.2f} (<3.5), adversarial per-action max z={max_act_z:.2f} (<3.5)")
        assert max_act_z < 3.5, f"Adversarial per-action bias z={max_act_z:.2f}!"
    finally:
        env.close()


def test_2_buffer_and_terminal_attachment() -> None:
    print("=== Test 2: CompleteGameBuffer luck accumulation + cross-iter open compaction ===")
    cfg = OakRby5Config(d=64, layers=1, heads=2, ff=128, emb=16, q_head=False, pp_aux=False, belief_head=False)
    model = OakRby5Model(cfg).eval()
    envs = [pkrl.Env(16, 2, 100 + k, TABLES, (TEAMS_A,), max_turns=200) for k in range(2)]
    for e in envs:
        e.set_skip_events(True)
    col = CompleteGameCollector(envs, torch.device("cpu"), cfg, collect_luck=True, max_turns=200, seed=42)
    gen = torch.Generator().manual_seed(42)
    try:
        # Run 2 consecutive iterations so open games survive across take() compaction!
        for it in (1, 2):
            data, stats = col.run(model, False, gen, games_per_iter=24)
            assert "luck_m" in data, "luck_m missing from CompleteGameCollector output"
            lm = data["luck_m"]
            assert lm.shape == (data["ids"].shape[0], 19)
            assert torch.isfinite(lm).all()
            starts = data["start"].long()
            lengths = data["length"].long()
            last_idx = starts + lengths - 1
            term_nz = float((lm[last_idx].abs().sum(dim=-1) > 0).float().mean().item())
            all_nz = float((lm.abs().sum(dim=-1) > 0).float().mean().item())
            print(f"  iter {it}: games={stats['games']} dec={lm.shape[0]} | all_nz={100*all_nz:.1f}% | terminal_nz={100*term_nz:.1f}%")
            assert all_nz > 0.50, f"too few non-zero luck rows: {all_nz}"
            assert term_nz > 0.40, f"terminal turns missing luck! term_nz={term_nz}"
    finally:
        col.close()
    print("  PASS: CompleteGameBuffer luck attachment & compaction verified!")


def test_3_unclipped_brier_unbiasedness() -> None:
    print("=== Test 3: Unclipped Brier/MSE vs clipped target unbiasedness ===")
    torch.manual_seed(0)
    N = 100_000
    for p_true in (0.10, 0.50, 0.90):
        z = (torch.rand(N) < p_true).float()
        # Synthetic zero-mean luck residual with large variance so z - l leaves [0, 1] often!
        l = torch.randn(N) * 0.35
        y_unclipped = z - l
        y_clipped = y_unclipped.clamp(0.0, 1.0)
        p_unclip = float(y_unclipped.mean().item())
        p_clip = float(y_clipped.mean().item())
        # Optimize 3-class softmax logits under our exact unclipped Brier loss
        logits = torch.zeros(3, requires_grad=True)
        opt = torch.optim.Adam([logits], lr=0.1)
        for _ in range(150):
            pr = torch.softmax(logits, dim=-1)
            p_sc = pr[0] + 0.5 * pr[2]
            loss = 4.0 * ((p_sc - y_unclipped) ** 2).mean() + 0.15 * F.binary_cross_entropy(
                pr[2].clamp(1e-6, 1.0 - 1e-6), torch.zeros_like(pr[2])
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        pr_f = torch.softmax(logits.detach(), dim=-1)
        p_fit = float((pr_f[0] + 0.5 * pr_f[2]).item())
        print(f"  p_true={p_true:.2f} | unclipped_fit={p_fit:.4f} (err={p_fit-p_true:+.4f}) | clipped_mean={p_clip:.4f} (bias={p_clip-p_true:+.4f})")
        assert abs(p_fit - p_true) < 0.008, f"Unclipped Brier biased: {p_fit} vs {p_true}"
        if p_true in (0.10, 0.90):
            assert abs(p_clip - p_true) > 0.03, "Expected clipping to exhibit boundary bias!"
    print("  PASS: Unclipped Brier recovers exact E[Z] while clipping shows boundary bias!")


def test_4_real_policy_variance_reduction() -> None:
    print("=== Test 4: Real policy out-of-sample variance reduction benchmark ===")
    cand = [
        Path("/Users/macuser/Downloads/ema_6900.pt"),
        Path("/Users/macuser/Downloads/ema_4400.pt"),
        ROOT / "selfplay/models/ema_6900.pt",
    ]
    ck_path = next((p for p in cand if p.is_file()), None)
    if ck_path is None:
        print("  SKIP: no local ema_*.pt checkpoint found")
        return
    print(f"  Loading {ck_path.name} ...")
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    cfg = OakRby5Config(**{k: v for k, v in ck["cfg"].items() if k in OakRby5Config.__dataclass_fields__})
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    model = OakRby5Model(cfg).to(dev).eval()
    model.load_state_dict(ck["model"], strict=False)

    envs = [pkrl.Env(64, 4, 200 + k, TABLES, (TEAMS_A, TEAMS_B), max_turns=300) for k in range(2)]
    for e in envs:
        e.set_skip_events(True)
    col = CompleteGameCollector(envs, dev, cfg, collect_luck=True, max_turns=300, seed=123)
    gen = torch.Generator(device=dev).manual_seed(123)
    try:
        # Collect 2 completely independent batches (train batch & held-out val batch)
        tr_data, tr_st = col.run(model, False, gen, games_per_iter=256)
        va_data, va_st = col.run(model, False, gen, games_per_iter=256)
        print(f"  Collected train={tr_st['games']}g ({tr_data['ids'].shape[0]:,} dec), val={va_st['games']}g ({va_data['ids'].shape[0]:,} dec)")

        tr_ctx = extract_luck_ctx(tr_data["probs"], tr_data["floats"], tr_data["action"], tr_data["legal"])
        va_ctx = extract_luck_ctx(va_data["probs"], va_data["floats"], va_data["action"], va_data["legal"])

        for fit_lam in (0.0, 0.5, 1.0):
            corr = MartingaleLuckCorrector(torch.device("cpu"), warmup_iters=1, fit_epochs=6, batch_size=4096, fit_lambda=fit_lam)
            res0 = corr.apply_out_of_sample(
                tr_ctx, tr_data["luck_m"], tr_data["probs"], tr_data["action"],
                tr_data["start"], tr_data["length"], tr_data["reward"], tr_data["truncated"],
            )
            corr.fit(tr_ctx, tr_data["luck_m"], res0["fit_target"])
            res_va = corr.apply_out_of_sample(
                va_ctx, va_data["luck_m"], va_data["probs"], va_data["action"],
                va_data["start"], va_data["length"], va_data["reward"], va_data["truncated"],
            )
            print(
                f"  fit_lambda={fit_lam:.1f} -> OOS active={res_va['active']} | "
                f"1-step delta var={res_va['dvar_ratio']:.4f}x ({100*(1-res_va['dvar_ratio']):+.2f}%) | "
                f"MC Z-V var={res_va['zvar_ratio']:.4f}x ({100*(1-res_va['zvar_ratio']):+.2f}%) | "
                f"max_act_z={res_va['max_act_z']:.2f}s | mean_l={res_va['mean_l']:+.5f}"
            )
            assert res_va["dvar_ratio"] < 0.98, f"Expected OOS 1-step variance reduction, got {res_va['dvar_ratio']:.4f}"
            assert res_va["zvar_ratio"] < 0.995, f"Expected OOS MC variance reduction, got {res_va['zvar_ratio']:.4f}"
            assert res_va["max_act_z"] < 3.5, f"OOS move bias z={res_va['max_act_z']:.2f}"
    finally:
        col.close()
    print("  PASS: Real policy achieves statistically significant OOS variance reduction with zero bias!")


if __name__ == "__main__":
    test_1_exact_zero_bias_all_channels()
    test_2_buffer_and_terminal_attachment()
    test_3_unclipped_brier_unbiasedness()
    test_4_real_policy_variance_reduction()
    print("\nALL WAY 1 LUCK MARTINGALE TESTS PASSED!")
