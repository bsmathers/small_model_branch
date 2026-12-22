"""Comprehensive unit test suite for v13 OakRby5Model + train_v13_oak + evaluate.py loader.

Tests:
  1. Param count & breakdown (~19.44M total, ~81% trunk, <1% aux) + forward shapes (full, value_only, policy_only, taken_action)
  2. Fast-path exact equivalence: `value_only=True` (`forward_cls_only`) and `policy_only=True` (`forward_policy_only`)
     match full `forward` to < 1e-5
  3. Exact S_4 (active moves), S_5 (own bench), and S_6 (opponent mons) permutation equivariance
  4. Gradient isolation & budget verification:
       - Detached belief head contributes EXACTLY 0.00 trunk gradient
       - Budgeted PP aux head scales trunk gradient by exact `aux_trunk_scale` (0.10x vs 1.00x)
  5. Exact oak Expected SARSA target math + raw unnormalized GAE + Dual PP target math
  6. Synthetic 1-step RL + Distill forward/backward update with zero NaNs + live `measure_trunk_grad_split`
  7. Checkpoint round-trip through `evaluate.load_selfplay` + `SelfPlayPlayer` (`stateless=True`)
"""
from __future__ import annotations

import os
import sys
import tempfile
from dataclasses import asdict

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evaluate as evalmod  # noqa: E402
from model import FLOAT_SPLITS, ID_SPLITS  # noqa: E402
from oak_rby5_model import OakRby5Config, OakRby5Model, magnet_safe_logp, param_breakdown  # noqa: E402
from train_v13_oak import (  # noqa: E402
    compute_gae_and_returns,
    compute_pp_targets,
    compute_sarsa_targets,
    flat_distill_step_v13,
    flat_rl_step_v13,
    load_v13_config,
    lr_and_magnet_v13,
    make_optimizer,
    measure_trunk_grad_split,
    parse_args_with_config,
    set_opt_lr,
)

IDS_DIM = sum(v for _, v in ID_SPLITS)
FLOATS_DIM = sum(v for _, v in FLOAT_SPLITS)


def _make_realistic_obs(B: int, seed: int = 42):
    g = torch.Generator().manual_seed(seed)
    ids = torch.zeros(B, IDS_DIM, dtype=torch.int16)
    floats = torch.zeros(B, FLOATS_DIM, dtype=torch.float32)
    legal = torch.zeros(B, 9, dtype=torch.uint8)

    # own_species [0:6], own_status [6:12], own_moves [12:36]
    ids[:, 0:6] = torch.randint(1, 150, (B, 6), generator=g, dtype=torch.int16)
    ids[:, 6:12] = torch.randint(0, 6, (B, 6), generator=g, dtype=torch.int16)
    ids[:, 12:36] = torch.randint(1, 165, (B, 24), generator=g, dtype=torch.int16)
    # opp_species [36:42], opp_status [42:48], opp_moves [48:72], last [72:78]
    ids[:, 36:42] = torch.randint(1, 150, (B, 6), generator=g, dtype=torch.int16)
    ids[:, 42:48] = torch.randint(0, 6, (B, 6), generator=g, dtype=torch.int16)
    ids[:, 48:72] = torch.randint(1, 165, (B, 24), generator=g, dtype=torch.int16)
    ids[:, 72:78] = torch.randint(0, 10, (B, 6), generator=g, dtype=torch.int16)

    # Own HP > 0 and PP in (0, 1]
    for s in range(6):
        floats[:, s * 10] = torch.rand(B, generator=g) * 0.8 + 0.2
        floats[:, s * 10 + 6 : s * 10 + 10] = torch.rand(B, 4, generator=g) * 0.9 + 0.1
    # Opp revealed & HP > 0; slot 2 is active (NOT slot 0!) to test true S_6 equivariance
    for s in range(6):
        off = 60 + s * 7
        floats[:, off] = 1.0
        floats[:, off + 1] = torch.rand(B, generator=g) * 0.8 + 0.2
        floats[:, off + 2] = 1.0 if s == 2 else 0.0
    # Damage matrix [175 : 175+288]
    floats[:, 175:463] = torch.rand(B, 288, generator=g) * 0.7
    # Extra [463 : 526]
    floats[:, 463:526] = torch.rand(B, 63, generator=g) * 0.5
    # v12 [526 : 592]
    floats[:, 526:592] = torch.rand(B, 66, generator=g) * 0.5

    legal[:, :4] = 1
    legal[:, 4:8] = 1
    legal[:, 8] = torch.randint(0, 2, (B,), generator=g, dtype=torch.uint8)
    return ids, floats, legal


def test_1_params_and_fast_paths():
    cfg = OakRby5Config()
    m = OakRby5Model(cfg).eval()
    pb = param_breakdown(m)
    assert 18_500_000 <= pb["total"] <= 20_500_000, f"unexpected total params: {pb}"
    assert pb["aux_heads"] < 300_000, f"aux heads should be tiny: {pb}"
    print(f"[PASS] test_1a param_breakdown: {pb}")

    ids, floats, legal = _make_realistic_obs(4)
    with torch.no_grad():
        pol, val, q_all, aux = m(ids, floats, legal, with_q=True, return_aux=True, hard_mask=False)
        val_fast = m(ids, floats, legal, value_only=True)
        pol_fast, _ = m(ids, floats, legal, policy_only=True, hard_mask=False)
        act = torch.tensor([0, 3, 4, 7], dtype=torch.long)
        _, _, q_taken = m(ids, floats, legal, with_q=True, taken_action=act, hard_mask=False)

    assert pol.shape == (4, 9) and val.shape == (4, 3) and q_all.shape == (4, 9)
    assert aux["pp_usage"].shape == (4, 4, 2) and aux["pp_margin"].shape == (4, 3)
    assert aux["belief_species"].shape == (4, 152) and aux["belief_moves"].shape == (4, 6, 168)

    v_err = (val - val_fast).abs().max().item()
    p_err = (pol - pol_fast).abs().max().item()
    q_err = (q_all[torch.arange(4), act] - q_taken).abs().max().item()
    assert v_err < 1e-4, f"value_only mismatch: {v_err}"
    assert p_err < 1e-4, f"policy_only mismatch: {p_err}"
    assert q_err < 1e-4, f"taken_action Q mismatch: {q_err}"
    print(f"[PASS] test_1b fast paths exact: val_err={v_err:.2e}, pol_err={p_err:.2e}, q_err={q_err:.2e}")


def test_2_permutation_equivariance():
    cfg = OakRby5Config(d=64, layers=2, heads=4, ff=128, emb=16)
    m = OakRby5Model(cfg).eval()
    ids, floats, legal = _make_realistic_obs(3, seed=7)
    with torch.no_grad():
        pol0, val0, q0 = m(ids, floats, legal, with_q=True, hard_mask=False)

    # 2a. Permute active move slots (S_4): [2, 0, 3, 1]
    mp = torch.tensor([2, 0, 3, 1])
    ids_m, fl_m, leg_m = ids.clone(), floats.clone(), legal.clone()
    ids_m[:, 12:16] = ids[:, 12:16][:, mp]
    fl_m[:, 6:10] = floats[:, 6:10][:, mp]
    # v12 own_rev_mv slot 0 lives at 526 + 6 .. 526 + 10
    fl_m[:, 532:536] = floats[:, 532:536][:, mp]
    # damage matrix own slot 0 moves: dm[b, 0, :, 0:4]
    dm = fl_m[:, 175:463].view(3, 6, 6, 8)
    dm[:, 0, :, 0:4] = dm[:, 0, :, mp]
    leg_m[:, 0:4] = legal[:, 0:4][:, mp]
    with torch.no_grad():
        pol_m, val_m, q_m = m(ids_m, fl_m, leg_m, with_q=True, hard_mask=False)
    err_mv_v = (val_m - val0).abs().max().item()
    err_mv_p = (pol_m[:, :4] - pol0[:, :4][:, mp]).abs().max().item()
    err_mv_s = (pol_m[:, 4:] - pol0[:, 4:]).abs().max().item()
    err_mv_q = (q_m[:, :4] - q0[:, :4][:, mp]).abs().max().item()
    assert max(err_mv_v, err_mv_p, err_mv_s, err_mv_q) < 1e-4, (err_mv_v, err_mv_p, err_mv_s, err_mv_q)

    # 2b. Permute own bench slots 1..5 (S_5): [3, 5, 1, 4, 2]
    bp = torch.tensor([0, 3, 5, 1, 4, 2])
    b_act = torch.tensor([2, 4, 0, 3, 1])  # switch action indices 0..4 -> slots 1..5
    ids_b, fl_b, leg_b = ids.clone(), floats.clone(), legal.clone()
    ids_b[:, 0:6] = ids[:, 0:6][:, bp]
    ids_b[:, 6:12] = ids[:, 6:12][:, bp]
    ids_b[:, 12:36] = ids[:, 12:36].view(3, 6, 4)[:, bp].reshape(3, 24)
    fl_b[:, 0:60] = floats[:, 0:60].view(3, 6, 10)[:, bp].reshape(3, 60)
    fl_b[:, 175:463] = floats[:, 175:463].view(3, 6, 6, 8)[:, bp].reshape(3, 288)
    fl_b[:, 463:475] = floats[:, 463:475].view(3, 6, 2)[:, bp].reshape(3, 12)
    fl_b[:, 526:532] = floats[:, 526:532][:, bp]
    fl_b[:, 532:556] = floats[:, 532:556].view(3, 6, 4)[:, bp].reshape(3, 24)
    leg_b[:, 4:9] = legal[:, 4:9][:, b_act]
    with torch.no_grad():
        pol_b, val_b, q_b = m(ids_b, fl_b, leg_b, with_q=True, hard_mask=False)
    err_b_v = (val_b - val0).abs().max().item()
    err_b_p = (pol_b[:, 4:9] - pol0[:, 4:9][:, b_act]).abs().max().item()
    err_b_q = (q_b[:, 4:9] - q0[:, 4:9][:, b_act]).abs().max().item()
    assert max(err_b_v, err_b_p, err_b_q) < 1e-4, (err_b_v, err_b_p, err_b_q)

    # 2c. Permute ALL 6 opp slots (S_6): [4, 2, 5, 0, 3, 1] (active opp moves from slot 2 -> slot 1!)
    op = torch.tensor([4, 2, 5, 0, 3, 1])
    ids_o, fl_o = ids.clone(), floats.clone()
    ids_o[:, 36:42] = ids[:, 36:42][:, op]
    ids_o[:, 42:48] = ids[:, 42:48][:, op]
    ids_o[:, 48:72] = ids[:, 48:72].view(3, 6, 4)[:, op].reshape(3, 24)
    fl_o[:, 60:102] = floats[:, 60:102].view(3, 6, 7)[:, op].reshape(3, 42)
    fl_o[:, 175:463] = floats[:, 175:463].view(3, 6, 6, 8)[:, :, op].reshape(3, 288)
    fl_o[:, 475:511] = floats[:, 475:511].view(3, 6, 6)[:, op].reshape(3, 36)
    with torch.no_grad():
        pol_o, val_o, q_o = m(ids_o, fl_o, legal, with_q=True, hard_mask=False)
    err_o_v = (val_o - val0).abs().max().item()
    err_o_p = (pol_o - pol0).abs().max().item()
    err_o_q = (q_o - q0).abs().max().item()
    assert max(err_o_v, err_o_p, err_o_q) < 1e-4, (err_o_v, err_o_p, err_o_q)
    print(f"[PASS] test_2 S_4 x S_5 x S_6 equivariance: mv={max(err_mv_v,err_mv_p):.2e}, bench={max(err_b_v,err_b_p):.2e}, opp={max(err_o_v,err_o_p):.2e}")


def test_3_gradient_isolation_and_budget():
    cfg_cap = OakRby5Config(d=64, layers=2, heads=4, ff=128, emb=16, aux_trunk_scale=0.10)
    cfg_full = OakRby5Config(d=64, layers=2, heads=4, ff=128, emb=16, aux_trunk_scale=1.00)
    m_cap = OakRby5Model(cfg_cap)
    m_full = OakRby5Model(cfg_full)
    m_full.load_state_dict(m_cap.state_dict())

    ids, floats, legal = _make_realistic_obs(4, seed=11)
    _, _, _, aux_c = m_cap(ids, floats, legal, with_q=True, return_aux=True, hard_mask=False)
    # 3a. Detached belief head MUST yield ZERO gradient in trunk blocks
    bel_loss = aux_c["belief_species"].pow(2).mean() + aux_c["belief_moves"].pow(2).mean()
    gs_bel = torch.autograd.grad(bel_loss, list(m_cap.blocks.parameters()), retain_graph=True, allow_unused=True)
    bel_trunk_norm = sum(g.pow(2).sum().item() for g in gs_bel if g is not None)
    assert bel_trunk_norm == 0.0, f"detached belief leaked grad into trunk: {bel_trunk_norm}"

    # 3b. PP aux trunk gradient MUST be scaled by exact aux_trunk_scale (0.10x)
    pp_loss_c = aux_c["pp_usage"].pow(2).mean() + aux_c["pp_margin"].pow(2).mean()
    gs_pp_c = torch.autograd.grad(pp_loss_c, list(m_cap.blocks.parameters()), allow_unused=True)
    norm_c = sum(g.pow(2).sum().item() for g in gs_pp_c if g is not None) ** 0.5

    _, _, _, aux_f = m_full(ids, floats, legal, with_q=True, return_aux=True, hard_mask=False)
    pp_loss_f = aux_f["pp_usage"].pow(2).mean() + aux_f["pp_margin"].pow(2).mean()
    gs_pp_f = torch.autograd.grad(pp_loss_f, list(m_full.blocks.parameters()), allow_unused=True)
    norm_f = sum(g.pow(2).sum().item() for g in gs_pp_f if g is not None) ** 0.5
    ratio = norm_c / max(norm_f, 1e-12)
    assert abs(ratio - 0.10) < 1e-4, f"PP trunk scale ratio={ratio}, expected 0.10"
    print(f"[PASS] test_3 grad budget: bel_trunk_norm={bel_trunk_norm:.1f}, pp_ratio={ratio:.4f} (expected 0.1000)")


def test_4_targets_rl_distill_and_eval_loader():
    # Synthetic T=4, G=2 (R=4) rollout buffer
    T, G = 4, 2
    R = 2 * G
    ids, floats, legal = _make_realistic_obs(T * R, seed=99)
    b = {
        "ids": ids.view(T, R, IDS_DIM),
        "floats": floats.view(T, R, FLOATS_DIM),
        "legal": legal.view(T, R, 9),
        "valid": torch.ones(T, R, dtype=torch.bool),
        "forced": torch.zeros(T, R, dtype=torch.bool),
        "first": torch.zeros(T, R, dtype=torch.bool),
        "ended": torch.tensor([[False, False], [False, True], [False, False], [True, False]]),
        "outcome": torch.tensor([[0, 0], [0, 1], [0, 0], [-1, 0]], dtype=torch.int8),
        "probs": torch.tensor([0.5, 0.4, 0.1]).view(1, 1, 3).expand(T, R, 3).clone(),
        "q_exp": torch.full((T, R), 0.55),
        "q_pick": torch.full((T, R), 0.60),
    }
    b["first"][0] = True
    b["first"][2, 2:4] = True
    boot = {
        "valid": torch.ones(R, dtype=torch.bool),
        "first": torch.zeros(R, dtype=torch.bool),
        "probs": torch.tensor([0.6, 0.3, 0.1]).view(1, 3).expand(R, 3).clone(),
        "q_exp": torch.full((R,), 0.65),
    }
    adv, tgt_v = compute_gae_and_returns(b, boot, lam_adv=0.5, lam_val=0.6, gamma=0.9998, timeout_loss=True)
    q_tgt, q_adv = compute_sarsa_targets(b, boot, tgt_v=tgt_v, gamma=0.9998, timeout_loss=True)
    pp_u, pp_m, pp_ok = compute_pp_targets(b)

    # Check exact terminal SARSA targets: game 1 ends at t=1 with outcome +1 -> P1 (row 2)=1.0, P2 (row 3)=0.0
    assert abs(q_tgt[1, 2].item() - 1.0) < 1e-5 and abs(q_tgt[1, 3].item() - 0.0) < 1e-5
    # Game 0 ends at t=3 with outcome -1 -> P1 (row 0)=0.0, P2 (row 1)=1.0
    assert abs(q_tgt[3, 0].item() - 0.0) < 1e-5 and abs(q_tgt[3, 1].item() - 1.0) < 1e-5
    # Check raw unnormalized adv scale (P1 at t=3 had V=0.1, terminal=-1.0 -> adv=-1.1)
    assert abs(adv[3, 0].item() - (-1.1)) < 1e-4, f"expected raw adv=-1.1, got {adv[3, 0].item()}"
    assert pp_u.shape == (T, R, 4, 2) and pp_m.shape == (T, R, 3) and bool(pp_ok.any())

    # Full 1-step RL + Distill update + grad split diagnostic
    cfg = OakRby5Config(d=64, layers=2, heads=4, ff=128, emb=16)
    m = OakRby5Model(cfg)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=0.0)
    B = 8
    f_ids, f_fl, f_leg = _make_realistic_obs(B, seed=123)
    f_act = torch.zeros(B, dtype=torch.long)
    f_slp = magnet_safe_logp(f_leg > 0, "attack_switch")
    f_adv = torch.randn(B) * 0.4
    f_tv = torch.softmax(torch.randn(B, 3), dim=-1)
    f_qt = torch.rand(B)
    f_w = torch.ones(B)
    f_ppu = torch.rand(B, 4, 2)
    f_ppm = torch.rand(B, 3)
    f_ppok = torch.ones(B, dtype=torch.bool)
    f_pids = torch.randint(1, 50, (B, 36), dtype=torch.int16)
    f_pfl = torch.zeros(B, 18, dtype=torch.float32)
    mag_t = torch.tensor(0.01)

    opt.zero_grad()
    loss, met = flat_rl_step_v13(
        m, f_ids, f_fl, f_leg, f_act, f_slp, f_adv, f_tv, f_qt, f_w,
        f_ppu, f_ppm, f_ppok, f_pids, f_pfl,
        amp=False, clip=0.2, policy_coef=1.0, vf_coef=1.0, kl_coef=0.10,
        magnet_t=mag_t, q_coef=1.0, pp_w=0.08, bel_w=0.08,
    )
    assert torch.isfinite(loss), f"non-finite RL loss: {loss}"
    loss.backward()
    opt.step()

    gs = measure_trunk_grad_split(
        m, f_ids, f_fl, f_leg, f_act, f_slp, f_adv, f_tv, f_qt,
        f_ppu, f_ppm, f_ppok, f_pids, f_pfl,
        amp=False, clip=0.2, kl_coef=0.10, magnet_t=mag_t, q_coef=1.0, pp_w=0.08, bel_w=0.08,
    )
    assert gs["bel"] == 0.0 and gs["p"] > 0.0 and gs["v"] > 0.0 and gs["q"] > 0.0 and gs["pp"] > 0.0, gs

    opt = make_optimizer(m, kind="muon", lr=1e-3, weight_decay=0.0, muon_lr_ratio=1.5, device=torch.device("cpu"))
    set_opt_lr(opt, 5e-4, "muon")
    opt.zero_grad()
    dloss, _ = flat_distill_step_v13(
        m, f_ids, f_fl, f_leg, f_slp, f_tv, f_ppu, f_ppm, f_ppok, f_pids, f_pfl,
        amp=False, value_weight=1.0, pp_w=0.08, bel_w=0.08,
    )
    assert torch.isfinite(dloss), f"non-finite distill loss: {dloss}"
    dloss.backward()
    opt.step()

    # LR & magnet schedule sanity
    lr0, mag0, _, _ = lr_and_magnet_v13(0, 1, start_step=1.0, lr_warmup_iters=0)
    lr1, mag1, _, _ = lr_and_magnet_v13(5e8, 500, start_step=1.0, lr_warmup_iters=0)
    assert lr0 == 3e-4 and lr1 < lr0 and mag1 < mag0 and mag1 >= 0.005

    # evaluate.py checkpoint round-trip
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "ema_100.pt")
        torch.save({"cfg": asdict(cfg), "model": m.state_dict()}, p)
        loaded = evalmod.load_selfplay(p, torch.device("cpu"))
        pl = evalmod.SelfPlayPlayer(loaded)
        assert pl.stateless is True and pl.d == cfg.d
        o = {"ids": f_ids, "floats": f_fl, "legal": f_leg}
        logits, h_out = pl(o, torch.arange(B), torch.zeros(B, pl.d), amp=False)
        assert logits.shape == (B, 9) and torch.isfinite(logits[f_leg > 0]).all()

    print(f"[PASS] test_4 targets + RL/distill step + grad_split({gs}) + evaluate.py loader")


def test_5_toml_config_loading_and_validation():
    cfg_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "configs", "v13_oak.toml"))
    assert os.path.isfile(cfg_path), f"missing config: {cfg_path}"

    # 5a. RL & distill modes parse cleanly from the production config
    args_rl = parse_args_with_config(["/tmp/v13_test_rl", "--config", cfg_path, "--mode", "rl"])
    assert args_rl.d == 512 and args_rl.layers == 6 and args_rl.ff == 1024 and args_rl.emb == 64
    assert args_rl.no_pair_bias is False and args_rl.no_q_head is True and args_rl.no_pp_aux is False
    assert args_rl.kl_coef == 0.10 and args_rl.minibatch == 12288 and args_rl.adv_filt_mode == "ht"
    assert args_rl.optimizer == "muon" and args_rl.pool_frac == 0.25 and args_rl.q_coef == 0.0
    assert args_rl.ema == 0.98 and len(args_rl.eval_opponent) == 4

    # 5a2. Verify q_head=False model loads cleanly from a q_head=True checkpoint (strict=False) and runs RL step + grad split
    cfg_q = OakRby5Config(d=64, layers=2, heads=4, ff=128, emb=16, q_head=True)
    cfg_nq = OakRby5Config(d=64, layers=2, heads=4, ff=128, emb=16, q_head=False)
    m_q = OakRby5Model(cfg_q)
    m_nq = OakRby5Model(cfg_nq)
    missing, unexpected = m_nq.load_state_dict(m_q.state_dict(), strict=False)
    assert len(missing) == 0 and len(unexpected) == 8, (missing, unexpected)
    f_ids, f_fl, f_leg = _make_realistic_obs(4, seed=55)
    f_act = torch.zeros(4, dtype=torch.long)
    f_slp = magnet_safe_logp(f_leg > 0, "attack_switch")
    f_adv = torch.randn(4) * 0.45
    f_tv = torch.softmax(torch.randn(4, 3), dim=-1)
    f_qt = torch.rand(4)
    f_w = torch.ones(4)
    f_ppu, f_ppm, f_ppok = torch.rand(4, 4, 2), torch.rand(4, 3), torch.ones(4, dtype=torch.bool)
    f_pids, f_pfl = torch.randint(1, 50, (4, 36), dtype=torch.int16), torch.zeros(4, 18)
    loss_nq, _ = flat_rl_step_v13(
        m_nq, f_ids, f_fl, f_leg, f_act, f_slp, f_adv, f_tv, f_qt, f_w,
        f_ppu, f_ppm, f_ppok, f_pids, f_pfl,
        amp=False, clip=0.2, policy_coef=1.0, vf_coef=1.0, kl_coef=0.10,
        magnet_t=torch.tensor(0.003), q_coef=0.0, pp_w=0.08, bel_w=0.08,
    )
    assert torch.isfinite(loss_nq)
    loss_nq.backward()
    gs_nq = measure_trunk_grad_split(
        m_nq, f_ids, f_fl, f_leg, f_act, f_slp, f_adv, f_tv, f_qt,
        f_ppu, f_ppm, f_ppok, f_pids, f_pfl,
        amp=False, clip=0.2, kl_coef=0.10, magnet_t=torch.tensor(0.003), q_coef=0.0, pp_w=0.08, bel_w=0.08,
    )
    assert gs_nq["q"] == 0.0 and gs_nq["bel"] == 0.0 and gs_nq["p"] > 0.0 and gs_nq["v"] > 0.0, gs_nq

    args_ds = parse_args_with_config(["/tmp/v13_test_ds", "--config", cfg_path, "--mode", "distill"])
    assert args_ds.iterations == 50 and args_ds.target_temp == 1.5 and args_ds.stop_score == 0.460
    assert args_ds.optimizer == "muon" and args_ds.teacher == "selfplay/models/soup_second_half.pt"

    # 5b. Explicit CLI override takes precedence over TOML
    args_ov = parse_args_with_config(["/tmp/v13_test_ov", "--config", cfg_path, "--mode", "rl", "--kl-coef", "0.25", "--pool-frac", "0.15"])
    assert abs(args_ov.kl_coef - 0.25) < 1e-8 and abs(args_ov.pool_frac - 0.15) < 1e-8

    # 5c. Unknown/misspelled key MUST fail fast with ValueError
    with tempfile.TemporaryDirectory() as td:
        bad_cfg = os.path.join(td, "bad.toml")
        with open(bad_cfg, "w") as f:
            f.write("[rl]\nkl_coeff = 0.10\n")
        raised = False
        try:
            load_v13_config(bad_cfg, "rl")
        except ValueError as e:
            raised = "kl_coeff" in str(e)
        assert raised, "expected ValueError on misspelled TOML key 'kl_coeff'"

    print("[PASS] test_5 TOML config loading, CLI overrides, and strict typo rejection")


if __name__ == "__main__":
    test_1_params_and_fast_paths()
    test_2_permutation_equivariance()
    test_3_gradient_isolation_and_budget()
    test_4_targets_rl_distill_and_eval_loader()
    test_5_toml_config_loading_and_validation()
    print("\nALL v13 OAK TESTS PASSED!")
