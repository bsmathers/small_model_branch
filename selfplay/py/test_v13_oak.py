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
    CompleteGameBuffer,
    complete_game_returns_and_advantages,
    complete_game_sarsa_targets,
    compute_gae_and_returns,
    compute_pp_targets,
    compute_sarsa_targets,
    flat_distill_step_v13,
    flat_rl_step_v13,
    load_init_weights,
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


def test_6_exact_oak_complete_games():
    import numpy as np

    # 6a. Bit-for-bit equivalence vs oak/src/oak/rl/buffer.py & oak/src/oak/nn/rby5.py (if sibling oak/ repo present)
    g = torch.Generator().manual_seed(2026)
    lengths = torch.tensor([1, 5, 12, 3, 27, 8, 2, 19], dtype=torch.long)
    starts = torch.cumsum(lengths, dim=0) - lengths
    N = int(lengths.sum().item())
    rewards = torch.tensor([1, -1, 0, 1, -1, 0, 1, -1], dtype=torch.int8)
    truncated = torch.tensor([False, False, True, False, False, False, False, True], dtype=torch.bool)

    val_logits_oak = torch.randn(N, 3, generator=g)  # oak order: (loss, draw, win)
    probs_oak = torch.softmax(val_logits_oak, dim=-1)
    # Our order is (win, loss, draw) -> permute [2, 0, 1]
    probs_ours = probs_oak[:, [2, 0, 1]].contiguous()
    q_exp = torch.rand(N, generator=g)
    q_pick = torch.rand(N, generator=g)

    ret_ours, adv_ours = complete_game_returns_and_advantages(
        probs_ours, starts, lengths, rewards, truncated, td_lambda=0.6, gae_lambda=0.5,
    )
    qt_ours, qa_ours = complete_game_sarsa_targets(q_exp, q_pick, starts, lengths, rewards, truncated)

    oak_buf_py = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "oak", "src", "oak", "rl", "buffer.py"))
    oak_rby5_py = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "oak", "src", "oak", "nn", "rby5.py"))
    if os.path.isfile(oak_buf_py) and os.path.isfile(oak_rby5_py):
        import importlib.util

        def _load_py(name: str, path: str):
            spec = importlib.util.spec_from_file_location(name, path)
            mod = importlib.util.module_from_spec(spec)
            sys.modules[name] = mod
            spec.loader.exec_module(mod)
            return mod

        obuf = _load_py("_oak_buffer_ref", oak_buf_py)
        orby = _load_py("_oak_rby5_ref", oak_rby5_py)
        OakData, oak_ret_adv = obuf.Data, obuf.returns_and_advantages
        oak_sarsa_scalar = orby.sarsa_targets_scalar

        dummy = np.zeros(1)
        odata = OakData(
            tokens=dummy, offsets=dummy, request=dummy, choices=dummy, n=dummy,
            pick=dummy, logp=dummy, value=val_logits_oak.numpy(),
            start=starts.numpy(), length=lengths.numpy(),
            reward=rewards.numpy().astype(np.int64),
            player=np.zeros(len(lengths), dtype=np.int64),
            truncated=truncated.numpy(),
        )
        ret_oak, adv_oak = oak_ret_adv(odata, td_lambda=0.6, gae_lambda=0.5)
        ret_oak_ours = ret_oak[:, [2, 0, 1]]
        qt_oak, qa_oak = oak_sarsa_scalar(q_exp, q_pick, starts, lengths, rewards, truncated)

        err_ret = (ret_ours - ret_oak_ours).abs().max().item()
        err_adv = (adv_ours - adv_oak).abs().max().item()
        err_qt = (qt_ours - qt_oak).abs().max().item()
        err_qa = (qa_ours - qa_oak).abs().max().item()
        assert max(err_ret, err_adv, err_qt, err_qa) < 1e-6, (err_ret, err_adv, err_qt, err_qa)
        oak_msg = f"exact oak diff: ret={err_ret:.2e} adv={err_adv:.2e} qt={err_qt:.2e} qa={err_qa:.2e}"
    else:
        oak_msg = "oak repo not present (skipped cross-repo check)"

    # Manual sanity check on 1-step win (traj 0) and truncated traj 2
    assert abs(ret_ours[0, 0].item() - 1.0) < 1e-6 and abs(qt_ours[0].item() - 1.0) < 1e-6
    t2_end = int(starts[2].item() + lengths[2].item() - 1)
    assert abs(adv_ours[t2_end].item()) < 1e-6, f"truncated last adv must be 0, got {adv_ours[t2_end].item()}"
    assert abs(qt_ours[t2_end].item() - q_exp[t2_end].item()) < 1e-6

    # 6b. CompleteGameBuffer: staggered finishes, forced skips, open-game carry-over, at_cap="drop" zero leak
    buf = CompleteGameBuffer(n_games=3, at_cap="drop", max_turns=10)
    def _step_buf(turn_id: int, keep_rows: list[bool]):
        m = torch.tensor(keep_rows, dtype=torch.bool)
        k = int(m.sum().item())
        ids_t = torch.full((k, IDS_DIM), turn_id, dtype=torch.int16)
        fl_t = torch.zeros((k, FLOATS_DIM), dtype=torch.float16)
        leg_t = torch.ones((k, 9), dtype=torch.uint8)
        act_t = torch.zeros((k,), dtype=torch.int16)
        slp_t = torch.zeros((k, 9), dtype=torch.float32)
        pr_t = torch.full((k, 3), 1.0 / 3.0, dtype=torch.float16)
        z = torch.full((k,), 0.5, dtype=torch.float32)
        buf.add_step(0, 3, m, ids_t, fl_t, leg_t, act_t, slp_t, pr_t, z, z, z)

    # Turn 1: all 3 games have decisions (g0 P2 forced -> False)
    _step_buf(1, [True, False, True, True, True, True])
    # Turn 2: all 3 games have decisions; game 0 wins (+1), game 1 hits cap (dropped!)
    _step_buf(2, [True, True, True, True, True, True])
    buf.end_games(0, torch.tensor([True, True, False]), torch.tensor([1, 0, 0], dtype=torch.int8), torch.tensor([2, 9, 2], dtype=torch.int16))
    assert buf.n_done == 1, f"expected 1 kept done game (game 1 dropped), got {buf.n_done}"
    d1 = buf.take()
    # Game 0: P1 had turns [1, 2], P2 had turn [2]
    assert d1["length"].tolist() == [2, 1], d1["length"].tolist()
    assert d1["reward"].tolist() == [1, -1], d1["reward"].tolist()
    assert d1["ids"][:, 0].tolist() == [1, 2, 2], d1["ids"][:, 0].tolist()
    # Open chunk MUST hold ONLY game 2 (4 rows: 2 turns x 2 players), NOT dropped game 1!
    assert len(buf.chunks) == 1 and buf.chunks[0]["ids"].shape[0] == 4, [c["ids"].shape for c in buf.chunks]

    # Turn 3: game 2 finishes with P2 win (-1); check carried-over turns [1, 2, 3] in exact order
    _step_buf(3, [False, False, False, False, True, True])
    buf.end_games(0, torch.tensor([False, False, True]), torch.tensor([0, 0, -1], dtype=torch.int8), torch.tensor([1, 1, 3], dtype=torch.int16))
    d2 = buf.take()
    assert d2["length"].tolist() == [3, 3], d2["length"].tolist()
    assert d2["reward"].tolist() == [-1, 1], d2["reward"].tolist()
    assert d2["ids"][:, 0].tolist() == [1, 2, 3, 1, 2, 3], d2["ids"][:, 0].tolist()
    assert len(buf.chunks) == 0

    # 6c. Pure-oak TOML parsing + pure-oak RL forward/backward with pp_usage_tgt=None
    pure_cfg = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "configs", "v13_pure_oak.toml"))
    assert os.path.isfile(pure_cfg), f"missing config: {pure_cfg}"
    a_rl = parse_args_with_config(["/tmp/v13_pure_rl", "--config", pure_cfg, "--mode", "rl"])
    assert a_rl.complete_games is True and a_rl.games_per_iter == 4096 and a_rl.at_cap == "draw"
    assert a_rl.no_pair_bias is True and a_rl.no_pp_aux is True and a_rl.no_belief_head is True and a_rl.no_q_head is False
    assert a_rl.adv_filt_mode == "abs" and a_rl.adv_filt_rate == 0.50 and a_rl.adv_filt_thresh == 0.01
    assert a_rl.adv_target_rms == 0.0 and a_rl.adv_winsor == 0.0 and a_rl.gamma == 1.0
    assert a_rl.pool_frac == 0.0 and a_rl.optimizer == "adamw" and a_rl.weight_decay == 0.0 and a_rl.max_grad_norm == 0.267
    assert a_rl.start_step == 2000.0 and a_rl.pp_w == 0.0 and a_rl.bel_w == 0.0
    a_ds = parse_args_with_config(["/tmp/v13_pure_ds", "--config", pure_cfg, "--mode", "distill"])
    assert a_ds.teacher == "selfplay/models/soup_second_half.pt" and a_ds.target_temp == 1.0 and a_ds.iterations == 80

    cfg_pure = OakRby5Config(d=64, layers=2, heads=4, ff=128, emb=16, pair_bias=False, q_head=True, pp_aux=False, belief_head=False)
    m_pure = OakRby5Model(cfg_pure)
    B = 8
    f_ids, f_fl, f_leg = _make_realistic_obs(B, seed=77)
    f_act = torch.zeros(B, dtype=torch.long)
    f_slp = magnet_safe_logp(f_leg > 0, "attack_switch")
    f_adv = torch.randn(B) * 0.25
    f_tv = torch.softmax(torch.randn(B, 3), dim=-1)
    f_qt = torch.rand(B)
    f_w = torch.ones(B)
    loss_p, _ = flat_rl_step_v13(
        m_pure, f_ids, f_fl, f_leg, f_act, f_slp, f_adv, f_tv, f_qt, f_w,
        None, None, None, None, None,
        amp=False, clip=0.2, policy_coef=1.0, vf_coef=1.0, kl_coef=0.10,
        magnet_t=torch.tensor(0.005), q_coef=1.0, pp_w=0.0, bel_w=0.0,
    )
    assert torch.isfinite(loss_p)
    loss_p.backward()
    gs_p = measure_trunk_grad_split(
        m_pure, f_ids, f_fl, f_leg, f_act, f_slp, f_adv, f_tv, f_qt,
        None, None, None, None, None,
        amp=False, clip=0.2, kl_coef=0.10, magnet_t=torch.tensor(0.005), q_coef=1.0, pp_w=0.0, bel_w=0.0,
    )
    assert gs_p["p"] > 0.0 and gs_p["v"] > 0.0 and gs_p["q"] > 0.0 and gs_p["pp"] == 0.0 and gs_p["bel"] == 0.0, gs_p
    print(f"[PASS] test_6 complete_games + {oak_msg} + buffer compaction + pure oak TOML & step")


def test_7_extra_obs_v2_shrink_perturb_and_eg1v1():
    # 7a. Exact S_4 x S_5 x S_6 equivariance with extra_obs_v2=True + pair_bias=True
    cfg_v2 = OakRby5Config(d=64, layers=2, heads=4, ff=128, emb=16, pair_bias=True, extra_obs_v2=True, q_head=True, pp_aux=False, belief_head=False)
    m_v2 = OakRby5Model(cfg_v2).eval()
    ids, floats, legal = _make_realistic_obs(3, seed=31)
    with torch.no_grad():
        pol0, val0, q0 = m_v2(ids, floats, legal, with_q=True, hard_mask=False)

    # S_4 active moves
    mp = torch.tensor([3, 1, 0, 2])
    ids_m, fl_m, leg_m = ids.clone(), floats.clone(), legal.clone()
    ids_m[:, 12:16] = ids[:, 12:16][:, mp]
    fl_m[:, 6:10] = floats[:, 6:10][:, mp]
    fl_m[:, 532:536] = floats[:, 532:536][:, mp]
    dm = fl_m[:, 175:463].view(3, 6, 6, 8)
    dm[:, 0, :, 0:4] = dm[:, 0, :, mp]
    leg_m[:, 0:4] = legal[:, 0:4][:, mp]
    with torch.no_grad():
        pol_m, val_m, q_m = m_v2(ids_m, fl_m, leg_m, with_q=True, hard_mask=False)
    assert max((val_m - val0).abs().max().item(), (pol_m[:, :4] - pol0[:, :4][:, mp]).abs().max().item(), (q_m[:, :4] - q0[:, :4][:, mp]).abs().max().item()) < 1e-4

    # S_5 own bench
    bp = torch.tensor([0, 4, 1, 5, 2, 3])
    b_act = torch.tensor([3, 0, 4, 1, 2])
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
        pol_b, val_b, q_b = m_v2(ids_b, fl_b, leg_b, with_q=True, hard_mask=False)
    assert max((val_b - val0).abs().max().item(), (pol_b[:, 4:9] - pol0[:, 4:9][:, b_act]).abs().max().item(), (q_b[:, 4:9] - q0[:, 4:9][:, b_act]).abs().max().item()) < 1e-4

    # S_6 opp mons
    op = torch.tensor([5, 3, 1, 4, 0, 2])
    ids_o, fl_o = ids.clone(), floats.clone()
    ids_o[:, 36:42] = ids[:, 36:42][:, op]
    ids_o[:, 42:48] = ids[:, 42:48][:, op]
    ids_o[:, 48:72] = ids[:, 48:72].view(3, 6, 4)[:, op].reshape(3, 24)
    fl_o[:, 60:102] = floats[:, 60:102].view(3, 6, 7)[:, op].reshape(3, 42)
    fl_o[:, 175:463] = floats[:, 175:463].view(3, 6, 6, 8)[:, :, op].reshape(3, 288)
    fl_o[:, 475:511] = floats[:, 475:511].view(3, 6, 6)[:, op].reshape(3, 36)
    with torch.no_grad():
        pol_o, val_o, q_o = m_v2(ids_o, fl_o, legal, with_q=True, hard_mask=False)
    assert max((val_o - val0).abs().max().item(), (pol_o - pol0).abs().max().item(), (q_o - q0).abs().max().item()) < 1e-4

    # 7b. Exact function-preserving expansion (alpha=1, beta=0) + Shrink & Perturb (alpha=0.8, beta=0.2) from v13_pure_oak
    cfg_v1 = OakRby5Config(d=64, layers=2, heads=4, ff=128, emb=16, pair_bias=False, extra_obs_v2=False, q_head=True, pp_aux=False, belief_head=False)
    m_v1 = OakRby5Model(cfg_v1).eval()
    with torch.no_grad():
        p1, v1, q1 = m_v1(ids, floats, legal, with_q=True, hard_mask=False)

    m_exp = OakRby5Model(cfg_v2).eval()
    st_exact = load_init_weights(m_exp, m_v1.state_dict(), shrink_alpha=1.0, perturb_beta=0.0)
    assert st_exact["expanded"] == 5 and st_exact["new"] == 2 and st_exact["skipped"] == 0, st_exact
    with torch.no_grad():
        pe, ve, qe = m_exp(ids, floats, legal, with_q=True, hard_mask=False)
    err_exp = max((pe - p1).abs().max().item(), (ve - v1).abs().max().item(), (qe - q1).abs().max().item())
    assert err_exp < 1e-5, f"function-preserving expansion mismatch: {err_exp}"

    m_sp = OakRby5Model(cfg_v2)
    st_sp = load_init_weights(m_sp, m_v1.state_dict(), shrink_alpha=0.80, perturb_beta=0.20)
    assert st_sp["expanded"] == 5 and st_sp["new"] == 2 and st_sp["skipped"] == 0, st_sp
    assert abs(m_sp.final_norm.weight.mean().item() - 1.0) < 0.05
    p_sp, v_sp, q_sp = m_sp(ids, floats, legal, with_q=True, hard_mask=False)
    assert torch.isfinite(p_sp).all() and (p_sp - p1).abs().max().item() > 1e-3
    (p_sp.sum() + v_sp.sum() + q_sp.sum()).backward()
    assert m_sp.pair_bias.weight.grad is not None and m_sp.pair_bias.weight.grad.abs().sum().item() > 0.0
    assert m_sp.field_mlp[0].weight.grad[:, -10:].abs().sum().item() > 0.0

    # 7c. CompleteGameBuffer eg_val / eg_ok patching across carry-over compaction
    buf = CompleteGameBuffer(n_games=2, at_cap="draw", max_turns=50)
    m = torch.tensor([True, True, True, True], dtype=torch.bool)
    z4 = torch.full((4,), 0.5, dtype=torch.float32)
    c1 = buf.add_step(
        0, 2, m, torch.ones((4, IDS_DIM), dtype=torch.int16), torch.zeros((4, FLOATS_DIM), dtype=torch.float16),
        torch.ones((4, 9), dtype=torch.uint8), torch.zeros((4,), dtype=torch.int16),
        torch.zeros((4, 9), dtype=torch.float32), torch.full((4, 3), 1.0 / 3.0, dtype=torch.float16), z4, z4, z4,
    )
    c1["eg_val"][2] = 0.875
    c1["eg_ok"][2] = True
    c1["eg_val"][3] = 0.125
    c1["eg_ok"][3] = True
    buf.end_games(0, torch.tensor([True, False]), torch.tensor([1, 0], dtype=torch.int8), torch.tensor([5, 5], dtype=torch.int16))
    d1 = buf.take()
    assert not bool(d1["eg_ok"].any())
    buf.end_games(0, torch.tensor([False, True]), torch.tensor([0, -1], dtype=torch.int8), torch.tensor([1, 6], dtype=torch.int16))
    d2 = buf.take()
    assert d2["eg_ok"].tolist() == [True, True] and abs(d2["eg_val"][0].item() - 0.875) < 1e-6 and abs(d2["eg_val"][1].item() - 0.125) < 1e-6

    # 7d. v13_oak_v2.toml strict parsing & 0-decision exact oak schedule
    v2_cfg = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "configs", "v13_oak_v2.toml"))
    assert os.path.isfile(v2_cfg), f"missing config: {v2_cfg}"
    a2 = parse_args_with_config(["/tmp/v13_v2_test", "--config", v2_cfg, "--mode", "rl"])
    assert a2.extra_obs_v2 is True and a2.no_pair_bias is False and a2.complete_games is True
    assert a2.start_step == 0.0 and a2.shrink_alpha == 0.80 and a2.perturb_beta == 0.20
    assert a2.eg_rescore == 10000 and a2.ovo_per_step == 32 and a2.lr_schedule == "adaptive" and a2.desired_kl == 0.005
    lr0, mag0, st0, _ = lr_and_magnet_v13(0, 1, start_step=0.0, lr_warmup_iters=0)
    assert abs(lr0 - 3e-4) < 1e-9 and abs(mag0 - 0.05) < 1e-9 and st0 == 0.0
    print(f"[PASS] test_7 extra_obs_v2 S_4xS_5xS_6 + exact expansion({err_exp:.2e}) + shrink&perturb + eg1v1 + v13_oak_v2.toml")


def test_8_recurrent_hist_gru_and_plr_midgame_curriculum():
    """Verify hist_gru_d>0 (exact warm-start, K-step BPTT parity & gradients, fast paths, evaluate.py) + PLR archive."""
    from pathlib import Path
    import numpy as np
    import pkrl
    from train_v13_oak import (
        CompleteGameCollector,
        PLRMidgameArchive,
        build_bptt_chunks,
        complete_game_returns_and_advantages,
        complete_game_sarsa_targets,
        flat_rl_step_v13,
        load_init_weights,
        parse_args_with_config,
    )

    torch.manual_seed(808)
    ids, floats, legal = _make_realistic_obs(B=16, seed=808)

    # 8a. Exact function-preserving warm-start from stateless (hist_gru_d=0) -> recurrent (hist_gru_d=32)
    cfg0 = OakRby5Config(d=64, layers=2, heads=4, ff=128, emb=16, pair_bias=True, extra_obs_v2=True, q_head=True, pp_aux=False, belief_head=False, hist_gru_d=0)
    cfg_r = OakRby5Config(d=64, layers=2, heads=4, ff=128, emb=16, pair_bias=True, extra_obs_v2=True, q_head=True, pp_aux=False, belief_head=False, hist_gru_d=32)
    m0 = OakRby5Model(cfg0).eval()
    mr = OakRby5Model(cfg_r).eval()
    with torch.no_grad():
        p0, v0, q0 = m0(ids, floats, legal, with_q=True, hard_mask=False)
    st0 = load_init_weights(mr, m0.state_dict(), shrink_alpha=1.0, perturb_beta=0.0)
    assert st0["skipped"] == 0 and st0["new"] > 0, st0
    with torch.no_grad():
        pr, vr, qr, hr = mr(ids, floats, legal, with_q=True, hard_mask=False, return_h=True)
    err_ws = max((pr - p0).abs().max().item(), (vr - v0).abs().max().item(), (qr - q0).abs().max().item())
    assert err_ws < 1e-5 and hr.shape == (16, 32), f"warm-start mismatch: {err_ws}"

    # 8b. Step-by-step seq_len=1 vs fused seq_len=4 BPTT exact numerical parity + multi-step gradient flow
    mr_sp = OakRby5Model(cfg_r)
    load_init_weights(mr_sp, m0.state_dict(), shrink_alpha=0.80, perturb_beta=0.20)
    mr_sp.eval()
    B_seq, K = 4, 4
    h_init = torch.randn(B_seq, 32, requires_grad=True)
    # Fused K-step BPTT forward
    p_seq, v_seq, q_seq, h_end_seq = mr_sp(ids, floats, legal, with_q=True, hard_mask=False, h_in=h_init, seq_len=K, return_h=True)
    # Step-by-step seq_len=1 reference forward
    h_cur = h_init.detach().clone()
    p_steps, v_steps = [], []
    for k in range(K):
        idx_k = torch.arange(B_seq) * K + k
        pk, vk, _, h_cur = mr_sp(ids[idx_k], floats[idx_k], legal[idx_k], with_q=True, hard_mask=False, h_in=h_cur, seq_len=1, return_h=True)
        p_steps.append(pk)
        v_steps.append(vk)
    p_ref = torch.stack(p_steps, dim=1).reshape(B_seq * K, 9)
    v_ref = torch.stack(v_steps, dim=1).reshape(B_seq * K, 3)
    err_bptt = max((p_seq - p_ref).abs().max().item(), (v_seq - v_ref).abs().max().item(), (h_end_seq - h_cur).abs().max().item())
    assert err_bptt < 1e-4, f"BPTT vs step-by-step mismatch: {err_bptt}"

    # Verify policy_only & value_only parity with h_in
    with torch.no_grad():
        po_l, po_h = mr_sp(ids[:B_seq], floats[:B_seq], legal[:B_seq], policy_only=True, h_in=h_init.detach(), return_h=True, hard_mask=False)
        vo_v = mr_sp(ids[:B_seq], floats[:B_seq], legal[:B_seq], value_only=True, h_in=h_init.detach())
        pf_l, vf_v, hf_h = mr_sp(ids[:B_seq], floats[:B_seq], legal[:B_seq], h_in=h_init.detach(), return_h=True, hard_mask=False)
    assert (po_l - pf_l).abs().max().item() < 1e-4 and (vo_v - vf_v).abs().max().item() < 1e-4 and (po_h - hf_h).abs().max().item() < 1e-5

    # Verify loss on ONLY final timestep t=K-1 flows gradient through GRU back to h_init at t=0!
    last_idx = torch.arange(B_seq) * K + (K - 1)
    (v_seq[last_idx].sum() + p_seq[last_idx].masked_fill(legal[last_idx] == 0, 0.0).sum()).backward()
    assert h_init.grad is not None and h_init.grad.abs().sum().item() > 0.0, "no BPTT gradient to h_init!"
    assert mr_sp.hist_gru.weight_hh_l0.grad is not None and mr_sp.hist_gru.weight_hh_l0.grad.abs().sum().item() > 0.0

    # 8c. v13_oak_v4_midgame.toml strict parsing
    v4_cfg = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "configs", "v13_oak_v4_midgame.toml"))
    assert os.path.isfile(v4_cfg), f"missing config: {v4_cfg}"
    a4 = parse_args_with_config(["/tmp/v13_v4_test", "--config", v4_cfg, "--mode", "rl"])
    assert a4.hist_gru_d == 128 and a4.bptt_len == 8
    assert abs(a4.midgame_reset_frac - 0.20) < 1e-9 and a4.midgame_cap == 4096 and a4.midgame_beta == 1.0 and abs(a4.midgame_rho - 0.10) < 1e-9
    assert abs(a4.dual_clip - 3.0) < 1e-9 and abs(a4.rnad_eta - 0.02) < 1e-9 and a4.rnad_every == 200

    # Verify OpenAI Five Dual-Clip PPO clamps extreme negative-advantage ratio spikes & R-NaD kl_ref activates cleanly
    mr_sp.eval()
    old_slp_ext = torch.full((4, 9), -5.0)  # forces ratio >> 3.0 on taken action
    ref_logits = torch.linspace(0.0, 2.0, 9).unsqueeze(0).expand(4, 9)
    ref_slp_diff = torch.where(legal[:4] > 0, torch.log_softmax(ref_logits.masked_fill(legal[:4] == 0, -1e4), dim=-1), 0.0)
    neg_adv = torch.full((4,), -1.0)
    tv4 = torch.full((4, 3), 1.0 / 3.0)
    qt4 = torch.full((4,), 0.5)
    w4 = torch.ones((4,))
    act4 = torch.zeros((4,), dtype=torch.int16)
    _, m_nodc = flat_rl_step_v13(
        mr_sp, ids[:4], floats[:4], legal[:4], act4, old_slp_ext, neg_adv, tv4, qt4, w4,
        None, None, None, None, None,
        amp=False, clip=0.20, policy_coef=1.0, vf_coef=1.0, kl_coef=0.0,
        magnet_t=torch.tensor(0.0), q_coef=0.0, pp_w=0.0, bel_w=0.0,
        dual_clip=0.0, rnad_eta=0.0,
    )
    _, m_dc = flat_rl_step_v13(
        mr_sp, ids[:4], floats[:4], legal[:4], act4, old_slp_ext, neg_adv, tv4, qt4, w4,
        None, None, None, None, None,
        amp=False, clip=0.20, policy_coef=1.0, vf_coef=1.0, kl_coef=0.0,
        magnet_t=torch.tensor(0.0), q_coef=0.0, pp_w=0.0, bel_w=0.0,
        dual_clip=3.0, rnad_eta=0.02, ref_safe_logp=ref_slp_diff,
    )
    assert float(m_nodc["pol"]) > 3.5 and abs(float(m_dc["pol"]) - 3.0) < 1e-4, (m_nodc["pol"], m_dc["pol"])
    assert float(m_dc["kl_ref"]) > 0.0, m_dc["kl_ref"]

    # 8d. Live libpkrl integration: Zig snap_save/snap_restore + PLRMidgameArchive + CompleteGameCollector + BPTT PPO + evaluate.py
    repo = Path(__file__).resolve().parents[2]
    tables = str(repo / "selfplay/data/tables")
    teams_dir = str(repo / "selfplay/teams/superpool/gen1ou")
    if not (Path(tables).is_dir() and Path(teams_dir).is_dir() and pkrl.DEFAULT_LIB.is_file()):
        print(f"[PASS] test_8 hist_gru warm-start({err_ws:.2e}) + BPTT({err_bptt:.2e}) + v4_midgame.toml (skipped live libpkrl)")
        return

    # Direct PLR sampling distribution verification + Zig snap_save/snap_restore
    env = pkrl.Env(4, 2, 123, tables, (teams_dir,), max_turns=60)
    try:
        env.set_skip_events(True)
        obs = env.reset()
        plr = PLRMidgameArchive(env, cap=16, hist_d=32, beta=1.0, rho=0.10, min_turn=2, min_alive_each=1, max_alive_total=12, min_fill=2)
        for _ in range(4):
            obs = env.step(pkrl.random_actions(obs))
        t_saved = int(obs["turn"][0].item())
        hp_saved = obs["floats"][0, 0:60:10].clone()
        env.snap_save(torch.tensor([0], dtype=torch.int32), torch.tensor([0], dtype=torch.int32))
        for _ in range(3):
            obs = env.step(pkrl.random_actions(obs))
        env.snap_restore(torch.tensor([1], dtype=torch.int32), torch.tensor([0], dtype=torch.int32), torch.tensor([99999], dtype=torch.int64))
        assert int(env.obs["turn"][1].item()) == t_saved, f"restored turn mismatch: {env.obs['turn'][1].item()} != {t_saved}"
        assert torch.allclose(env.obs["floats"][2, 0:60:10], hp_saved, atol=1e-5), "restored HP mismatch!"
        # Verify PLR rank-prioritization puts strictly more mass on higher-variance (50/50) state
        plr.size = 3
        plr.clock = 10
        plr.scores[:3] = np.array([0.99, 0.50, 0.05])
        plr.timestamps[:3] = np.array([10, 10, 10])
        probs_plr = plr.sampling_probs()
        assert probs_plr[0] > probs_plr[1] > probs_plr[2] and abs(probs_plr.sum() - 1.0) < 1e-9
    finally:
        env.close()

    # Live end-to-end recurrent CompleteGameCollector + PLR + build_bptt_chunks + flat_rl_step_v13 + evaluate.play
    envs = [pkrl.Env(8, 2, 777, tables, (teams_dir,), max_turns=40)]
    envs[0].set_skip_events(True)
    col = CompleteGameCollector(
        envs, torch.device("cpu"), cfg_r,
        at_cap="draw", max_turns=40,
        midgame_reset_frac=0.25, midgame_cap=64, midgame_min_turn=3, midgame_min_alive=1, midgame_max_alive=12, seed=7,
    )
    try:
        gen = torch.Generator().manual_seed(9)
        cg_data, cstats = col.run(mr_sp, amp=False, gen=gen, games_per_iter=8)
        assert cg_data and "h_prev" in cg_data and cg_data["h_prev"].shape[1] == 32
        f_tv, f_adv = complete_game_returns_and_advantages(
            cg_data["probs"], cg_data["start"], cg_data["length"], cg_data["reward"], cg_data["truncated"],
        )
        f_qt, _ = complete_game_sarsa_targets(
            cg_data["q_exp"], cg_data["q_pick"], cg_data["start"], cg_data["length"], cg_data["reward"], cg_data["truncated"],
        )
        N = cg_data["ids"].shape[0]
        kept = torch.arange(0, N, 2, dtype=torch.long)  # simulate 50% advantage filtering
        chunks = build_bptt_chunks(
            cg_data, f_adv, f_tv, f_qt, kept, torch.ones(kept.numel()), seq_len=4, device=torch.device("cpu"),
        )
        assert chunks and int(chunks["n_chunks"].item()) > 0
        nc = min(4, int(chunks["n_chunks"].item()))
        mr_sp.train()
        mr_sp.zero_grad(set_to_none=True)
        loss, m_rec = flat_rl_step_v13(
            mr_sp,
            chunks["ids"][:nc].reshape(-1, IDS_DIM),
            chunks["floats"][:nc].reshape(-1, FLOATS_DIM),
            chunks["legal"][:nc].reshape(-1, 9),
            chunks["action"][:nc].reshape(-1),
            chunks["safe_logp"][:nc].reshape(-1, 9),
            chunks["adv"][:nc].reshape(-1),
            chunks["tgt_v"][:nc].reshape(-1, 3),
            chunks["q_tgt"][:nc].reshape(-1),
            chunks["row_w"][:nc].reshape(-1),
            None, None, None, None, None,
            amp=False, clip=0.20, policy_coef=1.0, vf_coef=1.0, kl_coef=0.10,
            magnet_t=torch.tensor(0.005), q_coef=1.0, pp_w=0.0, bel_w=0.0,
            h_in=chunks["h_init"][:nc], seq_len=4,
        )
        loss.backward()
        assert torch.isfinite(loss) and mr_sp.hist_gru.weight_ih_l0.grad.abs().sum().item() > 0.0
        gs_rec = measure_trunk_grad_split(
            mr_sp,
            chunks["ids"][:nc].reshape(-1, IDS_DIM),
            chunks["floats"][:nc].reshape(-1, FLOATS_DIM),
            chunks["legal"][:nc].reshape(-1, 9),
            chunks["action"][:nc].reshape(-1),
            chunks["safe_logp"][:nc].reshape(-1, 9),
            chunks["adv"][:nc].reshape(-1),
            chunks["tgt_v"][:nc].reshape(-1, 3),
            chunks["q_tgt"][:nc].reshape(-1),
            None, None, None, None, None,
            amp=False, clip=0.20, kl_coef=0.10, magnet_t=torch.tensor(0.005),
            q_coef=1.0, pp_w=0.0, bel_w=0.0,
            row_w=chunks["row_w"][:nc].reshape(-1),
            h_in=chunks["h_init"][:nc], seq_len=4,
        )
        assert gs_rec["p"] > 0.0 and gs_rec["v"] > 0.0 and gs_rec["hist_p"] > 0.0 and gs_rec["hist_v"] > 0.0, gs_rec
        assert abs(gs_rec["p_share"] + gs_rec["v_share"] + gs_rec["q_share"] - 1.0) < 1e-5, gs_rec
        assert -1.01 <= gs_rec["cos_pv"] <= 1.01, gs_rec
    finally:
        col.close()

    # Live evaluate.py play() with recurrent OakRby5Model vs stateless OakRby5Model
    r_ev = evalmod.play(
        evalmod.SelfPlayPlayer(mr_sp.eval()), evalmod.SelfPlayPlayer(m0.eval()),
        games=4, tables=tables, teams=(teams_dir,), threads=2, seed=42, temperature=1.0,
        device=torch.device("cpu"), amp=False, max_turns=40,
    )
    assert r_ev["games"] == 4 and r_ev["invalid_actions"] == 0, r_ev
    print(
        f"[PASS] test_8 hist_gru warm-start({err_ws:.2e}) + BPTT({err_bptt:.2e}) + Zig snap_save/restore "
        f"+ PLR(size={cstats['plr_size']},rst={cstats['plr_restored']}) + live PPO & evaluate.py!"
    )


def test_9_oak_tiny_1m_models_distill_rl_and_search():
    """Verify OakNano-1M & OakPerceiver-1M: ~1.0M params, strict current-position invariance, S_4xS_5xS_6 equivariance,
    Muon param split, fast paths, Stage-0 soft-KL distill (incl. recurrent teacher), Stage-1 PPO, evaluate.py,
    oak_search StatelessNetRunner, and strict TOML config validation."""
    import tempfile
    from dataclasses import asdict
    import torch.nn.functional as F
    from muon import _is_muon_param, split_muon_param_groups
    from oak_rby5_model import _safe_policy_probs
    from oak_search import StatelessNetRunner
    from oak_tiny_models import OakNanoModel, OakPerceiverModel, OakTinyConfig
    from train_v13_oak import (
        DistillCollectorV13,
        build_v13_model,
        flat_distill_step_v13,
        flat_rl_step_v13,
        make_envs,
        measure_trunk_grad_split,
        parse_args_with_config,
    )

    torch.manual_seed(909)
    cfg_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "configs"))
    nano_toml = os.path.join(cfg_dir, "oak_nano_1m.toml")
    perc_toml = os.path.join(cfg_dir, "oak_perceiver_1m.toml")
    assert os.path.isfile(nano_toml) and os.path.isfile(perc_toml)

    # 9a. Strict TOML validation (distill + rl) & exact ~1.0M param counts
    for toml_path, exp_arch, exp_cls, lo_p, hi_p in [
        (nano_toml, "oak_nano", OakNanoModel, 950_000, 1_150_000),
        (perc_toml, "oak_perceiver", OakPerceiverModel, 950_000, 1_150_000),
    ]:
        ad = parse_args_with_config(["/tmp/tiny_d", "--config", toml_path, "--mode", "distill"])
        ar = parse_args_with_config(["/tmp/tiny_r", "--config", toml_path, "--mode", "rl"])
        assert ad.arch == exp_arch and ar.arch == exp_arch
        assert ad.soft_temp == 2.0 and ad.soft_kl_w == 0.25 and ad.distill_val_w == 1.5
        assert ar.iterations == 250 and ar.games_per_iter == 4096 and ar.cooldown_from == 201 and ar.cooldown_iters == 50
        assert ar.no_q_head is True and ar.q_coef == 0.0 and ar.pp_w == 0.0 and ar.bel_w == 0.0
        cfg = OakTinyConfig(
            arch=ar.arch, d=ar.d, layers=ar.layers, heads=ar.heads, ff=ar.ff,
            d_lat=ar.d_lat, lat_layers=ar.lat_layers, lat_heads=ar.lat_heads, lat_ff=ar.lat_ff, emb=ar.emb,
        )
        m = build_v13_model(cfg).eval()
        assert isinstance(m, exp_cls)
        pb = param_breakdown(m)
        assert lo_p <= pb["total"] <= hi_p and pb["aux_heads"] == 0, (exp_arch, pb)
        # Verify Muon keeps embeddings + policy/value heads in AdamW
        for name, p in m.named_parameters():
            if any(k in name for k in ("_emb.", "policy_q.", "key_move.", "key_switch.", "value_head.")):
                assert not _is_muon_param(name, p), f"{exp_arch}: {name} should stay in AdamW"
        groups = split_muon_param_groups(m, lr=1.5e-3, muon_lr_ratio=1.5)
        assert any(g.get("use_muon") for g in groups) and any(not g.get("use_muon") for g in groups)

    # 9b. Strict current-position invariance + S_4 x S_5 x S_6 equivariance + fast-path parity
    ids, floats, legal = _make_realistic_obs(4, seed=91)
    for cfg in [
        OakTinyConfig(arch="oak_nano", d=64, layers=2, heads=4, ff=128, emb=16),
        OakTinyConfig(arch="oak_perceiver", d=64, layers=1, heads=4, ff=128, d_lat=64, lat_layers=2, lat_heads=4, lat_ff=128, emb=16),
    ]:
        m = build_v13_model(cfg).eval()
        with torch.no_grad():
            pol0, val0 = m(ids, floats, legal, hard_mask=False)
            pol_fast, v_none = m(ids, floats, legal, policy_only=True, hard_mask=False)
            val_fast = m(ids, floats, legal, value_only=True)
            val_dir = m.forward_value(ids, floats, legal)
        assert v_none is None
        assert (pol_fast - pol0).abs().max().item() < 1e-5, f"{cfg.arch} policy_only mismatch"
        assert (val_fast - val0).abs().max().item() < 1e-5, f"{cfg.arch} value_only mismatch"
        assert (val_dir - val0).abs().max().item() < 1e-5, f"{cfg.arch} forward_value mismatch"

        # Mutate 6x6 damage matrix [175:463] and v12 3-turn history ring buffer [556:592]: MUST be exact 0.0!
        fl_mut = floats.clone()
        fl_mut[:, 175:463] = torch.randn(4, 288) * 9.0
        fl_mut[:, 556:592] = torch.randn(4, 36) * 9.0
        with torch.no_grad():
            pol_mut, val_mut = m(ids, fl_mut, legal, hard_mask=False)
        assert (pol_mut - pol0).abs().max().item() == 0.0, f"{cfg.arch} leaked damage/history into policy!"
        assert (val_mut - val0).abs().max().item() == 0.0, f"{cfg.arch} leaked damage/history into value!"

        # S_4 active moves
        mp = torch.tensor([2, 0, 3, 1])
        ids_m, fl_m, leg_m = ids.clone(), floats.clone(), legal.clone()
        ids_m[:, 12:16] = ids[:, 12:16][:, mp]
        fl_m[:, 6:10] = floats[:, 6:10][:, mp]
        fl_m[:, 532:536] = floats[:, 532:536][:, mp]
        leg_m[:, 0:4] = legal[:, 0:4][:, mp]
        with torch.no_grad():
            pm, vm = m(ids_m, fl_m, leg_m, hard_mask=False)
        assert max((vm - val0).abs().max().item(), (pm[:, :4] - pol0[:, :4][:, mp]).abs().max().item()) < 1e-4

        # S_5 own bench
        bp = torch.tensor([0, 3, 5, 1, 4, 2])
        b_act = torch.tensor([2, 4, 0, 3, 1])
        ids_b, fl_b, leg_b = ids.clone(), floats.clone(), legal.clone()
        ids_b[:, 0:6] = ids[:, 0:6][:, bp]
        ids_b[:, 6:12] = ids[:, 6:12][:, bp]
        ids_b[:, 12:36] = ids[:, 12:36].view(4, 6, 4)[:, bp].reshape(4, 24)
        fl_b[:, 0:60] = floats[:, 0:60].view(4, 6, 10)[:, bp].reshape(4, 60)
        fl_b[:, 463:475] = floats[:, 463:475].view(4, 6, 2)[:, bp].reshape(4, 12)
        fl_b[:, 526:532] = floats[:, 526:532][:, bp]
        fl_b[:, 532:556] = floats[:, 532:556].view(4, 6, 4)[:, bp].reshape(4, 24)
        leg_b[:, 4:9] = legal[:, 4:9][:, b_act]
        with torch.no_grad():
            pb_, vb_ = m(ids_b, fl_b, leg_b, hard_mask=False)
        assert max((vb_ - val0).abs().max().item(), (pb_[:, 4:9] - pol0[:, 4:9][:, b_act]).abs().max().item()) < 1e-4

        # S_6 opp mons
        op = torch.tensor([4, 2, 5, 0, 3, 1])
        ids_o, fl_o = ids.clone(), floats.clone()
        ids_o[:, 36:42] = ids[:, 36:42][:, op]
        ids_o[:, 42:48] = ids[:, 42:48][:, op]
        ids_o[:, 48:72] = ids[:, 48:72].view(4, 6, 4)[:, op].reshape(4, 24)
        fl_o[:, 60:102] = floats[:, 60:102].view(4, 6, 7)[:, op].reshape(4, 42)
        fl_o[:, 475:511] = floats[:, 475:511].view(4, 6, 6)[:, op].reshape(4, 36)
        with torch.no_grad():
            po, vo = m(ids_o, fl_o, legal, hard_mask=False)
        assert max((vo - val0).abs().max().item(), (po - pol0).abs().max().item()) < 1e-4

        # 9c. Soft-KL distill step + PPO RL step + gradient audit + save/load + StatelessNetRunner
        m.train()
        m.zero_grad()
        _, t_slp, _ = _safe_policy_probs(torch.randn(4, 9), legal > 0)
        _, t_soft_lp, _ = _safe_policy_probs(torch.randn(4, 9) / 2.0, legal > 0)
        t_pr = F.softmax(torch.randn(4, 3), dim=-1)
        dl, _ = flat_distill_step_v13(
            m, ids, floats, legal, t_slp, t_pr, None, None, None, None, None,
            amp=False, value_weight=1.5, pp_w=0.0, bel_w=0.0,
            t_soft_logp=t_soft_lp, soft_temp=2.0, soft_kl_w=0.25,
        )
        assert torch.isfinite(dl) and dl.item() > 0.0
        dl.backward()

        m.zero_grad()
        act = legal.float().argmax(dim=-1)
        adv = torch.randn(4)
        tgt_v = F.softmax(torch.randn(4, 3), dim=-1)
        q_tgt = torch.full((4,), 0.5)
        rl_l, *_ = flat_rl_step_v13(
            m, ids, floats, legal, act, t_slp, adv, tgt_v, q_tgt, torch.ones(4),
            None, None, None, None, None,
            amp=False, clip=0.20, policy_coef=1.0, vf_coef=1.0, kl_coef=0.10,
            magnet_t=torch.tensor(0.005), q_coef=0.0, pp_w=0.0, bel_w=0.0,
            dual_clip=3.0, rnad_eta=0.02, ref_safe_logp=t_slp,
        )
        assert torch.isfinite(rl_l)
        rl_l.backward()

        gs = measure_trunk_grad_split(
            m, ids, floats, legal, act, t_slp, adv, tgt_v, q_tgt,
            None, None, None, None, None,
            amp=False, clip=0.20, kl_coef=0.10, magnet_t=torch.tensor(0.005),
            q_coef=0.0, pp_w=0.0, bel_w=0.0,
        )
        assert gs["p"] > 0.0 and gs["v"] > 0.0 and gs["q"] == 0.0 and "hist_p" not in gs, gs

        # Save + reload via evaluate.load_selfplay + wrap in oak_search.StatelessNetRunner
        m.eval()
        with tempfile.NamedTemporaryFile(suffix=".pt") as tf:
            torch.save({"cfg": asdict(cfg), "ema": m.state_dict()}, tf.name)
            m_ld = evalmod.load_selfplay(tf.name, torch.device("cpu"))
            assert type(m_ld) is type(m)
            pl_ld = evalmod.SelfPlayPlayer(m_ld)
            assert pl_ld.stateless and not pl_ld.needs_events
            runner = StatelessNetRunner(m_ld, torch.device("cpu"), batch_size=4, compile_mode="off")
            v_run = runner.value(ids, floats, legal)
            p_run = runner.policy(ids, floats, legal)
            assert v_run.shape == (4,) and p_run.shape == (4, 9) and torch.isfinite(v_run).all()

    # 9d. Live DistillCollectorV13 with recurrent OakRby5Model teacher -> OakPerceiverModel student + evalmod.play
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    tables = os.path.join(root, "selfplay", "data", "tables")
    teams_dir = os.path.join(root, "selfplay", "teams", "superpool", "gen1ou")
    if os.path.isdir(tables) and os.path.isdir(teams_dir):
        t_rec = OakRby5Model(OakRby5Config(d=64, layers=1, heads=4, ff=128, emb=16, hist_gru_d=32, q_head=True, pp_aux=False, belief_head=False)).eval()
        s_perc = OakPerceiverModel(OakTinyConfig(arch="oak_perceiver", d=64, layers=1, heads=4, ff=128, d_lat=64, lat_layers=2, lat_heads=4, lat_ff=128, emb=16)).eval()
        s_nano = OakNanoModel(OakTinyConfig(arch="oak_nano", d=64, layers=2, heads=4, ff=128, emb=16)).eval()
        envs = make_envs(8, 2, 123, tables, (teams_dir,), lanes=2, max_turns=40)
        col = DistillCollectorV13(envs, torch.device("cpu"), t_rec, turns=6, collect_priv=False, collect_soft=True)
        try:
            b, _ = col.run(t_rec, s_perc, amp=False, gen=torch.Generator().manual_seed(7), dagger_prob=0.5, soft_temp=2.0)
            assert "t_soft_logp" in b and b["valid"].any()
        finally:
            col.close()
        r_ev = evalmod.play(
            evalmod.SelfPlayPlayer(s_nano), evalmod.SelfPlayPlayer(s_perc),
            games=4, tables=tables, teams=(teams_dir,), threads=2, seed=99, temperature=0.0,
            device=torch.device("cpu"), amp=False, max_turns=40,
        )
        assert r_ev["games"] == 4 and r_ev["invalid_actions"] == 0, r_ev

    print("[PASS] test_9 OakNano-1M & OakPerceiver-1M (params, 0.00 leak, S_4xS_5xS_6, Muon, soft-KL distill, RL, eval & search)!")


def test_10_stage2_pool_and_val_unfiltered():
    """Verify Stage 2 upgrades: (1) decoupled val_unfiltered gradients, (2) historical own-run pool in CompleteGameCollector
    with recurrent hist_gru_d>0 & zero test baselines, and (3) v13_oak_v4_stage2.toml strict parsing."""
    import tempfile
    from dataclasses import asdict
    from pathlib import Path
    import numpy as np
    import torch.nn.functional as F
    from train_v13_oak import (
        CompleteGameCollector,
        _safe_policy_probs,
        _seed_historical_pool,
        build_bptt_chunks,
        complete_game_returns_and_advantages,
        complete_game_sarsa_targets,
        compute_isotonic_wld_calibration,
        flat_rl_step_v13,
        make_envs,
        measure_trunk_grad_split,
        parse_args_with_config,
    )

    # 10a. Strict TOML parsing of v13_oak_v4_stage2.toml & v13_oak_v4_phaseB.toml + adaptive KL-target cooldown math
    from train_v13_oak import effective_desired_kl, lr_and_magnet_v13

    s2_cfg = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "configs", "v13_oak_v4_stage2.toml"))
    assert os.path.isfile(s2_cfg), f"missing config: {s2_cfg}"
    a2 = parse_args_with_config(["/tmp/v13_v4_s2_test", "--config", s2_cfg, "--mode", "rl"])
    assert a2.hist_gru_d == 128 and a2.bptt_len == 8
    assert abs(a2.gae_lambda - 0.50) < 1e-9 and abs(a2.td_lambda - 0.65) < 1e-9
    assert a2.games_per_iter == 8192 and a2.minibatch == 16384 and a2.microbatch == 4096 and a2.games == 8192
    assert abs(a2.pool_frac - 0.10) < 1e-9 and a2.pool_size == 8 and a2.pool_every == 50
    assert a2.adv_filt_mode == "abs" and a2.val_unfiltered is True
    assert a2.at_cap == "bootstrap" and a2.compile == "autotune"
    assert abs(a2.chunk_ht_top - 0.35) < 1e-9 and abs(a2.chunk_ht_low - 0.23) < 1e-9 and abs(a2.rnad_frac - 0.25) < 1e-9
    assert a2.ovo_per_step == 64
    assert a2.val_rank_w == 0.0 and a2.val_cal_every == 100 and a2.eval_every == 100

    # Verify branchless _sort4_desc matches torch.sort bit-for-bit across random & tied inputs
    from oak_rby5_model import _sort4_desc
    x_s4 = torch.randn(32, 6, 6, 4)
    x_s4[0, 0, 0] = torch.tensor([0.5, 0.5, 0.2, 0.5])
    assert torch.equal(_sort4_desc(x_s4), torch.sort(x_s4, dim=-1, descending=True).values)

    pb_cfg = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "configs", "v13_oak_v4_phaseB.toml"))
    assert os.path.isfile(pb_cfg), f"missing config: {pb_cfg}"
    ab = parse_args_with_config(["/tmp/v13_v4_pb_test", "--config", pb_cfg, "--mode", "rl"])
    assert ab.at_cap == "bootstrap"
    assert abs(ab.desired_kl - 0.0045) < 1e-9 and abs(ab.desired_kl_end - 0.0010) < 1e-9
    assert abs(ab.mutated_frac - 0.05) < 1e-9 and abs(ab.random_frac - 0.05) < 1e-9
    assert ab.cooldown_iters == 200 and ab.cooldown_save_every == 25 and ab.stop_after_cooldown is True
    # Verify geometric KL target annealing & that lr_and_magnet_v13 preserves adaptive_lr when desired_kl_end > 0
    k_start = effective_desired_kl(4001, 0.0045, 0.0010, 4001, 200)
    k_mid = effective_desired_kl(4100, 0.0045, 0.0010, 4001, 200)
    k_end = effective_desired_kl(4200, 0.0045, 0.0010, 4001, 200)
    assert abs(k_start - 0.0045) < 1e-9 and abs(k_end - 0.0010) < 1e-9 and 0.0020 < k_mid < 0.0023, (k_start, k_mid, k_end)
    lr_cd, _, _, in_cd = lr_and_magnet_v13(
        0.0, 4100, schedule="adaptive", lr_floor=5e-7, lr_ceil=2e-4, adaptive_lr=4.2e-6,
        desired_kl_end=0.0010, cooldown_from=4001, cooldown_iters=200,
    )
    assert in_cd and abs(lr_cd - 4.2e-6) < 1e-12, (lr_cd, in_cd)

    # 10b. Decoupled val_row_w vs row_w + pairwise val_rank_w: row_w=0 + val_row_w=1 gives ZERO policy grad & NONZERO value+Q grad!
    torch.manual_seed(1010)
    ids, floats, legal = _make_realistic_obs(B=8, seed=1010)
    cfg_r = OakRby5Config(d=64, layers=2, heads=4, ff=128, emb=16, pair_bias=True, extra_obs_v2=True, q_head=True, pp_aux=False, belief_head=False, hist_gru_d=32)
    m = OakRby5Model(cfg_r).train()
    act = legal.float().argmax(dim=-1)
    _, slp, _ = _safe_policy_probs(torch.randn(8, 9), legal > 0)
    adv = torch.randn(8)
    tgt_v = F.softmax(torch.randn(8, 3), dim=-1)
    q_tgt = torch.full((8,), 0.5)
    w_zero = torch.zeros(8)
    w_ones = torch.ones(8)
    gs = measure_trunk_grad_split(
        m, ids, floats, legal, act, slp, adv, tgt_v, q_tgt,
        None, None, None, None, None,
        amp=False, clip=0.20, kl_coef=0.10, magnet_t=torch.tensor(0.005),
        q_coef=1.0, pp_w=0.0, bel_w=0.0,
        row_w=w_zero, val_row_w=w_ones, val_rank_w=0.5,
    )
    assert gs["p"] == 0.0 and gs["v"] > 0.0 and gs["q"] > 0.0, gs
    assert gs["hist_p"] == 0.0 and gs["hist_v"] > 0.0 and gs["hist_q"] > 0.0, gs
    # Also verify flat_rl_step_v13 with row_w=0, val_row_w=1, val_rank_w=0.5 produces finite vrk > 0 and zero NaN
    loss_u, m_u = flat_rl_step_v13(
        m, ids, floats, legal, act, slp, adv, tgt_v, q_tgt, w_zero,
        None, None, None, None, None,
        amp=False, clip=0.20, policy_coef=1.0, vf_coef=1.0, kl_coef=0.10,
        magnet_t=torch.tensor(0.005), q_coef=1.0, pp_w=0.0, bel_w=0.0,
        val_row_w=w_ones, val_rank_w=0.5,
    )
    assert torch.isfinite(loss_u) and loss_u.item() > 0.0 and float(m_u["vrk"]) > 0.0, m_u
    loss_u.backward()

    # 10b2. Isotonic WLD calibration decomposition: miscalibrated (overconfident) probs should have big cal_KL,
    # while perfectly calibrated probs should have cal_KL ~ 0 and raw_bce ≈ iso_H!
    rng_c = np.random.default_rng(1234)
    n_traj = 2000
    true_p = rng_c.uniform(0.15, 0.85, size=n_traj)
    rew_c = np.where(rng_c.random(n_traj) < true_p, 1, -1).astype(np.int8)
    # Overconfident miscalibrated prediction: push logits by 2.5x!
    logit_t = np.log(true_p / (1.0 - true_p))
    p_over = 1.0 / (1.0 + np.exp(-2.5 * logit_t))
    pr_good = torch.tensor(np.stack([true_p, 1.0 - true_p, np.zeros_like(true_p)], axis=-1), dtype=torch.float32)
    pr_bad = torch.tensor(np.stack([p_over, 1.0 - p_over, np.zeros_like(p_over)], axis=-1), dtype=torch.float32)
    st_c = torch.arange(n_traj, dtype=torch.long)
    ln_c = torch.ones(n_traj, dtype=torch.long)
    rw_t = torch.from_numpy(rew_c)
    cal_good = compute_isotonic_wld_calibration(pr_good, st_c, ln_c, rw_t, n_bins=256)
    cal_bad = compute_isotonic_wld_calibration(pr_bad, st_c, ln_c, rw_t, n_bins=256)
    assert cal_bad["cal_kl"] > 0.05 and cal_good["cal_kl"] < 0.02, (cal_good, cal_bad)
    assert abs(cal_bad["iso_bce"] - cal_good["iso_bce"]) < 0.03, (cal_good, cal_bad)  # same ranking skill!

    # 10b3. Truncated (capped bootstrapped) trajectories MUST be excluded from isotonic calibration & bootstrapped in CompleteGameBuffer!
    pr_mix = torch.cat([pr_good, torch.tensor([[0.99, 0.005, 0.005]] * 400, dtype=torch.float32)], dim=0)
    rw_mix = torch.cat([rw_t, torch.zeros(400, dtype=torch.int8)], dim=0)  # fake 0.5 draws if not excluded!
    st_mix = torch.arange(n_traj + 400, dtype=torch.long)
    ln_mix = torch.ones(n_traj + 400, dtype=torch.long)
    tr_mix = torch.cat([torch.zeros(n_traj, dtype=torch.bool), torch.ones(400, dtype=torch.bool)], dim=0)
    cal_excl = compute_isotonic_wld_calibration(pr_mix, st_mix, ln_mix, rw_mix, tr_mix, n_bins=256)
    assert cal_excl["n"] == cal_good["n"] and abs(cal_excl["raw_bce"] - cal_good["raw_bce"]) < 1e-9, (cal_excl, cal_good)

    buf_b = CompleteGameBuffer(n_games=2, at_cap="bootstrap", max_turns=10)
    m_all = torch.tensor([True, True, True, True], dtype=torch.bool)
    buf_b.add_step(
        0, 2, m_all,
        torch.zeros((4, IDS_DIM), dtype=torch.int16),
        torch.zeros((4, FLOATS_DIM), dtype=torch.float16),
        torch.ones((4, 9), dtype=torch.uint8),
        torch.zeros((4,), dtype=torch.int16),
        torch.zeros((4, 9), dtype=torch.float32),
        torch.tensor([[0.8, 0.15, 0.05], [0.15, 0.8, 0.05], [0.2, 0.75, 0.05], [0.75, 0.2, 0.05]], dtype=torch.float16),
        torch.tensor([0.82, 0.18, 0.22, 0.78], dtype=torch.float32),
        torch.tensor([0.82, 0.18, 0.22, 0.78], dtype=torch.float32),
        torch.zeros((4,), dtype=torch.float32),
    )
    # Game 0 wins (+1) at turn 5; Game 1 hits turn cap (outcome=0, prev_turn=10) -> MUST be flagged truncated=True!
    buf_b.end_games(0, torch.tensor([True, True]), torch.tensor([1, 0], dtype=torch.int8), torch.tensor([5, 10], dtype=torch.int16))
    assert buf_b.n_capped == 1
    db = buf_b.take()
    assert buf_b.n_capped == 0
    assert db["truncated"].tolist() == [False, False, True, True], db["truncated"].tolist()
    tv_b, adv_b = complete_game_returns_and_advantages(
        db["probs"], db["start"], db["length"], db["reward"], db["truncated"], td_lambda=0.65, gae_lambda=0.50,
    )
    qt_b, _ = complete_game_sarsa_targets(db["q_exp"], db["q_pick"], db["start"], db["length"], db["reward"], db["truncated"])
    # Game 1 (rows 2, 3) is capped-bootstrapped -> retains its own V(s) & q_exp, zero fake Draw pull & zero terminal adv!
    assert abs(adv_b[2].item()) < 1e-6 and abs(adv_b[3].item()) < 1e-6, adv_b
    assert abs(tv_b[2, 2].item() - 0.05) < 1e-3 and abs(qt_b[2].item() - 0.22) < 1e-5, (tv_b[2], qt_b[2])

    # 10b4. PLRMidgameArchive anti-stall-poisoning guards:
    #   (a) P(Draw)=1.0 deadlock gets score 0.0 & blocked; (b) turn > max_turn blocked;
    #   (c) PLR-restored games (from_plr=True) can NEVER self-clone back into archive; (d) FIFO ring-buffer eviction!
    from train_v13_oak import PLRMidgameArchive

    class _DummyPlrEnv:
        def __init__(self, n_games: int):
            self.n_games = n_games
            self.obs = {"first": torch.ones(2 * n_games, dtype=torch.uint8)}
            self.saved = []
            self.restored = []
        def snap_reserve(self, cap: int): pass
        def snap_save(self, sids, gids): self.saved.append((sids.tolist(), gids.tolist()))
        def snap_restore(self, gids, sids, seeds): self.restored.append((gids.tolist(), sids.tolist()))

    denv = _DummyPlrEnv(4)
    arch = PLRMidgameArchive(denv, cap=64, min_turn=8, max_turn=80, max_draw_prob=0.40, min_fill=1, insert_per_step=16)
    fl_d = torch.zeros((8, FLOATS_DIM), dtype=torch.float32)
    fl_d[:, 0:40:10] = 1.0  # 4 alive each -> 8 total <= 10
    raw_d = {
        "valid": torch.ones(8, dtype=torch.uint8),
        "forced": torch.zeros(8, dtype=torch.uint8),
        "turn": torch.tensor([20, 20, 150, 25], dtype=torch.int16),  # g2=turn 150 (>80!)
        "floats": fl_d,
    }
    # g0: true 50/50 decisive (S=1.0); g1: deadlocked Draw (S=0.0, d=0.98 blocked); g2: late turn 150 (blocked); g3: 70/30 (S=0.84)
    vp_d = torch.tensor([
        [0.50, 0.50, 0.00], [0.50, 0.50, 0.00],
        [0.01, 0.01, 0.98], [0.01, 0.01, 0.98],
        [0.50, 0.50, 0.00], [0.50, 0.50, 0.00],
        [0.70, 0.30, 0.00], [0.30, 0.70, 0.00],
    ], dtype=torch.float32)
    rng_d = np.random.default_rng(7)
    n_ins = arch.record_candidates(denv, raw_d, vp_d, None, rng_d)
    assert n_ins == 2 and set(denv.saved[-1][1]) == {0, 3}, (n_ins, denv.saved)
    assert abs(arch.scores[0] - 1.0) < 1e-6 and abs(arch.scores[1] - 0.84) < 1e-6, arch.scores[:2]
    # Fill to min_fill=8 so maybe_restore_ended activates
    while arch.size < arch.min_fill:
        arch.record_candidates(denv, raw_d, vp_d, None, rng_d)
    # Restore g0 & g3 from PLR -> from_plr=True MUST block self-cloning on subsequent turns even after active_snap clears!
    n_rst = arch.maybe_restore_ended(denv, torch.tensor([True, False, False, True]), 1.0, None, rng_d)
    assert n_rst == 2 and bool(arch.from_plr[0]) and bool(arch.from_plr[3]), (n_rst, arch.from_plr)
    # Step 1 after restore refreshes active_snap (g0, g3) and inserts 0 new snapshots
    assert arch.record_candidates(denv, raw_d, vp_d, None, rng_d) == 0
    # Step 2 after restore: active_snap is -1, yet from_plr MUST STILL block re-archiving!
    assert arch.record_candidates(denv, raw_d, vp_d, None, rng_d) == 0
    # Ending g0 clears from_plr[0], allowing fresh natural game g0 to insert again
    arch.maybe_restore_ended(denv, torch.tensor([True, False, False, False]), 0.0, None, rng_d)
    assert not bool(arch.from_plr[0]) and arch.record_candidates(denv, raw_d, vp_d, None, rng_d) == 1
    # FIFO ring-buffer wraparound test: fill all 64 slots, verify next insert overwrites sid=0 even with lower score!
    while arch.size < arch.cap:
        arch.record_candidates(denv, raw_d, vp_d, None, rng_d)
    assert arch.size == 64 and arch.write_ptr == 0
    vp_lo = vp_d.clone()
    vp_lo[0] = torch.tensor([0.90, 0.10, 0.00])
    vp_lo[1] = torch.tensor([0.10, 0.90, 0.00])  # S = 0.36 < 1.0
    arch.record_candidates(denv, raw_d, vp_lo, None, rng_d)
    assert arch.write_ptr == 1 and abs(arch.scores[0] - 0.36) < 1e-6, (arch.write_ptr, arch.scores[0])

    # 10c. _seed_historical_pool loads strictly own-run `ema_*.pt` <= max_iter (ignores other .pt files!)
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        for it_n in (100, 200, 300, 500):
            torch.save({"cfg": asdict(cfg_r), "ema": m.state_dict()}, td_p / f"ema_{it_n}.pt")
        # Distractor baseline checkpoint must NEVER be picked up!
        torch.save({"cfg": asdict(cfg_r), "ema": m.state_dict()}, td_p / "v11_swa.pt")
        torch.save({"cfg": asdict(cfg_r), "ema": m.state_dict()}, td_p / "swa.pt")
        pool_m = OakRby5Model(cfg_r).eval()
        snaps = _seed_historical_pool(td_p, pool_m, max_iter=300, max_snaps=2)
        assert [s[0] for s in snaps] == [200, 300], [s[0] for s in snaps]

    # 10d. Live CompleteGameCollector with recurrent pool_opp (pool_frac=0.50) + PLR + val_unfiltered BPTT chunks!
    repo = Path(__file__).resolve().parents[2]
    tables = str(repo / "selfplay/data/tables")
    teams_dir = str(repo / "selfplay/teams/superpool/gen1ou")
    if Path(tables).is_dir() and Path(teams_dir).is_dir():
        envs = make_envs(8, 2, 707, tables, (teams_dir,), lanes=2, max_turns=40)
        pool_opp = OakRby5Model(cfg_r).eval()
        col = CompleteGameCollector(
            envs, torch.device("cpu"), cfg_r, at_cap="draw", max_turns=40,
            midgame_reset_frac=0.20, midgame_cap=32, seed=707,
        )
        try:
            cg_data, cstats = col.run(
                m.eval(), amp=False, gen=torch.Generator().manual_seed(707),
                games_per_iter=8, pool_opp=pool_opp, pool_frac=0.50,
            )
            assert cstats["pool_games"] > 0 and cg_data["ids"].shape[0] > 0, cstats
            # Verify h_opp was actively updated for opponent rows
            assert any(h.abs().sum().item() > 0.0 for h in col.h_opp), "pool_opp recurrent state never updated!"
            # Verify build_bptt_chunks with val_unfiltered=True keeps 100% valid rows in val_w while filtering row_w
            f_tv, f_adv = complete_game_returns_and_advantages(
                cg_data["probs"], cg_data["start"], cg_data["length"],
                cg_data["reward"], cg_data["truncated"], td_lambda=0.85, gae_lambda=0.80,
            )
            f_qt, _ = complete_game_sarsa_targets(
                cg_data["q_exp"], cg_data["q_pick"], cg_data["start"],
                cg_data["length"], cg_data["reward"], cg_data["truncated"],
            )
            n_d = int(cg_data["ids"].shape[0])
            kept_half = torch.arange(0, n_d, 2)
            chunks = build_bptt_chunks(
                cg_data, f_adv, f_tv, f_qt, kept_half, torch.ones(kept_half.numel()),
                seq_len=8, device=torch.device("cpu"), val_unfiltered=True,
            )
            assert int(chunks["val_w"].sum().item()) == n_d
            assert int(chunks["row_w"].sum().item()) == int(kept_half.numel())

            # Verify fused+bucketed acting path & chunk-level Stratified HT unbiasedness!
            from train_v13_oak import _act_v13_fused_rec
            col_f = CompleteGameCollector(
                envs, torch.device("cpu"), cfg_r, act_fused_fn=_act_v13_fused_rec,
                at_cap="bootstrap", max_turns=40, midgame_reset_frac=0.20, midgame_cap=32, seed=708,
            )
            try:
                cg_f, cstats_f = col_f.run(
                    m.eval(), amp=False, gen=torch.Generator().manual_seed(708),
                    games_per_iter=8, pool_opp=pool_opp, pool_frac=0.50,
                )
            finally:
                for w in col_f.workers:
                    w.close()
            assert cstats_f["pool_games"] > 0 and cg_f["ids"].shape[0] > 0, cstats_f
            # Check chunk HT keeps ~50% chunks and preserves unbiased total val_w sum (~n_d)!
            f_tv_f, f_adv_f = complete_game_returns_and_advantages(
                cg_f["probs"], cg_f["start"], cg_f["length"], cg_f["reward"], cg_f["truncated"],
            )
            f_qt_f, _ = complete_game_sarsa_targets(
                cg_f["q_exp"], cg_f["q_pick"], cg_f["start"], cg_f["length"], cg_f["reward"], cg_f["truncated"],
            )
            n_df = int(cg_f["ids"].shape[0])
            ch_full = build_bptt_chunks(
                cg_f, f_adv_f, f_tv_f, f_qt_f, torch.arange(0, n_df, 2), torch.ones(len(range(0, n_df, 2))),
                seq_len=8, device=torch.device("cpu"), val_unfiltered=True,
            )
            ch_ht = build_bptt_chunks(
                cg_f, f_adv_f, f_tv_f, f_qt_f, torch.arange(0, n_df, 2), torch.ones(len(range(0, n_df, 2))),
                seq_len=8, device=torch.device("cpu"), val_unfiltered=True,
                chunk_ht_top=0.35, chunk_ht_low=0.23, gen=torch.Generator().manual_seed(42),
            )
            assert int(ch_ht["n_chunks"].item()) < int(ch_full["n_chunks"].item()), (ch_ht["n_chunks"], ch_full["n_chunks"])
            assert float(ch_ht["val_w"].sum().item()) > 0.5 * n_df
            # Also verify flat_rl_step_v13 with ref_row_w (unbiased R-NaD subsample) runs cleanly
            sl_r = torch.arange(min(4, int(ch_ht["n_chunks"].item())))
            l_ht, m_ht = flat_rl_step_v13(
                m.train(),
                ch_ht["ids"][sl_r].reshape(-1, IDS_DIM),
                ch_ht["floats"][sl_r].reshape(-1, FLOATS_DIM),
                ch_ht["legal"][sl_r].reshape(-1, 9),
                ch_ht["action"][sl_r].reshape(-1),
                ch_ht["safe_logp"][sl_r].reshape(-1, 9),
                ch_ht["adv"][sl_r].reshape(-1),
                ch_ht["tgt_v"][sl_r].reshape(-1, 3),
                ch_ht["q_tgt"][sl_r].reshape(-1),
                ch_ht["row_w"][sl_r].reshape(-1),
                None, None, None, None, None,
                amp=False, clip=0.20, policy_coef=1.0, vf_coef=1.0, kl_coef=0.10,
                magnet_t=torch.tensor(0.005), q_coef=1.0, pp_w=0.0, bel_w=0.0,
                rnad_eta=0.02,
                ref_safe_logp=ch_ht["safe_logp"][sl_r].reshape(-1, 9).half(),
                ref_row_w=ch_ht["row_w"][sl_r].reshape(-1) * 4.0,
                val_row_w=ch_ht["val_w"][sl_r].reshape(-1),
                h_in=ch_ht["h_init"][sl_r], seq_len=8,
            )
            assert torch.isfinite(l_ht), m_ht
            l_ht.backward()
        finally:
            col.close()

    print("[PASS] test_10 Stage-2 upgrades (val_unfiltered, recurrent historical own-run pool, v13_oak_v4_stage2.toml)!")


if __name__ == "__main__":
    test_1_params_and_fast_paths()
    test_2_permutation_equivariance()
    test_3_gradient_isolation_and_budget()
    test_4_targets_rl_distill_and_eval_loader()
    test_5_toml_config_loading_and_validation()
    test_6_exact_oak_complete_games()
    test_7_extra_obs_v2_shrink_perturb_and_eg1v1()
    test_8_recurrent_hist_gru_and_plr_midgame_curriculum()
    test_9_oak_tiny_1m_models_distill_rl_and_search()
    test_10_stage2_pool_and_val_unfiltered()
    print("\nALL v13 OAK TESTS PASSED!")
