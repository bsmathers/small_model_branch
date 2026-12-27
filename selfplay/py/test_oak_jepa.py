#!/usr/bin/env python3
"""Unit tests for JEPA + RL + Search modules (oak_jepa.py, oak_tiny_models.py, train_v13_oak.py, train_jepa_search.py)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from oak_jepa import (  # noqa: E402
    ActionJepaHead,
    JointActionJepaWorldModel,
    compute_jepa_multistep_loss,
    encode_root_latents,
    solve_regularized_nash_1ply,
)
from oak_rby5_model import _safe_policy_probs  # noqa: E402
from oak_tiny_models import OakTinyConfig, build_oak_tiny_model  # noqa: E402
from test_v13_oak import _make_realistic_obs  # noqa: E402
from train_v13_oak import (  # noqa: E402
    _format_grad_split,
    flat_rl_step_v13,
    load_init_weights,
    measure_trunk_grad_split,
    parse_args_with_config,
)


def _permute_moves(ids: torch.Tensor, floats: torch.Tensor, legal: torch.Tensor, perm_mv: list[int]):
    mp = torch.tensor(perm_mv, dtype=torch.long)
    ids_m, fl_m, leg_m = ids.clone(), floats.clone(), legal.clone()
    ids_m[:, 12:16] = ids[:, 12:16][:, mp]
    fl_m[:, 6:10] = floats[:, 6:10][:, mp]
    fl_m[:, 532:536] = floats[:, 532:536][:, mp]
    dm = fl_m[:, 175:463].view(ids.shape[0], 6, 6, 8)
    dm[:, 0, :, 0:4] = dm[:, 0, :, mp]
    leg_m[:, 0:4] = legal[:, 0:4][:, mp]
    return ids_m, fl_m, leg_m


def test_1_jepa_tiny_models_and_equivariance():
    """Verify OakNano + OakPerceiver with jepa_head & jepa_val_refine: init parity, S_4 move equivariance, warm-start."""
    torch.manual_seed(11)
    ids, floats, legal = _make_realistic_obs(B=6, seed=11)

    for arch in ("oak_nano", "oak_perceiver"):
        cfg_plain = OakTinyConfig(arch=arch, d=64, layers=2 if arch == "oak_nano" else 1, heads=4, ff=128, d_lat=64, lat_layers=2, lat_heads=4, lat_ff=128)
        cfg_jepa = OakTinyConfig(
            arch=arch, d=64, layers=2 if arch == "oak_nano" else 1, heads=4, ff=128,
            d_lat=64, lat_layers=2, lat_heads=4, lat_ff=128,
            jepa_head=True, jepa_proj_dim=64, jepa_val_refine=True,
        )
        m_plain = build_oak_tiny_model(cfg_plain).eval()
        m_jepa = build_oak_tiny_model(cfg_jepa).eval()

        # Warm-start JEPA model from non-JEPA checkpoint with perturb_beta=0.0 -> must preserve jepa_head init!
        st = load_init_weights(m_jepa, m_plain.state_dict(), shrink_alpha=1.0, perturb_beta=0.0)
        assert st["new"] > 0 and st["skipped"] == 0, st
        assert m_jepa.jepa_head.transition.w_gate.weight.abs().sum().item() > 0.0, "jepa_head weights were zeroed!"
        assert m_jepa.jepa_head.transition.w_out.weight.abs().sum().item() == 0.0, "w_out should stay zero-init!"

        with torch.no_grad():
            lp_p, vp_p = m_plain(ids, floats, legal, hard_mask=False)
            lp_j, vp_j = m_jepa(ids, floats, legal, hard_mask=False)
            fv_j = m_jepa.forward_value(ids, floats, legal)
            # Zero-init val_refine_gate means step-0 value matches pretrained plain model bit-for-bit!
            assert (lp_p - lp_j).abs().max().item() < 1e-5
            assert (vp_p - vp_j).abs().max().item() < 1e-5
            assert (vp_j - fv_j).abs().max().item() < 1e-5

            # Activate non-zero transition & refine gate, then verify strict S_4 move equivariance!
            m_jepa.jepa_head.transition.w_out.weight.normal_(0.0, 0.05)
            m_jepa.jepa_head.val_refine_gate.fill_(0.4)
            lp0, vp0, _, aux0 = m_jepa(ids, floats, legal, return_aux=True, hard_mask=False)
            fv0 = m_jepa.forward_value(ids, floats, legal)
            assert (vp0 - fv0).abs().max().item() < 1e-5, "forward_value must match forward when jepa_val_refine=True"

            perm_mv = [2, 0, 3, 1]
            ids_m, fl_m, leg_m = _permute_moves(ids, floats, legal, perm_mv)
            lp1, vp1, _, aux1 = m_jepa(ids_m, fl_m, leg_m, return_aux=True, hard_mask=False)
            v_err = (vp0 - vp1).abs().max().item()
            jv0 = aux0["jepa_v_all"][:, perm_mv]
            jv1 = aux1["jepa_v_all"][:, :4]
            jv_err = (jv0 - jv1).abs().max().item()
            assert v_err < 1e-4 and jv_err < 1e-4, (arch, v_err, jv_err)

    print("[PASS] test_1 OakNano & OakPerceiver JEPA warm-start, zero-init parity, and S_4 equivariance")


def test_2_multistep_jepa_loss_and_grad_budget():
    """Verify K=2 SPR/EfficientZero/TD-MPC2 JEPA loss, exact trunk gradient scaling, and PPO step integration."""
    torch.manual_seed(22)
    B, K = 16, 2
    ids, floats, legal = _make_realistic_obs(B=B, seed=22)
    cfg = OakTinyConfig(arch="oak_nano", d=64, layers=2, heads=4, ff=128, jepa_head=True, jepa_proj_dim=64, jepa_val_refine=True)
    m = build_oak_tiny_model(cfg).train()
    ema = build_oak_tiny_model(cfg).eval().requires_grad_(False)
    ema.load_state_dict(m.state_dict())

    act = legal.float().argmax(dim=-1)
    _, slp, _ = _safe_policy_probs(torch.randn(B, 9), legal > 0)
    adv = torch.randn(B)
    tgt_v = F.softmax(torch.randn(B, 3), dim=-1)
    q_tgt = torch.full((B,), 0.5)
    row_w = torch.ones(B)

    with torch.no_grad():
        _, _, _, aux_e = ema(ids, floats, legal, return_aux=True, hard_mask=False)
        p_e = ema.jepa_head.project(aux_e["cls"])
        u_e = aux_e["act_tokens"][torch.arange(B), act.long()]
    # Build K=2 future targets
    ema_proj = torch.stack([p_e.roll(-1, dims=0), p_e.roll(-2, dims=0)], dim=1)
    ema_act = u_e.roll(-1, dims=0).unsqueeze(1)
    tgt_vf = torch.stack([tgt_v.roll(-1, dims=0), tgt_v.roll(-2, dims=0)], dim=1)
    valid_f = torch.ones((B, K), dtype=torch.bool)
    valid_f[-1, :] = False
    valid_f[-2, 1] = False

    # 1. Exact trunk gradient scaling check: trunk_scale=0.0 -> exact 0.0 trunk grad; 0.15 -> exact 0.15x of 1.0!
    gs0 = measure_trunk_grad_split(
        m, ids, floats, legal, act, slp, adv, tgt_v, q_tgt, None, None, None, None, None,
        amp=False, clip=0.2, kl_coef=0.1, magnet_t=torch.tensor(0.005), q_coef=0.0, pp_w=0.0, bel_w=0.0,
        jepa_w=0.5, jepa_trunk_scale=0.0, jepa_ema_proj=ema_proj, jepa_ema_act=ema_act, jepa_tgt_v=tgt_vf, jepa_valid=valid_f,
    )
    gs15 = measure_trunk_grad_split(
        m, ids, floats, legal, act, slp, adv, tgt_v, q_tgt, None, None, None, None, None,
        amp=False, clip=0.2, kl_coef=0.1, magnet_t=torch.tensor(0.005), q_coef=0.0, pp_w=0.0, bel_w=0.0,
        jepa_w=0.5, jepa_trunk_scale=0.15, jepa_ema_proj=ema_proj, jepa_ema_act=ema_act, jepa_tgt_v=tgt_vf, jepa_valid=valid_f,
    )
    gs100 = measure_trunk_grad_split(
        m, ids, floats, legal, act, slp, adv, tgt_v, q_tgt, None, None, None, None, None,
        amp=False, clip=0.2, kl_coef=0.1, magnet_t=torch.tensor(0.005), q_coef=0.0, pp_w=0.0, bel_w=0.0,
        jepa_w=0.5, jepa_trunk_scale=1.0, jepa_ema_proj=ema_proj, jepa_ema_act=ema_act, jepa_tgt_v=tgt_vf, jepa_valid=valid_f,
    )
    assert gs0["jepa"] == 0.0, gs0
    ratio = gs15["jepa"] / max(gs100["jepa"], 1e-12)
    assert abs(ratio - 0.15) < 1e-3, (ratio, gs15["jepa"], gs100["jepa"])
    assert "jepa=" in _format_grad_split(gs15)

    # 2. Full flat_rl_step_v13 with JEPA + jepa_pol_w backward pass (no NaNs, jepa_head receives grads)
    m.zero_grad(set_to_none=True)
    loss, met = flat_rl_step_v13(
        m, ids, floats, legal, act, slp, adv, tgt_v, q_tgt, row_w,
        None, None, None, None, None,
        amp=False, clip=0.2, policy_coef=1.0, vf_coef=2.0, kl_coef=0.1, magnet_t=torch.tensor(0.005),
        q_coef=0.0, pp_w=0.0, bel_w=0.0, val_row_w=row_w,
        jepa_w=0.5, jepa_trunk_scale=0.15, jepa_pol_w=0.05,
        jepa_ema_proj=ema_proj, jepa_ema_act=ema_act, jepa_tgt_v=tgt_vf, jepa_valid=valid_f,
    )
    loss.backward()
    assert torch.isfinite(loss) and met["jepa"].item() > 0.0
    assert m.jepa_head.transition.w_out.weight.grad.abs().sum().item() > 0.0
    assert m.jepa_head.val_refine_gate.grad is not None

    # 2b. Verify bf16 cls/act_tokens outside autocast (exact CUDA amp path!) work with zero dtype error
    l_bf16, _ = compute_jepa_multistep_loss(
        m.jepa_head, m.value_head, aux_e["cls"].bfloat16(), u_e.bfloat16(),
        ema_proj.half(), ema_act.half(), tgt_vf, valid_f, trunk_scale=0.15,
    )
    assert torch.isfinite(l_bf16)

    print(f"[PASS] test_2 K=2 JEPA PPO loss + exact trunk grad budget (ratio={ratio:.4f}, jepa_loss={met['jepa'].item():.4f})")


def test_3_joint_action_world_model_and_nash_solver():
    """Verify JointActionJepaWorldModel 9x9 payoff matrix + ExMMD regularized Nash solver + oak_nano_jepa.toml."""
    torch.manual_seed(33)
    B = 4
    ids, floats, legal = _make_realistic_obs(B=B, seed=33)
    cfg = OakTinyConfig(arch="oak_nano", d=64, layers=2, heads=4, ff=128)
    backbone = build_oak_tiny_model(cfg).eval()
    z, u_all, lg, v = encode_root_latents(backbone, ids, floats, legal, amp=False)
    assert z.shape == (B, 64) and u_all.shape == (B, 9, 64) and lg.shape == (B, 9) and v.shape == (B, 3)

    wm = JointActionJepaWorldModel(64, 64, proj_dim=64).eval()
    wm.init_value_from(backbone.value_head)
    win_mat, v_mat = wm.predict_payoff_matrix(z, u_all, u_all)
    assert win_mat.shape == (B, 9, 9) and v_mat.shape == (B, 9, 9, 3)
    assert bool((win_mat >= 0.0).all() and (win_mat <= 1.0).all())

    # Exact zero-sum game test: dominated move vs dominant move
    # Action 0 beats everything (0.9 vs opp 0, 0.8 vs opp 1); Action 1 loses to everything (0.1, 0.2)
    M = torch.tensor([[[0.9, 0.8], [0.1, 0.2]]], dtype=torch.float32)
    prior = torch.tensor([[0.5, 0.5]], dtype=torch.float32)
    leg2 = torch.tensor([[True, True]])
    p1, p2 = solve_regularized_nash_1ply(M, prior, prior, leg2, leg2, beta1=0.05, beta2=0.05, n_iters=40)
    assert p1[0, 0].item() > 0.99 and p2[0, 1].item() > 0.70, (p1, p2)

    # Matching Pennies symmetric zero-sum game -> Nash equilibrium must be exact (0.5, 0.5)
    M_mp = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]], dtype=torch.float32)
    p1_mp, p2_mp = solve_regularized_nash_1ply(M_mp, prior, prior, leg2, leg2, beta1=0.05, beta2=0.05, n_iters=40)
    assert abs(p1_mp[0, 0].item() - 0.5) < 1e-4 and abs(p2_mp[0, 0].item() - 0.5) < 1e-4, (p1_mp, p2_mp)

    # Strict TOML parsing of oak_nano_jepa.toml
    jepa_cfg = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "configs", "oak_nano_jepa.toml"))
    assert os.path.isfile(jepa_cfg), f"missing config: {jepa_cfg}"
    aj = parse_args_with_config(["/tmp/oak_nano_jepa_test", "--config", jepa_cfg, "--mode", "rl"])
    assert aj.arch == "oak_nano" and aj.jepa_head is True and aj.jepa_val_refine is True
    assert abs(aj.jepa_w - 0.50) < 1e-9 and aj.jepa_steps == 2 and abs(aj.jepa_trunk_scale - 0.15) < 1e-9
    assert aj.val_unfiltered is True and aj.at_cap == "bootstrap" and aj.kl_up_patience == 5

    print("[PASS] test_3 JointActionJepaWorldModel 9x9 payoff matrix + ExMMD Nash solver + oak_nano_jepa.toml")


if __name__ == "__main__":
    test_1_jepa_tiny_models_and_equivariance()
    test_2_multistep_jepa_loss_and_grad_budget()
    test_3_joint_action_world_model_and_nash_solver()
    print("\nALL OAK JEPA TESTS PASSED!")
