"""Comprehensive unit & end-to-end tests for v10 (Lever 2) upgrades:

1. Exact S_4 x S_5 x S_5 move/bench slot permutation equivariance (equivariant_roles=True).
2. Gen 1 PP==0 cliff & 0-PP-masked effective damage (gen1_features=True).
3. SwiGLU + Pre-RMSNorm trunk & CLS-only final layer leaf eval exact parity (forward_value).
4. Matchup-query Q.K policy head + Item 7 persistent noise + Muon w12/qkv split routing.
5. Expected SARSA 1-step targets (terminal outcomes, T=3 burst truncation, zero episode bleed).
6. 50/50 Attack/Switch hierarchical magnet exactness.
7. Zig + Python TeamExp3 pool-prior-balanced adaptive team sampling.
8. Zero torch._dynamo graph breaks on v10 flat_ppo_step_v9, _act_forward_q, and _ema_values_forward.
9. Full E2E distill_v65 (v10 flags) -> train_v9 (v10 flags + Exp3 + Q-filtering) -> save/resume -> load_selfplay.
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "selfplay" / "py"))

import evaluate as evalmod  # noqa: E402
import pkrl  # noqa: E402
from loxias_model import LoxiasConfig, LoxiasModel  # noqa: E402
from model import count_parameters  # noqa: E402
from muon import MuonAdamW, split_muon_param_groups  # noqa: E402
from train_v9 import (  # noqa: E402
    TeamExp3,
    _act_forward_q,
    _ema_values_forward,
    compute_sarsa_targets,
    flat_ppo_step_v9,
)

TABLES = str(ROOT / "selfplay" / "data" / "tables")
TEAMS_A = str(ROOT / "selfplay" / "teams" / "superpool" / "gen1ou")
TEAMS_B = str(ROOT / "selfplay" / "data" / "teams" / "hl_05_26" / "gen1ou")


def _v10_cfg(d: int = 64, layers: int = 2, ff: int = 128) -> LoxiasConfig:
    return LoxiasConfig(
        d=d, layers=layers, ff=ff, emb=16, value_hidden=64, value_layers=2,
        pair_bias=True, oppact_head=True, katago_heads=True,
        belief_heads=True, belief_input=True, belief_layer=1,
        last_token=True, qk_norm=True, softcap=30.0,
        mc_value_head=True, mc_heads=4, mc_prior_scale=0.35,
        swiglu=True, equivariant_roles=True, gen1_features=True,
        qk_policy=True, sarsa_q_head=True,
    )


def _dummy_obs(B: int = 4, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    ids = torch.zeros((B, 78), dtype=torch.int16)
    ids[:, 0:6] = torch.randint(1, 50, (B, 6), generator=g, dtype=torch.int16)
    ids[:, 6:12] = torch.randint(0, 6, (B, 6), generator=g, dtype=torch.int16)
    ids[:, 12:36] = torch.randint(1, 100, (B, 24), generator=g, dtype=torch.int16)
    ids[:, 36:42] = torch.randint(1, 50, (B, 6), generator=g, dtype=torch.int16)
    ids[:, 42:48] = torch.randint(0, 6, (B, 6), generator=g, dtype=torch.int16)
    ids[:, 48:72] = torch.randint(0, 100, (B, 24), generator=g, dtype=torch.int16)
    ids[:, 72:78] = torch.randint(0, 6, (B, 6), generator=g, dtype=torch.int16)

    floats = torch.rand((B, 526), generator=g, dtype=torch.float32) * 0.8 + 0.1
    # Make own/opp revealed flags clean 1.0 and alive HP > 0
    own = floats[:, 0:60].view(B, 6, 10)
    own[:, :, 1] = 0.0
    own[:, 0, 1] = 1.0
    opp = floats[:, 60:102].view(B, 6, 7)
    opp[:, :, 0] = 1.0
    opp[:, :, 2] = 0.0
    opp[:, 0, 2] = 1.0
    legal = torch.ones((B, 9), dtype=torch.uint8)
    legal[:, 3] = torch.randint(0, 2, (B,), generator=g, dtype=torch.uint8)
    legal[:, 8] = torch.randint(0, 2, (B,), generator=g, dtype=torch.uint8)
    pid = torch.randint(0, 50, (B, 36), generator=g, dtype=torch.int16)
    pfl = torch.rand((B, 18), generator=g, dtype=torch.float32)
    return ids, floats, legal, pid, pfl


def test_exact_slot_permutation_equivariance():
    """Verify exact S_4 (active moves) x S_5 (own bench) x S_5 (opp bench) permutation equivariance."""
    torch.manual_seed(11)
    model = LoxiasModel(_v10_cfg()).eval()
    B = 4
    ids, floats, legal, _, _ = _dummy_obs(B=B, seed=42)

    with torch.no_grad():
        lg0, v0, x0 = model(ids, floats, legal, features=True)
        q0 = model.sarsa_q_all(x0)
        mc0 = model.mc_value_from_global(x0[:, 0])

    # 1) Permute active move slots 0..3
    pm = torch.tensor([2, 0, 3, 1], dtype=torch.long)
    ids_m = ids.clone()
    fl_m = floats.clone()
    leg_m = legal.clone()
    ids_m[:, 12:16] = ids[:, 12:16][:, pm]
    fl_m[:, 6:10] = floats[:, 6:10][:, pm]
    dm_m = fl_m[:, 175:463].view(B, 6, 6, 8)
    dm_m[:, 0, :, 0:4] = dm_m[:, 0, :, 0:4][:, :, pm]
    leg_m[:, 0:4] = legal[:, 0:4][:, pm]

    with torch.no_grad():
        lg_m, v_m, x_m = model(ids_m, fl_m, leg_m, features=True)
        q_m = model.sarsa_q_all(x_m)
        mc_m = model.mc_value_from_global(x_m[:, 0])

    mv_ok = leg_m[:, 0:4] > 0
    sw_ok = leg_m[:, 4:9] > 0
    assert (lg_m[:, 0:4][mv_ok] - lg0[:, 0:4][:, pm][mv_ok]).abs().max().item() < 1e-5
    assert (lg_m[:, 4:9][sw_ok] - lg0[:, 4:9][sw_ok]).abs().max().item() < 1e-5
    assert (q_m[:, 0:4] - q0[:, 0:4][:, pm]).abs().max().item() < 1e-5
    assert (q_m[:, 4:9] - q0[:, 4:9]).abs().max().item() < 1e-5
    assert (v_m - v0).abs().max().item() < 1e-5
    assert (mc_m - mc0).abs().max().item() < 1e-5

    # 2) Permute own bench slots 1..5
    pb = torch.tensor([0, 3, 5, 1, 4, 2], dtype=torch.long)
    pb_sw = pb[1:] - 1  # [2, 4, 0, 3, 1]
    ids_b = ids.clone()
    fl_b = floats.clone()
    leg_b = legal.clone()
    ids_b[:, 0:6] = ids[:, 0:6][:, pb]
    ids_b[:, 6:12] = ids[:, 6:12][:, pb]
    ids_b[:, 12:36] = ids[:, 12:36].view(B, 6, 4)[:, pb].reshape(B, 24)
    fl_b[:, 0:60] = floats[:, 0:60].view(B, 6, 10)[:, pb].reshape(B, 60)
    fl_b[:, 175:463] = floats[:, 175:463].view(B, 6, 6, 8)[:, pb].reshape(B, 288)
    fl_b[:, 463:475] = floats[:, 463:475].view(B, 6, 2)[:, pb].reshape(B, 12)
    leg_b[:, 4:9] = legal[:, 4:9][:, pb_sw]

    with torch.no_grad():
        lg_b, v_b, x_b = model(ids_b, fl_b, leg_b, features=True)
        q_b = model.sarsa_q_all(x_b)
        mc_b = model.mc_value_from_global(x_b[:, 0])

    assert (lg_b[:, 0:4][legal[:, 0:4] > 0] - lg0[:, 0:4][legal[:, 0:4] > 0]).abs().max().item() < 1e-5
    assert (lg_b[:, 4:9][leg_b[:, 4:9] > 0] - lg0[:, 4:9][:, pb_sw][leg_b[:, 4:9] > 0]).abs().max().item() < 1e-5
    assert (q_b[:, 4:9] - q0[:, 4:9][:, pb_sw]).abs().max().item() < 1e-5
    assert (v_b - v0).abs().max().item() < 1e-5
    assert (mc_b - mc0).abs().max().item() < 1e-5

    # 3) Permute opponent bench slots 1..5
    po = torch.tensor([0, 4, 2, 5, 1, 3], dtype=torch.long)
    ids_o = ids.clone()
    fl_o = floats.clone()
    ids_o[:, 36:42] = ids[:, 36:42][:, po]
    ids_o[:, 42:48] = ids[:, 42:48][:, po]
    ids_o[:, 48:72] = ids[:, 48:72].view(B, 6, 4)[:, po].reshape(B, 24)
    fl_o[:, 60:102] = floats[:, 60:102].view(B, 6, 7)[:, po].reshape(B, 42)
    fl_o[:, 175:463] = floats[:, 175:463].view(B, 6, 6, 8)[:, :, po].reshape(B, 288)
    fl_o[:, 475:511] = floats[:, 475:511].view(B, 6, 6)[:, po].reshape(B, 36)

    with torch.no_grad():
        lg_o, v_o, x_o = model(ids_o, fl_o, legal, features=True)
        q_o = model.sarsa_q_all(x_o)
        mc_o = model.mc_value_from_global(x_o[:, 0])

    assert (lg_o[legal > 0] - lg0[legal > 0]).abs().max().item() < 1e-5
    assert (q_o - q0).abs().max().item() < 1e-5
    assert (v_o - v0).abs().max().item() < 1e-5
    assert (mc_o - mc0).abs().max().item() < 1e-5
    print("PASS test_exact_slot_permutation_equivariance (S_4 x S_5 x S_5 < 1e-5)")


def test_gen1_zero_pp_cliff_and_cls_only_parity():
    """Verify Gen 1 PP==0 cliff changes outputs AND forward_value matches full forward to <1e-5."""
    torch.manual_seed(17)
    model = LoxiasModel(_v10_cfg()).eval()
    ids, floats, legal, _, _ = _dummy_obs(B=4, seed=7)

    with torch.no_grad():
        lg1, v1, x1 = model(ids, floats, legal, features=True)
        mc1 = model.mc_value_from_global(x1[:, 0])
        vf, mcf = model.forward_value(ids, floats, legal, include_mc=True)
        _, v_only = model(ids, floats, legal, value_only=True)

    assert (vf - v1).abs().max().item() < 1e-5, f"forward_value mismatch: {(vf - v1).abs().max().item()}"
    assert (mcf - mc1).abs().max().item() < 1e-5, f"forward_value mc mismatch: {(mcf - mc1).abs().max().item()}"
    assert (v_only - v1).abs().max().item() < 1e-5

    # Flip active move 0 PP from >0 to 0 (keeping raw damage matrix unchanged -> gen1_features must zero its threat)
    fl_zero = floats.clone()
    fl_zero[:, 6] = 0.0
    with torch.no_grad():
        lg2, v2 = model(ids, fl_zero, legal)
    assert (lg2[legal > 0] - lg1[legal > 0]).abs().max().item() > 1e-3
    assert (v2 - v1).abs().max().item() > 1e-4

    # Check full 16M parameter count for default Vast v10 config
    v10_prod = LoxiasModel(_v10_cfg(d=384, layers=8, ff=1024))
    n_params = count_parameters(v10_prod)
    assert 14_000_000 <= n_params <= 20_000_000, f"unexpected v10 param count {n_params:,}"
    print(f"PASS test_gen1_zero_pp_cliff_and_cls_only_parity (v10 prod params = {n_params:,})")


def test_qk_policy_noise_and_muon_w12_routing():
    """Verify Q.K policy Item 7 noise + Muon w12/qkv split groups + AdamW policy/Q final layer routing."""
    torch.manual_seed(23)
    cfg = _v10_cfg()
    model = LoxiasModel(cfg).train()
    B = 4
    ids, floats, legal, _, _ = _dummy_obs(B=B, seed=3)

    w_mv, w_sw = model.policy_weight_stds()
    assert w_mv == 1.0 and w_sw == 1.0
    dW_mv = torch.randn(B, 1, cfg.d) * 0.15
    db_mv = torch.randn(B, 1) * 0.05
    dW_sw = torch.randn(B, 1, cfg.d) * 0.15
    db_sw = torch.randn(B, 1) * 0.05

    lg_clean, _ = model(ids, floats, legal, policy_only=True)
    lg_noisy, _ = model(ids, floats, legal, policy_only=True, policy_noise=(dW_mv, db_mv, dW_sw, db_sw))
    assert (lg_noisy[legal > 0] - lg_clean[legal > 0]).abs().max().item() > 1e-2

    groups = split_muon_param_groups(model, lr=1e-4, muon_lr_ratio=0.5)
    split_chunks = [g.get("split_chunks", 0) for g in groups if g["use_muon"]]
    assert 3 in split_chunks and 2 in split_chunks, f"expected QKV(3) and W12(2) muon groups, got {split_chunks}"
    # Verify pol_q/pol_km/pol_ks and role_types are NOT in Muon groups
    muon_ids = {id(p) for g in groups if g["use_muon"] for p in g["params"]}
    for name, p in model.named_parameters():
        if name.startswith(("pol_q.", "pol_km.", "pol_ks.", "role_types")) or (name.startswith(("q_move.", "q_switch.")) and p.shape[0] <= 16):
            assert id(p) not in muon_ids, f"{name} should be routed to AdamW, not Muon"

    opt = MuonAdamW(groups)
    opt.zero_grad()
    lg, v, x = model(ids, floats, legal, features=True)
    q = model.sarsa_q_all(x)
    loss = lg.masked_fill(legal == 0, 0.0).pow(2).mean() + v.pow(2).mean() + q.pow(2).mean()
    loss.backward()
    opt.step()
    assert all(bool(torch.isfinite(p).all()) for p in model.parameters())
    print("PASS test_qk_policy_noise_and_muon_w12_routing")


def test_sarsa_targets_and_as_magnet():
    """Verify 1-step Expected SARSA targets (terminal, T=3 burst, episode boundary) & 50/50 attack/switch magnet."""
    T, R = 5, 2  # 1 game, P1 (row 0) and P2 (row 1)
    valid = torch.ones((T, R), dtype=torch.bool)
    first = torch.zeros((T, R), dtype=torch.bool)
    first[0] = True
    first[3] = True  # New episode starts at t=3!
    ended = torch.zeros((T, 1), dtype=torch.bool)
    ended[2, 0] = True  # Episode 1 ends at t=2 with P1 win (+1)
    outcome = torch.zeros((T, 1), dtype=torch.int8)
    outcome[2, 0] = 1
    in_mc_rand = torch.zeros((T, R), dtype=torch.bool)
    in_mc_rand[1, :] = True  # t=1 is inside T=3 random burst -> t=0 must bootstrap from q_exp[1], t=1 excluded!
    q_exp = torch.tensor([
        [0.40, 0.60],
        [0.55, 0.45],
        [0.70, 0.30],
        [0.52, 0.48],
        [0.65, 0.35],
    ], dtype=torch.float16)
    b = {
        "valid": valid, "first": first, "ended": ended, "outcome": outcome,
        "in_mc_rand": in_mc_rand, "q_exp": q_exp,
    }
    boot = {
        "valid": torch.ones(R, dtype=torch.bool),
        "raw_valid": torch.ones(R, dtype=torch.bool),
        "first": torch.zeros(R, dtype=torch.bool),
        "q_exp": torch.tensor([0.80, 0.20]),
    }
    q_tgt, q_ok = compute_sarsa_targets(b, boot)
    # t=0: ordinary before T=3 burst -> bootstraps from q_exp[1] (0.55, 0.45)
    assert bool(q_ok[0, 0]) and abs(float(q_tgt[0, 0]) - 0.55) < 1e-3
    assert bool(q_ok[0, 1]) and abs(float(q_tgt[0, 1]) - 0.45) < 1e-3
    # t=1: inside in_mc_rand -> excluded!
    assert not bool(q_ok[1, 0]) and not bool(q_ok[1, 1])
    # t=2: ended with P1 win (+1) -> exact 1.0 for P1, 0.0 for P2!
    assert bool(q_ok[2, 0]) and abs(float(q_tgt[2, 0]) - 1.0) < 1e-5
    assert bool(q_ok[2, 1]) and abs(float(q_tgt[2, 1]) - 0.0) < 1e-5
    # t=3 (new ep): bootstraps from q_exp[4] (0.65, 0.35)
    assert bool(q_ok[3, 0]) and abs(float(q_tgt[3, 0]) - 0.65) < 1e-3
    # t=4: chunk boundary -> bootstraps from boot["q_exp"] (0.80, 0.20)
    assert bool(q_ok[4, 0]) and abs(float(q_tgt[4, 0]) - 0.80) < 1e-3

    # Test 50/50 Attack/Switch magnet: flat uniform 1/9 has KL > 0 when 4 attacks + 5 switches are legal
    cfg = _v10_cfg()
    model = LoxiasModel(cfg).eval()
    B = 8
    ids, floats, legal, pid, pfl = _dummy_obs(B=B, seed=19)
    legal[:] = 1
    forced = torch.zeros(B, dtype=torch.bool)
    action = torch.zeros(B, dtype=torch.long)
    lp = torch.log_softmax(torch.zeros(B, 9), dim=-1)
    temp = torch.ones(B)
    adv = torch.zeros(B)
    tgt_v = torch.full((B, 3), 1.0 / 3.0)
    keep = torch.ones(B, dtype=torch.bool)
    mc_tgt = tgt_v.clone()
    mc_w = torch.ones(B)
    cons_tgt = torch.zeros(B)
    cons_ok = torch.ones(B, dtype=torch.bool)
    cf_val = torch.zeros(B)
    cf_ok = torch.zeros(B, dtype=torch.bool)
    exit_pi = torch.full((B, 9), 1.0 / 9.0, dtype=torch.float16)
    exit_pi_ok = torch.zeros(B, dtype=torch.bool)
    is_exit = torch.zeros(B, dtype=torch.bool)
    oppact = torch.full((B,), cfg.n_oppact - 1, dtype=torch.int16)
    z = torch.zeros(B)
    q_t = torch.full((B,), 0.5)
    q_m = torch.ones(B, dtype=torch.bool)

    out0 = flat_ppo_step_v9(
        model, ids, floats, legal, forced, action, lp, lp, temp,
        adv, tgt_v, keep, mc_tgt, mc_w, cons_tgt, cons_ok, cf_val, cf_ok,
        exit_pi, exit_pi_ok, is_exit, oppact, pid, pfl, lp,
        z, z, z, z, z, z,
        False, 0.2, 0.05, 0.0, 0.0,
        torch.tensor(1.0), 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        torch.tensor(0.0), torch.tensor(0.0), False,
        q_t, q_m, 1.0, 0.0,
    )
    out1 = flat_ppo_step_v9(
        model, ids, floats, legal, forced, action, lp, lp, temp,
        adv, tgt_v, keep, mc_tgt, mc_w, cons_tgt, cons_ok, cf_val, cf_ok,
        exit_pi, exit_pi_ok, is_exit, oppact, pid, pfl, lp,
        z, z, z, z, z, z,
        False, 0.2, 0.05, 0.0, 0.0,
        torch.tensor(1.0), 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        torch.tensor(0.0), torch.tensor(0.0), False,
        q_t, q_m, 1.0, 1.0,
    )
    assert float(out1[0].detach()) > float(out0[0].detach()), "50/50 attack/switch magnet must add positive KL loss"
    assert float(out0[16].detach()) > 0.0, f"expected positive SARSA Q BCE loss, got {float(out0[16].detach())}"
    print("PASS test_sarsa_targets_and_as_magnet")


def test_zig_and_team_exp3():
    """Verify libpkrl per-team weights & ended_teams + TeamExp3 pool-balanced prior and updates."""
    env = pkrl.Env(n_games=32, threads=2, seed=5, tables=TABLES, teams=(TEAMS_A, TEAMS_B), shares=(0.5, 0.5), max_turns=60)
    try:
        psz = env.pool_sizes_multi()
        total = env.total_teams()
        assert total == sum(psz), f"total_teams {total} != sum({psz})"
        exp3 = TeamExp3(psz, (0.5, 0.5), gamma=0.20, gamma_floor=0.08, gamma_tau=10000.0)
        p0 = exp3.probs()
        # Pool balance at step 0 must match 50/50 within 1e-5
        assert abs(float(p0[:psz[0]].sum()) - 0.5) < 1e-5
        assert abs(float(p0[psz[0]:].sum()) - 0.5) < 1e-5
        env.set_team_weights(p0)

        obs = env.reset()
        gen = torch.Generator().manual_seed(7)
        total_ended = 0
        for _ in range(120):
            acts = pkrl.random_actions(obs, generator=gen)
            obs = env.step(acts)
            em = obs["ended"].bool()
            if bool(em.any()):
                et, ep = env.read_ended_teams()
                assert (et[em] >= 0).all() and (et[em] < total).all()
                assert (ep[em] > 0.0).all()
                n_upd = exp3.update(et[em], ep[em], obs["outcome"][em])
                assert n_upd == 2 * int(em.sum())
                total_ended += int(em.sum())
                env.set_team_weights(exp3.probs())
        assert total_ended > 0, "expected at least one finished game"
        assert exp3.rounds == 2 * total_ended
        sd = exp3.state_dict()
        exp3_b = TeamExp3(psz, (0.5, 0.5))
        exp3_b.load_state_dict(sd)
        assert torch.allclose(exp3.probs(), exp3_b.probs())
    finally:
        env.close()
    print(f"PASS test_zig_and_team_exp3 (ended={total_ended}, Neff={exp3.effective_n():,.0f}/{total:,})")


def test_dynamo_zero_graph_breaks_v10():
    """Verify ZERO torch._dynamo graph breaks on all v10 compiled hot paths."""
    cfg = _v10_cfg()
    model = LoxiasModel(cfg).train()
    B = 8
    ids, floats, legal, pid, pfl = _dummy_obs(B=B, seed=9)
    forced = torch.zeros(B, dtype=torch.bool)
    action = torch.zeros(B, dtype=torch.long)
    lp = torch.log_softmax(torch.zeros(B, 9), dim=-1).half()
    temp = torch.ones(B, dtype=torch.float16)
    adv = torch.randn(B)
    tgt_v = torch.full((B, 3), 1.0 / 3.0)
    keep = torch.ones(B, dtype=torch.bool)
    mc_tgt = tgt_v.clone()
    mc_w = torch.ones(B)
    cons_tgt = torch.zeros(B)
    cons_ok = torch.ones(B, dtype=torch.bool)
    cf_val = torch.zeros(B)
    cf_ok = torch.ones(B, dtype=torch.bool)
    exit_pi = torch.full((B, 9), 1.0 / 9.0, dtype=torch.float16)
    exit_pi_ok = torch.ones(B, dtype=torch.bool)
    is_exit = torch.zeros(B, dtype=torch.bool)
    oppact = torch.full((B,), cfg.n_oppact - 1, dtype=torch.int16)
    ko = torch.zeros(B, 6, 2)
    kom = torch.ones(B, 6)
    kp = torch.zeros(B, 6, 2)
    kpm = torch.ones(B, 6)
    km = torch.zeros(B, 2)
    kok = torch.ones(B)
    q_t = torch.full((B,), 0.5)
    q_m = torch.ones(B, dtype=torch.bool)

    exp_step = torch._dynamo.explain(flat_ppo_step_v9)(
        model, ids, floats, legal, forced, action, lp, lp, temp,
        adv, tgt_v, keep, mc_tgt, mc_w, cons_tgt, cons_ok, cf_val, cf_ok,
        exit_pi, exit_pi_ok, is_exit, oppact, pid, pfl, lp.float(),
        ko, kom, kp, kpm, km, kok,
        False, 0.2, 0.05, 0.25, 0.5,
        torch.tensor(1.0), 2.0, 1.0, 0.50, 0.5, 0.5, 0.0, 0.1, 0.1, 0.08,
        torch.tensor(0.0), torch.tensor(0.0), False,
        q_t, q_m, 1.0, 0.005,
    )
    assert exp_step.graph_break_count == 0, f"flat_ppo_step_v9 graph breaks: {exp_step.break_reasons}"

    model.eval()
    exp_act = torch._dynamo.explain(_act_forward_q)(model, ids, floats, legal, False)
    assert exp_act.graph_break_count == 0, f"_act_forward_q graph breaks: {exp_act.break_reasons}"

    exp_ema = torch._dynamo.explain(_ema_values_forward)(model, ids, floats, legal, False)
    assert exp_ema.graph_break_count == 0, f"_ema_values_forward graph breaks: {exp_ema.break_reasons}"
    print("PASS test_dynamo_zero_graph_breaks_v10 (0 breaks across train, act_q, ema_val)")


def test_e2e_distill_and_train_v10():
    """Full E2E: distill_v65 (v10 flags) -> train_v9 (v10 flags + Exp3 + Q-filter + resume) -> evaluate.load_selfplay."""
    with tempfile.TemporaryDirectory() as tmp:
        teacher_pt = os.path.join(tmp, "teacher.pt")
        distill_dir = os.path.join(tmp, "distill")
        rl_dir = os.path.join(tmp, "rl")

        # Create a tiny baseline teacher checkpoint (classic v6.5 LoxiasModel)
        t_cfg = LoxiasConfig(d=64, layers=2, ff=128, emb=16, value_hidden=64, last_token=True, qk_norm=True, belief_input=True, belief_layer=1)
        t_mod = LoxiasModel(t_cfg)
        torch.save({"cfg": t_cfg.__dict__, "model": t_mod.state_dict(), "ema": t_mod.state_dict()}, teacher_pt)

        # 1) Stage 0 distillation into v10 architecture
        cmd_d = [
            sys.executable, str(ROOT / "selfplay" / "py" / "distill_v65.py"), distill_dir,
            "--teacher", teacher_pt,
            "--tables", TABLES, "--teams-a", TEAMS_A, "--teams-b", TEAMS_B, "--teams-c", "none", "--shares", "1,1",
            "--width", "64", "--layers", "2", "--ff", "128", "--emb", "16", "--belief-layer", "1",
            "--swiglu", "--equivariant-roles", "--gen1-features", "--qk-policy", "--sarsa-q",
            "--games", "16", "--turns", "6", "--batch-size", "32", "--lanes", "1", "--threads", "2",
            "--iterations", "2", "--eval-every", "0", "--compile", "off", "--device", "cpu",
        ]
        subprocess.run(cmd_d, check=True, cwd=str(ROOT))
        assert os.path.exists(os.path.join(distill_dir, "latest.pt"))

        # 2) Stage 1 v10 RL initialized from Stage 0 + resume check
        cmd_r = [
            sys.executable, str(ROOT / "selfplay" / "py" / "train_v9.py"), rl_dir,
            "--init", os.path.join(distill_dir, "latest.pt"),
            "--tables", TABLES, "--teams-a", TEAMS_A, "--teams-b", TEAMS_B, "--teams-c", "none", "--shares", "1,1",
            "--width", "64", "--layers", "2", "--ff", "128", "--emb", "16", "--belief-layer", "1",
            "--swiglu", "--equivariant-roles", "--gen1-features", "--qk-policy", "--sarsa-q",
            "--q-weight", "1.0", "--q-filter-keep", "0.5", "--q-filter-floor", "0.15", "--q-filter-warmup", "1",
            "--attack-switch-magnet", "0.005", "--team-exp3",
            "--games", "16", "--turns", "8", "--batch-size", "32", "--accum", "1", "--lanes", "1", "--threads", "2",
            "--mc-heads", "4", "--mc-prior-scale", "0.35",
            "--exit-game-frac", "0.0", "--exit-pi-weight", "0.0", "--cf-frac", "0.05", "--cf-max-per-step", "2",
            "--value-warmup", "1", "--iterations", "2", "--save-every", "2", "--eval-every", "0",
            "--compile", "off", "--device", "cpu",
        ]
        subprocess.run(cmd_r, check=True, cwd=str(ROOT))
        ema2 = os.path.join(rl_dir, "ema_2.pt")
        assert os.path.exists(ema2)

        # Resume for 1 more iter (checks TeamExp3 + Q-filter active at it=3 + optimizer reload)
        cmd_r[cmd_r.index("--iterations") + 1] = "3"
        subprocess.run(cmd_r, check=True, cwd=str(ROOT))

        # Verify evaluate.py loads the v10 checkpoint cleanly
        loaded = evalmod.load_selfplay(ema2, torch.device("cpu"))
        assert isinstance(loaded, LoxiasModel) and loaded.cfg.swiglu and loaded.cfg.equivariant_roles
        assert loaded.cfg.gen1_features and loaded.cfg.qk_policy and loaded.cfg.sarsa_q_head
    print("PASS test_e2e_distill_and_train_v10")


if __name__ == "__main__":
    test_exact_slot_permutation_equivariance()
    test_gen1_zero_pp_cliff_and_cls_only_parity()
    test_qk_policy_noise_and_muon_w12_routing()
    test_sarsa_targets_and_as_magnet()
    test_zig_and_team_exp3()
    test_dynamo_zero_graph_breaks_v10()
    test_e2e_distill_and_train_v10()
    print("\nALL 7 v10 TESTS PASSED!")
