"""Comprehensive unit, Dynamo graph-break, and E2E tests for v9 7-part PPO trainer (train_v9.py)."""
from __future__ import annotations

import copy
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "selfplay" / "py"))

from loxias_model import LoxiasConfig, LoxiasModel  # noqa: E402
from muon import MuonAdamW, split_muon_param_groups  # noqa: E402
from pkrl import Env  # noqa: E402
from train_selfplay import NEG, make_envs  # noqa: E402
from train_v9 import (  # noqa: E402
    CollectorV9,
    LeagueOpponentPool,
    compute_consistency_targets,
    compute_mc_targets,
    flat_ppo_step_v9,
    solve_matrix_nash_value,
    solve_matrix_qre_blend,
    targets_v9,
)

TABLES = str(ROOT / "selfplay" / "data" / "tables")
TEAMS = str(ROOT / "selfplay" / "teams" / "superpool" / "gen1ou")


def _tiny_cfg(**kw) -> LoxiasConfig:
    base = dict(
        d=64, layers=2, ff=128, emb=8, value_hidden=64, value_layers=1,
        pair_bias=True, oppact_head=True, katago_heads=True, belief_heads=True,
        last_token=True, qk_norm=True, belief_input=True, belief_layer=1,
        softcap=30.0, mc_value_head=True, mc_heads=4, mc_prior_scale=0.35,
    )
    base.update(kw)
    return LoxiasConfig(**base)


def _dummy_batch(B: int = 8, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    env = make_envs(max(4, B // 2), 1, seed, TABLES, [TEAMS], lanes=1, shares=[1.0], max_turns=200)[0]
    obs = env.reset()
    ids = obs["ids"][:B].clone()
    floats = obs["floats"][:B].clone()
    legal = obs["legal"][:B].clone()
    legal[legal.sum(-1) == 0, 0] = 1
    priv_ids = obs["priv_ids"][:B].clone()
    priv_floats = obs["priv_floats"][:B].clone()
    env.close()
    return ids, floats, legal, priv_ids, priv_floats


def test_policy_param_noise_exact():
    """Item 7: Vectorized per-example policy_noise must match explicitly modifying move_head/switch_head weights."""
    torch.manual_seed(0)
    ids, floats, legal, _, _ = _dummy_batch(B=6, seed=1)
    for k_exp in (0, 4):
        cfg = _tiny_cfg(policy_experts=k_exp, policy_hidden=32 if k_exp > 1 else 0)
        model = LoxiasModel(cfg).eval()
        k_out = k_exp if k_exp > 1 else 1
        dW_mv = torch.randn(6, k_out, cfg.d) * 0.05
        db_mv = torch.randn(6, k_out) * 0.05
        dW_sw = torch.randn(6, k_out, cfg.d) * 0.05
        db_sw = torch.randn(6, k_out) * 0.05

        with torch.no_grad():
            logits_vec, _ = model(ids, floats, legal, policy_only=True, policy_noise=(dW_mv, db_mv, dW_sw, db_sw))
            for i in range(6):
                m_copy = copy.deepcopy(model)
                m_copy.move_head[1].weight.add_(dW_mv[i])
                m_copy.move_head[1].bias.add_(db_mv[i])
                m_copy.switch_head[1].weight.add_(dW_sw[i])
                m_copy.switch_head[1].bias.add_(db_sw[i])
                lg_i, _ = m_copy(ids[i:i + 1], floats[i:i + 1], legal[i:i + 1], policy_only=True)
                mask_i = legal[i] > 0
                diff = (logits_vec[i][mask_i] - lg_i[0][mask_i]).abs().max().item()
                assert diff < 1e-4, f"policy_noise mismatch (k_exp={k_exp}, i={i}): {diff}"
    print("PASS test_policy_param_noise_exact")


def test_mc_value_head_and_muon_routing():
    """Item 5 + #3 + v9.5 Randomized Priors: K=4 MC heads + frozen priors produce non-trivial std and route properly."""
    cfg = _tiny_cfg(mc_value_head=True, mc_heads=4, mc_prior_scale=0.35)
    model = LoxiasModel(cfg)
    assert model.mc_value_heads is not None and len(model.mc_value_heads) == 4
    assert model.mc_prior_heads is not None and len(model.mc_prior_heads) == 4
    assert all(not p.requires_grad for p in model.mc_prior_heads.parameters()), "mc_prior_heads must be frozen"
    ids, floats, legal, _, _ = _dummy_batch(B=4, seed=2)
    _, val, x = model(ids, floats, legal, features=True)
    mc_v = model.mc_value_from_global(x[:, 0])
    assert val.shape == (4, 3) and mc_v.shape == (4, 4, 3)
    mc_p = torch.softmax(mc_v, dim=-1)
    mc_sd = float((mc_p[..., 0] - mc_p[..., 1]).std(dim=1, unbiased=False).mean())
    assert mc_sd > 0.01, f"expected non-trivial randomized prior spread >0.01, got {mc_sd}"

    # Verify Muon skips frozen priors and splits mc_value_heads final 3-class Linear layers to AdamW
    groups = split_muon_param_groups(model, lr=1e-4)
    opt = MuonAdamW(groups)
    prior_ids = {id(p) for p in model.mc_prior_heads.parameters()}
    mc_final_ids = {id(h[-1].weight) for h in model.mc_value_heads}
    for g in opt.param_groups:
        assert not any(id(p) in prior_ids for p in g["params"]), "frozen mc_prior_heads must not be in optimizer"
        if any(id(p) in mc_final_ids for p in g["params"]):
            assert not g.get("use_muon", False), "mc_value_heads final linear layers must use AdamW, not Muon"
    print(f"PASS test_mc_value_head_and_muon_routing (init prior sd={mc_sd:.3f})")


def test_normalized_entropy_floor_and_temp_ratio():
    """Items 1 & 3: Exact normalized entropy floor (excl. forced) and exact ratio=1 across T in [0.7, 1.8]."""
    torch.manual_seed(7)
    cfg = _tiny_cfg()
    model = LoxiasModel(cfg).train()
    B = 8
    ids, floats, legal, pid, pfl = _dummy_batch(B=B, seed=3)
    # Construct crisp legal masks: rows 0..5 have 4 legal actions; rows 6..7 have 1 legal action (forced)
    legal = torch.zeros(B, 9, dtype=torch.uint8)
    legal[:6, :4] = 1
    legal[6:, 0] = 1
    forced = torch.tensor([False, False, False, False, False, False, True, True])
    temp = torch.linspace(0.7, 1.8, B)

    # Compute exact behavior old_logp at per-row temperature `temp`
    with torch.no_grad():
        logits0, _ = model(ids, floats, legal)
        inv_t = (1.0 / temp)[:, None]
        beh_lp0 = torch.log_softmax((logits0 * inv_t).masked_fill(legal == 0, NEG), -1)
        action = torch.multinomial(beh_lp0.exp(), 1).squeeze(-1)
        # Canonical T=1 normalized entropy on non-forced rows
        lp1 = torch.log_softmax(logits0.masked_fill(legal == 0, NEG), -1)
        p1 = lp1.exp().masked_fill(legal == 0, 0.0)
        h1 = -(p1 * lp1).masked_fill(legal == 0, 0.0).sum(-1)
        expected_hnorm = float((h1[:6] / math.log(4.0)).mean())

    adv = torch.randn(B) * 0.1
    tgt_v = torch.full((B, 3), 1.0 / 3.0)
    keep = ~forced
    mc_tgt = tgt_v.clone()
    mc_w = torch.ones(B)
    cons_tgt = torch.zeros(B)
    cons_ok = torch.ones(B, dtype=torch.bool)
    oppact = torch.full((B,), cfg.n_oppact - 1, dtype=torch.int16)
    z = torch.zeros(B)

    # Case A: Floor below current entropy -> ent_loss == 0, kl_step == 0, clip_frac == 0
    cf_val = torch.zeros(B)
    cf_ok = torch.ones(B, dtype=torch.bool)
    exit_pi = torch.softmax(torch.where(legal > 0, 0.0, NEG), -1).half()
    exit_pi_ok = torch.ones(B, dtype=torch.bool)
    is_exit = torch.zeros(B, dtype=torch.bool)
    out_a = flat_ppo_step_v9(
        model, ids, floats, legal, forced, action, beh_lp0, beh_lp0, temp,
        adv, tgt_v, keep, mc_tgt, mc_w, cons_tgt, cons_ok, cf_val, cf_ok,
        exit_pi, exit_pi_ok, is_exit, oppact, pid, pfl, beh_lp0,
        z, z, z, z, z, z,
        False, 0.2, 0.05, 0.10, 0.5,
        torch.tensor(1.0), 2.0, 1.0, 0.50, 0.5, 0.5, 0.5, 0.0, 0.0, 0.0, torch.tensor(0.0), torch.tensor(0.0), False,
    )
    loss_a, _, _, _, _, _, expi_a, entl_a, clip_a, kl_a, _, hnorm_a, *_ = out_a
    assert abs(float(hnorm_a) - expected_hnorm) < 1e-4, f"hnorm mismatch: {float(hnorm_a)} vs {expected_hnorm}"
    assert float(entl_a) == 0.0, f"expected 0 ent_loss above floor, got {float(entl_a)}"
    assert float(clip_a) == 0.0, f"expected 0 clip_frac at step 0 across T in [0.7,1.8], got {float(clip_a)}"
    assert float(kl_a) < 1e-5, f"expected ~0 kl_step at step 0 across T in [0.7,1.8], got {float(kl_a)}"
    assert float(expi_a) >= 0.0

    # Case B: Floor above current entropy (0.99) -> ent_loss == 0.5 * (0.99 - expected_hnorm)
    out_b = flat_ppo_step_v9(
        model, ids, floats, legal, forced, action, beh_lp0, beh_lp0, temp,
        adv, tgt_v, keep, mc_tgt, mc_w, cons_tgt, cons_ok, cf_val, cf_ok,
        exit_pi, exit_pi_ok, is_exit, oppact, pid, pfl, beh_lp0,
        z, z, z, z, z, z,
        False, 0.2, 0.05, 0.99, 0.5,
        torch.tensor(1.0), 2.0, 1.0, 0.50, 0.5, 0.5, 0.5, 0.0, 0.0, 0.0, torch.tensor(0.0), torch.tensor(0.0), False,
    )
    entl_b = float(out_b[7])
    exp_entl = 0.5 * max(0.0, 0.99 - expected_hnorm)
    assert abs(entl_b - exp_entl) < 1e-4, f"ent_loss mismatch: {entl_b} vs {exp_entl}"
    print("PASS test_normalized_entropy_floor_and_temp_ratio")


def test_league_pool_uniform_and_pfsp():
    """Item 2: Uniform pool samples evenly; PFSP prioritizes low-winrate (exploitable) opponents."""
    with tempfile.TemporaryDirectory() as td:
        cfg = _tiny_cfg()
        m = LoxiasModel(cfg).eval()
        pool = LeagueOpponentPool(Path(td), max_size=8, seed=42)
        for it, wr in ((0, 0.90), (1, 0.50), (2, 0.10)):
            pool.add(it, m)
            pool.entries[-1]["wr"] = wr
            pool.entries[-1]["games"] = 200

        target = LoxiasModel(cfg).eval()
        u_counts = {0: 0, 1: 0, 2: 0}
        p_counts = {0: 0, 1: 0, 2: 0}
        for _ in range(300):
            eu, _ = pool.sample_uniform(target)
            ep, _ = pool.sample_pfsp(target, power=2.0)
            u_counts[eu["iter"]] += 1
            p_counts[ep["iter"]] += 1

        # Uniform should hit each ~100 times (within generous bounds)
        for k, c in u_counts.items():
            assert 65 <= c <= 135, f"uniform count out of bounds: {u_counts}"
        # PFSP must heavily favor iter=2 (wr=0.10, weight=0.86) over iter=0 (wr=0.90, weight=0.06)
        assert p_counts[2] > 3 * p_counts[0], f"PFSP did not prioritize low-wr opponent: {p_counts}"

        # Elo-gated uniform: mark iter=0 as trivial (wr=0.90, games=2000) -> must NEVER be sampled with wr_cap=0.62
        pool.entries[0]["games"] = 2000
        pool.entries[1]["games"] = 2000
        pool.entries[2]["games"] = 2000
        gated_counts = {0: 0, 1: 0, 2: 0}
        for _ in range(100):
            eg, _ = pool.sample_uniform(target, wr_cap=0.62, min_games=1000)
            gated_counts[eg["iter"]] += 1
        assert gated_counts[0] == 0 and gated_counts[1] > 20 and gated_counts[2] > 20, f"Elo gate failed: {gated_counts}"
        print(f"PASS test_league_pool_uniform_and_pfsp (U={u_counts}, P={p_counts}, gated={gated_counts})")


def test_mc_and_consistency_targets():
    """Items 5 & 6: Exact terminal outcomes, k in {1,2,4}, random-prefix isolation, zero cross-episode bleed."""
    T, G = 10, 2
    R = 2 * G
    # Game 0 (rows 0, 1):
    #   t=0..1: in_mc_rand=True (T=3 random prefix)
    #   t=2..5: mc_post=True, ordinary play; game ENDS at t=5 with P1 win (+1)
    #   t=6..9: NEW game (first=True at t=6), still running at t=10 (boot value = -0.4 for row 0)
    # Game 1 (rows 2, 3):
    #   t=0..9: ordinary game, ends at t=7 with P1 loss (-1), then new game at t=8..9 (ends at t=9 tie 0)
    valid = torch.ones(T, R, dtype=torch.bool)
    first = torch.zeros(T, R, dtype=torch.bool)
    first[0, :] = True
    first[6, 0:2] = True
    first[8, 2:4] = True
    in_mc_rand = torch.zeros(T, R, dtype=torch.bool)
    in_mc_rand[0:2, 0:2] = True
    mc_post = torch.zeros(T, R, dtype=torch.bool)
    mc_post[2:6, 0:2] = True
    ended = torch.zeros(T, G, dtype=torch.bool)
    outcome = torch.zeros(T, G, dtype=torch.int8)
    ended[5, 0] = True
    outcome[5, 0] = 1   # P1 win -> row 0: +1, row 1: -1
    ended[7, 1] = True
    outcome[7, 1] = -1  # P1 loss -> row 2: -1, row 3: +1
    ended[9, 1] = True
    outcome[9, 1] = 0   # tie -> row 2, 3: 0

    b = {
        "valid": valid, "first": first, "in_mc_rand": in_mc_rand, "mc_post": mc_post,
        "ended": ended, "outcome": outcome,
    }
    boot_mc_probs = torch.tensor([
        [0.3, 0.7, 0.0],  # row 0: v = -0.4
        [0.7, 0.3, 0.0],  # row 1: v = +0.4
        [0.5, 0.5, 0.0],
        [0.5, 0.5, 0.0],
    ])
    boot = {
        "valid": torch.tensor([True, True, True, True]),
        "raw_valid": torch.tensor([True, True, True, True]),
        "first": torch.tensor([False, False, True, True]),  # game 1 just ended at t=9 so boot is first
    }

    # --- Test Item 5: MC targets ---
    mc_tgt, mc_w, ex_frac = compute_mc_targets(b, boot, boot_mc_probs, mc_only_post=False, mc_post_weight=2.0)
    # Random prefix turns (t=0,1 game 0) must have mc_w == 0
    assert (mc_w[0:2, 0:2] == 0.0).all(), "in_mc_rand turns must be excluded from MC head"
    # Post-random turns (t=2..5 game 0) must have mc_w == 2.0 and exact P1 win / P2 loss one-hot
    assert (mc_w[2:6, 0:2] == 2.0).all(), "mc_post turns must get mc_post_weight"
    assert torch.allclose(mc_tgt[2:6, 0], torch.tensor([1.0, 0.0, 0.0]).expand(4, 3))
    assert torch.allclose(mc_tgt[2:6, 1], torch.tensor([0.0, 1.0, 0.0]).expand(4, 3))
    # New game at t=6..9 (game 0) is still running -> bootstraps from boot_mc_probs, ZERO bleed from t=5!
    assert torch.allclose(mc_tgt[6:10, 0], boot_mc_probs[0].expand(4, 3))
    # Game 1 t=0..7 ended with P1 loss (-1), t=8..9 ended with tie (0) -> zero cross-episode bleed!
    assert torch.allclose(mc_tgt[0:8, 2], torch.tensor([0.0, 1.0, 0.0]).expand(8, 3))
    assert torch.allclose(mc_tgt[8:10, 2], torch.tensor([0.0, 0.0, 1.0]).expand(2, 3))

    # --- Test Item 6: EMA Consistency targets (deterministic single k tests for k=1, 2, 4) ---
    v_ema = torch.arange(T * R, dtype=torch.float32).reshape(T, R) / 100.0
    v_ema_boot = torch.tensor([-0.4, 0.4, 0.0, 0.0])

    # k = 1
    ct1, ok1 = compute_consistency_targets(v_ema, v_ema_boot, b, boot, ks=(1,))
    assert not ok1[0, 0] and not ok1[1, 0], "in_mc_rand must have cons_ok=False"
    assert ok1[2, 0] and abs(ct1[2, 0].item() - v_ema[3, 0].item()) < 1e-6
    assert ok1[4, 0] and abs(ct1[4, 0].item() - v_ema[5, 0].item()) < 1e-6
    assert ok1[5, 0] and abs(ct1[5, 0].item() - 1.0) < 1e-6, "terminal step t=5 must use exact outcome +1"
    assert ok1[9, 0] and abs(ct1[9, 0].item() - (-0.4)) < 1e-6, "running tail t=9 k=1 must use v_ema_boot"

    # k = 2
    ct2, ok2 = compute_consistency_targets(v_ema, v_ema_boot, b, boot, ks=(2,))
    assert ok2[2, 0] and abs(ct2[2, 0].item() - v_ema[4, 0].item()) < 1e-6
    assert ok2[4, 0] and abs(ct2[4, 0].item() - 1.0) < 1e-6, "t=4 + 2 reaches terminal t=5 -> +1"
    assert ok2[5, 0] and abs(ct2[5, 0].item() - 1.0) < 1e-6
    assert ok2[6, 0] and abs(ct2[6, 0].item() - v_ema[8, 0].item()) < 1e-6
    assert not ok2[9, 0], "t=9 k=2 has no state 2 steps beyond chunk boundary -> ok=False"

    # k = 4
    ct4, ok4 = compute_consistency_targets(v_ema, v_ema_boot, b, boot, ks=(4,))
    assert ok4[2, 0] and abs(ct4[2, 0].item() - 1.0) < 1e-6, "t=2 + 4 reaches terminal t=5 -> +1"
    assert ok4[2, 2] and abs(ct4[2, 2].item() - v_ema[6, 2].item()) < 1e-6, "game 1 t=2 + 4 = t=6 (alive)"
    assert ok4[4, 2] and abs(ct4[4, 2].item() - (-1.0)) < 1e-6, "game 1 t=4 + 4 reaches terminal t=7 -> -1"
    assert ok4[8, 2] and abs(ct4[8, 2].item() - 0.0) < 1e-6, "game 1 t=8 + 4 reaches terminal t=9 tie -> 0"

    # --- Test #2: Mid-game T=3 burst (pre -> in_mc_rand -> mc_post) truncation in targets_v9 & MC ---
    # Game 0: t=0..1 ordinary (pre), t=2..3 T=3 random burst, t=4..5 mc_post ending +1
    in_mid = torch.zeros(T, R, dtype=torch.bool)
    in_mid[2:4, 0:2] = True
    post_mid = torch.zeros(T, R, dtype=torch.bool)
    post_mid[4:6, 0:2] = True
    probs_mid = torch.full((T, R, 3), 0.0)
    probs_mid[..., 0] = 0.5
    probs_mid[..., 1] = 0.5
    # Set distinct value at burst entry t=2: v[2, 0] = +0.2 (0.6 win, 0.4 loss)
    probs_mid[2, 0] = torch.tensor([0.6, 0.4, 0.0])
    b_mid = {**b, "in_mc_rand": in_mid, "mc_post": post_mid, "probs": probs_mid}
    boot_mid = {**boot, "probs": boot_mc_probs}
    adv_m, _ = targets_v9(b_mid, boot_mid, lam_adv=0.5, lam_val=0.8, probs_key="probs")
    # Pre-burst turn t=1 must bootstrap from v[2,0]=0.2 (adv = 0.2 - 0.0 = 0.2), ZERO leak from t=5 outcome +1!
    assert abs(adv_m[1, 0].item() - 0.2) < 1e-5, f"pre-burst GAE leaked across T=3 burst: {adv_m[1, 0].item()}"
    assert adv_m[2, 0].item() == 0.0 and adv_m[3, 0].item() == 0.0, "in_mc_rand turns must have 0 adv"
    # Post-burst turn t=5 gets full terminal outcome +1 (adv = 1.0 - 0.0 = 1.0)
    assert abs(adv_m[5, 0].item() - 1.0) < 1e-5, f"post-burst GAE wrong: {adv_m[5, 0].item()}"
    # MC targets must exclude BOTH in_mc_rand (t=2..3) AND pre-burst (t=0..1) while keeping mc_post (t=4..5)
    _, mc_w_mid, _ = compute_mc_targets(b_mid, boot_mid, boot_mc_probs, mc_only_post=False, mc_post_weight=2.0)
    assert (mc_w_mid[0:4, 0] == 0.0).all(), "pre-burst & in_mc_rand turns must have 0 MC weight"
    assert (mc_w_mid[4:6, 0] == 2.0).all(), "mc_post turns must get mc_post_weight"
    print("PASS test_mc_and_consistency_targets")


def test_matrix_nash_and_1ply_cf():
    """Item #4: Verify RM+ zero-sum Nash solver (Matching Pennies = 0, Dominance = exact) & live 1-ply env.branch."""
    # Matching pennies: Nash value = 0.0; dominated row game: Nash value = 0.5
    Q = torch.tensor([
        [[1.0, -1.0], [-1.0, 1.0]],
        [[0.5, 0.8], [-0.5, -0.2]],
    ], dtype=torch.float32)
    m = torch.ones(2, 2, dtype=torch.bool)
    v_eq = solve_matrix_nash_value(Q, m, m, iters=32)
    assert abs(v_eq[0].item() - 0.0) < 0.02, f"Matching pennies Nash != 0: {v_eq[0].item()}"
    assert abs(v_eq[1].item() - 0.5) < 0.02, f"Dominated game Nash != 0.5: {v_eq[1].item()}"

    # Verify qre_blend puts >95% mass on dominant action 0 in game 1 and respects uniform simplex in game 0
    p0 = torch.full((2, 2), 0.5)
    x_qre, v_qre = solve_matrix_qre_blend(Q, p0, p0, m, m, alpha=0.40, value_scale=50.0, iters=32)
    assert torch.allclose(x_qre.sum(-1), torch.ones(2), atol=1e-5)
    assert x_qre[1, 0].item() > 0.99, f"qre_blend failed to pick strictly dominant action: {x_qre[1].tolist()}"
    assert v_qre[1].item() > 0.48, f"qre_blend value too low on dominant game: {v_qre[1].item()}"
    print(f"PASS test_matrix_nash_and_1ply_cf (v_eq={v_eq.tolist()}, x_qre1={x_qre[1].tolist()})")


def test_collector_v9_all_mechanisms():
    """Verify CollectorV9 league 40/40/20, random temp [0.7, 1.8], opp_drop, MC T=3 prefix, persistent param noise."""
    cfg = _tiny_cfg()
    model = LoxiasModel(cfg).eval()
    pool_u = LoxiasModel(cfg).eval()
    pool_p = LoxiasModel(cfg).eval()
    envs = make_envs(40, 2, 0, TABLES, [TEAMS], lanes=2, shares=[1.0], max_turns=200)
    col = CollectorV9(
        envs, torch.device("cpu"), turns=20, cfg=cfg,
        unif_frac=0.40, pfsp_frac=0.40,
        temp_min=0.7, temp_max=1.8,
        opp_dropout_frac=0.20, opp_logit_noise=0.75,
        mc_rand_frac=0.40, mc_rand_start_min=0, mc_rand_start_max=8,
        mc_rand_min=4, mc_rand_max=6, mc_rand_temp=3.0,
        opp_param_noise=0.15, cf_frac=0.05, cf_max_per_step=8, cf_k=4,
        exit_game_frac=0.20, exit_worlds=2, exit_skip_prior=0.99, exit_act_temp=0.75,
        eg_rescore=0, ovo_per_step=0, seed=123,
    )
    col.set_pool_models(pool_u, pool_p)

    # Check exact 40/40/20 game fractions and Active ExIt searched-game slice
    assert int(col.unif_game_cpu.sum()) == 16, f"expected 16/40 unif games, got {int(col.unif_game_cpu.sum())}"
    assert int(col.pfsp_game_cpu.sum()) == 16, f"expected 16/40 pfsp games, got {int(col.pfsp_game_cpu.sum())}"
    assert int(col.sp_game_cpu.sum()) == 8, f"expected 8/40 sp games, got {int(col.sp_game_cpu.sum())}"
    assert int(col.exit_game_cpu.sum()) >= 6, f"expected ~20% active exit games, got {int(col.exit_game_cpu.sum())}"

    gen = torch.Generator().manual_seed(0)
    b = col.run(model, amp=False, generator=gen, ema_model=model)

    # Check Item #4 + Option 2B: 1-ply QRE searched games & PPO counterfactuals populate cf_val + exit_pi cleanly
    assert bool(b["cf_ok"].any()), "expected 1-ply QRE backups to populate cf_ok"
    assert bool(b["exit_pi_ok"].any()), "expected 1-ply QRE backups to populate exit_pi_ok"
    assert bool(b["is_exit_game"].any()), "expected active searched games flagged in is_exit_game"
    assert not bool((b["is_exit_game"] & b["in_mc_rand"]).any()), "T=3 random bursts must not fire inside ExIt searched games"
    ep_sums = b["exit_pi"][b["exit_pi_ok"]].float().sum(-1)
    assert torch.allclose(ep_sums, torch.ones_like(ep_sums), atol=1e-2), "exit_pi targets must sum to 1"
    cf_vals = b["cf_val"][b["cf_ok"]]
    assert torch.isfinite(cf_vals).all() and float(cf_vals.abs().max()) <= 1.001

    # Check Item #2: random-start T=3 bursts start at varied turns (not all at turn 0)
    starts = col.mc_rand_start_cpu[col.mc_has_rand_cpu]
    assert starts.numel() >= 2 and int(starts.max()) > int(starts.min()), f"expected varied random start turns: {starts}"

    # Check Item 1: ordinary temperatures lie in [0.7, 1.8] and vary across games
    ord_m = b["valid"] & (~b["in_mc_rand"])
    ord_temps = b["temp"][ord_m].float()
    assert ord_temps.numel() > 0
    assert float(ord_temps.min()) >= 0.699 and float(ord_temps.max()) <= 1.801
    assert float(ord_temps.std()) > 0.10, "game temperatures should vary across [0.7, 1.8]"

    # Check Item 5: MC random prefix uses T=3.0 on BOTH sides and transitions to mc_post
    assert bool(b["in_mc_rand"].any()), "expected some T=3 random prefix turns"
    assert torch.allclose(b["temp"][b["in_mc_rand"]].float(), torch.tensor(3.0), atol=1e-2)
    assert bool(b["mc_post"].any()), "expected games to transition from T=3 prefix to mc_post"
    assert not bool((b["in_mc_rand"] & b["mc_post"]).any()), "in_mc_rand and mc_post must be disjoint"

    # Check Item 7: persistent param noise is non-zero and stays constant for games that didn't reset
    dw_before = col.dW_move.clone()
    b2 = col.run(model, amp=False, generator=gen)
    dw_after = col.dW_move.clone()
    # Any game that NEVER had `first` during b2 must keep IDENTICAL dW_move!
    had_first = (b2["first"][:, 0::2] | b2["first"][:, 1::2]).any(dim=0)
    kept_games = ~had_first
    if bool(kept_games.any()):
        assert torch.allclose(dw_before[kept_games], dw_after[kept_games]), "dW_move must stay constant mid-game"
    if bool(had_first.any()):
        assert not torch.allclose(dw_before[had_first], dw_after[had_first]), "dW_move must reset on new games"
    col.close()
    print("PASS test_collector_v9_all_mechanisms")


def test_dynamo_zero_graph_breaks():
    """Verify flat_ppo_step_v9 compiles with ZERO Dynamo graph breaks."""
    cfg = _tiny_cfg()
    model = LoxiasModel(cfg).train()
    B = 8
    ids, floats, legal, pid, pfl = _dummy_batch(B=B, seed=9)
    forced = torch.zeros(B, dtype=torch.bool)
    action = torch.zeros(B, dtype=torch.long)
    lp = torch.log_softmax(torch.where(legal > 0, 0.0, NEG), -1).half()
    temp = torch.ones(B, dtype=torch.float16)
    adv = torch.randn(B) * 0.1
    tgt_v = torch.full((B, 3), 1.0 / 3.0)
    keep = torch.ones(B, dtype=torch.bool)
    mc_tgt = tgt_v.clone()
    mc_w = torch.ones(B)
    cons_tgt = torch.zeros(B)
    cons_ok = torch.ones(B, dtype=torch.bool)
    cf_val = torch.zeros(B)
    cf_ok = torch.ones(B, dtype=torch.bool)
    exit_pi = torch.softmax(torch.where(legal > 0, 0.0, NEG), -1).half()
    exit_pi_ok = torch.ones(B, dtype=torch.bool)
    is_exit = torch.zeros(B, dtype=torch.bool)
    oppact = torch.full((B,), cfg.n_oppact - 1, dtype=torch.int16)
    z = torch.zeros(B)

    exp = torch._dynamo.explain(flat_ppo_step_v9)(
        model, ids, floats, legal, forced, action, lp, lp, temp,
        adv, tgt_v, keep, mc_tgt, mc_w, cons_tgt, cons_ok, cf_val, cf_ok,
        exit_pi, exit_pi_ok, is_exit, oppact, pid, pfl, lp.float(),
        z, z, z, z, z, z,
        False, 0.2, 0.05, 0.25, 0.5,
        torch.tensor(1.0), 2.0, 1.0, 0.50, 0.5, 0.5, 0.5, 0.10, 0.0, 0.08, torch.tensor(0.0), torch.tensor(0.0), False,
    )
    assert exp.graph_break_count == 0, f"expected 0 graph breaks, got {exp.graph_break_count}: {exp.break_reasons}"
    print("PASS test_dynamo_zero_graph_breaks")


def test_train_v9_e2e_and_resume():
    """End-to-end smoke + checkpoint resume test of selfplay/py/train_v9.py."""
    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td) / "v9_run"
        base_cmd = [
            sys.executable, str(ROOT / "selfplay" / "py" / "train_v9.py"), str(out_dir),
            "--tables", TABLES,
            "--teams-a", TEAMS, "--teams-b", "none", "--teams-c", "none", "--shares", "1",
            "--width", "64", "--layers", "2", "--ff", "128", "--emb", "8", "--belief-layer", "1",
            "--games", "32", "--turns", "12", "--batch-size", "64", "--accum", "2", "--lanes", "2",
            "--threads", "2", "--value-warmup", "1", "--pool-every", "2", "--pool-switch-every", "1",
            "--eg-rescore", "0", "--eval-every", "0", "--eval-opponent", "none",
            "--save-every", "2", "--compile", "off", "--device", "cpu", "--seed", "7",
        ]
        # Phase 1: run 3 iterations
        r1 = subprocess.run(base_cmd + ["--iterations", "3"], capture_output=True, text=True, check=True)
        assert (out_dir / "latest.pt").exists(), f"missing latest.pt:\n{r1.stdout}\n{r1.stderr}"
        assert (out_dir / "ema_2.pt").exists(), "missing ema_2.pt"
        ck1 = torch.load(out_dir / "latest.pt", map_location="cpu", weights_only=False)
        assert ck1["state"]["iteration"] == 3
        assert ck1["cfg"]["mc_value_head"] is True

        # Phase 2: resume to iteration 5
        r2 = subprocess.run(base_cmd + ["--iterations", "5"], capture_output=True, text=True, check=True)
        ck2 = torch.load(out_dir / "latest.pt", map_location="cpu", weights_only=False)
        assert ck2["state"]["iteration"] == 5, f"expected resumed iter 5, got {ck2['state']['iteration']}"
        assert (out_dir / "ema_4.pt").exists(), "missing ema_4.pt after resume"
        log_txt = (out_dir / "log.txt").read_text()
        assert "resumed train_v9 at iter 3" in log_txt
        assert "Hn " in log_txt and "cons " in log_txt and "mc " in log_txt and "cf " in log_txt and "expi " in log_txt and "lg(" in log_txt
    print("PASS test_train_v9_e2e_and_resume")


def test_pre_v9_init_upgrade_and_eval_compat():
    """Verify upgrading a pre-v9 checkpoint (mc_value_head=False) via --init and loading ema_*.pt in evaluate.py."""
    from dataclasses import asdict
    import evaluate as evalmod

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        cfg0 = _tiny_cfg(mc_value_head=False)
        m0 = LoxiasModel(cfg0)
        init_p = td_p / "pre_v9.pt"
        torch.save({"cfg": asdict(cfg0), "model": m0.state_dict()}, init_p)
        out_dir = td_p / "run"
        cmd = [
            sys.executable, str(ROOT / "selfplay" / "py" / "train_v9.py"), str(out_dir),
            "--init", str(init_p),
            "--tables", TABLES,
            "--teams-a", TEAMS, "--teams-b", "none", "--teams-c", "none", "--shares", "1",
            "--games", "32", "--turns", "12", "--batch-size", "64", "--accum", "2", "--lanes", "2",
            "--threads", "2", "--value-warmup", "1", "--eg-rescore", "0",
            "--eval-every", "0", "--eval-opponent", "none", "--save-every", "2",
            "--iterations", "2", "--compile", "off", "--device", "cpu", "--seed", "0",
        ]
        subprocess.run(cmd, capture_output=True, text=True, check=True)
        ema_p = out_dir / "ema_2.pt"
        ck = torch.load(ema_p, map_location="cpu", weights_only=False)
        assert ck["cfg"]["mc_value_head"] is True and ck["cfg"]["mc_heads"] == 4 and ck["cfg"]["mc_prior_scale"] > 0.0
        pl = evalmod.make_player(f"sp:{ema_p}", torch.device("cpu"))
        assert isinstance(pl.model, LoxiasModel) and pl.model.mc_value_heads is not None and len(pl.model.mc_value_heads) == 4
        assert pl.model.mc_prior_heads is not None and len(pl.model.mc_prior_heads) == 4
    print("PASS test_pre_v9_init_upgrade_and_eval_compat")


if __name__ == "__main__":
    test_policy_param_noise_exact()
    test_mc_value_head_and_muon_routing()
    test_normalized_entropy_floor_and_temp_ratio()
    test_league_pool_uniform_and_pfsp()
    test_mc_and_consistency_targets()
    test_matrix_nash_and_1ply_cf()
    test_collector_v9_all_mechanisms()
    test_dynamo_zero_graph_breaks()
    test_train_v9_e2e_and_resume()
    test_pre_v9_init_upgrade_and_eval_compat()
    print("\nALL 10 v9 TESTS PASSED!")
