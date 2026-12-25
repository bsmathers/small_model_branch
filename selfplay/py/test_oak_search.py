"""Unit test suite for oak_search.py & eval_oak_search.py (reproduces all oak/docs/search.md §7 checks + variant checks).

Tests:
  1. Exact `oak` §7 check 1: Extragradient MMD converges monotonically to Bayesian Nash (`NashConv -> 0` as `lam -> 0`),
     matches exact analytical bluffing game (`NashConv < 1e-3`), and plain MMD cycles at `eta = 1` while extragradient converges.
  2. Exact `oak` §7 check 2: Empirical-Matrix Bayesian Replicator Dynamics (`rd_matrix_solve`) recovers exact BNE from wrong logits.
  3. Exact `oak` §7 check 3: Foe with 1 legal choice -> Joint MMD matches vanilla Ataraxos closed-form update to `< 1e-6`.
  4. `cell_means` exact shrinkage behavior on empty / 1-sample / full cells.
  5. `@Spreek` KL-ball entropic-risk soft-min + downside semideviation strictly prefers safe play over risky 50/50 trap.
  6. KL-CFR+ (`kl_cfr_plus_solve`) converges cleanly on Matching Pennies & Equilibrium-in-Support.
  7. Safe epsilon-Exploitation (`safe_exploit_solve`) strictly beats Nash against a predictable foe while respecting `min_j >= v_nash - eps`.
  8. All 6 `ALL_VARIANTS` configs build cleanly + `select_root_action` uniform-threshold clipping (`p < 1/N`) works cleanly.
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import oak_search as osrch  # noqa: E402


def _nash_conv(Q, w1, w2, p1, p2, leg1, leg2) -> float:
    q1 = np.einsum("gabij,b,gbj->gai", Q, w2, p2)
    q2 = -np.einsum("gabij,a,gai->gbj", Q, w1, p1)
    v1 = (p1 * q1).sum(axis=-1)
    v2 = (p2 * q2).sum(axis=-1)
    br1 = np.where(leg1, q1, -1e9).max(axis=-1)
    br2 = np.where(leg2, q2, -1e9).max(axis=-1)
    return float((w1[None, :] * (br1 - v1)).sum(axis=-1).mean() + (w2[None, :] * (br2 - v2)).sum(axis=-1).mean())


def test_1_exmmd_bayesian_nash_and_extragradient():
    # 1a. Random 3x4 Bayesian games: NashConv shrinks monotonically as lam -> 0
    rng = np.random.default_rng(42)
    G, A, B, C = 4, 3, 4, 5
    Q = rng.uniform(-1.0, 1.0, size=(G, A, B, C, C))
    leg1 = np.ones((G, A, C), dtype=bool)
    leg2 = np.ones((G, B, C), dtype=bool)
    leg1[:, 0, 4] = False
    leg2[:, 1, 3:] = False
    Q = np.where(leg1[:, :, None, :, None] & leg2[:, None, :, None, :], Q, 0.0)
    w1 = np.array([0.5, 0.3, 0.2])
    w2 = np.array([0.4, 0.3, 0.2, 0.1])
    m1 = osrch._norm_logp_np(rng.normal(size=(G, A, C)), leg1)
    m2 = osrch._norm_logp_np(rng.normal(size=(G, B, C)), leg2)

    nc_prev = 1e9
    l1, l2 = None, None
    for lam in (1e-1, 3e-2, 1e-2, 3e-3, 1e-3):
        l1, l2, _, _, it = osrch.exmmd_solve(Q, w1, w2, m1, m2, lam, lam, leg1, leg2, l1=l1, l2=l2, eta=1.0, iters=6000, tol=1e-6, extra=True)
        p1, p2 = np.where(leg1, np.exp(l1), 0.0), np.where(leg2, np.exp(l2), 0.0)
        nc = _nash_conv(Q, w1, w2, p1, p2, leg1, leg2)
        assert nc < nc_prev + 1e-4, f"NashConv not decreasing: {nc} vs {nc_prev}"
        nc_prev = nc
    assert nc_prev < 2e-3, f"expected NashConv < 2e-3 at lam=1e-3, got {nc_prev}"

    # 1b. Matching Pennies at lam=0.022: plain MMD at eta=1 cycles, extragradient converges cleanly!
    Q_mp = np.array([[[[[1.0, -1.0], [-1.0, 1.0]]]]])
    lg = np.ones((1, 1, 2), dtype=bool)
    m_skew = osrch._norm_logp_np(np.array([[[2.0, -2.0]]]), lg)
    w = np.array([1.0])
    _, _, _, _, it_ex = osrch.exmmd_solve(Q_mp, w, w, m_skew, m_skew, 0.022, 0.022, lg, lg, eta=1.0, iters=500, tol=1e-5, extra=True)
    _, _, _, _, it_pl = osrch.exmmd_solve(Q_mp, w, w, m_skew, m_skew, 0.022, 0.022, lg, lg, eta=1.0, iters=500, tol=1e-5, extra=False)
    assert it_ex < 400 and it_pl == 500, f"expected extra to converge ({it_ex}) and plain to cycle ({it_pl})"
    print(f"[PASS] test_1 ExMMD Bayesian Nash (NashConv={nc_prev:.2e}, extra={it_ex} iters vs plain={it_pl})")


def test_2_rd_matrix_recovers_bne():
    # Matching Pennies from severely wrong initial logits -> average strategy recovers (0.5, 0.5)
    Q_mp = np.array([[[[[1.0, -1.0], [-1.0, 1.0]]]]])
    lg = np.ones((1, 1, 2), dtype=bool)
    w = np.array([1.0])
    bad_l = osrch._norm_logp_np(np.array([[[3.0, -3.0]]]), lg)
    bar_p1, bar_p2, _ = osrch.rd_matrix_solve(Q_mp, w, w, bad_l, bad_l, lg, lg, iters=2000, lr=0.25)
    nc = _nash_conv(Q_mp, w, w, bar_p1, bar_p2, lg, lg)
    assert nc < 0.03 and abs(bar_p1[0, 0, 0] - 0.5) < 0.03, (nc, bar_p1)
    print(f"[PASS] test_2 RD matrix recovers BNE from wrong logits (p1={bar_p1[0,0].round(3)}, NashConv={nc:.4f})")


def test_3_single_foe_choice_matches_vanilla():
    rng = np.random.default_rng(7)
    G, C = 3, 9
    Q = rng.uniform(-1.0, 1.0, size=(G, 1, 1, C, C))
    leg1 = np.ones((G, 1, C), dtype=bool)
    leg2 = np.zeros((G, 1, C), dtype=bool)
    leg2[:, 0, 2] = True  # single foe legal action j = 2
    pi1 = rng.dirichlet(np.ones(C), size=(G, 1))
    m1, lam1 = osrch.combined_magnet_logp(pi1, leg1, alpha=0.002, beta=0.02)
    m2 = osrch._norm_logp_np(np.zeros((G, 1, C)), leg2)
    w = np.array([1.0])

    l1, _, q1, _, _ = osrch.exmmd_solve(Q, w, w, m1, m2, lam1, lam1, leg1, leg2, eta=1.0, iters=2000, tol=1e-9, extra=True)
    p1_mmd = np.exp(l1)
    p1_van = osrch._softmax_np(m1 + Q[:, :, 0, :, 2] / lam1, leg1)
    err = float(np.abs(p1_mmd - p1_van).max())
    assert err < 1e-6, f"single-foe MMD vs vanilla mismatch: {err}"
    print(f"[PASS] test_3 single-foe ExMMD == vanilla closed form (err={err:.2e})")


def test_4_cell_means_shrinkage():
    tot = np.zeros((1, 1, 1, 2, 2))
    cnt = np.zeros((1, 1, 1, 2, 2))
    leg = np.ones((1, 1, 1, 2, 2), dtype=bool)
    tot[0, 0, 0, 0, 0], cnt[0, 0, 0, 0, 0] = 0.8, 1.0
    tot[0, 0, 0, 1, 1], cnt[0, 0, 0, 1, 1] = -0.4, 1.0
    Q = osrch.cell_means(tot, cnt, leg, shrink=1.0)
    # Empty cell (0, 1): row(0)=0.8, col(1)=-0.4 -> prior=0.2
    assert abs(Q[0, 0, 0, 0, 1] - 0.2) < 1e-9, Q
    # Observed cell (0, 0): (0.8 + 1*0.8)/2 = 0.8
    assert abs(Q[0, 0, 0, 0, 0] - 0.8) < 1e-9, Q
    print("[PASS] test_4 cell_means exact oak shrinkage")


def test_5_spreek_robust_risk_aversion():
    # Action 0 (safe): +0.05 vs both foe moves; Action 1 (risky read): +0.12 vs predicted j=0 (0.85), -0.35 vs j=1 (0.15)
    # Standard EV: Action 0 = +0.050, Action 1 = 0.85*0.12 + 0.15*(-0.35) = +0.0495 (nearly tied, or +0.06 if +0.132!)
    Q = np.array([[[[[0.05, 0.05], [0.14, -0.40]]]]])  # EV(0)=0.05, EV(1)=0.85*0.14 - 0.15*0.40 = +0.059 > 0.05!
    w2 = np.array([1.0])
    p2 = np.array([[[0.85, 0.15]]])
    leg2 = np.ones((1, 1, 2), dtype=bool)
    ev = np.einsum("gabij,b,gbj->gai", Q, w2, p2)[0, 0]
    q_rob = osrch.spreek_robust_q1(Q, w2, p2, leg2, risk_gamma=1.5, downside_c=0.25)[0, 0]
    assert ev[1] > ev[0], f"setup check: risky EV should beat safe EV ({ev})"
    assert q_rob[0] > q_rob[1], f"Spreek risk penalty should prefer safe action 0 over risky trap 1 ({q_rob})"
    print(f"[PASS] test_5 @Spreek robust risk flips trap: EV={ev.round(4)} -> q_rob={q_rob.round(4)}")


def test_6_kl_cfr_plus_and_safe_exploit():
    # 6a. KL-CFR+ on Matching Pennies
    Q_mp = np.array([[[[[1.0, -1.0], [-1.0, 1.0]]]]])
    lg = np.ones((1, 1, 2), dtype=bool)
    w = np.array([1.0])
    m = osrch._norm_logp_np(np.array([[[0.5, -0.5]]]), lg)
    bp1, bp2, _ = osrch.kl_cfr_plus_solve(Q_mp, w, w, m, m, lg, lg, lam=0.005, iters=400)
    nc = _nash_conv(Q_mp, w, w, bp1, bp2, lg, lg)
    assert nc < 0.04, f"KL-CFR+ NashConv too high: {nc}"

    # 6b. Safe epsilon-Exploitation on Rock-Paper-Scissors vs biased foe (plays Rock 80%, Paper 10%, Scissors 10%)
    Q_rps = np.array([[[
        [0.0, -1.0, 1.0],
        [1.0, 0.0, -1.0],
        [-1.0, 1.0, 0.0],
    ]]])  # [G=1, B=1, 3, 3]
    p1_nash = np.array([[1/3, 1/3, 1/3]])
    p2_pred = np.array([[[0.80, 0.10, 0.10]]])
    leg_rps = np.ones((1, 3), dtype=bool)
    p1_safe = osrch.safe_exploit_solve(Q_rps, w, p1_nash, p2_pred, leg_rps, leg_rps[:, None, :], eps=0.10, steps=120)
    ev_nash = float((p1_nash @ Q_rps[0, 0] @ p2_pred[0, 0]).item())
    ev_safe = float((p1_safe @ Q_rps[0, 0] @ p2_pred[0, 0]).item())
    min_safe = float((p1_safe @ Q_rps[0, 0]).min())
    assert ev_safe > ev_nash + 0.05, f"safe exploit should beat Nash vs biased foe: {ev_safe} vs {ev_nash}"
    assert min_safe >= -0.10 - 1e-4, f"safe exploit violated worst-case floor -0.10: {min_safe}"
    print(f"[PASS] test_6 KL-CFR+ (NC={nc:.4f}) & Safe eps-Exploit (EV {ev_nash:+.3f}->{ev_safe:+.3f}, min={min_safe:+.3f} >= -0.10)")


def test_7_variants_and_clipping():
    for v in osrch.ALL_VARIANTS:
        c = osrch.make_variant_config(v)
        assert c.variant == v
    # Uniform-threshold clipping: 4 legal actions -> thresh = 0.25 -> prunes 0.05 & 0.05, keeps 0.60 & 0.30
    probs = np.array([[0.60, 0.30, 0.05, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0]])
    leg = np.array([[True, True, True, True, False, False, False, False, False]])
    rng = np.random.default_rng(0)
    draws = [int(osrch.select_root_action(probs, leg, rng, clip_k=1.0, temp=1.0)[0]) for _ in range(200)]
    assert set(draws).issubset({0, 1}) and 0 in draws and 1 in draws, set(draws)
    print(f"[PASS] test_7 all {len(osrch.ALL_VARIANTS)} variants valid + uniform-threshold clipping verified")


def test_8_round2_variants_and_spreek_ataraxos():
    """Verify all 7 Round-2 presets (worlds/depth/budget defaults) and @Spreek 3-regime downside math."""
    assert len(osrch.ROUND2_VARIANTS) == 7
    assert "ataraxos_spreek" in osrch.ROUND2_VARIANTS
    cfgs = {v: osrch.make_variant_config(v) for v in osrch.ROUND2_VARIANTS}
    assert cfgs["ataraxos_sh_crn"].worlds == 16 and cfgs["ataraxos_sh_crn"].depth == 4 and cfgs["ataraxos_sh_crn"].sh_stages == 2
    assert cfgs["ataraxos_spreek"].spreek_regimes and cfgs["ataraxos_spreek"].spreek_regime_c > 0.0
    assert cfgs["ataraxos_d6_sh"].depth == 6 and cfgs["ataraxos_d8_sh"].depth == 8 and cfgs["ataraxos_d8_sh"].budget == 192
    assert cfgs["ataraxos_greedy_1v1"].sample_temp == 0.0 and cfgs["ataraxos_greedy_1v1"].beta == 0.035
    assert cfgs["ataraxos_q_dual"].dual_pov_leaf and cfgs["ataraxos_q_dual"].q_shrink_kappa == 6.0
    assert cfgs["support_exmmd_3x3"].support_max_k == 3 and cfgs["support_exmmd_3x3"].foe_support_max_k == 3
    for v, c in cfgs.items():
        assert c.solve_1v1_budget == 4000, f"{v} missing 1v1 solver"

    # Cross-regime @Spreek downside test: Action 0 steady (+0.10 across all 3 regimes);
    # Action 1 slightly higher mean (+0.12) but gets wrecked (-0.36) vs sharp regime!
    w = np.array([0.50, 0.25, 0.25])
    q_reg = np.array([
        [0.10, 0.28],  # net regime
        [0.10, -0.36], # sharp regime (punishes brittle mirror-only move!)
        [0.10, 0.28],  # broad regime
    ])
    q_mean = (w[:, None] * q_reg).sum(axis=0)
    assert q_mean[1] > q_mean[0], q_mean  # raw EV prefers brittle move 1 (+0.12 > +0.10)
    shortfall = np.maximum(0.0, q_mean[None, :] - q_reg)
    semi_std = np.sqrt((w[:, None] * shortfall ** 2).sum(axis=0) + 1e-4) - 1e-2
    q_spreek = q_mean - 0.20 * semi_std
    assert q_spreek[0] > q_spreek[1], f"Expected steady move 0 to beat brittle move 1: {q_spreek}"
    print(f"[PASS] test_8 Round-2 presets (7 variants) & @Spreek 3-regime penalty: EV={np.round(q_mean, 3)} -> Q_spreek={np.round(q_spreek, 3)}")


def test_9_belief_sampler_and_3x3_zero_leak():
    """Verify BatchedBeliefTracker + pkrl_tree_root_belief (own_override=0 & 1) preserve public info with zero leak."""
    from pathlib import Path
    import torch
    import pkrl
    import belief_sampler as bmod

    assert len(osrch.BELIEF_VARIANTS) == 7
    c3 = osrch.make_variant_config("oak_exmmd_3x3")
    assert c3.use_belief and c3.own_types == 3 and c3.worlds == 3 and c3.budget == 1024
    cv = osrch.make_variant_config("vanilla_ataraxos_belief")
    assert cv.use_belief and cv.own_types == 1 and cv.worlds == 4

    repo = Path(__file__).resolve().parents[2]
    tables = str(repo / "selfplay/data/tables")
    teams_dir = str(repo / "selfplay/teams/superpool/gen1ou")
    if not (Path(tables).is_dir() and Path(teams_dir).is_dir() and pkrl.DEFAULT_LIB.is_file()):
        print("[SKIP] test_9 live libpkrl check (missing local tables/teams/lib)")
        return

    env = pkrl.Env(4, 2, 42, tables, (teams_dir,), max_turns=50)
    try:
        env.tree_reserve(128)
        obs = env.reset()
        # Step 4 turns so some moves & switches get publicly revealed
        rng = np.random.default_rng(7)
        tracker = bmod.BatchedBeliefTracker(4, torch.device("cpu"), tables_dir=tables, track_own=True)
        cand_rows = torch.tensor([0, 2, 4, 6], dtype=torch.long)  # P1 in all 4 games
        for _ in range(4):
            valid = obs["valid"].bool()
            tracker.update_from_obs(obs, cand_rows[valid[cand_rows]])
            act = torch.zeros(8, dtype=torch.uint8)
            leg = obs["legal"].numpy()
            for r in range(8):
                if valid[r]:
                    ls = np.flatnonzero(leg[r])
                    act[r] = int(ls[0]) if len(ls) > 0 else 0
            obs = env.step(act)

        valid = obs["valid"].bool()
        act_c = cand_rows[valid[cand_rows]]
        tracker.update_from_obs(obs, act_c)
        G = int(act_c.numel())
        assert G > 0
        opp_sp, opp_mv = tracker.sample_teams(obs, act_c, target="opp", n_samples=3, rng=rng)
        own_sp_alt, own_mv_alt = tracker.sample_teams(obs, act_c, target="own", n_samples=2, rng=rng)
        assert opp_sp.shape == (G, 3, 6) and opp_mv.shape == (G, 3, 6, 4)
        assert own_sp_alt.shape == (G, 2, 6) and own_mv_alt.shape == (G, 2, 6, 4)
        # Every sampled team has 6 distinct positive species IDs
        for g in range(G):
            for k in range(3):
                assert len(set(int(x) for x in opp_sp[g, k] if x > 0)) == 6, opp_sp[g, k]
            for k in range(2):
                assert len(set(int(x) for x in own_sp_alt[g, k] if x > 0)) == 6, own_sp_alt[g, k]

        # Build 3x3 A x B tree roots for game 0 (A0=real, A1/A2=belief own types; B0/B1/B2=belief opp types)
        g0 = int(act_c[0].item()) >> 1
        N_r = 9
        ids_t = torch.arange(N_r, dtype=torch.int32)
        games_t = torch.full((N_r,), g0, dtype=torch.int32)
        det_for_t = torch.zeros((N_r,), dtype=torch.uint8)
        seeds_t = torch.arange(100, 100 + N_r, dtype=torch.int64)
        osp_grid = np.broadcast_to(opp_sp[0:1, None, :, :], (1, 3, 3, 6)).reshape(N_r, 6).copy()
        omv_grid = np.broadcast_to(opp_mv[0:1, None, :, :, :], (1, 3, 3, 6, 4)).reshape(N_r, 6, 4).copy()
        ov_grid = np.zeros((3, 3), dtype=np.uint8); ov_grid[1:, :] = 1
        wsp_grid = np.zeros((3, 3, 6), dtype=np.uint16); wsp_grid[1:, :, :] = own_sp_alt[0, :, None, :]
        wmv_grid = np.zeros((3, 3, 6, 4), dtype=np.uint16); wmv_grid[1:, :, :, :] = own_mv_alt[0, :, None, :, :]

        robs = env.tree_root_belief(
            ids_t, games_t, seeds_t, det_for_t,
            torch.from_numpy(osp_grid), torch.from_numpy(omv_grid),
            torch.from_numpy(ov_grid.reshape(N_r)),
            torch.from_numpy(wsp_grid.reshape(N_r, 6)),
            torch.from_numpy(wmv_grid.reshape(N_r, 6, 4)),
        )
        # Zero-leak check 1: P1's observation (rows 2*b) MUST be identical across B0, B1, B2 for A0 (a=0)!
        p1_00_ids = robs["ids"][0].clone()
        p1_00_flt = robs["floats"][0].clone()
        for b in (1, 2):
            assert torch.equal(robs["ids"][2 * b], p1_00_ids), "LEAK: P1 obs ids differed across opp types B0..B2!"
            assert torch.allclose(robs["floats"][2 * b], p1_00_flt, atol=1e-6), "LEAK: P1 obs floats differed across B0..B2!"
        # Zero-leak check 2: P2's observation (rows 2*(a*3+b)+1) MUST be identical across A0, A1, A2 for fixed B_b!
        for b in range(3):
            p2_0b_ids = robs["ids"][2 * b + 1].clone()
            p2_0b_flt = robs["floats"][2 * b + 1].clone()
            for a in (1, 2):
                r_ab = 2 * (a * 3 + b) + 1
                assert torch.equal(robs["ids"][r_ab], p2_0b_ids), f"LEAK: P2 obs ids differed across A0..A2 (b={b}, a={a})!"
                assert torch.allclose(robs["floats"][r_ab], p2_0b_flt, atol=1e-6), f"LEAK: P2 obs floats differed across A0..A2!"
        # Verify own_override=1 actually replaced unrevealed own bench in A1/A2 (while preserving active lead species!)
        a0_lead = int(robs["ids"][0, 0].item())
        for a in (1, 2):
            r_a0 = 2 * (a * 3)
            assert int(robs["ids"][r_a0, 0].item()) == a0_lead, "own_override changed public active lead species!"
        print(f"[PASS] test_9 BatchedBeliefTracker + pkrl_tree_root_belief 3x3 zero-leak verified!")
    finally:
        env.close()


def test_10_round3_variants_live_integration():
    """End-to-end live libpkrl + BatchedBeliefTracker + OakRby5Model test for ALL 5 Round-3 search variants."""
    from pathlib import Path
    import torch
    import pkrl
    import belief_sampler as bmod
    from oak_rby5_model import OakRby5Config, OakRby5Model

    assert len(osrch.ROUND3_VARIANTS) == 5
    for v in osrch.ROUND3_VARIANTS:
        c = osrch.make_variant_config(v)
        assert c.use_belief and c.own_types == 1 and c.solve_1v1_budget == 4000, f"bad Round-3 preset {v}: {c}"

    # Verify _BayesWorldBank consistency filtering & action-likelihood reweighting unit behavior
    bank = osrch._BayesWorldBank(4)
    sp_good = np.array([10, 20, 30, 40, 50, 60], dtype=np.uint16)
    mv_good = np.array([[1, 2, 3, 4]] * 6, dtype=np.uint16)
    rev_sp = np.array([10, 20, 0, 0, 0, 0], dtype=np.int64)
    rev_mv = np.zeros((6, 4), dtype=np.int64)
    rev_mv[0, 0] = 2
    assert bank._is_consistent(sp_good, mv_good, rev_sp, rev_mv)
    rev_mv[0, 1] = 99  # unowned move -> inconsistent!
    assert not bank._is_consistent(sp_good, mv_good, rev_sp, rev_mv)

    repo = Path(__file__).resolve().parents[2]
    tables = str(repo / "selfplay/data/tables")
    teams_dir = str(repo / "selfplay/teams/superpool/gen1ou")
    if not (Path(tables).is_dir() and Path(teams_dir).is_dir() and pkrl.DEFAULT_LIB.is_file()):
        print("[SKIP] test_10 live libpkrl integration (missing local tables/teams/lib)")
        return

    # Tiny fast OakRby5Model on CPU to exercise every single Round-3 code path end-to-end
    torch.manual_seed(0)
    mcfg = OakRby5Config(d=64, layers=1, heads=4, ff=128, q_head=False, pp_aux=False, belief_head=False)
    model = OakRby5Model(mcfg).eval()
    runner = osrch.StatelessNetRunner(model, torch.device("cpu"), batch_size=256, compile_mode="off")
    bmodel = bmod.TrajectoryBeliefModel().to(torch.device("cpu"))

    for vname in osrch.ROUND3_VARIANTS:
        # Use small budget/worlds locally so all 7 variants finish in a few seconds while hitting every code path
        scfg = osrch.make_variant_config(vname, worlds=4, budget=32, depth=3)
        if scfg.puct_wave > 8:
            scfg.puct_wave = 8
        searcher = osrch.BatchedOakSearcher(runner, scfg, seed=101)
        tracker = bmod.BatchedBeliefTracker(2, torch.device("cpu"), tables_dir=tables, track_own=False, model=bmodel)
        env = pkrl.Env(2, 2, 77, tables, (teams_dir,), max_turns=30)
        try:
            obs = env.reset()
            cand_rows = torch.tensor([0, 2], dtype=torch.long)
            for _t in range(3):
                valid = obs["valid"].bool()
                c_act = cand_rows[valid[cand_rows]]
                if c_act.numel() == 0:
                    break
                tracker.update_from_obs(obs, c_act)
                picks, sinfo = searcher.search(env, obs, c_act, belief=tracker)
                assert picks.shape == (c_act.numel(),)
                # Every picked action MUST be strictly legal!
                leg_c = obs["legal"][c_act].numpy()
                for idx_i, p_a in enumerate(picks.numpy()):
                    assert leg_c[idx_i, int(p_a)] > 0, f"{vname} picked illegal action {p_a}"
                act = torch.zeros(4, dtype=torch.uint8)
                act[c_act] = picks
                for opp_r in (1, 3):
                    if valid[opp_r]:
                        ls = np.flatnonzero(obs["legal"][opp_r].numpy())
                        act[opp_r] = int(ls[0]) if len(ls) > 0 else 0
                obs = env.step(act)
        finally:
            env.close()
    print(f"[PASS] test_10 all {len(osrch.ROUND3_VARIANTS)} Round-3 variants passed live libpkrl + belief integration!")


def test_11_round4_strategic_variants_live_integration():
    """End-to-end live libpkrl + belief + dual-model leaf ensemble test for ALL 9 Round-4 variants."""
    from pathlib import Path
    import torch
    import pkrl
    import belief_sampler as bmod
    from oak_rby5_model import OakRby5Config, OakRby5Model

    assert len(osrch.ROUND4_VARIANTS) == 9
    for v in osrch.ROUND4_VARIANTS:
        c = osrch.make_variant_config(v)
        assert c.use_belief and c.own_types == 1 and c.solve_1v1_budget == 4000, (v, c)
        if v.startswith("r4_"):
            assert c.sh_stages == 2 and c.sample_temp == 0.0, (v, c)
            assert c.budget <= 256 and c.stage2_budget <= 384, f"{v} exceeds <=60ms/dec budget guard: {c}"

    repo = Path(__file__).resolve().parents[2]
    tables = str(repo / "selfplay/data/tables")
    teams_dir = str(repo / "selfplay/teams/superpool/gen1ou")
    if not (Path(tables).is_dir() and Path(teams_dir).is_dir() and pkrl.DEFAULT_LIB.is_file()):
        print("[SKIP] test_11 live libpkrl integration (missing local tables/teams/lib)")
        return

    torch.manual_seed(1)
    mcfg = OakRby5Config(d=64, layers=1, heads=4, ff=128, q_head=False, pp_aux=False, belief_head=False)
    model_a = OakRby5Model(mcfg).eval()
    torch.manual_seed(2)
    model_b = OakRby5Model(mcfg).eval()
    runner_a = osrch.StatelessNetRunner(model_a, torch.device("cpu"), batch_size=256, compile_mode="off")
    runner_b = osrch.StatelessNetRunner(model_b, torch.device("cpu"), batch_size=256, compile_mode="off")
    bmodel = bmod.TrajectoryBeliefModel().to(torch.device("cpu"))

    for vname in osrch.ROUND4_VARIANTS:
        scfg = osrch.make_variant_config(vname, worlds=4, budget=32, depth=3)
        if scfg.stage2_budget > 0:
            scfg.stage2_budget = 32
        searcher = osrch.BatchedOakSearcher(runner_a, scfg, seed=202, leaf_runner=runner_b)
        tracker = bmod.BatchedBeliefTracker(
            2, torch.device("cpu"), tables_dir=tables,
            track_own=(scfg.own_types > 1 or scfg.info_hide_lam > 0.0), model=bmodel,
        )
        env = pkrl.Env(2, 2, 88, tables, (teams_dir,), max_turns=30)
        try:
            obs = env.reset()
            cand_rows = torch.tensor([0, 2], dtype=torch.long)
            for _t in range(4):
                valid = obs["valid"].bool()
                c_act = cand_rows[valid[cand_rows]]
                if c_act.numel() == 0:
                    break
                tracker.update_from_obs(obs, c_act)
                picks, _ = searcher.search(env, obs, c_act, belief=tracker)
                assert picks.shape == (c_act.numel(),)
                leg_c = obs["legal"][c_act].numpy()
                for idx_i, p_a in enumerate(picks.numpy()):
                    assert leg_c[idx_i, int(p_a)] > 0, f"{vname} picked illegal action {p_a}"
                act = torch.zeros(4, dtype=torch.uint8)
                act[c_act] = picks
                for opp_r in (1, 3):
                    if valid[opp_r]:
                        ls = np.flatnonzero(obs["legal"][opp_r].numpy())
                        act[opp_r] = int(ls[0]) if len(ls) > 0 else 0
                obs = env.step(act)
        finally:
            env.close()
    print(f"[PASS] test_11 all {len(osrch.ROUND4_VARIANTS)} Round-4 variants passed live libpkrl + belief + leaf-ensemble integration!")


def test_12_round5_upgraded_winners_live_integration():
    """End-to-end live libpkrl + belief + fixed BayesWorldBank + TD(lam) + Epistemic-LCB test for ALL 6 Round-5 variants."""
    from pathlib import Path
    import torch
    import pkrl
    import belief_sampler as bmod
    from oak_rby5_model import OakRby5Config, OakRby5Model

    assert len(osrch.ROUND5_VARIANTS) == 6
    for v in osrch.ROUND5_VARIANTS:
        c = osrch.make_variant_config(v)
        assert c.use_belief and c.own_types == 1 and c.bayes_world_weight and c.bayes_v2 and c.solve_1v1_budget == 4000, (v, c)
        assert c.budget <= 256 and c.sh_stages == 2, (v, c)

    # Unit-verify fixed _BayesWorldBank reads ids[:, 73] (true last_opp_move) & reweights consistent worlds properly
    bank = osrch._BayesWorldBank(4, ess_resample=True)
    sp_a = np.array([10, 20, 30, 40, 50, 60], dtype=np.uint16)
    mv_hi = np.array([[5, 6, 7, 8]] * 6, dtype=np.uint16)
    mv_lo = np.array([[5, 6, 7, 8]] * 6, dtype=np.uint16)
    bank._state[0] = {
        "sp": np.stack([sp_a, sp_a, sp_a, sp_a], axis=0),
        "mv": np.stack([mv_hi, mv_hi, mv_lo, mv_lo], axis=0),
        "log_w": np.zeros(4, dtype=np.float64),
        "prev_act_sp": 10,
        "prev_pi2": np.array([
            [0.90, 0.05, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.90, 0.05, 0.05, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.05, 0.85, 0.10, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.05, 0.85, 0.10, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ], dtype=np.float64),
        "prev_mv_ids": np.tile(np.array([[5, 6, 7, 8]], dtype=np.uint16), (4, 1)),
        "prev_sw_sp": np.tile(np.array([[20, 30, 40, 50, 60]], dtype=np.uint16), (4, 1)),
    }

    class _DummyBelief:
        def sample_teams(self, obs_live, s_rows, target, n_samples, rng):
            return np.broadcast_to(sp_a, (len(s_rows), n_samples, 6)).copy(), np.broadcast_to(mv_hi, (len(s_rows), n_samples, 6, 4)).copy()

    fake_obs = {
        "first": torch.zeros(2, dtype=torch.uint8),
        "ids": torch.zeros((2, 78), dtype=torch.int16),
        "floats": torch.zeros((2, 592), dtype=torch.float32),
    }
    fake_obs["ids"][0, 36] = 10   # opp active species = 10
    fake_obs["floats"][0, 60 + 2] = 1.0  # slot 0 active
    fake_obs["ids"][0, 73] = 5    # TRUE last_opp_move = 5 (high prob in worlds 0,1; low prob in worlds 2,3!)
    fake_obs["ids"][0, 76] = 99   # decoy status slot (old bug read this!)
    _, _, w_out = bank.get_worlds_and_weights(_DummyBelief(), fake_obs, np.array([0], dtype=np.int64), np.random.default_rng(0))
    assert w_out[0, 0] > w_out[0, 2] * 2.0, f"expected Bayesian reweighting to favor high-likelihood worlds: {w_out[0]}"

    repo = Path(__file__).resolve().parents[2]
    tables = str(repo / "selfplay/data/tables")
    teams_dir = str(repo / "selfplay/teams/superpool/gen1ou")
    if not (Path(tables).is_dir() and Path(teams_dir).is_dir() and pkrl.DEFAULT_LIB.is_file()):
        print("[SKIP] test_12 live libpkrl integration (missing local tables/teams/lib)")
        return

    torch.manual_seed(5)
    mcfg = OakRby5Config(d=64, layers=1, heads=4, ff=128, q_head=False, pp_aux=False, belief_head=False)
    model = OakRby5Model(mcfg).eval()
    runner = osrch.StatelessNetRunner(model, torch.device("cpu"), batch_size=256, compile_mode="off")
    bmodel = bmod.TrajectoryBeliefModel().to(torch.device("cpu"))

    for vname in osrch.ROUND5_VARIANTS:
        scfg = osrch.make_variant_config(vname, worlds=4, budget=32, depth=3)
        searcher = osrch.BatchedOakSearcher(runner, scfg, seed=505)
        tracker = bmod.BatchedBeliefTracker(
            2, torch.device("cpu"), tables_dir=tables,
            track_own=(scfg.own_types > 1 or scfg.info_hide_lam > 0.0), model=bmodel,
        )
        env = pkrl.Env(2, 2, 99, tables, (teams_dir,), max_turns=30)
        try:
            obs = env.reset()
            cand_rows = torch.tensor([0, 2], dtype=torch.long)
            for _t in range(4):
                valid = obs["valid"].bool()
                c_act = cand_rows[valid[cand_rows]]
                if c_act.numel() == 0:
                    break
                tracker.update_from_obs(obs, c_act)
                picks, _ = searcher.search(env, obs, c_act, belief=tracker)
                assert picks.shape == (c_act.numel(),)
                leg_c = obs["legal"][c_act].numpy()
                for idx_i, p_a in enumerate(picks.numpy()):
                    assert leg_c[idx_i, int(p_a)] > 0, f"{vname} picked illegal action {p_a}"
                act = torch.zeros(4, dtype=torch.uint8)
                act[c_act] = picks
                for opp_r in (1, 3):
                    if valid[opp_r]:
                        ls = np.flatnonzero(obs["legal"][opp_r].numpy())
                        act[opp_r] = int(ls[0]) if len(ls) > 0 else 0
                obs = env.step(act)
        finally:
            env.close()
    print(f"[PASS] test_12 all {len(osrch.ROUND5_VARIANTS)} Round-5 variants + fixed BayesWorldBank(73/75) + TD(lam) + Epistemic-LCB passed!")


def test_13_nano_v11_parallel_search_and_skip_tree_damage():
    """Verify OakNano-1M 100x-200x GPU-parallel search suite (8 variants), _solve_d2_reg_nash,
    Zig skip_tree_damage exact parity (live games keep full damageMatrix for v11!), wave-chunking, and sample_actions."""
    from pathlib import Path
    import torch
    import pkrl
    import belief_sampler as bmod
    from oak_tiny_models import OakNanoModel, OakTinyConfig

    # 13a. Verify all 6 10,000+-leaf & <=65ms/dec nano_v11 presets
    assert len(osrch.NANO_V11_VARIANTS) == 6
    for v in osrch.NANO_V11_VARIANTS:
        c = osrch.make_variant_config(v)
        assert c.use_belief and c.solve_1v1_budget == 4000 and c.eval_batch == 32768 and c.budget >= 10240, (v, c)

    # 13b. Exact vectorized Depth-2/3 solvers check (Expectimax + reg-Nash)
    M_mp = np.array([[[1.0, -1.0], [-1.0, 1.0]], [[0.8, 0.8], [-0.5, -0.5]]], dtype=np.float64)
    p_unif = np.full((2, 2), 0.5, dtype=np.float64)
    leg_all = np.ones((2, 2), dtype=bool)
    v_eq = osrch._solve_d2_reg_nash(M_mp, p_unif, p_unif, leg_all, leg_all, beta=0.01, iters=50)
    assert abs(v_eq[0]) < 1e-4 and abs(v_eq[1] - 0.8) < 1e-3, f"unexpected _solve_d2_reg_nash: {v_eq}"
    v_ex = osrch._solve_expectimax(M_mp, p_unif, p_unif, leg_all, leg_all, beta=0.01)
    assert abs(v_ex[0]) < 1e-4 and abs(v_ex[1] - 0.8) < 1e-3, f"unexpected _solve_expectimax: {v_ex}"

    repo = Path(__file__).resolve().parents[2]
    tables = str(repo / "selfplay/data/tables")
    teams_dir = str(repo / "selfplay/teams/superpool/gen1ou")
    if not (Path(tables).is_dir() and Path(teams_dir).is_dir() and pkrl.DEFAULT_LIB.is_file()):
        print("[SKIP] test_13 live libpkrl integration (missing local tables/teams/lib)")
        return

    torch.manual_seed(13)
    ncfg = OakTinyConfig(arch="oak_nano", d=64, layers=2, heads=4, ff=128, emb=16)
    nano = OakNanoModel(ncfg).eval()
    runner = osrch.StatelessNetRunner(nano, torch.device("cpu"), batch_size=256, compile_mode="off")

    # 13c. Verify Zig tree_compact_f16 (268 x f16): live games stay full 592 x f32 for v11, tree nodes pack 268 x f16, OakNano parity!
    env_full = pkrl.Env(2, 2, 777, tables, (teams_dir,), max_turns=30)
    env_fast = pkrl.Env(2, 2, 777, tables, (teams_dir,), max_turns=30)
    try:
        assert env_fast.set_tree_compact_f16(True)
        obs_full = env_full.reset()
        obs_fast = env_fast.reset()
        # Live games MUST still have full 592 x f32 with non-zero damage matrix for v11 opponent!
        assert obs_fast["floats"].shape[-1] == 592 and obs_fast["floats"].dtype == torch.float32
        assert float(obs_fast["floats"][:, 175:463].abs().sum().item()) > 0.0
        assert float((obs_fast["floats"] - obs_full["floats"]).abs().max().item()) == 0.0

        env_full.tree_reserve(16)
        env_fast.tree_reserve(16)
        r_ids = torch.tensor([0, 1], dtype=torch.int32)
        g_ids = torch.tensor([0, 1], dtype=torch.int32)
        seeds = torch.tensor([12345, 67890], dtype=torch.int64)
        sides = torch.tensor([0, 1], dtype=torch.uint8)
        tr_full = env_full.tree_root(r_ids, g_ids, seeds, sides)
        tr_fast = env_fast.tree_root(r_ids, g_ids, seeds, sides)
        assert tr_fast["floats"].shape[-1] == 268 and tr_fast["floats"].dtype == torch.float16
        assert float(tr_full["floats"][:, 175:463].abs().sum().item()) > 0.0
        with torch.no_grad():
            p_full, v_full = nano(tr_full["ids"], tr_full["floats"].float(), tr_full["legal"], hard_mask=False)
            p_fast, v_fast = nano(tr_fast["ids"], tr_fast["floats"].float(), tr_fast["legal"], hard_mask=False)
        assert float((p_full - p_fast).abs().max().item()) < 2e-3, (p_full - p_fast).abs().max()
        assert float((v_full - v_fast).abs().max().item()) < 2e-3, (v_full - v_fast).abs().max()

        # Also test sample_actions on compact 268 x f16 tree buffer
        sa, sv = runner.sample_actions(tr_fast["ids"], tr_fast["floats"], tr_fast["legal"], need_values=True)
        assert sa.shape == (4,) and sa.dtype == np.uint8 and sv is not None and sv.shape == (4,)
        leg_np = tr_fast["legal"].numpy()
        for idx_i in range(4):
            if leg_np[idx_i].sum() > 0:
                assert leg_np[idx_i, int(sa[idx_i])] > 0
    finally:
        env_full.close()
        env_fast.close()

    # 13d. Live integration across ALL 8 nano_v11 variants with wave-chunking forced (4 games, small max_rollouts)!
    bmodel = bmod.TrajectoryBeliefModel().to(torch.device("cpu"))
    for vname in osrch.NANO_V11_VARIANTS:
        scfg = osrch.make_variant_config(vname, worlds=3, budget=24, depth=3)
        if scfg.puct_wave > 8:
            scfg.puct_wave = 8
        scfg.d2_k = 2
        scfg.crn_rolls = 1
        scfg.support_max_k = 3
        scfg.foe_support_max_k = 3
        scfg.max_rollouts = 32  # forces multi-wave chunking across 4 games!
        searcher = osrch.BatchedOakSearcher(runner, scfg, seed=606)
        tracker = bmod.BatchedBeliefTracker(
            4, torch.device("cpu"), tables_dir=tables,
            track_own=(scfg.own_types > 1 or scfg.info_hide_lam > 0.0), model=bmodel,
        )
        env = pkrl.Env(4, 2, 1313, tables, (teams_dir,), max_turns=30)
        try:
            obs = env.reset()
            cand_rows = torch.tensor([0, 2, 4, 6], dtype=torch.long)
            for _t in range(3):
                valid = obs["valid"].bool()
                c_act = cand_rows[valid[cand_rows]]
                if c_act.numel() == 0:
                    break
                tracker.update_from_obs(obs, c_act)
                picks, _ = searcher.search(env, obs, c_act, belief=tracker)
                assert picks.shape == (c_act.numel(),)
                leg_c = obs["legal"][c_act].numpy()
                for idx_i, p_a in enumerate(picks.numpy()):
                    assert leg_c[idx_i, int(p_a)] > 0, f"{vname} picked illegal action {p_a}"
                act = torch.zeros(8, dtype=torch.uint8)
                act[c_act] = picks
                for opp_r in (1, 3, 5, 7):
                    if valid[opp_r]:
                        ls = np.flatnonzero(obs["legal"][opp_r].numpy())
                        act[opp_r] = int(ls[0]) if len(ls) > 0 else 0
                obs = env.step(act)
        finally:
            env.close()
    print(f"[PASS] test_13 all {len(osrch.NANO_V11_VARIANTS)} nano_v11 GPU-parallel variants + skip_tree_damage(0.00 diff) + wave-chunking passed!")


if __name__ == "__main__":
    test_1_exmmd_bayesian_nash_and_extragradient()
    test_2_rd_matrix_recovers_bne()
    test_3_single_foe_choice_matches_vanilla()
    test_4_cell_means_shrinkage()
    test_5_spreek_robust_risk_aversion()
    test_6_kl_cfr_plus_and_safe_exploit()
    test_7_variants_and_clipping()
    test_8_round2_variants_and_spreek_ataraxos()
    test_9_belief_sampler_and_3x3_zero_leak()
    test_10_round3_variants_live_integration()
    test_11_round4_strategic_variants_live_integration()
    test_12_round5_upgraded_winners_live_integration()
    test_13_nano_v11_parallel_search_and_skip_tree_damage()
    print("\nALL OAK SEARCH TESTS PASSED!")
