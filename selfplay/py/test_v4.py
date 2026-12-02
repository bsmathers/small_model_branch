"""Tests for the v4 self-play features, model, AIVAT HP/faint luck correction, targets boundary bootstrap,
advantage normalization, cosine LR schedule, R-NaD moving reference, PFSP opponent pool, and end-to-end CPU smoke tests
of distill_v4.py and train_selfplay.py.

    python selfplay/py/test_v4.py
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evaluate as evalmod  # noqa: E402
import luck as luckmod  # noqa: E402
import muon as muonmod  # noqa: E402
import train_selfplay as ts  # noqa: E402
from model import (BOARD_FLOATS, DAMAGE_FLOATS, EVENT_CAP, EXTRA_FLOATS, Config, SelfPlayModel,  # noqa: E402
                   katago_step_loss, katago_targets)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TABLES = str(ROOT / "selfplay" / "data" / "tables")
TEAMS = (str(ROOT / "duel" / "teamset"), str(ROOT / "selfplay" / "data" / "teams" / "hl_05_26" / "gen1ou"))
V1_MODEL = str(ROOT / "selfplay" / "models" / "selfplay_v1.pt")


def test_extra_features_and_model():
    torch.manual_seed(0)
    dev = torch.device("cpu")
    base = evalmod.load_selfplay(V1_MODEL, dev)
    envs = ts.make_envs(64, 4, 11, TABLES, TEAMS, lanes=1)
    try:
        assert envs[0].FLOATS == BOARD_FLOATS + DAMAGE_FLOATS + EXTRA_FLOATS, envs[0].FLOATS
        col = ts.Collector(envs, dev, base.cfg.d, 40, cfg=base.cfg)
        b = col.run(base, False, torch.Generator().manual_seed(0))
    finally:
        for e in envs:
            e.close()

    T, R = b["valid"].shape
    v = b["valid"]
    ids = b["ids"].long()
    fl = b["floats"].float()
    ex = fl[..., BOARD_FLOATS + DAMAGE_FLOATS:]
    assert ex.shape[-1] == EXTRA_FLOATS
    own_ex = ex[..., 0:12].view(T, R, 6, 2)
    opp_ex = ex[..., 12:48].view(T, R, 6, 6)
    fld_ex = ex[..., 48:63]

    # Opponent revealed PP must be 0 wherever the opponent move slot is unrevealed (id == 0), and in [0, 1] everywhere
    opp_mv = ids[..., 48:72].view(T, R, 6, 4)
    opp_pp = opp_ex[..., 0:4]
    assert float(opp_pp[v].min()) >= 0.0 and float(opp_pp[v].max()) <= 1.0
    unrev_mask = v[..., None, None] & (opp_mv == 0)
    assert float(opp_pp[unrev_mask].abs().max()) == 0.0, "PP leaked for unrevealed opponent move"
    rev_mask = v[..., None, None] & (opp_mv > 0)
    assert bool(rev_mask.any()), "expected revealed opponent moves"
    assert float(opp_pp[rev_mask].max()) > 0.5 and float(opp_pp[rev_mask].min()) < 1.0, "expected used opponent PP < 1"
    # Durations in [0, 1], effective speeds positive on active turns, clause/turn/speed-order/unseen flags in [0, 1]
    assert float(own_ex[v].min()) >= 0.0 and float(own_ex[v].max()) <= 1.0
    assert float(fld_ex[v][..., :6].min()) >= 0.0 and float(fld_ex[v][..., :6].max()) <= 1.0
    assert float(fld_ex[v][..., 6:8].min()) >= 0.0 and float(fld_ex[v][..., 6:8].mean()) > 0.1
    assert float(fld_ex[v][..., 8:15].min()) >= 0.0 and float(fld_ex[v][..., 8:15].max()) <= 1.0
    # Turn fraction (idx 12), own_faster (idx 13), and opp_unseen_frac (idx 14) should take meaningful non-trivial values
    assert float(fld_ex[v][..., 12].max()) > 0.05 and float(fld_ex[v][..., 13].mean()) > 0.2 and float(fld_ex[v][..., 14].max()) > 0.5

    # v1 checkpoint upgraded with extra_features=True: exact output equivalence + non-zero gradients
    m_up = SelfPlayModel(Config(**{**base.cfg.__dict__, "extra_features": True}))
    missing, unexpected = m_up.load_state_dict(base.state_dict(), strict=False)
    assert not unexpected and sorted({k.split(".")[0] for k in missing}) == ["extra_field_in", "extra_opp_in", "extra_own_in"], missing
    t0 = 10
    rows = v[t0]
    args = (ids[t0][rows], fl[t0][rows], b["events"][t0][rows], b["n_events"][t0][rows], b["legal"][t0][rows], b["h"][t0][rows].float())
    with torch.no_grad():
        o1, o2 = base.step(*args), m_up.step(*args)
    assert all(torch.allclose(a.nan_to_num(), c.nan_to_num(), atol=1e-6) for a, c in zip(o1, o2))
    out = m_up.step(*args)
    (out[0].nan_to_num(0.0).sum() + out[1].sum()).backward()
    gn = sum(float(getattr(m_up, n).weight.grad.abs().sum()) for n in ("extra_own_in", "extra_opp_in", "extra_field_in"))
    assert gn > 0

    # Fresh full v4 model (emb=32, damage_matrix, extra_features, gated_memory, new_value_head)
    v4_cfg = Config(d=128, layers=2, ff=256, emb=32, damage_matrix=True, extra_features=True,
                    gated_memory=True, new_value_head=True, value_layers=2, belief_heads=True)
    m4 = SelfPlayModel(v4_cfg)
    m4.reset_v4_inputs()
    h0 = torch.randn(int(rows.sum()), v4_cfg.d)
    o4 = m4.step(ids[t0][rows], fl[t0][rows], b["events"][t0][rows], b["n_events"][t0][rows], b["legal"][t0][rows], h0, features=True)
    assert o4[0].shape[-1] == 9 and o4[1].shape[-1] == 3 and o4[2].shape[-1] == v4_cfg.d and o4[3].shape[1] == 16
    (o4[0].nan_to_num(0.0).sum() + o4[1].sum() + o4[2].sum()).backward()
    for name in ("dmg_own_in", "dmg_opp_in", "extra_own_in", "extra_opp_in", "extra_field_in", "mem_gate"):
        assert float(getattr(m4, name).weight.grad.abs().sum()) > 0, f"zero grad on {name}"
    print("1. extra features + v4 model + backward compat: ok")


def test_luck_hp_unbiased():
    torch.manual_seed(1)
    dev = torch.device("cpu")
    base = evalmod.load_selfplay(V1_MODEL, dev)
    v2 = ts.V2Options(luck_k=4, luck_hp=True, seed=7)
    envs = ts.make_envs(128, 4, 21, TABLES, TEAMS, lanes=1)
    try:
        col = ts.Collector(envs, dev, base.cfg.d, 50, v2=v2, cfg=base.cfg)
        b = col.run(base, False, torch.Generator().manual_seed(1))
    finally:
        for e in envs:
            e.close()
    assert b["luck_xbar"].shape[-1] == luckmod.N_OUT_HP == 14
    feat = luckmod.value_features(base, b, False)
    D = luckmod.decisions(b, feat, EVENT_CAP, include_hp=True)
    assert D["x"].shape[-1] == 14 and D["xbar"].shape[-1] == 14 and D["t"].numel() > 1000
    diff = (D["x"] - D["xbar"]).float()
    se = diff.std(0).clamp_min(1e-6) / (len(diff) ** 0.5)
    z = (diff.mean(0).abs() / se)
    assert float(z.max()) < 4.5, f"luck-hp residual biased: max z={float(z.max()):.2f}, z={z.tolist()}"
    # Ensure the HP/faint residual actually has non-trivial variance (it's measuring real damage/KO dice!)
    assert float(diff[:, -4:].std(0).max()) > 0.01, "expected non-zero HP/faint residual variance"
    corr = luckmod.LuckCorrector(base.cfg.d, base.cfg.n_moves, dev, warmup=1, seed=0, n_out=luckmod.N_OUT_HP)
    delta1, _ = ts.targets(b, col.boot, 0.0, 0.8)
    corr.fit(delta1, D)
    _, st = corr.correct(delta1, D)
    assert "ratio" in st and st["n"] == int(D["t"].numel())
    print(f"2. luck-hp 14-dim unbiased (n={len(diff):,}, max |z|={float(z.max()):.2f}, ratio={st['ratio']:.3f}): ok")


def test_ko_wait_state_bootstrap():
    T, R = 3, 2
    b = {
        "valid": torch.tensor([[1, 1], [1, 1], [1, 1]], dtype=torch.bool),
        "probs": torch.tensor([[0.5, 0.5, 0.0]]).repeat(T, R, 1),
        "ended": torch.tensor([[0], [0], [0]], dtype=torch.bool),
        "outcome": torch.tensor([[0], [0], [0]], dtype=torch.int8),
    }
    # Step T-1: P1 KOs P2. At bootstrap T, P1 is waiting (valid=False) while P2 must switch (valid=True, first=False)
    # with P2's value head saying [0.2 win, 0.8 loss, 0.0 tie] -> P1 should get [0.8, 0.2, 0.0] and adv = +0.6!
    boot = {
        "valid": torch.tensor([False, True]),
        "first": torch.tensor([False, False]),
        "probs": torch.tensor([[0.5, 0.5, 0.0], [0.2, 0.8, 0.0]]),
    }
    adv, tgt = ts.targets(b, boot, 0.5, 0.8)
    assert torch.allclose(adv[2], torch.tensor([0.6, -0.6])), adv[2]
    assert torch.allclose(tgt[2, 0], torch.tensor([0.8, 0.2, 0.0])), tgt[2, 0]
    assert torch.allclose(tgt[2, 1], torch.tensor([0.2, 0.8, 0.0])), tgt[2, 1]
    # If the game instead ended on T-1 (next step is a fresh game: first=True), terminal outcome wins cleanly
    b["ended"][2, 0] = True
    b["outcome"][2, 0] = 1
    boot["first"] = torch.tensor([True, True])
    adv2, tgt2 = ts.targets(b, boot, 0.5, 0.8)
    assert torch.allclose(adv2[2], torch.tensor([1.0, -1.0])), adv2[2]
    print("3. KO wait-state boundary bootstrap: ok")


def test_adv_norm_and_cosine_lr():
    torch.manual_seed(2)
    raw = torch.cat([torch.randn(10000) * 0.15, torch.tensor([5.0, -5.0, 4.0, -4.0])])
    elig = torch.ones_like(raw, dtype=torch.bool)
    for fq in (0.0, 0.25, 0.5):
        a, keep, thr, _, _ = ts.cap_and_filter(raw, elig, cap_quantile=0.95, filter_quantile=fq, filter_min=0.01,
                                               adv_norm=True, adv_z_clip=4.0, adv_target_rms=0.10)
        rms = float((a[keep] ** 2).mean().sqrt())
        assert abs(rms - 0.10) < 1e-4, f"fq={fq}: RMS={rms}"
        if fq == 0.0:
            assert int(keep.sum()) == int(elig.sum()) and thr == 0.0

    # Cosine LR schedule
    lr1, _ = ts.lr_schedule(0.0, 24576, schedule="cosine", lr_max=5e-5, lr_min=3e-6, lr_warmup_iters=50, lr_total_decisions=30e9, iteration=1)
    lr50, _ = ts.lr_schedule(0.0, 24576, schedule="cosine", lr_max=5e-5, lr_min=3e-6, lr_warmup_iters=50, lr_total_decisions=30e9, iteration=50)
    lr_mid, _ = ts.lr_schedule(15e9, 24576, schedule="cosine", lr_max=5e-5, lr_min=3e-6, lr_warmup_iters=50, lr_total_decisions=30e9, iteration=100)
    lr_end, _ = ts.lr_schedule(30e9, 24576, schedule="cosine", lr_max=5e-5, lr_min=3e-6, lr_warmup_iters=50, lr_total_decisions=30e9, iteration=100)
    assert lr1 < lr50 and abs(lr50 - 5e-5) < 1e-9
    assert abs(lr_mid - 0.5 * (5e-5 + 3e-6)) < 1e-9
    assert abs(lr_end - 3e-6) < 1e-9
    print("4. adv_norm scale invariance across filter_quantile + cosine LR schedule: ok")


def test_ref_kl_and_opponent_pool():
    torch.manual_seed(3)
    dev = torch.device("cpu")
    cfg = Config(d=64, layers=1, ff=128, emb=16, extra_features=True, gated_memory=True)
    m = SelfPlayModel(cfg).to(dev)
    m.reset_v4_inputs()
    ref = SelfPlayModel(cfg).to(dev)
    ref.load_state_dict(m.state_dict())
    ref.eval().requires_grad_(False)
    v2 = ts.V2Options(ref_kl=0.05)
    envs = ts.make_envs(16, 2, 31, TABLES, TEAMS, lanes=1)
    try:
        col = ts.Collector(envs, dev, cfg.d, 12, v2=v2, cfg=cfg)
        col.set_ref(ref)
        b = col.run(m, False, torch.Generator().manual_seed(3))
    finally:
        for e in envs:
            e.close()
    chunks = ts.make_chunks_gpu(b["valid"], b["first"], 8)
    adv, tgt = ts.targets(b, col.boot, 0.5, 0.8)
    keep = b["valid"] & ~b["forced"]
    args = type("A", (), {"clip": 0.2, "kl_behavior": 0.1, "value_weight": 1.0, "value_all": True})()
    loss0, st0, _ = ts.chunk_loss(m, b, chunks[:8], adv, tgt, keep, args, 0.01, False, v2=v2)
    assert "ref_kl" in st0 and float(st0["ref_kl"]) < 1e-3, st0
    # Perturb model weights: ref_kl should become strictly positive and differentiable
    with torch.no_grad():
        m.query.weight.add_(torch.randn_like(m.query.weight) * 0.5)
    loss1, st1, _ = ts.chunk_loss(m, b, chunks[:8], adv, tgt, keep, args, 0.01, False, v2=v2)
    assert float(st1["ref_kl"]) > 1e-3, st1
    loss1.backward()
    assert m.query.weight.grad is not None and float(m.query.weight.grad.abs().sum()) > 0

    # PFSP OpponentPool
    with tempfile.TemporaryDirectory() as td:
        pool = ts.OpponentPool(Path(td), max_size=3, seed=0)
        for it in (0, 100, 200, 300):
            pool.add(it, m)
        assert len(pool.entries) == 3 and pool.entries[0]["iter"] == 0 and pool.entries[-1]["iter"] == 300
        pool.entries[0]["wr"] = 0.95
        pool.entries[1]["wr"] = 0.10
        pool.entries[2]["wr"] = 0.95
        counts = [0, 0, 0]
        tgt_m = SelfPlayModel(cfg).to(dev)
        for _ in range(200):
            pool.sample(tgt_m)
            counts[pool.active_idx] += 1
        assert counts[1] > counts[0] * 5 and counts[1] > counts[2] * 5, counts
        pool.active_idx = 1
        pool.update(10, 8.0)
        assert pool.entries[1]["games"] == 10 and abs(pool.entries[1]["wr"] - 0.8) < 1e-6
        saved = pool.state_dict()
        pool2 = ts.OpponentPool(Path(td), max_size=3, seed=0)
        pool2.load_state_dict(saved)
        assert len(pool2.entries) == 3 and pool2.entries[1]["games"] == 10
    print("5. R-NaD ref_kl + PFSP OpponentPool: ok")


def test_muon_optimizer():
    torch.manual_seed(4)
    cfg = Config(d=64, layers=2, ff=128, emb=32, damage_matrix=True, extra_features=True,
                 gated_memory=True, new_value_head=True, value_layers=2, belief_heads=True, katago_heads=True)
    m = SelfPlayModel(cfg)
    m.reset_v4_inputs()
    # Check Newton-Schulz (Keller Jordan quintic NS5) preserves singular vectors (U^T X V is diagonal) and maps sv -> [0.65, 1.35]
    G = torch.randn(192, 64)
    U, _, Vt = torch.linalg.svd(G, full_matrices=False)
    X = muonmod.zeropower_via_newtonschulz5(G, steps=5)
    sv = torch.linalg.svdvals(X)
    assert float(sv.min()) > 0.65 and float(sv.max()) < 1.35, f"NS5 singular values out of band: [{float(sv.min()):.3f}, {float(sv.max()):.3f}]"
    D = U.T @ X @ Vt.T
    off_diag = float((D - torch.diag(D.diag())).abs().max())
    assert off_diag < 1e-4, f"NS5 singular-vector off-diagonal error too large: {off_diag}"

    # Check exact parameter split: embeddings/1D/output heads -> AdamW; hidden 2D -> Muon; qkv -> split_qkv
    groups = muonmod.split_muon_param_groups(m, lr=3e-4, weight_decay=1e-4, muon_lr_ratio=1.5)
    muon_ids = {id(p) for g in groups if g["use_muon"] for p in g["params"]}
    qkv_ids = {id(p) for g in groups if g.get("split_qkv") for p in g["params"]}
    all_ids = {id(p) for g in groups for p in g["params"]}
    assert all_ids == {id(p) for p in m.parameters() if p.requires_grad}
    assert id(m.blocks[0].qkv.weight) in qkv_ids
    assert id(m.blocks[0].ff1.weight) in muon_ids
    assert id(m.species.weight) not in muon_ids
    assert id(m.query.weight) not in muon_ids
    assert id(m.switch_key.weight) not in muon_ids
    assert id(m.value_head[-1].weight) not in muon_ids
    assert id(m.katago_own[1].weight) not in muon_ids

    opt = muonmod.MuonAdamW(groups)
    muonmod.set_optimizer_lr(opt, 1e-3)
    assert any(g["use_muon"] and abs(g["lr"] - 1.5e-3) < 1e-12 for g in opt.param_groups)
    assert any((not g["use_muon"]) and abs(g["lr"] - 1e-3) < 1e-12 for g in opt.param_groups)

    # Synthetic gradient steps + state_dict round-trip
    w0 = m.blocks[0].ff1.weight.detach().clone()
    for _ in range(3):
        opt.zero_grad(set_to_none=True)
        loss = sum((p.float() ** 2).mean() for p in m.parameters())
        loss.backward()
        opt.step()
    assert not torch.allclose(w0, m.blocks[0].ff1.weight)
    assert all(bool(torch.isfinite(p).all()) for p in m.parameters())
    sd = opt.state_dict()
    opt2 = muonmod.MuonAdamW(muonmod.split_muon_param_groups(m, lr=1e-3, weight_decay=1e-4, muon_lr_ratio=1.5))
    opt2.load_state_dict(sd)
    print(f"6. MuonAdamW hybrid optimizer (NS5 sv=[{float(sv.min()):.2f},{float(sv.max()):.2f}], off_diag={off_diag:.4f}, muon={len(muon_ids)} tensors): ok")


def test_katago_targets_and_loss():
    torch.manual_seed(5)
    # 1 game (R=2 rows: P1=0, P2=1), T=4 steps:
    # t=0,1: Game 1; P1 has species [10, 20, 30, 0, 0, 0], switches 10<->20 between t=0 and t=1!
    # P1 wins at t=1 (ended[1,0]=True, outcome[1,0]=+1) with HP [0.5, 0.8, 0.0, 0, 0, 0] for species [20, 10, 30].
    # t=2,3: Game 2 starts (first=True at t=2), never finishes -> kt_ok MUST be False!
    T, R = 4, 2
    ids = torch.zeros(T, R, 78, dtype=torch.int16)
    floats = torch.zeros(T, R, BOARD_FLOATS + DAMAGE_FLOATS + EXTRA_FLOATS, dtype=torch.float32)
    valid = torch.ones(T, R, dtype=torch.bool)
    first = torch.zeros(T, R, dtype=torch.bool)
    first[0] = True
    first[2] = True
    ended = torch.zeros(T, 1, dtype=torch.bool)
    outcome = torch.zeros(T, 1, dtype=torch.int8)
    ended[1, 0] = True
    outcome[1, 0] = 1  # P1 wins

    # t=0: P1 active=10, bench=[20,30]; P2 active=40, bench=[50]; P2 has revealed P1's species 10 & 20
    ids[0, 0, 0:3] = torch.tensor([10, 20, 30])
    ids[0, 1, 0:2] = torch.tensor([40, 50])
    ids[0, 1, 36:38] = torch.tensor([10, 20])
    ids[0, 0, 36:37] = torch.tensor([40])
    floats[0, 0, [0, 10, 20]] = torch.tensor([1.0, 1.0, 0.4])
    floats[0, 1, [0, 10]] = torch.tensor([1.0, 0.5])

    # t=1 (final turn of game 1): P1 switched -> active=20 (hp 0.5), bench=10 (hp 0.8), 30 (fainted 0.0)
    ids[1, 0, 0:3] = torch.tensor([20, 10, 30])
    ids[1, 1, 0:2] = torch.tensor([40, 50])
    ids[1, 1, 36:38] = torch.tensor([10, 20])
    ids[1, 0, 36:37] = torch.tensor([40])
    floats[1, 0, [0, 10, 20]] = torch.tensor([0.5, 0.8, 0.0])
    floats[1, 1, [0, 10]] = torch.tensor([0.2, 0.0])

    # t=2,3: Game 2 (unfinished)
    ids[2:, 0, 0] = 60
    ids[2:, 1, 0] = 70
    floats[2:, :, 0] = 1.0

    kt = katago_targets(ids, floats, valid, first, ended, outcome)
    assert bool(kt["kt_ok"][:2].all()) and not bool(kt["kt_ok"][2:].any())
    # At t=0, P1 slot 0 is species 10 (end hp 0.8, alive 1), slot 1 is species 20 (end hp 0.5, alive 1), slot 2 is 30 (0, 0)
    assert torch.allclose(kt["kt_own"][0, 0, 0].float(), torch.tensor([1.0, 0.8]), atol=1e-3)
    assert torch.allclose(kt["kt_own"][0, 0, 1].float(), torch.tensor([1.0, 0.5]), atol=1e-3)
    assert torch.allclose(kt["kt_own"][0, 0, 2].float(), torch.tensor([0.0, 0.0]), atol=1e-3)
    # P2 lost: all of P2's own slots have end (0, 0), and P2's revealed opp slots [10, 20] match P1's end state [(1,0.8), (1,0.5)]!
    assert torch.allclose(kt["kt_own"][0, 1, 0:2].float(), torch.zeros(2, 2), atol=1e-3)
    assert torch.allclose(kt["kt_opp"][0, 1, 0].float(), torch.tensor([1.0, 0.8]), atol=1e-3)
    assert torch.allclose(kt["kt_opp"][0, 1, 1].float(), torch.tensor([1.0, 0.5]), atol=1e-3)
    # Margin anti-symmetry: P1 won with sum HP = 1.3 and 2 alive -> (+1.3/6, +2/6); P2 -> (-1.3/6, -2/6)
    expected_m = torch.tensor([1.3 / 6.0, 2.0 / 6.0])
    assert torch.allclose(kt["kt_margin"][0, 0].float(), expected_m, atol=2e-3)
    assert torch.allclose(kt["kt_margin"][0, 1].float(), -expected_m, atol=2e-3)

    # Differentiability through katago_step_loss + SelfPlayModel
    cfg = Config(d=64, layers=1, ff=128, emb=16, extra_features=True, katago_heads=True)
    m = SelfPlayModel(cfg)
    feat = torch.randn(R, 16, cfg.d, requires_grad=True)
    lsum, cnt = katago_step_loss(m, feat, {k: v[0] for k, v in kt.items()})
    assert float(cnt) == 2.0 and float(lsum) > 0.0
    (lsum / cnt).backward()
    assert feat.grad is not None and float(feat.grad.abs().sum()) > 0
    for nm in ("katago_own", "katago_opp", "katago_margin"):
        assert float(getattr(m, nm)[1].weight.grad.abs().sum()) > 0
    print("7. KataGo end-state targets (species switch matching, margin anti-symmetry, loss/grad): ok")


def test_end_to_end_cli_smoke():
    py = sys.executable
    with tempfile.TemporaryDirectory() as td:
        d_pre = os.path.join(td, "distill_pre")
        d_out = os.path.join(td, "distill")
        r_out = os.path.join(td, "rl")
        # 1a) Warm-start source checkpoint WITHOUT katago_heads
        cmd_pre = [
            py, str(HERE / "distill_v4.py"), d_pre,
            "--teacher", V1_MODEL,
            "--width", "64", "--layers", "1", "--ff", "128", "--emb", "32", "--value-layers", "1",
            "--optimizer", "adamw", "--katago-weight", "0.0",
            "--games", "16", "--turns", "8", "--chunk", "8", "--batch-chunks", "16",
            "--threads", "2", "--lanes", "1", "--iterations", "1",
            "--belief-weight", "0.1", "--dagger-start", "2", "--dagger-prob", "0.5",
            "--eval-every", "0", "--device", "cpu",
            "--tables", TABLES, "--teams-a", TEAMS[0], "--teams-b", TEAMS[1],
        ]
        subprocess.run(cmd_pre, check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        pre_best = os.path.join(d_pre, "best.pt")

        # 1b) distill_v4.py with Muon + KataGo + --init-student warm-start (2 iters on CPU)
        cmd_d = [
            py, str(HERE / "distill_v4.py"), d_out,
            "--teacher", V1_MODEL, "--init-student", pre_best,
            "--width", "64", "--layers", "1", "--ff", "128", "--emb", "32", "--value-layers", "1",
            "--optimizer", "muon", "--muon-lr-ratio", "1.5", "--katago-weight", "0.15",
            "--games", "16", "--turns", "16", "--chunk", "8", "--batch-chunks", "16",
            "--threads", "2", "--lanes", "1", "--iterations", "2",
            "--belief-weight", "0.1", "--dagger-start", "1", "--dagger-prob", "0.5",
            "--eval-every", "0", "--device", "cpu",
            "--tables", TABLES, "--teams-a", TEAMS[0], "--teams-b", TEAMS[1],
        ]
        subprocess.run(cmd_d, check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        best_pt = os.path.join(d_out, "best.pt")
        assert os.path.exists(best_pt) and os.path.exists(os.path.join(d_out, "latest.pt"))
        loaded = evalmod.load_selfplay(best_pt, torch.device("cpu"))
        assert (loaded.cfg.extra_features and loaded.cfg.gated_memory and loaded.cfg.damage_matrix
                and loaded.cfg.katago_heads and loaded.cfg.emb == 32)

        # 2) train_selfplay.py initialized from distill best.pt with ALL v4 + KataGo + trunk-scale + KL early-stop flags
        cmd_r = [
            py, str(HERE / "train_selfplay.py"), r_out,
            "--init", best_pt,
            "--games", "16", "--turns", "16", "--chunk", "8", "--batch-chunks", "16",
            "--threads", "2", "--lanes", "1", "--compile", "off", "--device", "cpu",
            "--optimizer", "adamw",
            "--value-warmup", "0", "--value-all", "--value-weight", "2.0", "--value-trunk-scale", "0.25",
            "--belief-weight", "0.05", "--katago-weight", "0.12",
            "--luck", "--luck-hp", "--luck-k", "2", "--luck-warmup", "1",
            "--adv-cap-quantile", "0.95", "--adv-norm", "--adv-z-clip", "4.0", "--adv-target-rms", "0.15", "--filter-quantile", "0.25",
            "--lr-schedule", "cosine", "--lr-max", "5e-5", "--lr-min", "3e-6", "--lr-warmup-iters", "2", "--lr-total-decisions", "1e6",
            "--lr-mult-max", "2.0", "--kl-early-stop", "2.0",
            "--weight-decay", "1e-4",
            "--ref-kl", "0.02", "--ref-every", "1",
            "--pool-frac", "0.25", "--pool-size", "4", "--pool-every", "1",
            "--target-entropy", "0.38", "--ema-extra", "0.9995",
            "--eval-opponent", "none", "--eval-minutes", "0",
            "--tables", TABLES, "--teams-a", TEAMS[0], "--teams-b", TEAMS[1],
            "--iterations", "2",
        ]
        subprocess.run(cmd_r, check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        ck2 = torch.load(os.path.join(r_out, "latest.pt"), map_location="cpu", weights_only=False)
        assert ck2["state"]["iteration"] == 2 and "ref" in ck2 and "pool" in ck2 and "luck" in ck2
        # Resume to iter 3 switching optimizer adamw -> muon cleanly!
        cmd_r_muon = [("--optimizer" if x == "--optimizer" else ("muon" if i > 0 and cmd_r[i - 1] == "--optimizer" else x))
                      for i, x in enumerate(cmd_r)]
        cmd_r_muon[-1] = "3"
        subprocess.run(cmd_r_muon, check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        ck3 = torch.load(os.path.join(r_out, "latest.pt"), map_location="cpu", weights_only=False)
        assert ck3["state"]["iteration"] == 3 and len(ck3["pool"]) >= 3
    print("8. end-to-end CLI smoke test (warm-start Muon+KataGo distill + v4 RL + AdamW->Muon resume): ok")


def main():
    test_extra_features_and_model()
    test_luck_hp_unbiased()
    test_ko_wait_state_bootstrap()
    test_adv_norm_and_cosine_lr()
    test_ref_kl_and_opponent_pool()
    test_muon_optimizer()
    test_katago_targets_and_loss()
    test_end_to_end_cli_smoke()
    print("ALL v4 tests passed")


if __name__ == "__main__":
    main()
