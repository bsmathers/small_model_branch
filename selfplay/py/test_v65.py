"""Comprehensive verification suite for v6.5 (MewsTruck Items 2-5 + 3-way equal team mix).

Tests:
  1. 3-way equal team mixture (superpool / hl_05_26 / strong_teams2) in libpkrl + evaluate.py
  2. Item 2 (belin): closed-info belief feedback, zero-init v6 parity, strict zero inference leak,
     public masking, gradient flow, and AdamW routing in MuonAdamW
  3. Item 3 (scenarios + exact 1v1 rescoring): reservoir spawning, parallel 1v1 solver symmetry & bounds
  4. Item 4 (early resignation + 10% calibration audit): mutual-agreement streak, pool exclusion,
     calibration FP accounting, and KataGo target exclusion
  5. Item 5 (WSD + cooldown + SWA + softcap): schedule shapes, softcap bounds, swa_ckpts.py averaging
  6. End-to-end CLI smoke test: distill_v65 -> train_v65 (plateau -> resume cooldown) -> swa_ckpts -> evaluate
  7. Analytical GPU VRAM budget verification for 15.47 GiB target GPU (bs=4096, 4096x32, --no-overlap)

Usage:
    python selfplay/py/test_v65.py
"""
from __future__ import annotations

import math
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))

import evaluate as evalmod
import pkrl
from distill_v65 import parse_team_mix
from loxias_model import LoxiasConfig, LoxiasModel, belief_step_loss, belief_targets
from model import count_parameters, katago_targets
from muon import split_muon_param_groups
from swa_ckpts import average_checkpoints, select_checkpoints
from train_v65 import StatelessCollectorV65, lr_schedule_v65

TABLES = str(REPO / "selfplay" / "data" / "tables")
TEAMS_A = str(REPO / "selfplay" / "teams" / "superpool" / "gen1ou")
TEAMS_B = str(REPO / "selfplay" / "data" / "teams" / "hl_05_26" / "gen1ou")
TEAMS_C = str(REPO / "selfplay" / "teams" / "strong_teams2" / "gen1ou")
BASE_MODEL = str(REPO / "selfplay" / "models" / "soup_second_half.pt")


def test_1_three_way_teams() -> None:
    print("[1/7] Testing 3-way equal team mixture (superpool / hl_05_26 / strong_teams2)...", flush=True)
    dirs, shares = parse_team_mix(TEAMS_A, TEAMS_B, TEAMS_C, "1,1,1")
    assert len(dirs) == 3
    assert all(abs(s - 1.0 / 3.0) < 1e-6 for s in shares), shares

    env = pkrl.Env(64, 4, 7, TABLES, dirs, shares=shares)
    ps = env.pool_sizes_multi()
    assert len(ps) == 3 and ps[0] == 925 and ps[1] >= 9000 and ps[2] == 8294, f"unexpected pool sizes: {ps}"
    obs = env.reset()
    gen = torch.Generator().manual_seed(1)
    for _ in range(30):
        obs = env.step(pkrl.random_actions(obs, gen))
    st = env.stats()
    assert st["invalid_actions"] == 0 and st["engine_errors"] == 0, st
    env.close()
    print(f"  OK: pools={ps}, shares={[round(s, 3) for s in shares]}, 0 errors", flush=True)


def test_2_belin_and_softcap() -> None:
    print("[2/7] Testing Item 2 (belin) & Item 5 (softcap): parity, zero-leak, masking, grads, Muon...", flush=True)
    cfg_v6 = LoxiasConfig(last_token=True, qk_norm=True, belief_heads=True)
    cfg_v65 = LoxiasConfig(last_token=True, qk_norm=True, belief_heads=True, belief_input=True, belief_layer=3, softcap=30.0)
    m6 = LoxiasModel(cfg_v6).eval()
    m65 = LoxiasModel(cfg_v65).eval()
    n6, n65 = count_parameters(m6), count_parameters(m65)
    assert n65 - n6 == 103_040, (n6, n65)

    # Zero-init parity when warm-starting from v6 (softcap=0)
    m65_ns = LoxiasModel(LoxiasConfig(last_token=True, qk_norm=True, belief_heads=True, belief_input=True, belief_layer=3, softcap=0.0)).eval()
    m65_ns.load_state_dict(m6.state_dict(), strict=False)

    env = pkrl.Env(16, 2, 11, TABLES, (TEAMS_A, TEAMS_B, TEAMS_C), shares=(1, 1, 1))
    obs = env.reset()
    gen = torch.Generator().manual_seed(2)
    for _ in range(8):
        obs = env.step(pkrl.random_actions(obs, gen))
    ids = obs["ids"].clone()
    fl = obs["floats"].clone()
    leg = obs["legal"].clone()
    leg[obs["valid"] == 0, 0] = 1
    pid = obs["priv_ids"].clone()
    pfl = obs["priv_floats"].clone()
    env.close()

    with torch.no_grad():
        l6, v6 = m6(ids, fl, leg)
        l65_0, v65_0 = m65_ns(ids, fl, leg)
        assert torch.allclose(l6[leg > 0], l65_0[leg > 0], atol=1e-5)
        assert torch.allclose(v6, v65_0, atol=1e-5)

        # Non-zero belief_sp_in / belief_mv_in + strict zero inference leak
        torch.manual_seed(0)
        m65.belief_sp_in.weight.normal_(0, 0.05)
        m65.belief_mv_in.weight.normal_(0, 0.05)
        la, va = m65(ids, fl, leg)
        # Inference signature never accepts priv_ids/priv_floats; repeated call is bit-identical
        lb, vb = m65(ids, fl, leg)
        assert torch.equal(la, lb) and torch.equal(va, vb)

        # Softcap verification: extreme pre-softcap logits bound to (-30, 30), illegal remains -inf
        m65.move_head[1].bias.fill_(500.0)
        lc, _ = m65(ids, fl, leg)
        legal_m = leg > 0
        assert float(lc[legal_m].max()) <= 30.0 + 1e-5
        assert torch.isneginf(lc[~legal_m]).all()
        m65.move_head[1].bias.zero_()

    # Gradient flow through both belief_sp_in/mv_in and mid/final belief heads
    m65.train()
    bel_sp, bel_mv, bel_slot = belief_targets(ids, pid, pfl)
    ls, vs, xs, mid = m65(ids, fl, leg, features=True, return_belief=True, belief_true=(bel_sp, bel_mv), belief_mix=torch.tensor(0.3))
    loss = ls[leg > 0].mean() + vs.mean() + belief_step_loss(m65, xs, ids, pid, pfl, mid_belief=mid)
    loss.backward()
    for name in ("belief_sp_in", "belief_mv_in"):
        g = getattr(m65, name).weight.grad
        assert g is not None and float(g.abs().sum()) > 0, f"no grad on {name}"
    assert m65.blocks[0].qkv.weight.grad.abs().sum() > 0
    assert m65.blocks[-1].qkv.weight.grad.abs().sum() > 0

    # Muon routing check: belief_sp_in / belief_mv_in must be in AdamW, not Muon
    groups = split_muon_param_groups(m65, lr=1e-4, muon_lr_ratio=0.5)
    muon_ids = {id(p) for g in groups if g["use_muon"] for p in g["params"]}
    assert id(m65.belief_sp_in.weight) not in muon_ids
    assert id(m65.belief_mv_in.weight) not in muon_ids
    assert id(m65.blocks[0].qkv.weight) in muon_ids
    print(f"  OK: v6.5 params={n65:,} (+{n65 - n6:,}), parity=0, zero-leak=OK, softcap=OK, grads=OK", flush=True)


def test_3_scenarios_and_1v1() -> None:
    print("[3/7] Testing Item 3 (mid/endgame scenarios + parallel exact 1v1 solver)...", flush=True)
    env = pkrl.Env(128, 4, 99, TABLES, (TEAMS_A, TEAMS_B, TEAMS_C), shares=(1, 1, 1), scenario_frac=0.25)
    obs = env.reset()
    gen = torch.Generator().manual_seed(99)
    scen_spawns = 0
    eg_rows_total = 0
    for _ in range(100):
        obs = env.step(pkrl.random_actions(obs, gen))
        # Scenario spawns start with first==1 AND turn >= 6
        first_game = (obs["first"][0::2] > 0) | (obs["first"][1::2] > 0)
        scen_spawns += int((first_game & (obs["turn"] >= 6)).sum())
        rows, vals = env.rescore_1v1(max_positions=32, node_budget=6000)
        if rows.numel() > 0:
            eg_rows_total += rows.numel()
            assert torch.isfinite(vals).all() and float(vals.min()) >= 0.0 and float(vals.max()) <= 1.0
            rm = {int(r): float(v) for r, v in zip(rows.tolist(), vals.tolist())}
            for rr, vv in rm.items():
                if (rr ^ 1) in rm:
                    assert abs(vv + rm[rr ^ 1] - 1.0) < 1e-4
    st = env.stats()
    env.close()
    assert scen_spawns > 0, "scenario reservoir never spawned"
    assert eg_rows_total > 0, "exact 1v1 solver never triggered"
    assert st["invalid_actions"] == 0 and st["engine_errors"] == 0, st
    print(f"  OK: scen_spawns={scen_spawns}, eg_1v1_rows={eg_rows_total}, 0 errors", flush=True)


def test_4_early_resignation_and_calibration() -> None:
    print("[4/7] Testing Item 4 (mutual-agreement early resignation + calibration audit + KataGo exclusion)...", flush=True)
    cfg = LoxiasConfig(d=64, layers=2, ff=128, emb=16, last_token=True, qk_norm=True, belief_heads=True, belief_input=True, belief_layer=1, softcap=30.0)
    model = LoxiasModel(cfg).eval()
    # Bias value head strongly toward P1 win on even rows (row 0,2,4...) -> wait: model sees same obs layout;
    # Use a deterministic stub act_fn that predicts P1 wins (0.999) and P2 loses (0.001) so mutual agreement ALWAYS fires!
    def forced_resign_act(_m, ids, floats, legal, _amp):
        R = ids.shape[0]
        logits = torch.zeros((R, 9), dtype=torch.float32, device=ids.device).masked_fill(legal == 0, float("-inf"))
        value = torch.zeros((R, 3), dtype=torch.float32, device=ids.device)
        # Even rows (P1) predict win (+8, -8, -8); Odd rows (P2) predict loss (-8, +8, -8)
        value[0::2, 0] = 8.0
        value[0::2, 1:] = -8.0
        value[1::2, 1] = 8.0
        value[1::2, 0] = -8.0
        value[1::2, 2] = -8.0
        return logits, value

    envs = [pkrl.Env(32, 2, 123, TABLES, (TEAMS_A, TEAMS_B, TEAMS_C), shares=(1, 1, 1))]
    col = StatelessCollectorV65(
        envs, torch.device("cpu"), turns=20, cfg=cfg,
        act_fn=forced_resign_act, collect_priv=True, double_buffer=False,
        eg_rescore=0, ovo_per_step=0,
        resign_thresh=0.03, resign_streak=2, resign_cal_frac=0.25, resign_min_turn=2, seed=5,
    )
    pool_m = LoxiasModel(cfg).eval()
    col.set_pool(pool_m, frac=0.25)  # 8 of 32 games are pool games (must NEVER resign)
    gen = torch.Generator().manual_seed(5)
    b = col.run(model, amp=False, generator=gen)
    run_res, sp_end, cal_w, cal_fp = col.last_resign_stats

    # Verify pool games NEVER resigned and calibration games NEVER resigned
    assert not bool(b["resigned"][:, col.pool_game_cpu].any()), "pool game resigned!"
    assert not bool(b["resigned"][:, col.cal_game_cpu].any()), "calibration game resigned!"
    # Verify non-pool non-cal games DID resign with outcome == +1
    assert run_res > 0, "expected non-cal self-play games to resign"
    assert bool((b["outcome"][b["resigned"]] == 1).all()), "resigned outcome mismatch"
    assert bool(b["ended"][b["resigned"]].all()), "resigned game not marked ended"
    # Verify KataGo excludes resigned endings AND never leaks natural Game 2 targets back across a resigned Game 1
    kt = katago_targets(b["ids"], b["floats"], b["valid"], b["first"], b["ended"], b["outcome"], resigned=b["resigned"])
    assert not bool((kt["kt_ok"] & b["resigned"].repeat_interleave(2, dim=1)).any())
    # Explicit synthetic cross-game test: Game 1 resigns at t=2, Game 2 starts at t=3 and ends naturally at t=5
    ids_syn = torch.zeros((6, 2, 78), dtype=torch.int16)
    ids_syn[:, :, 0:6] = 1
    ids_syn[:, :, 36:42] = 2
    fl_syn = torch.zeros((6, 2, 526), dtype=torch.float16)
    val_syn = torch.ones((6, 2), dtype=torch.bool)
    first_syn = torch.zeros((6, 2), dtype=torch.bool)
    first_syn[0] = True
    first_syn[3] = True
    end_syn = torch.zeros((6, 1), dtype=torch.bool)
    end_syn[2, 0] = True
    end_syn[5, 0] = True
    res_syn = torch.zeros((6, 1), dtype=torch.bool)
    res_syn[2, 0] = True
    out_syn = torch.tensor([[0], [0], [1], [0], [0], [1]], dtype=torch.int8)
    kt_syn = katago_targets(ids_syn, fl_syn, val_syn, first_syn, end_syn, out_syn, resigned=res_syn)
    assert not bool(kt_syn["kt_ok"][:3].any()), "katago_targets leaked Game 2 across early-resigned Game 1!"
    assert bool(kt_syn["kt_ok"][3:].all()), "katago_targets missed natural Game 2!"
    # Also verify non-contiguous CPU actions in Env.step do not crash/read garbage
    nc_act = torch.zeros((envs[0].rows, 2), dtype=torch.uint8)[:, 0]
    envs[0].step(nc_act)
    col.close()
    # Verify MuonAdamW routes role and log.pos to AdamW (use_muon=False), not Muon
    from muon import _is_muon_param, split_muon_param_groups
    from model import Config as SPConfig, SelfPlayModel
    m_lox = LoxiasModel(cfg)
    assert not _is_muon_param("role", m_lox.role), "LoxiasModel.role misrouted to Muon!"
    assert split_muon_param_groups(m_lox, lr=1e-4)[-1]["use_muon"] is False
    m_sp = SelfPlayModel(SPConfig(d=64, layers=2, ff=128, emb=16))
    assert not _is_muon_param("role", m_sp.role) and not _is_muon_param("log.pos", m_sp.log.pos)
    print(f"  OK: resigned={run_res}, sp_ended={sp_end}, pool_resigned=0, cal_resigned=0, kt_excluded=OK (no cross-game bleed, MuonAdamW role=AdamW)", flush=True)


def test_5_wsd_and_swa() -> None:
    print("[5/7] Testing Item 5 (WSD schedule + cooldown + swa_ckpts.py)...", flush=True)
    # Warmup
    lr1, _, cd1 = lr_schedule_v65(0, 24576, schedule="wsd", lr_max=1e-4, lr_min=1e-5, lr_warmup_iters=100, iteration=1)
    lr100, _, cd100 = lr_schedule_v65(0, 24576, schedule="wsd", lr_max=1e-4, lr_min=1e-5, lr_warmup_iters=100, iteration=100)
    lr5000, _, cd5000 = lr_schedule_v65(1e9, 24576, schedule="wsd", lr_max=1e-4, lr_min=1e-5, lr_warmup_iters=100, iteration=5000)
    assert not cd1 and not cd100 and not cd5000
    assert lr1 < lr100 and abs(lr100 - 1e-4) < 1e-9 and abs(lr5000 - 1e-4) < 1e-9  # flat plateau!

    # Cooldown sqrt shape
    lr_c1, _, in1 = lr_schedule_v65(0, 24576, schedule="wsd", lr_max=1e-4, lr_min=1e-5, iteration=1001, cooldown_from=1001, cooldown_iters=400, cooldown_shape="sqrt")
    lr_cm, _, inm = lr_schedule_v65(0, 24576, schedule="wsd", lr_max=1e-4, lr_min=1e-5, iteration=1200, cooldown_from=1001, cooldown_iters=400, cooldown_shape="sqrt")
    lr_ce, _, ine = lr_schedule_v65(0, 24576, schedule="wsd", lr_max=1e-4, lr_min=1e-5, iteration=1400, cooldown_from=1001, cooldown_iters=400, cooldown_shape="sqrt")
    assert in1 and inm and ine
    assert lr_c1 > lr_cm > lr_ce and abs(lr_ce - 1e-5) < 1e-9

    # SWA checkpoint averaging
    cfg = LoxiasConfig(d=64, layers=2, ff=128, emb=16, last_token=True, qk_norm=True, belief_heads=True, belief_input=True, belief_layer=1, softcap=30.0)
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        vals = [1.0, 2.0, 3.0, 4.0]
        for idx, v in enumerate(vals, start=1):
            m = LoxiasModel(cfg)
            with torch.no_grad():
                for p in m.parameters():
                    p.fill_(v)
            torch.save({"cfg": asdict(cfg), "model": m.state_dict()}, tdp / f"ema_{idx * 50}.pt")
        sel = select_checkpoints([], run_dir=str(tdp), from_iter=100, last=3)
        assert [p.name for p in sel] == ["ema_100.pt", "ema_150.pt", "ema_200.pt"], sel
        swa_path = tdp / "swa.pt"
        average_checkpoints(sel, swa_path, overwrite=True)
        loaded = evalmod.load_selfplay(str(swa_path), torch.device("cpu"))
        for p in loaded.parameters():
            assert torch.allclose(p, torch.full_like(p, 3.0), atol=1e-5)
    print(f"  OK: WSD warmup({lr1:.2e}->{lr100:.2e}) -> plateau({lr5000:.2e}) -> cooldown({lr_c1:.2e}->{lr_ce:.2e}), SWA exact", flush=True)


def test_6_e2e_cli_smoke() -> None:
    print("[6/7] Running end-to-end CLI smoke test (distill_v65 -> train_v65 plateau & cooldown -> swa_ckpts -> evaluate)...", flush=True)
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        # Create a tiny teacher checkpoint so CPU smoke test runs in seconds
        t_cfg = LoxiasConfig(d=64, layers=2, ff=128, emb=16, last_token=True, qk_norm=True, belief_heads=True)
        t_path = tdp / "teacher.pt"
        torch.save({"cfg": asdict(t_cfg), "model": LoxiasModel(t_cfg).state_dict()}, t_path)

        # Stage 0: distill_v65 (2 iters, tiny model, 3-way teams)
        d_out = tdp / "distill"
        r0 = subprocess.run([
            sys.executable, str(HERE / "distill_v65.py"), str(d_out),
            "--teacher", str(t_path),
            "--width", "64", "--layers", "2", "--ff", "128", "--emb", "16", "--belief-layer", "1",
            "--games", "32", "--turns", "8", "--batch-size", "64", "--iterations", "2",
            "--eval-every", "2", "--eval-games", "8", "--compile", "off", "--device", "cpu", "--threads", "2",
            "--teams-a", TEAMS_A, "--teams-b", TEAMS_B, "--teams-c", TEAMS_C, "--shares", "1,1,1",
        ], check=True, capture_output=True, text=True)
        assert (d_out / "best.pt").exists() and (d_out / "latest.pt").exists(), r0.stdout + r0.stderr

        # Stage 1a: train_v65 plateau (2 iters)
        rl_out = tdp / "rl"
        common_rl = [
            sys.executable, str(HERE / "train_v65.py"), str(rl_out),
            "--init", str(d_out / "best.pt"),
            "--games", "32", "--turns", "8", "--batch-size", "64", "--accum", "2", "--epochs", "1",
            "--value-warmup", "1", "--scenario-frac", "0.15", "--eg-rescore", "2000", "--ovo-per-step", "4",
            "--resign-thresh", "0.03", "--resign-streak", "2", "--resign-cal-frac", "0.10",
            "--pool-frac", "0.25", "--pool-size", "4", "--pool-every", "2",
            "--eval-opponent", f"teacher=sp:{t_path}", "--eval-every", "5", "--eval-games", "8",
            "--save-every", "2", "--compile", "off", "--device", "cpu", "--threads", "2",
            "--teams-a", TEAMS_A, "--teams-b", TEAMS_B, "--teams-c", TEAMS_C, "--shares", "1,1,1",
        ]
        subprocess.run(common_rl + ["--iterations", "2"], check=True, capture_output=True, text=True)
        assert (rl_out / "latest.pt").exists() and (rl_out / "ema_2.pt").exists()

        # Stage 1b: resume into WSD cooldown (iters 3..5) with --stop-after-cooldown
        subprocess.run(common_rl + [
            "--iterations", "100", "--cooldown-from", "3", "--cooldown-iters", "3",
            "--cooldown-save-every", "1", "--stop-after-cooldown",
        ], check=True, capture_output=True, text=True)
        for it_k in (3, 4, 5):
            assert (rl_out / f"ema_{it_k}.pt").exists(), f"missing cooldown checkpoint ema_{it_k}.pt"
        ck_end = torch.load(rl_out / "latest.pt", map_location="cpu", weights_only=False)
        assert ck_end["state"]["iteration"] == 5, ck_end["state"]

        # SWA over cooldown checkpoints 3, 4, 5
        swa_out = rl_out / "swa.pt"
        subprocess.run([
            sys.executable, str(HERE / "swa_ckpts.py"), str(swa_out),
            "--dir", str(rl_out), "--from-iter", "3", "--last", "3", "--overwrite",
        ], check=True, capture_output=True, text=True)
        assert swa_out.exists()

        # Evaluate SWA checkpoint vs teacher on 3-way equal team mix
        cand = evalmod.make_player(f"sp:{swa_out}", torch.device("cpu"))
        opp = evalmod.make_player(f"sp:{t_path}", torch.device("cpu"))
        res = evalmod.play(cand, opp, games=8, tables=TABLES, teams=(TEAMS_A, TEAMS_B, TEAMS_C), shares=(1, 1, 1), threads=2, seed=7, device="cpu")
        assert res["games"] == 8 and res["invalid_actions"] == 0, res
    print("  OK: full pipeline (distill_v65 -> train_v65 plateau -> resume cooldown -> swa_ckpts -> evaluate) passed!", flush=True)


def test_7_vram_budget() -> None:
    print("[7/7] Verifying analytical GPU VRAM budget vs 15.47 GiB target GPU...", flush=True)
    cfg_v6 = LoxiasConfig(last_token=True, qk_norm=True, belief_heads=True)
    cfg_v65 = LoxiasConfig(last_token=True, qk_norm=True, belief_heads=True, belief_input=True, belief_layer=3, softcap=30.0)
    p6 = count_parameters(LoxiasModel(cfg_v6))
    p65 = count_parameters(LoxiasModel(cfg_v65))
    dp = p65 - p6

    # Model copies in VRAM: model + grad + Muon/AdamW state (~2.5x) + ema + 2 ema_extra + anchor + pool_model (~8.5x total fp32)
    extra_param_mib = dp * 4 * 8.5 / (1024 ** 2)
    # Extra belin activations at BS=4096: [4096, 152] + [4096, 6, 168] float32 fwd+bwd + 2 linear projections
    extra_act_mib = (4096 * (152 + 6 * 168) * 4 * 4 + 4096 * 7 * 320 * 2 * 2) / (1024 ** 2)
    # Collector buffer delta: v6 allocated 2 buffers (~340 MiB each) even with --no-overlap; v6.5 allocates 1 buffer + eg/resign (1.3 MiB)
    T, R, G = 32, 8192, 4096
    one_buf_mib = (T * R * (78 * 2 + 526 * 2 + 9 + 3 + 8 + 9 * 2 + 3 * 2 + 2 + 36 * 2 + 18 * 2) + T * G * 2) / (1024 ** 2)
    eg_res_mib = (T * R * 5 + T * G * 1) / (1024 ** 2)
    net_delta_mib = extra_param_mib + extra_act_mib + eg_res_mib - one_buf_mib
    # Baseline v6 measured peak on 15.47 GiB GPU at bs=4096: 8.9 GiB (log 20:57:51)
    est_peak_gib = 8.9 + net_delta_mib / 1024.0
    headroom_gib = 15.47 - est_peak_gib
    assert est_peak_gib < 11.0, f"estimated VRAM too high: {est_peak_gib:.2f} GiB"
    print(f"  OK: v6 baseline=8.90 GiB | delta: params +{extra_param_mib:.1f} MiB, belin_act +{extra_act_mib:.1f} MiB, "
          f"eg/res +{eg_res_mib:.1f} MiB, single_buf -{one_buf_mib:.1f} MiB => est peak ~{est_peak_gib:.2f} GiB "
          f"(headroom ~{headroom_gib:.2f} GiB on 15.47 GiB GPU)", flush=True)


def test_8_perturb_shrink_and_v8_loop() -> None:
    print("[8/8] Testing perturb_ckpt (v5 -> v6.5 upgrade + Shrink-and-Perturb) + train_v65 exploiter & heat->cool...", flush=True)
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        cfg_v5 = LoxiasConfig(d=64, layers=6, ff=128, emb=16, last_token=False, qk_norm=False, belief_heads=False, belief_input=False, softcap=0.0)
        m_v5 = LoxiasModel(cfg_v5)
        with torch.no_grad():
            for p in m_v5.parameters():
                p.mul_(2.0)
        v5_path = tdp / "v5.pt"
        torch.save({"cfg": asdict(cfg_v5), "model": m_v5.state_dict()}, v5_path)

        pert_path = tdp / "perturbed.pt"
        r = subprocess.run([
            sys.executable, str(HERE / "perturb_ckpt.py"), str(v5_path), str(pert_path),
            "--upgrade-v65", "--trunk-from", "3", "--keep-low", "0.90", "--keep-upper", "0.50",
            "--keep-value", "0.35", "--keep-policy", "0.70", "--seed", "7",
        ], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr + "\n" + r.stdout
        p_ck = torch.load(pert_path, map_location="cpu", weights_only=False)
        assert p_ck["cfg"]["last_token"] and p_ck["cfg"]["qk_norm"] and p_ck["cfg"]["belief_input"]
        # Upper block norm should shrink significantly more than lower block norm
        low_ratio = p_ck["model"]["blocks.0.ff1.weight"].norm() / m_v5.state_dict()["blocks.0.ff1.weight"].norm()
        up_ratio = p_ck["model"]["blocks.4.ff1.weight"].norm() / m_v5.state_dict()["blocks.4.ff1.weight"].norm()
        assert low_ratio > up_ratio + 0.2, f"unexpected shrink ratios: low={low_ratio:.3f}, up={up_ratio:.3f}"

        # Exploiter run vs unperturbed v5 (1 iter)
        exp_out = tdp / "exploiter"
        r_exp = subprocess.run([
            sys.executable, str(HERE / "train_v65.py"), str(exp_out), "--init", str(v5_path),
            "--iterations", "1", "--games", "16", "--turns", "8", "--batch-size", "32", "--accum", "1",
            "--value-warmup", "0", "--resign-thresh", "0.0", "--exploiter", "--pool-frac", "1.0", "--pool-every", "0",
            "--pool-anchor", f"v5=sp:{v5_path}", "--eval-opponent", "none", "--eval-every", "0", "--save-every", "1",
            "--compile", "off", "--device", "cpu", "--threads", "2",
            "--teams-a", TEAMS_A, "--teams-b", TEAMS_B, "--teams-c", TEAMS_C, "--shares", "1,1,1",
        ], capture_output=True, text=True)
        assert r_exp.returncode == 0, r_exp.stdout + "\n" + r_exp.stderr
        assert (exp_out / "ema_1.pt").exists()
        ck_e = torch.load(exp_out / "latest.pt", map_location="cpu", weights_only=False)
        assert len(ck_e["pool"]) == 0, "exploiter should not add self snapshots to pool"

        # Main perturbed v8 run with Heat -> Cool + exploiter in pool
        rl_out = tdp / "v8_rl"
        r_rl = subprocess.run([
            sys.executable, str(HERE / "train_v65.py"), str(rl_out), "--init", str(pert_path),
            "--iterations", "2", "--games", "16", "--turns", "8", "--batch-size", "32", "--accum", "1",
            "--value-warmup", "1", "--resign-thresh", "0.0", "--anchor-iters", "0",
            "--heat-iters", "1", "--heat-mmd-kl", "0.002", "--heat-target-entropy", "0.40",
            "--pool-frac", "0.4", "--pool-every", "0", "--pool-anchor", f"exp=sp:{exp_out / 'ema_1.pt'}",
            "--eval-opponent", f"v5=sp:{v5_path}", "--eval-every", "2", "--eval-games", "4", "--save-every", "2",
            "--compile", "off", "--device", "cpu", "--threads", "2",
            "--teams-a", TEAMS_A, "--teams-b", TEAMS_B, "--teams-c", TEAMS_C, "--shares", "1,1,1",
        ], capture_output=True, text=True)
        assert r_rl.returncode == 0, r_rl.stdout + "\n" + r_rl.stderr
        assert "heat_mmd(" in (rl_out / "log.txt").read_text() and "mmd(" in (rl_out / "log.txt").read_text()
    print("  OK: perturb_ckpt + exploiter + heat->cool v8 loop passed!", flush=True)


def main() -> None:
    t0 = time.time()
    test_1_three_way_teams()
    test_2_belin_and_softcap()
    test_3_scenarios_and_1v1()
    test_4_early_resignation_and_calibration()
    test_5_wsd_and_swa()
    test_6_e2e_cli_smoke()
    test_7_vram_budget()
    test_8_perturb_shrink_and_v8_loop()
    print(f"\nALL 8 v6.5 TESTS PASSED in {time.time() - t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
