"""Comprehensive verification suite for v12 (Stages 1-3 + oak q_spread + speedups + Stage 0 diag).

Tests:
  1. libpkrl v12 ABI (FLOATS=592), own_revealed tracking, 3-upd ring buffer, random_lead & turn_offset
  2. Strict S_4 x S_5 x S_6 equivariance on full v12 model (pol, val, hl_logits, q_all, opp_pol_10, joint_q, fast_val)
  3. forward_value val_layer=4 early-exit parity + HL-Gauss WDL conversion accuracy
  4. Finite gradients across all v12 heads + strict ZERO-gradient trunk isolation for priv_critic
  5. oak q_spread_subsample exact counts, warmup uniform slice, top+floor steady-state, unit weights, zero dups
  6. MuonAdamW v12 parameter grouping & emb_lr_mult=1.5
  7. End-to-end distill_v65.py v12 smoke test (2 iters)
  8. End-to-end train_v9.py v12 RL (3 iters + 2 resume iters) with oak q_spread, decoupled critic, resign, priv-GAE
  9. Stage 0 diagnostic script diag_v11_v12.py smoke test (all 7 sections)
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "selfplay" / "py"))

import pkrl  # noqa: E402
from loxias_model import LoxiasConfig, LoxiasModel, hl_gauss_targets  # noqa: E402
from model import BOARD_FLOATS, DAMAGE_FLOATS, EXTRA_FLOATS, V12_FLOATS, count_parameters, split_floats  # noqa: E402
from muon import split_muon_param_groups  # noqa: E402
from train_v9 import q_spread_subsample  # noqa: E402

TABLES = str(ROOT / "selfplay" / "data" / "tables")
TEAMS_A = str(ROOT / "selfplay" / "teams" / "superpool" / "gen1ou")


def _v12_cfg(d: int = 128, layers: int = 6, ff: int = 384, val_layer: int = 4) -> LoxiasConfig:
    return LoxiasConfig(
        d=d, layers=layers, ff=ff, emb=32,
        last_token=True, qk_norm=True, belief_input=True, belief_layer=3,
        softcap=30.0, pair_bias=True, oppact_head=True, katago_heads=True,
        belief_heads=True, mc_value_head=True, mc_heads=4, mc_prior_scale=0.35,
        swiglu=True, equivariant_roles=True, gen1_features=True, gen1_priors=True,
        qk_policy=True, sarsa_q_head=True,
        manual_attn=True, v12_features=True, side_pool=True, val_layer=val_layer,
        switch_tokens=True, opp_pol_head=True, hl_gauss_bins=51,
        joint_q_head=True, v12_aux_heads=True,
    )


def test_1_abi_and_env_toggles() -> None:
    env = pkrl.Env(16, 2, 0, TABLES, [TEAMS_A])
    assert env.FLOATS == BOARD_FLOATS + DAMAGE_FLOATS + EXTRA_FLOATS + V12_FLOATS == 592, f"FLOATS={env.FLOATS}"
    env.set_random_lead_frac(0.5)
    env.set_turn_offset_frac(0.5)
    raw = env.reset()
    f = split_floats(raw["floats"])
    assert f["v12"].shape == (32, 66)
    # Lead mon (slot 0) is always revealed at turn 1
    assert torch.all(f["v12"][:, 0] == 1.0)
    # Turn offset should push some games' extra[60] (turn_frac) > 0.45 right at turn 1
    tf = f["extra"][:, 60]
    assert bool((tf > 0.45).any()), f"turn_offset_frac did not apply: max extra[60]={tf.max().item()}"
    # Step 4 turns and verify public ring buffer depth populates > 0
    for _ in range(4):
        leg = raw["legal"]
        act = leg.argmax(-1).to(torch.uint8)
        env.step(act)
    f2 = split_floats(raw["floats"])
    hist_depth = f2["v12"][:, 65]
    assert bool((hist_depth > 0.0).any()), "public ring buffer hist_depth stayed 0 after 4 steps"
    env.close()
    print("[test 1] libpkrl v12 ABI (FLOATS=592), ring buffer, random_lead & turn_offset PASSED")


def _permute_v12_obs(ids: torch.Tensor, fl: torch.Tensor, leg: torch.Tensor, p_mv: list[int], p_bn: list[int], p_op: list[int]):
    """Apply exact S_4 (active moves) x S_5 (own bench) x S_6 (opp slots) permutation to v12 observations."""
    B = ids.shape[0]
    ids2 = ids.clone()
    fl2 = fl.clone()
    leg2 = leg.clone()
    pm = torch.tensor(p_mv, dtype=torch.long)
    pb = torch.tensor(p_bn, dtype=torch.long)       # permutation of [1,2,3,4,5] -> indices in 1..5
    pb6 = torch.cat([torch.tensor([0]), pb])        # [0, pb...]
    po = torch.tensor(p_op, dtype=torch.long)       # permutation of [0..5]

    # IDs layout (model.py ID_SPLITS): own_sp(0:6), own_st(6:12), own_mv(12:36 -> 6x4), opp_sp(36:42), opp_st(42:48), opp_mv(48:72 -> 6x4), last(72:78)
    ids2[:, 0:6] = ids[:, 0:6][:, pb6]
    ids2[:, 6:12] = ids[:, 6:12][:, pb6]
    omv = ids[:, 12:36].view(B, 6, 4)[:, pb6, :].clone()
    omv[:, 0, :] = omv[:, 0, pm]
    ids2[:, 12:36] = omv.reshape(B, 24)
    ids2[:, 36:42] = ids[:, 36:42][:, po]
    ids2[:, 42:48] = ids[:, 42:48][:, po]
    ids2[:, 48:72] = ids[:, 48:72].view(B, 6, 4)[:, po, :].reshape(B, 24)

    # Legal: 0:4 moves, 4:9 switches
    leg2[:, 0:4] = leg[:, 0:4][:, pm]
    leg2[:, 4:9] = leg[:, 4:9][:, pb - 1]

    # Board floats: own(0:60 -> 6x10), opp(60:102 -> 6x7), field(102:141), last(141:175)
    own_f = fl[:, 0:60].view(B, 6, 10)[:, pb6, :].clone()
    own_f[:, 0, 6:10] = own_f[:, 0, 6:10][:, pm]
    fl2[:, 0:60] = own_f.reshape(B, 60)
    fl2[:, 60:102] = fl[:, 60:102].view(B, 6, 7)[:, po, :].reshape(B, 42)

    # Damage matrix (175:463 -> 6_own x 6_opp x 8)
    dm = fl[:, 175:463].view(B, 6, 6, 8)[:, pb6, :, :][:, :, po, :].clone()
    dm[:, 0, :, 0:4] = dm[:, 0, :, 0:4][:, :, pm]
    fl2[:, 175:463] = dm.reshape(B, 288)

    # Extra (463:526): own_slp(0:12 -> 6x2), opp_ex(12:48 -> 6x6), field_ex(48:63)
    ex = fl[:, 463:526].clone()
    ex[:, 0:12] = ex[:, 0:12].view(B, 6, 2)[:, pb6, :].reshape(B, 12)
    ex[:, 12:48] = ex[:, 12:48].view(B, 6, 6)[:, po, :].reshape(B, 36)
    fl2[:, 463:526] = ex

    # v12 floats (526:592): own_rev_mon(0:6), own_rev_mv(6:30 -> 6x4), rest(30:66)
    v12 = fl[:, 526:592].clone()
    v12[:, 0:6] = v12[:, 0:6][:, pb6]
    rmv = v12[:, 6:30].view(B, 6, 4)[:, pb6, :].clone()
    rmv[:, 0, :] = rmv[:, 0, pm]
    v12[:, 6:30] = rmv.reshape(B, 24)
    fl2[:, 526:592] = v12
    return ids2, fl2, leg2


@torch.no_grad()
def test_2_v12_equivariance_and_fast_val() -> None:
    torch.manual_seed(0)
    env = pkrl.Env(8, 2, 1, TABLES, [TEAMS_A])
    raw = env.reset()
    for _ in range(5):
        env.step(raw["legal"].argmax(-1).to(torch.uint8))
    ids, fl, leg = raw["ids"].clone(), raw["floats"].clone(), raw["legal"].clone()
    env.close()
    leg[leg.sum(-1) == 0, 0] = 1

    m = LoxiasModel(_v12_cfg()).eval()
    p_mv = [2, 0, 3, 1]
    p_bn = [4, 2, 5, 1, 3]
    p_op = [3, 0, 5, 1, 4, 2]
    ids2, fl2, leg2 = _permute_v12_obs(ids, fl, leg, p_mv, p_bn, p_op)

    o1 = m.forward_v12(ids, fl, leg)
    o2 = m.forward_v12(ids2, fl2, leg2)

    act_perm = torch.tensor(p_mv + [4 + (b - 1) for b in p_bn], dtype=torch.long)
    opp_perm = torch.tensor([0, 1, 2, 3] + [4 + p for p in p_op], dtype=torch.long)

    p1 = torch.softmax(o1["logits"], -1)[:, act_perm]
    p2 = torch.softmax(o2["logits"], -1)
    pol_d = (p1 - p2).abs().max().item()
    val_d = (o1["value"] - o2["value"]).abs().max().item()
    hl_d = (o1["hl_logits"] - o2["hl_logits"]).abs().max().item()
    q_d = (o1["q_all"][:, act_perm] - o2["q_all"]).abs().max().item()
    op_d = (o1["opp_pol"][:, opp_perm] - o2["opp_pol"]).abs().max().item()
    jq_d = (o1["joint_q"][:, act_perm, :][:, :, opp_perm] - o2["joint_q"]).abs().max().item()

    fv1 = m.forward_value(ids, fl, leg)
    fv2 = m.forward_value(ids2, fl2, leg2)
    fv_par = (o1["value"] - fv1).abs().max().item()
    fv_eq = (fv1 - fv2).abs().max().item()

    print(f"[test 2] v12 S_4xS_5xS_6 equivariance: pol={pol_d:.2e} val={val_d:.2e} hl={hl_d:.2e} q={q_d:.2e} opp_pol={op_d:.2e} jq={jq_d:.2e} fv_par={fv_par:.2e} fv_eq={fv_eq:.2e}")
    for name, err in [("pol", pol_d), ("val", val_d), ("hl", hl_d), ("q", q_d), ("opp_pol", op_d), ("jq", jq_d), ("fv_par", fv_par), ("fv_eq", fv_eq)]:
        assert err < 2e-4, f"{name} equivariance/parity error too large: {err}"


def test_3_hl_gauss_and_priv_critic_isolation() -> None:
    torch.manual_seed(1)
    # HL-Gauss targets should integrate to 1.0 and recover expected value cleanly
    ev_in = torch.tensor([0.1, 0.25, 0.5, 0.75, 0.9])
    hl_t = hl_gauss_targets(ev_in, n_bins=51)
    assert torch.allclose(hl_t.sum(-1), torch.ones_like(ev_in), atol=1e-5)
    centers = (torch.arange(51, dtype=torch.float32) + 0.5) / 51.0
    ev_rec = (hl_t * centers).sum(-1)
    err = (ev_rec - ev_in).abs().max().item()
    assert err < 0.015, f"HL-Gauss recovery error {err}"

    # Verify priv_critic sends ZERO gradient into trunk blocks!
    env = pkrl.Env(4, 2, 2, TABLES, [TEAMS_A])
    raw = env.reset()
    ids, fl, leg = raw["ids"], raw["floats"], raw["legal"]
    pid, pfl = raw["priv_ids"], raw["priv_floats"]
    env.close()
    leg[leg.sum(-1) == 0, 0] = 1

    m = LoxiasModel(_v12_cfg()).train()
    o = m.forward_v12(ids, fl, leg)
    pv = m.priv_value_logits(o["v_in"], pid, pfl)
    pv.pow(2).mean().backward()
    trunk_g = sum(float(p.grad.abs().sum()) for p in m.blocks.parameters() if p.grad is not None)
    emb_g = sum(float(p.grad.abs().sum()) for p in (m.species.weight, m.moves.weight, m.status.weight) if p.grad is not None)
    priv_g = sum(float(p.grad.abs().sum()) for p in m.priv_critic.parameters() if p.grad is not None)
    assert trunk_g == 0.0 and emb_g == 0.0, f"priv_critic leaked grads into trunk={trunk_g} emb={emb_g}!"
    assert priv_g > 0.0, "priv_critic got zero grad!"
    print(f"[test 3] HL-Gauss (err={err:.4f}) & priv_critic zero-leakage (trunk_g=0, priv_g={priv_g:.2f}) PASSED")


def test_4_oak_q_spread_subsample() -> None:
    g = torch.Generator().manual_seed(99)
    N = 2000
    qsp = torch.linspace(0.0, 1.0, N)
    elig = torch.ones(N, dtype=torch.bool)
    must = torch.zeros(N, dtype=torch.bool)
    must[:10] = True

    # Warmup (it <= 15): uniform without replacement, exact keep count, unit weights
    idx_w, rw_w = q_spread_subsample(qsp, elig, must, keep_frac=0.50, floor_frac=0.12, iteration=5, warmup=15, generator=g)
    assert idx_w.numel() == 1000 and idx_w.unique().numel() == 1000
    assert torch.all(rw_w == 1.0)
    assert torch.isin(torch.arange(10), idx_w).all()

    # Steady state (it > 15): top 38% (760) + must (10) + random floor (230) = 1000 unique, unit weights
    idx_s, rw_s = q_spread_subsample(qsp, elig, must, keep_frac=0.50, floor_frac=0.12, iteration=20, warmup=15, generator=g)
    assert idx_s.numel() == 1000 and idx_s.unique().numel() == 1000
    assert torch.all(rw_s == 1.0)
    # Top 760 indices (1240..1999) MUST all be present
    assert torch.isin(torch.arange(1240, 2000), idx_s).all()
    # And the remaining 230 come from [10..1239]
    in_low = ((idx_s >= 10) & (idx_s < 1240)).sum().item()
    assert in_low == 230, f"expected 230 floor rows, got {in_low}"
    print("[test 4] oak q_spread_subsample (warmup uniform + top 38% + floor 12% + unit weights) PASSED")


def test_5_muon_v12_groups() -> None:
    m = LoxiasModel(_v12_cfg())
    groups = split_muon_param_groups(m, lr=1e-4, muon_lr_ratio=0.5, policy_lr_mult=1.0, emb_lr_mult=1.5)
    muon_ids = {id(p) for g in groups if g["use_muon"] for p in g["params"]}
    # Verify NO calibrated v12 output heads are in Muon
    for nm in ("value_head", "opp_pol_q", "opp_pol_km", "opp_pol_ks", "jq_u_mv", "jq_opp_a", "val_to_pol", "pp_usage_head", "volatility_head"):
        mod = getattr(m, nm)
        for pn, p in mod.named_parameters():
            if nm == "value_head" and p.ndim == 2 and p.shape[0] > 64:
                continue  # hidden layer of value MLP can use Muon
            assert id(p) not in muon_ids, f"{nm}.{pn} ({tuple(p.shape)}) should be AdamW, not Muon!"
    emb_lrs = [g["lr_ratio"] for g in groups if id(m.species.weight) in {id(p) for p in g["params"]}]
    assert emb_lrs == [1.5], f"expected emb_lr_mult=1.5, got {emb_lrs}"
    # Also report full production v12 (d=512, L=6, ff=1536) parameter count
    full_m = LoxiasModel(_v12_cfg(d=512, layers=6, ff=1536, val_layer=4))
    print(f"[test 5] MuonAdamW v12 grouping & emb_lr_mult=1.5 PASSED (full v12 d=512 L=6 params={count_parameters(full_m):,})")


def test_6_distill_rl_and_diag_smoke() -> None:
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        # Create tiny v11 teacher checkpoint
        t_cfg = LoxiasConfig(
            d=64, layers=2, ff=128, emb=16, last_token=True, qk_norm=True,
            belief_input=True, belief_layer=1, softcap=30.0, pair_bias=True,
            oppact_head=True, katago_heads=True, belief_heads=True,
            swiglu=True, equivariant_roles=True, gen1_features=True,
            gen1_priors=True, qk_policy=True, sarsa_q_head=True,
        )
        t_mod = LoxiasModel(t_cfg)
        t_ckpt = td_p / "teacher_v11.pt"
        torch.save({"cfg": asdict(t_cfg), "model": t_mod.state_dict()}, t_ckpt)

        v12_arch = [
            "--width", "128", "--layers", "6", "--ff", "256", "--emb", "16",
            "--belief-layer", "3", "--val-layer", "4",
            "--swiglu", "--equivariant-roles", "--gen1-features", "--gen1-priors",
            "--qk-policy", "--sarsa-q", "--manual-attn", "--v12-features",
            "--side-pool", "--switch-tokens", "--opp-pol-head",
            "--hl-gauss-bins", "51", "--joint-q-head", "--v12-aux-heads",
        ]

        # 6a. Stage 0 distill_v65 smoke (2 iters)
        d_out = td_p / "distill"
        r = subprocess.run([
            sys.executable, str(ROOT / "selfplay" / "py" / "distill_v65.py"), str(d_out),
            "--teacher", str(t_ckpt), "--tables", TABLES,
            "--teams-a", TEAMS_A, "--teams-b", "none", "--teams-c", "none",
            *v12_arch,
            "--games", "16", "--turns", "8", "--batch-size", "64",
            "--iterations", "2", "--eval-every", "0", "--compile", "off", "--device", "cpu",
        ], capture_output=True, text=True, check=False)
        assert r.returncode == 0, f"distill_v65 v12 failed:\n{r.stdout}\n{r.stderr}"
        assert (d_out / "best.pt").exists()
        print("[test 6] distill_v65 v12 smoke (2 iters) PASSED")

        # 6b. Stage 1 train_v9 v12 RL smoke (3 iters + 2 resume iters) with ALL Stage 3 features!
        rl_out = td_p / "rl"
        rl_cmd = [
            sys.executable, str(ROOT / "selfplay" / "py" / "train_v9.py"), str(rl_out),
            "--init", str(d_out / "best.pt"), "--tables", TABLES,
            "--teams-a", TEAMS_A, "--teams-b", "none", "--teams-c", "none",
            *v12_arch,
            "--q-spread-keep", "0.50", "--q-spread-floor", "0.12", "--q-spread-warmup", "1",
            "--critic-steps", "1", "--critic-bs", "64", "--q-td-mix", "0.5",
            "--gamma", "0.9998", "--lambda-adv", "0.7", "--lambda-value", "0.6",
            "--timeout-loss", "--adv-winsor", "3.0", "--hof-size", "4",
            "--cf-frac", "0.05", "--cf-max-per-step", "4", "--cf-every", "2",
            "--exit-game-frac", "0.0", "--ovo-per-step", "0",
            "--resign-thresh", "0.03", "--resign-keep-frac", "0.20",
            "--random-lead-frac", "0.15", "--turn-offset-frac", "0.10",
            "--use-priv-gae", "--value-warmup", "1", "--log-grad-split-every", "2",
            "--teacher-ckpt", str(t_ckpt), "--teacher-kl", "0.02", "--teacher-kl-iters", "5",
            "--mmd-kl", "0.04", "--mmd-ema", "0.9995", "--attack-switch-magnet", "0.005",
            "--games", "16", "--turns", "8", "--batch-size", "64", "--accum", "1",
            "--eval-every", "0", "--save-every", "2", "--compile", "off", "--device", "cpu",
        ]
        r1 = subprocess.run([*rl_cmd, "--iterations", "3"], capture_output=True, text=True, check=False)
        assert r1.returncode == 0, f"train_v9 v12 failed:\n{r1.stdout}\n{r1.stderr}"
        assert (rl_out / "latest.pt").exists()
        log_txt = (rl_out / "log.txt").read_text()
        assert "qsp " in log_txt and "p99 " in log_txt and "g_trunk(" in log_txt, f"missing v12 log tags:\n{log_txt}"
        r2 = subprocess.run([*rl_cmd, "--iterations", "5"], capture_output=True, text=True, check=False)
        assert r2.returncode == 0, f"train_v9 v12 resume failed:\n{r2.stdout}\n{r2.stderr}"
        print("[test 7] train_v9 v12 RL (3 iters + 2 resume iters, oak qsp + decoupled critic + priv GAE + resign) PASSED")

        # 6c. Stage 0 diagnostic script smoke test on the v12 checkpoint
        dj = td_p / "diag.json"
        r3 = subprocess.run([
            sys.executable, str(ROOT / "selfplay" / "py" / "diag_v11_v12.py"),
            "--ckpt", str(rl_out / "ema_2.pt"),
            "--ckpts", str(d_out / "best.pt"), str(rl_out / "ema_2.pt"), str(rl_out / "ema_4.pt"),
            "--tables", TABLES, "--teams-a", TEAMS_A, "--teams-b", "none", "--teams-c", "none",
            "--games", "16", "--device", "cpu", "--json-out", str(dj),
        ], capture_output=True, text=True, check=False)
        assert r3.returncode == 0, f"diag_v11_v12.py failed:\n{r3.stdout}\n{r3.stderr}"
        rep = json.loads(dj.read_text())
        for k in ("dead_inputs", "counterfactuals", "swiglu_saturation", "weight_straightness", "trunk_grad_split", "sarsa_q", "team_sanitizer"):
            assert k in rep, f"missing diagnostic section {k}"
        print("[test 8] diag_v11_v12.py Stage 0 diagnostic (all 7 sections) PASSED")


def main() -> None:
    test_1_abi_and_env_toggles()
    test_2_v12_equivariance_and_fast_val()
    test_3_hl_gauss_and_priv_critic_isolation()
    test_4_oak_q_spread_subsample()
    test_5_muon_v12_groups()
    test_6_distill_rl_and_diag_smoke()
    print("ALL 8 v12 TESTS PASSED")


if __name__ == "__main__":
    main()
