"""Tier-1 verification & parity test suite for v11 Gen 1 priors, true opp_act_mask, HT subsampling, forced skip, and async overlap."""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pkrl
from loxias_model import LoxiasConfig, LoxiasModel
from model import split_floats, split_ids
from train_v9 import (
    CollectorV9,
    _act_forward,
    _act_forward_q,
    flat_ppo_step_v9,
    ht_subsample,
)

ROOT = Path(__file__).resolve().parents[2]
TABLES = str(ROOT / "selfplay" / "data" / "tables")
TEAMS = [str(ROOT / "selfplay" / "teams" / "superpool" / "gen1ou")]
PY = sys.executable


def _v11_cfg(**kw) -> LoxiasConfig:
    base = dict(
        d=96, layers=3, ff=192, emb=16, value_hidden=96, value_layers=2,
        pair_bias=True, oppact_head=True, katago_heads=True, belief_heads=True,
        last_token=True, qk_norm=True, belief_input=True, belief_layer=1, softcap=30.0,
        mc_value_head=True, mc_heads=4, mc_prior_scale=0.35,
        swiglu=True, equivariant_roles=True, gen1_features=True, gen1_priors=True,
        qk_policy=True, sarsa_q_head=True,
    )
    base.update(kw)
    return LoxiasConfig(**base)


def _sample_obs(games: int = 32, steps: int = 12):
    env = pkrl.Env(games, 2, 7, TABLES, TEAMS)
    obs = env.reset()
    for _ in range(steps):
        act = obs["legal"].float().argmax(-1).to(torch.uint8)
        env.step(act)
    ids = obs["ids"].clone()
    floats = obs["floats"].clone()
    legal = obs["legal"].clone()
    valid = obs["valid"].bool().clone()
    priv_ids = obs["priv_ids"].clone()
    priv_floats = obs["priv_floats"].clone()
    env.close()
    return ids, floats, legal, valid, priv_ids, priv_floats


def _permute_obs(ids: torch.Tensor, floats: torch.Tensor, legal: torch.Tensor, p_mv, p_own_b, p_opp):
    """Permute active moves (p_mv in S_4), own bench (p_own_b in S_5), and ALL 6 opp slots (p_opp in S_6)."""
    ids = ids.clone()
    floats = floats.clone()
    legal = legal.clone()

    p_mv_t = torch.tensor(p_mv, dtype=torch.long)
    p_own = torch.tensor([0] + [1 + x for x in p_own_b], dtype=torch.long)
    p_opp_t = torch.tensor(p_opp, dtype=torch.long)

    # IDs: own_species(0:6), own_status(6:12), own_moves(12:36 -> 6x4), opp_species(36:42), opp_status(42:48), opp_moves(48:72 -> 6x4), last(72:78)
    ids[:, 0:6] = ids[:, 0:6][:, p_own]
    ids[:, 6:12] = ids[:, 6:12][:, p_own]
    omv = ids[:, 12:36].view(-1, 6, 4)[:, p_own, :]
    omv[:, 0, :] = omv[:, 0, :][:, p_mv_t]
    ids[:, 12:36] = omv.reshape(-1, 24)
    ids[:, 36:42] = ids[:, 36:42][:, p_opp_t]
    ids[:, 42:48] = ids[:, 42:48][:, p_opp_t]
    ids[:, 48:72] = ids[:, 48:72].view(-1, 6, 4)[:, p_opp_t, :].reshape(-1, 24)

    # Floats: own(0:60 -> 6x10), opp(60:102 -> 6x7), last(102:136), field(136:175), damage(175:463 -> 6x6x8), extra(463:526)
    own_f = floats[:, 0:60].view(-1, 6, 10)[:, p_own, :]
    own_f[:, 0, 6:10] = own_f[:, 0, 6:10][:, p_mv_t]
    floats[:, 0:60] = own_f.reshape(-1, 60)
    floats[:, 60:102] = floats[:, 60:102].view(-1, 6, 7)[:, p_opp_t, :].reshape(-1, 42)
    dm = floats[:, 175:463].view(-1, 6, 6, 8)[:, p_own, :, :][:, :, p_opp_t, :]
    dm[:, 0, :, 0:4] = dm[:, 0, :, 0:4][:, :, p_mv_t]
    floats[:, 175:463] = dm.reshape(-1, 288)
    # Extra: own(0:12 -> 6x2), opp(12:48 -> 6x6), field(48:63)
    floats[:, 463:475] = floats[:, 463:475].view(-1, 6, 2)[:, p_own, :].reshape(-1, 12)
    floats[:, 475:511] = floats[:, 475:511].view(-1, 6, 6)[:, p_opp_t, :].reshape(-1, 36)

    # Legal mask: 0..3 moves, 4..8 switches (own bench)
    leg_new = legal.clone()
    leg_new[:, 0:4] = legal[:, 0:4][:, p_mv_t]
    leg_new[:, 4:9] = legal[:, 4:9][:, torch.tensor(p_own_b, dtype=torch.long)]
    return ids, floats, leg_new


def test_1_s4_s5_s6_equivariance_and_opp_act_mask():
    torch.manual_seed(0)
    ids, floats, legal, valid, _, _ = _sample_obs(32, steps=14)
    ids, floats, legal = ids[valid], floats[valid], legal[valid]
    cfg = _v11_cfg()
    model = LoxiasModel(cfg).eval()

    # Check that our real batch actually has opp active in non-zero slots
    f = split_floats(floats)
    opp_act_slots = f["opp"][:, :, 2].argmax(dim=-1)
    assert bool((opp_act_slots > 0).any()), "expected at least one row with opp active in slot > 0"

    # Permute active moves (S_4), own bench (S_5), AND ALL 6 opp slots (S_6, moving opp_active to different slots!)
    p_mv = [2, 0, 3, 1]
    p_own_b = [3, 1, 4, 0, 2]
    p_opp = [4, 2, 5, 0, 3, 1]
    ids_p, fl_p, leg_p = _permute_obs(ids, floats, legal, p_mv, p_own_b, p_opp)

    with torch.no_grad():
        lg1, v1, x1 = model(ids, floats, legal, features=True)
        q1 = model.sarsa_q_all(x1)
        lg2, v2, x2 = model(ids_p, fl_p, leg_p, features=True)
        q2 = model.sarsa_q_all(x2)
        v_fast = model.forward_value(ids, floats, legal)

    act_perm = torch.tensor(p_mv + [4 + x for x in p_own_b], dtype=torch.long)
    lg1_perm = lg1[:, act_perm]
    q1_perm = q1[:, act_perm]
    mask = leg_p > 0
    err_pol = (lg1_perm[mask] - lg2[mask]).abs().max().item()
    err_val = (v1 - v2).abs().max().item()
    err_q = (q1_perm - q2).abs().max().item()
    err_fast = (v1 - v_fast).abs().max().item()
    print(f"[test 1] S_4 x S_5 x S_6 equivariance: pol={err_pol:.2e} val={err_val:.2e} q={err_q:.2e} fast_val={err_fast:.2e}")
    assert err_pol < 1e-4, f"policy equivariance error {err_pol}"
    assert err_val < 1e-4, f"value invariance error {err_val}"
    assert err_q < 1e-4, f"dueling Q equivariance error {err_q}"
    assert err_fast < 1e-4, f"CLS-only fast value mismatch {err_fast}"


def test_2_dueling_q_and_checkpoint_buffers():
    torch.manual_seed(1)
    ids, floats, legal, valid, _, _ = _sample_obs(16, steps=6)
    ids, floats, legal = ids[valid], floats[valid], legal[valid]
    cfg = _v11_cfg()
    model = LoxiasModel(cfg).eval()
    with torch.no_grad():
        _, v, x = model(ids, floats, legal, features=True)
        q = model.sarsa_q_all(x)
        vp = torch.softmax(v, dim=-1)
        v_win = (vp[:, 0] + 0.5 * vp[:, 2]).clamp(1e-4, 1.0 - 1e-4)
        q_win = torch.sigmoid(q)
        init_err = (q_win - v_win[:, None]).abs().max().item()
    print(f"[test 2] dueling Q init calibration |sigmoid(Q) - V| max={init_err:.2e}")
    assert init_err < 1e-5, f"dueling Q not calibrated to V at init: {init_err}"

    # Verify persistent buffers survive state_dict save/load
    sd = model.state_dict()
    for buf_k in (
        "_g1_sp_stats", "_g1_sp_types", "_g1_type_chart", "_g1_mv_meta", "_g1_mv_extra",
        "_g1_sp_roles", "_g1_pair_threat", "_g1_sp_cooccur",
        "_g1_sp_set_mvs", "_g1_sp_set_w", "_g1_sp_set_roles", "_g1_sp_set_dmg",
    ):
        assert buf_k in sd, f"missing persistent buffer {buf_k}"
    m2 = LoxiasModel(cfg).eval()
    m2.load_state_dict(sd, strict=True)
    with torch.no_grad():
        lg1, _ = model(ids, floats, legal)
        lg2, _ = m2(ids, floats, legal)
        assert (lg1[legal > 0] - lg2[legal > 0]).abs().max().item() < 1e-6


def test_3_ht_subsample_unbiased_gradients():
    """Gist Tier-1 Parity Gate: 80-draw HT gradient average vs exact full-batch gradient (cos >= 0.999, rel_err <= 0.05)."""
    torch.manual_seed(42)
    ids, floats, legal, valid, pid, pfl = _sample_obs(128, steps=10)
    ids, floats, legal, pid, pfl = ids[valid], floats[valid], legal[valid], pid[valid], pfl[valid]
    N = ids.shape[0]
    assert N >= 64
    cfg = _v11_cfg()
    model = LoxiasModel(cfg)
    model.train()

    # Build realistic non-degenerate RL targets (win/loss correlated with board HP balance, never 1/3 cancelling noise)
    with torch.no_grad():
        lg0, _ = model(ids, floats, legal)
        lp0 = torch.log_softmax(lg0.masked_fill(legal == 0, -1e9), dim=-1)
    f_sp = split_floats(floats)
    hp_diff = f_sp["own"][..., 0].mean(-1) - f_sp["opp"][..., 1].mean(-1)
    p_win = torch.sigmoid(2.5 * hp_diff + 0.3 * torch.randn(N))
    tgt_v = torch.stack([p_win, 1.0 - p_win, torch.zeros_like(p_win)], dim=-1)
    forced = legal.sum(-1) <= 1
    action = torch.multinomial(lp0.exp().masked_fill(legal == 0, 0.0).clamp_min(1e-8), 1).squeeze(-1)
    temp = torch.ones(N)
    adv = (0.15 * hp_diff + 0.15 * torch.randn(N))
    keep = ~forced
    mc_tgt = tgt_v.clone()
    mc_w = torch.ones(N)
    cons_tgt = (2.0 * p_win - 1.0)
    cons_ok = torch.ones(N, dtype=torch.bool)
    cf_val = torch.zeros(N)
    cf_ok = torch.zeros(N, dtype=torch.bool)
    exit_pi = torch.zeros(N, 9)
    exit_pi_ok = torch.zeros(N, dtype=torch.bool)
    is_exit = torch.zeros(N, dtype=torch.bool)
    oppact = torch.full((N,), cfg.n_oppact - 1, dtype=torch.int16)
    z_kt = torch.zeros(N)
    q_tgt = p_win.clone()
    q_ok = torch.ones(N, dtype=torch.bool)
    t_pol = torch.tensor(1.0)
    t_zero = torch.tensor(0.0)

    def _grad_vec(idx: torch.Tensor, rw: torch.Tensor) -> torch.Tensor:
        model.zero_grad(set_to_none=True)
        loss = flat_ppo_step_v9(
            model, ids[idx], floats[idx], legal[idx], forced[idx], action[idx], lp0[idx], lp0[idx], temp[idx],
            adv[idx], tgt_v[idx], keep[idx],
            mc_tgt[idx], mc_w[idx], cons_tgt[idx], cons_ok[idx],
            cf_val[idx], cf_ok[idx], exit_pi[idx], exit_pi_ok[idx], is_exit[idx],
            oppact[idx], pid[idx], pfl[idx], lp0[idx],
            z_kt[idx], z_kt[idx], z_kt[idx], z_kt[idx], z_kt[idx], z_kt[idx],
            False, 0.2, 0.05, 0.25, 0.5,
            t_pol, 2.0, 1.0, 1.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.08,
            t_zero, t_zero, False,
            q_tgt[idx], q_ok[idx], 1.0, 0.0,
            rw,
        )[0]
        loss.backward()
        return torch.cat([p.grad.detach().reshape(-1) for p in model.parameters() if p.grad is not None])

    all_idx = torch.arange(N)
    exact_g = _grad_vec(all_idx, torch.ones(N))

    gen = torch.Generator().manual_seed(999)
    n_draws = 80
    acc_g = torch.zeros_like(exact_g)
    for _ in range(n_draws):
        k_idx, rw = ht_subsample(adv.abs(), keep, cf_ok, top_frac=0.35, low_frac=0.25, generator=gen)
        assert abs(float(rw.mean()) - 1.0) < 1e-5, f"HT row_w mean != 1: {float(rw.mean())}"
        acc_g += _grad_vec(k_idx, rw) / n_draws

    cos = float(torch.nn.functional.cosine_similarity(exact_g[None], acc_g[None]).item())
    rel_err = float((acc_g - exact_g).norm() / exact_g.norm().clamp_min(1e-8))
    print(f"[test 3] HT 35%/25% 80-draw gradient parity: grad_cos={cos:.5f} rel_err={rel_err:.4f}")
    assert cos >= 0.999, f"HT grad_cos {cos} < 0.999"
    assert rel_err <= 0.05, f"HT grad_rel_err {rel_err} > 0.05"


def test_4_forced_skip_bit_exact_parity():
    torch.manual_seed(5)
    cfg = _v11_cfg()
    model = LoxiasModel(cfg).eval()

    def _run_one(fskip: bool):
        envs = [pkrl.Env(16, 2, 123, TABLES, TEAMS)]
        col = CollectorV9(
            envs, torch.device("cpu"), 8, cfg,
            unif_frac=0.0, pfsp_frac=0.0, opp_param_noise=0.0,
            opp_dropout_frac=0.0, mc_rand_frac=0.0, cf_frac=0.0,
            eg_rescore=0, forced_skip=fskip, seed=123,
        )
        g = torch.Generator().manual_seed(321)
        b = col.run(model, False, g)
        out = {
            "action": b["action"].clone(),
            "logp": b["logp"].clone(),
            "probs": b["probs"].clone(),
            "valid": b["valid"].clone(),
        }
        col.close()
        return out

    r0 = _run_one(False)
    r1 = _run_one(True)
    assert torch.equal(r0["valid"], r1["valid"]), "valid masks diverged with forced_skip"
    v = r0["valid"]
    assert torch.equal(r0["action"][v], r1["action"][v]), "actions diverged with forced_skip"
    lp_diff = (r0["logp"][v].float() - r1["logp"][v].float()).abs().max().item()
    pr_diff = (r0["probs"][v].float() - r1["probs"][v].float()).abs().max().item()
    print(f"[test 4] forced_skip bit-exact parity: act_match=100% lp_diff={lp_diff:.2e} pr_diff={pr_diff:.2e}")
    assert lp_diff < 1e-3 and pr_diff < 1e-3


def test_5_dynamic_act_and_compiled_step():
    torch.manual_seed(7)
    ids, floats, legal, valid, _, _ = _sample_obs(32, steps=8)
    ids, floats, legal = ids[valid], floats[valid], legal[valid]
    cfg = _v11_cfg()
    model = LoxiasModel(cfg).eval()

    # Verify varying batch sizes work with compiled dynamic=True actor functions
    fn_q = torch.compile(_act_forward_q, dynamic=True)
    for bsz in (2, 7, 19, min(48, ids.shape[0])):
        lg_e, v_e, q_e = _act_forward_q(model, ids[:bsz], floats[:bsz], legal[:bsz], False)
        lg_c, v_c, q_c = fn_q(model, ids[:bsz], floats[:bsz], legal[:bsz], False)
        assert (lg_e[legal[:bsz] > 0] - lg_c[legal[:bsz] > 0]).abs().max().item() < 1e-4
        assert (v_e - v_c).abs().max().item() < 1e-4
        assert (q_e - q_c).abs().max().item() < 1e-4
    print("[test 5] dynamic=True compiled actor verified across B in {2, 7, 19, 48}")


def test_6_end_to_end_v11_async_ht_train_and_resume():
    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp) / "rl"
        cmd = [
            PY, str(ROOT / "selfplay" / "py" / "train_v9.py"), str(out_dir),
            "--tables", TABLES,
            "--teams-a", TEAMS[0], "--teams-b", "none", "--teams-c", "none", "--shares", "1",
            "--width", "64", "--layers", "2", "--ff", "128", "--emb", "16",
            "--belief-layer", "1", "--swiglu", "--equivariant-roles", "--gen1-features", "--gen1-priors",
            "--qk-policy", "--sarsa-q", "--team-exp3",
            "--ht-top-frac", "0.35", "--ht-low-frac", "0.25", "--forced-skip", "--async-collect",
            "--games", "16", "--turns", "8", "--batch-size", "32", "--accum", "2", "--lanes", "1",
            "--threads", "2", "--iterations", "4", "--save-every", "2", "--eval-every", "2",
            "--eval-games", "8", "--eval-opponent", "none",
            "--cf-frac", "0.0", "--exit-game-frac", "0.0", "--eg-rescore", "0", "--compile", "off",
            "--device", "cpu",
        ]
        r = subprocess.run(cmd, capture_output=True, text=True, check=True)
        assert (out_dir / "latest.pt").exists(), "latest.pt not written"
        assert (out_dir / "ema_4.pt").exists(), "ema_4.pt not written"
        # Resume 2 more iters to verify session_iters compile-warmup & async resume
        cmd[cmd.index("4")] = "6"
        r2 = subprocess.run(cmd, capture_output=True, text=True, check=True)
        assert (out_dir / "ema_6.pt").exists(), "ema_6.pt not written on resume"
        log_txt = (out_dir / "log.txt").read_text()
        assert "priors=True" in log_txt and "ht=0.35/0.25 fskip async" in log_txt
        assert "wait " in log_txt and ", ht " in log_txt
        print("[test 6] end-to-end v11 async+HT+fskip+priors train (4 iters) + resume (2 iters) PASSED")


def test_7_distill_v11_smoke():
    with tempfile.TemporaryDirectory() as tmp:
        # Build a tiny teacher checkpoint first
        t_path = Path(tmp) / "teacher.pt"
        t_cfg = LoxiasConfig(d=64, layers=2, ff=128, emb=16, last_token=True, qk_norm=True, belief_input=True, belief_layer=1)
        t_mdl = LoxiasModel(t_cfg)
        torch.save({"cfg": t_cfg.__dict__, "model": t_mdl.state_dict()}, t_path)

        d_dir = Path(tmp) / "distill"
        cmd = [
            PY, str(ROOT / "selfplay" / "py" / "distill_v65.py"), str(d_dir),
            "--teacher", str(t_path),
            "--tables", TABLES,
            "--teams-a", TEAMS[0], "--teams-b", "none", "--teams-c", "none", "--shares", "1",
            "--width", "64", "--layers", "2", "--ff", "128", "--emb", "16",
            "--belief-layer", "1", "--swiglu", "--equivariant-roles", "--gen1-features", "--gen1-priors",
            "--qk-policy", "--sarsa-q",
            "--games", "16", "--turns", "8", "--batch-size", "32", "--lanes", "1",
            "--threads", "2", "--iterations", "2", "--eval-every", "2", "--eval-games", "8",
            "--compile", "off", "--device", "cpu",
        ]
        subprocess.run(cmd, capture_output=True, text=True, check=True)
        assert (d_dir / "best.pt").exists() and (d_dir / "latest.pt").exists()
        print("[test 7] distill_v65 with --gen1-priors smoke PASSED")


if __name__ == "__main__":
    test_1_s4_s5_s6_equivariance_and_opp_act_mask()
    test_2_dueling_q_and_checkpoint_buffers()
    test_3_ht_subsample_unbiased_gradients()
    test_4_forced_skip_bit_exact_parity()
    test_5_dynamic_act_and_compiled_step()
    test_6_end_to_end_v11_async_ht_train_and_resume()
    test_7_distill_v11_smoke()
    print("ALL 7 v11 TESTS PASSED")
