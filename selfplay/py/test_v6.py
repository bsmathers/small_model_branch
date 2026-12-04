"""Comprehensive tests for v6 LoxiasModel (19th last-turn token + QK-Norm + belief heads),
distill_v6.py (Born-Again Muon distillation from v5), and train_v6.py (Clean v6 Muon PPO +
optional PrivCritic/SPO/PPG aux + deadlock-safe overlap + PFSP + recurrent anchor + resume).

    python selfplay/py/test_v6.py
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evaluate as evalmod  # noqa: E402
import muon as muonmod  # noqa: E402
from loxias_model import LoxiasConfig, LoxiasModel, belief_step_loss  # noqa: E402
from model import BOARD_FLOATS, DAMAGE_FLOATS, EXTRA_FLOATS, PrivCritic, count_parameters  # noqa: E402
from train_v6 import flat_aux_step_v6, flat_ppo_step_v6, train_priv_critic_epochs  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TABLES = str(ROOT / "selfplay" / "data" / "tables")
TEAMS = (str(ROOT / "duel" / "teamset"), str(ROOT / "selfplay" / "data" / "teams" / "hl_05_26" / "gen1ou"))
V1_MODEL = str(ROOT / "selfplay" / "models" / "selfplay_v1.pt")


def test_v6_model_arch_and_muon_split():
    torch.manual_seed(0)
    cfg = LoxiasConfig(last_token=True, qk_norm=True, belief_heads=True)
    m = LoxiasModel(cfg)
    n_params = count_parameters(m)
    assert 8_500_000 <= n_params <= 9_000_000, f"expected ~8.63M v6 params, got {n_params:,}"
    assert m.n_tokens == 19

    sm_cfg = LoxiasConfig(d=64, layers=2, ff=128, emb=16, value_hidden=64, value_layers=1,
                          last_token=True, qk_norm=True, belief_heads=True)
    sm = LoxiasModel(sm_cfg)
    groups = muonmod.split_muon_param_groups(sm, lr=3e-4, weight_decay=1e-4, muon_lr_ratio=1.0)
    muon_ids = {id(p) for g in groups if g["use_muon"] for p in g["params"]}
    assert id(sm.last_in.weight) in muon_ids
    assert id(sm.blocks[0].q_norm.weight) not in muon_ids
    assert id(sm.blocks[0].k_norm.weight) not in muon_ids
    assert id(sm.belief_species[1].weight) not in muon_ids
    assert id(sm.belief_moves[1].weight) not in muon_ids

    B = 8
    ids = torch.randint(0, 8, (B, 78), dtype=torch.int16)
    floats = torch.randn(B, BOARD_FLOATS + DAMAGE_FLOATS + EXTRA_FLOATS)
    legal = torch.ones(B, 9, dtype=torch.uint8)
    legal[:, 8] = 0
    priv_ids = torch.randint(0, 8, (B, 36), dtype=torch.int16)
    priv_floats = torch.rand(B, 18)

    sm.zero_grad(set_to_none=True)
    lg, val, feat = sm(ids, floats, legal, features=True)
    assert lg.shape == (B, 9) and val.shape == (B, 3) and feat.shape == (B, 19, 64)
    bel = belief_step_loss(sm, feat, ids, priv_ids, priv_floats)
    (lg[:, :8].sum() + val.sum() + bel).backward()
    assert float(sm.last_in.weight.grad.abs().sum()) > 0
    assert float(sm.blocks[0].q_norm.weight.grad.abs().sum()) > 0
    assert float(sm.blocks[0].k_norm.weight.grad.abs().sum()) > 0
    assert float(sm.belief_species[1].weight.grad.abs().sum()) > 0
    assert float(sm.belief_moves[1].weight.grad.abs().sum()) > 0

    with tempfile.TemporaryDirectory() as td:
        pt = os.path.join(td, "v6.pt")
        torch.save({"cfg": asdict(sm_cfg), "model": sm.state_dict()}, pt)
        loaded = evalmod.load_selfplay(pt, torch.device("cpu"))
        assert isinstance(loaded, LoxiasModel) and loaded.cfg.last_token and loaded.cfg.qk_norm
        v1 = evalmod.load_selfplay(V1_MODEL, torch.device("cpu"))
        r = evalmod.play(evalmod.SelfPlayPlayer(loaded), evalmod.SelfPlayPlayer(v1),
                         games=8, tables=TABLES, teams=TEAMS, threads=2, device=torch.device("cpu"))
        assert r["games"] == 8 and r["invalid_actions"] == 0
    print(f"1. v6 LoxiasModel ({n_params:,} params, 19 tokens, QK-Norm, belief, Muon split, eval compat): ok")


def test_priv_critic_zero_leak_and_spo():
    torch.manual_seed(1)
    cfg = LoxiasConfig(d=64, layers=2, ff=128, emb=16, value_hidden=64, value_layers=1,
                       last_token=True, qk_norm=True, belief_heads=True)
    m = LoxiasModel(cfg)
    critic = PrivCritic(cfg)
    c_opt = torch.optim.AdamW(critic.parameters(), lr=1e-3)

    B = 32
    ids = torch.randint(0, 8, (B, 78), dtype=torch.int16)
    floats = torch.randn(B, BOARD_FLOATS + DAMAGE_FLOATS + EXTRA_FLOATS)
    legal = torch.ones(B, 9, dtype=torch.uint8)
    priv_ids = torch.randint(0, 8, (B, 36), dtype=torch.int16)
    priv_floats = torch.rand(B, 18)
    oppact = torch.randint(0, cfg.n_oppact, (B,), dtype=torch.int16)
    tgt_c = torch.softmax(torch.randn(B, 3), -1)

    m.zero_grad(set_to_none=True)
    _, _, feat = m(ids, floats, legal, features=True)
    c_loss_1 = train_priv_critic_epochs(critic, c_opt, feat[:, 0], priv_ids, priv_floats, oppact, tgt_c,
                                        cfg.n_oppact, epochs=5, batch_size=16)
    c_loss_2 = train_priv_critic_epochs(critic, c_opt, feat[:, 0], priv_ids, priv_floats, oppact, tgt_c,
                                        cfg.n_oppact, epochs=5, batch_size=16)
    assert c_loss_2 < c_loss_1, f"PrivCritic did not decrease CE: {c_loss_1:.4f} -> {c_loss_2:.4f}"
    assert all(p.grad is None for p in m.parameters()), "PrivCritic leaked gradients into actor trunk!"

    action = torch.zeros(B, dtype=torch.long)
    adv = torch.ones(B) * 0.2
    keep = torch.ones(B, dtype=torch.bool)
    z = torch.zeros(B)
    z6 = torch.zeros(B, 6)
    with torch.no_grad():
        lg_cur, _ = m(ids, floats, legal)
        lp_cur = torch.log_softmax(lg_cur, -1).half()
        lp_old = lp_cur.float().clone()
        lp_old[:, 0] -= 1.0
        lp_old = lp_old.half()

    t0 = torch.tensor(0.0)
    t1 = torch.tensor(1.0)
    m.zero_grad(set_to_none=True)
    loss_ppo, *_ = flat_ppo_step_v6(
        m, ids, floats.half(), legal, action, lp_old, lp_cur, adv, tgt_c, keep, oppact,
        priv_ids, priv_floats.half(), lp_cur.float(), z6, z6, z6, z6, z, z,
        False, False, 0.2, 0.0, t0, t1, 0.0, True, 0.0, 0.0, 0.0, t0,
    )
    loss_ppo.backward()
    g_ppo = float(m.move_head[1].weight.grad.norm())

    m.zero_grad(set_to_none=True)
    loss_spo, *_ = flat_ppo_step_v6(
        m, ids, floats.half(), legal, action, lp_old, lp_cur, adv, tgt_c, keep, oppact,
        priv_ids, priv_floats.half(), lp_cur.float(), z6, z6, z6, z6, z, z,
        False, True, 0.2, 0.0, t0, t1, 0.0, True, 0.0, 0.0, 0.0, t0,
    )
    loss_spo.backward()
    g_spo = float(m.move_head[1].weight.grad.norm())
    assert g_ppo < 1e-6 and g_spo > 1e-3, f"expected PPO flat (g={g_ppo}) vs SPO restoring (g={g_spo})"

    al, av, ac = flat_aux_step_v6(
        m, ids, floats.half(), legal, torch.zeros(B, dtype=torch.bool), lp_cur, tgt_c, oppact,
        priv_ids, priv_floats.half(), z6, z6, z6, z6, z, z,
        False, 2.0, 0.1, 0.0, 0.05, 1.0,
    )
    assert float(ac) < 1e-3 and torch.isfinite(al)
    print(f"2. PrivCritic zero-leak ({c_loss_1:.3f}->{c_loss_2:.3f}) + SPO restoring pull (g_ppo={g_ppo:.1e}, g_spo={g_spo:.2e}) + PPG aux: ok")


def test_end_to_end_v6_cli_pipeline():
    py = sys.executable
    with tempfile.TemporaryDirectory() as td:
        v5_cfg = LoxiasConfig(d=64, layers=2, ff=128, emb=16, value_hidden=64, value_layers=1,
                              last_token=False, qk_norm=False, belief_heads=False)
        v5_teacher = LoxiasModel(v5_cfg)
        v5_pt = os.path.join(td, "v5_teacher.pt")
        torch.save({"cfg": asdict(v5_cfg), "model": v5_teacher.state_dict()}, v5_pt)

        d_out = os.path.join(td, "distill_v6")
        clean_out = os.path.join(td, "rl_v6_clean")
        max_out = os.path.join(td, "rl_v6_max")

        # 1) Born-Again Muon distill_v6 (18-token v5 -> 19-token v6 with QK-Norm + belief)
        cmd_d = [
            py, str(HERE / "distill_v6.py"), d_out,
            "--teacher", v5_pt,
            "--width", "64", "--layers", "2", "--ff", "128", "--emb", "16",
            "--optimizer", "muon", "--muon-lr-ratio", "1.5",
            "--games", "16", "--turns", "16", "--batch-size", "128",
            "--threads", "2", "--lanes", "1", "--compile", "off", "--device", "cpu",
            "--iterations", "2", "--oppact-weight", "0.10", "--katago-weight", "0.15", "--belief-weight", "0.05",
            "--dagger-start", "2", "--dagger-prob", "0.5", "--eval-every", "0",
            "--tables", TABLES, "--teams-a", TEAMS[0], "--teams-b", TEAMS[1],
        ]
        subprocess.run(cmd_d, check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        best_pt = os.path.join(d_out, "best.pt")
        loaded = evalmod.load_selfplay(best_pt, torch.device("cpu"))
        assert isinstance(loaded, LoxiasModel) and loaded.cfg.last_token and loaded.cfg.qk_norm and loaded.cfg.belief_heads

        # 2) Clean v6 (default --no-overlap): Muon + PPO + PFSP + recurrent v1 anchor + resume
        cmd_clean = [
            py, str(HERE / "train_v6.py"), clean_out,
            "--init", best_pt,
            "--games", "32", "--turns", "32", "--batch-size", "128", "--accum", "2",
            "--threads", "2", "--lanes", "1", "--compile", "off", "--device", "cpu",
            "--optimizer", "muon", "--policy-loss", "ppo", "--no-overlap",
            "--value-warmup", "1", "--no-priv-critic", "--aux-every", "0",
            "--anchor-iters", "2", "--mmd-kl", "0.005", "--mmd-ema", "0.9995",
            "--pool-frac", "0.50", "--pool-size", "4", "--pool-every", "1", "--pool-switch-every", "1",
            "--pool-anchor", f"v1=sp:{V1_MODEL}",
            "--eval-opponent", "none", "--eval-every", "0", "--save-every", "2",
            "--tables", TABLES, "--teams-a", TEAMS[0], "--teams-b", TEAMS[1],
            "--iterations", "5",
        ]
        subprocess.run(cmd_clean, check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        ck5 = torch.load(os.path.join(clean_out, "latest.pt"), map_location="cpu", weights_only=False)
        assert ck5["state"]["iteration"] == 5 and "priv_critic" not in ck5
        total_pool_games = sum(e["games"] for e in ck5["pool"]) + sum(e["games"] for e in ck5["pool_ext"])
        assert total_pool_games > 0, f"PFSP pool recorded 0 games: {ck5['pool']} {ck5['pool_ext']}"
        clean_log = Path(clean_out, "log.txt").read_text()
        assert "anchor(0.500)" in clean_log and "mmd(0.005)" in clean_log, clean_log
        for line in clean_log.splitlines():
            if "KL(s) " in line and "KL(i) " in line:
                kls = float(line.split("KL(s) ")[1].split()[0])
                kli = float(line.split("KL(i) ")[1].split()[0])
                assert kls <= kli + 2e-3, f"stale overlap backward KL detected: {line}"

        # Resume Clean v6 to iter 6
        cmd_clean[-1] = "6"
        subprocess.run(cmd_clean, check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        ck6 = torch.load(os.path.join(clean_out, "latest.pt"), map_location="cpu", weights_only=False)
        assert ck6["state"]["iteration"] == 6
        ema_loaded = evalmod.load_selfplay(os.path.join(clean_out, "ema_4.pt"), torch.device("cpu"))
        assert isinstance(ema_loaded, LoxiasModel) and not hasattr(ema_loaded, "critic")

        # 3) Optional extras path: SPO + PrivCritic + PPG aux + overlap past sync_until
        cmd_max = [
            py, str(HERE / "train_v6.py"), max_out,
            "--init", best_pt,
            "--games", "32", "--turns", "32", "--batch-size", "128", "--accum", "2",
            "--threads", "2", "--lanes", "1", "--compile", "off", "--device", "cpu",
            "--optimizer", "muon", "--policy-loss", "spo", "--overlap",
            "--value-warmup", "0", "--priv-critic", "--critic-warmup", "2", "--critic-epochs", "2",
            "--aux-every", "2", "--aux-clone-kl", "1.0",
            "--anchor-iters", "1", "--mmd-kl", "0.005", "--mmd-ema", "0.9995",
            "--pool-frac", "0.50", "--pool-size", "4", "--pool-every", "1", "--pool-switch-every", "1",
            "--pool-anchor", f"v1=sp:{V1_MODEL}",
            "--eval-opponent", "none", "--eval-every", "0", "--save-every", "2",
            "--tables", TABLES, "--teams-a", TEAMS[0], "--teams-b", TEAMS[1],
            "--iterations", "4",
        ]
        subprocess.run(cmd_max, check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        ckm = torch.load(os.path.join(max_out, "latest.pt"), map_location="cpu", weights_only=False)
        assert ckm["state"]["iteration"] == 4 and ckm["state"]["critic_iters"] == 4 and "priv_critic" in ckm
        max_log = Path(max_out, "log.txt").read_text()
        assert "aux(vce " in max_log and "* ent " in max_log, max_log
    print("3. end-to-end v6 CLI pipeline (Born-Again distill_v6 + Clean v6 overlap/resume + PrivCritic/SPO/PPG extras): ok")


def main():
    test_v6_model_arch_and_muon_split()
    test_priv_critic_zero_leak_and_spo()
    test_end_to_end_v6_cli_pipeline()
    print("ALL v6 tests passed")


if __name__ == "__main__":
    main()
