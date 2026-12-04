"""Comprehensive tests for v6 LoxiasModel (19th last-turn token + QK-Norm + belief heads),
distill_v6.py (Born-Again Muon distillation from v5), and train_v6.py (Muon SPO + PrivCritic +
unified 16-dim zero-bias dice+luck control variate + PPG aux pass + overlap PFSP + resume).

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
import luck as luckmod  # noqa: E402
import muon as muonmod  # noqa: E402
from loxias_model import LoxiasConfig, LoxiasModel, belief_step_loss  # noqa: E402
from model import BOARD_FLOATS, DAMAGE_FLOATS, EXTRA_FLOATS, PrivCritic, count_parameters  # noqa: E402
from train_selfplay import make_envs, targets  # noqa: E402
from train_v6 import (  # noqa: E402
    N_DICE_LUCK,
    StatelessCollectorV6,
    build_dice_luck_batch,
    flat_aux_step_v6,
    flat_ppo_step_v6,
    train_priv_critic_epochs,
)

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

    # Small model gradient & Muon split checks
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

    # Cross-architecture evaluate.py play (v6 19-token vs v1 SelfPlayModel)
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
    # Trunk must have strictly zero gradient from PrivCritic training (zero private info leak)
    assert all(p.grad is None for p in m.parameters()), "PrivCritic leaked gradients into actor trunk!"

    # Verify SPO provides smooth restoring pull beyond 1 + clip while PPO has zero gradient there
    action = torch.zeros(B, dtype=torch.long)
    adv = torch.ones(B) * 0.2
    keep = torch.ones(B, dtype=torch.bool)
    z = torch.zeros(B)
    z6 = torch.zeros(B, 6)
    with torch.no_grad():
        lg_cur, _ = m(ids, floats, legal)
        lp_cur = torch.log_softmax(lg_cur, -1).half()
        # Shift lp_old_a down by 1.0 -> ratio = exp(+1.0) = 2.72 > 1.2 (above PPO clip wall)
        lp_old = lp_cur.float().clone()
        lp_old[:, 0] -= 1.0
        lp_old = lp_old.half()

    m.zero_grad(set_to_none=True)
    loss_ppo, *_ = flat_ppo_step_v6(
        m, ids, floats.half(), legal, action, lp_old, lp_cur, adv, tgt_c, keep, oppact,
        priv_ids, priv_floats.half(), lp_cur, z6, z6, z6, z6, z, z,
        False, False, 0.2, 0.0, 0.0, 1.0, 0.0, True, 0.0, 0.0, 0.0, 0.0,
    )
    loss_ppo.backward()
    g_ppo = float(m.move_head[1].weight.grad.norm())

    m.zero_grad(set_to_none=True)
    loss_spo, *_ = flat_ppo_step_v6(
        m, ids, floats.half(), legal, action, lp_old, lp_cur, adv, tgt_c, keep, oppact,
        priv_ids, priv_floats.half(), lp_cur, z6, z6, z6, z6, z, z,
        False, True, 0.2, 0.0, 0.0, 1.0, 0.0, True, 0.0, 0.0, 0.0, 0.0,
    )
    loss_spo.backward()
    g_spo = float(m.move_head[1].weight.grad.norm())
    assert g_ppo < 1e-6 and g_spo > 1e-3, f"expected PPO flat (g={g_ppo}) vs SPO restoring (g={g_spo})"

    # Verify PPG aux step runs cleanly with near-zero cloning KL before update
    al, av, ac = flat_aux_step_v6(
        m, ids, floats.half(), legal, torch.zeros(B, dtype=torch.bool), lp_cur, tgt_c, oppact,
        priv_ids, priv_floats.half(), z6, z6, z6, z6, z, z,
        False, 2.0, 0.1, 0.0, 0.05, 1.0,
    )
    assert float(ac) < 1e-3 and torch.isfinite(al)
    print(f"2. PrivCritic zero-leak ({c_loss_1:.3f}->{c_loss_2:.3f}) + SPO restoring pull (g_ppo={g_ppo:.1e}, g_spo={g_spo:.2e}) + PPG aux: ok")


def test_dice_luck_zero_bias_real_libpkrl():
    torch.manual_seed(2)
    cfg = LoxiasConfig(d=64, layers=2, ff=128, emb=16, value_hidden=64, value_layers=1,
                       last_token=True, qk_norm=True, belief_heads=True)
    m = LoxiasModel(cfg).eval()
    critic = PrivCritic(cfg).eval()
    envs = make_envs(64, 2, 7, TABLES, TEAMS, lanes=1, share_a=0.5, max_turns=400)
    try:
        col = StatelessCollectorV6(envs, torch.device("cpu"), turns=32, cfg=cfg,
                                   collect_priv=True, use_critic=True, dice_luck_k=2, seed=7)
        gen = torch.Generator().manual_seed(7)
        b = col.run(m, False, gen, critic=critic)
        D = build_dice_luck_batch(b)
        diff = D["x"] - D["xbar"]
        n = diff.shape[0]
        assert n > 1000 and diff.shape[1] == N_DICE_LUCK
        mean = diff.mean(0)
        se = diff.std(0) / (n ** 0.5)
        active = diff.std(0) > 1e-6
        z = (mean[active].abs() / se[active]).max().item()
        assert z < 4.5, f"control variate mean biased! max_z={z:.2f}, means={mean.tolist()}"
        # Verify value-delta dim (index 14) actually captures non-zero transition RNG variance
        z1_std = float(diff[:, luckmod.N_OUT_HP].std())
        assert z1_std > 1e-4, f"expected non-zero dice value variance, got {z1_std}"
        # Verify LuckCorrector fits cleanly on this 16-dim batch
        lc = luckmod.LuckCorrector(cfg.d, cfg.n_moves, torch.device("cpu"), warmup=1, n_out=N_DICE_LUCK, seed=7)
        delta, _ = targets(b, col.boot, 0.0, 0.8, probs_key="probs")
        lc.fit(delta, D)
        assert lc.fitted == 1
        print(f"3. 16-dim Dice+Luck zero-bias on {n:,} real libpkrl transitions (max_z={z:.2f}, z1_std={z1_std:.4f}): ok")
    finally:
        for e in envs:
            e.close()


def test_end_to_end_v6_cli_pipeline():
    py = sys.executable
    with tempfile.TemporaryDirectory() as td:
        # Create a small 18-token v5 teacher checkpoint to test Born-Again v5 -> v6 distillation!
        v5_cfg = LoxiasConfig(d=64, layers=2, ff=128, emb=16, value_hidden=64, value_layers=1,
                              last_token=False, qk_norm=False, belief_heads=False)
        v5_teacher = LoxiasModel(v5_cfg)
        v5_pt = os.path.join(td, "v5_teacher.pt")
        torch.save({"cfg": asdict(v5_cfg), "model": v5_teacher.state_dict()}, v5_pt)

        d_out = os.path.join(td, "distill_v6")
        r_out = os.path.join(td, "rl_v6")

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
        assert os.path.exists(best_pt) and os.path.exists(os.path.join(d_out, "latest.pt"))
        loaded = evalmod.load_selfplay(best_pt, torch.device("cpu"))
        assert isinstance(loaded, LoxiasModel) and loaded.cfg.last_token and loaded.cfg.qk_norm and loaded.cfg.belief_heads

        # 2) train_v6.py: Muon + SPO + PrivCritic + Dice+Luck(K=2) + PPG Aux + overlap + PFSP + recurrent anchor
        cmd_r = [
            py, str(HERE / "train_v6.py"), r_out,
            "--init", best_pt,
            "--games", "32", "--turns", "32", "--batch-size", "128", "--accum", "2",
            "--threads", "2", "--lanes", "1", "--compile", "off", "--device", "cpu",
            "--optimizer", "muon", "--policy-loss", "spo", "--overlap",
            "--value-warmup", "0", "--value-weight", "2.0", "--value-trunk-scale", "0.5",
            "--oppact-weight", "0.10", "--katago-weight", "0.12", "--belief-weight", "0.05",
            "--priv-critic", "--critic-warmup", "2", "--critic-epochs", "2",
            "--dice-luck-k", "2", "--luck-warmup", "2",
            "--aux-every", "2", "--aux-clone-kl", "1.0",
            "--anchor-iters", "1", "--anchor-start", "0.5", "--anchor-end", "0.005",
            "--mmd-kl", "0.005", "--mmd-ema", "0.9995", "--target-entropy", "0.24",
            "--pool-frac", "0.50", "--pool-size", "4", "--pool-every", "1", "--pool-switch-every", "1",
            "--pool-anchor", f"v1=sp:{V1_MODEL}",
            "--eval-opponent", "none", "--eval-every", "0", "--save-every", "2",
            "--tables", TABLES, "--teams-a", TEAMS[0], "--teams-b", TEAMS[1],
            "--iterations", "4",
        ]
        subprocess.run(cmd_r, check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        ck4 = torch.load(os.path.join(r_out, "latest.pt"), map_location="cpu", weights_only=False)
        assert ck4["state"]["iteration"] == 4 and ck4["state"]["critic_iters"] == 4
        assert "priv_critic" in ck4 and "luck" in ck4 and "pool" in ck4 and "pool_ext" in ck4
        assert ck4["luck"]["fitted"] == 4
        total_pool_games = sum(e["games"] for e in ck4["pool"]) + sum(e["games"] for e in ck4["pool_ext"])
        assert total_pool_games > 0, f"PFSP pool recorded 0 games: {ck4['pool']} {ck4['pool_ext']}"

        log_txt = Path(r_out, "log.txt").read_text()
        assert "anchor(0.500)" in log_txt and "mmd(0.005)" in log_txt, log_txt
        assert "aux(vce " in log_txt, f"PPG aux pass did not run:\n{log_txt}"
        assert "luck r=" in log_txt, f"LuckCorrector did not activate:\n{log_txt}"
        assert "* ent " in log_txt, f"PrivCritic did not activate after warmup:\n{log_txt}"
        for line in log_txt.splitlines():
            if "KL(s) " in line and "KL(i) " in line:
                kls = float(line.split("KL(s) ")[1].split()[0])
                kli = float(line.split("KL(i) ")[1].split()[0])
                assert kls <= kli + 2e-3, f"stale overlap backward KL detected: {line}"

        # 3) Resume to iter 5 cleanly (verifies PrivCritic + LuckCorrector + Muon + PFSP state restoration)
        cmd_r[-1] = "5"
        subprocess.run(cmd_r, check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        ck5 = torch.load(os.path.join(r_out, "latest.pt"), map_location="cpu", weights_only=False)
        assert ck5["state"]["iteration"] == 5 and ck5["state"]["critic_iters"] == 5 and ck5["luck"]["fitted"] == 5
        # Verify saved ema checkpoint is pure public LoxiasModel loadable by evaluate.py
        ema_loaded = evalmod.load_selfplay(os.path.join(r_out, "ema_4.pt"), torch.device("cpu"))
        assert isinstance(ema_loaded, LoxiasModel) and not hasattr(ema_loaded, "critic")
        # 4) Verify default Clean v6 path (Muon + PPO + --no-priv-critic + --dice-luck-k 1 + --aux-every 0)
        clean_out = os.path.join(td, "rl_v6_clean")
        cmd_clean = [
            py, str(HERE / "train_v6.py"), clean_out,
            "--init", best_pt,
            "--games", "32", "--turns", "32", "--batch-size", "128", "--accum", "2",
            "--threads", "2", "--lanes", "1", "--compile", "off", "--device", "cpu",
            "--optimizer", "muon", "--policy-loss", "ppo", "--overlap",
            "--value-warmup", "0", "--no-priv-critic", "--dice-luck-k", "1", "--luck-warmup", "1",
            "--aux-every", "0", "--pool-frac", "0.50", "--pool-size", "4", "--pool-every", "1", "--pool-switch-every", "1",
            "--pool-anchor", f"v1=sp:{V1_MODEL}",
            "--eval-opponent", "none", "--eval-every", "0", "--save-every", "2",
            "--tables", TABLES, "--teams-a", TEAMS[0], "--teams-b", TEAMS[1],
            "--iterations", "3",
        ]
        subprocess.run(cmd_clean, check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        ck_c = torch.load(os.path.join(clean_out, "latest.pt"), map_location="cpu", weights_only=False)
        assert ck_c["state"]["iteration"] == 3 and "priv_critic" not in ck_c and ck_c["luck"]["fitted"] == 3
        clean_log = Path(clean_out, "log.txt").read_text()
        assert "luck r=" in clean_log and "aux(" not in clean_log and "crit " not in clean_log, clean_log
    print("4. end-to-end v6 CLI pipeline (Born-Again distill_v6 + Clean v6 + Maximal v6 + resume): ok")


def main():
    test_v6_model_arch_and_muon_split()
    test_priv_critic_zero_leak_and_spo()
    test_dice_luck_zero_bias_real_libpkrl()
    test_end_to_end_v6_cli_pipeline()
    print("ALL v6 tests passed")


if __name__ == "__main__":
    main()
