"""Tests for LoxiasModel (~8.47M stateless Transformer), Muon split, evaluate.py compatibility,
distill_v5.py, and train_v5.py (Anchored PPO -> Continuous MMD magnet + async overlap + resume).

    python selfplay/py/test_v5.py
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evaluate as evalmod  # noqa: E402
import muon as muonmod  # noqa: E402
import train_selfplay as ts  # noqa: E402
from loxias_model import LoxiasConfig, LoxiasModel  # noqa: E402
from model import BOARD_FLOATS, DAMAGE_FLOATS, EXTRA_FLOATS, SelfPlayModel, Config, count_parameters, katago_step_loss, katago_targets  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TABLES = str(ROOT / "selfplay" / "data" / "tables")
TEAMS = (str(ROOT / "duel" / "teamset"), str(ROOT / "selfplay" / "data" / "teams" / "hl_05_26" / "gen1ou"))
V1_MODEL = str(ROOT / "selfplay" / "models" / "selfplay_v1.pt")


def test_loxias_model_and_trunk_scale():
    torch.manual_seed(0)
    cfg = LoxiasConfig()
    m = LoxiasModel(cfg)
    n_params = count_parameters(m)
    assert 7_500_000 <= n_params <= 9_000_000, f"expected ~8-8.5M params, got {n_params:,}"

    # Verify forward, pair_bias grad, move/switch/value/oppact/katago outputs & value_trunk_scale
    sm = LoxiasModel(LoxiasConfig(d=64, layers=2, ff=128, emb=16, value_hidden=64, value_layers=1))
    B = 8
    ids = torch.randint(0, 8, (B, 78), dtype=torch.int16)
    floats = torch.randn(B, BOARD_FLOATS + DAMAGE_FLOATS + EXTRA_FLOATS)
    legal = torch.ones(B, 9, dtype=torch.uint8)
    legal[:, 8] = 0

    sm.value_trunk_scale = 1.0
    sm.zero_grad(set_to_none=True)
    logits, val, x = sm(ids, floats, legal, features=True)
    assert logits.shape == (B, 9) and val.shape == (B, 3) and x.shape == (B, 18, 64)
    assert torch.isneginf(logits[:, 8]).all() and torch.isfinite(logits[:, :8]).all()
    val.sum().backward()
    g_trunk_full = float(sm.blocks[0].ff1.weight.grad.norm())
    g_head_full = float(sm.value_head[-1].weight.grad.norm())

    sm.value_trunk_scale = 0.25
    sm.zero_grad(set_to_none=True)
    _, val2, _ = sm(ids, floats, legal, features=True)
    val2.sum().backward()
    g_trunk_scaled = float(sm.blocks[0].ff1.weight.grad.norm())
    g_head_scaled = float(sm.value_head[-1].weight.grad.norm())
    assert abs(g_trunk_scaled / max(g_trunk_full, 1e-9) - 0.25) < 1e-4, (g_trunk_scaled, g_trunk_full)
    assert abs(g_head_scaled / max(g_head_full, 1e-9) - 1.0) < 1e-4, (g_head_scaled, g_head_full)

    # Check pair_bias and policy heads get gradients
    sm.zero_grad(set_to_none=True)
    lg, v, feat = sm(ids, floats, legal, features=True)
    (lg[:, :8].sum() + v.sum() + sm.oppact(feat[:, 0]).sum()).backward()
    assert float(sm.pair_bias.weight.grad.abs().sum()) > 0
    assert float(sm.move_head[1].weight.grad.abs().sum()) > 0
    assert float(sm.switch_head[1].weight.grad.abs().sum()) > 0
    print(f"1. LoxiasModel ({n_params:,} params, value_trunk_scale exact, pair_bias/move/switch/oppact grads): ok")


def test_muon_split_and_evaluate_compat():
    torch.manual_seed(1)
    cfg = LoxiasConfig(d=64, layers=2, ff=128, emb=16, value_hidden=64, value_layers=1)
    m = LoxiasModel(cfg)
    groups = muonmod.split_muon_param_groups(m, lr=3e-4, weight_decay=1e-4, muon_lr_ratio=1.5)
    muon_ids = {id(p) for g in groups if g["use_muon"] for p in g["params"]}
    qkv_ids = {id(p) for g in groups if g.get("split_qkv") for p in g["params"]}
    assert id(m.blocks[0].qkv.weight) in qkv_ids
    assert id(m.blocks[0].ff1.weight) in muon_ids
    assert id(m.move_in.weight) in muon_ids
    assert id(m.move_head[1].weight) not in muon_ids
    assert id(m.switch_head[1].weight) not in muon_ids
    assert id(m.pair_bias.weight) not in muon_ids
    assert id(m.value_head[-1].weight) not in muon_ids
    assert id(m.oppact[1].weight) not in muon_ids
    assert id(m.katago_own[1].weight) not in muon_ids

    # Save checkpoint -> load via evaluate.load_selfplay -> play 8 games vs v1 SelfPlayModel!
    with tempfile.TemporaryDirectory() as td:
        pt = os.path.join(td, "lox.pt")
        torch.save({"cfg": asdict(cfg), "model": m.state_dict()}, pt)
        loaded = evalmod.load_selfplay(pt, torch.device("cpu"))
        assert isinstance(loaded, LoxiasModel)
        v1 = evalmod.load_selfplay(V1_MODEL, torch.device("cpu"))
        r = evalmod.play(evalmod.SelfPlayPlayer(loaded), evalmod.SelfPlayPlayer(v1),
                         games=8, tables=TABLES, teams=TEAMS, threads=2, device=torch.device("cpu"))
        assert r["games"] == 8 and r["invalid_actions"] == 0
    print("2. MuonAdamW parameter split + evaluate.py cross-architecture play (Loxias vs SelfPlayModel): ok")


def test_throughput_comparison():
    torch.manual_seed(2)
    B = 128
    ids = torch.randint(0, 8, (B, 78), dtype=torch.int16)
    floats = torch.randn(B, BOARD_FLOATS + DAMAGE_FLOATS + EXTRA_FLOATS)
    events = torch.zeros(B, 16, 12, dtype=torch.uint8)
    n_events = torch.full((B,), 8, dtype=torch.uint8)
    legal = torch.ones(B, 9, dtype=torch.uint8)
    h = torch.zeros(B, 288)

    v4 = SelfPlayModel(Config(d=288, layers=7, ff=864, emb=32, damage_matrix=True, extra_features=True,
                              gated_memory=True, new_value_head=True, value_layers=3)).eval()
    v5 = LoxiasModel(LoxiasConfig()).eval()
    with torch.no_grad():
        # Warmup
        v4.step(ids, floats, events, n_events, legal, h)
        v5(ids, floats, legal)
        t0 = time.time()
        for _ in range(5):
            v4.step(ids, floats, events, n_events, legal, h)
        dt_v4 = time.time() - t0
        t0 = time.time()
        for _ in range(5):
            v5(ids, floats, legal)
        dt_v5 = time.time() - t0
    print(f"3. CPU forward benchmark (B={B}x5): v4_recurrent ({count_parameters(v4)/1e6:.2f}M) {dt_v4:.3f}s vs "
          f"v5_loxias ({count_parameters(v5)/1e6:.2f}M) {dt_v5:.3f}s ({dt_v4 / max(dt_v5, 1e-6):.2f}x faster per step before BPTT removal)")


def test_end_to_end_v5_cli_smoke():
    py = sys.executable
    with tempfile.TemporaryDirectory() as td:
        d_out = os.path.join(td, "distill_v5")
        r_out = os.path.join(td, "rl_v5")
        # 1) distill_v5.py from recurrent V1_MODEL -> LoxiasModel (Muon + KataGo + oppact)
        cmd_d = [
            py, str(HERE / "distill_v5.py"), d_out,
            "--teacher", V1_MODEL,
            "--width", "64", "--layers", "2", "--ff", "128", "--emb", "16",
            "--optimizer", "muon", "--muon-lr-ratio", "1.5",
            "--games", "16", "--turns", "16", "--batch-size", "128",
            "--threads", "2", "--lanes", "1", "--compile", "off", "--device", "cpu",
            "--iterations", "2", "--oppact-weight", "0.10", "--katago-weight", "0.15",
            "--dagger-start", "2", "--dagger-prob", "0.5", "--eval-every", "0",
            "--tables", TABLES, "--teams-a", TEAMS[0], "--teams-b", TEAMS[1],
        ]
        subprocess.run(cmd_d, check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        best_pt = os.path.join(d_out, "best.pt")
        assert os.path.exists(best_pt) and os.path.exists(os.path.join(d_out, "latest.pt"))
        loaded = evalmod.load_selfplay(best_pt, torch.device("cpu"))
        assert isinstance(loaded, LoxiasModel) and loaded.cfg.oppact_head and loaded.cfg.katago_heads

        # 2) train_v5.py: iter 1 = Phase 1 Anchored PPO, iter 2 = Phase 2 Continuous MMD slow-EMA, with --overlap + PFSP pool!
        cmd_r = [
            py, str(HERE / "train_v5.py"), r_out,
            "--init", best_pt,
            "--games", "16", "--turns", "16", "--batch-size", "128", "--accum", "2",
            "--threads", "2", "--lanes", "1", "--compile", "off", "--device", "cpu",
            "--optimizer", "adamw", "--overlap",
            "--value-warmup", "0", "--value-weight", "2.0", "--value-trunk-scale", "0.25",
            "--oppact-weight", "0.10", "--katago-weight", "0.12",
            "--anchor-iters", "1", "--anchor-start", "1.0", "--anchor-end", "0.02",
            "--mmd-kl", "0.02", "--target-entropy", "0.36",
            "--pool-frac", "0.25", "--pool-size", "4", "--pool-every", "1",
            "--eval-opponent", "none", "--eval-every", "0", "--save-every", "1",
            "--tables", TABLES, "--teams-a", TEAMS[0], "--teams-b", TEAMS[1],
            "--iterations", "2",
        ]
        subprocess.run(cmd_r, check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        ck2 = torch.load(os.path.join(r_out, "latest.pt"), map_location="cpu", weights_only=False)
        assert ck2["state"]["iteration"] == 2 and "anchor" in ck2 and "pool" in ck2 and "0.9999" in ck2["ema_extra"]
        log_txt = Path(r_out, "log.txt").read_text()
        assert "anchor(1.000)" in log_txt and "mmd(0.020)" in log_txt, log_txt
        for line in log_txt.splitlines():
            if "KL(s) " in line:
                kls = float(line.split("KL(s) ")[1].split()[0])
                assert kls < 0.05, f"unexpected KL(s) spike under --overlap: {line}"

        # 3) Resume to iter 3 switching adamw -> muon cleanly!
        cmd_r_muon = [("muon" if i > 0 and cmd_r[i - 1] == "--optimizer" else x) for i, x in enumerate(cmd_r)]
        cmd_r_muon[-1] = "3"
        subprocess.run(cmd_r_muon, check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        ck3 = torch.load(os.path.join(r_out, "latest.pt"), map_location="cpu", weights_only=False)
        assert ck3["state"]["iteration"] == 3 and len(ck3["pool"]) >= 3
    print("4. end-to-end CLI smoke test (distill_v5 + train_v5 Anchored->MMD + overlap + AdamW->Muon resume): ok")


def main():
    test_loxias_model_and_trunk_scale()
    test_muon_split_and_evaluate_compat()
    test_throughput_comparison()
    test_end_to_end_v5_cli_smoke()
    print("ALL v5 Loxias tests passed")


if __name__ == "__main__":
    main()
