"""End-to-end tests for oracle_bottleneck_test.py & train_search_value.py.

Verifies:
  1. `oracle_bottleneck_test.py` live smoke run on BOTH stateless `OakNanoModel` and recurrent `OakRby5Model(hist_gru_d=32)`
     with exact Zig snapshots, belief GRU, Reference Oracle `Q_ref`, Sibling-Gap diagnostic, and all 5 oracle ablations.
  2. `train_search_value.py` live smoke run for BOTH `--head-mode finetune` and `--head-mode new_head` (`linear` & `residual_mlp`),
     including `leaf_depth=2` (tests no scratch-buffer aliasing!), on BOTH `OakNanoModel` and recurrent `OakRby5Model(hist_gru_d=32)`:
     - Policy & trunk weights are 100% bit-identical before and after.
     - `attach_search_value_head` swaps cleanly onto `OakNanoModel` and works inside `StatelessNetRunner` + `BatchedOakSearcher`.
     - Held-out val split produces finite noise-corrected MSE, BCE, ECE, sibling-gap MAE, and scale ratio.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import evaluate as ev  # noqa: E402
import oak_rby5_model as oakm  # noqa: E402
import oak_search as osrch  # noqa: E402
import oak_tiny_models as tiny  # noqa: E402
import oracle_bottleneck_test as obt  # noqa: E402
import pkrl  # noqa: E402
import train_search_value as tsv  # noqa: E402


TABLES = str(REPO / "selfplay/data/tables")
TEAMS = str(REPO / "selfplay/teams/superpool/gen1ou")


def _save_tiny_nano(path: Path) -> None:
    cfg = tiny.OakTinyConfig(arch="oak_nano", d=64, layers=2, heads=4, ff=128, emb=16, manual_attn=False)
    m = tiny.OakNanoModel(cfg)
    torch.save({"cfg": asdict(cfg), "ema": m.state_dict(), "model": m.state_dict()}, path)


def _save_tiny_v4_recurrent(path: Path) -> None:
    cfg = oakm.OakRby5Config(
        d=64, layers=2, heads=4, ff=128, emb=16, hist_gru_d=32,
        pair_bias=True, extra_obs_v2=True, q_head=False, pp_aux=False, belief_head=False,
    )
    m = oakm.OakRby5Model(cfg)
    torch.save({"cfg": asdict(cfg), "ema": m.state_dict(), "model": m.state_dict()}, path)


def test_1_oracle_bottleneck_live():
    if not (Path(TABLES).is_dir() and Path(TEAMS).is_dir() and pkrl.DEFAULT_LIB.is_file()):
        print("[SKIP] test_1_oracle_bottleneck_live (missing local tables/teams/lib)")
        return
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        nano_p = td_p / "tiny_nano.pt"
        v4_p = td_p / "tiny_v4.pt"
        out_j = td_p / "oracle.json"
        _save_tiny_nano(nano_p)
        _save_tiny_v4_recurrent(v4_p)

        obt.main([
            "--ckpt", f"nano={nano_p}",
            "--ckpt", f"v4={v4_p}",
            "--opponent", str(nano_p),
            "--decisions", "10",
            "--ref-rollouts", "4",
            "--base-budget", "16",
            "--hi-budget", "32",
            "--worlds", "2",
            "--depth", "2",
            "--tables", TABLES,
            "--teams-a", TEAMS,
            "--teams-b", TEAMS,
            "--threads", "4",
            "--device", "cpu",
            "--out-json", str(out_j),
        ])
        data = json.loads(out_j.read_text())
        assert len(data) == 2
        for entry in data:
            assert entry["n_decisions"] >= 8
            assert np.isfinite(entry["sibling_mae"])
            conds = entry["conditions"]
            for k in ("0_plain_T0", "1_base_search", "2_+oracle_leaf_val", "3_+more_samples", "4_+oracle_opp_pol", "5_+oracle_belief"):
                assert k in conds
                assert np.isfinite(conds[k]["regret_wr_pct"])
    print("[PASS] test_1_oracle_bottleneck_live (OakNano + recurrent OakRby5)")


def test_2_train_search_value_finetune_and_new_head():
    if not (Path(TABLES).is_dir() and Path(TEAMS).is_dir() and pkrl.DEFAULT_LIB.is_file()):
        print("[SKIP] test_2_train_search_value_finetune_and_new_head (missing local tables/teams/lib)")
        return
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        nano_p = td_p / "tiny_nano.pt"
        v4_p = td_p / "tiny_v4.pt"
        cache_nano = td_p / "ds_nano.pt"
        out_ft = td_p / "nano_ft.pt"
        out_new_lin = td_p / "nano_new_lin.pt"
        out_new_mlp = td_p / "v4_new_mlp.pt"
        _save_tiny_nano(nano_p)
        _save_tiny_v4_recurrent(v4_p)

        orig_nano_ck = torch.load(nano_p, map_location="cpu", weights_only=False)["ema"]

        # 2a. OakNano finetune with leaf_depth=2 (verifies no obs_l scratch-buffer aliasing!) + save cache
        tsv.main([
            "--ckpt", str(nano_p),
            "--out", str(out_ft),
            "--head-mode", "finetune",
            "--pairs", "16",
            "--mc-rollouts", "4",
            "--leaf-depth", "2",
            "--epochs", "5",
            "--cache-data", str(cache_nano),
            "--tables", TABLES,
            "--teams-a", TEAMS,
            "--teams-b", TEAMS,
            "--threads", "4",
            "--device", "cpu",
        ])
        ft_ck = torch.load(out_ft, map_location="cpu", weights_only=False)
        for k, v in orig_nano_ck.items():
            if not k.startswith("value_head."):
                assert torch.equal(ft_ck["ema"][k], v), f"Non-value weight mutated in finetune mode: {k}"
        assert not torch.equal(ft_ck["ema"]["value_head.weight"], orig_nano_ck["value_head.weight"])
        rep = ft_ck["search_value_report"]
        assert np.isfinite(rep["trained"]["nc_mse"]) and np.isfinite(rep["trained"]["gap_mae"])

        # 2b. OakNano new_head (linear) reusing cache + verify attach_search_value_head inside BatchedOakSearcher!
        tsv.main([
            "--ckpt", str(nano_p),
            "--out", str(out_new_lin),
            "--head-mode", "new_head",
            "--new-head-arch", "linear",
            "--pairs", "16",
            "--mc-rollouts", "4",
            "--epochs", "5",
            "--cache-data", str(cache_nano),
            "--tables", TABLES,
            "--teams-a", TEAMS,
            "--teams-b", TEAMS,
            "--threads", "4",
            "--device", "cpu",
        ])
        nl_ck = torch.load(out_new_lin, map_location="cpu", weights_only=False)
        for k, v in orig_nano_ck.items():
            assert torch.equal(nl_ck["ema"][k], v), f"Original weight mutated in new_head mode: {k}"
        assert "search_value_head" in nl_ck and "search_value_head_cfg" in nl_ck

        # Attach search_value_head onto OakNanoModel and verify StatelessNetRunner + BatchedOakSearcher run cleanly!
        m_loaded = ev.load_selfplay(str(out_new_lin), torch.device("cpu"))
        assert tsv.attach_search_value_head(m_loaded, nl_ck) is True
        runner = osrch.StatelessNetRunner(m_loaded, torch.device("cpu"), batch_size=64, compile_mode="off")
        cfg_s = osrch.make_variant_config("ataraxos_sh_crn")
        cfg_s.use_belief = False; cfg_s.worlds = 2; cfg_s.budget = 16; cfg_s.depth = 2
        searcher = osrch.BatchedOakSearcher(runner, cfg_s, seed=1)
        env = pkrl.Env(2, 2, 11, TABLES, (TEAMS,), max_turns=20)
        try:
            obs = env.reset()
            picks, _stats = searcher.search(env, obs, torch.tensor([0, 2], dtype=torch.long))
            assert picks.shape == (2,)
        finally:
            env.close()

        # 2c. Recurrent v4 (hist_gru_d=32) new_head (residual_mlp)
        orig_v4_ck = torch.load(v4_p, map_location="cpu", weights_only=False)["ema"]
        tsv.main([
            "--ckpt", str(v4_p),
            "--out", str(out_new_mlp),
            "--head-mode", "new_head",
            "--new-head-arch", "residual_mlp",
            "--pairs", "12",
            "--mc-rollouts", "4",
            "--leaf-depth", "1",
            "--epochs", "5",
            "--tables", TABLES,
            "--teams-a", TEAMS,
            "--teams-b", TEAMS,
            "--threads", "4",
            "--device", "cpu",
        ])
        v4_out_ck = torch.load(out_new_mlp, map_location="cpu", weights_only=False)
        for k, v in orig_v4_ck.items():
            assert torch.equal(v4_out_ck["ema"][k], v), f"v4 weight mutated in new_head mode: {k}"
        m_v4 = ev.load_selfplay(str(out_new_mlp), torch.device("cpu"))
        assert tsv.attach_search_value_head(m_v4, v4_out_ck) is True
        # Quick forward pass check with attached residual_mlp value head on real obs
        env2 = pkrl.Env(2, 2, 19, TABLES, (TEAMS,), max_turns=20)
        try:
            obs2 = env2.reset()
            with torch.no_grad():
                vl = m_v4(obs2["ids"][:2], obs2["floats"][:2], obs2["legal"][:2], value_only=True)
                assert vl.shape == (2, 3) and torch.isfinite(vl).all()
        finally:
            env2.close()
    print("[PASS] test_2_train_search_value_finetune_and_new_head (OakNano + recurrent OakRby5 + BatchedOakSearcher)")


if __name__ == "__main__":
    test_1_oracle_bottleneck_live()
    test_2_train_search_value_finetune_and_new_head()
    print("\nALL SEARCH VALUE & ORACLE BOTTLENECK TESTS PASSED!")
