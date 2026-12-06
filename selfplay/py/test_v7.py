"""Verification test for v7 (`train_v7.py`: online 2-ply ExIt + Good-Gameplay aux + WSD cooldown + SWA)."""
from __future__ import annotations

import subprocess
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))

import evaluate as evalmod
from loxias_model import LoxiasConfig, LoxiasModel
from train_v7 import ExItRingBuffer

TABLES = str(REPO / "selfplay" / "data" / "tables")
TEAMS_A = str(REPO / "selfplay" / "teams" / "superpool" / "gen1ou")
TEAMS_B = str(REPO / "selfplay" / "data" / "teams" / "hl_05_26" / "gen1ou")
TEAMS_C = str(REPO / "selfplay" / "teams" / "strong_teams2" / "gen1ou")


def test_ring_buffer() -> None:
    buf = ExItRingBuffer(cap=6, n_ids=4, n_floats=8, n_slots=9)
    b1 = {
        "ids": torch.ones(4, 4, dtype=torch.int16),
        "floats": torch.ones(4, 8, dtype=torch.float16),
        "legal": torch.ones(4, 9, dtype=torch.uint8),
        "action": torch.zeros(4, dtype=torch.long),
        "pi_search": torch.full((4, 9), 1.0 / 9),
        "pi_parent": torch.full((4, 9), 1.0 / 9),
        "q_adv": torch.zeros(4, 9),
        "regret": torch.zeros(4),
        "swing_tgt": torch.zeros(4, 8),
        "swing_mask": torch.ones(4),
    }
    buf.add_batch(b1)
    assert buf.size == 4 and buf.ptr == 4
    b2 = {k: v[:3] * 2 if v.is_floating_point() else v[:3] for k, v in b1.items()}
    buf.add_batch(b2)
    assert buf.size == 6 and buf.ptr == 1
    sd = buf.state_dict()
    buf2 = ExItRingBuffer(cap=6, n_ids=4, n_floats=8, n_slots=9)
    buf2.load_state_dict(sd)
    assert buf2.size == 6 and buf2.ptr == 1
    s = buf2.sample(3, torch.device("cpu"))
    assert s["ids"].shape == (3, 4)
    print("  OK: ExItRingBuffer wrap + state_dict roundtrip", flush=True)


def test_e2e_v7_smoke() -> None:
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        cfg = LoxiasConfig(d=64, layers=2, ff=128, emb=16, last_token=True, qk_norm=True,
                           belief_heads=True, belief_input=True, belief_layer=1, softcap=30.0)
        init_p = tdp / "init_v65.pt"
        torch.save({"cfg": asdict(cfg), "model": LoxiasModel(cfg).state_dict()}, init_p)

        rl_out = tdp / "v7_rl"
        common = [
            sys.executable, str(HERE / "train_v7.py"), str(rl_out),
            "--init", str(init_p),
            "--games", "32", "--turns", "8", "--batch-size", "64", "--accum", "2", "--epochs", "1",
            "--value-warmup", "1", "--scenario-frac", "0.15", "--eg-rescore", "2000", "--ovo-per-step", "4",
            "--resign-thresh", "0.03", "--resign-streak", "2", "--resign-cal-frac", "0.10",
            "--pool-frac", "0.25", "--pool-size", "4", "--pool-every", "2",
            "--exit-games", "16", "--exit-turns", "6", "--exit-every", "1", "--exit-bs", "16", "--exit-cap", "256",
            "--eval-opponent", f"init=sp:{init_p}", "--eval-every", "5", "--eval-games", "8",
            "--save-every", "2", "--compile", "off", "--device", "cpu", "--threads", "2",
            "--teams-a", TEAMS_A, "--teams-b", TEAMS_B, "--teams-c", TEAMS_C, "--shares", "1,1,1",
        ]
        # Plateau (iters 1..3 -> fills ExItRingBuffer on iter 2 and trains ExIt+GoodGameplay on iter 2,3)
        r1 = subprocess.run(common + ["--iterations", "3"], capture_output=True, text=True)
        assert r1.returncode == 0, r1.stdout + "\n" + r1.stderr
        assert (rl_out / "latest.pt").exists() and (rl_out / "ema_2.pt").exists()

        # Resume into WSD cooldown (iters 4..5) -> stop cleanly
        r2 = subprocess.run(common + [
            "--iterations", "100", "--cooldown-from", "4", "--cooldown-iters", "2",
            "--cooldown-save-every", "1", "--stop-after-cooldown",
        ], capture_output=True, text=True)
        assert r2.returncode == 0, r2.stdout + "\n" + r2.stderr
        assert (rl_out / "ema_4.pt").exists() and (rl_out / "ema_5.pt").exists()
        ck = torch.load(rl_out / "latest.pt", map_location="cpu", weights_only=False)
        assert ck["state"]["iteration"] == 5 and ck["state"]["exit_collected"] > 0, ck["state"]

        # SWA + standard evaluate.py check (verifies LoxiasModel compatibility)
        swa_p = rl_out / "swa.pt"
        subprocess.run([
            sys.executable, str(HERE / "swa_ckpts.py"), str(swa_p),
            "--dir", str(rl_out), "--from-iter", "4", "--last", "2", "--overwrite",
        ], check=True, capture_output=True, text=True)
        cand = evalmod.make_player(f"sp:{swa_p}", torch.device("cpu"))
        opp = evalmod.make_player(f"sp:{init_p}", torch.device("cpu"))
        res = evalmod.play(cand, opp, games=8, tables=TABLES, teams=(TEAMS_A, TEAMS_B, TEAMS_C),
                           shares=(1, 1, 1), threads=2, seed=7, device="cpu")
        assert res["games"] == 8 and res["invalid_actions"] == 0, res
        print(f"  OK: v7 E2E (plateau -> resume cooldown -> SWA -> evaluate) passed; exit_collected={ck['state']['exit_collected']}", flush=True)


def test_search_candidates_and_upgraded_exit() -> None:
    from eval_v7_exit import CANDIDATE_PRESETS
    from exit_search import ExItEvalPlayer, ExItSearchConfig, ModelRunner

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        cfg = LoxiasConfig(d=64, layers=2, ff=128, emb=16, last_token=True, qk_norm=True,
                           belief_heads=True, belief_input=True, belief_layer=1, softcap=30.0)
        init_p = tdp / "init_v7.pt"
        torch.save({"cfg": asdict(cfg), "model": LoxiasModel(cfg).state_dict()}, init_p)

        # 1) Test all 5 new ExIt search candidate presets on tiny LoxiasModel
        model = evalmod.load_selfplay(str(init_p), "cpu")
        opp = evalmod.make_player(f"sp:{init_p}", torch.device("cpu"))
        runner = ModelRunner(model, torch.device("cpu"), dtype=torch.float32)
        for name, kw in CANDIDATE_PRESETS.items():
            # Keep local test lightweight while still exercising every path
            kw_t = dict(kw, worlds=2, skip_prior=1.01)
            if kw_t.get("mode") == "puct":
                kw_t["puct_sims"] = 8
            if kw_t.get("dice_adaptive", 0) > 0:
                kw_t["dice_adaptive"] = 4
                kw_t["dice_var_thresh"] = 0.0
            scfg = ExItSearchConfig(**kw_t)
            cand = ExItEvalPlayer(runner, scfg, seed=11, temperature=0.0)
            res = evalmod.play(
                cand, opp, games=4, tables=TABLES, teams=(TEAMS_A, TEAMS_B, TEAMS_C),
                shares=(1, 1, 1), threads=2, seed=19, temperature=0.0, device="cpu", max_turns=40,
            )
            assert res["games"] == 4 and res["invalid_actions"] == 0, (name, res)
            assert cand.searcher.stats["searched_decisions"] > 0, (name, cand.searcher.stats)
        print(f"  OK: all {len(CANDIDATE_PRESETS)} ExIt candidate presets passed ({list(CANDIDATE_PRESETS)})", flush=True)

        # 2) Test train_v7 with vcoef>0, RGSC + fast playout cap, OptimisticPolicyHead, score_util, regret_warm
        rl_out = tdp / "v8_rl"
        r = subprocess.run([
            sys.executable, str(HERE / "train_v7.py"), str(rl_out),
            "--init", str(init_p), "--iterations", "2",
            "--games", "32", "--turns", "8", "--batch-size", "64", "--accum", "2", "--epochs", "1",
            "--value-warmup", "1", "--scenario-frac", "0.15", "--eg-rescore", "2000", "--ovo-per-step", "4",
            "--resign-thresh", "0.0", "--pool-frac", "0.0",
            "--exit-games", "16", "--exit-turns", "6", "--exit-every", "1", "--exit-bs", "16", "--exit-cap", "256",
            "--exit-mode", "gumbel_eq", "--exit-worlds", "2", "--exit-dice", "2", "--exit-eb-shrink", "1.0",
            "--exit-whole-teams", "--exit-particles", "--exit-score-util-w", "0.10",
            "--exit-vcoef", "0.15", "--exit-val-surprise-w", "1.0",
            "--exit-fast-frac", "0.5", "--exit-fast-worlds", "2", "--exit-rgsc-w", "1.0",
            "--exit-opt-w", "0.05", "--exit-opt-mix", "0.10", "--exit-regret-warm", "0.25",
            "--eval-opponent", "none", "--eval-every", "0", "--save-every", "2",
            "--compile", "off", "--device", "cpu", "--threads", "2",
            "--teams-a", TEAMS_A, "--teams-b", TEAMS_B, "--teams-c", TEAMS_C, "--shares", "1,1,1",
        ], capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + "\n" + r.stderr
        ck = torch.load(rl_out / "latest.pt", map_location="cpu", weights_only=False)
        assert ck["state"]["iteration"] == 2 and "opt_head" in ck["v7_aux"], list(ck["v7_aux"])
        assert "v_search" in ck["exit_buf"] and ck["state"]["exit_collected"] > 0
        print("  OK: train_v7 upgraded ExIt loop (gumbel_eq + vcoef + RGSC/fast_cap + opt_head + score_util) passed", flush=True)

        # 3) Test v7.5 ataraxos_eb ExIt pipeline in train_v7 (--exit-ata-* + --exit-roll-temp* + --exit-particles)
        v75_out = tdp / "v75_rl"
        r2 = subprocess.run([
            sys.executable, str(HERE / "train_v7.py"), str(v75_out),
            "--init", str(init_p), "--iterations", "2",
            "--games", "32", "--turns", "8", "--batch-size", "64", "--accum", "2", "--epochs", "1",
            "--value-warmup", "1", "--scenario-frac", "0.15", "--eg-rescore", "2000", "--ovo-per-step", "4",
            "--resign-thresh", "0.0", "--pool-frac", "0.0",
            "--exit-games", "16", "--exit-turns", "6", "--exit-every", "1", "--exit-bs", "16", "--exit-cap", "256",
            "--exit-mode", "ataraxos", "--exit-ata-root", "paired",
            "--exit-worlds", "2", "--exit-dice", "2", "--exit-ata-depth", "4",
            "--exit-ata-beta", "0.04", "--exit-ata-alpha", "0.004", "--exit-eb-shrink", "1.0",
            "--exit-roll-temp", "0.5", "--exit-roll-temp-hi", "1.0",
            "--exit-whole-teams", "--exit-particles",
            "--exit-score-util-w", "0.10", "--exit-score-util-scale", "0.25",
            "--exit-vcoef", "0.25", "--exit-val-surprise-w", "1.0",
            "--exit-fast-frac", "0.35", "--exit-fast-worlds", "2", "--exit-rgsc-w", "0.5",
            "--exit-opt-w", "0.05", "--exit-opt-mix", "0.15", "--exit-regret-warm", "0.15",
            "--eval-opponent", f"init=sp:{init_p}", "--eval-every", "2", "--eval-games", "4", "--save-every", "2",
            "--compile", "off", "--device", "cpu", "--threads", "2",
            "--teams-a", TEAMS_A, "--teams-b", TEAMS_B, "--teams-c", TEAMS_C, "--shares", "1,1,1",
        ], capture_output=True, text=True)
        assert r2.returncode == 0, r2.stdout + "\n" + r2.stderr
        ck2 = torch.load(v75_out / "latest.pt", map_location="cpu", weights_only=False)
        assert ck2["state"]["iteration"] == 2 and ck2["state"]["exit_collected"] > 0
        assert ck2["args"]["exit_mode"] == "ataraxos" and ck2["args"]["exit_roll_temp"] == 0.5
        print(f"  OK: v7.5 ataraxos_eb train_v7 loop passed; exit_collected={ck2['state']['exit_collected']}", flush=True)


if __name__ == "__main__":
    test_ring_buffer()
    test_e2e_v7_smoke()
    test_search_candidates_and_upgraded_exit()
    print("ALL v7 TESTS PASSED!", flush=True)
