"""Pure Expert Iteration (ExIt) Trainer for Stateless LoxiasModel (Zero PPO Policy Loss).

Designed specifically to avoid PPO's exploitative policy collapse and on-policy value blindness:
  1. Pure ExIt Policy Improvement: trains policy strictly via forward KL CE(pi_search || pi_theta)
     against an equilibrium-seeking simultaneous-move search operator (default `pdeep_eq`:
     Depth-2 Progressive Deepening + Magnet-Regularized Simultaneous MMD Equilibrium + CRN Lazy
     Chance with lossless leaf cache + Gumbel exploratory slot), plus a gentle entropy floor and
     slow-EMA magnet KL. Zero PPO / advantage policy gradient.
  2. Off-Policy & Counterfactual Value Calibration: separates a PolicySearchBuffer (full-search
     equilibrium targets) from a ValueTrajBuffer (all played turns across full + fast turns),
     training the value head on a blend of exact game outcomes / TD(lambda) / exact 1v1 endgame
     rescores + V_search with KataGo surprise weighting, plus belief (belin), oppact, and KataGo
     auxiliary heads.
  3. Maximum Game-Generation Throughput:
     - `env.set_skip_events(True)` permanently on all ExIt environments (stateless LoxiasModel).
     - KataGo Playout-Cap Randomization (`--fast-frac 0.75`, `--fast-mode policy`): 75% of turns
       play directly from the already-computed root policy (+ Dirichlet noise, 0 extra GPU evals)
       to advance games 4x faster while feeding outcomes, 1v1 rescores, and belief/KataGo targets;
       25% of turns run large-batch flat-GPU `pdeep_eq` search to fill the policy replay buffer.
     - Multi-lane overlapped Zig stepping + exact 1v1 rescoring (`_LaneWorker`), compiled `bf16`
       (CUDA) / safe pow2 `fp16` (MPS) inference (`ModelRunner`), and zero Python per-row loops.
  4. Model-Size Agnostic: loads any stateless LoxiasModel checkpoint via `--init PATH` (e.g.
     distilled from `weights_10000.pt` or `distill_7.5m_10k.pt` via `distill_v65.py`) or creates
     any fresh `--width / --layers / --ff` size.

Usage:
    # Step 1 (if starting from weights_10000.pt or distill_7.5m_10k.pt):
    python selfplay/py/distill_v65.py runs/init_w10k --teacher pv:selfplay/models/weights_10000.pt \\
        --width 320 --layers 8 --ff 896 --iterations 150

    # Step 2 (Pure ExIt training):
    python selfplay/py/train_exit.py runs/exit_v1 --init runs/init_w10k/best.pt \\
        --eval-opponent w10000=pv:selfplay/models/weights_10000.pt \\
        --eval-opponent base=sp:selfplay/models/soup_second_half.pt
"""
from __future__ import annotations

import argparse
import faulthandler
import json
import math
import os
import signal
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evaluate as evalmod  # noqa: E402
import pkrl  # noqa: E402
from cpus import available_cpus  # noqa: E402
from distill_v65 import parse_team_mix  # noqa: E402
from exit_search import BatchedExItSearcher, ExItSearchConfig, ModelRunner  # noqa: E402
from lora_good_play import ActionAdvHead  # noqa: E402
from loxias_model import (  # noqa: E402
    LoxiasConfig,
    LoxiasModel,
    belief_loss_from_logits,
    belief_targets,
)
from model import count_parameters, katago_step_loss, katago_targets  # noqa: E402
from muon import MuonAdamW, set_optimizer_lr, split_muon_param_groups  # noqa: E402
from train_selfplay import (  # noqa: E402
    NEG,
    GpuMonitor,
    load_optimizer,
    log,
    make_envs,
    oppact_classes,
    targets,
)
from train_v5 import V5OpponentPool  # noqa: E402


def _exit_lr_schedule(
    it: int,
    *,
    schedule: str,
    lr_max: float,
    lr_min: float,
    warmup_iters: int,
    total_iters: int,
    cooldown_from: int,
    cooldown_iters: int,
    cooldown_shape: str,
) -> tuple[float, bool]:
    """Exact WSD / Cosine LR schedule (no hidden batch-size rescaling)."""
    if warmup_iters > 0 and it <= warmup_iters:
        frac = it / float(warmup_iters)
        return lr_min + (lr_max - lr_min) * frac, False
    if schedule == "wsd":
        if cooldown_from > 0 and it > cooldown_from:
            c_prog = min(1.0, (it - cooldown_from) / float(max(cooldown_iters, 1)))
            if cooldown_shape == "sqrt":
                decay = 1.0 - math.sqrt(c_prog)
            else:
                decay = 0.5 * (1.0 + math.cos(math.pi * c_prog))
            return lr_min + (lr_max - lr_min) * decay, True
        return lr_max, False
    prog = min(1.0, max(0.0, (it - warmup_iters) / float(max(total_iters - warmup_iters, 1))))
    return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog)), False


# --------------------------------------------------------------------------- #
# Search presets specifically designed for Pure ExIt training
# --------------------------------------------------------------------------- #
def make_exit_search_config(args: argparse.Namespace) -> ExItSearchConfig:
    """Build the chosen ExIt training search config (default: `pdeep_eq`)."""
    preset = args.search_preset
    if preset == "pdeep_eq":
        cfg = ExItSearchConfig(
            mode="pdeep",
            worlds=args.worlds,
            k_own=args.k_own,
            k_opp=args.k_opp,
            mass_own=0.98,
            mass_opp=0.98,
            two_sided=args.two_sided,
            whole_teams=True,
            skip_prior=args.skip_prior,
            pdeep_depth=args.pdeep_depth,
            pdeep_s1=1,
            pdeep_s2=1,
            pdeep_lazy_s_fine=args.pdeep_lazy_s_fine,
            pdeep_lazy_delta=args.pdeep_lazy_delta,
            pdeep_exp_slot=args.pdeep_exp_slot,
            pdeep_keep_own=2,
            pdeep_keep_opp=3,
            pdeep_margin1=0.14,
            pdeep_margin2=0.06,
            pdeep_k2_own=2,
            pdeep_k2_opp=2,
            pdeep_k3_own=2,
            pdeep_k3_opp=2,
            pdeep_pv3_cells=2,
            pdeep_lam=0.75,
            pdeep_root_solver="mmd_eq",
            pdeep_inner_solver="mmd_eq",
            tau=args.tau,
            tau_opp=args.tau,
            pdeep_tau_inner=max(args.tau, 0.08),
            solve_1v1_budget=args.search_1v1_budget,
            score_util_w=args.score_util_w,
        )
    elif preset == "pdeep_qre":
        cfg = ExItSearchConfig(
            mode="pdeep",
            worlds=args.worlds,
            k_own=args.k_own,
            k_opp=args.k_opp,
            mass_own=0.98,
            mass_opp=0.98,
            two_sided=args.two_sided,
            whole_teams=True,
            skip_prior=args.skip_prior,
            pdeep_depth=args.pdeep_depth,
            pdeep_s1=1,
            pdeep_s2=1,
            pdeep_lazy_s_fine=args.pdeep_lazy_s_fine,
            pdeep_lazy_delta=args.pdeep_lazy_delta,
            pdeep_exp_slot=args.pdeep_exp_slot,
            pdeep_keep_own=2,
            pdeep_keep_opp=3,
            pdeep_margin1=0.14,
            pdeep_margin2=0.06,
            pdeep_k2_own=2,
            pdeep_k2_opp=2,
            pdeep_k3_own=2,
            pdeep_k3_opp=2,
            pdeep_pv3_cells=2,
            pdeep_lam=0.75,
            pdeep_root_solver="qre_blend",
            pdeep_inner_solver="qre_blend",
            pdeep_minimax_alpha=args.qre_alpha,
            puct_value_scale=args.value_scale,
            solve_1v1_budget=args.search_1v1_budget,
            score_util_w=args.score_util_w,
        )
    elif preset == "pdeep_eq_d3":
        cfg = ExItSearchConfig(
            mode="pdeep",
            worlds=args.worlds,
            k_own=args.k_own,
            k_opp=args.k_opp,
            mass_own=0.98,
            mass_opp=0.98,
            two_sided=args.two_sided,
            whole_teams=True,
            skip_prior=args.skip_prior,
            pdeep_depth=3,
            pdeep_s1=1,
            pdeep_s2=1,
            pdeep_lazy_s_fine=args.pdeep_lazy_s_fine,
            pdeep_lazy_delta=args.pdeep_lazy_delta,
            pdeep_exp_slot=args.pdeep_exp_slot,
            pdeep_keep_own=2,
            pdeep_keep_opp=3,
            pdeep_margin1=0.14,
            pdeep_margin2=0.06,
            pdeep_k2_own=2,
            pdeep_k2_opp=2,
            pdeep_k3_own=2,
            pdeep_k3_opp=2,
            pdeep_pv3_cells=2,
            pdeep_lam=0.75,
            pdeep_root_solver="mmd_eq",
            pdeep_inner_solver="mmd_eq",
            tau=args.tau,
            tau_opp=args.tau,
            pdeep_tau_inner=max(args.tau, 0.08),
            solve_1v1_budget=args.search_1v1_budget,
            score_util_w=args.score_util_w,
        )
    elif preset == "gumbel_eq":
        cfg = ExItSearchConfig(
            mode="gumbel_eq",
            worlds=args.worlds,
            dice=1,
            k_own=args.k_own,
            k_opp=args.k_opp,
            mass_own=0.98,
            mass_opp=0.98,
            two_sided=args.two_sided,
            whole_teams=True,
            skip_prior=args.skip_prior,
            gumbel_sims=args.gumbel_sims,
            gumbel_m=args.k_own,
            cont_steps=1,
            cont_blend=0.65,
            tau=args.tau,
            tau_opp=args.tau,
            solve_1v1_budget=args.search_1v1_budget,
            score_util_w=args.score_util_w,
        )
    else:
        raise ValueError(f"Unknown --search-preset: {preset!r}")
    return cfg


# --------------------------------------------------------------------------- #
# Vectorized CPU Ring Buffers (Zero VRAM, Zero Per-Row Python Loops)
# --------------------------------------------------------------------------- #
class PolicySearchBuffer:
    """CPU ring buffer storing full-search equilibrium policy targets & search/MC values."""

    def __init__(self, cap: int, n_ids: int, n_floats: int, n_slots: int, n_pids: int, n_pfloats: int, has_priv: bool):
        self.cap = int(cap)
        self.has_priv = bool(has_priv)
        self.size = 0
        self.ptr = 0
        self.ids = torch.zeros((cap, n_ids), dtype=torch.int16)
        self.floats = torch.zeros((cap, n_floats), dtype=torch.float16)
        self.legal = torch.zeros((cap, n_slots), dtype=torch.uint8)
        self.pi_search = torch.zeros((cap, n_slots), dtype=torch.float32)
        self.pi_prior = torch.zeros((cap, n_slots), dtype=torch.float32)
        self.q_adv = torch.zeros((cap, n_slots), dtype=torch.float32)
        self.regret = torch.zeros((cap,), dtype=torch.float32)
        self.v_search = torch.zeros((cap,), dtype=torch.float32)
        self.v_mc = torch.zeros((cap,), dtype=torch.float32)
        self.v_net = torch.zeros((cap,), dtype=torch.float32)
        self._keys = ["ids", "floats", "legal", "pi_search", "pi_prior", "q_adv", "regret", "v_search", "v_mc", "v_net"]
        if has_priv:
            self.priv_ids = torch.zeros((cap, n_pids), dtype=torch.int16)
            self.priv_floats = torch.zeros((cap, n_pfloats), dtype=torch.float16)
            self._keys.extend(["priv_ids", "priv_floats"])

    def add_batch(self, batch: dict[str, torch.Tensor]) -> int:
        n = int(batch["ids"].shape[0])
        if n == 0:
            return 0
        if n >= self.cap:
            for k in self._keys:
                getattr(self, k).copy_(batch[k][-self.cap :])
            self.size = self.cap
            self.ptr = 0
            return n
        end = self.ptr + n
        if end <= self.cap:
            sl = slice(self.ptr, end)
            for k in self._keys:
                getattr(self, k)[sl].copy_(batch[k])
        else:
            k1 = self.cap - self.ptr
            k2 = n - k1
            for k in self._keys:
                dst = getattr(self, k)
                src = batch[k]
                dst[self.ptr :].copy_(src[:k1])
                dst[:k2].copy_(src[k1:])
        self.ptr = end % self.cap
        self.size = min(self.cap, self.size + n)
        return n

    def sample(self, n: int, device: torch.device) -> dict[str, torch.Tensor]:
        ix = torch.randint(0, self.size, (n,))
        nb = device.type == "cuda"
        return {k: getattr(self, k)[ix].to(device, non_blocking=nb) for k in self._keys}

    def state_dict(self) -> dict:
        n = self.size
        out = {"size": n, "ptr": self.ptr}
        for k in self._keys:
            out[k] = getattr(self, k)[:n].clone()
        return out

    def load_state_dict(self, sd: dict) -> None:
        n = min(int(sd.get("size", 0)), self.cap)
        if n <= 0:
            return
        for k in self._keys:
            if k in sd:
                getattr(self, k)[:n].copy_(sd[k][:n])
        self.size = n
        self.ptr = int(sd.get("ptr", 0)) % self.cap


class ValueTrajBuffer:
    """CPU ring buffer storing ALL played learner turns (full + fast) for off-policy value & aux calibration."""

    def __init__(self, cap: int, n_ids: int, n_floats: int, n_slots: int, n_pids: int, n_pfloats: int, has_priv: bool):
        self.cap = int(cap)
        self.has_priv = bool(has_priv)
        self.size = 0
        self.ptr = 0
        self.ids = torch.zeros((cap, n_ids), dtype=torch.int16)
        self.floats = torch.zeros((cap, n_floats), dtype=torch.float16)
        self.legal = torch.zeros((cap, n_slots), dtype=torch.uint8)
        self.v_target = torch.zeros((cap,), dtype=torch.float32)
        self.v_net = torch.zeros((cap,), dtype=torch.float32)
        self.oppact = torch.zeros((cap,), dtype=torch.int16)
        self.kt_own = torch.zeros((cap, 6, 2), dtype=torch.float16)
        self.kt_own_m = torch.zeros((cap, 6), dtype=torch.bool)
        self.kt_opp = torch.zeros((cap, 6, 2), dtype=torch.float16)
        self.kt_opp_m = torch.zeros((cap, 6), dtype=torch.bool)
        self.kt_margin = torch.zeros((cap, 2), dtype=torch.float16)
        self.kt_ok = torch.zeros((cap,), dtype=torch.bool)
        self._keys = [
            "ids", "floats", "legal", "v_target", "v_net", "oppact",
            "kt_own", "kt_own_m", "kt_opp", "kt_opp_m", "kt_margin", "kt_ok",
        ]
        if has_priv:
            self.priv_ids = torch.zeros((cap, n_pids), dtype=torch.int16)
            self.priv_floats = torch.zeros((cap, n_pfloats), dtype=torch.float16)
            self._keys.extend(["priv_ids", "priv_floats"])

    def add_batch(self, batch: dict[str, torch.Tensor]) -> int:
        n = int(batch["ids"].shape[0])
        if n == 0:
            return 0
        if n >= self.cap:
            for k in self._keys:
                getattr(self, k).copy_(batch[k][-self.cap :])
            self.size = self.cap
            self.ptr = 0
            return n
        end = self.ptr + n
        if end <= self.cap:
            sl = slice(self.ptr, end)
            for k in self._keys:
                getattr(self, k)[sl].copy_(batch[k])
        else:
            k1 = self.cap - self.ptr
            k2 = n - k1
            for k in self._keys:
                dst = getattr(self, k)
                src = batch[k]
                dst[self.ptr :].copy_(src[:k1])
                dst[:k2].copy_(src[k1:])
        self.ptr = end % self.cap
        self.size = min(self.cap, self.size + n)
        return n

    def sample(self, n: int, device: torch.device) -> dict[str, torch.Tensor]:
        ix = torch.randint(0, self.size, (n,))
        nb = device.type == "cuda"
        return {k: getattr(self, k)[ix].to(device, non_blocking=nb) for k in self._keys}

    def state_dict(self) -> dict:
        n = self.size
        out = {"size": n, "ptr": self.ptr}
        for k in self._keys:
            out[k] = getattr(self, k)[:n].clone()
        return out

    def load_state_dict(self, sd: dict) -> None:
        n = min(int(sd.get("size", 0)), self.cap)
        if n <= 0:
            return
        for k in self._keys:
            if k in sd:
                getattr(self, k)[:n].copy_(sd[k][:n])
        self.size = n
        self.ptr = int(sd.get("ptr", 0)) % self.cap


# --------------------------------------------------------------------------- #
# High-Throughput Multi-Lane Pure-ExIt Collector (Playout-Cap + PFSP + 1v1)
# --------------------------------------------------------------------------- #
class FastExItCollector:
    """Overlapped multi-lane ExIt collector with KataGo Playout-Cap Randomization, PFSP pool, and 1v1 rescore."""

    def __init__(
        self,
        envs: list[pkrl.Env],
        device: torch.device,
        turns: int,
        cfg: LoxiasConfig,
        runner: ModelRunner,
        searcher: BatchedExItSearcher,
        fast_searcher: BatchedExItSearcher | None = None,
        *,
        fast_frac: float = 0.75,
        fast_temp: float = 1.0,
        fast_dir_alpha: float = 0.30,
        fast_dir_eps: float = 0.15,
        search_temp: float = 1.0,
        rgsc_w: float = 0.0,
        collect_priv: bool = True,
        eg_rescore: int = 10000,
        ovo_per_step: int = 32,
        seed: int = 0,
    ):
        self.envs = list(envs)
        self.device = device
        self.turns = int(turns)
        self.cfg = cfg
        self.runner = runner
        self.searcher = searcher
        self.fast_searcher = fast_searcher
        # Independent per-lane searchers & RNGs so 2-lane CPU(Zig)/GPU coroutine overlap is 100% bit-exact & isolated!
        self.searchers = [searcher] + [
            BatchedExItSearcher(runner, searcher.cfg, seed=seed + 10007 * i) for i in range(1, len(self.envs))
        ]
        self.fast_searchers = (
            None
            if fast_searcher is None
            else [fast_searcher] + [
                BatchedExItSearcher(runner, fast_searcher.cfg, seed=seed + 7919 + 10007 * i)
                for i in range(1, len(self.envs))
            ]
        )
        self.fast_frac = float(fast_frac)
        self.fast_temp = float(fast_temp)
        self.fast_dir_alpha = float(fast_dir_alpha)
        self.fast_dir_eps = float(fast_dir_eps)
        self.search_temp = float(search_temp)
        self.rgsc_w = float(rgsc_w)
        self.collect_priv = bool(collect_priv)
        self.eg_rescore = int(eg_rescore)
        self.ovo_per_lane = max(1, int(ovo_per_step) // max(len(self.envs), 1)) if (eg_rescore > 0 and ovo_per_step > 0) else 0
        self.n_moves, self.n_species = cfg.n_moves, cfg.n_species

        # Permanently disable event serialization unless a recurrent external pool player is active
        self._lane_skip = [True] * len(self.envs)
        for e in self.envs:
            e.set_skip_events(True)

        e0 = self.envs[0]
        self.rows = [(sum(e.rows for e in self.envs[:i]), sum(e.rows for e in self.envs[: i + 1])) for i in range(len(self.envs))]
        self.gm = [(r0 // 2, r1 // 2) for r0, r1 in self.rows]
        self.R = self.rows[-1][1]
        self.G = self.R // 2
        self.obs = [e.reset() for e in self.envs]
        # Single-worker Zig executor: serializes Zig CPU work across all CPUs (zero thread oversubscription)
        # while the Main thread simultaneously runs the other lane's GPU forwards & compiled MMD solves!
        self._zig_exec = ThreadPoolExecutor(max_workers=1, thread_name_prefix="exit_zig")
        self.lane_gens = [torch.Generator().manual_seed(seed * 131 + 17 + 10007 * i) for i in range(len(self.envs))]

        # Optional PFSP pool (fast policy-only opponent on pool_frac of games!)
        self.pool_runner: ModelRunner | None = None
        self.pool_player = None
        self.pool_h: torch.Tensor | None = None
        self.has_recurrent_pool = False
        self.pool_side_cpu = torch.zeros(self.R, dtype=torch.bool)
        self.pool_game_cpu = torch.zeros(self.G, dtype=torch.bool)
        self.last_pool_stats = (0, 0.0)

        # Pre-allocated chunk storage on CPU (zero VRAM bloat!)
        T, R, G = self.turns, self.R, self.G
        self.buf = {
            "ids": torch.zeros((T, R, e0.IDS), dtype=torch.int16),
            "floats": torch.zeros((T, R, e0.FLOATS), dtype=torch.float16),
            "legal": torch.zeros((T, R, e0.SLOTS), dtype=torch.uint8),
            "valid": torch.zeros((T, R), dtype=torch.bool),
            "forced": torch.zeros((T, R), dtype=torch.bool),
            "first": torch.zeros((T, R), dtype=torch.bool),
            "action": torch.zeros((T, R), dtype=torch.long),
            "probs": torch.zeros((T, R, 3), dtype=torch.float32),
            "v_net": torch.zeros((T, R), dtype=torch.float32),
            "oppact": torch.zeros((T, R), dtype=torch.int16),
            "ended": torch.zeros((T, G), dtype=torch.bool),
            "outcome": torch.zeros((T, G), dtype=torch.int8),
            "eg_val": torch.zeros((T, R), dtype=torch.float32),
            "eg_ok": torch.zeros((T, R), dtype=torch.bool),
            # Full-search mask & equilibrium targets
            "searched": torch.zeros((T, R), dtype=torch.bool),
            "pi_search": torch.zeros((T, R, e0.SLOTS), dtype=torch.float32),
            "pi_prior": torch.zeros((T, R, e0.SLOTS), dtype=torch.float32),
            "q_adv": torch.zeros((T, R, e0.SLOTS), dtype=torch.float32),
            "regret": torch.zeros((T, R), dtype=torch.float32),
            "v_search": torch.zeros((T, R), dtype=torch.float32),
        }
        if self.collect_priv:
            self.buf["priv_ids"] = torch.zeros((T, R, e0.PRIV_IDS), dtype=torch.int16)
            self.buf["priv_floats"] = torch.zeros((T, R, e0.PRIV_FLOATS), dtype=torch.float16)

    def close(self) -> None:
        self._zig_exec.shutdown(wait=True)
        for e in self.envs:
            e.close()

    def set_pool(self, pool_runner: ModelRunner, frac: float) -> None:
        self.pool_runner = pool_runner
        n_pool = max(1, min(self.G, round(self.G * frac)))
        side_cpu = torch.zeros(self.R, dtype=torch.bool)
        for g in range(n_pool):
            side_cpu[2 * g + (g % 2)] = True
        self.pool_side_cpu = side_cpu
        self.pool_game_cpu = side_cpu[0::2] | side_cpu[1::2]

    def set_pool_player(self, player) -> None:
        switched = player is not self.pool_player
        self.pool_player = player
        if player is None:
            self.has_recurrent_pool = False
            self.pool_h = None
        else:
            self.has_recurrent_pool = not getattr(player, "stateless", False)
            if self.has_recurrent_pool and (switched or self.pool_h is None or self.pool_h.shape[1] != player.d):
                self.pool_h = torch.zeros((self.R, player.d), dtype=torch.float32, device=self.device)
            elif not self.has_recurrent_pool:
                self.pool_h = None

    def _unpack_eg(self, t_idx: int, r0: int, eg_res) -> None:
        if eg_res is None:
            return
        eg_rows, eg_vals = eg_res
        if eg_rows.numel() > 0:
            self.buf["eg_ok"][t_idx, r0 + eg_rows] = True
            self.buf["eg_val"][t_idx, r0 + eg_rows] = 2.0 * eg_vals.float().clamp(0.0, 1.0) - 1.0

    def _collect_lane_gen(self, i: int, amp: bool, pool_active: bool):
        """Per-lane coroutine over `turns` steps: runs all GPU/PyTorch work on Main thread and yields Zig CPU callables."""
        env = self.envs[i]
        searcher = self.searchers[i]
        fast_searcher = None if self.fast_searchers is None else self.fast_searchers[i]
        cpu_gen = self.lane_gens[i]
        (r0, r1), (g0, g1) = self.rows[i], self.gm[i]
        n_lane_r = r1 - r0
        b = self.buf
        dev = self.device
        pool_games = 0
        pool_score = 0.0

        for t in range(self.turns):
            raw = self.obs[i]
            valid = raw["valid"].bool()
            forced = raw["forced"].bool()
            first = raw["first"].bool() & valid
            act_host = torch.zeros(n_lane_r, dtype=torch.uint8)

            pool_mask = self.pool_side_cpu[r0:r1] if pool_active else torch.zeros(n_lane_r, dtype=torch.bool)
            lrn_valid = valid & (~pool_mask)
            pool_valid = valid & pool_mask

            lrn_rows = torch.nonzero(lrn_valid).reshape(-1)
            if lrn_rows.numel() > 0:
                if self.runner.qadv_head is not None and self.rgsc_w > 0.0:
                    lg_l, vv_l, qa_l = self.runner.forward_with_qadv(
                        raw["ids"][lrn_rows], raw["floats"][lrn_rows], raw["legal"][lrn_rows],
                    )
                else:
                    lg_l, vv_l, _ = self.runner.forward(
                        raw["ids"][lrn_rows], raw["floats"][lrn_rows], raw["legal"][lrn_rows],
                    )
                    qa_l = None
                leg_l = raw["legal"][lrn_rows].bool().to(dev)
                pi_prior_l = torch.softmax(lg_l.masked_fill(~leg_l, float("-inf")), dim=-1).nan_to_num(0.0)

                # Store value probs [p_win, p_loss, 0] for TD(lambda) targets
                pw = (0.5 * (vv_l.clamp(-1.0, 1.0) + 1.0)).cpu()
                b["v_net"][t, r0 + lrn_rows] = vv_l.cpu()
                b["probs"][t, r0 + lrn_rows, 0] = pw
                b["probs"][t, r0 + lrn_rows, 1] = 1.0 - pw
                b["probs"][t, r0 + lrn_rows, 2] = 0.0

                # Candidate unforced decisions eligible for full search
                unforced_l = (~forced[lrn_rows]) & (raw["legal"][lrn_rows].sum(-1) > 1)
                act_probs = pi_prior_l.clone()

                # Playout-cap randomization: select (1 - fast_frac) of unforced turns for full search!
                uf_idx = torch.nonzero(unforced_l).reshape(-1)
                n_uf = int(uf_idx.numel())
                if n_uf > 0:
                    if self.fast_frac > 0.0 and n_uf > 1:
                        if self.rgsc_w > 0.0 and qa_l is not None:
                            uf_d = uf_idx.to(dev)
                            top1 = pi_prior_l[uf_d].max(-1).values
                            qa_u = qa_l[uf_d]
                            leg_u = leg_l[uf_d]
                            qa_exp = (pi_prior_l[uf_d] * qa_u.masked_fill(~leg_u, 0.0)).sum(-1)
                            reg_e = (qa_u.masked_fill(~leg_u, -1e9).max(-1).values - qa_exp).clamp_min(0.0)
                            prio = ((1.0 - top1) + self.rgsc_w * reg_e).cpu()
                        else:
                            prio = torch.rand(n_uf, generator=cpu_gen)
                        n_deep = max(1, int(round(n_uf * (1.0 - self.fast_frac))))
                        order = torch.argsort(prio, descending=True)
                        deep_sub = uf_idx[order[:n_deep]]
                        fast_sub = uf_idx[order[n_deep:]]
                    else:
                        deep_sub = uf_idx
                        fast_sub = torch.empty(0, dtype=torch.long)

                    # Full equilibrium search on deep_sub (yields Zig calls to overlap with other lane's GPU!)
                    if deep_sub.numel() > 0:
                        deep_d = deep_sub.to(dev)
                        deep_rows = lrn_rows[deep_sub]
                        if not self._lane_skip[i]:
                            env.set_skip_events(True)
                        out = yield from searcher.search_gen(
                            env, raw, deep_rows, lg_l[deep_d], vv_l[deep_d], None,
                            q_adv_hint=None if qa_l is None else qa_l[deep_d],
                        )
                        if not self._lane_skip[i]:
                            env.set_skip_events(False)
                        sr_m = out["searched"].cpu()
                        # Play from search policy (with optional temperature)
                        p_play = out["policy"]
                        if self.search_temp != 1.0 and self.search_temp > 0.0:
                            lp_p = p_play.clamp_min(1e-12).log() / self.search_temp
                            p_play = torch.softmax(lp_p.masked_fill(~leg_l[deep_d], float("-inf")), dim=-1).nan_to_num(0.0)
                        elif self.search_temp <= 0.0:
                            top_a = p_play.masked_fill(~leg_l[deep_d], -1.0).argmax(-1)
                            p_play = F.one_hot(top_a, 9).float()
                        act_probs[deep_d] = p_play

                        if bool(sr_m.any()):
                            sr_loc_c = torch.nonzero(sr_m).reshape(-1)
                            sr_loc_d = sr_loc_c.to(dev)
                            g_rows = r0 + deep_rows[sr_loc_c]
                            pi_sr = out["policy"][sr_loc_d]
                            pi_pr = pi_prior_l[deep_d[sr_loc_d]]
                            q_sr = out["q"][sr_loc_d]
                            v_sr = out["value"][sr_loc_d]
                            leg_sr = leg_l[deep_d[sr_loc_d]]
                            q_adv_sr = (q_sr - v_sr.unsqueeze(-1)).masked_fill(~leg_sr, 0.0)
                            a_par = lg_l[deep_d[sr_loc_d]].masked_fill(~leg_sr, float("-inf")).argmax(-1)
                            q_max = q_sr.masked_fill(~leg_sr, -1e9).max(-1).values
                            q_par = q_sr.gather(1, a_par.unsqueeze(-1)).squeeze(-1)
                            reg_sr = (q_max - q_par).clamp_min(0.0)

                            b["searched"][t, g_rows] = True
                            b["pi_search"][t, g_rows] = pi_sr.cpu()
                            b["pi_prior"][t, g_rows] = pi_pr.cpu()
                            b["q_adv"][t, g_rows] = q_adv_sr.cpu()
                            b["regret"][t, g_rows] = reg_sr.cpu()
                            b["v_search"][t, g_rows] = v_sr.cpu()

                    # Fast turns (exploration play only; NOT stored in PolicySearchBuffer!)
                    if fast_sub.numel() > 0:
                        fast_d = fast_sub.to(dev)
                        if fast_searcher is not None:
                            f_out = yield from fast_searcher.search_gen(
                                env, raw, lrn_rows[fast_sub], lg_l[fast_d], vv_l[fast_d], None,
                            )
                            pf = f_out["policy"]
                        else:
                            lf = lg_l[fast_d]
                            if self.fast_temp != 1.0 and self.fast_temp > 0.0:
                                lf = lf / self.fast_temp
                            pf = torch.softmax(lf.masked_fill(~leg_l[fast_d], float("-inf")), dim=-1).nan_to_num(0.0)
                        # Root Dirichlet exploration noise on fast turns -> rich off-policy value coverage!
                        if self.fast_dir_eps > 0.0:
                            leg_f = leg_l[fast_d].float()
                            gam = torch._standard_gamma(torch.full_like(leg_f, self.fast_dir_alpha)) * leg_f
                            gam = gam / gam.sum(-1, keepdim=True).clamp_min(1e-12)
                            pf = (1.0 - self.fast_dir_eps) * pf + self.fast_dir_eps * gam
                        act_probs[fast_d] = pf

                # Sample learner actions cleanly on CPU (avoids MPS multinomial sync stalls)
                ap_cpu = act_probs.cpu().clamp_min(0.0)
                ap_s = ap_cpu.sum(-1, keepdim=True)
                leg_c = raw["legal"][lrn_rows].float()
                ap_cpu = torch.where(ap_s > 1e-12, ap_cpu / ap_s.clamp_min(1e-12), leg_c / leg_c.sum(-1, keepdim=True).clamp_min(1.0))
                a_lrn = torch.multinomial(ap_cpu, 1, generator=cpu_gen).squeeze(-1)
                act_host[lrn_rows] = a_lrn.to(torch.uint8)

            # Fast policy-only PFSP pool opponent (zero search cost!)
            pool_rows = torch.nonzero(pool_valid).reshape(-1)
            if pool_rows.numel() > 0:
                if self.pool_player is not None:
                    if self.has_recurrent_pool and self.pool_h is not None:
                        g_pr = r0 + pool_rows
                        rst = first[pool_rows].to(dev)
                        hp = torch.where(rst[:, None], torch.zeros_like(self.pool_h[g_pr]), self.pool_h[g_pr])
                    else:
                        hp = torch.zeros((pool_rows.numel(), self.pool_player.d), device=dev)
                    ob_p = {
                        "ids": raw["ids"].to(dev),
                        "floats": raw["floats"].to(dev),
                        "legal": raw["legal"].to(dev),
                    }
                    if not getattr(self.pool_player, "stateless", False) and "events" in raw:
                        ob_p["events"] = raw["events"].to(dev)
                        ob_p["n_events"] = raw["n_events"].to(dev)
                    lg_p, hn_p = self.pool_player(ob_p, pool_rows.to(dev), hp, amp)
                    if self.has_recurrent_pool and self.pool_h is not None:
                        self.pool_h[r0 + pool_rows] = hn_p.float()
                else:
                    lg_p, _, _ = self.pool_runner.forward(
                        raw["ids"][pool_rows], raw["floats"][pool_rows], raw["legal"][pool_rows],
                    )
                leg_p = raw["legal"][pool_rows].bool().to(dev)
                pp = torch.softmax(lg_p.masked_fill(~leg_p, float("-inf")), dim=-1).nan_to_num(0.0).cpu()
                a_pool = torch.multinomial(pp.clamp_min(1e-12), 1, generator=cpu_gen).squeeze(-1)
                act_host[pool_rows] = a_pool.to(torch.uint8)

            # Record chunk tensors on CPU (vectorized slice copy into lane's disjoint r0:r1 slice)
            b["ids"][t, r0:r1].copy_(raw["ids"])
            b["floats"][t, r0:r1].copy_(raw["floats"].half())
            b["legal"][t, r0:r1].copy_(raw["legal"])
            b["valid"][t, r0:r1].copy_(lrn_valid)
            b["forced"][t, r0:r1].copy_(forced)
            b["first"][t, r0:r1].copy_(first)
            b["action"][t, r0:r1].copy_(act_host.long())
            b["oppact"][t, r0:r1].copy_(
                oppact_classes(raw["ids"], valid, act_host.long(), self.n_moves, self.n_species).to(torch.int16)
            )
            if self.collect_priv:
                b["priv_ids"][t, r0:r1].copy_(raw["priv_ids"])
                b["priv_floats"][t, r0:r1].copy_(raw["priv_floats"].half())

            # Toggle skip_events only when a recurrent SelfPlayModel external anchor needs battle logs
            need_ev = self.has_recurrent_pool and (not isinstance(self.pool_player, evalmod.PolicyValuePlayer))
            want_skip = not need_ev
            if want_skip != self._lane_skip[i]:
                env.set_skip_events(want_skip)
                self._lane_skip[i] = want_skip

            ovo_m, eg_nb = self.ovo_per_lane, self.eg_rescore

            def _zig_step(e=env, a=act_host, m=ovo_m, nb=eg_nb):
                eg = e.rescore_1v1(m, nb) if m > 0 else None
                nxt = e.step(a)
                return eg, nxt

            eg_res, nxt_obs = yield _zig_step
            self.obs[i] = nxt_obs
            ended_p = nxt_obs["ended"].bool()
            outcome_p = nxt_obs["outcome"]
            b["ended"][t, g0:g1].copy_(ended_p)
            b["outcome"][t, g0:g1].copy_(outcome_p)
            if pool_active and bool(ended_p.any()):
                pm = ended_p & self.pool_game_cpu[g0:g1]
                if bool(pm.any()):
                    pg_idx = torch.nonzero(pm).reshape(-1)
                    pool_games += int(pg_idx.numel())
                    lrn_p0 = self.pool_side_cpu[r0 + 2 * pg_idx + 1]
                    oc = outcome_p[pg_idx].float()
                    sc = torch.where(lrn_p0, oc, -oc)
                    pool_score += float((0.5 * (sc + 1.0)).sum().item())
            self._unpack_eg(t, r0, eg_res)

        return pool_games, pool_score

    @torch.inference_mode()
    def collect(self, amp: bool, overlap: bool = True) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict]:
        """Collect `turns` steps across all lanes, overlapping Zig CPU stepping/tree_step with GPU search & inference."""
        b = self.buf
        for s in self.searchers:
            s.reset_stats()
        if self.fast_searchers is not None:
            for fs in self.fast_searchers:
                fs.reset_stats()
        b["searched"].zero_()
        b["eg_ok"].zero_()
        b["eg_val"].zero_()

        pool_games = 0
        pool_score = 0.0
        pool_active = self.pool_runner is not None or self.pool_player is not None
        n_lanes = len(self.envs)

        if overlap and n_lanes >= 2:
            gens = [self._collect_lane_gen(i, amp, pool_active) for i in range(n_lanes)]
            pending: list = [None] * n_lanes
            alive = [True] * n_lanes
            try:
                for i in range(n_lanes):
                    try:
                        zig_fn = gens[i].send(None)
                        pending[i] = self._zig_exec.submit(zig_fn)
                    except StopIteration as stop:
                        pg, ps = stop.value
                        pool_games += pg
                        pool_score += ps
                        alive[i] = False
                while any(alive):
                    for i in range(n_lanes):
                        if not alive[i]:
                            continue
                        res = pending[i].result()
                        pending[i] = None
                        try:
                            zig_fn = gens[i].send(res)
                            pending[i] = self._zig_exec.submit(zig_fn)
                        except StopIteration as stop:
                            pg, ps = stop.value
                            pool_games += pg
                            pool_score += ps
                            alive[i] = False
            finally:
                for j in range(n_lanes):
                    if pending[j] is not None:
                        try:
                            pending[j].result()
                        except Exception:  # noqa: BLE001
                            pass
        else:
            for i in range(n_lanes):
                gen = self._collect_lane_gen(i, amp, pool_active)
                val = None
                while True:
                    try:
                        zig_fn = gen.send(val)
                        val = zig_fn()
                    except StopIteration as stop:
                        pg, ps = stop.value
                        pool_games += pg
                        pool_score += ps
                        break

        # Bootstrap value at t = turns for unfinished episodes
        boot_valid = torch.zeros(self.R, dtype=torch.bool)
        boot_first = torch.zeros(self.R, dtype=torch.bool)
        boot_probs = torch.zeros((self.R, 3), dtype=torch.float32)
        boot_probs[:, 0] = 0.5
        boot_probs[:, 1] = 0.5
        for i in range(n_lanes):
            r0, r1 = self.rows[i]
            raw = self.obs[i]
            val = raw["valid"].bool()
            pool_mask = self.pool_side_cpu[r0:r1] if pool_active else torch.zeros(r1 - r0, dtype=torch.bool)
            lrn_v = val & (~pool_mask)
            boot_valid[r0:r1] = lrn_v
            boot_first[r0:r1] = raw["first"].bool() & val
            vr = torch.nonzero(lrn_v).reshape(-1)
            if vr.numel() > 0:
                _, vv_b, _ = self.runner.forward(raw["ids"][vr], raw["floats"][vr], raw["legal"][vr])
                pw = (0.5 * (vv_b.clamp(-1.0, 1.0) + 1.0)).cpu()
                boot_probs[r0 + vr, 0] = pw
                boot_probs[r0 + vr, 1] = 1.0 - pw
                boot_probs[r0 + vr, 2] = 0.0

        self.last_pool_stats = (pool_games, pool_score)
        boot = {"valid": boot_valid, "first": boot_first, "probs": boot_probs}
        agg_stats: dict = {}
        for s in self.searchers:
            for k, v in s.stats.items():
                agg_stats[k] = agg_stats.get(k, 0) + v
        return b, boot, agg_stats


# --------------------------------------------------------------------------- #
# Compiled Pure-ExIt Training Step (Zero PPO Policy Gradient!)
# --------------------------------------------------------------------------- #
def flat_pure_exit_step(
    model: LoxiasModel,
    qadv_head: ActionAdvHead | None,
    ref_model: LoxiasModel | None,
    # Policy minibatch (from PolicySearchBuffer — full-search turns ONLY)
    p_ids, p_floats, p_legal_u8, p_pi_search, p_pi_prior, p_q_adv, p_regret, p_v_search, p_v_mc, p_v_net,
    p_priv_ids, p_priv_floats,
    # Value/Aux minibatch (from ValueTrajBuffer — ALL played turns)
    v_ids, v_floats, v_legal_u8, v_target, v_net, v_oppact,
    v_priv_ids, v_priv_floats,
    v_ko, v_kom, v_kp, v_kpm, v_km, v_kok,
    belief_mix: torch.Tensor,
    amp: bool,
    regret_w: float,
    mmd_kl_w: float,
    entropy_floor: float,
    entropy_floor_w: float,
    qadv_w: float,
    value_weight: float,
    val_surprise_w: float,
    oppact_weight: float,
    katago_weight: float,
    belief_weight: float,
    search_val_w: float,
):
    """Pure ExIt gradient step: forward-KL policy distillation + off-policy value/belief/KataGo calibration."""
    use_belin = model.cfg.belief_input
    use_bel = belief_weight > 0.0 and hasattr(model, "belief_species")
    use_opp = oppact_weight > 0.0 and hasattr(model, "oppact")
    use_kt = katago_weight > 0.0 and hasattr(model, "katago_own")

    # 1. Policy forward on full-search ExIt minibatch
    p_bel_sp = p_bel_mv = p_bel_slot = None
    if use_belin and p_priv_ids is not None:
        p_bel_sp, p_bel_mv, p_bel_slot = belief_targets(
            p_ids, p_priv_ids, p_priv_floats, model.cfg.n_species, model.cfg.n_moves,
        )
    need_p_feat = (qadv_head is not None and qadv_w > 0.0)
    with torch.autocast(p_ids.device.type, dtype=torch.bfloat16, enabled=amp):
        if use_belin and p_bel_sp is not None:
            p_out = model(
                p_ids, p_floats.float(), p_legal_u8,
                features=need_p_feat, return_belief=True,
                belief_true=(p_bel_sp, p_bel_mv), belief_mix=belief_mix,
            )
        else:
            p_out = model(p_ids, p_floats.float(), p_legal_u8, features=need_p_feat)
    p_logits = p_out[0].float()
    p_val_lg = p_out[1].float()
    p_legal = p_legal_u8 > 0
    logp = torch.log_softmax(p_logits.masked_fill(~p_legal, NEG), -1)
    prob = logp.exp().masked_fill(~p_legal, 0.0)

    # Forward KL CE(pi_search || pi_theta) — mode-covering!
    lp_sr = p_pi_search.clamp_min(1e-12).log()
    lp_pr = p_pi_prior.clamp_min(1e-12).log()
    kl_gap = (p_pi_search * (lp_sr - lp_pr)).masked_fill(~p_legal, 0.0).sum(-1)
    if regret_w > 0.0:
        w_lev = 1.0 + regret_w * (kl_gap.clamp(0.0, 2.0) + 2.0 * p_regret.clamp(0.0, 0.5))
        w_lev = w_lev / w_lev.mean().clamp_min(1e-6)
    else:
        w_lev = torch.ones_like(kl_gap)
    kl_sr_vec = (p_pi_search * (lp_sr - logp)).masked_fill(~p_legal, 0.0).sum(-1)
    pol_kl = (kl_sr_vec * w_lev).mean()

    # Policy entropy & gentle floor (prevents PPO-style collapse below entropy_floor)
    ent_vec = -(prob * logp.clamp_min(NEG)).masked_fill(~p_legal, 0.0).sum(-1)
    non_forced = p_legal.sum(-1) > 1
    nf_f = non_forced.float()
    nf_cnt = nf_f.sum()
    ent_mean = torch.where(nf_cnt > 0.0, (ent_vec * nf_f).sum() / nf_cnt.clamp_min(1.0), ent_vec.mean())
    # Batch-mean entropy lower bound: prevents PPO-style global collapse while keeping obvious tactical KOs sharp!
    if entropy_floor > 0.0 and entropy_floor_w > 0.0:
        ent_pen = F.relu(entropy_floor - ent_mean) ** 2
    else:
        ent_pen = torch.zeros((), device=p_ids.device)

    # Slow-EMA magnetic KL regularization (stabilizes equilibrium iterates)
    if mmd_kl_w > 0.0 and ref_model is not None:
        with torch.no_grad(), torch.autocast(p_ids.device.type, dtype=torch.bfloat16, enabled=amp):
            ref_lg, _ = ref_model(p_ids, p_floats.float(), p_legal_u8, policy_only=True)
            ref_lp = torch.log_softmax(ref_lg.float().masked_fill(~p_legal, NEG), -1)
        mmd_kl = (prob * (logp - ref_lp)).masked_fill(~p_legal, 0.0).sum(-1).mean()
    else:
        mmd_kl = torch.zeros((), device=p_ids.device)

    # Optional Q-advantage auxiliary head
    if need_p_feat and qadv_head is not None:
        p_feat = p_out[2][:, model.VAL_IDX].float()
        qa_pred = qadv_head(p_feat)
        qa_loss = (F.smooth_l1_loss(qa_pred, p_q_adv, reduction="none") * p_legal.float()).sum() / p_legal.float().sum().clamp_min(1.0)
    else:
        qa_loss = torch.zeros((), device=p_ids.device)

    # Optional direct search-value calibration on full-search batch
    if search_val_w > 0.0:
        pw_s = 0.5 * (p_v_search.clamp(-1.0, 1.0) + 1.0)
        vt_s = torch.stack([pw_s, 1.0 - pw_s, torch.zeros_like(pw_s)], dim=-1)
        vlp_s = torch.log_softmax(p_val_lg, -1)
        vce_s = -(vt_s * vlp_s).sum(-1)
        vsurp_s = 1.0 + val_surprise_w * (p_v_search - p_v_net).abs().clamp(0.0, 2.0)
        vsurp_s = vsurp_s / vsurp_s.mean().clamp_min(1e-6)
        sr_v_loss = (vce_s * vsurp_s).mean()
    else:
        sr_v_loss = torch.zeros((), device=p_ids.device)

    # 2. Value + Belief + OppAct + KataGo forward on full-trajectory minibatch
    v_bel_sp = v_bel_mv = v_bel_slot = None
    if (use_bel or use_belin) and v_priv_ids is not None:
        v_bel_sp, v_bel_mv, v_bel_slot = belief_targets(
            v_ids, v_priv_ids, v_priv_floats, model.cfg.n_species, model.cfg.n_moves,
        )
    need_v_feat = use_opp or use_kt or use_bel
    with torch.autocast(v_ids.device.type, dtype=torch.bfloat16, enabled=amp):
        if use_belin and v_bel_sp is not None:
            v_out = model(
                v_ids, v_floats.float(), v_legal_u8,
                features=need_v_feat, return_belief=True,
                belief_true=(v_bel_sp, v_bel_mv), belief_mix=belief_mix,
            )
        else:
            v_out = model(v_ids, v_floats.float(), v_legal_u8, features=need_v_feat)
    v_val_lg = v_out[1].float()
    pw_v = 0.5 * (v_target.clamp(-1.0, 1.0) + 1.0)
    vt_v = torch.stack([pw_v, 1.0 - pw_v, torch.zeros_like(pw_v)], dim=-1)
    vlp_v = torch.log_softmax(v_val_lg, -1)
    vce_vec = -(vt_v * vlp_v).sum(-1)
    if val_surprise_w > 0.0:
        vsurp = 1.0 + val_surprise_w * (v_target - v_net).abs().clamp(0.0, 2.0)
        vsurp = vsurp / vsurp.mean().clamp_min(1e-6)
        val_loss = (vce_vec * vsurp).mean()
    else:
        val_loss = vce_vec.mean()

    zero = torch.zeros((), device=p_ids.device)
    opp_loss = kt_loss = bel_loss = zero
    if need_v_feat:
        vx = v_out[2].float()
        if use_opp:
            none_cls = model.cfg.n_oppact - 1
            lab = v_oppact.long()
            ok = lab < none_cls
            ce_o = F.cross_entropy(model.oppact(vx[:, model.VAL_IDX]).float(), lab, reduction="none")
            opp_loss = (ce_o * ok.float()).sum() / ok.float().sum().clamp_min(1.0)
        if use_kt:
            ks, kn = katago_step_loss(model, vx, {
                "kt_own": v_ko, "kt_own_m": v_kom,
                "kt_opp": v_kp, "kt_opp_m": v_kpm,
                "kt_margin": v_km, "kt_ok": v_kok,
            })
            kt_loss = ks / kn.clamp_min(1.0)
        if use_bel and v_bel_sp is not None:
            sp_lg = model.belief_species(vx[:, model.VAL_IDX]).float()
            mv_lg = model.belief_moves(vx[:, model.OPP_SLICE]).float()
            bel_loss = belief_loss_from_logits(sp_lg, mv_lg, v_bel_sp, v_bel_mv, v_bel_slot)
    if use_belin and v_bel_sp is not None:
        int_bel = v_out[-1]
        if int_bel is not None:
            bel_loss = bel_loss + 0.5 * belief_loss_from_logits(int_bel[0].float(), int_bel[1].float(), v_bel_sp, v_bel_mv, v_bel_slot)

    loss = (
        pol_kl
        + mmd_kl_w * mmd_kl
        + entropy_floor_w * ent_pen
        + qadv_w * qa_loss
        + search_val_w * sr_v_loss
        + value_weight * val_loss
        + oppact_weight * opp_loss
        + katago_weight * kt_loss
        + belief_weight * bel_loss
    )
    return (
        loss, pol_kl.detach(), val_loss.detach(), ent_mean.detach(),
        mmd_kl.detach(), qa_loss.detach(), opp_loss.detach(), kt_loss.detach(), bel_loss.detach(),
    )


# --------------------------------------------------------------------------- #
# Built-in Search Uplift Litmus Evaluator (EMA + Search vs EMA Plain)
# --------------------------------------------------------------------------- #
@torch.inference_mode()
def eval_search_uplift(
    ema: LoxiasModel,
    scfg: ExItSearchConfig,
    tables: str,
    team_dirs: tuple[str, ...],
    team_shares: tuple[float, ...],
    device: torch.device,
    *,
    games: int = 100,
    seed: int = 54321,
    threads: int = 4,
    max_turns: int = 1000,
) -> dict:
    """Measure `EMA + search` vs `EMA plain (T=0)` to verify search scaling remains healthy during ExIt."""
    dt = torch.bfloat16 if device.type == "cuda" else (torch.float16 if device.type == "mps" else torch.float32)
    m_copy = LoxiasModel(ema.cfg).to(device=device, dtype=dt).eval().requires_grad_(False)
    for p_d, p_s in zip(m_copy.parameters(), ema.parameters()):
        p_d.copy_(p_s.to(dt))
    runner = ModelRunner(m_copy, device, dtype=dt, max_batch=2048)
    searcher = BatchedExItSearcher(runner, scfg, seed=seed)
    env = pkrl.Env(games, min(threads, 16), seed, tables, team_dirs, shares=team_shares, max_turns=max_turns)
    env.set_skip_events(True)
    obs = env.reset()
    done = torch.zeros(games, dtype=torch.bool)
    wins = losses = ties = 0
    g_idx = torch.arange(games)
    c_row = torch.where((g_idx % 2) == 0, 2 * g_idx, 2 * g_idx + 1)
    o_row = torch.where((g_idx % 2) == 0, 2 * g_idx + 1, 2 * g_idx)
    t0 = time.time()
    for _ in range(max_turns):
        valid = obs["valid"].bool()
        act = torch.zeros(2 * games, dtype=torch.uint8)
        c_act = c_row[valid[c_row] & (~done)]
        o_act = o_row[valid[o_row] & (~done)]
        if c_act.numel() > 0:
            lg, vv, _ = runner.forward(obs["ids"][c_act], obs["floats"][c_act], obs["legal"][c_act])
            out = searcher.search(env, obs, c_act, lg, vv, None)
            act[c_act] = out["policy"].argmax(-1).cpu().to(torch.uint8)
        if o_act.numel() > 0:
            lg, _, _ = runner.forward(obs["ids"][o_act], obs["floats"][o_act], obs["legal"][o_act])
            leg = obs["legal"][o_act].bool().to(device)
            act[o_act] = lg.masked_fill(~leg, float("-inf")).argmax(-1).cpu().to(torch.uint8)
        obs = env.step(act)
        newly = obs["ended"].bool() & (~done)
        if bool(newly.any()):
            for gi in torch.nonzero(newly).reshape(-1).tolist():
                oc = int(obs["outcome"][gi])
                sc = oc if (gi % 2 == 0) else -oc
                if sc > 0:
                    wins += 1
                elif sc < 0:
                    losses += 1
                else:
                    ties += 1
            done |= newly
            if bool(done.all()):
                break
    env.close()
    tot = wins + losses + ties
    score = (wins + 0.5 * ties) / max(1, tot)
    se = math.sqrt(max(score * (1.0 - score), 1e-9) / max(1, tot))
    elo = 400.0 * math.log10(max(score, 1e-4) / max(1.0 - score, 1e-4))
    return {
        "games": tot, "wins": wins, "losses": losses, "ties": ties,
        "score": round(score, 4), "se": round(se, 4), "elo": round(elo, 1),
        "seconds": round(time.time() - t0, 1),
        "ev_per_dec": round(runner.evals / max(1, searcher.stats.get("total_decisions", 1)), 1),
    }


def main() -> None:
    faulthandler.enable()
    if hasattr(signal, "SIGUSR1"):
        faulthandler.register(signal.SIGUSR1, all_threads=True)

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    root = Path(__file__).resolve().parents[2]
    ap.add_argument("--init", default=None, help="initial stateless LoxiasModel checkpoint (e.g. from distill_v65.py)")
    ap.add_argument("--tables", default=str(root / "selfplay" / "data" / "tables"))
    ap.add_argument("--teams-a", default=str(root / "selfplay" / "teams" / "superpool" / "gen1ou"))
    ap.add_argument("--teams-b", default=str(root / "selfplay" / "data" / "teams" / "hl_05_26" / "gen1ou"))
    ap.add_argument("--teams-c", default=str(root / "selfplay" / "teams" / "strong_teams2" / "gen1ou"))
    ap.add_argument("--shares", default="1,1,1")
    # Model architecture (used only when starting fresh without --init; --init loads exact cfg)
    ap.add_argument("--width", type=int, default=320)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--ff", type=int, default=896)
    ap.add_argument("--emb", type=int, default=32)
    ap.add_argument("--no-pair-bias", action="store_true")
    ap.add_argument("--no-last-token", action="store_true")
    ap.add_argument("--no-qk-norm", action="store_true")
    ap.add_argument("--no-belief-input", action="store_true")
    ap.add_argument("--belief-layer", type=int, default=3)
    ap.add_argument("--softcap", type=float, default=30.0)
    # High-throughput collection & KataGo Playout-Cap Randomization
    ap.add_argument("--games", type=int, default=512, help="concurrent games across lanes")
    ap.add_argument("--turns", type=int, default=32, help="steps per iteration per game")
    ap.add_argument("--lanes", type=int, default=2, help="overlapped Zig stepping lanes")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--scenario-frac", type=float, default=0.15)
    ap.add_argument("--fast-frac", type=float, default=0.75, help="playout-cap fast-turn fraction (0.75 = 4x more games/s)")
    ap.add_argument("--fast-mode", choices=("policy", "fast1ply"), default="policy", help="fast-turn action mode")
    ap.add_argument("--fast-temp", type=float, default=1.0)
    ap.add_argument("--fast-dir-alpha", type=float, default=0.30)
    ap.add_argument("--fast-dir-eps", type=float, default=0.15)
    ap.add_argument("--search-temp", type=float, default=1.0, help="sampling temperature on full-search turns")
    ap.add_argument("--rgsc-w", type=float, default=0.0, help="optional Regret-Guided Search Control priority weight")
    ap.add_argument("--max-batch", type=int, default=4096, help="max GPU forward batch size for search runner")
    ap.add_argument("--eg-rescore", type=int, default=10000)
    ap.add_argument("--ovo-per-step", type=int, default=32)
    # ExIt Search operator configuration (chosen default: pdeep_eq)
    ap.add_argument("--search-preset", choices=("pdeep_eq", "pdeep_qre", "pdeep_eq_d3", "gumbel_eq"), default="pdeep_eq")
    ap.add_argument("--worlds", type=int, default=4)
    ap.add_argument("--k-own", type=int, default=4)
    ap.add_argument("--k-opp", type=int, default=4)
    ap.add_argument("--two-sided", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--skip-prior", type=float, default=0.98)
    ap.add_argument("--pdeep-depth", type=int, default=2)
    ap.add_argument("--depth-ramp-iter", type=int, default=0, help="if >0, bump pdeep_depth from 2 -> 3 at this iter")
    ap.add_argument("--pdeep-lazy-s-fine", type=int, default=3)
    ap.add_argument("--pdeep-lazy-delta", type=float, default=0.12)
    ap.add_argument("--pdeep-exp-slot", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--tau", type=float, default=0.06, help="MMD equilibrium magnet/temperature")
    ap.add_argument("--qre-alpha", type=float, default=0.40, help="QRE Nash blend weight for pdeep_qre")
    ap.add_argument("--value-scale", type=float, default=50.0)
    ap.add_argument("--gumbel-sims", type=int, default=16)
    ap.add_argument("--search-1v1-budget", type=int, default=4000)
    ap.add_argument("--score-util-w", type=float, default=0.0)
    # Replay buffers & Pure-ExIt optimization
    ap.add_argument("--pol-buf-cap", type=int, default=300_000)
    ap.add_argument("--val-buf-cap", type=int, default=600_000)
    ap.add_argument("--pol-batch-size", type=int, default=1024)
    ap.add_argument("--val-batch-size", type=int, default=2048)
    ap.add_argument("--steps-per-iter", type=int, default=0, help="gradient steps per iter (0 = auto from new searched samples)")
    ap.add_argument("--replay-ratio", type=float, default=2.0, help="auto steps = new_searched * replay_ratio / pol_batch_size")
    ap.add_argument("--lambda-value", type=float, default=0.85)
    ap.add_argument("--v-search-blend", type=float, default=0.50, help="blend of V_search vs TD/MC z on searched turns")
    ap.add_argument("--search-val-w", type=float, default=0.25, help="extra direct V_search CE loss on full-search batch")
    ap.add_argument("--val-surprise-w", type=float, default=1.0)
    ap.add_argument("--regret-w", type=float, default=1.0)
    ap.add_argument("--mmd-kl", type=float, default=0.008)
    ap.add_argument("--mmd-ema", type=float, default=0.9995)
    ap.add_argument("--entropy-floor", type=float, default=0.35, help="soft entropy floor preventing PPO-style collapse")
    ap.add_argument("--entropy-floor-w", type=float, default=0.05)
    ap.add_argument("--value-weight", type=float, default=1.5)
    ap.add_argument("--value-trunk-scale", type=float, default=0.5)
    ap.add_argument("--qadv-w", type=float, default=0.15)
    ap.add_argument("--oppact-weight", type=float, default=0.10)
    ap.add_argument("--katago-weight", type=float, default=0.12)
    ap.add_argument("--belief-weight", type=float, default=0.08)
    ap.add_argument("--value-warmup", type=int, default=5, help="initial iters updating value/aux heads before policy")
    # Optimizer & LR schedule (Muon + WSD/Cosine)
    ap.add_argument("--optimizer", choices=("muon", "adamw"), default="muon")
    ap.add_argument("--muon-lr-ratio", type=float, default=0.8)
    ap.add_argument("--muon-momentum", type=float, default=0.95)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--grad-clip", type=float, default=0.5)
    ap.add_argument("--lr-schedule", choices=("wsd", "cosine"), default="wsd")
    ap.add_argument("--lr-max", type=float, default=1e-4)
    ap.add_argument("--lr-min", type=float, default=1e-5)
    ap.add_argument("--lr-warmup-iters", type=int, default=40)
    ap.add_argument("--cooldown-from", type=int, default=0)
    ap.add_argument("--cooldown-iters", type=int, default=400)
    ap.add_argument("--cooldown-shape", choices=("sqrt", "cosine"), default="sqrt")
    ap.add_argument("--cooldown-save-every", type=int, default=50)
    ap.add_argument("--stop-after-cooldown", action="store_true")
    ap.add_argument("--ema", type=float, default=0.998)
    # PFSP opponent pool (diverse opponents -> calibrated value head!)
    ap.add_argument("--pool-frac", type=float, default=0.30)
    ap.add_argument("--pool-size", type=int, default=20)
    ap.add_argument("--pool-every", type=int, default=50)
    ap.add_argument("--pool-switch-every", type=int, default=2)
    ap.add_argument("--pool-anchor", action="append", default=[])
    # Eval, checkpointing & runtime
    ap.add_argument("--iterations", type=int, default=100_000)
    ap.add_argument("--eval-opponent", action="append", default=[])
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--eval-games", type=int, default=1000)
    ap.add_argument("--eval-search-games", type=int, default=0, help="if >0, also measure EMA+search vs EMA plain")
    ap.add_argument("--eval-seed", type=int, default=12345)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--compile", choices=("auto", "on", "off"), default="auto")
    ap.add_argument("--max-turns", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    amp = device.type == "cuda"
    torch.manual_seed(args.seed)
    threads = args.threads or available_cpus()
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    team_dirs, team_shares = parse_team_mix(args.teams_a, args.teams_b, args.teams_c, args.shares)

    latest = out / "latest.pt"
    ck = torch.load(latest, map_location=device, weights_only=False) if latest.exists() else None
    init_ck = None
    if ck is not None:
        cfg = LoxiasConfig(**ck["cfg"])
    elif args.init:
        init_ck = torch.load(os.path.expanduser(args.init), map_location="cpu", weights_only=False)
        if not (isinstance(init_ck, dict) and "cfg" in init_ck and init_ck["cfg"].get("arch") == "loxias"):
            raise ValueError(
                f"{args.init} is not a stateless LoxiasModel checkpoint. "
                f"First distill it into a stateless LoxiasModel (any size) via:\n"
                f"  python selfplay/py/distill_v65.py runs/init_loxias --teacher {args.init} "
                f"--width {args.width} --layers {args.layers} --ff {args.ff} --iterations 150"
            )
        cfg = LoxiasConfig(**init_ck["cfg"])
    else:
        use_belin = not args.no_belief_input
        cfg = LoxiasConfig(
            d=args.width, layers=args.layers, ff=args.ff, emb=args.emb,
            pair_bias=not args.no_pair_bias,
            oppact_head=args.oppact_weight > 0,
            katago_heads=args.katago_weight > 0,
            belief_heads=(args.belief_weight > 0) or use_belin,
            last_token=not args.no_last_token,
            qk_norm=not args.no_qk_norm,
            belief_input=use_belin,
            belief_layer=args.belief_layer,
            softcap=args.softcap,
        )

    model = LoxiasModel(cfg).to(device)
    model.value_trunk_scale = args.value_trunk_scale
    ema = LoxiasModel(cfg).to(device)
    mmd_model = LoxiasModel(cfg).to(device) if args.mmd_kl > 0 else None
    qadv_head = ActionAdvHead(cfg.d).to(device) if args.qadv_w > 0 else None

    if ck is not None:
        model.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        if mmd_model is not None:
            mmd_model.load_state_dict(ck.get("mmd_model") or ck["ema"])
        if qadv_head is not None and "qadv_head" in ck:
            qadv_head.load_state_dict(ck["qadv_head"])
    elif init_ck is not None:
        sd = init_ck.get("ema") or init_ck["model"]
        model.load_state_dict(sd, strict=False)
        ema.load_state_dict(model.state_dict())
        if mmd_model is not None:
            mmd_model.load_state_dict(model.state_dict())
    else:
        ema.load_state_dict(model.state_dict())
        if mmd_model is not None:
            mmd_model.load_state_dict(model.state_dict())
    ema.eval().requires_grad_(False)
    if mmd_model is not None:
        mmd_model.eval().requires_grad_(False)

    # Optimizer (MuonAdamW + optional qadv_head)
    if args.optimizer == "muon":
        groups = split_muon_param_groups(
            model, lr=args.lr_max, weight_decay=args.weight_decay,
            muon_lr_ratio=args.muon_lr_ratio, muon_momentum=args.muon_momentum,
        )
        if qadv_head is not None:
            groups.append({"params": list(qadv_head.parameters()), "role": "adamw", "lr": args.lr_max * 2.0, "weight_decay": args.weight_decay})
        opt = MuonAdamW(groups)
    else:
        params = list(model.parameters()) + (list(qadv_head.parameters()) if qadv_head is not None else [])
        opt = torch.optim.AdamW(params, lr=args.lr_max, weight_decay=args.weight_decay)

    all_train_params = list(model.parameters()) + (list(qadv_head.parameters()) if qadv_head is not None else [])
    state = {"iteration": 0, "seen_dec": 0, "seen_searched": 0, "games": 0, "ema_steps": 0}
    if ck is not None:
        try:
            opt.load_state_dict(ck["opt"])
        except Exception:  # noqa: BLE001
            try:
                ok_opt = load_optimizer(opt, ck["opt"], all_train_params)
                if not ok_opt:
                    log(out, "optimizer layout changed on resume; keeping fresh optimizer moments")
            except Exception as e:  # noqa: BLE001
                log(out, f"starting fresh optimizer on resume ({type(e).__name__}: {str(e)[:120]})")
        state = ck["state"]
        log(out, f"resumed train_exit at iter {state['iteration']} (games={state['games']:,}, searched={state['seen_searched']:,})")

    use_compile = args.compile == "on" or (args.compile == "auto" and device.type == "cuda")
    step_fn = flat_pure_exit_step
    if use_compile:
        try:
            step_fn = torch.compile(flat_pure_exit_step, dynamic=False)
        except Exception as e:  # noqa: BLE001
            log(out, f"torch.compile unavailable for train step ({type(e).__name__}): eager")

    # Environments & Search Runner (bf16 on CUDA, safe pow2 fp16 on MPS, f32 on CPU)
    envs = make_envs(
        args.games, threads, args.seed, args.tables, team_dirs,
        lanes=args.lanes, shares=team_shares, max_turns=args.max_turns,
        scenario_frac=args.scenario_frac,
    )
    pool_sz = envs[0].pool_sizes_multi()
    inf_dt = torch.bfloat16 if device.type == "cuda" else (torch.float16 if device.type == "mps" else torch.float32)
    act_model = LoxiasModel(cfg).to(device=device, dtype=inf_dt).eval().requires_grad_(False)
    for p_d, p_s in zip(act_model.parameters(), ema.parameters()):
        p_d.copy_(p_s.to(inf_dt))
    runner = ModelRunner(
        act_model, device, dtype=inf_dt, max_batch=args.max_batch,
        score_util_w=args.score_util_w, qadv_head=qadv_head, compile_model=use_compile,
    )
    scfg = make_exit_search_config(args)
    searcher = BatchedExItSearcher(runner, scfg, seed=args.seed + 199)
    fast_searcher = None
    if args.fast_frac > 0.0 and args.fast_mode == "fast1ply":
        fcfg = ExItSearchConfig(
            mode="pdeep", worlds=2, k_own=3, k_opp=3, pdeep_depth=1, pdeep_s1=1,
            pdeep_root_solver="mmd_eq", tau=max(args.tau, 0.08),
            two_sided=False, whole_teams=True, skip_prior=args.skip_prior,
        )
        fast_searcher = BatchedExItSearcher(runner, fcfg, seed=args.seed + 251)

    collect_priv = cfg.belief_heads or cfg.belief_input
    collector = FastExItCollector(
        envs, device, args.turns, cfg, runner, searcher, fast_searcher,
        fast_frac=args.fast_frac, fast_temp=args.fast_temp,
        fast_dir_alpha=args.fast_dir_alpha, fast_dir_eps=args.fast_dir_eps,
        search_temp=args.search_temp, rgsc_w=args.rgsc_w,
        collect_priv=collect_priv, eg_rescore=args.eg_rescore, ovo_per_step=args.ovo_per_step,
        seed=args.seed,
    )

    # PFSP opponent pool
    pool, pool_model, pool_runner = None, None, None
    pool_entry, pool_iters_left = None, 0
    if args.pool_frac > 0.0:
        pool = V5OpponentPool(out, max_size=args.pool_size, seed=args.seed)
        if ck is not None and "pool" in ck:
            pool.load_state_dict(ck["pool"])
        if not pool.entries:
            pool.add(state["iteration"], ema)
        for spec in args.pool_anchor:
            if not spec or spec == "none":
                continue
            name, _, player_spec = spec.partition("=")
            if not player_spec:
                name, player_spec = os.path.basename(spec.split(":", 1)[-1]), spec
            pool.add_external(name, player_spec, evalmod.make_player(player_spec, device))
        if ck is not None and "pool_ext" in ck:
            pool.load_ext_state_dict(ck["pool_ext"])
        pool_model = LoxiasModel(cfg).to(device=device, dtype=inf_dt).eval().requires_grad_(False)
        pool_runner = ModelRunner(pool_model, device, dtype=inf_dt, max_batch=args.max_batch, compile_model=use_compile)
        collector.set_pool(pool_runner, args.pool_frac)

    # Replay buffers
    e0 = envs[0]
    pol_buf = PolicySearchBuffer(args.pol_buf_cap, e0.IDS, e0.FLOATS, e0.SLOTS, e0.PRIV_IDS, e0.PRIV_FLOATS, collect_priv)
    val_buf = ValueTrajBuffer(args.val_buf_cap, e0.IDS, e0.FLOATS, e0.SLOTS, e0.PRIV_IDS, e0.PRIV_FLOATS, collect_priv)
    if ck is not None:
        if "pol_buf" in ck:
            pol_buf.load_state_dict(ck["pol_buf"])
        if "val_buf" in ck:
            val_buf.load_state_dict(ck["val_buf"])

    # Eval opponents
    opponents = []
    chosen = [] if args.eval_opponent == ["none"] else (args.eval_opponent or [f"w10000=pv:{evalmod.REFERENCE}"])
    for spec in chosen:
        name, _, player = spec.partition("=")
        if not player:
            name, player = os.path.basename(spec.split(":", 1)[-1]), spec
        opponents.append((name, evalmod.make_player(player, device)))

    def run_eval(it: int) -> None:
        ema.eval()
        cand = evalmod.SelfPlayPlayer(ema)
        for name, opp in opponents:
            for temp in (1.0, 0.0):
                r = evalmod.play(
                    cand, opp, games=args.eval_games, tables=args.tables,
                    teams=team_dirs, shares=team_shares, threads=threads,
                    seed=args.eval_seed, temperature=temp, device=device, max_turns=args.max_turns,
                )
                log(out, f"eval iter {it} T={temp:g} vs {name}: {100 * r['score']:.1f}% ± {100 * r['se']:.1f} "
                         f"({r['wins']}-{r['losses']}-{r['ties']} of {r['games']}, {r['seconds']} s)")
                with open(out / "eval.jsonl", "a") as f:
                    f.write(json.dumps({"iteration": it, "games_seen": state["games"], "opponent": name, "temp": temp, **r}) + "\n")
        if args.eval_search_games > 0:
            rs = eval_search_uplift(
                ema, scfg, args.tables, team_dirs, team_shares, device,
                games=args.eval_search_games, seed=args.eval_seed + 7, threads=threads, max_turns=min(args.max_turns, 300),
            )
            log(out, f"litmus iter {it} EMA+search vs EMA(T=0): {100 * rs['score']:.1f}% ± {100 * rs['se']:.1f} "
                     f"({rs['wins']}-{rs['losses']}-{rs['ties']}, Elo={rs['elo']:+.1f}, ev/d={rs['ev_per_dec']}, {rs['seconds']} s)")
            with open(out / "eval.jsonl", "a") as f:
                f.write(json.dumps({"iteration": it, "games_seen": state["games"], "opponent": "self_search_uplift", **rs}) + "\n")

    def save_latest(tag: str | None = None) -> None:
        if not all(bool(torch.isfinite(p).all()) for p in model.parameters()):
            return
        if tag is not None:
            p = out / f"ema_{tag}.pt"
            torch.save({"cfg": asdict(cfg), "model": ema.state_dict(), "iteration": state["iteration"]}, p.with_suffix(".tmp"))
            os.replace(p.with_suffix(".tmp"), p)
            return
        payload = {
            "cfg": asdict(cfg), "model": model.state_dict(), "ema": ema.state_dict(),
            "opt": opt.state_dict(), "state": state, "args": vars(args),
        }
        if mmd_model is not None:
            payload["mmd_model"] = mmd_model.state_dict()
        if qadv_head is not None:
            payload["qadv_head"] = qadv_head.state_dict()
        if pool is not None:
            payload["pool"] = pool.state_dict()
            if pool.externals:
                payload["pool_ext"] = pool.ext_state_dict()
        payload["pol_buf"] = pol_buf.state_dict()
        payload["val_buf"] = val_buf.state_dict()
        torch.save(payload, latest.with_suffix(".tmp"))
        os.replace(latest.with_suffix(".tmp"), latest)

    m_params = list(model.parameters())
    e_params = list(ema.parameters())
    mmd_params = list(mmd_model.parameters()) if mmd_model is not None else None
    val_head_ids = {id(p) for p in model.value_head.parameters()}
    for nm in ("oppact", "katago_own", "katago_opp", "katago_margin", "belief_species", "belief_moves"):
        if hasattr(model, nm):
            val_head_ids |= {id(p) for p in getattr(model, nm).parameters()}

    gpu_mon = GpuMonitor(device) if device.type == "cuda" else None
    share_fmt = "/".join(f"{100 * s:.1f}%" for s in team_shares)
    log(out, f"train_exit (PURE ExIt, 0 PPO): LoxiasModel {count_parameters(model):,} params "
             f"(d={cfg.d} L={cfg.layers} ff={cfg.ff} belin={cfg.belief_input}@{cfg.belief_layer}) | "
             f"search={args.search_preset}(d={scfg.pdeep_depth},w={scfg.worlds},lazy=1+{scfg.pdeep_lazy_s_fine},exp={scfg.pdeep_exp_slot},solver={scfg.pdeep_root_solver}) "
             f"fast_frac={args.fast_frac:g}({args.fast_mode}) | {args.games}x{args.turns} ({args.lanes} lanes, {threads}t) "
             f"pool={args.pool_frac:g} teams={pool_sz}({share_fmt}) on {device} ({inf_dt})")

    if state["iteration"] == 0 and args.eval_every > 0:
        run_eval(0)

    def _stop(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _stop)

    try:
        while state["iteration"] < args.iterations:
            it = state["iteration"] + 1
            if args.depth_ramp_iter > 0 and it == args.depth_ramp_iter and scfg.pdeep_depth < 3:
                scfg.pdeep_depth = 3
                log(out, f"iter {it}: ramped pdeep_depth -> 3")

            # Sync inference runner from EMA weights in-place (zero allocation)
            with torch.no_grad():
                for p_d, p_s in zip(act_model.parameters(), ema.parameters()):
                    p_d.copy_(p_s.to(inf_dt))

            # Sample PFSP opponent
            if pool is not None and (pool_iters_left <= 0 or pool_entry is None):
                pool_entry = pool.sample_for_collector(pool_model, collector)
                # Ensure pool_model matches inference dtype
                if pool_entry is not None and not pool_entry.get("external", False):
                    with torch.no_grad():
                        for p in pool_model.parameters():
                            if p.dtype != inf_dt:
                                p.data = p.data.to(inf_dt)
                pool_iters_left = args.pool_switch_every
            if pool is not None:
                pool_iters_left -= 1
            trained_pool_entry = pool_entry

            # 1. Collect ExIt games (overlapped Zig stepping + flat-GPU equilibrium search + playout-cap!)
            t0 = time.time()
            b, boot, s_stats = collector.collect(amp)
            t_col = time.time() - t0
            pg, ps = collector.last_pool_stats
            if pool is not None:
                pool.update_entry(trained_pool_entry, pg, ps)

            # 2. Compute TD(lambda) / MC outcome targets + KataGo auxiliary targets (CPU, vectorized)
            _, tgt_v3 = targets(b, boot, 0.5, args.lambda_value, probs_key="probs")
            tgt_v = (tgt_v3[..., 0] - tgt_v3[..., 1]).float()
            # Apply exact 1v1 endgame rescore where available
            eg_ok = b["eg_ok"]
            if bool(eg_ok.any()):
                tgt_v = torch.where(eg_ok, b["eg_val"].clamp(-1.0, 1.0), tgt_v)

            kt = katago_targets(b["ids"], b["floats"], b["valid"], b["first"], b["ended"], b["outcome"]) if (args.katago_weight > 0 and cfg.katago_heads) else None

            # Populate PolicySearchBuffer (ONLY full-search turns!)
            sr_mask = b["searched"] & b["valid"]
            n_sr = int(sr_mask.sum().item())
            if n_sr > 0:
                p_batch = {
                    "ids": b["ids"][sr_mask],
                    "floats": b["floats"][sr_mask],
                    "legal": b["legal"][sr_mask],
                    "pi_search": b["pi_search"][sr_mask],
                    "pi_prior": b["pi_prior"][sr_mask],
                    "q_adv": b["q_adv"][sr_mask],
                    "regret": b["regret"][sr_mask],
                    "v_search": b["v_search"][sr_mask],
                    "v_mc": tgt_v[sr_mask],
                    "v_net": b["v_net"][sr_mask],
                }
                if collect_priv:
                    p_batch["priv_ids"] = b["priv_ids"][sr_mask]
                    p_batch["priv_floats"] = b["priv_floats"][sr_mask]
                pol_buf.add_batch(p_batch)

            # Populate ValueTrajBuffer (ALL valid learner turns: full + fast!)
            v_mask = b["valid"]
            n_dec = int(v_mask.sum().item())
            if n_dec > 0:
                # Blend MC outcome z with V_search on searched turns; pure MC outcome on fast turns!
                v_blend = torch.where(
                    sr_mask,
                    (1.0 - args.v_search_blend) * tgt_v + args.v_search_blend * b["v_search"],
                    tgt_v,
                )
                v_batch = {
                    "ids": b["ids"][v_mask],
                    "floats": b["floats"][v_mask],
                    "legal": b["legal"][v_mask],
                    "v_target": v_blend[v_mask],
                    "v_net": b["v_net"][v_mask],
                    "oppact": b["oppact"][v_mask],
                }
                if kt is not None:
                    v_batch["kt_own"] = kt["kt_own"][v_mask].half()
                    v_batch["kt_own_m"] = kt["kt_own_m"][v_mask]
                    v_batch["kt_opp"] = kt["kt_opp"][v_mask].half()
                    v_batch["kt_opp_m"] = kt["kt_opp_m"][v_mask]
                    v_batch["kt_margin"] = kt["kt_margin"][v_mask].half()
                    v_batch["kt_ok"] = kt["kt_ok"][v_mask]
                else:
                    v_batch["kt_own"] = torch.zeros((n_dec, 6, 2), dtype=torch.float16)
                    v_batch["kt_own_m"] = torch.zeros((n_dec, 6), dtype=torch.bool)
                    v_batch["kt_opp"] = torch.zeros((n_dec, 6, 2), dtype=torch.float16)
                    v_batch["kt_opp_m"] = torch.zeros((n_dec, 6), dtype=torch.bool)
                    v_batch["kt_margin"] = torch.zeros((n_dec, 2), dtype=torch.float16)
                    v_batch["kt_ok"] = torch.zeros((n_dec,), dtype=torch.bool)
                if collect_priv:
                    v_batch["priv_ids"] = b["priv_ids"][v_mask]
                    v_batch["priv_floats"] = b["priv_floats"][v_mask]
                val_buf.add_batch(v_batch)

            games_it = int(b["ended"].sum().item())
            state["seen_dec"] += n_dec
            state["seen_searched"] += n_sr
            state["games"] += games_it

            # 3. Pure-ExIt Optimization Steps (zero PPO policy loss!)
            lr, in_cooldown = _exit_lr_schedule(
                it, schedule=args.lr_schedule, lr_max=args.lr_max, lr_min=args.lr_min,
                warmup_iters=args.lr_warmup_iters, total_iters=args.iterations,
                cooldown_from=args.cooldown_from, cooldown_iters=args.cooldown_iters,
                cooldown_shape=args.cooldown_shape,
            )
            set_optimizer_lr(opt, lr)
            warm = it <= args.value_warmup
            t_bel_mix = torch.zeros((), dtype=torch.float32, device=device)

            n_steps = args.steps_per_iter if args.steps_per_iter > 0 else max(1, int(round(max(n_sr, 1) * args.replay_ratio / max(args.pol_batch_size, 1))))
            can_train = pol_buf.size >= args.pol_batch_size and val_buf.size >= args.val_batch_size

            t1 = time.time()
            sums = {k: 0.0 for k in ("loss", "pol_kl", "val_ce", "ent", "mmd", "qadv", "opp", "kt", "bel")}
            ran_steps = 0
            if can_train:
                model.train()
                if qadv_head is not None:
                    qadv_head.train()
                for _ in range(n_steps):
                    pb = pol_buf.sample(args.pol_batch_size, device)
                    vb = val_buf.sample(args.val_batch_size, device)
                    opt.zero_grad(set_to_none=True)
                    loss, pkl, vce, ent, mkl, qa, op, kt_l, bl = step_fn(
                        model, qadv_head, mmd_model,
                        pb["ids"], pb["floats"], pb["legal"], pb["pi_search"], pb["pi_prior"],
                        pb["q_adv"], pb["regret"], pb["v_search"], pb["v_mc"], pb["v_net"],
                        pb.get("priv_ids"), pb.get("priv_floats"),
                        vb["ids"], vb["floats"], vb["legal"], vb["v_target"], vb["v_net"], vb["oppact"],
                        vb.get("priv_ids"), vb.get("priv_floats"),
                        vb["kt_own"], vb["kt_own_m"], vb["kt_opp"], vb["kt_opp_m"], vb["kt_margin"], vb["kt_ok"],
                        t_bel_mix, amp,
                        args.regret_w, args.mmd_kl, args.entropy_floor, args.entropy_floor_w,
                        args.qadv_w, args.value_weight, args.val_surprise_w,
                        args.oppact_weight, args.katago_weight, args.belief_weight, args.search_val_w,
                    )
                    loss.backward()
                    if warm:
                        for p in m_params:
                            if id(p) not in val_head_ids:
                                p.grad = None
                    gn = torch.nn.utils.clip_grad_norm_(all_train_params, args.grad_clip)
                    if bool(torch.isfinite(gn)) and bool(torch.isfinite(loss.detach())):
                        opt.step()
                        with torch.no_grad():
                            torch._foreach_lerp_(e_params, m_params, 1.0 - args.ema)
                            if mmd_params is not None:
                                state["ema_steps"] += 1
                                d_m = max(1.0 - args.mmd_ema, 1.0 / (state["ema_steps"] + 1))
                                torch._foreach_lerp_(mmd_params, m_params, d_m)
                        sums["loss"] += float(loss.detach())
                        sums["pol_kl"] += float(pkl)
                        sums["val_ce"] += float(vce)
                        sums["ent"] += float(ent)
                        sums["mmd"] += float(mkl)
                        sums["qadv"] += float(qa)
                        sums["opp"] += float(op)
                        sums["kt"] += float(kt_l)
                        sums["bel"] += float(bl)
                        ran_steps += 1
            t_tr = time.time() - t1

            state["iteration"] = it
            tot_t = max(t_col + t_tr, 1e-6)
            dps = n_dec / tot_t
            gps = games_it / tot_t
            ev_per_sr = s_stats.get("evals", 0) / max(1, s_stats.get("searched_decisions", 1))
            flips = s_stats.get("argmax_flips", 0)
            sr_ent = s_stats.get("ent_sr_sum", 0.0) / max(1, s_stats.get("searched_decisions", 1))
            div = max(1, ran_steps)
            gpu_s = gpu_mon.report([(t0, t0 + t_col, "col"), (t1, t1 + t_tr, "tr")]) if gpu_mon is not None else ""
            log(out, f"iter {it} games={state['games']:,} (+{games_it}, {gps:.1f} g/s, {dps:,.0f} dec/s) "
                     f"sr={n_sr:,} (ev/sr={ev_per_sr:.1f} flips={flips} H_sr={sr_ent:.2f}) | "
                     f"pol_kl={sums['pol_kl']/div:.4f} val_ce={sums['val_ce']/div:.4f} H={sums['ent']/div:.3f} "
                     f"mmd={sums['mmd']/div:.4f} qa={sums['qadv']/div:.4f} bel={sums['bel']/div:.4f} | "
                     f"lr={lr:.2e} steps={ran_steps} buf={pol_buf.size//1000}k/{val_buf.size//1000}k | "
                     f"col={t_col:.2f}s tr={t_tr:.2f}s{gpu_s}")

            if pool is not None and args.pool_every > 0 and it % args.pool_every == 0:
                pool.add(it, ema)
            if args.save_every > 0 and it % args.save_every == 0:
                save_latest()
                save_latest(tag=str(it))
            if in_cooldown and args.cooldown_save_every > 0 and it % args.cooldown_save_every == 0:
                save_latest(tag=str(it))
            if args.eval_every > 0 and it % args.eval_every == 0:
                run_eval(it)
            if args.stop_after_cooldown and args.cooldown_from > 0 and it >= args.cooldown_from + args.cooldown_iters:
                save_latest()
                save_latest(tag=str(it))
                log(out, f"cooldown completed at iter {it}; stopping cleanly (ready for swa_ckpts.py)")
                break
    except KeyboardInterrupt:
        log(out, f"stopped at iter {state['iteration']}: saving latest.pt")
    finally:
        if state["iteration"] > 0:
            save_latest()
        collector.close()


if __name__ == "__main__":
    main()
