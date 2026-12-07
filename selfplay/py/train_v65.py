"""High-throughput stateless Muon PPO/SPO trainer for v6.5 LoxiasModel (~8.74M) on libpkrl.

v6.5 upgrades over train_v6.py (MewsTruck Items 2-5 + 3-way equal team mixture):
  - 3-way equal team mix: 33.3% superpool / 33.3% hl_05_26 / 33.3% strong_teams2 (Scheibo Elo >= 1400).
  - Item 2 (`belin`): Closed-info intermediate belief feedback into encoder (belief_input=True, belief_layer=3)
    with 50/50 intermediate + final belief supervision and zero inference leak.
  - Item 3 (Scenarios + Exact 1v1 Rescoring): Mid/endgame synthetic scenario reservoir (--scenario-frac 0.15)
    plus overlapped parallel exact 1v1 expectimax/Nash rescoring (--eg-rescore 10000 --ovo-per-step 32)
    replacing noisy rollout value targets with exact Nash outcomes on active 1v1 states.
  - Item 4 (Early Resignation): Mutual-agreement early resignation (--resign-thresh 0.03 --resign-streak 2)
    on pure self-play games with 10% unresigned calibration audit logging resign_rate and resign_fp, while
    excluding resigned games from KataGo end-state ownership targets.
  - Item 5 (WSD + Cooldown + SWA + Softcap): Warmup-Stable-Decay LR schedule (--lr-schedule wsd, lr_max=4e-5,
    muon_lr_ratio=0.5, explicit --cooldown-from/--cooldown-iters with frozen upward lr_mult), policy logit
    softcap=30.0, single-epoch bs=4096x4, and frequent cooldown checkpoint saves for swa_ckpts.py.

Usage:
    python selfplay/py/train_v65.py OUT_DIR --init PATH [options]
"""
from __future__ import annotations

import argparse
import faulthandler
import json
import math
import os
import signal
import sys
import threading
import time
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evaluate as evalmod  # noqa: E402
from cpus import available_cpus  # noqa: E402
from distill_v65 import parse_team_mix  # noqa: E402
from loxias_model import (  # noqa: E402
    LoxiasConfig,
    LoxiasModel,
    belief_loss_from_logits,
    belief_targets,
    upgrade_policy_state_dict_to_mole,
    zero_init_policy_mlp_residual,
)
from model import PrivCritic, count_parameters, katago_step_loss, katago_targets, trim_events  # noqa: E402
from muon import MuonAdamW, set_optimizer_lr, split_muon_param_groups  # noqa: E402
from train_selfplay import (  # noqa: E402
    NEG,
    GpuMonitor,
    cap_and_filter,
    load_optimizer,
    log,
    lr_schedule,
    make_envs,
    oppact_classes,
    targets,
)
from train_v5 import V5OpponentPool  # noqa: E402


def lr_schedule_v65(
    seen: float,
    decisions_per_step: int,
    start_iteration: float = 50.0,
    schedule: str = "wsd",
    lr_max: float = 4e-5,
    lr_min: float = 3e-6,
    lr_warmup_iters: int = 100,
    lr_total_decisions: float = 10e9,
    iteration: int = 1,
    cooldown_from: int = 0,
    cooldown_iters: int = 400,
    cooldown_shape: str = "sqrt",
) -> tuple[float, float, bool]:
    """Learning rate and magnet schedules with v6.5 WSD (Warmup-Stable-Decay) support.
    Returns (lr, magnet, in_cooldown)."""
    if schedule != "wsd":
        lr, magnet = lr_schedule(
            seen, decisions_per_step, start_iteration,
            schedule=schedule, lr_max=lr_max, lr_min=lr_min,
            lr_warmup_iters=lr_warmup_iters, lr_total_decisions=lr_total_decisions, iteration=iteration,
        )
        return lr, magnet, False

    i = start_iteration + seen / 5e6
    scale = math.sqrt(decisions_per_step / 24576.0)
    magnet = 0.05 / (i ** 0.3)
    in_cooldown = cooldown_from > 0 and iteration >= cooldown_from
    if in_cooldown:
        prog = min(1.0, max(0.0, (iteration - cooldown_from + 1) / max(cooldown_iters, 1)))
        if cooldown_shape == "cosine":
            decay = 0.5 * (1.0 + math.cos(math.pi * prog))
        else:
            # 1 - sqrt(prog) WSD cooldown (Hägele et al. / MewsTruck)
            decay = max(0.0, 1.0 - math.sqrt(prog))
        lr = lr_min + (lr_max - lr_min) * decay
    else:
        lr = lr_max
        if lr_warmup_iters > 0 and iteration <= lr_warmup_iters:
            w = 0.1 + 0.9 * (iteration / lr_warmup_iters)
            lr *= w
    return lr * scale, magnet, in_cooldown


class _StepperV65(threading.Thread):
    """One lane's pre-step work (exact 1v1 rescore) + environment step (with optional resignation) in background."""

    def __init__(self, env, actions: torch.Tensor, resign: torch.Tensor | None = None, pre=None):
        super().__init__(daemon=True)
        self.env, self.actions, self.resign, self.pre = env, actions, resign, pre
        self.error, self.result = None, None
        self.start()

    def run(self):
        try:
            if self.pre is not None:
                self.result = self.pre()
            self.env.step(self.actions, resign=self.resign)
        except BaseException as e:  # noqa: BLE001
            self.error = e

    def wait(self):
        self.join()
        if self.error is not None:
            raise self.error
        return self.result


class _LaneWorker:
    """Persistent daemon thread for one lane's pre-step (1v1 rescore) + env.step(), avoiding per-turn thread spawns."""

    def __init__(self, env):
        self.env = env
        self._start_ev = threading.Event()
        self._done_ev = threading.Event()
        self._stop = False
        self._actions = None
        self._resign = None
        self._pre = None
        self._result = None
        self._error = None
        self._busy = False
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while True:
            self._start_ev.wait()
            self._start_ev.clear()
            if self._stop:
                return
            self._result = None
            self._error = None
            try:
                if self._pre is not None:
                    self._result = self._pre()
                self.env.step(self._actions, resign=self._resign)
            except BaseException as e:  # noqa: BLE001
                self._error = e
            self._done_ev.set()

    def submit(self, actions: torch.Tensor, resign: torch.Tensor | None = None, pre=None) -> None:
        self._actions = actions
        self._resign = resign
        self._pre = pre
        self._busy = True
        self._done_ev.clear()
        self._start_ev.set()

    def wait(self):
        if not self._busy:
            return None
        self._done_ev.wait()
        self._busy = False
        err = self._error
        res = self._result
        self._actions = None
        self._resign = None
        self._pre = None
        if err is not None:
            raise err
        return res

    def close(self) -> None:
        if self._busy:
            try:
                self.wait()
            except Exception:  # noqa: BLE001
                pass
        self._stop = True
        self._start_ev.set()
        self._thread.join(timeout=2.0)


def _act_forward(model: LoxiasModel, ids: torch.Tensor, floats: torch.Tensor, legal: torch.Tensor, amp: bool):
    with torch.autocast(ids.device.type, dtype=torch.bfloat16, enabled=amp):
        return model(ids, floats.bfloat16() if amp else floats, legal)


def _act_policy_only(model: LoxiasModel, ids: torch.Tensor, floats: torch.Tensor, legal: torch.Tensor, amp: bool):
    with torch.autocast(ids.device.type, dtype=torch.bfloat16, enabled=amp):
        return model(ids, floats.bfloat16() if amp else floats, legal, policy_only=True)


def _ref_logp_forward(model: LoxiasModel, ids: torch.Tensor, floats: torch.Tensor, legal: torch.Tensor, amp: bool) -> torch.Tensor:
    with torch.autocast(ids.device.type, dtype=torch.bfloat16, enabled=amp):
        rl, _ = model(ids, floats.bfloat16() if amp else floats.float(), legal, policy_only=True)
    return torch.log_softmax(rl.float().masked_fill(legal == 0, NEG), -1).clamp_min(NEG)


def _act_forward_feat(model: LoxiasModel, ids: torch.Tensor, floats: torch.Tensor, legal: torch.Tensor, amp: bool):
    with torch.autocast(ids.device.type, dtype=torch.bfloat16, enabled=amp):
        logits, value, x = model(ids, floats.bfloat16() if amp else floats, legal, features=True)
        return logits, value, x[:, 0]


class StatelessCollectorV65:
    """Stateless libpkrl collector with v6.5 exact 1v1 rescoring, mutual-agreement early resignation + calibration audit."""

    def __init__(
        self, envs, device: torch.device, turns: int, cfg: LoxiasConfig,
        act_fn=None, act_feat_fn=None, act_pol_fn=None,
        collect_priv: bool = True, use_critic: bool = False,
        double_buffer: bool = False,
        eg_rescore: int = 10000, ovo_per_step: int = 32,
        resign_thresh: float = 0.03, resign_streak: int = 2,
        resign_cal_frac: float = 0.10, resign_min_turn: int = 6,
        seed: int = 0,
    ):
        self.envs = list(envs)
        self.device = device
        self.turns = turns
        self.cfg = cfg
        self.n_moves, self.n_species = cfg.n_moves, cfg.n_species
        self.act_fn = act_fn or _act_forward
        self.act_feat_fn = act_feat_fn or _act_forward_feat
        # Respect custom act_fn stubs (e.g. unit tests) when act_pol_fn is not explicitly provided
        self.act_pol_fn = act_pol_fn or (act_fn if act_fn is not None else _act_policy_only)
        self.collect_priv = collect_priv or use_critic
        self.use_critic = use_critic
        self.double_buffer = double_buffer
        self.eg_rescore = int(eg_rescore)
        self.ovo_per_lane = max(1, int(ovo_per_step) // max(len(self.envs), 1)) if (eg_rescore > 0 and ovo_per_step > 0) else 0
        self.resign_thresh = float(resign_thresh)
        self.resign_streak = max(1, int(resign_streak))
        self.resign_cal_frac = float(resign_cal_frac)
        self.resign_min_turn = int(resign_min_turn)

        e0 = self.envs[0]
        self.rows = [(sum(e.rows for e in self.envs[:i]), sum(e.rows for e in self.envs[:i + 1])) for i in range(len(self.envs))]
        self.gm = [(r0 // 2, r1 // 2) for r0, r1 in self.rows]
        R, G = self.rows[-1][1], self.rows[-1][1] // 2
        self.R, self.G = R, G
        self.obs = [e.reset() for e in self.envs]
        self._workers = [_LaneWorker(e) for e in self.envs]
        self._lane_skip = [False] * len(self.envs)
        self.has_recurrent_pool = False
        self.pool_model = None
        self.pool_player = None
        self.pool_h = None
        self.pool_side = None
        self.pool_side_cpu = None
        self._pool_idx: list[torch.Tensor] = []
        self._learner_idx: list[torch.Tensor] = []
        self.pool_game_cpu = torch.zeros(G, dtype=torch.bool)
        self.pool_games = 0
        self.pool_score = 0.0
        self.last_pool_stats = (0, 0.0)
        self.pending_pool_stats = (0, 0.0)
        self.bad_rows = torch.zeros((), dtype=torch.long, device=device)

        # Early resignation & 10% unresigned calibration audit state (CPU per game)
        cal_gen = torch.Generator().manual_seed(seed * 97 + 13)
        self.cal_game_cpu = (torch.rand(G, generator=cal_gen) < self.resign_cal_frac) if self.resign_thresh > 0 else torch.zeros(G, dtype=torch.bool)
        self.resign_s1 = torch.zeros(G, dtype=torch.int16)
        self.resign_s2 = torch.zeros(G, dtype=torch.int16)
        self.cal_trig = torch.zeros(G, dtype=torch.int8)
        self.last_resign_stats = (0, 0, 0, 0)      # (resigned, sp_ended, cal_would, cal_fp)
        self.pending_resign_stats = (0, 0, 0, 0)

        self._ended = torch.zeros(turns, G, dtype=torch.bool)
        self._outcome = torch.zeros(turns, G, dtype=torch.int8)
        self._resigned = torch.zeros(turns, G, dtype=torch.bool)
        self._eg_val = torch.zeros(turns, R, dtype=torch.float32)
        self._eg_ok = torch.zeros(turns, R, dtype=torch.bool)

        def make_buf():
            d = {
                "ids": torch.zeros(turns, R, e0.IDS, dtype=torch.int16, device=device),
                "floats": torch.zeros(turns, R, e0.FLOATS, dtype=torch.float16, device=device),
                "legal": torch.zeros(turns, R, e0.SLOTS, dtype=torch.uint8, device=device),
                "valid": torch.zeros(turns, R, dtype=torch.bool, device=device),
                "forced": torch.zeros(turns, R, dtype=torch.bool, device=device),
                "first": torch.zeros(turns, R, dtype=torch.bool, device=device),
                "action": torch.zeros(turns, R, dtype=torch.long, device=device),
                "logp": torch.zeros(turns, R, e0.SLOTS, dtype=torch.float16, device=device),
                "probs": torch.zeros(turns, R, 3, dtype=torch.float16, device=device),
                "oppact": torch.zeros(turns, R, dtype=torch.int16, device=device),
                "ended": torch.zeros(turns, G, dtype=torch.bool, device=device),
                "outcome": torch.zeros(turns, G, dtype=torch.int8, device=device),
                "resigned": torch.zeros(turns, G, dtype=torch.bool, device=device),
                "eg_val": torch.zeros(turns, R, dtype=torch.float32, device=device),
                "eg_ok": torch.zeros(turns, R, dtype=torch.bool, device=device),
            }
            if self.collect_priv:
                d["priv_ids"] = torch.zeros(turns, R, e0.PRIV_IDS, dtype=torch.int16, device=device)
                d["priv_floats"] = torch.zeros(turns, R, e0.PRIV_FLOATS, dtype=torch.float16, device=device)
            if self.use_critic:
                d["feat"] = torch.zeros(turns, R, cfg.d, dtype=torch.float16, device=device)
                d["cprobs"] = torch.zeros(turns, R, 3, dtype=torch.float16, device=device)
            return d

        self.bufs = [make_buf(), make_buf()] if double_buffer else [make_buf()]
        self.bi = 0
        self.boot = None
        self.pending_boot = None

    def set_pool(self, pool_model: LoxiasModel, frac: float) -> None:
        self.pool_model = pool_model
        n_pool = max(1, min(self.G, round(self.G * frac)))
        side_cpu = torch.zeros(self.R, dtype=torch.bool)
        for g in range(n_pool):
            side_cpu[2 * g + (g % 2)] = True
        self.pool_side_cpu = side_cpu
        self.pool_game_cpu = side_cpu[0::2] | side_cpu[1::2]
        self.pool_side = side_cpu.to(self.device)
        # Static per-lane learner/pool row indices: zero dynamic shapes for torch.compile
        self._pool_idx = []
        self._learner_idx = []
        for r0, r1 in self.rows:
            fs_l = self.pool_side[r0:r1]
            self._pool_idx.append(torch.nonzero(fs_l, as_tuple=False).squeeze(1))
            self._learner_idx.append(torch.nonzero(~fs_l, as_tuple=False).squeeze(1))

    def set_pool_player(self, player) -> None:
        switched = player is not self.pool_player
        self.pool_player = player
        if player is not None:
            if self.pool_h is None or self.pool_h.shape != (self.R, player.d):
                self.pool_h = torch.zeros(self.R, player.d, device=self.device)
            elif switched:
                self.pool_h.zero_()

    def swap_buffer(self) -> None:
        if len(self.bufs) > 1:
            self.bi ^= 1

    def stats(self) -> dict:
        keys = ("decisions", "games", "p1_wins", "ties", "cut_off", "invalid_actions", "engine_errors")
        ss = [e.stats() for e in self.envs]
        return {k: sum(s[k] for s in ss) for k in keys}

    def close(self) -> None:
        for w in self._workers:
            w.close()
        for e in self.envs:
            e.close()

    def _prepare_obs(self, raw: dict):
        if self.device.type == "cpu":
            ids = raw["ids"].clone()
            floats = raw["floats"].clone()
            legal_u8 = raw["legal"].clone()
            valid = raw["valid"].bool().clone()
            forced = raw["forced"].bool().clone()
            first = raw["first"].bool().clone() & valid
        else:
            ids = raw["ids"].to(self.device, non_blocking=True)
            floats = raw["floats"].to(self.device, non_blocking=True)
            legal_u8 = raw["legal"].to(self.device, non_blocking=True)
            valid = raw["valid"].to(self.device, non_blocking=True).bool()
            forced = raw["forced"].to(self.device, non_blocking=True).bool()
            first = raw["first"].to(self.device, non_blocking=True).bool() & valid
        legal = legal_u8.clone()
        legal[~valid, 0] = 1
        return ids, floats, legal_u8, legal, valid, forced, first

    @torch.no_grad()
    def _forward_subset(self, model: LoxiasModel, ids: torch.Tensor, floats: torch.Tensor, legal: torch.Tensor, amp: bool):
        if self.use_critic:
            logits, value, feat = self.act_feat_fn(model, ids, floats, legal, amp)
            return logits.float(), value.float(), feat.float()
        logits, value = self.act_fn(model, ids, floats, legal, amp)
        return logits.float(), value.float(), None

    @torch.no_grad()
    def _forward(self, model: LoxiasModel, raw: dict, amp: bool):
        ids, floats, legal_u8, legal, valid, forced, first = self._prepare_obs(raw)
        logits, value, feat = self._forward_subset(model, ids, floats, legal, amp)
        return ids, floats, legal_u8, legal, valid, forced, first, logits, value, feat

    def _process_finished(self, t_prev: int, i: int, res, cal_counts: list[int]) -> None:
        (r0, r1), (g0, g1) = self.rows[i], self.gm[i]
        ended_i = self.obs[i]["ended"].bool()
        outcome_i = self.obs[i]["outcome"]
        self._ended[t_prev, g0:g1] = ended_i
        self._outcome[t_prev, g0:g1] = outcome_i
        if res is not None:
            eg_rows, eg_vals = res
            if eg_rows.numel() > 0:
                self._eg_val[t_prev, r0 + eg_rows] = eg_vals
                self._eg_ok[t_prev, r0 + eg_rows] = True
        if self.resign_thresh > 0.0 and bool(ended_i.any()):
            cal_lane = self.cal_game_cpu[g0:g1]
            trig_lane = self.cal_trig[g0:g1]
            cal_end = ended_i & cal_lane & (trig_lane != 0)
            if bool(cal_end.any()):
                cal_counts[0] += int(cal_end.sum())
                cal_counts[1] += int((cal_end & (outcome_i != trig_lane)).sum())
            # Reset resignation streaks & calibration trigger for all ended games
            self.resign_s1[g0:g1][ended_i] = 0
            self.resign_s2[g0:g1][ended_i] = 0
            self.cal_trig[g0:g1][ended_i] = 0

    @torch.no_grad()
    def run(self, model: LoxiasModel, amp: bool, generator: torch.Generator,
            critic: PrivCritic | None = None, publish: bool = True) -> dict:
        model.eval()
        if critic is not None:
            critic.eval()
        b = self.bufs[self.bi]
        self._resigned.zero_()
        self._eg_ok.zero_()
        self._eg_val.zero_()
        pending = [False] * len(self.envs)
        cal_counts = [0, 0]  # [cal_would, cal_fp]
        run_resigned = 0
        thr = self.resign_thresh

        for t in range(self.turns):
            for i, env in enumerate(self.envs):
                (r0, r1), (g0, g1) = self.rows[i], self.gm[i]
                if pending[i]:
                    res = self._workers[i].wait()
                    pending[i] = False
                    self._process_finished(t - 1, i, res, cal_counts)
                raw_i = self.obs[i]
                R_lane = r1 - r0
                ids, floats, legal_u8, legal, valid, forced, first = self._prepare_obs(raw_i)
                legal_m = legal.bool()

                # Queue priv_ids/priv_floats H2D copies before GPU->CPU sync so raw_i is safely read before env.step()
                if self.collect_priv:
                    pid = raw_i["priv_ids"].clone() if self.device.type == "cpu" else raw_i["priv_ids"].to(self.device, non_blocking=True)
                    pfl = raw_i["priv_floats"].clone() if self.device.type == "cpu" else raw_i["priv_floats"].to(self.device, non_blocking=True)

                has_pool_lane = (self.pool_side is not None) and (len(self._pool_idx) > i) and (self._pool_idx[i].numel() > 0)
                if has_pool_lane and (self.pool_player is not None or self.pool_model is not None):
                    l_idx = self._learner_idx[i]
                    p_idx = self._pool_idx[i]
                    logits = torch.where(legal_m, 0.0, float("-inf"))
                    value = torch.zeros((R_lane, 3), dtype=torch.float32, device=self.device)
                    feat = torch.zeros((R_lane, self.cfg.d), dtype=torch.float32, device=self.device) if self.use_critic else None

                    if l_idx.numel() > 0:
                        l_logits, l_value, l_feat = self._forward_subset(model, ids[l_idx], floats[l_idx], legal[l_idx], amp)
                        l_leg_m = legal_m[l_idx]
                        l_bad = torch.isnan(l_logits).any(-1) | ~torch.isfinite(l_logits).any(-1) | ~torch.isfinite(l_value).all(-1)
                        l_logits = torch.where(l_bad[:, None], torch.where(l_leg_m, 0.0, float("-inf")), l_logits)
                        l_value = torch.where(l_bad[:, None], torch.zeros_like(l_value), l_value)
                        self.bad_rows = self.bad_rows + (l_bad & valid[l_idx]).sum()
                        logits.index_copy_(0, l_idx, l_logits)
                        value.index_copy_(0, l_idx, l_value)
                        if self.use_critic and l_feat is not None:
                            feat.index_copy_(0, l_idx, l_feat)

                    if self.pool_player is not None:
                        fs_cpu = self.pool_side_cpu[r0:r1]
                        fs = self.pool_side[r0:r1]
                        reset_p = fs & first
                        self.pool_h[r0:r1] = torch.where(reset_p[:, None], torch.zeros_like(self.pool_h[r0:r1]), self.pool_h[r0:r1])
                        p_rows_cpu = torch.nonzero(fs_cpu & raw_i["valid"].bool()).reshape(-1)
                        if p_rows_cpu.numel() > 0:
                            p_rows = p_rows_cpu.to(self.device, non_blocking=True)
                            if self.device.type == "cpu":
                                ev_sub = raw_i["events"][p_rows_cpu].clone()
                                nev_sub = raw_i["n_events"][p_rows_cpu].clone()
                            else:
                                ev_sub = raw_i["events"][p_rows_cpu].to(self.device, non_blocking=True)
                                nev_sub = raw_i["n_events"][p_rows_cpu].to(self.device, non_blocking=True)
                            ev_sub, nev_sub = trim_events(ev_sub, nev_sub)
                            o_sub = {
                                "ids": ids[p_rows], "floats": floats[p_rows], "legal": legal[p_rows],
                                "events": ev_sub, "n_events": nev_sub,
                            }
                            local_idx = torch.arange(p_rows.numel(), device=self.device)
                            g_rows = p_rows + r0
                            pl_sub, hn_sub = self.pool_player(o_sub, local_idx, self.pool_h[g_rows], amp)
                            self.pool_h[g_rows] = hn_sub
                            pl_sub = pl_sub.float()
                            temp_p = getattr(self.pool_player, "temperature", None)
                            if temp_p is not None:
                                if temp_p <= 0:
                                    am = pl_sub.argmax(-1, keepdim=True)
                                    pl_sub = torch.full_like(pl_sub, float("-inf")).scatter_(-1, am, 0.0)
                                else:
                                    pl_sub = pl_sub / temp_p
                            leg_sub = legal_m[p_rows]
                            bad_p = torch.isnan(pl_sub).any(-1) | ~torch.isfinite(pl_sub).any(-1)
                            pl_sub = torch.where(bad_p[:, None], torch.where(leg_sub, 0.0, float("-inf")), pl_sub)
                            logits[p_rows] = pl_sub
                    else:
                        # Stateless LoxiasModel pool opponent: run ONLY on static p_idx with policy_only=True
                        pl, _ = self.act_pol_fn(self.pool_model, ids[p_idx], floats[p_idx], legal[p_idx], amp)
                        pl = pl.float()
                        p_leg_m = legal_m[p_idx]
                        bad_p = torch.isnan(pl).any(-1) | ~torch.isfinite(pl).any(-1)
                        pl = torch.where(bad_p[:, None], torch.where(p_leg_m, 0.0, float("-inf")), pl)
                        logits.index_copy_(0, p_idx, pl)
                else:
                    logits, value, feat = self._forward_subset(model, ids, floats, legal, amp)
                    bad = torch.isnan(logits).any(-1) | ~torch.isfinite(logits).any(-1) | ~torch.isfinite(value).all(-1)
                    logits = torch.where(bad[:, None], torch.where(legal_m, 0.0, float("-inf")), logits)
                    value = torch.where(bad[:, None], torch.zeros_like(value), value)
                    self.bad_rows = self.bad_rows + (bad & valid).sum()

                logp = torch.log_softmax(logits, -1)
                action = torch.multinomial(logp.exp(), 1, generator=generator).squeeze(-1)
                probs_f = torch.softmax(value, -1)

                # Fuse action + early-resignation agreement into ONE GPU->CPU sync per lane-turn
                resign_host = None
                if thr > 0.0:
                    p1_w = probs_f[0::2, 0]
                    p2_w = probs_f[1::2, 0]
                    p1_wins = (p2_w < thr) & (p1_w > 1.0 - thr)
                    p2_wins = (p1_w < thr) & (p2_w > 1.0 - thr)
                    agree_u8 = p1_wins.to(torch.uint8) + (p2_wins.to(torch.uint8) << 1)  # 0=none, 1=+1, 2=-1
                    host_pack = torch.cat([action.to(torch.uint8), agree_u8]).cpu()
                    act_host = host_pack[:R_lane]
                    agree_code = host_pack[R_lane:]
                    agree_host = torch.where(agree_code == 1, torch.ones_like(agree_code, dtype=torch.int8),
                                             torch.where(agree_code == 2, -torch.ones_like(agree_code, dtype=torch.int8),
                                                         torch.zeros_like(agree_code, dtype=torch.int8)))
                    raw_val_b = raw_i["valid"].bool()
                    raw_fst_b = raw_i["first"].bool()
                    both_valid = raw_val_b[0::2] & raw_val_b[1::2]
                    is_first = raw_fst_b[0::2] | raw_fst_b[1::2]
                    s1 = self.resign_s1[g0:g1]
                    s2 = self.resign_s2[g0:g1]
                    ct = self.cal_trig[g0:g1]
                    if bool(is_first.any()):
                        s1[is_first] = 0
                        s2[is_first] = 0
                        ct[is_first] = 0
                    elig = both_valid & (raw_i["turn"] >= self.resign_min_turn) & ~self.pool_game_cpu[g0:g1]
                    s1.copy_(torch.where(elig, torch.where(agree_host == 1, s1 + 1, torch.zeros_like(s1)), s1))
                    s2.copy_(torch.where(elig, torch.where(agree_host == -1, s2 + 1, torch.zeros_like(s2)), s2))
                    trig = torch.where(
                        s1 >= self.resign_streak,
                        torch.ones_like(agree_host),
                        torch.where(s2 >= self.resign_streak, -torch.ones_like(agree_host), torch.zeros_like(agree_host)),
                    )
                    cal_lane = self.cal_game_cpu[g0:g1]
                    if bool((cal_lane & (ct == 0) & (trig != 0)).any()):
                        ct.copy_(torch.where(cal_lane & (ct == 0) & (trig != 0), trig, ct))
                    resign_host = torch.where(cal_lane, torch.zeros_like(trig), trig)
                    res_mask = resign_host != 0
                    n_res = int(res_mask.sum())
                    if n_res > 0:
                        self._resigned[t, g0:g1] = res_mask
                        run_resigned += n_res
                    else:
                        resign_host = None
                else:
                    act_host = action.to(torch.uint8).cpu()

                # Dynamic skip_events: skip protocol serialization/decoding whenever no recurrent opponent will read the next obs
                stateless_opp = (self.pool_player is None) or bool(getattr(self.pool_player, "stateless", False))
                want_skip = stateless_opp and (not self.has_recurrent_pool or t + 1 < self.turns)
                if want_skip != self._lane_skip[i]:
                    env.set_skip_events(want_skip)
                    self._lane_skip[i] = want_skip

                # Launch CPU env.step() immediately while remaining GPU buffer writes run asynchronously
                pre_fn = (lambda e=env, m=self.ovo_per_lane, nb=self.eg_rescore: e.rescore_1v1(m, nb)) if self.ovo_per_lane > 0 else None
                self._workers[i].submit(act_host, resign=resign_host, pre=pre_fn)
                pending[i] = True

                opp_cls = oppact_classes(ids, valid, action, self.n_moves, self.n_species)
                probs = probs_f.half()
                train_valid = valid if self.pool_side is None else (valid & ~self.pool_side[r0:r1])

                b["oppact"][t, r0:r1] = opp_cls.to(torch.int16)
                b["ids"][t, r0:r1] = ids
                b["floats"][t, r0:r1] = floats.half()
                b["legal"][t, r0:r1] = legal_u8
                b["valid"][t, r0:r1] = train_valid
                b["forced"][t, r0:r1] = forced
                b["first"][t, r0:r1] = first
                b["action"][t, r0:r1] = action
                b["logp"][t, r0:r1] = logp.clamp_min(NEG).half()
                b["probs"][t, r0:r1] = probs
                if self.collect_priv:
                    b["priv_ids"][t, r0:r1] = pid
                    b["priv_floats"][t, r0:r1] = pfl.half()
                if self.use_critic and critic is not None:
                    b["feat"][t, r0:r1] = feat.half()
                    cl = critic(feat, pid, pfl.float(), opp_cls).float()
                    b["cprobs"][t, r0:r1] = torch.softmax(torch.nan_to_num(cl, nan=0.0), -1).half()

        for i in range(len(self.envs)):
            if pending[i]:
                res = self._workers[i].wait()
                pending[i] = False
                self._process_finished(self.turns - 1, i, res, cal_counts)
        b["ended"].copy_(self._ended)
        b["outcome"].copy_(self._outcome)
        b["resigned"].copy_(self._resigned)
        b["eg_val"].copy_(self._eg_val)
        b["eg_ok"].copy_(self._eg_ok)

        run_pool_games = 0
        run_pool_score = 0.0
        if self.pool_side_cpu is not None:
            pool_game = self.pool_game_cpu
            ended_pool = self._ended & pool_game[None, :]
            learner_p1 = ~self.pool_side_cpu[0::2]
            out_f = self._outcome.float()
            score = (torch.where(learner_p1[None, :], out_f, -out_f) + 1.0) / 2.0
            run_pool_games = int(ended_pool.sum())
            run_pool_score = float((score * ended_pool).sum())
            self.pool_games += run_pool_games
            self.pool_score += run_pool_score

        sp_noncal = (~self.pool_game_cpu) & (~self.cal_game_cpu)
        sp_ended = int((self._ended & sp_noncal[None, :]).sum())
        resign_stats = (run_resigned, sp_ended, cal_counts[0], cal_counts[1])

        # Bootstrap value & optional PrivCritic predictions for running games
        vs, fs_list, ps, cs = [], [], [], []
        none_cls_id = self.cfg.n_oppact - 1
        for i in range(len(self.envs)):
            raw_i = self.obs[i]
            _, _, _, _, valid, _, first, _, value, feat = self._forward(model, raw_i, amp)
            value = torch.where(torch.isfinite(value).all(-1, keepdim=True), value, torch.zeros_like(value))
            vs.append(valid)
            fs_list.append(first)
            ps.append(torch.softmax(value, -1))
            if self.use_critic and critic is not None:
                pid = raw_i["priv_ids"].clone() if self.device.type == "cpu" else raw_i["priv_ids"].to(self.device, non_blocking=True)
                pfl = raw_i["priv_floats"].clone() if self.device.type == "cpu" else raw_i["priv_floats"].to(self.device, non_blocking=True)
                none_act = torch.full((valid.numel(),), none_cls_id, dtype=torch.long, device=self.device)
                cl = critic(feat, pid, pfl.float(), none_act).float()
                cs.append(torch.softmax(torch.nan_to_num(cl, nan=0.0), -1))
        raw_valid = torch.cat(vs)
        boot = {"valid": raw_valid, "raw_valid": raw_valid, "first": torch.cat(fs_list), "probs": torch.cat(ps)}
        if self.pool_side is not None:
            boot["valid"] = boot["valid"] & ~self.pool_side
        if cs:
            boot["cprobs"] = torch.cat(cs)

        if publish:
            self.boot = boot
            self.last_pool_stats = (run_pool_games, run_pool_score)
            self.last_resign_stats = resign_stats
        else:
            self.pending_boot = boot
            self.pending_pool_stats = (run_pool_games, run_pool_score)
            self.pending_resign_stats = resign_stats
        return b


class _StatelessActorV65(threading.Thread):
    """Optional async actor for --overlap mode (off by default in v6.5)."""

    def __init__(self, collector: StatelessCollectorV65, model: LoxiasModel, critic: PrivCritic | None,
                 amp: bool, gen: torch.Generator, stream, pool_entry: dict | None = None):
        super().__init__(daemon=True)
        self.collector, self.model, self.critic = collector, model, critic
        self.amp, self.gen, self.stream, self.pool_entry = amp, gen, stream, pool_entry
        self.error, self.b, self.boot = None, None, None
        self.pool_stats = (0, 0.0)
        self.resign_stats = (0, 0, 0, 0)
        self.start()

    def run(self):
        try:
            if self.stream is not None:
                self.stream.wait_stream(torch.cuda.default_stream(self.stream.device))
                with torch.cuda.stream(self.stream):
                    self.b = self.collector.run(self.model, self.amp, self.gen, critic=self.critic, publish=False)
            else:
                self.b = self.collector.run(self.model, self.amp, self.gen, critic=self.critic, publish=False)
            self.boot = self.collector.pending_boot
            self.pool_stats = self.collector.pending_pool_stats
            self.resign_stats = self.collector.pending_resign_stats
        except BaseException as e:  # noqa: BLE001
            self.error = e

    def wait(self):
        self.join()
        if self.error is not None:
            raise self.error
        if self.stream is not None:
            cur = torch.cuda.current_stream(self.stream.device)
            cur.wait_stream(self.stream)
            for v in self.boot.values():
                if isinstance(v, torch.Tensor):
                    v.record_stream(cur)
        return self.b, self.boot, self.pool_stats, self.resign_stats, self.pool_entry


def flat_ppo_step_v65(
    model: LoxiasModel,
    ids, floats, legal_u8, action, lp_old, lp_cur, adv, tgt, keep, oppact,
    priv_ids, priv_floats, ref_logp,
    kt_own, kt_own_m, kt_opp, kt_opp_m, kt_margin, kt_ok,
    amp: bool, use_spo: bool, clip: float, kl_coef: float, magnet: torch.Tensor,
    policy_weight: torch.Tensor, value_weight: float, value_all: bool,
    oppact_weight: float, katago_weight: float, belief_weight: float,
    ref_kl_weight: torch.Tensor, belief_mix: torch.Tensor,
    use_bel_mix: bool = True,
):
    """Single compiled flat-batch PPO/SPO + public value + oppact + KataGo + belin + Anchor/MMD KL step.
    All dynamic per-iter scalars (magnet, policy_weight, ref_kl_weight, belief_mix) are 0-D tensors so
    torch.compile compiles ONCE with zero guard recompilations."""
    use_opp = oppact_weight > 0 and hasattr(model, "oppact")
    use_kt = katago_weight > 0 and hasattr(model, "katago_own")
    use_bel = belief_weight > 0 and hasattr(model, "belief_species")
    use_belin = model.cfg.belief_input
    need_feat = use_opp or use_kt or use_bel
    bel_sp = bel_mv = bel_slot = None
    if use_bel or (use_belin and use_bel_mix):
        bel_sp, bel_mv, bel_slot = belief_targets(ids, priv_ids, priv_floats, model.cfg.n_species, model.cfg.n_moves)
    with torch.autocast(ids.device.type, dtype=torch.bfloat16, enabled=amp):
        fl_in = floats.bfloat16() if amp else floats.float()
        if use_belin:
            out = model(
                ids, fl_in, legal_u8,
                features=need_feat, return_belief=True,
                belief_true=(bel_sp, bel_mv) if use_bel_mix else None,
                belief_mix=belief_mix,
            )
        else:
            out = model(ids, fl_in, legal_u8, features=need_feat)
        opp_logits = bel_sp_logits = bel_mv_logits = None
        kt_out = None
        if need_feat:
            x = out[2]
            if use_opp:
                opp_logits = model.oppact(x[:, 0])
            if use_kt:
                kt_out = katago_step_loss(model, x, {
                    "kt_own": kt_own, "kt_own_m": kt_own_m,
                    "kt_opp": kt_opp, "kt_opp_m": kt_opp_m,
                    "kt_margin": kt_margin, "kt_ok": kt_ok,
                })
            if use_bel:
                bel_sp_logits = model.belief_species(x[:, model.VAL_IDX])
                bel_mv_logits = model.belief_moves(x[:, model.OPP_SLICE])
    logits, value = out[0].float(), out[1].float()
    legal = legal_u8 > 0
    logp = torch.log_softmax(logits.masked_fill(~legal, NEG), -1)
    p = logp.exp().masked_fill(~legal, 0.0)

    lp_a = logp.gather(-1, action[:, None]).squeeze(-1)
    lp_old_a = lp_old.float().gather(-1, action[:, None]).squeeze(-1)
    adv_f = adv.float()
    if use_spo:
        ratio = torch.exp((lp_a - lp_old_a).clamp(-4.0, 2.0))
        surr = -(ratio * adv_f - (adv_f.abs() / (2.0 * clip)) * (ratio - 1.0).pow(2))
    else:
        ratio = torch.exp((lp_a - lp_old_a).clamp(-20.0, 20.0))
        surr = -torch.minimum(ratio * adv_f, ratio.clamp(1.0 - clip, 1.0 + clip) * adv_f)

    sel = keep.float()
    n_pol = sel.sum().clamp_min(1.0)
    kl_b = (p * (logp - lp_cur.float())).masked_fill(~legal, 0.0).sum(-1)
    n_legal = legal.sum(-1).clamp_min(1).float()
    neg_ent = (p * logp).masked_fill(~legal, 0.0).sum(-1)
    kl_u = neg_ent + torch.log(n_legal)
    pol_term = ((surr + kl_coef * kl_b + magnet * kl_u) * sel).sum() / n_pol

    vt = -(tgt.float() * torch.log_softmax(value, -1)).sum(-1)
    val_loss = vt.mean() if value_all else (vt * sel).sum() / n_pol

    kl_r = (p * (logp - ref_logp.float())).masked_fill(~legal, 0.0).sum(-1)
    ref_kl_val = (kl_r * sel).sum() / n_pol
    loss = policy_weight * (pol_term + ref_kl_weight * ref_kl_val) + value_weight * val_loss

    opp_val = torch.zeros((), device=ids.device)
    kt_val = torch.zeros((), device=ids.device)
    bel_val = torch.zeros((), device=ids.device)
    if need_feat:
        mid_belief = out[3] if use_belin else None
        if use_opp:
            none_cls = model.cfg.n_oppact - 1
            lab = oppact.long()
            ok = (lab < none_cls).float()
            ce = F.cross_entropy(opp_logits.float(), lab, reduction="none")
            opp_val = (ce * ok).sum() / ok.sum().clamp_min(1.0)
            loss = loss + oppact_weight * opp_val
        if use_kt:
            ks, kn = kt_out
            kt_val = ks / kn.clamp_min(1.0)
            loss = loss + katago_weight * kt_val
        if use_bel:
            fin_bel = belief_loss_from_logits(bel_sp_logits.float(), bel_mv_logits.float(), bel_sp, bel_mv, bel_slot)
            if mid_belief is not None:
                mid_bel = belief_loss_from_logits(mid_belief[0], mid_belief[1], bel_sp, bel_mv, bel_slot)
                bel_val = 0.5 * mid_bel + 0.5 * fin_bel
            else:
                bel_val = fin_bel
            loss = loss + belief_weight * bel_val

    clip_frac = (((ratio.detach() - 1.0).abs() > clip).float() * sel).sum() / n_pol
    kl_step = (kl_b.detach() * sel).sum() / n_pol
    ent = (-neg_ent.detach() * sel).sum() / n_pol
    return loss, val_loss.detach(), clip_frac, kl_step, ent, ref_kl_val.detach(), opp_val.detach(), kt_val.detach(), bel_val.detach()


def flat_aux_step_v65(
    model: LoxiasModel,
    ids, floats, legal_u8, forced, lp_post, tgt, oppact, priv_ids, priv_floats,
    kt_own, kt_own_m, kt_opp, kt_opp_m, kt_margin, kt_ok,
    amp: bool, value_weight: float, oppact_weight: float, katago_weight: float,
    belief_weight: float, clone_kl_weight: float, belief_mix: torch.Tensor,
    use_bel_mix: bool = True,
):
    """Optional PPG-style auxiliary representation step with belin support."""
    use_opp = oppact_weight > 0 and hasattr(model, "oppact")
    use_kt = katago_weight > 0 and hasattr(model, "katago_own")
    use_bel = belief_weight > 0 and hasattr(model, "belief_species")
    use_belin = model.cfg.belief_input
    need_feat = use_opp or use_kt or use_bel
    bel_sp = bel_mv = bel_slot = None
    if use_bel or (use_belin and use_bel_mix):
        bel_sp, bel_mv, bel_slot = belief_targets(ids, priv_ids, priv_floats, model.cfg.n_species, model.cfg.n_moves)
    with torch.autocast(ids.device.type, dtype=torch.bfloat16, enabled=amp):
        fl_in = floats.bfloat16() if amp else floats.float()
        if use_belin:
            out = model(
                ids, fl_in, legal_u8,
                features=need_feat, return_belief=True,
                belief_true=(bel_sp, bel_mv) if use_bel_mix else None,
                belief_mix=belief_mix,
            )
        else:
            out = model(ids, fl_in, legal_u8, features=need_feat)
        opp_logits = bel_sp_logits = bel_mv_logits = None
        kt_out = None
        if need_feat:
            x = out[2]
            if use_opp:
                opp_logits = model.oppact(x[:, 0])
            if use_kt:
                kt_out = katago_step_loss(model, x, {
                    "kt_own": kt_own, "kt_own_m": kt_own_m,
                    "kt_opp": kt_opp, "kt_opp_m": kt_opp_m,
                    "kt_margin": kt_margin, "kt_ok": kt_ok,
                })
            if use_bel:
                bel_sp_logits = model.belief_species(x[:, model.VAL_IDX])
                bel_mv_logits = model.belief_moves(x[:, model.OPP_SLICE])
    logits, value = out[0].float(), out[1].float()
    legal = legal_u8 > 0
    sel = (~forced).float()
    logp = torch.log_softmax(logits.masked_fill(~legal, NEG), -1)
    p_post = lp_post.float().exp().masked_fill(~legal, 0.0)
    kl_clone = (p_post * (lp_post.float() - logp)).masked_fill(~legal, 0.0).sum(-1)
    clone_term = (kl_clone * sel).sum() / sel.sum().clamp_min(1.0)
    val_loss = -(tgt.float() * torch.log_softmax(value, -1)).sum(-1).mean()
    loss = value_weight * val_loss + clone_kl_weight * clone_term
    if need_feat:
        mid_belief = out[3] if use_belin else None
        if use_opp:
            none_cls = model.cfg.n_oppact - 1
            lab = oppact.long()
            ok = (lab < none_cls).float()
            ce = F.cross_entropy(opp_logits.float(), lab, reduction="none")
            loss = loss + oppact_weight * ((ce * ok).sum() / ok.sum().clamp_min(1.0))
        if use_kt:
            ks, kn = kt_out
            loss = loss + katago_weight * (ks / kn.clamp_min(1.0))
        if use_bel:
            fin_bel = belief_loss_from_logits(bel_sp_logits.float(), bel_mv_logits.float(), bel_sp, bel_mv, bel_slot)
            if mid_belief is not None:
                mid_bel = belief_loss_from_logits(mid_belief[0], mid_belief[1], bel_sp, bel_mv, bel_slot)
                loss = loss + belief_weight * (0.5 * mid_bel + 0.5 * fin_bel)
            else:
                loss = loss + belief_weight * fin_bel
    return loss, val_loss.detach(), clone_term.detach()


def train_priv_critic_epochs(
    critic: PrivCritic, critic_opt: torch.optim.Optimizer,
    f_feat: torch.Tensor, f_pid: torch.Tensor, f_pfl: torch.Tensor, f_opp: torch.Tensor, f_tgt_c: torch.Tensor,
    n_oppact: int, epochs: int = 2, batch_size: int = 4096, act_dropout: float = 0.1,
    grad_clip: float = 1.0, gen: torch.Generator | None = None,
) -> float:
    n = f_feat.shape[0]
    if n == 0 or epochs <= 0:
        return 0.0
    critic.train()
    none_cls = n_oppact - 1
    loss_sum, steps = 0.0, 0
    bs = min(batch_size, n)
    for _ in range(epochs):
        perm = torch.randperm(n, device=f_feat.device, generator=gen)
        for j in range(0, n, bs):
            ix = perm[j:j + bs]
            lab = f_opp[ix].long()
            if act_dropout > 0:
                drop = torch.rand(ix.shape[0], device=f_feat.device, generator=gen) < act_dropout
                lab = torch.where(drop, torch.full_like(lab, none_cls), lab)
            cl = critic(f_feat[ix].detach().float(), f_pid[ix], f_pfl[ix].float(), lab).float()
            loss = -(f_tgt_c[ix].float() * torch.log_softmax(cl, -1)).sum(-1).mean()
            critic_opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(critic.parameters(), grad_clip)
            if bool(torch.isfinite(gn)) and bool(torch.isfinite(loss.detach())):
                critic_opt.step()
                loss_sum += float(loss.detach())
                steps += 1
    return loss_sum / max(steps, 1)


def main() -> None:
    faulthandler.enable()
    if hasattr(signal, "SIGUSR1"):
        faulthandler.register(signal.SIGUSR1, all_threads=True)

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    root = Path(__file__).resolve().parents[2]
    ap.add_argument("--init", default=None, help="initial v6.5 (or v6) LoxiasModel checkpoint")
    ap.add_argument("--tables", default=str(root / "selfplay" / "data" / "tables"))
    # 3-way equal team mixture (33.3% / 33.3% / 33.3%)
    ap.add_argument("--teams-a", default=str(root / "selfplay" / "teams" / "superpool" / "gen1ou"))
    ap.add_argument("--teams-b", default=str(root / "selfplay" / "data" / "teams" / "hl_05_26" / "gen1ou"))
    ap.add_argument("--teams-c", default=str(root / "selfplay" / "teams" / "strong_teams2" / "gen1ou"))
    ap.add_argument("--shares", default="1,1,1", help="team pool sampling weights (default 1,1,1 = 33.3%% each)")
    # Collector & batching (VRAM-safe bs=4096x4, single epoch)
    ap.add_argument("--games", type=int, default=4096)
    ap.add_argument("--turns", type=int, default=32)
    ap.add_argument("--batch-size", type=int, default=4096, help="flat decisions per microbatch")
    ap.add_argument("--accum", type=int, default=4, help="microbatches per gradient step (4096*4=16384 dec/step)")
    ap.add_argument("--epochs", type=int, default=1, help="PPO passes per rollout (MewsTruck: 1)")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--lanes", type=int, default=2)
    ap.add_argument("--iterations", type=int, default=1_000_000)
    # Architecture defaults (~8.74M v6.5 LoxiasModel: last_token + QK-Norm + belin + softcap)
    ap.add_argument("--width", type=int, default=320)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--ff", type=int, default=896)
    ap.add_argument("--emb", type=int, default=32)
    ap.add_argument("--no-pair-bias", action="store_true")
    ap.add_argument("--no-last-token", action="store_true")
    ap.add_argument("--no-qk-norm", action="store_true")
    # Item 2: belin
    ap.add_argument("--no-belief-input", action="store_true")
    ap.add_argument("--belief-layer", type=int, default=3)
    ap.add_argument("--belief-mix-start", type=float, default=0.0, help="optional RL belief teacher-forcing start (0 if distilled)")
    ap.add_argument("--belief-mix-end", type=float, default=0.0)
    ap.add_argument("--belief-mix-iters", type=int, default=200)
    # Item 3: Scenarios + exact 1v1 rescoring
    ap.add_argument("--scenario-frac", type=float, default=0.15, help="mid/endgame scenario spawn fraction")
    ap.add_argument("--eg-rescore", type=int, default=10000, help="node budget for exact 1v1 endgame solver (0=off)")
    ap.add_argument("--ovo-per-step", type=int, default=32, help="max active 1v1 games rescored per step")
    # Item 4: Mutual-agreement early resignation + calibration audit
    ap.add_argument("--resign-thresh", type=float, default=0.03, help="mutual win-prob threshold for early resign (0=off)")
    ap.add_argument("--resign-streak", type=int, default=2, help="consecutive turns of mutual agreement before resign")
    ap.add_argument("--resign-cal-frac", type=float, default=0.10, help="unresigned calibration fraction to measure resign_fp")
    ap.add_argument("--resign-min-turn", type=int, default=6, help="minimum battle turn before resignation can trigger")
    # Item 5: WSD + Cooldown + Softcap + Muon ratio
    ap.add_argument("--softcap", type=float, default=30.0, help="policy logit softcap c*tanh(x/c) before legal mask (0=off)")
    ap.add_argument("--policy-experts", type=int, default=0, help="v8.5 MoLE: >1 replaces linear policy head with K logistic experts")
    ap.add_argument("--policy-hidden", type=int, default=0, help="v8.5: >0 adds global-conditioned 2-layer residual MLP per action + 2-layer gate")
    ap.add_argument("--policy-lr-mult", type=float, default=1.0, help="v8.5: optional LR multiplier for policy head parameters")
    ap.add_argument("--optimizer", choices=("muon", "adamw"), default="muon")
    ap.add_argument("--muon-lr-ratio", type=float, default=0.25)
    ap.add_argument("--muon-momentum", type=float, default=0.95)
    ap.add_argument("--fused-adam", choices=("auto", "on", "off"), default="auto")
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--lr-schedule", choices=("wsd", "cosine", "ataraxos"), default="wsd")
    ap.add_argument("--lr-max", type=float, default=2.5e-5)
    ap.add_argument("--lr-min", type=float, default=2e-6)
    ap.add_argument("--lr-warmup-iters", type=int, default=100)
    ap.add_argument("--lr-total-decisions", type=float, default=10e9)
    ap.add_argument("--cooldown-from", type=int, default=0, help="WSD cooldown start iter (0 = stay on flat plateau)")
    ap.add_argument("--cooldown-iters", type=int, default=400, help="WSD cooldown length in iterations")
    ap.add_argument("--cooldown-shape", choices=("sqrt", "cosine"), default="sqrt")
    ap.add_argument("--cooldown-save-every", type=int, default=50, help="checkpoint interval during cooldown for SWA")
    ap.add_argument("--stop-after-cooldown", action="store_true", help="exit cleanly once cooldown finishes")
    ap.add_argument("--lr-scale", type=float, default=1.0)
    ap.add_argument("--lr-mult-max", type=float, default=1.0)
    ap.add_argument("--target-kl", type=float, default=0.01)
    ap.add_argument("--kl-early-stop", type=float, default=2.0)
    # PPO/SPO & value / aux losses
    ap.add_argument("--policy-loss", choices=("spo", "ppo"), default="ppo")
    ap.add_argument("--lambda-adv", type=float, default=0.5)
    ap.add_argument("--lambda-value", type=float, default=0.8)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--grad-clip", type=float, default=0.267)
    ap.add_argument("--kl-behavior", type=float, default=0.1)
    ap.add_argument("--value-weight", type=float, default=2.0)
    ap.add_argument("--value-trunk-scale", type=float, default=0.5)
    ap.add_argument("--value-all", action="store_true", default=True)
    ap.add_argument("--value-warmup", type=int, default=3)
    ap.add_argument("--oppact-weight", type=float, default=0.10)
    ap.add_argument("--katago-weight", type=float, default=0.12)
    ap.add_argument("--belief-weight", type=float, default=0.08)
    ap.add_argument("--filter-quantile", type=float, default=0.25)
    ap.add_argument("--filter-min", type=float, default=0.01)
    ap.add_argument("--adv-cap-quantile", type=float, default=0.95)
    ap.add_argument("--adv-norm", action="store_true", default=True)
    ap.add_argument("--adv-z-clip", type=float, default=4.0)
    ap.add_argument("--adv-target-rms", type=float, default=0.15)
    # Optional extras (off by default)
    ap.add_argument("--priv-critic", action="store_true", default=False)
    ap.add_argument("--no-priv-critic", action="store_false", dest="priv_critic")
    ap.add_argument("--critic-warmup", type=int, default=50)
    ap.add_argument("--critic-epochs", type=int, default=2)
    ap.add_argument("--critic-lr", type=float, default=3e-4)
    ap.add_argument("--critic-act-dropout", type=float, default=0.1)
    ap.add_argument("--aux-every", type=int, default=0)
    ap.add_argument("--aux-clone-kl", type=float, default=1.0)
    # Two-phase anti-cycling Nash magnet: Anchored -> Continuous MMD
    ap.add_argument("--anchor-iters", type=int, default=200)
    ap.add_argument("--anchor-start", type=float, default=0.5)
    ap.add_argument("--anchor-end", type=float, default=0.005)
    ap.add_argument("--mmd-kl", type=float, default=0.025)
    ap.add_argument("--mmd-ema", type=float, default=0.9999)
    ap.add_argument("--magnet-scale", type=float, default=0.5)
    ap.add_argument("--target-entropy", type=float, default=0.35)
    ap.add_argument("--heat-iters", type=int, default=0, help="initial exploration burst iters using heat MMD & entropy")
    ap.add_argument("--heat-mmd-kl", type=float, default=0.002)
    ap.add_argument("--heat-target-entropy", type=float, default=0.40)
    # PFSP league
    ap.add_argument("--pool-frac", type=float, default=0.40)
    ap.add_argument("--pool-size", type=int, default=24)
    ap.add_argument("--pool-every", type=int, default=100)
    ap.add_argument("--pool-switch-every", type=int, default=0)
    ap.add_argument("--pool-anchor", action="append", default=[])
    ap.add_argument("--exploiter", action="store_true", help="only play external pool anchors (do not add self snapshots)")
    # EMA, eval, infra
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--ema-extra", default="0.9995,0.9999")
    ap.add_argument("--eval-opponent", action="append", default=[])
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--eval-games", type=int, default=2000)
    ap.add_argument("--eval-seed", type=int, default=12345)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--compile", choices=("auto", "on", "off"), default="auto")
    ap.add_argument("--overlap", action="store_true", default=False)
    ap.add_argument("--no-overlap", action="store_false", dest="overlap")
    ap.add_argument("--max-turns", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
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
    init_ck = torch.load(os.path.expanduser(args.init), map_location="cpu", weights_only=False) if (args.init and ck is None) else None
    if ck is not None:
        cfg = LoxiasConfig(**ck["cfg"])
    elif init_ck is not None:
        want_belin = init_ck["cfg"].get("belief_input", False) or (not args.no_belief_input)
        want_softcap = init_ck["cfg"].get("softcap", 0.0) or args.softcap
        want_experts = args.policy_experts if args.policy_experts > 1 else int(init_ck["cfg"].get("policy_experts", 0))
        want_p_hid = args.policy_hidden if args.policy_hidden > 0 else int(init_ck["cfg"].get("policy_hidden", 0))
        cfg = LoxiasConfig(**{
            **init_ck["cfg"],
            "oppact_head": init_ck["cfg"].get("oppact_head", False) or args.oppact_weight > 0,
            "katago_heads": init_ck["cfg"].get("katago_heads", False) or args.katago_weight > 0,
            "belief_heads": init_ck["cfg"].get("belief_heads", False) or args.belief_weight > 0 or want_belin,
            "belief_input": want_belin,
            "belief_layer": init_ck["cfg"].get("belief_layer", args.belief_layer),
            "softcap": want_softcap,
            "policy_experts": want_experts,
            "policy_hidden": want_p_hid,
        })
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
            policy_experts=args.policy_experts if args.policy_experts > 1 else 0,
            policy_hidden=args.policy_hidden if args.policy_hidden > 0 else 0,
        )

    model = LoxiasModel(cfg).to(device)
    model.value_trunk_scale = args.value_trunk_scale
    if init_ck is not None:
        init_sd = init_ck.get("ema") or init_ck["model"]
        src_exp = int(init_ck["cfg"].get("policy_experts", 0))
        src_phid = int(init_ck["cfg"].get("policy_hidden", 0))
        if cfg.policy_experts > 1 and src_exp <= 1:
            init_sd = upgrade_policy_state_dict_to_mole(init_sd, cfg.policy_experts, seed=args.seed)
        missing, unexpected = model.load_state_dict(init_sd, strict=False)
        if cfg.policy_hidden > 0 and src_phid == 0:
            zero_init_policy_mlp_residual(model)
        if missing or unexpected:
            log(out, f"loaded --init {args.init} (new keys: {len(missing)}, ignored: {len(unexpected)})")

    ema = LoxiasModel(cfg).to(device).eval().requires_grad_(False)
    ema.load_state_dict(model.state_dict())
    ema_decays = sorted({float(x) for x in args.ema_extra.split(",") if x.strip()} | ({args.mmd_ema} if (args.mmd_kl > 0 or (args.heat_iters > 0 and args.heat_mmd_kl > 0)) else set()))
    ema_extra = {}
    for d_ in ema_decays:
        m_ = LoxiasModel(cfg).to(device).eval().requires_grad_(False)
        m_.load_state_dict(model.state_dict())
        ema_extra[d_] = m_

    anchor_model = None
    if args.anchor_iters > 0 and (init_ck is not None or (ck is not None and "anchor" in ck)):
        anchor_model = LoxiasModel(cfg).to(device).eval().requires_grad_(False)
        anchor_model.load_state_dict(model.state_dict())

    priv_critic, critic_opt = None, None
    if args.priv_critic:
        priv_critic = PrivCritic(cfg).to(device)
        critic_opt = torch.optim.AdamW(priv_critic.parameters(), lr=args.critic_lr, weight_decay=args.weight_decay)

    fused = (args.optimizer != "muon") and (args.fused_adam == "on" or (args.fused_adam == "auto" and device.type == "cuda"))
    if args.optimizer == "muon":
        opt = MuonAdamW(split_muon_param_groups(
            model, lr=1e-4, weight_decay=args.weight_decay,
            muon_lr_ratio=args.muon_lr_ratio, muon_momentum=args.muon_momentum,
            policy_lr_mult=args.policy_lr_mult,
        ))
        opt_params = [p for g in opt.param_groups for p in g["params"]]
    else:
        decay_p = [p for p in model.parameters() if p.ndim >= 2]
        nodecay_p = [p for p in model.parameters() if p.ndim < 2]
        opt = torch.optim.AdamW([{"params": decay_p, "weight_decay": args.weight_decay},
                                 {"params": nodecay_p, "weight_decay": 0.0}], lr=1e-4, fused=fused)
        opt_params = decay_p + nodecay_p
    found_inf = torch.zeros((), device=device)
    if fused:
        opt.found_inf = found_inf

    state = {
        "iteration": 0, "seen": 0, "games": 0,
        "lr_mult": 1.0, "magnet_mult": 1.0, "ema_extra_steps": 0, "critic_iters": 0,
        "resign_total": 0, "resign_sp_ended": 0, "cal_would": 0, "cal_fp": 0,
        "eg_rescored_total": 0,
    }
    if ck is not None:
        model.load_state_dict(ck["model"], strict=False)
        ema.load_state_dict(ck["ema"], strict=False)
        for d_, m_ in ema_extra.items():
            if str(d_) in ck.get("ema_extra", {}):
                m_.load_state_dict(ck["ema_extra"][str(d_)], strict=False)
        if anchor_model is not None and "anchor" in ck:
            anchor_model.load_state_dict(ck["anchor"], strict=False)
        if priv_critic is not None and "priv_critic" in ck:
            priv_critic.load_state_dict(ck["priv_critic"], strict=False)
            if "priv_critic_opt" in ck:
                try:
                    critic_opt.load_state_dict(ck["priv_critic_opt"])
                except Exception:  # noqa: BLE001
                    pass
        opt_loaded = load_optimizer(opt, ck["opt"], opt_params)
        state = ck["state"]
        for k_, v_ in (("games", 0), ("magnet_mult", 1.0), ("ema_extra_steps", 0), ("critic_iters", 0),
                       ("resign_total", 0), ("resign_sp_ended", 0), ("cal_would", 0), ("cal_fp", 0),
                       ("eg_rescored_total", 0)):
            state.setdefault(k_, v_)
        state["lr_mult"] = min(float(state.get("lr_mult", 1.0)), args.lr_mult_max)
        log(out, f"resumed train_v65 at iter {state['iteration']} ({state['seen']:,} dec, {state['games']:,} games)"
                 + ("" if opt_loaded else "; fresh optimizer moments"))

    use_compile = args.compile == "on" or (args.compile == "auto" and device.type == "cuda")
    step_fn = flat_ppo_step_v65
    aux_fn = flat_aux_step_v65
    act_fn = _act_forward
    act_pol_fn = _act_policy_only
    act_feat_fn = _act_forward_feat
    ref_logp_fn = _ref_logp_forward
    if use_compile:
        try:
            step_fn = torch.compile(flat_ppo_step_v65, dynamic=False)
            aux_fn = torch.compile(flat_aux_step_v65, dynamic=False)
            act_fn = torch.compile(_act_forward, dynamic=False)
            act_pol_fn = torch.compile(_act_policy_only, dynamic=False)
            act_feat_fn = torch.compile(_act_forward_feat, dynamic=False)
            ref_logp_fn = torch.compile(_ref_logp_forward, dynamic=False)
        except Exception as e:  # noqa: BLE001
            log(out, f"torch.compile unavailable ({type(e).__name__}): eager")

    envs = make_envs(
        args.games, threads, args.seed, args.tables, team_dirs,
        lanes=args.lanes, shares=team_shares, max_turns=args.max_turns,
        scenario_frac=args.scenario_frac,
    )
    pool_sz = envs[0].pool_sizes_multi()
    collector = StatelessCollectorV65(
        envs, device, args.turns, cfg,
        act_fn=act_fn, act_feat_fn=act_feat_fn, act_pol_fn=act_pol_fn,
        collect_priv=(cfg.belief_heads or cfg.belief_input or args.priv_critic),
        use_critic=args.priv_critic,
        double_buffer=args.overlap,
        eg_rescore=args.eg_rescore, ovo_per_step=args.ovo_per_step,
        resign_thresh=args.resign_thresh, resign_streak=args.resign_streak,
        resign_cal_frac=args.resign_cal_frac, resign_min_turn=args.resign_min_turn,
        seed=args.seed,
    )

    pool, pool_model = None, None
    pool_switch_every = args.pool_switch_every or max(1, round(64 / max(args.turns, 1)))
    pool_entry, pool_iters_left = None, 0
    has_recurrent_pool = False
    if args.pool_frac > 0:
        pool = V5OpponentPool(out, max_size=args.pool_size, seed=args.seed)
        if ck is not None and "pool" in ck:
            pool.load_state_dict(ck["pool"])
        if not pool.entries and not args.exploiter:
            pool.add(state["iteration"], ema)
        for spec in args.pool_anchor:
            if not spec or spec == "none":
                continue
            name, _, player_spec = spec.partition("=")
            if not player_spec:
                name, player_spec = os.path.basename(spec.split(":", 1)[-1]), spec
            pl_ext = evalmod.make_player(player_spec, device)
            if not isinstance(getattr(pl_ext, "model", None), LoxiasModel):
                has_recurrent_pool = True
            pool.add_external(name, player_spec, pl_ext)
        if ck is not None and "pool_ext" in ck:
            pool.load_ext_state_dict(ck["pool_ext"])
        pool_model = LoxiasModel(cfg).to(device).eval().requires_grad_(False)
        collector.set_pool(pool_model, args.pool_frac)
    collector.has_recurrent_pool = has_recurrent_pool

    opponents = []
    chosen = [] if args.eval_opponent == ["none"] else (args.eval_opponent or [f"w10000=pv:{evalmod.REFERENCE}"])
    for spec in chosen:
        name, _, player = spec.partition("=")
        if not player:
            name, player = os.path.basename(spec.split(":", 1)[-1]), spec
        opponents.append((name, evalmod.make_player(player, device)))

    def run_eval(it: int) -> None:
        if not opponents:
            return
        ema.eval()
        cand = evalmod.SelfPlayPlayer(ema)
        for name, opp in opponents:
            r = evalmod.play(cand, opp, games=args.eval_games, tables=args.tables,
                             teams=team_dirs, shares=team_shares, threads=threads,
                             seed=args.eval_seed, temperature=1.0, device=device, max_turns=args.max_turns)
            log(out, f"eval iter {it} vs {name}: {100 * r['score']:.1f}% ± {100 * r['se']:.1f} "
                     f"({r['wins']}-{r['losses']}-{r['ties']} of {r['games']}, {r['seconds']} s)")
            with open(out / "eval.jsonl", "a") as f:
                f.write(json.dumps({"iteration": it, "seen": state["seen"], "games": state["games"], "opponent": name, **r}) + "\n")

    def save_latest() -> None:
        if not all(bool(torch.isfinite(p).all()) for p in model.parameters()):
            return
        payload = {
            "cfg": asdict(cfg), "model": model.state_dict(), "ema": ema.state_dict(),
            "ema_extra": {str(d_): m_.state_dict() for d_, m_ in ema_extra.items()},
            "opt": opt.state_dict(), "state": state, "args": vars(args),
        }
        if anchor_model is not None:
            payload["anchor"] = anchor_model.state_dict()
        if priv_critic is not None:
            payload["priv_critic"] = priv_critic.state_dict()
            payload["priv_critic_opt"] = critic_opt.state_dict()
        if pool is not None:
            payload["pool"] = pool.state_dict()
            if pool.externals:
                payload["pool_ext"] = pool.ext_state_dict()
        torch.save(payload, latest.with_suffix(".tmp"))
        os.replace(latest.with_suffix(".tmp"), latest)

    m_params, e_params = list(model.parameters()), list(ema.parameters())
    ema_extra_params = {d_: list(m_.parameters()) for d_, m_ in ema_extra.items()}
    val_head_ids = {id(p) for p in model.value_head.parameters()}
    for nm in ("oppact", "katago_own", "katago_opp", "katago_margin", "belief_species", "belief_moves"):
        if hasattr(model, nm):
            val_head_ids |= {id(p) for p in getattr(model, nm).parameters()}

    actor = None
    actor_critic = None
    if args.overlap:
        actor_model = LoxiasModel(cfg).to(device).eval().requires_grad_(False)
        actor_model.load_state_dict(model.state_dict())
        actor_params = list(actor_model.parameters())
        if priv_critic is not None:
            actor_critic = PrivCritic(cfg).to(device).eval().requires_grad_(False)
            actor_critic.load_state_dict(priv_critic.state_dict())
            actor_critic_params = list(actor_critic.parameters())
            critic_params = list(priv_critic.parameters())
        actor_gen = torch.Generator(device=device).manual_seed(args.seed + 7)
        actor_stream = torch.cuda.Stream(device=device, priority=-1) if device.type == "cuda" else None
    gen = torch.Generator(device=device).manual_seed(args.seed)
    critic_gen = torch.Generator(device=device).manual_seed(args.seed + 29)
    gpu = GpuMonitor(device)

    ext_names = [e["name"] for e in pool.externals] if pool is not None else []
    share_fmt = "/".join(f"{100 * s:.1f}%" for s in team_shares)
    cd_str = f"cd={args.cooldown_from}+{args.cooldown_iters}({args.cooldown_shape})" if args.cooldown_from > 0 else "plateau"
    mole_str = ""
    if cfg.policy_experts > 1 or cfg.policy_hidden > 0:
        mole_str = f" mole={cfg.policy_experts}(h={cfg.policy_hidden})"
    log(out, f"train_v65: LoxiasModel {count_parameters(model):,} params (d={cfg.d} L={cfg.layers} ff={cfg.ff} "
             f"last={cfg.last_token} qk_norm={cfg.qk_norm} belin={cfg.belief_input}@{cfg.belief_layer} "
             f"softcap={cfg.softcap:g}{mole_str} pair_bias={cfg.pair_bias} oppact={cfg.oppact_head} "
             f"katago={cfg.katago_heads} belief={cfg.belief_heads}); opt={args.optimizer}(r={args.muon_lr_ratio:g}) "
             f"sched={args.lr_schedule}({cd_str}) pol={args.policy_loss} bs={args.batch_size}x{args.accum}x{args.epochs}ep "
             f"scen={args.scenario_frac:g} eg1v1={args.eg_rescore}@{args.ovo_per_step} "
             f"resign={args.resign_thresh:g}x{args.resign_streak}(cal={args.resign_cal_frac:g}) "
             f"mmd={args.mmd_kl:g}@{args.mmd_ema:g} ent={args.target_entropy:g} "
             f"pool={args.pool_frac:g}(n={args.pool_size},ext={ext_names}) "
             f"teams={pool_sz}({share_fmt}); {args.games}x{args.turns} on {device} ({threads}t)")

    if state["iteration"] == 0 and args.eval_every > 0:
        run_eval(0)

    def _stop(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _stop)
    mmd_model = ema_extra.get(args.mmd_ema)
    use_spo = args.policy_loss == "spo"
    start_iter_this_proc = state["iteration"]
    sync_until = max(args.value_warmup + 1, start_iter_this_proc + 1)
    if args.aux_every > 0:
        first_aux = ((max(args.value_warmup, start_iter_this_proc) // args.aux_every) + 1) * args.aux_every
        sync_until = max(sync_until, first_aux)

    try:
        while state["iteration"] < args.iterations:
            it = state["iteration"] + 1
            t0 = time.time()
            was_overlap = actor is not None
            if actor is not None:
                b, collector.boot, (pg, ps), rstats, trained_pool_entry = actor.wait()
                actor = None
            else:
                if pool is not None and (pool_iters_left <= 0 or pool_entry is None):
                    pool_entry = pool.sample_for_collector(pool_model, collector)
                    pool_iters_left = pool_switch_every
                if pool is not None:
                    pool_iters_left -= 1
                trained_pool_entry = pool_entry
                b = collector.run(model, amp, gen, critic=priv_critic)
                pg, ps = collector.last_pool_stats
                rstats = collector.last_resign_stats
            if pool is not None:
                pool.update_entry(trained_pool_entry, pg, ps)
            t_act = time.time() - t0

            run_res, sp_end, cal_w, cal_fp = rstats
            state["resign_total"] += run_res
            state["resign_sp_ended"] += sp_end
            state["cal_would"] += cal_w
            state["cal_fp"] += cal_fp

            if args.overlap and it > sync_until:
                if pool is not None:
                    if pool_iters_left <= 0 or pool_entry is None:
                        pool_entry = pool.sample_for_collector(pool_model, collector)
                        pool_iters_left = pool_switch_every
                    pool_iters_left -= 1
                with torch.no_grad():
                    torch._foreach_copy_(actor_params, m_params)
                    if actor_critic is not None:
                        torch._foreach_copy_(actor_critic_params, critic_params)
                collector.swap_buffer()
                actor = _StatelessActorV65(collector, actor_model, actor_critic, amp, actor_gen, actor_stream, pool_entry=pool_entry)

            # Public value targets + Item 3 exact 1v1 Nash value rescoring override
            adv_v, tgt_v = targets(b, collector.boot, args.lambda_adv, args.lambda_value, probs_key="probs")
            eg_mask = b["eg_ok"] & b["valid"]
            eg_count = int(eg_mask.sum())
            if eg_count > 0:
                ev = b["eg_val"][eg_mask].float().clamp(0.0, 1.0)
                tgt_v = tgt_v.clone()
                tgt_v[eg_mask] = torch.stack([ev, 1.0 - ev, torch.zeros_like(ev)], dim=-1)
                state["eg_rescored_total"] += eg_count

            use_critic_adv = (priv_critic is not None) and (state["critic_iters"] >= args.critic_warmup)
            if priv_critic is not None:
                adv_c, tgt_c = targets(b, collector.boot, args.lambda_adv, args.lambda_value, probs_key="cprobs")
                adv = adv_c if use_critic_adv else adv_v
            else:
                adv, tgt_c = adv_v, tgt_v

            eligible = b["valid"] & ~b["forced"]
            adv, keep, thr, cap, adv_scale = cap_and_filter(
                adv, eligible, args.adv_cap_quantile, args.filter_quantile, args.filter_min,
                "rms", adv_norm=args.adv_norm, adv_z_clip=args.adv_z_clip, adv_target_rms=args.adv_target_rms,
            )
            # Exclude resigned games from KataGo end-state ownership/margin targets while resetting backward scan cleanly
            kt = katago_targets(b["ids"], b["floats"], b["valid"], b["first"], b["ended"], b["outcome"], resigned=b["resigned"]) if (args.katago_weight > 0 and cfg.katago_heads) else None

            # Flatten valid decisions once in shuffled ep=0 order (single nonzero sync + zero-copy contiguous microbatches)
            v = b["valid"]
            v_idx = torch.nonzero(v.reshape(-1), as_tuple=False).squeeze(1)
            n_dec = int(v_idx.numel())
            if n_dec == 0:
                continue
            perm0 = torch.randperm(n_dec, device=device)
            v_idx = v_idx.index_select(0, perm0)

            def _sel(t: torch.Tensor) -> torch.Tensor:
                return t.reshape(-1, *t.shape[2:]).index_select(0, v_idx)

            f_ids = _sel(b["ids"])
            f_fl = _sel(b["floats"])
            f_leg = _sel(b["legal"])
            f_frc = _sel(b["forced"])
            f_act = _sel(b["action"])
            f_lp = _sel(b["logp"])
            f_adv = _sel(adv)
            f_tgt_v = _sel(tgt_v)
            f_tgt_c = _sel(tgt_c)
            f_keep = _sel(keep)
            f_opp = _sel(b["oppact"])
            if collector.collect_priv:
                f_pid = _sel(b["priv_ids"])
                f_pfl = _sel(b["priv_floats"])
            else:
                f_pid = torch.zeros(n_dec, 36, dtype=torch.int16, device=device)
                f_pfl = torch.zeros(n_dec, 18, dtype=torch.float16, device=device)
            if kt is not None:
                f_ko, f_kom = _sel(kt["kt_own"]), _sel(kt["kt_own_m"])
                f_kp, f_kpm = _sel(kt["kt_opp"]), _sel(kt["kt_opp_m"])
                f_km, f_kok = _sel(kt["kt_margin"]), _sel(kt["kt_ok"])
            else:
                z = torch.zeros(n_dec, device=device)
                f_ko = f_kom = f_kp = f_kpm = f_km = f_kok = z

            # Two-phase anti-cycling anchor selection
            in_heat = args.heat_iters > 0 and it <= args.heat_iters
            cur_mmd_kl = args.heat_mmd_kl if in_heat else args.mmd_kl
            cur_tgt_ent = args.heat_target_entropy if in_heat else args.target_entropy
            if anchor_model is not None and it <= args.anchor_iters:
                frac_a = (it - 1) / max(args.anchor_iters, 1)
                ref_kl_w = args.anchor_start + (args.anchor_end - args.anchor_start) * frac_a
                ref_net = anchor_model
                ref_tag = "anchor"
            elif cur_mmd_kl > 0 and mmd_model is not None:
                ref_kl_w = cur_mmd_kl
                ref_net = mmd_model
                ref_tag = "heat_mmd" if in_heat else "mmd"
            else:
                ref_kl_w = 0.0
                ref_net = None
                ref_tag = "off"

            bs = min(args.batch_size, n_dec)
            n_micro = n_dec // bs
            n_steps_ep = max(1, n_micro // args.accum)
            n_micro_used = min(n_micro, n_steps_ep * args.accum)
            used = n_micro_used * bs
            dec_per_step = bs * args.accum

            lr, magnet, in_cooldown = lr_schedule_v65(
                state["seen"], dec_per_step, 50.0 if args.init else 1.0,
                schedule=args.lr_schedule, lr_max=args.lr_max, lr_min=args.lr_min,
                lr_warmup_iters=args.lr_warmup_iters, lr_total_decisions=args.lr_total_decisions,
                iteration=it, cooldown_from=args.cooldown_from,
                cooldown_iters=args.cooldown_iters, cooldown_shape=args.cooldown_shape,
            )
            magnet *= args.magnet_scale * state.get("magnet_mult", 1.0)
            warm = it <= args.value_warmup
            lr_mult_used = state["lr_mult"]
            lr *= lr_mult_used * args.lr_scale
            set_optimizer_lr(opt, lr)

            use_bel_mix_flag = cfg.belief_input and (args.belief_mix_start > 0.0 or args.belief_mix_end > 0.0)
            if args.belief_mix_iters > 0 and cfg.belief_input and args.belief_mix_start > args.belief_mix_end:
                bm_prog = min(1.0, max(0.0, (it - 1) / args.belief_mix_iters))
                bel_mix = args.belief_mix_start + (args.belief_mix_end - args.belief_mix_start) * bm_prog
            else:
                bel_mix = args.belief_mix_end if cfg.belief_input else 0.0

            t1 = time.time()
            lp_cur_base = None
            if was_overlap and not warm:
                model.eval()
                lp_cur_base = f_lp.clone()
                with torch.no_grad():
                    for m_idx in range(n_micro_used):
                        sl = slice(m_idx * bs, (m_idx + 1) * bs)
                        lp_cur_base[sl] = ref_logp_fn(model, f_ids[sl], f_fl[sl], f_leg[sl], amp).half()

            model.train()
            zero = torch.zeros((), device=device)
            t_magnet = torch.tensor(magnet, dtype=torch.float32, device=device)
            t_pol_w = torch.tensor(0.0 if warm else 1.0, dtype=torch.float32, device=device)
            t_ref_kl = torch.tensor(ref_kl_w, dtype=torch.float32, device=device)
            t_bel_mix = torch.tensor(bel_mix, dtype=torch.float32, device=device)
            sums = {k: zero for k in ("loss", "vce", "clip", "kl", "ent", "ref_kl", "opp", "kt", "bel", "skipped")}
            ran_steps = 0
            early_stopped = False
            n_epochs = max(1, int(args.epochs))

            for ep in range(n_epochs):
                perm = None if ep == 0 else torch.randperm(n_dec, device=device)
                for s in range(n_steps_ep):
                    ran_steps += 1
                    opt.zero_grad(set_to_none=True)
                    parts = min(args.accum, n_micro - s * args.accum)
                    if parts <= 0:
                        ran_steps -= 1
                        break
                    step_loss = zero
                    st_kl = zero
                    st_vce = st_clip = st_ent = st_ref = st_opp = st_kt = st_bel = zero
                    for j in range(parts):
                        m_idx = s * args.accum + j
                        sl = slice(m_idx * bs, (m_idx + 1) * bs)
                        ix = sl if perm is None else perm[sl]
                        mb_ids = f_ids[ix]
                        mb_fl = f_fl[ix]
                        mb_leg = f_leg[ix]
                        mb_lp = f_lp[ix]
                        mb_lp_cur = lp_cur_base[ix] if lp_cur_base is not None else mb_lp
                        if ref_net is not None and not warm:
                            with torch.no_grad():
                                ref_lp = ref_logp_fn(ref_net, mb_ids, mb_fl, mb_leg, amp)
                        else:
                            ref_lp = mb_lp_cur.float()
                        loss_p, vce_p, clp_p, kl_p, ent_p, ref_p, opp_p, kt_p, bel_p = step_fn(
                            model, mb_ids, mb_fl, mb_leg, f_act[ix], mb_lp, mb_lp_cur, f_adv[ix], f_tgt_v[ix],
                            f_keep[ix], f_opp[ix], f_pid[ix], f_pfl[ix], ref_lp,
                            f_ko[ix], f_kom[ix], f_kp[ix], f_kpm[ix], f_km[ix], f_kok[ix],
                            amp, use_spo, args.clip, args.kl_behavior, t_magnet,
                            t_pol_w, args.value_weight, args.value_all,
                            args.oppact_weight, args.katago_weight, args.belief_weight,
                            t_ref_kl, t_bel_mix, use_bel_mix_flag,
                        )
                        (loss_p / parts).backward()
                        step_loss = step_loss + loss_p.detach() / parts
                        st_vce = st_vce + vce_p / parts
                        st_clip = st_clip + clp_p / parts
                        st_kl = st_kl + kl_p / parts
                        st_ent = st_ent + ent_p / parts
                        st_ref = st_ref + ref_p / parts
                        st_opp = st_opp + opp_p / parts
                        st_kt = st_kt + kt_p / parts
                        st_bel = st_bel + bel_p / parts
                    if warm:
                        for p in m_params:
                            if id(p) not in val_head_ids:
                                p.grad = None
                    gn = torch.nn.utils.clip_grad_norm_(m_params, args.grad_clip, foreach=True if device.type == "cuda" else None)
                    bad = ~torch.isfinite(gn) | ~torch.isfinite(step_loss)
                    check_es = (not warm) and args.kl_early_stop > 0 and (s + 1 < n_steps_ep or ep + 1 < n_epochs)
                    if fused:
                        found_inf.copy_(bad.float())
                        opt.step()
                        st_kl_val = float(st_kl) if check_es else 0.0
                    else:
                        # Combine bad + st_kl into ONE GPU->CPU sync per gradient step
                        if check_es:
                            bad_f, st_kl_val = torch.stack([bad.float(), st_kl]).tolist()
                            is_bad = bad_f > 0.5
                        else:
                            is_bad = bool(bad)
                            st_kl_val = 0.0
                        if not is_bad:
                            opt.step()
                    with torch.no_grad():
                        torch._foreach_lerp_(e_params, m_params, 1.0 - args.ema)
                        n_e = state["ema_extra_steps"]
                        for d_, ps_ in ema_extra_params.items():
                            torch._foreach_lerp_(ps_, m_params, max(1.0 - d_, 1.0 / (n_e + 1)))
                        state["ema_extra_steps"] = n_e + 1
                    ok = ~bad
                    sums["loss"] = sums["loss"] + torch.where(ok, step_loss, zero)
                    sums["vce"] = sums["vce"] + torch.where(ok, st_vce, zero)
                    sums["clip"] = sums["clip"] + torch.where(ok, st_clip, zero)
                    sums["kl"] = sums["kl"] + torch.where(ok, st_kl, zero)
                    sums["ent"] = sums["ent"] + torch.where(ok, st_ent, zero)
                    sums["ref_kl"] = sums["ref_kl"] + torch.where(ok, st_ref, zero)
                    sums["opp"] = sums["opp"] + torch.where(ok, st_opp, zero)
                    sums["kt"] = sums["kt"] + torch.where(ok, st_kt, zero)
                    sums["bel"] = sums["bel"] + torch.where(ok, st_bel, zero)
                    sums["skipped"] = sums["skipped"] + bad.float()
                    if check_es and st_kl_val > args.kl_early_stop * args.target_kl:
                        early_stopped = True
                        break
                if early_stopped:
                    break

            # Measure post-policy KL for adaptive lr_mult
            with torch.no_grad():
                ns = min(bs, used)
                si = slice(0, ns)
                lp_a = ref_logp_fn(model, f_ids[si], f_fl[si], f_leg[si], amp)
                leg_s = f_leg[si] > 0
                p_a = lp_a.exp().masked_fill(~leg_s, 0.0)
                ref_s = lp_cur_base[si].float() if lp_cur_base is not None else f_lp[si].float()
                kl_iter = float(((p_a * (lp_a - ref_s)).masked_fill(~leg_s, 0.0).sum(-1) * (~f_frc[si]).float()).sum()
                                / (~f_frc[si]).float().sum().clamp_min(1.0))

            crit_ce = 0.0
            if priv_critic is not None:
                crit_ce = train_priv_critic_epochs(
                    priv_critic, critic_opt, _sel(b["feat"]), f_pid, f_pfl, f_opp, f_tgt_c,
                    cfg.n_oppact, epochs=args.critic_epochs, batch_size=min(4096, n_dec),
                    act_dropout=args.critic_act_dropout, grad_clip=1.0, gen=critic_gen,
                )
                state["critic_iters"] += 1

            aux_note = ""
            if not warm and args.aux_every > 0 and it % args.aux_every == 0:
                model.eval()
                lp_post = torch.empty((used, f_lp.shape[-1]), dtype=torch.float16, device=device)
                with torch.no_grad():
                    for m_idx in range(n_micro_used):
                        sl = slice(m_idx * bs, (m_idx + 1) * bs)
                        lp_post[sl] = ref_logp_fn(model, f_ids[sl], f_fl[sl], f_leg[sl], amp).half()
                saved_ts = model.value_trunk_scale
                try:
                    model.value_trunk_scale = 1.0
                    set_optimizer_lr(opt, lr * 0.5)
                    model.train()
                    aux_v, aux_c, aux_n = 0.0, 0.0, 0
                    for s in range(n_steps_ep):
                        opt.zero_grad(set_to_none=True)
                        parts = min(args.accum, n_micro - s * args.accum)
                        if parts <= 0:
                            break
                        sv = sc = zero
                        sloss = zero
                        for j in range(parts):
                            m_idx = s * args.accum + j
                            sl = slice(m_idx * bs, (m_idx + 1) * bs)
                            al, av, ac = aux_fn(
                                model, f_ids[sl], f_fl[sl], f_leg[sl], f_frc[sl], lp_post[sl], f_tgt_v[sl], f_opp[sl],
                                f_pid[sl], f_pfl[sl], f_ko[sl], f_kom[sl], f_kp[sl], f_kpm[sl], f_km[sl], f_kok[sl],
                                amp, args.value_weight, args.oppact_weight, args.katago_weight, args.belief_weight,
                                args.aux_clone_kl, t_bel_mix, use_bel_mix_flag,
                            )
                            (al / parts).backward()
                            sloss = sloss + al.detach() / parts
                            sv = sv + av / parts
                            sc = sc + ac / parts
                        gn = torch.nn.utils.clip_grad_norm_(m_params, args.grad_clip, foreach=True if device.type == "cuda" else None)
                        bad = ~torch.isfinite(gn) | ~torch.isfinite(sloss)
                        if fused:
                            found_inf.copy_(bad.float())
                            opt.step()
                        elif not bool(bad):
                            opt.step()
                        if not bool(bad):
                            with torch.no_grad():
                                torch._foreach_lerp_(e_params, m_params, 1.0 - args.ema)
                            aux_v += float(sv)
                            aux_c += float(sc)
                            aux_n += 1
                finally:
                    model.value_trunk_scale = saved_ts
                aux_note = f" | aux(vce {aux_v / max(aux_n, 1):.4f} ckl {aux_c / max(aux_n, 1):.4f})"

            t_tr = time.time() - t1
            sums = {k: float(v_) for k, v_ in sums.items()}
            steps = max(ran_steps - int(sums["skipped"]), 1)

            kl_step = sums["kl"] / steps
            kl_ctrl = max(kl_iter, 0.5 * kl_step)
            if not warm:
                if kl_ctrl > 2.0 * args.target_kl or early_stopped:
                    state["lr_mult"] = max(0.05, state["lr_mult"] / 1.5)
                elif (not in_cooldown) and kl_ctrl < 0.5 * args.target_kl:
                    # Freeze upward lr_mult growth during WSD cooldown so adaptive KL never fights LR decay
                    state["lr_mult"] = min(args.lr_mult_max, state["lr_mult"] * 1.5)
                if cur_tgt_ent > 0:
                    ent_i = sums["ent"] / steps
                    if ent_i < 0.85 * cur_tgt_ent:
                        state["magnet_mult"] = min(20.0, state["magnet_mult"] * 1.15)
                    elif ent_i > 1.15 * cur_tgt_ent:
                        state["magnet_mult"] = max(0.05, state["magnet_mult"] / 1.15)

            if pool is not None and (not args.exploiter) and args.pool_every > 0 and it % args.pool_every == 0:
                pool.add(it, ema)

            state["iteration"] = it
            state["seen"] += n_dec
            games_it = int(b["ended"].sum())
            state["games"] += games_it
            t_tot = time.time() - t0
            dps = n_dec / max(t_tot, 1e-6)
            gps = games_it / max(t_tot, 1e-6)
            mem = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0.0
            pool_note = ""
            if trained_pool_entry is not None:
                p_lbl = trained_pool_entry["name"] if trained_pool_entry.get("external") else f"snap_{trained_pool_entry['iter']}"
                pool_note = f" | pool({p_lbl}, n={len(pool)}, wr {100 * trained_pool_entry['wr']:.1f}%/{trained_pool_entry['games']}g)"
            crit_note = f" crit {crit_ce:.4f}{'*' if use_critic_adv else ''}" if priv_critic is not None else ""
            res_note = ""
            if args.resign_thresh > 0.0:
                r_rate = 100.0 * run_res / max(sp_end, 1)
                fp_rate = 100.0 * state["cal_fp"] / max(state["cal_would"], 1)
                res_note = f" | res {r_rate:.1f}%(fp {fp_rate:.2f}%/{state['cal_would']})"
            eg_note = f" eg1v1 {eg_count}" if args.eg_rescore > 0 else ""
            cd_tag = "[CD]" if in_cooldown else ""
            mult_note = f"x{lr_mult_used:.2f}" if abs(state["lr_mult"] - lr_mult_used) < 1e-6 else f"x{lr_mult_used:.2f}->{state['lr_mult']:.2f}"
            log(out, f"iter {it}{cd_tag} dec {n_dec:,} (kept {int(f_keep.sum()):,}, x{adv_scale:.3f}) games {games_it:,} ({gps:,.0f} g/s, {dps:,.0f} dec/s) | "
                     f"loss {sums['loss'] / steps:.4f} vce {sums['vce'] / steps:.4f}{crit_note} ent {sums['ent'] / steps:.3f} "
                     f"clip {sums['clip'] / steps:.3f} KL(s) {kl_step:.4f} KL(i) {kl_iter:.4f} | "
                     f"{ref_tag}({ref_kl_w:.3f}) {sums['ref_kl'] / steps:.4f} opp {sums['opp'] / steps:.4f} "
                     f"kt {sums['kt'] / steps:.4f} bel {sums['bel'] / steps:.4f}{eg_note} | "
                     f"lr {lr:.2e} ({mult_note}) mag {magnet:.4f} steps {steps}{'!' if early_stopped else ''} | "
                     f"act {t_act:.1f}s tr {t_tr:.1f}s mem {mem:.1f}GiB{res_note}{aux_note}{pool_note}")

            cd_end_it = (args.cooldown_from + args.cooldown_iters - 1) if args.cooldown_from > 0 else -1
            save_now = (args.save_every > 0 and it % args.save_every == 0)
            if in_cooldown and args.cooldown_save_every > 0 and ((it - args.cooldown_from + 1) % args.cooldown_save_every == 0 or it == cd_end_it):
                save_now = True
            if save_now:
                save_latest()
                torch.save({"cfg": asdict(cfg), "model": ema.state_dict()}, out / f"ema_{it}.pt")
                for d_, m_ in ema_extra.items():
                    torch.save({"cfg": asdict(cfg), "model": m_.state_dict()}, out / f"ema{d_:g}_{it}.pt")
            if args.eval_every > 0 and (it % args.eval_every == 0 or it == cd_end_it):
                run_eval(it)
            if args.stop_after_cooldown and cd_end_it > 0 and it >= cd_end_it:
                log(out, f"cooldown completed at iter {it}; stopping cleanly (ready for swa_ckpts.py)")
                break
    except KeyboardInterrupt:
        log(out, f"stopped at iter {state['iteration']}: saving latest.pt")
    finally:
        if actor is not None:
            try:
                actor.wait()
            except Exception:  # noqa: BLE001
                pass
        save_latest()
        collector.close()


if __name__ == "__main__":
    main()
