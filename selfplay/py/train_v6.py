"""High-throughput stateless Muon SPO/PPO trainer for v6 LoxiasModel (~8.6M) with zero-bias variance reduction.

Upgrades over train_v5.py:
  1. v6 architecture: 19th last-turn token (i["last"] + f["last"]), per-head QK-Norm, and public belief heads
     (unrevealed opponent species + revealed opponent move sets).
  2. Informed Asymmetric Privileged Critic (standalone PrivCritic, training-only, detached CLS features -> zero leak):
     strips hidden-team and simultaneous opponent-action variance from GAE advantages after --critic-warmup iters.
  3. Unified 16-dim Zero-Bias Dice+Luck Control Variate (--dice-luck-k 2): ONE shared libpkrl env.branch() pass per
     turn computes both AIVAT chance-event/HP deltas (14 dims) and unconditional next-state value/KO deltas (2 dims)
     for exact zero-bias variance reduction across all transitions (including KOs, crits, misses, freezes, damage rolls).
  4. Phasic Auxiliary Pass (--aux-every 4): extra full-trunk value/KataGo/oppact/belief epoch anchored by policy-cloning
     KL, plus fast per-iteration PrivCritic epochs on detached features.
  5. SPO (Simple Policy Optimization, ICML 2025) smooth TV trust-region surrogate (selectable via --policy-loss spo|ppo)
     and MuonAdamW optimizer by default.
  6. Retains all train_v5 fixes: on-policy lp_cur KL under --overlap, live PFSP pool updates, log-spaced historical
     retention, and fixed external recurrent pool anchors.

Usage:
    python selfplay/py/train_v6.py OUT_DIR --init PATH [options]
"""
from __future__ import annotations

import argparse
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
import luck as luckmod  # noqa: E402
from cpus import available_cpus  # noqa: E402
from loxias_model import LoxiasConfig, LoxiasModel, belief_step_loss  # noqa: E402
from model import EVENT_CAP, PrivCritic, count_parameters, katago_step_loss, katago_targets  # noqa: E402
from muon import MuonAdamW, set_optimizer_lr, split_muon_param_groups  # noqa: E402
from train_selfplay import (  # noqa: E402
    NEG,
    GpuMonitor,
    _Stepper,
    cap_and_filter,
    load_optimizer,
    log,
    lr_schedule,
    make_envs,
    oppact_classes,
    targets,
)
from train_v5 import V5OpponentPool  # noqa: E402

N_DICE_LUCK = luckmod.N_OUT_HP + 2  # 10 chance events + 4 HP/faint deltas + 2 value/wait dice deltas


def _act_forward(model: LoxiasModel, ids: torch.Tensor, floats: torch.Tensor, legal: torch.Tensor, amp: bool):
    with torch.autocast(ids.device.type, dtype=torch.bfloat16, enabled=amp):
        return model(ids, floats, legal)


def _act_forward_feat(model: LoxiasModel, ids: torch.Tensor, floats: torch.Tensor, legal: torch.Tensor, amp: bool):
    with torch.autocast(ids.device.type, dtype=torch.bfloat16, enabled=amp):
        logits, value, x = model(ids, floats, legal, features=True)
        return logits, value, x[:, 0]


class StatelessCollectorV6:
    """Double-buffered stateless libpkrl collector supporting PrivCritic, unified dice+luck branching, and PFSP anchors."""

    def __init__(
        self, envs, device: torch.device, turns: int, cfg: LoxiasConfig,
        act_fn=None, act_feat_fn=None,
        collect_priv: bool = True, use_critic: bool = True, dice_luck_k: int = 2, seed: int = 0,
    ):
        self.envs = list(envs)
        self.device = device
        self.turns = turns
        self.cfg = cfg
        self.n_moves, self.n_species = cfg.n_moves, cfg.n_species
        self.act_fn = act_fn or _act_forward
        self.act_feat_fn = act_feat_fn or _act_forward_feat
        self.collect_priv = collect_priv or use_critic
        self.use_critic = use_critic
        self.dice_luck_k = max(0, int(dice_luck_k))
        self.need_feat_buf = self.use_critic or (self.dice_luck_k > 0)
        e0 = self.envs[0]
        self.rows = [(sum(e.rows for e in self.envs[:i]), sum(e.rows for e in self.envs[:i + 1])) for i in range(len(self.envs))]
        self.gm = [(r0 // 2, r1 // 2) for r0, r1 in self.rows]
        R, G = self.rows[-1][1], self.rows[-1][1] // 2
        self.R, self.G = R, G
        self.obs = [e.reset() for e in self.envs]
        self.cpu_gen = torch.Generator().manual_seed(seed * 131 + 19)
        self.pool_model = None
        self.pool_player = None
        self.pool_h = None
        self.pool_side = None
        self.pool_games = 0
        self.pool_score = 0.0
        self.last_pool_stats = (0, 0.0)
        self.pending_pool_stats = (0, 0.0)
        self.bad_rows = torch.zeros((), dtype=torch.long, device=device)
        self._ended = torch.zeros(turns, G, dtype=torch.bool)
        self._outcome = torch.zeros(turns, G, dtype=torch.int8)

        def make_buf():
            d = {
                "ids": torch.zeros(turns, R, e0.IDS, dtype=torch.int16, device=device),
                "floats": torch.zeros(turns, R, e0.FLOATS, dtype=torch.float16, device=device),
                "legal": torch.zeros(turns, R, e0.SLOTS, dtype=torch.uint8, device=device),
                "valid": torch.zeros(turns, R, dtype=torch.bool, device=device),
                "raw_valid": torch.zeros(turns, R, dtype=torch.bool, device=device),
                "forced": torch.zeros(turns, R, dtype=torch.bool, device=device),
                "first": torch.zeros(turns, R, dtype=torch.bool, device=device),
                "action": torch.zeros(turns, R, dtype=torch.long, device=device),
                "logp": torch.zeros(turns, R, e0.SLOTS, dtype=torch.float16, device=device),
                "probs": torch.zeros(turns, R, 3, dtype=torch.float16, device=device),
                "oppact": torch.zeros(turns, R, dtype=torch.int16, device=device),
                "ended": torch.zeros(turns, G, dtype=torch.bool, device=device),
                "outcome": torch.zeros(turns, G, dtype=torch.int8, device=device),
            }
            if self.collect_priv:
                d["priv_ids"] = torch.zeros(turns, R, e0.PRIV_IDS, dtype=torch.int16, device=device)
                d["priv_floats"] = torch.zeros(turns, R, e0.PRIV_FLOATS, dtype=torch.float16, device=device)
            if self.need_feat_buf:
                d["feat"] = torch.zeros(turns, R, cfg.d, dtype=torch.float16, device=device)
            if self.use_critic:
                d["cprobs"] = torch.zeros(turns, R, 3, dtype=torch.float16, device=device)
            if self.dice_luck_k > 0:
                d["luck_x"] = torch.zeros(turns, R, N_DICE_LUCK, dtype=torch.float16, device=device)
                d["luck_xbar"] = torch.zeros(turns, R, N_DICE_LUCK, dtype=torch.float16, device=device)
                d["luck_ok"] = torch.zeros(turns, R, dtype=torch.bool, device=device)
            return d

        self.bufs = [make_buf(), make_buf()]
        self.bi = 0
        self.boot = None
        self.pending_boot = None

    def set_pool(self, pool_model: LoxiasModel, frac: float) -> None:
        self.pool_model = pool_model
        n_pool = max(1, min(self.G, round(self.G * frac)))
        side = torch.zeros(self.R, dtype=torch.bool, device=self.device)
        for g in range(n_pool):
            side[2 * g + (g % 2)] = True
        self.pool_side = side

    def set_pool_player(self, player) -> None:
        switched = player is not self.pool_player
        self.pool_player = player
        if player is not None:
            if self.pool_h is None or self.pool_h.shape != (self.R, player.d):
                self.pool_h = torch.zeros(self.R, player.d, device=self.device)
            elif switched:
                self.pool_h.zero_()

    def swap_buffer(self) -> None:
        self.bi ^= 1

    def stats(self) -> dict:
        keys = ("decisions", "games", "p1_wins", "ties", "cut_off", "invalid_actions", "engine_errors")
        ss = [e.stats() for e in self.envs]
        return {k: sum(s[k] for s in ss) for k in keys}

    def close(self) -> None:
        for e in self.envs:
            e.close()

    @torch.no_grad()
    def _forward(self, model: LoxiasModel, raw: dict, amp: bool):
        def _to(x: torch.Tensor) -> torch.Tensor:
            return x.clone() if self.device.type == "cpu" else x.to(self.device, non_blocking=True)

        ids = _to(raw["ids"])
        floats = _to(raw["floats"])
        legal_u8 = _to(raw["legal"])
        valid = _to(raw["valid"]).bool()
        forced = _to(raw["forced"]).bool()
        first = _to(raw["first"]).bool() & valid
        legal = legal_u8.clone()
        legal[~valid, 0] = 1
        if self.need_feat_buf:
            logits, value, feat = self.act_feat_fn(model, ids, floats, legal, amp)
            feat = feat.float()
        else:
            logits, value = self.act_fn(model, ids, floats, legal, amp)
            feat = None
        return ids, floats, legal_u8, legal, valid, forced, first, logits.float(), value.float(), feat

    def _dice_luck_job(self, env, t: int, r0: int, obs_i: dict, train_valid: torch.Tensor, act_host: torch.Tensor, v_curr: torch.Tensor):
        """Background pre-step job: branch each learner decision under K fresh RNG seeds (1 shared env.branch call)."""
        K = self.dice_luck_k
        vrows = torch.nonzero(train_valid.cpu()).squeeze(1)
        if vrows.numel() == 0:
            return None
        acts = act_host.long()
        rows = vrows.repeat_interleave(K)
        seeds = torch.randint(1, 2**62, (rows.numel(),), generator=self.cpu_gen)
        q0 = luckmod.hp_state(obs_i["ids"][vrows], obs_i["floats"][vrows])
        v_curr_cpu = v_curr[vrows.to(v_curr.device)].detach().cpu().float()

        def job():
            ob = env.branch(rows // 2, rows % 2, acts[rows], acts[rows ^ 1], seeds)
            n = rows.numel()
            br_ended = ob["ended"][:n].bool().clone()
            br_outcome = ob["outcome"][:n].clone()
            br_valid = ob["valid"][:n].bool().clone()
            br_nev = ob["n_events"][:n].long()
            br_is_val = (~br_ended) & br_valid
            br_ev_ok = br_is_val & (br_nev <= EVENT_CAP)

            # 14-dim chance events + HP/faint deltas (zero-masked identically to real step when ~br_ev_ok)
            ev_c = luckmod.event_counts(ob["events"][:n], ob["n_events"][:n])
            q1_b = luckmod.hp_state(ob["ids"][:n], ob["floats"][:n])
            ev_hp = torch.cat([ev_c, q0.repeat_interleave(K, dim=0) - q1_b], dim=-1) * br_ev_ok[:, None]
            ev_hp_bar = ev_hp.view(-1, K, luckmod.N_OUT_HP).mean(1)

            # Compact copies of valid non-ended branch observations for flat GPU V_pub evaluation
            val_idx = torch.nonzero(br_is_val).squeeze(1)
            if val_idx.numel() > 0:
                b_ids = ob["ids"][val_idx].clone()
                b_fl = ob["floats"][val_idx].clone()
                b_leg = ob["legal"][val_idx].clone()
            else:
                b_ids = b_fl = b_leg = None
            return (t, r0, vrows, q0, v_curr_cpu, br_ended, br_outcome, br_valid, ev_hp_bar, val_idx, b_ids, b_fl, b_leg)

        return job

    @torch.no_grad()
    def _finish_dice_luck(self, b: dict, model: LoxiasModel, amp: bool, res, obs_next: dict) -> None:
        """Complete dice+luck targets for turn t_prev after env.step() and pre() finished."""
        if res is None:
            return
        K = self.dice_luck_k
        t_prev, r0, vrows, q0, v_curr_cpu, br_ended, br_outcome, br_valid, ev_hp_bar, val_idx, b_ids, b_fl, b_leg = res
        N = vrows.numel()
        dev = self.device

        # 1) Evaluate V_pub on valid non-ended branch next states in chunks (eager bf16: ~10-20ms, zero recompile)
        z1_k = v_curr_cpu.repeat_interleave(K).clone()
        if val_idx.numel() > 0:
            v_br_parts = []
            chunk = 4096
            for j in range(0, val_idx.numel(), chunk):
                ci = b_ids[j:j + chunk].to(dev, non_blocking=True)
                cf = b_fl[j:j + chunk].to(dev, non_blocking=True)
                cl = b_leg[j:j + chunk].to(dev, non_blocking=True)
                with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
                    _, bv = model(ci, cf, cl)
                bp = torch.softmax(torch.nan_to_num(bv.float(), nan=0.0), -1).half().float()
                v_br_parts.append((bp[:, 0] - bp[:, 1]).cpu())
            z1_k[val_idx] = torch.cat(v_br_parts)
        rows = vrows.repeat_interleave(K)
        br_o = br_outcome.long()
        br_mine = torch.where((rows % 2) == 0, br_o, -br_o).float()
        z1_k = torch.where(br_ended, br_mine, z1_k)
        z1_bar = z1_k.view(N, K).mean(1)
        z2_bar = ((~br_ended) & (~br_valid)).float().view(N, K).mean(1)
        xbar = torch.cat([ev_hp_bar, z1_bar[:, None], z2_bar[:, None]], dim=-1)

        # 2) Compute real step's 14-dim chance events + HP/faint deltas directly on CPU from obs_next
        r_ended = obs_next["ended"][vrows // 2].bool()
        r_valid = obs_next["valid"][vrows].bool()
        r_nev = obs_next["n_events"][vrows].long()
        r_ev_ok = (~r_ended) & r_valid & (r_nev <= EVENT_CAP)
        ev_r = luckmod.event_counts(obs_next["events"][vrows], obs_next["n_events"][vrows])
        q1_r = luckmod.hp_state(obs_next["ids"][vrows], obs_next["floats"][vrows])
        x_ev_r = torch.cat([ev_r, q0 - q1_r], dim=-1) * r_ev_ok[:, None]

        dv = vrows.to(dev) + r0
        b["luck_xbar"][t_prev, dv] = xbar.to(dev, dtype=torch.float16, non_blocking=True)
        b["luck_x"][t_prev, dv, :luckmod.N_OUT_HP] = x_ev_r.to(dev, dtype=torch.float16, non_blocking=True)
        b["luck_ok"][t_prev, dv] = True

    @torch.no_grad()
    def run(self, model: LoxiasModel, amp: bool, generator: torch.Generator,
            critic: PrivCritic | None = None, publish: bool = True) -> dict:
        model.eval()
        if critic is not None:
            critic.eval()
        b = self.bufs[self.bi]
        if self.dice_luck_k > 0:
            b["luck_ok"].zero_()
        pending = [None] * len(self.envs)
        for t in range(self.turns):
            for i, env in enumerate(self.envs):
                (r0, r1), (g0, g1) = self.rows[i], self.gm[i]
                if pending[i] is not None:
                    pre_res = pending[i].wait()
                    pending[i] = None
                    self._ended[t - 1, g0:g1] = self.obs[i]["ended"].bool()
                    self._outcome[t - 1, g0:g1] = self.obs[i]["outcome"]
                    if self.dice_luck_k > 0:
                        self._finish_dice_luck(b, model, amp, pre_res, self.obs[i])
                raw_i = self.obs[i]
                ids, floats, legal_u8, legal, valid, forced, first, logits, value, feat = self._forward(model, raw_i, amp)
                legal_m = legal.bool()
                bad = torch.isnan(logits).any(-1) | ~torch.isfinite(logits).any(-1) | ~torch.isfinite(value).all(-1)
                logits = torch.where(bad[:, None], torch.where(legal_m, 0.0, float("-inf")), logits)
                value = torch.where(bad[:, None], torch.zeros_like(value), value)
                self.bad_rows = self.bad_rows + (bad & valid).sum()

                if self.pool_player is not None and self.pool_side is not None:
                    fs = self.pool_side[r0:r1]
                    reset_p = fs & first
                    if bool(reset_p.any()):
                        self.pool_h[r0:r1][reset_p] = 0.0
                    active_p = fs & valid
                    if bool(active_p.any()):
                        p_rows = torch.nonzero(active_p).squeeze(-1)
                        p_rows_cpu = p_rows.cpu()
                        if self.device.type == "cpu":
                            ev_sub = raw_i["events"][p_rows_cpu].clone()
                            nev_sub = raw_i["n_events"][p_rows_cpu].clone()
                        else:
                            ev_sub = raw_i["events"][p_rows_cpu].to(self.device, non_blocking=True)
                            nev_sub = raw_i["n_events"][p_rows_cpu].to(self.device, non_blocking=True)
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
                        logits = logits.clone()
                        logits[p_rows] = pl_sub
                elif self.pool_model is not None and self.pool_side is not None:
                    fs = self.pool_side[r0:r1]
                    if bool((fs & valid).any()):
                        pl, _ = self.act_fn(self.pool_model, ids, floats, legal, amp)
                        pl = pl.float()
                        bad_p = torch.isnan(pl).any(-1) | ~torch.isfinite(pl).any(-1)
                        pl = torch.where(bad_p[:, None], torch.where(legal_m, 0.0, float("-inf")), pl)
                        logits = torch.where(fs[:, None], pl, logits)

                logp = torch.log_softmax(logits, -1)
                action = torch.multinomial(logp.exp(), 1, generator=generator).squeeze(-1)
                act_host = action.to(torch.uint8).cpu()
                opp_cls = oppact_classes(ids, valid, action, self.n_moves, self.n_species)
                probs = torch.softmax(value, -1).half()
                train_valid = valid if self.pool_side is None else (valid & ~self.pool_side[r0:r1])

                b["oppact"][t, r0:r1] = opp_cls.to(torch.int16)
                b["ids"][t, r0:r1] = ids
                b["floats"][t, r0:r1] = floats.half()
                b["legal"][t, r0:r1] = legal_u8
                b["valid"][t, r0:r1] = train_valid
                b["raw_valid"][t, r0:r1] = valid
                b["forced"][t, r0:r1] = forced
                b["first"][t, r0:r1] = first
                b["action"][t, r0:r1] = action
                b["logp"][t, r0:r1] = logp.clamp_min(NEG).half()
                b["probs"][t, r0:r1] = probs
                if self.collect_priv:
                    pid = raw_i["priv_ids"].clone() if self.device.type == "cpu" else raw_i["priv_ids"].to(self.device, non_blocking=True)
                    pfl = raw_i["priv_floats"].clone() if self.device.type == "cpu" else raw_i["priv_floats"].to(self.device, non_blocking=True)
                    b["priv_ids"][t, r0:r1] = pid
                    b["priv_floats"][t, r0:r1] = pfl.half()
                if self.need_feat_buf:
                    b["feat"][t, r0:r1] = feat.half()
                if self.use_critic and critic is not None:
                    cl = critic(feat, pid, pfl.float(), opp_cls).float()
                    b["cprobs"][t, r0:r1] = torch.softmax(torch.nan_to_num(cl, nan=0.0), -1).half()

                pre_job = None
                if self.dice_luck_k > 0:
                    pf32 = probs.float()
                    v_curr = pf32[:, 0] - pf32[:, 1]
                    pre_job = self._dice_luck_job(env, t, r0, raw_i, train_valid, act_host, v_curr)
                pending[i] = _Stepper(env, act_host, pre=pre_job)

        for i in range(len(self.envs)):
            g0, g1 = self.gm[i]
            pre_res = pending[i].wait()
            self._ended[self.turns - 1, g0:g1] = self.obs[i]["ended"].bool()
            self._outcome[self.turns - 1, g0:g1] = self.obs[i]["outcome"]
            if self.dice_luck_k > 0:
                self._finish_dice_luck(b, model, amp, pre_res, self.obs[i])
        b["ended"].copy_(self._ended)
        b["outcome"].copy_(self._outcome)

        run_pool_games = 0
        run_pool_score = 0.0
        if self.pool_side is not None:
            pool_game = (self.pool_side[0::2] | self.pool_side[1::2]).cpu()
            ended_pool = self._ended & pool_game[None, :]
            learner_p1 = (~self.pool_side[0::2]).cpu()
            out_f = self._outcome.float()
            score = (torch.where(learner_p1[None, :], out_f, -out_f) + 1.0) / 2.0
            run_pool_games = int(ended_pool.sum())
            run_pool_score = float((score * ended_pool).sum())
            self.pool_games += run_pool_games
            self.pool_score += run_pool_score

        # Bootstrap value & PrivCritic predictions for running games
        vs, fs_list, ps, cs = [], [], [], []
        none_cls_id = self.cfg.n_oppact - 1
        for i in range(len(self.envs)):
            raw_i = self.obs[i]
            _, _, _, _, valid, _, first, _, value, feat = self._forward(model, raw_i, amp)
            value = torch.where(torch.isfinite(value).all(-1, keepdim=True), value, torch.zeros_like(value))
            vs.append(valid)
            fs_list.append(first)
            ps.append(torch.softmax(value, -1).half().float())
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

        # Fill real next-step value/wait dims (14..15) of luck_x across all turns t = 0..T-1 cleanly on GPU
        if self.dice_luck_k > 0:
            dev = self.device
            game = torch.arange(self.R, device=dev) // 2
            player = torch.arange(self.R, device=dev) % 2
            probs_all = b["probs"].float()
            v_all = probs_all[..., 0] - probs_all[..., 1]  # [T, R]
            v_boot = boot["probs"][:, 0] - boot["probs"][:, 1]  # [R]
            v_next_all = torch.cat([v_all[1:], v_boot[None, :]], dim=0)  # [T, R]
            valid_next_all = torch.cat([b["raw_valid"][1:], boot["raw_valid"][None, :]], dim=0)  # [T, R]
            r_end = b["ended"][:, game]  # [T, R]
            r_o = b["outcome"][:, game].long()
            r_mine = torch.where(player[None, :] == 0, r_o, -r_o).float()
            r_is_val = (~r_end) & valid_next_all
            r_is_wait = (~r_end) & (~valid_next_all)
            z1_real = torch.where(r_end, r_mine, torch.where(r_is_val, v_next_all, v_all))
            b["luck_x"][..., luckmod.N_OUT_HP] = z1_real.half()
            b["luck_x"][..., luckmod.N_OUT_HP + 1] = r_is_wait.half()

        if publish:
            self.boot = boot
            self.last_pool_stats = (run_pool_games, run_pool_score)
        else:
            self.pending_boot = boot
            self.pending_pool_stats = (run_pool_games, run_pool_score)
        return b


class _StatelessActorV6(threading.Thread):
    """Plays next iteration asynchronously on a high-priority CUDA stream while learner trains."""

    def __init__(self, collector: StatelessCollectorV6, model: LoxiasModel, critic: PrivCritic | None,
                 amp: bool, gen: torch.Generator, stream, pool_entry: dict | None = None):
        super().__init__(daemon=True)
        self.collector, self.model, self.critic = collector, model, critic
        self.amp, self.gen, self.stream, self.pool_entry = amp, gen, stream, pool_entry
        self.error, self.b, self.boot, self.pool_stats = None, None, None, (0, 0.0)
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
        return self.b, self.boot, self.pool_stats, self.pool_entry


def build_dice_luck_batch(b: dict) -> dict:
    """Build LuckCorrector input dict D from StatelessCollectorV6's 16-dim unconditional zero-bias control variate."""
    t_i, r_i = torch.nonzero(b["luck_ok"], as_tuple=True)
    o_i = r_i ^ 1
    ids = b["ids"].long()
    valid = b["raw_valid"]

    def move_of(t, r):
        slot = b["action"][t, r].long()
        mv = ids[t, r, 12 + slot.clamp(0, 3)]
        return torch.where(valid[t, r] & (slot < 4), mv, torch.full_like(mv, luckmod.SWITCH))

    ov = valid[t_i, o_i]
    return {
        "t": t_i, "r": r_i,
        "ctx": {
            "f_own": b["feat"][t_i, r_i],
            "f_opp": b["feat"][t_i, o_i] * ov[:, None],
            "opp_valid": ov,
            "m_own": move_of(t_i, r_i),
            "m_opp": move_of(t_i, o_i),
        },
        "x": b["luck_x"][t_i, r_i].float(),
        "xbar": b["luck_xbar"][t_i, r_i].float(),
    }


def flat_ppo_step_v6(
    model: LoxiasModel,
    ids, floats, legal_u8, action, lp_old, lp_cur, adv, tgt, keep, oppact,
    priv_ids, priv_floats, ref_logp,
    kt_own, kt_own_m, kt_opp, kt_opp_m, kt_margin, kt_ok,
    amp: bool, use_spo: bool, clip: float, kl_coef: float, magnet: float,
    policy_weight: float, value_weight: float, value_all: bool,
    oppact_weight: float, katago_weight: float, belief_weight: float, ref_kl_weight: float,
):
    """Single compiled flat-batch SPO/PPO + public value + oppact + KataGo + belief + Anchor/MMD KL step."""
    use_opp = oppact_weight > 0 and hasattr(model, "oppact")
    use_kt = katago_weight > 0 and hasattr(model, "katago_own")
    use_bel = belief_weight > 0 and hasattr(model, "belief_species")
    need_feat = use_opp or use_kt or use_bel
    with torch.autocast(ids.device.type, dtype=torch.bfloat16, enabled=amp):
        out = model(ids, floats.float(), legal_u8, features=need_feat)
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

    loss = policy_weight * pol_term + value_weight * val_loss

    ref_kl_val = torch.zeros((), device=ids.device)
    if ref_kl_weight > 0.0 and policy_weight > 0.0:
        kl_r = (p * (logp - ref_logp.float())).masked_fill(~legal, 0.0).sum(-1)
        ref_kl_val = (kl_r * sel).sum() / n_pol
        loss = loss + (ref_kl_weight * policy_weight) * ref_kl_val

    opp_val = torch.zeros((), device=ids.device)
    kt_val = torch.zeros((), device=ids.device)
    bel_val = torch.zeros((), device=ids.device)
    if need_feat:
        x = out[2].float()
        if use_opp:
            none_cls = model.cfg.n_oppact - 1
            lab = oppact.long()
            ok = (lab < none_cls).float()
            ce = F.cross_entropy(model.oppact(x[:, 0]).float(), lab, reduction="none")
            opp_val = (ce * ok).sum() / ok.sum().clamp_min(1.0)
            loss = loss + oppact_weight * opp_val
        if use_kt:
            ks, kn = katago_step_loss(model, x, {
                "kt_own": kt_own, "kt_own_m": kt_own_m,
                "kt_opp": kt_opp, "kt_opp_m": kt_opp_m,
                "kt_margin": kt_margin, "kt_ok": kt_ok,
            })
            kt_val = ks / kn.clamp_min(1.0)
            loss = loss + katago_weight * kt_val
        if use_bel:
            bel_val = belief_step_loss(model, x, ids, priv_ids, priv_floats)
            loss = loss + belief_weight * bel_val

    clip_frac = (((ratio.detach() - 1.0).abs() > clip).float() * sel).sum() / n_pol
    kl_step = (kl_b.detach() * sel).sum() / n_pol
    ent = (-neg_ent.detach() * sel).sum() / n_pol
    return loss, val_loss.detach(), clip_frac, kl_step, ent, ref_kl_val.detach(), opp_val.detach(), kt_val.detach(), bel_val.detach()


def flat_aux_step_v6(
    model: LoxiasModel,
    ids, floats, legal_u8, forced, lp_post, tgt, oppact, priv_ids, priv_floats,
    kt_own, kt_own_m, kt_opp, kt_opp_m, kt_margin, kt_ok,
    amp: bool, value_weight: float, oppact_weight: float, katago_weight: float, belief_weight: float, clone_kl_weight: float,
):
    """PPG-style auxiliary representation step: full-trunk value/KataGo/oppact/belief with policy-cloning KL anchor."""
    use_opp = oppact_weight > 0 and hasattr(model, "oppact")
    use_kt = katago_weight > 0 and hasattr(model, "katago_own")
    use_bel = belief_weight > 0 and hasattr(model, "belief_species")
    need_feat = use_opp or use_kt or use_bel
    with torch.autocast(ids.device.type, dtype=torch.bfloat16, enabled=amp):
        out = model(ids, floats.float(), legal_u8, features=need_feat)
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
        x = out[2].float()
        if use_opp:
            none_cls = model.cfg.n_oppact - 1
            lab = oppact.long()
            ok = (lab < none_cls).float()
            ce = F.cross_entropy(model.oppact(x[:, 0]).float(), lab, reduction="none")
            loss = loss + oppact_weight * ((ce * ok).sum() / ok.sum().clamp_min(1.0))
        if use_kt:
            ks, kn = katago_step_loss(model, x, {
                "kt_own": kt_own, "kt_own_m": kt_own_m,
                "kt_opp": kt_opp, "kt_opp_m": kt_opp_m,
                "kt_margin": kt_margin, "kt_ok": kt_ok,
            })
            loss = loss + katago_weight * (ks / kn.clamp_min(1.0))
        if use_bel:
            loss = loss + belief_weight * belief_step_loss(model, x, ids, priv_ids, priv_floats)
    return loss, val_loss.detach(), clone_term.detach()


def train_priv_critic_epochs(
    critic: PrivCritic, critic_opt: torch.optim.Optimizer,
    f_feat: torch.Tensor, f_pid: torch.Tensor, f_pfl: torch.Tensor, f_opp: torch.Tensor, f_tgt_c: torch.Tensor,
    n_oppact: int, epochs: int = 2, batch_size: int = 4096, act_dropout: float = 0.1,
    grad_clip: float = 1.0, gen: torch.Generator | None = None,
) -> float:
    """Fast standalone training passes for PrivCritic on detached CLS features (zero trunk leakage)."""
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
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    root = Path(__file__).resolve().parents[2]
    ap.add_argument("--init", default=None, help="initial v6 LoxiasModel checkpoint (e.g. distill_v6 best.pt)")
    ap.add_argument("--tables", default=str(root / "selfplay" / "data" / "tables"))
    ap.add_argument("--teams-a", default=str(root / "selfplay" / "teams" / "superpool" / "gen1ou"))
    ap.add_argument("--teams-b", default=str(root / "selfplay" / "data" / "teams" / "hl_05_26" / "gen1ou"))
    ap.add_argument("--share-a", type=float, default=0.5)
    ap.add_argument("--games", type=int, default=4096)
    ap.add_argument("--turns", type=int, default=32)
    ap.add_argument("--batch-size", type=int, default=8192, help="flat decisions per microbatch")
    ap.add_argument("--accum", type=int, default=4, help="microbatches per gradient step (8192*4=32768 dec/step)")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--lanes", type=int, default=2)
    ap.add_argument("--iterations", type=int, default=1_000_000)
    # Architecture defaults (~8.63M v6 LoxiasModel)
    ap.add_argument("--width", type=int, default=320)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--ff", type=int, default=896)
    ap.add_argument("--emb", type=int, default=32)
    ap.add_argument("--no-pair-bias", action="store_true")
    ap.add_argument("--no-last-token", action="store_true")
    ap.add_argument("--no-qk-norm", action="store_true")
    # Optimizer & schedules (Muon by default in v6!)
    ap.add_argument("--optimizer", choices=("muon", "adamw"), default="muon")
    ap.add_argument("--muon-lr-ratio", type=float, default=1.0)
    ap.add_argument("--muon-momentum", type=float, default=0.95)
    ap.add_argument("--fused-adam", choices=("auto", "on", "off"), default="auto")
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--lr-schedule", choices=("cosine", "ataraxos"), default="cosine")
    ap.add_argument("--lr-max", type=float, default=5e-5)
    ap.add_argument("--lr-min", type=float, default=3e-6)
    ap.add_argument("--lr-warmup-iters", type=int, default=50)
    ap.add_argument("--lr-total-decisions", type=float, default=10e9)
    ap.add_argument("--lr-scale", type=float, default=1.0)
    ap.add_argument("--lr-mult-max", type=float, default=1.5)
    ap.add_argument("--target-kl", type=float, default=0.01)
    ap.add_argument("--kl-early-stop", type=float, default=2.0)
    # SPO/PPO & value / aux losses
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
    ap.add_argument("--belief-weight", type=float, default=0.05)
    ap.add_argument("--filter-quantile", type=float, default=0.25)
    ap.add_argument("--filter-min", type=float, default=0.01)
    ap.add_argument("--adv-cap-quantile", type=float, default=0.95)
    ap.add_argument("--adv-norm", action="store_true", default=True)
    ap.add_argument("--adv-z-clip", type=float, default=4.0)
    ap.add_argument("--adv-target-rms", type=float, default=0.15)
    # v6 Variance Reduction: optional PrivCritic + unified 16-dim Dice+Luck control variate + optional PPG Aux passes
    ap.add_argument("--priv-critic", action="store_true", default=False)
    ap.add_argument("--no-priv-critic", action="store_false", dest="priv_critic")
    ap.add_argument("--critic-warmup", type=int, default=50, help="iters of PrivCritic training before driving policy advantages")
    ap.add_argument("--critic-epochs", type=int, default=2, help="standalone PrivCritic epochs per iter on detached CLS features")
    ap.add_argument("--critic-lr", type=float, default=3e-4)
    ap.add_argument("--critic-act-dropout", type=float, default=0.1)
    ap.add_argument("--dice-luck-k", type=int, default=1, help="fresh RNG seeds per turn for unified 16-dim dice+luck control variate (0: off)")
    ap.add_argument("--luck-warmup", type=int, default=10, help="iters before LuckCorrector applies out-of-sample correction")
    ap.add_argument("--aux-every", type=int, default=0, help="PPG full-trunk aux pass every N iters (0: off)")
    ap.add_argument("--aux-clone-kl", type=float, default=1.0, help="policy-cloning KL weight during PPG aux pass")
    # Two-phase anti-cycling Nash magnet: Anchored -> Continuous MMD
    ap.add_argument("--anchor-iters", type=int, default=200)
    ap.add_argument("--anchor-start", type=float, default=0.5)
    ap.add_argument("--anchor-end", type=float, default=0.005)
    ap.add_argument("--mmd-kl", type=float, default=0.005)
    ap.add_argument("--mmd-ema", type=float, default=0.9995)
    ap.add_argument("--magnet-scale", type=float, default=0.5)
    ap.add_argument("--target-entropy", type=float, default=0.24)
    # PFSP league
    ap.add_argument("--pool-frac", type=float, default=0.30)
    ap.add_argument("--pool-size", type=int, default=16)
    ap.add_argument("--pool-every", type=int, default=200)
    ap.add_argument("--pool-switch-every", type=int, default=0)
    ap.add_argument("--pool-anchor", action="append", default=[])
    # EMA, eval, infra
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--ema-extra", default="0.9995,0.9999")
    ap.add_argument("--eval-opponent", action="append", default=[])
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--eval-games", type=int, default=2000)
    ap.add_argument("--eval-seed", type=int, default=12345)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--compile", choices=("auto", "on", "off"), default="auto")
    ap.add_argument("--overlap", action="store_true", default=True)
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

    latest = out / "latest.pt"
    ck = torch.load(latest, map_location=device, weights_only=False) if latest.exists() else None
    init_ck = torch.load(os.path.expanduser(args.init), map_location="cpu", weights_only=False) if (args.init and ck is None) else None
    if ck is not None:
        cfg = LoxiasConfig(**ck["cfg"])
    elif init_ck is not None:
        cfg = LoxiasConfig(**{
            **init_ck["cfg"],
            "oppact_head": init_ck["cfg"].get("oppact_head", False) or args.oppact_weight > 0,
            "katago_heads": init_ck["cfg"].get("katago_heads", False) or args.katago_weight > 0,
            "belief_heads": init_ck["cfg"].get("belief_heads", False) or args.belief_weight > 0,
        })
    else:
        cfg = LoxiasConfig(
            d=args.width, layers=args.layers, ff=args.ff, emb=args.emb,
            pair_bias=not args.no_pair_bias,
            oppact_head=args.oppact_weight > 0,
            katago_heads=args.katago_weight > 0,
            belief_heads=args.belief_weight > 0,
            last_token=not args.no_last_token,
            qk_norm=not args.no_qk_norm,
        )

    model = LoxiasModel(cfg).to(device)
    model.value_trunk_scale = args.value_trunk_scale
    if init_ck is not None:
        model.load_state_dict(init_ck.get("ema") or init_ck["model"], strict=False)

    ema = LoxiasModel(cfg).to(device).eval().requires_grad_(False)
    ema.load_state_dict(model.state_dict())
    ema_decays = sorted({float(x) for x in args.ema_extra.split(",") if x.strip()} | ({args.mmd_ema} if args.mmd_kl > 0 else set()))
    ema_extra = {}
    for d_ in ema_decays:
        m_ = LoxiasModel(cfg).to(device).eval().requires_grad_(False)
        m_.load_state_dict(model.state_dict())
        ema_extra[d_] = m_

    anchor_model = None
    if args.anchor_iters > 0 and (init_ck is not None or (ck is not None and "anchor" in ck)):
        anchor_model = LoxiasModel(cfg).to(device).eval().requires_grad_(False)
        anchor_model.load_state_dict(model.state_dict())

    # Standalone training-only Privileged Critic (zero inference footprint, physically isolated from actor trunk)
    priv_critic, critic_opt = None, None
    if args.priv_critic:
        priv_critic = PrivCritic(cfg).to(device)
        critic_opt = torch.optim.AdamW(priv_critic.parameters(), lr=args.critic_lr, weight_decay=args.weight_decay)

    luck_corrector = luckmod.LuckCorrector(
        cfg.d, cfg.n_moves, device, epochs=1.0, batch=1024, lr=3e-4,
        warmup=args.luck_warmup, seed=args.seed, n_out=N_DICE_LUCK,
    ) if args.dice_luck_k > 0 else None

    fused = (args.optimizer != "muon") and (args.fused_adam == "on" or (args.fused_adam == "auto" and device.type == "cuda"))
    if args.optimizer == "muon":
        opt = MuonAdamW(split_muon_param_groups(
            model, lr=1e-4, weight_decay=args.weight_decay,
            muon_lr_ratio=args.muon_lr_ratio, muon_momentum=args.muon_momentum,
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

    state = {"iteration": 0, "seen": 0, "games": 0, "lr_mult": 1.0, "magnet_mult": 1.0, "ema_extra_steps": 0, "critic_iters": 0}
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
        if luck_corrector is not None and "luck" in ck:
            try:
                luck_corrector.load_state_dict(ck["luck"])
            except Exception:  # noqa: BLE001
                pass
        opt_loaded = load_optimizer(opt, ck["opt"], opt_params)
        state = ck["state"]
        state.setdefault("games", 0)
        state.setdefault("magnet_mult", 1.0)
        state.setdefault("ema_extra_steps", 0)
        state.setdefault("critic_iters", 0)
        log(out, f"resumed train_v6 at iter {state['iteration']} ({state['seen']:,} dec, {state['games']:,} games)"
                 + ("" if opt_loaded else "; fresh optimizer moments"))

    use_compile = args.compile == "on" or (args.compile == "auto" and device.type == "cuda")
    step_fn = flat_ppo_step_v6
    aux_fn = flat_aux_step_v6
    act_fn = _act_forward
    act_feat_fn = _act_forward_feat
    ref_fn = _act_forward
    if use_compile:
        try:
            step_fn = torch.compile(flat_ppo_step_v6, dynamic=False)
            aux_fn = torch.compile(flat_aux_step_v6, dynamic=False)
            act_fn = torch.compile(_act_forward, dynamic=False)
            act_feat_fn = torch.compile(_act_forward_feat, dynamic=False)
            ref_fn = torch.compile(_act_forward, dynamic=False)
        except Exception as e:  # noqa: BLE001
            log(out, f"torch.compile unavailable ({type(e).__name__}): eager")

    envs = make_envs(args.games, threads, args.seed, args.tables, (args.teams_a, args.teams_b),
                     lanes=args.lanes, share_a=args.share_a, max_turns=args.max_turns)
    collector = StatelessCollectorV6(
        envs, device, args.turns, cfg,
        act_fn=act_fn, act_feat_fn=act_feat_fn,
        collect_priv=(cfg.belief_heads or args.priv_critic),
        use_critic=args.priv_critic,
        dice_luck_k=args.dice_luck_k,
        seed=args.seed,
    )

    pool, pool_model = None, None
    pool_switch_every = args.pool_switch_every or max(1, round(64 / max(args.turns, 1)))
    pool_entry, pool_iters_left = None, 0
    if args.pool_frac > 0:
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
        pool_model = LoxiasModel(cfg).to(device).eval().requires_grad_(False)
        collector.set_pool(pool_model, args.pool_frac)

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
                             teams=(args.teams_a, args.teams_b), share_a=args.share_a, threads=threads,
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
        if luck_corrector is not None:
            payload["luck"] = luck_corrector.state_dict()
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
    log(out, f"train_v6: LoxiasModel {count_parameters(model):,} params (d={cfg.d} L={cfg.layers} ff={cfg.ff} "
             f"last={cfg.last_token} qk_norm={cfg.qk_norm} pair_bias={cfg.pair_bias} oppact={cfg.oppact_head} "
             f"katago={cfg.katago_heads} belief={cfg.belief_heads}); opt={args.optimizer} pol={args.policy_loss} "
             f"priv_critic={args.priv_critic}(w={args.critic_warmup}) dice_luck_k={args.dice_luck_k} "
             f"aux_every={args.aux_every} trunk_scale={model.value_trunk_scale:g} overlap={args.overlap} "
             f"bs={args.batch_size}x{args.accum} mmd={args.mmd_kl:g}@{args.mmd_ema:g} ent={args.target_entropy:g} "
             f"pool={args.pool_frac:g}(n={args.pool_size},ext={ext_names}); {args.games}x{args.turns} on {device} ({threads}t)")

    if state["iteration"] == 0 and args.eval_every > 0:
        run_eval(0)

    def _stop(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _stop)
    mmd_model = ema_extra.get(args.mmd_ema)
    use_spo = args.policy_loss == "spo"
    try:
        while state["iteration"] < args.iterations:
            it = state["iteration"] + 1
            t0 = time.time()
            was_overlap = actor is not None
            if actor is not None:
                b, collector.boot, (pg, ps), trained_pool_entry = actor.wait()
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
            if pool is not None:
                pool.update_entry(trained_pool_entry, pg, ps)
            t_act = time.time() - t0

            # Launch next iteration's actor asynchronously BEFORE training starts
            if args.overlap:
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
                actor = _StatelessActorV6(collector, actor_model, actor_critic, amp, actor_gen, actor_stream, pool_entry=pool_entry)

            # Public value targets (always strictly public) and PrivCritic targets
            _, tgt_v = targets(b, collector.boot, args.lambda_adv, args.lambda_value, probs_key="probs")
            use_critic_adv = (priv_critic is not None) and (state["critic_iters"] >= args.critic_warmup)
            if priv_critic is not None:
                _, tgt_c = targets(b, collector.boot, args.lambda_adv, args.lambda_value, probs_key="cprobs")
            else:
                tgt_c = tgt_v
            probs_key = "cprobs" if use_critic_adv else "probs"

            # Unified 16-dim zero-bias dice+luck control variate (out-of-sample, auto variance-gated)
            luck_corr = None
            luck_stats = None
            if luck_corrector is not None:
                delta_raw, _ = targets(b, collector.boot, 0.0, args.lambda_value, probs_key=probs_key)
                D_luck = build_dice_luck_batch(b)
                luck_corr, luck_stats = luck_corrector.correct(delta_raw, D_luck)
                luck_corrector.fit(delta_raw, D_luck)

            adv, _ = targets(b, collector.boot, args.lambda_adv, args.lambda_value, probs_key=probs_key, luck=luck_corr)
            eligible = b["valid"] & ~b["forced"]
            adv, keep, thr, cap, adv_scale = cap_and_filter(
                adv, eligible, args.adv_cap_quantile, args.filter_quantile, args.filter_min,
                "rms", adv_norm=args.adv_norm, adv_z_clip=args.adv_z_clip, adv_target_rms=args.adv_target_rms,
            )
            kt = katago_targets(b["ids"], b["floats"], b["valid"], b["first"], b["ended"], b["outcome"]) if (args.katago_weight > 0 and cfg.katago_heads) else None

            # Flatten valid decisions once
            v = b["valid"]
            n_dec = int(v.sum())
            if n_dec == 0:
                continue
            f_ids = b["ids"][v]
            f_fl = b["floats"][v]
            f_leg = b["legal"][v]
            f_frc = b["forced"][v]
            f_act = b["action"][v]
            f_lp = b["logp"][v]
            f_adv = adv[v]
            f_tgt_v = tgt_v[v]
            f_tgt_c = tgt_c[v]
            f_keep = keep[v]
            f_opp = b["oppact"][v]
            if collector.collect_priv:
                f_pid = b["priv_ids"][v]
                f_pfl = b["priv_floats"][v]
            else:
                f_pid = torch.zeros(n_dec, 36, dtype=torch.int16, device=device)
                f_pfl = torch.zeros(n_dec, 18, dtype=torch.float16, device=device)
            if kt is not None:
                f_ko, f_kom = kt["kt_own"][v], kt["kt_own_m"][v]
                f_kp, f_kpm = kt["kt_opp"][v], kt["kt_opp_m"][v]
                f_km, f_kok = kt["kt_margin"][v], kt["kt_ok"][v]
            else:
                z = torch.zeros(n_dec, device=device)
                f_ko = f_kom = f_kp = f_kpm = f_km = f_kok = z

            # Two-phase anti-cycling anchor selection
            if anchor_model is not None and it <= args.anchor_iters:
                frac_a = (it - 1) / max(args.anchor_iters, 1)
                ref_kl_w = args.anchor_start + (args.anchor_end - args.anchor_start) * frac_a
                ref_net = anchor_model
                ref_tag = "anchor"
            elif args.mmd_kl > 0 and mmd_model is not None:
                ref_kl_w = args.mmd_kl
                ref_net = mmd_model
                ref_tag = "mmd"
            else:
                ref_kl_w = 0.0
                ref_net = None
                ref_tag = "off"

            perm = torch.randperm(n_dec, device=device)
            bs = min(args.batch_size, n_dec)
            n_micro = n_dec // bs
            n_steps = max(1, n_micro // args.accum)
            n_micro_used = min(n_micro, n_steps * args.accum)
            used = n_micro_used * bs
            dec_per_step = bs * args.accum

            lr, magnet = lr_schedule(
                state["seen"], dec_per_step, 50.0 if args.init else 1.0,
                schedule=args.lr_schedule, lr_max=args.lr_max, lr_min=args.lr_min,
                lr_warmup_iters=args.lr_warmup_iters, lr_total_decisions=args.lr_total_decisions, iteration=it,
            )
            magnet *= args.magnet_scale * state.get("magnet_mult", 1.0)
            warm = it <= args.value_warmup
            lr_mult_used = state["lr_mult"]
            lr *= lr_mult_used * args.lr_scale
            set_optimizer_lr(opt, lr)

            # Recompute on-policy lp_cur under --overlap so kl_behavior / kl_early_stop / kl_iter never pull backward
            t1 = time.time()
            lp_cur = None
            if was_overlap and not warm:
                model.eval()
                lp_cur = torch.empty((used, f_lp.shape[-1]), dtype=torch.float16, device=device)
                with torch.no_grad():
                    for m_idx in range(n_micro_used):
                        sl = slice(m_idx * bs, (m_idx + 1) * bs)
                        ix = perm[sl]
                        lg_c, _ = ref_fn(model, f_ids[ix], f_fl[ix].float(), f_leg[ix], amp)
                        lp_cur[sl] = torch.log_softmax(lg_c.float().masked_fill(f_leg[ix] == 0, NEG), -1).clamp_min(NEG).half()

            model.train()
            zero = torch.zeros((), device=device)
            sums = {k: zero for k in ("loss", "vce", "clip", "kl", "ent", "ref_kl", "opp", "kt", "bel", "skipped")}
            ran_steps = 0
            early_stopped = False
            for s in range(n_steps):
                ran_steps = s + 1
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
                    ix = perm[sl]
                    mb_lp_cur = lp_cur[sl] if lp_cur is not None else f_lp[ix]
                    if ref_net is not None and not warm:
                        with torch.no_grad():
                            rl, _ = ref_fn(ref_net, f_ids[ix], f_fl[ix].float(), f_leg[ix], amp)
                            ref_lp = torch.log_softmax(rl.float().masked_fill(f_leg[ix] == 0, NEG), -1).clamp_min(NEG)
                    else:
                        ref_lp = mb_lp_cur
                    loss_p, vce_p, clp_p, kl_p, ent_p, ref_p, opp_p, kt_p, bel_p = step_fn(
                        model, f_ids[ix], f_fl[ix], f_leg[ix], f_act[ix], f_lp[ix], mb_lp_cur, f_adv[ix], f_tgt_v[ix],
                        f_keep[ix], f_opp[ix], f_pid[ix], f_pfl[ix], ref_lp,
                        f_ko[ix], f_kom[ix], f_kp[ix], f_kpm[ix], f_km[ix], f_kok[ix],
                        amp, use_spo, args.clip, args.kl_behavior, magnet,
                        0.0 if warm else 1.0, args.value_weight, args.value_all,
                        args.oppact_weight, args.katago_weight, args.belief_weight, ref_kl_w,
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
                gn = torch.nn.utils.clip_grad_norm_(m_params, args.grad_clip, foreach=True if fused else None)
                bad = ~torch.isfinite(gn) | ~torch.isfinite(step_loss)
                if fused:
                    found_inf.copy_(bad.float())
                    opt.step()
                elif not bool(bad):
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
                if not warm and args.kl_early_stop > 0 and s + 1 < n_steps:
                    if float(st_kl) > args.kl_early_stop * args.target_kl:
                        early_stopped = True
                        break

            # Measure post-policy KL for adaptive lr_mult BEFORE any PPG aux pass
            with torch.no_grad():
                ns = min(bs, used)
                si = perm[:ns]
                lg_a, _ = ref_fn(model, f_ids[si], f_fl[si].float(), f_leg[si], amp)
                leg_s = f_leg[si] > 0
                lp_a = torch.log_softmax(lg_a.float().masked_fill(~leg_s, NEG), -1)
                p_a = lp_a.exp().masked_fill(~leg_s, 0.0)
                ref_s = lp_cur[:ns].float() if lp_cur is not None else f_lp[si].float()
                kl_iter = float(((p_a * (lp_a - ref_s)).masked_fill(~leg_s, 0.0).sum(-1) * (~f_frc[si]).float()).sum()
                                / (~f_frc[si]).float().sum().clamp_min(1.0))

            # Fast standalone PrivCritic passes on detached CLS features (~0.05s, zero trunk leakage)
            crit_ce = 0.0
            if priv_critic is not None:
                crit_ce = train_priv_critic_epochs(
                    priv_critic, critic_opt, b["feat"][v], f_pid, f_pfl, f_opp, f_tgt_c,
                    cfg.n_oppact, epochs=args.critic_epochs, batch_size=min(4096, n_dec),
                    act_dropout=args.critic_act_dropout, grad_clip=1.0, gen=critic_gen,
                )
                state["critic_iters"] += 1

            # Optional PPG-style full-trunk auxiliary pass every --aux-every iters (anchored by policy-cloning KL)
            aux_note = ""
            if not warm and args.aux_every > 0 and it % args.aux_every == 0:
                model.eval()
                lp_post = torch.empty((used, f_lp.shape[-1]), dtype=torch.float16, device=device)
                with torch.no_grad():
                    for m_idx in range(n_micro_used):
                        sl = slice(m_idx * bs, (m_idx + 1) * bs)
                        ix = perm[sl]
                        lg_p, _ = ref_fn(model, f_ids[ix], f_fl[ix].float(), f_leg[ix], amp)
                        lp_post[sl] = torch.log_softmax(lg_p.float().masked_fill(f_leg[ix] == 0, NEG), -1).clamp_min(NEG).half()
                saved_ts = model.value_trunk_scale
                try:
                    model.value_trunk_scale = 1.0
                    set_optimizer_lr(opt, lr * 0.5)
                    model.train()
                    aux_v, aux_c, aux_n = 0.0, 0.0, 0
                    for s in range(n_steps):
                        opt.zero_grad(set_to_none=True)
                        parts = min(args.accum, n_micro - s * args.accum)
                        if parts <= 0:
                            break
                        sv = sc = zero
                        sloss = zero
                        for j in range(parts):
                            m_idx = s * args.accum + j
                            sl = slice(m_idx * bs, (m_idx + 1) * bs)
                            ix = perm[sl]
                            al, av, ac = aux_fn(
                                model, f_ids[ix], f_fl[ix], f_leg[ix], f_frc[ix], lp_post[sl], f_tgt_v[ix], f_opp[ix],
                                f_pid[ix], f_pfl[ix], f_ko[ix], f_kom[ix], f_kp[ix], f_kpm[ix], f_km[ix], f_kok[ix],
                                amp, args.value_weight, args.oppact_weight, args.katago_weight, args.belief_weight, args.aux_clone_kl,
                            )
                            (al / parts).backward()
                            sloss = sloss + al.detach() / parts
                            sv = sv + av / parts
                            sc = sc + ac / parts
                        gn = torch.nn.utils.clip_grad_norm_(m_params, args.grad_clip, foreach=True if fused else None)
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
                elif kl_ctrl < 0.5 * args.target_kl:
                    state["lr_mult"] = min(args.lr_mult_max, state["lr_mult"] * 1.5)
                if args.target_entropy > 0:
                    ent_i = sums["ent"] / steps
                    if ent_i < 0.85 * args.target_entropy:
                        state["magnet_mult"] = min(20.0, state["magnet_mult"] * 1.15)
                    elif ent_i > 1.15 * args.target_entropy:
                        state["magnet_mult"] = max(0.05, state["magnet_mult"] / 1.15)

            if pool is not None and args.pool_every > 0 and it % args.pool_every == 0:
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
            luck_note = ""
            if luck_stats is not None:
                if "ratio" in luck_stats:
                    bz = f" z={luck_stats['bias_z']:.1f}" if "bias_z" in luck_stats else ""
                    luck_note = f" | luck r={luck_stats['ratio']:.3f}{'*' if luck_corr is not None else ''}{bz}"
                else:
                    luck_note = f" | luck warm({luck_stats['fitted']}/{args.luck_warmup})"
            mult_note = f"x{lr_mult_used:.2f}" if abs(state["lr_mult"] - lr_mult_used) < 1e-6 else f"x{lr_mult_used:.2f}->{state['lr_mult']:.2f}"
            log(out, f"iter {it} dec {n_dec:,} (kept {int(f_keep.sum()):,}, x{adv_scale:.3f}) games {games_it:,} ({gps:,.0f} g/s, {dps:,.0f} dec/s) | "
                     f"loss {sums['loss'] / steps:.4f} vce {sums['vce'] / steps:.4f}{crit_note} ent {sums['ent'] / steps:.3f} "
                     f"clip {sums['clip'] / steps:.3f} KL(s) {kl_step:.4f} KL(i) {kl_iter:.4f} | "
                     f"{ref_tag}({ref_kl_w:.3f}) {sums['ref_kl'] / steps:.4f} opp {sums['opp'] / steps:.4f} "
                     f"kt {sums['kt'] / steps:.4f} bel {sums['bel'] / steps:.4f} | "
                     f"lr {lr:.2e} ({mult_note}) mag {magnet:.4f} steps {steps}{'!' if early_stopped else ''} | "
                     f"act {t_act:.1f}s tr {t_tr:.1f}s mem {mem:.1f}GiB{luck_note}{aux_note}{pool_note}")

            if args.save_every > 0 and it % args.save_every == 0:
                save_latest()
                torch.save({"cfg": asdict(cfg), "model": ema.state_dict()}, out / f"ema_{it}.pt")
                for d_, m_ in ema_extra.items():
                    torch.save({"cfg": asdict(cfg), "model": m_.state_dict()}, out / f"ema{d_:g}_{it}.pt")
            if args.eval_every > 0 and it % args.eval_every == 0:
                run_eval(it)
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
