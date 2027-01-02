"""v13 clean oak-style trainer (Stage 0 fast DAgger distill + Stage 1 clean Expected-SARSA PPO) for OakRby5Model (~19.4M).

Design:
  - Follows oak rby5's clean, un-choked RL loop:
      * 18-token OakRby5Model (d=512, L=6, H=8, ff=1024, 64d embeddings, 2-layer P2 MLPs, full v11/v12 Gen 1 physics,
        2D pair_bias, L6 3-class W/D/L value head, Q.K policy, non-dueling Expected SARSA q_move/q_switch)
      * Strictly gradient-budgeted Dual PP aux head (aux_trunk_scale=0.10, pp_w=0.08)
      * Strictly detached L6 belief head (0.00 trunk gradient interference)
      * Raw unnormalized GAE advantages A in [-2, +2] (zero adv_target_rms shrinkage)
      * Exact oak Expected SARSA Q targets (taken_action only, BCEWithLogits against q_exp[t+1] / terminal (r+1)/2)
      * Pre-transition oak q_spread row subsampling (default keep=0.50, floor=0.12, warmup=15, zero IPS weights),
        with optional unbiased Horvitz-Thompson (`ht`) or oak `|adv|` quantile (`abs`) modes
      * Clean 100% latest self-play by default (optional recent pool via --pool-frac), T=1.0, kl_coef=0.10,
        attack_switch magnet clamp(0.05 / i^0.3, 0.005, 0.10)
      * AdamW (wd=0, fused CUDA, oak power decay 0.003 / i^0.6, max_grad_norm=0.267, minibatch=12288) or Muon
      * Per-iteration EMA (0.98), TeamExp3 over 3-way Gen 1 OU teams, live g_trunk(p,v,q,pp,bel) audit every 50 iters,
        and paired evals (T=1.0 & T=0.0) every 200 iters.

Usage:
    # Stage 0: 50-iter half-hearted distill from base (soup_second_half.pt)
    python selfplay/py/train_v13_oak.py OUT_DIR/distill --mode distill --teacher selfplay/models/soup_second_half.pt

    # Stage 1: clean oak RL (from distill best.pt, --init PATH, or scratch)
    python selfplay/py/train_v13_oak.py OUT_DIR/rl --mode rl --init OUT_DIR/distill/best.pt
"""
from __future__ import annotations

import argparse
import faulthandler
import itertools
import json
import math
import os
import re
import signal
import sys
import time
import tomllib
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evaluate as evalmod  # noqa: E402
from cpus import available_cpus  # noqa: E402
from distill_v65 import _load_distill_teacher, parse_team_mix  # noqa: E402
from loxias_model import belief_loss_from_logits, belief_targets  # noqa: E402
from luck_martingale import (  # noqa: E402
    LUCK_M_DIM,
    MartingaleLuckCorrector,
    PrivilegedCriticCorrector,
    extract_luck_ctx,
    pov_step_luck,
)
from model import trim_events  # noqa: E402
from vine_rollout import run_vine_sweep  # noqa: E402
from muon import MuonAdamW, set_optimizer_lr, split_muon_param_groups  # noqa: E402
from oak_rby5_model import (  # noqa: E402
    NEG_LOGIT,
    OakRby5Config,
    OakRby5Model,
    _safe_policy_probs,
    count_parameters,
    magnet_safe_logp,
    param_breakdown,
)
from oak_jepa import compute_jepa_multistep_loss, compute_stochastic_jepa_loss  # noqa: E402
from oak_tiny_models import OakTinyConfig, build_oak_tiny_model  # noqa: E402


def build_v13_model(cfg):
    """Instantiate OakRby5Model, OakNanoModel, or OakPerceiverModel from config."""
    arch = getattr(cfg, "arch", "oak_rby5")
    if arch in ("oak_nano", "oak_perceiver"):
        return build_oak_tiny_model(cfg)
    return OakRby5Model(cfg)
from train_selfplay import GpuMonitor, log, make_envs  # noqa: E402
from train_v65 import _LaneWorker  # noqa: E402
from train_v9 import TeamExp3, ht_subsample, q_spread_subsample  # noqa: E402


# --------------------------------------------------------------------------- #
# Schedules (Exact oak power decay + optional warmup / WSD)
# --------------------------------------------------------------------------- #

def power_schedule(coef: float, step: float, decay: float, ceil: float, floor: float) -> float:
    return max(floor, min(ceil, coef * ((max(step, 0.0) + 1.0) ** (-decay))))


def update_adaptive_lr(
    lr: float,
    kl: float,
    *,
    desired_kl: float = 0.005,
    factor: float = 1.5,
    high_mult: float = 2.0,
    low_mult: float = 0.5,
    lr_floor: float = 1e-5,
    lr_ceil: float = 2e-4,
) -> float:
    """Standard rsl_rl / rl_games KL-adaptive PPO learning rate rule (Makoviychuk et al. 2021; Rudin et al. 2022)."""
    if desired_kl <= 0.0 or not math.isfinite(kl):
        return max(lr_floor, min(lr_ceil, float(lr)))
    if kl > desired_kl * high_mult:
        return max(lr_floor, float(lr) / factor)
    if kl < desired_kl * low_mult:
        return min(lr_ceil, float(lr) * factor)
    return max(lr_floor, min(lr_ceil, float(lr)))


def step_adaptive_lr(
    lr: float,
    kl: float,
    low_streak: int,
    high_streak: int,
    *,
    desired_kl: float = 0.005,
    factor: float = 1.5,
    high_mult: float = 2.0,
    low_mult: float = 0.5,
    up_patience: int = 5,
    down_patience: int = 2,
    emerg_mult: float = 1.5,
    lr_floor: float = 1e-5,
    lr_ceil: float = 2e-4,
) -> tuple[float, int, int]:
    """Hysteresis-stabilized KL-adaptive LR update.

    Requires `up_patience` consecutive low-KL iterations to raise LR and
    `down_patience` consecutive high-KL iterations to lower LR, with an
    immediate safety-valve drop if `kl > desired_kl * high_mult * emerg_mult`.
    """
    lr_c = max(lr_floor, min(lr_ceil, float(lr)))
    if desired_kl <= 0.0 or not math.isfinite(kl):
        return lr_c, 0, 0
    up_p = max(1, int(up_patience))
    dn_p = max(1, int(down_patience))
    hi_thr = desired_kl * high_mult
    lo_thr = desired_kl * low_mult
    emerg_thr = hi_thr * max(1.0, float(emerg_mult))

    if kl > emerg_thr:
        return max(lr_floor, lr_c / factor), 0, 0
    if kl > hi_thr:
        high_streak += 1
        if high_streak >= dn_p:
            return max(lr_floor, lr_c / factor), 0, 0
        return lr_c, 0, high_streak
    if kl < lo_thr:
        low_streak += 1
        if low_streak >= up_p:
            return min(lr_ceil, lr_c * factor), 0, 0
        return lr_c, low_streak, 0
    return lr_c, 0, 0


def effective_desired_kl(
    iteration: int,
    desired_kl: float,
    desired_kl_end: float,
    cooldown_from: int,
    cooldown_iters: int,
) -> float:
    """Geometric KL-target annealing during adaptive KL cooldown (`desired_kl -> desired_kl_end`)."""
    if desired_kl_end > 0.0 and cooldown_from > 0 and iteration >= cooldown_from:
        prog = min(1.0, max(0.0, (iteration - cooldown_from) / max(cooldown_iters - 1, 1)))
        return float(desired_kl) * ((float(desired_kl_end) / max(float(desired_kl), 1e-9)) ** prog)
    return float(desired_kl)


def lr_and_magnet_v13(
    seen: float,
    iteration: int,
    *,
    schedule: str = "oak",
    start_step: float = 1.0,
    schedule_decisions: float = 5e6,
    lr_coef: float = 0.003,
    lr_decay: float = 0.6,
    lr_ceil: float = 3e-4,
    lr_floor: float = 5e-6,
    lr_warmup_iters: int = 0,
    adaptive_lr: float | None = None,
    desired_kl_end: float = 0.0,
    magnet_coef: float = 0.05,
    magnet_decay: float = 0.3,
    magnet_ceil: float = 0.10,
    magnet_floor: float = 0.005,
    magnet_fixed: float = -1.0,
    cooldown_from: int = 0,
    cooldown_iters: int = 400,
) -> tuple[float, float, float, bool]:
    """Return (lr, magnet, step, in_cooldown)."""
    step = float(start_step) + float(seen) / max(float(schedule_decisions), 1.0)
    if magnet_fixed >= 0.0:
        magnet = float(magnet_fixed)
    else:
        magnet = power_schedule(magnet_coef, step, magnet_decay, magnet_ceil, magnet_floor)

    in_cooldown = cooldown_from > 0 and iteration >= cooldown_from
    if schedule == "eval_plateau":
        base_lr = float(adaptive_lr) if (adaptive_lr is not None and adaptive_lr > 0.0) else float(lr_ceil)
        lr = max(lr_floor, min(lr_ceil, base_lr))
        # Gentle tail cap over the final 10% of cooldown so SWA averages cleanly settled weights
        if in_cooldown and cooldown_iters > 0:
            prog = min(1.0, max(0.0, (iteration - cooldown_from + 1) / max(cooldown_iters, 1)))
            if prog >= 0.90:
                tail = (prog - 0.90) / 0.10
                lr_cap = lr_floor + (lr - lr_floor) * max(0.0, 1.0 - tail)
                lr = min(lr, lr_cap)
    elif schedule == "adaptive":
        base_lr = float(adaptive_lr) if (adaptive_lr is not None and adaptive_lr > 0.0) else float(lr_ceil)
        if in_cooldown and desired_kl_end <= 0.0:
            prog = min(1.0, max(0.0, (iteration - cooldown_from + 1) / max(cooldown_iters, 1)))
            lr = lr_floor + (base_lr - lr_floor) * max(0.0, 1.0 - math.sqrt(prog))
        else:
            lr = max(lr_floor, min(lr_ceil, base_lr))
    elif schedule == "wsd":
        if in_cooldown:
            prog = min(1.0, max(0.0, (iteration - cooldown_from + 1) / max(cooldown_iters, 1)))
            lr = lr_floor + (lr_ceil - lr_floor) * max(0.0, 1.0 - math.sqrt(prog))
        else:
            lr = lr_ceil
    else:
        lr = power_schedule(lr_coef, step, lr_decay, lr_ceil, lr_floor)
        if in_cooldown:
            prog = min(1.0, max(0.0, (iteration - cooldown_from + 1) / max(cooldown_iters, 1)))
            lr = lr_floor + (lr - lr_floor) * max(0.0, 1.0 - math.sqrt(prog))

    if lr_warmup_iters > 0 and iteration <= lr_warmup_iters and not in_cooldown:
        lr *= 0.1 + 0.9 * (iteration / lr_warmup_iters)
    return lr, magnet, step, in_cooldown


# --------------------------------------------------------------------------- #
# Targets: GAE + TD(lambda) + Expected SARSA Q + Dual PP
# --------------------------------------------------------------------------- #

@torch.no_grad()
def compute_gae_and_returns(
    b: dict,
    boot: dict,
    *,
    lam_adv: float = 0.5,
    lam_val: float = 0.6,
    gamma: float = 0.9998,
    timeout_loss: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Raw unnormalized GAE advantages [T, R] in [-2, +2] and TD(lambda) W/D/L targets [T, R, 3] (win, loss, draw)."""
    T, R = b["valid"].shape
    dev = b["valid"].device
    probs = b["probs"].float()
    v = probs[..., 0] - probs[..., 1]

    rows_ar = torch.arange(R, device=dev)
    player_is_p1 = (rows_ar & 1) == 0
    game = rows_ar // 2
    opp = rows_ar ^ 1

    ended_all = b["ended"][:, game]
    o_all = b["outcome"][:, game]
    mine_all = torch.where(player_is_p1[None, :], o_all, -o_all)
    if timeout_loss:
        own_hp_alive = (b["floats"][..., 0:60:10] > 1e-4).sum(dim=-1)
        stall_draw = ended_all & (o_all == 0) & (own_hp_alive > 1)
        mine_all = torch.where(stall_draw, torch.full_like(mine_all, -1), mine_all)
    mine_f_all = mine_all.float()
    onehot_all = torch.stack([(mine_all == 1), (mine_all == -1), (mine_all == 0)], dim=-1).float()

    has = boot["valid"] & (~boot["first"])
    bp = boot["probs"].float()
    opp_has = boot["valid"][opp] & (~boot["first"][opp])
    use_opp = (~has) & opp_has
    bp_eff = torch.where(use_opp[:, None], bp[opp][:, [1, 0, 2]], bp)
    has_eff = has | use_opp

    next_v = torch.where(has_eff, bp_eff[:, 0] - bp_eff[:, 1], torch.full((R,), float("nan"), device=dev))
    next_p = torch.where(has_eff[:, None], bp_eff, torch.full((R, 3), float("nan"), device=dev))
    next_g = next_p.clone()
    zero_r = torch.zeros(R, device=dev)
    next_a = zero_r
    g_f = float(gamma)
    half_wdl = torch.tensor([0.5, 0.5, 0.0], dtype=torch.float32, device=dev)

    adv = torch.zeros(T, R, dtype=torch.float32, device=dev)
    tgt = torch.zeros(T, R, 3, dtype=torch.float32, device=dev)

    for t in range(T - 1, -1, -1):
        ended = ended_all[t]
        ended_2d = ended[:, None]
        onehot = onehot_all[t]
        next_v = torch.where(ended, mine_f_all[t], next_v)
        next_p = torch.where(ended_2d, onehot, next_p)
        next_g = torch.where(ended_2d, onehot, next_g)
        next_a = torch.where(ended, zero_r, next_a)

        valid = b["valid"][t]
        vt = v[t]
        pt = probs[t]

        nv = torch.where(torch.isnan(next_v), vt, next_v)
        step_g = torch.where(ended, torch.ones_like(vt), torch.full_like(vt, g_f))
        a_t = (step_g * nv - vt) + (step_g * lam_adv) * next_a

        np_ = torch.where(torch.isnan(next_p), pt, next_p)
        ng = torch.where(torch.isnan(next_g), pt, next_g)
        if g_f < 1.0:
            sg2 = step_g[:, None]
            np_ = sg2 * np_ + (1.0 - sg2) * half_wdl
            ng = sg2 * ng + (1.0 - sg2) * half_wdl
        g_t = (1.0 - lam_val) * np_ + lam_val * ng

        adv[t] = torch.where(valid, a_t, zero_r)
        tgt[t] = torch.where(valid[:, None], g_t, 0.0)

        next_v = torch.where(valid, vt, next_v)
        next_p = torch.where(valid[:, None], pt, next_p)
        next_g = torch.where(valid[:, None], g_t, next_g)
        next_a = torch.where(valid, a_t, next_a)

    return adv, tgt


@torch.no_grad()
def compute_sarsa_targets(
    b: dict,
    boot: dict,
    tgt_v: torch.Tensor | None = None,
    *,
    gamma: float = 0.9998,
    timeout_loss: bool = True,
    q_td_mix: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact oak Expected SARSA scalar targets [T, R] in [0, 1] and 1-step Q advantage [T, R] for diagnostics.

    Target at valid decision t:
      - terminal (`ended[t]`): 0.5 * (mine[t] + 1.0) in {0.0, 0.5, 1.0}
      - non-terminal: gamma * q_exp[t+1] + (1 - gamma) * 0.5 (bootstrapping from boot['q_exp'] at t=T-1)
    """
    T, R = b["valid"].shape
    dev = b["valid"].device
    q_exp = b["q_exp"].float()
    q_pick = b["q_pick"].float()

    rows_ar = torch.arange(R, device=dev)
    player_is_p1 = (rows_ar & 1) == 0
    game = rows_ar // 2
    opp = rows_ar ^ 1

    ended_all = b["ended"][:, game]
    o_all = b["outcome"][:, game]
    mine_all = torch.where(player_is_p1[None, :], o_all, -o_all)
    if timeout_loss:
        own_hp_alive = (b["floats"][..., 0:60:10] > 1e-4).sum(dim=-1)
        stall_draw = ended_all & (o_all == 0) & (own_hp_alive > 1)
        mine_all = torch.where(stall_draw, torch.full_like(mine_all, -1), mine_all)
    term_q_all = 0.5 * (mine_all.float() + 1.0)

    has = boot["valid"] & (~boot["first"])
    bq = boot["q_exp"].float()
    opp_has = boot["valid"][opp] & (~boot["first"][opp])
    use_opp = (~has) & opp_has
    bq_eff = torch.where(use_opp, 1.0 - bq[opp], bq)
    has_eff = has | use_opp

    next_q = torch.where(has_eff, bq_eff, torch.full((R,), float("nan"), device=dev))
    q_tgt = torch.zeros(T, R, dtype=torch.float32, device=dev)
    g_f = float(gamma)

    for t in range(T - 1, -1, -1):
        ended = ended_all[t]
        next_q = torch.where(ended, term_q_all[t], next_q)
        valid = b["valid"][t]
        qt = q_exp[t]
        nq = torch.where(torch.isnan(next_q), qt, next_q)
        if g_f < 1.0:
            nq = torch.where(ended, nq, g_f * nq + (1.0 - g_f) * 0.5)
        q_tgt[t] = torch.where(valid, nq.clamp(0.0, 1.0), 0.5)
        next_q = torch.where(valid, qt, next_q)

    if q_td_mix > 0.0 and tgt_v is not None:
        v_td_q = (0.5 * (tgt_v[..., 0] - tgt_v[..., 1] + 1.0)).clamp(0.0, 1.0)
        q_tgt = (1.0 - q_td_mix) * q_tgt + q_td_mix * v_td_q

    q_adv = 2.0 * (q_pick - q_exp)  # [-2, +2] scale matching V = P(win) - P(loss)
    return q_tgt, q_adv


@torch.no_grad()
def complete_game_returns_and_advantages(
    probs: torch.Tensor,
    start: torch.Tensor,
    length: torch.Tensor,
    reward: torch.Tensor,
    truncated: torch.Tensor | None = None,
    *,
    td_lambda: float = 0.6,
    gae_lambda: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact oak returns_and_advantages over COMPLETE finished trajectories (gamma=1, zero chunk truncation).

    probs: [N, 3] (win, loss, draw), start/length/reward/truncated: [G] contiguous trajectories.
    Returns (ret [N, 3], adv [N]) where adv is raw unnormalized P(win) - P(loss) GAE(gae_lambda).
    """
    G = int(length.numel())
    N = int(probs.shape[0])
    dev = probs.device
    if G == 0 or N == 0:
        return probs.new_zeros((N, 3), dtype=torch.float32), probs.new_zeros((N,), dtype=torch.float32)

    T = int(length.max().item())
    pos = torch.arange(N, device=dev, dtype=torch.long) - torch.repeat_interleave(start.long(), length.long())
    row = torch.repeat_interleave(torch.arange(G, device=dev, dtype=torch.long), length.long())

    V = torch.zeros(G, T + 1, 3, dtype=torch.float32, device=dev)
    V[row, pos] = probs.float()
    r = reward.long()
    term = torch.stack([(r == 1), (r == -1), (r == 0)], dim=-1).float()
    V[torch.arange(G, device=dev, dtype=torch.long), length.long()] = term
    if truncated is not None and bool(truncated.any()):
        g_t = torch.nonzero(truncated.bool(), as_tuple=False).squeeze(1)
        last_t = length.long()[g_t]
        V[g_t, last_t] = V[g_t, last_t - 1]

    valid = torch.zeros(G, T, dtype=torch.bool, device=dev)
    valid[row, pos] = True
    delta = (V[:, 1:] - V[:, :-1]) * valid.unsqueeze(-1)  # [G, T, 3]
    e = delta[..., 0] - delta[..., 1]                     # P(win) - P(loss)

    ret = torch.zeros(G, T, 3, dtype=torch.float32, device=dev)
    adv = torch.zeros(G, T, dtype=torch.float32, device=dev)
    acc = torch.zeros(G, 3, dtype=torch.float32, device=dev)
    sacc = torch.zeros(G, dtype=torch.float32, device=dev)
    zero_g = torch.zeros(G, dtype=torch.float32, device=dev)

    for t in range(T - 1, -1, -1):
        nxt = valid[:, t + 1].float() if t + 1 < T else zero_g
        acc = delta[:, t] + td_lambda * acc * nxt.unsqueeze(-1)
        sacc = e[:, t] + gae_lambda * sacc * nxt
        ret[:, t] = acc
        adv[:, t] = sacc

    ret = ret + V[:, :-1]
    return ret[row, pos], adv[row, pos]


@torch.no_grad()
def complete_game_sarsa_targets(
    q_exp: torch.Tensor,
    q_pick: torch.Tensor,
    start: torch.Tensor,
    length: torch.Tensor,
    reward: torch.Tensor,
    truncated: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact oak sarsa_targets_scalar over COMPLETE finished trajectories (gamma=1)."""
    if q_exp.numel() == 0:
        return q_exp.clone(), q_exp.clone()
    last = start.long() + length.long() - 1
    target = torch.empty_like(q_exp, dtype=torch.float32)
    if q_exp.numel() > 1:
        target[:-1] = q_exp[1:].float()
    end = 0.5 * (reward.float() + 1.0)
    if truncated is not None and bool(truncated.any()):
        end = torch.where(truncated.bool(), q_exp[last].float(), end)
    target[last] = end
    q_adv = 2.0 * (q_pick.float() - q_exp.float())
    return target, q_adv


@torch.no_grad()
def compute_pp_targets(b: dict) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute Dual PP aux targets (pp_usage [T, R, 4, 2], pp_margin [T, R, 3], pp_ok [T, R]) from rollout PP trajectories."""
    T, R = b["valid"].shape
    dev = b["valid"].device
    ids = b["ids"]
    fl = b["floats"].float()
    valid = b["valid"]
    first = b["first"]

    rows_ar = torch.arange(R, device=dev)
    game = rows_ar // 2
    ended_all = b["ended"][:, game]

    own_sp0 = ids[..., 0]             # active species id
    act_pp = fl[..., 6:10]            # active mon's 4 move PP fractions

    pp_usage_tgt = torch.zeros(T, R, 4, 2, dtype=torch.float32, device=dev)
    pp_margin_tgt = torch.zeros(T, R, 3, dtype=torch.float32, device=dev)
    pp_ok = torch.zeros(T, R, dtype=torch.bool, device=dev)

    fut_pp_min = act_pp[-1].clone()
    fut_sp = own_sp0[-1].clone()
    fut_zero_any = torch.zeros(R, dtype=torch.float32, device=dev)
    fut_low_any = torch.zeros(R, dtype=torch.float32, device=dev)
    fut_min_all = torch.ones(R, dtype=torch.float32, device=dev)
    has_fut = torch.zeros(R, dtype=torch.bool, device=dev)

    for t in range(T - 1, -1, -1):
        ended = ended_all[t]
        same_mon = (~ended) & has_fut & (own_sp0[t] == fut_sp) & (own_sp0[t] > 0)
        cur_pp = act_pp[t]
        cur_pres = ids[t, :, 12:16] > 0
        min_pp_here = torch.where(same_mon[:, None], torch.minimum(cur_pp, fut_pp_min), cur_pp)
        pp_drop = (cur_pp - min_pp_here).clamp(0.0, 1.0) * cur_pres.float()
        hits_zero = ((min_pp_here <= 1e-4) & cur_pres).float()
        pp_usage_tgt[t] = torch.stack([pp_drop, hits_zero], dim=-1)

        cur_min_all = torch.where(cur_pres, cur_pp, torch.ones_like(cur_pp)).amin(dim=-1)
        cur_zero_any = ((cur_pp <= 1e-4) & cur_pres).any(dim=-1).float()
        cur_low_any = ((cur_pp <= 0.25) & cur_pres).any(dim=-1).float()
        f_min = torch.where(ended | (~has_fut), cur_min_all, torch.minimum(cur_min_all, fut_min_all))
        f_zero = torch.where(ended | (~has_fut), cur_zero_any, torch.maximum(cur_zero_any, fut_zero_any))
        f_low = torch.where(ended | (~has_fut), cur_low_any, torch.maximum(cur_low_any, fut_low_any))
        pp_margin_tgt[t] = torch.stack([f_min, f_zero, f_low], dim=-1)
        pp_ok[t] = valid[t] & (ended | has_fut)

        v_t = valid[t]
        fut_pp_min = torch.where(v_t[:, None], torch.where(first[t][:, None], cur_pp, min_pp_here), fut_pp_min)
        fut_sp = torch.where(v_t, own_sp0[t], fut_sp)
        fut_min_all = torch.where(v_t, torch.where(first[t], torch.ones_like(f_min), f_min), fut_min_all)
        fut_zero_any = torch.where(v_t, torch.where(first[t], torch.zeros_like(f_zero), f_zero), fut_zero_any)
        fut_low_any = torch.where(v_t, torch.where(first[t], torch.zeros_like(f_low), f_low), fut_low_any)
        has_fut = torch.where(v_t, torch.where(first[t], torch.zeros_like(has_fut), torch.ones_like(has_fut)), has_fut)

    return pp_usage_tgt, pp_margin_tgt, pp_ok


def pp_loss_from_aux(
    aux: dict[str, torch.Tensor],
    pp_usage_tgt: torch.Tensor,
    pp_margin_tgt: torch.Tensor,
    pp_ok: torch.Tensor,
    row_w: torch.Tensor | None = None,
) -> torch.Tensor:
    ok_f = pp_ok.float()
    if row_w is not None:
        ok_f = ok_f * row_w.float()
    denom = ok_f.sum().clamp_min(1.0)
    pu = aux["pp_usage"]
    pu_l1 = F.smooth_l1_loss(torch.sigmoid(pu[..., 0]), pp_usage_tgt[..., 0].float(), reduction="none").mean(-1)
    pu_bce = F.binary_cross_entropy_with_logits(pu[..., 1], pp_usage_tgt[..., 1].float(), reduction="none").mean(-1)
    pm = aux["pp_margin"]
    pm_l1 = F.smooth_l1_loss(torch.sigmoid(pm[:, 0]), pp_margin_tgt[:, 0].float(), reduction="none")
    pm_bce = F.binary_cross_entropy_with_logits(pm[:, 1:3], pp_margin_tgt[:, 1:3].float(), reduction="none").mean(-1)
    return ((pu_l1 + pu_bce + pm_l1 + pm_bce) * ok_f).sum() / denom


# --------------------------------------------------------------------------- #
# Compiled Acting & Learner Steps
# --------------------------------------------------------------------------- #

def _act_v13_full(model: OakRby5Model, ids: torch.Tensor, floats: torch.Tensor, legal: torch.Tensor, amp: bool):
    with torch.autocast(ids.device.type, dtype=torch.bfloat16, enabled=amp):
        return model(ids, floats.bfloat16() if amp else floats, legal, with_q=model.cfg.q_head, hard_mask=False)


def _act_v13_full_rec(
    model: OakRby5Model,
    ids: torch.Tensor,
    floats: torch.Tensor,
    legal: torch.Tensor,
    h_in: torch.Tensor,
    amp: bool,
):
    with torch.autocast(ids.device.type, dtype=torch.bfloat16, enabled=amp):
        return model(
            ids, floats.bfloat16() if amp else floats, legal,
            with_q=model.cfg.q_head, hard_mask=False, h_in=h_in, seq_len=1, return_h=True,
        )


def _act_v13_pol(model: OakRby5Model, ids: torch.Tensor, floats: torch.Tensor, legal: torch.Tensor, amp: bool):
    with torch.autocast(ids.device.type, dtype=torch.bfloat16, enabled=amp):
        return model(ids, floats.bfloat16() if amp else floats, legal, policy_only=True, hard_mask=False)[0]


def _act_v13_pol_rec(
    model: OakRby5Model,
    ids: torch.Tensor,
    floats: torch.Tensor,
    legal: torch.Tensor,
    h_in: torch.Tensor,
    amp: bool,
):
    with torch.autocast(ids.device.type, dtype=torch.bfloat16, enabled=amp):
        return model(
            ids, floats.bfloat16() if amp else floats, legal,
            policy_only=True, hard_mask=False, h_in=h_in, seq_len=1, return_h=True,
        )


def _ref_pol_slp_bptt(
    model: OakRby5Model,
    ids: torch.Tensor,
    floats: torch.Tensor,
    legal_u8: torch.Tensor,
    h_in: torch.Tensor,
    seq_len: int,
    amp: bool,
) -> torch.Tensor:
    with torch.autocast(ids.device.type, dtype=torch.bfloat16, enabled=amp):
        lg, _ = model(
            ids, floats.bfloat16() if amp else floats.float(), legal_u8,
            policy_only=True, h_in=h_in, seq_len=seq_len, hard_mask=False,
        )
    _, slp, _ = _safe_policy_probs(lg, legal_u8 > 0)
    return slp.half()


def _ref_pol_slp_flat(
    model: OakRby5Model,
    ids: torch.Tensor,
    floats: torch.Tensor,
    legal_u8: torch.Tensor,
    amp: bool,
) -> torch.Tensor:
    with torch.autocast(ids.device.type, dtype=torch.bfloat16, enabled=amp):
        lg, _ = model(
            ids, floats.bfloat16() if amp else floats.float(), legal_u8,
            policy_only=True, hard_mask=False,
        )
    _, slp, _ = _safe_policy_probs(lg, legal_u8 > 0)
    return slp.half()


def _distill_teacher_stateless(teacher, ids, floats, legal, amp: bool):
    with torch.autocast(ids.device.type, dtype=torch.bfloat16, enabled=amp):
        return teacher(ids, floats.bfloat16() if amp else floats, legal)


def flat_rl_step_v13(
    model: OakRby5Model,
    ids: torch.Tensor,
    floats: torch.Tensor,
    legal_u8: torch.Tensor,
    action: torch.Tensor,
    old_safe_logp: torch.Tensor,
    adv: torch.Tensor,
    tgt_v: torch.Tensor,
    q_tgt: torch.Tensor,
    row_w: torch.Tensor,
    pp_usage_tgt: torch.Tensor | None,
    pp_margin_tgt: torch.Tensor | None,
    pp_ok: torch.Tensor | None,
    priv_ids: torch.Tensor | None,
    priv_floats: torch.Tensor | None,
    *,
    amp: bool,
    clip: float,
    policy_coef: float,
    vf_coef: float,
    kl_coef: float,
    magnet_t: torch.Tensor,
    q_coef: float,
    pp_w: float,
    bel_w: float,
    magnet_kind: str = "attack_switch",
    dual_clip: float = 0.0,
    rnad_eta: float = 0.0,
    ref_safe_logp: torch.Tensor | None = None,
    val_row_w: torch.Tensor | None = None,
    pol_w_mean: torch.Tensor | None = None,
    val_w_mean: torch.Tensor | None = None,
    val_rank_w: float = 0.0,
    val_brier: bool = False,
    h_in: torch.Tensor | None = None,
    seq_len: int = 1,
    jepa_w: float = 0.0,
    jepa_val_equiv_w: float = 0.50,
    jepa_var_w: float = 0.05,
    jepa_trunk_scale: float = 0.15,
    jepa_pol_w: float = 0.0,
    jepa_delta: bool = False,
    jepa_ema_proj: torch.Tensor | None = None,
    jepa_ema_act: torch.Tensor | None = None,
    jepa_ema_delta: torch.Tensor | None = None,
    jepa_ema_opp_act: torch.Tensor | None = None,
    jepa_tgt_v: torch.Tensor | None = None,
    jepa_valid: torch.Tensor | None = None,
):
    """Single compiled oak-style PPO + Dual-Clip + R-NaD ref KL + Expected SARSA + capped Dual PP + detached belief + optional JEPA step."""
    legal = legal_u8 > 0
    use_q = model.cfg.q_head and q_coef > 0.0
    use_jepa = (
        jepa_w > 0.0
        and getattr(model, "jepa_head", None) is not None
        and jepa_ema_proj is not None
        and jepa_tgt_v is not None
        and jepa_valid is not None
    )
    use_aux = (
        use_jepa
        or (jepa_pol_w > 0.0 and getattr(model, "jepa_head", None) is not None)
        or (model.cfg.pp_aux and pp_w > 0.0 and pp_usage_tgt is not None)
        or (model.cfg.belief_head and bel_w > 0.0 and priv_ids is not None)
    )
    with torch.autocast(ids.device.type, dtype=torch.bfloat16, enabled=amp):
        out = model(
            ids,
            floats.bfloat16() if amp else floats.float(),
            legal_u8,
            with_q=use_q,
            taken_action=action if use_q else None,
            return_aux=use_aux,
            hard_mask=False,
            h_in=h_in,
            seq_len=seq_len,
        )
    if use_aux:
        logits, val_logits, q_taken, aux = out
    elif use_q:
        logits, val_logits, q_taken = out
        aux = {}
    else:
        logits, val_logits = out
        q_taken, aux = None, {}

    _, safe_logp, p = _safe_policy_probs(logits, legal)
    w = row_w.float()
    if pol_w_mean is not None:
        wn = (w / pol_w_mean.float().clamp_min(1e-6)) * (pol_w_mean.float() > 1e-6).float()
    else:
        has_pol = (w.sum() > 1e-6).float()
        wn = (w / w.mean().clamp_min(1e-6)) * has_pol
    if val_row_w is not None:
        wv = val_row_w.float()
        if val_w_mean is not None:
            wn_v = (wv / val_w_mean.float().clamp_min(1e-6)) * (val_w_mean.float() > 1e-6).float()
        else:
            wn_v = (wv / wv.mean().clamp_min(1e-6)) * (wv.sum() > 1e-6).float()
    else:
        wn_v = wn

    a_col = action.long().unsqueeze(1)
    logp_a = safe_logp.gather(1, a_col).squeeze(1)
    old_a = old_safe_logp.float().gather(1, a_col).squeeze(1)
    ratio = torch.exp((logp_a - old_a).clamp(-10.0, 10.0))
    clipped = torch.clamp(ratio, 1.0 - clip, 1.0 + clip)
    A = adv.float()
    surr = torch.min(A * ratio, A * clipped)
    if dual_clip > 1.0:
        # OpenAI Five / Ye et al. Dual-Clip PPO: caps unbounded negative-advantage spikes when ratio >> 1
        surr = torch.where(A < 0.0, torch.maximum(surr, dual_clip * A), surr)
    policy_loss = -(surr * wn).mean()

    kl_data = ((p * (safe_logp - old_safe_logp.float())).sum(-1) * wn).mean()
    kl_mag = ((p * (safe_logp - magnet_safe_logp(legal, magnet_kind))).sum(-1) * wn).mean()
    if val_brier:
        # Unclipped Brier/MSE on expected score (exact zero bias even when luck-adjusted targets leave [0, 1])
        # + light draw BCE to keep the 3-class [W, L, D] simplex calibrated.
        v_pr_b = torch.softmax(val_logits.float(), dim=-1)
        p_sc_b = v_pr_b[:, 0] + 0.5 * v_pr_b[:, 2]
        y_sc_b = tgt_v.float()[:, 0] + 0.5 * tgt_v.float()[:, 2]
        y_dr_b = tgt_v.float()[:, 2].clamp(0.0, 1.0)
        brier_l = (((p_sc_b - y_sc_b) ** 2) * wn_v).mean()
        draw_l = (F.binary_cross_entropy(v_pr_b[:, 2].clamp(1e-6, 1.0 - 1e-6), y_dr_b, reduction="none") * wn_v).mean()
        value_loss = brier_l + 0.05 * draw_l
    else:
        value_loss = (-(tgt_v.float() * F.log_softmax(val_logits.float(), dim=-1)).sum(-1) * wn_v).mean()

    val_rank_loss = torch.zeros((), device=ids.device)
    if val_rank_w > 0.0:
        v_pr = torch.softmax(val_logits.float(), dim=-1)
        p_win = v_pr[:, 0] + 0.5 * v_pr[:, 2]
        y_win = tgt_v.float()[:, 0] + 0.5 * tgt_v.float()[:, 2]
        valid_v = (val_row_w.float() > 0.0) if val_row_w is not None else (row_w.float() > 0.0)
        # Pair adjacent states sorted strictly by p_win.detach() (zero label leakage; focuses on near-tied states!)
        sort_key = torch.where(valid_v, p_win.detach(), torch.full_like(p_win, 2.0))
        order = torch.argsort(sort_key)
        n_pairs = order.numel() // 2
        idx_a = order[0 : 2 * n_pairs : 2]
        idx_b = order[1 : 2 * n_pairs : 2]
        pair_ok = (valid_v[idx_a] & valid_v[idx_b]).float()
        dp = p_win[idx_a] - p_win[idx_b]
        dy = y_win[idx_a] - y_win[idx_b]
        val_rank_loss = (((dp - dy) ** 2) * pair_ok).sum() / pair_ok.sum().clamp_min(1.0)

    loss = policy_coef * policy_loss + vf_coef * value_loss + val_rank_w * val_rank_loss + kl_coef * kl_data + magnet_t * kl_mag

    kl_ref = torch.zeros((), device=ids.device)
    if rnad_eta > 0.0 and ref_safe_logp is not None:
        kl_ref = ((p * (safe_logp - ref_safe_logp.float())).sum(-1) * wn).mean()
        loss = loss + rnad_eta * kl_ref

    q_loss = torch.zeros((), device=ids.device)
    if use_q and q_taken is not None:
        q_loss = (F.binary_cross_entropy_with_logits(q_taken.float(), q_tgt.float(), reduction="none") * wn_v).mean()
        loss = loss + q_coef * q_loss

    pp_loss = torch.zeros((), device=ids.device)
    if model.cfg.pp_aux and pp_w > 0.0 and pp_usage_tgt is not None and "pp_usage" in aux:
        pp_loss = pp_loss_from_aux(aux, pp_usage_tgt, pp_margin_tgt, pp_ok, row_w=wn)
        loss = loss + pp_w * pp_loss

    bel_loss = torch.zeros((), device=ids.device)
    if model.cfg.belief_head and bel_w > 0.0 and priv_ids is not None and priv_floats is not None and "belief_species" in aux:
        bel_sp, bel_mv, bel_slot = belief_targets(ids, priv_ids, priv_floats, model.cfg.n_species, model.cfg.n_moves)
        bel_loss = belief_loss_from_logits(aux["belief_species"], aux["belief_moves"], bel_sp, bel_mv, bel_slot, row_w=wn_v)
        loss = loss + bel_w * bel_loss

    jepa_loss = torch.zeros((), device=ids.device)
    jepa_cos = torch.zeros((), device=ids.device)
    jepa_veq = torch.zeros((), device=ids.device)
    jepa_ppl = torch.zeros((), device=ids.device)
    if use_jepa and "cls" in aux and "act_tokens" in aux:
        b_idx = torch.arange(ids.shape[0], device=ids.device)
        u_taken = aux["act_tokens"][b_idx, action.long()]
        if getattr(model.jepa_head, "is_stochastic", False):
            jepa_loss, jm = compute_stochastic_jepa_loss(
                model.jepa_head,
                model.value_head,
                aux["cls"],
                u_taken,
                jepa_ema_proj,
                jepa_ema_delta,
                jepa_ema_act,
                jepa_ema_opp_act,
                jepa_tgt_v,
                jepa_valid,
                trunk_scale=jepa_trunk_scale,
                val_equiv_w=jepa_val_equiv_w,
            )
            jepa_ppl = jm["jepa_ppl"]
        else:
            jepa_loss, jm = compute_jepa_multistep_loss(
                model.jepa_head,
                model.value_head,
                aux["cls"],
                u_taken,
                jepa_ema_proj,
                jepa_ema_act,
                jepa_tgt_v,
                jepa_valid,
                trunk_scale=jepa_trunk_scale,
                val_equiv_w=jepa_val_equiv_w,
                var_floor_w=jepa_var_w,
                delta_mode=jepa_delta,
                ema_delta_raw=jepa_ema_delta,
            )
        jepa_cos = jm["jepa_cos"]
        jepa_veq = jm["jepa_veq"]
        loss = loss + jepa_w * jepa_loss

    if jepa_pol_w > 0.0 and getattr(model, "jepa_head", None) is not None and "cls" in aux and "act_tokens" in aux:
        # 1-ply JEPA lookahead policy-improvement KL pull (TD-MPC2 / MPO style; detached Q target)
        with torch.no_grad():
            if "jepa_v_all" in aux:
                v_all_j = aux["jepa_v_all"].detach().float()
            elif getattr(model.jepa_head, "is_stochastic", False):
                v_all_j = model.jepa_head.predict_expected_value_all(
                    aux["cls"].detach(), aux["act_tokens"].detach(), model.value_head,
                )
            else:
                z_all_j = model.jepa_head.predict_all_actions(aux["cls"].detach(), aux["act_tokens"].detach())
                v_all_j = model.value_head(z_all_j).float()
            pr_j = torch.softmax(v_all_j, dim=-1)
            q_j = pr_j[..., 0] + 0.5 * pr_j[..., 2]
            pi_j = torch.softmax((q_j / 0.05).masked_fill(~legal, NEG_LOGIT), dim=-1)
            pi_j = torch.where(legal, pi_j, torch.zeros_like(pi_j))
            pi_j = pi_j / pi_j.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        jepa_pol_kl = (-(pi_j * safe_logp).sum(dim=-1) * wn).mean()
        loss = loss + jepa_pol_w * jepa_pol_kl

    ent = -(p * safe_logp).sum(-1)
    n_leg = legal.sum(dim=-1).float().clamp(min=2.0)
    pmax = p.amax(dim=-1)
    metrics = {
        "loss": loss.detach(),
        "pol": policy_loss.detach(),
        "val": value_loss.detach(),
        "vrk": val_rank_loss.detach(),
        "q": q_loss.detach(),
        "pp": pp_loss.detach(),
        "bel": bel_loss.detach(),
        "jepa": jepa_loss.detach(),
        "jepa_cos": jepa_cos.detach(),
        "jepa_veq": jepa_veq.detach(),
        "jepa_ppl": jepa_ppl.detach(),
        "kl_data": kl_data.detach(),
        "kl_mag": kl_mag.detach(),
        "kl_ref": kl_ref.detach(),
        "H": (ent * wn).mean().detach(),
        "Hn": ((ent / torch.log(n_leg)) * wn).mean().detach(),
        "p99": ((pmax > 0.99).float() * wn).mean().detach(),
        "clip": (((ratio - 1.0).abs() > clip).float() * wn).mean().detach(),
    }
    return loss, metrics


def flat_distill_step_v13(
    model: OakRby5Model,
    ids: torch.Tensor,
    floats: torch.Tensor,
    legal_u8: torch.Tensor,
    t_safe_logp: torch.Tensor,
    t_probs: torch.Tensor,
    pp_usage_tgt: torch.Tensor | None,
    pp_margin_tgt: torch.Tensor | None,
    pp_ok: torch.Tensor | None,
    priv_ids: torch.Tensor | None,
    priv_floats: torch.Tensor | None,
    *,
    amp: bool,
    value_weight: float,
    pp_w: float,
    bel_w: float,
    t_soft_logp: torch.Tensor | None = None,
    soft_temp: float = 2.0,
    soft_kl_w: float = 0.0,
):
    """Single compiled Stage 0 distillation step (pol KL + optional T^2 soft KL + val CE + Dual PP + detached belief)."""
    legal = legal_u8 > 0
    use_aux = (model.cfg.pp_aux and pp_w > 0.0 and pp_usage_tgt is not None) or (
        model.cfg.belief_head and bel_w > 0.0 and priv_ids is not None
    )
    with torch.autocast(ids.device.type, dtype=torch.bfloat16, enabled=amp):
        out = model(
            ids,
            floats.bfloat16() if amp else floats.float(),
            legal_u8,
            with_q=False,
            return_aux=use_aux,
            hard_mask=False,
        )
    if use_aux:
        logits, val_logits, _, aux = out
    else:
        logits, val_logits = out
        aux = {}

    _, safe_logp, _ = _safe_policy_probs(logits, legal)
    t_slp = t_safe_logp.float()
    t_p = torch.where(legal, t_slp.exp(), torch.zeros_like(t_slp))
    pol_kl = (t_p * (t_slp - safe_logp)).sum(-1).mean()
    if soft_kl_w > 0.0 and t_soft_logp is not None and soft_temp > 0.0:
        _, s_slp, _ = _safe_policy_probs(logits / float(soft_temp), legal)
        ts_slp = t_soft_logp.float()
        ts_p = torch.where(legal, ts_slp.exp(), torch.zeros_like(ts_slp))
        pol_kl = pol_kl + float(soft_kl_w) * (float(soft_temp) ** 2) * (ts_p * (ts_slp - s_slp)).sum(-1).mean()
    val_ce = -(t_probs.float() * F.log_softmax(val_logits.float(), dim=-1)).sum(-1).mean()
    loss = pol_kl + value_weight * val_ce

    pp_loss = torch.zeros((), device=ids.device)
    if model.cfg.pp_aux and pp_w > 0.0 and pp_usage_tgt is not None and "pp_usage" in aux:
        pp_loss = pp_loss_from_aux(aux, pp_usage_tgt, pp_margin_tgt, pp_ok)
        loss = loss + pp_w * pp_loss

    bel_loss = torch.zeros((), device=ids.device)
    if model.cfg.belief_head and bel_w > 0.0 and priv_ids is not None and priv_floats is not None and "belief_species" in aux:
        bel_sp, bel_mv, bel_slot = belief_targets(ids, priv_ids, priv_floats, model.cfg.n_species, model.cfg.n_moves)
        bel_loss = belief_loss_from_logits(aux["belief_species"], aux["belief_moves"], bel_sp, bel_mv, bel_slot)
        loss = loss + bel_w * bel_loss

    t_ent = -(t_p * t_slp).sum(-1).mean()
    return loss, {
        "loss": loss.detach(),
        "pol_kl": pol_kl.detach(),
        "val_ce": val_ce.detach(),
        "pp": pp_loss.detach(),
        "bel": bel_loss.detach(),
        "tH": t_ent.detach(),
    }


# --------------------------------------------------------------------------- #
# Live Trunk Gradient Norm Split Diagnostic
# --------------------------------------------------------------------------- #

def measure_trunk_grad_split(
    model: OakRby5Model,
    ids: torch.Tensor,
    floats: torch.Tensor,
    legal_u8: torch.Tensor,
    action: torch.Tensor,
    old_safe_logp: torch.Tensor,
    adv: torch.Tensor,
    tgt_v: torch.Tensor,
    q_tgt: torch.Tensor,
    pp_usage_tgt: torch.Tensor | None,
    pp_margin_tgt: torch.Tensor | None,
    pp_ok: torch.Tensor | None,
    priv_ids: torch.Tensor | None,
    priv_floats: torch.Tensor | None,
    *,
    amp: bool,
    clip: float,
    kl_coef: float,
    magnet_t: torch.Tensor,
    q_coef: float,
    pp_w: float,
    bel_w: float,
    policy_coef: float = 1.0,
    vf_coef: float = 1.0,
    magnet_kind: str = "attack_switch",
    dual_clip: float = 0.0,
    rnad_eta: float = 0.0,
    ref_safe_logp: torch.Tensor | None = None,
    row_w: torch.Tensor | None = None,
    val_row_w: torch.Tensor | None = None,
    val_rank_w: float = 0.0,
    val_brier: bool = False,
    h_in: torch.Tensor | None = None,
    seq_len: int = 1,
    jepa_w: float = 0.0,
    jepa_val_equiv_w: float = 0.50,
    jepa_var_w: float = 0.05,
    jepa_trunk_scale: float = 0.15,
    jepa_delta: bool = False,
    jepa_ema_proj: torch.Tensor | None = None,
    jepa_ema_act: torch.Tensor | None = None,
    jepa_ema_delta: torch.Tensor | None = None,
    jepa_ema_opp_act: torch.Tensor | None = None,
    jepa_tgt_v: torch.Tensor | None = None,
    jepa_valid: torch.Tensor | None = None,
) -> dict[str, float]:
    """Compute exact L2 gradient norm pull into trunk (and optional hist_gru) from each head separately,
    plus relative pull shares and cosine similarity cos(g_policy, g_value)."""
    trunk_params = [p for p in model.blocks.parameters() if p.requires_grad]
    if hasattr(model, "enc_blocks") and model.enc_blocks is not None:
        trunk_params = [p for p in model.enc_blocks.parameters() if p.requires_grad] + trunk_params
    hist_params = (
        [p for m in (model.hist_in_proj, model.hist_gru, model.hist_norm, model.hist_out_proj) if m is not None for p in m.parameters() if p.requires_grad]
        if getattr(model, "hist_gru", None) is not None
        else []
    )
    legal = legal_u8 > 0
    use_q = model.cfg.q_head and q_coef > 0.0
    use_jepa = (
        jepa_w > 0.0
        and getattr(model, "jepa_head", None) is not None
        and jepa_ema_proj is not None
        and jepa_tgt_v is not None
        and jepa_valid is not None
    )
    use_aux = (
        use_jepa
        or (model.cfg.pp_aux and pp_w > 0.0 and pp_usage_tgt is not None)
        or (model.cfg.belief_head and bel_w > 0.0 and priv_ids is not None)
    )

    def _grads(loss_scalar: torch.Tensor, params: list[torch.nn.Parameter]) -> tuple[float, list[torch.Tensor | None]]:
        if not params or not loss_scalar.requires_grad:
            return 0.0, [None] * len(params)
        gs = list(torch.autograd.grad(loss_scalar, params, retain_graph=True, allow_unused=True))
        sq = sum(float(g.float().pow(2).sum().item()) for g in gs if g is not None)
        return math.sqrt(sq), gs

    was_train = model.training
    # cuDNN RNN backward requires training mode (OakRby5Model has no dropout/batchnorm so forward is identical)
    model.train()
    try:
        with torch.autocast(ids.device.type, dtype=torch.bfloat16, enabled=amp):
            out = model(
                ids, floats.bfloat16() if amp else floats.float(), legal_u8,
                with_q=use_q, taken_action=action if use_q else None, return_aux=use_aux, hard_mask=False,
                h_in=h_in, seq_len=seq_len,
            )
        if use_aux:
            logits, val_logits, q_taken, aux = out
        elif use_q:
            logits, val_logits, q_taken = out
            aux = {}
        else:
            logits, val_logits = out
            q_taken, aux = None, {}

        _, safe_logp, p = _safe_policy_probs(logits, legal)
        if row_w is not None:
            w = row_w.float()
            wn = (w / w.mean().clamp_min(1e-6)) * (w.sum() > 1e-6).float()
        else:
            wn = torch.ones(ids.shape[0], dtype=torch.float32, device=ids.device)
        if val_row_w is not None:
            wv = val_row_w.float()
            wn_v = (wv / wv.mean().clamp_min(1e-6)) * (wv.sum() > 1e-6).float()
        else:
            wn_v = wn

        a_col = action.long().unsqueeze(1)
        ratio = torch.exp((safe_logp.gather(1, a_col).squeeze(1) - old_safe_logp.float().gather(1, a_col).squeeze(1)).clamp(-10.0, 10.0))
        clipped = torch.clamp(ratio, 1.0 - clip, 1.0 + clip)
        A_f = adv.float()
        surr_g = torch.min(A_f * ratio, A_f * clipped)
        if dual_clip > 1.0:
            surr_g = torch.where(A_f < 0.0, torch.maximum(surr_g, dual_clip * A_f), surr_g)
        pol_core = -(surr_g * wn).mean()
        pol_l = (
            policy_coef * pol_core
            + kl_coef * ((p * (safe_logp - old_safe_logp.float())).sum(-1) * wn).mean()
            + magnet_t * ((p * (safe_logp - magnet_safe_logp(legal, magnet_kind))).sum(-1) * wn).mean()
        )
        if rnad_eta > 0.0 and ref_safe_logp is not None:
            pol_l = pol_l + rnad_eta * ((p * (safe_logp - ref_safe_logp.float())).sum(-1) * wn).mean()
        if val_brier:
            v_pr_b = torch.softmax(val_logits.float(), dim=-1)
            p_sc_b = v_pr_b[:, 0] + 0.5 * v_pr_b[:, 2]
            y_sc_b = tgt_v.float()[:, 0] + 0.5 * tgt_v.float()[:, 2]
            y_dr_b = tgt_v.float()[:, 2].clamp(0.0, 1.0)
            val_l = vf_coef * (
                (((p_sc_b - y_sc_b) ** 2) * wn_v).mean()
                + 0.05 * (F.binary_cross_entropy(v_pr_b[:, 2].clamp(1e-6, 1.0 - 1e-6), y_dr_b, reduction="none") * wn_v).mean()
            )
        else:
            val_l = vf_coef * (-(tgt_v.float() * F.log_softmax(val_logits.float(), dim=-1)).sum(-1) * wn_v).mean()
        if val_rank_w > 0.0:
            v_pr = torch.softmax(val_logits.float(), dim=-1)
            p_win = v_pr[:, 0] + 0.5 * v_pr[:, 2]
            y_win = tgt_v.float()[:, 0] + 0.5 * tgt_v.float()[:, 2]
            valid_v = (val_row_w.float() > 0.0) if val_row_w is not None else (
                (row_w.float() > 0.0) if row_w is not None else torch.ones_like(p_win, dtype=torch.bool)
            )
            sort_key = torch.where(valid_v, p_win.detach(), torch.full_like(p_win, 2.0))
            order = torch.argsort(sort_key)
            n_pairs = order.numel() // 2
            idx_a = order[0 : 2 * n_pairs : 2]
            idx_b = order[1 : 2 * n_pairs : 2]
            pair_ok = (valid_v[idx_a] & valid_v[idx_b]).float()
            val_l = val_l + val_rank_w * ((((p_win[idx_a] - p_win[idx_b]) - (y_win[idx_a] - y_win[idx_b])) ** 2) * pair_ok).sum() / pair_ok.sum().clamp_min(1.0)

        gp_n, gp_v = _grads(pol_l, trunk_params)
        gv_n, gv_v = _grads(val_l, trunk_params)
        dot_pv = sum(
            float((a.float() * b.float()).sum().item())
            for a, b in zip(gp_v, gv_v)
            if a is not None and b is not None
        )
        cos_pv = dot_pv / max(gp_n * gv_n, 1e-12) if (gp_n > 0.0 and gv_n > 0.0) else 0.0

        res = {"p": gp_n, "v": gv_n, "q": 0.0, "pp": 0.0, "bel": 0.0, "jepa": 0.0, "cos_pv": cos_pv}
        if hist_params:
            res["hist_p"] = _grads(pol_l, hist_params)[0]
            res["hist_v"] = _grads(val_l, hist_params)[0]
            res["hist_q"] = 0.0
        if use_q and q_taken is not None:
            q_l = q_coef * (F.binary_cross_entropy_with_logits(q_taken.float(), q_tgt.float(), reduction="none") * wn_v).mean()
            res["q"] = _grads(q_l, trunk_params)[0]
            if hist_params:
                res["hist_q"] = _grads(q_l, hist_params)[0]
        if model.cfg.pp_aux and pp_w > 0.0 and pp_usage_tgt is not None and "pp_usage" in aux:
            pp_l = pp_w * pp_loss_from_aux(aux, pp_usage_tgt, pp_margin_tgt, pp_ok, row_w=wn)
            res["pp"] = _grads(pp_l, trunk_params)[0]
        if model.cfg.belief_head and bel_w > 0.0 and priv_ids is not None and priv_floats is not None and "belief_species" in aux:
            bel_sp, bel_mv, bel_slot = belief_targets(ids, priv_ids, priv_floats, model.cfg.n_species, model.cfg.n_moves)
            bel_l = bel_w * belief_loss_from_logits(aux["belief_species"], aux["belief_moves"], bel_sp, bel_mv, bel_slot, row_w=wn)
            res["bel"] = _grads(bel_l, trunk_params)[0]
        if use_jepa and "cls" in aux and "act_tokens" in aux:
            b_idx = torch.arange(ids.shape[0], device=ids.device)
            u_taken = aux["act_tokens"][b_idx, action.long()]
            if getattr(model.jepa_head, "is_stochastic", False):
                jl, _ = compute_stochastic_jepa_loss(
                    model.jepa_head, model.value_head, aux["cls"], u_taken,
                    jepa_ema_proj, jepa_ema_delta, jepa_ema_act, jepa_ema_opp_act,
                    jepa_tgt_v, jepa_valid,
                    trunk_scale=jepa_trunk_scale, val_equiv_w=jepa_val_equiv_w,
                )
            else:
                jl, _ = compute_jepa_multistep_loss(
                    model.jepa_head, model.value_head, aux["cls"], u_taken,
                    jepa_ema_proj, jepa_ema_act, jepa_tgt_v, jepa_valid,
                    trunk_scale=jepa_trunk_scale, val_equiv_w=jepa_val_equiv_w, var_floor_w=jepa_var_w,
                    delta_mode=jepa_delta, ema_delta_raw=jepa_ema_delta,
                )
            res["jepa"] = _grads(jepa_w * jl, trunk_params)[0]

        tot = max(res["p"] + res["v"] + res["q"] + res["pp"] + res["bel"] + res["jepa"], 1e-12)
        res["p_share"] = res["p"] / tot
        res["v_share"] = res["v"] / tot
        res["q_share"] = res["q"] / tot
        res["jepa_share"] = res["jepa"] / tot
        res["v_over_p"] = res["v"] / max(res["p"], 1e-12)
        return res
    finally:
        model.train(was_train)


def _format_grad_split(gs: dict[str, float]) -> str:
    j_str = f",jepa={gs['jepa']:.2f}[{100*gs.get('jepa_share', 0.0):.0f}%]" if gs.get("jepa", 0.0) > 0.0 else ""
    s = (
        f"trunk(p={gs['p']:.2f}[{100*gs['p_share']:.0f}%],"
        f"v={gs['v']:.2f}[{100*gs['v_share']:.0f}%],"
        f"q={gs['q']:.2f}[{100*gs['q_share']:.0f}%],"
        f"pp={gs['pp']:.2f},bel={gs['bel']:.2f}{j_str} | "
        f"v/p={gs['v_over_p']:.2f},cos_pv={gs['cos_pv']:+.2f})"
    )
    if "hist_p" in gs:
        s += f" hist_gru(p={gs['hist_p']:.3f},v={gs['hist_v']:.3f},q={gs['hist_q']:.3f})"
    return s


# --------------------------------------------------------------------------- #
# Collectors (2-lane double-buffered libpkrl with persistent _LaneWorker)
# --------------------------------------------------------------------------- #

def _mut_exp3_probs(
    exp3: TeamExp3,
    *,
    above_median: bool = False,
    warmup_rounds: int = 16000,
) -> tuple[torch.Tensor, int]:
    """Return `(probs [K] f32, active_count)` for mutated OU teams, optionally keeping only >median Exp3 teams."""
    if not above_median or exp3.rounds < warmup_rounds or exp3.k <= 2:
        return exp3.probs(), exp3.k
    lw = exp3.log_w.double()
    med = float(torch.median(lw).item())
    keep = lw > med
    n_keep = int(keep.sum().item())
    if n_keep < max(1, exp3.k // 4):
        top_k = max(1, exp3.k // 2)
        idx = torch.topk(lw, top_k).indices
        keep = torch.zeros_like(keep)
        keep[idx] = True
        n_keep = top_k
    q_sub = torch.softmax(lw[keep], dim=0)
    g = exp3.gamma
    p_sub = (1.0 - g) * q_sub + g * (1.0 / float(n_keep))
    p = torch.zeros(exp3.k, dtype=torch.float64)
    p[keep] = p_sub
    p = p / p.sum().clamp_min(1e-12)
    return p.to(torch.float32), n_keep


def _eval_summary_metric(summary: dict[str, float], metric: str = "all_mean") -> float:
    """Aggregate benchmark eval summary into a single scalar score in [0, 1] for LR scheduling."""
    if not summary:
        return -1.0
    if metric == "top3_mean":
        vals = [v for k, v in summary.items() if k.startswith(("v13p_", "v11_", "base_"))]
        if vals:
            return float(sum(vals) / len(vals))
    elif metric == "t0_mean":
        vals = [v for k, v in summary.items() if k.endswith("_T=0")]
        if vals:
            return float(sum(vals) / len(vals))
    return float(sum(summary.values()) / len(summary))


class OakCollector:
    """Clean, high-throughput 2-lane libpkrl collector for v13 RL (100% latest SP or light recent pool)."""

    def __init__(
        self,
        envs,
        device: torch.device,
        turns: int,
        cfg: OakRby5Config,
        *,
        act_full_fn=None,
        act_pol_fn=None,
        collect_priv: bool = True,
        team_exp3: TeamExp3 | None = None,
        exp3_env_indices: set[int] | None = None,
        mut_exp3: TeamExp3 | None = None,
        mut_exp3_env_idx: int = -1,
        mut_exp3_above_median: bool = False,
        mut_exp3_warmup_rounds: int = 16000,
    ):
        self.envs = list(envs)
        self.device = device
        self.turns = turns
        self.cfg = cfg
        self.act_full_fn = act_full_fn or _act_v13_full
        self.act_pol_fn = act_pol_fn or _act_v13_pol
        self.collect_priv = collect_priv
        self.team_exp3 = team_exp3
        self.exp3_env_indices = set(range(len(self.envs))) if exp3_env_indices is None else set(exp3_env_indices)
        self.mut_exp3 = mut_exp3
        self.mut_exp3_env_idx = int(mut_exp3_env_idx)
        self.mut_exp3_above_median = bool(mut_exp3_above_median)
        self.mut_exp3_warmup_rounds = int(mut_exp3_warmup_rounds)
        self.mut_active_n = mut_exp3.k if mut_exp3 is not None else 0

        e0 = self.envs[0]
        self.rows = [(sum(e.rows for e in self.envs[:i]), sum(e.rows for e in self.envs[:i + 1])) for i in range(len(self.envs))]
        self.gm = [(r0 // 2, r1 // 2) for r0, r1 in self.rows]
        R, G = self.rows[-1][1], self.rows[-1][1] // 2
        self.R, self.G = R, G
        self.workers = [_LaneWorker(e) for e in self.envs]
        self.obs = [e.reset() for e in self.envs]

        T = turns
        self.buf = {
            "ids": torch.zeros(T, R, e0.IDS, dtype=torch.int16, device=device),
            "floats": torch.zeros(T, R, e0.FLOATS, dtype=torch.float16, device=device),
            "legal": torch.zeros(T, R, e0.SLOTS, dtype=torch.uint8, device=device),
            "valid": torch.zeros(T, R, dtype=torch.bool, device=device),
            "forced": torch.zeros(T, R, dtype=torch.bool, device=device),
            "first": torch.zeros(T, R, dtype=torch.bool, device=device),
            "action": torch.zeros(T, R, dtype=torch.int16, device=device),
            "safe_logp": torch.zeros(T, R, e0.SLOTS, dtype=torch.float32, device=device),
            "probs": torch.zeros(T, R, 3, dtype=torch.float16, device=device),
            "q_exp": torch.zeros(T, R, dtype=torch.float32, device=device),
            "q_pick": torch.zeros(T, R, dtype=torch.float32, device=device),
            "q_spread": torch.zeros(T, R, dtype=torch.float32, device=device),
            "ended": torch.zeros(T, G, dtype=torch.bool, device=device),
            "outcome": torch.zeros(T, G, dtype=torch.int8, device=device),
            "learner_mask": torch.ones(T, R, dtype=torch.bool, device=device),
        }
        if collect_priv:
            self.buf["priv_ids"] = torch.zeros(T, R, e0.PRIV_IDS, dtype=torch.int16, device=device)
            self.buf["priv_floats"] = torch.zeros(T, R, e0.PRIV_FLOATS, dtype=torch.float16, device=device)

        self._ended = torch.zeros(T, G, dtype=torch.bool)
        self._outcome = torch.zeros(T, G, dtype=torch.int8)
        self._team_ids = torch.zeros(T, G, 2, dtype=torch.int32)
        self._team_probs = torch.zeros(T, G, 2, dtype=torch.float32)

    def close(self) -> None:
        for w in self.workers:
            w.close()
        for e in self.envs:
            e.close()

    def _sync_team_weights(self) -> None:
        if self.team_exp3 is not None:
            probs = self.team_exp3.probs()
            for i, e in enumerate(self.envs):
                if i in self.exp3_env_indices:
                    e.set_team_weights(probs)
        if self.mut_exp3 is not None and 0 <= self.mut_exp3_env_idx < len(self.envs):
            m_probs, m_act = _mut_exp3_probs(
                self.mut_exp3,
                above_median=self.mut_exp3_above_median,
                warmup_rounds=self.mut_exp3_warmup_rounds,
            )
            self.mut_active_n = m_act
            self.envs[self.mut_exp3_env_idx].set_team_weights(m_probs)

    @torch.no_grad()
    def run(
        self,
        model: OakRby5Model,
        amp: bool,
        gen: torch.Generator,
        *,
        pool_opp: OakRby5Model | None = None,
        pool_frac: float = 0.0,
    ) -> tuple[dict, dict, dict]:
        """Collect T turns across all lanes. Returns (buf, boot, stats)."""
        model.eval()
        if pool_opp is not None:
            pool_opp.eval()
        self._sync_team_weights()

        b = self.buf
        # Static per-lane game split when an opponent pool model is active
        lane_pool_g = [
            max(0, min((g1 - g0), round((g1 - g0) * pool_frac))) if (pool_opp is not None and pool_frac > 0.0) else 0
            for (g0, g1) in self.gm
        ]
        # Per-lane learner row mask (all True in pure SP; P1=learner, P2=opp in pool_g games)
        lane_is_opp = []
        for i, (r0, r1) in enumerate(self.rows):
            n_rows = r1 - r0
            m = torch.zeros(n_rows, dtype=torch.bool, device=self.device)
            pg = lane_pool_g[i]
            if pg > 0:
                # Odd rows (P2) of the first pg games are played by pool_opp
                m[1:2 * pg:2] = True
            lane_is_opp.append(m)

        pool_wins = 0.0
        pool_games = 0
        total_games = 0

        def _to(x: torch.Tensor) -> torch.Tensor:
            return x.clone() if self.device.type == "cpu" else x.to(self.device, non_blocking=True)

        for t in range(self.turns):
            for i, env in enumerate(self.envs):
                (r0, r1), (g0, g1) = self.rows[i], self.gm[i]
                if t > 0:
                    self.workers[i].wait()
                    raw_prev = self.obs[i]
                    ended_h = raw_prev["ended"].bool()
                    out_h = raw_prev["outcome"]
                    self._ended[t - 1, g0:g1] = ended_h
                    self._outcome[t - 1, g0:g1] = out_h
                    need_teams = (
                        (self.team_exp3 is not None and i in self.exp3_env_indices)
                        or (self.mut_exp3 is not None and i == self.mut_exp3_env_idx)
                    )
                    if need_teams and bool(ended_h.any()):
                        et, ep = self.envs[i].read_ended_teams()
                        self._team_ids[t - 1, g0:g1] = et
                        self._team_probs[t - 1, g0:g1] = ep
                    if bool(ended_h.any()):
                        total_games += int(ended_h.sum())
                        pg = lane_pool_g[i]
                        if pg > 0:
                            pe = ended_h[:pg]
                            if bool(pe.any()):
                                po = out_h[:pg][pe].float()  # learner is P1 -> +1 win, 0 draw, -1 loss
                                pool_wins += float((0.5 * (po + 1.0)).sum())
                                pool_games += int(pe.sum())

                raw = self.obs[i]
                ids = _to(raw["ids"])
                floats = _to(raw["floats"])
                legal_u8 = _to(raw["legal"])
                valid = _to(raw["valid"]).bool()
                forced = _to(raw["forced"]).bool()
                first = _to(raw["first"]).bool() & valid

                legal_s = legal_u8.clone()
                legal_s[~valid, 0] = 1
                legal_b = legal_s > 0

                out = self.act_full_fn(model, ids, floats, legal_s, amp)
                if model.cfg.q_head:
                    logits, val_logits, q_all = out
                else:
                    logits, val_logits = out
                    q_all = None

                logits_f = logits.float()
                val_f = val_logits.float()
                bad = torch.isnan(logits_f).any(-1) | ~torch.isfinite(logits_f).any(-1) | ~torch.isfinite(val_f).all(-1)
                logits_f = torch.where(bad[:, None], torch.where(legal_b, 0.0, NEG_LOGIT), logits_f)
                val_f = torch.where(bad[:, None], torch.zeros_like(val_f), val_f)

                _, safe_logp, probs_a = _safe_policy_probs(logits_f, legal_b)
                v_probs = torch.softmax(val_f, dim=-1)

                if q_all is not None:
                    q_p = torch.sigmoid(q_all.float())
                    q_exp = (probs_a * q_p).sum(dim=-1)
                    q_sp = 2.0 * (probs_a * (q_p - q_exp.unsqueeze(-1)).abs()).sum(dim=-1)
                else:
                    q_p = None
                    q_exp = 0.5 * (v_probs[:, 0] - v_probs[:, 1] + 1.0)
                    q_sp = torch.zeros_like(q_exp)

                # Sample learner actions (T=1.0 exact oak)
                action = torch.multinomial(probs_a.clamp_min(1e-12), 1, generator=gen).squeeze(-1)
                is_opp = lane_is_opp[i]
                if pool_opp is not None and lane_pool_g[i] > 0:
                    opp_idx = torch.nonzero(is_opp, as_tuple=False).squeeze(1)
                    opp_logits = self.act_pol_fn(pool_opp, ids[opp_idx], floats[opp_idx], legal_s[opp_idx], amp).float()
                    opp_leg = legal_b[opp_idx]
                    bad_o = torch.isnan(opp_logits).any(-1) | ~torch.isfinite(opp_logits).any(-1)
                    opp_logits = torch.where(bad_o[:, None], torch.where(opp_leg, 0.0, NEG_LOGIT), opp_logits)
                    _, _, opp_p = _safe_policy_probs(opp_logits, opp_leg)
                    opp_act = torch.multinomial(opp_p.clamp_min(1e-12), 1, generator=gen).squeeze(-1)
                    action = action.clone()
                    action[opp_idx] = opp_act

                q_pick = q_p.gather(1, action.unsqueeze(1)).squeeze(1) if q_p is not None else q_exp

                priv_ids_t = _to(raw["priv_ids"]) if self.collect_priv else None
                priv_fl_t = _to(raw["priv_floats"]).half() if self.collect_priv else None

                act_host = action.to(torch.uint8).cpu()
                self.workers[i].submit(act_host)

                b["ids"][t, r0:r1] = ids
                b["floats"][t, r0:r1] = floats.half()
                b["legal"][t, r0:r1] = legal_u8
                b["valid"][t, r0:r1] = valid
                b["forced"][t, r0:r1] = forced
                b["first"][t, r0:r1] = first
                b["action"][t, r0:r1] = action.to(torch.int16)
                b["safe_logp"][t, r0:r1] = safe_logp
                b["probs"][t, r0:r1] = v_probs.half()
                b["q_exp"][t, r0:r1] = q_exp
                b["q_pick"][t, r0:r1] = q_pick
                b["q_spread"][t, r0:r1] = q_sp
                b["learner_mask"][t, r0:r1] = ~is_opp
                if self.collect_priv:
                    b["priv_ids"][t, r0:r1] = priv_ids_t
                    b["priv_floats"][t, r0:r1] = priv_fl_t

        # Finish final step + compute bootstrap state at t = T
        boot_valid = torch.zeros(self.R, dtype=torch.bool, device=self.device)
        boot_first = torch.zeros(self.R, dtype=torch.bool, device=self.device)
        boot_probs = torch.zeros(self.R, 3, dtype=torch.float32, device=self.device)
        boot_q_exp = torch.zeros(self.R, dtype=torch.float32, device=self.device)

        for i in range(len(self.envs)):
            (r0, r1), (g0, g1) = self.rows[i], self.gm[i]
            self.workers[i].wait()
            raw = self.obs[i]
            ended_h = raw["ended"].bool()
            out_h = raw["outcome"]
            self._ended[self.turns - 1, g0:g1] = ended_h
            self._outcome[self.turns - 1, g0:g1] = out_h
            need_teams = (
                (self.team_exp3 is not None and i in self.exp3_env_indices)
                or (self.mut_exp3 is not None and i == self.mut_exp3_env_idx)
            )
            if need_teams and bool(ended_h.any()):
                et, ep = self.envs[i].read_ended_teams()
                self._team_ids[self.turns - 1, g0:g1] = et
                self._team_probs[self.turns - 1, g0:g1] = ep
            if bool(ended_h.any()):
                total_games += int(ended_h.sum())
                pg = lane_pool_g[i]
                if pg > 0:
                    pe = ended_h[:pg]
                    if bool(pe.any()):
                        po = out_h[:pg][pe].float()
                        pool_wins += float((0.5 * (po + 1.0)).sum())
                        pool_games += int(pe.sum())

            ids = _to(raw["ids"])
            floats = _to(raw["floats"])
            legal_u8 = _to(raw["legal"])
            valid = _to(raw["valid"]).bool()
            first = _to(raw["first"]).bool() & valid
            legal_s = legal_u8.clone()
            legal_s[~valid, 0] = 1
            legal_b = legal_s > 0

            out = self.act_full_fn(model, ids, floats, legal_s, amp)
            if model.cfg.q_head:
                logits, val_logits, q_all = out
                _, _, pa = _safe_policy_probs(logits.float(), legal_b)
                qe = (pa * torch.sigmoid(q_all.float())).sum(dim=-1)
            else:
                _, val_logits = out
                vp_tmp = torch.softmax(val_logits.float(), dim=-1)
                qe = 0.5 * (vp_tmp[:, 0] - vp_tmp[:, 1] + 1.0)
            vp = torch.softmax(val_logits.float(), dim=-1)

            boot_valid[r0:r1] = valid
            boot_first[r0:r1] = first
            boot_probs[r0:r1] = vp
            boot_q_exp[r0:r1] = qe

        b["ended"].copy_(self._ended)
        b["outcome"].copy_(self._outcome)

        if bool(self._ended.any()):
            sp_mask = torch.ones(self.G, dtype=torch.bool)
            for i, (g0, _) in enumerate(self.gm):
                pg = lane_pool_g[i]
                if pg > 0:
                    sp_mask[g0 : g0 + pg] = False
            if self.team_exp3 is not None:
                exp3_g = torch.zeros(self.G, dtype=torch.bool)
                for i in self.exp3_env_indices:
                    g0, g1 = self.gm[i]
                    exp3_g[g0:g1] = True
                mask_e = self._ended & (exp3_g & sp_mask).unsqueeze(0)
                if bool(mask_e.any()):
                    self.team_exp3.update(self._team_ids[mask_e], self._team_probs[mask_e], self._outcome[mask_e])
            if self.mut_exp3 is not None and 0 <= self.mut_exp3_env_idx < len(self.envs):
                mut_g = torch.zeros(self.G, dtype=torch.bool)
                g0, g1 = self.gm[self.mut_exp3_env_idx]
                mut_g[g0:g1] = True
                mask_m = self._ended & (mut_g & sp_mask).unsqueeze(0)
                if bool(mask_m.any()):
                    self.mut_exp3.update(self._team_ids[mask_m], self._team_probs[mask_m], self._outcome[mask_m])

        boot = {"valid": boot_valid, "first": boot_first, "probs": boot_probs, "q_exp": boot_q_exp}
        stats = {"games": total_games, "pool_wins": pool_wins, "pool_games": pool_games}
        return b, boot, stats


class PLRMidgameArchive:
    """Prioritized Level Replay (Jiang et al., ICML 2021) middlegame starting-state archive.

    Maintains a fixed-capacity per-lane archive of complex middlegame simulator states (via Zig
    `env.snap_save` / `env.snap_restore`) paired with exact recurrent GRU hidden states `(h_p1, h_p2)`:
      - Score S(i) = 4 * p_i * (1 - p_i) in [0, 1] (exact Bernoulli outcome variance from V_net,
        symmetrized across P1 and P2, refreshed whenever a snapshot is replayed).
      - Sampling distribution (PLR Eq. 1-4):
            P_PLR(i) = (1 - rho) * P_S(i) + rho * P_C(i)
        with rank-prioritized score P_S(i) ~ rank(S_i)^(-1/beta) and staleness P_C(i) ~ (c - c_i).
      - Complex middlegame filter: turn >= min_turn, both sides >= min_alive_each alive, and
        total alive <= max_alive_total (excludes Turn-1 full 6v6 openings and 1v1/2v1 endgames).
    """

    def __init__(
        self,
        env,
        *,
        cap: int = 4096,
        hist_d: int = 0,
        beta: float = 1.0,
        rho: float = 0.10,
        min_turn: int = 8,
        max_turn: int = 80,
        max_draw_prob: float = 0.40,
        min_alive_each: int = 2,
        max_alive_total: int = 10,
        min_fill: int = 64,
        insert_per_step: int = 16,
    ):
        self.cap = max(64, int(cap))
        self.hist_d = int(hist_d)
        self.beta = max(float(beta), 1e-3)
        self.rho = min(max(float(rho), 0.0), 1.0)
        self.min_turn = int(min_turn)
        self.max_turn = max(self.min_turn, int(max_turn))
        self.max_draw_prob = float(max_draw_prob)
        self.min_alive_each = int(min_alive_each)
        self.max_alive_total = int(max_alive_total)
        self.min_fill = min(self.cap, max(8, int(min_fill)))
        self.insert_per_step = max(1, int(insert_per_step))

        env.snap_reserve(self.cap)
        self.scores = np.zeros(self.cap, dtype=np.float64)
        self.timestamps = np.zeros(self.cap, dtype=np.int64)
        self.h_states = torch.zeros((self.cap, 2, self.hist_d), dtype=torch.float16) if self.hist_d > 0 else None
        self.active_snap = np.full(env.n_games, -1, dtype=np.int32)
        self.from_plr = np.zeros(env.n_games, dtype=bool)
        self.size = 0
        self.write_ptr = 0
        self.clock = 0

    def sampling_probs(self) -> np.ndarray:
        """Exact PLR Eq. 1-4 probability distribution over archived states [0..size-1]."""
        n = self.size
        if n <= 0:
            return np.zeros(0, dtype=np.float64)
        order = np.argsort(-self.scores[:n], kind="mergesort")
        ranks = np.empty(n, dtype=np.float64)
        ranks[order] = np.arange(1, n + 1, dtype=np.float64)
        ps = np.power(ranks, -1.0 / self.beta)
        ps /= ps.sum()
        stale = np.maximum(self.clock - self.timestamps[:n], 0).astype(np.float64)
        s_sum = float(stale.sum())
        pc = (stale / s_sum) if s_sum > 0.0 else np.full(n, 1.0 / float(n), dtype=np.float64)
        p = (1.0 - self.rho) * ps + self.rho * pc
        p /= p.sum()
        return p

    def record_candidates(
        self,
        env,
        raw_obs: dict,
        v_probs_cpu: torch.Tensor,
        h_prev_cpu: torch.Tensor | None,
        rng: np.random.Generator,
        *,
        min_game: int = 0,
    ) -> int:
        """Refresh scores on just-replayed snapshots and insert up to `insert_per_step` middlegame states."""
        self.clock += 1
        G = env.n_games
        valid = raw_obs["valid"].numpy().astype(bool).reshape(G, 2)
        forced = raw_obs["forced"].numpy().astype(bool).reshape(G, 2)
        both_dec = valid[:, 0] & (~forced[:, 0]) & valid[:, 1] & (~forced[:, 1])

        # Symmetrized decisive outcome variance S = 4 * P(Win) * P(Loss) in [0, 1].
        # True 50/50 decisive middlegame -> 1.0; deadlocked P(Draw)=1.0 stall state -> 0.0!
        vp = v_probs_cpu.float().numpy().reshape(G, 2, 3)
        w_sym = np.clip(0.5 * (vp[:, 0, 0] + vp[:, 1, 1]), 0.0, 1.0)
        l_sym = np.clip(0.5 * (vp[:, 0, 1] + vp[:, 1, 0]), 0.0, 1.0)
        d_sym = np.clip(0.5 * (vp[:, 0, 2] + vp[:, 1, 2]), 0.0, 1.0)
        b_var = 4.0 * w_sym * l_sym

        # 1. Exact PLR score refresh on games that were just restored from an archived snapshot
        act_g = np.flatnonzero((self.active_snap >= 0) & both_dec)
        if act_g.size > 0:
            sids_r = self.active_snap[act_g]
            self.scores[sids_r] = b_var[act_g]
            self.timestamps[sids_r] = self.clock
            self.active_snap[act_g] = -1

        # 2. Identify eligible complex middlegame states (exclude openings, 1v1 endgames, late stalls, draw-prone,
        #    pool_opp games, and PLR-restored games to prevent self-cloning feedback loops)
        turn = raw_obs["turn"].numpy()
        own_hp = raw_obs["floats"][:, 0:60:10].numpy().reshape(G, 2, 6)
        alive = (own_hp > 1e-4).sum(axis=-1)  # [G, 2] exact true alive counts for P1 and P2
        elig_mask = (
            both_dec
            & (turn >= self.min_turn)
            & (turn <= self.max_turn)
            & (d_sym < self.max_draw_prob)
            & (alive[:, 0] >= self.min_alive_each)
            & (alive[:, 1] >= self.min_alive_each)
            & ((alive[:, 0] + alive[:, 1]) <= self.max_alive_total)
            & (self.active_snap < 0)
            & (~self.from_plr)
        )
        if min_game > 0:
            elig_mask[:min_game] = False
        elig = np.flatnonzero(elig_mask)
        if elig.size == 0:
            return 0

        k = min(self.insert_per_step, int(elig.size))
        if elig.size > k:
            chosen = rng.choice(elig, size=k, replace=False)
        else:
            chosen = elig

        save_sids = np.empty(k, dtype=np.int32)
        save_gids = chosen.astype(np.int32)
        for j in range(k):
            g = int(save_gids[j])
            sc = float(b_var[g])
            if self.size < self.cap:
                sid = self.size
                self.size += 1
            else:
                # FIFO ring-buffer eviction: keeps a fresh sliding window of real middlegames without
                # argmin extremal ratcheting to S=1.0; sampling_probs() handles rank prioritization!
                sid = self.write_ptr
                self.write_ptr = (self.write_ptr + 1) % self.cap
            self.scores[sid] = sc
            self.timestamps[sid] = self.clock
            save_sids[j] = sid

        if self.h_states is not None and h_prev_cpu is not None:
            # Slice ONLY the k<=16 chosen games (works whether h_prev_cpu lives on GPU or CPU -> 150x less D2H!)
            g_t = torch.from_numpy(save_gids.astype(np.int64))
            r_idx = torch.stack([2 * g_t, 2 * g_t + 1], dim=1).reshape(-1)
            if h_prev_cpu.device.type != "cpu":
                r_idx = r_idx.to(h_prev_cpu.device)
            h_sel = h_prev_cpu[r_idx].to(device="cpu", dtype=torch.float16).view(k, 2, self.hist_d)
            self.h_states[torch.from_numpy(save_sids.astype(np.int64))] = h_sel

        env.snap_save(torch.from_numpy(save_sids), torch.from_numpy(save_gids))
        return k

    def maybe_restore_ended(
        self,
        env,
        ended_h: torch.Tensor,
        reset_frac: float,
        h_lane: torch.Tensor | None,
        rng: np.random.Generator,
        *,
        min_game: int = 0,
    ) -> int:
        """With probability `reset_frac`, replace freshly restarted self-play games (`g >= min_game`) with PLR snapshots."""
        if not bool(ended_h.any()):
            return 0
        ended_np = ended_h.numpy().copy()
        ended_all = np.flatnonzero(ended_np)
        # Clear active_snap and from_plr on every ended game before deciding whether to restore
        self.active_snap[ended_all] = -1
        self.from_plr[ended_all] = False
        if reset_frac <= 0.0 or self.size < self.min_fill:
            return 0
        if min_game > 0:
            ended_np[:min_game] = False
        ended_g = np.flatnonzero(ended_np)
        if ended_g.size == 0:
            return 0
        take_mask = rng.random(ended_g.size) < reset_frac
        rst_g = ended_g[take_mask].astype(np.int32)
        if rst_g.size == 0:
            return 0

        probs = self.sampling_probs()
        sids = rng.choice(self.size, size=rst_g.size, replace=True, p=probs).astype(np.int32)
        seeds = rng.integers(1, (1 << 62), size=rst_g.size, dtype=np.int64)
        env.snap_restore(torch.from_numpy(rst_g), torch.from_numpy(sids), torch.from_numpy(seeds))
        self.timestamps[sids] = self.clock
        self.active_snap[rst_g] = sids
        self.from_plr[rst_g] = True

        if h_lane is not None and self.h_states is not None:
            g_t = torch.from_numpy(rst_g.astype(np.int64))
            s_t = torch.from_numpy(sids.astype(np.int64))
            h_src = self.h_states[s_t].to(device=h_lane.device, dtype=h_lane.dtype)  # [M, 2, hd]
            r0 = (2 * g_t).to(h_lane.device)
            r1 = r0 + 1
            h_lane[r0] = h_src[:, 0]
            h_lane[r1] = h_src[:, 1]
            # Preserve restored h_lane on next step (do NOT zero h as a fresh Turn-1 game!)
            env.obs["first"][2 * g_t] = 0
            env.obs["first"][2 * g_t + 1] = 0
        return int(rst_g.size)


def build_bptt_chunks(
    cg_data: dict[str, torch.Tensor],
    f_adv: torch.Tensor,
    f_tgt_v: torch.Tensor,
    f_q_tgt: torch.Tensor,
    kept_idx: torch.Tensor,
    row_w: torch.Tensor,
    *,
    seq_len: int,
    device: torch.device,
    val_unfiltered: bool = False,
    include_priv: bool = True,
) -> dict[str, torch.Tensor]:
    """Slice complete contiguous trajectories into fixed `seq_len` BPTT chunks for recurrent GRU PPO.

    Advantage-filtered rows get `row_w = 0.0` (preserving exact contiguous GRU turn transitions without
    applying policy loss to dropped rows). When `val_unfiltered=True`, `val_w = 1.0` on ALL valid
    non-padded rows so value & Q heads train on 100% of representative states without `abs` selection bias.
    """
    K = max(1, int(seq_len))
    N = int(cg_data["ids"].shape[0])
    w_all = torch.zeros(N, dtype=torch.float32, device=device)
    w_all[kept_idx] = row_w.float()
    w_all_cpu = w_all.cpu()

    starts = cg_data["start"].tolist()
    lengths = cg_data["length"].tolist()
    c_starts: list[int] = []
    c_lens: list[int] = []
    for s, L in zip(starts, lengths):
        for off in range(0, L, K):
            cl = min(K, L - off)
            if val_unfiltered or float(w_all_cpu[s + off : s + off + cl].sum().item()) > 0.0:
                c_starts.append(s + off)
                c_lens.append(cl)

    if not c_starts:
        return {}

    cs_t = torch.tensor(c_starts, dtype=torch.long)
    cl_t = torch.tensor(c_lens, dtype=torch.long)
    offs = torch.arange(K, dtype=torch.long)
    raw_idx = cs_t[:, None] + offs[None, :]
    in_b = offs[None, :] < cl_t[:, None]
    safe_idx = torch.where(in_b, raw_idx, cs_t[:, None])  # [C, K] CPU
    safe_d = safe_idx.to(device)
    cs_d = cs_t.to(device)
    in_b_d = in_b.to(device)

    def _gpu_gather(t_cpu: torch.Tensor, idx_d: torch.Tensor) -> torch.Tensor:
        # Stream contiguous flat CPU tensor once to GPU and gather at VRAM bandwidth (avoids ~1.2GB CPU fancy-index!)
        if device.type == "cpu":
            return t_cpu[idx_d]
        t_gpu = t_cpu.to(device, non_blocking=True)
        out = t_gpu[idx_d]
        del t_gpu
        return out

    chunk_w = torch.where(in_b_d, w_all[safe_d], torch.zeros_like(w_all[safe_d]))  # [C, K]
    chunk_vw = in_b_d.float() if val_unfiltered else chunk_w
    out = {
        "n_chunks": torch.tensor(len(c_starts), dtype=torch.long),
        "ids": _gpu_gather(cg_data["ids"], safe_d),
        "floats": _gpu_gather(cg_data["floats"], safe_d),
        "legal": _gpu_gather(cg_data["legal"], safe_d),
        "action": _gpu_gather(cg_data["action"], safe_d),
        "safe_logp": _gpu_gather(cg_data["safe_logp"], safe_d),
        "adv": f_adv[safe_d],
        "tgt_v": f_tgt_v[safe_d],
        "q_tgt": f_q_tgt[safe_d],
        "row_w": chunk_w,
        "val_w": chunk_vw,
        "h_init": _gpu_gather(cg_data["h_prev"], cs_d),  # [C, hist_d]
    }
    if include_priv and "priv_ids" in cg_data and "priv_floats" in cg_data:
        out["priv_ids"] = _gpu_gather(cg_data["priv_ids"], safe_d)
        out["priv_floats"] = _gpu_gather(cg_data["priv_floats"], safe_d)
    return out


class CompleteGameBuffer:
    """Vectorized CPU trajectory store matching oak/src/oak/rl/buffer.py (100% complete finished games, zero truncation).

    Stores only real decision points (valid & ~forced) in compact CPU chunks, tracks per-slot game sequence IDs,
    and pops contiguous complete trajectories when `n_done >= games_per_iter`, compacting still-open games cleanly.
    """

    BASE_COLS = ("ids", "floats", "legal", "action", "safe_logp", "probs", "q_exp", "q_pick", "q_spread", "eg_val", "eg_ok", "traj_key")

    def __init__(
        self,
        n_games: int,
        *,
        at_cap: str = "draw",
        max_turns: int = 300,
        hist_d: int = 0,
        track_opp_step: bool = False,
        collect_priv: bool = False,
        collect_luck: bool = False,
    ):
        if at_cap not in ("draw", "drop", "bootstrap"):
            raise ValueError(f"at_cap must be draw|drop|bootstrap, got {at_cap!r}")
        self.n_games = int(n_games)
        self.at_cap = at_cap
        self.max_turns = int(max_turns)
        self.hist_d = int(hist_d)
        self.track_opp_step = bool(track_opp_step)
        self.collect_priv = bool(collect_priv)
        self.collect_luck = bool(collect_luck)
        self._step_counter = 0
        self.COLS = (
            self.BASE_COLS
            + (("h_prev",) if self.hist_d > 0 else ())
            + (("step_id",) if self.track_opp_step else ())
            + (("priv_ids", "priv_floats") if self.collect_priv else ())
            + (("luck_m",) if self.collect_luck else ())
        )
        self.game_seq = torch.arange(self.n_games, dtype=torch.int64)
        self.base_seq = 0
        self.next_seq = self.n_games
        self.chunks: list[dict[str, torch.Tensor]] = []
        self._last_chunk_idx = torch.full((2 * self.n_games,), -1, dtype=torch.int64) if self.collect_luck else None
        self._last_row_pos = torch.full((2 * self.n_games,), -1, dtype=torch.int64) if self.collect_luck else None
        self.done_seq: list[int] = []
        self.done_outcome: list[int] = []
        self.done_capped: list[bool] = []
        self.drop_seq: list[int] = []
        self.n_capped: int = 0

    @property
    def n_done(self) -> int:
        return len(self.done_seq)

    def add_step(
        self,
        g0: int,
        g1: int,
        mask_cpu: torch.Tensor,
        ids: torch.Tensor,
        floats: torch.Tensor,
        legal: torch.Tensor,
        action: torch.Tensor,
        safe_logp: torch.Tensor,
        probs: torch.Tensor,
        q_exp: torch.Tensor,
        q_pick: torch.Tensor,
        q_spread: torch.Tensor,
        h_prev: torch.Tensor | None = None,
        priv_ids: torch.Tensor | None = None,
        priv_floats: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor] | None:
        if not bool(mask_cpu.any()):
            return None
        idx = torch.nonzero(mask_cpu, as_tuple=False).squeeze(1)
        g_local = idx >> 1
        player = idx & 1
        seq = self.game_seq[g0 + g_local]
        traj_key = (seq << 1) | player
        n_k = int(ids.shape[0])
        chunk = {
            "ids": ids,
            "floats": floats,
            "legal": legal,
            "action": action,
            "safe_logp": safe_logp,
            "probs": probs,
            "q_exp": q_exp,
            "q_pick": q_pick,
            "q_spread": q_spread,
            "eg_val": torch.full((n_k,), -1.0, dtype=torch.float32),
            "eg_ok": torch.zeros((n_k,), dtype=torch.bool),
            "traj_key": traj_key,
        }
        if self.hist_d > 0:
            chunk["h_prev"] = h_prev if h_prev is not None else torch.zeros((n_k, self.hist_d), dtype=torch.float16)
        if self.track_opp_step:
            self._step_counter += 1
            chunk["step_id"] = torch.full((n_k,), self._step_counter, dtype=torch.int64)
        if self.collect_priv and priv_ids is not None and priv_floats is not None:
            chunk["priv_ids"] = priv_ids
            chunk["priv_floats"] = priv_floats
        if self.collect_luck:
            chunk["luck_m"] = torch.zeros((n_k, LUCK_M_DIM), dtype=torch.float32)
        self.chunks.append(chunk)
        if self.collect_luck:
            ci = len(self.chunks) - 1
            rows_global = 2 * g0 + idx
            self._last_chunk_idx[rows_global] = ci
            self._last_row_pos[rows_global] = torch.arange(n_k, dtype=torch.int64)
        return chunk

    def add_step_luck(self, g0: int, g1: int, step_luck_g: torch.Tensor) -> None:
        """Accumulate exact per-step chance martingales into each player's most recent open decision."""
        if not self.collect_luck or not self.chunks:
            return
        pov = pov_step_luck(step_luck_g)
        r0, r1 = 2 * g0, 2 * g1
        c_idx = self._last_chunk_idx[r0:r1]
        r_pos = self._last_row_pos[r0:r1]
        nz = (c_idx >= 0) & (pov.abs().sum(dim=-1) > 0.0)
        if not bool(nz.any()):
            return
        for ci in c_idx[nz].unique().tolist():
            m = nz & (c_idx == ci)
            self.chunks[ci]["luck_m"][r_pos[m]] += pov[m]

    def end_games(
        self,
        g0: int,
        ended_h: torch.Tensor,
        outcome_h: torch.Tensor,
        prev_turn_h: torch.Tensor | None = None,
        start_turn_h: torch.Tensor | None = None,
    ) -> int:
        if not bool(ended_h.any()):
            return 0
        e_idx = torch.nonzero(ended_h, as_tuple=False).squeeze(1).tolist()
        for lg in e_idx:
            g = g0 + lg
            seq = int(self.game_seq[g].item())
            out = int(outcome_h[lg].item())
            st_t = int(start_turn_h[lg].item()) if start_turn_h is not None else 0
            # Match env.zig:1632 (`battle.turn -| start_turn > max_turns`): prev_turn >= start_turn + max_turns
            capped = (out == 0) and (prev_turn_h is not None and (int(prev_turn_h[lg].item()) - st_t) >= self.max_turns)
            if capped:
                self.n_capped += 1
            if capped and self.at_cap == "drop":
                self.drop_seq.append(seq)
            else:
                self.done_seq.append(seq)
                self.done_outcome.append(out)
                self.done_capped.append(capped)
            self.game_seq[g] = self.next_seq
            self.next_seq += 1
            if self.collect_luck:
                self._last_chunk_idx[2 * g] = -1
                self._last_chunk_idx[2 * g + 1] = -1
        return len(e_idx)

    def take(self) -> dict[str, torch.Tensor]:
        n_done = len(self.done_seq)
        n_drop = len(self.drop_seq)
        if (n_done == 0 and n_drop == 0) or not self.chunks:
            self.done_seq.clear()
            self.done_outcome.clear()
            self.done_capped.clear()
            self.drop_seq.clear()
            self.n_capped = 0
            return {}

        cat = {k: torch.cat([c[k] for c in self.chunks], dim=0) for k in self.COLS}
        self.chunks.clear()

        span = max(1, self.next_seq - self.base_seq)
        done_table = torch.full((span,), -1, dtype=torch.int32)
        if n_done > 0:
            ds_t = torch.tensor(self.done_seq, dtype=torch.int64)
            done_table[ds_t - self.base_seq] = torch.arange(n_done, dtype=torch.int32)
        if n_drop > 0:
            dr_t = torch.tensor(self.drop_seq, dtype=torch.int64)
            done_table[dr_t - self.base_seq] = -2

        tk = cat["traj_key"]
        c_seq = tk >> 1
        c_p = tk & 1
        d_idx = done_table[c_seq - self.base_seq]

        is_done = d_idx >= 0
        is_open = d_idx == -1

        # Compact still-open games seamlessly for the next iteration (dropped games are discarded)
        if bool(is_open.any()):
            open_idx = torch.nonzero(is_open, as_tuple=False).squeeze(1)
            open_chunk = {k: cat[k][open_idx] for k in self.COLS}
            self.chunks.append(open_chunk)
            self.base_seq = min(int(self.game_seq.min().item()), int((open_chunk["traj_key"] >> 1).min().item()))
            if self.collect_luck:
                self._last_chunk_idx.fill_(-1)
                self._last_row_pos.fill_(-1)
                o_span = max(1, self.next_seq - self.base_seq)
                seq_to_g = torch.full((o_span,), -1, dtype=torch.int64)
                seq_to_g[self.game_seq - self.base_seq] = torch.arange(self.n_games, dtype=torch.int64)
                otk = open_chunk["traj_key"]
                og = seq_to_g[(otk >> 1) - self.base_seq]
                op = otk & 1
                orow = (og << 1) | op
                valid_o = og >= 0
                if bool(valid_o.any()):
                    pos_o = torch.arange(otk.shape[0], dtype=torch.int64)
                    max_pos = torch.full((2 * self.n_games,), -1, dtype=torch.int64)
                    max_pos.scatter_reduce_(0, orow[valid_o], pos_o[valid_o], reduce="amax", include_self=True)
                    has_o = max_pos >= 0
                    self._last_chunk_idx[has_o] = 0
                    self._last_row_pos[has_o] = max_pos[has_o]
        else:
            self.base_seq = int(self.game_seq.min().item())
            if self.collect_luck:
                self._last_chunk_idx.fill_(-1)
                self._last_row_pos.fill_(-1)

        done_out_t = torch.tensor(self.done_outcome, dtype=torch.int8)
        done_cap_t = torch.tensor(self.done_capped, dtype=torch.bool)
        self.done_seq.clear()
        self.done_outcome.clear()
        self.done_capped.clear()
        self.drop_seq.clear()
        self.n_capped = 0

        if not bool(is_done.any()):
            return {}

        fin_idx = torch.nonzero(is_done, as_tuple=False).squeeze(1)
        fin_d = d_idx[fin_idx].long()
        fin_p = c_p[fin_idx].long()
        fin_tid = (fin_d << 1) | fin_p

        # Stable argsort groups by (done_game, player) while preserving exact chronological turn order!
        order = torch.argsort(fin_tid, stable=True)
        sel = fin_idx[order]
        tid_sorted = fin_tid[order]

        uniq_tid, lengths = torch.unique_consecutive(tid_sorted, return_counts=True)
        starts = torch.cumsum(lengths, dim=0) - lengths
        done_g = uniq_tid >> 1
        done_p = uniq_tid & 1
        rewards = torch.where(done_p == 0, done_out_t[done_g], -done_out_t[done_g])
        truncated = done_cap_t[done_g] if self.at_cap == "bootstrap" else torch.zeros_like(done_g, dtype=torch.bool)

        out = {k: cat[k][sel] for k in self.COLS if k not in ("traj_key", "step_id")}
        if self.track_opp_step:
            d_sel = fin_d[order]
            p_sel = fin_p[order]
            s_sel = cat["step_id"][sel]
            my_key = (d_sel << 33) | (s_sel << 1) | p_sel
            opp_key = my_key ^ 1
            ks, k_ord = torch.sort(my_key)
            pos = torch.searchsorted(ks, opp_key).clamp_max(ks.numel() - 1)
            hit = ks[pos] == opp_key
            out["opp_idx"] = torch.where(hit, k_ord[pos], torch.full_like(pos, -1))
        out["start"] = starts
        out["length"] = lengths
        out["reward"] = rewards
        out["truncated"] = truncated
        return out


class CompleteGameCollector:
    """Exact oak-style double-buffered libpkrl collector: runs until `games_per_iter` complete games finish.

    Optionally maintains per-lane recurrent history GRU hidden states (`cfg.hist_gru_d > 0`) and
    Prioritized Level Replay (PLR) middlegame starting-state archives (`midgame_reset_frac > 0`).
    """

    def __init__(
        self,
        envs,
        device: torch.device,
        cfg: OakRby5Config,
        *,
        act_full_fn=None,
        act_pol_fn=None,
        at_cap: str = "draw",
        max_turns: int = 300,
        team_exp3: TeamExp3 | None = None,
        exp3_env_indices: set[int] | None = None,
        mut_exp3: TeamExp3 | None = None,
        mut_exp3_env_idx: int = -1,
        mut_exp3_above_median: bool = False,
        mut_exp3_warmup_rounds: int = 16000,
        eg_rescore: int = 0,
        ovo_per_step: int = 0,
        midgame_reset_frac: float = 0.0,
        midgame_cap: int = 4096,
        midgame_beta: float = 1.0,
        midgame_rho: float = 0.10,
        midgame_min_turn: int = 8,
        midgame_min_alive: int = 2,
        midgame_max_alive: int = 10,
        collect_priv: bool = False,
        collect_luck: bool = False,
        vine_pairs_per_sweep: int = 0,
        vine_every_turns: int = 6,
        vine_horizon: int = 8,
        vine_max_pairs_per_iter: int = 0,
        vine_min_z_neq: float = 0.05,
        seed: int = 0,
    ):
        self.envs = list(envs)
        self.device = device
        self.cfg = cfg
        self.hist_d = int(cfg.hist_gru_d) + int(getattr(cfg, "post_mem_d", 0))
        self.collect_priv = bool(collect_priv)
        self.collect_luck = bool(collect_luck)
        self.vine_pairs_per_sweep = max(0, int(vine_pairs_per_sweep))
        self.vine_every_turns = max(1, int(vine_every_turns))
        self.vine_horizon = max(1, int(vine_horizon))
        self.vine_max_pairs_per_iter = max(0, int(vine_max_pairs_per_iter))
        self.vine_min_z_neq = float(vine_min_z_neq)
        self.act_full_fn = act_full_fn or (_act_v13_full_rec if self.hist_d > 0 else _act_v13_full)
        self.act_pol_fn = act_pol_fn or (_act_v13_pol_rec if self.hist_d > 0 else _act_v13_pol)
        self.team_exp3 = team_exp3
        self.exp3_env_indices = set(range(len(self.envs))) if exp3_env_indices is None else set(exp3_env_indices)
        self.mut_exp3 = mut_exp3
        self.mut_exp3_env_idx = int(mut_exp3_env_idx)
        self.mut_exp3_above_median = bool(mut_exp3_above_median)
        self.mut_exp3_warmup_rounds = int(mut_exp3_warmup_rounds)
        self.mut_active_n = mut_exp3.k if mut_exp3 is not None else 0
        self.eg_rescore = int(eg_rescore)
        self.ovo_per_lane = max(1, int(ovo_per_step) // max(len(self.envs), 1)) if (self.eg_rescore > 0 and ovo_per_step > 0) else 0
        self.midgame_reset_frac = float(midgame_reset_frac)

        self.rows = [(sum(e.rows for e in self.envs[:i]), sum(e.rows for e in self.envs[:i + 1])) for i in range(len(self.envs))]
        self.gm = [(r0 // 2, r1 // 2) for r0, r1 in self.rows]
        self.R = self.rows[-1][1]
        self.G = self.R // 2
        self.workers = [_LaneWorker(e) for e in self.envs]
        self.obs = [e.reset() for e in self.envs]
        self.buf = CompleteGameBuffer(
            self.G, at_cap=at_cap, max_turns=max_turns, hist_d=self.hist_d,
            track_opp_step=bool(getattr(cfg, "jepa_stochastic", False)),
            collect_priv=self.collect_priv,
            collect_luck=self.collect_luck,
        )
        self._pending = [False] * len(self.envs)
        self._prev_turn = [o["turn"].clone() for o in self.obs]
        self._start_turn = [torch.where(o["turn"] <= 1, torch.zeros_like(o["turn"]), o["turn"]) for o in self.obs]
        self._pending_eg: list[tuple[dict[str, torch.Tensor], torch.Tensor] | None] = [None] * len(self.envs)
        self.h = [torch.zeros((e.rows, self.hist_d), dtype=torch.float32, device=device) for e in self.envs] if self.hist_d > 0 else None
        self.h_opp = [torch.zeros((e.rows, self.hist_d), dtype=torch.float32, device=device) for e in self.envs] if self.hist_d > 0 else None
        self._pool_dirty = [torch.zeros(g1 - g0, dtype=torch.bool) for (g0, g1) in self.gm]
        self._has_run = False
        self._plr_rng = np.random.default_rng(int(seed) + 314159)
        if self.midgame_reset_frac > 0.0:
            self.plr_archives = [
                PLRMidgameArchive(
                    e,
                    cap=midgame_cap,
                    hist_d=self.hist_d,
                    beta=midgame_beta,
                    rho=midgame_rho,
                    min_turn=midgame_min_turn,
                    min_alive_each=midgame_min_alive,
                    max_alive_total=midgame_max_alive,
                )
                for e in self.envs
            ]
        else:
            self.plr_archives = None

    def close(self) -> None:
        for w in self.workers:
            w.close()
        for e in self.envs:
            e.close()

    def on_pool_switch(self) -> None:
        """Reset opponent GRU state and mark in-flight pool games dirty so carry-over finishes don't pollute PFSP."""
        if self.h_opp is not None:
            for ho in self.h_opp:
                ho.zero_()
        if self._has_run:
            for i, raw in enumerate(self.obs):
                # Freshly reset slots (first=1) start 100% clean vs the new opponent; mid-game slots are carry-overs.
                in_flight = ~(raw["first"][0::2].bool())
                self._pool_dirty[i].copy_(in_flight)

    def _sync_team_weights(self) -> None:
        if self.team_exp3 is not None:
            probs = self.team_exp3.probs()
            for i, e in enumerate(self.envs):
                if i in self.exp3_env_indices:
                    e.set_team_weights(probs)
        if self.mut_exp3 is not None and 0 <= self.mut_exp3_env_idx < len(self.envs):
            m_probs, m_act = _mut_exp3_probs(
                self.mut_exp3,
                above_median=self.mut_exp3_above_median,
                warmup_rounds=self.mut_exp3_warmup_rounds,
            )
            self.mut_active_n = m_act
            self.envs[self.mut_exp3_env_idx].set_team_weights(m_probs)

    @torch.no_grad()
    def run(
        self,
        model: OakRby5Model,
        amp: bool,
        gen: torch.Generator,
        *,
        games_per_iter: int,
        pool_opp: OakRby5Model | None = None,
        pool_frac: float = 0.0,
        priv_critic=None,
    ) -> tuple[dict[str, torch.Tensor], dict]:
        model.eval()
        if pool_opp is not None:
            pool_opp.eval()
        self._sync_team_weights()

        lane_pool_g = [
            max(0, min((g1 - g0), round((g1 - g0) * pool_frac))) if (pool_opp is not None and pool_frac > 0.0) else 0
            for (g0, g1) in self.gm
        ]
        lane_is_opp_h = []
        lane_opp_idx_d = []
        for i, (r0, r1) in enumerate(self.rows):
            n_rows = r1 - r0
            m_h = torch.zeros(n_rows, dtype=torch.bool)
            pg = lane_pool_g[i]
            if pg > 0:
                m_h[1 : 2 * pg : 2] = True
                opp_i = torch.arange(1, 2 * pg, 2, dtype=torch.long, device=self.device)
            else:
                opp_i = None
            lane_is_opp_h.append(m_h)
            lane_opp_idx_d.append(opp_i)

        total_ended = 0
        total_restored = 0
        pool_wins = 0.0
        pool_games = 0
        turns_run = 0
        vine_chunks: list[dict[str, torch.Tensor]] = []
        vine_pairs_total = 0
        vine_term_total = 0
        team_ids_list, team_probs_list, team_out_list = [], [], []
        mut_ids_list, mut_probs_list, mut_out_list = [], [], []

        def _to(x: torch.Tensor) -> torch.Tensor:
            return x.clone() if self.device.type == "cpu" else x.to(self.device, non_blocking=True)

        def _finish_pending(i: int) -> None:
            nonlocal total_ended, total_restored, pool_wins, pool_games
            (_, _), (g0, g1) = self.rows[i], self.gm[i]
            pg = lane_pool_g[i]
            res = self.workers[i].wait()
            self._pending[i] = False
            if self.collect_luck:
                self.buf.add_step_luck(g0, g1, self.envs[i].read_step_luck())
            if res is not None and self._pending_eg[i] is not None:
                eg_rows, eg_vals = res
                if eg_rows.numel() > 0:
                    chunk_eg, row_map = self._pending_eg[i]
                    pos = row_map[eg_rows.long()]
                    ok = pos >= 0
                    if bool(ok.any()):
                        chunk_eg["eg_val"][pos[ok]] = eg_vals[ok].float()
                        chunk_eg["eg_ok"][pos[ok]] = True
            self._pending_eg[i] = None
            raw_p = self.obs[i]
            ended_h = raw_p["ended"].bool()
            out_h = raw_p["outcome"]
            n_end = self.buf.end_games(g0, ended_h, out_h, self._prev_turn[i], self._start_turn[i])
            total_ended += n_end
            if pg > 0 and n_end > 0:
                pe = ended_h[:pg]
                if bool(pe.any()):
                    dirty_i = self._pool_dirty[i][:pg]
                    clean_pe = pe & (~dirty_i)
                    if bool(clean_pe.any()):
                        po = out_h[:pg][clean_pe].float()  # learner is P1 -> +1 win, 0 draw, -1 loss
                        pool_wins += float((0.5 * (po + 1.0)).sum())
                        pool_games += int(clean_pe.sum())
                    # Ended games auto-reset to turn 0, so the next game in each ended slot is 100% clean.
                    dirty_i[pe] = False
            if self.team_exp3 is not None and i in self.exp3_env_indices and n_end > 0:
                # Keep TeamExp3 unbiased by updating strictly on symmetric self-play games (g >= pg)
                ended_sp = ended_h.clone()
                if pg > 0:
                    ended_sp[:pg] = False
                if bool(ended_sp.any()):
                    et, ep = self.envs[i].read_ended_teams()
                    team_ids_list.append(et[ended_sp].clone())
                    team_probs_list.append(ep[ended_sp].clone())
                    team_out_list.append(out_h[ended_sp].clone())
            if self.mut_exp3 is not None and i == self.mut_exp3_env_idx and n_end > 0:
                ended_sp = ended_h.clone()
                if pg > 0:
                    ended_sp[:pg] = False
                if bool(ended_sp.any()):
                    et, ep = self.envs[i].read_ended_teams()
                    mut_ids_list.append(et[ended_sp].clone())
                    mut_probs_list.append(ep[ended_sp].clone())
                    mut_out_list.append(out_h[ended_sp].clone())
            if self.plr_archives is not None and n_end > 0:
                total_restored += self.plr_archives[i].maybe_restore_ended(
                    self.envs[i], ended_h, self.midgame_reset_frac,
                    self.h[i] if self.h is not None else None, self._plr_rng,
                    min_game=pg,
                )
            if n_end > 0:
                # Fresh games start at start_turn=0 (turn==1); PLR-restored games start at start_turn=battle.turn
                new_t = raw_p["turn"]
                new_st = torch.where(new_t <= 1, torch.zeros_like(new_t), new_t)
                self._start_turn[i] = torch.where(ended_h, new_st, self._start_turn[i])

        while self.buf.n_done < games_per_iter:
            turns_run += 1
            for i, _ in enumerate(self.envs):
                (_, _), (g0, g1) = self.rows[i], self.gm[i]
                pg = lane_pool_g[i]
                if self._pending[i]:
                    _finish_pending(i)

                raw = self.obs[i]
                ids_h = raw["ids"]
                floats_h = raw["floats"]
                legal_h = raw["legal"]
                valid_h = raw["valid"].bool()
                forced_h = raw["forced"].bool()

                ids = _to(ids_h)
                floats = _to(floats_h)
                legal_u8 = _to(legal_h)
                valid = _to(valid_h)
                legal_s = legal_u8.clone()
                legal_s[~valid, 0] = 1
                legal_b = legal_s > 0

                h_prev = None
                first = _to(raw["first"]).bool() & valid if self.hist_d > 0 else None
                upd_h = (valid & (~_to(forced_h))) if self.hist_d > 0 else None
                if self.hist_d > 0:
                    h_prev = torch.where(first[:, None], torch.zeros_like(self.h[i]), self.h[i])
                    out = self.act_full_fn(model, ids, floats, legal_s, h_prev, amp)
                    if model.cfg.q_head:
                        logits, val_logits, q_all, h_new = out
                    else:
                        logits, val_logits, h_new = out
                        q_all = None
                    # Advance hist_gru strictly on non-forced decisions so acting matches BPTT & eval 100%!
                    self.h[i] = torch.where(upd_h[:, None], h_new.float(), h_prev)
                else:
                    out = self.act_full_fn(model, ids, floats, legal_s, amp)
                    if model.cfg.q_head:
                        logits, val_logits, q_all = out
                    else:
                        logits, val_logits = out
                        q_all = None

                logits_f = logits.float()
                val_f = val_logits.float()
                bad = torch.isnan(logits_f).any(-1) | ~torch.isfinite(logits_f).any(-1) | ~torch.isfinite(val_f).all(-1)
                logits_f = torch.where(bad[:, None], torch.where(legal_b, 0.0, NEG_LOGIT), logits_f)
                val_f = torch.where(bad[:, None], torch.zeros_like(val_f), val_f)

                _, safe_logp, probs_a = _safe_policy_probs(logits_f, legal_b)
                v_probs = torch.softmax(val_f, dim=-1)

                if q_all is not None:
                    q_p = torch.sigmoid(q_all.float())
                    q_exp = (probs_a * q_p).sum(dim=-1)
                    q_sp = 2.0 * (probs_a * (q_p - q_exp.unsqueeze(-1)).abs()).sum(dim=-1)
                else:
                    q_p = None
                    q_exp = 0.5 * (v_probs[:, 0] - v_probs[:, 1] + 1.0)
                    q_sp = torch.zeros_like(q_exp)

                action = torch.multinomial(probs_a.clamp_min(1e-12), 1, generator=gen).squeeze(-1)
                q_pick = q_p.gather(1, action.unsqueeze(1)).squeeze(1) if q_p is not None else q_exp

                # Historical self-play opponent pool acts on P2 of games 0..pg-1 (separate GRU state, never recorded)
                opp_idx = lane_opp_idx_d[i]
                if pool_opp is not None and opp_idx is not None:
                    if self.hist_d > 0:
                        ho_prev = torch.where(first[opp_idx][:, None], torch.zeros_like(self.h_opp[i][opp_idx]), self.h_opp[i][opp_idx])
                        opp_lg, ho_new = self.act_pol_fn(pool_opp, ids[opp_idx], floats[opp_idx], legal_s[opp_idx], ho_prev, amp)
                        self.h_opp[i][opp_idx] = torch.where(upd_h[opp_idx][:, None], ho_new.float(), ho_prev)
                    else:
                        opp_lg = self.act_pol_fn(pool_opp, ids[opp_idx], floats[opp_idx], legal_s[opp_idx], amp)
                    opp_lg = opp_lg.float()
                    opp_leg = legal_b[opp_idx]
                    bad_o = torch.isnan(opp_lg).any(-1) | ~torch.isfinite(opp_lg).any(-1)
                    opp_lg = torch.where(bad_o[:, None], torch.where(opp_leg, 0.0, NEG_LOGIT), opp_lg)
                    _, _, opp_p = _safe_policy_probs(opp_lg, opp_leg)
                    opp_act = torch.multinomial(opp_p.clamp_min(1e-12), 1, generator=gen).squeeze(-1)
                    action = action.clone()
                    action[opp_idx] = opp_act

                # Pack all per-row scalar/small outputs into ONE single D2H transfer (1 sync instead of 8!)
                packed_cpu = torch.cat(
                    [safe_logp, v_probs, q_exp.unsqueeze(1), q_pick.unsqueeze(1), q_sp.unsqueeze(1), action.float().unsqueeze(1)],
                    dim=-1,
                ).cpu()
                v_probs_cpu = packed_cpu[:, 9:12]
                act_host = packed_cpu[:, 15].to(torch.uint8)

                # Record ONLY learner decision points (valid & ~forced & ~is_opp) before submitting env.step()
                keep_h = valid_h & (~forced_h) & (~lane_is_opp_h[i])
                h_prev_cpu = h_prev.half().cpu() if (h_prev is not None and (bool(keep_h.any()) or self.plr_archives is not None)) else None

                # PLR middlegame archive: save live self-play states (`g >= pg`) + exact pre-step h_prev (zero extra sync!)
                if self.plr_archives is not None:
                    self.plr_archives[i].record_candidates(
                        self.envs[i], raw, v_probs_cpu,
                        h_prev_cpu,
                        self._plr_rng,
                        min_game=pg,
                    )

                if bool(keep_h.any()):
                    k_idx_h = torch.nonzero(keep_h, as_tuple=False).squeeze(1)
                    pk = packed_cpu[k_idx_h]
                    chunk_ref = self.buf.add_step(
                        g0, g1, keep_h,
                        ids_h[k_idx_h].clone(),
                        floats_h[k_idx_h].half().clone(),
                        legal_h[k_idx_h].clone(),
                        act_host[k_idx_h].to(torch.int16),
                        pk[:, 0:9].contiguous(),
                        pk[:, 9:12].half(),
                        pk[:, 12].contiguous(),
                        pk[:, 13].contiguous(),
                        pk[:, 14].contiguous(),
                        h_prev=h_prev_cpu[k_idx_h] if h_prev_cpu is not None else None,
                        priv_ids=raw["priv_ids"][k_idx_h].clone() if self.collect_priv else None,
                        priv_floats=raw["priv_floats"][k_idx_h].half().clone() if self.collect_priv else None,
                    )
                    if self.ovo_per_lane > 0 and chunk_ref is not None:
                        row_map = torch.full((keep_h.numel(),), -1, dtype=torch.int32)
                        row_map[k_idx_h] = torch.arange(k_idx_h.numel(), dtype=torch.int32)
                        self._pending_eg[i] = (chunk_ref, row_map)
                    else:
                        self._pending_eg[i] = None
                else:
                    self._pending_eg[i] = None

                # Optional TRPO "Vine" CRN counterfactual sweep while lane `i` is paused before env.step()
                if (
                    self.vine_pairs_per_sweep > 0
                    and vine_pairs_total < self.vine_max_pairs_per_iter
                    and (turns_run % self.vine_every_turns == 0)
                ):
                    rem_v = self.vine_max_pairs_per_iter - vine_pairs_total
                    vc = run_vine_sweep(
                        self.envs[i],
                        raw,
                        probs_a,
                        safe_logp,
                        action,
                        h_prev,
                        self.h[i] if self.h is not None else None,
                        model,
                        self.act_full_fn,
                        amp,
                        gen,
                        max_pairs=min(self.vine_pairs_per_sweep, rem_v),
                        horizon=self.vine_horizon,
                        min_game=pg,
                        min_z_neq=self.vine_min_z_neq,
                        priv_critic=priv_critic,
                    )
                    if vc is not None:
                        vine_chunks.append(vc)
                        vine_pairs_total += int(vc["n_pairs"].item())
                        vine_term_total += int(vc["n_term"].item())

                self._prev_turn[i].copy_(raw["turn"])
                pre_fn = (
                    (lambda e=self.envs[i], m=self.ovo_per_lane, nb=self.eg_rescore: e.rescore_1v1(m, nb))
                    if self.ovo_per_lane > 0
                    else None
                )
                self.workers[i].submit(act_host, pre=pre_fn)
                self._pending[i] = True

        # Drain pending lane steps cleanly so obs buffers are synced before returning
        for i in range(len(self.envs)):
            if self._pending[i]:
                _finish_pending(i)
        self._has_run = True

        if self.team_exp3 is not None and team_out_list:
            self.team_exp3.update(
                torch.cat(team_ids_list, dim=0),
                torch.cat(team_probs_list, dim=0),
                torch.cat(team_out_list, dim=0),
            )
        if self.mut_exp3 is not None and mut_out_list:
            self.mut_exp3.update(
                torch.cat(mut_ids_list, dim=0),
                torch.cat(mut_probs_list, dim=0),
                torch.cat(mut_out_list, dim=0),
            )

        n_capped = int(self.buf.n_capped)
        data = self.buf.take()
        if vine_chunks and data:
            v_keys = ("ids", "floats", "legal", "action", "safe_logp", "adv", "row_w") + (
                ("h_prev",) if (self.hist_d > 0 and "h_prev" in vine_chunks[0]) else ()
            )
            data["vine"] = {k: torch.cat([c[k] for c in vine_chunks], dim=0) for k in v_keys}
        plr_size = sum(a.size for a in self.plr_archives) if self.plr_archives is not None else 0
        plr_mean_s = (
            float(np.mean([a.scores[:a.size].mean() for a in self.plr_archives if a.size > 0]))
            if (self.plr_archives is not None and plr_size > 0)
            else 0.0
        )
        stats = {
            "games": total_ended, "capped": n_capped, "turns": turns_run, "pool_wins": pool_wins, "pool_games": pool_games,
            "plr_size": plr_size, "plr_restored": total_restored, "plr_mean_s": plr_mean_s,
            "vine_pairs": vine_pairs_total, "vine_term": vine_term_total,
        }
        return data, stats


class DistillCollectorV13:
    """Fast 2-lane libpkrl collector for Stage 0 distillation into OakRby5Model (supports base, v11, or v13 teachers)."""

    def __init__(
        self,
        envs,
        device: torch.device,
        teacher,
        turns: int,
        *,
        collect_priv: bool = True,
        collect_soft: bool = False,
        teacher_fn=None,
        student_pol_fn=None,
    ):
        self.envs = list(envs)
        self.device = device
        self.turns = turns
        self.collect_priv = collect_priv
        self.collect_soft = collect_soft
        t_arch = getattr(teacher.cfg, "arch", "")
        self.teacher_hist_d = int(getattr(teacher.cfg, "hist_gru_d", 0)) + int(getattr(teacher.cfg, "post_mem_d", 0))
        self.teacher_is_modern = t_arch in ("loxias", "oak_rby5", "oak_nano", "oak_perceiver")
        self.teacher_stateless = self.teacher_is_modern and (self.teacher_hist_d == 0)
        self.teacher_fn = teacher_fn or _distill_teacher_stateless
        self.student_pol_fn = student_pol_fn or _act_v13_pol

        e0 = self.envs[0]
        self.rows = [(sum(e.rows for e in self.envs[:i]), sum(e.rows for e in self.envs[:i + 1])) for i in range(len(self.envs))]
        self.gm = [(r0 // 2, r1 // 2) for r0, r1 in self.rows]
        R, G = self.rows[-1][1], self.rows[-1][1] // 2
        self.R, self.G = R, G
        self.workers = [_LaneWorker(e) for e in self.envs]
        self.obs = [e.reset() for e in self.envs]
        if self.teacher_hist_d > 0:
            self.h_t = torch.zeros(R, self.teacher_hist_d, device=device)
        elif not self.teacher_stateless:
            self.h_t = torch.zeros(R, teacher.cfg.d, device=device)
        else:
            self.h_t = None

        T = turns
        self.buf = {
            "ids": torch.zeros(T, R, e0.IDS, dtype=torch.int16, device=device),
            "floats": torch.zeros(T, R, e0.FLOATS, dtype=torch.float16, device=device),
            "legal": torch.zeros(T, R, e0.SLOTS, dtype=torch.uint8, device=device),
            "valid": torch.zeros(T, R, dtype=torch.bool, device=device),
            "forced": torch.zeros(T, R, dtype=torch.bool, device=device),
            "first": torch.zeros(T, R, dtype=torch.bool, device=device),
            "ended": torch.zeros(T, G, dtype=torch.bool, device=device),
            "outcome": torch.zeros(T, G, dtype=torch.int8, device=device),
            "t_safe_logp": torch.zeros(T, R, e0.SLOTS, dtype=torch.float32, device=device),
            "t_probs": torch.zeros(T, R, 3, dtype=torch.float16, device=device),
        }
        if collect_soft:
            self.buf["t_soft_logp"] = torch.zeros(T, R, e0.SLOTS, dtype=torch.float16, device=device)
        if collect_priv:
            self.buf["priv_ids"] = torch.zeros(T, R, e0.PRIV_IDS, dtype=torch.int16, device=device)
            self.buf["priv_floats"] = torch.zeros(T, R, e0.PRIV_FLOATS, dtype=torch.float16, device=device)
        self._ended = torch.zeros(T, G, dtype=torch.bool)
        self._outcome = torch.zeros(T, G, dtype=torch.int8)

    def close(self) -> None:
        for w in self.workers:
            w.close()
        for e in self.envs:
            e.close()

    @torch.no_grad()
    def run(
        self,
        teacher,
        student: OakRby5Model,
        amp: bool,
        gen: torch.Generator,
        *,
        dagger_prob: float = 0.0,
        teacher_temp: float = 1.25,
        target_temp: float = 1.5,
        soft_temp: float = 2.0,
    ) -> tuple[dict, int]:
        teacher.eval()
        student.eval()
        b = self.buf
        n_stu_lane = [
            2 * max(1, min((r1 - r0) // 2, round(((r1 - r0) // 2) * dagger_prob))) if dagger_prob > 0.0 else 0
            for (r0, r1) in self.rows
        ]
        total_games = 0

        def _to(x: torch.Tensor) -> torch.Tensor:
            return x.clone() if self.device.type == "cpu" else x.to(self.device, non_blocking=True)

        for t in range(self.turns):
            for i, _ in enumerate(self.envs):
                (r0, r1), (g0, g1) = self.rows[i], self.gm[i]
                if t > 0:
                    self.workers[i].wait()
                    eh = self.obs[i]["ended"].bool()
                    self._ended[t - 1, g0:g1] = eh
                    self._outcome[t - 1, g0:g1] = self.obs[i]["outcome"]
                    total_games += int(eh.sum())

                raw = self.obs[i]
                ids = _to(raw["ids"])
                floats = _to(raw["floats"])
                legal_u8 = _to(raw["legal"])
                valid = _to(raw["valid"]).bool()
                forced = _to(raw["forced"]).bool()
                first = _to(raw["first"]).bool() & valid

                legal_s = legal_u8.clone()
                legal_s[~valid, 0] = 1
                legal_b = legal_s > 0

                if self.teacher_stateless:
                    tl, tv = self.teacher_fn(teacher, ids, floats, legal_s, amp)
                elif self.teacher_hist_d > 0:
                    with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=amp):
                        ht_prev = torch.where(first[:, None], torch.zeros_like(self.h_t[r0:r1]), self.h_t[r0:r1])
                        tl, tv, ht_new = teacher(
                            ids, floats.bfloat16() if amp else floats, legal_s,
                            h_in=ht_prev, seq_len=1, return_h=True, hard_mask=False,
                        )
                        self.h_t[r0:r1] = torch.where((valid & (~forced))[:, None], ht_new.float(), ht_prev)
                else:
                    with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=amp):
                        ev, nev = trim_events(_to(raw["events"]), _to(raw["n_events"]))
                        ht_prev = torch.where(first[:, None], torch.zeros_like(self.h_t[r0:r1]), self.h_t[r0:r1])
                        tl, tv, ht_new = teacher.step(ids, floats, ev, nev, legal_s, ht_prev)
                        self.h_t[r0:r1] = torch.where(valid[:, None], ht_new.float(), ht_prev)

                tl, tv = tl.float(), tv.float()
                bad_t = torch.isnan(tl).any(-1) | ~torch.isfinite(tl).any(-1) | ~torch.isfinite(tv).all(-1)
                tl = torch.where(bad_t[:, None], torch.where(legal_b, 0.0, NEG_LOGIT), tl)
                tv = torch.where(bad_t[:, None], torch.zeros_like(tv), tv)

                tl_tgt = (tl / target_temp) if (target_temp > 0.0 and target_temp != 1.0) else tl
                _, t_safe_logp, _ = _safe_policy_probs(tl_tgt, legal_b)
                t_probs = torch.softmax(tv, dim=-1)
                if self.collect_soft:
                    tl_soft = (tl / soft_temp) if (soft_temp > 0.0 and soft_temp != 1.0) else tl
                    _, t_soft_slp, _ = _safe_policy_probs(tl_soft, legal_b)

                tl_act = (tl / teacher_temp) if (teacher_temp > 0.0 and teacher_temp != 1.0) else tl
                ns = n_stu_lane[i]
                if ns > 0:
                    sl_sub = self.student_pol_fn(student, ids[:ns], floats[:ns], legal_s[:ns], amp).float()
                    act_logits = torch.cat([sl_sub, tl_act[ns:]], dim=0) if ns < tl_act.shape[0] else sl_sub
                else:
                    act_logits = tl_act
                bad_a = torch.isnan(act_logits).any(-1) | ~torch.isfinite(act_logits).any(-1)
                act_logits = torch.where(bad_a[:, None], torch.where(legal_b, 0.0, NEG_LOGIT), act_logits)
                _, _, act_p = _safe_policy_probs(act_logits, legal_b)
                action = torch.multinomial(act_p.clamp_min(1e-12), 1, generator=gen).squeeze(-1)

                priv_ids_t = _to(raw["priv_ids"]) if self.collect_priv else None
                priv_fl_t = _to(raw["priv_floats"]).half() if self.collect_priv else None

                self.workers[i].submit(action.to(torch.uint8).cpu())
                b["ids"][t, r0:r1] = ids
                b["floats"][t, r0:r1] = floats.half()
                b["legal"][t, r0:r1] = legal_u8
                b["valid"][t, r0:r1] = valid
                b["forced"][t, r0:r1] = forced
                b["first"][t, r0:r1] = first
                b["t_safe_logp"][t, r0:r1] = t_safe_logp
                b["t_probs"][t, r0:r1] = t_probs.half()
                if self.collect_soft:
                    b["t_soft_logp"][t, r0:r1] = t_soft_slp.half()
                if self.collect_priv:
                    b["priv_ids"][t, r0:r1] = priv_ids_t
                    b["priv_floats"][t, r0:r1] = priv_fl_t

        for i in range(len(self.envs)):
            g0, g1 = self.gm[i]
            self.workers[i].wait()
            eh = self.obs[i]["ended"].bool()
            self._ended[self.turns - 1, g0:g1] = eh
            self._outcome[self.turns - 1, g0:g1] = self.obs[i]["outcome"]
            total_games += int(eh.sum())
        b["ended"].copy_(self._ended)
        b["outcome"].copy_(self._outcome)
        return b, total_games


# --------------------------------------------------------------------------- #
# Utilities: Atomic Checkpoints, EMA, Optimizer, Eval
# --------------------------------------------------------------------------- #

def atomic_save(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        torch.save(obj, tmp)
        os.replace(tmp, path)
    except BaseException:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
        raise


@torch.no_grad()
def update_ema(ema: OakRby5Model, model: OakRby5Model, decay: float) -> None:
    e_params = [p for p in ema.parameters()]
    m_params = [p.detach() for p in model.parameters()]
    torch._foreach_mul_(e_params, float(decay))
    torch._foreach_add_(e_params, m_params, alpha=1.0 - float(decay))


_NEW_MEM_PREFIXES = ("mem_", "role_mem", "belief_")


def make_optimizer(
    model: OakRby5Model,
    *,
    kind: str = "adamw",
    lr: float = 3e-4,
    weight_decay: float = 0.0,
    muon_lr_ratio: float = 0.5,
    new_param_lr_mult: float = 1.0,
    device: torch.device,
):
    if kind == "muon":
        groups = split_muon_param_groups(model, lr=lr, muon_lr_ratio=muon_lr_ratio, weight_decay=weight_decay)
        return MuonAdamW(groups)
    use_fused = device.type == "cuda"
    if float(new_param_lr_mult) != 1.0 or getattr(model.cfg, "post_mem_d", 0) > 0:
        base_p, new_p = [], []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if name.startswith(_NEW_MEM_PREFIXES):
                new_p.append(p)
            else:
                base_p.append(p)
        if new_p:
            groups = [
                {"params": base_p, "lr": lr, "weight_decay": weight_decay, "group_role": "base"},
                {"params": new_p, "lr": lr * float(new_param_lr_mult), "weight_decay": weight_decay, "group_role": "new_mem"},
            ]
            return torch.optim.AdamW(groups, lr=lr, weight_decay=weight_decay, fused=use_fused)
    return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay, fused=use_fused)


def set_opt_lr(opt, lr: float, kind: str, *, new_mult: float = 1.0, freeze_base: bool = False) -> None:
    if kind == "muon":
        set_optimizer_lr(opt, lr)
    else:
        for g in opt.param_groups:
            role = g.get("group_role", "base")
            if role == "new_mem":
                g["lr"] = lr * float(new_mult)
            else:
                g["lr"] = 0.0 if freeze_base else lr


def _load_eval_opponents(specs: list[str], device: torch.device, out_dir: Path | None = None) -> list[tuple[str, object]]:
    out = []
    for spec in specs:
        if "=" in spec:
            name, rest = spec.split("=", 1)
        else:
            name, rest = Path(spec.split(":")[-1]).stem, spec
        # Check underlying checkpoint file exists; skip gracefully if optional (e.g., v11 on a fresh machine)
        path_part = rest.split("@", 1)[0]
        ckpt_path = path_part.split(":", 1)[1] if ":" in path_part else path_part
        if not os.path.exists(ckpt_path):
            if out_dir is not None:
                log(out_dir, f"eval opponent '{name}' skipped (checkpoint not found: {ckpt_path})")
            continue
        out.append((name, evalmod.make_player(rest, device)))
    return out


def run_eval_suite(
    ema: OakRby5Model,
    opponents: list[tuple[str, object]],
    *,
    iteration: int,
    games: int,
    tables: str,
    teams: tuple[str, ...],
    shares: tuple[float, ...],
    threads: int,
    device: torch.device,
    amp: bool,
    eval_jsonl: Path,
    out_dir: Path,
    temps: tuple[float, ...] = (1.0, 0.0),
) -> dict[str, float]:
    ema.eval()
    cand = evalmod.SelfPlayPlayer(ema)
    summary = {}
    for name, opp in opponents:
        for temp in temps:
            r = evalmod.play(
                cand, opp, games=games, tables=tables, teams=teams, shares=shares,
                threads=threads, seed=12345 + int(temp * 100), temperature=temp, device=device, amp=amp,
            )
            t_lbl = "T=0" if temp <= 0 else f"T={temp:g}"
            msg = (
                f"eval iter {iteration} {t_lbl} vs {name}: "
                f"{100.0 * r['score']:.1f}% ± {100.0 * r['se']:.1f} "
                f"({r['wins']}-{r['losses']}-{r['ties']} of {r['games']}, {r['seconds']:.1f} s)"
            )
            log(out_dir, msg)
            summary[f"{name}_{t_lbl}"] = float(r["score"])
            with eval_jsonl.open("a") as f:
                f.write(json.dumps({"iteration": iteration, "opponent": name, **r}) + "\n")
    return summary


# --------------------------------------------------------------------------- #
# Stage 0: Distillation Loop
# --------------------------------------------------------------------------- #

def run_distill(args, cfg: OakRby5Config, out_dir: Path, device: torch.device, amp: bool) -> None:
    eval_jsonl = out_dir / "eval.jsonl"
    teams, shares = parse_team_mix(args.teams_a, args.teams_b, args.teams_c, args.shares)

    teacher, teacher_player = _load_distill_teacher(args.teacher, device)
    student = build_v13_model(cfg).to(device)
    ema = build_v13_model(cfg).to(device).eval().requires_grad_(False)
    ema.load_state_dict(student.state_dict())

    opt = make_optimizer(
        student, kind=args.optimizer, lr=args.distill_lr, weight_decay=0.0,
        muon_lr_ratio=args.muon_lr_ratio, device=device,
    )

    start_it = 0
    seen = 0
    total_games = 0
    best_score = -1.0
    gate_hits = 0
    latest_path = out_dir / "latest.pt"
    if latest_path.exists():
        ck = torch.load(latest_path, map_location="cpu", weights_only=False)
        student.load_state_dict(ck["model"])
        ema.load_state_dict(ck.get("ema", ck["model"]))
        if "opt" in ck:
            try:
                opt.load_state_dict(ck["opt"])
            except Exception:
                pass
        st = ck.get("state", {})
        start_it = int(st.get("iteration", 0))
        seen = int(st.get("seen", 0))
        total_games = int(st.get("games", 0))
        best_score = float(st.get("best_score", -1.0))
        gate_hits = int(st.get("gate_hits", 0))
        log(out_dir, f"resumed v13 distill at iter {start_it} (seen {seen:,}, best {100*max(best_score,0):.1f}%)")

    do_compile = (args.compile == "on") or (args.compile == "auto" and device.type == "cuda")
    teacher_fn = _distill_teacher_stateless
    student_pol_fn = _act_v13_pol
    step_fn = flat_distill_step_v13
    if do_compile:
        if getattr(teacher.cfg, "arch", "") in ("loxias", "oak_rby5", "oak_nano", "oak_perceiver") and (int(getattr(teacher.cfg, "hist_gru_d", 0)) + int(getattr(teacher.cfg, "post_mem_d", 0))) == 0:
            teacher_fn = torch.compile(_distill_teacher_stateless)
        student_pol_fn = torch.compile(_act_v13_pol)
        step_fn = torch.compile(flat_distill_step_v13)

    n_threads = args.threads if args.threads > 0 else available_cpus()
    envs = make_envs(
        args.games, n_threads, args.seed, args.tables, teams,
        lanes=args.lanes, shares=shares, max_turns=args.max_turns,
    )
    if getattr(teacher.cfg, "arch", "") in ("loxias", "oak_rby5", "oak_nano", "oak_perceiver"):
        for e in envs:
            e.set_skip_events(True)

    pb = param_breakdown(student)
    soft_str = f" soft_kl={args.soft_kl_w:g}@T={args.soft_temp:g}" if args.soft_kl_w > 0.0 else ""
    log(
        out_dir,
        f"v13 distill: {type(student).__name__} {pb['total']:,} params (inp={pb['inputs']/1e6:.2f}M trunk={pb['trunk']/1e6:.2f}M "
        f"core={pb['core_heads']/1e6:.2f}M aux={pb['aux_heads']/1e6:.2f}M) | teacher={args.teacher} "
        f"T_act={args.teacher_temp} T_tgt={args.target_temp} val_w={args.distill_val_w}{soft_str} iters={args.iterations} "
        f"opt={args.optimizer} lr={args.distill_lr:.1e}->{args.distill_lr_min:.1e} bs={args.microbatch} | "
        f"{args.games}x{args.turns} on {device} ({n_threads}t)",
    )

    col = DistillCollectorV13(
        envs, device, teacher, args.turns,
        collect_priv=(cfg.belief_head and args.bel_w > 0.0),
        collect_soft=(args.soft_kl_w > 0.0),
        teacher_fn=teacher_fn, student_pol_fn=student_pol_fn,
    )
    gen = torch.Generator(device=device).manual_seed(args.seed + 1000 + start_it)
    stop_flag = {"stop": False}
    last_done_it = start_it
    completed_cd = False

    def _on_sig(signum, _frame):
        stop_flag["stop"] = True

    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGINT, _on_sig)

    try:
        for it in range(start_it + 1, args.iterations + 1):
            if stop_flag["stop"]:
                break
            t0 = time.perf_counter()
            # Step straight from 0.0 -> 0.50 at iter 11 so student_pol_fn sees only 1 static DAgger shape (zero recompiles!)
            dagger_p = 0.0 if it <= 10 else 0.50
            b, g_done = col.run(
                teacher, student, amp, gen,
                dagger_prob=dagger_p, teacher_temp=args.teacher_temp, target_temp=args.target_temp,
                soft_temp=args.soft_temp,
            )
            t1 = time.perf_counter()
            total_games += g_done

            pp_u, pp_m, pp_ok = compute_pp_targets(b)
            elig = b["valid"] & (~b["forced"])
            idx_flat = torch.nonzero(elig.reshape(-1), as_tuple=False).squeeze(1)
            n_dec = int(idx_flat.numel())
            if n_dec == 0:
                continue

            f_ids = b["ids"].reshape(-1, b["ids"].shape[-1])[idx_flat]
            f_fl = b["floats"].reshape(-1, b["floats"].shape[-1])[idx_flat]
            f_leg = b["legal"].reshape(-1, b["legal"].shape[-1])[idx_flat]
            f_tslp = b["t_safe_logp"].reshape(-1, b["t_safe_logp"].shape[-1])[idx_flat]
            f_tp = b["t_probs"].reshape(-1, 3)[idx_flat]
            f_tsoft = b["t_soft_logp"].reshape(-1, b["t_soft_logp"].shape[-1])[idx_flat] if "t_soft_logp" in b else None
            f_ppu = pp_u.reshape(-1, 4, 2)[idx_flat]
            f_ppm = pp_m.reshape(-1, 3)[idx_flat]
            f_ppok = pp_ok.reshape(-1)[idx_flat]
            f_pids = b["priv_ids"].reshape(-1, b["priv_ids"].shape[-1])[idx_flat] if "priv_ids" in b else None
            f_pfl = b["priv_floats"].reshape(-1, b["priv_floats"].shape[-1])[idx_flat] if "priv_floats" in b else None

            prog = (it - 1) / max(args.iterations - 1, 1)
            lr = args.distill_lr_min + 0.5 * (args.distill_lr - args.distill_lr_min) * (1.0 + math.cos(math.pi * prog))
            if it <= 5:
                lr *= 0.2 + 0.8 * (it / 5.0)
            set_opt_lr(opt, lr, args.optimizer)

            perm = torch.randperm(n_dec, generator=gen, device=device)
            mb = args.microbatch
            student.train()
            sums = {}
            steps = 0
            opt_step_base = (it - 1) * max(1, n_dec // mb)
            for s in range(0, n_dec, mb):
                sl = perm[s:s + mb]
                if sl.numel() < 64:
                    continue
                fn = step_fn if sl.numel() == mb else flat_distill_step_v13
                opt.zero_grad(set_to_none=True)
                loss, m = fn(
                    student, f_ids[sl], f_fl[sl], f_leg[sl], f_tslp[sl], f_tp[sl],
                    f_ppu[sl], f_ppm[sl], f_ppok[sl],
                    f_pids[sl] if f_pids is not None else None,
                    f_pfl[sl] if f_pfl is not None else None,
                    amp=amp, value_weight=args.distill_val_w, pp_w=args.pp_w, bel_w=args.bel_w,
                    t_soft_logp=f_tsoft[sl] if f_tsoft is not None else None,
                    soft_temp=args.soft_temp, soft_kl_w=args.soft_kl_w,
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                opt.step()
                cur_step = opt_step_base + steps + 1
                # Per-step EMA with bias-corrected ramp so random init decays to ~0% within iter 1
                ema_d = min(0.995, cur_step / (cur_step + 20.0))
                update_ema(ema, student, ema_d)
                for k, v in m.items():
                    sums[k] = sums.get(k, 0.0) + float(v)
                steps += 1

            seen += n_dec
            t2 = time.perf_counter()
            avg = {k: v / max(steps, 1) for k, v in sums.items()}
            log(
                out_dir,
                f"distill iter {it}/{args.iterations} seen {seen:,} games {total_games:,} | "
                f"pol_kl {avg.get('pol_kl', 0):.4f} val_ce {avg.get('val_ce', 0):.4f} "
                f"pp {avg.get('pp', 0):.4f} bel {avg.get('bel', 0):.4f} tH {avg.get('tH', 0):.2f} | "
                f"lr {lr:.2e} dagger {dagger_p:.2f} steps {steps} | "
                f"act {t1 - t0:.1f}s tr {t2 - t1:.1f}s ({n_dec / max(t2 - t0, 1e-3):,.0f} dec/s)",
            )

            state = {
                "iteration": it, "seen": seen, "games": total_games,
                "best_score": best_score, "gate_hits": gate_hits,
            }
            if it % args.eval_every == 0 or it == args.iterations:
                r = evalmod.play(
                    evalmod.SelfPlayPlayer(ema), teacher_player,
                    games=args.eval_games, tables=args.tables, teams=teams, shares=shares,
                    threads=n_threads, seed=12345, temperature=args.eval_temp, device=device, amp=amp,
                )
                sc = float(r["score"])
                log(
                    out_dir,
                    f"distill eval iter {it} T={args.eval_temp:g} vs teacher: "
                    f"{100.0 * sc:.1f}% ± {100.0 * r['se']:.1f} ({r['wins']}-{r['losses']}-{r['ties']} of {r['games']}, {r['seconds']:.1f} s)",
                )
                with eval_jsonl.open("a") as f:
                    f.write(json.dumps({"iteration": it, **r}) + "\n")
                if sc > best_score:
                    best_score = sc
                    state["best_score"] = best_score
                    atomic_save({"cfg": asdict(cfg), "model": ema.state_dict(), "state": state}, out_dir / "best.pt")
                if args.stop_score > 0.0 and sc >= args.stop_score:
                    gate_hits += 1
                    state["gate_hits"] = gate_hits
                    if gate_hits >= args.stop_confirm:
                        atomic_save(
                            {"cfg": asdict(cfg), "model": student.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "state": state},
                            latest_path,
                        )
                        (out_dir / "gate_passed.json").write_text(json.dumps({"iteration": it, "score": sc, "best_score": best_score}))
                        log(out_dir, f"distill gate passed ({100*sc:.1f}% >= {100*args.stop_score:.1f}%) at iter {it}!")
                        break
                else:
                    gate_hits = 0
                    state["gate_hits"] = 0

            if it % 10 == 0 or it == args.iterations:
                atomic_save(
                    {"cfg": asdict(cfg), "model": student.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "state": state},
                    latest_path,
                )
        if not (out_dir / "best.pt").exists():
            atomic_save({"cfg": asdict(cfg), "model": ema.state_dict(), "state": {"iteration": it, "seen": seen}}, out_dir / "best.pt")
    finally:
        col.close()


def compute_isotonic_wld_calibration(
    probs_wld: torch.Tensor,
    starts: torch.Tensor,
    lengths: torch.Tensor,
    rewards: torch.Tensor,
    truncated: torch.Tensor | None = None,
    *,
    n_bins: int = 2048,
) -> dict[str, float]:
    """Out-of-sample Pool-Adjacent-Violators (PAV) isotonic calibration decomposition of WLD (treating D as 0.5).

    Excludes truncated (turn-capped bootstrapped) trajectories when `truncated` is provided so non-terminal
    bootstrapped games are never scored as fake 0.5 draws. Splits strictly by trajectory (first half fit,
    second half eval) so there is zero overfitting, and decomposes:
        raw_bce ≈ iso_H (lack of skill + irreducible RNG noise) + cal_KL (pure monotone miscalibration).
    """
    M = int(starts.numel())
    if M < 4:
        return {"n": 0}
    pr = probs_wld.float().cpu().numpy()
    p_hat = np.clip(pr[:, 0] + 0.5 * pr[:, 2], 1e-6, 1.0 - 1e-6).astype(np.float64)
    st_np = starts.cpu().numpy()
    ln_np = lengths.cpu().numpy()
    rw_np = rewards.cpu().numpy().astype(np.float64)
    if truncated is not None:
        keep_m = ~truncated.bool().cpu().numpy()
        st_np = st_np[keep_m]
        ln_np = ln_np[keep_m]
        rw_np = rw_np[keep_m]
        M = int(len(st_np))
        if M < 4:
            return {"n": 0}

    # Alternate by whole game pair (2k, 2k+1) so fit/eval share identical game-length distributions
    # even on cold-start iterations while keeping both players of each game in the same split (zero leakage).
    fit_mask = ((np.arange(M) // 2) & 1) == 0
    ev_mask = ~fit_mask
    p_fit = np.concatenate([p_hat[s : s + l] for s, l in zip(st_np[fit_mask], ln_np[fit_mask])])
    y_fit = np.concatenate([np.full(int(l), 0.5 * (r + 1.0), dtype=np.float64) for l, r in zip(ln_np[fit_mask], rw_np[fit_mask])])
    p_ev = np.concatenate([p_hat[s : s + l] for s, l in zip(st_np[ev_mask], ln_np[ev_mask])])
    y_ev = np.concatenate([np.full(int(l), 0.5 * (r + 1.0), dtype=np.float64) for l, r in zip(ln_np[ev_mask], rw_np[ev_mask])])
    if len(p_fit) < 32 or len(p_ev) < 32:
        return {"n": 0}

    # Exact PAV on `n_bins` fine uniform bins over [0, 1] (O(n_bins) stack merge, <2ms on CPU!)
    nb = int(n_bins)
    bf = np.clip((p_fit * nb).astype(np.int64), 0, nb - 1)
    cnt = np.bincount(bf, minlength=nb).astype(np.float64)
    sy = np.bincount(bf, weights=y_fit, minlength=nb).astype(np.float64)

    # Stack of [sum_y, count, lo_bin, hi_bin]
    stack: list[list[float | int]] = []
    for b_i in range(nb):
        if cnt[b_i] <= 0.0:
            continue
        stack.append([float(sy[b_i]), float(cnt[b_i]), b_i, b_i])
        while len(stack) >= 2 and (stack[-2][0] / stack[-2][1]) > (stack[-1][0] / stack[-1][1]):
            top = stack.pop()
            stack[-1][0] = float(stack[-1][0]) + float(top[0])
            stack[-1][1] = float(stack[-1][1]) + float(top[1])
            stack[-1][3] = int(top[3])

    cal_bin = np.full(nb, np.nan, dtype=np.float64)
    centers = []
    vals = []
    for s_y, c_b, lo, hi in stack:
        val = float(s_y) / float(c_b)
        cal_bin[int(lo) : int(hi) + 1] = val
        centers.append(0.5 * (int(lo) + int(hi)))
        vals.append(val)
    # Fill any empty bins cleanly via monotone linear interpolation
    miss = np.isnan(cal_bin)
    if np.any(miss):
        cal_bin[miss] = np.interp(np.flatnonzero(miss), centers, vals)

    be = np.clip((p_ev * nb).astype(np.int64), 0, nb - 1)
    q_ev = np.clip(cal_bin[be], 1e-6, 1.0 - 1e-6)

    raw_bce = float((-(y_ev * np.log(p_ev) + (1.0 - y_ev) * np.log(1.0 - p_ev))).mean())
    brier = float(((p_ev - y_ev) ** 2).mean())
    iso_brier = float(((q_ev - y_ev) ** 2).mean())
    iso_bce = float((-(y_ev * np.log(q_ev) + (1.0 - y_ev) * np.log(1.0 - q_ev))).mean())
    iso_H = float((-(q_ev * np.log(q_ev) + (1.0 - q_ev) * np.log(1.0 - q_ev))).mean())
    cal_kl = float((q_ev * np.log(q_ev / p_ev) + (1.0 - q_ev) * np.log((1.0 - q_ev) / (1.0 - p_ev))).mean())
    ece_iso = float(np.abs(q_ev - p_ev).mean())
    skill = float(math.log(2.0) - iso_bce)
    return {
        "n": int(len(p_ev)),
        "raw_bce": raw_bce,
        "brier": brier,
        "iso_brier": iso_brier,
        "iso_H": iso_H,
        "iso_bce": iso_bce,
        "cal_kl": cal_kl,
        "bce_gap": raw_bce - iso_bce,
        "ece_iso": ece_iso,
        "skill": skill,
    }


def _seed_historical_pool(
    out_dir: Path,
    pool_model: torch.nn.Module,
    *,
    max_iter: int,
    max_snaps: int,
    stratified: bool = False,
    stats_out: dict[str, int] | None = None,
) -> list[tuple[int, dict]]:
    """Load up to `max_snaps` historical own-run `ema_<iter>.pt` checkpoints from `out_dir`.

    When `stratified=True`, spans the ENTIRE compatible run history (anchoring earliest + evenly strided
    historical snapshots + most recent snapshots) instead of only the last `max_snaps` files.
    Strictly own-run historical self-play snapshots (`iter <= max_iter`) — NEVER loads test baselines.
    """
    if stats_out is not None:
        stats_out["fnt_migrated"] = 0
    if max_snaps <= 0 or not out_dir.is_dir():
        return []
    found: list[tuple[int, Path]] = []
    for p in out_dir.iterdir():
        m = re.match(r"^ema_(\d+)\.pt$", p.name)
        if m:
            it_n = int(m.group(1))
            if it_n <= max_iter:
                found.append((it_n, p))
    found.sort(key=lambda x: x[0])
    if stratified and len(found) > max_snaps:
        # Keep the newest `n_rec` snapshots plus uniformly strided older checkpoints across the whole run
        n_rec = min(8, max(2, max_snaps // 3))
        n_old = max_snaps - n_rec
        older = found[:-n_rec]
        recent = found[-n_rec:]
        if n_old > 0 and older:
            idxs = sorted({int(round(i * (len(older) - 1) / max(n_old - 1, 1))) for i in range(min(n_old, len(older)))})
            chosen = [older[i] for i in idxs] + recent
        else:
            chosen = recent
    else:
        chosen = found[-max_snaps:]
    store_bf16 = max_snaps > 12
    pool_wants_fnt_fix = bool(getattr(getattr(pool_model, "cfg", None), "status_fnt_fix", False))
    snaps: list[tuple[int, dict]] = []
    n_fnt_migrated = 0
    for it_n, p in chosen:
        try:
            ck = torch.load(p, map_location="cpu", weights_only=False)
            sd = ck.get("ema") or ck.get("model")
            if not isinstance(sd, dict):
                continue
            old_fnt_fix = bool((ck.get("cfg") or {}).get("status_fnt_fix", False))
            if pool_wants_fnt_fix and not old_fnt_fix and "status_emb.weight" in sd:
                sd = dict(sd)
                w = sd["status_emb.weight"].detach().clone()
                if w.shape[0] > 15:
                    w[15].copy_(w[7])
                    n_fnt_migrated += 1
                sd["status_emb.weight"] = w
            pool_model.load_state_dict(sd, strict=True)
            snaps.append((
                it_n,
                {
                    k: (v.detach().cpu().to(torch.bfloat16) if (store_bf16 and v.is_floating_point()) else v.detach().cpu().clone())
                    for k, v in sd.items()
                },
            ))
        except Exception:
            continue
    if stats_out is not None:
        stats_out["fnt_migrated"] = n_fnt_migrated
    return snaps


# --------------------------------------------------------------------------- #
# Warm-Start Expansion + Ash & Adams Shrink & Perturb
# --------------------------------------------------------------------------- #

@torch.no_grad()
def load_init_weights(
    model: OakRby5Model,
    sd: dict[str, torch.Tensor],
    *,
    shrink_alpha: float = 1.0,
    perturb_beta: float = 0.0,
) -> dict[str, int]:
    """Load pretrained state_dict into `model` with clean input-dim expansion and Shrink & Perturb.

    - Matching params: `alpha * loaded + beta * fresh` (1D RMSNorm weights use `alpha * loaded + (1 - alpha) * 1.0`).
    - Expanded input projections (e.g. `extra_obs_v2=False -> True`, shape `[out, new_in]` vs `[out, old_in]`):
      copies pretrained `[:, :old_in]` with shrink+perturb, and sets newly appended columns `[:, old_in:]` to `beta * fresh`
      (exact 0.0 when `beta == 0`, preserving the exact pretrained function before perturbation).
    - Newly added modules (e.g. `pair_bias`): initialized to `beta * fresh` (exact 0.0 when `beta == 0`).
    """
    alpha = float(shrink_alpha)
    beta = float(perturb_beta)
    cur = model.state_dict()
    stats = {"exact": 0, "expanded": 0, "new": 0, "skipped": 0}
    for name, fresh in cur.items():
        if name not in sd:
            # Keep freshly initialized jepa_head and v14 post-trunk [MEM]/belief modules intact
            # (mem_attn_bias=-6.0 guarantees zero-shock warm-start while keeping smooth gradients!).
            if "jepa_head" not in name and not name.startswith(_NEW_MEM_PREFIXES) and fresh.is_floating_point():
                fresh.mul_(beta)
            stats["new"] += 1
            continue
        src = sd[name].to(device=fresh.device, dtype=fresh.dtype)
        if src.shape == fresh.shape:
            if not fresh.is_floating_point():
                fresh.copy_(src)
            elif "norm" in name and fresh.ndim == 1:
                fresh.copy_(alpha * src + (1.0 - alpha) * fresh)
            else:
                fresh.copy_(alpha * src + beta * fresh)
            stats["exact"] += 1
        elif fresh.ndim == 2 and src.ndim == 2 and fresh.shape[0] == src.shape[0] and fresh.shape[1] > src.shape[1]:
            old_in = src.shape[1]
            fresh[:, :old_in].copy_(alpha * src + beta * fresh[:, :old_in])
            fresh[:, old_in:].mul_(beta)
            stats["expanded"] += 1
        else:
            stats["skipped"] += 1
    return stats


# --------------------------------------------------------------------------- #
# Stage 1: Clean oak RL Loop
# --------------------------------------------------------------------------- #

def run_rl(args, cfg: OakRby5Config, out_dir: Path, device: torch.device, amp: bool) -> None:
    eval_jsonl = out_dir / "eval.jsonl"
    teams, shares = parse_team_mix(args.teams_a, args.teams_b, args.teams_c, args.shares)

    model = build_v13_model(cfg).to(device)
    ema = build_v13_model(cfg).to(device).eval().requires_grad_(False)

    opt = make_optimizer(
        model, kind=args.optimizer, lr=args.lr_ceil, weight_decay=args.weight_decay,
        muon_lr_ratio=args.muon_lr_ratio, new_param_lr_mult=args.new_param_lr_mult, device=device,
    )

    start_it = 0
    seen = 0
    total_games = 0
    adaptive_lr = float(args.lr_init) if float(args.lr_init) > 0.0 else float(args.lr_ceil)
    adaptive_lr = max(float(args.lr_floor), min(float(args.lr_ceil), adaptive_lr))
    kl_low_streak = 0
    kl_high_streak = 0
    opt_warmup_total = 0
    opt_warmup_done = 0
    best_bench = -1.0
    eval_no_improve = 0
    saved_cd_from = 0
    latest_path = out_dir / "latest.pt"
    resumed = False

    if latest_path.exists():
        ck = torch.load(latest_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        ema.load_state_dict(ck.get("ema", ck["model"]))
        # Seamless zero-shock migration when enabling status_fnt_fix on a pre-fix checkpoint:
        # copy old status_emb[7] (shared SLP_2/fnt) into dedicated status_emb[15] (fnt).
        old_fnt_fix = bool((ck.get("cfg") or {}).get("status_fnt_fix", False))
        if getattr(cfg, "status_fnt_fix", False) and not old_fnt_fix and hasattr(model, "status_emb"):
            with torch.no_grad():
                model.status_emb.weight[15].copy_(model.status_emb.weight[7])
                ema.status_emb.weight[15].copy_(ema.status_emb.weight[7])
            log(out_dir, "status_fnt_fix migration: copied status_emb[7] -> status_emb[15] (zero-shock resume)")
        opt_loaded = False
        if "opt" in ck and not args.fresh_opt:
            try:
                opt.load_state_dict(ck["opt"])
                opt_loaded = True
            except Exception as e:
                log(out_dir, f"WARNING: fresh optimizer on resume ({e})")
        if opt_loaded and getattr(cfg, "status_fnt_fix", False) and not old_fnt_fix and hasattr(model, "status_emb"):
            st_opt = opt.state.get(model.status_emb.weight)
            if isinstance(st_opt, dict):
                with torch.no_grad():
                    if "exp_avg" in st_opt and st_opt["exp_avg"].shape[0] > 15:
                        st_opt["exp_avg"][15].zero_()
                    if "exp_avg_sq" in st_opt and st_opt["exp_avg_sq"].shape[0] > 15:
                        st_opt["exp_avg_sq"][15].copy_(st_opt["exp_avg_sq"][7])
        # One-time migration for early v14 checkpoints stuck at the old mem_attn_bias=-6.0 init:
        # bump to -2.0 (KL=0.0007, 100% argmax parity, 55x stronger [MEM] gradient) & reset its Adam moments.
        if getattr(model, "mem_attn_bias", None) is not None and float(model.mem_attn_bias.max().item()) < -5.0:
            with torch.no_grad():
                model.mem_attn_bias.fill_(-2.0)
                if getattr(ema, "mem_attn_bias", None) is not None:
                    ema.mem_attn_bias.fill_(-2.0)
            opt.state.pop(model.mem_attn_bias, None)
            log(out_dir, "mem_attn_bias migration: bumped -6.0 -> -2.0 (zero-shock unstick for post-trunk [MEM])")
        st = ck.get("state", {})
        start_it = int(st.get("iteration", 0))
        seen = int(st.get("seen", 0))
        total_games = int(st.get("games", 0))
        if "adaptive_lr" in st and float(st["adaptive_lr"]) > 0.0:
            adaptive_lr = max(float(args.lr_floor), min(float(args.lr_ceil), float(st["adaptive_lr"])))
        if args.lr_schedule == "eval_plateau" and float(args.lr_init) > 0.0:
            # Cap initial eval_plateau LR at lr_init if starting fresh cooldown
            if "best_bench" not in st or float(st.get("best_bench", -1.0)) < 0.0:
                adaptive_lr = max(float(args.lr_floor), min(float(args.lr_init), adaptive_lr))
        kl_low_streak = int(st.get("kl_low_streak", 0))
        kl_high_streak = int(st.get("kl_high_streak", 0))
        opt_warmup_total = int(st.get("opt_warmup_total", 0))
        opt_warmup_done = int(st.get("opt_warmup_done", 0))
        best_bench = float(st.get("best_bench", -1.0))
        eval_no_improve = int(st.get("eval_no_improve", 0))
        saved_cd_from = int(st.get("cooldown_from_active", 0))
        saved_cd_iters = int(st.get("cooldown_iters_active", 0))
        saved_cd_done = bool(st.get("cooldown_completed", False))
        saved_eval_metric = str(st.get("eval_lr_metric", "all_mean"))
        metric_changed = args.lr_schedule == "eval_plateau" and saved_eval_metric != str(args.eval_lr_metric)
        stage_finished = (
            args.lr_schedule == "eval_plateau"
            and (
                saved_cd_done
                or (saved_cd_from > 0 and saved_cd_iters > 0 and start_it >= saved_cd_from + saved_cd_iters - 1)
            )
        )
        new_eval_stage = stage_finished or metric_changed
        if new_eval_stage:
            # Re-anchor best_bench on a new metric or stage; only reset adaptive_lr -> lr_init
            # when starting a genuinely new stage (not when switching metric mid-run).
            best_bench = -1.0
            eval_no_improve = 0
            if stage_finished:
                saved_cd_from = 0
                if float(args.lr_init) > 0.0:
                    adaptive_lr = max(float(args.lr_floor), min(float(args.lr_ceil), float(args.lr_init)))
        if not opt_loaded:
            opt_warmup_total = 50
            opt_warmup_done = 0
        resumed = True
        warm_note = f", opt_warmup={opt_warmup_done}/{opt_warmup_total}" if opt_warmup_done < opt_warmup_total else ""
        stage_note = f", new_eval_stage(metric={args.eval_lr_metric})" if new_eval_stage else ""
        log(out_dir, f"resumed v13 RL at iter {start_it} ({seen:,} dec, {total_games:,} games, adapt_lr={adaptive_lr:.2e}{warm_note}{stage_note})")
    elif args.init:
        ck = torch.load(args.init, map_location="cpu", weights_only=False)
        sd = ck.get("ema") or ck["model"]
        init_st = load_init_weights(
            model, sd,
            shrink_alpha=args.shrink_alpha,
            perturb_beta=args.perturb_beta,
        )
        old_fnt_fix = bool((ck.get("cfg") or {}).get("status_fnt_fix", False))
        if getattr(cfg, "status_fnt_fix", False) and not old_fnt_fix and hasattr(model, "status_emb"):
            with torch.no_grad():
                model.status_emb.weight[15].copy_(model.status_emb.weight[7])
        if args.jepa_delta and getattr(model, "jepa_head", None) is not None and hasattr(model.jepa_head, "transition"):
            with torch.no_grad():
                if model.jepa_head.transition.w_out.weight.abs().sum().item() == 0.0:
                    torch.nn.init.normal_(model.jepa_head.transition.w_out.weight, mean=0.0, std=0.02)
        ema.load_state_dict(model.state_dict())
        log(
            out_dir,
            f"initialized v13 RL from {args.init} "
            f"(exact={init_st['exact']}, expanded={init_st['expanded']}, new={init_st['new']}, skipped={init_st['skipped']} | "
            f"shrink={args.shrink_alpha:.2f}, perturb={args.perturb_beta:.2f})",
        )
    else:
        if args.jepa_delta and getattr(model, "jepa_head", None) is not None and hasattr(model.jepa_head, "transition"):
            with torch.no_grad():
                if model.jepa_head.transition.w_out.weight.abs().sum().item() == 0.0:
                    torch.nn.init.normal_(model.jepa_head.transition.w_out.weight, mean=0.0, std=0.02)
        ema.load_state_dict(model.state_dict())
        log(out_dir, "starting v13 RL from scratch (random init)")

    do_compile = (args.compile == "on") or (args.compile == "auto" and device.type == "cuda")
    total_hist_d = int(cfg.hist_gru_d) + int(getattr(cfg, "post_mem_d", 0))
    use_rec = total_hist_d > 0
    if use_rec and not args.complete_games:
        raise ValueError("hist_gru_d/post_mem_d > 0 requires complete_games=true for contiguous K-step BPTT")
    _act_raw = _act_v13_full_rec if use_rec else _act_v13_full
    _pol_raw = _act_v13_pol_rec if use_rec else _act_v13_pol
    _ref_raw = _ref_pol_slp_bptt if use_rec else _ref_pol_slp_flat
    act_full_fn = torch.compile(_act_raw) if do_compile else _act_raw
    act_pol_fn = torch.compile(_pol_raw) if do_compile else _pol_raw
    ref_pol_fn = torch.compile(_ref_raw) if do_compile else _ref_raw
    step_fn = torch.compile(flat_rl_step_v13) if do_compile else flat_rl_step_v13

    n_threads = args.threads if args.threads > 0 else available_cpus()

    # Optional matched-tier diverse training pools (Mutated OU vs Mutated OU, Broad Random vs Broad Random)
    # Eval stays strictly on the clean OU pools `(teams, shares)`!
    mut_frac = max(0.0, min(0.8, float(args.mutated_frac)))
    rnd_frac = max(0.0, min(0.8, float(args.random_frac)))
    if mut_frac + rnd_frac > 0.85:
        scale_d = 0.85 / (mut_frac + rnd_frac)
        mut_frac *= scale_d
        rnd_frac *= scale_d
    mut_dir = str(args.mutated_teams).strip() if mut_frac > 0.0 else ""
    rnd_dir = str(args.random_teams).strip() if rnd_frac > 0.0 else ""
    if args.diverse_auto_generate and (mut_dir or rnd_dir):
        from gen_diverse_gen1_teams import generate_diverse_pools
        dstats = generate_diverse_pools(
            teams,
            mut_dir or None,
            rnd_dir or None,
            n_mutated=int(args.diverse_n_mutated),
            n_random=int(args.diverse_n_random),
            seed=int(args.seed) + 42,
            tables_dir=args.tables,
            overwrite=False,
        )
        log(out_dir, f"diverse team pools ready: mut={mut_dir or 'off'} rnd={rnd_dir or 'off'} ({dstats})")

    mut_games = int(round(args.games * mut_frac)) if mut_dir else 0
    rnd_games = int(round(args.games * rnd_frac)) if rnd_dir else 0
    ou_games = max(1, int(args.games) - mut_games - rnd_games)

    n_extra_envs = (1 if mut_games > 0 else 0) + (1 if rnd_games > 0 else 0)
    total_env_cnt = max(1, min(int(args.lanes), ou_games)) + n_extra_envs
    # Prevent CPU thread oversubscription when >2 lanes overlap in Zig
    env_threads = n_threads if total_env_cnt <= 2 else max(2, n_threads // max(1, total_env_cnt - 1))

    ou_envs = make_envs(
        ou_games, env_threads, args.seed, args.tables, teams,
        lanes=args.lanes, shares=shares, max_turns=args.max_turns,
    )
    exp3_env_indices = set(range(len(ou_envs)))
    envs = list(ou_envs)
    seed_off = 10000
    eff_cooldown_from = int(args.cooldown_from)
    if eff_cooldown_from < 0:
        eff_cooldown_from = saved_cd_from if saved_cd_from > 0 else (start_it + 1)
    target_iterations = int(args.iterations)
    if target_iterations > 0 and eff_cooldown_from > 0 and args.stop_after_cooldown:
        target_iterations = max(target_iterations, eff_cooldown_from + int(args.cooldown_iters) - 1)

    mut_exp3_env_idx = -1
    if mut_games > 0:
        from pkrl import Env as PkrlEnv
        mut_exp3_env_idx = len(envs)
        envs.append(PkrlEnv(mut_games, env_threads, args.seed + seed_off, args.tables, (mut_dir,), max_turns=args.max_turns))
        seed_off += 10000
    if rnd_games > 0:
        from pkrl import Env as PkrlEnv
        envs.append(PkrlEnv(rnd_games, env_threads, args.seed + seed_off, args.tables, (rnd_dir,), max_turns=args.max_turns))
    for e in envs:
        e.set_skip_events(True)

    team_exp3 = None
    if args.team_exp3:
        pool_sizes = tuple(ou_envs[0].pool_sizes_multi())
        team_exp3 = TeamExp3(
            pool_sizes, shares,
            gamma=args.team_exp3_gamma, gamma_floor=args.team_exp3_floor, gamma_tau=args.team_exp3_tau,
        )
        if resumed:
            ck_e3 = torch.load(latest_path, map_location="cpu", weights_only=False).get("team_exp3")
            if ck_e3 is not None and len(ck_e3.get("log_w", [])) == team_exp3.k:
                team_exp3.log_w = ck_e3["log_w"].double()
                team_exp3.rounds = int(ck_e3.get("rounds", 0))

    mut_exp3 = None
    if args.mut_exp3 and mut_exp3_env_idx >= 0:
        mut_sizes = tuple(envs[mut_exp3_env_idx].pool_sizes_multi())
        mut_exp3 = TeamExp3(
            mut_sizes, (1.0,),
            gamma=args.team_exp3_gamma, gamma_floor=args.team_exp3_floor, gamma_tau=args.team_exp3_tau,
        )
        if resumed:
            ck_me3 = torch.load(latest_path, map_location="cpu", weights_only=False).get("mut_exp3")
            if ck_me3 is not None and len(ck_me3.get("log_w", [])) == mut_exp3.k:
                mut_exp3.log_w = ck_me3["log_w"].double()
                mut_exp3.rounds = int(ck_me3.get("rounds", 0))
        log(
            out_dir,
            f"mut_exp3 ready: k={mut_exp3.k} above_median={args.mut_exp3_above_median} "
            f"warmup_rounds={args.mut_exp3_warmup_rounds} (resumed rounds={mut_exp3.rounds})",
        )

    # R-NaD (DeepNash, Perolat et al. Science 2022) periodically refreshed frozen reference policy pi_ref
    ref_model = None
    if args.rnad_eta > 0.0:
        ref_model = build_v13_model(cfg).to(device).eval().requires_grad_(False)
        if resumed:
            ck_ref = torch.load(latest_path, map_location="cpu", weights_only=False).get("ref_model")
            ref_model.load_state_dict(ck_ref if ck_ref is not None else ema.state_dict())
        else:
            ref_model.load_state_dict(ema.state_dict())

    # Optional historical self-play opponent pool (strictly own-run `ema_*.pt` snapshots; ZERO test baselines!)
    pool_snaps: list[tuple[int, dict]] = []
    pool_wrs: list[float] = []
    pool_model = build_v13_model(cfg).to(device).eval().requires_grad_(False) if args.pool_frac > 0.0 else None
    pool_cur_iter = -1
    pool_cur_idx = -1
    if pool_model is not None:
        pool_seed_stats: dict[str, int] = {}
        pool_snaps = _seed_historical_pool(
            out_dir, pool_model, max_iter=start_it, max_snaps=args.pool_size,
            stratified=bool(args.pool_stratified), stats_out=pool_seed_stats,
        )
        if not pool_snaps and str(args.pool_seed_dir).strip():
            ext_snaps = _seed_historical_pool(
                Path(str(args.pool_seed_dir).strip()), pool_model, max_iter=10**9, max_snaps=args.pool_size,
                stratified=bool(args.pool_stratified), stats_out=pool_seed_stats,
            )
            if ext_snaps:
                # Shift external parent-run iter numbers strictly below 0 so new-run stratified eviction stays ordered
                max_ext = max(x[0] for x in ext_snaps)
                pool_snaps = [(it_e - max_ext - 1, sd_e) for it_e, sd_e in ext_snaps]
        pool_fnt_mig = int(pool_seed_stats.get("fnt_migrated", 0))
        if not pool_snaps:
            pool_snaps.append((start_it, {k: v.detach().cpu().clone() for k, v in ema.state_dict().items()}))
        pool_wrs = [0.50] * len(pool_snaps)
        pool_cur_idx = len(pool_snaps) - 1
        pool_model.load_state_dict(pool_snaps[pool_cur_idx][1])
        pool_cur_iter = pool_snaps[pool_cur_idx][0]
        p_mode = ("stratified" if args.pool_stratified else "recent") + ("+pfsp" if args.pool_pfsp else "")
        mig_s = f", migrated_fnt={pool_fnt_mig}" if pool_fnt_mig > 0 else ""
        log(
            out_dir,
            f"pool({p_mode}): seeded {len(pool_snaps)} historical own-run snapshots (iters={[x[0] for x in pool_snaps]}{mig_s}; zero test baselines)",
        )

    eval_opps = _load_eval_opponents(args.eval_opponent or [], device, out_dir=out_dir) if args.eval_opponent else []

    col_mode = f"complete({args.games_per_iter}g,cap={args.at_cap})" if args.complete_games else f"{args.games}x{args.turns}"
    pb = param_breakdown(model)
    div_str = f" mix(ou={ou_games}/mut={mut_games}/rnd={rnd_games})" if (mut_games > 0 or rnd_games > 0) else ""
    kl_spec = f"{args.desired_kl:g}->{args.desired_kl_end:g}" if args.desired_kl_end > 0.0 else f"{args.desired_kl:g}"
    sched_str = (
        f"eval_plateau(metric={args.eval_lr_metric},x{args.eval_lr_factor:g},pat={args.eval_lr_patience},d={args.eval_lr_min_delta:g},lr0={adaptive_lr:.1e},floor={args.lr_floor:.1e},cd={eff_cooldown_from}+{args.cooldown_iters})"
        if args.lr_schedule == "eval_plateau"
        else f"adaptive(kl={kl_spec},x{args.kl_lr_factor:g},up={args.kl_up_patience},dn={args.kl_down_patience},probe={args.kl_probe_rows},lr0={adaptive_lr:.1e})"
        if args.lr_schedule == "adaptive"
        else f"{args.lr_schedule}(s0={args.start_step:g})"
    )
    post_mem_d = int(getattr(cfg, "post_mem_d", 0))
    if post_mem_d > 0 and cfg.hist_gru_d > 0:
        hist_str = f" hist={cfg.hist_gru_d}+mem={post_mem_d}(bptt={args.bptt_len})"
    elif post_mem_d > 0:
        hist_str = f" mem={post_mem_d}(bptt={args.bptt_len})"
    elif cfg.hist_gru_d > 0:
        hist_str = f" hist={cfg.hist_gru_d}(bptt={args.bptt_len})"
    else:
        hist_str = ""
    lat_str = f" lat={cfg.d_lat}x{cfg.lat_layers}(H={cfg.lat_heads},ff={cfg.lat_ff})" if getattr(cfg, "arch", "") == "oak_perceiver" else ""
    plr_cfg_str = (
        f" plr(p={args.midgame_reset_frac:.2f},cap={args.midgame_cap},b={args.midgame_beta:g},r={args.midgame_rho:g})"
        if args.midgame_reset_frac > 0.0
        else ""
    )
    rnad_cfg_str = f" rnad(eta={args.rnad_eta:g},every={args.rnad_every})" if args.rnad_eta > 0.0 else ""
    dclip_cfg_str = f" dclip={args.dual_clip:g}" if args.dual_clip > 1.0 else ""
    filt_str = f"{args.adv_filt_mode}(val=100%)" if args.val_unfiltered else args.adv_filt_mode
    vrk_str = f" vrk={args.val_rank_w:g}" if args.val_rank_w > 0.0 else ""
    log(
        out_dir,
        f"v13 RL: {type(model).__name__} {pb['total']:,} params (d={cfg.d} L={cfg.layers} H={cfg.heads} ff={cfg.ff}{lat_str} "
        f"emb={cfg.emb} pair_bias={cfg.pair_bias} obs_v2={cfg.extra_obs_v2}{hist_str} qh={cfg.q_head} pp_aux={cfg.pp_aux}@{cfg.aux_trunk_scale} "
        f"bel_detach={cfg.belief_head}) | opt={args.optimizer}(wd={args.weight_decay}) sched={sched_str} "
        f"mb={args.minibatch}/ub={args.microbatch} kl={args.kl_coef} vf={args.vf_coef}{vrk_str} q={args.q_coef} "
        f"pp_w={args.pp_w} bel_w={args.bel_w} filt={filt_str} pool={args.pool_frac:.2f} "
        f"eg1v1={args.ovo_per_step}@{args.eg_rescore}{plr_cfg_str}{rnad_cfg_str}{dclip_cfg_str} gamma={args.gamma} td={args.td_lambda} gae={args.gae_lambda} ema={args.ema}{div_str} | "
        f"{col_mode} on {device} ({n_threads}t)",
    )

    priv_critic = None
    if args.priv_critic and args.complete_games:
        priv_critic = PrivilegedCriticCorrector(
            device,
            warmup_iters=int(args.luck_warmup),
        )
        if resumed:
            ck_pc = torch.load(latest_path, map_location="cpu", weights_only=False).get("priv_critic")
            priv_critic.load_state_dict(ck_pc)
        log(
            out_dir,
            f"priv_critic enabled: warmup={args.luck_warmup} (resumed updates={priv_critic.updates}, active={priv_critic.is_active()})",
        )
    collect_priv_cg = bool((cfg.belief_head and args.bel_w > 0.0 and use_rec) or (priv_critic is not None))
    luck_corr = None
    if args.luck_martingale and args.complete_games:
        luck_corr = MartingaleLuckCorrector(
            device,
            warmup_iters=int(args.luck_warmup),
            fit_lambda=float(args.luck_fit_lambda),
        )
        if resumed:
            ck_lc = torch.load(latest_path, map_location="cpu", weights_only=False).get("luck_corrector")
            luck_corr.load_state_dict(ck_lc)
    use_val_brier = bool(args.luck_val_brier or (luck_corr is not None))
    if luck_corr is not None:
        log(
            out_dir,
            f"luck_martingale enabled: val_brier={use_val_brier} adv={bool(args.luck_adv)} "
            f"warmup={args.luck_warmup} val_lam={args.luck_td_lambda:g} fit_lam={args.luck_fit_lambda:g} "
            f"(resumed updates={luck_corr.updates})",
        )
    if args.vine_pairs > 0 and args.vine_max_pairs > 0 and args.complete_games:
        log(
            out_dir,
            f"TRPO Vine enabled: pairs/sweep={args.vine_pairs} every={args.vine_every}t H={args.vine_horizon} "
            f"max_pairs/iter={args.vine_max_pairs} coef={args.vine_coef:g} min_z={args.vine_min_z_neq:g}",
        )
    if args.complete_games:
        col = CompleteGameCollector(
            envs, device, cfg,
            act_full_fn=act_full_fn, act_pol_fn=act_pol_fn, at_cap=args.at_cap, max_turns=args.max_turns,
            team_exp3=team_exp3, exp3_env_indices=exp3_env_indices,
            mut_exp3=mut_exp3, mut_exp3_env_idx=mut_exp3_env_idx,
            mut_exp3_above_median=bool(args.mut_exp3_above_median),
            mut_exp3_warmup_rounds=int(args.mut_exp3_warmup_rounds),
            eg_rescore=args.eg_rescore, ovo_per_step=args.ovo_per_step,
            midgame_reset_frac=args.midgame_reset_frac,
            midgame_cap=args.midgame_cap,
            midgame_beta=args.midgame_beta,
            midgame_rho=args.midgame_rho,
            midgame_min_turn=args.midgame_min_turn,
            midgame_min_alive=args.midgame_min_alive,
            midgame_max_alive=args.midgame_max_alive,
            collect_priv=collect_priv_cg,
            collect_luck=bool(luck_corr is not None or priv_critic is not None),
            vine_pairs_per_sweep=int(args.vine_pairs),
            vine_every_turns=int(args.vine_every),
            vine_horizon=int(args.vine_horizon),
            vine_max_pairs_per_iter=int(args.vine_max_pairs),
            vine_min_z_neq=float(args.vine_min_z_neq),
            seed=args.seed + start_it,
        )
    else:
        col = OakCollector(
            envs, device, args.turns, cfg,
            act_full_fn=act_full_fn, act_pol_fn=act_pol_fn,
            collect_priv=(cfg.belief_head and args.bel_w > 0.0),
            team_exp3=team_exp3, exp3_env_indices=exp3_env_indices,
            mut_exp3=mut_exp3, mut_exp3_env_idx=mut_exp3_env_idx,
            mut_exp3_above_median=bool(args.mut_exp3_above_median),
            mut_exp3_warmup_rounds=int(args.mut_exp3_warmup_rounds),
        )
    gen = torch.Generator(device=device).manual_seed(args.seed + 10000 + start_it)
    gpu_mon = GpuMonitor(device) if device.type == "cuda" else None
    stop_flag = {"stop": False}
    last_done_it = start_it
    completed_cd = False

    def _on_sig(signum, _frame):
        stop_flag["stop"] = True

    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGINT, _on_sig)

    try:
        # Iter-0 baseline eval when starting fresh, or anchor eval when starting eval_plateau cooldown
        need_start_eval = bool(
            eval_opps
            and args.eval_every > 0
            and (
                start_it == 0
                or (args.lr_schedule == "eval_plateau" and best_bench < 0.0 and (eff_cooldown_from <= 0 or start_it >= eff_cooldown_from))
            )
        )
        if need_start_eval:
            ev_sum0 = run_eval_suite(
                ema, eval_opps, iteration=start_it, games=args.eval_games,
                tables=args.tables, teams=teams, shares=shares, threads=n_threads,
                device=device, amp=amp, eval_jsonl=eval_jsonl, out_dir=out_dir,
            )
            if args.lr_schedule == "eval_plateau" and ev_sum0 and (eff_cooldown_from <= 0 or start_it >= eff_cooldown_from):
                best_bench = _eval_summary_metric(ev_sum0, args.eval_lr_metric)
                eval_no_improve = 0
                log(out_dir, f"eval_plateau anchor at iter {start_it}: {args.eval_lr_metric}={100.0*best_bench:.2f}% | lr={adaptive_lr:.2e}")

        it_iter = itertools.count(start_it + 1) if target_iterations <= 0 else range(start_it + 1, target_iterations + 1)
        for it in it_iter:
            if stop_flag["stop"]:
                break

            # R-NaD outer-loop refresh: snap frozen reference policy pi_ref <- ema every `rnad_every` iters
            if ref_model is not None and it > 1 and args.rnad_every > 0 and (it - 1) % args.rnad_every == 0:
                ref_model.load_state_dict(ema.state_dict())
                log(out_dir, f"R-NaD: refreshed frozen pi_ref <- ema at iter {it} (eta={args.rnad_eta:g})")

            # Historical own-run opponent pool rotation (uniform or PFSP weighted by (1 - wr)^2 + 0.05)
            if pool_model is not None and pool_snaps and it % max(args.pool_switch_every, 1) == 0:
                prev_pool_iter = pool_cur_iter
                if args.pool_pfsp and len(pool_wrs) == len(pool_snaps):
                    w_pf = torch.tensor([(max(0.0, 1.0 - wr) ** 2) + 0.05 for wr in pool_wrs], dtype=torch.float32, device=device)
                    pick_i = int(torch.multinomial(w_pf / w_pf.sum(), 1, generator=gen).item())
                else:
                    pick_i = int(torch.randint(len(pool_snaps), (1,), generator=gen, device=device).item())
                pool_cur_idx = pick_i
                pool_cur_iter, sd_pick = pool_snaps[pick_i]
                if pool_cur_iter != prev_pool_iter:
                    pool_model.load_state_dict(sd_pick)
                    if hasattr(col, "on_pool_switch"):
                        col.on_pool_switch()

            t0 = time.perf_counter()
            t0_w = time.time()
            if args.complete_games:
                cg_data, cstats = col.run(
                    model, amp, gen,
                    games_per_iter=args.games_per_iter,
                    pool_opp=pool_model, pool_frac=args.pool_frac,
                    priv_critic=priv_critic,
                )
            else:
                b, boot, cstats = col.run(model, amp, gen, pool_opp=pool_model, pool_frac=args.pool_frac)
            t1 = time.perf_counter()
            t1_w = time.time()
            total_games += cstats["games"]

            if args.complete_games:
                if not cg_data or cg_data["ids"].shape[0] == 0:
                    continue
                n_dec = int(cg_data["ids"].shape[0])
                cg_probs = cg_data["probs"].to(device)
                cg_start = cg_data["start"].to(device)
                cg_len = cg_data["length"].to(device)
                cg_rew = cg_data["reward"].to(device)
                cg_trunc = cg_data["truncated"].to(device)
                f_tgt_v, f_adv = complete_game_returns_and_advantages(
                    cg_probs, cg_start, cg_len, cg_rew, cg_trunc,
                    td_lambda=args.td_lambda, gae_lambda=args.gae_lambda,
                )
                luck_str = ""
                ctx_l = None
                luck_m_d = None
                if (luck_corr is not None or priv_critic is not None) and "luck_m" in cg_data:
                    cg_act_d = cg_data["action"].to(device)
                    ctx_l = extract_luck_ctx(
                        cg_probs,
                        cg_data["floats"].to(device),
                        cg_act_d,
                        cg_data["legal"].to(device),
                    )
                    luck_m_d = cg_data["luck_m"].to(device)
                    if luck_corr is not None:
                        lres = luck_corr.apply_out_of_sample(
                            ctx_l, luck_m_d, cg_probs, cg_act_d,
                            cg_start, cg_len, cg_rew, cg_trunc,
                            val_lambda=float(args.luck_td_lambda),
                            gae_lambda=float(args.gae_lambda),
                            apply_to_adv=bool(args.luck_adv),
                        )
                        if lres["active"]:
                            f_tgt_v = lres["tgt_v"]
                            if args.luck_adv:
                                f_adv = lres["adv"]
                        luck_corr.fit(ctx_l, luck_m_d, lres["fit_target"])
                        st_l = (
                            "ON"
                            if lres["active"]
                            else (f"w{luck_corr.updates}/{args.luck_warmup}" if luck_corr.updates < args.luck_warmup else "gate")
                        )
                        luck_str += (
                            f" | luck_m({st_l},dv={lres['dvar_ratio']:.3f},"
                            f"zv={lres['zvar_ratio']:.3f},z={lres['max_act_z']:.1f}s)"
                        )
                    if priv_critic is not None and "priv_ids" in cg_data and "priv_floats" in cg_data:
                        pres = priv_critic.compute_double_luck_gae(
                            cg_probs, ctx_l,
                            cg_data["ids"], cg_data["floats"],
                            cg_data["priv_ids"], cg_data["priv_floats"],
                            luck_m_d, cg_act_d,
                            cg_start, cg_len, cg_rew, cg_trunc,
                            gae_lambda=float(args.gae_lambda),
                        )
                        if pres["active"]:
                            f_adv = pres["adv"]
                        y_sc_priv = f_tgt_v[:, 0] + 0.5 * f_tgt_v[:, 2]
                        priv_critic.fit(
                            cg_probs, ctx_l,
                            cg_data["ids"], cg_data["floats"],
                            cg_data["priv_ids"], cg_data["priv_floats"],
                            y_sc_priv, luck_m_d, pres["delta_priv"],
                        )
                        st_p = (
                            "ON"
                            if pres["active"]
                            else (f"w{priv_critic.updates}/{args.luck_warmup}" if priv_critic.updates < args.luck_warmup else "gate")
                        )
                        luck_str += (
                            f" | priv_g({st_p},br={pres['brier_pub']:.4f}->{pres['brier_priv']:.4f},"
                            f"td={pres['td_var_ratio']:.3f},av={pres['adv_var_ratio']:.3f})"
                        )
                    del ctx_l, luck_m_d, cg_act_d
                cg_qexp = cg_data["q_exp"].to(device)
                cg_qpick = cg_data["q_pick"].to(device)
                f_q_tgt, f_q_adv = complete_game_sarsa_targets(
                    cg_qexp, cg_qpick, cg_start, cg_len, cg_rew, cg_trunc,
                )
                f_q_sp = cg_data["q_spread"].to(device)
                f_eg_ok = cg_data["eg_ok"].to(device)
                eg_solved_all = int(f_eg_ok.sum().item())
                if eg_solved_all > 0:
                    ev = cg_data["eg_val"].to(device)[f_eg_ok].float().clamp(0.0, 1.0)
                    f_tgt_v = f_tgt_v.clone()
                    f_tgt_v[f_eg_ok] = torch.stack([ev, 1.0 - ev, torch.zeros_like(ev)], dim=-1)
                f_ids = f_fl = f_leg = f_act = f_slp = None
                f_ppu = f_ppm = f_ppok = f_pids = f_pfl = None
            else:
                luck_str = ""
                eg_solved_all = 0
                f_eg_ok = None
                # Targets (raw unnormalized GAE + Expected SARSA + Dual PP)
                adv, tgt_v = compute_gae_and_returns(
                    b, boot, lam_adv=args.gae_lambda, lam_val=args.td_lambda,
                    gamma=args.gamma, timeout_loss=args.timeout_loss,
                )
                q_tgt, q_adv = compute_sarsa_targets(
                    b, boot, tgt_v=tgt_v, gamma=args.gamma,
                    timeout_loss=args.timeout_loss, q_td_mix=args.q_td_mix,
                )
                pp_u, pp_m, pp_ok = compute_pp_targets(b)

                # Eligible decisions: valid & non-forced & learner-controlled
                elig = b["valid"] & (~b["forced"]) & b["learner_mask"]
                idx_elig = torch.nonzero(elig.reshape(-1), as_tuple=False).squeeze(1)
                n_dec = int(idx_elig.numel())
                if n_dec == 0:
                    continue

                f_ids = b["ids"].reshape(-1, b["ids"].shape[-1])[idx_elig]
                f_fl = b["floats"].reshape(-1, b["floats"].shape[-1])[idx_elig]
                f_leg = b["legal"].reshape(-1, b["legal"].shape[-1])[idx_elig]
                f_act = b["action"].reshape(-1)[idx_elig]
                f_slp = b["safe_logp"].reshape(-1, b["safe_logp"].shape[-1])[idx_elig]
                f_adv = adv.reshape(-1)[idx_elig]
                f_tgt_v = tgt_v.reshape(-1, 3)[idx_elig]
                f_q_tgt = q_tgt.reshape(-1)[idx_elig]
                f_q_sp = b["q_spread"].reshape(-1)[idx_elig]
                f_q_adv = q_adv.reshape(-1)[idx_elig]
                f_ppu = pp_u.reshape(-1, 4, 2)[idx_elig]
                f_ppm = pp_m.reshape(-1, 3)[idx_elig]
                f_ppok = pp_ok.reshape(-1)[idx_elig]
                f_pids = b["priv_ids"].reshape(-1, b["priv_ids"].shape[-1])[idx_elig] if "priv_ids" in b else None
                f_pfl = b["priv_floats"].reshape(-1, b["priv_floats"].shape[-1])[idx_elig] if "priv_floats" in b else None

            if args.adv_winsor > 0.0:
                f_adv = f_adv.clamp(-args.adv_winsor, args.adv_winsor)

            # Diagnostics before subsampling: Q_adv vs GAE correlation & Q spread
            q_sp_mean = float(f_q_sp.mean().item())
            raw_adv_rms = float(f_adv.float().pow(2).mean().sqrt().item())
            qa_c = f_q_adv.float() - f_q_adv.float().mean()
            ad_c = f_adv.float() - f_adv.float().mean()
            q_cor = float(((qa_c * ad_c).sum() / (qa_c.norm() * ad_c.norm()).clamp_min(1e-8)).item())

            if args.adv_target_rms > 0.0:
                f_adv = ad_c * (float(args.adv_target_rms) / max(raw_adv_rms, 1e-4))
                if args.adv_winsor > 0.0:
                    f_adv = f_adv.clamp(-args.adv_winsor, args.adv_winsor)
            adv_rms = float(f_adv.float().pow(2).mean().sqrt().item())

            # Advantage / row filtering
            all_true = torch.ones(n_dec, dtype=torch.bool, device=device)
            if args.adv_filt_mode == "q_spread":
                kept_idx, row_w = q_spread_subsample(
                    f_q_sp, all_true, None,
                    keep_frac=args.q_spread_keep, floor_frac=args.q_spread_floor,
                    iteration=it, warmup=args.q_spread_warmup, generator=gen,
                )
            elif args.adv_filt_mode == "ht":
                kept_idx, row_w = ht_subsample(
                    f_adv.abs(), all_true, None,
                    top_frac=args.ht_top_frac, low_frac=args.ht_low_frac, generator=gen,
                )
            elif args.adv_filt_mode == "abs":
                thresh = max(float(torch.quantile(f_adv.abs().float(), args.adv_filt_rate).item()), args.adv_filt_thresh)
                kept_idx = torch.nonzero(f_adv.abs() >= thresh, as_tuple=False).squeeze(1)
                if kept_idx.numel() == 0:
                    kept_idx = torch.arange(n_dec, device=device)
                row_w = torch.ones(kept_idx.numel(), dtype=torch.float32, device=device)
            else:
                kept_idx = torch.arange(n_dec, device=device)
                row_w = torch.ones(n_dec, dtype=torch.float32, device=device)

            n_kept = int(kept_idx.numel())
            kept_adv_rms = float(f_adv[kept_idx].float().pow(2).mean().sqrt().item())
            bptt_k = max(1, int(args.bptt_len))
            bptt_chunks = None
            perm_c = None
            n_chunks = 0
            val_unfilt = bool(args.val_unfiltered)
            use_jepa_iter = bool(
                args.complete_games
                and (not use_rec)
                and args.jepa_w > 0.0
                and getattr(model, "jepa_head", None) is not None
                and getattr(ema, "jepa_head", None) is not None
            )
            f_tgt_v_full = f_tgt_v if use_jepa_iter else None
            if args.complete_games and use_rec:
                bptt_chunks = build_bptt_chunks(
                    cg_data, f_adv, f_tgt_v, f_q_tgt, kept_idx, row_w,
                    seq_len=bptt_k, device=device, val_unfiltered=val_unfilt,
                    include_priv=bool(cfg.belief_head and args.bel_w > 0.0),
                )
                if not bptt_chunks:
                    continue
                n_chunks = int(bptt_chunks["n_chunks"].item())
                perm_c = torch.randperm(n_chunks, generator=gen, device=device)
                perm = perm_w = perm_vw = None
            else:
                if val_unfilt:
                    w_full = torch.zeros(n_dec, dtype=torch.float32, device=device)
                    w_full[kept_idx] = row_w.float()
                    vw_full = torch.ones(n_dec, dtype=torch.float32, device=device)
                    shuf = torch.randperm(n_dec, generator=gen, device=device)
                    if args.complete_games:
                        f_ids = cg_data["ids"].to(device, non_blocking=True)
                        f_fl = cg_data["floats"].to(device, non_blocking=True)
                        f_leg = cg_data["legal"].to(device, non_blocking=True)
                        f_act = cg_data["action"].to(device, non_blocking=True)
                        f_slp = cg_data["safe_logp"].to(device, non_blocking=True)
                    perm = shuf
                    perm_w = w_full[shuf]
                    perm_vw = vw_full[shuf]
                else:
                    shuf = torch.randperm(n_kept, generator=gen, device=device)
                    if args.complete_games:
                        # Upload ONLY the kept rows from CPU to GPU (minimal VRAM + fast PCIe)
                        kept_cpu = kept_idx.cpu()
                        f_ids = cg_data["ids"][kept_cpu].to(device, non_blocking=True)
                        f_fl = cg_data["floats"][kept_cpu].to(device, non_blocking=True)
                        f_leg = cg_data["legal"][kept_cpu].to(device, non_blocking=True)
                        f_act = cg_data["action"][kept_cpu].to(device, non_blocking=True)
                        f_slp = cg_data["safe_logp"][kept_cpu].to(device, non_blocking=True)
                        f_adv = f_adv[kept_idx]
                        f_tgt_v = f_tgt_v[kept_idx]
                        f_q_tgt = f_q_tgt[kept_idx]
                        perm = shuf
                        perm_w = row_w[shuf]
                    else:
                        perm = kept_idx[shuf]
                        perm_w = row_w[shuf]
                    perm_vw = None

            lr, magnet, sched_step, in_cd = lr_and_magnet_v13(
                seen, it,
                schedule=args.lr_schedule,
                start_step=args.start_step,
                schedule_decisions=args.schedule_decisions,
                lr_coef=args.lr_coef, lr_decay=args.lr_decay,
                lr_ceil=args.lr_ceil, lr_floor=args.lr_floor,
                lr_warmup_iters=args.lr_warmup_iters,
                adaptive_lr=adaptive_lr,
                desired_kl_end=args.desired_kl_end,
                magnet_coef=args.magnet_coef, magnet_decay=args.magnet_decay,
                magnet_ceil=args.magnet_ceil, magnet_floor=args.magnet_floor,
                magnet_fixed=args.magnet_fixed,
                cooldown_from=eff_cooldown_from, cooldown_iters=args.cooldown_iters,
            )
            in_opt_warmup = opt_warmup_total > 0 and opt_warmup_done < opt_warmup_total
            if in_opt_warmup:
                w_prog = float(opt_warmup_done + 1) / float(opt_warmup_total)
                lr = lr * (0.05 + 0.95 * w_prog)
            freeze_base = int(args.trunk_freeze_iters) > 0 and it <= int(args.trunk_freeze_iters)
            cur_new_mult = float(args.new_param_lr_mult)
            if cur_new_mult > 1.0:
                if eff_cooldown_from > 0 and it >= eff_cooldown_from:
                    cur_new_mult = 1.0
                elif eff_cooldown_from > int(args.trunk_freeze_iters) and it > int(args.trunk_freeze_iters):
                    # Smoothly decay differential LR from new_param_lr_mult -> 2.0 across pre-cooldown phase
                    prog = float(it - int(args.trunk_freeze_iters)) / float(max(1, eff_cooldown_from - int(args.trunk_freeze_iters)))
                    cur_new_mult = max(2.0, cur_new_mult * (1.0 - prog) + 2.0 * prog)
            set_opt_lr(opt, lr, args.optimizer, new_mult=cur_new_mult, freeze_base=freeze_base)
            magnet_t = torch.tensor(magnet, dtype=torch.float32, device=device)

            # Precompute frozen R-NaD reference log-probs once per iter (compiled policy_only pass on policy-active rows only!)
            t_prep_done = time.perf_counter()
            ub = args.microbatch if args.microbatch > 0 else args.minibatch
            ub_r_rows = min(16384, max(ub, 8192))
            c_ref_slp = None
            f_ref_slp = None
            if ref_model is not None:
                ref_model.eval()
                with torch.no_grad():
                    if bptt_chunks is not None:
                        c_ref_slp = torch.zeros_like(bptt_chunks["safe_logp"], dtype=torch.float16)
                        pol_c_idx = torch.nonzero(bptt_chunks["row_w"].sum(dim=1) > 1e-6, as_tuple=False).squeeze(1)
                        n_pol_c = int(pol_c_idx.numel())
                        ub_r = max(1, ub_r_rows // bptt_k)
                        for rs in range(0, n_pol_c, ub_r):
                            sl_r = pol_c_idx[rs:rs + ub_r]
                            m_r = int(sl_r.numel())
                            ids_r = bptt_chunks["ids"][sl_r].reshape(-1, bptt_chunks["ids"].shape[-1])
                            fl_r = bptt_chunks["floats"][sl_r].reshape(-1, bptt_chunks["floats"].shape[-1])
                            leg_r = bptt_chunks["legal"][sl_r].reshape(-1, bptt_chunks["legal"].shape[-1])
                            rfn = ref_pol_fn if m_r == ub_r else _ref_pol_slp_bptt
                            slp_r = rfn(ref_model, ids_r, fl_r, leg_r, bptt_chunks["h_init"][sl_r], bptt_k, amp)
                            c_ref_slp[sl_r] = slp_r.view(m_r, bptt_k, -1)
                    else:
                        f_ref_slp = torch.zeros_like(f_slp, dtype=torch.float16)
                        for rs in range(0, f_ids.shape[0], ub_r_rows):
                            r_end = min(f_ids.shape[0], rs + ub_r_rows)
                            rfn = ref_pol_fn if (r_end - rs) == ub_r_rows else _ref_pol_slp_flat
                            f_ref_slp[rs:r_end] = rfn(ref_model, f_ids[rs:r_end], f_fl[rs:r_end], f_leg[rs:r_end], amp)

            # Precompute stop-gradient EMA JEPA targets (Standard / Delta / Stochastic Afterstate JEPA) once per iter
            is_stoch_jepa = bool(use_jepa_iter and getattr(model.jepa_head, "is_stochastic", False))
            jepa_ema_proj_all = None
            jepa_ema_cls_all = None
            jepa_ema_act_all = None
            jepa_opp_idx_all = None
            jepa_next_idx = None
            jepa_valid_all = None
            jepa_orig_idx = None
            if use_jepa_iter:
                j_k = max(1, int(args.jepa_steps))
                st_j = cg_data["start"].to(device=device, dtype=torch.long)
                ln_j = cg_data["length"].to(device=device, dtype=torch.long)
                end_j = torch.repeat_interleave(st_j + ln_j, ln_j)           # [n_dec]
                ar_j = torch.arange(n_dec, device=device, dtype=torch.long)
                nxt_cols, val_cols = [], []
                for step_k in range(1, j_k + 1):
                    vk = (ar_j + step_k) < end_j
                    nxt_cols.append(torch.where(vk, ar_j + step_k, ar_j))
                    val_cols.append(vk)
                jepa_next_idx = torch.stack(nxt_cols, dim=1)                 # [n_dec, K]
                jepa_valid_all = torch.stack(val_cols, dim=1)                # [n_dec, K]
                jepa_orig_idx = None if val_unfilt else kept_idx
                p_dim = int(ema.jepa_head.proj_dim)
                d_lat_j = int(ema.jepa_head.d_latent)
                d_act_j = int(ema.jepa_head.d_act)
                if args.jepa_delta or is_stoch_jepa:
                    jepa_ema_cls_all = torch.empty((n_dec, d_lat_j), dtype=torch.bfloat16, device=device)
                else:
                    jepa_ema_proj_all = torch.empty((n_dec, p_dim), dtype=torch.bfloat16, device=device)
                if j_k > 1 or is_stoch_jepa:
                    jepa_ema_act_all = torch.empty((n_dec, d_act_j), dtype=torch.bfloat16, device=device)
                if is_stoch_jepa and "opp_idx" in cg_data:
                    jepa_opp_idx_all = cg_data["opp_idx"].to(device=device, dtype=torch.long)
                ema.eval()
                with torch.no_grad():
                    for rs in range(0, n_dec, ub_r_rows):
                        r_end = min(n_dec, rs + ub_r_rows)
                        if val_unfilt:
                            ids_j, fl_j, leg_j, act_j = f_ids[rs:r_end], f_fl[rs:r_end], f_leg[rs:r_end], f_act[rs:r_end]
                        else:
                            ids_j = cg_data["ids"][rs:r_end].to(device, non_blocking=True)
                            fl_j = cg_data["floats"][rs:r_end].to(device, non_blocking=True)
                            leg_j = cg_data["legal"][rs:r_end].to(device, non_blocking=True)
                            act_j = cg_data["action"][rs:r_end].to(device, non_blocking=True)
                        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                            _, _, _, aux_e = ema(ids_j, fl_j.bfloat16() if amp else fl_j.float(), leg_j, return_aux=True, hard_mask=False)
                            if jepa_ema_cls_all is not None:
                                jepa_ema_cls_all[rs:r_end] = aux_e["cls"].bfloat16()
                            else:
                                proj_e = ema.jepa_head.project(aux_e["cls"])
                                jepa_ema_proj_all[rs:r_end] = proj_e.bfloat16()
                        if jepa_ema_act_all is not None:
                            bi_j = torch.arange(r_end - rs, device=device)
                            jepa_ema_act_all[rs:r_end] = aux_e["act_tokens"][bi_j, act_j.long()].bfloat16()

            def _gather_jepa_batch(sl_idx: torch.Tensor):
                if jepa_ema_proj_all is None and jepa_ema_cls_all is None:
                    return None, None, None, None, None, None
                orig = sl_idx if jepa_orig_idx is None else jepa_orig_idx[sl_idx]
                ni = jepa_next_idx[orig]                                     # [B, K]
                pi = torch.cat([orig.unsqueeze(1), ni[:, :-1]], dim=1)       # [B, K]
                if jepa_ema_cls_all is not None:
                    ed_f = jepa_ema_cls_all[ni].float() - jepa_ema_cls_all[pi].float()
                    with torch.no_grad():
                        ep = ema.jepa_head.project(ed_f).bfloat16()          # [B, K, P]
                    ed = ed_f.bfloat16()                                     # [B, K, d]
                else:
                    ep = jepa_ema_proj_all[ni]                               # [B, K, P]
                    ed = None
                ea = jepa_ema_act_all[ni[:, :-1]] if (jepa_ema_act_all is not None and ni.shape[1] > 1) else None
                if jepa_opp_idx_all is not None and jepa_ema_act_all is not None:
                    oi = jepa_opp_idx_all[pi]                                # [B, K]
                    eo = jepa_ema_act_all[oi.clamp_min(0)]                   # [B, K, d_act]
                    eo = torch.where((oi >= 0).unsqueeze(-1), eo, torch.zeros_like(eo))
                else:
                    eo = None
                tv = f_tgt_v_full[ni]                                        # [B, K, 3]
                vl = jepa_valid_all[orig]                                    # [B, K]
                return ep, ea, ed, eo, tv, vl
            t_ref_done = time.perf_counter()

            def _run_grad_audit() -> dict[str, float]:
                saved_rg = [(p, p.requires_grad) for p in model.parameters()]
                for p, _ in saved_rg:
                    p.requires_grad_(True)
                try:
                    if bptt_chunks is not None:
                        sl_cg = perm_c[:min(max(1, 2048 // bptt_k), n_chunks)]
                        c_pi_g = bptt_chunks["priv_ids"][sl_cg].reshape(-1, *bptt_chunks["priv_ids"].shape[2:]) if "priv_ids" in bptt_chunks else None
                        c_pf_g = bptt_chunks["priv_floats"][sl_cg].reshape(-1, *bptt_chunks["priv_floats"].shape[2:]) if "priv_floats" in bptt_chunks else None
                        return measure_trunk_grad_split(
                            model,
                            bptt_chunks["ids"][sl_cg].reshape(-1, bptt_chunks["ids"].shape[-1]),
                            bptt_chunks["floats"][sl_cg].reshape(-1, bptt_chunks["floats"].shape[-1]),
                            bptt_chunks["legal"][sl_cg].reshape(-1, bptt_chunks["legal"].shape[-1]),
                            bptt_chunks["action"][sl_cg].reshape(-1),
                            bptt_chunks["safe_logp"][sl_cg].reshape(-1, bptt_chunks["safe_logp"].shape[-1]),
                            bptt_chunks["adv"][sl_cg].reshape(-1),
                            bptt_chunks["tgt_v"][sl_cg].reshape(-1, 3),
                            bptt_chunks["q_tgt"][sl_cg].reshape(-1),
                            None, None, None, c_pi_g, c_pf_g,
                            amp=amp, clip=args.clip, kl_coef=args.kl_coef, magnet_t=magnet_t,
                            q_coef=args.q_coef, pp_w=args.pp_w, bel_w=args.bel_w,
                            policy_coef=args.policy_coef, vf_coef=args.vf_coef, magnet_kind=args.magnet_kind,
                            dual_clip=args.dual_clip, rnad_eta=args.rnad_eta,
                            ref_safe_logp=c_ref_slp[sl_cg].reshape(-1, c_ref_slp.shape[-1]) if c_ref_slp is not None else None,
                            row_w=bptt_chunks["row_w"][sl_cg].reshape(-1),
                            val_row_w=bptt_chunks["val_w"][sl_cg].reshape(-1) if val_unfilt else None,
                            val_rank_w=args.val_rank_w,
                            val_brier=use_val_brier,
                            h_in=bptt_chunks["h_init"][sl_cg], seq_len=bptt_k,
                        )
                    n_eff_g = n_dec if val_unfilt else n_kept
                    sl_g = perm[:min(2048, n_eff_g)]
                    jep_g, jea_g, jed_g, jeo_g, jtv_g, jvl_g = _gather_jepa_batch(sl_g)
                    return measure_trunk_grad_split(
                        model, f_ids[sl_g], f_fl[sl_g], f_leg[sl_g], f_act[sl_g], f_slp[sl_g],
                        f_adv[sl_g], f_tgt_v[sl_g], f_q_tgt[sl_g],
                        f_ppu[sl_g] if f_ppu is not None else None,
                        f_ppm[sl_g] if f_ppm is not None else None,
                        f_ppok[sl_g] if f_ppok is not None else None,
                        f_pids[sl_g] if f_pids is not None else None,
                        f_pfl[sl_g] if f_pfl is not None else None,
                        amp=amp, clip=args.clip, kl_coef=args.kl_coef, magnet_t=magnet_t,
                        q_coef=args.q_coef, pp_w=args.pp_w, bel_w=args.bel_w,
                        policy_coef=args.policy_coef, vf_coef=args.vf_coef, magnet_kind=args.magnet_kind,
                        dual_clip=args.dual_clip, rnad_eta=args.rnad_eta,
                        ref_safe_logp=f_ref_slp[sl_g] if f_ref_slp is not None else None,
                        row_w=perm_w[:min(2048, n_eff_g)],
                        val_row_w=perm_vw[:min(2048, n_eff_g)] if perm_vw is not None else None,
                        val_rank_w=args.val_rank_w,
                        val_brier=use_val_brier,
                        jepa_w=args.jepa_w, jepa_val_equiv_w=args.jepa_val_equiv_w,
                        jepa_var_w=args.jepa_var_w, jepa_trunk_scale=args.jepa_trunk_scale,
                        jepa_delta=args.jepa_delta,
                        jepa_ema_proj=jep_g, jepa_ema_act=jea_g, jepa_ema_delta=jed_g,
                        jepa_ema_opp_act=jeo_g, jepa_tgt_v=jtv_g, jepa_valid=jvl_g,
                    )
                finally:
                    for p, rg in saved_rg:
                        p.requires_grad_(rg)

            # Startup gradient-pull audit right before the very first optimizer step
            if it == start_it + 1:
                gs0 = _run_grad_audit()
                log(out_dir, f"grad check (start iter {it} pre-step): {_format_grad_split(gs0)}")

            # Keep requires_grad=True on all params so torch.compile NEVER recompiles at iter trunk_freeze_iters+1;
            # during freeze_base, clear base param grads right before clip_grad_norm_ & opt.step()!
            base_params_freeze = (
                [p for pname, p in model.named_parameters() if not pname.startswith(_NEW_MEM_PREFIXES)]
                if freeze_base
                else None
            )

            model.train()
            mb = args.minibatch
            ub = args.microbatch if args.microbatch > 0 else mb
            sums_t: dict[str, torch.Tensor] = {}
            opt_steps = 0
            grad_norm_t = torch.zeros((), dtype=torch.float32, device=device)

            if bptt_chunks is not None:
                # Recurrent K-step Truncated BPTT PPO over contiguous trajectory chunks (zero per-microbatch GPU syncs!)
                mb_c = max(1, mb // bptt_k)
                ub_c = max(1, ub // bptt_k)
                c_ids = bptt_chunks["ids"]
                c_fl = bptt_chunks["floats"]
                c_leg = bptt_chunks["legal"]
                c_act = bptt_chunks["action"]
                c_slp = bptt_chunks["safe_logp"]
                c_adv = bptt_chunks["adv"]
                c_tv = bptt_chunks["tgt_v"]
                c_qt = bptt_chunks["q_tgt"]
                c_w = bptt_chunks["row_w"]
                c_vw = bptt_chunks["val_w"]
                c_h = bptt_chunks["h_init"]
                c_pids = bptt_chunks.get("priv_ids")
                c_pfl = bptt_chunks.get("priv_floats")
                for s in range(0, n_chunks, mb_c):
                    grp_c = perm_c[s:s + mb_c]
                    if grp_c.numel() < max(4, 64 // bptt_k):
                        continue
                    g_pw_mean = c_w[grp_c].mean()
                    g_vw_mean = c_vw[grp_c].mean() if val_unfilt else g_pw_mean
                    opt.zero_grad(set_to_none=True)
                    g_nc = int(grp_c.numel())
                    for k in range(0, g_nc, ub_c):
                        sl_c = grp_c[k:k + ub_c]
                        m_nc = int(sl_c.numel())
                        sl_w = c_w[sl_c].reshape(-1)
                        sl_vw = c_vw[sl_c].reshape(-1) if val_unfilt else None
                        sl_pi = c_pids[sl_c].reshape(-1, *c_pids.shape[2:]) if c_pids is not None else None
                        sl_pf = c_pfl[sl_c].reshape(-1, *c_pfl.shape[2:]) if c_pfl is not None else None
                        fn = step_fn if m_nc == ub_c else flat_rl_step_v13
                        loss, m = fn(
                            model,
                            c_ids[sl_c].reshape(-1, c_ids.shape[-1]),
                            c_fl[sl_c].reshape(-1, c_fl.shape[-1]),
                            c_leg[sl_c].reshape(-1, c_leg.shape[-1]),
                            c_act[sl_c].reshape(-1),
                            c_slp[sl_c].reshape(-1, c_slp.shape[-1]),
                            c_adv[sl_c].reshape(-1),
                            c_tv[sl_c].reshape(-1, 3),
                            c_qt[sl_c].reshape(-1),
                            sl_w,
                            None, None, None, sl_pi, sl_pf,
                            amp=amp, clip=args.clip, policy_coef=args.policy_coef,
                            vf_coef=args.vf_coef, kl_coef=args.kl_coef, magnet_t=magnet_t,
                            q_coef=args.q_coef, pp_w=args.pp_w, bel_w=args.bel_w,
                            magnet_kind=args.magnet_kind,
                            dual_clip=args.dual_clip, rnad_eta=args.rnad_eta,
                            ref_safe_logp=c_ref_slp[sl_c].reshape(-1, c_ref_slp.shape[-1]) if c_ref_slp is not None else None,
                            val_row_w=sl_vw,
                            pol_w_mean=g_pw_mean,
                            val_w_mean=g_vw_mean if val_unfilt else None,
                            val_rank_w=args.val_rank_w,
                            val_brier=use_val_brier,
                            h_in=c_h[sl_c], seq_len=bptt_k,
                        )
                        scale_t = float(m_nc) / float(g_nc)
                        (loss * scale_t).backward()
                        for mk, mv in m.items():
                            sums_t[mk] = (sums_t[mk] + mv * scale_t) if mk in sums_t else (mv * scale_t)
                    if base_params_freeze is not None:
                        for p in base_params_freeze:
                            p.grad = None
                    gn_t = torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                    opt.step()
                    grad_norm_t = grad_norm_t + gn_t.float()
                    opt_steps += 1
            else:
                n_loop = n_dec if val_unfilt else n_kept
                for s in range(0, n_loop, mb):
                    grp = perm[s:s + mb]
                    grp_w = perm_w[s:s + mb]
                    grp_vw = perm_vw[s:s + mb] if perm_vw is not None else None
                    g_len = int(grp.numel())
                    if g_len < 64:
                        continue
                    g_pw_mean = grp_w.mean()
                    g_vw_mean = grp_vw.mean() if grp_vw is not None else None
                    opt.zero_grad(set_to_none=True)
                    for k in range(0, g_len, ub):
                        sl = grp[k:k + ub]
                        sl_w = grp_w[k:k + ub]
                        sl_vw = grp_vw[k:k + ub] if grp_vw is not None else None
                        m_len = int(sl.numel())
                        jep_b, jea_b, jed_b, jeo_b, jtv_b, jvl_b = _gather_jepa_batch(sl)
                        fn = step_fn if m_len == ub else flat_rl_step_v13
                        loss, m = fn(
                            model, f_ids[sl], f_fl[sl], f_leg[sl], f_act[sl], f_slp[sl],
                            f_adv[sl], f_tgt_v[sl], f_q_tgt[sl], sl_w,
                            f_ppu[sl] if f_ppu is not None else None,
                            f_ppm[sl] if f_ppm is not None else None,
                            f_ppok[sl] if f_ppok is not None else None,
                            f_pids[sl] if f_pids is not None else None,
                            f_pfl[sl] if f_pfl is not None else None,
                            amp=amp, clip=args.clip, policy_coef=args.policy_coef,
                            vf_coef=args.vf_coef, kl_coef=args.kl_coef, magnet_t=magnet_t,
                            q_coef=args.q_coef, pp_w=args.pp_w, bel_w=args.bel_w,
                            magnet_kind=args.magnet_kind,
                            dual_clip=args.dual_clip, rnad_eta=args.rnad_eta,
                            ref_safe_logp=f_ref_slp[sl] if f_ref_slp is not None else None,
                            val_row_w=sl_vw,
                            pol_w_mean=g_pw_mean,
                            val_w_mean=g_vw_mean,
                            val_rank_w=args.val_rank_w,
                            val_brier=use_val_brier,
                            jepa_w=args.jepa_w, jepa_val_equiv_w=args.jepa_val_equiv_w,
                            jepa_var_w=args.jepa_var_w, jepa_trunk_scale=args.jepa_trunk_scale,
                            jepa_pol_w=args.jepa_pol_w, jepa_delta=args.jepa_delta,
                            jepa_ema_proj=jep_b, jepa_ema_act=jea_b, jepa_ema_delta=jed_b,
                            jepa_ema_opp_act=jeo_b, jepa_tgt_v=jtv_b, jepa_valid=jvl_b,
                        )
                        scale = m_len / float(g_len)
                        (loss * scale).backward()
                        for mk, mv in m.items():
                            sums_t[mk] = (sums_t[mk] + mv * scale) if mk in sums_t else (mv * scale)
                    if base_params_freeze is not None:
                        for p in base_params_freeze:
                            p.grad = None
                    gn_t = torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                    opt.step()
                    grad_norm_t = grad_norm_t + gn_t.float()
                    opt_steps += 1

            # Optional TRPO "Vine" policy-only counterfactual PPO steps (vf_coef=0 so value calibration stays untouched)
            vine_str = ""
            vine_d = cg_data.get("vine") if (args.complete_games and isinstance(cg_data, dict)) else None
            if vine_d is not None and args.vine_coef > 0.0 and int(vine_d["ids"].shape[0]) >= 64:
                v_ids = vine_d["ids"].to(device, non_blocking=True)
                v_fl = vine_d["floats"].to(device, non_blocking=True)
                v_leg = vine_d["legal"].to(device, non_blocking=True)
                v_act = vine_d["action"].to(device, non_blocking=True)
                v_slp = vine_d["safe_logp"].to(device, non_blocking=True)
                v_adv = vine_d["adv"].to(device, non_blocking=True)
                v_w = vine_d["row_w"].to(device, non_blocking=True)
                v_h = vine_d["h_prev"].to(device, non_blocking=True) if "h_prev" in vine_d else None
                n_v = int(v_ids.shape[0])
                v_ref_slp = None
                if ref_model is not None:
                    ref_model.eval()
                    v_ref_slp = torch.zeros_like(v_slp, dtype=torch.float16)
                    with torch.no_grad():
                        for rs in range(0, n_v, ub_r_rows):
                            re_i = min(n_v, rs + ub_r_rows)
                            if v_h is not None:
                                v_ref_slp[rs:re_i] = _ref_pol_slp_bptt(
                                    ref_model, v_ids[rs:re_i], v_fl[rs:re_i], v_leg[rs:re_i], v_h[rs:re_i], 1, amp,
                                )
                            else:
                                v_ref_slp[rs:re_i] = _ref_pol_slp_flat(
                                    ref_model, v_ids[rs:re_i], v_fl[rs:re_i], v_leg[rs:re_i], amp,
                                )
                v_zero_tgt = torch.zeros((ub, 3), dtype=torch.float32, device=device)
                v_zero_q = torch.zeros((ub,), dtype=torch.float32, device=device)
                v_perm = torch.randperm(n_v, generator=gen, device=device)
                v_steps = 0
                for s in range(0, n_v, mb):
                    grp_v = v_perm[s : s + mb]
                    g_nv = int(grp_v.numel())
                    if g_nv < 64:
                        continue
                    g_vw_mean = v_w[grp_v].mean()
                    opt.zero_grad(set_to_none=True)
                    for k in range(0, g_nv, ub):
                        sl_v = grp_v[k : k + ub]
                        m_nv = int(sl_v.numel())
                        loss_v, _ = flat_rl_step_v13(
                            model,
                            v_ids[sl_v], v_fl[sl_v], v_leg[sl_v], v_act[sl_v], v_slp[sl_v],
                            v_adv[sl_v], v_zero_tgt[:m_nv], v_zero_q[:m_nv], v_w[sl_v],
                            None, None, None, None, None,
                            amp=amp, clip=args.clip, policy_coef=float(args.vine_coef),
                            vf_coef=0.0, kl_coef=args.kl_coef, magnet_t=magnet_t,
                            q_coef=0.0, pp_w=0.0, bel_w=0.0,
                            magnet_kind=args.magnet_kind,
                            dual_clip=args.dual_clip, rnad_eta=args.rnad_eta,
                            ref_safe_logp=v_ref_slp[sl_v] if v_ref_slp is not None else None,
                            pol_w_mean=g_vw_mean,
                            val_rank_w=0.0,
                            val_brier=False,
                            h_in=v_h[sl_v] if v_h is not None else None,
                            seq_len=1,
                        )
                        (loss_v * (float(m_nv) / float(g_nv))).backward()
                    if base_params_freeze is not None:
                        for p in base_params_freeze:
                            p.grad = None
                    gn_v = torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                    opt.step()
                    grad_norm_t = grad_norm_t + gn_v.float()
                    opt_steps += 1
                    v_steps += 1
                v_rms = float(v_adv.float().pow(2).mean().sqrt().item())
                v_pairs = int(cstats.get("vine_pairs", n_v // 2))
                v_term_pct = 100.0 * float(cstats.get("vine_term", 0)) / max(2 * v_pairs, 1)
                vine_str = f" | vine({v_pairs}p,{v_steps}st,rms={v_rms:.3f},tm={v_term_pct:.0f}%)"
                del v_ids, v_fl, v_leg, v_act, v_slp, v_adv, v_w, v_h, v_ref_slp

            sums = {k: float(v.item()) for k, v in sums_t.items()}
            grad_norm_sum = float(grad_norm_t.item())
            update_ema(ema, model, args.ema)
            last_done_it = it
            # Loxias-style post-update end-of-iter KL probe: KL(pi_new || pi_old) on up to kl_probe_rows rows
            kl_iter = 0.0
            if n_kept > 0 and opt_steps > 0:
                probe_rows = max(4096, int(args.kl_probe_rows))
                with torch.no_grad():
                    model.eval()
                    kl_num_t = torch.zeros((), device=device, dtype=torch.float32)
                    kl_den_t = torch.zeros((), device=device, dtype=torch.float32)
                    if bptt_chunks is not None:
                        n_probe_ck = min(max(1, probe_rows // bptt_k), n_chunks)
                        ck_step = max(1, ub // bptt_k)
                        for cs in range(0, n_probe_ck, ck_step):
                            sl_ck = perm_c[cs:min(cs + ck_step, n_probe_ck)]
                            ids_k = bptt_chunks["ids"][sl_ck].reshape(-1, bptt_chunks["ids"].shape[-1])
                            fl_k = bptt_chunks["floats"][sl_ck].reshape(-1, bptt_chunks["floats"].shape[-1])
                            leg_u8_k = bptt_chunks["legal"][sl_ck].reshape(-1, bptt_chunks["legal"].shape[-1])
                            slp_k = bptt_chunks["safe_logp"][sl_ck].reshape(-1, bptt_chunks["safe_logp"].shape[-1])
                            w_k = bptt_chunks["row_w"][sl_ck].reshape(-1)
                            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                                lg_k, _ = model(
                                    ids_k, fl_k.bfloat16() if amp else fl_k.float(), leg_u8_k,
                                    policy_only=True, h_in=bptt_chunks["h_init"][sl_ck], seq_len=bptt_k,
                                )
                            leg_k = leg_u8_k > 0
                            lp_new = torch.log_softmax(lg_k.float().masked_fill(~leg_k, NEG_LOGIT), dim=-1)
                            p_new = torch.where(leg_k, lp_new.exp(), torch.zeros_like(lp_new))
                            kl_rows = torch.where(leg_k, p_new * (lp_new - slp_k.float()), torch.zeros_like(lp_new)).sum(dim=-1)
                            kl_num_t = kl_num_t + (kl_rows * w_k).sum()
                            kl_den_t = kl_den_t + w_k.sum()
                    else:
                        n_probe = min(probe_rows, int(perm.numel()))
                        for rs in range(0, n_probe, ub):
                            sl_k = perm[rs:min(rs + ub, n_probe)]
                            w_k = perm_w[rs:min(rs + ub, n_probe)]
                            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                                fl_k = f_fl[sl_k].bfloat16() if amp else f_fl[sl_k].float()
                                lg_k, _ = model(f_ids[sl_k], fl_k, f_leg[sl_k], policy_only=True)
                            leg_k = f_leg[sl_k] > 0
                            lp_new = torch.log_softmax(lg_k.float().masked_fill(~leg_k, NEG_LOGIT), dim=-1)
                            p_new = torch.where(leg_k, lp_new.exp(), torch.zeros_like(lp_new))
                            kl_rows = torch.where(leg_k, p_new * (lp_new - f_slp[sl_k].float()), torch.zeros_like(lp_new)).sum(dim=-1)
                            kl_num_t = kl_num_t + (kl_rows * w_k).sum()
                            kl_den_t = kl_den_t + w_k.sum()
                    kl_iter = float((kl_num_t / kl_den_t.clamp_min(1e-6)).item())
            seen += n_dec
            t2 = time.perf_counter()
            t2_w = time.time()
            gpu_str = gpu_mon.report([(t0_w, t1_w, "act"), (t1_w, t2_w, "tr")]) if gpu_mon is not None else ""

            # Live trunk gradient norm split diagnostic (also logged post-step on first iter)
            g_str = ""
            if it == start_it + 1 or (args.log_grad_split_every > 0 and it % args.log_grad_split_every == 0):
                gs = _run_grad_audit()
                g_str = f" | g_{_format_grad_split(gs)}"

            # Free large GPU chunk tensors immediately so they don't overlap with next iter's acting/build_bptt_chunks
            bptt_chunks = None
            c_ref_slp = None
            f_ref_slp = None
            jepa_ema_proj_all = None
            jepa_ema_cls_all = None
            jepa_ema_act_all = None
            jepa_opp_idx_all = None
            jepa_next_idx = None
            jepa_valid_all = None
            f_tgt_v_full = None

            # Optional historical own-run pool snapshot update (+ PFSP winrate tracking)
            pool_str = ""
            if pool_model is not None:
                n_pg = int(cstats["pool_games"])
                pwr_f = (cstats["pool_wins"] / n_pg) if n_pg > 0 else 0.5
                if n_pg > 0 and 0 <= pool_cur_idx < len(pool_wrs):
                    # Scale EMA step down on low-count switch iters so small samples don't swing PFSP
                    alpha_wr = 0.25 * min(1.0, n_pg / 500.0)
                    pool_wrs[pool_cur_idx] = (1.0 - alpha_wr) * pool_wrs[pool_cur_idx] + alpha_wr * float(pwr_f)
                if it % max(args.pool_every, 1) == 0:
                    store_bf16 = args.pool_size > 12
                    sd_new = {
                        k: (v.detach().cpu().to(torch.bfloat16) if (store_bf16 and v.is_floating_point()) else v.detach().cpu().clone())
                        for k, v in ema.state_dict().items()
                    }
                    pool_snaps.append((it, sd_new))
                    pool_wrs.append(0.50)
                    if len(pool_snaps) > args.pool_size:
                        if args.pool_stratified and len(pool_snaps) > 3:
                            # Evict the interior snapshot with the smallest iter-gap so full run depth is preserved
                            evict_i = min(
                                range(1, len(pool_snaps) - 1),
                                key=lambda j: pool_snaps[j + 1][0] - pool_snaps[j - 1][0],
                            )
                            pool_snaps.pop(evict_i)
                            pool_wrs.pop(evict_i)
                            if pool_cur_idx == evict_i:
                                pool_cur_idx = -1
                            elif pool_cur_idx > evict_i:
                                pool_cur_idx -= 1
                        else:
                            pool_snaps = pool_snaps[-args.pool_size:]
                            pool_wrs = pool_wrs[-args.pool_size:]
                            pool_cur_idx = max(-1, pool_cur_idx - 1)
                wr_s = f"{100.0 * pwr_f:.0f}%" if n_pg > 0 else "--"
                pool_str = f" | pool(n={len(pool_snaps)},s{pool_cur_iter}:{wr_s}/{n_pg}g)"

            eg_str = ""
            if args.ovo_per_step > 0 and args.eg_rescore > 0:
                eg_kept = int(f_eg_ok[kept_idx].sum().item()) if f_eg_ok is not None else 0
                eg_str = f" | eg1v1({eg_kept}/{eg_solved_all})"

            plr_str = ""
            if args.midgame_reset_frac > 0.0:
                plr_str = f" | plr(n={cstats.get('plr_size', 0)},rst={cstats.get('plr_restored', 0)},S={cstats.get('plr_mean_s', 0.0):.2f})"

            exp3_str = ""
            if team_exp3 is not None:
                exp3_str = f" | exp3(Neff={team_exp3.effective_n():,.0f},g={team_exp3.gamma:.2f})"
            if mut_exp3 is not None:
                if args.mut_exp3_above_median and mut_exp3.rounds < args.mut_exp3_warmup_rounds:
                    exp3_str += f" | mut_exp3(warm={mut_exp3.rounds}/{args.mut_exp3_warmup_rounds})"
                else:
                    mp_eff, _ = _mut_exp3_probs(
                        mut_exp3,
                        above_median=args.mut_exp3_above_median,
                        warmup_rounds=args.mut_exp3_warmup_rounds,
                    )
                    mp_t = torch.as_tensor(mp_eff, dtype=torch.float64)
                    mp_pos = mp_t[mp_t > 1e-12]
                    neff_m = float(torch.exp(-(mp_pos * mp_pos.log()).sum()).item()) if mp_pos.numel() > 0 else 0.0
                    exp3_str += f" | mut_exp3(top={col.mut_active_n}/{mut_exp3.k},Neff={neff_m:,.0f})"

            avg = {k: v / max(opt_steps, 1) for k, v in sums.items()}

            # Loxias-style KL-adaptive LR update: kl_ctrl = max(kl_iter, 0.5 * kl_step)
            # When desired_kl_end > 0, cooldown keeps the KL controller active while annealing desired_kl -> desired_kl_end!
            kl_step = avg.get("kl_data", 0.0)
            kl_ctrl = max(kl_iter, 0.5 * kl_step)
            use_kl_cd = args.lr_schedule == "adaptive" and args.desired_kl_end > 0.0
            cur_dkl = effective_desired_kl(
                it, args.desired_kl, args.desired_kl_end, eff_cooldown_from, args.cooldown_iters,
            )
            if in_opt_warmup and opt_steps > 0:
                opt_warmup_done += 1
                kl_low_streak = 0
                kl_high_streak = 0
            elif args.lr_schedule == "adaptive" and (not in_cd or use_kl_cd) and it > args.lr_warmup_iters and opt_steps > 0:
                adaptive_lr, kl_low_streak, kl_high_streak = step_adaptive_lr(
                    adaptive_lr,
                    kl_ctrl,
                    kl_low_streak,
                    kl_high_streak,
                    desired_kl=cur_dkl,
                    factor=args.kl_lr_factor,
                    high_mult=args.kl_high_mult,
                    low_mult=args.kl_low_mult,
                    up_patience=args.kl_up_patience,
                    down_patience=args.kl_down_patience,
                    lr_floor=args.lr_floor,
                    lr_ceil=args.lr_ceil,
                )

            mem_gb = (torch.cuda.max_memory_allocated(device) / (1024 ** 3)) if device.type == "cuda" else 0.0
            dt_tot = max(t2 - t0, 1e-3)
            rnad_str = f" kl_ref {avg.get('kl_ref', 0):.4f}" if args.rnad_eta > 0.0 else ""
            vrk_m_str = f" vrk {avg.get('vrk', 0):.4f}" if args.val_rank_w > 0.0 else ""
            if not use_jepa_iter:
                jepa_m_str = ""
            elif is_stoch_jepa:
                jepa_m_str = (
                    f" jepa {avg.get('jepa', 0):.4f}(acc={100*avg.get('jepa_cos', 0):.1f}%,"
                    f"ppl={avg.get('jepa_ppl', 0):.1f},veq={avg.get('jepa_veq', 0):.4f})"
                )
            else:
                jepa_cos_lbl = "dcos" if args.jepa_delta else "cos"
                jepa_m_str = (
                    f" jepa {avg.get('jepa', 0):.4f}({jepa_cos_lbl}={avg.get('jepa_cos', 0):.3f},veq={avg.get('jepa_veq', 0):.4f})"
                )
            klt_str = f"(tgt={cur_dkl:.4f})" if (in_cd and use_kl_cd) else ""
            cap_n = int(cstats.get("capped", 0))
            cap_str = f", cap={cap_n}({100.0 * cap_n / max(cstats['games'], 1):.1f}%)" if args.complete_games else ""
            lr_w_str = f"(w{opt_warmup_done}/{opt_warmup_total})" if in_opt_warmup else ""
            if freeze_base:
                lr_w_str += f"(frz_b,mem={lr*cur_new_mult:.1e})"
            elif cur_new_mult > 1.01:
                lr_w_str += f"(memx{cur_new_mult:.1f})"
            if getattr(model, "mem_attn_bias", None) is not None:
                _mb = model.mem_attn_bias.detach().float()
                mem_b_str = f" | mem_b={float(_mb.mean().item()):+.2f}({float(_mb.min().item()):+.2f}..{float(_mb.max().item()):+.2f})"
            else:
                mem_b_str = ""
            log(
                out_dir,
                f"iter {it} dec {n_dec:,} (kept {n_kept:,}, {args.adv_filt_mode}, rms={raw_adv_rms:.3f}->{kept_adv_rms:.2f}) "
                f"games {cstats['games']:,} ({cstats['games']/dt_tot:.0f} g/s, {n_dec/dt_tot:,.0f} dec/s{cap_str}) | "
                f"vce {avg.get('val', 0):.4f}{vrk_m_str} qce {avg.get('q', 0):.4f}(r={q_cor:+.2f},sp={q_sp_mean:.3f}) "
                f"pp {avg.get('pp', 0):.4f} bel {avg.get('bel', 0):.4f}{jepa_m_str} | "
                f"H {avg.get('H', 0):.3f} Hn {avg.get('Hn', 0):.3f} p99 {100*avg.get('p99', 0):.1f}% "
                f"clip {avg.get('clip', 0):.3f} KL {kl_step:.4f}/{kl_iter:.4f}{klt_str}{rnad_str} mag {magnet:.4f} gn {grad_norm_sum/max(opt_steps,1):.2f} | "
                f"lr {lr:.2e}{lr_w_str} steps {opt_steps} | act {t1-t0:.1f}s tr {t2-t1:.1f}s(p={t_prep_done-t1:.1f},r={t_ref_done-t_prep_done:.1f},b={t2-t_ref_done:.1f}) mem {mem_gb:.1f}GiB"
                f"{gpu_str}{g_str}{eg_str}{plr_str}{pool_str}{exp3_str}{luck_str}{vine_str}{mem_b_str}",
            )

            # Out-of-sample isotonically-calibrated WLD entropy & KL miscalibration audit (D treated as 0.5)
            if args.complete_games and args.val_cal_every > 0 and (it == start_it + 1 or it % args.val_cal_every == 0):
                cal = compute_isotonic_wld_calibration(
                    cg_data["probs"], cg_data["start"], cg_data["length"], cg_data["reward"],
                    cg_data.get("truncated"),
                )
                if cal.get("n", 0) > 0:
                    cal_pct = 100.0 * cal["cal_kl"] / max(cal["raw_bce"], 1e-6)
                    log(
                        out_dir,
                        f"val_iso_cal iter {it} (N={cal['n']:,} held-out, D=0.5): "
                        f"BCE {cal['raw_bce']:.4f} | Brier {cal['brier']:.4f} (iso {cal['iso_brier']:.4f}) | "
                        f"iso_H {cal['iso_H']:.4f} (iso_bce {cal['iso_bce']:.4f}) | "
                        f"cal_KL {cal['cal_kl']:.5f} ({cal_pct:.2f}% of raw, gap {cal['bce_gap']:+.5f}) | "
                        f"ece_iso {cal['ece_iso']:.4f} | skill {cal['skill']:.4f}",
                    )

            cd_last = bool(args.stop_after_cooldown and eff_cooldown_from > 0 and args.cooldown_iters > 0 and it >= eff_cooldown_from + args.cooldown_iters - 1)
            if eval_opps and args.eval_every > 0 and (it % args.eval_every == 0 or cd_last):
                ev_sum = run_eval_suite(
                    ema, eval_opps, iteration=it, games=args.eval_games,
                    tables=args.tables, teams=teams, shares=shares, threads=n_threads,
                    device=device, amp=amp, eval_jsonl=eval_jsonl, out_dir=out_dir,
                )
                if args.lr_schedule == "eval_plateau" and ev_sum and not cd_last:
                    bench_cur = _eval_summary_metric(ev_sum, args.eval_lr_metric)
                    if eff_cooldown_from > 0 and it < eff_cooldown_from:
                        log(
                            out_dir,
                            f"eval_plateau pre-cooldown iter {it}/{eff_cooldown_from - 1}: "
                            f"{args.eval_lr_metric}={100.0*bench_cur:.2f}% | holding lr={adaptive_lr:.2e}",
                        )
                    elif best_bench < 0.0:
                        best_bench = bench_cur
                        eval_no_improve = 0
                        log(out_dir, f"eval_plateau anchor iter {it}: {args.eval_lr_metric}={100.0*bench_cur:.2f}% | lr={adaptive_lr:.2e}")
                    elif (bench_cur > best_bench) if float(args.eval_lr_min_delta) <= 0.0 else (bench_cur >= best_bench + float(args.eval_lr_min_delta)):
                        best_bench = bench_cur
                        eval_no_improve = 0
                        log(out_dir, f"eval_plateau NEW BEST iter {it}: {args.eval_lr_metric}={100.0*bench_cur:.2f}% | holding lr={adaptive_lr:.2e}")
                    else:
                        eval_no_improve += 1
                        big_drop = (best_bench - bench_cur) >= float(args.eval_lr_drop_thresh)
                        if eval_no_improve >= int(args.eval_lr_patience) or big_drop:
                            old_lr = adaptive_lr
                            old_best = best_bench
                            adaptive_lr = max(float(args.lr_floor), adaptive_lr * float(args.eval_lr_factor))
                            eval_no_improve = 0
                            # Re-anchor best_bench on LR step so an old high-watermark spike cannot
                            # trigger repeated premature drop-steps at lower LRs.
                            best_bench = bench_cur
                            reason = "drop" if big_drop else "plateau"
                            log(
                                out_dir,
                                f"eval_plateau LR step ({reason}) iter {it}: {args.eval_lr_metric}={100.0*bench_cur:.2f}% "
                                f"(prev_best={100.0*old_best:.2f}%, new_anchor={100.0*best_bench:.2f}%) | lr {old_lr:.2e} -> {adaptive_lr:.2e}",
                            )
                        else:
                            log(
                                out_dir,
                                f"eval_plateau hold iter {it}: {args.eval_lr_metric}={100.0*bench_cur:.2f}% "
                                f"(best={100.0*best_bench:.2f}%, wait {eval_no_improve}/{args.eval_lr_patience}) | lr={adaptive_lr:.2e}",
                            )

            if cd_last:
                completed_cd = True
            state = {
                "iteration": it, "seen": seen, "games": total_games,
                "sched_step": sched_step, "adaptive_lr": adaptive_lr,
                "kl_low_streak": kl_low_streak, "kl_high_streak": kl_high_streak,
                "opt_warmup_total": opt_warmup_total, "opt_warmup_done": opt_warmup_done,
                "best_bench": best_bench, "eval_no_improve": eval_no_improve,
                "eval_lr_metric": str(args.eval_lr_metric),
                "cooldown_from_active": eff_cooldown_from,
                "cooldown_iters_active": int(args.cooldown_iters),
                "cooldown_completed": completed_cd,
            }
            save_every_cur = args.cooldown_save_every if in_cd else args.save_every
            save_ckpt = (it % save_every_cur == 0 or (target_iterations > 0 and it == target_iterations) or cd_last)
            if save_ckpt:
                atomic_save({"cfg": asdict(cfg), "model": ema.state_dict(), "state": state}, out_dir / f"ema_{it}.pt")
            if it % 20 == 0 or save_ckpt:
                payload = {
                    "cfg": asdict(cfg),
                    "model": model.state_dict(),
                    "ema": ema.state_dict(),
                    "opt": opt.state_dict(),
                    "state": state,
                }
                if team_exp3 is not None:
                    payload["team_exp3"] = {"log_w": team_exp3.log_w.cpu(), "rounds": team_exp3.rounds}
                if mut_exp3 is not None:
                    payload["mut_exp3"] = {"log_w": mut_exp3.log_w.cpu(), "rounds": mut_exp3.rounds}
                if ref_model is not None:
                    payload["ref_model"] = ref_model.state_dict()
                if luck_corr is not None:
                    payload["luck_corrector"] = luck_corr.state_dict()
                if priv_critic is not None:
                    payload["priv_critic"] = priv_critic.state_dict()
                atomic_save(payload, latest_path)
                if save_ckpt:
                    atomic_save(payload, out_dir / f"latest_{it}.pt")
                    # Rotate full optimizer snapshots (keep newest 3 latest_<iter>.pt; keep all ema_*.pt & latest.pt)
                    lat_files = sorted(
                        (int(m.group(1)), p)
                        for p in out_dir.iterdir()
                        if (m := re.match(r"^latest_(\d+)\.pt$", p.name))
                    )
                    for _, old_p in lat_files[:-3]:
                        try:
                            old_p.unlink()
                        except OSError:
                            pass

            if cd_last:
                log(out_dir, f"cooldown complete at iter {it}; stopping cleanly.")
                break
    finally:
        # Always save latest on exit if we made progress (using exact last completed iteration)
        if last_done_it > start_it:
            state = {
                "iteration": last_done_it, "seen": seen, "games": total_games,
                "adaptive_lr": adaptive_lr, "kl_low_streak": kl_low_streak, "kl_high_streak": kl_high_streak,
                "opt_warmup_total": opt_warmup_total, "opt_warmup_done": opt_warmup_done,
                "best_bench": best_bench, "eval_no_improve": eval_no_improve,
                "eval_lr_metric": str(args.eval_lr_metric),
                "cooldown_from_active": eff_cooldown_from,
                "cooldown_iters_active": int(args.cooldown_iters),
                "cooldown_completed": completed_cd,
            }
            payload = {
                "cfg": asdict(cfg), "model": model.state_dict(), "ema": ema.state_dict(),
                "opt": opt.state_dict(), "state": state,
            }
            if team_exp3 is not None:
                payload["team_exp3"] = {"log_w": team_exp3.log_w.cpu(), "rounds": team_exp3.rounds}
            if mut_exp3 is not None:
                payload["mut_exp3"] = {"log_w": mut_exp3.log_w.cpu(), "rounds": mut_exp3.rounds}
            if ref_model is not None:
                payload["ref_model"] = ref_model.state_dict()
            if luck_corr is not None:
                payload["luck_corrector"] = luck_corr.state_dict()
            if priv_critic is not None:
                payload["priv_critic"] = priv_critic.state_dict()
            atomic_save(payload, latest_path)
        col.close()


# --------------------------------------------------------------------------- #
# Strict TOML Config Loader + CLI
# --------------------------------------------------------------------------- #

_CONFIG_SCHEMA: dict[str, set[str]] = {
    "paths": {"out_dir", "deps_dir", "inductor_cache", "triton_cache", "tables", "init"},
    "runtime": {"background", "compile", "seed", "threads", "lanes", "max_turns", "device"},
    "teams": {
        "teams_a", "teams_b", "teams_c", "shares",
        "team_exp3", "team_exp3_gamma", "team_exp3_floor", "team_exp3_tau",
        "mutated_teams", "mutated_frac", "random_teams", "random_frac",
        "mut_exp3", "mut_exp3_above_median", "mut_exp3_warmup_rounds",
        "diverse_auto_generate", "diverse_n_mutated", "diverse_n_random",
    },
    "arch": {
        "arch", "d", "layers", "heads", "ff", "emb",
        "d_lat", "lat_layers", "lat_heads", "lat_ff",
        "qk_norm", "manual_attn", "pair_bias", "extra_obs_v2", "status_fnt_fix", "hist_gru_d", "post_mem_d", "bel_mem_only",
        "q_head", "pp_aux", "belief_head", "aux_trunk_scale",
        "jepa_head", "jepa_proj_dim", "jepa_val_refine", "jepa_stochastic", "jepa_codes",
    },
    "distill": {
        "enabled", "teacher", "iterations", "games", "turns", "microbatch",
        "optimizer", "muon_lr_ratio", "lr", "lr_min", "val_weight",
        "teacher_temp", "target_temp", "soft_temp", "soft_kl_w", "eval_temp", "eval_every", "eval_games",
        "stop_score", "stop_confirm",
    },
    "rl": {
        "games", "turns", "complete_games", "games_per_iter", "at_cap", "minibatch", "microbatch",
        "shrink_alpha", "perturb_beta", "eg_rescore", "ovo_per_step",
        "bptt_len", "midgame_reset_frac", "midgame_cap", "midgame_beta", "midgame_rho",
        "midgame_min_turn", "midgame_min_alive", "midgame_max_alive",
        "optimizer", "weight_decay", "muon_lr_ratio", "new_param_lr_mult", "trunk_freeze_iters", "max_grad_norm",
        "lr_schedule", "start_step", "schedule_decisions", "lr_coef", "lr_decay", "lr_init", "lr_ceil", "lr_floor", "lr_warmup_iters",
        "eval_lr_factor", "eval_lr_patience", "eval_lr_min_delta", "eval_lr_drop_thresh", "eval_lr_metric",
        "desired_kl", "desired_kl_end", "kl_lr_factor", "kl_high_mult", "kl_low_mult",
        "kl_up_patience", "kl_down_patience", "kl_probe_rows",
        "magnet_kind", "magnet_coef", "magnet_decay", "magnet_ceil", "magnet_floor", "magnet_fixed",
        "clip", "dual_clip", "rnad_eta", "rnad_every", "policy_coef", "vf_coef", "val_rank_w", "kl_coef", "q_coef", "q_td_mix", "pp_w", "bel_w",
        "jepa_w", "jepa_steps", "jepa_val_equiv_w", "jepa_var_w", "jepa_trunk_scale", "jepa_pol_w", "jepa_delta",
        "gamma", "td_lambda", "gae_lambda", "timeout_loss", "adv_winsor", "adv_target_rms",
        "luck_martingale", "luck_val_brier", "luck_adv", "luck_warmup", "luck_td_lambda", "luck_fit_lambda", "priv_critic",
        "vine_pairs", "vine_every", "vine_horizon", "vine_max_pairs", "vine_coef", "vine_min_z_neq",
        "adv_filt_mode", "val_unfiltered", "q_spread_keep", "q_spread_floor", "q_spread_warmup",
        "ht_top_frac", "ht_low_frac", "adv_filt_rate", "adv_filt_thresh",
        "pool_frac", "pool_size", "pool_every", "pool_switch_every", "pool_stratified", "pool_pfsp", "pool_seed_dir",
        "ema", "iterations", "save_every", "log_grad_split_every", "val_cal_every",
        "cooldown_from", "cooldown_iters", "cooldown_save_every", "stop_after_cooldown", "swa_last",
    },
    "eval": {"every", "games", "final_games", "opponents", "rby5c_tour"},
}


def load_v13_config(path: str | Path, mode: str) -> tuple[dict, dict]:
    """Load and strictly validate a v13 TOML config file.

    Returns (raw_toml_dict, argparse_defaults_dict) for the requested mode ('rl' or 'distill').
    Raises ValueError immediately on any unknown section or key so typos fail fast.
    """
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"v13 config file not found: {p}")
    with p.open("rb") as f:
        raw = tomllib.load(f)

    unknown_secs = set(raw.keys()) - set(_CONFIG_SCHEMA.keys())
    if unknown_secs:
        raise ValueError(f"{p}: unknown config section(s): {sorted(unknown_secs)}")
    for sec, tbl in raw.items():
        if not isinstance(tbl, dict):
            raise ValueError(f"{p}: section [{sec}] must be a TOML table")
        bad_keys = set(tbl.keys()) - _CONFIG_SCHEMA[sec]
        if bad_keys:
            raise ValueError(f"{p}: unknown key(s) in [{sec}]: {sorted(bad_keys)}")

    paths = raw.get("paths", {})
    rt = raw.get("runtime", {})
    tm = raw.get("teams", {})
    ar = raw.get("arch", {})
    ds = raw.get("distill", {})
    rl = raw.get("rl", {})
    ev = raw.get("eval", {})

    d: dict = {}
    if "tables" in paths:
        d["tables"] = str(paths["tables"])
    if "init" in paths:
        d["init"] = str(paths["init"])

    for k in ("compile", "seed", "threads", "lanes", "max_turns", "device"):
        if k in rt:
            d[k] = rt[k]

    for k in (
        "teams_a", "teams_b", "teams_c", "shares",
        "team_exp3", "team_exp3_gamma", "team_exp3_floor", "team_exp3_tau",
        "mutated_teams", "mutated_frac", "random_teams", "random_frac",
        "mut_exp3", "mut_exp3_above_median", "mut_exp3_warmup_rounds",
        "diverse_auto_generate", "diverse_n_mutated", "diverse_n_random",
    ):
        if k in tm:
            d[k] = tm[k]

    for k in ("arch", "d", "layers", "heads", "ff", "emb", "d_lat", "lat_layers", "lat_heads", "lat_ff", "aux_trunk_scale", "extra_obs_v2", "status_fnt_fix", "hist_gru_d", "post_mem_d", "bel_mem_only", "jepa_head", "jepa_proj_dim", "jepa_val_refine", "jepa_stochastic", "jepa_codes"):
        if k in ar:
            d[k] = ar[k]
    for flag, dest in (
        ("qk_norm", "no_qk_norm"),
        ("manual_attn", "no_manual_attn"),
        ("pair_bias", "no_pair_bias"),
        ("q_head", "no_q_head"),
        ("pp_aux", "no_pp_aux"),
        ("belief_head", "no_belief_head"),
    ):
        if flag in ar:
            d[dest] = not bool(ar[flag])

    # Shared aux weights & EMA come from [rl] so distill and RL stay aligned
    for k in ("pp_w", "bel_w", "ema"):
        if k in rl:
            d[k] = rl[k]

    if mode == "distill":
        key_map = {
            "teacher": "teacher",
            "iterations": "iterations",
            "games": "games",
            "turns": "turns",
            "microbatch": "microbatch",
            "optimizer": "optimizer",
            "muon_lr_ratio": "muon_lr_ratio",
            "lr": "distill_lr",
            "lr_min": "distill_lr_min",
            "val_weight": "distill_val_w",
            "teacher_temp": "teacher_temp",
            "target_temp": "target_temp",
            "soft_temp": "soft_temp",
            "soft_kl_w": "soft_kl_w",
            "eval_temp": "eval_temp",
            "eval_every": "eval_every",
            "eval_games": "eval_games",
            "stop_score": "stop_score",
            "stop_confirm": "stop_confirm",
        }
        for src, dst in key_map.items():
            if src in ds:
                d[dst] = ds[src]
    else:
        for k, v in rl.items():
            if k == "swa_last":
                continue
            d[k] = v
        if "every" in ev:
            d["eval_every"] = int(ev["every"])
        if "games" in ev:
            d["eval_games"] = int(ev["games"])
        if "opponents" in ev:
            d["eval_opponent"] = list(ev["opponents"])

    return raw, d


def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_dir", help="Output directory for checkpoints & logs")
    ap.add_argument("--config", default="", help="Path to TOML config file (e.g. selfplay/configs/v13_oak.toml)")
    ap.add_argument("--mode", choices=["rl", "distill"], default="rl")

    # Architecture (OakRby5Config / OakTinyConfig)
    ap.add_argument("--arch", choices=["oak_rby5", "oak_nano", "oak_perceiver"], default="oak_rby5")
    ap.add_argument("--d", type=int, default=512)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=8)
    ap.add_argument("--ff", type=int, default=1024)
    ap.add_argument("--emb", type=int, default=64)
    ap.add_argument("--d-lat", type=int, default=128)
    ap.add_argument("--lat-layers", type=int, default=4)
    ap.add_argument("--lat-heads", type=int, default=4)
    ap.add_argument("--lat-ff", type=int, default=256)
    ap.add_argument("--no-qk-norm", action="store_true")
    ap.add_argument("--no-manual-attn", action="store_true")
    ap.add_argument("--no-pair-bias", action="store_true")
    ap.add_argument("--extra-obs-v2", action="store_true", default=False)
    ap.add_argument("--status-fnt-fix", action="store_true", default=False)
    ap.add_argument("--no-q-head", action="store_true")
    ap.add_argument("--no-pp-aux", action="store_true")
    ap.add_argument("--no-belief-head", action="store_true")
    ap.add_argument("--aux-trunk-scale", type=float, default=0.10)
    ap.add_argument("--jepa-head", action="store_true", default=False)
    ap.add_argument("--jepa-proj-dim", type=int, default=128)
    ap.add_argument("--jepa-val-refine", action="store_true", default=False)
    ap.add_argument("--jepa-stochastic", action="store_true", default=False)
    ap.add_argument("--jepa-codes", type=int, default=8)
    ap.add_argument("--hist-gru-d", type=int, default=0)
    ap.add_argument("--post-mem-d", type=int, default=0)
    ap.add_argument("--bel-mem-only", action="store_true", default=False)

    # Data & environments
    ap.add_argument("--tables", default="selfplay/data/tables")
    ap.add_argument("--teams-a", default="selfplay/teams/superpool/gen1ou")
    ap.add_argument("--teams-b", default="selfplay/data/teams/hl_05_26/gen1ou")
    ap.add_argument("--teams-c", default="selfplay/teams/strong_teams2/gen1ou")
    ap.add_argument("--shares", default="1,1,1")
    ap.add_argument("--mutated-teams", default="")
    ap.add_argument("--mutated-frac", type=float, default=0.0)
    ap.add_argument("--random-teams", default="")
    ap.add_argument("--random-frac", type=float, default=0.0)
    ap.add_argument("--diverse-auto-generate", action="store_true", default=False)
    ap.add_argument("--diverse-n-mutated", type=int, default=4000)
    ap.add_argument("--diverse-n-random", type=int, default=4000)
    ap.add_argument("--games", type=int, default=6144)
    ap.add_argument("--turns", type=int, default=32)
    ap.add_argument("--complete-games", action="store_true", default=False)
    ap.add_argument("--games-per-iter", type=int, default=4096)
    ap.add_argument("--at-cap", choices=["draw", "drop", "bootstrap"], default="draw")
    ap.add_argument("--lanes", type=int, default=2)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--max-turns", type=int, default=300)

    # Stage 0 distill options
    ap.add_argument("--teacher", default="selfplay/models/soup_second_half.pt")
    ap.add_argument("--teacher-temp", type=float, default=1.25)
    ap.add_argument("--target-temp", type=float, default=1.5)
    ap.add_argument("--soft-temp", type=float, default=2.0)
    ap.add_argument("--soft-kl-w", type=float, default=0.0)
    ap.add_argument("--eval-temp", type=float, default=0.0)
    ap.add_argument("--distill-lr", type=float, default=3e-4)
    ap.add_argument("--distill-lr-min", type=float, default=3e-5)
    ap.add_argument("--distill-val-w", type=float, default=1.0)
    ap.add_argument("--stop-score", type=float, default=0.480)
    ap.add_argument("--stop-confirm", type=int, default=1)

    # Stage 1 RL options (exact oak defaults)
    ap.add_argument("--init", default="")
    ap.add_argument("--shrink-alpha", type=float, default=1.0)
    ap.add_argument("--perturb-beta", type=float, default=0.0)
    ap.add_argument("--eg-rescore", type=int, default=0)
    ap.add_argument("--ovo-per-step", type=int, default=0)
    ap.add_argument("--bptt-len", type=int, default=8)
    ap.add_argument("--midgame-reset-frac", type=float, default=0.0)
    ap.add_argument("--midgame-cap", type=int, default=4096)
    ap.add_argument("--midgame-beta", type=float, default=1.0)
    ap.add_argument("--midgame-rho", type=float, default=0.10)
    ap.add_argument("--midgame-min-turn", type=int, default=8)
    ap.add_argument("--midgame-min-alive", type=int, default=2)
    ap.add_argument("--midgame-max-alive", type=int, default=10)
    ap.add_argument("--fresh-opt", action="store_true")
    ap.add_argument("--optimizer", choices=["adamw", "muon"], default="adamw")
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--muon-lr-ratio", type=float, default=0.5)
    ap.add_argument("--new-param-lr-mult", type=float, default=1.0)
    ap.add_argument("--trunk-freeze-iters", type=int, default=0)
    ap.add_argument("--minibatch", type=int, default=12288)
    ap.add_argument("--microbatch", type=int, default=4096)
    ap.add_argument("--max-grad-norm", type=float, default=0.267)

    ap.add_argument("--lr-schedule", choices=["oak", "wsd", "adaptive", "eval_plateau"], default="oak")
    ap.add_argument("--eval-lr-factor", type=float, default=0.65)
    ap.add_argument("--eval-lr-patience", type=int, default=1)
    ap.add_argument("--eval-lr-min-delta", type=float, default=0.002)
    ap.add_argument("--eval-lr-drop-thresh", type=float, default=0.008)
    ap.add_argument("--eval-lr-metric", choices=["all_mean", "top3_mean", "t0_mean"], default="all_mean")
    ap.add_argument("--start-step", type=float, default=50.0)
    ap.add_argument("--schedule-decisions", type=float, default=5e6)
    ap.add_argument("--lr-coef", type=float, default=0.003)
    ap.add_argument("--lr-decay", type=float, default=0.6)
    ap.add_argument("--lr-init", type=float, default=0.0)
    ap.add_argument("--lr-ceil", type=float, default=3e-4)
    ap.add_argument("--lr-floor", type=float, default=5e-6)
    ap.add_argument("--lr-warmup-iters", type=int, default=15)
    ap.add_argument("--desired-kl", type=float, default=0.005)
    ap.add_argument("--desired-kl-end", type=float, default=0.0)
    ap.add_argument("--kl-lr-factor", type=float, default=1.5)
    ap.add_argument("--kl-high-mult", type=float, default=2.0)
    ap.add_argument("--kl-low-mult", type=float, default=0.5)
    ap.add_argument("--kl-up-patience", type=int, default=5)
    ap.add_argument("--kl-down-patience", type=int, default=2)
    ap.add_argument("--kl-probe-rows", type=int, default=32768)

    ap.add_argument("--magnet-kind", choices=["attack_switch", "uniform"], default="attack_switch")
    ap.add_argument("--magnet-coef", type=float, default=0.05)
    ap.add_argument("--magnet-decay", type=float, default=0.3)
    ap.add_argument("--magnet-ceil", type=float, default=0.10)
    ap.add_argument("--magnet-floor", type=float, default=0.005)
    ap.add_argument("--magnet-fixed", type=float, default=-1.0)

    ap.add_argument("--clip", type=float, default=0.20)
    ap.add_argument("--dual-clip", type=float, default=0.0)
    ap.add_argument("--rnad-eta", type=float, default=0.0)
    ap.add_argument("--rnad-every", type=int, default=200)
    ap.add_argument("--policy-coef", type=float, default=1.0)
    ap.add_argument("--vf-coef", type=float, default=1.0)
    ap.add_argument("--val-rank-w", type=float, default=0.0)
    ap.add_argument("--kl-coef", type=float, default=0.10)
    ap.add_argument("--q-coef", type=float, default=1.0)
    ap.add_argument("--q-td-mix", type=float, default=0.0)
    ap.add_argument("--pp-w", type=float, default=0.08)
    ap.add_argument("--bel-w", type=float, default=0.08)
    ap.add_argument("--jepa-w", type=float, default=0.0)
    ap.add_argument("--jepa-steps", type=int, default=2)
    ap.add_argument("--jepa-val-equiv-w", type=float, default=0.50)
    ap.add_argument("--jepa-var-w", type=float, default=0.05)
    ap.add_argument("--jepa-trunk-scale", type=float, default=0.15)
    ap.add_argument("--jepa-pol-w", type=float, default=0.0)
    ap.add_argument("--jepa-delta", action="store_true", default=False)

    ap.add_argument("--gamma", type=float, default=0.9998)
    ap.add_argument("--td-lambda", type=float, default=0.60)
    ap.add_argument("--gae-lambda", type=float, default=0.50)
    ap.add_argument("--timeout-loss", action="store_true", default=True)
    ap.add_argument("--no-timeout-loss", action="store_false", dest="timeout_loss")
    ap.add_argument("--adv-winsor", type=float, default=3.0)
    ap.add_argument("--adv-target-rms", type=float, default=0.45)
    ap.add_argument("--luck-martingale", action="store_true", default=False)
    ap.add_argument("--luck-val-brier", action="store_true", default=False)
    ap.add_argument("--luck-adv", action="store_true", default=False)
    ap.add_argument("--luck-warmup", type=int, default=5)
    ap.add_argument("--luck-td-lambda", type=float, default=1.0)
    ap.add_argument("--luck-fit-lambda", type=float, default=0.0)
    ap.add_argument("--priv-critic", action="store_true", default=False)
    ap.add_argument("--vine-pairs", type=int, default=0)
    ap.add_argument("--vine-every", type=int, default=6)
    ap.add_argument("--vine-horizon", type=int, default=8)
    ap.add_argument("--vine-max-pairs", type=int, default=0)
    ap.add_argument("--vine-coef", type=float, default=1.0)
    ap.add_argument("--vine-min-z-neq", type=float, default=0.05)

    ap.add_argument("--adv-filt-mode", choices=["q_spread", "ht", "abs", "none"], default="q_spread")
    ap.add_argument("--val-unfiltered", action="store_true", default=False)
    ap.add_argument("--q-spread-keep", type=float, default=0.50)
    ap.add_argument("--q-spread-floor", type=float, default=0.12)
    ap.add_argument("--q-spread-warmup", type=int, default=15)
    ap.add_argument("--ht-top-frac", type=float, default=0.35)
    ap.add_argument("--ht-low-frac", type=float, default=0.25)
    ap.add_argument("--adv-filt-rate", type=float, default=0.50)
    ap.add_argument("--adv-filt-thresh", type=float, default=0.0)

    # Optional historical own-run opponent pool (default 0.0 = 100% latest SP exact oak)
    ap.add_argument("--pool-frac", type=float, default=0.0)
    ap.add_argument("--pool-size", type=int, default=8)
    ap.add_argument("--pool-every", type=int, default=50)
    ap.add_argument("--pool-switch-every", type=int, default=2)
    ap.add_argument("--pool-stratified", action="store_true", default=False)
    ap.add_argument("--pool-pfsp", action="store_true", default=False)
    ap.add_argument("--pool-seed-dir", default="")

    # TeamExp3 (OU + optional above-median Exp3 on mutated OU pool)
    ap.add_argument("--team-exp3", action="store_true", default=True)
    ap.add_argument("--no-team-exp3", action="store_false", dest="team_exp3")
    ap.add_argument("--team-exp3-gamma", type=float, default=0.20)
    ap.add_argument("--team-exp3-floor", type=float, default=0.08)
    ap.add_argument("--team-exp3-tau", type=float, default=200000.0)
    ap.add_argument("--mut-exp3", action="store_true", default=False)
    ap.add_argument("--mut-exp3-above-median", action="store_true", default=False)
    ap.add_argument("--mut-exp3-warmup-rounds", type=int, default=16000)

    # EMA, cooldown, logging, evals, runtime
    ap.add_argument("--ema", type=float, default=0.98)
    ap.add_argument("--cooldown-from", type=int, default=0)
    ap.add_argument("--cooldown-iters", type=int, default=400)
    ap.add_argument("--cooldown-save-every", type=int, default=50)
    ap.add_argument("--stop-after-cooldown", action="store_true")
    ap.add_argument("--iterations", type=int, default=100000)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--eval-games", type=int, default=2000)
    ap.add_argument("--eval-opponent", action="append", default=None)
    ap.add_argument("--log-grad-split-every", type=int, default=50)
    ap.add_argument("--val-cal-every", type=int, default=100)
    ap.add_argument("--compile", choices=["auto", "on", "off"], default="auto")
    ap.add_argument("--device", default="")
    ap.add_argument("--seed", type=int, default=0)
    return ap


def parse_args_with_config(argv: list[str] | None = None) -> argparse.Namespace:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", default="")
    pre.add_argument("--mode", choices=["rl", "distill"], default="rl")
    known, _ = pre.parse_known_args(argv)

    ap = build_argparser()
    if known.config:
        _, cfg_defaults = load_v13_config(known.config, known.mode)
        ap.set_defaults(**cfg_defaults)
    args = ap.parse_args(argv)
    if args.eval_opponent is None:
        args.eval_opponent = []
    return args


def main() -> None:
    faulthandler.enable()
    args = parse_args_with_config()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    amp = device.type == "cuda"
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    torch.manual_seed(args.seed)

    if args.arch in ("oak_nano", "oak_perceiver"):
        cfg = OakTinyConfig(
            arch=args.arch,
            d=args.d,
            layers=args.layers,
            heads=args.heads,
            ff=args.ff,
            d_lat=args.d_lat,
            lat_layers=args.lat_layers,
            lat_heads=args.lat_heads,
            lat_ff=args.lat_ff,
            emb=args.emb,
            qk_norm=not args.no_qk_norm,
            manual_attn=not args.no_manual_attn,
            jepa_head=bool(args.jepa_head),
            jepa_proj_dim=int(args.jepa_proj_dim),
            jepa_val_refine=bool(args.jepa_val_refine),
            jepa_stochastic=bool(args.jepa_stochastic),
            jepa_codes=int(args.jepa_codes),
        )
    else:
        cfg = OakRby5Config(
            d=args.d,
            layers=args.layers,
            heads=args.heads,
            ff=args.ff,
            emb=args.emb,
            qk_norm=not args.no_qk_norm,
            manual_attn=not args.no_manual_attn,
            pair_bias=not args.no_pair_bias,
            extra_obs_v2=bool(args.extra_obs_v2),
            status_fnt_fix=bool(args.status_fnt_fix),
            q_head=not args.no_q_head,
            pp_aux=not args.no_pp_aux,
            belief_head=not args.no_belief_head,
            aux_trunk_scale=args.aux_trunk_scale,
            hist_gru_d=int(args.hist_gru_d),
            post_mem_d=int(args.post_mem_d),
            bel_mem_only=bool(args.bel_mem_only),
        )
    if args.mode == "distill":
        run_distill(args, cfg, out_dir, device, amp)
    else:
        run_rl(args, cfg, out_dir, device, amp)


if __name__ == "__main__":
    main()
