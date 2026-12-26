"""MarkBrub §6 Oracle Bottleneck & Override-Regret Diagnostic for OakNano-1M and v4.

Collects real non-trivial mid/early/late search decisions from `cand` vs `v11 (T=0)`, saves exact Zig
snapshots (`env.snap_save`), computes an independent high-precision Reference Oracle `Q_ref(a)` on fresh
full-game CRN continuations (strictly separating selection draws from judgment draws!), and runs 5
one-factor-at-a-time oracle ablations on the EXACT same positions:
  0. plain_T0          : Raw neural policy argmax (no search)
  1. base_search       : Ataraxos SH-CRN (W=16 belief worlds, B=256, D=4, pi2 opponent, neural V_leaf)
  2. +oracle_leaf_val  : Replaces ONLY neural V_leaf at D=4 with full-game MC continuations (value-head ceiling!)
  3. +more_samples     : Replaces ONLY budget B=256 -> B=2048 (8x CRN rollouts; isolates Gen 1 dice variance!)
  4. +oracle_opp_pol   : Replaces ONLY rollout/root opponent pi2 with actual v11 (T=0) (opponent-model error!)
  5. +oracle_belief    : Replaces ONLY belief GRU worlds with true hidden opponent team (belief error!)

Also reports Matched-World Sibling-Gap MAE, correlation r(dV, dQ), and Top-2 Sibling Sign Accuracy
on competing sibling actions (MarkBrub §4 & §5) — works for BOTH stateless OakNano-1M and recurrent v4!

Usage (on Vast):
    python selfplay/py/oracle_bottleneck_test.py
    python selfplay/py/oracle_bottleneck_test.py --decisions 128 --ref-rollouts 32
    python selfplay/py/oracle_bottleneck_test.py --ckpt nano=/root/work/oak_nano_1m/rl/ema_150.pt \
        --ckpt v4=/root/work/v13_oak_v4_midgame/rl/ema_2600.pt
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import belief_sampler as bmod  # noqa: E402
import evaluate as ev  # noqa: E402
import oak_search as osrch  # noqa: E402
import pkrl  # noqa: E402
from cpus import available_cpus  # noqa: E402


DEFAULT_CANDS: tuple[tuple[str, str], ...] = (
    ("oak_nano", "/root/work/oak_nano_1m/rl/ema_150.pt"),
    ("v4_2600",  "/root/work/v13_oak_v4_midgame/rl/ema_2600.pt"),
)


class _ModelEvalWrapper:
    """Unified batched GPU evaluator for both stateless (OakNano/v13p/v11) and recurrent (v4 hist_gru) models."""

    def __init__(self, model: torch.nn.Module, device: torch.device, batch_size: int = 8192):
        self.model = model.eval()
        self.device = device
        self.amp = device.type == "cuda"
        self.batch_size = int(batch_size)
        self.arch = getattr(model.cfg, "arch", "")
        self.hist_d = int(getattr(model.cfg, "hist_gru_d", 0))
        self.is_oak = self.arch in ("oak_rby5", "oak_nano", "oak_perceiver")

    @torch.no_grad()
    def policy(self, ids: torch.Tensor, floats: torch.Tensor, legal: torch.Tensor, h_in: torch.Tensor | None = None) -> tuple[np.ndarray, torch.Tensor | None]:
        N = int(ids.shape[0])
        if N == 0:
            return np.zeros((0, 9), dtype=np.float64), h_in
        out_lg = np.empty((N, 9), dtype=np.float32)
        h_out = torch.empty((N, self.hist_d), dtype=torch.float32) if (self.hist_d > 0 and h_in is not None) else None
        for s in range(0, N, self.batch_size):
            e = min(N, s + self.batch_size)
            i_d = ids[s:e].to(self.device, non_blocking=True)
            f_d = floats[s:e].to(self.device, non_blocking=True)
            l_d = legal[s:e].to(self.device, non_blocking=True).clone()
            no_l = l_d.sum(dim=-1) == 0
            l_d[:, 0] = torch.where(no_l, torch.ones_like(l_d[:, 0]), l_d[:, 0])
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.amp):
                fd = f_d.bfloat16() if self.amp else f_d.float()
                if self.hist_d > 0 and h_in is not None:
                    hi = h_in[s:e].to(self.device, non_blocking=True)
                    lg, hn = self.model(i_d, fd, l_d, policy_only=True, h_in=hi, seq_len=1, return_h=True)
                    h_out[s:e] = hn.float().cpu()
                else:
                    lg, _ = self.model(i_d, fd, l_d, policy_only=True)
            out_lg[s:e] = lg.float().cpu().numpy()
        return out_lg.astype(np.float64), h_out

    @torch.no_grad()
    def value(self, ids: torch.Tensor, floats: torch.Tensor, legal: torch.Tensor, h_in: torch.Tensor | None = None) -> np.ndarray:
        N = int(ids.shape[0])
        if N == 0:
            return np.zeros((0,), dtype=np.float64)
        out_v = np.empty((N,), dtype=np.float32)
        for s in range(0, N, self.batch_size):
            e = min(N, s + self.batch_size)
            i_d = ids[s:e].to(self.device, non_blocking=True)
            f_d = floats[s:e].to(self.device, non_blocking=True)
            l_d = legal[s:e].to(self.device, non_blocking=True).clone()
            no_l = l_d.sum(dim=-1) == 0
            l_d[:, 0] = torch.where(no_l, torch.ones_like(l_d[:, 0]), l_d[:, 0])
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.amp):
                fd = f_d.bfloat16() if self.amp else f_d.float()
                if self.is_oak:
                    hi = h_in[s:e].to(self.device, non_blocking=True) if (self.hist_d > 0 and h_in is not None) else None
                    vl = self.model(i_d, fd, l_d, value_only=True, h_in=hi, seq_len=1)
                else:
                    _, vl = self.model(i_d, fd, l_d)
                pr = torch.softmax(vl.float(), dim=-1)
                v = pr[:, 0] - pr[:, 1]
            out_v[s:e] = v.cpu().numpy()
        return out_v.astype(np.float64)


def _sample_from_logits_np(lg: np.ndarray, leg: np.ndarray, rng: np.random.Generator, temp: float = 1.0) -> np.ndarray:
    if temp <= 0.0:
        masked = np.where(leg, lg, -1e9)
        return masked.argmax(axis=-1).astype(np.uint8)
    pr = osrch._softmax_np(lg / float(temp), leg)
    cdf = np.cumsum(pr, axis=-1)
    cdf[:, -1] = 1.0
    u = rng.random((len(lg), 1))
    return (u > cdf).sum(axis=-1).clip(0, 8).astype(np.uint8)


def _rollout_cells_flexible(
    env,
    cand_w: _ModelEvalWrapper,
    opp_w: _ModelEvalWrapper,
    root_ids: np.ndarray,
    sides: np.ndarray,
    a_me: np.ndarray,
    a_opp: np.ndarray,
    *,
    depth: int,
    base_slot: int,
    rng: np.random.Generator,
    step_seeds: np.ndarray | None = None,
    opp_temp: float = 1.0,
    cand_temp: float = 1.0,
    h_me_init: torch.Tensor | None = None,
    h_opp_init: torch.Tensor | None = None,
    max_chunk: int = 32768,
) -> np.ndarray:
    """Roll out `M` root cells `(parent_id, a_me, a_opp)` for `depth` turns (or game end if large `depth`).

    Supports distinct opponent model `opp_w` (for `+oracle_opp_pol` & Reference Oracle `Q_ref`) AND
    recurrent hidden-state propagation `h_me_init` / `h_opp_init` for `v4 (hist_gru_d=128)`!
    """
    M_total = len(root_ids)
    if M_total == 0:
        return np.zeros((0,), dtype=np.float64)
    if M_total > max_chunk:
        out = np.empty((M_total,), dtype=np.float64)
        for s in range(0, M_total, max_chunk):
            e = min(M_total, s + max_chunk)
            out[s:e] = _rollout_cells_flexible(
                env, cand_w, opp_w,
                root_ids[s:e], sides[s:e], a_me[s:e], a_opp[s:e],
                depth=depth, base_slot=base_slot, rng=rng,
                step_seeds=None if step_seeds is None else step_seeds[s:e],
                opp_temp=opp_temp, cand_temp=cand_temp,
                h_me_init=None if h_me_init is None else h_me_init[s:e],
                h_opp_init=None if h_opp_init is None else h_opp_init[s:e],
                max_chunk=max_chunk,
            )
        return out

    M = M_total
    buf = np.arange(base_slot, base_slot + M, dtype=np.int32)
    sides_t = sides.astype(np.int64)
    vals = np.zeros(M, dtype=np.float64)
    alive = np.ones(M, dtype=bool)
    h_me = h_me_init.clone() if (h_me_init is not None and cand_w.hist_d > 0) else None
    h_op = h_opp_init.clone() if (h_opp_init is not None and opp_w.hist_d > 0) else None

    a1 = np.where(sides_t == 0, a_me, a_opp).astype(np.uint8)
    a2 = np.where(sides_t == 0, a_opp, a_me).astype(np.uint8)
    s0 = torch.from_numpy(step_seeds[:, 0].astype(np.int64)) if step_seeds is not None else osrch._nonzero_seeds((M,), rng)
    cur_obs = env.tree_step(
        torch.from_numpy(root_ids.astype(np.int32)),
        torch.from_numpy(buf),
        torch.from_numpy(a1),
        torch.from_numpy(a2),
        s0,
    )
    cur_buf = buf
    active_idx = np.arange(M, dtype=np.int64)

    def _mark_ended(obs_d, act_i):
        end = obs_d["ended"].numpy().astype(bool)
        if np.any(end):
            o = obs_d["outcome"].numpy().astype(np.float64)
            o = np.where(np.abs(o) <= 1.0, o, 0.0)
            eg = act_i[end]
            vals[eg] = np.where(sides_t[eg] == 0, o[end], -o[end])
            alive[eg] = False

    _mark_ended(cur_obs, active_idx)
    same_model = (cand_w is opp_w) and (abs(cand_temp - opp_temp) < 1e-6)

    for step in range(1, max(1, int(depth))):
        sub_loc = np.flatnonzero(alive[active_idx])
        if len(sub_loc) == 0:
            break
        sub_glob = active_idx[sub_loc]
        K = len(sub_loc)
        my_r = 2 * sub_loc + sides_t[sub_glob]
        op_r = 2 * sub_loc + (1 - sides_t[sub_glob])

        my_val = cur_obs["valid"][my_r].numpy().astype(bool)
        my_frc = cur_obs["forced"][my_r].numpy().astype(bool)
        op_val = cur_obs["valid"][op_r].numpy().astype(bool)
        op_frc = cur_obs["forced"][op_r].numpy().astype(bool)

        a_m = np.zeros(K, dtype=np.uint8)
        a_o = np.zeros(K, dtype=np.uint8)

        if same_model and h_me is None:
            rows_b = np.empty(2 * K, dtype=np.int64)
            rows_b[0::2] = my_r
            rows_b[1::2] = op_r
            need = np.empty(2 * K, dtype=bool)
            need[0::2] = my_val & (~my_frc)
            need[1::2] = op_val & (~op_frc)
            if np.any(need):
                np_idx = np.flatnonzero(need)
                nr = torch.from_numpy(rows_b[np_idx])
                lg, _ = cand_w.policy(cur_obs["ids"][nr], cur_obs["floats"][nr], cur_obs["legal"][nr])
                leg = cur_obs["legal"][nr].numpy().astype(bool)
                picks = _sample_from_logits_np(lg, leg, rng, temp=cand_temp)
                act_b = np.zeros(2 * K, dtype=np.uint8)
                act_b[np_idx] = picks
                a_m = act_b[0::2]
                a_o = act_b[1::2]
        else:
            # Evaluate searcher side (step recurrent h_me on all valid rows when hist_d > 0)
            need_m = my_val if h_me is not None else (my_val & (~my_frc))
            if np.any(need_m):
                nm = np.flatnonzero(need_m)
                nr = torch.from_numpy(my_r[nm])
                hm_in = h_me[sub_glob[nm]] if h_me is not None else None
                lg_m, hm_new = cand_w.policy(cur_obs["ids"][nr], cur_obs["floats"][nr], cur_obs["legal"][nr], h_in=hm_in)
                if h_me is not None and hm_new is not None:
                    h_me[sub_glob[nm]] = hm_new
                leg_m = cur_obs["legal"][nr].numpy().astype(bool)
                a_m[nm] = _sample_from_logits_np(lg_m, leg_m, rng, temp=cand_temp)

            # Evaluate opponent side
            need_o = op_val if h_op is not None else (op_val & (~op_frc))
            if np.any(need_o):
                no = np.flatnonzero(need_o)
                nr = torch.from_numpy(op_r[no])
                ho_in = h_op[sub_glob[no]] if h_op is not None else None
                lg_o, ho_new = opp_w.policy(cur_obs["ids"][nr], cur_obs["floats"][nr], cur_obs["legal"][nr], h_in=ho_in)
                if h_op is not None and ho_new is not None:
                    h_op[sub_glob[no]] = ho_new
                leg_o = cur_obs["legal"][nr].numpy().astype(bool)
                a_o[no] = _sample_from_logits_np(lg_o, leg_o, rng, temp=opp_temp)

        a1_s = np.where(sides_t[sub_glob] == 0, a_m, a_o).astype(np.uint8)
        a2_s = np.where(sides_t[sub_glob] == 0, a_o, a_m).astype(np.uint8)
        if step_seeds is not None and step < step_seeds.shape[1]:
            sk = torch.from_numpy(step_seeds[sub_glob, step].astype(np.int64))
        else:
            sk = osrch._nonzero_seeds((K,), rng)
        # In-place stepping on step >= 1 (zero copyGame!)
        step_slots = cur_buf[sub_loc].copy()
        st_t = torch.from_numpy(step_slots)
        cur_obs = env.tree_step(st_t, st_t, torch.from_numpy(a1_s), torch.from_numpy(a2_s), sk)
        cur_buf = step_slots
        active_idx = sub_glob
        _mark_ended(cur_obs, active_idx)

    # Evaluate remaining non-terminal leaves with cand_w's value head
    still_loc = np.flatnonzero(alive[active_idx])
    if len(still_loc) > 0:
        still_glob = active_idx[still_loc]
        my_r = torch.from_numpy((2 * still_loc + sides_t[still_glob]).astype(np.int64))
        hm_leaf = h_me[still_glob] if h_me is not None else None
        vals[still_glob] = cand_w.value(cur_obs["ids"][my_r], cur_obs["floats"][my_r], cur_obs["legal"][my_r], h_in=hm_leaf)
    return vals


def _ataraxos_sh_pick(
    env,
    cand_w: _ModelEvalWrapper,
    opp_roll_w: _ModelEvalWrapper,
    root_ids_gw: np.ndarray,
    sides_r: np.ndarray,
    leg1: np.ndarray,
    pi1: np.ndarray,
    leg2: np.ndarray,
    pi2: np.ndarray,
    supp1: np.ndarray,
    *,
    budget: int,
    depth: int,
    base_slot: int,
    rng: np.random.Generator,
    opp_temp: float = 1.0,
    alpha: float = 0.002,
    beta: float = 0.02,
    own_prior_temp: float = 1.3,
    h_me_root: torch.Tensor | None = None,
    h_opp_root: torch.Tensor | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Clean 2-stage CRN Sequential-Halving Ataraxos on `N` roots, returning `(picks [N], q_est [N, 9])`."""
    G_r, W = root_ids_gw.shape
    m1, lam1 = osrch.combined_magnet_logp(pi1, supp1, alpha=alpha, beta=beta, magnet_kind="attack_switch", prior_temp=own_prior_temp)
    tot = np.zeros((G_r, 9), dtype=np.float64)
    cnt = np.zeros((G_r, 9), dtype=np.float64)

    def _run_stage(active_m: np.ndarray, b_stage: int, w_off: int):
        g_l, i_l, w_l, t_l = [], [], [], []
        trg_l, trw_l = [], []
        cur_t = 0
        for g in range(G_r):
            acts = np.flatnonzero(active_m[g])
            k = len(acts)
            if k == 0:
                continue
            n_tr = max(1, b_stage // k)
            tl = np.arange(n_tr, dtype=np.int64)
            wt = (tl + w_off + g) % W
            trg_l.append(np.full(n_tr, g, dtype=np.int64))
            trw_l.append(wt)
            nt = k * n_tr
            g_l.append(np.full(nt, g, dtype=np.int64))
            i_l.append(np.repeat(acts, n_tr))
            w_l.append(np.tile(wt, k))
            t_l.append(np.tile(tl + cur_t, k))
            cur_t += n_tr
        if not g_l:
            return
        tr_g = np.concatenate(trg_l)
        tr_w = np.concatenate(trw_l)
        p2_t = pi2[tr_g, tr_w]
        if opp_temp <= 0.0:
            tr_j = np.where(leg2[tr_g, tr_w], p2_t, -1.0).argmax(axis=-1).astype(np.uint8)
        else:
            cdf = np.cumsum(p2_t, axis=-1); cdf[:, -1] = 1.0
            tr_j = (rng.random((len(tr_g), 1)) > cdf).sum(axis=-1).clip(0, 8).astype(np.uint8)
        n_seed_steps = min(depth, 16)
        tr_seeds = osrch._nonzero_seeds((len(tr_g), n_seed_steps), rng).numpy()

        ga = np.concatenate(g_l)
        ia = np.concatenate(i_l)
        wa = np.concatenate(w_l)
        ta = np.concatenate(t_l)
        hm_in = h_me_root[ga] if h_me_root is not None else None
        ho_in = h_opp_root[ga] if h_opp_root is not None else None
        vals = _rollout_cells_flexible(
            env, cand_w, opp_roll_w,
            root_ids_gw[ga, wa].astype(np.int32), sides_r[ga], ia.astype(np.uint8), tr_j[ta],
            depth=depth, base_slot=base_slot, rng=rng,
            step_seeds=tr_seeds[ta], opp_temp=opp_temp, cand_temp=1.0,
            h_me_init=hm_in, h_opp_init=ho_in,
        )
        np.add.at(tot, (ga, ia), vals)
        np.add.at(cnt, (ga, ia), 1.0)

    b1 = budget // 2
    _run_stage(supp1, b1, w_off=0)
    q1 = np.where(cnt > 0, tot / np.maximum(cnt, 1.0), -1e9)
    sc1 = np.where(supp1, m1 + q1 / lam1, -1e9)
    supp2 = np.zeros_like(supp1)
    for g in range(G_r):
        cand = np.flatnonzero(supp1[g])
        if len(cand) <= 1:
            continue
        ord_c = cand[np.argsort(sc1[g, cand])[::-1]]
        supp2[g, ord_c[: min(2, len(ord_c))]] = True
    if np.any(supp2):
        _run_stage(supp2, budget - b1, w_off=max(1, W // 2))

    q_fin = np.where(cnt > 0, tot / np.maximum(cnt, 1.0), -1e9)
    sc_fin = np.where(supp1, m1 + q_fin / lam1, -1e9)
    picks = sc_fin.argmax(axis=-1).astype(np.uint8)
    return picks, q_fin


def run_oracle_bottleneck_for_model(
    label: str,
    ckpt_path: str,
    opp_path: str,
    belief_model: bmod.TrajectoryBeliefModel,
    *,
    n_decisions: int,
    ref_rollouts: int,
    base_budget: int,
    hi_budget: int,
    worlds: int,
    depth: int,
    tables: str,
    team_dirs: tuple[str, ...],
    shares: tuple[float, ...],
    threads: int,
    seed: int,
    device: torch.device,
) -> dict:
    t0 = time.perf_counter()
    print(f"\n{'=' * 96}\nORACLE BOTTLENECK TEST: {label} ({ckpt_path}) vs {Path(opp_path).name}\n{'=' * 96}", flush=True)
    cand_m = ev.load_selfplay(ckpt_path, device).eval()
    opp_m = ev.load_selfplay(opp_path, device).eval()
    cand_w = _ModelEvalWrapper(cand_m, device, batch_size=8192)
    opp_w = _ModelEvalWrapper(opp_m, device, batch_size=8192)

    # 1. Play live games (cand T=1.0 vs opp T=0.0) and snapshot `n_decisions` non-trivial states across phases!
    pool_g = max(64, n_decisions)
    env = pkrl.Env(pool_g, min(threads, 32), seed, tables, team_dirs, shares=shares, max_turns=250)
    env.set_skip_events(True)
    env.snap_reserve(n_decisions + 8)
    tracker = bmod.BatchedBeliefTracker(pool_g, device, tables_dir=tables, track_own=False, model=belief_model)
    rng = np.random.default_rng(seed + 101)

    saved_sides: list[int] = []
    saved_turns: list[int] = []
    saved_h_bel: list[torch.Tensor] = []
    saved_h_cand_pre: list[torch.Tensor] = []
    saved_h_cand_post: list[torch.Tensor] = []
    saved_obs_ids: list[torch.Tensor] = []
    saved_obs_flt: list[torch.Tensor] = []
    saved_obs_leg: list[torch.Tensor] = []

    h_live = torch.zeros((2 * pool_g, cand_w.hist_d), dtype=torch.float32) if cand_w.hist_d > 0 else None
    per_game_taken = np.zeros(pool_g, dtype=np.int32)
    # Target balanced Early (<10), Mid (10..39), Late (>=40) sampling
    phase_caps = [max(1, n_decisions // 5), max(1, (n_decisions * 3) // 5), n_decisions]
    phase_cnt = [0, 0, 0]

    try:
        obs = env.reset()
        done = torch.zeros(pool_g, dtype=torch.bool)
        g_idx = torch.arange(pool_g)
        c_row = torch.where((g_idx % 2) == 0, 2 * g_idx, 2 * g_idx + 1)
        o_row = torch.where((g_idx % 2) == 0, 2 * g_idx + 1, 2 * g_idx)

        for turn in range(180):
            if len(saved_sides) >= n_decisions or bool(done.all()):
                break
            valid = obs["valid"].bool()
            forced = obs["forced"].bool()
            first = obs["first"].bool()
            c_act = c_row[valid[c_row] & (~done)]
            o_act = o_row[valid[o_row] & (~done)]
            act = torch.zeros(2 * pool_g, dtype=torch.uint8)

            if c_act.numel() > 0:
                tracker.update_from_obs(obs, c_act)
                hc_in = None
                if h_live is not None:
                    hc_in = torch.where(first[c_act][:, None], torch.zeros_like(h_live[c_act]), h_live[c_act])
                lg_c, hc_new = cand_w.policy(obs["ids"][c_act], obs["floats"][c_act], obs["legal"][c_act], h_in=hc_in)
                if h_live is not None and hc_new is not None:
                    h_live[c_act] = hc_new
                leg_c = obs["legal"][c_act].numpy().astype(bool)
                pi_c = osrch._softmax_np(lg_c, leg_c)

                # Snapshot non-trivial decisions where >= 2 moves have >= 5% prior (real search choices!)
                if len(saved_sides) < n_decisions and turn >= 2:
                    ph = 0 if turn < 10 else (1 if turn < 40 else 2)
                    if phase_cnt[ph] < phase_caps[ph]:
                        n_leg = leg_c.sum(axis=-1)
                        p_sorted = np.sort(pi_c, axis=-1)
                        p2nd = p_sorted[:, -2]
                        frc_c = forced[c_act].numpy()
                        c_np = c_act.numpy()
                        cand_idx = np.flatnonzero((~frc_c) & (n_leg >= 2) & (p2nd >= 0.05))
                        rng.shuffle(cand_idx)
                        for ci in cand_idx:
                            if len(saved_sides) >= n_decisions or phase_cnt[ph] >= phase_caps[ph]:
                                break
                            r_id = int(c_np[ci])
                            g_id = r_id >> 1
                            if per_game_taken[g_id] >= 3:
                                continue
                            s_id = len(saved_sides)
                            env.snap_save(torch.tensor([s_id], dtype=torch.int32), torch.tensor([g_id], dtype=torch.int32))
                            saved_sides.append(r_id & 1)
                            saved_turns.append(turn)
                            saved_h_bel.append(tracker.h_opp[g_id].detach().cpu().clone())
                            if h_live is not None:
                                saved_h_cand_pre.append(hc_in[ci].clone())
                                saved_h_cand_post.append(h_live[r_id].clone())
                            saved_obs_ids.append(obs["ids"][r_id].clone())
                            saved_obs_flt.append(obs["floats"][r_id].clone())
                            saved_obs_leg.append(obs["legal"][r_id].clone())
                            per_game_taken[g_id] += 1
                            phase_cnt[ph] += 1

                act[c_act] = torch.from_numpy(_sample_from_logits_np(lg_c, leg_c, rng, temp=1.0))

            if o_act.numel() > 0:
                lg_o, _ = opp_w.policy(obs["ids"][o_act], obs["floats"][o_act], obs["legal"][o_act])
                leg_o = obs["legal"][o_act].numpy().astype(bool)
                act[o_act] = torch.from_numpy(_sample_from_logits_np(lg_o, leg_o, rng, temp=0.0))

            obs = env.step(act)
            done |= obs["ended"].bool()

        N = len(saved_sides)
        assert N >= 8, f"Collected too few decisions ({N})"
        print(f"Collected {N} non-trivial decisions (Early={phase_cnt[0]}, Mid={phase_cnt[1]}, Late={phase_cnt[2]}) in {time.perf_counter()-t0:.1f}s.", flush=True)

        # 2. Restore all N snapshots into games 0..N-1 cleanly (fresh PRNG seeds!)
        snap_ids_t = torch.arange(N, dtype=torch.int32)
        obs_snap = env.snap_restore(snap_ids_t, snap_ids_t, osrch._nonzero_seeds((N,), rng))
        sides_r = np.asarray(saved_sides, dtype=np.int64)
        turns_r = np.asarray(saved_turns, dtype=np.int64)
        s_rows = 2 * np.arange(N, dtype=np.int64) + sides_r
        s_rows_t = torch.from_numpy(s_rows)
        h_me_pre = torch.stack(saved_h_cand_pre, dim=0) if saved_h_cand_pre else None
        h_me_root = torch.stack(saved_h_cand_post, dim=0) if saved_h_cand_post else None

        # Restore saved belief GRU states into tracker[0..N-1]
        for k_i in range(N):
            tracker.h_opp[k_i].copy_(saved_h_bel[k_i].to(device))

        # Compute candidate root policy & top-K support (up to 5 competitive moves + tactical moves)
        lg1, _ = cand_w.policy(obs_snap["ids"][s_rows_t], obs_snap["floats"][s_rows_t], obs_snap["legal"][s_rows_t], h_in=h_me_pre)
        leg1 = obs_snap["legal"][s_rows_t].numpy().astype(bool)
        pi1 = osrch._softmax_np(lg1, leg1)
        plain_picks = np.where(leg1, lg1, -1e9).argmax(axis=-1).astype(np.uint8)

        supp1 = np.zeros_like(leg1)
        for g in range(N):
            ord_a = np.argsort(np.where(leg1[g], pi1[g], -1.0))[::-1]
            kept = []
            for a in ord_a:
                if not leg1[g, a]:
                    continue
                if len(kept) < 2 or (len(kept) < 5 and pi1[g, a] >= 0.015):
                    kept.append(int(a))
            supp1[g, kept] = True

        # Pre-reserve tree slots for true roots (N) + belief roots (N * W) + max chunk (32768)
        W = int(worlds)
        N_true_base = 0
        N_bel_base = N
        base_roll = N + N * W + 64
        env.tree_reserve(base_roll + 32768 + 256)

        # Build TRUE un-determinized roots (slots 0..N-1) and BELIEF roots (slots N..N+N*W-1)
        true_ids = np.arange(N, dtype=np.int32)
        true_obs = env.tree_root(
            torch.from_numpy(true_ids),
            torch.arange(N, dtype=torch.int32),
            torch.zeros(N, dtype=torch.int64),  # det_seed=0 -> EXACT ground-truth hidden teams!
            torch.from_numpy(sides_r.astype(np.uint8)),
        )
        # True opponent root action under actual v11 (T=0) and under self-play pi2
        foe_true_rows = torch.from_numpy(2 * np.arange(N, dtype=np.int64) + (1 - sides_r))
        foe_true_leg = true_obs["legal"][foe_true_rows].numpy().astype(bool)
        no_ft = (~true_obs["valid"][foe_true_rows].numpy().astype(bool)) | (foe_true_leg.sum(-1) == 0)
        foe_true_leg[no_ft] = False; foe_true_leg[no_ft, 0] = True
        lg_opp_true_v11, _ = opp_w.policy(true_obs["ids"][foe_true_rows], true_obs["floats"][foe_true_rows], true_obs["legal"][foe_true_rows])
        a_opp_true_v11 = np.where(foe_true_leg, lg_opp_true_v11, -1e9).argmax(axis=-1).astype(np.uint8)
        lg_opp_true_self, _ = cand_w.policy(true_obs["ids"][foe_true_rows], true_obs["floats"][foe_true_rows], true_obs["legal"][foe_true_rows])
        pi2_true_self = osrch._softmax_np(lg_opp_true_self, foe_true_leg)

        # Belief-sampled roots (slots N..N+N*W-1)
        opp_sp_gw, opp_mv_gw = tracker.sample_teams(obs_snap, s_rows, target="opp", n_samples=W, rng=rng)
        bel_ids = np.arange(N_bel_base, N_bel_base + N * W, dtype=np.int32)
        bel_obs = env.tree_root_belief(
            torch.from_numpy(bel_ids),
            torch.from_numpy(np.repeat(np.arange(N, dtype=np.int32), W)),
            osrch._nonzero_seeds((N * W,), rng),
            torch.from_numpy(np.repeat(sides_r.astype(np.uint8), W)),
            torch.from_numpy(opp_sp_gw.reshape(N * W, 6)),
            torch.from_numpy(opp_mv_gw.reshape(N * W, 6, 4)),
        )
        bel_ids_gw = bel_ids.reshape(N, W)
        foe_bel_rows = torch.from_numpy(2 * np.arange(N * W, dtype=np.int64) + np.repeat(1 - sides_r, W))
        foe_bel_leg = bel_obs["legal"][foe_bel_rows].numpy().astype(bool)
        no_fb = (~bel_obs["valid"][foe_bel_rows].numpy().astype(bool)) | (foe_bel_leg.sum(-1) == 0)
        foe_bel_leg[no_fb] = False; foe_bel_leg[no_fb, 0] = True
        lg_opp_bel_self, _ = cand_w.policy(bel_obs["ids"][foe_bel_rows], bel_obs["floats"][foe_bel_rows], bel_obs["legal"][foe_bel_rows])
        pi2_bel_self = osrch._softmax_np(lg_opp_bel_self, foe_bel_leg).reshape(N, W, 9)
        lg_opp_bel_v11, _ = opp_w.policy(bel_obs["ids"][foe_bel_rows], bel_obs["floats"][foe_bel_rows], bel_obs["legal"][foe_bel_rows])
        pi2_bel_v11 = osrch._softmax_np(lg_opp_bel_v11, foe_bel_leg).reshape(N, W, 9)
        leg2_bel = foe_bel_leg.reshape(N, W, 9)

        # 3. Compute INDEPENDENT Reference Oracle Q_ref[N, 9] (SEPARATE judgment RNG! True state + v11 T=0 + full game!)
        print(f"Computing Reference Oracle Q_ref ({ref_rollouts} full-game CRN rollouts per action vs v11 T=0)...", flush=True)
        t_ref = time.perf_counter()
        rng_judge = np.random.default_rng(seed + 99999)  # strictly separate RNG from ALL selection runs!
        rg_l, ri_l, rtr_l = [], [], []
        for g in range(N):
            acts = np.flatnonzero(supp1[g])
            for a in acts:
                for k_r in range(ref_rollouts):
                    rg_l.append(g); ri_l.append(int(a)); rtr_l.append(g * ref_rollouts + k_r)
        rg_a = np.asarray(rg_l, dtype=np.int64)
        ri_a = np.asarray(ri_l, dtype=np.int64)
        rtr_a = np.asarray(rtr_l, dtype=np.int64)
        ref_seeds = osrch._nonzero_seeds((N * ref_rollouts, 16), rng_judge).numpy()
        ref_vals = _rollout_cells_flexible(
            env, cand_w, opp_w,
            true_ids[rg_a], sides_r[rg_a], ri_a.astype(np.uint8), a_opp_true_v11[rg_a],
            depth=120, base_slot=base_roll, rng=rng_judge,
            step_seeds=ref_seeds[rtr_a], opp_temp=0.0, cand_temp=1.0,
            h_me_init=None if h_me_root is None else h_me_root[rg_a],
        )
        Q_ref = np.full((N, 9), np.nan, dtype=np.float64)
        ref_tot = np.zeros((N, 9), dtype=np.float64)
        ref_cnt = np.zeros((N, 9), dtype=np.float64)
        np.add.at(ref_tot, (rg_a, ri_a), ref_vals)
        np.add.at(ref_cnt, (rg_a, ri_a), 1.0)
        Q_ref = np.where(ref_cnt > 0, ref_tot / np.maximum(ref_cnt, 1.0), -1e9)
        print(f"  Q_ref done in {time.perf_counter()-t_ref:.1f}s.", flush=True)

        # 4. Matched-World Sibling-Gap Value Diagnostic (MarkBrub §4 & §5: Top-2 moves in matched true world + CRN!)
        top2_a = np.zeros((N, 2), dtype=np.uint8)
        for g in range(N):
            ord_a = np.argsort(np.where(supp1[g], pi1[g], -1.0))[::-1]
            top2_a[g, 0] = int(ord_a[0])
            top2_a[g, 1] = int(ord_a[1])
        sib_g = np.repeat(np.arange(N, dtype=np.int64), 2 * 4)
        sib_which = np.tile(np.repeat([0, 1], 4), N)
        sib_tr = np.repeat(np.arange(N, dtype=np.int64), 2 * 4) * 4 + np.tile(np.arange(4), 2 * N)
        sib_ame = top2_a[sib_g, sib_which]
        sib_seeds = osrch._nonzero_seeds((N * 4, 4), rng_judge).numpy()
        v_d1_sib = _rollout_cells_flexible(
            env, cand_w, opp_w,
            true_ids[sib_g], sides_r[sib_g], sib_ame, a_opp_true_v11[sib_g],
            depth=1, base_slot=base_roll, rng=rng_judge,
            step_seeds=sib_seeds[sib_tr], opp_temp=0.0, cand_temp=1.0,
            h_me_init=None if h_me_root is None else h_me_root[sib_g],
        ).reshape(N, 2, 4).mean(axis=-1)
        dV_sib = v_d1_sib[:, 0] - v_d1_sib[:, 1]
        dQ_sib = Q_ref[np.arange(N), top2_a[:, 0]] - Q_ref[np.arange(N), top2_a[:, 1]]
        sib_mae = float(np.abs(dV_sib - dQ_sib).mean())
        sib_corr = float(np.corrcoef(dV_sib, dQ_sib)[0, 1]) if (dV_sib.std() > 1e-8 and dQ_sib.std() > 1e-8) else 0.0
        sig_m = np.abs(dQ_sib) >= 0.06  # >=3% true winrate gap
        sib_sign_acc = float((np.sign(dV_sib[sig_m]) == np.sign(dQ_sib[sig_m])).mean()) if sig_m.any() else float("nan")

        # 5. Run all 5 selection ablations (strictly fresh selection RNGs!)
        ablation_picks: dict[str, np.ndarray] = {"0_plain_T0": plain_picks}
        print("Running 5 one-factor-at-a-time oracle ablations...", flush=True)

        # 1. base_search (W belief worlds, B=256, D=4, pi2 opp, neural V_leaf)
        p_base, _ = _ataraxos_sh_pick(
            env, cand_w, cand_w, bel_ids_gw, sides_r, leg1, pi1, leg2_bel, pi2_bel_self, supp1,
            budget=base_budget, depth=depth, base_slot=base_roll, rng=np.random.default_rng(seed + 201),
            opp_temp=1.0, h_me_root=h_me_root,
        )
        ablation_picks["1_base_search"] = p_base

        # 2. +oracle_leaf_val (ONLY leaf value replaced by full-game MC continuation D=120!)
        p_oval, _ = _ataraxos_sh_pick(
            env, cand_w, cand_w, bel_ids_gw, sides_r, leg1, pi1, leg2_bel, pi2_bel_self, supp1,
            budget=base_budget, depth=120, base_slot=base_roll, rng=np.random.default_rng(seed + 202),
            opp_temp=1.0, h_me_root=h_me_root,
        )
        ablation_picks["2_+oracle_leaf_val"] = p_oval

        # 3. +more_samples (ONLY budget B=256 -> hi_budget=2048!)
        p_hi, _ = _ataraxos_sh_pick(
            env, cand_w, cand_w, bel_ids_gw, sides_r, leg1, pi1, leg2_bel, pi2_bel_self, supp1,
            budget=hi_budget, depth=depth, base_slot=base_roll, rng=np.random.default_rng(seed + 203),
            opp_temp=1.0, h_me_root=h_me_root,
        )
        ablation_picks["3_+more_samples"] = p_hi

        # 4. +oracle_opp_pol (ONLY opponent model replaced by actual v11 T=0!)
        p_oopp, _ = _ataraxos_sh_pick(
            env, cand_w, opp_w, bel_ids_gw, sides_r, leg1, pi1, leg2_bel, pi2_bel_v11, supp1,
            budget=base_budget, depth=depth, base_slot=base_roll, rng=np.random.default_rng(seed + 204),
            opp_temp=0.0, h_me_root=h_me_root,
        )
        ablation_picks["4_+oracle_opp_pol"] = p_oopp

        # 5. +oracle_belief (ONLY hidden-team determinization replaced by true hidden state!)
        true_ids_gw = true_ids[:, None]  # [N, 1] true state
        p_obel, _ = _ataraxos_sh_pick(
            env, cand_w, cand_w, true_ids_gw, sides_r, leg1, pi1, foe_true_leg[:, None, :], pi2_true_self[:, None, :], supp1,
            budget=base_budget, depth=depth, base_slot=base_roll, rng=np.random.default_rng(seed + 205),
            opp_temp=1.0, h_me_root=h_me_root,
        )
        ablation_picks["5_+oracle_belief"] = p_obel

        # 6. Print MarkBrub §5 & §6 Regret + Override-Value table!
        ar_n = np.arange(N)
        q_best = np.where(supp1, Q_ref, -1e9).max(axis=-1)
        q_plain = Q_ref[ar_n, plain_picks]

        print(f"\nMatched-World Sibling Gap (D=1 top-2): MAE={sib_mae:.4f} | corr={sib_corr:+.3f} | sign_acc(|dQ|>=0.06)={100*sib_sign_acc:.1f}% (n={int(sig_m.sum())})")
        print(f"\n{'Condition':20s} | {'Regret (WR%)':14s} | {'vs Plain':10s} | {'Ovr%':6s} | {'Help%':6s} | {'+Gain/-Loss':13s} | {'FlipBase':8s}")
        print("-" * 96)
        summary_rows = {}
        for cname, picks in ablation_picks.items():
            q_c = Q_ref[ar_n, picks]
            # Convert [-1, 1] value to win-probability percentage points (* 50.0)
            reg = (q_best - q_c) * 50.0
            reg_m = float(reg.mean())
            reg_se = float(reg.std(ddof=1) / math.sqrt(N))
            delta_pl = (q_c - q_plain) * 50.0
            dpl_m = float(delta_pl.mean())
            ovr = picks != plain_picks
            ovr_pct = 100.0 * float(ovr.mean())
            if np.any(ovr):
                d_ovr = delta_pl[ovr]
                help_pct = 100.0 * float((d_ovr > 0.0).mean())
                pos_g = float(d_ovr[d_ovr > 0.0].mean()) if np.any(d_ovr > 0.0) else 0.0
                neg_l = float(d_ovr[d_ovr < 0.0].mean()) if np.any(d_ovr < 0.0) else 0.0
            else:
                help_pct = pos_g = neg_l = 0.0
            flip_b = 100.0 * float((picks != p_base).mean())
            print(
                f"{cname:20s} | {reg_m:5.2f}% ± {reg_se:4.2f}% | {dpl_m:+6.2f}% WR | {ovr_pct:5.1f}% | "
                f"{help_pct:5.1f}% | +{pos_g:4.1f}%/{neg_l:+5.1f}% | {flip_b:6.1f}%",
                flush=True,
            )
            summary_rows[cname] = {
                "regret_wr_pct": reg_m, "regret_se": reg_se, "delta_vs_plain_wr_pct": dpl_m,
                "override_pct": ovr_pct, "help_pct": help_pct, "flip_vs_base_pct": flip_b,
            }
        print("=" * 96)
        return {
            "label": label, "ckpt": ckpt_path, "n_decisions": N,
            "sibling_mae": sib_mae, "sibling_corr": sib_corr, "sibling_sign_acc": sib_sign_acc,
            "conditions": summary_rows, "seconds": time.perf_counter() - t0,
        }
    finally:
        env.close()


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", action="append", default=[], help="Candidate `name=path` (repeatable; defaults to oak_nano + v4_2600)")
    ap.add_argument("--opponent", default="/root/work/v11/rl/swa.pt", help="Reference opponent checkpoint (played at T=0.0)")
    ap.add_argument("--decisions", type=int, default=128, help="Saved non-trivial search decisions per model")
    ap.add_argument("--ref-rollouts", type=int, default=32, help="Independent full-game CRN rollouts per action for Q_ref")
    ap.add_argument("--base-budget", type=int, default=256, help="Base search rollout budget")
    ap.add_argument("--hi-budget", type=int, default=2048, help="High-sample ablation budget (+more_samples)")
    ap.add_argument("--worlds", type=int, default=16, help="Belief worlds W")
    ap.add_argument("--depth", type=int, default=4, help="Base rollout depth D")
    ap.add_argument("--tables", default="selfplay/data/tables")
    ap.add_argument("--teams-a", default="selfplay/teams/superpool/gen1ou")
    ap.add_argument("--teams-b", default="selfplay/data/teams/hl_05_26/gen1ou")
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--device", default="")
    ap.add_argument("--out-json", default="")
    args = ap.parse_args(argv)

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    threads = args.threads if args.threads > 0 else available_cpus()
    team_dirs = tuple(d for d in (args.teams_a, args.teams_b) if Path(d).is_dir())
    shares = tuple(1.0 / len(team_dirs) for _ in team_dirs)

    cands: list[tuple[str, str]] = []
    if args.ckpt:
        for spec in args.ckpt:
            n, p = spec.split("=", 1) if "=" in spec else (Path(spec).stem, spec)
            cands.append((n, p))
    else:
        for n, p in DEFAULT_CANDS:
            if Path(p).is_file():
                cands.append((n, p))
    if not cands:
        raise RuntimeError("No candidate checkpoints found; pass --ckpt name=path")

    opp_path = args.opponent if Path(args.opponent).is_file() else cands[0][1]
    belief_model = bmod.TrajectoryBeliefModel().to(device)

    all_res = []
    for lbl, path in cands:
        res = run_oracle_bottleneck_for_model(
            lbl, path, opp_path, belief_model,
            n_decisions=args.decisions, ref_rollouts=args.ref_rollouts,
            base_budget=args.base_budget, hi_budget=args.hi_budget,
            worlds=args.worlds, depth=args.depth,
            tables=args.tables, team_dirs=team_dirs, shares=shares,
            threads=threads, seed=args.seed, device=device,
        )
        all_res.append(res)

    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(all_res, indent=2))
        print(f"Saved results -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
