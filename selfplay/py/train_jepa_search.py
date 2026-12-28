"""Phase-2 Counterfactual JEPA World-Model Trainer & Zero-Zig 1-Ply Latent Search Evaluator.

Trains BOTH:
  1. `ActionJepaHead` (1-player opponent-marginalized 1-ply latent predictor `P(z_0, u_a) -> z_hat_1, V_1p`):
       100% public observation only, zero belief sampling, zero Zig rollouts (<0.05 ms/move).
  2. `JointActionJepaWorldModel` (2-player joint-action 1-ply latent predictor `P(z_0, u_a, u_b) -> z_hat_1, V_2p`):
       Evaluates all <=9x9 joint-action cells in one GPU MLP pass (<0.2 ms) and solves exact KL-regularized
       1-ply Nash via `solve_regularized_nash_1ply`.

Training combines prior-art JEPA + MarkBrub counterfactual sibling search-value training:
  - Collects representative middlegame decisions in Zig (zero abs-advantage filtering).
  - Branches matched-world sibling pairs `(a_1, a_2)` under identical CRN dice + `K_mc` full-game rollouts
    (60% top-2 + 40% off-policy challengers so rare/bad actions get true counterfactual supervision).
  - Optimizes:
      L = jepa_w * (1 - cos(pred(proj(z_hat_1)), sg(proj_ema(z_1))) + 0.05 * L_var)
        + BCE(V(z_hat_1), Y)
        + gap_w * ((V(z_hat_1a) - V(z_hat_1b)) - (Y_a - Y_b))^2
  - Evaluates strictly on held-out decisions (split by decision, zero leaf leakage) and optionally runs
    paired head-to-head Gen 1 OU games comparing plain `T=0` vs JEPA-1ply lookahead (`--eval-games`).

Usage (on Vast, ~5-10 min on RTX 3090 using existing OakNano-1M):
    python selfplay/py/train_jepa_search.py \
        --ckpt /root/work/oak_nano_1m/rl/ema_150.pt \
        --out /root/work/oak_nano_1m/jepa_wm.pt \
        --pairs 4000 --mc-rollouts 16 --eval-games 1000
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import evaluate as ev  # noqa: E402
import oak_search as osrch  # noqa: E402
import oracle_bottleneck_test as obt  # noqa: E402
import pkrl  # noqa: E402
from cpus import available_cpus  # noqa: E402
from oak_jepa import (  # noqa: E402
    ActionJepaHead,
    DeltaJepaWorldModel,
    JointActionJepaWorldModel,
    StochasticAfterstateJepaWorldModel,
    encode_root_latents,
    solve_regularized_nash_1ply,
)


def _wld_to_win(v_logits: torch.Tensor) -> torch.Tensor:
    pr = torch.softmax(v_logits.float(), dim=-1)
    return pr[..., 0] + 0.5 * pr[..., 2]


def _bce_prob(p: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    pc = p.float().clamp(1e-6, 1.0 - 1e-6)
    yf = y.float().clamp(0.0, 1.0)
    return -(yf * torch.log(pc) + (1.0 - yf) * torch.log(1.0 - pc))


def _sibling_metrics(
    pa: np.ndarray,
    pb: np.ndarray,
    ya: np.ndarray,
    yb: np.ndarray,
    var_y: np.ndarray,
    mc_k: int,
) -> dict[str, float]:
    p_all = np.clip(np.concatenate([pa, pb]), 1e-6, 1.0 - 1e-6)
    y_all = np.clip(np.concatenate([ya, yb]), 0.0, 1.0)
    bce = float((-(y_all * np.log(p_all) + (1.0 - y_all) * np.log(1.0 - p_all))).mean())
    raw_mse = float(((p_all - y_all) ** 2).mean())
    nc_mse = float(raw_mse - float(var_y.mean()) / max(1, int(mc_k)))
    dp = pa - pb
    dy = ya - yb
    mae = float(np.abs(dp - dy).mean())
    c_p = dp - dp.mean()
    c_y = dy - dy.mean()
    denom = float(np.linalg.norm(c_p) * np.linalg.norm(c_y))
    corr = float(np.dot(c_p, c_y) / max(denom, 1e-12))
    big = np.abs(dy) >= 0.06
    sign_acc = float((np.sign(dp[big]) == np.sign(dy[big])).mean()) if np.any(big) else 0.5
    return {
        "n_pairs": int(len(pa)),
        "leaf_bce": bce,
        "nc_mse": nc_mse,
        "gap_mae": mae,
        "gap_corr": corr,
        "sign_acc": sign_acc,
        "n_sign": int(big.sum()),
    }


@torch.no_grad()
def collect_counterfactual_jepa_dataset(
    model: nn.Module,
    opp_model: nn.Module,
    device: torch.device,
    *,
    pairs: int = 4000,
    mc_rollouts: int = 16,
    teams: tuple[str, ...],
    shares: tuple[float, ...],
    tables: str,
    threads: int,
    seed: int = 202604,
) -> dict[str, torch.Tensor]:
    """Collect matched-world 1-ply counterfactual sibling pairs `(a_1, a_2, b_opp)` in Zig."""
    amp = device.type == "cuda"
    rng = np.random.default_rng(seed)
    cand_w = obt._ModelEvalWrapper(model, device)
    opp_w = obt._ModelEvalWrapper(opp_model, device)

    env_games = min(256, max(64, pairs // 4))
    chunks: list[dict[str, torch.Tensor]] = []
    collected = 0
    round_idx = 0
    t0 = time.perf_counter()

    while collected < pairs:
        need_p = min(256, pairs - collected)
        pool_g = max(64, min(env_games, need_p))
        env = pkrl.Env(
            pool_g,
            min(threads, 32),
            seed + 1009 * (round_idx + 1),
            tables,
            list(teams),
            shares=list(shares),
            max_turns=300,
        )
        env.set_skip_events(True)
        env.snap_reserve(need_p + 16)
        try:
            obs = env.reset()
            saved_sides: list[int] = []
            per_game = np.zeros(pool_g, dtype=np.int32)
            done = torch.zeros(pool_g, dtype=torch.bool)
            cand_side = (np.arange(pool_g) + round_idx) & 1

            for turn in range(1, 140):
                if len(saved_sides) >= need_p or bool(done.all()):
                    break
                valid = obs["valid"].bool()
                forced = obs["forced"].bool()
                act = torch.zeros(2 * pool_g, dtype=torch.uint8)

                for is_cand in (True, False):
                    want_s = torch.from_numpy(cand_side if is_cand else (1 - cand_side))
                    row_s = torch.arange(2 * pool_g) & 1
                    g_ids = torch.arange(2 * pool_g) >> 1
                    mask = valid & (~done[g_ids]) & (row_s == want_s[g_ids])
                    idx = torch.nonzero(mask, as_tuple=False).squeeze(1)
                    if idx.numel() == 0:
                        continue
                    w = cand_w if is_cand else opp_w
                    lg, _ = w.policy(obs["ids"][idx], obs["floats"][idx], obs["legal"][idx])
                    leg = obs["legal"][idx].numpy().astype(bool)
                    pi = osrch._softmax_np(lg, leg)

                    if is_cand and len(saved_sides) < need_p and turn >= 2 and (turn % 4 == (round_idx % 4)):
                        idx_np = idx.numpy()
                        frc_np = forced[idx].numpy()
                        n_leg = leg.sum(axis=-1)
                        p2nd = np.sort(pi, axis=-1)[:, -2]
                        cand_i = np.flatnonzero((~frc_np) & (n_leg >= 2) & (p2nd >= 0.02))
                        rng.shuffle(cand_i)
                        for ci in cand_i:
                            if len(saved_sides) >= need_p:
                                break
                            r_id = int(idx_np[ci])
                            g_id = r_id >> 1
                            if per_game[g_id] >= 2:
                                continue
                            s_id = len(saved_sides)
                            env.snap_save(torch.tensor([s_id], dtype=torch.int32), torch.tensor([g_id], dtype=torch.int32))
                            saved_sides.append(r_id & 1)
                            per_game[g_id] += 1

                    act[idx] = torch.from_numpy(obt._sample_from_logits_np(lg, leg, rng, temp=1.0))

                obs = env.step(act)
                done |= obs["ended"].bool()

            P = len(saved_sides)
            if P == 0:
                round_idx += 1
                continue

            snap_t = torch.arange(P, dtype=torch.int32)
            obs_s = env.snap_restore(snap_t, snap_t, osrch._nonzero_seeds((P,), rng))
            sides_p = np.asarray(saved_sides, dtype=np.int64)
            s_rows = torch.from_numpy(2 * np.arange(P, dtype=np.int64) + sides_p)
            foe_r = torch.from_numpy(2 * np.arange(P, dtype=np.int64) + (1 - sides_p))

            lg_p, _ = cand_w.policy(obs_s["ids"][s_rows], obs_s["floats"][s_rows], obs_s["legal"][s_rows])
            leg_p = obs_s["legal"][s_rows].numpy().astype(bool)
            pi_p = osrch._softmax_np(lg_p, leg_p)

            sib_a = np.zeros(P, dtype=np.uint8)
            sib_b = np.zeros(P, dtype=np.uint8)
            for k in range(P):
                ord_m = np.argsort(np.where(leg_p[k], pi_p[k], -1.0))[::-1]
                leg_m = [int(x) for x in ord_m if leg_p[k, x]]
                sib_a[k] = leg_m[0]
                if len(leg_m) >= 3 and rng.random() < 0.40:
                    sib_b[k] = leg_m[int(rng.integers(1, len(leg_m)))]
                else:
                    sib_b[k] = leg_m[min(1, len(leg_m) - 1)]

            mc_k = max(2, int(mc_rollouts))
            base_mc = 3 * P + 64
            env.tree_reserve(base_mc + min(2 * P * mc_k, 32768) + 256)

            root_ids = np.arange(P, dtype=np.int32)
            root_obs = env.tree_root(
                torch.from_numpy(root_ids),
                torch.arange(P, dtype=torch.int32),
                torch.zeros(P, dtype=torch.int64),
                torch.from_numpy(sides_p.astype(np.uint8)),
            )
            foe_leg = root_obs["legal"][foe_r].numpy().astype(bool)
            no_f = (~root_obs["valid"][foe_r].numpy().astype(bool)) | (foe_leg.sum(-1) == 0)
            foe_leg[no_f] = False
            foe_leg[no_f, 0] = True
            lg_f, _ = opp_w.policy(root_obs["ids"][foe_r], root_obs["floats"][foe_r], root_obs["legal"][foe_r])
            # 75% opponent policy sample + 25% uniform legal challenger for joint-action coverage
            a_foe = obt._sample_from_logits_np(lg_f, foe_leg, rng, temp=1.0)
            for k in range(P):
                if rng.random() < 0.25:
                    fl_k = np.flatnonzero(foe_leg[k])
                    if len(fl_k) >= 2:
                        a_foe[k] = int(fl_k[int(rng.integers(0, len(fl_k)))])

            # Step BOTH siblings (sib_a, a_foe) and (sib_b, a_foe) with identical CRN dice!
            leaf_slots = np.arange(P, 3 * P, dtype=np.int32)
            par_2p = np.concatenate([root_ids, root_ids])
            sides_2p = np.concatenate([sides_p, sides_p])
            ame_2p = np.concatenate([sib_a, sib_b])
            aopp_2p = np.concatenate([a_foe, a_foe])
            s_crn = osrch._nonzero_seeds((P,), rng).numpy()
            seeds_2p = np.concatenate([s_crn, s_crn])

            a1_l = np.where(sides_2p == 0, ame_2p, aopp_2p).astype(np.uint8)
            a2_l = np.where(sides_2p == 0, aopp_2p, ame_2p).astype(np.uint8)
            obs_l_raw = env.tree_step(
                torch.from_numpy(par_2p),
                torch.from_numpy(leaf_slots),
                torch.from_numpy(a1_l),
                torch.from_numpy(a2_l),
                torch.from_numpy(seeds_2p.astype(np.int64)),
            )
            obs_l = {k: obs_l_raw[k].clone() for k in ("ids", "floats", "legal", "valid", "ended")}

            # Keep pairs where BOTH sibling leaves are alive & valid
            ended_l = obs_l["ended"].numpy().astype(bool)
            my_r_a = 2 * np.arange(P) + sides_p
            my_r_b = 2 * (np.arange(P) + P) + sides_p
            both_ok = (~ended_l[:P]) & (~ended_l[P:])
            both_ok &= obs_l["valid"][my_r_a].numpy().astype(bool) & obs_l["valid"][my_r_b].numpy().astype(bool)
            ok_idx = np.flatnonzero(both_ok)
            if len(ok_idx) == 0:
                round_idx += 1
                continue

            K_ok = len(ok_idx)
            ra_t = torch.from_numpy(my_r_a[ok_idx])
            rb_t = torch.from_numpy(my_r_b[ok_idx])
            oa_t = torch.from_numpy(2 * ok_idx + (1 - sides_p[ok_idx]))
            ob_t = torch.from_numpy(2 * (ok_idx + P) + (1 - sides_p[ok_idx]))

            lg_la, _ = cand_w.policy(obs_l["ids"][ra_t], obs_l["floats"][ra_t], obs_l["legal"][ra_t])
            lg_lb, _ = cand_w.policy(obs_l["ids"][rb_t], obs_l["floats"][rb_t], obs_l["legal"][rb_t])
            lg_oa, _ = opp_w.policy(obs_l["ids"][oa_t], obs_l["floats"][oa_t], obs_l["legal"][oa_t])
            lg_ob, _ = opp_w.policy(obs_l["ids"][ob_t], obs_l["floats"][ob_t], obs_l["legal"][ob_t])

            rep_a = np.repeat(np.arange(K_ok), mc_k)
            leg_la_rep = obs_l["legal"][ra_t].numpy().astype(bool)[rep_a]
            leg_lb_rep = obs_l["legal"][rb_t].numpy().astype(bool)[rep_a]
            leg_oa_rep = obs_l["legal"][oa_t].numpy().astype(bool)[rep_a]
            leg_ob_rep = obs_l["legal"][ob_t].numpy().astype(bool)[rep_a]
            leg_oa_rep[leg_oa_rep.sum(-1) == 0, 0] = True
            leg_ob_rep[leg_ob_rep.sum(-1) == 0, 0] = True

            am_a = obt._sample_from_logits_np(lg_la[rep_a], leg_la_rep, rng, temp=1.0)
            am_b = obt._sample_from_logits_np(lg_lb[rep_a], leg_lb_rep, rng, temp=1.0)
            ao_a = obt._sample_from_logits_np(lg_oa[rep_a], leg_oa_rep, rng, temp=1.0)
            ao_b = obt._sample_from_logits_np(lg_ob[rep_a], leg_ob_rep, rng, temp=1.0)

            par_mc = np.concatenate([leaf_slots[ok_idx][rep_a], leaf_slots[ok_idx + P][rep_a]])
            sid_mc = np.concatenate([sides_p[ok_idx][rep_a], sides_p[ok_idx][rep_a]])
            am_mc = np.concatenate([am_a, am_b])
            ao_mc = np.concatenate([ao_a, ao_b])

            mc_vals = obt._rollout_cells_flexible(
                env, cand_w, opp_w, par_mc, sid_mc, am_mc, ao_mc,
                depth=120, base_slot=base_mc, rng=rng, opp_temp=1.0, cand_temp=1.0,
            )
            mc_p = 0.5 * (mc_vals + 1.0)
            ya_mat = mc_p[: K_ok * mc_k].reshape(K_ok, mc_k)
            yb_mat = mc_p[K_ok * mc_k :].reshape(K_ok, mc_k)
            ya_mean = ya_mat.mean(axis=-1).astype(np.float32)
            yb_mean = yb_mat.mean(axis=-1).astype(np.float32)
            var_mean = (0.5 * (ya_mat.var(axis=-1, ddof=1) + yb_mat.var(axis=-1, ddof=1))).astype(np.float32)

            # Encode root (mine + foe) and 1-ply leaf latents on GPU via frozen backbone
            ok_t = torch.from_numpy(ok_idx)
            my_ids_0 = root_obs["ids"][s_rows[ok_t]].to(device)
            my_fl_0 = root_obs["floats"][s_rows[ok_t]].to(device)
            my_leg_0 = root_obs["legal"][s_rows[ok_t]].to(device)
            z0, u_mine_all, _, v0_logits, active_ctx = encode_root_latents(
                model, my_ids_0, my_fl_0, my_leg_0, amp=amp, return_ctx=True,
            )

            foe_ids_0 = root_obs["ids"][foe_r[ok_t]].to(device)
            foe_fl_0 = root_obs["floats"][foe_r[ok_t]].to(device)
            foe_leg_0 = root_obs["legal"][foe_r[ok_t]].to(device).clone()
            foe_leg_0[:, 0] = torch.where(foe_leg_0.sum(-1) == 0, torch.ones_like(foe_leg_0[:, 0]), foe_leg_0[:, 0])
            _, u_opp_all, _, _ = encode_root_latents(model, foe_ids_0, foe_fl_0, foe_leg_0, amp=amp)

            l_ids = torch.cat([obs_l["ids"][ra_t], obs_l["ids"][rb_t]], dim=0).to(device)
            l_fl = torch.cat([obs_l["floats"][ra_t], obs_l["floats"][rb_t]], dim=0).to(device)
            l_leg = torch.cat([obs_l["legal"][ra_t], obs_l["legal"][rb_t]], dim=0).to(device).clone()
            l_leg[:, 0] = torch.where(l_leg.sum(-1) == 0, torch.ones_like(l_leg[:, 0]), l_leg[:, 0])
            z1_2p, _, _, v1_2p = encode_root_latents(model, l_ids, l_fl, l_leg, amp=amp)

            ar_k = torch.arange(K_ok, device=device)
            sa_t = torch.from_numpy(sib_a[ok_idx].astype(np.int64)).to(device)
            sb_t = torch.from_numpy(sib_b[ok_idx].astype(np.int64)).to(device)
            af_t = torch.from_numpy(a_foe[ok_idx].astype(np.int64)).to(device)

            chunks.append({
                "z0": z0.cpu(),
                "active_ctx": active_ctx.cpu(),
                "v0_logits": v0_logits.cpu(),
                "u_mine_a": u_mine_all[ar_k, sa_t].cpu(),
                "u_mine_b": u_mine_all[ar_k, sb_t].cpu(),
                "u_opp": u_opp_all[ar_k, af_t].cpu(),
                "z1_a": z1_2p[:K_ok].cpu(),
                "z1_b": z1_2p[K_ok:].cpu(),
                "base_v1_a": _wld_to_win(v1_2p[:K_ok]).cpu(),
                "base_v1_b": _wld_to_win(v1_2p[K_ok:]).cpu(),
                "alive_a": torch.ones(K_ok, dtype=torch.bool),
                "alive_b": torch.ones(K_ok, dtype=torch.bool),
                "y_a": torch.from_numpy(ya_mean),
                "y_b": torch.from_numpy(yb_mean),
                "var_y": torch.from_numpy(var_mean),
            })
            collected += K_ok
            round_idx += 1
            print(f"  collected {collected}/{pairs} matched-world sibling pairs ({time.perf_counter() - t0:.1f}s)...", flush=True)
        finally:
            env.close()

    return {k: torch.cat([c[k] for c in chunks], dim=0)[:pairs] for k in chunks[0]}


def train_jepa_world_models(
    data: dict[str, torch.Tensor],
    backbone: nn.Module,
    device: torch.device,
    *,
    epochs: int = 40,
    batch_size: int = 256,
    lr: float = 1.5e-3,
    jepa_w: float = 0.50,
    gap_w: float = 3.0,
    var_w: float = 0.05,
    mc_rollouts: int = 16,
    seed: int = 42,
) -> tuple[JointActionJepaWorldModel, ActionJepaHead, nn.Linear, dict]:
    """Train both Joint-Action (2p) and Public Marginal (1p) JEPA world models on counterfactual data."""
    torch.manual_seed(seed)
    N = int(data["z0"].shape[0])
    d_lat = int(data["z0"].shape[-1])
    d_act = int(data["u_mine_a"].shape[-1])

    perm = torch.randperm(N)
    n_val = min(max(1, N // 3), max(16, int(round(0.15 * N))))
    val_idx = perm[:n_val]
    tr_idx = perm[n_val:]

    # Baseline: backbone's own value_head evaluated on real 1-ply Zig leaves s_1!
    base_val = _sibling_metrics(
        data["base_v1_a"][val_idx].numpy(),
        data["base_v1_b"][val_idx].numpy(),
        data["y_a"][val_idx].numpy(),
        data["y_b"][val_idx].numpy(),
        data["var_y"][torch.cat([val_idx, val_idx + N])].numpy() if data["var_y"].shape[0] == 2 * N else data["var_y"][val_idx].numpy(),
        mc_rollouts,
    )

    # 1. Joint-Action 2p JEPA World Model
    wm_2p = JointActionJepaWorldModel(d_lat, d_act, proj_dim=d_lat).to(device)
    wm_2p.init_value_from(backbone.value_head)
    wm_2p_ema = copy.deepcopy(wm_2p).eval().requires_grad_(False)
    opt_2p = torch.optim.AdamW(wm_2p.parameters(), lr=lr, weight_decay=1e-3)
    sched_2p = torch.optim.lr_scheduler.CosineAnnealingLR(opt_2p, T_max=max(1, epochs), eta_min=lr * 0.05)

    # 2. Public Marginal 1p JEPA World Model (zero belief worlds needed at inference!)
    jepa_1p = ActionJepaHead(d_lat, d_act, proj_dim=d_lat, val_refine=False).to(device)
    jepa_1p_ema = copy.deepcopy(jepa_1p).eval().requires_grad_(False)
    vhead_1p = nn.Linear(d_lat, 3).to(device)
    with torch.no_grad():
        vhead_1p.weight.copy_(backbone.value_head.weight)
        vhead_1p.bias.copy_(backbone.value_head.bias)
    opt_1p = torch.optim.AdamW(list(jepa_1p.parameters()) + list(vhead_1p.parameters()), lr=lr, weight_decay=1e-3)
    sched_1p = torch.optim.lr_scheduler.CosineAnnealingLR(opt_1p, T_max=max(1, epochs), eta_min=lr * 0.05)

    def _var_floor(p_raw: torch.Tensor) -> torch.Tensor:
        if p_raw.shape[0] < 4:
            return p_raw.new_zeros(())
        std = torch.sqrt(p_raw.float().var(dim=0, unbiased=False) + 1e-4)
        return F.relu(1.0 - std).mean()

    dev_d = {k: v.to(device) for k, v in data.items()}
    best_2p_sd = None
    best_1p_sd = None
    best_v1p_sd = None
    best_2p_loss = float("inf")
    best_1p_loss = float("inf")

    for ep in range(1, epochs + 1):
        wm_2p.train()
        jepa_1p.train()
        vhead_1p.train()
        order = tr_idx[torch.randperm(tr_idx.numel())]
        for s in range(0, order.numel(), batch_size):
            b = order[s:s + batch_size]
            if b.numel() < 8:
                continue
            z0 = dev_d["z0"][b]
            uma, umb, uo = dev_d["u_mine_a"][b], dev_d["u_mine_b"][b], dev_d["u_opp"][b]
            z1a, z1b = dev_d["z1_a"][b], dev_d["z1_b"][b]
            aa, ab = dev_d["alive_a"][b].float(), dev_d["alive_b"][b].float()
            ya, yb = dev_d["y_a"][b], dev_d["y_b"][b]

            # --- Step 2p Joint-Action JEPA ---
            opt_2p.zero_grad(set_to_none=True)
            zha, va = wm_2p.predict_pair(z0, uma, uo)
            zhb, vb = wm_2p.predict_pair(z0, umb, uo)
            pa, pb = _wld_to_win(va), _wld_to_win(vb)
            with torch.no_grad():
                ta = wm_2p_ema.projector(z1a).float()
                tb = wm_2p_ema.projector(z1b).float()
            qa = wm_2p.predictor(wm_2p.projector(zha)).float()
            qb = wm_2p.predictor(wm_2p.projector(zhb)).float()
            dyn_2p = (
                ((1.0 - F.cosine_similarity(qa, ta, dim=-1)) * aa).sum()
                + ((1.0 - F.cosine_similarity(qb, tb, dim=-1)) * ab).sum()
            ) / (aa.sum() + ab.sum()).clamp_min(1.0)
            var_2p = _var_floor(wm_2p.projector(torch.cat([zha, zhb], dim=0)))
            bce_2p = 0.5 * (_bce_prob(pa, ya).mean() + _bce_prob(pb, yb).mean())
            gap_2p = (((pa - pb) - (ya - yb)) ** 2).mean()
            loss_2p = bce_2p + gap_w * gap_2p + jepa_w * (dyn_2p + var_w * var_2p)
            loss_2p.backward()
            torch.nn.utils.clip_grad_norm_(wm_2p.parameters(), 1.0)
            opt_2p.step()
            with torch.no_grad():
                for pe, p in zip(wm_2p_ema.parameters(), wm_2p.parameters()):
                    pe.mul_(0.98).add_(p, alpha=0.02)

            # --- Step 1p Public-Marginal JEPA ---
            opt_1p.zero_grad(set_to_none=True)
            z1pa = jepa_1p.predict_next(z0, uma)
            z1pb = jepa_1p.predict_next(z0, umb)
            p1a, p1b = _wld_to_win(vhead_1p(z1pa)), _wld_to_win(vhead_1p(z1pb))
            with torch.no_grad():
                t1a = jepa_1p_ema.project(z1a).float()
                t1b = jepa_1p_ema.project(z1b).float()
            q1a = jepa_1p.predict_proj(z1pa).float()
            q1b = jepa_1p.predict_proj(z1pb).float()
            dyn_1p = (
                ((1.0 - F.cosine_similarity(q1a, t1a, dim=-1)) * aa).sum()
                + ((1.0 - F.cosine_similarity(q1b, t1b, dim=-1)) * ab).sum()
            ) / (aa.sum() + ab.sum()).clamp_min(1.0)
            var_1p = _var_floor(jepa_1p.project(torch.cat([z1pa, z1pb], dim=0)))
            bce_1p = 0.5 * (_bce_prob(p1a, ya).mean() + _bce_prob(p1b, yb).mean())
            gap_1p = (((p1a - p1b) - (ya - yb)) ** 2).mean()
            loss_1p = bce_1p + gap_w * gap_1p + jepa_w * (dyn_1p + var_w * var_1p)
            loss_1p.backward()
            torch.nn.utils.clip_grad_norm_(list(jepa_1p.parameters()) + list(vhead_1p.parameters()), 1.0)
            opt_1p.step()
            with torch.no_grad():
                for pe, p in zip(jepa_1p_ema.parameters(), jepa_1p.parameters()):
                    pe.mul_(0.98).add_(p, alpha=0.02)

        sched_2p.step()
        sched_1p.step()

        # Held-out decision validation
        wm_2p.eval()
        jepa_1p.eval()
        vhead_1p.eval()
        with torch.no_grad():
            z0 = dev_d["z0"][val_idx]
            uma, umb, uo = dev_d["u_mine_a"][val_idx], dev_d["u_mine_b"][val_idx], dev_d["u_opp"][val_idx]
            z1a, z1b = dev_d["z1_a"][val_idx], dev_d["z1_b"][val_idx]
            aa, ab = dev_d["alive_a"][val_idx].float(), dev_d["alive_b"][val_idx].float()
            ya_np, yb_np = data["y_a"][val_idx].numpy(), data["y_b"][val_idx].numpy()
            vy_np = data["var_y"][val_idx].numpy()

            zha, va = wm_2p.predict_pair(z0, uma, uo)
            zhb, vb = wm_2p.predict_pair(z0, umb, uo)
            pa_2, pb_2 = _wld_to_win(va).cpu().numpy(), _wld_to_win(vb).cpu().numpy()
            m2 = _sibling_metrics(pa_2, pb_2, ya_np, yb_np, vy_np, mc_rollouts)
            cos2 = float((
                (F.cosine_similarity(wm_2p.predictor(wm_2p.projector(zha)).float(), wm_2p_ema.projector(z1a).float(), dim=-1) * aa).sum()
                + (F.cosine_similarity(wm_2p.predictor(wm_2p.projector(zhb)).float(), wm_2p_ema.projector(z1b).float(), dim=-1) * ab).sum()
            ).item() / max(float((aa.sum() + ab.sum()).item()), 1.0))
            m2["lat_cos"] = cos2
            sc2 = m2["leaf_bce"] + gap_w * (m2["gap_mae"] ** 2)
            if sc2 < best_2p_loss:
                best_2p_loss = sc2
                best_2p_sd = copy.deepcopy(wm_2p.state_dict())
                best_m2 = m2

            z1pa, z1pb = jepa_1p.predict_next(z0, uma), jepa_1p.predict_next(z0, umb)
            pa_1, pb_1 = _wld_to_win(vhead_1p(z1pa)).cpu().numpy(), _wld_to_win(vhead_1p(z1pb)).cpu().numpy()
            m1 = _sibling_metrics(pa_1, pb_1, ya_np, yb_np, vy_np, mc_rollouts)
            cos1 = float((
                (F.cosine_similarity(jepa_1p.predict_proj(z1pa).float(), jepa_1p_ema.project(z1a).float(), dim=-1) * aa).sum()
                + (F.cosine_similarity(jepa_1p.predict_proj(z1pb).float(), jepa_1p_ema.project(z1b).float(), dim=-1) * ab).sum()
            ).item() / max(float((aa.sum() + ab.sum()).item()), 1.0))
            m1["lat_cos"] = cos1
            sc1 = m1["leaf_bce"] + gap_w * (m1["gap_mae"] ** 2)
            if sc1 < best_1p_loss:
                best_1p_loss = sc1
                best_1p_sd = copy.deepcopy(jepa_1p.state_dict())
                best_v1p_sd = copy.deepcopy(vhead_1p.state_dict())
                best_m1 = m1

    if best_2p_sd is not None:
        wm_2p.load_state_dict(best_2p_sd)
    if best_1p_sd is not None:
        jepa_1p.load_state_dict(best_1p_sd)
        vhead_1p.load_state_dict(best_v1p_sd)

    report = {"baseline_real_leaf_V": base_val, "jepa_1p_public": best_m1, "jepa_2p_joint": best_m2}
    return wm_2p, jepa_1p, vhead_1p, report


def train_delta_jepa_world_models(
    data: dict[str, torch.Tensor],
    device: torch.device,
    *,
    epochs: int = 40,
    batch_size: int = 256,
    lr: float = 1.5e-3,
    jepa_w: float = 0.50,
    gap_w: float = 3.0,
    var_w: float = 0.05,
    delta_l1_w: float = 0.25,
    mc_rollouts: int = 16,
    seed: int = 42,
) -> tuple[DeltaJepaWorldModel, DeltaJepaWorldModel, dict]:
    """Train 1p (public) & 2p (joint-action) Delta-JEPA world models on turn differences `delta_z = z1 - z0`."""
    if "v0_logits" not in data:
        raise ValueError("Dataset is missing 'v0_logits'; re-collect without --load-dataset or pass --no-delta.")
    torch.manual_seed(seed)
    N = int(data["z0"].shape[0])
    d_lat = int(data["z0"].shape[-1])
    d_act = int(data["u_mine_a"].shape[-1])
    d_ctx = int(data["active_ctx"].shape[-1]) if "active_ctx" in data else 0

    perm = torch.randperm(N)
    n_val = min(max(1, N // 3), max(16, int(round(0.15 * N))))
    val_idx = perm[:n_val]
    tr_idx = perm[n_val:]

    base_val = _sibling_metrics(
        data["base_v1_a"][val_idx].numpy(),
        data["base_v1_b"][val_idx].numpy(),
        data["y_a"][val_idx].numpy(),
        data["y_b"][val_idx].numpy(),
        data["var_y"][val_idx].numpy(),
        mc_rollouts,
    )

    wm_2p = DeltaJepaWorldModel(d_lat, d_act, d_ctx=d_ctx, use_opp_act=True, proj_dim=d_lat).to(device)
    wm_2p_ema = copy.deepcopy(wm_2p).eval().requires_grad_(False)
    opt_2p = torch.optim.AdamW(wm_2p.parameters(), lr=lr, weight_decay=1e-3)
    sched_2p = torch.optim.lr_scheduler.CosineAnnealingLR(opt_2p, T_max=max(1, epochs), eta_min=lr * 0.05)

    wm_1p = DeltaJepaWorldModel(d_lat, d_act, d_ctx=d_ctx, use_opp_act=False, proj_dim=d_lat).to(device)
    wm_1p_ema = copy.deepcopy(wm_1p).eval().requires_grad_(False)
    opt_1p = torch.optim.AdamW(wm_1p.parameters(), lr=lr, weight_decay=1e-3)
    sched_1p = torch.optim.lr_scheduler.CosineAnnealingLR(opt_1p, T_max=max(1, epochs), eta_min=lr * 0.05)

    def _var_floor(p_raw: torch.Tensor) -> torch.Tensor:
        if p_raw.shape[0] < 4:
            return p_raw.new_zeros(())
        std = torch.sqrt(p_raw.float().var(dim=0, unbiased=False) + 1e-4)
        return F.relu(1.0 - std).mean()

    dev_d = {k: v.to(device) for k, v in data.items()}
    best_2p_sd = best_1p_sd = None
    best_2p_loss = best_1p_loss = float("inf")
    best_m2: dict[str, float] = {}
    best_m1: dict[str, float] = {}

    def _step_wm(
        wm: DeltaJepaWorldModel,
        wm_ema: DeltaJepaWorldModel,
        opt: torch.optim.Optimizer,
        b: torch.Tensor,
        use_opp: bool,
    ) -> None:
        z0 = dev_d["z0"][b]
        v0 = dev_d["v0_logits"][b]
        ctx = dev_d["active_ctx"][b] if d_ctx > 0 else None
        uma, umb = dev_d["u_mine_a"][b], dev_d["u_mine_b"][b]
        uo = dev_d["u_opp"][b] if use_opp else None
        da_true = dev_d["z1_a"][b] - z0
        db_true = dev_d["z1_b"][b] - z0
        aa, ab = dev_d["alive_a"][b].float(), dev_d["alive_b"][b].float()
        ya, yb = dev_d["y_a"][b], dev_d["y_b"][b]

        opt.zero_grad(set_to_none=True)
        da_hat, va, _ = wm.predict(z0, v0, uma, active_ctx=ctx, u_opp=uo)
        db_hat, vb, _ = wm.predict(z0, v0, umb, active_ctx=ctx, u_opp=uo)
        pa, pb = _wld_to_win(va), _wld_to_win(vb)

        with torch.no_grad():
            ta = wm_ema.projector(da_true).float()
            tb = wm_ema.projector(db_true).float()
        qa = wm.predictor(wm.projector(da_hat)).float()
        qb = wm.predictor(wm.projector(db_hat)).float()
        den = (aa.sum() + ab.sum()).clamp_min(1.0)
        dyn_cos = (
            ((1.0 - F.cosine_similarity(qa, ta, dim=-1, eps=1e-6)) * aa).sum()
            + ((1.0 - F.cosine_similarity(qb, tb, dim=-1, eps=1e-6)) * ab).sum()
        ) / den
        dyn_l1 = (
            (F.smooth_l1_loss(da_hat.float(), da_true.float(), reduction="none").mean(dim=-1) * aa).sum()
            + (F.smooth_l1_loss(db_hat.float(), db_true.float(), reduction="none").mean(dim=-1) * ab).sum()
        ) / den
        var_l = _var_floor(wm.projector(torch.cat([da_hat, db_hat], dim=0)))
        bce = 0.5 * (_bce_prob(pa, ya).mean() + _bce_prob(pb, yb).mean())
        gap = (((pa - pb) - (ya - yb)) ** 2).mean()
        loss = bce + gap_w * gap + jepa_w * (dyn_cos + delta_l1_w * dyn_l1 + var_w * var_l)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(wm.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            for pe, p in zip(wm_ema.parameters(), wm.parameters()):
                pe.mul_(0.98).add_(p, alpha=0.02)

    @torch.no_grad()
    def _eval_wm(wm: DeltaJepaWorldModel, wm_ema: DeltaJepaWorldModel, use_opp: bool) -> dict[str, float]:
        z0 = dev_d["z0"][val_idx]
        v0 = dev_d["v0_logits"][val_idx]
        ctx = dev_d["active_ctx"][val_idx] if d_ctx > 0 else None
        uma, umb = dev_d["u_mine_a"][val_idx], dev_d["u_mine_b"][val_idx]
        uo = dev_d["u_opp"][val_idx] if use_opp else None
        da_true = dev_d["z1_a"][val_idx] - z0
        db_true = dev_d["z1_b"][val_idx] - z0
        aa, ab = dev_d["alive_a"][val_idx].float(), dev_d["alive_b"][val_idx].float()
        ya_np, yb_np = data["y_a"][val_idx].numpy(), data["y_b"][val_idx].numpy()
        vy_np = data["var_y"][val_idx].numpy()

        da_hat, va, _ = wm.predict(z0, v0, uma, active_ctx=ctx, u_opp=uo)
        db_hat, vb, _ = wm.predict(z0, v0, umb, active_ctx=ctx, u_opp=uo)
        pa, pb = _wld_to_win(va).cpu().numpy(), _wld_to_win(vb).cpu().numpy()
        m = _sibling_metrics(pa, pb, ya_np, yb_np, vy_np, mc_rollouts)
        den = max(float((aa.sum() + ab.sum()).item()), 1.0)
        d_cos = float((
            (F.cosine_similarity(wm.predictor(wm.projector(da_hat)).float(), wm_ema.projector(da_true).float(), dim=-1, eps=1e-6) * aa).sum()
            + (F.cosine_similarity(wm.predictor(wm.projector(db_hat)).float(), wm_ema.projector(db_true).float(), dim=-1, eps=1e-6) * ab).sum()
        ).item() / den)
        d_raw_cos = float((
            (F.cosine_similarity(da_hat.float(), da_true.float(), dim=-1, eps=1e-6) * aa).sum()
            + (F.cosine_similarity(db_hat.float(), db_true.float(), dim=-1, eps=1e-6) * ab).sum()
        ).item() / den)
        m["lat_cos"] = d_cos
        m["raw_dcos"] = d_raw_cos
        return m

    for _ep in range(1, epochs + 1):
        wm_2p.train()
        wm_1p.train()
        order = tr_idx[torch.randperm(tr_idx.numel())]
        for s in range(0, order.numel(), batch_size):
            b = order[s:s + batch_size]
            if b.numel() < 8:
                continue
            _step_wm(wm_2p, wm_2p_ema, opt_2p, b, use_opp=True)
            _step_wm(wm_1p, wm_1p_ema, opt_1p, b, use_opp=False)
        sched_2p.step()
        sched_1p.step()

        wm_2p.eval()
        wm_1p.eval()
        m2 = _eval_wm(wm_2p, wm_2p_ema, use_opp=True)
        sc2 = m2["leaf_bce"] + gap_w * (m2["gap_mae"] ** 2)
        if sc2 < best_2p_loss:
            best_2p_loss = sc2
            best_2p_sd = copy.deepcopy(wm_2p.state_dict())
            best_m2 = m2

        m1 = _eval_wm(wm_1p, wm_1p_ema, use_opp=False)
        sc1 = m1["leaf_bce"] + gap_w * (m1["gap_mae"] ** 2)
        if sc1 < best_1p_loss:
            best_1p_loss = sc1
            best_1p_sd = copy.deepcopy(wm_1p.state_dict())
            best_m1 = m1

    if best_2p_sd is not None:
        wm_2p.load_state_dict(best_2p_sd)
    if best_1p_sd is not None:
        wm_1p.load_state_dict(best_1p_sd)

    report = {"baseline_real_leaf_V": base_val, "delta_jepa_1p_public": best_m1, "delta_jepa_2p_joint": best_m2}
    return wm_2p, wm_1p, report


def train_stochastic_jepa_world_models(
    data: dict[str, torch.Tensor],
    device: torch.device,
    *,
    epochs: int = 40,
    batch_size: int = 256,
    lr: float = 1.5e-3,
    jepa_w: float = 0.50,
    gap_w: float = 3.0,
    n_codes: int = 16,
    kl_c_w: float = 0.15,
    code_ent_w: float = 0.10,
    delta_l1_w: float = 0.25,
    realized_v_w: float = 0.50,
    nce_temp: float = 0.10,
    mc_rollouts: int = 16,
    seed: int = 42,
) -> tuple[StochasticAfterstateJepaWorldModel, StochasticAfterstateJepaWorldModel, dict]:
    """Train 1p & 2p Stochastic Afterstate + Chance-Code + Action-InfoNCE JEPA world models."""
    if "v0_logits" not in data:
        raise ValueError("Dataset is missing 'v0_logits'; re-collect without --load-dataset or pass --no-delta.")
    torch.manual_seed(seed)
    N = int(data["z0"].shape[0])
    d_lat = int(data["z0"].shape[-1])
    d_act = int(data["u_mine_a"].shape[-1])
    d_ctx = int(data["active_ctx"].shape[-1]) if "active_ctx" in data else 0
    log_kc = math.log(max(2, int(n_codes)))

    perm = torch.randperm(N)
    n_val = min(max(1, N // 3), max(16, int(round(0.15 * N))))
    val_idx = perm[:n_val]
    tr_idx = perm[n_val:]

    base_val = _sibling_metrics(
        data["base_v1_a"][val_idx].numpy(),
        data["base_v1_b"][val_idx].numpy(),
        data["y_a"][val_idx].numpy(),
        data["y_b"][val_idx].numpy(),
        data["var_y"][val_idx].numpy(),
        mc_rollouts,
    )

    wm_2p = StochasticAfterstateJepaWorldModel(
        d_lat, d_act, d_ctx=d_ctx, use_opp_act=True, priv_opp_in_post=True,
        n_codes=n_codes, proj_dim=d_lat,
    ).to(device)
    wm_2p_ema = copy.deepcopy(wm_2p).eval().requires_grad_(False)
    opt_2p = torch.optim.AdamW(wm_2p.parameters(), lr=lr, weight_decay=1e-3)
    sched_2p = torch.optim.lr_scheduler.CosineAnnealingLR(opt_2p, T_max=max(1, epochs), eta_min=lr * 0.05)

    wm_1p = StochasticAfterstateJepaWorldModel(
        d_lat, d_act, d_ctx=d_ctx, use_opp_act=False, priv_opp_in_post=True,
        n_codes=n_codes, proj_dim=d_lat,
    ).to(device)
    wm_1p_ema = copy.deepcopy(wm_1p).eval().requires_grad_(False)
    opt_1p = torch.optim.AdamW(wm_1p.parameters(), lr=lr, weight_decay=1e-3)
    sched_1p = torch.optim.lr_scheduler.CosineAnnealingLR(opt_1p, T_max=max(1, epochs), eta_min=lr * 0.05)

    dev_d = {k: v.to(device) for k, v in data.items()}
    best_2p_sd = best_1p_sd = None
    best_2p_loss = best_1p_loss = float("inf")
    best_m2: dict[str, float] = {}
    best_m1: dict[str, float] = {}

    def _step_wm(
        wm: StochasticAfterstateJepaWorldModel,
        wm_ema: StochasticAfterstateJepaWorldModel,
        opt: torch.optim.Optimizer,
        b: torch.Tensor,
    ) -> None:
        z0 = dev_d["z0"][b]
        v0 = dev_d["v0_logits"][b]
        ctx = dev_d["active_ctx"][b] if d_ctx > 0 else None
        uma, umb, uo = dev_d["u_mine_a"][b], dev_d["u_mine_b"][b], dev_d["u_opp"][b]
        da_true = dev_d["z1_a"][b] - z0
        db_true = dev_d["z1_b"][b] - z0
        ya, yb = dev_d["y_a"][b], dev_d["y_b"][b]
        bv_a, bv_b = dev_d["base_v1_a"][b], dev_d["base_v1_b"][b]

        opt.zero_grad(set_to_none=True)
        oa = wm.forward_train(z0, v0, uma, da_true, active_ctx=ctx, u_opp=uo)
        ob = wm.forward_train(z0, v0, umb, db_true, active_ctx=ctx, u_opp=uo)

        # 1. Contrastive InfoNCE over BOTH siblings (sibling b is a hard same-root negative for sibling a!)
        d_hat_2b = torch.cat([oa["delta_hat"], ob["delta_hat"]], dim=0)
        d_true_2b = torch.cat([da_true, db_true], dim=0)
        with torch.no_grad():
            k_n = F.normalize(wm_ema.projector(d_true_2b).float(), dim=-1, eps=1e-6)
        q_n = F.normalize(wm.predictor(wm.projector(d_hat_2b)).float(), dim=-1, eps=1e-6)
        M = int(q_n.shape[0])
        sim = torch.matmul(q_n, k_n.T) / max(float(nce_temp), 1e-3)
        lbl = torch.arange(M, device=device)
        nce_l = F.cross_entropy(sim, lbl) / math.log(max(2, M))
        l1_l = F.smooth_l1_loss(d_hat_2b.float(), d_true_2b.float())

        # 2. DreamerV3 balanced KL(q || p) + batch-marginal codebook entropy floor
        post_2b = torch.cat([oa["post_logits"], ob["post_logits"]], dim=0)
        prior_2b = torch.cat([oa["prior_logits"], ob["prior_logits"]], dim=0)
        q_lp = F.log_softmax(post_2b, dim=-1)
        q_p = q_lp.exp()
        p_lp = F.log_softmax(prior_2b, dim=-1)
        kl_dyn = (q_p.detach() * (q_lp.detach() - p_lp)).sum(dim=-1).mean()
        kl_rep = (q_p * (q_lp - p_lp.detach())).sum(dim=-1).mean()
        kl_c = 0.8 * kl_dyn + 0.2 * kl_rep
        q_marg = q_p.mean(dim=0)
        h_marg = -(q_marg * torch.log(q_marg.clamp_min(1e-8))).sum()
        ent_pen = (log_kc - h_marg).clamp_min(0.0)

        # 3. Ground posterior chance codes in realized leaf value + train prior-marginalized value & sibling gap
        bce_real = 0.5 * (_bce_prob(oa["win_post"], bv_a).mean() + _bce_prob(ob["win_post"], bv_b).mean())
        pa, pb = oa["win_exp"], ob["win_exp"]
        bce_exp = 0.5 * (_bce_prob(pa, ya).mean() + _bce_prob(pb, yb).mean())
        gap = (((pa - pb) - (ya - yb)) ** 2).mean()

        loss = (
            bce_exp
            + gap_w * gap
            + realized_v_w * bce_real
            + jepa_w * (nce_l + delta_l1_w * l1_l + kl_c_w * kl_c + code_ent_w * ent_pen)
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(wm.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            for pe, p in zip(wm_ema.parameters(), wm.parameters()):
                pe.mul_(0.98).add_(p, alpha=0.02)

    @torch.no_grad()
    def _eval_wm(wm: StochasticAfterstateJepaWorldModel, wm_ema: StochasticAfterstateJepaWorldModel) -> dict[str, float]:
        z0 = dev_d["z0"][val_idx]
        v0 = dev_d["v0_logits"][val_idx]
        ctx = dev_d["active_ctx"][val_idx] if d_ctx > 0 else None
        uma, umb, uo = dev_d["u_mine_a"][val_idx], dev_d["u_mine_b"][val_idx], dev_d["u_opp"][val_idx]
        da_true = dev_d["z1_a"][val_idx] - z0
        db_true = dev_d["z1_b"][val_idx] - z0
        ya_np, yb_np = data["y_a"][val_idx].numpy(), data["y_b"][val_idx].numpy()
        vy_np = data["var_y"][val_idx].numpy()

        oa = wm.forward_train(z0, v0, uma, da_true, active_ctx=ctx, u_opp=uo)
        ob = wm.forward_train(z0, v0, umb, db_true, active_ctx=ctx, u_opp=uo)
        pa, pb = oa["win_exp"].cpu().numpy(), ob["win_exp"].cpu().numpy()
        m = _sibling_metrics(pa, pb, ya_np, yb_np, vy_np, mc_rollouts)

        d_hat_2b = torch.cat([oa["delta_hat"], ob["delta_hat"]], dim=0)
        d_true_2b = torch.cat([da_true, db_true], dim=0)
        q_n = F.normalize(wm.predictor(wm.projector(d_hat_2b)).float(), dim=-1, eps=1e-6)
        k_n = F.normalize(wm_ema.projector(d_true_2b).float(), dim=-1, eps=1e-6)
        M = int(q_n.shape[0])
        sim = torch.matmul(q_n, k_n.T)
        lbl = torch.arange(M, device=device)
        m["nce_acc"] = float((sim.argmax(dim=-1) == lbl).float().mean().item())
        m["raw_dcos"] = float(F.cosine_similarity(d_hat_2b.float(), d_true_2b.float(), dim=-1, eps=1e-6).mean().item())
        q_p = torch.softmax(torch.cat([oa["post_logits"], ob["post_logits"]], dim=0), dim=-1)
        q_marg = q_p.mean(dim=0)
        m["ppl"] = float(torch.exp(-(q_marg * torch.log(q_marg.clamp_min(1e-8))).sum()).item())
        return m

    for _ep in range(1, epochs + 1):
        wm_2p.train()
        wm_1p.train()
        order = tr_idx[torch.randperm(tr_idx.numel())]
        for s in range(0, order.numel(), batch_size):
            b = order[s:s + batch_size]
            if b.numel() < 8:
                continue
            _step_wm(wm_2p, wm_2p_ema, opt_2p, b)
            _step_wm(wm_1p, wm_1p_ema, opt_1p, b)
        sched_2p.step()
        sched_1p.step()

        wm_2p.eval()
        wm_1p.eval()
        m2 = _eval_wm(wm_2p, wm_2p_ema)
        sc2 = m2["leaf_bce"] + gap_w * (m2["gap_mae"] ** 2)
        if sc2 < best_2p_loss:
            best_2p_loss = sc2
            best_2p_sd = copy.deepcopy(wm_2p.state_dict())
            best_m2 = m2

        m1 = _eval_wm(wm_1p, wm_1p_ema)
        sc1 = m1["leaf_bce"] + gap_w * (m1["gap_mae"] ** 2)
        if sc1 < best_1p_loss:
            best_1p_loss = sc1
            best_1p_sd = copy.deepcopy(wm_1p.state_dict())
            best_m1 = m1

    if best_2p_sd is not None:
        wm_2p.load_state_dict(best_2p_sd)
    if best_1p_sd is not None:
        wm_1p.load_state_dict(best_1p_sd)

    report = {"baseline_real_leaf_V": base_val, "stoch_jepa_1p_public": best_m1, "stoch_jepa_2p_joint": best_m2}
    return wm_2p, wm_1p, report


@torch.no_grad()
def eval_jepa_1p_arena(
    backbone: nn.Module,
    jepa_1p: ActionJepaHead | DeltaJepaWorldModel | StochasticAfterstateJepaWorldModel,
    vhead_1p: nn.Linear | None,
    opp_model: nn.Module,
    device: torch.device,
    *,
    games: int = 1000,
    beta_prior: float = 0.05,
    teams: tuple[str, ...],
    shares: tuple[float, ...],
    tables: str,
    threads: int,
    seed: int = 77777,
) -> dict[str, dict]:
    """Paired head-to-head arena: Plain T=0 backbone vs strictly-public 0.05ms JEPA-1ply lookahead."""
    amp = device.type == "cuda"
    is_delta = isinstance(jepa_1p, (DeltaJepaWorldModel, StochasticAfterstateJepaWorldModel))
    backbone.eval()
    jepa_1p.eval()
    if vhead_1p is not None:
        vhead_1p.eval()
    opp_model.eval()
    opp_w = obt._ModelEvalWrapper(opp_model, device)

    results = {}
    for mode in ("plain_T0", "jepa_1p_lookahead"):
        half = max(2, games // 2)
        wins = losses = ties = 0
        t0 = time.perf_counter()
        for side in (0, 1):
            env = pkrl.Env(
                half,
                min(threads, 32),
                seed,
                tables,
                list(teams),
                shares=list(shares),
                max_turns=300,
            )
            env.set_skip_events(True)
            try:
                obs = env.reset()
                done = torch.zeros(half, dtype=torch.bool)
                outcomes = torch.zeros(half, dtype=torch.int8)
                for _ in range(305):
                    if bool(done.all()):
                        break
                    valid = obs["valid"].bool()
                    act = torch.zeros(2 * half, dtype=torch.uint8)
                    row_s = torch.arange(2 * half) & 1
                    g_ids = torch.arange(2 * half) >> 1

                    # Candidate side
                    m_c = valid & (~done[g_ids]) & (row_s == side)
                    ic = torch.nonzero(m_c, as_tuple=False).squeeze(1)
                    if ic.numel() > 0:
                        ids_c = obs["ids"][ic].to(device)
                        fl_c = obs["floats"][ic].to(device)
                        leg_c = obs["legal"][ic].to(device)
                        if is_delta:
                            z_c, u_all, pol_lg, v0_lg, ctx_c = encode_root_latents(
                                backbone, ids_c, fl_c, leg_c, amp=amp, return_ctx=True,
                            )
                        else:
                            z_c, u_all, pol_lg, v0_lg = encode_root_latents(
                                backbone, ids_c, fl_c, leg_c, amp=amp,
                            )
                            ctx_c = None
                        lb = leg_c > 0
                        if mode == "plain_T0":
                            scores = pol_lg.masked_fill(~lb, -1e9)
                        else:
                            if is_delta:
                                q_jepa, _ = jepa_1p.predict_all_1p(z_c, v0_lg, u_all, active_ctx=ctx_c)
                            else:
                                z_next_all = jepa_1p.predict_all_actions(z_c, u_all)       # [B, 9, d]
                                q_jepa = _wld_to_win(vhead_1p(z_next_all))                 # [B, 9]
                            lp_prior = torch.log_softmax(pol_lg.masked_fill(~lb, -1e4), dim=-1)
                            scores = (q_jepa + beta_prior * lp_prior).masked_fill(~lb, -1e9)
                        act[ic] = scores.argmax(dim=-1).to(torch.uint8).cpu()

                    # Opponent side (T=0)
                    m_o = valid & (~done[g_ids]) & (row_s == (1 - side))
                    io = torch.nonzero(m_o, as_tuple=False).squeeze(1)
                    if io.numel() > 0:
                        lg_o, _ = opp_w.policy(obs["ids"][io], obs["floats"][io], obs["legal"][io])
                        leg_o = obs["legal"][io].numpy().astype(bool)
                        a_o = np.where(leg_o, lg_o, -1e9).argmax(axis=-1).astype(np.uint8)
                        act[io] = torch.from_numpy(a_o)

                    obs = env.step(act)
                    just_done = obs["ended"].bool() & (~done)
                    if bool(just_done.any()):
                        o_val = obs["outcome"][just_done]
                        outcomes[just_done] = o_val if side == 0 else -o_val
                        done |= just_done
                wins += int((outcomes == 1).sum().item())
                losses += int((outcomes == -1).sum().item())
                ties += int((outcomes == 0).sum().item())
            finally:
                env.close()
        tot = wins + losses + ties
        wr = (wins + 0.5 * ties) / max(tot, 1)
        se = math.sqrt(max(wr * (1.0 - wr), 1e-6) / max(tot, 1))
        results[mode] = {
            "games": tot, "wins": wins, "losses": losses, "ties": ties,
            "score": wr, "se": se, "seconds": time.perf_counter() - t0,
        }
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="Train & evaluate Phase-2 Counterfactual JEPA World Model on small models")
    ap.add_argument("--ckpt", required=True, help="Trained OakNano/OakPerceiver/OakRby5 checkpoint")
    ap.add_argument("--opp", default="/root/work/v11/rl/swa.pt", help="Opponent checkpoint for rollout collection & arena")
    ap.add_argument("--out", required=True, help="Output path for trained JEPA world model checkpoint (.pt)")
    ap.add_argument("--pairs", type=int, default=4000, help="Number of matched-world counterfactual sibling pairs")
    ap.add_argument("--mc-rollouts", type=int, default=16, help="CRN MC full-game continuations per leaf")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--jepa-w", type=float, default=0.50)
    ap.add_argument("--gap-w", type=float, default=3.0)
    ap.add_argument("--eval-games", type=int, default=1000, help="Paired arena games (0 to skip)")
    ap.add_argument("--beta-prior", type=float, default=0.05, help="Prior regularization beta for JEPA-1ply lookahead")
    ap.add_argument("--delta", action="store_true", default=True, help="Train Delta-JEPA on turn differences (default: True)")
    ap.add_argument("--no-delta", action="store_false", dest="delta", help="Train Standard JEPA on next-state latents")
    ap.add_argument("--stochastic", action="store_true", default=False, help="Train Stochastic Afterstate + Chance-Code + InfoNCE JEPA")
    ap.add_argument("--n-codes", type=int, default=16, help="Number of discrete chance codes for --stochastic")
    ap.add_argument("--save-dataset", default="", help="Optional path to save collected CRN counterfactual dataset (.pt)")
    ap.add_argument("--load-dataset", default="", help="Optional path to load cached CRN counterfactual dataset (.pt)")
    ap.add_argument("--tables", default="selfplay/data/tables")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--seed", type=int, default=202604)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    threads = args.threads if args.threads > 0 else max(1, available_cpus() // 2)
    teams = (
        "selfplay/teams/superpool/gen1ou",
        "selfplay/data/teams/hl_05_26/gen1ou",
        "selfplay/teams/strong_teams2/gen1ou",
    )
    shares = (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)

    print(f"Loading backbone {args.ckpt} and opponent {args.opp} on {device}...", flush=True)
    backbone = ev.load_selfplay(args.ckpt, device).eval().requires_grad_(False)
    opp_path = args.opp if Path(args.opp).is_file() else args.ckpt
    opp_model = ev.load_selfplay(opp_path, device).eval().requires_grad_(False)

    if args.load_dataset and Path(args.load_dataset).is_file():
        print(f"Loading cached counterfactual dataset from {args.load_dataset}...", flush=True)
        data = torch.load(args.load_dataset, map_location="cpu", weights_only=True)
        if args.pairs > 0 and data["z0"].shape[0] > args.pairs:
            data = {k: v[:args.pairs] for k, v in data.items()}
    else:
        data = collect_counterfactual_jepa_dataset(
            backbone, opp_model, device,
            pairs=args.pairs, mc_rollouts=args.mc_rollouts,
            teams=teams, shares=shares, tables=args.tables, threads=threads, seed=args.seed,
        )
        if args.save_dataset:
            ds_p = Path(args.save_dataset)
            ds_p.parent.mkdir(parents=True, exist_ok=True)
            torch.save(data, ds_p)
            print(f"Saved counterfactual dataset ({data['z0'].shape[0]} pairs) -> {ds_p}", flush=True)

    if args.stochastic:
        wm_2p, jepa_1p, report = train_stochastic_jepa_world_models(
            data, device,
            epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
            jepa_w=args.jepa_w, gap_w=args.gap_w, n_codes=args.n_codes,
            mc_rollouts=args.mc_rollouts, seed=args.seed,
        )
        vhead_1p = None
        mode_lbl = f"STOCHASTIC AFTERSTATE JEPA (K_c={args.n_codes}, InfoNCE)"
        print("\n" + "=" * 116)
        print(f"HELD-OUT COUNTERFACTUAL SIBLING-GAP & LATENT WORLD MODEL REPORT [{mode_lbl}]")
        print("=" * 116)
        print(f"{'Model':24s} | {'Leaf BCE':>8s} | {'NC-MSE':>8s} | {'Gap MAE':>8s} | {'r(dV,dY)':>8s} | {'SignAcc':>8s} | {'NCE@1':>7s} | {'PPL':>5s} | {'RawDCos':>7s}")
        print("-" * 116)
        for name, m in report.items():
            nce_s = f"{100.0*m['nce_acc']:6.1f}%" if "nce_acc" in m else "   —   "
            ppl_s = f"{m['ppl']:5.1f}" if "ppl" in m else "  —  "
            raw_s = f"{m['raw_dcos']:.4f}" if "raw_dcos" in m else "   —   "
            print(
                f"{name:24s} | {m['leaf_bce']:8.4f} | {m['nc_mse']:8.5f} | {m['gap_mae']:8.4f} | "
                f"{m['gap_corr']:+8.3f} | {100.0*m['sign_acc']:7.1f}% | {nce_s:>7s} | {ppl_s:>5s} | {raw_s:>7s}"
            )
        print("=" * 116)
    elif args.delta:
        wm_2p, jepa_1p, report = train_delta_jepa_world_models(
            data, device,
            epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
            jepa_w=args.jepa_w, gap_w=args.gap_w, mc_rollouts=args.mc_rollouts, seed=args.seed,
        )
        vhead_1p = None
        cos_hdr = "DeltaCos"
        print("\n" + "=" * 106)
        print("HELD-OUT COUNTERFACTUAL SIBLING-GAP & LATENT WORLD MODEL REPORT [DELTA-JEPA (TURN DIFFERENCE)]")
        print("=" * 106)
        print(f"{'Model':24s} | {'Leaf BCE':>8s} | {'NC-MSE':>8s} | {'Gap MAE':>8s} | {'r(dV,dY)':>8s} | {'SignAcc':>8s} | {cos_hdr:>8s} | {'RawDCos':>7s}")
        print("-" * 106)
        for name, m in report.items():
            cos_s = f"{m['lat_cos']:.4f}" if "lat_cos" in m else "   —    "
            raw_s = f"{m['raw_dcos']:.4f}" if "raw_dcos" in m else "   —   "
            print(
                f"{name:24s} | {m['leaf_bce']:8.4f} | {m['nc_mse']:8.5f} | {m['gap_mae']:8.4f} | "
                f"{m['gap_corr']:+8.3f} | {100.0*m['sign_acc']:7.1f}% | {cos_s:>8s} | {raw_s:>7s}"
            )
        print("=" * 106)
    else:
        wm_2p, jepa_1p, vhead_1p, report = train_jepa_world_models(
            data, backbone, device,
            epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
            jepa_w=args.jepa_w, gap_w=args.gap_w, mc_rollouts=args.mc_rollouts, seed=args.seed,
        )
        cos_hdr = "LatCos"
        print("\n" + "=" * 106)
        print("HELD-OUT COUNTERFACTUAL SIBLING-GAP & LATENT WORLD MODEL REPORT [STANDARD JEPA (NEXT STATE)]")
        print("=" * 106)
        print(f"{'Model':24s} | {'Leaf BCE':>8s} | {'NC-MSE':>8s} | {'Gap MAE':>8s} | {'r(dV,dY)':>8s} | {'SignAcc':>8s} | {cos_hdr:>8s} | {'RawDCos':>7s}")
        print("-" * 106)
        for name, m in report.items():
            cos_s = f"{m['lat_cos']:.4f}" if "lat_cos" in m else "   —    "
            raw_s = f"{m['raw_dcos']:.4f}" if "raw_dcos" in m else "   —   "
            print(
                f"{name:24s} | {m['leaf_bce']:8.4f} | {m['nc_mse']:8.5f} | {m['gap_mae']:8.4f} | "
                f"{m['gap_corr']:+8.3f} | {100.0*m['sign_acc']:7.1f}% | {cos_s:>8s} | {raw_s:>7s}"
            )
        print("=" * 106)

    arena = {}
    if args.eval_games > 0:
        print(f"\nRunning paired {args.eval_games}-game strictly-public arena vs {Path(opp_path).name}...", flush=True)
        arena = eval_jepa_1p_arena(
            backbone, jepa_1p, vhead_1p, opp_model, device,
            games=args.eval_games, beta_prior=args.beta_prior,
            teams=teams, shares=shares, tables=args.tables, threads=threads, seed=args.seed + 99,
        )
        for mname, r in arena.items():
            print(
                f"  {mname:20s}: {100*r['score']:.1f}% ± {100*r['se']:.1f}% "
                f"({r['wins']}-{r['losses']}-{r['ties']} of {r['games']}, {r['seconds']:.1f}s)"
            )

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "backbone_ckpt": str(args.ckpt),
        "stochastic": bool(args.stochastic),
        "n_codes": int(args.n_codes) if args.stochastic else 0,
        "delta": bool(args.delta),
        "d_latent": int(wm_2p.d_latent),
        "d_act": int(wm_2p.d_act),
        "d_ctx": int(getattr(wm_2p, "d_ctx", 0)),
        "wm_2p": wm_2p.state_dict(),
        "jepa_1p": jepa_1p.state_dict(),
        "report": report,
        "arena": arena,
    }
    if vhead_1p is not None:
        payload["vhead_1p"] = vhead_1p.state_dict()
    torch.save(payload, out_p)
    print(f"Saved JEPA world models -> {out_p}")


if __name__ == "__main__":
    main()
