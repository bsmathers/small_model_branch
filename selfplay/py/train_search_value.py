"""MarkBrub-inspired Search Value-Head Trainer (Unfiltered MC + Matched-World Sibling-Gap Loss).

Implements every search-relevant value-head improvement from MarkBrub's 31-variant study:
  1. Removes `abs`-advantage filtering bias AND `TD(0.60)` bootstrapping horizon distortion by training
     on unfiltered representative trajectories + real search-leaf states labeled with true full-game MC
     continuations (`K_mc` independent rollouts per leaf).
  2. Directly optimizes **Matched-World Sibling Action-Value Gaps** (`V(s_a) - V(s_b)` under identical
     hidden teams & CRN dice!) so capacity focuses on move-discriminating features rather than team-level
     constants that cancel out at the root:
       L = BCE(V_a, Y_a) + BCE(V_b, Y_b) + gap_w * ((V_a - V_b) - (Y_a - Y_b))^2
  3. Validates on held-out decisions (split STRICTLY by game/decision, never by leaf!) using:
       - MarkBrub's noise-corrected squared error: (p - mean(Y))^2 - var(Y) / K_mc
       - Matched-World Sibling-Gap MAE, correlation r(dV, dY), and Top-2 Sibling Sign Accuracy
       - Local Platt slope `a` near 50% so search `beta` can be scale-matched fairly (MarkBrub §3B!)
  4. Leaves the choice of **fine-tuning the existing value head** vs **training a new search value head
     from scratch** cleanly configurable via `--head-mode {finetune, new_head}`:
       - `--head-mode finetune` : fine-tunes existing `model.value_head` (optional `--unfreeze-last-block`),
         writing a standard drop-in checkpoint (`out.pt`).
       - `--head-mode new_head` : trains a brand-new `search_value_head` (`linear` or `residual_mlp`) on the
         frozen trunk, preserving the original `value_head` untouched and saving under `"search_value_head"`
         (usable in `eval_oak_search.py --use-search-val-head`).

Supports BOTH stateless (`OakNano-1M`, `OakPerceiver-1M`, `v13p`, `v11`) and recurrent (`v4 hist_gru_d=128`) models!

Usage (on Vast):
    # Option A: fine-tune existing value_head on OakNano-1M
    python selfplay/py/train_search_value.py \
        --ckpt /root/work/oak_nano_1m/rl/ema_150.pt \
        --out /root/work/oak_nano_1m/rl/ema_150_sv_ft.pt \
        --head-mode finetune --pairs 6000 --mc-rollouts 16

    # Option B: train a brand-new residual_mlp search value head from scratch on v4
    python selfplay/py/train_search_value.py \
        --ckpt /root/work/v13_oak_v4_midgame/rl/ema_2600.pt \
        --out /root/work/v13_oak_v4_midgame/rl/ema_2600_sv_new.pt \
        --head-mode new_head --new-head-arch residual_mlp --pairs 6000 --mc-rollouts 16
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


class SearchValueHead(nn.Module):
    """Dedicated search value head (`linear` or `residual_mlp`) over final `[CLS]` representation."""

    def __init__(self, in_dim: int, arch: str = "linear", hidden_mult: float = 0.5):
        super().__init__()
        self.in_dim = int(in_dim)
        self.arch = str(arch)
        if self.arch == "linear":
            self.net = nn.Linear(self.in_dim, 3)
            nn.init.normal_(self.net.weight, std=0.01)
            nn.init.zeros_(self.net.bias)
        elif self.arch == "residual_mlp":
            h = max(32, int(round(self.in_dim * hidden_mult)))
            self.fc1 = nn.Linear(self.in_dim, h)
            self.fc2 = nn.Linear(h, 3)
            self.skip = nn.Linear(self.in_dim, 3)
            nn.init.normal_(self.skip.weight, std=0.01)
            nn.init.zeros_(self.skip.bias)
            nn.init.zeros_(self.fc2.weight)
            nn.init.zeros_(self.fc2.bias)
        else:
            raise ValueError(f"Unknown search value head arch: {arch!r}")

    def forward(self, cls: torch.Tensor) -> torch.Tensor:
        if self.arch == "linear":
            return self.net(cls)
        return self.skip(cls) + self.fc2(F.silu(self.fc1(cls)))


def attach_search_value_head(model: nn.Module, ckpt: dict) -> bool:
    """If `ckpt` contains a trained `search_value_head`, swap it onto `model.value_head` in-place.

    Returns True if swapped, False otherwise. Zero overhead under torch.compile!
    """
    sv_sd = ckpt.get("search_value_head")
    sv_cfg = ckpt.get("search_value_head_cfg")
    if sv_sd is None or sv_cfg is None:
        return False
    dev = next(model.parameters()).device
    head = SearchValueHead(
        in_dim=int(sv_cfg["in_dim"]),
        arch=str(sv_cfg.get("arch", "linear")),
        hidden_mult=float(sv_cfg.get("hidden_mult", 0.5)),
    ).to(dev)
    head.load_state_dict(sv_sd)
    model.value_head = head.eval()
    return True


def _extract_cls_features(
    model: nn.Module,
    ids: torch.Tensor,
    floats: torch.Tensor,
    legal: torch.Tensor,
    device: torch.device,
    *,
    h_in: torch.Tensor | None = None,
    batch_size: int = 4096,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run frozen trunk once to cache `(cls_feat [N, d], orig_val_logits [N, 3])` on CPU float32."""
    N = int(ids.shape[0])
    amp = device.type == "cuda"
    hist_d = int(getattr(model.cfg, "hist_gru_d", 0))
    is_oak = getattr(model.cfg, "arch", "") in ("oak_rby5", "oak_nano", "oak_perceiver")

    captured: list[torch.Tensor] = []

    def _hook(_mod, inp, _out):
        captured.append(inp[0].detach().float().cpu())

    handle = model.value_head.register_forward_hook(_hook)
    logits_list: list[torch.Tensor] = []
    try:
        model.eval()
        with torch.no_grad():
            for s in range(0, N, batch_size):
                e = min(N, s + batch_size)
                i_d = ids[s:e].to(device, non_blocking=True)
                f_d = floats[s:e].to(device, non_blocking=True)
                l_d = legal[s:e].to(device, non_blocking=True).clone()
                no_l = l_d.sum(dim=-1) == 0
                l_d[:, 0] = torch.where(no_l, torch.ones_like(l_d[:, 0]), l_d[:, 0])
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                    fd = f_d.bfloat16() if amp else f_d.float()
                    if hist_d > 0 and h_in is not None:
                        hi = h_in[s:e].to(device, non_blocking=True)
                        _, vl = model(i_d, fd, l_d, h_in=hi, seq_len=1)
                    elif is_oak:
                        vl = model(i_d, fd, l_d, value_only=True)
                    else:
                        _, vl = model(i_d, fd, l_d)
                logits_list.append(vl.float().cpu())
    finally:
        handle.remove()

    return torch.cat(captured, dim=0), torch.cat(logits_list, dim=0)


def collect_sibling_mc_dataset(
    model: nn.Module,
    *,
    n_pairs: int,
    mc_rollouts: int,
    leaf_depth: int,
    tables: str,
    team_dirs: tuple[str, ...],
    shares: tuple[float, ...],
    threads: int,
    seed: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Collect `n_pairs` matched-world sibling pairs `(s_a, s_b)` + `K_mc` full-game MC continuation labels!

    Each pair comes from a distinct real game decision (representative across Early/Mid/Late — ZERO `abs` filter!).
    Both sibling moves `(a, b)` are stepped from the EXACT SAME hidden state & matched CRN dice to `leaf_depth`,
    and each alive leaf receives `mc_rollouts` independent full-game MC continuations to get `(y_mean, y_var)`.
    """
    t0 = time.perf_counter()
    cand_w = obt._ModelEvalWrapper(model, device, batch_size=8192)
    rng = np.random.default_rng(seed)

    # Collect in clean batches of `batch_p` decisions to bound RAM cleanly
    batch_p = min(max(32, n_pairs), 256)
    all_ids_a, all_flt_a, all_leg_a = [], [], []
    all_ids_b, all_flt_b, all_leg_b = [], [], []
    all_ha, all_hb = [], []
    all_ya, all_yb, all_va, all_vb = [], [], [], []
    all_turns, all_game_uid = [], []

    collected = 0
    round_idx = 0
    while collected < n_pairs:
        need_p = min(batch_p, n_pairs - collected)
        pool_g = max(64, need_p)
        env = pkrl.Env(pool_g, min(threads, 32), seed + 1009 * (round_idx + 1), tables, team_dirs, shares=shares, max_turns=250)
        env.set_skip_events(True)
        env.snap_reserve(need_p + 4)

        saved_sides: list[int] = []
        saved_turns: list[int] = []
        saved_h: list[torch.Tensor] = []
        h_live = torch.zeros((2 * pool_g, cand_w.hist_d), dtype=torch.float32) if cand_w.hist_d > 0 else None
        per_game = np.zeros(pool_g, dtype=np.int32)

        try:
            obs = env.reset()
            done = torch.zeros(pool_g, dtype=torch.bool)
            for turn in range(160):
                if len(saved_sides) >= need_p or bool(done.all()):
                    break
                valid = obs["valid"].bool()
                forced = obs["forced"].bool()
                first = obs["first"].bool()
                active_r = valid & (~done.repeat_interleave(2))
                idx = torch.nonzero(active_r, as_tuple=False).squeeze(1)
                act = torch.zeros(2 * pool_g, dtype=torch.uint8)
                if idx.numel() > 0:
                    hi = None
                    if h_live is not None:
                        hi = torch.where(first[idx][:, None], torch.zeros_like(h_live[idx]), h_live[idx])
                    lg, hn = cand_w.policy(obs["ids"][idx], obs["floats"][idx], obs["legal"][idx], h_in=hi)
                    if h_live is not None and hn is not None:
                        h_live[idx] = hn
                    leg = obs["legal"][idx].numpy().astype(bool)
                    pi = osrch._softmax_np(lg, leg)

                    # Representative uniform sampling across turns >= 2 (ZERO abs-advantage filtering!)
                    if len(saved_sides) < need_p and turn >= 2 and (turn % 4 == (round_idx % 4)):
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
                            saved_turns.append(turn)
                            if h_live is not None:
                                saved_h.append(h_live[r_id].clone())
                            per_game[g_id] += 1

                    act[idx] = torch.from_numpy(obt._sample_from_logits_np(lg, leg, rng, temp=1.0))

                obs = env.step(act)
                done |= obs["ended"].bool()

            P = len(saved_sides)
            if P == 0:
                round_idx += 1
                continue

            # Restore P snapshots -> create true roots -> pick sibling pairs (a, b) with 70% top-2 / 30% off-policy!
            snap_t = torch.arange(P, dtype=torch.int32)
            obs_s = env.snap_restore(snap_t, snap_t, osrch._nonzero_seeds((P,), rng))
            sides_p = np.asarray(saved_sides, dtype=np.int64)
            s_rows = torch.from_numpy(2 * np.arange(P, dtype=np.int64) + sides_p)
            h_p = torch.stack(saved_h, dim=0) if saved_h else None

            lg_p, _ = cand_w.policy(obs_s["ids"][s_rows], obs_s["floats"][s_rows], obs_s["legal"][s_rows], h_in=h_p)
            leg_p = obs_s["legal"][s_rows].numpy().astype(bool)
            pi_p = osrch._softmax_np(lg_p, leg_p)

            sib_a = np.zeros(P, dtype=np.uint8)
            sib_b = np.zeros(P, dtype=np.uint8)
            for k in range(P):
                ord_m = np.argsort(np.where(leg_p[k], pi_p[k], -1.0))[::-1]
                leg_m = [int(x) for x in ord_m if leg_p[k, x]]
                sib_a[k] = leg_m[0]
                if len(leg_m) >= 3 and rng.random() < 0.30:
                    # Include 30% off-policy challengers (search-discovered unusual lines!)
                    sib_b[k] = leg_m[int(rng.integers(1, len(leg_m)))]
                else:
                    sib_b[k] = leg_m[min(1, len(leg_m) - 1)]

            # Reserve roots (P) + sibling leaves (2P) + rollout slots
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
            foe_r = torch.from_numpy(2 * np.arange(P, dtype=np.int64) + (1 - sides_p))
            foe_leg = root_obs["legal"][foe_r].numpy().astype(bool)
            no_f = (~root_obs["valid"][foe_r].numpy().astype(bool)) | (foe_leg.sum(-1) == 0)
            foe_leg[no_f] = False; foe_leg[no_f, 0] = True
            lg_f, _ = cand_w.policy(root_obs["ids"][foe_r], root_obs["floats"][foe_r], root_obs["legal"][foe_r])
            a_foe = obt._sample_from_logits_np(lg_f, foe_leg, rng, temp=1.0)

            # Step BOTH siblings (a, b) with MATCHED opponent reply `a_foe` & MATCHED CRN dice seed!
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
            # Clone out of env's reusable tree scratch buffers so leaf_depth > 1 never aliases!
            obs_l = {k: obs_l_raw[k].clone() for k in ("ids", "floats", "legal", "valid", "ended")}
            h_leaf = torch.cat([h_p, h_p], dim=0) if h_p is not None else None

            # Optional additional steps up to `leaf_depth` (e.g. D=1 -> already at leaf; D=2..4 -> step further)
            ended_l = obs_l["ended"].numpy().astype(bool)
            for _d in range(1, max(1, int(leaf_depth))):
                al_l = np.flatnonzero(~ended_l)
                if len(al_l) == 0:
                    break
                my_r = torch.from_numpy(2 * al_l + sides_2p[al_l])
                op_r = torch.from_numpy(2 * al_l + (1 - sides_2p[al_l]))
                hm_in = h_leaf[al_l] if h_leaf is not None else None
                lg_m, hm_new = cand_w.policy(obs_l["ids"][my_r], obs_l["floats"][my_r], obs_l["legal"][my_r], h_in=hm_in)
                if h_leaf is not None and hm_new is not None:
                    h_leaf[al_l] = hm_new
                lg_o, _ = cand_w.policy(obs_l["ids"][op_r], obs_l["floats"][op_r], obs_l["legal"][op_r])
                am = obt._sample_from_logits_np(lg_m, obs_l["legal"][my_r].numpy().astype(bool), rng, temp=1.0)
                ao = obt._sample_from_logits_np(lg_o, obs_l["legal"][op_r].numpy().astype(bool), rng, temp=1.0)
                sl_t = torch.from_numpy(leaf_slots[al_l].copy())
                obs_next = env.tree_step(
                    sl_t, sl_t,
                    torch.from_numpy(np.where(sides_2p[al_l] == 0, am, ao).astype(np.uint8)),
                    torch.from_numpy(np.where(sides_2p[al_l] == 0, ao, am).astype(np.uint8)),
                    osrch._nonzero_seeds((len(al_l),), rng),
                )
                # Copy updated rows back into obs_l snapshot tensors for alive entries
                for k_n, gi_l in enumerate(al_l):
                    obs_l["ids"][2 * gi_l : 2 * gi_l + 2] = obs_next["ids"][2 * k_n : 2 * k_n + 2]
                    obs_l["floats"][2 * gi_l : 2 * gi_l + 2] = obs_next["floats"][2 * k_n : 2 * k_n + 2]
                    obs_l["legal"][2 * gi_l : 2 * gi_l + 2] = obs_next["legal"][2 * k_n : 2 * k_n + 2]
                    obs_l["valid"][2 * gi_l : 2 * gi_l + 2] = obs_next["valid"][2 * k_n : 2 * k_n + 2]
                    obs_l["ended"][gi_l] = obs_next["ended"][k_n]
                ended_l = obs_l["ended"].numpy().astype(bool)

            # Keep pairs where BOTH sibling leaves are alive & valid (so both require neural leaf eval!)
            both_ok = (~ended_l[:P]) & (~ended_l[P:])
            my_r_a = 2 * np.arange(P) + sides_p
            my_r_b = 2 * (np.arange(P) + P) + sides_p
            both_ok &= obs_l["valid"][my_r_a].numpy().astype(bool) & obs_l["valid"][my_r_b].numpy().astype(bool)
            ok_idx = np.flatnonzero(both_ok)
            if len(ok_idx) == 0:
                round_idx += 1
                continue

            K_ok = len(ok_idx)
            # Label BOTH sibling leaves with `mc_k` independent full-game MC continuations (matched seeds across a & b!)
            # Sample first rollout step from policy on the leaf
            ra_t = torch.from_numpy(my_r_a[ok_idx])
            rb_t = torch.from_numpy(my_r_b[ok_idx])
            oa_t = torch.from_numpy(2 * ok_idx + (1 - sides_p[ok_idx]))
            ob_t = torch.from_numpy(2 * (ok_idx + P) + (1 - sides_p[ok_idx]))

            lg_la, _ = cand_w.policy(obs_l["ids"][ra_t], obs_l["floats"][ra_t], obs_l["legal"][ra_t], h_in=None if h_leaf is None else h_leaf[ok_idx])
            lg_lb, _ = cand_w.policy(obs_l["ids"][rb_t], obs_l["floats"][rb_t], obs_l["legal"][rb_t], h_in=None if h_leaf is None else h_leaf[ok_idx + P])
            lg_oa, _ = cand_w.policy(obs_l["ids"][oa_t], obs_l["floats"][oa_t], obs_l["legal"][oa_t])
            lg_ob, _ = cand_w.policy(obs_l["ids"][ob_t], obs_l["floats"][ob_t], obs_l["legal"][ob_t])

            # Tile `mc_k` times per sibling leaf
            rep_a = np.repeat(np.arange(K_ok), mc_k)
            leg_la_rep = obs_l["legal"][ra_t].numpy().astype(bool)[rep_a]
            leg_lb_rep = obs_l["legal"][rb_t].numpy().astype(bool)[rep_a]
            leg_oa_rep = obs_l["legal"][oa_t].numpy().astype(bool)[rep_a]
            leg_ob_rep = obs_l["legal"][ob_t].numpy().astype(bool)[rep_a]
            no_oa = leg_oa_rep.sum(-1) == 0; leg_oa_rep[no_oa, 0] = True
            no_ob = leg_ob_rep.sum(-1) == 0; leg_ob_rep[no_ob, 0] = True

            am_a = obt._sample_from_logits_np(lg_la[rep_a], leg_la_rep, rng, temp=1.0)
            am_b = obt._sample_from_logits_np(lg_lb[rep_a], leg_lb_rep, rng, temp=1.0)
            ao_a = obt._sample_from_logits_np(lg_oa[rep_a], leg_oa_rep, rng, temp=1.0)
            ao_b = obt._sample_from_logits_np(lg_ob[rep_a], leg_ob_rep, rng, temp=1.0)

            par_mc = np.concatenate([leaf_slots[ok_idx][rep_a], leaf_slots[ok_idx + P][rep_a]])
            sid_mc = np.concatenate([sides_p[ok_idx][rep_a], sides_p[ok_idx][rep_a]])
            am_mc = np.concatenate([am_a, am_b])
            ao_mc = np.concatenate([ao_a, ao_b])
            hm_mc = None if h_leaf is None else torch.cat([h_leaf[ok_idx][rep_a], h_leaf[ok_idx + P][rep_a]], dim=0)

            mc_vals = obt._rollout_cells_flexible(
                env, cand_w, cand_w, par_mc, sid_mc, am_mc, ao_mc,
                depth=120, base_slot=base_mc, rng=rng, opp_temp=1.0, cand_temp=1.0,
                h_me_init=hm_mc,
            )
            # Map [-1, 1] -> win prob [0, 1] and compute (mean, sample_var) per leaf
            mc_p = 0.5 * (mc_vals + 1.0)
            ya_mat = mc_p[: K_ok * mc_k].reshape(K_ok, mc_k)
            yb_mat = mc_p[K_ok * mc_k :].reshape(K_ok, mc_k)
            ya_mean = ya_mat.mean(axis=-1).astype(np.float32)
            yb_mean = yb_mat.mean(axis=-1).astype(np.float32)
            ya_var = ya_mat.var(axis=-1, ddof=1).astype(np.float32)
            yb_var = yb_mat.var(axis=-1, ddof=1).astype(np.float32)

            all_ids_a.append(obs_l["ids"][ra_t].clone())
            all_flt_a.append(obs_l["floats"][ra_t].half().clone())
            all_leg_a.append(obs_l["legal"][ra_t].clone())
            all_ids_b.append(obs_l["ids"][rb_t].clone())
            all_flt_b.append(obs_l["floats"][rb_t].half().clone())
            all_leg_b.append(obs_l["legal"][rb_t].clone())
            if h_leaf is not None:
                all_ha.append(h_leaf[ok_idx].clone())
                all_hb.append(h_leaf[ok_idx + P].clone())
            all_ya.append(torch.from_numpy(ya_mean))
            all_yb.append(torch.from_numpy(yb_mean))
            all_va.append(torch.from_numpy(ya_var))
            all_vb.append(torch.from_numpy(yb_var))
            all_turns.append(torch.tensor([saved_turns[int(k)] for k in ok_idx], dtype=torch.int16))
            all_game_uid.append(torch.arange(collected, collected + K_ok, dtype=torch.int32))
            collected += K_ok
            print(f"  collected {collected}/{n_pairs} matched-world sibling pairs ({time.perf_counter()-t0:.1f}s)...", flush=True)
        finally:
            env.close()
        round_idx += 1

    out = {
        "ids_a": torch.cat(all_ids_a, dim=0)[:n_pairs],
        "flt_a": torch.cat(all_flt_a, dim=0)[:n_pairs],
        "leg_a": torch.cat(all_leg_a, dim=0)[:n_pairs],
        "ids_b": torch.cat(all_ids_b, dim=0)[:n_pairs],
        "flt_b": torch.cat(all_flt_b, dim=0)[:n_pairs],
        "leg_b": torch.cat(all_leg_b, dim=0)[:n_pairs],
        "ya": torch.cat(all_ya, dim=0)[:n_pairs],
        "yb": torch.cat(all_yb, dim=0)[:n_pairs],
        "va": torch.cat(all_va, dim=0)[:n_pairs],
        "vb": torch.cat(all_vb, dim=0)[:n_pairs],
        "turns": torch.cat(all_turns, dim=0)[:n_pairs],
        "mc_k": torch.tensor(int(mc_rollouts)),
    }
    if all_ha:
        out["ha"] = torch.cat(all_ha, dim=0)[:n_pairs]
        out["hb"] = torch.cat(all_hb, dim=0)[:n_pairs]
    return out


def _eval_head_metrics(
    pa: np.ndarray,
    pb: np.ndarray,
    ya: np.ndarray,
    yb: np.ndarray,
    va: np.ndarray,
    vb: np.ndarray,
    mc_k: int,
) -> dict[str, float]:
    """MarkBrub §4 & §5 validation metrics: noise-corrected MSE, BCE, ECE, sibling-gap MAE, sign acc, & Platt slope."""
    p = np.concatenate([pa, pb])
    y = np.concatenate([ya, yb])
    v = np.concatenate([va, vb])
    p_c = np.clip(p, 1e-6, 1.0 - 1e-6)
    bce = float((-(y * np.log(p_c) + (1.0 - y) * np.log(1.0 - p_c))).mean())
    raw_mse = float(((p - y) ** 2).mean())
    nc_mse = float((((p - y) ** 2) - v / max(float(mc_k), 1.0)).mean())
    bins = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    for a, b in zip(bins[:-1], bins[1:]):
        m = (p >= a) & (p < b) if b < 1.0 else (p >= a) & (p <= b)
        if m.any():
            ece += float(abs(p[m].mean() - y[m].mean()) * m.mean())

    # Sibling-gap metrics in win-prob units (multiply by 2 for [-1, +1] value units)
    dp = pa - pb
    dy = ya - yb
    gap_mae = float(np.abs(dp - dy).mean())
    gap_mse = float(((dp - dy) ** 2).mean())
    corr = float(np.corrcoef(dp, dy)[0, 1]) if (dp.std() > 1e-8 and dy.std() > 1e-8) else 0.0
    sig = np.abs(dy) >= 0.04  # >=4% winrate gap
    sign_acc = float((np.sign(dp[sig]) == np.sign(dy[sig])).mean()) if sig.any() else float("nan")

    # Estimate local slope near 50% (MarkBrub §3B: tells you exact scale-matched search `beta` factor!)
    mid_m = (p >= 0.30) & (p <= 0.70)
    if mid_m.sum() >= 10:
        lp = np.log(p_c[mid_m] / (1.0 - p_c[mid_m]))
        y_m = y[mid_m]
        # Simple 1D logistic slope around 0 via Newton / linearized logit regression
        slope = float(np.cov(lp, y_m)[0, 1] / max(float(np.var(lp)), 1e-6) * 4.0)
    else:
        slope = 1.0

    return {
        "bce": bce, "raw_mse": raw_mse, "nc_mse": nc_mse, "ece": ece,
        "gap_mae": gap_mae, "gap_mse": gap_mse, "corr": corr,
        "sign_acc": sign_acc, "mid_slope": slope,
    }


def train_head_on_cached_cls(
    cls_a: torch.Tensor,
    cls_b: torch.Tensor,
    ya: torch.Tensor,
    yb: torch.Tensor,
    va: torch.Tensor,
    vb: torch.Tensor,
    mc_k: int,
    orig_head: nn.Module,
    *,
    head_mode: str,
    new_head_arch: str = "linear",
    gap_w: float = 4.0,
    epochs: int = 40,
    lr: float = 3e-3,
    weight_decay: float = 1e-3,
    val_frac: float = 0.20,
    seed: int = 42,
    device: torch.device = torch.device("cpu"),
) -> tuple[nn.Module, dict]:
    """Train either `finetune` (clone of `orig_head`) or `new_head` (fresh `SearchValueHead`) on frozen `[CLS]`.

    Splits STRICTLY by decision pair (never leaking sibling a into train and sibling b into val!).
    """
    torch.manual_seed(seed)
    N = int(cls_a.shape[0])
    d_in = int(cls_a.shape[-1])
    perm = torch.randperm(N)
    n_val = max(4, int(round(N * val_frac)))
    val_idx = perm[:n_val]
    tr_idx = perm[n_val:]

    if head_mode == "finetune":
        head = nn.Linear(d_in, 3)
        head.load_state_dict(orig_head.state_dict())
    elif head_mode == "new_head":
        head = SearchValueHead(d_in, arch=new_head_arch)
    else:
        raise ValueError(f"Unknown head_mode: {head_mode!r} (expected 'finetune' or 'new_head')")
    head = head.to(device)

    # Evaluate ORIGINAL head on exact same val split as baseline
    orig_c = nn.Linear(d_in, 3).to(device)
    orig_c.load_state_dict(orig_head.state_dict())
    orig_c.eval()
    with torch.no_grad():
        la_0 = orig_c(cls_a[val_idx].to(device))
        lb_0 = orig_c(cls_b[val_idx].to(device))
        pa_0 = (torch.softmax(la_0, dim=-1)[:, 0] + 0.5 * torch.softmax(la_0, dim=-1)[:, 2]).cpu().numpy()
        pb_0 = (torch.softmax(lb_0, dim=-1)[:, 0] + 0.5 * torch.softmax(lb_0, dim=-1)[:, 2]).cpu().numpy()
    base_metrics = _eval_head_metrics(
        pa_0, pb_0,
        ya[val_idx].numpy(), yb[val_idx].numpy(),
        va[val_idx].numpy(), vb[val_idx].numpy(), mc_k,
    )

    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.05)

    xa_tr, xb_tr = cls_a[tr_idx].to(device), cls_b[tr_idx].to(device)
    ya_tr, yb_tr = ya[tr_idx].to(device), yb[tr_idx].to(device)
    xa_va, xb_va = cls_a[val_idx].to(device), cls_b[val_idx].to(device)
    ya_va_np, yb_va_np = ya[val_idx].numpy(), yb[val_idx].numpy()
    va_va_np, vb_va_np = va[val_idx].numpy(), vb[val_idx].numpy()

    best_score = float("inf")
    best_sd = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
    best_metrics = base_metrics
    bs = 256

    for _ep in range(epochs):
        head.train()
        order = torch.randperm(len(tr_idx), device=device)
        for s in range(0, len(tr_idx), bs):
            idx = order[s : s + bs]
            la = head(xa_tr[idx])
            lb = head(xb_tr[idx])
            # 3-class soft targets [y, 1-y, 0] matching model's W/L/D logit convention
            ta = torch.stack([ya_tr[idx], 1.0 - ya_tr[idx], torch.zeros_like(ya_tr[idx])], dim=-1)
            tb = torch.stack([yb_tr[idx], 1.0 - yb_tr[idx], torch.zeros_like(yb_tr[idx])], dim=-1)
            bce_a = -(ta * F.log_softmax(la, dim=-1)).sum(-1).mean()
            bce_b = -(tb * F.log_softmax(lb, dim=-1)).sum(-1).mean()

            # Matched-world sibling-gap MSE loss directly optimizing search's (V_a - V_b) comparison!
            pra = torch.softmax(la, dim=-1)
            prb = torch.softmax(lb, dim=-1)
            pa_s = pra[:, 0] + 0.5 * pra[:, 2]
            pb_s = prb[:, 0] + 0.5 * prb[:, 2]
            gap_loss = F.mse_loss(pa_s - pb_s, ya_tr[idx] - yb_tr[idx])

            loss = 0.5 * (bce_a + bce_b) + float(gap_w) * gap_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
        sched.step()

        head.eval()
        with torch.no_grad():
            la_v = head(xa_va)
            lb_v = head(xb_va)
            pa_v = (torch.softmax(la_v, dim=-1)[:, 0] + 0.5 * torch.softmax(la_v, dim=-1)[:, 2]).cpu().numpy()
            pb_v = (torch.softmax(lb_v, dim=-1)[:, 0] + 0.5 * torch.softmax(lb_v, dim=-1)[:, 2]).cpu().numpy()
        m_ep = _eval_head_metrics(pa_v, pb_v, ya_va_np, yb_va_np, va_va_np, vb_va_np, mc_k)
        # Model selection by combined noise-corrected MSE + sibling-gap MSE (NOT just ECE!)
        sel_obj = m_ep["raw_mse"] + float(gap_w) * m_ep["gap_mse"]
        if sel_obj < best_score:
            best_score = sel_obj
            best_sd = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
            best_metrics = m_ep

    head.load_state_dict(best_sd)
    # Compute implied scale ratio vs original head near 50% (MarkBrub §3B beta-matching diagnostic!)
    with torch.no_grad():
        la_f = head(xa_va)
        pa_f = (torch.softmax(la_f, dim=-1)[:, 0] + 0.5 * torch.softmax(la_f, dim=-1)[:, 2]).cpu().numpy()
    scale_ratio = float(np.std(pa_f) / max(float(np.std(pa_0)), 1e-6))
    return head.cpu(), {"baseline": base_metrics, "trained": best_metrics, "scale_ratio_vs_orig": scale_ratio}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="Source model checkpoint (OakNano-1M, v4, v13p, etc.)")
    ap.add_argument("--out", required=True, help="Output checkpoint path")
    ap.add_argument("--head-mode", choices=["finetune", "new_head"], default="new_head",
                    help="'finetune' updates existing value_head in-place; 'new_head' saves separate search_value_head")
    ap.add_argument("--new-head-arch", choices=["linear", "residual_mlp"], default="linear",
                    help="Architecture when --head-mode=new_head")
    ap.add_argument("--pairs", type=int, default=4000, help="Number of matched-world sibling pairs to collect")
    ap.add_argument("--mc-rollouts", type=int, default=16, help="Full-game MC continuations per leaf")
    ap.add_argument("--leaf-depth", type=int, default=1, help="Sibling leaf depth before MC continuation (1..4)")
    ap.add_argument("--gap-w", type=float, default=4.0, help="Weight on matched-world sibling-gap MSE loss")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-3)
    ap.add_argument("--cache-data", default="", help="Optional .pt path to save/load collected sibling MC dataset")
    ap.add_argument("--tables", default="selfplay/data/tables")
    ap.add_argument("--teams-a", default="selfplay/teams/superpool/gen1ou")
    ap.add_argument("--teams-b", default="selfplay/data/teams/hl_05_26/gen1ou")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--device", default="")
    args = ap.parse_args(argv)

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    threads = args.threads if args.threads > 0 else available_cpus()
    team_dirs = tuple(d for d in (args.teams_a, args.teams_b) if Path(d).is_dir())
    shares = tuple(1.0 / len(team_dirs) for _ in team_dirs)

    print(f"Loading model: {args.ckpt} on {device}...", flush=True)
    model = ev.load_selfplay(args.ckpt, device).eval()

    cache_p = Path(args.cache_data) if args.cache_data else None
    if cache_p is not None and cache_p.is_file():
        print(f"Loading cached sibling MC dataset: {cache_p}...", flush=True)
        ds = torch.load(cache_p, map_location="cpu", weights_only=False)
    else:
        print(f"Collecting {args.pairs} matched-world sibling pairs (depth={args.leaf_depth}, K_mc={args.mc_rollouts})...", flush=True)
        ds = collect_sibling_mc_dataset(
            model, n_pairs=args.pairs, mc_rollouts=args.mc_rollouts, leaf_depth=args.leaf_depth,
            tables=args.tables, team_dirs=team_dirs, shares=shares,
            threads=threads, seed=args.seed, device=device,
        )
        if cache_p is not None:
            cache_p.parent.mkdir(parents=True, exist_ok=True)
            torch.save(ds, cache_p)
            print(f"Saved dataset cache -> {cache_p}", flush=True)

    print("Caching frozen [CLS] representations for both sibling leaves...", flush=True)
    cls_a, _ = _extract_cls_features(model, ds["ids_a"], ds["flt_a"], ds["leg_a"], device, h_in=ds.get("ha"))
    cls_b, _ = _extract_cls_features(model, ds["ids_b"], ds["flt_b"], ds["leg_b"], device, h_in=ds.get("hb"))

    print(f"Training search value head (mode={args.head_mode}, arch={args.new_head_arch}, gap_w={args.gap_w})...", flush=True)
    head, report = train_head_on_cached_cls(
        cls_a, cls_b, ds["ya"], ds["yb"], ds["va"], ds["vb"], int(ds["mc_k"]),
        model.value_head,
        head_mode=args.head_mode, new_head_arch=args.new_head_arch,
        gap_w=args.gap_w, epochs=args.epochs, lr=args.lr, weight_decay=args.weight_decay,
        seed=args.seed, device=device,
    )

    b, t = report["baseline"], report["trained"]
    print("\n" + "=" * 92)
    print(f"HELD-OUT SIBLING-LEAF VALIDATION ({args.head_mode}, arch={args.new_head_arch}, gap_w={args.gap_w})")
    print(f"{'Head':12s} | {'BCE':7s} | {'NC-MSE':8s} | {'ECE':6s} | {'Gap MAE':8s} | {'Gap Corr':8s} | {'SignAcc':7s} | {'Slope':6s}")
    print("-" * 92)
    for tag, m in (("original", b), (args.head_mode, t)):
        print(
            f"{tag:12s} | {m['bce']:7.4f} | {m['nc_mse']:8.5f} | {m['ece']:6.4f} | "
            f"{m['gap_mae']:8.4f} | {m['corr']:+8.3f} | {100*m['sign_acc']:6.1f}% | {m['mid_slope']:6.2f}"
        )
    print("=" * 92)
    print(f"Scale ratio vs original head (for MarkBrub §3B beta-matched control): {report['scale_ratio_vs_orig']:.3f}x")

    # Save updated checkpoint cleanly without altering policy weights!
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    if args.head_mode == "finetune":
        # Update existing value_head in both 'ema' and 'model' (whichever exist) so it's a drop-in checkpoint
        new_w = head.weight.detach().cpu()
        new_b = head.bias.detach().cpu()
        for key in ("ema", "model"):
            if key in ck and isinstance(ck[key], dict) and "value_head.weight" in ck[key]:
                ck[key]["value_head.weight"] = new_w.clone()
                ck[key]["value_head.bias"] = new_b.clone()
    else:
        ck["search_value_head"] = {k: v.detach().cpu() for k, v in head.state_dict().items()}
        ck["search_value_head_cfg"] = {"in_dim": int(cls_a.shape[-1]), "arch": args.new_head_arch, "hidden_mult": 0.5}
    ck["search_value_report"] = report
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ck, out_p)
    print(f"Saved checkpoint -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
