"""TRPO "Vine" — Exact Rao-Blackwellized Pairwise CRN Counterfactual Rollouts on libpkrl.

Given live non-forced decision states s_0 with >= 2 legal actions and policy probabilities pi(. | s_0):
  1. Compute Z_neq = P(a_1 != a_2) = 1 - sum_a pi(a)^2 for independent draws a_1, a_2 ~ pi.
  2. Sample distinct pair (a_1, a_2) from the EXACT conditional distribution P(a_1, a_2 | a_1 != a_2):
       p_1(a) = pi(a) * (1 - pi(a)) / Z_neq
       p_2(a | a_1) = pi(a) * 1[a != a_1] / (1 - pi(a_1))
     Exact identity (zero bias, zero importance-weight blowup, zero wasted a_1 == a_2 pairs):
       E[ Z_neq * (Q(s, a_1) - Q(s, a_2)) / 2 * (grad log pi(a_1) - grad log pi(a_2)) | a_1 != a_2 ]
         == grad E_{a ~ pi}[Q(s, a)]   IDENTICALLY.
  3. Create twin exact copies (2m, 2m+1) of each live game via `env.tree_root(..., det_seed=0)`.
  4. Play ply 0 with (a_1, a_opp) on twin 2m and (a_2, a_opp) on twin 2m+1 using the SAME opponent
     opening action `a_opp` and SAME RNG seed `seed_0` (Common Random Numbers).
  5. Roll both twins forward for `H` steps under the current policy using shared RNG seeds `seed_t`
     per ply, then score leaves with exact terminal outcomes or `V_priv(s_H)` / `V_pub(s_H)`.
  6. Output counterfactual root rows `(s_0, a_1, adv=+(G_1 - G_2), w=Z_neq)` and
     `(s_0, a_2, adv=-(G_1 - G_2), w=Z_neq)` in oak [-2, +2] advantage units.
"""
from __future__ import annotations

import torch

from oak_rby5_model import NEG_LOGIT, OakRby5Model, _safe_policy_probs


def sample_distinct_policy_pairs(
    probs: torch.Tensor,
    legal: torch.Tensor,
    gen: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample (a_1, a_2) ~ P(a_1, a_2 | a_1 != a_2) with exact Rao-Blackwell weight Z_neq = 1 - sum p^2.

    probs: [M, 9] float32 masked policy probs (sum=1 over legal).
    legal: [M, 9] bool mask (caller ensures each row has >= 2 legal actions with non-degenerate probs).
    Returns (a_1 [M] int64, a_2 [M] int64, z_neq [M] float32).
    """
    p = torch.where(legal, probs.float().clamp_min(0.0), torch.zeros_like(probs, dtype=torch.float32))
    p = p / p.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    z_neq = (1.0 - (p * p).sum(dim=-1)).clamp_min(0.0)

    # Exact marginal of a_1 given a_1 != a_2: p_1(a) = p(a) * (1 - p(a)) / Z_neq
    p1 = p * (1.0 - p)
    p1_sum = p1.sum(dim=-1, keepdim=True)
    # Fallback to uniform over legal if numerical underflow (filtered out by z_neq >= min_z_neq anyway)
    unif = legal.float() / legal.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
    p1 = torch.where(p1_sum > 1e-12, p1 / p1_sum.clamp_min(1e-12), unif)
    a1 = torch.multinomial(p1.clamp_min(1e-12), 1, generator=gen).squeeze(-1)

    # Exact conditional of a_2 given a_1 and a_2 != a_1
    mask2 = legal.clone()
    mask2.scatter_(1, a1.unsqueeze(1), False)
    p2 = torch.where(mask2, p, torch.zeros_like(p))
    p2_sum = p2.sum(dim=-1, keepdim=True)
    unif2 = mask2.float() / mask2.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
    p2 = torch.where(p2_sum > 1e-12, p2 / p2_sum.clamp_min(1e-12), unif2)
    a2 = torch.multinomial(p2.clamp_min(1e-12), 1, generator=gen).squeeze(-1)
    return a1, a2, z_neq


@torch.no_grad()
def run_vine_sweep(
    env,
    raw_obs: dict[str, torch.Tensor],
    probs_a: torch.Tensor,
    safe_logp: torch.Tensor,
    live_action: torch.Tensor,
    h_prev: torch.Tensor | None,
    h_after_root: torch.Tensor | None,
    model: OakRby5Model,
    act_full_fn,
    amp: bool,
    gen: torch.Generator,
    *,
    max_pairs: int = 512,
    horizon: int = 8,
    min_game: int = 0,
    min_z_neq: float = 0.05,
    priv_critic=None,
) -> dict[str, torch.Tensor] | None:
    """Run one CRN Vine counterfactual sweep from live games currently paused before `env.step()`.

    Returns a CPU dict of `2 * M` root counterfactual decisions ready for policy-only PPO updates:
      ids, floats, legal, action, safe_logp, adv, row_w, [h_prev], and scalar diagnostics.
    """
    dev = probs_a.device
    G = int(env.n_games)
    if G <= min_game or max_pairs <= 0 or horizon <= 0:
        return None

    valid_h = raw_obs["valid"].bool()
    forced_h = raw_obs["forced"].bool()
    legal_h = raw_obs["legal"]
    n_leg_h = (legal_h > 0).sum(dim=-1)

    # Eligible rows: self-play games g >= min_game, valid, non-forced, >= 2 legal options
    elig_h = valid_h & (~forced_h) & (n_leg_h >= 2)
    if min_game > 0:
        elig_h[: 2 * min_game] = False
    if not bool(elig_h.any()):
        return None

    # Also require Z_neq = 1 - sum(p^2) >= min_z_neq so there is a real policy choice to contrast
    z_all = (1.0 - (probs_a.float() ** 2).sum(dim=-1)).cpu()
    elig_h = elig_h & (z_all >= float(min_z_neq))
    if not bool(elig_h.any()):
        return None

    # Pick at most ONE player per game (randomly P1 or P2 if both eligible) to keep roots diverse
    e_p1 = elig_h[0::2]
    e_p2 = elig_h[1::2]
    e_any = e_p1 | e_p2
    cand_g = torch.nonzero(e_any, as_tuple=False).squeeze(1)
    n_cand = int(cand_g.numel())
    if n_cand == 0:
        return None

    M = min(int(max_pairs), n_cand)
    perm_cpu = torch.randperm(n_cand)[:M]
    sel_g = cand_g[perm_cpu]  # [M] CPU int64
    both = e_p1[sel_g] & e_p2[sel_g]
    coin = torch.randint(0, 2, (M,), dtype=torch.bool)
    sel_p = torch.where(both, coin, e_p2[sel_g]).long()  # 0 for P1, 1 for P2
    sel_row = (sel_g << 1) | sel_p                       # [M] CPU int64
    opp_row = sel_row ^ 1

    # Reserve tree capacity once (2 * max_pairs nodes, ~14 MB for 1024 nodes)
    need_cap = 2 * int(max_pairs)
    if getattr(env, "_vine_tree_cap", 0) < need_cap:
        env.tree_reserve(need_cap)
        env._vine_tree_cap = need_cap

    sel_row_d = sel_row.to(dev)
    opp_row_d = opp_row.to(dev)
    leg_sel_d = legal_h[sel_row].to(dev) > 0
    a1_d, a2_d, z_neq_d = sample_distinct_policy_pairs(probs_a[sel_row_d], leg_sel_d, gen)
    a1_cpu = a1_d.cpu().to(torch.uint8)
    a2_cpu = a2_d.cpu().to(torch.uint8)
    a_opp_cpu = live_action[opp_row_d].cpu().to(torch.uint8)

    # Create twin tree roots: node 2m and node 2m+1 are exact copies of live game sel_g[m] (det_seed=0)
    N_nodes = 2 * M
    node_ids = torch.arange(N_nodes, dtype=torch.int32)
    games_pair = sel_g.repeat_interleave(2).to(torch.int32)
    det_seeds = torch.zeros(N_nodes, dtype=torch.int64)
    det_for = sel_p.repeat_interleave(2).to(torch.uint8)
    env.tree_root(node_ids, games_pair, det_seeds, det_for)

    # Build ply-0 action arrays for P1 and P2 across all 2*M twin nodes
    a_p1 = torch.empty(N_nodes, dtype=torch.uint8)
    a_p2 = torch.empty(N_nodes, dtype=torch.uint8)
    is_p1 = sel_p == 0
    a_p1[0::2] = torch.where(is_p1, a1_cpu, a_opp_cpu)
    a_p1[1::2] = torch.where(is_p1, a2_cpu, a_opp_cpu)
    a_p2[0::2] = torch.where(is_p1, a_opp_cpu, a1_cpu)
    a_p2[1::2] = torch.where(is_p1, a_opp_cpu, a2_cpu)

    # Initialize rollout GRU state for both players of both twins (post-ply-0 state!)
    hist_d = int(model.cfg.hist_gru_d) + int(getattr(model.cfg, "post_mem_d", 0))
    if hist_d > 0 and h_after_root is not None:
        h_roll = torch.empty((2 * N_nodes, hist_d), dtype=torch.float32, device=dev)
        # Rows 2*g and 2*g+1 in live env -> replicate onto twins 2m and 2m+1
        g_d = sel_g.to(dev)
        h_p1 = h_after_root[2 * g_d]
        h_p2 = h_after_root[2 * g_d + 1]
        h_roll[0::4] = h_p1
        h_roll[1::4] = h_p2
        h_roll[2::4] = h_p1
        h_roll[3::4] = h_p2
    else:
        h_roll = None

    # Shared CRN RNG seed per pair on ply 0 (non-zero so tree_step seeds both twins identically!)
    pair_seeds = torch.randint(1, (1 << 62), (M,), dtype=torch.int64)
    seeds_step = pair_seeds.repeat_interleave(2)
    tobs = env.tree_step(node_ids, node_ids, a_p1, a_p2, seeds_step)

    # Track per-node alive status and terminal outcomes (in P1 POV -> converted to sel_p POV at end)
    done = tobs["ended"].bool().clone()
    term_out = tobs["outcome"].clone()  # +1 P1 win, -1 P2 win, 0 draw, 2 engine err (draw)
    sel_p_node = sel_p.repeat_interleave(2)  # [2*M] CPU int64

    # Track latest valid obs for scoring at horizon H
    def _score_nodes(
        obs_t: dict[str, torch.Tensor],
        idx_alive: torch.Tensor,
        h_cur: torch.Tensor | None,
        *,
        use_priv: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Run one batched model forward pass on alive nodes `idx_alive` [K].
        Returns (v_p1_score [K] CPU f32, a_p1 [K] CPU u8, a_p2 [K] CPU u8, h_next [2K, D] or None)."""
        K = int(idx_alive.numel())
        n_rows = 2 * K
        nb = (dev.type == "cuda")
        ids_d = obs_t["ids"][:n_rows].to(dev, non_blocking=nb)
        fl_d = obs_t["floats"][:n_rows].to(dev, non_blocking=nb)
        leg_u8 = obs_t["legal"][:n_rows].to(dev, non_blocking=nb)
        val_b = obs_t["valid"][:n_rows].to(dev, non_blocking=nb).bool()
        frc_b = obs_t["forced"][:n_rows].to(dev, non_blocking=nb).bool()
        leg_s = leg_u8.clone()
        leg_s[~val_b, 0] = 1
        leg_b = leg_s > 0

        if h_cur is not None:
            out = act_full_fn(model, ids_d, fl_d, leg_s, h_cur, amp)
            if model.cfg.q_head:
                logits, val_logits, _, h_new = out
            else:
                logits, val_logits, h_new = out
            upd = val_b & (~frc_b)
            h_next = torch.where(upd[:, None], h_new.float(), h_cur)
        else:
            out = act_full_fn(model, ids_d, fl_d, leg_s, amp)
            if model.cfg.q_head:
                logits, val_logits, _ = out
            else:
                logits, val_logits = out
            h_next = None

        lg_f = logits.float()
        vf_f = val_logits.float()
        bad = torch.isnan(lg_f).any(-1) | ~torch.isfinite(lg_f).any(-1) | ~torch.isfinite(vf_f).all(-1)
        lg_f = torch.where(bad[:, None], torch.where(leg_b, 0.0, NEG_LOGIT), lg_f)
        vf_f = torch.where(bad[:, None], torch.zeros_like(vf_f), vf_f)
        _, _, pa = _safe_policy_probs(lg_f, leg_b)
        v_pr = torch.softmax(vf_f, dim=-1)
        act_d = torch.multinomial(pa.clamp_min(1e-12), 1, generator=gen).squeeze(-1)

        # Optionally evaluate privileged critic strictly at the leaf (never on intermediate plies)
        if use_priv and priv_critic is not None and priv_critic.is_active():
            from luck_martingale import extract_luck_ctx
            ctx_l = extract_luck_ctx(v_pr, fl_d, act_d, leg_u8)
            pids_d = obs_t["priv_ids"][:n_rows].to(dev, non_blocking=nb)
            pfl_d = obs_t["priv_floats"][:n_rows].to(dev, non_blocking=nb)
            v_sc = priv_critic.predict(v_pr, ctx_l, ids_d, fl_d, pids_d, pfl_d)
        else:
            v_sc = v_pr[:, 0] + 0.5 * v_pr[:, 2]

        # Combine P1 and P2 valid rows into P1-POV leaf score [K]
        v0, v1 = v_sc[0::2], v_sc[1::2]
        m0, m1 = val_b[0::2], val_b[1::2]
        v_p1 = torch.where(
            m0 & m1,
            0.5 * (v0 + (1.0 - v1)),
            torch.where(m0, v0, torch.where(m1, 1.0 - v1, torch.full_like(v0, 0.5))),
        )
        act_cpu = act_d.cpu().to(torch.uint8)
        return v_p1.cpu(), act_cpu[0::2], act_cpu[1::2], h_next

    # Roll forward plies 1 .. H-1 on surviving nodes (sharing CRN seed per pair!)
    active_ids = node_ids
    cur_obs = tobs
    cur_h = h_roll
    for _ply in range(1, int(horizon)):
        alive_mask = ~done[active_ids.long()]
        if not bool(alive_mask.any()):
            break
        alive_pos = torch.nonzero(alive_mask, as_tuple=False).squeeze(1)
        alive_nodes = active_ids[alive_pos]  # [K] CPU int32
        # Compact obs & h to alive subset if some nodes ended
        if int(alive_pos.numel()) < int(active_ids.numel()):
            row_pos = torch.stack([2 * alive_pos, 2 * alive_pos + 1], dim=1).reshape(-1)
            sub_obs = {
                k: (v[row_pos] if v.shape[0] == 2 * active_ids.numel() else v[alive_pos])
                for k, v in cur_obs.items()
            }
            sub_h = cur_h[row_pos.to(dev)] if cur_h is not None else None
        else:
            sub_obs = cur_obs
            sub_h = cur_h

        _, step_a1, step_a2, next_h = _score_nodes(sub_obs, alive_nodes, sub_h)
        # Same RNG seed for twin pair m = node // 2 at this ply
        p_seeds = torch.randint(1, (1 << 62), (M,), dtype=torch.int64)
        node_seeds = p_seeds[alive_nodes.long() >> 1]
        cur_obs = env.tree_step(alive_nodes, alive_nodes, step_a1, step_a2, node_seeds)
        active_ids = alive_nodes
        cur_h = next_h

        ended_now = cur_obs["ended"].bool()
        if bool(ended_now.any()):
            en_nodes = active_ids[ended_now].long()
            done[en_nodes] = True
            term_out[en_nodes] = cur_obs["outcome"][ended_now]

    # Final leaf score in P1 POV for all 2*M nodes
    leaf_p1 = torch.full((N_nodes,), 0.5, dtype=torch.float32)
    # Terminal nodes get exact score (outcome +1 -> 1.0, -1 -> 0.0, 0 or 2 -> 0.5)
    if bool(done.any()):
        to = term_out[done]
        leaf_p1[done] = torch.where(to == 1, 1.0, torch.where(to == -1, 0.0, 0.5))
    # Still-alive nodes at depth H get bootstrapped value score (V_priv if active, else V_pub)
    alive_mask = ~done[active_ids.long()]
    if bool(alive_mask.any()):
        alive_pos = torch.nonzero(alive_mask, as_tuple=False).squeeze(1)
        alive_nodes = active_ids[alive_pos]
        if int(alive_pos.numel()) < int(active_ids.numel()):
            row_pos = torch.stack([2 * alive_pos, 2 * alive_pos + 1], dim=1).reshape(-1)
            sub_obs = {
                k: (v[row_pos] if v.shape[0] == 2 * active_ids.numel() else v[alive_pos])
                for k, v in cur_obs.items()
            }
            sub_h = cur_h[row_pos.to(dev)] if cur_h is not None else None
        else:
            sub_obs = cur_obs
            sub_h = cur_h
        v_p1_leaf, _, _, _ = _score_nodes(sub_obs, alive_nodes, sub_h, use_priv=True)
        leaf_p1[alive_nodes.long()] = v_p1_leaf

    # Convert leaf scores from P1 POV -> sel_p POV
    leaf_mine = torch.where(sel_p_node == 0, leaf_p1, 1.0 - leaf_p1)  # [2*M] in [0, 1]
    g1 = leaf_mine[0::2]
    g2 = leaf_mine[1::2]
    diff = g1 - g2  # [M] in [-1, +1] -> exact oak advantage scale for pairwise gradient!

    # Pack 2*M counterfactual root rows (CPU, compact matching CompleteGameBuffer dtypes)
    dup_row = sel_row.repeat_interleave(2)
    dup_row_d = dup_row.to(dev)
    actions_out = torch.empty(N_nodes, dtype=torch.int16)
    actions_out[0::2] = a1_cpu.to(torch.int16)
    actions_out[1::2] = a2_cpu.to(torch.int16)

    adv_out = torch.empty(N_nodes, dtype=torch.float32)
    adv_out[0::2] = diff
    adv_out[1::2] = -diff
    w_out = z_neq_d.cpu().repeat_interleave(2)

    out_dict = {
        "ids": raw_obs["ids"][dup_row].clone(),
        "floats": raw_obs["floats"][dup_row].half().clone(),
        "legal": raw_obs["legal"][dup_row].clone(),
        "action": actions_out,
        "safe_logp": safe_logp[dup_row_d].cpu().clone(),
        "adv": adv_out,
        "row_w": w_out,
        "n_pairs": torch.tensor(M, dtype=torch.int64),
        "n_term": torch.tensor(int(done.sum().item()), dtype=torch.int64),
    }
    if hist_d > 0 and h_prev is not None:
        out_dict["h_prev"] = h_prev[dup_row_d].half().cpu().clone()
    return out_dict
