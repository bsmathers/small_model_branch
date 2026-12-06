"""Good-Gameplay Auxiliary Target + LoRA Direction Trainer (SelfPlayModel & LoxiasModel).

Why pure self-play PPO misses tactical flaws:
  1. End-of-game binary outcomes averaged over ~30 turns wash out single-turn tactical mistakes (~4.4% argmax flips
     vs 2-ply lookahead), and symmetric self-play rarely punishes shared blind spots.
  2. State-only value/KataGo losses do not force the trunk to score counterfactual action advantages or short-horizon
     tactical board deltas.

This script trains a frozen-base low-rank LoRA direction (`deltas = {name: (alpha/r) * B @ A}`) using four dense
turn-level "good gameplay" signals (with `search_vcoef=0` so search optimism never corrupts value calibration):
  1. Counterfactual 2-ply lookahead policy alignment (`exp_c1_w4s1`, zero leak) weighted by decision regret
     (`max_a Q_search - Q_search(argmax pi_parent)` + KL gap), using reverse KL + parent KL anchor.
  2. Counterfactual Action-Advantage head (`ActionAdvHead`): predicts `Q_search(s, a) - V_search(s)` across all 9
     legal actions, forcing the trunk to distinguish good vs bad moves/switches on every searched turn.
  3. Action-conditioned Tactical Swing head (`TacticalSwingHead`): given trunk feature and taken action, predicts
     1-turn public board deltas (`board_quantities`: HP, alive, status) plus 1-turn & 3-turn value swings.
  4. Unbiased Endgame Winrate targets: exact 1v1 Nash minimax winrates (`env.rescore_1v1`) + realized terminal
     game outcomes weighted by proximity to game end (`exp(-turns_to_end / 12)`).

The resulting LoRA direction merges losslessly into `nn.Linear.weight` (zero inference overhead) and can be scaled by
`--strength` at merge/eval time.

Usage:
    python selfplay/py/lora_good_play.py selfplay/models/soup_second_half.pt --out /tmp/lora_gp
"""
from __future__ import annotations

import argparse
import copy
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))

import evaluate as evalmod  # noqa: E402
import pkrl  # noqa: E402
from cpus import available_cpus  # noqa: E402
from exit_search import BatchedExItSearcher, ExItSearchConfig, ModelRunner, patch_mps_model  # noqa: E402
from model import board_quantities, trim_events  # noqa: E402

TABLES = str(REPO / "selfplay" / "data" / "tables")
TEAMS = (
    str(REPO / "selfplay" / "teams" / "superpool" / "gen1ou"),
    str(REPO / "selfplay" / "data" / "teams" / "hl_05_26" / "gen1ou"),
    str(REPO / "selfplay" / "teams" / "strong_teams2" / "gen1ou"),
)
SHARES = (1.0, 1.0, 1.0)


class LoRALinear(nn.Module):
    """Frozen linear layer + trainable low-rank delta `(alpha / rank) * (B @ A)`."""

    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 16.0):
        super().__init__()
        self.base = base
        self.rank = rank
        self.scale = float(alpha) / max(rank, 1)
        dev, dt = base.weight.device, base.weight.dtype
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features, device=dev, dtype=dt))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, device=dev, dtype=dt))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.linear(x, self.base.weight, self.base.bias)
        delta = F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scale
        return out + delta

    @torch.no_grad()
    def delta_weight(self, strength: float = 1.0) -> torch.Tensor:
        return (strength * self.scale) * (self.lora_B @ self.lora_A)


def _set_submodule(root: nn.Module, path: str, mod: nn.Module) -> None:
    parts = path.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], mod)


def inject_lora(model: nn.Module, rank: int = 8, alpha: float = 16.0, adapt_value: bool = True) -> dict[str, LoRALinear]:
    """Freeze `model` and attach `LoRALinear` to core blocks, policy heads, and optional value MLP layers."""
    for p in model.parameters():
        p.requires_grad_(False)
    is_loxias = getattr(model.cfg, "arch", "") == "loxias"
    targets: list[tuple[str, nn.Linear]] = []
    for name, mod in list(model.named_modules()):
        if not isinstance(mod, nn.Linear):
            continue
        in_core = name.startswith("blocks.") and name.endswith((".qkv", ".proj", ".ff1", ".ff2"))
        in_head = (
            name in ("move_head.1", "switch_head.1")
            if is_loxias
            else name in ("query", "move_key.0", "move_key.2", "switch_key")
        )
        in_val = adapt_value and name.startswith("value_head.") and mod.out_features > 16
        if in_core or in_head or in_val:
            targets.append((name, mod))
    adapters: dict[str, LoRALinear] = {}
    for name, mod in targets:
        lora = LoRALinear(mod, rank=rank, alpha=alpha)
        _set_submodule(model, name, lora)
        adapters[name] = lora
    return adapters


def extract_lora_deltas(adapters: dict[str, LoRALinear], strength: float = 1.0) -> dict[str, torch.Tensor]:
    return {f"{name}.weight": ad.delta_weight(strength).detach().cpu() for name, ad in adapters.items()}


def apply_deltas_copy(base_model: nn.Module, deltas: dict[str, torch.Tensor], strength: float = 1.0) -> nn.Module:
    """Return a clean copy of `base_model` with `strength * deltas[k]` folded directly into `state_dict`."""
    m = copy.deepcopy(base_model).cpu().eval()
    sd = m.state_dict()
    with torch.no_grad():
        for k, dw in deltas.items():
            if k in sd:
                sd[k].add_(dw.to(sd[k].dtype) * strength)
    m.load_state_dict(sd)
    return m


class TacticalSwingHead(nn.Module):
    """Action-conditioned auxiliary head predicting 1-turn board deltas (6) + 1-turn & 3-turn value swings (2)."""

    def __init__(self, d: int, act_dim: int = 32, n_targets: int = 8):
        super().__init__()
        self.act_emb = nn.Embedding(9, act_dim)
        self.net = nn.Sequential(
            nn.LayerNorm(d + act_dim),
            nn.Linear(d + act_dim, 256),
            nn.GELU(),
            nn.Linear(256, n_targets),
        )

    def forward(self, feat: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([feat.float(), self.act_emb(action.long())], dim=-1))


class ActionAdvHead(nn.Module):
    """Auxiliary head predicting counterfactual 2-ply action advantages `Q_search(s, a) - V_search(s)` for all 9 slots."""

    def __init__(self, d: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, 256),
            nn.GELU(),
            nn.Linear(256, 9),
        )

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        return self.net(feat.float())


@torch.no_grad()
def collect_good_play_data(
    parent: nn.Module,
    dev: torch.device,
    scfg: ExItSearchConfig,
    games: int,
    steps: int,
    seed: int,
    threads: int,
    scenario_frac: float = 0.25,
    eg_rescore: int = 10000,
    both_sides: bool = False,
) -> tuple[dict[str, torch.Tensor], dict]:
    """Play self-play games with 2-ply ExIt search, exact 1v1 endgame rescoring, and trajectory outcome tracking."""
    runner = ModelRunner(copy.deepcopy(parent), dev, dtype=torch.float32, max_batch=2048)
    searcher = BatchedExItSearcher(runner, scfg, seed=seed)
    env = pkrl.Env(games, threads, seed, TABLES, TEAMS, shares=SHARES, scenario_frac=scenario_frac)
    obs = env.reset()
    R = env.rows
    is_loxias = runner.is_loxias
    h = None if is_loxias else torch.zeros((R, runner.d), dtype=torch.float32, device=dev)
    gen = torch.Generator().manual_seed(seed + 5)

    bq_seq = torch.zeros((steps, R, 6), dtype=torch.float32)
    v_seq = torch.zeros((steps, R), dtype=torch.float32)
    valid_seq = torch.zeros((steps, R), dtype=torch.bool)
    first_seq = torch.zeros((steps, R), dtype=torch.bool)
    ended_seq = torch.zeros((steps, games), dtype=torch.bool)
    outcome_seq = torch.zeros((steps, games), dtype=torch.int8)
    eg_val_seq = torch.zeros((steps, R), dtype=torch.float32)
    eg_ok_seq = torch.zeros((steps, R), dtype=torch.bool)

    records = []
    for t in range(steps):
        valid = obs["valid"].bool()
        first = obs["first"].bool()
        valid_seq[t] = valid
        first_seq[t] = first
        bq_seq[t] = board_quantities(obs["ids"], obs["floats"])

        if eg_rescore > 0:
            eg_rows, eg_vals = env.rescore_1v1(64, eg_rescore)
            if eg_rows.numel() > 0:
                eg_val_seq[t, eg_rows] = eg_vals
                eg_ok_seq[t, eg_rows] = True

        rows = torch.nonzero(valid).reshape(-1)
        if rows.numel() == 0:
            obs = env.step(torch.zeros(R, dtype=torch.uint8))
            ended_seq[t] = obs["ended"].bool()
            outcome_seq[t] = obs["outcome"]
            continue

        rd = rows.to(dev)
        hp = None if is_loxias else torch.where(first[rows].to(dev)[:, None], torch.zeros_like(h[rd]), h[rd])
        lg, vv, hn = runner.forward(
            obs["ids"][rows], obs["floats"][rows], obs["legal"][rows],
            None if is_loxias else obs["events"][rows],
            None if is_loxias else obs["n_events"][rows],
            hp,
        )
        if not is_loxias:
            h[rd] = hn
        v_seq[t, rows] = vv.float().cpu()

        leg_d = obs["legal"][rows].bool().to(dev)
        pi_p_all = torch.softmax(lg.masked_fill(~leg_d, float("-inf")), -1)
        act_probs = pi_p_all.clone()

        sr_sel = torch.ones_like(rows, dtype=torch.bool) if both_sides else ((rows % 2) == 0)
        sr_in_rows = rows[sr_sel]
        sr_lookup: dict[int, tuple] = {}
        if sr_in_rows.numel() > 0:
            if scfg.particles:
                part_rows = torch.arange(R) if both_sides else torch.arange(0, R, 2)
                searcher.update_particles(env, obs, part_rows)
            out = searcher.search(env, obs, sr_in_rows, lg[sr_sel], vv[sr_sel], None if is_loxias else hn[sr_sel])
            act_probs[sr_sel] = out["policy"]
            sr_mask = out["searched"].cpu()
            if bool(sr_mask.any()):
                sr_idx = torch.nonzero(sr_sel).reshape(-1)[sr_mask]
                sr_rows = rows[sr_idx]
                sr_loc = torch.nonzero(sr_mask).reshape(-1).to(dev)
                if is_loxias:
                    _, val_lg = runner.model(obs["ids"][sr_rows].to(dev), obs["floats"][sr_rows].to(dev), obs["legal"][sr_rows].to(dev))
                else:
                    ev_s, nev_s = trim_events(obs["events"][sr_rows].to(dev), obs["n_events"][sr_rows].to(dev))
                    _, val_lg, _ = runner.model.step(
                        obs["ids"][sr_rows].to(dev), obs["floats"][sr_rows].to(dev),
                        ev_s, nev_s, obs["legal"][sr_rows].to(dev), hp[sr_idx.to(dev)],
                    )
                vp_sr = torch.softmax(val_lg.float(), -1).cpu()
                for k_i, r_idx in enumerate(sr_rows.tolist()):
                    loc_i = int(sr_loc[k_i])
                    in_r = int(sr_idx[k_i])
                    q_adv = (out["q"][loc_i] - out["value"][loc_i]).cpu()
                    a_par = int(lg[in_r].masked_fill(~leg_d[in_r], float("-inf")).argmax())
                    regret = float((out["q"][loc_i].masked_fill(~leg_d[in_r], -1e9).max() - out["q"][loc_i, a_par]).clamp_min(0.0))
                    sr_lookup[r_idx] = (
                        out["policy"][loc_i].cpu(),
                        pi_p_all[in_r].cpu(),
                        vp_sr[k_i],
                        q_adv,
                        regret,
                    )
                    if not is_loxias:
                        sr_lookup[r_idx] = (*sr_lookup[r_idx], hp[in_r].cpu(), hn[in_r].cpu())

        act = torch.zeros(R, dtype=torch.uint8)
        act[rows] = torch.multinomial(act_probs.cpu(), 1, generator=gen).squeeze(-1).to(torch.uint8)

        for r_idx, tup in sr_lookup.items():
            ev_r, nev_r = trim_events(obs["events"][r_idx : r_idx + 1], obs["n_events"][r_idx : r_idx + 1])
            if ev_r.shape[1] < 16:
                pad = torch.zeros((1, 16 - ev_r.shape[1], ev_r.shape[2]), dtype=ev_r.dtype)
                ev_r = torch.cat([ev_r, pad], dim=1)
            rec = {
                "t": t, "r": r_idx,
                "ids": obs["ids"][r_idx].clone(), "floats": obs["floats"][r_idx].clone(),
                "ev": ev_r.squeeze(0).clone(), "nev": nev_r.squeeze(0).clone(),
                "legal": obs["legal"][r_idx].clone(), "action": int(act[r_idx]),
                "pi_t": tup[0], "pi_p": tup[1], "v_p": tup[2], "q_adv": tup[3], "regret": tup[4],
            }
            if not is_loxias:
                rec["h_prev"] = tup[5]
                rec["h_new"] = tup[6]
            records.append(rec)

        obs = env.step(act)
        ended_seq[t] = obs["ended"].bool()
        outcome_seq[t] = obs["outcome"]

    env.close()

    # Precompute realized endgame outcome & steps-to-end backward pass
    term_probs = torch.zeros((steps, R, 3), dtype=torch.float32)
    term_dt = torch.full((steps, R), -1, dtype=torch.int32)
    cur_out = torch.zeros((games, 3), dtype=torch.float32)
    cur_has = torch.zeros(games, dtype=torch.bool)
    cur_t = torch.zeros(games, dtype=torch.int32)
    for t in range(steps - 1, -1, -1):
        end_t = ended_seq[t]
        if bool(end_t.any()):
            o = outcome_seq[t].float()
            cur_out[end_t, 0] = (o[end_t] > 0).float()
            cur_out[end_t, 1] = (o[end_t] < 0).float()
            cur_out[end_t, 2] = (o[end_t] == 0).float()
            cur_has[end_t] = True
            cur_t[end_t] = t
        for r in range(R):
            g = r // 2
            if cur_has[g]:
                if r % 2 == 0:
                    term_probs[t, r] = cur_out[g]
                else:
                    term_probs[t, r] = cur_out[g, [1, 0, 2]]
                term_dt[t, r] = cur_t[g] - t
        # Reset before previous game's boundary
        reset_g = first_seq[t, 0::2] | first_seq[t, 1::2]
        cur_has[reset_g] = False

    swing_tgts = torch.zeros((len(records), 8), dtype=torch.float32)
    swing_masks = torch.zeros(len(records), dtype=torch.float32)
    eg_tgts = torch.zeros((len(records), 3), dtype=torch.float32)
    eg_weights = torch.zeros(len(records), dtype=torch.float32)
    n_eg_1v1 = 0
    n_eg_out = 0

    for idx, rec in enumerate(records):
        t0, r = rec["t"], rec["r"]
        g = r // 2
        sign = 1.0 if (r % 2 == 0) else -1.0

        # Endgame winrate target: exact 1v1 Nash > nearby realized game outcome
        if eg_ok_seq[t0, r]:
            ev = float(eg_val_seq[t0, r].clamp(0.0, 1.0))
            eg_tgts[idx] = torch.tensor([ev, 1.0 - ev, 0.0])
            eg_weights[idx] = 2.0
            n_eg_1v1 += 1
        elif term_dt[t0, r] >= 0:
            dt_end = int(term_dt[t0, r])
            eg_tgts[idx] = term_probs[t0, r]
            eg_weights[idx] = math.exp(-dt_end / 12.0)
            n_eg_out += 1

        dv1 = dv3 = 0.0
        db1 = torch.zeros(6, dtype=torch.float32)
        got_1 = False
        v_cur = float(v_seq[t0, r])
        cur_bq = bq_seq[t0, r]
        gamma = 1.0
        for dt_step in range(1, 4):
            tk = t0 + dt_step
            if ended_seq[tk - 1, g]:
                term_v = float(outcome_seq[tk - 1, g]) * sign
                dv_step = term_v - v_cur
                if dt_step == 1:
                    dv1 = dv_step
                    got_1 = True
                dv3 += gamma * dv_step
                break
            if tk >= steps or first_seq[tk, r]:
                break
            if valid_seq[tk, r]:
                v_next = float(v_seq[tk, r])
                dv_step = v_next - v_cur
                if not got_1:
                    db1 = bq_seq[tk, r] - cur_bq
                    dv1 = dv_step
                    got_1 = True
                dv3 += gamma * dv_step
                v_cur = v_next
                gamma *= 0.7
        if got_1:
            swing_tgts[idx, :6] = db1
            swing_tgts[idx, 6] = dv1
            swing_tgts[idx, 7] = dv3
            swing_masks[idx] = 1.0

    data = {
        "ids": torch.stack([r["ids"] for r in records]),
        "floats": torch.stack([r["floats"] for r in records]),
        "events": torch.stack([r["ev"] for r in records]),
        "n_events": torch.stack([r["nev"] for r in records]),
        "legal": torch.stack([r["legal"] for r in records]),
        "action": torch.tensor([r["action"] for r in records], dtype=torch.long),
        "pi_t": torch.stack([r["pi_t"] for r in records]),
        "pi_p": torch.stack([r["pi_p"] for r in records]),
        "v_p": torch.stack([r["v_p"] for r in records]),
        "q_adv": torch.stack([r["q_adv"] for r in records]),
        "regret": torch.tensor([r["regret"] for r in records], dtype=torch.float32),
        "swing_tgt": swing_tgts,
        "swing_mask": swing_masks,
        "eg_tgt": eg_tgts,
        "eg_weight": eg_weights,
    }
    if not is_loxias:
        data["h_prev"] = torch.stack([r["h_prev"] for r in records])
        data["h_new"] = torch.stack([r["h_new"] for r in records])
    stats = dict(searcher.stats)
    stats["n_eg_1v1"] = n_eg_1v1
    stats["n_eg_out"] = n_eg_out
    return data, stats


def train_lora_direction(
    parent: nn.Module,
    data: dict[str, torch.Tensor],
    dev: torch.device,
    rank: int,
    alpha: float,
    epochs: int,
    bs: int,
    lr: float,
    regret_w: float,
    swing_w: float,
    qadv_w: float,
    eg_w: float,
    anchor_w: float,
    kl_dir: str,
    adapt_value: bool,
) -> tuple[dict[str, torch.Tensor], dict]:
    """Optimize LoRA + auxiliary heads on the Good-Gameplay objective and return LoRA weight deltas."""
    student = patch_mps_model(copy.deepcopy(parent).to(dev), dev)
    adapters = inject_lora(student, rank=rank, alpha=alpha, adapt_value=adapt_value)
    is_loxias = getattr(student.cfg, "arch", "") == "loxias"
    swing_head = TacticalSwingHead(student.cfg.d).to(dev)
    qadv_head = ActionAdvHead(student.cfg.d).to(dev)

    lora_params = [p for ad in adapters.values() for p in (ad.lora_A, ad.lora_B)]
    aux_params = list(swing_head.parameters()) + list(qadv_head.parameters())
    n_lora = sum(p.numel() for p in lora_params)
    n_total = sum(p.numel() for p in student.parameters())
    print(f"LoRA rank={rank} alpha={alpha}: {n_lora:,} trainable LoRA params ({100*n_lora/n_total:.2f}% of {n_total:,}) across {len(adapters)} layers", flush=True)

    opt = torch.optim.AdamW([
        {"params": lora_params, "lr": lr, "weight_decay": 1e-4},
        {"params": aux_params, "lr": lr * 3.0, "weight_decay": 1e-4},
    ])

    student.train()
    swing_head.train()
    qadv_head.train()
    N = data["ids"].shape[0]
    metrics = {}
    for ep in range(1, epochs + 1):
        perm = torch.randperm(N)
        acc = {"kl_sr": 0.0, "kl_pa": 0.0, "swing": 0.0, "qadv": 0.0, "eg": 0.0, "v": 0.0, "h": 0.0}
        steps_n = 0
        for s in range(0, N - bs + 1, bs):
            ix = perm[s : s + bs]
            ids = data["ids"][ix].to(dev)
            fl = data["floats"][ix].to(dev)
            leg = data["legal"][ix].to(dev)
            act = data["action"][ix].to(dev)
            pi_t = data["pi_t"][ix].to(dev)
            pi_p = data["pi_p"][ix].to(dev)
            v_p = data["v_p"][ix].to(dev)
            q_adv = data["q_adv"][ix].to(dev)
            regret = data["regret"][ix].to(dev)
            sw_t = data["swing_tgt"][ix].to(dev)
            sw_m = data["swing_mask"][ix].to(dev)
            eg_t = data["eg_tgt"][ix].to(dev)
            eg_wt = data["eg_weight"][ix].to(dev)

            if is_loxias:
                lg, val_lg, x = student(ids, fl, leg, features=True)
                hn = hn_ref = None
            else:
                ev, nev = trim_events(data["events"][ix].to(dev), data["n_events"][ix].to(dev))
                hp = data["h_prev"][ix].to(dev)
                hn_ref = data["h_new"][ix].to(dev)
                lg, val_lg, hn, x = student.step(ids, fl, ev, nev, leg, hp, features=True)
            feat = x[:, student.VAL_IDX]

            leg_b = leg > 0
            logp = torch.log_softmax(lg.float().masked_fill(~leg_b, float("-inf")), -1)
            logp_safe = torch.where(leg_b, logp, torch.zeros_like(logp))
            p_s = torch.where(leg_b, torch.softmax(lg.float().masked_fill(~leg_b, float("-inf")), -1), torch.zeros_like(logp))

            # Decision leverage weight: regret + KL divergence between search and parent
            kl_gap = torch.where(leg_b, pi_t * (pi_t.clamp_min(1e-12).log() - pi_p.clamp_min(1e-12).log()), torch.zeros_like(logp)).sum(-1)
            w_lev = 1.0 + regret_w * (kl_gap.clamp(0.0, 2.0) + 2.0 * regret.clamp(0.0, 0.5))
            w_lev = w_lev / w_lev.mean().clamp_min(1e-6)

            if kl_dir == "reverse":
                kl_sr_vec = torch.where(leg_b, p_s * (logp_safe - pi_t.clamp_min(1e-12).log()), torch.zeros_like(logp)).sum(-1)
            else:
                kl_sr_vec = torch.where(leg_b, pi_t * (pi_t.clamp_min(1e-12).log() - logp_safe), torch.zeros_like(logp)).sum(-1)
            kl_sr = (kl_sr_vec * w_lev).mean()
            kl_pa = torch.where(leg_b, pi_p * (pi_p.clamp_min(1e-12).log() - logp_safe), torch.zeros_like(logp)).sum(-1).mean()

            # Unbiased value preservation + exact 1v1 / realized endgame winrate supervision
            val_lp = torch.log_softmax(val_lg.float(), -1)
            v_ce = -(v_p * val_lp).sum(-1).mean()
            eg_ce_vec = -(eg_t * val_lp).sum(-1)
            eg_loss = (eg_ce_vec * eg_wt).sum() / eg_wt.sum().clamp_min(1.0)

            # Action-conditioned short-horizon tactical swing & counterfactual Q-advantage losses
            sw_pred = swing_head(feat, act)
            sw_err = F.smooth_l1_loss(sw_pred, sw_t, reduction="none").mean(-1)
            sw_loss = (sw_err * sw_m).sum() / sw_m.sum().clamp_min(1.0)

            qa_pred = qadv_head(feat)
            qa_err = F.smooth_l1_loss(qa_pred, q_adv, reduction="none")
            qa_loss = (qa_err * leg_b.float()).sum() / leg_b.float().sum().clamp_min(1.0)

            loss = kl_sr + anchor_w * kl_pa + swing_w * sw_loss + qadv_w * qa_loss + eg_w * eg_loss + 0.5 * v_ce
            if hn is not None and hn_ref is not None:
                h_mse = F.mse_loss(hn.float(), hn_ref)
                loss = loss + 0.2 * h_mse
                acc["h"] += float(h_mse.detach())

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(lora_params + aux_params, 1.0)
            opt.step()

            acc["kl_sr"] += float(kl_sr.detach())
            acc["kl_pa"] += float(kl_pa.detach())
            acc["swing"] += float(sw_loss.detach())
            acc["qadv"] += float(qa_loss.detach())
            acc["eg"] += float(eg_loss.detach())
            acc["v"] += float(v_ce.detach())
            steps_n += 1

        metrics = {k: v / max(steps_n, 1) for k, v in acc.items()}
        print(f"  epoch {ep}/{epochs}: kl_sr={metrics['kl_sr']:.4f} kl_pa={metrics['kl_pa']:.4f} "
              f"qadv={metrics['qadv']:.4f} swing={metrics['swing']:.4f} eg_ce={metrics['eg']:.4f} "
              f"v_ce={metrics['v']:.4f} h_mse={metrics['h']:.5f}", flush=True)

    return extract_lora_deltas(adapters, strength=1.0), metrics


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help="base SelfPlayModel or LoxiasModel checkpoint (.pt)")
    ap.add_argument("--out", default="/tmp/lora_good_play")
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--alpha", type=float, default=16.0)
    ap.add_argument("--collect-games", type=int, default=256)
    ap.add_argument("--collect-steps", type=int, default=90)
    ap.add_argument("--skip-prior", type=float, default=0.95)
    ap.add_argument("--scenario-frac", type=float, default=0.25)
    ap.add_argument("--eg-rescore", type=int, default=10000)
    ap.add_argument("--both-sides", action="store_true", help="search both P1 & P2 during collection")
    ap.add_argument("--save-data", default="", help="optional path to cache collected dataset (.pt)")
    ap.add_argument("--load-data", default="", help="optional cached dataset (.pt) to skip collection")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--regret-w", type=float, default=2.0)
    ap.add_argument("--swing-w", type=float, default=0.35)
    ap.add_argument("--qadv-w", type=float, default=0.50)
    ap.add_argument("--eg-w", type=float, default=0.50)
    ap.add_argument("--anchor-w", type=float, default=0.25)
    ap.add_argument("--kl-dir", choices=("reverse", "forward"), default="reverse")
    ap.add_argument("--no-adapt-value", action="store_true")
    ap.add_argument("--strengths", default="0.5,1.0,1.5", help="comma-separated LoRA merge strengths to evaluate")
    ap.add_argument("--eval-games", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=7200)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)
    threads = args.threads or available_cpus()

    parent = evalmod.load_selfplay(args.model, torch.device("cpu"))
    if args.load_data:
        saved = torch.load(args.load_data, map_location="cpu", weights_only=False)
        data, st = saved["data"], saved["stats"]
        print(f"Loaded {data['ids'].shape[0]:,} cached labels from {args.load_data}", flush=True)
    else:
        scfg = ExItSearchConfig(
            mode="expectimax", worlds=4, dice=1, k_own=4, k_opp=3, mass_own=0.98, mass_opp=0.96,
            cont_steps=1, whole_teams=False, skip_prior=args.skip_prior,
        )
        t0 = time.perf_counter()
        data, st = collect_good_play_data(
            parent, dev, scfg, args.collect_games, args.collect_steps, args.seed, threads,
            scenario_frac=args.scenario_frac, eg_rescore=args.eg_rescore, both_sides=args.both_sides,
        )
        N = data["ids"].shape[0]
        print(f"Collected {N:,} labels (swings={int(data['swing_mask'].sum()):,}, eg1v1={st['n_eg_1v1']:,}, "
              f"eg_outcomes={st['n_eg_out']:,}) in {time.perf_counter()-t0:.1f}s | "
              f"search flips={100*st['argmax_flips']/max(st['searched_decisions'],1):.1f}% "
              f"KL={st['kl_sum']/max(st['searched_decisions'],1):.3f}", flush=True)
        if args.save_data:
            torch.save({"data": data, "stats": st}, args.save_data)
            print(f"Saved dataset -> {args.save_data}", flush=True)

    deltas, metrics = train_lora_direction(
        parent, data, dev,
        rank=args.rank, alpha=args.alpha, epochs=args.epochs, bs=args.batch_size,
        lr=args.lr, regret_w=args.regret_w, swing_w=args.swing_w, qadv_w=args.qadv_w,
        eg_w=args.eg_w, anchor_w=args.anchor_w, kl_dir=args.kl_dir, adapt_value=not args.no_adapt_value,
    )

    lora_path = out / "lora_dir.pt"
    torch.save({
        "base_model": args.model, "cfg": asdict(parent.cfg),
        "rank": args.rank, "alpha": args.alpha, "deltas": deltas, "metrics": metrics,
    }, lora_path)
    print(f"Saved LoRA direction -> {lora_path}", flush=True)

    parent_p = evalmod.SelfPlayPlayer(patch_mps_model(copy.deepcopy(parent).to(dev).eval(), dev))
    w10k_p = evalmod.make_player(f"pv:{evalmod.REFERENCE}", dev)
    strengths = [float(s) for s in args.strengths.split(",") if s.strip()]
    for s in strengths:
        merged = apply_deltas_copy(parent, deltas, strength=s)
        m_path = out / f"merged_s{s:g}.pt"
        torch.save({"cfg": asdict(parent.cfg), "model": merged.state_dict()}, m_path)
        cand_p = evalmod.SelfPlayPlayer(patch_mps_model(merged.to(dev).eval(), dev))
        for temp in (1.0, 0.0):
            r = evalmod.play(
                cand_p, parent_p, games=args.eval_games, tables=TABLES, teams=TEAMS, shares=SHARES,
                threads=threads, seed=args.seed + 1000, temperature=temp, device=dev, amp=False,
            )
            print(f"  strength={s:g} vs parent (T={temp:g}, {r['games']}g): {100*r['score']:.1f}% +- {100*r['se']:.1f}% "
                  f"({r['wins']}-{r['losses']}-{r['ties']}, {r['seconds']}s)", flush=True)
        rw = evalmod.play(
            cand_p, w10k_p, games=args.eval_games, tables=TABLES, teams=TEAMS, shares=SHARES,
            threads=threads, seed=args.seed + 2000, temperature=1.0, device=dev, amp=False,
        )
        print(f"  strength={s:g} vs w10000 (T=1, {rw['games']}g): {100*rw['score']:.1f}% +- {100*rw['se']:.1f}% "
              f"({rw['wins']}-{rw['losses']}-{rw['ties']}, {rw['seconds']}s)", flush=True)


if __name__ == "__main__":
    main()
