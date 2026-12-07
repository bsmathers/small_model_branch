"""Stateless Muon PPO + Online 2-Ply ExIt + Good-Gameplay Auxiliary Trainer for v7 (LoxiasModel ~8.74M).

v7 upgrades over train_v65.py:
  1. Un-damped RL pacing (lr_max=4e-5, muon_lr_ratio=0.5, mmd_kl=0.012@0.9999, target_entropy=0.28) so
     updates stay active (KL ~0.001-0.004 instead of stalling at 0.0002) while preserving anti-oscillation.
  2. Continuous Online 2-Ply ExIt Ring Buffer (`ExItRingBuffer`, default 200k positions in CPU RAM, 0 VRAM):
     each iteration steps `exit_games x exit_turns` via `BatchedExItSearcher` (`exp_c1_w4s1`, zero-leak) in
     bf16/f32 and mixes `exit_bs=512` searched positions alongside PPO steps (`search_vcoef=0`: value head
     never sees optimistic search values).
  3. Regret-weighted reverse KL (`1 + regret_w * (kl_gap + 2*regret)`) concentrating updates on high-regret
     tactical mistakes where plain policy diverges from 2-ply lookahead.
  4. Good-Gameplay dense auxiliaries on global token `x[:, 0]` (training-only `ActionAdvHead` predicting 9-slot
     `Q_search - V_search`, and `TacticalSwingHead` predicting 1-turn `board_quantities` deltas + 1/3-turn
     value swings), keeping `LoxiasModel` checkpoints 100% standard and inference overhead at zero.

Usage:
    python selfplay/py/train_v7.py OUT_DIR --init PATH [options]
"""
from __future__ import annotations

import argparse
import faulthandler
import json
import os
import signal
import sys
import time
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
from lora_good_play import ActionAdvHead, TacticalSwingHead  # noqa: E402
from loxias_model import (  # noqa: E402
    LoxiasConfig,
    LoxiasModel,
    belief_loss_from_logits,
    belief_targets,
)
from model import PrivCritic, board_quantities, count_parameters, katago_targets  # noqa: E402
from muon import MuonAdamW, set_optimizer_lr, split_muon_param_groups  # noqa: E402
from train_selfplay import (  # noqa: E402
    NEG,
    GpuMonitor,
    cap_and_filter,
    load_optimizer,
    log,
    make_envs,
    targets,
)
from train_v5 import V5OpponentPool  # noqa: E402
from train_v65 import (  # noqa: E402
    StatelessCollectorV65,
    _act_forward,
    _act_forward_feat,
    flat_aux_step_v65,
    flat_ppo_step_v65,
    lr_schedule_v65,
    train_priv_critic_epochs,
)


class OptimisticPolicyHead(nn.Module):
    """KataGo-style auxiliary optimistic policy head over active move (2..5) & reserve switch (7..11) tokens."""

    def __init__(self, d: int):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.move_head = nn.Linear(d, 1)
        self.switch_head = nn.Linear(d, 1)
        nn.init.zeros_(self.move_head.weight)
        nn.init.zeros_(self.move_head.bias)
        nn.init.zeros_(self.switch_head.weight)
        nn.init.zeros_(self.switch_head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        return torch.cat([self.move_head(h[:, 2:6]).squeeze(-1), self.switch_head(h[:, 7:12]).squeeze(-1)], dim=-1)


class ExItRingBuffer:
    """CPU-resident ring buffer of searched ExIt policies, search values, Q-advantages, and tactical swings."""

    _KEYS = (
        "ids", "floats", "legal", "action", "pi_search", "pi_parent",
        "q_adv", "regret", "swing_tgt", "swing_mask", "v_search", "v_net",
    )

    def __init__(self, cap: int, n_ids: int, n_floats: int, n_slots: int):
        self.cap = int(cap)
        self.size = 0
        self.ptr = 0
        self.ids = torch.zeros((cap, n_ids), dtype=torch.int16)
        self.floats = torch.zeros((cap, n_floats), dtype=torch.float16)
        self.legal = torch.zeros((cap, n_slots), dtype=torch.uint8)
        self.action = torch.zeros((cap,), dtype=torch.long)
        self.pi_search = torch.zeros((cap, n_slots), dtype=torch.float32)
        self.pi_parent = torch.zeros((cap, n_slots), dtype=torch.float32)
        self.q_adv = torch.zeros((cap, n_slots), dtype=torch.float32)
        self.regret = torch.zeros((cap,), dtype=torch.float32)
        self.swing_tgt = torch.zeros((cap, 8), dtype=torch.float32)
        self.swing_mask = torch.zeros((cap,), dtype=torch.float32)
        self.v_search = torch.zeros((cap,), dtype=torch.float32)
        self.v_net = torch.zeros((cap,), dtype=torch.float32)

    def add_batch(self, batch: dict[str, torch.Tensor]) -> int:
        n = int(batch["ids"].shape[0])
        if n == 0:
            return 0
        # Allow callers omitting v_search/v_net (e.g. unit tests) to default cleanly to 0
        def _get(k: str) -> torch.Tensor:
            return batch[k] if k in batch else torch.zeros((n,), dtype=torch.float32)

        if n >= self.cap:
            for k in self._KEYS:
                getattr(self, k).copy_(_get(k)[-self.cap :])
            self.size = self.cap
            self.ptr = 0
            return n
        end = self.ptr + n
        if end <= self.cap:
            sl = slice(self.ptr, end)
            for k in self._KEYS:
                getattr(self, k)[sl].copy_(_get(k))
        else:
            k1 = self.cap - self.ptr
            k2 = n - k1
            for k in self._KEYS:
                dst = getattr(self, k)
                src = _get(k)
                dst[self.ptr :].copy_(src[:k1])
                dst[:k2].copy_(src[k1:])
        self.ptr = end % self.cap
        self.size = min(self.cap, self.size + n)
        return n

    def sample(self, n: int, device: torch.device) -> dict[str, torch.Tensor]:
        ix = torch.randint(0, self.size, (n,))
        return {k: getattr(self, k)[ix].to(device) for k in self._KEYS}

    def state_dict(self) -> dict:
        n = self.size
        out = {"size": n, "ptr": self.ptr}
        for k in self._KEYS:
            out[k] = getattr(self, k)[:n].clone()
        return out

    def load_state_dict(self, sd: dict) -> None:
        n = min(int(sd["size"]), self.cap)
        if n <= 0:
            return
        for k in self._KEYS:
            if k in sd:
                getattr(self, k)[:n].copy_(sd[k][:n])
        self.size = n
        self.ptr = int(sd["ptr"]) % self.cap


@torch.no_grad()
def collect_exit_batch(
    env: pkrl.Env,
    obs: dict[str, torch.Tensor],
    runner: ModelRunner,
    searcher: BatchedExItSearcher,
    steps: int,
    gen: torch.Generator,
    both_sides: bool = False,
    fast_searcher: BatchedExItSearcher | None = None,
    fast_frac: float = 0.0,
    rgsc_w: float = 0.0,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict]:
    """Step `env` for `steps` turns collecting searched ExIt policy, search values, Q-advantages, and tactical swings."""
    dev = runner.device
    R = env.rows
    G = env.n_games
    bq_seq = torch.zeros((steps, R, 6), dtype=torch.float32)
    v_seq = torch.zeros((steps, R), dtype=torch.float32)
    valid_seq = torch.zeros((steps, R), dtype=torch.bool)
    first_seq = torch.zeros((steps, R), dtype=torch.bool)
    ended_seq = torch.zeros((steps, G), dtype=torch.bool)
    outcome_seq = torch.zeros((steps, G), dtype=torch.int8)

    records = []
    searcher.reset_stats()
    if fast_searcher is not None:
        fast_searcher.reset_stats()
    p_rows = torch.arange(R, dtype=torch.long) if both_sides else torch.arange(0, R, 2, dtype=torch.long)
    for t in range(steps):
        if searcher.cfg.particles:
            searcher.update_particles(env, obs, p_rows)
        valid = obs["valid"].bool()
        first = obs["first"].bool()
        valid_seq[t] = valid
        first_seq[t] = first
        bq_seq[t] = board_quantities(obs["ids"], obs["floats"])

        rows = torch.nonzero(valid).reshape(-1)
        if rows.numel() == 0:
            obs = env.step(torch.zeros(R, dtype=torch.uint8))
            ended_seq[t] = obs["ended"].bool()
            outcome_seq[t] = obs["outcome"]
            continue

        if runner.qadv_head is not None and (rgsc_w > 0.0 or searcher.cfg.regret_warm_w > 0.0):
            lg, vv, qa_all = runner.forward_with_qadv(obs["ids"][rows], obs["floats"][rows], obs["legal"][rows])
        else:
            lg, vv, _ = runner.forward(obs["ids"][rows], obs["floats"][rows], obs["legal"][rows])
            qa_all = None
        v_seq[t, rows] = vv.float().cpu()
        leg_d = obs["legal"][rows].bool().to(dev)
        pi_p_all = torch.softmax(lg.masked_fill(~leg_d, float("-inf")), -1)
        act_probs = pi_p_all.clone()

        sr_sel_cpu = torch.ones_like(rows, dtype=torch.bool) if both_sides else ((rows % 2) == 0)
        sr_in = rows[sr_sel_cpu]
        sr_lookup: dict[int, tuple] = {}
        if sr_in.numel() > 0:
            sr_sel_d = sr_sel_cpu.to(dev)
            sr_idx_cpu = torch.nonzero(sr_sel_cpu).reshape(-1)
            sr_idx_d = sr_idx_cpu.to(dev)
            lg_sel = lg[sr_sel_d]
            vv_sel = vv[sr_sel_d]
            leg_sel = leg_d[sr_sel_d]
            pi_sel = pi_p_all[sr_sel_d]
            qa_sel = None if qa_all is None else qa_all[sr_sel_d]

            # KataGo Playout-Cap Randomization + Regret-Guided Search Control (RGSC):
            # Route highest-uncertainty/regret positions to deep `searcher` (stored in buffer),
            # and remaining `fast_frac` positions to `fast_searcher` (exploration only).
            if fast_searcher is not None and fast_frac > 0.0 and sr_in.numel() > 1:
                if rgsc_w > 0.0 and qa_sel is not None:
                    top1 = pi_sel.max(-1).values
                    qa_m = qa_sel.masked_fill(~leg_sel, -1e9)
                    qa_exp = (pi_sel * qa_sel.masked_fill(~leg_sel, 0.0)).sum(-1)
                    reg_est = (qa_m.max(-1).values - qa_exp).clamp_min(0.0)
                    prio = (1.0 - top1) + rgsc_w * reg_est
                else:
                    prio = torch.rand(int(sr_in.numel()), generator=gen).to(dev)
                n_deep = max(1, int(round(int(sr_in.numel()) * (1.0 - fast_frac))))
                order = torch.argsort(prio, descending=True)
                deep_sub = order[:n_deep]
                fast_sub = order[n_deep:]
                deep_sub_cpu = deep_sub.cpu()
                fast_sub_cpu = fast_sub.cpu()
                if fast_sub.numel() > 0:
                    f_out = fast_searcher.search(
                        env, obs, sr_in[fast_sub_cpu],
                        lg_sel[fast_sub], vv_sel[fast_sub],
                        q_adv_hint=None if qa_sel is None else qa_sel[fast_sub],
                    )
                    act_probs[sr_idx_d[fast_sub]] = f_out["policy"]
                deep_sr_in = sr_in[deep_sub_cpu]
                deep_lg = lg_sel[deep_sub]
                deep_vv = vv_sel[deep_sub]
                deep_qa = None if qa_sel is None else qa_sel[deep_sub]
                deep_idx_d = sr_idx_d[deep_sub]
                deep_idx_cpu = sr_idx_cpu[deep_sub_cpu]
            else:
                deep_sr_in = sr_in
                deep_lg = lg_sel
                deep_vv = vv_sel
                deep_qa = qa_sel
                deep_idx_d = sr_idx_d
                deep_idx_cpu = sr_idx_cpu

            out = searcher.search(env, obs, deep_sr_in, deep_lg, deep_vv, q_adv_hint=deep_qa)
            act_probs[deep_idx_d] = out["policy"]
            sr_mask = out["searched"].cpu()
            if bool(sr_mask.any()):
                sr_idx = deep_idx_cpu[sr_mask]
                sr_loc = torch.nonzero(sr_mask).reshape(-1).to(dev)
                for k_i, r_idx in enumerate(rows[sr_idx].tolist()):
                    loc_i = int(sr_loc[k_i])
                    in_r = int(sr_idx[k_i])
                    q_adv = (out["q"][loc_i] - out["value"][loc_i]).cpu()
                    a_par = int(lg[in_r].masked_fill(~leg_d[in_r], float("-inf")).argmax())
                    regret = float((out["q"][loc_i].masked_fill(~leg_d[in_r], -1e9).max() - out["q"][loc_i, a_par]).clamp_min(0.0))
                    sr_lookup[r_idx] = (
                        out["policy"][loc_i].cpu(), pi_p_all[in_r].cpu(), q_adv, regret,
                        float(out["value"][loc_i]), float(vv[in_r]),
                    )

        act = torch.zeros(R, dtype=torch.uint8)
        act[rows] = torch.multinomial(act_probs.cpu(), 1, generator=gen).squeeze(-1).to(torch.uint8)

        for r_idx, tup in sr_lookup.items():
            records.append({
                "t": t, "r": r_idx,
                "ids": obs["ids"][r_idx].clone(),
                "floats": obs["floats"][r_idx].half().clone(),
                "legal": obs["legal"][r_idx].clone(),
                "action": int(act[r_idx]),
                "pi_search": tup[0], "pi_parent": tup[1], "q_adv": tup[2], "regret": tup[3],
                "v_search": tup[4], "v_net": tup[5],
            })

        obs = env.step(act)
        ended_seq[t] = obs["ended"].bool()
        outcome_seq[t] = obs["outcome"]

    if not records:
        return {}, obs, dict(searcher.stats)

    swing_tgts = torch.zeros((len(records), 8), dtype=torch.float32)
    swing_masks = torch.zeros(len(records), dtype=torch.float32)
    for idx, rec in enumerate(records):
        t0, r = rec["t"], rec["r"]
        g = r // 2
        sign = 1.0 if (r % 2 == 0) else -1.0
        dv1 = dv3 = 0.0
        db1 = torch.zeros(6, dtype=torch.float32)
        got_1 = False
        v_cur = float(v_seq[t0, r])
        cur_bq = bq_seq[t0, r]
        gamma = 1.0
        for dt_step in range(1, 4):
            tk = t0 + dt_step
            if ended_seq[tk - 1, g]:
                dv_step = float(outcome_seq[tk - 1, g]) * sign - v_cur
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

    batch = {
        "ids": torch.stack([r["ids"] for r in records]),
        "floats": torch.stack([r["floats"] for r in records]),
        "legal": torch.stack([r["legal"] for r in records]),
        "action": torch.tensor([r["action"] for r in records], dtype=torch.long),
        "pi_search": torch.stack([r["pi_search"] for r in records]),
        "pi_parent": torch.stack([r["pi_parent"] for r in records]),
        "q_adv": torch.stack([r["q_adv"] for r in records]),
        "regret": torch.tensor([r["regret"] for r in records], dtype=torch.float32),
        "swing_tgt": swing_tgts,
        "swing_mask": swing_masks,
        "v_search": torch.tensor([r["v_search"] for r in records], dtype=torch.float32),
        "v_net": torch.tensor([r["v_net"] for r in records], dtype=torch.float32),
    }
    return batch, obs, dict(searcher.stats)


def flat_exit_step_v7(
    model: LoxiasModel,
    qadv_head: ActionAdvHead,
    swing_head: TacticalSwingHead,
    opt_head: OptimisticPolicyHead,
    ids, floats, legal_u8, action, pi_search, pi_parent, q_adv, regret, swing_tgt, swing_mask,
    v_search, v_net,
    amp: bool,
    exit_kl_dir: str,
    exit_weight: float,
    regret_w: float,
    qadv_w: float,
    swing_w: float,
    anchor_w: float,
    exit_vcoef: float,
    val_surprise_w: float,
    opt_w: float,
):
    """Compiled ExIt distillation (policy + optional search-value + surprise weighting + Good-Gameplay + Optimistic heads)."""
    with torch.autocast(ids.device.type, dtype=torch.bfloat16, enabled=amp):
        logits, val_logits, x = model(ids, floats.float(), legal_u8, features=True)
    logits_f = logits.float()
    feat = x[:, model.VAL_IDX].float()
    legal = legal_u8 > 0
    logp = torch.log_softmax(logits_f.masked_fill(~legal, NEG), -1)
    p = logp.exp().masked_fill(~legal, 0.0)

    lp_t = pi_search.clamp_min(1e-12).log()
    lp_p = pi_parent.clamp_min(1e-12).log()
    kl_gap = (pi_search * (lp_t - lp_p)).masked_fill(~legal, 0.0).sum(-1)
    w_lev = 1.0 + regret_w * (kl_gap.clamp(0.0, 2.0) + 2.0 * regret.clamp(0.0, 0.5))
    w_lev = w_lev / w_lev.mean().clamp_min(1e-6)

    if exit_kl_dir == "forward":
        kl_sr_vec = (pi_search * (lp_t - logp)).masked_fill(~legal, 0.0).sum(-1)
    else:
        kl_sr_vec = (p * (logp - lp_t)).masked_fill(~legal, 0.0).sum(-1)
    kl_sr = (kl_sr_vec * w_lev).mean()
    kl_pa = (pi_parent * (lp_p - logp)).masked_fill(~legal, 0.0).sum(-1).mean()

    qa_pred = qadv_head(feat)
    qa_err = F.smooth_l1_loss(qa_pred, q_adv, reduction="none")
    qa_loss = (qa_err * legal.float()).sum() / legal.float().sum().clamp_min(1.0)

    sw_pred = swing_head(feat, action)
    sw_err = F.smooth_l1_loss(sw_pred, swing_tgt, reduction="none").mean(-1)
    sw_loss = (sw_err * swing_mask).sum() / swing_mask.sum().clamp_min(1.0)

    # Search-backed value target + surprise weighting (AlphaZero / KataGo)
    p_win = 0.5 * (v_search.clamp(-1.0, 1.0) + 1.0)
    v_tgt = torch.stack([p_win, 1.0 - p_win, torch.zeros_like(p_win)], dim=-1)
    v_lp = torch.log_softmax(val_logits.float(), -1)
    v_ce_vec = -(v_tgt * v_lp).sum(-1)
    v_surp = 1.0 + val_surprise_w * (v_search - v_net).abs().clamp(0.0, 2.0)
    v_surp = v_surp / v_surp.mean().clamp_min(1e-6)
    ex_v_loss = (v_ce_vec * v_surp).mean()

    # KataGo Optimistic Policy Head: upweight positions where search beats net value
    opt_lg = opt_head(x.float()).masked_fill(~legal, NEG)
    opt_lp = torch.log_softmax(opt_lg, -1)
    opt_surp_w = torch.where(v_search > v_net + 0.03, 1.0, 0.15)
    opt_kl = ((pi_search * (lp_t - opt_lp)).masked_fill(~legal, 0.0).sum(-1) * opt_surp_w).mean()

    loss = (
        exit_weight * (kl_sr + anchor_w * kl_pa)
        + exit_vcoef * ex_v_loss
        + qadv_w * qa_loss
        + swing_w * sw_loss
        + opt_w * opt_kl
    )
    return loss, kl_sr.detach(), qa_loss.detach(), sw_loss.detach(), ex_v_loss.detach()


def main() -> None:
    faulthandler.enable()
    if hasattr(signal, "SIGUSR1"):
        faulthandler.register(signal.SIGUSR1, all_threads=True)

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    root = Path(__file__).resolve().parents[2]
    ap.add_argument("--init", default=None, help="initial v6.5/v6 LoxiasModel checkpoint")
    ap.add_argument("--tables", default=str(root / "selfplay" / "data" / "tables"))
    ap.add_argument("--teams-a", default=str(root / "selfplay" / "teams" / "superpool" / "gen1ou"))
    ap.add_argument("--teams-b", default=str(root / "selfplay" / "data" / "teams" / "hl_05_26" / "gen1ou"))
    ap.add_argument("--teams-c", default=str(root / "selfplay" / "teams" / "strong_teams2" / "gen1ou"))
    ap.add_argument("--shares", default="1,1,1")
    # Rollout & batching
    ap.add_argument("--games", type=int, default=4096)
    ap.add_argument("--turns", type=int, default=32)
    ap.add_argument("--batch-size", type=int, default=4096)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--lanes", type=int, default=2)
    ap.add_argument("--iterations", type=int, default=1_000_000)
    # Architecture defaults (~8.74M v6.5/v7 LoxiasModel)
    ap.add_argument("--width", type=int, default=320)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--ff", type=int, default=896)
    ap.add_argument("--emb", type=int, default=32)
    ap.add_argument("--no-pair-bias", action="store_true")
    ap.add_argument("--no-last-token", action="store_true")
    ap.add_argument("--no-qk-norm", action="store_true")
    ap.add_argument("--no-belief-input", action="store_true")
    ap.add_argument("--belief-layer", type=int, default=3)
    ap.add_argument("--belief-mix-start", type=float, default=0.0)
    ap.add_argument("--belief-mix-end", type=float, default=0.0)
    ap.add_argument("--belief-mix-iters", type=int, default=200)
    ap.add_argument("--softcap", type=float, default=30.0)
    # Scenarios + 1v1 rescore + early resignation
    ap.add_argument("--scenario-frac", type=float, default=0.15)
    ap.add_argument("--eg-rescore", type=int, default=10000)
    ap.add_argument("--ovo-per-step", type=int, default=32)
    ap.add_argument("--resign-thresh", type=float, default=0.03)
    ap.add_argument("--resign-streak", type=int, default=2)
    ap.add_argument("--resign-cal-frac", type=float, default=0.10)
    ap.add_argument("--resign-min-turn", type=int, default=6)
    # Un-damped v7 RL defaults
    ap.add_argument("--optimizer", choices=("muon", "adamw"), default="muon")
    ap.add_argument("--muon-lr-ratio", type=float, default=0.5)
    ap.add_argument("--muon-momentum", type=float, default=0.95)
    ap.add_argument("--fused-adam", choices=("auto", "on", "off"), default="auto")
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--lr-schedule", choices=("wsd", "cosine", "ataraxos"), default="wsd")
    ap.add_argument("--lr-max", type=float, default=4e-5)
    ap.add_argument("--lr-min", type=float, default=3e-6)
    ap.add_argument("--lr-warmup-iters", type=int, default=100)
    ap.add_argument("--lr-total-decisions", type=float, default=10e9)
    ap.add_argument("--cooldown-from", type=int, default=0)
    ap.add_argument("--cooldown-iters", type=int, default=800)
    ap.add_argument("--cooldown-shape", choices=("sqrt", "cosine"), default="sqrt")
    ap.add_argument("--cooldown-save-every", type=int, default=50)
    ap.add_argument("--stop-after-cooldown", action="store_true")
    ap.add_argument("--lr-scale", type=float, default=1.0)
    ap.add_argument("--lr-mult-max", type=float, default=1.0)
    ap.add_argument("--target-kl", type=float, default=0.01)
    ap.add_argument("--kl-early-stop", type=float, default=2.0)
    # PPO/SPO & aux losses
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
    ap.add_argument("--priv-critic", action="store_true", default=False)
    ap.add_argument("--no-priv-critic", action="store_false", dest="priv_critic")
    ap.add_argument("--critic-warmup", type=int, default=50)
    ap.add_argument("--critic-epochs", type=int, default=2)
    ap.add_argument("--critic-lr", type=float, default=3e-4)
    ap.add_argument("--critic-act-dropout", type=float, default=0.1)
    ap.add_argument("--aux-every", type=int, default=0)
    ap.add_argument("--aux-clone-kl", type=float, default=1.0)
    # Anti-cycling magnet & entropy
    ap.add_argument("--anchor-iters", type=int, default=200)
    ap.add_argument("--anchor-start", type=float, default=0.5)
    ap.add_argument("--anchor-end", type=float, default=0.005)
    ap.add_argument("--mmd-kl", type=float, default=0.012)
    ap.add_argument("--mmd-ema", type=float, default=0.9999)
    ap.add_argument("--magnet-scale", type=float, default=0.5)
    ap.add_argument("--target-entropy", type=float, default=0.28)
    # PFSP league
    ap.add_argument("--pool-frac", type=float, default=0.40)
    ap.add_argument("--pool-size", type=int, default=24)
    ap.add_argument("--pool-every", type=int, default=100)
    ap.add_argument("--pool-switch-every", type=int, default=0)
    ap.add_argument("--pool-anchor", action="append", default=[])
    # v7 Online ExIt + Good-Gameplay Auxiliary parameters
    ap.add_argument("--exit-games", type=int, default=64, help="concurrent games for online 2-ply ExIt collection (0=off)")
    ap.add_argument("--exit-turns", type=int, default=8, help="search collection steps per iteration")
    ap.add_argument("--exit-every", type=int, default=1, help="collect fresh ExIt labels every N iterations")
    ap.add_argument("--exit-cap", type=int, default=200_000, help="CPU ring buffer capacity")
    ap.add_argument("--exit-bs", type=int, default=512, help="ExIt minibatch size mixed per PPO step")
    ap.add_argument("--exit-skip-prior", type=float, default=0.95)
    ap.add_argument("--exit-scenario-frac", type=float, default=0.20)
    ap.add_argument("--exit-both-sides", action="store_true")
    ap.add_argument("--exit-kl", choices=("reverse", "forward"), default="reverse")
    ap.add_argument("--exit-weight", type=float, default=0.25)
    ap.add_argument("--exit-regret-w", type=float, default=2.0)
    ap.add_argument("--exit-qadv-w", type=float, default=0.15)
    ap.add_argument("--exit-swing-w", type=float, default=0.10)
    ap.add_argument("--exit-anchor-w", type=float, default=0.05)
    # ExIt Search Candidate & Target/Budget upgrades (Sections 3-5)
    ap.add_argument("--exit-mode", choices=("expectimax", "nash", "gumbel", "gumbel_eq", "beam2", "puct", "ataraxos"), default="expectimax")
    ap.add_argument("--exit-worlds", type=int, default=4)
    ap.add_argument("--exit-dice", type=int, default=1)
    ap.add_argument("--exit-dice-adaptive", type=int, default=0)
    ap.add_argument("--exit-dice-var-thresh", type=float, default=0.12)
    ap.add_argument("--exit-eb-shrink", type=float, default=0.0)
    ap.add_argument("--exit-cont-steps", type=int, default=1)
    ap.add_argument("--exit-tau", type=float, default=0.08)
    ap.add_argument("--exit-whole-teams", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--exit-puct-sims", type=int, default=32)
    ap.add_argument("--exit-puct-forced-k", type=float, default=0.0)
    ap.add_argument("--exit-puct-prune", action="store_true")
    ap.add_argument("--exit-puct-select", choices=("ucb", "mmd"), default="ucb")
    ap.add_argument("--exit-gumbel-sims", type=int, default=16)
    ap.add_argument("--exit-gumbel-m", type=int, default=4)
    ap.add_argument("--exit-ata-root", choices=("paired", "matrix", "iter", "halve"), default="paired")
    ap.add_argument("--exit-ata-depth", type=int, default=4)
    ap.add_argument("--exit-ata-val-mode", choices=("leaf", "tail", "all_post1", "td"), default="leaf")
    ap.add_argument("--exit-ata-beta", type=float, default=0.04)
    ap.add_argument("--exit-ata-alpha", type=float, default=0.004)
    ap.add_argument("--exit-belief-world-w", type=float, default=0.0)
    ap.add_argument("--exit-roll-temp", type=float, default=1.0)
    ap.add_argument("--exit-roll-temp-hi", type=float, default=0.0)
    ap.add_argument("--exit-score-util-w", type=float, default=0.0)
    ap.add_argument("--exit-score-util-scale", type=float, default=0.25)
    ap.add_argument("--exit-regret-warm", type=float, default=0.0)
    ap.add_argument("--exit-particles", action="store_true")
    ap.add_argument("--exit-vcoef", type=float, default=0.0, help="Value CE weight against V_search")
    ap.add_argument("--exit-val-surprise-w", type=float, default=1.0, help="Weight on |V_search - V_net| in search value loss")
    ap.add_argument("--exit-fast-frac", type=float, default=0.0, help="Playout-cap fast search fraction (exploration only)")
    ap.add_argument("--exit-fast-worlds", type=int, default=2)
    ap.add_argument("--exit-rgsc-w", type=float, default=0.0, help="Regret-Guided Search Control routing weight")
    ap.add_argument("--exit-opt-w", type=float, default=0.0, help="KataGo OptimisticPolicyHead loss weight")
    ap.add_argument("--exit-opt-mix", type=float, default=0.0, help="Search prior mix weight from OptimisticPolicyHead")
    # EMA, eval, infra
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--ema-extra", default="0.9999")
    ap.add_argument("--eval-opponent", action="append", default=[])
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--eval-games", type=int, default=2000)
    ap.add_argument("--eval-seed", type=int, default=12345)
    ap.add_argument("--save-every", type=int, default=200)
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
        cfg = LoxiasConfig(**{
            **init_ck["cfg"],
            "oppact_head": init_ck["cfg"].get("oppact_head", False) or args.oppact_weight > 0,
            "katago_heads": init_ck["cfg"].get("katago_heads", False) or args.katago_weight > 0,
            "belief_heads": init_ck["cfg"].get("belief_heads", False) or args.belief_weight > 0 or want_belin,
            "belief_input": want_belin,
            "belief_layer": init_ck["cfg"].get("belief_layer", args.belief_layer),
            "softcap": want_softcap,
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
        )

    model = LoxiasModel(cfg).to(device)
    model.value_trunk_scale = args.value_trunk_scale
    if init_ck is not None:
        missing, unexpected = model.load_state_dict(init_ck.get("ema") or init_ck["model"], strict=False)
        if missing or unexpected:
            log(out, f"loaded --init {args.init} (new keys: {len(missing)}, ignored: {len(unexpected)})")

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

    priv_critic, critic_opt = None, None
    if args.priv_critic:
        priv_critic = PrivCritic(cfg).to(device)
        critic_opt = torch.optim.AdamW(priv_critic.parameters(), lr=args.critic_lr, weight_decay=args.weight_decay)

    # Training-only v7 Good-Gameplay auxiliary heads (not stored in LoxiasModel state_dict)
    use_exit = args.exit_games > 0 and args.exit_turns > 0
    qadv_head = ActionAdvHead(cfg.d).to(device) if use_exit else None
    swing_head = TacticalSwingHead(cfg.d).to(device) if use_exit else None
    opt_head = OptimisticPolicyHead(cfg.d).to(device) if use_exit else None
    aux_params = (
        list(qadv_head.parameters()) + list(swing_head.parameters()) + list(opt_head.parameters())
        if use_exit else []
    )
    aux_opt = (
        torch.optim.AdamW(aux_params, lr=3e-4, weight_decay=args.weight_decay)
        if use_exit else None
    )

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

    state = {
        "iteration": 0, "seen": 0, "games": 0,
        "lr_mult": 1.0, "magnet_mult": 1.0, "ema_extra_steps": 0, "critic_iters": 0,
        "resign_total": 0, "resign_sp_ended": 0, "cal_would": 0, "cal_fp": 0,
        "eg_rescored_total": 0, "exit_collected": 0,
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
        if use_exit and "v7_aux" in ck:
            qadv_head.load_state_dict(ck["v7_aux"]["qadv"])
            swing_head.load_state_dict(ck["v7_aux"]["swing"])
            if "opt_head" in ck["v7_aux"]:
                opt_head.load_state_dict(ck["v7_aux"]["opt_head"])
            try:
                aux_opt.load_state_dict(ck["v7_aux"]["opt"])
            except Exception:  # noqa: BLE001
                pass
        opt_loaded = load_optimizer(opt, ck["opt"], opt_params)
        state = ck["state"]
        for k_, v_ in (("games", 0), ("magnet_mult", 1.0), ("ema_extra_steps", 0), ("critic_iters", 0),
                       ("resign_total", 0), ("resign_sp_ended", 0), ("cal_would", 0), ("cal_fp", 0),
                       ("eg_rescored_total", 0), ("exit_collected", 0)):
            state.setdefault(k_, v_)
        state["lr_mult"] = min(float(state.get("lr_mult", 1.0)), args.lr_mult_max)
        log(out, f"resumed train_v7 at iter {state['iteration']} ({state['seen']:,} dec, {state['games']:,} games)"
                 + ("" if opt_loaded else "; fresh optimizer moments"))

    use_compile = args.compile == "on" or (args.compile == "auto" and device.type == "cuda")
    step_fn = flat_ppo_step_v65
    aux_fn = flat_aux_step_v65
    act_fn = _act_forward
    act_feat_fn = _act_forward_feat
    ref_fn = _act_forward
    exit_step_fn = flat_exit_step_v7
    if use_compile:
        try:
            step_fn = torch.compile(flat_ppo_step_v65, dynamic=False)
            aux_fn = torch.compile(flat_aux_step_v65, dynamic=False)
            act_fn = torch.compile(_act_forward, dynamic=False)
            act_feat_fn = torch.compile(_act_forward_feat, dynamic=False)
            ref_fn = torch.compile(_act_forward, dynamic=False)
            exit_step_fn = torch.compile(flat_exit_step_v7, dynamic=False)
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
        act_fn=act_fn, act_feat_fn=act_feat_fn,
        collect_priv=(cfg.belief_heads or cfg.belief_input or args.priv_critic),
        use_critic=args.priv_critic,
        double_buffer=False,
        eg_rescore=args.eg_rescore, ovo_per_step=args.ovo_per_step,
        resign_thresh=args.resign_thresh, resign_streak=args.resign_streak,
        resign_cal_frac=args.resign_cal_frac, resign_min_turn=args.resign_min_turn,
        seed=args.seed,
    )

    exit_env = exit_obs = exit_runner = exit_searcher = fast_exit_searcher = exit_buf = exit_model = exit_gen = None
    if use_exit:
        exit_env = pkrl.Env(
            args.exit_games, min(threads, 16), args.seed + 99, args.tables, team_dirs,
            shares=team_shares, max_turns=args.max_turns, pin=False, scenario_frac=args.exit_scenario_frac,
        )
        exit_obs = exit_env.reset()
        exit_dt = torch.bfloat16 if device.type == "cuda" else torch.float32
        exit_model = LoxiasModel(cfg).to(device=device, dtype=exit_dt).eval().requires_grad_(False)
        exit_runner = ModelRunner(
            exit_model, device, dtype=exit_dt, max_batch=2048,
            score_util_w=args.exit_score_util_w, score_util_scale=args.exit_score_util_scale,
            qadv_head=qadv_head, opt_head=opt_head, opt_mix=args.exit_opt_mix,
        )
        scfg = ExItSearchConfig(
            mode=args.exit_mode, worlds=args.exit_worlds, dice=args.exit_dice,
            k_own=4, k_opp=3, mass_own=0.98, mass_opp=0.96,
            cont_steps=args.exit_cont_steps, tau=args.exit_tau,
            whole_teams=args.exit_whole_teams, skip_prior=args.exit_skip_prior,
            particles=args.exit_particles,
            puct_sims=args.exit_puct_sims, puct_select=args.exit_puct_select,
            puct_forced_k=args.exit_puct_forced_k, puct_prune_target=args.exit_puct_prune,
            gumbel_sims=args.exit_gumbel_sims, gumbel_m=args.exit_gumbel_m,
            dice_adaptive=args.exit_dice_adaptive, dice_var_thresh=args.exit_dice_var_thresh,
            eb_shrink=args.exit_eb_shrink, ata_eb_shrink=args.exit_eb_shrink,
            ata_root=args.exit_ata_root, ata_depth=args.exit_ata_depth, ata_val_mode=args.exit_ata_val_mode,
            ata_beta=args.exit_ata_beta, ata_alpha=args.exit_ata_alpha, belief_world_w=args.exit_belief_world_w,
            roll_temp=args.exit_roll_temp, roll_temp_hi=args.exit_roll_temp_hi,
            score_util_w=args.exit_score_util_w, score_util_scale=args.exit_score_util_scale,
            regret_warm_w=args.exit_regret_warm,
        )
        exit_searcher = BatchedExItSearcher(exit_runner, scfg, seed=args.seed + 199)
        if args.exit_fast_frac > 0.0:
            fast_cfg = ExItSearchConfig(
                mode="expectimax", worlds=max(1, args.exit_fast_worlds), dice=1,
                k_own=4, k_opp=3, cont_steps=0, whole_teams=args.exit_whole_teams,
                skip_prior=args.exit_skip_prior,
                score_util_w=args.exit_score_util_w, score_util_scale=args.exit_score_util_scale,
            )
            fast_exit_searcher = BatchedExItSearcher(exit_runner, fast_cfg, seed=args.seed + 251)
        exit_buf = ExItRingBuffer(args.exit_cap, envs[0].IDS, envs[0].FLOATS, envs[0].SLOTS)
        if ck is not None and "exit_buf" in ck:
            exit_buf.load_state_dict(ck["exit_buf"])
        exit_gen = torch.Generator().manual_seed(args.seed + 299)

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
        if use_exit:
            payload["v7_aux"] = {
                "qadv": qadv_head.state_dict(),
                "swing": swing_head.state_dict(),
                "opt_head": opt_head.state_dict(),
                "opt": aux_opt.state_dict(),
            }
            payload["exit_buf"] = exit_buf.state_dict()
        torch.save(payload, latest.with_suffix(".tmp"))
        os.replace(latest.with_suffix(".tmp"), latest)

    m_params, e_params = list(model.parameters()), list(ema.parameters())
    ema_extra_params = {d_: list(m_.parameters()) for d_, m_ in ema_extra.items()}
    val_head_ids = {id(p) for p in model.value_head.parameters()}
    for nm in ("oppact", "katago_own", "katago_opp", "katago_margin", "belief_species", "belief_moves"):
        if hasattr(model, nm):
            val_head_ids |= {id(p) for p in getattr(model, nm).parameters()}

    gen = torch.Generator(device=device).manual_seed(args.seed)
    critic_gen = torch.Generator(device=device).manual_seed(args.seed + 29)
    ext_names = [e["name"] for e in pool.externals] if pool is not None else []
    share_fmt = "/".join(f"{100 * s:.1f}%" for s in team_shares)
    cd_str = f"cd={args.cooldown_from}+{args.cooldown_iters}({args.cooldown_shape})" if args.cooldown_from > 0 else "plateau"
    ex_str = (
        f"{args.exit_mode}_w{args.exit_worlds}s{args.exit_dice}"
        f"({args.exit_games}x{args.exit_turns},bs={args.exit_bs},w={args.exit_weight:g},vc={args.exit_vcoef:g},{args.exit_kl})"
        if use_exit else "off"
    )
    log(out, f"train_v7: LoxiasModel {count_parameters(model):,} params (d={cfg.d} L={cfg.layers} ff={cfg.ff} "
             f"belin={cfg.belief_input}@{cfg.belief_layer} softcap={cfg.softcap:g}); opt={args.optimizer}(r={args.muon_lr_ratio:g}) "
             f"sched={args.lr_schedule}({cd_str}) lr={args.lr_max:g} mmd={args.mmd_kl:g}@{args.mmd_ema:g} ent={args.target_entropy:g} "
             f"exit={ex_str} pool={args.pool_frac:g}(n={args.pool_size},ext={ext_names}) "
             f"teams={pool_sz}({share_fmt}); {args.games}x{args.turns} on {device} ({threads}t)")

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

            # Online 2-ply ExIt label collection from current EMA policy (zero-leak)
            t_ex0 = time.time()
            ex_added, ex_flips = 0, 0
            if use_exit and it > args.value_warmup and (it % max(args.exit_every, 1) == 0):
                with torch.no_grad():
                    for p_s, p_e in zip(exit_model.parameters(), ema.parameters()):
                        p_s.copy_(p_e.to(p_s.dtype))
                ex_batch, exit_obs, ex_st = collect_exit_batch(
                    exit_env, exit_obs, exit_runner, exit_searcher,
                    args.exit_turns, exit_gen, both_sides=args.exit_both_sides,
                    fast_searcher=fast_exit_searcher, fast_frac=args.exit_fast_frac, rgsc_w=args.exit_rgsc_w,
                )
                if ex_batch:
                    ex_added = exit_buf.add_batch(ex_batch)
                    ex_flips = int(ex_st.get("argmax_flips", 0))
                    state["exit_collected"] += ex_added
            t_ex = time.time() - t_ex0

            run_res, sp_end, cal_w, cal_fp = rstats
            state["resign_total"] += run_res
            state["resign_sp_ended"] += sp_end
            state["cal_would"] += cal_w
            state["cal_fp"] += cal_fp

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
            ended_kt = b["ended"] & ~b["resigned"]
            kt = katago_targets(b["ids"], b["floats"], b["valid"], b["first"], ended_kt, b["outcome"]) if (args.katago_weight > 0 and cfg.katago_heads) else None

            v = b["valid"]
            n_dec = int(v.sum())
            if n_dec == 0:
                continue
            f_ids, f_fl, f_leg = b["ids"][v], b["floats"][v], b["legal"][v]
            f_frc, f_act, f_lp = b["forced"][v], b["action"][v], b["logp"][v]
            f_adv, f_tgt_v, f_tgt_c, f_keep, f_opp = adv[v], tgt_v[v], tgt_c[v], keep[v], b["oppact"][v]
            if collector.collect_priv:
                f_pid, f_pfl = b["priv_ids"][v], b["priv_floats"][v]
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
                ref_kl_w, ref_net, ref_tag = 0.0, None, "off"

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

            if args.belief_mix_iters > 0 and cfg.belief_input and args.belief_mix_start > args.belief_mix_end:
                bm_prog = min(1.0, max(0.0, (it - 1) / args.belief_mix_iters))
                bel_mix = args.belief_mix_start + (args.belief_mix_end - args.belief_mix_start) * bm_prog
            else:
                bel_mix = args.belief_mix_end if cfg.belief_input else 0.0

            t1 = time.time()
            perm0 = torch.randperm(n_dec, device=device)
            model.train()
            if use_exit:
                qadv_head.train()
                swing_head.train()
                opt_head.train()
            zero = torch.zeros((), device=device)
            t_magnet = torch.tensor(magnet, dtype=torch.float32, device=device)
            t_pol_w = torch.tensor(0.0 if warm else 1.0, dtype=torch.float32, device=device)
            t_ref_kl = torch.tensor(ref_kl_w, dtype=torch.float32, device=device)
            t_bel_mix = torch.tensor(bel_mix, dtype=torch.float32, device=device)
            sums = {k: zero for k in ("loss", "vce", "clip", "kl", "ent", "ref_kl", "opp", "kt", "bel", "ex_kl", "ex_qa", "ex_sw", "ex_v", "skipped")}
            ran_steps = 0
            early_stopped = False
            n_epochs = max(1, int(args.epochs))
            can_exit_train = use_exit and (not warm) and (exit_buf.size >= args.exit_bs) and (args.exit_weight > 0)

            for ep in range(n_epochs):
                perm = perm0 if ep == 0 else torch.randperm(n_dec, device=device)
                for s in range(n_steps_ep):
                    ran_steps += 1
                    opt.zero_grad(set_to_none=True)
                    if aux_opt is not None:
                        aux_opt.zero_grad(set_to_none=True)
                    parts = min(args.accum, n_micro - s * args.accum)
                    if parts <= 0:
                        ran_steps -= 1
                        break
                    step_loss = st_kl = st_vce = st_clip = st_ent = st_ref = st_opp = st_kt = st_bel = zero
                    for j in range(parts):
                        m_idx = s * args.accum + j
                        ix = perm[m_idx * bs : (m_idx + 1) * bs]
                        mb_lp_cur = f_lp[ix]
                        if ref_net is not None and not warm:
                            with torch.no_grad():
                                rl, _ = ref_fn(ref_net, f_ids[ix], f_fl[ix].float(), f_leg[ix], amp)
                                ref_lp = torch.log_softmax(rl.float().masked_fill(f_leg[ix] == 0, NEG), -1).clamp_min(NEG)
                        else:
                            ref_lp = mb_lp_cur.float()
                        loss_p, vce_p, clp_p, kl_p, ent_p, ref_p, opp_p, kt_p, bel_p = step_fn(
                            model, f_ids[ix], f_fl[ix], f_leg[ix], f_act[ix], f_lp[ix], mb_lp_cur, f_adv[ix], f_tgt_v[ix],
                            f_keep[ix], f_opp[ix], f_pid[ix], f_pfl[ix], ref_lp,
                            f_ko[ix], f_kom[ix], f_kp[ix], f_kpm[ix], f_km[ix], f_kok[ix],
                            amp, use_spo, args.clip, args.kl_behavior, t_magnet,
                            t_pol_w, args.value_weight, args.value_all,
                            args.oppact_weight, args.katago_weight, args.belief_weight,
                            t_ref_kl, t_bel_mix,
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

                    ex_kl_s = ex_qa_s = ex_sw_s = ex_v_s = zero
                    if can_exit_train:
                        eb = exit_buf.sample(args.exit_bs, device)
                        ex_loss, ex_kl_s, ex_qa_s, ex_sw_s, ex_v_s = exit_step_fn(
                            model, qadv_head, swing_head, opt_head,
                            eb["ids"], eb["floats"], eb["legal"], eb["action"],
                            eb["pi_search"], eb["pi_parent"], eb["q_adv"], eb["regret"],
                            eb["swing_tgt"], eb["swing_mask"], eb["v_search"], eb["v_net"],
                            amp, args.exit_kl, args.exit_weight, args.exit_regret_w,
                            args.exit_qadv_w, args.exit_swing_w, args.exit_anchor_w,
                            args.exit_vcoef, args.exit_val_surprise_w, args.exit_opt_w,
                        )
                        ex_loss.backward()
                        step_loss = step_loss + ex_loss.detach()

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
                    if can_exit_train and aux_opt is not None and not bool(bad):
                        torch.nn.utils.clip_grad_norm_(aux_params, 1.0)
                        aux_opt.step()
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
                    sums["ex_kl"] = sums["ex_kl"] + torch.where(ok, ex_kl_s, zero)
                    sums["ex_qa"] = sums["ex_qa"] + torch.where(ok, ex_qa_s, zero)
                    sums["ex_sw"] = sums["ex_sw"] + torch.where(ok, ex_sw_s, zero)
                    sums["ex_v"] = sums["ex_v"] + torch.where(ok, ex_v_s, zero)
                    sums["skipped"] = sums["skipped"] + bad.float()
                    if not warm and args.kl_early_stop > 0 and (s + 1 < n_steps_ep or ep + 1 < n_epochs):
                        if float(st_kl) > args.kl_early_stop * args.target_kl:
                            early_stopped = True
                            break
                if early_stopped:
                    break

            with torch.no_grad():
                ns = min(bs, used)
                si = perm0[:ns]
                lg_a, _ = ref_fn(model, f_ids[si], f_fl[si].float(), f_leg[si], amp)
                leg_s = f_leg[si] > 0
                lp_a = torch.log_softmax(lg_a.float().masked_fill(~leg_s, NEG), -1)
                p_a = lp_a.exp().masked_fill(~leg_s, 0.0)
                ref_s = f_lp[si].float()
                kl_iter = float(((p_a * (lp_a - ref_s)).masked_fill(~leg_s, 0.0).sum(-1) * (~f_frc[si]).float()).sum()
                                / (~f_frc[si]).float().sum().clamp_min(1.0))

            crit_ce = 0.0
            if priv_critic is not None:
                crit_ce = train_priv_critic_epochs(
                    priv_critic, critic_opt, b["feat"][v], f_pid, f_pfl, f_opp, f_tgt_c,
                    cfg.n_oppact, epochs=args.critic_epochs, batch_size=min(4096, n_dec),
                    act_dropout=args.critic_act_dropout, grad_clip=1.0, gen=critic_gen,
                )
                state["critic_iters"] += 1

            t_tr = time.time() - t1
            sums = {k: float(v_) for k, v_ in sums.items()}
            steps = max(ran_steps - int(sums["skipped"]), 1)

            kl_step = sums["kl"] / steps
            kl_ctrl = max(kl_iter, 0.5 * kl_step)
            if not warm:
                if kl_ctrl > 2.0 * args.target_kl or early_stopped:
                    state["lr_mult"] = max(0.05, state["lr_mult"] / 1.5)
                elif (not in_cooldown) and kl_ctrl < 0.5 * args.target_kl:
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
            ex_note = (f" | exit(+{ex_added}/fl={ex_flips}, buf={exit_buf.size:,}, "
                       f"kl={sums['ex_kl'] / steps:.4f} ev={sums['ex_v'] / steps:.4f} qa={sums['ex_qa'] / steps:.4f} sw={sums['ex_sw'] / steps:.4f}, {t_ex:.1f}s)") if use_exit else ""
            res_note = ""
            if args.resign_thresh > 0.0:
                r_rate = 100.0 * run_res / max(sp_end, 1)
                fp_rate = 100.0 * state["cal_fp"] / max(state["cal_would"], 1)
                res_note = f" | res {r_rate:.1f}%(fp {fp_rate:.2f}%/{state['cal_would']})"
            cd_tag = "[CD]" if in_cooldown else ""
            log(out, f"iter {it}{cd_tag} dec {n_dec:,} (kept {int(f_keep.sum()):,}, x{adv_scale:.3f}) games {games_it:,} ({gps:,.0f} g/s, {dps:,.0f} dec/s) | "
                     f"loss {sums['loss'] / steps:.4f} vce {sums['vce'] / steps:.4f} ent {sums['ent'] / steps:.3f} "
                     f"clip {sums['clip'] / steps:.3f} KL(s) {kl_step:.4f} KL(i) {kl_iter:.4f} | "
                     f"{ref_tag}({ref_kl_w:.3f}) {sums['ref_kl'] / steps:.4f} opp {sums['opp'] / steps:.4f} "
                     f"kt {sums['kt'] / steps:.4f} bel {sums['bel'] / steps:.4f} eg1v1 {eg_count} | "
                     f"lr {lr:.2e} (x{lr_mult_used:.2f}) mag {magnet:.4f} steps {steps}{'!' if early_stopped else ''} | "
                     f"act {t_act:.1f}s tr {t_tr:.1f}s mem {mem:.1f}GiB{ex_note}{res_note}{pool_note}")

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
        save_latest()
        collector.close()
        if exit_env is not None:
            exit_env.close()


if __name__ == "__main__":
    main()
