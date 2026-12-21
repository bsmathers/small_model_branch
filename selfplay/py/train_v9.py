"""v9 PPO Trainer: Diversity-Preserving, Search-Ready Stateless Muon PPO on libpkrl.

Implements the 7-part v9 training recipe on top of the Ataraxos-style stateless LoxiasModel PPO loop:
  1. PPO Core + Random Game Temperature:
     - Terminal win/loss/tie rewards (gamma = 1), standard GAE critic.
     - Per-game random temperature T_g ~ Uniform(0.7, 1.8) applied consistently to sampling and the
       temperature-matched PPO ratio so ratio = 1 at step 0 while preventing opponent-temperature overfitting.
  2. League Matchmaking (40 / 40 / 20):
     - 40% uniform historical opponents (pool slot 1)
     - 40% exploitability-prioritized (PFSP) opponents (pool slot 2)
     - 20% latest self-play
     All three slices run simultaneously every iteration with static lane row indices for torch.compile.
  3. Normalized Entropy Floor:
     - Minibatch-average normalized entropy hinge excluding forced decisions (~forced & n_legal > 1):
         L_H = lambda * max(0, 0.25 - E_s[ H(pi_s) / log(|A_s|) ])
  4. Opponent Dropout:
     - In 20% of games, add per-decision Gaussian noise N(0, sigma^2) to the opponent's policy logits.
  5. Auxiliary Monte Carlo Search Critic:
     - Separate `mc_value_head` on LoxiasModel trained with pure Monte Carlo terminal returns (lam = 1,
       with stop-grad EMA boundary bootstrap only for unfinished chunk tails to avoid survival-length bias).
     - In 20% of games, both sides play at temperature 3.0 for 4..10 turns, then resume ordinary play;
       the T=3 random prefix turns are excluded from training while the post-random continuation turns
       train both the MC value head and the PPO policy head.
  6. Multistep EMA Value Consistency:
     - Maintains an EMA target critic and adds on ordinary continuation segments:
         L_cons = E_{t,k}[ (V_theta(s_t) - sg[V_EMA(s_{t+k})])^2 ],  k ~ Uniform({1, 2, 4})
       using exact terminal outcomes whenever the game ends within k steps (zero cross-episode bleed).
  7. Persistent Opponent Policy-Head Parameter Noise:
     - At the start of each game, perturbs the opponent's policy-head linear weights (move_head, switch_head)
       with small persistent per-game Gaussian noise via vectorized einsum on GPU.

Usage:
    python selfplay/py/train_v9.py OUT_DIR [--init PATH] [options]
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import faulthandler
import gc
import json
import math
import os
import signal
import sys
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
    hl_gauss_targets,
    opp_action_slot_targets,
    upgrade_policy_state_dict_to_mole,
    zero_init_policy_mlp_residual,
)
from model import count_parameters, katago_step_loss, katago_targets, trim_events  # noqa: E402
from muon import MuonAdamW, set_optimizer_lr, split_muon_param_groups  # noqa: E402
from train_selfplay import (  # noqa: E402
    NEG,
    GpuMonitor,
    cap_and_filter,
    load_optimizer,
    log,
    make_envs,
    oppact_classes,
    targets,
)
from train_v5 import V5OpponentPool  # noqa: E402
from train_v65 import _LaneWorker, lr_schedule_v65  # noqa: E402


# --------------------------------------------------------------------------- #
# Compiled / Eager Inference Helpers
# --------------------------------------------------------------------------- #

def _act_forward(model: LoxiasModel, ids: torch.Tensor, floats: torch.Tensor, legal: torch.Tensor, amp: bool):
    with torch.autocast(ids.device.type, dtype=torch.bfloat16, enabled=amp):
        return model(ids, floats.bfloat16() if amp else floats, legal)


def _act_forward_q(model: LoxiasModel, ids: torch.Tensor, floats: torch.Tensor, legal: torch.Tensor, amp: bool):
    with torch.autocast(ids.device.type, dtype=torch.bfloat16, enabled=amp):
        logits, value, x = model(ids, floats.bfloat16() if amp else floats, legal, features=True)
        q_logits = model.sarsa_q_all(x, v_wdl=value)
        return logits, value, q_logits


def _act_forward_merged_q(
    model: LoxiasModel,
    ids: torch.Tensor,
    floats: torch.Tensor,
    legal: torch.Tensor,
    dW_mv: torch.Tensor,
    db_mv: torch.Tensor,
    dW_sw: torch.Tensor,
    db_sw: torch.Tensor,
    amp: bool,
):
    """Single fused forward for learner + noisy self-play opponent rows (zeros on learner slice -> bit-exact, 1 fewer pass/turn)."""
    with torch.autocast(ids.device.type, dtype=torch.bfloat16, enabled=amp):
        logits, value, x = model(
            ids, floats.bfloat16() if amp else floats, legal,
            features=True, policy_noise=(dW_mv, db_mv, dW_sw, db_sw),
        )
        q_logits = model.sarsa_q_all(x, v_wdl=value)
        return logits, value, q_logits


def _act_forward_merged(
    model: LoxiasModel,
    ids: torch.Tensor,
    floats: torch.Tensor,
    legal: torch.Tensor,
    dW_mv: torch.Tensor,
    db_mv: torch.Tensor,
    dW_sw: torch.Tensor,
    db_sw: torch.Tensor,
    amp: bool,
):
    """Single fused forward for learner + noisy self-play opponent rows without SARSA Q."""
    with torch.autocast(ids.device.type, dtype=torch.bfloat16, enabled=amp):
        return model(
            ids, floats.bfloat16() if amp else floats, legal,
            policy_noise=(dW_mv, db_mv, dW_sw, db_sw),
        )


def _extract_critic_feats(model: LoxiasModel, ids: torch.Tensor, floats: torch.Tensor, amp: bool):
    """Compiled detached trunk feature extractor for decoupled critic/Q minibatch passes."""
    with torch.autocast(ids.device.type, dtype=torch.bfloat16, enabled=amp):
        fl_in = floats.bfloat16() if amp else floats.float()
        i_s, x_s, ab_s, meta_s = model._encode_tokens(ids, fl_in)
        xp_s, xv_s, _ = model._run_trunk(i_s, x_s, ab_s, meta_s)
        vin_s, _, _, _ = model._side_pool(xv_s, meta_s["own_alive_b"], meta_s["opp_alive_rev_b"], meta_s["opp_act_norm"])
        _, oact_s, _, _ = model._side_pool(xp_s, meta_s["own_alive_b"], meta_s["opp_alive_rev_b"], meta_s["opp_act_norm"])
    return xp_s, vin_s, oact_s, meta_s["opp_act_norm"]


def _act_policy_only(model: LoxiasModel, ids: torch.Tensor, floats: torch.Tensor, legal: torch.Tensor, amp: bool):
    with torch.autocast(ids.device.type, dtype=torch.bfloat16, enabled=amp):
        return model(ids, floats.bfloat16() if amp else floats, legal, policy_only=True)


def _act_policy_noisy(
    model: LoxiasModel,
    ids: torch.Tensor,
    floats: torch.Tensor,
    legal: torch.Tensor,
    dW_mv: torch.Tensor,
    db_mv: torch.Tensor,
    dW_sw: torch.Tensor,
    db_sw: torch.Tensor,
    amp: bool,
):
    with torch.autocast(ids.device.type, dtype=torch.bfloat16, enabled=amp):
        return model(
            ids,
            floats.bfloat16() if amp else floats,
            legal,
            policy_only=True,
            policy_noise=(dW_mv, db_mv, dW_sw, db_sw),
        )


def _ref_logp_forward(model: LoxiasModel, ids: torch.Tensor, floats: torch.Tensor, legal: torch.Tensor, amp: bool) -> torch.Tensor:
    with torch.autocast(ids.device.type, dtype=torch.bfloat16, enabled=amp):
        rl, _ = model(ids, floats.bfloat16() if amp else floats.float(), legal, policy_only=True)
    return torch.log_softmax(rl.float().masked_fill(legal == 0, NEG), -1).clamp_min(NEG)


def _ema_values_forward(
    ema_model: LoxiasModel,
    ids: torch.Tensor,
    floats: torch.Tensor,
    legal: torch.Tensor,
    amp: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (val_scalar [B] in [-1, 1], mc_probs [B, 3] averaged over MC ensemble heads) from EMA critic (CLS-only last layer)."""
    with torch.autocast(ids.device.type, dtype=torch.bfloat16, enabled=amp):
        fl_in = floats.bfloat16() if amp else floats.float()
        if ema_model.has_mc_value():
            val_logits, mc_logits = ema_model.forward_value(ids, fl_in, legal, include_mc=True)
            mc_probs = torch.softmax(mc_logits.float(), dim=-1).mean(dim=1)  # [B, 3]
        else:
            val_logits = ema_model.forward_value(ids, fl_in, legal, include_mc=False)
            mc_probs = torch.softmax(val_logits.float(), dim=-1)
    v_probs = torch.softmax(val_logits.float(), -1)
    v_scalar = v_probs[:, 0] - v_probs[:, 1]
    return v_scalar, mc_probs


def _ema_values_priv_forward(
    ema_model: LoxiasModel,
    ids: torch.Tensor,
    floats: torch.Tensor,
    legal: torch.Tensor,
    priv_ids: torch.Tensor,
    priv_floats: torch.Tensor,
    amp: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single fused val_layer=4 compiled EMA pass returning (v_scalar [B], mc_probs [B,3], priv_probs [B,3]).
    Eliminates duplicate 122k-row trunk pass when --use-priv-gae is enabled."""
    with torch.autocast(ids.device.type, dtype=torch.bfloat16, enabled=amp):
        fl_in = floats.bfloat16() if amp else floats.float()
        i_p, x_p, ab_p, m_p = ema_model._encode_tokens(ids, fl_in)
        _, xv_p, _ = ema_model._run_trunk(i_p, x_p, ab_p, m_p, cls_only_last=True)
        v_in = xv_p if xv_p.ndim == 2 else ema_model._side_pool(xv_p, m_p["own_alive_b"], m_p["opp_alive_rev_b"], m_p["opp_act_norm"])[0]
        val_logits, _ = ema_model.value_from_global(v_in)
        if ema_model.has_mc_value():
            mc_logits = ema_model.mc_value_from_global(v_in)
            mc_probs = torch.softmax(mc_logits.float(), dim=-1).mean(dim=1)
        else:
            mc_probs = torch.softmax(val_logits.float(), dim=-1)
        priv_logits = ema_model.priv_value_logits(v_in, priv_ids, priv_floats)
    v_probs = torch.softmax(val_logits.float(), -1)
    v_scalar = v_probs[:, 0] - v_probs[:, 1]
    priv_probs = torch.softmax(priv_logits.float(), -1)
    return v_scalar, mc_probs, priv_probs


@torch.no_grad()
def solve_matrix_nash(
    Q: torch.Tensor,
    m_own: torch.Tensor,
    m_opp: torch.Tensor,
    iters: int = 16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized Regret Matching+ solver returning (x_nash [M,Ko], y_nash [M,Kp], v_nash [M]) for [M,Ko,Kp] payoffs."""
    M, Ko, Kp = Q.shape
    dev = Q.device
    mo = m_own.float()  # [M, Ko]
    mp = m_opp.float()  # [M, Kp]
    x = mo / mo.sum(dim=-1, keepdim=True).clamp_min(1.0)
    y = mp / mp.sum(dim=-1, keepdim=True).clamp_min(1.0)
    r_x = torch.zeros(M, Ko, dtype=torch.float32, device=dev)
    r_y = torch.zeros(M, Kp, dtype=torch.float32, device=dev)
    x_sum = torch.zeros_like(x)
    y_sum = torch.zeros_like(y)
    # Linear weighting (t) gives rapid RM+ convergence in 16 steps
    for t in range(1, iters + 1):
        u_own = torch.bmm(Q, y.unsqueeze(-1)).squeeze(-1)  # [M, Ko]
        v_cur = (x * u_own).sum(dim=-1, keepdim=True)      # [M, 1]
        r_x = (r_x + (u_own - v_cur)).clamp_min(0.0) * mo
        sx = r_x.sum(dim=-1, keepdim=True)
        x = torch.where(sx > 1e-12, r_x / sx.clamp_min(1e-12), mo / mo.sum(dim=-1, keepdim=True).clamp_min(1.0))

        u_opp = torch.bmm(x.unsqueeze(1), Q).squeeze(1)    # [M, Kp] (own payoff; opp minimizes)
        v_cur2 = (y * u_opp).sum(dim=-1, keepdim=True)     # [M, 1]
        r_y = (r_y + (v_cur2 - u_opp)).clamp_min(0.0) * mp
        sy = r_y.sum(dim=-1, keepdim=True)
        y = torch.where(sy > 1e-12, r_y / sy.clamp_min(1e-12), mp / mp.sum(dim=-1, keepdim=True).clamp_min(1.0))

        w = float(t)
        x_sum = x_sum + w * x
        y_sum = y_sum + w * y
    x_avg = x_sum / x_sum.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    y_avg = y_sum / y_sum.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    v_eq = torch.bmm(torch.bmm(x_avg.unsqueeze(1), Q), y_avg.unsqueeze(-1)).squeeze(-1).squeeze(-1)
    return x_avg, y_avg, v_eq


@torch.no_grad()
def solve_matrix_nash_value(
    Q: torch.Tensor,
    m_own: torch.Tensor,
    m_opp: torch.Tensor,
    iters: int = 16,
) -> torch.Tensor:
    """Vectorized Regret Matching+ solver returning exact 1-ply zero-sum Nash value [M] for [M, Ko, Kp] payoffs."""
    _, _, v_eq = solve_matrix_nash(Q, m_own, m_opp, iters=iters)
    return v_eq


@torch.no_grad()
def solve_matrix_qre_blend(
    Q: torch.Tensor,
    p0: torch.Tensor,
    q0: torch.Tensor,
    m_own: torch.Tensor,
    m_opp: torch.Tensor,
    alpha: float = 0.40,
    value_scale: float = 50.0,
    iters: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """1-ply QRE-blend solver matching exit_search.py's validated qre_blend operator (+32 Elo vs base).

    Blends opponent model y_eff = (1 - alpha) * q0 + alpha * y_nash, computes expected action values ux = Q @ y_eff,
    and outputs prior-anchored improved policy x_qre and backed-up value v_qre = x_qre . ux.
    """
    _, y_nash, _ = solve_matrix_nash(Q, m_own, m_opp, iters=iters)
    mo = m_own.float()
    mp = m_opp.float()
    q0n = q0.float() * mp
    q0n = q0n / q0n.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    y_eff = ((1.0 - float(alpha)) * q0n + float(alpha) * y_nash) * mp
    y_eff = y_eff / y_eff.sum(dim=-1, keepdim=True).clamp_min(1e-12)

    ux = torch.bmm(Q, y_eff.unsqueeze(-1)).squeeze(-1)  # [M, Ko]
    p0n = p0.float() * mo
    p0n = p0n / p0n.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    v_base = (p0n * ux).sum(dim=-1, keepdim=True)
    z = (p0n.clamp_min(1e-6).log() + (0.5 * float(value_scale)) * (ux - v_base)).masked_fill(~m_own, float("-inf"))
    x = torch.softmax(z, dim=-1).nan_to_num(0.0) * mo
    x = x / x.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    v_qre = (x * ux).sum(dim=-1)
    return x, v_qre


# --------------------------------------------------------------------------- #
# Item 2: League Opponent Pool (Uniform Historical + PFSP Exploitability)
# --------------------------------------------------------------------------- #

class LeagueOpponentPool(V5OpponentPool):
    """Historical + Hall-of-Fame + external opponent pool supporting uniform and PFSP sampling."""

    def __init__(self, out_dir: Path, max_size: int = 16, seed: int = 0, hof_size: int = 0, pin_initial: bool = True):
        super().__init__(out_dir, max_size=max_size, seed=seed)
        self.hof_size = max(0, int(hof_size))
        self.pin_initial = bool(pin_initial)

    def prune(self, min_iter: int = 0, max_size: int | None = None) -> int:
        """Drop stale early snapshots (< min_iter) and enforce max_size (keeping newest/hardest)."""
        before = len(self.entries)
        if min_iter > 0 and self.entries:
            kept = [e for e in self.entries if int(e["iter"]) >= int(min_iter)]
            if not kept:
                kept = [max(self.entries, key=lambda e: int(e["iter"]))]
            dropped_paths = {e["path"] for e in self.entries} - {e["path"] for e in kept}
            for p in dropped_paths:
                self._cache.pop(p, None)
            self.entries = kept
        lim = int(max_size) if max_size is not None else self.max_size
        if lim > 0 and len(self.entries) > lim:
            keep_recent = min(lim, max(4, (lim - min(self.hof_size, lim)) // 2))
            recent = self.entries[-keep_recent:]
            older = self.entries[:-keep_recent]
            rem = lim - len(recent)
            if rem > 0 and older:
                older_sorted = sorted(older, key=lambda e: (float(e["wr"]), -int(e["iter"])))
                kept_older = sorted(older_sorted[:rem], key=lambda e: int(e["iter"]))
                kept = kept_older + recent
            else:
                kept = recent
            dropped_paths = {e["path"] for e in self.entries} - {e["path"] for e in kept}
            for p in dropped_paths:
                self._cache.pop(p, None)
            self.entries = kept
        return before - len(self.entries)

    def add(self, it: int, ema_model: LoxiasModel) -> None:
        if self.hof_size <= 0:
            super().add(it, ema_model)
            return
        path = self.dir / f"snap_{it}.pt"
        sd = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}
        torch.save(sd, path.with_suffix(".tmp"))
        os.replace(path.with_suffix(".tmp"), path)
        self._cache[str(path)] = sd
        self.entries.append({"iter": int(it), "path": str(path), "wr": 0.5, "games": 0})
        if len(self.entries) > self.max_size:
            keep_recent = max(4, min(12, max(1, (self.max_size - self.hof_size) // 2)))
            hi = len(self.entries) - keep_recent
            lo = 1 if self.pin_initial else 0
            protected = ({0} if self.pin_initial else set()) | set(range(max(lo, hi), len(self.entries)))
            # Protect top-hof_size hardest interior snapshots (lowest learner WR with >= 500 games)
            rated = [k for k in range(lo, max(lo, hi)) if self.entries[k]["games"] >= 500]
            rated.sort(key=lambda k: float(self.entries[k]["wr"]))
            for k in rated[:self.hof_size]:
                protected.add(k)
            cands = [k for k in range(lo, max(lo, hi)) if k not in protected]
            if not cands:
                cands = [k for k in range(lo, len(self.entries) - 1)]
            # Drop candidate with highest learner WR (easiest) or smallest log-span when unrated
            best_k, best_score = cands[0], -1e9
            for k in cands:
                prev_it = self.entries[k - 1]["iter"] if k > 0 else max(0, self.entries[k]["iter"] - 50)
                span = math.log((self.entries[k + 1]["iter"] + 100.0) / (prev_it + 100.0))
                sc = float(self.entries[k]["wr"]) - 0.15 * span
                if sc > best_score:
                    best_score, best_k = sc, k
            dropped = self.entries.pop(best_k)
            self._cache.pop(dropped["path"], None)

    def _load_entry_into(self, entry: dict, target_model: LoxiasModel):
        """Load `entry` into `target_model` if compatible LoxiasModel, else return external player."""
        if entry.get("external"):
            pl = entry["player"]
            mdl = getattr(pl, "model", None)
            if mdl is not None and type(mdl) is type(target_model) and mdl.cfg == target_model.cfg:
                with torch.no_grad():
                    torch._foreach_copy_(list(target_model.parameters()), list(mdl.parameters()))
                return None
            return pl
        p = entry["path"]
        sd = self._cache.get(p)
        if sd is None:
            sd = torch.load(p, map_location="cpu", weights_only=True)
            self._cache[p] = sd
        target_model.load_state_dict(sd, strict=False)
        return None

    def _eligible_entries(self, wr_cap: float = 1.0, min_games: int = 1000) -> list[dict]:
        """Return Elo-gated self-snapshots (dropping trivial wr > wr_cap snapshots) + all externals."""
        if wr_cap < 1.0 and self.entries:
            kept = [e for e in self.entries if (e["games"] < min_games) or (float(e["wr"]) <= wr_cap)]
            if not kept:
                # If learner beats all snapshots > wr_cap, keep the hardest half (lowest learner wr)
                ranked = sorted(self.entries, key=lambda e: float(e["wr"]))
                kept = ranked[:max(1, (len(ranked) + 1) // 2)]
            return kept + self.externals
        return self.entries + self.externals

    def sample_uniform(self, target_model: LoxiasModel, wr_cap: float = 1.0, min_games: int = 1000):
        """Sample uniformly across Elo-gated historical snapshots (dropping trivial wr > wr_cap snapshots) + all externals."""
        cand = self._eligible_entries(wr_cap=wr_cap, min_games=min_games)
        assert cand, "LeagueOpponentPool is empty"
        idx = int(torch.randint(0, len(cand), (1,), generator=self.gen).item())
        e = cand[idx]
        ext_player = self._load_entry_into(e, target_model)
        return e, ext_player

    def sample_pfsp(self, target_model: LoxiasModel, power: float = 2.0, eps: float = 0.01, wr_cap: float = 1.0, min_games: int = 1000):
        """Sample prioritized by exploitability over Elo-gated snapshots: weight = (1 - learner_wr)^power + eps."""
        cand = self._eligible_entries(wr_cap=wr_cap, min_games=min_games)
        assert cand, "LeagueOpponentPool is empty"
        weights = torch.tensor([(max(0.0, 1.0 - float(e["wr"])) ** power) + eps for e in cand], dtype=torch.float64)
        idx = int(torch.multinomial(weights / weights.sum(), 1, generator=self.gen).item())
        e = cand[idx]
        ext_player = self._load_entry_into(e, target_model)
        return e, ext_player


# --------------------------------------------------------------------------- #
# Items 5 & 6: Pure MC Return Targets & Multistep EMA Value Consistency Targets
# --------------------------------------------------------------------------- #

@torch.no_grad()
def targets_v9(
    b: dict,
    boot: dict,
    lam_adv: float,
    lam_val: float,
    probs_key: str = "probs",
    gamma: float = 1.0,
    timeout_loss: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """GAE advantages [T, R] and lambda-return value targets [T, R, 3] with clean truncation at T=3 random bursts.

    Supports optional slight discounting (`gamma=0.9998`) to prevent stall loops and `timeout_loss=True` to treat
    turn-cap stall draws (where >1 own mon is still alive) as -1 loss for both sides during training.
    """
    T, R = b["valid"].shape
    dev = b["valid"].device
    probs = b[probs_key].float()
    v = probs[..., 0] - probs[..., 1]
    rows_ar = torch.arange(R, device=dev)
    player_is_p1 = (rows_ar & 1) == 0
    game = rows_ar // 2
    opp = rows_ar ^ 1
    adv = torch.zeros(T, R, device=dev)
    tgt = torch.zeros(T, R, 3, device=dev)

    ended_all = b["ended"][:, game]
    o_all = b["outcome"][:, game]
    mine_all = torch.where(player_is_p1[None, :], o_all, -o_all)
    if timeout_loss:
        # Own HP slots live at offsets 0, 10, 20, 30, 40, 50 in b["floats"]
        own_hp_alive = (b["floats"][..., 0:60:10] > 1e-4).sum(dim=-1)
        stall_draw = ended_all & (o_all == 0) & (own_hp_alive > 1)
        mine_all = torch.where(stall_draw, torch.full_like(mine_all, -1), mine_all)
    mine_f_all = mine_all.float()
    onehot_all = torch.stack([(mine_all == 1), (mine_all == -1), (mine_all == 0)], -1).float()
    in_rand_all = b["in_mc_rand"]

    has = boot["valid"] & ~boot["first"]
    bp = boot[probs_key].float()
    opp_has = boot.get("raw_valid", boot["valid"])[opp] & ~boot["first"][opp]
    use_opp = ~has & opp_has
    bp_eff = torch.where(use_opp[:, None], bp[opp][:, [1, 0, 2]], bp)
    has_eff = has | use_opp
    next_v = torch.where(has_eff, bp_eff[:, 0] - bp_eff[:, 1], torch.full((R,), float("nan"), device=dev))
    next_p = torch.where(has_eff[:, None], bp_eff, torch.full((R, 3), float("nan"), device=dev))
    next_g = next_p.clone()
    zero_r = torch.zeros(R, device=dev)
    next_a = zero_r
    g_f = float(gamma)
    half_wdl = torch.tensor([0.5, 0.5, 0.0], dtype=torch.float32, device=dev)

    for t in range(T - 1, -1, -1):
        ended = ended_all[t]
        ended_2d = ended[:, None]
        onehot = onehot_all[t]
        next_v = torch.where(ended, mine_f_all[t], next_v)
        next_p = torch.where(ended_2d, onehot, next_p)
        next_g = torch.where(ended_2d, onehot, next_g)
        next_a = torch.where(ended, zero_r, next_a)

        valid = b["valid"][t]
        rand_t = in_rand_all[t]
        ord_valid = valid & (~rand_t)
        vt = v[t]
        pt = probs[t]

        nv = torch.where(torch.isnan(next_v), vt, next_v)
        # Discount non-terminal transitions by gamma; terminal rewards are undiscounted at the final step
        step_g = torch.where(ended, torch.ones_like(vt), torch.full_like(vt, g_f))
        a_t = (step_g * nv - vt) + (step_g * lam_adv) * next_a
        np_ = torch.where(torch.isnan(next_p), pt, next_p)
        ng = torch.where(torch.isnan(next_g), pt, next_g)
        if g_f < 1.0:
            sg2 = step_g[:, None]
            np_ = sg2 * np_ + (1.0 - sg2) * half_wdl
            ng = sg2 * ng + (1.0 - sg2) * half_wdl
        g_t = (1.0 - lam_val) * np_ + lam_val * ng

        adv[t] = torch.where(ord_valid, a_t, zero_r)
        tgt[t] = torch.where(ord_valid[:, None], g_t, 0.0)

        next_v = torch.where(valid, vt, next_v)
        next_p = torch.where(valid[:, None], pt, next_p)
        next_g = torch.where(ord_valid[:, None], g_t, torch.where(rand_t[:, None], pt, next_g))
        next_a = torch.where(ord_valid, a_t, torch.where(rand_t, zero_r, next_a))
    return adv, tgt


@torch.no_grad()
def compute_mc_targets(
    b: dict,
    boot: dict,
    boot_mc_probs: torch.Tensor,
    mc_only_post: bool = False,
    mc_post_weight: float = 2.0,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Pure Monte Carlo (lam=1) terminal win/loss/tie targets [T, R, 3] and per-decision weights [T, R].

    - Whenever an episode finishes inside the rollout chunk, every decision in that episode receives the
      EXACT terminal outcome one-hot [win, loss, tie].
    - For games still running at the chunk boundary t=T, bootstraps from `boot_mc_probs` (stop-grad EMA
      mc_value_head) to avoid short-game survival bias.
    - Never crosses `ended` or `first` boundaries, and excludes `in_mc_rand` (T=3 random prefix) turns.
    Returns (mc_tgt [T, R, 3], mc_weight [T, R], exact_terminal_frac).
    """
    T, R = b["valid"].shape
    dev = b["valid"].device
    rows_ar = torch.arange(R, device=dev)
    player_is_p1 = (rows_ar & 1) == 0
    game = rows_ar // 2
    opp = rows_ar ^ 1

    ended_all = b["ended"][:, game]
    o_all = b["outcome"][:, game]
    mine_all = torch.where(player_is_p1[None, :], o_all, -o_all)
    onehot_all = torch.stack([(mine_all == 1), (mine_all == -1), (mine_all == 0)], dim=-1).float()

    has = boot["valid"] & ~boot["first"]
    bp = boot_mc_probs.float()
    opp_has = boot.get("raw_valid", boot["valid"])[opp] & ~boot["first"][opp]
    use_opp = ~has & opp_has
    bp_eff = torch.where(use_opp[:, None], bp[opp][:, [1, 0, 2]], bp)
    has_eff = has | use_opp

    cur_tgt = bp_eff.clone()
    cur_ok = has_eff.clone()
    cur_exact = torch.zeros(R, dtype=torch.bool, device=dev)

    mc_tgt = torch.zeros(T, R, 3, dtype=torch.float32, device=dev)
    mc_w = torch.zeros(T, R, dtype=torch.float32, device=dev)
    exact_cnt = 0.0
    total_cnt = 0.0

    in_rand_all = b["in_mc_rand"]
    mc_post_all = b["mc_post"]
    first_all = b["first"]

    for t in range(T - 1, -1, -1):
        ended = ended_all[t]
        ended_2d = ended[:, None]
        cur_tgt = torch.where(ended_2d, onehot_all[t], cur_tgt)
        cur_ok = torch.where(ended, torch.ones_like(cur_ok), cur_ok)
        cur_exact = torch.where(ended, torch.ones_like(cur_exact), cur_exact)

        valid = b["valid"][t]
        elig = valid & (~in_rand_all[t]) & cur_ok
        if mc_only_post:
            elig = elig & mc_post_all[t]

        w_t = torch.where(mc_post_all[t], torch.full((R,), float(mc_post_weight), device=dev), torch.ones(R, device=dev))
        w_t = torch.where(elig, w_t, torch.zeros_like(w_t))
        mc_tgt[t] = torch.where(elig[:, None], cur_tgt, torch.zeros_like(cur_tgt))
        mc_w[t] = w_t

        if bool(elig.any()):
            total_cnt += float(elig.sum())
            exact_cnt += float((elig & cur_exact).sum())

        # Zero cross-episode leakage across `first` boundaries AND break MC chain across T=3 random bursts
        # so pre-burst turns never inherit post-chaos terminal outcomes
        brk = first_all[t] | in_rand_all[t]
        cur_ok = torch.where(brk, torch.zeros_like(cur_ok), cur_ok)
        cur_exact = torch.where(brk, torch.zeros_like(cur_exact), cur_exact)

    return mc_tgt, mc_w, (exact_cnt / max(total_cnt, 1.0))


@torch.no_grad()
def compute_consistency_targets(
    v_ema: torch.Tensor,
    v_ema_boot: torch.Tensor,
    b: dict,
    boot: dict,
    generator: torch.Generator | None = None,
    ks: tuple[int, ...] = (1, 2, 4),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Multistep EMA value consistency targets on ordinary continuation segments (Item 6).

    For each ordinary learner decision s_t, samples k uniformly from `ks` (default {1, 2, 4}) and sets:
        y_t = terminal outcome mine_f ∈ {-1, 0, +1}   if the episode terminates within k decision steps
        y_t = sg[V_EMA(s_{t+k})]                      otherwise (if s_{t+k} is in the same ordinary segment)
    Strictly respects episode boundaries (`ended`, `first`) and breaks continuation across `in_mc_rand` (T=3) turns.
    Returns (cons_tgt [T, R] float32, cons_ok [T, R] bool).
    """
    T, R = b["valid"].shape
    dev = b["valid"].device
    max_k = max(ks)
    k_slots = torch.tensor([k - 1 for k in ks], dtype=torch.long, device=dev)  # 0-based queue offsets

    rows_ar = torch.arange(R, device=dev)
    player_is_p1 = (rows_ar & 1) == 0
    game = rows_ar // 2
    opp = rows_ar ^ 1

    ended_all = b["ended"][:, game]
    o_all = b["outcome"][:, game]
    mine_f_all = torch.where(player_is_p1[None, :], o_all, -o_all).float()

    # Future decision queue: slot j holds target (j + 1) decision steps ahead
    fut_v = torch.zeros(max_k, R, dtype=torch.float32, device=dev)
    fut_ok = torch.zeros(max_k, R, dtype=torch.bool, device=dev)

    has = boot["valid"] & ~boot["first"]
    vb = v_ema_boot.float()
    opp_has = boot.get("raw_valid", boot["valid"])[opp] & ~boot["first"][opp]
    use_opp = ~has & opp_has
    vb_eff = torch.where(use_opp, -vb[opp], vb)
    has_eff = has | use_opp
    fut_v[0] = torch.where(has_eff, vb_eff, torch.zeros_like(vb_eff))
    fut_ok[0] = has_eff

    # Pre-sample k index per (t, r) uniformly from len(ks)
    k_choice = torch.randint(0, len(ks), (T, R), device=dev, generator=generator)
    q_choice = k_slots[k_choice]  # [T, R] in [0, max_k - 1]

    cons_tgt = torch.zeros(T, R, dtype=torch.float32, device=dev)
    cons_ok = torch.zeros(T, R, dtype=torch.bool, device=dev)

    in_rand_all = b["in_mc_rand"]
    first_all = b["first"]
    valid_all = b["valid"]

    for t in range(T - 1, -1, -1):
        ended = ended_all[t]
        if bool(ended.any()):
            end_m = ended[None, :]
            fut_v = torch.where(end_m, mine_f_all[t][None, :].expand(max_k, R), fut_v)
            fut_ok = torch.where(end_m, torch.ones_like(fut_ok), fut_ok)

        val_t = valid_all[t]
        rand_t = in_rand_all[t]
        ord_t = val_t & (~rand_t)

        qi = q_choice[t]  # [R]
        picked_v = fut_v[qi, rows_ar]
        picked_ok = fut_ok[qi, rows_ar]
        ok_t = ord_t & picked_ok
        cons_tgt[t] = torch.where(ok_t, picked_v, torch.zeros_like(picked_v))
        cons_ok[t] = ok_t

        # Advance queue backward in time:
        # 1) On ordinary valid decisions, push V_EMA(s_t) into slot 0 and shift older slots up by 1
        if max_k > 1:
            shifted_v = torch.cat([v_ema[t].float().unsqueeze(0), fut_v[:-1]], dim=0)
            shifted_ok = torch.cat([torch.ones((1, R), dtype=torch.bool, device=dev), fut_ok[:-1]], dim=0)
        else:
            shifted_v = v_ema[t].float().unsqueeze(0)
            shifted_ok = torch.ones((1, R), dtype=torch.bool, device=dev)
        fut_v = torch.where(ord_t[None, :], shifted_v, fut_v)
        fut_ok = torch.where(ord_t[None, :], shifted_ok, fut_ok)

        # 2) Break continuation across T=3 random turns and across `first` episode starts
        brk = rand_t | first_all[t]
        if bool(brk.any()):
            fut_ok = torch.where(brk[None, :], torch.zeros_like(fut_ok), fut_ok)

    return cons_tgt, cons_ok


@torch.no_grad()
def compute_sarsa_targets(
    b: dict,
    boot: dict,
    tgt_v: torch.Tensor | None = None,
    td_mix: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Expected SARSA targets q_tgt [T, R] in [0, 1] and validity mask q_ok [T, R].

    When `td_mix > 0` and `tgt_v` is supplied (v12), mixes 1-step Expected SARSA with multi-step TD(lam) win prob
    so Q(s,a) learns crisp action discrimination without self-bootstrapping collapse.
    """
    T, R = b["valid"].shape
    dev = b["valid"].device
    q_exp = b["q_exp"].float()
    rows_ar = torch.arange(R, device=dev)
    player_is_p1 = (rows_ar & 1) == 0
    game = rows_ar // 2
    opp = rows_ar ^ 1

    ended_all = b["ended"][:, game]
    o_all = b["outcome"][:, game]
    mine_s_all = 0.5 * (torch.where(player_is_p1[None, :], o_all, -o_all).float() + 1.0)
    in_rand_all = b["in_mc_rand"]
    first_all = b["first"]

    has = boot["valid"] & ~boot["first"]
    bq = boot["q_exp"].float()
    opp_has = boot.get("raw_valid", boot["valid"])[opp] & ~boot["first"][opp]
    use_opp = ~has & opp_has
    next_q = torch.where(use_opp, 1.0 - bq[opp], bq)
    has_next = has | use_opp

    q_tgt = torch.zeros(T, R, dtype=torch.float32, device=dev)
    q_ok = torch.zeros(T, R, dtype=torch.bool, device=dev)
    for t in range(T - 1, -1, -1):
        ended = ended_all[t]
        next_q = torch.where(ended, mine_s_all[t], next_q)
        has_next = torch.where(ended, torch.ones_like(has_next), has_next)

        valid = b["valid"][t]
        ord_valid = valid & (~in_rand_all[t])
        ok_t = ord_valid & has_next
        q_tgt[t] = torch.where(ok_t, next_q, torch.zeros_like(next_q))
        q_ok[t] = ok_t

        next_q = torch.where(valid, q_exp[t], next_q)
        has_next = torch.where(valid, torch.ones_like(has_next), has_next)
        has_next = torch.where(first_all[t], torch.zeros_like(has_next), has_next)

    if td_mix > 0.0 and tgt_v is not None:
        v_ev = (tgt_v[..., 0].float() + 0.5 * tgt_v[..., 2].float()).clamp(0.0, 1.0)
        q_tgt = torch.where(q_ok, (1.0 - float(td_mix)) * q_tgt + float(td_mix) * v_ev, q_tgt)
    return q_tgt, q_ok


@torch.no_grad()
def compute_v12_aux_targets(b: dict, boot: dict) -> dict[str, torch.Tensor]:
    """Compute training-only targets for v12 auxiliary heads (PP usage/margin, next-turn outcome, value volatility)."""
    T, R = b["valid"].shape
    dev = b["valid"].device
    fl = b["floats"].float()  # [T, R, F]
    ids = b["ids"]
    valid = b["valid"]
    in_rand = b["in_mc_rand"]
    first = b["first"]
    rows_ar = torch.arange(R, device=dev)
    player_is_p1 = (rows_ar & 1) == 0
    game = rows_ar // 2
    ended_all = b["ended"][:, game]
    o_all = b["outcome"][:, game]
    mine_f_all = torch.where(player_is_p1[None, :], o_all, -o_all).float()

    # Own active 4 move PP live at fl[..., 6:10]; own team HPs at 0:60:10; opp rev/hp at 60:102:7 / 61:102:7
    act_pp = fl[..., 6:10]  # [T, R, 4]
    own_sp0 = ids[..., 0]   # [T, R] own active species
    own_hp_sum = fl[..., 0:60:10].sum(dim=-1)               # [T, R] in [0, 6]
    opp_rev = (fl[..., 60:102:7] > 0.5).float()
    opp_hp = fl[..., 61:102:7] * opp_rev
    opp_hp_sum = opp_hp.sum(dim=-1) + (1.0 - opp_rev).sum(dim=-1)  # unrevealed assumed full HP=1.0
    opp_fainted = ((opp_rev > 0.5) & (fl[..., 61:102:7] <= 1e-4)).float().sum(dim=-1)

    # 1) Next-turn outcome & value volatility (comparing t -> t+1 within same episode)
    v_cur = b["probs"].float()[..., 0] - b["probs"].float()[..., 1]
    boot_v = boot["probs"].float()[..., 0] - boot["probs"].float()[..., 1]

    turn_tgt = torch.zeros(T, R, 3, dtype=torch.float32, device=dev)
    turn_ok = torch.zeros(T, R, dtype=torch.bool, device=dev)
    vol_tgt = torch.zeros(T, R, dtype=torch.float32, device=dev)
    vol_ok = torch.zeros(T, R, dtype=torch.bool, device=dev)

    # Also track future min PP of active mon & whether any active move hits 0 PP before switch/end
    pp_usage_tgt = torch.zeros(T, R, 4, 2, dtype=torch.float32, device=dev)
    pp_margin_tgt = torch.zeros(T, R, 3, dtype=torch.float32, device=dev)
    pp_ok = torch.zeros(T, R, dtype=torch.bool, device=dev)

    # Forward/backward pass over the T-turn chunk
    fut_pp_min = act_pp[-1].clone()   # [R, 4] min PP seen on active mon while staying in
    fut_sp = own_sp0[-1].clone()
    fut_zero_any = torch.zeros(R, dtype=torch.float32, device=dev)
    fut_low_any = torch.zeros(R, dtype=torch.float32, device=dev)
    fut_min_all = torch.ones(R, dtype=torch.float32, device=dev)
    has_fut = torch.zeros(R, dtype=torch.bool, device=dev)

    next_own_hp = boot["floats"].float()[..., 0:60:10].sum(dim=-1)
    b_opp_rev = (boot["floats"].float()[..., 60:102:7] > 0.5).float()
    next_opp_hp = (boot["floats"].float()[..., 61:102:7] * b_opp_rev).sum(dim=-1) + (1.0 - b_opp_rev).sum(dim=-1)
    next_opp_fnt = ((b_opp_rev > 0.5) & (boot["floats"].float()[..., 61:102:7] <= 1e-4)).float().sum(dim=-1)
    next_v = boot_v
    next_ok = boot["valid"] & (~boot["first"])

    for t in range(T - 1, -1, -1):
        ended = ended_all[t]
        ord_t = valid[t] & (~in_rand[t])

        # Volatility target |V_{t+1} - V_t|
        nv = torch.where(ended, mine_f_all[t], next_v)
        v_ok_t = ord_t & (ended | next_ok)
        vol_tgt[t] = torch.where(v_ok_t, (nv - v_cur[t]).abs().clamp(0.0, 2.0), torch.zeros_like(nv))
        vol_ok[t] = v_ok_t

        # Next-turn outcome target: [opp_hp_drop, opp_ko_scored, hp_margin_delta]
        t_ok_t = ord_t & (~ended) & next_ok
        opp_dmg = (opp_hp_sum[t] - next_opp_hp).clamp(0.0, 1.5)
        opp_ko = (next_opp_fnt - opp_fainted[t]).clamp(0.0, 1.0)
        hp_delta = ((next_own_hp - next_opp_hp) - (own_hp_sum[t] - opp_hp_sum[t])).clamp(-1.5, 1.5)
        turn_tgt[t] = torch.where(t_ok_t[:, None], torch.stack([opp_dmg, opp_ko, hp_delta], dim=-1), 0.0)
        turn_ok[t] = t_ok_t

        # PP targets: reset future trackers on episode end or active species change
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
        pp_ok[t] = ord_t & (ended | has_fut)

        # Propagate backward
        fut_pp_min = torch.where(first[t][:, None], cur_pp, min_pp_here)
        fut_sp = own_sp0[t]
        fut_min_all = torch.where(first[t], torch.ones_like(f_min), f_min)
        fut_zero_any = torch.where(first[t], torch.zeros_like(f_zero), f_zero)
        fut_low_any = torch.where(first[t], torch.zeros_like(f_low), f_low)
        has_fut = torch.where(first[t], torch.zeros_like(has_fut), torch.ones_like(has_fut))

        next_own_hp = own_hp_sum[t]
        next_opp_hp = opp_hp_sum[t]
        next_opp_fnt = opp_fainted[t]
        next_v = v_cur[t]
        next_ok = valid[t] & (~first[t])

    return {
        "pp_usage": pp_usage_tgt,
        "pp_margin": pp_margin_tgt,
        "pp_ok": pp_ok,
        "turn_outcome": turn_tgt,
        "turn_ok": turn_ok,
        "volatility": vol_tgt,
        "vol_ok": vol_ok,
    }


class TeamExp3:
    """Pool-prior-balanced Exp3 bandit over the union of all team pools (oak-main / Ataraxos team-selection).

    Initializes to the exact configured pool mixture (`pool_shares` across `pool_sizes`) and mixes annealed
    exploration with that prior `u_prior`: p_t = (1 - gamma_t) * softmax(log_w) + gamma_t * u_prior.
    Uses Auer's coupled learning rate eta_t = gamma_t * min(u_prior) so every importance-weighted update
    eta_t * reward / prob <= 1.0 (immune to rare-team spikes) while shifting mass toward stronger teams.
    """

    def __init__(
        self,
        pool_sizes: tuple[int, ...],
        pool_shares: tuple[float, ...],
        gamma: float = 0.20,
        gamma_floor: float = 0.08,
        gamma_tau: float = 200_000.0,
        gamma_decay: float = 0.5,
    ):
        self.pool_sizes = tuple(int(n) for n in pool_sizes)
        self.k = sum(self.pool_sizes)
        assert self.k > 0, "TeamExp3 requires at least 1 team"
        u = torch.empty(self.k, dtype=torch.float64)
        off = 0
        sh_sum = sum(float(s) for s in pool_shares[:len(self.pool_sizes)])
        for n, s in zip(self.pool_sizes, pool_shares):
            p_pool = (float(s) / sh_sum) if sh_sum > 0 else (1.0 / len(self.pool_sizes))
            u[off:off + n] = p_pool / max(n, 1)
            off += n
        u = u / u.sum()
        self.u_prior = u
        self.u_min = float(u.min())
        self.gamma0 = float(gamma)
        self.gamma_floor = float(gamma_floor)
        self.gamma_tau = float(gamma_tau)
        self.gamma_decay = float(gamma_decay)
        self.log_w = u.clamp_min(1e-12).log()
        self.log_w -= self.log_w.max()
        self.rounds = 0

    @property
    def gamma(self) -> float:
        if self.gamma_tau <= 0.0:
            return self.gamma0
        return max(self.gamma_floor, self.gamma0 * ((1.0 + self.rounds / self.gamma_tau) ** (-self.gamma_decay)))

    @property
    def eta(self) -> float:
        return self.gamma * self.u_min

    def probs(self) -> torch.Tensor:
        q = torch.softmax(self.log_w, dim=0)
        g = self.gamma
        p = (1.0 - g) * q + g * self.u_prior
        return (p / p.sum()).to(torch.float32)

    def effective_n(self) -> float:
        p = self.probs().double().clamp_min(1e-12)
        return float(torch.exp(-(p * p.log()).sum()))

    def update(self, team_ids: torch.Tensor, team_probs: torch.Tensor, outcomes: torch.Tensor) -> int:
        """Update from finished games: team_ids [E, 2] i32, team_probs [E, 2] f32, outcomes [E] i8 in {-1, 0, 1}."""
        if outcomes.numel() == 0:
            return 0
        valid = (team_ids[:, 0] >= 0) & (team_ids[:, 1] >= 0) & (team_ids[:, 0] < self.k) & (team_ids[:, 1] < self.k)
        valid = valid & (team_probs[:, 0] > 0.0) & (team_probs[:, 1] > 0.0)
        if not bool(valid.any()):
            return 0
        tid = team_ids[valid].long()
        tp = team_probs[valid].double().clamp_min(1e-12)
        s = 0.5 * (outcomes[valid].double() + 1.0)
        rew = torch.stack([s, 1.0 - s], dim=1)
        eta = self.eta
        inc = (eta * (rew / tp)).clamp_max(1.0)
        self.log_w.scatter_add_(0, tid.reshape(-1), inc.reshape(-1))
        self.log_w -= self.log_w.max()
        n_rounds = int(tid.numel())
        self.rounds += n_rounds
        return n_rounds

    def state_dict(self) -> dict:
        return {"log_w": self.log_w.cpu(), "rounds": self.rounds, "k": self.k}

    def load_state_dict(self, sd: dict) -> None:
        if int(sd.get("k", -1)) == self.k and "log_w" in sd:
            self.log_w = sd["log_w"].detach().to(device="cpu", dtype=torch.float64).clone()
            self.log_w -= self.log_w.max()
            self.rounds = int(sd.get("rounds", 0))


# --------------------------------------------------------------------------- #
# CollectorV9: League 40/40/20 + Random Temp + Opp Dropout + MC T=3 + Param Noise
# --------------------------------------------------------------------------- #

class CollectorV9:
    """High-throughput stateless libpkrl collector implementing v9 Items 1, 2, 4, 5, and 7."""

    def __init__(
        self,
        envs,
        device: torch.device,
        turns: int,
        cfg: LoxiasConfig,
        *,
        act_fn=None,
        act_q_fn=None,
        act_merged_fn=None,
        act_merged_q_fn=None,
        act_pol_fn=None,
        act_pol_noisy_fn=None,
        ema_val_fn=None,
        collect_priv: bool = True,
        track_teams: bool = False,
        unif_frac: float = 0.40,
        pfsp_frac: float = 0.40,
        temp_min: float = 0.7,
        temp_max: float = 1.8,
        opp_dropout_frac: float = 0.20,
        opp_logit_noise: float = 0.75,
        mc_rand_frac: float = 0.20,
        mc_rand_start_min: int = 0,
        mc_rand_start_max: int = 25,
        mc_rand_min: int = 4,
        mc_rand_max: int = 10,
        mc_rand_temp: float = 3.0,
        opp_param_noise: float = 0.15,
        cf_frac: float = 0.015,
        cf_max_per_step: int = 32,
        cf_k: int = 4,
        cf_every: int = 1,
        exit_game_frac: float = 0.0,
        exit_worlds: int = 2,
        exit_skip_prior: float = 0.96,
        exit_act_temp: float = 0.75,
        exit_qre_alpha: float = 0.40,
        exit_value_scale: float = 50.0,
        eg_rescore: int = 10000,
        ovo_per_step: int = 32,
        forced_skip: bool = False,
        resign_thresh: float = 0.0,
        resign_keep_frac: float = 0.20,
        n_bufs: int = 1,
        seed: int = 0,
    ):
        self.envs = list(envs)
        self.device = device
        self.turns = int(turns)
        self.cfg = cfg
        self.n_moves, self.n_species = cfg.n_moves, cfg.n_species
        self.act_fn = act_fn or _act_forward
        self.act_q_fn = act_q_fn or _act_forward_q
        self.act_merged_fn = act_merged_fn or _act_forward_merged
        self.act_merged_q_fn = act_merged_q_fn or _act_forward_merged_q
        self.act_pol_fn = act_pol_fn or (act_fn if act_fn is not None else _act_policy_only)
        self.act_pol_noisy_fn = act_pol_noisy_fn or _act_policy_noisy
        self.ema_val_fn = ema_val_fn or _ema_values_forward
        self.collect_priv = collect_priv
        self.track_teams = bool(track_teams)
        self.use_sarsa_q = bool(cfg.sarsa_q_head)
        self.forced_skip = bool(forced_skip)
        self.cf_every = max(1, int(cf_every))
        self.resign_thresh = float(resign_thresh)
        self.resign_keep_frac = float(resign_keep_frac)
        self.n_bufs = max(1, int(n_bufs))

        assert unif_frac >= 0.0 and pfsp_frac >= 0.0 and (unif_frac + pfsp_frac) <= 1.0 + 1e-6
        self.unif_frac = float(unif_frac)
        self.pfsp_frac = float(pfsp_frac)
        self.temp_min = float(temp_min)
        self.temp_max = float(temp_max)
        self.opp_dropout_frac = float(opp_dropout_frac)
        self.opp_logit_noise = float(opp_logit_noise)
        self.mc_rand_frac = float(mc_rand_frac)
        self.mc_rand_start_min = int(mc_rand_start_min)
        self.mc_rand_start_max = int(mc_rand_start_max)
        self.mc_rand_min = int(mc_rand_min)
        self.mc_rand_max = int(mc_rand_max)
        self.mc_rand_temp = float(mc_rand_temp)
        self.opp_param_noise = float(opp_param_noise)
        self.cf_frac = float(cf_frac)
        self.cf_max_per_lane = max(1, int(cf_max_per_step) // max(len(self.envs), 1)) if (cf_frac > 0.0 and cf_max_per_step > 0) else 0
        self.cf_k = max(2, min(9, int(cf_k)))
        self.exit_game_frac = max(0.0, min(1.0, float(exit_game_frac)))
        self.exit_worlds = max(1, int(exit_worlds))
        self.exit_skip_prior = float(exit_skip_prior)
        self.exit_act_temp = float(exit_act_temp)
        self.exit_qre_alpha = float(exit_qre_alpha)
        self.exit_value_scale = float(exit_value_scale)

        self.eg_rescore = int(eg_rescore)
        self.ovo_per_lane = max(1, int(ovo_per_step) // max(len(self.envs), 1)) if (eg_rescore > 0 and ovo_per_step > 0) else 0

        e0 = self.envs[0]
        self.rows = [(sum(e.rows for e in self.envs[:i]), sum(e.rows for e in self.envs[:i + 1])) for i in range(len(self.envs))]
        self.gm = [(r0 // 2, r1 // 2) for r0, r1 in self.rows]
        R, G = self.rows[-1][1], self.rows[-1][1] // 2
        self.R, self.G = R, G
        self.obs = [e.reset() for e in self.envs]
        self._workers = [_LaneWorker(e) for e in self.envs]
        self._lane_skip = [False] * len(self.envs)
        self.has_recurrent_pool = False

        # Pool slot models & optional recurrent players (slot 1 = uniform, slot 2 = PFSP)
        self.pool_model_unif: LoxiasModel | None = None
        self.pool_player_unif = None
        self.pool_h_unif: torch.Tensor | None = None
        self.pool_model_pfsp: LoxiasModel | None = None
        self.pool_player_pfsp = None
        self.pool_h_pfsp: torch.Tensor | None = None

        # Static per-game league mode: 0 = latest self-play (20%), 1 = uniform historical (40%), 2 = PFSP (40%)
        self.game_mode_cpu = torch.zeros(G, dtype=torch.int8)
        self.opp_side_cpu = torch.zeros(R, dtype=torch.bool)
        self.unif_side_cpu = torch.zeros(R, dtype=torch.bool)
        self.pfsp_side_cpu = torch.zeros(R, dtype=torch.bool)
        self.sp_opp_side_cpu = torch.zeros(R, dtype=torch.bool)
        for (r0, r1), (g0, g1) in zip(self.rows, self.gm):
            ng = g1 - g0
            n_unif = round(ng * self.unif_frac)
            n_pfsp = round(ng * self.pfsp_frac)
            if n_unif + n_pfsp > ng:
                n_pfsp = ng - n_unif
            n_sp = ng - n_unif - n_pfsp
            for lg in range(ng):
                g = g0 + lg
                opp_p = lg % 2  # alternate P1/P2 across games so learner plays both sides 50/50
                opp_r = r0 + 2 * lg + opp_p
                self.opp_side_cpu[opp_r] = True
                if lg < n_sp:
                    self.game_mode_cpu[g] = 0
                    self.sp_opp_side_cpu[opp_r] = True
                elif lg < n_sp + n_unif:
                    self.game_mode_cpu[g] = 1
                    self.unif_side_cpu[opp_r] = True
                else:
                    self.game_mode_cpu[g] = 2
                    self.pfsp_side_cpu[opp_r] = True

        self.opp_side = self.opp_side_cpu.to(device)
        self.unif_side = self.unif_side_cpu.to(device)
        self.pfsp_side = self.pfsp_side_cpu.to(device)
        self.sp_opp_side = self.sp_opp_side_cpu.to(device)
        self.unif_game_cpu = self.game_mode_cpu == 1
        self.pfsp_game_cpu = self.game_mode_cpu == 2
        self.sp_game_cpu = self.game_mode_cpu == 0

        # v9.5 Option 2B: Static slice of Active 1-Ply QRE Searched Games spread evenly across SP / Unif / PFSP
        self.exit_game_cpu = torch.zeros(G, dtype=torch.bool)
        if self.exit_game_frac > 0.0:
            for g0, g1 in self.gm:
                for mode_id in (0, 1, 2):
                    m_games = torch.nonzero(self.game_mode_cpu[g0:g1] == mode_id, as_tuple=False).squeeze(1)
                    nm = int(m_games.numel())
                    if nm > 0:
                        n_ex = max(1, round(nm * self.exit_game_frac)) if (nm * self.exit_game_frac >= 0.5) else 0
                        if n_ex > 0:
                            self.exit_game_cpu[g0 + m_games[:n_ex]] = True
        self.exit_game = self.exit_game_cpu.to(device)
        self.exit_row = self.exit_game.repeat_interleave(2) & (~self.opp_side)

        # Static per-lane row indices for zero-recompilation torch.compile
        self._learner_idx: list[torch.Tensor] = []
        self._sp_opp_idx: list[torch.Tensor] = []
        self._learner_sp_idx: list[torch.Tensor] = []
        self._sp_opp_g: list[torch.Tensor] = []
        self._unif_idx: list[torch.Tensor] = []
        self._pfsp_idx: list[torch.Tensor] = []
        for (r0, r1), (g0, g1) in zip(self.rows, self.gm):
            opp_l = self.opp_side[r0:r1]
            sp_opp_l = self.sp_opp_side[r0:r1]
            unif_l = self.unif_side[r0:r1]
            pfsp_l = self.pfsp_side[r0:r1]
            if self.opp_param_noise > 0.0:
                # Learner rows = all clean non-opponent rows; sp_opp rows run with persistent param noise
                li = torch.nonzero(~opp_l, as_tuple=False).squeeze(1)
                si = torch.nonzero(sp_opp_l, as_tuple=False).squeeze(1)
                self._learner_idx.append(li)
                self._sp_opp_idx.append(si)
                self._learner_sp_idx.append(torch.cat([li, si], dim=0))
                self._sp_opp_g.append(g0 + (si // 2))
            else:
                # Without param noise, self-play opponent rows share the clean learner forward
                li = torch.nonzero(~(unif_l | pfsp_l), as_tuple=False).squeeze(1)
                si = torch.empty(0, dtype=torch.long, device=device)
                self._learner_idx.append(li)
                self._sp_opp_idx.append(si)
                self._learner_sp_idx.append(li)
                self._sp_opp_g.append(torch.empty(0, dtype=torch.long, device=device))
            self._unif_idx.append(torch.nonzero(unif_l, as_tuple=False).squeeze(1))
            self._pfsp_idx.append(torch.nonzero(pfsp_l, as_tuple=False).squeeze(1))

        # Per-game persistent state (CPU for zero-sync reset checks + GPU mirrors)
        self._cpu_gen = torch.Generator().manual_seed(seed * 131 + 17)
        self.game_temp_cpu = torch.ones(G, dtype=torch.float32)
        self.opp_drop_cpu = torch.zeros(G, dtype=torch.bool)
        self.mc_has_rand_cpu = torch.zeros(G, dtype=torch.bool)
        self.mc_rand_start_cpu = torch.full((G,), -1, dtype=torch.int32)
        self.mc_rand_until_cpu = torch.full((G,), -1, dtype=torch.int32)
        self._game_inited_cpu = torch.zeros(G, dtype=torch.bool)

        self.game_temp = torch.ones(G, dtype=torch.float32, device=device)
        self.opp_drop = torch.zeros(G, dtype=torch.bool, device=device)
        self.no_resign_cpu = torch.zeros(G, dtype=torch.bool)
        self.no_resign = torch.zeros(G, dtype=torch.bool, device=device)
        self.resign_streak = torch.zeros(R, dtype=torch.int16, device=device)
        self.resigned_total = 0

        # Item 7: Persistent per-game opponent policy-head weight perturbations [G, k_out, d]
        k_out = int(cfg.policy_experts) if int(cfg.policy_experts) > 1 else 1
        self._k_out = k_out
        if self.opp_param_noise > 0.0:
            self.dW_move = torch.zeros(G, k_out, cfg.d, dtype=torch.float32, device=device)
            self.db_move = torch.zeros(G, k_out, dtype=torch.float32, device=device)
            self.dW_switch = torch.zeros(G, k_out, cfg.d, dtype=torch.float32, device=device)
            self.db_switch = torch.zeros(G, k_out, dtype=torch.float32, device=device)
        else:
            self.dW_move = self.db_move = self.dW_switch = self.db_switch = None

        self.bad_rows = torch.zeros((), dtype=torch.long, device=device)
        self.last_unif_stats = (0, 0.0)
        self.last_pfsp_stats = (0, 0.0)
        self.boot = None

        def _alloc_cpu_slot():
            return {
                "ended": torch.zeros(self.turns, G, dtype=torch.bool),
                "outcome": torch.zeros(self.turns, G, dtype=torch.int8),
                "eg_val": torch.zeros(self.turns, R, dtype=torch.float32),
                "eg_ok": torch.zeros(self.turns, R, dtype=torch.bool),
                "ended_teams": torch.full((self.turns, G, 2), -1, dtype=torch.int32) if self.track_teams else None,
                "ended_probs": torch.zeros((self.turns, G, 2), dtype=torch.float32) if self.track_teams else None,
            }

        def _alloc_gpu_buf():
            buf = {
                "ids": torch.zeros(self.turns, R, e0.IDS, dtype=torch.int16, device=device),
                "floats": torch.zeros(self.turns, R, e0.FLOATS, dtype=torch.float16, device=device),
                "legal": torch.zeros(self.turns, R, e0.SLOTS, dtype=torch.uint8, device=device),
                "valid": torch.zeros(self.turns, R, dtype=torch.bool, device=device),
                "raw_valid": torch.zeros(self.turns, R, dtype=torch.bool, device=device),
                "forced": torch.zeros(self.turns, R, dtype=torch.bool, device=device),
                "first": torch.zeros(self.turns, R, dtype=torch.bool, device=device),
                "action": torch.zeros(self.turns, R, dtype=torch.long, device=device),
                "logp": torch.zeros(self.turns, R, e0.SLOTS, dtype=torch.float16, device=device),
                "temp": torch.ones(self.turns, R, dtype=torch.float16, device=device),
                "probs": torch.zeros(self.turns, R, 3, dtype=torch.float16, device=device),
                "oppact": torch.zeros(self.turns, R, dtype=torch.int16, device=device),
                "in_mc_rand": torch.zeros(self.turns, R, dtype=torch.bool, device=device),
                "mc_post": torch.zeros(self.turns, R, dtype=torch.bool, device=device),
                "ended": torch.zeros(self.turns, G, dtype=torch.bool, device=device),
                "outcome": torch.zeros(self.turns, G, dtype=torch.int8, device=device),
                "eg_val": torch.zeros(self.turns, R, dtype=torch.float32, device=device),
                "eg_ok": torch.zeros(self.turns, R, dtype=torch.bool, device=device),
                "cf_val": torch.zeros(self.turns, R, dtype=torch.float32, device=device),
                "cf_ok": torch.zeros(self.turns, R, dtype=torch.bool, device=device),
                "exit_pi": torch.zeros(self.turns, R, e0.SLOTS, dtype=torch.float16, device=device),
                "exit_pi_ok": torch.zeros(self.turns, R, dtype=torch.bool, device=device),
                "is_exit_game": torch.zeros(self.turns, R, dtype=torch.bool, device=device),
            }
            if self.use_sarsa_q:
                buf["q_exp"] = torch.zeros(self.turns, R, dtype=torch.float16, device=device)
                buf["q_spread"] = torch.zeros(self.turns, R, dtype=torch.float16, device=device)
                buf["q_taken"] = torch.zeros(self.turns, R, dtype=torch.float16, device=device)
            if self.collect_priv:
                buf["priv_ids"] = torch.zeros(self.turns, R, e0.PRIV_IDS, dtype=torch.int16, device=device)
                buf["priv_floats"] = torch.zeros(self.turns, R, e0.PRIV_FLOATS, dtype=torch.float16, device=device)
            return buf

        self._cpu_slots = [_alloc_cpu_slot() for _ in range(self.n_bufs)]
        self.bufs = [_alloc_gpu_buf() for _ in range(self.n_bufs)]
        self.buf = self.bufs[0]
        self._ended = self._cpu_slots[0]["ended"]
        self._outcome = self._cpu_slots[0]["outcome"]
        self._eg_val = self._cpu_slots[0]["eg_val"]
        self._eg_ok = self._cpu_slots[0]["eg_ok"]
        self._ended_teams = self._cpu_slots[0]["ended_teams"]
        self._ended_probs = self._cpu_slots[0]["ended_probs"]

    def set_pool_models(self, unif_model: LoxiasModel | None, pfsp_model: LoxiasModel | None) -> None:
        self.pool_model_unif = unif_model
        self.pool_model_pfsp = pfsp_model

    def set_pool_player(self, slot: str, player) -> None:
        assert slot in ("unif", "pfsp")
        attr_p = f"pool_player_{slot}"
        attr_h = f"pool_h_{slot}"
        prev = getattr(self, attr_p)
        switched = player is not prev
        setattr(self, attr_p, player)
        if player is not None:
            h = getattr(self, attr_h)
            if h is None or h.shape != (self.R, player.d):
                setattr(self, attr_h, torch.zeros(self.R, player.d, device=self.device))
            elif switched:
                h.zero_()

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

    def _reset_games_lane(
        self,
        g0: int,
        g1: int,
        raw_i: dict,
        w_mv_std: float,
        w_sw_std: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Reset per-game state (temp, opp_drop, MC random prefix, persistent param noise) for games starting now.
        Runs on CPU metadata with ZERO GPU sync and returns (in_mc_rand_g [G_lane], mc_post_g [G_lane]) on device."""
        raw_fst = raw_i["first"].bool()
        raw_val = raw_i["valid"].bool()
        fst_v = raw_fst & raw_val
        first_g = fst_v[0::2] | fst_v[1::2]
        uninit_g = ~self._game_inited_cpu[g0:g1]
        reset_g = first_g | uninit_g
        cur_turn = raw_i["turn"].to(torch.int32)

        if bool(reset_g.any()):
            loc_idx = torch.nonzero(reset_g, as_tuple=False).squeeze(1)
            k = int(loc_idx.numel())
            glob_idx = loc_idx + g0

            # Item 1: Per-game random temperature Uniform(temp_min, temp_max)
            if self.temp_max > self.temp_min:
                t_new = self.temp_min + (self.temp_max - self.temp_min) * torch.rand(k, generator=self._cpu_gen)
            else:
                t_new = torch.full((k,), self.temp_min, dtype=torch.float32)
            self.game_temp_cpu[glob_idx] = t_new

            # Item 4: Opponent dropout game mask (20%)
            if self.opp_dropout_frac > 0.0:
                d_new = torch.rand(k, generator=self._cpu_gen) < self.opp_dropout_frac
            else:
                d_new = torch.zeros(k, dtype=torch.bool)
            self.opp_drop_cpu[glob_idx] = d_new

            # v12: Early resignation no-resign safeguard (20% of games never resign so crit/hax comebacks stay represented)
            if self.resign_thresh > 0.0:
                nr_new = torch.rand(k, generator=self._cpu_gen) < self.resign_keep_frac
                self.no_resign_cpu[glob_idx] = nr_new
                self.no_resign[glob_idx.to(self.device)] = nr_new.to(self.device)
                r_rst = torch.stack([2 * glob_idx, 2 * glob_idx + 1], dim=-1).reshape(-1).to(self.device)
                self.resign_streak[r_rst] = 0

            # Item 5: MC random T=3 burst at a random point throughout the game (20% of PPO games, 4..10 turns inclusive)
            if self.mc_rand_frac > 0.0 and self.mc_rand_max >= self.mc_rand_min > 0:
                not_exit = ~self.exit_game_cpu[glob_idx]
                mc_flag = (torch.rand(k, generator=self._cpu_gen) < self.mc_rand_frac) & not_exit
                if self.mc_rand_start_max > self.mc_rand_start_min:
                    mc_off = torch.randint(
                        self.mc_rand_start_min, self.mc_rand_start_max + 1, (k,),
                        generator=self._cpu_gen, dtype=torch.int32,
                    )
                else:
                    mc_off = torch.full((k,), self.mc_rand_start_min, dtype=torch.int32)
                mc_len = torch.randint(
                    self.mc_rand_min, self.mc_rand_max + 1, (k,),
                    generator=self._cpu_gen, dtype=torch.int32,
                )
                mc_start = torch.where(mc_flag, cur_turn[loc_idx] + mc_off, torch.full((k,), -1, dtype=torch.int32))
                mc_until = torch.where(mc_flag, mc_start + mc_len, torch.full((k,), -1, dtype=torch.int32))
            else:
                mc_flag = torch.zeros(k, dtype=torch.bool)
                mc_start = torch.full((k,), -1, dtype=torch.int32)
                mc_until = torch.full((k,), -1, dtype=torch.int32)
            self.mc_has_rand_cpu[glob_idx] = mc_flag
            self.mc_rand_start_cpu[glob_idx] = mc_start
            self.mc_rand_until_cpu[glob_idx] = mc_until
            self._game_inited_cpu[glob_idx] = True

            # Sync tiny reset slices to device
            g_dev = glob_idx.to(self.device, non_blocking=True)
            self.game_temp[g_dev] = t_new.to(self.device, non_blocking=True)
            self.opp_drop[g_dev] = d_new.to(self.device, non_blocking=True)

            # Item 7: Persistent per-game opponent policy-head parameter noise
            if self.opp_param_noise > 0.0:
                sig_mv = self.opp_param_noise * w_mv_std
                sig_sw = self.opp_param_noise * w_sw_std
                sig_b = self.opp_param_noise * 0.25
                dw_mv = torch.randn((k, self._k_out, self.cfg.d), generator=self._cpu_gen) * sig_mv
                db_mv = torch.randn((k, self._k_out), generator=self._cpu_gen) * sig_b
                dw_sw = torch.randn((k, self._k_out, self.cfg.d), generator=self._cpu_gen) * sig_sw
                db_sw = torch.randn((k, self._k_out), generator=self._cpu_gen) * sig_b
                self.dW_move[g_dev] = dw_mv.to(self.device, non_blocking=True)
                self.db_move[g_dev] = db_mv.to(self.device, non_blocking=True)
                self.dW_switch[g_dev] = dw_sw.to(self.device, non_blocking=True)
                self.db_switch[g_dev] = db_sw.to(self.device, non_blocking=True)

        has_rand = self.mc_has_rand_cpu[g0:g1]
        start = self.mc_rand_start_cpu[g0:g1]
        until = self.mc_rand_until_cpu[g0:g1]
        in_rand_g = has_rand & (cur_turn >= start) & (cur_turn < until)
        post_g = has_rand & (cur_turn >= until)
        if self.device.type == "cpu":
            return in_rand_g.clone(), post_g.clone()
        return in_rand_g.to(self.device, non_blocking=True), post_g.to(self.device, non_blocking=True)

    @torch.no_grad()
    def _eval_opp_slot(
        self,
        slot_idx: torch.Tensor,
        g0: int,
        r0: int,
        r1: int,
        raw_i: dict,
        ids: torch.Tensor,
        floats: torch.Tensor,
        legal: torch.Tensor,
        legal_m: torch.Tensor,
        first: torch.Tensor,
        opp_model: LoxiasModel,
        opp_player,
        slot_side_cpu: torch.Tensor,
        slot_side_dev: torch.Tensor,
        pool_h: torch.Tensor | None,
        amp: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run one opponent slot (uniform, PFSP, or noisy self-play) on its static lane rows."""
        if opp_player is not None:
            fs_cpu = slot_side_cpu[r0:r1]
            fs = slot_side_dev[r0:r1]
            reset_p = fs & first
            pool_h[r0:r1] = torch.where(reset_p[:, None], torch.zeros_like(pool_h[r0:r1]), pool_h[r0:r1])
            p_rows_cpu = torch.nonzero(fs_cpu & raw_i["valid"].bool()).reshape(-1)
            if p_rows_cpu.numel() == 0:
                return torch.empty(0, 9, dtype=torch.float32, device=self.device), torch.empty(0, dtype=torch.long, device=self.device)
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
            pl_sub, hn_sub = opp_player(o_sub, local_idx, pool_h[g_rows], amp)
            pool_h[g_rows] = hn_sub
            pl_sub = pl_sub.float()
            leg_sub = legal_m[p_rows]
            bad_p = torch.isnan(pl_sub).any(-1) | ~torch.isfinite(pl_sub).any(-1)
            pl_sub = torch.where(bad_p[:, None], torch.where(leg_sub, 0.0, float("-inf")), pl_sub)
            return pl_sub, p_rows

        # Stateless LoxiasModel opponent: skip invalid & forced-single-action rows when forced_skip=True (bit-exact!)
        if self.forced_skip:
            act_m = (raw_i["valid"].bool() & (~raw_i["forced"].bool())).to(self.device, non_blocking=True)
            eval_idx = slot_idx[act_m[slot_idx]]
            if eval_idx.numel() == 0:
                return torch.empty(0, 9, dtype=torch.float32, device=self.device), eval_idx
        else:
            eval_idx = slot_idx

        if self.opp_param_noise > 0.0:
            g_idx = g0 + (eval_idx >> 1)
            fn_n = _act_policy_noisy if eval_idx.numel() <= 1 else self.act_pol_noisy_fn
            pl, _ = fn_n(
                opp_model,
                ids[eval_idx],
                floats[eval_idx],
                legal[eval_idx],
                self.dW_move[g_idx],
                self.db_move[g_idx],
                self.dW_switch[g_idx],
                self.db_switch[g_idx],
                amp,
            )
        else:
            fn_p = _act_policy_only if eval_idx.numel() <= 1 else self.act_pol_fn
            pl, _ = fn_p(opp_model, ids[eval_idx], floats[eval_idx], legal[eval_idx], amp)
        pl = pl.float()
        p_leg_m = legal_m[eval_idx]
        bad_p = torch.isnan(pl).any(-1) | ~torch.isfinite(pl).any(-1)
        pl = torch.where(bad_p[:, None], torch.where(p_leg_m, 0.0, float("-inf")), pl)
        return pl, eval_idx

    def _process_finished(self, t_prev: int, i: int, res, cpu_slot: dict) -> None:
        (r0, r1), (g0, g1) = self.rows[i], self.gm[i]
        ended_i = self.obs[i]["ended"].bool()
        outcome_i = self.obs[i]["outcome"]
        cpu_slot["ended"][t_prev, g0:g1] = ended_i
        cpu_slot["outcome"][t_prev, g0:g1] = outcome_i
        if self.track_teams and bool(ended_i.any()):
            et, ep = self.envs[i].read_ended_teams()
            cpu_slot["ended_teams"][t_prev, g0:g1] = et
            cpu_slot["ended_probs"][t_prev, g0:g1] = ep
        if res is not None:
            eg_rows, eg_vals = res
            if eg_rows.numel() > 0:
                cpu_slot["eg_val"][t_prev, r0 + eg_rows] = eg_vals
                cpu_slot["eg_ok"][t_prev, r0 + eg_rows] = True

    @torch.no_grad()
    def _run_1ply_qre_batch(
        self,
        env,
        raw_i: dict,
        sel: torch.Tensor,
        logits: torch.Tensor,
        legal_m: torch.Tensor,
        ema_model: LoxiasModel,
        amp: bool,
        worlds: int = 2,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        """Multi-world 1-ply 4x4 qre_blend solver (matches +32 Elo pdeep_qre d=1 operator).

        Runs ONE parallel env.branch across all active (m, w, ko, kp) pairs with player-view determinization,
        evaluates leaves with EMA (50/50 GAE + MC ensemble), handles post-KO opponent-view flips, and returns
        (solved_rows [M_ok], x_full [M_ok, 9], v_qre [M_ok]).
        """
        M = int(sel.numel())
        if M == 0 or ema_model is None:
            return None, None, None
        K = self.cf_k
        W = max(1, int(worlds))

        opp_sel = sel ^ 1
        raw_val_dev = raw_i["valid"].to(self.device, non_blocking=True).bool() if self.device.type != "cpu" else raw_i["valid"].bool()
        opp_has_dec = raw_val_dev[opp_sel]

        own_lg = logits[sel].masked_fill(~legal_m[sel], -1e9)
        opp_lg = logits[opp_sel].masked_fill(~legal_m[opp_sel], -1e9)
        own_p_full = torch.softmax(own_lg, dim=-1).masked_fill(~legal_m[sel], 0.0)
        opp_p_full = torch.softmax(opp_lg, dim=-1).masked_fill(~legal_m[opp_sel], 0.0)

        own_topv, own_topa = torch.topk(own_lg, k=K, dim=-1)  # [M, K]
        opp_topv, opp_topa = torch.topk(opp_lg, k=K, dim=-1)  # [M, K]
        m_own = own_topv > -1e8
        m_opp = (opp_topv > -1e8) & opp_has_dec[:, None]
        m_opp[:, 0] = m_opp[:, 0] | (~opp_has_dec)
        opp_topa = torch.where(opp_has_dec[:, None], opp_topa, torch.zeros_like(opp_topa))

        p0_top = own_p_full.gather(-1, own_topa) * m_own.float()
        q0_top = opp_p_full.gather(-1, opp_topa) * m_opp.float()
        q0_top[:, 0] = torch.where(opp_has_dec, q0_top[:, 0], torch.ones_like(q0_top[:, 0]))

        # Active (m, ko, kp) pairs tiled across W determinized worlds
        pair_m = m_own[:, :, None] & m_opp[:, None, :]  # [M, K, K]
        p_idx = torch.nonzero(pair_m, as_tuple=False)   # [N_pair, 3]
        N_pair = int(p_idx.shape[0])
        if N_pair == 0:
            return None, None, None

        pm_base, pko_base, pkp_base = p_idx[:, 0], p_idx[:, 1], p_idx[:, 2]
        pw = torch.arange(W, device=self.device).repeat_interleave(N_pair)
        pm = pm_base.repeat(W)
        pko = pko_base.repeat(W)
        pkp = pkp_base.repeat(W)
        N_br = int(pm.numel())

        sel_rows = sel[pm]
        br_games = (sel_rows >> 1).cpu()
        br_players = (sel_rows & 1).cpu()
        br_own = own_topa[pm, pko].cpu()
        br_opp = opp_topa[pm, pkp].cpu()
        br_seeds = torch.randint(1, 2**31 - 1, (N_br,), generator=self._cpu_gen, dtype=torch.int64)
        det_mw = torch.randint(1, 2**31 - 1, (M, W), generator=self._cpu_gen, dtype=torch.int64)
        br_dets = det_mw[pm.cpu(), pw.cpu()]

        out = env.branch(br_games, br_players, br_own, br_opp, br_seeds, det_seeds=br_dets, det_for=br_players)
        ended_cpu = out["ended"].bool()
        valid_cpu = out["valid"].bool()
        outcome_cpu = out["outcome"].float()
        mine_cpu = torch.where(br_players == 0, outcome_cpu, -outcome_cpu)

        vals = torch.zeros(N_br, dtype=torch.float32, device=self.device)
        ok_br = ended_cpu.clone()
        if bool(ended_cpu.any()):
            e_idx = torch.nonzero(ended_cpu, as_tuple=False).squeeze(1)
            vals[e_idx.to(self.device)] = mine_cpu[e_idx].to(self.device)

        def _eval_leaves_chunked(ids_c, fl_c, leg_c) -> torch.Tensor:
            n_c = ids_c.shape[0]
            out_v = torch.empty(n_c, dtype=torch.float32, device=self.device)
            bs_ev = 4096
            for j in range(0, n_c, bs_ev):
                sl = slice(j, min(j + bs_ev, n_c))
                ci = ids_c[sl].to(self.device, non_blocking=True)
                cf = fl_c[sl].to(self.device, non_blocking=True)
                cl = leg_c[sl].to(self.device, non_blocking=True)
                cl[cl.sum(-1) == 0, 0] = 1
                # Use calibrated EMA value_head (compiled when available; never pollute 1-ply teacher with noisy MC heads)
                v_gae, _ = self.ema_val_fn(ema_model, ci, cf, cl, amp)
                out_v[sl] = v_gae
            return out_v

        need_v = (~ended_cpu) & valid_cpu
        if bool(need_v.any()):
            nv_idx = torch.nonzero(need_v, as_tuple=False).squeeze(1)
            vals[nv_idx.to(self.device)] = _eval_leaves_chunked(out["ids"][nv_idx], out["floats"][nv_idx], out["legal"][nv_idx])
            ok_br[nv_idx] = True

        miss = (~ended_cpu) & (~valid_cpu)
        if bool(miss.any()):
            mi_idx = torch.nonzero(miss, as_tuple=False).squeeze(1)
            out_o = env.branch(
                br_games[mi_idx],
                (1 - br_players[mi_idx]).to(torch.uint8),
                br_opp[mi_idx],
                br_own[mi_idx],
                br_seeds[mi_idx],
                det_seeds=br_dets[mi_idx],
                det_for=br_players[mi_idx],
            )
            ov = out_o["valid"].bool()
            if bool(ov.any()):
                ov_loc = torch.nonzero(ov, as_tuple=False).squeeze(1)
                v_o = _eval_leaves_chunked(out_o["ids"][ov_loc], out_o["floats"][ov_loc], out_o["legal"][ov_loc])
                vals[mi_idx[ov_loc].to(self.device)] = -v_o
                ok_br[mi_idx[ov_loc]] = True

        # Average payoff matrix across the W determinized worlds
        Q_w = torch.zeros(M, W, K, K, dtype=torch.float32, device=self.device)
        Q_w[pm, pw, pko, pkp] = vals
        ok_w = torch.ones(M, W, K, K, dtype=torch.bool, device=self.device)
        ok_w[pm, pw, pko, pkp] = ok_br.to(self.device)
        pos_ok = ok_w.all(dim=-1).all(dim=-1).all(dim=-1)
        if not bool(pos_ok.any()):
            return None, None, None

        Q_avg = Q_w[pos_ok].mean(dim=1)  # [M_ok, K, K]
        x_top, v_qre = solve_matrix_qre_blend(
            Q_avg, p0_top[pos_ok], q0_top[pos_ok], m_own[pos_ok], m_opp[pos_ok],
            alpha=self.exit_qre_alpha, value_scale=self.exit_value_scale, iters=16,
        )
        # Scatter top-K probabilities back into full 9-slot legal action distribution
        x_full = torch.zeros((x_top.shape[0], 9), dtype=torch.float32, device=self.device)
        x_full.scatter_add_(1, own_topa[pos_ok], x_top)
        x_full = x_full * legal_m[sel[pos_ok]].float()
        x_full = x_full / x_full.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        return sel[pos_ok], x_full, v_qre

    @torch.no_grad()
    def _run_1ply_cf(
        self,
        env,
        raw_i: dict,
        r0: int,
        r1: int,
        logits: torch.Tensor,
        legal_m: torch.Tensor,
        train_valid: torch.Tensor,
        forced: torch.Tensor,
        in_rand_r: torch.Tensor,
        ema_model: LoxiasModel,
        amp: bool,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        """Run unified 1-ply QRE backup on ALL active ExIt-game learner rows + sampled PPO counterfactual rows."""
        if ema_model is None:
            return None, None, None
        exit_row_l = self.exit_row[r0:r1]
        base_elig = train_valid & (~forced) & (~in_rand_r) & (legal_m.sum(-1) > 1)

        sel_parts = []
        # 1) Active 1-ply QRE searched games: search every non-trivial decision (skipping max_p >= exit_skip_prior)
        if self.exit_game_frac > 0.0:
            ex_elig = base_elig & exit_row_l
            if bool(ex_elig.any()):
                ex_idx = torch.nonzero(ex_elig, as_tuple=False).squeeze(1)
                if self.exit_skip_prior < 1.0:
                    p_ex = torch.softmax(logits[ex_idx].masked_fill(~legal_m[ex_idx], -1e9), dim=-1)
                    keep_ex = p_ex.max(dim=-1).values < self.exit_skip_prior
                    ex_idx = ex_idx[keep_ex]
                if ex_idx.numel() > 0:
                    sel_parts.append(ex_idx)

        # 2) Sampled PPO counterfactual states (scaled by cf_every so total CF samples/iter stays constant with fewer syncs)
        if self.cf_max_per_lane > 0:
            ppo_elig = base_elig & (~exit_row_l)
            ppo_idx = torch.nonzero(ppo_elig, as_tuple=False).squeeze(1)
            n_el = int(ppo_idx.numel())
            if n_el > 0:
                m_cap = self.cf_max_per_lane * self.cf_every
                m_want = min(m_cap, max(1, round(n_el * self.cf_frac * self.cf_every)))
                if m_want < n_el:
                    perm = torch.randperm(n_el, generator=self._cpu_gen)[:m_want].to(self.device)
                    ppo_idx = ppo_idx[perm]
                sel_parts.append(ppo_idx)

        if not sel_parts:
            return None, None, None
        sel = torch.cat(sel_parts, dim=0)
        return self._run_1ply_qre_batch(env, raw_i, sel, logits, legal_m, ema_model, amp, worlds=self.exit_worlds)

    @torch.no_grad()
    def run(
        self,
        model: LoxiasModel,
        amp: bool,
        generator: torch.Generator,
        ema_model: LoxiasModel | None = None,
        slot: int = 0,
        return_result: bool = False,
    ) -> dict:
        t_run0 = time.time()
        model.eval()
        if ema_model is not None:
            ema_model.eval()
        slot_i = slot % self.n_bufs
        b = self.bufs[slot_i]
        cs = self._cpu_slots[slot_i]
        cs["eg_ok"].zero_()
        cs["eg_val"].zero_()
        b["cf_ok"].zero_()
        b["cf_val"].zero_()
        b["exit_pi_ok"].zero_()
        b["exit_pi"].zero_()
        b["is_exit_game"].zero_()
        pending = [False] * len(self.envs)

        # Reference policy-head weight scale for Item 7 persistent parameter noise
        min_std = 1.0 / math.sqrt(self.cfg.d)
        raw_mv_std, raw_sw_std = model.policy_weight_stds()
        w_mv_std = max(raw_mv_std, min_std)
        w_sw_std = max(raw_sw_std, min_std)

        for t in range(self.turns):
            for i, env in enumerate(self.envs):
                (r0, r1), (g0, g1) = self.rows[i], self.gm[i]
                if pending[i]:
                    res = self._workers[i].wait()
                    pending[i] = False
                    self._process_finished(t - 1, i, res, cs)

                raw_i = self.obs[i]
                R_lane = r1 - r0
                in_rand_g, mc_post_g = self._reset_games_lane(g0, g1, raw_i, w_mv_std, w_sw_std)
                ids, floats, legal_u8, legal, valid, forced, first = self._prepare_obs(raw_i)
                legal_m = legal.bool()

                if self.collect_priv:
                    pid = raw_i["priv_ids"].clone() if self.device.type == "cpu" else raw_i["priv_ids"].to(self.device, non_blocking=True)
                    pfl = raw_i["priv_floats"].clone() if self.device.type == "cpu" else raw_i["priv_floats"].to(self.device, non_blocking=True)

                logits = torch.where(legal_m, 0.0, float("-inf"))
                value = torch.zeros((R_lane, 3), dtype=torch.float32, device=self.device)
                q_exp_l = torch.full((R_lane,), 0.5, dtype=torch.float32, device=self.device) if self.use_sarsa_q else None
                q_spread_l = torch.zeros((R_lane,), dtype=torch.float32, device=self.device) if self.use_sarsa_q else None
                q_prob_l = torch.full((R_lane, 9), 0.5, dtype=torch.float32, device=self.device) if self.use_sarsa_q else None

                # 1+2) Fused learner + noisy self-play opponent forward on `model` (eliminates 64 extra passes/iter!)
                l_idx = self._learner_idx[i]
                sp_idx = self._sp_opp_idx[i]
                use_merged_sp = (not self.forced_skip) and (self.opp_param_noise > 0.0) and (sp_idx.numel() > 0) and (l_idx.numel() > 0)
                if use_merged_sp:
                    m_idx = self._learner_sp_idx[i]
                    n_l = int(l_idx.numel())
                    g_sp = self._sp_opp_g[i]
                    z_dw = torch.zeros((n_l, self._k_out, self.cfg.d), dtype=torch.float32, device=self.device)
                    z_db = torch.zeros((n_l, self._k_out), dtype=torch.float32, device=self.device)
                    dw_m = torch.cat([z_dw, self.dW_move[g_sp]], dim=0)
                    db_m = torch.cat([z_db, self.db_move[g_sp]], dim=0)
                    dw_s = torch.cat([z_dw, self.dW_switch[g_sp]], dim=0)
                    db_s = torch.cat([z_db, self.db_switch[g_sp]], dim=0)
                    if self.use_sarsa_q:
                        m_lg, m_val, m_q = self.act_merged_q_fn(model, ids[m_idx], floats[m_idx], legal[m_idx], dw_m, db_m, dw_s, db_s, amp)
                        l_q = m_q[:n_l].float()
                    else:
                        m_lg, m_val = self.act_merged_fn(model, ids[m_idx], floats[m_idx], legal[m_idx], dw_m, db_m, dw_s, db_s, amp)
                        l_q = None
                    m_lg = m_lg.float()
                    l_logits = m_lg[:n_l]
                    l_value = m_val[:n_l].float()
                    sp_lg = m_lg[n_l:]
                    l_leg_m = legal_m[l_idx]
                    l_bad = torch.isnan(l_logits).any(-1) | ~torch.isfinite(l_logits).any(-1) | ~torch.isfinite(l_value).all(-1)
                    l_logits = torch.where(l_bad[:, None], torch.where(l_leg_m, 0.0, float("-inf")), l_logits)
                    l_value = torch.where(l_bad[:, None], torch.zeros_like(l_value), l_value)
                    self.bad_rows = self.bad_rows + (l_bad & valid[l_idx]).sum()
                    logits.index_copy_(0, l_idx, l_logits)
                    value.index_copy_(0, l_idx, l_value)
                    sp_leg_m = legal_m[sp_idx]
                    sp_bad = torch.isnan(sp_lg).any(-1) | ~torch.isfinite(sp_lg).any(-1)
                    sp_lg = torch.where(sp_bad[:, None], torch.where(sp_leg_m, 0.0, float("-inf")), sp_lg)
                    logits.index_copy_(0, sp_idx, sp_lg)
                    if l_q is not None:
                        l_qp = torch.sigmoid(torch.where(torch.isfinite(l_q), l_q, torch.zeros_like(l_q)))
                        l_p1 = torch.softmax(l_logits.masked_fill(~l_leg_m, -1e9), dim=-1).masked_fill(~l_leg_m, 0.0)
                        l_qexp = (l_p1 * l_qp).sum(dim=-1)
                        l_qsp = 2.0 * (l_p1 * (l_qp - l_qexp.unsqueeze(-1)).abs()).sum(dim=-1)
                        q_exp_l.index_copy_(0, l_idx, l_qexp)
                        q_spread_l.index_copy_(0, l_idx, l_qsp)
                        q_prob_l.index_copy_(0, l_idx, l_qp)
                else:
                    if self.forced_skip and l_idx.numel() > 0:
                        l_idx = l_idx[valid[l_idx]]
                    if l_idx.numel() > 0:
                        if self.use_sarsa_q:
                            fn_q = _act_forward_q if l_idx.numel() <= 1 else self.act_q_fn
                            l_logits, l_value, l_q = fn_q(model, ids[l_idx], floats[l_idx], legal[l_idx], amp)
                            l_q = l_q.float()
                        else:
                            fn_a = _act_forward if l_idx.numel() <= 1 else self.act_fn
                            l_logits, l_value = fn_a(model, ids[l_idx], floats[l_idx], legal[l_idx], amp)
                            l_q = None
                        l_logits, l_value = l_logits.float(), l_value.float()
                        l_leg_m = legal_m[l_idx]
                        l_bad = torch.isnan(l_logits).any(-1) | ~torch.isfinite(l_logits).any(-1) | ~torch.isfinite(l_value).all(-1)
                        l_logits = torch.where(l_bad[:, None], torch.where(l_leg_m, 0.0, float("-inf")), l_logits)
                        l_value = torch.where(l_bad[:, None], torch.zeros_like(l_value), l_value)
                        self.bad_rows = self.bad_rows + (l_bad & valid[l_idx]).sum()
                        logits.index_copy_(0, l_idx, l_logits)
                        value.index_copy_(0, l_idx, l_value)
                        if l_q is not None:
                            l_qp = torch.sigmoid(torch.where(torch.isfinite(l_q), l_q, torch.zeros_like(l_q)))
                            l_p1 = torch.softmax(l_logits.masked_fill(~l_leg_m, -1e9), dim=-1).masked_fill(~l_leg_m, 0.0)
                            l_qexp = (l_p1 * l_qp).sum(dim=-1)
                            l_qsp = 2.0 * (l_p1 * (l_qp - l_qexp.unsqueeze(-1)).abs()).sum(dim=-1)
                            q_exp_l.index_copy_(0, l_idx, l_qexp)
                            q_spread_l.index_copy_(0, l_idx, l_qsp)
                            q_prob_l.index_copy_(0, l_idx, l_qp)

                    # 2) Self-play opponent rows with Item 7 persistent parameter noise (fallback when forced_skip=True)
                    if sp_idx.numel() > 0:
                        pl_sp, sp_rows = self._eval_opp_slot(
                            sp_idx, g0, r0, r1, raw_i, ids, floats, legal, legal_m, first,
                            model, None, self.sp_opp_side_cpu, self.sp_opp_side, None, amp,
                        )
                        if sp_rows is not None and sp_rows.numel() > 0:
                            logits.index_copy_(0, sp_rows, pl_sp)

                # 3) Uniform historical opponent slot (40%)
                u_idx = self._unif_idx[i]
                if u_idx.numel() > 0:
                    u_mdl = self.pool_model_unif if self.pool_model_unif is not None else model
                    pl_u, u_rows = self._eval_opp_slot(
                        u_idx, g0, r0, r1, raw_i, ids, floats, legal, legal_m, first,
                        u_mdl, self.pool_player_unif, self.unif_side_cpu, self.unif_side, self.pool_h_unif, amp,
                    )
                    if u_rows is not None and u_rows.numel() > 0:
                        logits.index_copy_(0, u_rows, pl_u)

                # 4) PFSP exploitability opponent slot (40%)
                p_idx = self._pfsp_idx[i]
                if p_idx.numel() > 0:
                    p_mdl = self.pool_model_pfsp if self.pool_model_pfsp is not None else model
                    pl_p, p_rows = self._eval_opp_slot(
                        p_idx, g0, r0, r1, raw_i, ids, floats, legal, legal_m, first,
                        p_mdl, self.pool_player_pfsp, self.pfsp_side_cpu, self.pfsp_side, self.pool_h_pfsp, amp,
                    )
                    if p_rows is not None and p_rows.numel() > 0:
                        logits.index_copy_(0, p_rows, pl_p)

                # Expand per-game flags to per-row [R_lane]
                in_rand_r = in_rand_g.repeat_interleave(2)
                mc_post_r = mc_post_g.repeat_interleave(2)
                opp_side_l = self.opp_side[r0:r1]

                opp_drop_r = self.opp_drop[g0:g1].repeat_interleave(2) & opp_side_l & (~in_rand_r)

                # Learner training validity mask:
                # - Never train on pool opponent rows (unif or pfsp)
                # - Never train on perturbed self-play opponent rows (param noise or logit dropout)
                if self.opp_param_noise > 0.0:
                    train_valid = valid & (~opp_side_l)
                else:
                    train_valid = valid & (~self.unif_side[r0:r1]) & (~self.pfsp_side[r0:r1]) & (~opp_drop_r)

                # v9.5 Option 2B: Unified 1-ply QRE backup on Active ExIt searched games + PPO counterfactuals
                cf_rows = cf_pis = cf_vals = None
                run_cf_now = (self.exit_game_frac > 0.0) or ((self.cf_max_per_lane > 0) and (t % self.cf_every == 0))
                if run_cf_now and ema_model is not None:
                    cf_rows, cf_pis, cf_vals = self._run_1ply_cf(
                        env, raw_i, r0, r1, logits, legal_m, train_valid, forced, in_rand_r, ema_model, amp,
                    )
                    if cf_rows is not None and cf_rows.numel() > 0:
                        b["cf_val"][t, r0 + cf_rows] = cf_vals
                        b["cf_ok"][t, r0 + cf_rows] = True
                        b["exit_pi"][t, r0 + cf_rows] = cf_pis.half()
                        b["exit_pi_ok"][t, r0 + cf_rows] = True

                # Item 4: Opponent logit dropout (20% of games, per-decision Gaussian noise on opponent logits)
                if self.opp_logit_noise > 0.0 and self.opp_dropout_frac > 0.0:
                    g_noise = torch.randn(logits.shape, device=self.device, generator=generator) * self.opp_logit_noise
                    logits = torch.where(opp_drop_r[:, None] & legal_m, logits + g_noise, logits)

                # Item 1 (T_g in [0.4, 1.6]) + Item 5 (T=3.0 during 4..10 turn MC random burst for BOTH sides)
                base_temp_r = self.game_temp[g0:g1].repeat_interleave(2)
                eff_temp_r = torch.where(in_rand_r, torch.full_like(base_temp_r, self.mc_rand_temp), base_temp_r)
                scaled_logits = (logits / eff_temp_r[:, None]).masked_fill(~legal_m, float("-inf"))
                logp = torch.log_softmax(scaled_logits, -1)
                action = torch.multinomial(logp.exp(), 1, generator=generator).squeeze(-1)

                # On Active 1-Ply QRE Searched Games, actually PLAY the searched action from x_qre!
                exit_row_l = self.exit_row[r0:r1]
                if cf_rows is not None and cf_rows.numel() > 0 and self.exit_game_frac > 0.0:
                    is_ex_cf = exit_row_l[cf_rows]
                    if bool(is_ex_cf.any()):
                        ex_r = cf_rows[is_ex_cf]
                        ex_p = cf_pis[is_ex_cf]
                        if self.exit_act_temp <= 0.0:
                            ex_act = ex_p.argmax(dim=-1)
                        else:
                            ex_lg = (ex_p.clamp_min(1e-8).log() / self.exit_act_temp).masked_fill(~legal_m[ex_r], float("-inf"))
                            ex_act = torch.multinomial(torch.softmax(ex_lg, dim=-1), 1, generator=generator).squeeze(-1)
                        action[ex_r] = ex_act
                act_host = action.to(torch.uint8).cpu()

                # Dynamic skip_events when no recurrent pool player needs events
                stateless_u = (self.pool_player_unif is None) or bool(getattr(self.pool_player_unif, "stateless", False))
                stateless_p = (self.pool_player_pfsp is None) or bool(getattr(self.pool_player_pfsp, "stateless", False))
                want_skip = stateless_u and stateless_p and (not self.has_recurrent_pool or t + 1 < self.turns)
                if want_skip != self._lane_skip[i]:
                    env.set_skip_events(want_skip)
                    self._lane_skip[i] = want_skip

                probs_f = torch.softmax(value, -1)
                resign_host = None
                if self.resign_thresh > 0.0:
                    wp_l = probs_f[:, 0] + 0.5 * probs_f[:, 2]
                    nr_r = self.no_resign[g0:g1].repeat_interleave(2)
                    can_res = train_valid & (~forced) & (~in_rand_r) & (~nr_r) & (wp_l < self.resign_thresh)
                    st_l = self.resign_streak[r0:r1]
                    st_new = torch.where(can_res, st_l + 1, torch.zeros_like(st_l))
                    self.resign_streak[r0:r1] = st_new
                    do_res = can_res & (st_new >= 2)
                    # pkrl_step_resign expects [G_lane] int8: +1 = P1 wins (P2 resigned), -1 = P2 wins (P1 resigned), 0 = continue
                    p1_res = do_res[0::2]
                    p2_res = do_res[1::2]
                    res_g = torch.zeros(p1_res.shape, dtype=torch.int8, device=self.device)
                    res_g = torch.where(p1_res & (~p2_res), torch.full_like(res_g, -1), res_g)
                    res_g = torch.where(p2_res & (~p1_res), torch.ones_like(res_g), res_g)
                    # Check on CPU after copy (avoids a separate GPU->CPU boolean sync stall every turn!)
                    res_cpu = res_g.cpu()
                    n_res = int((res_cpu != 0).sum())
                    if n_res > 0:
                        self.resigned_total += n_res
                        resign_host = res_cpu

                pre_fn = (lambda e=env, m=self.ovo_per_lane, nb=self.eg_rescore: e.rescore_1v1(m, nb)) if self.ovo_per_lane > 0 else None
                self._workers[i].submit(act_host, resign=resign_host, pre=pre_fn)
                pending[i] = True

                opp_cls = oppact_classes(ids, valid, action, self.n_moves, self.n_species)
                probs = probs_f.half()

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
                b["temp"][t, r0:r1] = eff_temp_r.half()
                b["probs"][t, r0:r1] = probs
                b["in_mc_rand"][t, r0:r1] = in_rand_r
                b["mc_post"][t, r0:r1] = mc_post_r
                b["is_exit_game"][t, r0:r1] = exit_row_l
                if self.use_sarsa_q:
                    b["q_exp"][t, r0:r1] = q_exp_l.half()
                    b["q_spread"][t, r0:r1] = q_spread_l.half()
                    b["q_taken"][t, r0:r1] = q_prob_l.gather(-1, action[:, None]).squeeze(-1).half()
                if self.collect_priv:
                    b["priv_ids"][t, r0:r1] = pid
                    b["priv_floats"][t, r0:r1] = pfl.half()

        for i in range(len(self.envs)):
            if pending[i]:
                res = self._workers[i].wait()
                pending[i] = False
                self._process_finished(self.turns - 1, i, res, cs)

        b["ended"].copy_(cs["ended"], non_blocking=True)
        b["outcome"].copy_(cs["outcome"], non_blocking=True)
        b["eg_val"].copy_(cs["eg_val"], non_blocking=True)
        b["eg_ok"].copy_(cs["eg_ok"], non_blocking=True)

        # Compute per-slot league winrates for uniform & PFSP pool updates
        learner_p1 = ~self.opp_side_cpu[0::2]
        out_f = cs["outcome"].float()
        score = (torch.where(learner_p1[None, :], out_f, -out_f) + 1.0) / 2.0
        ended_u = cs["ended"] & self.unif_game_cpu[None, :]
        ended_p = cs["ended"] & self.pfsp_game_cpu[None, :]
        unif_stats = (int(ended_u.sum()), float((score * ended_u).sum()))
        pfsp_stats = (int(ended_p.sum()), float((score * ended_p).sum()))

        # Bootstrap value & raw observations for running games (also needed for EMA consistency, MC & SARSA Q heads)
        vs, fs_list, ps, b_ids, b_fl, b_leg, b_qexp = [], [], [], [], [], [], []
        for i in range(len(self.envs)):
            raw_i = self.obs[i]
            ids, floats, _, legal, valid, _, first = self._prepare_obs(raw_i)
            if self.use_sarsa_q:
                lg_b, value, q_b = self.act_q_fn(model, ids, floats, legal, amp)
                lg_b, value, q_b = lg_b.float(), value.float(), q_b.float()
                leg_bm = legal.bool()
                p1_b = torch.softmax(lg_b.masked_fill(~leg_bm, -1e9), dim=-1).masked_fill(~leg_bm, 0.0)
                qp_b = torch.sigmoid(torch.where(torch.isfinite(q_b), q_b, torch.zeros_like(q_b)))
                b_qexp.append((p1_b * qp_b).sum(dim=-1))
            else:
                _, value = self.act_fn(model, ids, floats, legal, amp)
                value = value.float()
            value = torch.where(torch.isfinite(value).all(-1, keepdim=True), value, torch.zeros_like(value))
            vs.append(valid)
            fs_list.append(first)
            ps.append(torch.softmax(value, -1))
            b_ids.append(ids)
            b_fl.append(floats.half())
            b_leg.append(legal)
        raw_valid = torch.cat(vs)
        if self.opp_param_noise > 0.0:
            boot_valid = raw_valid & (~self.opp_side)
        else:
            boot_valid = raw_valid & (~self.unif_side) & (~self.pfsp_side)
        boot = {
            "valid": boot_valid,
            "raw_valid": raw_valid,
            "first": torch.cat(fs_list),
            "probs": torch.cat(ps),
            "ids": torch.cat(b_ids),
            "floats": torch.cat(b_fl),
            "legal": torch.cat(b_leg),
        }
        if self.use_sarsa_q:
            boot["q_exp"] = torch.cat(b_qexp)
        t_act = time.time() - t_run0
        if not return_result:
            self.boot = boot
            self.last_unif_stats = unif_stats
            self.last_pfsp_stats = pfsp_stats
            self._ended = cs["ended"]
            self._outcome = cs["outcome"]
            self._ended_teams = cs["ended_teams"]
            self._ended_probs = cs["ended_probs"]
            return b
        return {
            "buf": b,
            "boot": boot,
            "unif_stats": unif_stats,
            "pfsp_stats": pfsp_stats,
            "ended_cpu": cs["ended"],
            "outcome_cpu": cs["outcome"],
            "ended_teams_cpu": cs["ended_teams"],
            "ended_probs_cpu": cs["ended_probs"],
            "t_act": t_act,
            "slot": slot_i,
        }


def ht_subsample(
    adv_abs: torch.Tensor,
    eligible: torch.Tensor,
    must_keep: torch.Tensor,
    top_frac: float,
    low_frac: float,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Unbiased 1/p Horvitz-Thompson stratified advantage subsampling (v11).

    Deterministically keeps the top `top_frac` highest-|adv| eligible rows (plus `must_keep` rows such as 1-ply
    counterfactuals) with inclusion probability p=1.0 (w=1.0), and samples `low_frac` of the remaining rows
    without replacement with exact HT weight w = n_low / k_low. Returns `(kept_idx [M], row_w [M])` where
    `row_w = raw_w * (M / N)` has mean 1.0 so microbatch means equal exact unbiased `sum(raw_w * L) / (N * bs / M)`.
    """
    n = int(adv_abs.numel())
    dev = adv_abs.device
    if n == 0 or top_frac <= 0.0 or top_frac >= 1.0 or low_frac >= 1.0:
        return torch.arange(n, dtype=torch.long, device=dev), torch.ones(n, dtype=torch.float32, device=dev)

    score = torch.where(eligible, adv_abs.float(), torch.full_like(adv_abs, -1.0, dtype=torch.float32))
    n_top = min(n, max(1, round(float(top_frac) * n)))
    top_idx = torch.topk(score, n_top, largest=True, sorted=False).indices
    in_det = torch.zeros(n, dtype=torch.bool, device=dev)
    in_det[top_idx] = True
    if must_keep is not None:
        in_det |= must_keep.bool()

    det_idx = torch.nonzero(in_det, as_tuple=False).squeeze(1)
    low_pool = torch.nonzero(~in_det, as_tuple=False).squeeze(1)
    n_low = int(low_pool.numel())
    if n_low == 0:
        return torch.arange(n, dtype=torch.long, device=dev), torch.ones(n, dtype=torch.float32, device=dev)

    k_low = max(1, min(n_low, round(float(low_frac) * n_low)))
    perm_low = torch.randperm(n_low, generator=generator, device=dev)[:k_low]
    low_idx = low_pool[perm_low]
    w_low = float(n_low) / float(k_low)

    kept_idx = torch.cat([det_idx, low_idx], dim=0)
    raw_w = torch.cat([
        torch.ones(det_idx.numel(), dtype=torch.float32, device=dev),
        torch.full((k_low,), w_low, dtype=torch.float32, device=dev),
    ], dim=0)
    # Normalize to mean 1.0 over the M kept rows: raw_w.sum() == n exactly, so raw_w * (M / N) has mean 1.0
    m = int(kept_idx.numel())
    row_w = raw_w * (float(m) / float(n))
    return kept_idx, row_w


def q_spread_subsample(
    q_spread: torch.Tensor,
    eligible: torch.Tensor,
    must_keep: torch.Tensor | None,
    keep_frac: float,
    floor_frac: float,
    iteration: int,
    warmup: int = 15,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """oak-style pre-transition Q-spread row subsampling (unbiased for Policy + V + Q, ZERO IPS weights).

    Ranks states solely by pre-transition decision sensitivity S_1(s_t) = 2 * sum_a pi(a|s_t) |Q(s_t,a) - Q_bar(s_t)|
    (independent of the sampled action a_t and transition outcome), keeping:
      - During warmup (iteration <= warmup): `keep_frac` uniformly at random without replacement (+ `must_keep`).
      - After warmup: top `keep_frac - floor_frac` eligible rows by S_1(s_t) (+ `must_keep`), plus `floor_frac`
        uniformly at random without replacement from the remainder.
    Drops unselected rows BEFORE learner forward/backward (giving ~1/keep_frac learner speedup) with unit weights w=1.
    """
    n = int(q_spread.numel())
    dev = q_spread.device
    if n == 0 or keep_frac <= 0.0 or keep_frac >= 1.0:
        return torch.arange(n, dtype=torch.long, device=dev), torch.ones(n, dtype=torch.float32, device=dev)

    n_keep = max(1, min(n, round(float(keep_frac) * n)))
    in_det = torch.zeros(n, dtype=torch.bool, device=dev)
    if must_keep is not None:
        in_det |= must_keep.bool()

    if iteration > warmup and float(keep_frac) > float(floor_frac):
        n_top = max(0, min(n_keep, round(float(keep_frac - floor_frac) * n)))
        if n_top > 0:
            score = torch.where(eligible, q_spread.float(), torch.full_like(q_spread, -1.0, dtype=torch.float32))
            top_idx = torch.topk(score, min(n_top, n), largest=True, sorted=False).indices
            in_det[top_idx] = True

    det_idx = torch.nonzero(in_det, as_tuple=False).squeeze(1)
    rem_pool = torch.nonzero(~in_det, as_tuple=False).squeeze(1)
    n_rem = int(rem_pool.numel())
    n_rand = max(0, min(n_rem, n_keep - int(det_idx.numel())))
    if n_rand > 0:
        perm_rem = torch.randperm(n_rem, generator=generator, device=dev)[:n_rand]
        rand_idx = rem_pool[perm_rem]
        kept_idx = torch.cat([det_idx, rand_idx], dim=0)
    else:
        kept_idx = det_idx
    return kept_idx, torch.ones(int(kept_idx.numel()), dtype=torch.float32, device=dev)


# --------------------------------------------------------------------------- #
# Compiled Flat Training Step (Items 1, 3, 5, 6 + Aux Heads)
# --------------------------------------------------------------------------- #

def flat_ppo_step_v9(
    model: LoxiasModel,
    ids, floats, legal_u8, forced, action, lp_old, lp_cur, temp,
    adv, tgt_v, keep,
    mc_tgt, mc_w,
    cons_tgt, cons_ok,
    cf_val, cf_ok,
    exit_pi, exit_pi_ok, is_exit_game,
    oppact, priv_ids, priv_floats, ref_logp,
    kt_own, kt_own_m, kt_opp, kt_opp_m, kt_margin, kt_ok,
    amp: bool,
    clip: float,
    kl_coef: float,
    ent_floor: float,
    ent_floor_w: float,
    policy_weight: torch.Tensor,
    value_weight: float,
    mc_weight: float,
    mc_boot_prob: float,
    cons_weight: float,
    cf_weight: float,
    exit_pi_weight: float,
    oppact_weight: float,
    katago_weight: float,
    belief_weight: float,
    ref_kl_weight: torch.Tensor,
    belief_mix: torch.Tensor,
    use_bel_mix: bool = False,
    q_tgt=None,
    q_ok=None,
    q_weight: float = 0.0,
    as_magnet_w: float = 0.0,
    row_w=None,
    opp_pol_weight: float = 0.0,
    joint_q_weight: float = 0.0,
    v12_aux_weight: float = 0.0,
    priv_critic_weight: float = 0.0,
    pp_usage_tgt=None,
    pp_margin_tgt=None,
    pp_ok=None,
    turn_tgt=None,
    turn_ok=None,
    vol_tgt=None,
    vol_ok=None,
    teacher_logp=None,
    teacher_kl_w=None,
):
    """Single compiled flat-batch v9.5/v10/v11/v12 PPO + Expected SARSA + HL-Gauss + Joint-Q + v12 Aux step."""
    use_opp = oppact_weight > 0 and hasattr(model, "oppact")
    use_kt = katago_weight > 0 and hasattr(model, "katago_own")
    use_bel = belief_weight > 0 and hasattr(model, "belief_species")
    use_mc = (mc_weight > 0 or cf_weight > 0) and model.has_mc_value()
    use_q = (q_weight > 0.0) and model.has_sarsa_q() and (q_tgt is not None) and (q_ok is not None)
    use_belin = model.cfg.belief_input
    use_v12 = bool(
        model.cfg.side_pool or model.cfg.val_layer > 0 or model.cfg.switch_tokens
        or model.cfg.opp_pol_head or model.cfg.hl_gauss_bins > 1
        or model.cfg.joint_q_head or model.cfg.v12_aux_heads
    )
    need_feat = use_opp or use_kt or use_bel or use_mc or use_q or use_v12
    rw = torch.ones((ids.shape[0],), dtype=torch.float32, device=ids.device) if row_w is None else row_w.float()

    bel_sp = bel_mv = bel_slot = None
    if use_bel or (use_belin and use_bel_mix):
        bel_sp, bel_mv, bel_slot = belief_targets(ids, priv_ids, priv_floats, model.cfg.n_species, model.cfg.n_moves)

    hl_logits = opp_pol_logits = joint_q_mat = v12_aux = priv_v_logits = None
    opp_logits = bel_sp_logits = bel_mv_logits = mc_logits = q_pred = None
    kt_out = None
    mid_belief = None
    with torch.autocast(ids.device.type, dtype=torch.bfloat16, enabled=amp):
        fl_in = floats.bfloat16() if amp else floats.float()
        if use_v12:
            v12o = model.forward_v12(
                ids, fl_in, legal_u8,
                belief_true=(bel_sp, bel_mv) if (use_belin and use_bel_mix) else None,
                belief_mix=belief_mix,
            )
            logits = v12o["logits"].float()
            value = v12o["value"].float()
            hl_logits = v12o["hl_logits"]
            opp_pol_logits = v12o["opp_pol"]
            joint_q_mat = v12o["joint_q"]
            v12_aux = v12o["aux"]
            x_pol = v12o["x_pol"]
            x_val = v12o["x_val"]
            v_in = v12o["v_in"]
            mid_belief = v12o["mid_belief"]
            if use_mc:
                mc_logits = model.mc_value_from_global(v_in)
            if use_q and v12o["q_all"] is not None:
                q_pred = v12o["q_all"].gather(-1, action.long().unsqueeze(-1)).squeeze(-1)
            if use_opp or use_kt or use_bel:
                x_aux = x_val * model.aux_trunk_scale + x_val.detach() * (1.0 - model.aux_trunk_scale) if model.aux_trunk_scale != 1.0 else x_val
                if use_opp:
                    opp_logits = model.oppact(x_aux[:, 0])
                if use_kt:
                    kt_out = katago_step_loss(model, x_aux, {
                        "kt_own": kt_own, "kt_own_m": kt_own_m,
                        "kt_opp": kt_opp, "kt_opp_m": kt_opp_m,
                        "kt_margin": kt_margin, "kt_ok": kt_ok,
                    }, row_w=rw)
                if use_bel:
                    bel_sp_logits = model.belief_species(x_aux[:, model.VAL_IDX])
                    bel_mv_logits = model.belief_moves(x_aux[:, model.OPP_SLICE])
            if priv_critic_weight > 0.0 and model.priv_critic is not None:
                priv_v_logits = model.priv_value_logits(v_in, priv_ids, priv_floats)
        else:
            if use_belin:
                out = model(
                    ids, fl_in, legal_u8,
                    features=need_feat, return_belief=True,
                    belief_true=(bel_sp, bel_mv) if use_bel_mix else None,
                    belief_mix=belief_mix,
                )
            else:
                out = model(ids, fl_in, legal_u8, features=need_feat)
            logits, value = out[0].float(), out[1].float()
            if need_feat:
                x = out[2]
                mid_belief = out[3] if use_belin else None
                if use_mc:
                    mc_logits = model.mc_value_from_global(x[:, 0])
                if use_q:
                    q_pred = model.sarsa_q_taken(x, action, v_wdl=value)
                if use_opp:
                    opp_logits = model.oppact(x[:, 0])
                if use_kt:
                    kt_out = katago_step_loss(model, x, {
                        "kt_own": kt_own, "kt_own_m": kt_own_m,
                        "kt_opp": kt_opp, "kt_opp_m": kt_opp_m,
                        "kt_margin": kt_margin, "kt_ok": kt_ok,
                    }, row_w=rw)
                if use_bel:
                    bel_sp_logits = model.belief_species(x[:, model.VAL_IDX])
                    bel_mv_logits = model.belief_moves(x[:, model.OPP_SLICE])

    legal = legal_u8 > 0
    inv_t = (1.0 / temp.float().clamp_min(0.1))[:, None]

    # Temperature-matched behavior policy for strictly on-policy PPO ratio (ratio = 1 at step 0)
    beh_logp = torch.log_softmax((logits * inv_t).masked_fill(~legal, NEG), -1)
    beh_p = beh_logp.exp().masked_fill(~legal, 0.0)
    lp_a = beh_logp.gather(-1, action[:, None]).squeeze(-1)
    lp_old_a = lp_old.float().gather(-1, action[:, None]).squeeze(-1)
    adv_f = adv.float()
    ratio = torch.exp((lp_a - lp_old_a).clamp(-20.0, 20.0))
    surr = -torch.minimum(ratio * adv_f, ratio.clamp(1.0 - clip, 1.0 + clip) * adv_f)

    # Exclude Active ExIt searched games from PPO surrogate (they train policy via ExIt KL(x_qre || pi) instead!)
    sel = (keep & (~is_exit_game)).float() * rw
    n_pol = sel.sum().clamp_min(1.0)
    kl_b = (beh_p * (beh_logp - lp_cur.float())).masked_fill(~legal, 0.0).sum(-1)
    pol_term = ((surr + kl_coef * kl_b) * sel).sum() / n_pol

    # Canonical T=1.0 policy for Item 3 normalized entropy floor, ExIt 1-ply QRE distillation, & optional MMD KL
    logp_t1 = torch.log_softmax(logits.masked_fill(~legal, NEG), -1)
    p_t1 = logp_t1.exp().masked_fill(~legal, 0.0)
    ent_vec = -(p_t1 * logp_t1).masked_fill(~legal, 0.0).sum(-1)  # [B] in nats

    # v9.5 Option 2B: 1-ply QRE policy distillation KL(exit_pi || pi_t1) scaled proportionally by fraction
    # of searched decisions in the minibatch (prevents ~8% searched slice from overpowering 92% PPO gradients!)
    exit_pi_loss = torch.zeros((), device=ids.device)
    exit_pi_scaled = torch.zeros((), device=ids.device)
    if exit_pi_weight > 0.0:
        ep = exit_pi.float().masked_fill(~legal, 0.0)
        ep_ce = -(ep * logp_t1).masked_fill(~legal, 0.0).sum(-1)
        ep_ent = -(ep * ep.clamp_min(1e-8).log()).masked_fill(~legal, 0.0).sum(-1)
        ep_kl = (ep_ce - ep_ent).clamp_min(0.0)
        ep_m = exit_pi_ok.float() * rw
        ep_cnt = ep_m.sum()
        exit_pi_loss = (ep_kl * ep_m).sum() / ep_cnt.clamp_min(1.0)
        exit_pi_scaled = (ep_kl * ep_m).sum() / float(ids.shape[0])
    n_legal_i = legal.sum(-1)
    non_forced = (~forced) & (n_legal_i > 1)
    nf_f = non_forced.float() * rw
    nf_cnt = nf_f.sum()
    log_a = torch.log(n_legal_i.clamp_min(2).float())
    h_norm_vec = ent_vec / log_a
    # Zero-graph-break minibatch average over non-forced decisions
    h_norm_mean = torch.where(
        nf_cnt > 0.0,
        (h_norm_vec * nf_f).sum() / nf_cnt.clamp_min(1.0),
        torch.full_like(nf_cnt, ent_floor),
    )
    ent_loss = ent_floor_w * F.relu(ent_floor - h_norm_mean)

    # Main GAE critic CE loss (HL-Gauss + WDL draw logit when hl_gauss_bins > 1, else 3-way WDL CE)
    wdl_ce = (-(tgt_v.float() * torch.log_softmax(value, -1)).sum(-1) * rw).mean()
    if hl_logits is not None:
        tgt_ev = (tgt_v.float()[:, 0] + 0.5 * tgt_v.float()[:, 2]).clamp(0.0, 1.0)
        hl_t = hl_gauss_targets(tgt_ev, hl_logits.shape[-1])
        hl_ce = (-(hl_t * torch.log_softmax(hl_logits.float(), -1)).sum(-1) * rw).mean()
        val_loss = hl_ce + 0.25 * wdl_ce
    else:
        val_loss = wdl_ce

    # Item 6: Multistep EMA value consistency loss
    v_probs = torch.softmax(value, -1)
    v_pred = v_probs[:, 0] - v_probs[:, 1]
    c_m = cons_ok.float() * rw
    cons_loss = ((v_pred - cons_tgt.float()).pow(2) * c_m).sum() / c_m.sum().clamp_min(1.0)

    # Item 5 + #3: Multi-head bootstrapped Monte Carlo search critic (with Randomized Priors)
    # & #4: 1-ply QRE backed-up value consistency on BOTH value_head and bootstrap-masked mc_value_heads!
    mc_loss = torch.zeros((), device=ids.device)
    cf_loss = torch.zeros((), device=ids.device)
    mc_std = torch.zeros((), device=ids.device)
    if use_mc and mc_logits is not None:
        # mc_logits: [B, K, 3]
        k_mc = mc_logits.shape[1]
        mc_logp = torch.log_softmax(mc_logits.float(), dim=-1)
        mc_p = mc_logp.exp()
        mc_v_k = mc_p[..., 0] - mc_p[..., 1]  # [B, K] in [-1, 1]
        if k_mc > 1:
            mc_std = mc_v_k.detach().std(dim=1, unbiased=False).mean()
            bmask = (torch.rand(mc_v_k.shape, device=ids.device) < mc_boot_prob).float() if mc_boot_prob < 1.0 else torch.ones_like(mc_v_k)
        else:
            bmask = torch.ones_like(mc_v_k)
        if mc_weight > 0:
            mc_ce = -(mc_tgt[:, None, :].float() * mc_logp).sum(-1)  # [B, K]
            mw = (mc_w.float() * rw)[:, None] * bmask
            mc_loss = (mc_ce * mw).sum() / mw.sum().clamp_min(1.0)
        if cf_weight > 0:
            cfm_1d = cf_ok.float() * rw
            cf_v_loss = ((v_pred - cf_val.float()).pow(2) * cfm_1d).sum() / cfm_1d.sum().clamp_min(1.0)
            cfm_k = cfm_1d[:, None] * bmask
            cf_mc_loss = ((mc_v_k - cf_val[:, None].float()).pow(2) * cfm_k).sum() / cfm_k.sum().clamp_min(1.0)
            cf_loss = 0.5 * cf_v_loss + 0.5 * cf_mc_loss
    elif cf_weight > 0:
        cfm = cf_ok.float() * rw
        cf_loss = ((v_pred - cf_val.float()).pow(2) * cfm).sum() / cfm.sum().clamp_min(1.0)

    # Optional 50/50 Attack/Switch hierarchical magnet KL(pi_t1 || rho_as) removing 5/9 switch-prior bias
    as_mag_loss = torch.zeros((), device=ids.device)
    if as_magnet_w > 0.0:
        m_atk = legal[:, :4].float()
        m_sw = legal[:, 4:].float()
        n_atk = m_atk.sum(-1, keepdim=True)
        n_sw = m_sw.sum(-1, keepdim=True)
        both = (n_atk > 0.5) & (n_sw > 0.5)
        rho_atk = m_atk * torch.where(both, 0.5 / n_atk.clamp_min(1.0), 1.0 / n_atk.clamp_min(1.0))
        rho_sw = m_sw * torch.where(both, 0.5 / n_sw.clamp_min(1.0), 1.0 / n_sw.clamp_min(1.0))
        rho = torch.cat([rho_atk, rho_sw], dim=-1)
        kl_as = (p_t1 * (logp_t1 - rho.clamp_min(1e-8).log())).masked_fill(~legal, 0.0).sum(-1)
        as_mag_loss = torch.where(
            nf_cnt > 0.0,
            (kl_as * nf_f).sum() / nf_cnt.clamp_min(1.0),
            torch.zeros_like(nf_cnt),
        )

    # Expected SARSA Q(s, a) BCE loss (v10/v11)
    q_loss = torch.zeros((), device=ids.device)
    if use_q and q_pred is not None:
        q_bce = F.binary_cross_entropy_with_logits(q_pred.float(), q_tgt.float(), reduction="none")
        qm = q_ok.float() * rw
        q_loss = (q_bce * qm).sum() / qm.sum().clamp_min(1.0)

    # Optional reference / MMD KL (+ optional decaying teacher KL anchor after half-hearted up-distill)
    kl_r = (p_t1 * (logp_t1 - ref_logp.float())).masked_fill(~legal, 0.0).sum(-1)
    ref_kl_val = (kl_r * sel).sum() / n_pol
    tkl_term = torch.zeros((), device=ids.device)
    if teacher_logp is not None and teacher_kl_w is not None:
        kl_t = (p_t1 * (logp_t1 - teacher_logp.float())).masked_fill(~legal, 0.0).sum(-1)
        tkl_term = teacher_kl_w * ((kl_t * sel).sum() / n_pol)

    loss = (
        policy_weight * (pol_term + exit_pi_weight * exit_pi_scaled + ent_loss + as_magnet_w * as_mag_loss + ref_kl_weight * ref_kl_val + tkl_term)
        + value_weight * val_loss
        + q_weight * q_loss
        + cons_weight * cons_loss
        + mc_weight * mc_loss
        + cf_weight * cf_loss
    )

    # v12: Single-pass opp_pol_10 CE, pairwise joint Q(s, i, j) BCE, training-only aux heads, & detached priv_critic
    if (opp_pol_logits is not None and opp_pol_weight > 0.0) or (joint_q_mat is not None and joint_q_weight > 0.0 and use_q):
        oslot = opp_action_slot_targets(ids, floats.float(), oppact, model.cfg.n_moves)
        ook = (oslot >= 0)
        if opp_pol_logits is not None and opp_pol_weight > 0.0:
            oce = F.cross_entropy(opp_pol_logits.float(), oslot.clamp_min(0), reduction="none")
            om = ook.float() * rw
            loss = loss + opp_pol_weight * ((oce * om).sum() / om.sum().clamp_min(1.0))
        if joint_q_mat is not None and joint_q_weight > 0.0 and use_q:
            # Index realized (action_us, oslot_opp) entry from [B, 9, 10]
            b_ar = torch.arange(ids.shape[0], device=ids.device)
            jq_pred = joint_q_mat[b_ar, action.long(), oslot.clamp_min(0)].float()
            jq_bce = F.binary_cross_entropy_with_logits(jq_pred, q_tgt.float(), reduction="none")
            jqm = (q_ok & ook).float() * rw
            loss = loss + joint_q_weight * ((jq_bce * jqm).sum() / jqm.sum().clamp_min(1.0))

    if v12_aux is not None and v12_aux_weight > 0.0:
        aux_l = torch.zeros((), device=ids.device)
        if pp_usage_tgt is not None and pp_ok is not None:
            pm = pp_ok.float() * rw
            pu_pred = v12_aux["pp_usage"]
            pu_l1 = F.smooth_l1_loss(torch.sigmoid(pu_pred[..., 0]), pp_usage_tgt[..., 0].float(), reduction="none").mean(-1)
            pu_bce = F.binary_cross_entropy_with_logits(pu_pred[..., 1], pp_usage_tgt[..., 1].float(), reduction="none").mean(-1)
            aux_l = aux_l + ((pu_l1 + pu_bce) * pm).sum() / pm.sum().clamp_min(1.0)
        if pp_margin_tgt is not None and pp_ok is not None:
            pm = pp_ok.float() * rw
            pm_pred = v12_aux["pp_margin"]
            pm_l1 = F.smooth_l1_loss(torch.sigmoid(pm_pred[:, 0]), pp_margin_tgt[:, 0].float(), reduction="none")
            pm_b = F.binary_cross_entropy_with_logits(pm_pred[:, 1:3], pp_margin_tgt[:, 1:3].float(), reduction="none").mean(-1)
            aux_l = aux_l + ((pm_l1 + pm_b) * pm).sum() / pm.sum().clamp_min(1.0)
        if turn_tgt is not None and turn_ok is not None:
            tm = turn_ok.float() * rw
            tp = v12_aux["turn_outcome"]
            t_l1 = F.smooth_l1_loss(tp[:, 0], turn_tgt[:, 0].float(), reduction="none") + F.smooth_l1_loss(tp[:, 2], turn_tgt[:, 2].float(), reduction="none")
            t_ko = F.binary_cross_entropy_with_logits(tp[:, 1], turn_tgt[:, 1].float(), reduction="none")
            aux_l = aux_l + ((t_l1 + t_ko) * tm).sum() / tm.sum().clamp_min(1.0)
        if vol_tgt is not None and vol_ok is not None:
            vm = vol_ok.float() * rw
            vl = F.smooth_l1_loss(F.softplus(v12_aux["volatility"]), vol_tgt.float(), reduction="none")
            aux_l = aux_l + (vl * vm).sum() / vm.sum().clamp_min(1.0)
        loss = loss + v12_aux_weight * aux_l

    if priv_v_logits is not None and priv_critic_weight > 0.0:
        priv_ce = (-(tgt_v.float() * torch.log_softmax(priv_v_logits.float(), -1)).sum(-1) * rw).mean()
        loss = loss + priv_critic_weight * priv_ce

    opp_val = torch.zeros((), device=ids.device)
    kt_val = torch.zeros((), device=ids.device)
    bel_val = torch.zeros((), device=ids.device)
    if need_feat:
        if use_opp and opp_logits is not None:
            none_cls = model.cfg.n_oppact - 1
            lab = oppact.long()
            ok = (lab < none_cls).float() * rw
            ce = F.cross_entropy(opp_logits.float(), lab, reduction="none")
            opp_val = (ce * ok).sum() / ok.sum().clamp_min(1.0)
            loss = loss + oppact_weight * opp_val
        if use_kt and kt_out is not None:
            ks, kn = kt_out
            kt_val = ks / kn.clamp_min(1.0)
            loss = loss + katago_weight * kt_val
        if use_bel and bel_sp_logits is not None:
            fin_bel = belief_loss_from_logits(bel_sp_logits.float(), bel_mv_logits.float(), bel_sp, bel_mv, bel_slot, row_w=rw)
            if mid_belief is not None:
                mid_bel = belief_loss_from_logits(mid_belief[0], mid_belief[1], bel_sp, bel_mv, bel_slot, row_w=rw)
                bel_val = 0.5 * mid_bel + 0.5 * fin_bel
            else:
                bel_val = fin_bel
            loss = loss + belief_weight * bel_val

    clip_frac = (((ratio.detach() - 1.0).abs() > clip).float() * sel).sum() / n_pol
    kl_step = (kl_b.detach() * sel).sum() / n_pol
    ent_nats = torch.where(
        nf_cnt > 0.0,
        (ent_vec.detach() * nf_f).sum() / nf_cnt.clamp_min(1.0),
        ent_vec.detach().mean(),
    )
    return (
        loss,
        val_loss.detach(),
        mc_loss.detach(),
        mc_std,
        cons_loss.detach(),
        cf_loss.detach(),
        exit_pi_loss.detach(),
        ent_loss.detach(),
        clip_frac,
        kl_step,
        ent_nats,
        h_norm_mean.detach(),
        ref_kl_val.detach(),
        opp_val.detach(),
        kt_val.detach(),
        bel_val.detach(),
        q_loss.detach(),
    )


def _critic_head_params(model: LoxiasModel) -> list[torch.nn.Parameter]:
    """Collect critic/Q head parameters for decoupled head-only minibatch updates on detached trunk features."""
    mods = [model.value_head]
    for nm in ("mc_value_head", "mc_value_heads", "q_move", "q_switch", "jq_u_mv", "jq_u_sw", "jq_v_mv", "jq_v_sw", "jq_opp_a", "priv_mon_enc", "priv_critic"):
        m = getattr(model, nm, None)
        if m is not None:
            mods.append(m)
    seen, out = set(), []
    for m in mods:
        for p in m.parameters():
            if p.requires_grad and id(p) not in seen:
                seen.add(id(p))
                out.append(p)
    return out


def run_decoupled_critic_steps(
    model: LoxiasModel,
    critic_opt: torch.optim.Optimizer,
    critic_params: list[torch.nn.Parameter],
    f_ids: torch.Tensor,
    f_fl: torch.Tensor,
    f_leg: torch.Tensor,
    f_act: torch.Tensor,
    f_tgt_v: torch.Tensor,
    f_q_tgt: torch.Tensor,
    f_q_ok: torch.Tensor,
    f_mc_tgt: torch.Tensor,
    f_mc_w: torch.Tensor,
    f_opp: torch.Tensor,
    f_pid: torch.Tensor,
    f_pfl: torch.Tensor,
    f_rw: torch.Tensor,
    *,
    amp: bool,
    critic_steps: int,
    critic_bs: int,
    grad_clip: float,
    value_weight: float,
    q_weight: float,
    joint_q_weight: float,
    mc_weight: float,
    mc_boot_prob: float,
    priv_critic_weight: float,
    critic_feat_fn=None,
) -> int:
    """Fast decoupled critic/Q minibatch passes on DETACHED trunk features (0 trunk backprop; ~8x more Q/V updates/iter)."""
    n = int(f_ids.shape[0])
    if critic_steps <= 0 or n < 32 or not critic_params:
        return 0
    dev = f_ids.device
    feat_fn = critic_feat_fn or _extract_critic_feats
    chunk_bs = max(critic_bs, 4096)
    x_pol_l, v_in_l, opp_act_l, opp_norm_l = [], [], [], []
    model.eval()
    with torch.no_grad():
        for j in range(0, n, chunk_bs):
            n_j = min(chunk_bs, n - j)
            sl = slice(j, j + n_j)
            ci, cf = f_ids[sl], f_fl[sl]
            if n_j == chunk_bs or critic_feat_fn is None:
                xp_s, vin_s, oact_s, onorm_s = feat_fn(model, ci, cf, amp)
            else:
                pad = chunk_bs - n_j
                xp_p, vin_p, oact_p, onorm_p = feat_fn(
                    model,
                    torch.cat([ci, ci[:1].expand(pad, -1)], dim=0),
                    torch.cat([cf, cf[:1].expand(pad, -1)], dim=0),
                    amp,
                )
                xp_s, vin_s, oact_s, onorm_s = xp_p[:n_j], vin_p[:n_j], oact_p[:n_j], onorm_p[:n_j]
            x_pol_l.append(xp_s.detach())
            v_in_l.append(vin_s.detach())
            opp_act_l.append(oact_s.detach())
            opp_norm_l.append(onorm_s.detach())
    x_pol_all = torch.cat(x_pol_l, dim=0)
    v_in_all = torch.cat(v_in_l, dim=0)
    opp_act_all = torch.cat(opp_act_l, dim=0)
    opp_norm_all = torch.cat(opp_norm_l, dim=0)
    opp_mv_all = f_ids[:, 48:72].long().view(n, 6, 4)
    oslot_all = opp_action_slot_targets(f_ids, f_fl.float(), f_opp, model.cfg.n_moves) if (model.jq_u_mv is not None and joint_q_weight > 0.0) else None

    model.train()
    bs = min(critic_bs, n)
    done = 0
    for _ in range(critic_steps):
        perm = torch.randperm(n, device=dev)
        n_mb = max(1, n // bs)
        for s in range(n_mb):
            ix = perm[s * bs:(s + 1) * bs]
            critic_opt.zero_grad(set_to_none=True)
            rw = f_rw[ix].float()
            vin = v_in_all[ix]
            xp = x_pol_all[ix]
            tgt_v = f_tgt_v[ix].float()
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
                val_wdl, hl_lg = model.value_from_global(vin)
            wdl_ce = (-(tgt_v * torch.log_softmax(val_wdl.float(), -1)).sum(-1) * rw).mean()
            if hl_lg is not None:
                tgt_ev = (tgt_v[:, 0] + 0.5 * tgt_v[:, 2]).clamp(0.0, 1.0)
                hl_t = hl_gauss_targets(tgt_ev, hl_lg.shape[-1])
                v_l = (-(hl_t * torch.log_softmax(hl_lg.float(), -1)).sum(-1) * rw).mean() + 0.25 * wdl_ce
            else:
                v_l = wdl_ce
            loss = value_weight * v_l

            q_all = None
            if model.has_sarsa_q() and q_weight > 0.0:
                with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
                    q_all = model.sarsa_q_all(xp, v_wdl=val_wdl.detach())
                qp = q_all.gather(-1, f_act[ix].long().unsqueeze(-1)).squeeze(-1).float()
                qm = f_q_ok[ix].float() * rw
                q_l = (F.binary_cross_entropy_with_logits(qp, f_q_tgt[ix].float(), reduction="none") * qm).sum() / qm.sum().clamp_min(1.0)
                loss = loss + q_weight * q_l

            if model.jq_u_mv is not None and joint_q_weight > 0.0 and oslot_all is not None:
                with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
                    jq = model.joint_q_matrix(xp, opp_mv_all[ix], opp_norm_all[ix], opp_act_all[ix], val_wdl.detach(), q_us=q_all)
                os_mb = oslot_all[ix]
                b_ar = torch.arange(ix.shape[0], device=dev)
                jq_p = jq[b_ar, f_act[ix].long(), os_mb.clamp_min(0)].float()
                jqm = (f_q_ok[ix] & (os_mb >= 0)).float() * rw
                jq_l = (F.binary_cross_entropy_with_logits(jq_p, f_q_tgt[ix].float(), reduction="none") * jqm).sum() / jqm.sum().clamp_min(1.0)
                loss = loss + joint_q_weight * jq_l

            if model.has_mc_value() and mc_weight > 0.0:
                with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
                    mc_lg = model.mc_value_from_global(vin)
                mc_lp = torch.log_softmax(mc_lg.float(), dim=-1)
                k_mc = mc_lg.shape[1]
                bm = (torch.rand((ix.shape[0], k_mc), device=dev) < mc_boot_prob).float() if (k_mc > 1 and mc_boot_prob < 1.0) else torch.ones((ix.shape[0], k_mc), device=dev)
                mc_ce = -(f_mc_tgt[ix][:, None, :].float() * mc_lp).sum(-1)
                mw = (f_mc_w[ix].float() * rw)[:, None] * bm
                loss = loss + mc_weight * ((mc_ce * mw).sum() / mw.sum().clamp_min(1.0))

            if model.priv_critic is not None and priv_critic_weight > 0.0:
                with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
                    pv_lg = model.priv_value_logits(vin, f_pid[ix], f_pfl[ix])
                pv_l = (-(tgt_v * torch.log_softmax(pv_lg.float(), -1)).sum(-1) * rw).mean()
                loss = loss + priv_critic_weight * pv_l

            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(critic_params, grad_clip)
            if bool(torch.isfinite(gn)) and bool(torch.isfinite(loss.detach())):
                critic_opt.step()
                done += 1
    return done


def measure_trunk_grad_split(
    model: LoxiasModel,
    ids: torch.Tensor,
    floats: torch.Tensor,
    legal_u8: torch.Tensor,
    action: torch.Tensor,
    adv: torch.Tensor,
    tgt_v: torch.Tensor,
    oppact: torch.Tensor,
    amp: bool,
) -> tuple[float, float, float]:
    """Measure ||grad_trunk L_pol||, ||grad_trunk L_val||, ||grad_trunk L_aux|| on a small probe batch."""
    trunk_p = [p for p in model.blocks.parameters() if p.requires_grad]
    if not trunk_p:
        return 0.0, 0.0, 0.0
    model.train()
    with torch.autocast(ids.device.type, dtype=torch.bfloat16, enabled=amp):
        fl_in = floats.bfloat16() if amp else floats.float()
        v12o = model.forward_v12(ids, fl_in, legal_u8)
    legal = legal_u8 > 0
    lp = torch.log_softmax(v12o["logits"].float().masked_fill(~legal, NEG), -1)
    l_pol = -(lp.gather(-1, action.long()[:, None]).squeeze(-1) * adv.float()).mean()
    l_val = -(tgt_v.float() * torch.log_softmax(v12o["value"].float(), -1)).sum(-1).mean()
    l_aux = torch.zeros((), device=ids.device)
    if hasattr(model, "oppact"):
        lab = oppact.long().clamp(0, model.cfg.n_oppact - 1)
        l_aux = l_aux + F.cross_entropy(model.oppact(v12o["x_val"][:, 0]).float(), lab)
    if v12o["opp_pol"] is not None:
        oslot = opp_action_slot_targets(ids, floats.float(), oppact, model.cfg.n_moves)
        ok = oslot >= 0
        if bool(ok.any()):
            l_aux = l_aux + F.cross_entropy(v12o["opp_pol"][ok].float(), oslot[ok])

    def _gn(loss_t: torch.Tensor, retain: bool) -> float:
        if not loss_t.requires_grad:
            return 0.0
        gs = torch.autograd.grad(loss_t, trunk_p, retain_graph=retain, allow_unused=True)
        sq = sum(float(g.detach().float().pow(2).sum()) for g in gs if g is not None)
        return math.sqrt(max(sq, 0.0))

    gp = _gn(l_pol, True)
    gv = _gn(l_val, l_aux.requires_grad)
    ga = _gn(l_aux, False)
    return gp, gv, ga


# --------------------------------------------------------------------------- #
# Main Training Loop
# --------------------------------------------------------------------------- #

def main() -> None:
    faulthandler.enable()
    if hasattr(signal, "SIGUSR1"):
        faulthandler.register(signal.SIGUSR1, all_threads=True)

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    root = Path(__file__).resolve().parents[2]
    ap.add_argument("--init", default=None, help="optional initial LoxiasModel checkpoint")
    ap.add_argument("--tables", default=str(root / "selfplay" / "data" / "tables"))
    ap.add_argument("--teams-a", default=str(root / "selfplay" / "teams" / "superpool" / "gen1ou"))
    ap.add_argument("--teams-b", default=str(root / "selfplay" / "data" / "teams" / "hl_05_26" / "gen1ou"))
    ap.add_argument("--teams-c", default=str(root / "selfplay" / "teams" / "strong_teams2" / "gen1ou"))
    ap.add_argument("--shares", default="1,1,1", help="team pool sampling weights (default 1,1,1)")

    # Collector & batching
    ap.add_argument("--games", type=int, default=4096)
    ap.add_argument("--turns", type=int, default=32)
    ap.add_argument("--batch-size", type=int, default=4096)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--lanes", type=int, default=2)
    ap.add_argument("--iterations", type=int, default=1_000_000)

    # Architecture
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
    ap.add_argument("--policy-experts", type=int, default=0)
    ap.add_argument("--policy-hidden", type=int, default=0)
    ap.add_argument("--policy-lr-mult", type=float, default=1.0)
    ap.add_argument("--emb-lr-mult", type=float, default=1.0, help="v12: AdamW LR multiplier on embedding/role tables")
    ap.add_argument("--swiglu", action="store_true", help="v10: Pre-RMSNorm + bias-free SwiGLU transformer blocks")
    ap.add_argument("--equivariant-roles", action="store_true", help="v10: exact S_4 x S_5 x S_5 slot permutation equivariance")
    ap.add_argument("--gen1-features", action="store_true", help="v10: zero-ABI Gen 1 PP=0 cliff, 0-PP-masked damage, OHKO/2HKO/50pct, Counter signals")
    ap.add_argument("--qk-policy", action="store_true", help="v10: matchup-query Q.K policy head over [global, own_act, opp_act, field]")
    ap.add_argument("--sarsa-q", action="store_true", help="v10: 9-slot Expected SARSA Q(s,a) head")
    ap.add_argument("--gen1-priors", action="store_true", help="v11: true opp_act_mask fix + static Gen 1 move/stat/speed/crit + RBY OU set-guess priors + dueling Q")
    # v12 architecture & features
    ap.add_argument("--manual-attn", action="store_true", help="v12: explicit Q@K^T manual attention (faster than SDPA on small L=19..24 sequences)")
    ap.add_argument("--v12-features", action="store_true", help="v12: ABI v12 features + log-stats + switch-in 1v1 races + 2-hit safety + Gen 1 mechanics")
    ap.add_argument("--side-pool", action="store_true", help="v12: multi-granularity 5*d value / 6*d policy side pooling")
    ap.add_argument("--val-layer", type=int, default=0, help="v12: tap value/MC/aux after layer val_layer; remaining blocks dedicated to policy/Q")
    ap.add_argument("--switch-tokens", action="store_true", help="v12: 5 dedicated S_5-equivariant switch action tokens")
    ap.add_argument("--opp-pol-head", action="store_true", help="v12: single-pass 10-slot equivariant opponent policy head")
    ap.add_argument("--hl-gauss-bins", type=int, default=0, help="v12: HL-Gauss distributional value head bins (e.g. 51; 0=3-way WDL)")
    ap.add_argument("--joint-q-head", action="store_true", help="v12: pairwise rank-32 dueling bilinear Q(s, i, j) matrix head")
    ap.add_argument("--v12-aux-heads", action="store_true", help="v12: training-only PP/turn-outcome/volatility/privileged-critic heads")
    ap.add_argument("--aux-trunk-scale", type=float, default=0.35, help="v12: gradient scale from aux heads into trunk")
    ap.add_argument("--opp-pol-weight", type=float, default=0.15, help="v12: loss weight on single-pass opp_pol_10 CE")
    ap.add_argument("--joint-q-weight", type=float, default=0.25, help="v12: loss weight on pairwise joint Q(s,i,j) BCE")
    ap.add_argument("--v12-aux-weight", type=float, default=0.10, help="v12: loss weight on PP/turn-outcome/volatility aux heads")
    ap.add_argument("--priv-critic-weight", type=float, default=0.5, help="v12: loss weight on detached privileged critic V_priv(s_full)")
    ap.add_argument("--use-priv-gae", action="store_true", help="v12: use detached privileged critic baseline for lower-variance GAE advantages")
    ap.add_argument("--q-td-mix", type=float, default=0.0, help="v12: blend weight of TD(lam) win-prob into Expected SARSA Q targets (e.g. 0.5)")
    # v12 oak q_spread row subsampling (unbiased, zero IPS weights) + decoupled critic/Q minibatches
    ap.add_argument("--q-spread-keep", type=float, default=0.0, help="v12 oak q_spread row keep fraction (0=off, e.g. 0.50 -> 2x faster learner)")
    ap.add_argument("--q-spread-floor", type=float, default=0.12, help="v12 oak q_spread uniform random slice without replacement (e.g. 0.12)")
    ap.add_argument("--q-spread-warmup", type=int, default=15, help="v12 oak q_spread uniform warmup iterations before top-S1 selection")
    ap.add_argument("--critic-steps", type=int, default=0, help="v12: extra decoupled critic/Q epochs per iter on detached trunk features (e.g. 2)")
    ap.add_argument("--critic-bs", type=int, default=2048, help="v12: minibatch size for decoupled critic/Q updates")
    ap.add_argument("--critic-lr-mult", type=float, default=2.0, help="v12: AdamW LR multiplier for decoupled critic/Q head optimizer")
    # v12 RL stability, curriculum, & speedups
    ap.add_argument("--gamma", type=float, default=1.0, help="v12: discount factor (e.g. 0.9998 discourages stall loops)")
    ap.add_argument("--timeout-loss", action="store_true", help="v12: treat training turn-cap stall draws (>1 mon alive) as -1 loss for both sides")
    ap.add_argument("--adv-winsor", type=float, default=0.0, help="v12: post-normalization advantage Winsorization clip (0=off, e.g. 3.0)")
    ap.add_argument("--hof-size", type=int, default=0, help="v12: Hall-of-Fame protected hardest snapshots in league pool (e.g. 12)")
    ap.add_argument("--cf-every", type=int, default=1, help="v12: run batched 1-ply CF every N turns (e.g. 4 cuts lane sync stalls 4x)")
    ap.add_argument("--resign-thresh", type=float, default=0.0, help="v12: early resignation win-prob threshold after 2 turns (0=off, e.g. 0.03)")
    ap.add_argument("--resign-keep-frac", type=float, default=0.20, help="v12: fraction of games immune to early resignation (crit/hax safeguard)")
    ap.add_argument("--random-lead-frac", type=float, default=0.0, help="v12: fraction of training games shuffling lead Pokemon (e.g. 0.15)")
    ap.add_argument("--turn-offset-frac", type=float, default=0.0, help="v12: fraction of training games applying visual late-turn offset (e.g. 0.10)")
    ap.add_argument("--teacher-ckpt", default="", help="v12: optional frozen teacher checkpoint for decaying KL anchor after half-hearted distill")
    ap.add_argument("--teacher-kl", type=float, default=0.0, help="v12: initial KL(pi || pi_teacher) anchor weight (e.g. 0.02)")
    ap.add_argument("--teacher-kl-iters", type=int, default=200, help="v12: linear decay horizon for teacher KL anchor")
    ap.add_argument("--log-grad-split-every", type=int, default=0, help="v12: log ||g_pol||/||g_val||/||g_aux|| trunk grad split every N iters")
    ap.add_argument("--ht-top-frac", type=float, default=0.0, help="v11: Horvitz-Thompson deterministic top-|adv| fraction (0=off, e.g. 0.35)")
    ap.add_argument("--ht-low-frac", type=float, default=0.25, help="v11: Horvitz-Thompson random sample fraction of remaining rows (e.g. 0.25)")
    ap.add_argument("--forced-skip", action="store_true", help="v11: bit-exact skip of invalid & forced-single-action rows in actor inference")
    ap.add_argument("--async-collect", action="store_true", help="v11: 2-slot in-process rollout/learner overlap on a secondary CUDA stream")
    ap.add_argument("--q-weight", type=float, default=1.0, help="v10: Expected SARSA Q-head BCE loss weight")
    ap.add_argument("--q-filter-keep", type=float, default=0.0, help="v10: unbiased pre-transition Q-spread keep fraction (0=off, e.g. 0.50)")
    ap.add_argument("--q-filter-floor", type=float, default=0.15, help="v10: uniform random keep floor for low-Q-spread states")
    ap.add_argument("--q-filter-warmup", type=int, default=20, help="v10: iterations before enabling Q-spread filtering")
    ap.add_argument("--attack-switch-magnet", type=float, default=0.0, help="v10: 50/50 attack/switch hierarchical KL magnet weight")
    ap.add_argument("--team-exp3", action="store_true", help="v10: pool-prior-balanced Exp3 adaptive team weighting")
    ap.add_argument("--team-exp3-gamma", type=float, default=0.20, help="v10: initial Exp3 exploration rate")
    ap.add_argument("--team-exp3-floor", type=float, default=0.08, help="v10: annealed Exp3 exploration floor")
    ap.add_argument("--team-exp3-tau", type=float, default=200000.0, help="v10: Exp3 gamma decay timescale in rounds")

    # Item 1: Random game temperature
    ap.add_argument("--temp-min", type=float, default=0.7, help="min per-game sampling temperature")
    ap.add_argument("--temp-max", type=float, default=1.8, help="max per-game sampling temperature")

    # Item 2: League matchmaking (40% uniform / 40% PFSP / 20% latest self-play)
    ap.add_argument("--unif-frac", type=float, default=0.40, help="fraction of games vs uniform historical opponent")
    ap.add_argument("--pfsp-frac", type=float, default=0.40, help="fraction of games vs exploitability-prioritized (PFSP) opponent")
    ap.add_argument("--pfsp-power", type=float, default=2.0, help="PFSP exploitability exponent on (1 - wr)")
    ap.add_argument("--pfsp-eps", type=float, default=0.01, help="PFSP minimum sampling weight floor")
    ap.add_argument("--pool-size", type=int, default=32, help="max historical snapshots retained")
    ap.add_argument("--pool-every", type=int, default=50, help="iterations between adding EMA snapshot to league")
    ap.add_argument("--pool-switch-every", type=int, default=2, help="iterations before resampling league opponents")
    ap.add_argument("--pool-wr-cap", type=float, default=0.62, help="Elo-gate uniform & PFSP slots: skip self-snapshots beaten > cap")
    ap.add_argument("--pool-min-iter", type=int, default=0, help="prune self-snapshots older than this iter on resume & unpin s0")
    ap.add_argument("--pool-anchor", action="append", default=[], help="optional fixed league anchor name=spec")

    # Item 3: Normalized entropy floor
    ap.add_argument("--entropy-floor", type=float, default=0.25, help="normalized entropy floor H(pi)/log|A|")
    ap.add_argument("--entropy-floor-w", type=float, default=0.5, help="hinge weight lambda for entropy floor")

    # Item 4: Opponent dropout (Gaussian logit noise)
    ap.add_argument("--opp-dropout-frac", type=float, default=0.20, help="fraction of games with opponent logit dropout")
    ap.add_argument("--opp-logit-noise", type=float, default=0.75, help="std of Gaussian noise added to opponent logits")

    # Item 5: Auxiliary Monte Carlo search critic + T=3 random perturbation burst at random game turns
    ap.add_argument("--mc-rand-frac", type=float, default=0.20, help="fraction of games with a T=3 random burst")
    ap.add_argument("--mc-rand-start-min", type=int, default=0, help="min start turn offset for T=3 random burst")
    ap.add_argument("--mc-rand-start-max", type=int, default=25, help="max start turn offset for T=3 random burst (inclusive)")
    ap.add_argument("--mc-rand-min", type=int, default=4, help="min turns of T=3 random play")
    ap.add_argument("--mc-rand-max", type=int, default=10, help="max turns of T=3 random play (inclusive)")
    ap.add_argument("--mc-rand-temp", type=float, default=3.0, help="temperature during random prefix turns")
    ap.add_argument("--mc-weight", type=float, default=1.0, help="loss weight for auxiliary MC search critic head(s)")
    ap.add_argument("--mc-heads", type=int, default=4, help="number of ensemble MC critic heads (Item #3, >1 for LCB uncertainty)")
    ap.add_argument("--mc-prior-scale", type=float, default=0.35, help="frozen randomized prior scale beta per MC head (0=off)")
    ap.add_argument("--mc-boot-prob", type=float, default=0.50, help="per-head bootstrap inclusion probability for ensemble diversity")
    ap.add_argument("--mc-post-weight", type=float, default=2.0, help="relative weight on post-random continuation states")
    ap.add_argument("--mc-only-post", action="store_true", help="train MC head exclusively on post-random states")

    # Item 6: Multistep EMA value consistency
    ap.add_argument("--cons-weight", type=float, default=0.5, help="loss weight for multistep EMA consistency loss")
    ap.add_argument("--cons-ks", default="1,2,4", help="comma-separated consistency step horizons k")

    # Item #4 + Option 2B: Active 1-ply QRE searched games + multi-world counterfactual backups + policy distillation
    ap.add_argument("--cf-frac", type=float, default=0.015, help="fraction of PPO decisions getting 1-ply QRE backup (0=off)")
    ap.add_argument("--cf-max-per-step", type=int, default=32, help="cap on PPO counterfactual backups per turn across lanes")
    ap.add_argument("--cf-k", type=int, default=4, help="top-K own/opp actions in 1-ply QRE matrix")
    ap.add_argument("--cf-weight", type=float, default=0.5, help="loss weight for 1-ply QRE value consistency (value + MC heads)")
    ap.add_argument("--exit-game-frac", type=float, default=0.12, help="fraction of games actively played with 1-ply 4x4 QRE search")
    ap.add_argument("--exit-worlds", type=int, default=4, help="determinized worlds averaged per 1-ply QRE backup")
    ap.add_argument("--exit-skip-prior", type=float, default=0.96, help="skip 1-ply search in ExIt games when max_a p0(a) >= this")
    ap.add_argument("--exit-act-temp", type=float, default=0.75, help="sampling temperature on x_qre when acting in searched games")
    ap.add_argument("--exit-qre-alpha", type=float, default=0.40, help="Nash opponent blend alpha in qre_blend")
    ap.add_argument("--exit-value-scale", type=float, default=12.0, help="advantage temperature scale in qre_blend (softer for KL targets)")
    ap.add_argument("--exit-pi-weight", type=float, default=0.25, help="loss weight on batch-proportional ExIt KL(x_qre || pi)")

    # Item 7: Persistent per-game opponent policy-head parameter noise
    ap.add_argument("--opp-param-noise", type=float, default=0.15, help="relative std of per-game opponent policy-head weight noise")

    # Scenarios & optional exact 1v1 rescoring
    ap.add_argument("--scenario-frac", type=float, default=0.10)
    ap.add_argument("--eg-rescore", type=int, default=10000)
    ap.add_argument("--ovo-per-step", type=int, default=32)

    # Optimization & PPO hyperparameters
    ap.add_argument("--optimizer", choices=("muon", "adamw"), default="muon")
    ap.add_argument("--muon-lr-ratio", type=float, default=0.5)
    ap.add_argument("--muon-momentum", type=float, default=0.95)
    ap.add_argument("--fused-adam", choices=("auto", "on", "off"), default="auto")
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--lr-schedule", choices=("wsd", "cosine", "ataraxos"), default="wsd")
    ap.add_argument("--lr-max", type=float, default=3.5e-5)
    ap.add_argument("--lr-min", type=float, default=3e-6)
    ap.add_argument("--lr-warmup-iters", type=int, default=50)
    ap.add_argument("--lr-total-decisions", type=float, default=10e9)
    ap.add_argument("--cooldown-from", type=int, default=0)
    ap.add_argument("--cooldown-iters", type=int, default=400)
    ap.add_argument("--cooldown-shape", choices=("sqrt", "cosine"), default="sqrt")
    ap.add_argument("--cooldown-save-every", type=int, default=50)
    ap.add_argument("--stop-after-cooldown", action="store_true")
    ap.add_argument("--lr-scale", type=float, default=1.0)
    ap.add_argument("--lr-mult-max", type=float, default=1.0)
    ap.add_argument("--target-kl", type=float, default=0.012)
    ap.add_argument("--kl-early-stop", type=float, default=2.0)

    ap.add_argument("--lambda-adv", type=float, default=0.5)
    ap.add_argument("--lambda-value", type=float, default=0.8)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--grad-clip", type=float, default=0.35)
    ap.add_argument("--kl-behavior", type=float, default=0.05)
    ap.add_argument("--value-weight", type=float, default=2.0)
    ap.add_argument("--value-trunk-scale", type=float, default=0.5)
    ap.add_argument("--value-warmup", type=int, default=5)
    ap.add_argument("--oppact-weight", type=float, default=0.10)
    ap.add_argument("--katago-weight", type=float, default=0.12)
    ap.add_argument("--belief-weight", type=float, default=0.08)
    ap.add_argument("--mmd-kl", type=float, default=0.0, help="optional extra slow-EMA MMD KL weight (default 0 = off)")
    ap.add_argument("--mmd-ema", type=float, default=0.9999)
    ap.add_argument("--filter-quantile", type=float, default=0.0, help="post-transition |adv| filter quantile (0=off: avoids hax/accuracy bias)")
    ap.add_argument("--filter-min", type=float, default=0.0)
    ap.add_argument("--adv-cap-quantile", type=float, default=0.95)
    ap.add_argument("--adv-norm", action="store_true", default=True)
    ap.add_argument("--adv-z-clip", type=float, default=4.0)
    ap.add_argument("--adv-target-rms", type=float, default=0.15)

    # EMA, eval, infra
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--ema-extra", default="0.9995")
    ap.add_argument("--eval-opponent", action="append", default=[])
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--eval-games", type=int, default=2000)
    ap.add_argument("--eval-seed", type=int, default=12345)
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--compile", choices=("auto", "on", "off"), default="auto")
    ap.add_argument("--max-turns", type=int, default=300, help="training turn cap (shorter than eval 1000 to discourage stall loops)")
    ap.add_argument("--eval-max-turns", type=int, default=1000, help="evaluation turn cap")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    cons_ks = tuple(sorted({int(x.strip()) for x in args.cons_ks.split(",") if x.strip()}))
    assert cons_ks and all(k >= 1 for k in cons_ks), f"invalid --cons-ks {args.cons_ks}"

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
            "mc_value_head": True,
            "mc_heads": max(1, int(args.mc_heads)),
            "mc_prior_scale": float(args.mc_prior_scale),
            "sarsa_q_head": init_ck["cfg"].get("sarsa_q_head", False) or bool(args.sarsa_q),
            "gen1_priors": init_ck["cfg"].get("gen1_priors", False) or bool(args.gen1_priors),
            "manual_attn": init_ck["cfg"].get("manual_attn", False) or bool(args.manual_attn),
            "v12_features": init_ck["cfg"].get("v12_features", False) or bool(args.v12_features),
            "side_pool": init_ck["cfg"].get("side_pool", False) or bool(args.side_pool),
            "val_layer": int(init_ck["cfg"].get("val_layer", 0)) or int(args.val_layer),
            "switch_tokens": init_ck["cfg"].get("switch_tokens", False) or bool(args.switch_tokens),
            "opp_pol_head": init_ck["cfg"].get("opp_pol_head", False) or bool(args.opp_pol_head),
            "hl_gauss_bins": int(init_ck["cfg"].get("hl_gauss_bins", 0)) or int(args.hl_gauss_bins),
            "joint_q_head": init_ck["cfg"].get("joint_q_head", False) or bool(args.joint_q_head),
            "v12_aux_heads": init_ck["cfg"].get("v12_aux_heads", False) or bool(args.v12_aux_heads),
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
            mc_value_head=True,
            mc_heads=max(1, int(args.mc_heads)),
            mc_prior_scale=float(args.mc_prior_scale),
            swiglu=bool(args.swiglu),
            equivariant_roles=bool(args.equivariant_roles),
            gen1_features=bool(args.gen1_features),
            qk_policy=bool(args.qk_policy),
            sarsa_q_head=bool(args.sarsa_q),
            gen1_priors=bool(args.gen1_priors),
            manual_attn=bool(args.manual_attn),
            v12_features=bool(args.v12_features),
            side_pool=bool(args.side_pool),
            val_layer=int(args.val_layer),
            switch_tokens=bool(args.switch_tokens),
            opp_pol_head=bool(args.opp_pol_head),
            hl_gauss_bins=int(args.hl_gauss_bins),
            joint_q_head=bool(args.joint_q_head),
            v12_aux_heads=bool(args.v12_aux_heads),
        )

    model = LoxiasModel(cfg).to(device)
    model.value_trunk_scale = args.value_trunk_scale
    model.aux_trunk_scale = args.aux_trunk_scale
    if init_ck is not None:
        init_sd = init_ck.get("ema") or init_ck["model"]
        src_exp = int(init_ck["cfg"].get("policy_experts", 0))
        src_phid = int(init_ck["cfg"].get("policy_hidden", 0))
        src_prior = float(init_ck["cfg"].get("mc_prior_scale", 0.0))
        if cfg.policy_experts > 1 and src_exp <= 1:
            init_sd = upgrade_policy_state_dict_to_mole(init_sd, cfg.policy_experts, seed=args.seed)
        missing, unexpected = model.load_state_dict(init_sd, strict=False)
        if cfg.policy_hidden > 0 and src_phid == 0:
            zero_init_policy_mlp_residual(model)
        # Warm-start mc_value_head(s) from value_head ONLY when shapes match (not when value_head is HL-Gauss!)
        newly_added_priors = (cfg.mc_prior_scale > 0.0) and (src_prior <= 0.0)
        can_copy_vh = (cfg.hl_gauss_bins <= 1)
        if can_copy_vh and model.mc_value_head is not None and any(k.startswith("mc_value_head.") for k in missing):
            model.mc_value_head.load_state_dict(model.value_head.state_dict())
        elif can_copy_vh and model.mc_value_heads is not None and (any(k.startswith("mc_value_heads.") for k in missing) or newly_added_priors):
            vh_sd = model.value_head.state_dict()
            div_gen = torch.Generator(device="cpu").manual_seed(args.seed + 777)
            noise_mult = 0.15 if cfg.mc_prior_scale > 0.0 else 0.05
            for h_mod in model.mc_value_heads:
                h_mod.load_state_dict(vh_sd)
                with torch.no_grad():
                    for p in h_mod.parameters():
                        if p.ndim >= 2:
                            std = max(float(p.detach().float().std()), 1e-3)
                            eps = torch.randn(p.shape, generator=div_gen) * (noise_mult * std)
                            p.add_(eps.to(device=p.device, dtype=p.dtype))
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

    fused = (args.optimizer != "muon") and (args.fused_adam == "on" or (args.fused_adam == "auto" and device.type == "cuda"))
    if args.optimizer == "muon":
        opt = MuonAdamW(split_muon_param_groups(
            model, lr=1e-4, weight_decay=args.weight_decay,
            muon_lr_ratio=args.muon_lr_ratio, muon_momentum=args.muon_momentum,
            policy_lr_mult=args.policy_lr_mult, emb_lr_mult=args.emb_lr_mult,
        ))
        opt_params = [p for g in opt.param_groups for p in g["params"]]
    else:
        decay_p = [p for p in model.parameters() if p.ndim >= 2]
        nodecay_p = [p for p in model.parameters() if p.ndim < 2]
        opt = torch.optim.AdamW([
            {"params": decay_p, "weight_decay": args.weight_decay},
            {"params": nodecay_p, "weight_decay": 0.0},
        ], lr=1e-4, fused=fused)
        opt_params = decay_p + nodecay_p
    critic_params = _critic_head_params(model) if args.critic_steps > 0 else []
    critic_opt = torch.optim.AdamW(
        critic_params, lr=1e-4, weight_decay=args.weight_decay, fused=(device.type == "cuda")
    ) if critic_params else None
    teacher_anchor = None
    if args.teacher_ckpt and args.teacher_kl > 0.0:
        teacher_anchor = evalmod.load_selfplay(os.path.expanduser(args.teacher_ckpt), device).eval().requires_grad_(False)
        log(out, f"loaded decaying teacher KL anchor {args.teacher_ckpt} (w={args.teacher_kl:g} -> 0 over {args.teacher_kl_iters} iters)")
    found_inf = torch.zeros((), device=device)
    if fused:
        opt.found_inf = found_inf

    state = {
        "iteration": 0, "seen": 0, "games": 0,
        "lr_mult": 1.0, "ema_extra_steps": 0, "eg_rescored_total": 0,
    }
    if ck is not None:
        model.load_state_dict(ck["model"], strict=False)
        ema.load_state_dict(ck["ema"], strict=False)
        for d_, m_ in ema_extra.items():
            if str(d_) in ck.get("ema_extra", {}):
                m_.load_state_dict(ck["ema_extra"][str(d_)], strict=False)
            else:
                m_.load_state_dict(ema.state_dict())
        opt_loaded = load_optimizer(opt, ck["opt"], opt_params)
        state = ck["state"]
        for k_, v_ in (("games", 0), ("ema_extra_steps", 0), ("eg_rescored_total", 0)):
            state.setdefault(k_, v_)
        state["lr_mult"] = min(float(state.get("lr_mult", 1.0)), args.lr_mult_max)
        log(out, f"resumed train_v9 at iter {state['iteration']} ({state['seen']:,} dec, {state['games']:,} games)"
                 + ("" if opt_loaded else "; fresh optimizer moments"))

    use_compile = args.compile == "on" or (args.compile == "auto" and device.type == "cuda")
    step_fn = flat_ppo_step_v9
    act_fn = _act_forward
    act_q_fn = _act_forward_q
    act_merged_fn = _act_forward_merged
    act_merged_q_fn = _act_forward_merged_q
    act_pol_fn = _act_policy_only
    act_pol_noisy_fn = _act_policy_noisy
    ref_logp_fn = _ref_logp_forward
    teacher_logp_fn = _ref_logp_forward
    ema_val_fn = _ema_values_forward
    ema_val_priv_fn = _ema_values_priv_forward
    ema_val_cf_fn = _ema_values_forward
    critic_feat_fn = _extract_critic_feats
    if use_compile:
        try:
            torch._dynamo.config.recompile_limit = 64
            torch._dynamo.config.cache_size_limit = 64
            act_dyn = bool(args.forced_skip)
            step_fn = torch.compile(flat_ppo_step_v9, dynamic=False)
            act_fn = torch.compile(_act_forward, dynamic=act_dyn)
            act_q_fn = torch.compile(_act_forward_q, dynamic=act_dyn)
            act_merged_fn = torch.compile(_act_forward_merged, dynamic=False)
            act_merged_q_fn = torch.compile(_act_forward_merged_q, dynamic=False)
            act_pol_fn = torch.compile(_act_policy_only, dynamic=act_dyn)
            act_pol_noisy_fn = torch.compile(_act_policy_noisy, dynamic=act_dyn)
            ref_logp_fn = torch.compile(_ref_logp_forward, dynamic=False)
            teacher_logp_fn = torch.compile(_ref_logp_forward, dynamic=False)
            ema_val_fn = torch.compile(_ema_values_forward, dynamic=False)
            ema_val_priv_fn = torch.compile(_ema_values_priv_forward, dynamic=False)
            ema_val_cf_fn = torch.compile(_ema_values_forward, dynamic=True)
            critic_feat_fn = torch.compile(_extract_critic_feats, dynamic=False)
        except Exception as e:  # noqa: BLE001
            log(out, f"torch.compile unavailable ({type(e).__name__}): eager")

    envs = make_envs(
        args.games, threads, args.seed, args.tables, team_dirs,
        lanes=args.lanes, shares=team_shares, max_turns=args.max_turns,
        scenario_frac=args.scenario_frac,
    )
    if args.random_lead_frac > 0.0:
        for e in envs:
            e.set_random_lead_frac(args.random_lead_frac)
    if args.turn_offset_frac > 0.0:
        for e in envs:
            e.set_turn_offset_frac(args.turn_offset_frac)
    pool_sz = envs[0].pool_sizes_multi()
    team_exp3 = None
    if args.team_exp3:
        team_exp3 = TeamExp3(
            pool_sz, team_shares,
            gamma=args.team_exp3_gamma, gamma_floor=args.team_exp3_floor, gamma_tau=args.team_exp3_tau,
        )
        if ck is not None and "team_exp3" in ck:
            team_exp3.load_state_dict(ck["team_exp3"])
        p_init = team_exp3.probs()
        for e in envs:
            e.set_team_weights(p_init)

    collector = CollectorV9(
        envs, device, args.turns, cfg,
        act_fn=act_fn, act_q_fn=act_q_fn,
        act_merged_fn=act_merged_fn, act_merged_q_fn=act_merged_q_fn,
        act_pol_fn=act_pol_fn, act_pol_noisy_fn=act_pol_noisy_fn,
        ema_val_fn=ema_val_cf_fn,
        collect_priv=(cfg.belief_heads or cfg.belief_input or cfg.v12_aux_heads),
        track_teams=(team_exp3 is not None),
        unif_frac=args.unif_frac, pfsp_frac=args.pfsp_frac,
        temp_min=args.temp_min, temp_max=args.temp_max,
        opp_dropout_frac=args.opp_dropout_frac, opp_logit_noise=args.opp_logit_noise,
        mc_rand_frac=args.mc_rand_frac,
        mc_rand_start_min=args.mc_rand_start_min, mc_rand_start_max=args.mc_rand_start_max,
        mc_rand_min=args.mc_rand_min,
        mc_rand_max=args.mc_rand_max, mc_rand_temp=args.mc_rand_temp,
        opp_param_noise=args.opp_param_noise,
        cf_frac=args.cf_frac, cf_max_per_step=args.cf_max_per_step, cf_k=args.cf_k, cf_every=args.cf_every,
        exit_game_frac=args.exit_game_frac, exit_worlds=args.exit_worlds,
        exit_skip_prior=args.exit_skip_prior, exit_act_temp=args.exit_act_temp,
        exit_qre_alpha=args.exit_qre_alpha, exit_value_scale=args.exit_value_scale,
        eg_rescore=args.eg_rescore, ovo_per_step=args.ovo_per_step,
        forced_skip=bool(args.forced_skip),
        resign_thresh=args.resign_thresh, resign_keep_frac=args.resign_keep_frac,
        n_bufs=2 if args.async_collect else 1,
        seed=args.seed,
    )

    pool = None
    pool_model_unif = pool_model_pfsp = None
    unif_entry = pfsp_entry = None
    pool_iters_left = 0
    has_recurrent_pool = False
    if args.unif_frac > 0 or args.pfsp_frac > 0:
        pin_init = (args.pool_min_iter <= 0) and (args.pool_wr_cap >= 0.60)
        pool = LeagueOpponentPool(out, max_size=args.pool_size, seed=args.seed, hof_size=args.hof_size, pin_initial=pin_init)
        if ck is not None and "pool" in ck:
            pool.load_state_dict(ck["pool"])
        dropped_n = pool.prune(min_iter=args.pool_min_iter, max_size=args.pool_size)
        if dropped_n > 0:
            kept_its = [int(e["iter"]) for e in pool.entries]
            log(out, f"pruned league pool: dropped {dropped_n} stale snapshots -> kept {len(pool.entries)} (s{min(kept_its)}..s{max(kept_its)}, min_iter={args.pool_min_iter})")
        if not pool.entries:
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
        pool_model_unif = LoxiasModel(cfg).to(device).eval().requires_grad_(False)
        pool_model_pfsp = LoxiasModel(cfg).to(device).eval().requires_grad_(False)
        collector.set_pool_models(pool_model_unif, pool_model_pfsp)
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
            for temp_eval in (1.0, 0.0):
                r = evalmod.play(
                    cand, opp, games=args.eval_games, tables=args.tables,
                    teams=team_dirs, shares=team_shares, threads=threads,
                    seed=args.eval_seed, temperature=temp_eval, device=device, max_turns=args.eval_max_turns,
                )
                log(out, f"eval iter {it} T={temp_eval:g} vs {name}: {100 * r['score']:.1f}% ± {100 * r['se']:.1f} "
                         f"({r['wins']}-{r['losses']}-{r['ties']} of {r['games']}, {r['seconds']} s)")
                with open(out / "eval.jsonl", "a") as f:
                    f.write(json.dumps({
                        "iteration": it, "seen": state["seen"], "games": state["games"],
                        "opponent": name, "temperature": temp_eval, **r,
                    }) + "\n")

    def save_latest() -> None:
        if not all(bool(torch.isfinite(p).all()) for p in model.parameters()):
            return
        payload = {
            "cfg": asdict(cfg), "model": model.state_dict(), "ema": ema.state_dict(),
            "ema_extra": {str(d_): m_.state_dict() for d_, m_ in ema_extra.items()},
            "opt": opt.state_dict(), "state": state, "args": vars(args),
        }
        if pool is not None:
            payload["pool"] = pool.state_dict()
            if pool.externals:
                payload["pool_ext"] = pool.ext_state_dict()
        if team_exp3 is not None:
            payload["team_exp3"] = team_exp3.state_dict()
        torch.save(payload, latest.with_suffix(".tmp"))
        os.replace(latest.with_suffix(".tmp"), latest)

    m_params, e_params = list(model.parameters()), list(ema.parameters())
    ema_extra_params = {d_: list(m_.parameters()) for d_, m_ in ema_extra.items()}
    val_head_ids = {id(p) for p in model.value_head.parameters()}
    if model.mc_value_head is not None:
        val_head_ids |= {id(p) for p in model.mc_value_head.parameters()}
    if model.mc_value_heads is not None:
        val_head_ids |= {id(p) for p in model.mc_value_heads.parameters()}
    if model.q_move is not None:
        val_head_ids |= {id(p) for p in model.q_move.parameters()}
    if model.q_switch is not None:
        val_head_ids |= {id(p) for p in model.q_switch.parameters()}
    for nm in ("oppact", "katago_own", "katago_opp", "katago_margin", "belief_species", "belief_moves",
               "jq_u_mv", "jq_u_sw", "jq_v_mv", "jq_v_sw", "jq_opp_a",
               "pp_usage_head", "pp_margin_head", "turn_outcome_head", "volatility_head", "priv_mon_enc", "priv_critic"):
        if hasattr(model, nm) and getattr(model, nm) is not None:
            val_head_ids |= {id(p) for p in getattr(model, nm).parameters()}

    gen = torch.Generator(device=device).manual_seed(args.seed)
    cons_gen = torch.Generator(device=device).manual_seed(args.seed + 41)
    gpu = GpuMonitor(device)

    ext_names = [e["name"] for e in pool.externals] if pool is not None else []
    share_fmt = "/".join(f"{100 * s:.1f}%" for s in team_shares)
    sp_frac = max(0.0, 1.0 - args.unif_frac - args.pfsp_frac)
    cd_str = f"cd={args.cooldown_from}+{args.cooldown_iters}({args.cooldown_shape})" if args.cooldown_from > 0 else "plateau"
    v10_tag = f" swiglu={cfg.swiglu} eq={cfg.equivariant_roles} gen1={cfg.gen1_features} priors={cfg.gen1_priors} qkp={cfg.qk_policy} qh={cfg.sarsa_q_head}"
    qf_tag = f" qf={args.q_filter_keep:g}(fl={args.q_filter_floor:g}@it{args.q_filter_warmup})" if (cfg.sarsa_q_head and args.q_filter_keep > 0) else ""
    ht_tag = f" ht={args.ht_top_frac:g}/{args.ht_low_frac:g}" if args.ht_top_frac > 0 else ""
    sys_tag = f"{ht_tag}{' fskip' if args.forced_skip else ''}{' async' if args.async_collect else ''}"
    as_tag = f" as_mag={args.attack_switch_magnet:g}" if args.attack_switch_magnet > 0 else ""
    mmd_tag = f" mmd={args.mmd_kl:g}@{args.mmd_ema:g}" if args.mmd_kl > 0 else ""
    exp3_tag = f" exp3(g={args.team_exp3_gamma:g}->{args.team_exp3_floor:g})" if team_exp3 is not None else ""
    log(out, f"train_v9: LoxiasModel {count_parameters(model):,} params (d={cfg.d} L={cfg.layers} ff={cfg.ff} "
             f"belin={cfg.belief_input}@{cfg.belief_layer} softcap={cfg.softcap:g} mole={cfg.policy_experts}(h={cfg.policy_hidden}) "
             f"mc_heads={cfg.mc_heads}(prior={cfg.mc_prior_scale:g}){v10_tag}) | "
             f"T=[{args.temp_min:g},{args.temp_max:g}] league={int(round(100*args.unif_frac))}/{int(round(100*args.pfsp_frac))}/{int(round(100*sp_frac))} "
             f"(n={args.pool_size},cap={args.pool_wr_cap:g},ext={ext_names}) ent_floor={args.entropy_floor:g}(w={args.entropy_floor_w:g}){as_tag}{mmd_tag}{qf_tag}{sys_tag} "
             f"opp_drop={args.opp_dropout_frac:g}(sig={args.opp_logit_noise:g}) "
             f"mc_rand={args.mc_rand_frac:g}(t{args.mc_rand_start_min}-{args.mc_rand_start_max},len={args.mc_rand_min}-{args.mc_rand_max}@T={args.mc_rand_temp:g},w={args.mc_weight:g}) "
             f"cons(k={cons_ks},w={args.cons_weight:g}) "
             f"exit1p(g={args.exit_game_frac:g},w={args.exit_worlds},skip={args.exit_skip_prior:g},pi_w={args.exit_pi_weight:g},cf_w={args.cf_weight:g}) "
             f"param_noise={args.opp_param_noise:g} | "
             f"opt={args.optimizer}(r={args.muon_lr_ratio:g}) sched={args.lr_schedule}({cd_str}) "
             f"bs={args.batch_size}x{args.accum}x{args.epochs}ep teams={pool_sz}({share_fmt}){exp3_tag}; "
             f"{args.games}x{args.turns} on {device} ({threads}t)")

    if state["iteration"] == 0 and args.eval_every > 0:
        run_eval(0)

    def _stop(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _stop)
    mmd_model = ema_extra.get(args.mmd_ema) if args.mmd_kl > 0 else None
    need_1ply = (args.exit_game_frac > 0.0) or (args.cf_frac > 0.0 and (args.cf_weight > 0.0 or args.exit_pi_weight > 0.0))

    # v11: Optional 2-slot in-process rollout/learner overlap on a secondary CUDA stream (zero MPS=OFF tax!)
    async_exec = ThreadPoolExecutor(max_workers=1) if args.async_collect else None
    collect_stream = torch.cuda.Stream(device=device) if (args.async_collect and device.type == "cuda") else None
    act_gen = torch.Generator(device=device).manual_seed(args.seed + 997) if args.async_collect else gen
    ht_gen = torch.Generator(device=device).manual_seed(args.seed + 1337)
    if args.async_collect:
        actor_model = LoxiasModel(cfg).to(device).eval().requires_grad_(False)
        actor_model.load_state_dict(model.state_dict())
        actor_params = list(actor_model.parameters())
        if need_1ply:
            actor_ema = LoxiasModel(cfg).to(device).eval().requires_grad_(False)
            actor_ema.load_state_dict(ema.state_dict())
            actor_ema_params = list(actor_ema.parameters())
        else:
            actor_ema = None
            actor_ema_params = None
    else:
        actor_model = model
        actor_params = None
        actor_ema = ema if need_1ply else None
        actor_ema_params = None

    def _sync_actor_and_pool() -> tuple:
        """Called ONLY while collect_thread is idle: sync actor_model weights and resample league pool if due."""
        nonlocal unif_entry, pfsp_entry, pool_iters_left
        if args.async_collect:
            with torch.no_grad():
                torch._foreach_copy_(actor_params, m_params)
                if actor_ema_params is not None:
                    torch._foreach_copy_(actor_ema_params, e_params)
        need_u = (args.unif_frac > 0 and unif_entry is None)
        need_p = (args.pfsp_frac > 0 and pfsp_entry is None)
        if pool is not None and (pool_iters_left <= 0 or need_u or need_p):
            if args.unif_frac > 0:
                unif_entry, u_pl = pool.sample_uniform(pool_model_unif, wr_cap=args.pool_wr_cap)
                collector.set_pool_player("unif", u_pl)
            if args.pfsp_frac > 0:
                pfsp_entry, p_pl = pool.sample_pfsp(pool_model_pfsp, power=args.pfsp_power, eps=args.pfsp_eps, wr_cap=args.pool_wr_cap)
                collector.set_pool_player("pfsp", p_pl)
            pool_iters_left = max(1, int(args.pool_switch_every))
        if pool is not None:
            pool_iters_left -= 1
        return unif_entry, pfsp_entry

    def _launch_collect(slot_i: int):
        u_ent, p_ent = _sync_actor_and_pool()
        sync_ev = None
        if collect_stream is not None:
            sync_ev = torch.cuda.Event()
            sync_ev.record(torch.cuda.current_stream(device))

        def _worker_run():
            if collect_stream is not None:
                if sync_ev is not None:
                    collect_stream.wait_event(sync_ev)
                with torch.cuda.stream(collect_stream):
                    res = collector.run(
                        actor_model, amp, act_gen,
                        ema_model=actor_ema if need_1ply else None,
                        slot=slot_i, return_result=True,
                    )
                    done_ev = torch.cuda.Event()
                    done_ev.record(collect_stream)
                res["done_ev"] = done_ev
            else:
                res = collector.run(
                    actor_model, amp, act_gen,
                    ema_model=actor_ema if need_1ply else None,
                    slot=slot_i, return_result=True,
                )
                res["done_ev"] = None
            res["unif_entry"] = u_ent
            res["pfsp_entry"] = p_ent
            return res

        return async_exec.submit(_worker_run)

    pending_fut = None
    next_slot = 0
    gc_frozen = False
    session_iters = 0

    try:
        while state["iteration"] < args.iterations:
            it = state["iteration"] + 1
            session_iters += 1
            t0 = time.time()

            # v11: gc.freeze() right after first-iter compile warmup + clean periodic safety sweep every 100 iters
            if (not gc_frozen) and session_iters > 1:
                gc.collect()
                gc.freeze()
                _gt0, _gt1, _ = gc.get_threshold()
                gc.set_threshold(_gt0, _gt1, 1 << 30)
                gc_frozen = True
            elif gc_frozen and session_iters % 100 == 0 and pending_fut is None:
                gc.unfreeze()
                gc.collect()
                gc.freeze()

            if pending_fut is not None:
                t_w0 = time.time()
                res = pending_fut.result()
                pending_fut = None
                if res["done_ev"] is not None:
                    torch.cuda.current_stream(device).wait_event(res["done_ev"])
                t_wait = time.time() - t_w0
                u_used, p_used = res["unif_entry"], res["pfsp_entry"]
            else:
                u_used, p_used = _sync_actor_and_pool()
                res = collector.run(
                    actor_model, amp, act_gen,
                    ema_model=actor_ema if need_1ply else None,
                    slot=next_slot, return_result=True,
                )
                t_wait = res["t_act"]
                next_slot = (next_slot + 1) % collector.n_bufs

            b = res["buf"]
            boot = res["boot"]
            t_act = res["t_act"]
            if pool is not None:
                ug, us = res["unif_stats"]
                pg, ps = res["pfsp_stats"]
                pool.update_entry(u_used, ug, us)
                pool.update_entry(p_used, pg, ps)
            if team_exp3 is not None and res["ended_teams_cpu"] is not None:
                e_mask_cpu = res["ended_cpu"]
                if bool(e_mask_cpu.any()):
                    team_exp3.update(
                        res["ended_teams_cpu"][e_mask_cpu],
                        res["ended_probs_cpu"][e_mask_cpu],
                        res["outcome_cpu"][e_mask_cpu],
                    )
                    p_new = team_exp3.probs()
                    for e in envs:
                        e.set_team_weights(p_new)

            # Immediately launch iter t+1 collection in the disjoint slot while iter t runs GAE + EMA + PPO!
            # Skip pre-launch on first session iter (compile warmup), eval iters, or final iter.
            cd_end_it = (args.cooldown_from + args.cooldown_iters - 1) if args.cooldown_from > 0 else -1
            will_eval = args.eval_every > 0 and (it % args.eval_every == 0 or it == cd_end_it)
            will_stop = (it >= args.iterations) or (args.stop_after_cooldown and cd_end_it > 0 and it >= cd_end_it)
            if args.async_collect and session_iters >= 2 and (not will_eval) and (not will_stop):
                pending_fut = _launch_collect(next_slot)
                next_slot = (next_slot + 1) % collector.n_bufs

            # Single fused compiled val_layer=4 EMA pass for V_EMA consistency, MC boot, AND optional priv_critic GAE baseline!
            t_ema0 = time.time()
            T_len, R_tot = b["valid"].shape
            v_ema = torch.zeros(T_len, R_tot, dtype=torch.float32, device=device)
            ema.eval()
            ema_bs = max(args.batch_size, 8192 if device.type == "cuda" else 4096)
            # Only use priv_critic as GAE advantage baseline after 30 iters of critic warmup (NEVER for tgt_v!)
            use_priv_now = bool(args.use_priv_gae and ema.priv_critic is not None and collector.collect_priv and it >= max(30, args.value_warmup + 20))

            def _run_ema_padded(ids_in: torch.Tensor, fl_in: torch.Tensor, leg_in: torch.Tensor):
                n_in = ids_in.shape[0]
                if n_in == ema_bs:
                    return ema_val_fn(ema, ids_in, fl_in, leg_in, amp)
                pad = ema_bs - n_in
                ids_p = torch.cat([ids_in, ids_in[:1].expand(pad, -1)], dim=0)
                fl_p = torch.cat([fl_in, fl_in[:1].expand(pad, -1)], dim=0)
                leg_p = torch.cat([leg_in, leg_in[:1].expand(pad, -1)], dim=0)
                ve_p, mcb_p = ema_val_fn(ema, ids_p, fl_p, leg_p, amp)
                return ve_p[:n_in], mcb_p[:n_in]

            def _run_ema_priv_padded(ids_in: torch.Tensor, fl_in: torch.Tensor, leg_in: torch.Tensor, pi_in: torch.Tensor, pf_in: torch.Tensor):
                n_in = ids_in.shape[0]
                if n_in == ema_bs:
                    return ema_val_priv_fn(ema, ids_in, fl_in, leg_in, pi_in, pf_in, amp)
                pad = ema_bs - n_in
                ve_p, mcb_p, pr_p = ema_val_priv_fn(
                    ema,
                    torch.cat([ids_in, ids_in[:1].expand(pad, -1)], dim=0),
                    torch.cat([fl_in, fl_in[:1].expand(pad, -1)], dim=0),
                    torch.cat([leg_in, leg_in[:1].expand(pad, -1)], dim=0),
                    torch.cat([pi_in, pi_in[:1].expand(pad, -1)], dim=0),
                    torch.cat([pf_in, pf_in[:1].expand(pad, -1)], dim=0),
                    amp,
                )
                return ve_p[:n_in], mcb_p[:n_in], pr_p[:n_in]

            probs_key_gae = "probs"
            with torch.no_grad():
                ord_mask = b["valid"] & (~b["in_mc_rand"])
                ord_idx = torch.nonzero(ord_mask.reshape(-1), as_tuple=False).squeeze(1)
                n_ord = int(ord_idx.numel())
                if use_priv_now:
                    p_probs = b["probs"].float().clone()
                    p_flat = p_probs.reshape(-1, 3)
                if n_ord > 0:
                    flat_ids = b["ids"].reshape(-1, b["ids"].shape[-1])
                    flat_fl = b["floats"].reshape(-1, b["floats"].shape[-1])
                    flat_leg = b["legal"].reshape(-1, b["legal"].shape[-1])
                    v_ema_flat = v_ema.reshape(-1)
                    if use_priv_now:
                        flat_pid = b["priv_ids"].reshape(-1, b["priv_ids"].shape[-1])
                        flat_pfl = b["priv_floats"].reshape(-1, b["priv_floats"].shape[-1])
                        for j in range(0, n_ord, ema_bs):
                            ix = ord_idx[j:j + ema_bs]
                            ve_j, _, pr_j = _run_ema_priv_padded(flat_ids[ix], flat_fl[ix], flat_leg[ix], flat_pid[ix], flat_pfl[ix])
                            v_ema_flat[ix] = ve_j
                            p_flat[ix] = pr_j
                        b["priv_probs"] = p_probs.half()
                        boot["priv_probs"] = boot["probs"]
                        probs_key_gae = "priv_probs"
                    else:
                        for j in range(0, n_ord, ema_bs):
                            ix = ord_idx[j:j + ema_bs]
                            ve_j, _ = _run_ema_padded(flat_ids[ix], flat_fl[ix], flat_leg[ix])
                            v_ema_flat[ix] = ve_j
                # Boot states for EMA consistency & MC head bootstrap
                v_ema_boot = torch.zeros(R_tot, dtype=torch.float32, device=device)
                mc_boot_probs = boot["probs"].clone()
                for j in range(0, R_tot, ema_bs):
                    sl = slice(j, min(j + ema_bs, R_tot))
                    vb_j, mcb_j = _run_ema_padded(boot["ids"][sl], boot["floats"][sl], boot["legal"][sl])
                    v_ema_boot[sl] = vb_j
                    mc_boot_probs[sl] = mcb_j

            # GAE advantages & value targets:
            # ALWAYS compute tgt_v from public student `probs` (never pollute student critic targets with priv_critic!).
            # When use_priv_now is active (it >= 30), use priv_probs ONLY as the lower-variance GAE advantage baseline.
            adv_v, tgt_v = targets_v9(
                b, boot, args.lambda_adv, args.lambda_value,
                probs_key="probs", gamma=args.gamma, timeout_loss=bool(args.timeout_loss),
            )
            if probs_key_gae == "priv_probs":
                adv_v, _ = targets_v9(
                    b, boot, args.lambda_adv, args.lambda_value,
                    probs_key="priv_probs", gamma=args.gamma, timeout_loss=bool(args.timeout_loss),
                )
            eg_mask = b["eg_ok"] & b["valid"] & (~b["in_mc_rand"])
            eg_count = int(eg_mask.sum())
            if eg_count > 0:
                ev = b["eg_val"][eg_mask].float().clamp(0.0, 1.0)
                tgt_v = tgt_v.clone()
                tgt_v[eg_mask] = torch.stack([ev, 1.0 - ev, torch.zeros_like(ev)], dim=-1)
                state["eg_rescored_total"] += eg_count

            # Item 5: Pure MC targets for mc_value_head
            mc_tgt, mc_w, mc_exact_frac = compute_mc_targets(
                b, boot, mc_boot_probs,
                mc_only_post=args.mc_only_post, mc_post_weight=args.mc_post_weight,
            )
            # Item 6: Multistep EMA consistency targets (k in {1, 2, 4}, terminal when reached)
            cons_tgt, cons_ok = compute_consistency_targets(v_ema, v_ema_boot, b, boot, generator=cons_gen, ks=cons_ks)
            # v10/v12: Expected SARSA targets Q_tgt in [0, 1] (optionally mixed with TD(lam) win-prob in v12)
            if cfg.sarsa_q_head:
                q_tgt, q_ok = compute_sarsa_targets(b, boot, tgt_v=tgt_v, td_mix=args.q_td_mix)
            else:
                q_tgt = torch.zeros_like(cons_tgt)
                q_ok = torch.zeros_like(cons_ok)
            v12_aux_tgt = compute_v12_aux_targets(b, boot) if cfg.v12_aux_heads else None
            t_ema = time.time() - t_ema0

            # Exclude T=3 random prefix turns from PPO/value training; exclude Active ExIt searched games from PPO surrogate
            train_mask = b["valid"] & (~b["in_mc_rand"])
            eligible = train_mask & (~b["forced"]) & (~b["is_exit_game"])
            adv, keep, _, _, adv_scale = cap_and_filter(
                adv_v, eligible, args.adv_cap_quantile, args.filter_quantile, args.filter_min,
                "rms", adv_norm=args.adv_norm, adv_z_clip=args.adv_z_clip, adv_target_rms=args.adv_target_rms,
            )
            if args.adv_winsor > 0.0:
                adv = adv.clamp(-float(args.adv_winsor), float(args.adv_winsor))
            q_corr = 0.0
            q_sp_mean = 0.0
            if cfg.sarsa_q_head and bool(eligible.any()):
                qs_el = b["q_spread"][eligible].float()
                q_sp_mean = float(qs_el.mean())
                qa_el = (b["q_taken"][eligible].float() - b["q_exp"][eligible].float()) * 2.0
                av_el = adv_v[eligible].float()
                if qa_el.numel() > 16:
                    qa_c = qa_el - qa_el.mean()
                    av_c = av_el - av_el.mean()
                    denom = (qa_c.norm() * av_c.norm()).clamp_min(1e-8)
                    q_corr = float((qa_c * av_c).sum() / denom)
                # v10: legacy PPO-mask Q-spread filtering (used only if oak row subsampling --q-spread-keep is off)
                if args.q_spread_keep <= 0.0 and args.q_filter_keep > 0.0 and args.q_filter_keep < 1.0 and it > args.q_filter_warmup:
                    thr = torch.quantile(qs_el, 1.0 - float(args.q_filter_keep))
                    u_fl = torch.rand(keep.shape, generator=gen, device=device) < float(args.q_filter_floor)
                    keep = keep & ((b["q_spread"].float() >= thr) | u_fl)
            kt = (
                katago_targets(b["ids"], b["floats"], train_mask, b["first"], b["ended"], b["outcome"])
                if (args.katago_weight > 0 and cfg.katago_heads)
                else None
            )

            v_idx = torch.nonzero(train_mask.reshape(-1), as_tuple=False).squeeze(1)
            n_dec = int(v_idx.numel())
            if n_dec == 0:
                continue

            # v12: oak-style pre-transition Q-spread row subsampling (unbiased for Policy+V+Q, zero IPS weights, 2x faster learner!)
            # OR v11 Horvitz-Thompson stratified |adv| subsampling when --ht-top-frac > 0
            if args.q_spread_keep > 0.0 and cfg.sarsa_q_head:
                qsp_all = b["q_spread"].reshape(-1).index_select(0, v_idx).float()
                elig_all = eligible.reshape(-1).index_select(0, v_idx)
                must_all = (b["cf_ok"] | b["exit_pi_ok"]).reshape(-1).index_select(0, v_idx)
                qs_loc, qs_rw = q_spread_subsample(
                    qsp_all, elig_all, must_all,
                    keep_frac=args.q_spread_keep, floor_frac=args.q_spread_floor,
                    iteration=it, warmup=args.q_spread_warmup, generator=ht_gen,
                )
                v_idx = v_idx.index_select(0, qs_loc)
                n_train = int(v_idx.numel())
                perm0 = torch.randperm(n_train, device=device)
                v_idx = v_idx.index_select(0, perm0)
                f_rw = qs_rw.index_select(0, perm0)
            elif args.ht_top_frac > 0.0:
                adv_abs_all = adv.reshape(-1).index_select(0, v_idx).abs()
                elig_all = eligible.reshape(-1).index_select(0, v_idx)
                must_all = (b["cf_ok"] | b["exit_pi_ok"]).reshape(-1).index_select(0, v_idx)
                ht_loc, ht_rw = ht_subsample(
                    adv_abs_all, elig_all, must_all,
                    top_frac=args.ht_top_frac, low_frac=args.ht_low_frac, generator=ht_gen,
                )
                v_idx = v_idx.index_select(0, ht_loc)
                n_train = int(v_idx.numel())
                perm0 = torch.randperm(n_train, device=device)
                v_idx = v_idx.index_select(0, perm0)
                f_rw = ht_rw.index_select(0, perm0)
            else:
                n_train = n_dec
                perm0 = torch.randperm(n_train, device=device)
                v_idx = v_idx.index_select(0, perm0)
                f_rw = torch.ones(n_train, dtype=torch.float32, device=device)

            def _sel(t_in: torch.Tensor) -> torch.Tensor:
                return t_in.reshape(-1, *t_in.shape[2:]).index_select(0, v_idx)

            f_ids = _sel(b["ids"])
            f_fl = _sel(b["floats"])
            f_leg = _sel(b["legal"])
            f_frc = _sel(b["forced"])
            f_act = _sel(b["action"])
            f_lp = _sel(b["logp"])
            f_temp = _sel(b["temp"])
            f_adv = _sel(adv)
            f_tgt_v = _sel(tgt_v)
            f_keep = _sel(keep)
            f_mc_tgt = _sel(mc_tgt)
            f_mc_w = _sel(mc_w)
            f_cons_tgt = _sel(cons_tgt)
            f_cons_ok = _sel(cons_ok)
            f_q_tgt = _sel(q_tgt)
            f_q_ok = _sel(q_ok)
            f_cf_val = _sel(b["cf_val"])
            f_cf_ok = _sel(b["cf_ok"])
            f_exit_pi = _sel(b["exit_pi"])
            f_exit_pi_ok = _sel(b["exit_pi_ok"])
            f_is_exit = _sel(b["is_exit_game"])
            f_opp = _sel(b["oppact"])
            mc_post_cnt = int((train_mask & b["mc_post"]).sum())
            cf_cnt = int(f_cf_ok.sum())
            ex_dec_cnt = int(f_is_exit.sum())
            cons_cov = float(f_cons_ok.float().mean())

            if collector.collect_priv:
                f_pid = _sel(b["priv_ids"])
                f_pfl = _sel(b["priv_floats"])
            else:
                f_pid = torch.zeros(n_train, 36, dtype=torch.int16, device=device)
                f_pfl = torch.zeros(n_train, 18, dtype=torch.float16, device=device)
            if kt is not None:
                f_ko, f_kom = _sel(kt["kt_own"]), _sel(kt["kt_own_m"])
                f_kp, f_kpm = _sel(kt["kt_opp"]), _sel(kt["kt_opp_m"])
                f_km, f_kok = _sel(kt["kt_margin"]), _sel(kt["kt_ok"])
            else:
                z = torch.zeros(n_train, device=device)
                f_ko = f_kom = f_kp = f_kpm = f_km = f_kok = z
            if v12_aux_tgt is not None:
                f_pp_u = _sel(v12_aux_tgt["pp_usage"])
                f_pp_m = _sel(v12_aux_tgt["pp_margin"])
                f_pp_ok = _sel(v12_aux_tgt["pp_ok"])
                f_turn = _sel(v12_aux_tgt["turn_outcome"])
                f_turn_ok = _sel(v12_aux_tgt["turn_ok"])
                f_vol = _sel(v12_aux_tgt["volatility"])
                f_vol_ok = _sel(v12_aux_tgt["vol_ok"])
            else:
                f_pp_u = f_pp_m = f_pp_ok = f_turn = f_turn_ok = f_vol = f_vol_ok = None

            bs = min(args.batch_size, n_train)
            n_micro = n_train // bs
            n_steps_ep = max(1, n_micro // args.accum)
            n_micro_used = min(n_micro, n_steps_ep * args.accum)
            used = n_micro_used * bs
            dec_per_step = bs * args.accum

            lr, _, in_cooldown = lr_schedule_v65(
                state["seen"], dec_per_step, 50.0 if args.init else 1.0,
                schedule=args.lr_schedule, lr_max=args.lr_max, lr_min=args.lr_min,
                lr_warmup_iters=args.lr_warmup_iters, lr_total_decisions=args.lr_total_decisions,
                iteration=it, cooldown_from=args.cooldown_from,
                cooldown_iters=args.cooldown_iters, cooldown_shape=args.cooldown_shape,
            )
            warm = it <= args.value_warmup
            lr_mult_used = state["lr_mult"]
            lr *= lr_mult_used * args.lr_scale
            set_optimizer_lr(opt, lr)
            if critic_opt is not None:
                for pg in critic_opt.param_groups:
                    pg["lr"] = lr * float(args.critic_lr_mult)

            t1 = time.time()
            model.train()
            zero = torch.zeros((), device=device)
            t_pol_w = torch.tensor(0.0 if warm else 1.0, dtype=torch.float32, device=device)
            t_ref_kl = torch.tensor(args.mmd_kl if (mmd_model is not None and not warm) else 0.0, dtype=torch.float32, device=device)
            t_bel_mix = torch.tensor(0.0, dtype=torch.float32, device=device)
            tkl_cur = 0.0
            if teacher_anchor is not None and args.teacher_kl > 0.0 and args.teacher_kl_iters > 0 and it <= args.teacher_kl_iters and not warm:
                tkl_cur = float(args.teacher_kl) * max(0.0, 1.0 - float(it - 1) / float(args.teacher_kl_iters))
            # Keep tensor type static across warm -> RL -> post-decay so TorchDynamo NEVER recompiles step_fn!
            t_tkl_w = torch.tensor(tkl_cur, dtype=torch.float32, device=device) if teacher_anchor is not None else None
            keys = ("loss", "vce", "qce", "mc", "mc_std", "cons", "cf", "expi", "entl", "clip", "kl", "ent", "hnorm", "ref_kl", "opp", "kt", "bel", "skipped")
            sums = {k: zero for k in keys}
            ran_steps = 0
            early_stopped = False
            n_epochs = max(1, int(args.epochs))

            for ep in range(n_epochs):
                perm = None if ep == 0 else torch.randperm(n_train, device=device)
                for s in range(n_steps_ep):
                    ran_steps += 1
                    opt.zero_grad(set_to_none=True)
                    parts = min(args.accum, n_micro - s * args.accum)
                    if parts <= 0:
                        ran_steps -= 1
                        break
                    step_loss = zero
                    st = {k: zero for k in keys if k not in ("loss", "skipped")}
                    for j in range(parts):
                        m_idx = s * args.accum + j
                        sl = slice(m_idx * bs, (m_idx + 1) * bs)
                        ix = sl if perm is None else perm[sl]
                        mb_ids = f_ids[ix]
                        mb_fl = f_fl[ix]
                        mb_leg = f_leg[ix]
                        mb_lp = f_lp[ix]
                        if mmd_model is not None and not warm:
                            with torch.no_grad():
                                ref_lp = ref_logp_fn(mmd_model, mb_ids, mb_fl, mb_leg, amp)
                        else:
                            ref_lp = mb_lp.float()
                        if teacher_anchor is not None:
                            if tkl_cur > 0.0:
                                with torch.no_grad():
                                    t_lp = teacher_logp_fn(teacher_anchor, mb_ids, mb_fl, mb_leg, amp)
                            else:
                                t_lp = mb_lp.float()
                        else:
                            t_lp = None
                        (
                            loss_p, vce_p, mc_p, mcs_p, cons_p, cf_p, expi_p, entl_p, clp_p, kl_p,
                            ent_p, hn_p, ref_p, opp_p, kt_p, bel_p, qce_p,
                        ) = step_fn(
                            model, mb_ids, mb_fl, mb_leg, f_frc[ix], f_act[ix], mb_lp, mb_lp, f_temp[ix],
                            f_adv[ix], f_tgt_v[ix], f_keep[ix],
                            f_mc_tgt[ix], f_mc_w[ix],
                            f_cons_tgt[ix], f_cons_ok[ix],
                            f_cf_val[ix], f_cf_ok[ix],
                            f_exit_pi[ix], f_exit_pi_ok[ix], f_is_exit[ix],
                            f_opp[ix], f_pid[ix], f_pfl[ix], ref_lp,
                            f_ko[ix], f_kom[ix], f_kp[ix], f_kpm[ix], f_km[ix], f_kok[ix],
                            amp, args.clip, args.kl_behavior,
                            args.entropy_floor, args.entropy_floor_w,
                            t_pol_w, args.value_weight, args.mc_weight, args.mc_boot_prob,
                            args.cons_weight, args.cf_weight, args.exit_pi_weight,
                            args.oppact_weight, args.katago_weight, args.belief_weight,
                            t_ref_kl, t_bel_mix, False,
                            f_q_tgt[ix], f_q_ok[ix], args.q_weight if cfg.sarsa_q_head else 0.0, args.attack_switch_magnet,
                            f_rw[ix],
                            args.opp_pol_weight if cfg.opp_pol_head else 0.0,
                            args.joint_q_weight if cfg.joint_q_head else 0.0,
                            args.v12_aux_weight if cfg.v12_aux_heads else 0.0,
                            args.priv_critic_weight if cfg.v12_aux_heads else 0.0,
                            f_pp_u[ix] if f_pp_u is not None else None,
                            f_pp_m[ix] if f_pp_m is not None else None,
                            f_pp_ok[ix] if f_pp_ok is not None else None,
                            f_turn[ix] if f_turn is not None else None,
                            f_turn_ok[ix] if f_turn_ok is not None else None,
                            f_vol[ix] if f_vol is not None else None,
                            f_vol_ok[ix] if f_vol_ok is not None else None,
                            t_lp, t_tkl_w,
                        )
                        (loss_p / parts).backward()
                        step_loss = step_loss + loss_p.detach() / parts
                        st["vce"] = st["vce"] + vce_p / parts
                        st["qce"] = st["qce"] + qce_p / parts
                        st["mc"] = st["mc"] + mc_p / parts
                        st["mc_std"] = st["mc_std"] + mcs_p / parts
                        st["cons"] = st["cons"] + cons_p / parts
                        st["cf"] = st["cf"] + cf_p / parts
                        st["expi"] = st["expi"] + expi_p / parts
                        st["entl"] = st["entl"] + entl_p / parts
                        st["clip"] = st["clip"] + clp_p / parts
                        st["kl"] = st["kl"] + kl_p / parts
                        st["ent"] = st["ent"] + ent_p / parts
                        st["hnorm"] = st["hnorm"] + hn_p / parts
                        st["ref_kl"] = st["ref_kl"] + ref_p / parts
                        st["opp"] = st["opp"] + opp_p / parts
                        st["kt"] = st["kt"] + kt_p / parts
                        st["bel"] = st["bel"] + bel_p / parts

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
                        st_kl_val = float(st["kl"]) if check_es else 0.0
                    else:
                        if check_es:
                            bad_f, st_kl_val = torch.stack([bad.float(), st["kl"]]).tolist()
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
                    for k in st:
                        sums[k] = sums[k] + torch.where(ok, st[k], zero)
                    sums["skipped"] = sums["skipped"] + bad.float()
                    if check_es and st_kl_val > args.kl_early_stop * args.target_kl:
                        early_stopped = True
                        break
                if early_stopped:
                    break

            # v12: Fast decoupled critic/Q minibatch passes on detached trunk features (0 trunk backprop!)
            c_steps_done = 0
            if critic_opt is not None and args.critic_steps > 0:
                c_steps_done = run_decoupled_critic_steps(
                    model, critic_opt, critic_params,
                    f_ids, f_fl, f_leg, f_act, f_tgt_v, f_q_tgt, f_q_ok, f_mc_tgt, f_mc_w, f_opp, f_pid, f_pfl, f_rw,
                    amp=amp, critic_steps=args.critic_steps, critic_bs=args.critic_bs, grad_clip=args.grad_clip,
                    value_weight=args.value_weight, q_weight=args.q_weight if cfg.sarsa_q_head else 0.0,
                    joint_q_weight=args.joint_q_weight if cfg.joint_q_head else 0.0,
                    mc_weight=args.mc_weight, mc_boot_prob=args.mc_boot_prob,
                    priv_critic_weight=args.priv_critic_weight if cfg.v12_aux_heads else 0.0,
                    critic_feat_fn=critic_feat_fn if use_compile else None,
                )
                if c_steps_done > 0:
                    with torch.no_grad():
                        torch._foreach_lerp_(e_params, m_params, 1.0 - args.ema)
                        # Keep training-only priv_critic EMA tracking model.priv_critic swiftly so it is never stale
                        if ema.priv_critic is not None and model.priv_critic is not None:
                            pe_p = list(ema.priv_critic.parameters()) + list(ema.priv_mon_enc.parameters())
                            pm_p = list(model.priv_critic.parameters()) + list(model.priv_mon_enc.parameters())
                            torch._foreach_lerp_(pe_p, pm_p, 0.10)

            # Post-update KL at behavior temperature for adaptive lr_mult + max(pi)>0.99 overconfidence probe
            with torch.no_grad():
                ns = min(bs, used)
                si = slice(0, ns)
                model.eval()
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                    fl_s = f_fl[si].bfloat16() if amp else f_fl[si].float()
                    lg_s, _ = model(f_ids[si], fl_s, f_leg[si], policy_only=True)
                leg_s = f_leg[si] > 0
                inv_ts = (1.0 / f_temp[si].float().clamp_min(0.1))[:, None]
                lp_a = torch.log_softmax((lg_s.float() * inv_ts).masked_fill(~leg_s, NEG), -1)
                p_a = lp_a.exp().masked_fill(~leg_s, 0.0)
                nf_s = ((~f_frc[si]) & (~f_is_exit[si])).float()
                kl_iter = float(((p_a * (lp_a - f_lp[si].float())).masked_fill(~leg_s, 0.0).sum(-1) * nf_s).sum() / nf_s.sum().clamp_min(1.0))
                p_t1_s = torch.softmax(lg_s.float().masked_fill(~leg_s, NEG), -1)
                nf_m_s = (~f_frc[si]) & (leg_s.sum(-1) > 1)
                p99_frac = float(((p_t1_s.max(-1).values > 0.99) & nf_m_s).float().sum() / nf_m_s.float().sum().clamp_min(1.0))

            gs_note = ""
            if args.log_grad_split_every > 0 and it % args.log_grad_split_every == 0 and not warm:
                ns_g = min(512, used)
                gp_n, gv_n, ga_n = measure_trunk_grad_split(
                    model, f_ids[:ns_g], f_fl[:ns_g], f_leg[:ns_g], f_act[:ns_g], f_adv[:ns_g], f_tgt_v[:ns_g], f_opp[:ns_g], amp,
                )
                gs_note = f" | g_trunk(p={gp_n:.2f},v={gv_n:.2f},a={ga_n:.2f})"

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

            def _lbl(ent_dict):
                if ent_dict is None:
                    return "-"
                nm = ent_dict["name"] if ent_dict.get("external") else f"s{ent_dict['iter']}"
                return f"{nm}:{100 * ent_dict['wr']:.0f}%/{ent_dict['games']}g"

            league_note = f" | lg(n={len(pool)} U={_lbl(u_used)} P={_lbl(p_used)})" if pool is not None else ""
            q_note = f" qce {sums['qce'] / steps:.4f}(r={q_corr:+.2f},sp={q_sp_mean:.3f})" if cfg.sarsa_q_head else ""
            exp3_note = f" | exp3(Neff={team_exp3.effective_n():,.0f},g={team_exp3.gamma:.2f})" if team_exp3 is not None else ""
            ht_note = f", qsp {n_train:,}/{n_dec:,}" if (args.q_spread_keep > 0.0 and cfg.sarsa_q_head) else (f", ht {n_train:,}/{n_dec:,}" if args.ht_top_frac > 0 else "")
            wait_note = f" wait {t_wait:.1f}s" if args.async_collect else ""
            cd_tag = "[CD]" if in_cooldown else ""
            mult_note = f"x{lr_mult_used:.2f}" if abs(state["lr_mult"] - lr_mult_used) < 1e-6 else f"x{lr_mult_used:.2f}->{state['lr_mult']:.2f}"
            gpu_note = gpu.report([(t0, t0 + t_wait, "act"), (t1, t1 + t_tr, "tr")])
            mmd_note = f" mmd {sums['ref_kl'] / steps:.4f}" if args.mmd_kl > 0 else ""
            cs_note = f"+{c_steps_done}c" if c_steps_done > 0 else ""
            res_note = f" res={collector.resigned_total}" if args.resign_thresh > 0.0 else ""
            log(out, f"iter {it}{cd_tag} dec {n_dec:,} (kept {int(f_keep.sum()):,}{ht_note}, ex {ex_dec_cnt:,}/sr {cf_cnt:,}, mc_post {mc_post_cnt:,}, x{adv_scale:.3f}) "
                     f"games {games_it:,} ({gps:,.0f} g/s, {dps:,.0f} dec/s{res_note}) | "
                     f"vce {sums['vce'] / steps:.4f}{q_note} mc {sums['mc'] / steps:.4f}({100*mc_exact_frac:.0f}%ex,sd={sums['mc_std'] / steps:.3f}) "
                     f"cons {sums['cons'] / steps:.4f}({100*cons_cov:.0f}%) cf {sums['cf'] / steps:.4f} expi {sums['expi'] / steps:.4f} | "
                     f"H {sums['ent'] / steps:.3f} Hn {sums['hnorm'] / steps:.3f} p99 {100*p99_frac:.1f}% LH {sums['entl'] / steps:.4f} "
                     f"clip {sums['clip'] / steps:.3f} KL {kl_step:.4f}/{kl_iter:.4f}{mmd_note} | "
                     f"opp {sums['opp'] / steps:.4f} kt {sums['kt'] / steps:.4f} bel {sums['bel'] / steps:.4f} | "
                     f"lr {lr:.2e}({mult_note}) steps {steps}{cs_note}{'!' if early_stopped else ''} | "
                     f"act {t_act:.1f}s{wait_note} ema {t_ema:.1f}s tr {t_tr:.1f}s mem {mem:.1f}GiB{gpu_note}{gs_note}{league_note}{exp3_note}")

            save_now = (args.save_every > 0 and it % args.save_every == 0)
            if in_cooldown and args.cooldown_save_every > 0 and ((it - args.cooldown_from + 1) % args.cooldown_save_every == 0 or it == cd_end_it):
                save_now = True
            if save_now:
                save_latest()
                torch.save({"cfg": asdict(cfg), "model": ema.state_dict()}, out / f"ema_{it}.pt")
            if will_eval:
                if pending_fut is not None:
                    pending_fut.result()
                    pending_fut = None
                run_eval(it)
            if args.stop_after_cooldown and cd_end_it > 0 and it >= cd_end_it:
                log(out, f"cooldown completed at iter {it}; stopping cleanly (ready for swa_ckpts.py)")
                break
            # After first session iter finishes compile warmup, launch next iter asynchronously right away!
            if args.async_collect and session_iters == 1 and (not will_eval) and (not will_stop) and pending_fut is None:
                pending_fut = _launch_collect(next_slot)
                next_slot = (next_slot + 1) % collector.n_bufs
    except KeyboardInterrupt:
        log(out, f"stopped at iter {state['iteration']}: saving latest.pt")
    finally:
        if pending_fut is not None:
            try:
                pending_fut.result()
            except Exception:
                pass
            pending_fut = None
        if async_exec is not None:
            async_exec.shutdown(wait=True)
        save_latest()
        collector.close()


if __name__ == "__main__":
    main()
