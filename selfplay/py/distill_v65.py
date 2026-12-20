"""Born-Again stateless online DAgger distillation into v6.5 LoxiasModel (~8.74M).

Upgrades over distill_v6.py:
  1. 3-way equal team mixture (33.3% superpool / 33.3% hl_05_26 / 33.3% strong_teams2) in both training & eval.
  2. Closed-info belief feedback (`belin`: belief_input=True, belief_layer=3) with intermediate + final belief
     supervision and optional training-only teacher-forcing schedule (--belief-mix-start -> 0.0; strictly 0 at eval/acting).
  3. Policy logit softcap (softcap=30.0) before legal masking for long-horizon Muon/WSD stability.
  4. Optional mid/endgame scenario reservoir (--scenario-frac 0.10) during distillation for richer endgame coverage.

Saves resumable latest.pt and best.pt (directly loadable by train_v65.py --init and evaluate.py sp:PATH),
and stops early once EMA reaches --stop-score vs teacher for --stop-confirm consecutive evals.

Usage:
    python selfplay/py/distill_v65.py OUT_DIR --teacher PATH [options]
"""
from __future__ import annotations

import argparse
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
from loxias_model import (  # noqa: E402
    LoxiasConfig,
    LoxiasModel,
    belief_loss_from_logits,
    belief_targets,
    hl_gauss_targets,
    opp_action_slot_targets,
)
from model import count_parameters, katago_step_loss, katago_targets, trim_events  # noqa: E402
from muon import MuonAdamW, set_optimizer_lr, split_muon_param_groups  # noqa: E402
from train_selfplay import NEG, _Stepper, available_cpus, log, make_envs, oppact_classes  # noqa: E402


def parse_team_mix(teams_a: str, teams_b: str, teams_c: str, shares_str: str) -> tuple[tuple[str, ...], tuple[float, ...]]:
    dirs = tuple(t for t in (teams_a, teams_b, teams_c) if t and t.lower() != "none")
    if not dirs:
        raise ValueError("at least one team directory is required")
    raw_w = [float(x) for x in shares_str.split(",") if x.strip()] if shares_str else []
    if len(raw_w) < len(dirs):
        raw_w += [1.0] * (len(dirs) - len(raw_w))
    raw_w = raw_w[:len(dirs)]
    tot = sum(w for w in raw_w if w > 0)
    if tot <= 0:
        raw_w = [1.0 / len(dirs)] * len(dirs)
    else:
        raw_w = [w / tot for w in raw_w]
    return dirs, tuple(raw_w)


class _PVTeacherAdapter(torch.nn.Module):
    """Wraps a PolicyValueModel (`pv:weights_10000.pt`) to match SelfPlayModel's `.step(...)` distillation API."""

    def __init__(self, pv_player: evalmod.PolicyValuePlayer):
        super().__init__()
        self.pv_player = pv_player
        self.model = pv_player.model
        self.cfg = pv_player.model.cfg

    def step(self, ids, floats, ev, nev, legal, h_prev):
        ids_d = {k: v.long() for k, v in evalmod._split(ids, evalmod._ID_LAYOUT).items()}
        fl_d = evalmod._split(floats[:, :175].float(), evalmod._FLOAT_LAYOUT)
        tokens = self.model.observation_tokens(ids_d, fl_d)
        logits, val, h_new = self.model.step(tokens[:, 0], h_prev)
        logits = logits.float().masked_fill(legal == 0, float("-inf"))
        p_win = (0.5 * (val.float().clamp(-1.0, 1.0) + 1.0)).clamp(1e-5, 1.0 - 1e-5)
        tv = torch.stack([p_win.log(), (1.0 - p_win).log(), torch.full_like(p_win, -30.0)], dim=-1)
        return logits, tv, h_new


def _load_distill_teacher(spec: str, device: torch.device):
    """Load `sp:PATH`, `pv:PATH`, or bare checkpoint path (auto-detecting PolicyValueModel vs SelfPlay/Loxias)."""
    if spec.startswith("pv:"):
        pv_pl = evalmod.PolicyValuePlayer(spec[3:], device)
        t_mod = _PVTeacherAdapter(pv_pl).to(device).eval().requires_grad_(False)
        return t_mod, pv_pl
    path = spec[3:] if spec.startswith("sp:") else spec
    try:
        t_mod = evalmod.load_selfplay(path, device).eval().requires_grad_(False)
        return t_mod, evalmod.SelfPlayPlayer(t_mod)
    except ValueError:
        pv_pl = evalmod.PolicyValuePlayer(path, device)
        t_mod = _PVTeacherAdapter(pv_pl).to(device).eval().requires_grad_(False)
        return t_mod, pv_pl


def _distill_teacher_loxias(teacher, ids, floats, legal, amp: bool):
    with torch.autocast(ids.device.type, dtype=torch.bfloat16, enabled=amp):
        return teacher(ids, floats.bfloat16() if amp else floats, legal)


def _distill_student_pol(student, ids, floats, legal, amp: bool):
    with torch.autocast(ids.device.type, dtype=torch.bfloat16, enabled=amp):
        return student(ids, floats.bfloat16() if amp else floats, legal, policy_only=True)[0]


class StatelessDistillCollectorV65:
    """Overlapped libpkrl game collector for v6.5/v12 distillation (compiled teacher & 50%-slice policy-only DAgger)."""

    def __init__(self, envs, device: torch.device, teacher, turns: int, collect_priv: bool = True,
                 teacher_fn=None, student_pol_fn=None):
        self.envs = list(envs)
        self.device = device
        self.turns = turns
        self.collect_priv = collect_priv
        self.teacher_is_loxias = getattr(teacher.cfg, "arch", "") == "loxias"
        self.teacher_fn = teacher_fn or _distill_teacher_loxias
        self.student_pol_fn = student_pol_fn or _distill_student_pol
        self.n_moves, self.n_species = teacher.cfg.n_moves, teacher.cfg.n_species
        e0 = self.envs[0]
        self.rows = [(sum(e.rows for e in self.envs[:i]), sum(e.rows for e in self.envs[:i + 1])) for i in range(len(self.envs))]
        self.gm = [(r0 // 2, r1 // 2) for r0, r1 in self.rows]
        R, G = self.rows[-1][1], self.rows[-1][1] // 2
        self.R, self.G = R, G
        self.obs = [e.reset() for e in self.envs]
        self.h_t = None if self.teacher_is_loxias else torch.zeros(R, teacher.cfg.d, device=device)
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
            "oppact": torch.zeros(T, R, dtype=torch.int16, device=device),
            "t_logp": torch.zeros(T, R, e0.SLOTS, dtype=torch.float32, device=device),
            "t_probs": torch.zeros(T, R, 3, dtype=torch.float16, device=device),
        }
        if collect_priv:
            self.buf["priv_ids"] = torch.zeros(T, R, e0.PRIV_IDS, dtype=torch.int16, device=device)
            self.buf["priv_floats"] = torch.zeros(T, R, e0.PRIV_FLOATS, dtype=torch.float16, device=device)
        self._ended = torch.zeros(T, G, dtype=torch.bool)
        self._outcome = torch.zeros(T, G, dtype=torch.int8)

    def close(self) -> None:
        for e in self.envs:
            e.close()

    @torch.no_grad()
    def run(self, teacher, student: LoxiasModel, amp: bool, gen: torch.Generator,
            dagger_prob: float = 0.0, temperature: float = 1.0, target_temp: float = 1.0) -> dict:
        teacher.eval()
        student.eval()
        b = self.buf
        # Static per-lane DAgger prefix count so student_pol_fn runs on ONLY the DAgger rows with static shape (zero recompiles!)
        n_stu_lane = [
            2 * max(1, min((r1 - r0) // 2, round(((r1 - r0) // 2) * dagger_prob))) if dagger_prob > 0.0 else 0
            for (r0, r1) in self.rows
        ]
        pending = [None] * len(self.envs)
        for t in range(self.turns):
            for i, env in enumerate(self.envs):
                (r0, r1), (g0, g1) = self.rows[i], self.gm[i]
                if pending[i] is not None:
                    pending[i].wait()
                    pending[i] = None
                    self._ended[t - 1, g0:g1] = self.obs[i]["ended"].bool()
                    self._outcome[t - 1, g0:g1] = self.obs[i]["outcome"]
                raw = self.obs[i]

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
                if self.teacher_is_loxias:
                    tl, tv = self.teacher_fn(teacher, ids, floats, legal, amp)
                else:
                    with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=amp):
                        ev, nev = trim_events(_to(raw["events"]), _to(raw["n_events"]))
                        ht_prev = torch.where(first[:, None], torch.zeros_like(self.h_t[r0:r1]), self.h_t[r0:r1])
                        tl, tv, ht_new = teacher.step(ids, floats, ev, nev, legal, ht_prev)
                        self.h_t[r0:r1] = torch.where(valid[:, None], ht_new.float(), ht_prev)
                tl, tv = tl.float(), tv.float()
                legal_m = legal.bool()
                bad_t = torch.isnan(tl).any(-1) | ~torch.isfinite(tl).any(-1) | ~torch.isfinite(tv).all(-1)
                tl = torch.where(bad_t[:, None], torch.where(legal_m, 0.0, float("-inf")), tl)
                tv = torch.where(bad_t[:, None], torch.zeros_like(tv), tv)
                t_lg_tgt = (tl / target_temp) if (target_temp != 1.0 and target_temp > 0.0) else tl
                t_logp = torch.log_softmax(t_lg_tgt, -1)
                t_probs = torch.softmax(tv, -1)
                tl_act = (tl / temperature) if (temperature != 1.0 and temperature > 0.0) else tl
                ns = n_stu_lane[i]
                if ns > 0:
                    # Run compiled policy_only student forward ONLY on the ns DAgger rows (2x fewer flops + compiled!)
                    sl_sub = self.student_pol_fn(student, ids[:ns], floats[:ns], legal[:ns], amp).float()
                    act_logits = torch.cat([sl_sub, tl_act[ns:]], dim=0) if ns < tl_act.shape[0] else sl_sub
                else:
                    act_logits = tl_act
                bad_a = torch.isnan(act_logits).any(-1) | ~torch.isfinite(act_logits).any(-1)
                act_logits = torch.where(bad_a[:, None], torch.where(legal_m, 0.0, float("-inf")), act_logits)
                action = torch.multinomial(torch.softmax(act_logits, -1), 1, generator=gen).squeeze(-1)
                act_host = action.to(torch.uint8).cpu()
                b["oppact"][t, r0:r1] = oppact_classes(ids, valid, action, self.n_moves, self.n_species).to(torch.int16)
                b["ids"][t, r0:r1] = ids
                b["floats"][t, r0:r1] = floats.half()
                b["legal"][t, r0:r1] = legal_u8
                b["valid"][t, r0:r1] = valid
                b["forced"][t, r0:r1] = forced
                b["first"][t, r0:r1] = first
                b["t_logp"][t, r0:r1] = t_logp.clamp_min(NEG)
                b["t_probs"][t, r0:r1] = t_probs.half()
                if self.collect_priv:
                    b["priv_ids"][t, r0:r1] = _to(raw["priv_ids"])
                    b["priv_floats"][t, r0:r1] = _to(raw["priv_floats"]).half()
                pending[i] = _Stepper(env, act_host)
        for i in range(len(self.envs)):
            g0, g1 = self.gm[i]
            pending[i].wait()
            self._ended[self.turns - 1, g0:g1] = self.obs[i]["ended"].bool()
            self._outcome[self.turns - 1, g0:g1] = self.obs[i]["outcome"]
        b["ended"].copy_(self._ended)
        b["outcome"].copy_(self._outcome)
        return b


def flat_distill_step_v65(
    student: LoxiasModel, ids, floats, legal_u8, forced, t_logp, t_probs, oppact,
    priv_ids, priv_floats,
    kt_own, kt_own_m, kt_opp, kt_opp_m, kt_margin, kt_ok,
    belief_mix: torch.Tensor,
    amp: bool, value_weight: float, oppact_weight: float, katago_weight: float, belief_weight: float,
):
    """Single compiled forward + loss over a flat batch of B valid decisions with v6.5/v10/v11/v12 support."""
    use_opp = oppact_weight > 0 and hasattr(student, "oppact")
    use_kt = katago_weight > 0 and hasattr(student, "katago_own")
    use_bel = belief_weight > 0 and hasattr(student, "belief_species")
    use_belin = student.cfg.belief_input
    use_v12 = bool(
        student.cfg.hl_gauss_bins > 1 or student.cfg.side_pool or student.cfg.opp_pol_head
        or student.cfg.val_layer > 0 or student.cfg.switch_tokens or student.cfg.joint_q_head
    )
    need_feat = use_opp or use_kt or use_bel
    bel_sp = bel_mv = bel_slot = None
    if use_bel or use_belin:
        bel_sp, bel_mv, bel_slot = belief_targets(ids, priv_ids, priv_floats, student.cfg.n_species, student.cfg.n_moves)
    hl_logits = opp_pol_logits = None
    with torch.autocast(ids.device.type, dtype=torch.bfloat16, enabled=amp):
        if use_v12:
            v12o = student.forward_v12(
                ids, floats.float(), legal_u8,
                belief_true=(bel_sp, bel_mv) if use_belin else None,
                belief_mix=belief_mix,
            )
            logits = v12o["logits"].float()
            value = v12o["value"].float()
            hl_logits = v12o["hl_logits"]
            opp_pol_logits = v12o["opp_pol"]
            x_feat = v12o["x_val"].float()
            mid_belief = v12o["mid_belief"]
        else:
            if use_belin:
                out = student(
                    ids, floats.float(), legal_u8,
                    features=need_feat, return_belief=True,
                    belief_true=(bel_sp, bel_mv), belief_mix=belief_mix,
                )
            else:
                out = student(ids, floats.float(), legal_u8, features=need_feat)
            logits, value = out[0].float(), out[1].float()
            x_feat = out[2].float() if need_feat else None
            mid_belief = out[3] if (need_feat and use_belin) else None
    legal = legal_u8 > 0
    sel = (~forced).float()
    s_logp = torch.log_softmax(logits.masked_fill(~legal, NEG), -1)
    tp = t_logp.exp().masked_fill(~legal, 0.0)
    kl = (tp * (t_logp - s_logp)).masked_fill(~legal, 0.0).sum(-1)
    pol_loss = (kl * sel).sum() / sel.sum().clamp_min(1.0)
    wdl_ce = -(t_probs.float() * torch.log_softmax(value, -1)).sum(-1).mean()
    if hl_logits is not None:
        t_ev = (t_probs.float()[:, 0] + 0.5 * t_probs.float()[:, 2]).clamp(0.0, 1.0)
        hl_tgt = hl_gauss_targets(t_ev, hl_logits.shape[-1])
        hl_ce = -(hl_tgt * torch.log_softmax(hl_logits.float(), -1)).sum(-1).mean()
        val_loss = hl_ce + 0.25 * wdl_ce
    else:
        val_loss = wdl_ce
    loss = pol_loss + value_weight * val_loss
    opp_loss = torch.zeros((), device=ids.device)
    kt_loss = torch.zeros((), device=ids.device)
    bel_loss = torch.zeros((), device=ids.device)
    if opp_pol_logits is not None and oppact_weight > 0:
        oslot = opp_action_slot_targets(ids, floats.float(), oppact, student.cfg.n_moves)
        ook = (oslot >= 0)
        oce = F.cross_entropy(opp_pol_logits.float(), oslot.clamp_min(0), reduction="none")
        opp_pol_loss = (oce * ook.float()).sum() / ook.float().sum().clamp_min(1.0)
        loss = loss + oppact_weight * opp_pol_loss
    if need_feat and x_feat is not None:
        if use_opp:
            none_cls = student.cfg.n_oppact - 1
            lab = oppact.long()
            ok = lab < none_cls
            ce = F.cross_entropy(student.oppact(x_feat[:, 0]).float(), lab, reduction="none")
            opp_loss = (ce * ok.float()).sum() / ok.float().sum().clamp_min(1.0)
            loss = loss + oppact_weight * opp_loss
        if use_kt:
            ks, kn = katago_step_loss(student, x_feat, {
                "kt_own": kt_own, "kt_own_m": kt_own_m,
                "kt_opp": kt_opp, "kt_opp_m": kt_opp_m,
                "kt_margin": kt_margin, "kt_ok": kt_ok,
            })
            kt_loss = ks / kn.clamp_min(1.0)
            loss = loss + katago_weight * kt_loss
        if use_bel:
            ls = student.belief_species(x_feat[:, student.VAL_IDX]).float()
            lm = student.belief_moves(x_feat[:, student.OPP_SLICE]).float()
            fin_bel = belief_loss_from_logits(ls, lm, bel_sp, bel_mv, bel_slot)
            if mid_belief is not None:
                mid_bel = belief_loss_from_logits(mid_belief[0], mid_belief[1], bel_sp, bel_mv, bel_slot)
                bel_loss = 0.5 * mid_bel + 0.5 * fin_bel
            else:
                bel_loss = fin_bel
            loss = loss + belief_weight * bel_loss
    return loss, pol_loss.detach(), val_loss.detach(), opp_loss.detach(), kt_loss.detach(), bel_loss.detach()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    root = Path(__file__).resolve().parents[2]
    ap.add_argument("--teacher", required=True, help="teacher checkpoint (v6/v5 LoxiasModel or recurrent SelfPlayModel)")
    ap.add_argument("--init-student", default="", help="optional warm-start LoxiasModel checkpoint")
    ap.add_argument("--tables", default=str(root / "selfplay" / "data" / "tables"))
    ap.add_argument("--teams-a", default=str(root / "selfplay" / "teams" / "superpool" / "gen1ou"))
    ap.add_argument("--teams-b", default=str(root / "selfplay" / "data" / "teams" / "hl_05_26" / "gen1ou"))
    ap.add_argument("--teams-c", default=str(root / "selfplay" / "teams" / "strong_teams2" / "gen1ou"))
    ap.add_argument("--shares", default="1,1,1", help="team pool sampling weights (default equal 1,1,1 -> 33.3%% each)")
    ap.add_argument("--scenario-frac", type=float, default=0.10, help="mid/endgame scenario spawn fraction during distillation")
    ap.add_argument("--games", type=int, default=4096)
    ap.add_argument("--turns", type=int, default=32)
    ap.add_argument("--batch-size", type=int, default=4096, help="flat decisions per gradient step")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--lanes", type=int, default=2)
    ap.add_argument("--iterations", type=int, default=400)
    # Default ~8.74M v6.5 LoxiasModel (last_token + QK-Norm + belin + softcap)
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
    ap.add_argument("--swiglu", action="store_true", help="v10: Pre-RMSNorm + bias-free SwiGLU blocks")
    ap.add_argument("--equivariant-roles", action="store_true", help="v10: exact S_4 x S_5 x S_5 slot equivariance")
    ap.add_argument("--gen1-features", action="store_true", help="v10: zero-ABI Gen 1 PP=0 / 0-PP damage / OHKO / 50pct / Counter features")
    ap.add_argument("--qk-policy", action="store_true", help="v10: matchup-query Q.K policy head")
    ap.add_argument("--sarsa-q", action="store_true", help="v10: attach Expected SARSA Q(s,a) head")
    ap.add_argument("--gen1-priors", action="store_true", help="v11: true opp_act_mask fix + static Gen 1 move/stat/speed/crit + RBY OU set-guess priors + dueling Q")
    ap.add_argument("--manual-attn", action="store_true", help="v12: explicit Q@K^T manual attention (faster than SDPA on small L=19..24 sequences)")
    ap.add_argument("--v12-features", action="store_true", help="v12: ABI v12 features + log-stats + switch-in 1v1 races + 2-hit safety + Gen 1 mechanics")
    ap.add_argument("--side-pool", action="store_true", help="v12: multi-granularity 5*d value / 6*d policy side pooling")
    ap.add_argument("--val-layer", type=int, default=0, help="v12: tap value/MC/aux after layer val_layer; remaining blocks dedicated to policy/Q")
    ap.add_argument("--switch-tokens", action="store_true", help="v12: 5 dedicated S_5-equivariant switch action tokens")
    ap.add_argument("--opp-pol-head", action="store_true", help="v12: single-pass 10-slot equivariant opponent policy head")
    ap.add_argument("--hl-gauss-bins", type=int, default=0, help="v12: HL-Gauss distributional value head bins (e.g. 51; 0=standard 3-way WDL)")
    ap.add_argument("--joint-q-head", action="store_true", help="v12: pairwise rank-32 dueling bilinear Q(s, i, j) matrix head")
    ap.add_argument("--v12-aux-heads", action="store_true", help="v12: training-only PP/turn-outcome/volatility/privileged-critic heads")
    ap.add_argument("--aux-trunk-scale", type=float, default=0.35, help="v12: gradient scale from aux heads into trunk")
    ap.add_argument("--belief-mix-start", type=float, default=0.30, help="initial teacher-forcing blend for belin (anneals to end)")
    ap.add_argument("--belief-mix-end", type=float, default=0.0)
    ap.add_argument("--belief-mix-iters", type=int, default=100)
    ap.add_argument("--optimizer", choices=("muon", "adamw"), default="muon")
    ap.add_argument("--muon-lr-ratio", type=float, default=1.5)
    ap.add_argument("--muon-momentum", type=float, default=0.95)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr-min", type=float, default=3e-5)
    ap.add_argument("--warmup-iters", type=int, default=15)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--value-weight", type=float, default=1.0)
    ap.add_argument("--value-trunk-scale", type=float, default=0.5)
    ap.add_argument("--oppact-weight", type=float, default=0.10)
    ap.add_argument("--katago-weight", type=float, default=0.15)
    ap.add_argument("--belief-weight", type=float, default=0.08)
    ap.add_argument("--dagger-prob", type=float, default=0.5)
    ap.add_argument("--dagger-start", type=int, default=15)
    ap.add_argument("--teacher-temp", type=float, default=1.0)
    ap.add_argument("--target-temp", type=float, default=1.0,
                    help="soften teacher policy target logits by 1/target_temp (e.g. 2.25 lifts soup_second_half H from 0.25 to ~0.46)")
    ap.add_argument("--eval-temp", type=float, default=1.0,
                    help="evaluation temperature vs teacher/opponents (use 0.0 when --target-temp > 1.0)")
    ap.add_argument("--ema", type=float, default=0.995)
    ap.add_argument("--compile", choices=("auto", "on", "off"), default="auto")
    ap.add_argument("--eval-opponent", action="append", default=[],
                    help="extra eval opponent(s) alongside teacher, e.g. base=sp:selfplay/models/soup_second_half.pt")
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--eval-games", type=int, default=2000)
    ap.add_argument("--eval-seed", type=int, default=12345)
    ap.add_argument("--stop-score", type=float, default=0.495)
    ap.add_argument("--stop-confirm", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-turns", type=int, default=1000)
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

    teacher, t_player = _load_distill_teacher(args.teacher, device)

    latest = out / "latest.pt"
    ck = torch.load(latest, map_location=device, weights_only=False) if latest.exists() else None
    if ck is not None:
        cfg = LoxiasConfig(**ck["cfg"])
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
    student = LoxiasModel(cfg).to(device)
    student.value_trunk_scale = args.value_trunk_scale
    student.aux_trunk_scale = args.aux_trunk_scale
    if ck is None and args.init_student:
        ick = torch.load(args.init_student, map_location=device, weights_only=False)
        missing, unexpected = student.load_state_dict(ick.get("ema") or ick["model"], strict=False)
        log(out, f"warm-started v6.5 LoxiasModel from {args.init_student} (new keys: {len(missing)}, ignored: {len(unexpected)})")
    ema = LoxiasModel(cfg).to(device)
    ema.load_state_dict(student.state_dict())
    ema.eval().requires_grad_(False)
    if args.optimizer == "muon":
        opt = MuonAdamW(split_muon_param_groups(
            student, lr=args.lr, weight_decay=args.weight_decay,
            muon_lr_ratio=args.muon_lr_ratio, muon_momentum=args.muon_momentum,
        ))
    else:
        opt = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    state = {"iteration": 0, "seen": 0, "best_score": -1.0, "gate_hits": 0}
    if ck is not None:
        student.load_state_dict(ck["model"], strict=False)
        ema.load_state_dict(ck["ema"], strict=False)
        try:
            opt.load_state_dict(ck["opt"])
        except Exception as e:  # noqa: BLE001
            log(out, f"starting fresh optimizer state on resume ({type(e).__name__}: {str(e)[:120]})")
        state = ck["state"]
        log(out, f"resumed distill_v65 at iter {state['iteration']} ({state['seen']:,} decisions)")

    use_compile = args.compile == "on" or (args.compile == "auto" and device.type == "cuda")
    step_fn = flat_distill_step_v65
    teacher_act_fn = _distill_teacher_loxias
    student_pol_fn = _distill_student_pol
    if use_compile:
        try:
            step_fn = torch.compile(flat_distill_step_v65, dynamic=False)
            teacher_act_fn = torch.compile(_distill_teacher_loxias, dynamic=False)
            student_pol_fn = torch.compile(_distill_student_pol, dynamic=False)
        except Exception as e:  # noqa: BLE001
            log(out, f"torch.compile unavailable ({type(e).__name__}): eager")

    envs = make_envs(
        args.games, threads, args.seed, args.tables, team_dirs,
        lanes=args.lanes, shares=team_shares, max_turns=args.max_turns,
        scenario_frac=args.scenario_frac,
    )
    pool_sz = envs[0].pool_sizes_multi()
    col = StatelessDistillCollectorV65(
        envs, device, teacher, args.turns,
        collect_priv=(cfg.belief_heads or cfg.belief_input),
        teacher_fn=teacher_act_fn, student_pol_fn=student_pol_fn,
    )
    gen = torch.Generator(device=device).manual_seed(args.seed + 17)
    s_params, e_params = list(student.parameters()), list(ema.parameters())

    extra_opps = []
    for spec in args.eval_opponent:
        if not spec or spec == "none":
            continue
        name, _, player_spec = spec.partition("=")
        if not player_spec:
            name, player_spec = os.path.basename(spec.split(":", 1)[-1]), spec
        extra_opps.append((name, evalmod.make_player(player_spec, device)))

    share_fmt = "/".join(f"{100 * s:.1f}%" for s in team_shares)
    log(out, f"distill_v65: LoxiasModel {count_parameters(student):,} params (d={cfg.d} L={cfg.layers} ff={cfg.ff} "
             f"emb={cfg.emb} last={cfg.last_token} qk_norm={cfg.qk_norm} belin={cfg.belief_input}@{cfg.belief_layer} "
             f"softcap={cfg.softcap:g} pair_bias={cfg.pair_bias} oppact={cfg.oppact_head} katago={cfg.katago_heads} "
             f"belief={cfg.belief_heads} swiglu={cfg.swiglu} eq={cfg.equivariant_roles} gen1={cfg.gen1_features} "
             f"priors={cfg.gen1_priors} qkp={cfg.qk_policy} qh={cfg.sarsa_q_head}) opt={args.optimizer} scen={args.scenario_frac:g} "
             f"teams={pool_sz} ({share_fmt}) <- teacher {args.teacher} ({count_parameters(teacher):,} params); "
             f"{args.games}x{args.turns} bs={args.batch_size} on {device}")

    def save_latest():
        torch.save({"cfg": asdict(cfg), "model": student.state_dict(), "ema": ema.state_dict(),
                    "opt": opt.state_dict(), "state": state, "args": vars(args)}, latest.with_suffix(".tmp"))
        os.replace(latest.with_suffix(".tmp"), latest)

    def save_best():
        p = out / "best.pt"
        torch.save({"cfg": asdict(cfg), "model": ema.state_dict()}, p.with_suffix(".tmp"))
        os.replace(p.with_suffix(".tmp"), p)

    def _stop(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _stop)
    gc_frozen = False
    session_iters = 0
    try:
        while state["iteration"] < args.iterations:
            it = state["iteration"] + 1
            session_iters += 1
            if (not gc_frozen) and session_iters > 1:
                gc.collect()
                gc.freeze()
                _t0, _t1, _ = gc.get_threshold()
                gc.set_threshold(_t0, _t1, 1 << 30)
                gc_frozen = True
            t0 = time.time()
            dag = args.dagger_prob if it >= args.dagger_start else 0.0
            b = col.run(teacher, student, amp, gen, dagger_prob=dag, temperature=args.teacher_temp, target_temp=args.target_temp)
            t_act = time.time() - t0

            kt = katago_targets(b["ids"], b["floats"], b["valid"], b["first"], b["ended"], b["outcome"]) if (args.katago_weight > 0 and cfg.katago_heads) else None
            v = b["valid"]
            n_dec = int(v.sum())
            if n_dec == 0:
                continue
            f_ids = b["ids"][v]
            f_fl = b["floats"][v]
            f_leg = b["legal"][v]
            f_frc = b["forced"][v]
            f_tlp = b["t_logp"][v]
            f_tpr = b["t_probs"][v]
            f_opp = b["oppact"][v]
            if cfg.belief_heads or cfg.belief_input:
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

            perm = torch.randperm(n_dec, device=device)
            bs = min(args.batch_size, n_dec)
            n_full = n_dec // bs

            prog = min(1.0, it / max(args.iterations, 1))
            lr = args.lr_min + 0.5 * (args.lr - args.lr_min) * (1.0 + math.cos(math.pi * prog))
            if args.warmup_iters > 0 and it <= args.warmup_iters:
                lr *= 0.1 + 0.9 * (it / args.warmup_iters)
            set_optimizer_lr(opt, lr)

            if args.belief_mix_iters > 0 and cfg.belief_input:
                bm_prog = min(1.0, max(0.0, (it - 1) / args.belief_mix_iters))
                bel_mix = args.belief_mix_start + (args.belief_mix_end - args.belief_mix_start) * bm_prog
            else:
                bel_mix = args.belief_mix_end if cfg.belief_input else 0.0
            t_bel_mix = torch.tensor(bel_mix, dtype=torch.float32, device=device)

            student.train()
            t1 = time.time()
            kl_sum = vce_sum = opp_sum = kt_sum = bel_sum = 0.0
            n_steps = 0
            logged_nan = False
            for s in range(n_full):
                ix = perm[s * bs:(s + 1) * bs]
                opt.zero_grad(set_to_none=True)
                loss, pk, vc, op, kl_k, bl = step_fn(
                    student, f_ids[ix], f_fl[ix], f_leg[ix], f_frc[ix], f_tlp[ix], f_tpr[ix], f_opp[ix],
                    f_pid[ix], f_pfl[ix],
                    f_ko[ix], f_kom[ix], f_kp[ix], f_kpm[ix], f_km[ix], f_kok[ix],
                    t_bel_mix,
                    amp, args.value_weight, args.oppact_weight, args.katago_weight, args.belief_weight,
                )
                loss.backward()
                gn = torch.nn.utils.clip_grad_norm_(student.parameters(), args.grad_clip)
                if bool(torch.isfinite(gn)) and bool(torch.isfinite(loss.detach())):
                    opt.step()
                    with torch.no_grad():
                        torch._foreach_lerp_(e_params, s_params, 1.0 - args.ema)
                    kl_sum += float(pk)
                    vce_sum += float(vc)
                    opp_sum += float(op)
                    kt_sum += float(kl_k)
                    bel_sum += float(bl)
                    n_steps += 1
                elif not logged_nan:
                    log(out, f"WARN iter {it} step {s}: skipped non-finite update (loss={float(loss.detach()):.4g} "
                             f"pk={float(pk):.4g} vc={float(vc):.4g} opp={float(op):.4g} kt={float(kl_k):.4g} bel={float(bl):.4g} "
                             f"gn={float(gn):.4g})")
                    logged_nan = True
            t_tr = time.time() - t1
            state["iteration"] = it
            state["seen"] += n_dec
            games_it = int(b["ended"].sum())
            dps = n_dec / max(t_act + t_tr, 1e-6)
            nf_m = (~f_frc) & (f_leg.sum(-1) > 1)
            t_ent = float((-(f_tlp.exp() * f_tlp).masked_fill(f_leg == 0, 0.0).sum(-1))[nf_m].mean().item()) if bool(nf_m.any()) else 0.0
            log(out, f"iter {it}/{args.iterations} seen {state['seen']:,} games {games_it:,} | "
                     f"pol_kl {kl_sum / max(n_steps, 1):.4f} val_ce {vce_sum / max(n_steps, 1):.4f} "
                     f"opp {opp_sum / max(n_steps, 1):.4f} kt {kt_sum / max(n_steps, 1):.4f} bel {bel_sum / max(n_steps, 1):.4f} tH {t_ent:.2f} | "
                     f"lr {lr:.2e} bmix {bel_mix:.2f} dagger {dag:.2f} steps {n_steps} | act {t_act:.1f}s train {t_tr:.1f}s ({dps:,.0f} dec/s)")
            if it % 10 == 0 or it == args.iterations:
                save_latest()
            if args.eval_every > 0 and (it % args.eval_every == 0 or it == args.iterations):
                ema.eval()
                cand = evalmod.SelfPlayPlayer(ema)
                r = evalmod.play(cand, t_player, games=args.eval_games, tables=args.tables,
                                 teams=team_dirs, shares=team_shares, threads=threads,
                                 seed=args.eval_seed, temperature=args.eval_temp, device=device, max_turns=args.max_turns)
                log(out, f"eval iter {it} T={args.eval_temp:g} vs teacher: {100 * r['score']:.1f}% ± {100 * r['se']:.1f} "
                         f"({r['wins']}-{r['losses']}-{r['ties']} of {r['games']}, {r['seconds']} s)")
                with open(out / "eval.jsonl", "a") as f:
                    f.write(json.dumps({"iteration": it, "seen": state["seen"], "opponent": "teacher", "temp": args.eval_temp, **r}) + "\n")
                for oname, oplayer in extra_opps:
                    re = evalmod.play(cand, oplayer, games=args.eval_games, tables=args.tables,
                                      teams=team_dirs, shares=team_shares, threads=threads,
                                      seed=args.eval_seed, temperature=args.eval_temp, device=device, max_turns=args.max_turns)
                    log(out, f"eval iter {it} T={args.eval_temp:g} vs {oname}: {100 * re['score']:.1f}% ± {100 * re['se']:.1f} "
                             f"({re['wins']}-{re['losses']}-{re['ties']} of {re['games']}, {re['seconds']} s)")
                    with open(out / "eval.jsonl", "a") as f:
                        f.write(json.dumps({"iteration": it, "seen": state["seen"], "opponent": oname, "temp": args.eval_temp, **re}) + "\n")
                if r["score"] >= state["best_score"]:
                    state["best_score"] = r["score"]
                    save_best()
                if args.stop_score > 0:
                    state["gate_hits"] = state.get("gate_hits", 0) + 1 if r["score"] >= args.stop_score else 0
                    if state["gate_hits"] >= args.stop_confirm:
                        save_best()
                        save_latest()
                        (out / "gate_passed.json").write_text(
                            json.dumps({"iteration": it, "score": r["score"], "threshold": args.stop_score}) + "\n"
                        )
                        log(out, f"stopping: matched teacher >= {args.stop_score:.3f} in {args.stop_confirm} consecutive evals")
                        break
    except KeyboardInterrupt:
        log(out, f"stopped at iter {state['iteration']}: saving latest.pt")
    finally:
        if state["iteration"] > 0:
            save_latest()
            if not (out / "best.pt").exists():
                save_best()
        col.close()


if __name__ == "__main__":
    main()
