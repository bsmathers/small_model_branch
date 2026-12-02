"""Online self-play distillation of a teacher SelfPlayModel into a fresh v4 SelfPlayModel (width/depth/emb/extra_features/
gated_memory/damage_matrix/new_value_head).

Generates trajectories on the fly with libpkrl (no offline dataset download needed), records exact teacher policy and
value distributions alongside the student's own recurrent states (supporting different teacher/student widths and DAgger
rollouts), and trains with policy KL + value cross-entropy (+ optional belief auxiliary head).

Saves resumable latest.pt and best.pt (directly loadable by train_selfplay.py --init and evaluate.py), and optionally
stops early once the student EMA matches the teacher (--stop-score, writing gate_passed.json).

Usage:
    python selfplay/py/distill_v4.py OUT_DIR --teacher PATH [options]
"""
from __future__ import annotations

import argparse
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
from model import Config, EVENT_CAP, SelfPlayModel, count_parameters, katago_step_loss, katago_targets, trim_events  # noqa: E402
from muon import MuonAdamW, set_optimizer_lr, split_muon_param_groups  # noqa: E402
from train_selfplay import NEG, available_cpus, log, make_chunks_gpu, make_envs  # noqa: E402


def belief_targets(ids: torch.Tensor, priv_ids: torch.Tensor, priv_floats: torch.Tensor, cfg: Config):
    """[B, L, ...] -> (bel_sp [B, L, n_species], bel_mv [B, L, 6, n_moves], bel_slot [B, L, 6])."""
    B, L = ids.shape[:2]
    pid = priv_ids.long().view(B, L, 6, 6)
    pf = priv_floats.float().view(B, L, 6, 3)
    team = pid[..., 0]
    hidden = (pf[..., 1] < 0.5) & (team > 0)
    sp = torch.zeros(B, L, cfg.n_species, device=ids.device).scatter_add_(-1, team.clamp(0, cfg.n_species - 1), hidden.float())
    sp[..., 0] = 0
    rev = ids[..., 36:42].long()
    match = (rev[..., :, None] == team[..., None, :]) & (rev[..., :, None] > 0)
    k = match.float().argmax(-1)
    moves = pid[..., 1:5].gather(2, k[..., None].expand(*k.shape, 4))
    mv = torch.zeros(B, L, 6, cfg.n_moves, device=ids.device).scatter_add_(
        -1, moves.clamp(0, cfg.n_moves - 1), torch.ones_like(moves, dtype=torch.float)
    )
    mv[..., 0] = 0
    return sp.clamp_max(1), mv.clamp_max(1), match.any(-1)


class DistillCollector:
    """Runs libpkrl games, recording teacher (logp, value probs) and student carried states h_s for chunked BPTT."""

    def __init__(self, envs, device: torch.device, d_teacher: int, d_student: int, turns: int, need_priv: bool = False):
        self.envs = list(envs)
        self.device = device
        self.turns = turns
        self.need_priv = need_priv
        e0 = self.envs[0]
        self.rows = [(sum(e.rows for e in self.envs[:i]), sum(e.rows for e in self.envs[:i + 1])) for i in range(len(self.envs))]
        self.gm = [(r0 // 2, r1 // 2) for r0, r1 in self.rows]
        R = self.rows[-1][1]
        G = R // 2
        self.R = R
        self.obs = [e.reset() for e in self.envs]
        self.h_t = torch.zeros(R, d_teacher, device=device)
        self.h_s = torch.zeros(R, d_student, device=device)
        T = turns
        self.buf = {
            "ids": torch.zeros(T, R, e0.IDS, dtype=torch.int16, device=device),
            "floats": torch.zeros(T, R, e0.FLOATS, dtype=torch.float16, device=device),
            "events": torch.zeros(T, R, min(EVENT_CAP, e0.MAX_EVENTS), e0.FIELDS, dtype=torch.uint8, device=device),
            "n_events": torch.zeros(T, R, dtype=torch.uint8, device=device),
            "legal": torch.zeros(T, R, e0.SLOTS, dtype=torch.uint8, device=device),
            "valid": torch.zeros(T, R, dtype=torch.bool, device=device),
            "forced": torch.zeros(T, R, dtype=torch.bool, device=device),
            "first": torch.zeros(T, R, dtype=torch.bool, device=device),
            "ended": torch.zeros(T, G, dtype=torch.bool, device=device),
            "outcome": torch.zeros(T, G, dtype=torch.int8, device=device),
            "h_s": torch.zeros(T, R, d_student, dtype=torch.float16, device=device),
            "t_logp": torch.zeros(T, R, e0.SLOTS, dtype=torch.float32, device=device),
            "t_probs": torch.zeros(T, R, 3, dtype=torch.float16, device=device),
        }
        self._ended = torch.zeros(T, G, dtype=torch.bool)
        self._outcome = torch.zeros(T, G, dtype=torch.int8)
        if need_priv:
            self.buf["priv_ids"] = torch.zeros(T, R, e0.PRIV_IDS, dtype=torch.int16, device=device)
            self.buf["priv_floats"] = torch.zeros(T, R, e0.PRIV_FLOATS, dtype=torch.float16, device=device)

    def close(self) -> None:
        for e in self.envs:
            e.close()

    @torch.no_grad()
    def run(self, teacher: SelfPlayModel, student: SelfPlayModel, amp: bool, gen: torch.Generator,
            dagger_prob: float = 0.0, temperature: float = 1.0) -> dict:
        teacher.eval()
        student.eval()
        b = self.buf
        # True multi-turn DAgger: assign whole games to student vs teacher rollouts for the entire iteration
        # so the student visits its own multi-turn state distribution while the teacher labels every decision.
        n_games_total = self.R // 2
        if dagger_prob > 0.0:
            stu_game = (torch.rand(n_games_total, generator=gen, device=self.device) < dagger_prob)
            stu_row = stu_game.repeat_interleave(2)
        else:
            stu_row = None
        for t in range(self.turns):
            for i, env in enumerate(self.envs):
                r0, r1 = self.rows[i]
                o = {k: (v.to(self.device, non_blocking=True) if self.device.type != "cpu" else v.clone())
                     for k, v in self.obs[i].items()}
                o["events"], o["n_events"] = trim_events(o["events"], o["n_events"])
                valid = o["valid"].bool()
                first = o["first"].bool() & valid
                legal = o["legal"].clone()
                legal[~valid, 0] = 1
                ht_prev = torch.where(first[:, None], torch.zeros_like(self.h_t[r0:r1]), self.h_t[r0:r1])
                hs_prev = torch.where(first[:, None], torch.zeros_like(self.h_s[r0:r1]), self.h_s[r0:r1])
                with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=amp):
                    tl, tv, ht_new = teacher.step(o["ids"], o["floats"].float(), o["events"], o["n_events"], legal, ht_prev)
                    sl, _, hs_new = student.step(o["ids"], o["floats"].float(), o["events"], o["n_events"], legal, hs_prev)
                tl, tv, ht_new = tl.float(), tv.float(), ht_new.float()
                sl, hs_new = sl.float(), hs_new.float()
                legal_m = legal.bool()
                bad_t = torch.isnan(tl).any(-1) | ~torch.isfinite(tl).any(-1) | ~torch.isfinite(tv).all(-1)
                tl = torch.where(bad_t[:, None], torch.where(legal_m, 0.0, float("-inf")), tl)
                tv = torch.where(bad_t[:, None], torch.zeros_like(tv), tv)
                t_logp = torch.log_softmax(tl, -1)
                t_probs = torch.softmax(tv, -1)
                act_logits = torch.where(stu_row[r0:r1, None], sl, tl) if stu_row is not None else tl
                bad_a = torch.isnan(act_logits).any(-1) | ~torch.isfinite(act_logits).any(-1)
                act_logits = torch.where(bad_a[:, None], torch.where(legal_m, 0.0, float("-inf")), act_logits)
                if temperature != 1.0 and temperature > 0:
                    act_logits = act_logits / temperature
                act_p = torch.softmax(act_logits, -1)
                action = torch.multinomial(act_p, 1, generator=gen).squeeze(-1)
                env.step(action.to(torch.uint8).cpu())
                g0, g1 = self.gm[i]
                self._ended[t, g0:g1] = self.obs[i]["ended"].bool()
                self._outcome[t, g0:g1] = self.obs[i]["outcome"]
                b["ids"][t, r0:r1] = o["ids"]
                b["floats"][t, r0:r1] = o["floats"].half()
                b["events"][t, r0:r1] = o["events"]
                b["n_events"][t, r0:r1] = o["n_events"]
                b["legal"][t, r0:r1] = o["legal"]
                b["valid"][t, r0:r1] = valid
                b["forced"][t, r0:r1] = o["forced"].bool()
                b["first"][t, r0:r1] = first
                b["h_s"][t, r0:r1] = hs_prev.half()
                b["t_logp"][t, r0:r1] = t_logp.clamp_min(NEG)
                b["t_probs"][t, r0:r1] = t_probs.half()
                if self.need_priv:
                    b["priv_ids"][t, r0:r1] = o["priv_ids"]
                    b["priv_floats"][t, r0:r1] = o["priv_floats"].half()
                self.h_t[r0:r1] = torch.where(valid[:, None], ht_new, ht_prev)
                self.h_s[r0:r1] = torch.where(valid[:, None], hs_new, hs_prev)
        b["ended"].copy_(self._ended)
        b["outcome"].copy_(self._outcome)
        return b


def distill_chunk_loss(student: SelfPlayModel, b: dict, idx: torch.Tensor, amp: bool,
                       value_weight: float = 1.0, belief_weight: float = 0.0,
                       katago_weight: float = 0.0, kt: dict | None = None):
    """One batch of chunks [B, L, 2] -> (loss, stats dict)."""
    B, L, _ = idx.shape
    t, r = idx[..., 0], idx[..., 1]
    real = t >= 0
    tt, rr = t.clamp_min(0), r.clamp_min(0)
    h = b["h_s"][tt[:, 0], rr[:, 0]].float()
    ids = b["ids"][tt, rr]
    floats = b["floats"][tt, rr]
    events = b["events"][tt, rr]
    n_events = b["n_events"][tt, rr]
    legal_u8 = b["legal"][tt, rr]
    first = b["first"][tt, rr] & real
    forced = b["forced"][tt, rr]
    t_logp = b["t_logp"][tt, rr].float()
    t_probs = b["t_probs"][tt, rr].float()
    use_bel = belief_weight > 0 and hasattr(student, "belief_species")
    use_kt = katago_weight > 0 and kt is not None and hasattr(student, "katago_own")
    need_feat = use_bel or use_kt
    if use_bel:
        bel_sp, bel_mv, bel_slot = belief_targets(ids, b["priv_ids"][tt, rr], b["priv_floats"][tt, rr], student.cfg)
    if use_kt:
        kt_b = {k: v[tt, rr] for k, v in kt.items()}
        kt_b["kt_ok"] = kt_b["kt_ok"] & real
    pol_sum = torch.zeros((), device=h.device)
    n_pol = torch.zeros((), device=h.device)
    val_sum = torch.zeros((), device=h.device)
    n_val = torch.zeros((), device=h.device)
    bel_sum = torch.zeros((), device=h.device)
    kt_sum = torch.zeros((), device=h.device)
    kt_n = torch.zeros((), device=h.device)
    for k in range(L):
        m = real[:, k]
        sel = m & ~forced[:, k]
        h = torch.where(first[:, k, None], torch.zeros_like(h), h)
        leg_k = legal_u8[:, k].clone()
        leg_k[~m, 0] = 1
        with torch.autocast(h.device.type, dtype=torch.bfloat16, enabled=amp):
            out = student.step(ids[:, k], floats[:, k].float(), events[:, k], n_events[:, k], leg_k, h, features=need_feat)
        logits, value, h_new = out[0], out[1], out[2]
        h = torch.where(m[:, None], h_new.float(), h)
        legal = legal_u8[:, k] > 0
        s_logp = torch.log_softmax(logits.float().masked_fill(~legal, NEG), -1)
        tp = t_logp[:, k].exp().masked_fill(~legal, 0.0)
        kl = (tp * (t_logp[:, k] - s_logp)).masked_fill(~legal, 0.0).sum(-1)
        pol_sum = pol_sum + (kl * sel.float()).sum()
        n_pol = n_pol + sel.float().sum()
        vce = -(t_probs[:, k] * torch.log_softmax(value.float(), -1)).sum(-1)
        val_sum = val_sum + (vce * m.float()).sum()
        n_val = n_val + m.float().sum()
        if need_feat:
            x = out[3].float()
            if use_bel:
                fm = m.float()
                ls = student.belief_species(x[:, 0]).float()
                lm = student.belief_moves(x[:, 8:14]).float()
                bs = F.binary_cross_entropy_with_logits(ls, bel_sp[:, k], reduction="none").mean(-1) * fm
                slot = bel_slot[:, k].float()
                bm = (F.binary_cross_entropy_with_logits(lm, bel_mv[:, k], reduction="none").mean(-1) * slot).sum(-1) / slot.sum(-1).clamp_min(1) * fm
                bel_sum = bel_sum + (bs + bm).sum()
            if use_kt:
                ks, kn = katago_step_loss(student, x, {key: val[:, k] for key, val in kt_b.items()})
                kt_sum = kt_sum + ks
                kt_n = kt_n + kn
    pol_loss = pol_sum / n_pol.clamp_min(1)
    val_loss = val_sum / n_val.clamp_min(1)
    loss = pol_loss + value_weight * val_loss
    stats = {"pol_kl": pol_loss.detach(), "val_ce": val_loss.detach()}
    if use_bel:
        bel_loss = bel_sum / n_val.clamp_min(1)
        loss = loss + belief_weight * bel_loss
        stats["belief"] = bel_loss.detach()
    if use_kt:
        kt_loss = kt_sum / kt_n.clamp_min(1)
        loss = loss + katago_weight * kt_loss
        stats["katago"] = kt_loss.detach()
    return loss, stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    root = Path(__file__).resolve().parents[2]
    ap.add_argument("--teacher", required=True, help="teacher SelfPlayModel checkpoint (e.g. soup_second_half.pt)")
    ap.add_argument("--init-student", default="", help="optional warm-start student checkpoint (strict=False; new heads init fresh)")
    ap.add_argument("--tables", default=str(root / "selfplay" / "data" / "tables"))
    ap.add_argument("--teams-a", default=str(root / "selfplay" / "teams" / "superpool" / "gen1ou"))
    ap.add_argument("--teams-b", default=str(root / "selfplay" / "data" / "teams" / "hl_05_26" / "gen1ou"))
    ap.add_argument("--share-a", type=float, default=0.85)
    ap.add_argument("--games", type=int, default=2048)
    ap.add_argument("--turns", type=int, default=32)
    ap.add_argument("--chunk", type=int, default=16)
    ap.add_argument("--batch-chunks", type=int, default=256)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--lanes", type=int, default=2)
    ap.add_argument("--iterations", type=int, default=300)
    ap.add_argument("--width", type=int, default=288)
    ap.add_argument("--layers", type=int, default=7)
    ap.add_argument("--ff", type=int, default=864)
    ap.add_argument("--emb", type=int, default=32)
    ap.add_argument("--value-layers", type=int, default=3)
    ap.add_argument("--no-damage-matrix", action="store_true")
    ap.add_argument("--no-extra-features", action="store_true")
    ap.add_argument("--no-gated-memory", action="store_true")
    ap.add_argument("--no-new-value-head", action="store_true")
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr-min", type=float, default=3e-5)
    ap.add_argument("--warmup-iters", type=int, default=15)
    ap.add_argument("--optimizer", choices=("muon", "adamw"), default="muon",
                    help="optimizer for distillation: muon (Muon+AdamW hybrid, default) or adamw")
    ap.add_argument("--muon-lr-ratio", type=float, default=1.5,
                    help="Muon LR multiplier relative to AdamW LR (with Moonlight RMS scaling)")
    ap.add_argument("--muon-momentum", type=float, default=0.95)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--value-weight", type=float, default=1.0)
    ap.add_argument("--value-trunk-scale", type=float, default=0.25,
                    help="share of value-loss gradient reaching the shared trunk during distillation (0.25 matches 1.3M/v1 recipe)")
    ap.add_argument("--belief-weight", type=float, default=0.1)
    ap.add_argument("--katago-weight", type=float, default=0.15,
                    help="KataGo end-of-game ownership & HP/alive margin auxiliary loss weight (0: off)")
    ap.add_argument("--dagger-prob", type=float, default=0.5, help="student-rollout probability after warmup")
    ap.add_argument("--dagger-start", type=int, default=30, help="iteration to begin DAgger student rollouts")
    ap.add_argument("--teacher-temp", type=float, default=1.0)
    ap.add_argument("--ema", type=float, default=0.995)
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--eval-games", type=int, default=1000)
    ap.add_argument("--eval-seed", type=int, default=12345)
    ap.add_argument("--stop-score", type=float, default=0.0, help="stop early once EMA scores >= this vs teacher (0: off)")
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

    teacher = evalmod.load_selfplay(args.teacher, device)
    teacher.eval().requires_grad_(False)

    latest = out / "latest.pt"
    ck = torch.load(latest, map_location=device, weights_only=False) if latest.exists() else None
    if ck is not None:
        cfg = Config(**ck["cfg"])
        if args.katago_weight > 0 and not cfg.katago_heads:
            cfg.katago_heads = True
    else:
        cfg = Config(
            d=args.width, layers=args.layers, ff=args.ff, emb=args.emb,
            damage_matrix=not args.no_damage_matrix,
            extra_features=not args.no_extra_features,
            gated_memory=not args.no_gated_memory,
            new_value_head=not args.no_new_value_head,
            value_layers=args.value_layers,
            belief_heads=args.belief_weight > 0,
            katago_heads=args.katago_weight > 0,
        )
    student = SelfPlayModel(cfg).to(device)
    student.reset_v4_inputs()
    student.value_trunk_scale = args.value_trunk_scale
    if ck is None and args.init_student:
        ick = torch.load(args.init_student, map_location=device, weights_only=False)
        src = ick.get("ema") or ick["model"]
        missing, unexpected = student.load_state_dict(src, strict=False)
        log(out, f"warm-started student from {args.init_student} (new keys: {len(missing)}, ignored: {len(unexpected)})")
    ema = SelfPlayModel(cfg).to(device)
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
        log(out, f"resumed distillation at iter {state['iteration']} ({state['seen']:,} decisions)")

    envs = make_envs(args.games, threads, args.seed, args.tables, (args.teams_a, args.teams_b),
                     lanes=args.lanes, share_a=args.share_a, max_turns=args.max_turns)
    col = DistillCollector(envs, device, teacher.cfg.d, student.cfg.d, args.turns, need_priv=args.belief_weight > 0)
    gen = torch.Generator(device=device).manual_seed(args.seed + 13)
    s_params, e_params = list(student.parameters()), list(ema.parameters())
    log(out, f"distill_v4: student {count_parameters(student):,} params (d={cfg.d} L={cfg.layers} emb={cfg.emb} "
             f"dmg={cfg.damage_matrix} extra={cfg.extra_features} gate={cfg.gated_memory} new_v={cfg.new_value_head} "
             f"bel={cfg.belief_heads} katago={cfg.katago_heads}) opt={args.optimizer} "
             f"<- teacher {args.teacher} ({count_parameters(teacher):,} params); {args.games}x{args.turns} on {device}")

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
    t_player = evalmod.SelfPlayPlayer(teacher)
    try:
        while state["iteration"] < args.iterations:
            it = state["iteration"] + 1
            t0 = time.time()
            dag = args.dagger_prob if it >= args.dagger_start else 0.0
            b = col.run(teacher, student, amp, gen, dagger_prob=dag, temperature=args.teacher_temp)
            t_act = time.time() - t0
            chunks = make_chunks_gpu(b["valid"], b["first"], args.chunk)
            chunks = chunks[torch.randperm(len(chunks), device=device)]
            kt = katago_targets(b["ids"], b["floats"], b["valid"], b["first"], b["ended"], b["outcome"]) if (args.katago_weight > 0 and hasattr(student, "katago_own")) else None
            prog = min(1.0, it / max(args.iterations, 1))
            lr = args.lr_min + 0.5 * (args.lr - args.lr_min) * (1.0 + math.cos(math.pi * prog))
            if args.warmup_iters > 0 and it <= args.warmup_iters:
                lr *= 0.1 + 0.9 * (it / args.warmup_iters)
            set_optimizer_lr(opt, lr)
            student.train()
            t1 = time.time()
            kl_sum = vce_sum = bel_sum = kt_sum = 0.0
            n_steps = 0
            for j in range(0, len(chunks), args.batch_chunks):
                idx = chunks[j:j + args.batch_chunks]
                opt.zero_grad(set_to_none=True)
                loss, st = distill_chunk_loss(student, b, idx, amp, value_weight=args.value_weight,
                                              belief_weight=args.belief_weight, katago_weight=args.katago_weight, kt=kt)
                loss.backward()
                gn = torch.nn.utils.clip_grad_norm_(student.parameters(), args.grad_clip)
                if bool(torch.isfinite(gn)) and bool(torch.isfinite(loss.detach())):
                    opt.step()
                    with torch.no_grad():
                        torch._foreach_lerp_(e_params, s_params, 1.0 - args.ema)
                    kl_sum += float(st["pol_kl"])
                    vce_sum += float(st["val_ce"])
                    bel_sum += float(st.get("belief", 0.0))
                    kt_sum += float(st.get("katago", 0.0))
                    n_steps += 1
            t_tr = time.time() - t1
            n_dec = int(b["valid"].sum())
            state["iteration"] = it
            state["seen"] += n_dec
            bel_note = f" belief {bel_sum / max(n_steps, 1):.4f}" if args.belief_weight > 0 else ""
            kt_note = f" katago {kt_sum / max(n_steps, 1):.4f}" if kt is not None else ""
            log(out, f"iter {it}/{args.iterations} seen {state['seen']:,} | pol_kl {kl_sum / max(n_steps, 1):.4f} "
                     f"val_ce {vce_sum / max(n_steps, 1):.4f}{bel_note}{kt_note} | lr {lr:.2e} dagger {dag:.2f} "
                     f"steps {n_steps} | act {t_act:.1f}s train {t_tr:.1f}s")
            if it % 10 == 0 or it == args.iterations:
                save_latest()
            if args.eval_every > 0 and (it % args.eval_every == 0 or it == args.iterations):
                ema.eval()
                r = evalmod.play(evalmod.SelfPlayPlayer(ema), t_player, games=args.eval_games, tables=args.tables,
                                 teams=(args.teams_a, args.teams_b), share_a=args.share_a, threads=threads,
                                 seed=args.eval_seed, temperature=1.0, device=device, max_turns=args.max_turns)
                log(out, f"eval iter {it} vs teacher: {100 * r['score']:.1f}% ± {100 * r['se']:.1f} "
                         f"({r['wins']}-{r['losses']}-{r['ties']} of {r['games']}, {r['seconds']} s)")
                with open(out / "eval.jsonl", "a") as f:
                    f.write(json.dumps({"iteration": it, "seen": state["seen"], **r}) + "\n")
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
