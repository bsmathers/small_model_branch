"""Fast stateless online DAgger distillation from any teacher (SelfPlayModel or LoxiasModel) into a LoxiasModel (~8.4M).

Because the student is stateless (no recurrence, no LogEncoder, no sequential BPTT loop), every valid decision is
flattened into a single contiguous GPU batch (e.g. batch_size=4096) and trained in one fused compiled forward+backward
pass with MuonAdamW, policy KL, value CE (with value_trunk_scale=0.25), Loxias opponent-action head, and KataGo
end-of-game ownership/margin heads.

Saves resumable latest.pt and best.pt (directly loadable by train_v5.py --init and evaluate.py sp:PATH), and stops
early once EMA matches the teacher (--stop-score, writing gate_passed.json).

Usage:
    python selfplay/py/distill_v5.py OUT_DIR --teacher PATH [options]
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
from loxias_model import LoxiasConfig, LoxiasModel  # noqa: E402
from model import count_parameters, katago_step_loss, katago_targets, trim_events  # noqa: E402
from muon import MuonAdamW, set_optimizer_lr, split_muon_param_groups  # noqa: E402
from train_selfplay import NEG, _Stepper, available_cpus, log, make_envs, oppact_classes  # noqa: E402


class StatelessDistillCollector:
    """Plays libpkrl games with overlapped lane stepping, collecting teacher targets + stateless student observations."""

    def __init__(self, envs, device: torch.device, teacher, turns: int):
        self.envs = list(envs)
        self.device = device
        self.turns = turns
        self.teacher_is_loxias = getattr(teacher.cfg, "arch", "") == "loxias"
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
        self._ended = torch.zeros(T, G, dtype=torch.bool)
        self._outcome = torch.zeros(T, G, dtype=torch.int8)

    def close(self) -> None:
        for e in self.envs:
            e.close()

    @torch.no_grad()
    def run(self, teacher, student: LoxiasModel, amp: bool, gen: torch.Generator,
            dagger_prob: float = 0.0, temperature: float = 1.0) -> dict:
        teacher.eval()
        student.eval()
        b = self.buf
        if dagger_prob > 0.0:
            stu_row = (torch.rand(self.G, generator=gen, device=self.device) < dagger_prob).repeat_interleave(2)
        else:
            stu_row = None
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
                def _to(t: torch.Tensor) -> torch.Tensor:
                    return t.clone() if self.device.type == "cpu" else t.to(self.device, non_blocking=True)

                ids = _to(raw["ids"])
                floats = _to(raw["floats"])
                legal_u8 = _to(raw["legal"])
                valid = _to(raw["valid"]).bool()
                forced = _to(raw["forced"]).bool()
                first = _to(raw["first"]).bool() & valid
                legal = legal_u8.clone()
                legal[~valid, 0] = 1
                with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=amp):
                    if self.teacher_is_loxias:
                        tl, tv = teacher(ids, floats, legal)
                    else:
                        ev, nev = trim_events(raw["events"].to(self.device, non_blocking=True),
                                              raw["n_events"].to(self.device, non_blocking=True))
                        ht_prev = torch.where(first[:, None], torch.zeros_like(self.h_t[r0:r1]), self.h_t[r0:r1])
                        tl, tv, ht_new = teacher.step(ids, floats, ev, nev, legal, ht_prev)
                        self.h_t[r0:r1] = torch.where(valid[:, None], ht_new.float(), ht_prev)
                    sl = student(ids, floats, legal)[0] if stu_row is not None else tl
                tl, tv, sl = tl.float(), tv.float(), sl.float()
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
                pending[i] = _Stepper(env, act_host)
        for i in range(len(self.envs)):
            g0, g1 = self.gm[i]
            pending[i].wait()
            self._ended[self.turns - 1, g0:g1] = self.obs[i]["ended"].bool()
            self._outcome[self.turns - 1, g0:g1] = self.obs[i]["outcome"]
        b["ended"].copy_(self._ended)
        b["outcome"].copy_(self._outcome)
        return b


def flat_distill_step(student: LoxiasModel, ids, floats, legal_u8, forced, t_logp, t_probs, oppact,
                      kt_own, kt_own_m, kt_opp, kt_opp_m, kt_margin, kt_ok,
                      amp: bool, value_weight: float, oppact_weight: float, katago_weight: float):
    """Single compiled forward + loss over a flat batch of B valid decisions."""
    use_opp = oppact_weight > 0 and hasattr(student, "oppact")
    use_kt = katago_weight > 0 and hasattr(student, "katago_own")
    need_feat = use_opp or use_kt
    with torch.autocast(ids.device.type, dtype=torch.bfloat16, enabled=amp):
        out = student(ids, floats.float(), legal_u8, features=need_feat)
    logits, value = out[0].float(), out[1].float()
    legal = legal_u8 > 0
    sel = (~forced).float()
    s_logp = torch.log_softmax(logits.masked_fill(~legal, NEG), -1)
    tp = t_logp.exp().masked_fill(~legal, 0.0)
    kl = (tp * (t_logp - s_logp)).masked_fill(~legal, 0.0).sum(-1)
    pol_loss = (kl * sel).sum() / sel.sum().clamp_min(1.0)
    val_loss = -(t_probs.float() * torch.log_softmax(value, -1)).sum(-1).mean()
    loss = pol_loss + value_weight * val_loss
    opp_loss = torch.zeros((), device=ids.device)
    kt_loss = torch.zeros((), device=ids.device)
    if need_feat:
        x = out[2].float()
        if use_opp:
            none_cls = student.cfg.n_oppact - 1
            lab = oppact.long()
            ok = (lab < none_cls)
            ce = F.cross_entropy(student.oppact(x[:, 0]).float(), lab, reduction="none")
            opp_loss = (ce * ok.float()).sum() / ok.float().sum().clamp_min(1.0)
            loss = loss + oppact_weight * opp_loss
        if use_kt:
            ks, kn = katago_step_loss(student, x, {
                "kt_own": kt_own, "kt_own_m": kt_own_m,
                "kt_opp": kt_opp, "kt_opp_m": kt_opp_m,
                "kt_margin": kt_margin, "kt_ok": kt_ok,
            })
            kt_loss = ks / kn.clamp_min(1.0)
            loss = loss + katago_weight * kt_loss
    return loss, pol_loss.detach(), val_loss.detach(), opp_loss.detach(), kt_loss.detach()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    root = Path(__file__).resolve().parents[2]
    ap.add_argument("--teacher", required=True, help="teacher checkpoint (SelfPlayModel or LoxiasModel)")
    ap.add_argument("--init-student", default="", help="optional warm-start LoxiasModel checkpoint")
    ap.add_argument("--tables", default=str(root / "selfplay" / "data" / "tables"))
    ap.add_argument("--teams-a", default=str(root / "selfplay" / "teams" / "superpool" / "gen1ou"))
    ap.add_argument("--teams-b", default=str(root / "selfplay" / "data" / "teams" / "hl_05_26" / "gen1ou"))
    ap.add_argument("--share-a", type=float, default=0.5)
    ap.add_argument("--games", type=int, default=4096)
    ap.add_argument("--turns", type=int, default=32)
    ap.add_argument("--batch-size", type=int, default=4096, help="flat decisions per gradient step")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--lanes", type=int, default=2)
    ap.add_argument("--iterations", type=int, default=800)
    # Default ~8.47M Loxias-style config
    ap.add_argument("--width", type=int, default=320)
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--ff", type=int, default=896)
    ap.add_argument("--emb", type=int, default=32)
    ap.add_argument("--no-pair-bias", action="store_true")
    ap.add_argument("--optimizer", choices=("muon", "adamw"), default="muon")
    ap.add_argument("--muon-lr-ratio", type=float, default=1.5)
    ap.add_argument("--muon-momentum", type=float, default=0.95)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr-min", type=float, default=3e-5)
    ap.add_argument("--warmup-iters", type=int, default=15)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--value-weight", type=float, default=1.0)
    ap.add_argument("--value-trunk-scale", type=float, default=0.25)
    ap.add_argument("--oppact-weight", type=float, default=0.10)
    ap.add_argument("--katago-weight", type=float, default=0.15)
    ap.add_argument("--dagger-prob", type=float, default=0.5)
    ap.add_argument("--dagger-start", type=int, default=25)
    ap.add_argument("--teacher-temp", type=float, default=1.0)
    ap.add_argument("--ema", type=float, default=0.995)
    ap.add_argument("--compile", choices=("auto", "on", "off"), default="auto")
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--eval-games", type=int, default=2000)
    ap.add_argument("--eval-seed", type=int, default=12345)
    ap.add_argument("--stop-score", type=float, default=0.48)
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
        cfg = LoxiasConfig(**ck["cfg"])
    else:
        cfg = LoxiasConfig(
            d=args.width, layers=args.layers, ff=args.ff, emb=args.emb,
            pair_bias=not args.no_pair_bias,
            oppact_head=args.oppact_weight > 0,
            katago_heads=args.katago_weight > 0,
        )
    student = LoxiasModel(cfg).to(device)
    student.value_trunk_scale = args.value_trunk_scale
    if ck is None and args.init_student:
        ick = torch.load(args.init_student, map_location=device, weights_only=False)
        missing, unexpected = student.load_state_dict(ick.get("ema") or ick["model"], strict=False)
        log(out, f"warm-started LoxiasModel from {args.init_student} (new keys: {len(missing)}, ignored: {len(unexpected)})")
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
        log(out, f"resumed distill_v5 at iter {state['iteration']} ({state['seen']:,} decisions)")

    use_compile = args.compile == "on" or (args.compile == "auto" and device.type == "cuda")
    step_fn = flat_distill_step
    if use_compile:
        try:
            step_fn = torch.compile(flat_distill_step, dynamic=False)
        except Exception as e:  # noqa: BLE001
            log(out, f"torch.compile unavailable ({type(e).__name__}): eager")

    envs = make_envs(args.games, threads, args.seed, args.tables, (args.teams_a, args.teams_b),
                     lanes=args.lanes, share_a=args.share_a, max_turns=args.max_turns)
    col = StatelessDistillCollector(envs, device, teacher, args.turns)
    gen = torch.Generator(device=device).manual_seed(args.seed + 17)
    s_params, e_params = list(student.parameters()), list(ema.parameters())
    log(out, f"distill_v5: LoxiasModel {count_parameters(student):,} params (d={cfg.d} L={cfg.layers} ff={cfg.ff} "
             f"emb={cfg.emb} pair_bias={cfg.pair_bias} oppact={cfg.oppact_head} katago={cfg.katago_heads}) opt={args.optimizer} "
             f"<- teacher {args.teacher} ({count_parameters(teacher):,} params); {args.games}x{args.turns} bs={args.batch_size} on {device}")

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

            kt = katago_targets(b["ids"], b["floats"], b["valid"], b["first"], b["ended"], b["outcome"]) if (args.katago_weight > 0 and cfg.katago_heads) else None
            # Flatten all valid decisions once — zero sequential BPTT!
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
            if kt is not None:
                f_ko, f_kom = kt["kt_own"][v], kt["kt_own_m"][v]
                f_kp, f_kpm = kt["kt_opp"][v], kt["kt_opp_m"][v]
                f_km, f_kok = kt["kt_margin"][v], kt["kt_ok"][v]
            else:
                z = torch.zeros(n_dec, device=device)
                f_ko = f_kom = f_kp = f_kpm = f_km = f_kok = z

            perm = torch.randperm(n_dec, device=device)
            bs = min(args.batch_size, n_dec)
            n_full = n_dec // bs  # drop tiny tail so compiled static batch size never recompiles

            prog = min(1.0, it / max(args.iterations, 1))
            lr = args.lr_min + 0.5 * (args.lr - args.lr_min) * (1.0 + math.cos(math.pi * prog))
            if args.warmup_iters > 0 and it <= args.warmup_iters:
                lr *= 0.1 + 0.9 * (it / args.warmup_iters)
            set_optimizer_lr(opt, lr)

            student.train()
            t1 = time.time()
            kl_sum = vce_sum = opp_sum = kt_sum = 0.0
            n_steps = 0
            for s in range(n_full):
                ix = perm[s * bs:(s + 1) * bs]
                opt.zero_grad(set_to_none=True)
                loss, pk, vc, op, kl_k = step_fn(
                    student, f_ids[ix], f_fl[ix], f_leg[ix], f_frc[ix], f_tlp[ix], f_tpr[ix], f_opp[ix],
                    f_ko[ix], f_kom[ix], f_kp[ix], f_kpm[ix], f_km[ix], f_kok[ix],
                    amp, args.value_weight, args.oppact_weight, args.katago_weight,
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
                    n_steps += 1
            t_tr = time.time() - t1
            state["iteration"] = it
            state["seen"] += n_dec
            games_it = int(b["ended"].sum())
            dps = n_dec / max(t_act + t_tr, 1e-6)
            log(out, f"iter {it}/{args.iterations} seen {state['seen']:,} games {games_it:,} | "
                     f"pol_kl {kl_sum / max(n_steps, 1):.4f} val_ce {vce_sum / max(n_steps, 1):.4f} "
                     f"oppact {opp_sum / max(n_steps, 1):.4f} katago {kt_sum / max(n_steps, 1):.4f} | "
                     f"lr {lr:.2e} dagger {dag:.2f} steps {n_steps} | act {t_act:.1f}s train {t_tr:.1f}s ({dps:,.0f} dec/s)")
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
