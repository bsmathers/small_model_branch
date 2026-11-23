"""Stage 1 of the self-play plan: distil Exeggcute into the self-play model (model.py), the starting point of train_selfplay.py.

Data: built games (metamon.recurrent.build with --events: features, Exeggcute's labels, and each decision's battle-log rows
from replay_events.py), mixed across sources as the 1.3M recipe mixes them (metamon.recurrent.dataset.Windows: 32 decisions of
burn-in, then 64 scored; each decision scored equally often within a source; 1 game in 20 held out by battle id).

Losses, on the scored decisions:
    policy   KL(Exeggcute's blend || the model's policy) where the decision has a label (no imitation of the strong bots)
    value    the cross-entropy, for the value head, of self-play's target: the categorical lambda-return (--value-lambda 0.8)
             on the EMA weights' own predictions, from the outcome (win / loss / tie, the observer's side) after the game's
             last decision, or from the prediction where a window stops mid-game; lambda goes from 1 (the outcome alone) to
             0.8 over the first --value-lambda-ramp steps. Its gradient reaches the shared trunk at --value-trunk-scale (0.25,
             the 1.3M recipe's), the value head at full strength. (Validation reports it against the outcome, comparably.)
The recurrence runs the whole window; the gradient is cut every --bptt steps (the state carries across the cut), as
self-play's chunks do. AdamW, warm-up then cosine decay, gradient clip 1, bf16 on GPU, EMA 0.999 of the weights.

Every --val-every steps: validation (KL, policy agreement with Exeggcute's top action, value cross-entropy and accuracy) of
the EMA weights, early stopping on KL + value cross-entropy (--patience), and optionally games in the self-play environment
against fixed opponents (evaluate.py; e.g. the 1.3M weights_10000). Output in OUT: latest.pt (resumable), weights_best.pt
and weights_final.pt ({"cfg", "model", "ema"}: train_selfplay.py --init reads the EMA), log.txt, eval.jsonl.

    python distill_selfplay.py OUT --source human=WORK/human/built_ev:0.4 --source strong=WORK/strong/built_ev:0.6
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))
from metamon.recurrent import dataset as ds  # noqa: E402
from metamon.recurrent.model import FLOAT_KEYS, ID_KEYS  # noqa: E402
from model import Config, SelfPlayModel, count_parameters  # noqa: E402
from cpus import available_cpus  # noqa: E402


class EventWindows(ds.Windows):
    """The recipe's windows, plus each decision's battle-log rows (built games made with --events)."""

    def _item(self, game: dict, start: int, lo: int, hi: int, source: int) -> dict:
        if "events" not in game:
            raise ValueError("a built game without events: build with --events (selfplay/py/replay_events.py)")
        w = super()._item(game, start, lo, hi, source)
        n = game["legal"].shape[0]
        end = min(start + self.size, n)
        w["at_end"] = np.array(end == n)  # (the window holds the game's last decision: the outcome follows it)
        for key in ("events", "n_events"):
            a = game[key][start:end]
            if len(a) < self.size:
                a = np.concatenate([a, np.zeros((self.size - len(a),) + a.shape[1:], a.dtype)])
            w[key] = a
        return w


def log(out: Path, text: str) -> None:
    line = f"{time.strftime('%H:%M:%S')} {text}"
    print(line, flush=True)
    with open(out / "log.txt", "a") as f:
        f.write(line + "\n")


def flat_inputs(batch: dict, device) -> tuple[torch.Tensor, torch.Tensor]:
    """The built game's per-key arrays as the environment's rows: ids [B, W, 78], floats [B, W, 175] (rmodel.Input order)."""
    b, w = batch["valid"].shape
    ids = torch.cat([batch[f"ids_{k}"].reshape(b, w, -1) for k in ID_KEYS], -1).to(device, non_blocking=True)
    floats = torch.cat([batch[f"floats_{k}"].reshape(b, w, -1) for k in FLOAT_KEYS], -1).to(device, non_blocking=True)
    return ids, floats


def outcome_target(win: torch.Tensor) -> torch.Tensor:
    """win 1 / 0 / 0.5 -> the value head's classes (win, loss, tie)."""
    return torch.stack([win == 1.0, win == 0.0, (win > 0.0) & (win < 1.0)], -1).float()


@torch.no_grad()
def window_values(model, batch: dict, device, amp: bool) -> torch.Tensor:
    """The value head's (win, loss, tie) probabilities at every step of the windows [B, W, 3] (no gradient)."""
    ids, floats = flat_inputs(batch, device)
    ev = batch["events"].to(device, non_blocking=True)
    nev = batch["n_events"].to(device, non_blocking=True)
    legal = batch["legal"].to(device, non_blocking=True)
    valid = batch["valid"].to(device)
    B, W = valid.shape
    h = torch.zeros(B, model.cfg.d, device=device)
    out = torch.zeros(B, W, 3, device=device)
    for k in range(W):
        legal_k = legal[:, k].clone()
        legal_k[legal_k.sum(-1) == 0, 0] = 1
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            _, value, h_new = model.step(ids[:, k], floats[:, k], ev[:, k], nev[:, k], legal_k, h)
        h = torch.where(valid[:, k, None], h_new.float(), h)
        out[:, k] = torch.softmax(value.float(), -1)
    return out


def lambda_targets(values: torch.Tensor, batch: dict, lam: float, device) -> torch.Tensor:
    """Self-play's value targets on the windows: the categorical lambda-return xi_t = (1 - lam) v(x_{t+1}) + lam xi_{t+1},
    backward from the outcome (one-hot) after the game's last decision, or, where a window stops before the game's end, from
    the prediction at its last decision. `values` are the target network's (the EMA's) predictions."""
    valid = batch["valid"].to(device)
    B, W = valid.shape
    outcome = outcome_target(batch["win"].to(device))
    at_end = batch["at_end"].to(device).bool()
    last = valid.long().sum(1) - 1  # (each window's last decision)
    xi = torch.zeros(B, W, 3, device=device)
    nxt_v = torch.zeros(B, 3, device=device)
    nxt_xi = torch.zeros(B, 3, device=device)
    for k in range(W - 1, -1, -1):
        is_last = last == k
        tgt = (1 - lam) * nxt_v + lam * nxt_xi
        tgt = torch.where((is_last & at_end)[:, None], outcome, tgt)
        tgt = torch.where((is_last & ~at_end)[:, None], values[:, k], tgt)
        xi[:, k] = torch.where(valid[:, k, None], tgt, torch.zeros_like(tgt))
        nxt_v = torch.where(valid[:, k, None], values[:, k], nxt_v)
        nxt_xi = torch.where(valid[:, k, None], tgt, nxt_xi)
    return xi


def run_window(model, batch: dict, device, args, amp: bool, train: bool, value_targets: torch.Tensor | None = None):
    """Losses and statistics of one batch of windows; with train, backpropagates chunk by chunk (gradients summed). The
    value head's target: `value_targets` [B, W, 3] (lambda-returns) or else the outcome; accuracy is always the outcome's."""
    ids, floats = flat_inputs(batch, device)
    ev = batch["events"].to(device, non_blocking=True)
    nev = batch["n_events"].to(device, non_blocking=True)
    legal = batch["legal"].to(device, non_blocking=True)
    blend = batch["blend"].to(device, non_blocking=True).float()
    scored = batch["scored"].to(device, non_blocking=True)
    pol_ok = batch["policy_ok"].to(device, non_blocking=True) & scored
    target = outcome_target(batch["win"].to(device))
    B, W = scored.shape
    n_pol = pol_ok.sum().clamp_min(1)
    n_val = scored.sum().clamp_min(1)
    h = torch.zeros(B, model.cfg.d, device=device)
    st = {"kl": 0.0, "top1": 0.0, "ce": 0.0, "acc": 0.0}
    for c0 in range(0, W, args.bptt):
        c1 = min(W, c0 + args.bptt)
        grad = train and bool(scored[:, c0:c1].any())
        loss = torch.zeros((), device=device)
        with torch.set_grad_enabled(grad):
            for k in range(c0, c1):
                legal_k = legal[:, k].clone()
                legal_k[legal_k.sum(-1) == 0, 0] = 1  # (padding rows: a dummy legal slot keeps their outputs finite)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                    logits, value, h_new = model.step(ids[:, k], floats[:, k], ev[:, k], nev[:, k], legal_k, h)
                h = torch.where(batch["valid"][:, k, None].to(device), h_new.float(), h)
                logp = torch.log_softmax(logits.float(), -1)
                m = pol_ok[:, k]
                if bool(m.any()):
                    p_t = blend[:, k]
                    kl = (p_t * (torch.log(p_t.clamp_min(1e-8)) - logp.clamp_min(-1e4))).masked_fill(p_t <= 0, 0).sum(-1)
                    loss = loss + (kl * m).sum() / n_pol
                    st["kl"] += float((kl * m).sum().detach())
                    st["top1"] += float(((logp.argmax(-1) == p_t.argmax(-1)) & m).sum())
                mv = scored[:, k]
                if bool(mv.any()):
                    lv = torch.log_softmax(value.float(), -1)
                    vt = value_targets[:, k] if value_targets is not None else target
                    ce = -(vt * lv).sum(-1)
                    loss = loss + args.value_weight * (ce * mv).sum() / n_val
                    st["ce"] += float((ce * mv).sum().detach())
                    pred = lv[:, :2].argmax(-1)  # (win vs loss)
                    st["acc"] += float(((pred == target[:, :2].argmax(-1)) & mv & (target[:, 2] == 0)).sum())
        if grad:
            loss.backward()
        h = h.detach()
    st["kl"] /= float(n_pol)
    st["top1"] /= float(n_pol)
    st["ce"] /= float(n_val)
    st["acc"] /= float(n_val)
    st["n_pol"], st["n_val"] = int(n_pol), int(n_val)
    return st


def value_lambda(step: int, args) -> float:
    if args.value_lambda >= 1.0 or args.value_lambda_ramp <= 0:
        return min(1.0, args.value_lambda)
    t = min(1.0, step / args.value_lambda_ramp)
    return 1.0 + t * (args.value_lambda - 1.0)


def lr_at(step: int, args) -> float:
    if step < args.warmup:
        return args.lr * (step + 1) / args.warmup
    t = min(1.0, (step - args.warmup) / max(1, args.steps - args.warmup))
    return args.lr * (args.min_lr_ratio + (1 - args.min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * t)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--source", action="append", required=True, help="name=directory:weight (built games with events)")
    ap.add_argument("--steps", type=int, default=100_000)
    ap.add_argument("--batch", type=int, default=256, help="windows per step")
    ap.add_argument("--accum", type=int, default=1, help="micro-batches per step (the same step in less memory)")
    ap.add_argument("--burn-in", type=int, default=32)
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--bptt", type=int, default=16, help="steps between gradient cuts (the state carries across)")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--min-lr-ratio", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--value-weight", type=float, default=1.0)
    ap.add_argument("--value-trunk-scale", type=float, default=0.25)
    ap.add_argument("--value-lambda", type=float, default=0.8, help="the value target: self-play's categorical lambda-return on the "
                                                                    "EMA's predictions (1: the outcome alone)")
    ap.add_argument("--value-lambda-ramp", type=int, default=5000, help="steps over which lambda goes from 1 (the outcome) to --value-lambda")
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--val-every", type=int, default=2000)
    ap.add_argument("--val-batches", type=int, default=40, help="validation batches per check (a fixed prefix of the held-out windows)")
    ap.add_argument("--patience", type=int, default=10, help="validations without improvement before stopping (0: never)")
    ap.add_argument("--min-delta", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=min(12, available_cpus()))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--width", type=int, default=288)
    ap.add_argument("--layers", type=int, default=7)
    ap.add_argument("--ff", type=int, default=864)
    ap.add_argument("--eval-opponent", action="append", default=[], help="NAME=pv:PATH or NAME=sp:PATH: games at every validation "
                                                                          "(default: w10000, the 1.3M reference model in selfplay/models; "
                                                                          "'none': no games)")
    ap.add_argument("--eval-games", type=int, default=1000)
    ap.add_argument("--tables", default=str(REPO / "selfplay" / "data" / "tables"))
    ap.add_argument("--teams-a", default=str(REPO / "duel" / "teamset"))
    ap.add_argument("--teams-b", default=str(REPO / "selfplay" / "data" / "teams" / "hl_05_26" / "gen1ou"))
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    amp = device.type == "cuda"
    torch.manual_seed(args.seed)
    specs = []
    for s in args.source:
        name, rest = s.split("=", 1)
        directory, weight = rest.rsplit(":", 1)
        specs.append((name, directory, float(weight)))
    train_src = [ds.scan(n, d, w, validation=False) for n, d, w in specs]
    val_src = [ds.scan(n, d, w, validation=True) for n, d, w in specs]
    model = SelfPlayModel(Config(d=args.width, layers=args.layers, ff=args.ff)).to(device)
    model.value_trunk_scale = args.value_trunk_scale
    ema = SelfPlayModel(model.cfg).to(device)
    ema.load_state_dict(model.state_dict())
    ema.requires_grad_(False)
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        (no_decay if p.ndim < 2 or "norm" in name or name.endswith("role") or name.endswith("token") else decay).append(p)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.weight_decay}, {"params": no_decay, "weight_decay": 0.0}], lr=args.lr)
    state = {"step": 0, "best": math.inf, "bad": 0}
    latest = out / "latest.pt"
    if latest.exists():
        ck = torch.load(latest, map_location=device)
        model.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        state = ck["state"]
        log(out, f"resumed at step {state['step']}")
    log(out, f"model {count_parameters(model):,} parameters ({model.cfg}); sources " +
        ", ".join(f"{s.name} {len(s.paths)} games (val {len(v.paths)}) weight {s.weight}" for s, v in zip(train_src, val_src)))
    loader = torch.utils.data.DataLoader(EventWindows(train_src, args.burn_in, args.chunk, seed=args.seed + state["step"]),
                                         batch_size=args.batch // args.accum, num_workers=args.workers, collate_fn=ds.collate,
                                         pin_memory=device.type == "cuda", persistent_workers=args.workers > 0)
    opponents = []
    import evaluate as evalmod

    chosen = [] if args.eval_opponent == ["none"] else (args.eval_opponent or [f"w10000=pv:{evalmod.REFERENCE}"])
    if chosen:
        for spec in chosen:
            name, _, player = spec.partition("=")
            opponents.append((name, evalmod.make_player(player, device)))

    def save(path: Path, extra: dict | None = None) -> None:
        tmp = path.with_suffix(".tmp")
        torch.save({"cfg": asdict(model.cfg), "model": model.state_dict(), "ema": ema.state_dict(), **(extra or {})}, tmp)
        os.replace(tmp, path)

    def validate() -> float:
        ema.eval()
        vl = torch.utils.data.DataLoader(EventWindows(val_src, args.burn_in, args.chunk, endless=False), batch_size=args.batch // args.accum,
                                         num_workers=min(4, args.workers), collate_fn=ds.collate)
        tot = {"kl": 0.0, "top1": 0.0, "ce": 0.0, "acc": 0.0}
        np_, nv = 0, 0
        with torch.no_grad():
            for i, batch in enumerate(vl):
                if i >= args.val_batches:
                    break
                st = run_window(ema, batch, device, args, amp, train=False)
                for k in ("kl", "top1"):
                    tot[k] += st[k] * st["n_pol"]
                for k in ("ce", "acc"):
                    tot[k] += st[k] * st["n_val"]
                np_ += st["n_pol"]
                nv += st["n_val"]
        for k in ("kl", "top1"):
            tot[k] /= max(np_, 1)
        for k in ("ce", "acc"):
            tot[k] /= max(nv, 1)
        score = tot["kl"] + args.value_weight * tot["ce"]
        improved = score < state["best"] - args.min_delta
        if improved:
            state["best"], state["bad"] = score, 0
            save(out / "weights_best.pt", {"step": state["step"], "validation": tot})
        else:
            state["bad"] += 1
        note = "(best)" if improved else "(%d without progress)" % state["bad"]
        log(out, f"validation step {state['step']} (EMA, {np_:,} policy / {nv:,} value decisions): KL {tot['kl']:.4f} top-1 agreement "
                 f"{tot['top1']:.3f} | value CE {tot['ce']:.4f} accuracy {tot['acc']:.3f} | score {score:.4f} {note}")
        if opponents:
            import evaluate as evalmod

            cand = evalmod.SelfPlayPlayer(ema)
            for name, opp in opponents:
                r = evalmod.play(cand, opp, games=args.eval_games, tables=args.tables, teams=(args.teams_a, args.teams_b), device=device)
                log(out, f"games step {state['step']} vs {name}: {100 * r['score']:.1f}% ± {100 * r['se']:.1f} ({r['wins']}-{r['losses']}-{r['ties']})")
                with open(out / "eval.jsonl", "a") as f:
                    f.write(json.dumps({"step": state["step"], "opponent": name, **r}) + "\n")
        model.train()
        return score

    model.train()
    it = iter(loader)
    t0, sums, n_sum = time.time(), {"kl": 0.0, "top1": 0.0, "ce": 0.0, "acc": 0.0}, 0
    while state["step"] < args.steps:
        if args.patience and state["bad"] >= args.patience:
            log(out, f"early stop: {state['bad']} validations without progress")
            break
        for g in opt.param_groups:
            g["lr"] = lr_at(state["step"], args)
        opt.zero_grad(set_to_none=True)
        lam = value_lambda(state["step"], args)
        for _ in range(args.accum):
            batch = next(it)
            vt = None
            if lam < 1.0:
                ema.eval()
                vt = lambda_targets(window_values(ema, batch, device, amp), batch, lam, device)
            st = run_window(model, batch, device, args, amp, train=True, value_targets=vt)
            for k in sums:
                sums[k] += st[k] / args.accum
        if args.accum > 1:
            for p in model.parameters():
                if p.grad is not None:
                    p.grad /= args.accum
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
        opt.step()
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.mul_(args.ema).add_(pm.detach(), alpha=1 - args.ema)
        state["step"] += 1
        n_sum += 1
        if state["step"] % 100 == 0:
            dt = time.time() - t0
            log(out, f"step {state['step']} lr {lr_at(state['step'], args):.2e} lambda {value_lambda(state['step'], args):.3f} | KL "
                     f"{sums['kl'] / n_sum:.4f} top-1 {sums['top1'] / n_sum:.3f} value CE (vs its target) {sums['ce'] / n_sum:.4f} "
                     f"accuracy (vs the outcome) {sums['acc'] / n_sum:.3f} | {n_sum / dt:.2f} steps/s")
            t0, sums, n_sum = time.time(), {k: 0.0 for k in sums}, 0
        if state["step"] % args.val_every == 0:
            validate()
        if state["step"] % 100 == 0 or state["step"] == args.steps:
            save(latest, {"opt": opt.state_dict(), "state": state, "args": vars(args)})
    validate()
    save(out / "weights_final.pt", {"step": state["step"]})
    save(latest, {"opt": opt.state_dict(), "state": state, "args": vars(args)})
    log(out, f"done at step {state['step']}: {out / 'weights_best.pt'} (best validation), {out / 'weights_final.pt'}")


if __name__ == "__main__":
    main()
