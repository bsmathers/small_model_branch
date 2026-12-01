"""Is the model too small? Two quick tests on one trained checkpoint (no model trained from scratch):

1. Fit test: self-play games with the model itself; every decision whose game ends within the collected stretch gets that
   game's actual outcome (win / loss / tie) as its value target. A copy of the model is trained on a fixed training set of
   these decisions for several passes (the value loss only, every weight trainable), and its value loss is measured on the
   training set and on held-out games after each pass.
     - the training loss falls clearly below the held-out loss: the network can fit more than generalizes (spare capacity;
       the limit is the data's noise or signal, not the size);
     - neither falls (the training loss stays near its start, the held-out loss with it): it cannot represent a better value
       even for decisions it has seen several times (capacity-limited: a bigger model should help).
3. The damage matrix (a v2 model): does the model read it at all (how much its policy and value change, and how much its
   Pokemon tokens move, when the matrix is zeroed), and does the network know the damage without it (a linear fit of the
   matrix's 288 values from its own Pokemon tokens computed without the matrix, against a fit from the raw board floats)?
   Not read: the input stayed near its zero start; read but known: the information was redundant.
2. Frozen features: the network fixed, value heads of several sizes trained on its features (the value token's output; and
   a small attention head over all 16 token outputs, on a subset), against the model's own head on held-out games. A clear
   gain: the information is in the features and the head was the limit; none: the features are.

    python selfplay/py/capacity_probe.py sp:/root/work/v2run_b/latest.pt --out /root/work/capacity_probe
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import evaluate as evalmod  # noqa: E402
import train_selfplay as ts  # noqa: E402
from model import BOARD_FLOATS, DAMAGE_FLOATS, split_floats, split_ids  # noqa: E402


def outcome_labels(b: dict) -> torch.Tensor:
    """[T, R]: the decisions whose game ends within this stretch (their λ=1 target is then the game's actual outcome)."""
    T, R = b["valid"].shape
    game = torch.arange(R, device=b["valid"].device) // 2
    seen = torch.zeros(R, dtype=torch.bool, device=b["valid"].device)
    ok = torch.zeros(T, R, dtype=torch.bool, device=b["valid"].device)
    for t in range(T - 1, -1, -1):
        seen = seen | b["ended"][t][game]
        ok[t] = b["valid"][t] & seen
        seen = seen & ~(b["first"][t] & b["valid"][t])  # (before this game's first decision: the previous game, if it ended)
    return ok


def on(entry, device):
    """A collected stretch (kept in host memory: the GPU holds one at a time) on `device`."""
    b, tgt, ok = entry
    return {k: v.to(device, non_blocking=True) for k, v in b.items()}, tgt.to(device), ok.to(device)


def collect(model, args, device, seed: int, decisions: int, say) -> list:
    """Stretches of self-play with `model` until `decisions` labeled decisions, in host memory; each: (buffer, outcome targets,
    labeled mask)."""
    envs = ts.make_envs(args.games, args.threads or max(1, ts.available_cpus()), seed, args.tables, (args.teams_a, args.teams_b),
                        lanes=2, share_a=args.share_a)
    col = ts.Collector(envs, device, model.cfg.d, args.turns, cfg=model.cfg)
    amp = device.type == "cuda"
    gen = torch.Generator(device=device).manual_seed(seed)
    col.run(model, amp, gen)  # (a first stretch: games under way, so the data has every game phase)
    out, n = [], 0
    while n < decisions:
        b = col.run(model, amp, gen)
        _, tgt = ts.targets(b, col.boot, 0.5, 1.0)  # (lambda 1: the outcome, where the game ends within the stretch)
        ok = outcome_labels(b)
        out.append(({k: v.to("cpu", copy=True) for k, v in b.items()}, tgt.cpu(), ok.cpu()))
        n += int(ok.sum())
        say(f"  collected {n:,} labeled decisions ({int(ok.sum()) / max(int(b['valid'].sum()), 1):.0%} of this stretch's)")
    col.close()
    del col, envs
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


def value_ce(model, data: list, args, amp: bool, step=None, limit: int | None = None) -> float:
    """The value loss (cross-entropy against the actual outcome) over the labeled decisions."""
    tot = n_tot = 0.0
    seen = 0
    targs = argparse.Namespace(value_all=True, clip=0.2, kl_behavior=0.1, value_weight=1.0)
    model.eval()
    device = next(model.parameters()).device
    with torch.no_grad():
        for entry in data:
            b, tgt, ok = on(entry, device)
            chunks = ts.make_chunks_gpu(ok, b["first"], args.chunk)
            adv = torch.zeros_like(tgt[..., 0])
            keep = torch.zeros_like(ok)
            for i in range(0, len(chunks), args.batch_chunks):
                idx = chunks[i:i + args.batch_chunks]
                _, st, _ = ts.chunk_loss(model, b, idx, adv, tgt, keep, targs, 0.0, amp, policy_weight=0.0, step=step)
                n = float(st["n"])
                tot += float(st["value_ce"]) * n
                n_tot += n
                seen += n
                if limit and seen >= limit:
                    return tot / max(n_tot, 1)
    return tot / max(n_tot, 1)


def fit_test(model, train: list, held: list, args, device, say) -> list:
    amp = device.type == "cuda"
    step = ts.FastStep(args.compile == "on" or (args.compile == "auto" and device.type == "cuda"), say)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    targs = argparse.Namespace(value_all=True, clip=0.2, kl_behavior=0.1, value_weight=1.0)
    rows = []
    tr0, he0 = value_ce(model, train, args, amp, step, args.eval_limit), value_ce(model, held, args, amp, step, args.eval_limit)
    rows.append((0, tr0, he0))
    say(f"  pass 0 (the model as trained): training {tr0:.4f}   held-out {he0:.4f}")
    g = torch.Generator(device=device).manual_seed(0)
    for p in range(1, args.passes + 1):
        t0 = time.time()
        model.train()
        # (the stretches in a random order, one at a time on the GPU; each one's chunks shuffled)
        for j in torch.randperm(len(train), generator=torch.Generator().manual_seed(p)).tolist():
            b, tgt, ok = on(train[j], device)
            chunks = ts.make_chunks_gpu(ok, b["first"], args.chunk)
            chunks = chunks[torch.randperm(len(chunks), device=device, generator=g)]
            zeros_a, zeros_k = torch.zeros_like(tgt[..., 0]), torch.zeros_like(ok)
            for i in range(0, len(chunks), args.batch_chunks):
                idx = chunks[i:i + args.batch_chunks]
                if len(idx) < args.batch_chunks:  # (one shape for the compiled step: the short last batch padded)
                    pad = torch.full((args.batch_chunks - len(idx), args.chunk, 2), -1, dtype=torch.long, device=device)
                    idx = torch.cat([idx, pad])
                opt.zero_grad(set_to_none=True)
                loss, _, _ = ts.chunk_loss(model, b, idx, zeros_a, tgt, zeros_k, targs, 0.0, amp, policy_weight=0.0, step=step)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            del b, tgt, ok
        tr, he = value_ce(model, train, args, amp, step, args.eval_limit), value_ce(model, held, args, amp, step, args.eval_limit)
        rows.append((p, tr, he))
        say(f"  pass {p}: training {tr:.4f} ({tr - tr0:+.4f})   held-out {he:.4f} ({he - he0:+.4f})   gap {he - tr:+.4f}   "
            f"({time.time() - t0:.0f} s)")
    return rows


def features(model, data: list, device, tokens_limit: int):
    """The value token's outputs [N, d] and the outcome targets [N, 3] of every labeled decision, and all 16 tokens' outputs
    [M, 16, d] for the first tokens_limit of them."""
    amp = device.type == "cuda"
    xv, xa, ys = [], [], []
    n_all = 0
    model.eval()
    with torch.no_grad():
        for entry in data:
            b, tgt, ok = on(entry, device)
            T = ok.shape[0]
            for t in range(T):
                m = ok[t]
                if not bool(m.any()):
                    continue
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                    out = model.step(b["ids"][t][m], b["floats"][t][m].float(), b["events"][t][m], b["n_events"][t][m],
                                     b["legal"][t][m], b["h"][t][m].float(), features=True)
                x = out[3].float()
                xv.append(x[:, -1].half().cpu())
                ys.append(tgt[t][m].cpu())
                if n_all < tokens_limit:
                    xa.append(x.half().cpu())
                    n_all += x.shape[0]
    return torch.cat(xv), torch.cat(ys), (torch.cat(xa) if xa else None)


def damage_use(model, data: list, device, say, limit: int) -> None:
    if not getattr(model.cfg, "damage_matrix", False):
        say("  (this model has no damage matrix)")
        return
    amp = device.type == "cuda"
    kl = dv = tok_d = tok_n = 0.0
    n = 0
    X, Xb, Y = [], [], []
    model.eval()
    with torch.no_grad():
        for entry in data:
            if n >= limit:
                break
            b, _, _ = on(entry, device)
            for t in range(b["valid"].shape[0]):
                m = b["valid"][t] & ~b["forced"][t]
                if not bool(m.any()) or n >= limit:
                    continue
                ids, fl = b["ids"][t][m], b["floats"][t][m].float()
                fl0 = fl.clone()
                fl0[:, BOARD_FLOATS:BOARD_FLOATS + DAMAGE_FLOATS] = 0
                rest = (b["events"][t][m], b["n_events"][t][m], b["legal"][t][m], b["h"][t][m].float())
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                    o1 = model.step(ids, fl, *rest, features=True)
                    o0 = model.step(ids, fl0, *rest, features=True)
                    t1 = model.board_tokens(split_ids(ids), split_floats(fl))[:, :12].float()
                    t0 = model.board_tokens(split_ids(ids), split_floats(fl0))[:, :12].float()
                lp1, lp0 = torch.log_softmax(o1[0].float(), -1), torch.log_softmax(o0[0].float(), -1)
                p1 = lp1.exp()
                kl += float(torch.where(p1 > 0, p1 * (lp1 - lp0), torch.zeros_like(p1)).sum())
                v1, v0 = torch.softmax(o1[1].float(), -1), torch.softmax(o0[1].float(), -1)
                dv += float(((v1[:, 0] - v1[:, 1]) - (v0[:, 0] - v0[:, 1])).abs().sum())
                tok_d += float((t1 - t0).norm(dim=-1).sum())
                tok_n += float(t0.norm(dim=-1).sum())
                X.append(o0[3][:, 2:14].float().flatten(1).cpu())
                Xb.append(fl[:, :BOARD_FLOATS].cpu())
                Y.append(fl[:, BOARD_FLOATS:BOARD_FLOATS + DAMAGE_FLOATS].cpu())
                n += int(m.sum())
    say(f"  zeroing the matrix on {n:,} decisions: policy KL {kl / n:.5f} nats per decision, |change in P(win) - P(loss)| "
        f"{dv / n:.4f}, the Pokemon tokens move by {tok_d / max(tok_n, 1e-9):.2%} of their size")
    X, Xb, Y = torch.cat(X), torch.cat(Xb), torch.cat(Y)

    def r2(feat):
        k = int(len(feat) * 0.8)
        mu, sd = feat[:k].mean(0), feat[:k].std(0).clamp_min(1e-6)
        f = torch.cat([(feat - mu) / sd, torch.ones(len(feat), 1)], 1).to(device)
        y = Y.to(device)
        a = f[:k].T @ f[:k] + 1e-2 * k * torch.eye(f.shape[1], device=device)
        w = torch.linalg.solve(a, f[:k].T @ y[:k])
        err = ((f[k:] @ w - y[k:]) ** 2).sum()
        tot = ((y[k:] - y[:k].mean(0)) ** 2).sum()
        return float(1 - err / tot)

    say(f"  the matrix predicted linearly (R^2 on held-out decisions): from the network's Pokemon tokens computed without it "
        f"{r2(X):.3f}; from the raw board floats {r2(Xb):.3f}")
    say("   (reading: the tokens barely moving = the matrix is not read; the tokens' R^2 well above the raw board's = the "
        "network computes the damage itself, so the matrix would be redundant even if read)")


class AttnHead(nn.Module):
    """Two transformer layers over the 16 token outputs, then the value token's output -> 3."""

    def __init__(self, d: int):
        super().__init__()
        self.inp = nn.Linear(d, 256)
        layer = nn.TransformerEncoderLayer(256, 8, 512, dropout=0.0, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, 2)
        self.out = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 3))

    def forward(self, x):
        return self.out(self.enc(self.inp(x))[:, -1])


def mlp(d: int, width: int, layers: int) -> nn.Module:
    mods, w = [nn.LayerNorm(d)], d
    for _ in range(layers):
        mods += [nn.Linear(w, width), nn.GELU()]
        w = width
    return nn.Sequential(*mods, nn.Linear(w, 3))


def train_head(head: nn.Module, xtr, ytr, xte, yte, steps: int, device) -> float:
    head = head.to(device)
    xtr, ytr, xte, yte = xtr.to(device), ytr.to(device), xte.to(device), yte.to(device)
    opt = torch.optim.Adam(head.parameters(), lr=1e-3)
    ce = lambda h, x, y: -(y * F.log_softmax(h(x.float()), -1)).sum(-1).mean()  # noqa: E731
    best = float("inf")
    g = torch.Generator(device=device).manual_seed(0)
    for s in range(1, steps + 1):
        i = torch.randint(0, len(xtr), (4096,), device=device, generator=g)
        opt.zero_grad(set_to_none=True)
        ce(head, xtr[i], ytr[i]).backward()
        opt.step()
        if s % 200 == 0 or s == steps:
            with torch.no_grad():
                tot = sum(float(ce(head, xte[j:j + 8192], yte[j:j + 8192])) * len(yte[j:j + 8192]) for j in range(0, len(yte), 8192))
            best = min(best, tot / len(yte))
    return best


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", help="sp:PATH")
    ap.add_argument("--out", default="/root/work/capacity_probe")
    ap.add_argument("--train-decisions", type=int, default=2_500_000)
    ap.add_argument("--heldout-decisions", type=int, default=500_000)
    ap.add_argument("--games", type=int, default=2048)
    ap.add_argument("--turns", type=int, default=128, help="steps per collected stretch (long: most games end within one)")
    ap.add_argument("--passes", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--chunk", type=int, default=16)
    ap.add_argument("--batch-chunks", type=int, default=512)
    ap.add_argument("--eval-limit", type=int, default=500_000, help="decisions the training-set loss is measured on")
    ap.add_argument("--head-steps", type=int, default=3000)
    ap.add_argument("--tokens-limit", type=int, default=300_000, help="decisions with all 16 token outputs (the attention head)")
    ap.add_argument("--damage-limit", type=int, default=60_000, help="decisions for the damage-matrix checks")
    ap.add_argument("--compile", choices=("auto", "on", "off"), default="auto")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--tables", default=str(REPO / "selfplay" / "data" / "tables"))
    ap.add_argument("--teams-a", default=str(REPO / "selfplay" / "teams" / "superpool" / "gen1ou"))
    ap.add_argument("--teams-b", default=str(REPO / "selfplay" / "data" / "teams" / "hl_05_26" / "gen1ou"))
    ap.add_argument("--share-a", type=float, default=0.7)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    device = torch.device(args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report = open(out / "report.txt", "w")

    def say(msg: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        report.write(line + "\n")
        report.flush()

    path = args.checkpoint.partition(":")[2] if args.checkpoint.startswith("sp:") else args.checkpoint
    model = evalmod.load_selfplay(path, device)
    say(f"capacity probe of {path} ({ts.count_parameters(model):,} parameters)")
    say(f"collecting: {args.train_decisions:,} training and {args.heldout_decisions:,} held-out decisions with outcome labels")
    train = collect(model, args, device, 1, args.train_decisions, say)
    held = collect(model, args, device, 2, args.heldout_decisions, say)

    say("== 2. frozen features: value heads trained on the network's own features (held-out value loss; lower is better)")
    xtr, ytr, atr = features(model, train, device, args.tokens_limit)
    xte, yte, ate = features(model, held, device, args.tokens_limit // 4)
    own = value_ce(model, held, args, device.type == "cuda")
    say(f"  the model's own head: {own:.4f}")
    d = xtr.shape[1]
    for name, head in (("a fresh head like its own (256)", mlp(d, 256, 1)), ("3 x 512", mlp(d, 512, 3)), ("4 x 1024", mlp(d, 1024, 4))):
        say(f"  {name:<34} {train_head(head, xtr, ytr, xte, yte, args.head_steps, device):.4f}")
    if atr is not None and ate is not None:
        n_te = len(ate)
        say(f"  {'attention over all 16 tokens':<34} {train_head(AttnHead(d), atr, ytr[:len(atr)], ate, yte[:n_te], args.head_steps, device):.4f}"
            f"   (on {len(atr):,} training decisions)")
    del xtr, ytr, atr, xte, yte, ate

    say("== 3. the damage matrix: read at all, and already known without it?")
    damage_use(model, held, device, say, args.damage_limit)

    say(f"== 1. fit test: a copy trained on the {args.train_decisions:,} training decisions, {args.passes} passes (value loss "
        f"only, every weight trainable, learning rate {args.lr})")
    rows = fit_test(model, train, held, args, device, say)
    _, tr0, he0 = rows[0]
    _, trn, hen = rows[-1]
    say(f"== summary: training loss {tr0:.4f} -> {trn:.4f} ({trn - tr0:+.4f}); held-out {he0:.4f} -> {hen:.4f} ({hen - he0:+.4f}); "
        f"gap {hen - trn:+.4f}")
    if hen - trn > 0.02 and trn < tr0 - 0.02:
        say("   the network fits the training set well beyond what generalizes: spare capacity (a bigger model is unlikely to help)")
    elif trn > tr0 - 0.01:
        say("   the network cannot lower even its training loss: capacity-limited (a bigger model should help)")
    else:
        say("   in between: some fitting, a small gap; read with the frozen-feature results")
    report.close()


if __name__ == "__main__":
    main()
