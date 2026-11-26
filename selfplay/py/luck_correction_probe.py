"""Stage 1 of the AIVAT-style luck correction, measured offline before any training: how much of the advantages' variance
does subtracting the observed chance outcomes' luck remove, and is the correction unbiased?

For each decision with a next decision in the same game (luck_diagnostics.py's chance events in the turn between them:
crits, misses, full paralysis / sleep / freeze / flinch / partial trapping, status inflicted, cures; on each side):
  x       the event counts [10] that happened;
  mu      their expectation given the state and both players' choices, learned: an MLP on the deciding player's and the
          opponent's value-token outputs (the opponent's: training-time information, allowed: the correction only has to
          average to zero over the deciding player's own sampled action) and embeddings of both chosen moves (or a switch);
  luck    g . (x - mu), with g [10] coefficients that depend on the same pre-chance information (a second MLP, fitted
          to the one-step TD errors by least squares on a split of its own): a crit's weight differs between positions.
Zero-mean given the state and the deciding player's action whenever mu is the right expectation, so the policy gradient
stays unbiased; the advantage is recomputed with each decision's luck subtracted from its one-step error
(train_selfplay.targets(luck=...)).

Reports on held-out games: the variance of the one-step errors and of the GAE advantages before and after, by |advantage|
band (the top bands carry most of the gradient); the implied signal-to-noise gain of the policy step (~ the variance
ratio, where the advantage noise dominates); the R^2 of the remaining advantage on the events (luck left); and the
unbiasedness check: the correction's mean for each of the 9 action slots (should be ~0 within its standard error).

    python selfplay/py/luck_correction_probe.py sp:/root/work/v2run_b/latest.pt
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import evaluate as evalmod  # noqa: E402
import train_selfplay as ts  # noqa: E402
from luck_diagnostics import EVENTS, event_counts, r2  # noqa: E402

SWITCH = 0  # (the move embedding's index for "a switch / no move": move ids start at 1)


def next_decision(b: dict) -> torch.Tensor:
    """[T, R]: each decision's next decision of the same row within the buffer, or -1."""
    T, R = b["valid"].shape
    nxt = torch.full((T, R), -1, dtype=torch.long, device=b["valid"].device)
    later = torch.full((R,), -1, dtype=torch.long, device=b["valid"].device)
    for t in range(T - 1, -1, -1):
        nxt[t] = later
        later = torch.where(b["valid"][t], torch.full_like(later, t), later)
    return nxt


def collect(model, args, device, seed: int, iterations: int, say) -> list:
    """Per iteration: the decisions with a next decision in the same game, as tensors on the host: own and opponent
    value-token features, both chosen moves, the event counts x, the one-step TD error, and what is needed to recompute
    the GAE advantage with a correction (the buffer's index of each decision)."""
    envs = ts.make_envs(args.games, args.threads or max(1, ts.available_cpus()), seed, args.tables,
                        (args.teams_a, args.teams_b), lanes=2, share_a=args.share_a)
    col = ts.Collector(envs, device, model.cfg.d, args.turns, cfg=model.cfg)
    amp = device.type == "cuda"
    gen = torch.Generator(device=device).manual_seed(seed)
    col.run(model, amp, gen)
    out = []
    for it in range(iterations):
        b = col.run(model, amp, gen)
        T, R = b["valid"].shape
        delta, _ = ts.targets(b, col.boot, 0.0, args.lambda_value)  # (lambda 0: the one-step TD errors)
        adv, _ = ts.targets(b, col.boot, args.lambda_adv, args.lambda_value)
        # every valid decision's value-token output (the recorded state: no recurrence needed)
        feat = torch.zeros(T, R, model.cfg.d, dtype=torch.float16, device=device)
        with torch.no_grad():
            for t in range(T):
                m = b["valid"][t]
                if not bool(m.any()):
                    continue
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                    o = model.step(b["ids"][t][m], b["floats"][t][m].float(), b["events"][t][m], b["n_events"][t][m],
                                   b["legal"][t][m], b["h"][t][m].float(), features=True)
                feat[t][m] = o[3][:, -1].half()
        nxt = next_decision(b)
        sel = b["valid"] & ~b["forced"] & (nxt >= 0)
        t_i, r_i = torch.nonzero(sel, as_tuple=True)
        tn = nxt[t_i, r_i]
        keep = ~b["first"][tn, r_i]  # (the next decision starts a new game: this one's turn ended its game, unseen)
        t_i, r_i, tn = t_i[keep], r_i[keep], tn[keep]
        o_i = r_i ^ 1
        ids = b["ids"].long()

        def move_of(t, r):
            slot = b["action"][t, r].long()
            mv = ids[t, r, 12 + slot.clamp(0, 3)]  # (own_moves[0]: the active's moves, in slot order)
            return torch.where(b["valid"][t, r] & (slot < 4), mv, torch.full_like(mv, SWITCH))

        out.append({
            "t": t_i.cpu(), "r": r_i.cpu(),
            "f_own": feat[t_i, r_i].cpu(), "f_opp": (feat[t_i, o_i] * b["valid"][t_i, o_i, None]).cpu(),
            "opp_valid": b["valid"][t_i, o_i].cpu(),
            "m_own": move_of(t_i, r_i).cpu(), "m_opp": move_of(t_i, o_i).cpu(), "slot": b["action"][t_i, r_i].cpu(),
            "x": event_counts(b["events"][tn, r_i], b["n_events"][tn, r_i]).cpu(),
            "delta": delta[t_i, r_i].float().cpu(), "adv": adv[t_i, r_i].float().cpu(),
            "buffer": {k: v.cpu() for k, v in b.items()}, "boot": {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in col.boot.items()},
        })
        say(f"  iteration {it + 1}/{iterations}: {len(t_i):,} decisions with a next turn in the same game")
    col.close()
    return out


class Expect(nn.Module):
    """mu: the expected event counts given both players' value-token outputs and chosen moves (also used for g, the
    context-dependent coefficients: the same inputs, another output)."""

    def __init__(self, d: int, n_moves: int, n_out: int):
        super().__init__()
        self.emb = nn.Embedding(n_moves + 1, 32)
        self.net = nn.Sequential(nn.LayerNorm(2 * d + 64 + 1), nn.Linear(2 * d + 64 + 1, 512), nn.GELU(),
                                 nn.Linear(512, 512), nn.GELU(), nn.Linear(512, n_out))

    def forward(self, f_own, f_opp, opp_valid, m_own, m_opp):
        x = torch.cat([f_own.float(), f_opp.float(), opp_valid.float()[:, None], self.emb(m_own), self.emb(m_opp)], -1)
        return self.net(x)


def cat(parts: list, key: str) -> torch.Tensor:
    return torch.cat([p[key] for p in parts])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", help="sp:PATH")
    ap.add_argument("--out", default="/root/work/luck_correction_probe")
    ap.add_argument("--games", type=int, default=2048)
    ap.add_argument("--turns", type=int, default=32)
    ap.add_argument("--iterations", type=int, default=6, help="iterations of data for the expectation model and c")
    ap.add_argument("--heldout-iterations", type=int, default=2)
    ap.add_argument("--lambda-adv", type=float, default=0.5)
    ap.add_argument("--lambda-value", type=float, default=0.8)
    ap.add_argument("--steps", type=int, default=4000, help="training steps of the expectation model")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--tables", default=str(REPO / "selfplay" / "data" / "tables"))
    ap.add_argument("--teams-a", default=str(REPO / "selfplay" / "teams" / "superpool" / "gen1ou"))
    ap.add_argument("--teams-b", default=str(REPO / "selfplay" / "data" / "teams" / "hl_05_26" / "gen1ou"))
    ap.add_argument("--share-a", type=float, default=0.7)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    device = torch.device(args.device)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = open(out_dir / "report.txt", "w")

    def say(msg: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        report.write(line + "\n")
        report.flush()

    path = args.checkpoint.partition(":")[2] if args.checkpoint.startswith("sp:") else args.checkpoint
    model = evalmod.load_selfplay(path, device)
    say(f"luck-correction probe of {path}: {args.iterations} + {args.heldout_iterations} iterations of {args.games} games x "
        f"{args.turns} turns (GAE lambda {args.lambda_adv})")
    train = collect(model, args, device, 1, args.iterations, say)
    held = collect(model, args, device, 2, args.heldout_iterations, say)

    # 1. the expectation model: on the first part of the training data (the rest fits c)
    n_iter_mu = max(1, (2 * len(train)) // 3)
    mu_part, c_part = train[:n_iter_mu], train[n_iter_mu:] or train[-1:]
    names = [f"{e} ({s})" for e in EVENTS for s in ("own", "opp")]
    expect = Expect(model.cfg.d, model.cfg.n_moves, len(names)).to(device)
    opt = torch.optim.Adam(expect.parameters(), lr=1e-3)
    D = {k: cat(mu_part, k).to(device) for k in ("f_own", "f_opp", "opp_valid", "m_own", "m_opp", "x")}
    n = len(D["x"])
    g = torch.Generator(device=device).manual_seed(0)
    nm_ = model.cfg.n_moves

    def inputs(P, i):
        return P["f_own"][i], P["f_opp"][i], P["opp_valid"][i], P["m_own"][i].clamp(0, nm_), P["m_opp"][i].clamp(0, nm_)

    # (a slice held back for early stopping: the expectation must be calibrated, not overfit)
    n_val = max(1, n // 10)
    best, best_state = float("inf"), None
    for s in range(1, args.steps + 1):
        i = torch.randint(n_val, n, (4096,), device=device, generator=g)
        loss = ((expect(*inputs(D, i)) - D["x"][i]) ** 2).mean()  # (squared error: its minimizer is the conditional mean)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if s % 200 == 0 or s == args.steps:
            with torch.no_grad():
                iv = torch.arange(n_val, device=device)
                vl = float(((expect(*inputs(D, iv)) - D["x"][iv]) ** 2).mean())
            if vl < best:
                best, best_state = vl, {k: v.clone() for k, v in expect.state_dict().items()}
    expect.load_state_dict(best_state)
    del D

    def residual(parts: list) -> torch.Tensor:
        res = []
        with torch.no_grad():
            for p in parts:
                for j in range(0, len(p["x"]), 65536):
                    sl = slice(j, j + 65536)
                    pred = expect(p["f_own"][sl].to(device), p["f_opp"][sl].to(device), p["opp_valid"][sl].to(device),
                                  p["m_own"][sl].to(device).clamp(0, model.cfg.n_moves), p["m_opp"][sl].to(device).clamp(0, model.cfg.n_moves))
                    res.append((p["x"][sl].to(device) - pred).cpu())
        return torch.cat(res)

    res_c, res_h = residual(c_part), residual(held)
    x_h = cat(held, "x")
    say("== the expectation model (held-out): each event's rate, and the share of its variance the model explains")
    for j, nm in enumerate(names):
        v = float(x_h[:, j].var())
        expl = 1 - float(res_h[:, j].var()) / max(v, 1e-12)
        say(f"  {nm:<16} rate {float(x_h[:, j].mean()):.4f}   explained {expl:+.1%}   residual mean {float(res_h[:, j].mean()):+.5f}")

    # 2. g: context-dependent coefficients, delta ~ g(pre-chance information) . (x - mu), least squares on its own split
    dc = cat(c_part, "delta").to(device)
    G = {k: cat(c_part, k).to(device) for k in ("f_own", "f_opp", "opp_valid", "m_own", "m_opp")}
    rc = res_c.to(device)
    coef = Expect(model.cfg.d, model.cfg.n_moves, len(names)).to(device)
    opt = torch.optim.Adam(coef.parameters(), lr=3e-4)
    n = len(dc)
    n_val = max(1, n // 10)
    best, best_state = float("inf"), None
    for s in range(1, args.steps + 1):
        i = torch.randint(n_val, n, (4096,), device=device, generator=g)
        loss = ((dc[i] - (coef(*inputs(G, i)) * rc[i]).sum(-1)) ** 2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if s % 200 == 0 or s == args.steps:
            with torch.no_grad():
                iv = torch.arange(n_val, device=device)
                vl = float(((dc[iv] - (coef(*inputs(G, iv)) * rc[iv]).sum(-1)) ** 2).mean())
            if vl < best:
                best, best_state = vl, {k: v.clone() for k, v in coef.state_dict().items()}
    coef.load_state_dict(best_state)
    del G
    with torch.no_grad():
        Hh = {k: cat(held, k).to(device) for k in ("f_own", "f_opp", "opp_valid", "m_own", "m_opp")}
        gh = torch.cat([coef(*inputs(Hh, torch.arange(j, min(j + 65536, len(Hh["f_own"])), device=device))).cpu()
                        for j in range(0, len(Hh["f_own"]), 65536)])
        del Hh
    say("== g, the coefficients (mean over held-out decisions, in units of P(win) - P(loss)): "
        + ", ".join(f"{nm} {float(v):+.3f}" for nm, v in zip(names, gh.mean(0))))

    # 3. held-out: the one-step errors and the GAE advantages, before and after
    d_h = cat(held, "delta")
    corr_h = (gh * res_h).sum(-1)
    say(f"== held-out ({len(d_h):,} decisions): one-step TD errors' variance {float(d_h.var()):.5f} -> "
        f"{float((d_h - corr_h).var()):.5f} (x{float((d_h - corr_h).var() / d_h.var()):.3f})")
    A, A2 = [], []
    k = 0
    for p in held:
        b = {kk: v.to(device) for kk, v in p["buffer"].items()}
        boot = {kk: (v.to(device) if torch.is_tensor(v) else v) for kk, v in p["boot"].items()}
        luck = torch.zeros_like(b["valid"], dtype=torch.float32)
        m = len(p["t"])
        luck[p["t"].to(device), p["r"].to(device)] = corr_h[k:k + m].to(device)
        k += m
        a2, _ = ts.targets(b, boot, args.lambda_adv, args.lambda_value, luck=luck)
        A.append(p["adv"])
        A2.append(a2[p["t"].to(device), p["r"].to(device)].float().cpu())
    A, A2 = torch.cat(A), torch.cat(A2)
    order = torch.argsort(A.abs(), descending=True)
    rank = torch.empty_like(order)
    rank[order] = torch.arange(len(A))
    q = rank.float() / len(A)
    say(f"  GAE advantages' variance {float(A.var()):.5f} -> {float(A2.var()):.5f} (x{float(A2.var() / A.var()):.3f}): the policy "
        f"step's signal-to-noise roughly x{float(A.var() / A2.var()):.2f}")
    say(f"  {'band (by the original |A|)':<28} {'variance before':>15} {'after':>9} {'ratio':>7} {'luck R^2 before':>16} {'after':>7}")
    for label, lo, hi in (("top 1%", 0, 0.01), ("top 1-5%", 0.01, 0.05), ("top 5-25%", 0.05, 0.25), ("25-50% (kept)", 0.25, 0.5),
                          ("bottom 50%", 0.5, 1.01)):
        mm = (q >= lo) & (q < hi)
        say(f"  {label:<28} {float((A[mm] ** 2).mean()):15.5f} {float((A2[mm] ** 2).mean()):9.5f} "
            f"{float((A2[mm] ** 2).mean() / (A[mm] ** 2).mean().clamp_min(1e-12)):7.3f} {r2(x_h[mm], A[mm]):16.3f} {r2(x_h[mm], A2[mm]):7.3f}")
    # 4. unbiasedness: the correction's mean per action slot (must be ~0: it may not favor any action)
    slot = cat(held, "slot")
    # (a shift common to every action does not bias the policy gradient: only differences between actions can)
    overall = float(corr_h.mean())
    say(f"== unbiasedness: the correction's overall mean {overall:+.5f} (common to every action: harmless); its mean by "
        f"the deciding player's action slot (0-3 moves, 4-8 switches) minus the overall mean, +- 2 s.e.")
    worst = 0.0
    for a in range(9):
        mm = slot == a
        if int(mm.sum()) < 100:
            continue
        dev = float(corr_h[mm].mean()) - overall
        se = float(corr_h[mm].std() / mm.sum().sqrt())
        worst = max(worst, abs(dev) / max(se, 1e-12))
        say(f"  slot {a}: {int(mm.sum()):>8,} decisions   {dev:+.5f} +- {2 * se:.5f}")
    say(f"  largest |deviation| / s.e.: {worst:.1f} (below ~3: no detectable bias between actions)")
    report.close()


if __name__ == "__main__":
    main()
