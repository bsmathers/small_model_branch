"""How much of the advantage is luck? For a self-play checkpoint: plays fresh games, computes the training's advantages, and
reads the battle-log events of the turn right after each decision (the events the player sees at its next decision) for
chance events: critical hits, misses, full paralysis / flinch / freeze / sleep / partial trapping ("cant"), status
inflicted (paralysis, freeze, burn, sleep, poison: often a secondary effect or an accuracy roll), and waking or thawing.

Each event is counted from the deciding player's side (side 1 in its log = itself, 2 = the opponent). A luck score per
decision: events that help the player minus events that hurt it, with each event type's direction taken from the data
(the mean advantage when it happens), so the score does not depend on the log's conventions (e.g. whether a crit row names
the attacker or the target). Reports, by |advantage| band (top 1%, top 5%, ...):
  - the share of decisions with any chance event next turn;
  - how often the luck score's sign matches the advantage's sign (50% = unrelated);
  - the share of the advantage's variance a linear fit on the event counts explains (R^2), overall and within each band.
Not covered: damage rolls (not in the log as such) and the turn that ends a game (no next decision): both add luck that this
cannot see, so the luck share is a lower bound.

    python selfplay/py/luck_diagnostics.py sp:/root/work/selfplay/run/ema_4700.pt
"""
from __future__ import annotations

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evaluate as evalmod  # noqa: E402
import train_selfplay as ts  # noqa: E402
from cpus import available_cpus  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
# the engine's protocol ArgType values (selfplay/zig/src/protocol_enums.zig) and Cant reasons (+1 in the row)
K_CANT, K_STATUS, K_CURE, K_MISS, K_LASTMISS, K_CRIT = 5, 12, 13, 17, 2, 26
CANT_LUCK = {1: "asleep", 2: "frozen", 3: "fully paralysed", 4: "trapped (bound)", 5: "flinched"}  # (Sleep, Freeze, Paralysis, Bound, Flinch)
EVENTS = ["crit", "miss", "cant", "status", "cure"]


def event_counts(ev: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
    """ev [N, E, 12] uint8, n [N] -> counts [N, 10]: for each event type, (on own side, on the opponent's side)."""
    ev = ev.long()
    pos = torch.arange(ev.shape[1], device=ev.device)[None, :] < n.long()[:, None]
    kind, side, reason = ev[..., 0], ev[..., 1], ev[..., 8]
    is_ = {
        "crit": kind == K_CRIT,
        "miss": (kind == K_MISS) | (kind == K_LASTMISS),
        "cant": (kind == K_CANT) & torch.isin(reason, torch.tensor(list(CANT_LUCK), device=ev.device)),
        "status": kind == K_STATUS,
        "cure": kind == K_CURE,
    }
    cols = []
    for name in EVENTS:
        m = is_[name] & pos
        cols += [(m & (side == 1)).sum(-1), (m & (side == 2)).sum(-1)]
    return torch.stack(cols, -1).float()


def r2(x: torch.Tensor, y: torch.Tensor) -> float:
    """The share of y's variance a least-squares fit on x (with an intercept) explains."""
    if len(y) < x.shape[1] + 5:
        return float("nan")
    X = torch.cat([x, torch.ones(len(x), 1, device=x.device)], 1).double()
    sol = torch.linalg.lstsq(X, y.double()[:, None]).solution
    res = y.double() - (X @ sol).squeeze(1)
    return float(1 - res.var() / y.double().var().clamp_min(1e-30))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", help="sp:PATH")
    ap.add_argument("--games", type=int, default=2048)
    ap.add_argument("--turns", type=int, default=32)
    ap.add_argument("--iterations", type=int, default=4, help="iterations of data (after --warmup-iterations)")
    ap.add_argument("--warmup-iterations", type=int, default=2)
    ap.add_argument("--lambda-adv", type=float, default=0.5)
    ap.add_argument("--lambda-value", type=float, default=0.8)
    ap.add_argument("--threads", type=int, default=0, help="environment threads (0: half the CPUs, next to a running training)")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--tables", default=os.path.join(REPO, "selfplay", "data", "tables"))
    ap.add_argument("--teams-a", default=os.path.join(REPO, "duel", "teamset"))
    ap.add_argument("--teams-b", default=os.path.join(REPO, "selfplay", "data", "teams", "hl_05_26", "gen1ou"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    device = torch.device(args.device)
    path = args.checkpoint.split(":", 1)[1] if args.checkpoint.startswith("sp:") else args.checkpoint
    model = evalmod.load_selfplay(path, device)
    threads = args.threads or max(1, available_cpus() // 2)
    envs = ts.make_envs(args.games, threads, args.seed, args.tables, (args.teams_a, args.teams_b), lanes=2)
    col = ts.Collector(envs, device, model.cfg.d, args.turns)
    amp = device.type == "cuda"
    gen = torch.Generator(device=device).manual_seed(args.seed)
    for _ in range(args.warmup_iterations):
        col.run(model, amp, gen)
    A_all, F_all = [], []
    for _ in range(args.iterations):
        b = col.run(model, amp, gen)
        adv, _ = ts.targets(b, col.boot, args.lambda_adv, args.lambda_value)
        T, R = b["valid"].shape
        # each decision's next decision of the same row in the same game, within this iteration (-1: none)
        nxt = torch.full((T, R), -1, dtype=torch.long, device=device)
        later = torch.full((R,), -1, dtype=torch.long, device=device)
        for t in range(T - 1, -1, -1):
            nxt[t] = later
            v = b["valid"][t]
            later = torch.where(v, torch.full_like(later, t), later)
        sel = b["valid"] & ~b["forced"] & (nxt >= 0)
        t_idx, r_idx = torch.nonzero(sel, as_tuple=True)
        tn = nxt[t_idx, r_idx]
        keep = ~b["first"][tn, r_idx]  # (a next decision that starts a new game: the decision ended its game)
        t_idx, r_idx, tn = t_idx[keep], r_idx[keep], tn[keep]
        F_all.append(event_counts(b["events"][tn, r_idx], b["n_events"][tn, r_idx]))
        A_all.append(adv[t_idx, r_idx].float())
    col.close()
    A, F = torch.cat(A_all), torch.cat(F_all)
    N = len(A)
    names = [f"{e} ({s})" for e in EVENTS for s in ("own side", "opponent's side")]
    print(f"{os.path.basename(path)}: {N:,} decisions with a next turn in the same game "
          f"({args.iterations} iterations of {args.games} games x {args.turns} turns)")
    # each event type's direction from the data: the sign of the mean advantage when it happens
    print("\nchance events in the next turn (counted from the deciding player's side):")
    print(f"  {'event':28s} {'share of decisions':>18s} {'mean advantage when it happens':>31s}")
    direction = torch.zeros(F.shape[1], device=A.device)
    for j, name in enumerate(names):
        has = F[:, j] > 0
        share = float(has.float().mean())
        mean_a = float(A[has].mean()) if has.any() else float("nan")
        direction[j] = 0.0 if not has.any() else (1.0 if mean_a > 0 else -1.0)
        print(f"  {name:28s} {100 * share:17.2f}% {mean_a:+31.4f}")
    print(f"  {'(all decisions)':28s} {'':18s} {float(A.mean()):+31.4f}")
    luck = (F * direction).sum(-1)
    absA = A.abs()
    order = torch.argsort(absA, descending=True)
    rank = torch.empty_like(order)
    rank[order] = torch.arange(N, device=A.device)
    q = rank.float() / N  # (0 = the largest |A|)
    bands = [("top 1%", 0.0, 0.01), ("top 1-5%", 0.01, 0.05), ("top 5-25%", 0.05, 0.25), ("25-50%", 0.25, 0.50),
             ("bottom 50%", 0.50, 1.01)]
    print(f"\nby |advantage| (the training keeps the top 50%; the paper's filter, the top 25%):")
    print(f"  {'band':11s} {'mean |A|':>9s} {'any chance event':>17s} {'luck sign = A sign':>19s} {'R^2 of A on events':>19s}")
    for label, lo, hi in bands:
        m = (q >= lo) & (q < hi)
        has = F[m].sum(-1) > 0
        nz = m & (luck != 0)
        agree = float(((torch.sign(luck[nz]) == torch.sign(A[nz])).float().mean())) if nz.any() else float("nan")
        print(f"  {label:11s} {float(absA[m].mean()):9.4f} {100 * float(has.float().mean()):16.1f}% {100 * agree:18.1f}% "
              f"{r2(F[m], A[m]):19.3f}")
    print(f"  {'all':11s} {float(absA.mean()):9.4f} {100 * float((F.sum(-1) > 0).float().mean()):16.1f}% "
          f"{100 * float((torch.sign(luck[luck != 0]) == torch.sign(A[luck != 0])).float().mean()):18.1f}% {r2(F, A):19.3f}")
    top5 = q < 0.05
    print(f"\nthe top 5%: {100 * float((F[top5].sum(-1) > 0).float().mean()):.1f}% had a chance event in the next turn "
          f"(all decisions: {100 * float((F.sum(-1) > 0).float().mean()):.1f}%). Damage rolls and game-ending turns are not "
          f"counted, so the true luck share is higher than these figures.")


if __name__ == "__main__":
    main()
