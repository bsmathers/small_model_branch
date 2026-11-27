"""The luck correction's re-runs against the real engine (cheap: 128 games x 40 steps, CPU, seconds).

1. Alignment: a turn re-run with the game's own dice (seed 0) gives exactly the chance events the real step then shows
   the player at its next decision (the re-run and the real turn are the same step, and the events are read the same way).
2. Expectation: over the decisions, the re-runs' mean events (fresh dice) match the real turns' events (the mean of
   x - xbar is ~0 for every event type, and for every own action slot): xbar is an unbiased stand-in for E[x].
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import EVENT_CAP  # noqa: E402
from pkrl import Env  # noqa: E402
import luck as luckmod  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
G, K, STEPS = 128, 4, 40
env = Env(G, 4, 7, f"{REPO}/selfplay/data/tables", (f"{REPO}/selfplay/teams/superpool/gen1ou",
                                                     f"{REPO}/selfplay/data/teams/hl_05_26/gen1ou"), share_a=0.7)
obs = env.reset()
gen = torch.Generator().manual_seed(0)
same = total = 0
diffs, slots = [], []
for step in range(STEPS):
    valid = obs["valid"].bool()
    legal = obs["legal"].float()
    legal[~valid, 0] = 1
    act = torch.multinomial(legal, 1, generator=gen).squeeze(1)
    rows = torch.nonzero(valid).squeeze(1)
    n = rows.numel()
    a = act.long()
    # the re-run with the game's own dice, and K with fresh dice
    own = env.branch(rows // 2, rows % 2, a[rows], a[rows ^ 1], torch.zeros(n, dtype=torch.long))
    own_ok = own["valid"][:n].bool() & ~own["ended"][:n].bool()
    x_own = luckmod.event_counts(own["events"][:n], own["n_events"][:n]).clone()
    rr = rows.repeat_interleave(K)
    fr = env.branch(rr // 2, rr % 2, a[rr], a[rr ^ 1], torch.randint(1, 2**62, (rr.numel(),), generator=gen))
    m = rr.numel()
    ok = fr["valid"][:m].bool() & ~fr["ended"][:m].bool() & (fr["n_events"][:m].long() <= EVENT_CAP)
    xs = luckmod.event_counts(fr["events"][:m], fr["n_events"][:m]) * ok[:, None]
    nb = ok.view(-1, K).sum(1)
    xbar = xs.view(-1, K, luckmod.N_OUT).sum(1) / nb.clamp_min(1)[:, None]
    obs = env.step(act.to(torch.uint8))
    # the real turn, where the player decides again at the very next step
    nv = obs["valid"].bool()[rows] & ~obs["first"].bool()[rows] & (obs["n_events"][rows].long() <= EVENT_CAP)
    x_real = luckmod.event_counts(obs["events"][rows], obs["n_events"][rows])
    chk = nv & own_ok
    total += int(chk.sum())
    same += int((x_real[chk] == x_own[chk]).all(-1).sum())
    use = nv & (nb > 0)
    diffs.append(x_real[use] - xbar[use])
    slots.append(a[rows][use])
assert total > 1000, total
print(f"alignment: the re-run with the game's own dice matched the real turn's events in {same:,} of {total:,} decisions")
assert same == total, (same, total)
dx = torch.cat(diffs)
sl = torch.cat(slots)
z = dx.mean(0) / (dx.std(0) / len(dx) ** 0.5).clamp_min(1e-9)
names = [f"{e} ({s})" for e in luckmod.EVENTS for s in ("own", "opp")]
print(f"expectation over {len(dx):,} decisions: mean(x - xbar) / s.e. per event: "
      + ", ".join(f"{nm} {float(v):+.1f}" for nm, v in zip(names, z)))
assert float(z.abs().max()) < 4.0, z
worst = 0.0
for s in range(9):
    mm = sl == s
    if int(mm.sum()) < 200:
        continue
    zs = dx[mm].mean(0) / (dx[mm].std(0) / int(mm.sum()) ** 0.5).clamp_min(1e-9)
    worst = max(worst, float(zs.abs().max()))
print(f"  by own action slot: largest |mean| {worst:.1f} s.e. (over 9 slots x 10 events)")
assert worst < 4.5, worst
env.close()
print("luck re-runs: ok")
