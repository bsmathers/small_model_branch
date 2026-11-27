"""luck.py and targets(luck=...): cheap checks (CPU, ~30 s). The real collector's re-runs: test_luck_collector.py.

1. targets(luck=...) on test_targets.py's hand-worked game: a luck c at one decision lowers that decision's advantage by c
   and each earlier decision of the same row by lambda^k c; the other row and the outcome targets are unchanged.
2. LuckCorrector on synthetic decisions where the truth is known: events x ~ Bernoulli(p(ctx)), the re-runs' mean xbar of
   K = 4 independent draws, one-step errors delta = signal(own move) + coef(ctx) . (x - p(ctx)) + noise. Fitted online
   (out of sample, as in training): the correction removes a large share of the variance, has mean ~0 for every move
   (no bias between actions, by construction), and keeps each move's advantage.
3. g deliberately wrong (random, unfitted): the correction is still unbiased between moves (it only fails to help), and
   the gate does not apply it.
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_selfplay import targets  # noqa: E402
import luck as luckmod  # noqa: E402

# 1. targets with luck
T, R = 4, 2
b = {
    "valid": torch.tensor([[1, 1], [1, 1], [1, 1], [0, 0]], dtype=torch.bool),
    "probs": torch.tensor([[0.5, 0.5, 0.0]]).repeat(T, R, 1),
    "ended": torch.tensor([[0], [0], [1], [0]], dtype=torch.bool),
    "outcome": torch.tensor([[0], [0], [1], [0]], dtype=torch.int8),
}
boot = {"valid": torch.zeros(R, dtype=torch.bool), "first": torch.zeros(R, dtype=torch.bool), "probs": torch.zeros(R, 3)}
adv0, tgt0 = targets(b, boot, 0.5, 0.8)
luck = torch.zeros(T, R)
luck[1, 0] = 0.2
adv1, tgt1 = targets(b, boot, 0.5, 0.8, luck=luck)
want = adv0.clone()
want[1, 0] -= 0.2
want[0, 0] -= 0.5 * 0.2
assert torch.allclose(adv1, want), (adv1, want)
assert torch.equal(tgt1, tgt0)
assert torch.equal(targets(b, boot, 0.5, 0.8, luck=torch.zeros(T, R))[0], adv0)
print("targets(luck=...): ok (the decision -c, earlier ones -lambda^k c, the other row and the value targets unchanged)")

# 2. the corrector on synthetic data
torch.manual_seed(0)
d, n_moves, E, K = 8, 5, luckmod.N_OUT, 4
W = torch.randn(d, E) * 0.8
Wc = torch.randn(d, E) * 0.15
move_eff = torch.randn(n_moves + 1, E) * 0.5
SIGNAL = torch.tensor([0.0, 0.0, 0.05, -0.03, 0.0, 0.02])  # (the own move's true advantage: what must survive)


def batch(n):
    f_own, f_opp = torch.randn(n, d), torch.randn(n, d)
    m_own, m_opp = torch.randint(0, n_moves + 1, (n,)), torch.randint(0, n_moves + 1, (n,))
    p = torch.sigmoid(f_own @ W + 0.5 * f_opp @ W + move_eff[m_own] - 2.0)
    x = torch.bernoulli(p)
    xbar = torch.bernoulli(p[:, None, :].expand(n, K, E)).mean(1)  # (the re-runs: same expectation, independent)
    coef = 0.2 + f_own @ Wc  # (the luck's weight depends on the position)
    delta = SIGNAL[m_own] + (coef * (x - p)).sum(-1) + 0.05 * torch.randn(n)
    D = {"t": torch.arange(n), "r": torch.zeros(n, dtype=torch.long), "x": x, "xbar": xbar,
         "ctx": {"f_own": f_own.half(), "f_opp": f_opp.half(), "opp_valid": torch.ones(n, dtype=torch.bool), "m_own": m_own,
                 "m_opp": m_opp}}
    return D, delta[:, None]


def check(c, dl, D, label, z_max=3.5):
    worst = 0.0
    for m in range(n_moves + 1):
        mm = D["ctx"]["m_own"] == m
        dev_m = float(c[mm].mean() - c.mean())
        se = float(c[mm].std() / mm.sum().sqrt())
        worst = max(worst, abs(dev_m) / se)
        true = float(SIGNAL[m] - SIGNAL[D["ctx"]["m_own"]].mean())
        after = float((dl - c)[mm].mean() - (dl - c).mean())
        se_after = float((dl - c)[mm].std() / mm.sum().sqrt())
        assert abs(after - true) < 4 * se_after + 1e-4, (label, m, after, true, se_after)
    assert worst < z_max, (label, worst)
    return worst


corr = luckmod.LuckCorrector(d, n_moves, torch.device("cpu"), warmup=2, seed=0)
ratios = []
for it in range(60):
    D, delta = batch(20000)
    lk, st = corr.correct(delta, D)
    if it < 2:
        assert lk is None and "ratio" not in st, st  # (warm-up: fitting only)
    else:
        ratios.append(st["ratio"])
    corr.fit(delta, D)
print("one-step errors' variance ratio on new (unseen) iterations 3, 10, 30, 60: " + ", ".join(f"{ratios[i]:.3f}" for i in (0, 7, 27, -1)))
D, delta = batch(60000)
lk, st = corr.correct(delta, D)
assert lk is not None, st
assert st["ratio"] < 0.5, st
worst = check(lk[:, 0], delta[:, 0], D, "fitted")
print(f"corrector: ok (held out: variance x{st['ratio']:.3f}; largest per-move mean {worst:.1f} s.e. (monitor: "
      f"{st['bias_z']:.1f}); every move's advantage within 4 s.e. of the truth)")

# 3. a wrong g: still unbiased, and not applied
bad = luckmod.LuckCorrector(d, n_moves, torch.device("cpu"), warmup=0, seed=5)
with torch.no_grad():
    for prm in bad.g.parameters():
        prm.mul_(20.0)
D, delta = batch(60000)
c = (bad._coef(D["ctx"], 60000) * (D["x"] - D["xbar"])).sum(-1)
worst = check(c, delta[:, 0], D, "random g")
lk, st = bad.correct(delta, D)
assert lk is None and st["ratio"] > 1, st
print(f"wrong g: ok (still unbiased between moves: largest {worst:.1f} s.e.; variance x{st['ratio']:.1f}: not applied)")
