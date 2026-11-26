"""Tests of V, the bigger value head (model.Config.value_branch: v1's head plus a residual branch, its last layer zero):
  - from v1's weights, every output equals v1's exactly (policy, value, next state);
  - the branch gets a gradient, and trained alone on a batch of real decisions' outcome targets it lowers the value loss.

    python test_value_branch.py
"""
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evaluate as ev  # noqa: E402
import train_selfplay as ts  # noqa: E402
from model import Config, SelfPlayModel  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TABLES = os.path.join(ROOT, "selfplay", "data", "tables")
TEAMS = (os.path.join(ROOT, "duel", "teamset"), os.path.join(ROOT, "selfplay", "data", "teams", "hl_05_26", "gen1ou"))
MODEL = os.path.join(ROOT, "selfplay", "models", "selfplay_v1.pt")


def main():
    torch.manual_seed(0)
    dev = torch.device("cpu")
    base = ev.load_selfplay(MODEL, dev)
    model = SelfPlayModel(Config(**{**base.cfg.__dict__, "value_branch": True}))
    missing, unexpected = model.load_state_dict(base.state_dict(), strict=False)
    assert not unexpected and all(k.startswith("value_branch.") for k in missing), (missing, unexpected)
    envs = ts.make_envs(128, 6, 9, TABLES, TEAMS, lanes=1)
    col = ts.Collector(envs, dev, base.cfg.d, 48, cfg=base.cfg)
    b = col.run(base, False, torch.Generator().manual_seed(0))
    _, tgt = ts.targets(b, col.boot, 0.5, 0.8)
    v = b["valid"]
    rows = [(t, v[t]) for t in range(v.shape[0])]
    def batch(t, m):
        return (b["ids"][t][m], b["floats"][t][m].float(), b["events"][t][m], b["n_events"][t][m], b["legal"][t][m],
                torch.where(b["first"][t][m][:, None], 0.0, b["h"][t][m].float()))
    with torch.no_grad():
        same = True
        for t, m in rows[:10]:
            o1, o2 = base.step(*batch(t, m)), model.step(*batch(t, m))
            same &= all(torch.equal(a.nan_to_num(), c.nan_to_num()) for a, c in zip(o1, o2))
    print(f"from v1's weights: outputs identical to v1 on 10 steps of real decisions: {same}")
    assert same
    # the value token's outputs, fixed (the network frozen): only the branch trains, on the outcome targets
    with torch.no_grad():
        X, Y = [], []
        for t, m in rows:
            out = model.step(*batch(t, m), features=True)
            X.append(out[3][:, -1]); Y.append(tgt[t][m])
        X, Y = torch.cat(X), torch.cat(Y)
    n = X.shape[0]
    perm = torch.randperm(n)
    tr, te = perm[: n * 3 // 4], perm[n * 3 // 4:]
    def loss(idx):
        logits = model.value_head(X[idx]) + model.value_branch(X[idx])
        return -(Y[idx] * F.log_softmax(logits, -1)).sum(-1).mean()
    l0 = float(loss(te))
    loss(tr[:256]).backward()
    g_last = float(model.value_branch[-1].weight.grad.abs().sum())
    opt = torch.optim.Adam(model.value_branch.parameters(), lr=3e-4)
    for _ in range(300):
        opt.zero_grad()
        loss(tr[torch.randint(0, len(tr), (512,))]).backward()
        opt.step()
    l1 = float(loss(te))
    print(f"{n:,} decisions: gradient on the branch's last layer {g_last:.3g}; held-out value loss v1 {l0:.4f} -> with the "
          f"trained branch {l1:.4f}")
    assert g_last > 0 and l1 < l0
    print("value branch tests passed")


if __name__ == "__main__":
    main()
