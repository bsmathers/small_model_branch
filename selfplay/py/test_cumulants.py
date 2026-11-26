"""Correctness tests of the K cumulant targets on real self-play games (CPU, v1's final weights):
  - over every game played completely within the data, the per-decision cumulants recovered from the returns
    (c_t = G_t - gamma * G_next) add up to what the board says: the loser loses all 6 Pokemon and all its HP, the winner's
    opponent likewise; statuses gained add up to the change in statused Pokemon;
  - the bootstrap: a running game's last decision's return uses the next decision's prediction;
  - nearly every decision has a known target.

    python test_cumulants.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evaluate as ev  # noqa: E402
import train_selfplay as ts  # noqa: E402
from model import CUM_GAMMAS, Config, SelfPlayModel, board_quantities  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TABLES = os.path.join(ROOT, "selfplay", "data", "tables")
TEAMS = (os.path.join(ROOT, "duel", "teamset"), os.path.join(ROOT, "selfplay", "data", "teams", "hl_05_26", "gen1ou"))
MODEL = os.path.join(ROOT, "selfplay", "models", "selfplay_v1.pt")


def main():
    torch.manual_seed(0)
    dev = torch.device("cpu")
    base = ev.load_selfplay(MODEL, dev)
    model = SelfPlayModel(Config(**{**base.cfg.__dict__, "cumulants": True}))
    missing, unexpected = model.load_state_dict(base.state_dict(), strict=False)
    assert not unexpected and all(k.startswith("cumulant.") for k in missing), (missing, unexpected)
    # (a known, non-zero prediction, so the bootstrap is visible: returns = 0.5 + 0.25 * net(x))
    model.cumulant.mean.fill_(0.5)
    model.cumulant.scale.fill_(0.25)
    model.eval()
    v2 = ts.V2Options(cumulant_weight=1.0)
    envs = ts.make_envs(64, 6, 9, TABLES, TEAMS, lanes=2)
    col = ts.Collector(envs, dev, model.cfg.d, 160, v2=v2, cfg=model.cfg)
    b = col.run(model, False, torch.Generator().manual_seed(0))
    G, ok = ts.cumulant_targets(b, col.boot)
    T, R = b["valid"].shape
    k = len(CUM_GAMMAS)
    gam = torch.tensor(CUM_GAMMAS).repeat_interleave(6)
    q = board_quantities(b["ids"], b["floats"])
    known = float(ok.sum() / b["valid"].sum())
    print(f"{int(b['valid'].sum()):,} decisions, {known:.1%} with a known target")
    assert known > 0.97
    # the board quantities: HP within 0-6, Pokemon left within 0-6; faints never negative, at most 2 per decision (Explosion)
    v = b["valid"]
    assert float(q[v][:, [0, 3]].min()) >= 0 and float(q[v][:, [0, 3]].max()) <= 6.001
    assert float(q[v][:, [1, 4]].min()) >= 0 and float(q[v][:, [1, 4]].max()) <= 6
    faints = []
    for r in range(R):
        tr = [t for t in range(T) if v[t, r]]
        for i, t in enumerate(tr[:-1]):
            u = tr[i + 1]
            if any(bool(b["ended"][x, r // 2]) for x in range(t, u)):
                continue
            faints.append(q[t, r, [1, 4]] - q[u, r, [1, 4]])
    faints = torch.stack(faints)
    print(f"faints per decision: min {float(faints.min()):.0f}, max {float(faints.max()):.0f}, mean {faints.mean(0).tolist()}")
    assert float(faints.min()) >= 0 and float(faints.max()) <= 2
    games = 0
    worst = 0.0
    boot_checked = 0
    for r in range(R):
        g = r // 2
        ts_ = [t for t in range(T) if b["valid"][t, r]]
        # split into games: a decision with `first` starts one; a game ends at the step where b["ended"][t, g]
        ends = [t for t in range(T) if b["ended"][t, g]]
        start = None
        for i, t in enumerate(ts_):
            if b["first"][t, r]:
                start = i
            nxt = ts_[i + 1] if i + 1 < len(ts_) else None
            end_here = [e for e in ends if e >= t and (nxt is None or e < nxt)]
            if nxt is None and not end_here and bool(col.boot["valid"][r]) and not bool(col.boot["first"][r]):
                # the bootstrap: G_t = c(t -> boot) + gamma * predicted returns at the boot decision
                c = (q[t, r] - col.boot["q"][r]) * torch.tensor([1, 1, -1, 1, 1, -1.0])
                want = c.repeat(k) + gam * col.boot["cum"][r]
                assert torch.allclose(G[t, r], want, atol=1e-4), (G[t, r], want)
                boot_checked += 1
            if not end_here or start is None:
                continue
            seg = ts_[start:i + 1]
            # c_t from the returns: G_t - gamma * G_next (G after the end is 0)
            cs = []
            for j, u in enumerate(seg):
                gn = G[seg[j + 1], r] if j + 1 < len(seg) else torch.zeros(6 * k)
                cs.append((G[u, r] - gam * gn)[:6])  # (the first discount's block: the cumulants themselves)
                cs2 = (G[u, r] - gam * gn)[6:]
                assert torch.allclose(cs[-1], cs2, atol=1e-3), (cs[-1], cs2)  # (both discounts: the same cumulants)
            tot = torch.stack(cs).sum(0)
            o = int(b["outcome"][end_here[0], g])
            mine = o if r % 2 == 0 else -o
            q0 = q[seg[0], r]
            if mine == -1:  # (lost: every own Pokemon fainted, all its HP gone; statuses gained = 0 - statused at start)
                want = torch.tensor([q0[0], q0[1], -q0[2]])
                diff = (tot[:3] - want).abs().max()
            elif mine == 1:
                want = torch.tensor([q0[3], q0[4], -q0[5]])
                diff = (tot[3:6] - want).abs().max()
            else:
                continue
            worst = max(worst, float(diff))
            assert q0[1] == 6 and q0[4] == 6, q0  # (a game's first decision: 6 Pokemon each)
            games += 1
            start = None
    print(f"{games} complete games: the loser's side's cumulants add up to its whole team and HP (worst error {worst:.4f}); "
          f"{boot_checked} bootstrap returns checked")
    assert games > 20 and worst < 0.02 and boot_checked > 10
    # standardization and the loss term
    for key in ("cum_t", "cum_ok"):
        assert key in b
    model.cumulant.scale.zero_()
    stats = ts.set_cumulant_targets(b, col.boot, (model,))
    z = b["cum_t"].float()[b["cum_ok"]]
    print(f"standardized targets: mean {z.mean(0).abs().max():.3f} (max |mean|), std {z.std(0).min():.2f}-{z.std(0).max():.2f}; "
          f"scale {model.cumulant.scale.numpy().round(3).tolist()}")
    assert z.mean(0).abs().max() < 0.05 and (z.std(0) - 1).abs().max() < 0.05
    print("cumulant tests passed")


if __name__ == "__main__":
    main()
