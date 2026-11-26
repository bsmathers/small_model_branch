"""Tests of V, the new value head (model.Config.new_value_head: a fresh LayerNorm -> 3 x 512 -> 3 in place of v1's):
  - v1's weights load into everything else; the new head is fresh;
  - catching up: on frozen v1 features of real decisions, at the GPU run's per-step learning rate and batch, how many
    steps the fresh head needs to reach v1's own head's value loss (this sets --value-warmup / --warmup-lr-mult);
  - a value warm-up in the trainer moves nothing but the new head (the policy is unchanged), and its value loss falls.

    python test_value_branch.py
"""
import os
import re
import subprocess
import sys

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import evaluate as ev  # noqa: E402
import train_selfplay as ts  # noqa: E402
from model import Config, SelfPlayModel  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
TABLES = os.path.join(ROOT, "selfplay", "data", "tables")
TEAMS = (os.path.join(ROOT, "duel", "teamset"), os.path.join(ROOT, "selfplay", "data", "teams", "hl_05_26", "gen1ou"))
MODEL = os.path.join(ROOT, "selfplay", "models", "selfplay_v1.pt")


def main(work):
    torch.manual_seed(0)
    dev = torch.device("cpu")
    base = ev.load_selfplay(MODEL, dev)
    model = SelfPlayModel(Config(**{**base.cfg.__dict__, "new_value_head": True}))
    own = model.state_dict()
    w = {k: v for k, v in base.state_dict().items() if not (k.startswith("value_head.") and own[k].shape != v.shape)}
    missing, unexpected = model.load_state_dict(w, strict=False)
    assert not unexpected and missing and all(k.startswith("value_head.") for k in missing), (missing, unexpected)
    print(f"v1's weights loaded into all but the new value head ({len(missing)} tensors, "
          f"{sum(p.numel() for p in model.value_head.parameters()):,} parameters)")
    # catching up on frozen features
    envs = ts.make_envs(256, 6, 9, TABLES, TEAMS, lanes=1)
    col = ts.Collector(envs, dev, base.cfg.d, 48, cfg=base.cfg)
    b = col.run(base, False, torch.Generator().manual_seed(0))
    _, tgt = ts.targets(b, col.boot, 0.5, 0.8)
    v = b["valid"]
    X, Y = [], []
    with torch.no_grad():
        for t in range(v.shape[0]):
            m = v[t]
            out = base.step(b["ids"][t][m], b["floats"][t][m].float(), b["events"][t][m], b["n_events"][t][m], b["legal"][t][m],
                            torch.where(b["first"][t][m][:, None], 0.0, b["h"][t][m].float()), features=True)
            X.append(out[3][:, -1]); Y.append(tgt[t][m])
    X, Y = torch.cat(X), torch.cat(Y)
    n = X.shape[0]
    perm = torch.randperm(n)
    tr, te = perm[: n * 4 // 5], perm[n * 4 // 5:]
    ce = lambda head, idx: float(-(Y[idx] * F.log_softmax(head(X[idx]), -1)).sum(-1).mean())  # noqa: E731
    with torch.no_grad():
        v1_ce = ce(base.value_head, te)
    # (the GPU run: 24,576 decisions per step, learning rate 5e-5 at the schedule's ceiling with --lr-scale 0.5; 6 steps per
    # iteration)
    for mult in (1, 10):
        torch.manual_seed(1)
        head = SelfPlayModel(Config(**{**base.cfg.__dict__, "new_value_head": True})).value_head
        opt = torch.optim.Adam(head.parameters(), lr=5e-5 * mult)
        reached = None
        for step in range(1, 601):
            idx = tr[torch.randint(0, len(tr), (min(len(tr), 8192),))]
            opt.zero_grad()
            (-(Y[idx] * F.log_softmax(head(X[idx]), -1)).sum(-1).mean()).backward()
            opt.step()
            if step % 30 == 0:
                with torch.no_grad():
                    c = ce(head, te)
                if reached is None and c <= v1_ce + 0.005:
                    reached = step
        with torch.no_grad():
            end = ce(head, te)
        print(f"  learning rate x{mult}: held-out value loss after 600 steps {end:.4f} (v1's head {v1_ce:.4f}); within 0.005 "
              f"of v1's after {reached if reached else '>600'} steps (~{(reached or 600) / 6:.0f} iterations at 6 steps each)")
    # the trainer's value warm-up: 3 iterations, nothing but the new head moves; its value loss falls
    out = os.path.join(work, "vwarm")
    flags = ("--games 64 --turns 16 --batch-chunks 16 --start-iteration 307 --value-all --device cpu --threads 6 "
             "--eval-opponent none --eval-every 0 --eval-minutes 0 --new-value-head --value-warmup 3 --warmup-lr-mult 10 "
             "--iterations 3 --compile off").split()
    r = subprocess.run([sys.executable, os.path.join(HERE, "train_selfplay.py"), out, "--init", MODEL] + flags,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    ces = [float(x) for x in re.findall(r"value CE ([0-9.]+)", open(os.path.join(out, "log.txt")).read())]
    ck = torch.load(os.path.join(out, "latest.pt"), map_location="cpu", weights_only=False)
    moved = [k for k, x in ck["model"].items() if not k.startswith("value_head.") and not torch.equal(x, base.state_dict()[k])]
    print(f"value warm-up, 3 iterations: value CE per iteration {ces}; weights moved outside the new head: {len(moved)}")
    assert not moved and len(ces) == 3 and ces[-1] < ces[0]
    print("new value head tests passed")


if __name__ == "__main__":
    import tempfile
    main(sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp(prefix="value_head_test_"))
