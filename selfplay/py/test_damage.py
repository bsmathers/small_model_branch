"""Correctness tests of the damage matrix (M; env.zig floats[175:], rnative.damageMatrix / gen1Damage):
  - the formula equals Showdown's gen1 getDamage (top roll, no crit) on 6,000 random cases (testdata/, from
    showdown_damage.js): boosts, burn, paralysis, sleep, Reflect, Light Screen, the fixed-damage, OHKO and multi-hit moves;
  - in real games: fractions of max HP in [0, 1], and nothing where a Pokemon is missing, unrevealed or fainted or where
    there is no (revealed) move;
  - a v1 model with the new inputs (zero-initialized) gives exactly v1's outputs, and they get a gradient.

    python test_damage.py
"""
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evaluate as ev  # noqa: E402
import train_selfplay as ts  # noqa: E402
from model import BOARD_FLOATS, DAMAGE_FLOATS, EXTRA_FLOATS, Config, SelfPlayModel  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
TABLES = os.path.join(ROOT, "selfplay", "data", "tables")
TEAMS = (os.path.join(ROOT, "duel", "teamset"), os.path.join(ROOT, "selfplay", "data", "teams", "hl_05_26", "gen1ou"))
MODEL = os.path.join(ROOT, "selfplay", "models", "selfplay_v1.pt")


def main():
    torch.manual_seed(0)
    dev = torch.device("cpu")
    base = ev.load_selfplay(MODEL, dev)
    envs = ts.make_envs(128, 6, 9, TABLES, TEAMS, lanes=1)
    assert envs[0].FLOATS == BOARD_FLOATS + DAMAGE_FLOATS + EXTRA_FLOATS, envs[0].FLOATS
    col = ts.Collector(envs, dev, base.cfg.d, 60, cfg=base.cfg)
    b = col.run(base, False, torch.Generator().manual_seed(0))
    T, R = b["valid"].shape
    ids, fl = b["ids"].long(), b["floats"].float()
    D = fl[..., BOARD_FLOATS:BOARD_FLOATS + DAMAGE_FLOATS].view(T, R, 6, 6, 8)
    own_hp = fl[..., 0:60].view(T, R, 6, 10)[..., 0]
    opp_f = fl[..., 60:102].view(T, R, 6, 7)
    # 1. the formula: Showdown's gen1 getDamage on 6,000 random cases (showdown_damage.js; species, moves, DVs and stat
    # experience, boosts, burn / paralysis / sleep, Reflect / Light Screen, current HP), exactly
    refs = [json.loads(line) for line in open(os.path.join(HERE, "testdata", "showdown_gen1_damage.jsonl"))]
    ours = envs[0].damage(torch.tensor([r["spec"] for r in refs]))
    bad = [(r["move"], r["damage"], float(o)) for r, o in zip(refs, ours) if abs(float(o) - r["damage"]) > 0.5]
    print(f"formula: {len(refs):,} cases against Showdown's gen1 damage; {len(bad)} differ {bad[:5]}")
    assert len(refs) > 5000 and not bad
    # 2. the matrix in real games: fractions of max HP in [0, 1]; a value only where both Pokemon are there (own: living;
    # opponent: revealed and living) and the move is (own moves: known; opponent moves: revealed)
    v = b["valid"]
    assert float(D[v].min()) >= 0 and float(D[v].max()) <= 1.0
    n = bad3 = 0
    for t in range(T):
        for r in range(R):
            if not v[t, r]:
                continue
            for i in range(6):
                own_ok = int(ids[t, r, i]) > 0 and own_hp[t, r, i] > 0
                for j in range(6):
                    opp_ok = int(ids[t, r, 36 + j]) > 0 and opp_f[t, r, j, 1] > 0
                    for k in range(4):
                        n += 2
                        if D[t, r, i, j, k] > 0:
                            bad3 += int(not (own_ok and opp_ok and int(ids[t, r, 12 + i * 4 + k]) > 0))
                        if D[t, r, i, j, 4 + k] > 0:
                            bad3 += int(not (own_ok and opp_ok and int(ids[t, r, 48 + j * 4 + k]) > 0))
    nz = float((D[v] > 0).float().mean())
    print(f"matrix: {n:,} cells in real games ({nz:.1%} non-zero); {bad3} non-zero where a Pokemon or move is missing")
    assert bad3 == 0 and nz > 0.05
    # 4. a v1 model with the new inputs: the same outputs; the new projections get a gradient
    m2 = SelfPlayModel(Config(**{**base.cfg.__dict__, "damage_matrix": True}))
    missing, unexpected = m2.load_state_dict(base.state_dict(), strict=False)
    assert not unexpected and sorted({k.split(".")[0] for k in missing}) == ["dmg_opp_in", "dmg_own_in"], missing
    t0 = 5
    rows = b["valid"][t0]
    args = (ids[t0][rows], fl[t0][rows], b["events"][t0][rows], b["n_events"][t0][rows], b["legal"][t0][rows],
            b["h"][t0][rows].float())
    with torch.no_grad():
        o1, o2 = base.step(*args), m2.step(*args)
    same = all(torch.allclose(a.nan_to_num(), c.nan_to_num(), atol=1e-6) for a, c in zip(o1, o2))
    out = m2.step(*args)
    out[1].sum().backward()
    gn = float(m2.dmg_own_in.weight.grad.abs().sum() + m2.dmg_opp_in.weight.grad.abs().sum())
    print(f"v1 + damage inputs: outputs identical to v1: {same}; gradient on the new projections {gn:.3g}")
    assert same and gn > 0
    print("damage tests passed")


if __name__ == "__main__":
    main()
