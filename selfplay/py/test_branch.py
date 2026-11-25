"""Tests of the environment's privileged labels and counterfactual steps (env.zig writePrivate, pkrl_branch).

    python test_branch.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pkrl import Env, random_actions  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TABLES = os.path.join(ROOT, "selfplay", "data", "tables")
TEAMS = (os.path.join(ROOT, "duel", "teamset"), os.path.join(ROOT, "selfplay", "data", "teams", "hl_05_26", "gen1ou"))
ROW_KEYS = ("valid", "forced", "first", "ids", "floats", "events", "n_events", "legal", "priv_ids", "priv_floats")


def snap(obs):
    return {k: v.clone() for k, v in obs.items()}


def test_labels(steps=300, games=256):
    env = Env(games, 4, 3, TABLES, TEAMS)
    obs = env.reset()
    g = torch.Generator().manual_seed(0)
    team = {}  # game -> its opponent teams per player (constant within a game)
    checked = 0
    for _ in range(steps):
        v = obs["valid"].bool()
        for r in torch.nonzero(v).squeeze(1).tolist():
            pid = obs["priv_ids"][r].view(6, 6)
            pf = obs["priv_floats"][r].view(6, 3)
            species = pid[:, 0]
            revealed = obs["ids"][r, 36:42]  # (opp_species)
            rev_moves = obs["ids"][r, 48:72].view(6, 4)
            # every revealed opponent Pokemon is in the true team, with its revealed moves among its true moves
            for j in range(6):
                s = int(revealed[j])
                if s == 0:
                    continue
                k = torch.nonzero(species == s).squeeze(1)
                assert len(k) >= 1, f"revealed species {s} not in the true team {species.tolist()}"
                true_moves = set(pid[int(k[0]), 1:5].tolist())
                for m in rev_moves[j].tolist():
                    assert m == 0 or m in true_moves, f"revealed move {m} not among {true_moves}"
                assert pf[int(k[0]), 1] == 1.0, "a revealed Pokemon not flagged seen"
            # seen flags = the revealed count; one active; HP fractions in [0, 1]
            assert int((pf[:, 1] > 0).sum()) == int((revealed > 0).sum()), (pf[:, 1].tolist(), revealed.tolist())
            assert int((pf[:, 2] > 0).sum()) == 1
            assert bool(((pf[:, 0] >= 0) & (pf[:, 0] <= 1)).all())
            # the team stays the same within a game
            key = r
            if obs["first"][r]:
                team[key] = species.clone()
            elif key in team:
                assert torch.equal(team[key], species), "the opponent's team changed within a game"
            checked += 1
        obs = env.step(random_actions(obs, g))
    env.close()
    print(f"labels: {checked:,} decision rows checked (revealed Pokemon and moves within the true team, seen flags, one active, "
          f"constant team within a game)")


def test_branch(steps=120, games=128):
    """seed 0 + the actual actions reproduce the real step; other seeds vary; branching leaves the real games unchanged."""
    env = Env(games, 4, 5, TABLES, TEAMS)
    twin = Env(games, 4, 5, TABLES, TEAMS)  # (the same games, never branched)
    obs, obs2 = env.reset(), twin.reset()
    g = torch.Generator().manual_seed(1)
    n_rep = n_end = n_var = n_jobs = 0
    for step in range(steps):
        for k in ROW_KEYS:
            assert torch.equal(obs[k], obs2[k]), f"step {step}: branching changed the real games ({k})"
        acts = random_actions(obs, g)
        v = obs["valid"].bool()
        rows = torch.nonzero(v).squeeze(1)
        gm, pl = rows // 2, rows % 2
        own = acts[rows]
        opp = acts[rows ^ 1]
        before = snap(env.branch(gm, pl, own, opp, torch.zeros(len(rows), dtype=torch.int64)))
        # other dice: the same jobs, 3 seeds
        seeds = torch.randint(1, 2**62, (len(rows),), generator=g)
        other = snap(env.branch(gm, pl, own, opp, seeds))
        obs = env.step(acts)
        obs2 = twin.step(acts)
        for i, r in enumerate(rows.tolist()):
            gi = r // 2
            n_jobs += 1
            if obs["ended"][gi]:
                assert before["ended"][i] == 1 and before["outcome"][i] == obs["outcome"][gi], "a game end not reproduced"
                n_end += 1
                continue
            assert before["ended"][i] == 0, "a branch ended a game the real step did not"
            for k in ROW_KEYS:
                a, b = before[k][i], obs[k][r]
                if k in ("ids", "floats", "events", "n_events", "legal", "priv_ids", "priv_floats") and not obs["valid"][r]:
                    continue  # (the row's content means nothing without a decision)
                assert torch.equal(a, b), f"step {step} row {r}: branch with the real dice differs from the real step in {k}"
            n_rep += 1
            differs = bool(other["ended"][i] != before["ended"][i]) or any(
                not torch.equal(other[k][i], before[k][i]) for k in ("floats", "events", "n_events", "valid"))
            n_var += differs
    env.close(); twin.close()
    print(f"branch: {n_jobs:,} jobs; {n_rep:,} next observations and {n_end:,} game ends reproduced exactly with the real dice; "
          f"{100 * n_var / max(n_rep, 1):.0f}% changed under other dice; real games unchanged by branching")


if __name__ == "__main__":
    test_labels()
    test_branch()
