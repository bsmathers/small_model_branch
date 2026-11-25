"""Correctness tests of the v2 training pieces on real self-play games (CPU, the distilled model):
  H  opponent-action labels match what the opponent did (its next revealed active Pokemon after a switch);
  C  belief targets: hidden species are not among the revealed ones; each revealed Pokemon's target moves include its
     revealed moves;
  D  burn-in with the acting weights reproduces the recorded recurrent states;
  B  the dice-free correction has mean ~0 (no bias) and lowers the advantages' variance;
  G  the lookahead value of the action actually played agrees with the dice-averaged value of the same turn.

    python test_v2.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evaluate as ev  # noqa: E402
import train_selfplay as ts  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TABLES = os.path.join(ROOT, "selfplay", "data", "tables")
TEAMS = (os.path.join(ROOT, "duel", "teamset"), os.path.join(ROOT, "selfplay", "data", "teams", "hl_05_26", "gen1ou"))
MODEL = os.path.join(ROOT, "selfplay", "models", "distill_7.5m_10k.pt")


def collect(v2, games=96, turns=24, iters=2):
    torch.manual_seed(0)
    dev = torch.device("cpu")
    model = ev.load_selfplay(MODEL, dev)
    envs = ts.make_envs(games, 6, 9, TABLES, TEAMS, lanes=2)
    col = ts.Collector(envs, dev, model.cfg.d, turns, v2=v2, cfg=model.cfg)
    gen = torch.Generator().manual_seed(0)
    for _ in range(iters - 1):
        col.run(model, False, gen)
    b = {k: v.clone() for k, v in col.run(model, False, gen).items()}
    return model, col, b


def test_labels_and_burn_in():
    v2 = ts.V2Options(belief_weight=1.0, burn_in=6)
    model, col, b = collect(v2)
    T, R = b["valid"].shape
    cfg = model.cfg
    # H: a switch label's species appears as the player's opponent active at its next decision (unless the game ended)
    lab = b["oppact"].long()
    n_sw = agree = 0
    for t in range(T - 1):
        for r in range(R):
            c = int(lab[t, r])
            if not b["valid"][t, r] or c < cfg.n_moves or c >= cfg.n_moves + cfg.n_species or b["ended"][t, r // 2]:
                continue
            if not b["valid"][t + 1, r]:
                continue
            sp = c - cfg.n_moves
            # (the opponent's active Pokemon: the revealed slot whose 'active' float is set; opp floats start at 60, 7 each)
            opp_f = b["floats"][t + 1, r, 60:102].float().view(6, 7)
            rev = b["ids"][t + 1, r, 36:42]
            active = [int(rev[j]) for j in range(6) if opp_f[j, 2] > 0.5]
            n_sw += 1
            agree += int(sp in active)
    print(f"H: {n_sw} switch labels; the next observation shows that species as the opponent's active in {100 * agree / max(n_sw, 1):.1f}%")
    assert n_sw > 50 and agree / n_sw > 0.97
    # C
    tt = torch.arange(T)[:, None].expand(T, R).reshape(1, -1)
    rr = torch.arange(R)[None, :].expand(T, R).reshape(1, -1)
    real = b["valid"].reshape(1, -1)
    aux = ts.aux_inputs(b, tt, rr, real, ("belief",), cfg, v2, None)
    rev = b["ids"].reshape(1, -1, b["ids"].shape[-1])[..., 36:42].long()
    rev_moves = b["ids"].reshape(1, -1, b["ids"].shape[-1])[..., 48:72].long().view(1, -1, 6, 4)
    v = real[0]
    sp = aux["bel_sp"][0][v]
    for j in range(6):
        s_ = rev[0][v][:, j]
        has = s_ > 0
        assert (sp[has].gather(1, s_[has][:, None]) == 0).all(), "a revealed species marked hidden"
    mv = aux["bel_mv"][0][v]
    slot = aux["bel_slot"][0][v]
    rm = rev_moves[0][v]
    viol = 0
    for j in range(6):
        for k in range(4):
            m = rm[:, j, k]
            ok = slot[:, j] & (m > 0)
            viol += int((mv[:, j][ok].gather(1, m[ok][:, None]) == 0).sum())
    print(f"C: {int(v.sum())} decisions; hidden-species targets exclude every revealed species; revealed moves missing from the "
          f"move targets: {viol}; revealed slots matched to the true team: {100 * float(slot[rev[0][v] > 0].float().mean()):.1f}%")
    assert viol == 0
    # D: the acting weights reproduce the recorded states (fp16 storage)
    b["prev"] = ts.prev_decisions(b["valid"], b["first"])
    chunks = ts.make_chunks_gpu(b["valid"], b["first"], 8)
    idx = chunks[:, 0]
    t0, r0 = idx[:, 0], idx[:, 1]
    has_prev = b["prev"][t0, r0] >= 0
    h = ts.burn_in_state(model, b, t0, r0, torch.ones_like(t0, dtype=torch.bool), 6, False)
    d = (h[has_prev] - b["h"][t0, r0][has_prev].float()).abs().max().item()
    print(f"D: {int(has_prev.sum())} chunks with earlier decisions; burn-in vs recorded state: largest difference {d:.2e}")
    assert d < 2e-2


def test_dice_and_lookahead():
    v2 = ts.V2Options(dice_k=4, look_frac=0.5, look_seeds=4)
    model, col, b = collect(v2, games=96, turns=24)
    adv0, _ = ts.targets(b, col.boot, 0.5, 0.8)
    adv1, _ = ts.targets(b, col.boot, 0.5, 0.8, dice=True)
    T, R = b["valid"].shape
    # the correction (actual one-step value minus the dice mean) on the decisions where it applies
    probs = b["probs"].float()
    vnow = probs[..., 0] - probs[..., 1]
    corr = []
    for t in range(T - 1):
        use = b["dice_ok"][t] & b["valid"][t] & b["valid"][t + 1] & ~b["ended"][t][torch.arange(R) // 2]
        corr.append((vnow[t + 1] - b["dice_v"][t])[use])
    c = torch.cat(corr)
    se = float(c.std() / len(c) ** 0.5)
    v = b["valid"] & ~b["forced"]
    print(f"B: {len(c)} corrected steps; correction mean {float(c.mean()):+.4f} ± {se:.4f} (no bias: ~0); its spread {float(c.std()):.3f}; "
          f"advantage variance {float(adv0[v].var()):.5f} -> {float(adv1[v].var()):.5f} ({float(adv1[v].var() / adv0[v].var()):.2f}x)")
    assert abs(float(c.mean())) < 4 * se + 1e-3
    assert float(adv1[v].var()) < float(adv0[v].var())
    # G vs B: the lookahead value of the played slot and the dice mean estimate the same thing (independent seeds)
    has = b["q_ok"] & b["dice_ok"]
    qa = b["q"].float().gather(-1, b["action"][..., None]).squeeze(-1)[has]
    dv = b["dice_v"][has]
    corr_gb = float(torch.corrcoef(torch.stack([qa, dv]))[0, 1])
    print(f"G: {int(b['q_ok'].sum())} decisions with lookahead values; played slot's Q vs the dice mean: correlation {corr_gb:.3f}, "
          f"mean difference {float((qa - dv).mean()):+.4f}; Q spread across slots (mean max-min) "
          f"{float((b['q'].float().masked_fill(b['legal'] == 0, float('nan')).nan_to_num(0).amax(-1) - b['q'].float().masked_fill(b['legal'] == 0, 9).amin(-1))[b['q_ok']].mean()):.3f}")
    assert corr_gb > 0.8


if __name__ == "__main__":
    test_labels_and_burn_in()
    test_dice_and_lookahead()
