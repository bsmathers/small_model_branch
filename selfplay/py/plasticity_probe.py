"""Plasticity probe: has a long run's network lost its ability to keep learning? (Nikishin et al. 2022, primacy bias;
Sokar et al. 2023, dormant neurons; Kumar et al. 2021, feature rank; Dohare et al. 2024, loss of plasticity.)

For each checkpoint, on the same positions (self-play games of the first checkpoint, replayed by each network with its own
recurrent state):
  - weight norms: the whole network and each group (blocks, the log encoder, the value head, the policy keys);
  - dormant units: in each block's feed-forward layer, the share of units whose mean |GELU activation| over the positions
    is below tau x that layer's mean (Sokar et al.'s score; tau 0.1 and 0.025);
  - the value token's feature rank: srank_0.01 (the singular values covering 99% of the spectrum, Kumar et al.) of the
    value-token outputs, and their mean norm.
Steady growth in the weight norms and dormant shares, or a falling rank, across a run's checkpoints point to lost
plasticity (and a reset: shrink-and-perturb, --shrink-perturb; or re-distillation into a fresh network).

    python selfplay/py/plasticity_probe.py /root/work/v2run_b/ema_{1000,2000,4000,6000,8300}.pt
"""
from __future__ import annotations

import argparse
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import train_selfplay as ts  # noqa: E402
from model import Config, SelfPlayModel, trim_events  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
GROUPS = {"blocks": ("blocks",), "log": ("log",), "value_head": ("value_head",), "policy": ("query", "move_key", "switch_key")}


def load(path: str, device) -> SelfPlayModel:
    ck = torch.load(path, map_location="cpu", weights_only=True)
    m = SelfPlayModel(Config(**ck["cfg"]))
    m.load_state_dict(ck.get("ema") or ck["model"])
    return m.to(device).eval()


@torch.no_grad()
def probe(model, b: dict, device) -> dict:
    T, R = b["valid"].shape
    acts = {i: [] for i in range(len(model.blocks))}
    hooks = [blk.ff1.register_forward_hook(lambda mod, inp, out, i=i: acts[i].append(F.gelu(out.float()).abs().mean(1)))
             for i, blk in enumerate(model.blocks)]
    feats = []
    h = torch.zeros(R, model.cfg.d, device=device)
    for t in range(T):
        valid = b["valid"][t]
        first = b["first"][t] & valid
        hp = torch.where(first[:, None], torch.zeros_like(h), h)
        rows = torch.nonzero(valid).squeeze(1)
        if rows.numel() == 0:
            continue
        for i in acts:
            acts[i].append(None)  # (a marker: the next entry belongs to this step's valid rows)
        ev, nev = trim_events(b["events"][t][rows], b["n_events"][t][rows])
        out = model.step(b["ids"][t][rows], b["floats"][t][rows].float(), ev, nev, b["legal"][t][rows], hp[rows], features=True)
        feats.append(out[3][:, -1].float())
        h[rows] = out[2].float()
    for hk in hooks:
        hk.remove()
    res = {}
    for i, lst in acts.items():
        a = torch.cat([x for x in lst if x is not None])  # [positions, ff]: each unit's mean |activation| over tokens
        score = a.mean(0)
        score = score / score.mean().clamp_min(1e-12)
        res[f"dormant_0.1_b{i}"] = float((score < 0.1).float().mean())
        res[f"dormant_0.025_b{i}"] = float((score < 0.025).float().mean())
    fx = torch.cat(feats)
    sv = torch.linalg.svdvals(fx - fx.mean(0))
    cum = torch.cumsum(sv, 0) / sv.sum()
    res["srank"] = int((cum < 0.99).sum()) + 1
    res["feat_norm"] = float(fx.norm(dim=-1).mean())
    res["positions"] = int(fx.shape[0])
    norms = {g: 0.0 for g in GROUPS}
    total = 0.0
    for n, p in model.named_parameters():
        sq = float(p.float().pow(2).sum())
        total += sq
        for g, pre in GROUPS.items():
            if n.split(".")[0] in pre:
                norms[g] += sq
    res["norm_total"] = total ** 0.5
    for g in GROUPS:
        res[f"norm_{g}"] = norms[g] ** 0.5
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoints", nargs="+", help="{cfg, model} checkpoints (ema_*.pt), oldest first; read with weights_only=True")
    ap.add_argument("--games", type=int, default=256)
    ap.add_argument("--turns", type=int, default=24)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--tables", default=os.path.join(REPO, "selfplay", "data", "tables"))
    ap.add_argument("--teams-a", default=os.path.join(REPO, "selfplay", "teams", "superpool", "gen1ou"))
    ap.add_argument("--teams-b", default=os.path.join(REPO, "selfplay", "data", "teams", "hl_05_26", "gen1ou"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    device = torch.device(args.device)
    first = load(args.checkpoints[0], device)
    envs = ts.make_envs(args.games, args.threads, args.seed, args.tables, (args.teams_a, args.teams_b), lanes=1, share_a=0.7)
    col = ts.Collector(envs, device, first.cfg.d, args.turns, cfg=first.cfg)
    gen = torch.Generator(device=device).manual_seed(args.seed)
    col.run(first, False, gen)  # (into the games: positions past the openings)
    b = {k: v.clone() for k, v in col.run(first, False, gen).items()}
    col.close()
    del first
    rows = []
    for path in args.checkpoints:
        r = probe(load(path, device), b, device)
        rows.append((os.path.basename(path), r))
    nb = sum(1 for k in rows[0][1] if k.startswith("dormant_0.1_b"))
    print(f"plasticity probe: {rows[0][1]['positions']:,} positions (self-play of {rows[0][0]}), every network with its own memory")
    print(f"{'checkpoint':<18} {'|w| total':>9} {'blocks':>8} {'log':>7} {'value':>7} {'policy':>7}  {'dormant<0.1':>11} "
          f"{'<0.025':>7}  {'srank':>5} {'|feat|':>7}  dormant<0.1 by block")
    for name, r in rows:
        d1 = sum(r[f"dormant_0.1_b{i}"] for i in range(nb)) / nb
        d2 = sum(r[f"dormant_0.025_b{i}"] for i in range(nb)) / nb
        per = " ".join(f"{r[f'dormant_0.1_b{i}']:.0%}" for i in range(nb))
        print(f"{name:<18} {r['norm_total']:9.1f} {r['norm_blocks']:8.1f} {r['norm_log']:7.1f} {r['norm_value_head']:7.1f} "
              f"{r['norm_policy']:7.1f}  {d1:11.1%} {d2:7.1%}  {r['srank']:5d} {r['feat_norm']:7.2f}  {per}")


if __name__ == "__main__":
    main()
