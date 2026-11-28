#!/usr/bin/env python3
"""Repeat full-width search on frozen roots to measure chance/world selection optimism.

This generates no training updates. Within each root, disjoint repetition pairs
fit a policy on one search and assess it on independent dice AND hidden worlds
from the other search, against that world's fixed opponent prior. This is a
fixed-opponent diagnostic, not an independent-world Nash exploitability estimate.
"""
import argparse
from dataclasses import asdict
import math
from pathlib import Path

import torch

from common import checkpoint_args, path_options, save_json, validate_paths
from fullwidth_search import FullWidthSearch, add_search_args, config_from_args, load_model
from exit_train import OBS_KEYS, read_step, fingerprint
from pkrl import Env


def summary(values):
    x = torch.tensor(values, dtype=torch.float64)
    return dict(mean=float(x.mean()), se=float(x.std()/math.sqrt(len(x))) if len(x) > 1 else None, n=len(x))


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--weights", choices=["ema", "live"], default="ema")
    p.add_argument("--device", default="cuda")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--seed", type=int, default=95001)
    p.add_argument("--positions", type=int, default=8)
    p.add_argument("--repeats", type=int, default=8, help="Even count; independent-world comparisons use disjoint pairs")
    p.add_argument("--games", type=int, default=4)
    p.add_argument("--warmup", type=int, default=8)
    p.add_argument("--stride", type=int, default=4)
    p.add_argument("--max-steps", type=int, default=128)
    add_search_args(p)
    path_options(p)
    a = p.parse_args()
    if a.out.exists() or min(a.threads, a.positions, a.games, a.stride, a.max_steps) < 1 or a.warmup < 0 or a.repeats < 4 or a.repeats % 2:
        p.error("Use new --out, positive counts, nonnegative warmup and an even --repeats >= 4")
    if a.validation_samples < 1:
        p.error("--validation-samples must be positive for this audit")
    torch.set_num_threads(a.threads)
    model, ck = load_model(a.checkpoint, a.device, a.weights)
    cfg = config_from_args(a)
    cfg.validate()
    recipe = checkpoint_args(ck, {k: getattr(a, k) for k in ("tables", "teams_a", "teams_b", "share_a")})
    validate_paths(recipe)
    device = next(model.parameters()).device
    amp = device.type == "cuda"
    env = Env(a.games, a.threads, a.seed, recipe.tables, (recipe.teams_a, recipe.teams_b),
              share_a=recipe.share_a, max_turns=recipe.max_turns)
    gen = torch.Generator(device=device).manual_seed(a.seed+1)
    h = torch.zeros(env.rows, model.cfg.d, device=device)
    records = []
    report = dict(model_sha256=fingerprint(model), search=asdict(cfg), seed=a.seed, roots=records,
                  caveat="Per-root SEs use independent repeats. Roots may be correlated; no pooled significance claim. Held-out values still use the model critic and approximate beliefs.")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    try:
        obs = env.reset()
        for t in range(a.max_steps):
            o = {k: obs[k].to(device, copy=True) for k in OBS_KEYS}
            ix, logits, _, h = read_step(model, o, h, amp)
            if len(ix) and t >= a.warmup and (t-a.warmup) % a.stride == 0:
                eligible = torch.nonzero(~o["forced"][ix].bool() & (o["legal"][ix].sum(-1) > 1)).flatten()
                if len(eligible):
                    j = eligible[len(records) % len(eligible):len(records) % len(eligible)+1]
                    rows = ix[j]
                    runs = []
                    for rep in range(a.repeats):
                        search = FullWidthSearch(model, cfg, a.seed+100003*(len(records)+1)+1009*rep)
                        result = search.search(env, o, rows, logits[j], h[rows], amp)
                        runs.append({k: v.cpu() for k, v in result.items()})
                        print(f"root {len(records)+1}/{a.positions}, repeat {rep+1}/{a.repeats}", flush=True)
                    fit, held, optimism = [], [], []
                    for i in range(0, len(runs), 2):
                        train, test = runs[i:i+2]
                        delta = train["policy"]-train["prior"]
                        train_q = (train["payoff"] @ train["opponent_prior"].unsqueeze(-1)).squeeze(-1).mean(1)
                        test_q = (test["payoff"] @ test["opponent_prior"].unsqueeze(-1)).squeeze(-1).mean(1)
                        f, v = float((delta*train_q).sum()), float((delta*test_q).sum())
                        fit.append(f)
                        held.append(v)
                        optimism.append(f-v)
                    policies = torch.cat([r["policy"] for r in runs])
                    record = dict(step=t, row=int(rows[0]),
                                  fit_gain=summary(fit), independent_world_gain=summary(held),
                                  fit_minus_independent_world_gain=summary(optimism),
                                  independent_dice_gain=summary([float(r["validation_gain"][0]) for r in runs]),
                                  mean_policy=policies.mean(0).tolist(),
                                  mean_tv_to_mean=float((policies-policies.mean(0)).abs().sum(1).mean()/2),
                                  solver_fallbacks=sum(not bool(r["valid_target"][0]) for r in runs))
                    records.append(record)
                    save_json(a.out, report)
                    print(record, flush=True)
            if len(records) >= a.positions:
                break
            actions = o["legal"].argmax(-1).long()
            if len(ix):
                actions[ix] = torch.multinomial(logits.softmax(-1), 1, generator=gen).flatten()
            obs = env.step(actions)
        report["environment_stats"] = env.stats()
        save_json(a.out, report)
    finally:
        env.close()
    print(f"Saved {len(records)} roots to {a.out}. Compare fit gain with independent-world gain; vary K and worlds.")


if __name__ == "__main__":
    main()
