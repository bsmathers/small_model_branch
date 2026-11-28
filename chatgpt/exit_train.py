#!/usr/bin/env python3
"""Bounded Expert Iteration: full-width teacher -> recurrent student.

Both sides play the parent policy, using the expert on sampled decisions (unless
--student-rollouts). Replay starts at reset; each training window recomputes its
prefix with the CURRENT student. No stale teacher hidden states are training inputs.
The value head is anchored to the parent; this prototype improves policy targets,
not the critic. Default crossfit Q targets use dice independent of opponent fitting;
legacy policy imitation is explicit. Checkpoints load in the existing evaluator.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F

from common import checkpoint_args, path_options, save_json, validate_paths
from fullwidth_search import (FullWidthSearch, NetworkPlayer, add_search_args, config_from_args,
                              load_model, pool_matches)
from model import trim_events
from pkrl import Env

OBS_KEYS = ("ids", "floats", "events", "n_events", "legal", "valid", "first", "forced")


def fingerprint(model):
    h = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        value = value.detach().cpu().contiguous()
        h.update(str((name, str(value.dtype), tuple(value.shape))).encode())
        h.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def atomic_torch_save(value, path):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, tmp)
    tmp.replace(path)


def read_step(model, o, h, amp):
    """Read only valid rows; leave nondeciding rows' memories untouched."""
    ix = torch.nonzero(o["valid"].bool()).flatten()
    if not len(ix):
        return ix, None, None, h
    hp = torch.where(o["first"][ix, None].bool(), torch.zeros_like(h[ix]), h[ix])
    ev, nev = trim_events(o["events"][ix], o["n_events"][ix])
    with torch.autocast(h.device.type, dtype=torch.bfloat16, enabled=amp):
        logits, value, hn = model.step(o["ids"][ix], o["floats"][ix].float(), ev, nev, o["legal"][ix], hp)
    return ix, logits.float(), value.float(), h.index_copy(0, ix, hn.float())


@torch.no_grad()
def collect(parent, recipe, a, cfg, seed):
    device = next(parent.parameters()).device
    amp = device.type == "cuda"
    search = FullWidthSearch(parent, cfg, seed+1)
    choose = torch.Generator().manual_seed(seed+2)
    act = torch.Generator(device=device).manual_seed(seed+3)
    env = Env(a.games, a.threads, seed, recipe.tables, (recipe.teams_a, recipe.teams_b),
              share_a=recipe.share_a, max_turns=recipe.max_turns)
    h = torch.zeros(env.rows, parent.cfg.d, device=device)
    history = {k: [] for k in (*OBS_KEYS, "parent_policy", "parent_value", "target", "label", "cross_q", "cross_prior", "target_tau")}
    t0 = time.monotonic()
    try:
        obs = env.reset()
        for t in range(a.collect_steps):
            # reset()/step() reuse host buffers; own the copy even on CPU.
            o = {k: obs[k].to(device, copy=True) for k in OBS_KEYS}
            ix, logits, value, h = read_step(parent, o, h, amp)
            pp = torch.zeros(env.rows, 9, device=device)
            pv = torch.zeros(env.rows, 3, device=device)
            target = torch.zeros_like(pp)
            cross_q, cross_prior = torch.zeros_like(pp), torch.zeros_like(pp)
            label = torch.zeros(env.rows, dtype=torch.bool, device=device)
            actions = o["legal"].argmax(-1).long()
            if len(ix):
                pp[ix], pv[ix] = logits.softmax(-1), value.softmax(-1)
                behavior = pp[ix].clone()
                eligible = (~o["forced"][ix].bool() & (o["legal"][ix].sum(-1) > 1)).cpu()
                pick = torch.nonzero(eligible & (torch.rand(len(ix), generator=choose) < a.search_fraction)).flatten()
                if len(pick) > a.max_labels_per_step:
                    pick = pick[torch.randperm(len(pick), generator=choose)[:a.max_labels_per_step]]
                if len(pick):
                    pick = pick.to(device)
                    rows = ix[pick]
                    out = search.search(env, o, rows, logits[pick], h[rows], amp)
                    target[rows] = out["policy"]
                    label[rows] = out["valid_target"]
                    cross_prior[rows] = out["prior"]
                    if "validation_q" in out:
                        cross_q[rows] = out["validation_q"]
                    if not a.student_rollouts:
                        behavior[pick] = out["policy"]
                actions[ix] = torch.multinomial(behavior, 1, generator=act).flatten()
            for k in OBS_KEYS:
                history[k].append(o[k].cpu())
            for k, value in (("parent_policy", pp), ("parent_value", pv), ("target", target), ("label", label), ("cross_q", cross_q),
                             ("cross_prior", cross_prior), ("target_tau", torch.full((env.rows,), cfg.tau, device=device))):
                history[k].append(value.cpu())
            obs = env.step(actions)
            if (t+1) % 8 == 0 or t+1 == a.collect_steps:
                print(f"collect {t+1}/{a.collect_steps}: {sum(int(x.sum()) for x in history['label'])} labels, "
                      f"{search.stats['branch_evals']:,} branches, {time.monotonic()-t0:.1f}s", flush=True)
        stats = env.stats()
    finally:
        env.close()
    return dict(version=2, tensors={k: torch.stack(v) for k, v in history.items()}, parent_sha256=fingerprint(parent),
                search=asdict(cfg), search_stats=search.stats, environment_stats=stats, seed=seed)


def observation(data, t, rows, device):
    return {k: data[k][t, rows].to(device) for k in OBS_KEYS}


def cross_inputs(data, t, rows, device, a):
    if getattr(a, "policy_objective", "distill") != "crossfit":
        return {}
    return dict(cross_q=data["cross_q"][t, rows].to(device),
                cross_prior=data["cross_prior"][t, rows].to(device),
                tau=data["target_tau"][t, rows].to(device))


def terms(logits, value, legal, target, pp, pv, direction, *, cross_q=None, cross_prior=None, tau=None):
    # Exclude illegal actions exactly; zero their log terms after normalization.
    lp = F.log_softmax(logits.masked_fill(~legal.bool(), -torch.inf), -1)
    prob = lp.exp()
    lp = lp.masked_fill(~legal.bool(), 0)
    if cross_q is not None:
        # Equivalent to reverse KL to softmax(log(prior)+Q/tau), up to a target-only
        # constant, without softmax underflow. Q uses dice independent of opponent fitting.
        policy = (prob*(lp-cross_prior.clamp_min(1e-30).log())).sum(-1) - ((prob-cross_prior)*cross_q).sum(-1)/tau
    elif direction == "reverse":
        policy = (prob*(lp-target.clamp_min(1e-30).log())).sum(-1)
    else:
        policy = (target*(target.clamp_min(1e-30).log()-lp)).sum(-1)
    anchor = (prob*(lp-pp.clamp_min(1e-30).log())).sum(-1)
    lv = F.log_softmax(value, -1)
    critic = (pv*(pv.clamp_min(1e-30).log()-lv)).sum(-1)
    return policy, anchor, critic


@torch.no_grad()
def measure(model, data, rows, a):
    device = next(model.parameters()).device
    total = dict(policy_loss=0.0, anchor_kl=0.0, value_kl=0.0, labels=0, decisions=0)
    for start in range(0, len(rows), a.row_batch):
        rr = rows[start:start+a.row_batch]
        h = torch.zeros(len(rr), model.cfg.d, device=device)
        for t in range(len(data["valid"])):
            o = observation(data, t, rr, device)
            ix, logits, value, h = read_step(model, o, h, device.type == "cuda")
            if not len(ix):
                continue
            selected = rr[ix.cpu()]
            target, pp, pv = (data[k][t, selected].to(device) for k in ("target", "parent_policy", "parent_value"))
            label = data["label"][t, selected].to(device)
            pol, anchor, critic = terms(logits, value, o["legal"][ix], target, pp, pv, a.kl_direction, **cross_inputs(data, t, selected, device, a))
            total["policy_loss"] += float(pol[label].sum())
            total["anchor_kl"] += float(anchor.sum())
            total["value_kl"] += float(critic.sum())
            total["labels"] += int(label.sum())
            total["decisions"] += len(ix)
    for k, denom in (("policy_loss", "labels"), ("anchor_kl", "decisions"), ("value_kl", "decisions")):
        total[k] = total[k]/total[denom] if total[denom] else None
    return total


def fit(student, data, train_rows, a, seed):
    device = next(student.parameters()).device
    amp = device.type == "cuda"
    opt = torch.optim.Adam(student.parameters(), lr=a.lr)
    gen = torch.Generator().manual_seed(seed)
    updates, last_loss = 0, None
    T = len(data["valid"])
    # eval() retains gradients and matches inference (this model has no dropout).
    student.eval()
    for epoch in range(a.epochs):
        order = train_rows[torch.randperm(len(train_rows), generator=gen)]
        for start in range(0, len(order), a.row_batch):
            rr = order[start:start+a.row_batch]
            for begin in range(0, T, a.chunk):
                end = min(T, begin+a.chunk)
                nlabels = int(data["label"][begin:end, rr].sum())
                if not nlabels:
                    continue
                nvalid = int(data["valid"][begin:end, rr].sum())
                h = torch.zeros(len(rr), student.cfg.d, device=device)
                # Exact prefix for CURRENT weights, detached at the BPTT boundary.
                with torch.no_grad():
                    for t in range(begin):
                        _, _, _, h = read_step(student, observation(data, t, rr, device), h, amp)
                opt.zero_grad(set_to_none=True)
                loss = torch.zeros((), device=device)
                for t in range(begin, end):
                    o = observation(data, t, rr, device)
                    ix, logits, value, h = read_step(student, o, h, amp)
                    if not len(ix):
                        continue
                    selected = rr[ix.cpu()]
                    target, pp, pv = (data[k][t, selected].to(device) for k in ("target", "parent_policy", "parent_value"))
                    label = data["label"][t, selected].to(device)
                    pol, anchor, critic = terms(logits, value, o["legal"][ix], target, pp, pv, a.kl_direction, **cross_inputs(data, t, selected, device, a))
                    loss = loss + pol[label].sum()/nlabels + (a.anchor_weight*anchor.sum()+a.value_weight*critic.sum())/nvalid
                if not bool(torch.isfinite(loss)):
                    raise RuntimeError("Nonfinite ExIt loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(student.parameters(), a.grad_clip, error_if_nonfinite=True)
                opt.step()
                updates += 1
                last_loss = float(loss.detach())
        print(f"fit epoch {epoch+1}/{a.epochs}: {updates} updates, last loss {last_loss}", flush=True)
    return dict(updates=updates, last_loss=last_loss)


def evaluate_plain(student, opponent, recipe, a, seed):
    import evaluate as ev
    if a.eval_games == 0:
        return None
    games, batch = 4*math.ceil(a.eval_games/4), 4*math.ceil(a.match_batch/4)
    results = []
    for offset in range(0, games, batch):
        results.append(ev.play(NetworkPlayer(student), NetworkPlayer(opponent),
                              games=min(batch, games-offset), tables=recipe.tables,
                              teams=(recipe.teams_a, recipe.teams_b), share_a=recipe.share_a,
                              threads=a.threads, seed=seed+1009*(offset//batch), device=a.device,
                              max_turns=recipe.max_turns))
        print(f"plain policy evaluation: {pool_matches(results)}", flush=True)
    return pool_matches(results)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--out", type=Path, required=True, help="New directory; existing runs are never overwritten")
    p.add_argument("--weights", choices=["ema", "live"], default="ema")
    p.add_argument("--device", default="cuda")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--seed", type=int, default=94001)
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--games", type=int, default=32, help="Concurrent self-play games; several games may finish in each slot")
    p.add_argument("--collect-steps", type=int, default=128)
    p.add_argument("--search-fraction", type=float, default=0.1)
    p.add_argument("--max-labels-per-step", type=int, default=16)
    p.add_argument("--student-rollouts", action="store_true", help="Always act with parent; search only supplies labels")
    p.add_argument("--dataset", type=Path, help="Reuse a saved round corpus; requires matching parent weights and --rounds 1")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-6,
                   help="1e-6: on small corpora 2e-6 and above INCREASED the training objective on its own data (measured "
                        "with v2b's weights: 8 games x 16 steps, 60 updates: 1e-6 -0.012, 2e-6 +0.003, 1e-5 +0.28, 1e-4 +1.66); "
                        "check the held-out policy_loss falls before raising it")
    p.add_argument("--row-batch", type=int, default=16)
    p.add_argument("--chunk", type=int, default=16)
    p.add_argument("--policy-objective", choices=["crossfit", "distill"], default="crossfit",
                   help="crossfit: independent-dice Q loss against fitted opponent; distill: legacy policy imitation")
    p.add_argument("--kl-direction", choices=["reverse", "forward"], default="reverse")
    p.add_argument("--anchor-weight", type=float, default=0.1)
    p.add_argument("--value-weight", type=float, default=0.1)
    p.add_argument("--grad-clip", type=float, default=0.5)
    p.add_argument("--eval-games", type=int, default=200, help="Plain student vs parent AND, after round 1, original base; 0 skips")
    p.add_argument("--match-batch", type=int, default=32)
    add_search_args(p)
    # ExIt labels default to expectimax: the opponent is the network's prior, not fitted, so the crossfit Q (independent
    # dice) is an exactly unbiased estimate of each own action's value under the sampled worlds. A Nash opponent is fitted
    # to the fitting dice; its Q then values our actions against a strategy tuned to that noise (LUCK_AUDIT.md finding 2),
    # a bias more dice only shrink. --mode nash stays available.
    p.set_defaults(mode="expectimax")
    path_options(p)
    a = p.parse_args()
    if a.out.exists():
        p.error("--out must be a new directory; continue from round_NNN.pt in another directory")
    if min(a.threads, a.rounds, a.games, a.collect_steps, a.max_labels_per_step, a.epochs, a.row_batch, a.chunk, a.match_batch) < 1 or a.games < 2:
        p.error("Counts must be positive and --games at least 2")
    if not 0 < a.search_fraction <= 1 or a.eval_games < 0 or a.lr <= 0 or a.grad_clip <= 0 or min(a.anchor_weight, a.value_weight) < 0:
        p.error("Invalid sampling fraction, evaluation count, learning rate or loss weights")
    if a.dataset and a.rounds != 1:
        p.error("--dataset is a one-round distillation experiment")
    torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    parent, ck = load_model(a.checkpoint, a.device, a.weights)
    base = copy.deepcopy(parent)
    recipe = checkpoint_args(ck, {k: getattr(a, k) for k in ("tables", "teams_a", "teams_b", "share_a")})
    validate_paths(recipe)
    cfg = config_from_args(a)
    cfg.validate()
    if a.policy_objective == "crossfit" and not a.dataset and (cfg.validation_samples < 1 or cfg.tau <= 0):
        p.error("crossfit requires --validation-samples >= 1 and --tau > 0")
    if a.policy_objective == "crossfit" and a.kl_direction != "reverse":
        p.error("--kl-direction forward requires --policy-objective distill")
    a.out.mkdir(parents=True)
    save_json(a.out/"manifest.json", dict(arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
                                           search=asdict(cfg), recipe=vars(recipe), initial_model_sha256=fingerprint(base)))
    reports = []
    for round_id in range(1, a.rounds+1):
        seed = a.seed+100003*round_id
        parent_path = a.out/f"parent_{round_id:03d}.pt"
        atomic_torch_save(dict(cfg=ck["cfg"], model=parent.state_dict(), args=vars(recipe)), parent_path)
        corpus = torch.load(a.dataset, map_location="cpu", weights_only=False) if a.dataset else collect(parent, recipe, a, cfg, seed)
        if corpus["parent_sha256"] != fingerprint(parent):
            raise ValueError("Dataset parent weights differ. Use its parent_NNN.pt with --weights live.")
        if not a.dataset:
            atomic_torch_save(corpus, a.out/f"round_{round_id:03d}_data.pt")
        data = corpus["tensors"]
        if a.policy_objective == "crossfit":
            if corpus.get("version", 0) < 2 or corpus["search"].get("validation_samples", 0) < 1 or not bool((data["target_tau"] > 0).all()):
                raise ValueError("Crossfit needs a v2 corpus with independent validation dice and positive tau. Regenerate labels or explicitly use --policy-objective distill.")
        rows = torch.arange(data["valid"].shape[1])
        # Split complete environment slots: both sides and every restart stay in one split.
        held = (rows//2) % 5 == 0
        train_rows, held_rows = rows[~held], rows[held]
        if not bool(data["label"][:, train_rows].any()) or not bool(data["label"][:, held_rows].any()):
            raise RuntimeError("Need labels in both game-slot splits. Increase collection or --search-fraction; corpus was saved.")
        student = copy.deepcopy(parent)
        before = measure(student, data, held_rows, a)
        fitting = fit(student, data, train_rows, a, seed+5)
        after = measure(student, data, held_rows, a)
        path = a.out/f"round_{round_id:03d}.pt"
        atomic_torch_save(dict(kind="chatgpt_exit_v2", cfg=ck["cfg"], model=student.state_dict(), args=vars(recipe),
                              exit_args={k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}, round=round_id), path)
        vs_parent = evaluate_plain(student, parent, recipe, a, seed+7)
        vs_base = vs_parent if round_id == 1 else evaluate_plain(student, base, recipe, a, seed+11)
        report = dict(round=round_id, checkpoint=str(path), fitting=fitting, heldout_before=before,
                      heldout_after=after, vs_parent=vs_parent, vs_base=vs_base,
                      labels=int(data["label"].sum()), search_stats=corpus["search_stats"],
                      environment_stats=corpus["environment_stats"])
        reports.append(report)
        save_json(a.out/"report.json", reports)
        print(json.dumps(report, indent=2), flush=True)
        parent = student.eval()
    print("Done. These are candidate checkpoints, not promoted models. Judge plain-policy results against a frozen opponent panel.")


if __name__ == "__main__":
    main()
