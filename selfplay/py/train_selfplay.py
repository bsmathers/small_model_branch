"""Ataraxos-style self-play for the ~7.6M recurrent model (SELFPLAY_DESIGN.md), on one GPU.

Each iteration: every game plays --turns turns with the current network sampling both sides (temperature 1); then one
epoch over the iteration's decisions in chunks of --chunk consecutive decisions of one player, each chunk starting from
the recurrent state recorded while playing (the state runs through the whole game; the gradient is cut at chunk starts).

Targets (per player and game, gamma 1, the reward the game's outcome: +1 / -1 / 0): advantages by GAE with lambda 0.5 on the
scalar value P(win) - P(loss); outcome targets by the categorical lambda-return with lambda 0.8. A game still running at the
iteration's end is bootstrapped from the network's prediction at that player's next decision.

Update (Ataraxos S3.4 / Table S7): keep the decisions whose |advantage| is at least the --filter-quantile of the iteration's
(0.5: the top half) and at least 0.01; on them: PPO-clipped surrogate (clip 0.2) + 0.1 x KL(policy || behavior) +
magnet x KL(policy || uniform over the legal slots), magnet = 0.05 / i^0.3, + 1 x cross-entropy of the outcome prediction.
Gradient-norm clip 0.267; Adam; EMA of the weights 0.999 (for evaluation). Learning rate: Ataraxos's clip(0.5 / i^1.1, 5e-6,
1e-4) with i = 1 + decisions seen / 5e6 (their iteration's size), scaled by sqrt(decisions per step / 24576) (their batch),
times an adaptive multiplier (<= 1) that keeps the policy's change per iteration near --target-kl.

Throughput (keeping the GPU busy): the games are split into --lanes environments, and one lane's step runs on the CPU while
the GPU runs the next lane's forward; the network reads the latest 16 events of a decision (no replay decision had more
than 14); on CUDA the per-decision step (network + loss terms) and the acting forward are torch.compile'd and checked
against eager on the first iteration (any failure: eager); every gradient step has one shape (the last batch padded); the
optimizer is fused Adam, which skips a non-finite step on the GPU itself, so a step needs no host read; the EMA is one
foreach operation. The log reports each iteration's time split and the GPU's busy share (nvidia-smi).

    python train_selfplay.py OUT --games 4096 --turns 64 --threads 16
"""
from __future__ import annotations

import argparse
import atexit
import collections
import json
import math
from dataclasses import asdict
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import EVENT_CAP, Config, SelfPlayModel, count_parameters, trim_events  # noqa: E402
from pkrl import Env  # noqa: E402
import evaluate as evalmod  # noqa: E402
from cpus import available_cpus  # noqa: E402

NEG = -1e4  # (log-probability of an illegal slot, finite for fp16 storage)


def log(out: Path, text: str) -> None:
    line = f"{time.strftime('%H:%M:%S')} {text}"
    print(line, flush=True)
    with open(out / "log.txt", "a") as f:
        f.write(line + "\n")


# ---------------------------------------------------------------- acting


def make_envs(games: int, threads: int, seed: int, tables: str, teams: tuple, lanes: int = 2, **kw) -> list:
    """`lanes` environments splitting `games` (rows 2g+p across them, in order): while one lane's games step on the CPU,
    the GPU runs the other lane's forward (Collector)."""
    lanes = max(1, min(lanes, games))
    sizes = [games // lanes + (1 if i < games % lanes else 0) for i in range(lanes)]
    return [Env(n, threads, seed + 1000 * i, tables, teams, **kw) for i, n in enumerate(sizes)]


class _Stepper(threading.Thread):
    """One lane's environment step in the background (the library releases the GIL; its threads do the work)."""

    def __init__(self, env: Env, actions: torch.Tensor):
        super().__init__(daemon=True)
        self.env, self.actions, self.error = env, actions, None
        self.start()

    def run(self):
        try:
            self.env.step(self.actions)
        except BaseException as e:  # noqa: BLE001 (re-raised in the main thread)
            self.error = e

    def wait(self):
        self.join()
        if self.error is not None:
            raise self.error


class Collector:
    """Plays the games; keeps each row's recurrent state across iterations. `env`: one Env or a list of them (lanes, from
    make_envs): each lane's step runs in the background while the next lane's forward runs on the GPU, so the GPU does not
    wait for the environment. `step`: a FastStep for the acting forward (default: eager)."""

    def __init__(self, env, device: torch.device, d: int, turns: int, step=None):
        self.envs = list(env) if isinstance(env, (list, tuple)) else [env]
        self.env = self.envs[0]
        self.device, self.turns, self.step = device, turns, step
        e0 = self.env
        self.rows = [(sum(e.rows for e in self.envs[:i]), sum(e.rows for e in self.envs[:i + 1])) for i in range(len(self.envs))]
        self.gm = [(sum(e.n_games for e in self.envs[:i]), sum(e.n_games for e in self.envs[:i + 1])) for i in range(len(self.envs))]
        R, G = self.rows[-1][1], self.gm[-1][1]
        self.R, self.G = R, G
        self.obs = [e.reset() for e in self.envs]
        self.h = torch.zeros(R, d, device=device)
        T = turns
        dev = device
        self.buf = {
            "ids": torch.zeros(T, R, e0.IDS, dtype=torch.int16, device=dev),
            "floats": torch.zeros(T, R, e0.FLOATS, dtype=torch.float16, device=dev),
            "events": torch.zeros(T, R, min(EVENT_CAP, e0.MAX_EVENTS), e0.FIELDS, dtype=torch.uint8, device=dev),
            "n_events": torch.zeros(T, R, dtype=torch.uint8, device=dev),
            "legal": torch.zeros(T, R, e0.SLOTS, dtype=torch.uint8, device=dev),
            "valid": torch.zeros(T, R, dtype=torch.bool, device=dev),
            "forced": torch.zeros(T, R, dtype=torch.bool, device=dev),
            "first": torch.zeros(T, R, dtype=torch.bool, device=dev),
            "h": torch.zeros(T, R, d, dtype=torch.float16, device=dev),
            "action": torch.zeros(T, R, dtype=torch.long, device=dev),
            "logp": torch.zeros(T, R, e0.SLOTS, dtype=torch.float32, device=dev),
            "probs": torch.zeros(T, R, 3, dtype=torch.float16, device=dev),
            "ended": torch.zeros(T, G, dtype=torch.bool, device=dev),
            "outcome": torch.zeros(T, G, dtype=torch.int8, device=dev),
        }
        # (game ends, gathered on the host while playing and sent once per iteration)
        self._ended = torch.zeros(T, G, dtype=torch.bool)
        self._outcome = torch.zeros(T, G, dtype=torch.int8)
        self.boot = {"valid": None, "first": None, "probs": None}
        self.bad_rows = torch.zeros((), dtype=torch.long, device=device)
        self.truncated = torch.zeros((), dtype=torch.long, device=device)  # (decisions with more events than the model reads)

    def stats(self) -> dict:
        out = {}
        for e in self.envs:
            for k, v in e.stats().items():
                out[k] = out.get(k, 0) + v
        return out

    def close(self) -> None:
        for e in self.envs:
            e.close()

    def _forward(self, model, obs: dict, h: torch.Tensor, amp: bool):
        o = {k: (v.to(self.device, non_blocking=True) if self.device.type != "cpu" else v.clone()) for k, v in obs.items()}
        self.truncated = self.truncated + (o["n_events"] > EVENT_CAP).sum()
        o["events"], o["n_events"] = trim_events(o["events"], o["n_events"])
        valid = o["valid"].bool()
        first = o["first"].bool() & valid  # (a row's flags count only on a decision)
        h_prev = torch.where(first[:, None], torch.zeros_like(h), h)
        legal = o["legal"].clone()
        legal[~valid, 0] = 1  # (invalid rows: a dummy legal slot, so their outputs stay finite)
        logits, value, h_new = (self.step or act_step)(model, o["ids"], o["floats"], o["events"], o["n_events"], legal, h_prev, amp=amp)
        return o, valid, first, h_prev, logits, value, h_new

    @torch.no_grad()
    def run(self, model, amp: bool, generator: torch.Generator) -> dict:
        model.eval()
        b = self.buf
        pending = [None] * len(self.envs)
        for t in range(self.turns):
            for i, env in enumerate(self.envs):
                (r0, r1), (g0, g1) = self.rows[i], self.gm[i]
                if pending[i] is not None:  # (this lane's previous step, run while the other lanes' forwards ran)
                    pending[i].wait()
                    pending[i] = None
                    self._ended[t - 1, g0:g1] = self.obs[i]["ended"].bool()
                    self._outcome[t - 1, g0:g1] = self.obs[i]["outcome"]
                o, valid, first, h_prev, logits, value, h_new = self._forward(model, self.obs[i], self.h[r0:r1], amp)
                # (a row whose outputs are not finite plays uniformly over its legal slots, counted: sampling must not crash)
                bad = torch.isnan(logits).any(-1) | ~torch.isfinite(logits).any(-1) | ~torch.isfinite(value).all(-1) | ~torch.isfinite(h_new).all(-1)
                legal_m = o["legal"].bool()
                legal_m[~valid, 0] = True
                logits = torch.where(bad[:, None], torch.where(legal_m, 0.0, float("-inf")), logits)
                value = torch.where(bad[:, None], torch.zeros_like(value), value)
                h_new = torch.where(bad[:, None], torch.zeros_like(h_new), h_new)
                self.bad_rows = self.bad_rows + (bad & valid).sum()
                logp = torch.log_softmax(logits, -1)
                action = torch.multinomial(logp.exp(), 1, generator=generator).squeeze(-1)
                act_host = action.to(torch.uint8).cpu()  # (waits for this lane's forward; the other lanes' steps run meanwhile)
                pending[i] = _Stepper(env, act_host)
                b["ids"][t, r0:r1] = o["ids"]
                b["floats"][t, r0:r1] = o["floats"].half()
                b["events"][t, r0:r1] = o["events"]
                b["n_events"][t, r0:r1] = o["n_events"]
                b["legal"][t, r0:r1] = o["legal"]
                b["valid"][t, r0:r1] = valid
                b["forced"][t, r0:r1] = o["forced"].bool()
                b["first"][t, r0:r1] = first
                b["h"][t, r0:r1] = h_prev.half()
                b["action"][t, r0:r1] = action
                b["logp"][t, r0:r1] = logp.clamp_min(NEG)
                b["probs"][t, r0:r1] = torch.softmax(value, -1).half()
                self.h[r0:r1] = torch.where(valid[:, None], h_new, h_prev)
        for i in range(len(self.envs)):
            g0, g1 = self.gm[i]
            pending[i].wait()
            self._ended[self.turns - 1, g0:g1] = self.obs[i]["ended"].bool()
            self._outcome[self.turns - 1, g0:g1] = self.obs[i]["outcome"]
        b["ended"].copy_(self._ended)
        b["outcome"].copy_(self._outcome)
        # the next decisions' predictions, to bootstrap the games still running
        vs, fs, ps = [], [], []
        for i in range(len(self.envs)):
            r0, r1 = self.rows[i]
            o, valid, first, _, _, value, _ = self._forward(model, self.obs[i], self.h[r0:r1], amp)
            value = torch.where(torch.isfinite(value).all(-1, keepdim=True), value, torch.zeros_like(value))
            vs.append(valid); fs.append(first); ps.append(torch.softmax(value, -1))
        self.boot = {"valid": torch.cat(vs), "first": torch.cat(fs), "probs": torch.cat(ps)}
        return b


def act_step(model, ids, floats, events, n_events, legal, h_prev, amp: bool):
    """The acting forward (compiled by FastStep in the trainer)."""
    with torch.autocast(h_prev.device.type, dtype=torch.bfloat16, enabled=amp):
        logits, value, h_new = model.step(ids, floats, events, n_events, legal, h_prev)
    return logits.float(), value.float(), h_new.float()


# ---------------------------------------------------------------- targets


@torch.no_grad()
def targets(b: dict, boot: dict, lam_adv: float, lam_val: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Advantages [T, R] and outcome targets [T, R, 3] (from each row's player's side: win, loss, tie), going backward
    through each row's decisions; an `ended` game's outcome is the next step for its players' last decisions."""
    T, R = b["valid"].shape
    dev = b["valid"].device
    probs = b["probs"].float()
    v = probs[..., 0] - probs[..., 1]
    player = torch.arange(R, device=dev) % 2
    game = torch.arange(R, device=dev) // 2
    adv = torch.zeros(T, R, device=dev)
    tgt = torch.zeros(T, R, 3, device=dev)
    # the successor of each row's latest decision: the bootstrap (a running game), or nothing (own value: no signal)
    has = boot["valid"] & ~boot["first"]
    next_v = torch.where(has, boot["probs"][:, 0] - boot["probs"][:, 1], torch.full((R,), float("nan"), device=dev))
    next_p = torch.where(has[:, None], boot["probs"], torch.full((R, 3), float("nan"), device=dev))
    next_g = next_p.clone()
    next_a = torch.zeros(R, device=dev)
    for t in range(T - 1, -1, -1):
        ended = b["ended"][t][game]
        o = b["outcome"][t][game].long()  # P1's side: 1, -1, 0
        mine = torch.where(player == 0, o, -o)
        onehot = torch.stack([(mine == 1), (mine == -1), (mine == 0)], -1).float()
        next_v = torch.where(ended, mine.float(), next_v)
        next_p = torch.where(ended[:, None], onehot, next_p)
        next_g = torch.where(ended[:, None], onehot, next_g)
        next_a = torch.where(ended, torch.zeros_like(next_a), next_a)
        valid = b["valid"][t]
        vt = v[t]
        nv = torch.where(torch.isnan(next_v), vt, next_v)
        a_t = (nv - vt) + lam_adv * next_a
        np_ = torch.where(torch.isnan(next_p), probs[t], next_p)
        ng = torch.where(torch.isnan(next_g), probs[t], next_g)
        g_t = (1 - lam_val) * np_ + lam_val * ng
        adv[t] = torch.where(valid, a_t, 0.0)
        tgt[t] = torch.where(valid[:, None], g_t, 0.0)
        next_v = torch.where(valid, vt, next_v)
        next_p = torch.where(valid[:, None], probs[t], next_p)
        next_g = torch.where(valid[:, None], g_t, next_g)
        next_a = torch.where(valid, a_t, next_a)
    return adv, tgt


def cap_and_filter(adv: torch.Tensor, eligible: torch.Tensor, cap_quantile: float, filter_quantile: float, filter_min: float,
                   rescale: str = "none"):
    """Winsorizes the advantages and selects the decisions to train on. cap_quantile < 1: each |A| is capped at that quantile
    of the eligible decisions' |A| (sign kept; the largest advantages are mostly luck: luck_diagnostics.py). Then keeps the
    eligible decisions whose capped |A| is at least the filter_quantile of the capped values and at least filter_min.
    rescale "rms": the capped advantages are multiplied by sqrt(mean A^2 / mean capped A^2) over the kept decisions, so the
    policy term's gradient keeps its size (the gradient's norm is noise-dominated: it scales with the advantages' RMS) and
    the magnet and KL terms keep their weight relative to it (at most x2); "none": no rescaling.
    Returns (advantages to train on, keep mask, threshold, cap, scale; cap is inf when not capping)."""
    absadv = adv.abs()[eligible].float()
    if absadv.numel() == 0:
        return adv, eligible & False, filter_min, float("inf"), 1.0
    sample = absadv[torch.randperm(absadv.numel(), device=adv.device)[:1_000_000]]
    cap = float(torch.quantile(sample, cap_quantile)) if cap_quantile < 1.0 else float("inf")
    raw = adv
    if cap < float("inf"):
        adv = adv.clamp(-cap, cap)
        sample = sample.clamp_max(cap)
    thr = max(float(torch.quantile(sample, filter_quantile)), filter_min)
    keep = eligible & (adv.abs() >= thr)
    scale = 1.0
    if rescale == "rms" and cap < float("inf") and bool(keep.any()):
        scale = float(((raw[keep].float() ** 2).mean() / (adv[keep].float() ** 2).mean().clamp_min(1e-30)).sqrt())
        scale = min(scale, 2.0)  # (a safeguard: a small iteration with a few huge game-end advantages could inflate it)
        adv = adv * scale
    elif rescale not in ("none", "rms"):
        raise ValueError(f"rescale: {rescale}")
    return adv, keep, thr, cap, scale


def make_chunks_gpu(valid: torch.Tensor, first: torch.Tensor, length: int) -> torch.Tensor:
    """make_chunks on the device, without a loop: [N, length, 2] (t, r), the same chunks in the same order."""
    vr = valid.t()  # [R, T]: row-major order is make_chunks' (row by row, then time)
    r_idx, t_idx = torch.nonzero(vr, as_tuple=True)
    n = r_idx.numel()
    if n == 0:
        return torch.zeros((0, length, 2), dtype=torch.long, device=valid.device)
    f = first.t()[r_idx, t_idx]
    new_seg = torch.ones(n, dtype=torch.bool, device=valid.device)
    new_seg[1:] = (r_idx[1:] != r_idx[:-1]) | f[1:]
    seg = torch.cumsum(new_seg.long(), 0) - 1
    seg_start = torch.nonzero(new_seg).squeeze(1)
    pos = torch.arange(n, device=valid.device) - seg_start[seg]
    k = pos % length
    chunk = torch.cumsum((k == 0).long(), 0) - 1
    out = torch.full((int(chunk[-1]) + 1, length, 2), -1, dtype=torch.long, device=valid.device)
    out[chunk, k, 0] = t_idx
    out[chunk, k, 1] = r_idx
    return out


def make_chunks(valid: np.ndarray, first: np.ndarray, length: int) -> np.ndarray:
    """[N, length, 2] (t, r) of `length` consecutive decisions of one row in one game; -1 pads."""
    T, R = valid.shape
    chunks = []
    for r in range(R):
        ts = np.nonzero(valid[:, r])[0]
        if len(ts) == 0:
            continue
        starts = np.nonzero(first[ts, r])[0]
        bounds = sorted(set([0, *starts.tolist(), len(ts)]))
        for a, z in zip(bounds[:-1], bounds[1:]):
            seg = ts[a:z]
            for i in range(0, len(seg), length):
                c = np.full((length, 2), -1, dtype=np.int64)
                part = seg[i:i + length]
                c[: len(part), 0] = part
                c[: len(part), 1] = r
                chunks.append(c)
    return np.stack(chunks) if chunks else np.zeros((0, length, 2), dtype=np.int64)


# ---------------------------------------------------------------- the update


def decision_terms(model, h, ids, floats, events, n_events, legal_u8, m, first, sel, vmask, a, lp_old, A, tgt_k, magnet,
                   amp: bool, clip: float, kl_coef: float):
    """One decision step of a batch of chunks: the network's step and that step's loss terms (sums over the batch).
    A pure function of tensors (magnet a 0-d tensor), so torch.compile turns it into a few fused kernels (FastStep)."""
    h = torch.where(first[:, None], torch.zeros_like(h), h)
    with torch.autocast(h.device.type, dtype=torch.bfloat16, enabled=amp):
        logits, value, h_new = model.step(ids, floats.float(), events, n_events, legal_u8, h)
    h = torch.where(m[:, None], h_new.float(), h)
    legal = legal_u8 > 0
    logp = torch.log_softmax(logits.float().masked_fill(~legal, NEG), -1)
    p = logp.exp()
    # (rows outside the selection get a ratio of 1 and no advantage: finite values, so a zero gradient stays zero)
    lp_a = logp.gather(-1, a[:, None]).squeeze(-1)
    lpb_a = torch.where(sel, lp_old.gather(-1, a[:, None]).squeeze(-1), lp_a.detach())
    ratio = torch.exp(lp_a - lpb_a)
    A = torch.where(sel, A, torch.zeros_like(lp_a))
    surr = -torch.minimum(ratio * A, ratio.clamp(1 - clip, 1 + clip) * A)
    logp_b = torch.where(sel[:, None], lp_old, logp.detach())
    kl_b = (p * (logp - logp_b)).masked_fill(~legal, 0).sum(-1)
    n_legal = legal.sum(-1).clamp_min(1).float()
    neg_ent = (p * logp).masked_fill(~legal, 0).sum(-1)
    kl_u = neg_ent + torch.log(n_legal)
    term = surr + kl_coef * kl_b + magnet * kl_u
    fsel = sel.float()
    fv = vmask.float()
    vt = -(tgt_k * torch.log_softmax(value.float(), -1)).sum(-1)
    clip_c = (((ratio.detach() - 1).abs() > clip).float() * fsel).sum()
    return (h, (term * fsel).sum(), fsel.sum(), (vt * fv).sum(), fv.sum(), clip_c, (kl_b.detach() * fsel).sum(),
            (-neg_ent.detach() * fsel).sum())


class FastStep:
    """decision_terms compiled (torch.compile, static shapes), checked against the eager version on a real batch before use;
    any failure (no compiler on the machine, a compile error, a mismatch, an error at a later shape) falls back to eager
    for the rest of the run, logged. The trainer pads every batch to one size, so it compiles a handful of shapes."""

    def __init__(self, enabled: bool, say, fn=None):
        self.say = say
        self.eager = fn or decision_terms
        self.fn = None
        if enabled:
            try:
                self.fn = torch.compile(self.eager, dynamic=False)
            except Exception as e:  # noqa: BLE001
                say(f"torch.compile unavailable ({type(e).__name__}: {str(e)[:200]}): eager")

    def __call__(self, *a, **kw):
        if self.fn is not None:
            try:
                return self.fn(*a, **kw)
            except Exception as e:  # noqa: BLE001
                self.say(f"compiled step failed ({type(e).__name__}: {str(e)[:300]}): eager from now on")
                self.fn = None
        return self.eager(*a, **kw)


def chunk_loss(model, b: dict, idx: torch.Tensor, adv: torch.Tensor, tgt: torch.Tensor, keep: torch.Tensor, args, magnet: float, amp: bool,
               policy_weight: float = 1.0, value_all: bool | None = None, step=None):
    """idx [B, L, 2] (rows of -1: padding); returns (loss, stats, n_pol), all tensors on the device (no host synchronisation
    inside: the caller reads them once). The recurrence starts from the recorded state at each chunk's first decision. The
    policy terms are averaged over the kept decisions, the value term over the kept ones (or every decision with value_all).
    `step`: a FastStep (default: eager decision_terms)."""
    step = step or decision_terms
    B, L, _ = idx.shape
    t, r = idx[..., 0], idx[..., 1]
    real = t >= 0
    tt, rr = t.clamp_min(0), r.clamp_min(0)
    h = b["h"][tt[:, 0], rr[:, 0]].float()
    value_all = args.value_all if value_all is None else value_all
    # every row of the batch gathered once ([B, L, ...]), then sliced per step
    g = {key: b[key][tt, rr] for key in ("ids", "floats", "events", "n_events", "legal", "first", "action", "logp")}
    g_adv, g_tgt, g_keep = adv[tt, rr].float(), tgt[tt, rr].float(), keep[tt, rr] & real
    g_first = g["first"] & real
    mag = torch.as_tensor(magnet, dtype=torch.float32, device=h.device)
    zero = torch.zeros((), device=h.device)
    sums = [zero] * 7
    for k in range(L):
        m, sel = real[:, k], g_keep[:, k]
        out = step(model, h, g["ids"][:, k], g["floats"][:, k], g["events"][:, k], g["n_events"][:, k], g["legal"][:, k], m, g_first[:, k],
                   sel, m.clone() if value_all else sel, g["action"][:, k], g["logp"][:, k].float(), g_adv[:, k], g_tgt[:, k], mag,
                   amp=amp, clip=float(args.clip), kl_coef=float(args.kl_behavior))
        h = out[0]
        sums = [s_ + o for s_, o in zip(sums, out[1:])]
    pol_sum, n_pol, val_sum, n_val, clip_sum, kl_sum, ent_sum = sums
    loss = policy_weight * pol_sum / n_pol.clamp_min(1) + args.value_weight * val_sum / n_val.clamp_min(1)
    d = n_pol.clamp_min(1)
    stats = {"clip_frac": clip_sum.detach() / d, "kl_behavior": kl_sum.detach() / d, "entropy": ent_sum.detach() / d, "n": n_pol + n_val}
    return loss, stats, n_pol


def check_compiled(model, collector, b: dict, args, amp: bool, train_step: FastStep, act: FastStep, chunks_per_step: int, say) -> None:
    """Runs the compiled steps once on the first iteration's data (this also compiles them at the run's shapes) and compares
    them with eager: the loss, the gradient, the acting outputs. A failure or a mismatch turns compilation off."""
    if train_step.fn is None and act.fn is None:
        say("compiled steps: off (eager)")
        return
    t0 = time.time()
    dev = collector.device
    T, R = b["valid"].shape
    idx = make_chunks_gpu(b["valid"], b["first"], args.chunk)[:chunks_per_step]
    pad = torch.full((chunks_per_step, args.chunk, 2), -1, dtype=torch.long, device=dev)
    pad[: len(idx)] = idx
    g = torch.Generator(device=dev).manual_seed(0)
    adv = torch.randn(T, R, device=dev, generator=g) * 0.1
    tgt = torch.softmax(torch.randn(T, R, 3, device=dev, generator=g), -1)
    keep = b["valid"] & ~b["forced"]
    model.train()

    def run(step):
        model.zero_grad(set_to_none=True)
        loss, _, _ = chunk_loss(model, b, pad, adv, tgt, keep, args, 0.03, amp, step=step)
        loss.backward()
        grad = torch.cat([p.grad.flatten().float() for p in model.parameters() if p.grad is not None])
        model.zero_grad(set_to_none=True)
        return loss.detach().float(), grad

    msg = []
    # training step: compiled vs eager on one real batch (they agree to ~1e-3 in practice; a real error is far larger)
    if train_step.fn is not None:
        try:
            le, ge = run(None)
            if not (bool(torch.isfinite(le)) and bool(torch.isfinite(ge).all())):
                raise RuntimeError("the eager reference is not finite (the weights?): nothing to compare against")
            lc, gc = run(train_step)
            dl = float((lc - le).abs() / (1 + le.abs()))
            dg = float((gc - ge).norm() / ge.norm().clamp_min(1e-12))
            if not (dl < 1e-2 and dg < 5e-2):
                raise RuntimeError(f"mismatch: loss {dl:.2e}, gradient {dg:.2e} (relative)")
            msg.append(f"training on (vs eager: loss {dl:.1e}, gradient {dg:.1e})")
        except Exception as e:  # noqa: BLE001
            train_step.fn = None
            model.zero_grad(set_to_none=True)
            msg.append(f"training OFF, eager ({type(e).__name__}: {str(e)[:200]})")
    # acting: compiled vs eager, judged against bf16's own rounding (eager bf16 vs eager fp32): the largest difference over
    # thousands of rows grows with the batch, so a fixed threshold would reject correct compiled code at large batches
    if act.fn is not None:
        try:
            model.eval()
            r0, r1 = collector.rows[0]
            with torch.no_grad():
                outs = []
                for step, use_amp in ((None, amp), (act, amp), (None, False)):
                    collector.step = step
                    o, valid, _, _, logits, value, h_new = collector._forward(model, collector.obs[0], collector.h[r0:r1], use_amp)
                    outs.append((torch.softmax(logits, -1)[valid], torch.softmax(value, -1)[valid], h_new[valid]))
                collector.step = act
            eager, comp, full = outs

            def gap(x, y):
                return [float((a_ - b_).abs().max()) if a_.numel() else 0.0 for a_, b_ in zip(x, y)]

            d, noise = gap(comp, eager), gap(eager, full)  # (compiled vs eager; eager bf16 vs fp32)
            names = ("policy", "value", "state")
            floors = (2e-2, 2e-2, 5e-2)
            bad = [f"{n} {x:.2e} (bf16 rounding alone {y:.2e})" for n, x, y, f in zip(names, d, noise, floors) if x > max(f, 3 * y)]
            if bad:
                raise RuntimeError("mismatch beyond bf16 rounding: " + ", ".join(bad))
            msg.append(f"acting on (vs eager: policy {d[0]:.1e}, value {d[1]:.1e}; bf16 rounding alone: policy {noise[0]:.1e}, "
                       f"value {noise[1]:.1e})")
        except Exception as e:  # noqa: BLE001
            act.fn = None
            collector.step = act
            msg.append(f"acting OFF, eager ({type(e).__name__}: {str(e)[:300]})")
    say(f"compiled steps: {'; '.join(msg)}; {time.time() - t0:.0f} s to compile and check")
    model.train()


class GpuMonitor:
    """The GPU's busy share (nvidia-smi's utilization, sampled every 0.2 s in the background), averaged over time windows."""

    def __init__(self, device: torch.device):
        self.samples = collections.deque(maxlen=200_000)
        self.proc = None
        if device.type != "cuda" or shutil.which("nvidia-smi") is None:
            return
        sel = None
        try:  # (nvidia-smi's numbering can differ from CUDA's: the GPU's UUID names it either way)
            u = str(torch.cuda.get_device_properties(device).uuid)
            sel = u if u.startswith("GPU-") else "GPU-" + u
        except Exception:  # noqa: BLE001
            if not os.environ.get("CUDA_VISIBLE_DEVICES"):
                sel = str(device.index or 0)
        cmd = ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits", "-lms", "200"] + (["-i", sel] if sel else [])
        try:
            self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        except OSError:
            return
        atexit.register(self.proc.terminate)
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.proc.stdout:
            try:
                self.samples.append((time.time(), float(line.strip().split(",")[0])))
            except ValueError:
                pass

    def report(self, windows) -> str:
        parts = []
        snap = list(self.samples)
        for a, b, name in windows:
            v = [u for t, u in snap if a <= t <= b]
            if v:
                parts.append(f"{name} {sum(v) / len(v):.0f}%")
        return (" | GPU busy " + " ".join(parts)) if parts else ""


def lr_schedule(seen: float, decisions_per_step: int, start_iteration: float = 1.0) -> tuple[float, float]:
    """Ataraxos's schedules at its equivalent iteration i (5M decisions each, from `start_iteration`)."""
    i = start_iteration + seen / 5e6
    scale = math.sqrt(decisions_per_step / 24576)
    lr = min(max(0.5 / i ** 1.1, 5e-6), 1e-4) * scale
    magnet = 0.05 / i ** 0.3
    return lr, magnet


def probe_chunks(model, collector, args, device, amp: bool) -> int:
    """The largest number of chunks per step whose forward + backward fits in ~85% of GPU memory (CPU: --batch-chunks)."""
    if device.type != "cuda":
        return args.batch_chunks
    total = torch.cuda.get_device_properties(device).total_memory
    b = collector.buf
    T, R = b["valid"].shape
    for n in (4096, 3072, 2048, 1536, 1024, 768, 512, 384, 256, 128, 64):
        idx = torch.stack([torch.randint(0, T, (n, args.chunk)), torch.randint(0, R, (n, args.chunk))], -1).to(device)
        adv = torch.ones(T, R, device=device)
        tgt = torch.full((T, R, 3), 1 / 3, device=device)
        keep = torch.ones(T, R, dtype=torch.bool, device=device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        try:
            model.train()
            loss, _, _ = chunk_loss(model, b, idx, adv, tgt, keep, args, 0.01, amp)
            loss.backward()
            model.zero_grad(set_to_none=True)
            peak = torch.cuda.max_memory_allocated(device)
            if peak < 0.85 * total:
                return n
        except torch.OutOfMemoryError:
            model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
    return 64


# ---------------------------------------------------------------- main


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    root = Path(__file__).resolve().parents[2]
    ap.add_argument("--tables", default=str(root / "selfplay" / "data" / "tables"), help="an export folder with tables/ (export_recurrent.py)")
    ap.add_argument("--teams-a", default=str(root / "duel" / "teamset"))
    ap.add_argument("--teams-b", default=str(root / "selfplay" / "data" / "teams" / "hl_05_26" / "gen1ou"))
    ap.add_argument("--share-a", type=float, default=0.5)
    ap.add_argument("--games", type=int, default=4096)
    ap.add_argument("--turns", type=int, default=64, help="turns per game per iteration")
    ap.add_argument("--threads", type=int, default=0, help="environment threads (0: the CPUs)")
    ap.add_argument("--lanes", type=int, default=2, help="environments the games are split into: one steps on the CPU while the GPU "
                                                         "runs another's forward")
    ap.add_argument("--compile", choices=("auto", "on", "off"), default="auto", help="torch.compile the network's steps, checked against "
                                                                                    "eager on the first iteration (auto: on CUDA)")
    ap.add_argument("--fused-adam", choices=("auto", "on", "off"), default="auto", help="auto: on CUDA")
    ap.add_argument("--chunk", type=int, default=8)
    ap.add_argument("--lr-scale", type=float, default=1.0, help="a multiplier on the scheduled learning rate")
    ap.add_argument("--accum", type=int, default=1, help="batches per gradient step (gradient accumulation: a larger batch in the "
                                                         "memory of one; the learning rate scales with sqrt(batch) as before)")
    ap.add_argument("--batch-chunks", type=int, default=0, help="chunks per gradient step (0: as many as fit; CPU default 64)")
    ap.add_argument("--iterations", type=int, default=1_000_000)
    ap.add_argument("--lambda-adv", type=float, default=0.5)
    ap.add_argument("--lambda-value", type=float, default=0.8)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--grad-clip", type=float, default=0.267)
    ap.add_argument("--kl-behavior", type=float, default=0.1)
    ap.add_argument("--value-weight", type=float, default=1.0)
    ap.add_argument("--value-all", action="store_true", help="value loss on every decision (Ataraxos: only on the kept ones)")
    ap.add_argument("--filter-quantile", type=float, default=0.5, help="keep |advantage| >= this quantile (Ataraxos 0.75)")
    ap.add_argument("--filter-min", type=float, default=0.01)
    ap.add_argument("--adv-cap-quantile", type=float, default=1.0, help="cap each |advantage| at this quantile of the iteration's "
                                                                       "(winsorizing; the largest are mostly luck); 1: no cap")
    ap.add_argument("--adv-rescale", choices=("none", "rms"), default="none", help="with a cap: rms rescales the capped advantages to "
                                                                                    "the uncapped RMS (the policy gradient keeps its size)")
    ap.add_argument("--target-kl", type=float, default=0.01, help="the policy's change per iteration the adaptive learning rate aims at")
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--max-turns", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--layers", type=int, default=7)
    ap.add_argument("--width", type=int, default=288)
    ap.add_argument("--ff", type=int, default=864)
    ap.add_argument("--init", default=None, help="start from a SelfPlayModel checkpoint (distill_selfplay.py's, or an ema_*.pt): its size "
                                                 "and weights (its EMA when it has one)")
    ap.add_argument("--start-iteration", type=float, default=None, help="the Ataraxos iteration the learning-rate and magnet schedules "
                                                                        "start at (default: 1 from scratch, 50 with --init)")
    ap.add_argument("--value-warmup", type=int, default=None, help="first iterations that train only the value head "
                                                                   "on every decision, the policy fixed (default: 0 from scratch, 3 with --init)")
    ap.add_argument("--eval-opponent", action="append", default=[], help="NAME=sp:PATH or NAME=pv:PATH (evaluate.py); repeatable "
                                                                          "(default: w10000, the 1.3M reference model in selfplay/models; "
                                                                          "'none': no opponent). With --init, init=sp:INIT is added")
    ap.add_argument("--eval-every", type=int, default=0, help="iterations between evaluations (0: every --eval-minutes instead)")
    ap.add_argument("--eval-minutes", type=float, default=30.0, help="minutes of training between evaluations (with --eval-every 0; "
                                                                     "0 and --eval-every 0: none)")
    ap.add_argument("--save-minutes", type=float, default=5.0, help="minutes between checkpoints (latest.pt); also after the last iteration")
    ap.add_argument("--eval-games", type=int, default=1000)
    ap.add_argument("--eval-temperature", type=float, default=1.0, help="0: argmax")
    ap.add_argument("--eval-seed", type=int, default=12345, help="the same seed plays the same team pairs every time")
    args = ap.parse_args()
    if args.start_iteration is None:
        args.start_iteration = 50.0 if args.init else 1.0
    if args.value_warmup is None:
        args.value_warmup = 3 if args.init else 0

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    amp = device.type == "cuda"
    torch.manual_seed(args.seed)
    threads = args.threads or available_cpus()  # (a container's quota, not the host's cores)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    envs = make_envs(args.games, threads, args.seed, args.tables, (args.teams_a, args.teams_b), lanes=args.lanes, share_a=args.share_a,
                     max_turns=args.max_turns)
    if args.init:
        model = evalmod.load_selfplay(args.init, device).train()
        args.width, args.layers, args.ff = model.cfg.d, model.cfg.layers, model.cfg.ff
    else:
        model = SelfPlayModel(Config(d=args.width, layers=args.layers, ff=args.ff)).to(device)
    ema = SelfPlayModel(model.cfg).to(device)
    ema.load_state_dict(model.state_dict())
    ema.requires_grad_(False)
    # (fused: one kernel for every parameter, and it skips a step whose gradient is not finite on the GPU, without a host read)
    fused = args.fused_adam == "on" or (args.fused_adam == "auto" and device.type == "cuda")
    opt = torch.optim.Adam(model.parameters(), lr=1e-4, fused=fused)
    found_inf = torch.zeros((), device=device)
    if fused:
        opt.found_inf = found_inf
    state = {"iteration": 0, "seen": 0, "lr_mult": 1.0}
    latest = out / "latest.pt"
    if latest.exists():
        ck = torch.load(latest, map_location=device)
        model.load_state_dict(ck["model"])
        ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["opt"])
        state = ck["state"]
        log(out, f"resumed at iteration {state['iteration']} ({state['seen']:,} decisions)")
    log(out, f"model {count_parameters(model):,} parameters{' from ' + args.init if args.init else ''}; {args.games} games x {args.turns} turns "
             f"per iteration in {len(envs)} lanes on {threads} threads; teams {envs[0].pool_sizes()}; device {device}; schedules from iteration {args.start_iteration:g}, "
             f"value warm-up {args.value_warmup} iterations")
    # evaluation opponents (built once) and the log they write to
    opponents = []
    chosen = [] if args.eval_opponent == ["none"] else (args.eval_opponent or [f"w10000=pv:{evalmod.REFERENCE}"])
    specs = chosen + ([f"init=sp:{args.init}"] if args.init else [])
    for spec in specs:
        name, _, player = spec.partition("=")
        if not player:
            name, player = os.path.basename(spec.split(":", 1)[-1]), spec
        opponents.append((name, evalmod.make_player(player, device)))
    teams = (args.teams_a, args.teams_b)

    def run_eval(it: int) -> None:
        if not opponents:
            return
        ema.eval()
        cand = evalmod.SelfPlayPlayer(ema)
        for name, opp in opponents:
            r = evalmod.play(cand, opp, games=args.eval_games, tables=args.tables, teams=teams, share_a=args.share_a, threads=threads,
                             seed=args.eval_seed, temperature=args.eval_temperature, device=device, max_turns=args.max_turns)
            log(out, f"eval iter {it} vs {name}: {100 * r['score']:.1f}% ± {100 * r['se']:.1f} ({r['wins']}-{r['losses']}-{r['ties']} of "
                     f"{r['games']}, {r['seconds']} s)")
            with open(out / "eval.jsonl", "a") as f:
                f.write(json.dumps({"iteration": it, "seen": state["seen"], "opponent": name, **r}) + "\n")

    # (the value head only: the value token is an input of every attention layer, so moving it would move the policy too)
    value_params = {id(p) for p in model.value_head.parameters()}
    evaluating = bool(args.eval_every or args.eval_minutes)
    if evaluating and state["iteration"] == 0:
        run_eval(0)
    last_eval = last_save = time.time()
    dead = 0  # (iterations in a row whose every update was skipped)
    checked = False  # (the compiled steps checked against eager, on the first iteration's data)

    def save_latest() -> None:
        if not all(bool(torch.isfinite(p).all()) for p in model.parameters()):
            log(out, "not saving: the weights are not finite (latest.pt keeps the last good state)")
            return
        torch.save({"cfg": asdict(model.cfg), "model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "state": state,
                    "args": vars(args)}, latest.with_suffix(".tmp"))
        os.replace(latest.with_suffix(".tmp"), latest)
    say = lambda text: log(out, text)  # noqa: E731
    if args.accum > 1 or args.lr_scale != 1.0:
        say(f"gradient step: {args.accum} batch(es) per step (gradient accumulation); learning rate x{args.lr_scale:g} the schedule")
    compiling = args.compile == "on" or (args.compile == "auto" and device.type == "cuda")
    train_step = FastStep(compiling, say)
    act = FastStep(compiling, say, fn=act_step)
    collector = Collector(envs, device, model.cfg.d, args.turns, step=act)
    gpu = GpuMonitor(device)
    m_params, e_params = list(model.parameters()), list(ema.parameters())
    gen = torch.Generator(device=device).manual_seed(args.seed)
    chunks_per_step = args.batch_chunks or (64 if device.type != "cuda" else 0)
    # a stop (SIGTERM from the host, or Ctrl-C) saves the latest state first: checkpoints are otherwise minutes apart
    import signal

    def _stop(signum, frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _stop)
    try:
        while state["iteration"] < args.iterations:
            it = state["iteration"] + 1
            t0 = time.time()
            stats0 = collector.stats()
            b = collector.run(model, amp, gen)
            t_act = time.time() - t0
            if not chunks_per_step:
                chunks_per_step = probe_chunks(model, collector, args, device, amp)
                log(out, f"batch: {chunks_per_step} chunks of {args.chunk} decisions per step (measured)")
            if not checked:
                check_compiled(model, collector, b, args, amp, train_step, act, chunks_per_step, say)
                checked = True
            adv, tgt = targets(b, collector.boot, args.lambda_adv, args.lambda_value)
            eligible = b["valid"] & ~b["forced"]
            adv, keep, thr, cap, adv_scale = cap_and_filter(adv, eligible, args.adv_cap_quantile, args.filter_quantile, args.filter_min,
                                                            args.adv_rescale)
            chunks = make_chunks_gpu(b["valid"], b["first"], args.chunk)
            chunks = chunks[torch.randperm(len(chunks), device=device)]
            # a gradient step: --accum batches of chunks_per_step chunks (their gradients added; memory of one batch)
            group = chunks_per_step * args.accum
            n_steps = -(-len(chunks) // group)
            # (the last batch padded with empty chunks: every batch has one shape, so the compiled step is reused)
            n_batches = -(-len(chunks) // chunks_per_step)
            padded = torch.full((n_batches * chunks_per_step, args.chunk, 2), -1, dtype=torch.long, device=device)
            padded[: len(chunks)] = chunks
            n_dec = int(b["valid"].sum())
            lr, magnet = lr_schedule(state["seen"], group * args.chunk, args.start_iteration)
            warm = it <= args.value_warmup
            lr *= state["lr_mult"] * args.lr_scale
            for g in opt.param_groups:
                g["lr"] = lr
            model.train()
            t1 = time.time()
            zero = torch.zeros((), device=device)
            sums = {"loss": zero, "clip_frac": zero, "kl_behavior": zero, "entropy": zero, "skipped": zero}
            for s in range(n_steps):
                opt.zero_grad(set_to_none=True)
                first_b = s * args.accum
                parts = min(args.accum, n_batches - first_b)  # (the last step: only the batches that hold chunks)
                loss = zero
                st = {k: zero for k in ("clip_frac", "kl_behavior", "entropy")}
                for j in range(parts):
                    idx = padded[(first_b + j) * chunks_per_step:(first_b + j + 1) * chunks_per_step]
                    part, pst, n_pol = chunk_loss(model, b, idx, adv, tgt, keep, args, magnet, amp,
                                                  policy_weight=0.0 if warm else 1.0, value_all=True if warm else None, step=train_step)
                    (part / parts).backward()  # (a non-finite loss gives a non-finite gradient norm: the step is skipped below)
                    loss = loss + part.detach() / parts
                    st = {k: st[k] + pst[k] / parts for k in st}
                if warm:  # (value warm-up: only the value head moves)
                    for p in m_params:
                        if id(p) not in value_params:
                            p.grad = None
                gnorm = torch.nn.utils.clip_grad_norm_(m_params, args.grad_clip, foreach=True if fused else None)
                bad = ~torch.isfinite(gnorm) | ~torch.isfinite(loss.detach())
                if fused:  # (no host read: the fused kernel leaves the weights and moments untouched when found_inf is 1)
                    found_inf.copy_(bad.float())
                    opt.step()
                elif not bool(bad):
                    opt.step()
                with torch.no_grad():  # (EMA; after a skipped step the weights did not move)
                    torch._foreach_lerp_(e_params, m_params, 1 - args.ema)
                ok = ~bad
                sums["loss"] = sums["loss"] + torch.where(ok, loss.detach(), zero)
                for k in ("clip_frac", "kl_behavior", "entropy"):
                    sums[k] = sums[k] + torch.where(ok, st[k], zero)
                sums["skipped"] = sums["skipped"] + bad.float()
            sums = {k: float(v) for k, v in sums.items()}  # (one read of the iteration's statistics)
            skipped = int(sums["skipped"])
            steps = n_steps - skipped
            t_train = time.time() - t1
            dead = dead + 1 if (steps == 0 and skipped > 0) else 0
            if dead >= 3:
                log(out, f"stopping: 3 iterations in a row without a finite update (the weights or the data are not finite); "
                         f"latest.pt holds the last good state")
                raise SystemExit(1)
            # the policy's change this iteration, on a sample of its decisions: drives the adaptive learning rate
            with torch.no_grad():
                sample = chunks[: min(len(chunks), max(64, chunks_per_step // 4))]
                _, st_after, _ = chunk_loss(model, b, sample, adv, tgt, eligible, args, 0.0, amp, step=train_step)
            kl_iter = float(st_after["kl_behavior"])
            if warm:
                pass
            elif kl_iter > 2 * args.target_kl:
                state["lr_mult"] = max(0.05, state["lr_mult"] / 1.5)
            elif kl_iter < 0.5 * args.target_kl:
                state["lr_mult"] = min(1.0, state["lr_mult"] * 1.5)
            state["iteration"] = it
            state["seen"] += n_dec
            s1 = collector.stats()
            t_end = time.time()
            games = s1["games"] - stats0["games"]
            p1 = (s1["p1_wins"] - stats0["p1_wins"] + 0.5 * (s1["ties"] - stats0["ties"])) / max(games, 1)
            mem = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0.0
            log(out, f"iter {it}{' (value warm-up)' if warm else ''} decisions {n_dec:,} (kept {int(keep.sum()):,}, |A| >= {thr:.4f}{f', capped at {cap:.4f}' if cap < float('inf') else ''}{f' x{adv_scale:.3f}' if adv_scale != 1.0 else ''}) games {games} P1 {p1:.3f} | "
                     f"loss {sums['loss'] / max(steps, 1):.4f} entropy {sums['entropy'] / max(steps, 1):.3f} clip {sums['clip_frac'] / max(steps, 1):.3f} "
                     f"KL(step) {sums['kl_behavior'] / max(steps, 1):.4f} KL(iter) {kl_iter:.4f} | lr {lr:.2e} (x{state['lr_mult']:.2f}) magnet {magnet:.4f} "
                     f"steps {steps}{f' (skipped {skipped}: not finite)' if skipped else ''} | act {t_act:.1f}s train {t_train:.1f}s "
                     f"other {t_end - t0 - t_act - t_train:.1f}s ({n_dec / (t_end - t0):,.0f} decisions/s) mem {mem:.1f} GiB"
                     + gpu.report(((t0, t0 + t_act, "act"), (t1, t1 + t_train, "train"), (t0, t_end, "iteration")))
                         + (f" | rows with non-finite outputs so far {int(collector.bad_rows)}" if int(collector.bad_rows) else "")
                         + (f" | decisions over {EVENT_CAP} events so far {int(collector.truncated)} (the latest {EVENT_CAP} read)"
                            if int(collector.truncated) else "")
                         + (f" | engine errors so far {s1['engine_errors']}" if s1["engine_errors"] else ""))
            # (a full checkpoint is ~16 bytes a parameter: written every --save-minutes, not every iteration)
            if time.time() - last_save >= 60 * args.save_minutes or state["iteration"] >= args.iterations:
                save_latest()
                last_save = time.time()
            if it % 100 == 0:
                torch.save({"cfg": asdict(model.cfg), "model": ema.state_dict()}, out / f"ema_{it}.pt")
            due = (it % args.eval_every == 0) if args.eval_every else (args.eval_minutes > 0 and time.time() - last_eval >= 60 * args.eval_minutes)
            if evaluating and due:
                run_eval(it)
                last_eval = time.time()

    except KeyboardInterrupt:
        log(out, f"stopped at iteration {state['iteration']}: saving latest.pt")
    finally:
        if state["iteration"] > 0:
            save_latest()

if __name__ == "__main__":
    main()
