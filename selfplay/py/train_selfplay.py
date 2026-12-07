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
from dataclasses import asdict, dataclass, field
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from teacher import FullWidthTeacher, GumbelTeacher, Particles
import luck as luckmod  # noqa: E402
from model import (CUM_GAMMAS, CUM_NAMES, EVENT_CAP, Config, SelfPlayModel, board_quantities, count_parameters,  # noqa: E402
                   katago_step_loss, katago_targets, trim_events)
from muon import MuonAdamW, set_optimizer_lr, split_muon_param_groups  # noqa: E402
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
    """One lane's environment step in the background (the library releases the GIL; its threads do the work). `pre`: work on
    the same environment before its step (the luck correction's re-runs of the turn), also in the background: its result is
    `self.result` (host tensors only: this thread never waits on the GPU)."""

    def __init__(self, env: Env, actions: torch.Tensor, pre=None):
        super().__init__(daemon=True)
        self.env, self.actions, self.pre, self.error, self.result = env, actions, pre, None, None
        self.start()

    def run(self):
        try:
            if self.pre is not None:
                self.result = self.pre()
            self.env.step(self.actions)
        except BaseException as e:  # noqa: BLE001 (re-raised in the main thread)
            self.error = e

    def wait(self):
        self.join()
        if self.error is not None:
            raise self.error
        return self.result


class _Actor(threading.Thread):
    """--overlap: one iteration's games played in the background by `model` (a copy of the learner's weights) while the learner
    trains on the previous iteration's. On CUDA it runs on its own high-priority stream: its small acting kernels go ahead of
    the learner's queued ones, and the learner's fill the GPU whenever the actor waits for the environments."""

    def __init__(self, collector, model, amp: bool, generator: torch.Generator, stream):
        super().__init__(daemon=True)
        self.collector, self.model, self.amp, self.generator, self.stream = collector, model, amp, generator, stream
        self.error, self.b, self.boot = None, None, None
        self.start()

    def run(self):
        try:
            if self.stream is not None:
                self.stream.wait_stream(torch.cuda.default_stream(self.stream.device))  # (the weights were copied there)
                with torch.cuda.stream(self.stream):
                    self.b = self.collector.run(self.model, self.amp, self.generator, publish=False)
            else:
                self.b = self.collector.run(self.model, self.amp, self.generator, publish=False)
            self.boot = self.collector.pending_boot
        except BaseException as e:  # noqa: BLE001 (re-raised in the main thread)
            self.error = e

    def wait(self) -> tuple[dict, dict]:
        """The buffer and its bootstrap predictions, ready for the learner's stream."""
        self.join()
        if self.error is not None:
            raise self.error
        if self.stream is not None:
            cur = torch.cuda.current_stream(self.stream.device)
            cur.wait_stream(self.stream)
            for v in self.boot.values():  # (made on the actor's stream, used and freed on the learner's)
                if isinstance(v, torch.Tensor):
                    v.record_stream(cur)
        return self.b, self.boot


class Collector:
    """Plays the games; keeps each row's recurrent state across iterations. `env`: one Env or a list of them (lanes, from
    make_envs): each lane's step runs in the background while the next lane's forward runs on the GPU, so the GPU does not
    wait for the environment. `step`: a FastStep for the acting forward (default: eager)."""

    def __init__(self, env, device: torch.device, d: int, turns: int, step=None, v2=None, cfg=None):
        """v2: the v2 options (V2Options) or None; cfg: the model's Config (class counts for the opponent-action labels)."""
        self.envs = list(env) if isinstance(env, (list, tuple)) else [env]
        self.v2 = v2 or V2Options()
        self.n_moves, self.n_species = (cfg.n_moves, cfg.n_species) if cfg is not None else (168, 152)
        self.env = self.envs[0]
        self.device, self.turns, self.step = device, turns, step
        e0 = self.env
        self.rows = [(sum(e.rows for e in self.envs[:i]), sum(e.rows for e in self.envs[:i + 1])) for i in range(len(self.envs))]
        self.gm = [(sum(e.n_games for e in self.envs[:i]), sum(e.n_games for e in self.envs[:i + 1])) for i in range(len(self.envs))]
        R, G = self.rows[-1][1], self.gm[-1][1]
        self.R, self.G = R, G
        self.obs = [e.reset() for e in self.envs]
        self.h = torch.zeros(R, d, device=device)
        self.frozen = None  # (set_frozen: an exploiter's fixed opponent)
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
            # (v2) the opponent's action class this turn (Config.n_oppact; the last class: the opponent had no decision)
            "oppact": torch.zeros(T, R, dtype=torch.int16, device=dev),
        }
        v = self.v2
        if v.belief_weight or v.critic:  # (the opponent's true team: targets and the critic's input, never the policy's)
            self.buf["priv_ids"] = torch.zeros(T, R, e0.PRIV_IDS, dtype=torch.int16, device=dev)
            self.buf["priv_floats"] = torch.zeros(T, R, e0.PRIV_FLOATS, dtype=torch.float16, device=dev)
        if v.critic:
            self.buf["cprobs"] = torch.zeros(T, R, 3, dtype=torch.float16, device=dev)
        if v.cumulant_weight:  # (K) the cumulant predictions while playing (bootstraps), then the standardized targets
            n_cum = len(CUM_NAMES) * len(CUM_GAMMAS)
            self.buf["cum"] = torch.zeros(T, R, n_cum, dtype=torch.float32, device=dev)
            self.buf["cum_t"] = torch.zeros(T, R, n_cum, dtype=torch.float16, device=dev)
            self.buf["cum_ok"] = torch.zeros(T, R, dtype=torch.bool, device=dev)
        if v.luck_k:  # (the luck correction: the mean chance events [+ HP/faint deltas] of the turn re-run under luck_k fresh dice seeds)
            luck_dim = luckmod.N_OUT_HP if v.luck_hp else luckmod.N_OUT
            self.buf["luck_xbar"] = torch.zeros(T, R, luck_dim, dtype=torch.float16, device=dev)
            self.buf["luck_nb"] = torch.zeros(T, R, dtype=torch.uint8, device=dev)
            self.buf["ev_trunc"] = torch.zeros(T, R, dtype=torch.bool, device=dev)
        if v.ref_kl > 0:  # (v4 R-NaD: frozen moving-reference policy log-probs, rolled forward with its own memory)
            self.buf["ref_logp"] = torch.zeros(T, R, e0.SLOTS, dtype=torch.float16, device=dev)
        self.ref_model = None
        self.h_ref = torch.zeros(R, d, device=device) if v.ref_kl > 0 else None
        if v.dice_k:
            self.buf["dice_v"] = torch.zeros(T, R, dtype=torch.float32, device=dev)
            self.buf["dice_ok"] = torch.zeros(T, R, dtype=torch.bool, device=dev)
        if v.look_frac > 0:
            self.buf["q"] = torch.zeros(T, R, e0.SLOTS, dtype=torch.float16, device=dev)
            self.buf["q_ok"] = torch.zeros(T, R, dtype=torch.bool, device=dev)
        if v.exit_frac > 0:  # (v3: the teacher's targets at the searched decisions)
            self.buf["exit_t"] = torch.zeros(T, R, e0.SLOTS, dtype=torch.float16, device=dev)
            self.buf["exit_q"] = torch.zeros(T, R, e0.SLOTS, dtype=torch.float16, device=dev)
            self.buf["exit_v"] = torch.zeros(T, R, dtype=torch.float32, device=dev)
            self.buf["exit_ok"] = torch.zeros(T, R, dtype=torch.bool, device=dev)
            self.buf["exit_acted"] = torch.zeros(T, R, dtype=torch.bool, device=dev)
            self.teacher = (FullWidthTeacher(worlds=v.exit_worlds, chance=v.exit_chance, seed=v.seed, whole_teams=v.exit_whole_teams)
                            if v.exit_teacher == "fullwidth" else
                            GumbelTeacher(None, sims=v.exit_sims, m=v.exit_m, cscale=v.exit_cscale, seed=v.seed, rescale=v.exit_rescale))
        self.cpu_gen = torch.Generator().manual_seed(v.seed)
        self.branch_rows = 0  # (counterfactual steps taken, for the log)
        # (game ends, gathered on the host while playing and sent once per iteration)
        self._ended = torch.zeros(T, G, dtype=torch.bool)
        self._outcome = torch.zeros(T, G, dtype=torch.int8)
        self.boot = {"valid": None, "first": None, "probs": None}
        self.bad_rows = torch.zeros((), dtype=torch.long, device=device)
        self.truncated = torch.zeros((), dtype=torch.long, device=device)  # (decisions with more events than the model reads)

    def swap_buffer(self) -> None:
        """--overlap: the next run fills the other of two buffers (the learner trains on one while the actor fills the other)."""
        if not hasattr(self, "_bufs"):
            self._bufs = [self.buf, {k: torch.zeros_like(v) for k, v in self.buf.items()}]
        self.buf = self._bufs[1] if self.buf is self._bufs[0] else self._bufs[0]

    def stats(self) -> dict:
        out = {}
        for e in self.envs:
            for k, v in e.stats().items():
                out[k] = out.get(k, 0) + v
        return out

    def close(self) -> None:
        for e in self.envs:
            e.close()

    def set_frozen(self, model) -> None:
        """Exploiter training: in every game one player is `model`, fixed (P2 in even games, P1 in odd ones, so the learner
        plays both sides); its decisions are played but left out of the buffer (not trained on, not bootstrapped)."""
        self.frozen = model
        rows = torch.arange(self.R, device=self.device)
        self.frozen_side = (rows % 2) == ((rows // 2 + 1) % 2)
        self.h_frozen = torch.zeros(self.R, model.cfg.d, device=self.device)
        self.frozen_games, self.frozen_score = 0, 0.0

    def set_pool(self, model, frac: float) -> None:
        """v4 PFSP opponent pool: a `frac` share of games in each lane plays against `model` (one side frozen, alternating
        P2/P1 across games); the remaining games are pure self-play. Only the frozen side's rows are excluded from training."""
        self.frozen = model
        side = torch.zeros(self.R, dtype=torch.bool, device=self.device)
        for (r0, r1), (g0, g1) in zip(self.rows, self.gm):
            ng = g1 - g0
            npool = max(1, min(ng, round(ng * frac)))
            for g in range(npool):
                opp_p = (g + 1) % 2  # even pool games: learner P1, pool P2; odd: learner P2, pool P1
                side[r0 + 2 * g + opp_p] = True
        self.frozen_side = side
        self.h_frozen = torch.zeros(self.R, model.cfg.d, device=self.device)
        self.frozen_games, self.frozen_score = 0, 0.0

    def set_ref(self, model) -> None:
        """v4 R-NaD moving reference policy: tracked alongside the learner with its own recurrent state."""
        self.ref_model = model
        if self.h_ref is None:
            self.h_ref = torch.zeros(self.R, model.cfg.d, device=self.device)
        else:
            self.h_ref.copy_(self.h)

    def _frozen_logits(self, o, valid, first, logits, r0, r1, amp):
        """The frozen player's rows of this lane: its own policy (its own recurrent state), in place of the learner's."""
        fr = torch.nonzero(self.frozen_side[r0:r1] & valid).squeeze(1)
        if fr.numel() == 0:
            return logits
        g = fr + r0
        hp = torch.where(first[fr, None], torch.zeros_like(self.h_frozen[g]), self.h_frozen[g])
        legal = o["legal"][fr]
        lf, _, hn = act_step(self.frozen, o["ids"][fr], o["floats"][fr], o["events"][fr], o["n_events"][fr], legal, hp, amp=amp)
        self.h_frozen[g] = hn.float()
        logits = logits.clone()
        logits[fr] = lf.float().to(logits.dtype)
        return logits

    def _forward(self, model, obs: dict, h: torch.Tensor, amp: bool):
        o = {k: (v.to(self.device, non_blocking=True) if self.device.type != "cpu" else v.clone()) for k, v in obs.items()}
        self._last_ev_trunc = o["n_events"] > EVENT_CAP
        self.truncated = self.truncated + self._last_ev_trunc.sum()
        o["events"], o["n_events"] = trim_events(o["events"], o["n_events"])
        valid = o["valid"].bool()
        first = o["first"].bool() & valid  # (a row's flags count only on a decision)
        h_prev = torch.where(first[:, None], torch.zeros_like(h), h)
        legal = o["legal"].clone()
        legal[~valid, 0] = 1  # (invalid rows: a dummy legal slot, so their outputs stay finite)
        out = (self.step or act_step)(model, o["ids"], o["floats"], o["events"], o["n_events"], legal, h_prev, amp=amp,
                                      features=self.v2.critic or bool(self.v2.cumulant_weight))
        logits, value, h_new = out[:3]
        # (the value token's output: the critic's and the cumulant head's input)
        self.feat = out[3][:, -1].float() if (self.v2.critic or self.v2.cumulant_weight) else None
        return o, valid, first, h_prev, logits, value, h_new

    def _branch_values(self, model, env, rows: torch.Tensor, own: torch.Tensor, opp: torch.Tensor, seeds: torch.Tensor,
                       h_after: torch.Tensor, amp: bool) -> tuple[torch.Tensor, torch.Tensor]:
        """Counterfactual steps of this lane's rows (local indices) with the given slots and dice: the value of each outcome
        from the row's player's side (P(win) - P(loss) at its next decision, or the game's result), and whether there is one
        (a decision or a game end)."""
        out = env.branch(rows // 2, rows % 2, own, opp, seeds)
        ob = {k: v.to(self.device) for k, v in out.items()}
        self.branch_rows += int(rows.numel())
        valid = ob["valid"].bool()
        ev, nev = trim_events(ob["events"], ob["n_events"])
        legal = ob["legal"].clone()
        legal[~valid, 0] = 1
        dev_rows = rows.to(self.device)
        _, value, _ = act_step(model, ob["ids"], ob["floats"], ev, nev, legal, h_after[dev_rows], amp=amp)
        p = torch.softmax(value, -1)
        v = p[:, 0] - p[:, 1]
        ended = ob["ended"].bool()
        o = ob["outcome"].long()
        mine = torch.where(dev_rows % 2 == 0, o, -o).float()
        val = torch.where(ended, mine, v)
        ok = (ended | valid) & torch.isfinite(val)
        return torch.where(ok, val, torch.zeros_like(val)), ok

    @torch.no_grad()
    def run(self, model, amp: bool, generator: torch.Generator, publish: bool = True) -> dict:
        """Plays `turns` turns of every game into the buffer and returns it; the predictions that bootstrap the games still
        running go to self.boot (publish) or, for --overlap's background actor, to self.pending_boot (the learner takes them
        with the buffer)."""
        model.eval()
        b = self.buf
        for key in ("dice_ok", "q_ok", "exit_ok", "exit_acted", "luck_nb"):
            if key in b:
                b[key].zero_()
        pending = [None] * len(self.envs)
        for t in range(self.turns):
            for i, env in enumerate(self.envs):
                (r0, r1), (g0, g1) = self.rows[i], self.gm[i]
                if pending[i] is not None:  # (this lane's previous step, run while the other lanes' forwards ran)
                    self._luck_store(b, pending[i].wait())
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
                if self.frozen is not None:  # (exploiter / pool: the frozen opponent's rows play its policy)
                    logits = self._frozen_logits(o, valid, first, logits, r0, r1, amp)
                if self.ref_model is not None:  # (v4 R-NaD: reference policy log-probs with its own recurrent state)
                    hp_ref = torch.where(first[:, None], torch.zeros_like(self.h_ref[r0:r1]), self.h_ref[r0:r1])
                    lref = o["legal"].clone()
                    lref[~valid, 0] = 1
                    rl, _, hr_new = act_step(self.ref_model, o["ids"], o["floats"], o["events"], o["n_events"], lref, hp_ref, amp=amp)
                    bad_r = torch.isnan(rl).any(-1) | ~torch.isfinite(rl).any(-1) | ~torch.isfinite(hr_new).all(-1)
                    rl = torch.where(bad_r[:, None], torch.where(legal_m, 0.0, float("-inf")), rl)
                    hr_new = torch.where(bad_r[:, None], torch.zeros_like(hr_new), hr_new)
                    b["ref_logp"][t, r0:r1] = torch.log_softmax(rl, -1).clamp_min(NEG).half()
                    self.h_ref[r0:r1] = torch.where(valid[:, None], hr_new, hp_ref)
                logp = torch.log_softmax(logits, -1)
                action = torch.multinomial(logp.exp(), 1, generator=generator).squeeze(-1)
                if self.v2.exit_frac > 0:  # (v3: the teacher searches a share of the decisions, between steps)
                    action = self._exit(model, env, t, r0, o, valid, bad, logits, value, h_new, action, amp)
                act_host = action.to(torch.uint8).cpu()  # (waits for this lane's forward; the other lanes' steps run meanwhile)
                cls = oppact_classes(o["ids"], valid, action, self.n_moves, self.n_species)
                b["oppact"][t, r0:r1] = cls.to(torch.int16)
                if self.v2.critic:
                    cl = model.critic(self.feat, o["priv_ids"], o["priv_floats"], cls).float()
                    b["cprobs"][t, r0:r1] = torch.softmax(torch.nan_to_num(cl), -1).half()
                if self.v2.cumulant_weight:
                    b["cum"][t, r0:r1] = torch.nan_to_num(model.cumulant.returns(self.feat).float())
                if "priv_ids" in b:
                    b["priv_ids"][t, r0:r1] = o["priv_ids"]
                    b["priv_floats"][t, r0:r1] = o["priv_floats"].half()
                # (the luck correction: the turn re-run with fresh dice, its expected chance events; in the lane's background
                # step, before the real one, so the GPU keeps running the other lanes' forwards meanwhile)
                train_valid = valid if self.frozen is None else valid & ~self.frozen_side[r0:r1]
                luck_job = self._luck_job(env, t, r0, self.obs[i], train_valid, act_host) if self.v2.luck_k else None
                if self.v2.dice_k or self.v2.look_frac > 0:  # (counterfactual steps of this turn, before the real one)
                    self._counterfactuals(model, env, t, r0, o, valid, act_host, h_new, amp)
                pending[i] = _Stepper(env, act_host, pre=luck_job)
                b["ids"][t, r0:r1] = o["ids"]
                b["floats"][t, r0:r1] = o["floats"].half()
                b["events"][t, r0:r1] = o["events"]
                b["n_events"][t, r0:r1] = o["n_events"]
                if "ev_trunc" in b:
                    b["ev_trunc"][t, r0:r1] = self._last_ev_trunc
                b["legal"][t, r0:r1] = o["legal"]
                b["valid"][t, r0:r1] = train_valid
                b["forced"][t, r0:r1] = o["forced"].bool()
                b["first"][t, r0:r1] = first
                b["h"][t, r0:r1] = h_prev.half()
                b["action"][t, r0:r1] = action
                b["logp"][t, r0:r1] = logp.clamp_min(NEG)
                b["probs"][t, r0:r1] = torch.softmax(value, -1).half()
                self.h[r0:r1] = torch.where(valid[:, None], h_new, h_prev)
        for i in range(len(self.envs)):
            g0, g1 = self.gm[i]
            self._luck_store(b, pending[i].wait())
            self._ended[self.turns - 1, g0:g1] = self.obs[i]["ended"].bool()
            self._outcome[self.turns - 1, g0:g1] = self.obs[i]["outcome"]
        b["ended"].copy_(self._ended)
        b["outcome"].copy_(self._outcome)
        if self.frozen is not None:  # (the learner's score against the frozen/pool opponent in the games that ended)
            pool_game = (self.frozen_side[0::2] | self.frozen_side[1::2]).cpu()
            ended_pool = self._ended & pool_game[None, :]
            learner_p1 = (~self.frozen_side[0::2]).cpu()  # (per game: the learner is P1; the results are on the host)
            out = self._outcome.float()
            score = (torch.where(learner_p1[None, :], out, -out) + 1) / 2
            self.frozen_games += int(ended_pool.sum())
            self.frozen_score += float((score * ended_pool).sum())
        # the next decisions' predictions, to bootstrap the games still running
        vs, fs, ps, cs, ks, qs = [], [], [], [], [], []
        for i in range(len(self.envs)):
            r0, r1 = self.rows[i]
            o, valid, first, _, _, value, _ = self._forward(model, self.obs[i], self.h[r0:r1], amp)
            value = torch.where(torch.isfinite(value).all(-1, keepdim=True), value, torch.zeros_like(value))
            vs.append(valid); fs.append(first); ps.append(torch.softmax(value, -1))
            if self.v2.critic:  # (the opponent's action at the next decision is not known yet: the 'unknown' class)
                none = torch.full((r1 - r0,), self.n_moves + self.n_species, dtype=torch.long, device=self.device)
                cs.append(torch.softmax(torch.nan_to_num(model.critic(self.feat, o["priv_ids"], o["priv_floats"], none).float()), -1))
            if self.v2.cumulant_weight:
                ks.append(torch.nan_to_num(model.cumulant.returns(self.feat).float()))
                qs.append(board_quantities(o["ids"], o["floats"]))
        raw_valid = torch.cat(vs)
        boot = {"valid": raw_valid, "raw_valid": raw_valid, "first": torch.cat(fs), "probs": torch.cat(ps)}
        if self.frozen is not None:
            boot["valid"] = boot["valid"] & ~self.frozen_side
        if cs:
            boot["cprobs"] = torch.cat(cs)
        if ks:
            boot["cum"], boot["q"] = torch.cat(ks), torch.cat(qs)
        if publish:
            self.boot = boot
        else:
            self.pending_boot = boot
        return b

    def _exit(self, model, env, t, r0, o, valid, bad, logits, value, h_new, action, amp):
        """v3: the search teacher on a random exit_frac of this lane's unforced decisions: its targets into the buffers;
        with exit_act, its move is played there (those decisions leave the PPO term)."""
        b, v2 = self.buf, self.v2
        belief = None
        if v2.exit_particles > 0:  # (the lane's persistent belief samples: updated every step for every opponent decision)
            if not hasattr(self, "particles"):
                self.particles = {}
            if r0 not in self.particles:
                self.particles[r0] = Particles(valid.numel(), v2.exit_particles, h_new.shape[1], self.device, seed=v2.seed * 101 + r0)
            belief = self.particles[r0]
            self.teacher.model = model
            ev0 = belief.evals
            belief.update(model, env, o, torch.nonzero(valid).squeeze(1) ^ 1, amp)
            self.teacher.evals += belief.evals - ev0
        cand = (valid & ~bad & ~o["forced"].bool() & (o["legal"].sum(-1) > 1)).cpu()
        if v2.exit_select == "entropy":
            # the same number as a random exit_frac would search, the most uncertain first (the policy's entropy; ties at
            # ~0 broken at random): the search rarely changes a confident policy's move
            legal = o["legal"].bool()
            p = torch.softmax(logits.float().masked_fill(~legal, float("-inf")), -1)
            ent = (-(p * torch.log(p.clamp_min(1e-12))).masked_fill(~legal, 0.0).sum(-1)).cpu()
            k = int((torch.rand(cand.shape, generator=self.cpu_gen) < v2.exit_frac)[cand].sum())
            score = (ent + 1e-6 * torch.rand(cand.shape, generator=self.cpu_gen)).masked_fill(~cand, float("-inf"))
            pick = torch.zeros_like(cand)
            if k > 0:
                pick[torch.topk(score, k).indices] = True
        else:
            pick = cand & (torch.rand(cand.shape, generator=self.cpu_gen) < v2.exit_frac)
        srows = torch.nonzero(pick).squeeze(1).to(self.device)
        if srows.numel() == 0:
            return action
        self.teacher.model = model
        pv = torch.softmax(value.float(), -1)
        res = self.teacher.search(env, o, srows, logits[srows], (pv[:, 0] - pv[:, 1])[srows], h_new.float(), amp, belief=belief)
        dv = srows + r0
        b["exit_t"][t, dv] = res["target"].half()
        b["exit_q"][t, dv] = res["q"].half()
        b["exit_v"][t, dv] = res["value"].float()
        b["exit_ok"][t, dv] = True
        if v2.exit_act:
            action = action.clone()
            action[srows] = res["action"]
            b["exit_acted"][t, dv] = True
        return action

    def _luck_job(self, env, t: int, r0: int, obs_i: dict, valid: torch.Tensor, act_host: torch.Tensor):
        """Every decision's turn re-run with both players' actual choices under luck_k fresh dice seeds (the engine only, no
        network): the mean chance events (and optionally HP/faint deltas) over the re-runs where the player decides again at
        the very next step (as the correction requires of the real turn), and their number. Unbiased for the real turn's
        expected outcomes. Returns the work as a function for the lane's background step, or None."""
        K = self.v2.luck_k
        vrows = torch.nonzero(valid.cpu()).squeeze(1)
        if vrows.numel() == 0:
            return None
        acts = act_host.long()
        rows = vrows.repeat_interleave(K)
        seeds = torch.randint(1, 2**62, (rows.numel(),), generator=self.cpu_gen)
        q0 = luckmod.hp_state(obs_i["ids"][vrows], obs_i["floats"][vrows]) if self.v2.luck_hp else None

        def job():
            ob = env.branch(rows // 2, rows % 2, acts[rows], acts[rows ^ 1], seeds)
            n = rows.numel()
            ok = ob["valid"][:n].bool() & ~ob["ended"][:n].bool() & (ob["n_events"][:n].long() <= EVENT_CAP)
            x = luckmod.event_counts(ob["events"][:n], ob["n_events"][:n])
            if q0 is not None:
                q1 = luckmod.hp_state(ob["ids"][:n], ob["floats"][:n])
                x = torch.cat([x, q0.repeat_interleave(K, dim=0) - q1], dim=-1)
            x = x * ok[:, None]
            nb = ok.view(-1, K).sum(1)
            xbar = x.view(-1, K, x.shape[-1]).sum(1) / nb.clamp_min(1)[:, None]
            return t, vrows + r0, xbar.half(), nb.to(torch.uint8), n
        return job

    def _luck_store(self, b: dict, result) -> None:
        """A finished _luck_job's result into the buffer (on the collecting thread)."""
        if result is None:
            return
        t, dv, xbar, nb, n = result
        dv = dv.to(self.device)
        b["luck_xbar"][t, dv] = xbar.to(self.device)
        b["luck_nb"][t, dv] = nb.to(self.device)
        self.branch_rows += n

    def _counterfactuals(self, model, env, t: int, r0: int, o: dict, valid: torch.Tensor, act_host: torch.Tensor,
                         h_new: torch.Tensor, amp: bool) -> None:
        """B (dice-free advantages): every decision's actual joint choice under dice_k other seeds -> the mean value of the
        outcome. G (lookahead): a dice_frac sample of the unforced decisions, every legal slot against the opponent's actual
        choice under look_seeds seeds -> Q per slot."""
        v2, b = self.v2, self.buf
        acts = act_host.long()
        vrows = torch.nonzero(valid.cpu()).squeeze(1)
        if v2.dice_k and vrows.numel():
            K = v2.dice_k
            rows = vrows.repeat_interleave(K)
            seeds = torch.randint(1, 2**62, (rows.numel(),), generator=self.cpu_gen)
            val, ok = self._branch_values(model, env, rows, acts[rows], acts[rows ^ 1], seeds, h_new, amp)
            val, ok = val.view(-1, K), ok.view(-1, K)
            dv = vrows.to(self.device) + r0
            b["dice_v"][t, dv] = val.mean(1)
            b["dice_ok"][t, dv] = ok.all(1)
        if v2.look_frac > 0:
            cand = (valid & ~o["forced"].bool()).cpu()
            pick = cand & (torch.rand(cand.shape, generator=self.cpu_gen) < v2.look_frac)
            prow = torch.nonzero(pick).squeeze(1)
            if prow.numel():
                legal = o["legal"].cpu()[prow].bool()  # [n, 9]
                jr, js = torch.nonzero(legal, as_tuple=True)
                S = v2.look_seeds
                jr, js = jr.repeat_interleave(S), js.repeat_interleave(S)
                rows = prow[jr]
                seeds = torch.randint(1, 2**62, (rows.numel(),), generator=self.cpu_gen)
                val, ok = self._branch_values(model, env, rows, js, acts[rows ^ 1], seeds, h_new, amp)
                n = prow.numel()
                flat = (jr * 9 + js).to(self.device)
                tot = torch.zeros(n * 9, device=self.device).index_add_(0, flat, val * ok)
                cnt = torch.zeros(n * 9, device=self.device).index_add_(0, flat, ok.float())
                q = (tot / cnt.clamp_min(1)).view(n, 9)
                have = (cnt.view(n, 9) > 0)
                q_ok = (have | ~legal.to(self.device)).all(1)  # (every legal slot has a value)
                dv = prow.to(self.device) + r0
                b["q"][t, dv] = q.half()
                b["q_ok"][t, dv] = q_ok


def act_step(model, ids, floats, events, n_events, legal, h_prev, amp: bool, features: bool = False):
    """The acting forward (compiled by FastStep in the trainer); features=True also returns every token's output."""
    with torch.autocast(h_prev.device.type, dtype=torch.bfloat16, enabled=amp):
        out = model.step(ids, floats, events, n_events, legal, h_prev, features=features)
    if features:
        return out[0].float(), out[1].float(), out[2].float(), out[3]
    return out[0].float(), out[1].float(), out[2].float()


def oppact_classes(ids: torch.Tensor, valid: torch.Tensor, action: torch.Tensor, n_moves: int, n_species: int) -> torch.Tensor:
    """Each row's opponent's action class this turn (rows 2g+p; the opponent is row ^ 1): its move id for slots 0-3 (its
    active Pokemon's moves, its own_moves[0]), n_moves + the species switched to for slots 4-8 (its own_species[slot - 3]),
    and n_moves + n_species when the opponent had no decision. ids [R, IDS] (each row's own view), action [R]."""
    R = valid.shape[0]
    opp = torch.arange(R, device=valid.device) ^ 1
    a = action[opp].long()
    oid = ids[opp].long()
    move = oid[:, 12:16].gather(1, a.clamp(0, 3)[:, None]).squeeze(1)
    species = oid[:, 0:6].gather(1, (a - 3).clamp(1, 5)[:, None]).squeeze(1)
    cls = torch.where(a < 4, move.clamp(0, n_moves - 1), n_moves + species.clamp(0, n_species - 1))
    return torch.where(valid[opp], cls, torch.full_like(cls, n_moves + n_species))


@dataclass
class V2Options:
    """The v2 options (all off: v1). Weights 0 turn a head's loss off."""
    oppact_weight: float = 0.0  # H: predict the opponent's action
    belief_weight: float = 0.0  # C: predict the opponent's hidden team
    critic: bool = False  # A: the privileged critic
    critic_weight: float = 1.0
    critic_warmup: int = 50  # iterations (of this process) before the critic's advantages replace the value head's
    critic_act_dropout: float = 0.1  # (training: the opponent-action input replaced by 'unknown', as at the bootstrap)
    dice_k: int = 0  # B: dice seeds per decision for dice-free advantages (0: off)
    look_frac: float = 0.0  # G: share of unforced decisions with lookahead targets (0: off)
    look_seeds: int = 2
    look_eta: float = 0.2  # the target pi_b * exp(Q / eta)
    look_weight: float = 0.5
    burn_in: int = 0  # D: decisions replayed without gradient before each chunk
    cumulant_weight: float = 0.0  # K: the expected-cumulant heads (model.CUM_NAMES at model.CUM_GAMMAS)
    aux_warmup: int = 0  # iterations (of this process) training only the new heads
    seed: int = 0
    # v3 (ExIt): the search teacher (teacher.GumbelTeacher, honest: determinized) on a share of the decisions
    exit_frac: float = 0.0  # share of the unforced decisions searched while playing (0: off)
    exit_kl: float = 0.0  # imitation: KL(target || pi) on searched decisions, times its calibrated lambda
    exit_rkl: float = 0.0  # reverse KL(pi || target) (MMD / R-NaD-style), times its calibrated lambda
    exit_epg: float = 0.0  # an expected policy gradient on the search's Q at searched decisions, times its calibrated lambda
    exit_value: float = 0.0  # the value head toward the search's value (squared error on P(win) - P(loss)), a fixed weight
    exit_act: bool = False  # the search's move is played at searched decisions (those leave the PPO term)
    exit_decay: int = 0  # iterations over which the kl / rkl / epg weights fall linearly to 0 (0: constant)
    exit_sims: int = 8
    exit_m: int = 4
    exit_cscale: float = 0.1
    luck_k: int = 0  # (the luck correction's re-runs of each turn with fresh dice; 0: off)
    luck_hp: bool = False  # (v4: include HP-lost and faint deltas alongside event counts in AIVAT luck correction)
    ref_kl: float = 0.0  # (v4 R-NaD: KL(pi || pi_ref) coefficient toward a periodically updated moving reference EMA)
    katago_weight: float = 0.0  # (v4 KataGo end-of-game ownership & HP/alive margin auxiliary loss weight; 0: off)
    exit_teacher: str = "gumbel"  # (gumbel: GumbelTeacher; fullwidth: FullWidthTeacher, every own move's Q, unbiased)
    exit_worlds: int = 4
    exit_chance: int = 4
    exit_whole_teams: bool = False
    exit_particles: int = 0  # (the teacher's persistent belief samples per player and game; 0: a fresh sample per simulation)
    exit_select: str = "random"  # which decisions are searched: "random", or "entropy" (the most uncertain policy first)
    exit_rescale: bool = True  # (mctx's min-max of the completed Q; off: the values' own scale)
    exit_lambda: dict = field(default_factory=dict)  # (runtime: the calibrated lambdas, per term)
    exit_scale: float = 1.0  # (runtime: the decay's factor this iteration)

    def heads(self) -> tuple:
        x = self.exit_frac > 0
        return tuple(n for n, on in (("oppact", self.oppact_weight > 0), ("belief", self.belief_weight > 0), ("critic", self.critic),
                                     ("look", self.look_frac > 0), ("cumulant", self.cumulant_weight > 0),
                                     ("ref_kl", self.ref_kl > 0), ("katago", self.katago_weight > 0),
                                     ("exit_kl", x and self.exit_kl > 0), ("exit_rkl", x and self.exit_rkl > 0),
                                     ("exit_epg", x and self.exit_epg > 0), ("exit_value", x and self.exit_value > 0)) if on)


# ---------------------------------------------------------------- targets


@torch.no_grad()
def targets(b: dict, boot: dict, lam_adv: float, lam_val: float, probs_key: str = "probs", dice: bool = False,
            luck: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Advantages [T, R] and outcome targets [T, R, 3] (from each row's player's side: win, loss, tie), going backward
    through each row's decisions; an `ended` game's outcome is the next step for its players' last decisions.
    probs_key: the predictions to use ("probs": the value head; "cprobs": the privileged critic, with boot[probs_key]).
    dice (B): where a decision's successor is the very next step (a decision or the game's end) and all its dice-seed
    branches have a value, the advantage's one-step term uses their mean (b["dice_v"]) instead of the outcome that happened:
    the same expectation, without that turn's dice. The outcome targets are unchanged.
    luck [T, R] (optional): a zero-mean luck correction per decision (observed chance outcomes of its turn minus their
    expectation given both players' choices, scaled): subtracted from the decision's one-step error before the GAE sum, so
    the advantage carries less of the turn's luck; the outcome targets are unchanged."""
    T, R = b["valid"].shape
    dev = b["valid"].device
    probs = b[probs_key].float()
    v = probs[..., 0] - probs[..., 1]
    rows_ar = torch.arange(R, device=dev)
    player_is_p1 = (rows_ar & 1) == 0
    game = rows_ar // 2
    opp = rows_ar ^ 1
    adv = torch.zeros(T, R, device=dev)
    tgt = torch.zeros(T, R, 3, device=dev)
    # Precompute [T, R] ended/mine/onehot once outside the backward loop
    ended_all = b["ended"][:, game]
    o_all = b["outcome"][:, game]
    mine_all = torch.where(player_is_p1[None, :], o_all, -o_all)
    mine_f_all = mine_all.float()
    onehot_all = torch.stack([(mine_all == 1), (mine_all == -1), (mine_all == 0)], -1).float()
    # the successor of each row's latest decision: the bootstrap (a running game), or nothing (own value: no signal).
    # When row r is waiting on an opponent's forced switch after a KO at the iteration boundary, opponent r^1 has a valid
    # non-first decision in the same game: bootstrap r from 1 - P_opp (win/loss swapped) so the KO signal is not dropped.
    has = boot["valid"] & ~boot["first"]
    bp = boot[probs_key].float()
    opp_has = boot.get("raw_valid", boot["valid"])[opp] & ~boot["first"][opp]
    use_opp = ~has & opp_has
    bp_eff = torch.where(use_opp[:, None], bp[opp][:, [1, 0, 2]], bp)
    has_eff = has | use_opp
    next_v = torch.where(has_eff, bp_eff[:, 0] - bp_eff[:, 1], torch.full((R,), float("nan"), device=dev))
    next_p = torch.where(has_eff[:, None], bp_eff, torch.full((R, 3), float("nan"), device=dev))
    next_g = next_p.clone()
    zero_r = torch.zeros(R, device=dev)
    next_a = zero_r
    for t in range(T - 1, -1, -1):
        ended = ended_all[t]
        ended_2d = ended[:, None]
        onehot = onehot_all[t]
        next_v = torch.where(ended, mine_f_all[t], next_v)
        next_p = torch.where(ended_2d, onehot, next_p)
        next_g = torch.where(ended_2d, onehot, next_g)
        next_a = torch.where(ended, zero_r, next_a)
        valid = b["valid"][t]
        valid_2d = valid[:, None]
        vt = v[t]
        nv = torch.where(torch.isnan(next_v), vt, next_v)
        if dice:
            immediate = ended | (b["valid"][t + 1] if t + 1 < T else has)
            use = b["dice_ok"][t] & immediate
            nv = torch.where(use, b["dice_v"][t], nv)
        a_t = (nv - vt - (luck[t] if luck is not None else 0.0)) + lam_adv * next_a
        pt = probs[t]
        np_ = torch.where(torch.isnan(next_p), pt, next_p)
        ng = torch.where(torch.isnan(next_g), pt, next_g)
        g_t = (1 - lam_val) * np_ + lam_val * ng
        adv[t] = torch.where(valid, a_t, 0.0)
        tgt[t] = torch.where(valid_2d, g_t, 0.0)
        next_v = torch.where(valid, vt, next_v)
        next_p = torch.where(valid_2d, pt, next_p)
        next_g = torch.where(valid_2d, g_t, next_g)
        next_a = torch.where(valid, a_t, next_a)
    return adv, tgt


@torch.no_grad()
def cumulant_targets(b: dict, boot: dict) -> tuple[torch.Tensor, torch.Tensor]:
    """K: each decision's discounted cumulant returns [T, R, len(CUM_GAMMAS) * 6] (ordered [gamma][quantity]) and where they
    are known [T, R]. A decision's cumulants are the change of board_quantities (its own view) from it to its row's next
    decision: HP lost and faints on each side, statuses gained on each side. G = c + gamma * G(next decision); at a game's
    end, G(end) = 0 and the end state is the last observed one with the loser's side emptied (the winner's last-turn change is
    not observed); at the end of the iteration, the bootstrap decision's predicted returns. A decision whose successor is not
    known (its row's last decision of the iteration with no bootstrap) gets its own prediction (no loss on it)."""
    T, R = b["valid"].shape
    dev = b["valid"].device
    q = board_quantities(b["ids"], b["floats"])  # [T, R, 6]
    pred = b["cum"].float()
    k = len(CUM_GAMMAS)
    sign = torch.tensor([1.0, 1.0, -1.0, 1.0, 1.0, -1.0], device=dev)  # (losses: q_t - q_next; statuses gained: q_next - q_t)
    gam = torch.tensor(CUM_GAMMAS, device=dev).repeat_interleave(6)
    player = torch.arange(R, device=dev) % 2
    game = torch.arange(R, device=dev) // 2
    nan = float("nan")
    has = boot["valid"] & ~boot["first"]
    next_q = torch.where(has[:, None], boot["q"], torch.full((R, 6), nan, device=dev))
    next_g = torch.where(has[:, None], boot["cum"], torch.full((R, 6 * k), nan, device=dev))
    term = torch.zeros(R, dtype=torch.long, device=dev)  # (a game end since the row's next decision: 1 won, -1 lost, 2 tie)
    G = torch.zeros(T, R, 6 * k, device=dev)
    ok = torch.zeros(T, R, dtype=torch.bool, device=dev)
    for t in range(T - 1, -1, -1):
        ended = b["ended"][t][game]
        o = b["outcome"][t][game].long()
        mine = torch.where(player == 0, o, -o)
        term = torch.where(ended, torch.where(mine == 0, torch.full_like(mine, 2), mine), term)
        next_g = torch.where(ended[:, None], torch.zeros_like(next_g), next_g)
        valid = b["valid"][t]
        qt = q[t]
        q_end = torch.cat([torch.where((term == -1)[:, None], torch.zeros_like(qt[:, :3]), qt[:, :3]),
                           torch.where((term == 1)[:, None], torch.zeros_like(qt[:, 3:]), qt[:, 3:])], -1)
        qn = torch.where((term != 0)[:, None], q_end, next_q)
        g_t = ((qt - qn) * sign).repeat(1, k) + gam * next_g
        known = torch.isfinite(g_t).all(-1)
        G[t] = torch.where(valid[:, None], torch.where(known[:, None], g_t, pred[t]), 0.0)
        ok[t] = valid & known
        next_q = torch.where(valid[:, None], qt, next_q)
        next_g = torch.where(valid[:, None], G[t], next_g)
        term = torch.where(valid, torch.zeros_like(term), term)
    return G, ok


def set_cumulant_targets(b: dict, boot: dict, models: tuple) -> dict:
    """Fills b["cum_t"] (standardized: (G - mean) / scale, clamped to +-8) and b["cum_ok"]. The first call sets each model's
    cumulant mean and scale from these returns (they stay fixed after). Returns statistics for the log."""
    G, ok = cumulant_targets(b, boot)
    head = models[0].cumulant
    if not bool((head.scale > 0).all()):
        sel = G[ok]
        mean, scale = sel.mean(0), sel.std(0).clamp_min(1e-3)
        for m in models:
            m.cumulant.mean.copy_(mean)
            m.cumulant.scale.copy_(scale)
    z = ((G - head.mean) / head.scale).clamp(-8, 8)
    b["cum_t"].copy_(z.half())
    b["cum_ok"].copy_(ok)
    return {"known": float(ok.sum() / b["valid"].sum().clamp_min(1))}


def _fast_quantile(x: torch.Tensor, q: float) -> float:
    """Exact linear-interpolation quantile via torch.sort (180x faster than torch.quantile on MPS; fast radix sort on CUDA)."""
    n = x.numel()
    if n == 1:
        return float(x[0])
    s, _ = torch.sort(x)
    pos = q * (n - 1)
    lo = int(pos)
    hi = min(lo + 1, n - 1)
    if lo == hi:
        return float(s[lo])
    vals = s[lo:hi + 1].tolist()
    return vals[0] + (pos - lo) * (vals[1] - vals[0])


def cap_and_filter(adv: torch.Tensor, eligible: torch.Tensor, cap_quantile: float, filter_quantile: float, filter_min: float,
                   rescale: str = "none", adv_norm: bool = False, adv_z_clip: float = 4.0, adv_target_rms: float = 0.10):
    """Winsorizes/standardizes the advantages and selects the decisions to train on.
    cap_quantile < 1: each |A| is capped at that quantile of the eligible decisions' |A| (sign kept).
    adv_norm (v4): standardizes eligible advantages to zero mean / unit std, clamps to [-adv_z_clip, adv_z_clip],
      selects `keep` by filter_quantile, and rescales kept advantages to fixed RMS `adv_target_rms` (default 0.25,
      matching raw win-rate advantage scale) so policy-vs-magnet and policy-vs-KL balance stays invariant across both
      iterations and filter_quantile choices.
    Returns (advantages to train on, keep mask, threshold, cap, scale; cap is inf when not capping)."""
    elig_idx = torch.nonzero(eligible.reshape(-1), as_tuple=False).squeeze(1)
    n_elig = elig_idx.numel()
    if n_elig == 0:
        return adv, eligible & False, filter_min, float("inf"), 1.0
    raw_vals = adv.reshape(-1).index_select(0, elig_idx).float()
    abs_vals = raw_vals.abs()
    sample = abs_vals if n_elig <= 1_000_000 else abs_vals[torch.randperm(n_elig, device=adv.device)[:1_000_000]]
    cap = _fast_quantile(sample, cap_quantile) if cap_quantile < 1.0 else float("inf")
    if cap < float("inf"):
        adv = adv.clamp(-cap, cap)
        vals = raw_vals.clamp(-cap, cap)
        sample = sample.clamp_max(cap)
    else:
        vals = raw_vals
    if adv_norm:
        mu, sd = vals.mean(), vals.std().clamp_min(1e-6)
        adv = (adv - mu) / sd
        zvals = (vals - mu) / sd
        if adv_z_clip > 0:
            adv = adv.clamp(-adv_z_clip, adv_z_clip)
            zvals = zvals.clamp(-adv_z_clip, adv_z_clip)
        if filter_quantile > 0.0:
            zabs = zvals.abs()
            zsample = zabs if n_elig <= 1_000_000 else zabs[torch.randperm(n_elig, device=adv.device)[:1_000_000]]
            thr = max(_fast_quantile(zsample, filter_quantile), filter_min)
            keep = eligible & (adv.abs() >= thr)
            kept_z = zvals[zabs >= thr]
        else:
            thr = 0.0
            keep = eligible.clone()
            kept_z = zvals
        scale = 1.0
        if kept_z.numel() > 0 and adv_target_rms > 0:
            rms_k = float((kept_z ** 2).mean().clamp_min(1e-12).sqrt())
            scale = adv_target_rms / rms_k
            adv = adv * scale
        return adv, keep, thr, cap, scale
    thr = max(_fast_quantile(sample, filter_quantile), filter_min)
    keep = eligible & (adv.abs() >= thr)
    scale = 1.0
    if rescale == "rms" and cap < float("inf"):
        km = vals.abs() >= thr
        if bool(km.any()):
            scale = float(((raw_vals[km] ** 2).mean() / (vals[km] ** 2).mean().clamp_min(1e-30)).sqrt())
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
                   amp: bool, clip: float, kl_coef: float, aux: dict | None = None, heads: tuple = (), look_eta: float = 0.2):
    """One decision step of a batch of chunks: the network's step and that step's loss terms (sums over the batch).
    A pure function of tensors (magnet a 0-d tensor), so torch.compile turns it into a few fused kernels (FastStep).
    heads: the v2 terms to compute (V2Options.heads), from aux (this step's labels and inputs); their sums come back as a
    dict, the last element (empty without heads)."""
    h = torch.where(first[:, None], torch.zeros_like(h), h)
    with torch.autocast(h.device.type, dtype=torch.bfloat16, enabled=amp):
        out = model.step(ids, floats.float(), events, n_events, legal_u8, h, features=bool(heads))
    logits, value, h_new = out[0], out[1], out[2]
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
    extra = {}
    if heads:
        x = out[3].float()
        fm = m.float()
        if "oppact" in heads:  # H: the opponent's action this turn (no label when the opponent had no decision)
            lab = aux["oppact"]
            ok = (lab < aux["oppact_none"]) & m
            lg = model.oppact(x[:, 0]).float()
            ce = F.cross_entropy(lg, lab, reduction="none")
            extra["oppact"] = (ce * ok).sum()
            extra["oppact_n"] = ok.float().sum()
            extra["oppact_hit"] = ((lg.argmax(-1) == lab) & ok).float().sum()
        if "belief" in heads:  # C: the opponent's unrevealed species; each revealed opponent Pokemon's full move set
            ls = model.belief_species(x[:, 0]).float()
            lm = model.belief_moves(x[:, 8:14]).float()
            # (means over the outputs, so the term starts near 2 ln 2 whatever the class counts, not in the hundreds)
            bs = F.binary_cross_entropy_with_logits(ls, aux["bel_sp"], reduction="none").mean(-1) * fm
            slot = aux["bel_slot"].float()
            bm = (F.binary_cross_entropy_with_logits(lm, aux["bel_mv"], reduction="none").mean(-1) * slot).sum(-1) / slot.sum(-1).clamp_min(1) * fm
            extra["belief"] = (bs + bm).sum()
            extra["belief_n"] = fm.sum()
        if "critic" in heads:  # A: the privileged critic (the network's features detached: it does not shape them)
            cl = model.critic(x[:, -1].detach(), aux["priv_ids"], aux["priv_floats"], aux["act_in"]).float()
            ce = -(aux["tgt_c"] * torch.log_softmax(cl, -1)).sum(-1)
            extra["critic"] = (ce * fm).sum()
            extra["critic_n"] = fm.sum()
        if "cumulant" in heads:  # K: the standardized cumulant returns (squared error; the value token not detached)
            ok = aux["cum_ok"] & m
            se = ((model.cumulant(x[:, -1]).float() - aux["cum_t"]) ** 2).mean(-1)
            extra["cumulant"] = (se * ok.float()).sum()
            extra["cumulant_n"] = ok.float().sum()
        if any(hd.startswith("exit_") for hd in heads):  # v3: the search teacher's terms, on the searched decisions
            okf = (aux["exit_ok"] & m).float()
            tq = aux["exit_t"]
            if "exit_kl" in heads:  # (imitation: KL(target || pi))
                kl = (tq * (torch.log(tq.clamp_min(1e-12)) - logp)).masked_fill(~legal, 0).sum(-1)
                extra["exit_kl"] = (kl * okf).sum()
                extra["exit_kl_n"] = okf.sum()
            if "exit_rkl" in heads:  # (reverse: KL(pi || target), mode-seeking)
                rkl = (p * (logp - torch.log(tq.clamp_min(1e-12)))).masked_fill(~legal, 0).sum(-1)
                extra["exit_rkl"] = (rkl * okf).sum()
                extra["exit_rkl_n"] = okf.sum()
            if "exit_epg" in heads:  # (expected policy gradient: -sum_a pi(a) (Q(a) - sum_b pi(b) Q(b)), Q fixed)
                q = aux["exit_q"]
                base = (p.detach() * q).masked_fill(~legal, 0).sum(-1, keepdim=True)
                epg = -(p * (q - base)).masked_fill(~legal, 0).sum(-1)
                extra["exit_epg"] = (epg * okf).sum()
                extra["exit_epg_n"] = okf.sum()
            if "exit_value" in heads:  # (the value head toward the search's value)
                pvv = torch.softmax(value.float(), -1)
                extra["exit_value"] = ((((pvv[:, 0] - pvv[:, 1]) - aux["exit_v"]) ** 2) * okf).sum()
                extra["exit_value_n"] = okf.sum()
        if "look" in heads:  # G: KL(pi_b * exp(Q / eta) || pi) over the legal slots, on the decisions with lookahead values
            ok = aux["q_ok"] & m
            tl = (lp_old + aux["q"] / look_eta).masked_fill(~legal, NEG)
            tp = torch.softmax(tl, -1)
            kl = (tp * (torch.log_softmax(tl, -1) - logp)).masked_fill(~legal, 0).sum(-1)
            extra["look"] = (kl * ok.float()).sum()
            extra["look_n"] = ok.float().sum()
        if "ref_kl" in heads:  # v4 R-NaD: KL(pi || pi_ref) on kept decisions
            kl_r = (p * (logp - aux["ref_logp"])).masked_fill(~legal, 0).sum(-1)
            extra["ref_kl"] = (kl_r * fsel).sum()
            extra["ref_kl_n"] = fsel.sum()
        if "katago" in heads:  # v4 KataGo: per-Pokemon end-of-game ownership & final HP/alive margins
            ks, kn = katago_step_loss(model, x, aux)
            extra["katago"] = ks
            extra["katago_n"] = kn
    return (h, (term * fsel).sum(), fsel.sum(), (vt * fv).sum(), fv.sum(), clip_c, (kl_b.detach() * fsel).sum(),
            (-neg_ent.detach() * fsel).sum(), extra)


def prev_decisions(valid: torch.Tensor, first: torch.Tensor) -> torch.Tensor:
    """[T, R]: each decision's previous decision of the same row in the same game (its t), or -1."""
    T, R = valid.shape
    prev = torch.full((T, R), -1, dtype=torch.long, device=valid.device)
    last = torch.full((R,), -1, dtype=torch.long, device=valid.device)
    for t in range(T):
        prev[t] = torch.where(valid[t] & ~first[t], last, torch.full_like(last, -1))
        last = torch.where(valid[t], torch.full_like(last, t), last)
    return prev


@torch.no_grad()
def burn_in_state(model, b: dict, t0: torch.Tensor, r0: torch.Tensor, real0: torch.Tensor, n: int, amp: bool) -> torch.Tensor:
    """D: each chunk's starting state recomputed with the current weights from up to n earlier decisions of its row (in this
    iteration's data, without gradient), from the recorded state before the earliest of them; chunks with none keep their
    recorded state."""
    prev = b["prev"]
    chain = []
    cur = torch.where(real0, t0, torch.full_like(t0, -1))
    for _ in range(n):
        cur = torch.where(cur >= 0, prev[cur.clamp_min(0), r0], torch.full_like(cur, -1))
        chain.append(cur)
    chain = chain[::-1]  # (the earliest first)
    start = t0.clone()
    found = torch.zeros_like(real0)
    for c in chain:
        start = torch.where(~found & (c >= 0), c, start)
        found = found | (c >= 0)
    h = b["h"][start, r0].float()
    for c in chain:
        ok = c >= 0
        cc = c.clamp_min(0)
        hp = torch.where(b["first"][cc, r0][:, None], torch.zeros_like(h), h)
        legal = b["legal"][cc, r0].clone()
        legal[:, 0] = torch.where(legal.sum(-1) == 0, torch.ones_like(legal[:, 0]), legal[:, 0])
        _, _, hn = act_step(model, b["ids"][cc, r0], b["floats"][cc, r0].float(), b["events"][cc, r0], b["n_events"][cc, r0], legal, hp, amp=amp)
        h = torch.where(ok[:, None], hn, h)
    return h


def aux_inputs(b: dict, tt: torch.Tensor, rr: torch.Tensor, real: torch.Tensor, heads: tuple, cfg, v2, tgt_c) -> dict:
    """The v2 heads' labels and inputs for a batch of chunks ([B, L, ...]; sliced per step by chunk_loss)."""
    aux = {}
    none = cfg.n_moves + cfg.n_species
    lab = b["oppact"][tt, rr].long()
    if "oppact" in heads:
        aux["oppact"] = lab
        aux["oppact_none"] = torch.full_like(lab, none)
    if "belief" in heads:
        B, L = tt.shape
        pid = b["priv_ids"][tt, rr].long().view(B, L, 6, 6)
        pf = b["priv_floats"][tt, rr].float().view(B, L, 6, 3)
        team = pid[..., 0]
        hidden = (pf[..., 1] < 0.5) & (team > 0)
        sp = torch.zeros(B, L, cfg.n_species, device=tt.device).scatter_add_(-1, team.clamp(0, cfg.n_species - 1), hidden.float())
        sp[..., 0] = 0
        aux["bel_sp"] = sp.clamp_max(1)
        rev = b["ids"][tt, rr][..., 36:42].long()  # (the revealed opponent Pokemon, in the model's slot order)
        match = (rev[..., :, None] == team[..., None, :]) & (rev[..., :, None] > 0)
        k = match.float().argmax(-1)
        moves = pid[..., 1:5].gather(2, k[..., None].expand(*k.shape, 4))  # [B, L, 6, 4]
        mv = torch.zeros(B, L, 6, cfg.n_moves, device=tt.device).scatter_add_(-1, moves.clamp(0, cfg.n_moves - 1), torch.ones_like(moves, dtype=torch.float))
        mv[..., 0] = 0
        aux["bel_mv"] = mv.clamp_max(1)
        aux["bel_slot"] = match.any(-1)
    if "critic" in heads:
        aux["priv_ids"] = b["priv_ids"][tt, rr]
        aux["priv_floats"] = b["priv_floats"][tt, rr].float()
        # (the opponent's action replaced by 'unknown' on a fixed share of decisions, as at the bootstrap: deterministic in the
        # indices, so the compiled and eager steps see the same inputs)
        drop = ((tt * 7919 + rr * 104729) % 1000) < int(1000 * v2.critic_act_dropout)
        aux["act_in"] = torch.where(drop, torch.full_like(lab, none), lab)
        aux["tgt_c"] = tgt_c[tt, rr].float()
    if "cumulant" in heads:
        aux["cum_t"] = b["cum_t"][tt, rr].float()
        aux["cum_ok"] = b["cum_ok"][tt, rr] & real
    if "look" in heads:
        aux["q"] = b["q"][tt, rr].float()
        aux["q_ok"] = b["q_ok"][tt, rr] & real
    if "ref_kl" in heads:
        aux["ref_logp"] = b["ref_logp"][tt, rr].float()
    if "katago" in heads:
        aux["kt_own"] = b["kt_own"][tt, rr]
        aux["kt_own_m"] = b["kt_own_m"][tt, rr]
        aux["kt_opp"] = b["kt_opp"][tt, rr]
        aux["kt_opp_m"] = b["kt_opp_m"][tt, rr]
        aux["kt_margin"] = b["kt_margin"][tt, rr]
        aux["kt_ok"] = b["kt_ok"][tt, rr] & real
    if any(hd.startswith("exit_") for hd in heads):
        aux["exit_t"] = b["exit_t"][tt, rr].float()
        aux["exit_q"] = b["exit_q"][tt, rr].float()
        aux["exit_v"] = b["exit_v"][tt, rr].float()
        aux["exit_ok"] = b["exit_ok"][tt, rr] & real
    return aux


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
               policy_weight: float = 1.0, value_all: bool | None = None, step=None, v2=None, tgt_c=None):
    """idx [B, L, 2] (rows of -1: padding); returns (loss, stats, n_pol), all tensors on the device (no host synchronisation
    inside: the caller reads them once). The recurrence starts from the recorded state at each chunk's first decision (with
    v2.burn_in: recomputed from earlier decisions). The policy terms are averaged over the kept decisions, the value term over
    the kept ones (or every decision with value_all); the v2 terms over the decisions they have labels for.
    `step`: a FastStep (default: eager decision_terms); v2: V2Options (default: none of the v2 terms); tgt_c: the critic's
    outcome targets [T, R, 3]."""
    step = step or decision_terms
    v2 = v2 or V2Options()
    heads = tuple(hd for hd in v2.heads() if (hd != "critic" or hasattr(model, "critic")) and (hd != "look" or "q" in b)
                  and (hd != "oppact" or hasattr(model, "oppact")) and (hd != "belief" or hasattr(model, "belief_species"))
                  and (hd != "cumulant" or hasattr(model, "cumulant")) and (hd != "ref_kl" or "ref_logp" in b)
                  and (hd != "katago" or ("kt_ok" in b and hasattr(model, "katago_own")))
                  and (not hd.startswith("exit_") or "exit_t" in b))
    B, L, _ = idx.shape
    t, r = idx[..., 0], idx[..., 1]
    real = t >= 0
    tt, rr = t.clamp_min(0), r.clamp_min(0)
    if v2.burn_in > 0 and "prev" in b:
        h = burn_in_state(model, b, tt[:, 0], rr[:, 0], real[:, 0], v2.burn_in, amp)
    else:
        h = b["h"][tt[:, 0], rr[:, 0]].float()
    value_all = args.value_all if value_all is None else value_all
    # every row of the batch gathered once ([B, L, ...]), then sliced per step
    g = {key: b[key][tt, rr] for key in ("ids", "floats", "events", "n_events", "legal", "first", "action", "logp")}
    g_adv, g_tgt, g_keep = adv[tt, rr].float(), tgt[tt, rr].float(), keep[tt, rr] & real
    g_first = g["first"] & real
    aux = aux_inputs(b, tt, rr, real, heads, model.cfg, v2, tgt_c) if heads else None
    mag = torch.as_tensor(magnet, dtype=torch.float32, device=h.device)
    zero = torch.zeros((), device=h.device)
    sums = [zero] * 7
    extra: dict = {}
    for k in range(L):
        m, sel = real[:, k], g_keep[:, k]
        ak = {key: v[:, k] for key, v in aux.items()} if aux else None
        out = step(model, h, g["ids"][:, k], g["floats"][:, k], g["events"][:, k], g["n_events"][:, k], g["legal"][:, k], m, g_first[:, k],
                   sel, m.clone() if value_all else sel, g["action"][:, k], g["logp"][:, k].float(), g_adv[:, k], g_tgt[:, k], mag,
                   amp=amp, clip=float(args.clip), kl_coef=float(args.kl_behavior), aux=ak, heads=heads, look_eta=float(v2.look_eta))
        h = out[0]
        sums = [s_ + o for s_, o in zip(sums, out[1:8])]
        for key, v in out[8].items():
            extra[key] = extra.get(key, zero) + v
    pol_sum, n_pol, val_sum, n_val, clip_sum, kl_sum, ent_sum = sums
    loss = policy_weight * pol_sum / n_pol.clamp_min(1) + args.value_weight * val_sum / n_val.clamp_min(1)
    d = n_pol.clamp_min(1)
    stats = {"clip_frac": clip_sum.detach() / d, "kl_behavior": kl_sum.detach() / d, "entropy": ent_sum.detach() / d, "n": n_pol + n_val,
             "value_ce": val_sum.detach() / n_val.clamp_min(1)}
    weights = {"oppact": v2.oppact_weight, "belief": v2.belief_weight, "critic": v2.critic_weight, "look": v2.look_weight,
               "cumulant": v2.cumulant_weight, "ref_kl": v2.ref_kl * policy_weight, "katago": v2.katago_weight,
               "exit_value": v2.exit_value}
    for key in ("exit_kl", "exit_rkl", "exit_epg"):
        weights[key] = getattr(v2, key) * v2.exit_lambda.get(key, 1.0) * v2.exit_scale
    for key in ("oppact", "belief", "critic", "look", "cumulant", "ref_kl", "katago", "exit_kl", "exit_rkl", "exit_epg", "exit_value"):
        if key in extra:
            mean = extra[key] / extra[key + "_n"].clamp_min(1)
            loss = loss + weights[key] * mean
            stats[key] = mean.detach()
    if "oppact" in extra:
        stats["oppact_acc"] = extra["oppact_hit"].detach() / extra["oppact_n"].clamp_min(1)
    if "look" in extra:
        stats["look_n"] = extra["look_n"].detach()
    return loss, stats, n_pol


def calibrate_exit(model, b: dict, idx: torch.Tensor, adv, tgt, keep, args, magnet: float, amp: bool, v2) -> dict:
    """v3: each enabled teacher term's lambda, so that its gradient's norm on this batch equals the PPO policy term's (the
    lesson of an untested fixed weight): lambda = |grad policy term| / |grad term|; times the term's own weight (exit_kl
    etc.) when used. One batch, eager."""
    import copy
    a0 = copy.copy(args)
    a0.value_weight = 0.0

    def norm(vv, pw):
        model.zero_grad(set_to_none=True)
        loss, _, _ = chunk_loss(model, b, idx, adv, tgt, keep, a0, magnet, amp, policy_weight=pw, step=None, v2=vv)
        loss.backward()
        n = torch.sqrt(sum((q.grad.float() ** 2).sum() for q in model.parameters() if q.grad is not None))
        model.zero_grad(set_to_none=True)
        return float(n)

    g_pol = norm(V2Options(), 1.0)
    lam = {"policy_grad_norm": g_pol}
    for key in ("exit_kl", "exit_rkl", "exit_epg"):
        if getattr(v2, key) > 0:
            only = V2Options(exit_frac=v2.exit_frac, **{key: 1.0})
            g = norm(only, 0.0)
            if not g > 1e-9:  # (no searched decision in the batch: no gradient to match; tried again next iteration)
                return None
            lam[key] = g_pol / g
            lam[key + "_grad_norm"] = g
    return lam


def check_compiled(model, collector, b: dict, args, amp: bool, train_step: FastStep, act: FastStep, chunks_per_step: int, say, v2=None) -> None:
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
        loss, _, _ = chunk_loss(model, b, pad, adv, tgt, keep, args, 0.03, amp, step=step, v2=v2, tgt_c=tgt)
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


def load_optimizer(opt, saved: dict, params: list) -> bool:
    """The optimizer state of a checkpoint. This optimizer keeps its own implementation settings (fused, foreach,
    weight_decay...: the checkpoint may come from a run with others); when the model has gained the v2/v4 heads (registered
    after every v1 module), the saved state covers its first parameters, which keep their moments, and the new heads start
    fresh. Returns False if param group layout or optimizer type changed (e.g. AdamW <-> Muon), leaving moments fresh."""
    own = opt.state_dict()
    if len(own["param_groups"]) != len(saved["param_groups"]):
        return False
    for g_own, g_saved in zip(own["param_groups"], saved["param_groups"]):
        if bool(g_own.get("use_muon", False)) != bool(g_saved.get("use_muon", False)):
            return False
    for j in range(len(own["param_groups"]) - 1):
        # Adding parameters to an earlier group shifts integer IDs of later groups in the flattened param list
        if len(own["param_groups"][j]["params"]) != len(saved["param_groups"][j]["params"]):
            return False
    n_saved = sum(len(g["params"]) for g in saved["param_groups"])
    if n_saved > len(params):
        return False
    for i, st in saved["state"].items():
        i = int(i)
        if i >= len(params):
            return False
        if "exp_avg" in st and st["exp_avg"].shape != params[i].shape:
            return False
        if "momentum_buffer" in st and st["momentum_buffer"].shape != params[i].shape:
            return False
        own["state"][i] = st
    keep = ("params", "fused", "foreach", "capturable", "differentiable", "maximize", "weight_decay", "decoupled_weight_decay",
            "use_muon", "split_qkv", "lr_ratio", "momentum", "ns_steps", "nesterov")
    for g_own, g_saved in zip(own["param_groups"], saved["param_groups"]):
        for k, v in g_saved.items():
            if k not in keep:
                g_own[k] = v
    opt.load_state_dict(own)
    return True


def lr_schedule(seen: float, decisions_per_step: int, start_iteration: float = 1.0, schedule: str = "ataraxos",
                lr_max: float = 5e-5, lr_min: float = 3e-6, lr_warmup_iters: int = 50,
                lr_total_decisions: float = 30e9, iteration: int = 1) -> tuple[float, float]:
    """Learning rate and magnet schedules.
    ataraxos: Ataraxos's power-law schedules at its equivalent iteration i (5M decisions each, from `start_iteration`).
    cosine (v4): linear warmup over `lr_warmup_iters` from 0.1*lr_max to lr_max, then cosine decay over `lr_total_decisions`
      down to lr_min (scaled by sqrt(decisions_per_step / 24576)); magnet uses the standard 0.05 / i^0.3 base."""
    i = start_iteration + seen / 5e6
    scale = math.sqrt(decisions_per_step / 24576)
    magnet = 0.05 / i ** 0.3
    if schedule == "cosine":
        prog = min(1.0, max(0.0, seen / max(lr_total_decisions, 1.0)))
        lr = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))
        if lr_warmup_iters > 0 and iteration <= lr_warmup_iters:
            w = 0.1 + 0.9 * (iteration / lr_warmup_iters)
            lr *= w
        return lr * scale, magnet
    lr = min(max(0.5 / i ** 1.1, 5e-6), 1e-4) * scale
    return lr, magnet


class OpponentPool:
    """v4 PFSP historical EMA pool: keeps up to `max_size` past EMA snapshots (snapshot 0 is always retained as the anchor),
    samples one per iteration weighted by (1 - wr)^2 + 0.05, and updates its win-rate EMA after each iteration."""

    def __init__(self, out_dir: Path, max_size: int = 16, seed: int = 0):
        self.dir = out_dir / "pool"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.max_size = max(1, max_size)
        self.gen = torch.Generator().manual_seed(seed * 31 + 17)
        self.entries: list[dict] = []  # [{"iter": int, "path": str, "wr": float, "games": int}]
        self._cache: dict[str, dict] = {}
        self.active_idx: int = -1

    def add(self, it: int, ema_model: SelfPlayModel) -> None:
        path = self.dir / f"snap_{it}.pt"
        sd = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}
        torch.save(sd, path.with_suffix(".tmp"))
        os.replace(path.with_suffix(".tmp"), path)
        self._cache[str(path)] = sd
        self.entries.append({"iter": int(it), "path": str(path), "wr": 0.5, "games": 0})
        if len(self.entries) > self.max_size:
            # Always keep entry 0 (initial anchor) and drop the oldest non-anchor snapshot
            dropped = self.entries.pop(1)
            self._cache.pop(dropped["path"], None)

    def sample(self, target_model: SelfPlayModel) -> dict:
        assert self.entries, "OpponentPool is empty"
        weights = torch.tensor([(1.0 - e["wr"]) ** 2 + 0.05 for e in self.entries], dtype=torch.float64)
        idx = int(torch.multinomial(weights / weights.sum(), 1, generator=self.gen).item())
        self.active_idx = idx
        e = self.entries[idx]
        p = e["path"]
        sd = self._cache.get(p)
        if sd is None:
            sd = torch.load(p, map_location="cpu", weights_only=True)
            self._cache[p] = sd
        target_model.load_state_dict(sd)
        return e

    def update(self, games: int, score: float) -> None:
        if self.active_idx < 0 or self.active_idx >= len(self.entries) or games <= 0:
            return
        e = self.entries[self.active_idx]
        wr = score / games
        alpha = 0.25 if e["games"] > 0 else 1.0
        e["wr"] = (1.0 - alpha) * e["wr"] + alpha * wr
        e["games"] += int(games)

    def state_dict(self) -> list[dict]:
        return [dict(e) for e in self.entries]

    def load_state_dict(self, saved: list[dict]) -> None:
        self.entries = [dict(e) for e in saved if os.path.exists(e["path"])]
        self._cache.clear()
        self.active_idx = -1


def probe_chunks(model, collector, args, device, amp: bool, v2=None) -> int:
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
            loss, _, _ = chunk_loss(model, b, idx, adv, tgt, keep, args, 0.01, amp, v2=v2, tgt_c=tgt)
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
    ap.add_argument("--share-a", type=float, default=0.5, help="each game's team comes from --teams-a with this probability")
    ap.add_argument("--magnet-scale", type=float, default=1.0, help="the magnet's multiplier (its schedule's 0.05 / i^0.3 times this; "
                                                                    "the learning rate is not changed)")
    ap.add_argument("--games", type=int, default=4096)
    ap.add_argument("--turns", type=int, default=64, help="turns per game per iteration")
    ap.add_argument("--threads", type=int, default=0, help="environment threads (0: the CPUs)")
    ap.add_argument("--lanes", type=int, default=2, help="environments the games are split into: one steps on the CPU while the GPU "
                                                         "runs another's forward")
    ap.add_argument("--compile", choices=("auto", "on", "off"), default="auto", help="torch.compile the network's steps, checked against "
                                                                                    "eager on the first iteration (auto: on CUDA)")
    ap.add_argument("--fused-adam", choices=("auto", "on", "off"), default="auto", help="auto: on CUDA")
    ap.add_argument("--optimizer", choices=("adamw", "muon"), default="adamw",
                    help="v4: optimizer (adamw: Adam/AdamW, default; muon: Muon+AdamW hybrid on 2D hidden trunk weights)")
    ap.add_argument("--muon-lr-ratio", type=float, default=1.0,
                    help="v4 --optimizer muon: Muon LR multiplier relative to AdamW LR (with Moonlight RMS scaling)")
    ap.add_argument("--muon-momentum", type=float, default=0.95)
    ap.add_argument("--weight-decay", type=float, default=0.0,
                    help="v4: decoupled AdamW weight decay on 2D+ weights (e.g. 1e-4 to preserve plasticity; 0: plain Adam)")
    # v2 (V2_PLAN.md; all off by default: v1)
    ap.add_argument("--oppact-weight", type=float, default=0.0, help="H: predict the opponent's action this turn (loss weight; 0: off)")
    ap.add_argument("--belief-weight", type=float, default=0.0, help="C: predict the opponent's hidden team (loss weight; 0: off)")
    ap.add_argument("--critic", action="store_true", help="A: the privileged critic; its advantages replace the value head's after --critic-warmup")
    ap.add_argument("--critic-weight", type=float, default=1.0)
    ap.add_argument("--critic-warmup", type=int, default=50, help="iterations of this process before the critic's advantages are used")
    ap.add_argument("--critic-act-dropout", type=float, default=0.1)
    ap.add_argument("--dice-k", type=int, default=0, help="B: dice seeds per decision for dice-free advantages (0: off)")
    ap.add_argument("--look-frac", type=float, default=0.0, help="G: share of unforced decisions with one-turn lookahead targets (0: off)")
    ap.add_argument("--look-seeds", type=int, default=2)
    ap.add_argument("--look-eta", type=float, default=0.2, help="G: the target pi_b * exp(Q / eta)")
    ap.add_argument("--look-weight", type=float, default=0.5)
    ap.add_argument("--burn-in", type=int, default=0, help="D: decisions replayed without gradient before each chunk")
    ap.add_argument("--exit-frac", type=float, default=0.0, help="v3: the share of unforced decisions the search teacher labels")
    ap.add_argument("--exit-kl", type=float, default=0.0, help="v3: imitation KL(target || pi), x its calibrated lambda")
    ap.add_argument("--exit-rkl", type=float, default=0.0, help="v3: reverse KL(pi || target), x its calibrated lambda")
    ap.add_argument("--exit-epg", type=float, default=0.0, help="v3: an expected policy gradient on the search's Q, x its lambda")
    ap.add_argument("--exit-value", type=float, default=0.0, help="v3: the value head toward the search's value (a fixed weight)")
    ap.add_argument("--exit-act", action="store_true", help="v3: the search's move is played at searched decisions (out of PPO)")
    ap.add_argument("--exit-decay", type=int, default=0, help="v3: iterations over which the teacher weights fall to 0 (0: constant)")
    ap.add_argument("--exit-sims", type=int, default=8)
    ap.add_argument("--exit-m", type=int, default=4)
    ap.add_argument("--exit-cscale", type=float, default=0.1)
    ap.add_argument("--frozen-opponent", default=None,
                    help="exploiter training: one player of every game is this fixed {cfg, model} checkpoint (read with "
                         "weights_only=True); only the learner's decisions are trained on")
    ap.add_argument("--lr-cooldown", type=int, default=0,
                    help="the learning rate falls linearly over the run's last N iterations (to --lr-cooldown-floor of it)")
    ap.add_argument("--lr-cooldown-floor", type=float, default=0.05)
    ap.add_argument("--shrink-perturb", type=float, default=1.0,
                    help="with --init: the starting weights times this plus a fresh initialization times 1 - this (e.g. 0.8; "
                         "plasticity), once at the start")
    ap.add_argument("--luck", action="store_true",
                    help="AIVAT-style luck correction of the advantages (luck.py): the turn's chance events minus their "
                         "expectation, scaled, subtracted from each one-step error; fitted online, out of sample")
    ap.add_argument("--luck-k", type=int, default=4, help="--luck: re-runs of each turn with fresh dice (the engine only)")
    ap.add_argument("--luck-hp", action="store_true",
                    help="v4 --luck: also include HP-lost and faint deltas alongside chance events (14-dim unbiased residual)")
    ap.add_argument("--luck-epochs", type=float, default=1.0, help="--luck: g's passes over each iteration's data")
    ap.add_argument("--luck-warmup", type=int, default=10, help="--luck: iterations of fitting before the correction is applied")
    ap.add_argument("--exit-teacher", choices=("gumbel", "fullwidth"), default="gumbel",
                    help="fullwidth: chatgpt/fullwidth_search.py, expectimax: every legal own move against every legal "
                         "reply (weighted by the network's opponent policy) in --exit-worlds worlds x --exit-chance dice: an "
                         "unbiased Q of every move (use with --exit-epg; ~W x K x legal pairs evaluations a search)")
    ap.add_argument("--exit-worlds", type=int, default=4)
    ap.add_argument("--exit-chance", type=int, default=4)
    ap.add_argument("--exit-whole-teams", action="store_true", help="fullwidth: determinize whole pool teams first")
    ap.add_argument("--exit-particles", type=int, default=0,
                    help="the teacher's K persistent belief samples per player and game, each with the opponent's memory "
                         "(K evaluations per decision, every decision)")
    ap.add_argument("--exit-select", choices=("random", "entropy"), default="random",
                    help="which decisions the teacher searches: a random exit_frac, or as many, the most uncertain policy first")
    ap.add_argument("--exit-no-rescale", action="store_true",
                    help="the teacher's sigma on the values' own scale instead of min-max rescaled (smaller noise in the target)")
    ap.add_argument("--cumulant-weight", type=float, default=0.0, help="K: the expected-cumulant heads' loss weight (0: off)")
    ap.add_argument("--new-value-head", action="store_true", help="V: a new, bigger value head in place of the starting model's "
                                                                   "(freshly initialized; use --value-warmup)")
    ap.add_argument("--value-layers", type=int, default=3, help="the new value head's hidden layers (512 wide)")
    ap.add_argument("--warmup-lr-mult", type=float, default=1.0, help="the learning rate's multiplier during the value warm-up "
                                                                      "(only the value head and the new heads train then)")
    ap.add_argument("--damage-matrix", action="store_true", help="M: the damage matrix as more inputs of the Pokemon tokens "
                                                                 "(zero-initialized: a v1 model starts unchanged)")
    ap.add_argument("--aux-warmup", type=int, default=0, help="iterations of this process that train only the new heads")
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
    ap.add_argument("--value-trunk-scale", type=float, default=1.0,
                    help="v4: share of value-loss gradient reaching the shared trunk via the value token (e.g. 0.25 prevents value loss from starving policy gradients)")
    ap.add_argument("--katago-weight", type=float, default=0.0,
                    help="v4: KataGo end-of-game ownership & HP/alive margin auxiliary loss weight (0: off)")
    ap.add_argument("--value-all", action="store_true", help="value loss on every decision (Ataraxos: only on the kept ones)")
    ap.add_argument("--filter-quantile", type=float, default=0.5, help="keep |advantage| >= this quantile (Ataraxos 0.75)")
    ap.add_argument("--filter-min", type=float, default=0.01)
    ap.add_argument("--adv-cap-quantile", type=float, default=1.0, help="cap each |advantage| at this quantile of the iteration's "
                                                                       "(winsorizing; the largest are mostly luck); 1: no cap")
    ap.add_argument("--adv-rescale", choices=("none", "rms"), default="none", help="with a cap: rms rescales the capped advantages to "
                                                                                    "the uncapped RMS (the policy gradient keeps its size)")
    ap.add_argument("--adv-norm", action="store_true",
                    help="v4: standardize eligible advantages (zero mean, unit std), clamp to +-adv-z-clip, filter, and rescale kept RMS to --adv-target-rms")
    ap.add_argument("--adv-z-clip", type=float, default=4.0, help="v4 --adv-norm: z-score clip (0: no clip)")
    ap.add_argument("--adv-target-rms", type=float, default=0.10, help="v4 --adv-norm: target RMS of kept advantages (matches raw ~0.10 RMS; keeps magnet/KL balance invariant)")
    ap.add_argument("--lr-schedule", choices=("ataraxos", "cosine"), default="ataraxos", help="v4: learning rate schedule")
    ap.add_argument("--lr-max", type=float, default=5e-5, help="v4 --lr-schedule cosine: peak LR at 24576 decisions/step")
    ap.add_argument("--lr-min", type=float, default=3e-6, help="v4 --lr-schedule cosine: floor LR at --lr-total-decisions")
    ap.add_argument("--lr-warmup-iters", type=int, default=50, help="v4 --lr-schedule cosine: linear warmup iterations")
    ap.add_argument("--lr-total-decisions", type=float, default=30e9, help="v4 --lr-schedule cosine: cosine horizon in decisions")
    ap.add_argument("--ref-kl", type=float, default=0.0, help="v4 R-NaD: KL(pi || pi_ref) weight toward moving reference EMA (0: off)")
    ap.add_argument("--ref-every", type=int, default=500, help="v4 R-NaD: iterations between updating pi_ref from ema")
    ap.add_argument("--target-entropy", type=float, default=0.0, help="v4: adapt magnet multiplier to keep mean entropy near this (nats; 0: off)")
    ap.add_argument("--pool-frac", type=float, default=0.0, help="v4 PFSP: fraction of games played against historical EMA pool (0: off)")
    ap.add_argument("--pool-size", type=int, default=16, help="v4 PFSP: max snapshots retained in pool (anchor 0 always kept)")
    ap.add_argument("--pool-every", type=int, default=200, help="v4 PFSP: iterations between adding ema to the pool")
    ap.add_argument("--pool-switch-every", type=int, default=0,
                    help="v4 PFSP: iterations to hold each sampled pool opponent before resampling (0: auto ~64 turns)")
    ap.add_argument("--target-kl", type=float, default=0.01, help="the policy's change per iteration the adaptive learning rate aims at")
    ap.add_argument("--lr-mult-max", type=float, default=1.0, help="v4: upper cap for adaptive lr_mult (e.g. 2.0 when large ACCUM leaves KL below target)")
    ap.add_argument("--kl-early-stop", type=float, default=0.0,
                    help="v4: stop remaining gradient steps in an iteration if step KL exceeds this multiple of --target-kl (0: off)")
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--ema-extra", default="",
                    help="more EMAs of the weights, comma-separated decays (e.g. 0.9995,0.9999), each the plain average of "
                         "every step's weights until its horizon 1/(1 - decay) is reached (decay min(d, 1 - 1/(n+1)) at step "
                         "n: the starting weights do not dominate it); saved every 100 iterations as ema<d>_<it>.pt and in "
                         "latest.pt. The --ema one (ema_<it>.pt, the in-loop evaluations) is unchanged")
    ap.add_argument("--ema-extra-start", type=int, default=0,
                    help="the --ema-extra averages ignore the run's first N iterations (e.g. a recovery after "
                         "--shrink-perturb) and start from iteration N + 1")
    ap.add_argument("--max-turns", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--layers", type=int, default=7)
    ap.add_argument("--width", type=int, default=288)
    ap.add_argument("--ff", type=int, default=864)
    ap.add_argument("--emb", type=int, default=16, help="species/move embedding dim (v1-v3: 16; v4: 32)")
    ap.add_argument("--extra-features", action="store_true", help="v4: read env.zig's 56 public extra features (opp PP, durations, speed)")
    ap.add_argument("--gated-memory", action="store_true", help="v4: GRU-style residual update gate on carried state h")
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
    ap.add_argument("--no-eval-init", action="store_true", help="do not evaluate against --init (e.g. a grown model's random start)")
    ap.add_argument("--stop-at-score", default=None, help="NAME=X: stop (saving, and writing gate_passed.json) once the EMA scores "
                                                         ">= X against the evaluation opponent NAME in --stop-confirm evaluations in a row")
    ap.add_argument("--stop-confirm", type=int, default=2, help="--stop-at-score: evaluations in a row at or above the score")
    ap.add_argument("--train-blocks-from", type=int, default=-1, help="train only the trunk blocks from this index on (a grown "
                                                                     "model's new blocks: grow_depth.py); every other parameter is frozen (-1: all train)")
    ap.add_argument("--overlap", action="store_true", help="play the next iteration's games while this one trains (CUDA: on a "
                                                           "high-priority stream): the GPU never waits for the environments. The games are played by the "
                                                           "weights one update older (PPO's importance ratio covers it)")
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
    v2 = V2Options(oppact_weight=args.oppact_weight, belief_weight=args.belief_weight, critic=args.critic, critic_weight=args.critic_weight,
                   critic_warmup=args.critic_warmup, critic_act_dropout=args.critic_act_dropout, dice_k=args.dice_k, look_frac=args.look_frac,
                   look_seeds=args.look_seeds, look_eta=args.look_eta, look_weight=args.look_weight, burn_in=args.burn_in,
                   aux_warmup=args.aux_warmup, seed=args.seed, cumulant_weight=args.cumulant_weight, exit_frac=args.exit_frac,
                   exit_kl=args.exit_kl, exit_rkl=args.exit_rkl, exit_epg=args.exit_epg, exit_value=args.exit_value,
                   exit_act=args.exit_act, exit_decay=args.exit_decay, exit_sims=args.exit_sims, exit_m=args.exit_m,
                   exit_cscale=args.exit_cscale, exit_rescale=not args.exit_no_rescale, exit_select=args.exit_select, exit_particles=args.exit_particles,
                   exit_teacher=args.exit_teacher, exit_worlds=args.exit_worlds, exit_chance=args.exit_chance,
                   exit_whole_teams=args.exit_whole_teams,
                   luck_k=args.luck_k if args.luck else 0,
                   luck_hp=bool(args.luck and args.luck_hp),
                   ref_kl=args.ref_kl,
                   katago_weight=args.katago_weight)
    if args.frozen_opponent and args.pool_frac > 0:
        raise SystemExit("--frozen-opponent and --pool-frac cannot both be enabled")
    latest = out / "latest.pt"
    ck = torch.load(latest, map_location=device, weights_only=False) if latest.exists() else None
    init_ck = torch.load(os.path.expanduser(args.init), map_location="cpu", weights_only=False) if (args.init and ck is None) else None
    base = (ck or init_ck or {}).get("cfg") or {"d": args.width, "layers": args.layers, "ff": args.ff, "emb": args.emb}
    # (a checkpoint's own heads are kept, whatever the flags, so its weights load; the flags add heads)
    cfg = Config(**{**base, "oppact_head": base.get("oppact_head", False) or v2.oppact_weight > 0,
                    "belief_heads": base.get("belief_heads", False) or v2.belief_weight > 0, "critic": base.get("critic", False) or v2.critic,
                    "cumulants": base.get("cumulants", False) or v2.cumulant_weight > 0,
                    "damage_matrix": base.get("damage_matrix", False) or args.damage_matrix,
                    "extra_features": base.get("extra_features", False) or args.extra_features,
                    "gated_memory": base.get("gated_memory", False) or args.gated_memory,
                    "katago_heads": base.get("katago_heads", False) or v2.katago_weight > 0,
                    "new_value_head": base.get("new_value_head", False) or args.new_value_head,
                    "value_layers": base.get("value_layers", args.value_layers) if base.get("new_value_head") else args.value_layers})
    args.width, args.layers, args.ff, args.emb = cfg.d, cfg.layers, cfg.ff, cfg.emb
    model = SelfPlayModel(cfg).to(device)
    model.value_trunk_scale = args.value_trunk_scale
    if ck is None and init_ck is None and (cfg.damage_matrix or cfg.extra_features or cfg.gated_memory):
        model.reset_v4_inputs()
    head_names = ("oppact.", "belief_species.", "belief_moves.", "critic.", "cumulant.", "dmg_own_in.", "dmg_opp_in.",
                  "extra_own_in.", "extra_opp_in.", "extra_field_in.", "mem_gate.",
                  "katago_own.", "katago_opp.", "katago_margin.")
    if cfg.new_value_head:
        head_names = head_names + ("value_head.",)

    def load_weights(mod, weights, what):
        if cfg.new_value_head:  # (the starting model's own value head is not loaded when its shape differs: a new one)
            own = mod.state_dict()
            weights = {k: v for k, v in weights.items() if not (k.startswith("value_head.") and own[k].shape != v.shape)}
        missing, unexpected = mod.load_state_dict(weights, strict=False)
        if unexpected or any(not k.startswith(head_names) for k in missing):
            raise SystemExit(f"{what}: the weights do not fit this model (missing {missing[:5]}, unexpected {unexpected[:5]})")
        return missing

    if init_ck is not None:
        added = load_weights(model, init_ck.get("ema") or init_ck["model"], args.init)
        if args.shrink_perturb < 1.0:  # (plasticity: the starting weights shrunk toward a fresh initialization, once)
            torch.manual_seed(args.seed + 991)
            fresh = SelfPlayModel(model.cfg).to(device)
            a_ = args.shrink_perturb
            with torch.no_grad():
                for (n, p_), (_, q_) in zip(model.named_parameters(), fresh.named_parameters()):
                    p_.mul_(a_).add_(q_, alpha=1.0 - a_)
            del fresh
            log(out, f"shrink and perturb: the starting weights x{a_:g} + a fresh initialization x{1 - a_:g} (Ash & Adams 2020)")
    ema = SelfPlayModel(model.cfg).to(device)
    ema.load_state_dict(model.state_dict())
    ema.requires_grad_(False)
    ema_extra = {}
    for d_ in [float(x) for x in args.ema_extra.split(",") if x.strip()]:
        m_ = SelfPlayModel(model.cfg).to(device)
        m_.load_state_dict(model.state_dict())
        ema_extra[d_] = m_.requires_grad_(False)
    # (fused: one kernel for every parameter, and it skips a step whose gradient is not finite on the GPU, without a host read)
    fused = (args.optimizer != "muon") and (args.fused_adam == "on" or (args.fused_adam == "auto" and device.type == "cuda"))
    if args.optimizer == "muon":
        opt = MuonAdamW(split_muon_param_groups(
            model, lr=1e-4, weight_decay=args.weight_decay,
            muon_lr_ratio=args.muon_lr_ratio, muon_momentum=args.muon_momentum,
        ))
        opt_params = [p for g in opt.param_groups for p in g["params"]]
    elif args.weight_decay > 0:
        decay_p = [p for p in model.parameters() if p.ndim >= 2]
        nodecay_p = [p for p in model.parameters() if p.ndim < 2]
        opt = torch.optim.AdamW([{"params": decay_p, "weight_decay": args.weight_decay},
                                 {"params": nodecay_p, "weight_decay": 0.0}], lr=1e-4, fused=fused)
        opt_params = decay_p + nodecay_p
    else:
        opt = torch.optim.Adam(model.parameters(), lr=1e-4, fused=fused)
        opt_params = list(model.parameters())
    found_inf = torch.zeros((), device=device)
    if fused:
        opt.found_inf = found_inf
    state = {"iteration": 0, "seen": 0, "lr_mult": 1.0, "magnet_mult": 1.0}
    luck_n_out = luckmod.N_OUT_HP if (args.luck and args.luck_hp) else luckmod.N_OUT
    corrector = (luckmod.LuckCorrector(model.cfg.d, model.cfg.n_moves, device, epochs=args.luck_epochs, warmup=args.luck_warmup,
                                       seed=args.seed, n_out=luck_n_out) if args.luck else None)
    if corrector is not None and ck is not None and "luck" in ck:
        corrector.load_state_dict(ck["luck"])
    ref_model = None
    if args.ref_kl > 0:
        ref_model = SelfPlayModel(model.cfg).to(device)
        ref_model.load_state_dict(ema.state_dict())
        ref_model.eval().requires_grad_(False)
    if ck is not None:
        added = load_weights(model, ck["model"], latest)
        load_weights(ema, ck["ema"], latest)
        for d_, m_ in ema_extra.items():  # (a decay new to this run starts from the current weights)
            if str(d_) in ck.get("ema_extra", {}):
                load_weights(m_, ck["ema_extra"][str(d_)], latest)
        if ref_model is not None:
            if "ref" in ck:
                load_weights(ref_model, ck["ref"], latest)
            else:
                ref_model.load_state_dict(ema.state_dict())
        opt_loaded = load_optimizer(opt, ck["opt"], opt_params)
        state = ck["state"]
        state.setdefault("magnet_mult", 1.0)
        if state.get("exit_lambda"):
            v2.exit_lambda = dict(state["exit_lambda"])
        log(out, f"resumed at iteration {state['iteration']} ({state['seen']:,} decisions)"
                 + ("" if opt_loaded else "; optimizer moments reset (param group layout changed)")
                 + (f"; new heads added: {sorted({k.split('.')[0] for k in added})}" if added else ""))
    it0 = state["iteration"]  # (the v2 warm-ups count from this process's start)
    if args.train_blocks_from >= 0:  # (a grown model's first stage: only its new trunk blocks learn; frozen parameters get no
        # gradient, so the clipping and the fused Adam skip them, and the EMA keeps them as they are)
        if not args.train_blocks_from < model.cfg.layers:
            raise SystemExit(f"--train-blocks-from {args.train_blocks_from}: the model has {model.cfg.layers} trunk blocks")
        for n_, p_ in model.named_parameters():
            p_.requires_grad_(n_.startswith("blocks.") and int(n_.split(".")[1]) >= args.train_blocks_from)
        n_train = sum(p_.numel() for p_ in model.parameters() if p_.requires_grad)
        log(out, f"training only trunk blocks {args.train_blocks_from}-{model.cfg.layers - 1}: {n_train:,} of "
                 f"{count_parameters(model):,} parameters; the rest frozen")
        if args.value_warmup:
            log(out, "(no value warm-up: the value head is frozen)")
            args.value_warmup = 0
    if v2.heads() or v2.dice_k or v2.burn_in:
        log(out, f"v2: {v2}")
    log(out, f"model {count_parameters(model):,} parameters{' from ' + args.init if args.init else ''}; opt={args.optimizer} "
             f"value_trunk_scale={model.value_trunk_scale:g}; {args.games} games x {args.turns} turns "
             f"per iteration in {len(envs)} lanes on {threads} threads; teams {envs[0].pool_sizes()}; device {device}; schedules from iteration {args.start_iteration:g}, "
             f"value warm-up {args.value_warmup} iterations")
    # evaluation opponents (built once) and the log they write to
    opponents = []
    chosen = [] if args.eval_opponent == ["none"] else (args.eval_opponent or [f"w10000=pv:{evalmod.REFERENCE}"])
    specs = chosen + ([f"init=sp:{args.init}"] if args.init and not args.no_eval_init else [])
    for spec in specs:
        name, _, player = spec.partition("=")
        if not player:
            name, player = os.path.basename(spec.split(":", 1)[-1]), spec
        opponents.append((name, evalmod.make_player(player, device)))
    teams = (args.teams_a, args.teams_b)

    def run_eval(it: int) -> dict:
        """The EMA against every evaluation opponent; their scores by name."""
        scores = {}
        if not opponents:
            return scores
        ema.eval()
        cand = evalmod.SelfPlayPlayer(ema)
        for name, opp in opponents:
            r = evalmod.play(cand, opp, games=args.eval_games, tables=args.tables, teams=teams, share_a=args.share_a, threads=threads,
                             seed=args.eval_seed, temperature=args.eval_temperature, device=device, max_turns=args.max_turns)
            log(out, f"eval iter {it} vs {name}: {100 * r['score']:.1f}% ± {100 * r['se']:.1f} ({r['wins']}-{r['losses']}-{r['ties']} of "
                     f"{r['games']}, {r['seconds']} s)")
            with open(out / "eval.jsonl", "a") as f:
                f.write(json.dumps({"iteration": it, "seen": state["seen"], "opponent": name, **r}) + "\n")
            scores[name] = r["score"]
        return scores

    gate = None
    if args.stop_at_score:
        g_name, _, g_score = args.stop_at_score.partition("=")
        if g_name not in [n for n, _ in opponents] or not g_score:
            raise SystemExit(f"--stop-at-score {args.stop_at_score}: NAME=X with NAME an evaluation opponent ({[n for n, _ in opponents]})")
        gate = (g_name, float(g_score))

    def gate_passed(scores: dict) -> bool:
        """--stop-at-score: counts the evaluations in a row at or above the score (kept in the run state across restarts)."""
        if gate is None or gate[0] not in scores:
            return False
        state["gate_hits"] = state.get("gate_hits", 0) + 1 if scores[gate[0]] >= gate[1] else 0
        if state["gate_hits"] < args.stop_confirm:
            return False
        (out / "gate_passed.json").write_text(json.dumps({"iteration": state["iteration"], "opponent": gate[0],
                                                          "score": scores[gate[0]], "threshold": gate[1]}) + "\n")
        log(out, f"stopping: {gate[0]} scored >= {gate[1]:g} in {args.stop_confirm} evaluations in a row (gate_passed.json)")
        return True

    # (the value head only: the value token is an input of every attention layer, so moving it would move the policy too)
    head_params = {id(p) for p in model.new_head_parameters()}  # (clipped on their own)
    # the warm-ups hold the policy fixed: they train output heads only, never anything the policy's computation reads (the
    # shared network, the input projections of the damage matrix). The value warm-up: the value head and the new output
    # heads; the aux warm-up: the new output heads.
    input_params = {id(p) for p in model.input_parameters()}
    warm_aux_params = head_params - input_params
    value_params = {id(p) for p in model.value_head.parameters()} | warm_aux_params
    evaluating = bool(args.eval_every or args.eval_minutes)
    if evaluating and state["iteration"] == 0 and gate_passed(run_eval(0)):
        args.iterations = 0  # (already there: the starting weights are saved as latest.pt below)
    last_eval = last_save = time.time()
    dead = 0  # (iterations in a row whose every update was skipped)
    checked = False  # (the compiled steps checked against eager, on the first iteration's data)

    def save_latest() -> None:
        if not all(bool(torch.isfinite(p).all()) for p in model.parameters()):
            log(out, "not saving: the weights are not finite (latest.pt keeps the last good state)")
            return
        payload = {"cfg": asdict(model.cfg), "model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "state": state,
                   "ema_extra": {str(d_): m_.state_dict() for d_, m_ in ema_extra.items()},
                   "args": vars(args)}
        if corrector is not None:
            payload["luck"] = corrector.state_dict()
        if ref_model is not None:
            payload["ref"] = ref_model.state_dict()
        if pool is not None:
            payload["pool"] = pool.state_dict()
        torch.save(payload, latest.with_suffix(".tmp"))
        os.replace(latest.with_suffix(".tmp"), latest)
    say = lambda text: log(out, text)  # noqa: E731
    if args.accum > 1 or args.lr_scale != 1.0:
        say(f"gradient step: {args.accum} batch(es) per step (gradient accumulation); learning rate x{args.lr_scale:g} the schedule")
    compiling = args.compile == "on" or (args.compile == "auto" and device.type == "cuda")
    train_step = FastStep(compiling, say)
    act = FastStep(compiling, say, fn=act_step)
    collector = Collector(envs, device, model.cfg.d, args.turns, step=act, v2=v2, cfg=model.cfg)
    if ref_model is not None:
        collector.set_ref(ref_model)
        log(out, f"v4 R-NaD moving reference: ref_kl {args.ref_kl:g}, refreshed from ema every {args.ref_every} iterations")
    pool, pool_model = None, None
    pool_switch_every = args.pool_switch_every or max(1, round(64 / max(args.turns, 1)))
    pool_entry = None
    pool_iters_left = 0
    if args.pool_frac > 0:
        pool = OpponentPool(out, max_size=args.pool_size, seed=args.seed)
        if ck is not None and "pool" in ck:
            pool.load_state_dict(ck["pool"])
        if not pool.entries:
            pool.add(state["iteration"], ema)
        pool_model = SelfPlayModel(model.cfg).to(device).eval().requires_grad_(False)
        collector.set_pool(pool_model, args.pool_frac)
        log(out, f"v4 PFSP opponent pool: {args.pool_frac:.0%} of games vs historical EMA (size <= {args.pool_size}, "
                 f"add every {args.pool_every} iters, switch every {pool_switch_every} iters; {len(pool.entries)} snapshot(s) loaded)")
    if args.frozen_opponent:  # (exploiter: weights only, never run state or pickled objects)
        fck = torch.load(args.frozen_opponent, map_location="cpu", weights_only=True)
        frozen = SelfPlayModel(Config(**fck["cfg"]))
        frozen.load_state_dict(fck.get("ema") or fck["model"])
        frozen = frozen.to(device).eval().requires_grad_(False)
        collector.set_frozen(frozen)
        del fck
        log(out, f"exploiter: the opponent in every game is {args.frozen_opponent}, fixed (the learner plays P1 in half the games)")
    gpu = GpuMonitor(device)
    m_params, e_params = list(model.parameters()), list(ema.parameters())
    ema_extra_params = {d_: list(m_.parameters()) for d_, m_ in ema_extra.items()}
    base_params = [p for p in m_params if id(p) not in head_params]
    new_params = [p for p in m_params if id(p) in head_params]
    gen = torch.Generator(device=device).manual_seed(args.seed)
    chunks_per_step = args.batch_chunks or (64 if device.type != "cuda" else 0)
    overlap = args.overlap
    if overlap and (v2.exit_frac > 0 or args.frozen_opponent or args.pool_frac > 0 or v2.dice_k or v2.look_frac > 0 or v2.critic or v2.cumulant_weight):
        log(out, "--overlap off: the search teacher, a frozen/pool opponent and the v2 counterfactuals, critic and cumulants "
                 "play with the learner's own model")
        overlap = False
    actor = None  # (--overlap: the thread playing the next iteration's games)
    if overlap:
        actor_model = SelfPlayModel(model.cfg).to(device)
        actor_model.load_state_dict(model.state_dict())
        actor_model.requires_grad_(False)
        actor_params = list(actor_model.parameters())
        actor_gen = torch.Generator(device=device).manual_seed(args.seed + 7)
        actor_stream = torch.cuda.Stream(device=device, priority=-1) if device.type == "cuda" else None
        log(out, "overlap: each iteration's games are played while the previous iteration trains, by the weights one update "
                 "older than the learner's" + (" (on a high-priority CUDA stream)" if actor_stream is not None else ""))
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
            branch0 = collector.branch_rows
            exit0 = ((collector.teacher.searched, collector.teacher.kl_sum, collector.teacher.evals) if v2.exit_frac > 0 else None)
            fz0 = (collector.frozen_games, collector.frozen_score) if collector.frozen is not None else None
            if pool is not None:
                if pool_iters_left <= 0 or pool_entry is None:
                    pool_entry = pool.sample(pool_model)
                    collector.h_frozen.zero_()
                    pool_iters_left = pool_switch_every
                pool_iters_left -= 1
            if actor is not None:  # (--overlap: this iteration's games were played during the last one)
                b, collector.boot = actor.wait()
                actor = None
            else:
                b = collector.run(model, amp, gen)
            if pool is not None:
                pool.update(collector.frozen_games - fz0[0], collector.frozen_score - fz0[1])
            if v2.katago_weight > 0 and hasattr(model, "katago_own"):
                b.update(katago_targets(b["ids"], b["floats"], b["valid"], b["first"], b["ended"], b["outcome"]))
            t_act = time.time() - t0
            bad_n, trunc_n = int(collector.bad_rows), int(collector.truncated)  # (read here: no actor is running)
            if not chunks_per_step:
                chunks_per_step = probe_chunks(model, collector, args, device, amp, v2=v2)
                log(out, f"batch: {chunks_per_step} chunks of {args.chunk} decisions per step (measured)")
            if not checked:
                check_compiled(model, collector, b, args, amp, train_step, act, chunks_per_step, say, v2=v2)
                checked = True
            if ref_model is not None and args.ref_every > 0 and it > 1 and (it - 1) % args.ref_every == 0:
                ref_model.load_state_dict(ema.state_dict())
                collector.h_ref.copy_(collector.h)
                log(out, f"v4 R-NaD: updated reference policy from ema at iteration {it - 1}")
            if overlap:  # (the next iteration's games, played meanwhile by the current weights, into the other buffer)
                with torch.no_grad():
                    torch._foreach_copy_(actor_params, m_params)
                collector.swap_buffer()
                actor = _Actor(collector, actor_model, amp, actor_gen, actor_stream)
            luck_note = ""
            if corrector is not None:  # (the luck correction: the models fitted on earlier iterations, then fitted on this one)
                tl0 = time.time()
                D_luck = luckmod.decisions(b, luckmod.value_features(model, b, amp), EVENT_CAP, include_hp=v2.luck_hp)
                delta1, _ = targets(b, collector.boot, 0.0, args.lambda_value)  # (lambda 0: the one-step errors)
                luck_b, lst = corrector.correct(delta1, D_luck)
                corrector.fit(delta1, D_luck)
                luck_note = (f" | luck{'+hp' if v2.luck_hp else ''}: {'applied' if luck_b is not None else 'not applied'}"
                             + (f", one-step errors' variance x{lst['ratio']:.3f} (unseen data), mean {lst['mean']:+.4f}"
                                + (f", per-move mean max {lst['bias_max']:.4f} ({lst['bias_z']:.1f} s.e., {lst['bias_moves']} moves)"
                                   if "bias_z" in lst else "") if "ratio" in lst
                                else f", fitting ({lst['fitted']}/{corrector.warmup} iterations)")
                             + f", {lst['n']:,} decisions, {time.time() - tl0:.1f}s")
                del D_luck
            else:
                luck_b = None
            adv, tgt = targets(b, collector.boot, args.lambda_adv, args.lambda_value, dice=bool(v2.dice_k), luck=luck_b)
            cum_stats = set_cumulant_targets(b, collector.boot, (model, ema)) if v2.cumulant_weight else None
            tgt_c, adv_from = None, "value"
            if v2.critic:
                adv_c, tgt_c = targets(b, collector.boot, args.lambda_adv, args.lambda_value, probs_key="cprobs", dice=bool(v2.dice_k))
                if it - it0 > v2.critic_warmup:
                    adv, adv_from = adv_c, "critic"
            if v2.burn_in:
                b["prev"] = prev_decisions(b["valid"], b["first"])
            aux_warm = it - it0 <= v2.aux_warmup
            eligible = b["valid"] & ~b["forced"]
            if "exit_acted" in b:  # (v3: the search's moves are off the policy's distribution: not in the PPO term)
                eligible = eligible & ~b["exit_acted"]
            if v2.exit_decay:
                v2.exit_scale = max(0.0, 1.0 - (it - it0 - 1) / v2.exit_decay)
            adv, keep, thr, cap, adv_scale = cap_and_filter(adv, eligible, args.adv_cap_quantile, args.filter_quantile, args.filter_min,
                                                            args.adv_rescale, adv_norm=args.adv_norm, adv_z_clip=args.adv_z_clip,
                                                            adv_target_rms=args.adv_target_rms)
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
            lr, magnet = lr_schedule(state["seen"], group * args.chunk, args.start_iteration, schedule=args.lr_schedule,
                                     lr_max=args.lr_max, lr_min=args.lr_min, lr_warmup_iters=args.lr_warmup_iters,
                                     lr_total_decisions=args.lr_total_decisions, iteration=it)
            magnet *= args.magnet_scale * state.get("magnet_mult", 1.0)
            warm = it <= args.value_warmup
            lr *= state["lr_mult"] * args.lr_scale
            if args.lr_cooldown:  # (a linear cooldown over the run's last lr_cooldown iterations, to lr_cooldown_floor)
                lr *= max(args.lr_cooldown_floor, min(1.0, (args.iterations - it) / args.lr_cooldown))
            if warm:
                lr *= args.warmup_lr_mult
            set_optimizer_lr(opt, lr)
            model.train()
            t1 = time.time()
            zero = torch.zeros((), device=device)
            sums = {"loss": zero, "clip_frac": zero, "kl_behavior": zero, "entropy": zero, "value_ce": zero, "skipped": zero}
            aux_sums: dict = {}
            if v2.exit_frac > 0 and (v2.exit_kl or v2.exit_rkl or v2.exit_epg) and not v2.exit_lambda:
                # (the calibration batch: the chunks holding the most searched decisions, so the teacher term has a
                # gradient to measure even when few decisions are searched)
                ct, cr = padded[..., 0], padded[..., 1]
                n_lab = (b["exit_ok"][ct.clamp_min(0), cr.clamp_min(0)] & (ct >= 0)).sum(1)
                cal = padded[torch.argsort(n_lab, descending=True)[:chunks_per_step]]
                lam = calibrate_exit(model, b, cal, adv, tgt, keep, args, magnet, amp, v2)
                if lam is None:
                    log(out, "v3: no searched decision in the calibration batch: the lambdas are calibrated next iteration")
                else:
                    v2.exit_lambda = {k: v for k, v in lam.items() if not k.endswith("grad_norm")}
                    state["exit_lambda"] = v2.exit_lambda
                    log(out, f"v3: the teacher terms' lambdas (their gradient's norm = the PPO policy term's on one batch, "
                        f"{int(n_lab.sort(descending=True).values[:chunks_per_step].sum())} searched decisions): "
                        + ", ".join(f"{k} {v:.4g}" for k, v in lam.items()))
            ran_steps = 0
            early_stopped = False
            for s in range(n_steps):
                ran_steps = s + 1
                opt.zero_grad(set_to_none=True)
                first_b = s * args.accum
                parts = min(args.accum, n_batches - first_b)  # (the last step: only the batches that hold chunks)
                loss = zero
                st = {k: zero for k in ("clip_frac", "kl_behavior", "entropy", "value_ce")}
                for j in range(parts):
                    idx = padded[(first_b + j) * chunks_per_step:(first_b + j + 1) * chunks_per_step]
                    part, pst, n_pol = chunk_loss(model, b, idx, adv, tgt, keep, args, magnet, amp,
                                                  policy_weight=0.0 if (warm or aux_warm) else 1.0, value_all=True if warm else None,
                                                  step=train_step, v2=v2, tgt_c=tgt_c)
                    (part / parts).backward()  # (a non-finite loss gives a non-finite gradient norm: the step is skipped below)
                    loss = loss + part.detach() / parts
                    st = {k: st[k] + pst[k] / parts for k in st}
                    for k in pst:
                        if k not in ("clip_frac", "kl_behavior", "entropy", "n", "value_ce"):
                            aux_sums[k] = aux_sums.get(k, zero) + pst[k] / parts
                if warm or aux_warm:  # (warm-ups: the value warm-up trains the value head and the new heads, the aux warm-up only the new heads)
                    allowed = value_params if warm else warm_aux_params
                    for p in m_params:
                        if id(p) not in allowed:
                            p.grad = None
                # (the new heads are clipped on their own, so their gradients do not shrink the network's own update)
                gnorm = torch.nn.utils.clip_grad_norm_(base_params, args.grad_clip, foreach=True if fused else None)
                if new_params:
                    gnorm = gnorm + torch.nn.utils.clip_grad_norm_(new_params, args.grad_clip, foreach=True if fused else None)
                bad = ~torch.isfinite(gnorm) | ~torch.isfinite(loss.detach())
                if fused:  # (no host read: the fused kernel leaves the weights and moments untouched when found_inf is 1)
                    found_inf.copy_(bad.float())
                    opt.step()
                elif not bool(bad):
                    opt.step()
                with torch.no_grad():  # (EMA; after a skipped step the weights did not move)
                    torch._foreach_lerp_(e_params, m_params, 1 - args.ema)
                    if ema_extra and it > args.ema_extra_start:  # (the plain average of every step's weights until each
                        # horizon, then an EMA; from iteration ema_extra_start + 1: an average begun earlier (a resumed run)
                        # starts again from the current weights)
                        if state.get("ema_extra_from", 0) <= args.ema_extra_start:
                            state["ema_extra_steps"], state["ema_extra_from"] = 0, it
                        n_ = state.get("ema_extra_steps", 0)
                        for d_, ps_ in ema_extra_params.items():
                            torch._foreach_lerp_(ps_, m_params, max(1.0 - d_, 1.0 / (n_ + 1)))
                        state["ema_extra_steps"] = n_ + 1
                ok = ~bad
                sums["loss"] = sums["loss"] + torch.where(ok, loss.detach(), zero)
                for k in ("clip_frac", "kl_behavior", "entropy", "value_ce"):
                    sums[k] = sums[k] + torch.where(ok, st[k], zero)
                sums["skipped"] = sums["skipped"] + bad.float()
                if not warm and args.kl_early_stop > 0 and s + 1 < n_steps:
                    if float(st["kl_behavior"]) > args.kl_early_stop * args.target_kl:
                        early_stopped = True
                        break
            sums = {k: float(v) for k, v in sums.items()}  # (one read of the iteration's statistics)
            aux_sums = {k: float(v) / max(ran_steps, 1) for k, v in aux_sums.items()}
            skipped = int(sums["skipped"])
            steps = ran_steps - skipped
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
            kl_step = sums["kl_behavior"] / max(steps, 1)
            kl_ctrl = max(kl_iter, 0.5 * kl_step)  # also damp --overlap 1-step-delay KL(step) spikes
            if warm:
                pass
            elif kl_ctrl > 2 * args.target_kl or early_stopped:
                state["lr_mult"] = max(0.05, state["lr_mult"] / 1.5)
            elif kl_ctrl < 0.5 * args.target_kl:
                state["lr_mult"] = min(args.lr_mult_max, state["lr_mult"] * 1.5)
            if not warm and args.target_entropy > 0 and steps > 0:
                ent_iter = sums["entropy"] / steps
                if ent_iter < 0.85 * args.target_entropy:
                    state["magnet_mult"] = min(20.0, state.get("magnet_mult", 1.0) * 1.15)
                elif ent_iter > 1.15 * args.target_entropy:
                    state["magnet_mult"] = max(0.05, state.get("magnet_mult", 1.0) / 1.15)
            if pool is not None and args.pool_every > 0 and it % args.pool_every == 0:
                pool.add(it, ema)
            state["iteration"] = it
            state["seen"] += n_dec
            s1 = collector.stats()
            t_end = time.time()
            games = s1["games"] - stats0["games"]
            p1 = (s1["p1_wins"] - stats0["p1_wins"] + 0.5 * (s1["ties"] - stats0["ties"])) / max(games, 1)
            mem = torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0.0
            v2_note = ""
            if aux_sums or v2.dice_k or v2.look_frac or v2.exit_frac or early_stopped:
                parts_ = [f"{k} {aux_sums[k]:.4f}" for k in ("oppact", "oppact_acc", "belief", "critic", "look", "cumulant", "ref_kl",
                                                             "katago", "exit_kl", "exit_rkl", "exit_epg", "exit_value") if k in aux_sums]
                if early_stopped:
                    parts_.append(f"kl-early-stop {steps}/{n_steps}")
                if v2.exit_frac > 0:
                    tch = collector.teacher
                    ns = tch.searched - exit0[0]
                    parts_.append(f"searched {ns:,} ({tch.evals - exit0[2]:,} evaluations), KL(target || pi) "
                                  f"{(tch.kl_sum - exit0[1]) / max(ns, 1):.3f}" + (f", lambda scale {v2.exit_scale:.2f}" if v2.exit_decay else ""))
                if cum_stats is not None:
                    parts_.append(f"cumulant targets known {cum_stats['known']:.0%}")
                if "look_n" in aux_sums:
                    parts_.append(f"lookahead decisions per step {aux_sums['look_n']:,.0f}")
                if v2.critic:
                    parts_.append(f"advantages from {adv_from}")
                if v2.dice_k:
                    parts_.append(f"dice-free {float((b['dice_ok'] & b['valid']).float().sum() / b['valid'].float().sum().clamp_min(1)):.0%}")
                if v2.dice_k or v2.look_frac:
                    parts_.append(f"branches {collector.branch_rows - branch0:,}")
                if aux_warm:
                    parts_.append("aux warm-up")
                v2_note = " | v2: " + ", ".join(parts_)
            opp_note = ""
            if pool is not None and pool_entry is not None:
                pg = collector.frozen_games - fz0[0]
                ps = collector.frozen_score - fz0[1]
                opp_note = (f" | pool(snap_{pool_entry['iter']}, n={len(pool.entries)}): {ps:.0f}/{pg} "
                            f"({ps / max(pg, 1):.1%}, ema {pool_entry['wr']:.1%})")
            elif collector.frozen is not None:
                opp_note = (f" | vs the frozen opponent: {collector.frozen_score - fz0[1]:.0f} of {collector.frozen_games - fz0[0]} games "
                            f"({(collector.frozen_score - fz0[1]) / max(collector.frozen_games - fz0[0], 1):.1%})")
            mag_note = f" (x{state['magnet_mult']:.2f})" if args.target_entropy > 0 else ""
            log(out, f"iter {it}{' (value warm-up)' if warm else ''} decisions {n_dec:,} (kept {int(keep.sum()):,}, |A| >= {thr:.4f}{f', capped at {cap:.4f}' if cap < float('inf') else ''}{f' x{adv_scale:.3f}' if adv_scale != 1.0 else ''}) games {games} P1 {p1:.3f} | "
                     f"loss {sums['loss'] / max(steps, 1):.4f} value CE {sums['value_ce'] / max(steps, 1):.4f} entropy {sums['entropy'] / max(steps, 1):.3f} clip {sums['clip_frac'] / max(steps, 1):.3f} "
                     f"KL(step) {sums['kl_behavior'] / max(steps, 1):.4f} KL(iter) {kl_iter:.4f} | lr {lr:.2e} (x{state['lr_mult']:.2f}) "
                     f"magnet {magnet:.4f}{mag_note} "
                     f"steps {steps}{f' (skipped {skipped}: not finite)' if skipped else ''} | act {t_act:.1f}s train {t_train:.1f}s "
                     f"other {t_end - t0 - t_act - t_train:.1f}s ({n_dec / (t_end - t0):,.0f} decisions/s) mem {mem:.1f} GiB"
                     + gpu.report(((t0, t0 + t_act, "act"), (t1, t1 + t_train, "train"), (t0, t_end, "iteration")))
                         + (f" | rows with non-finite outputs so far {bad_n}" if bad_n else "")
                         + (f" | decisions over {EVENT_CAP} events so far {trunc_n} (the latest {EVENT_CAP} read)"
                            if trunc_n else "")
                         + (f" | engine errors so far {s1['engine_errors']}" if s1["engine_errors"] else "") + v2_note + luck_note + opp_note)
            # (a full checkpoint is ~16 bytes a parameter: written every --save-minutes, not every iteration)
            if time.time() - last_save >= 60 * args.save_minutes or state["iteration"] >= args.iterations:
                save_latest()
                last_save = time.time()
            if it % 100 == 0:
                torch.save({"cfg": asdict(model.cfg), "model": ema.state_dict()}, out / f"ema_{it}.pt")
                for d_, m_ in (ema_extra.items() if it > args.ema_extra_start else ()):
                    torch.save({"cfg": asdict(model.cfg), "model": m_.state_dict()}, out / f"ema{d_:g}_{it}.pt")
            due = (it % args.eval_every == 0) if args.eval_every else (args.eval_minutes > 0 and time.time() - last_eval >= 60 * args.eval_minutes)
            if evaluating and due:
                scores = run_eval(it)
                last_eval = time.time()
                if gate_passed(scores):
                    break

    except KeyboardInterrupt:
        log(out, f"stopped at iteration {state['iteration']}: saving latest.pt")
    finally:
        if state["iteration"] > 0 or (out / "gate_passed.json").exists():
            save_latest()

if __name__ == "__main__":
    main()
