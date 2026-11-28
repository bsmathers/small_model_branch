#!/usr/bin/env python3
"""Full legal joint-action, sampled-chance 1-ply search for RBY OU.

Every world has a <=9×9 payoff matrix. Hidden worlds share our root policy but
have separate opponent strategies/action mappings. No true opponent policy,
private labels, recurrent state, or live battle RNG seed is read by this code.
The repository's determinizer/branch evaluator remains the simulator boundary.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import math
import sys
import time
from pathlib import Path

import torch

from common import REPO, checkpoint_args, digest, path_options, save_json, validate_paths
from matrix_game import normalize, solve, assess_independent

sys.path.insert(0, str(REPO / "selfplay/py"))
from model import Config, SelfPlayModel, trim_events


@dataclass
class SearchConfig:
    mode: str = "nash"
    solver: str = "mirror"
    worlds: int = 4
    chance_samples: int = 4
    validation_samples: int = 4
    tau: float = 0.1
    tau_opp: float | None = None
    solver_iters: int = 512
    solver_tolerance: float = 1e-4
    max_gap: float = 0.01
    branch_batch: int = 1024
    position_batch: int = 16
    whole_teams: bool = True
    prior_mix: float = 1e-4
    two_sided: bool = False

    def validate(self):
        if min(self.worlds, self.chance_samples, self.solver_iters, self.branch_batch, self.position_batch) < 1:
            raise ValueError("Counts must be positive")
        if self.validation_samples < 0:
            raise ValueError("validation_samples must be nonnegative")
        if self.tau < 0 or (self.tau_opp is not None and self.tau_opp < 0) or not 0 <= self.prior_mix < 1:
            raise ValueError("Invalid temperature or prior mix")
        if self.max_gap < 0 or self.solver_tolerance < 0:
            raise ValueError("Gap tolerances must be nonnegative")
        if not all(math.isfinite(x) for x in (self.tau, self.tau if self.tau_opp is None else self.tau_opp,
                                              self.max_gap, self.solver_tolerance, self.prior_mix)):
            raise ValueError("Search parameters must be finite")


def add_search_args(p):
    p.add_argument("--mode", choices=["expectimax", "nash"], default="nash")
    p.add_argument("--solver", choices=["mirror", "rmplus"], default="mirror")
    p.add_argument("--worlds", type=int, default=4)
    p.add_argument("--chance-samples", type=int, default=4)
    p.add_argument("--validation-samples", type=int, default=4, help="Independent dice per cell for audit and ExIt crossfit targets; 0 disables")
    p.add_argument("--tau", type=float, default=0.1, help="Own KL strength on P(win)-P(loss) scale; no Q rescaling")
    p.add_argument("--tau-opp", type=float, default=None)
    p.add_argument("--solver-iters", type=int, default=512)
    p.add_argument("--solver-tolerance", type=float, default=1e-4)
    p.add_argument("--max-gap", type=float, default=0.01, help="Fall back to network and omit ExIt label above this solver gap")
    p.add_argument("--branch-batch", type=int, default=1024, help="Maximum leaf-network batch; lower on OOM")
    p.add_argument("--position-batch", type=int, default=16)
    p.add_argument("--no-whole-teams", action="store_true")
    p.add_argument("--prior-mix", type=float, default=1e-4, help="Uniform support mixed into legal priors")
    p.add_argument("--two-sided", action="store_true", help="Average own and negative opponent leaf values when both can act")


def config_from_args(a):
    keys = set(SearchConfig.__dataclass_fields__) - {"whole_teams"}
    return SearchConfig(**{k: getattr(a, k) for k in keys}, whole_teams=not a.no_whole_teams)


def load_model(path, device, weights="ema"):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = SelfPlayModel(Config(**ck["cfg"]))
    m.load_state_dict(ck.get("ema", ck["model"]) if weights == "ema" else ck["model"])
    return m.to(device).eval(), ck


def nonzero_seeds(shape, generator):
    """Uniform nonzero u64 bit patterns through the int64 ctypes buffer.

    Zig reads uint64; negative Python int64 values intentionally carry its high bit.
    Zero is excluded because the simulator interprets it as 'reuse live RNG'.
    """
    def draw(shape):
        lo = torch.randint(0, 2**32, shape, generator=generator, dtype=torch.int64)
        hi = torch.randint(0, 2**32, shape, generator=generator, dtype=torch.int64)
        return (hi << 32) | lo
    seeds = draw(shape)
    zero = seeds == 0
    while bool(zero.any()):
        seeds[zero] = draw((int(zero.sum()),))
        zero = seeds == 0
    return seeds


def reverse_public_events(events):
    """Both sides' HP in these tokens is PUBLIC percentage (events.zig)."""
    ev = events.clone()
    for column in (1, 3):
        side = ev[..., column]
        ev[..., column] = torch.where(side == 1, 2, torch.where(side == 2, 1, side))
    return ev


class FullWidthSearch:
    def __init__(self, model, config=None, seed=0):
        self.model = model
        self.config = config or SearchConfig()
        self.config.validate()
        self.gen = torch.Generator().manual_seed(seed)
        self.device = next(model.parameters()).device
        self.stats = dict(positions=0, joint_cells=0, branch_evals=0, network_evals=0, fallbacks=0,
                          gap_sum=0.0, max_gap=0.0, kl_sum=0.0, fixed_gain_sum=0.0,
                          leaf_opponent_fallbacks=0, validation_positions=0, validation_gain_sum=0.0,
                          validation_value_sum=0.0, seconds=0.0)

    def _prior(self, logits, legal):
        p = torch.softmax(logits.float().masked_fill(~legal, -torch.inf), -1)
        p = (1-self.config.prior_mix)*p + self.config.prior_mix*legal.float()/legal.sum(-1, keepdim=True)
        return normalize(p, legal)

    def _copy(self, raw):
        # Env.branch returns reused scratch buffers, including on CPU. Never retain aliases.
        return {k: raw[k].to(self.device, copy=True) for k in
                ("ids", "floats", "events", "n_events", "legal", "valid", "ended", "outcome")}

    def _forward(self, ob, h, amp):
        ev, nev = trim_events(ob["events"], ob["n_events"])
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=amp):
            out = self.model.step(ob["ids"], ob["floats"].float(), ev, nev, ob["legal"], h)
        self.stats["network_evals"] += len(h)
        return out[0].float(), out[1].float(), out[2].float()

    def _opponents(self, env, o, rows, dets, amp):
        W, dev = self.config.worlds, self.device
        rr = rows.cpu().repeat_interleave(W)
        me = rr % 2
        zero = torch.zeros(len(rr), dtype=torch.long)
        raw = env.branch(rr//2, me, zero, zero, zero, det_seeds=dets.flatten(), det_for=me,
                         observe=torch.ones(len(rr), dtype=torch.uint8))
        ob = self._copy(raw)
        valid = ob["valid"].bool()
        legal = ob["legal"].bool().clone()
        legal[~valid] = False
        legal[~valid, 0] = True  # A genuine no-decision dummy; engine ignores its slot.
        h = torch.zeros(len(rr), self.model.cfg.d, device=dev)
        prior = legal.float()/legal.sum(-1, keepdim=True)
        idx = torch.nonzero(valid).flatten()
        if len(idx):
            # Cold-start hypothetical opponent. Only our own PUBLIC log is used, with sides reversed.
            # Its time window need not equal the opponent's real last-decision window: a model approximation.
            ev = reverse_public_events(o["events"][rows]).repeat_interleave(W, 0)
            nev = o["n_events"][rows].repeat_interleave(W, 0)
            ob["events"], ob["n_events"], ob["legal"] = ev, nev, legal
            for start in range(0, len(idx), self.config.branch_batch):
                ix = idx[start:start+self.config.branch_batch]
                logits, _, hn = self._forward({k: v[ix] for k, v in ob.items()}, h[ix], amp)
                prior[ix] = self._prior(logits, legal[ix])
                h[ix] = hn
        return prior.view(len(rows), W, 9), legal.view(len(rows), W, 9), h.view(len(rows), W, -1)

    def _leaf(self, env, rows, own, opp, dice, dets, h, amp, opposite=False):
        me = (rows.cpu() % 2)
        p = 1-me if opposite else me
        raw = env.branch(rows.cpu()//2, p, opp.cpu() if opposite else own.cpu(),
                         own.cpu() if opposite else opp.cpu(), dice, det_seeds=dets, det_for=me)
        ob = self._copy(raw)
        ended, valid = ob["ended"].bool(), ob["valid"].bool()
        # Engine outcome is P1's; convert to the valued side, then caller negates if needed.
        outcome = ob["outcome"].float()
        value = torch.where(p.to(self.device) == 0, outcome, -outcome)
        ix = torch.nonzero(valid & ~ended).flatten()
        if len(ix):
            _, logits, _ = self._forward({k: v[ix] for k, v in ob.items()}, h[ix], amp)
            pv = torch.softmax(logits, -1)
            value[ix] = pv[:, 0] - pv[:, 1]
        self.stats["branch_evals"] += len(rows)
        return value, valid | ended

    @torch.no_grad()
    def search(self, env, o, rows, logits, h_after, amp=False):
        """rows are environment row IDs; logits/h_after are ALREADY sliced to rows.
        h_after is our recurrent state after reading the root observation, before the action.
        """
        if len(rows) == 0:
            raise ValueError("Search needs at least one root")
        env.set_team_det(self.config.whole_teams)
        parts = []
        for start in range(0, len(rows), self.config.position_batch):
            sl = slice(start, start+self.config.position_batch)
            parts.append(self._search(env, o, rows[sl], logits[sl], h_after[sl], amp))
        return {k: torch.cat([x[k] for x in parts], 0) for k in parts[0]}

    def _payoffs(self, env, rows, own_legal, opp_legal, opp_h, h_after, dets, dice, amp):
        c, dev, N = self.config, self.device, len(rows)
        K = dice.shape[-1]
        legal_cells = own_legal[:, None, :, None] & opp_legal[:, :, None, :]
        ir, iw, ia, ib = torch.nonzero(legal_cells, as_tuple=True)
        cells = len(ir)
        # Every legal pair receives exactly K chance samples. Same seeds across all actions within a world.
        ir, iw, ia, ib = [x.repeat_interleave(K) for x in (ir, iw, ia, ib)]
        ik = torch.arange(K, device=dev).repeat(cells)
        samples = torch.zeros((N, c.worlds, K, 9, 9), device=dev)
        counts = torch.zeros((N, c.worlds, 9, 9), device=dev)
        for start in range(0, len(ir), c.branch_batch):
            sl = slice(start, start+c.branch_batch)
            r, w, a, b, k = ir[sl], iw[sl], ia[sl], ib[sl], ik[sl]
            ds = dets[r.cpu(), w.cpu()]
            ss = dice[r.cpu(), w.cpu(), k.cpu()]
            val, ok = self._leaf(env, rows[r], a, b, ss, ds, h_after[r], amp)
            needed = torch.ones_like(ok) if c.two_sided else ~ok
            if bool(needed.any()):
                ix = torch.nonzero(needed).flatten()
                vo, oko = self._leaf(env, rows[r[ix]], a[ix], b[ix], ss[ix.cpu()], ds[ix.cpu()], opp_h[r[ix], w[ix]], amp, opposite=True)
                if bool((~ok[ix] & ~oko).any()):
                    raise RuntimeError("Nonterminal branch has no valueable decision on either side")
                self.stats["leaf_opponent_fallbacks"] += int((~ok[ix]).sum())
                both = ok[ix] & oko
                val[ix] = torch.where(both, (val[ix]-vo)/2 if c.two_sided else val[ix],
                                      torch.where(oko, -vo, val[ix]))
            samples[r, w, k, a, b] = val
            counts.view(-1).index_add_(0, ((r*c.worlds+w)*9+a)*9+b, torch.ones_like(val))
        if not bool((counts[legal_cells] == K).all()):
            raise RuntimeError("Incomplete full-width search")
        M = samples.mean(2)
        se = (samples.var(2, unbiased=True)/K).sqrt() if K > 1 else torch.full_like(M, float("nan"))
        return M, se, counts, legal_cells, samples

    def _search(self, env, o, rows, logits, h_after, amp):
        t0 = time.monotonic()
        c, dev, N = self.config, self.device, len(rows)
        own_legal = o["legal"][rows].bool()
        if not bool(o["valid"][rows].all()) or bool((own_legal.sum(-1) == 0).any()):
            raise ValueError("Invalid root decision")
        p0 = self._prior(logits, own_legal)
        dets = nonzero_seeds((N, c.worlds), self.gen)
        dice = nonzero_seeds((N, c.worlds, c.chance_samples), self.gen)
        q0, opp_legal, opp_h = self._opponents(env, o, rows, dets, amp)
        M, se, counts, legal_cells, _ = self._payoffs(env, rows, own_legal, opp_legal, opp_h, h_after, dets, dice, amp)
        result = solve(M, p0, q0, own_legal, opp_legal, mode=c.mode, solver=c.solver, tau=c.tau,
                       tau_opp=c.tau_opp, iterations=c.solver_iters, tolerance=c.solver_tolerance)
        good = result["gap"] <= c.max_gap
        policy = torch.where(good[:, None], result["policy"], p0)
        kl = (policy*(policy.clamp_min(1e-30).log()-p0.clamp_min(1e-30).log())).sum(-1)
        self.stats["positions"] += N
        self.stats["joint_cells"] += int(legal_cells.sum())
        self.stats["fallbacks"] += int((~good).sum())
        self.stats["gap_sum"] += float(result["gap"].sum())
        self.stats["max_gap"] = max(self.stats["max_gap"], float(result["gap"].max()))
        self.stats["kl_sum"] += float(kl.sum())
        self.stats["fixed_gain_sum"] += float(result["fixed_opponent_gain"][good].sum())
        audit = {}
        if c.validation_samples:
            # Freeze x and y BEFORE drawing independent evaluation dice. No gain-based gate.
            test_dice = nonzero_seeds((N, c.worlds, c.validation_samples), self.gen)
            test_M, _, test_counts, _, test_samples = self._payoffs(
                env, rows, own_legal, opp_legal, opp_h, h_after, dets, test_dice, amp)
            assessed = assess_independent(test_samples, policy, p0, result["opponent"], q0)
            audit = {"validation_"+k: v for k, v in assessed.items()}
            audit.update(validation_payoff=test_M, validation_counts=test_counts)
            self.stats["validation_positions"] += N
            self.stats["validation_gain_sum"] += float(assessed["gain"].sum())
            self.stats["validation_value_sum"] += float(assessed["value"].sum())
        self.stats["seconds"] += time.monotonic()-t0
        return dict(**audit, policy=policy, prior=p0, opponent_prior=q0, opponent=result["opponent"],
                    payoff=M, chance_se=se, counts=counts, legal_cells=legal_cells,
                    gap=result["gap"], valid_target=good, q=result["q"], value=result["value"],
                    fixed_opponent_gain=result["fixed_opponent_gain"], kl=kl)


class NetworkPlayer:
    """Use the same event window as training/ExIt, including long public logs."""
    def __init__(self, model):
        self.model, self.d = model, model.cfg.d

    @torch.no_grad()
    def __call__(self, o, rows, h, amp):
        events, n_events = trim_events(o["events"][rows], o["n_events"][rows])
        with torch.autocast(h.device.type, dtype=torch.bfloat16, enabled=amp):
            logits, _, hn = self.model.step(o["ids"][rows], o["floats"][rows], events,
                                            n_events, o["legal"][rows], h)
        return logits.float(), hn.float()


class FullWidthPlayer(NetworkPlayer):
    def __init__(self, model, config, seed=0):
        super().__init__(model)
        self.searcher = FullWidthSearch(model, config, seed)
        self.temperature = 1.0

    def attach(self, env, R, device):
        self.env = env

    @torch.no_grad()
    def __call__(self, o, rows, h, amp):
        logits, hn = super().__call__(o, rows, h, amp)
        selected = ~o["forced"][rows].bool() & (o["legal"][rows].sum(-1) > 1)
        if bool(selected.any()):
            r = self.searcher.search(self.env, o, rows[selected], logits[selected], hn[selected].float(), amp)
            logits[selected] = r["policy"].clamp_min(1e-30).log().masked_fill(o["legal"][rows[selected]] == 0, -torch.inf)
        return logits, hn.float()


def pool_matches(matches):
    """Pool the evaluator's pair-level standard errors, retaining between-batch variation."""
    N = sum(r["games"]//2 for r in matches)
    score = sum((r["games"]//2)*r["score"] for r in matches)/N
    ss = sum((r["games"]//2)*(r["games"]//2-1)*r["se"]**2+(r["games"]//2)*r["score"]**2 for r in matches)
    se = math.sqrt(max(0, (ss-N*score**2)/(N-1))/N) if N > 1 else None
    return dict(score=score, se=se, **{k: sum(r[k] for r in matches) for k in
                ("games", "wins", "losses", "ties", "seconds", "invalid_actions", "cut_off")})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--out", type=Path, required=True, help="New JSON output path")
    p.add_argument("--weights", choices=["ema", "live"], default="ema")
    p.add_argument("--games", type=int, default=200)
    p.add_argument("--match-batch", type=int, default=32)
    p.add_argument("--seed", type=int, default=92001)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--device", default="cuda")
    add_search_args(p)
    path_options(p)
    a = p.parse_args()
    if a.out.exists() or min(a.games, a.match_batch, a.threads) < 1:
        p.error("Use a new --out path and positive games/batch/threads")
    torch.set_num_threads(a.threads)
    checkpoint_hash = digest(a.checkpoint)
    m, ck = load_model(a.checkpoint, a.device, a.weights)
    if checkpoint_hash != digest(a.checkpoint):
        p.error("Checkpoint changed while loading; use a frozen checkpoint copy")
    recipe = checkpoint_args(ck, {k: getattr(a, k) for k in ("tables", "teams_a", "teams_b", "share_a")})
    validate_paths(recipe)
    cfg = config_from_args(a)
    cfg.validate()
    import evaluate as ev
    games, batch = 4*math.ceil(a.games/4), 4*math.ceil(a.match_batch/4)
    matches, diagnostics = [], []
    for offset in range(0, games, batch):
        seed = a.seed+1009*(offset//batch)
        torch.manual_seed(seed)
        player = FullWidthPlayer(m, cfg, seed)
        r = ev.play(player, NetworkPlayer(m), games=min(batch, games-offset), tables=recipe.tables,
                    teams=(recipe.teams_a, recipe.teams_b), share_a=recipe.share_a, threads=a.threads,
                    seed=seed, device=a.device, max_turns=recipe.max_turns)
        matches.append(r)
        diagnostics.append(dict(player.searcher.stats))
        summary = pool_matches(matches)
        print(f"{summary['games']} games: {summary['score']:.1%} ± {summary['se']:.1%}; "
              f"last batch {player.searcher.stats['branch_evals']:,} branches, "
              f"{player.searcher.stats['fallbacks']} solver fallbacks", flush=True)
        stats = player.searcher.stats
        if stats["validation_positions"]:
            print(f"  mean fixed-opponent gain: fit {stats['fixed_gain_sum']/stats['positions']:+.6f}, "
                  f"independent dice {stats['validation_gain_sum']/stats['validation_positions']:+.6f} "
                  "(model value scale, same hidden worlds)", flush=True)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        save_json(a.out, dict(checkpoint_sha256=checkpoint_hash, search=asdict(cfg), weights=a.weights,
                              seed=a.seed, recipe=vars(recipe), matches=matches, search_stats=diagnostics, summary=summary))
    print(f"Saved {a.out}; ± is one standard error. Chance values are Monte Carlo estimates, not exact enumeration.")


if __name__ == "__main__":
    main()
