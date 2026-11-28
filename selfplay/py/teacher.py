"""The search teacher for v3 (ExIt): the honest Gumbel search of search_player.py (--mode gumbel --det), for use inside
the training collector as well as in matches.

At each searched decision: Gumbel-top-m own candidates, sequential halving over `sims` simulations; each simulation
determinizes the game from the player's view (env.zig determinize: no hidden information), samples the opponent's reply
from the network on the opponent's view in that copy with no memory, steps once with a fresh dice seed (the round's
candidates share the simulation's determinization, reply and dice), and values the result by the network at the player's
next decision (or the game's result; or minus the opponent's value, no memory, when the next decision is the opponent's
alone). Completed Q (unvisited: the mixed value), min-max rescaled, sigma = (50 + max visits) cscale q (mctx).

Returns per searched row: the action (the best surviving candidate), the improved policy softmax(logits + sigma) (the
imitation target), the completed Q of every slot (a critic for an expected policy gradient), and the search value
sum_a target(a) Q(a).
"""
from __future__ import annotations

import math

import torch

from model import trim_events


class Particles:
    """Persistent belief samples ("particles") for the teacher: per row (a player in a game), K determinization seeds fixed
    for the game (env.zig determinize draws each slot from its own stream, so a seed's sample stays put wherever the
    player's knowledge does: 89% of consecutive turns keep the same sampled team, against 53% for fresh seeds), and in each
    the opponent's memory, built every turn from the opponent's view in that world and the public log. The search draws
    its simulations' worlds from the particles and the opponent's reply from its policy there, with memory: a stable,
    consistent picture of the opponent across the game instead of a fresh sample each turn. Unweighted (no likelihood
    reweighting yet). Costs K evaluations per opponent decision; the search then needs no evaluations of its own for the
    opponent's reply."""

    def __init__(self, R: int, K: int, d: int, device, seed: int = 0):
        self.K, self.d, self.device = K, d, device
        self.gen = torch.Generator().manual_seed(seed * 31 + 5)
        self.seeds = torch.randint(1, 2**62, (R, K), generator=self.gen)
        self.h = torch.zeros(R, K, d, device=device)
        self.probs = torch.zeros(R, K, 9, device=device)
        self.probs[..., 0] = 1.0
        self.evals = 0

    @torch.no_grad()
    def update(self, model, env, o: dict, rows: torch.Tensor, amp: bool) -> None:
        """rows: the rows whose opponent (row ^ 1) has a decision now (o: every row's observation, between steps): each
        particle's opponent policy now (for this step's searches) and its memory after this decision."""
        if rows.numel() == 0:
            return
        dev, K = self.device, self.K
        first = (o["first"].bool()[rows] | o["first"].bool()[rows ^ 1]).cpu()
        rc = rows.cpu()
        if bool(first.any()):  # (a new game: new particles)
            fr = rc[first]
            self.seeds[fr] = torch.randint(1, 2**62, (fr.numel(), K), generator=self.gen)
            self.h[fr.to(dev)] = 0.0
        n = rows.numel()
        rr = rc.repeat_interleave(K)
        me = rr % 2
        zero = torch.zeros(rr.numel(), dtype=torch.long)
        ob = env.branch(rr // 2, me, zero, zero, zero, det_seeds=self.seeds[rc].flatten(), det_for=me,
                        observe=torch.ones(rr.numel(), dtype=torch.uint8))
        ob = {k: v.to(dev) for k, v in ob.items()}
        ov = ob["valid"].bool()
        orow = (rows ^ 1).repeat_interleave(K)
        ev, nev = trim_events(o["events"][orow], o["n_events"][orow])
        lgl = ob["legal"].clone()
        lgl[~ov, 0] = 1
        h0 = self.h[rows].reshape(n * K, self.d)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
            lo, _, hn = model.step(ob["ids"], ob["floats"], ev, nev, lgl, h0)
        self.evals += int(rr.numel())
        yo = torch.softmax(lo.float().masked_fill(lgl == 0, float("-inf")), -1).nan_to_num(0.0)
        has = ov & ~ob["forced"].bool()
        yo = torch.where(has[:, None], yo, torch.nn.functional.one_hot(lgl.float().argmax(-1), 9).float())
        self.probs[rows] = yo.view(n, K, 9)
        self.h[rows] = torch.where(ov[:, None], hn.float(), h0).view(n, K, self.d)


class GumbelTeacher:
    def __init__(self, model, sims: int = 8, m: int = 4, cscale: float = 0.1, seed: int = 0, rescale: bool = True):
        self.model, self.sims, self.m, self.cscale, self.rescale = model, sims, m, cscale, rescale
        self.gen = torch.Generator().manual_seed(seed * 7919 + 11)
        self.evals = 0
        self.searched = 0
        self.kl_sum = 0.0

    @torch.no_grad()
    def _value(self, env, rows, players, own, opp, seeds, dets, det_for, h_state, amp):
        """Branch values from `players`' side (P(win) - P(loss) at its next decision, or the result) and their validity."""
        out = env.branch(rows.cpu() // 2, players.cpu(), own.cpu(), opp.cpu(), seeds, det_seeds=dets, det_for=det_for.cpu())
        dev = h_state.device
        ob = {k: v.to(dev) for k, v in out.items()}
        valid = ob["valid"].bool()
        ev, nev = trim_events(ob["events"], ob["n_events"])
        legal = ob["legal"].clone()
        legal[~valid, 0] = 1
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
            _, value, _ = self.model.step(ob["ids"], ob["floats"], ev, nev, legal, h_state)
        p = torch.softmax(value.float(), -1)
        v = p[:, 0] - p[:, 1]
        res = ob["outcome"].to(dev).float()
        mine = torch.where(players.to(dev) == 0, res, -res)
        ended = ob["ended"].bool()
        self.evals += int(rows.numel())
        return torch.where(ended, mine, v), ended | valid

    @torch.no_grad()
    def _reply(self, env, o, rows, dets, S, amp):
        """The opponent's reply in each simulation's determinized copy: its policy on its view there, no memory."""
        dev = rows.device
        n = rows.numel()
        d = self.model.cfg.d
        orow_all = rows ^ 1
        # the opponent's view in each simulation's determinized copy, and its reply (no memory)
        rr = rows.repeat_interleave(S)
        me = rr % 2
        zero = torch.zeros(rr.numel(), dtype=torch.long)
        ob = env.branch(rr.cpu() // 2, me.cpu(), zero, zero, zero, det_seeds=dets.flatten(), det_for=me.cpu(),
                        observe=torch.ones(rr.numel(), dtype=torch.uint8))
        ob = {k: v.to(dev) for k, v in ob.items()}
        ov = ob["valid"].bool()
        orow = orow_all.repeat_interleave(S)
        ev, nev = trim_events(o["events"][orow], o["n_events"][orow])
        lgl = ob["legal"].clone()
        lgl[~ov, 0] = 1
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
            lo, _, _ = self.model.step(ob["ids"], ob["floats"], ev, nev, lgl, torch.zeros(rr.numel(), d, device=dev))
        self.evals += int(rr.numel())
        yo = torch.softmax(lo.float().masked_fill(lgl == 0, float("-inf")), -1).nan_to_num(0.0)
        has = ov & ~ob["forced"].bool()
        yo = torch.where(has[:, None], yo, torch.nn.functional.one_hot(lgl.float().argmax(-1), 9).float())
        return torch.multinomial(yo.cpu(), 1).view(n, S)

    @torch.no_grad()
    def search(self, env, o: dict, rows: torch.Tensor, logits: torch.Tensor, value: torch.Tensor, h_lane: torch.Tensor,
               amp: bool, belief: Particles | None = None) -> dict:
        """rows [n]: the searched rows of this environment (its local indices; between steps); logits [n, 9] their policy
        logits, value [n] their P(win) - P(loss), h_lane [R, d] every row's state after its current decision. belief: the
        rows' particles, updated this step (each simulation's world and the opponent's reply from one of them)."""
        dev = logits.device
        n = rows.numel()
        d = h_lane.shape[1]
        legal = o["legal"][rows].bool()
        lg = logits.float().masked_fill(~legal, float("-inf"))
        pi = torch.softmax(lg, -1)
        u = torch.rand(n, 9, generator=self.gen).clamp(1e-20, 1 - 1e-7)
        score0 = (-torch.log(-torch.log(u))).to(dev) + lg
        m = min(self.m, 9)
        cand = torch.argsort(score0, -1, descending=True)[:, :m]
        rem = torch.arange(m, device=dev)[None, :] < legal.sum(-1).clamp_max(m)[:, None]
        qsum = torch.zeros(n, 9, device=dev)
        visits = torch.zeros(n, 9, device=dev)
        phases = max(1, math.ceil(math.log2(m))) if m > 1 else 1

        def sigma():
            sum_n = visits.sum(-1)
            vis = visits > 0
            q = qsum / visits.clamp_min(1)
            pv = (pi * vis).sum(-1)
            mix = (value + sum_n / pv.clamp_min(1e-12) * (pi * q * vis).sum(-1)) / (1 + sum_n)
            mix = torch.where(pv > 0, mix, value)
            qc = torch.where(vis, q, mix[:, None]).masked_fill(~legal, 0.0)
            if self.rescale:  # (mctx: min-max over the slots: any spread becomes 0..1)
                lo = qc.masked_fill(~legal, float("inf")).min(-1, keepdim=True).values
                hi = qc.masked_fill(~legal, float("-inf")).max(-1, keepdim=True).values
                qh = ((qc - lo) / (hi - lo).clamp_min(1e-8)).masked_fill(~legal, 0.0)
            else:  # (the values' own scale: P(win) - P(loss) in [-1, 1] -> [0, 1]; a small spread stays small)
                qh = ((qc + 1) / 2).masked_fill(~legal, 0.0)
            return (50 + visits.max(-1, keepdim=True).values) * self.cscale * qh, qc

        for ph in range(phases):
            k_rem = rem.sum(-1)
            per = (self.sims // (phases * k_rem.clamp_min(1))).clamp_min(1)
            S = int(per.max())
            seeds = torch.randint(1, 2**62, (n, S), generator=self.gen)
            if belief is not None:  # (each simulation in one of the row's particles, uniformly; its opponent with memory)
                pk = torch.randint(0, belief.K, (n, S), generator=self.gen)
                rcpu = rows.cpu()
                dets = belief.seeds[rcpu[:, None], pk]
                yo = belief.probs[rows[:, None], pk.to(dev)].view(n * S, 9)
                reply = torch.multinomial(yo.cpu(), 1).view(n, S)
            else:
                dets = torch.randint(1, 2**62, (n, S), generator=self.gen)
                reply = self._reply(env, o, rows, dets, S, amp)
            # the round's simulations: every surviving candidate under each of its simulations
            job = rem[:, :, None] & (torch.arange(S, device=dev)[None, None, :] < per[:, None, None])
            jr, jc, js = torch.nonzero(job, as_tuple=True)
            own = cand[jr, jc]
            jrc, jsc = jr.cpu(), js.cpu()
            opp = reply[jrc, jsc].to(dev)
            sj, dj = seeds[jrc, jsc], dets[jrc, jsc]
            prow = rows[jr]
            mej = prow % 2
            val, ok = self._value(env, prow, mej, own, opp, sj, dj, mej, h_lane[prow], amp)
            miss = ~ok
            if bool(miss.any()):
                mm = miss.cpu()
                vo, oko = self._value(env, prow[miss], 1 - mej[miss], opp[miss], own[miss], sj[mm], dj[mm], mej[miss],
                                      torch.zeros(int(miss.sum()), d, device=dev), amp)
                val = val.clone()
                val[miss] = torch.where(oko, -vo, torch.zeros_like(vo))
            qsum.view(-1).index_add_(0, jr * 9 + own, val)
            visits.view(-1).index_add_(0, jr * 9 + own, torch.ones_like(val))
            if ph < phases - 1:
                sg, _ = sigma()
                sc = (score0 + sg).gather(1, cand).masked_fill(~rem, float("-inf"))
                ranks = torch.argsort(torch.argsort(sc, -1, descending=True), -1)
                rem = rem & (ranks < ((k_rem + 1) // 2)[:, None])
        sg, qc = sigma()
        sc = (score0 + sg).gather(1, cand).masked_fill(~rem, float("-inf"))
        action = cand.gather(1, sc.argmax(-1, keepdim=True)).squeeze(1)
        target = torch.softmax(lg + sg, -1)
        kl = (target * (torch.log(target.clamp_min(1e-12)) - torch.log(pi.clamp_min(1e-12)))).masked_fill(~legal, 0.0).sum(-1)
        self.searched += n
        self.kl_sum += float(kl.sum())
        ent = lambda x: float(-(x * torch.log(x.clamp_min(1e-12))).masked_fill(~legal, 0.0).sum(-1).sum())  # noqa: E731
        self.h_pi = getattr(self, "h_pi", 0.0) + ent(pi)
        self.h_target = getattr(self, "h_target", 0.0) + ent(target)
        return {"action": action, "target": target, "q": qc, "value": (target * qc).sum(-1)}


class FullWidthTeacher:
    """chatgpt/fullwidth_search.py's full-width search as a training critic (--exit-teacher fullwidth). Per searched
    decision: W determinized worlds (env.zig determinize: both sides' hidden durations resampled from public counts),
    in each EVERY legal own move x EVERY legal opponent reply, K fresh dice per pair; the opponent's replies weighted by
    the network's own (memoryless) policy for it there, q0 (expectimax: nothing fitted). Q(a) = mean over worlds of
    sum_b q0(b) M(a, b), with M the leaf values (the network's value at our next decision, or the result).
    Unbiased: the search's own policy is never played and nothing is chosen from these dice, so Q is an unbiased
    estimate of each move's value under the sampled worlds and opponent model (no fit / evaluation split needed).
    Returns the same keys as GumbelTeacher.search: target (the search's expectimax policy, for the log), q, value."""

    def __init__(self, worlds: int = 4, chance: int = 4, seed: int = 0, branch_batch: int = 1024, whole_teams: bool = False):
        import sys
        from pathlib import Path
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "chatgpt"))
        from fullwidth_search import FullWidthSearch, SearchConfig
        self._FW = FullWidthSearch
        self.cfg = SearchConfig(mode="expectimax", worlds=worlds, chance_samples=chance, validation_samples=0, tau=0.1,
                                branch_batch=branch_batch, position_batch=64, whole_teams=whole_teams)
        self.seed, self.fw, self.model = seed, None, None
        self.evals, self.searched, self.kl_sum = 0, 0, 0.0

    @torch.no_grad()
    def search(self, env, o: dict, rows: torch.Tensor, logits: torch.Tensor, value: torch.Tensor, h_lane: torch.Tensor,
               amp: bool, belief=None) -> dict:
        if self.fw is None:
            self.fw = self._FW(self.model, self.cfg, self.seed)
        self.fw.model = self.model
        ev0 = self.fw.stats["network_evals"]
        out = self.fw.search(env, o, rows, logits, h_lane[rows].float(), amp)
        self.evals += self.fw.stats["network_evals"] - ev0
        legal = o["legal"][rows].bool()
        q = out["q"].float().masked_fill(~legal, 0.0)
        self.searched += rows.numel()
        self.kl_sum += float(out["kl"].sum())
        return {"target": out["policy"].float(), "q": q, "value": out["value"].float(), "action": out["policy"].argmax(-1)}
