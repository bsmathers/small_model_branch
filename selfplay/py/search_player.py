"""A cheap search player for ExIt targets: a depth-1 search over the simultaneous move, a few dozen network evaluations
per decision, and a match runner to measure how much it adds over the network's own policy.

At a decision: the player's legal slots (<= 9) x the opponent's k most likely slots (its policy from the network, on the
opponent's view; k = 4) are each stepped once on a copy of the game (env.branch, a fresh random dice seed: never the game's
own dice) and valued by the network at the player's next decision (P(win) - P(loss); or the game's result; or, when the
next decision is the opponent's alone, e.g. its forced switch, minus the opponent's value of the same branch). That gives a
payoff table M [9, k]. The move distribution:
  nash   the equilibrium of the one-turn game M (regret matching+, both sides; the opponent over its k slots), no prior;
  prior  pi(a) exp(Q(a) / eta), Q(a) = sum_b y(b) M[a, b] with y the opponent's policy over its k slots (renormalized);
  rnash  the regularized equilibrium: x ~ pi exp(M y / eta) and y ~ y0 exp(-M^T x / eta), iterated to a fixed point (both
         sides kept near their own policies, as the magnet does; prior is its special case with a non-reacting opponent).
  gumbel Gumbel policy improvement (Danihelka et al. 2022, "Policy improvement by planning with Gumbel"; mctx's defaults):
         Gumbel-top-m own candidates, sequential halving over --sims simulations; each simulation samples the opponent's
         reply from its policy and a dice seed, both shared by every candidate of the same round (common random numbers);
         completed Q (unvisited: the mixed value), min-max rescaled, sigma(q) = (50 + max visits) 0.1 q; acts with the
         surviving candidate of the largest gumbel + logit + sigma; the training target would be softmax(logit + sigma).
--seeds S: each (own, opponent) pair valued under S dice seeds (their mean): S x the evaluations, less noise in M.
--skip P: no search where the network's own most likely move has probability >= P (its policy is used as it is).

Phase 1 (--det, gumbel mode): every simulation first determinizes the game from the player's view (env.zig determinize:
what it cannot know about the opponent replaced by a sample consistent with what it has seen, from the team pools; shared by
the round's candidates, as the dice are), samples the opponent's reply from the network on the opponent's view in that
copy with no memory (its true state would carry its true team), and values a next decision that is the opponent's alone
with no memory too. Nothing the player cannot know enters the search (env.zig detLeakCheck).
Phase 0 (without --det): branches the true game and uses the opponent's true view for its policy. Information the
player does not have, so this measures the ceiling of a depth-1, ~36-evaluation search; if even this does not beat the
plain network clearly, cheap depth-1 search is not worth pursuing (phase 1 replaces both with public-information versions).

    python selfplay/py/search_player.py /Users/macuser/model_weights/ema_8300.pt --games 400 --k 4 --mode nash
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import evaluate as evalmod  # noqa: E402
from model import Config, SelfPlayModel, trim_events  # noqa: E402


def load_weights_only(path: str, device) -> SelfPlayModel:
    """A {"cfg", "model"} checkpoint read with torch.load(weights_only=True): tensors and plain values only."""
    ck = torch.load(path, map_location="cpu", weights_only=True)
    m = SelfPlayModel(Config(**ck["cfg"]))
    m.load_state_dict(ck.get("ema") or ck["model"])
    return m.to(device).eval()


def regret_matching(M: torch.Tensor, own_ok: torch.Tensor, opp_ok: torch.Tensor, iters: int) -> torch.Tensor:
    """The row player's average strategy in the zero-sum games M [n, A, B] (row player maximizes), RM+ for both sides,
    restricted to own_ok [n, A] and opp_ok [n, B]."""
    n, A, B = M.shape
    ra = torch.zeros(n, A, device=M.device)
    rb = torch.zeros(n, B, device=M.device)
    avg = torch.zeros(n, A, device=M.device)

    def strat(r, ok):
        p = r.clamp_min(0) * ok
        s = p.sum(-1, keepdim=True)
        return torch.where(s > 0, p / s.clamp_min(1e-12), ok / ok.sum(-1, keepdim=True).clamp_min(1))

    for it in range(1, iters + 1):
        x, y = strat(ra, own_ok.float()), strat(rb, opp_ok.float())
        ua = torch.einsum("nab,nb->na", M, y)  # (row payoffs)
        ub = -torch.einsum("nab,na->nb", M, x)  # (column payoffs)
        ra = (ra + (ua - (x * ua).sum(-1, keepdim=True)) * own_ok).clamp_min(0)
        rb = (rb + (ub - (y * ub).sum(-1, keepdim=True)) * opp_ok).clamp_min(0)
        avg += it * x  # (linear averaging, as CFR+)
    return avg / avg.sum(-1, keepdim=True).clamp_min(1e-12)


class SearchPlayer:
    def __init__(self, model: SelfPlayModel, k: int = 4, mode: str = "nash", eta: float = 0.1, iters: int = 200, seed: int = 7,
                 seeds: int = 1, sims: int = 16, m: int = 4, skip: float = 1.01, det: bool = False, cscale: float = 0.1,
                 opp_temp: float = 1.0, opp_mix: float = 0.0, two_sided: bool = False, opp_nomem: bool = False,
                 opp_memory: bool = False, det_teams: bool = False, particles: int = 0):
        self.model, self.k, self.mode, self.eta, self.iters, self.seeds = model, k, mode, eta, iters, seeds
        self.sims, self.m, self.skip, self.det, self.cscale = sims, m, skip, det, cscale
        self.opp_temp, self.opp_mix, self.two_sided, self.opp_nomem = opp_temp, opp_mix, two_sided, opp_nomem
        self.opp_memory, self.det_teams, self.n_particles = opp_memory, det_teams, particles
        self.tgen = torch.Generator().manual_seed(seed + 1)
        self.kl_target = 0.0  # (gumbel: KL(target || policy), summed over searched decisions)
        self.d = model.cfg.d
        self.gen = torch.Generator().manual_seed(seed)
        self.evals = 0
        self.evals_model = 0  # (the opponent memory's per-turn evaluations, every row: reported apart)
        self.decisions = 0
        self.switch_mass = self.plain_switch_mass = self.agree = 0.0  # (the searched decisions' switch probability; argmax agreement)

    def attach(self, env, R: int, device) -> None:
        self.env, self.device = env, device
        self.shadow = torch.zeros(R, self.d, device=device)  # (every row's recurrent state under this model)
        self.h_after = torch.zeros(R, self.d, device=device)
        self.logits_all = torch.zeros(R, 9, device=device)
        # (--opp-memory: each row's memory as its opponent can model it: built turn by turn from the row's view in a
        # determinized copy (from the opponent's side) and the public log; before and after the current decision)
        self.opp_prev = torch.zeros(R, self.d, device=device)
        self.opp_shadow = torch.zeros(R, self.d, device=device)
        if self.det:
            env.set_team_det(self.det_teams)
        self.belief = None
        if self.n_particles > 0:
            from teacher import Particles
            self.belief = Particles(R, self.n_particles, self.d, device, seed=int(self.gen.initial_seed()) % 1000)

    def pre_step(self, o: dict, valid: torch.Tensor, amp: bool) -> None:
        """Every decision row this step through the network: its policy (the opponent's prior) and its state afterwards."""
        rows = torch.nonzero(valid).squeeze(-1)
        if rows.numel() == 0:
            return
        hp = torch.where(o["first"].bool()[rows, None], torch.zeros_like(self.shadow[rows]), self.shadow[rows])
        with torch.no_grad(), torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=amp):
            logits, _, h_new = self.model.step(o["ids"][rows], o["floats"][rows], o["events"][rows], o["n_events"][rows],
                                               o["legal"][rows], hp)
        self.logits_all[rows] = logits.float()
        self.h_after[rows] = h_new.float()
        self.shadow[rows] = h_new.float()
        if self.belief is not None:  # (every row whose opponent decides now: its particles' opponent policy and memory)
            ev0 = self.belief.evals
            self.belief.update(self.model, self.env, o, rows ^ 1, amp)
            self.evals_model += self.belief.evals - ev0
        if self.det and self.opp_memory:
            me_view = (1 - rows % 2).cpu()  # (the modeller: the row's opponent)
            zero = torch.zeros(rows.numel(), dtype=torch.long)
            dets = torch.randint(1, 2**62, (rows.numel(),), generator=self.gen)
            ob = self.env.branch(rows.cpu() // 2, me_view, zero, zero, zero, det_seeds=dets, det_for=me_view,
                                 observe=torch.ones(rows.numel(), dtype=torch.uint8))
            ob = {kk: v.to(self.device) for kk, v in ob.items()}
            ov = ob["valid"].bool()
            lgl = ob["legal"].clone()
            lgl[~ov, 0] = 1
            hm = torch.where(o["first"].bool()[rows, None], torch.zeros_like(self.opp_shadow[rows]), self.opp_shadow[rows])
            with torch.no_grad(), torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=amp):
                _, _, hn = self.model.step(ob["ids"], ob["floats"], o["events"][rows], o["n_events"][rows], lgl, hm)
            self.evals_model += int(rows.numel())
            self.opp_prev[rows] = hm.float()
            self.opp_shadow[rows] = torch.where(ov[:, None], hn.float(), hm.float())
        if self.opp_nomem:  # (ablation: the opponent model on the opponent's true view, without its memory)
            with torch.no_grad(), torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=amp):
                l0, _, _ = self.model.step(o["ids"][rows], o["floats"][rows], o["events"][rows], o["n_events"][rows],
                                           o["legal"][rows], torch.zeros_like(hp))
            self.logits_all[rows] = l0.float()

    def _values(self, rows: torch.Tensor, own: torch.Tensor, opp: torch.Tensor, players: torch.Tensor, amp: bool,
                seeds: torch.Tensor | None = None, dets: torch.Tensor | None = None):
        """Branch values from `players`' side ([n]; P(win) - P(loss) at its next decision, or the result), and validity.
        dets: determinization seeds (from the view of the rows' players)."""
        if seeds is None:
            seeds = torch.randint(1, 2**62, (rows.numel(),), generator=self.gen)
        if dets is None:
            out = self.env.branch(rows.cpu() // 2, players.cpu(), own.cpu(), opp.cpu(), seeds)
        else:
            out = self.env.branch(rows.cpu() // 2, players.cpu(), own.cpu(), opp.cpu(), seeds, det_seeds=dets, det_for=players.cpu())
        ob = {k: v.to(self.device) for k, v in out.items()}
        valid = ob["valid"].bool()
        ev, nev = trim_events(ob["events"], ob["n_events"])
        legal = ob["legal"].clone()
        legal[~valid, 0] = 1
        prow = rows.to(self.device) - (rows.to(self.device) % 2) + players.to(self.device)  # (the valued player's row)
        with torch.no_grad(), torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=amp):
            _, value, _ = self.model.step(ob["ids"], ob["floats"], ev, nev, legal, self.h_after[prow])
        p = torch.softmax(value.float(), -1)
        v = p[:, 0] - p[:, 1]
        ended = ob["ended"].bool()
        res = ob["outcome"].to(self.device).float()
        mine = torch.where(players.to(self.device) == 0, res, -res)
        self.evals += int(rows.numel())
        return torch.where(ended, mine, v), (ended | valid), seeds

    def _sim(self, rows, own, opp, amp, seeds, dets=None):
        """One simulation per job: the branch's value from the row's player's side (the opponent's value, negated, when the
        next decision is the opponent's alone; with two_sided, the mean of both where both have one)."""
        me = rows % 2
        val, ok, _ = self._values(rows, own, opp, me, amp, seeds, dets)
        if self.two_sided:
            vo, oko = self._values_with(rows, own, opp, 1 - me, seeds, amp, dets)
            both = ok & oko
            val = torch.where(both, 0.5 * (val - vo), torch.where(oko & ~ok, -vo, val))
            return torch.where(ok | oko, val, torch.zeros_like(val))
        miss = ~ok
        if bool(miss.any()):
            vo, oko = self._values_with(rows[miss], own[miss], opp[miss], 1 - me[miss], seeds[miss], amp,
                                        None if dets is None else dets[miss])
            val = val.clone()
            val[miss] = torch.where(oko, -vo, torch.zeros_like(vo))
        return val

    def _gumbel(self, o, srows, logits, value, amp):
        dev = self.device
        n = srows.numel()
        legal = o["legal"][srows].bool()
        lg = logits.masked_fill(~legal, float("-inf"))
        pi = torch.softmax(lg, -1)
        g = -torch.log(-torch.log(torch.rand(n, 9, generator=self.tgen).clamp(1e-20, 1 - 1e-7))).to(dev)
        score0 = (g + lg).masked_fill(~legal, float("-inf"))
        m = min(self.m, 9)
        cand = torch.argsort(score0, -1, descending=True)[:, :m]  # [n, m]
        n_legal = legal.sum(-1)
        rem = torch.arange(m, device=dev)[None, :] < n_legal.clamp_max(m)[:, None]  # [n, m] still in the race
        qsum = torch.zeros(n, 9, device=dev)
        visits = torch.zeros(n, 9, device=dev)
        # the opponent's reply distribution (phase 0: its true policy; no decision: a dummy slot)
        opp_rows = srows ^ 1
        opp_has = o["valid"][opp_rows].bool() & ~o["forced"][opp_rows].bool()
        y = torch.softmax(self.logits_all[opp_rows].masked_fill(o["legal"][opp_rows] == 0, float("-inf")), -1).nan_to_num(0.0)
        y = torch.where(opp_has[:, None], y, torch.nn.functional.one_hot(torch.zeros(n, dtype=torch.long, device=dev), 9).float())
        phases = max(1, int(torch.tensor(float(m)).log2().ceil()))
        v0 = value  # [n] the network's value of the current position

        def sigma():
            sum_n = visits.sum(-1)
            vis = visits > 0
            q = qsum / visits.clamp_min(1)
            pv = (pi * vis).sum(-1)
            mix = (v0 + sum_n / pv.clamp_min(1e-12) * (pi * q * vis).sum(-1)) / (1 + sum_n)
            mix = torch.where(pv > 0, mix, v0)
            qc = torch.where(vis, q, mix[:, None]).masked_fill(~legal, 0.0)
            lo = qc.masked_fill(~legal, float("inf")).min(-1, keepdim=True).values
            hi = qc.masked_fill(~legal, float("-inf")).max(-1, keepdim=True).values
            qh = ((qc - lo) / (hi - lo).clamp_min(1e-8)).masked_fill(~legal, 0.0)
            return (50 + visits.max(-1, keepdim=True).values) * self.cscale * qh

        for ph in range(phases):
            k_rem = rem.sum(-1)
            per = (self.sims // (phases * k_rem.clamp_min(1))).clamp_min(1)  # [n] simulations per candidate this round
            S = int(per.max())
            seeds = torch.randint(1, 2**62, (n, S), generator=self.gen)
            dets = None
            if self.det:  # (each simulation: its own determinization and the opponent's policy in it, no memory)
                dets = torch.randint(1, 2**62, (n, S), generator=self.gen)
                rr = srows.repeat_interleave(S)
                me = (rr % 2).cpu()
                zero = torch.zeros(rr.numel(), dtype=torch.long)
                ob = self.env.branch(rr.cpu() // 2, me, zero, zero, zero, det_seeds=dets.flatten(), det_for=me,
                                     observe=torch.ones(rr.numel(), dtype=torch.uint8))
                ob = {kk: v.to(dev) for kk, v in ob.items()}
                ov = ob["valid"].bool()
                orow = rr ^ 1
                ev, nev = trim_events(o["events"][orow], o["n_events"][orow])
                lgl = ob["legal"].clone()
                lgl[~ov, 0] = 1
                with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
                    hopp = self.opp_prev[orow] if self.opp_memory else torch.zeros(rr.numel(), self.d, device=dev)
                    lo, _, _ = self.model.step(ob["ids"], ob["floats"], ev, nev, lgl, hopp)
                self.evals += int(rr.numel())
                yo = torch.softmax((lo.float() / self.opp_temp).masked_fill(lgl == 0, float("-inf")), -1).nan_to_num(0.0)
                if self.opp_mix > 0:
                    uni = lgl.float() / lgl.float().sum(-1, keepdim=True).clamp_min(1)
                    yo = (1 - self.opp_mix) * yo + self.opp_mix * uni
                has = ov & ~ob["forced"].bool()
                yo = torch.where(has[:, None], yo, torch.nn.functional.one_hot(lgl.float().argmax(-1), 9).float())
                reply = torch.multinomial(yo.cpu(), 1).view(n, S)
            else:
                reply = torch.multinomial(y.cpu(), S, replacement=True)  # [n, S] (shared by the round's candidates)
            job = rem[:, :, None] & (torch.arange(S, device=dev)[None, None, :] < per[:, None, None])  # [n, m, S]
            jr, jc, js = torch.nonzero(job, as_tuple=True)
            own = cand[jr, jc]
            val = self._sim(srows[jr], own, reply[jr.cpu(), js.cpu()].to(dev), amp, seeds[jr.cpu(), js.cpu()],
                            None if dets is None else dets[jr.cpu(), js.cpu()])
            qsum.view(-1).index_add_(0, jr * 9 + own, val)
            visits.view(-1).index_add_(0, jr * 9 + own, torch.ones_like(val))
            if ph < phases - 1:  # (keep the better half by gumbel + logit + sigma)
                sc = (score0 + sigma()).gather(1, cand).masked_fill(~rem, float("-inf"))
                keep_n = (k_rem + 1) // 2
                ranks = torch.argsort(torch.argsort(sc, -1, descending=True), -1)
                rem = rem & (ranks < keep_n[:, None])
        sg = sigma()
        sc = (score0 + sg).gather(1, cand).masked_fill(~rem, float("-inf"))
        action = cand.gather(1, sc.argmax(-1, keepdim=True)).squeeze(1)
        target = torch.softmax(lg + sg, -1)
        self.kl_target += float((target * (torch.log(target.clamp_min(1e-12)) - torch.log(pi.clamp_min(1e-12)))).nan_to_num(0.0).sum())
        return action, target

    def __call__(self, o: dict, rows: torch.Tensor, h: torch.Tensor, amp: bool):
        dev = self.device
        with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
            logits, value, h_new = self.model.step(o["ids"][rows], o["floats"][rows], o["events"][rows], o["n_events"][rows],
                                                   o["legal"][rows], h)
        logits = logits.float()
        legal = o["legal"][rows].bool()
        pi_all = torch.softmax(logits.masked_fill(~legal, float("-inf")), -1)
        search = ~o["forced"][rows].bool() & (legal.sum(-1) > 1) & (pi_all.max(-1).values < self.skip)
        srows = rows[search]
        if srows.numel() == 0:
            return logits, h_new.float()
        if self.mode == "teacher":
            pv = torch.softmax(value.float(), -1)
            if not hasattr(self, "teacher"):
                from teacher import GumbelTeacher
                self.teacher = GumbelTeacher(self.model, sims=self.sims, m=self.m, cscale=self.cscale)
            ev0 = self.teacher.evals
            res = self.teacher.search(self.env, o, srows, logits[search], (pv[:, 0] - pv[:, 1])[search], self.h_after, amp,
                                      belief=self.belief)
            self.evals += self.teacher.evals - ev0
            action = res["action"]
            pi_plain = pi_all[search]
            self.switch_mass += float((action >= 4).float().sum())
            self.plain_switch_mass += float(pi_plain[:, 4:].sum())
            self.agree += float((action == pi_plain.argmax(-1)).float().sum())
            self.kl_target = self.teacher.kl_sum
            self.decisions += srows.numel()
            out = logits.clone()
            out[search] = torch.full_like(out[search], float("-inf")).scatter(1, action[:, None], 0.0)
            return out, h_new.float()
        if self.mode == "gumbel":
            pv = torch.softmax(value.float(), -1)
            action, target = self._gumbel(o, srows, logits[search], (pv[:, 0] - pv[:, 1])[search], amp)
            pi_plain = pi_all[search]
            self.switch_mass += float((action >= 4).float().sum())
            self.plain_switch_mass += float(pi_plain[:, 4:].sum())
            self.agree += float((action == pi_plain.argmax(-1)).float().sum())
            self.decisions += srows.numel()
            out = logits.clone()
            out[search] = torch.full_like(out[search], float("-inf")).scatter(1, action[:, None], 0.0)
            return out, h_new.float()
        n = srows.numel()
        own_ok = o["legal"][srows].bool()
        opp_rows = srows ^ 1
        opp_has = o["valid"][opp_rows].bool() & ~o["forced"][opp_rows].bool()
        opp_logits = self.logits_all[opp_rows].masked_fill(o["legal"][opp_rows] == 0, float("-inf"))
        k = min(self.k, 9)
        top = torch.topk(opp_logits, k, -1)
        opp_slots = top.indices  # [n, k]
        opp_ok = torch.isfinite(top.values) & opp_has[:, None]
        opp_ok[:, 0] |= ~opp_has  # (no opponent decision: one dummy column)
        y = torch.softmax(top.values.masked_fill(~opp_ok, float("-inf")), -1).nan_to_num(0.0)
        y = torch.where(opp_has[:, None], y, opp_ok.float())
        # the jobs: every (legal own slot, valid opponent column) pair of every searched row
        ai, bi = torch.meshgrid(torch.arange(9, device=dev), torch.arange(k, device=dev), indexing="ij")
        pair_ok = own_ok[:, :, None] & opp_ok[:, None, :]  # [n, 9, k]
        jr, ja, jb = torch.nonzero(pair_ok, as_tuple=True)
        if self.seeds > 1:  # (each pair under several dice seeds: averaged below by index_add)
            jr, ja, jb = jr.repeat_interleave(self.seeds), ja.repeat_interleave(self.seeds), jb.repeat_interleave(self.seeds)
        rows_j = srows[jr]
        own_j = ja
        opp_j = opp_slots[jr, jb]
        me = rows_j % 2
        val, ok, seeds = self._values(rows_j, own_j, opp_j, me, amp)
        # (no next decision of the player's own, e.g. the opponent's forced switch: the opponent's value of the same branch)
        miss = ~ok
        if bool(miss.any()):
            vo, oko = self._values_with(rows_j[miss], own_j[miss], opp_j[miss], 1 - me[miss], seeds[miss], amp)
            val = val.clone()
            val[miss] = torch.where(oko, -vo, torch.zeros_like(vo))
        flat = (jr * 9 + ja) * k + jb
        M = torch.zeros(n * 9 * k, device=dev).index_add_(0, flat, val)
        cnt = torch.zeros(n * 9 * k, device=dev).index_add_(0, flat, torch.ones_like(val))
        M = (M / cnt.clamp_min(1)).view(n, 9, k)
        pi = torch.softmax(logits[search].masked_fill(~own_ok, float("-inf")), -1)
        if self.mode == "nash":
            x = regret_matching(M, own_ok, opp_ok, self.iters)
        elif self.mode == "rnash":
            x, yy = pi.clone(), y.clone()
            for _ in range(self.iters):
                qx = torch.einsum("nab,nb->na", M, yy)
                qy = -torch.einsum("nab,na->nb", M, x)
                xn = pi * torch.exp((qx - qx.max(-1, keepdim=True).values) / self.eta) * own_ok
                yn = y * torch.exp((qy - qy.max(-1, keepdim=True).values) / self.eta) * opp_ok
                x = 0.5 * x + 0.5 * xn / xn.sum(-1, keepdim=True).clamp_min(1e-12)
                yy = 0.5 * yy + 0.5 * yn / yn.sum(-1, keepdim=True).clamp_min(1e-12)
        else:
            q = torch.einsum("nab,nb->na", M, y)
            x = pi * torch.exp((q - q.max(-1, keepdim=True).values) / self.eta) * own_ok
            x = x / x.sum(-1, keepdim=True).clamp_min(1e-12)
        pi_plain = torch.softmax(logits[search].masked_fill(~own_ok, float("-inf")), -1)
        self.switch_mass += float(x[:, 4:].sum())
        self.plain_switch_mass += float(pi_plain[:, 4:].sum())
        self.agree += float((x.argmax(-1) == pi_plain.argmax(-1)).float().sum())
        out = logits.clone()
        out[search] = torch.log(x.clamp_min(1e-12)).masked_fill(~own_ok, float("-inf"))
        self.decisions += n
        return out, h_new.float()

    def _values_with(self, rows, own, opp, players, seeds, amp, dets=None):
        """As _values, from another player's side and with given seeds (the same branch, seen by the opponent: its slot is
        the opponent's, and the player's slot is its opponent's). dets: determinized from the searcher's (rows') view; the
        opponent then valued with no memory."""
        if dets is None:
            out = self.env.branch(rows.cpu() // 2, players.cpu(), opp.cpu(), own.cpu(), seeds)
        else:
            out = self.env.branch(rows.cpu() // 2, players.cpu(), opp.cpu(), own.cpu(), seeds, det_seeds=dets,
                                  det_for=(rows % 2).cpu())
        ob = {k: v.to(self.device) for k, v in out.items()}
        valid = ob["valid"].bool()
        ev, nev = trim_events(ob["events"], ob["n_events"])
        legal = ob["legal"].clone()
        legal[~valid, 0] = 1
        prow = rows.to(self.device) - (rows.to(self.device) % 2) + players.to(self.device)
        if dets is None:
            hstate = self.h_after[prow]
        else:
            hstate = self.opp_shadow[prow] if self.opp_memory else torch.zeros_like(self.h_after[prow])
        with torch.no_grad(), torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=amp):
            _, value, _ = self.model.step(ob["ids"], ob["floats"], ev, nev, legal, hstate)
        p = torch.softmax(value.float(), -1)
        v = p[:, 0] - p[:, 1]
        ended = ob["ended"].bool()
        res = ob["outcome"].to(self.device).float()
        theirs = torch.where(players.to(self.device) == 0, res, -res)
        self.evals += int(rows.numel())
        return torch.where(ended, theirs, v), ended | valid


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", help="a {cfg, model} checkpoint (read with weights_only=True)")
    ap.add_argument("--games", type=int, default=400)
    ap.add_argument("--k", type=int, default=4, help="the opponent's most likely slots searched")
    ap.add_argument("--mode", choices=("nash", "prior", "rnash", "gumbel", "teacher"), default="prior")
    ap.add_argument("--sims", type=int, default=16, help="gumbel: simulations per decision")
    ap.add_argument("--m", type=int, default=4, help="gumbel: own candidates (Gumbel-top-m)")
    ap.add_argument("--cscale", type=float, default=0.1, help="gumbel: sigma's value scale (mctx's 0.1): how far Q moves the prior")
    ap.add_argument("--opp-temp", type=float, default=1.0, help="the opponent model's temperature (> 1: less sure of its reply)")
    ap.add_argument("--opp-mix", type=float, default=0.0, help="the opponent model mixed with uniform over its legal slots")
    ap.add_argument("--two-sided", action="store_true", help="each simulation's value: the player's and minus the opponent's, averaged")
    ap.add_argument("--opp-nomem", action="store_true", help="ablation (phase 0): the opponent model without its memory")
    ap.add_argument("--opp-memory", action="store_true", help="phase 1: the opponent model with a memory built from determinized views")
    ap.add_argument("--det-teams", action="store_true", help="phase 1: determinize whole pool teams first")
    ap.add_argument("--particles", type=int, default=0,
                    help="teacher mode: K persistent belief samples per player and game, each with the opponent's memory")
    ap.add_argument("--det", action="store_true", help="phase 1: determinized simulations (gumbel mode; no hidden information)")
    ap.add_argument("--skip", type=float, default=1.01, help="no search where the network's top move has probability >= this")
    ap.add_argument("--seeds", type=int, default=1, help="dice seeds per (own, opponent) pair")
    ap.add_argument("--eta", type=float, default=0.1, help="prior mode: pi exp(Q / eta)")
    ap.add_argument("--iters", type=int, default=200, help="nash mode: regret-matching iterations")
    ap.add_argument("--temperature", type=float, default=1.0, help="the plain network opponent's (the searcher samples its x)")
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--tables", default=str(REPO / "selfplay" / "data" / "tables"))
    ap.add_argument("--teams-a", default=str(REPO / "duel" / "teamset"))
    ap.add_argument("--teams-b", default=str(REPO / "selfplay" / "data" / "teams" / "hl_05_26" / "gen1ou"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    device = torch.device(args.device)
    model = load_weights_only(args.checkpoint, device)
    searcher = SearchPlayer(model, k=args.k, mode=args.mode, eta=args.eta, iters=args.iters if args.mode == "nash" else 50,
                            seeds=args.seeds, sims=args.sims, m=args.m, skip=args.skip, det=args.det, cscale=args.cscale,
                            opp_temp=args.opp_temp, opp_mix=args.opp_mix, two_sided=args.two_sided, opp_nomem=args.opp_nomem,
                            opp_memory=args.opp_memory, det_teams=args.det_teams, particles=args.particles)
    searcher.temperature = 1.0  # (sample the search's distribution as it is)
    plain = evalmod.SelfPlayPlayer(model)
    plain.temperature = args.temperature
    t0 = time.time()
    r = evalmod.play(searcher, plain, games=args.games, tables=args.tables, teams=(args.teams_a, args.teams_b), threads=args.threads,
                     seed=args.seed, device=device)
    per = (searcher.evals + searcher.evals_model) / max(searcher.decisions, 1)
    desc = (f"gumbel, sims={args.sims}, m={args.m}, cscale={args.cscale}, opp_temp={args.opp_temp}, opp_mix={args.opp_mix}"
            f"{', two-sided' if args.two_sided else ''}{', opponent without memory' if args.opp_nomem else ''}"
            f"{', opponent memory' if args.opp_memory else ''}{', whole teams' if args.det_teams else ''}"
            f"{', determinized' if args.det else ''}" if args.mode == "gumbel" else f"teacher (training's search), sims={args.sims}, m={args.m}" + (f", {args.particles} particles" if args.particles else "")
            if args.mode == "teacher" else f"{args.mode}, k={args.k}, eta={args.eta}, seeds={args.seeds}") + \
        (f", skip={args.skip}" if args.skip <= 1 else "")
    print(f"search ({desc}) vs the plain network: {100 * r['score']:.1f}% +- {100 * r['se']:.1f} over {r['games']} "
          f"games ({r['wins']}-{r['losses']}-{r['ties']}); {per:.1f} evaluations per searched decision; {time.time() - t0:.0f} s")
    dn = max(searcher.decisions, 1)
    print(f"  searched decisions: switch probability {searcher.switch_mass / dn:.1%} (the network's own: "
          f"{searcher.plain_switch_mass / dn:.1%}); the search's most likely move = the network's in {searcher.agree / dn:.1%}"
          + (f"; KL(target || policy) {searcher.kl_target / dn:.3f}" if args.mode in ("gumbel", "teacher") else ""))


if __name__ == "__main__":
    main()
