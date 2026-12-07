"""AIVAT-style luck correction in training, unbiased by construction.

Per decision whose player decides again at the very next step (same game, same buffer):
  x     the chance events of its turn (luck_diagnostics.event_counts: crits, misses, full paralysis / sleep / freeze /
        flinch / partial trapping, status inflicted, cures; on each side) [10], read from the next decision's events;
  xbar  the same counts averaged over K re-runs of the turn by the engine with both players' actual choices and fresh
        dice (Collector._luck_branches; only re-runs where the player decides again at the very next step, as for the
        real turn): given the state and both choices, the same expectation as x, and independent of it;
  ctx   what was fixed before the dice: both players' value-token outputs (the opponent's: a training-time input only,
        never the policy's) and both chosen moves (or a switch);
  g     coefficients [10] from ctx (an MLP), fitted so that g . (x - xbar) predicts the one-step TD error;
  luck  g(ctx) . (x - xbar): exactly zero-mean given the state and both choices, whatever g is (g only decides how much
        variance is removed), so the policy gradient stays unbiased. Subtracted from the decision's one-step error before
        the GAE sum (train_selfplay.targets(luck=...)); the value targets are unchanged.

A learned expectation mu (luck_correction_probe.py) is not used: on synthetic data its small errors, amplified by g,
gave a bias between moves of 0.01-0.02 (up to 4 s.e.), the size of real moves' advantages.

Online and out of sample: each iteration's correction uses g fitted on earlier iterations only, then g takes about one
pass over this iteration's data (warm-started; more passes overfit). Applied only when, on the current iteration (unseen
by g), it lowers the one-step errors' variance. Logged: that ratio, and the correction's largest per-move mean in
standard errors (a check: it should stay small).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from luck_diagnostics import EVENTS, event_counts
from model import board_quantities

SWITCH = 0  # (the move embedding's index for "a switch / no move": move ids start at 1)
N_OUT = 2 * len(EVENTS)
HP_OUT = 4  # (v4 --luck-hp: own HP lost, opp HP lost, own faints, opp faints)
N_OUT_HP = N_OUT + HP_OUT
__all__ = ["N_OUT", "HP_OUT", "N_OUT_HP", "event_counts", "hp_state", "Expect", "LuckCorrector", "decisions", "value_features"]


def hp_state(ids: torch.Tensor, floats: torch.Tensor) -> torch.Tensor:
    """[..., 4] public [own_hp, opp_hp, own_alive, opp_alive] (quantized through fp16 to match buffer storage)."""
    q = board_quantities(ids, floats.half().float())
    return q[..., [0, 3, 1, 4]]


class Expect(nn.Module):
    """An MLP on both players' value-token outputs and both chosen moves (as luck_correction_probe.Expect)."""

    def __init__(self, d: int, n_moves: int, n_out: int = N_OUT):
        super().__init__()
        self.n_moves = n_moves
        self.emb = nn.Embedding(n_moves + 1, 32)
        self.net = nn.Sequential(nn.LayerNorm(2 * d + 64 + 1), nn.Linear(2 * d + 64 + 1, 512), nn.GELU(),
                                 nn.Linear(512, 512), nn.GELU(), nn.Linear(512, n_out))

    def forward(self, c: dict) -> torch.Tensor:
        x = torch.cat([c["f_own"].float(), c["f_opp"].float(), c["opp_valid"].float()[:, None],
                       self.emb(c["m_own"].clamp(0, self.n_moves)), self.emb(c["m_opp"].clamp(0, self.n_moves))], -1)
        return self.net(x)


@torch.no_grad()
def value_features(model, b: dict, amp: bool, rows_per_pass: int = 8192) -> torch.Tensor:
    """[T, R, d] fp16: every valid decision's value-token output, from its recorded state (no recurrence needed); in
    passes of rows_per_pass (the acting batch's size: no more memory than acting needs)."""
    T, R = b["valid"].shape
    dev = b["valid"].device
    feat = torch.zeros(T, R, model.cfg.d, dtype=torch.float16, device=dev)
    for t in range(T):
        idx = torch.nonzero(b["valid"][t]).squeeze(1)
        for j in range(0, idx.numel(), rows_per_pass):
            m = idx[j:j + rows_per_pass]
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp):
                o = model.step(b["ids"][t][m], b["floats"][t][m].float(), b["events"][t][m], b["n_events"][t][m],
                               b["legal"][t][m], b["h"][t][m].float(), features=True)
            feat[t, m] = o[3][:, -1].half()
    return feat


def decisions(b: dict, feat: torch.Tensor, event_cap: int, include_hp: bool = False) -> dict:
    """The decisions the correction applies to: the player decides again at the very next step of the same game (not
    truncated: at most event_cap events), and at least one re-run did too. Their indices, ctx, x and xbar."""
    valid = b["valid"]
    nxt_ok = torch.zeros_like(valid)
    no_trunc = ~b["ev_trunc"][1:].bool() if "ev_trunc" in b else (b["n_events"][1:].long() <= event_cap)
    nxt_ok[:-1] = valid[1:] & ~b["first"][1:].bool() & no_trunc
    sel = valid & nxt_ok & (b["luck_nb"] > 0)
    t_i, r_i = torch.nonzero(sel, as_tuple=True)
    o_i = r_i ^ 1
    ids = b["ids"].long()

    def move_of(t, r):
        slot = b["action"][t, r].long()
        mv = ids[t, r, 12 + slot.clamp(0, 3)]  # (the active's moves, in slot order)
        return torch.where(valid[t, r] & (slot < 4), mv, torch.full_like(mv, SWITCH))

    ov = valid[t_i, o_i]
    x = event_counts(b["events"][t_i + 1, r_i], b["n_events"][t_i + 1, r_i])
    if include_hp:
        q0 = hp_state(b["ids"][t_i, r_i], b["floats"][t_i, r_i])
        q1 = hp_state(b["ids"][t_i + 1, r_i], b["floats"][t_i + 1, r_i])
        x = torch.cat([x, q0 - q1], dim=-1)
    return {"t": t_i, "r": r_i,
            "ctx": {"f_own": feat[t_i, r_i], "f_opp": feat[t_i, o_i] * ov[:, None], "opp_valid": ov,
                    "m_own": move_of(t_i, r_i), "m_opp": move_of(t_i, o_i)},
            "x": x,
            "xbar": b["luck_xbar"][t_i, r_i].float()}


class LuckCorrector:
    def __init__(self, d: int, n_moves: int, device, epochs: float = 1.0, batch: int = 1024, lr: float = 3e-4, warmup: int = 10,
                 seed: int = 0, n_out: int = N_OUT):
        self.n_out = n_out
        self.g = Expect(d, n_moves, n_out=n_out).to(device)
        self.opt = torch.optim.Adam(self.g.parameters(), lr=lr)
        # (epochs: passes over each iteration's data; ~1: every decision is seen once, fresh, so g cannot overfit its noise)
        self.epochs, self.batch, self.warmup = epochs, batch, warmup
        self.fitted = 0  # (iterations of data fitted on so far)
        self.gen = torch.Generator(device=device).manual_seed(seed * 17 + 3)

    def state_dict(self) -> dict:
        return {"g": self.g.state_dict(), "opt": self.opt.state_dict(), "fitted": self.fitted}

    def load_state_dict(self, s: dict) -> None:
        self.g.load_state_dict(s["g"])
        self.opt.load_state_dict(s["opt"])
        self.fitted = int(s["fitted"])

    @torch.no_grad()
    def _coef(self, ctx: dict, n: int) -> torch.Tensor:
        self.g.eval()
        out = torch.cat([self.g({k: v[j:j + 65536] for k, v in ctx.items()}) for j in range(0, n, 65536)]) if n else \
            torch.zeros(0, self.n_out, device=ctx["f_own"].device)
        self.g.train()
        return out

    def correct(self, delta: torch.Tensor, D: dict) -> tuple[torch.Tensor | None, dict]:
        """The luck [T, R] for this iteration from g fitted so far (None: not applied), and statistics on this (unseen)
        iteration: the one-step errors' variance before and after, the correction's per-move means."""
        n = int(D["t"].numel())
        stats = {"n": n, "fitted": self.fitted}
        if self.fitted < self.warmup or n < 100:
            return None, stats
        c = (self._coef(D["ctx"], n) * (D["x"] - D["xbar"])).sum(-1)
        d = delta[D["t"], D["r"]].float()
        v0, v1 = float(d.var()), float((d - c).var())
        stats.update(var_before=v0, var_after=v1, ratio=v1 / max(v0, 1e-12), mean=float(c.mean()))
        # (the check: the correction's mean for each own move (or a switch) with >= 500 decisions, minus the overall mean,
        # in standard errors; zero in expectation by construction)
        m = D["ctx"]["m_own"]
        uniq, inv, cnt = torch.unique(m, return_inverse=True, return_counts=True)
        s1 = torch.zeros(len(uniq), device=c.device).index_add_(0, inv, c)
        s2 = torch.zeros(len(uniq), device=c.device).index_add_(0, inv, c * c)
        ok = cnt >= 500
        if bool(ok.any()):
            mean_m = s1[ok] / cnt[ok]
            sd_m = (s2[ok] / cnt[ok] - mean_m ** 2).clamp_min(1e-12).sqrt()
            z = (mean_m - c.mean()).abs() / (sd_m / cnt[ok].sqrt())
            stats.update(bias_z=float(z.max()), bias_moves=int(ok.sum()), bias_max=float((mean_m - c.mean()).abs().max()))
        if not v1 < v0:  # (the correction does not help on unseen data: not applied)
            return None, stats
        luck = torch.zeros_like(delta, dtype=torch.float32)
        luck[D["t"], D["r"]] = c
        return luck, stats

    def fit(self, delta: torch.Tensor, D: dict) -> None:
        """About one pass of g over this iteration's data (warm-started): g . (x - xbar) toward the one-step errors."""
        n = int(D["t"].numel())
        if n < 100:
            return
        dev = D["x"].device
        d = delta[D["t"], D["r"]].float()
        res = D["x"] - D["xbar"]
        for _ in range(max(1, round(self.epochs * n / self.batch))):
            i = torch.randint(0, n, (min(self.batch, n),), device=dev, generator=self.gen)
            loss = ((d[i] - (self.g({k: v[i] for k, v in D["ctx"].items()}) * res[i]).sum(-1)) ** 2).mean()
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            self.opt.step()
        self.fitted += 1
