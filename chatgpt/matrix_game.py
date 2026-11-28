"""Batched finite zero-sum games, including hidden-world conditional opponents.

max_x min_{y_w} sum_w p(w) x'M_w y_w - tau_x KL(x||p0)
                                      + tau_y sum_w p(w) KL(y_w||q0_w).

One x is shared across worlds. Opponent slot identities need not match across worlds.
RM+ is regret matching on linearized concave regularized utilities (linear averaging).
For tau=0 this is normal-form RM+, the single-information-set analogue of CFR+.
Mirror-prox with a KL proximal term is the default for positive regularization.
Both return an explicit best-response gap; neither claims convergence on iteration count alone.
"""
from __future__ import annotations

import math
import torch


def normalize(p, legal, floor=1e-8):
    legal = legal.bool()
    if bool((legal.sum(-1) == 0).any()):
        raise ValueError("Each strategy needs at least one legal action")
    z = p.clamp_min(floor).masked_fill(~legal, 0)
    return z / z.sum(-1, keepdim=True)


def softmax(logits, legal):
    return torch.softmax(logits.masked_fill(~legal.bool(), -torch.inf), -1)


def kl(p, prior):
    return torch.where(p > 0, p * (p.clamp_min(1e-30).log() - prior.clamp_min(1e-30).log()), 0).sum(-1)


def utilities(M, x, y, weights):
    ux = ((M @ y.unsqueeze(-1)).squeeze(-1) * weights[..., None]).sum(1)
    uy = -(M.transpose(-1, -2) @ x[:, None, :, None]).squeeze(-1)
    return ux, uy


def best_response(u, prior, legal, tau):
    if tau > 0:
        z = (prior.clamp_min(1e-30).log() + u/tau).masked_fill(~legal, -torch.inf)
        return softmax(z, legal), tau * torch.logsumexp(z, -1)
    maximum = u.masked_fill(~legal, -torch.inf).max(-1, keepdim=True).values
    tied = legal & (u == maximum)
    return tied.float()/tied.sum(-1, keepdim=True), maximum.squeeze(-1)


def gap(M, x, y, p0, q0, own_legal, opp_legal, weights, tau_x, tau_y):
    ux, uy = utilities(M, x, y, weights)
    _, vx = best_response(ux, p0, own_legal, tau_x)
    _, vy = best_response(uy, q0, opp_legal, tau_y)
    gx = vx - ((x*ux).sum(-1) - tau_x*kl(x, p0))
    gy = ((vy - ((y*uy).sum(-1) - tau_y*kl(y, q0))) * weights).sum(-1)
    return (gx + gy).clamp_min(0)


def assess_independent(samples, x, p0, y, q0):
    """Fresh dice, fixed worlds/strategies. samples [N,W,K,A,B].

    The paired gain SE preserves covariance between action cells sharing RNG.
    It is conditional on these worlds, not a belief-error or critic-error bound.
    Never use this same sample to select/gate x and then call its gain unbiased.
    """
    W, K = samples.shape[1:3]
    M = samples.mean(2)
    gain_samples = torch.einsum("na,nwkab,nwb->nwk", x-p0, samples, q0)
    se = (gain_samples.var(2, unbiased=True).sum(1)/(K*W*W)).sqrt() if K > 1 else torch.full_like(x[:, 0], float("nan"))
    q = (M @ y.unsqueeze(-1)).squeeze(-1).mean(1)
    return dict(q=q, gain=gain_samples.mean((1, 2)), gain_se=se, value=(x*q).sum(-1))


@torch.no_grad()
def solve(M, p0, q0, own_legal, opp_legal, *, weights=None, mode="nash", solver="mirror",
          tau=0.1, tau_opp=None, iterations=512, tolerance=1e-4, step=None):
    """M [N,W,A,B], p0 [N,A], q0 [N,W,B]. W=1 gives a plain <=9×9 game.

    expectimax: maximize expected value against fixed q0, with own KL penalty.
    nash: both players optimize the regularized zero-sum objective.
    Unregularized Nash is selected with tau=tau_opp=0; RM+ is recommended then.
    """
    if M.ndim != 4 or iterations < 1 or tau < 0 or (tau_opp is not None and tau_opp < 0):
        raise ValueError("Expected a 4D payoff tensor, nonnegative temperatures and positive iterations")
    if not all(math.isfinite(v) for v in (tau, tau if tau_opp is None else tau_opp, tolerance)) or tolerance < 0:
        raise ValueError("Temperatures and tolerance must be finite and nonnegative")
    if mode not in ("expectimax", "nash") or solver not in ("mirror", "rmplus"):
        raise ValueError("Unknown mode/solver")
    if not bool(torch.isfinite(M).all()) or not bool(torch.isfinite(p0).all()) or not bool(torch.isfinite(q0).all()):
        raise ValueError("Nonfinite payoff or prior")
    M = M.float()
    own_legal, opp_legal = own_legal.bool(), opp_legal.bool()
    p0, q0 = normalize(p0.float(), own_legal), normalize(q0.float(), opp_legal)
    n, w, a, b = M.shape
    if p0.shape != (n, a) or q0.shape != (n, w, b):
        raise ValueError("Payoff and prior shapes disagree")
    weights = torch.full((n, w), 1/w, device=M.device) if weights is None else weights.float()
    if weights.shape != (n, w) or not bool(torch.isfinite(weights).all()) or bool((weights < 0).any()) or bool((weights.sum(-1) <= 0).any()):
        raise ValueError("Invalid world weights")
    weights = weights/weights.sum(-1, keepdim=True)
    tau_y = tau if tau_opp is None else tau_opp
    x, y = p0.clone(), q0.clone()
    done = 0
    if mode == "expectimax":
        ux, _ = utilities(M, x, y, weights)
        x, _ = best_response(ux, p0, own_legal, tau)
        residual = torch.zeros(n, device=M.device)
    else:
        if solver == "mirror":
            eta = step if step is not None else 0.5/(float(M.abs().max()) + max(tau, tau_y) + 1e-6)
            if not math.isfinite(eta) or eta <= 0:
                raise ValueError("step must be positive")
            def prox(base, u, prior, legal, temp):
                z = (base.clamp_min(1e-30).log() + eta*u + eta*temp*prior.clamp_min(1e-30).log())/(1+eta*temp)
                return softmax(z, legal)
        else:
            rx, ry = torch.zeros_like(x), torch.zeros_like(y)
            sx, sy = torch.zeros_like(x), torch.zeros_like(y)
            mass = 0.0
            def strategy(r, prior, legal):
                r = r.masked_fill(~legal, 0)
                s = r.sum(-1, keepdim=True)
                out = torch.where(s > 0, r/s.clamp_min(1e-30), prior)
                # Full support keeps log-gradients finite for KL. This is a tiny simplex perturbation.
                return normalize(out, legal, 1e-8)
        for it in range(1, iterations+1):
            ux, uy = utilities(M, x, y, weights)
            if solver == "mirror":
                xp, yp = prox(x, ux, p0, own_legal, tau), prox(y, uy, q0, opp_legal, tau_y)
                vx, vy = utilities(M, xp, yp, weights)
                x, y = prox(x, vx, p0, own_legal, tau), prox(y, vy, q0, opp_legal, tau_y)
                candidate_x, candidate_y = x, y
            else:
                gx = ux - tau*(x.clamp_min(1e-30).log() - p0.clamp_min(1e-30).log())
                gy = uy - tau_y*(y.clamp_min(1e-30).log() - q0.clamp_min(1e-30).log())
                rx = (rx + gx - (x*gx).sum(-1, keepdim=True)).clamp_min(0).masked_fill(~own_legal, 0)
                ry = (ry + gy - (y*gy).sum(-1, keepdim=True)).clamp_min(0).masked_fill(~opp_legal, 0)
                sx += it*x
                sy += it*y
                mass += it
                candidate_x, candidate_y = sx/mass, sy/mass
                x, y = strategy(rx, p0, own_legal), strategy(ry, q0, opp_legal)
            done = it
            if it % 32 == 0 or it == iterations:
                residual = gap(M, candidate_x, candidate_y, p0, q0, own_legal, opp_legal, weights, tau, tau_y)
                if bool((residual <= tolerance).all()):
                    break
        x, y = candidate_x, candidate_y
        residual = gap(M, x, y, p0, q0, own_legal, opp_legal, weights, tau, tau_y)
    q, _ = utilities(M, x, y, weights)
    fixed_q, _ = utilities(M, x, q0, weights)
    value = (x*q).sum(-1)
    return dict(policy=x, opponent=y, q=q, value=value, gap=residual, iterations=done,
                fixed_opponent_gain=((x-p0)*fixed_q).sum(-1),
                objective=value-tau*kl(x, p0)+tau_y*(weights*kl(y, q0)).sum(-1))
