"""Hybrid Muon + AdamW optimizer for SelfPlayModel (distillation & RL).

Muon (Momentum + 5-step Newton-Schulz orthogonalization with Moonlight RMS-match scaling) is applied ONLY to 2D hidden
weight matrices (transformer attention/FFN, log encoder blocks/MLP, board/state input projections, memory gate, and
hidden layers of multi-layer heads). QKV weights ([3d, d]) are orthogonalized per-projection (Q, K, V separately).

AdamW is kept on all embeddings, 1D parameters (LayerNorms, biases, learned tokens), and final output heads (policy
pointer projections, final value linear layer, belief/KataGo/aux output heads) to preserve logit calibration and PPO
trust-region stability.

With Moonlight RMS scaling (`0.2 * sqrt(max(m, n))`), Muon's per-step RMS weight delta matches AdamW at the same LR,
so cosine schedules and adaptive `lr_mult` scale both optimizers together via each group's `lr_ratio`.
"""
from __future__ import annotations

import math

import torch
from torch.optim import Optimizer


def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """5-step quintic Newton-Schulz iteration approximating the polar factor U V^T of a 2D matrix G."""
    assert G.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    # bf16 on CUDA is fast and accurate; float32 on CPU avoids slow emulated bf16 matmuls.
    X = G.bfloat16() if G.is_cuda else G.float()
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(G.dtype)


def _is_muon_param(name: str, p: torch.Tensor) -> bool:
    """Selects 2D hidden weight matrices suitable for Muon orthogonalization."""
    if not p.requires_grad or p.ndim != 2:
        return False
    # Exclude embeddings & learned token/position tables
    if any(tok in name for tok in ("species.", "moves.", "status.", "log.tables.", ".act.")) or name in ("role", "log.pos") or name.endswith((".role", ".pos")):
        return False
    # Exclude final output projections (keep AdamW for calibrated logits / pointer / aux heads)
    if name in ("query.weight", "switch_key.weight", "move_key.2.weight"):
        return False
    if name.startswith(("belief_", "oppact.", "katago_", "move_head.", "switch_head.", "pair_bias.")):
        return False
    # Final linear layer of value_head / cumulant / critic
    if name.startswith("value_head.") and name.endswith(".weight"):
        # e.g. value_head.{1,3,5}.weight are hidden, last Linear (3 x width) is final output
        if p.shape[0] <= 16:
            return False
    if name.startswith("cumulant.") and p.shape[0] <= 16:
        return False
    if name.startswith("critic.head.") and p.shape[0] <= 16:
        return False
    # Guard against very small/degenerate 2D shapes
    if min(p.shape) < 8:
        return False
    return True


def _is_qkv_weight(name: str, p: torch.Tensor) -> bool:
    return name.endswith(".qkv.weight") and p.ndim == 2 and p.shape[0] == 3 * p.shape[1]


def split_muon_param_groups(
    model: torch.nn.Module,
    lr: float,
    weight_decay: float = 1e-4,
    muon_lr_ratio: float = 1.5,
    muon_momentum: float = 0.95,
    muon_ns_steps: int = 5,
    betas: tuple[float, float] = (0.9, 0.999),
    eps: float = 1e-8,
) -> list[dict]:
    """Build parameter groups for MuonAdamW from a SelfPlayModel."""
    muon_std, muon_qkv, adam_decay, adam_nodecay = [], [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if _is_muon_param(name, p):
            if _is_qkv_weight(name, p):
                muon_qkv.append(p)
            else:
                muon_std.append(p)
        elif p.ndim >= 2 and not (any(tok in name for tok in ("species.", "moves.", "status.", "log.tables.", ".act.")) or name in ("role", "log.pos") or name.endswith((".role", ".pos"))):
            adam_decay.append(p)
        else:
            adam_nodecay.append(p)

    groups = []
    if muon_std:
        groups.append({
            "params": muon_std, "use_muon": True, "split_qkv": False,
            "lr": lr * muon_lr_ratio, "lr_ratio": muon_lr_ratio,
            "momentum": muon_momentum, "ns_steps": muon_ns_steps,
            "weight_decay": weight_decay,
        })
    if muon_qkv:
        groups.append({
            "params": muon_qkv, "use_muon": True, "split_qkv": True,
            "lr": lr * muon_lr_ratio, "lr_ratio": muon_lr_ratio,
            "momentum": muon_momentum, "ns_steps": muon_ns_steps,
            "weight_decay": weight_decay,
        })
    if adam_decay:
        groups.append({
            "params": adam_decay, "use_muon": False,
            "lr": lr, "lr_ratio": 1.0,
            "betas": betas, "eps": eps, "weight_decay": weight_decay,
        })
    if adam_nodecay:
        groups.append({
            "params": adam_nodecay, "use_muon": False,
            "lr": lr, "lr_ratio": 1.0,
            "betas": betas, "eps": eps, "weight_decay": 0.0,
        })
    return groups


class MuonAdamW(Optimizer):
    """Single-optimizer wrapper running Muon (with Moonlight RMS scaling) on hidden 2D matrices and AdamW on the rest."""

    def __init__(self, params):
        defaults = dict(
            use_muon=False, split_qkv=False, lr=3e-4, lr_ratio=1.0,
            momentum=0.95, ns_steps=5, nesterov=True,
            betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            wd = group["weight_decay"]
            if group["use_muon"]:
                beta = group["momentum"]
                ns_steps = group["ns_steps"]
                nesterov = group.get("nesterov", True)
                split_qkv = group.get("split_qkv", False)
                for p in group["params"]:
                    g = p.grad
                    if g is None:
                        continue
                    state = self.state[p]
                    buf = state.get("momentum_buffer")
                    if buf is None:
                        buf = state["momentum_buffer"] = torch.zeros_like(g)
                    buf.mul_(beta).add_(g)
                    u = g.add(buf, alpha=beta) if nesterov else buf
                    if split_qkv and u.ndim == 2 and u.shape[0] % 3 == 0:
                        chunks = u.chunk(3, dim=0)
                        orth_chunks = [zeropower_via_newtonschulz5(c, steps=ns_steps) for c in chunks]
                        orth = torch.cat(orth_chunks, dim=0)
                        m, n = chunks[0].shape
                    else:
                        orth = zeropower_via_newtonschulz5(u, steps=ns_steps)
                        m, n = u.shape
                    # Moonlight RMS-match scale: matches AdamW's ~0.2 * lr RMS step size
                    scale = 0.2 * math.sqrt(max(m, n))
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(orth, alpha=-lr * scale)
            else:
                beta1, beta2 = group["betas"]
                eps = group["eps"]
                for p in group["params"]:
                    g = p.grad
                    if g is None:
                        continue
                    state = self.state[p]
                    if len(state) == 0:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p)
                        state["exp_avg_sq"] = torch.zeros_like(p)
                    exp_avg, exp_avg_sq = state["exp_avg"], state["exp_avg_sq"]
                    state["step"] += 1
                    t = state["step"]
                    exp_avg.mul_(beta1).add_(g, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(g, g, value=1.0 - beta2)
                    bc1 = 1.0 - beta1 ** t
                    bc2 = 1.0 - beta2 ** t
                    denom = (exp_avg_sq.sqrt() / math.sqrt(bc2)).add_(eps)
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.addcdiv_(exp_avg, denom, value=-lr / bc1)
        return loss


def set_optimizer_lr(opt: Optimizer, lr: float) -> None:
    """Update every param group's LR respecting `lr_ratio` (for MuonAdamW) or plain lr (for AdamW)."""
    for g in opt.param_groups:
        g["lr"] = lr * g.get("lr_ratio", 1.0)
