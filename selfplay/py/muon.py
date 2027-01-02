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


def _zeropower_ns5_batched(U: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Batched 5-step quintic Newton-Schulz over [K, M, N] matching zeropower_via_newtonschulz5."""
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = U.bfloat16() if U.is_cuda else U.float()
    transposed = X.size(1) > X.size(2)
    if transposed:
        X = X.transpose(1, 2)
    X = X / (X.flatten(1).norm(dim=1)[:, None, None] + 1e-7)
    for _ in range(steps):
        A = torch.bmm(X, X.transpose(1, 2))
        B = b * A + c * torch.bmm(A, A)
        X = a * X + torch.bmm(B, X)
    if transposed:
        X = X.transpose(1, 2)
    return X.to(U.dtype)


def _is_muon_param(name: str, p: torch.Tensor) -> bool:
    """Selects 2D hidden weight matrices suitable for Muon orthogonalization."""
    if not p.requires_grad or p.ndim != 2:
        return False
    # Exclude embeddings & learned token/position tables
    if any(tok in name for tok in ("species.", "moves.", "status.", "_emb.", "log.tables.", ".act.")) or name in ("role", "role_types", "log.pos") or name.endswith((".role", ".role_types", ".pos")):
        return False
    # Exclude final output projections (keep AdamW for calibrated logits / pointer / aux heads)
    if name in ("query.weight", "switch_key.weight", "move_key.2.weight"):
        return False
    if name.startswith((
        "belief_", "oppact.", "katago_", "move_head.", "switch_head.", "pair_bias.",
        "pol_q.", "pol_km.", "pol_ks.", "opp_pol_q.", "opp_pol_km.", "opp_pol_ks.",
        "policy_q.", "key_move.", "key_switch.",
        "hist_gru.", "mem_gru.",
        "jq_u_", "jq_v_", "jq_opp_a.", "val_to_pol.",
        "pp_usage_head.", "pp_margin_head.", "turn_outcome_head.", "volatility_head.",
    )):
        return False
    if name.startswith(("move_mlp.", "switch_mlp.", "policy_gate.", "q_move.", "q_switch.")) and p.shape[0] <= 16:
        return False
    # Final linear layer of value_head (3 or 52 HL-Gauss bins) / mc_value_head(s) / priv_critic / cumulant / critic
    if name.startswith(("value_head.", "mc_value_head.", "mc_value_heads.", "priv_critic.")) and name.endswith(".weight"):
        if p.shape[0] <= 64:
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


def _is_w12_weight(name: str, p: torch.Tensor) -> bool:
    return name.endswith(".w12.weight") and p.ndim == 2 and p.shape[0] % 2 == 0


def split_muon_param_groups(
    model: torch.nn.Module,
    lr: float,
    weight_decay: float = 1e-4,
    muon_lr_ratio: float = 1.5,
    muon_momentum: float = 0.95,
    muon_ns_steps: int = 5,
    betas: tuple[float, float] = (0.9, 0.999),
    eps: float = 1e-8,
    policy_lr_mult: float = 1.0,
    emb_lr_mult: float = 1.0,
) -> list[dict]:
    """Build parameter groups for MuonAdamW from a SelfPlayModel / LoxiasModel."""
    pol_pfx = (
        "move_head.", "switch_head.", "move_mlp.", "switch_mlp.", "policy_gate.",
        "pol_q.", "pol_km.", "pol_ks.", "pol_bm", "pol_bs",
        "opp_pol_q.", "opp_pol_km.", "opp_pol_ks.", "opp_pol_bm", "opp_pol_bs",
    )
    use_pol_mult = abs(policy_lr_mult - 1.0) > 1e-6
    use_emb_mult = abs(emb_lr_mult - 1.0) > 1e-6
    muon_std, muon_qkv, muon_w12, adam_decay, adam_nodecay = [], [], [], [], []
    pol_muon, pol_adam_d, pol_adam_nd = [], [], []
    emb_adam_nd = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_pol = use_pol_mult and name.startswith(pol_pfx)
        is_emb = any(tok in name for tok in ("species.", "moves.", "status.", "log.tables.", ".act.")) or name in ("role", "role_types", "log.pos") or name.endswith((".role", ".role_types", ".pos"))
        if _is_muon_param(name, p):
            if is_pol:
                pol_muon.append(p)
            elif _is_qkv_weight(name, p):
                muon_qkv.append(p)
            elif _is_w12_weight(name, p):
                muon_w12.append(p)
            else:
                muon_std.append(p)
        elif p.ndim >= 2 and not is_emb:
            (pol_adam_d if is_pol else adam_decay).append(p)
        elif is_emb and use_emb_mult:
            emb_adam_nd.append(p)
        else:
            (pol_adam_nd if is_pol else adam_nodecay).append(p)

    groups = []
    if muon_std:
        groups.append({
            "params": muon_std, "use_muon": True, "split_qkv": False, "split_chunks": 1,
            "lr": lr * muon_lr_ratio, "lr_ratio": muon_lr_ratio,
            "momentum": muon_momentum, "ns_steps": muon_ns_steps,
            "weight_decay": weight_decay,
        })
    if muon_qkv:
        groups.append({
            "params": muon_qkv, "use_muon": True, "split_qkv": True, "split_chunks": 3,
            "lr": lr * muon_lr_ratio, "lr_ratio": muon_lr_ratio,
            "momentum": muon_momentum, "ns_steps": muon_ns_steps,
            "weight_decay": weight_decay,
        })
    if muon_w12:
        groups.append({
            "params": muon_w12, "use_muon": True, "split_qkv": False, "split_chunks": 2,
            "lr": lr * muon_lr_ratio, "lr_ratio": muon_lr_ratio,
            "momentum": muon_momentum, "ns_steps": muon_ns_steps,
            "weight_decay": weight_decay,
        })
    if pol_muon:
        groups.append({
            "params": pol_muon, "use_muon": True, "split_qkv": False,
            "lr": lr * muon_lr_ratio * policy_lr_mult, "lr_ratio": muon_lr_ratio * policy_lr_mult,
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
    if emb_adam_nd:
        groups.append({
            "params": emb_adam_nd, "use_muon": False,
            "lr": lr * emb_lr_mult, "lr_ratio": emb_lr_mult,
            "betas": betas, "eps": eps, "weight_decay": 0.0,
        })
    if pol_adam_d:
        groups.append({
            "params": pol_adam_d, "use_muon": False,
            "lr": lr * policy_lr_mult, "lr_ratio": policy_lr_mult,
            "betas": betas, "eps": eps, "weight_decay": weight_decay,
        })
    if pol_adam_nd:
        groups.append({
            "params": pol_adam_nd, "use_muon": False,
            "lr": lr * policy_lr_mult, "lr_ratio": policy_lr_mult,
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
                split_chunks = int(group.get("split_chunks", 3 if split_qkv else 1))
                ps, grads, bufs = [], [], []
                for p in group["params"]:
                    g = p.grad
                    if g is None:
                        continue
                    state = self.state[p]
                    buf = state.get("momentum_buffer")
                    if buf is None:
                        buf = state["momentum_buffer"] = torch.zeros_like(g)
                    ps.append(p)
                    grads.append(g)
                    bufs.append(buf)
                if not ps:
                    continue
                torch._foreach_mul_(bufs, beta)
                torch._foreach_add_(bufs, grads)
                us = torch._foreach_add(grads, bufs, alpha=beta) if nesterov else bufs

                # Extract 2D matrices (splitting QKV by 3 or SwiGLU W12 by 2) and batch Newton-Schulz by matrix shape
                items: list[tuple[int, int, torch.Tensor]] = []  # (p_idx, chunk_slot, matrix)
                chunk_counts = [
                    split_chunks if (split_chunks > 1 and u.ndim == 2 and u.shape[0] % split_chunks == 0) else 1
                    for u in us
                ]
                for p_idx, (u, nc) in enumerate(zip(us, chunk_counts)):
                    if nc > 1:
                        for c_idx, ch in enumerate(u.chunk(nc, dim=0)):
                            items.append((p_idx, c_idx, ch))
                    else:
                        items.append((p_idx, -1, u))

                buckets: dict[tuple[int, int], list[tuple[int, int, torch.Tensor]]] = {}
                for it in items:
                    buckets.setdefault(tuple(it[2].shape), []).append(it)

                orth_slots: list[list[torch.Tensor | None]] = [[None] * nc for nc in chunk_counts]
                for shape, bucket in buckets.items():
                    if len(bucket) >= 2:
                        res = _zeropower_ns5_batched(torch.stack([it[2] for it in bucket]), steps=ns_steps).unbind(0)
                    else:
                        res = [zeropower_via_newtonschulz5(bucket[0][2], steps=ns_steps)]
                    for (p_idx, c_idx, _), o_mat in zip(bucket, res):
                        orth_slots[p_idx][0 if c_idx < 0 else c_idx] = o_mat

                if wd != 0.0:
                    torch._foreach_mul_(ps, 1.0 - lr * wd)
                scale_groups: dict[float, tuple[list[torch.Tensor], list[torch.Tensor]]] = {}
                for p, u, nc, slots in zip(ps, us, chunk_counts, orth_slots):
                    if nc > 1:
                        m, n = slots[0].shape
                        orth = torch.cat(slots, dim=0)
                    else:
                        m, n = u.shape
                        orth = slots[0]
                    scale = 0.2 * math.sqrt(max(m, n))
                    sg = scale_groups.setdefault(scale, ([], []))
                    sg[0].append(p)
                    sg[1].append(orth)
                for scale, (sps, sorths) in scale_groups.items():
                    torch._foreach_add_(sps, sorths, alpha=-lr * scale)
            else:
                beta1, beta2 = group["betas"]
                eps = group["eps"]
                ps, grads, avgs, sqs, steps_t = [], [], [], [], []
                for p in group["params"]:
                    g = p.grad
                    if g is None:
                        continue
                    state = self.state[p]
                    if len(state) == 0:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p)
                        state["exp_avg_sq"] = torch.zeros_like(p)
                    state["step"] += 1
                    ps.append(p)
                    grads.append(g)
                    avgs.append(state["exp_avg"])
                    sqs.append(state["exp_avg_sq"])
                    steps_t.append(state["step"])
                if not ps:
                    continue
                torch._foreach_mul_(avgs, beta1)
                torch._foreach_add_(avgs, grads, alpha=1.0 - beta1)
                torch._foreach_mul_(sqs, beta2)
                torch._foreach_addcmul_(sqs, grads, grads, value=1.0 - beta2)
                if wd != 0.0:
                    torch._foreach_mul_(ps, 1.0 - lr * wd)
                step_buckets: dict[int, tuple[list, list, list]] = {}
                for p, avg, sq, t in zip(ps, avgs, sqs, steps_t):
                    sb = step_buckets.setdefault(t, ([], [], []))
                    sb[0].append(p)
                    sb[1].append(avg)
                    sb[2].append(sq)
                for t, (sps, savgs, ssqs) in step_buckets.items():
                    bc1 = 1.0 - beta1 ** t
                    bc2 = 1.0 - beta2 ** t
                    denoms = torch._foreach_sqrt(ssqs)
                    torch._foreach_mul_(denoms, 1.0 / math.sqrt(bc2))
                    torch._foreach_add_(denoms, eps)
                    torch._foreach_addcdiv_(sps, savgs, denoms, value=-lr / bc1)
        return loss


def set_optimizer_lr(opt: Optimizer, lr: float) -> None:
    """Update every param group's LR respecting `lr_ratio` (for MuonAdamW) or plain lr (for AdamW)."""
    for g in opt.param_groups:
        g["lr"] = lr * g.get("lr_ratio", 1.0)
