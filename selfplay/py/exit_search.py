"""GPU-batched, strictly leak-free ExIt search variants on libpkrl (supports both LoxiasModel and SelfPlayModel).

Implements five vectorized search families sharing one `ModelRunner` and `libpkrl` `env.tree_*` node store:
  1. `expectimax` : 1-ply pruned matrix Expectimax / KL-Best-Response (MewsTruck `lightgen` style, tail-preserving)
  2. `nash`       : 1-ply pruned KL-regularized simultaneous-move Nash (batched GPU Mirror-Prox)
  3. `gumbel`     : 1-ply Gumbel Sequential Halving with common random numbers (rescale on/off)
  4. `beam2`      : 2-ply GPU-batched Selective Beam Expectimax/Nash (3 flat GPU calls across N games)
  5. `puct`       : Multi-world lockstep batched simultaneous-move PUCT-MCTS with progressive widening

Zero-leak contract:
  - Every world is determinized strictly from the searching player's view (`det_for = me`) with nonzero seeds.
  - Every chance transition uses fresh nonzero dice seeds (never live game RNG).
  - Hypothetical opponent views come exclusively from the determinized copies (reversed public events, h=0 for
    recurrent models; zero state needed for stateless LoxiasModel). Live opponent observations/priv_* are never read.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import time
import types

import numpy as np
import torch
import torch.nn.functional as F

from model import trim_events


def _safe_mps_block_forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """Explicit matmul + fp32-softmax attention for SelfPlayModel on MPS (avoids Metal fp16 bool-mask SDPA bug)."""
    b, n, d = x.shape
    q, k, v = self.qkv(self.norm1(x)).view(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
    scores = torch.matmul(q, k.transpose(-2, -1)).float() * (1.0 / math.sqrt(d // self.heads))
    if mask is not None:
        scores = scores.masked_fill(mask[:, None, None, :], float("-inf"))
    w = torch.softmax(scores, dim=-1).to(q.dtype)
    a = torch.matmul(w, v)
    x = x + self.proj(a.transpose(1, 2).reshape(b, n, d))
    return x + self.ff2(F.gelu(self.ff1(self.norm2(x))))


def patch_mps_model(model: torch.nn.Module, device: torch.device) -> torch.nn.Module:
    """Apply safe MPS attention patch to SelfPlayModel (LoxiasModel uses additive float bias, not bool masks)."""
    if device.type == "mps" and hasattr(model, "log") and hasattr(model.log, "blocks"):
        for blk in list(model.log.blocks) + list(model.blocks):
            blk.forward = types.MethodType(_safe_mps_block_forward, blk)
    return model


def nonzero_seeds(shape: tuple[int, ...], gen: torch.Generator) -> torch.Tensor:
    """Uniform nonzero int64 bit patterns (Zig reads uint64; 0 means reuse live RNG)."""
    def _draw(sh):
        lo = torch.randint(0, 2**32, sh, generator=gen, dtype=torch.int64)
        hi = torch.randint(0, 2**32, sh, generator=gen, dtype=torch.int64)
        return (hi << 32) | lo

    s = _draw(shape)
    z = s == 0
    while bool(z.any()):
        s[z] = _draw((int(z.sum()),))
        z = s == 0
    return s


def reverse_public_events(events: torch.Tensor) -> torch.Tensor:
    """Swap P1/P2 side indices in public battle-log events for hypothetical opponent view."""
    ev = events.clone()
    for col in (1, 3):
        side = ev[..., col]
        ev[..., col] = torch.where(side == 1, 2, torch.where(side == 2, 1, side))
    return ev


def select_support(prior: torch.Tensor, legal: torch.Tensor, max_k: int, mass_thresh: float = 1.0) -> torch.Tensor:
    """Select boolean mask [..., 9] of top <=max_k legal actions reaching cumulative `mass_thresh` (min 2 if >=2 legal)."""
    n_legal = legal.sum(-1, keepdim=True)
    p = prior.masked_fill(~legal, -1.0)
    order = torch.argsort(p, dim=-1, descending=True)
    sorted_p = prior.gather(-1, order).clamp_min(0.0)
    sorted_leg = legal.gather(-1, order)
    # Include slot r if it is legal AND (r < min_keep OR cumsum_before < mass_thresh) AND r < max_k
    cum_before = sorted_p.cumsum(-1) - sorted_p
    ranks = torch.arange(9, device=prior.device).view(*([1] * (prior.ndim - 1)), 9)
    min_keep = n_legal.clamp_max(min(2, max_k))
    keep_sorted = sorted_leg & (ranks < max_k) & ((ranks < min_keep) | (cum_before < mass_thresh))
    mask = torch.zeros_like(legal, dtype=torch.bool)
    mask.scatter_(-1, order, keep_sorted)
    return mask


def apply_eb_shrinkage(
    M_r: torch.Tensor,
    p0: torch.Tensor,
    q0: torch.Tensor,
    own_mask: torch.Tensor,
    opp_mask: torch.Tensor,
    kappa: float,
    world_w: torch.Tensor | None = None,
) -> torch.Tensor:
    """Empirical-Bayes paired-SE shrinkage across R = W * S rollouts per cell: adv *= adv^2 / (adv^2 + kappa * SE^2)."""
    M_mat = M_r.mean(dim=2)
    N, W, S, _, _ = M_r.shape
    R = W * S
    if kappa <= 0.0 or R < 2:
        return M_mat
    q0n = normalize_masked(q0, opp_mask, floor=1e-12)
    p0n = normalize_masked(p0, own_mask, floor=1e-12)
    u_r = (M_r @ q0n[:, :, None, :, None]).squeeze(-1).view(N, R, 9)
    base_r = (u_r * p0n[:, None, :]).sum(dim=-1, keepdim=True)
    delta_r = u_r - base_r
    if world_w is not None:
        w_rs = (world_w.to(M_r.device).unsqueeze(-1) / float(max(1, S))).expand(N, W, S).reshape(N, R)
        w_rs = w_rs / w_rs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        mu_d = (delta_r * w_rs.unsqueeze(-1)).sum(dim=1)
        var_w = (w_rs.unsqueeze(-1) * (delta_r - mu_d.unsqueeze(1)).pow(2)).sum(dim=1) * (float(R) / float(max(1, R - 1)))
        se2_d = var_w * (w_rs.pow(2).sum(dim=1, keepdim=True))
    else:
        mu_d = delta_r.mean(dim=1)
        se2_d = delta_r.var(dim=1, unbiased=True) / float(R)
    sh = (mu_d * mu_d) / (mu_d * mu_d + float(kappa) * se2_d + 1e-12)
    m_base = (M_mat * p0n[:, None, :, None]).sum(dim=2, keepdim=True)
    return m_base + (M_mat - m_base) * sh[:, None, :, None]


def normalize_masked(p: torch.Tensor, mask: torch.Tensor, floor: float = 1e-8) -> torch.Tensor:
    z = p.clamp_min(floor).masked_fill(~mask, 0.0)
    s = z.sum(-1, keepdim=True)
    fallback = mask.float() / mask.float().sum(-1, keepdim=True).clamp_min(1.0)
    return torch.where(s > 0, z / s.clamp_min(1e-30), fallback)


@torch.no_grad()
def solve_batched_matrix(
    M: torch.Tensor,
    p0: torch.Tensor,
    q0: torch.Tensor,
    own_mask: torch.Tensor,
    opp_mask: torch.Tensor,
    *,
    mode: str = "expectimax",
    tau: float = 0.08,
    tau_opp: float | None = None,
    iters: int = 64,
    tol: float = 2e-4,
    world_w: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Solve batched simultaneous-move root game over W hidden worlds.
    M: [N, W, 9, 9], p0: [N, 9], q0: [N, W, 9], own_mask: [N, 9], opp_mask: [N, W, 9].
    Returns (x [N, 9] over own_mask, q [N, 9], value [N])."""
    dev = M.device
    N, W, _, _ = M.shape
    M_f = M.float()
    ww_t = torch.full((N, W), 1.0 / float(max(1, W)), dtype=torch.float32, device=dev) if world_w is None else world_w.to(dev).float()
    p0n = normalize_masked(p0.float(), own_mask)
    q0n = normalize_masked(q0.float(), opp_mask)
    if mode == "expectimax":
        ux_w = (M_f @ q0n.unsqueeze(-1)).squeeze(-1)
        ux = (ux_w * ww_t.unsqueeze(-1)).sum(dim=1)
        if tau > 0:
            z = (p0n.clamp_min(1e-30).log() + ux / tau).masked_fill(~own_mask, float("-inf"))
            x = torch.softmax(z, dim=-1)
        else:
            mx = ux.masked_fill(~own_mask, float("-inf")).max(-1, keepdim=True).values
            tied = own_mask & (ux == mx)
            x = tied.float() / tied.float().sum(-1, keepdim=True).clamp_min(1.0)
        return x, ux, (x * ux).sum(-1)

    # Regularized Nash via fast log-domain NumPy Mirror-Prox (avoids tiny MPS kernel launch overhead)
    M_np = M_f.cpu().numpy()
    Mt_np = np.ascontiguousarray(np.swapaxes(M_np, -1, -2))
    om_np = own_mask.cpu().numpy()
    pm_np = opp_mask.cpu().numpy()
    x = p0n.cpu().numpy().astype(np.float32, copy=True)
    y = q0n.cpu().numpy().astype(np.float32, copy=True)
    lp0 = np.log(np.maximum(x, np.float32(1e-30)))
    lq0 = np.log(np.maximum(y, np.float32(1e-30)))
    lx = lp0.copy()
    ly = lq0.copy()
    tau_f = np.float32(tau)
    tau_y = np.float32(tau if tau_opp is None else tau_opp)
    ww_np = ww_t.cpu().numpy()[:, :, None].astype(np.float32, copy=False)
    eta = np.float32(0.5 / (max(float(np.abs(M_np).max()), 0.1) + max(float(tau_f), float(tau_y)) + 1e-4))
    inv_x = np.float32(1.0 / (1.0 + eta * tau_f))
    inv_y = np.float32(1.0 / (1.0 + eta * tau_y))
    et_lp0 = (eta * tau_f) * lp0
    et_lq0 = (eta * tau_y) * lq0
    neg_inf = np.float32(-1e9)

    def _lsm(z, m):
        zm = np.where(m, z, neg_inf)
        mx = zm.max(axis=-1, keepdims=True)
        ez = np.where(m, np.exp(zm - mx), np.float32(0.0))
        s = np.maximum(ez.sum(axis=-1, keepdims=True), np.float32(1e-30))
        p = ez / s
        lp = (zm - mx) - np.log(s)
        return p, lp

    for it in range(1, iters + 1):
        ux = ((M_np @ y[..., None])[..., 0] * ww_np).sum(axis=1)
        uy = -(Mt_np @ x[:, None, :, None])[..., 0]
        xp, _ = _lsm((lx + eta * ux + et_lp0) * inv_x, om_np)
        yp, _ = _lsm((ly + eta * uy + et_lq0) * inv_y, pm_np)
        vx = ((M_np @ yp[..., None])[..., 0] * ww_np).sum(axis=1)
        vy = -(Mt_np @ xp[:, None, :, None])[..., 0]
        x, lx = _lsm((lx + eta * vx + et_lp0) * inv_x, om_np)
        y, ly = _lsm((ly + eta * vy + et_lq0) * inv_y, pm_np)
        if it % 8 == 0 and it < iters:
            if float(np.abs(x - xp).max()) < tol and float(np.abs(y - yp).max()) < tol:
                break

    ux = ((M_np @ y[..., None])[..., 0] * ww_np).sum(axis=1)
    x_t = torch.from_numpy(x).to(dev)
    ux_t = torch.from_numpy(ux).to(dev)
    return x_t, ux_t, (x_t * ux_t).sum(-1)


def _drain_gen(gen):
    """Run a Zig-yielding search generator synchronously on the current thread."""
    val = None
    while True:
        try:
            zig_fn = gen.send(val)
            val = zig_fn()
        except StopIteration as stop:
            return stop.value


def _pack_leaf_keys(ids_np: np.ndarray, fl_np: np.ndarray, rows: np.ndarray) -> list[bytes]:
    """Pack lossless per-row leaf-cache byte keys in C (1 contiguous buffer instead of 3N .tobytes() + 2N concats)."""
    n = len(rows)
    if n == 0:
        return []
    id_b = np.ascontiguousarray(ids_np[rows]).view(np.uint8).reshape(n, -1)
    fl_head = np.ascontiguousarray(fl_np[rows, :175]).view(np.uint8).reshape(n, -1)
    if fl_np.shape[1] > 463:
        fl_tail = np.ascontiguousarray(fl_np[rows, 463:]).view(np.uint8).reshape(n, -1)
        mat = np.concatenate((id_b, fl_head, fl_tail), axis=1)
    else:
        mat = np.concatenate((id_b, fl_head), axis=1)
    stride = mat.shape[1]
    raw = mat.tobytes()
    return [raw[i : i + stride] for i in range(0, len(raw), stride)]


def _mmd_eq_block_impl(
    M_f: torch.Tensor,
    Mt_f: torch.Tensor,
    ww3: torch.Tensor,
    own_mask: torch.Tensor,
    opp_mask: torch.Tensor,
    eta: torch.Tensor,
    inv_x: torch.Tensor,
    inv_y: torch.Tensor,
    eb_lp0: torch.Tensor,
    eb_lq0: torch.Tensor,
    x: torch.Tensor,
    y: torch.Tensor,
    lx: torch.Tensor,
    ly: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """8 Mirror-Prox iterations with all-tensor args for clean torch.compile fusion (zero .item() syncs)."""
    neg_inf = -1e9
    for _ in range(8):
        ux = ((M_f @ y.unsqueeze(-1)).squeeze(-1) * ww3).sum(dim=1)
        uy = -(Mt_f @ x[:, None, :, None]).squeeze(-1)
        zx = ((lx + eta * ux + eb_lp0) * inv_x).masked_fill(~own_mask, neg_inf)
        zy = ((ly + eta * uy + eb_lq0) * inv_y).masked_fill(~opp_mask, neg_inf)
        xp = torch.softmax(zx, dim=-1).nan_to_num(0.0)
        yp = torch.softmax(zy, dim=-1).nan_to_num(0.0)
        vx = ((M_f @ yp.unsqueeze(-1)).squeeze(-1) * ww3).sum(dim=1)
        vy = -(Mt_f @ xp[:, None, :, None]).squeeze(-1)
        zx2 = ((lx + eta * vx + eb_lp0) * inv_x).masked_fill(~own_mask, neg_inf)
        zy2 = ((ly + eta * vy + eb_lq0) * inv_y).masked_fill(~opp_mask, neg_inf)
        lx = torch.log_softmax(zx2, dim=-1)
        ly = torch.log_softmax(zy2, dim=-1)
        x = lx.exp().masked_fill(~own_mask, 0.0)
        y = ly.exp().masked_fill(~opp_mask, 0.0)
    return x, y, lx, ly


def _rm_nash_block_impl(
    M_f: torch.Tensor,
    Mt_f: torch.Tensor,
    ww3: torch.Tensor,
    own_mask: torch.Tensor,
    opp_mask: torch.Tensor,
    unif_x: torch.Tensor,
    unif_y: torch.Tensor,
    x: torch.Tensor,
    y: torch.Tensor,
    rx: torch.Tensor,
    ry: torch.Tensor,
    sx: torch.Tensor,
    sy: torch.Tensor,
    t0: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """8 Linear Regret Matching+ iterations with all-tensor args for clean torch.compile fusion."""
    for k in range(8):
        ux = ((M_f @ y.unsqueeze(-1)).squeeze(-1) * ww3).sum(dim=1)
        vx = (x * ux).sum(dim=-1, keepdim=True)
        rx = (rx + torch.where(own_mask, ux - vx, 0.0)).clamp_min(0.0)
        rx_s = rx.sum(dim=-1, keepdim=True)
        x = torch.where(rx_s > 1e-12, rx / rx_s.clamp_min(1e-12), unif_x)

        uy = -(Mt_f @ x[:, None, :, None]).squeeze(-1)
        vy = (y * uy).sum(dim=-1, keepdim=True)
        ry = (ry + torch.where(opp_mask, uy - vy, 0.0)).clamp_min(0.0)
        ry_s = ry.sum(dim=-1, keepdim=True)
        y = torch.where(ry_s > 1e-12, ry / ry_s.clamp_min(1e-12), unif_y)

        wt = t0 + float(k)
        sx = sx + wt * x
        sy = sy + wt * y
    return x, y, rx, ry, sx, sy


_COMPILED_MMD_EQ_BLOCK = None
_COMPILED_RM_NASH_BLOCK = None


def _get_mmd_eq_block(use_compile: bool):
    global _COMPILED_MMD_EQ_BLOCK
    if not use_compile:
        return _mmd_eq_block_impl
    if _COMPILED_MMD_EQ_BLOCK is None:
        try:
            _COMPILED_MMD_EQ_BLOCK = torch.compile(_mmd_eq_block_impl, dynamic=True)
        except Exception:  # noqa: BLE001
            _COMPILED_MMD_EQ_BLOCK = _mmd_eq_block_impl
    return _COMPILED_MMD_EQ_BLOCK


def _get_rm_nash_block(use_compile: bool):
    global _COMPILED_RM_NASH_BLOCK
    if not use_compile:
        return _rm_nash_block_impl
    if _COMPILED_RM_NASH_BLOCK is None:
        try:
            _COMPILED_RM_NASH_BLOCK = torch.compile(_rm_nash_block_impl, dynamic=True)
        except Exception:  # noqa: BLE001
            _COMPILED_RM_NASH_BLOCK = _rm_nash_block_impl
    return _COMPILED_RM_NASH_BLOCK


def _solve_mmd_eq_torch(
    M_f: torch.Tensor,
    p0n: torch.Tensor,
    q0n: torch.Tensor,
    own_mask: torch.Tensor,
    opp_mask: torch.Tensor,
    ww_t: torch.Tensor,
    b_o: float,
    a_o: float,
    b_p: float,
    a_p: float,
    iters: int,
    use_compile: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pure-PyTorch zero-sync Mirror-Prox MMD equilibrium solver (fuses 8-iter blocks on CUDA)."""
    dev = M_f.device
    if M_f.shape[0] == 0:
        return p0n, torch.zeros_like(p0n), torch.zeros(0, dtype=torch.float32, device=dev)
    Mt_f = M_f.transpose(-1, -2)
    x = p0n
    y = q0n
    lp0 = x.clamp_min(1e-30).log()
    lq0 = y.clamp_min(1e-30).log()
    lx = lp0.clone()
    ly = lq0.clone()
    reg_x = b_o + a_o
    reg_y = b_p + a_p
    ww3 = ww_t.unsqueeze(-1)
    m_max = M_f.abs().amax().clamp_min(0.1)
    eta = 0.5 / (m_max + (max(reg_x, reg_y) + 1e-4))
    inv_x = 1.0 / (1.0 + eta * reg_x)
    inv_y = 1.0 / (1.0 + eta * reg_y)
    eb_lp0 = (eta * b_o) * lp0
    eb_lq0 = (eta * b_p) * lq0
    n_blk = iters // 8
    rem = iters % 8
    if n_blk > 0:
        blk_fn = _get_mmd_eq_block(use_compile)
        for _ in range(n_blk):
            x, y, lx, ly = blk_fn(M_f, Mt_f, ww3, own_mask, opp_mask, eta, inv_x, inv_y, eb_lp0, eb_lq0, x, y, lx, ly)
    neg_inf = -1e9
    for _ in range(rem):
        ux = ((M_f @ y.unsqueeze(-1)).squeeze(-1) * ww3).sum(dim=1)
        uy = -(Mt_f @ x[:, None, :, None]).squeeze(-1)
        zx = ((lx + eta * ux + eb_lp0) * inv_x).masked_fill(~own_mask, neg_inf)
        zy = ((ly + eta * uy + eb_lq0) * inv_y).masked_fill(~opp_mask, neg_inf)
        xp = torch.softmax(zx, dim=-1).nan_to_num(0.0)
        yp = torch.softmax(zy, dim=-1).nan_to_num(0.0)
        vx = ((M_f @ yp.unsqueeze(-1)).squeeze(-1) * ww3).sum(dim=1)
        vy = -(Mt_f @ xp[:, None, :, None]).squeeze(-1)
        zx2 = ((lx + eta * vx + eb_lp0) * inv_x).masked_fill(~own_mask, neg_inf)
        zy2 = ((ly + eta * vy + eb_lq0) * inv_y).masked_fill(~opp_mask, neg_inf)
        lx = torch.log_softmax(zx2, dim=-1)
        ly = torch.log_softmax(zy2, dim=-1)
        x = lx.exp().masked_fill(~own_mask, 0.0)
        y = ly.exp().masked_fill(~opp_mask, 0.0)
    ux = ((M_f @ y.unsqueeze(-1)).squeeze(-1) * ww3).sum(dim=1)
    return x, ux, (x * ux).sum(-1)


def _solve_rm_nash_torch(
    M: torch.Tensor,
    own_mask: torch.Tensor,
    opp_mask: torch.Tensor,
    world_w: torch.Tensor | None,
    iters: int,
    use_compile: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-PyTorch zero-sync Linear Regret Matching+ solver (fuses 8-iter blocks on CUDA)."""
    dev = M.device
    B, W, _, _ = M.shape
    M_f = M.detach().float()
    om_f = own_mask.float()
    pm_f = opp_mask.float()
    unif_x = om_f / om_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
    unif_y = pm_f / pm_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
    if B == 0:
        return unif_x, unif_y
    Mt_f = M_f.transpose(-1, -2)
    ww3 = (
        torch.full((B, W, 1), 1.0 / float(max(1, W)), dtype=torch.float32, device=dev)
        if world_w is None
        else world_w.detach().float().unsqueeze(-1)
    )
    rx = torch.zeros((B, 9), dtype=torch.float32, device=dev)
    ry = torch.zeros((B, W, 9), dtype=torch.float32, device=dev)
    sx = torch.zeros((B, 9), dtype=torch.float32, device=dev)
    sy = torch.zeros((B, W, 9), dtype=torch.float32, device=dev)
    x, y = unif_x, unif_y
    n_blk = iters // 8
    rem = iters % 8
    t_cur = 1
    if n_blk > 0:
        blk_fn = _get_rm_nash_block(use_compile)
        for _ in range(n_blk):
            t0 = torch.tensor(float(t_cur), dtype=torch.float32, device=dev)
            x, y, rx, ry, sx, sy = blk_fn(M_f, Mt_f, ww3, own_mask, opp_mask, unif_x, unif_y, x, y, rx, ry, sx, sy, t0)
            t_cur += 8
    for _ in range(rem):
        ux = ((M_f @ y.unsqueeze(-1)).squeeze(-1) * ww3).sum(dim=1)
        vx = (x * ux).sum(dim=-1, keepdim=True)
        rx = (rx + torch.where(own_mask, ux - vx, 0.0)).clamp_min(0.0)
        rx_s = rx.sum(dim=-1, keepdim=True)
        x = torch.where(rx_s > 1e-12, rx / rx_s.clamp_min(1e-12), unif_x)

        uy = -(Mt_f @ x[:, None, :, None]).squeeze(-1)
        vy = (y * uy).sum(dim=-1, keepdim=True)
        ry = (ry + torch.where(opp_mask, uy - vy, 0.0)).clamp_min(0.0)
        ry_s = ry.sum(dim=-1, keepdim=True)
        y = torch.where(ry_s > 1e-12, ry / ry_s.clamp_min(1e-12), unif_y)

        sx = sx + float(t_cur) * x
        sy = sy + float(t_cur) * y
        t_cur += 1
    sx_s = sx.sum(dim=-1, keepdim=True)
    sy_s = sy.sum(dim=-1, keepdim=True)
    x_avg = torch.where(sx_s > 1e-12, sx / sx_s.clamp_min(1e-12), unif_x)
    y_avg = torch.where(sy_s > 1e-12, sy / sy_s.clamp_min(1e-12), unif_y)
    return x_avg, y_avg


def ataraxos_mmd_update(
    q: torch.Tensor,
    p0: torch.Tensor,
    mask: torch.Tensor,
    beta: float,
    alpha: float,
    prev_logp: torch.Tensor | None = None,
    eta: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact Ataraxos (arXiv:2511.07312 Eq. 7-8) tabular Magnetic Mirror Descent policy update.

    One-shot optimum (`prev_logp is None`):
        argmax_pi <q, pi> - alpha * KL(pi, Unif) - beta * KL(pi, p0)
        => log pi(a) = const + (q(a) + beta * log p0(a)) / (alpha + beta)

    Damped iterative step (`prev_logp` + `eta`):
        argmax_pi <q, pi> - alpha * KL(pi, Unif) - beta * KL(pi, p0) - (1/eta) * KL(pi, prev)
        => log pi(a) = const + (prev_logp(a) + eta * q(a) + eta * beta * log p0(a)) / (1 + eta * (alpha + beta))
    Returns (pi, log_pi) masked to `mask`."""
    p0n = normalize_masked(p0.float(), mask, floor=1e-12)
    lp0 = p0n.clamp_min(1e-30).log()
    denom = max(float(alpha) + float(beta), 1e-6)
    if prev_logp is None or eta is None or eta <= 0.0:
        z = (q.float() + float(beta) * lp0) / denom
    else:
        z = (prev_logp.float() + float(eta) * q.float() + (float(eta) * float(beta)) * lp0) / (1.0 + float(eta) * denom)
    zm = z.masked_fill(~mask, float("-inf"))
    log_pi = torch.log_softmax(zm, dim=-1)
    pi = torch.softmax(zm, dim=-1).nan_to_num(0.0)
    pi = normalize_masked(pi, mask, floor=1e-12)
    return pi, log_pi


@torch.no_grad()
def solve_ataraxos_matrix(
    M: torch.Tensor,
    p0: torch.Tensor,
    q0: torch.Tensor,
    own_mask: torch.Tensor,
    opp_mask: torch.Tensor,
    *,
    solver: str = "mmd1",
    beta: float = 0.04,
    alpha: float = 0.004,
    beta_opp: float | None = None,
    alpha_opp: float | None = None,
    iters: int = 64,
    tol: float = 2e-4,
    world_w: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Solve simultaneous-move root game with Ataraxos Magnet-KL Magnetic Mirror Descent.
    M: [N, W, 9, 9], p0: [N, 9], q0: [N, W, 9], own_mask: [N, 9], opp_mask: [N, W, 9].
    solver:
      - 'mmd1'   : 1-step Ataraxos MMD against fixed q0 (exact simultaneous analog of Eq. 7-8)
      - 'mmd2'   : 2-sided 1-step Ataraxos MMD (opp takes 1 damped MMD step against p0, then we take 1 MMD step against that)
      - 'mmd_mix': Diverse-opp mixture: 50% prior q0 + 50% 1-step MMD tactical counter-opponent
      - 'mmd_eq' : Multi-step Magnet-Regularized Simultaneous MMD equilibrium (QRE via log-domain Mirror-Prox)
    Returns (x [N, 9], q [N, 9], value [N])."""
    dev = M.device
    N, W, _, _ = M.shape
    M_f = M.float()
    ww_t = torch.full((N, W), 1.0 / float(max(1, W)), dtype=torch.float32, device=dev) if world_w is None else world_w.to(dev).float()
    b_o = float(beta)
    a_o = float(alpha)
    b_p = b_o if beta_opp is None else float(beta_opp)
    a_p = a_o if alpha_opp is None else float(alpha_opp)
    p0n = normalize_masked(p0.float(), own_mask, floor=1e-12)
    q0n = normalize_masked(q0.float(), opp_mask, floor=1e-12)

    if solver == "mmd1":
        ux_w = (M_f @ q0n.unsqueeze(-1)).squeeze(-1)
        ux = (ux_w * ww_t.unsqueeze(-1)).sum(dim=1)
        x, _ = ataraxos_mmd_update(ux, p0n, own_mask, b_o, a_o)
        return x, ux, (x * ux).sum(-1)

    if solver == "mmd2":
        uy = -(M_f.transpose(-1, -2) @ p0n[:, None, :, None]).squeeze(-1)  # [N, W, 9]
        y1, _ = ataraxos_mmd_update(uy, q0n, opp_mask, b_p, a_p)
        ux_w = (M_f @ y1.unsqueeze(-1)).squeeze(-1)
        ux = (ux_w * ww_t.unsqueeze(-1)).sum(dim=1)
        x, _ = ataraxos_mmd_update(ux, p0n, own_mask, b_o, a_o)
        return x, ux, (x * ux).sum(-1)

    if solver == "mmd_mix":
        # Diverse-opponent mixture: 50% prior/diverse q0 + 50% 1-step MMD tactical counter-opponent y1!
        uy = -(M_f.transpose(-1, -2) @ p0n[:, None, :, None]).squeeze(-1)
        y1, _ = ataraxos_mmd_update(uy, q0n, opp_mask, b_p, a_p)
        ymix = 0.5 * q0n + 0.5 * y1
        ux_w = (M_f @ ymix.unsqueeze(-1)).squeeze(-1)
        ux = (ux_w * ww_t.unsqueeze(-1)).sum(dim=1)
        x, _ = ataraxos_mmd_update(ux, p0n, own_mask, b_o, a_o)
        return x, ux, (x * ux).sum(-1)

    # Full Magnet-Regularized Simultaneous MMD Equilibrium (QRE) via log-domain Mirror-Prox
    if dev.type == "cuda":
        return _solve_mmd_eq_torch(M_f, p0n, q0n, own_mask, opp_mask, ww_t, b_o, a_o, b_p, a_p, iters, use_compile=True)

    M_np = M_f.cpu().numpy()
    Mt_np = np.ascontiguousarray(np.swapaxes(M_np, -1, -2))
    om_np = own_mask.cpu().numpy()
    pm_np = opp_mask.cpu().numpy()
    x = p0n.cpu().numpy().astype(np.float32, copy=True)
    y = q0n.cpu().numpy().astype(np.float32, copy=True)
    lp0 = np.log(np.maximum(x, np.float32(1e-30)))
    lq0 = np.log(np.maximum(y, np.float32(1e-30)))
    lx = lp0.copy()
    ly = lq0.copy()
    reg_x = np.float32(b_o + a_o)
    reg_y = np.float32(b_p + a_p)
    ww_np = ww_t.cpu().numpy()[:, :, None].astype(np.float32, copy=False)
    eta = np.float32(0.5 / (max(float(np.abs(M_np).max()), 0.1) + max(float(reg_x), float(reg_y)) + 1e-4))
    inv_x = np.float32(1.0 / (1.0 + eta * reg_x))
    inv_y = np.float32(1.0 / (1.0 + eta * reg_y))
    eb_lp0 = np.float32(eta * b_o) * lp0
    eb_lq0 = np.float32(eta * b_p) * lq0
    neg_inf = np.float32(-1e9)

    def _lsm(z, m):
        zm = np.where(m, z, neg_inf)
        mx = zm.max(axis=-1, keepdims=True)
        ez = np.where(m, np.exp(zm - mx), np.float32(0.0))
        s = np.maximum(ez.sum(axis=-1, keepdims=True), np.float32(1e-30))
        p = ez / s
        lp = (zm - mx) - np.log(s)
        return p, lp

    for it in range(1, iters + 1):
        ux = ((M_np @ y[..., None])[..., 0] * ww_np).sum(axis=1)
        uy = -(Mt_np @ x[:, None, :, None])[..., 0]
        xp, _ = _lsm((lx + eta * ux + eb_lp0) * inv_x, om_np)
        yp, _ = _lsm((ly + eta * uy + eb_lq0) * inv_y, pm_np)
        vx = ((M_np @ yp[..., None])[..., 0] * ww_np).sum(axis=1)
        vy = -(Mt_np @ xp[:, None, :, None])[..., 0]
        x, lx = _lsm((lx + eta * vx + eb_lp0) * inv_x, om_np)
        y, ly = _lsm((ly + eta * vy + eb_lq0) * inv_y, pm_np)
        if it % 8 == 0 and it < iters:
            if float(np.abs(x - xp).max()) < tol and float(np.abs(y - yp).max()) < tol:
                break

    ux = ((M_np @ y[..., None])[..., 0] * ww_np).sum(axis=1)
    x_t = torch.from_numpy(x).to(dev)
    ux_t = torch.from_numpy(ux).to(dev)
    return x_t, ux_t, (x_t * ux_t).sum(-1)


@torch.no_grad()
def solve_rm_nash_batched(
    M: torch.Tensor,
    own_mask: torch.Tensor,
    opp_mask: torch.Tensor,
    world_w: torch.Tensor | None = None,
    iters: int = 32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fast vectorized Linear Regret Matching+ over batched [B, W, 9, 9] zero-sum Bayesian games.
    Returns (x_nash [B, 9], y_nash [B, W, 9]) on M.device."""
    dev = M.device
    B, W, _, _ = M.shape
    if dev.type == "cuda":
        return _solve_rm_nash_torch(M, own_mask, opp_mask, world_w, iters, use_compile=True)

    M_np = M.detach().float().cpu().numpy()
    Mt_np = np.ascontiguousarray(np.swapaxes(M_np, -1, -2))
    om = own_mask.detach().cpu().numpy()
    pm = opp_mask.detach().cpu().numpy()
    if world_w is None:
        ww = np.full((B, W, 1), 1.0 / float(max(1, W)), dtype=np.float32)
    else:
        ww = world_w.detach().float().cpu().numpy()[:, :, None]

    om_f = om.astype(np.float32)
    pm_f = pm.astype(np.float32)
    unif_x = om_f / np.maximum(om_f.sum(axis=-1, keepdims=True), np.float32(1.0))
    unif_y = pm_f / np.maximum(pm_f.sum(axis=-1, keepdims=True), np.float32(1.0))

    rx = np.zeros((B, 9), dtype=np.float32)
    ry = np.zeros((B, W, 9), dtype=np.float32)
    sx = np.zeros((B, 9), dtype=np.float32)
    sy = np.zeros((B, W, 9), dtype=np.float32)
    x = unif_x.copy()
    y = unif_y.copy()

    for t in range(1, iters + 1):
        # Regret Matching+ updates with linear weighting w_t = t
        ux = ((M_np @ y[..., None])[..., 0] * ww).sum(axis=1)      # [B, 9]
        vx = (x * ux).sum(axis=-1, keepdims=True)
        rx = np.maximum(rx + np.where(om, ux - vx, np.float32(0.0)), np.float32(0.0))
        rx_s = rx.sum(axis=-1, keepdims=True)
        x = np.where(rx_s > 1e-12, rx / np.maximum(rx_s, np.float32(1e-12)), unif_x)

        uy = -(Mt_np @ x[:, None, :, None])[..., 0]                # [B, W, 9]
        vy = (y * uy).sum(axis=-1, keepdims=True)
        ry = np.maximum(ry + np.where(pm, uy - vy, np.float32(0.0)), np.float32(0.0))
        ry_s = ry.sum(axis=-1, keepdims=True)
        y = np.where(ry_s > 1e-12, ry / np.maximum(ry_s, np.float32(1e-12)), unif_y)

        wt = np.float32(t)
        sx += wt * x
        sy += wt * y

    sx_s = sx.sum(axis=-1, keepdims=True)
    sy_s = sy.sum(axis=-1, keepdims=True)
    x_avg = np.where(sx_s > 1e-12, sx / np.maximum(sx_s, np.float32(1e-12)), unif_x)
    y_avg = np.where(sy_s > 1e-12, sy / np.maximum(sy_s, np.float32(1e-12)), unif_y)
    return torch.from_numpy(x_avg).to(dev), torch.from_numpy(y_avg).to(dev)


class ModelRunner:
    """Fast GPU-batched forward runner unifying LoxiasModel (stateless) and SelfPlayModel (recurrent)."""

    def __init__(
        self,
        model: torch.nn.Module,
        device: torch.device,
        dtype: torch.dtype = torch.float16,
        max_batch: int = 2048,
        score_util_w: float = 0.0,
        score_util_scale: float = 0.25,
        qadv_head: torch.nn.Module | None = None,
        opt_head: torch.nn.Module | None = None,
        opt_mix: float = 0.0,
        compile_model: bool = False,
    ):
        self.device = device
        self.dtype = dtype if device.type != "cpu" else torch.float32
        self.max_batch = max_batch
        self.is_loxias = getattr(model.cfg, "arch", "") == "loxias"
        self.d = model.cfg.d
        self.model = patch_mps_model(model.to(device=device, dtype=self.dtype).eval(), device)
        self._fwd_model = (
            torch.compile(self.model, dynamic=True)
            if (compile_model and self.is_loxias and device.type == "cuda")
            else self.model
        )
        self.score_util_w = float(score_util_w)
        self.score_util_scale = float(score_util_scale)
        self.qadv_head = qadv_head.to(device=device, dtype=torch.float32).eval() if qadv_head is not None else None
        self.opt_head = opt_head.to(device=device, dtype=torch.float32).eval() if opt_head is not None else None
        self.opt_mix = float(opt_mix)
        self.evals = 0
        self.gpu_s = 0.0
        # MPSGraph caches compiled Metal pipelines by exact batch shape; bucketing avoids ~15ms/call misses.
        # On Apple M5 MPS, fp16/bf16 corrupts non-pow2 and <128 batches (2..96, 192); pow2 >= 128 (+ B=1) are 100% clean!
        if device.type == "mps" and self.dtype in (torch.float16, torch.bfloat16):
            self._mps_buckets = (1, 128, 256, 512, 1024, 2048)
        else:
            self._mps_buckets = (1, 4, 8, 16, 32, 48, 64, 96, 128, 160, 192, 224, 256, 384, 512, 768, 1024, 1536, 2048)
        self._mps_pad_cache: dict[tuple[int, int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    @torch.inference_mode()
    def forward(
        self,
        ids: torch.Tensor,
        floats: torch.Tensor,
        legal: torch.Tensor,
        events: torch.Tensor | None = None,
        n_events: torch.Tensor | None = None,
        h: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Flat batch [B, ...] on device -> (logits_f32 [B, 9], v_f32 [B] in [-1, 1], h_new_f32 [B, d] | None)."""
        B = ids.shape[0]
        if B == 0:
            z_l = torch.zeros((0, 9), dtype=torch.float32, device=self.device)
            z_v = torch.zeros((0,), dtype=torch.float32, device=self.device)
            z_h = None if self.is_loxias else torch.zeros((0, self.d), dtype=torch.float32, device=self.device)
            return z_l, z_v, z_h

        t0 = time.perf_counter()
        if B <= self.max_batch:
            lg, vv, hn = self._chunk(ids, floats, legal, events, n_events, h)
        else:
            lgs, vvs, hns = [], [], []
            for s in range(0, B, self.max_batch):
                e = min(s + self.max_batch, B)
                l_i, v_i, h_i = self._chunk(
                    ids[s:e], floats[s:e], legal[s:e],
                    None if events is None else events[s:e],
                    None if n_events is None else n_events[s:e],
                    None if h is None else h[s:e],
                )
                lgs.append(l_i)
                vvs.append(v_i)
                if h_i is not None:
                    hns.append(h_i)
            lg = torch.cat(lgs, 0)
            vv = torch.cat(vvs, 0)
            hn = torch.cat(hns, 0) if hns else None
        self.evals += B
        self.gpu_s += time.perf_counter() - t0
        return lg, vv, hn

    @torch.inference_mode()
    def forward_with_qadv(
        self,
        ids: torch.Tensor,
        floats: torch.Tensor,
        legal: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """LoxiasModel forward returning `(logits, v_eff, q_adv)` if `qadv_head` is attached."""
        if self.qadv_head is None or not self.is_loxias:
            lg, v, _ = self.forward(ids, floats, legal)
            return lg, v, None
        fl = floats.to(device=self.device, dtype=self.dtype)
        ids_d = ids.to(self.device)
        leg_d = legal.to(self.device)
        lgs, vs, qas = [], [], []
        for s in range(0, ids_d.shape[0], self.max_batch):
            e = min(s + self.max_batch, ids_d.shape[0])
            lg_i, val_i, x_i = self.model(ids_d[s:e], fl[s:e], leg_d[s:e], features=True)
            v_i = self._value_with_margin(val_i, x_i)
            lg_i = self._mix_opt_logits(lg_i, leg_d[s:e], x_i)
            qa_i = self.qadv_head(x_i[:, self.model.VAL_IDX].float())
            lgs.append(lg_i.float())
            vs.append(v_i)
            qas.append(qa_i)
        self.evals += ids_d.shape[0]
        return torch.cat(lgs, 0), torch.cat(vs, 0), torch.cat(qas, 0)

    @torch.inference_mode()
    def forward_with_belief(
        self,
        ids: torch.Tensor,
        floats: torch.Tensor,
        legal: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        """Single LoxiasModel forward returning `(logits, v_eff, (sp_logits, mv_logits))` from final layer."""
        if not self.is_loxias or not hasattr(self.model, "belief_species"):
            lg, v, _ = self.forward(ids, floats, legal)
            return lg, v, None
        B = int(ids.shape[0])
        if B == 0:
            return (
                torch.zeros((0, 9), dtype=torch.float32, device=self.device),
                torch.zeros((0,), dtype=torch.float32, device=self.device),
                None,
            )
        t0 = time.perf_counter()
        lgs, vs, sps, mvs = [], [], [], []
        for s in range(0, B, self.max_batch):
            e = min(s + self.max_batch, B)
            ids_s, fl_s, leg_s = ids[s:e], floats[s:e], legal[s:e]
            b_orig = int(ids_s.shape[0])
            if self.device.type == "mps":
                ids_d, fl_d, leg_d, _ = self._mps_pad_inputs(ids_s, fl_s, leg_s)
            else:
                ids_d = ids_s.to(self.device)
                fl_d = fl_s.to(device=self.device, dtype=self.dtype)
                leg_d = leg_s.to(self.device)
            lg_i, val_i, x_i = self.model(ids_d, fl_d, leg_d, features=True)
            lg_i = self._mix_opt_logits(lg_i, leg_d, x_i)
            v_i = self._value_with_margin(val_i, x_i)
            sp_i = self.model.belief_species(x_i[:b_orig, 0]).float().cpu()
            mv_i = self.model.belief_moves(x_i[:b_orig, 12:18]).float().cpu()
            lgs.append(lg_i[:b_orig].float())
            vs.append(v_i[:b_orig])
            sps.append(sp_i)
            mvs.append(mv_i)
        self.evals += B
        self.gpu_s += time.perf_counter() - t0
        return torch.cat(lgs, 0), torch.cat(vs, 0), (torch.cat(sps, 0), torch.cat(mvs, 0))

    def _value_with_margin(self, value: torch.Tensor, x: torch.Tensor | None) -> torch.Tensor:
        pv = torch.softmax(value.float(), dim=-1)
        v = pv[:, 0] - pv[:, 1]
        if self.score_util_w > 0.0 and x is not None and hasattr(self.model, "katago_margin"):
            m_dtype = next(self.model.katago_margin.parameters()).dtype
            m = self.model.katago_margin(x[:, self.model.VAL_IDX].to(m_dtype)).float()
            margin = (0.5 * (m[:, 0] + m[:, 1])).clamp(-1.0, 1.0)
            v = (v + self.score_util_w * torch.tanh(margin / max(self.score_util_scale, 1e-4))).clamp(-1.0, 1.0)
        return v

    def _mix_opt_logits(self, logits: torch.Tensor, leg_d: torch.Tensor, x: torch.Tensor | None) -> torch.Tensor:
        if self.opt_mix <= 0.0 or self.opt_head is None or x is None:
            return logits
        opt_lg = self.opt_head(x.float()).masked_fill(leg_d == 0, float("-inf"))
        return (1.0 - self.opt_mix) * logits.float() + self.opt_mix * opt_lg

    def _mps_bucket(self, b: int) -> int:
        for bk in self._mps_buckets:
            if b <= bk:
                return bk
        return b

    def _mps_pad_inputs(
        self, ids: torch.Tensor, floats: torch.Tensor, legal: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        b = int(ids.shape[0])
        bk = self._mps_bucket(b)
        if bk == b:
            return (
                ids.to(self.device),
                floats.to(device=self.device, dtype=self.dtype),
                legal.to(self.device),
                b,
            )
        key = (bk, int(ids.shape[1]), int(floats.shape[1]))
        bufs = self._mps_pad_cache.get(key)
        if bufs is None:
            ids_b = torch.zeros((bk, ids.shape[1]), dtype=ids.dtype, device=self.device)
            fl_b = torch.zeros((bk, floats.shape[1]), dtype=self.dtype, device=self.device)
            leg_b = torch.ones((bk, legal.shape[1]), dtype=legal.dtype, device=self.device)
            bufs = (ids_b, fl_b, leg_b)
            self._mps_pad_cache[key] = bufs
        ids_b, fl_b, leg_b = bufs
        ids_b[:b].copy_(ids, non_blocking=False)
        fl_b[:b].copy_(floats.to(self.dtype), non_blocking=False)
        leg_b[:b].copy_(legal, non_blocking=False)
        return ids_b, fl_b, leg_b, b

    def _chunk(self, ids, floats, legal, events, n_events, h):
        need_feat = self.is_loxias and (
            (self.score_util_w > 0.0 and hasattr(self.model, "katago_margin"))
            or (self.opt_mix > 0.0 and self.opt_head is not None)
        )
        if self.is_loxias:
            b_orig = int(ids.shape[0])
            if self.device.type == "mps" and b_orig > 0:
                ids_d, fl, leg_d, _ = self._mps_pad_inputs(ids, floats, legal)
            else:
                nb = self.device.type == "cuda"
                fl = floats.to(device=self.device, dtype=self.dtype, non_blocking=nb)
                ids_d = ids.to(self.device, non_blocking=nb)
                leg_d = legal.to(self.device, non_blocking=nb)
            if need_feat:
                logits, value, x = self._fwd_model(ids_d, fl, leg_d, features=True)
                logits = self._mix_opt_logits(logits, leg_d, x)
                v = self._value_with_margin(value, x)
            else:
                logits, value = self._fwd_model(ids_d, fl, leg_d)
                v = self._value_with_margin(value, None)
            if logits.shape[0] != b_orig:
                logits = logits[:b_orig]
                v = v[:b_orig]
            hn = None
        else:
            fl = floats.to(device=self.device, dtype=self.dtype)
            ids_d = ids.to(self.device)
            leg_d = legal.to(self.device)
            ev, nev = trim_events(events.to(self.device), n_events.to(self.device))
            h_in = torch.zeros((ids.shape[0], self.d), dtype=self.dtype, device=self.device) if h is None else h.to(device=self.device, dtype=self.dtype)
            logits, value, hn = self.model.step(ids_d, fl, ev, nev, leg_d, h_in)
            hn = hn.float()
            v = self._value_with_margin(value, None)
        return logits.float(), v, hn


@dataclass
class ExItSearchConfig:
    mode: str = "expectimax"        # expectimax | nash | gumbel | beam2 | puct
    worlds: int = 2                 # W determinized worlds per searched decision
    dice: int = 1                   # S CRN dice seeds per (world, cell)
    k_own: int = 4                  # max own actions expanded at ply 1
    k_opp: int = 3                  # max opponent replies expanded at ply 1
    mass_own: float = 0.98          # cumulative prior mass cutoff for own actions
    mass_opp: float = 0.96          # cumulative prior mass cutoff for opponent replies
    opp_temp: float = 1.0           # opponent prior temperature (>1 broadens reply coverage)
    tau: float = 0.08               # KL regularization / inverse beta (MewsTruck beta=20 <-> tau=0.05)
    tau_opp: float | None = None    # opponent KL temp in Nash mode (None -> tau)
    preserve_tail: bool = True      # keep unsearched tail mass intact (MewsTruck trick)
    skip_prior: float = 0.95        # skip search when max_a p0(a) >= skip_prior (1.01 = search all unforced)
    whole_teams: bool = True        # whole-team pool determinization
    det: bool = True                # determinize hidden state (MUST be True for ExIt; False only for Phase-0 oracle diag)
    particles: bool = False         # zero-leak persistent per-game worlds + warm opp memory h_opp (recurrent models only)
    two_sided: bool = False         # average 0.5 * (V_own - V_opp) on simultaneous leaves
    resolve_faint: bool = False     # auto-advance 1-sided forced switch leaves to a clean full turn
    cont_steps: int = 0             # greedy policy continuation turns after ply 1 in expectimax/nash (0 = 1-ply)
    cont_blend: float = 1.0         # TD(lambda) decay for continuation plies (1.0 = final leaf only; <1.0 = multi-ply TD average, exact terminals never diluted)
    refine_top_k: int = 0           # if >0: Stage-2 Top-K deepening on close roots (gap < refine_margin) in expectimax/nash
    refine_margin: float = 0.08     # top1-top2 Stage-1 score gap threshold triggering Stage-2 deepening
    refine_dice: int = 2            # CRN dice rolls per Stage-2 cell
    refine_cont_steps: int = 1      # continuation steps in Stage-2 deepening
    # Gumbel options
    gumbel_sims: int = 16
    gumbel_m: int = 4
    gumbel_cscale: float = 0.1
    gumbel_rescale: bool = False
    # Beam-2 options
    beam_cells: int = 6             # top ply-1 cells per (root, world) refined to ply 2
    k2_own: int = 2                 # ply-2 own actions per beam cell
    k2_opp: int = 2                 # ply-2 opp actions per beam cell
    mass2: float = 0.95             # ply-2 cumulative prior mass cutoff
    beam2_inner: str = "expectimax" # expectimax | nash | prior_mean at ply 2
    beam2_root: str = "expectimax"  # expectimax | nash at ply 0
    beam2_tau_inner: float = 0.20   # softer inner tau at ply 2 to prevent 1-dice Winner's Curse
    # Batched PUCT options (values mapped to [0, 1] matching search_bigmodel w2-pw!)
    puct_sims: int = 32             # total simulations per world
    puct_batch: int = 4             # lockstep leaves per world per round
    puct_c: float = 1.4             # own PUCT exploration on [0, 1] value scale (w2-pw: 1.4)
    puct_c_opp: float = 1.4         # opp PUCT exploration on [0, 1] value scale (w2-pw: 1.4)
    puct_c_int: float = 0.0         # if >0: sharper PUCT exploration constant at internal nodes (depth >= 1)
    puct_fpu: float = 0.15          # KataGo dynamic FPU reduction: v - fpu * sqrt(visited_prior) (w2-pw: 0.15)
    puct_pw_c: float = 1.0          # chance progressive widening C: cap = ceil(C * (n_edge+1)^alpha) (0 = always new)
    puct_pw_root_c: float = 0.0     # if >0: separate progressive widening C at root (ply 0->1) vs internal puct_pw_c
    puct_pw_alpha: float = 0.45     # chance progressive widening alpha
    puct_root_rule: str = "prior_value"  # prior_value (w2-pw world-centered shrunk adv) | kl_nash (puctKlNash) | visits
    puct_value_scale: float = 50.0  # prior_value scale on [0, 1] advantage (w2-pw: 50.0)
    puct_root_shrink: float = 4.0   # prior_value shrinkage k in n/(n+k) (w2-pw: 4.0)
    puct_root_equal_worlds: bool = False  # per-world shrunk advantage (search_bigmodel aggregateRootEqual; fixes Simpson's paradox)
    puct_kl_tau: float = 0.02       # own KL anchor for puct_root_rule='kl_nash'
    puct_kl_tau_opp: float = 0.02   # opp KL anchor for puct_root_rule='kl_nash'
    puct_kl_prior_n: float = 2.0    # cell shrinkage pseudo-count toward row_base in puct_root_rule='kl_nash'
    puct_temp: float = 1.0          # policy softmax temperature (1.0 -> exact Boltzmann prior_value target)
    puct_max_depth: int = 24        # maximum search ply
    puct_opp_sample: bool = False   # sample opponent from prior instead of opp PUCT
    puct_opp_eps: float = 0.0       # uniform mixing floor on opponent prior inside PUCT: (1-eps)*q(T) + eps*Unif(legal)
    puct_dedup: bool = True         # deduplicate identical chance outcomes (c.existed -> instant re-descent, 0 GPU eval!)
    puct_lazy_opp: bool = True      # LAZY_PATH2: only eval opp policy when a node is actually re-expanded!
    puct_fuse_lazy_opp: bool = True # fuse lazy-opp hydrations with leaf evals into ONE GPU call per round (matching searchBatched)
    puct_adaptive_budget: bool = False  # scale down per-root sims on high-confidence turns (p0>=0.90: 50%, >=0.80: 75%)
    puct_select: str = "ucb"        # ucb (deterministic PUCT) | mmd (stochastic Simultaneous-Move MMDS!)
    puct_mmd_beta: float = 0.06     # network KL coeff for node MMD policy in puct_select='mmd' (on [0, 1] scale)
    puct_mmd_alpha: float = 0.008   # uniform magnet KL coeff for node MMD policy in puct_select='mmd'
    # 2-tier adaptive routing interpolating fast search <-> deep w2-pw PUCT
    puct_adaptive_prior: float = 0.0  # if >0: top1 < threshold -> full puct; [threshold, skip_prior) -> tier1
    puct_tier1: str = "exp_c1"        # exp_c1 (fast 2-ply matrix) | fast_puct (puct_fast_sims) | none (skip tier1)
    puct_fast_sims: int = 32          # sims per world for tier1 when puct_tier1=='fast_puct'
    # Ataraxos simultaneous-play search options (arXiv:2511.07312 adapted for simultaneous play + policy diversity)
    ata_root: str = "paired"        # paired (stratified opp pairing) | matrix (full k_own x k_opp) | iter (multi-round MMD)
    ata_solver: str = "mmd1"        # for matrix: mmd1 (Ataraxos 1-step) | mmd2 (2-sided 1-step) | mmd_eq (Magnet-QRE)
    ata_depth: int = 4              # total simultaneous plies including ply 0 (4 = ply 0 + 3 diverse rollout plies)
    ata_beta: float = 0.04          # reverse KL coeff to move network pi_theta (Ataraxos Eq. 7-8; Stratego: 0.02)
    ata_alpha: float = 0.004        # reverse KL coeff to uniform magnet rho (Ataraxos Eq. 7-8; Stratego: 0.002)
    ata_beta_opp: float | None = None   # opponent network KL in mmd2 / mmd_eq / iter (None -> ata_beta)
    ata_alpha_opp: float | None = None  # opponent magnet KL in mmd2 / mmd_eq / iter (None -> ata_alpha)
    ata_rounds: int = 3             # outer fresh-rollout MMD rounds in ata_root='iter'
    ata_eta: float = 15.0           # MMD step size per round in ata_root='iter'
    ata_eta_opp: float | None = None    # opp MMD step size per round in ata_root='iter' (None -> ata_eta)
    roll_temp: float = 1.0          # base stochastic sampling temp during rollouts (0 = greedy; 1.0 = self-play)
    roll_opp_temp: float | None = None  # optional separate opp rollout temp (None -> roll_temp)
    roll_temp_hi: float = 0.0       # if > roll_temp, stratify rollout temperatures linearly across [roll_temp, roll_temp_hi]
    roll_eps: float = 0.0           # uniform mixing floor during rollouts: (1-eps)*pi(T) + eps*Unif(legal)
    roll_opp_eps: float | None = None   # optional separate opp rollout eps (None -> roll_eps)
    roll_top_p: float = 1.0         # nucleus (top-p) cutoff during rollouts (<1.0 prunes low-prob blunder moves!)
    roll_noise: float = 0.0         # per-step Gaussian logit noise std during rollout sampling
    ata_root_opp_eps: float = 0.0   # uniform mixing floor for ply-0 opponent sampling in paired / iter
    ata_root_is_weight: bool = False  # importance-weight paired rollouts by q0(b)/q_samp(b)
    ata_val_mode: str = "leaf"      # leaf (exact Ataraxos V(s_D)) | tail (mean 2nd half) | all_post1 (mean ply 2..D) | td (TD-lambda return)
    ata_td_lambda: float = 0.7      # exponential lambda for ata_val_mode='td'
    ata_crn_rollout: bool = True    # share per-ply dice seeds across candidate root actions a
    ata_eb_shrink: float = 0.0      # Empirical-Bayes paired-SE shrinkage kappa: adv *= adv^2 / (adv^2 + kappa * SE^2)
    ata_halve_m: int = 2            # Stage-2 survivor count in ata_root='halve'
    ata_halve_d1: int = 3           # Stage-1 screening rollout depth in ata_root='halve'
    ata_halve_s1: int = 2           # Stage-1 CRN rollout replicates per world in ata_root='halve'
    ata_halve_solver: str = "mmd_mix"  # Stage-2 equilibrium matrix solver in ata_root='halve'
    belief_world_w: float = 0.0     # Loxias belief-head log-likelihood temperature for weighting W determinized worlds (0=uniform)
    belief_oversample: int = 1      # oversample factor M = W * belief_oversample; keep top W distinct worlds by belief score
    belief_logodds: bool = False    # score worlds with exact Bernoulli log-odds (captures absent-species/move penalties!)
    belief_final_layer: bool = False  # use final-layer belief heads (layer 8) instead of layer-3 mid_bel
    solve_1v1_budget: int = 0       # if >0, solve 1v1 roots exactly in Zig via pkrl_solve_1v1_nodes (0 GPU evals, zero-leak)
    puct_early_stop: bool = False   # stop converged PUCT roots early once top action is uncatchable & decisive
    puct_switch_penalty: float = 0.0  # optional backup penalty for own switches (a >= 4; Zig w2-pw used 0.01)
    puct_root_crn: bool = False     # share k-th chance RNG seed across own actions a at root (cuts ply-1 dice variance!)
    # Progressive Deepening (mode='pdeep'): iterative branch pruning + multi-ply simultaneous resolution
    pdeep_depth: int = 3            # max lookahead depth (2 or 3 plies)
    pdeep_s1: int = 2               # CRN dice rolls per (w, a, b) cell at ply 1
    pdeep_s2: int = 1               # ply-1 dice children deepened per surviving (w, a, b) cell into ply 2
    pdeep_keep_own: int = 2         # max surviving own actions after ply-1 pruning
    pdeep_keep_opp: int = 3         # max surviving opp replies per world after ply-1 pruning
    pdeep_margin1: float = 0.16     # ply-1 pruning gap on [-1, 1] scale (discard branches worse than best - margin1)
    pdeep_margin2: float = 0.10     # ply-2 gap triggering depth-3 resolution on razor-close turns
    pdeep_k2_own: int = 2           # max own moves expanded at ply 2
    pdeep_k2_opp: int = 2           # max opp moves expanded at ply 2
    pdeep_k3_own: int = 2           # max own moves expanded at ply 3
    pdeep_k3_opp: int = 2           # max opp moves expanded at ply 3
    pdeep_pv3_cells: int = 2        # top ply-2 PV cells expanded into ply 3 per surviving ply-1 node
    pdeep_margin3: float = 0.05     # ply-3 gap triggering depth-4 PV resolution on razor-close turns
    pdeep_pv4_cells: int = 1        # top ply-3 PV cells expanded into ply 4 per surviving ply-2 PV node
    pdeep_k4_own: int = 2           # max own moves expanded at ply 4
    pdeep_k4_opp: int = 2           # max opp moves expanded at ply 4
    pdeep_ata_roll_plies: int = 0   # if >0: run D extra Ataraxos diverse-opponent TD rollouts from deepest pdeep leaves!
    pdeep_puct_w: float = 0.50      # in mode='pdeep_puct': blend weight on focused PUCT vs Stage-1/2 pdeep advantage
    pdeep_lazy_s_fine: int = 0      # if >0: Coarse-to-Fine Lazy Chance upgrade (+S_fine CRN rolls) + 1-step guard + leaf cache!
    pdeep_lazy_delta: float = 0.12  # Pass-2 near-support margin delta on [-1, 1] scale (0.12 = 6% win prob)
    pdeep_exp_slot: bool = False    # add 1 Gumbel-sampled exploratory candidate slot outside top k_own (catches policy blind spots!)
    pdeep_lam: float = 0.70         # TD-blend weight of deeper value vs shallower heuristic (1.0 = pure deep backup)
    pdeep_root_solver: str = "minimax_blend"  # minimax_blend | qre_blend | nash | mmd_mix | prior_value | expectimax
    pdeep_inner_solver: str = "minimax_blend" # minimax_blend | qre_blend | nash | mmd_mix | expectimax | prior_mean
    pdeep_minimax_alpha: float = 0.35  # worst-case opp reply weight in minimax_blend: (1-a)*E_q0[M] + a*min_b M
    pdeep_tau_inner: float = 0.12   # inner KL anchor for ply 2 & ply 3 solvers
    pdeep_world_cvar: float = 0.0   # risk-averse world aggregation weight on worst half of worlds (0 = uniform mean)
    # Variance-reduction, KataGo, Regret-Transfer, and Simultaneous Gumbel extensions (Sections 3-5)
    eb_shrink: float = 0.0          # Empirical-Bayes paired-SE shrinkage kappa for expectimax / nash / gumbel_eq
    dice_adaptive: int = 0          # if > dice (>=2): add up to dice_adaptive CRN dice rolls on cells w/ std > dice_var_thresh
    dice_var_thresh: float = 0.12   # leaf std threshold triggering extra adaptive CRN dice rolls
    puct_forced_k: float = 0.0      # KataGo forced playouts coeff k at root: n_forced = floor(sqrt(k * P(a) * totN))
    puct_prune_target: bool = False # KataGo policy target pruning (strips excess forced exploration visits from sub-best moves)
    gumbel_opp_mode: str = "nash"   # opponent model inside gumbel_eq: 'nash' | 'expectimax'
    score_util_w: float = 0.0       # KataGo margin score utility weight added to non-terminal v_eff
    score_util_scale: float = 0.25  # tanh scale on average HP/alive margin in [-1, 1]
    regret_warm_w: float = 0.0      # Simultaneous AlphaZero regret transfer weight adding qadv_head into root prior logits


class BatchedExItSearcher:
    """Vectorized GPU-batched ExIt teacher over N concurrent root decisions."""

    def __init__(self, runner: ModelRunner, cfg: ExItSearchConfig, seed: int = 0):
        self.runner = runner
        self.cfg = cfg
        self.device = runner.device
        self.gen = torch.Generator().manual_seed(seed * 7919 + 17)
        self.tree_cap = 0
        self._tree_env = None
        self._p_seeds: torch.Tensor | None = None
        self._p_h_opp: torch.Tensor | None = None
        self._p_q0: torch.Tensor | None = None
        self._p_leg: torch.Tensor | None = None
        self._p_valid: torch.Tensor | None = None
        self._last_world_w: torch.Tensor | None = None
        self._root_belief: tuple[torch.Tensor, torch.Tensor] | None = None
        self.reset_stats()

    @torch.no_grad()
    def update_particles(self, env, o: dict, cand_rows: torch.Tensor) -> None:
        """Zero-leak persistent per-game world particles + warm opponent memory h_opp (recurrent models only).
        Called once per env step on all active (unfinished) candidate rows; never reads live opponent obs or priv_*."""
        if not self.cfg.particles or cand_rows.numel() == 0:
            return
        R = int(o["valid"].shape[0])
        W = self.cfg.worlds
        dev = self.device
        if self._p_seeds is None or self._p_seeds.shape[0] != R or self._p_seeds.shape[1] != W:
            self._p_seeds = nonzero_seeds((R, W), self.gen)
            self._p_h_opp = None if self.runner.is_loxias else torch.zeros((R, W, self.runner.d), dtype=torch.float32, device=dev)
            self._p_q0 = torch.zeros((R, W, 9), dtype=torch.float32, device=dev)
            self._p_q0[..., 0] = 1.0
            self._p_leg = torch.zeros((R, W, 9), dtype=torch.bool, device=dev)
            self._p_leg[..., 0] = True
            self._p_valid = torch.zeros((R, W), dtype=torch.bool, device=dev)

        rc = cand_rows.cpu()
        rc_o = rc.to(o["first"].device)
        first = o["first"][rc_o].bool().cpu()
        if bool(first.any()):
            fr = rc[first]
            self._p_seeds[fr] = nonzero_seeds((int(fr.numel()), W), self.gen)
            if self._p_h_opp is not None:
                self._p_h_opp[fr.to(dev)] = 0.0

        N = int(rc.numel())
        env.set_team_det(self.cfg.whole_teams)
        self._ensure_tree(env, N * W + 256)
        rids = torch.arange(N * W, dtype=torch.int32)
        games = (rc // 2).repeat_interleave(W).to(torch.int32)
        me = (rc % 2).repeat_interleave(W).to(torch.uint8)
        dets = self._p_seeds[rc].reshape(-1) if self.cfg.det else torch.zeros(N * W, dtype=torch.int64)
        ob = self._tree_root_copy(env, rids, games, dets, me)

        opp_side = (1 - me).long()
        opp_r = 2 * torch.arange(N * W) + opp_side
        ov = ob["valid"][opp_r].bool()
        opp_leg = ob["legal"][opp_r].bool().clone()
        opp_leg[~ov] = False
        opp_leg[~ov, 0] = True

        q0_new = opp_leg.float() / opp_leg.float().sum(-1, keepdim=True).clamp_min(1.0)
        q0_new = q0_new.to(dev)
        h_prev = None if self._p_h_opp is None else self._p_h_opp[rc.to(dev)].reshape(N * W, self.runner.d)

        idx = torch.nonzero(ov).reshape(-1)
        if idx.numel() > 0:
            if not self.runner.is_loxias:
                # Only attach reversed public events when our own row is valid on this step (strictly public)
                own_v = o["valid"][rc_o].bool().cpu().repeat_interleave(W)
                rev_ev = reverse_public_events(o["events"][rc_o].cpu()).repeat_interleave(W, 0)
                rev_nev = o["n_events"][rc_o].cpu().repeat_interleave(W, 0)
                rev_nev = torch.where(own_v, rev_nev, torch.zeros_like(rev_nev))
                ob["events"][opp_r] = rev_ev
                ob["n_events"][opp_r] = rev_nev
            h_in = None if h_prev is None else h_prev[idx.to(dev)]
            lg, _, hn = self._eval_rows(ob, opp_r[idx], h_in)
            leg_i = opp_leg[idx].to(dev)
            if self.cfg.opp_temp != 1.0 and self.cfg.opp_temp > 0:
                lg = lg / self.cfg.opp_temp
            probs_i = torch.softmax(lg.masked_fill(~leg_i, float("-inf")), dim=-1).nan_to_num(0.0)
            if self.cfg.mode == "puct" and self.cfg.puct_opp_eps > 0.0:
                unif_i = leg_i.float() / leg_i.float().sum(-1, keepdim=True).clamp_min(1.0)
                eps_o = float(self.cfg.puct_opp_eps)
                probs_i = (1.0 - eps_o) * probs_i + eps_o * unif_i
            forced_i = ob["forced"][opp_r[idx]].bool().to(dev)
            probs_i = torch.where(forced_i[:, None], leg_i.float() / leg_i.float().sum(-1, keepdim=True).clamp_min(1.0), probs_i)
            q0_new[idx.to(dev)] = probs_i
            if h_prev is not None and hn is not None:
                h_prev = h_prev.clone()
                h_prev[idx.to(dev)] = hn

        rc_d = rc.to(dev)
        self._p_q0[rc_d] = q0_new.view(N, W, 9)
        self._p_leg[rc_d] = opp_leg.to(dev).view(N, W, 9)
        self._p_valid[rc_d] = ov.to(dev).view(N, W)
        if self._p_h_opp is not None and h_prev is not None:
            self._p_h_opp[rc_d] = h_prev.view(N, W, self.runner.d)

    def reset_stats(self) -> None:
        self.stats = {
            "total_decisions": 0,
            "searched_decisions": 0,
            "skipped_decisions": 0,
            "evals": 0,
            "tree_steps": 0,
            "kl_sum": 0.0,
            "ent_pi_sum": 0.0,
            "ent_sr_sum": 0.0,
            "argmax_flips": 0,
            "search_s": 0.0,
            "env_s": 0.0,
            "gpu_s": 0.0,
            "solve_s": 0.0,
        }

    def _ensure_tree(self, env, need: int) -> None:
        if self._tree_env is not env:
            self.tree_cap = 0
            self._tree_env = env
        if need > self.tree_cap:
            cap = max(need + 2048, int(self.tree_cap * 1.5) + 2048)
            env.tree_reserve(cap)
            self.tree_cap = cap

    def _estimate_tree_need(self, N: int) -> int:
        c = self.cfg
        os_extra = N * c.worlds * max(0, int(c.belief_oversample) - 1)
        max_s = max(c.dice, c.dice_adaptive) if c.dice_adaptive > c.dice else c.dice
        if c.mode in ("expectimax", "nash"):
            # roots + ply-1 children + continuation plies + worst-case resolve_faint (plus adaptive extra rolls / Stage-2 refine)
            cells = c.worlds * c.k_own * c.k_opp * max_s
            mult = (1 + c.cont_steps) + (1 if c.resolve_faint else 0)
            ref_need = 0
            if c.refine_top_k > 0:
                ref_cells = c.worlds * min(c.refine_top_k, c.k_own) * c.k_opp * max(1, c.refine_dice)
                ref_need = N * ref_cells * (1 + max(0, c.refine_cont_steps) + (1 if c.resolve_faint else 0))
            return os_extra + N * (c.worlds + cells * mult) + ref_need + 256
        if c.mode == "gumbel":
            return os_extra + N * c.gumbel_sims * (c.gumbel_m + 2) * (2 if c.resolve_faint else 1) + 256
        if c.mode == "gumbel_eq":
            cells = c.worlds * min(c.gumbel_m, 9) * c.k_opp * max_s
            mult = (1 + c.cont_steps) + (1 if c.resolve_faint else 0)
            return os_extra + N * (c.worlds + 2 * cells * mult) + 256
        if c.mode == "beam2":
            c1 = c.worlds * c.k_own * c.k_opp
            c2 = c.worlds * c.beam_cells * c.k2_own * c.k2_opp
            return os_extra + N * (c.worlds + c1 + c2) + 256
        if c.mode in ("pdeep", "pdeep_puct"):
            s1 = max(1, c.pdeep_s1)
            s2 = max(1, min(c.pdeep_s2, s1))
            ko_eff = min(9, c.k_own + (1 if c.pdeep_exp_slot else 0))
            c1 = c.worlds * ko_eff * c.k_opp * (s1 + max(0, int(c.pdeep_lazy_s_fine)))
            n_b2 = c.worlds * c.pdeep_keep_own * c.pdeep_keep_opp * s2
            c2 = n_b2 * c.pdeep_k2_own * c.pdeep_k2_opp
            c3 = (n_b2 * c.pdeep_pv3_cells * c.pdeep_k3_own * c.pdeep_k3_opp) if c.pdeep_depth >= 3 else 0
            c4 = (n_b2 * c.pdeep_pv3_cells * c.pdeep_pv4_cells * c.pdeep_k4_own * c.pdeep_k4_opp) if c.pdeep_depth >= 4 else 0
            roll_bank = (2 * max(c2, c3, c4)) if c.pdeep_ata_roll_plies > 0 else 0
            need_pd = os_extra + N * (c.worlds + c1 + c2 + c3 + c4 + roll_bank) + 256
            if c.mode == "pdeep_puct":
                need_p = os_extra + N * c.worlds * (c.puct_sims + 2 * c.puct_batch + 4) + 256
                return max(need_pd, need_p)
            return need_pd
        if c.mode == "puct":
            need_p = os_extra + N * c.worlds * (c.puct_sims + 2 * c.puct_batch + 4) + 256
            if c.puct_adaptive_prior > 0.0:
                if c.puct_tier1 == "exp_c1":
                    cells = c.worlds * c.k_own * c.k_opp * max_s
                    need_e = os_extra + N * (c.worlds + cells * (1 + max(1, c.cont_steps) + (1 if c.resolve_faint else 0))) + 256
                    return max(need_p, need_e)
                if c.puct_tier1 == "ataraxos":
                    m_max = c.worlds * max(c.k_own * c.dice, c.k_own * c.k_opp * c.dice)
                    return max(need_p, os_extra + N * (c.worlds + 3 * m_max) + 256)
            return need_p
        if c.mode == "ataraxos":
            if c.ata_root == "matrix":
                m_max = c.worlds * c.k_own * c.k_opp * c.dice
            elif c.ata_root == "halve":
                m_max = c.worlds * max(c.k_own * max(1, c.ata_halve_s1), min(c.ata_halve_m, c.k_own) * c.k_opp * c.dice)
            else:
                m_max = c.worlds * c.k_own * c.dice
            banks = 3 if c.resolve_faint else 2
            return os_extra + N * (c.worlds + banks * m_max) + 256
        return os_extra + N * 128 + 256

    def _tree_root_copy(self, env, node_ids, games, dets, det_for) -> dict:
        t0 = time.perf_counter()
        raw = env.tree_root(node_ids, games, dets, det_for)
        self.stats["env_s"] += time.perf_counter() - t0
        keys = ("valid", "forced", "ids", "floats", "legal") if self.runner.is_loxias else ("valid", "forced", "ids", "floats", "legal", "events", "n_events")
        return {k: raw[k].clone() for k in keys}

    def _tree_step_copy(self, env, parents, children, a1, a2, seeds, copy: bool = True) -> dict:
        t0 = time.perf_counter()
        raw = env.tree_step(parents, children, a1, a2, seeds)
        self.stats["env_s"] += time.perf_counter() - t0
        self.stats["tree_steps"] += int(parents.numel())
        keys = ("valid", "forced", "ids", "floats", "legal", "ended", "outcome") if self.runner.is_loxias else ("valid", "forced", "ids", "floats", "legal", "events", "n_events", "ended", "outcome")
        return {k: raw[k].clone() for k in keys} if copy else {k: raw[k] for k in keys}

    def _eval_rows(self, ob: dict, row_idx: torch.Tensor, h: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Evaluate selected rows of a CPU tree obs dict on GPU; returns (logits [M, 9], v [M], h_new)."""
        if row_idx.numel() == 0:
            return (
                torch.zeros((0, 9), dtype=torch.float32, device=self.device),
                torch.zeros((0,), dtype=torch.float32, device=self.device),
                None if self.runner.is_loxias else torch.zeros((0, self.runner.d), dtype=torch.float32, device=self.device),
            )
        leg = ob["legal"][row_idx].clone()
        leg[leg.sum(-1) == 0, 0] = 1
        ev0, g0 = self.runner.evals, self.runner.gpu_s
        lg, vv, hn = self.runner.forward(
            ob["ids"][row_idx], ob["floats"][row_idx], leg,
            None if self.runner.is_loxias else ob["events"][row_idx],
            None if self.runner.is_loxias else ob["n_events"][row_idx],
            h,
        )
        self.stats["evals"] += self.runner.evals - ev0
        self.stats["gpu_s"] += self.runner.gpu_s - g0
        return lg, vv, hn

    def _eval_leaves(
        self,
        env,
        ob: dict,
        child_ids: torch.Tensor,
        me_cpu: torch.Tensor,
        h_own: torch.Tensor | None,
        h_opp: torch.Tensor | None,
        next_free_node: int,
        resolve_faint: bool,
        two_sided: bool,
    ) -> tuple[torch.Tensor, int]:
        """Value `M` tree_step children from player `me_cpu[j]`'s perspective. Returns (val [M] on device, new_free_node)."""
        M = int(me_cpu.numel())
        if M == 0:
            return torch.zeros((0,), dtype=torch.float32, device=self.device), next_free_node
        ended = ob["ended"].bool()  # [M] CPU
        outcome = ob["outcome"].float()  # [M] CPU (P1's side)
        own_r = 2 * torch.arange(M) + me_cpu
        opp_r = 2 * torch.arange(M) + (1 - me_cpu)
        v_own = ob["valid"][own_r].bool()
        v_opp = ob["valid"][opp_r].bool()

        # Optional forced-switch follow-through: when exactly ONE player has a decision (post-KO replacement),
        # advance 1 micro-step with the model's greedy replacement so every leaf is valued at a clean full turn.
        if resolve_faint:
            one_sided = (~ended) & (v_own ^ v_opp)
            if bool(one_sided.any()):
                os_idx = torch.nonzero(one_sided).reshape(-1)  # CPU indices into M
                os_is_own = v_own[os_idx]
                os_rows = torch.where(os_is_own, own_r[os_idx], opp_r[os_idx])
                h_os = None
                if not self.runner.is_loxias:
                    h_os = torch.where(
                        os_is_own.to(self.device)[:, None],
                        h_own[os_idx.to(self.device)],
                        h_opp[os_idx.to(self.device)],
                    )
                lg_os, _, hn_os = self._eval_rows(ob, os_rows, h_os)
                leg_os = ob["legal"][os_rows].bool().to(self.device)
                rep_act = lg_os.masked_fill(~leg_os, float("-inf")).argmax(-1).to(torch.uint8).cpu()
                # Build P1/P2 actions (only the acting player's slot matters; the waiting player's slot is ignored)
                me_os = me_cpu[os_idx]
                act_p = torch.where(os_is_own, me_os, 1 - me_os)
                a1 = torch.where(act_p == 0, rep_act, torch.zeros_like(rep_act))
                a2 = torch.where(act_p == 1, rep_act, torch.zeros_like(rep_act))
                K_os = int(os_idx.numel())
                assert next_free_node + K_os <= self.tree_cap, f"tree overflow in resolve_faint: {next_free_node}+{K_os} > {self.tree_cap}"
                c2 = torch.arange(next_free_node, next_free_node + K_os, dtype=torch.int32)
                next_free_node += K_os
                s2 = nonzero_seeds((K_os,), self.gen)
                ob2 = self._tree_step_copy(env, child_ids[os_idx], c2, a1, a2, s2)
                # Patch ob at os_idx with ob2 results and advance h for the player who just acted
                ended = ended.clone()
                outcome = outcome.clone()
                v_own = v_own.clone()
                v_opp = v_opp.clone()
                ended[os_idx] = ob2["ended"].bool()
                outcome[os_idx] = ob2["outcome"].float()
                own_r2 = 2 * torch.arange(K_os) + me_os
                opp_r2 = 2 * torch.arange(K_os) + (1 - me_os)
                v_own[os_idx] = ob2["valid"][own_r2].bool()
                v_opp[os_idx] = ob2["valid"][opp_r2].bool()
                rf_fields = ("ids", "floats", "legal") if self.runner.is_loxias else ("ids", "floats", "legal", "events", "n_events")
                for k_field in rf_fields:
                    ob[k_field][own_r[os_idx]] = ob2[k_field][own_r2]
                    ob[k_field][opp_r[os_idx]] = ob2[k_field][opp_r2]
                if not self.runner.is_loxias and hn_os is not None:
                    h_own = h_own.clone()
                    h_opp = h_opp.clone()
                    os_dev = os_idx.to(self.device)
                    is_own_d = os_is_own.to(self.device)
                    h_own[os_dev] = torch.where(is_own_d[:, None], hn_os, h_own[os_dev])
                    h_opp[os_dev] = torch.where(is_own_d[:, None], h_opp[os_dev], hn_os)

        val = torch.where(me_cpu == 0, outcome, -outcome).to(self.device)
        need_own = (~ended) & v_own
        need_opp = (~ended) & (v_opp if two_sided else (~v_own & v_opp))

        val_own = torch.zeros(M, dtype=torch.float32, device=self.device)
        if bool(need_own.any()):
            ix = torch.nonzero(need_own).reshape(-1)
            h_in = None if (self.runner.is_loxias or h_own is None) else h_own[ix.to(self.device)]
            _, vv, _ = self._eval_rows(ob, own_r[ix], h_in)
            val_own[ix.to(self.device)] = vv

        val_opp = torch.zeros(M, dtype=torch.float32, device=self.device)
        if bool(need_opp.any()):
            ix = torch.nonzero(need_opp).reshape(-1)
            h_in = None if (self.runner.is_loxias or h_opp is None) else h_opp[ix.to(self.device)]
            _, vv, _ = self._eval_rows(ob, opp_r[ix], h_in)
            val_opp[ix.to(self.device)] = -vv

        ended_d = ended.to(self.device)
        no_d = need_own.to(self.device)
        np_d = need_opp.to(self.device)
        both = no_d & np_d
        leaf_v = torch.where(both, 0.5 * (val_own + val_opp), torch.where(no_d, val_own, torch.where(np_d, val_opp, torch.zeros_like(val))))
        val = torch.where(ended_d, val, leaf_v)
        return val, next_free_node

    @torch.no_grad()
    def _compute_world_loglik(
        self, o: dict, srows_cpu: torch.Tensor, opp_det_ids_cpu: torch.Tensor, M: int
    ) -> torch.Tensor | None:
        """Zero-leak per-world belief log-likelihood [N, M] from LoxiasModel public belief heads."""
        N = int(srows_cpu.numel())
        if (
            not self.runner.is_loxias
            or not hasattr(self.runner.model, "belief_species")
            or (not self.cfg.belief_final_layer and not getattr(self.runner.model.cfg, "belief_input", False))
        ):
            return None
        srows_o = srows_cpu.to(o["ids"].device)
        ids_root = o["ids"][srows_o]
        if self._root_belief is not None and self._root_belief[0].shape[0] == N:
            sp_logits, mv_logits = self._root_belief
        else:
            fl_root = o["floats"][srows_o]
            leg_root = o["legal"][srows_o]
            if self.cfg.belief_final_layer:
                ev0, g0 = self.runner.evals, self.runner.gpu_s
                _, _, bel = self.runner.forward_with_belief(ids_root, fl_root, leg_root)
                self.stats["evals"] += self.runner.evals - ev0
                self.stats["gpu_s"] += self.runner.gpu_s - g0
                if bel is None:
                    return None
                sp_logits, mv_logits = bel
            else:
                t0 = time.perf_counter()
                _, _, mid_bel = self.runner.model(
                    ids_root.to(self.device),
                    fl_root.to(device=self.device, dtype=self.runner.dtype),
                    leg_root.to(self.device),
                    return_belief=True,
                )
                self.stats["gpu_s"] += time.perf_counter() - t0
                self.stats["evals"] += N
                if mid_bel is None:
                    return None
                sp_logits, mv_logits = mid_bel[0].float().cpu(), mid_bel[1].float().cpu()

        # Exact Bernoulli log-odds (logit_i = log(p_i/(1-p_i))) automatically accounts for absent-species/move
        # negative log-likelihood up to a world-independent constant! Clamp extreme logits for robustness.
        if self.cfg.belief_logodds:
            sp_table = sp_logits.float().cpu().clamp(-8.0, 8.0)     # [N, n_sp]
            mv_table = mv_logits.float().cpu().clamp(-8.0, 8.0)     # [N, 6, n_mv]
        else:
            sp_table = F.logsigmoid(sp_logits.float()).cpu()        # [N, n_sp]
            mv_table = F.logsigmoid(mv_logits.float()).cpu()        # [N, 6, n_mv]
        n_sp = sp_table.shape[1]
        n_mv = mv_table.shape[2]

        pub_ids = ids_root.long().cpu()
        pub_opp_sp = pub_ids[:, 36:42]                              # [N, 6]
        pub_opp_mv = pub_ids[:, 48:72].view(N, 6, 4)                # [N, 6, 4]
        det_ids = opp_det_ids_cpu.long().cpu().view(N, M, -1)
        det_sp = det_ids[..., 0:6]                                  # [N, M, 6]
        det_mv = det_ids[..., 12:36].view(N, M, 6, 4)               # [N, M, 6, 4]

        is_rev_sp = (det_sp.unsqueeze(-1) == pub_opp_sp[:, None, None, :]).any(dim=-1)
        unrev_sp_mask = (det_sp > 0) & (det_sp < n_sp) & (~is_rev_sp)
        sp_scores = sp_table.gather(1, det_sp.clamp(0, n_sp - 1).view(N, M * 6)).view(N, M, 6)

        match_slot = (det_sp[:, :, :, None] == pub_opp_sp[:, None, None, :]) & (det_sp[:, :, :, None] > 0)
        has_slot = match_slot.any(dim=-1)
        pub_slot = match_slot.float().argmax(dim=-1)                # [N, M, 6]
        pub_mv_aligned = pub_opp_mv.unsqueeze(1).expand(N, M, 6, 4).gather(2, pub_slot.unsqueeze(-1).expand(N, M, 6, 4))
        is_rev_mv = (det_mv.unsqueeze(-1) == pub_mv_aligned.unsqueeze(-2)).any(dim=-1)
        unrev_mv_mask = has_slot.unsqueeze(-1) & (det_mv > 0) & (det_mv < n_mv) & (~is_rev_mv)
        mv_scores = (
            mv_table.unsqueeze(1).expand(N, M, 6, n_mv)
            .gather(2, pub_slot.unsqueeze(-1).expand(N, M, 6, n_mv))
            .gather(3, det_mv.clamp(0, n_mv - 1))
        )

        num = (sp_scores * unrev_sp_mask.float()).sum(dim=-1) + (mv_scores * unrev_mv_mask.float()).sum(dim=(-2, -1))
        den = (unrev_sp_mask.float().sum(dim=-1) + unrev_mv_mask.float().sum(dim=(-2, -1))).clamp_min(1.0)
        return num / den

    @torch.no_grad()
    def _compute_world_weights(self, o: dict, srows_cpu: torch.Tensor, opp_det_ids_cpu: torch.Tensor, W: int) -> torch.Tensor:
        """Zero-leak tempered importance weights [N, W] over determinized worlds from LoxiasModel public belief heads."""
        N = int(srows_cpu.numel())
        unif = torch.full((N, W), 1.0 / float(max(1, W)), dtype=torch.float32)
        if self.cfg.belief_world_w <= 0.0 or W <= 1:
            return unif
        ll = self._compute_world_loglik(o, srows_cpu, opp_det_ids_cpu, W)
        if ll is None:
            return unif
        dl = (ll - ll.mean(dim=-1, keepdim=True)).clamp(-10.0, 10.0)
        w_raw = torch.softmax(float(self.cfg.belief_world_w) * dl, dim=-1)
        return 0.15 * unif + 0.85 * w_raw

    def _init_worlds(
        self, env, o: dict, srows: torch.Tensor, W: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor, int]:
        return _drain_gen(self._init_worlds_gen(env, o, srows, W))

    def _init_worlds_gen(
        self, env, o: dict, srows: torch.Tensor, W: int
    ):
        """Generator version of _init_worlds: yields the Zig tree_root callable for CPU/GPU lane overlap."""
        N = int(srows.numel())
        need_tree = self._estimate_tree_need(N)
        srows_cpu = srows.cpu()
        use_particles = self.cfg.particles and (self._p_seeds is not None) and (self._p_seeds.shape[1] == W)
        os_k = int(self.cfg.belief_oversample) if (
            self.cfg.det and (not use_particles) and self.cfg.belief_world_w > 0.0
            and int(self.cfg.belief_oversample) > 1 and self.runner.is_loxias
            and hasattr(self.runner.model, "belief_species")
        ) else 1
        M = W * os_k
        cand_ids = torch.arange(N * M, dtype=torch.int32)
        games = (srows_cpu // 2).repeat_interleave(M).to(torch.int32)
        me = (srows_cpu % 2).repeat_interleave(M).to(torch.uint8)
        if not self.cfg.det:
            dets_all = torch.zeros((N, M), dtype=torch.int64)
        elif use_particles:
            dets_all = self._p_seeds[srows_cpu].clone()
        else:
            dets_all = nonzero_seeds((N, M), self.gen)
        dets_flat = dets_all.reshape(-1)

        def _zig_root():
            env.set_team_det(self.cfg.whole_teams)
            # Pre-reserve full upper-bound node budget BEFORE tree_root (tree_reserve frees prior nodes!)
            self._ensure_tree(env, need_tree)
            return self._tree_root_copy(env, cand_ids, games, dets_flat, me)

        ob = yield _zig_root
        opp_side = (1 - me).long()
        opp_r_all = 2 * torch.arange(N * M) + opp_side

        if os_k > 1:
            ll_all = self._compute_world_loglik(o, srows_cpu, ob["ids"][opp_r_all], M)
            if ll_all is not None:
                # Select top W distinct high-likelihood worlds per root (deduplicating identical opponent teams!)
                det_ids_np = ob["ids"][opp_r_all].view(N, M, -1)[:, :, 0:36].numpy()
                ll_np = ll_all.numpy()
                chosen = torch.zeros((N, W), dtype=torch.long)
                chosen_ll = torch.zeros((N, W), dtype=torch.float32)
                for r in range(N):
                    order = ll_np[r].argsort()[::-1]
                    seen_keys: set[bytes] = set()
                    picked: list[int] = []
                    fallback: list[int] = []
                    for m_idx in order:
                        k_b = det_ids_np[r, int(m_idx)].tobytes()
                        if k_b not in seen_keys:
                            seen_keys.add(k_b)
                            picked.append(int(m_idx))
                            if len(picked) == W:
                                break
                        else:
                            fallback.append(int(m_idx))
                    while len(picked) < W:
                        picked.append(fallback.pop(0) if fallback else int(order[len(picked) % M]))
                    for w_i, m_idx in enumerate(picked):
                        chosen[r, w_i] = m_idx
                        chosen_ll[r, w_i] = float(ll_np[r, m_idx])
                flat_sel = (torch.arange(N).unsqueeze(1) * M + chosen).reshape(-1)
                root_ids = cand_ids[flat_sel]
                dets = dets_all.gather(1, chosen)
                opp_r = opp_r_all[flat_sel]
                unif = torch.full((N, W), 1.0 / float(max(1, W)), dtype=torch.float32)
                dl = (chosen_ll - chosen_ll.mean(dim=-1, keepdim=True)).clamp(-10.0, 10.0)
                w_raw = torch.softmax(float(self.cfg.belief_world_w) * dl, dim=-1)
                self._last_world_w = 0.15 * unif + 0.85 * w_raw
            else:
                flat_sel = (torch.arange(N).unsqueeze(1) * M + torch.arange(W).unsqueeze(0)).reshape(-1)
                root_ids = cand_ids[flat_sel]
                dets = dets_all[:, :W]
                opp_r = opp_r_all[flat_sel]
                self._last_world_w = torch.full((N, W), 1.0 / float(max(1, W)), dtype=torch.float32)
            next_free = N * M
        else:
            root_ids = cand_ids
            dets = dets_all
            opp_r = opp_r_all
            self._last_world_w = self._compute_world_weights(o, srows_cpu, ob["ids"][opp_r], W)
            next_free = N * W

        if use_particles:
            sd = srows_cpu.to(self.device)
            q0 = self._p_q0[sd].clone()
            opp_leg_d = self._p_leg[sd].clone()
            h_opp = None if self._p_h_opp is None else self._p_h_opp[sd].clone()
            return root_ids.view(N, W), q0, opp_leg_d, h_opp, dets, next_free

        # Hypothetical opponent row in each determinized world (strictly from det copy!)
        ov = ob["valid"][opp_r].bool()
        opp_leg = ob["legal"][opp_r].bool().clone()
        opp_leg[~ov] = False
        opp_leg[~ov, 0] = True  # dummy legal slot when opponent has no decision (e.g. our forced switch)

        q0 = opp_leg.float() / opp_leg.float().sum(-1, keepdim=True).clamp_min(1.0)
        q0 = q0.to(self.device)
        h_opp = None if self.runner.is_loxias else torch.zeros((N * W, self.runner.d), dtype=torch.float32, device=self.device)

        idx = torch.nonzero(ov).reshape(-1)
        if idx.numel() > 0:
            # Attach reversed public events from OUR own observation (never opponent's live row!)
            if not self.runner.is_loxias:
                rev_ev = reverse_public_events(o["events"][srows_cpu if o["events"].device.type == "cpu" else srows].cpu()).repeat_interleave(W, 0)
                rev_nev = o["n_events"][srows_cpu if o["n_events"].device.type == "cpu" else srows].cpu().repeat_interleave(W, 0)
                ob["events"][opp_r] = rev_ev
                ob["n_events"][opp_r] = rev_nev
            lg, _, hn = self._eval_rows(ob, opp_r[idx], None)
            leg_i = opp_leg[idx].to(self.device)
            if self.cfg.opp_temp != 1.0 and self.cfg.opp_temp > 0:
                lg = lg / self.cfg.opp_temp
            probs_i = torch.softmax(lg.masked_fill(~leg_i, float("-inf")), dim=-1).nan_to_num(0.0)
            if self.cfg.mode == "puct" and self.cfg.puct_opp_eps > 0.0:
                unif_i = leg_i.float() / leg_i.float().sum(-1, keepdim=True).clamp_min(1.0)
                eps_o = float(self.cfg.puct_opp_eps)
                probs_i = (1.0 - eps_o) * probs_i + eps_o * unif_i
            forced_i = ob["forced"][opp_r[idx]].bool().to(self.device)
            # If opponent is forced (1 legal move), probs_i is already one-hot on that legal move
            probs_i = torch.where(forced_i[:, None], leg_i.float() / leg_i.float().sum(-1, keepdim=True).clamp_min(1.0), probs_i)
            q0[idx.to(self.device)] = probs_i
            if h_opp is not None and hn is not None:
                h_opp[idx.to(self.device)] = hn

        q0 = q0.view(N, W, 9)
        opp_leg_d = opp_leg.to(self.device).view(N, W, 9)
        if h_opp is not None:
            h_opp = h_opp.view(N, W, self.runner.d)
        return root_ids.view(N, W), q0, opp_leg_d, h_opp, dets, next_free

    def _solve_1v1_roots(
        self, env, o: dict, srows: torch.Tensor, s_leg: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return _drain_gen(self._solve_1v1_roots_gen(env, o, srows, s_leg))

    def _solve_1v1_roots_gen(
        self, env, o: dict, srows: torch.Tensor, s_leg: torch.Tensor
    ):
        """Zero-leak exact 1v1 Nash root solver (generator yielding Zig calls for CPU/GPU overlap)."""
        N = int(srows.numel())
        dev = self.device
        solved_m = torch.zeros(N, dtype=torch.bool, device=dev)
        pol_out = torch.zeros((N, 9), dtype=torch.float32, device=dev)
        q_out = torch.zeros((N, 9), dtype=torch.float32, device=dev)
        val_out = torch.zeros(N, dtype=torch.float32, device=dev)
        if self.cfg.solve_1v1_budget <= 0 or N == 0:
            return solved_m, pol_out, q_out, val_out

        # Fast zero-leak public 1v1 check from own floats (no Zig call if no 1v1 positions)
        from model import split_floats
        srows_cpu = srows.cpu()
        sf = split_floats(o["floats"][srows_cpu.to(o["floats"].device)].cpu())
        own_alive = (sf["own"][..., 0] > 0.0).sum(dim=-1)
        opp_fainted = ((sf["opp"][..., 0] > 0.5) & (sf["opp"][..., 1] <= 0.0)).sum(dim=-1)
        cand_1v1 = torch.nonzero((own_alive == 1) & (opp_fainted == 5)).reshape(-1)
        if cand_1v1.numel() == 0:
            return solved_m, pol_out, q_out, val_out

        W = max(1, int(self.cfg.worlds))
        K = int(cand_1v1.numel())
        sub_rows = srows_cpu[cand_1v1]
        os_k = int(self.cfg.belief_oversample) if (
            self.cfg.det and self.cfg.belief_world_w > 0.0 and int(self.cfg.belief_oversample) > 1
            and self.runner.is_loxias and hasattr(self.runner.model, "belief_species")
        ) else 1
        M = W * os_k
        cand_ids = torch.arange(K * M, dtype=torch.int32)
        games = (sub_rows // 2).repeat_interleave(M).to(torch.int32)
        me = (sub_rows % 2).repeat_interleave(M).to(torch.uint8)
        dets = nonzero_seeds((K, M), self.gen) if self.cfg.det else torch.zeros((K, M), dtype=torch.int64)
        dets_flat = dets.reshape(-1)

        def _zig_1v1_root():
            env.set_team_det(self.cfg.whole_teams)
            self._ensure_tree(env, K * M + 256)
            return self._tree_root_copy(env, cand_ids, games, dets_flat, me)

        ob = yield _zig_1v1_root
        opp_r_all = 2 * torch.arange(K * M) + (1 - me).long()

        # Reuse root belief slice if present
        old_rb = self._root_belief
        if old_rb is not None:
            self._root_belief = (old_rb[0][cand_1v1], old_rb[1][cand_1v1])
        try:
            if os_k > 1:
                ll_all = self._compute_world_loglik(o, sub_rows, ob["ids"][opp_r_all], M)
                if ll_all is not None:
                    top_idx = ll_all.topk(W, dim=-1).indices
                    flat_sel = (torch.arange(K).unsqueeze(1) * M + top_idx).reshape(-1)
                    rids = cand_ids[flat_sel]
                    chosen_ll = ll_all.gather(1, top_idx)
                    dl = (chosen_ll - chosen_ll.mean(dim=-1, keepdim=True)).clamp(-10.0, 10.0)
                    unif = torch.full((K, W), 1.0 / float(W), dtype=torch.float32)
                    ww = 0.15 * unif + 0.85 * torch.softmax(float(self.cfg.belief_world_w) * dl, dim=-1)
                else:
                    rids = cand_ids[: K * W]
                    ww = torch.full((K, W), 1.0 / float(W), dtype=torch.float32)
            else:
                rids = cand_ids
                ww = self._compute_world_weights(o, sub_rows, ob["ids"][opp_r_all], W)
        finally:
            self._root_belief = old_rb

        sides = (sub_rows % 2).repeat_interleave(W).to(torch.uint8)
        seeds = nonzero_seeds((K * W,), self.gen)
        budget = self.cfg.solve_1v1_budget

        def _zig_1v1_solve():
            ts = time.perf_counter()
            res = env.solve_1v1_nodes(rids, sides, seeds, budget)
            self.stats["solve_s"] += time.perf_counter() - ts
            return res

        slv, vals_w, pol_w, q_w = yield _zig_1v1_solve
        slv_kw = slv.view(K, W)
        vals_kw = vals_w.view(K, W)
        pol_kw = pol_w.view(K, W, 9)
        q_kw = q_w.view(K, W, 9)

        for k_i in range(K):
            if not bool(slv_kw[k_i].any()):
                continue
            r_idx = int(cand_1v1[k_i])
            w_mask = slv_kw[k_i].float() * ww[k_i]
            w_norm = w_mask / w_mask.sum().clamp_min(1e-12)
            p_agg = (pol_kw[k_i] * w_norm[:, None]).sum(dim=0)
            q_agg = (q_kw[k_i] * w_norm[:, None]).sum(dim=0)
            v_agg = float((vals_kw[k_i] * w_norm).sum())
            leg_r = s_leg[r_idx].cpu()
            p_agg = p_agg * leg_r.float()
            if float(p_agg.sum()) > 1e-6:
                p_agg = p_agg / p_agg.sum()
                solved_m[r_idx] = True
                pol_out[r_idx] = p_agg.to(dev)
                q_out[r_idx] = (2.0 * q_agg - 1.0).clamp(-1.0, 1.0).to(dev)
                val_out[r_idx] = max(-1.0, min(1.0, 2.0 * v_agg - 1.0))
                self.stats["solved_1v1"] = self.stats.get("solved_1v1", 0) + 1
        return solved_m, pol_out, q_out, val_out

    @torch.no_grad()
    def search(
        self,
        env,
        o: dict,
        rows: torch.Tensor,
        logits: torch.Tensor,
        value: torch.Tensor,
        h_after: torch.Tensor | None = None,
        q_adv_hint: torch.Tensor | None = None,
        root_belief: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> dict:
        """Search a batch of valid root rows.
        rows [B] (dev or cpu), logits [B, 9] (dev), value [B] (dev, P(win)-P(loss)), h_after [B, d] | None (dev).
        Returns dict with policy [B, 9], q [B, 9], value [B], kl [B], searched [B] (bool)."""
        return _drain_gen(self.search_gen(env, o, rows, logits, value, h_after, q_adv_hint, root_belief))

    def search_gen(
        self,
        env,
        o: dict,
        rows: torch.Tensor,
        logits: torch.Tensor,
        value: torch.Tensor,
        h_after: torch.Tensor | None = None,
        q_adv_hint: torch.Tensor | None = None,
        root_belief: tuple[torch.Tensor, torch.Tensor] | None = None,
    ):
        """Generator version of search(): yields Zig CPU callables so 2-lane collectors overlap Zig with GPU."""
        with torch.no_grad():
            t0 = time.perf_counter()
            B = int(rows.numel())
            dev = self.device
            rows_idx = rows.to(o["legal"].device)
            legal = o["legal"][rows_idx].bool().to(dev)
            forced = o["forced"][rows_idx].bool().to(dev)
            lg = logits.float().masked_fill(~legal, float("-inf"))
            p0 = torch.softmax(lg, dim=-1).nan_to_num(0.0)
            p0 = normalize_masked(p0, legal, floor=1e-12)
            n_legal = legal.sum(-1)
            top1 = p0.max(-1).values

            do_search = (~forced) & (n_legal >= 2) & (top1 < self.cfg.skip_prior)
            self.stats["total_decisions"] += B
            n_s = int(do_search.sum())
            self.stats["searched_decisions"] += n_s
            self.stats["skipped_decisions"] += B - n_s

            policy = p0.clone()
            q_out = value[:, None].expand(B, 9).clone()
            val_out = value.clone()
            kl_out = torch.zeros(B, dtype=torch.float32, device=dev)

            if n_s > 0:
                s_idx = torch.nonzero(do_search).reshape(-1)
                srows = rows[s_idx.to(rows.device)]
                s_lg = lg[s_idx]
                s_p0 = p0[s_idx]
                s_leg = legal[s_idx]
                s_val = value[s_idx]
                s_h = None if h_after is None else h_after[s_idx]
                s_rb_all = None
                if root_belief is not None:
                    s_idx_cpu = s_idx.cpu()
                    s_rb_all = (root_belief[0][s_idx_cpu], root_belief[1][s_idx_cpu])
                self._root_belief = s_rb_all

                spol = s_p0.clone()
                sq = s_val[:, None].expand(s_p0.shape[0], 9).clone()
                sval = s_val.clone()

                # Optional zero-leak exact 1v1 endgame Nash solver (0 GPU evals on 1v1 roots!)
                rem_mask = torch.ones(n_s, dtype=torch.bool, device=dev)
                if self.cfg.solve_1v1_budget > 0:
                    slv_m, slv_p, slv_q, slv_v = yield from self._solve_1v1_roots_gen(env, o, srows, s_leg)
                    if bool(slv_m.any()):
                        spol[slv_m] = slv_p[slv_m]
                        sq[slv_m] = slv_q[slv_m]
                        sval[slv_m] = slv_v[slv_m]
                        rem_mask = ~slv_m

                if bool(rem_mask.any()):
                    rem_idx = torch.nonzero(rem_mask).reshape(-1)
                    if int(rem_idx.numel()) == n_s:
                        r_rows, r_lg, r_p0, r_leg, r_val, r_h = srows, s_lg, s_p0, s_leg, s_val, s_h
                        r_qadv = None if q_adv_hint is None else q_adv_hint[s_idx]
                        self._root_belief = s_rb_all
                    else:
                        r_rows = srows[rem_idx.to(srows.device)]
                        r_lg, r_p0, r_leg, r_val = s_lg[rem_idx], s_p0[rem_idx], s_leg[rem_idx], s_val[rem_idx]
                        r_h = None if s_h is None else s_h[rem_idx]
                        r_qadv = None if q_adv_hint is None else q_adv_hint[s_idx[rem_idx]]
                        if s_rb_all is not None:
                            ri_cpu = rem_idx.cpu()
                            self._root_belief = (s_rb_all[0][ri_cpu], s_rb_all[1][ri_cpu])

                    # Optional Regret-Transfer warm-start (Simultaneous AlphaZero, arXiv:2512.12486)
                    r_lg_w, r_p0_w = r_lg, r_p0
                    if self.cfg.regret_warm_w > 0.0 and r_qadv is not None:
                        r_lg_w = (r_lg + self.cfg.regret_warm_w * r_qadv.to(dev)).masked_fill(~r_leg, float("-inf"))
                        r_p0_w = normalize_masked(torch.softmax(r_lg_w, dim=-1).nan_to_num(0.0), r_leg, floor=1e-12)

                    mode = self.cfg.mode
                    if mode in ("expectimax", "nash"):
                        mpol, mq, mval = self._search_1ply_matrix(env, o, r_rows, r_p0_w, r_leg, r_h, mode=mode)
                    elif mode == "gumbel":
                        mpol, mq, mval = self._search_gumbel(env, o, r_rows, r_lg_w, r_p0_w, r_leg, r_val, r_h)
                    elif mode == "gumbel_eq":
                        mpol, mq, mval = self._search_gumbel_eq(env, o, r_rows, r_lg_w, r_p0_w, r_leg, r_val, r_h)
                    elif mode == "beam2":
                        mpol, mq, mval = self._search_beam2(env, o, r_rows, r_p0_w, r_leg, r_h)
                    elif mode == "pdeep":
                        mpol, mq, mval = yield from self._search_pdeep_gen(env, o, r_rows, r_p0_w, r_leg, r_h)
                    elif mode == "pdeep_puct":
                        mpol, mq, mval = self._search_pdeep_puct(env, o, r_rows, r_p0_w, r_leg, r_val, r_h)
                    elif mode == "puct":
                        if c_ap := self.cfg.puct_adaptive_prior:
                            r_top1 = r_p0.max(-1).values
                            hard_m = r_top1 < c_ap
                            easy_m = ~hard_m
                            mpol = r_p0.clone()
                            mq = r_val[:, None].expand(r_p0.shape[0], 9).clone()
                            mval = r_val.clone()
                            rb_cur = self._root_belief
                            if bool(hard_m.any()):
                                hi = torch.nonzero(hard_m).reshape(-1)
                                if rb_cur is not None:
                                    hi_c = hi.cpu()
                                    self._root_belief = (rb_cur[0][hi_c], rb_cur[1][hi_c])
                                hp, hq, hv = self._search_puct(
                                    env, o, r_rows[hi.to(r_rows.device)], r_p0_w[hi], r_leg[hi], r_val[hi],
                                    None if r_h is None else r_h[hi],
                                )
                                mpol[hi], mq[hi], mval[hi] = hp, hq, hv
                            if bool(easy_m.any()) and self.cfg.puct_tier1 != "none":
                                ei = torch.nonzero(easy_m).reshape(-1)
                                erows = r_rows[ei.to(r_rows.device)]
                                eh = None if r_h is None else r_h[ei]
                                if rb_cur is not None:
                                    ei_c = ei.cpu()
                                    self._root_belief = (rb_cur[0][ei_c], rb_cur[1][ei_c])
                                if self.cfg.puct_tier1 == "fast_puct":
                                    old_sims = self.cfg.puct_sims
                                    self.cfg.puct_sims = self.cfg.puct_fast_sims
                                    try:
                                        ep, eq, ev = self._search_puct(env, o, erows, r_p0_w[ei], r_leg[ei], r_val[ei], eh)
                                    finally:
                                        self.cfg.puct_sims = old_sims
                                elif self.cfg.puct_tier1 == "ataraxos":
                                    ep, eq, ev = self._search_ataraxos(env, o, erows, r_p0_w[ei], r_leg[ei], eh)
                                else:
                                    old_cs = self.cfg.cont_steps
                                    self.cfg.cont_steps = max(1, old_cs)
                                    try:
                                        ep, eq, ev = self._search_1ply_matrix(env, o, erows, r_p0_w[ei], r_leg[ei], eh, mode="expectimax")
                                    finally:
                                        self.cfg.cont_steps = old_cs
                                mpol[ei], mq[ei], mval[ei] = ep, eq, ev
                        else:
                            mpol, mq, mval = self._search_puct(env, o, r_rows, r_p0_w, r_leg, r_val, r_h)
                    elif mode == "ataraxos":
                        mpol, mq, mval = self._search_ataraxos(env, o, r_rows, r_p0_w, r_leg, r_h)
                    else:
                        raise ValueError(f"Unknown ExIt search mode: {mode!r}")

                    if int(rem_idx.numel()) == n_s:
                        spol, sq, sval = mpol, mq, mval
                    else:
                        spol[rem_idx], sq[rem_idx], sval[rem_idx] = mpol, mq, mval
                self._root_belief = None

                spol = normalize_masked(spol, s_leg, floor=1e-12)
                kl_s = (spol * (spol.clamp_min(1e-30).log() - s_p0.clamp_min(1e-30).log())).masked_fill(~s_leg, 0.0).sum(-1)
                ent_pi = -(s_p0 * s_p0.clamp_min(1e-30).log()).masked_fill(~s_leg, 0.0).sum(-1)
                ent_sr = -(spol * spol.clamp_min(1e-30).log()).masked_fill(~s_leg, 0.0).sum(-1)
                flips = (spol.argmax(-1) != s_p0.argmax(-1)).sum()

                policy[s_idx] = spol
                q_out[s_idx] = sq
                val_out[s_idx] = sval
                kl_out[s_idx] = kl_s
                self.stats["kl_sum"] += float(kl_s.sum())
                self.stats["ent_pi_sum"] += float(ent_pi.sum())
                self.stats["ent_sr_sum"] += float(ent_sr.sum())
                self.stats["argmax_flips"] += int(flips)

            self.stats["search_s"] += time.perf_counter() - t0
            return {"policy": policy, "q": q_out, "value": val_out, "kl": kl_out, "searched": do_search}

    def _merge_tail_policy(self, solved_x: torch.Tensor, p0: torch.Tensor, own_mask: torch.Tensor) -> torch.Tensor:
        """Preserve original probability mass on unsearched tail actions (MewsTruck trick)."""
        if not self.cfg.preserve_tail:
            return solved_x
        kept_mass = (p0 * own_mask.float()).sum(-1, keepdim=True).clamp(0.0, 1.0)
        return torch.where(own_mask, solved_x * kept_mass, p0)

    def _eval_cells_cont(
        self,
        env,
        parents: torch.Tensor,
        a1: torch.Tensor,
        a2: torch.Tensor,
        d_seeds: torch.Tensor,
        me_c: torch.Tensor,
        h_own_j: torch.Tensor | None,
        h_opp_j: torch.Tensor | None,
        ir_c: torch.Tensor,
        iw_c: torch.Tensor,
        ik_c: torch.Tensor,
        N: int,
        W: int,
        S: int,
        next_node: int,
    ) -> tuple[torch.Tensor, int]:
        """Evaluate M_tot `(world, a, b, dice)` cells with `cfg.cont_steps` greedy continuation and return `(vals [M_tot] on dev, next_node)`."""
        c = self.cfg
        dev = self.device
        M_tot = int(parents.numel())
        if M_tot == 0:
            return torch.zeros(0, dtype=torch.float32, device=dev), next_node
        assert next_node + M_tot <= self.tree_cap, f"tree overflow in cells: {next_node}+{M_tot} > {self.tree_cap}"
        child_ids = torch.arange(next_node, next_node + M_tot, dtype=torch.int32)
        next_node += M_tot
        ob = self._tree_step_copy(env, parents, child_ids, a1, a2, d_seeds, copy=False)

        if c.cont_steps > 0:
            vals = torch.zeros(M_tot, dtype=torch.float32, device=dev)
            td_num = torch.zeros(M_tot, dtype=torch.float32, device=dev)
            td_den = torch.zeros(M_tot, dtype=torch.float32, device=dev)
            term_reached = torch.zeros(M_tot, dtype=torch.bool, device=dev)
            ended0 = ob["ended"].bool()
            out0 = ob["outcome"].float()
            term0 = torch.where(me_c == 0, out0, -out0).to(dev)
            end0_d = ended0.to(dev)
            vals[end0_d] = term0[end0_d]
            term_reached[end0_d] = True
            # Multi-ply TD(lambda) weights: when cont_steps == 1, w0 = 1-b, w1 = b (exact backward compat with cont_blend!)
            # When cont_steps >= 2 and cont_blend < 1.0, geometric weights w_k = (cont_blend)^k across all plies 0..cont_steps.
            use_td = c.cont_blend < 1.0
            td_lam = float(c.cont_blend)

            act_map = torch.nonzero(~ended0).reshape(-1)
            loc = act_map
            cur_ids = child_ids[act_map]
            cur_ob = ob
            cur_me = me_c[act_map]
            cur_ho = None if h_own_j is None else h_own_j[act_map.to(dev)]
            cur_hp = None if h_opp_j is None else h_opp_j[act_map.to(dev)]
            cur_ir = ir_c[act_map]
            cur_iw = iw_c[act_map]
            cur_ik = ik_c[act_map]

            for cs in range(c.cont_steps):
                K_act = int(act_map.numel())
                if K_act == 0:
                    break
                own_r = 2 * loc + cur_me
                opp_r = 2 * loc + (1 - cur_me)
                v_o = cur_ob["valid"][own_r].bool()
                v_p = cur_ob["valid"][opp_r].bool()
                act_o = torch.zeros(K_act, dtype=torch.uint8)
                act_p = torch.zeros(K_act, dtype=torch.uint8)
                val_o_cs = torch.zeros(K_act, dtype=torch.float32, device=dev)
                val_p_cs = torch.zeros(K_act, dtype=torch.float32, device=dev)

                ix_o = torch.nonzero(v_o).reshape(-1)
                ix_p = torch.nonzero(v_p).reshape(-1)
                no_k, np_k = int(ix_o.numel()), int(ix_p.numel())
                if no_k + np_k > 0:
                    all_rows = torch.cat([own_r[ix_o], opp_r[ix_p]], 0)
                    if cur_ho is None:
                        h_cat = None
                    else:
                        h_parts = []
                        if no_k > 0:
                            h_parts.append(cur_ho[ix_o.to(dev)])
                        if np_k > 0:
                            h_parts.append(cur_hp[ix_p.to(dev)])
                        h_cat = torch.cat(h_parts, 0)
                    lg_all, v_all, hn_all = self._eval_rows(cur_ob, all_rows, h_cat)
                    leg_all = cur_ob["legal"][all_rows].bool().to(dev)
                    act_all = lg_all.masked_fill(~leg_all, float("-inf")).argmax(-1).to(torch.uint8).cpu()
                    if no_k > 0:
                        ix_od = ix_o.to(dev)
                        act_o[ix_o] = act_all[:no_k]
                        val_o_cs[ix_od] = v_all[:no_k]
                        if cur_ho is not None and hn_all is not None:
                            cur_ho = cur_ho.clone()
                            cur_ho[ix_od] = hn_all[:no_k]
                    if np_k > 0:
                        ix_pd = ix_p.to(dev)
                        act_p[ix_p] = act_all[no_k:]
                        val_p_cs[ix_pd] = -v_all[no_k:]
                        if cur_hp is not None and hn_all is not None:
                            cur_hp = cur_hp.clone()
                            cur_hp[ix_pd] = hn_all[no_k:]

                if use_td:
                    vo_d, vp_d = v_o.to(dev), v_p.to(dev)
                    v_cs = torch.where(
                        vo_d & vp_d,
                        0.5 * (val_o_cs + val_p_cs) if c.two_sided else val_o_cs,
                        torch.where(vo_d, val_o_cs, val_p_cs),
                    )
                    w_cs = (1.0 - td_lam) if c.cont_steps == 1 else (td_lam ** cs)
                    am_d = act_map.to(dev)
                    td_num[am_d] += w_cs * v_cs
                    td_den[am_d] += w_cs

                a1_s = torch.where(cur_me == 0, act_o, act_p)
                a2_s = torch.where(cur_me == 1, act_o, act_p)
                d_cs = nonzero_seeds((N, W, S), self.gen)[cur_ir, cur_iw, cur_ik]
                assert next_node + K_act <= self.tree_cap, f"tree overflow in cont step {cs}: {next_node}+{K_act} > {self.tree_cap}"
                c_next = torch.arange(next_node, next_node + K_act, dtype=torch.int32)
                next_node += K_act
                cur_ob = self._tree_step_copy(env, cur_ids, c_next, a1_s, a2_s, d_cs, copy=False)

                end_n = cur_ob["ended"].bool()
                if bool(end_n.any()):
                    e_ix = torch.nonzero(end_n).reshape(-1)
                    out_n = cur_ob["outcome"][e_ix].float()
                    tv = torch.where(cur_me[e_ix] == 0, out_n, -out_n).to(dev)
                    e_am = act_map[e_ix].to(dev)
                    vals[e_am] = tv
                    term_reached[e_am] = True
                keep = torch.nonzero(~end_n).reshape(-1)
                if keep.numel() == 0:
                    act_map = act_map[:0]
                    break
                act_map = act_map[keep]
                loc = keep
                cur_ids = c_next[keep]
                cur_me = cur_me[keep]
                cur_ir = cur_ir[keep]
                cur_iw = cur_iw[keep]
                cur_ik = cur_ik[keep]
                if cur_ho is not None:
                    cur_ho = cur_ho[keep.to(dev)]
                if cur_hp is not None:
                    cur_hp = cur_hp[keep.to(dev)]

            if act_map.numel() > 0:
                if int(loc.numel()) == int(cur_ob["ended"].shape[0]):
                    fin_ob = cur_ob
                else:
                    r_keep = torch.stack([2 * loc, 2 * loc + 1], dim=1).reshape(-1)
                    M_cur = int(cur_ob["ended"].shape[0])
                    fin_ob = {k: (v[r_keep] if v.shape[0] == 2 * M_cur else v[loc]) for k, v in cur_ob.items()}
                v_fin, next_node = self._eval_leaves(
                    env, fin_ob, cur_ids, cur_me, cur_ho, cur_hp, next_node, c.resolve_faint, c.two_sided,
                )
                am_d = act_map.to(dev)
                vals[am_d] = v_fin
                if use_td:
                    w_fin = td_lam if c.cont_steps == 1 else (td_lam ** c.cont_steps)
                    td_num[am_d] += w_fin * v_fin
                    td_den[am_d] += w_fin
            if use_td:
                td_avg = td_num / td_den.clamp_min(1e-8)
                # Preserve exact terminal checkmates/outcomes at ANY continuation ply without critic dilution!
                vals = torch.where(term_reached, vals, td_avg)
            self.stats["depth_sum"] = self.stats.get("depth_sum", 0) + M_tot * (1 + c.cont_steps)
            self.stats["depth_cnt"] = self.stats.get("depth_cnt", 0) + M_tot
        else:
            vals, next_node = self._eval_leaves(
                env, ob, child_ids, me_c, h_own_j, h_opp_j, next_node, c.resolve_faint, c.two_sided,
            )
        return vals, next_node

    def _search_1ply_matrix(
        self, env, o: dict, srows: torch.Tensor, p0: torch.Tensor, own_leg: torch.Tensor,
        h_own: torch.Tensor | None, *, mode: str,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        c = self.cfg
        N, W, S = int(srows.numel()), c.worlds, c.dice
        dev = self.device
        root_ids, q0, opp_leg, h_opp, _, next_node = self._init_worlds(env, o, srows, W)

        # Build sparse cell indices on CPU (zero MPS syncs on tiny [N, W, 9, 9] masks!)
        p0_c, own_leg_c = p0.cpu(), own_leg.cpu()
        q0_c, opp_leg_c = q0.cpu(), opp_leg.cpu()
        own_mask_c = select_support(p0_c, own_leg_c, c.k_own, c.mass_own)        # [N, 9] CPU
        opp_mask_c = select_support(q0_c, opp_leg_c, c.k_opp, c.mass_opp)        # [N, W, 9] CPU
        cells_c = own_mask_c[:, None, :, None] & opp_mask_c[:, :, None, :]       # [N, W, 9, 9] CPU
        ir_c0, iw_c0, ia_c0, ib_c0 = torch.nonzero(cells_c, as_tuple=True)
        C = int(ir_c0.numel())
        dice = nonzero_seeds((N, W, S), self.gen)                                # [N, W, S] CPU
        ir_c = ir_c0.repeat_interleave(S)
        iw_c = iw_c0.repeat_interleave(S)
        ia_c = ia_c0.repeat_interleave(S).to(torch.uint8)
        ib_c = ib_c0.repeat_interleave(S).to(torch.uint8)
        ik_c = torch.arange(S).repeat(C)

        parents = root_ids[ir_c, iw_c]
        me_c = (srows.cpu()[ir_c] % 2).long()
        a1 = torch.where(me_c == 0, ia_c, ib_c)
        a2 = torch.where(me_c == 1, ia_c, ib_c)
        d_seeds = dice[ir_c, iw_c, ik_c]
        ir_d, iw_d = ir_c.to(dev), iw_c.to(dev)
        h_own_j = None if h_own is None else h_own[ir_d]
        h_opp_j = None if h_opp is None else h_opp[ir_d, iw_d]

        vals, next_node = self._eval_cells_cont(
            env, parents, a1, a2, d_seeds, me_c, h_own_j, h_opp_j,
            ir_c, iw_c, ik_c, N, W, S, next_node,
        )

        vals_cs = vals.cpu().view(C, S)
        cell_means = vals_cs.mean(-1)

        # Adaptive multi-dice variance allocation: spend extra CRN rolls only on high-variance cells
        if c.dice_adaptive > S and S >= 2 and C > 0:
            spread = vals_cs.std(dim=-1, unbiased=False)
            hi_c = torch.nonzero(spread > c.dice_var_thresh).reshape(-1)
            if hi_c.numel() > 0:
                S_ext = c.dice_adaptive - S
                C_hi = int(hi_c.numel())
                ir_h0, iw_h0, ia_h0, ib_h0 = ir_c0[hi_c], iw_c0[hi_c], ia_c0[hi_c], ib_c0[hi_c]
                dice_ext = nonzero_seeds((N, W, S_ext), self.gen)
                ir_e = ir_h0.repeat_interleave(S_ext)
                iw_e = iw_h0.repeat_interleave(S_ext)
                ia_e = ia_h0.repeat_interleave(S_ext).to(torch.uint8)
                ib_e = ib_h0.repeat_interleave(S_ext).to(torch.uint8)
                ik_e = torch.arange(S_ext).repeat(C_hi)
                me_e = (srows.cpu()[ir_e] % 2).long()
                a1_e = torch.where(me_e == 0, ia_e, ib_e)
                a2_e = torch.where(me_e == 1, ia_e, ib_e)
                ir_ed, iw_ed = ir_e.to(dev), iw_e.to(dev)
                ho_e = None if h_own is None else h_own[ir_ed]
                hp_e = None if h_opp is None else h_opp[ir_ed, iw_ed]
                vals_e, next_node = self._eval_cells_cont(
                    env, root_ids[ir_e, iw_e], a1_e, a2_e, dice_ext[ir_e, iw_e, ik_e],
                    me_e, ho_e, hp_e, ir_e, iw_e, ik_e, N, W, S_ext, next_node,
                )
                sum_all = vals_cs[hi_c].sum(-1) + vals_e.cpu().view(C_hi, S_ext).sum(-1)
                cell_means[hi_c] = sum_all / float(c.dice_adaptive)

        if c.eb_shrink > 0.0 and W * S >= 2:
            M_r = torch.zeros((N, W, S, 9, 9), dtype=torch.float32)
            M_r[ir_c0, iw_c0, :, ia_c0, ib_c0] = vals_cs
            M_mat = apply_eb_shrinkage(M_r, p0_c, q0_c, own_mask_c, opp_mask_c, c.eb_shrink, world_w=self._last_world_w)
            if c.dice_adaptive > S:
                M_raw = torch.zeros((N, W, 9, 9), dtype=torch.float32)
                M_raw[ir_c0, iw_c0, ia_c0, ib_c0] = cell_means
                # Apply shrinkage ratio computed on initial S rolls to the adaptive means cleanly
                M_mat_raw = M_r.mean(dim=2)
                diff = M_mat - M_mat_raw
                M_mat = M_raw + diff
        else:
            M_mat = torch.zeros((N, W, 9, 9), dtype=torch.float32)
            M_mat[ir_c0, iw_c0, ia_c0, ib_c0] = cell_means

        # Optional Stage-2 Top-K Deepening on close roots: spend extra CRN dice + deeper TD continuation ONLY on top-K competing moves!
        if c.refine_top_k > 0 and N > 0:
            ww_c = self._last_world_w if self._last_world_w is not None else torch.full((N, W), 1.0 / float(max(1, W)))
            q_opp_n = normalize_masked(q0_c, opp_mask_c, floor=1e-12)
            # Stage-1 expected value per own action [N, 9]
            q_s1 = (torch.einsum("nwab,nwb->nwa", M_mat, q_opp_n) * ww_c.unsqueeze(-1)).sum(dim=1)
            sc_s1 = (q_s1 + float(c.tau) * p0_c.clamp_min(1e-12).log()).masked_fill(~own_mask_c, -1e9)
            top2_v, top2_a = torch.topk(sc_s1, k=min(max(2, int(c.refine_top_k)), 9), dim=-1)
            has2 = own_mask_c.sum(dim=-1) >= 2
            close_r = has2 & ((top2_v[:, 0] - top2_v[:, 1]) < float(c.refine_margin))
            if bool(close_r.any()):
                ref_own_mask = torch.zeros_like(own_mask_c)
                k_ref = min(int(c.refine_top_k), 9)
                for r_i in torch.nonzero(close_r).reshape(-1).tolist():
                    for j_k in range(k_ref):
                        a_k = int(top2_a[r_i, j_k])
                        if bool(own_mask_c[r_i, a_k]):
                            ref_own_mask[r_i, a_k] = True
                cells_r = ref_own_mask[:, None, :, None] & opp_mask_c[:, :, None, :]
                ir_r0, iw_r0, ia_r0, ib_r0 = torch.nonzero(cells_r, as_tuple=True)
                Cr = int(ir_r0.numel())
                if Cr > 0:
                    Sr = max(1, int(c.refine_dice))
                    dice_r = nonzero_seeds((N, W, Sr), self.gen)
                    ir_r = ir_r0.repeat_interleave(Sr)
                    iw_r = iw_r0.repeat_interleave(Sr)
                    ia_r = ia_r0.repeat_interleave(Sr).to(torch.uint8)
                    ib_r = ib_r0.repeat_interleave(Sr).to(torch.uint8)
                    ik_r = torch.arange(Sr).repeat(Cr)
                    me_r = (srows.cpu()[ir_r] % 2).long()
                    a1_r = torch.where(me_r == 0, ia_r, ib_r)
                    a2_r = torch.where(me_r == 1, ia_r, ib_r)
                    ir_rd, iw_rd = ir_r.to(dev), iw_r.to(dev)
                    ho_r = None if h_own is None else h_own[ir_rd]
                    hp_r = None if h_opp is None else h_opp[ir_rd, iw_rd]
                    old_cs = c.cont_steps
                    c.cont_steps = max(0, int(c.refine_cont_steps))
                    try:
                        vals_r, next_node = self._eval_cells_cont(
                            env, root_ids[ir_r, iw_r], a1_r, a2_r, dice_r[ir_r, iw_r, ik_r],
                            me_r, ho_r, hp_r, ir_r, iw_r, ik_r, N, W, Sr, next_node,
                        )
                    finally:
                        c.cont_steps = old_cs
                    ref_means = vals_r.cpu().view(Cr, Sr).mean(-1)
                    # Pool Stage-1 (weight S) and Stage-2 (weight Sr * (1 + refine_cont_steps)) cleanly
                    w1 = float(S)
                    w2 = float(Sr) * float(1 + max(0, int(c.refine_cont_steps)))
                    old_m = M_mat[ir_r0, iw_r0, ia_r0, ib_r0]
                    M_mat[ir_r0, iw_r0, ia_r0, ib_r0] = (w1 * old_m + w2 * ref_means) / (w1 + w2)

        ts = time.perf_counter()
        x_sol, q_sol, v_sol = solve_batched_matrix(
            M_mat, p0_c, q0_c, own_mask_c, opp_mask_c,
            mode=mode, tau=c.tau, tau_opp=c.tau_opp, world_w=self._last_world_w,
        )
        self.stats["solve_s"] += time.perf_counter() - ts
        own_mask_d = own_mask_c.to(dev)
        return self._merge_tail_policy(x_sol.to(dev), p0, own_mask_d), q_sol.to(dev), v_sol.to(dev)

    def _search_gumbel(
        self, env, o: dict, srows: torch.Tensor, lg: torch.Tensor, p0: torch.Tensor,
        own_leg: torch.Tensor, v0: torch.Tensor, h_own: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        c = self.cfg
        N, dev = int(srows.numel()), self.device
        u = torch.rand((N, 9), generator=self.gen).clamp(1e-20, 1.0 - 1e-7)
        score0 = (-torch.log(-torch.log(u))).to(dev) + lg
        m = min(c.gumbel_m, 9)
        cand = torch.argsort(score0, dim=-1, descending=True)[:, :m]
        rem = torch.arange(m, device=dev)[None, :] < own_leg.sum(-1).clamp_max(m)[:, None]
        qsum = torch.zeros((N, 9), dtype=torch.float32, device=dev)
        visits = torch.zeros((N, 9), dtype=torch.float32, device=dev)
        phases = max(1, math.ceil(math.log2(m))) if m > 1 else 1

        def _sigma():
            sum_n = visits.sum(-1)
            vis = visits > 0
            q = qsum / visits.clamp_min(1.0)
            pv = (p0 * vis.float()).sum(-1)
            mix = (v0 + sum_n / pv.clamp_min(1e-12) * (p0 * q * vis.float()).sum(-1)) / (1.0 + sum_n)
            mix = torch.where(pv > 0, mix, v0)
            qc = torch.where(vis, q, mix[:, None]).masked_fill(~own_leg, 0.0)
            if c.gumbel_rescale:
                lo = qc.masked_fill(~own_leg, float("inf")).min(-1, keepdim=True).values
                hi = qc.masked_fill(~own_leg, float("-inf")).max(-1, keepdim=True).values
                qh = ((qc - lo) / (hi - lo).clamp_min(1e-8)).masked_fill(~own_leg, 0.0)
            else:
                qh = ((qc + 1.0) * 0.5).masked_fill(~own_leg, 0.0)
            return (50.0 + visits.max(-1, keepdim=True).values) * c.gumbel_cscale * qh, qc

        for ph in range(phases):
            k_rem = rem.sum(-1)
            per = (c.gumbel_sims // (phases * k_rem.clamp_min(1))).clamp_min(1)
            S = int(per.max())
            root_ids, q0, _, h_opp, _, next_node = self._init_worlds(env, o, srows, S)
            # Sample 1 opponent reply per (root, world) from q0
            replies = torch.multinomial(q0.reshape(N * S, 9).cpu(), 1, generator=self.gen).view(N, S).to(dev)
            dice = nonzero_seeds((N, S), self.gen)
            job = rem[:, :, None] & (torch.arange(S, device=dev)[None, None, :] < per[:, None, None])
            jr, jc, js = torch.nonzero(job, as_tuple=True)
            M_tot = int(jr.numel())
            assert next_node + M_tot <= self.tree_cap, f"tree overflow in gumbel: {next_node}+{M_tot} > {self.tree_cap}"
            child_ids = torch.arange(next_node, next_node + M_tot, dtype=torch.int32)
            next_node += M_tot
            jr_c, js_c = jr.cpu(), js.cpu()
            me_c = (srows.cpu()[jr_c] % 2).long()
            own_a = cand[jr, jc].to(torch.uint8).cpu()
            opp_a = replies[jr, js].to(torch.uint8).cpu()
            a1 = torch.where(me_c == 0, own_a, opp_a)
            a2 = torch.where(me_c == 1, own_a, opp_a)
            ob = self._tree_step_copy(env, root_ids[jr_c, js_c], child_ids, a1, a2, dice[jr_c, js_c])
            h_o = None if h_own is None else h_own[jr]
            h_p = None if h_opp is None else h_opp[jr, js]
            val, next_node = self._eval_leaves(env, ob, child_ids, me_c, h_o, h_p, next_node, c.resolve_faint, c.two_sided)
            own_d = cand[jr, jc]
            qsum.view(-1).index_add_(0, jr * 9 + own_d, val)
            visits.view(-1).index_add_(0, jr * 9 + own_d, torch.ones_like(val))
            if ph < phases - 1:
                sg, _ = _sigma()
                sc = (score0 + sg).gather(1, cand).masked_fill(~rem, float("-inf"))
                ranks = torch.argsort(torch.argsort(sc, dim=-1, descending=True), dim=-1)
                rem = rem & (ranks < ((k_rem + 1) // 2)[:, None])

        sg, qc = _sigma()
        pol = torch.softmax((lg + sg).masked_fill(~own_leg, float("-inf")), dim=-1)
        return pol, qc, (pol * qc).sum(-1)

    def _search_gumbel_eq(
        self, env, o: dict, srows: torch.Tensor, lg: torch.Tensor, p0: torch.Tensor,
        own_leg: torch.Tensor, v0: torch.Tensor, h_own: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Simultaneous Equilibrium Gumbel Sequential Halving (multi-world, multi-dice, KL-Nash/BR per phase)."""
        c = self.cfg
        N, W, S = int(srows.numel()), c.worlds, max(1, c.dice)
        dev = self.device
        u = torch.rand((N, 9), generator=self.gen).clamp(1e-20, 1.0 - 1e-7)
        score0 = (-torch.log(-torch.log(u))).to(dev) + lg
        m = min(c.gumbel_m, 9)
        cand = torch.argsort(score0, dim=-1, descending=True)[:, :m]
        rem = torch.arange(m, device=dev)[None, :] < own_leg.sum(-1).clamp_max(m)[:, None]
        qsum = torch.zeros((N, 9), dtype=torch.float32, device=dev)
        visits = torch.zeros((N, 9), dtype=torch.float32, device=dev)
        phases = max(1, math.ceil(math.log2(m))) if m > 1 else 1

        root_ids, q0, opp_leg, h_opp, _, next_node = self._init_worlds(env, o, srows, W)
        p0_c = p0.cpu()
        q0_c, opp_leg_c = q0.cpu(), opp_leg.cpu()
        opp_mask_c = select_support(q0_c, opp_leg_c, c.k_opp, c.mass_opp)

        def _sigma():
            sum_n = visits.sum(-1)
            vis = visits > 0
            q = qsum / visits.clamp_min(1.0)
            pv = (p0 * vis.float()).sum(-1)
            mix = (v0 + sum_n / pv.clamp_min(1e-12) * (p0 * q * vis.float()).sum(-1)) / (1.0 + sum_n)
            mix = torch.where(pv > 0, mix, v0)
            qc = torch.where(vis, q, mix[:, None]).masked_fill(~own_leg, 0.0)
            if c.gumbel_rescale:
                lo = qc.masked_fill(~own_leg, float("inf")).min(-1, keepdim=True).values
                hi = qc.masked_fill(~own_leg, float("-inf")).max(-1, keepdim=True).values
                qh = ((qc - lo) / (hi - lo).clamp_min(1e-8)).masked_fill(~own_leg, 0.0)
            else:
                qh = ((qc + 1.0) * 0.5).masked_fill(~own_leg, 0.0)
            return (50.0 + visits.max(-1, keepdim=True).values) * c.gumbel_cscale * qh, qc

        for ph in range(phases):
            k_rem = rem.sum(-1)
            need_row = k_rem > 1
            if not bool(need_row.any()):
                break
            own_mask_c = torch.zeros((N, 9), dtype=torch.bool)
            own_mask_c.scatter_(1, cand.cpu(), rem.cpu())
            active_own = own_mask_c & need_row.cpu()[:, None]
            cells_c = active_own[:, None, :, None] & opp_mask_c[:, :, None, :]
            ir_c0, iw_c0, ia_c0, ib_c0 = torch.nonzero(cells_c, as_tuple=True)
            C = int(ir_c0.numel())
            if C == 0:
                break

            dice = nonzero_seeds((N, W, S), self.gen)
            ir_c = ir_c0.repeat_interleave(S)
            iw_c = iw_c0.repeat_interleave(S)
            ia_c = ia_c0.repeat_interleave(S).to(torch.uint8)
            ib_c = ib_c0.repeat_interleave(S).to(torch.uint8)
            ik_c = torch.arange(S).repeat(C)
            parents = root_ids[ir_c, iw_c]
            me_c = (srows.cpu()[ir_c] % 2).long()
            a1 = torch.where(me_c == 0, ia_c, ib_c)
            a2 = torch.where(me_c == 1, ia_c, ib_c)
            ir_d, iw_d = ir_c.to(dev), iw_c.to(dev)
            h_own_j = None if h_own is None else h_own[ir_d]
            h_opp_j = None if h_opp is None else h_opp[ir_d, iw_d]

            vals, next_node = self._eval_cells_cont(
                env, parents, a1, a2, dice[ir_c, iw_c, ik_c], me_c, h_own_j, h_opp_j,
                ir_c, iw_c, ik_c, N, W, S, next_node,
            )
            vals_cs = vals.cpu().view(C, S)
            if c.eb_shrink > 0.0 and W * S >= 2:
                M_r = torch.zeros((N, W, S, 9, 9), dtype=torch.float32)
                M_r[ir_c0, iw_c0, :, ia_c0, ib_c0] = vals_cs
                M_mat = apply_eb_shrinkage(M_r, p0_c, q0_c, own_mask_c, opp_mask_c, c.eb_shrink, world_w=self._last_world_w)
            else:
                M_mat = torch.zeros((N, W, 9, 9), dtype=torch.float32)
                M_mat[ir_c0, iw_c0, ia_c0, ib_c0] = vals_cs.mean(-1)

            ts = time.perf_counter()
            _, q_sol_c, _ = solve_batched_matrix(
                M_mat, p0_c, q0_c, own_mask_c, opp_mask_c,
                mode=c.gumbel_opp_mode, tau=c.tau, tau_opp=c.tau_opp, world_w=self._last_world_w,
            )
            self.stats["solve_s"] += time.perf_counter() - ts
            q_sol = q_sol_c.to(dev)

            per = (c.gumbel_sims // (phases * k_rem.clamp_min(1))).clamp_min(1).float()
            w_act = (own_mask_c.to(dev) & need_row[:, None]).float() * per[:, None]
            qsum += w_act * q_sol
            visits += w_act

            if ph < phases - 1:
                sg, _ = _sigma()
                sc = (score0 + sg).gather(1, cand).masked_fill(~rem, float("-inf"))
                ranks = torch.argsort(torch.argsort(sc, dim=-1, descending=True), dim=-1)
                rem = rem & (ranks < ((k_rem + 1) // 2)[:, None])

        sg, qc = _sigma()
        pol = torch.softmax((lg + sg).masked_fill(~own_leg, float("-inf")), dim=-1)
        return pol, qc, (pol * qc).sum(-1)

    def _search_beam2(
        self, env, o: dict, srows: torch.Tensor, p0: torch.Tensor, own_leg: torch.Tensor,
        h_own: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """2-ply GPU-batched Selective Beam Expectimax/Nash in 3 flat GPU batches."""
        c = self.cfg
        N, W = int(srows.numel()), c.worlds
        dev = self.device
        root_ids, q0, opp_leg, h_opp, _, next_node = self._init_worlds(env, o, srows, W)

        # Ply 1: top K1_own x K1_opp per (root, world)
        own_mask = select_support(p0, own_leg, c.k_own, c.mass_own)
        opp_mask = select_support(q0, opp_leg, c.k_opp, c.mass_opp)
        cells = own_mask[:, None, :, None] & opp_mask[:, :, None, :]
        ir, iw, ia, ib = torch.nonzero(cells, as_tuple=True)
        C = int(ir.numel())

        assert next_node + C <= self.tree_cap, f"tree overflow in beam2 ply1: {next_node}+{C} > {self.tree_cap}"
        c1_ids = torch.arange(next_node, next_node + C, dtype=torch.int32)
        next_node += C
        ir_c, iw_c = ir.cpu(), iw.cpu()
        me_c = (srows.cpu()[ir_c] % 2).long()
        ia_c, ib_c = ia.to(torch.uint8).cpu(), ib.to(torch.uint8).cpu()
        a1 = torch.where(me_c == 0, ia_c, ib_c)
        a2 = torch.where(me_c == 1, ia_c, ib_c)
        dice1 = nonzero_seeds((N, W), self.gen)[ir_c, iw_c]
        ob1 = self._tree_step_copy(env, root_ids[ir_c, iw_c], c1_ids, a1, a2, dice1)

        # Evaluate ALL ply-1 non-terminal own + opp rows in flat GPU batch(es) to get ply-1 values & ply-2 priors
        ended1 = ob1["ended"].bool()
        out1 = ob1["outcome"].float()
        own_r1 = 2 * torch.arange(C) + me_c
        opp_r1 = 2 * torch.arange(C) + (1 - me_c)
        v_own1 = ob1["valid"][own_r1].bool()
        v_opp1 = ob1["valid"][opp_r1].bool()

        val1 = torch.where(me_c == 0, out1, -out1).to(dev)
        p1_own = torch.zeros((C, 9), dtype=torch.float32, device=dev)
        p1_opp = torch.zeros((C, 9), dtype=torch.float32, device=dev)
        leg1_own = ob1["legal"][own_r1].bool().to(dev)
        leg1_opp = ob1["legal"][opp_r1].bool().to(dev)
        h1_own = None if self.runner.is_loxias else torch.zeros((C, self.runner.d), dtype=torch.float32, device=dev)
        h1_opp = None if self.runner.is_loxias else torch.zeros((C, self.runner.d), dtype=torch.float32, device=dev)

        need_o1 = (~ended1) & v_own1
        need_p1 = (~ended1) & v_opp1
        vo1 = torch.zeros(C, dtype=torch.float32, device=dev)
        vp1 = torch.zeros(C, dtype=torch.float32, device=dev)
        if bool(need_o1.any()):
            ix = torch.nonzero(need_o1).reshape(-1)
            ix_d = ix.to(dev)
            hi = None if h_own is None else h_own[ir[ix_d]]
            lg_i, v_i, hn_i = self._eval_rows(ob1, own_r1[ix], hi)
            p1_own[ix_d] = torch.softmax(lg_i.masked_fill(~leg1_own[ix_d], float("-inf")), dim=-1).nan_to_num(0.0)
            vo1[ix_d] = v_i
            if h1_own is not None and hn_i is not None:
                h1_own[ix_d] = hn_i
        if bool(need_p1.any()):
            ix = torch.nonzero(need_p1).reshape(-1)
            ix_d = ix.to(dev)
            hi = None if h_opp is None else h_opp[ir[ix_d], iw[ix_d]]
            lg_i, v_i, hn_i = self._eval_rows(ob1, opp_r1[ix], hi)
            p1_opp[ix_d] = torch.softmax(lg_i.masked_fill(~leg1_opp[ix_d], float("-inf")), dim=-1).nan_to_num(0.0)
            vp1[ix_d] = -v_i
            if h1_opp is not None and hn_i is not None:
                h1_opp[ix_d] = hn_i

        # Baseline ply-1 heuristic values (for cells outside beam or terminal)
        ended1_d = ended1.to(dev)
        no1_d, np1_d = need_o1.to(dev), need_p1.to(dev)
        both1 = no1_d & np1_d
        heur1 = torch.where(
            both1, 0.5 * (vo1 + vp1) if c.two_sided else vo1,
            torch.where(no1_d, vo1, torch.where(np1_d, vp1, torch.zeros_like(val1))),
        )
        val1 = torch.where(ended1_d, val1, heur1)

        # Select top `beam_cells` non-terminal ply-1 cells per (root, world) ranked by joint prior p0(a) * q0(b)
        cell_pri = (p0[ir, ia] * q0[ir, iw, ib]).masked_fill(ended1_d, -1.0)
        # Keep top beam_cells per (root, world) cleanly via dense [N*W, 81] scatter -> topk
        rw_id = ir * W + iw
        ab_id = ia * 9 + ib
        dense_pri = torch.full((N * W, 81), -1.0, device=dev)
        dense_cidx = torch.full((N * W, 81), -1, dtype=torch.long, device=dev)
        dense_pri[rw_id, ab_id] = cell_pri
        dense_cidx[rw_id, ab_id] = torch.arange(C, device=dev)
        K_beam = min(c.beam_cells, 81)
        top_p, top_ab = torch.topk(dense_pri, k=K_beam, dim=-1)
        beam_valid = top_p >= 0.0
        beam_cidx = dense_cidx.gather(1, top_ab)[beam_valid]  # [B2] indices into 0..C-1
        B2 = int(beam_cidx.numel())

        if B2 > 0:
            # Build ply-2 action masks for each beam node (handles simultaneous AND 1-sided forced switch cleanly!)
            b_no = no1_d[beam_cidx]
            b_np = np1_d[beam_cidx]
            b_leg_o = leg1_own[beam_cidx].clone()
            b_leg_p = leg1_opp[beam_cidx].clone()
            b_leg_o[~b_no] = False
            b_leg_o[~b_no, 0] = True
            b_leg_p[~b_np] = False
            b_leg_p[~b_np, 0] = True
            b_po = normalize_masked(p1_own[beam_cidx], b_leg_o)
            b_pp = normalize_masked(p1_opp[beam_cidx], b_leg_p)

            m2_own = select_support(b_po, b_leg_o, c.k2_own, c.mass2)
            m2_opp = select_support(b_pp, b_leg_p, c.k2_opp, c.mass2)
            cells2 = m2_own[:, :, None] & m2_opp[:, None, :]  # [B2, 9, 9]
            jb, ja2, jb2 = torch.nonzero(cells2, as_tuple=True)
            C2 = int(jb.numel())

            assert next_node + C2 <= self.tree_cap, f"tree overflow in beam2 ply2: {next_node}+{C2} > {self.tree_cap}"
            c2_ids = torch.arange(next_node, next_node + C2, dtype=torch.int32)
            next_node += C2
            bc_c = beam_cidx[jb].cpu()
            parents2 = c1_ids[bc_c]
            me2_c = me_c[bc_c]
            ja2_c, jb2_c = ja2.to(torch.uint8).cpu(), jb2.to(torch.uint8).cpu()
            a1_2 = torch.where(me2_c == 0, ja2_c, jb2_c)
            a2_2 = torch.where(me2_c == 1, ja2_c, jb2_c)
            dice2 = nonzero_seeds((B2,), self.gen)[jb.cpu()]
            ob2 = self._tree_step_copy(env, parents2, c2_ids, a1_2, a2_2, dice2)

            h2_o = None if h1_own is None else h1_own[beam_cidx[jb]]
            h2_p = None if h1_opp is None else h1_opp[beam_cidx[jb]]
            v2_leaf, next_node = self._eval_leaves(
                env, ob2, c2_ids, me2_c, h2_o, h2_p, next_node, False, c.two_sided,
            )

            # Solve ply-2 1-world matrices [B2, 1, 9, 9] -> backed-up value v2 [B2]
            M2 = torch.zeros((B2, 1, 9, 9), dtype=torch.float32, device=dev)
            M2[jb, 0, ja2, jb2] = v2_leaf
            ts = time.perf_counter()
            if c.beam2_inner == "prior_mean":
                # Zero Winner's Curse: pure expectation under ply-2 network priors p1_own x p1_opp
                po_n = normalize_masked(b_po, m2_own)
                pp_n = normalize_masked(b_pp, m2_opp)
                v2_backed = torch.einsum("na,nab,nb->n", po_n, M2[:, 0], pp_n)
            else:
                _, _, v2_backed = solve_batched_matrix(
                    M2, b_po, b_pp[:, None, :], m2_own, m2_opp[:, None, :],
                    mode=c.beam2_inner, tau=c.beam2_tau_inner, tau_opp=c.beam2_tau_inner, iters=32,
                )
            self.stats["solve_s"] += time.perf_counter() - ts
            val1 = val1.clone()
            val1[beam_cidx] = v2_backed

        M_mat = torch.zeros((N, W, 9, 9), dtype=torch.float32, device=dev)
        M_mat[ir, iw, ia, ib] = val1
        ts = time.perf_counter()
        x_sol, q_sol, v_sol = solve_batched_matrix(
            M_mat, p0, q0, own_mask, opp_mask,
            mode=c.beam2_root, tau=c.tau, tau_opp=c.tau_opp,
        )
        self.stats["solve_s"] += time.perf_counter() - ts
        return self._merge_tail_policy(x_sol, p0, own_mask), q_sol, v_sol

    def _solve_pdeep_stage(
        self,
        M: torch.Tensor,
        p0: torch.Tensor,
        q0: torch.Tensor,
        own_mask: torch.Tensor,
        opp_mask: torch.Tensor,
        *,
        solver: str,
        tau: float,
        tau_opp: float | None,
        world_w: torch.Tensor | None,
        minimax_alpha: float,
        world_cvar: float = 0.0,
        value_scale: float = 50.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Solve a simultaneous-move subgame M [B, W, 9, 9] in [-1, 1].
        Returns (x [B, 9], ux [B, 9], v [B], y_imp [B, W, 9])."""
        dev = M.device
        B, W, _, _ = M.shape
        p0n = normalize_masked(p0.float(), own_mask, floor=1e-12)
        q0n = normalize_masked(q0.float(), opp_mask, floor=1e-12)
        ww = torch.full((B, W), 1.0 / float(max(1, W)), dtype=torch.float32, device=dev) if world_w is None else world_w.to(dev).float()

        def _agg_worlds(q_w: torch.Tensor) -> torch.Tensor:
            # q_w: [B, W, 9] -> [B, 9], with optional risk-averse CVaR blend over worst half of worlds
            u_mean = (q_w * ww.unsqueeze(-1)).sum(dim=1)
            if world_cvar > 0.0 and W >= 2:
                k_lo = max(1, W // 2)
                worst_vals = torch.topk(q_w, k=k_lo, dim=1, largest=False).values.mean(dim=1)
                return (1.0 - world_cvar) * u_mean + world_cvar * worst_vals
            return u_mean

        if solver == "prior_mean":
            ux_w = (M @ q0n.unsqueeze(-1)).squeeze(-1)
            ux = _agg_worlds(ux_w)
            return p0n, ux, (p0n * ux).sum(-1), q0n

        if solver == "qre_blend":
            # Blended QRE Opponent Model: y_eff = (1 - alpha) * q0 + alpha * y_nash (eliminates pure Nash paranoid tax!)
            alpha = float(minimax_alpha)
            _, y_nash = solve_rm_nash_batched(M, own_mask, opp_mask, world_w=ww, iters=32)
            y_eff = normalize_masked((1.0 - alpha) * q0n + alpha * y_nash, opp_mask, floor=1e-12)
            q_w = (M @ y_eff.unsqueeze(-1)).squeeze(-1)  # [B, W, 9]
            ux = _agg_worlds(q_w)
            v_base = (p0n * ux).sum(-1, keepdim=True)
            z = (p0n.clamp_min(1e-6).log() + (0.5 * float(value_scale)) * (ux - v_base)).masked_fill(~own_mask, float("-inf"))
            x = torch.softmax(z, dim=-1).nan_to_num(0.0)
            x = normalize_masked(x, own_mask, floor=1e-12)
            return x, ux, (x * ux).sum(-1), y_eff

        if solver == "minimax_blend" or solver == "prior_value":
            alpha = float(minimax_alpha)
            q_exp = (M @ q0n.unsqueeze(-1)).squeeze(-1)  # [B, W, 9]
            if alpha > 0.0:
                q_min = M.masked_fill(~opp_mask[:, :, None, :], float("inf")).min(dim=-1).values
                q_min = torch.where(torch.isfinite(q_min), q_min, q_exp)
                q_w = (1.0 - alpha) * q_exp + alpha * q_min
            else:
                q_w = q_exp
            ux = _agg_worlds(q_w)
            if solver == "prior_value":
                v_base = (p0n * ux).sum(-1, keepdim=True)
                # Map [-1, 1] advantage -> [0, 1] scale (* 0.5) so value_scale=50 matches PUCT prior_value!
                z = (p0n.clamp_min(1e-6).log() + (0.5 * float(value_scale)) * (ux - v_base)).masked_fill(~own_mask, float("-inf"))
            else:
                z = (p0n.clamp_min(1e-12).log() + ux / max(float(tau), 1e-4)).masked_fill(~own_mask, float("-inf"))
            x = torch.softmax(z, dim=-1).nan_to_num(0.0)
            x = normalize_masked(x, own_mask, floor=1e-12)
            # Opponent importance weight: 50% prior + 50% tactical counter against x
            uy = -(M.transpose(-1, -2) @ x[:, None, :, None]).squeeze(-1)
            y_cnt = torch.softmax((q0n.clamp_min(1e-12).log() + uy / 0.15).masked_fill(~opp_mask, float("-inf")), dim=-1).nan_to_num(0.0)
            y_imp = normalize_masked(0.5 * q0n + 0.5 * y_cnt, opp_mask, floor=1e-12)
            return x, ux, (x * ux).sum(-1), y_imp

        if solver == "logit_qre":
            # Pure Entropy-Regularized Simultaneous Quantal Response Equilibrium (beta=0, alpha=tau)
            t_o = max(float(tau), 1e-4)
            t_p = max(float(tau if tau_opp is None else tau_opp), 1e-4)
            x, ux, v = solve_ataraxos_matrix(
                M, p0n, q0n, own_mask, opp_mask,
                solver="mmd_eq", beta=0.0, alpha=t_o, beta_opp=0.0, alpha_opp=t_p, world_w=ww,
            )
            uy = -(M.transpose(-1, -2) @ x[:, None, :, None]).squeeze(-1)
            y_cnt = torch.softmax((uy / t_p).masked_fill(~opp_mask, float("-inf")), dim=-1).nan_to_num(0.0)
            return x, ux, v, normalize_masked(0.5 * q0n + 0.5 * y_cnt, opp_mask, floor=1e-12)

        if solver in ("mmd_mix", "mmd_eq"):
            t_o = max(float(tau), 1e-4)
            t_p = max(float(tau if tau_opp is None else tau_opp), 1e-4)
            x, ux, v = solve_ataraxos_matrix(
                M, p0n, q0n, own_mask, opp_mask,
                solver=solver, beta=t_o, alpha=0.1 * t_o, beta_opp=t_p, alpha_opp=0.1 * t_p, world_w=ww,
            )
            uy = -(M.transpose(-1, -2) @ x[:, None, :, None]).squeeze(-1)
            y_cnt, _ = ataraxos_mmd_update(uy, q0n, opp_mask, t_p, 0.1 * t_p)
            return x, ux, v, normalize_masked(0.5 * q0n + 0.5 * y_cnt, opp_mask, floor=1e-12)

        # 'nash' or 'expectimax'
        x, ux, v = solve_batched_matrix(
            M, p0n, q0n, own_mask, opp_mask,
            mode=("nash" if solver == "nash" else "expectimax"),
            tau=float(tau), tau_opp=tau_opp, iters=48, world_w=ww,
        )
        uy = -(M.transpose(-1, -2) @ x[:, None, :, None]).squeeze(-1)
        t_y = max(float(tau if tau_opp is None else tau_opp), 0.05)
        y_cnt = torch.softmax((q0n.clamp_min(1e-12).log() + uy / t_y).masked_fill(~opp_mask, float("-inf")), dim=-1).nan_to_num(0.0)
        y_imp = normalize_masked(0.5 * q0n + 0.5 * y_cnt, opp_mask, floor=1e-12)
        return x, ux, v, y_imp

    def _continue_ata_rollout(
        self,
        env,
        cur_ids: torch.Tensor,
        cur_ob: dict,
        me_c: torch.Tensor,
        h_own_0: torch.Tensor | None,
        h_opp_0: torch.Tensor | None,
        bank_base: int,
        r_plies: int,
    ) -> torch.Tensor:
        """Continue already-stepped leaf states `cur_ids` for `r_plies` extra plies of Ataraxos diverse-opponent
        simultaneous rollouts (ping-pong O(M) banks) with TD-lambda value averaging. Returns vals [M] in [-1, 1]."""
        c = self.cfg
        dev = self.device
        M = int(cur_ids.numel())
        if M == 0:
            return torch.zeros((0,), dtype=torch.float32, device=dev)
        assert bank_base + 2 * M <= self.tree_cap, f"tree overflow in pdeep ata rollout: {bank_base}+{2*M} > {self.tree_cap}"

        ended0 = cur_ob["ended"].bool()
        out0 = cur_ob["outcome"].float()
        vals = torch.where(me_c == 0, out0, -out0).to(dev)
        act_map = torch.nonzero(~ended0).reshape(-1)
        if act_map.numel() == 0:
            return vals

        td_lam = float(c.ata_td_lambda)
        t_o = float(c.roll_temp)
        t_p = t_o if c.roll_opp_temp is None else float(c.roll_opp_temp)
        eps_o = float(c.roll_eps)
        eps_p = eps_o if c.roll_opp_eps is None else float(c.roll_opp_eps)
        top_p = float(c.roll_top_p)
        noise = float(c.roll_noise)

        val_sum = torch.zeros(M, dtype=torch.float32, device=dev)
        val_wt = torch.zeros(M, dtype=torch.float32, device=dev)
        loc = act_map
        ids_cur = cur_ids[act_map]
        ob_cur = cur_ob
        me_cur = me_c[act_map]
        ho_cur = None if h_own_0 is None else h_own_0[act_map.to(dev)].clone()
        hp_cur = None if h_opp_0 is None else h_opp_0[act_map.to(dev)].clone()
        bank_idx = 0

        for ply in range(r_plies):
            K = int(act_map.numel())
            if K == 0:
                break
            own_r = 2 * loc + me_cur
            opp_r = 2 * loc + (1 - me_cur)
            v_o = ob_cur["valid"][own_r].bool()
            v_p = ob_cur["valid"][opp_r].bool()
            ix_o = torch.nonzero(v_o).reshape(-1)
            ix_p = torch.nonzero(v_p).reshape(-1)
            no_k, np_k = int(ix_o.numel()), int(ix_p.numel())
            act_o = torch.zeros(K, dtype=torch.uint8)
            act_p = torch.zeros(K, dtype=torch.uint8)
            vo_s = torch.zeros(K, dtype=torch.float32, device=dev)
            vp_s = torch.zeros(K, dtype=torch.float32, device=dev)

            if no_k + np_k > 0:
                all_rows = torch.cat([own_r[ix_o], opp_r[ix_p]], 0)
                if ho_cur is None:
                    h_cat = None
                else:
                    h_parts = []
                    if no_k > 0:
                        h_parts.append(ho_cur[ix_o.to(dev)])
                    if np_k > 0:
                        h_parts.append(hp_cur[ix_p.to(dev)])
                    h_cat = torch.cat(h_parts, 0)
                lg_all, v_all, hn_all = self._eval_rows(ob_cur, all_rows, h_cat)
                leg_all = ob_cur["legal"][all_rows].bool().to(dev)
                if no_k > 0:
                    ix_od = ix_o.to(dev)
                    vo_s[ix_od] = v_all[:no_k]
                    to_t = torch.full((no_k,), t_o, dtype=torch.float32, device=dev)
                    act_o[ix_o] = self._sample_rollout_actions(lg_all[:no_k], leg_all[:no_k], to_t, eps_o, noise, top_p, t_o <= 0.0, t_o <= 0.0)
                    if ho_cur is not None and hn_all is not None:
                        ho_cur[ix_od] = hn_all[:no_k]
                if np_k > 0:
                    ix_pd = ix_p.to(dev)
                    vp_s[ix_pd] = -v_all[no_k:]
                    tp_t = torch.full((np_k,), t_p, dtype=torch.float32, device=dev)
                    act_p[ix_p] = self._sample_rollout_actions(lg_all[no_k:], leg_all[no_k:], tp_t, eps_p, noise, top_p, t_p <= 0.0, t_p <= 0.0)
                    if hp_cur is not None and hn_all is not None:
                        hp_cur[ix_pd] = hn_all[no_k:]

                vo_d, vp_d = v_o.to(dev), v_p.to(dev)
                both = vo_d & vp_d
                v_ply = torch.where(
                    both, 0.5 * (vo_s + vp_s) if c.two_sided else vo_s,
                    torch.where(vo_d, vo_s, torch.where(vp_d, vp_s, torch.zeros_like(vo_s))),
                )
                w_ply = td_lam ** ply
                ad = act_map.to(dev)
                val_sum[ad] += w_ply * v_ply
                val_wt[ad] += w_ply

            # Step ping-pong bank
            nxt_base = bank_base + bank_idx * M
            bank_idx ^= 1
            nxt_ids = torch.arange(nxt_base, nxt_base + K, dtype=torch.int32)
            a1 = torch.where(me_cur == 0, act_o, act_p)
            a2 = torch.where(me_cur == 1, act_o, act_p)
            d_s = nonzero_seeds((K,), self.gen)
            ob_nxt = self._tree_step_copy(env, ids_cur, nxt_ids, a1, a2, d_s, copy=False)
            end_n = ob_nxt["ended"].bool()
            if bool(end_n.any()):
                out_n = ob_nxt["outcome"].float()
                term_n = torch.where(me_cur == 0, out_n, -out_n).to(dev)
                en_idx = torch.nonzero(end_n).reshape(-1)
                orig_e = act_map[en_idx].to(dev)
                w_t = td_lam ** (ply + 1)
                val_sum[orig_e] += w_t * term_n[en_idx.to(dev)]
                val_wt[orig_e] += w_t
            keep = torch.nonzero(~end_n).reshape(-1)
            if keep.numel() == 0:
                act_map = keep
                break
            act_map = act_map[keep]
            loc = keep
            ids_cur = nxt_ids[keep]
            ob_cur = ob_nxt
            me_cur = me_cur[keep]
            if ho_cur is not None:
                kd = keep.to(dev)
                ho_cur = ho_cur[kd]
                hp_cur = hp_cur[kd]

        # Evaluate final non-terminal rollout leaves directly via `loc` (all `act_map` states are non-ended)
        if act_map.numel() > 0:
            K = int(act_map.numel())
            own_r = 2 * loc + me_cur
            opp_r = 2 * loc + (1 - me_cur)
            v_o = ob_cur["valid"][own_r].bool()
            v_p = ob_cur["valid"][opp_r].bool()
            need_o = v_o
            need_p = v_p if c.two_sided else (~v_o & v_p)
            ix_o = torch.nonzero(need_o).reshape(-1)
            ix_p = torch.nonzero(need_p).reshape(-1)
            no_k, np_k = int(ix_o.numel()), int(ix_p.numel())
            vo_f = torch.zeros(K, dtype=torch.float32, device=dev)
            vp_f = torch.zeros(K, dtype=torch.float32, device=dev)
            if no_k + np_k > 0:
                all_rows = torch.cat([own_r[ix_o], opp_r[ix_p]], 0)
                if ho_cur is None:
                    h_cat = None
                else:
                    h_parts = []
                    if no_k > 0:
                        h_parts.append(ho_cur[ix_o.to(dev)])
                    if np_k > 0:
                        h_parts.append(hp_cur[ix_p.to(dev)])
                    h_cat = torch.cat(h_parts, 0)
                _, v_all, _ = self._eval_rows(ob_cur, all_rows, h_cat)
                if no_k > 0:
                    vo_f[ix_o.to(dev)] = v_all[:no_k]
                if np_k > 0:
                    vp_f[ix_p.to(dev)] = -v_all[no_k:]
            no_d, np_d = need_o.to(dev), need_p.to(dev)
            both = no_d & np_d
            v_fin = torch.where(
                both, 0.5 * (vo_f + vp_f),
                torch.where(no_d, vo_f, torch.where(np_d, vp_f, torch.zeros_like(vo_f))),
            )
            w_f = td_lam ** r_plies
            ad = act_map.to(dev)
            val_sum[ad] += w_f * v_fin
            val_wt[ad] += w_f

        non_term = (~ended0).to(dev) & (val_wt > 0)
        vals = torch.where(non_term, val_sum / val_wt.clamp_min(1e-6), vals)
        return vals

    def _search_pdeep(
        self, env, o: dict, srows: torch.Tensor, p0: torch.Tensor, own_leg: torch.Tensor,
        h_own: torch.Tensor | None, return_surv: bool = False,
    ):
        return _drain_gen(self._search_pdeep_gen(env, o, srows, p0, own_leg, h_own, return_surv=return_surv))

    def _search_pdeep_gen(
        self, env, o: dict, srows: torch.Tensor, p0: torch.Tensor, own_leg: torch.Tensor,
        h_own: torch.Tensor | None, return_surv: bool = False,
    ):
        """Progressive Deepening with Iterative Branch Pruning (generator yielding Zig calls for CPU/GPU overlap).

        Stage 1 (Depth 1): CRN-paired screening over top k_own x k_opp; discards dominated own actions & weak opp replies.
                           Roots with only 1 surviving move exit immediately!
        Stage 2 (Depth 2): Expands ONLY surviving contested branches (k2_own x k2_opp) and solves ply-2 simultaneous subgames.
        Stage 3 (Depth 3): On razor-close roots (top2 gap <= margin2), deepens top PV ply-2 cells one more ply (k3_own x k3_opp)."""
        c = self.cfg
        N, W = int(srows.numel()), c.worlds
        S1 = max(1, int(c.pdeep_s1))
        S2 = max(1, min(int(c.pdeep_s2), S1))
        dev = self.device
        root_ids, q0, opp_leg, h_opp, _, next_node = yield from self._init_worlds_gen(env, o, srows, W)
        ww = self._last_world_w

        # --- Stage 1: Depth-1 CRN screening over reasonable root actions (+ optional Gumbel exploratory slot!) ---
        own_mask = select_support(p0, own_leg, c.k_own, c.mass_own)
        if c.pdeep_exp_slot:
            rem_leg = own_leg & (~own_mask)
            has_rem = rem_leg.any(dim=-1)
            if bool(has_rem.any()):
                u_g = torch.rand((N, 9), generator=self.gen, dtype=torch.float32).clamp(1e-6, 1.0 - 1e-6).to(dev)
                gumbel = -torch.log(-torch.log(u_g))
                sc_exp = (p0.clamp_min(1e-6).log() + gumbel).masked_fill(~rem_leg, float("-inf"))
                exp_a = sc_exp.argmax(dim=-1)
                own_mask = own_mask.clone()
                hr_idx = torch.nonzero(has_rem).reshape(-1)
                own_mask[hr_idx, exp_a[hr_idx]] = True
        opp_mask = select_support(q0, opp_leg, c.k_opp, c.mass_opp)
        cells = own_mask[:, None, :, None] & opp_mask[:, :, None, :]
        ir, iw, ia, ib = torch.nonzero(cells, as_tuple=True)
        C1 = int(ir.numel())
        if C1 == 0:
            return p0, torch.zeros_like(p0), torch.zeros(N, dtype=torch.float32, device=dev)

        M1 = C1 * S1
        assert next_node + M1 <= self.tree_cap, f"tree overflow in pdeep ply1: {next_node}+{M1} > {self.tree_cap}"
        c1_ids = torch.arange(next_node, next_node + M1, dtype=torch.int32)
        next_node += M1

        ir_c0, iw_c0 = ir.cpu(), iw.cpu()
        ia_c0, ib_c0 = ia.cpu(), ib.cpu()
        ir_c = ir_c0.repeat_interleave(S1)
        iw_c = iw_c0.repeat_interleave(S1)
        ib_c_l = ib_c0.repeat_interleave(S1)
        is_c = torch.arange(S1).repeat(C1)
        me_c = (srows.cpu()[ir_c] % 2).long()
        ia_u = ia_c0.repeat_interleave(S1).to(torch.uint8)
        ib_u = ib_c_l.to(torch.uint8)
        a1 = torch.where(me_c == 0, ia_u, ib_u)
        a2 = torch.where(me_c == 1, ia_u, ib_u)
        # CRN dice shared across competing own actions a facing the same (root, world, opp_action, dice_slot)
        dice_tbl = nonzero_seeds((N, W, 9, S1), self.gen)
        dice1 = dice_tbl[ir_c, iw_c, ib_c_l, is_c]
        S_fine = max(0, int(c.pdeep_lazy_s_fine))
        p1_parents = root_ids[ir_c, iw_c]
        p1_copy = (c.pdeep_depth >= 2 or S_fine > 0)
        ob1 = yield (lambda: self._tree_step_copy(env, p1_parents, c1_ids, a1, a2, dice1, copy=p1_copy))

        ended1 = ob1["ended"].bool()
        out1 = ob1["outcome"].float()
        own_r1 = 2 * torch.arange(M1) + me_c
        opp_r1 = 2 * torch.arange(M1) + (1 - me_c)
        v_own1 = ob1["valid"][own_r1].bool()
        v_opp1 = ob1["valid"][opp_r1].bool()

        val1 = torch.where(me_c == 0, out1, -out1).to(dev)
        p1_own = torch.zeros((M1, 9), dtype=torch.float32, device=dev)
        p1_opp = torch.zeros((M1, 9), dtype=torch.float32, device=dev)
        leg1_own = ob1["legal"][own_r1].bool().to(dev)
        leg1_opp = ob1["legal"][opp_r1].bool().to(dev)
        h1_own = None if self.runner.is_loxias else torch.zeros((M1, self.runner.d), dtype=torch.float32, device=dev)
        h1_opp = None if self.runner.is_loxias else torch.zeros((M1, self.runner.d), dtype=torch.float32, device=dev)

        need_o1 = (~ended1) & v_own1
        need_p1_now = (~ended1) & (v_opp1 if c.two_sided else ((~v_own1) & v_opp1))
        opp1_evaled = torch.zeros(M1, dtype=torch.bool)
        vo1 = torch.zeros(M1, dtype=torch.float32, device=dev)
        vp1 = torch.zeros(M1, dtype=torch.float32, device=dev)

        ix_o1 = torch.nonzero(need_o1).reshape(-1)
        ix_p1 = torch.nonzero(need_p1_now).reshape(-1)
        no1_k, np1_k = int(ix_o1.numel()), int(ix_p1.numel())
        if no1_k + np1_k > 0:
            rows_1 = torch.cat([own_r1[ix_o1], opp_r1[ix_p1]], 0) if (no1_k > 0 and np1_k > 0) else (own_r1[ix_o1] if no1_k > 0 else opp_r1[ix_p1])
            if self.runner.is_loxias:
                h_1 = None
            else:
                hp = []
                if no1_k > 0:
                    hp.append(h_own[ir_c[ix_o1].to(dev)])
                if np1_k > 0:
                    hp.append(h_opp[ir_c[ix_p1].to(dev), iw_c[ix_p1].to(dev)])
                h_1 = torch.cat(hp, 0)
            lg_1, v_1, hn_1 = self._eval_rows(ob1, rows_1, h_1)
            if no1_k > 0:
                ix_d = ix_o1.to(dev)
                p1_own[ix_d] = torch.softmax(lg_1[:no1_k].masked_fill(~leg1_own[ix_d], float("-inf")), dim=-1).nan_to_num(0.0)
                vo1[ix_d] = v_1[:no1_k]
                if h1_own is not None and hn_1 is not None:
                    h1_own[ix_d] = hn_1[:no1_k]
            if np1_k > 0:
                ix_d = ix_p1.to(dev)
                lg_p = lg_1[no1_k:]
                if c.opp_temp != 1.0 and c.opp_temp > 0.0:
                    lg_p = lg_p / float(c.opp_temp)
                p1_opp[ix_d] = torch.softmax(lg_p.masked_fill(~leg1_opp[ix_d], float("-inf")), dim=-1).nan_to_num(0.0)
                vp1[ix_d] = -v_1[no1_k:]
                opp1_evaled[ix_p1] = True
                if h1_opp is not None and hn_1 is not None:
                    h1_opp[ix_d] = hn_1[no1_k:]

        ended1_d = ended1.to(dev)
        no1_d, np1_d = need_o1.to(dev), ((~ended1) & v_opp1).to(dev)
        np1_now_d = need_p1_now.to(dev)
        both1 = no1_d & np1_now_d
        heur1 = torch.where(
            both1, 0.5 * (vo1 + vp1) if c.two_sided else vo1,
            torch.where(no1_d, vo1, torch.where(np1_now_d, vp1, torch.zeros_like(val1))),
        )
        val1 = torch.where(ended1_d, val1, heur1)

        # Build Stage-1 payoff matrix [N, W, 9, 9]
        M1_mat = torch.zeros((N, W, 9, 9), dtype=torch.float32, device=dev)
        M1_mat[ir, iw, ia, ib] = val1.view(C1, S1).mean(dim=-1)

        ts = time.perf_counter()
        x1, q1, v1, y1 = self._solve_pdeep_stage(
            M1_mat, p0, q0, own_mask, opp_mask,
            solver=c.pdeep_root_solver, tau=c.tau, tau_opp=c.tau_opp, world_w=ww,
            minimax_alpha=c.pdeep_minimax_alpha, world_cvar=c.pdeep_world_cvar,
            value_scale=c.puct_value_scale,
        )
        self.stats["solve_s"] += time.perf_counter() - ts

        # --- Optional Coarse-to-Fine Lazy Chance Upgrade (+ 1-Step Support-Shift Guard + Lossless Leaf Cache!) ---
        if S_fine > 0:
            use_leaf_cache = self.runner.is_loxias and (not c.two_sided)
            leaf_cache: dict[bytes, float] = {}
            if use_leaf_cache:
                valid_c1 = (~ended1) & v_own1
                if bool(valid_c1.any()):
                    vc1_idx = torch.nonzero(valid_c1).reshape(-1)
                    vc1_rows = own_r1[vc1_idx].numpy()
                    vc1_keys = _pack_leaf_keys(ob1["ids"].numpy(), ob1["floats"].numpy(), vc1_rows)
                    vc1_vals = val1[vc1_idx.to(dev)].cpu().tolist()
                    leaf_cache = dict(zip(vc1_keys, vc1_vals))
            upgraded = torch.zeros((N, W, 9, 9), dtype=torch.bool, device=dev)
            delta_lc = float(c.pdeep_lazy_delta)
            dice_fine_tbl = nonzero_seeds((N, W, 9, S_fine), self.gen)
            for pass_idx in range(2):  # pass 0 = main Pass 2, pass 1 = 1-step support-shift guard
                cut = delta_lc if pass_idx == 0 else 0.5 * delta_lc
                q1_w = (M1_mat @ y1.unsqueeze(-1)).squeeze(-1)  # [N, W, 9]
                best_q1_g = q1.masked_fill(~own_mask, float("-inf")).max(dim=-1, keepdim=True).values
                best_q1_w = q1_w.masked_fill(~own_mask[:, None, :], float("-inf")).max(dim=-1, keepdim=True).values
                sel_r = own_mask[:, None, :] & ((q1[:, None, :] >= best_q1_g[:, None, :] - cut) | (q1_w >= best_q1_w - cut))
                sel_c = opp_mask & ((q0 >= 0.04) | (y1 >= 0.04))
                # Ensure at least 1 opponent column per world if all <0.04
                no_c = ~sel_c.any(dim=-1, keepdim=True)
                sel_c = torch.where(no_c, opp_mask, sel_c)
                need_up = cells & sel_r[:, :, :, None] & sel_c[:, :, None, :] & (~upgraded)
                ur, uw, ua, ub = torch.nonzero(need_up, as_tuple=True)
                U = int(ur.numel())
                if U == 0:
                    break
                if pass_idx == 1:
                    self.stats["pdeep_guard_fires"] = self.stats.get("pdeep_guard_fires", 0) + int(need_up.any(dim=(1, 2, 3)).sum())
                MU = U * S_fine
                assert next_node + MU <= self.tree_cap, f"tree overflow in pdeep lazy fine: {next_node}+{MU} > {self.tree_cap}"
                cu_ids = torch.arange(next_node, next_node + MU, dtype=torch.int32)
                next_node += MU
                ur_c0, uw_c0, ua_c0, ub_c0 = ur.cpu(), uw.cpu(), ua.cpu(), ub.cpu()
                ur_c = ur_c0.repeat_interleave(S_fine)
                uw_c = uw_c0.repeat_interleave(S_fine)
                ub_cl = ub_c0.repeat_interleave(S_fine)
                us_c = torch.arange(S_fine).repeat(U)
                me_u = (srows.cpu()[ur_c] % 2).long()
                ua_u = ua_c0.repeat_interleave(S_fine).to(torch.uint8)
                ub_u = ub_cl.to(torch.uint8)
                a1_u = torch.where(me_u == 0, ua_u, ub_u)
                a2_u = torch.where(me_u == 1, ua_u, ub_u)
                d_u = dice_fine_tbl[ur_c, uw_c, ub_cl, us_c]
                pu_parents = root_ids[ur_c, uw_c]
                ob_u = yield (lambda: self._tree_step_copy(env, pu_parents, cu_ids, a1_u, a2_u, d_u, copy=False))

                if use_leaf_cache:
                    end_u_t = ob_u["ended"].bool()
                    out_u_t = ob_u["outcome"].float()
                    own_ru = 2 * torch.arange(MU) + me_u
                    opp_ru = 2 * torch.arange(MU) + (1 - me_u)
                    vo_u_t = ob_u["valid"][own_ru].bool()
                    vp_u_t = ob_u["valid"][opp_ru].bool()
                    vals_u_l = [0.0] * MU
                    if bool(end_u_t.any()):
                        end_idx = torch.nonzero(end_u_t).reshape(-1)
                        end_v = torch.where(me_u[end_idx] == 0, out_u_t[end_idx], -out_u_t[end_idx]).tolist()
                        for pos, vv in zip(end_idx.tolist(), end_v):
                            vals_u_l[pos] = vv

                    own_cand_t = (~end_u_t) & vo_u_t
                    miss_own_rows: list[int] = []
                    miss_own_pos: list[int] = []
                    miss_own_keys: list[bytes] = []
                    batch_k_map: dict[bytes, int] = {}
                    batch_followers: list[tuple[int, int]] = []
                    hits_u = 0
                    if bool(own_cand_t.any()):
                        oc_idx = torch.nonzero(own_cand_t).reshape(-1)
                        oc_rows = own_ru[oc_idx].numpy()
                        oc_keys = _pack_leaf_keys(ob_u["ids"].numpy(), ob_u["floats"].numpy(), oc_rows)
                        oc_pos = oc_idx.tolist()
                        oc_rows_l = oc_rows.tolist()
                        lc_get = leaf_cache.get
                        bm_get = batch_k_map.get
                        for pos, ri, kb in zip(oc_pos, oc_rows_l, oc_keys):
                            cv = lc_get(kb)
                            if cv is not None:
                                vals_u_l[pos] = cv
                                hits_u += 1
                            else:
                                b_idx = bm_get(kb)
                                if b_idx is not None:
                                    batch_followers.append((pos, b_idx))
                                    hits_u += 1
                                else:
                                    batch_k_map[kb] = len(miss_own_rows)
                                    miss_own_rows.append(ri)
                                    miss_own_pos.append(pos)
                                    miss_own_keys.append(kb)

                    opp_cand_t = (~end_u_t) & (~vo_u_t) & vp_u_t
                    miss_opp_pos = torch.nonzero(opp_cand_t).reshape(-1).tolist() if bool(opp_cand_t.any()) else []
                    miss_opp_rows = opp_ru[opp_cand_t].tolist() if miss_opp_pos else []

                    self.stats["pdeep_cache_hits"] = self.stats.get("pdeep_cache_hits", 0) + hits_u
                    if miss_own_rows:
                        _, v_mo, _ = self._eval_rows(ob_u, torch.tensor(miss_own_rows, dtype=torch.long), None)
                        v_mo_l = v_mo.cpu().tolist()
                        for pos, kb, vv in zip(miss_own_pos, miss_own_keys, v_mo_l):
                            vals_u_l[pos] = vv
                            leaf_cache[kb] = vv
                        for mi_f, b_idx in batch_followers:
                            vals_u_l[mi_f] = v_mo_l[b_idx]
                    if miss_opp_rows:
                        _, v_mp, _ = self._eval_rows(ob_u, torch.tensor(miss_opp_rows, dtype=torch.long), None)
                        for pos, vv in zip(miss_opp_pos, v_mp.cpu().tolist()):
                            vals_u_l[pos] = -vv
                    v_u = torch.tensor(vals_u_l, dtype=torch.float32, device=dev)
                else:
                    ho_u = None if h_own is None else h_own[ur_c.to(dev)]
                    hp_u = None if h_opp is None else h_opp[ur_c.to(dev), uw_c.to(dev)]
                    v_u, next_node = self._eval_leaves(env, ob_u, cu_ids, me_u, ho_u, hp_u, next_node, False, c.two_sided)

                v_u_mean = v_u.view(U, S_fine).mean(dim=-1)
                M1_mat[ur, uw, ua, ub] = (S1 * M1_mat[ur, uw, ua, ub] + S_fine * v_u_mean) / float(S1 + S_fine)
                upgraded |= need_up
                ts = time.perf_counter()
                x1, q1, v1, y1 = self._solve_pdeep_stage(
                    M1_mat, p0, q0, own_mask, opp_mask,
                    solver=c.pdeep_root_solver, tau=c.tau, tau_opp=c.tau_opp, world_w=ww,
                    minimax_alpha=c.pdeep_minimax_alpha, world_cvar=c.pdeep_world_cvar,
                    value_scale=c.puct_value_scale,
                )
                self.stats["solve_s"] += time.perf_counter() - ts

        m1_base_mat = M1_mat.clone()
        val1_base_mean = val1.view(C1, S1).mean(dim=-1)

        # --- Iterative Pruning: discard suboptimal own actions and low-importance opponent replies ---
        q1_m = q1.masked_fill(~own_mask, float("-inf"))
        best_q1 = q1_m.max(dim=-1, keepdim=True).values
        # Rank own actions by combined score (prior-aware when prior_value or qre_blend, else q1)
        if c.pdeep_root_solver in ("prior_value", "qre_blend"):
            rank_sc = (p0.clamp_min(1e-6).log() + (0.5 * float(c.puct_value_scale)) * (q1 - best_q1)).masked_fill(~own_mask, float("-inf"))
            best_sc = rank_sc.max(dim=-1, keepdim=True).values
            within_m1 = (best_q1 - q1) <= float(c.pdeep_margin1)
            # Also keep top move even if prior slightly disagrees
            order1 = torch.argsort(rank_sc, dim=-1, descending=True)
            ranks1 = torch.argsort(order1, dim=-1)
            surv_own = own_mask & (ranks1 < max(1, int(c.pdeep_keep_own))) & (within_m1 | (ranks1 == 0))
        else:
            order1 = torch.argsort(q1_m, dim=-1, descending=True)
            ranks1 = torch.argsort(order1, dim=-1)
            surv_own = own_mask & (ranks1 < max(1, int(c.pdeep_keep_own))) & (((best_q1 - q1) <= float(c.pdeep_margin1)) | (ranks1 == 0))

        need_d2 = surv_own.sum(dim=-1) >= 2  # [N] contested roots that actually need depth-2 resolution!
        n_d2_roots = int(need_d2.sum())
        self.stats["pdeep_d1_exits"] = self.stats.get("pdeep_d1_exits", 0) + (N - n_d2_roots)
        self.stats["pdeep_d2_roots"] = self.stats.get("pdeep_d2_roots", 0) + n_d2_roots
        if n_d2_roots == 0 or c.pdeep_depth < 2:
            self.stats["depth_sum"] = self.stats.get("depth_sum", 0) + N
            self.stats["depth_cnt"] = self.stats.get("depth_cnt", 0) + N
            pol_out = self._merge_tail_policy(x1, p0, own_mask)
            return (pol_out, q1, v1, surv_own) if return_surv else (pol_out, q1, v1)

        # Prune opponent replies per (root, world) to top pdeep_keep_opp by y1 importance
        y1_m = y1.masked_fill(~opp_mask, -1.0)
        opp_order = torch.argsort(y1_m, dim=-1, descending=True)
        opp_ranks = torch.argsort(opp_order, dim=-1)
        surv_opp = opp_mask & (opp_ranks < max(1, int(c.pdeep_keep_opp)))

        # Identify surviving non-terminal ply-1 nodes (dice slots 0..S2-1) to expand into depth 2
        cell_surv = need_d2[ir] & surv_own[ir, ia] & surv_opp[ir, iw, ib]  # [C1]
        node_surv = cell_surv.repeat_interleave(S1) & (is_c.to(dev) < S2) & (~ended1_d)  # [M1]
        surv_m1 = torch.nonzero(node_surv).reshape(-1)  # [B2] on dev
        B2 = int(surv_m1.numel())
        if B2 == 0:
            self.stats["depth_sum"] = self.stats.get("depth_sum", 0) + N
            self.stats["depth_cnt"] = self.stats.get("depth_cnt", 0) + N
            pol_out = self._merge_tail_policy(x1, p0, own_mask)
            return (pol_out, q1, v1, surv_own) if return_surv else (pol_out, q1, v1)

        # --- Stage 2: Depth-2 expansion ONLY on surviving contested branches ---
        surv_m1_c = surv_m1.cpu()
        need_p1_lazy = v_opp1[surv_m1_c] & (~opp1_evaled[surv_m1_c])
        if bool(need_p1_lazy.any()):
            lz_m1 = surv_m1_c[need_p1_lazy]
            lz_d = lz_m1.to(dev)
            hi = None if h_opp is None else h_opp[ir_c[lz_m1].to(dev), iw_c[lz_m1].to(dev)]
            lg_i, _, hn_i = self._eval_rows(ob1, opp_r1[lz_m1], hi)
            if c.opp_temp != 1.0 and c.opp_temp > 0.0:
                lg_i = lg_i / float(c.opp_temp)
            p1_opp[lz_d] = torch.softmax(lg_i.masked_fill(~leg1_opp[lz_d], float("-inf")), dim=-1).nan_to_num(0.0)
            if h1_opp is not None and hn_i is not None:
                h1_opp[lz_d] = hn_i

        b2_no = no1_d[surv_m1]
        b2_np = np1_d[surv_m1]
        b2_leg_o = leg1_own[surv_m1].clone()
        b2_leg_p = leg1_opp[surv_m1].clone()
        b2_leg_o[~b2_no] = False
        b2_leg_o[~b2_no, 0] = True
        b2_leg_p[~b2_np] = False
        b2_leg_p[~b2_np, 0] = True
        b2_po = normalize_masked(p1_own[surv_m1], b2_leg_o)
        b2_pp = normalize_masked(p1_opp[surv_m1], b2_leg_p)

        m2_own = select_support(b2_po, b2_leg_o, c.pdeep_k2_own, c.mass2)
        m2_opp = select_support(b2_pp, b2_leg_p, c.pdeep_k2_opp, c.mass2)
        cells2 = m2_own[:, :, None] & m2_opp[:, None, :]  # [B2, 9, 9]
        jb, ja2, jb2 = torch.nonzero(cells2, as_tuple=True)
        C2 = int(jb.numel())

        assert next_node + C2 <= self.tree_cap, f"tree overflow in pdeep ply2: {next_node}+{C2} > {self.tree_cap}"
        c2_ids = torch.arange(next_node, next_node + C2, dtype=torch.int32)
        next_node += C2
        jb_c = jb.cpu()
        m1_of_c2 = surv_m1_c[jb_c]
        me2_c = me_c[m1_of_c2]
        ja2_u, jb2_u = ja2.to(torch.uint8).cpu(), jb2.to(torch.uint8).cpu()
        a1_2 = torch.where(me2_c == 0, ja2_u, jb2_u)
        a2_2 = torch.where(me2_c == 1, ja2_u, jb2_u)
        dice2 = nonzero_seeds((B2,), self.gen)[jb_c]
        p2_parents = c1_ids[m1_of_c2]
        p2_copy = (c.pdeep_depth >= 3 or c.pdeep_ata_roll_plies > 0)
        ob2 = yield (lambda: self._tree_step_copy(env, p2_parents, c2_ids, a1_2, a2_2, dice2, copy=p2_copy))

        ended2 = ob2["ended"].bool()
        out2 = ob2["outcome"].float()
        own_r2 = 2 * torch.arange(C2) + me2_c
        opp_r2 = 2 * torch.arange(C2) + (1 - me2_c)
        v_own2 = ob2["valid"][own_r2].bool()
        v_opp2 = ob2["valid"][opp_r2].bool()

        v2_leaf = torch.where(me2_c == 0, out2, -out2).to(dev)
        p2_own = torch.zeros((C2, 9), dtype=torch.float32, device=dev) if c.pdeep_depth >= 3 else None
        p2_opp = torch.zeros((C2, 9), dtype=torch.float32, device=dev) if c.pdeep_depth >= 3 else None
        leg2_own = ob2["legal"][own_r2].bool().to(dev) if c.pdeep_depth >= 3 else None
        leg2_opp = ob2["legal"][opp_r2].bool().to(dev) if c.pdeep_depth >= 3 else None
        h2_own = None if (self.runner.is_loxias or c.pdeep_depth < 3) else torch.zeros((C2, self.runner.d), dtype=torch.float32, device=dev)
        h2_opp = None if (self.runner.is_loxias or c.pdeep_depth < 3) else torch.zeros((C2, self.runner.d), dtype=torch.float32, device=dev)

        need_o2 = (~ended2) & v_own2
        need_p2_now = (~ended2) & (v_opp2 if c.two_sided else ((~v_own2) & v_opp2))
        opp2_evaled = torch.zeros(C2, dtype=torch.bool)
        vo2 = torch.zeros(C2, dtype=torch.float32, device=dev)
        vp2 = torch.zeros(C2, dtype=torch.float32, device=dev)

        ix_o2 = torch.nonzero(need_o2).reshape(-1)
        ix_p2 = torch.nonzero(need_p2_now).reshape(-1)
        no2_k, np2_k = int(ix_o2.numel()), int(ix_p2.numel())
        if no2_k + np2_k > 0:
            rows_2 = torch.cat([own_r2[ix_o2], opp_r2[ix_p2]], 0) if (no2_k > 0 and np2_k > 0) else (own_r2[ix_o2] if no2_k > 0 else opp_r2[ix_p2])
            if self.runner.is_loxias:
                h_2 = None
            else:
                hp = []
                if no2_k > 0:
                    hp.append(h1_own[m1_of_c2[ix_o2].to(dev)])
                if np2_k > 0:
                    hp.append(h1_opp[m1_of_c2[ix_p2].to(dev)])
                h_2 = torch.cat(hp, 0)
            lg_2, v_2, hn_2 = self._eval_rows(ob2, rows_2, h_2)
            if no2_k > 0:
                ix_d = ix_o2.to(dev)
                vo2[ix_d] = v_2[:no2_k]
                if p2_own is not None:
                    p2_own[ix_d] = torch.softmax(lg_2[:no2_k].masked_fill(~leg2_own[ix_d], float("-inf")), dim=-1).nan_to_num(0.0)
                if h2_own is not None and hn_2 is not None:
                    h2_own[ix_d] = hn_2[:no2_k]
            if np2_k > 0:
                ix_d = ix_p2.to(dev)
                vp2[ix_d] = -v_2[no2_k:]
                opp2_evaled[ix_p2] = True
                if p2_opp is not None:
                    lg_p = lg_2[no2_k:]
                    if c.opp_temp != 1.0 and c.opp_temp > 0.0:
                        lg_p = lg_p / float(c.opp_temp)
                    p2_opp[ix_d] = torch.softmax(lg_p.masked_fill(~leg2_opp[ix_d], float("-inf")), dim=-1).nan_to_num(0.0)
                if h2_opp is not None and hn_2 is not None:
                    h2_opp[ix_d] = hn_2[no2_k:]

        ended2_d = ended2.to(dev)
        no2_d = need_o2.to(dev)
        np2_now_d = need_p2_now.to(dev)
        both2 = no2_d & np2_now_d
        heur2 = torch.where(
            both2, 0.5 * (vo2 + vp2) if c.two_sided else vo2,
            torch.where(no2_d, vo2, torch.where(np2_now_d, vp2, torch.zeros_like(v2_leaf))),
        )
        v2_leaf = torch.where(ended2_d, v2_leaf, heur2)
        if c.pdeep_depth == 2 and c.pdeep_ata_roll_plies > 0 and C2 > 0:
            v2_roll = self._continue_ata_rollout(
                env, c2_ids, ob2, me2_c,
                None if h1_own is None else h1_own[m1_of_c2.to(dev)],
                None if h1_opp is None else h1_opp[m1_of_c2.to(dev)],
                next_node, int(c.pdeep_ata_roll_plies),
            )
            v2_leaf = torch.where(ended2_d, v2_leaf, (1.0 - float(c.pdeep_lam)) * v2_leaf + float(c.pdeep_lam) * v2_roll)

        M2_sub = torch.zeros((B2, 1, 9, 9), dtype=torch.float32, device=dev)
        M2_sub[jb, 0, ja2, jb2] = v2_leaf
        ts = time.perf_counter()
        x2_in, _, v2_eq, y2_in = self._solve_pdeep_stage(
            M2_sub, b2_po, b2_pp[:, None, :], m2_own, m2_opp[:, None, :],
            solver=c.pdeep_inner_solver, tau=c.pdeep_tau_inner, tau_opp=c.pdeep_tau_inner,
            world_w=None, minimax_alpha=c.pdeep_minimax_alpha, value_scale=c.puct_value_scale,
        )
        self.stats["solve_s"] += time.perf_counter() - ts

        lam = float(c.pdeep_lam)
        val1_d2 = val1.clone()
        val1_d2[surv_m1] = (1.0 - lam) * val1[surv_m1] + lam * v2_eq
        M2_mat = m1_base_mat.clone()
        M2_mat[ir, iw, ia, ib] = M2_mat[ir, iw, ia, ib] + (val1_d2.view(C1, S1).mean(dim=-1) - val1_base_mean)

        ts = time.perf_counter()
        x2, q2, v2, _ = self._solve_pdeep_stage(
            M2_mat, p0, q0, surv_own, opp_mask,
            solver=c.pdeep_root_solver, tau=c.tau, tau_opp=c.tau_opp, world_w=ww,
            minimax_alpha=c.pdeep_minimax_alpha, world_cvar=c.pdeep_world_cvar,
            value_scale=c.puct_value_scale,
        )
        self.stats["solve_s"] += time.perf_counter() - ts

        # --- Stage 3 (& optional Stage 4): Depth-3 / Depth-4 PV resolution ONLY on razor-close roots ---
        n_d3_roots = 0
        n_d4_roots = 0
        if c.pdeep_depth >= 3 and B2 > 0:
            q2_m = q2.masked_fill(~surv_own, float("-inf"))
            top2_q2 = torch.topk(q2_m, k=2, dim=-1).values
            need_d3 = need_d2 & ((top2_q2[:, 0] - top2_q2[:, 1]) <= float(c.pdeep_margin2))
            n_d3_roots = int(need_d3.sum())
            self.stats["pdeep_d3_roots"] = self.stats.get("pdeep_d3_roots", 0) + n_d3_roots
            if n_d3_roots > 0:
                b2_root = ir_c[surv_m1_c].to(dev)  # [B2]
                c2_in_d3 = need_d3[b2_root[jb]] & (~ended2_d)
                # Rank ply-2 cells per B2 node by ply-2 equilibrium PV weight x2_in * y2_in
                pv_w = (x2_in[jb, ja2] * y2_in[jb, 0, jb2]).masked_fill(~c2_in_d3, -1.0)
                dense_pv = torch.full((B2, 81), -1.0, device=dev)
                dense_c2 = torch.full((B2, 81), -1, dtype=torch.long, device=dev)
                dense_pv[jb, ja2 * 9 + jb2] = pv_w
                dense_c2[jb, ja2 * 9 + jb2] = torch.arange(C2, device=dev)
                K_pv = min(max(1, int(c.pdeep_pv3_cells)), 81)
                tp3, tab3 = torch.topk(dense_pv, k=K_pv, dim=-1)
                pv3_valid = tp3 >= 0.0
                pv3_cidx = dense_c2.gather(1, tab3)[pv3_valid]  # [B3] indices into 0..C2-1
                B3 = int(pv3_cidx.numel())
                if B3 > 0:
                    pv3_c = pv3_cidx.cpu()
                    need_p2_lz = v_opp2[pv3_c] & (~opp2_evaled[pv3_c])
                    if bool(need_p2_lz.any()):
                        lz2 = pv3_c[need_p2_lz]
                        lz2_d = lz2.to(dev)
                        hi = None if h1_opp is None else h1_opp[m1_of_c2[lz2].to(dev)]
                        lg_i, _, hn_i = self._eval_rows(ob2, opp_r2[lz2], hi)
                        if c.opp_temp != 1.0 and c.opp_temp > 0.0:
                            lg_i = lg_i / float(c.opp_temp)
                        p2_opp[lz2_d] = torch.softmax(lg_i.masked_fill(~leg2_opp[lz2_d], float("-inf")), dim=-1).nan_to_num(0.0)
                        if h2_opp is not None and hn_i is not None:
                            h2_opp[lz2_d] = hn_i

                    b3_no = no2_d[pv3_cidx]
                    b3_np = ((~ended2) & v_opp2).to(dev)[pv3_cidx]
                    b3_lo = leg2_own[pv3_cidx].clone()
                    b3_lp = leg2_opp[pv3_cidx].clone()
                    b3_lo[~b3_no] = False
                    b3_lo[~b3_no, 0] = True
                    b3_lp[~b3_np] = False
                    b3_lp[~b3_np, 0] = True
                    b3_po = normalize_masked(p2_own[pv3_cidx], b3_lo)
                    b3_pp = normalize_masked(p2_opp[pv3_cidx], b3_lp)
                    m3_own = select_support(b3_po, b3_lo, c.pdeep_k3_own, c.mass2)
                    m3_opp = select_support(b3_pp, b3_lp, c.pdeep_k3_opp, c.mass2)
                    cells3 = m3_own[:, :, None] & m3_opp[:, None, :]
                    kb, ka3, kb3 = torch.nonzero(cells3, as_tuple=True)
                    C3 = int(kb.numel())
                    if C3 > 0:
                        assert next_node + C3 <= self.tree_cap, f"tree overflow in pdeep ply3: {next_node}+{C3} > {self.tree_cap}"
                        c3_ids = torch.arange(next_node, next_node + C3, dtype=torch.int32)
                        next_node += C3
                        kb_c = kb.cpu()
                        c2_of_c3 = pv3_c[kb_c]
                        me3_c = me2_c[c2_of_c3]
                        ka3_u, kb3_u = ka3.to(torch.uint8).cpu(), kb3.to(torch.uint8).cpu()
                        a1_3 = torch.where(me3_c == 0, ka3_u, kb3_u)
                        a2_3 = torch.where(me3_c == 1, ka3_u, kb3_u)
                        dice3 = nonzero_seeds((B3,), self.gen)[kb_c]
                        p3_parents = c2_ids[c2_of_c3]
                        p3_copy = (c.pdeep_depth >= 4)
                        ob3 = yield (lambda: self._tree_step_copy(env, p3_parents, c3_ids, a1_3, a2_3, dice3, copy=p3_copy))
                        h3_o = None if h2_own is None else h2_own[pv3_cidx[kb]]
                        h3_p = None if h2_opp is None else h2_opp[pv3_cidx[kb]]

                        if c.pdeep_depth >= 4:
                            ended3 = ob3["ended"].bool()
                            out3 = ob3["outcome"].float()
                            own_r3 = 2 * torch.arange(C3) + me3_c
                            opp_r3 = 2 * torch.arange(C3) + (1 - me3_c)
                            v_own3 = ob3["valid"][own_r3].bool()
                            v_opp3 = ob3["valid"][opp_r3].bool()
                            v3_leaf = torch.where(me3_c == 0, out3, -out3).to(dev)
                            p3_own = torch.zeros((C3, 9), dtype=torch.float32, device=dev)
                            p3_opp = torch.zeros((C3, 9), dtype=torch.float32, device=dev)
                            leg3_own = ob3["legal"][own_r3].bool().to(dev)
                            leg3_opp = ob3["legal"][opp_r3].bool().to(dev)
                            h3_own_out = None if self.runner.is_loxias else torch.zeros((C3, self.runner.d), dtype=torch.float32, device=dev)
                            h3_opp_out = None if self.runner.is_loxias else torch.zeros((C3, self.runner.d), dtype=torch.float32, device=dev)
                            need_o3 = (~ended3) & v_own3
                            need_p3_now = (~ended3) & (v_opp3 if c.two_sided else ((~v_own3) & v_opp3))
                            opp3_evaled = torch.zeros(C3, dtype=torch.bool)
                            vo3 = torch.zeros(C3, dtype=torch.float32, device=dev)
                            vp3 = torch.zeros(C3, dtype=torch.float32, device=dev)
                            if bool(need_o3.any()):
                                ix = torch.nonzero(need_o3).reshape(-1)
                                ix_d = ix.to(dev)
                                hi = None if h3_o is None else h3_o[ix_d]
                                lg_i, v_i, hn_i = self._eval_rows(ob3, own_r3[ix], hi)
                                vo3[ix_d] = v_i
                                p3_own[ix_d] = torch.softmax(lg_i.masked_fill(~leg3_own[ix_d], float("-inf")), dim=-1).nan_to_num(0.0)
                                if h3_own_out is not None and hn_i is not None:
                                    h3_own_out[ix_d] = hn_i
                            if bool(need_p3_now.any()):
                                ix = torch.nonzero(need_p3_now).reshape(-1)
                                ix_d = ix.to(dev)
                                hi = None if h3_p is None else h3_p[ix_d]
                                lg_i, v_i, hn_i = self._eval_rows(ob3, opp_r3[ix], hi)
                                vp3[ix_d] = -v_i
                                opp3_evaled[ix] = True
                                if c.opp_temp != 1.0 and c.opp_temp > 0.0:
                                    lg_i = lg_i / float(c.opp_temp)
                                p3_opp[ix_d] = torch.softmax(lg_i.masked_fill(~leg3_opp[ix_d], float("-inf")), dim=-1).nan_to_num(0.0)
                                if h3_opp_out is not None and hn_i is not None:
                                    h3_opp_out[ix_d] = hn_i
                            ended3_d = ended3.to(dev)
                            no3_d = need_o3.to(dev)
                            np3_now_d = need_p3_now.to(dev)
                            both3 = no3_d & np3_now_d
                            heur3 = torch.where(
                                both3, 0.5 * (vo3 + vp3) if c.two_sided else vo3,
                                torch.where(no3_d, vo3, torch.where(np3_now_d, vp3, torch.zeros_like(v3_leaf))),
                            )
                            v3_leaf = torch.where(ended3_d, v3_leaf, heur3)
                        else:
                            v3_leaf, next_node = self._eval_leaves(env, ob3, c3_ids, me3_c, h3_o, h3_p, next_node, False, c.two_sided)
                            if c.pdeep_ata_roll_plies > 0:
                                v3_roll = self._continue_ata_rollout(env, c3_ids, ob3, me3_c, h3_o, h3_p, next_node, int(c.pdeep_ata_roll_plies))
                                e3_d = ob3["ended"].bool().to(dev)
                                v3_leaf = torch.where(e3_d, v3_leaf, (1.0 - lam) * v3_leaf + lam * v3_roll)

                        M3_sub = torch.zeros((B3, 1, 9, 9), dtype=torch.float32, device=dev)
                        M3_sub[kb, 0, ka3, kb3] = v3_leaf
                        ts = time.perf_counter()
                        x3_in, _, v3_eq, y3_in = self._solve_pdeep_stage(
                            M3_sub, b3_po, b3_pp[:, None, :], m3_own, m3_opp[:, None, :],
                            solver=c.pdeep_inner_solver, tau=c.pdeep_tau_inner, tau_opp=c.pdeep_tau_inner,
                            world_w=None, minimax_alpha=c.pdeep_minimax_alpha, value_scale=c.puct_value_scale,
                        )
                        v2_leaf_upd = v2_leaf.clone()
                        v2_leaf_upd[pv3_cidx] = (1.0 - lam) * v2_leaf[pv3_cidx] + lam * v3_eq
                        M2_sub2 = torch.zeros((B2, 1, 9, 9), dtype=torch.float32, device=dev)
                        M2_sub2[jb, 0, ja2, jb2] = v2_leaf_upd
                        _, _, v2_eq2, _ = self._solve_pdeep_stage(
                            M2_sub2, b2_po, b2_pp[:, None, :], m2_own, m2_opp[:, None, :],
                            solver=c.pdeep_inner_solver, tau=c.pdeep_tau_inner, tau_opp=c.pdeep_tau_inner,
                            world_w=None, minimax_alpha=c.pdeep_minimax_alpha, value_scale=c.puct_value_scale,
                        )
                        val1_d3 = val1.clone()
                        val1_d3[surv_m1] = (1.0 - lam) * val1[surv_m1] + lam * v2_eq2
                        M3_mat = m1_base_mat.clone()
                        M3_mat[ir, iw, ia, ib] = M3_mat[ir, iw, ia, ib] + (val1_d3.view(C1, S1).mean(dim=-1) - val1_base_mean)
                        x2, q2, v2, _ = self._solve_pdeep_stage(
                            M3_mat, p0, q0, surv_own, opp_mask,
                            solver=c.pdeep_root_solver, tau=c.tau, tau_opp=c.tau_opp, world_w=ww,
                            minimax_alpha=c.pdeep_minimax_alpha, world_cvar=c.pdeep_world_cvar,
                            value_scale=c.puct_value_scale,
                        )
                        self.stats["solve_s"] += time.perf_counter() - ts

                        # --- Stage 4: Depth-4 PV resolution ONLY on still-razor-close roots ---
                        if c.pdeep_depth >= 4:
                            q3_m = q2.masked_fill(~surv_own, float("-inf"))
                            top2_q3 = torch.topk(q3_m, k=2, dim=-1).values
                            need_d4 = need_d3 & ((top2_q3[:, 0] - top2_q3[:, 1]) <= float(c.pdeep_margin3))
                            n_d4_roots = int(need_d4.sum())
                            self.stats["pdeep_d4_roots"] = self.stats.get("pdeep_d4_roots", 0) + n_d4_roots
                            if n_d4_roots > 0:
                                b3_root = b2_root[jb[pv3_cidx]]  # [B3]
                                c3_in_d4 = need_d4[b3_root[kb]] & (~ended3_d)
                                pv4_w = (x3_in[kb, ka3] * y3_in[kb, 0, kb3]).masked_fill(~c3_in_d4, -1.0)
                                dense_pv4 = torch.full((B3, 81), -1.0, device=dev)
                                dense_c3 = torch.full((B3, 81), -1, dtype=torch.long, device=dev)
                                dense_pv4[kb, ka3 * 9 + kb3] = pv4_w
                                dense_c3[kb, ka3 * 9 + kb3] = torch.arange(C3, device=dev)
                                K_pv4 = min(max(1, int(c.pdeep_pv4_cells)), 81)
                                tp4, tab4 = torch.topk(dense_pv4, k=K_pv4, dim=-1)
                                pv4_valid = tp4 >= 0.0
                                pv4_cidx = dense_c3.gather(1, tab4)[pv4_valid]  # [B4] indices into 0..C3-1
                                B4 = int(pv4_cidx.numel())
                                if B4 > 0:
                                    pv4_c = pv4_cidx.cpu()
                                    need_p3_lz = v_opp3[pv4_c] & (~opp3_evaled[pv4_c])
                                    if bool(need_p3_lz.any()):
                                        lz3 = pv4_c[need_p3_lz]
                                        lz3_d = lz3.to(dev)
                                        hi = None if h3_p is None else h3_p[lz3_d]
                                        lg_i, _, hn_i = self._eval_rows(ob3, opp_r3[lz3], hi)
                                        if c.opp_temp != 1.0 and c.opp_temp > 0.0:
                                            lg_i = lg_i / float(c.opp_temp)
                                        p3_opp[lz3_d] = torch.softmax(lg_i.masked_fill(~leg3_opp[lz3_d], float("-inf")), dim=-1).nan_to_num(0.0)
                                        if h3_opp_out is not None and hn_i is not None:
                                            h3_opp_out[lz3_d] = hn_i

                                    b4_no = no3_d[pv4_cidx]
                                    b4_np = ((~ended3) & v_opp3).to(dev)[pv4_cidx]
                                    b4_lo = leg3_own[pv4_cidx].clone()
                                    b4_lp = leg3_opp[pv4_cidx].clone()
                                    b4_lo[~b4_no] = False
                                    b4_lo[~b4_no, 0] = True
                                    b4_lp[~b4_np] = False
                                    b4_lp[~b4_np, 0] = True
                                    b4_po = normalize_masked(p3_own[pv4_cidx], b4_lo)
                                    b4_pp = normalize_masked(p3_opp[pv4_cidx], b4_lp)
                                    m4_own = select_support(b4_po, b4_lo, c.pdeep_k4_own, c.mass2)
                                    m4_opp = select_support(b4_pp, b4_lp, c.pdeep_k4_opp, c.mass2)
                                    cells4 = m4_own[:, :, None] & m4_opp[:, None, :]
                                    lb, la4, lb4 = torch.nonzero(cells4, as_tuple=True)
                                    C4 = int(lb.numel())
                                    if C4 > 0:
                                        assert next_node + C4 <= self.tree_cap, f"tree overflow in pdeep ply4: {next_node}+{C4} > {self.tree_cap}"
                                        c4_ids = torch.arange(next_node, next_node + C4, dtype=torch.int32)
                                        next_node += C4
                                        lb_c = lb.cpu()
                                        c3_of_c4 = pv4_c[lb_c]
                                        me4_c = me3_c[c3_of_c4]
                                        la4_u, lb4_u = la4.to(torch.uint8).cpu(), lb4.to(torch.uint8).cpu()
                                        a1_4 = torch.where(me4_c == 0, la4_u, lb4_u)
                                        a2_4 = torch.where(me4_c == 1, la4_u, lb4_u)
                                        dice4 = nonzero_seeds((B4,), self.gen)[lb_c]
                                        p4_parents = c3_ids[c3_of_c4]
                                        ob4 = yield (lambda: self._tree_step_copy(env, p4_parents, c4_ids, a1_4, a2_4, dice4))
                                        h4_o = None if h3_own_out is None else h3_own_out[pv4_cidx[lb]]
                                        h4_p = None if h3_opp_out is None else h3_opp_out[pv4_cidx[lb]]
                                        v4_leaf, next_node = self._eval_leaves(env, ob4, c4_ids, me4_c, h4_o, h4_p, next_node, False, c.two_sided)
                                        if c.pdeep_ata_roll_plies > 0:
                                            v4_roll = self._continue_ata_rollout(env, c4_ids, ob4, me4_c, h4_o, h4_p, next_node, int(c.pdeep_ata_roll_plies))
                                            e4_d = ob4["ended"].bool().to(dev)
                                            v4_leaf = torch.where(e4_d, v4_leaf, (1.0 - lam) * v4_leaf + lam * v4_roll)

                                        M4_sub = torch.zeros((B4, 1, 9, 9), dtype=torch.float32, device=dev)
                                        M4_sub[lb, 0, la4, lb4] = v4_leaf
                                        ts = time.perf_counter()
                                        _, _, v4_eq, _ = self._solve_pdeep_stage(
                                            M4_sub, b4_po, b4_pp[:, None, :], m4_own, m4_opp[:, None, :],
                                            solver=c.pdeep_inner_solver, tau=c.pdeep_tau_inner, tau_opp=c.pdeep_tau_inner,
                                            world_w=None, minimax_alpha=c.pdeep_minimax_alpha, value_scale=c.puct_value_scale,
                                        )
                                        v3_leaf_upd = v3_leaf.clone()
                                        v3_leaf_upd[pv4_cidx] = (1.0 - lam) * v3_leaf[pv4_cidx] + lam * v4_eq
                                        M3_sub2 = torch.zeros((B3, 1, 9, 9), dtype=torch.float32, device=dev)
                                        M3_sub2[kb, 0, ka3, kb3] = v3_leaf_upd
                                        _, _, v3_eq2, _ = self._solve_pdeep_stage(
                                            M3_sub2, b3_po, b3_pp[:, None, :], m3_own, m3_opp[:, None, :],
                                            solver=c.pdeep_inner_solver, tau=c.pdeep_tau_inner, tau_opp=c.pdeep_tau_inner,
                                            world_w=None, minimax_alpha=c.pdeep_minimax_alpha, value_scale=c.puct_value_scale,
                                        )
                                        v2_leaf_upd2 = v2_leaf.clone()
                                        v2_leaf_upd2[pv3_cidx] = (1.0 - lam) * v2_leaf[pv3_cidx] + lam * v3_eq2
                                        M2_sub3 = torch.zeros((B2, 1, 9, 9), dtype=torch.float32, device=dev)
                                        M2_sub3[jb, 0, ja2, jb2] = v2_leaf_upd2
                                        _, _, v2_eq3, _ = self._solve_pdeep_stage(
                                            M2_sub3, b2_po, b2_pp[:, None, :], m2_own, m2_opp[:, None, :],
                                            solver=c.pdeep_inner_solver, tau=c.pdeep_tau_inner, tau_opp=c.pdeep_tau_inner,
                                            world_w=None, minimax_alpha=c.pdeep_minimax_alpha, value_scale=c.puct_value_scale,
                                        )
                                        val1_d4 = val1.clone()
                                        val1_d4[surv_m1] = (1.0 - lam) * val1[surv_m1] + lam * v2_eq3
                                        M4_mat = m1_base_mat.clone()
                                        M4_mat[ir, iw, ia, ib] = M4_mat[ir, iw, ia, ib] + (val1_d4.view(C1, S1).mean(dim=-1) - val1_base_mean)
                                        x2, q2, v2, _ = self._solve_pdeep_stage(
                                            M4_mat, p0, q0, surv_own, opp_mask,
                                            solver=c.pdeep_root_solver, tau=c.tau, tau_opp=c.tau_opp, world_w=ww,
                                            minimax_alpha=c.pdeep_minimax_alpha, world_cvar=c.pdeep_world_cvar,
                                            value_scale=c.puct_value_scale,
                                        )
                                        self.stats["solve_s"] += time.perf_counter() - ts

        # Combine Stage-1 exited roots with Stage-2/3/4 resolved roots cleanly
        x_final = torch.where(need_d2[:, None], x2, x1)
        q_final = torch.where(need_d2[:, None], q2, q1)
        v_final = torch.where(need_d2, v2, v1)
        mask_final = torch.where(need_d2[:, None], surv_own, own_mask)
        self.stats["depth_sum"] = self.stats.get("depth_sum", 0) + (N - n_d2_roots) * 1 + (n_d2_roots - n_d3_roots) * 2 + (n_d3_roots - n_d4_roots) * 3 + n_d4_roots * 4
        self.stats["depth_cnt"] = self.stats.get("depth_cnt", 0) + N
        pol_out = self._merge_tail_policy(x_final, p0, mask_final)
        return (pol_out, q_final, v_final, surv_own) if return_surv else (pol_out, q_final, v_final)

    def _search_pdeep_puct(
        self, env, o: dict, srows: torch.Tensor, p0: torch.Tensor, own_leg: torch.Tensor,
        v0: torch.Tensor, h_own: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Hybrid Progressive Deepening + Focused PUCT:
        1) Runs Progressive Deepening (depth 1 or 2) with CRN dice + minimax_blend to discard suboptimal moves.
        2) Easy turns with 1 surviving move exit immediately; contested turns run focused deep PUCT strictly on the
           surviving moves (2 moves!) and blend the CRN pdeep + deep focused PUCT advantages under prior_value."""
        c = self.cfg
        dev = self.device
        pol_pd, q_pd, v_pd, surv_own = self._search_pdeep(env, o, srows, p0, own_leg, h_own, return_surv=True)
        need_puct = surv_own.sum(dim=-1) >= 2
        if not bool(need_puct.any()):
            return pol_pd, q_pd, v_pd

        hi = torch.nonzero(need_puct).reshape(-1)
        h_rows = srows[hi.to(srows.device)]
        h_p0 = p0[hi]
        h_leg = own_leg[hi]
        h_v0 = v0[hi]
        h_h = None if h_own is None else h_own[hi]
        h_mask = surv_own[hi]

        _, q_pu, _ = self._search_puct(env, o, h_rows, h_p0, h_leg, h_v0, h_h, root_own_mask=h_mask)
        w_pu = float(c.pdeep_puct_w)
        q_comb = (1.0 - w_pu) * q_pd[hi] + w_pu * q_pu
        p0n = normalize_masked(h_p0, h_mask, floor=1e-12)
        v_base = (p0n * q_comb).sum(dim=-1, keepdim=True)
        score = (p0n.clamp_min(1e-6).log() + (0.5 * float(c.puct_value_scale)) * (q_comb - v_base)).masked_fill(~h_mask, float("-inf"))
        if c.puct_temp <= 0.0:
            best = score.argmax(dim=-1)
            x_h = F.one_hot(best, 9).float()
        else:
            x_h = torch.softmax(score / float(c.puct_temp), dim=-1)
        v_h = (x_h * q_comb).sum(dim=-1)

        pol_out = pol_pd.clone()
        q_out = q_pd.clone()
        v_out = v_pd.clone()
        pol_out[hi] = self._merge_tail_policy(x_h, h_p0, h_mask)
        q_out[hi] = q_comb
        v_out[hi] = v_h
        return pol_out, q_out, v_out

    def _search_puct(
        self, env, o: dict, srows: torch.Tensor, p0: torch.Tensor, own_leg: torch.Tensor,
        v0: torch.Tensor, h_own: torch.Tensor | None, root_own_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """GPU-batched multi-world lockstep simultaneous-move PUCT-MCTS with progressive widening & LAZY_PATH2.
        Internally operates on [0, 1] win-probability scale (matching search_bigmodel w2-pw)."""
        c = self.cfg
        N, W = int(srows.numel()), c.worlds
        NW = N * W
        dev = self.device
        if root_own_mask is not None:
            eff_own_leg = own_leg & root_own_mask
            has_any = eff_own_leg.any(dim=-1, keepdim=True)
            own_leg = torch.where(has_any, eff_own_leg, own_leg)
            p0 = normalize_masked(p0, own_leg, floor=1e-12)
        root_ids, q0, opp_leg, h_opp, _, next_node = self._init_worlds(env, o, srows, W)

        p0_cpu = p0.cpu()
        own_leg_cpu = own_leg.cpu()
        q0_cpu = q0.reshape(NW, 9).cpu()
        opp_leg_cpu = opp_leg.reshape(NW, 9).cpu()
        # Map v0 from [-1, 1] -> [0, 1] win-prob scale
        v0_cpu = (0.5 * (v0 + 1.0)).clamp(0.0, 1.0).cpu()
        srows_cpu = srows.cpu()

        n_nodes = NW
        tree_node_id = [int(root_ids.reshape(-1)[i]) for i in range(NW)]
        node_me = [int(srows_cpu[i // W] % 2) for i in range(NW)]
        node_terminal = [False] * NW
        node_tval = [0.5] * NW
        node_po = [p0_cpu[i // W].tolist() for i in range(NW)]
        node_pp = [q0_cpu[i].tolist() for i in range(NW)]
        node_lo = [own_leg_cpu[i // W].tolist() for i in range(NW)]
        node_lp = [opp_leg_cpu[i].tolist() for i in range(NW)]
        node_vo = [True] * NW
        node_vp = [True] * NW
        node_v0 = [float(v0_cpu[i // W]) for i in range(NW)]
        # LAZY_PATH2: store pending opp obs slice only for nodes not yet expanded on opp side
        node_opp_ready = [True] * NW
        node_opp_obs: list[tuple | None] = [None] * NW
        node_opp_parent: list[int] = [i for i in range(NW)]

        own_N = [[0.0] * 9 for _ in range(NW)]
        own_W = [[0.0] * 9 for _ in range(NW)]
        own_VL = [[0.0] * 9 for _ in range(NW)]
        opp_N = [[0.0] * 9 for _ in range(NW)]
        opp_W = [[0.0] * 9 for _ in range(NW)]
        opp_VL = [[0.0] * 9 for _ in range(NW)]
        root_cell_N = [[[0.0] * 9 for _ in range(9)] for _ in range(NW)]
        root_cell_W = [[[0.0] * 9 for _ in range(9)] for _ in range(NW)]
        node_totN = [0.0] * NW
        node_totVL = [0.0] * NW
        node_child_vl = [0.0] * NW
        node_children: list[dict[tuple[int, int], list[int]]] = [{} for _ in range(NW)]
        node_child_by_key: list[dict[tuple, int]] = [{} for _ in range(NW)]
        node_edge_N: list[dict[tuple[int, int], float]] = [{} for _ in range(NW)]
        node_edge_VL: list[dict[tuple[int, int], float]] = [{} for _ in range(NW)]
        free_tids: list[int] = []
        use_dedup = c.puct_dedup
        dedup_hits = 0

        if not self.runner.is_loxias:
            h_cap = NW * (c.puct_sims + 4) + 64
            h_own_pool = torch.zeros((h_cap, self.runner.d), dtype=torch.float32, device=dev)
            h_opp_pool = torch.zeros((h_cap, self.runner.d), dtype=torch.float32, device=dev)
            h_own_pool[:NW] = h_own.repeat_interleave(W, 0)
            h_opp_pool[:NW] = h_opp.reshape(NW, self.runner.d)
        else:
            h_own_pool = h_opp_pool = None

        fpu_red = c.puct_fpu
        pw_c = c.puct_pw_c
        pw_root_c = c.puct_pw_root_c if c.puct_pw_root_c > 0.0 else pw_c
        pw_alpha = c.puct_pw_alpha
        c_own_root = c.puct_c
        c_opp_root = c.puct_c_opp
        c_own_int = c.puct_c_int if c.puct_c_int > 0.0 else c.puct_c
        c_opp_int = c.puct_c_int if c.puct_c_int > 0.0 else c.puct_c_opp
        max_depth = c.puct_max_depth
        opp_sample = c.puct_opp_sample
        use_mmd_sel = (c.puct_select == "mmd")
        mmd_beta = float(c.puct_mmd_beta)
        mmd_alpha = float(c.puct_mmd_alpha)
        mmd_denom = max(mmd_beta + mmd_alpha, 1e-6)
        rng_py = None
        if opp_sample or use_mmd_sel:
            import random
            rng_py = random.Random(int(torch.randint(0, 2**31, (1,), generator=self.gen).item()))

        def _pick(pri, leg, N_arr, W_arr, VL_arr, totN, totVL, cpuct, init_v, maximize: bool, is_root: bool = False):
            # KataGo Forced Playouts at root: guarantee sqrt(k * P(a) * totN) exploratory visits
            if is_root and maximize and c.puct_forced_k > 0.0 and (totN + totVL) >= 1.0:
                best_fa = -1
                best_def = 0.0
                nt = totN + totVL
                for a in range(9):
                    if not leg[a]:
                        continue
                    nf = math.floor(math.sqrt(c.puct_forced_k * pri[a] * nt))
                    deficit = nf - (N_arr[a] + VL_arr[a])
                    if deficit > 0.0 and (deficit > best_def or (deficit == best_def and pri[a] > pri[best_fa])):
                        best_def = deficit
                        best_fa = a
                if best_fa >= 0:
                    return best_fa
            sq = math.sqrt(totN + totVL + 1.0)
            visited_prior = 0.0
            for k in range(9):
                if leg[k] and (N_arr[k] + VL_arr[k]) > 0.0:
                    visited_prior += pri[k]
            base_v = init_v if maximize else (1.0 - init_v)
            fpu = base_v - fpu_red * math.sqrt(visited_prior)
            if fpu < 0.0:
                fpu = 0.0
            if use_mmd_sel:
                # Simultaneous-Move Magnetic Mirror Descent Search (MMDS): sample from node's diverse MMD policy!
                logits_a = [-1e18] * 9
                mx = -1e18
                for a in range(9):
                    if not leg[a]:
                        continue
                    na = N_arr[a]
                    q_a = (W_arr[a] / na) if na > 0.0 else fpu
                    u_a = cpuct * pri[a] * sq / (1.0 + na + VL_arr[a]) if cpuct > 0.0 else 0.0
                    lp = math.log(pri[a] if pri[a] > 1e-12 else 1e-12)
                    sc = ((q_a - base_v) + u_a + mmd_beta * lp) / mmd_denom
                    logits_a[a] = sc
                    if sc > mx:
                        mx = sc
                exps = [0.0] * 9
                s_exp = 0.0
                for a in range(9):
                    if leg[a]:
                        e = math.exp(max(logits_a[a] - mx, -40.0))
                        exps[a] = e
                        s_exp += e
                u = rng_py.random() * s_exp
                acc = 0.0
                last = 0
                for a in range(9):
                    if leg[a]:
                        last = a
                        acc += exps[a]
                        if u <= acc:
                            return a
                return last
            best_a = -1
            best_s = -1e18
            for a in range(9):
                if not leg[a]:
                    continue
                na = N_arr[a]
                q_a = (W_arr[a] / na) if na > 0.0 else fpu
                # Value-neutral virtual visits (only in denominator, matching search_bigmodel w2-pw)
                u_a = cpuct * pri[a] * sq / (1.0 + na + VL_arr[a])
                sc = q_a + u_a
                if sc > best_s:
                    best_s = sc
                    best_a = a
            return best_a if best_a >= 0 else 0

        def _sample_prior(pri, leg):
            u = rng_py.random()
            acc = 0.0
            last = 0
            for a in range(9):
                if leg[a]:
                    last = a
                    acc += pri[a]
                    if u <= acc:
                        return a
            return last

        def _flush_lazy_opp(need_nids: list[int]) -> None:
            """Batch-evaluate deferred opponent policies (LAZY_PATH2) for newly revisited internal nodes."""
            if not need_nids:
                return
            uniq = list(dict.fromkeys(need_nids))
            ids_l, fl_l, leg_l, ev_l, nev_l, pn_l = [], [], [], [], [], []
            for u in uniq:
                o_ids, o_fl, o_leg, o_ev, o_nev = node_opp_obs[u]
                ids_l.append(o_ids)
                fl_l.append(o_fl)
                leg_l.append(o_leg)
                if not self.runner.is_loxias:
                    ev_l.append(o_ev)
                    nev_l.append(o_nev)
                    pn_l.append(node_opp_parent[u])
            ids_b = torch.stack(ids_l, 0)
            fl_b = torch.stack(fl_l, 0)
            leg_b = torch.stack(leg_l, 0)
            leg_s = leg_b.clone()
            leg_s[leg_s.sum(-1) == 0, 0] = 1
            ev_b = None if self.runner.is_loxias else torch.stack(ev_l, 0)
            nev_b = None if self.runner.is_loxias else torch.stack(nev_l, 0)
            h_in = None if h_opp_pool is None else h_opp_pool[torch.tensor(pn_l, dtype=torch.long, device=dev)]
            ev0, g0 = self.runner.evals, self.runner.gpu_s
            lg_b, _, hn_b = self.runner.forward(ids_b, fl_b, leg_s, ev_b, nev_b, h_in)
            self.stats["evals"] += self.runner.evals - ev0
            self.stats["gpu_s"] += self.runner.gpu_s - g0
            if c.opp_temp != 1.0 and c.opp_temp > 0.0:
                lg_b = lg_b / float(c.opp_temp)
            leg_bd = leg_b.to(dev) != 0
            pr_b_t = torch.softmax(lg_b.masked_fill(~leg_bd, float("-inf")), dim=-1).nan_to_num(0.0)
            if c.puct_opp_eps > 0.0:
                unif_b = leg_bd.float() / leg_bd.float().sum(-1, keepdim=True).clamp_min(1.0)
                pr_b_t = (1.0 - float(c.puct_opp_eps)) * pr_b_t + float(c.puct_opp_eps) * unif_b
            probs_b = pr_b_t.cpu().tolist()
            if h_opp_pool is not None and hn_b is not None:
                h_opp_pool[torch.tensor(uniq, dtype=torch.long, device=dev)] = hn_b
            for u, pr in zip(uniq, probs_b):
                node_pp[u] = pr
                node_opp_ready[u] = True
                node_opp_obs[u] = None

        def _alloc_tids(m: int) -> list[int]:
            nonlocal next_node
            out_ids = []
            take = min(m, len(free_tids))
            if take > 0:
                out_ids.extend(free_tids[-take:])
                del free_tids[-take:]
            rem = m - take
            if rem > 0:
                assert next_node + rem <= self.tree_cap, f"tree overflow in puct: {next_node}+{rem} > {self.tree_cap}"
                out_ids.extend(range(next_node, next_node + rem))
                next_node += rem
            return out_ids

        sw_pen = float(c.puct_switch_penalty)

        def _revert_vl(path, vch) -> None:
            for ch in vch:
                node_child_vl[ch] -= 1.0
            for nid, pa, pb in path:
                own_VL[nid][pa] -= 1.0
                opp_VL[nid][pb] -= 1.0
                node_totVL[nid] -= 1.0
                node_edge_VL[nid][(pa, pb)] -= 1.0

        def _backup_one(path, vch, val: float) -> None:
            for ch in vch:
                node_child_vl[ch] -= 1.0
            for nid, pa, pb in path:
                own_VL[nid][pa] -= 1.0
                opp_VL[nid][pb] -= 1.0
                node_totVL[nid] -= 1.0
                key = (pa, pb)
                node_edge_VL[nid][key] -= 1.0
                node_edge_N[nid][key] = node_edge_N[nid].get(key, 0.0) + 1.0
                v_own = (val - sw_pen) if (sw_pen > 0.0 and pa >= 4) else val
                own_N[nid][pa] += 1.0
                own_W[nid][pa] += v_own
                opp_N[nid][pb] += 1.0
                opp_W[nid][pb] += (1.0 - val)
                node_totN[nid] += 1.0
                if nid < NW:
                    root_cell_N[nid][pa][pb] += 1.0
                    root_cell_W[nid][pa][pb] += v_own

        base_rounds = max(1, (c.puct_sims + c.puct_batch - 1) // c.puct_batch)
        max_rounds = base_rounds + (12 if (c.puct_lazy_opp and c.puct_fuse_lazy_opp) else 0)
        depth_sum = 0
        depth_cnt = 0
        root_crn_seeds = nonzero_seeds((NW, 64), self.gen) if c.puct_root_crn else None
        root_edge_draws: dict[tuple[int, int, int], int] = {}
        active_roots = [True] * N
        p0_list = p0_cpu.tolist()
        leg_list = own_leg_cpu.tolist()
        target_sims = [c.puct_sims] * N
        if c.puct_adaptive_budget:
            for r in range(N):
                top_p = max((p0_list[r][a] for a in range(9) if leg_list[r][a]), default=0.0)
                if top_p >= 0.90:
                    target_sims[r] = max(16, c.puct_sims // 2)
                elif top_p >= 0.80:
                    target_sims[r] = max(24, (c.puct_sims * 3) // 4)
        spent_sims = [0] * NW
        ww_es = self._last_world_w.tolist() if self._last_world_w is not None else [[1.0 / float(max(1, W))] * W for _ in range(N)]
        fuse_lazy = bool(c.puct_lazy_opp and c.puct_fuse_lazy_opp and not c.two_sided)
        for rnd in range(max_rounds):
            # Adaptive root early-stopping: skip roots whose best move is already uncatchable & decisive
            if c.puct_early_stop:
                for r in range(N):
                    if not active_roots[r]:
                        continue
                    t_r = target_sims[r]
                    min_sp = min(spent_sims[r * W + w] for w in range(W))
                    if min_sp < max(48, t_r // 3):
                        continue
                    rem_w = float(sum(max(0, t_r - spent_sims[r * W + w]) for w in range(W)))
                    if rem_w <= 0.0:
                        active_roots[r] = False
                        continue
                    v_tot = [0.0] * 9
                    cw_tot = [0.0] * 9
                    for w in range(W):
                        wid = r * W + w
                        nw = node_totN[wid]
                        if nw <= 0.0:
                            continue
                        vw = sum(own_W[wid]) / nw
                        ww_rw = ww_es[r][w] * float(W)
                        on, ow = own_N[wid], own_W[wid]
                        for a in range(9):
                            if on[a] > 0.0:
                                v_tot[a] += ww_rw * on[a]
                                cw_tot[a] += ww_rw * (ow[a] - on[a] * vw)
                    # Find top-2 by visits
                    a1, n1, n2 = -1, -1.0, -1.0
                    sum_n = 0.0
                    for a in range(9):
                        if not leg_list[r][a]:
                            continue
                        na = v_tot[a]
                        sum_n += na
                        if na > n1:
                            n2 = n1
                            n1 = na
                            a1 = a
                        elif na > n2:
                            n2 = na
                    if a1 >= 0 and sum_n > 0.0 and n1 >= 0.72 * sum_n and n1 > n2 + 0.75 * rem_w:
                        # Confirm same move also decisively leads prior_value score
                        if c.puct_root_rule == "prior_value":
                            sc_best, sc_2nd, best_sc_a = -1e18, -1e18, -1
                            for a in range(9):
                                if not leg_list[r][a] or v_tot[a] <= 0.0:
                                    continue
                                adv_a = cw_tot[a] / v_tot[a]
                                sh_a = v_tot[a] / (v_tot[a] + c.puct_root_shrink)
                                sc = math.log(max(p0_list[r][a], 1e-6)) + c.puct_value_scale * adv_a * sh_a
                                if sc > sc_best:
                                    sc_2nd = sc_best
                                    sc_best = sc
                                    best_sc_a = a
                                elif sc > sc_2nd:
                                    sc_2nd = sc
                            if best_sc_a == a1 and (sc_best - sc_2nd) >= 1.5:
                                active_roots[r] = False
                        elif c.puct_root_rule != "kl_nash":
                            active_roots[r] = False

            active_rays = []
            for r in range(N):
                if not active_roots[r]:
                    continue
                t_r = target_sims[r]
                any_rem = False
                for w in range(W):
                    wid = r * W + w
                    k_w = min(c.puct_batch, t_r - spent_sims[wid])
                    if k_w > 0:
                        any_rem = True
                        for _ in range(k_w):
                            active_rays.append((wid, wid, [], []))
                if not any_rem:
                    active_roots[r] = False
            if not active_rays:
                break

            # pending_eval items: [tid, pnid, a, b, skey, primary_ray, followers, row_obs_dict_slice]
            # Exact c.existed state dedup: stepped rays hitting an existing child IMMEDIATELY re-descend (0 GPU evals!)
            pending_eval = []
            round_obs: list[dict] = []
            pending_hydrate: list[tuple[int, list, list]] = []
            hydrate_set: set[int] = set()
            batch_seen: dict[tuple, int] = {}  # (pnid, a, b, skey) -> index in pending_eval
            term_backups = []

            while active_rays:
                need_lazy = []
                lazy_parked = []
                need_step = []
                for wid, nid, path, visited_ch in active_rays:
                    while True:
                        if node_terminal[nid] or len(path) >= max_depth:
                            term_backups.append((path, visited_ch, node_tval[nid]))
                            spent_sims[wid] += 1
                            depth_sum += len(path)
                            depth_cnt += 1
                            break
                        if not node_opp_ready[nid]:
                            if fuse_lazy:
                                if nid not in hydrate_set:
                                    hydrate_set.add(nid)
                                    pending_hydrate.append((nid, path, visited_ch))
                                else:
                                    _revert_vl(path, visited_ch)
                                break
                            need_lazy.append(nid)
                            lazy_parked.append((wid, nid, path, visited_ch))
                            break
                        iv = node_v0[nid]
                        is_rt = nid < NW
                        a = _pick(node_po[nid], node_lo[nid], own_N[nid], own_W[nid], own_VL[nid], node_totN[nid], node_totVL[nid], c_own_root if is_rt else c_own_int, iv, True, is_rt) if node_vo[nid] else 0
                        if node_vp[nid]:
                            b = _sample_prior(node_pp[nid], node_lp[nid]) if opp_sample else _pick(node_pp[nid], node_lp[nid], opp_N[nid], opp_W[nid], opp_VL[nid], node_totN[nid], node_totVL[nid], c_opp_root if is_rt else c_opp_int, iv, False)
                        else:
                            b = 0
                        key = (a, b)
                        path.append((nid, a, b))
                        own_VL[nid][a] += 1.0
                        opp_VL[nid][b] += 1.0
                        node_totVL[nid] += 1.0
                        n_edge = node_edge_N[nid].get(key, 0.0) + node_edge_VL[nid].get(key, 0.0)
                        node_edge_VL[nid][key] = node_edge_VL[nid].get(key, 0.0) + 1.0
                        clist = node_children[nid].get(key)
                        if clist is None:
                            need_step.append((wid, path, visited_ch, nid, a, b))
                            break
                        pw_use = pw_root_c if is_rt else pw_c
                        if pw_use <= 0.0:
                            need_new = True
                        else:
                            cap = max(1, math.ceil(pw_use * ((n_edge + 1.0) ** pw_alpha)))
                            need_new = len(clist) < cap
                        if need_new:
                            need_step.append((wid, path, visited_ch, nid, a, b))
                            break
                        best_ch = min(clist, key=lambda ch: node_totN[ch] + node_child_vl[ch])
                        node_child_vl[best_ch] += 1.0
                        visited_ch.append(best_ch)
                        nid = best_ch

                next_rays = []
                if need_lazy:
                    _flush_lazy_opp(need_lazy)
                    next_rays.extend(lazy_parked)

                M_st = len(need_step)
                if M_st > 0:
                    c_tid_list = _alloc_tids(M_st)
                    p_tids = torch.tensor([tree_node_id[pnid] for _, _, _, pnid, _, _ in need_step], dtype=torch.int32)
                    c_tids = torch.tensor(c_tid_list, dtype=torch.int32)
                    me_st = torch.tensor([node_me[pnid] for _, _, _, pnid, _, _ in need_step], dtype=torch.long)
                    a_st = torch.tensor([a for _, _, _, _, a, _ in need_step], dtype=torch.uint8)
                    b_st = torch.tensor([b for _, _, _, _, _, b in need_step], dtype=torch.uint8)
                    a1_st = torch.where(me_st == 0, a_st, b_st)
                    a2_st = torch.where(me_st == 1, a_st, b_st)
                    d_st = nonzero_seeds((M_st,), self.gen)
                    if root_crn_seeds is not None:
                        for j_st, (_, _, _, pnid_st, a_s, b_s) in enumerate(need_step):
                            if pnid_st < NW:
                                ek = (pnid_st, a_s, b_s)
                                k_slot = root_edge_draws.get(ek, 0)
                                root_edge_draws[ek] = k_slot + 1
                                if k_slot < 64:
                                    d_st[j_st] = root_crn_seeds[pnid_st, k_slot]
                    ob_st = self._tree_step_copy(env, p_tids, c_tids, a1_st, a2_st, d_st)
                    ob_idx = len(round_obs)
                    round_obs.append(ob_st)

                    end_st = ob_st["ended"].tolist()
                    out_st = ob_st["outcome"].tolist()
                    me_list = me_st.tolist()
                    val_st = ob_st["valid"].tolist()
                    leg_st = ob_st["legal"].bool().tolist()
                    if use_dedup:
                        ids_np = ob_st["ids"].numpy()
                        fl_np = ob_st["floats"].numpy()
                        ev_np = None if self.runner.is_loxias else ob_st["events"].numpy()
                        nev_np = None if self.runner.is_loxias else ob_st["n_events"].numpy()
                        has_extra = fl_np.shape[1] > 463
                    for j, (wid, path, visited_ch, pnid, a, b) in enumerate(need_step):
                        orj = 2 * j + me_list[j]
                        prj = 2 * j + (1 - me_list[j])
                        if use_dedup:
                            if end_st[j]:
                                skey = (1, int(out_st[j]))
                            else:
                                skey = (
                                    0, int(val_st[orj]), int(val_st[prj]),
                                    (
                                        ids_np[orj].tobytes(),
                                        fl_np[orj, :175].tobytes(),
                                        fl_np[orj, 463:].tobytes() if has_extra else b"",
                                        b"" if ev_np is None else ev_np[orj, : int(nev_np[orj])].tobytes(),
                                    ) if val_st[orj] else b"",
                                    (
                                        ids_np[prj].tobytes(),
                                        fl_np[prj, :175].tobytes(),
                                        fl_np[prj, 463:].tobytes() if has_extra else b"",
                                        b"" if ev_np is None else ev_np[prj, : int(nev_np[prj])].tobytes(),
                                    ) if val_st[prj] else b"",
                                )
                            ex_ch = node_child_by_key[pnid].get((a, b, skey))
                            if ex_ch is not None:
                                # Exact c.existed hit -> recycle unused tid, skip GPU eval, immediately re-descend!
                                free_tids.append(c_tid_list[j])
                                dedup_hits += 1
                                node_child_vl[ex_ch] += 1.0
                                visited_ch.append(ex_ch)
                                next_rays.append((wid, ex_ch, path, visited_ch))
                                continue
                            bkey = (pnid, a, b, skey)
                            bidx = batch_seen.get(bkey)
                            if bidx is not None:
                                # Intra-batch duplicate -> recycle tid, piggyback on single GPU eval!
                                free_tids.append(c_tid_list[j])
                                dedup_hits += 1
                                pending_eval[bidx][6].append((path, visited_ch))
                                spent_sims[wid] += 1
                                depth_sum += len(path)
                                depth_cnt += 1
                                continue
                            batch_seen[bkey] = len(pending_eval)
                        else:
                            skey = None
                        spent_sims[wid] += 1
                        depth_sum += len(path)
                        depth_cnt += 1
                        pending_eval.append([
                            c_tid_list[j], pnid, a, b, skey,
                            (path, visited_ch), [],
                            (ob_idx, orj, prj, me_list[j], bool(end_st[j]), float(out_st[j]), bool(val_st[orj]), bool(val_st[prj]), leg_st[orj], leg_st[prj]),
                        ])

                active_rays = next_rays

            for path, vch, val in term_backups:
                _backup_one(path, vch, val)

            M_new = len(pending_eval)
            M_hyd = len(pending_hydrate)
            if M_new == 0 and M_hyd == 0:
                continue

            # Assemble ONE fused flat batch via vectorized per-ob_st gather (avoids thousands of per-row torch.stack calls!)
            ended_l, out_l, me_l, vo_l, vp_l, pnid_l = [], [], [], [], [], []
            lo_cpu, lp_cpu = [], []
            sel_rows_by_ob: list[list[int]] = [[] for _ in range(len(round_obs))]
            eval_h_src, eval_is_opp = [], []
            opp_rows_ref = [None] * M_new
            lazy_opp = c.puct_lazy_opp
            two_s = c.two_sided
            is_lox = self.runner.is_loxias

            for idx_m, item in enumerate(pending_eval):
                oi, orj, prj, mej, e_j, o_j, vo_j, vp_j, lo_b, lp_b = item[7]
                pnid = item[1]
                pnid_l.append(pnid)
                ended_l.append(e_j)
                out_l.append(o_j)
                me_l.append(mej)
                vo_l.append(vo_j)
                vp_l.append(vp_j)
                lo_cpu.append(lo_b)
                lp_cpu.append(lp_b)
                if not e_j and vo_j:
                    sel_rows_by_ob[oi].append(orj)
                    eval_is_opp.append(False)
                    if not is_lox:
                        eval_h_src.append((0, pnid))
                if not e_j and vp_j:
                    if (not vo_j) or (not lazy_opp) or two_s:
                        sel_rows_by_ob[oi].append(prj)
                        eval_is_opp.append(True)
                        if not is_lox:
                            eval_h_src.append((1, pnid))
                    else:
                        opp_rows_ref[idx_m] = (round_obs[oi], prj)

            hyd_start = len(eval_is_opp)
            hyd_ids, hyd_fl, hyd_leg, hyd_ev, hyd_nev = [], [], [], [], []
            for u, _, _ in pending_hydrate:
                o_ids, o_fl, o_leg, o_ev, o_nev = node_opp_obs[u]
                hyd_ids.append(o_ids)
                hyd_fl.append(o_fl)
                hyd_leg.append(o_leg)
                eval_is_opp.append(True)
                if not is_lox:
                    hyd_ev.append(o_ev)
                    hyd_nev.append(o_nev)
                    eval_h_src.append((1, node_opp_parent[u]))

            p_nids_dev = torch.tensor(pnid_l, dtype=torch.long, device=dev) if M_new > 0 else None
            if not is_lox and (n_nodes + M_new >= h_own_pool.shape[0]):
                extra = max(M_new + 1024, h_own_pool.shape[0])
                h_own_pool = torch.cat([h_own_pool, torch.zeros((extra, self.runner.d), device=dev)], 0)
                h_opp_pool = torch.cat([h_opp_pool, torch.zeros((extra, self.runner.d), device=dev)], 0)

            hn_o_all = None if (h_own_pool is None or M_new == 0) else h_own_pool[p_nids_dev].clone()
            hn_p_all = None if (h_opp_pool is None or M_new == 0) else h_opp_pool[p_nids_dev].clone()

            p_o_cpu = [[0.0] * 9 for _ in range(M_new)]
            p_p_cpu = [[0.0] * 9 for _ in range(M_new)]
            val_o_l = [0.5] * M_new
            val_p_l = [0.5] * M_new

            if eval_is_opp:
                ids_parts, fl_parts, leg_parts, ev_parts, nev_parts = [], [], [], [], []
                for oi, rlist in enumerate(sel_rows_by_ob):
                    if not rlist:
                        continue
                    ob_s = round_obs[oi]
                    r_t = torch.tensor(rlist, dtype=torch.long)
                    ids_parts.append(ob_s["ids"][r_t])
                    fl_parts.append(ob_s["floats"][r_t])
                    leg_parts.append(ob_s["legal"][r_t])
                    if not is_lox:
                        ev_parts.append(ob_s["events"][r_t])
                        nev_parts.append(ob_s["n_events"][r_t])
                if hyd_ids:
                    ids_parts.append(torch.stack(hyd_ids, 0))
                    fl_parts.append(torch.stack(hyd_fl, 0))
                    leg_parts.append(torch.stack(hyd_leg, 0))
                    if not is_lox:
                        ev_parts.append(torch.stack(hyd_ev, 0))
                        nev_parts.append(torch.stack(hyd_nev, 0))
                ids_b = ids_parts[0] if len(ids_parts) == 1 else torch.cat(ids_parts, 0)
                fl_b = fl_parts[0] if len(fl_parts) == 1 else torch.cat(fl_parts, 0)
                leg_b = leg_parts[0] if len(leg_parts) == 1 else torch.cat(leg_parts, 0)
                leg_s = leg_b.clone()
                leg_s[leg_s.sum(-1) == 0, 0] = 1
                ev_b = None if is_lox else (ev_parts[0] if len(ev_parts) == 1 else torch.cat(ev_parts, 0))
                nev_b = None if is_lox else (nev_parts[0] if len(nev_parts) == 1 else torch.cat(nev_parts, 0))
                if h_own_pool is None:
                    h_cat = None
                else:
                    h_cat = torch.stack([h_own_pool[p] if s == 0 else h_opp_pool[p] for s, p in eval_h_src], 0)
                ev0, g0 = self.runner.evals, self.runner.gpu_s
                lg_b, v_b, hn_b = self.runner.forward(ids_b, fl_b, leg_s, ev_b, nev_b, h_cat)
                self.stats["evals"] += self.runner.evals - ev0
                self.stats["gpu_s"] += self.runner.gpu_s - g0
                opp_m = torch.tensor(eval_is_opp, dtype=torch.bool, device=dev) if (c.opp_temp != 1.0 or c.puct_opp_eps > 0.0) else None
                if opp_m is not None and c.opp_temp != 1.0 and c.opp_temp > 0.0:
                    lg_b = torch.where(opp_m[:, None], lg_b / float(c.opp_temp), lg_b)
                leg_bd = leg_b.to(dev) != 0
                pr_t = torch.softmax(lg_b.masked_fill(~leg_bd, float("-inf")), dim=-1).nan_to_num(0.0)
                if opp_m is not None and c.puct_opp_eps > 0.0:
                    unif_b = leg_bd.float() / leg_bd.float().sum(-1, keepdim=True).clamp_min(1.0)
                    eps_o = float(c.puct_opp_eps)
                    pr_t = torch.where(opp_m[:, None], (1.0 - eps_o) * pr_t + eps_o * unif_b, pr_t)
                packed = torch.cat([pr_t, v_b[:, None]], dim=-1).cpu().tolist()
                pr_b = [row[:9] for row in packed]
                v_b_l = [row[9] for row in packed]

                # Unpack own and opp results cleanly in exact insertion order
                pos_o, pos_p = [], []
                k_ev = 0
                for idx_m in range(M_new):
                    if not ended_l[idx_m] and vo_l[idx_m]:
                        p_o_cpu[idx_m] = pr_b[k_ev]
                        val_o_l[idx_m] = min(max(0.5 * (v_b_l[k_ev] + 1.0), 0.0), 1.0)
                        pos_o.append((idx_m, k_ev))
                        k_ev += 1
                    if not ended_l[idx_m] and vp_l[idx_m] and opp_rows_ref[idx_m] is None:
                        p_p_cpu[idx_m] = pr_b[k_ev]
                        val_p_l[idx_m] = min(max(0.5 * (1.0 - v_b_l[k_ev]), 0.0), 1.0)
                        pos_p.append((idx_m, k_ev))
                        k_ev += 1
                if hn_b is not None and M_new > 0:
                    if pos_o:
                        hn_o_all[torch.tensor([a for a, _ in pos_o], dtype=torch.long, device=dev)] = hn_b[torch.tensor([b for _, b in pos_o], dtype=torch.long, device=dev)]
                    if pos_p:
                        hn_p_all[torch.tensor([a for a, _ in pos_p], dtype=torch.long, device=dev)] = hn_b[torch.tensor([b for _, b in pos_p], dtype=torch.long, device=dev)]
                # Unpack fused lazy-opp hydrations and revert their virtual loss
                if M_hyd > 0:
                    if hn_b is not None and h_opp_pool is not None:
                        h_opp_pool[torch.tensor([u for u, _, _ in pending_hydrate], dtype=torch.long, device=dev)] = hn_b[hyd_start:hyd_start + M_hyd]
                    for hi, (u, h_path, h_vch) in enumerate(pending_hydrate):
                        node_pp[u] = pr_b[hyd_start + hi]
                        node_opp_ready[u] = True
                        node_opp_obs[u] = None
                        _revert_vl(h_path, h_vch)

            if h_own_pool is not None and M_new > 0:
                h_own_pool[n_nodes:n_nodes + M_new] = hn_o_all
                h_opp_pool[n_nodes:n_nodes + M_new] = hn_p_all

            vals_cpu = []
            for j in range(M_new):
                if ended_l[j]:
                    tv = out_l[j] if me_l[j] == 0 else -out_l[j]
                    vals_cpu.append(min(max(0.5 * (tv + 1.0), 0.0), 1.0))
                else:
                    has_o = vo_l[j]
                    has_p = vp_l[j] and (opp_rows_ref[j] is None)
                    if has_o and has_p and two_s:
                        vals_cpu.append(0.5 * (val_o_l[j] + val_p_l[j]))
                    elif has_o:
                        vals_cpu.append(val_o_l[j])
                    elif has_p:
                        vals_cpu.append(val_p_l[j])
                    else:
                        vals_cpu.append(0.5)

            for j, item in enumerate(pending_eval):
                c_tid, pnid, a, b, skey, (path, vch), followers, _ = item
                ch_id = n_nodes + j
                tree_node_id.append(c_tid)
                node_me.append(node_me[pnid])
                node_terminal.append(ended_l[j])
                node_tval.append(vals_cpu[j])
                node_po.append(p_o_cpu[j])
                node_pp.append(p_p_cpu[j])
                node_lo.append(lo_cpu[j])
                node_lp.append(lp_cpu[j])
                node_vo.append(vo_l[j])
                node_vp.append(vp_l[j])
                node_v0.append(vals_cpu[j])
                if opp_rows_ref[j] is not None:
                    ob_s, prj = opp_rows_ref[j]
                    node_opp_ready.append(False)
                    node_opp_obs.append((
                        ob_s["ids"][prj].clone(),
                        ob_s["floats"][prj].clone(),
                        ob_s["legal"][prj].clone(),
                        None if is_lox else ob_s["events"][prj].clone(),
                        None if is_lox else ob_s["n_events"][prj].clone(),
                    ))
                    node_opp_parent.append(pnid)
                else:
                    node_opp_ready.append(True)
                    node_opp_obs.append(None)
                    node_opp_parent.append(pnid)
                own_N.append([0.0] * 9)
                own_W.append([0.0] * 9)
                own_VL.append([0.0] * 9)
                opp_N.append([0.0] * 9)
                opp_W.append([0.0] * 9)
                opp_VL.append([0.0] * 9)
                node_totN.append(0.0)
                node_totVL.append(0.0)
                node_child_vl.append(0.0)
                node_children.append({})
                node_child_by_key.append({})
                node_edge_N.append({})
                node_edge_VL.append({})
                node_children[pnid].setdefault((a, b), []).append(ch_id)
                if use_dedup and skey is not None:
                    node_child_by_key[pnid][(a, b, skey)] = ch_id

                val = float(vals_cpu[j])
                _backup_one(path, vch, val)
                for f_path, f_vch in followers:
                    _backup_one(f_path, f_vch, val)
            n_nodes += M_new

        self.stats["depth_sum"] = self.stats.get("depth_sum", 0) + depth_sum
        self.stats["depth_cnt"] = self.stats.get("depth_cnt", 0) + depth_cnt
        self.stats["dedup_hits"] = self.stats.get("dedup_hits", 0) + dedup_hits

        # World-centered root aggregation (matching search_bigmodel aggregateRoot / aggregateRootEqual + .prior_value / puctKlNash!)
        tot_visits = torch.zeros((N, 9), dtype=torch.float32)
        centered_w = torch.zeros((N, 9), dtype=torch.float32)
        adv_eq = torch.zeros((N, 9), dtype=torch.float32)
        mean_v_01 = torch.zeros((N,), dtype=torch.float32)
        ww_cpu = self._last_world_w if self._last_world_w is not None else torch.full((N, W), 1.0 / float(max(1, W)))
        for r in range(N):
            v_sum = 0.0
            vw_cnt = 0.0
            for w in range(W):
                wid = r * W + w
                nw = node_totN[wid]
                if nw <= 0.0:
                    continue
                w_wt = float(ww_cpu[r, w])
                ww_rw = w_wt * float(W)
                vw = sum(own_W[wid]) / nw
                v_sum += w_wt * vw
                vw_cnt += w_wt
                on = own_N[wid]
                ow = own_W[wid]
                k_w = max(0.5, float(c.puct_root_shrink) * w_wt)
                for a in range(9):
                    if on[a] > 0.0:
                        tot_visits[r, a] += ww_rw * on[a]
                        centered_w[r, a] += ww_rw * (ow[a] - on[a] * vw)
                        adv_eq[r, a] += w_wt * (ow[a] - on[a] * vw) / (on[a] + k_w)
            mean_v_01[r] = (v_sum / vw_cnt) if vw_cnt > 0.0 else float(v0_cpu[r])
            if vw_cnt > 0.0:
                adv_eq[r] /= vw_cnt

        tot_visits = tot_visits.to(dev)
        centered_w = centered_w.to(dev)
        mean_v_01 = mean_v_01.to(dev)
        if c.puct_root_equal_worlds:
            adv_01 = torch.where(tot_visits > 0, adv_eq.to(dev), torch.zeros_like(tot_visits))
        else:
            adv_01 = torch.where(tot_visits > 0, centered_w / tot_visits.clamp_min(1.0), torch.zeros_like(tot_visits))
        q_01 = (mean_v_01[:, None] + adv_01).clamp(0.0, 1.0)
        q_est = 2.0 * q_01 - 1.0

        vis_mask = own_leg & (tot_visits > 0)
        has_vis = vis_mask.any(-1, keepdim=True)
        eff_mask = torch.where(has_vis, vis_mask, own_leg)

        # KataGo Policy Target Pruning: remove excess forced exploratory visits from sub-optimal moves
        readout_visits = tot_visits
        if c.puct_prune_target or c.puct_forced_k > 0.0:
            rv_cpu = tot_visits.cpu().clone()
            p0_r = p0.cpu()
            q01_r = q_01.cpu()
            leg_r = own_leg.cpu()
            for r in range(N):
                nt_r = float(rv_cpu[r].sum())
                if nt_r <= 0.0:
                    continue
                a_best = int(rv_cpu[r].masked_fill(~leg_r[r], -1.0).argmax())
                sq_r = math.sqrt(nt_r + 1.0)
                puct_best = float(q01_r[r, a_best]) + c.puct_c * float(p0_r[r, a_best]) * sq_r / (1.0 + float(rv_cpu[r, a_best]))
                for a in range(9):
                    if a == a_best or not bool(leg_r[r, a]):
                        continue
                    na = float(rv_cpu[r, a])
                    if na <= 0.0:
                        continue
                    qa = float(q01_r[r, a])
                    if qa < puct_best:
                        gap = max(puct_best - qa, 1e-6)
                        n_keep = max(0.0, math.ceil(c.puct_c * float(p0_r[r, a]) * sq_r / gap - 1.0))
                        n_pruned = min(na, n_keep)
                        if n_pruned <= 1.0:
                            n_pruned = 0.0
                        rv_cpu[r, a] = n_pruned
            readout_visits = rv_cpu.to(dev)
            vis_mask = own_leg & (readout_visits > 0)
            has_vis = vis_mask.any(-1, keepdim=True)
            eff_mask = torch.where(has_vis, vis_mask, own_leg)

        if c.puct_root_rule == "kl_nash":
            # Deep-tree KL-regularized Bayesian Nash Equilibrium (matching search_bigmodel puctKlNash!)
            M_01 = torch.full((N, W, 9, 9), 0.5, dtype=torch.float32)
            pn = float(c.puct_kl_prior_n)
            for r in range(N):
                for w in range(W):
                    wid = r * W + w
                    nw = node_totN[wid]
                    vw = (sum(own_W[wid]) / nw) if nw > 0.0 else float(v0_cpu[r])
                    on, ow = own_N[wid], own_W[wid]
                    cn, cw = root_cell_N[wid], root_cell_W[wid]
                    for a in range(9):
                        if not leg_list[r][a]:
                            M_01[r, w, a, :] = 0.0
                            continue
                        row_base = (ow[a] + vw) / (on[a] + 1.0)
                        for b in range(9):
                            M_01[r, w, a, b] = (cw[a][b] + pn * row_base) / (cn[a][b] + pn)
            x_kl, ux_kl, v_kl = solve_batched_matrix(
                M_01.to(dev), p0, q0, eff_mask, opp_leg,
                mode="nash", tau=float(c.puct_kl_tau), tau_opp=float(c.puct_kl_tau_opp),
                world_w=self._last_world_w,
            )
            q_kl = 2.0 * ux_kl - 1.0
            if c.puct_temp <= 0.0:
                best = x_kl.masked_fill(~eff_mask, -1.0).argmax(-1)
                pol = F.one_hot(best, 9).float()
            elif c.puct_temp == 1.0:
                pol = x_kl
            else:
                pol = torch.softmax((x_kl.clamp_min(1e-30).log() / c.puct_temp).masked_fill(~eff_mask, float("-inf")), dim=-1)
            return pol, q_kl, 2.0 * v_kl - 1.0

        if c.puct_root_rule == "prior_value":
            # Exact w2-pw rule (search.zig:3385): unvisited actions masked out; log(p0) + scale * n/(n+k) * adv
            if c.puct_root_equal_worlds:
                shrink = torch.ones_like(readout_visits)
            else:
                shrink = torch.where(readout_visits > 0, readout_visits / (readout_visits + c.puct_root_shrink), torch.zeros_like(readout_visits))
            score = p0.clamp_min(1e-6).log() + c.puct_value_scale * adv_01 * shrink
            if c.puct_temp <= 0.0:
                best = score.masked_fill(~eff_mask, float("-inf")).argmax(-1)
                pol = F.one_hot(best, 9).float()
            else:
                pol = torch.softmax((score / c.puct_temp).masked_fill(~eff_mask, float("-inf")), dim=-1)
        else:
            if c.puct_temp <= 0.0:
                best = readout_visits.masked_fill(~own_leg, -1.0).argmax(-1)
                pol = F.one_hot(best, 9).float()
            else:
                log_v = readout_visits.clamp_min(1e-6).log() / c.puct_temp
                pol = torch.softmax(log_v.masked_fill(~eff_mask, float("-inf")), dim=-1)
        return pol, q_est, (pol * q_est).sum(-1)

    def _stratify_opp_actions(
        self, q_samp_cpu: torch.Tensor, opp_leg_cpu: torch.Tensor, S: int
    ) -> torch.Tensor:
        """Systematic stratified sampling of S opponent root actions per (N, W) world (near-zero ply-0 variance)."""
        N, W, _ = q_samp_cpu.shape
        u0 = torch.rand((N, W, 1), generator=self.gen, dtype=torch.float32)
        u = (torch.arange(S, dtype=torch.float32).view(1, 1, S) + u0) / float(S)
        cdf = q_samp_cpu.cumsum(-1)
        cdf = cdf / cdf[..., -1:].clamp_min(1e-30)
        b = (cdf.unsqueeze(2) < u.unsqueeze(-1)).sum(-1).clamp(0, 8)  # [N, W, S]
        ok = opp_leg_cpu.gather(-1, b)
        if not bool(ok.all()):
            fb = q_samp_cpu.masked_fill(~opp_leg_cpu, -1.0).argmax(-1, keepdim=True).expand_as(b)
            b = torch.where(ok, b, fb)
        return b.to(torch.uint8)

    def _sample_rollout_actions(
        self,
        lg: torch.Tensor,
        leg: torch.Tensor,
        temps: torch.Tensor,
        eps: float,
        noise: float,
        top_p: float = 1.0,
        all_greedy: bool = False,
        any_greedy: bool = False,
    ) -> torch.Tensor:
        """Vectorized, zero-sync, deterministic, strictly legal diverse action sampling on GPU -> uint8 CPU [B]."""
        lg_m = lg.masked_fill(~leg, float("-inf"))
        if noise > 0.0:
            z = torch.randn(lg.shape, generator=self.gen, dtype=torch.float32).to(lg.device) * float(noise)
            lg_m = lg_m + z.masked_fill(~leg, 0.0)
        greedy = lg_m.argmax(-1)
        if all_greedy and eps <= 0.0:
            return greedy.to(torch.uint8).cpu()
        t_safe = temps.clamp_min(1e-4)[:, None]
        probs = torch.softmax(lg_m / t_safe, dim=-1).nan_to_num(0.0)
        if top_p < 0.9999:
            # Nucleus (top-p) pruning: keep genuine simultaneous-play alternatives while cutting blunder tails!
            sp, order = torch.sort(probs, dim=-1, descending=True)
            cum_before = sp.cumsum(-1) - sp
            keep_s = (cum_before < float(top_p))
            keep_s[:, 0] = True
            keep = torch.zeros_like(leg)
            keep.scatter_(-1, order, keep_s)
            probs = probs.masked_fill(~(keep & leg), 0.0)
            probs = probs / probs.sum(-1, keepdim=True).clamp_min(1e-30)
        if eps > 0.0:
            unif = leg.float() / leg.float().sum(-1, keepdim=True).clamp_min(1.0)
            probs = (1.0 - float(eps)) * probs + float(eps) * unif
        probs = probs.masked_fill(~leg, 0.0)
        cdf = probs.cumsum(-1)
        cdf = cdf / cdf[:, -1:].clamp_min(1e-30)
        u = torch.rand((probs.shape[0], 1), generator=self.gen, dtype=torch.float32).to(probs.device)
        idx_s = (cdf < u).sum(-1).clamp(0, 8)
        ok = leg.gather(-1, idx_s[:, None]).squeeze(-1)
        idx_s = torch.where(ok, idx_s, greedy)
        if any_greedy:
            idx_s = torch.where(temps > 0.0, idx_s, greedy)
        return idx_s.to(torch.uint8).cpu()

    def _rollout_batch(
        self,
        env,
        parents: torch.Tensor,
        a1_0: torch.Tensor,
        a2_0: torch.Tensor,
        d_0: torch.Tensor,
        me_c: torch.Tensor,
        h_own_0: torch.Tensor | None,
        h_opp_0: torch.Tensor | None,
        temps_o: torch.Tensor,
        temps_p: torch.Tensor,
        crn_group: torch.Tensor | None,
        n_crn: int,
        bank_base: int,
        depth_override: int | None = None,
    ) -> torch.Tensor:
        """Zero-copy ping-pong GPU-batched diverse simultaneous rollouts of depth `ata_depth`.
        Uses O(M) tree slots independent of rollout depth D. Returns vals [M] float32 on self.device in [-1, 1]."""
        c = self.cfg
        dev = self.device
        M = int(parents.numel())
        if M == 0:
            return torch.zeros((0,), dtype=torch.float32, device=dev)

        D = max(1, int(c.ata_depth if depth_override is None else depth_override))
        eps_o = float(c.roll_eps)
        eps_p = eps_o if c.roll_opp_eps is None else float(c.roll_opp_eps)
        top_p = float(c.roll_top_p)
        noise = float(c.roll_noise)
        all_g_o = bool((temps_o <= 0.0).all().item())
        any_g_o = bool((temps_o <= 0.0).any().item())
        all_g_p = bool((temps_p <= 0.0).all().item())
        any_g_p = bool((temps_p <= 0.0).any().item())
        val_mode = c.ata_val_mode
        td_lam = float(c.ata_td_lambda)
        tail_start = 1 if val_mode == "td" else (2 if val_mode == "all_post1" else max(2, (D + 1) // 2))

        assert bank_base + (3 if c.resolve_faint else 2) * M <= self.tree_cap, (
            f"tree overflow in ataraxos rollout: {bank_base}+{(3 if c.resolve_faint else 2) * M} > {self.tree_cap}"
        )

        # Ply 0: parents -> bank 0
        c0 = torch.arange(bank_base, bank_base + M, dtype=torch.int32)
        ob = self._tree_step_copy(env, parents, c0, a1_0, a2_0, d_0, copy=False)

        vals = torch.zeros(M, dtype=torch.float32, device=dev)
        ended0 = ob["ended"].bool()
        if bool(ended0.any()):
            out0 = ob["outcome"].float()
            term0 = torch.where(me_c == 0, out0, -out0).to(dev)
            e0_d = ended0.to(dev)
            vals[e0_d] = term0[e0_d]
            n_e0 = int(ended0.sum())
            self.stats["depth_sum"] = self.stats.get("depth_sum", 0) + n_e0
            self.stats["depth_cnt"] = self.stats.get("depth_cnt", 0) + n_e0

        if D == 1:
            if bool((~ended0).any()):
                v1, _ = self._eval_leaves(
                    env, ob, c0, me_c, h_own_0, h_opp_0, bank_base + 2 * M, c.resolve_faint, c.two_sided
                )
                keep0_d = (~ended0).to(dev)
                vals[keep0_d] = v1[keep0_d]
                n_k0 = int((~ended0).sum())
                self.stats["depth_sum"] = self.stats.get("depth_sum", 0) + n_k0
                self.stats["depth_cnt"] = self.stats.get("depth_cnt", 0) + n_k0
            return vals

        act_map = torch.nonzero(~ended0).reshape(-1)
        loc = act_map
        cur_ids = c0[act_map]
        cur_ob = ob
        cur_me = me_c[act_map]
        act_d = act_map.to(dev)
        cur_ho = None if h_own_0 is None else h_own_0[act_d].clone()
        cur_hp = None if h_opp_0 is None else h_opp_0[act_d].clone()
        cur_to = temps_o[act_d]
        cur_tp = temps_p[act_d]
        cur_crn = None if crn_group is None else crn_group[act_map]
        bank_idx = 0

        use_accum = val_mode in ("tail", "all_post1", "td")
        val_sum = torch.zeros(M, dtype=torch.float32, device=dev) if use_accum else None
        val_cnt = torch.zeros(M, dtype=torch.float32, device=dev) if use_accum else None

        for step_idx in range(D - 1):
            K_act = int(act_map.numel())
            if K_act == 0:
                break
            ply = step_idx + 1  # current state is at `ply` (1..D-1)
            own_r = 2 * loc + cur_me
            opp_r = 2 * loc + (1 - cur_me)
            v_o = cur_ob["valid"][own_r].bool()
            v_p = cur_ob["valid"][opp_r].bool()
            act_o = torch.zeros(K_act, dtype=torch.uint8)
            act_p = torch.zeros(K_act, dtype=torch.uint8)
            val_o_s = torch.zeros(K_act, dtype=torch.float32, device=dev) if use_accum else None
            val_p_s = torch.zeros(K_act, dtype=torch.float32, device=dev) if use_accum else None

            ix_o = torch.nonzero(v_o).reshape(-1)
            ix_p = torch.nonzero(v_p).reshape(-1)
            no_k, np_k = int(ix_o.numel()), int(ix_p.numel())
            if no_k + np_k > 0:
                all_rows = torch.cat([own_r[ix_o], opp_r[ix_p]], 0)
                if cur_ho is None:
                    h_cat = None
                else:
                    h_parts = []
                    if no_k > 0:
                        h_parts.append(cur_ho[ix_o.to(dev)])
                    if np_k > 0:
                        h_parts.append(cur_hp[ix_p.to(dev)])
                    h_cat = torch.cat(h_parts, 0)
                lg_all, v_all, hn_all = self._eval_rows(cur_ob, all_rows, h_cat)
                leg_all = cur_ob["legal"][all_rows].bool().to(dev)
                if no_k > 0:
                    ix_od = ix_o.to(dev)
                    act_o[ix_o] = self._sample_rollout_actions(
                        lg_all[:no_k], leg_all[:no_k], cur_to[ix_od], eps_o, noise, top_p, all_g_o, any_g_o
                    )
                    if use_accum:
                        val_o_s[ix_od] = v_all[:no_k]
                    if cur_ho is not None and hn_all is not None:
                        cur_ho[ix_od] = hn_all[:no_k]
                if np_k > 0:
                    ix_pd = ix_p.to(dev)
                    act_p[ix_p] = self._sample_rollout_actions(
                        lg_all[no_k:], leg_all[no_k:], cur_tp[ix_pd], eps_p, noise, top_p, all_g_p, any_g_p
                    )
                    if use_accum:
                        val_p_s[ix_pd] = -v_all[no_k:]
                    if cur_hp is not None and hn_all is not None:
                        cur_hp[ix_pd] = hn_all[no_k:]

            if use_accum and ply >= tail_start:
                vo_d, vp_d = v_o.to(dev), v_p.to(dev)
                has_any = vo_d | vp_d
                v_st = torch.where(
                    vo_d & vp_d,
                    0.5 * (val_o_s + val_p_s) if c.two_sided else val_o_s,
                    torch.where(vo_d, val_o_s, val_p_s),
                )
                am_d = act_map.to(dev)
                w_step = (td_lam ** (D - ply)) if val_mode == "td" else 1.0
                val_sum[am_d] += w_step * torch.where(has_any, v_st, torch.zeros_like(v_st))
                val_cnt[am_d] += w_step * has_any.float()

            a1_s = torch.where(cur_me == 0, act_o, act_p)
            a2_s = torch.where(cur_me == 1, act_o, act_p)
            if cur_crn is not None:
                d_s = nonzero_seeds((n_crn,), self.gen)[cur_crn]
            else:
                d_s = nonzero_seeds((K_act,), self.gen)

            # Ping-pong child bank strictly disjoint from current parent bank
            bank_idx = 1 - bank_idx
            c_next = torch.arange(bank_base + bank_idx * M, bank_base + bank_idx * M + K_act, dtype=torch.int32)
            cur_ob = self._tree_step_copy(env, cur_ids, c_next, a1_s, a2_s, d_s, copy=False)

            end_n = cur_ob["ended"].bool()
            if bool(end_n.any()):
                e_ix = torch.nonzero(end_n).reshape(-1)
                out_n = cur_ob["outcome"][e_ix].float()
                tv = torch.where(cur_me[e_ix] == 0, out_n, -out_n).to(dev)
                vals[act_map[e_ix].to(dev)] = tv
                n_en = int(e_ix.numel())
                self.stats["depth_sum"] = self.stats.get("depth_sum", 0) + n_en * (ply + 1)
                self.stats["depth_cnt"] = self.stats.get("depth_cnt", 0) + n_en

            keep = torch.nonzero(~end_n).reshape(-1)
            if keep.numel() == 0:
                act_map = act_map[:0]
                break
            act_map = act_map[keep]
            loc = keep
            cur_ids = c_next[keep]
            cur_me = cur_me[keep]
            keep_d = keep.to(dev)
            cur_to = cur_to[keep_d]
            cur_tp = cur_tp[keep_d]
            if cur_crn is not None:
                cur_crn = cur_crn[keep]
            if cur_ho is not None:
                cur_ho = cur_ho[keep_d]
            if cur_hp is not None:
                cur_hp = cur_hp[keep_d]

        if act_map.numel() > 0:
            n_surv = int(act_map.numel())
            if n_surv == int(cur_ob["ended"].shape[0]):
                fin_ob = cur_ob
            else:
                r_keep = torch.stack([2 * loc, 2 * loc + 1], dim=1).reshape(-1)
                M_cur = int(cur_ob["ended"].shape[0])
                fin_ob = {k: (v[r_keep] if v.shape[0] == 2 * M_cur else v[loc]) for k, v in cur_ob.items()}
            v_fin, _ = self._eval_leaves(
                env, fin_ob, cur_ids, cur_me, cur_ho, cur_hp, bank_base + 2 * M, c.resolve_faint, c.two_sided
            )
            am_d = act_map.to(dev)
            if use_accum:
                vals[am_d] = (val_sum[am_d] + v_fin) / (val_cnt[am_d] + 1.0)
            else:
                vals[am_d] = v_fin
            self.stats["depth_sum"] = self.stats.get("depth_sum", 0) + n_surv * D
            self.stats["depth_cnt"] = self.stats.get("depth_cnt", 0) + n_surv
        return vals

    @staticmethod
    def _ata_paired_eb(
        V_r: torch.Tensor,
        p0_c: torch.Tensor,
        own_mask_c: torch.Tensor,
        world_w: torch.Tensor,
        kappa: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """World-weighted paired Empirical-Bayes James-Stein shrinkage across R = W * K rollouts -> (q_raw, q_shrunk)."""
        N, W, K, _ = V_r.shape
        R = W * K
        w_rs = (world_w.unsqueeze(-1) / float(max(1, K))).expand(N, W, K).reshape(N, R)
        w_rs = w_rs / w_rs.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        q_raw = (V_r.view(N, R, 9) * w_rs.unsqueeze(-1)).sum(dim=1)
        if kappa <= 0.0 or R < 2:
            return q_raw, q_raw
        p0n = normalize_masked(p0_c, own_mask_c, floor=1e-12)
        base_r = (V_r * p0n[:, None, None, :]).sum(dim=-1, keepdim=True)  # [N, W, K, 1]
        delta_r = (V_r - base_r).view(N, R, 9)
        mu_b = (base_r.view(N, R) * w_rs).sum(dim=1, keepdim=True)
        mu_d = (delta_r * w_rs.unsqueeze(-1)).sum(dim=1)
        var_w = (w_rs.unsqueeze(-1) * (delta_r - mu_d.unsqueeze(1)).pow(2)).sum(dim=1) * (float(R) / float(max(1, R - 1)))
        se2_d = var_w * (w_rs.pow(2).sum(dim=1, keepdim=True))
        shrink = (mu_d * mu_d) / (mu_d * mu_d + float(kappa) * se2_d + 1e-12)
        return q_raw, mu_b + mu_d * shrink

    def _search_ataraxos(
        self,
        env,
        o: dict,
        srows: torch.Tensor,
        p0: torch.Tensor,
        own_leg: torch.Tensor,
        h_own: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Simultaneous-play Ataraxos search (arXiv:2511.07312 adapted with policy diversity & simultaneous MMD).

        Supports four root architectures via `cfg.ata_root`:
          - 'paired' : Stratified simultaneous opponent pairing + deep diverse rollouts + Ataraxos Eq. (8) MMD.
          - 'matrix' : Full k_own x k_opp root matrix via deep diverse rollouts + mmd1 / mmd2 / mmd_mix / mmd_eq solver.
          - 'iter'   : Multi-round Update-Equivalence Simultaneous MMD with accumulated payoffs & EB shrinkage.
          - 'halve'  : Two-stage Sequential-Halving Equilibrium (wide fast screen -> deep m x k_opp equilibrium).
        """
        c = self.cfg
        N, W, S = int(srows.numel()), c.worlds, c.dice
        dev = self.device
        root_ids, q0, opp_leg, h_opp, _, next_node = self._init_worlds(env, o, srows, W)
        bank_base = next_node  # N * W
        world_w = self._last_world_w if self._last_world_w is not None else torch.full((N, W), 1.0 / float(max(1, W)))

        p0_c, own_leg_c = p0.cpu(), own_leg.cpu()
        q0_c, opp_leg_c = q0.cpu(), opp_leg.cpu()
        own_mask_c = select_support(p0_c, own_leg_c, c.k_own, c.mass_own)  # [N, 9] CPU
        srows_c = srows.cpu()

        # Per-slot heterogeneous rollout temperatures across R = W * S rollout slots (policy diversity!)
        R = W * S
        t_o_base = float(c.roll_temp)
        t_p_base = t_o_base if c.roll_opp_temp is None else float(c.roll_opp_temp)
        t_hi = float(c.roll_temp_hi)

        def _make_slot_temps(n_slots: int) -> tuple[torch.Tensor, torch.Tensor]:
            to = torch.linspace(t_o_base, t_hi, n_slots, dtype=torch.float32, device=dev) if (t_hi > t_o_base and n_slots > 1) else torch.full((n_slots,), t_o_base, dtype=torch.float32, device=dev)
            tp = torch.linspace(t_p_base, t_hi, n_slots, dtype=torch.float32, device=dev) if (t_hi > t_p_base and n_slots > 1) else torch.full((n_slots,), t_p_base, dtype=torch.float32, device=dev)
            return to, tp

        slot_to, slot_tp = _make_slot_temps(R)

        if c.ata_root == "matrix":
            opp_mask_c = select_support(q0_c, opp_leg_c, c.k_opp, c.mass_opp)  # [N, W, 9] CPU
            cells_c = own_mask_c[:, None, :, None] & opp_mask_c[:, :, None, :]  # [N, W, 9, 9] CPU
            ir0, iw0, ia0, ib0 = torch.nonzero(cells_c, as_tuple=True)
            C = int(ir0.numel())
            ir_c = ir0.repeat_interleave(S)
            iw_c = iw0.repeat_interleave(S)
            ia_c = ia0.repeat_interleave(S).to(torch.uint8)
            ib_c = ib0.repeat_interleave(S).to(torch.uint8)
            ik_c = torch.arange(S).repeat(C)
            parents = root_ids[ir_c, iw_c]
            me_c = (srows_c[ir_c] % 2).long()
            a1_0 = torch.where(me_c == 0, ia_c, ib_c)
            a2_0 = torch.where(me_c == 1, ia_c, ib_c)
            d_0 = nonzero_seeds((N, W, S), self.gen)[ir_c, iw_c, ik_c]
            ir_d, iw_d = ir_c.to(dev), iw_c.to(dev)
            h_own_j = None if h_own is None else h_own[ir_d]
            h_opp_j = None if h_opp is None else h_opp[ir_d, iw_d]
            r_slot = (ik_c * W + iw_c).to(dev)
            crn_g = (ir_c * R + iw_c * S + ik_c) if c.ata_crn_rollout else None

            vals = self._rollout_batch(
                env, parents, a1_0, a2_0, d_0, me_c, h_own_j, h_opp_j,
                slot_to[r_slot], slot_tp[r_slot], crn_g, N * R, bank_base,
            )
            vals_cs = vals.cpu().view(C, S)
            if c.ata_eb_shrink > 0.0 and W * S >= 2:
                M_r = torch.zeros((N, W, S, 9, 9), dtype=torch.float32)
                M_r[ir0, iw0, :, ia0, ib0] = vals_cs
                M_mat = apply_eb_shrinkage(M_r, p0_c, q0_c, own_mask_c, opp_mask_c, c.ata_eb_shrink, world_w=world_w)
            else:
                M_mat = torch.zeros((N, W, 9, 9), dtype=torch.float32)
                M_mat[ir0, iw0, ia0, ib0] = vals_cs.mean(-1)

            ts = time.perf_counter()
            x_sol, q_sol, v_sol = solve_ataraxos_matrix(
                M_mat, p0_c, q0_c, own_mask_c, opp_mask_c,
                solver=c.ata_solver, beta=c.ata_beta, alpha=c.ata_alpha,
                beta_opp=c.ata_beta_opp, alpha_opp=c.ata_alpha_opp, world_w=world_w,
            )
            self.stats["solve_s"] += time.perf_counter() - ts
            own_mask_d = own_mask_c.to(dev)
            pol = self._merge_tail_policy(x_sol.to(dev), p0, own_mask_d)
            return pol, q_sol.to(dev), v_sol.to(dev)

        if c.ata_root == "halve":
            # Stage 1: Screen k_own actions with fast S1xW rollouts to depth D1 against stratified q0
            S1 = max(1, int(c.ata_halve_s1))
            D1 = max(1, int(c.ata_halve_d1))
            R1 = W * S1
            to1, tp1 = _make_slot_temps(R1)
            eps_r = float(c.ata_root_opp_eps)
            unif_opp = opp_leg_c.float() / opp_leg_c.float().sum(-1, keepdim=True).clamp_min(1.0)
            q_samp = normalize_masked((1.0 - eps_r) * q0_c + eps_r * unif_opp, opp_leg_c, floor=1e-12)
            b_r1 = self._stratify_opp_actions(q_samp, opp_leg_c, S1)

            ir_a, ia_a = torch.nonzero(own_mask_c, as_tuple=True)
            A_tot = int(ir_a.numel())
            ir_c1 = ir_a.repeat_interleave(R1)
            ia_c1 = ia_a.repeat_interleave(R1).to(torch.uint8)
            r_idx1 = torch.arange(R1).repeat(A_tot)
            iw_c1 = r_idx1 // S1
            ik_c1 = r_idx1 % S1
            me_c1 = (srows_c[ir_c1] % 2).long()
            ib_c1 = b_r1[ir_c1, iw_c1, ik_c1]
            a1_1 = torch.where(me_c1 == 0, ia_c1, ib_c1)
            a2_1 = torch.where(me_c1 == 1, ia_c1, ib_c1)
            d_1 = nonzero_seeds((N, W, S1), self.gen)[ir_c1, iw_c1, ik_c1]
            ir_d1, iw_d1 = ir_c1.to(dev), iw_c1.to(dev)
            t_slot1 = (ik_c1 * W + iw_c1).to(dev)
            crn_g1 = (ir_c1 * R1 + r_idx1) if c.ata_crn_rollout else None
            vals1 = self._rollout_batch(
                env, root_ids[ir_c1, iw_c1], a1_1, a2_1, d_1, me_c1,
                None if h_own is None else h_own[ir_d1],
                None if h_opp is None else h_opp[ir_d1, iw_d1],
                to1[t_slot1], tp1[t_slot1], crn_g1, N * R1, bank_base, depth_override=D1,
            )
            V_r1 = torch.zeros((N, W, S1, 9), dtype=torch.float32)
            V_r1[ir_a, :, :, ia_a] = vals1.cpu().view(A_tot, W, S1)
            q1_raw, q1_sh = self._ata_paired_eb(V_r1, p0_c, own_mask_c, world_w, c.ata_eb_shrink)

            # Rank own actions by Stage-1 Ataraxos MMD score and keep top m survivors
            m_keep = max(1, min(int(c.ata_halve_m), 9))
            sc1 = (q1_sh + float(c.ata_beta) * p0_c.clamp_min(1e-12).log()).masked_fill(~own_mask_c, float("-inf"))
            top_a = torch.argsort(sc1, dim=-1, descending=True)[:, :m_keep]
            surv_mask_c = torch.zeros_like(own_mask_c)
            surv_mask_c.scatter_(1, top_a, True)
            surv_mask_c &= own_mask_c

            # Stage 2: Deep m x k_opp simultaneous equilibrium rollouts on ONLY surviving moves
            opp_mask_c = select_support(q0_c, opp_leg_c, c.k_opp, c.mass_opp)
            cells2 = surv_mask_c[:, None, :, None] & opp_mask_c[:, :, None, :]
            ir0, iw0, ia0, ib0 = torch.nonzero(cells2, as_tuple=True)
            C2 = int(ir0.numel())
            ir_c2 = ir0.repeat_interleave(S)
            iw_c2 = iw0.repeat_interleave(S)
            ia_c2 = ia0.repeat_interleave(S).to(torch.uint8)
            ib_c2 = ib0.repeat_interleave(S).to(torch.uint8)
            ik_c2 = torch.arange(S).repeat(C2)
            me_c2 = (srows_c[ir_c2] % 2).long()
            a1_2 = torch.where(me_c2 == 0, ia_c2, ib_c2)
            a2_2 = torch.where(me_c2 == 1, ia_c2, ib_c2)
            d_2 = nonzero_seeds((N, W, S), self.gen)[ir_c2, iw_c2, ik_c2]
            ir_d2, iw_d2 = ir_c2.to(dev), iw_c2.to(dev)
            r_slot2 = (ik_c2 * W + iw_c2).to(dev)
            crn_g2 = (ir_c2 * R + iw_c2 * S + ik_c2) if c.ata_crn_rollout else None
            vals2 = self._rollout_batch(
                env, root_ids[ir_c2, iw_c2], a1_2, a2_2, d_2, me_c2,
                None if h_own is None else h_own[ir_d2],
                None if h_opp is None else h_opp[ir_d2, iw_d2],
                slot_to[r_slot2], slot_tp[r_slot2], crn_g2, N * R, bank_base,
            )
            vals2_cs = vals2.cpu().view(C2, S)
            if c.ata_eb_shrink > 0.0 and W * S >= 2:
                M_r2 = torch.zeros((N, W, S, 9, 9), dtype=torch.float32)
                M_r2[ir0, iw0, :, ia0, ib0] = vals2_cs
                M_surv = apply_eb_shrinkage(M_r2, p0_c, q0_c, surv_mask_c, opp_mask_c, c.ata_eb_shrink, world_w=world_w)
            else:
                M_surv = torch.zeros((N, W, 9, 9), dtype=torch.float32)
                M_surv[ir0, iw0, ia0, ib0] = vals2_cs.mean(-1)

            ts = time.perf_counter()
            x_surv, q_surv, _ = solve_ataraxos_matrix(
                M_surv, p0_c, q0_c, surv_mask_c, opp_mask_c,
                solver=c.ata_halve_solver, beta=c.ata_beta, alpha=c.ata_alpha,
                beta_opp=c.ata_beta_opp, alpha_opp=c.ata_alpha_opp, world_w=world_w,
            )
            # Align eliminated Stage-1 moves with Stage-2 calibrated value baseline, then finalize full MMD
            surv_p = normalize_masked(p0_c, surv_mask_c, floor=1e-12)
            v_shift = (surv_p * (q_surv - q1_sh)).sum(dim=-1, keepdim=True)
            q_comb = torch.where(surv_mask_c, q_surv, q1_sh + v_shift)
            x_sol, _ = ataraxos_mmd_update(q_comb, p0_c, own_mask_c, c.ata_beta, c.ata_alpha)
            self.stats["solve_s"] += time.perf_counter() - ts
            own_mask_d = own_mask_c.to(dev)
            pol = self._merge_tail_policy(x_sol.to(dev), p0, own_mask_d)
            q_d = torch.where(surv_mask_c, q_surv, q1_raw).to(dev)
            return pol, q_d, (pol * q_d).sum(-1)

        # Shared index layout for 'paired' and 'iter': pair EVERY candidate own action a with all (W, S) slots!
        ir_a, ia_a = torch.nonzero(own_mask_c, as_tuple=True)  # [A_tot] CPU
        A_tot = int(ir_a.numel())
        ir_c = ir_a.repeat_interleave(R)
        ia_c = ia_a.repeat_interleave(R).to(torch.uint8)
        r_idx = torch.arange(R).repeat(A_tot)
        iw_c = r_idx // S
        ik_c = r_idx % S
        parents = root_ids[ir_c, iw_c]
        me_c = (srows_c[ir_c] % 2).long()
        ir_d, iw_d, r_d = ir_c.to(dev), iw_c.to(dev), r_idx.to(dev)
        h_own_j = None if h_own is None else h_own[ir_d]
        h_opp_j = None if h_opp is None else h_opp[ir_d, iw_d]
        t_slot = (ik_c * W + iw_c).to(dev)
        temps_o_j = slot_to[t_slot]
        temps_p_j = slot_tp[t_slot]
        crn_g = (ir_c * R + r_idx) if c.ata_crn_rollout else None
        eps_r = float(c.ata_root_opp_eps)
        unif_opp = opp_leg_c.float() / opp_leg_c.float().sum(-1, keepdim=True).clamp_min(1.0)

        if c.ata_root == "paired":
            q_samp = normalize_masked((1.0 - eps_r) * q0_c + eps_r * unif_opp, opp_leg_c, floor=1e-12)
            b_r = self._stratify_opp_actions(q_samp, opp_leg_c, S)  # [N, W, S] uint8 CPU
            ib_c = b_r[ir_c, iw_c, ik_c]
            a1_0 = torch.where(me_c == 0, ia_c, ib_c)
            a2_0 = torch.where(me_c == 1, ia_c, ib_c)
            d_0 = nonzero_seeds((N, W, S), self.gen)[ir_c, iw_c, ik_c]

            vals = self._rollout_batch(
                env, parents, a1_0, a2_0, d_0, me_c, h_own_j, h_opp_j,
                temps_o_j, temps_p_j, crn_g, N * R, bank_base,
            )
            vals_mat = vals.cpu().view(A_tot, W, S)  # [A_tot, W, S]
            V_r = torch.zeros((N, W, S, 9), dtype=torch.float32)
            V_r[ir_a, :, :, ia_a] = vals_mat
            if c.ata_root_is_weight and eps_r > 0.0:
                b_long = b_r.long()
                w_is = q0_c.gather(-1, b_long) / q_samp.gather(-1, b_long).clamp_min(1e-8)
                w_is = w_is / w_is.sum(dim=-1, keepdim=True).clamp_min(1e-12) * float(S)
                V_r = V_r * w_is.unsqueeze(-1)
            q_est, q_for_mmd = self._ata_paired_eb(V_r, p0_c, own_mask_c, world_w, c.ata_eb_shrink)
            ts = time.perf_counter()
            x_sol, _ = ataraxos_mmd_update(q_for_mmd, p0_c, own_mask_c, c.ata_beta, c.ata_alpha)
            self.stats["solve_s"] += time.perf_counter() - ts
            own_mask_d = own_mask_c.to(dev)
            pol = self._merge_tail_policy(x_sol.to(dev), p0, own_mask_d)
            q_d = q_est.to(dev)
            return pol, q_d, (pol * q_d).sum(-1)

        # ata_root == "iter": Multi-round Simultaneous Equilibrium MMD with cumulative EB payoffs & world weighting
        T = max(1, int(c.ata_rounds))
        b_opp = c.ata_beta if c.ata_beta_opp is None else float(c.ata_beta_opp)
        a_opp = c.ata_alpha if c.ata_alpha_opp is None else float(c.ata_alpha_opp)
        eta_o = float(c.ata_eta)
        eta_p = eta_o if c.ata_eta_opp is None else float(c.ata_eta_opp)

        x = normalize_masked(p0_c, own_mask_c, floor=1e-12)
        lx = x.clamp_min(1e-30).log()
        y = normalize_masked(q0_c, opp_leg_c, floor=1e-12)
        ly = y.clamp_min(1e-30).log()
        V_rounds: list[torch.Tensor] = []

        for _rnd in range(T):
            q_samp = normalize_masked((1.0 - eps_r) * y + eps_r * unif_opp, opp_leg_c, floor=1e-12)
            b_r = self._stratify_opp_actions(q_samp, opp_leg_c, S)  # [N, W, S] uint8 CPU
            ib_c = b_r[ir_c, iw_c, ik_c]
            a1_0 = torch.where(me_c == 0, ia_c, ib_c)
            a2_0 = torch.where(me_c == 1, ia_c, ib_c)
            d_0 = nonzero_seeds((N, W, S), self.gen)[ir_c, iw_c, ik_c]

            vals = self._rollout_batch(
                env, parents, a1_0, a2_0, d_0, me_c, h_own_j, h_opp_j,
                temps_o_j, temps_p_j, crn_g, N * R, bank_base,
            )
            vals_mat = vals.cpu().view(A_tot, W, S)
            V_r = torch.zeros((N, W, S, 9), dtype=torch.float32)
            V_r[ir_a, :, :, ia_a] = vals_mat

            if c.ata_root_is_weight and eps_r > 0.0:
                b_long = b_r.long()
                w_is = y.gather(-1, b_long) / q_samp.gather(-1, b_long).clamp_min(1e-8)
                w_is = w_is / w_is.sum(dim=-1, keepdim=True).clamp_min(1e-12) * float(S)
                V_r = V_r * w_is.unsqueeze(-1)
            V_rounds.append(V_r)
            V_cat = torch.cat(V_rounds, dim=2)
            q_own_cum, q_own_sh = self._ata_paired_eb(V_cat, p0_c, own_mask_c, world_w, c.ata_eb_shrink)

            # Exact Rao-Blackwellized opponent payoff for each sampled (n, w, s) against our current mixed policy x
            u_opp_r = -(V_r * x[:, None, None, :]).sum(dim=-1)  # [N, W, S]
            opp_sum = torch.zeros((N, W, 9), dtype=torch.float32)
            opp_cnt = torch.zeros((N, W, 9), dtype=torch.float32)
            b_long = b_r.long()
            opp_sum.scatter_add_(-1, b_long, u_opp_r)
            opp_cnt.scatter_add_(-1, b_long, torch.ones_like(u_opp_r))
            base_opp = u_opp_r.mean(dim=-1, keepdim=True)
            adv_opp = torch.where(
                opp_cnt > 0.0,
                (opp_sum / opp_cnt.clamp_min(1.0) - base_opp) * (opp_cnt / (opp_cnt + 1.0)),
                torch.zeros_like(opp_sum),
            )

            ts = time.perf_counter()
            x, lx = ataraxos_mmd_update(q_own_sh, p0_c, own_mask_c, c.ata_beta, c.ata_alpha, prev_logp=lx, eta=eta_o)
            y, ly = ataraxos_mmd_update(adv_opp, q0_c, opp_leg_c, b_opp, a_opp, prev_logp=ly, eta=eta_p)
            self.stats["solve_s"] += time.perf_counter() - ts

        q_final_raw, q_final_sh = self._ata_paired_eb(torch.cat(V_rounds, dim=2), p0_c, own_mask_c, world_w, c.ata_eb_shrink)
        x_fin, _ = ataraxos_mmd_update(q_final_sh, p0_c, own_mask_c, c.ata_beta, c.ata_alpha)
        own_mask_d = own_mask_c.to(dev)
        pol = self._merge_tail_policy(x_fin.to(dev), p0, own_mask_d)
        q_d = q_final_raw.to(dev)
        return pol, q_d, (pol * q_d).sum(-1)


class ExItEvalPlayer:
    """evaluate.py-compatible player wrapping BatchedExItSearcher (zero-leak, supports Loxias & SelfPlayModel)."""

    def __init__(self, runner: ModelRunner, cfg: ExItSearchConfig, seed: int = 0, temperature: float | None = None):
        if cfg.score_util_w > 0.0 and runner.score_util_w == 0.0:
            runner.score_util_w = float(cfg.score_util_w)
            runner.score_util_scale = float(cfg.score_util_scale)
        self.runner = runner
        self.searcher = BatchedExItSearcher(runner, cfg, seed=seed)
        self.d = runner.d
        self.temperature = temperature
        self.env = None
        self._cand_mask: torch.Tensor | None = None

    def attach(self, env, R: int, device) -> None:
        self.env = env
        self.searcher.tree_cap = 0
        self.searcher._tree_env = env
        self.searcher._p_seeds = None
        self._cand_mask = None

    @torch.no_grad()
    def pre_step(self, o: dict, valid: torch.Tensor, amp: bool) -> None:
        if not self.searcher.cfg.particles or self._cand_mask is None:
            return
        active = torch.nonzero(self._cand_mask).reshape(-1)
        if active.numel() > 0:
            self.searcher.update_particles(self.env, o, active)

    @torch.no_grad()
    def __call__(self, o: dict, rows: torch.Tensor, h: torch.Tensor, amp: bool):
        if self.searcher.cfg.particles and self._cand_mask is None:
            # Record candidate rows on turn 0 cleanly for persistent particle tracking (evaluate.py layout)
            R = o["legal"].shape[0]
            r_cpu = rows.cpu()
            cand_sides = r_cpu % 2
            g_ids = r_cpu // 2
            m = torch.zeros(R, dtype=torch.bool)
            for g, s in zip(g_ids.tolist(), cand_sides.tolist()):
                m[2 * g + s] = True
            # Fill unstarted pairs consistently using (g // 2) % 2 convention
            for g in range(R // 2):
                if not m[2 * g] and not m[2 * g + 1]:
                    m[2 * g + ((g // 2) % 2)] = True
            self._cand_mask = m.to(o["legal"].device)
            self.searcher.update_particles(self.env, o, torch.nonzero(self._cand_mask).reshape(-1))
        leg = o["legal"][rows]
        root_bel = None
        need_root_bel = (
            self.runner.is_loxias
            and self.searcher.cfg.belief_final_layer
            and self.searcher.cfg.belief_world_w > 0.0
            and hasattr(self.runner.model, "belief_species")
        )
        if self.searcher.cfg.regret_warm_w > 0.0 and self.runner.qadv_head is not None and self.runner.is_loxias:
            lg, vv, qadv = self.runner.forward_with_qadv(o["ids"][rows], o["floats"][rows], leg)
            hn = None
        elif need_root_bel:
            qadv = None
            lg, vv, root_bel = self.runner.forward_with_belief(o["ids"][rows], o["floats"][rows], leg)
            hn = None
        else:
            qadv = None
            lg, vv, hn = self.runner.forward(
                o["ids"][rows], o["floats"][rows], leg,
                None if self.runner.is_loxias else o["events"][rows],
                None if self.runner.is_loxias else o["n_events"][rows],
                None if self.runner.is_loxias else h,
            )
        out = self.searcher.search(self.env, o, rows, lg, vv, hn, q_adv_hint=qadv, root_belief=root_bel)
        pol = out["policy"].clamp_min(1e-30)
        sr_logits = pol.log().masked_fill(leg.to(self.runner.device) == 0, float("-inf"))
        h_ret = h if hn is None else hn
        return sr_logits.to(o["floats"].device), h_ret.to(o["floats"].device)


class FastPlainPlayer:
    """Fast ModelRunner-backed plain policy player for evaluate.py (exact same fp16/f32 runner as ExItEvalPlayer)."""

    def __init__(self, runner: ModelRunner, temperature: float | None = None):
        self.runner = runner
        self.d = runner.d
        self.temperature = temperature

    @torch.no_grad()
    def __call__(self, o: dict, rows: torch.Tensor, h: torch.Tensor, amp: bool):
        leg = o["legal"][rows]
        lg, _, hn = self.runner.forward(
            o["ids"][rows], o["floats"][rows], leg,
            None if self.runner.is_loxias else o["events"][rows],
            None if self.runner.is_loxias else o["n_events"][rows],
            None if self.runner.is_loxias else h,
        )
        h_ret = h if hn is None else hn
        return lg.to(o["floats"].device), h_ret.to(o["floats"].device)
