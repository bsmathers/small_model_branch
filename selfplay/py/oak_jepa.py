"""JEPA (Joint Embedding Predictive Architecture) modules for Gen 1 OU RL & Search.

Follows established JEPA + RL in games prior art:
  - SPR (Schwarzer et al., ICLR 2021) & BYOL-Explore (Guo et al., ICML 2022):
      Multi-step action-conditioned latent dynamics P_phi(z_t, u_a) -> z_hat_{t+1} predicting
      stop-gradient EMA encoder targets with projector + predictor asymmetry (collapse-proof).
  - EfficientZero (Ye et al., NeurIPS 2021) & TD-MPC2 (Hansen et al., ICLR 2024):
      RMSNorm residual latent transitions + value-equivalent grounding (applying `value_head`
      directly to predicted next latents z_hat_{t+k} against next-turn value targets).
  - VICReg / LeJEPA variance floor (Bardes et al., ICLR 2022; Balestriero & LeCun, 2025):
      Lightweight per-dimension std floor on projected embeddings to guarantee zero rank collapse.

Strict S_4 x S_5 x S_6 permutation equivariance:
  Actions are NEVER indexed by fixed one-hot slots; every action `a in 0..8` is conditioned via
  its own transformer token `u_a` from `[our_moves (0..3), our_bench (4..8)]`.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from loxias_model import RMSNorm, grad_scale


class _SwiGLUResidualTransition(nn.Module):
    """Residual SwiGLU transition block with zero-init output and RMSNorm latent stabilization.

    At initialization `delta == 0`, so `z_next == RMSNorm(z)` — preserving calibrated pretrained
    value predictions on step 0 when fine-tuning from a distilled checkpoint.
    """

    def __init__(self, d_latent: int, d_cond: int, hidden_mult: float = 2.0, rms_eps: float = 1e-6, init_std: float = 0.0):
        super().__init__()
        d_in = int(d_latent) + int(d_cond)
        d_hid = max(64, int(round(d_latent * hidden_mult)))
        self.in_norm = RMSNorm(d_latent, eps=rms_eps)
        self.cond_norm = RMSNorm(d_cond, eps=rms_eps)
        self.w_gate = nn.Linear(d_in, d_hid, bias=False)
        self.w_val = nn.Linear(d_in, d_hid, bias=False)
        self.w_out = nn.Linear(d_hid, d_latent, bias=False)
        self.out_norm = RMSNorm(d_latent, eps=rms_eps)
        if init_std > 0.0:
            nn.init.normal_(self.w_out.weight, mean=0.0, std=float(init_std))
        else:
            nn.init.zeros_(self.w_out.weight)

    def predict_delta(self, z: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """Predict raw latent turn delta `delta_z` (no identity skip — eliminates z_next ≈ z_t shortcut)."""
        if not torch.is_autocast_enabled():
            dt = self.w_gate.weight.dtype
            z = z.to(dt)
            cond = cond.to(dt)
        z_n = self.in_norm(z)
        c_n = self.cond_norm(cond)
        inp = torch.cat([z_n, c_n], dim=-1)
        return self.w_out(F.silu(self.w_gate(inp)) * self.w_val(inp))

    def forward(self, z: torch.Tensor, cond: torch.Tensor, *, return_delta: bool = False):
        delta = self.predict_delta(z, cond)
        z_in = z.to(delta.dtype) if not torch.is_autocast_enabled() else z
        z_next = self.out_norm(z_in + delta)
        return (z_next, delta) if return_delta else z_next


class ActionJepaHead(nn.Module):
    """Action-conditioned JEPA dynamics + SPR/BYOL projector-predictor + optional 1-ply value refinement.

    Designed to attach cleanly to `OakNanoModel`, `OakPerceiverModel`, or `OakRby5Model`:
      - `predict_next(z, u_a)`       : single action transition `[B, d] -> [B, d]`
      - `predict_all_actions(z, U)`  : batched 1-ply lookahead over all 9 actions `[B, 9, d]`
      - `project(z)`                 : BYOL/SPR projector (shared architecture; target uses EMA weights)
      - `predict_proj(p)`            : online-only asymmetric predictor bottleneck
      - `refine_value(...)`          : optional zero-init gated 1-ply Bellman value refinement
    """

    def __init__(
        self,
        d_latent: int,
        d_act: int | None = None,
        *,
        proj_dim: int = 128,
        hidden_mult: float = 2.0,
        rms_eps: float = 1e-6,
        val_refine: bool = False,
    ):
        super().__init__()
        self.d_latent = int(d_latent)
        self.d_act = int(d_latent if d_act is None else d_act)
        self.proj_dim = int(proj_dim)
        self.val_refine = bool(val_refine)

        self.transition = _SwiGLUResidualTransition(
            self.d_latent, self.d_act, hidden_mult=hidden_mult, rms_eps=rms_eps,
        )

        # SPR / BYOL projector (online uses self.projector; target uses ema.jepa_head.projector)
        self.projector = nn.Sequential(
            nn.Linear(self.d_latent, self.proj_dim, bias=False),
            nn.LayerNorm(self.proj_dim),
            nn.SiLU(),
            nn.Linear(self.proj_dim, self.proj_dim, bias=False),
        )
        # Asymmetric online-only predictor bottleneck (prevents collapse alongside EMA target)
        d_pred = max(32, self.proj_dim // 2)
        self.predictor = nn.Sequential(
            nn.Linear(self.proj_dim, d_pred, bias=False),
            nn.LayerNorm(d_pred),
            nn.SiLU(),
            nn.Linear(d_pred, self.proj_dim, bias=False),
        )

        # Learnable zero-init gate for optional 1-ply lookahead value refinement
        if self.val_refine:
            self.val_refine_gate = nn.Parameter(torch.zeros(()))
        else:
            self.register_parameter("val_refine_gate", None)

    def predict_next(self, z: torch.Tensor, u_act: torch.Tensor, *, return_delta: bool = False):
        return self.transition(z, u_act, return_delta=return_delta)

    def predict_all_actions(self, z: torch.Tensor, act_tokens: torch.Tensor, *, return_delta: bool = False):
        """Predict next latent for all 9 actions in parallel: z [B, d], act_tokens [B, 9, d_act] -> [B, 9, d]."""
        z_exp = z.unsqueeze(1).expand(-1, act_tokens.shape[1], -1)
        return self.transition(z_exp, act_tokens, return_delta=return_delta)

    def project(self, z: torch.Tensor) -> torch.Tensor:
        if not torch.is_autocast_enabled():
            z = z.to(self.projector[0].weight.dtype)
        return self.projector(z)

    def predict_proj(self, z: torch.Tensor) -> torch.Tensor:
        return self.predictor(self.project(z))

    def refine_value(
        self,
        z: torch.Tensor,
        act_tokens: torch.Tensor,
        policy_logits: torch.Tensor,
        legal_u8: torch.Tensor,
        value_head: nn.Module,
        v_direct: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute 1-ply JEPA lookahead value logits for all 9 actions and gated residual state value.

        Returns:
          v_refined : [B, 3] float32 state W/L/D logits
          v_all     : [B, 9, 3] float32 1-ply action-conditioned W/L/D logits
        """
        z_all = self.predict_all_actions(z, act_tokens)               # [B, 9, d]
        v_all = value_head(z_all).float()                             # [B, 9, 3]
        if not self.val_refine or self.val_refine_gate is None:
            return v_direct, v_all
        legal = legal_u8 > 0
        lg = policy_logits.detach().float().masked_fill(~legal, -1e4)
        pi = torch.softmax(lg, dim=-1)
        pi = torch.where(legal, pi, torch.zeros_like(pi))
        pi = pi / pi.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        v_1ply = (pi.unsqueeze(-1) * v_all).sum(dim=1)                # [B, 3]
        alpha = torch.tanh(self.val_refine_gate).float()
        v_refined = v_direct + alpha * (v_1ply - v_direct)
        return v_refined, v_all


def compute_jepa_multistep_loss(
    jepa_head: ActionJepaHead,
    value_head: nn.Module,
    cls_t: torch.Tensor,
    act_tok_t: torch.Tensor,
    ema_proj_targets: torch.Tensor,
    ema_act_future: torch.Tensor | None,
    tgt_v_future: torch.Tensor,
    valid_future: torch.Tensor,
    *,
    trunk_scale: float = 0.15,
    val_equiv_w: float = 0.50,
    var_floor_w: float = 0.05,
    step_decay: float = 0.50,
    delta_mode: bool = False,
    ema_delta_raw: torch.Tensor | None = None,
    delta_l1_w: float = 0.25,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute K-step SPR/EfficientZero/TD-MPC2 JEPA (or Delta-JEPA) loss over contiguous trajectory steps.

    When `delta_mode=True`, `ema_proj_targets[:, k]` holds `ema_proj(z_{t+k+1} - z_{t+k})` (the projected
    turn difference) and the cosine/L1 matching loss is applied strictly to the predicted turn delta `delta_hat`
    (zero identity skip -> eliminates the trivial `z_next ≈ z_t` cos=0.976 shortcut!).
    """
    K = int(ema_proj_targets.shape[1])
    z = grad_scale(cls_t.float(), trunk_scale)
    u0 = grad_scale(act_tok_t.float(), trunk_scale)

    dyn_sum = cls_t.new_zeros((), dtype=torch.float32)
    veq_sum = cls_t.new_zeros((), dtype=torch.float32)
    var_sum = cls_t.new_zeros((), dtype=torch.float32)
    cos_sum = cls_t.new_zeros((), dtype=torch.float32)
    w_sum = cls_t.new_zeros((), dtype=torch.float32)

    for k in range(K):
        u_k = u0 if k == 0 else ema_act_future[:, k - 1].to(z.dtype)
        z, delta_k = jepa_head.predict_next(z, u_k, return_delta=True)

        m_k = valid_future[:, k].float()                              # [B]
        m_den = m_k.sum().clamp_min(1.0)
        has_k = (m_k.sum() > 0.5).float()
        wk = (step_decay ** k) * has_k

        # 1. SPR / BYOL normalized cosine dynamics loss (on turn delta when delta_mode=True, else next state)
        match_z = delta_k if delta_mode else z
        p_online = jepa_head.predict_proj(match_z).float()            # [B, P]
        p_tgt = ema_proj_targets[:, k].float()                        # [B, P] (already stop-grad)
        cos_k = F.cosine_similarity(p_online, p_tgt, dim=-1, eps=1e-6)
        dyn_k = ((1.0 - cos_k) * m_k).sum() / m_den
        if delta_mode and ema_delta_raw is not None and delta_l1_w > 0.0:
            l1_rows = F.smooth_l1_loss(delta_k.float(), ema_delta_raw[:, k].float(), reduction="none").mean(dim=-1)
            dyn_k = dyn_k + delta_l1_w * ((l1_rows * m_k).sum() / m_den)
        cos_mean_k = (cos_k * m_k).sum() / m_den

        # 2. EfficientZero / TD-MPC2 value-equivalence loss (apply value_head directly to z_hat)
        v_hat_k = value_head(z).float()                               # [B, 3]
        ce_k = -(tgt_v_future[:, k].float() * F.log_softmax(v_hat_k, dim=-1)).sum(dim=-1)
        veq_k = (ce_k * m_k).sum() / m_den

        # 3. VICReg / LeJEPA variance floor on online projection (only at k=0)
        if k == 0 and var_floor_w > 0.0:
            p_raw = jepa_head.project(match_z).float()
            mu = (p_raw * m_k[:, None]).sum(dim=0, keepdim=True) / m_den
            var = (((p_raw - mu) ** 2) * m_k[:, None]).sum(dim=0) / m_den
            std = torch.sqrt(var + 1e-4)
            var_sum = F.relu(1.0 - std).mean() * has_k

        dyn_sum = dyn_sum + wk * dyn_k
        veq_sum = veq_sum + wk * veq_k
        cos_sum = cos_sum + wk * cos_mean_k
        w_sum = w_sum + wk

    norm_w = w_sum.clamp_min(1.0)
    dyn_loss = dyn_sum / norm_w
    veq_loss = veq_sum / norm_w
    cos_avg = cos_sum / norm_w
    total = dyn_loss + val_equiv_w * veq_loss + var_floor_w * var_sum
    metrics = {
        "jepa_dyn": dyn_loss.detach(),
        "jepa_veq": veq_loss.detach(),
        "jepa_cos": cos_avg.detach(),
        "jepa_var": var_sum.detach(),
    }
    return total, metrics


class JointActionJepaWorldModel(nn.Module):
    """Joint-action 1-ply latent world model for fast GPU search on small models (OakNano / OakPerceiver).

    Given a root position encoded once (`z_mine [B, d]`, `u_mine_all [B, 9, d_act]`) and determinized
    opponent action tokens (`u_opp_all [B, 9, d_act]` from opponent-perspective root encoding), predicts:
      - Next-turn latent `z_hat_{t+1}(a, b) = P_phi(z_mine, u_mine(a), u_opp(b))` for ALL 81 `(a, b)` pairs
        in ONE batched MLP pass (<0.2 ms on GPU, zero Zig leaf steps, zero leaf Transformer passes!).
      - Next-turn expected W/L/D value logits `V_wm(z_hat_{t+1}(a, b))` (already marginalized over Gen 1
        RNG rolls & hidden-set uncertainty!).
      - Also supports single-player opponent-marginalized 1-ply mode (`u_opp = 0` / marginal head) for
        zero-belief-world 1-ply lookahead.
    """

    def __init__(
        self,
        d_latent: int,
        d_act: int | None = None,
        *,
        proj_dim: int = 128,
        hidden_mult: float = 2.0,
        rms_eps: float = 1e-6,
    ):
        super().__init__()
        self.d_latent = int(d_latent)
        self.d_act = int(d_latent if d_act is None else d_act)
        self.proj_dim = int(proj_dim)

        # Joint-action transition: cond = [u_mine, u_opp]
        self.transition = _SwiGLUResidualTransition(
            self.d_latent, 2 * self.d_act, hidden_mult=hidden_mult, rms_eps=rms_eps,
        )
        # Dedicated residual W/L/D value readout on predicted next latent (MarkBrub search-value style)
        d_v = max(64, self.d_latent // 2)
        self.val_fc1 = nn.Linear(self.d_latent, d_v)
        self.val_fc2 = nn.Linear(d_v, 3)
        self.val_skip = nn.Linear(self.d_latent, 3)
        nn.init.zeros_(self.val_fc2.weight)
        nn.init.zeros_(self.val_fc2.bias)

        # Latent matching projector + predictor (for JEPA target alignment against real E(s_{t+1}))
        self.projector = nn.Sequential(
            nn.Linear(self.d_latent, self.proj_dim, bias=False),
            nn.LayerNorm(self.proj_dim),
            nn.SiLU(),
            nn.Linear(self.proj_dim, self.proj_dim, bias=False),
        )
        d_pred = max(32, self.proj_dim // 2)
        self.predictor = nn.Sequential(
            nn.Linear(self.proj_dim, d_pred, bias=False),
            nn.LayerNorm(d_pred),
            nn.SiLU(),
            nn.Linear(d_pred, self.proj_dim, bias=False),
        )

    def init_value_from(self, value_head: nn.Linear) -> None:
        """Warm-start `val_skip` from the pretrained backbone's `value_head`."""
        with torch.no_grad():
            self.val_skip.weight.copy_(value_head.weight)
            self.val_skip.bias.copy_(value_head.bias)

    def value_from_latent(self, z: torch.Tensor) -> torch.Tensor:
        """Map predicted latent `z [..., d]` -> W/L/D logits `[..., 3]`."""
        zf = z.float()
        return self.val_skip(zf) + self.val_fc2(F.silu(self.val_fc1(zf)))

    def predict_pair(
        self,
        z_mine: torch.Tensor,
        u_mine: torch.Tensor,
        u_opp: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Predict next latent `[..., d]` and W/L/D logits `[..., 3]` for paired `(u_mine, u_opp)`."""
        cond = torch.cat([u_mine, u_opp], dim=-1)
        z_next = self.transition(z_mine, cond)
        v_logits = self.value_from_latent(z_next)
        return z_next, v_logits

    def predict_payoff_matrix(
        self,
        z_mine: torch.Tensor,
        u_mine_all: torch.Tensor,
        u_opp_all: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluate the full 9x9 joint-action payoff matrix in one batched GPU pass.

        Args:
          z_mine     : [B, d]
          u_mine_all : [B, A, d_act]  (A <= 9)
          u_opp_all  : [B, O, d_act]  (O <= 9)

        Returns:
          win_mat : [B, A, O] float32 expected score P(W) + 0.5*P(D) in [0, 1]
          v_logits: [B, A, O, 3] float32 W/L/D logits
        """
        B, A, _ = u_mine_all.shape
        O = u_opp_all.shape[1]
        z_e = z_mine[:, None, None, :].expand(B, A, O, -1)
        um_e = u_mine_all[:, :, None, :].expand(B, A, O, -1)
        uo_e = u_opp_all[:, None, :, :].expand(B, A, O, -1)
        _, v_logits = self.predict_pair(z_e, um_e, uo_e)
        probs = torch.softmax(v_logits, dim=-1)
        win_mat = probs[..., 0] + 0.5 * probs[..., 2]
        return win_mat, v_logits


class DeltaJepaWorldModel(nn.Module):
    """Delta-JEPA 1-ply world model predicting exact turn latent difference `delta_z = z_{t+1} - z_t`
    and turn value-logit swing `delta_v = V(s_{t+1}) - V(s_t)` conditioned on active matchup + action(s).

    Works in BOTH:
      - 1-player strictly-public mode (`use_opp_act=False`): cond = `[active_ctx, u_mine]`
      - 2-player joint-action mode (`use_opp_act=True`)    : cond = `[active_ctx, u_mine, u_opp]`

    Why this fixes standard JEPA's identity shortcut:
      1. Predicts `delta_hat` directly (no identity skip in cosine/L1 loss -> predicting 0 gives cos=0, loss=1.0).
      2. Conditions directly on `[our_active, opp_active]` tokens (`active_ctx`) so the delta MLP sees the clash.
      3. Predicts a residual value-logit swing `dv_logits = dv_head(cat([delta_hat, u_mine, ...]))` added onto
         root `v0_logits.detach()`, so static team-strength bias cancels out identically across sibling moves!
    """

    def __init__(
        self,
        d_latent: int,
        d_act: int | None = None,
        *,
        d_ctx: int = 0,
        use_opp_act: bool = True,
        proj_dim: int = 128,
        hidden_mult: float = 2.0,
        rms_eps: float = 1e-6,
    ):
        super().__init__()
        self.d_latent = int(d_latent)
        self.d_act = int(d_latent if d_act is None else d_act)
        self.d_ctx = int(d_ctx)
        self.use_opp_act = bool(use_opp_act)
        self.proj_dim = int(proj_dim)

        d_cond = self.d_ctx + self.d_act * (2 if self.use_opp_act else 1)
        self.transition = _SwiGLUResidualTransition(
            self.d_latent, d_cond, hidden_mult=hidden_mult, rms_eps=rms_eps, init_std=0.02,
        )
        # Residual value-logit swing head on predicted turn delta + latent context (zero-init -> exact v0 at init!)
        d_dv_in = 2 * self.d_latent + self.d_act * (2 if self.use_opp_act else 1)
        d_dv_h = max(64, self.d_latent)
        self.dv_norm = RMSNorm(d_dv_in, eps=rms_eps)
        self.dv_fc1 = nn.Linear(d_dv_in, d_dv_h)
        self.dv_fc2 = nn.Linear(d_dv_h, 3)
        nn.init.zeros_(self.dv_fc2.weight)
        nn.init.zeros_(self.dv_fc2.bias)

        # Delta-space projector + predictor (matches delta_hat against sg(z_{t+1} - z_t))
        self.projector = nn.Sequential(
            nn.Linear(self.d_latent, self.proj_dim, bias=False),
            nn.LayerNorm(self.proj_dim),
            nn.SiLU(),
            nn.Linear(self.proj_dim, self.proj_dim, bias=False),
        )
        d_pred = max(32, self.proj_dim // 2)
        self.predictor = nn.Sequential(
            nn.Linear(self.proj_dim, d_pred, bias=False),
            nn.LayerNorm(d_pred),
            nn.SiLU(),
            nn.Linear(d_pred, self.proj_dim, bias=False),
        )

    def predict(
        self,
        z0: torch.Tensor,
        v0_logits: torch.Tensor,
        u_mine: torch.Tensor,
        *,
        active_ctx: torch.Tensor | None = None,
        u_opp: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Predict `(delta_z_hat, v_next_logits, dv_logits)` for paired inputs."""
        parts = []
        if self.d_ctx > 0:
            if active_ctx is None:
                active_ctx = z0.new_zeros(*z0.shape[:-1], self.d_ctx)
            parts.append(active_ctx)
        parts.append(u_mine)
        if self.use_opp_act:
            if u_opp is None:
                u_opp = u_mine.new_zeros(u_mine.shape)
            parts.append(u_opp)
        cond = torch.cat(parts, dim=-1)
        delta_hat = self.transition.predict_delta(z0, cond)

        dv_parts = [delta_hat.float(), z0.float(), u_mine.float()]
        if self.use_opp_act:
            dv_parts.append(u_opp.float())
        dv_in = self.dv_norm(torch.cat(dv_parts, dim=-1))
        dv_logits = self.dv_fc2(F.silu(self.dv_fc1(dv_in)))
        v_next_logits = v0_logits.detach().float() + dv_logits
        return delta_hat, v_next_logits, dv_logits

    def predict_all_1p(
        self,
        z0: torch.Tensor,
        v0_logits: torch.Tensor,
        u_mine_all: torch.Tensor,
        *,
        active_ctx: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Strictly-public 1-ply lookahead over all 9 actions -> `(win_scores [B, 9], v_logits [B, 9, 3])`."""
        B, A, _ = u_mine_all.shape
        z_e = z0.unsqueeze(1).expand(B, A, -1)
        v_e = v0_logits.unsqueeze(1).expand(B, A, -1)
        ctx_e = active_ctx.unsqueeze(1).expand(B, A, -1) if active_ctx is not None else None
        _, v_logits, _ = self.predict(z_e, v_e, u_mine_all, active_ctx=ctx_e)
        pr = torch.softmax(v_logits, dim=-1)
        return pr[..., 0] + 0.5 * pr[..., 2], v_logits

    def predict_payoff_matrix(
        self,
        z0: torch.Tensor,
        v0_logits: torch.Tensor,
        u_mine_all: torch.Tensor,
        u_opp_all: torch.Tensor,
        *,
        active_ctx: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluate the full AxO joint-action payoff matrix in one batched GPU pass."""
        B, A, _ = u_mine_all.shape
        O = u_opp_all.shape[1]
        z_e = z0[:, None, None, :].expand(B, A, O, -1)
        v_e = v0_logits[:, None, None, :].expand(B, A, O, -1)
        um_e = u_mine_all[:, :, None, :].expand(B, A, O, -1)
        uo_e = u_opp_all[:, None, :, :].expand(B, A, O, -1)
        ctx_e = active_ctx[:, None, None, :].expand(B, A, O, -1) if active_ctx is not None else None
        _, v_logits, _ = self.predict(z_e, v_e, um_e, active_ctx=ctx_e, u_opp=uo_e)
        pr = torch.softmax(v_logits, dim=-1)
        return pr[..., 0] + 0.5 * pr[..., 2], v_logits


@torch.no_grad()
def encode_root_latents(
    model: nn.Module,
    ids: torch.Tensor,
    floats: torch.Tensor,
    legal_u8: torch.Tensor,
    *,
    amp: bool = False,
    return_ctx: bool = False,
):
    """Extract `(cls [B, d], act_tokens [B, 9, d_act], policy_logits [B, 9], value_logits [B, 3])`
    (plus `active_ctx [B, 2*d]` if `return_ctx=True`) in one forward pass."""
    with torch.autocast(ids.device.type, dtype=torch.bfloat16, enabled=amp):
        fl = floats.bfloat16() if amp else floats.float()
        out = model(ids, fl, legal_u8, return_aux=True, hard_mask=False)
    logits, val_logits, _, aux = out
    cls = aux["cls"].float()
    act_tokens = aux["act_tokens"].float()
    if return_ctx:
        ctx = aux.get("active_ctx")
        if ctx is None:
            ctx = torch.zeros((cls.shape[0], 2 * cls.shape[-1]), dtype=torch.float32, device=cls.device)
        else:
            ctx = ctx.float()
        return cls, act_tokens, logits.float(), val_logits.float(), ctx
    return cls, act_tokens, logits.float(), val_logits.float()


def solve_regularized_nash_1ply(
    win_mat: torch.Tensor,
    pi1_prior: torch.Tensor,
    pi2_prior: torch.Tensor,
    legal1: torch.Tensor,
    legal2: torch.Tensor,
    *,
    beta1: float = 0.04,
    beta2: float = 0.04,
    n_iters: int = 24,
    step_size: float = 2.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched GPU Mirror-Descent / ExMMD solver for regularized 1-ply 2-player zero-sum game.

    Solves:
      max_{p1} min_{p2}  p1^T M p2  - beta1 * KL(p1 || pi1_prior) + beta2 * KL(p2 || pi2_prior)
    where `win_mat` M is `[B, A, O]` in `[0, 1]`.

    Returns `(p1 [B, A], p2 [B, O])` probability distributions over legal actions.
    """
    l1 = legal1.bool()
    l2 = legal2.bool()
    lp1_ref = torch.log(pi1_prior.float().clamp_min(1e-8)).masked_fill(~l1, -1e4)
    lp2_ref = torch.log(pi2_prior.float().clamp_min(1e-8)).masked_fill(~l2, -1e4)
    p1 = torch.softmax(lp1_ref, dim=-1)
    p2 = torch.softmax(lp2_ref, dim=-1)

    M = win_mat.float()
    b1 = max(float(beta1), 1e-4)
    b2 = max(float(beta2), 1e-4)
    eta = float(step_size)

    # Extragradient mirror descent (provably converges to the unique KL-regularized QRE!)
    for _ in range(max(1, int(n_iters))):
        # Midpoint step
        g1 = torch.bmm(M, p2.unsqueeze(-1)).squeeze(-1)                # [B, A]
        g2 = torch.bmm(p1.unsqueeze(1), M).squeeze(1)                  # [B, O]
        lp1 = torch.log(p1.clamp_min(1e-8))
        lp2 = torch.log(p2.clamp_min(1e-8))
        l1_mid = (lp1 + eta * (g1 - b1 * (lp1 - lp1_ref))).masked_fill(~l1, -1e4)
        l2_mid = (lp2 + eta * (-g2 - b2 * (lp2 - lp2_ref))).masked_fill(~l2, -1e4)
        p1_mid = torch.softmax(l1_mid, dim=-1)
        p2_mid = torch.softmax(l2_mid, dim=-1)

        # Full step using midpoint gradients
        g1_m = torch.bmm(M, p2_mid.unsqueeze(-1)).squeeze(-1)
        g2_m = torch.bmm(p1_mid.unsqueeze(1), M).squeeze(1)
        l1_nxt = (lp1 + eta * (g1_m - b1 * (torch.log(p1_mid.clamp_min(1e-8)) - lp1_ref))).masked_fill(~l1, -1e4)
        l2_nxt = (lp2 + eta * (-g2_m - b2 * (torch.log(p2_mid.clamp_min(1e-8)) - lp2_ref))).masked_fill(~l2, -1e4)
        p1 = torch.softmax(l1_nxt, dim=-1)
        p2 = torch.softmax(l2_nxt, dim=-1)

    p1 = torch.where(l1, p1, torch.zeros_like(p1))
    p2 = torch.where(l2, p2, torch.zeros_like(p2))
    p1 = p1 / p1.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    p2 = p2 / p2.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    return p1, p2


# --------------------------------------------------------------------------- #
# Option 2: Stochastic Afterstate + Latent-Variable JEPA (Stochastic MuZero +
#           LeCun Latent-Variable JEPA + Contrastive Action-InfoNCE)
# --------------------------------------------------------------------------- #

class StochasticActionJepaHead(nn.Module):
    """Stochastic Afterstate + Discrete Chance-Variable JEPA head for online PPO (`OakNano`/`OakPerceiver`).

    Decomposes a stochastic 2-player turn into:
      1. Public afterstate `z_after = afterstate(z_t, u_mine)` (100% public at test time).
      2. Discrete chance latent `c_t in {0..K_c-1}` absorbing opponent response + Gen 1 RNG:
         - Training posterior `q(c_t | z_after, delta_true, u_opp)` sees realized outcome & opp action.
         - Public prior `p(c_t | z_after)` predicts the outcome distribution at test time.
      3. Chance-conditioned delta transition `z_{t+1}, delta_hat = chance_dyn(z_after, code_emb[c_t])`.
      4. Exact probability-marginalized 1-ply expected value `sum_k p(c_k | z_after) * softmax(V(z_{t+1}(c_k)))`.
    """

    def __init__(
        self,
        d_latent: int,
        d_act: int | None = None,
        *,
        proj_dim: int = 128,
        n_codes: int = 8,
        d_code: int = 32,
        hidden_mult: float = 2.0,
        rms_eps: float = 1e-6,
        val_refine: bool = False,
    ):
        super().__init__()
        self.d_latent = int(d_latent)
        self.d_act = int(d_latent if d_act is None else d_act)
        self.proj_dim = int(proj_dim)
        self.n_codes = int(n_codes)
        self.d_code = int(d_code)
        self.val_refine = bool(val_refine)
        self.is_stochastic = True

        self.afterstate = _SwiGLUResidualTransition(
            self.d_latent, self.d_act, hidden_mult=hidden_mult, rms_eps=rms_eps, init_std=0.02,
        )
        self.chance_prior = nn.Sequential(
            RMSNorm(self.d_latent, eps=rms_eps),
            nn.Linear(self.d_latent, self.d_latent),
            nn.SiLU(),
            nn.Linear(self.d_latent, self.n_codes),
        )
        post_in = 2 * self.d_latent + self.d_act
        self.chance_post = nn.Sequential(
            RMSNorm(post_in, eps=rms_eps),
            nn.Linear(post_in, self.d_latent),
            nn.SiLU(),
            nn.Linear(self.d_latent, self.n_codes),
        )
        self.code_emb = nn.Parameter(torch.randn(self.n_codes, self.d_code) * 0.1)
        self.chance_dyn = _SwiGLUResidualTransition(
            self.d_latent, self.d_code, hidden_mult=min(hidden_mult, 1.5), rms_eps=rms_eps, init_std=0.02,
        )

        # Delta-space InfoNCE projector + asymmetric predictor
        self.projector = nn.Sequential(
            nn.Linear(self.d_latent, self.proj_dim, bias=False),
            nn.LayerNorm(self.proj_dim),
            nn.SiLU(),
            nn.Linear(self.proj_dim, self.proj_dim, bias=False),
        )
        d_pred = max(32, self.proj_dim // 2)
        self.predictor = nn.Sequential(
            nn.Linear(self.proj_dim, d_pred, bias=False),
            nn.LayerNorm(d_pred),
            nn.SiLU(),
            nn.Linear(d_pred, self.proj_dim, bias=False),
        )

        if self.val_refine:
            self.val_refine_gate = nn.Parameter(torch.zeros(()))
        else:
            self.register_parameter("val_refine_gate", None)

    def _cast_in(self, x: torch.Tensor, dt: torch.dtype) -> torch.Tensor:
        return x.to(dt) if not torch.is_autocast_enabled() else x

    def predict_afterstate(self, z: torch.Tensor, u_act: torch.Tensor) -> torch.Tensor:
        return self.afterstate(z, u_act)

    def prior_logits(self, z_after: torch.Tensor) -> torch.Tensor:
        dt = self.chance_prior[1].weight.dtype
        return self.chance_prior(self._cast_in(z_after, dt)).float()

    def posterior_logits(
        self,
        z_after: torch.Tensor,
        delta_true: torch.Tensor,
        u_opp: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if u_opp is None:
            u_opp = z_after.new_zeros(*z_after.shape[:-1], self.d_act)
        dt = self.chance_post[1].weight.dtype
        inp = torch.cat([z_after, delta_true, u_opp], dim=-1)
        return self.chance_post(self._cast_in(inp, dt)).float()

    def predict_chance_step(
        self,
        z_after: torch.Tensor,
        c_weights: torch.Tensor,
        *,
        return_delta: bool = False,
    ):
        ce = self.code_emb.to(c_weights.dtype)
        c_vec = torch.matmul(c_weights, ce)
        return self.chance_dyn(z_after, c_vec, return_delta=return_delta)

    def project(self, z: torch.Tensor) -> torch.Tensor:
        dt = self.projector[0].weight.dtype
        return self.projector(self._cast_in(z, dt))

    def predict_proj(self, z: torch.Tensor) -> torch.Tensor:
        return self.predictor(self.project(z))

    def expected_value_from_afterstate(self, z_after: torch.Tensor, value_head: nn.Module) -> torch.Tensor:
        """Exact chance-marginalized W/L/D log-probs `[..., 3]` over all `K_c` discrete chance codes."""
        p_c = torch.softmax(self.prior_logits(z_after), dim=-1)                    # [..., K_c]
        z_e = z_after.unsqueeze(-2).expand(*z_after.shape[:-1], self.n_codes, self.d_latent)
        c_shape = (1,) * (z_after.ndim - 1) + (self.n_codes, self.d_code)
        c_e = self.code_emb.view(*c_shape).expand(*z_after.shape[:-1], self.n_codes, self.d_code)
        z_next_k = self.chance_dyn(z_e, c_e)                                       # [..., K_c, d]
        v_k = value_head(z_next_k).float()                                         # [..., K_c, 3]
        pr_k = torch.softmax(v_k, dim=-1)
        pr_exp = (p_c.unsqueeze(-1) * pr_k).sum(dim=-2).clamp_min(1e-6)            # [..., 3]
        return torch.log(pr_exp)

    def predict_expected_value_all(
        self,
        z: torch.Tensor,
        act_tokens: torch.Tensor,
        value_head: nn.Module,
    ) -> torch.Tensor:
        """Batched 1-ply chance-marginalized W/L/D log-probs `[B, A, 3]` for all 9 actions."""
        z_exp = z.unsqueeze(1).expand(-1, act_tokens.shape[1], -1)
        z_after_all = self.afterstate(z_exp, act_tokens)                           # [B, A, d]
        return self.expected_value_from_afterstate(z_after_all, value_head)

    def refine_value(
        self,
        z: torch.Tensor,
        act_tokens: torch.Tensor,
        policy_logits: torch.Tensor,
        legal_u8: torch.Tensor,
        value_head: nn.Module,
        v_direct: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Zero-init gated 1-ply chance-marginalized Bellman value refinement."""
        v_all = self.predict_expected_value_all(z, act_tokens, value_head)         # [B, 9, 3] log-probs
        if not self.val_refine or self.val_refine_gate is None:
            return v_direct, v_all
        legal = legal_u8 > 0
        lg = policy_logits.detach().float().masked_fill(~legal, -1e4)
        pi = torch.softmax(lg, dim=-1)
        pi = torch.where(legal, pi, torch.zeros_like(pi))
        pi = pi / pi.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        pr_1ply = (pi.unsqueeze(-1) * torch.exp(v_all)).sum(dim=1).clamp_min(1e-6) # [B, 3]
        v_1ply = torch.log(pr_1ply)
        alpha = torch.tanh(self.val_refine_gate).float()
        v_refined = v_direct + alpha * (v_1ply - F.log_softmax(v_direct, dim=-1))
        return v_refined, v_all


def compute_stochastic_jepa_loss(
    jepa_head: StochasticActionJepaHead,
    value_head: nn.Module,
    cls_t: torch.Tensor,
    act_tok_t: torch.Tensor,
    ema_proj_targets: torch.Tensor,
    ema_delta_raw: torch.Tensor,
    ema_act_future: torch.Tensor | None,
    ema_opp_act: torch.Tensor | None,
    tgt_v_future: torch.Tensor,
    valid_future: torch.Tensor,
    *,
    trunk_scale: float = 0.15,
    val_equiv_w: float = 0.50,
    kl_c_w: float = 0.15,
    code_ent_w: float = 0.10,
    delta_l1_w: float = 0.25,
    nce_temp: float = 0.10,
    nce_max_rows: int = 512,
    gumbel_tau: float = 1.0,
    step_decay: float = 0.50,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute K-step Stochastic Afterstate + Chance-Code + Action-InfoNCE JEPA loss."""
    K = int(ema_proj_targets.shape[1])
    z = grad_scale(cls_t.float(), trunk_scale)
    u0 = grad_scale(act_tok_t.float(), trunk_scale)

    dyn_sum = cls_t.new_zeros((), dtype=torch.float32)
    veq_sum = cls_t.new_zeros((), dtype=torch.float32)
    klc_sum = cls_t.new_zeros((), dtype=torch.float32)
    ent_sum = cls_t.new_zeros((), dtype=torch.float32)
    acc_sum = cls_t.new_zeros((), dtype=torch.float32)
    ppl_sum = cls_t.new_zeros((), dtype=torch.float32)
    w_sum = cls_t.new_zeros((), dtype=torch.float32)
    log_kc = math.log(max(2, jepa_head.n_codes))

    for k in range(K):
        u_k = u0 if k == 0 else ema_act_future[:, k - 1].to(z.dtype)
        u_opp_k = ema_opp_act[:, k].to(z.dtype) if ema_opp_act is not None else None
        d_true_k = ema_delta_raw[:, k].to(z.dtype)

        z_after = jepa_head.predict_afterstate(z, u_k)
        prior_lg = jepa_head.prior_logits(z_after)
        post_lg = jepa_head.posterior_logits(z_after, d_true_k, u_opp_k)

        # Straight-through Gumbel-Softmax discrete chance code
        c_post = F.gumbel_softmax(post_lg, tau=gumbel_tau, hard=True, dim=-1)
        z, delta_hat = jepa_head.predict_chance_step(z_after, c_post, return_delta=True)

        m_k = valid_future[:, k].float()
        m_den = m_k.sum().clamp_min(1.0)
        has_k = (m_k.sum() > 0.5).float()
        wk = (step_decay ** k) * has_k

        # 1. Static-shape Contrastive InfoNCE on turn delta (zero graph breaks / syncs under torch.compile!)
        B_cur = int(delta_hat.shape[0])
        stride = max(1, B_cur // max(1, int(nce_max_rows)))
        d_sub = delta_hat[::stride][:nce_max_rows]
        t_sub = ema_proj_targets[::stride, k][:nce_max_rows]
        m_sub = m_k[::stride][:nce_max_rows]
        M = int(d_sub.shape[0])
        q_n = F.normalize(jepa_head.predict_proj(d_sub).float(), dim=-1, eps=1e-6)
        k_n = F.normalize(t_sub.float(), dim=-1, eps=1e-6)
        sim = torch.matmul(q_n, k_n.T) / max(float(nce_temp), 1e-3)
        eye = torch.eye(M, dtype=torch.bool, device=z.device)
        sim = sim.masked_fill((m_sub <= 0.5).unsqueeze(0) & (~eye), -1e4)
        lbl = torch.arange(M, device=z.device)
        m_sub_den = m_sub.sum().clamp_min(1.0)
        nce_rows = F.cross_entropy(sim, lbl, reduction="none") / math.log(max(2, M))
        nce_k = (nce_rows * m_sub).sum() / m_sub_den
        acc_k = ((sim.argmax(dim=-1) == lbl).float() * m_sub).sum() / m_sub_den

        l1_rows = F.smooth_l1_loss(delta_hat.float(), d_true_k.float(), reduction="none").mean(dim=-1)
        dyn_k = nce_k + delta_l1_w * ((l1_rows * m_k).sum() / m_den)

        # 2. DreamerV3 balanced KL(q || p) + batch-marginal codebook entropy floor (zero collapse)
        q_lp = F.log_softmax(post_lg, dim=-1)
        q_p = q_lp.exp()
        p_lp = F.log_softmax(prior_lg, dim=-1)
        kl_dyn = (q_p.detach() * (q_lp.detach() - p_lp)).sum(dim=-1)
        kl_rep = (q_p * (q_lp - p_lp.detach())).sum(dim=-1)
        klc_k = ((0.8 * kl_dyn + 0.2 * kl_rep) * m_k).sum() / m_den

        q_marg = (q_p * m_k[:, None]).sum(dim=0) / m_den
        h_marg = -(q_marg * torch.log(q_marg.clamp_min(1e-8))).sum()
        ppl_k = torch.exp(h_marg) * has_k
        ent_k = (log_kc - h_marg).clamp_min(0.0) * has_k

        # 3. Value equivalence: realized chance branch + prior-marginalized 1-ply expectation
        v_post = value_head(z).float()
        ce_post = -(tgt_v_future[:, k].float() * F.log_softmax(v_post, dim=-1)).sum(dim=-1)
        v_exp_lp = jepa_head.expected_value_from_afterstate(z_after, value_head)
        ce_exp = -(tgt_v_future[:, k].float() * v_exp_lp).sum(dim=-1)
        veq_k = (0.5 * (ce_post + ce_exp) * m_k).sum() / m_den

        dyn_sum = dyn_sum + wk * dyn_k
        veq_sum = veq_sum + wk * veq_k
        klc_sum = klc_sum + wk * klc_k
        ent_sum = ent_sum + wk * ent_k
        acc_sum = acc_sum + wk * acc_k
        ppl_sum = ppl_sum + wk * ppl_k
        w_sum = w_sum + wk

    norm_w = w_sum.clamp_min(1.0)
    dyn_loss = dyn_sum / norm_w
    veq_loss = veq_sum / norm_w
    klc_loss = klc_sum / norm_w
    ent_loss = ent_sum / norm_w
    acc_avg = acc_sum / norm_w
    ppl_avg = ppl_sum / norm_w

    total = dyn_loss + val_equiv_w * veq_loss + kl_c_w * klc_loss + code_ent_w * ent_loss
    metrics = {
        "jepa_dyn": dyn_loss.detach(),
        "jepa_veq": veq_loss.detach(),
        "jepa_cos": acc_avg.detach(),
        "jepa_ppl": ppl_avg.detach(),
        "jepa_klc": klc_loss.detach(),
    }
    return total, metrics


class StochasticAfterstateJepaWorldModel(nn.Module):
    """Offline 1-ply Stochastic Afterstate + Chance-Code World Model for counterfactual search & ablations.

    Supports both:
      - 1p public mode (`use_opp_act=False`): public afterstate sees `[z0, active_ctx, u_mine]`, while
        training posterior sees `[z_after, delta_true, u_opp]` to cleanly separate opp responses + RNG!
      - 2p joint mode (`use_opp_act=True`): afterstate sees `[z0, active_ctx, u_mine, u_opp]`, while
        chance codes absorb pure Gen 1 RNG (crits, misses, freezes, damage rolls).
    """

    def __init__(
        self,
        d_latent: int,
        d_act: int | None = None,
        *,
        d_ctx: int = 0,
        use_opp_act: bool = True,
        priv_opp_in_post: bool = True,
        n_codes: int = 16,
        d_code: int = 32,
        proj_dim: int = 128,
        hidden_mult: float = 2.0,
        rms_eps: float = 1e-6,
    ):
        super().__init__()
        self.d_latent = int(d_latent)
        self.d_act = int(d_latent if d_act is None else d_act)
        self.d_ctx = int(d_ctx)
        self.use_opp_act = bool(use_opp_act)
        self.priv_opp_in_post = bool(priv_opp_in_post)
        self.n_codes = int(n_codes)
        self.d_code = int(d_code)
        self.proj_dim = int(proj_dim)

        d_cond = self.d_ctx + self.d_act * (2 if self.use_opp_act else 1)
        self.afterstate = _SwiGLUResidualTransition(
            self.d_latent, d_cond, hidden_mult=hidden_mult, rms_eps=rms_eps, init_std=0.02,
        )
        self.chance_prior = nn.Sequential(
            RMSNorm(self.d_latent, eps=rms_eps),
            nn.Linear(self.d_latent, self.d_latent),
            nn.SiLU(),
            nn.Linear(self.d_latent, self.n_codes),
        )
        post_in = 2 * self.d_latent + (self.d_act if self.priv_opp_in_post else 0)
        self.chance_post = nn.Sequential(
            RMSNorm(post_in, eps=rms_eps),
            nn.Linear(post_in, self.d_latent),
            nn.SiLU(),
            nn.Linear(self.d_latent, self.n_codes),
        )
        self.code_emb = nn.Parameter(torch.randn(self.n_codes, self.d_code) * 0.1)
        self.chance_dyn = _SwiGLUResidualTransition(
            self.d_latent, self.d_code, hidden_mult=min(hidden_mult, 1.5), rms_eps=rms_eps, init_std=0.02,
        )

        # Zero-init residual value-logit swing per chance outcome (exact v0 at init!)
        d_dv_in = 2 * self.d_latent + self.d_act * (2 if self.use_opp_act else 1)
        d_dv_h = max(64, self.d_latent)
        self.dv_norm = RMSNorm(d_dv_in, eps=rms_eps)
        self.dv_fc1 = nn.Linear(d_dv_in, d_dv_h)
        self.dv_fc2 = nn.Linear(d_dv_h, 3)
        nn.init.zeros_(self.dv_fc2.weight)
        nn.init.zeros_(self.dv_fc2.bias)

        # Delta-space InfoNCE projector + asymmetric predictor
        self.projector = nn.Sequential(
            nn.Linear(self.d_latent, self.proj_dim, bias=False),
            nn.LayerNorm(self.proj_dim),
            nn.SiLU(),
            nn.Linear(self.proj_dim, self.proj_dim, bias=False),
        )
        d_pred = max(32, self.proj_dim // 2)
        self.predictor = nn.Sequential(
            nn.Linear(self.proj_dim, d_pred, bias=False),
            nn.LayerNorm(d_pred),
            nn.SiLU(),
            nn.Linear(d_pred, self.proj_dim, bias=False),
        )

    def _build_cond(
        self,
        z0: torch.Tensor,
        u_mine: torch.Tensor,
        active_ctx: torch.Tensor | None = None,
        u_opp: torch.Tensor | None = None,
    ) -> torch.Tensor:
        parts = []
        if self.d_ctx > 0:
            if active_ctx is None:
                active_ctx = z0.new_zeros(*z0.shape[:-1], self.d_ctx)
            parts.append(active_ctx)
        parts.append(u_mine)
        if self.use_opp_act:
            if u_opp is None:
                u_opp = u_mine.new_zeros(u_mine.shape)
            parts.append(u_opp)
        return torch.cat(parts, dim=-1)

    def _dv_from_delta(
        self,
        delta_hat: torch.Tensor,
        z_after: torch.Tensor,
        u_mine: torch.Tensor,
        u_opp: torch.Tensor | None = None,
    ) -> torch.Tensor:
        parts = [delta_hat.float(), z_after.float(), u_mine.float()]
        if self.use_opp_act:
            if u_opp is None:
                u_opp = u_mine.new_zeros(u_mine.shape)
            parts.append(u_opp.float())
        return self.dv_fc2(F.silu(self.dv_fc1(self.dv_norm(torch.cat(parts, dim=-1)))))

    def forward_train(
        self,
        z0: torch.Tensor,
        v0_logits: torch.Tensor,
        u_mine: torch.Tensor,
        delta_true: torch.Tensor,
        *,
        active_ctx: torch.Tensor | None = None,
        u_opp: torch.Tensor | None = None,
        gumbel_tau: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        """Training pass: returns posterior chance transition + exact prior-marginalized expected value."""
        cond = self._build_cond(z0, u_mine, active_ctx=active_ctx, u_opp=u_opp)
        z_after = self.afterstate(z0, cond)
        prior_lg = self.chance_prior(z_after).float()

        p_parts = [z_after, delta_true]
        if self.priv_opp_in_post:
            p_parts.append(u_opp if u_opp is not None else u_mine.new_zeros(u_mine.shape))
        post_lg = self.chance_post(torch.cat(p_parts, dim=-1)).float()
        c_post = F.gumbel_softmax(post_lg, tau=gumbel_tau, hard=True, dim=-1)
        c_vec = torch.matmul(c_post, self.code_emb.to(c_post.dtype))
        delta_hat = self.chance_dyn.predict_delta(z_after, c_vec)

        dv_post = self._dv_from_delta(delta_hat, z_after, u_mine, u_opp=u_opp if self.use_opp_act else None)
        v_post_logits = v0_logits.detach().float() + dv_post
        pr_post = torch.softmax(v_post_logits, dim=-1)
        win_post = pr_post[..., 0] + 0.5 * pr_post[..., 2]

        win_exp, v_exp_lp = self._marginalize_prior(
            z_after, prior_lg, v0_logits, u_mine, u_opp=u_opp if self.use_opp_act else None,
        )
        return {
            "z_after": z_after,
            "delta_hat": delta_hat,
            "prior_logits": prior_lg,
            "post_logits": post_lg,
            "win_post": win_post,
            "win_exp": win_exp,
            "v_exp_lp": v_exp_lp,
        }

    def _marginalize_prior(
        self,
        z_after: torch.Tensor,
        prior_lg: torch.Tensor,
        v0_logits: torch.Tensor,
        u_mine: torch.Tensor,
        *,
        u_opp: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact expectation over all `K_c` chance outcomes weighted by public prior `p(c | z_after)`."""
        p_c = torch.softmax(prior_lg.float(), dim=-1)                              # [..., K_c]
        lead = z_after.shape[:-1]
        z_e = z_after.unsqueeze(-2).expand(*lead, self.n_codes, self.d_latent)
        c_e = self.code_emb.view(*((1,) * len(lead)), self.n_codes, self.d_code).expand(*lead, self.n_codes, self.d_code)
        delta_k = self.chance_dyn.predict_delta(z_e, c_e)                          # [..., K_c, d]
        um_e = u_mine.unsqueeze(-2).expand(*lead, self.n_codes, self.d_act)
        uo_e = u_opp.unsqueeze(-2).expand(*lead, self.n_codes, self.d_act) if (self.use_opp_act and u_opp is not None) else None
        dv_k = self._dv_from_delta(delta_k, z_e, um_e, u_opp=uo_e)                 # [..., K_c, 3]
        v_k = v0_logits.detach().float().unsqueeze(-2) + dv_k
        pr_k = torch.softmax(v_k, dim=-1)
        pr_exp = (p_c.unsqueeze(-1) * pr_k).sum(dim=-2).clamp_min(1e-6)            # [..., 3]
        win_exp = pr_exp[..., 0] + 0.5 * pr_exp[..., 2]
        return win_exp, torch.log(pr_exp)

    def predict_expected(
        self,
        z0: torch.Tensor,
        v0_logits: torch.Tensor,
        u_mine: torch.Tensor,
        *,
        active_ctx: torch.Tensor | None = None,
        u_opp: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Public inference: returns `(win_exp [...], v_exp_lp [..., 3])` marginalized over all `K_c` codes."""
        cond = self._build_cond(z0, u_mine, active_ctx=active_ctx, u_opp=u_opp)
        z_after = self.afterstate(z0, cond)
        prior_lg = self.chance_prior(z_after).float()
        return self._marginalize_prior(
            z_after, prior_lg, v0_logits, u_mine, u_opp=u_opp if self.use_opp_act else None,
        )

    def predict_all_1p(
        self,
        z0: torch.Tensor,
        v0_logits: torch.Tensor,
        u_mine_all: torch.Tensor,
        *,
        active_ctx: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Strictly-public 1-ply chance-marginalized lookahead over all 9 actions -> `(win [B, 9], v_lp [B, 9, 3])`."""
        B, A, _ = u_mine_all.shape
        z_e = z0.unsqueeze(1).expand(B, A, -1)
        v_e = v0_logits.unsqueeze(1).expand(B, A, -1)
        ctx_e = active_ctx.unsqueeze(1).expand(B, A, -1) if active_ctx is not None else None
        return self.predict_expected(z_e, v_e, u_mine_all, active_ctx=ctx_e)
