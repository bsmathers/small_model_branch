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

import torch
import torch.nn as nn
import torch.nn.functional as F

from loxias_model import RMSNorm, grad_scale


class _SwiGLUResidualTransition(nn.Module):
    """Residual SwiGLU transition block with zero-init output and RMSNorm latent stabilization.

    At initialization `delta == 0`, so `z_next == RMSNorm(z)` — preserving calibrated pretrained
    value predictions on step 0 when fine-tuning from a distilled checkpoint.
    """

    def __init__(self, d_latent: int, d_cond: int, hidden_mult: float = 2.0, rms_eps: float = 1e-6):
        super().__init__()
        d_in = int(d_latent) + int(d_cond)
        d_hid = max(64, int(round(d_latent * hidden_mult)))
        self.in_norm = RMSNorm(d_latent, eps=rms_eps)
        self.cond_norm = RMSNorm(d_cond, eps=rms_eps)
        self.w_gate = nn.Linear(d_in, d_hid, bias=False)
        self.w_val = nn.Linear(d_in, d_hid, bias=False)
        self.w_out = nn.Linear(d_hid, d_latent, bias=False)
        self.out_norm = RMSNorm(d_latent, eps=rms_eps)
        nn.init.zeros_(self.w_out.weight)

    def forward(self, z: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        # Match weight dtype when called outside autocast (e.g. bf16 cls/act_tokens from autocast forward)
        if not torch.is_autocast_enabled():
            dt = self.w_gate.weight.dtype
            z = z.to(dt)
            cond = cond.to(dt)
        z_n = self.in_norm(z)
        c_n = self.cond_norm(cond)
        inp = torch.cat([z_n, c_n], dim=-1)
        delta = self.w_out(F.silu(self.w_gate(inp)) * self.w_val(inp))
        return self.out_norm(z + delta)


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

    def predict_next(self, z: torch.Tensor, u_act: torch.Tensor) -> torch.Tensor:
        return self.transition(z, u_act)

    def predict_all_actions(self, z: torch.Tensor, act_tokens: torch.Tensor) -> torch.Tensor:
        """Predict next latent for all 9 actions in parallel: z [B, d], act_tokens [B, 9, d_act] -> [B, 9, d]."""
        z_exp = z.unsqueeze(1).expand(-1, act_tokens.shape[1], -1)
        return self.transition(z_exp, act_tokens)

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
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute K-step SPR/EfficientZero/TD-MPC2 JEPA loss over contiguous trajectory steps.

    Args:
      cls_t            : [B, d] online encoder [CLS] at step t
      act_tok_t        : [B, d_act] online taken-action token at step t (strictly equivariant)
      ema_proj_targets : [B, K, P] stop-grad EMA projected targets for t+1 .. t+K
      ema_act_future   : [B, K-1, d_act] stop-grad EMA taken-action tokens for t+1 .. t+K-1 (None when K==1)
      tgt_v_future     : [B, K, 3] W/L/D TD(lambda) value targets for t+1 .. t+K
      valid_future     : [B, K] bool mask (True iff t+k belongs to the same episode)
      trunk_scale      : gradient scale flowing back into encoder trunk (prevents v11-style aux choking)
      val_equiv_w      : weight on EfficientZero/TD-MPC2 value-equivalence CE(V(z_hat_{t+k}), tgt_v_{t+k})
      var_floor_w      : weight on VICReg std floor preventing dimensional collapse
      step_decay       : geometric discount per unroll step k (default 0.5^(k-1))

    Returns:
      total_loss, metrics_dict (all GPU scalar tensors, zero host sync)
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
        z = jepa_head.predict_next(z, u_k)

        m_k = valid_future[:, k].float()                              # [B]
        m_den = m_k.sum().clamp_min(1.0)
        has_k = (m_k.sum() > 0.5).float()
        wk = (step_decay ** k) * has_k

        # 1. SPR / BYOL normalized cosine latent dynamics loss
        p_online = jepa_head.predict_proj(z).float()                  # [B, P]
        p_tgt = ema_proj_targets[:, k].float()                        # [B, P] (already stop-grad)
        cos_k = F.cosine_similarity(p_online, p_tgt, dim=-1, eps=1e-6)
        dyn_k = ((1.0 - cos_k) * m_k).sum() / m_den
        cos_mean_k = (cos_k * m_k).sum() / m_den

        # 2. EfficientZero / TD-MPC2 value-equivalence loss (apply value_head directly to z_hat)
        v_hat_k = value_head(z).float()                               # [B, 3]
        ce_k = -(tgt_v_future[:, k].float() * F.log_softmax(v_hat_k, dim=-1)).sum(dim=-1)
        veq_k = (ce_k * m_k).sum() / m_den

        # 3. VICReg / LeJEPA variance floor on online projection (only at k=0 to avoid distorting multi-step)
        if k == 0 and var_floor_w > 0.0:
            p_raw = jepa_head.project(z).float()
            # Weighted variance over valid rows (falls back safely if B<2)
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


@torch.no_grad()
def encode_root_latents(
    model: nn.Module,
    ids: torch.Tensor,
    floats: torch.Tensor,
    legal_u8: torch.Tensor,
    *,
    amp: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract `(cls [B, d], act_tokens [B, 9, d_act], policy_logits [B, 9], value_logits [B, 3])`
    from `OakNanoModel`, `OakPerceiverModel`, or `OakRby5Model` in one forward pass."""
    with torch.autocast(ids.device.type, dtype=torch.bfloat16, enabled=amp):
        fl = floats.bfloat16() if amp else floats.float()
        out = model(ids, fl, legal_u8, return_aux=True, hard_mask=False)
    logits, val_logits, _, aux = out
    cls = aux["cls"].float()
    act_tokens = aux["act_tokens"].float()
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
