"""Way 1: Exact Engine-Hooked Chance Martingales + Out-of-Sample Variance-Reduced Value Targets.

Mathematical guarantee (exact zero bias):
  1. Zig `env.zig` records exact zero-mean chance martingale residuals M_t in R^19 during each
     live `battle.update()` using the engine's exact rational RNG probabilities:
       [0..8]   own: hit, crit, damage, paralyzed (63/256), confused (1/2),
                     sec_low (<=26/256), sec_high (>26/256), sleep_wake (1/(7-k)), multi_hit
       [9..17]  opp: same 9 channels
       [18]     speed_tie (+0.5 if own won, -0.5 if opp won)
     By construction, E[M_t | F_t] = 0 for EVERY state and EVERY action.
  2. A compact weight network g_phi(ctx_t) -> R^19 maps strictly F_t-measurable pre-RNG context
     (observed state + chosen action + current value estimate, bounded via `w_max * tanh`) to
     per-channel value-impact weights. Because phi is frozen from PRIOR iterations (out-of-sample
     cross-fitting) and ctx_t is F_t-measurable:
       l_hat_t = <g_phi(ctx_t), M_t>   satisfies   E[l_hat_t | F_t] = 0  EXACTLY.
  3. Telescoping luck-adjusted returns (lambda=1 -> Z_tilde_t = Z - sum_{k>=t} l_hat_k, or
     general TD(lambda) G_tilde_t^(lambda)) have the EXACT same conditional expectation as the
     unadjusted return, with strictly lower variance whenever g_phi correlates with true RNG impact.
  4. Training the value head with UNCLIPPED Brier/MSE loss against G_tilde_t avoids the boundary
     bias that clipping to [0, 1] for cross-entropy would introduce.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

LUCK_M_DIM = 19
LUCK_M_NAMES = (
    "own_hit", "own_crit", "own_dmg", "own_par", "own_cfz", "own_sec_lo", "own_sec_hi", "own_slp_wake", "own_multi",
    "opp_hit", "opp_crit", "opp_dmg", "opp_par", "opp_cfz", "opp_sec_lo", "opp_sec_hi", "opp_slp_wake", "opp_multi",
    "speed_tie",
)
_P2_PERM = (9, 10, 11, 12, 13, 14, 15, 16, 17, 0, 1, 2, 3, 4, 5, 6, 7, 8, 18)

# Pre-RNG context dimension produced by `extract_luck_ctx`
LUCK_CTX_DIM = 29


def pov_step_luck(step_luck_g: torch.Tensor) -> torch.Tensor:
    """Convert [G, 19] P1-POV step martingales to [2*G, 19] per-row player POV (rows 2g=P1, 2g+1=P2)."""
    G = int(step_luck_g.shape[0])
    out = torch.empty((2 * G, LUCK_M_DIM), dtype=torch.float32, device=step_luck_g.device)
    p1 = step_luck_g.float()
    out[0::2] = p1
    p2 = p1[:, _P2_PERM].clone()
    p2[:, 18] = -p2[:, 18]
    out[1::2] = p2
    return out


@torch.no_grad()
def extract_luck_ctx(
    probs: torch.Tensor,
    floats: torch.Tensor,
    action: torch.Tensor,
    legal: torch.Tensor,
) -> torch.Tensor:
    """Build strictly F_t-measurable pre-RNG context [N, LUCK_CTX_DIM] (float32, zero model forward pass).

    Layout (29 floats):
      0     v_score       P(win) + 0.5 * P(draw) in [0, 1]
      1     v_var         4 * v_score * (1 - v_score)  (peaks at 1.0 when game is close, 0 when decided)
      2     p_draw        P(draw)
      3     own_alive     own alive count / 6
      4     opp_alive     estimated opp alive count / 6  (revealed alive + unrevealed)
      5     own_hp_sum    own total HP fraction / 6
      6     opp_hp_sum    opp total HP fraction / 6 (unrevealed counted at 1.0)
      7     own_act_hp    own active HP fraction
      8     opp_act_hp    opp active HP fraction
      9     own_act_slp   own active sleep elapsed (0 if awake)
      10    opp_act_slp   opp active sleep elapsed (0 if awake)
      11    own_faster    public speed comparison feature
      12    turn_norm     min(turn / 100, 2.0) / 2.0
      13    dm_own_max    max expected dmg fraction of own active vs opp active (clamped 0..2)
      14    dm_opp_max    max expected dmg fraction of opp active vs own active (clamped 0..2)
      15    act_is_move   1.0 if chosen action in 0..3 else 0.0
      16    act_is_switch 1.0 if chosen action in 4..8 else 0.0
      17    legal_frac    legal action count / 9
      18    opp_unseen    unrevealed opp mon fraction
      19..27 action_oh    9-dim one-hot of chosen action slot
      28    hp_diff       (own_hp_sum - opp_hp_sum) / 6
    """
    dev = probs.device
    fl = floats.float()
    pr = probs.float()
    N = int(pr.shape[0])

    v_score = (pr[:, 0] + 0.5 * pr[:, 2]).clamp(0.0, 1.0)
    v_var = 4.0 * v_score * (1.0 - v_score)
    p_draw = pr[:, 2].clamp(0.0, 1.0)

    # Own mons: floats[:, 0:60] -> [N, 6, 10], [:, :, 0] is HP fraction, slot 0 is active
    own_hp = fl[:, 0:60:10].clamp(0.0, 1.0)
    own_alive = (own_hp > 1e-4).float().sum(dim=-1) / 6.0
    own_hp_sum = own_hp.sum(dim=-1) / 6.0
    own_act_hp = own_hp[:, 0]

    # Opp mons: floats[:, 60:102] -> [N, 6, 7], [:, :, 0]=revealed, [:, :, 1]=HP, [:, :, 2]=active
    opp_blk = fl[:, 60:102].view(N, 6, 7)
    opp_rev = (opp_blk[:, :, 0] > 0.5).float()
    opp_hp_raw = opp_blk[:, :, 1].clamp(0.0, 1.0)
    opp_act = (opp_blk[:, :, 0] > 0.5) & (opp_blk[:, :, 2] > 0.5)
    opp_act_f = opp_act.float()
    opp_act_den = opp_act_f.sum(dim=-1).clamp_min(1.0)
    opp_act_hp = (opp_hp_raw * opp_act_f).sum(dim=-1) / opp_act_den

    n_unseen = (6.0 - opp_rev.sum(dim=-1)).clamp(0.0, 6.0)
    opp_unseen = n_unseen / 6.0
    opp_alive = (((opp_hp_raw > 1e-4).float() * opp_rev).sum(dim=-1) + n_unseen) / 6.0
    opp_hp_sum = ((opp_hp_raw * opp_rev).sum(dim=-1) + n_unseen) / 6.0

    # Extra features start at BOARD_FLOATS(175) + DAMAGE_W(288) = 463 (len 63)
    if fl.shape[1] >= 526:
        extra = fl[:, 463:526]
        own_act_slp = extra[:, 0].clamp(0.0, 1.0)
        opp_slp_all = extra[:, 12:48].view(N, 6, 6)[:, :, 4].clamp(0.0, 1.0)
        opp_act_slp = (opp_slp_all * opp_act_f).sum(dim=-1) / opp_act_den
        turn_norm = extra[:, 60].clamp(0.0, 2.0) * 0.5
        own_faster = extra[:, 61].clamp(-1.0, 1.0)
    else:
        own_act_slp = torch.zeros(N, dtype=torch.float32, device=dev)
        opp_act_slp = torch.zeros(N, dtype=torch.float32, device=dev)
        turn_norm = torch.zeros(N, dtype=torch.float32, device=dev)
        own_faster = torch.zeros(N, dtype=torch.float32, device=dev)

    # Damage matrix at floats[:, 175:463] -> [N, 6, 6, 8], own active (slot 0) vs opp active
    if fl.shape[1] >= 463:
        dm0 = fl[:, 175 : 175 + 48].view(N, 6, 8)  # own slot 0 vs all 6 opp slots
        dm_act = (dm0 * opp_act_f.unsqueeze(-1)).sum(dim=1) / opp_act_den.unsqueeze(-1)  # [N, 8]
        dm_own_max = dm_act[:, :4].amax(dim=-1).clamp(0.0, 2.0) * 0.5
        dm_opp_max = dm_act[:, 4:8].amax(dim=-1).clamp(0.0, 2.0) * 0.5
    else:
        dm_own_max = torch.zeros(N, dtype=torch.float32, device=dev)
        dm_opp_max = torch.zeros(N, dtype=torch.float32, device=dev)

    act_l = action.long().clamp(0, 8)
    act_oh = F.one_hot(act_l, num_classes=9).float()
    act_is_move = (act_l < 4).float()
    act_is_switch = (act_l >= 4).float()
    legal_frac = (legal > 0).float().sum(dim=-1) / 9.0
    hp_diff = own_hp_sum - opp_hp_sum

    return torch.cat(
        [
            torch.stack(
                [
                    v_score, v_var, p_draw,
                    own_alive, opp_alive, own_hp_sum, opp_hp_sum,
                    own_act_hp, opp_act_hp, own_act_slp, opp_act_slp,
                    own_faster, turn_norm, dm_own_max, dm_opp_max,
                    act_is_move, act_is_switch, legal_frac, opp_unseen,
                ],
                dim=-1,
            ),
            act_oh,
            hp_diff.unsqueeze(-1),
        ],
        dim=-1,
    )


class _WeightNet(nn.Module):
    """Tiny pre-RNG context -> bounded martingale weights g(ctx) in [-w_max, +w_max]^19."""

    def __init__(self, in_dim: int = LUCK_CTX_DIM, hidden: int = 64, out_dim: int = LUCK_M_DIM, w_max: float = 0.75):
        super().__init__()
        self.w_max = float(w_max)
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, out_dim),
        )
        # Zero-init output layer so iteration 1 starts at exact 0.0 adjustment
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, ctx: torch.Tensor) -> torch.Tensor:
        return self.w_max * torch.tanh(self.net(ctx))


class MartingaleLuckCorrector:
    """Strictly out-of-sample cross-fitted chance-martingale variance reducer.

    Usage per iteration:
      1. `res = corrector.apply_out_of_sample(ctx, luck_m, probs, start, length, reward, truncated, ...)`
         Uses ONLY weights learned on PRIOR iterations, computes l_hat_t = <g(ctx_t), M_t>, checks
         unseen variance reduction, and returns luck-adjusted TD(lambda) targets (unclipped!) and
         optional luck-adjusted GAE advantages + diagnostics.
      2. `corrector.fit(ctx, luck_m, fit_target)`
         Updates g_phi on the CURRENT iteration's data AFTER applying it out-of-sample.
    """

    def __init__(
        self,
        device: torch.device,
        *,
        hidden: int = 64,
        w_max: float = 0.75,
        lr: float = 3e-4,
        weight_decay: float = 1e-4,
        warmup_iters: int = 5,
        fit_epochs: int = 2,
        batch_size: int = 16384,
        fit_lambda: float = 0.0,
    ):
        self.device = device
        self.warmup_iters = max(1, int(warmup_iters))
        self.fit_epochs = max(1, int(fit_epochs))
        self.batch_size = max(512, int(batch_size))
        self.fit_lambda = float(fit_lambda)
        self.net = _WeightNet(LUCK_CTX_DIM, hidden, LUCK_M_DIM, w_max=w_max).to(device)
        self.opt = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=weight_decay)
        self.updates = 0

    def state_dict(self) -> dict:
        return {
            "net": self.net.state_dict(),
            "opt": self.opt.state_dict(),
            "updates": self.updates,
        }

    def load_state_dict(self, sd: dict | None) -> None:
        if not sd:
            return
        if "net" in sd:
            self.net.load_state_dict(sd["net"])
        if "opt" in sd:
            self.opt.load_state_dict(sd["opt"])
        self.updates = int(sd.get("updates", 0))

    @torch.no_grad()
    def predict_luck(self, ctx: torch.Tensor, luck_m: torch.Tensor) -> torch.Tensor:
        """Compute out-of-sample l_hat_t = <g_phi(ctx_t), M_t> [N] in float32."""
        self.net.eval()
        N = int(ctx.shape[0])
        if N == 0:
            return torch.zeros(0, dtype=torch.float32, device=self.device)
        out = torch.empty(N, dtype=torch.float32, device=self.device)
        bs = self.batch_size
        for s in range(0, N, bs):
            e = min(N, s + bs)
            w = self.net(ctx[s:e].to(self.device, dtype=torch.float32))
            m = luck_m[s:e].to(self.device, dtype=torch.float32)
            out[s:e] = (w * m).sum(dim=-1)
        return out

    @torch.no_grad()
    def apply_out_of_sample(
        self,
        ctx: torch.Tensor,
        luck_m: torch.Tensor,
        probs: torch.Tensor,
        action: torch.Tensor,
        start: torch.Tensor,
        length: torch.Tensor,
        reward: torch.Tensor,
        truncated: torch.Tensor | None = None,
        *,
        val_lambda: float = 1.0,
        gae_lambda: float = 0.5,
        apply_to_adv: bool = False,
    ) -> dict[str, torch.Tensor | float | bool]:
        """Compute strictly out-of-sample luck-adjusted returns & diagnostics.

        Returns a dict containing:
          - `active` (bool): True iff warmed up AND unseen variance reduction gate passed
          - `tgt_v` [N, 3]: luck-adjusted target encoding where `tgt_v[:, 0] + 0.5 * tgt_v[:, 2] == G_tilde`
            (UNCLIPPED!) and `tgt_v[:, 2] == y_draw` in [0, 1]
          - `adv` [N]: optional luck-adjusted GAE in [-2, +2] units (only modified if `apply_to_adv=True` & active)
          - `fit_target` [N]: score-space TD(fit_lambda) residual `G^(fit_lambda) - v_t` for subsequent `fit()`
          - `l_hat` [N]: raw out-of-sample luck prediction (score units)
          - `dvar_ratio`, `zvar_ratio`, `max_act_z`, `mean_l`, `std_l` (float diagnostics)
        """
        dev = probs.device
        G = int(length.numel())
        N = int(probs.shape[0])
        if G == 0 or N == 0:
            return {
                "active": False,
                "tgt_v": probs.new_zeros((N, 3), dtype=torch.float32),
                "adv": probs.new_zeros((N,), dtype=torch.float32),
                "fit_target": probs.new_zeros((N,), dtype=torch.float32),
                "l_hat": probs.new_zeros((N,), dtype=torch.float32),
                "dvar_ratio": 1.0,
                "zvar_ratio": 1.0,
                "max_act_z": 0.0,
                "mean_l": 0.0,
                "std_l": 0.0,
            }

        T = int(length.max().item())
        pos = torch.arange(N, device=dev, dtype=torch.long) - torch.repeat_interleave(start.long(), length.long())
        row = torch.repeat_interleave(torch.arange(G, device=dev, dtype=torch.long), length.long())

        pr = probs.float()
        v_score = pr[:, 0] + 0.5 * pr[:, 2]  # [N] in [0, 1]
        p_draw = pr[:, 2]

        V = torch.zeros(G, T + 1, dtype=torch.float32, device=dev)
        D = torch.zeros(G, T + 1, dtype=torch.float32, device=dev)
        V[row, pos] = v_score
        D[row, pos] = p_draw

        r = reward.long()
        z_term = 0.5 * (r.float() + 1.0)     # 1.0 win, 0.5 draw, 0.0 loss
        d_term = (r == 0).float()
        g_ar = torch.arange(G, device=dev, dtype=torch.long)
        V[g_ar, length.long()] = z_term
        D[g_ar, length.long()] = d_term
        if truncated is not None and bool(truncated.any()):
            g_t = torch.nonzero(truncated.bool(), as_tuple=False).squeeze(1)
            lt = length.long()[g_t]
            V[g_t, lt] = V[g_t, lt - 1]
            D[g_t, lt] = D[g_t, lt - 1]

        valid = torch.zeros(G, T, dtype=torch.bool, device=dev)
        valid[row, pos] = True
        delta_s = (V[:, 1:] - V[:, :-1]) * valid.float()   # [G, T] 1-step score TD innovation
        delta_d = (D[:, 1:] - D[:, :-1]) * valid.float()   # [G, T] 1-step draw TD innovation

        # Out-of-sample luck estimate (zero before first update)
        l_hat_flat = self.predict_luck(ctx, luck_m).to(dev)
        L_mat = torch.zeros(G, T, dtype=torch.float32, device=dev)
        L_mat[row, pos] = l_hat_flat

        # Compute: (a) raw MC Z - v and luck-adjusted Z_tilde - v for exact unseen variance audit,
        #          (b) fit_target = G^(fit_lambda) - v_t for training g_phi AFTER this audit
        mc_raw = torch.zeros(G, T, dtype=torch.float32, device=dev)
        mc_adj = torch.zeros(G, T, dtype=torch.float32, device=dev)
        fit_acc_mat = torch.zeros(G, T, dtype=torch.float32, device=dev)
        acc_r = torch.zeros(G, dtype=torch.float32, device=dev)
        acc_a = torch.zeros(G, dtype=torch.float32, device=dev)
        acc_f = torch.zeros(G, dtype=torch.float32, device=dev)
        zero_g = torch.zeros(G, dtype=torch.float32, device=dev)
        flam = self.fit_lambda
        for t in range(T - 1, -1, -1):
            nxt = valid[:, t + 1].float() if t + 1 < T else zero_g
            acc_r = delta_s[:, t] + acc_r * nxt
            acc_a = (delta_s[:, t] - L_mat[:, t]) + acc_a * nxt
            acc_f = delta_s[:, t] + flam * acc_f * nxt
            mc_raw[:, t] = acc_r
            mc_adj[:, t] = acc_a
            fit_acc_mat[:, t] = acc_f

        delta_flat = delta_s[row, pos]
        mc_raw_flat = mc_raw[row, pos]
        mc_adj_flat = mc_adj[row, pos]
        fit_target_flat = fit_acc_mat[row, pos]

        # Exclude truncated trajectories from MC variance audit
        if truncated is not None and bool(truncated.any()):
            not_trunc = ~torch.repeat_interleave(truncated.bool(), length.long())
        else:
            not_trunc = torch.ones(N, dtype=torch.bool, device=dev)

        d_var_b = float(delta_flat.var(unbiased=False).item())
        d_var_a = float((delta_flat - l_hat_flat).var(unbiased=False).item())
        dvar_ratio = d_var_a / max(d_var_b, 1e-12)

        if bool(not_trunc.any()):
            z_var_b = float(mc_raw_flat[not_trunc].var(unbiased=False).item())
            z_var_a = float(mc_adj_flat[not_trunc].var(unbiased=False).item())
            zvar_ratio = z_var_a / max(z_var_b, 1e-12)
        else:
            zvar_ratio = 1.0

        # Per-action-slot bias diagnostic (max |mean / se| across all 9 slots with >= 200 samples)
        max_act_z = 0.0
        act_d = action.to(dev)
        std_l = float(l_hat_flat.std(unbiased=False).item())
        mean_l = float(l_hat_flat.mean().item())
        if std_l > 1e-9:
            for a_slot in range(9):
                m_a = act_d == a_slot
                cnt = int(m_a.sum().item())
                if cnt >= 200:
                    vals_a = l_hat_flat[m_a]
                    se_a = float(vals_a.std(unbiased=False).item()) / (cnt ** 0.5)
                    if se_a > 1e-12:
                        max_act_z = max(max_act_z, abs(float(vals_a.mean().item())) / se_a)

        # Auto-gate: strictly require warmup AND genuine out-of-sample variance reduction
        active = (self.updates >= self.warmup_iters) and (dvar_ratio < 0.995) and (zvar_ratio < 0.998)
        L_eff = L_mat if active else torch.zeros_like(L_mat)
        L_adv = L_eff if (active and apply_to_adv) else torch.zeros_like(L_mat)

        # Compute luck-adjusted TD(val_lambda) score target (UNCLIPPED), draw target, and GAE ([-2, +2] scale)
        ret_s = torch.zeros(G, T, dtype=torch.float32, device=dev)
        ret_d = torch.zeros(G, T, dtype=torch.float32, device=dev)
        adv_m = torch.zeros(G, T, dtype=torch.float32, device=dev)
        acc_s = torch.zeros(G, dtype=torch.float32, device=dev)
        acc_d = torch.zeros(G, dtype=torch.float32, device=dev)
        acc_g = torch.zeros(G, dtype=torch.float32, device=dev)
        for t in range(T - 1, -1, -1):
            nxt = valid[:, t + 1].float() if t + 1 < T else zero_g
            acc_s = (delta_s[:, t] - L_eff[:, t]) + val_lambda * acc_s * nxt
            acc_d = delta_d[:, t] + val_lambda * acc_d * nxt
            # Score delta is in [-1, +1]; oak GAE is P(W)-P(L) = 2 * score - 1 -> factor of 2.0
            acc_g = 2.0 * (delta_s[:, t] - L_adv[:, t]) + gae_lambda * acc_g * nxt
            ret_s[:, t] = acc_s
            ret_d[:, t] = acc_d
            adv_m[:, t] = acc_g

        g_tilde = (ret_s + V[:, :-1])[row, pos]                    # UNCLIPPED!
        d_tgt = (ret_d + D[:, :-1])[row, pos].clamp(0.0, 1.0)
        # Encode into [N, 3] so `tgt_v[:, 0] + 0.5 * tgt_v[:, 2] == g_tilde` identically with zero clipping!
        tgt_v = torch.stack([g_tilde - 0.5 * d_tgt, 1.0 - g_tilde - 0.5 * d_tgt, d_tgt], dim=-1)
        adv = adv_m[row, pos]

        return {
            "active": active,
            "tgt_v": tgt_v,
            "adv": adv,
            "fit_target": fit_target_flat,
            "l_hat": l_hat_flat,
            "dvar_ratio": dvar_ratio,
            "zvar_ratio": zvar_ratio,
            "max_act_z": max_act_z,
            "mean_l": mean_l,
            "std_l": std_l,
        }

    def fit(self, ctx: torch.Tensor, luck_m: torch.Tensor, fit_target: torch.Tensor) -> float:
        """Fit g_phi on current iteration's transitions (called strictly AFTER apply_out_of_sample)."""
        N = int(ctx.shape[0])
        if N < 64:
            return 0.0
        self.net.train()
        ctx_d = ctx.to(self.device, dtype=torch.float32)
        m_d = luck_m.to(self.device, dtype=torch.float32)
        y_d = fit_target.to(self.device, dtype=torch.float32)
        # Only rows with non-zero RNG can produce gradient for g(ctx) * M; filtering speeds up fitting ~2x!
        nz = m_d.abs().sum(dim=-1) > 1e-8
        if int(nz.sum().item()) < 64:
            return 0.0
        ctx_nz = ctx_d[nz]
        m_nz = m_d[nz]
        y_nz = y_d[nz]
        M = int(ctx_nz.shape[0])
        bs = self.batch_size
        last_loss = 0.0
        for _ in range(self.fit_epochs):
            perm = torch.randperm(M, device=self.device)
            for s in range(0, M, bs):
                idx = perm[s : s + bs]
                pred = (self.net(ctx_nz[idx]) * m_nz[idx]).sum(dim=-1)
                loss = F.mse_loss(pred, y_nz[idx])
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                self.opt.step()
                last_loss = float(loss.item())
        self.updates += 1
        return last_loss
