"""Loxias-style stateless Gen 1 OU Transformer (~8.3M parameters at default d=320, layers=8, ff=896).

Designed for maximum self-play throughput on libpkrl (zero recurrence, zero LogEncoder, zero sequential BPTT loop):
every decision is evaluated independently in a single flat GPU batch from the public current board state (including
the damage matrix and v4 public extra features: opponent revealed move PP, sleep/Rest/confusion/bind/disable durations,
Sleep/Freeze clauses, effective speeds, turn fraction).

Token layout (18 tokens in v5, 19 tokens in v6 with last_token=True):
  0      global token (CLS aggregator -> value head, opponent-action head, KataGo margin, belief species)
  1      field token (39 board field floats + 15 v4 extra field floats)
  2..5   4 active move tokens (move emb, PP fraction, damage vs all 6 opponents, present flag -> move_head: 4 logits)
  6..11  6 own Pokemon tokens (slot 0 active, 1..5 reserves -> switch_head on 7..12: 5 logits; KataGo own on 6..12)
  12..17 6 opponent Pokemon tokens (revealed slots -> KataGo opp on 12..18, belief moves on 12..18)
  18     (optional, v6 last_token=True) previous-turn summary token (6 last IDs + 34 last floats: actions, HP deltas, faints, cant reasons)

Move (4) + Switch (5) logits form one 9-way policy distribution over legal choices (matching Loxias).
Optional AlphaFold2-style 2D pairwise damage attention bias injects exact (own_i, opp_j) matchup features into SDPA.
Provides a `step(...)` compatibility shim so evaluate.py, average_weights.py, and existing tools work unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from model import split_floats, split_ids


@dataclass
class LoxiasConfig:
    arch: str = "loxias"
    d: int = 320
    layers: int = 8
    ff: int = 896
    n_species: int = 152
    n_moves: int = 168
    n_status: int = 8
    emb: int = 32
    status_emb: int = 8
    value_hidden: int = 384
    value_layers: int = 2
    damage_matrix: bool = True
    extra_features: bool = True
    pair_bias: bool = True
    oppact_head: bool = True
    katago_heads: bool = True
    belief_heads: bool = False
    last_token: bool = False  # (v6: 19th token encoding i["last"] + f["last"] previous-turn moves, HP deltas, cant reasons)
    qk_norm: bool = False     # (v6: per-head RMSNorm on Q and K before SDPA for long-horizon RL / Muon stability)
    belief_input: bool = False  # (v6.5 belin: closed-info intermediate belief feedback into encoder after belief_layer)
    belief_layer: int = 3       # (v6.5 belin: layer index 1..layers-1 where belief probabilities are injected back into tokens)
    softcap: float = 0.0        # (v6.5: policy logit softcap c * tanh(x / c) before legal masking; 0 = off)
    policy_experts: int = 0     # (v8.5 MoLE: >1 replaces single linear policy head with K-expert Mixture of Logistic Experts)
    policy_hidden: int = 0      # (v8.5: >0 adds global-conditioned 2-layer residual MLP per action + 2-layer gate)
    mc_value_head: bool = False  # (v9: separate auxiliary Monte Carlo search critic head)
    mc_heads: int = 1            # (v9: number of ensemble MC critic heads; >1 enables LCB uncertainty leaf eval)
    mc_prior_scale: float = 0.0  # (v9.5: frozen randomized prior MLP scale beta per MC head for OOD epistemic std)

    @property
    def n_oppact(self) -> int:
        return self.n_moves + self.n_species + 1

    @property
    def heads(self) -> int:
        return self.d // 32


class RMSNorm(nn.Module):
    """Per-head RMSNorm for QK-Norm (PyTorch-version-agnostic, torch.compile and bf16 friendly)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(F, "rms_norm"):
            return F.rms_norm(x, (x.shape[-1],), self.weight.to(x.dtype), self.eps)
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(x.dtype)


class LoxiasBlock(nn.Module):
    """Pre-LayerNorm transformer block with optional QK-Norm and additive attention bias [B, H, N, N]."""

    def __init__(self, d: int, heads: int, ff: int, qk_norm: bool = False):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.q_norm = RMSNorm(d // heads) if qk_norm else None
        self.k_norm = RMSNorm(d // heads) if qk_norm else None
        self.proj = nn.Linear(d, d)
        self.norm2 = nn.LayerNorm(d)
        self.ff1 = nn.Linear(d, ff)
        self.ff2 = nn.Linear(ff, d)

    def forward(self, x: torch.Tensor, attn_bias: torch.Tensor | None = None) -> torch.Tensor:
        b, n, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)
        bias = attn_bias if (attn_bias is None or attn_bias.dtype == q.dtype) else attn_bias.to(q.dtype)
        if q.device.type == "mps":
            att = torch.matmul(q, k.transpose(-2, -1)) * ((d // self.heads) ** -0.5)
            if bias is not None:
                att = att + bias
            a = torch.matmul(torch.softmax(att, dim=-1), v)
        else:
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        x = x + self.proj(a.transpose(1, 2).reshape(b, n, d))
        return x + self.ff2(F.gelu(self.ff1(self.norm2(x))))


class LoxiasModel(nn.Module):
    N_TOKENS = 18
    OWN_SLICE = slice(6, 12)
    OPP_SLICE = slice(12, 18)
    VAL_IDX = 0

    def __init__(self, cfg: LoxiasConfig | None = None):
        super().__init__()
        self.cfg = cfg = cfg or LoxiasConfig()
        d = cfg.d
        self.species = nn.Embedding(cfg.n_species, cfg.emb, padding_idx=0)
        self.moves = nn.Embedding(cfg.n_moves, cfg.emb, padding_idx=0)
        self.status = nn.Embedding(cfg.n_status, cfg.status_emb)

        # Token input projections
        move_w = cfg.emb + 1 + 1 + (6 if cfg.damage_matrix else 0)
        own_w = cfg.emb + 1 + cfg.status_emb + 1 + 4 + 4 * (cfg.emb + 1) + (48 if cfg.damage_matrix else 0) + (2 if cfg.extra_features else 0)
        opp_w = 1 + cfg.emb + 1 + cfg.status_emb + 1 + 4 + 4 * cfg.emb + (48 if cfg.damage_matrix else 0) + (6 if cfg.extra_features else 0)
        field_w = 39 + (15 if cfg.extra_features else 0)

        self.move_in = nn.Linear(move_w, d)
        self.own_in = nn.Linear(own_w, d)
        self.opp_in = nn.Linear(opp_w, d)
        self.field_in = nn.Linear(field_w, d)
        if cfg.last_token:
            # 6 last IDs: own_move, opp_move, own_species, opp_species, own_status, opp_status + 34 last floats
            last_w = 2 * cfg.emb + 2 * cfg.emb + 2 * cfg.status_emb + 34
            self.last_in = nn.Linear(last_w, d)
        else:
            self.last_in = None
        self.n_tokens = 19 if cfg.last_token else 18
        self.global_token = nn.Parameter(torch.randn(d) * 0.02)
        self.role = nn.Parameter(torch.randn(self.n_tokens, d) * 0.02)

        if cfg.pair_bias and cfg.damage_matrix:
            self.pair_bias = nn.Linear(8, cfg.heads, bias=False)
            nn.init.zeros_(self.pair_bias.weight)
        else:
            self.pair_bias = None

        self.blocks = nn.ModuleList(LoxiasBlock(d, cfg.heads, cfg.ff, qk_norm=cfg.qk_norm) for _ in range(cfg.layers))
        self.final_norm = nn.LayerNorm(d)

        # Loxias policy heads: linear skip path + optional global-conditioned residual MLP + K-expert MoLE (v8.5)
        k_exp = int(cfg.policy_experts)
        k_out = k_exp if k_exp > 1 else 1
        p_hid = int(cfg.policy_hidden)
        self.move_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, k_out))
        self.switch_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, k_out))
        if p_hid > 0:
            self.move_mlp = nn.Sequential(
                nn.LayerNorm(2 * d), nn.Linear(2 * d, p_hid), nn.GELU(),
                nn.Linear(p_hid, p_hid), nn.GELU(), nn.Linear(p_hid, k_out),
            )
            self.switch_mlp = nn.Sequential(
                nn.LayerNorm(2 * d), nn.Linear(2 * d, p_hid), nn.GELU(),
                nn.Linear(p_hid, p_hid), nn.GELU(), nn.Linear(p_hid, k_out),
            )
        else:
            self.move_mlp = None
            self.switch_mlp = None
        if k_exp > 1:
            if p_hid > 0:
                self.policy_gate = nn.Sequential(
                    nn.LayerNorm(d), nn.Linear(d, p_hid), nn.GELU(), nn.Linear(p_hid, k_exp),
                )
            else:
                self.policy_gate = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, k_exp))
            nn.init.zeros_(self.policy_gate[-1].weight)
            nn.init.zeros_(self.policy_gate[-1].bias)
        else:
            self.policy_gate = None

        # Value head from global token (with configurable trunk gradient scaling)
        vlayers, vw = [nn.LayerNorm(d)], d
        for _ in range(cfg.value_layers):
            vlayers += [nn.Linear(vw, cfg.value_hidden), nn.GELU()]
            vw = cfg.value_hidden
        self.value_head = nn.Sequential(*vlayers, nn.Linear(vw, 3))
        self.value_trunk_scale = 1.0
        if cfg.mc_value_head:
            k_mc = max(1, int(cfg.mc_heads))

            def _make_mc_mlp():
                ml, mw = [nn.LayerNorm(d)], d
                for _ in range(cfg.value_layers):
                    ml += [nn.Linear(mw, cfg.value_hidden), nn.GELU()]
                    mw = cfg.value_hidden
                return nn.Sequential(*ml, nn.Linear(mw, 3))

            if k_mc > 1:
                self.mc_value_head = None
                self.mc_value_heads = nn.ModuleList([_make_mc_mlp() for _ in range(k_mc)])
                if float(cfg.mc_prior_scale) > 0.0:
                    p_hid = min(128, cfg.value_hidden)
                    self.mc_prior_heads = nn.ModuleList([
                        nn.Sequential(nn.LayerNorm(d), nn.Linear(d, p_hid), nn.GELU(), nn.Linear(p_hid, 3))
                        for _ in range(k_mc)
                    ])
                    for p in self.mc_prior_heads.parameters():
                        p.requires_grad_(False)
                else:
                    self.mc_prior_heads = None
            else:
                self.mc_value_head = _make_mc_mlp()
                self.mc_value_heads = None
                self.mc_prior_heads = None
        else:
            self.mc_value_head = None
            self.mc_value_heads = None
            self.mc_prior_heads = None

        # Auxiliary heads (Loxias opponent-action head + KataGo end-state heads + optional belief heads)
        if cfg.oppact_head:
            self.oppact = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, cfg.n_oppact))
        if cfg.katago_heads:
            self.katago_own = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2))
            self.katago_opp = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2))
            self.katago_margin = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2))
        if cfg.belief_heads or cfg.belief_input:
            self.belief_species = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, cfg.n_species))
            self.belief_moves = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, cfg.n_moves))
        if cfg.belief_input:
            # Zero-init residual projections (named belief_* so Muon routes them to AdamW for smooth ramp-up from 0)
            self.belief_sp_in = nn.Linear(cfg.n_species, d)
            self.belief_mv_in = nn.Linear(cfg.n_moves, d)
            nn.init.zeros_(self.belief_sp_in.weight)
            nn.init.zeros_(self.belief_sp_in.bias)
            nn.init.zeros_(self.belief_mv_in.weight)
            nn.init.zeros_(self.belief_mv_in.bias)

    def policy_logits_from_tokens(
        self,
        g_tok: torch.Tensor,
        move_toks: torch.Tensor,
        switch_toks: torch.Tensor,
        legal: torch.Tensor,
        return_gate: bool = False,
        policy_noise: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ):
        """Compute policy logits [B, 9] from final trunk tokens (global [B,d], 4 moves [B,4,d], 5 switches [B,5,d]).
        Optional `policy_noise = (dW_move [B,K,d], db_move [B,K], dW_switch [B,K,d], db_switch [B,K])` applies
        exact per-example weight perturbations to the move_head/switch_head linear projections (v9 item 7)."""
        if policy_noise is not None:
            dW_mv, db_mv, dW_sw, db_sw = policy_noise
            mv_h = self.move_head[0](move_toks)
            sw_h = self.switch_head[0](switch_toks)
            move_logits = (
                self.move_head[1](mv_h)
                + torch.einsum("bmd,bkd->bmk", mv_h, dW_mv.to(mv_h.dtype))
                + db_mv.to(mv_h.dtype).unsqueeze(1)
            )
            switch_logits = (
                self.switch_head[1](sw_h)
                + torch.einsum("bsd,bkd->bsk", sw_h, dW_sw.to(sw_h.dtype))
                + db_sw.to(sw_h.dtype).unsqueeze(1)
            )
        else:
            move_logits = self.move_head(move_toks)       # [B, 4, K_out]
            switch_logits = self.switch_head(switch_toks) # [B, 5, K_out]
        if self.move_mlp is not None:
            g_mv = g_tok.unsqueeze(1).expand(-1, 4, -1)
            g_sw = g_tok.unsqueeze(1).expand(-1, 5, -1)
            move_logits = move_logits + self.move_mlp(torch.cat([move_toks, g_mv], dim=-1))
            switch_logits = switch_logits + self.switch_mlp(torch.cat([switch_toks, g_sw], dim=-1))

        if self.policy_gate is not None:
            # Mixture of Logistic Experts: p(a|s) = sum_k pi_k(s) * softmax_a(z_{a,k}(s))
            exp_logits = torch.cat([move_logits, switch_logits], dim=1).float()  # [B, 9, K]
            if self.cfg.softcap > 0.0:
                exp_logits = self.cfg.softcap * torch.tanh(exp_logits / self.cfg.softcap)
            legal_m = (legal > 0).unsqueeze(-1)           # [B, 9, 1]
            exp_logp = torch.log_softmax(exp_logits.masked_fill(~legal_m, -1e9), dim=1)  # [B, 9, K]
            gate_logp = torch.log_softmax(self.policy_gate(g_tok).float(), dim=-1)  # [B, K]
            logits = torch.logsumexp(exp_logp + gate_logp.unsqueeze(1), dim=-1)  # [B, 9]
            logits = logits.masked_fill(legal == 0, float("-inf"))
            if return_gate:
                return logits, gate_logp
            return logits

        raw_logits = torch.cat([move_logits.squeeze(-1), switch_logits.squeeze(-1)], dim=-1).float()
        if self.cfg.softcap > 0.0:
            raw_logits = self.cfg.softcap * torch.tanh(raw_logits / self.cfg.softcap)
        logits = raw_logits.masked_fill(legal == 0, float("-inf"))
        if return_gate:
            return logits, None
        return logits

    def has_mc_value(self) -> bool:
        return (self.mc_value_heads is not None) or (self.mc_value_head is not None)

    def mc_value_from_global(self, g_tok: torch.Tensor) -> torch.Tensor:
        """Compute auxiliary Monte Carlo search critic logits [B, K, 3] from final global token [B, d]."""
        vx = g_tok
        if self.value_trunk_scale != 1.0:
            vx = vx * self.value_trunk_scale + vx.detach() * (1.0 - self.value_trunk_scale)
        if self.mc_value_heads is not None:
            if self.mc_prior_heads is not None and float(self.cfg.mc_prior_scale) > 0.0:
                beta = float(self.cfg.mc_prior_scale)
                vx_det = vx.detach()
                return torch.stack(
                    [h(vx).float() + beta * p(vx_det).float() for h, p in zip(self.mc_value_heads, self.mc_prior_heads)],
                    dim=1,
                )
            return torch.stack([h(vx).float() for h in self.mc_value_heads], dim=1)
        assert self.mc_value_head is not None, "mc_value_head is disabled in LoxiasConfig"
        return self.mc_value_head(vx).float().unsqueeze(1)

    def forward(
        self,
        ids: torch.Tensor,
        floats: torch.Tensor,
        legal: torch.Tensor,
        features: bool = False,
        return_belief: bool = False,
        belief_true: tuple[torch.Tensor, torch.Tensor] | None = None,
        belief_mix: torch.Tensor | float = 0.0,
        policy_only: bool = False,
        policy_noise: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ):
        """Stateless forward on a flat batch [B, ...] -> (policy logits [B, 9], value logits [B, 3][, tokens [B, 18, d]])."""
        i, f = split_ids(ids), split_floats(floats)
        b = ids.shape[0]
        sp, mv, st = self.species, self.moves, self.status
        dm = f["damage"].unflatten(-1, (6, 6, 8)) if self.cfg.damage_matrix else None

        # Look up own move embeddings once and reuse slot 0 for the 4 active move tokens
        own_mv_ids = i["own_moves"]  # [B, 6, 4]
        own_mv_emb = mv(own_mv_ids)  # [B, 6, 4, emb]
        act_mv_ids = own_mv_ids[:, 0]  # [B, 4]
        act_mv_pp = f["own"][:, 0, 6:10, None]  # [B, 4, 1]
        act_mv_pres = (act_mv_ids > 0).to(floats.dtype)[..., None]  # [B, 4, 1]
        move_parts = [own_mv_emb[:, 0], act_mv_pp, act_mv_pres]
        if dm is not None:
            # dm[:, 0, :, :4] is [B, 6 opps, 4 own moves] -> transpose to [B, 4 own moves, 6 opps]
            move_parts.append(dm[:, 0, :, :4].transpose(-2, -1))
        move_t = self.move_in(torch.cat(move_parts, dim=-1))  # [B, 4, d]

        # 6 own Pokemon tokens
        own_parts = [
            sp(i["own_species"]), f["own"][..., 0:1], st(i["own_status"]), f["own"][..., 1:2], f["own"][..., 2:6],
            torch.cat([own_mv_emb, f["own"][..., 6:10, None]], dim=-1).flatten(-2),
        ]
        if dm is not None:
            own_parts.append(dm.flatten(-2))  # [B, 6, 48]
        if self.cfg.extra_features:
            own_parts.append(f["extra"][..., 0:12].unflatten(-1, (6, 2)))
        own_t = self.own_in(torch.cat(own_parts, dim=-1))  # [B, 6, d]

        # 6 opponent Pokemon tokens
        opp_parts = [
            f["opp"][..., 0:1], sp(i["opp_species"]), f["opp"][..., 1:2], st(i["opp_status"]), f["opp"][..., 2:3],
            f["opp"][..., 3:7], mv(i["opp_moves"]).flatten(-2),
        ]
        if dm is not None:
            opp_parts.append(dm.transpose(-3, -2).flatten(-2))  # [B, 6, 48]
        if self.cfg.extra_features:
            opp_parts.append(f["extra"][..., 12:48].unflatten(-1, (6, 6)))
        opp_t = self.opp_in(torch.cat(opp_parts, dim=-1))  # [B, 6, d]

        # Field token
        field_in = torch.cat([f["field"], f["extra"][..., 48:63]], dim=-1) if self.cfg.extra_features else f["field"]
        field_t = self.field_in(field_in)[:, None, :]  # [B, 1, d]

        # Assemble 18 (or 19 with last_token) tokens: [global, field, 4 moves, 6 own, 6 opp(, last)]
        tokens = [self.global_token.expand(b, 1, -1), field_t, move_t, own_t, opp_t]
        if self.last_in is not None:
            li = i["last"]
            last_in = torch.cat([
                mv(li[:, 0:2].clamp(0, self.cfg.n_moves - 1)).flatten(-2),
                sp(li[:, 2:4].clamp(0, self.cfg.n_species - 1)).flatten(-2),
                st(li[:, 4:6].clamp(0, self.cfg.n_status - 1)).flatten(-2),
                f["last"],
            ], dim=-1)
            tokens.append(self.last_in(last_in)[:, None, :])
        x = torch.cat(tokens, dim=1) + self.role

        # Optional 2D pairwise damage attention bias between own (6..12) and opp (12..18)
        attn_bias = None
        if self.pair_bias is not None and dm is not None:
            pb = self.pair_bias(dm).permute(0, 3, 1, 2)  # [B, H, 6, 6]
            attn_bias = pb.new_zeros(b, self.cfg.heads, self.n_tokens, self.n_tokens)
            attn_bias[:, :, 6:12, 12:18] = pb
            attn_bias[:, :, 12:18, 6:12] = pb.transpose(-2, -1)

        mid_belief = None
        if self.cfg.belief_input:
            split_idx = max(1, min(self.cfg.belief_layer, len(self.blocks) - 1))
            for block in self.blocks[:split_idx]:
                x = block(x, attn_bias)
            # Closed-info intermediate belief prediction from public tokens only (zero inference leak)
            mid_sp_logits = self.belief_species(x[:, 0])        # [B, n_species]
            mid_mv_logits = self.belief_moves(x[:, 12:18])      # [B, 6, n_moves]
            mid_belief = (mid_sp_logits, mid_mv_logits)

            # Compute detached belief probabilities under no_grad so autograd never builds dead graph nodes
            with torch.no_grad():
                opp_sp = i["opp_species"].clamp(0, self.cfg.n_species - 1)  # [B, 6]
                opp_mv = i["opp_moves"].clamp(0, self.cfg.n_moves - 1)      # [B, 6, 4]
                rev_sp = torch.zeros((b, self.cfg.n_species), dtype=torch.float32, device=ids.device)
                rev_sp.scatter_(1, opp_sp, (opp_sp > 0).float())
                rev_sp[:, 0] = 1.0
                any_unrev = (opp_sp == 0).any(dim=-1, keepdim=True).float()
                sp_use = torch.sigmoid(mid_sp_logits.detach().float()) * (1.0 - rev_sp) * any_unrev

                rev_mv = torch.zeros((b, 6, self.cfg.n_moves), dtype=torch.float32, device=ids.device)
                rev_mv.scatter_(2, opp_mv, (opp_mv > 0).float())
                rev_mv[..., 0] = 0.0
                rev_slot_f = (opp_sp > 0).float().unsqueeze(-1)
                mv_p = torch.sigmoid(mid_mv_logits.detach().float())
                mv_p = torch.where(rev_mv > 0.5, torch.ones_like(mv_p), mv_p)
                mv_p[..., 0] = 0.0
                mv_use = mv_p * rev_slot_f

                if belief_true is not None:
                    true_sp, true_mv = belief_true
                    sp_use = sp_use + belief_mix * (true_sp - sp_use)
                    mv_use = mv_use + belief_mix * (true_mv - mv_use)
                unrev_slot = (opp_sp == 0).to(x.dtype).unsqueeze(-1)
                rev_slot = (opp_sp > 0).to(x.dtype).unsqueeze(-1)

            sp_emb = self.belief_sp_in(sp_use.to(x.dtype))       # [B, d]
            mv_emb = self.belief_mv_in(mv_use.to(x.dtype))       # [B, 6, d]
            g_tok = x[:, 0:1] + sp_emb.unsqueeze(1)
            opp_tok = x[:, 12:18] + unrev_slot * sp_emb.unsqueeze(1) + rev_slot * mv_emb
            if x.shape[1] > 18:
                x = torch.cat([g_tok, x[:, 1:12], opp_tok, x[:, 18:]], dim=1)
            else:
                x = torch.cat([g_tok, x[:, 1:12], opp_tok], dim=1)

            for block in self.blocks[split_idx:]:
                x = block(x, attn_bias)
        else:
            for block in self.blocks:
                x = block(x, attn_bias)
        x = self.final_norm(x)

        logits = self.policy_logits_from_tokens(x[:, 0], x[:, 2:6], x[:, 7:12], legal, policy_noise=policy_noise)
        if policy_only and not features and not return_belief:
            return logits, None

        vx = x[:, 0]
        if self.value_trunk_scale != 1.0:
            vx = vx * self.value_trunk_scale + vx.detach() * (1.0 - self.value_trunk_scale)
        value = self.value_head(vx).float()

        if features and return_belief:
            return logits, value, x, mid_belief
        if features:
            return logits, value, x
        if return_belief:
            return logits, value, mid_belief
        return logits, value

    def step(self, ids: torch.Tensor, floats: torch.Tensor, events: torch.Tensor, n_events: torch.Tensor,
             legal: torch.Tensor, h_prev: torch.Tensor, features: bool = False, policy_only: bool = False):
        """Compatibility shim matching SelfPlayModel.step for evaluate.py and existing harnesses (ignores events & h_prev)."""
        if features:
            logits, value, x = self.forward(ids, floats, legal, features=True)
            return logits, value, h_prev, x
        logits, value = self.forward(ids, floats, legal, features=False, policy_only=policy_only)
        return logits, value, h_prev


def upgrade_policy_state_dict_to_mole(
    src_sd: dict[str, torch.Tensor],
    k_experts: int,
    *,
    noise_scale: float = 0.05,
    seed: int = 0,
) -> dict[str, torch.Tensor]:
    """Function-preserving warm-start from a single-head LoxiasModel checkpoint to a K-expert MoLE policy head.

    Replicates the trained move_head / switch_head linear weights across all K experts with small zero-mean
    symmetry-breaking noise so at step 0 the mixture distribution matches the source policy (KL ~ 0) while
    allowing experts to immediately specialize under gradients. Leaves policy_gate zero-initialized (uniform 1/K).
    """
    out = dict(src_sd)
    if k_experts <= 1:
        return out
    gen = torch.Generator().manual_seed(seed + 1337)
    for prefix in ("move_head", "switch_head"):
        wk = f"{prefix}.1.weight"
        bk = f"{prefix}.1.bias"
        if wk in out and out[wk].ndim == 2 and out[wk].shape[0] == 1:
            w0 = out[wk].detach().cpu().float()  # [1, d]
            w_rep = w0.expand(k_experts, -1).clone()
            if noise_scale > 0.0:
                std = float(w0.std().clamp_min(1e-3))
                eps = torch.randn(w_rep.shape, generator=gen) * (noise_scale * std)
                eps = eps - eps.mean(dim=0, keepdim=True)  # zero-mean across experts
                w_rep = w_rep + eps
            out[wk] = w_rep.to(out[wk].dtype)
        if bk in out and out[bk].ndim == 1 and out[bk].shape[0] == 1:
            b0 = out[bk].detach().cpu().float()  # [1]
            b_rep = b0.expand(k_experts).clone()
            if noise_scale > 0.0:
                eps_b = torch.randn(b_rep.shape, generator=gen) * (noise_scale * 0.05)
                eps_b = eps_b - eps_b.mean()
                b_rep = b_rep + eps_b
            out[bk] = b_rep.to(out[bk].dtype)
    return out


def zero_init_policy_mlp_residual(model: LoxiasModel) -> None:
    """Zero-init the final linear layer of move_mlp/switch_mlp for exact KL=0 warm-start when skipping warmup."""
    for mod in (model.move_mlp, model.switch_mlp):
        if mod is not None:
            nn.init.zeros_(mod[-1].weight)
            nn.init.zeros_(mod[-1].bias)


def policy_head_param_names() -> tuple[str, ...]:
    return ("move_head.", "switch_head.", "move_mlp.", "switch_mlp.", "policy_gate.")


def belief_targets(
    ids: torch.Tensor,
    priv_ids: torch.Tensor,
    priv_floats: torch.Tensor,
    n_species: int = 152,
    n_moves: int = 168,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute belief targets (bel_sp [B, n_species], bel_mv [B, 6, n_moves], bel_slot [B, 6]) from private team state."""
    with torch.no_grad():
        B = ids.shape[0]
        pid = priv_ids.long().view(B, 6, 6)
        pf = priv_floats.float().view(B, 6, 3)
        team = pid[..., 0]
        hidden = (pf[..., 1] < 0.5) & (team > 0)
        sp = torch.zeros(B, n_species, device=ids.device).scatter_add_(-1, team.clamp(0, n_species - 1), hidden.float())
        sp[:, 0] = 0.0
        bel_sp = sp.clamp_max(1.0)

        rev = ids[:, 36:42].long()
        match = (rev[:, :, None] == team[:, None, :]) & (rev[:, :, None] > 0)
        k = match.to(torch.int8).argmax(-1)
        moves = pid[..., 1:5].gather(1, k[:, :, None].expand(B, 6, 4))  # [B, 6, 4]
        mv = torch.zeros(B, 6, n_moves, device=ids.device).scatter_(-1, moves.clamp(0, n_moves - 1), 1.0)
        mv[..., 0] = 0.0
        bel_slot = match.any(-1).float()
        bel_mv = mv * bel_slot.unsqueeze(-1)
        return bel_sp, bel_mv, bel_slot


def belief_loss_from_logits(
    sp_logits: torch.Tensor,
    mv_logits: torch.Tensor,
    bel_sp: torch.Tensor,
    bel_mv: torch.Tensor,
    bel_slot: torch.Tensor,
) -> torch.Tensor:
    """BCE belief loss from precomputed species/move logits and belief_targets()."""
    bs = F.binary_cross_entropy_with_logits(sp_logits.float(), bel_sp, reduction="none").mean(-1)
    bm = (F.binary_cross_entropy_with_logits(mv_logits.float(), bel_mv, reduction="none").mean(-1) * bel_slot).sum(-1) / bel_slot.sum(-1).clamp_min(1.0)
    return (bs + bm).mean()


def belief_step_loss(
    model: LoxiasModel,
    feat: torch.Tensor,
    ids: torch.Tensor,
    priv_ids: torch.Tensor,
    priv_floats: torch.Tensor,
    mid_belief: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Flat-batch belief auxiliary loss: unrevealed opp species (from global token) + revealed opp move sets (OPP_SLICE).
    When `mid_belief` is provided (v6.5 belin), supervises both the intermediate feedback logits and final logits (50/50)."""
    cfg = model.cfg
    bel_sp, bel_mv, bel_slot = belief_targets(ids, priv_ids, priv_floats, cfg.n_species, cfg.n_moves)
    ls = model.belief_species(feat[:, model.VAL_IDX]).float()
    lm = model.belief_moves(feat[:, model.OPP_SLICE]).float()
    final_loss = belief_loss_from_logits(ls, lm, bel_sp, bel_mv, bel_slot)
    if mid_belief is not None:
        mid_loss = belief_loss_from_logits(mid_belief[0], mid_belief[1], bel_sp, bel_mv, bel_slot)
        return 0.5 * mid_loss + 0.5 * final_loss
    return final_loss
