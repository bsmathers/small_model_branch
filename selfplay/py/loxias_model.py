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
from gen1_tables import load_gen1_tables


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
    swiglu: bool = False             # (v10: Pre-RMSNorm + bias-free SwiGLU blocks + fast CLS-only leaf eval)
    equivariant_roles: bool = False  # (v10: exact S_4 x S_5 x S_5 move/bench slot permutation equivariance)
    gen1_features: bool = False      # (v10: zero-ABI Gen 1 PP=0 cliff, 0-PP-masked damage, OHKO/2HKO/50%, Counter signals)
    qk_policy: bool = False          # (v10: matchup-query Q.K policy head over [global, own_act, opp_act, field])
    sarsa_q_head: bool = False       # (v10: 9-slot Expected SARSA Q(s,a) head for Q-spread filtering & action eval)
    gen1_priors: bool = False        # (v11: true opp_act_mask fix + static Gen 1 move/stat/speed/crit + RBY OU set-guess priors + dueling Q)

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
        # Compute in explicit fp32 (avoids PyTorch CUDA Inductor bf16 F.rms_norm backward NaNs; fuses into 1 Triton kernel)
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

    def forward_cls_only(self, x: torch.Tensor, attn_bias: torch.Tensor | None = None) -> torch.Tensor:
        """Final-layer fast path for value-only leaf evaluation: attends and runs FFN for token 0 (CLS) only."""
        b, n, d = x.shape
        hd = d // self.heads
        h = self.norm1(x)
        qkv = self.qkv(h).view(b, n, 3, self.heads, hd)
        q = qkv[:, :1, 0].permute(0, 2, 1, 3)  # [B, H, 1, hd]
        k = qkv[:, :, 1].permute(0, 2, 1, 3)   # [B, H, N, hd]
        v = qkv[:, :, 2].permute(0, 2, 1, 3)   # [B, H, N, hd]
        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)
        bias = None
        if attn_bias is not None:
            bias = attn_bias[:, :, :1, :]
            if bias.dtype != q.dtype:
                bias = bias.to(q.dtype)
        if q.device.type == "mps":
            att = torch.matmul(q, k.transpose(-2, -1)) * (hd ** -0.5)
            if bias is not None:
                att = att + bias
            a = torch.matmul(torch.softmax(att, dim=-1), v)
        else:
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        cls = x[:, :1] + self.proj(a.transpose(1, 2).reshape(b, 1, d))
        return (cls + self.ff2(F.gelu(self.ff1(self.norm2(cls))))).squeeze(1)


class LoxiasSwiGLUBlock(nn.Module):
    """v10 Pre-RMSNorm, bias-free SwiGLU transformer block with QK-Norm and fast CLS-only leaf path."""

    def __init__(self, d: int, heads: int, ff: int, qk_norm: bool = True):
        super().__init__()
        self.heads = heads
        self.norm1 = RMSNorm(d, eps=1e-6)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.q_norm = RMSNorm(d // heads, eps=1e-6) if qk_norm else None
        self.k_norm = RMSNorm(d // heads, eps=1e-6) if qk_norm else None
        self.proj = nn.Linear(d, d, bias=False)
        self.norm2 = RMSNorm(d, eps=1e-6)
        self.w12 = nn.Linear(d, 2 * ff, bias=False)
        self.w3 = nn.Linear(ff, d, bias=False)

    def _ffn(self, h: torch.Tensor) -> torch.Tensor:
        a, g = self.w12(h).chunk(2, dim=-1)
        return self.w3(F.silu(a) * g)

    def forward(self, x: torch.Tensor, attn_bias: torch.Tensor | None = None) -> torch.Tensor:
        b, n, d = x.shape
        hd = d // self.heads
        q, k, v = self.qkv(self.norm1(x)).view(b, n, 3, self.heads, hd).permute(2, 0, 3, 1, 4)
        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)
        bias = attn_bias if (attn_bias is None or attn_bias.dtype == q.dtype) else attn_bias.to(q.dtype)
        if q.device.type == "mps":
            att = torch.matmul(q, k.transpose(-2, -1)) * (hd ** -0.5)
            if bias is not None:
                att = att + bias
            a = torch.matmul(torch.softmax(att, dim=-1), v)
        else:
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        x = x + self.proj(a.transpose(1, 2).reshape(b, n, d))
        return x + self._ffn(self.norm2(x))

    def forward_cls_only(self, x: torch.Tensor, attn_bias: torch.Tensor | None = None) -> torch.Tensor:
        """Final-layer fast path for value-only leaf evaluation: attends and runs SwiGLU FFN for CLS token only."""
        b, n, d = x.shape
        hd = d // self.heads
        h = self.norm1(x)
        qkv = self.qkv(h).view(b, n, 3, self.heads, hd)
        q = qkv[:, :1, 0].permute(0, 2, 1, 3)  # [B, H, 1, hd]
        k = qkv[:, :, 1].permute(0, 2, 1, 3)   # [B, H, N, hd]
        v = qkv[:, :, 2].permute(0, 2, 1, 3)   # [B, H, N, hd]
        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)
        bias = None
        if attn_bias is not None:
            bias = attn_bias[:, :, :1, :]
            if bias.dtype != q.dtype:
                bias = bias.to(q.dtype)
        if q.device.type == "mps":
            att = torch.matmul(q, k.transpose(-2, -1)) * (hd ** -0.5)
            if bias is not None:
                att = att + bias
            a = torch.matmul(torch.softmax(att, dim=-1), v)
        else:
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        cls = x[:, :1] + self.proj(a.transpose(1, 2).reshape(b, 1, d))
        return (cls + self._ffn(self.norm2(cls))).squeeze(1)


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
        norm_cls = (lambda dim: RMSNorm(dim, eps=1e-6)) if cfg.swiglu else nn.LayerNorm
        gp = bool(cfg.gen1_priors)
        if gp:
            tbl = load_gen1_tables()
            self.register_buffer("_g1_sp_stats", tbl["sp_stats"], persistent=True)              # [152, 6]
            self.register_buffer("_g1_sp_types", tbl["sp_types"], persistent=True)              # [152, 2]
            self.register_buffer("_g1_type_chart", tbl["type_chart"].reshape(-1), persistent=True)  # [225]
            self.register_buffer("_g1_mv_meta", tbl["mv_meta"], persistent=True)                # [168, 12]
            self.register_buffer("_g1_mv_extra", tbl["mv_extra"], persistent=True)              # [168, 5]
            self.register_buffer("_g1_sp_roles", tbl["sp_roles"], persistent=True)              # [152, 8]
            self.register_buffer("_g1_pair_threat", tbl["pair_threat"].reshape(-1, 2), persistent=True)  # [152*152, 2]
            self.register_buffer("_g1_sp_cooccur", tbl["sp_cooccur"], persistent=True)          # [152, 6]
            self.register_buffer("_g1_sp_set_mvs", tbl["sp_set_mvs"], persistent=True)          # [152, 16, 4]
            self.register_buffer("_g1_sp_set_w", tbl["sp_set_w"], persistent=True)              # [152, 16]
            self.register_buffer("_g1_sp_set_roles", tbl["sp_set_roles"], persistent=True)      # [152, 16, 8]
            # Transpose [opp_sp, K, own_sp] -> [opp_sp * 152 + own_sp, K] for single F.embedding lookup
            self.register_buffer("_g1_sp_set_dmg", tbl["sp_set_dmg"].permute(0, 2, 1).contiguous().reshape(-1, tbl["sp_set_w"].shape[1]), persistent=True)
            self.register_buffer(
                "_g1_boost_mult",
                torch.tensor([0.25, 0.28, 0.33, 0.40, 0.50, 0.66, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0], dtype=torch.float32),
                persistent=False,
            )
        if cfg.equivariant_roles:
            # Strict S_4 x S_5 x S_6 (when gen1_priors) / S_4 x S_5 x S_5 slot permutation equivariance
            mv_pool_d = 2 * cfg.emb
            own_mv_in_w = cfg.emb + 1 + (2 if cfg.gen1_features else 0) + (12 if gp else 0)
            opp_mv_in_w = cfg.emb + (1 if cfg.extra_features else 0) + (2 if cfg.gen1_features else 0) + (12 if gp else 0)
            self.own_mv_pool = nn.Linear(own_mv_in_w, mv_pool_d)
            self.opp_mv_pool = nn.Linear(opp_mv_in_w, mv_pool_d)
            move_w = cfg.emb + 1 + 1 + (3 if cfg.damage_matrix else 0) + (6 if cfg.gen1_features else 0) + (28 if gp else 0)
            own_w = (
                cfg.emb + 1 + cfg.status_emb + 1 + 4
                + 2 * mv_pool_d
                + (24 if cfg.damage_matrix else 0)
                + (2 if cfg.extra_features else 0)
                + (3 if cfg.gen1_features else 0)
                + (17 if gp else 0)
            )
            opp_w = (
                1 + cfg.emb + 1 + cfg.status_emb + 1 + 4
                + 2 * mv_pool_d
                + (24 if cfg.damage_matrix else 0)
                + (2 if cfg.extra_features else 0)
                + (3 if cfg.gen1_features else 0)
                + (26 if gp else 0)
            )
        else:
            self.own_mv_pool = None
            self.opp_mv_pool = None
            move_w = cfg.emb + 1 + 1 + (6 if cfg.damage_matrix else 0) + (6 if cfg.gen1_features else 0) + (28 if gp else 0)
            own_w = (
                cfg.emb + 1 + cfg.status_emb + 1 + 4 + 4 * (cfg.emb + 1)
                + (48 if cfg.damage_matrix else 0)
                + (2 if cfg.extra_features else 0)
                + (11 if cfg.gen1_features else 0)
                + (17 if gp else 0)
            )
            opp_w = (
                1 + cfg.emb + 1 + cfg.status_emb + 1 + 4 + 4 * cfg.emb
                + (48 if cfg.damage_matrix else 0)
                + (6 if cfg.extra_features else 0)
                + (11 if cfg.gen1_features else 0)
                + (26 if gp else 0)
            )
        field_w = 39 + (15 if cfg.extra_features else 0) + (7 if cfg.gen1_features else 0) + (10 if gp else 0)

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
        if cfg.equivariant_roles:
            if gp:
                # In rnative.zig, opp slots 0..5 are sorted by species (NOT active-first), so all 6 opp slots share role 5 (exact S_6 symmetry)
                n_role_types = 7 if cfg.last_token else 6
                ridx = [0, 1, 2, 2, 2, 2, 3, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5]
                if cfg.last_token:
                    ridx.append(6)
            else:
                n_role_types = 8 if cfg.last_token else 7
                ridx = [0, 1, 2, 2, 2, 2, 3, 4, 4, 4, 4, 4, 5, 6, 6, 6, 6, 6]
                if cfg.last_token:
                    ridx.append(7)
            self.role_types = nn.Parameter(torch.randn(n_role_types, d) * 0.02)
            self.register_buffer("_role_idx", torch.tensor(ridx, dtype=torch.long), persistent=False)
            self.role = None
        else:
            self.role = nn.Parameter(torch.randn(self.n_tokens, d) * 0.02)
            self.role_types = None

        if cfg.pair_bias and cfg.damage_matrix:
            pb_in = 15 if gp else 8
            self.pair_bias = nn.Linear(pb_in, cfg.heads, bias=False)
            nn.init.zeros_(self.pair_bias.weight)
        else:
            self.pair_bias = None

        block_cls = LoxiasSwiGLUBlock if cfg.swiglu else LoxiasBlock
        self.blocks = nn.ModuleList(block_cls(d, cfg.heads, cfg.ff, qk_norm=cfg.qk_norm) for _ in range(cfg.layers))
        self.final_norm = norm_cls(d)

        # Policy heads: either v10 matchup-query Q.K head OR Loxias linear (+ optional residual MLP & K-expert MoLE)
        if cfg.qk_policy:
            self.pol_q = nn.Sequential(norm_cls(4 * d), nn.Linear(4 * d, d, bias=False))
            self.pol_km = nn.Sequential(norm_cls(d), nn.Linear(d, d, bias=False))
            self.pol_ks = nn.Sequential(norm_cls(d), nn.Linear(d, d, bias=False))
            self.pol_bm = nn.Parameter(torch.zeros(1))
            self.pol_bs = nn.Parameter(torch.zeros(1))
            self.move_head = None
            self.switch_head = None
            self.move_mlp = None
            self.switch_mlp = None
            self.policy_gate = None
        else:
            self.pol_q = self.pol_km = self.pol_ks = None
            self.pol_bm = self.pol_bs = None
            k_exp = int(cfg.policy_experts)
            k_out = k_exp if k_exp > 1 else 1
            p_hid = int(cfg.policy_hidden)
            self.move_head = nn.Sequential(norm_cls(d), nn.Linear(d, k_out))
            self.switch_head = nn.Sequential(norm_cls(d), nn.Linear(d, k_out))
            if p_hid > 0:
                self.move_mlp = nn.Sequential(
                    norm_cls(2 * d), nn.Linear(2 * d, p_hid), nn.GELU(),
                    nn.Linear(p_hid, p_hid), nn.GELU(), nn.Linear(p_hid, k_out),
                )
                self.switch_mlp = nn.Sequential(
                    norm_cls(2 * d), nn.Linear(2 * d, p_hid), nn.GELU(),
                    nn.Linear(p_hid, p_hid), nn.GELU(), nn.Linear(p_hid, k_out),
                )
            else:
                self.move_mlp = None
                self.switch_mlp = None
            if k_exp > 1:
                if p_hid > 0:
                    self.policy_gate = nn.Sequential(
                        norm_cls(d), nn.Linear(d, p_hid), nn.GELU(), nn.Linear(p_hid, k_exp),
                    )
                else:
                    self.policy_gate = nn.Sequential(norm_cls(d), nn.Linear(d, k_exp))
                nn.init.zeros_(self.policy_gate[-1].weight)
                nn.init.zeros_(self.policy_gate[-1].bias)
            else:
                self.policy_gate = None

        # v10/v11 Expected SARSA 9-slot action-value head Q(s, a) -> win prob logit in R
        if cfg.sarsa_q_head:
            q_hid = max(64, d // 2)
            q_in = (2 * d) if gp else d
            self.q_move = nn.Sequential(norm_cls(q_in), nn.Linear(q_in, q_hid), nn.SiLU(), nn.Linear(q_hid, 1))
            self.q_switch = nn.Sequential(norm_cls(q_in), nn.Linear(q_in, q_hid), nn.SiLU(), nn.Linear(q_hid, 1))
            if gp:
                # Zero-init dueling advantage layer so Q(s,a) starts calibrated to V(s) and learns pure A(s,a)
                nn.init.zeros_(self.q_move[-1].weight)
                nn.init.zeros_(self.q_move[-1].bias)
                nn.init.zeros_(self.q_switch[-1].weight)
                nn.init.zeros_(self.q_switch[-1].bias)
        else:
            self.q_move = None
            self.q_switch = None

        # Value head from global token (with configurable trunk gradient scaling)
        vlayers, vw = [norm_cls(d)], d
        for _ in range(cfg.value_layers):
            vlayers += [nn.Linear(vw, cfg.value_hidden), nn.GELU()]
            vw = cfg.value_hidden
        self.value_head = nn.Sequential(*vlayers, nn.Linear(vw, 3))
        self.value_trunk_scale = 1.0
        if cfg.mc_value_head:
            k_mc = max(1, int(cfg.mc_heads))

            def _make_mc_mlp():
                ml, mw = [norm_cls(d)], d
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
                        nn.Sequential(norm_cls(d), nn.Linear(d, p_hid), nn.GELU(), nn.Linear(p_hid, 3))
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
            self.oppact = nn.Sequential(norm_cls(d), nn.Linear(d, cfg.n_oppact))
        if cfg.katago_heads:
            self.katago_own = nn.Sequential(norm_cls(d), nn.Linear(d, 2))
            self.katago_opp = nn.Sequential(norm_cls(d), nn.Linear(d, 2))
            self.katago_margin = nn.Sequential(norm_cls(d), nn.Linear(d, 2))
        if cfg.belief_heads or cfg.belief_input:
            self.belief_species = nn.Sequential(norm_cls(d), nn.Linear(d, cfg.n_species))
            self.belief_moves = nn.Sequential(norm_cls(d), nn.Linear(d, cfg.n_moves))
        if cfg.belief_input:
            # Zero-init residual projections (named belief_* so Muon routes them to AdamW for smooth ramp-up from 0)
            self.belief_sp_in = nn.Linear(cfg.n_species, d)
            self.belief_mv_in = nn.Linear(cfg.n_moves, d)
            nn.init.zeros_(self.belief_sp_in.weight)
            nn.init.zeros_(self.belief_sp_in.bias)
            nn.init.zeros_(self.belief_mv_in.weight)
            nn.init.zeros_(self.belief_mv_in.bias)

    def policy_weight_stds(self) -> tuple[float, float]:
        """Scale factors for Item 7 persistent opponent parameter noise (works for both linear/MoLE and Q.K heads)."""
        if self.pol_q is not None:
            return 1.0, 1.0
        w_mv = float(self.move_head[1].weight.detach().float().std().clamp_min(1e-3))
        w_sw = float(self.switch_head[1].weight.detach().float().std().clamp_min(1e-3))
        return w_mv, w_sw

    def policy_logits_from_tokens(
        self,
        g_tok: torch.Tensor,
        move_toks: torch.Tensor,
        switch_toks: torch.Tensor,
        legal: torch.Tensor,
        return_gate: bool = False,
        policy_noise: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
        field_tok: torch.Tensor | None = None,
        own_act_tok: torch.Tensor | None = None,
        opp_act_tok: torch.Tensor | None = None,
    ):
        """Compute policy logits [B, 9] from final trunk tokens (global [B,d], 4 moves [B,4,d], 5 switches [B,5,d]).
        Optional `policy_noise = (dW_move [B,K,d], db_move [B,K], dW_switch [B,K,d], db_switch [B,K])` applies
        exact per-example weight/query perturbations (v9 item 7)."""
        if self.pol_q is not None:
            assert field_tok is not None and own_act_tok is not None and opp_act_tok is not None
            q = self.pol_q(torch.cat([g_tok, own_act_tok, opp_act_tok, field_tok], dim=-1)).float()  # [B, d]
            km = self.pol_km(move_toks).float()    # [B, 4, d]
            ks = self.pol_ks(switch_toks).float()  # [B, 5, d]
            scale = self.cfg.d ** -0.5
            if policy_noise is not None:
                dW_mv, db_mv, dW_sw, db_sw = policy_noise
                q_mv = q + dW_mv[:, 0].float()
                q_sw = q + dW_sw[:, 0].float()
                mv_l = (q_mv.unsqueeze(1) * km).sum(-1) * scale + self.pol_bm.float() + db_mv[:, 0:1].float()
                sw_l = (q_sw.unsqueeze(1) * ks).sum(-1) * scale + self.pol_bs.float() + db_sw[:, 0:1].float()
            else:
                mv_l = (q.unsqueeze(1) * km).sum(-1) * scale + self.pol_bm.float()
                sw_l = (q.unsqueeze(1) * ks).sum(-1) * scale + self.pol_bs.float()
            raw_logits = torch.cat([mv_l, sw_l], dim=-1)
            if self.cfg.softcap > 0.0:
                raw_logits = self.cfg.softcap * torch.tanh(raw_logits / self.cfg.softcap)
            mask_val = -1e9 if self.training else float("-inf")
            logits = raw_logits.masked_fill(legal == 0, mask_val)
            if return_gate:
                return logits, None
            return logits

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
            mask_val = -1e9 if self.training else float("-inf")
            logits = logits.masked_fill(legal == 0, mask_val)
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

    def has_sarsa_q(self) -> bool:
        return self.q_move is not None and self.q_switch is not None

    def sarsa_q_all(self, x: torch.Tensor) -> torch.Tensor:
        """Expected SARSA Q(s, a) win-probability logits [B, 9] for all 9 action slots from trunk tokens x."""
        assert self.q_move is not None and self.q_switch is not None, "sarsa_q_head is disabled in LoxiasConfig"
        g = x[:, 0:1]
        if self.cfg.gen1_priors:
            # Dueling Q(s, a) = logit(V_det(s)) + A_q(g_det, act_tok) so action differences never collapse to V(s)
            with torch.no_grad():
                vp = torch.softmax(self.value_head(x[:, 0]).float(), dim=-1)
                win_p = (vp[:, 0] + 0.5 * vp[:, 2]).clamp(1e-4, 1.0 - 1e-4)
                v_logit = torch.log(win_p / (1.0 - win_p))  # [B]
            gd = g.detach()
            am = self.q_move(torch.cat([gd.expand(-1, 4, -1), x[:, 2:6]], dim=-1)).squeeze(-1).float()
            asw = self.q_switch(torch.cat([gd.expand(-1, 5, -1), x[:, 7:12]], dim=-1)).squeeze(-1).float()
            return v_logit[:, None] + torch.cat([am, asw], dim=-1)
        qm = self.q_move(g + x[:, 2:6]).squeeze(-1)     # [B, 4]
        qs = self.q_switch(g + x[:, 7:12]).squeeze(-1)  # [B, 5]
        return torch.cat([qm, qs], dim=-1).float()

    def sarsa_q_taken(self, x: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """Expected SARSA Q(s, a_taken) win-probability logit [B] (static shape, 0 Dynamo graph breaks)."""
        q_all = self.sarsa_q_all(x)
        return q_all.gather(-1, action.long().unsqueeze(-1)).squeeze(-1)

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

    def _encode_tokens(self, ids: torch.Tensor, floats: torch.Tensor):
        """Build initial token sequence [B, N, d] and optional pairwise attention bias [B, H, N, N]."""
        i, f = split_ids(ids), split_floats(floats)
        b = ids.shape[0]
        dt = floats.dtype
        sp, mv, st = self.species, self.moves, self.status
        dm = f["damage"].unflatten(-1, (6, 6, 8)) if self.cfg.damage_matrix else None

        own_mv_ids = i["own_moves"]  # [B, 6, 4]
        opp_mv_ids = i["opp_moves"]  # [B, 6, 4]
        own_mv_emb = mv(own_mv_ids)  # [B, 6, 4, emb]
        opp_mv_emb = mv(opp_mv_ids)  # [B, 6, 4, emb]
        own_pp = f["own"][..., 6:10]  # [B, 6, 4]
        opp_extra = f["extra"][..., 12:48].unflatten(-1, (6, 6)) if self.cfg.extra_features else None
        opp_pp = opp_extra[..., 0:4] if opp_extra is not None else torch.zeros((b, 6, 4), dtype=dt, device=ids.device)

        own_mv_pres_b = own_mv_ids > 0
        opp_mv_pres_b = opp_mv_ids > 0
        own_alive_b = (i["own_species"] > 0) & (f["own"][..., 0] > 1e-6)
        opp_rev_b = f["opp"][..., 0] > 0.5
        opp_alive_rev_b = opp_rev_b & (f["opp"][..., 1] > 1e-6)
        gp = bool(self.cfg.gen1_priors)

        # True opponent active mask (in rnative.zig, opp slots are sorted by species, NOT active-first!)
        opp_act_b = opp_rev_b & (f["opp"][..., 2] > 0.5)
        opp_act_w = opp_act_b.to(dt)
        opp_act_norm = opp_act_w / opp_act_w.sum(dim=-1, keepdim=True).clamp_min(1.0)  # [B, 6]
        opp_bench_alive_b = opp_alive_rev_b & (~opp_act_b)

        if self.cfg.gen1_features:
            own_pp_zero = (own_mv_pres_b & (own_pp <= 1e-6)).to(dt)
            own_pp_low = (own_mv_pres_b & (own_pp > 1e-6) & (own_pp <= 0.13)).to(dt)
            opp_pp_zero = (opp_mv_pres_b & (opp_pp <= 1e-6)).to(dt)
            opp_pp_low = (opp_mv_pres_b & (opp_pp > 1e-6) & (opp_pp <= 0.13)).to(dt)
            if dm is not None:
                # 0-PP-masked effective damage: a move with 0 PP deals zero threat everywhere
                dm_own_eff = dm[..., :4] * (1.0 - own_pp_zero).unsqueeze(2)
                dm_opp_eff = dm[..., 4:8] * (1.0 - opp_pp_zero).unsqueeze(1)
                dm_eff = torch.cat([dm_own_eff, dm_opp_eff], dim=-1)
            else:
                dm_eff = None
        else:
            own_pp_zero = own_pp_low = opp_pp_zero = opp_pp_low = None
            dm_eff = dm

        # v11 static Gen 1 lookup tables: move metadata, species stats/crit, 6x6 speed matrix & K=16 Bayesian set priors
        if gp:
            own_sp_c = i["own_species"].clamp(0, self.cfg.n_species - 1)
            opp_sp_c = i["opp_species"].clamp(0, self.cfg.n_species - 1)
            own_mv_c = own_mv_ids.clamp(0, self.cfg.n_moves - 1)
            opp_mv_c = opp_mv_ids.clamp(0, self.cfg.n_moves - 1)
            own_sp_st = F.embedding(own_sp_c, self._g1_sp_stats).to(dt)  # [B, 6, 6]
            opp_sp_st = F.embedding(opp_sp_c, self._g1_sp_stats).to(dt)  # [B, 6, 6]
            own_mv_meta = F.embedding(own_mv_c, self._g1_mv_meta).to(dt) * own_mv_pres_b.to(dt).unsqueeze(-1)  # [B, 6, 4, 12]
            opp_mv_meta = F.embedding(opp_mv_c, self._g1_mv_meta).to(dt) * opp_mv_pres_b.to(dt).unsqueeze(-1)  # [B, 6, 4, 12]

            # 6x6 effective speed comparison matrix (accounting for paralysis /4 and boost stages)
            own_b_idx = (f["own"][..., 4].float() * 6.0).round().long().clamp(-6, 6) + 6
            opp_b_idx = (f["opp"][..., 5].float() * 6.0).round().long().clamp(-6, 6) + 6
            own_bm_spe = F.embedding(own_b_idx, self._g1_boost_mult.unsqueeze(-1)).squeeze(-1).to(dt)
            opp_bm_spe = F.embedding(opp_b_idx, self._g1_boost_mult.unsqueeze(-1)).squeeze(-1).to(dt)
            own_par_m = torch.where(i["own_status"] == 4, torch.full_like(own_bm_spe, 0.25), torch.ones_like(own_bm_spe))
            opp_par_m = torch.where(i["opp_status"] == 4, torch.full_like(opp_bm_spe, 0.25), torch.ones_like(opp_bm_spe))
            own_eff_spe = own_sp_st[..., 4] * own_bm_spe * own_par_m * own_alive_b.to(dt)       # [B, 6]
            opp_eff_spe = opp_sp_st[..., 4] * opp_bm_spe * opp_par_m * opp_alive_rev_b.to(dt)   # [B, 6]
            both_pair = (own_alive_b[:, :, None] & opp_alive_rev_b[:, None, :]).to(dt)          # [B, 6, 6]
            spe_diff = own_eff_spe[:, :, None] - opp_eff_spe[:, None, :]
            own_faster_mat = (spe_diff > 1e-4).to(dt) * both_pair
            spe_tie_mat = (spe_diff.abs() <= 1e-4).to(dt) * both_pair
            opp_faster_mat = (spe_diff < -1e-4).to(dt) * both_pair

            # Exact K=16 conditional Bayesian set posterior P(set k | opp_species, revealed_moves)
            k_sets = self._g1_sp_set_w.shape[1]
            opp_n_rev_mv = opp_mv_pres_b.to(dt).sum(dim=-1)  # [B, 6]
            is_ditto_rev = (opp_sp_c == 23) & (opp_n_rev_mv >= 1.0)
            opp_unrev_frac = torch.where(
                is_ditto_rev,
                torch.zeros_like(opp_n_rev_mv),
                ((4.0 - opp_n_rev_mv).clamp(0.0, 4.0) / 4.0) * opp_alive_rev_b.to(dt),
            )  # [B, 6]
            set_mvs = F.embedding(opp_sp_c, self._g1_sp_set_mvs.reshape(self.cfg.n_species, -1)).view(b, 6, k_sets, 4)
            set_w = F.embedding(opp_sp_c, self._g1_sp_set_w).to(dt)  # [B, 6, K]
            matches_r = (opp_mv_c[:, :, None, :, None] == set_mvs[:, :, :, None, :]).any(dim=-1) | (opp_mv_c[:, :, None, :] == 0)
            compat = matches_r.all(dim=-1).to(dt)                    # [B, 6, K]
            raw_post = set_w * compat
            post_sum = raw_post.sum(dim=-1, keepdim=True)
            post_w = torch.where(post_sum > 1e-6, raw_post / post_sum.clamp_min(1e-6), set_w)  # [B, 6, K]
            has_set_prior = (set_w.sum(dim=-1, keepdim=True) > 1e-6)

            set_roles = F.embedding(opp_sp_c, self._g1_sp_set_roles.reshape(self.cfg.n_species, -1)).view(b, 6, k_sets, 8).to(dt)
            cond_roles_k = (post_w.unsqueeze(-1) * set_roles).sum(dim=2)  # [B, 6, 8]
            marg_roles = F.embedding(opp_sp_c, self._g1_sp_roles).to(dt)
            cond_roles = torch.where(has_set_prior, cond_roles_k, marg_roles)

            pair_idx = opp_sp_c[:, None, :] * self.cfg.n_species + own_sp_c[:, :, None]         # [B, 6, 6]
            pair_th_raw = F.embedding(pair_idx, self._g1_pair_threat).to(dt)                    # [B, 6, 6, 2]
            set_dmg_pair = F.embedding(pair_idx, self._g1_sp_set_dmg).to(dt)                    # [B, 6, 6, K]
            cond_dmg_raw = (set_dmg_pair * post_w[:, None, :, :]).sum(dim=-1)                   # [B, 6, 6]
            cond_dmg_use = torch.where(has_set_prior[:, None, :, 0], cond_dmg_raw, pair_th_raw[..., 0])
            cond_pair_dmg_unrev = cond_dmg_use * opp_unrev_frac[:, None, :] * both_pair         # [B, 6, 6]
            pair_crit_unrev = pair_th_raw[..., 1] * opp_unrev_frac[:, None, :] * both_pair      # [B, 6, 6]
            pair_th_eff = torch.stack([cond_pair_dmg_unrev, pair_crit_unrev], dim=-1)           # [B, 6, 6, 2]

            # 6x6 1v1 trade race (hits-to-KO & wins_1v1_race) combining revealed + conditional unrevealed threats
            if dm_eff is not None:
                own_best_ij = dm_eff[..., :4].amax(dim=-1) * both_pair
                opp_best_ij = torch.maximum(dm_eff[..., 4:8].amax(dim=-1), cond_pair_dmg_unrev) * both_pair
            else:
                own_best_ij = torch.zeros((b, 6, 6), dtype=dt, device=ids.device)
                opp_best_ij = cond_pair_dmg_unrev
            own_inv_htk = (own_best_ij / f["opp"][..., 1][:, None, :].clamp_min(1e-3)).clamp(0.0, 2.0) * both_pair
            opp_inv_htk = (opp_best_ij / f["own"][..., 0][:, :, None].clamp_min(1e-3)).clamp(0.0, 2.0) * both_pair
            own_htk = torch.ceil(1.0 / own_inv_htk.clamp_min(0.1))
            opp_htk = torch.ceil(1.0 / opp_inv_htk.clamp_min(0.1))
            wins_1v1_mat = torch.where(
                own_htk < opp_htk,
                torch.ones_like(own_faster_mat),
                torch.where(own_htk > opp_htk, torch.zeros_like(own_faster_mat), own_faster_mat + 0.5 * spe_tie_mat),
            ) * both_pair
        else:
            own_sp_st = opp_sp_st = own_mv_meta = opp_mv_meta = None
            own_faster_mat = spe_tie_mat = opp_faster_mat = opp_unrev_frac = pair_th_eff = None
            cond_roles = own_best_ij = opp_best_ij = own_inv_htk = opp_inv_htk = wins_1v1_mat = None

        # Active move tokens [B, 4, d]
        act_mv_pp = own_pp[:, 0, :, None]  # [B, 4, 1]
        act_mv_pres = own_mv_pres_b[:, 0].to(dt)[..., None]  # [B, 4, 1]
        move_parts = [own_mv_emb[:, 0], act_mv_pp, act_mv_pres]
        if dm_eff is not None:
            if self.cfg.equivariant_roles:
                dm_act_all = dm_eff[:, 0, :, :4]  # [B, 6_opp, 4_mv]
                if gp:
                    dm_vs_act = (dm_act_all * opp_act_norm[:, :, None]).sum(dim=1).unsqueeze(-1)  # [B, 4, 1]
                    opp_b_m = opp_bench_alive_b.to(dt).unsqueeze(-1)                              # [B, 6, 1]
                    dm_bench = dm_act_all * opp_b_m
                else:
                    dm_vs_act = dm_act_all[:, 0, :].unsqueeze(-1)  # [B, 4, 1]
                    opp_b_m = opp_alive_rev_b[:, 1:6].to(dt).unsqueeze(-1)  # [B, 5, 1]
                    dm_bench = dm_act_all[:, 1:6, :] * opp_b_m              # [B, 5, 4]
                dm_b_max = dm_bench.amax(dim=1).unsqueeze(-1)               # [B, 4, 1]
                dm_b_mean = (dm_bench.sum(dim=1) / opp_b_m.sum(dim=1).clamp_min(1.0)).unsqueeze(-1)
                move_parts.extend([dm_vs_act, dm_b_max, dm_b_mean])
            else:
                move_parts.append(dm_eff[:, 0, :, :4].transpose(-2, -1))
        if self.cfg.gen1_features:
            if dm_eff is not None:
                if gp:
                    opp_act_hp = (f["opp"][..., 1] * opp_act_norm).sum(dim=1, keepdim=True).clamp_min(1e-3)
                    dmg_vs_act = (dm_eff[:, 0, :, :4] * opp_act_norm[:, :, None]).sum(dim=1)
                else:
                    opp_act_hp = f["opp"][:, 0, 1:2].clamp_min(1e-3)
                    dmg_vs_act = dm_eff[:, 0, 0, :4]
                ohko_act = (dmg_vs_act >= opp_act_hp).to(dt).unsqueeze(-1)
                two_hko_act = (2.0 * dmg_vs_act >= opp_act_hp).to(dt).unsqueeze(-1)
                breaks_50_act = (dmg_vs_act >= 0.50).to(dt).unsqueeze(-1)
                max_dmg_alive = (dm_eff[:, 0, :, :4] * opp_alive_rev_b.to(dt).unsqueeze(-1)).amax(dim=1).unsqueeze(-1)
            else:
                z4 = torch.zeros((b, 4, 1), dtype=dt, device=ids.device)
                opp_act_hp = torch.ones((b, 1), dtype=dt, device=ids.device)
                dmg_vs_act = torch.zeros((b, 4), dtype=dt, device=ids.device)
                ohko_act = two_hko_act = breaks_50_act = max_dmg_alive = z4
            move_parts.extend([
                own_pp_zero[:, 0, :, None], own_pp_low[:, 0, :, None],
                ohko_act, two_hko_act, breaks_50_act, max_dmg_alive,
            ])
        if gp:
            act_meta = own_mv_meta[:, 0]  # [B, 4, 12]
            act_mv_ex = F.embedding(own_mv_c[:, 0], self._g1_mv_extra).to(dt) * act_mv_pres  # [B, 4, 5]
            if dm_eff is not None:
                if not self.cfg.gen1_features:
                    opp_act_hp = (f["opp"][..., 1] * opp_act_norm).sum(dim=1, keepdim=True).clamp_min(1e-3)
                    dmg_vs_act = (dm_eff[:, 0, :, :4] * opp_act_norm[:, :, None]).sum(dim=1)
                min_dmg_act = 0.85 * dmg_vs_act
                guar_ohko = (min_dmg_act >= opp_act_hp).to(dt).unsqueeze(-1)
                guar_2hko = (2.0 * min_dmg_act >= opp_act_hp).to(dt).unsqueeze(-1)
                breaks_50_guar = (min_dmg_act > 0.50).to(dt).unsqueeze(-1)
                exp_acc_dmg = (dmg_vs_act * act_meta[..., 1]).unsqueeze(-1)
                hbeam_clean_ko = act_meta[..., 4:5] * guar_ohko
            else:
                z4 = torch.zeros((b, 4, 1), dtype=dt, device=ids.device)
                opp_act_hp = torch.ones((b, 1), dtype=dt, device=ids.device)
                dmg_vs_act = torch.zeros((b, 4), dtype=dt, device=ids.device)
                guar_ohko = guar_2hko = breaks_50_guar = exp_acc_dmg = hbeam_clean_ko = z4

            act_crit_base = own_sp_st[:, 0:1, 5:6]  # [B, 1, 1]
            mv_crit = (act_crit_base * (1.0 + 7.0 * act_meta[..., 9:10])).clamp_max(255.0 / 256.0) * act_mv_pres

            # Exact Gen 1 Level-200 Critical Hit max-roll damage (ignores boosts & Reflect/Light Screen!)
            opp_act_sp_id = (opp_sp_c.float() * opp_act_norm.float()).sum(dim=1).round().long().clamp(0, self.cfg.n_species - 1)
            opp_act_st = F.embedding(opp_act_sp_id, self._g1_sp_stats).to(dt)   # [B, 6]
            own_act_ty = F.embedding(own_sp_c[:, 0], self._g1_sp_types)         # [B, 2]
            opp_act_ty = F.embedding(opp_act_sp_id, self._g1_sp_types)          # [B, 2]
            mv_t_idx = act_mv_ex[..., 0].round().long().clamp(0, 14)            # [B, 4]
            e1 = F.embedding(mv_t_idx * 15 + opp_act_ty[:, 0:1], self._g1_type_chart.unsqueeze(-1)).squeeze(-1).to(dt)
            e2 = F.embedding(mv_t_idx * 15 + opp_act_ty[:, 1:2], self._g1_type_chart.unsqueeze(-1)).squeeze(-1).to(dt)
            eff_mv = torch.where(opp_act_ty[:, 0:1] == opp_act_ty[:, 1:2], e1, e1 * e2)
            stab_mv = torch.where((mv_t_idx == own_act_ty[:, 0:1]) | (mv_t_idx == own_act_ty[:, 1:2]),
                                  torch.full_like(eff_mv, 1.5), torch.ones_like(eff_mv))
            is_phys_mv = act_mv_ex[..., 1] > 0.5
            a_raw_atk = torch.where(is_phys_mv, own_sp_st[:, 0:1, 1], own_sp_st[:, 0:1, 3]) * 512.0
            d_raw_def = torch.where(is_phys_mv, opp_act_st[:, 2:3], opp_act_st[:, 3:4]) * 512.0
            d_raw_def = torch.where((act_meta[..., 3] > 0.5) & is_phys_mv, (d_raw_def * 0.5).clamp_min(1.0), d_raw_def.clamp_min(1.0))
            d_raw_hp = (opp_act_st[:, 0:1] * 512.0).clamp_min(1.0)
            bp_mv = act_meta[..., 0] * 200.0
            live_mv = (own_mv_pres_b[:, 0] & (own_pp[:, 0] > 1e-6) & (opp_act_w.sum(dim=1, keepdim=True) > 0.5)).to(dt)
            crit_calc = ((((82.0 * bp_mv * a_raw_atk / d_raw_def) / 50.0).clamp_max(997.0) + 2.0) * stab_mv * eff_mv / d_raw_hp).clamp(0.0, 1.5)
            crit_max_dmg = torch.where(bp_mv > 1.0, crit_calc, dmg_vs_act) * live_mv

            # Exact Gen 1 linear [217..255]/255 roll KO probabilities & total KO / 2HKO odds
            acc_mv = act_meta[..., 1]
            p_reg_ko = ((dmg_vs_act - opp_act_hp) / (0.15 * dmg_vs_act + 1e-6)).clamp(0.0, 1.0) * (dmg_vs_act > 1e-4).to(dt)
            p_crit_ko = ((crit_max_dmg - opp_act_hp) / (0.15 * crit_max_dmg + 1e-6)).clamp(0.0, 1.0) * (crit_max_dmg > 1e-4).to(dt)
            mc_f = mv_crit.squeeze(-1)
            p_total_ko = acc_mv * ((1.0 - mc_f) * p_reg_ko + mc_f * p_crit_ko)
            p_2hko = ((2.0 * dmg_vs_act - opp_act_hp) / (0.30 * dmg_vs_act + 1e-6)).clamp(0.0, 1.0) * acc_mv * acc_mv * (dmg_vs_act > 1e-4).to(dt)

            # Gen 1 status-immunity & clause-aware effective proc probabilities
            opp_act_has_st = ((i["opp_status"] > 0).to(dt) * opp_act_norm).sum(dim=1, keepdim=True)  # [B, 1]
            opp_act_nost = (1.0 - opp_act_has_st).clamp(0.0, 1.0) * (opp_act_w.sum(dim=1, keepdim=True) > 0.5).to(dt)
            opp_is_norm = ((opp_act_ty[:, 0:1] == 0) | (opp_act_ty[:, 1:2] == 0)).to(dt)
            opp_is_gnd = ((opp_act_ty[:, 0:1] == 4) | (opp_act_ty[:, 1:2] == 4)).to(dt)
            opp_is_gho = ((opp_act_ty[:, 0:1] == 7) | (opp_act_ty[:, 1:2] == 7)).to(dt)
            opp_is_fir = ((opp_act_ty[:, 0:1] == 8) | (opp_act_ty[:, 1:2] == 8)).to(dt)
            opp_is_ice = ((opp_act_ty[:, 0:1] == 13) | (opp_act_ty[:, 1:2] == 13)).to(dt)
            opp_slp_cl = f["extra"][:, 57:58] if self.cfg.extra_features else torch.zeros((b, 1), dtype=dt, device=ids.device)
            opp_frz_cl = f["extra"][:, 59:60] if self.cfg.extra_features else torch.zeros((b, 1), dtype=dt, device=ids.device)

            is_status_para = (bp_mv <= 1.0) & (act_mv_ex[..., 2] > 0.5)   # Thunder Wave / Stun Spore / Glare (hits Ground in Gen 1!)
            is_norm_para = (bp_mv > 1.0) & (mv_t_idx == 0) & (act_mv_ex[..., 2] > 0.05)  # Body Slam (blocked by Normal/Ghost!)
            is_elec_para = (bp_mv > 1.0) & (mv_t_idx == 11) & (act_mv_ex[..., 2] > 0.05) # Tbolt/Thunder (blocked by Ground!)
            can_para_m = torch.where(
                is_status_para,
                torch.ones_like(eff_mv),
                torch.where(is_norm_para, (1.0 - opp_is_norm) * (1.0 - opp_is_gho), torch.where(is_elec_para, 1.0 - opp_is_gnd, torch.ones_like(eff_mv))),
            )
            eff_para_p = acc_mv * act_mv_ex[..., 2] * can_para_m * opp_act_nost * live_mv
            eff_sleep_p = acc_mv * act_meta[..., 5] * (1.0 - opp_slp_cl) * opp_act_nost * live_mv
            eff_freeze_p = acc_mv * act_mv_ex[..., 3] * (1.0 - opp_frz_cl) * (1.0 - opp_is_ice) * opp_act_nost * live_mv
            eff_burn_p = acc_mv * act_mv_ex[..., 4] * (1.0 - opp_is_fir) * opp_act_nost * live_mv
            own_act_hp = f["own"][:, 0, 0:1]
            boom_val = act_meta[..., 3] * (1.0 - opp_is_gho) * p_total_ko * (opp_act_hp - own_act_hp + 0.5) * live_mv

            move_parts.extend([
                act_meta, guar_ohko, guar_2hko, breaks_50_guar, exp_acc_dmg, hbeam_clean_ko, mv_crit,
                crit_max_dmg.unsqueeze(-1), p_reg_ko.unsqueeze(-1), p_crit_ko.unsqueeze(-1),
                p_total_ko.unsqueeze(-1), p_2hko.unsqueeze(-1),
                eff_para_p.unsqueeze(-1), eff_sleep_p.unsqueeze(-1), eff_freeze_p.unsqueeze(-1),
                eff_burn_p.unsqueeze(-1), boom_val.unsqueeze(-1),
            ])
        move_t = self.move_in(torch.cat(move_parts, dim=-1))

        # Pairwise damage tensor (sorted per 4 moves when equivariant_roles=True for exact move-slot invariance)
        dm_for_mon = None
        if dm_eff is not None:
            if self.cfg.equivariant_roles:
                dm_own_s = torch.sort(dm_eff[..., :4], dim=-1, descending=True).values
                dm_opp_s = torch.sort(dm_eff[..., 4:8], dim=-1, descending=True).values
                dm_for_mon = torch.cat([dm_own_s, dm_opp_s], dim=-1)
            else:
                dm_for_mon = dm_eff

        # 6 own Pokemon tokens [B, 6, d]
        own_parts = [sp(i["own_species"]), f["own"][..., 0:1], st(i["own_status"]), f["own"][..., 1:2], f["own"][..., 2:6]]
        if self.cfg.equivariant_roles:
            mv_f = [own_mv_emb, own_pp.unsqueeze(-1)]
            if self.cfg.gen1_features:
                mv_f.extend([own_pp_zero.unsqueeze(-1), own_pp_low.unsqueeze(-1)])
            if gp:
                mv_f.append(own_mv_meta)
            mh = F.silu(self.own_mv_pool(torch.cat(mv_f, dim=-1)))
            pm_f = own_mv_pres_b.to(dt).unsqueeze(-1)
            mh_sum = (mh * pm_f).sum(dim=2)
            # Smooth self-gated max pool (strictly S_4-invariant; avoids Inductor amax backward NaNs on tied masks)
            mh_w = torch.sigmoid(mh.float()) * pm_f.float()
            mh_pool = ((mh.float() * mh_w).sum(dim=2) / mh_w.sum(dim=2).clamp_min(1e-4)).to(dt)
            own_parts.extend([mh_sum.to(dt), mh_pool])
            if dm_for_mon is not None:
                if gp:
                    dm_vs_oact = (dm_for_mon * opp_act_norm[:, None, :, None]).sum(dim=2)       # [B, 6, 8]
                    opp_bm = opp_bench_alive_b.to(dt)[:, None, :, None]                         # [B, 1, 6, 1]
                    dm_ob = dm_for_mon * opp_bm
                else:
                    dm_vs_oact = dm_for_mon[:, :, 0, :]
                    opp_bm = opp_alive_rev_b[:, 1:6].to(dt)[:, None, :, None]                   # [B, 1, 5, 1]
                    dm_ob = dm_for_mon[:, :, 1:6, :] * opp_bm
                own_parts.extend([
                    dm_vs_oact,
                    dm_ob.amax(dim=2),
                    dm_ob.sum(dim=2) / opp_bm.sum(dim=2).clamp_min(1.0),
                ])
        else:
            own_parts.append(torch.cat([own_mv_emb, own_pp.unsqueeze(-1)], dim=-1).flatten(-2))
            if dm_for_mon is not None:
                own_parts.append(dm_for_mon.flatten(-2))
        if self.cfg.extra_features:
            own_parts.append(f["extra"][..., 0:12].unflatten(-1, (6, 2)))
        if self.cfg.gen1_features:
            if not self.cfg.equivariant_roles:
                own_parts.extend([own_pp_zero, own_pp_low])
            own_pp_mean = (own_pp * own_mv_pres_b.to(dt)).sum(-1, keepdim=True) / own_mv_pres_b.to(dt).sum(-1, keepdim=True).clamp_min(1.0)
            if dm_eff is not None:
                own_has_atk = (dm_eff[..., :4].amax(dim=2) > 0.01).any(dim=-1, keepdim=True).to(dt)
                if gp:
                    own_max_vs_act = (dm_eff[..., :4] * opp_act_norm[:, None, :, None]).sum(dim=2).amax(dim=-1, keepdim=True)
                else:
                    own_max_vs_act = dm_eff[:, :, 0, :4].amax(dim=-1, keepdim=True)
            else:
                own_has_atk = (own_pp * own_mv_pres_b.to(dt) > 1e-6).any(dim=-1, keepdim=True).to(dt)
                own_max_vs_act = torch.zeros((b, 6, 1), dtype=dt, device=ids.device)
            own_parts.extend([own_has_atk, own_pp_mean, own_max_vs_act])
        if gp:
            own_is_rec = own_mv_meta[..., 2]  # [B, 6, 4]
            own_rec_pp = (own_pp * own_is_rec).sum(-1, keepdim=True) / own_is_rec.sum(-1, keepdim=True).clamp_min(1.0)
            own_outsp_act = ((own_faster_mat + 0.5 * spe_tie_mat) * opp_act_norm[:, None, :]).sum(dim=2, keepdim=True)
            opp_alive_cnt = opp_alive_rev_b.to(dt).sum(dim=1, keepdim=True).unsqueeze(-1).clamp_min(1.0)
            own_frac_outsp = (own_faster_mat + 0.5 * spe_tie_mat).sum(dim=2, keepdim=True) / opp_alive_cnt
            own_prior_in_act = (pair_th_eff * opp_act_norm[:, None, :, None]).sum(dim=2)  # [B, 6, 2]
            opp_best_vs_own_act = (opp_best_ij * opp_act_norm[:, None, :]).sum(dim=2, keepdim=True)  # [B, 6, 1]
            hits_taken_sw = torch.where(own_outsp_act > 0.5, torch.ones_like(own_outsp_act), torch.full_like(own_outsp_act, 2.0))
            own_safe_sw = (f["own"][..., 0:1] - opp_best_vs_own_act * hits_taken_sw).clamp(-1.0, 1.0) * own_alive_b.to(dt).unsqueeze(-1)
            own_wins_act = (wins_1v1_mat * opp_act_norm[:, None, :]).sum(dim=2, keepdim=True)
            own_walls_rec = ((own_rec_pp > 1e-6) & (opp_best_vs_own_act < 0.45) & own_alive_b.unsqueeze(-1)).to(dt)
            if self.cfg.extra_features:
                own_ex_slp = f["extra"][..., 0:12].unflatten(-1, (6, 2))
                own_slp_k = own_ex_slp[..., 0:1] * 7.0
                own_is_rst = own_ex_slp[..., 1:2] > 0.5
                own_p_wake = torch.where(
                    (i["own_status"] == 1).unsqueeze(-1),
                    torch.where(own_is_rst, (own_slp_k >= 0.9).to(dt), 1.0 / (7.0 - own_slp_k).clamp(1.0, 7.0)),
                    torch.zeros((b, 6, 1), dtype=dt, device=ids.device),
                )
            else:
                own_p_wake = torch.zeros((b, 6, 1), dtype=dt, device=ids.device)
            own_swp_ready = (own_alive_b & (i["own_status"] == 0) & (own_frac_outsp.squeeze(-1) >= 0.99)).to(dt).unsqueeze(-1)
            own_swp_ko = (((own_inv_htk >= 0.5) & (own_faster_mat > 0.5)).to(dt).sum(dim=2, keepdim=True) / opp_alive_cnt) * own_alive_b.to(dt).unsqueeze(-1)
            own_parts.extend([
                own_sp_st, own_rec_pp, own_outsp_act, own_frac_outsp, own_prior_in_act,
                own_safe_sw, own_wins_act, own_walls_rec, own_p_wake, own_swp_ready, own_swp_ko,
            ])
        own_t = self.own_in(torch.cat(own_parts, dim=-1))

        # 6 opponent Pokemon tokens [B, 6, d]
        opp_parts = [
            f["opp"][..., 0:1], sp(i["opp_species"]), f["opp"][..., 1:2], st(i["opp_status"]),
            f["opp"][..., 2:3], f["opp"][..., 3:7],
        ]
        if self.cfg.equivariant_roles:
            omv_f = [opp_mv_emb]
            if self.cfg.extra_features:
                omv_f.append(opp_pp.unsqueeze(-1))
            if self.cfg.gen1_features:
                omv_f.extend([opp_pp_zero.unsqueeze(-1), opp_pp_low.unsqueeze(-1)])
            if gp:
                omv_f.append(opp_mv_meta)
            omh = F.silu(self.opp_mv_pool(torch.cat(omv_f, dim=-1)))
            opm_f = opp_mv_pres_b.to(dt).unsqueeze(-1)
            omh_sum = (omh * opm_f).sum(dim=2)
            omh_w = torch.sigmoid(omh.float()) * opm_f.float()
            omh_pool = ((omh.float() * omh_w).sum(dim=2) / omh_w.sum(dim=2).clamp_min(1e-4)).to(dt)
            opp_parts.extend([omh_sum.to(dt), omh_pool])
            if dm_for_mon is not None:
                dm_t = dm_for_mon.transpose(-3, -2)  # [B, 6_opp, 6_own, 8]
                own_bm = own_alive_b[:, 1:6].to(dt)[:, None, :, None]  # [B, 1, 5, 1]
                dm_wb = dm_t[:, :, 1:6, :] * own_bm
                opp_parts.extend([
                    dm_t[:, :, 0, :],
                    dm_wb.amax(dim=2),
                    dm_wb.sum(dim=2) / own_bm.sum(dim=2).clamp_min(1.0),
                ])
            if opp_extra is not None:
                opp_parts.append(opp_extra[..., 4:6])
        else:
            opp_parts.append(opp_mv_emb.flatten(-2))
            if dm_for_mon is not None:
                opp_parts.append(dm_for_mon.transpose(-3, -2).flatten(-2))
            if opp_extra is not None:
                opp_parts.append(opp_extra)
        if self.cfg.gen1_features:
            if not self.cfg.equivariant_roles:
                opp_parts.extend([opp_pp_zero, opp_pp_low])
            opp_pp_mean = (opp_pp * opp_mv_pres_b.to(dt)).sum(-1, keepdim=True) / opp_mv_pres_b.to(dt).sum(-1, keepdim=True).clamp_min(1.0)
            if dm_eff is not None:
                opp_has_atk = (dm_eff[..., 4:8].amax(dim=1) > 0.01).any(dim=-1, keepdim=True).to(dt)
                opp_max_vs_act = dm_eff[:, 0, :, 4:8].amax(dim=-1, keepdim=True)
            else:
                opp_has_atk = (opp_pp * opp_mv_pres_b.to(dt) > 1e-6).any(dim=-1, keepdim=True).to(dt)
                opp_max_vs_act = torch.zeros((b, 6, 1), dtype=dt, device=ids.device)
            opp_parts.extend([opp_has_atk, opp_pp_mean, opp_max_vs_act])
        if gp:
            opp_is_rec = opp_mv_meta[..., 2]  # [B, 6, 4]
            opp_rec_pp = (opp_pp * opp_is_rec).sum(-1, keepdim=True) / opp_is_rec.sum(-1, keepdim=True).clamp_min(1.0)
            opp_outsp_act = (opp_faster_mat[:, 0, :] + 0.5 * spe_tie_mat[:, 0, :]).unsqueeze(-1)  # [B, 6, 1]
            own_alive_cnt = own_alive_b.to(dt).sum(dim=1, keepdim=True).unsqueeze(-1).clamp_min(1.0)
            opp_frac_outsp = (opp_faster_mat + 0.5 * spe_tie_mat).sum(dim=1, keepdim=True).transpose(1, 2) / own_alive_cnt
            opp_prior_act = pair_th_eff[:, 0, :, :]  # [B, 6, 2]
            # Exact Bayesian conditioned role threat: max(revealed live move role, unrev_frac * P(role | species, revealed))
            opp_mv_live = (opp_mv_pres_b & (opp_pp > 1e-6)).to(dt) if self.cfg.extra_features else opp_mv_pres_b.to(dt)
            om_live = opp_mv_meta * opp_mv_live.unsqueeze(-1)  # [B, 6, 4, 12]
            rev_roles = torch.stack([
                om_live[..., 3].amax(dim=2),                        # explosion
                om_live[..., 5].amax(dim=2),                        # sleep
                om_live[..., 6].amax(dim=2),                        # para
                om_live[..., 2].amax(dim=2),                        # recovery
                om_live[..., 7].amax(dim=2),                        # freeze
                om_live[..., 8].amax(dim=2),                        # trap
                (om_live[..., 10] < -0.5).to(dt).amax(dim=2),       # counter
                om_live[..., 11].amax(dim=2),                       # setup/screen
            ], dim=-1)  # [B, 6, 8]
            prior_roles = cond_roles * opp_unrev_frac.unsqueeze(-1)
            opp_role_threat = torch.maximum(rev_roles, prior_roles) * opp_alive_rev_b.to(dt).unsqueeze(-1)

            own_best_vs_opp = own_best_ij[:, 0, :].unsqueeze(-1)    # [B, 6, 1]
            opp_hits_sw = torch.where(opp_outsp_act > 0.5, torch.ones_like(opp_outsp_act), torch.full_like(opp_outsp_act, 2.0))
            opp_safe_sw = (f["opp"][..., 1:2] - own_best_vs_opp * opp_hits_sw).clamp(-1.0, 1.0) * opp_alive_rev_b.to(dt).unsqueeze(-1)
            opp_wins_act = (1.0 - wins_1v1_mat[:, 0, :]).unsqueeze(-1) * (own_alive_b[:, 0:1] & opp_alive_rev_b).to(dt).unsqueeze(-1)
            opp_walls_rec = (((opp_rec_pp > 1e-6) | (opp_role_threat[..., 3:4] > 0.5)) & (own_best_vs_opp < 0.45) & opp_alive_rev_b.unsqueeze(-1)).to(dt)
            if opp_extra is not None:
                opp_slp_k = opp_extra[..., 4:5] * 7.0
                opp_is_rst = opp_extra[..., 5:6] > 0.5
                opp_p_wake = torch.where(
                    (i["opp_status"] == 1).unsqueeze(-1),
                    torch.where(opp_is_rst, (opp_slp_k >= 0.9).to(dt), 1.0 / (7.0 - opp_slp_k).clamp(1.0, 7.0)),
                    torch.zeros((b, 6, 1), dtype=dt, device=ids.device),
                )
            else:
                opp_p_wake = torch.zeros((b, 6, 1), dtype=dt, device=ids.device)
            opp_swp_ready = (opp_alive_rev_b & (i["opp_status"] == 0) & (opp_frac_outsp.squeeze(-1) >= 0.99)).to(dt).unsqueeze(-1)
            opp_swp_ko = (((opp_inv_htk >= 0.5) & (opp_faster_mat > 0.5)).to(dt).sum(dim=1, keepdim=True).transpose(1, 2) / own_alive_cnt) * opp_alive_rev_b.to(dt).unsqueeze(-1)
            opp_parts.extend([
                opp_sp_st, opp_rec_pp, opp_unrev_frac.unsqueeze(-1),
                opp_outsp_act, opp_frac_outsp, opp_prior_act, opp_role_threat,
                opp_safe_sw, opp_wins_act, opp_walls_rec, opp_p_wake, opp_swp_ready, opp_swp_ko,
            ])
        opp_t = self.opp_in(torch.cat(opp_parts, dim=-1))

        # Field token [B, 1, d]
        field_parts = [f["field"]]
        if self.cfg.extra_features:
            field_parts.append(f["extra"][..., 48:63])
        if self.cfg.gen1_features:
            own_alive_f = own_alive_b.to(dt)
            own_mon_pp = (own_pp * own_mv_pres_b.to(dt)).sum(-1) / own_mv_pres_b.to(dt).sum(-1).clamp_min(1.0)
            own_alive_pp = ((own_mon_pp * own_alive_f).sum(-1, keepdim=True) / own_alive_f.sum(-1, keepdim=True).clamp_min(1.0))
            opp_ar_f = opp_alive_rev_b.to(dt)
            opp_mon_pp = (opp_pp * opp_mv_pres_b.to(dt)).sum(-1) / opp_mv_pres_b.to(dt).sum(-1).clamp_min(1.0)
            opp_rev_alive_pp = ((opp_mon_pp * opp_ar_f).sum(-1, keepdim=True) / opp_ar_f.sum(-1, keepdim=True).clamp_min(1.0))
            opp_rev_f = opp_rev_b.to(dt)
            opp_unrev_mv = (1.0 - (opp_mv_pres_b.to(dt).sum(-1) / 4.0) * opp_rev_f).sum(-1, keepdim=True) / 6.0
            own_alive_frac = own_alive_f.mean(dim=-1, keepdim=True)
            opp_fainted_f = (opp_rev_b & (f["opp"][..., 1] <= 1e-6)).to(dt)
            opp_alive_frac = (1.0 - opp_fainted_f).mean(dim=-1, keepdim=True)
            own_took_dmg = (-f["last"][:, 4:5]).clamp_min(0.0)
            opp_took_dmg = (-f["last"][:, 21:22]).clamp_min(0.0)
            field_parts.extend([
                own_alive_pp, opp_rev_alive_pp, opp_unrev_mv,
                own_alive_frac, opp_alive_frac, own_took_dmg, opp_took_dmg,
            ])
        if gp:
            own_tot_rec = ((own_pp * own_mv_meta[..., 2]).sum(dim=-1) * own_alive_b.to(dt)).sum(dim=-1, keepdim=True) / 4.0
            opp_tot_rec = ((opp_pp * opp_mv_meta[..., 2]).sum(dim=-1) * opp_alive_rev_b.to(dt)).sum(dim=-1, keepdim=True) / 4.0
            # Team-level unseen-slot role prior conditioned on revealed opp species (zeros tauros/chansey/snorlax once seen)
            opp_rev_f = opp_rev_b.to(dt)
            opp_unseen_frac = (1.0 - opp_rev_f.mean(dim=-1, keepdim=True)).clamp_min(0.0)
            co_per_mon = F.embedding(opp_sp_c, self._g1_sp_cooccur).to(dt) * opp_rev_f.unsqueeze(-1)  # [B, 6, 6]
            co_mean = co_per_mon.sum(dim=1) / opp_rev_f.sum(dim=1, keepdim=True).clamp_min(1.0)      # [B, 6]
            seen_tau = (opp_sp_c == 134).any(dim=-1, keepdim=True).to(dt)
            seen_cha = (opp_sp_c == 13).any(dim=-1, keepdim=True).to(dt)
            seen_lax = (opp_sp_c == 128).any(dim=-1, keepdim=True).to(dt)
            seen_mask = torch.cat([1.0 - seen_tau, 1.0 - seen_cha, 1.0 - seen_lax, torch.ones((b, 3), dtype=dt, device=ids.device)], dim=-1)
            unseen_prior = co_mean * seen_mask * opp_unseen_frac
            # Open Sleep Clause danger (ours un-slept + opp has live/unseen sleeper) & opportunity (opp un-slept + we have live sleeper)
            own_slp_cl = f["extra"][:, 56:57] if self.cfg.extra_features else torch.zeros((b, 1), dtype=dt, device=ids.device)
            opp_slp_cl_f = f["extra"][:, 57:58] if self.cfg.extra_features else torch.zeros((b, 1), dtype=dt, device=ids.device)
            opp_has_slp = torch.maximum(opp_role_threat[..., 1].amax(dim=1, keepdim=True), unseen_prior[:, 3:4])
            own_has_slp = (((own_mv_meta[..., 5] > 0.5) & (own_pp > 1e-6)).any(dim=-1) & own_alive_b).any(dim=-1, keepdim=True).to(dt)
            slp_danger = (1.0 - own_slp_cl) * opp_has_slp
            slp_opp = (1.0 - opp_slp_cl_f) * own_has_slp
            field_parts.extend([own_tot_rec, opp_tot_rec, unseen_prior, slp_danger, slp_opp])
        field_t = self.field_in(torch.cat(field_parts, dim=-1))[:, None, :]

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
        role_emb = F.embedding(self._role_idx, self.role_types) if self.role_types is not None else self.role
        x = torch.cat(tokens, dim=1) + role_emb

        attn_bias = None
        if self.pair_bias is not None and dm_for_mon is not None:
            if gp:
                pb_in = torch.cat([
                    dm_for_mon, pair_th_eff, own_faster_mat.unsqueeze(-1), spe_tie_mat.unsqueeze(-1),
                    own_inv_htk.unsqueeze(-1), opp_inv_htk.unsqueeze(-1), wins_1v1_mat.unsqueeze(-1),
                ], dim=-1)
            else:
                pb_in = dm_for_mon
            pb = self.pair_bias(pb_in).permute(0, 3, 1, 2)  # [B, H, 6, 6]
            attn_bias = pb.new_zeros(b, self.cfg.heads, self.n_tokens, self.n_tokens)
            attn_bias[:, :, 6:12, 12:18] = pb
            attn_bias[:, :, 12:18, 6:12] = pb.transpose(-2, -1)

        return i, x, attn_bias, opp_act_norm

    def _run_trunk(
        self,
        i: dict,
        x: torch.Tensor,
        attn_bias: torch.Tensor | None,
        belief_true: tuple[torch.Tensor, torch.Tensor] | None = None,
        belief_mix: torch.Tensor | float = 0.0,
        cls_only_last: bool = False,
    ):
        """Run transformer blocks (with optional closed-info belin feedback). If cls_only_last=True, returns (cls [B,d], mid_belief)."""
        b = x.shape[0]
        mid_belief = None
        if self.cfg.belief_input:
            split_idx = max(1, min(self.cfg.belief_layer, len(self.blocks) - 1))
            for block in self.blocks[:split_idx]:
                x = block(x, attn_bias)
            mid_sp_logits = self.belief_species(x[:, 0])        # [B, n_species]
            mid_mv_logits = self.belief_moves(x[:, 12:18])      # [B, 6, n_moves]
            mid_belief = (mid_sp_logits, mid_mv_logits)

            with torch.no_grad():
                opp_sp = i["opp_species"].clamp(0, self.cfg.n_species - 1)
                opp_mv = i["opp_moves"].clamp(0, self.cfg.n_moves - 1)
                rev_sp = torch.zeros((b, self.cfg.n_species), dtype=torch.float32, device=x.device)
                rev_sp.scatter_(1, opp_sp, (opp_sp > 0).float())
                rev_sp[:, 0] = 1.0
                any_unrev = (opp_sp == 0).any(dim=-1, keepdim=True).float()
                sp_use = torch.sigmoid(mid_sp_logits.detach().float()) * (1.0 - rev_sp) * any_unrev

                rev_mv = torch.zeros((b, 6, self.cfg.n_moves), dtype=torch.float32, device=x.device)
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

            sp_emb = self.belief_sp_in(sp_use.to(x.dtype))
            mv_emb = self.belief_mv_in(mv_use.to(x.dtype))
            g_tok = x[:, 0:1] + sp_emb.unsqueeze(1)
            opp_tok = x[:, 12:18] + unrev_slot * sp_emb.unsqueeze(1) + rev_slot * mv_emb
            if x.shape[1] > 18:
                x = torch.cat([g_tok, x[:, 1:12], opp_tok, x[:, 18:]], dim=1)
            else:
                x = torch.cat([g_tok, x[:, 1:12], opp_tok], dim=1)

            rem = self.blocks[split_idx:]
            if cls_only_last and len(rem) >= 1:
                for block in rem[:-1]:
                    x = block(x, attn_bias)
                return self.final_norm(rem[-1].forward_cls_only(x, attn_bias)), mid_belief
            for block in rem:
                x = block(x, attn_bias)
        else:
            if cls_only_last and len(self.blocks) >= 1:
                for block in self.blocks[:-1]:
                    x = block(x, attn_bias)
                return self.final_norm(self.blocks[-1].forward_cls_only(x, attn_bias)), mid_belief
            for block in self.blocks:
                x = block(x, attn_bias)
        return self.final_norm(x), mid_belief

    def forward_value(
        self,
        ids: torch.Tensor,
        floats: torch.Tensor,
        legal: torch.Tensor,
        include_mc: bool = False,
    ):
        """Fast value-only leaf evaluation using CLS-only final transformer layer (returns value [B,3] or (value, mc [B,K,3]))."""
        i, x, attn_bias, _ = self._encode_tokens(ids, floats)
        cls, _ = self._run_trunk(i, x, attn_bias, cls_only_last=True)
        vx = cls
        if self.value_trunk_scale != 1.0:
            vx = vx * self.value_trunk_scale + vx.detach() * (1.0 - self.value_trunk_scale)
        value = self.value_head(vx).float()
        if include_mc:
            mc = self.mc_value_from_global(cls) if self.has_mc_value() else value.unsqueeze(1)
            return value, mc
        return value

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
        value_only: bool = False,
        policy_noise: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ):
        """Stateless forward on a flat batch [B, ...] -> (policy logits [B, 9], value logits [B, 3][, tokens [B, N, d]])."""
        if value_only and not features and not return_belief and not policy_only:
            return None, self.forward_value(ids, floats, legal, include_mc=False)

        i, x, attn_bias, opp_act_norm = self._encode_tokens(ids, floats)
        x, mid_belief = self._run_trunk(i, x, attn_bias, belief_true=belief_true, belief_mix=belief_mix, cls_only_last=False)

        opp_act_tok = (x[:, 12:18] * opp_act_norm.to(x.dtype).unsqueeze(-1)).sum(dim=1) if self.cfg.gen1_priors else x[:, 12]
        logits = self.policy_logits_from_tokens(
            x[:, 0], x[:, 2:6], x[:, 7:12], legal,
            policy_noise=policy_noise,
            field_tok=x[:, 1], own_act_tok=x[:, 6], opp_act_tok=opp_act_tok,
        )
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
    return ("move_head.", "switch_head.", "move_mlp.", "switch_mlp.", "policy_gate.", "pol_q.", "pol_km.", "pol_ks.", "pol_bm", "pol_bs")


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
    row_w: torch.Tensor | None = None,
) -> torch.Tensor:
    """BCE belief loss from precomputed species/move logits and belief_targets()."""
    bs = F.binary_cross_entropy_with_logits(sp_logits.float(), bel_sp, reduction="none").mean(-1)
    bm = (F.binary_cross_entropy_with_logits(mv_logits.float(), bel_mv, reduction="none").mean(-1) * bel_slot).sum(-1) / bel_slot.sum(-1).clamp_min(1.0)
    per = bs + bm
    if row_w is not None:
        return (per * row_w.float()).mean()
    return per.mean()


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
