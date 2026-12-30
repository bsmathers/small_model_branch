"""v13 OakRby5Model: lean ~19.5M oak rby5-class stateless Gen 1 OU Transformer.

Combines oak's clean 18-token Pre-RMSNorm SwiGLU backbone, wider 64d embeddings, 2-layer P2 token MLPs,
non-dueling Expected SARSA Q-head, and full-trunk L6 3-class W/D/L value head with:
  - ALL verified v11/v12 Gen 1 physics (6x6 damage matrix, K=16 Bayesian set posterior, L200 crits,
    6x6 speed order, switch-in 1v1 races + max_dmg_before_faint, 2-hit safety, Hyper Beam KO-skip,
    log-stats, FLOATS=592 public reveal symmetry, 3x11 public ring buffer folded into [FIELD])
  - AlphaFold2-style 2D pair_bias on the 18x18 attention grid (~0.02M params, zero aux loss)
  - Strictly gradient-budgeted Dual PP head (pp_usage + pp_margin, aux_trunk_scale=0.10)
  - Detached (zero trunk grad) L6 belief_species / belief_moves heads for future search world sampling

Token layout (fixed N = 18, zero padding, strictly S_4 x S_5 x S_6 permutation-equivariant):
  0       [CLS]         learned readout token -> value_head [3], Q-head, pp_margin, detached belief_species
  1       [FIELD]       global field + clauses + PP summaries + last-turn + 3x11 public ring buffer
  2..5    our_moves     4 active move tokens (action slots 0..3) -> key_move, q_move, pp_usage
  6..11   our_mons      6 own Pokemon (slot 0 active w/ active_mlp overlay, 1..5 bench -> key_switch, q_switch)
  12..17  opp_mons      6 opponent Pokemon (species-sorted in rnative.zig; active gets masked active_mlp overlay)
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from gen1_tables import load_gen1_tables
from loxias_model import RMSNorm, grad_scale
from model import split_floats, split_ids

NEG_LOGIT = -1e4  # finite mask avoids nv26.08 TorchInductor bf16 backward NaNs on -inf


@dataclass
class OakRby5Config:
    arch: str = "oak_rby5"
    d: int = 512
    layers: int = 6
    heads: int = 8
    ff: int = 1024
    n_species: int = 152
    n_moves: int = 168
    n_status_buckets: int = 16  # 0..7 base statuses + 6..12 SLP_1..7 + 13..14 REST_1..2
    n_types: int = 16           # 0..14 Gen 1 types + 15 none
    emb: int = 64               # oak rby5 wider species/move embeddings
    status_emb: int = 16
    type_emb: int = 16
    moveset_out: int = 64
    role_std: float = 0.02
    rms_eps: float = 1e-6
    qk_norm: bool = True
    manual_attn: bool = True
    pair_bias: bool = True
    extra_obs_v2: bool = False  # True -> append exact raw PP/maxPP, exact pp==1, team PP stall margins & Gen 1 Counterable features
    status_fnt_fix: bool = False  # True -> put fnt (7) in dedicated status_emb[15] instead of colliding with SLP_2 (7)
    q_head: bool = True
    pp_aux: bool = True
    belief_head: bool = True    # strictly detached (0.00 trunk gradient)
    aux_trunk_scale: float = 0.10
    hist_gru_d: int = 0         # >0 (e.g. 128) -> small pre-trunk public-history GRU residual into [FIELD]
    post_mem_d: int = 0         # >0 (e.g. 256) -> v14 dedicated 19th post-trunk [MEM] token + GRU write
    bel_mem_only: bool = False  # True -> route belief head gradient directly into [MEM] while keeping trunk detached

    @property
    def total_hist_d(self) -> int:
        return int(self.hist_gru_d) + int(self.post_mem_d)


def _p2_mlp(in_dim: int, d: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(in_dim, d), nn.SiLU(), nn.Linear(d, d))


def _sort4_desc(x: torch.Tensor) -> torch.Tensor:
    """Optimal 5-comparator branchless sorting network for dim=-1 of size 4 (100% fusable by TorchInductor)."""
    a, b, c, d = x.unbind(-1)
    a1, b1 = torch.maximum(a, b), torch.minimum(a, b)
    c1, d1 = torch.maximum(c, d), torch.minimum(c, d)
    hi, c2 = torch.maximum(a1, c1), torch.minimum(a1, c1)
    b2, lo = torch.maximum(b1, d1), torch.minimum(b1, d1)
    m1, m2 = torch.maximum(c2, b2), torch.minimum(c2, b2)
    return torch.stack([hi, m1, m2, lo], dim=-1)


def _safe_policy_probs(logits: torch.Tensor, legal: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """NaN-safe log-softmax and probs for masked policy logits."""
    masked = logits.float().masked_fill(~legal, NEG_LOGIT)
    logp = F.log_softmax(masked, dim=-1)
    safe_logp = torch.where(legal, logp, torch.zeros_like(logp))
    p = torch.where(legal, safe_logp.exp(), torch.zeros_like(logp))
    return logp, safe_logp, p


def magnet_safe_logp(legal: torch.Tensor, kind: str = "attack_switch") -> torch.Tensor:
    """Magnet log-probs [B, 9] with 0.0 on illegal slots (exact oak rby5 formula)."""
    legal_f = legal.float()
    if kind == "uniform":
        p = legal_f / legal_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
    elif kind == "attack_switch":
        move = legal[:, :4]
        swap = legal[:, 4:]
        nm = move.float().sum(dim=-1, keepdim=True)
        ns = swap.float().sum(dim=-1, keepdim=True)
        groups = ((nm > 0).float() + (ns > 0).float()).clamp(min=1.0)
        pm = move.float() / nm.clamp(min=1.0)
        ps = swap.float() / ns.clamp(min=1.0)
        p = torch.cat([pm, ps], dim=-1) / groups
    else:
        raise ValueError(f"unknown magnet kind: {kind!r}")
    return torch.where(legal, torch.log(p.clamp(min=1e-30)), torch.zeros_like(p))


class OakSwiGLUBlock(nn.Module):
    """Pre-RMSNorm bias-free SwiGLU block with optional QK-Norm, manual Q@K^T + pair_bias, and fast last-layer paths."""

    def __init__(
        self,
        d: int,
        heads: int,
        ff: int,
        rms_eps: float = 1e-6,
        qk_norm: bool = True,
        manual_attn: bool = True,
    ):
        super().__init__()
        assert d % heads == 0, f"d={d} must be divisible by heads={heads}"
        self.heads = heads
        self.d_head = d // heads
        self.scale = self.d_head ** -0.5
        self.manual_attn = manual_attn
        self.norm1 = RMSNorm(d, eps=rms_eps)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.q_norm = RMSNorm(self.d_head, eps=rms_eps) if qk_norm else None
        self.k_norm = RMSNorm(self.d_head, eps=rms_eps) if qk_norm else None
        self.proj = nn.Linear(d, d, bias=False)
        self.norm2 = RMSNorm(d, eps=rms_eps)
        self.w12 = nn.Linear(d, 2 * ff, bias=False)
        self.w3 = nn.Linear(ff, d, bias=False)

    def _attn(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, attn_bias: torch.Tensor | None) -> torch.Tensor:
        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)
        bias = attn_bias if (attn_bias is None or attn_bias.dtype == q.dtype) else attn_bias.to(q.dtype)
        if self.manual_attn or q.device.type == "mps":
            att = torch.matmul(q, k.transpose(-2, -1)) * self.scale
            if bias is not None:
                att = att + bias
            return torch.matmul(torch.softmax(att.float(), dim=-1).to(v.dtype), v)
        return F.scaled_dot_product_attention(q, k, v, attn_mask=bias, is_causal=False)

    def forward(self, x: torch.Tensor, attn_bias: torch.Tensor | None = None) -> torch.Tensor:
        b, n, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(b, n, 3, self.heads, self.d_head).permute(2, 0, 3, 1, 4)
        a = self._attn(q, k, v, attn_bias)
        x = x + self.proj(a.transpose(1, 2).reshape(b, n, d))
        u, g = self.w12(self.norm2(x)).chunk(2, dim=-1)
        return x + self.w3(F.silu(u) * g)

    def forward_cls_only(self, x: torch.Tensor, attn_bias: torch.Tensor | None = None) -> torch.Tensor:
        """Exact oak fast path for value_only=True: computes only token 0 ([CLS]) in the final block."""
        b, n, d = x.shape
        h = self.norm1(x)
        q0 = F.linear(h[:, :1], self.qkv.weight[:d]).view(b, 1, self.heads, self.d_head).transpose(1, 2)
        k, v = F.linear(h, self.qkv.weight[d:]).chunk(2, dim=-1)
        k = k.view(b, n, self.heads, self.d_head).transpose(1, 2)
        v = v.view(b, n, self.heads, self.d_head).transpose(1, 2)
        b0 = attn_bias[:, :, :1, :] if attn_bias is not None else None
        a0 = self._attn(q0, k, v, b0)
        c = x[:, :1] + self.proj(a0.transpose(1, 2).reshape(b, 1, d))
        u, g = self.w12(self.norm2(c)).chunk(2, dim=-1)
        return (c + self.w3(F.silu(u) * g))[:, 0]

    def forward_policy_only(self, x: torch.Tensor, attn_bias: torch.Tensor | None = None) -> torch.Tensor:
        """Fast path for policy_only=True: skips token 0 ([CLS]) in the final block, computing tokens 1..17."""
        b, n, d = x.shape
        h = self.norm1(x)
        q = F.linear(h[:, 1:], self.qkv.weight[:d]).view(b, n - 1, self.heads, self.d_head).transpose(1, 2)
        k, v = F.linear(h, self.qkv.weight[d:]).chunk(2, dim=-1)
        k = k.view(b, n, self.heads, self.d_head).transpose(1, 2)
        v = v.view(b, n, self.heads, self.d_head).transpose(1, 2)
        bp = attn_bias[:, :, 1:, :] if attn_bias is not None else None
        ap = self._attn(q, k, v, bp)
        p = x[:, 1:] + self.proj(ap.transpose(1, 2).reshape(b, n - 1, d))
        u, g = self.w12(self.norm2(p)).chunk(2, dim=-1)
        return p + self.w3(F.silu(u) * g)


class OakRby5Model(nn.Module):
    """~19.5M oak rby5-class Gen 1 OU Transformer with full v11/v12 physics, pair_bias, Dual PP aux, and detached belief."""

    N_TOKENS = 18

    def __init__(self, cfg: OakRby5Config = OakRby5Config()):
        super().__init__()
        self.cfg = cfg
        d = cfg.d
        self.post_mem_d = int(getattr(cfg, "post_mem_d", 0))
        self.N_TOKENS = 19 if self.post_mem_d > 0 else 18
        self.inv_sqrt_d = d ** -0.5

        # Static Gen 1 lookup tables (move metadata, species stats/types/crit, K=16 canonical RBY OU set priors)
        g1 = load_gen1_tables()
        self.register_buffer("_g1_mv_meta", g1["mv_meta"], persistent=False)        # [168, 12]
        self.register_buffer("_g1_mv_extra", g1["mv_extra"], persistent=False)      # [168, 5]
        self.register_buffer("_g1_mv_maxpp", g1["mv_maxpp"], persistent=False)      # [168]
        self.register_buffer("_g1_mv_counterable", g1["mv_counterable"], persistent=False)  # [168]
        self.register_buffer("_g1_sp_stats", g1["sp_stats"], persistent=False)      # [152, 6]
        self.register_buffer("_g1_sp_types", g1["sp_types"], persistent=False)      # [152, 2]
        self.register_buffer("_g1_type_chart", g1["type_chart"].reshape(-1), persistent=False)  # [225]
        self.register_buffer("_g1_sp_roles", g1["sp_roles"], persistent=False)      # [152, 8]
        self.register_buffer("_g1_sp_cooccur", g1["sp_cooccur"], persistent=False)  # [152, 6]
        self.register_buffer("_g1_pair_threat", g1["pair_threat"].reshape(-1, 2), persistent=False)  # [23104, 2]
        self.register_buffer("_g1_sp_set_mvs", g1["sp_set_mvs"], persistent=False)    # [152, K, 4]
        self.register_buffer("_g1_sp_set_w", g1["sp_set_w"], persistent=False)        # [152, K]
        self.register_buffer("_g1_sp_set_roles", g1["sp_set_roles"], persistent=False)  # [152, K, 8]
        self.register_buffer(
            "_g1_sp_set_dmg",
            g1["sp_set_dmg"].permute(0, 2, 1).contiguous().reshape(-1, g1["sp_set_w"].shape[1]),
            persistent=False,
        )  # [23104, K]
        self.register_buffer(
            "_g1_boost_mult",
            torch.tensor([0.25, 0.28, 0.33, 0.40, 0.50, 0.66, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0], dtype=torch.float32),
            persistent=False,
        )

        # Shared oak-width embedding tables
        self.species_emb = nn.Embedding(cfg.n_species, cfg.emb)
        self.move_emb = nn.Embedding(cfg.n_moves, cfg.emb)
        self.status_emb = nn.Embedding(cfg.n_status_buckets, cfg.status_emb)
        self.type_emb = nn.Embedding(cfg.n_types, cfg.type_emb)

        # Shared oak-style 4-move set encoder (move_emb + pp_is_0/1/ratio/raw + revealed + 12 mv_meta = emb + 17; +3 raw PP in v2)
        v2 = bool(cfg.extra_obs_v2)
        self.moveset_proj = nn.Linear(cfg.emb + 17 + (3 if v2 else 0), cfg.moveset_out)

        # Exact input dimensions (verified by unit tests; v2 appends exact raw PP + Counterable cols at the END for clean warm-start)
        # [FIELD]: 2*move_emb + 2*species_emb + 2*status_emb + 34 last + 34 ring + 39 field + 15 extra + 7 gen1 + 10 gp + 7 v12 (+10 v2)
        field_in_d = 2 * cfg.emb + 2 * cfg.emb + 2 * cfg.status_emb + 34 + 34 + 39 + 15 + 7 + 10 + 7 + (10 if v2 else 0)
        # our_moves[0..3]: move_emb + type_emb + 5 pp/pres/legal/rev + 3 dm + 6 gen1 + 28 gp + 7 v12 (+5 v2)
        move_in_d = cfg.emb + cfg.type_emb + 5 + 3 + 6 + 28 + 7 + (5 if v2 else 0)
        # our_mons[0..5]: species_emb + status_emb + 2*type_emb + 2*moveset_out + 6 own_base + 24 dm + 2 extra + 3 gen1 + 17 gp + 22 v12 (+5 v2)
        own_mon_d = cfg.emb + cfg.status_emb + 2 * cfg.type_emb + 2 * cfg.moveset_out + 6 + 24 + 2 + 3 + 17 + 22 + (5 if v2 else 0)
        # opp_mons[0..5]: species_emb + status_emb + 2*type_emb + 2*moveset_out + 7 opp_base + 24 dm + 2 extra + 3 gen1 + 26 gp + 9 v12 (+5 v2)
        opp_mon_d = cfg.emb + cfg.status_emb + 2 * cfg.type_emb + 2 * cfg.moveset_out + 7 + 24 + 2 + 3 + 26 + 9 + (5 if v2 else 0)
        # Shared active overlay (both active mons): 4 boosts + 2 sleep/rest + 1 hp + 1 is_par + 1 is_slp + 1 is_frz + 6 sp_stats + 6 log_stats + 1 active_flag = 23
        active_in_d = 23

        # Per-token 2-layer P2 projections (oak rby5 style)
        self.field_mlp = _p2_mlp(field_in_d, d)
        self.move_mlp = _p2_mlp(move_in_d, d)
        self.own_mon_mlp = _p2_mlp(own_mon_d, d)
        self.opp_mon_mlp = _p2_mlp(opp_mon_d, d)
        self.active_mlp = _p2_mlp(active_in_d, d)

        # Equivariant role embeddings (6 distinct roles across 18 tokens -> exact S_4 x S_5 x S_6 symmetry)
        self.cls_token = nn.Parameter(torch.randn(d) * cfg.role_std)
        self.role_field = nn.Parameter(torch.randn(d) * cfg.role_std)
        self.role_our_move = nn.Parameter(torch.randn(d) * cfg.role_std)
        self.role_our_active = nn.Parameter(torch.randn(d) * cfg.role_std)
        self.role_our_bench = nn.Parameter(torch.randn(d) * cfg.role_std)
        self.role_opp_active = nn.Parameter(torch.randn(d) * cfg.role_std)
        self.role_opp_bench = nn.Parameter(torch.randn(d) * cfg.role_std)

        # 2D pairwise matchup bias [6, 6, 20] -> [H, 6, 6] injected into 18x18 attention
        self.pair_bias = nn.Linear(20, cfg.heads) if cfg.pair_bias else None

        # Optional small recurrent history GRU (pure public board+active summary -> residual into [FIELD], keeps N=18)
        if cfg.hist_gru_d > 0:
            hd = int(cfg.hist_gru_d)
            self.hist_in_proj = nn.Linear(d, hd)
            self.hist_gru = nn.GRU(hd, hd, batch_first=True)
            self.hist_norm = RMSNorm(hd, eps=cfg.rms_eps)
            self.hist_out_proj = nn.Linear(hd, d)
            nn.init.normal_(self.hist_out_proj.weight, std=0.01)
            nn.init.zeros_(self.hist_out_proj.bias)
        else:
            self.hist_in_proj = self.hist_gru = self.hist_norm = self.hist_out_proj = None

        # Optional v14 dedicated 19th post-trunk [MEM] token (zero-shock warm-start via mem_attn_bias=-6.0)
        if self.post_mem_d > 0:
            pm = self.post_mem_d
            self.mem_in_norm = RMSNorm(pm, eps=cfg.rms_eps)
            self.mem_in_proj = nn.Linear(pm, d)
            nn.init.normal_(self.mem_in_proj.weight, std=0.02)
            nn.init.zeros_(self.mem_in_proj.bias)
            self.role_mem = nn.Parameter(torch.randn(d) * cfg.role_std)
            self.mem_attn_bias = nn.Parameter(torch.full((cfg.heads,), -6.0))
            self.mem_write_proj = nn.Linear(d, pm)
            self.mem_gru = nn.GRUCell(pm, pm)
        else:
            self.mem_in_norm = self.mem_in_proj = self.role_mem = None
            self.mem_attn_bias = self.mem_write_proj = self.mem_gru = None

        # 6-layer bidirectional Pre-RMSNorm SwiGLU trunk (oak rby5 exact geometry)
        self.blocks = nn.ModuleList(
            OakSwiGLUBlock(d, cfg.heads, cfg.ff, cfg.rms_eps, qk_norm=cfg.qk_norm, manual_attn=cfg.manual_attn)
            for _ in range(cfg.layers)
        )
        self.final_norm = RMSNorm(d, eps=cfg.rms_eps)

        # 1. Value head: plain Linear(d, 3) (win, loss, draw) on final L6 [CLS]
        self.value_head = nn.Linear(d, 3)

        # 2. Policy head: exact oak Q.K over [our_active, opp_active, field]
        self.policy_q = nn.Linear(3 * d, d, bias=False)
        self.key_move = nn.Linear(d, d, bias=False)
        self.key_switch = nn.Linear(d, d, bias=False)

        # 3. Expected SARSA Q-head: exact oak non-dueling 2-layer MLP on cls + action_tok
        if cfg.q_head:
            d_q = d // 2
            self.q_move = nn.Sequential(nn.Linear(d, d_q), nn.SiLU(), nn.Linear(d_q, 1))
            self.q_switch = nn.Sequential(nn.Linear(d, d_q), nn.SiLU(), nn.Linear(d_q, 1))
        else:
            self.q_move = self.q_switch = None

        # 4. Budgeted Dual PP aux head (training-only, capped at aux_trunk_scale=0.10)
        if cfg.pp_aux:
            self.pp_usage_head = nn.Linear(d, 2)   # per active move: [pp_used_frac, p_hits_0_pp]
            self.pp_margin_head = nn.Linear(d, 3)  # [rec_pp_margin, p_struggle, p_low_pp]
        else:
            self.pp_usage_head = self.pp_margin_head = None

        # 5. L6 belief head (trunk strictly detached; with bel_mem_only=True routes gradient into [MEM] token)
        if cfg.belief_head:
            self.belief_species = nn.Linear(d, cfg.n_species)
            self.belief_moves = nn.Linear(d, cfg.n_moves)
            self.mem_bel_proj = nn.Linear(d, d) if (self.post_mem_d > 0 and getattr(cfg, "bel_mem_only", False)) else None
        else:
            self.belief_species = self.belief_moves = self.mem_bel_proj = None

    def _status_15(self, st_id: torch.Tensor, slp_frac: torch.Tensor, is_rest_f: torch.Tensor) -> torch.Tensor:
        """Map libpkrl status (0..7) + extra sleep/Rest durations into oak's 15-bucket Gen 1 status embedding."""
        st_c = st_id.clamp(0, 7)
        # Toxic (6) is identical to Poison (5) in Gen 1 status_emb; never let 6 collide with SLP_1 (6)!
        st_c = torch.where(st_c == 6, torch.full_like(st_c, 5), st_c)
        if getattr(self.cfg, "status_fnt_fix", False):
            st_c = torch.where(st_c == 7, torch.full_like(st_c, 15), st_c)
        slp_k = (slp_frac.float() * 7.0).round().long().clamp(0, 6)
        is_slp = st_c == 1
        is_rst = is_rest_f > 0.5
        rest_b = torch.where(slp_k >= 1, torch.full_like(st_c, 14), torch.full_like(st_c, 13))
        slp_b = 6 + slp_k  # 6..12 = SLP_1..SLP_7
        return torch.where(is_slp, torch.where(is_rst, rest_b, slp_b), st_c)

    def _encode_moveset(
        self,
        mv_ids: torch.Tensor,
        mv_pp: torch.Tensor,
        mv_pres: torch.Tensor,
        mv_rev: torch.Tensor,
        mv_meta: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Permutation-invariant 4-move set encoder -> (sum_pool [..., 64], gated_pool [..., 64])."""
        dt = mv_pp.dtype
        pres_f = mv_pres.to(dt)
        pp_is_0 = (mv_pres & (mv_pp <= 1e-6)).to(dt)
        pp_is_1 = (mv_pres & (mv_pp > 1e-6) & (mv_pp <= 0.13)).to(dt)
        parts = [
            self.move_emb(mv_ids.clamp(0, self.cfg.n_moves - 1)).to(dt),
            pp_is_0.unsqueeze(-1),
            pp_is_1.unsqueeze(-1),
            mv_pp.unsqueeze(-1),          # uncapped ratio (preserves Wrap PP underflow)
            (mv_pp * 0.5).unsqueeze(-1),  # scaled raw-ish proxy
            mv_rev.unsqueeze(-1),
            mv_meta,
        ]
        if self.cfg.extra_obs_v2:
            mx = F.embedding(mv_ids.clamp(0, self.cfg.n_moves - 1), self._g1_mv_maxpp.unsqueeze(-1)).squeeze(-1).to(dt)
            raw_pp = mv_pp * mx
            ex_pp1 = (mv_pres & (mx > 0.0) & (raw_pp >= 0.5) & (raw_pp < 1.5)).to(dt)
            parts.extend([(raw_pp / 64.0).unsqueeze(-1), (mx / 64.0).unsqueeze(-1), ex_pp1.unsqueeze(-1)])
        x = torch.cat(parts, dim=-1)
        h = F.silu(self.moveset_proj(x))
        pf = pres_f.unsqueeze(-1)
        h_sum = (h * pf).sum(dim=-2)
        # Smooth self-gated max-like pool (S_4-invariant, Inductor bf16 NaN-safe)
        hw = torch.sigmoid(h.float()) * pf.float()
        h_gate = ((h.float() * hw).sum(dim=-2) / hw.sum(dim=-2).clamp_min(1e-4)).to(dt)
        return h_sum, h_gate

    def _encode_tokens(
        self,
        ids: torch.Tensor,
        floats: torch.Tensor,
        legal_u8: torch.Tensor,
        *,
        h_in: torch.Tensor | None = None,
        seq_len: int = 1,
    ):
        """Build 18-token representation [B, 18, d] + optional 2D pair_bias + opp_act_norm + optional new GRU h."""
        i, f = split_ids(ids), split_floats(floats)
        b = ids.shape[0]
        dt = floats.dtype
        dev = ids.device

        dm = f["damage"].unflatten(-1, (6, 6, 8))
        own_mv_ids = i["own_moves"]  # [B, 6, 4]
        opp_mv_ids = i["opp_moves"]  # [B, 6, 4]
        own_sp_c = i["own_species"].clamp(0, self.cfg.n_species - 1)
        opp_sp_c = i["opp_species"].clamp(0, self.cfg.n_species - 1)
        own_mv_c = own_mv_ids.clamp(0, self.cfg.n_moves - 1)
        opp_mv_c = opp_mv_ids.clamp(0, self.cfg.n_moves - 1)

        own_pp = f["own"][..., 6:10]                                # [B, 6, 4]
        own_ex_slp = f["extra"][..., 0:12].unflatten(-1, (6, 2))    # [B, 6, 2]
        opp_extra = f["extra"][..., 12:48].unflatten(-1, (6, 6))    # [B, 6, 6]
        opp_pp = opp_extra[..., 0:4]                                # [B, 6, 4]
        v12_raw = f["v12"]                                          # [B, 66]
        own_rev_mon = v12_raw[:, 0:6]                               # [B, 6]
        own_rev_mv = v12_raw[:, 6:30].view(b, 6, 4)                 # [B, 6, 4]

        own_mv_pres_b = own_mv_ids > 0
        opp_mv_pres_b = opp_mv_ids > 0
        own_alive_b = (i["own_species"] > 0) & (f["own"][..., 0] > 1e-6)
        opp_rev_b = f["opp"][..., 0] > 0.5
        opp_alive_rev_b = opp_rev_b & (f["opp"][..., 1] > 1e-6)

        # True opponent active mask (rnative.zig sorts opp slots by species, NOT active-first)
        opp_act_b = opp_rev_b & (f["opp"][..., 2] > 0.5)
        opp_act_w = opp_act_b.to(dt)
        opp_act_norm = opp_act_w / opp_act_w.sum(dim=-1, keepdim=True).clamp_min(1.0)
        opp_bench_alive_b = opp_alive_rev_b & (~opp_act_b)

        own_pp_zero = (own_mv_pres_b & (own_pp <= 1e-6)).to(dt)
        own_pp_low = (own_mv_pres_b & (own_pp > 1e-6) & (own_pp <= 0.13)).to(dt)
        opp_pp_zero = (opp_mv_pres_b & (opp_pp <= 1e-6)).to(dt)
        opp_pp_low = (opp_mv_pres_b & (opp_pp > 1e-6) & (opp_pp <= 0.13)).to(dt)

        # 0-PP-masked damage matrix + S_4-sorted per-mon damage matrix (branchless 5-comparator sort4, zero CUB graph break!)
        dm_own_eff = dm[..., :4] * (1.0 - own_pp_zero).unsqueeze(2)
        dm_opp_eff = dm[..., 4:8] * (1.0 - opp_pp_zero).unsqueeze(1)
        dm_eff = torch.cat([dm_own_eff, dm_opp_eff], dim=-1)
        dm_for_mon = torch.cat([
            _sort4_desc(dm_own_eff),
            _sort4_desc(dm_opp_eff),
        ], dim=-1)

        # Static Gen 1 physics & K=16 Bayesian set posterior
        own_sp_st = F.embedding(own_sp_c, self._g1_sp_stats).to(dt)
        opp_sp_st = F.embedding(opp_sp_c, self._g1_sp_stats).to(dt)
        own_sp_ty = F.embedding(own_sp_c, self._g1_sp_types).clamp(0, self.cfg.n_types - 1)
        opp_sp_ty = F.embedding(opp_sp_c, self._g1_sp_types).clamp(0, self.cfg.n_types - 1)
        own_mv_meta = F.embedding(own_mv_c, self._g1_mv_meta).to(dt) * own_mv_pres_b.to(dt).unsqueeze(-1)
        opp_mv_meta = F.embedding(opp_mv_c, self._g1_mv_meta).to(dt) * opp_mv_pres_b.to(dt).unsqueeze(-1)
        # Exact raw PP & Gen 1 Counterable quantities (used when extra_obs_v2=True)
        if self.cfg.extra_obs_v2:
            own_mx_pp = F.embedding(own_mv_c, self._g1_mv_maxpp.unsqueeze(-1)).squeeze(-1).to(dt) * own_mv_pres_b.to(dt)
            opp_mx_pp = F.embedding(opp_mv_c, self._g1_mv_maxpp.unsqueeze(-1)).squeeze(-1).to(dt) * opp_mv_pres_b.to(dt)
            own_raw_pp = own_pp * own_mx_pp
            opp_raw_pp = opp_pp * opp_mx_pp
            own_ex_pp1 = (own_mv_pres_b & (own_mx_pp > 0.0) & (own_raw_pp >= 0.5) & (own_raw_pp < 1.5)).to(dt)
            opp_ex_pp1 = (opp_mv_pres_b & (opp_mx_pp > 0.0) & (opp_raw_pp >= 0.5) & (opp_raw_pp < 1.5)).to(dt)
            li_v2 = i["last"]
            own_last_ctr = F.embedding(li_v2[:, 0].clamp(0, self.cfg.n_moves - 1), self._g1_mv_counterable.unsqueeze(-1)).to(dt)  # [B, 1]
            opp_last_ctr = F.embedding(li_v2[:, 1].clamp(0, self.cfg.n_moves - 1), self._g1_mv_counterable.unsqueeze(-1)).to(dt)  # [B, 1]
            own_took_dmg_v2 = (-f["last"][:, 4:5]).clamp_min(0.0)
            opp_took_dmg_v2 = (-f["last"][:, 21:22]).clamp_min(0.0)
            own_is_ctr_mv = (own_mv_meta[..., 10] < -0.5) & own_mv_pres_b  # prio == -1.0 is Counter
            opp_is_ctr_mv = (opp_mv_meta[..., 10] < -0.5) & opp_mv_pres_b

        # 6x6 effective speed order (boosts + para /4)
        own_b_idx = (f["own"][..., 4].float() * 6.0).round().long().clamp(-6, 6) + 6
        opp_b_idx = (f["opp"][..., 5].float() * 6.0).round().long().clamp(-6, 6) + 6
        own_bm_spe = F.embedding(own_b_idx, self._g1_boost_mult.unsqueeze(-1)).squeeze(-1).to(dt)
        opp_bm_spe = F.embedding(opp_b_idx, self._g1_boost_mult.unsqueeze(-1)).squeeze(-1).to(dt)
        own_par_m = torch.where(i["own_status"] == 4, torch.full_like(own_bm_spe, 0.25), torch.ones_like(own_bm_spe))
        opp_par_m = torch.where(i["opp_status"] == 4, torch.full_like(opp_bm_spe, 0.25), torch.ones_like(opp_bm_spe))
        own_eff_spe = own_sp_st[..., 4] * own_bm_spe * own_par_m * own_alive_b.to(dt)
        opp_eff_spe = opp_sp_st[..., 4] * opp_bm_spe * opp_par_m * opp_alive_rev_b.to(dt)
        both_pair = (own_alive_b[:, :, None] & opp_alive_rev_b[:, None, :]).to(dt)
        spe_diff = own_eff_spe[:, :, None] - opp_eff_spe[:, None, :]
        own_faster_mat = (spe_diff > 1e-4).to(dt) * both_pair
        spe_tie_mat = (spe_diff.abs() <= 1e-4).to(dt) * both_pair
        opp_faster_mat = (spe_diff < -1e-4).to(dt) * both_pair

        # Exact K=16 conditional Bayesian set posterior
        k_sets = self._g1_sp_set_w.shape[1]
        opp_n_rev_mv = opp_mv_pres_b.to(dt).sum(dim=-1)
        is_ditto_rev = (opp_sp_c == 23) & (opp_n_rev_mv >= 1.0)
        opp_unrev_frac = torch.where(
            is_ditto_rev,
            torch.zeros_like(opp_n_rev_mv),
            ((4.0 - opp_n_rev_mv).clamp(0.0, 4.0) / 4.0) * opp_alive_rev_b.to(dt),
        )
        set_mvs = F.embedding(opp_sp_c, self._g1_sp_set_mvs.reshape(self.cfg.n_species, -1)).view(b, 6, k_sets, 4)
        set_w = F.embedding(opp_sp_c, self._g1_sp_set_w).to(dt)
        matches_r = (opp_mv_c[:, :, None, :, None] == set_mvs[:, :, :, None, :]).any(dim=-1) | (opp_mv_c[:, :, None, :] == 0)
        compat = matches_r.all(dim=-1).to(dt)
        raw_post = set_w * compat
        post_sum = raw_post.sum(dim=-1, keepdim=True)
        post_w = torch.where(post_sum > 1e-6, raw_post / post_sum.clamp_min(1e-6), set_w)
        has_set_prior = set_w.sum(dim=-1, keepdim=True) > 1e-6

        set_roles = F.embedding(opp_sp_c, self._g1_sp_set_roles.reshape(self.cfg.n_species, -1)).view(b, 6, k_sets, 8).to(dt)
        cond_roles = torch.where(has_set_prior, (post_w.unsqueeze(-1) * set_roles).sum(dim=2), F.embedding(opp_sp_c, self._g1_sp_roles).to(dt))

        pair_idx = opp_sp_c[:, None, :] * self.cfg.n_species + own_sp_c[:, :, None]
        pair_th_raw = F.embedding(pair_idx, self._g1_pair_threat).to(dt)
        set_dmg_pair = F.embedding(pair_idx, self._g1_sp_set_dmg).to(dt)
        cond_dmg_use = torch.where(has_set_prior[:, None, :, 0], (set_dmg_pair * post_w[:, None, :, :]).sum(dim=-1), pair_th_raw[..., 0])
        cond_pair_dmg_unrev = cond_dmg_use * opp_unrev_frac[:, None, :] * both_pair
        pair_crit_unrev = pair_th_raw[..., 1] * opp_unrev_frac[:, None, :] * both_pair
        pair_th_eff = torch.stack([cond_pair_dmg_unrev, pair_crit_unrev], dim=-1)

        # 6x6 1v1 races + switch-in-aware races + max damage before fainting
        own_best_ij = dm_own_eff.amax(dim=-1) * both_pair
        opp_best_ij = torch.maximum(dm_opp_eff.amax(dim=-1), cond_pair_dmg_unrev) * both_pair
        own_inv_htk = (own_best_ij / f["opp"][..., 1][:, None, :].clamp_min(1e-3)).clamp(0.0, 2.0) * both_pair
        opp_inv_htk = (opp_best_ij / f["own"][..., 0][:, :, None].clamp_min(1e-3)).clamp(0.0, 2.0) * both_pair
        own_htk = torch.ceil(1.0 / own_inv_htk.clamp_min(0.1))
        opp_htk = torch.ceil(1.0 / opp_inv_htk.clamp_min(0.1))
        wins_1v1_mat = torch.where(
            own_htk < opp_htk,
            torch.ones_like(own_faster_mat),
            torch.where(own_htk > opp_htk, torch.zeros_like(own_faster_mat), own_faster_mat + 0.5 * spe_tie_mat),
        ) * both_pair

        opp_htk_after_sw = opp_htk - 1.0
        wins_sw_mat = torch.where(
            opp_htk_after_sw <= 0.0,
            torch.zeros_like(own_faster_mat),
            torch.where(
                own_htk < opp_htk_after_sw,
                torch.ones_like(own_faster_mat),
                torch.where(own_htk > opp_htk_after_sw, torch.zeros_like(own_faster_mat), own_faster_mat + 0.5 * spe_tie_mat),
            ),
        ) * both_pair
        own_htk_after_opp_sw = own_htk - 1.0
        wins_sw_opp_mat = torch.where(
            own_htk_after_opp_sw <= 0.0,
            torch.ones_like(own_faster_mat),
            torch.where(
                own_htk_after_opp_sw < opp_htk,
                torch.ones_like(own_faster_mat),
                torch.where(own_htk_after_opp_sw > opp_htk, torch.zeros_like(own_faster_mat), own_faster_mat + 0.5 * spe_tie_mat),
            ),
        ) * both_pair
        n_hits_own = (opp_htk - (1.0 - own_faster_mat - 0.5 * spe_tie_mat)).clamp_min(0.0)
        max_dmg_b4_faint_mat = (n_hits_own * own_best_ij).clamp(0.0, 1.5) * both_pair
        sw_max_dmg_b4_faint_mat = ((n_hits_own - 1.0).clamp_min(0.0) * own_best_ij).clamp(0.0, 1.5) * both_pair
        n_hits_opp = (own_htk - (1.0 - opp_faster_mat - 0.5 * spe_tie_mat)).clamp_min(0.0)
        opp_max_dmg_b4_faint_mat = (n_hits_opp * opp_best_ij).clamp(0.0, 1.5) * both_pair
        sw_2hit_margin_mat = (f["own"][..., 0][:, :, None] - 2.0 * opp_best_ij).clamp(-1.0, 1.0) * both_pair

        # ---- 1. Active move tokens [B, 4, d] ----
        act_mv_pp = own_pp[:, 0, :, None]
        act_mv_pres = own_mv_pres_b[:, 0].to(dt)[..., None]
        act_mv_legal = (legal_u8[:, :4] > 0).to(dt)[..., None]
        act_mv_rev = own_rev_mv[:, 0, :, None]
        act_meta = own_mv_meta[:, 0]  # [B, 4, 12]
        act_mv_ex = F.embedding(own_mv_c[:, 0], self._g1_mv_extra).to(dt) * act_mv_pres  # [B, 4, 5]
        mv_t_idx = act_mv_ex[..., 0].round().long().clamp(0, 14)

        dm_act_all = dm_own_eff[:, 0]  # [B, 6_opp, 4_mv]
        dmg_vs_act = (dm_act_all * opp_act_norm[:, :, None]).sum(dim=1)  # [B, 4]
        opp_b_m = opp_bench_alive_b.to(dt).unsqueeze(-1)
        dm_bench = dm_act_all * opp_b_m
        dm_b_max = dm_bench.amax(dim=1).unsqueeze(-1)
        dm_b_mean = (dm_bench.sum(dim=1) / opp_b_m.sum(dim=1).clamp_min(1.0)).unsqueeze(-1)

        opp_act_hp = (f["opp"][..., 1] * opp_act_norm).sum(dim=1, keepdim=True).clamp_min(1e-3)
        ohko_act = (dmg_vs_act >= opp_act_hp).to(dt).unsqueeze(-1)
        two_hko_act = (2.0 * dmg_vs_act >= opp_act_hp).to(dt).unsqueeze(-1)
        breaks_50_act = (dmg_vs_act >= 0.50).to(dt).unsqueeze(-1)
        max_dmg_alive = (dm_act_all * opp_alive_rev_b.to(dt).unsqueeze(-1)).amax(dim=1).unsqueeze(-1)
        min_dmg_act = 0.85 * dmg_vs_act
        guar_ohko = (min_dmg_act >= opp_act_hp).to(dt).unsqueeze(-1)
        guar_2hko = (2.0 * min_dmg_act >= opp_act_hp).to(dt).unsqueeze(-1)
        breaks_50_guar = (min_dmg_act > 0.50).to(dt).unsqueeze(-1)
        exp_acc_dmg = (dmg_vs_act * act_meta[..., 1]).unsqueeze(-1)
        hbeam_clean_ko = act_meta[..., 4:5] * guar_ohko

        act_crit_base = own_sp_st[:, 0:1, 5:6]
        mv_crit = (act_crit_base * (1.0 + 7.0 * act_meta[..., 9:10])).clamp_max(255.0 / 256.0) * act_mv_pres
        opp_act_sp_id = (opp_sp_c.float() * opp_act_norm.float()).sum(dim=1).round().long().clamp(0, self.cfg.n_species - 1)
        opp_act_st = F.embedding(opp_act_sp_id, self._g1_sp_stats).to(dt)
        own_act_ty = own_sp_ty[:, 0]
        opp_act_ty = F.embedding(opp_act_sp_id, self._g1_sp_types)
        e1 = F.embedding(mv_t_idx * 15 + opp_act_ty[:, 0:1], self._g1_type_chart.unsqueeze(-1)).squeeze(-1).to(dt)
        e2 = F.embedding(mv_t_idx * 15 + opp_act_ty[:, 1:2], self._g1_type_chart.unsqueeze(-1)).squeeze(-1).to(dt)
        eff_mv = torch.where(opp_act_ty[:, 0:1] == opp_act_ty[:, 1:2], e1, e1 * e2)
        stab_mv = torch.where((mv_t_idx == own_act_ty[:, 0:1]) | (mv_t_idx == own_act_ty[:, 1:2]), torch.full_like(eff_mv, 1.5), torch.ones_like(eff_mv))
        is_phys_mv = act_mv_ex[..., 1] > 0.5
        a_raw_atk = torch.where(is_phys_mv, own_sp_st[:, 0:1, 1], own_sp_st[:, 0:1, 3]) * 512.0
        d_raw_def = torch.where(is_phys_mv, opp_act_st[:, 2:3], opp_act_st[:, 3:4]) * 512.0
        d_raw_def = torch.where((act_meta[..., 3] > 0.5) & is_phys_mv, (d_raw_def * 0.5).clamp_min(1.0), d_raw_def.clamp_min(1.0))
        d_raw_hp = (opp_act_st[:, 0:1] * 512.0).clamp_min(1.0)
        bp_mv = act_meta[..., 0] * 200.0
        live_mv = (own_mv_pres_b[:, 0] & (own_pp[:, 0] > 1e-6) & (opp_act_w.sum(dim=1, keepdim=True) > 0.5)).to(dt)
        crit_calc = ((((82.0 * bp_mv * a_raw_atk / d_raw_def) / 50.0).clamp_max(997.0) + 2.0) * stab_mv * eff_mv / d_raw_hp).clamp(0.0, 1.5)
        crit_max_dmg = torch.where(bp_mv > 1.0, crit_calc, dmg_vs_act) * live_mv

        acc_mv = act_meta[..., 1]
        p_reg_ko = ((dmg_vs_act - opp_act_hp) / (0.15 * dmg_vs_act + 1e-6)).clamp(0.0, 1.0) * (dmg_vs_act > 1e-4).to(dt)
        p_crit_ko = ((crit_max_dmg - opp_act_hp) / (0.15 * crit_max_dmg + 1e-6)).clamp(0.0, 1.0) * (crit_max_dmg > 1e-4).to(dt)
        mc_f = mv_crit.squeeze(-1)
        p_total_ko = acc_mv * ((1.0 - mc_f) * p_reg_ko + mc_f * p_crit_ko)
        p_2hko = ((2.0 * dmg_vs_act - opp_act_hp) / (0.30 * dmg_vs_act + 1e-6)).clamp(0.0, 1.0) * acc_mv * acc_mv * (dmg_vs_act > 1e-4).to(dt)

        opp_act_has_st = ((i["opp_status"] > 0).to(dt) * opp_act_norm).sum(dim=1, keepdim=True)
        opp_act_nost = (1.0 - opp_act_has_st).clamp(0.0, 1.0) * (opp_act_w.sum(dim=1, keepdim=True) > 0.5).to(dt)
        opp_is_norm = ((opp_act_ty[:, 0:1] == 0) | (opp_act_ty[:, 1:2] == 0)).to(dt)
        opp_is_gnd = ((opp_act_ty[:, 0:1] == 4) | (opp_act_ty[:, 1:2] == 4)).to(dt)
        opp_is_gho = ((opp_act_ty[:, 0:1] == 7) | (opp_act_ty[:, 1:2] == 7)).to(dt)
        opp_is_fir = ((opp_act_ty[:, 0:1] == 8) | (opp_act_ty[:, 1:2] == 8)).to(dt)
        opp_is_elec = ((opp_act_ty[:, 0:1] == 11) | (opp_act_ty[:, 1:2] == 11)).to(dt)
        opp_is_ice = ((opp_act_ty[:, 0:1] == 13) | (opp_act_ty[:, 1:2] == 13)).to(dt)
        opp_slp_cl = f["extra"][:, 57:58]
        opp_frz_cl = f["extra"][:, 59:60]
        is_status_para = (bp_mv <= 1.0) & (act_mv_ex[..., 2] > 0.5)
        is_norm_para = (bp_mv > 1.0) & (mv_t_idx == 0) & (act_mv_ex[..., 2] > 0.05)
        is_elec_para = (bp_mv > 1.0) & (mv_t_idx == 11) & (act_mv_ex[..., 2] > 0.05)
        is_gho_para = (bp_mv > 1.0) & (mv_t_idx == 7) & (act_mv_ex[..., 2] > 0.05)
        can_para_m = torch.where(
            is_status_para,
            torch.where(mv_t_idx == 11, 1.0 - opp_is_gnd, torch.ones_like(eff_mv)),
            torch.where(
                is_norm_para | is_gho_para,
                (1.0 - opp_is_norm) * (1.0 - opp_is_gho),
                torch.where(is_elec_para, (1.0 - opp_is_gnd) * (1.0 - opp_is_elec), torch.ones_like(eff_mv)),
            ),
        )
        eff_para_p = acc_mv * act_mv_ex[..., 2] * can_para_m * opp_act_nost * live_mv
        eff_sleep_p = acc_mv * act_meta[..., 5] * (1.0 - opp_slp_cl) * opp_act_nost * live_mv
        eff_freeze_p = acc_mv * act_mv_ex[..., 3] * (1.0 - opp_frz_cl) * (1.0 - opp_is_ice) * opp_act_nost * live_mv
        eff_burn_p = acc_mv * act_mv_ex[..., 4] * (1.0 - opp_is_fir) * opp_act_nost * live_mv
        own_act_hp = f["own"][:, 0, 0:1]
        boom_val = act_meta[..., 3] * (1.0 - opp_is_gho) * p_total_ko * (opp_act_hp - own_act_hp + 0.5) * live_mv

        pp_crit_low = ((own_pp[:, 0] <= 0.25) & own_mv_pres_b[:, 0]).to(dt).unsqueeze(-1)
        crit_boost_delta = (crit_max_dmg - dmg_vs_act).clamp(-1.0, 1.5).unsqueeze(-1)
        hbeam_ko_skip = (act_meta[..., 4] * p_total_ko).unsqueeze(-1)
        own_act_faster = ((own_faster_mat[:, 0, :] + 0.5 * spe_tie_mat[:, 0, :]) * opp_act_norm).sum(dim=1, keepdim=True)
        trap_lock_bonus = (act_meta[..., 8] * own_act_faster * live_mv).unsqueeze(-1)
        boost_ohko_1 = ((1.5 * dmg_vs_act >= opp_act_hp) & (dmg_vs_act < opp_act_hp) & (dmg_vs_act > 1e-4)).to(dt).unsqueeze(-1)
        boost_2hko_1 = ((3.0 * dmg_vs_act >= opp_act_hp) & (2.0 * dmg_vs_act < opp_act_hp) & (dmg_vs_act > 1e-4)).to(dt).unsqueeze(-1)

        mv_type_id = torch.where(own_mv_pres_b[:, 0], mv_t_idx, torch.full_like(mv_t_idx, self.cfg.n_types - 1))
        move_parts = [
            self.move_emb(own_mv_c[:, 0]).to(dt),
            self.type_emb(mv_type_id).to(dt),
            act_mv_pp, act_mv_pres, act_mv_legal, act_mv_rev, (act_mv_pp * 0.5),
            dmg_vs_act.unsqueeze(-1), dm_b_max, dm_b_mean,
            own_pp_zero[:, 0, :, None], own_pp_low[:, 0, :, None], ohko_act, two_hko_act, breaks_50_act, max_dmg_alive,
            act_meta, guar_ohko, guar_2hko, breaks_50_guar, exp_acc_dmg, hbeam_clean_ko, mv_crit,
            crit_max_dmg.unsqueeze(-1), p_reg_ko.unsqueeze(-1), p_crit_ko.unsqueeze(-1),
            p_total_ko.unsqueeze(-1), p_2hko.unsqueeze(-1),
            eff_para_p.unsqueeze(-1), eff_sleep_p.unsqueeze(-1), eff_freeze_p.unsqueeze(-1),
            eff_burn_p.unsqueeze(-1), boom_val.unsqueeze(-1),
            crit_boost_delta, hbeam_ko_skip, trap_lock_bonus, boost_ohko_1, boost_2hko_1, pp_crit_low,
            (own_act_faster * act_mv_pres.squeeze(-1)).unsqueeze(-1),
        ]
        if self.cfg.extra_obs_v2:
            act_ctrable = F.embedding(own_mv_c[:, 0], self._g1_mv_counterable.unsqueeze(-1)).to(dt) * act_mv_pres
            # Gen 1 Counter persists across switches/recovery/status turns via `last_damage` (already encoded in `dmg_vs_act`).
            act_ctr_imm = opp_last_ctr * (own_took_dmg_v2 > 1e-4).to(dt)
            act_ctr_live = (own_is_ctr_mv[:, 0].to(dt) * torch.maximum((dmg_vs_act > 1e-4).to(dt), act_ctr_imm) * (own_pp[:, 0] > 1e-6).to(dt)).unsqueeze(-1)
            move_parts.extend([
                (own_raw_pp[:, 0] / 64.0).unsqueeze(-1),
                (own_mx_pp[:, 0] / 64.0).unsqueeze(-1),
                own_ex_pp1[:, 0].unsqueeze(-1),
                act_ctrable,
                act_ctr_live,
            ])
        move_in = torch.cat(move_parts, dim=-1)
        move_t = self.move_mlp(move_in) + self.role_our_move.to(dt)

        # ---- 2. Own 6 Pokemon tokens [B, 6, d] ----
        own_st15 = self._status_15(i["own_status"], own_ex_slp[..., 0], own_ex_slp[..., 1])
        own_ms_sum, own_ms_gate = self._encode_moveset(own_mv_c, own_pp, own_mv_pres_b, own_rev_mv, own_mv_meta)
        dm_vs_oact = (dm_for_mon * opp_act_norm[:, None, :, None]).sum(dim=2)
        opp_bm = opp_bench_alive_b.to(dt)[:, None, :, None]
        dm_ob = dm_for_mon * opp_bm
        own_pp_mean = (own_pp * own_mv_pres_b.to(dt)).sum(-1, keepdim=True) / own_mv_pres_b.to(dt).sum(-1, keepdim=True).clamp_min(1.0)
        own_has_atk = (dm_own_eff.amax(dim=2) > 0.01).any(dim=-1, keepdim=True).to(dt)
        own_max_vs_act = (dm_own_eff * opp_act_norm[:, None, :, None]).sum(dim=2).amax(dim=-1, keepdim=True)
        own_is_rec = own_mv_meta[..., 2]
        own_rec_pp = (own_pp * own_is_rec).sum(-1, keepdim=True) / own_is_rec.sum(-1, keepdim=True).clamp_min(1.0)
        own_outsp_act = ((own_faster_mat + 0.5 * spe_tie_mat) * opp_act_norm[:, None, :]).sum(dim=2, keepdim=True)
        opp_alive_cnt = opp_alive_rev_b.to(dt).sum(dim=1, keepdim=True).unsqueeze(-1).clamp_min(1.0)
        own_frac_outsp = (own_faster_mat + 0.5 * spe_tie_mat).sum(dim=2, keepdim=True) / opp_alive_cnt
        own_prior_in_act = (pair_th_eff * opp_act_norm[:, None, :, None]).sum(dim=2)
        opp_best_vs_own_act = (opp_best_ij * opp_act_norm[:, None, :]).sum(dim=2, keepdim=True)
        hits_taken_sw = torch.where(own_outsp_act > 0.5, torch.ones_like(own_outsp_act), torch.full_like(own_outsp_act, 2.0))
        own_safe_sw = (f["own"][..., 0:1] - opp_best_vs_own_act * hits_taken_sw).clamp(-1.0, 1.0) * own_alive_b.to(dt).unsqueeze(-1)
        own_wins_act = (wins_1v1_mat * opp_act_norm[:, None, :]).sum(dim=2, keepdim=True)
        own_walls_rec = ((own_rec_pp > 1e-6) & (opp_best_vs_own_act < 0.45) & own_alive_b.unsqueeze(-1)).to(dt)
        own_slp_k = own_ex_slp[..., 0:1] * 7.0
        own_p_wake = torch.where(
            (i["own_status"] == 1).unsqueeze(-1),
            torch.where(own_ex_slp[..., 1:2] > 0.5, (own_slp_k >= 0.9).to(dt), 1.0 / (7.0 - own_slp_k).clamp(1.0, 7.0)),
            torch.zeros((b, 6, 1), dtype=dt, device=dev),
        )
        own_swp_ready = (own_alive_b & (i["own_status"] == 0) & (own_frac_outsp.squeeze(-1) >= 0.99)).to(dt).unsqueeze(-1)
        own_swp_ko = (((own_inv_htk >= 0.5) & (own_faster_mat > 0.5)).to(dt).sum(dim=2, keepdim=True) / opp_alive_cnt) * own_alive_b.to(dt).unsqueeze(-1)
        own_alive_u = own_alive_b.to(dt).unsqueeze(-1)
        own_n_pres = own_mv_pres_b.to(dt).sum(-1, keepdim=True).clamp_min(1.0)
        own_unrev_mv_f = ((own_mv_pres_b.to(dt) * (1.0 - own_rev_mv)).sum(-1, keepdim=True) / own_n_pres) * own_alive_u
        own_pp_min = torch.where(own_mv_pres_b, own_pp, torch.ones_like(own_pp)).amin(dim=-1, keepdim=True) * own_alive_u
        own_pp_z_frac = ((own_mv_pres_b & (own_pp <= 1e-6)).to(dt).sum(-1, keepdim=True) / own_n_pres) * own_alive_u
        own_log_st = (torch.log(own_sp_st.clamp_min(1e-3)) / 3.0) * own_alive_u
        own_sw_safe_2hit = (f["own"][..., 0:1] - 2.0 * opp_best_vs_own_act).clamp(-1.0, 1.0) * own_alive_u
        own_sw_race_wins = (wins_sw_mat * opp_act_norm[:, None, :]).sum(dim=2, keepdim=True)
        own_sw_race_frac = wins_sw_mat.sum(dim=2, keepdim=True) / opp_alive_cnt
        own_max_dmg_b4 = (max_dmg_b4_faint_mat * opp_act_norm[:, None, :]).sum(dim=2, keepdim=True)
        own_sw_max_dmg_b4 = (sw_max_dmg_b4_faint_mat * opp_act_norm[:, None, :]).sum(dim=2, keepdim=True)
        own_is_norm = (own_sp_ty[..., 0] == 0) | (own_sp_ty[..., 1] == 0)
        own_is_ice = (own_sp_ty[..., 0] == 13) | (own_sp_ty[..., 1] == 13)
        own_norm_bslam_imm = (own_is_norm & own_alive_b).to(dt).unsqueeze(-1)
        own_free_para_abs = (((i["own_status"] > 0) | own_is_norm) & own_alive_b).to(dt).unsqueeze(-1)
        own_slp_cl_m = f["extra"][:, 56:57].unsqueeze(-1)
        own_free_slp_abs = (((i["own_status"] > 0).to(dt).unsqueeze(-1) + (1.0 - own_slp_cl_m) * (1.0 - own_swp_ready) * (1.0 - f["own"][..., 0:1])) * own_alive_u).clamp(0.0, 1.0)
        own_free_frz_abs = ((own_is_ice | (i["own_status"] > 0)) & own_alive_b).to(dt).unsqueeze(-1)
        own_has_trap = (((own_mv_meta[..., 8] > 0.5) & (own_pp > 1e-6)).any(dim=-1, keepdim=True).to(dt)) * own_alive_u
        own_has_boom = (((own_mv_meta[..., 3] > 0.5) & (own_pp > 1e-6)).any(dim=-1, keepdim=True).to(dt)) * own_alive_u
        own_has_hbeam = (((own_mv_meta[..., 4] > 0.5) & (own_pp > 1e-6)).any(dim=-1, keepdim=True).to(dt)) * own_alive_u

        own_parts = [
            self.species_emb(own_sp_c).to(dt),
            self.status_emb(own_st15).to(dt),
            self.type_emb(own_sp_ty[..., 0]).to(dt),
            self.type_emb(own_sp_ty[..., 1]).to(dt),
            own_ms_sum, own_ms_gate,
            f["own"][..., 0:6],
            dm_vs_oact, dm_ob.amax(dim=2), dm_ob.sum(dim=2) / opp_bm.sum(dim=2).clamp_min(1.0),
            own_ex_slp,
            own_has_atk, own_pp_mean, own_max_vs_act,
            own_sp_st, own_rec_pp, own_outsp_act, own_frac_outsp, own_prior_in_act,
            own_safe_sw, own_wins_act, own_walls_rec, own_p_wake, own_swp_ready, own_swp_ko,
            own_log_st, own_rev_mon.unsqueeze(-1), own_unrev_mv_f,
            own_sw_safe_2hit, own_sw_race_wins, own_sw_race_frac, own_max_dmg_b4, own_sw_max_dmg_b4,
            own_free_para_abs, own_free_slp_abs, own_free_frz_abs, own_norm_bslam_imm,
            own_has_trap, own_has_boom, own_has_hbeam, own_pp_min, own_pp_z_frac,
        ]
        if self.cfg.extra_obs_v2:
            own_mon_tot_rpp = own_raw_pp.sum(dim=-1, keepdim=True) * own_alive_u
            own_mon_rec_rpp = (own_raw_pp * own_is_rec).sum(dim=-1, keepdim=True) * own_alive_u
            own_mon_min_rpp = torch.where(own_mv_pres_b, own_raw_pp, torch.full_like(own_raw_pp, 64.0)).amin(dim=-1, keepdim=True) * own_alive_u
            own_mon_has_1pp = own_ex_pp1.amax(dim=-1, keepdim=True) * own_alive_u
            own_mon_has_ctr = ((own_is_ctr_mv & (own_pp > 1e-6)).any(dim=-1, keepdim=True).to(dt)) * own_alive_u
            own_parts.extend([
                own_mon_tot_rpp / 128.0,
                own_mon_rec_rpp / 32.0,
                own_mon_min_rpp / 32.0,
                own_mon_has_1pp,
                own_mon_has_ctr,
            ])
        own_in = torch.cat(own_parts, dim=-1)
        own_t = self.own_mon_mlp(own_in)

        # Shared active overlay on own slot 0 (gated by own_alive_b[:, 0])
        own_act_vec = torch.cat([
            f["own"][:, 0, 2:6], own_ex_slp[:, 0], f["own"][:, 0, 0:1],
            (i["own_status"][:, 0:1] == 4).to(dt), (i["own_status"][:, 0:1] == 1).to(dt), (i["own_status"][:, 0:1] == 3).to(dt),
            own_sp_st[:, 0], own_log_st[:, 0], own_alive_b[:, 0:1].to(dt),
        ], dim=-1)
        own_act_ov = self.active_mlp(own_act_vec) * own_alive_b[:, 0:1].to(dt)
        own_t = torch.cat([
            own_t[:, 0:1] + own_act_ov.unsqueeze(1) + self.role_our_active.to(dt),
            own_t[:, 1:6] + self.role_our_bench.to(dt),
        ], dim=1)

        # ---- 3. Opponent 6 Pokemon tokens [B, 6, d] ----
        opp_st15 = self._status_15(i["opp_status"], opp_extra[..., 4], opp_extra[..., 5])
        opp_ms_sum, opp_ms_gate = self._encode_moveset(opp_mv_c, opp_pp, opp_mv_pres_b, opp_mv_pres_b.to(dt), opp_mv_meta)
        dm_t = dm_for_mon.transpose(-3, -2)
        own_bm = own_alive_b[:, 1:6].to(dt)[:, None, :, None]
        dm_wb = dm_t[:, :, 1:6, :] * own_bm
        opp_pp_mean = (opp_pp * opp_mv_pres_b.to(dt)).sum(-1, keepdim=True) / opp_mv_pres_b.to(dt).sum(-1, keepdim=True).clamp_min(1.0)
        opp_has_atk = (dm_opp_eff.amax(dim=1) > 0.01).any(dim=-1, keepdim=True).to(dt)
        opp_max_vs_act = dm_opp_eff[:, 0, :, :].amax(dim=-1, keepdim=True)
        opp_is_rec = opp_mv_meta[..., 2]
        opp_rec_pp = (opp_pp * opp_is_rec).sum(-1, keepdim=True) / opp_is_rec.sum(-1, keepdim=True).clamp_min(1.0)
        opp_outsp_act = (opp_faster_mat[:, 0, :] + 0.5 * spe_tie_mat[:, 0, :]).unsqueeze(-1)
        own_alive_cnt = own_alive_b.to(dt).sum(dim=1, keepdim=True).unsqueeze(-1).clamp_min(1.0)
        opp_frac_outsp = (opp_faster_mat + 0.5 * spe_tie_mat).sum(dim=1, keepdim=True).transpose(1, 2) / own_alive_cnt
        opp_prior_act = pair_th_eff[:, 0, :, :]
        om_live = opp_mv_meta * (opp_mv_pres_b & (opp_pp > 1e-6)).to(dt).unsqueeze(-1)
        rev_roles = torch.stack([
            om_live[..., 3].amax(dim=2), om_live[..., 5].amax(dim=2), om_live[..., 6].amax(dim=2),
            om_live[..., 2].amax(dim=2), om_live[..., 7].amax(dim=2), om_live[..., 8].amax(dim=2),
            (om_live[..., 10] < -0.5).to(dt).amax(dim=2), om_live[..., 11].amax(dim=2),
        ], dim=-1)
        opp_role_threat = torch.maximum(rev_roles, cond_roles * opp_unrev_frac.unsqueeze(-1)) * opp_alive_rev_b.to(dt).unsqueeze(-1)
        own_best_vs_opp = own_best_ij[:, 0, :].unsqueeze(-1)
        opp_hits_sw = torch.where(opp_outsp_act > 0.5, torch.ones_like(opp_outsp_act), torch.full_like(opp_outsp_act, 2.0))
        opp_safe_sw = (f["opp"][..., 1:2] - own_best_vs_opp * opp_hits_sw).clamp(-1.0, 1.0) * opp_alive_rev_b.to(dt).unsqueeze(-1)
        opp_wins_act = (1.0 - wins_1v1_mat[:, 0, :]).unsqueeze(-1) * (own_alive_b[:, 0:1] & opp_alive_rev_b).to(dt).unsqueeze(-1)
        opp_walls_rec = (((opp_rec_pp > 1e-6) | (opp_role_threat[..., 3:4] > 0.5)) & (own_best_vs_opp < 0.45) & opp_alive_rev_b.unsqueeze(-1)).to(dt)
        opp_slp_k = opp_extra[..., 4:5] * 7.0
        opp_p_wake = torch.where(
            (i["opp_status"] == 1).unsqueeze(-1),
            torch.where(opp_extra[..., 5:6] > 0.5, (opp_slp_k >= 0.9).to(dt), 1.0 / (7.0 - opp_slp_k).clamp(1.0, 7.0)),
            torch.zeros((b, 6, 1), dtype=dt, device=dev),
        )
        opp_swp_ready = (opp_alive_rev_b & (i["opp_status"] == 0) & (opp_frac_outsp.squeeze(-1) >= 0.99)).to(dt).unsqueeze(-1)
        opp_swp_ko = (((opp_inv_htk >= 0.5) & (opp_faster_mat > 0.5)).to(dt).sum(dim=1, keepdim=True).transpose(1, 2) / own_alive_cnt) * opp_alive_rev_b.to(dt).unsqueeze(-1)
        opp_log_st = (torch.log(opp_sp_st.clamp_min(1e-3)) / 3.0) * opp_rev_b.to(dt).unsqueeze(-1)
        opp_sw_race_w = (1.0 - wins_sw_opp_mat[:, 0, :]).unsqueeze(-1) * (own_alive_b[:, 0:1] & opp_alive_rev_b).to(dt).unsqueeze(-1)
        opp_max_dmg_b4 = opp_max_dmg_b4_faint_mat[:, 0, :].unsqueeze(-1)
        opp_norm_bslam_imm = (((opp_sp_ty[..., 0] == 0) | (opp_sp_ty[..., 1] == 0)) & opp_alive_rev_b).to(dt).unsqueeze(-1)

        opp_parts = [
            self.species_emb(opp_sp_c).to(dt),
            self.status_emb(opp_st15).to(dt),
            self.type_emb(opp_sp_ty[..., 0]).to(dt),
            self.type_emb(opp_sp_ty[..., 1]).to(dt),
            opp_ms_sum, opp_ms_gate,
            f["opp"][..., 0:7],
            dm_t[:, :, 0, :], dm_wb.amax(dim=2), dm_wb.sum(dim=2) / own_bm.sum(dim=2).clamp_min(1.0),
            opp_extra[..., 4:6],
            opp_has_atk, opp_pp_mean, opp_max_vs_act,
            opp_sp_st, opp_rec_pp, opp_unrev_frac.unsqueeze(-1),
            opp_outsp_act, opp_frac_outsp, opp_prior_act, opp_role_threat,
            opp_safe_sw, opp_wins_act, opp_walls_rec, opp_p_wake, opp_swp_ready, opp_swp_ko,
            opp_log_st, opp_sw_race_w, opp_max_dmg_b4, opp_norm_bslam_imm,
        ]
        if self.cfg.extra_obs_v2:
            opp_ar_u = opp_alive_rev_b.to(dt).unsqueeze(-1)
            opp_mon_tot_rpp = opp_raw_pp.sum(dim=-1, keepdim=True) * opp_ar_u
            opp_mon_rec_rpp = (opp_raw_pp * opp_is_rec).sum(dim=-1, keepdim=True) * opp_ar_u
            opp_mon_min_rpp = torch.where(opp_mv_pres_b, opp_raw_pp, torch.full_like(opp_raw_pp, 64.0)).amin(dim=-1, keepdim=True) * opp_ar_u
            opp_mon_has_1pp = opp_ex_pp1.amax(dim=-1, keepdim=True) * opp_ar_u
            opp_mon_ctr_th = opp_role_threat[..., 6:7]
            opp_parts.extend([
                opp_mon_tot_rpp / 128.0,
                opp_mon_rec_rpp / 32.0,
                opp_mon_min_rpp / 32.0,
                opp_mon_has_1pp,
                opp_mon_ctr_th,
            ])
        opp_in = torch.cat(opp_parts, dim=-1)
        opp_t = self.opp_mon_mlp(opp_in)

        # Equivariant active overlay + role on whichever opp slot is currently active (S_6-equivariant!)
        opp_act_vec = torch.cat([
            f["opp"][..., 3:7], opp_extra[..., 4:6], f["opp"][..., 1:2],
            (i["opp_status"] == 4).to(dt).unsqueeze(-1), (i["opp_status"] == 1).to(dt).unsqueeze(-1), (i["opp_status"] == 3).to(dt).unsqueeze(-1),
            opp_sp_st, opp_log_st, opp_act_w.unsqueeze(-1),
        ], dim=-1)  # [B, 6, 23]
        opp_act_mask_u = opp_act_w.unsqueeze(-1)
        opp_t = opp_t + self.active_mlp(opp_act_vec) * opp_act_mask_u + opp_act_mask_u * self.role_opp_active.to(dt) + (1.0 - opp_act_mask_u) * self.role_opp_bench.to(dt)

        # ---- 4. [FIELD] token [B, 1, d] (folds last-turn + 3x11 public ring buffer directly in -> keeps N=18!) ----
        own_alive_f = own_alive_b.to(dt)
        own_mon_pp = (own_pp * own_mv_pres_b.to(dt)).sum(-1) / own_mv_pres_b.to(dt).sum(-1).clamp_min(1.0)
        own_alive_pp = (own_mon_pp * own_alive_f).sum(-1, keepdim=True) / own_alive_f.sum(-1, keepdim=True).clamp_min(1.0)
        opp_ar_f = opp_alive_rev_b.to(dt)
        opp_mon_pp = (opp_pp * opp_mv_pres_b.to(dt)).sum(-1) / opp_mv_pres_b.to(dt).sum(-1).clamp_min(1.0)
        opp_rev_alive_pp = (opp_mon_pp * opp_ar_f).sum(-1, keepdim=True) / opp_ar_f.sum(-1, keepdim=True).clamp_min(1.0)
        opp_rev_f = opp_rev_b.to(dt)
        opp_unrev_mv = (1.0 - (opp_mv_pres_b.to(dt).sum(-1) / 4.0) * opp_rev_f).sum(-1, keepdim=True) / 6.0
        own_alive_frac = own_alive_f.mean(dim=-1, keepdim=True)
        opp_alive_frac = (1.0 - (opp_rev_b & (f["opp"][..., 1] <= 1e-6)).to(dt)).mean(dim=-1, keepdim=True)
        own_took_dmg = (-f["last"][:, 4:5]).clamp_min(0.0)
        opp_took_dmg = (-f["last"][:, 21:22]).clamp_min(0.0)
        own_tot_rec = ((own_pp * own_mv_meta[..., 2]).sum(dim=-1) * own_alive_f).sum(dim=-1, keepdim=True) / 4.0
        opp_tot_rec = ((opp_pp * opp_mv_meta[..., 2]).sum(dim=-1) * opp_ar_f).sum(dim=-1, keepdim=True) / 4.0
        opp_unseen_frac = (1.0 - opp_rev_f.mean(dim=-1, keepdim=True)).clamp_min(0.0)
        co_per_mon = F.embedding(opp_sp_c, self._g1_sp_cooccur).to(dt) * opp_rev_f.unsqueeze(-1)
        co_mean = co_per_mon.sum(dim=1) / opp_rev_f.sum(dim=1, keepdim=True).clamp_min(1.0)
        seen_mask = torch.cat([
            1.0 - (opp_sp_c == 134).any(dim=-1, keepdim=True).to(dt),
            1.0 - (opp_sp_c == 13).any(dim=-1, keepdim=True).to(dt),
            1.0 - (opp_sp_c == 128).any(dim=-1, keepdim=True).to(dt),
            torch.ones((b, 3), dtype=dt, device=dev),
        ], dim=-1)
        unseen_prior = co_mean * seen_mask * opp_unseen_frac
        opp_has_slp = torch.maximum(opp_role_threat[..., 1].amax(dim=1, keepdim=True), unseen_prior[:, 3:4])
        own_has_slp = (((own_mv_meta[..., 5] > 0.5) & (own_pp > 1e-6)).any(dim=-1) & own_alive_b).any(dim=-1, keepdim=True).to(dt)
        slp_danger = (1.0 - f["extra"][:, 56:57]) * opp_has_slp
        slp_opp = (1.0 - f["extra"][:, 57:58]) * own_has_slp
        own_low_pp_m = (((own_pp <= 0.25) & own_mv_pres_b).any(dim=-1) & own_alive_b).to(dt).mean(dim=-1, keepdim=True)
        opp_low_pp_m = (((opp_pp <= 0.25) & opp_mv_pres_b).any(dim=-1) & opp_alive_rev_b).to(dt).mean(dim=-1, keepdim=True)

        li = i["last"]
        li_st = li[:, 4:6].clamp(0, 7)
        li_st = torch.where(li_st == 6, torch.full_like(li_st, 5), li_st)
        if getattr(self.cfg, "status_fnt_fix", False):
            li_st = torch.where(li_st == 7, torch.full_like(li_st, 15), li_st)
        field_parts = [
            self.move_emb(li[:, 0:2].clamp(0, self.cfg.n_moves - 1)).to(dt).flatten(-2),
            self.species_emb(li[:, 2:4].clamp(0, self.cfg.n_species - 1)).to(dt).flatten(-2),
            self.status_emb(li_st).to(dt).flatten(-2),
            f["last"],
            v12_raw[:, 32:66],  # 3-update public ring buffer (33) + hist_depth (1)
            f["field"],
            f["extra"][..., 48:63],
            own_alive_pp, opp_rev_alive_pp, opp_unrev_mv, own_alive_frac, opp_alive_frac, own_took_dmg, opp_took_dmg,
            own_tot_rec, opp_tot_rec, unseen_prior, slp_danger, slp_opp,
            v12_raw[:, 30:31], v12_raw[:, 31:32], (own_alive_pp - opp_rev_alive_pp), (own_tot_rec - opp_tot_rec),
            own_low_pp_m, opp_low_pp_m, v12_raw[:, 65:66],
        ]
        if self.cfg.extra_obs_v2:
            our_team_rpp = own_mon_tot_rpp.squeeze(-1).sum(dim=-1, keepdim=True) / 256.0
            our_team_rec_rpp = own_mon_rec_rpp.squeeze(-1).sum(dim=-1, keepdim=True) / 64.0
            foe_team_rpp = opp_mon_tot_rpp.squeeze(-1).sum(dim=-1, keepdim=True) / 256.0
            foe_team_rec_rpp = opp_mon_rec_rpp.squeeze(-1).sum(dim=-1, keepdim=True) / 64.0
            own_ctr_pers = (dmg_vs_act * own_is_ctr_mv[:, 0].to(dt)).amax(dim=-1, keepdim=True) / opp_act_hp
            opp_ctr_act_d = (dm_opp_eff[:, 0] * opp_act_norm[:, :, None]).sum(dim=1)
            opp_ctr_pers = (opp_ctr_act_d * (opp_is_ctr_mv.to(dt) * opp_act_norm[:, :, None]).sum(dim=1)).amax(dim=-1, keepdim=True) / own_act_hp.clamp_min(1e-3)
            # Scale raw HP-fraction damage by max_hp ratio so Counter reflects exact 2 * raw_HP_lost / target_HP!
            own_mhp_f = own_sp_st[:, 0, 0:1].clamp_min(1e-3)
            opp_mhp_f = opp_act_st[:, 0:1].clamp_min(1e-3)
            own_ctr_dmg = torch.maximum((opp_last_ctr * 2.0 * own_took_dmg_v2 * (own_mhp_f / opp_mhp_f) / opp_act_hp).clamp(0.0, 2.0), own_ctr_pers).clamp(0.0, 2.0)
            opp_ctr_dmg = torch.maximum((own_last_ctr * 2.0 * opp_took_dmg_v2 * (opp_mhp_f / own_mhp_f) / own_act_hp.clamp_min(1e-3)).clamp(0.0, 2.0), opp_ctr_pers).clamp(0.0, 2.0)
            field_parts.extend([
                our_team_rpp, our_team_rec_rpp, foe_team_rpp, foe_team_rec_rpp,
                (our_team_rpp - foe_team_rpp), (our_team_rec_rpp - foe_team_rec_rpp),
                opp_last_ctr, own_last_ctr, own_ctr_dmg, opp_ctr_dmg,
            ])
        field_in = torch.cat(field_parts, dim=-1)
        field_base = self.field_mlp(field_in)

        h_new = None
        if self.hist_gru is not None:
            opp_act_base = (opp_t * opp_act_norm.to(dt).unsqueeze(-1)).sum(dim=1)
            hist_in = F.silu(self.hist_in_proj(field_base + own_t[:, 0] + opp_act_base))  # [B, hd]
            hd = self.cfg.hist_gru_d
            with torch.autocast(dev.type, enabled=False):
                if seq_len > 1:
                    assert b % seq_len == 0, f"batch {b} must be divisible by seq_len={seq_len}"
                    bs = b // seq_len
                    h0 = torch.zeros((1, bs, hd), dtype=torch.float32, device=dev) if h_in is None else h_in.float().unsqueeze(0).contiguous()
                    h_seq, _ = self.hist_gru(hist_in.float().view(bs, seq_len, hd), h0)
                    h_flat = h_seq.reshape(b, hd)
                    h_new = h_seq[:, -1]
                else:
                    h0 = torch.zeros((1, b, hd), dtype=torch.float32, device=dev) if h_in is None else h_in.float().unsqueeze(0).contiguous()
                    h_seq, _ = self.hist_gru(hist_in.float().unsqueeze(1), h0)
                    h_flat = h_seq[:, 0]
                    h_new = h_flat
            field_base = field_base + self.hist_out_proj(self.hist_norm(h_flat).to(dt))

        field_t = (field_base + self.role_field.to(dt)).unsqueeze(1)

        cls_t = self.cls_token.to(dt).view(1, 1, -1).expand(b, 1, -1)
        x = torch.cat([cls_t, field_t, move_t, own_t, opp_t], dim=1)  # [B, 18, d]

        attn_bias = None
        if self.pair_bias is not None:
            pb_in = torch.cat([
                dm_for_mon, pair_th_eff, own_faster_mat.unsqueeze(-1), spe_tie_mat.unsqueeze(-1),
                own_inv_htk.unsqueeze(-1), opp_inv_htk.unsqueeze(-1), wins_1v1_mat.unsqueeze(-1),
                wins_sw_mat.unsqueeze(-1), max_dmg_b4_faint_mat.unsqueeze(-1),
                sw_max_dmg_b4_faint_mat.unsqueeze(-1), opp_max_dmg_b4_faint_mat.unsqueeze(-1),
                sw_2hit_margin_mat.unsqueeze(-1),
            ], dim=-1)  # [B, 6, 6, 20]
            pb = self.pair_bias(pb_in).permute(0, 3, 1, 2)  # [B, H, 6, 6]
            attn_bias = pb.new_zeros(b, self.cfg.heads, self.N_TOKENS, self.N_TOKENS)
            attn_bias[:, :, 6:12, 12:18] = pb
            attn_bias[:, :, 12:18, 6:12] = pb.transpose(-2, -1)
        if self.post_mem_d > 0:
            if attn_bias is None:
                attn_bias = x.new_zeros(b, self.cfg.heads, self.N_TOKENS, self.N_TOKENS)
            attn_bias[:, :, :18, 18] = self.mem_attn_bias.to(dt).view(1, -1, 1)

        return x, attn_bias, opp_act_norm, h_new

    def _split_h_in(self, h_in: torch.Tensor | None) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if h_in is None:
            return None, None
        hd = int(self.cfg.hist_gru_d)
        if self.post_mem_d == 0:
            return h_in, None
        if hd == 0:
            return None, h_in
        return h_in[:, :hd], h_in[:, hd:]

    def _merge_h_out(self, h_pre: torch.Tensor | None, h_post: torch.Tensor | None) -> torch.Tensor | None:
        if h_pre is not None and h_post is not None:
            return torch.cat([h_pre, h_post], dim=-1)
        return h_post if h_post is not None else h_pre

    def _run_post_mem_trunk(
        self,
        x18: torch.Tensor,
        attn_bias: torch.Tensor,
        h_post_in: torch.Tensor | None,
        *,
        seq_len: int,
        policy_only: bool = False,
        value_only: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        b = x18.shape[0]
        pm = self.post_mem_d
        dt = x18.dtype
        dev = x18.device
        if seq_len <= 1:
            hp_in = torch.zeros((b, pm), dtype=torch.float32, device=dev) if h_post_in is None else h_post_in.float()
            mem_tok = (self.mem_in_proj(self.mem_in_norm(hp_in.to(dt))) + self.role_mem.to(dt)).unsqueeze(1)
            x = torch.cat([x18, mem_tok], dim=1)  # [B, 19, d]
            if value_only:
                for blk in self.blocks[:-1]:
                    x = blk(x, attn_bias)
                cls = self.final_norm(self.blocks[-1].forward_cls_only(x, attn_bias))
                return cls, None
            if policy_only:
                for blk in self.blocks[:-1]:
                    x = blk(x, attn_bias)
                hp = self.final_norm(self.blocks[-1].forward_policy_only(x, attn_bias))
                w_in = F.silu(self.mem_write_proj(hp[:, 17]))
                with torch.autocast(dev.type, enabled=False):
                    h_post_new = self.mem_gru(w_in.float(), hp_in)
                return hp, h_post_new
            for blk in self.blocks:
                x = blk(x, attn_bias)
            h_out = self.final_norm(x)
            w_in = F.silu(self.mem_write_proj(h_out[:, 18]))
            with torch.autocast(dev.type, enabled=False):
                h_post_new = self.mem_gru(w_in.float(), hp_in)
            return h_out, h_post_new

        assert b % seq_len == 0, f"batch {b} must be divisible by seq_len={seq_len}"
        bs = b // seq_len
        hp_t = torch.zeros((bs, pm), dtype=torch.float32, device=dev) if h_post_in is None else h_post_in.float()
        x_seq = x18.view(bs, seq_len, 18, self.cfg.d)
        ab_seq = attn_bias.view(bs, seq_len, self.cfg.heads, self.N_TOKENS, self.N_TOKENS)
        outs: list[torch.Tensor] = []
        for t in range(seq_len):
            mem_tok = (self.mem_in_proj(self.mem_in_norm(hp_t.to(dt))) + self.role_mem.to(dt)).unsqueeze(1)
            xt = torch.cat([x_seq[:, t], mem_tok], dim=1)
            abt = ab_seq[:, t]
            if value_only:
                for blk in self.blocks:
                    xt = blk(xt, abt)
                ht = self.final_norm(xt)
                w_in = F.silu(self.mem_write_proj(ht[:, 18]))
                with torch.autocast(dev.type, enabled=False):
                    hp_t = self.mem_gru(w_in.float(), hp_t)
                outs.append(ht[:, 0])
                continue
            if policy_only:
                for blk in self.blocks[:-1]:
                    xt = blk(xt, abt)
                ht = self.final_norm(self.blocks[-1].forward_policy_only(xt, abt))
                mem_out_t = ht[:, 17]
            else:
                for blk in self.blocks:
                    xt = blk(xt, abt)
                ht = self.final_norm(xt)
                mem_out_t = ht[:, 18]
            w_in = F.silu(self.mem_write_proj(mem_out_t))
            with torch.autocast(dev.type, enabled=False):
                hp_t = self.mem_gru(w_in.float(), hp_t)
            outs.append(ht)
        if value_only:
            return torch.stack(outs, dim=1).reshape(b, self.cfg.d), None
        return torch.stack(outs, dim=1).reshape(b, -1, self.cfg.d), hp_t

    def _policy_from_tokens(
        self,
        field: torch.Tensor,
        our_moves: torch.Tensor,
        our_active: torch.Tensor,
        our_bench: torch.Tensor,
        opp_mons: torch.Tensor,
        opp_act_norm: torch.Tensor,
        legal_u8: torch.Tensor,
        *,
        hard_mask: bool = True,
    ) -> torch.Tensor:
        opp_active = (opp_mons * opp_act_norm.to(opp_mons.dtype).unsqueeze(-1)).sum(dim=1)
        q = self.policy_q(torch.cat([our_active, opp_active, field], dim=-1))
        K = torch.cat([self.key_move(our_moves), self.key_switch(our_bench)], dim=1)  # [B, 9, d]
        logits = torch.einsum("bd,bad->ba", q.float(), K.float()) * self.inv_sqrt_d
        legal = legal_u8 > 0
        if hard_mask:
            return logits.masked_fill(~legal, float("-inf"))
        return logits.masked_fill(~legal, NEG_LOGIT)

    def forward_value(
        self,
        ids: torch.Tensor,
        floats: torch.Tensor,
        legal_u8: torch.Tensor | None = None,
        *,
        h_in: torch.Tensor | None = None,
        seq_len: int = 1,
    ) -> torch.Tensor:
        """Fast value_only=True path (exact oak forward_cls_only on final block) -> [B, 3] (win, loss, draw)."""
        if legal_u8 is None:
            legal_u8 = torch.ones((ids.shape[0], 9), dtype=torch.uint8, device=ids.device)
        h_pre_in, h_post_in = self._split_h_in(h_in)
        x, attn_bias, _, _ = self._encode_tokens(ids, floats, legal_u8, h_in=h_pre_in, seq_len=seq_len)
        if self.post_mem_d > 0:
            cls, _ = self._run_post_mem_trunk(x, attn_bias, h_post_in, seq_len=seq_len, value_only=True)
            return self.value_head(cls).float()
        for blk in self.blocks[:-1]:
            x = blk(x, attn_bias)
        cls = self.final_norm(self.blocks[-1].forward_cls_only(x, attn_bias))
        return self.value_head(cls).float()

    def forward(
        self,
        ids: torch.Tensor,
        floats: torch.Tensor,
        legal_u8: torch.Tensor,
        *,
        policy_only: bool = False,
        value_only: bool = False,
        with_q: bool = False,
        taken_action: torch.Tensor | None = None,
        return_aux: bool = False,
        hard_mask: bool = True,
        h_in: torch.Tensor | None = None,
        seq_len: int = 1,
        return_h: bool = False,
    ):
        """Unified forward compatible with evaluate.py (`policy_only=True`) and train_v13_oak.py."""
        if value_only:
            return self.forward_value(ids, floats, legal_u8, h_in=h_in, seq_len=seq_len)

        h_pre_in, h_post_in = self._split_h_in(h_in)
        x, attn_bias, opp_act_norm, h_pre_new = self._encode_tokens(ids, floats, legal_u8, h_in=h_pre_in, seq_len=seq_len)

        if policy_only:
            if self.post_mem_d > 0:
                hp, h_post_new = self._run_post_mem_trunk(x, attn_bias, h_post_in, seq_len=seq_len, policy_only=True)
                h_new = self._merge_h_out(h_pre_new, h_post_new)
            else:
                for blk in self.blocks[:-1]:
                    x = blk(x, attn_bias)
                hp = self.final_norm(self.blocks[-1].forward_policy_only(x, attn_bias))
                h_new = h_pre_new
            # hp indices are shifted by -1 relative to x: 0=field, 1..4=moves, 5=our_act, 6..10=our_bench, 11..16=opp_mons
            logits = self._policy_from_tokens(
                hp[:, 0], hp[:, 1:5], hp[:, 5], hp[:, 6:11], hp[:, 11:17], opp_act_norm, legal_u8, hard_mask=hard_mask
            )
            return logits, (h_new if return_h else None)

        if self.post_mem_d > 0:
            h, h_post_new = self._run_post_mem_trunk(x, attn_bias, h_post_in, seq_len=seq_len)
            h_new = self._merge_h_out(h_pre_new, h_post_new)
        else:
            for blk in self.blocks:
                x = blk(x, attn_bias)
            h = self.final_norm(x)
            h_new = h_pre_new

        cls = h[:, 0]
        field = h[:, 1]
        our_moves = h[:, 2:6]
        our_active = h[:, 6]
        our_bench = h[:, 7:12]
        opp_mons = h[:, 12:18]

        value_logits = self.value_head(cls).float()
        policy_logits = self._policy_from_tokens(
            field, our_moves, our_active, our_bench, opp_mons, opp_act_norm, legal_u8, hard_mask=hard_mask
        )

        q_out = None
        if with_q and self.q_move is not None:
            if taken_action is not None:
                actions = torch.cat([our_moves, our_bench], dim=1)  # [B, 9, d]
                idx = torch.arange(actions.shape[0], device=actions.device)
                inp = cls + actions[idx, taken_action.long()]
                qm = self.q_move(inp).squeeze(-1)
                qs = self.q_switch(inp).squeeze(-1)
                q_out = torch.where(taken_action < 4, qm, qs).float()
            else:
                qm = self.q_move(cls.unsqueeze(1) + our_moves).squeeze(-1)
                qs = self.q_switch(cls.unsqueeze(1) + our_bench).squeeze(-1)
                q_out = torch.cat([qm, qs], dim=1).float()

        if not return_aux:
            if with_q:
                return (policy_logits, value_logits, q_out, h_new) if return_h else (policy_logits, value_logits, q_out)
            return (policy_logits, value_logits, h_new) if return_h else (policy_logits, value_logits)

        opp_act_aux = (opp_mons * opp_act_norm.to(opp_mons.dtype).unsqueeze(-1)).sum(dim=1)
        aux = {
            "cls": cls,
            "act_tokens": torch.cat([our_moves, our_bench], dim=1),
            "active_ctx": torch.cat([our_active, opp_act_aux], dim=-1),
        }
        if self.pp_usage_head is not None:
            s_aux = float(self.cfg.aux_trunk_scale)
            aux["pp_usage"] = self.pp_usage_head(grad_scale(our_moves, s_aux)).float()  # [B, 4, 2]
            aux["pp_margin"] = self.pp_margin_head(grad_scale(cls, s_aux)).float()       # [B, 3]
        if self.belief_species is not None:
            if self.mem_bel_proj is not None:
                # Route belief gradient into post-trunk [MEM] token while capping any trunk pull via aux_trunk_scale!
                m_bel = F.silu(self.mem_bel_proj(grad_scale(h[:, 18], float(self.cfg.aux_trunk_scale))))
                aux["belief_species"] = self.belief_species(cls.detach() + m_bel).float()          # [B, 152]
                aux["belief_moves"] = self.belief_moves(opp_mons.detach() + m_bel.unsqueeze(1)).float()  # [B, 6, 168]
            else:
                # Strictly detached: 0.00 trunk gradient interference!
                aux["belief_species"] = self.belief_species(cls.detach()).float()                  # [B, 152]
                aux["belief_moves"] = self.belief_moves(opp_mons.detach()).float()                 # [B, 6, 168]
        return (policy_logits, value_logits, q_out, aux, h_new) if return_h else (policy_logits, value_logits, q_out, aux)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def param_breakdown(model: OakRby5Model) -> dict[str, int]:
    emb = {"species_emb", "move_emb", "status_emb", "type_emb"}
    inp = emb | {
        "moveset_proj", "field_mlp", "move_mlp", "own_mon_mlp", "opp_mon_mlp", "active_mlp",
        "cls_token", "role_field", "role_our_move", "role_our_active", "role_our_bench",
        "role_opp_active", "role_opp_bench", "pair_bias",
        "hist_in_proj", "hist_gru", "hist_norm", "hist_out_proj",
        "mem_in_norm", "mem_in_proj", "role_mem", "mem_attn_bias", "mem_write_proj", "mem_gru",
    }
    trunk = {"blocks", "final_norm", "enc_blocks", "enc_norm", "lat_in"}
    core_h = {"value_head", "policy_q", "key_move", "key_switch", "q_move", "q_switch"}
    aux_h = {"pp_usage_head", "pp_margin_head", "belief_species", "belief_moves", "mem_bel_proj"}
    out = {"inputs": 0, "trunk": 0, "core_heads": 0, "aux_heads": 0, "total": 0}
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        root = name.split(".", 1)[0]
        n = p.numel()
        out["total"] += n
        if root in inp:
            out["inputs"] += n
        elif root in trunk:
            out["trunk"] += n
        elif root in core_h:
            out["core_heads"] += n
        elif root in aux_h:
            out["aux_heads"] += n
    return out
