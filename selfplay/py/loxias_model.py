"""Loxias-style stateless Gen 1 OU Transformer (~8.3M parameters at default d=320, layers=8, ff=896).

Designed for maximum self-play throughput on libpkrl (zero recurrence, zero LogEncoder, zero sequential BPTT loop):
every decision is evaluated independently in a single flat GPU batch from the public current board state (including
the damage matrix and v4 public extra features: opponent revealed move PP, sleep/Rest/confusion/bind/disable durations,
Sleep/Freeze clauses, effective speeds, turn fraction).

Token layout (18 tokens):
  0      global token (CLS aggregator -> value head, opponent-action head, KataGo margin, belief species)
  1      field token (39 board field floats + 15 v4 extra field floats)
  2..5   4 active move tokens (move emb, PP fraction, damage vs all 6 opponents, present flag -> move_head: 4 logits)
  6..11  6 own Pokemon tokens (slot 0 active, 1..5 reserves -> switch_head on 7..12: 5 logits; KataGo own on 6..12)
  12..17 6 opponent Pokemon tokens (revealed slots -> KataGo opp on 12..18, belief moves on 12..18)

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

    @property
    def n_oppact(self) -> int:
        return self.n_moves + self.n_species + 1

    @property
    def heads(self) -> int:
        return self.d // 32


class LoxiasBlock(nn.Module):
    """Pre-LayerNorm transformer block with optional additive attention bias [B, H, N, N]."""

    def __init__(self, d: int, heads: int, ff: int):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.norm2 = nn.LayerNorm(d)
        self.ff1 = nn.Linear(d, ff)
        self.ff2 = nn.Linear(ff, d)

    def forward(self, x: torch.Tensor, attn_bias: torch.Tensor | None = None) -> torch.Tensor:
        b, n, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        bias = attn_bias.to(q.dtype) if attn_bias is not None else None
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
        self.global_token = nn.Parameter(torch.randn(d) * 0.02)
        self.role = nn.Parameter(torch.randn(self.N_TOKENS, d) * 0.02)

        if cfg.pair_bias and cfg.damage_matrix:
            self.pair_bias = nn.Linear(8, cfg.heads, bias=False)
            nn.init.zeros_(self.pair_bias.weight)
        else:
            self.pair_bias = None

        self.blocks = nn.ModuleList(LoxiasBlock(d, cfg.heads, cfg.ff) for _ in range(cfg.layers))
        self.final_norm = nn.LayerNorm(d)

        # Loxias policy heads: one logit per move token (4) + one logit per bench Pokemon token (5)
        self.move_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))
        self.switch_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))

        # Value head from global token (with configurable trunk gradient scaling)
        vlayers, vw = [nn.LayerNorm(d)], d
        for _ in range(cfg.value_layers):
            vlayers += [nn.Linear(vw, cfg.value_hidden), nn.GELU()]
            vw = cfg.value_hidden
        self.value_head = nn.Sequential(*vlayers, nn.Linear(vw, 3))
        self.value_trunk_scale = 1.0

        # Auxiliary heads (Loxias opponent-action head + KataGo end-state heads + optional belief heads)
        if cfg.oppact_head:
            self.oppact = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, cfg.n_oppact))
        if cfg.katago_heads:
            self.katago_own = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2))
            self.katago_opp = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2))
            self.katago_margin = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2))
        if cfg.belief_heads:
            self.belief_species = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, cfg.n_species))
            self.belief_moves = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, cfg.n_moves))

    def forward(self, ids: torch.Tensor, floats: torch.Tensor, legal: torch.Tensor, features: bool = False):
        """Stateless forward on a flat batch [B, ...] -> (policy logits [B, 9], value logits [B, 3][, tokens [B, 18, d]])."""
        i, f = split_ids(ids), split_floats(floats)
        b = ids.shape[0]
        sp, mv, st = self.species, self.moves, self.status
        dm = f["damage"].unflatten(-1, (6, 6, 8)) if self.cfg.damage_matrix else None

        # 4 active move tokens: move emb, PP, present flag, active dmg vs all 6 opps
        act_mv_ids = i["own_moves"][:, 0]  # [B, 4]
        act_mv_pp = f["own"][:, 0, 6:10, None]  # [B, 4, 1]
        act_mv_pres = (act_mv_ids > 0).to(floats.dtype)[..., None]  # [B, 4, 1]
        move_parts = [mv(act_mv_ids), act_mv_pp, act_mv_pres]
        if dm is not None:
            # dm[:, 0, :, :4] is [B, 6 opps, 4 own moves] -> transpose to [B, 4 own moves, 6 opps]
            move_parts.append(dm[:, 0, :, :4].transpose(-2, -1))
        move_t = self.move_in(torch.cat(move_parts, dim=-1))  # [B, 4, d]

        # 6 own Pokemon tokens
        own_parts = [
            sp(i["own_species"]), f["own"][..., 0:1], st(i["own_status"]), f["own"][..., 1:2], f["own"][..., 2:6],
            torch.cat([mv(i["own_moves"]), f["own"][..., 6:10, None]], dim=-1).flatten(-2),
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

        # Assemble 18 tokens: [global, field, 4 moves, 6 own, 6 opp]
        x = torch.cat([self.global_token.expand(b, 1, -1), field_t, move_t, own_t, opp_t], dim=1) + self.role

        # Optional 2D pairwise damage attention bias between own (6..12) and opp (12..18)
        attn_bias = None
        if self.pair_bias is not None and dm is not None:
            pb = self.pair_bias(dm).permute(0, 3, 1, 2)  # [B, H, 6, 6]
            attn_bias = pb.new_zeros(b, self.cfg.heads, self.N_TOKENS, self.N_TOKENS)
            attn_bias[:, :, 6:12, 12:18] = pb
            attn_bias[:, :, 12:18, 6:12] = pb.transpose(-2, -1)

        for block in self.blocks:
            x = block(x, attn_bias)
        x = self.final_norm(x)

        move_logits = self.move_head(x[:, 2:6]).squeeze(-1)  # [B, 4]
        switch_logits = self.switch_head(x[:, 7:12]).squeeze(-1)  # [B, 5] (reserves = own slots 1..5)
        logits = torch.cat([move_logits, switch_logits], dim=-1).float().masked_fill(legal == 0, float("-inf"))

        vx = x[:, 0]
        if self.value_trunk_scale != 1.0:
            vx = vx * self.value_trunk_scale + vx.detach() * (1.0 - self.value_trunk_scale)
        value = self.value_head(vx).float()

        if features:
            return logits, value, x
        return logits, value

    def step(self, ids: torch.Tensor, floats: torch.Tensor, events: torch.Tensor, n_events: torch.Tensor,
             legal: torch.Tensor, h_prev: torch.Tensor, features: bool = False):
        """Compatibility shim matching SelfPlayModel.step for evaluate.py and existing harnesses (ignores events & h_prev)."""
        if features:
            logits, value, x = self.forward(ids, floats, legal, features=True)
            return logits, value, h_prev, x
        logits, value = self.forward(ids, floats, legal, features=False)
        return logits, value, h_prev
