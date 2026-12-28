"""Lean ~1.0M-parameter search-optimized Gen 1 OU Transformer students:
  1. OakNanoModel      (arch='oak_nano')      : Pure 18-token Pre-RMSNorm QK-Norm SwiGLU Transformer
                                                (d=128, L=5, H=4, d_head=32, ff=256 -> 1,040,995 params, ~29M FLOPs/node).
  2. OakPerceiverModel (arch='oak_perceiver') : 1-layer 18-token matchup encoder (d=128, H=4, ff=256)
                                                + 4-layer 4-token latent Transformer over [CLS, FIELD, OUR_ACT, OPP_ACT]
                                                (d_lat=128, H=4, d_head=32, ff=256 -> 1,073,891 params, ~12M FLOPs/node).

Design constraints:
  - Inputs: STRICTLY current battle position (species, moves, PP, HP, status/sleep, boosts, current field/clauses,
    public reveal flags, plus static constant Gen 1 species/move/type tables). ZERO 6x6 damage matrix,
    ZERO K=16 set-posterior einsum, ZERO 3-turn history ring buffer, ZERO recurrence.
  - Outputs: Policy logits [B, 9] (exact oak Q.K bilinear head) + 3-class W/D/L Value logits [B, 3] on [CLS].
  - Symmetry: Strictly S_4 x S_5 x S_6 permutation-equivariant over moves, own bench, and opponent party.
  - Compatible directly with train_v13_oak.py (Stage 0 distill + Stage 1 RL), evaluate.py, and oak_search.py!
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from gen1_tables import load_gen1_tables
from loxias_model import RMSNorm
from model import split_floats, split_ids
from oak_jepa import ActionJepaHead, StochasticActionJepaHead
from oak_rby5_model import NEG_LOGIT, OakSwiGLUBlock


@dataclass
class OakTinyConfig:
    arch: str = "oak_nano"      # "oak_nano" or "oak_perceiver"
    d: int = 128
    layers: int = 5             # oak_nano: 5 full 18-token layers; oak_perceiver: 1 full 18-token encoder layer
    heads: int = 4
    ff: int = 256
    # Latent Transformer core (used only when arch == "oak_perceiver")
    d_lat: int = 128
    lat_layers: int = 4
    lat_heads: int = 4
    lat_ff: int = 256
    # Shared lean embeddings
    n_species: int = 152
    n_moves: int = 168
    n_status_buckets: int = 16
    n_types: int = 16
    emb: int = 32
    status_emb: int = 8
    type_emb: int = 8
    moveset_out: int = 32
    role_std: float = 0.02
    rms_eps: float = 1e-6
    qk_norm: bool = True
    manual_attn: bool = True
    # Duck-typing flags for train_v13_oak.py / evaluate.py / oak_search.py (strictly policy + W/D/L value only)
    pair_bias: bool = False
    extra_obs_v2: bool = False
    q_head: bool = False
    pp_aux: bool = False
    belief_head: bool = False
    aux_trunk_scale: float = 0.0
    hist_gru_d: int = 0
    # Opt-in JEPA world-model / 1-ply lookahead head (default False -> zero impact on existing checkpoints)
    jepa_head: bool = False
    jepa_proj_dim: int = 128
    jepa_val_refine: bool = False
    jepa_stochastic: bool = False
    jepa_codes: int = 8


def _p2_mlp(in_dim: int, d: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(in_dim, d), nn.SiLU(), nn.Linear(d, d))


class _OakTinyBase(nn.Module):
    """Shared strictly-current-position 18-token encoder (zero damage matrix, zero history ring buffer)."""

    N_TOKENS = 18

    def __init__(self, cfg: OakTinyConfig):
        super().__init__()
        self.cfg = cfg
        d = cfg.d
        self.inv_sqrt_d = d ** -0.5

        # Static constant Gen 1 lookup tables only (zero runtime damage matrix or K=16 set posterior!)
        g1 = load_gen1_tables()
        self.register_buffer("_g1_mv_meta", g1["mv_meta"], persistent=False)            # [168, 12]
        self.register_buffer("_g1_sp_stats", g1["sp_stats"], persistent=False)          # [152, 6]
        self.register_buffer("_g1_sp_types", g1["sp_types"], persistent=False)          # [152, 2]
        self.register_buffer("_g1_type_chart", g1["type_chart"].reshape(-1), persistent=False)  # [225]

        self.species_emb = nn.Embedding(cfg.n_species, cfg.emb)
        self.move_emb = nn.Embedding(cfg.n_moves, cfg.emb)
        self.status_emb = nn.Embedding(cfg.n_status_buckets, cfg.status_emb)
        self.type_emb = nn.Embedding(cfg.n_types, cfg.type_emb)

        # Shared S_4-invariant 4-move set encoder: move_emb + pp0/pp1/pp/rev + 12 mv_meta = emb + 16
        self.moveset_proj = nn.Linear(cfg.emb + 16, cfg.moveset_out)

        # Compact raw current-position token dims
        # [FIELD]: 2*last_mv_emb + field(39) + field_ex(15) + 2*took_dmg + 4 alive/unrev/unseen
        field_in_d = 2 * cfg.emb + 39 + 15 + 2 + 4
        # our_moves[0..3]: move_emb + type_emb + mv_meta(12) + 5 pp/pres/leg/rev + 4 stab/type_eff
        move_in_d = cfg.emb + cfg.type_emb + 12 + 5 + 4
        # our_mons[0..5]: sp_emb + st_emb + 2*type_emb + 2*moveset + 6(hp,act,4boosts) + 6 sp_stats + 2 slp/rest + 1 own_rev
        own_mon_d = cfg.emb + cfg.status_emb + 2 * cfg.type_emb + 2 * cfg.moveset_out + 6 + 6 + 2 + 1
        # opp_mons[0..5]: sp_emb + st_emb + 2*type_emb + 2*moveset + 7(seen,hp,act,4boosts) + 6 sp_stats + 2 slp/rest
        opp_mon_d = cfg.emb + cfg.status_emb + 2 * cfg.type_emb + 2 * cfg.moveset_out + 7 + 6 + 2

        self.field_mlp = _p2_mlp(field_in_d, d)
        self.move_mlp = _p2_mlp(move_in_d, d)
        self.own_mon_mlp = _p2_mlp(own_mon_d, d)
        self.opp_mon_mlp = _p2_mlp(opp_mon_d, d)

        # Equivariant role embeddings (strict S_4 x S_5 x S_6 symmetry)
        self.cls_token = nn.Parameter(torch.randn(d) * cfg.role_std)
        self.role_field = nn.Parameter(torch.randn(d) * cfg.role_std)
        self.role_our_move = nn.Parameter(torch.randn(d) * cfg.role_std)
        self.role_our_active = nn.Parameter(torch.randn(d) * cfg.role_std)
        self.role_our_bench = nn.Parameter(torch.randn(d) * cfg.role_std)
        self.role_opp_active = nn.Parameter(torch.randn(d) * cfg.role_std)
        self.role_opp_bench = nn.Parameter(torch.randn(d) * cfg.role_std)

    @staticmethod
    def _status_15(st_id: torch.Tensor, slp_frac: torch.Tensor, is_rest_f: torch.Tensor) -> torch.Tensor:
        st_c = st_id.clamp(0, 7)
        slp_k = (slp_frac.float() * 7.0).round().long().clamp(0, 6)
        is_slp = st_c == 1
        is_rst = is_rest_f > 0.5
        rest_b = torch.where(slp_k >= 1, torch.full_like(st_c, 14), torch.full_like(st_c, 13))
        slp_b = 6 + slp_k
        return torch.where(is_slp, torch.where(is_rst, rest_b, slp_b), st_c)

    def _encode_moveset(
        self,
        mv_ids: torch.Tensor,
        mv_pp: torch.Tensor,
        mv_pres: torch.Tensor,
        mv_rev: torch.Tensor,
        mv_meta: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dt = mv_pp.dtype
        pres_f = mv_pres.to(dt)
        pp_is_0 = (mv_pres & (mv_pp <= 1e-6)).to(dt)
        pp_is_1 = (mv_pres & (mv_pp > 1e-6) & (mv_pp <= 0.13)).to(dt)
        x = torch.cat([
            self.move_emb(mv_ids.clamp(0, self.cfg.n_moves - 1)).to(dt),
            pp_is_0.unsqueeze(-1),
            pp_is_1.unsqueeze(-1),
            mv_pp.unsqueeze(-1),
            mv_rev.unsqueeze(-1),
            mv_meta,
        ], dim=-1)
        h = F.silu(self.moveset_proj(x))
        pf = pres_f.unsqueeze(-1)
        h_sum = (h * pf).sum(dim=-2)
        hw = torch.sigmoid(h.float()) * pf.float()
        h_gate = ((h.float() * hw).sum(dim=-2) / hw.sum(dim=-2).clamp_min(1e-4)).to(dt)
        return h_sum, h_gate

    def _encode_tokens(self, ids: torch.Tensor, floats: torch.Tensor, legal_u8: torch.Tensor):
        """Build 18 current-position tokens [B, 18, d] + opp_act_norm [B, 6].

        Accepts either full `[B, 592]` floats (training/live) or compact `[B, 268]` f16/bf16 floats (4.42x faster tree search).
        """
        i = split_ids(ids)
        b = ids.shape[0]
        dt = floats.dtype

        own_sp_c = i["own_species"].clamp(0, self.cfg.n_species - 1)   # [B, 6]
        opp_sp_c = i["opp_species"].clamp(0, self.cfg.n_species - 1)   # [B, 6]
        own_mv_ids = i["own_moves"]                                    # [B, 6, 4]
        opp_mv_ids = i["opp_moves"]                                    # [B, 6, 4]
        own_mv_c = own_mv_ids.clamp(0, self.cfg.n_moves - 1)
        opp_mv_c = opp_mv_ids.clamp(0, self.cfg.n_moves - 1)

        if floats.shape[-1] == 268:
            own_f = floats[:, 0:60].unflatten(-1, (6, 10))             # [B, 6, 10]
            opp_f = floats[:, 60:102].unflatten(-1, (6, 7))            # [B, 6, 7]
            last_f = floats[:, 102:136]                                # [B, 34]
            field_f = floats[:, 136:175]                               # [B, 39]
            extra_f = floats[:, 175:238]                               # [B, 63]
            v12_30 = floats[:, 238:268]                                # [B, 30]
        else:
            f = split_floats(floats)
            own_f = f["own"]                                           # [B, 6, 10]
            opp_f = f["opp"]                                           # [B, 6, 7]
            last_f = f["last"]                                         # [B, 34]
            field_f = f["field"]                                       # [B, 39]
            extra_f = f["extra"]                                       # [B, 63]
            v12_30 = f["v12"][:, 0:30]                                 # [B, 30]

        own_pp = own_f[..., 6:10]
        own_ex = extra_f[..., 0:12].unflatten(-1, (6, 2))
        opp_ex = extra_f[..., 12:48].unflatten(-1, (6, 6))
        opp_pp = opp_ex[..., 0:4]
        own_rev_mon = v12_30[:, 0:6]                                   # [B, 6]
        own_rev_mv = v12_30[:, 6:30].unflatten(-1, (6, 4))             # [B, 6, 4]

        # Static lookups (constant tables only)
        own_sp_st = F.embedding(own_sp_c, self._g1_sp_stats).to(dt)    # [B, 6, 6]
        opp_sp_st = F.embedding(opp_sp_c, self._g1_sp_stats).to(dt)    # [B, 6, 6]
        own_sp_ty = self._g1_sp_types[own_sp_c].clamp(0, self.cfg.n_types - 1)  # [B, 6, 2]
        opp_sp_ty = self._g1_sp_types[opp_sp_c].clamp(0, self.cfg.n_types - 1)  # [B, 6, 2]
        own_mv_meta = F.embedding(own_mv_c, self._g1_mv_meta).to(dt)   # [B, 6, 4, 12]
        opp_mv_meta = F.embedding(opp_mv_c, self._g1_mv_meta).to(dt)   # [B, 6, 4, 12]

        own_mv_pres = own_mv_ids > 0
        opp_mv_pres = opp_mv_ids > 0
        opp_rev_b = opp_f[..., 0] > 0.5
        opp_act_b = opp_rev_b & (opp_f[..., 2] > 0.5)
        opp_act_w = opp_act_b.to(dt)                                   # [B, 6]
        opp_act_norm = opp_act_w / opp_act_w.sum(dim=-1, keepdim=True).clamp_min(1.0)

        # ---- 1. our_moves[0..3] [B, 4, d] ----
        act_mv_ids = own_mv_ids[:, 0]                                  # [B, 4]
        act_mv_c = own_mv_c[:, 0]
        act_mv_meta = own_mv_meta[:, 0]                                # [B, 4, 12]
        act_mv_pp = own_pp[:, 0]                                       # [B, 4]
        act_mv_pres = act_mv_ids > 0
        act_mv_ty = (act_mv_meta[..., 11] * 15.0).round().long().clamp(0, 15)  # [B, 4]
        act_mv_leg = (legal_u8[:, :4] > 0).to(dt)
        act_mv_rev = own_rev_mv[:, 0]
        act_pp0 = (act_mv_pres & (act_mv_pp <= 1e-6)).to(dt)
        act_pp1 = (act_mv_pres & (act_mv_pp > 1e-6) & (act_mv_pp <= 0.13)).to(dt)

        # Static STAB + type effectiveness vs current opp active (2 table lookups, zero damage loop)
        own_act_ty = own_sp_ty[:, 0]                                   # [B, 2]
        opp_act_idx = opp_act_w.argmax(dim=-1)                         # [B]
        opp_act_ty = opp_sp_ty[torch.arange(b, device=ids.device), opp_act_idx]  # [B, 2]
        mv_ty_cl = act_mv_ty.clamp(0, 14)
        is_stab = ((act_mv_ty == own_act_ty[:, 0:1]) | (act_mv_ty == own_act_ty[:, 1:2])).to(dt)
        d_t0 = opp_act_ty[:, 0:1].clamp(0, 14)
        d_t1 = opp_act_ty[:, 1:2]
        m0 = self._g1_type_chart[mv_ty_cl * 15 + d_t0].to(dt)
        has_t1 = (d_t1 < 15) & (d_t1 != d_t0)
        m1 = torch.where(has_t1, self._g1_type_chart[mv_ty_cl * 15 + d_t1.clamp(0, 14)].to(dt), torch.ones_like(m0))
        is_atk = (act_mv_meta[..., 0] > 0.0).to(dt)
        ty_eff = (m0 * m1) * is_atk
        is_imm = ((ty_eff <= 1e-4) & (is_atk > 0.5)).to(dt)
        is_se = (ty_eff >= 1.9).to(dt)

        move_in = torch.cat([
            self.move_emb(act_mv_c).to(dt),
            self.type_emb(act_mv_ty).to(dt),
            act_mv_meta,
            act_mv_pp.unsqueeze(-1),
            act_pp0.unsqueeze(-1),
            act_pp1.unsqueeze(-1),
            act_mv_leg.unsqueeze(-1),
            act_mv_rev.unsqueeze(-1),
            is_stab.unsqueeze(-1),
            (ty_eff / 4.0).unsqueeze(-1),
            is_imm.unsqueeze(-1),
            is_se.unsqueeze(-1),
        ], dim=-1)
        move_t = self.move_mlp(move_in) + self.role_our_move.to(dt)

        # ---- 2. our_mons[0..5] [B, 6, d] ----
        own_st15 = self._status_15(i["own_status"], own_ex[..., 0], own_ex[..., 1])
        own_ms_s, own_ms_g = self._encode_moveset(own_mv_ids, own_pp, own_mv_pres, own_rev_mv, own_mv_meta)
        own_in = torch.cat([
            self.species_emb(own_sp_c).to(dt),
            self.status_emb(own_st15).to(dt),
            self.type_emb(own_sp_ty).to(dt).flatten(-2),
            own_ms_s, own_ms_g,
            own_f[..., 0:6],
            own_sp_st,
            own_ex,
            own_rev_mon.unsqueeze(-1),
        ], dim=-1)
        own_t = self.own_mon_mlp(own_in)
        own_role = torch.cat([
            self.role_our_active.to(dt).view(1, 1, -1),
            self.role_our_bench.to(dt).view(1, 1, -1).expand(1, 5, -1),
        ], dim=1)
        own_t = own_t + own_role

        # ---- 3. opp_mons[0..5] [B, 6, d] ----
        opp_st15 = self._status_15(i["opp_status"], opp_ex[..., 4], opp_ex[..., 5])
        opp_ms_s, opp_ms_g = self._encode_moveset(opp_mv_ids, opp_pp, opp_mv_pres, opp_mv_pres.to(dt), opp_mv_meta)
        opp_in = torch.cat([
            self.species_emb(opp_sp_c).to(dt),
            self.status_emb(opp_st15).to(dt),
            self.type_emb(opp_sp_ty).to(dt).flatten(-2),
            opp_ms_s, opp_ms_g,
            opp_f,
            opp_sp_st * opp_rev_b.to(dt).unsqueeze(-1),
            opp_ex[..., 4:6],
        ], dim=-1)
        opp_t = self.opp_mon_mlp(opp_in)
        opp_act_u = opp_act_w.unsqueeze(-1)
        opp_t = opp_t + opp_act_u * self.role_opp_active.to(dt) + (1.0 - opp_act_u) * self.role_opp_bench.to(dt)

        # ---- 4. [FIELD] [B, 1, d] ----
        own_alive_frac = (own_f[..., 0] > 1e-6).to(dt).mean(dim=-1, keepdim=True)
        opp_alive_frac = (1.0 - (opp_rev_b & (opp_f[..., 1] <= 1e-6)).to(dt)).mean(dim=-1, keepdim=True)
        own_unrev_frac = (1.0 - own_rev_mon.mean(dim=-1, keepdim=True)).clamp_min(0.0)
        opp_unseen_frac = (1.0 - opp_rev_b.to(dt).mean(dim=-1, keepdim=True)).clamp_min(0.0)
        own_took_dmg = (-last_f[:, 4:5]).clamp_min(0.0)
        opp_took_dmg = (-last_f[:, 21:22]).clamp_min(0.0)
        last_mv = i["last"][:, 0:2].clamp(0, self.cfg.n_moves - 1)
        field_in = torch.cat([
            self.move_emb(last_mv).to(dt).flatten(-2),
            field_f,
            extra_f[..., 48:63],
            own_took_dmg, opp_took_dmg,
            own_alive_frac, opp_alive_frac, own_unrev_frac, opp_unseen_frac,
        ], dim=-1)
        field_t = (self.field_mlp(field_in) + self.role_field.to(dt)).unsqueeze(1)

        cls_t = self.cls_token.to(dt).view(1, 1, -1).expand(b, 1, -1)
        x = torch.cat([cls_t, field_t, move_t, own_t, opp_t], dim=1)   # [B, 18, d]
        return x, opp_act_norm


class OakNanoModel(_OakTinyBase):
    """~1.00M pure 18-token Pre-RMSNorm QK-Norm SwiGLU Transformer (d=128, L=5, H=4, ff=256)."""

    def __init__(self, cfg: OakTinyConfig = OakTinyConfig(arch="oak_nano")):
        super().__init__(cfg)
        d = cfg.d
        self.blocks = nn.ModuleList(
            OakSwiGLUBlock(d, cfg.heads, cfg.ff, cfg.rms_eps, qk_norm=cfg.qk_norm, manual_attn=cfg.manual_attn)
            for _ in range(cfg.layers)
        )
        self.final_norm = RMSNorm(d, eps=cfg.rms_eps)
        self.value_head = nn.Linear(d, 3)
        self.policy_q = nn.Linear(3 * d, d, bias=False)
        self.key_move = nn.Linear(d, d, bias=False)
        self.key_switch = nn.Linear(d, d, bias=False)
        if cfg.jepa_head and cfg.jepa_stochastic:
            self.jepa_head = StochasticActionJepaHead(
                d, d, proj_dim=cfg.jepa_proj_dim, n_codes=cfg.jepa_codes,
                rms_eps=cfg.rms_eps, val_refine=cfg.jepa_val_refine,
            )
        elif cfg.jepa_head:
            self.jepa_head = ActionJepaHead(
                d, d, proj_dim=cfg.jepa_proj_dim, rms_eps=cfg.rms_eps, val_refine=cfg.jepa_val_refine,
            )
        else:
            self.jepa_head = None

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
        K = torch.cat([self.key_move(our_moves), self.key_switch(our_bench)], dim=1)
        logits = torch.einsum("bd,bad->ba", q.float(), K.float()) * self.inv_sqrt_d
        legal = legal_u8 > 0
        return logits.masked_fill(~legal, float("-inf") if hard_mask else NEG_LOGIT)

    def forward_value(self, ids: torch.Tensor, floats: torch.Tensor, legal_u8: torch.Tensor | None = None, **_kw) -> torch.Tensor:
        if legal_u8 is None:
            legal_u8 = torch.ones((ids.shape[0], 9), dtype=torch.uint8, device=ids.device)
        if self.jepa_head is not None and self.cfg.jepa_val_refine:
            _, v = self.forward(ids, floats, legal_u8, hard_mask=False)
            return v
        x, _ = self._encode_tokens(ids, floats, legal_u8)
        for blk in self.blocks[:-1]:
            x = blk(x)
        cls = self.final_norm(self.blocks[-1].forward_cls_only(x))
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
        if value_only:
            return self.forward_value(ids, floats, legal_u8)
        x, opp_act_norm = self._encode_tokens(ids, floats, legal_u8)
        if policy_only:
            for blk in self.blocks[:-1]:
                x = blk(x)
            hp = self.final_norm(self.blocks[-1].forward_policy_only(x))
            logits = self._policy_from_tokens(
                hp[:, 0], hp[:, 1:5], hp[:, 5], hp[:, 6:11], hp[:, 11:17], opp_act_norm, legal_u8, hard_mask=hard_mask
            )
            return logits, None
        for blk in self.blocks:
            x = blk(x)
        h = self.final_norm(x)
        cls = h[:, 0]
        act_tokens = torch.cat([h[:, 2:6], h[:, 7:12]], dim=1)
        opp_active = (h[:, 12:18] * opp_act_norm.to(h.dtype).unsqueeze(-1)).sum(dim=1)
        active_ctx = torch.cat([h[:, 6], opp_active], dim=-1)
        value_logits = self.value_head(cls).float()
        policy_logits = self._policy_from_tokens(
            h[:, 1], h[:, 2:6], h[:, 6], h[:, 7:12], h[:, 12:18], opp_act_norm, legal_u8, hard_mask=hard_mask
        )
        v_jepa_all = None
        if self.jepa_head is not None and self.cfg.jepa_val_refine:
            value_logits, v_jepa_all = self.jepa_head.refine_value(
                cls, act_tokens, policy_logits, legal_u8, self.value_head, value_logits,
            )
        if return_aux:
            aux = {"cls": cls, "act_tokens": act_tokens, "active_ctx": active_ctx}
            if v_jepa_all is not None:
                aux["jepa_v_all"] = v_jepa_all
            return policy_logits, value_logits, None, aux
        if with_q:
            return policy_logits, value_logits, None
        return (policy_logits, value_logits, None) if return_h else (policy_logits, value_logits)


class OakPerceiverModel(_OakTinyBase):
    """~1.07M Bottleneck Transformer: 1-layer 18-token encoder (d=128) + 4-layer 4-token latent core (d_lat=128).

    Runs ~2.3x fewer FLOPs/node than OakNanoModel (~12M vs ~29M) by performing full 18x18 matchup cross-attention
    at Layer 0 and then 4 deep strategic layers strictly on [CLS, FIELD, OUR_ACTIVE, OPP_ACTIVE], with 100%
    power-of-2 Tensor Core alignment.
    """

    def __init__(self, cfg: OakTinyConfig = OakTinyConfig(arch="oak_perceiver", layers=1)):
        super().__init__(cfg)
        d = cfg.d
        dl = cfg.d_lat
        self.enc_blocks = nn.ModuleList(
            OakSwiGLUBlock(d, cfg.heads, cfg.ff, cfg.rms_eps, qk_norm=cfg.qk_norm, manual_attn=cfg.manual_attn)
            for _ in range(max(1, int(cfg.layers)))
        )
        self.enc_norm = RMSNorm(d, eps=cfg.rms_eps)
        self.lat_in = nn.Linear(d, dl, bias=False)
        self.blocks = nn.ModuleList(
            OakSwiGLUBlock(dl, cfg.lat_heads, cfg.lat_ff, cfg.rms_eps, qk_norm=cfg.qk_norm, manual_attn=cfg.manual_attn)
            for _ in range(max(1, int(cfg.lat_layers)))
        )
        self.final_norm = RMSNorm(dl, eps=cfg.rms_eps)
        self.value_head = nn.Linear(dl, 3)
        self.policy_q = nn.Linear(4 * dl, d, bias=False)
        self.key_move = nn.Linear(d, d, bias=False)
        self.key_switch = nn.Linear(d, d, bias=False)
        if cfg.jepa_head and cfg.jepa_stochastic:
            self.jepa_head = StochasticActionJepaHead(
                dl, d, proj_dim=cfg.jepa_proj_dim, n_codes=cfg.jepa_codes,
                rms_eps=cfg.rms_eps, val_refine=cfg.jepa_val_refine,
            )
        elif cfg.jepa_head:
            self.jepa_head = ActionJepaHead(
                dl, d, proj_dim=cfg.jepa_proj_dim, rms_eps=cfg.rms_eps, val_refine=cfg.jepa_val_refine,
            )
        else:
            self.jepa_head = None

    def _encode_to_latents(self, ids: torch.Tensor, floats: torch.Tensor, legal_u8: torch.Tensor):
        x, opp_act_norm = self._encode_tokens(ids, floats, legal_u8)
        for blk in self.enc_blocks:
            x = blk(x)
        he = self.enc_norm(x)
        opp_active = (he[:, 12:18] * opp_act_norm.to(he.dtype).unsqueeze(-1)).sum(dim=1, keepdim=True)
        # 4 core strategic tokens: [CLS, FIELD, OUR_ACTIVE, OPP_ACTIVE]
        lat = self.lat_in(torch.cat([he[:, 0:1], he[:, 1:2], he[:, 6:7], opp_active], dim=1))  # [B, 4, d_lat]
        return lat, he

    def forward_value(self, ids: torch.Tensor, floats: torch.Tensor, legal_u8: torch.Tensor | None = None, **_kw) -> torch.Tensor:
        if legal_u8 is None:
            legal_u8 = torch.ones((ids.shape[0], 9), dtype=torch.uint8, device=ids.device)
        if self.jepa_head is not None and self.cfg.jepa_val_refine:
            _, v = self.forward(ids, floats, legal_u8, hard_mask=False)
            return v
        lat, _ = self._encode_to_latents(ids, floats, legal_u8)
        for blk in self.blocks[:-1]:
            lat = blk(lat)
        cls = self.final_norm(self.blocks[-1].forward_cls_only(lat))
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
        if value_only:
            return self.forward_value(ids, floats, legal_u8)
        lat, he = self._encode_to_latents(ids, floats, legal_u8)
        for blk in self.blocks:
            lat = blk(lat)
        hl = self.final_norm(lat)  # [B, 4, d_lat]

        q = self.policy_q(hl.reshape(hl.shape[0], -1))                      # [B, d]
        K = torch.cat([self.key_move(he[:, 2:6]), self.key_switch(he[:, 7:12])], dim=1)  # [B, 9, d]
        logits = torch.einsum("bd,bad->ba", q.float(), K.float()) * self.inv_sqrt_d
        legal = legal_u8 > 0
        policy_logits = logits.masked_fill(~legal, float("-inf") if hard_mask else NEG_LOGIT)

        if policy_only:
            return policy_logits, None

        cls = hl[:, 0]
        act_tokens = torch.cat([he[:, 2:6], he[:, 7:12]], dim=1)
        active_ctx = torch.cat([hl[:, 2], hl[:, 3]], dim=-1)
        value_logits = self.value_head(cls).float()
        v_jepa_all = None
        if self.jepa_head is not None and self.cfg.jepa_val_refine:
            value_logits, v_jepa_all = self.jepa_head.refine_value(
                cls, act_tokens, policy_logits, legal_u8, self.value_head, value_logits,
            )
        if return_aux:
            aux = {"cls": cls, "act_tokens": act_tokens, "active_ctx": active_ctx}
            if v_jepa_all is not None:
                aux["jepa_v_all"] = v_jepa_all
            return policy_logits, value_logits, None, aux
        if with_q:
            return policy_logits, value_logits, None
        return (policy_logits, value_logits, None) if return_h else (policy_logits, value_logits)


def build_oak_tiny_model(cfg: OakTinyConfig) -> nn.Module:
    if cfg.arch == "oak_nano":
        return OakNanoModel(cfg)
    if cfg.arch == "oak_perceiver":
        return OakPerceiverModel(cfg)
    raise ValueError(f"Unknown tiny arch: {cfg.arch!r}")
