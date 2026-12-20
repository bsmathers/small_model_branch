"""The self-play model (~7.6M parameters: width 288, 7 layers, ff 864; SELFPLAY_DESIGN.md): one recurrent step per decision of one player.

Inputs (one environment row, selfplay/zig/src/env.zig): the board (ids / floats: the 1.3M model's input layout), the log
events since the player's previous decision (events [32, 12], n_events) and the carried state h_prev [d].

    log encoder   each event's 12 fields -> 32-wide embeddings, concatenated (384) -> MLP 384 -> 512 -> d -> LayerNorm; one
                  transformer layer over the events (position embeddings, padding masked) with a summary token
    core          16 tokens: carried state, log summary, 6 own Pokemon, 6 opponent Pokemon, field, value token; L pre-LayerNorm
                  transformer blocks (width d, 32-wide heads, feed-forward ff); the state token's output is the next state
    heads         value: 3 logits (this player wins / loses / ties) from the value token; policy: a pointer head over the 9
                  slots, score = query(state) . key(option) / sqrt(d), keys: moves = MLP(move embedding, PP, the active
                  Pokemon's output), switches = a projection of that reserve Pokemon's output; illegal slots masked
The board's "last turn" fields are not read: the log replaces them.

Optional v2 heads (Config flags; registered after every v1 module, so v1 checkpoints load into the shared part and v1's
optimizer state lines up with the first parameters):
    oppact_head   the opponent's action this turn (a move id, or n_moves + the species switched to), from the state token
    belief_heads  the opponent's unrevealed species (multi-label, state token) and each revealed opponent Pokemon's full
                  move set (multi-label, that Pokemon's token)
    critic        a privileged value head for training only: the value token's output (detached) plus the opponent's true
                  team and its action this turn; its own embeddings. Never used in play
    damage_matrix the environment's damage matrix (every own Pokemon against every revealed opponent, both ways: the
                  active-vs-active estimate of the field floats, for every pair) as 48 more inputs of each Pokemon's token: an own
                  Pokemon's row (its 4 moves against each opponent, each opponent's revealed moves against it), an opponent's
                  column likewise; zero-initialized projections, so a v1 model starts unchanged
    new_value_head  a new, bigger value head in place of v1's: LayerNorm, then value_layers x (512 -> GELU), then 3, on the
                  value token, freshly initialized (train it first with the network fixed: train_selfplay --value-warmup)
    cumulants     Ataraxos's "expected cumulants" (general value functions): from the value token (not detached: they shape the
                  network), the discounted sums of 6 per-decision quantities of the board the player sees (board_quantities:
                  HP lost, faints and statuses gained, each side) at 2 discounts (CUM_GAMMAS), standardized
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

# the environment's row layout (env.zig `flatten`: rmodel.Input order, then damage matrix, then v4 public extra features)
ID_SPLITS = (("own_species", 6), ("own_status", 6), ("own_moves", 24), ("opp_species", 6), ("opp_status", 6), ("opp_moves", 24), ("last", 6))
DAMAGE_FLOATS = 288
EXTRA_FLOATS = 63
V12_FLOATS = 66
FLOAT_SPLITS = (("own", 60), ("opp", 42), ("last", 34), ("field", 39), ("damage", DAMAGE_FLOATS), ("extra", EXTRA_FLOATS), ("v12", V12_FLOATS))
BOARD_FLOATS = 175  # (the 1.3M model's board floats; then damageMatrix [288], extraFeatures [63], and v12Features [66] in env.zig)
N_EVENT_FIELDS = 12
MAX_EVENTS = 32
# event fields (events.zig F): which embedding table each uses
EVENT_TABLES = ("kind", "side", "species", "side", "species", "move", "move", "status", "reason", "hp", "num", "flags")
EVENT_VOCAB = {"kind": 96, "side": 3, "species": 152, "move": 256, "status": 8, "reason": 256, "hp": 101, "num": 256, "flags": 256}


@dataclass
class Config:
    d: int = 288
    layers: int = 7
    ff: int = 864
    log_layers: int = 1
    event_emb: int = 32
    log_hidden: int = 512
    n_species: int = 152
    n_moves: int = 168
    n_status: int = 8
    emb: int = 16
    status_emb: int = 4
    oppact_head: bool = False
    belief_heads: bool = False
    critic: bool = False
    cumulants: bool = False
    damage_matrix: bool = False
    new_value_head: bool = False
    value_layers: int = 3  # (the new value head's hidden layers, 512 wide)
    extra_features: bool = False  # (v4 public features: opponent revealed move PP, sleep/Rest/confusion/bind/disable durations, speed)
    gated_memory: bool = False  # (v4 GRU-style residual update gate on carried state h)
    katago_heads: bool = False  # (v4 KataGo end-of-game aux heads: own/opp per-Pokemon alive & HP% + final HP/alive margin)

    @property
    def n_oppact(self) -> int:
        """The opponent-action classes: a move id, n_moves + a species id (a switch), and one 'none' class (last)."""
        return self.n_moves + self.n_species + 1

    @property
    def heads(self) -> int:
        return self.d // 32


def split_ids(ids: torch.Tensor) -> dict:
    ids_l = ids.long()
    out, i = {}, 0
    for name, n in ID_SPLITS:
        out[name] = ids_l[..., i:i + n]
        i += n
    out["own_moves"] = out["own_moves"].unflatten(-1, (6, 4))
    out["opp_moves"] = out["opp_moves"].unflatten(-1, (6, 4))
    return out


def split_floats(x: torch.Tensor) -> dict:
    out, i, total = {}, 0, x.shape[-1]
    for name, n in FLOAT_SPLITS:
        if i + n <= total:
            out[name] = x[..., i:i + n]
            i += n
        elif name in ("damage", "extra", "v12"):
            out[name] = x.new_zeros(*x.shape[:-1], n)
    out["own"] = out["own"].unflatten(-1, (6, 10))
    out["opp"] = out["opp"].unflatten(-1, (6, 7))
    return out


class Block(nn.Module):
    """Pre-LayerNorm transformer block; `mask` [B, N] marks padding (True = ignore)."""

    def __init__(self, d: int, heads: int, ff: int):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.norm2 = nn.LayerNorm(d)
        self.ff1 = nn.Linear(d, ff)
        self.ff2 = nn.Linear(ff, d)

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        b, n, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4)
        attn_mask = None if mask is None else ~mask[:, None, None, :]  # (True = attend)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        x = x + self.proj(a.transpose(1, 2).reshape(b, n, d))
        return x + self.ff2(F.gelu(self.ff1(self.norm2(x))))


class LogEncoder(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.tables = nn.ModuleDict({name: nn.Embedding(n, cfg.event_emb) for name, n in EVENT_VOCAB.items()})
        self.mlp = nn.Sequential(nn.Linear(N_EVENT_FIELDS * cfg.event_emb, cfg.log_hidden), nn.GELU(), nn.Linear(cfg.log_hidden, cfg.d), nn.LayerNorm(cfg.d))
        self.pos = nn.Parameter(torch.randn(MAX_EVENTS + 1, cfg.d) * 0.02)
        self.summary = nn.Parameter(torch.randn(cfg.d) * 0.02)
        self.blocks = nn.ModuleList(Block(cfg.d, cfg.heads, cfg.ff) for _ in range(cfg.log_layers))
        self.norm = nn.LayerNorm(cfg.d)

    def forward(self, events: torch.Tensor, n_events: torch.Tensor) -> torch.Tensor:
        """events [B, E, 12] (uint8), n_events [B] -> [B, d]."""
        b, e, _ = events.shape
        ev = events.long()
        fields = [self.tables[name](ev[..., i].clamp_max(EVENT_VOCAB[name] - 1)) for i, name in enumerate(EVENT_TABLES)]
        rows = self.mlp(torch.cat(fields, dim=-1))  # [B, E, d]
        x = torch.cat([self.summary.expand(b, 1, -1), rows], dim=1) + self.pos[: e + 1]
        pad = torch.arange(e, device=events.device)[None, :] >= n_events.long()[:, None]
        mask = torch.cat([torch.zeros(b, 1, dtype=torch.bool, device=events.device), pad], dim=1)
        for block in self.blocks:
            x = block(x, mask)
        return self.norm(x[:, 0])


class PrivCritic(nn.Module):
    """The privileged critic: its input is the value token's output (detached: the critic does not shape the network), the
    opponent's true team (env.zig writePrivate: per Pokemon species, 4 moves, status; exact HP, seen, active) and the
    opponent's action class this turn (Config.n_oppact; the last class: unknown)."""

    def __init__(self, cfg: Config):
        super().__init__()
        e = cfg.emb
        self.n_species, self.n_moves = cfg.n_species, cfg.n_moves
        self.species = nn.Embedding(cfg.n_species, e, padding_idx=0)
        self.moves = nn.Embedding(cfg.n_moves, e, padding_idx=0)
        self.status = nn.Embedding(8, 4)
        self.mon = nn.Sequential(nn.Linear(e + 4 * e + 4 + 3, 128), nn.GELU(), nn.Linear(128, 128))
        self.act = nn.Embedding(cfg.n_oppact, 32)
        self.head = nn.Sequential(nn.LayerNorm(cfg.d + 128 + 32), nn.Linear(cfg.d + 128 + 32, 256), nn.GELU(), nn.Linear(256, 3))

    def forward(self, feat: torch.Tensor, priv_ids: torch.Tensor, priv_floats: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        b = feat.shape[0]
        p = priv_ids.long().view(b, 6, 6)
        f = priv_floats.float().view(b, 6, 3)
        m = torch.cat([self.species(p[..., 0].clamp(0, self.n_species - 1)), self.moves(p[..., 1:5].clamp(0, self.n_moves - 1)).flatten(-2),
                       self.status(p[..., 5].clamp(0, 7)), f], dim=-1)
        present = (p[..., 0] > 0).float()[..., None]
        pooled = (self.mon(m) * present).sum(1) / present.sum(1).clamp_min(1.0)
        return self.head(torch.cat([feat.float(), pooled, self.act(act.long())], dim=-1))


CUM_NAMES = ("own HP lost", "own faints", "own statuses gained", "opp HP lost", "opp faints", "opp statuses gained")
CUM_GAMMAS = (0.7, 0.95)  # (horizons of ~3 and ~20 decisions)
N_CUM = len(CUM_NAMES) * len(CUM_GAMMAS)  # (outputs, ordered [gamma][quantity])


def board_quantities(ids: torch.Tensor, floats: torch.Tensor) -> torch.Tensor:
    """[..., 6] from a row's own view of the board (public information only): own HP (sum of the HP fractions), own Pokemon
    left, own Pokemon with a status (sleep, burn, freeze, paralysis, poison), and the same for the opponent, whose unrevealed
    Pokemon count as healthy and at full HP (teams of 6)."""
    ids, f = ids.long(), floats.float()
    own_sp, own_st, opp_sp, opp_st = ids[..., 0:6], ids[..., 6:12], ids[..., 36:42], ids[..., 42:48]
    own_hp = f[..., 0:60].unflatten(-1, (6, 10))[..., 0]
    opp_hp = f[..., 60:102].unflatten(-1, (6, 7))[..., 1]
    own_alive = (own_sp > 0) & (own_hp > 0)
    rev = opp_sp > 0
    opp_alive = rev & (opp_hp > 0)
    hidden = (6 - rev.sum(-1)).clamp_min(0).float()
    statused = lambda st, alive: ((st >= 1) & (st <= 6) & alive).sum(-1).float()  # noqa: E731
    return torch.stack([(own_hp * own_alive).sum(-1), own_alive.sum(-1).float(), statused(own_st, own_alive),
                        (opp_hp * opp_alive).sum(-1) + hidden, opp_alive.sum(-1).float() + hidden, statused(opp_st, opp_alive)], -1)


class CumulantHead(nn.Module):
    """The cumulant predictions, standardized: returns = mean + scale * net(x). mean and scale are buffers, set once from the
    first iteration's targets (zero until then)."""

    def __init__(self, d: int):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 256), nn.GELU(), nn.Linear(256, N_CUM))
        self.register_buffer("mean", torch.zeros(N_CUM))
        self.register_buffer("scale", torch.zeros(N_CUM))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def returns(self, x: torch.Tensor) -> torch.Tensor:
        return self.mean + self.scale * self.net(x).float()


class SelfPlayModel(nn.Module):
    N_TOKENS = 16
    OWN_SLICE = slice(2, 8)
    OPP_SLICE = slice(8, 14)
    VAL_IDX = 15

    def __init__(self, cfg: Config | None = None):
        super().__init__()
        self.cfg = cfg = cfg or Config()
        d = cfg.d
        self.species = nn.Embedding(cfg.n_species, cfg.emb, padding_idx=0)
        self.moves = nn.Embedding(cfg.n_moves, cfg.emb, padding_idx=0)
        self.status = nn.Embedding(cfg.n_status, cfg.status_emb)
        own_w = cfg.emb + 1 + cfg.status_emb + 1 + 4 + 4 * (cfg.emb + 1)
        opp_w = 1 + cfg.emb + 1 + cfg.status_emb + 1 + 4 + 4 * cfg.emb
        self.state_in = nn.Linear(d, d)
        self.own_in = nn.Linear(own_w, d)
        self.opp_in = nn.Linear(opp_w, d)
        self.field_in = nn.Linear(39, d)
        self.value_token = nn.Parameter(torch.randn(d) * 0.02)
        self.role = nn.Parameter(torch.randn(self.N_TOKENS, d) * 0.02)
        self.log = LogEncoder(cfg)
        self.blocks = nn.ModuleList(Block(d, cfg.heads, cfg.ff) for _ in range(cfg.layers))
        self.final_norm = nn.LayerNorm(d)
        if cfg.new_value_head:
            layers, width = [nn.LayerNorm(d)], d
            for _ in range(cfg.value_layers):
                layers += [nn.Linear(width, 512), nn.GELU()]
                width = 512
            self.value_head = nn.Sequential(*layers, nn.Linear(width, 3))
        else:
            self.value_head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 256), nn.GELU(), nn.Linear(256, 3))
        self.query = nn.Linear(d, d)
        self.move_key = nn.Sequential(nn.Linear(cfg.emb + 1 + d, d), nn.GELU(), nn.Linear(d, d))
        self.switch_key = nn.Linear(d, d)
        # the share of the value loss's gradient that reaches the shared trunk through the value token (the value head itself
        # gets all of it): a setting of the run, not of the weights (distillation uses 0.25, as the 1.3M recipe did; self-play 1)
        self.value_trunk_scale = 1.0
        # v2 heads (after every v1 module: see the module docstring)
        if cfg.oppact_head:
            self.oppact = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, cfg.n_oppact))
        if cfg.belief_heads:
            self.belief_species = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, cfg.n_species))
            self.belief_moves = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, cfg.n_moves))
        if cfg.critic:
            self.critic = PrivCritic(cfg)
        if cfg.cumulants:
            self.cumulant = CumulantHead(d)
        if cfg.damage_matrix:
            self.dmg_own_in = nn.Linear(48, d)
            self.dmg_opp_in = nn.Linear(48, d)
            for lin in (self.dmg_own_in, self.dmg_opp_in):
                nn.init.zeros_(lin.weight)
                nn.init.zeros_(lin.bias)
        if cfg.extra_features:
            self.extra_own_in = nn.Linear(2, d)
            self.extra_opp_in = nn.Linear(6, d)
            self.extra_field_in = nn.Linear(15, d)
            for lin in (self.extra_own_in, self.extra_opp_in, self.extra_field_in):
                nn.init.zeros_(lin.weight)
                nn.init.zeros_(lin.bias)
        if cfg.gated_memory:
            # GRU-style residual update gate: h = (1 - z) * h_prev + z * h_raw.
            # Zero weight + high bias starts near z = 1 for safe checkpoint upgrades; call reset_v4_inputs() for fresh models.
            self.mem_gate = nn.Linear(2 * d, d)
            nn.init.zeros_(self.mem_gate.weight)
            nn.init.constant_(self.mem_gate.bias, 3.0)
        if cfg.katago_heads:
            # v4 KataGo end-of-game ownership (alive logit, remaining HP% logit) per Pokemon token & final game margins on value token
            self.katago_own = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2))
            self.katago_opp = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2))
            self.katago_margin = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 2))

    def reset_v4_inputs(self) -> None:
        """Standard init for input projections & memory gate on freshly initialized (non-warm-started) v4 models."""
        for name in ("dmg_own_in", "dmg_opp_in", "extra_own_in", "extra_opp_in", "extra_field_in"):
            if hasattr(self, name):
                getattr(self, name).reset_parameters()
        if hasattr(self, "mem_gate"):
            nn.init.xavier_uniform_(self.mem_gate.weight, gain=0.2)
            nn.init.constant_(self.mem_gate.bias, 1.0)

    def new_head_parameters(self) -> list:
        """The v2/v4 heads' parameters (absent from v1 checkpoints)."""
        out = []
        for name in ("oppact", "belief_species", "belief_moves", "critic", "cumulant", "dmg_own_in", "dmg_opp_in",
                     "extra_own_in", "extra_opp_in", "extra_field_in", "mem_gate",
                     "katago_own", "katago_opp", "katago_margin"):
            if hasattr(self, name):
                out += list(getattr(self, name).parameters())
        if self.cfg.new_value_head:  # (a new value head: also clipped on its own, and trained in the value warm-up)
            out += list(self.value_head.parameters())
        return out

    def input_parameters(self) -> list:
        """The new parameters on the input/state side (they change what the network computes, so the policy too).
        The warm-ups do not train them (only output heads train while the policy is held fixed)."""
        out = []
        for name in ("dmg_own_in", "dmg_opp_in", "extra_own_in", "extra_opp_in", "extra_field_in", "mem_gate"):
            if hasattr(self, name):
                out += list(getattr(self, name).parameters())
        return out

    def board_tokens(self, ids: dict, floats: dict) -> torch.Tensor:
        sp, mv, st = self.species, self.moves, self.status
        own = torch.cat([
            sp(ids["own_species"]), floats["own"][..., 0:1], st(ids["own_status"]), floats["own"][..., 1:2], floats["own"][..., 2:6],
            torch.cat([mv(ids["own_moves"]), floats["own"][..., 6:10, None]], dim=-1).flatten(-2),
        ], dim=-1)
        opp = torch.cat([
            floats["opp"][..., 0:1], sp(ids["opp_species"]), floats["opp"][..., 1:2], st(ids["opp_status"]), floats["opp"][..., 2:3],
            floats["opp"][..., 3:7], mv(ids["opp_moves"]).flatten(-2),
        ], dim=-1)
        own_t, opp_t = self.own_in(own), self.opp_in(opp)
        field_t = self.field_in(floats["field"])
        if self.cfg.damage_matrix:
            dm = floats["damage"].unflatten(-1, (6, 6, 8))  # [B, own i, opp j, (i's moves vs j, j's moves vs i)]
            own_t = own_t + self.dmg_own_in(dm.flatten(-2))  # (row i: per opponent j, 8 values)
            opp_t = opp_t + self.dmg_opp_in(dm.transpose(-3, -2).flatten(-2))  # (column j: per own i, 8 values)
        if self.cfg.extra_features:
            ex = floats["extra"]
            own_t = own_t + self.extra_own_in(ex[..., 0:12].unflatten(-1, (6, 2)))
            opp_t = opp_t + self.extra_opp_in(ex[..., 12:48].unflatten(-1, (6, 6)))
            field_t = field_t + self.extra_field_in(ex[..., 48:63])
        return torch.cat([own_t, opp_t, field_t[..., None, :]], dim=-2)  # [B, 13, d]

    def step(self, ids: torch.Tensor, floats: torch.Tensor, events: torch.Tensor, n_events: torch.Tensor, legal: torch.Tensor,
             h_prev: torch.Tensor, features: bool = False):
        """One decision for a batch of rows. Returns (policy logits [B, 9] with illegal slots at -inf, value logits [B, 3],
        next state [B, d]), and with features=True also every token's output [B, 16, d] (the v2 heads read it)."""
        i, f = split_ids(ids), split_floats(floats)
        b = ids.shape[0]
        board = self.board_tokens(i, f)
        update = self.log(events, n_events)
        x = torch.cat([self.state_in(h_prev)[:, None], update[:, None], board, self.value_token.expand(b, 1, -1)], dim=1) + self.role
        for block in self.blocks:
            x = block(x)
        x = self.final_norm(x)
        h = x[:, 0]
        if self.cfg.gated_memory:
            hp = h_prev.to(h.dtype)
            z = torch.sigmoid(self.mem_gate(torch.cat([hp, h], dim=-1)))
            h = (1.0 - z) * hp + z * h
        vx = x[:, -1]
        if self.value_trunk_scale != 1.0:
            vx = vx * self.value_trunk_scale + vx.detach() * (1.0 - self.value_trunk_scale)
        value = self.value_head(vx)
        # pointer head: moves 0-3 (the active Pokemon, own token 0), switches 4-8 (own tokens 1-5)
        active = x[:, 2]
        move_in = torch.cat([self.moves(i["own_moves"][:, 0]), f["own"][:, 0, 6:10, None], active[:, None].expand(-1, 4, -1)], dim=-1)
        keys = torch.cat([self.move_key(move_in), self.switch_key(x[:, 3:8])], dim=1)  # [B, 9, d]
        logits = torch.einsum("bd,bsd->bs", self.query(h), keys) / math.sqrt(self.cfg.d)
        logits = logits.float().masked_fill(legal == 0, float("-inf"))
        if features:
            return logits, value.float(), h, x
        return logits, value.float(), h


EVENT_CAP = 16  # the event slots the model reads: a decision never had more than 14 events in 134k replay decisions


def trim_events(events: torch.Tensor, n_events: torch.Tensor, cap: int = EVENT_CAP) -> tuple[torch.Tensor, torch.Tensor]:
    """The latest `cap` of a row's events (the environment keeps up to 32; the oldest are dropped first when a row has more,
    as the environment does at 32): [..., E, 12] -> [..., cap, 12]. The model's output is the same as on all the slots
    whenever a row has at most `cap` events (the padding is masked), at a fraction of the log encoder's cost."""
    E = events.shape[-2]
    if E <= cap:
        return events, n_events
    n = n_events.long()
    start = (n - cap).clamp_min(0)
    idx = (start.unsqueeze(-1) + torch.arange(cap, device=events.device)).clamp_max(E - 1)
    idx = idx.unsqueeze(-1).expand(*idx.shape, events.shape[-1])
    return torch.gather(events, -2, idx), n.clamp_max(cap).to(n_events.dtype)


def katago_targets(
    ids: torch.Tensor,
    floats: torch.Tensor,
    valid: torch.Tensor,
    first: torch.Tensor,
    ended: torch.Tensor,
    outcome: torch.Tensor,
    resigned: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Compute KataGo-style end-of-game ownership & margin auxiliary labels for finished decisive games in a rollout.

    Inputs:
      ids     [T, R, IDS]     (int16)
      floats  [T, R, FLOATS]  (float16/32)
      valid   [T, R]          (bool: training-valid decisions)
      first   [T, R]          (bool: first decision of a game for that row)
      ended   [T, G]          (bool: game g ended after step t)
      outcome [T, G]          (int8: +1 P1 won, -1 P2 won, 0 tie/cutoff)

    Returns dict on the same device:
      kt_own     [T, R, 6, 2]  float16: (end_alive, end_hp) matched by species to own tokens 0..5
      kt_own_m   [T, R, 6]     bool: valid own slot mask
      kt_opp     [T, R, 6, 2]  float16: (end_alive, end_hp) matched by species to revealed opp tokens 0..5
      kt_opp_m   [T, R, 6]     bool: valid revealed opp slot mask
      kt_margin  [T, R, 2]     float16: ((own_hp - opp_hp)/6, (own_alive - opp_alive)/6) in [-1, 1]
      kt_ok      [T, R]        bool: True on valid decisions belonging to a decisively finished game
    """
    T, R = valid.shape
    dev = valid.device
    own_sp = ids[..., 0:6]  # int16
    opp_sp = ids[..., 36:42]  # int16
    own_hp = floats[..., 0:60].float().unflatten(-1, (6, 10))[..., 0].clamp(0.0, 1.0)
    rows_ar = torch.arange(R, device=dev)
    game = rows_ar // 2
    player_is_p1 = (rows_ar & 1) == 0
    opp_idx = rows_ar ^ 1

    # Precompute [T, R] per-row ended / outcome / resigned once outside the loops
    ended_r = ended[:, game]  # [T, R] bool
    out_r = outcome[:, game]  # [T, R] int8
    mine_r = torch.where(player_is_p1[None, :], out_r, -out_r)  # [T, R] int8
    res_r = resigned[:, game] if resigned is not None else None

    # Forward pass: latest non-empty own team snapshot per row within the current game (zero host syncs)
    snap_sp = torch.empty(T, R, 6, dtype=own_sp.dtype, device=dev)
    snap_hp = torch.empty(T, R, 6, dtype=torch.float32, device=dev)
    zero_sp = torch.zeros(R, 6, dtype=own_sp.dtype, device=dev)
    zero_hp = torch.zeros(R, 6, dtype=torch.float32, device=dev)
    last_sp = zero_sp
    last_hp = zero_hp
    has_obs_all = own_sp[:, :, 0] > 0
    for t in range(T):
        reset = first[t] if t == 0 else (first[t] | ended_r[t - 1])
        last_sp = torch.where(reset[:, None], zero_sp, last_sp)
        last_hp = torch.where(reset[:, None], zero_hp, last_hp)
        has_obs = has_obs_all[t]
        last_sp = torch.where(has_obs[:, None], own_sp[t], last_sp)
        last_hp = torch.where(has_obs[:, None], own_hp[t], last_hp)
        snap_sp[t] = last_sp
        snap_hp[t] = last_hp

    # Backward pass: propagate each decisively finished game's terminal state (zero GPU->CPU syncs!)
    end_own_sp = torch.empty(T, R, 6, dtype=own_sp.dtype, device=dev)
    end_own_hp = torch.empty(T, R, 6, dtype=torch.float32, device=dev)
    end_opp_sp = torch.empty(T, R, 6, dtype=own_sp.dtype, device=dev)
    end_opp_hp = torch.empty(T, R, 6, dtype=torch.float32, device=dev)
    kt_margin = torch.zeros(T, R, 2, dtype=torch.float16, device=dev)
    kt_ok = torch.zeros(T, R, dtype=torch.bool, device=dev)

    has_end = torch.zeros(R, dtype=torch.bool, device=dev)
    cur_own_sp = zero_sp
    cur_own_hp = zero_hp
    cur_opp_sp = zero_sp
    cur_opp_hp = zero_hp
    cur_margin = torch.zeros(R, 2, dtype=torch.float32, device=dev)

    for t in range(T - 1, -1, -1):
        if t + 1 < T:
            # Never propagate terminal targets backward across a game boundary (e.g. early resignation -> next game)
            reset_next = first[t + 1] | first[t + 1][opp_idx]
            has_end = has_end & ~reset_next
        r_ended = ended_r[t]
        mine = mine_r[t]
        s_sp, s_hp = snap_sp[t], snap_hp[t]
        o_sp, o_hp = s_sp[opp_idx], s_hp[opp_idx]
        good = (mine != 0) & (s_sp[:, 0] > 0) & (o_sp[:, 0] > 0)
        if res_r is not None:
            good = good & (~res_r[t])
        has_end = torch.where(r_ended, good, has_end)
        new_own_hp = torch.where((mine > 0)[:, None], s_hp, zero_hp)
        new_opp_hp = torch.where((mine < 0)[:, None], o_hp, zero_hp)
        r_end_2d = r_ended[:, None]
        cur_own_sp = torch.where(r_end_2d, s_sp, cur_own_sp)
        cur_own_hp = torch.where(r_end_2d, new_own_hp, cur_own_hp)
        cur_opp_sp = torch.where(r_end_2d, o_sp, cur_opp_sp)
        cur_opp_hp = torch.where(r_end_2d, new_opp_hp, cur_opp_hp)
        hp_m = (new_own_hp.sum(-1) - new_opp_hp.sum(-1)) * (1.0 / 6.0)
        al_m = ((new_own_hp > 0).float().sum(-1) - (new_opp_hp > 0).float().sum(-1)) * (1.0 / 6.0)
        cur_margin = torch.where(r_end_2d, torch.stack([hp_m, al_m], -1), cur_margin)

        ok_t = valid[t] & has_end
        kt_ok[t] = ok_t
        end_own_sp[t] = cur_own_sp
        end_own_hp[t] = cur_own_hp
        end_opp_sp[t] = cur_opp_sp
        end_opp_hp[t] = cur_opp_hp
        kt_margin[t] = torch.where(ok_t[:, None], cur_margin.half(), 0.0)

    # Single vectorized species-match over ONLY the ok rows (one sync, zero wasted work on unfinished games)
    kt_own = torch.zeros(T, R, 6, 2, dtype=torch.float16, device=dev)
    kt_own_m = torch.zeros(T, R, 6, dtype=torch.bool, device=dev)
    kt_opp = torch.zeros(T, R, 6, 2, dtype=torch.float16, device=dev)
    kt_opp_m = torch.zeros(T, R, 6, dtype=torch.bool, device=dev)

    ok_idx = torch.nonzero(kt_ok.reshape(-1), as_tuple=False).squeeze(1)
    if ok_idx.numel() > 0:
        sp_ok = own_sp.reshape(-1, 6).index_select(0, ok_idx)
        e_own_sp = end_own_sp.reshape(-1, 6).index_select(0, ok_idx)
        e_own_hp = end_own_hp.reshape(-1, 6).index_select(0, ok_idx)
        m_own = (sp_ok[:, :, None] == e_own_sp[:, None, :]) & (sp_ok[:, :, None] > 0)
        k_own = m_own.to(torch.int8).argmax(-1)
        hp_o = e_own_hp.gather(1, k_own)
        al_o = (hp_o > 0).float()
        kt_own.reshape(-1, 6, 2).index_copy_(0, ok_idx, torch.stack([al_o, hp_o], -1).half())
        kt_own_m.reshape(-1, 6).index_copy_(0, ok_idx, m_own.any(-1))

        osp_ok = opp_sp.reshape(-1, 6).index_select(0, ok_idx)
        e_opp_sp = end_opp_sp.reshape(-1, 6).index_select(0, ok_idx)
        e_opp_hp = end_opp_hp.reshape(-1, 6).index_select(0, ok_idx)
        m_opp = (osp_ok[:, :, None] == e_opp_sp[:, None, :]) & (osp_ok[:, :, None] > 0)
        k_opp = m_opp.to(torch.int8).argmax(-1)
        hp_p = e_opp_hp.gather(1, k_opp)
        al_p = (hp_p > 0).float()
        kt_opp.reshape(-1, 6, 2).index_copy_(0, ok_idx, torch.stack([al_p, hp_p], -1).half())
        kt_opp_m.reshape(-1, 6).index_copy_(0, ok_idx, m_opp.any(-1))

    return {
        "kt_own": kt_own, "kt_own_m": kt_own_m,
        "kt_opp": kt_opp, "kt_opp_m": kt_opp_m,
        "kt_margin": kt_margin, "kt_ok": kt_ok,
    }


def katago_step_loss(model, feat: torch.Tensor, aux: dict, row_w: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-step KataGo end-state loss sum & count from transformer features [B, N_TOKENS, d] and sliced aux dict.

    Returns (loss_sum, count) where loss_sum / count.clamp_min(1) is ~0.3-0.6 (same scale as value CE).
    """
    ok = aux["kt_ok"].float()  # [B]
    if row_w is not None:
        ok = ok * row_w.float()
    own_logits = model.katago_own(feat[:, model.OWN_SLICE]).float()  # [B, 6, 2]
    opp_logits = model.katago_opp(feat[:, model.OPP_SLICE]).float()  # [B, 6, 2]
    margin_pred = torch.tanh(model.katago_margin(feat[:, model.VAL_IDX]).float())  # [B, 2]

    own_bce = F.binary_cross_entropy_with_logits(own_logits, aux["kt_own"].float(), reduction="none").mean(-1)  # [B, 6]
    own_m = aux["kt_own_m"].float()
    own_per = (own_bce * own_m).sum(-1) / own_m.sum(-1).clamp_min(1.0)

    opp_bce = F.binary_cross_entropy_with_logits(opp_logits, aux["kt_opp"].float(), reduction="none").mean(-1)  # [B, 6]
    opp_m = aux["kt_opp_m"].float()
    opp_has = (opp_m.sum(-1) > 0).float()
    opp_per = (opp_bce * opp_m).sum(-1) / opp_m.sum(-1).clamp_min(1.0)

    margin_mse = 2.0 * (margin_pred - aux["kt_margin"].float()).pow(2).mean(-1)  # [B]

    # Combine per-decision: if no opp Pokemon revealed yet, reweight own + margin cleanly
    per_dec = 0.4 * own_per + 0.4 * opp_per * opp_has + 0.2 * margin_mse
    return (per_dec * ok).sum(), ok.sum()


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
