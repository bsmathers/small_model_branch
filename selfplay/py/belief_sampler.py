"""GPU-batched causal opponent-team (and symmetric public own-team) belief model & sampler.

Ports the Gen 1 OU trajectory belief GRU + Gumbel-Top-K legal team completion sampler from
`pkmn-search/src/{belief.zig,tokenizer.zig,public_state.zig}` directly into PyTorch using the
copied model artifacts in `selfplay/models/belief/`.

Zero-leak contract:
  - `BatchedBeliefTracker.update_from_obs` ONLY ever reads `obs` at the searching player's rows
    `cand_rows = 2 * g + my_side`. It NEVER touches the opponent's observation rows.
  - For opponent team sampling (`target="opp"` -> B0..B_{W-1}), the GRU consumes the causal public
    frame `(p1 = me, p2 = opp)` and conditions Gumbel Top-K on `opp_species` / `opp_moves`.
  - For symmetric own-team sampling (`target="own"` -> A1..A_{nA-1} in 3x3 ExMMD), the GRU
    consumes the swapped strictly-public frame `(p1 = opp, p2 = me)` using ONLY `v12`'s
    publicly-revealed flags (`own_revealed_mon[6]`, `own_revealed_move[6, 4]`) — zero leakage of
    our unrevealed bench or unrevealed moves into the opponent's belief of us!
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from gen1_tables import GEN1_TYPES, load_gen1_tables
from model import BOARD_FLOATS, DAMAGE_FLOATS, EXTRA_FLOATS, V12_FLOATS

HERE = Path(__file__).resolve().parent
SELFPLAY_DIR = HERE.parent
DEFAULT_BELIEF_DIR = SELFPLAY_DIR / "models" / "belief"
DEFAULT_TABLES_DIR = SELFPLAY_DIR / "data" / "tables"

PAD_ID = 0
UNK_ID = 1
LN_EPS = 1e-5
TEAM_SIZE = 6
MOVE_SLOTS = 4

# Offsets into flattened `obs["floats"]` (see env.zig `flatten` & model.py `FLOAT_SPLITS`)
_OWN_F_OFF = 0                                   # [6, 10]: hp, act, atk, def, spe, spa, 4*pp
_OPP_F_OFF = 60                                  # [6, 7] : seen, hp, act, atk, def, spe, spa
_LAST_F_OFF = 102                                # [34]
_FIELD_F_OFF = 136                               # [39]: [18]=own_alive/6, [19]=opp_rem/6, [20]=own_force_switch
_V12_F_OFF = BOARD_FLOATS + DAMAGE_FLOATS + EXTRA_FLOATS  # [66]: [0..6]=own_rev_mon, [6..30]=own_rev_move

# rnative.Status enum -> belief status string
_STATUS_NAMES = ("nostatus", "slp", "brn", "frz", "par", "psn", "tox", "nostatus")


# --------------------------------------------------------------------------- #
# Exact JSON Tokenizer (for golden parity verification against tokenizer.zig)
# --------------------------------------------------------------------------- #

def _scalar_text(value: Any) -> str:
    if value is None:
        return "None"
    if isinstance(value, bool):
        return "True" if value else "False"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if value == math.trunc(value) and abs(value) < 1e15:
            return str(int(value))
        return repr(value)
    if isinstance(value, str):
        return value
    return ""


def public_tokens_from_json(value: Any, prefix: str, out: list[str]) -> None:
    """Exact port of `tokenizer.zig:publicTokens`."""
    if isinstance(value, dict):
        for key in sorted(k for k in value.keys() if k != "frame"):
            child = key if not prefix else f"{prefix}.{key}"
            public_tokens_from_json(value[key], child, out)
    elif isinstance(value, list):
        child = f"{prefix}[]"
        for item in value:
            public_tokens_from_json(item, child, out)
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        if prefix.endswith("hp_pct"):
            # Zig `@round` is round-half-away-from-zero (for non-negative v, floor(v*20 + 0.5))
            bucket = int(max(0, min(20, math.floor(float(value) * 20.0 + 0.5))))
            out.append(f"{prefix}={bucket}")
        else:
            out.append(f"{prefix}={_scalar_text(value)}")
    else:
        out.append(f"{prefix}={_scalar_text(value)}")


def encode_json_frames(vocab: dict[str, int], frames: list[dict[str, Any]]) -> list[list[int]]:
    """Exact port of `tokenizer.zig:encodeFrames`."""
    encoded: list[list[int]] = []
    for idx, frame in enumerate(frames):
        toks: list[str] = []
        public_tokens_from_json(frame["public_state"], "", toks)
        if idx > 0:
            prev = frames[idx - 1]
            toks.append(f"previous.own_action={_scalar_text(prev.get('own_action'))}")
            toks.append(f"previous.opponent_action={_scalar_text(prev.get('opponent_action'))}")
        ids = [vocab.get(t, UNK_ID) for t in toks]
        if not ids:
            ids = [UNK_ID]
        encoded.append(ids)
    return encoded


# --------------------------------------------------------------------------- #
# PyTorch Trajectory Belief GRU Model (bit-exact with belief.zig)
# --------------------------------------------------------------------------- #

class TrajectoryBeliefModel(nn.Module):
    """Exact PyTorch port of `pkmn-search/src/belief.zig` Model."""

    def __init__(self, model_dir: str | Path = DEFAULT_BELIEF_DIR):
        super().__init__()
        self.model_dir = Path(model_dir)
        manifest_path = self.model_dir / "manifest.txt"
        weights_path = self.model_dir / "weights.bin"
        meta_path = self.model_dir / "training_metadata.json"
        legal_path = self.model_dir / "gen1ou_legal.json"

        cfg: dict[str, int] = {}
        tensors: dict[str, tuple[int, int, int]] = {}
        for line in manifest_path.read_text().splitlines():
            parts = line.split()
            if not parts:
                continue
            if parts[0] == "config":
                cfg[parts[1]] = int(parts[2])
            elif parts[0] == "tensor":
                tensors[parts[1]] = (int(parts[2]), int(parts[3]), int(parts[4]))

        self.vocab_size = cfg["input_vocab_size"]
        self.species_count = cfg["species_count"]
        self.move_count = cfg["move_count"]
        self.embedding_dim = cfg["embedding_dim"]
        self.hidden_dim = cfg["hidden_dim"]

        blob = np.fromfile(weights_path, dtype="<f4")

        def _get(name: str, shape: tuple[int, ...]) -> torch.Tensor:
            rows, cols, off = tensors[name]
            n = rows * cols
            arr = blob[off : off + n].copy()
            return torch.from_numpy(arr.reshape(shape))

        v, s, m, e, h = self.vocab_size, self.species_count, self.move_count, self.embedding_dim, self.hidden_dim

        self.token_embedding = nn.Embedding(v, e, padding_idx=PAD_ID)
        self.frame_norm = nn.LayerNorm(e, eps=LN_EPS)
        self.gru_cell = nn.GRUCell(e, h)
        self.species_head = nn.Linear(h, s)
        self.species_embedding = nn.Parameter(torch.empty(s, h))
        self.move0 = nn.Linear(h, h)
        self.move2 = nn.LayerNorm(h, eps=LN_EPS)
        self.move3 = nn.Linear(h, m)

        with torch.no_grad():
            self.token_embedding.weight.copy_(_get("token_embedding.weight", (v, e)))
            self.frame_norm.weight.copy_(_get("frame_norm.weight", (e,)))
            self.frame_norm.bias.copy_(_get("frame_norm.bias", (e,)))
            self.gru_cell.weight_ih.copy_(_get("encoder.weight_ih_l0", (3 * h, e)))
            self.gru_cell.weight_hh.copy_(_get("encoder.weight_hh_l0", (3 * h, h)))
            self.gru_cell.bias_ih.copy_(_get("encoder.bias_ih_l0", (3 * h,)))
            self.gru_cell.bias_hh.copy_(_get("encoder.bias_hh_l0", (3 * h,)))
            self.species_head.weight.copy_(_get("species_head.weight", (s, h)))
            self.species_head.bias.copy_(_get("species_head.bias", (s,)))
            self.species_embedding.copy_(_get("species_embedding.weight", (s, h)))
            self.move0.weight.copy_(_get("move_head.0.weight", (h, h)))
            self.move0.bias.copy_(_get("move_head.0.bias", (h,)))
            self.move2.weight.copy_(_get("move_head.2.weight", (h,)))
            self.move2.bias.copy_(_get("move_head.2.bias", (h,)))
            self.move3.weight.copy_(_get("move_head.3.weight", (m, h)))
            self.move3.bias.copy_(_get("move_head.3.bias", (m,)))

        meta = json.loads(meta_path.read_text())
        self.input_vocab: dict[str, int] = {k: int(val) for k, val in meta["input_vocab"].items()}
        self.species_list: list[str] = list(meta["species"])
        self.move_list: list[str] = list(meta["moves"])
        self.species_to_idx: dict[str, int] = {name: i for i, name in enumerate(self.species_list)}
        self.move_to_idx: dict[str, int] = {name: i for i, name in enumerate(self.move_list)}
        self.legal_dict: dict[str, list[str]] = json.loads(legal_path.read_text())
        self.eval()

    @torch.no_grad()
    def step_frames(self, h_prev: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
        """Advance GRU hidden state `h_prev [B, H]` by one frame of padded `token_ids [B, L]` (0 = PAD)."""
        mask = (token_ids != PAD_ID).unsqueeze(-1).float()  # [B, L, 1]
        emb = self.token_embedding(token_ids) * mask        # [B, L, E]
        cnt = mask.sum(dim=1).clamp_min(1.0)                # [B, 1]
        x = self.frame_norm(emb.sum(dim=1) / cnt)           # [B, E]
        return self.gru_cell(x, h_prev)

    @torch.no_grad()
    def marginals(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute `(species_probs [B, 134], move_probs [B, 134, 108])` from hidden state `h [B, 256]`."""
        sp_probs = torch.sigmoid(self.species_head(h))  # [B, S]
        # state[b, s, :] = h[b, :] + species_embedding[s, :]
        state = h.unsqueeze(1) + self.species_embedding.unsqueeze(0)  # [B, S, H]
        a = F.gelu(self.move0(state), approximate="none")
        a = self.move2(a)
        mv_probs = torch.sigmoid(self.move3(a))         # [B, S, M]
        return sp_probs, mv_probs

    @torch.no_grad()
    def infer_sequence(self, frames: list[list[int]], device: torch.device | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Run a single trajectory of token-id lists from zero state (for golden verification)."""
        dev = device or self.species_embedding.device
        h = torch.zeros((1, self.hidden_dim), dtype=torch.float32, device=dev)
        for frame in frames:
            tok = torch.tensor([frame], dtype=torch.long, device=dev)
            h = self.step_frames(h, tok)
        sp, mv = self.marginals(h)
        return sp[0].cpu().numpy(), mv[0].cpu().numpy()


# --------------------------------------------------------------------------- #
# Batched Live Public Belief Tracker + Vectorized Gumbel-Top-K Team Sampler
# --------------------------------------------------------------------------- #

class BatchedBeliefTracker:
    """Maintains causal GRU belief states across `n_games` live games & samples legal Gen 1 OU teams.

    Tracks:
      - `h_opp [n_games, 256]`: searching player's causal belief of opponent's team (`p1=me, p2=opp`).
      - `h_own [n_games, 256]`: opponent's causal belief of our team (`p1=opp, p2=me`), built
        strictly from publicly revealed flags in `obs[cand_row]` (when `track_own=True`).
    """

    def __init__(
        self,
        n_games: int,
        device: torch.device,
        *,
        model_dir: str | Path = DEFAULT_BELIEF_DIR,
        tables_dir: str | Path = DEFAULT_TABLES_DIR,
        track_own: bool = False,
        model: TrajectoryBeliefModel | None = None,
    ):
        self.n_games = int(n_games)
        self.device = device
        self.track_own = bool(track_own)
        self.model = model if model is not None else TrajectoryBeliefModel(model_dir).to(device)
        self.model.eval()
        self._build_lookup_tables(Path(tables_dir))

        H = self.model.hidden_dim
        self.h_opp = torch.zeros((self.n_games, H), dtype=torch.float32, device=device)
        self.h_own = torch.zeros((self.n_games, H), dtype=torch.float32, device=device) if self.track_own else None
        self.frame_cnt = np.zeros((self.n_games,), dtype=np.int32)
        # Per-game public active species & last move tracking (0 = none), indexed [g, 0=me / 1=opp]
        self._prev_active_sp = np.zeros((self.n_games, 2), dtype=np.int32)
        self._last_mv_since_sw = np.zeros((self.n_games, 2), dtype=np.int32)

    def _build_lookup_tables(self, tables_dir: Path) -> None:
        m = self.model
        vocab = m.input_vocab
        tdir = tables_dir / "tables" if (tables_dir / "tables").is_dir() else tables_dir
        sp_ids_map: dict[str, int] = json.loads((tdir / "species_ids.json").read_text())
        mv_ids_map: dict[str, int] = json.loads((tdir / "move_ids.json").read_text())
        n_rm_sp = max(sp_ids_map.values()) + 1
        n_rm_mv = max(mv_ids_map.values()) + 1

        rm_sp_name = [""] * n_rm_sp
        for name, sid in sp_ids_map.items():
            rm_sp_name[sid] = name
        rm_mv_name = [""] * n_rm_mv
        for name, mid in mv_ids_map.items():
            rm_mv_name[mid] = name

        # Map belief species/moves <-> rmodel IDs
        self.belief_sp_to_rm = np.zeros((m.species_count,), dtype=np.uint16)
        self.rm_sp_to_belief = np.full((n_rm_sp,), -1, dtype=np.int32)
        for bi, name in enumerate(m.species_list):
            rid = sp_ids_map.get(name, 0)
            self.belief_sp_to_rm[bi] = rid
            if rid > 0:
                self.rm_sp_to_belief[rid] = bi

        self.belief_mv_to_rm = np.zeros((m.move_count,), dtype=np.uint16)
        self.rm_mv_to_belief = np.full((n_rm_mv,), -1, dtype=np.int32)
        for bi, name in enumerate(m.move_list):
            rid = mv_ids_map.get(name, 0)
            self.belief_mv_to_rm[bi] = rid
            if rid > 0:
                self.rm_mv_to_belief[rid] = bi

        # Legal species & species->move masks in belief index space
        legal_sp = np.zeros((m.species_count,), dtype=bool)
        legal_mv = np.zeros((m.species_count, m.move_count), dtype=bool)
        for bi, sp_name in enumerate(m.species_list):
            mvs = m.legal_dict.get(sp_name)
            if mvs and self.belief_sp_to_rm[bi] > 0:
                legal_sp[bi] = True
                for mv_name in mvs:
                    mi = m.move_to_idx.get(mv_name)
                    if mi is not None and self.belief_mv_to_rm[mi] > 0:
                        legal_mv[bi, mi] = True
        self.legal_sp_mask = legal_sp
        self.legal_mv_mask = legal_mv

        # Load Gen 1 species types (from gen1_priors.npz)
        g1 = load_gen1_tables()
        sp_types_idx = g1["sp_types"]  # [152, 2], indices into GEN1_TYPES
        type_names_lc = [t.lower() for t in GEN1_TYPES]

        def _tid(tok: str) -> int:
            return vocab.get(tok, UNK_ID)

        # Fixed tokens shared by every frame
        self._const_toks = np.array([
            _tid("battle_field=nofield"),
            _tid("format=gen1ou"),
            _tid("weather=noweather"),
            _tid("p1_conditions=noconditions"),
            _tid("p2_conditions=noconditions"),
            _tid("p1_active.effect=noeffect"),
            _tid("p2_active.effect=noeffect"),
            _tid("p1_active.boosts.accuracy=0"),
            _tid("p1_active.boosts.evasion=0"),
            _tid("p2_active.boosts.accuracy=0"),
            _tid("p2_active.boosts.evasion=0"),
        ], dtype=np.int64)

        # Side-indexed lookup tables: side=0 -> "p1", side=1 -> "p2"
        self._tok_sp_active = np.full((2, n_rm_sp), UNK_ID, dtype=np.int64)
        self._tok_sp_party = np.full((2, n_rm_sp), UNK_ID, dtype=np.int64)
        self._tok_sp_type1 = np.full((2, n_rm_sp), PAD_ID, dtype=np.int64)
        self._tok_sp_type2 = np.full((2, n_rm_sp), PAD_ID, dtype=np.int64)
        self._tok_mv_rev = np.full((2, n_rm_mv), UNK_ID, dtype=np.int64)
        self._tok_mv_prev = np.full((2, n_rm_mv), UNK_ID, dtype=np.int64)
        self._tok_hp = np.full((2, 21), UNK_ID, dtype=np.int64)
        self._tok_status = np.full((2, 8), UNK_ID, dtype=np.int64)
        # boost stats: 0=atk, 1=def, 2=spe, 3=spa, 4=spd; value index = b + 6 in 0..12
        self._tok_boost = np.full((2, 5, 13), UNK_ID, dtype=np.int64)
        self._tok_rem = np.full((2, 7), UNK_ID, dtype=np.int64)
        self._tok_forced = np.full((2, 2), UNK_ID, dtype=np.int64)

        # previous action tokens: side=0 -> own_action, side=1 -> opponent_action
        self._tok_prev_act_mv = np.full((2, n_rm_mv), UNK_ID, dtype=np.int64)
        self._tok_prev_act_sp = np.full((2, n_rm_sp), UNK_ID, dtype=np.int64)
        self._tok_prev_act_unrev = np.array([
            _tid("previous.own_action=None"),
            _tid("previous.opponent_action=UNREVEALED_MOVE"),
        ], dtype=np.int64)
        self._tok_prev_act_none = np.array([
            _tid("previous.own_action=None"),
            _tid("previous.opponent_action=None"),
        ], dtype=np.int64)

        stat_keys = ("atk", "def", "spe", "spa", "spd")
        for s_i, pfx in enumerate(("p1", "p2")):
            act_pfx = "previous.own_action" if s_i == 0 else "previous.opponent_action"
            self._tok_mv_prev[s_i, 0] = _tid(f"{pfx}_previous_move=nomove")
            for sid in range(1, n_rm_sp):
                name = rm_sp_name[sid]
                if not name:
                    continue
                self._tok_sp_active[s_i, sid] = _tid(f"{pfx}_active.species={name}")
                self._tok_sp_party[s_i, sid] = _tid(f"{pfx}_revealed_party[]={name}")
                self._tok_prev_act_sp[s_i, sid] = _tid(f"{act_pfx}=SWITCH:{name}")
                if sid < sp_types_idx.shape[0]:
                    t1 = int(sp_types_idx[sid, 0])
                    t2 = int(sp_types_idx[sid, 1])
                    if 0 <= t1 < len(type_names_lc):
                        self._tok_sp_type1[s_i, sid] = _tid(f"{pfx}_active.types[]={type_names_lc[t1]}")
                    if 0 <= t2 < len(type_names_lc) and t2 != t1:
                        self._tok_sp_type2[s_i, sid] = _tid(f"{pfx}_active.types[]={type_names_lc[t2]}")
            for mid in range(1, n_rm_mv):
                name = rm_mv_name[mid]
                if not name:
                    continue
                self._tok_mv_rev[s_i, mid] = _tid(f"{pfx}_active.revealed_moves[]={name}")
                self._tok_mv_prev[s_i, mid] = _tid(f"{pfx}_previous_move={name}")
                self._tok_prev_act_mv[s_i, mid] = _tid(f"{act_pfx}=MOVE:{name}")
            for b in range(21):
                self._tok_hp[s_i, b] = _tid(f"{pfx}_active.hp_pct={b}")
            for st_i, st_name in enumerate(_STATUS_NAMES):
                self._tok_status[s_i, st_i] = _tid(f"{pfx}_active.status={st_name}")
            for k_i, sk in enumerate(stat_keys):
                for bv in range(-6, 7):
                    self._tok_boost[s_i, k_i, bv + 6] = _tid(f"{pfx}_active.boosts.{sk}={bv}")
            for r in range(7):
                self._tok_rem[s_i, r] = _tid(f"{pfx}_remaining={r}")
            self._tok_forced[s_i, 0] = _tid(f"{pfx}_forced_switch=False")
            self._tok_forced[s_i, 1] = _tid(f"{pfx}_forced_switch=True")

    def reset_games(self, games: np.ndarray | torch.Tensor) -> None:
        g_np = games.cpu().numpy() if isinstance(games, torch.Tensor) else np.asarray(games, dtype=np.int64)
        if len(g_np) == 0:
            return
        g_t = torch.from_numpy(g_np).to(self.device)
        self.h_opp[g_t] = 0.0
        if self.h_own is not None:
            self.h_own[g_t] = 0.0
        self.frame_cnt[g_np] = 0
        self._prev_active_sp[g_np] = 0
        self._last_mv_since_sw[g_np] = 0

    def _encode_batch(
        self,
        ids_np: np.ndarray,
        flt_np: np.ndarray,
        games: np.ndarray,
        *,
        swap_pov: bool,
    ) -> torch.Tensor:
        """Build padded token tensor [B, MAX_LEN] strictly from public info in `obs[cand_rows]`."""
        B = len(games)
        # Max tokens per frame: 11 const + 2*(1 sp + 1 hp + 2 types + 1 st + 5 boosts + 4 rev_mv + 6 party + 1 rem + 1 prev_mv + 1 forced) + 2 prev_act = 59 -> use 64
        toks = np.zeros((B, 64), dtype=np.int64)
        n_const = len(self._const_toks)
        toks[:, :n_const] = self._const_toks[None, :]

        # Extract BOTH sides' strictly public features from `obs[cand_rows]`
        own_sp = ids_np[:, 0:6]                         # [B, 6]
        own_st = ids_np[:, 6:12]                        # [B, 6]
        own_mv = ids_np[:, 12:36].reshape(B, 6, 4)      # [B, 6, 4]
        opp_sp = ids_np[:, 36:42]                       # [B, 6]
        opp_st = ids_np[:, 42:48]                       # [B, 6]
        opp_mv = ids_np[:, 48:72].reshape(B, 6, 4)      # [B, 6, 4]
        last_own_mv = ids_np[:, 72]                     # [B]
        last_opp_mv = ids_np[:, 73]                     # [B]
        last_own_sp = ids_np[:, 74]                     # [B]
        last_opp_sp = ids_np[:, 75]                     # [B]

        own_f = flt_np[:, _OWN_F_OFF : _OWN_F_OFF + 60].reshape(B, 6, 10)
        opp_f = flt_np[:, _OPP_F_OFF : _OPP_F_OFF + 42].reshape(B, 6, 7)
        field_f = flt_np[:, _FIELD_F_OFF : _FIELD_F_OFF + 39]
        v12_f = flt_np[:, _V12_F_OFF : _V12_F_OFF + V12_FLOATS]
        own_rev_mon = v12_f[:, 0:6] > 0.5               # [B, 6] strictly public!
        own_rev_mv = v12_f[:, 6:30].reshape(B, 6, 4) > 0.5  # [B, 6, 4] strictly public!

        # Active slot indices: own active is always slot 0 in canonicalOwn; opp active has opp_f[:, :, 2] > 0.5
        opp_act_slot = opp_f[:, :, 2].argmax(axis=1)    # [B]
        ar = np.arange(B)

        me_act_sp = own_sp[:, 0]
        me_act_hp = np.clip(np.floor(own_f[:, 0, 0] * 20.0 + 0.5).astype(np.int64), 0, 20)
        me_act_st = np.clip(own_st[:, 0], 0, 7)
        me_act_boosts = np.clip(np.rint(own_f[:, 0, 2:6] * 6.0).astype(np.int64), -6, 6) + 6  # [B, 4]: atk, def, spe, spa
        me_rem = np.clip(np.rint(field_f[:, 18] * 6.0).astype(np.int64), 0, 6)
        me_forced = (field_f[:, 20] > 0.5).astype(np.int64)

        foe_act_sp = opp_sp[ar, opp_act_slot]
        foe_act_hp = np.clip(np.floor(opp_f[ar, opp_act_slot, 1] * 20.0 + 0.5).astype(np.int64), 0, 20)
        foe_act_st = np.clip(opp_st[ar, opp_act_slot], 0, 7)
        foe_act_boosts = np.clip(np.rint(opp_f[ar, opp_act_slot, 3:7] * 6.0).astype(np.int64), -6, 6) + 6  # [B, 4]
        foe_rem = np.clip(np.rint(field_f[:, 19] * 6.0).astype(np.int64), 0, 6)
        foe_forced = np.zeros((B,), dtype=np.int64)  # public_state.zig only sets p1_forced_switch

        # Update per-game public active previous_move memory (only once on forward pass)
        if not swap_pov:
            me_sw = (self._prev_active_sp[games, 0] != 0) & (self._prev_active_sp[games, 0] != me_act_sp)
            foe_sw = (self._prev_active_sp[games, 1] != 0) & (self._prev_active_sp[games, 1] != foe_act_sp)
            self._last_mv_since_sw[games, 0] = np.where(me_sw, 0, self._last_mv_since_sw[games, 0])
            self._last_mv_since_sw[games, 1] = np.where(foe_sw, 0, self._last_mv_since_sw[games, 1])
            self._last_mv_since_sw[games, 0] = np.where(last_own_mv > 0, last_own_mv, self._last_mv_since_sw[games, 0])
            self._last_mv_since_sw[games, 1] = np.where(last_opp_mv > 0, last_opp_mv, self._last_mv_since_sw[games, 1])
            self._prev_active_sp[games, 0] = me_act_sp
            self._prev_active_sp[games, 1] = foe_act_sp

        me_prev_mv = self._last_mv_since_sw[games, 0]
        foe_prev_mv = self._last_mv_since_sw[games, 1]
        has_prev = self.frame_cnt[games] > 0

        # Active revealed moves [B, 4] (0 where unrevealed)
        me_act_rev_mv = np.where(own_rev_mv[:, 0, :], own_mv[:, 0, :], 0)
        foe_act_rev_mv = opp_mv[ar, opp_act_slot, :]

        # Revealed party species [B, 6] (0 where unrevealed; active slot 0 is always public)
        me_rev_party = np.where(own_rev_mon | (np.arange(6)[None, :] == 0), own_sp, 0)
        foe_rev_party = opp_sp

        if not swap_pov:
            # p1 = me, p2 = foe
            p1 = (me_act_sp, me_act_hp, me_act_st, me_act_boosts, me_rem, me_forced, me_prev_mv, me_act_rev_mv, me_rev_party, last_own_mv, last_own_sp)
            p2 = (foe_act_sp, foe_act_hp, foe_act_st, foe_act_boosts, foe_rem, foe_forced, foe_prev_mv, foe_act_rev_mv, foe_rev_party, last_opp_mv, last_opp_sp)
        else:
            # p1 = foe, p2 = me (opponent's strictly-public POV of our team!)
            p1 = (foe_act_sp, foe_act_hp, foe_act_st, foe_act_boosts, foe_rem, foe_forced, foe_prev_mv, foe_act_rev_mv, foe_rev_party, last_opp_mv, last_opp_sp)
            p2 = (me_act_sp, me_act_hp, me_act_st, me_act_boosts, me_rem, np.zeros_like(me_forced), me_prev_mv, me_act_rev_mv, me_rev_party, last_own_mv, last_own_sp)

        col = n_const
        for s_i, side_tup in enumerate((p1, p2)):
            sp, hp, st, bst, rem, frcd, pmv, armv, rpty, lmv, lsp = side_tup
            toks[:, col] = self._tok_sp_active[s_i, sp]; col += 1
            toks[:, col] = self._tok_hp[s_i, hp]; col += 1
            toks[:, col] = self._tok_sp_type1[s_i, sp]; col += 1
            toks[:, col] = self._tok_sp_type2[s_i, sp]; col += 1
            toks[:, col] = self._tok_status[s_i, st]; col += 1
            # atk, def, spe, spa, spd (=spa in Gen 1)
            toks[:, col] = self._tok_boost[s_i, 0, bst[:, 0]]; col += 1
            toks[:, col] = self._tok_boost[s_i, 1, bst[:, 1]]; col += 1
            toks[:, col] = self._tok_boost[s_i, 2, bst[:, 2]]; col += 1
            toks[:, col] = self._tok_boost[s_i, 3, bst[:, 3]]; col += 1
            toks[:, col] = self._tok_boost[s_i, 4, bst[:, 3]]; col += 1
            toks[:, col] = self._tok_rem[s_i, rem]; col += 1
            toks[:, col] = self._tok_mv_prev[s_i, pmv]; col += 1
            toks[:, col] = self._tok_forced[s_i, frcd]; col += 1
            # Active revealed moves (up to 4, PAD where 0)
            for j in range(4):
                mv_j = armv[:, j]
                toks[:, col] = np.where(mv_j > 0, self._tok_mv_rev[s_i, mv_j], PAD_ID)
                col += 1
            # Revealed party species (up to 6, PAD where 0)
            for j in range(6):
                sp_j = rpty[:, j]
                toks[:, col] = np.where(sp_j > 0, self._tok_sp_party[s_i, sp_j], PAD_ID)
                col += 1
            # Previous action token (only when frame_cnt > 0)
            prev_t = np.where(
                lmv > 0,
                self._tok_prev_act_mv[s_i, lmv],
                np.where(lsp > 0, self._tok_prev_act_sp[s_i, lsp], self._tok_prev_act_unrev[s_i]),
            )
            toks[:, col] = np.where(has_prev, prev_t, PAD_ID)
            col += 1

        return torch.from_numpy(toks[:, :col]).to(self.device, non_blocking=True)

    @torch.no_grad()
    def update_from_obs(self, obs: dict, cand_rows: torch.Tensor) -> None:
        """Advance causal belief GRU by one public frame for all `cand_rows` (ONLY reads `cand_rows`!)."""
        if cand_rows.numel() == 0:
            return
        rows_np = cand_rows.cpu().numpy().astype(np.int64)
        games = rows_np >> 1
        first = obs["first"][cand_rows].numpy().astype(bool)
        if np.any(first):
            self.reset_games(games[first])

        ids_np = obs["ids"][cand_rows].numpy().astype(np.int64)
        flt_np = obs["floats"][cand_rows].numpy()
        g_t = torch.from_numpy(games).to(self.device)

        tok_opp = self._encode_batch(ids_np, flt_np, games, swap_pov=False)
        self.h_opp[g_t] = self.model.step_frames(self.h_opp[g_t], tok_opp)

        if self.h_own is not None:
            tok_own = self._encode_batch(ids_np, flt_np, games, swap_pov=True)
            self.h_own[g_t] = self.model.step_frames(self.h_own[g_t], tok_own)

        self.frame_cnt[games] += 1

    @torch.no_grad()
    def sample_teams(
        self,
        obs: dict,
        cand_rows: np.ndarray | torch.Tensor,
        *,
        target: str = "opp",
        n_samples: int = 4,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Sample `n_samples` legal 6-mon Gen 1 OU completions via vectorized Gumbel Top-K.

        Args:
            obs: Live observation buffers (ONLY reads `cand_rows`!).
            cand_rows: Searching player's row indices [N].
            target: `"opp"` (sample opponent teams B0..B_{W-1}) or `"own"` (sample own-side
                    opponent-POV types A1..A_{nA-1} conditioned strictly on `v12` revealed flags!).
            n_samples: Number of completions K per game.
            rng: NumPy Generator for Gumbel noise.

        Returns:
            sp_out: `[N, K, 6]` uint16 rmodel species IDs (guaranteed 6 distinct legal species,
                    starting with all publicly revealed species).
            mv_out: `[N, K, 6, 4]` uint16 rmodel move IDs (4 distinct legal moves per mon,
                    strictly preserving all publicly revealed moves).
        """
        rows_t = cand_rows if isinstance(cand_rows, torch.Tensor) else torch.from_numpy(np.asarray(cand_rows, dtype=np.int64))
        rows_np = rows_t.cpu().numpy().astype(np.int64)
        N = len(rows_np)
        K = int(n_samples)
        if N == 0 or K == 0:
            return np.zeros((N, K, 6), dtype=np.uint16), np.zeros((N, K, 6, 4), dtype=np.uint16)

        games = rows_np >> 1
        g_t = torch.from_numpy(games).to(self.device)
        if target == "opp":
            h_in = self.h_opp[g_t]
        elif target == "own":
            if self.h_own is None:
                raise RuntimeError("BatchedBeliefTracker was initialized with track_own=False")
            h_in = self.h_own[g_t]
        else:
            raise ValueError(f"target must be 'opp' or 'own', got {target!r}")

        sp_probs_t, mv_probs_t = self.model.marginals(h_in)
        sp_probs = sp_probs_t.cpu().numpy().astype(np.float64)   # [N, S]
        mv_probs = mv_probs_t.cpu().numpy().astype(np.float64)   # [N, S, M]

        # Extract publicly known species & moves of `target` strictly from `obs[cand_rows]`
        ids_np = obs["ids"][rows_t].numpy().astype(np.int64)
        if target == "opp":
            known_sp_rm = ids_np[:, 36:42]                       # [N, 6]
            known_mv_rm = ids_np[:, 48:72].reshape(N, 6, 4)      # [N, 6, 4]
        else:
            flt_np = obs["floats"][rows_t].numpy()
            v12_f = flt_np[:, _V12_F_OFF : _V12_F_OFF + V12_FLOATS]
            own_rev_mon = (v12_f[:, 0:6] > 0.5) | (np.arange(6)[None, :] == 0)
            own_rev_mv = v12_f[:, 6:30].reshape(N, 6, 4) > 0.5
            known_sp_rm = np.where(own_rev_mon, ids_np[:, 0:6], 0)
            known_mv_rm = np.where(own_rev_mon[:, :, None] & own_rev_mv, ids_np[:, 12:36].reshape(N, 6, 4), 0)

        S = self.model.species_count
        M = self.model.move_count
        eps = 1e-9
        log_sp_base = np.where(self.legal_sp_mask[None, :], np.log(np.maximum(sp_probs, eps)), -1e9)  # [N, S]
        log_mv_base = np.where(self.legal_mv_mask[None, :, :], np.log(np.maximum(mv_probs, eps)), -1e9)  # [N, S, M]

        # Pre-draw Gumbel noise in two vectorized calls (super fast!)
        u_sp = np.clip(rng.random((N, K, S)), eps, 1.0 - eps)
        g_sp = -np.log(-np.log(u_sp))
        u_mv = np.clip(rng.random((N, K, TEAM_SIZE, M)), eps, 1.0 - eps)
        g_mv = -np.log(-np.log(u_mv))

        sp_out = np.zeros((N, K, TEAM_SIZE), dtype=np.uint16)
        mv_out = np.zeros((N, K, TEAM_SIZE, MOVE_SLOTS), dtype=np.uint16)

        for n in range(N):
            # Collect unique revealed species + their revealed moves
            seen_rm_sp: list[int] = []
            seen_rm_mvs: list[list[int]] = []
            seen_b_sp: list[int] = []
            for s in range(6):
                sid = int(known_sp_rm[n, s])
                if sid <= 0 or sid in seen_rm_sp:
                    continue
                seen_rm_sp.append(sid)
                bsi = int(self.rm_sp_to_belief[sid]) if sid < len(self.rm_sp_to_belief) else -1
                seen_b_sp.append(bsi)
                mvs: list[int] = []
                for j in range(4):
                    mid = int(known_mv_rm[n, s, j])
                    if mid > 0 and mid not in mvs:
                        mvs.append(mid)
                seen_rm_mvs.append(mvs)

            n_known = min(len(seen_rm_sp), TEAM_SIZE)
            needed = TEAM_SIZE - n_known

            # Mask out already-known species from unrevealed species draw
            sp_log_n = log_sp_base[n].copy()
            for bsi in seen_b_sp[:n_known]:
                if bsi >= 0:
                    sp_log_n[bsi] = -1e9

            # Fill known species across all K samples
            for slot in range(n_known):
                sid = seen_rm_sp[slot]
                bsi = seen_b_sp[slot]
                mvs = seen_rm_mvs[slot]
                sp_out[n, :, slot] = sid
                n_km = min(len(mvs), MOVE_SLOTS)
                for j in range(n_km):
                    mv_out[n, :, slot, j] = mvs[j]
                miss = MOVE_SLOTS - n_km
                if miss > 0 and bsi >= 0:
                    mv_log = log_mv_base[n, bsi].copy()
                    for mid in mvs:
                        bmi = int(self.rm_mv_to_belief[mid]) if mid < len(self.rm_mv_to_belief) else -1
                        if bmi >= 0:
                            mv_log[bmi] = -1e9
                    scores = mv_log[None, :] + g_mv[n, :, slot, :]  # [K, M]
                    # Top-`miss` legal moves per sample k
                    top_idx = np.argpartition(scores, -miss, axis=-1)[:, -miss:]
                    for k in range(K):
                        picks = top_idx[k]
                        # Filter valid legal moves (score > -1e8)
                        out_j = n_km
                        for bi_m in picks:
                            if mv_log[bi_m] > -1e8 and out_j < MOVE_SLOTS:
                                mv_out[n, k, slot, out_j] = self.belief_mv_to_rm[bi_m]
                                out_j += 1

            # Sample `needed` unrevealed species via Gumbel Top-K
            if needed > 0:
                sp_scores = sp_log_n[None, :] + g_sp[n]  # [K, S]
                chosen_sp = np.argpartition(sp_scores, -needed, axis=-1)[:, -needed:]  # [K, needed]
                for k in range(K):
                    # Sort chosen_sp descending by Gumbel key for clean determinism
                    cs = chosen_sp[k]
                    cs = cs[np.argsort(sp_scores[k, cs])[::-1]]
                    for u_i, bsi in enumerate(cs):
                        slot = n_known + u_i
                        if sp_log_n[bsi] <= -1e8:
                            continue
                        sp_out[n, k, slot] = self.belief_sp_to_rm[bsi]
                        mv_log = log_mv_base[n, bsi]
                        m_scores = mv_log + g_mv[n, k, slot]
                        top_m = np.argpartition(m_scores, -MOVE_SLOTS)[-MOVE_SLOTS:]
                        top_m = top_m[np.argsort(m_scores[top_m])[::-1]]
                        out_j = 0
                        for bmi in top_m:
                            if mv_log[bmi] > -1e8 and out_j < MOVE_SLOTS:
                                mv_out[n, k, slot, out_j] = self.belief_mv_to_rm[bmi]
                                out_j += 1

        return sp_out, mv_out
