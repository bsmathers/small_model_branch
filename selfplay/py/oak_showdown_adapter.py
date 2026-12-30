"""Pokémon Showdown -> 19.5M OakRby5Model (and OakNano/OakPerceiver) Adapter.

Converts live Pokémon Showdown battle protocol logs (`room.battle.log`) + the active
Showdown `request` JSON (`room.request`) into the EXACT `(ids [78], floats [592], legal [9])`
tensors computed by `selfplay/zig/src/env.zig` + `duel/harness/src/rnative.zig`, steps
the recurrent `hist_gru` hidden state (for `v4` 19.5M `hist_gru_d=128` checkpoints), and
returns the exact argmax policy move mapped back to Showdown `/choose` commands.

Zero extra dependencies beyond PyTorch, NumPy, and this repository's static Gen 1 tables.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from gen1_tables import GEN1_TYPES, load_gen1_tables

HERE = Path(__file__).resolve().parent
DEFAULT_TABLES_DIR = HERE.parent / "data" / "tables"

IDS_DIM = 78
BOARD_FLOATS = 175
DAMAGE_W = 288
EXTRA_W = 63
V12_W = 66
FLOATS_DIM = BOARD_FLOATS + DAMAGE_W + EXTRA_W + V12_W  # 592
SLOTS = 9
V12_HIST = 3
V12_HIST_DIM = 11

# Exact features.STATUS_IDS order (rnative.zig Status enum).
# IMPORTANT: In Gen 1 rnative.zig, Toxic and Poison BOTH map to 5 ("psn"). Mapping "tox" -> 6 would
# collide with status_emb[6] = SLP_1 (asleep!) in OakRby5Model._status_15!
STATUS_TO_ID = {
    "": 0,
    "nostatus": 0,
    "slp": 1,
    "brn": 2,
    "frz": 3,
    "par": 4,
    "psn": 5,
    "tox": 5,
    "fnt": 7,
}
ID_TO_STATUS = {0: "", 1: "slp", 2: "brn", 3: "frz", 4: "par", 5: "psn", 6: "psn", 7: "fnt"}

# Exact rnative.zig Kind & Cant enums
KIND_TO_IDX = {"move": 0, "switch": 1, "recharge": 2, "none": 3}
CANT_TO_IDX = {
    "par": 0,
    "slp": 1,
    "frz": 2,
    "recharge": 3,
    "partiallytrapped": 4,
    "flinch": 5,
    "fainted": 6,
    "wokeup": 7,
    "opponent_fainted": 8,
    "confusion": 9,
    "game_ended": 10,
}

PHYSICAL_TYPES = {"normal", "fighting", "poison", "ground", "flying", "bug", "rock", "ghost", "steel"}
COUNTERABLE_TYPES = {"normal", "fighting"}
FLINCH_MOVES = {"bite", "stomp", "headbutt", "rollingkick", "hyperfang", "lowkick", "boneclub"}
TRAPPING_MOVES = {"wrap", "bind", "firespin", "clamp"}
THRASH_MOVES = {"thrash", "petaldance"}
CHARGE_MOVES = {"solarbeam", "skyattack", "fly", "dig", "skullbash", "razorwind"}
TWO_HIT_MOVES = {"doublekick", "bonemerang", "twineedle"}
MULTI_HIT_MOVES = {"doubleslap", "cometpunch", "furyattack", "pinmissile", "spikecannon", "barrage", "furyswipes"}
RECOVERY_MOVES = {"recover", "softboiled", "rest"}
FIXED_DAMAGE_MOVES = {"seismictoss", "nightshade", "sonicboom", "dragonrage", "psywave", "superfang", "fissure", "guillotine", "horndrill", "counter", "bide"}
IGNORES_IMMUNITY_MOVES = {"seismictoss", "nightshade", "sonicboom", "superfang"}
# Gen 1 Showdown `mechanics.zig:777-780`: moves handled in `onBegin` (healing/sub/screen/transform/status)
# do NOT zero `battle.last_damage`; stat boosts, stat drops (`isStatDown`), sleep moves, Disable, Whirlwind/Roar DO.
ZERO_LASTDAMAGE_STATUS_MOVES = {
    "amnesia", "swordsdance", "agility", "barrier", "acidarmor", "growth", "doubleteam",
    "minimize", "sharpen", "harden", "withdraw", "defensecurl", "meditate",
    "sleeppowder", "sing", "hypnosis", "lovelykiss", "spore", "disable",
    "growl", "leer", "tailwhip", "screech", "stringshot", "sandattack", "smokescreen",
    "kinesis", "flash", "whirlwind", "roar",
}

_IDENT_RE = re.compile(r"^(p[12])[a-z]?:\s*(.*)$")


def norm_id(name: str) -> str:
    if not name:
        return ""
    s = name.replace("♂", "m").replace("♀", "f").lower()
    k = re.sub(r"[^a-z0-9]", "", s)
    if k == "vicegrip":
        return "visegrip"
    return k


def move_sort_key(name: str) -> str:
    """Exact metamon/rnative.zig move_key: letters only + canonical renames."""
    k = re.sub(r"[^a-z]", "", name.lower())
    if k.startswith("hiddenpower"):
        return "hiddenpower"
    if k == "vicegrip":
        return "visegrip"
    if k.startswith("return"):
        return "return"
    if k.startswith("frustration"):
        return "frustration"
    return k


def showdown_pct(hp: int, max_hp: int) -> int:
    """Showdown's HP Percentage Mod (rnative.zig showdownPct): ceil(100*hp/top), 99 if < full."""
    if hp <= 0:
        return 0
    top = max(int(max_hp), 1)
    pct = (100 * int(hp) + top - 1) // top
    if pct >= 100 and hp < max_hp:
        return 99
    return min(pct, 100)


def parse_hp_condition(cond: str) -> tuple[int, int, float, int, bool]:
    """Parse Showdown HP/status condition string -> (hp, max_hp, hp_pct_01, status_id, is_exact)."""
    s = (cond or "").strip()
    if not s:
        return 0, 100, 0.0, 7, False
    parts = s.split()
    hp_tok = parts[0]
    st_tok = parts[1].lower() if len(parts) > 1 else ""
    if hp_tok == "0" or st_tok == "fnt":
        return 0, 100, 0.0, 7, False
    if "/" in hp_tok:
        cur_s, mx_s = hp_tok.split("/", 1)
        cur = int(cur_s)
        mx = max(int(mx_s), 1)
        is_exact = mx != 100
        if cur <= 0:
            return 0, mx, 0.0, 7, is_exact
        pct = showdown_pct(cur, mx) if is_exact else min(100, max(0, cur))
        st_id = STATUS_TO_ID.get(st_tok, 0)
        return cur, mx, pct / 100.0, st_id, is_exact
    return 0, 100, 0.0, 7, False


def _stat_of(base: int, is_hp: bool) -> float:
    """Exact max-DV L100 Gen 1 stat (rnative.zig statOf)."""
    if is_hp:
        return float((base + 15) * 2 + 63 + 100 + 10)
    return float((base + 15) * 2 + 63 + 5)


def _boosted_stat(stat: float, boost0: int) -> float:
    """Exact Gen 1 stat boost table (rnative.zig boostedStat)."""
    b = max(-6, min(6, int(boost0)))
    up = (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0)
    down = (100.0, 66.0, 50.0, 40.0, 33.0, 28.0, 25.0)
    x = math.floor(stat * up[b]) if b >= 0 else math.floor(stat * (down[-b] / 100.0))
    x = max(1.0, float(x))
    if b > 0:
        x = min(999.0, x)
    return x


def _boosted_linear(stat: float, boost0: int) -> float:
    """Exact rnative.zig `boosted` (used in board field damageFraction)."""
    b = max(-6, min(6, int(boost0)))
    if b >= 0:
        return stat * (2 + b) / 2.0
    return stat * 2.0 / (2 - b)


def _boost_feat(v: int) -> float:
    return float(max(-6, min(6, int(v)))) / 6.0


class Gen1FeatureTables:
    """Exact Python replica of `rnative.zig` Tables + `gen1_tables.py` static Gen 1 metadata."""

    def __init__(self, tables_dir: Path | str = DEFAULT_TABLES_DIR):
        tdir = Path(tables_dir)
        sub = tdir / "tables" if (tdir / "tables").is_dir() else tdir
        self.species_ids: dict[str, int] = json.loads((sub / "species_ids.json").read_text())
        self.move_ids: dict[str, int] = json.loads((sub / "move_ids.json").read_text())
        self.base_stats: dict[str, dict[str, int]] = json.loads((sub / "base_stats.json").read_text())
        self.moves: dict[str, list] = json.loads((sub / "moves.json").read_text())
        self.type_chart: dict[str, dict[str, float]] = json.loads((sub / "type_chart.json").read_text())

        # Static Gen 1 types & max PP from gen1_priors.npz
        g1 = load_gen1_tables(tdir / "gen1_priors.npz" if (tdir / "gen1_priors.npz").is_file() else None)
        sp_types_t = g1["sp_types"].tolist()
        mv_maxpp_t = g1["mv_maxpp"].tolist()

        self.species_types: dict[str, tuple[str, ...]] = {}
        self.generic_stats: dict[str, tuple[float, float, float, float, float]] = {}
        for sp, sid in self.species_ids.items():
            if 0 <= sid < len(sp_types_t):
                t0, t1 = sp_types_t[sid]
                ts = []
                for ti in (t0, t1):
                    if 0 <= ti < len(GEN1_TYPES):
                        tn = GEN1_TYPES[ti].lower()
                        if tn not in ts:
                            ts.append(tn)
                self.species_types[sp] = tuple(ts)
            if sp in self.base_stats:
                b = self.base_stats[sp]
                self.generic_stats[sp] = (
                    _stat_of(b["hp"], True),
                    _stat_of(b["atk"], False),
                    _stat_of(b["def"], False),
                    _stat_of(b["spe"], False),
                    _stat_of(b["spa"], False),
                )

        self.move_max_pp: dict[str, int] = {}
        for mv, mid in self.move_ids.items():
            if 0 <= mid < len(mv_maxpp_t):
                self.move_max_pp[mv] = int(round(mv_maxpp_t[mid]))

    def max_pp(self, mv: str) -> int:
        return self.move_max_pp.get(mv, 16)

    def effectiveness(self, atk_type: str, def_type: str) -> float:
        return float(self.type_chart.get(atk_type, {}).get(def_type, 1.0))

    def is_status_or_setup_move(self, mv: str) -> bool:
        if not mv or mv in FIXED_DAMAGE_MOVES:
            return False
        info = self.moves.get(mv)
        if not info:
            return False
        return int(info[0]) <= 0

    def is_damaging_move(self, mv: str) -> bool:
        if not mv or mv in ("recharge",):
            return False
        if mv in FIXED_DAMAGE_MOVES or mv == "struggle":
            return True
        info = self.moves.get(mv)
        return bool(info and int(info[0]) > 0)

    def move_hits(self, mv: str) -> int:
        if mv in TWO_HIT_MOVES:
            return 2
        if mv in MULTI_HIT_MOVES:
            return 3
        return 1


@dataclass
class _MonTrack:
    species: str
    hp_exact: int = 0
    max_hp_exact: int = 0
    hp_pct: float = 1.0
    status: int = 0  # STATUS_TO_ID
    rest_sleep: bool = False
    sleep_elapsed: int = 0
    revealed: bool = False
    moves: list[str] = field(default_factory=list)
    move_used: dict[str, int] = field(default_factory=dict)
    move_pp_exact: dict[str, tuple[int, int]] = field(default_factory=dict)  # mv -> (pp, max_pp)
    revealed_moves: set[str] = field(default_factory=set)
    true_stats: tuple[float, float, float, float, float] | None = None  # (hp, atk, def, spe, spc)
    level: int = 100
    types_override: tuple[str, ...] | None = None

    @property
    def alive(self) -> bool:
        return self.hp_pct > 0.0 and self.status != 7


@dataclass
class _ActiveState:
    species: str = ""
    boosts: dict[str, int] = field(default_factory=lambda: {"atk": 0, "def": 0, "spe": 0, "spa": 0})
    volatiles: set[str] = field(default_factory=set)
    last_move: str = ""
    confusion_ticks: int = 0
    attack_ticks: int = 0  # binding / thrashing / bide
    disable_move: str = ""
    disable_ticks: int = 0
    brn_drops: int = 0  # Gen 1 burn Atk /2 reapplication count
    par_drops: int = 0  # Gen 1 para Spe /4 reapplication count
    active_moves_override: list[str] | None = None  # Mimic / Transform / Struggle active moves
    transform_stats: tuple[float, float, float, float] | None = None  # (atk, def, spe, spc) copied by Transform

    def reset_for_switch(self, species: str, status: int = 0) -> None:
        self.species = species
        self.boosts = {"atk": 0, "def": 0, "spe": 0, "spa": 0}
        self.volatiles = set()
        self.last_move = ""
        self.confusion_ticks = 0
        self.attack_ticks = 0
        self.disable_move = ""
        self.disable_ticks = 0
        self.brn_drops = 1 if status == 2 else 0
        self.par_drops = 1 if status == 4 else 0
        self.active_moves_override = None
        self.transform_stats = None


class _EffectMemory:
    """Exact replica of `rnative.zig` EffectMemory (earliest-added active effect wins)."""

    def __init__(self):
        self.clock = 0
        self.sides: list[dict | None] = [None, None]

    def select(self, current: list[str], identity: str, turn: int, side: int) -> str | None:
        cur_side = self.sides[side]
        if cur_side is None or cur_side["identity"] != identity:
            cur_side = {"identity": identity, "turn": turn, "clocks": {}}
            self.sides[side] = cur_side
        cur_side["turn"] = turn
        cur_set = set(current)
        cur_side["clocks"] = {e: c for e, c in cur_side["clocks"].items() if e in cur_set}
        for e in current:
            if e not in cur_side["clocks"]:
                self.clock += 1
                cur_side["clocks"][e] = self.clock
        if not cur_side["clocks"]:
            return None
        return min(cur_side["clocks"].items(), key=lambda kv: kv[1])[0]


def _effect_name(raw: str) -> str:
    s = raw.strip()
    if s.startswith("["):
        s = s.split("]", 1)[-1]
    if ":" in s:
        s = s.split(":", 1)[-1]
    return norm_id(s)


def _split_ident(tok: str) -> tuple[str | None, str]:
    m = _IDENT_RE.match((tok or "").strip())
    if not m:
        return None, ""
    return m.group(1), m.group(2).strip()


def _species_from_details(details: str) -> tuple[str, int]:
    parts = [p.strip() for p in (details or "").split(",")]
    sp = norm_id(parts[0]) if parts else ""
    lvl = 100
    for p in parts[1:]:
        if p.startswith("L") and p[1:].isdigit():
            lvl = int(p[1:])
    return sp, lvl


class ShowdownGen1State:
    """Chronological Gen 1 OU public + own-party state tracker matching `env.zig` + `rnative.zig`."""

    def __init__(self, tables: Gen1FeatureTables, viewer: str):
        self.tables = tables
        self.viewer = viewer  # "p1" or "p2"
        self.foe = "p2" if viewer == "p1" else "p1"

        self.turn: int = 0
        self.decisions: int = 0
        self.turns_since_progress: int = 0

        self.sides_mons: dict[str, dict[str, _MonTrack]] = {"p1": {}, "p2": {}}
        self.nick_to_sp: dict[str, dict[str, str]] = {"p1": {}, "p2": {}}
        self.active: dict[str, _ActiveState] = {"p1": _ActiveState(), "p2": _ActiveState()}

        # v12 3x11 public history ring buffer (viewer-oriented, newest at index 0)
        self.hist: list[list[float]] = [[0.0] * V12_HIST_DIM for _ in range(V12_HIST)]
        self.hist_len: int = 0

        # rnative Game memory across decisions
        self.effects = _EffectMemory()
        self.trap: list[dict | None] = [None, None]  # [own_trapper, opp_trapper]
        self.counter_selected: list[bool] = [False, False]
        self.last_damage_side: str | None = None
        self.last_damage_species: str = ""
        self.last_damage_pct: float = 0.0
        self.last_damage_exact: int = 0
        self._last_mover_damaging: bool = False

        # Per-turn accumulators (reset on each |turn| boundary)
        self._turn_start_active: dict[str, str] = {"p1": "", "p2": ""}
        self._turn_start_hp_pct: dict[str, float] = {"p1": 1.0, "p2": 1.0}
        self._turn_start_status: dict[str, int] = {"p1": 0, "p2": 0}
        self._turn_switch_in_hp_pct: dict[str, float | None] = {"p1": None, "p2": None}
        self._turn_switch_in_status: dict[str, int | None] = {"p1": None, "p2": None}
        self._turn_acted: dict[str, str] = {"p1": "", "p2": ""}
        self._turn_recharged: dict[str, bool] = {"p1": False, "p2": False}
        self._turn_switched: dict[str, str] = {"p1": "", "p2": ""}
        self._turn_cant: dict[str, str | None] = {"p1": None, "p2": None}
        self._turn_status_inflicted: dict[str, int] = {"p1": 0, "p2": 0}
        self._turn_fainted: dict[str, bool] = {"p1": False, "p2": False}
        self._turn_woke: dict[str, bool] = {"p1": False, "p2": False}
        self._turn_confusion_ticked: dict[str, bool] = {"p1": False, "p2": False}
        self._turn_disable_inflicted: dict[str, bool] = {"p1": False, "p2": False}
        self._turn_bide_started: dict[str, bool] = {"p1": False, "p2": False}
        self._turn_bide_continued: dict[str, bool] = {"p1": False, "p2": False}
        self._turn_thrash_started: dict[str, bool] = {"p1": False, "p2": False}
        self._turn_progress: bool = False
        self._turn_ev_flag: bool = False
        self._pending_sub_cost: str | None = None
        self._last_mover_side: str | None = None
        self._last_move_name: str = ""
        self._pending_replacement_side: set[str] = set()

        # Last completed turn record (for `last` 34 floats + 6 IDs)
        self.last_rec: dict[str, Any] = {
            "own_kind": "none", "own_move": "", "own_species": "", "own_cant": None,
            "own_hp_change": 0.0, "own_status": 0, "own_fainted": False,
            "opp_kind": "none", "opp_move": "", "opp_species": "", "opp_cant": None,
            "opp_hp_change": 0.0, "opp_status": 0, "opp_fainted": False,
        }

        self._prev_own_hp_pct: float | None = None
        self._prev_opp_hp_pct: float | None = None
        self._prev_own_sp: str = ""
        self._prev_opp_sp: str = ""
        self._prev_own_st: int = 0
        self._prev_opp_st: int = 0
        self._seen_turn_1: bool = False

    def _get_or_create_mon(self, side: str, sp: str, level: int = 100) -> _MonTrack:
        d = self.sides_mons[side]
        if sp not in d:
            d[sp] = _MonTrack(species=sp, level=level)
        elif level != 100:
            d[sp].level = level
        return d[sp]

    def _resolve(self, ident_tok: str) -> tuple[str | None, str]:
        side, nick = _split_ident(ident_tok)
        if side is None:
            return None, ""
        sp = self.nick_to_sp[side].get(nick) or norm_id(nick)
        return side, sp

    def sync_own_request(self, request: dict[str, Any] | None) -> None:
        """Merge exact own party HP, stats, moves, and PP from Showdown's live `request` JSON."""
        if not request or "side" not in request:
            return
        side_d = request["side"]
        side = side_d.get("id") or self.viewer
        if side != self.viewer:
            return
        mons_req = side_d.get("pokemon") or []
        for idx, p in enumerate(mons_req):
            sp, lvl = _species_from_details(p.get("details", ""))
            if not sp:
                continue
            ident = p.get("ident", "")
            _, nick = _split_ident(ident)
            if nick:
                self.nick_to_sp[side][nick] = sp
            m = self._get_or_create_mon(side, sp, level=lvl)
            hp_cur, hp_max, hp_pct, st_id, is_exact = parse_hp_condition(p.get("condition", ""))
            if is_exact:
                m.hp_exact = hp_cur
                m.max_hp_exact = hp_max
            m.hp_pct = hp_pct
            m.status = st_id
            if st_id != 1:
                m.rest_sleep = False
                m.sleep_elapsed = 0
            st_d = p.get("stats") or {}
            if st_d:
                m_hp = (
                    float(hp_max)
                    if (is_exact and hp_max > 0)
                    else (
                        float(m.max_hp_exact)
                        if m.max_hp_exact > 0
                        else self.tables.generic_stats.get(sp, (300.0, 200.0, 200.0, 200.0, 200.0))[0]
                    )
                )
                m.true_stats = (
                    m_hp,
                    float(st_d.get("atk", 0)),
                    float(st_d.get("def", 0)),
                    float(st_d.get("spe", 0)),
                    float(st_d.get("spa", st_d.get("spd", 0))),
                )
            req_mvs = [norm_id(mv) for mv in (p.get("moves") or []) if norm_id(mv)]
            if req_mvs:
                m.moves = req_mvs
                for mv in req_mvs:
                    if mv not in m.move_pp_exact:
                        mx = self.tables.max_pp(mv)
                        used = m.move_used.get(mv, 0)
                        m.move_pp_exact[mv] = (max(0, mx - used), mx)
            if p.get("active") or idx == 0:
                if self.active[side].species != sp:
                    self.active[side].reset_for_switch(sp, m.status)
                elif not self._seen_turn_1:
                    if m.status == 2 and self.active[side].brn_drops == 0:
                        self.active[side].brn_drops = 1
                    elif m.status == 4 and self.active[side].par_drops == 0:
                        self.active[side].par_drops = 1
                m.revealed = True

        # Sync exact active move PP & Mimic/Transform/Struggle active moves directly from request.active[0].moves
        act_list = request.get("active") or []
        if act_list and isinstance(act_list[0], dict):
            act_sp = self.active[side].species
            if act_sp and act_sp in self.sides_mons[side]:
                am = self.sides_mons[side][act_sp]
                req_real_mvs: list[str] = []
                saw_struggle = False
                for mv_obj in act_list[0].get("moves") or []:
                    mv_id = norm_id(mv_obj.get("id") or mv_obj.get("move", ""))
                    if not mv_id or mv_id in ("recharge", "fight"):
                        continue
                    if mv_id == "struggle":
                        saw_struggle = True
                        am.move_pp_exact["struggle"] = (1, 1)
                        continue
                    req_real_mvs.append(mv_id)
                    pp = mv_obj.get("pp")
                    maxpp = mv_obj.get("maxpp")
                    if pp is not None and maxpp is not None:
                        am.move_pp_exact[mv_id] = (int(pp), int(maxpp))
                is_transformed = "transform" in self.active[side].volatiles
                if saw_struggle and not req_real_mvs:
                    # Match rnative.zig: expose Struggle in move slot 0 so it can be chosen even when switches exist.
                    dis_mv = self.active[side].disable_move
                    for mv0 in am.moves:
                        if mv0 == dis_mv:
                            continue
                        mx0 = self.tables.max_pp(mv0)
                        am.move_pp_exact[mv0] = (0, mx0)
                    self.active[side].active_moves_override = ["struggle"] + list(am.moves[1:4])
                elif req_real_mvs:
                    # Only learn unseen base moves when NOT Transformed and when request moves don't replace known base moves
                    if not is_transformed and len(am.moves) < 4 and all(mv in req_real_mvs for mv in am.moves):
                        for mv_id in req_real_mvs:
                            if mv_id not in am.moves and len(am.moves) < 4:
                                am.moves.append(mv_id)
                    if (
                        is_transformed
                        or any(mv not in am.moves for mv in req_real_mvs)
                        or (len(req_real_mvs) == len(am.moves) and sorted(req_real_mvs[:4]) != sorted(am.moves[:4]))
                    ):
                        # Mimic / Transform replaced one or more active moves (including Ditto or duplicate-move Mimic).
                        self.active[side].active_moves_override = req_real_mvs[:4]
                    else:
                        self.active[side].active_moves_override = None

    def sync_live_battle(self, live_battle: dict[str, Any] | None, *, log_empty: bool = False) -> bool:
        """Reconcile live `room.battle.p1`/`p2` state from Showdown's JS engine as a safety net.

        When `log_empty` is True (e.g. stepQueue unavailable) or `at_queue_end` is True AND `live_turn >= self.turn`
        (animations caught up with the latest turn), merges revealed opponent species, HP, statuses, sleepTurns,
        boosts, volatiles, and moveTrack so opponent state and statuses are never silently missed.
        Returns True if fallback data was used to fill missing log state.
        """
        if not live_battle or not isinstance(live_battle, dict):
            return False
        live_turn = int(live_battle.get("turn") or 0)
        at_queue_end = bool(live_battle.get("at_queue_end"))
        # Strictly require live_turn >= self.turn so an animation-lagging client NEVER clobbers newer stepQueue state.
        caught_up = log_empty or (at_queue_end and live_turn >= self.turn) or (live_turn >= self.turn and not self.active[self.foe].species)
        if not caught_up:
            return False

        used_fallback = False
        if log_empty and live_turn > self.turn:
            self.turn = live_turn
            self.decisions = max(self.decisions, live_turn)

        for side in ("p1", "p2"):
            sd = live_battle.get(side)
            if not isinstance(sd, dict):
                continue
            mons = sd.get("pokemon") or []
            act_sp = norm_id(sd.get("active_species") or "")
            for mp in mons:
                if not isinstance(mp, dict):
                    continue
                sp = norm_id(mp.get("species") or mp.get("name") or "")
                if not sp:
                    continue
                nick = str(mp.get("name") or "").strip()
                if nick:
                    self.nick_to_sp[side][nick] = sp
                was_missing = sp not in self.sides_mons[side] or not self.sides_mons[side][sp].revealed
                m = self._get_or_create_mon(side, sp, level=int(mp.get("level") or 100))
                if side == self.foe or log_empty:
                    m.revealed = True
                if was_missing and side == self.foe:
                    used_fallback = True

                # Status & HP reconciliation (own side is already authoritative from `request`)
                fainted = bool(mp.get("fainted"))
                st_str = str(mp.get("status") or "").strip().lower()
                st_id = 7 if fainted else STATUS_TO_ID.get(st_str, 0)
                if side == self.foe:
                    hp_v = mp.get("hp")
                    mx_v = mp.get("maxhp")
                    if fainted or (hp_v is not None and int(hp_v) <= 0):
                        m.hp_pct = 0.0
                        m.status = 7
                    else:
                        if log_empty or (at_queue_end and live_turn >= self.turn) or was_missing:
                            if hp_v is not None and mx_v is not None and int(mx_v) > 0:
                                _, _, hp_r, _, _ = parse_hp_condition(f"{int(hp_v)}/{int(mx_v)}")
                                m.hp_pct = max(0.0, min(1.0, hp_r))
                        if log_empty or (at_queue_end and live_turn >= self.turn) or (st_id != 0 and m.status == 0):
                            m.status = st_id
                            if st_id != 1:
                                m.rest_sleep = False
                                m.sleep_elapsed = 0
                    slp_t = int(mp.get("sleep_turns") or 0)
                    if m.status == 1 and slp_t > m.sleep_elapsed:
                        m.sleep_elapsed = slp_t

                    # Revealed moves & PP usage from Showdown's moveTrack (never pollute Transformed Ditto moves!)
                    if "transform" not in self.active[side].volatiles or sp != act_sp:
                        for trk in mp.get("move_track") or []:
                            if not isinstance(trk, (list, tuple)) or not trk:
                                continue
                            mv = norm_id(str(trk[0]))
                            if not mv or mv in ("struggle", "recharge"):
                                continue
                            m.revealed_moves.add(mv)
                            if mv not in m.moves and len(m.moves) < 4:
                                m.moves.append(mv)
                            if len(trk) >= 2 and isinstance(trk[1], (int, float)):
                                used_n = max(0, int(trk[1]))
                                if used_n > m.move_used.get(mv, 0):
                                    m.move_used[mv] = used_n

                # Active boosts & volatiles if this mon is active
                if sp == act_sp:
                    if self.active[side].species != sp and (side == self.foe or log_empty):
                        self.active[side].reset_for_switch(sp, m.status)
                        if side == self.foe:
                            used_fallback = True
                    elif log_empty:
                        if m.status == 2 and self.active[side].brn_drops == 0:
                            self.active[side].brn_drops = 1
                        elif m.status == 4 and self.active[side].par_drops == 0:
                            self.active[side].par_drops = 1
                    if log_empty or at_queue_end:
                        raw_b = mp.get("boosts") or {}
                        if isinstance(raw_b, dict):
                            for bk in ("atk", "def", "spe", "spa"):
                                if bk in raw_b and isinstance(raw_b[bk], (int, float)):
                                    self.active[side].boosts[bk] = max(-6, min(6, int(raw_b[bk])))
                        raw_v = mp.get("volatiles") or []
                        if isinstance(raw_v, list):
                            for vn in raw_v:
                                v = norm_id(str(vn))
                                if v in ("bide", "confusion", "focusenergy", "leechseed", "lightscreen", "mist", "rage", "reflect", "substitute", "transform", "lockedmove", "mustrecharge"):
                                    self.active[side].volatiles.add(v)

            if act_sp and not self.active[side].species:
                self.active[side].reset_for_switch(act_sp)
                m = self._get_or_create_mon(side, act_sp)
                m.revealed = True
                used_fallback = True

        return used_fallback

    def summary(self, *, log_lines_n: int, used_live_fallback: bool = False) -> dict[str, Any]:
        """Compact human-readable snapshot of the parsed board & statuses for HUD + server logs."""
        own_sp = self.active[self.viewer].species
        opp_sp = self.active[self.foe].species
        own_m = self.sides_mons[self.viewer].get(own_sp) if own_sp else None
        opp_m = self.sides_mons[self.foe].get(opp_sp) if opp_sp else None
        own_statuses = {
            sp: ID_TO_STATUS.get(m.status, "")
            for sp, m in sorted(self.sides_mons[self.viewer].items())
            if m.status != 0
        }
        opp_statuses = {
            sp: ID_TO_STATUS.get(m.status, "")
            for sp, m in sorted(self.sides_mons[self.foe].items())
            if m.revealed and m.status != 0
        }
        opp_rev_n = sum(1 for m in self.sides_mons[self.foe].values() if m.revealed)
        warning = None
        if not opp_sp:
            warning = "OPPONENT UNKNOWN (no battle log!) — reload extension & refresh Showdown"
        elif log_lines_n == 0 and used_live_fallback:
            warning = "Using live DOM fallback (stepQueue empty — history/turn memory limited)"
        return {
            "log_lines": int(log_lines_n),
            "used_live_fallback": bool(used_live_fallback),
            "own_active": own_sp,
            "own_hp_pct": int(round((own_m.hp_pct if own_m else 0.0) * 100.0)),
            "own_status": ID_TO_STATUS.get(own_m.status, "") if own_m else "",
            "opp_active": opp_sp,
            "opp_hp_pct": int(round((opp_m.hp_pct if opp_m else 0.0) * 100.0)),
            "opp_status": ID_TO_STATUS.get(opp_m.status, "") if opp_m else "",
            "opp_boosts": {k: v for k, v in self.active[self.foe].boosts.items() if v != 0},
            "own_statuses": own_statuses,
            "opp_statuses": opp_statuses,
            "opp_revealed": opp_rev_n,
            "warning": warning,
        }

    def _reset_turn_accumulators(self) -> None:
        for s in ("p1", "p2"):
            sp = self.active[s].species
            m = self.sides_mons[s].get(sp) if sp else None
            self._turn_start_active[s] = sp
            self._turn_start_hp_pct[s] = m.hp_pct if m else 0.0
            self._turn_start_status[s] = m.status if m else 0
            self._turn_switch_in_hp_pct[s] = None
            self._turn_switch_in_status[s] = None
            self._turn_acted[s] = ""
            self._turn_recharged[s] = False
            self._turn_switched[s] = ""
            self._turn_cant[s] = None
            self._turn_status_inflicted[s] = 0
            self._turn_fainted[s] = False
            self._turn_woke[s] = False
            self._turn_confusion_ticked[s] = False
            self._turn_disable_inflicted[s] = False
            self._turn_bide_started[s] = False
            self._turn_bide_continued[s] = False
            self._turn_thrash_started[s] = False
        self._turn_progress = False
        self._turn_ev_flag = False
        self._last_mover_damaging = False
        self._pending_sub_cost = None

    def _begin_turn(self, turn_num: int) -> None:
        if self._seen_turn_1:
            self._commit_turn(is_replacement=bool(self._pending_replacement_side))
        self._pending_replacement_side.clear()
        self.turn = turn_num
        self.decisions += 1
        self._seen_turn_1 = True
        # Note: Do NOT clear `last_damage_*` on |turn| — Gen 1 Counter memory persists across turns
        # until a damaging move deals new damage, misses, hits a Substitute, or a non-SKIP_LASTDAMAGE move runs!
        self._reset_turn_accumulators()

    def _commit_turn(self, *, is_replacement: bool = False) -> None:
        """Finalize previous turn into `last_rec`, `v12` 3x11 ring buffer, and `turns_since_progress`."""
        # Update elapsed volatile ticks on actives (matching DurationTicks in env.zig: only tick when active acted/rolled)
        if not is_replacement:
            for s in ("p1", "p2"):
                act = self.active[s]
                if "confusion" in act.volatiles:
                    if self._turn_confusion_ticked[s]:
                        act.confusion_ticks += 1
                else:
                    act.confusion_ticks = 0
                if "bide" in act.volatiles:
                    if self._turn_bide_continued[s] and not self._turn_bide_started[s]:
                        act.attack_ticks += 1
                elif "lockedmove" in act.volatiles:
                    if self._turn_acted[s] in THRASH_MOVES and not self._turn_thrash_started[s]:
                        act.attack_ticks += 1
                elif "binding" not in act.volatiles:
                    act.attack_ticks = 0
                if act.disable_move:
                    # Disable ticks in Gen 1 beforeMove when disabled mon acts or hits par/confusion/disable (NOT flinch, NOT infliction turn)
                    if (not self._turn_disable_inflicted[s]) and (
                        self._turn_acted[s] or self._turn_cant[s] in ("par", "confusion", "disable")
                    ):
                        act.disable_ticks += 1
                else:
                    act.disable_ticks = 0

        # Build v12 11-float history row (exact `env.zig` recordPublicHistory)
        acted = [0.0, 0.0]
        switched = [0.0, 0.0]
        status_mv = [0.0, 0.0]
        rec_mv = [0.0, 0.0]
        hp_delta = [0.0, 0.0]
        progress = self._turn_progress
        ev_flag = 1.0 if self._turn_ev_flag else 0.0

        for idx, s in enumerate((self.viewer, self.foe)):
            sp0 = self._turn_start_active[s]
            sp1 = self.active[s].species
            if sp0 and sp1 and sp0 != sp1:
                switched[idx] = 1.0
            mv = self._turn_acted[s]
            if mv:
                acted[idx] = 1.0
                if mv in RECOVERY_MOVES:
                    rec_mv[idx] = 1.0
                elif self.tables.is_status_or_setup_move(mv):
                    status_mv[idx] = 1.0
            # Match env.zig: track end-of-turn active (`sp1`) so switch-in damage/status/KOs are captured
            track_sp = sp1 if (sp1 and sp1 in self.sides_mons[s]) else sp0
            if track_sp and track_sp in self.sides_mons[s]:
                m_after = self.sides_mons[s][track_sp]
                if track_sp == sp0:
                    pb = int(round(self._turn_start_hp_pct[s] * 100.0))
                    st_b = self._turn_start_status[s]
                elif self._turn_switch_in_hp_pct[s] is not None:
                    # Compare incoming mon against its own pre-damage/pre-status state at switch-in!
                    pb = int(round(self._turn_switch_in_hp_pct[s] * 100.0))
                    st_b = self._turn_switch_in_status[s] if self._turn_switch_in_status[s] is not None else m_after.status
                else:
                    pb = int(round(m_after.hp_pct * 100.0))
                    st_b = m_after.status
                pa = int(round(m_after.hp_pct * 100.0))
                hp_delta[idx] = float(pa - pb) / 100.0
                if pa == 0 and pb > 0:
                    progress = True
                    ev_flag = 1.0
                if m_after.status != st_b:
                    progress = True
                    ev_flag = 1.0
                if pb - pa >= 15:
                    progress = True

        if progress:
            self.turns_since_progress = 0
        elif not is_replacement:
            self.turns_since_progress = min(65535, self.turns_since_progress + 1)

        row = [
            acted[0], switched[0], status_mv[0], rec_mv[0], hp_delta[0],
            acted[1], switched[1], status_mv[1], rec_mv[1], hp_delta[1],
            ev_flag,
        ]
        self.hist = [row] + self.hist[: V12_HIST - 1]
        if self.hist_len < V12_HIST:
            self.hist_len += 1

        # Advance EffectMemory & trap tracking on every commit so stateless models (hist_gru_d=0) stay chronological!
        self.effects.select(self._active_effects_list(0), self.active[self.viewer].species, self.turn, 0)
        self.effects.select(self._active_effects_list(1), self.active[self.foe].species, self.turn, 1)

        # Build rnative `last_rec` (matching rnative.zig:694-716 for mid-turn forceSwitch replacement updates)
        viewer_replaced = is_replacement and (self.viewer in self._pending_replacement_side)
        foe_replaced = is_replacement and (self.foe in self._pending_replacement_side)
        for prefix, s in (("own", self.viewer), ("opp", self.foe)):
            # Preserve opponent's faint-turn move/cant across viewer-only forceSwitch (rnative.zig:704,1385-1402),
            # while zeroing hp_change/status/fainted against the forceSwitch parent snapshot.
            if prefix == "opp" and viewer_replaced and not foe_replaced:
                self.last_rec["opp_hp_change"] = 0.0
                self.last_rec["opp_status"] = 0
                self.last_rec["opp_fainted"] = False
                continue
            # Preserve viewer's KO-dealing move/hp/status across opponent-only forceSwitch (rnative.zig:704-716)
            if prefix == "own" and foe_replaced and not viewer_replaced:
                continue
            sw = self._turn_switched[s]
            mv = self._turn_acted[s]
            rch = self._turn_recharged[s]
            cnt = self._turn_cant[s]
            if prefix == "opp" and foe_replaced and not viewer_replaced and not mv:
                # Match rnative.zig:707,716,1353 (`g.opp_faint_switch` is only set on opp-only faint, NOT Double-KO!)
                if self.last_rec["opp_kind"] == "move":
                    self.last_rec["opp_hp_change"] = 0.0
                    self.last_rec["opp_status"] = 0
                    self.last_rec["opp_fainted"] = False
                    continue
                kind, move_v, sp_v, cant_v = "none", "", "", "fainted"
            elif prefix == "own" and viewer_replaced and sw and not mv:
                # Match rnative.zig:696: viewer forceSwitch replacement carries forward prior own_cant (not hardcoded "fainted")
                kind, move_v, sp_v, cant_v = "switch", "", sw, self.last_rec["own_cant"]
            elif sw and not mv:
                kind, move_v, sp_v, cant_v = "switch", "", sw, None
            elif rch:
                kind, move_v, sp_v, cant_v = "recharge", "", "", "recharge"
            elif mv:
                kind, move_v, sp_v, cant_v = "move", mv, "", None
            else:
                other = "p2" if s == "p1" else "p1"
                if self._turn_woke[s]:
                    cnt = "wokeup"
                elif self._turn_fainted[s]:
                    cnt = "fainted"
                elif cnt is None and "binding" in self.active[other].volatiles:
                    cnt = "partiallytrapped"
                elif cnt is None and self._turn_fainted[other]:
                    cnt = "opponent_fainted"
                kind, move_v, sp_v, cant_v = "none", "", "", cnt

            sp0 = self._turn_start_active[s]
            sp1 = self.active[s].species
            m1 = self.sides_mons[s].get(sp1) if sp1 else None
            if sp0 and sp1 and sp0 == sp1 and m1 is not None:
                hp_ch = m1.hp_pct - self._turn_start_hp_pct[s]
                inflicted = m1.status if (self._turn_start_status[s] == 0 and m1.status != 7) else 0
                fnt = m1.status == 7
            else:
                hp_ch = 0.0
                inflicted = 0
                fnt = bool(self._turn_fainted[s]) if not is_replacement else False

            self.last_rec[f"{prefix}_kind"] = kind
            self.last_rec[f"{prefix}_move"] = move_v
            self.last_rec[f"{prefix}_species"] = sp_v
            self.last_rec[f"{prefix}_cant"] = cant_v
            self.last_rec[f"{prefix}_hp_change"] = hp_ch
            self.last_rec[f"{prefix}_status"] = inflicted
            self.last_rec[f"{prefix}_fainted"] = fnt

            who = 0 if prefix == "own" else 1
            if kind == "move":
                self.counter_selected[who] = move_v == "counter"
            elif cant_v is not None:
                self.counter_selected[who] = False

    def feed_line(self, line: str) -> None:
        """Apply one Pokémon Showdown protocol line to battle state."""
        if not line or not line.startswith("|"):
            return
        parts = line.split("|")
        if len(parts) < 2:
            return
        cmd = parts[1]

        if cmd == "turn":
            if len(parts) >= 3 and parts[2].isdigit():
                self._begin_turn(int(parts[2]))
            return

        if cmd in ("switch", "drag", "replace"):
            if len(parts) < 4:
                return
            side, nick = _split_ident(parts[2])
            if side is None:
                return
            sp, lvl = _species_from_details(parts[3])
            if not sp:
                return
            self.nick_to_sp[side][nick] = sp
            m = self._get_or_create_mon(side, sp, level=lvl)
            m.revealed = True
            if len(parts) >= 5:
                hp_cur, hp_max, hp_pct, st_id, is_exact = parse_hp_condition(parts[4])
                if is_exact:
                    m.hp_exact, m.max_hp_exact = hp_cur, hp_max
                m.hp_pct = hp_pct
                m.status = st_id
                if st_id != 1:
                    m.rest_sleep = False
                    m.sleep_elapsed = 0
            prev_sp = self.active[side].species
            if prev_sp != sp:
                # Clear temporary Transform/Conversion typing on departing Pokemon!
                if prev_sp and prev_sp in self.sides_mons[side]:
                    self.sides_mons[side][prev_sp].types_override = None
                if self._seen_turn_1:
                    self._turn_switched[side] = sp
                    self._turn_switch_in_hp_pct[side] = m.hp_pct
                    self._turn_switch_in_status[side] = m.status
                self.active[side].reset_for_switch(sp, m.status)
            # Switching out clears opponent's binding volatile on Gen 1 (never clobber opponent's Thrash/Bide ticks!)
            other = "p2" if side == "p1" else "p1"
            if "binding" in self.active[other].volatiles:
                self.active[other].volatiles.discard("binding")
                self.active[other].attack_ticks = 0
            return

        if cmd == "move":
            if len(parts) < 4:
                return
            side, sp = self._resolve(parts[2])
            if side is None or not sp:
                return
            mv = norm_id(parts[3])
            if not mv:
                return
            tags = parts[5:] if len(parts) > 5 else []
            tags_lo = [t.lower().strip() for t in tags]
            # Metronome / Mirror Move called moves must NOT be attributed to movepool or treated as locked continuation
            from_called = any(
                "[from]" in tl and ("metronome" in tl or "mirrormove" in tl or "mirror move" in tl)
                for tl in tags_lo
            )
            # Showdown emits `[from]Clamp` / `[from] Clamp` / `[from] Wrap` / `[from]move: Clamp` / `[from]lockedmove`
            from_locked = (not from_called) and any(
                "[from]" in tl and (
                    "lockedmove" in tl
                    or "move:" in tl
                    or any(tm in re.sub(r"[^a-z]", "", tl.split("]", 1)[-1]) for tm in TRAPPING_MOVES | THRASH_MOVES)
                )
                for tl in tags_lo
            )
            is_still_or_miss = any("[miss]" in tl or "[still]" in tl for tl in tags_lo)
            self._last_mover_side = side
            self._last_move_name = mv
            self._last_mover_damaging = self.tables.is_damaging_move(mv)
            if any("[miss]" in tl for tl in tags_lo) or (
                mv in ZERO_LASTDAMAGE_STATUS_MOVES and mv != "counter"
            ):
                self.last_damage_side = None
                self.last_damage_species = ""
                self.last_damage_pct = 0.0
                self.last_damage_exact = 0
            m = self._get_or_create_mon(side, sp)
            m.revealed = True
            is_charge_t1 = mv in CHARGE_MOVES and any("[still]" in tl for tl in tags_lo)
            if mv not in ("struggle", "recharge") and not from_called:
                if "transform" not in self.active[side].volatiles:
                    m.revealed_moves.add(mv)
                    if mv not in m.moves and len(m.moves) < 4:
                        m.moves.append(mv)
                if not from_locked and not is_charge_t1:
                    m.move_used[mv] = m.move_used.get(mv, 0) + 1
                    if mv in m.move_pp_exact:
                        pp, mx = m.move_pp_exact[mv]
                        m.move_pp_exact[mv] = (max(0, pp - 1), mx)
            self.active[side].last_move = mv
            self.active[side].volatiles.discard("mustrecharge")
            self._turn_acted[side] = mv
            other = "p2" if side == "p1" else "p1"
            if is_charge_t1:
                self.active[side].volatiles.add("charging")
            elif mv in CHARGE_MOVES:
                self.active[side].volatiles.discard("charging")
            if mv == "rage" and not is_still_or_miss:
                self.active[side].volatiles.add("rage")
            if mv in THRASH_MOVES and not is_still_or_miss:
                if "lockedmove" not in self.active[side].volatiles:
                    self._turn_thrash_started[side] = True
                    self.active[side].attack_ticks = 0
                self.active[side].volatiles.add("lockedmove")
            if mv in TRAPPING_MOVES and not is_still_or_miss:
                # Being hit by a trapping move cancels target's pending Hyper Beam recharge in Gen 1
                self.active[other].volatiles.discard("mustrecharge")
                if from_locked and "binding" in self.active[side].volatiles:
                    next_ticks = self.active[side].attack_ticks + 1
                    if next_ticks >= 4:
                        # Hit #5 is Gen 1's max partial-trapping duration: trap ends publicly (matches env.zig public_binding).
                        self.active[side].volatiles.discard("binding")
                        self.active[side].attack_ticks = 0
                    else:
                        self.active[side].volatiles.add("binding")
                        self.active[side].attack_ticks = next_ticks
                else:
                    self.active[side].volatiles.add("binding")
                    self.active[side].attack_ticks = 0
            else:
                if "binding" in self.active[side].volatiles:
                    self.active[side].volatiles.discard("binding")
                    self.active[side].attack_ticks = 0
            if mv == "hyperbeam" and not is_still_or_miss:
                self.active[side].volatiles.add("mustrecharge")
            if mv == "rest":
                m.rest_sleep = True
                m.sleep_elapsed = 0
            if mv == "haze":
                for sd in ("p1", "p2"):
                    self.active[sd].boosts = {"atk": 0, "def": 0, "spe": 0, "spa": 0}
                    self.active[sd].disable_move = ""
                    self.active[sd].disable_ticks = 0
                    for v in ("reflect", "lightscreen", "mist", "focusenergy", "leechseed", "confusion"):
                        self.active[sd].volatiles.discard(v)
                    # Gen 1 Haze resets active stats to stored stats WITHOUT calling statusModify (0 drops!)
                    self.active[sd].brn_drops = 0
                    self.active[sd].par_drops = 0
            return

        if cmd == "-mustrecharge":
            if len(parts) >= 3:
                side, _ = self._resolve(parts[2])
                if side is not None:
                    self.active[side].volatiles.add("mustrecharge")
            return

        if cmd == "-prepare":
            if len(parts) >= 3:
                side, _ = self._resolve(parts[2])
                if side is not None:
                    self.active[side].volatiles.add("charging")
            return

        if cmd in ("-miss", "-immune", "-fail"):
            if cmd == "-miss" or self._last_mover_damaging:
                self.last_damage_side = None
                self.last_damage_species = ""
                self.last_damage_pct = 0.0
                self.last_damage_exact = 0
            if self._last_mover_damaging and self._last_mover_side is not None and self._last_move_name == "hyperbeam":
                # Hyper Beam missing / hitting Ghost (-immune) / failing does NOT recharge in Gen 1!
                self.active[self._last_mover_side].volatiles.discard("mustrecharge")
            return

        if cmd in ("-damage", "-heal", "-sethp"):
            if len(parts) < 4:
                return
            side, sp = self._resolve(parts[2])
            if side is None or not sp:
                return
            m = self._get_or_create_mon(side, sp)
            prev_pct = m.hp_pct
            prev_exact = m.hp_exact
            hp_cur, hp_max, hp_pct, st_id, is_exact = parse_hp_condition(parts[3])
            if is_exact:
                m.hp_exact, m.max_hp_exact = hp_cur, hp_max
            m.hp_pct = hp_pct
            # Never clear a non-zero status on -damage/-heal/-sethp if the line omits the status tag;
            # status cures arrive via |-curestatus|, |faint|, or authoritative request/live sync.
            if hp_pct <= 0.0 or st_id == 7:
                m.status = 7
                m.rest_sleep = False
                m.sleep_elapsed = 0
            elif st_id != 0:
                m.status = st_id
            tags = parts[4:] if len(parts) > 4 else []
            tags_lo = [t.lower() for t in tags]
            if cmd == "-damage":
                if self._pending_sub_cost == side:
                    # Substitute creation HP cost does NOT overwrite Gen 1 Counter last_damage!
                    self._pending_sub_cost = None
                    return
                is_conf_hit = any("[from]" in tl and "confusion" in tl for tl in tags_lo)
                passive = any(tl.startswith("[from]") for tl in tags_lo)
                if is_conf_hit:
                    # Confusion self-hit breaks binding/lockedmove/bide/charging, sets cant="confusion", and updates last_damage
                    self._turn_cant[side] = "confusion"
                    self._turn_confusion_ticked[side] = True
                    for v in ("binding", "lockedmove", "bide", "charging"):
                        self.active[side].volatiles.discard(v)
                    self.active[side].attack_ticks = 0
                if (not passive) or is_conf_hit:
                    self.last_damage_side = side
                    self.last_damage_species = sp
                    self.last_damage_pct = max(0.0, (prev_pct - hp_pct) * 100.0)
                    if is_exact and prev_exact > hp_cur:
                        self.last_damage_exact = prev_exact - hp_cur
                    else:
                        self.last_damage_exact = 0
            elif cmd == "-heal":
                if any("[from]" in tl and "drain" in tl for tl in tags_lo):
                    # Gen 1 drain healing sets last_damage = heal_amount (mechanics.zig:622-626)
                    self.last_damage_side = side
                    self.last_damage_species = sp
                    self.last_damage_pct = max(0.0, (hp_pct - prev_pct) * 100.0)
                    if is_exact and hp_cur > prev_exact:
                        self.last_damage_exact = hp_cur - prev_exact
                    else:
                        self.last_damage_exact = 0
            return

        if cmd == "-status":
            if len(parts) < 4:
                return
            side, sp = self._resolve(parts[2])
            if side is None or not sp:
                return
            m = self._get_or_create_mon(side, sp)
            st_id = STATUS_TO_ID.get(parts[3].strip().lower(), 0)
            m.status = st_id
            self._turn_status_inflicted[side] = st_id
            self._turn_progress = True
            self._turn_ev_flag = True
            if st_id in (1, 3):
                if st_id == 1:
                    tags = parts[4:] if len(parts) > 4 else []
                    m.rest_sleep = any("rest" in t.lower() for t in tags) or self._turn_acted[side] == "rest"
                    m.sleep_elapsed = 0
                if self.active[side].species == sp:
                    # Sleep / Freeze cancels pending Hyper Beam recharge / charging / locked moves in Gen 1
                    for v in ("mustrecharge", "charging", "lockedmove", "binding", "bide"):
                        self.active[side].volatiles.discard(v)
                    self.active[side].attack_ticks = 0
            if self.active[side].species == sp:
                if st_id == 2:
                    self.active[side].brn_drops = 1
                elif st_id == 4:
                    self.active[side].par_drops = 1
            return

        if cmd == "-curestatus":
            if len(parts) < 4:
                return
            side, sp = self._resolve(parts[2])
            if side is None or not sp:
                return
            m = self._get_or_create_mon(side, sp)
            was_slp = m.status == 1
            m.status = 0
            m.rest_sleep = False
            m.sleep_elapsed = 0
            if self.active[side].species == sp:
                self.active[side].brn_drops = 0
                self.active[side].par_drops = 0
            if was_slp:
                self._turn_woke[side] = True
            return

        if cmd == "faint":
            if len(parts) < 3:
                return
            side, sp = self._resolve(parts[2])
            if side is None or not sp:
                return
            m = self._get_or_create_mon(side, sp)
            m.hp_exact = 0
            m.hp_pct = 0.0
            m.status = 7
            m.rest_sleep = False
            m.sleep_elapsed = 0
            self._turn_fainted[side] = True
            self._turn_progress = True
            self._turn_ev_flag = True
            # Gen 1 KO skips Hyper Beam recharge
            other = "p2" if side == "p1" else "p1"
            self.active[other].volatiles.discard("mustrecharge")
            self.active[other].volatiles.discard("binding")
            return

        if cmd in ("-boost", "-unboost"):
            if len(parts) < 5:
                return
            side, _ = self._resolve(parts[2])
            if side is None:
                return
            stat = parts[3].strip().lower()
            amt = int(parts[4]) if parts[4].lstrip("-").isdigit() else 1
            if cmd == "-unboost":
                amt = -amt
            # Gen 1 Showdown emits BOTH |-boost/-unboost|...|spa|N AND |spd|N for every Special change.
            # Applying both would double-count Special drops/boosts (-2 instead of -1). Ignore "spd".
            if stat == "spd":
                return
            prev_val = self.active[side].boosts.get(stat, 0) if stat in self.active[side].boosts else 0
            if stat == "spa":
                self.active[side].boosts["spa"] = max(-6, min(6, self.active[side].boosts["spa"] + amt))
            elif stat in self.active[side].boosts:
                self.active[side].boosts[stat] = max(-6, min(6, self.active[side].boosts[stat] + amt))
            # Gen 1 Burn/Paralysis stat-modification reapplication glitch (exact match to mechanics.zig:2574,2688)
            sp_s = self.active[side].species
            m_s = self.sides_mons[side].get(sp_s) if sp_s else None
            st_s = m_s.status if m_s else 0
            other = "p2" if side == "p1" else "p1"
            sp_o = self.active[other].species
            m_o = self.sides_mons[other].get(sp_o) if sp_o else None
            st_o = m_o.status if m_o else 0
            if cmd == "-boost" and amt > 0:
                if stat == "atk":
                    self.active[side].brn_drops = 0
                elif stat == "spe":
                    self.active[side].par_drops = 0
                # Non-Rage boosts re-apply statusModify on the opponent (mechanics.zig:2513,2574)
                is_rage_boost = (
                    self._turn_acted[side] == "rage"
                    or "rage" in self.active[side].volatiles
                    or any("[from]" in t.lower() and "rage" in t.lower() for t in parts[5:])
                )
                if (not is_rage_boost) and (stat not in self.active[side].boosts or self.active[side].boosts[stat] != prev_val):
                    if st_o == 2:
                        self.active[other].brn_drops = min(8, self.active[other].brn_drops + 1)
                    elif st_o == 4:
                        self.active[other].par_drops = min(4, self.active[other].par_drops + 1)
            elif cmd == "-unboost" and amt < 0:
                if stat == "atk" and st_s == 2:
                    self.active[side].brn_drops = 1
                elif stat == "spe" and st_s == 4:
                    self.active[side].par_drops = 1
                elif stat not in self.active[side].boosts or self.active[side].boosts[stat] != prev_val:
                    if st_s == 2:
                        self.active[side].brn_drops = min(8, self.active[side].brn_drops + 1)
                    elif st_s == 4:
                        self.active[side].par_drops = min(4, self.active[side].par_drops + 1)
            return

        if cmd == "-clearallboost":
            for sd in ("p1", "p2"):
                self.active[sd].boosts = {"atk": 0, "def": 0, "spe": 0, "spa": 0}
                # Gen 1 Haze resets active stats to stored stats without statusModify (0 drops)
                self.active[sd].brn_drops = 0
                self.active[sd].par_drops = 0
            return

        if cmd == "-transform":
            if len(parts) < 4:
                return
            side, sp = self._resolve(parts[2])
            tside, tsp = self._resolve(parts[3])
            if side is None or tside is None or not sp or not tsp:
                return
            self.active[side].volatiles.add("transform")
            self.active[side].boosts = dict(self.active[tside].boosts)
            tm = self.sides_mons[tside].get(tsp)
            # Copy target's base (atk, def, spe, spc) battle stats so Ditto doesn't compute base-48 stats!
            t_st = self._stats_of(tm) if tm is not None else self.tables.generic_stats.get(tsp, (300.0, 200.0, 200.0, 200.0, 200.0))
            self.active[side].transform_stats = (t_st[1], t_st[2], t_st[3], t_st[4])
            if sp in self.sides_mons[side]:
                self.sides_mons[side][sp].types_override = self._types_of(tm) if tm else self.tables.species_types.get(tsp)
            return

        if cmd == "-start":
            if len(parts) < 4:
                return
            side, sp = self._resolve(parts[2])
            if side is None:
                return
            eff = _effect_name(parts[3])
            tags_lo = [t.lower() for t in parts[4:]] if len(parts) > 4 else []
            if eff == "disable":
                mv = norm_id(parts[4]) if len(parts) >= 5 else "disable"
                self.active[side].disable_move = mv
                self.active[side].disable_ticks = 0
                self._turn_disable_inflicted[side] = True
                if mv and sp in self.sides_mons[side] and "transform" not in self.active[side].volatiles:
                    m_d = self.sides_mons[side][sp]
                    m_d.revealed_moves.add(mv)
                    if mv not in m_d.moves and len(m_d.moves) < 4:
                        m_d.moves.append(mv)
            elif eff == "typechange":
                if len(parts) >= 5 and sp in self.sides_mons[side]:
                    ts = tuple(norm_id(t) for t in parts[4].split("/") if norm_id(t))
                    if ts:
                        self.sides_mons[side][sp].types_override = ts
            elif eff == "substitute":
                self.active[side].volatiles.add("substitute")
                self._pending_sub_cost = side
            elif eff == "bide":
                self.active[side].volatiles.add("bide")
                self.active[side].attack_ticks = 0
                self._turn_bide_started[side] = True
            elif eff == "confusion":
                self.active[side].volatiles.add("confusion")
                if any("fatigue" in tl or "silent" in tl for tl in tags_lo):
                    self.active[side].volatiles.discard("lockedmove")
                    self.active[side].attack_ticks = 0
            elif eff in ("focusenergy", "leechseed", "lightscreen", "mist", "rage", "reflect", "transform", "lockedmove"):
                self.active[side].volatiles.add(eff)
            return

        if cmd == "-end":
            if len(parts) < 4:
                return
            side, _ = self._resolve(parts[2])
            if side is None:
                return
            eff = _effect_name(parts[3])
            if eff == "disable":
                self.active[side].disable_move = ""
                self.active[side].disable_ticks = 0
            else:
                self.active[side].volatiles.discard(eff)
                other = "p2" if side == "p1" else "p1"
                if eff == "substitute":
                    # Gen 1 breaking a Substitute skips Hyper Beam recharge AND zeroes Counter last_damage
                    self.active[other].volatiles.discard("mustrecharge")
                    if self._last_mover_damaging:
                        self.last_damage_side = None
                        self.last_damage_species = ""
                        self.last_damage_pct = 0.0
                        self.last_damage_exact = 0
                elif eff in ("wrap", "bind", "firespin", "clamp", "partiallytrapped"):
                    self.active[other].volatiles.discard("binding")
                    self.active[other].attack_ticks = 0
            return

        if cmd == "cant":
            if len(parts) < 4:
                return
            side, sp = self._resolve(parts[2])
            if side is None:
                return
            reason = _effect_name(parts[3])
            if reason == "recharge":
                self._turn_recharged[side] = True
                self.active[side].volatiles.discard("mustrecharge")
                self._turn_cant[side] = "recharge"
            elif reason == "slp":
                self._turn_cant[side] = "slp"
                # Track both normal sleep AND Rest sleep turns (matches fixed env.zig DurationTicks.sleep!)
                if sp in self.sides_mons[side]:
                    self.sides_mons[side][sp].sleep_elapsed += 1
            elif reason == "par":
                self._turn_cant[side] = "par"
                # Full paralysis breaks binding, lockedmove, bide, and charging locks in Gen 1
                for v in ("binding", "lockedmove", "bide", "charging"):
                    self.active[side].volatiles.discard(v)
                self.active[side].attack_ticks = 0
            elif reason == "flinch":
                self._turn_cant[side] = "flinch"
                self.active[side].volatiles.discard("mustrecharge")
                self.active[side].volatiles.discard("charging")
            elif reason == "disable":
                self._turn_cant[side] = "disable"
            elif reason == "confusion":
                self._turn_cant[side] = "confusion"
                self._turn_confusion_ticked[side] = True
            elif reason in CANT_TO_IDX:
                self._turn_cant[side] = reason
            return

        if cmd == "-activate":
            if len(parts) < 4:
                return
            side, _ = self._resolve(parts[2])
            if side is None:
                return
            eff = _effect_name(parts[3])
            if eff in TRAPPING_MOVES:
                other = "p2" if side == "p1" else "p1"
                self.active[other].volatiles.add("binding")
            elif eff == "bide":
                self._turn_bide_continued[side] = True
            elif eff == "confusion":
                self._turn_confusion_ticked[side] = True
            elif eff == "substitute" and self._last_mover_damaging:
                # Hit absorbed by Substitute: zeroes Gen 1 Counter last_damage
                self.last_damage_side = None
                self.last_damage_species = ""
                self.last_damage_pct = 0.0
                self.last_damage_exact = 0
            return

    def _types_of(self, m: _MonTrack) -> tuple[str, ...]:
        if m.types_override:
            return m.types_override
        return self.tables.species_types.get(m.species, ("normal",))

    def _stats_of(self, m: _MonTrack) -> tuple[float, float, float, float, float]:
        if m.true_stats is not None:
            return m.true_stats
        return self.tables.generic_stats.get(m.species, (300.0, 200.0, 200.0, 200.0, 200.0))

    def _bench_battle_stats(self, m: _MonTrack) -> tuple[float, float, float, float, float]:
        """Benched battle stats (Gen 1 switchIn always applies Burn /2 and Para /4; matches fixed rnative.zig!)."""
        hp, atk, dfn, spe, spc = self._stats_of(m)
        if m.status == 2:
            atk = max(1.0, math.floor(atk / 2.0))
        if m.status == 4:
            spe = max(1.0, math.floor(spe / 4.0))
        return hp, atk, dfn, spe, spc

    def _active_battle_stats(self, side: str, m: _MonTrack) -> tuple[float, float, float, float, float]:
        hp, atk, dfn, spe, spc = self._stats_of(m)
        act = self.active[side]
        if act.transform_stats is not None:
            atk, dfn, spe, spc = act.transform_stats
        b = act.boosts
        atk = _boosted_stat(atk, b["atk"])
        dfn = _boosted_stat(dfn, b["def"])
        spe = _boosted_stat(spe, b["spe"])
        spc = _boosted_stat(spc, b["spa"])
        if m.status == 2:  # brn (with Gen 1 reapplication / Swords Dance clear)
            for _ in range(act.brn_drops):
                atk = max(1.0, math.floor(atk / 2.0))
        if m.status == 4:  # par (with Gen 1 reapplication / Agility clear)
            for _ in range(act.par_drops):
                spe = max(1.0, math.floor(spe / 4.0))
        return hp, atk, dfn, spe, spc

    def _board_damage_fraction(
        self,
        atk_mon: _MonTrack,
        def_mon: _MonTrack,
        mv: str,
        atk_b: dict[str, int],
        def_b: dict[str, int],
        as_gen: tuple[float, float, float, float, float],
        ds_gen: tuple[float, float, float, float, float],
    ) -> float:
        """Exact `rnative.zig` damageFraction (used in `field[0..8]`)."""
        info = self.tables.moves.get(mv)
        if not info:
            return 0.0
        power = int(info[0])
        mtype = info[1].lower()
        def_types = self._types_of(def_mon)
        atk_types = self._types_of(atk_mon)

        fixed = {"seismictoss": 100.0, "nightshade": 100.0, "sonicboom": 20.0, "dragonrage": 40.0}.get(mv)
        ohko = mv in ("fissure", "guillotine", "horndrill")
        if fixed is not None or ohko:
            if mv != "nightshade":
                for t in def_types:
                    if self.tables.effectiveness(mtype, t) == 0.0:
                        return 0.0
            if ohko:
                return 1.0
            return min(1.0, fixed / max(1.0, ds_gen[0]))
        if power <= 0:
            return 0.0
        if mtype in PHYSICAL_TYPES:
            atk = _boosted_linear(as_gen[1], atk_b["atk"])
            dfn = _boosted_linear(ds_gen[2], def_b["def"])
        else:
            atk = _boosted_linear(as_gen[4], atk_b["spa"])
            dfn = _boosted_linear(ds_gen[4], def_b["spa"])
        if atk >= 256.0 or dfn >= 256.0:
            atk = max(1.0, math.floor(atk / 4.0))
            dfn = max(1.0, math.floor(dfn / 4.0))
        if mv in ("explosion", "selfdestruct"):
            dfn = max(1.0, math.floor(dfn / 2.0))
        dmg = (42 * power * int(atk)) // max(1, int(dfn))
        dmg = (dmg // 50) + 2
        if mtype in atk_types:
            dmg = (dmg * 3) // 2
        mult = 1.0
        for t in def_types:
            mult *= self.tables.effectiveness(mtype, t)
        dmg = int(dmg * mult)
        if mult > 0.0:
            dmg = max(1, dmg)
        return min(1.0, float(dmg) / max(1.0, ds_gen[0]))

    def _gen1_damage_hp(
        self,
        atk_mon: _MonTrack,
        def_mon: _MonTrack,
        a_st: tuple[float, float, float, float, float],
        d_st: tuple[float, float, float, float, float],
        def_reflect: bool,
        def_lightscreen: bool,
        mv: str,
    ) -> float:
        """Exact `rnative.zig` gen1Damage (used in `damage [288]`)."""
        info = self.tables.moves.get(mv)
        if not info:
            return 0.0
        mtype = info[1].lower()
        def_types = self._types_of(def_mon)
        atk_types = self._types_of(atk_mon)
        if mv not in IGNORES_IMMUNITY_MOVES:
            for t in def_types:
                if self.tables.effectiveness(mtype, t) == 0.0:
                    return 0.0
        if mv in ("seismictoss", "nightshade"):
            return 100.0
        if mv == "sonicboom":
            return 20.0
        if mv == "dragonrage":
            return 40.0
        if mv == "psywave":
            return 149.0
        if mv == "superfang":
            return max(1.0, math.floor(round(def_mon.hp_pct * d_st[0]) / 2.0))
        if mv in ("fissure", "guillotine", "horndrill"):
            return 0.0 if d_st[3] > a_st[3] else d_st[0]
        if mv in ("counter", "bide"):
            return 0.0
        if mv == "dreameater" and def_mon.status != 1:
            return 0.0
        power = int(info[0])
        if power <= 0:
            return 0.0
        physical = mtype in PHYSICAL_TYPES
        atk = int(a_st[1] if physical else a_st[4])
        dfn = int(d_st[2] if physical else d_st[4])
        if (physical and def_reflect) or ((not physical) and def_lightscreen):
            dfn *= 2
        if atk >= 256 or dfn >= 256:
            atk = max(1, (atk // 4) % 256)
            dfn = (dfn // 4) % 256
            if dfn == 0:
                dfn = 1
        if physical and mv in ("explosion", "selfdestruct"):
            dfn = max(1, dfn // 2)
        dmg = (42 * power * atk) // max(1, dfn)
        dmg = min(997, dmg // 50) + 2
        if mtype in atk_types:
            dmg += dmg // 2
        for t in def_types:
            e = self.tables.effectiveness(mtype, t)
            if e > 1.0:
                dmg = (dmg * 20) // 10
            elif 0.0 < e < 1.0:
                dmg = (dmg * 5) // 10
        if dmg == 0:
            return 0.0
        return float(dmg * self.tables.move_hits(mv))

    def _counter_fraction(self, user: int, own_hp: float, opp_hp: float) -> float:
        if self.last_damage_side is None or self.last_damage_pct <= 0.0:
            return 0.0
        target = 1 - user
        t_side = self.foe if user == 0 else self.viewer
        moved = self.active[t_side].last_move
        if moved == "counter":
            return 0.0
        info = self.tables.moves.get(moved)
        if not info or int(info[0]) <= 0 or info[1].lower() not in COUNTERABLE_TYPES:
            return 0.0
        t_cant = self.last_rec["opp_cant" if target == 1 else "own_cant"]
        if self.counter_selected[target] and t_cant is None:
            return 0.0
        v_gen = self.tables.generic_stats.get(self.last_damage_species)
        victim_hp = v_gen[0] if v_gen else (own_hp if self.last_damage_side == self.viewer else opp_hp)
        target_hp = opp_hp if user == 0 else own_hp
        return min(1.0, 2.0 * (self.last_damage_pct / 100.0) * victim_hp / max(1.0, target_hp))

    def _trap_probability(self, trapper_idx: int) -> float:
        """Exact publicTrapProb(uses) from attack_ticks (works identically for recurrent AND stateless models!)."""
        side = self.viewer if trapper_idx == 0 else self.foe
        if "binding" not in self.active[side].volatiles:
            self.trap[trapper_idx] = None
            return 0.0
        uses = int(self.active[side].attack_ticks) + 1
        return {1: 1.0, 2: 5.0 / 8.0, 3: 2.0 / 5.0, 4: 0.5}.get(uses, 0.0)

    def _active_effects_list(self, side_idx: int) -> list[str]:
        mine_s = self.viewer if side_idx == 0 else self.foe
        theirs_s = self.foe if side_idx == 0 else self.viewer
        mine = self.active[mine_s].volatiles
        theirs = self.active[theirs_s].volatiles
        last_mv = self.active[mine_s].last_move
        trap_mv = self.active[theirs_s].last_move
        out: list[str] = []
        for v in ("bide", "confusion", "focusenergy", "leechseed", "lightscreen", "mist", "rage", "reflect", "substitute", "mustrecharge", "lockedmove"):
            if v in mine:
                e = last_mv if (v == "lockedmove" and last_mv in TRAPPING_MOVES) else v
                if e not in out:
                    out.append(e)
        if "binding" in theirs:
            e = trap_mv if trap_mv in TRAPPING_MOVES else "partiallytrapped"
            if e not in out:
                out.append(e)
        return out

    def canonical_parties(self) -> tuple[list[_MonTrack], list[_MonTrack], list[str], list[str]]:
        """Return `(ordered_own, sorted_opp, own_active_moves_sorted, own_living_reserves_sorted)`."""
        own_dict = self.sides_mons[self.viewer]
        own_act_sp = self.active[self.viewer].species
        ordered: list[_MonTrack] = []
        if own_act_sp and own_act_sp in own_dict:
            ordered.append(own_dict[own_act_sp])
        living = [m for sp, m in own_dict.items() if sp != own_act_sp and m.alive]
        fainted = [m for sp, m in own_dict.items() if sp != own_act_sp and not m.alive]
        living.sort(key=lambda m: m.species)
        fainted.sort(key=lambda m: m.species)
        ordered.extend(living)
        ordered.extend(fainted)
        ordered = ordered[:6]

        opp_dict = self.sides_mons[self.foe]
        opp_rev = [m for m in opp_dict.values() if m.revealed]
        opp_rev.sort(key=lambda m: m.species)
        opp_rev = opp_rev[:6]

        act_mvs_src = self.active[self.viewer].active_moves_override if (ordered and self.active[self.viewer].active_moves_override) else (ordered[0].moves if ordered else [])
        own_act_mvs = sorted(act_mvs_src[:4], key=move_sort_key) if ordered else []
        reserves = [m.species for m in ordered[1:] if m.alive][:5]
        return ordered, opp_rev, own_act_mvs, reserves

    def encode(self, *, force_switch: bool = False, advance_decision: bool = False) -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
        """Encode current state into exact `(ids [78] int16, floats [592] float32, act_moves, reserves)`."""
        if advance_decision:
            self.decisions += 1
        if self.decisions == 0:
            self.decisions = 1
        ordered, opp_rev, own_act_mvs, reserves = self.canonical_parties()
        own_act_sp = self.active[self.viewer].species
        opp_act_sp = self.active[self.foe].species
        own_act_mon = ordered[0] if ordered else _MonTrack(species=own_act_sp)
        opp_act_mon = self.sides_mons[self.foe].get(opp_act_sp) or (opp_rev[0] if opp_rev else _MonTrack(species=opp_act_sp))

        ids = np.zeros(IDS_DIM, dtype=np.int16)
        floats = np.zeros(FLOATS_DIM, dtype=np.float32)

        # ---- 1. IDs [78] & own [6x10] & opp [6x7] ----
        own_moves_sorted: list[list[str]] = []
        for slot, m in enumerate(ordered):
            src_mvs = self.active[self.viewer].active_moves_override if (slot == 0 and self.active[self.viewer].active_moves_override) else m.moves
            mvs = sorted(src_mvs[:4], key=move_sort_key)
            own_moves_sorted.append(mvs)
            ids[slot] = self.tables.species_ids.get(m.species, 0)
            ids[6 + slot] = m.status if m.alive else 7
            for j, mv in enumerate(mvs):
                ids[12 + slot * 4 + j] = self.tables.move_ids.get(mv, 0)
                if mv in m.move_pp_exact:
                    pp, mx = m.move_pp_exact[mv]
                else:
                    mx = self.tables.max_pp(mv)
                    pp = max(0, mx - m.move_used.get(mv, 0))
                floats[slot * 10 + 6 + j] = min(1.0, float(pp) / float(max(1, mx))) if mx > 0 else 0.0
            floats[slot * 10 + 0] = float(m.hp_pct) if m.alive else 0.0
            is_act = m.species == own_act_sp
            floats[slot * 10 + 1] = 1.0 if is_act else 0.0
            if is_act:
                b = self.active[self.viewer].boosts
                floats[slot * 10 + 2] = _boost_feat(b["atk"])
                floats[slot * 10 + 3] = _boost_feat(b["def"])
                floats[slot * 10 + 4] = _boost_feat(b["spe"])
                floats[slot * 10 + 5] = _boost_feat(b["spa"])

        opp_moves_sorted: list[list[str]] = []
        for slot, m in enumerate(opp_rev):
            mvs = sorted(m.moves[:4], key=move_sort_key)
            opp_moves_sorted.append(mvs)
            ids[36 + slot] = self.tables.species_ids.get(m.species, 0)
            ids[42 + slot] = m.status if m.alive else 7
            for j, mv in enumerate(mvs):
                ids[48 + slot * 4 + j] = self.tables.move_ids.get(mv, 0)
            base_o = 60 + slot * 7
            floats[base_o + 0] = 1.0
            floats[base_o + 1] = float(m.hp_pct)
            is_act = m.species == opp_act_sp
            floats[base_o + 2] = 1.0 if is_act else 0.0
            if is_act:
                b = self.active[self.foe].boosts
                floats[base_o + 3] = _boost_feat(b["atk"])
                floats[base_o + 4] = _boost_feat(b["def"])
                floats[base_o + 5] = _boost_feat(b["spe"])
                floats[base_o + 6] = _boost_feat(b["spa"])

        # ---- 2. last IDs [6] & last floats [34] (floats[102..136]) ----
        for s_i, pref in enumerate(("own", "opp")):
            kind = self.last_rec[f"{pref}_kind"]
            mv = self.last_rec[f"{pref}_move"]
            sp = self.last_rec[f"{pref}_species"]
            cnt = self.last_rec[f"{pref}_cant"]
            hp_ch = self.last_rec[f"{pref}_hp_change"]
            fnt = self.last_rec[f"{pref}_fainted"]
            st = self.last_rec[f"{pref}_status"]
            base_l = 102 + s_i * 17
            floats[base_l + KIND_TO_IDX.get(kind, 3)] = 1.0
            floats[base_l + 4] = max(-1.0, min(1.0, float(hp_ch)))
            floats[base_l + 5] = 1.0 if fnt else 0.0
            if cnt and cnt in CANT_TO_IDX:
                floats[base_l + 6 + CANT_TO_IDX[cnt]] = 1.0
            mv_id = self.tables.move_ids.get(mv, 0) if kind == "move" else 0
            sp_id = self.tables.species_ids.get(sp, 0) if kind == "switch" else 0
            if s_i == 0:
                ids[72], ids[74], ids[76] = mv_id, sp_id, st
            else:
                ids[73], ids[75], ids[77] = mv_id, sp_id, st

        # ---- 3. field floats [39] (floats[136..175]) ----
        own_gen = self.tables.generic_stats.get(own_act_mon.species, (300.0, 200.0, 200.0, 200.0, 200.0))
        opp_gen = self.tables.generic_stats.get(opp_act_mon.species, (300.0, 200.0, 200.0, 200.0, 200.0))
        own_b = self.active[self.viewer].boosts
        opp_b = self.active[self.foe].boosts
        opp_act_mvs = sorted(opp_act_mon.moves[:4], key=move_sort_key)

        def _board_mv_dmg(user: int, am: _MonTrack, dm: _MonTrack, mv: str, ab: dict, db: dict, ag: tuple, dg: tuple) -> float:
            if mv == "counter":
                return self._counter_fraction(user, own_gen[0], opp_gen[0])
            if mv == "superfang":
                if dm.hp_pct <= 0.0:
                    return 0.0
                return max(1.0, float(int(dm.hp_pct * dg[0]) // 2)) / max(1.0, dg[0])
            if mv == "psywave":
                return min(1.0, 149.0 / max(1.0, dg[0]))
            if mv == "bide":
                return 0.0
            return self._board_damage_fraction(am, dm, mv, ab, db, ag, dg)

        f0 = 136
        for j, mv in enumerate(own_act_mvs[:4]):
            floats[f0 + j] = _board_mv_dmg(0, own_act_mon, opp_act_mon, mv, own_b, opp_b, own_gen, opp_gen)
        for j, mv in enumerate(opp_act_mvs[:4]):
            floats[f0 + 4 + j] = _board_mv_dmg(1, opp_act_mon, own_act_mon, mv, opp_b, own_b, opp_gen, own_gen)
        floats[f0 + 8] = own_gen[3] / 500.0
        floats[f0 + 9] = opp_gen[3] / 500.0
        edges = (2, 4, 8, 16, 32, 64, 128)
        bucket = len(edges)
        for i, e in enumerate(edges):
            if self.decisions < e:
                bucket = i
                break
        floats[f0 + 10 + bucket] = 1.0
        alive_own = sum(1 for m in ordered if m.alive)
        fainted_opp = sum(1 for m in opp_rev if not m.alive)
        floats[f0 + 18] = float(alive_own) / 6.0
        floats[f0 + 19] = float(max(0, 6 - fainted_opp)) / 6.0
        floats[f0 + 20] = 1.0 if force_switch else 0.0
        floats[f0 + 21] = 0.0

        own_eff = self.effects.select(self._active_effects_list(0), own_act_sp, self.turn, 0)
        opp_eff = self.effects.select(self._active_effects_list(1), opp_act_sp, self.turn, 1)
        for i, sc in enumerate(("reflect", "lightscreen", "mist")):
            floats[f0 + 22 + i] = 1.0 if own_eff == sc else 0.0
            floats[f0 + 25 + i] = 1.0 if opp_eff == sc else 0.0
        floats[f0 + 28] = self._trap_probability(1)  # player trapped by opponent
        floats[f0 + 29] = self._trap_probability(0)  # opponent trapped by player
        for side_i, sd in enumerate((self.viewer, self.foe)):
            vols = self.active[sd].volatiles
            for i, e in enumerate(("substitute", "confusion", "leechseed", "focusenergy")):
                floats[f0 + 30 + side_i * 4 + i] = 1.0 if e in vols else 0.0
        floats[f0 + 38] = 0.0

        # ---- 4. damage matrix [288 = 6x6x8] (floats[175..463]) ----
        own_fighters = []
        for i, m in enumerate(ordered):
            st = self._active_battle_stats(self.viewer, m) if i == 0 else self._bench_battle_stats(m)
            own_fighters.append((
                st,
                (i == 0) and ("reflect" in self.active[self.viewer].volatiles),
                (i == 0) and ("lightscreen" in self.active[self.viewer].volatiles),
            ))
        for j, dm in enumerate(opp_rev):
            if not dm.alive:
                continue
            is_opp_act = dm.species == opp_act_sp
            d_st = self._active_battle_stats(self.foe, dm) if is_opp_act else self._bench_battle_stats(dm)
            d_ref = is_opp_act and ("reflect" in self.active[self.foe].volatiles)
            d_ls = is_opp_act and ("lightscreen" in self.active[self.foe].volatiles)
            for i, am in enumerate(ordered):
                if not am.alive:
                    continue
                a_st, a_ref, a_ls = own_fighters[i]
                both_act = (i == 0) and is_opp_act
                cell_o = 175 + (i * 6 + j) * 8
                for k, mv in enumerate(own_moves_sorted[i][:4]):
                    if mv == "counter":
                        dmg = self._counter_fraction(0, a_st[0], d_st[0]) * d_st[0] if both_act else 0.0
                    else:
                        dmg = self._gen1_damage_hp(am, dm, a_st, d_st, d_ref, d_ls, mv)
                    floats[cell_o + k] = min(1.0, dmg / max(1.0, d_st[0]))
                for k, mv in enumerate(opp_moves_sorted[j][:4]):
                    if mv == "counter":
                        dmg = self._counter_fraction(1, a_st[0], d_st[0]) * a_st[0] if both_act else 0.0
                    else:
                        dmg = self._gen1_damage_hp(dm, am, d_st, a_st, a_ref, a_ls, mv)
                    floats[cell_o + 4 + k] = min(1.0, dmg / max(1.0, a_st[0]))

        # ---- 5. extra features [63] (floats[463..526], exact `env.zig` extraFeatures) ----
        e0 = 463
        for slot, m in enumerate(ordered):
            if m.status == 1:
                floats[e0 + slot * 2] = min(1.0, float(m.sleep_elapsed) / 7.0)
                floats[e0 + slot * 2 + 1] = 1.0 if m.rest_sleep else 0.0
        for slot, m in enumerate(opp_rev):
            for j, mv in enumerate(opp_moves_sorted[slot][:4]):
                mx = min(self.tables.max_pp(mv), 61)
                rem = max(0, mx - m.move_used.get(mv, 0))
                floats[e0 + 12 + slot * 6 + j] = float(rem) / float(mx) if mx > 0 else 0.0
            if m.status == 1:
                floats[e0 + 12 + slot * 6 + 4] = min(1.0, float(m.sleep_elapsed) / 7.0)
                floats[e0 + 12 + slot * 6 + 5] = 1.0 if m.rest_sleep else 0.0

        av_own = self.active[self.viewer]
        av_opp = self.active[self.foe]
        floats[e0 + 48] = min(1.0, av_own.confusion_ticks / 4.0) if "confusion" in av_own.volatiles else 0.0
        floats[e0 + 49] = min(1.0, av_opp.confusion_ticks / 4.0) if "confusion" in av_opp.volatiles else 0.0
        floats[e0 + 50] = min(1.0, av_own.attack_ticks / 4.0) if (av_own.volatiles & {"binding", "lockedmove", "bide"}) else 0.0
        floats[e0 + 51] = min(1.0, av_opp.attack_ticks / 4.0) if (av_opp.volatiles & {"binding", "lockedmove", "bide"}) else 0.0
        floats[e0 + 52] = min(1.0, av_own.disable_ticks / 8.0) if av_own.disable_move else 0.0
        floats[e0 + 53] = min(1.0, av_opp.disable_ticks / 8.0) if av_opp.disable_move else 0.0

        own_spe = self._active_battle_stats(self.viewer, own_act_mon)[3] if own_act_sp else 0.0
        opp_spe = self._active_battle_stats(self.foe, opp_act_mon)[3] if opp_act_sp else 0.0
        floats[e0 + 54] = own_spe / 500.0
        floats[e0 + 55] = opp_spe / 500.0

        own_slp = any(m.alive and m.status == 1 and not m.rest_sleep for m in ordered)
        own_frz = any(m.alive and m.status == 3 for m in ordered)
        opp_slp = any(m.alive and m.status == 1 and not m.rest_sleep for m in opp_rev)
        opp_frz = any(m.alive and m.status == 3 for m in opp_rev)
        floats[e0 + 56] = 1.0 if own_slp else 0.0
        floats[e0 + 57] = 1.0 if opp_slp else 0.0
        floats[e0 + 58] = 1.0 if own_frz else 0.0
        floats[e0 + 59] = 1.0 if opp_frz else 0.0
        floats[e0 + 60] = min(1.0, float(self.turn) / 100.0)
        if own_spe > 0.0 and opp_spe > 0.0:
            floats[e0 + 61] = 1.0 if own_spe > opp_spe else (0.5 if own_spe == opp_spe else 0.0)
        floats[e0 + 62] = float(max(0, 6 - len(opp_rev))) / 6.0

        # ---- 6. v12 features [66] (floats[526..592], exact `env.zig` v12Features) ----
        v0 = 526
        own_seen_n = sum(1 for m in ordered if m.revealed)
        for slot, m in enumerate(ordered):
            if m.revealed:
                floats[v0 + slot] = 1.0
                for j, mv in enumerate(own_moves_sorted[slot][:4]):
                    if mv in m.revealed_moves:
                        floats[v0 + 6 + slot * 4 + j] = 1.0
        floats[v0 + 30] = min(1.0, float(self.turns_since_progress) / 32.0)
        floats[v0 + 31] = float(max(0, 6 - own_seen_n)) / 6.0
        o = v0 + 32
        for u in range(V12_HIST):
            for di in range(V12_HIST_DIM):
                floats[o] = self.hist[u][di]
                o += 1
        floats[v0 + 65] = float(min(self.hist_len, V12_HIST)) / float(V12_HIST)

        return ids, floats, own_act_mvs, reserves


def map_request_legal_slots(
    request: dict[str, Any],
    own_act_mvs: list[str],
    reserves: list[str],
) -> tuple[np.ndarray, dict[int, dict[str, Any]], dict[str, Any] | None]:
    """Map Showdown `request` legal options to policy slots `0..8`.

    Returns:
      legal         : [9] uint8 mask
      slot_to_opt   : slot -> {type, index (1-based), command, label, id}
      special_cmd   : if only an unmappable single option exists (e.g. recharge/struggle)
    """
    legal = np.zeros(SLOTS, dtype=np.uint8)
    slot_to_opt: dict[int, dict[str, Any]] = {}
    force_sw = bool((request.get("forceSwitch") or [False])[0])
    side_mons = (request.get("side") or {}).get("pokemon") or []

    # 1. Legal moves (slots 0..3) when not force-switching
    special_moves: list[dict[str, Any]] = []
    trapped = False
    if not force_sw:
        act_list = request.get("active") or []
        if act_list and isinstance(act_list[0], dict):
            trapped = bool(act_list[0].get("trapped"))
            for m_idx, mv_obj in enumerate(act_list[0].get("moves") or []):
                if mv_obj.get("disabled"):
                    continue
                mv_id = norm_id(mv_obj.get("id") or mv_obj.get("move", ""))
                disp = mv_obj.get("move") or mv_id
                pp = mv_obj.get("pp")
                maxpp = mv_obj.get("maxpp")
                pp_str = f" ({pp}/{maxpp} PP)" if (pp is not None and maxpp is not None) else ""
                opt = {
                    "type": "move",
                    "index": m_idx + 1,
                    "command": f"/choose move {m_idx + 1}",
                    "label": f"{disp}{pp_str}",
                    "name": disp,
                    "id": mv_id,
                }
                if mv_id in own_act_mvs:
                    slot = own_act_mvs.index(mv_id)
                    if slot < 4 and legal[slot] == 0:
                        legal[slot] = 1
                        slot_to_opt[slot] = opt
                elif mv_id == "fight" and own_act_mvs:
                    # Generic Fight when sleeping/frozen: mark all move slots and aggregate later
                    for s_i in range(min(4, len(own_act_mvs))):
                        legal[s_i] = 1
                        slot_to_opt[s_i] = {**opt, "fight_aggregate": True}
                else:
                    special_moves.append(opt)

    # 2. Legal switches (slots 4..8)
    if force_sw or not trapped:
        for p_idx, p in enumerate(side_mons):
            if p_idx == 0 or p.get("active"):
                continue
            cond = (p.get("condition") or "").strip()
            if cond == "0" or cond.endswith("fnt") or cond.startswith("0/"):
                continue
            sp, _ = _species_from_details(p.get("details", ""))
            disp_sp = (p.get("details") or sp).split(",")[0].strip()
            if sp in reserves:
                slot = 4 + reserves.index(sp)
                if slot < 9 and legal[slot] == 0:
                    legal[slot] = 1
                    slot_to_opt[slot] = {
                        "type": "switch",
                        "index": p_idx + 1,
                        "command": f"/choose switch {p_idx + 1}",
                        "label": f"Switch -> {disp_sp} ({cond})",
                        "name": disp_sp,
                        "id": sp,
                    }

    if int(legal.sum()) == 0 and special_moves:
        return legal, slot_to_opt, special_moves[0]
    return legal, slot_to_opt, None


def normalize_log_lines(raw_lines: list[str], viewer: str) -> list[str]:
    """Flatten multi-line chunks and resolve any Showdown `|split|<side>` pairs without duplication."""
    flat: list[str] = []
    for item in raw_lines:
        if item is None:
            continue
        s = str(item)
        if "\n" in s:
            flat.extend(s.splitlines())
        else:
            flat.append(s)
    out: list[str] = []
    i = 0
    n = len(flat)
    while i < n:
        ln = flat[i]
        if ln.startswith("|split|"):
            split_side = ln.split("|")[2].strip() if len(ln.split("|")) >= 3 else ""
            priv = flat[i + 1] if i + 1 < n else ""
            pub = flat[i + 2] if i + 2 < n else ""
            chosen = priv if split_side == viewer else pub
            if chosen:
                out.append(chosen)
            i += 3
            continue
        if ln:
            out.append(ln)
        i += 1
    return out


class OakShowdownAdapter:
    """Wraps any `OakRby5Model` (19.5M recurrent `v4`, stateless `v13`, `OakNano`, `OakPerceiver`) for Showdown."""

    def __init__(
        self,
        ckpt_path: str | Path,
        *,
        device: str | torch.device | None = None,
        tables_dir: str | Path = DEFAULT_TABLES_DIR,
        temperature: float = 1.0,
        min_prob: float = 0.1,
    ):
        import evaluate as ev  # local import keeps adapter reusable from any cwd

        if device is None:
            if torch.cuda.is_available():
                device = torch.device("cuda")
            elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                device = torch.device("mps")
            else:
                device = torch.device("cpu")
        self.device = torch.device(device)
        self.ckpt_path = str(ckpt_path)
        self.temperature = float(temperature)
        self.min_prob = float(min_prob)
        self._rng_salt = os.urandom(8).hex()
        self.model = ev.load_selfplay(self.ckpt_path, self.device)
        self.model.eval()
        self.tables = Gen1FeatureTables(tables_dir)

        cfg = self.model.cfg
        self.arch = getattr(cfg, "arch", type(self.model).__name__)
        self.hist_d = int(getattr(cfg, "hist_gru_d", 0)) + int(getattr(cfg, "post_mem_d", 0))
        self.has_hist = self.hist_d > 0
        self.has_q = bool(getattr(cfg, "q_head", False) and getattr(self.model, "q_move", None) is not None)
        self.n_params = sum(p.numel() for p in self.model.parameters())
        self.amp = self.device.type == "cuda"

        # Per-battle cache for incremental recurrent state & instant repeated polling
        self._cache: dict[str, dict[str, Any]] = {}

    def reset_battle(self, battle_id: str | None = None) -> None:
        if battle_id is None:
            self._cache.clear()
        else:
            self._cache.pop(battle_id, None)

    def _run_model(
        self,
        ids_np: np.ndarray,
        floats_np: np.ndarray,
        legal_np: np.ndarray,
        h_in: torch.Tensor | None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, torch.Tensor | None]:
        ids_t = torch.from_numpy(ids_np).unsqueeze(0).to(self.device)
        fl_t = torch.from_numpy(floats_np).unsqueeze(0).to(self.device)
        leg_t = torch.from_numpy(legal_np).unsqueeze(0).to(self.device)
        with torch.no_grad():
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.amp):
                fl_in = fl_t.bfloat16() if self.amp else fl_t.float()
                out = self.model(
                    ids_t, fl_in, leg_t,
                    with_q=self.has_q,
                    hard_mask=False,
                    h_in=h_in,
                    return_h=self.has_hist,
                )
        if self.has_hist and self.has_q:
            pol_lg, val_lg, q_lg, h_new = out
        elif self.has_hist:
            pol_lg, val_lg, h_new = out
            q_lg = None
        elif self.has_q:
            pol_lg, val_lg, q_lg = out
            h_new = None
        else:
            pol_lg, val_lg = out
            q_lg, h_new = None, None
        pol_np = pol_lg[0].float().cpu().numpy()
        val_np = val_lg[0].float().cpu().numpy()
        q_np = torch.sigmoid(q_lg[0].float()).cpu().numpy() if q_lg is not None else None
        h_out = h_new.float() if h_new is not None else None
        return pol_np, val_np, q_np, h_out

    def _replay_log_to_state(
        self,
        battle_id: str,
        log_lines: list[str],
        viewer: str,
        request: dict[str, Any] | None,
        *,
        force_switch: bool = False,
    ) -> tuple[ShowdownGen1State, torch.Tensor | None]:
        """Replay Showdown log chronologically, stepping `hist_gru` on all completed prior turns.

        Caches state & `h` right after the latest completed prior `|turn|` boundary so incremental
        live turns and mid-game full replays produce bit-for-bit identical `h` and logits.
        """
        all_turns = [i for i, ln in enumerate(log_lines) if ln.startswith("|turn|")]
        # On a normal turn decision, turns before the final |turn| are prior; on a mid-turn force-switch,
        # the current turn's normal decision has already happened, so all |turn| lines so far are prior.
        prior_turn_set = set(all_turns if force_switch else all_turns[:-1])
        last_prior_turn = max(prior_turn_set) if prior_turn_set else -1

        entry = self._cache.get(battle_id)
        if (
            entry is not None
            and entry["viewer"] == viewer
            and entry["n_lines"] <= len(log_lines)
            and ((last_prior_turn < 0 and entry["n_lines"] == 0) or (last_prior_turn >= 0 and entry["n_lines"] <= last_prior_turn + 1))
            and log_lines[: entry["n_lines"]] == entry["prefix"]
        ):
            state = copy.deepcopy(entry["state"])
            h = entry["h"].clone() if entry["h"] is not None else None
            start_i = entry["n_lines"]
        else:
            state = ShowdownGen1State(self.tables, viewer)
            h = torch.zeros((1, self.hist_d), dtype=torch.float32, device=self.device) if self.has_hist else None
            start_i = 0
            if request:
                self._seed_static_party(state, request)

        cached_checkpoint = False
        pending_faint_commit = False
        pending_own_faint = False
        foe = state.foe
        for idx in range(start_i, len(log_lines)):
            line = log_lines[idx]
            # If EITHER side fainted mid-turn, commit the faint turn BEFORE feeding ANY replacement |switch|
            # (fixes both opponent-faint v12 ring-buffer merge AND double-KO simultaneous switch ordering!).
            if pending_faint_commit and (line.startswith(f"|switch|{viewer}") or line.startswith(f"|switch|{foe}")):
                pending_faint_commit = False
                if state._seen_turn_1:
                    state._commit_turn(is_replacement=False)
                    state._reset_turn_accumulators()
                    if pending_own_faint:
                        state.decisions += 1
                        if self.has_hist and (
                            not force_switch or any(ln.startswith(f"|switch|{viewer}") for ln in log_lines[idx:])
                        ):
                            ids_fs, fl_fs, _, res_fs = state.encode(force_switch=True)
                            if len(res_fs) >= 2:
                                leg_fs = np.zeros(SLOTS, dtype=np.uint8)
                                for k in range(min(5, len(res_fs))):
                                    leg_fs[4 + k] = 1
                                _, _, _, h = self._run_model(ids_fs, fl_fs, leg_fs, h)
                pending_own_faint = False
            if line.startswith(f"|switch|{viewer}") and state._seen_turn_1 and (
                not state._turn_acted[viewer] and not state._turn_acted[foe] and state.active[viewer].species
                and state.sides_mons[viewer].get(state.active[viewer].species, _MonTrack("")).status == 7
            ):
                state._pending_replacement_side.add(viewer)
            elif line.startswith(f"|switch|{foe}") and state._seen_turn_1 and (
                not state._turn_acted[viewer] and not state._turn_acted[foe] and state.active[foe].species
                and state.sides_mons[foe].get(state.active[foe].species, _MonTrack("")).status == 7
            ):
                state._pending_replacement_side.add(foe)
            state.feed_line(line)
            if line.startswith(f"|faint|{viewer}"):
                pending_faint_commit = True
                pending_own_faint = True
            elif line.startswith(f"|faint|{foe}"):
                pending_faint_commit = True
            elif line.startswith("|turn|"):
                pending_faint_commit = False
                pending_own_faint = False
            if self.has_hist and idx in prior_turn_set:
                ids_t, fl_t, act_mvs, res = state.encode(force_switch=False)
                leg_t = np.zeros(SLOTS, dtype=np.uint8)
                av = state.active[viewer]
                am = state.sides_mons[viewer].get(av.species)
                # Match mechanics.zig:2707,3175-3217:
                # Truly forced (no switches): mustrecharge, lockedmove (Thrash/Petal Dance), rage, charging.
                # Limited (1 locked move + living switches): binding, bide -> NOT forced when reserves exist!
                locked_no_sw = bool(av.volatiles & {"mustrecharge", "lockedmove", "rage", "charging"})
                limited_with_sw = bool(av.volatiles & {"binding", "bide"})
                if not locked_no_sw:
                    if limited_with_sw:
                        leg_t[0] = 1
                    else:
                        n_mv_legal = 0
                        for k, mv in enumerate(act_mvs[:4]):
                            if mv == av.disable_move:
                                continue
                            if am is not None:
                                if mv in am.move_pp_exact:
                                    pp_rem = am.move_pp_exact[mv][0]
                                else:
                                    pp_rem = max(0, state.tables.max_pp(mv) - am.move_used.get(mv, 0))
                                if pp_rem <= 0:
                                    continue
                            leg_t[k] = 1
                            n_mv_legal += 1
                        if n_mv_legal == 0:
                            # Struggle is always available as move slot 0 (matches rnative.zig!)
                            leg_t[0] = 1
                    for k in range(min(5, len(res))):
                        leg_t[4 + k] = 1
                # Align hist_gru with evaluate.py:233 / CompleteGameBuffer: skip updating h on forced (<=1 option) turns
                if int(leg_t.sum()) >= 2:
                    _, _, _, h = self._run_model(ids_t, fl_t, leg_t, h)
            if idx == last_prior_turn:
                self._cache[battle_id] = {
                    "viewer": viewer,
                    "n_lines": idx + 1,
                    "prefix": list(log_lines[: idx + 1]),
                    "state": copy.deepcopy(state),
                    "h": h.clone() if h is not None else None,
                }
                cached_checkpoint = True

        if cached_checkpoint and len(self._cache) > 32:
            oldest = next(iter(self._cache))
            if oldest != battle_id:
                self._cache.pop(oldest, None)

        state.sync_own_request(request)
        return state, h

    def _seed_static_party(self, state: ShowdownGen1State, request: dict[str, Any]) -> None:
        side_d = request.get("side") or {}
        side = side_d.get("id") or state.viewer
        if side != state.viewer:
            return
        for p in side_d.get("pokemon") or []:
            sp, lvl = _species_from_details(p.get("details", ""))
            if not sp:
                continue
            _, nick = _split_ident(p.get("ident", ""))
            if nick:
                state.nick_to_sp[side][nick] = sp
            m = state._get_or_create_mon(side, sp, level=lvl)
            _, hp_max, _, _, is_exact = parse_hp_condition(p.get("condition", ""))
            st_d = p.get("stats") or {}
            if st_d:
                m_hp = float(hp_max) if (is_exact and hp_max > 0) else state.tables.generic_stats.get(sp, (300.0, 200.0, 200.0, 200.0, 200.0))[0]
                if is_exact and hp_max > 0:
                    m.max_hp_exact = hp_max
                    m.hp_exact = hp_max
                m.true_stats = (
                    m_hp,
                    float(st_d.get("atk", 0)),
                    float(st_d.get("def", 0)),
                    float(st_d.get("spe", 0)),
                    float(st_d.get("spa", st_d.get("spd", 0))),
                )
            req_mvs = [norm_id(mv) for mv in (p.get("moves") or []) if norm_id(mv)]
            if req_mvs and not m.moves:
                m.moves = req_mvs

    def predict(
        self,
        *,
        battle_id: str,
        log_lines: list[str],
        request: dict[str, Any] | None,
        side: str | None = None,
        live_battle: dict[str, Any] | None = None,
        temperature: float | None = None,
        min_prob: float | None = None,
    ) -> dict[str, Any]:
        """Run full adapter + 19.5M OakRby5Model inference and sample/select a Showdown move."""
        t0 = time.perf_counter()
        temp = self.temperature if temperature is None else float(temperature)
        p_floor = self.min_prob if min_prob is None else float(min_prob)
        if not request:
            return {"status": "no_request", "message": "No active battle request (spectating or battle ended)."}
        if request.get("wait"):
            return {"status": "wait", "message": "Waiting for opponent...", "rqid": request.get("rqid")}

        viewer = side or (request.get("side") or {}).get("id")
        if viewer not in ("p1", "p2"):
            return {"status": "error", "message": f"Could not determine player side (got {viewer!r})."}

        norm_log = normalize_log_lines(log_lines or [], viewer)
        force_sw = bool((request.get("forceSwitch") or [False])[0])
        state, h_in = self._replay_log_to_state(battle_id, norm_log, viewer, request, force_switch=force_sw)
        used_live = state.sync_live_battle(live_battle, log_empty=(len(norm_log) == 0))
        state.sync_own_request(request)
        # On a mid-turn forceSwitch, libpkrl has already committed the current turn's actions/faint into
        # last_rec and v12_hist before asking for the replacement switch (before |turn|N+1 arrives).
        if force_sw and state._seen_turn_1 and (
            state._turn_acted["p1"] or state._turn_acted["p2"] or state._turn_fainted["p1"] or state._turn_fainted["p2"]
        ):
            state._commit_turn()
            state.decisions += 1
        state_sum = state.summary(log_lines_n=len(norm_log), used_live_fallback=used_live)
        ids_np, floats_np, own_act_mvs, reserves = state.encode(force_switch=force_sw)
        legal_np, slot_to_opt, special_cmd = map_request_legal_slots(request, own_act_mvs, reserves)

        if special_cmd is not None:
            return {
                "status": "ok",
                "battle_id": battle_id,
                "rqid": request.get("rqid"),
                "turn": state.turn,
                "force_switch": force_sw,
                "argmax_slot": 0,
                "chosen_slot": 0,
                "command": special_cmd["command"],
                "label": special_cmd["label"],
                "showdown_type": special_cmd["type"],
                "showdown_index": special_cmd["index"],
                "sampling": {"temperature": temp, "min_prob": p_floor, "mode": "forced"},
                "win_prob": 0.5,
                "wld": [0.5, 0.5, 0.0],
                "policy": [{**special_cmd, "slot": 0, "prob": 1.0, "logit": 0.0, "q": None, "chosen": True}],
                "matchup": {
                    "own_active": state.active[viewer].species,
                    "opp_active": state.active[state.foe].species,
                },
                "state_summary": state_sum,
                "model": {"arch": self.arch, "params": self.n_params, "hist_gru_d": self.hist_d, "device": str(self.device)},
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }

        if int(legal_np.sum()) == 0:
            return {"status": "error", "message": "No legal actions found in Showdown request."}

        pol_np, val_np, q_np, _ = self._run_model(ids_np, floats_np, legal_np, h_in)

        # Masked softmax at sampling temperature (T=1.0 default; T<=0 uses raw T=1 probs for display + strict argmax)
        eff_temp = temp if temp > 0.0 else 1.0
        scaled_logits = pol_np / eff_temp
        masked = np.where(legal_np > 0, scaled_logits, -1e9)
        m_max = float(masked.max())
        ex = np.where(legal_np > 0, np.exp(np.clip(masked - m_max, -60.0, 0.0)), 0.0)
        probs = ex / max(float(ex.sum()), 1e-12)

        # Clamp/Wrap conditional move refinement: during libpkrl self-play training, `trap_me > 0`
        # meant Binding was guaranteed to skip our move, so the move head collapsed to uniform/slot-0
        # noise whenever `trap_me > 0`. On Showdown, once hit #2 has passed (non-Fight individual moves
        # offered), the trap may end on this turn — so keep the trapped stay-vs-switch mass, but
        # distribute move probability using the conditional `trap_me = 0` forward pass!
        is_fight_agg = any(slot_to_opt.get(s, {}).get("fight_aggregate") for s in range(4))
        move_legal_cnt = int(legal_np[:4].sum())
        if (not force_sw) and (not is_fight_agg) and move_legal_cnt >= 2 and float(floats_np[136 + 28]) > 0.0:
            fl_free = floats_np.copy()
            fl_free[136 + 28] = 0.0
            fl_free[463 + 51] = 0.0
            pol_free, _, q_free, _ = self._run_model(ids_np, fl_free, legal_np, h_in)
            m_leg = legal_np[:4] > 0
            mv_masked = np.where(m_leg, pol_free[:4] / eff_temp, -1e9)
            mv_ex = np.where(m_leg, np.exp(np.clip(mv_masked - float(mv_masked.max()), -60.0, 0.0)), 0.0)
            mv_cond = mv_ex / max(float(mv_ex.sum()), 1e-12)
            stay_mass = float(probs[:4].sum())
            probs[:4] = stay_mass * mv_cond
            pol_np[:4] = pol_free[:4]
            if q_np is not None and q_free is not None:
                q_np[:4] = q_free[:4]

        v_ex = np.exp(val_np - float(val_np.max()))
        v_pr = v_ex / max(float(v_ex.sum()), 1e-12)
        win_prob = float(v_pr[0] + 0.5 * v_pr[2])

        # Aggregate generic "Fight" move if Showdown offered a single Fight option
        policy_rows: list[dict[str, Any]] = []
        fight_added = False
        for slot in range(SLOTS):
            if legal_np[slot] == 0 or slot not in slot_to_opt:
                continue
            opt = slot_to_opt[slot]
            if opt.get("fight_aggregate"):
                if fight_added:
                    continue
                fight_added = True
                f_slots = [s for s in range(4) if legal_np[s] > 0 and slot_to_opt.get(s, {}).get("fight_aggregate")]
                f_prob = float(sum(probs[s] for s in f_slots))
                best_fs = max(f_slots, key=lambda s: float(masked[s]))
                policy_rows.append({
                    "slot": best_fs,
                    "type": opt["type"],
                    "index": opt["index"],
                    "command": opt["command"],
                    "label": opt["label"],
                    "name": opt["name"],
                    "id": opt["id"],
                    "prob": f_prob,
                    "logit": float(pol_np[best_fs]),
                    "q": float(q_np[best_fs]) if q_np is not None else None,
                })
            else:
                policy_rows.append({
                    "slot": slot,
                    "type": opt["type"],
                    "index": opt["index"],
                    "command": opt["command"],
                    "label": opt["label"],
                    "name": opt["name"],
                    "id": opt["id"],
                    "prob": float(probs[slot]),
                    "logit": float(pol_np[slot]),
                    "q": float(q_np[slot]) if q_np is not None else None,
                })

        policy_rows.sort(key=lambda r: (r["prob"], r["logit"]), reverse=True)
        argmax_row = policy_rows[0]

        # Mask out actions below `min_prob` (default 0.1), renormalize, and sample at `temperature` (default 1.0).
        # Seed deterministically per (server_salt, battle_id, rqid, turn, force_switch) so repeated HUD polls
        # on the exact same decision never flicker while distinct turns/battles draw independent samples.
        raw_p = np.array([max(0.0, float(r["prob"])) for r in policy_rows], dtype=np.float64)
        if temp <= 0.0:
            sample_p = np.zeros_like(raw_p)
            sample_p[0] = 1.0
            chosen_idx = 0
        else:
            keep = raw_p >= p_floor
            if not bool(keep.any()):
                keep[0] = True
            filtered = np.where(keep, raw_p, 0.0)
            sample_p = filtered / max(float(filtered.sum()), 1e-12)
            seed_key = f"{self._rng_salt}|{battle_id}|{request.get('rqid')}|{state.turn}|{int(force_sw)}"
            seed_int = int.from_bytes(hashlib.sha256(seed_key.encode("utf-8")).digest()[:8], "little")
            rng = np.random.default_rng(seed_int)
            chosen_idx = int(rng.choice(len(policy_rows), p=sample_p))

        for idx_r, row in enumerate(policy_rows):
            row["sample_prob"] = float(sample_p[idx_r])
            row["masked_out"] = bool(temp > 0.0 and sample_p[idx_r] <= 0.0)
            row["chosen"] = bool(idx_r == chosen_idx)

        chosen = policy_rows[chosen_idx]

        return {
            "status": "ok",
            "battle_id": battle_id,
            "rqid": request.get("rqid"),
            "turn": state.turn,
            "force_switch": force_sw,
            "argmax_slot": int(argmax_row["slot"]),
            "chosen_slot": int(chosen["slot"]),
            "command": chosen["command"],
            "label": chosen["label"],
            "showdown_type": chosen["type"],
            "showdown_index": int(chosen["index"]),
            "win_prob": win_prob,
            "wld": [float(v_pr[0]), float(v_pr[1]), float(v_pr[2])],
            "sampling": {
                "temperature": temp,
                "min_prob": p_floor,
                "chosen_prob": float(chosen["prob"]),
                "chosen_sample_prob": float(chosen["sample_prob"]),
            },
            "policy": policy_rows,
            "matchup": {
                "own_active": state.active[viewer].species,
                "opp_active": state.active[state.foe].species,
            },
            "state_summary": state_sum,
            "model": {
                "arch": self.arch,
                "params": self.n_params,
                "hist_gru_d": self.hist_d,
                "device": str(self.device),
                "ckpt": Path(self.ckpt_path).name,
            },
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
