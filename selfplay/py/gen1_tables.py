"""Static Gen 1 RBY OU feature & conditional Bayesian set-guess prior tables for LoxiasModel (v11).

Precomputes and loads compact, zero-ABI lookup tensors from `pkmn/engine` Gen 1 data and
our RBY OU team pools (`superpool`, `hl_05_26`, `strong_teams2`):
  - `sp_stats`    [152, 6]        : L100 max-DV/StatExp [hp, atk, def, spc, spe]/512 + crit_rate
  - `sp_types`    [152, 2]        : int64 Gen 1 type1, type2 indices in 0..14 (0=Normal..14=Dragon)
  - `type_chart`  [15, 15]        : float32 exact Gen 1 effectiveness chart (0.0, 0.5, 1.0, 2.0)
  - `mv_meta`     [168, 12]       : [bp/200, acc, recovery, explosion, hbeam, sleep, para, freeze, trap, high_crit, prio, setup]
  - `mv_extra`    [168, 5]        : [move_type_idx, is_physical, para_proc, freeze_proc, burn_proc]
  - `sp_roles`    [152, 8]        : marginal P(species carries [explosion, sleep, para, recovery, freeze, trap, counter, setup])
  - `pair_threat` [152, 152, 2]   : marginal E_set[max incoming dmg] & E_set[crit-weighted threat]
  - `sp_cooccur`  [152, 6]        : P(team with species s also has [tauros, chansey, snorlax, sleeper, exploder, twave_user])
  - `sp_set_mvs`  [152, 16, 4]    : int64 move IDs of top-16 canonical RBY OU sets per species (for exact Bayesian conditioning)
  - `sp_set_w`    [152, 16]       : float32 normalized prior weights of those top-16 sets
  - `sp_set_roles`[152, 16, 8]    : float32 exact 8-role binary vector per canonical set
  - `sp_set_dmg`  [152, 16, 152]  : float16 max accuracy-weighted incoming damage of set k of opp_sp against own_sp

Running this file directly regenerates `selfplay/data/tables/gen1_priors.npz` (~200 KB).
At runtime, `LoxiasModel` loads the `.npz` once at init and stores the tensors as persistent
buffers so saved checkpoints are 100% self-contained.
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

SELFPLAY_DIR = Path(__file__).resolve().parent.parent
DEFAULT_NPZ = SELFPLAY_DIR / "data" / "tables" / "gen1_priors.npz"

GEN1_TYPES = [
    "Normal", "Fighting", "Flying", "Poison", "Ground", "Rock", "Bug", "Ghost",
    "Fire", "Water", "Grass", "Electric", "Psychic", "Ice", "Dragon",
]
TYPE_TO_IDX = {t: i for i, t in enumerate(GEN1_TYPES)}
PHYSICAL_TYPES = {"Normal", "Fighting", "Flying", "Poison", "Ground", "Rock", "Bug", "Ghost"}

RECOVERY_MOVES = {"recover", "softboiled", "rest"}
EXPLOSION_MOVES = {"explosion", "selfdestruct"}
HYPER_BEAM_MOVES = {"hyperbeam"}
SLEEP_MOVES = {"sleeppowder", "lovelykiss", "spore", "hypnosis", "sing"}
PARA_MOVES = {"thunderwave", "stunspore", "glare", "bodyslam", "thunderbolt", "thunder", "lick"}
FREEZE_MOVES = {"blizzard", "icebeam"}
TRAP_MOVES = {"wrap", "clamp", "firespin", "bind"}
HIGH_CRIT_MOVES = {"slash", "razorleaf", "crabhammer", "karatechop"}
SETUP_SCREEN_MOVES = {
    "amnesia", "swordsdance", "agility", "reflect", "lightscreen",
    "substitute", "growth", "barrier", "acidarmor", "meditate", "doubleteam", "minimize",
}
COUNTER_MOVES = {"counter"}
TWAVE_MOVES = {"thunderwave", "stunspore", "glare"}

K_SETS = 16


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def _parse_zig_type_chart(types_zig: Path) -> tuple[dict[tuple[str, str], float], np.ndarray]:
    txt = types_zig.read_text()
    eff_map = {"S": 2.0, "N": 1.0, "R": 0.5, "I": 0.0}
    chart: dict[tuple[str, str], float] = {}
    mat = np.ones((15, 15), dtype=np.float32)
    rows = re.findall(r"\[\_\]Effectiveness\{\s*([SNRI,\s]+)\s*\},\s*//\s*(\w+)", txt)
    assert len(rows) == 15, f"expected 15 type rows in {types_zig}, got {len(rows)}"
    for r_i, (row_str, atk_t) in enumerate(rows):
        vals = [v.strip() for v in row_str.split(",") if v.strip()]
        assert len(vals) == 15
        for c_i, (def_t, code) in enumerate(zip(GEN1_TYPES, vals)):
            v = eff_map[code]
            chart[(atk_t, def_t)] = v
            mat[r_i, c_i] = v
    return chart, mat


def _parse_zig_species(species_zig: Path) -> dict[str, dict]:
    txt = species_zig.read_text()
    m = re.search(r"const DATA = \[\_\]Data\{(.*?)\n    \};", txt, re.S)
    assert m is not None, f"could not locate Species.DATA in {species_zig}"
    body = m.group(1)
    pat = re.compile(
        r"//\s*(\w+)\s*\n\s*\.\{\s*"
        r"\.stats\s*=\s*\.\{\s*\.hp\s*=\s*(\d+),\s*\.atk\s*=\s*(\d+),\s*\.def\s*=\s*(\d+),\s*\.spe\s*=\s*(\d+),\s*\.spc\s*=\s*(\d+)\s*\},\s*"
        r"\.types\s*=\s*\.\{\s*\.type1\s*=\s*\.(\w+),\s*\.type2\s*=\s*\.(\w+)\s*\},\s*"
        r"\},",
        re.S,
    )
    out = {}
    for mm in pat.finditer(body):
        key = _norm(mm.group(1))
        out[key] = {
            "hp": int(mm.group(2)),
            "atk": int(mm.group(3)),
            "def": int(mm.group(4)),
            "spe": int(mm.group(5)),
            "spc": int(mm.group(6)),
            "type1": mm.group(7),
            "type2": mm.group(8),
        }
    assert len(out) == 151, f"expected 151 Gen 1 species, got {len(out)}"
    return out


def _parse_zig_moves(moves_zig: Path) -> dict[str, dict]:
    txt = moves_zig.read_text()
    m = re.search(r"const DATA = \[\_\]Data\{(.*?)\n    \};", txt, re.S)
    assert m is not None, f"could not locate Move.DATA in {moves_zig}"
    body = m.group(1)
    pat = re.compile(
        r"//\s*(\w+)\s*\n\s*\.\{\s*"
        r"\.effect\s*=\s*\.(\w+),\s*"
        r"\.bp\s*=\s*(\d+),\s*"
        r"\.type\s*=\s*\.(\w+),\s*"
        r"\.accuracy\s*=\s*percent\((\d+)\),\s*"
        r"\.target\s*=\s*\.(\w+),\s*"
        r"\},",
        re.S,
    )
    out = {}
    for mm in pat.finditer(body):
        key = _norm(mm.group(1))
        acc_pct = int(mm.group(5))
        eff = mm.group(2)
        target = mm.group(6)
        if eff == "Swift" or target in ("Self", "All", "AllySide"):
            acc = 1.0
        else:
            acc = int(acc_pct * 255 // 100) / 256.0
        out[key] = {
            "effect": eff,
            "bp": int(mm.group(3)),
            "type": mm.group(4),
            "acc": acc,
            "target": target,
        }
    assert len(out) >= 165, f"expected >=165 Gen 1 moves, got {len(out)}"
    return out


def _parse_zig_move_pp(moves_zig: Path) -> dict[str, int]:
    txt = moves_zig.read_text()
    m = re.search(r"const PP = \[\_\]u8\{(.*?)\n    \};", txt, re.S)
    assert m is not None, f"could not locate Move.PP in {moves_zig}"
    out: dict[str, int] = {}
    for mm in re.finditer(r"(\d+),\s*//\s*(\w+)", m.group(1)):
        out[_norm(mm.group(2))] = int(mm.group(1))
    assert len(out) >= 165, f"expected >=165 Gen 1 move PPs, got {len(out)}"
    return out


def _gen1_l100_stats(sp: dict) -> tuple[int, int, int, int, int]:
    return (
        2 * sp["hp"] + 203,
        2 * sp["atk"] + 98,
        2 * sp["def"] + 98,
        2 * sp["spc"] + 98,
        2 * sp["spe"] + 98,
    )


def _gen1_damage_frac(
    atk_sp: dict, def_sp: dict, mv_name: str, mv_info: dict, chart: dict[tuple[str, str], float], crit: bool = False
) -> float:
    mtype = mv_info["type"]
    d_types = [def_sp["type1"]] if def_sp["type1"] == def_sp["type2"] else [def_sp["type1"], def_sp["type2"]]
    a_types = {atk_sp["type1"], atk_sp["type2"]}
    _, a_atk, _, a_spc, a_spe = _gen1_l100_stats(atk_sp)
    d_hp, _, d_def, d_spc, d_spe = _gen1_l100_stats(def_sp)

    ignores = mv_name in ("seismictoss", "nightshade", "sonicboom", "superfang")
    eff = 1.0
    for dt in d_types:
        eff *= chart[(mtype, dt)]
    if not ignores and eff == 0.0:
        return 0.0

    if mv_name in ("seismictoss", "nightshade"):
        return min(1.5, 100.0 / d_hp)
    if mv_name == "sonicboom":
        return min(1.5, 20.0 / d_hp)
    if mv_name == "dragonrage":
        return min(1.5, 40.0 / d_hp)
    if mv_name == "superfang":
        return 0.5
    if mv_name in ("fissure", "guillotine", "horndrill"):
        return 1.0 if a_spe >= d_spe else 0.0
    if mv_name in ("counter", "bide", "dreameater"):
        return 0.0

    bp = mv_info["bp"]
    if bp <= 0:
        return 0.0

    physical = mtype in PHYSICAL_TYPES
    atk = a_atk if physical else a_spc
    dfn = d_def if physical else d_spc
    if atk >= 256 or dfn >= 256:
        atk = max(1, (atk // 4) % 256)
        dfn = max(1, (dfn // 4) % 256)
    if physical and mv_name in ("explosion", "selfdestruct"):
        dfn = max(1, dfn // 2)

    lvl_mult = 82 if crit else 42
    dmg = (lvl_mult * bp * atk) // max(1, dfn)
    dmg = min(997, dmg // 50) + 2
    if mtype in a_types:
        dmg += dmg // 2
    for dt in d_types:
        e = chart[(mtype, dt)]
        if e > 1.0:
            dmg = (dmg * 20) // 10
        elif 0.0 < e < 1.0:
            dmg = (dmg * 5) // 10
    if mv_info["effect"] == "DoubleHit":
        dmg *= 2
    elif mv_info["effect"] == "MultiHit":
        dmg *= 3
    avg_dmg = dmg * (236.0 / 255.0)
    return float(min(1.5, avg_dmg / max(1, d_hp)))


def _parse_team_file(path: Path) -> list[tuple[str, list[str]]]:
    mons: list[tuple[str, list[str]]] = []
    cur_sp: str | None = None
    cur_mvs: list[str] = []
    for raw in path.read_text(errors="ignore").splitlines():
        line = raw.strip()
        if not line:
            if cur_sp is not None:
                mons.append((cur_sp, cur_mvs))
                cur_sp, cur_mvs = None, []
            continue
        if line.startswith("- "):
            cur_mvs.append(_norm(line[2:].strip()))
        elif line.startswith(("Ability:", "EVs:", "IVs:", "Level:", "Shiny:")) or "Nature" in line:
            continue
        elif cur_sp is None:
            head = line.split("@")[0].strip()
            m = re.search(r"\(([^()]+)\)\s*$", head)
            if m and m.group(1).strip() not in ("M", "F"):
                head = m.group(1).strip()
            cur_sp = _norm(head)
    if cur_sp is not None:
        mons.append((cur_sp, cur_mvs))
    return mons


def _role_vec(ms: set[str]) -> np.ndarray:
    return np.array([
        float(bool(ms & EXPLOSION_MOVES)),
        float(bool(ms & SLEEP_MOVES)),
        float(bool(ms & PARA_MOVES)),
        float(bool(ms & RECOVERY_MOVES)),
        float(bool(ms & FREEZE_MOVES)),
        float(bool(ms & TRAP_MOVES)),
        float(bool(ms & COUNTER_MOVES)),
        float(bool(ms & SETUP_SCREEN_MOVES)),
    ], dtype=np.float32)


def build_gen1_tables(root: Path = SELFPLAY_DIR, save_path: Path | None = DEFAULT_NPZ) -> dict[str, np.ndarray]:
    tdir = root / "data" / "tables" / "tables"
    eng_dir = root / "zig" / "engine" / "src" / "lib" / "gen1" / "data"
    sp_ids: dict[str, int] = json.loads((tdir / "species_ids.json").read_text())
    mv_ids: dict[str, int] = json.loads((tdir / "move_ids.json").read_text())
    mv_norm_to_id = {_norm(k): v for k, v in mv_ids.items()}
    n_sp, n_mv = 152, 168

    chart, type_chart = _parse_zig_type_chart(eng_dir / "types.zig")
    zig_sp = _parse_zig_species(eng_dir / "species.zig")
    zig_mv = _parse_zig_moves(eng_dir / "moves.zig")
    zig_pp = _parse_zig_move_pp(eng_dir / "moves.zig")

    # 1) Species static stats [152, 6] and Gen 1 types [152, 2]
    sp_stats = np.zeros((n_sp, 6), dtype=np.float32)
    sp_types = np.zeros((n_sp, 2), dtype=np.int64)
    sp_info_by_id: dict[int, dict] = {}
    for name, sid in sp_ids.items():
        key = _norm(name)
        info = zig_sp.get(key)
        if info is None:
            continue
        sp_info_by_id[sid] = info
        hp, atk, dfn, spc, spe = _gen1_l100_stats(info)
        crit = min(255, info["spe"] // 2) / 256.0
        sp_stats[sid] = [hp / 512.0, atk / 512.0, dfn / 512.0, spc / 512.0, spe / 512.0, crit]
        sp_types[sid] = [TYPE_TO_IDX[info["type1"]], TYPE_TO_IDX[info["type2"]]]

    # 2) Move static metadata [168, 12] + type/proc extras [168, 5] + max PP & Counterable [168]
    mv_meta = np.zeros((n_mv, 12), dtype=np.float32)
    mv_extra = np.zeros((n_mv, 5), dtype=np.float32)
    mv_maxpp = np.zeros((n_mv,), dtype=np.float32)
    mv_counterable = np.zeros((n_mv,), dtype=np.float32)
    mv_info_by_name: dict[str, dict] = {}
    for name, mid in mv_ids.items():
        key = _norm(name)
        info = zig_mv.get(key)
        if info is None:
            continue
        mv_info_by_name[key] = info
        base_pp = zig_pp.get(key, 0)
        mv_maxpp[mid] = float(min((base_pp // 5) * 8, 61)) if base_pp > 0 else 0.0
        # Gen 1 Counter triggers on Normal or Fighting damaging moves (including fixed-dmg Seismic Toss / SonicBoom / Super Fang, never Counter itself)
        is_ctr = (info["type"] in ("Normal", "Fighting")) and (key != "counter") and (
            info["bp"] > 0 or key in ("seismictoss", "sonicboom", "superfang", "bide")
        )
        mv_counterable[mid] = 1.0 if is_ctr else 0.0
        prio = 1.0 if key == "quickattack" else (-1.0 if key == "counter" else 0.0)
        mv_meta[mid] = [
            min(1.5, info["bp"] / 200.0),
            info["acc"],
            1.0 if key in RECOVERY_MOVES else 0.0,
            1.0 if key in EXPLOSION_MOVES else 0.0,
            1.0 if key in HYPER_BEAM_MOVES else 0.0,
            1.0 if key in SLEEP_MOVES else 0.0,
            1.0 if key in PARA_MOVES else 0.0,
            1.0 if key in FREEZE_MOVES else 0.0,
            1.0 if key in TRAP_MOVES else 0.0,
            1.0 if key in HIGH_CRIT_MOVES else 0.0,
            prio,
            1.0 if key in SETUP_SCREEN_MOVES else 0.0,
        ]
        eff = info["effect"]
        para_p = 1.0 if eff == "Paralyze" else (0.30 if eff == "ParalyzeChance2" else (0.10 if eff == "ParalyzeChance1" else 0.0))
        frz_p = 0.10 if eff == "FreezeChance" else 0.0
        brn_p = 0.30 if eff == "BurnChance2" else (0.10 if eff == "BurnChance1" else 0.0)
        mv_extra[mid] = [
            float(TYPE_TO_IDX[info["type"]]),
            1.0 if info["type"] in PHYSICAL_TYPES else 0.0,
            para_p,
            frz_p,
            brn_p,
        ]

    # 3) Team-pool empirical set-guess priors (weighted equally across the 3 pools)
    pool_dirs = [
        root / "teams" / "superpool" / "gen1ou",
        root / "data" / "teams" / "hl_05_26" / "gen1ou",
        root / "teams" / "strong_teams2" / "gen1ou",
    ]
    sp_weight = np.zeros(n_sp, dtype=np.float64)
    sp_role_acc = np.zeros((n_sp, 8), dtype=np.float64)
    sp_co_acc = np.zeros((n_sp, 6), dtype=np.float64)
    sp_sets: dict[int, Counter[tuple[str, ...]]] = defaultdict(Counter)

    sp_norm_to_id = {_norm(k): v for k, v in sp_ids.items()}
    tauros_id = sp_norm_to_id["tauros"]
    chansey_id = sp_norm_to_id["chansey"]
    snorlax_id = sp_norm_to_id["snorlax"]

    for pdir in pool_dirs:
        if not pdir.exists():
            continue
        files = sorted(pdir.glob("*.gen1ou_team"))
        if not files:
            files = sorted(f for f in pdir.iterdir() if f.is_file())
        if not files:
            continue
        w_team = 1.0 / len(files)
        for fp in files:
            mons = _parse_team_file(fp)
            if not mons:
                continue
            parsed = []
            for sp_n, mvs in mons:
                sid = sp_norm_to_id.get(sp_n)
                if sid is None:
                    continue
                mset = tuple(sorted(set(m for m in mvs if m in mv_info_by_name)))
                parsed.append((sid, mset))
            if not parsed:
                continue
            for idx, (sid, mset) in enumerate(parsed):
                sp_weight[sid] += w_team
                sp_role_acc[sid] += w_team * _role_vec(set(mset))
                if mset:
                    sp_sets[sid][mset] += w_team

                others = [parsed[j] for j in range(len(parsed)) if j != idx]
                o_sids = {osid for osid, _ in others}
                o_mvs = set().union(*(set(om) for _, om in others)) if others else set()
                sp_co_acc[sid, 0] += w_team * float(tauros_id in o_sids)
                sp_co_acc[sid, 1] += w_team * float(chansey_id in o_sids)
                sp_co_acc[sid, 2] += w_team * float(snorlax_id in o_sids)
                sp_co_acc[sid, 3] += w_team * float(bool(o_mvs & SLEEP_MOVES))
                sp_co_acc[sid, 4] += w_team * float(bool(o_mvs & EXPLOSION_MOVES))
                sp_co_acc[sid, 5] += w_team * float(bool(o_mvs & TWAVE_MOVES))

    sp_roles = np.zeros((n_sp, 8), dtype=np.float32)
    sp_cooccur = np.zeros((n_sp, 6), dtype=np.float32)
    for sid in range(1, n_sp):
        if sp_weight[sid] > 0:
            sp_roles[sid] = (sp_role_acc[sid] / sp_weight[sid]).astype(np.float32)
            sp_cooccur[sid] = (sp_co_acc[sid] / sp_weight[sid]).astype(np.float32)

    # 4) Pairwise expected threat [152, 152, 2] + Top-K canonical Bayesian set tables [152, K_SETS, ...]
    pair_threat = np.zeros((n_sp, n_sp, 2), dtype=np.float32)
    sp_set_mvs = np.zeros((n_sp, K_SETS, 4), dtype=np.int64)
    sp_set_w = np.zeros((n_sp, K_SETS), dtype=np.float32)
    sp_set_roles = np.zeros((n_sp, K_SETS, 8), dtype=np.float32)
    sp_set_dmg = np.zeros((n_sp, K_SETS, n_sp), dtype=np.float32)

    for opp_sid, sets_counter in sp_sets.items():
        atk_sp = sp_info_by_id.get(opp_sid)
        if atk_sp is None:
            continue
        top_sets = sets_counter.most_common(64)
        tot_w = sum(w for _, w in top_sets)
        if tot_w <= 0:
            continue

        top_k = top_sets[:K_SETS]
        tot_k = sum(w for _, w in top_k)
        for k_i, (mset, w) in enumerate(top_k):
            sp_set_w[opp_sid, k_i] = float(w / tot_k)
            sp_set_roles[opp_sid, k_i] = _role_vec(set(mset))
            mids = [mv_norm_to_id[m] for m in mset if m in mv_norm_to_id][:4]
            for j, mid in enumerate(mids):
                sp_set_mvs[opp_sid, k_i, j] = mid

        uniq_mvs = sorted({m for mset, _ in top_sets for m in mset})
        base_crit = min(255, atk_sp["spe"] // 2) / 256.0
        for own_sid, def_sp in sp_info_by_id.items():
            mv_reg = {}
            mv_crt = {}
            for m in uniq_mvs:
                info = mv_info_by_name[m]
                d_r = _gen1_damage_frac(atk_sp, def_sp, m, info, chart, crit=False)
                d_c = _gen1_damage_frac(atk_sp, def_sp, m, info, chart, crit=True)
                c_p = min(255.0 / 256.0, base_crit * (8.0 if m in HIGH_CRIT_MOVES else 1.0))
                mv_reg[m] = d_r * info["acc"]
                mv_crt[m] = ((1.0 - c_p) * d_r + c_p * d_c) * info["acc"]
            exp_reg = 0.0
            exp_crt = 0.0
            for mset, w in top_sets:
                exp_reg += w * max((mv_reg[m] for m in mset), default=0.0)
                exp_crt += w * max((mv_crt[m] for m in mset), default=0.0)
            pair_threat[opp_sid, own_sid, 0] = exp_reg / tot_w
            pair_threat[opp_sid, own_sid, 1] = exp_crt / tot_w
            for k_i, (mset, _) in enumerate(top_k):
                sp_set_dmg[opp_sid, k_i, own_sid] = max((mv_reg[m] for m in mset), default=0.0)

    tables = {
        "sp_stats": sp_stats.astype(np.float32),
        "sp_types": sp_types.astype(np.int64),
        "type_chart": type_chart.astype(np.float32),
        "mv_meta": mv_meta.astype(np.float32),
        "mv_extra": mv_extra.astype(np.float32),
        "mv_maxpp": mv_maxpp.astype(np.float32),
        "mv_counterable": mv_counterable.astype(np.float32),
        "sp_roles": sp_roles.astype(np.float32),
        "pair_threat": pair_threat.astype(np.float16),
        "sp_cooccur": sp_cooccur.astype(np.float32),
        "sp_set_mvs": sp_set_mvs.astype(np.int64),
        "sp_set_w": sp_set_w.astype(np.float32),
        "sp_set_roles": sp_set_roles.astype(np.float32),
        "sp_set_dmg": sp_set_dmg.astype(np.float16),
    }
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(save_path, **tables)
    return tables


_CACHE: dict[str, torch.Tensor] | None = None
_KEYS = (
    "sp_stats", "sp_types", "type_chart", "mv_meta", "mv_extra",
    "mv_maxpp", "mv_counterable",
    "sp_roles", "pair_threat", "sp_cooccur",
    "sp_set_mvs", "sp_set_w", "sp_set_roles", "sp_set_dmg",
)
_INT_KEYS = {"sp_types", "sp_set_mvs"}


def load_gen1_tables(npz_path: Path = DEFAULT_NPZ) -> dict[str, torch.Tensor]:
    global _CACHE
    if _CACHE is not None and npz_path == DEFAULT_NPZ:
        return _CACHE
    need_rebuild = not npz_path.exists()
    raw = None
    if not need_rebuild:
        with np.load(npz_path) as data:
            if all(k in data for k in _KEYS):
                raw = {k: data[k] for k in _KEYS}
            else:
                need_rebuild = True
    if need_rebuild or raw is None:
        raw = build_gen1_tables(save_path=npz_path)
    out = {
        k: torch.from_numpy(v.astype(np.int64) if k in _INT_KEYS else v.astype(np.float32))
        for k, v in raw.items()
    }
    if npz_path == DEFAULT_NPZ:
        _CACHE = out
    return out


if __name__ == "__main__":
    tbl = build_gen1_tables(save_path=DEFAULT_NPZ)
    tdir = SELFPLAY_DIR / "data" / "tables" / "tables"
    sp_ids = json.loads((tdir / "species_ids.json").read_text())
    mv_ids = json.loads((tdir / "move_ids.json").read_text())
    print(f"wrote {DEFAULT_NPZ} ({DEFAULT_NPZ.stat().st_size / 1024:.1f} KB)")
    lax = sp_ids["snorlax"]
    amn = mv_ids["amnesia"]
    mvs_k = tbl["sp_set_mvs"][lax]
    w_k = tbl["sp_set_w"][lax]
    r_k = tbl["sp_set_roles"][lax]
    compat_amn = (mvs_k == amn).any(axis=-1)
    post_amn = (w_k * compat_amn) / max(float((w_k * compat_amn).sum()), 1e-8)
    print(f"  Snorlax marginal P(boom)={tbl['sp_roles'][lax, 0]:.3f} P(rec)={tbl['sp_roles'][lax, 3]:.3f} P(frz)={tbl['sp_roles'][lax, 4]:.3f}")
    print(f"  Snorlax | Amnesia -> P(boom)={(post_amn @ r_k[:, 0]):.3f} P(rec)={(post_amn @ r_k[:, 3]):.3f} P(frz)={(post_amn @ r_k[:, 4]):.3f}")
    cha = sp_ids["chansey"]
    sng = mv_ids["sing"]
    compat_sng = (tbl["sp_set_mvs"][cha] == sng).any(axis=-1)
    post_sng = (tbl["sp_set_w"][cha] * compat_sng) / max(float((tbl["sp_set_w"][cha] * compat_sng).sum()), 1e-8)
    print(f"  Chansey marginal P(slp)={tbl['sp_roles'][cha, 1]:.3f} P(frz)={tbl['sp_roles'][cha, 4]:.3f} P(ctr)={tbl['sp_roles'][cha, 6]:.3f}")
    print(f"  Chansey | Sing    -> P(slp)={(post_sng @ tbl['sp_set_roles'][cha, :, 1]):.3f} P(frz)={(post_sng @ tbl['sp_set_roles'][cha, :, 4]):.3f} P(ctr)={(post_sng @ tbl['sp_set_roles'][cha, :, 6]):.3f}")
