"""Generate deterministic diverse Gen 1 team pools (Mutated OU + Broad Random Gen 1) from existing OU pools.

Zero external dependencies: extracts empirical legal Gen 1 species & movesets directly from the existing
OU team pools (`superpool`, `hl_05_26`, `strong_teams2`), validates against `tables/species_ids.json` and
`tables/move_ids.json` when present, and writes clean Showdown-format `.gen1ou_team` files readable
directly by `libpkrl`.

Usage:
    python selfplay/py/gen_diverse_gen1_teams.py \\
        --out-root /root/work/diverse_teams \\
        --sources selfplay/teams/superpool/gen1ou selfplay/data/teams/hl_05_26/gen1ou selfplay/teams/strong_teams2/gen1ou \\
        --n-mutated 4000 --n-random 4000 --seed 42
"""
from __future__ import annotations

import argparse
import collections
import json
import random
import re
from pathlib import Path

BANNED_UBERS = frozenset({"mewtwo", "mew"})
_ID_RE = re.compile(r"[^a-z0-9]+")


def _to_id(name: str) -> str:
    return _ID_RE.sub("", name.lower())


def _parse_species_header(line: str) -> str:
    s = line.split("@")[0].strip()
    # Handle gender suffix "(M)" / "(F)"
    if s.endswith(" (M)") or s.endswith(" (F)"):
        s = s[:-4].strip()
    # Handle nickname "Nick (Species)"
    if "(" in s and s.endswith(")"):
        s = s.rsplit("(", 1)[1][:-1].strip()
    return s


def parse_team_file(path: Path) -> list[tuple[str, list[str]]]:
    """Parse a Showdown paste file into [(species, [move1, ...]), ...]."""
    text = path.read_text(errors="replace").strip()
    if not text:
        return []
    mons: list[tuple[str, list[str]]] = []
    for block in text.split("\n\n"):
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        if not lines:
            continue
        sp = _parse_species_header(lines[0])
        moves: list[str] = []
        for ln in lines[1:]:
            if ln.startswith("- "):
                mv = ln[2:].strip()
                if mv and mv not in moves:
                    moves.append(mv)
        if sp and moves:
            mons.append((sp, moves[:4]))
    return mons


def format_team(mons: list[tuple[str, list[str]]]) -> str:
    blocks = []
    for sp, moves in mons:
        lines = [sp, "Ability: No Ability"] + [f"- {mv}" for mv in moves]
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks) + "\n"


def _load_valid_names(tables_dir: str | Path | None) -> tuple[set[str] | None, set[str] | None]:
    if not tables_dir:
        return None, None
    troot = Path(tables_dir)
    # Tables may live either directly under tables_dir or tables_dir/tables
    for cand in (troot, troot / "tables"):
        sp_p = cand / "species_ids.json"
        mv_p = cand / "move_ids.json"
        if sp_p.is_file() and mv_p.is_file():
            sp_d = json.loads(sp_p.read_text())
            mv_d = json.loads(mv_p.read_text())
            sp_set = {_to_id(k) for k in (sp_d.keys() if isinstance(sp_d, dict) else sp_d)}
            mv_set = {_to_id(k) for k in (mv_d.keys() if isinstance(mv_d, dict) else mv_d)}
            return sp_set, mv_set
    return None, None


def _weighted_sample_no_replace(
    rng: random.Random,
    items: list[str],
    weights: list[float],
    k: int,
) -> list[str]:
    if k >= len(items):
        out = list(items)
        rng.shuffle(out)
        return out
    pool_items = list(items)
    pool_w = list(weights)
    chosen: list[str] = []
    for _ in range(k):
        tot = sum(pool_w)
        if tot <= 0.0:
            idx = rng.randrange(len(pool_items))
        else:
            r = rng.random() * tot
            acc = 0.0
            idx = len(pool_items) - 1
            for j, w in enumerate(pool_w):
                acc += w
                if r <= acc:
                    idx = j
                    break
        chosen.append(pool_items.pop(idx))
        pool_w.pop(idx)
    return chosen


def generate_diverse_pools(
    source_dirs: list[str | Path] | tuple[str | Path, ...],
    mutated_dir: str | Path | None,
    random_dir: str | Path | None,
    *,
    n_mutated: int = 4000,
    n_random: int = 4000,
    seed: int = 42,
    tables_dir: str | Path | None = None,
    overwrite: bool = False,
) -> dict[str, int]:
    """Generate `mutated_dir` and/or `random_dir` from `source_dirs`. Skips existing non-empty dirs unless `overwrite`."""
    mut_p = Path(mutated_dir) if mutated_dir else None
    rnd_p = Path(random_dir) if random_dir else None

    need_mut = mut_p is not None and (overwrite or not mut_p.is_dir() or not any(mut_p.glob("*.gen1ou_team")))
    need_rnd = rnd_p is not None and (overwrite or not rnd_p.is_dir() or not any(rnd_p.glob("*.gen1ou_team")))
    if not need_mut and not need_rnd:
        return {
            "mutated": len(list(mut_p.glob("*.gen1ou_team"))) if mut_p and mut_p.is_dir() else 0,
            "random": len(list(rnd_p.glob("*.gen1ou_team"))) if rnd_p and rnd_p.is_dir() else 0,
            "skipped": 1,
        }

    valid_sp, valid_mv = _load_valid_names(tables_dir)

    source_teams: list[list[tuple[str, list[str]]]] = []
    sp_counts: collections.Counter[str] = collections.Counter()
    sp_moves: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
    sp_sets: dict[str, list[list[str]]] = collections.defaultdict(list)

    for sdir in source_dirs:
        p = Path(sdir)
        if not p.is_dir():
            continue
        for fp in sorted(p.iterdir()):
            if not fp.is_file() or fp.name.startswith("."):
                continue
            mons = parse_team_file(fp)
            if len(mons) != 6:
                continue
            clean_mons: list[tuple[str, list[str]]] = []
            seen_sp: set[str] = set()
            ok = True
            for sp, mvs in mons:
                sp_id = _to_id(sp)
                if sp_id in BANNED_UBERS or sp_id in seen_sp:
                    ok = False
                    break
                if valid_sp is not None and sp_id not in valid_sp:
                    ok = False
                    break
                if valid_mv is not None:
                    mvs = [m for m in mvs if _to_id(m) in valid_mv]
                if not mvs:
                    ok = False
                    break
                seen_sp.add(sp_id)
                clean_mons.append((sp, mvs[:4]))
            if not ok or len(clean_mons) != 6:
                continue
            source_teams.append(clean_mons)
            for sp, mvs in clean_mons:
                sp_counts[sp] += 1
                sp_sets[sp].append(mvs)
                for m in mvs:
                    sp_moves[sp][m] += 1

    if not source_teams:
        raise RuntimeError(f"No valid 6-Pokemon teams found in source_dirs={list(source_dirs)}")

    # Viable mutation roster: top 35 observed species (covers all OU + UU + BL Gen 1 staples)
    mut_species = [sp for sp, _ in sp_counts.most_common(35) if len(sp_moves[sp]) >= 3]
    mut_weights = [float(sp_counts[sp]) ** 0.45 for sp in mut_species]

    # Broad random roster: all observed species with >= 4 legal moves (or >= 3 if pool is small)
    rnd_species = [sp for sp, _ in sp_counts.most_common() if len(sp_moves[sp]) >= 4]
    if len(rnd_species) < 12:
        rnd_species = [sp for sp, _ in sp_counts.most_common() if len(sp_moves[sp]) >= 1]
    rnd_weights = [float(sp_counts[sp]) ** 0.15 for sp in rnd_species]

    # Precompute per-species move lists & smoothed weights
    sp_mv_items: dict[str, tuple[list[str], list[float]]] = {}
    for sp, cnts in sp_moves.items():
        items = list(cnts.keys())
        ws = [float(cnts[m]) ** 0.35 for m in items]
        sp_mv_items[sp] = (items, ws)

    def _sample_mon_moves(rng: random.Random, sp: str, *, prefer_real_set: float = 0.5) -> list[str]:
        if sp_sets[sp] and rng.random() < prefer_real_set:
            return list(rng.choice(sp_sets[sp]))
        items, ws = sp_mv_items[sp]
        return _weighted_sample_no_replace(rng, items, ws, min(4, len(items)))

    rng = random.Random(seed)
    n_mut_written = 0
    n_rnd_written = 0

    if need_mut and mut_p is not None:
        mut_p.mkdir(parents=True, exist_ok=True)
        if overwrite:
            for old in mut_p.glob("*.gen1ou_team"):
                old.unlink()
        for idx in range(n_mutated):
            base = [(sp, list(mvs)) for sp, mvs in rng.choice(source_teams)]
            # 1) Swap 1 or 2 Pokemon with viable OU/UU/BL Gen 1 species (no duplicates)
            n_swaps = 1 if rng.random() < 0.5 else 2
            swap_slots = rng.sample(range(6), n_swaps)
            cur_sp = {sp for sp, _ in base}
            for slot in swap_slots:
                old_sp = base[slot][0]
                cand_sp = [s for s in mut_species if s not in cur_sp or s == old_sp]
                cand_w = [w for s, w in zip(mut_species, mut_weights) if s not in cur_sp or s == old_sp]
                new_sp = _weighted_sample_no_replace(rng, cand_sp, cand_w, 1)[0]
                cur_sp.discard(old_sp)
                cur_sp.add(new_sp)
                base[slot] = (new_sp, _sample_mon_moves(rng, new_sp, prefer_real_set=0.65))

            # 2) Mutate 1-2 moves on 1-2 Pokemon from empirical legal movepools
            n_mv_mons = 1 if rng.random() < 0.5 else 2
            for slot in rng.sample(range(6), n_mv_mons):
                sp, mvs = base[slot]
                items, ws = sp_mv_items[sp]
                alts = [(m, w) for m, w in zip(items, ws) if m not in mvs]
                if not alts:
                    continue
                n_chg = min(len(alts), len(mvs), 1 if rng.random() < 0.7 else 2)
                alt_m = [x[0] for x in alts]
                alt_w = [x[1] for x in alts]
                picks = _weighted_sample_no_replace(rng, alt_m, alt_w, n_chg)
                for m_idx, new_mv in zip(rng.sample(range(len(mvs)), n_chg), picks):
                    mvs[m_idx] = new_mv

            # 3) Always shuffle bench slots 1..5; 50% also shuffle lead to break slot-order leakage
            if rng.random() < 0.5:
                rng.shuffle(base)
            else:
                bench = base[1:]
                rng.shuffle(bench)
                base = [base[0]] + bench

            (mut_p / f"mut_{idx:05d}.gen1ou_team").write_text(format_team(base))
            n_mut_written += 1

    if need_rnd and rnd_p is not None:
        rnd_p.mkdir(parents=True, exist_ok=True)
        if overwrite:
            for old in rnd_p.glob("*.gen1ou_team"):
                old.unlink()
        for idx in range(n_random):
            picked_sp = _weighted_sample_no_replace(rng, rnd_species, rnd_weights, 6)
            team = [(sp, _sample_mon_moves(rng, sp, prefer_real_set=0.35)) for sp in picked_sp]
            rng.shuffle(team)
            (rnd_p / f"rnd_{idx:05d}.gen1ou_team").write_text(format_team(team))
            n_rnd_written += 1

    return {
        "source_teams": len(source_teams),
        "mut_species": len(mut_species),
        "rnd_species": len(rnd_species),
        "mutated": n_mut_written,
        "random": n_rnd_written,
        "skipped": 0,
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-root", default="/root/work/diverse_teams", help="Root dir for mutated_ou/ and broad_random/")
    ap.add_argument(
        "--sources", nargs="+",
        default=[
            "selfplay/teams/superpool/gen1ou",
            "selfplay/data/teams/hl_05_26/gen1ou",
            "selfplay/teams/strong_teams2/gen1ou",
        ],
    )
    ap.add_argument("--tables", default="selfplay/data/tables")
    ap.add_argument("--n-mutated", type=int, default=4000)
    ap.add_argument("--n-random", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)

    root = Path(args.out_root)
    stats = generate_diverse_pools(
        args.sources,
        root / "mutated_ou" if args.n_mutated > 0 else None,
        root / "broad_random" if args.n_random > 0 else None,
        n_mutated=args.n_mutated,
        n_random=args.n_random,
        seed=args.seed,
        tables_dir=args.tables,
        overwrite=args.overwrite,
    )
    print(f"gen_diverse_gen1_teams -> {root}: {stats}")


if __name__ == "__main__":
    main()
