"""Idempotent downloader & parser for Scheibo's Showdown Gen 1 OU ladder teams (strong_teams2).

Downloads `gen1ou.tsv` (205,277 raw teams, Elo 1000-1741) from Scheibo's gist, filters to competitive
6-Pokemon Gen 1 OU teams with Elo >= --min-elo (default 1400 -> 8,294 teams), preserves lead order,
and writes standard Showdown/Metamon `.gen1ou_team` files into `selfplay/teams/strong_teams2/gen1ou/`
plus `index.jsonl` and `README.md`.

Idempotent: if `gen1ou/` already contains >= --expect-min files (default 8000) and --force is not set,
exits immediately in <0.05s.

Usage:
    python selfplay/py/fetch_strong_teams2.py [--out selfplay/teams/strong_teams2] [--min-elo 1400]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import urllib.request
from pathlib import Path

GIST_URL = (
    "https://gist.githubusercontent.com/scheibo/"
    "db66aa31c996642da6369d6cdad1ca23/raw/"
    "6f7ef22099151cf66659406439fe41fa57d37c49/gen1ou.tsv"
)

# Gen 1 OU banned species (Ubers)
BANNED_SPECIES = {"mew", "mewtwo"}

# Canonical Gen 1 Showdown move aliases (legacy spellings sometimes seen in dumps)
MOVE_ALIASES = {
    "hijumpkick": "High Jump Kick",
    "vicegrip": "Vise Grip",
    "smokescreen": "Smokescreen",
    "doubleslap": "Double Slap",
    "solarbeam": "Solar Beam",
    "sonicboom": "Sonic Boom",
    "bubblebeam": "Bubble Beam",
    "dragonbreath": "Dragon Breath",
    "dynamicpunch": "Dynamic Punch",
    "extremespeed": "Extreme Speed",
    "faintattack": "Feint Attack",
    "featherdance": "Feather Dance",
    "grasswhistle": "Grass Whistle",
    "poisonpowder": "Poison Powder",
    "sandattack": "Sand Attack",
    "selfdestruct": "Self-Destruct",
    "softboiled": "Soft-Boiled",
    "thunderpunch": "Thunder Punch",
    "thundershock": "Thunder Shock",
    "doubleedge": "Double-Edge",
}


def _norm_id(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _load_gen1_names() -> tuple[dict[str, str], dict[str, str]]:
    """Build normalized Showdown ID -> canonical Gen 1 display name dicts for species & moves."""
    species_map: dict[str, str] = {}
    move_map: dict[str, str] = dict(MOVE_ALIASES)
    try:
        from poke_env.data import GenData
        gd = GenData.from_gen(1)
        for k, v in gd.pokedex.items():
            num = int(v.get("num", 0))
            if 1 <= num <= 151:
                name = str(v["name"]).replace("\u2019", "'")
                species_map[_norm_id(k)] = name
                species_map[_norm_id(name)] = name
        for k, v in gd.moves.items():
            name = str(v["name"]).replace("\u2019", "'")
            move_map[_norm_id(k)] = name
            move_map[_norm_id(name)] = name
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(f"poke_env GenData(1) required to resolve canonical Gen 1 names: {e}") from e
    return species_map, move_map


def format_team(mons: list[tuple[str, list[str]]]) -> str:
    blocks = []
    for sp_name, mv_names in mons:
        lines = [
            sp_name,
            "Ability: No Ability",
            "EVs: 252 HP / 252 Atk / 252 Def / 252 SpA / 252 SpD / 252 Spe",
            "IVs: 31 HP / 31 Atk / 31 Def / 31 SpA / 31 SpD / 31 Spe",
        ]
        for mv in mv_names:
            lines.append(f"- {mv}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks) + "\n"


def fetch_and_parse(
    out_dir: Path,
    min_elo: int = 1400,
    expect_min: int = 8000,
    force: bool = False,
    tsv_path: Path | None = None,
    url: str = GIST_URL,
) -> int:
    gen1_dir = out_dir / "gen1ou"
    if not force and gen1_dir.is_dir():
        existing = sum(1 for _ in gen1_dir.glob("*.gen1ou_team"))
        if existing >= expect_min:
            print(f"strong_teams2 ready: {gen1_dir} ({existing:,} teams)", flush=True)
            return existing

    out_dir.mkdir(parents=True, exist_ok=True)
    gen1_dir.mkdir(parents=True, exist_ok=True)
    cache_tsv = tsv_path if tsv_path is not None else (out_dir / ".gen1ou.tsv")
    if not cache_tsv.exists() or cache_tsv.stat().st_size < 1_000_000:
        print(f"downloading Scheibo Gen 1 OU teams from {url} ...", flush=True)
        tmp = cache_tsv.with_suffix(".tmp")
        urllib.request.urlretrieve(url, tmp)
        os.replace(tmp, cache_tsv)

    species_map, move_map = _load_gen1_names()
    parsed = []
    raw_total = 0
    skipped = 0
    with open(cache_tsv, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            raw_total += 1
            parts = line.split("\t", 1)
            if len(parts) != 2:
                skipped += 1
                continue
            try:
                elo = int(parts[0])
            except ValueError:
                skipped += 1
                continue
            if elo < min_elo:
                continue
            raw_mons = parts[1].split("]")
            if len(raw_mons) != 6:
                skipped += 1
                continue
            mons: list[tuple[str, list[str]]] = []
            seen_sp: set[str] = set()
            ok = True
            for rm in raw_mons:
                if "|" not in rm:
                    ok = False
                    break
                sp_raw, mv_raw = rm.split("|", 1)
                sp_id = _norm_id(sp_raw)
                if sp_id in BANNED_SPECIES or sp_id not in species_map or sp_id in seen_sp:
                    ok = False
                    break
                seen_sp.add(sp_id)
                mvs = []
                for m in mv_raw.split(","):
                    mid = _norm_id(m)
                    if not mid:
                        continue
                    if mid not in move_map:
                        ok = False
                        break
                    mvs.append(move_map[mid])
                if not ok or not (1 <= len(mvs) <= 4):
                    ok = False
                    break
                mons.append((species_map[sp_id], mvs))
            if ok and len(mons) == 6:
                parsed.append((elo, mons))
            else:
                skipped += 1

    # Sort descending by Elo (deterministic ordering matching strong_teams2)
    parsed.sort(key=lambda x: -x[0])

    # Clear stale files if --force
    if force:
        for p in gen1_dir.glob("*.gen1ou_team"):
            p.unlink()

    index_lines = []
    for idx, (elo, mons) in enumerate(parsed):
        fname = f"team_{idx:05d}.gen1ou_team"
        (gen1_dir / fname).write_text(format_team(mons), encoding="utf-8")
        index_lines.append(json.dumps({
            "file": fname,
            "elo": elo,
            "lead": mons[0][0],
            "species": [m[0] for m in mons],
        }))

    (out_dir / "index.jsonl").write_text("\n".join(index_lines) + "\n", encoding="utf-8")
    (out_dir / "README.md").write_text(
        f"# strong_teams2 ({len(parsed):,} Gen 1 OU teams)\n\n"
        f"Parsed from scheibo's Showdown Gen 1 OU ladder dump (`gen1ou.tsv`, {raw_total:,} raw teams), "
        f"filtered to **Elo >= {min_elo}** (6 legal OU Pokemon, lead order preserved, max Gen 1 DVs/StatExp).\n\n"
        f"- `gen1ou/`: {len(parsed):,} `.gen1ou_team` files in standard Showdown/Metamon format.\n"
        f"- `index.jsonl`: per-file Elo, lead, and species list.\n",
        encoding="utf-8",
    )
    if tsv_path is None and cache_tsv.exists():
        cache_tsv.unlink()
    print(f"strong_teams2 built: {len(parsed):,} teams (Elo >= {min_elo}, skipped={skipped}) -> {gen1_dir}", flush=True)
    return len(parsed)


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(root / "selfplay" / "teams" / "strong_teams2"))
    ap.add_argument("--min-elo", type=int, default=1400)
    ap.add_argument("--expect-min", type=int, default=8000)
    ap.add_argument("--tsv", default="", help="optional local gen1ou.tsv to avoid downloading")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    fetch_and_parse(
        Path(args.out),
        min_elo=args.min_elo,
        expect_min=args.expect_min,
        force=args.force,
        tsv_path=Path(args.tsv) if args.tsv else None,
    )


if __name__ == "__main__":
    main()
