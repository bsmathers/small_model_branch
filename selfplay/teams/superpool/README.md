# Super pool: 925 Gen 1 OU teams

Every team gathered in November 2026 except the 807-team training pool (`duel/teamset`), de-duplicated. Two teams are the
same when they have the same 6 Pokemon with the same moves (in any order).

| Source | Teams read |
|---|---|
| Hand-completed replay teams (Smogon tournament replays; moves completed by hand) | 671 |
| Smogon RBY OU forum threads (pokepast.es links and pasted teams) | 260 |
| pkmn/teams, gen1ou | 102 |
| pkmn.bot: applemagpie's teams, rebuilt from its games | 15 |
| pkmn.bot: Loxias's teams (versions meddiursa 4, nanorith 6, smallamence 6), rebuilt from its games | 16 |
| **Total** | **1,064 -> 925 distinct** |

- `gen1ou/`: the teams, in the `duel/teamset` format; for `--teams-a` / `--teams-b`. All 925 pass Showdown's [Gen 1] OU
  validator (@pkmn/sim), and the engine's loader reads all 925.
- `index.jsonl`: per team, its species, every source file it was found in (`sources`), the one it was written from
  (`written_from`), whether the copies' EVs/IVs lines differed (`spreads_differ`), and whether the same team is in the 807
  pool (`in_807_pool`, 121 teams).
- Duplicates: 99 groups. Where copies differ only in EVs/IVs lines (28 groups), the copy with the most lines is kept: a
  team rebuilt from replays had no way to know them.
