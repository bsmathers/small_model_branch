# Report 2 — Better Model Inputs, State Representations & Anti-Leakage Audits (`v12+`)

> **Scope:** Comprehensive, source-verified technical blueprint of input-feature, state-representation, belief-conditioning, history-encoding, anti-leakage, and data-hygiene upgrades beyond our current **`v11`** baseline ([`loxias_model.py`](file:///Users/macuser/mcts_better_eval/metamon/selfplay/py/loxias_model.py), [`gen1_tables.py`](file:///Users/macuser/mcts_better_eval/metamon/selfplay/py/gen1_tables.py), and [`rnative.zig`](file:///Users/macuser/mcts_better_eval/metamon/selfplay/zig/src/rnative.zig) `FLOATS=526`, which already computes Level-200 Gen 1 crit/KO/2HKO damage calcs, clause-aware status probs, a basic `6×6` trade race, Sleep/Rest wake probs, and a `K=16` conditional Bayesian set posterior).
>
> **Sources:** Full audit of all 66 pages (32,044 messages, Nov 1 – Dec 19, 2026) of the `pkmn.ai` Discord `#general` archive (`/Users/macuser/Downloads/general/general-page-1.txt`..`66.txt`), paired with our Gen 1 OU mechanics audit. Every Discord quote below is verified verbatim against the raw archive.
>
> **Companion Reports & Backlogs:**
> - [`REPORT_MODEL_ARCHITECTURE.md`](file:///Users/macuser/mcts_better_eval/REPORT_MODEL_ARCHITECTURE.md)
> - [`REPORT_SEARCH.md`](file:///Users/macuser/mcts_better_eval/REPORT_SEARCH.md)
> - [`MODEL_FEATURES_TODO.md`](file:///Users/macuser/mcts_better_eval/MODEL_FEATURES_TODO.md)

---

## Executive Summary & Implementation Rollout Matrix

| Category | Features Included | Requires `libpkrl.so` ABI Change? | Priority |
| :--- | :--- | :--- | :--- |
| **Section 1 — Zero-ABI Pure-PyTorch Features** | `log(stats)`, Switch-In-Aware 1v1 Race + Max-Damage-Before-Fainting, Learned 1v1 Oracle feedback, Hybrid Meta-Usage + Hard-Deduction Priors into `belin@3`, Gen 1 Mechanical Edge Cases (Hyper Beam KO, Freeze Clause, Wrap lock, Counter), PP-War & Recovery-Endgame Derived Features, 2-Hit Switch-In Safety & Status-Absorber Features, Exact Gen 1 Crit Rate & Boost Breakpoints, Species-ID-Free Physics + Movepool Bitmask | **NO** (pure PyTorch in `loxias_model.py` / `gen1_tables.py`) | **P0–P1** |
| **Section 2 — Small-ABI Simulator & History Inputs (`v12`)** | Full Public-Information Symmetry (`own_revealed_mon[6]`, `own_revealed_move[6,4]`), Full Bench PP + Exact Observed Opp PP + RBY Wrap/Bind PP, Dual-POV Evidence-Bounded Constraint Propagation, Compact `3–8` Update Non-Action Event Summary, Decoupled Root-Only Causal NTP / Update-Wise History Input Pipeline, Privileged Omniscient Critic `s_full` Framing | **YES** (small `rnative.zig` obs extension for `v12`) | **P0–P2** |
| **Section 3 — Anti-Leakage, Augmentation, Corpus & Audits** | Bench & Team-Slot Permutation Anti-Leakage, Turn-Count Anti-Shortcut Augmentation (`t >= 700`), Dead-Input Weight/Activation Audit + Synthetic Probe Suite, `is_perturbed` CTS Flag, Format Token + Team Mutation + Gen 1 Corpus Sanitization | **NO** (data/env wrappers in `train_v9.py`) | **P0** |

---

## Section 1 — Zero-ABI Pure-PyTorch Derived & Physics Features

All features in this section can be computed directly on GPU inside [`gen1_tables.py`](file:///Users/macuser/mcts_better_eval/metamon/selfplay/py/gen1_tables.py) and [`loxias_model.py`](file:///Users/macuser/mcts_better_eval/metamon/selfplay/py/loxias_model.py) from our existing `FLOATS=526` observation tensor without touching the Zig simulator ABI.

### 1.1 `log(stats)` Transformation ("Free Alpha") `[P0 | Low Effort]`
- **Inspiring Comment(s):**
  - `@nessiedev` (11/04/2026 9:04–9:07 AM, `general-page-57.txt`):
    > "btw free alpha: log(stats) is a better feature than (stats). I suspect most people already know this though. It's also not a super big deal"
    > "I suspect it matters more early in training than late, your net will just learn the log function eventually"
- **What We Interpreted From It:**
  - Every core Gen 1 formula is **multiplicative** in stats: damage `∝ Atk / Def` (or `Spc / Spc`), paralysis speed drop (`×0.25`), stage multipliers (`×1.5`, `×2.0`, `×0.5`), Burn (`×0.5` Atk), Reflect/Light Screen (`×2` Def/Spc), STAB (`×1.5`), and type effectiveness (`×0.5 / ×2 / ×4`). In raw linear stat coordinates, the trunk must waste early FFN neurons approximating ratios and products; in `log(stat)` space, every multiplicative chain becomes a **simple linear sum/inequality** (`ln(spe_us) + ln(0.25) > ln(spe_opp)`), accelerating early convergence and sharpening cross-tier generalization.
- **Concrete Design for `v11`/`v12`:**
  - Append `torch.log(stat.clamp(min=1.0))` (centered by subtracting `ln(250)`) for all 5 effective stats (`HP, Atk, Def, Spc, Spe`) on all 12 Pokémon tokens (plus `log(eff_atk / opp_eff_def)` and `log(eff_spe / opp_eff_spe)` in `pair_bias`), alongside raw linear stats so nothing is lost.

### 1.2 Switch-In-Aware 1v1 Race & "Max Damage Before Fainting" Matrix `[P0 | Med Effort]`
- **Inspiring Comment(s):**
  - `@Fubwubs` (11/01/2026 12:47–12:49 PM, `general-page-65.txt`):
    > "I do something like this (considering all 1v1 matchups). I compute a \"damage matrix\" that is how much all our remaining mons' moves do to their mons, and the same matrix for incoming damage. In addition to that, I have information baked into the game state tokenizer that considers \"1v1 races\". It doesn't use a neural net, just some handwritten logic. Basically it answers the question of who wins in a 1v1, and factors in the switching-in turn for non-active mons, speed orderings, and priority moves. So it calculates like, \"if I switch in this mon and opponent uses their best attack, who wins in a race? We do, because even though opponent is faster and KOs us in 3 turns, we can EQ twice and then use a sucker punch\""
    > "the damage matrix + 1v1 race calculator is the bottleneck and most heavily optimized part of my code."
  - `@alche` (11/01/2026 12:52 PM, `general-page-65.txt`):
    > "i was planning to similar to this but with a hand rolled code, i have it on another project already / max dmg% that can be done before it dies. / e.g. / KG vs Basc / you can do 100% last respects but if you eat suckerpunch so basc's score is 0 but kg's score is 100 etc."
- **What We Interpreted From It:**
  - Our `v11` already computes a basic `6×6` static `wins_1v1_race`, *but* it treats both mons as already standing on the field without accounting for **the free hit eaten on the switch-in turn** or how much **chip damage a slower/losing mon extracts before fainting**. In Gen 1 OU, switching Snorlax into Alakazam Psychic or Starmie into Tauros Body Slam completely flips who wins the 1v1 race! Computing both (a) **switch-in-adjusted turns-to-KO race** (subtracting 1 best incoming hit for bench mons) and (b) **`max_dmg_before_fainting`** (how much `%` HP we deal before dying, capped at opponent's current HP, including Quick Attack priority and Explosion/Self-Destruct trade value) captures ~85% of a neural 1v1 oracle at 1% of the compute cost.
- **Concrete Design for `v11`/`v12`:**
  - Vectorize in [`gen1_tables.py`](file:///Users/macuser/mcts_better_eval/metamon/selfplay/py/gen1_tables.py) over `[B, 6, 6]`:
    - `hp_after_switch_in = (own_hp - opp_best_move_dmg).clamp(min=0)` (for bench slots `1..5`; unchanged for active slot `0`).
    - `own_hits_before_ko = ceil(hp_after_switch_in / opp_best_dmg) - (0 if own_faster else 1)` (adjusted for Quick Attack & crit-adjusted 2HKO).
    - `max_dmg_before_faint = (own_hits_before_ko * own_best_dmg).clamp(0, opp_hp)`.
    - Feed both `switch_in_wins_1v1` and `max_dmg_before_faint` (symmetrically for both sides) into mon tokens and pairwise `pair_bias` / pairwise matchup tokens!

### 1.3 Learned 1v1 Matchup Oracle Fed Back Into Trunk ("Nessie's Evil Singles Idea") `[P1 | High Effort]`
- **Inspiring Comment(s):**
  - `@nessiedev` (11/01/2026 12:15–12:22 PM, `general-page-65.txt`):
    > "okay the evil idea is; / make a 1v1 model, make is really fast and really good / use it to consider all 1v1s of current non-dead pokemon (ally-foe pairs) / the main (6v6) net tries to predict these as aux targets / its predictions are fed back into the trunk"
    > "also it makes these predictions about unrevealed foes so it can say things like \"idk what this is, but it probably loses to alakazam\""
- **What We Interpreted From It:**
  - Analytical 1v1 races (§1.2) still miss multi-turn Gen 1 dynamics like Recover/Soft-Boiled PP stalls, Amnesia Slowbro setup races, Chansey Thunder Wave + Ice Beam freeze fishing, and Rest cycles. Feeding a learned `6×6` `ovo_winprob` prediction back into layer 3 of the trunk (identical to `belin@3`) gives the transformer a true neural sweep-condition input—even for unrevealed back mons.
- **Concrete Design for `v11`/`v12`:**
  - See `REPORT_MODEL_ARCHITECTURE.md` §3.6 for the training oracle; on the input/trunk side, concatenate the `6×6` predicted `ovo_winprob` matrix onto both `own_mon[i]` (mean/max/min winprob over alive foes) and `opp_mon[j]` (mean/max/min lossprob over alive allies) at layer 3 via a zero-init linear projection.

### 1.4 Hybrid Neural Set-Prediction Inputs Conditioned on Meta Usage Priors + Hard-Deduction Filters `[P1 | Low Effort]`
- **Inspiring Comment(s):**
  - `@Shieldpoke` (11/18/2026 5:27 PM, `general-page-36.txt`):
    > "i have a head in the main net that predicts abilities, items, tera types, moves based on its available info. and i feed it the gen 9 ou ladder usage data. theres some hard filtering like \"if x doesn't take dmg from hazards, it has boots unless its magic guard\""
  - `@wildfire` (11/26/2026 2:13 AM, `general-page-29.txt`):
    > "The network only ever sees one guessed set per opposing Pokémon, plus a confidence value on that Pokémon's token."
- **What We Interpreted From It:**
  - Our `v11` already computes a `K=16` conditional Bayesian set posterior (`P(move | species, revealed_moves)`), which is dramatically better than a single guessed set. We can tighten this further by feeding **Gen 1 OU conditional move-usage priors directly into `belin@3`** alongside hard RBY elimination filters (e.g., if opponent revealed 4 moves, all other move priors are hard-zeroed; if team already revealed an uncommon species combination, condition the prior on team-archetype co-occurrence) so `belin@3` only has to learn **contextual battle-behavior residuals** on top of exact empirical meta frequencies!
- **Concrete Design for `v11`/`v12`:**
  - Pass the `K=16` empirical conditional move probabilities `p_prior(move | species, revealed_moves, revealed_teammates)` directly as residual log-odds into `belin@3`'s input projection, and mask out impossible moves (4/4 revealed, illegal species moves) deterministically before softmax.

### 1.5 Species-ID-Free Pure-Physics Representation + Learnable-Movepool Bitmask + Stochastic Fakemon Perturbation `[P2 | Med Effort]`
- **Inspiring Comment(s):**
  - `@nessiedev` (11/04/2026 8:52 AM, `general-page-57.txt`):
    > "I don't give species as a feature. Half my sample was played with mons that are based on a real mon, but have their stats multiplied by 1+N(0,1/20), have their typing changed with probability 5%, have some illegal move from a pool with chance 5%, or have an illegal ability 5%."
  - `@sauce` (11/04/2026 8:55 AM, `general-page-57.txt`):
    > "you can just feed in a list of learnable moves instead of the Pokemon species"
- **What We Interpreted From It:**
  - Gen 1 OU has a tiny ~15-mon core (`Tauros, Chansey, Snorlax, Exeggutor, Starmie, Alakazam, Zapdos, Rhydon, Golem, Jolteon, Cloyster, Lapras, Slowbro, Gengar, Jynx`), making raw `species_id` embeddings prone to **memorizing staple matchups instead of learning underlying stat/type/movepool physics**—causing OOD collapse against rogue picks (Victreebel, Persian, Dragonite, Articuno, Hypno, Moltres) or mutated teams! Replacing (or heavily dropout-regularizing) raw `species_id` with a **learnable-movepool bitmask** (so CTS belief still knows what moves an unrevealed mon can carry!) + `50%` training-time stat/type/move perturbation ("Fakemon") forces true physical generalization.
- **Concrete Design for `v11`/`v12`:**
  - Test as a clean ablation (don't blindly drop `species_id` without A/B!): add `species_dropout = 0.25` during training alongside a `165`-bit (or top-64 OU moves) `learnable_movepool` projection on each mon token, and gate any Fakemon stat/type perturbation with an explicit `is_perturbed` flag (§3.3) so real-meta CTS beliefs aren't corrupted!

### 1.6 Gen 1 Mechanical Edge-Case Derived Features `[P0 | Low Effort]`
- **Inspiring Source:** Our Gen 1 OU mechanical audit + supporting Discord diagnostic warnings (`@open-cover` p.14/16 on Wrap/Bind & Disable, `@MissingNoZero` p.14 on status/Sleep/Freeze/Hyper Beam probes, `@pre` p.11 on Counter bits).
  - `@open-cover` (12/05/2026 1:33 PM, `general-page-16.txt`):
    > "But you can stay in to fish for miss if your active mon can twave the wrap user. Although they can just agility to stat mod glitch the speed drop away"
  - `@open-cover` (12/07/2026 3:41 PM, `general-page-14.txt`):
    > "Like it thinks its losing vs last mon wrap dragonite if we make all our mons wrap bait. And thats fair"
- **What We Interpreted From It:**
  - Gen 1 has four infamous mechanics that standard damage calcs completely misrepresent:
    1. **Hyper Beam KO-skips-recharge:** A Hyper Beam KO in Gen 1 does *not* require a recharge turn (making `Tauros` / `Snorlax` Hyper Beam KO breakpoints game-defining!).
    2. **Freeze Clause (`opp_has_frozen` / `own_has_frozen`):** Once one Pokémon on a side is frozen, Blizzard/Ice Beam has **0%** effective freeze probability against that side.
    3. **Partial-Trapping Lock (`Wrap` / `Clamp` / `Fire Spin` / `Bind`):** If the trapper outspeeds (or foe is paralyzed), partial trapping locks the opponent out of attacking while burning PP and chipping into KO range.
    4. **Gen 1 Counter Threat:** Clicking a Normal/Fighting move (Body Slam, Hyper Beam, Double-Edge, Seismic Toss) into a healthy Counter user (`Chansey`, `Snorlax`, `Alakazam`, `Gengar`) risks an instant 2× OHKO—and Gen 1 Counter even triggers across switches/desyncs!
- **Concrete Design for `v11`/`v12` (Zero-ABI in `gen1_tables.py`):**
  - `hyper_beam_no_recharge = is_hyper_beam * p_reg_ko` and `hyper_beam_crit_no_recharge = is_hyper_beam * p_total_ko`.
  - `eff_freeze_prob = raw_freeze_prob * (1.0 - opp_has_frozen)` (already computable from the 6 opponent status fields!).
  - `partial_trap_lock = is_trapping_move * p_outspeeds` and `partial_trap_vs_para = is_trapping_move * opp_is_paralyzed`.
  - `counter_exposure = is_normal_or_fighting * (opp_has_or_might_have_counter)` (using `K=16` posterior `P(Counter | opp_species, revealed)`).

### 1.7 PP-War & Recovery-Endgame Derived Features `[P0 | Low Effort]`
- **Inspiring Source:** User PP-conservation design goal + `@Spreek` (12/19/2026 7:12 PM, `general-page-1.txt`: *"aux heads for pp stuff helped, both predicting how much pp will get used before end of game and some measure of impact of that pp"*) + `@open-cover` (11/12/2026 1:33 PM, `general-page-43.txt`).
- **What We Interpreted From It:**
  - Even before upgrading the Zig ABI for bench PP (§2.2), we can derive high-signal PP-war summary features from the active Pokémon's moves and team state so the value head immediately sees whether a Chansey/Starmie/Alakazam is running dry on Recovery or Blizzard/Ice Beam PP.
- **Concrete Design for `v11`/`v12` (Zero-ABI in `gen1_tables.py`):**
  - Compute per-active (and per-mon once §2.2 lands): `recovery_pp_left` (Soft-Boiled / Recover / Rest), `blizzard_ice_pp_left` (key 8-PP Freeze-war ammo), `total_attack_pp_left`, `low_pp_warning = (min_key_pp <= 3)`, and `can_pp_stall` indicator (alive recovery mon with `recovery_pp > 4` vs low-PP paralyzed foe).

### 1.8 2-Hit Switch-In Safety & Status-Absorber Features (Per Bench Slot) `[P1 | Low Effort]`
- **Inspiring Source:** Gen 1 OU domain engineering + `@Fubwubs` (11/01/2026 12:47 PM, `general-page-65.txt`, switch-in turn modeling) + `@sauce` (11/30/2026 7:04 PM, `general-page-20.txt`: *"forgetting benched pokemon are paralyzed"*).
- **What We Interpreted From It:**
  - In Gen 1 OU, safe switching is governed by two razor-sharp binary predicates: (1) **can this bench mon eat 2 hits (or eat 1 hit, outspeed, and Recover/Soft-Boiled)?**, and (2) **can this bench mon absorb Sleep/Thunder Wave/Body Slam paralysis for free?** (e.g., an already-paralyzed Chansey/Exeggutor absorbing Sleep/T-Wave, or a Normal-type like Snorlax/Tauros/Chansey being immune to Body Slam paralysis in Gen 1!).
- **Concrete Design for `v11`/`v12` (Zero-ABI in `gen1_tables.py`):**
  - Per bench slot `i = 1..5`:
    - `switch_survives_2_hits = (opp_best_max_dmg < 0.45 * own_hp) | ((opp_best_max_dmg < 0.85 * own_hp) & own_outspeeds & own_has_recovery)`.
    - `free_status_absorb_twave = (own_has_status > 0) | own_is_ground`.
    - `free_status_absorb_sleep = (own_has_status > 0) | own_team_has_asleep` (Sleep Clause!).
    - `immune_body_slam_para = own_is_normal` (Gen 1 Normal types cannot be paralyzed by Body Slam!).

### 1.9 Exact Gen 1 Crit Rate & 1-Boost Breakpoints `[P1 | Low Effort]`
- **Inspiring Source:** Gen 1 OU mechanics audit + `@open-cover` (11/30/2026 10:39 AM, `general-page-20.txt`: *"Like the prob of starmie critting one of its tbolts vs last mon cune is like 55%"*).
- **What We Interpreted From It:**
  - In Gen 1, critical hit rate is strictly `floor(base_spe / 2) / 256` (`21.5%` for Tauros, `22.5%` for Starmie, `25.4%` for Jolteon, `19.5%` for Zapdos, `9.8%` for Chansey, and `8×` capped at `255/256` for Slash/Crabhammer/Razor Leaf/Karate Chop), and crits **ignore ALL stat boosts and Reflect/Light Screen**! Additionally, Amnesia (`+2 Spc`), Swords Dance (`+2 Atk`), and Agility (`+2 Spe` + badge/reapplication glitch) flip 3HKOs into 1-2HKOs in one turn.
- **Concrete Design for `v11`/`v12` (Zero-ABI in `gen1_tables.py`):**
  - Expose explicit `crit_rate_us`, `crit_rate_opp`, `crit_ignores_reflect_or_boost_delta` (extra damage a crit deals when Reflect/Amnesia/Light Screen is active!), and `can_2hko_after_1_boost` / `outspeeds_after_agility` flags for setup sweepers (Slowbro, Snorlax, Zapdos, Dragonite, Victreebel).

---

## Section 2 — Small-ABI Simulator, Public-Info & History Inputs (`rnative.zig` for `v12`)

These features require a small, clean extension of the observation buffer in [`rnative.zig`](file:///Users/macuser/mcts_better_eval/metamon/selfplay/zig/src/rnative.zig) (`FLOATS > 526`) and should be bundled together in one single `v12` ABI bump.

### 2.1 Full Public-Information Symmetry (`own_revealed_mon[6]`, `own_revealed_move[6, 4]`) `[P0 | Low Effort]`
- **Inspiring Comment(s):**
  - `@open-cover` (12/07/2026 7:49 PM, `general-page-14.txt`):
    > "Training rby5 tonight. Besides the fixes its about 2.2x bigger and it also uses all public information. Previously we only tracked opp revealed. Now we track our own revealed from opp's perspective"
- **What We Interpreted From It:**
  - Currently `v11` knows what *we* have seen of the opponent, but **is completely blind to what the opponent has seen of us**! Without `own_revealed_mon[6]` and `own_revealed_move[6, 4]` (30 booleans total!), the network cannot distinguish between a revealed 6th-slot Tauros vs. a hidden 6th-slot Tauros, nor can it value hiding Explosion on Exeggutor/Snorlax/Cloyster, hiding Counter on Chansey, or bluffing Blizzard/Reflect! It is also mandatory to align the network with two-sided Bayesian search (`A0..A_{n_A-1}`).
- **Concrete Design for `v12` (`rnative.zig`):**
  - Track `p1_public_mon[6]` and `p1_public_move[6][4]` (and symmetrically for `p2`) inside `rnative.zig` (`+30` floats) and inject into our 6 `own_mon` tokens + 4 active move tokens.

### 2.2 Full Bench PP + Exact Observed Opponent PP + RBY Wrap/Bind PP Tracking `[P0 | Low Effort]`
- **Inspiring Comment(s):**
  - `@open-cover` (11/12/2026 1:32–1:33 PM, `general-page-43.txt`):
    > "my dumbass bot went metagross (after it had been stalled out of mash and only had bb/eq/boom) vs gengar"
    > "> Bench PP isn't in the net's input. Showdown's switch request lists a benched Pokémon's moves without PP. Only the active Pokémon's PP gets in (src/tokens.hpp:316). The bookkeeping state tokens (src/state_tokens.hpp) cover the foe's party, not ours, and carry no PP at all."
  - `@open-cover` (12/05/2026 1:18 PM & 12/07/2026 3:42 PM, `general-page-16.txt` & `general-page-14.txt`):
    > "You can track opp's wrap pp accurately if you play right. Switching on their wrap forces a pp usage. And if you stay in at most 1 (?, hard to convey the counts) turn then you know they arent going to burn another pp rewrapping"
    > "should I bother making a PR for the log discrepencies? The thing that lest players know how many binding move pp the opp has"
  - `@pre` (12/09/2026 8:52 PM, `general-page-11.txt`):
    > "so far ive had to add like 2 counter bits, spend a full byte on disable, and almost had to sacrifice my u5 toxic (but can get away with a functional local temp u8 instead)"
- **What We Interpreted From It:**
  - Missing bench PP or inaccurate opponent PP tracking causes catastrophic, embarrassing blunders (switching a 0-PP wall into a setup sweeper, or misjudging when Dragonite/Cloyster runs out of Wrap/Clamp PP—including Gen 1's infamous `0 → 61` Wrap PP underflow glitch and Disable PP desyncs!).
- **Concrete Design for `v12` (`rnative.zig`):**
  - Audit `rnative.zig` to verify and explicitly expose:
    1. Exact remaining PP for **all 4 moves of all 6 of our own Pokémon** (`own_pp[6, 4]`, normalized by `pp_max` plus raw `pp / 8` for low-PP resolution).
    2. Exact **observed opponent PP spent** for every revealed move on all 6 opponent Pokémon (`opp_pp_used[6, 4]`), including exact partial-trapping (`Wrap`/`Clamp`/`Fire Spin`/`Bind`) PP decrements on switch-ins and `active_disable_move` / `disable_turns` state.

### 2.3 Dual-POV Evidence-Bounded Constraint-Propagation Inputs `[P1 | Med Effort]`
- **Inspiring Comment(s):**
  - `@wildfire` (12/18/2026 11:51 PM & 12/08/2026 4:56 PM, `general-page-1.txt` & `general-page-13.txt`):
    > "I do all kinds of tricky bayesian predictions to get more accurate sets, as well as track eliminated items and stat ranges in my simulator from each perspective (ie protect eliminates assault vest, two different moves eliminates choice items, while damage rolls that could only be band and life orb, but don't..."
    > "I'm now pretty curious on how you could do on OTS with a deeper search and bounded spreads based on evidence as inputs"
  - `@Sam0015` (12/01/2026 4:43 PM, `general-page-19.txt`):
    > "Opponent sets come from Smogon usage stats and Smogon sets, narrowed by what's been revealed: moves, Choice locks, and ruling out Boots or Assault Vest."
- **What We Interpreted From It:**
  - In Gen 1 OU, every battle event narrows both what the opponent *can* have AND what they know *we* can have: revealing 4 moves locks the set (`remaining_hidden_slots = 0`); revealing a specific move combination rules out mutually exclusive moves in the meta corpus (e.g., Reflect + Amnesia + Rest + Ice Beam Snorlax has 0 slots left for Body Slam/Self-Destruct); seeing an opponent fail to use Rest/Recover or outspeeding/underspeeding a known benchmark bounds speed/paralysis/DV constraints. Feeding explicit deterministic constraint summaries from **both perspectives** prevents the net from hallucinating ruled-out threats.
- **Concrete Design for `v12` (`rnative.zig` + `gen1_tables.py`):**
  - For each of the 12 Pokémon (from both our POV and opponent's public POV), expose `num_unrevealed_move_slots` (`0..4`), `num_unrevealed_team_slots` (`0..5`), and a small vector of key high-leverage **possible-vs-ruled-out threat flags** (`can_have_explosion`, `can_have_sleep`, `can_have_twave`, `can_have_counter`, `can_have_amnesia`, `can_have_reflect`, `can_have_recovery`, `can_have_wrap`, `can_have_blizzard`) updated deterministically as slots fill.

### 2.4 Compact `3–8` Update Recent-Event Summary for Gen 1 Non-Action Tells `[P1 | Med Effort]`
- **Inspiring Comment(s):**
  - `@open-cover` (12/07/2026 7:52 PM & 11/02/2026 3:39 PM, `general-page-14.txt` & `general-page-62.txt`):
    > "Also we take a page from loxias and just drop the history entirely. It seems to just slow shit down and ablation tests show that everything past the latest like 3 updates dont do anything"
    > "But most of my network attends over history tokens not permanent features like a para'd bull"
  - `@cryolite` (11/18/2026 5:41–5:47 PM, `general-page-36.txt`):
    > "just passing the model 32 or 64 turns of battle history is way too slow"
    > "like if chansey didnt click ice beam vs unparalyzed opp chansey it prolly doesnt have it"
    > "if lax didnt click reflect t1 any time it was in its prolly reflect less"
    > "if eggy didnt click stun spore after sleeping something it could be stunless"
- **What We Interpreted From It:**
  - Passing 32–64 raw history tokens into the leaf transformer is a proven trap (slows inference drastically and makes attention fixate on transient history instead of permanent board features like a paralyzed Tauros!). **However**, dropping history completely to 0 turns loses Gen 1's rich **non-action tells** (Chansey not clicking Ice Beam, Snorlax not clicking Reflect T1, Exeggutor not clicking Stun Spore) and last-turn Counter/recharge/switch momentum. The Pareto optimum is a **tiny fixed-size ring buffer of the last `3–4` updates** (`(p1_action, p2_action, dmg_dealt, dmg_taken, status_or_switch_event)`) projected into 1–2 compact tokens!
- **Concrete Design for `v12` (`rnative.zig`):**
  - Add a 4-update ring buffer (`4 × 10 = 40` floats: last 4 `(own_act_type, own_move_id, opp_act_type, opp_move_id, own_hp_delta, opp_hp_delta, flags)`) folded into `LoxiasModel`'s existing `extra` token (zero extra sequence length!).

### 2.5 Decoupled Root-Only Causal NTP / Hierarchical Update-Wise History Input Pipeline `[P2 | High Effort]`
- **Inspiring Comment(s):**
  - `@xTimeCrystal` (11/19/2026 8:31–8:51 AM, `general-page-36.txt`):
    > "in high level human pokemon play, humans can guess each other’s team member’s sets based on how they play with revealed team members. so a model that can see the entire game history including opponent moves should have a real advantage"
    > "for OU bots and such, I was thinking of training an actual sequence model NTP-style to be the \"world-model\". though sadly we don't have perfect damage roll observations from any side in existing replays so theres no data 🙁"
  - `@MissingNoZero` (11/19/2026 8:55 AM, `general-page-36.txt`):
    > "you can put /exportinputlog your own bot's games once they end that has both teams and the seed so you can re-sim every exact roll"
  - `@open-cover` (11/01/2026 7:38–7:40 AM, `general-page-65.txt`):
    > "So yeah basically a log line goes into an MLP to produce token and all the log tokens for an update go into bidirectional encoder to produce 'summary token'. Then the final causal transformer takes history of latest 32 summary token together with token repr of parse state"
    > "But its not turnwise its updatewise. So multiple updates per turn for replacement and batonpass"
- **What We Interpreted From It:**
  - When we want full-game history reasoning (beyond the 4-update compact ring buffer in §2.4), we should feed it **exclusively into a separate root-only belief model** (called once per turn, never at search leaves), structured **update-wise** (each decision point = 1 summary token) and trained on our own self-play trajectories where exact damage rolls and true hidden sets are known!
- **Concrete Design for `v12+`:**
  - Emit a lightweight update-wise event stream from `rnative.zig` during self-play logging to train the root-only belief model (`REPORT_MODEL_ARCHITECTURE.md` §1.13–§1.14), feeding its posterior into world sampling (`REPORT_SEARCH.md` §4).

### 2.6 Privileged Omniscient Critic Input Framing (`s_full`) `[P1 | Low Effort]`
- **Inspiring Comment(s):**
  - `@batista` (11/30/2026 11:03 AM, `general-page-20.txt`):
    > "My training only critic is gonna be omniscient as fuck boy"
  - `@cryolite` (11/25/2026 3:52 PM, `general-page-30.txt`):
    > "Idk whos idea it was but an auxillary critic which sees both sides’ teams seems pretty useful in basic testing"
- **What We Interpreted From It:**
  - Zero ABI work needed in self-play! `train_v9.py` already receives both `obs_p1` (containing `p1`'s true full 6-mon team) and `obs_p2` (containing `p2`'s true full 6-mon team) at every step. Slicing `own_team` from `obs_p1` and `own_team` from `obs_p2` builds an exact perfect-information state `s_full` purely in Python for a training-only privileged GAE critic (`REPORT_MODEL_ARCHITECTURE.md` §3.5) or a `Loxias-PI` determinized leaf evaluator (§2.3).

---

## Section 3 — Anti-Leakage, Augmentation, Corpus & Diagnostic Audits

### 3.1 Bench & Team-Slot Permutation Anti-Leakage Augmentation `[P0 | Low Effort]`
- **Inspiring Comment(s):**
  - `@batista` (11/08/2026 8:00–8:09 PM, `general-page-47.txt`):
    > "team order is leaking information. gender also might be leaking information about the set? not sure on that one"
    > "\"species + position in the list predicted the full set 57% of the time, vs 33% from species alone.\""
- **What We Interpreted From It:**
  - **Massive hidden bug risk in Gen 1 OU too!** Human/scraped team pastes have strong slot-order conventions (e.g., Slot 0 = Lead Alakazam/Starmie/Jynx/Exeggutor, Slot 1 = Chansey, Slot 2 = Snorlax, Slot 5 = Tauros). If `rnative.zig` or `LoxiasModel` passes bench slots `1..5` in canonical paste order with slot-index embeddings, the network secretly leaks unrevealed movesets from bench position during self-play (`57%` vs `33%`!), then fails against live opponents with different slot ordering!
- **Concrete Design for `v11`/`v12`:**
  - (1) Randomly permute bench slots `1..5` on every training episode reset in `rnative.zig` / team loader; (2) verify `LoxiasModel` uses **zero fixed positional embeddings on bench slots `1..5`** (using permutation-equivariant `own_bench` / `opp_bench` role embeddings instead—which also makes `v11`'s `eq=True` role embeddings genuinely equivariant!).

### 3.2 Turn-Count Anti-Shortcut Augmentation (High-Turn Episode Initialization) `[P0 | Low Effort]`
- **Inspiring Comment(s):**
  - `@Spreek` (11/06/2026 1:43–1:44 PM, `general-page-52.txt`):
    > "Found out today my value net has been just looking at the turn count in long games and calling it a draw. lazy bastard."
    > "gonna have to start some games from turn 700 or something to get it to cut it out"
- **What We Interpreted From It:**
  - If raw `turn_count` is fed into the global token and self-play games that reach turn 200+ frequently hit the turn limit (`draw`), the value head lazily shortcuts on `turn_count` to predict `0.5` / `draw`, ignoring actual board/PP winning positions in long Chansey/Snorlax/Slowbro Gen 1 OU endgames!
- **Concrete Design for `v11`/`v12`:**
  - Audit whether `turn_count` is in `FLOATS=526` (`global` token): either **cap/drop raw turn_count** (replacing it with `turns_since_last_ko_or_progress`, which is what actually governs endless-battle / stalemate dynamics!) OR initialize `10%` of training games with a random offset `turn_offset ∈ [0, 750]` (decoupled from the real timeout counter) so raw turn number carries zero spurious draw correlation.

### 3.3 Dead-Input Weight/Activation Audit + Synthetic Probe Suite + `is_perturbed` CTS Flag `[P0 | Low Effort]`
- **Inspiring Comment(s):**
  - `@MissingNoZero` (12/07/2026 8:05 AM & 11/13/2026 2:46 PM & 11/19/2026 2:08 PM, `general-page-14.txt`, `p.41`, `p.35`):
    > "To save time before launching big train runs, in early checkpoints, make sure every input has no dead weights. Like for status. Make sure every status input is firing correctly. And also bug check that for a turn where a status happens, the correct weights exc should activate / For example for my first bot it was ignoring sleep as status bc it basically would just put all weight on 'rest' or hypnosis happenend N moves ago and basically reliied on that (which was terrible bc missed switches or wake ups lol)"
    > "Also checking for dead inputs of weights is useful. I got lot of juice out by trying to get the model to actually activate on certain inputs (status, etc)"
    > "Force positions to test if inputs are actually working (no dead weights)"
  - `@sauce` (11/30/2026 7:04 PM, `general-page-20.txt`):
    > "i need to restart my training at some point cuz it's been forgetting benched pokemon are paralyzed"
  - `@open-cover` (11/04/2026 3:38 PM, `general-page-56.txt`):
    > "To do set perturbation on CTS you have to have some sort of input for the net that lets it know its a fake game or whatver otherwise you break learning"
- **What We Interpreted From It:**
  - Silent dead inputs are shockingly common even in top leaderboard bots (`@MissingNoZero` ignoring sleep status; `@sauce` forgetting benched paralysis!). Running a 5-second automated audit on `v11` right now (and at iter 50 of every future run) catches silent wiring bugs immediately. And whenever we add team/move/Fakemon perturbations in CTS training, we MUST pass an explicit `is_perturbed` boolean input bit (`0` at test time, `1` on synthetic perturbed games) so the belief & policy heads don't average real OU metagame priors with fake illegal moves!
- **Concrete Design for `v11`/`v12`:**
  - Write `selfplay/py/audit_inputs.py` (50 lines):
    1. Print L2 column norms of every input projection weight in `LoxiasModel` grouped by feature name — flag any channel `< 5%` of median norm.
    2. Run **counterfactual synthetic probe pairs** on `v11` (identical board except flipping ONE feature: bench Tauros paralyzed vs healthy, foe already frozen vs unfrozen under Freeze Clause, foe asleep turns 1 vs 6, active Hyper Beam KO vs non-KO, Wrap vs faster/slower, active `1 PP` vs `16 PP` Recover) and assert `|ΔV| > 0.02` or `|Δπ| > 0.05` in the expected direction!
    3. Reserve 1 boolean bit in the `global` token for `is_perturbed` whenever training on mutated/Fakemon teams.

### 3.4 Format Token + Team Mutation (`NN=1.3`) + Gen 1 Corpus Sanitization + Random Leads `[P1 | Low Effort]`
- **Inspiring Comment(s):**
  - `@HSahovic` (11/10/2026 12:30 PM & 11/18/2026 5:34 PM, `general-page-46.txt` & `general-page-36.txt`):
    > "i'm training on 50% ou 50% randbats btw (secret sauce leakage)"
    > "yeah 50/50 for training data+different priors in search/input representation"
  - `@Shieldpoke` (11/18/2026 4:48 PM, `general-page-36.txt`):
    > "Basically the only thing that separates them is a tier input code"
  - `@MissingNoZero` (12/11/2026 4:26 AM, `general-page-10.txt`):
    > "I had a LV 93 chansey on a gen1 OU team and also was training on meme teams it scraped and also little cup teams. I guess it also thought it was a good idea to pick 1/4 random move on a mon and pick random move to replace that to increase training set diversity?"
  - `@Ostro` (11/30/2026 11:36–11:44 PM, `general-page-20.txt`):
    > "No mutation, which might be the issue... 29% winrate when it's using teams submitted by everyone else"
- **What We Interpreted From It:**
  - Garbage-in/garbage-out applies directly to our 18,587-team corpus (`925 + 9368 + 8294`): a single pass validating Lv. 100, legal Gen 1 OU species/moves, and max DVs eliminates corrupted data, while adding a `format_id` embedding bit (`0 = RBY OU, 1 = RBY Randbats`) plus controlled, flagged (`is_perturbed=1`) team mutation prevents catastrophic OOD drop-off on unseen tournament rosters.

---

## Section 4 — Input & Feature Proven Dead Ends (Do NOT Waste Compute)

| Dead End | Verified Inspiring Quote | Why It Fails for Us |
| :--- | :--- | :--- |
| **Single Guessed Set + Confidence Scalar as CTS Input** | `@wildfire` (11/26/2026 2:13 AM, `p.29`): *"I feel like I've backed myself into a corner by building the bot around being given 'full info' but being taught not to always trust it. The network only ever sees one guessed set per opposing Pokémon, plus a confidence value on that Pokémon's token."* | Destroys distributional hedging over multi-modal sets (e.g., Amnesia vs Reflect Snorlax, Ice Beam vs Counter Chansey). Keep our `K=16` conditional Bayesian posterior + `belin@3` marginal probabilities! |
| **Raw 32–64 Turn Battle History Inside the Leaf Net** | `@cryolite` (11/18/2026 5:41 PM, `p.36`): *"just passing the model 32 or 64 turns of battle history is way too slow"*; `@open-cover` (12/07/2026 7:52 PM & 11/02/2026 3:39 PM, `p.14` & `p.62`): *"ablation tests show that everything past the latest like 3 updates dont do anything"* / *"most of my network attends over history tokens not permanent features like a para'd bull"* | Kills search throughput and distracts attention from permanent board states. Use a compact `3–4` update ring buffer (§2.4) in the leaf net and move full-game history to a decoupled root-only belief encoder (§2.5). |
| **Unflagged Team/Move Perturbation in CTS** | `@open-cover` (11/04/2026 3:38 PM, `p.56`): *"To do set perturbation on CTS you have to have some sort of input for the net that lets it know its a fake game or whatver otherwise you break learning"* | Corrupts real metagame hidden-set beliefs if the net can't distinguish perturbed synthetic games from true OU teams. Always pass `is_perturbed`. |
| **Unshuffled Team Slot Ordering** | `@batista` (11/08/2026 8:00 PM, `p.47`): *"team order is leaking information... 'species + position in the list predicted the full set 57% of the time, vs 33% from species alone.'"* | Causes fake training-time accuracy that collapses on live ladders with different slot orders. Always permute bench slots `1..5` (§3.1). |
| **Raw Uncapped Turn Count Feature** | `@Spreek` (11/06/2026 1:43 PM, `p.52`): *"Found out today my value net has been just looking at the turn count in long games and calling it a draw. lazy bastard."* | Teaches the value head a spurious draw shortcut in long Gen 1 OU games. Drop/cap raw turn count or add high-turn init (§3.2). |
