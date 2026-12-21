# Report 2 — Remaining Model Inputs, State Representations & Anti-Leakage Ideas (`v13+`)

> **Scope:** Unimplemented input-feature, belief-constraint, history-encoding, and augmentation upgrades beyond our current **`v12`** observation contract (`FLOATS=592` in `env.zig`/`rnative.zig` + `v12_features` in `loxias_model.py`, which already ship `log(stats)`, switch-in-aware `6×6` 1v1 races + `max_dmg_before_fainting`, 2-hit switch safety + free status absorbers, Hyper Beam KO / Freeze Clause / Wrap lock / Counter, PP-war features, L200 crits + 1-boost breakpoints, `K=16` dual-POV Bayesian set priors into `belin@3`, full public-info symmetry `own_revealed_*`, `3×11` recent-event ring buffer, `priv_critic` `s_full`, `turn_offset_frac=0.10`, `random_lead_frac=0.15`, and `diag_v11_v12.py` dead-input/mechanic/team-sanitizer audits).
>
> **Already Shipped in `v11`/`v12` (12 sections pruned from this report):** See [`DEVLOG.md`](DEVLOG.md) (Phases 6–7 + Provenance Appendix) for full documentation.
>
> **Companion Reports:**
> - [`REPORT_MODEL_ARCHITECTURE.md`](REPORT_MODEL_ARCHITECTURE.md)
> - [`REPORT_SEARCH.md`](REPORT_SEARCH.md)
> - [`REPORT_HUMAN_EXPLOITATION.md`](REPORT_HUMAN_EXPLOITATION.md)
> - [`DEVLOG.md`](DEVLOG.md)

---

## Executive Summary & Remaining `v13+` Input Matrix

| Category | Remaining Unimplemented Features | Requires `libpkrl.so` ABI Change? | Priority |
| :--- | :--- | :--- | :--- |
| **Section 1 — Zero-ABI Pure-PyTorch Features** | Learned 1v1 Matchup Neural Oracle fed back into trunk, Species-ID-Free Pure-Physics + Learnable-Movepool Bitmask + Stochastic Fakemon Perturbation (`+ is_perturbed` CTS flag) | **NO** | **P1–P2** |
| **Section 2 — Simulator, Belief & History Inputs** | RBY Wrap/Bind 0-PP underflow audit in `rnative.zig`, Observed Damage-Roll & Speed-Order Stat-Bound Deduction Inputs, Decoupled Root-Only Causal NTP / Update-Wise History Input Pipeline | **YES** (or root-side Python wrapper) | **P1–P2** |
| **Section 3 — Anti-Leakage & Team Augmentation** | Full Bench-Slot `1..5` Permutation Anti-Leakage Augmentation, Format Token + Team Mutation (`NN=1.3`) | **NO** | **P1** |

---

## Section 1 — Zero-ABI Pure-PyTorch Derived & Physics Features

All features in this section can be computed directly on GPU inside [`gen1_tables.py`](file:///Users/macuser/mcts_better_eval/metamon/selfplay/py/gen1_tables.py) and [`loxias_model.py`](file:///Users/macuser/mcts_better_eval/metamon/selfplay/py/loxias_model.py) from our existing `FLOATS=592` observation tensor without touching the Zig simulator ABI.

### 1.3 Learned 1v1 Matchup Oracle Fed Back Into Trunk ("Nessie's Evil Singles Idea") `[P1 | High Effort]`
- **Inspiring Comment(s):**
  - `@nessiedev` (11/01/2026 12:15–12:22 PM, `general-page-65.txt`):
    > "okay the evil idea is; / make a 1v1 model, make is really fast and really good / use it to consider all 1v1s of current non-dead pokemon (ally-foe pairs) / the main (6v6) net tries to predict these as aux targets / its predictions are fed back into the trunk"
    > "also it makes these predictions about unrevealed foes so it can say things like \"idk what this is, but it probably loses to alakazam\""
- **What We Interpreted From It:**
  - Analytical 1v1 races (§1.2) still miss multi-turn Gen 1 dynamics like Recover/Soft-Boiled PP stalls, Amnesia Slowbro setup races, Chansey Thunder Wave + Ice Beam freeze fishing, and Rest cycles. Feeding a learned `6×6` `ovo_winprob` prediction back into layer 3 of the trunk (identical to `belin@3`) gives the transformer a true neural sweep-condition input—even for unrevealed back mons.
- **Concrete Design for `v11`/`v12`:**
  - See `REPORT_MODEL_ARCHITECTURE.md` §3.6 for the training oracle; on the input/trunk side, concatenate the `6×6` predicted `ovo_winprob` matrix onto both `own_mon[i]` (mean/max/min winprob over alive foes) and `opp_mon[j]` (mean/max/min lossprob over alive allies) at layer 3 via a zero-init linear projection.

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

---

## Section 2 — Remaining Simulator, Stat-Bound & History Inputs (`v13+`)

These features require a small, clean extension of the observation buffer in [`rnative.zig`](file:///Users/macuser/mcts_better_eval/metamon/selfplay/zig/src/rnative.zig) (`FLOATS > 526`) and should be bundled together in one single `v12` ABI bump.

### 2.2 RBY Wrap/Bind 0-PP Underflow Audit in `rnative.zig` `[P1 | Low Effort]` *(own bench PP & observed opp PP already exposed)*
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

### 2.3 Observed Damage-Roll & Speed-Order Stat-Bound Deduction Inputs `[P1 | Med Effort]` *(dual-POV revealed priors already in `v12`)*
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

---

## Section 3 — Anti-Leakage, Augmentation, Corpus & Diagnostic Audits

### 3.1 Full Bench-Slot `1..5` Permutation Anti-Leakage Augmentation `[P1 | Low Effort]` *(15% lead shuffling already in `v12`)*
- **Inspiring Comment(s):**
  - `@batista` (11/08/2026 8:00–8:09 PM, `general-page-47.txt`):
    > "team order is leaking information. gender also might be leaking information about the set? not sure on that one"
    > "\"species + position in the list predicted the full set 57% of the time, vs 33% from species alone.\""
- **What We Interpreted From It:**
  - **Massive hidden bug risk in Gen 1 OU too!** Human/scraped team pastes have strong slot-order conventions (e.g., Slot 0 = Lead Alakazam/Starmie/Jynx/Exeggutor, Slot 1 = Chansey, Slot 2 = Snorlax, Slot 5 = Tauros). If `rnative.zig` or `LoxiasModel` passes bench slots `1..5` in canonical paste order with slot-index embeddings, the network secretly leaks unrevealed movesets from bench position during self-play (`57%` vs `33%`!), then fails against live opponents with different slot ordering!
- **Concrete Design for `v11`/`v12`:**
  - (1) Randomly permute bench slots `1..5` on every training episode reset in `rnative.zig` / team loader; (2) verify `LoxiasModel` uses **zero fixed positional embeddings on bench slots `1..5`** (using permutation-equivariant `own_bench` / `opp_bench` role embeddings instead—which also makes `v11`'s `eq=True` role embeddings genuinely equivariant!).

### 3.4 Format Token + Team Mutation (`NN=1.3`) `[P1 | Low Effort]` *(team-pool sanitizer & 15% random leads already in `v12`)*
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
