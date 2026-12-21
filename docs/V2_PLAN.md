# Self-play v2: recommendations

Written 2026-11-25, after run v1. Same model size as v1 (7.6M parameters), starting from v1's final EMA weights; new heads
allowed. Supersedes the v2 parts of TODO_ataraxos.md (that file keeps the v1 monitoring notes and the differences from
Ataraxos).

## 1. What v1 did

**Setup:**
- Ataraxos-style self-play (selfplay/py/train_selfplay.py) from the stage-1 distillation (selfplay/models/distill_7.5m_10k.pt,
  45% against the 1.3M reference w10000).
- One RTX 5070 Ti: ~25-27k decisions/s, GPU ~98% busy.
- ~14 hours, ~1.27 billion decisions, ~$2.70.

**Result:**
- Against w10000: 47.7% -> 65-68%.
- The final model (ema_10300) beats the distilled start by ~13-16 points, and its own iteration-1000 snapshot by 12.6
  points (62.6%).

**Plateau:** head-to-heads between snapshots (4,000 games each, ±0.8) show the gain per 1,000 iterations fell from ~+1.9
(iterations 5,500-7,600) to ~+0.6 (7,600-9,800). Entropy stable at ~0.44.

**Settings history (lessons):**

| Stretch | Settings | Outcome |
|---|---|---|
| 0-3,511 | 1,024 games x 64 turns, 8,192 decisions per step, lr 5.77e-5 | steady gains (ema_3500 vs ema_2700: 52.8%) |
| 3,511-3,900 | 4,096 games x 16 turns, 3 batches per step (24,576), lr 5e-5 | not measured on its own |
| 3,900-4,600 (abandoned) | + \|A\| capped at the 90th percentile, no rescaling | stalled (ema_4600 vs ema_3500: 51.0%); entropy rose 0.56 -> 0.63 |
| 4,800-10,300 (branched from ema_3900) | cap at the 95th percentile + RMS rescaling | resumed at the original pace; beat the q90 branch at equal training (ema_5500 vs ema_4600: 52.5%) |

Lessons:
1. A cap without rescaling weakens the advantage term relative to the magnet and KL terms. Entropy rises, and learning
   stalls.
2. The cap with rescaling works.
3. Lowering the learning rate per decision was never tested on its own. Any further change must be measured against an
   unchanged control fork.

## 2. Diagnosis: the training signal is buried in noise

Measured on v1's final model:

- **Gradient signal-to-noise:** below 0.026 per gradient step of 24,576 decisions; the true policy gradient was too small to
  resolve. The critical batch size exceeds ~1 million decisions. Steps are almost pure noise; progress comes from averaging
  over many steps and from the EMA.
- **Luck in the advantages** (luck_diagnostics.py, chance events in the next turn's log):

  | \|A\| band | chance events explain (R^2) | luck's direction matches the advantage's sign |
  |---|---|---|
  | top 1% | 0.59 | 97% |
  | top 1-5% | 0.51 | 95% |
  | top 5-25% | 0.30 | 88% |
  | all | 0.16 | 76% |

  Lower bounds: damage rolls and game-ending turns are not seen. The luck share has grown as the model improved; it was
  0.52 / 0.47 for the distilled model.
- **Noise sources in an advantage:**
  1. the dice;
  2. the opponent's hidden team (the value must average over it);
  3. the opponent's simultaneous choice.

  None of these is the player's merit; all three can be removed from the advantage without biasing the policy's learning.
- **Memory and log** (evaluate.py ablations, vs normal v1):

  | Ablation | Score | Points lost | Distilled model |
  |---|---|---|---|
  | no memory | 44.7% | -5.3 | -5.2 |
  | no battle log | 38.5% | -11.5 | -12.3 |
  | neither | 35.4% | -14.6 | -19.2 |

  RL did not increase reliance on memory. That is consistent with gradients truncated at 8-decision chunks: the model never
  learns to store information useful later than that.
- **Temperature:** within ~1.5 points from argmax to 1.25. For play, use t = 0.5 (68.1% against w10000, the best measured).
- **Ladder:** ema_10300 vs ema_1000 / 2000 / 3000 / 3900 / 5500 / 7600 / 9800: 62.6 / 57.7 / 58.8 / 55.5 / 52.5 / 52.4 /
  50.2%. Mostly orderly, with some sideways drift late on: ema_9800 scored 55.3% vs ema_5500 and 51.3% vs ema_7600, while
  ema_10300 scores 52.5% vs both.

## 3. Recommendations

### Tier 1: cut the advantage noise

**A. Privileged critic (a second value head that sees hidden information).**
- **What it sees:** the opponent's true team, and optionally the opponent's chosen action this turn.
- **What it is for:** used only to compute advantages during training. The policy never sees this information; the ordinary
  value head stays for search and evaluation.
- **Why it is unbiased:** the baseline does not depend on the player's own action. As in AlphaStar's value function.
- **What it removes:** noise sources 2 and 3.
- **Needs:** the environment export of the opponent's true state (section 4); a small input encoder plus a head; training on
  the same lambda-return targets; advantages computed from it.
- **Expected gain:** likely the largest single gain.

**B. Dice-free advantages by re-simulation (AIVAT-style).**
- **What it does:** the engine replays each turn with the same two choices under K other dice seeds. The advantage uses the
  average value of the outcomes instead of the one that happened.
- **What it removes:** noise source 1, damage rolls included; the current cap only trims it.
- **Cost:** ~+50-100% compute per decision at K = 4.
- **Needs:** the counterfactual step (section 4).

**G. One-turn lookahead targets (shallow-search imitation).**
- **What it does:** at a sample of decisions (~10%), the engine plays out each of the player's legal actions against the
  opponent's actual choice under a few dice seeds. The value head scores each outcome from the player's own next
  observation, so no hidden information leaks.
- **What that gives:** a value for every option. The policy is trained toward pi_target ∝ pi · exp(Q / eta) with a small KL
  term: a regularized improvement step like Ataraxos's search update.
- **Why the opponent's actual choice is fine:** it is independent of the player's, so averaging over games gives the value
  against the opponent's mixed strategy.
- **Why it is a big signal gain:** the policy learns about all its options at once, with dice averaged and the opponent's
  choice fixed, instead of from one sampled action's noisy advantage.
- **Cost:** at 10% x 9 actions x 2 seeds, ~+35% compute.
- **Needs:** the counterfactual step.

### Tier 2: better representation and memory

**C. Hidden-information prediction heads (belief).**
- **Targets:**
  - which species the opponent's unrevealed Pokemon are (multi-label over species);
  - each revealed opponent Pokemon's full move set (multi-label over moves);
  - optionally: exact HP, sleep counters, substitute.
- **Loss:** binary cross-entropy, weight ~0.1-0.5 (tune), on every decision. Labels are targets only, never inputs.
- **Why:** dense, exact supervision. It trains the memory (the answer at turn 40 needs evidence from turns 3, 12 and 25) and
  becomes the belief model that search needs.
- **Needs:** the same environment export as A.

**H. Predict the opponent's action (no environment work).**
- **Target:** the opponent's actual choice this turn, from the player's observation: a move id if it attacked, a species if
  it switched. Both players' rows are in the buffer; the opponent's slot maps to a move or species through its own row.
- **Why:** dense, exact, and the reasoning a simultaneous-move game needs.
- **Order:** the first thing to build (Python only).

**D. Longer memory span.**
- `--chunk 16 --batch-chunks 512` (same decisions per step; flags only).
- A burn-in (a few decisions without gradient before each chunk, so it starts from a state of the current weights;
  needs code).
- **Check:** rerun the @nomem ablation. A larger drop and a stronger model mean the memory is now used.

**Memory architecture, if D and C show memory matters:**
- several state tokens instead of one;
- a gated (GRU-style) state update;
- attention over a cache of past decisions' summaries (Transformer-XL-style);
- or hand-made history features in the input (switch history, damage dealt and taken, turns since status).

### Tier 3: training settings

**E. Flags, from the forks** (one change each, 1,000 iterations from v1's final state, vs an unchanged control):
- `--lr-scale 1`
- `--filter-quantile 0.75`
- `--value-all`
- `--lambda-value 0.65`
- `--chunk 16 --batch-chunks 512` (to add)

Adopt what beats the control by more than ~1.5 points.

### Later

- **Sparse PUCT search labels** (a search-imitation loss on ~1% of positions), once the belief model (C) can sample the
  opponent's hidden team; plain search over the true team teaches habits that assume hidden knowledge.
- **Search at play time** with the belief model.

### Not recommended

- Mixing whole search-played games into the RL data: breaks the PPO update and biases the value.
- More epochs per iteration: ~+80% compute for gradients from the same samples' noise.
- Further learning-rate cuts without a controlled test.
- A cap without rescaling.

## 4. Infrastructure

| Feature (selfplay/zig/src/env.zig) | Unlocks |
|---|---|
| Export, per decision row, the opponent's true team (species, moves, exact HP, hidden counters) and its chosen action | A, C |
| A counterfactual step: for game g, a joint action and a dice seed -> both players' next observations, without changing the real game | B, G, and any later search |

**Tests:**
- the counterfactual step reproduces the real step exactly under the real seed;
- the exported labels agree with what later gets revealed.

## 5. Measuring

- **Offline signal-to-noise bench, before any RL:**
  - On the same final model and the same games, compute advantages each way: as now; dice-averaged (B); from the
    privileged critic (A) after a short critic-only training with the policy frozen (--value-warmup extended to the new
    heads).
  - Run grad_diagnostics.py on each.
  - The variant that raises the measured signal most goes first.
- **Forks:**
  - one change each, from the same state, 1,000+ iterations;
  - compared head-to-head (4,000 games, ±0.8) against an unchanged control fork from the same state;
  - never several changes at once.
- **Head-to-heads over time** (newest snapshot vs ~1,000 iterations older) as the progress signal. The 30-minute evaluations
  against fixed opponents are only a regression alarm: they saturated early.

## 6. Build order

1. **H:** the opponent-action head (Python only).
2. **The two environment features,** with tests.
3. **A + C**, trained with the policy frozen, from v1's final EMA. Then the offline signal-to-noise comparison.
4. **G** (lookahead targets), then **B** (dice-free advantages) if noise still dominates.
5. **The v2 run:** the winning combination plus the winning flags from E; head-to-head against a control.
6. **Separately:** the memory follow-ups (D), depending on their fork result.

## 7. Implementation (2026-11-25)

All of A, B, C, D, G and H are implemented in `selfplay/py/train_selfplay.py` as options. With none of them, the output is
identical to v1's trainer.

| Item | Flags | Notes |
|---|---|---|
| H opponent action | `--oppact-weight W` (try 0.1) | head on the state token; labels from the opponent's own row (no environment change) |
| C belief | `--belief-weight W` (try 1.0) | heads for the unrevealed species and each revealed Pokemon's move set; mean binary cross-entropy (starts at ~1.4) |
| A privileged critic | `--critic --critic-warmup N` | its own embeddings; reads the value token's output (detached), the opponent's true team and its action this turn; its advantages replace the value head's after N iterations |
| B dice-free advantages | `--dice-k K` | every decision's actual joint choice re-stepped under K seeds; the one-step term uses the mean |
| G lookahead targets | `--look-frac F --look-seeds S --look-eta E --look-weight W` | KL(pi_b * exp(Q / eta) \|\| pi) on the sampled decisions |
| D burn-in | `--burn-in N` | each chunk's start state recomputed from up to N earlier decisions |
| (all) | `--aux-warmup N` | the first N iterations of a process train only the new heads |

Mechanics:
- **New heads** are registered after every v1 module. A v1 checkpoint (or `latest.pt`) loads into the shared part, and its
  optimizer state keeps the shared parameters' moments.
- **Gradient clipping:** the new heads are clipped separately, so their gradients do not shrink the network's own update.
- **Environment** (`selfplay/zig/src/env.zig`): per decision row, the opponent's true team (`priv_ids`, `priv_floats`;
  labels and the critic's input only), and `pkrl_branch`, the counterfactual step.

Tests (all pass):
- `selfplay/py/test_branch.py`: labels consistent with reveals over 147,867 rows; branches reproduce the real step exactly
  with its own dice; real games untouched.
- `selfplay/py/test_v2.py`, on real games with the distilled model:
  - H labels match the opponent's next active Pokemon 100%;
  - C targets are consistent with every reveal;
  - D reproduces the recorded states to fp16 precision;
  - B's correction has mean +0.0003 ± 0.0014 (unbiased) and lowers the advantage variance to 0.70x at K = 4;
  - G's value for the played action agrees with B's at correlation 0.994.

Costs:
- Counterfactual steps run at ~2.6M/s on 8 CPU threads.
- The GPU forward passes they need cost ~+80% per iteration for B at K = 4 and ~+25% for G at 10%.

**Fork tests** (`selfplay/py/fork_tests.py`): each variant continues v1's `latest.pt` for 1,000 iterations, then is checked
and played. Verdicts:
- BROKEN: the run failed; more than 2% of steps not finite; entropy moved more than 40%; or below 45% against the base.
- WARN: below 48.5% against the base.
- OK: otherwise.

Each variant is also played against the control fork. Results go to `WORK/forks.md` (a table) and `WORK/forks.jsonl`.

**Launching the fork tests on the GPU machine:** `nohup selfplay/run_v2_forks.sh > /root/work/v2_forks.log 2>&1 &`. The
current version is described in section 8.

Every v2 fork, the control included, shares v1's final settings plus `--value-all`. That was the one clear win of the v1
flag forks (about 950 iterations each from v1's final state, 4,000 games vs v1's final model):

| Fork | Score |
|---|---|
| control | 50.1% |
| `--lr-scale 1` | 49.4% |
| `--filter-quantile 0.75` | 45.5% (the paper's filter hurts here: the largest advantages are mostly luck) |
| `--value-all` | 54.7% |
| `--lambda-value 0.65` | 51.6% |

## 8. The v2 run (as of 2026-11-25)

**Final recipe (2026-11-25), launched by `selfplay/run_v2.sh`:** v1's final settings plus `--value-all`, `--chunk 16
--batch-chunks 512`, M (`--damage-matrix`) and V (a new 3 x 512 value head, `--new-value-head --value-layers 3`, trained
alone for 30 iterations at 10x the learning rate first: `--value-warmup 30 --warmup-lr-mult 10`), from `selfplay_v1.pt`.
Not in it: K (directly against the control 48.4% +- 0.8), A, B, C, G, H, burn-in. The model has 8,263,939 parameters. The
sections below describe v2's pieces as designed; K and its loss term are not in the final recipe, and V is the new head,
not the residual branch.

### 8.1 Start and settings
| | v1 (final) | v2 |
|---|---|---|
| start | the distilled model, then branched from `ema_3900` | `selfplay/models/selfplay_v1.pt` (v1's final EMA, `ema_10300`), iteration 0, fresh optimizer |
| schedules | from iteration 50 | from iteration 307, where v1's ended (magnet 0.009, the learning rate at its ceiling) |
| games per iteration | 4,096 x 16 turns | same |
| gradient step | 3 batches accumulated, learning rate x0.5 | same |
| advantages | GAE (lambda 0.5), capped at the 95th percentile of abs(A), RMS-rescaled; the top half by abs(A) (and >= 0.01) kept | same |
| value loss on | the kept decisions | **every decision** (`--value-all`) |
| training sequences | 8 decisions (`--chunk 8`, 1,024 per batch) | **16 decisions** (`--chunk 16 --batch-chunks 512`: same decisions per batch) |
| teams | the 807 pool and the 9,368 high-ladder teams, half the games each | open: how to add the 925-team super pool |

### 8.2 The model: inputs, network, outputs
**Inputs** (per decision, one player's view; every one public information):

| Input | v1 | v2 |
|---|---|---|
| board ids (species, statuses, moves of own and revealed opponent Pokemon) | 78 | same |
| board floats (HP, active flags, boosts, PP, field: incl. the active-vs-active damage estimates) | 175 | same |
| **damage matrix (M)** | - | **288 floats**: for own Pokemon i (6) and revealed opponent j (6): the damage of i's 4 moves to j and of j's revealed moves to i, each as a fraction of the defender's max HP (at most 1); 0 where a Pokemon or move is missing, unrevealed or fainted |
| battle log since the player's previous decision | up to 16 events | same |
| recurrent state | width 288 | same |

The damage formula (`rnative.gen1Damage`) is Gen 1's, as Showdown computes it, at the top of the damage roll and without
critical hits. It covers:
- battle stats: boosts, burn halving Attack, paralysis quartering Speed;
- Reflect and Light Screen doubling the defense;
- the /4 scaling of stats of 256 or more, and Explosion halving Defense;
- STAB, per-type effectiveness with its rounding, and immunities;
- the fixed-damage moves, OHKO moves (0 against a faster defender), Dream Eater (0 unless the defender sleeps), and
  multi-hit moves (x2, or x3 for the 2-5-hit moves).

Stats: own Pokemon use their true stats, and the own active its exact battle stats. Opponents use generic stats (DVs 15,
maximum stat experience); the active also gets its boosts, burn and paralysis. In Gen 1 a Pokemon switching in has none
of these drops.

Checked: equal to Showdown's gen1 damage on 20,000 random cases (6,000 kept in `selfplay/py/testdata`). The environment's
hidden-information check covers the matrix.

**Network:** unchanged: 16 tokens (state, log summary, 6 own Pokemon, 6 opponent Pokemon, field, value), 7 transformer
blocks, width 288.
- v2 adds the damage matrix to the Pokemon tokens: own token i += W_own . (row i: 6 opponents x 8 = 48 values); opponent
  token j += W_opp . (column j: 6 own Pokemon x 8 = 48 values). W_own and W_opp are zero-initialized, so v1's outputs are
  unchanged at the start.

**Outputs:**

| Output | From | v1 | v2 | Used in play |
|---|---|---|---|---|
| policy: 9 logits (4 moves, 5 switches) | state token (pointer head) | yes | same | yes |
| value: 3 logits (win, loss, tie) | value token | `LayerNorm -> 256 -> 3` | **v1's head + a residual branch (V)** `LayerNorm -> 512 -> GELU -> 512 -> GELU -> 3`, its last layer zero-initialized | yes |
| next recurrent state | state token | yes | same | yes |
| **cumulants (K)** | value token (not detached: shapes the network) | - | **12 standardized predictions**: the discounted sums (gamma 0.7 and 0.95: ~3 and ~20 decisions) of own HP lost, own faints, own statuses gained, and the same for the opponent (its unrevealed Pokemon counted healthy) | no (training only) |

Parameters: v1 7,635,651. v2 8,154,258: + 28,224 (M), + 412,739 (V), + 77,644 (K).

### 8.3 The loss
Per decision, over training sequences of consecutive decisions of one player, each starting from the recurrent state
recorded while playing:

**v1:**
`L = mean over kept decisions [ PPO-clip(A, 0.2) + 0.1 KL(pi || pi_behavior) + magnet KL(pi || uniform over legal) ]
   + 1.0 mean over kept decisions [ CE(value, outcome target) ]`

Here A are the capped and rescaled advantages and the outcome target is the categorical lambda-return (lambda 0.8).

**v2:**
`L = (the same policy term)
   + 1.0 mean over every decision [ CE(value, outcome target) ]                     (--value-all)
   + 0.5 mean over decisions with a known target [ mean_k (z_k - zhat_k)^2 ]         (K: --cumulant-weight 0.5)`

- z are the standardized cumulant returns: G = c + gamma * G(next decision). At a game's end, G = 0 and the loser's side is
  emptied. At the iteration's end, G is the head's own prediction at the next decision. The mean and scale are fixed from
  the first iteration and saved with the model.
- V changes the value logits, not the loss.
- M adds inputs and no loss term.

**Optimizer:**
- Adam (fused) with the learning-rate schedule, EMA 0.999 of the weights for evaluation.
- Gradient-norm clip 0.267 for v1's parameters. The new parameters (W_own, W_opp, the value branch, the cumulant head) are
  clipped separately at 0.267, so their gradients cannot shrink v1's update.
- With K, `--aux-warmup 10`: for the first 10 iterations only the new parameters train (the policy fixed), from the value
  and cumulant losses, so the randomly initialized cumulant head does not push noise into the network.

### 8.4 The 250-iteration tests
`selfplay/run_v2_forks.sh`: each feature alone on top of v1 + `--value-all` (chunk 8, so that every feature is compared with
the same control), 4,000 games against `selfplay_v1.pt`, +-0.8; a difference of two runs is +-1.1.

| Feature | vs `selfplay_v1.pt` | minus the control | v2 |
|---|---|---|---|
| control (v1 + `--value-all`) | 53.8% | | |
| D `--chunk 16` | 54.3% | +0.5 | **in** |
| A privileged critic | 53.9% | +0.1 | undecided |
| B dice-free advantages | 53.5% | -0.3 (half the speed) | out |
| C belief heads | 53.0% | -0.8 | out |
| D burn-in | 52.7% | -1.1 | out |
| G lookahead targets | 52.2% | -1.6 (entropy up 10%) | out |
| H opponent-action head | 51.8% | -2.0 | out |
| K cumulant heads | pending | | in, pending |
| M damage matrix | pending | | in, pending |
| V bigger value head | pending | | in, pending |

None of the finished ones differs from the control by two standard errors. The dropped features stay in the code behind
their flags, off by default.

### 8.5 Safety
`run_v2_forks.sh` runs these checks before any training, and stops on a failure:
- on every team pool: the environment's hidden-information check (input and damage matrix: 0 changed observations
  allowed), its control (a public change must show in at least 90% of observations), and its determinism check;
- then `test_branch.py` and `test_damage.py`.

### 8.6 Open before the long run
1. The K, M and V results.
2. A (the critic).
3. The team pools.
4. A launch script for the long run (`run_v2_forks.sh` only runs the 250-iteration tests).
