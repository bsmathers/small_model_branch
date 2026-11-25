# Ataraxos-style self-play: future work (v2)

Context (2026-11-25): run v1 is `selfplay/py/train_selfplay.py`. It started from `selfplay/models/distill_7.5m_10k.pt` (the
stage-1 distillation of Exeggcute, 7.6M parameters, 45.2% against weights_10000) and runs on one RTX 5070 Ti (vast.ai,
~$0.19/h): 1024 games x 64 turns per iteration, ~27k decisions/s, GPU ~98% busy, ~$2 per billion decisions.
- First results: see section 0.
- Plan: let v1 run until its evaluations flatten, then use its final model as v2's starting point. If v2's
  architecture changes, distil the final model into the new architecture first (section 4).

## 0. Monitoring v1 while it runs

**Where things are** (on the GPU machine):
- the iteration log: `tail -f /root/work/selfplay/train.log` (or `run/log.txt`);
- the evaluations: `grep eval /root/work/selfplay/run/log.txt`, also kept in `run/eval.jsonl`;
- the checkpoints: `run/latest.pt` (resumable, every 5 minutes), `run/ema_<iteration>.pt` (every 100 iterations).

**Stopping and resuming:** `pkill -f train_selfplay.py` saves `latest.pt` first. Running the same command again resumes from
it, including on another machine after copying `run/`.

**Evaluations so far** (1,000 paired games each, the same team pairs every time, ±1.5):

| Time | Iteration | Decisions | vs w10000 | vs init |
|---|---|---|---|---|
| 00:51 | 0 | 0 | 47.7% | 49.5% |
| 01:22 | 383 | ~48M | 56.2% | 52.5% |
| 01:52 | 771 | ~96M | 57.9% | 55.0% |

**Timing and cost:**
- ~4.66 s per iteration (~124.5k decisions; 17 gradient steps), evaluations included.
- 10,000 iterations (~1.25B decisions) take ~12.9 h in total, ~$2.43 at $0.188/h; disk is included in that price, plus
  ~$0.50-1 once for the setup downloads.
- The v1 host's listing ends ~8 days after the start (around 2026-12-03): copy `run/latest.pt` off the machine before then.

**What healthy looks like in each iteration line:**

| Field | Healthy | Warning sign | What to do |
|---|---|---|---|
| `KL(iter)` | ~0.005-0.02 (target 0.01) | far above 0.02 for many iterations | the adaptive multiplier should lower `lr (x...)`; if it doesn't, stop and look |
| `clip` | ~5-12% | above ~25% | updates too large: lower the learning rate |
| `entropy` | stable or slowly drifting (~0.65-0.75 so far) | falling fast toward 0 (collapse), or climbing past ~1.0 while scores fall (too random) | collapse: raise the magnet; too random: lower it (both at a restart) |
| `loss` | flat around ~0.62-0.64; not a progress measure (mostly the value term's irreducible noise) | `nan`, or a sudden jump | check for `skipped`; stop if it persists |
| `skipped ... not finite` | absent | present | a few: harmless (those steps are skipped); repeated: the run stops itself after 3 dead iterations, and `latest.pt` keeps the last good state |
| decisions/s | ~26-27k | well below | check `GPU busy` and `other` (time outside acting and training) |
| `GPU busy` | ~95-99% | below ~80% for acting | game stepping is the bottleneck: `--lanes 3` or more CPU cores |
| `rows with non-finite outputs`, `engine errors` | absent or near 0 | growing steadily | stop and look |
| `P1` | ~0.47-0.53 | consistently far from 0.5 | a side bias in the environment: look |

**What healthy looks like in the evaluations** (every 30 minutes; the scores that matter):
- **vs init** rises above 50% and keeps rising: self-play is improving the model.
- **vs w10000** holds or rises. A fall over 2-3 evaluations *while vs init keeps rising* means over-specialising to its own
  play: add outside opponents to the evaluations, and consider past-snapshot opponents (3.2).
- **Both flat** for several hours: v1 has converged at this setup. Stop it (`pkill`, it saves) and move to section 6.
- Steps of 1-2 points between evaluations are fairly reliable (the same team pairs every time); single evaluations are
  ±1.5.

## 1. Clear wins: just do them

- **Stricter advantage filter.** `--filter-quantile 0.75`, the paper's value (v1 uses 0.5). The paper's ablation shows
  filtering improves sample efficiency and keeps entropy under control. In our setup it doesn't save compute: recurrent
  chunks process every decision anyway.
- **EMA over a comparable number of decisions.** `--ema 0.9997`. v1's 0.999 per step at 8,192 decisions per step averages
  over ~8M decisions; Ataraxos's averages over ~25M (24,576 per step).
- **Argmax evaluation** (`--eval-temperature 0`) alongside temperature 1: play strength is what matters.
- **More evaluation opponents:**
  - past snapshots of the run (`ema_*.pt`), to catch cycling (beating its old self while getting worse against others);
  - TaurosV0;
  - the PUCT search bot.
- **Better logging:** gradient norm, value calibration, and entropy by decision type (moves vs switches). These show *why* a
  run stalls.
- **Automatic off-machine backups** of `latest.pt` and the snapshots (e.g. to a Hugging Face repo). vast hosts end
  listings (8 days on the v1 host) or fail.

## 2. Worth testing: likely helpful, not certain

1. **Predict the opponent's hidden team as an extra output** (an auxiliary head over the unrevealed species and moves).
   - The environment knows the opponent's full team; the model never sees it. Predicting it is a dense, low-noise signal,
     unlike the very noisy win/loss outcome.
   - The same head is the belief model that search needs (section 3).
   - Expected to help most during training.
   - Needs the environment (`selfplay/zig/src/env.zig`) to export the hidden-team labels.
2. **Ease the truncation of the recurrent memory** (see the appendix): longer chunks (`--chunk 16`), and/or a short burn-in
   before each chunk (a few decisions without gradient, so its starting state comes from the current weights). Only worth it
   if the memory turns out to matter; test that first.
3. **Reduce value noise.** Pokémon's dice make outcome targets much noisier than Stratego's. Try:
   - a value-target lambda of 0.6–0.7 (v1: 0.8);
   - a value loss on every decision (`--value-all`; cheap, since every decision is computed anyway).

   Settle each with a short test run.
4. **More games per iteration** (2,048 instead of 1,024). More independent games per batch means less correlated gradients,
   for about 8% slower acting.

## 3. Large projects

1. **Search at play time** (Ataraxos's other major component):
   - a belief model to sample the opponent's hidden team (item 2.1);
   - plus PUCT with this network's policy and value (port the duel/ PUCT harness from the 1.3M model to the self-play model).

   Likely the biggest gain in playing strength; no change to training.
2. **Self-play against a small share of past snapshots** (~10% of games). The paper doesn't do this, but Pokémon matchups are
   more rock-paper-scissors than Stratego. Only if the past-snapshot evaluations show cycling.
3. **Search labels as a sparse imitation loss** (a mild form of expert iteration).
   - **How:** run the search (PUCT with the current network, and the belief model of 2.1 to sample the opponent's hidden
     team) at a sparse sample of positions from the ordinary self-play games: ~1 decision in 100, a few hundred simulations.
     Add a small loss term: KL(search distribution || policy) at those positions. The RL data stays purely policy-vs-policy.
   - **Cost:** roughly 2x the compute. The labelling can run asynchronously on a separate cheap machine; it needs only the
     positions and a network snapshot.
   - **Not this:** mixing whole search-played games into the RL data. That breaks the PPO update (search-chosen moves give
     meaningless importance ratios), biases the value head (its lambda-returns would mix a stronger player's outcomes into
     the policy's values), and costs ~150x the compute at 10% of decisions with 1,500 evaluations each.
   - **First check:** how much stronger is search with this network than the network alone (experiment 6.1.6)? If only a few
     points, the labels add little.
   - **Caveat:** plain PUCT over sampled opponent teams can teach habits that assume knowledge of the hidden team
     ("strategy fusion"). The belief model reduces this.

## 4. The architecture decision, from v1's learning curve

Speed is the main constraint: each decision of the 7.6M model costs ~6.6x the 1.3M model's.

| What v1 shows | v2 architecture |
|---|---|
| keeps improving steadily for days | size isn't the limit: keep it, or go larger |
| flattens early, while scores against fixed opponents still rise slowly | capacity-limited: a larger model, distilled from v1 |
| flattens early, and lower-level checks (loss, calibration) look saturated | compute-limited: a smaller, faster model (e.g. width 256, 5 layers, or a lighter battle-log reader, which is ~16% of each step), distilled from v1 and trained on more games |

**Distilling v1's final model into a new architecture:**
1. Play self-play games with the final model.
2. Train the new model on those positions to match its policy (KL) and value, like stage 1 but on self-play data.

A few hours on a cheap card; the new model starts at v1's strength without repeating RL.

## 5. Differences from Ataraxos in v1 (for reference; the experiments are in section 6)

Checks: the core algorithm matches the paper. The advantage and value targets were verified exactly against a brute-force
implementation (300 random cases).

1. **Iterations 40x smaller.** v1: ~125k decisions and 17 gradient steps; Ataraxos: ~5M and ~200.
   - v1 is more on-policy.
   - The schedules count decisions, so they're unaffected.
2. **The adaptive learning-rate multiplier** (aims at 0.01 KL per iteration, only ever lowers the rate) has stayed at x1.00:
   the paper's schedule alone sets the rate.
3. **The EMA averages over ~3x fewer decisions** (1.).
4. **Recurrent memory with gradients truncated at 8-decision chunks;** chunk start states come from the weights that played
   the data (Ataraxos: no carried state).
5. **Slight rounding differences between acting and training:**
   - the state and observation floats are stored in fp16; acting used fp32 floats and bf16 arithmetic;
   - so the logged KL(step) and clip include a small noise floor.
6. **Forced decisions (one legal option) are never trained;** they still take part in the target chain.
7. **The magnet is uniform over the up-to-9 legal slots** (Ataraxos: uniform over pieces, then over that piece's moves).
   The literal analogue, uniform over the six Pokémon and then their actions, would pull far harder toward switching.
8. **Games cut off at 1,000 turns and engine errors count as ties** (Ataraxos: 4,000 moves = draw). Both very rare.
9. **A small blind spot at iteration boundaries:** when a player has no decision at the bootstrap step, that player's last
   decision gets zero advantage and its own prediction as target (estimated <0.1% of decisions).
10. **Not verified against the paper:** Adam's betas and eps (v1: PyTorch defaults 0.9, 0.999, 1e-8), and advantage
    normalization (v1: none).
11. **Not ported:** the setup network (our teams come from pools: duel/teamset 807 + hl_05_26 9,368, half each), the belief
    network, and test-time search.

## 6. Experiments after v1: which ideas help

### 6.1 Diagnostics on v1's final model (no training; minutes to a few hours each)

1. **Memory ablation.** Evaluate with the recurrent state zeroed at every decision vs normal. A small drop means the memory
   does little: skip longer chunks and burn-in (2.2), and consider a feed-forward v2. A large drop means the memory matters:
   try 2.2.
2. **Battle-log ablation.** Evaluate with the log events emptied. A small drop means a lighter log reader is safe (section
   4); a large drop means keep it, or strengthen it.
3. **Argmax vs temperature 1.** Gives the real play strength, and which mode to use at play time.
4. **Cycling check.** A round robin between v1's snapshots (`ema_*.pt`, e.g. every 1,000 iterations) plus w10000 and
   TaurosV0. Strength that is non-transitive (A beats B, B beats C, C beats A) points to past-snapshot opponents (3.2).
5. **Value calibration.** Predicted P(win) vs actual outcome, in bins and by game phase. Poor calibration, especially early
   in games, points to value-noise work (2.3).
6. **Search gain.** PUCT with v1's model vs v1's model alone, at several budgets (e.g. 32, 200, 1,500 evaluations per turn).
   Decides 3.1 and 3.3.
7. **Hidden-team probe.** Train a small probe on the frozen network's state to predict the opponent's unrevealed species
   and moves. If the probe does poorly, the network isn't inferring the hidden team, and the auxiliary head (2.1) has the
   most room to help.
8. **Capacity test.** Distil v1's final model into smaller models (e.g. ~2M and ~4M parameters) on its own self-play
   positions, then evaluate them against v1:
   - if they match it: compute-limited; v2 smaller and faster;
   - if they fall short: capacity matters; keep the size, or go larger.

   This is the main input to section 4.
9. **External strength.** Against TaurosV0, the PUCT bot and Exeggcute: the opponents that matter beyond self-play.

### 6.2 Short RL comparisons (forks of one v1 checkpoint)

- **Setup:** fork the same late v1 checkpoint into short runs with one change each, e.g. 200M decisions (~2 hours, ~$0.40
  per fork on the 5070 Ti). Compare at equal decisions against a fixed panel: v1's final model, w10000, TaurosV0. Use the
  same paired evaluation seeds, and 2,000-4,000 games per comparison, enough to see ~2-point differences.
- **Arms:**
  - baseline (an unchanged continuation, for the noise level);
  - `--filter-quantile 0.75` (1.);
  - value lambda 0.65, and `--value-all` (2.3);
  - `--chunk 16` and/or a burn-in (2.2; only if 6.1.1 shows the memory matters);
  - 2,048 games per iteration (2.4);
  - the hidden-team head (2.1; needs the environment change);
  - search labels (3.3; only if 6.1.6 shows a large search gain).
- **Caveats:**
  - Short forks measure short-term effects. Anything that acts late in a run (the EMA, the learning-rate decay) needs a
    longer test or has to be judged by reasoning.
  - Two seeds per arm, or the baseline's spread, tell real effects from noise.

## Appendix: truncation of the recurrent memory

**While playing,** the model carries a recurrent state through the whole game. At each decision it reads the board, the log
events since its last decision and that state, and writes a new state.

**While training,** decisions are cut into chunks of 8 consecutive decisions of one player. Each chunk starts from the state
recorded during play, as a fixed input. Gradients flow within the chunk but not back past its start (truncated
backpropagation through time).

**What that limits:** the model learns to *use* whatever is in its state. But *what it writes* into the state is trained only
by losses up to 8 decisions later.
- Example: Self-Destruct revealed at turn 3 and relevant only at turn 40. Storing it is learned only if it's also useful
  within the next 8 decisions.
- Second effect: each chunk's starting state was computed by weights up to ~17 gradient steps old.

**Why it may matter less than it sounds:** the board input already holds most long-lived facts: the opponent's revealed
Pokémon and moves, status and HP. The memory is needed for subtler things: hints from damage amounts about the opponent's
set, their habits, the order of earlier switches.

**Test before changing anything:** zero the recurrent state during evaluation (or look at late-game play) and see how much
the scores drop. If it barely hurts, the memory isn't doing much and longer chunks won't help.
