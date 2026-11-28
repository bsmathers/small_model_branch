# Luck-induced bias audit — 2026-11-28

## Resolution of the engine-state leak (later on 2026-11-28)

Fixed in `selfplay/zig/src/env.zig`, not in Python:

- **Public tick counts.** A chance-interface tracker (`DurationTicks`) runs on every real and branched step. Each new
  draw of a duration (`observe(field, holder, ...)`: a start, Thrash's confusion overwrite, a clear by Haze or a switch)
  restarts its count; each tick (`.continuing`) adds one; `.ended` clears it. These events are all in the public log,
  so the count is public information, and same-turn ticks (put to sleep, then trying to move that turn) are counted.
  An earlier version compared the state before and after a step and missed those; the real-game test caught it.
- **Resampling, both sides.** In a determinized branch every hidden duration is redrawn from the engine's own prior
  (`Rolls` in `gen1/mechanics.zig`, Showdown mode) conditioned on its count: sleep 1-7, confusion 2-5, Thrash/Bide 2-3,
  Disable 1-8 (uniform), partial trapping n in {2,2,2,3,3,3,4,5} stored as n - 1. A duration still running after k
  ticks has d - k left, at least 1 (binding: 0 is possible only at a mid-turn replacement, since the engine clears it
  at the end of the turn). Rest's known two-turn sleep is kept. The true counters are never read.
- **Evidence.** 20/20 native contracts. `test_duration_posterior.py`: 30,000 real games, each distinct running
  duration's true remaining counter given its tick count compared with the posterior (sleep k = 0..6, confusion
  k = 0..3, Thrash/Bide, binding k = 0..2: every chi-square within its bound; zero states impossible under the
  posterior; Disable does not occur in these team pools). The repository's determinization leak check (0 of 147,817
  determinized sides differ), exact real-dice branch replay and the luck-correction re-run checks still pass.
- **Not covered:** the cold-start opponent model, finite hidden-world samples and the critic's accuracy (below).

## Remaining luck bias in the search labels, and the default

Nash mode fits the opponent to the fitting dice (finding 2); crossfit Q from independent dice then values our actions
against a strategy tuned to that noise. This is a finite-sample bias that more dice reduce but do not remove.
Expectimax keeps the opponent at its prior q0, so the crossfit Q = mean_w M_B,w q0_w is an exactly unbiased estimate of
each own action's value under the sampled worlds, and the crossfit loss's raw gradient is unbiased (finding 3).
`exit_train.py` therefore defaults to `--mode expectimax`.


## Original finding: the engine-state leak (fixed: see the resolution above; kept as found)

The conditional guarantees below were too narrow to establish a fair-information
teacher. Fresh RNG does not resample random outcomes already stored in game state.
`branchOne` copies the real battle, then `determinize` changes only the opponent's
side. Our own hidden sleep counter survives. The engine decrements that counter
directly before moving; the wake-up check does not draw fresh RNG.

The native regression constructs two roots differing only in our hidden sleep
counter (1 versus 2). Board inputs and damage features are equal. Across 32 fresh
dice **and** determinization seeds per root, the first root wakes 32/32 times and
the second 0/32. Thus both fitting and validation can condition on information the
player lacks. `test_hidden_sleep.py` builds this check against current engine source
and intentionally fails until that invariance is repaired.

This is not repaired in the Python search. The engine must model unobserved
durations from the player's public history on both sides. Blindly resetting a
sleep timer uniformly at every root is also incorrect after observed sleep turns.
The new concrete suite also confirms confusion-counter leakage for both players,
and failure to condition opponent sleep on six observed continuation turns.
See `CORRECTNESS_TESTS.md` for all 20 native contracts (then 13 passed, 7 failed; now 20 pass). The other
stored random durations were audited and fixed with them (Thrash, Bide, binding, Disable). The
existing cold-start opponent and imperfect-information approximations remain too.
Do not interpret the earlier passing Python tests as validation of this boundary.

A separate, local fix removes the `-1e4` illegal-action sentinel from the ExIt
loss. That sentinel could give illegal actions probability when legal logits were
shifted below it. The loss now normalizes with illegal logits at `-inf`, then zeros
illegal log terms to avoid `0 * -inf`. A regression verifies loss and gradient
invariance under a common shift of the legal logits. No search/training algorithm
or new runtime option was added in this further review.

The initial prototype's mechanical tests passed, but they did not establish
statistical correctness. A small solver gap certifies a sampled matrix game, not
the expected Pokémon game. The following problems were reproduced and addressed
where possible inside `chatgpt/`.

## Findings

1. **Fit-sample gains were optimistic diagnostics.** The selected policy and
   `fixed_opponent_gain` used the same payoff samples. Maximizing a noisy estimate
   can select lucky actions; minimizing over opponent replies can select unlucky
   replies. A scalar gain from those samples is not an independent improvement
   estimate. The original default had no fresh-dice check.

2. **Noisy Nash targets can have a systematic preference even with unbiased cells.**
   An exhaustive test uses two equally likely matrices:

   ```text
       opponent 0  opponent 1           opponent 0  opponent 1
   safe      0           0         safe      0           0
   risky   +0.5        -0.5         risky   -0.5        +0.5
   ```

   Their expectation is the zero matrix, whose KL-regularized equilibrium with
   uniform priors is uniform. With tau=0.1, solving either sampled matrix gives
   the risky action approximately **9.74%**, instead of 50%. The opponent adapts
   to the realized sample. Reverse-KL imitation of these sampled Nash policies
   inherits that distortion. This is a test of an actual statistical failure,
   not an assertion that Pokémon has these particular payoffs.

3. **Expectimax needs a more nuanced diagnosis.** A safe action pays zero. A
   gamble pays +1/3 with probability 3/4 and -1 with probability 1/4, also mean
   zero. A single-sample softmax teacher with tau=0.1 and uniform prior gives the
   gamble **72.42% on average**. Forward-KL distillation inherits this preference.
   However, unclipped reverse-KL expectimax has a useful cancellation:

   ```text
   teacher = softmax(log(p0) + Q_hat/tau)
   KL(student || teacher)
     = KL(student || p0) - student·Q_hat/tau + log Z(Q_hat)
   ```

   The last term has no student gradient. For a fixed student independent of
   unbiased Q_hat, the raw gradient is unbiased for the expected-Q objective.
   This does NOT automatically extend to Nash, where Q_hat=M_hat*y(M_hat), or to
   probability floors/underflow, repeated fitting to the same noise, adaptive
   filtering, clipping, or nonlinear optimizer updates. Tests cover both the
   forward-KL distortion and reverse-KL cancellation.

4. **The RNG seed sampler used only positive 62-bit seeds.** The simulator's
   Showdown PRNG takes a raw 64-bit state. The code now draws all 64 bits uniformly,
   rejecting zero only because that value means “reuse the live battle RNG.”
   Signed int64 transport preserves the bits through ctypes into Zig's uint64.
   The previous restricted seed support was unnecessary; this audit does not
   claim a measured material win-rate effect from it.

5. **Common RNG does not guarantee variance reduction.** Each cell has the
   correct sampled marginal under the simulator/belief model, but action paths
   consume RNG differently. Common seeds can create favorable or unfavorable
   covariance. The independent gain SE now measures the paired payoff difference
   per dice draw, preserving this covariance instead of summing cell variances.

6. **Long-log evaluation differed from training.** Collection/training and leaf
   inference trimmed to the latest 16 public events, but root/standard evaluation
   could consume all 32. The prototype now uses the same trimmed policy wrapper
   for search roots and both plain evaluation players. A >16-event regression
   test checks agreement with collection. No core evaluator was modified.

## Changes

- Search draws separate fitting and validation dice. The policy and label mask
  are fixed before validation. `validation_gain` evaluates its change against
  the fixed opponent prior; `validation_value` evaluates the fitted strategy pair.
  These estimates are conditional on the fitting worlds/strategies. Validation
  is not used to accept only positive targets. With K=1, a chance SE is unavailable.
- ExIt now defaults to `--policy-objective crossfit`. The opponent is fitted on
  matrix A; own-action Q vectors are computed from independent matrix B in the
  same worlds: `Q_B = mean_w M_B,w * y_A,w`. The loss is
  `KL(student||p0) - (student-p0)·Q_B/tau`, plus the existing anchors. It stays
  linear in noisy Q, avoids target-probability underflow, and is conditionally
  unbiased in the raw gradient with respect to B. It is not an unbiased estimator
  of the exact expected-game Nash policy: y_A still contains opponent estimation
  error, and finite hidden worlds remain approximate.
- The direct imitation objective is retained explicitly as `distill`. Old
  datasets cannot silently masquerade as crossfit data; independent Q targets
  require new v2 collection. Positive tau and validation samples are required
  for crossfit. Stored `policy_loss` can be negative and is not a KL distance.
- `luck_probe.py` evaluates frozen-root policies on independent dice and on
  independent worlds. World checks use q0 within each evaluation world, so they
  never equate different sampled opponent moves with the same slot number. This
  diagnostic uses learned leaf values, not completed-game outcomes.

## Checks and limits

Numerical tests cover the exact counterexamples above, paired covariance,
linearity of the crossfit gradient, small-tau numerical stability, full-width
seed bits, KL best responses, legal masks, solver gaps and world-specific slots.
Real-simulator tests cover full action coverage, independent validation counts,
branch-batch invariance, signed-seed execution, untouched live games, root-policy
independence from validation, terminal perspectives, recurrent replay and training.

The original perspective signs, terminal handling, full legal action coverage,
scratch-buffer copying, and recurrent replay passed these checks. This does not
constitute exhaustive engine verification or GPU validation.

Remaining limitations matter:

- Independent dice cannot repair a biased critic, cold-start opponent memory,
  an inaccurate team posterior, or determinizer fallbacks. The engine's existing
  determinization leak check is narrower than full-history information isolation.
- Per-world opponent best responses approximate an imperfect-information game;
  they can condition on more information than a real opponent has. Increasing
  chance samples does not repair that approximation.
- Acting still uses a finite-sample solved policy. Crossfit changes training and
  makes evaluation honest; it does not make search actions noise-free.
- Reusing a finite corpus for many epochs can overfit its remaining noise.
  Gradient clipping and Adam are nonlinear; only the stated raw-gradient
  conditional expectation has the cancellation property.
- A per-root chance SE is not an error bound for the critic or hidden-world
  approximation. Rare events can be missed entirely at small K. Do not gate
  targets on a small estimated SE or a positive held-out gain without accounting
  for the resulting selection.
- The existing simulator maps branch-update errors to draws. The Python API has
  no per-branch flag to distinguish these. This wrapper does not fix that engine
  behavior.

The general selection/evaluation distinction is also discussed in
[Double Q-learning](https://proceedings.neurips.cc/paper_files/paper/2010/hash/091d584fced301b442654dd8c23b3fc9-Abstract.html).
The conditional-gradient calculations and counterexamples above are specific to
this implementation; they are not claims of a Double-Q convergence guarantee.
