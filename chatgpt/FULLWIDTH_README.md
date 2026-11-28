# Full-width one-ply search and Expert Iteration

**Engine information-state fix (2026-11-28).** The branch simulator used to keep the real hidden random durations:
our own sleep counter, both sides' confusion, and an opponent sleep counter resampled without regard to the turns
already slept. `selfplay/zig/src/env.zig` now keeps a public tick count of every hidden duration (from the engine's
chance interface: each draw and each tick, in order) and, in every determinized branch, resamples **every** hidden
duration on **both** sides (sleep, confusion, Thrash/Petal Dance, Bide, partial trapping, Disable) from the engine's
own prior conditioned on that count; Rest's known sleep is kept. Checks: all 20 native contracts pass
(`test_engine_contracts.py`), and in 30,000 real random-action games the true remaining durations given their tick
counts follow exactly the resampled posterior (`test_duration_posterior.py`: chi-square within bounds for every
duration and count, no impossible state). The existing determinization leak check and exact real-dice branch replay
still pass. See `LUCK_AUDIT.md`.

**ExIt defaults:** `exit_train.py` defaults to `--mode expectimax` (an exactly unbiased crossfit Q; Nash's fitted
opponent is not, see the audit) and `--lr 1e-6` (larger rates raised the training objective on small corpora).

This is a separate prototype under `chatgpt/`; it does not modify PPO or the simulator.
It uses your existing model checkpoints, feature tables, team pools, and built
`libpkrl`. Dependencies are the same PyTorch/Numpy installation as self-play.
Run commands from the repository root on the GPU machine. Use a frozen checkpoint
copy, not a `latest.pt` that another process is replacing.

Files:

- `fullwidth_search.py`: complete legal joint-action search and paired search-vs-policy evaluation.
- `matrix_game.py`: KL-regularized simultaneous-game solver, and fixed-opponent expectimax.
- `exit_train.py`: collect expert labels, distill the recurrent policy, evaluate without search.
- `luck_probe.py`: repeat frozen-root searches with independent dice/world validation.
- `test_fullwidth.py`: numerical tests and optional real-simulator/training checks.

## Start with the teacher

First test whether search can improve the parent. A short operational check:

```bash
python chatgpt/fullwidth_search.py /path/to/frozen.pt \
  --out runs/fullwidth_smoke.json --games 32 --match-batch 8 \
  --worlds 2 --chance-samples 2 --tau 0.1 --threads 8
```

This small sample is for speed, memory use, and action validity, not a strength claim.
Then compare these two teachers on the same frozen checkpoint and evaluation seed:

```bash
python chatgpt/fullwidth_search.py /path/to/frozen.pt \
  --out runs/fullwidth_nash.json --games 400 --match-batch 16 \
  --mode nash --solver mirror --worlds 4 --chance-samples 4 --tau 0.1

python chatgpt/fullwidth_search.py /path/to/frozen.pt \
  --out runs/fullwidth_expectimax.json --games 400 --match-batch 16 \
  --mode expectimax --worlds 4 --chance-samples 4 --tau 0.1
```

Neither is assumed superior. Expectimax exploits the estimated opponent policy;
Nash optimizes against an opponent allowed to depart from that policy at a KL cost.
Both rely on the same learned leaf value. An inaccurate critic or belief model can
make either teacher worse than the parent. Try `--tau 0.03`, `0.1`, `0.3` on a pilot
budget; confirm the selected setting with fresh evaluation seeds. Increase chance
samples/worlds to check stability before making many training labels.

Evaluation reports score including half credit for draws, pair-level standard error
(the displayed ± is **one SE**), cutoffs, invalid actions, solver gaps, KL movement,
branch counts, and timings. `fixed_gain_sum` is a fit-sample diagnostic;
`validation_gain_sum` uses independent dice and must be divided by
`validation_positions` for a per-root mean. Neither measures actual win-rate gain. Games are rounded up to multiples of four. A rough 95%
interval is score ± 1.96 SE, with the usual small-sample limitations. A small apparent
gain in 400 games can easily remain unresolved. Cross-check a frozen opponent panel
before declaring a general improvement; beating the parent alone is not sufficient.

Common controls:

- `--weights ema` (default, falls back to live if absent), or `--weights live`.
- `--tables PATH --teams-a PATH --teams-b PATH --share-a 0.7` to override checkpoint paths.
- `--branch-batch 256` reduces leaf inference memory; `--position-batch 4` reduces root work.
- `--device cpu --threads 2` for local checks.
- `--validation-samples 4` is now the default: extra independent dice for audit/ExIt.
  Use `0` for acting-only speed comparisons; crossfit ExIt requires at least one.
- `--solver rmplus --tau 0 --tau-opp 0 --solver-iters 4096` for unregularized normal-form RM+.
- `--solver rmplus --tau 0.1 --solver-iters 4096` for the regularized RM+ variant.
- `--two-sided` averages own value and negative hypothetical-opponent value when both are available;
  otherwise the default prefers our own recurrent value, using the opponent only if our side cannot act.

## What “full width” and “expectation” mean here

For every sampled hidden world, **all legal own × opponent action pairs** are
evaluated: at most 9×9, with no top-k pruning. Each pair receives K independently
seeded chance samples. Same dice seeds are used across action pairs within a world
to reduce noise in comparisons. Different action paths may consume RNG differently;
this is not an exact coupling of individual game events.

The current Python simulator API samples RNG outcomes. Consequently this is
**Monte Carlo chance expectation, not exact enumeration of all damage, accuracy,
crit, status, and speed-tie outcomes**. Full width refers to actions. Per-cell
`chance_se` is available from the Python search API when K>1; it describes chance
uncertainty within a fixed hidden world, not belief uncertainty or critic error.
K=1 returns NaN for this unavailable standard error.

Work per searched position is approximately
`legal_own * legal_opp * worlds * (K + validation_samples)` leaf evaluations, plus
hypothetical-opponent roots and fallback leaves. Defaults 4 worlds × (4 fitting +
4 validation dice) mean at most 2,592 primary branches per position. Validation
does not change the chosen policy or label-acceptance gate at that root.
One ply means one simulator transition; that can end at a forced replacement
decision rather than after a complete ordinary turn.

## Simultaneous-game objective

For sampled worlds w with weights b(w), payoff matrices M_w, parent root policy p0,
and hypothetical-opponent priors q0_w, solve:

```text
max_x min_{y_w}  Σ_w b(w) xᵀ M_w y_w
                - tau KL(x || p0)
                + tau_opp Σ_w b(w) KL(y_w || q0_w)
```

The payoff is `P(win) - P(loss)`, with exact signed outcomes for terminal branches.
There is **no per-position min-max normalization** that would turn tiny noisy value
differences into large targets. Priors get a small uniform legal-action mixture
(`--prior-mix 0.0001`) to keep actions accessible. Tau is measured on the raw payoff
scale. With one world this is an ordinary regularized ≤9×9 zero-sum game.

Our policy x is shared across worlds. Each world has its own opponent policy and
legal slot mapping: opponent move slot 1 can refer to different moves in different
sampled teams. Averaging these columns into one matrix would conflate different
actions. This implementation preserves them and solves for a shared own policy.

The default `mirror` solver uses an extragradient/mirror-prox update with a KL
proximal term. `rmplus` uses positive cumulative regrets and linear strategy
averaging. At tau=0 it is normal-form Regret Matching+, the single-information-set
analogue of CFR+. With positive tau it applies regret matching to linearized
regularized utilities, with a tiny support floor to keep log gradients finite.
It is not a full extensive-form CFR traversal. Mirror-prox is the default because
the entropy-regularized saddle point can be solved directly and checked reliably.

Both report the **regularized best-response gap** of the returned strategies in
the sampled root game. Above `--max-gap 0.01`, acting falls back to the parent prior
and ExIt discards the label. `--solver-tolerance` controls early stopping. A low
solver gap establishes neither accurate payoffs nor low exploitability in Pokémon.

`--mode expectimax` fixes each opponent strategy to q0_w and uses the closed-form
KL best response `softmax(log(p0) + Q/tau)`. At tau=0 it selects maximum-Q actions,
splitting exact ties. Its solver gap is zero because this subproblem is exact.

## Information and recurrent-state approximations

Every world is sampled with the repository's existing determinizer from our side's
information, using a fresh nonzero seed. Branches use fresh nonzero dice seeds;
they do not reuse the real battle's hidden RNG state. Whole-team sampling is on
by default (`--no-whole-teams` disables it). The code never reads the live
opponent's policy, observation row, private labels, or recurrent memory.

Hypothetical opponent priors are cold-start predictions on their sampled board,
using our public event window with actor/target sides reversed. This is an
approximation: we do not reconstruct their private recurrent history, and their
actual last-decision event window can differ. Our leaf value uses our genuine
root recurrent state. Opponent leaf fallback uses that hypothetical root state.

This is a determinization-based local game, **not a proven solution of the full
imperfect-information game**. Opponent best responses are conditioned on the
sampled world and the payoff matrix built from our actual hand; this can be too
pessimistic because their real information is more limited. The existing
determinizer also has fallback behavior when a public history has no matching pool
set; search inherits that behavior. Its engine currently maps caught branch-update
errors to ties without a separate per-branch error flag. No Python wrapper can
distinguish those from legitimate terminal draws.

## Run one ExIt round

After establishing that a teacher is useful, use its search settings here:

```bash
python chatgpt/exit_train.py /path/to/frozen.pt \
  --out runs/exit_fullwidth_01 \
  --rounds 1 --games 32 --collect-steps 128 \
  --search-fraction 0.1 --max-labels-per-step 16 \
  --worlds 4 --chance-samples 4 --tau 0.1 \
  --epochs 2 --lr 1e-5 --row-batch 16 --chunk 16 --eval-games 400
```

The default is deliberately a bounded prototype, not a long training run. `--games`
counts concurrent slots; finished battles reset. `--collect-steps` limits environment
steps. The fraction and cap limit how often full search runs. Default rollout
actions use the expert on selected decisions and the parent elsewhere, for both
sides. `--student-rollouts` uses the parent everywhere and only records expert labels.

Training now defaults to `--policy-objective crossfit`: fit opponent strategies on
one dice set, freeze them, and estimate each own action's Q with independent dice
in the same hidden worlds. The policy loss is
`KL(student || search_prior) - (student-search_prior)·Q_independent/tau`.
It is linear in Q, equivalent up to a constant to reverse KL against a Boltzmann
best response, and avoids exponentiating/clamping tiny target probabilities.
There is also a weak parent-policy anchor and parent-value distillation.

This removes same-dice fitting/evaluation dependence in the raw policy gradient
conditional on the sampled worlds, fitted opponent, and fixed student. It does
not make the finite-sample Nash strategy, belief approximation, optimizer update,
or repeated-epoch learning unbiased. Negative held-out gains remain in the data;
we do not select labels for having a lucky positive validation gain.

Legacy imitation remains available as `--policy-objective distill`; then
`--kl-direction reverse` or `forward` selects the KL direction. Defaults are
conservative starting settings, not tuned parameters. There is no PPO update or
on-policy advantage claim. Value distillation attempts to preserve the critic while
the shared trunk moves; it does **not** create improved value labels. Critic bias
can therefore remain the bottleneck after policy distillation.

Full observation sequences are saved from reset. For each student training window,
the prefix is recomputed from zero using current student weights without gradients;
then the window is trained with truncated BPTT. This avoids training on stale
teacher memories. It costs extra prefix inference, so keep collection sequences
moderate. Held-out splitting keeps both players and every restart in a game slot
together. Held-out `policy_loss` is a fit diagnostic (it can be negative for crossfit); the decisive metric remains
plain-policy play against frozen opponents.

Outputs in the new run directory:

- `manifest.json`: settings, pool paths, and initial weight fingerprint.
- `parent_001.pt`: the exact teacher parent.
- `round_001_data.pt`: reusable observations, parent anchors, expert policies/masks,
  independent-dice Q vectors, search priors and tau.
- `round_001.pt`: distilled model, loadable by the existing evaluator.
- `report.json`: held-out policy objective before/after, solver diagnostics, and plain student
  versus parent. Later rounds also evaluate versus the original base.

Checkpoints are saved before evaluation. They are candidates, never automatically
promoted to your main training run. Use a new output directory for each invocation;
there is no mid-round resume. To continue, launch from a saved `round_NNN.pt`.
Each round starts fresh supervised Adam state. `--rounds 3` refreshes the teacher
from the distilled student and collects fresh data at each round. Confirm one-round
benefit before paying for repeated rounds.

Reuse labels to vary learning rate, epochs, KL direction, and anchor strength with
**zero new self-play or search generation**:

```bash
python chatgpt/exit_train.py runs/exit_fullwidth_01/parent_001.pt \
  --weights live --dataset runs/exit_fullwidth_01/round_001_data.pt \
  --out runs/exit_reuse_forward --policy-objective distill --kl-direction forward --lr 1e-5 --epochs 2 \
  --eval-games 400
```

Dataset reuse requires matching parent weights and one round. Old v1 datasets
can only be used with explicit `--policy-objective distill`; they lack independent
Q targets. Newly generated v2 datasets support both objectives. Search settings and
collection flags have no effect on the reused corpus. `--eval-games 0` disables
strength evaluation for a fit-only experiment.

## Tests

Run the concrete engine contracts first (CPU only, no checkpoint/PyTorch needed;
requires Zig 0.16 and engine source):

```bash
python chatgpt/test_engine_contracts.py
```

All 20 cases run even when some fail; the current source passes all 20 (it failed 7 before the
engine fix). `python chatgpt/test_duration_posterior.py` checks the duration posterior against real games.
See `CORRECTNESS_TESTS.md` for exact expectations and recorded results. These are
separate from the Python solver/training tests below.

```bash
python chatgpt/test_fullwidth.py -v
python chatgpt/test_fullwidth.py --checkpoint /path/to/frozen.pt -v
```

The integration option needs the built simulator and valid checkpoint pool/table
paths (overrides above work). It exercises full-width counts, common RNG seeds,
branch-batch invariance, terminal signs, untouched live games, independence from
the true opponent observation, exact parent sequence replay, and a student update.
It uses CPU and short capped games; it is not a strength benchmark. For a large
checkpoint use a small development checkpoint for these checks.

## Audit luck before large training runs

```bash
python chatgpt/luck_probe.py /path/to/frozen.pt \
  --out runs/luck_probe.json --positions 8 --repeats 8 \
  --worlds 4 --chance-samples 4 --validation-samples 8
```

This is a bounded inference-only check. It repeats search at each frozen root,
reports policy variation, and compares fitting gain with (1) independent dice in
the same worlds and (2) independent dice AND hidden worlds. The latter uses fixed
opponent priors in the evaluation worlds, so no opponent slot identities are
matched across worlds. Disjoint repetition pairs give per-root standard errors;
there is no significance claim pooling potentially correlated battle positions.

A large positive `fit_minus_independent_world_gain` or high policy variation is
evidence that this search budget is fitting simulation noise/belief samples.
Compare a new run with K=16 and/or more worlds; keeping the same probe seed and
rollout settings visits the same parent-policy roots. Do not treat fit gain or the solver
gap as proof of improvement. Read `LUCK_AUDIT.md` for the exact guarantees and the
reproduced counterexamples. Fresh-dice checks still use the same critic, so they
cannot validate its accuracy.

Algorithm references: [Expert Iteration](https://arxiv.org/abs/1705.08439),
[entropy-regularized policy extragradient](https://arxiv.org/abs/2105.15186), and
[RM+ stability considerations](https://arxiv.org/abs/2305.14709).
