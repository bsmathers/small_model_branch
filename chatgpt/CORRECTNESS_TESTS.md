# Concrete simulator correctness tests

Run from the repository root:

```bash
python chatgpt/test_engine_contracts.py
```

Requires **Zig 0.16**, the engine source under `selfplay/zig/engine`, feature tables,
and team pools. No GPU, model checkpoint, or PyTorch is needed for this native suite.
It builds current source in a temporary directory, runs every case, prints a
PASS/FAIL line for each, and returns nonzero if any fail. It does not use or replace
your installed simulator library. Compile failures are distinct from named test
failures. Pool/table overrides are available:

```bash
python chatgpt/test_engine_contracts.py \
  --tables /path/to/tables --teams-a /path/to/pool_a --teams-b /path/to/pool_b
```

The existing single-counter reproduction still works:

```bash
python chatgpt/test_hidden_sleep.py
```

## What the native tests establish

| Check | Concrete expectation |
|---|---|
| Branch replay and state preservation | Seed-zero branches from both perspectives equal the actual next observation, for 16 consecutive transitions; branches leave live battle/RNG and statistics unchanged. |
| Observable-change control | Changing visible HP changes both root features and branch observations. This prevents a vacuous invariance test from passing. |
| Batch/order invariance | Two determinized jobs evaluated alone, together, or in reverse order produce exactly the same meaningful observations. |
| Move slots | A deliberately shuffled set of four moves executes Recover, Splash, Tackle, Thunder Wave in policy-slot order. Checked against emitted move identities. |
| Switch slots | All five switch slots execute the corresponding alphabetically ordered reserve species. Checked against emitted switch identities. |
| Hidden own sleep, P1 and P2 | Same public features and same sampled seeds must not expose whether the real hidden timer is 1 or 2. |
| Hidden opponent sleep, both views | The corresponding invariance for the opponent; checks that determinization actually replaces this hidden variable. |
| Hidden confusion, four combinations | Own/opponent confusion timers, for both player perspectives, must not leak through next observations. |
| Six public sleep continuations | After six actual simulator steps reporting “still asleep,” the next attempted move must wake: the original duration is at most seven. |
| Known Rest timer | A self-inflicted timer with one remaining tick must wake under every sampled world. |
| Fresh paralysis dice | 4,096 independent seeds match the engine's 63/256 full-paralysis threshold. |
| Fresh accuracy dice | 32,768 independent seeds reproduce Dragon Rage's 1/256 miss probability. |
| Fresh confusion dice | 4,096 independent seeds reproduce the 1/2 self-hit probability while confusion is continuing. |
| Terminal signs | A known-hit, fixed-damage KO fixture for the last remaining Pokémon produces the correct P1-signed result, for either winner and either observation perspective. |
| Forced replacement | KO with five surviving reserves is nonterminal; only the victim has a decision, with five legal switches and no moves. Both sides are checked. |

Controlled fixtures use harmless Splash moves where possible. Hidden-timer pairs
change only that timer and verify equality of public board/damage inputs before
branching. Their public history and remaining state are unchanged. The other side
switches during timer-invariance checks to prevent attacks or status reapplication
from confounding the outcome. Comparisons check each seed's observation, not just
aggregate event counts. The sleep-history test additionally checks all six public
sleep events in the real stepped history before asserting its deterministic limit.

Probability checks use fixed reproducible PRNG seeds, full-width nonzero seed
values, and a broad six-binomial-standard-deviation tolerance. They are frequency
sanity checks, not proofs of RNG quality. Exact contracts use exact equality. The
suite uses whole-team determinization, matching the search default.

## Current local results: 20 passed, 0 failed

Before the engine fix (`LUCK_AUDIT.md`), 7 failed: own hidden sleep (P1/P2: timer 1 woke 32/32, timer 2 0/32), hidden
confusion (own/opponent x P1/P2: 32/32 vs 0/32), and the opponent sleep history (woke 10/64 after six observed turns,
instead of 64/64). Now all 20 pass: hidden-timer pairs give identical observations for every seed (e.g. both wake
2/32, as a fresh 1-7 sleep should on the next attempt about 1/7 of the time), and after six observed sleep turns the
next attempt wakes 64/64. Frequency controls are unchanged (953/4096 full paralyses, expected 1008; 130/32768 misses,
expected 128; 2024/4096 confusion self-hits, expected 2048).

The fixtures edit the state directly, so they cannot check the tick counts real games produce. That is
`python chatgpt/test_duration_posterior.py` (CPU, Zig 0.16, about a minute): 30,000 random-action games; for each
distinct running hidden duration (counted once per state, not per decision), its true remaining counter given its
public tick count must follow the posterior the determinizer samples, by a chi-square bound per duration and count,
with no state the posterior rules out.

The Python solver/training checks are a separate layer:

```bash
python chatgpt/test_fullwidth.py -v
python chatgpt/test_fullwidth.py --checkpoint /path/to/checkpoint.pt -v
```

Those require PyTorch; the checkpoint option also exercises the installed native
library and recurrent model. Their success cannot override the failing engine
information-state contracts above.
