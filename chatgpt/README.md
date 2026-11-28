# Plateau diagnostics

Run these on the GPU machine from the repository root, in the **same Python environment as self-play training**.
They use the existing built `libpkrl`, feature tables and team pools. They do not install dependencies, pull code,
rebuild the simulator, stop training processes, or change the source checkpoint.

Use a **full `latest.pt` from the current post-perturbation run**, rather than an EMA-only snapshot. This preserves
the recipe, live weights, EMA, optimizer moments and schedule counters. Run with the GPU available to these jobs.

## 1. Independent-game gradient probe (run this first)

```bash
python chatgpt/gradient_probe.py /root/work/YOUR_RUN/latest.pt \
  --out /root/work/plateau_gradients --weights both
```

Outputs: `report.txt`, `results.json`, and `manifest.json`. Send all three back. The output directory must be new.
Use `--weights live` for approximately half the work. Start with a smoke test if the machine has tight memory:

```bash
python chatgpt/gradient_probe.py /root/work/YOUR_RUN/latest.pt \
  --out /root/work/plateau_smoke --weights live \
  --repeats 4 --scales 1 --base-decisions 512 --micro-chunks 16
```

The normal default is 8 independent collections at each of 1×, 2×, and 4× the checkpoint's nominal update size.
Each collection starts fresh independent games, warms them up for eight collection windows, then measures **all**
decisions in one window. Both sides and all chunks from those games stay together. Increasing size increases the
number of games, not history length. Collection sizes are approximate because forced and invalid decisions differ.
No batches overlap within a weight mode. Live and EMA reuse seeds for useful pairing, not independent evidence.
This controlled grouping is not identical to the trainer's shuffled chunks across a larger collection: it puts both
players' whole windows in one batch. Absolute SNR can therefore differ from production minibatches; use the measured
scaling as a diagnostic and the continuation sweep as the decisive test of the actual training sampler.

The five components are:

- `policy`: current advantage filter/cap/rescaling, without magnet or behavior KL.
- `raw_policy`: uncapped, unfiltered GAE on all unforced decisions, including small advantages. This changes the objective;
  it is a comparator, not a ground-truth policy gradient.
- `magnet` and `behavior_kl`: separate regularizers, on the current policy-selection mask.
- `value`: the configured value loss, including its weight.

`total` includes all four production base-loss components and their covariance. Each uses a global decision-weighted
mean, so changing `--micro-chunks` does not change its weighting. The trainer instead averages microbatch means; the
probe is therefore a close base-objective diagnostic, not bit-for-bit reproduction of a trainer step. It replays the
same recurrent chunks and uses the checkpoint's burn-in setting where present.

For **live weights with saved optimizer state**, the probe also makes a trial Adam step from a reset copy of those
moments, with the trainer's two clipping groups, then restores the weights. It reports the first-order surrogate
improvement against gradients from *other* collections. Positive means lower independent surrogate loss. It is not
a match result or a direct test of true expected return. Adam's saved momentum contributes to this measurement.
EMA has no corresponding optimizer, so this trial step is deliberately omitted for EMA.

Interpretation:

- Compare measured variance at 1×/2×/4×; do not assume it scales inversely with batch size.
- Positive cross-collection policy dot products indicate a reproducible direction; they do not establish that the
  filtered/bootstrapped objective is unbiased or that the direction improves playing strength.
- Signal estimates may be negative. They are retained, not silently clipped to zero. SNR is withheld unless an
  approximate interval lies above zero. No million-decision "critical batch" recommendation is extrapolated.
- The intervals are delete-one collection jackknife t approximations. Near zero, the U-statistic is degenerate and
  coverage may be poor. Confirm with 16–32 repetitions and new `--seed` values; do not treat the interval as a guarantee.
- Shared-trunk-only analysis, terminal-rollout action-value validation, and a rigorous gradient-bias test are not
  implemented here. This suite answers the narrower reproducibility and batch-size questions.

If the checkpoint has active teacher, privileged-critic, auxiliary, dice, luck, or frozen-opponent settings, the probe
stops rather than silently claiming to measure them. `--base-objective-only` explicitly permits an ordinary self-play
base-loss diagnostic, with omissions recorded prominently. The batch sweep below does preserve those training settings
(except process-relative teacher decay, which is rejected).

Use `--micro-chunks 32` or `16` on CUDA OOM. This changes memory, not statistical batch size. Retained gradients live in
CPU memory: budget several GB for an 8M-parameter model with 8 repetitions. Larger repetitions increase host memory.
There is no fixed time estimate: the first collection prints its duration. The probe uses eager PyTorch.

## 2. Controlled continuation forks

First inspect the exact inherited recipe:

```bash
python chatgpt/batch_sweep.py /root/work/YOUR_RUN/latest.pt \
  --out /root/work/plateau_batches --dry-run
```

Then run the same command without `--dry-run`:

```bash
python chatgpt/batch_sweep.py /root/work/YOUR_RUN/latest.pt \
  --out /root/work/plateau_batches
```

The default is **10 sequential training jobs**: five arms × two training seeds, each for **750 additional iterations**.
It subsequently runs 4,000 paired games per opponent per evaluation seed (two evaluation seeds), against the frozen
base EMA and the seed-matched control EMA. This is the longer experiment; the probe does not automatically launch it.

| Arm | Update size | Actual LR relative to control | EMA decay |
|---|---:|---:|---:|
| control | 1× | 1× | d |
| batch2 | 2× | 1× | d² |
| batch4 | 4× | 1× | d⁴ |
| batch4_sqrt | 4× | 2× | d⁴ |
| lr_half | 1× | 0.5× | d |

The trainer already multiplies LR by sqrt(batch), so the script compensates `lr_scale` to obtain these settings.
EMA changes approximately preserve its horizon in decisions. Collection games/turns are fixed. Short final batches,
padding, and variable selected counts make the actual batch ratios approximate. Adam betas and adaptive KL control
are unchanged; their effects are part of the recipe comparison. This is not a claim to isolate every optimizer effect.

Every job resumes an isolated copy of the same frozen `base.pt`, including live/EMA weights, optimizer and counters.
It does not reapply shrink-and-perturb or head warm-ups. Extra EMAs and in-training evaluation are disabled. If the
source has an LR cooldown, its current factor is frozen for every arm (recorded in the manifest), so changing the
fork's end iteration does not accidentally reheat or recool the schedule. A process-relative `exit_decay` is rejected.

Re-running the identical command resumes incomplete jobs and skips completed ones. Settings, checkpoint hash and
trainer source hash are checked. Source checkpoint changes after launch do not affect the frozen base. The trainer
does not checkpoint environments/RNG streams/recurrent states, so an interrupted job is not a bitwise exact resume.

For a shorter screening run, choose a **different output directory** and use e.g.:

```bash
python chatgpt/batch_sweep.py /root/work/YOUR_RUN/latest.pt \
  --out /root/work/plateau_batches_screen --iterations 250 \
  --arms control batch4 batch4_sqrt lr_half --seeds 0 --eval-games 2000
```

Do not interpret a single short seed as decisive. Confirm a winner with the two-seed default and fresh evaluation seeds.
Use `--eval-live` to evaluate unsmoothed weights too. Primary reports are EMA because that is the existing play model.
`report.txt` records actual added decisions and training time; compare both learning per decision and per GPU-hour.
The printed ± is one standard error, not a 95% interval. These pools are not claimed to be held out.

Both scripts inherit paths and `share_a` from the checkpoint. Override `--tables`, `--teams-a`, `--teams-b`, or
`--share-a` if paths changed on the remote machine. If `batch_chunks` was saved as 0 (auto), pass the measured
`--batch-chunks` to the sweep and `--base-decisions` to the probe. Checkpoint files must be your trusted files.

## Local checks

```bash
python -m unittest discover -s chatgpt -p 'test_*.py' -v
```

These tests validate signal estimates and LR/EMA/flag handling. They do not replace the real-environment GPU runs.
