# Handoff: v6 -> v6.5 -> v7 (ExIt) and the GPU search work

Written 2026-12-05. (Named `HANDOFF_v65_exit_search.md`, not `handoff.md`: on macOS that would overwrite the project's
existing `../HANDOFF.md`.) Repo: `git@github.com:bsmathers/small_model_branch.git` (`metamon/`, branch `main`).
Mac paths are `/Users/macuser/mcts_better_eval/metamon`; vast paths are `/root/work/...`.

## 1. State in one screen

| thing | state |
|---|---|
| v6 (stateless Loxias 8.6M, Muon PPO) | trained to iter 4600 on vast; **orbits Nash** (~1,600-iter period), stop it |
| best v6 numbers (2000 games, T=1) | peak iter 3400: 54.7% vs base, 55.2% vs v5; trough iter 4600: 50.9% vs base |
| v6.5 | implemented + pushed (`c3c39b16`, 7/7 `test_v65.py`); anti-oscillation defaults changed (see 3), **not yet pushed unless listed in git log** |
| soup tournament script | `selfplay/py/soup_tournament.py` written, `py_compile` OK, **tiny smoke test did not finish (server restart) - rerun it** |
| v7 = v6.5 + ExIt | **not implemented** on purpose; waits for a verified v6.5 and a chosen search variant |
| GPU search (`py/exit_search.py`) | 2,471 lines, **untracked/unpushed**, zero-leak verified; best searches give ~58-60% vs base |
| 65% vs base goal | **not reached** by any fast search; slow Zig `w2-pw` was 66.7% (60 games, duel pool, 1.2 s/decision) |

Pending user decisions: push `exit_search.py` + `exit_bench/`; run the soup tournament on vast; launch v6.5; pick the v7 search.

## 2. The models

- `LoxiasModel` (`py/loxias_model.py`): stateless transformer, d=320, L=8, ff=896 (~8.6M). v6 adds 19th last-turn token, QK-Norm,
  belief heads. **v6.5** (~8.74M) adds belief-as-input at layer 3 (`belin@L3`), logit softcap 30.
- v6.5 items (from the pkmnbotguy / scheibo gists): scenarios + exact 1v1 endgame rescoring (`zig/src/endgame_1v1.zig`,
  `EG_RESCORE`), early resignation with 10% calibration audit, WSD LR schedule + cooldown + SWA (`py/swa_ckpts.py`), 3-way equal team
  mix: superpool / hl_05_26 / `strong_teams2` (parsed from the scheibo gist by `py/fetch_strong_teams2.py`, dir `selfplay/teams/strong_teams2`).
- Env fix shipped with v6.5: `copyGame` rebases `prev_node` pointers in `zig/src/env.zig` (multi-ply `tree_step` was reading dangling pointers).
- Held-out eval opponents (keep OUT of the training pool): `base` = `selfplay/models/soup_second_half.pt` (recurrent 7.6M), `w10000`
  = `selfplay/models/weights_10000.pt`, `v5` = the teacher of v6.

## 3. Training on vast

Stages (`selfplay/launch_v65.sh`, self-backgrounding, rerun to resume; logs `$OUT/v65.log`, `$OUT/rl/log.txt`):
`bootstrap.sh` -> stage 0 `distill_v65.py` (Born-Again Muon DAgger from `TEACHER`) -> stage 1 `train_v65.py` (PPO, PFSP pool, MMD magnet).
Subcommands: `stage1`, `cooldown [ITERS]`, `swa [K]`. Default teacher auto-picks the latest v6 `ema_*.pt` - **do not let it pick the trough**; pass `TEACHER=`.

What went wrong in v6 (the evidence is the eval log: all three opponents fall and rise together):
1. MMD magnet too weak (0.005, EMA 0.9995) so self-play cycled; lowering LR alone (`3f5c8c60`, LR 2e-5) did **not** stop it.
2. Muon's unit-spectral-norm step does not shrink with gradient SNR (user chose to keep Muon).
3. entropy floor 0.24 too low.

v6.5 defaults now (launch_v65.sh + train_v65.py): `MMD_KL 0.03`, `MMD_EMA 0.9999` (lag ~ orbit period, magnet sits at the orbit centre),
`TARGET_ENT 0.38`, `RL_MUON_RATIO 0.25`, `LR_MAX 2.5e-5`, `LR_MIN 2e-6`, `POOL_FRAC 0.40`, `POOL_SIZE 24`, `POOL_EVERY 100`,
**scheduled WSD cooldown** `COOLDOWN_FROM 2400`, `COOLDOWN_ITERS 800`, `STOP_AFTER_COOLDOWN 1`, `SWA_LAST 8`. Annealing LR to ~0 is the only thing that
makes the final iterate actually stop moving; "kill oscillations completely" is not guaranteed, only the SWA of the cooldown is. Verify by watching
eval vs base/v5 across 200-iter evals: the plateau should stay within +-1%.
Resume-safety: `lr_mult` is clamped on resume; `load_optimizer` resets moments if the optimizer layout changed.

Start sequence:
```bash
python selfplay/py/soup_tournament.py /root/work/v6/rl --out /root/work/v6/soup_tourney \
    --anchor v5=sp:/root/work/v5/rl/ema_4000.pt          # base + w10000 are default anchors
TEACHER=/root/work/v6/soup_tourney/best.pt TEACHER_NAME=soup ./selfplay/launch_v65.sh
```
`soup_tournament.py`: stage 0 screens every `ema_*`/`ema0.9999_*` snapshot (stride 200) vs anchors; stage 1 builds soups (top-k, sliding windows, whole orbit,
greedy soup) and screens them; stage 2 plays finalists vs anchors + round robin, Bradley-Terry picks `best.pt`. Same seed/teams for all matches;
cached in `matches.jsonl` (resumable); `--dry-run` lists candidates. Writes `report.md`, `summary.json`.

## 4. The search work (`py/exit_search.py`, bench in `selfplay/exit_bench/`)

Purpose: a fast GPU-batched, **leak-free** teacher for ExIt (v7 = v6.5 + search distillation) and for stronger play. Everything runs through libpkrl
`env.tree_root/tree_step` with `ModelRunner` (works for `SelfPlayModel` and stateless `LoxiasModel`). Leak-free means: opponent live rows and `priv_*` are never read,
worlds are determinized from our own view, every chance step uses fresh nonzero dice seeds. **Test of record:** run the search on `o` and on a copy with all opponent
rows/`priv_*` zeroed; policies must be bit-identical (`0.000000`). Every mode below passes on both model types.

Modes (`ExItSearchConfig.mode`): `expectimax`/`nash` (1-ply matrix, optional greedy continuation `cont_steps`, `two_sided`, `particles`),
`gumbel`, `beam2`, `puct` (multi-world lockstep simultaneous-move PUCT, PW on chance, exact-state dedup `puct_dedup`, lazy opp eval, `puct_adaptive_prior` 2-tier routing,
`puct_select=mmd` stochastic node policies) and `ataraxos` (deep diverse rollouts + magnetic-mirror-descent root update: `paired`/`matrix`/`iter`,
solvers `mmd1/mmd2/mmd_mix/mmd_eq`, `roll_temp`, `roll_top_p`, `roll_eps`, `ata_eb_shrink`).
Ataraxos (arXiv:2511.07312, App. D.7): 1,000 rollouts of depth 40 by the policy for both sides, average leaf value per move, one tabular MMD step
`pi ∝ [e^q rho^alpha pi_theta^beta]^(1/(alpha+beta))` (alpha 0.002, beta 0.02). Our simultaneous-move adaptation is `mode=ataraxos`.

Benchmark: `exit_bench/bench_exit_gpu.py --games 200 --teams mix3|duel --cand-temp 0 --opp-temp 0 --config-json '{...}'` (paired games vs the plain policy,
`soup_second_half.pt`, MPS **f32 only** - fp16/bf16 give NaN rows on MPS for the recurrent model). Results in `exit_bench/exit_wave*.jsonl`.

Pareto front (200 games, mix3, T=0v0, +-3.4% SE):

| variant | win | Elo | evals/decision | note |
|---|---:|---:|---:|---|
| `nash_w2_s1_4x3` | 52.5% | +17 | 6 | cheapest |
| `exp_w4_s2_5x4` | 53.8% | +26 | 26 | 1-ply |
| `exp_c1_w4s1` | 58.8% | +61 | 32 | 2-ply (1 greedy continuation), ~11 ms/dec MPS; duel pool 57.5% |
| `exp_w4_s2_2side` | 60.0% | +70 | 46 | 1-ply, tau .02, two-sided; duel 59.0% |
| PUCT `puct_dd_w6_s96` | 58.8% | +61 | 348 | dominated |
| slow Zig `w2-pw` (duel, 60g) | 66.7% | +120 | ~437 | **not on this front: different harness/pool, only 60 games** |

Findings (do not repeat): 1-ply tops out ~54%; one continuation turn is the jump (+35 Elo) and blending the 1-ply value back **destroys** it; 1-dice Nash overfits luck;
`opp_temp<1` hurts; `two_sided` adds the opponent value from a cold hidden state and hurt in the Ataraxos rollouts; naive `T=1` rollouts with few samples are worse than greedy
(flip noise, 47%); nucleus `T=0.7 top_p=0.9` rollouts + enough rollouts help (turn-10 outcome accuracy 66.7% vs 62.7% greedy, 59.5% for the bare critic); Ataraxos variants so far 55% (`ata_mat_d2_t07p`, `ata_p_d4_r16_t07`).
`two_sided` / EB-shrink / `mmd_mix` arms scored 50-53%.
**Bugs found in my Python PUCT port (fixed in the file, 0.000000 leak re-verified):** `skey` dedup ignored events/opponent HP/extra counters (32% of hits were false merges)
and `prior_value` did not mask unvisited moves (search.zig:3385 does). After the fix `puct 4x64` went 50.7% -> 55.5% - still below the Zig `w2-pw` 66.7%, so the remaining gap to
`w2-pw` is **unexplained** (candidates: `bel.Model` belief worlds, `OPP_HISTORY_WINDOW=16` replay of the opponent, exact chance, 200 sims, `EARLY_PRIOR 0.98`, 60 games of noise).
Wave 7B (`exit_wave7b_interp.jsonl`: `w2pw_t1_p60_fix`, `mmd_4x96`, `4x128`, `4x200`) was interrupted by the restart; rerun if you want the interpolation curve.

## 5. v7 plan (not started)

v7 = v6.5 + ExIt: pick the search from the front above (leading candidate `exp_c1_w4s1`), generate labels on searched positions, distill into the stateless net.
`exit_bench/bench_exit_distill.py` is the 1-round policy-only test (`search_vcoef=0`, masked `-inf`, forward vs reverse KL; forward KL blew up entropy before - repo
commit `11c5ef48`; reverse KL / crossfit was stable). Success = searchless student beats searchless parent on 400 unseen games. Speed on stateless Loxias:
`exit_bench/bench_exit_loxias_speed.py` (check f16 accuracy on MPS first). Do not add `train_v7.py`/`launch_v7.sh` until v6.5 trains cleanly and fits in memory.

## 6. Rules / gotchas

- Protected, do not edit: `duel/*`, `adaptive/pkmn-search`, `pkmn-search/tools|models`, `/Users/macuser/mcts_better_eval_archived`, `foul-play/`, `audit/`.
- Do not kill the old `musette.py` process on the Mac.
- `exit_search.py` and `exit_bench/` are untracked; `git status` also shows unrelated modified `duel/*` and `launch_15m.sh` - do not commit those with this work.
- Evaluate with paired games (`env.set_paired(True)`), 200 games = +-3.4%; claims under 400 games are noise-level.
