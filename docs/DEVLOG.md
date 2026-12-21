# Development Log — Gen 1 OU (RBY) Self-Play Pokémon AI (`v0 → v12`)

This log documents the full architectural, algorithmic, and systems evolution of our Gen 1 OU (`gen1ou`) Pokémon Showdown self-play engine — from the initial 1.3M recurrent imitation baseline (`w10000`) through `v1`, `v2`/`soup_second_half`, the stateless `LoxiasModel` pivot (`v5–v9.5`), and the `v10–v12` prior-art synthesis.

---

## Timeline Overview

| Gen | Checkpoint / Script | Params | Core Architecture | Training Recipe & Key Breakthrough | Headline Benchmark |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **v0** | `weights_10000.pt` (`metamon/recurrent`) | `1.3M` | Recurrent policy/value net + battle-log reader | Imitation of Exeggcute + strong bots (`40/60` mix), 2-stage value head w/ KL anchor | Reference baseline (`w10000`) |
| **v1** | `selfplay_v1.pt` (`train_selfplay.py`) | `7.6M` | Recurrent Transformer + log reader (`distill_7.5m_10k.pt` init) | First Ataraxos-style PPO self-play on Zig `pkmn/engine` (`libpkrl`), `1024×64` → `4096×16`, advantage filter `0.5`, uniform magnet | `47.7% → ~58%+` vs `w10000` (`v1` anchor) |
| **v2 / v2b** | `soup_second_half.pt` (`run_v2.sh`, `soup_tourney.sh`) | `~8.0M` | `v1` + Gen 1 `--damage-matrix` + new `3×512` value head | `--value-all`, `--chunk 16`, 30-iter 10× value warmup, 95th-pct winsorized adv + RMS rescale; `v2b` 70/30 `superpool`/`hl_05_26` + halved magnet; second-half EMA soup | Strongest recurrent checkpoint (**`base`** anchor) |
| **v3 – v4** | `run_v3_forks.sh`, `launch_v4.sh`, `launch_15m.sh` | `8M–15M` | Public extras, gated memory, `grow_depth` 15M test | Determinized Gumbel ExIt, AIVAT luck correction, R-NaD/PFSP, KataGo end-state aux, **MuonAdamW** | Established Muon, KataGo aux, & PFSP; exposed recurrent memory & ExIt variance limits |
| **v5 – v6.5** | `loxias_model.py`, `launch_v5.sh` → `launch_v65.sh` | `8.5M` | **Stateless** 19-token entity Transformer (`d=320, L=8, ff=896`, `pair_bias`, `QK-Norm`, `last_turn`, `belin@3`, softcap `30`) | Born-Again online DAgger distillation → Anchored/MMD PPO (`ema_0.9999`), WSD+SWA, 3-way equal team pool (`superpool` + `hl_05_26` + `strong_teams2`), scenarios + exact 1v1 rescoring | Replaced recurrent stack; 3× cleaner scaling & fast leaf inference |
| **v7 – v9.5** | `train_v7.py`, `train_v9.py`, `launch_v9_vast.sh` | `8.5M` | `LoxiasModel` + `K=4` Randomized Prior MC heads | **Searchability PPO recipe:** `T ∈ [0.4, 1.6]`, 40/40/20 Elo-gated league, `Hn ≥ 0.25`, opp-token dropout + param noise, `T=3` random bursts, EMA consistency, 1% 1-ply counterfactual Nash; `v9.5` 12% active 1-ply QRE ExIt | Solved search-compatibility & critic OOD calibration |
| **v10** | `launch_v10_vast.sh` | `17.5M` | `d=384, L=8, ff=1024`, **SwiGLU + Pre-RMSNorm**, `S_4 × S_5` equivariance, `Q·K` matchup policy, Gen 1 blind-spot features, SARSA `Q` | Up-distill from `base` → Muon PPO + Exp3 adaptive teams + 50/50 attack/switch magnet; fixed nv26.08 Inductor `amax` backward NaN | Scaled stateless `LoxiasModel` 2× cleanly on 1× RTX 3090 |
| **v11** | `launch_v11_vast.sh` (`v11/rl/swa.pt`) | `17.7M` | `v10` + **`gen1_priors`**: true `opp_act_mask` fix, `S_6` opp symmetry, `K=16` Bayesian set posterior, `L200` crits, `6×6` speed order, 1v1 race & safe switch-in | Horvitz-Thompson advantage subsampling (`~52%` rows), **`MMD_KL=0.04@0.9995`** anti-oscillation fix (trained ~3,400 iters + 8-ckpt SWA) | `iter 3000`: **`53.1%` T=1 / `51.0%` T=0** vs `base`, **`62.5%`** vs `v1`, **`69.3%`** vs `w10000` |
| **v12** | `launch_v12_vast.sh` *(active)* | `35.4M` (`~25M` active) | **`d=512, L=6, ff=1536`**, `manual_attn`, `val_layer=4` split, `side_pool`, `S_5` switch tokens (`N=24`), `opp_pol_10`, **51-bin HL-Gauss**, **rank-32 `joint_q [9×10]`**, `v12` aux + `priv_critic`, `FLOATS=592` public symmetry & `3×11` ring buffer | Stage 0 up-distill from `v11/rl/swa.pt` → **`oak` `q_spread` 50% subsampling**, decoupled critic/Q minibatches, `priv_critic` GAE (`it ≥ 30`), `gamma=0.9998`, `TD λ=0.6`, `GAE λ=0.7`, HoF-12 league, fused CUDA kernels (`90–99%` GPU busy, `6,240 dec/s`) | `iter 600` *(active!)*: **`58.6% ± 1.1` T=0 / `56.2%` T=1** vs 3,400-iter `v11`; **`51.7%` T=0 / `50.0%` T=1** vs `base`; **`69.5%` T=1 / `64.5%` T=0** vs `w10000` |

---

## Detailed Evolution

### Phase 0 — Pre-Self-Play Foundation (`v0` / `w10000`)
- Imported upstream `UT-Austin-RPL/metamon` (`tauros` branch) and built a fast Gen 1 OU recurrent policy/value pipeline (`metamon/recurrent`), fixing subtle Gen 1 Showdown protocol quirks (asleep/recharging/trapped turn distinctions, Counter, Hyper Beam labels, PP underflow clipping, exact partial-trap probabilities, and Substitute edge cases).
- Distilled from `Exeggcute` and strong bot trajectories (`40/60` mix) with a two-stage value head + KL anchor, producing the **1.3M** reference checkpoint `selfplay/models/weights_10000.pt` (`w10000`), which remains a permanent benchmark anchor.

### Phase 1 — First Self-Play Model (`v1`)
- Built an in-process Zig Gen 1 OU simulator wrapper (`selfplay/zig`, `libpkrl`) on top of `pkmn/engine` (`78dc891`), eliminating Node/WebSocket overhead and reaching **~27k decisions/s** on a single consumer GPU.
- Distilled `Exeggcute` into a **7.6M** recurrent Transformer (`distill_7.5m_10k.pt`, starting at `45.2–47.7%` vs `w10000`) and trained **`v1`** (`selfplay/py/train_selfplay.py`) with **Ataraxos-style self-play PPO**:
  - Top-50% advantage filtering (`--filter-quantile 0.5`), truncated 8-decision recurrent chunks, uniform magnet over legal slots, adaptive KL LR guard (`target_kl = 0.01`), EMA (`0.999`), and paired team-swapped evaluations.
  - Climbed rapidly (`47.7% → 56.2%` by 48M decisions → `57.9%` by 96M decisions vs `w10000`), culminating in `selfplay/models/selfplay_v1.pt` / `v1_ema_5500.pt` (**`v1`** benchmark anchor).

### Phase 2 — Controlled Fork Ablations That Yielded `v2` & `base` (`soup_second_half.pt`)
Rather than guessing blindly after `v1` flattened, we ran systematic diagnostics (`grad_diagnostics.py`, `luck_diagnostics.py`, `capacity_probe.py`, `run_v2_diagnostics.sh`) and fixed-length fork comparisons (`run_v2_forks.sh`) from `selfplay_v1.pt`:
- **What won and shipped in `v2` (`selfplay/run_v2.sh`):**
  1. **Gen 1 exact `--damage-matrix` input:** Every own Pokémon vs. every revealed opponent Pokémon, both directions, computed with the real Gen 1 damage formula.
  2. **Dedicated larger value head (`3 × 512`) with 30-iteration 10× LR warmup** while freezing policy/trunk so critic accuracy caught up before shifting the policy.
  3. **`--value-all`:** Value loss applied on every decision, not just filtered policy rows.
  4. **Longer recurrent chunks (`--chunk 16`)** and **`4096 × 16` games/iter** with `accum=3`, `lr_scale=0.5`.
  5. **Winsorized advantages (`--adv-cap-quantile 0.95`, `--adv-rescale rms`)** to tame Gen 1 crit/freeze tail noise.
- **What was tested and rejected in `v2`:** Raising kept decisions from `50%` to `75%` (`--filter-quantile 0.25`) inflated entropy (`0.46 → 0.54`) and lost `48.5% ± 0.6` vs the `--value-all` control, so `v2` reverted to top-50%.
- **`v2b` & `soup_second_half.pt` (`base`):** Continued `v2` on a broader 70/30 mix of `superpool` (925 deduplicated competitive teams) + `hl_05_26` (9,368 high-ladder teams) with halved magnet (`--magnet-scale 0.5`), then averaged the second half's EMA checkpoints (`soup_tourney.sh` / `average_weights.py`) into `selfplay/models/soup_second_half.pt` — our long-standing **`base`** benchmark.

### Phase 3 — `v3`–`v4`: ExIt, Luck Correction, & Optimizer Breakthroughs
- **`v3` (`run_v3_forks.sh`, `exit_batch.sh`):** Built determinized Gumbel search (`search_player.py`, `teacher.py`) with persistent belief particles and leak checks, plus AIVAT luck correction (`luck.py`) and frozen-opponent exploiter diagnostics. Found that forward-KL search imitation inflated entropy without bound, while reverse-KL stayed stable.
- **`15M` depth growth (`grow_depth.py`, `launch_15m.sh`):** Tested stacking 8 new trunk blocks above the 7.5M `soup_second_half.pt` weights.
- **`v4` (`launch_v4.sh`, `distill_v4.py`, `muon.py`):** Introduced three foundational pieces that survived into every later generation:
  - **MuonAdamW** (`muon.py`) for 2D trunk weight matrices,
  - **KataGo-style end-state auxiliary heads** (per-slot survival/status/HP margin),
  - **R-NaD / PFSP** league opponent tracking and automated `bootstrap.sh`.

### Phase 4 — `v5`–`v9.5`: Stateless `LoxiasModel` & the Searchability Recipe
- **`v5`–`v6.5` (Stateless Entity-Transformer Pivot):** Memory ablations showed that a stateless entity Transformer (`selfplay/py/loxias_model.py`, `~8.5M`, `d=320, L=8, ff=896`) with an explicit **19th `last_turn` token**, **pairwise attention bias (`pair_bias`)**, **QK-Norm**, **logit softcap `30`**, **opponent-action aux (`oppact`)**, and **belief-as-input injected at layer 3 (`belin@3`)** matched/exceeded the recurrent stack while eliminating chunk-truncation complexity and enabling fast stateless leaf evaluation. Added Born-Again online DAgger distillation (`distill_v65.py`), **WSD + SWA** schedules, **3-way equal team sampling** (`superpool` + `hl_05_26` + `strong_teams2`, 18,587 teams total), and **continuous slow-EMA MMD magnets** to kill self-play cycling.
- **`v7`–`v8.5`:** Built shrink-and-perturb / exploiter pipelines (`perturb_ckpt.py`), `MoLE` actor head experiments (`v8.5`), empirical gradient noise scale measurement (`measure_gns.py`), and extensive test-time search presets (`exit_search.py`, `eval_exit_search.py` — Ataraxos-EB, belief-weighted worlds, calibrated Gumbel, PUCT).
- **`v9`–`v9.5` (`train_v9.py`, `launch_v9_vast.sh`):** Assembled the 7-part **searchability PPO recipe** so policies remain calibrated and non-brittle under test-time search:
  - Per-game temperature randomization `T_g ∈ [0.4, 1.6]`,
  - `40/40/20` self-play / uniform / PFSP Elo-gated league (`n=32`),
  - Batch-mean normalized entropy floor (`Hn ≥ 0.25`),
  - Opponent-token dropout + persistent parameter noise,
  - Random-turn `T=3` exploration bursts + `K=4` **Randomized Prior MC value heads** (epistemic LCB),
  - Multistep EMA consistency (`k=(1,2,4)`) + cheap 1% 1-ply counterfactual Nash consistency (`cf1p`).

### Phase 5 — `v10`: Lever-2 Equivariant SwiGLU Architecture (`17.5M`)
- Scaled `LoxiasModel` to **`17.5M`** (`d=384, L=8, ff=1024`) with **SwiGLU + Pre-RMSNorm**, exact **`S_4 × S_5` move/bench permutation equivariance** (`--equivariant-roles`), **matchup-query `Q·K` policy head** (`--qk-policy`), **zero-ABI Gen 1 blind-spot features** (`PP==0` cliffs, 0-PP-masked damage, OHKO/2HKO/50%, Counter), **Expected SARSA `Q(s,a)`**, **50/50 Attack/Switch hierarchical magnet** (`0.005`), and **Exp3 adaptive team weighting** across all 18,587 teams.
- **Systems war story:** Diagnosed a subtle PyTorch `2.14` / CUDA `13.4` (`nv26.08`) TorchInductor backward `NaN` triggered specifically by `amax` + `-inf` masking under `torch.compile` (`diag_v10_cuda.py`). Replaced with finite masking + smooth self-gated pooling (`ce24e364`), restoring full compiled `bf16` speed with zero NaNs.

### Phase 6 — `v11`: Gen 1 Priors, Bayesian Set Posterior, & Anti-Oscillation (`17.7M`)
- **Critical bug fix + domain physics (`--gen1-priors`):** Fixed an architectural blind spot where opponent slots in `rnative.zig` are species-sorted rather than active-first (`true opp_act_mask` fix + shared `S_6` opp symmetry + true active opp token in `pol_q`).
- **Hand-crafted Gen 1 features (pure PyTorch, zero ABI break):**
  - `K=16` **Bayesian set posterior** over canonical Gen 1 OU sets + baked unrevealed-move threat priors,
  - Exact Gen 1 **L200 crit calc**, `0.85×` min-roll vs max-roll KO/2HKO/breaks-50%, accuracy-weighted damage, `6×6` effective speed-order matrix (boosts + para `/4`), status immunities, 1v1 race, safe switch-in, sleep wake probabilities, and sweeper/boom features.
- **Systems & RL stabilization:**
  - Unbiased **`1/p` Horvitz-Thompson advantage subsampling** (`35%` top `|adv|` + `25%` random rest → `~52%` rows kept),
  - Disabled `forced_skip` (GPU sync stall) and `async_collect` (1-iter lag KL bounce),
  - Raised **`MMD_KL = 0.04 @ 0.9995`** mid-run at `iter 1000` to stop oscillation.
- **Result (`v11` at `iter 3000`):** **`53.1% ± 1.1` (`T=1`) / `51.0% ± 1.1` (`T=0`) vs `base`**, **`62.5%` (`T=1`) / `60.3%` (`T=0`) vs `v1`**, **`69.3%` (`T=1`) vs `w10000`** — averaged via 8-checkpoint SWA into `/root/work/v11/rl/swa.pt`.

### Phase 7 — `v12`: Prior-Art Synthesis, ABI v12, & Full-GPU Throughput (`35.4M` / `~25M` Active)
Synthesized proven ideas from **CatGPT/Lc0**, **`pokemon-labs/oak`**, **KataGo**, **Ataraxos**, and our deep audit of expert Pokémon AI engineering logs (`REPORT_MODEL_ARCHITECTURE.md`, `REPORT_MODEL_INPUTS.md`, `REPORT_SEARCH.md`):

- **Stage 0 Diagnostics (`diag_v11_v12.py` on `v11/rl/swa.pt`):**
  - Confirmed `0` dead inputs, `0.0–0.1%` SwiGLU saturation, clean weight straightness (`S_m = 0.80–0.92`), sharp Gen 1 counterfactuals, `0` broken/illegal teams across all 18,587 teams, exposed raw `oppact` trunk gradient dominance (`5.9× g_pol` → fixed with `aux_trunk_scale=0.35`), and exposed flat `v11` SARSA `Q` spread (`0.00142` → motivated decoupled critic/Q minibatches).
- **Stage 1 Inputs (`FLOATS=592`, 100% backward-compatible):**
  - `env.zig` / `pkrl.py`: Full public-info symmetry (`own_revealed_mon[6]`, `own_revealed_move[6,4]`, `own_unrevealed_frac`, `turns_since_progress`, `3×11` public ring buffer + `hist_depth`), `random_lead_frac=0.15`, `turn_offset_frac=0.10`. Verified `0` hidden-info leaks in `pkrl-bench leak`.
  - `loxias_model.py` (`v12_features`): `log(stats)`, switch-in-aware `6×6` 1v1 races + `max_dmg_before_fainting`, 2-hit switch safety + free status absorbers (incl. Gen 1 Normal Body Slam para immunity), Hyper Beam KO-skips-recharge, crit-ignores-boosts delta, partial-trapping lock, 1-boost breakpoints, PP-war features, and dual-POV priors into `belin@3`.
- **Stage 2 Architecture (`35.4M` total, `~25M` active inference):**
  - **Wider & shallower:** `d=512, L=6, ff=1536`, **`manual_attn=True`** (explicit `Q@K^T` fp32 softmax), **`val_layer=4`** value/policy trunk split with zero-init stop-grad value-to-policy feedback (and 33% faster early-exit `forward_value`),
  - **Rich head topology:** `side_pool` (`5d` val / `6d` pol), **5 dedicated `S_5` switch tokens** (`N=24`), single-pass **`opp_pol_10`**, **51-bin HL-Gauss** (`sigma_ratio=1.5` + draw logit), **rank-32 dueling bilinear `joint_q [9×10]`**, training-only `v12` aux heads (`pp_usage`, `pp_margin`, `turn_outcome`, `volatility`) + detached **`priv_critic`**.
  - Excluded all calibrated `v12` output heads (incl. 52-out HL-Gauss) from Muon; added `emb_lr_mult=1.5`.
- **Stage 3 RL & GPU Throughput (`train_v9.py`, `launch_v12_vast.sh`):**
  - **Stage 0 up-distillation** from `v11/rl/swa.pt` (reached `49.0% T=0` vs `v11` in ~150 iters) + **decaying teacher KL** (`0.02 → 0` over iters `1..200`),
  - **`oak` pre-transition `q_spread` 50% row subsampling** (zero IPS weights, drops trivial turns before learner pass),
  - **Decoupled critic/Q minibatches** on detached trunk (`+22c` steps/iter at `2×` LR), **`priv_critic` GAE** (`it ≥ 30`, strictly for `adv_v` — never `tgt_v`), `gamma=0.9998`, `TD λ=0.6`, `GAE λ=0.7`, `--timeout-loss`, `--adv-winsor 3.0`, **Hall-of-Fame-12 league**, `MMD_KL=0.04@0.9995`,
  - **GPU throughput overhaul (`2f5e9ae3`):** fused learner+self-play actor forward (`_act_forward_merged_q`, cuts 64 passes/iter), fused compiled EMA+`priv_critic`, compiled critic feature extraction + fused CUDA AdamW, `GAMES=6144 × 32` → **`90–99%` GPU busy on 1× RTX 3090 at `~29.2s/iter` (`6,240 dec/s`, `17.6 GiB` VRAM)**.
- **Live `v12` Results (`iter 600`):**
  - **`T=0` vs 3,400-iter `v11` (`swa.pt`):** `49.0% (it 0) → 55.3% (it 200) → 57.2% (it 400) →` **`58.6% ± 1.1 (it 600)`** (`1146-804-50`, **`+60 Elo`**, >7.8σ),
  - **`T=1` vs `v11`:** `44.1% → 52.1% → 54.3% →` **`56.2% ± 1.1`** (`1121-873-6`),
  - **`T=0` vs `base`:** `47.9% → 48.8% → 50.6% →` **`51.7% ± 1.0`** (`1014-946-40` — **already surpassed 3,000-iter `v11`'s `51.0%` in 1/5th the iterations!**),
  - **`T=1` vs `base`:** `48.1% → 48.1% → 47.6% →` **`50.0% ± 1.1`** (`997-997-6` — jumped `+2.4%` as entropy naturally tightened!),
  - **vs `v1` & `w10000`:** **`59.5% T=1 / 59.3% T=0`** vs `v1` (up from `57.5%` T=0 at `it 200`), **`69.5% T=1 / 64.5% T=0`** vs `w10000` (`+2.1%` above `v11` `it 3000`'s `62.4%` T=0, zero argmax degradation).

---

## Next Frontiers (Unimplemented Backlog)
1. **Test-Time Search on `v12`** ([`REPORT_SEARCH.md`](REPORT_SEARCH.md), workspace `SEARCH_VARIANTS_TODO.md`):
   - **Bayesian Joint ExMMD / RD** (`oak` `per_type` two-sided world sampling over `libpkrl` using `v12`'s `val_layer=4` leaves + `opp_pol_10` + `joint_q [9×10]` + `belin@3` fresh world redraws + opponent-model uncertainty penalties).
2. **Safe Human Exploitation for Tournament Play** ([`REPORT_HUMAN_EXPLOITATION.md`](REPORT_HUMAN_EXPLOITATION.md)):
   - Human meta team/set belief prior + Elo-conditioned BC $\pi_{\text{human}}$ inside `piKL`/RNR simultaneous search + online Bayesian Bo3 adaptation.
3. **Future Model & RL Ideas (`v13+`)** ([`REPORT_MODEL_ARCHITECTURE.md`](REPORT_MODEL_ARCHITECTURE.md), [`REPORT_MODEL_INPUTS.md`](REPORT_MODEL_INPUTS.md), workspace `MODEL_FEATURES_TODO.md`):
   - Typed-token SwiGLU experts, Smolgen dynamic attention bias, pairwise matchup tokens, register tokens, root-only causal belief encoder, quantized Zig-MLP search distillation, exhaustive `81×K` 1-ply Q-matrix supervision, search-as-reverse-KL MMD magnet, and backwards-induction endgame curricula.

---

## Appendix — Shipped `v11`/`v12` Prior-Art Provenance (Pruned from Reports 1 & 2)

Every idea below was originally cataloged in `REPORT_MODEL_ARCHITECTURE.md` (18 sections) and `REPORT_MODEL_INPUTS.md` (12 sections), implemented across `v11`/`v12`, and moved here to keep the active reports strictly unimplemented:

### Architecture, Heads & Optimization (18 Shipped)
| Shipped Feature | Implementation in Codebase | Prior-Art Provenance |
| :--- | :--- | :--- |
| **Manual `Q @ K^T` Attention** | `manual_attn=True` in `loxias_model.py` (explicit `Q@K^T` fp32 softmax) | `@todo12345` (short-seq speed) |
| **Wider & Shallower Scaling (`d=512, L=6`) + Firing Probe** | `d=512, L=6, ff=1536` in `launch_v12_vast.sh`; SwiGLU firing probe in `diag_v11_v12.py` | `@batista`, `@wildfire`, `@sauce` |
| **Policy-Layers-After-Value Trunk Split** | `val_layer=4` + stop-grad value-to-policy feedback + `forward_value` early exit (`loxias_model.py`) | `@wildfire`, `@batista` |
| **Dedicated `S_5` Switch Action Tokens** | `switch_tokens=True` (`N=24` tokens, 5 dedicated switch slots in `loxias_model.py`) | `@heyo392` |
| **Multi-Granularity Side Pooling** | `side_pool=True` (`5d` val/MC, `6d` policy query in `loxias_model.py`) | `@Shieldpoke` |
| **Single-Pass Dual-Player Policy (`opp_pol_10`)** | `opp_pol_head=True` (`opp_pol_10` in `loxias_model.py` + `train_v9.py`) | `@open-cover`, `@router` |
| **Dual PP-Value & PP-Scarcity Aux Heads** | `pp_usage` + `pp_margin` in `v12_aux_heads=True` (`loxias_model.py`, `train_v9.py`) | `@Spreek`, `@Shieldpoke`, user |
| **HL-Gauss Distributional Value Head** | `hl_gauss_bins=51`, `sigma_ratio=1.5` + draw logit (`loxias_model.py`, excluded from Muon) | `arXiv:2403.03950`, `@batista`, `@todo12345`, `@nessiedev` |
| **Outcome-Volatility Aux Head** | `volatility` head (`E[\|V_{t+1}-V_t\|]`) in `v12_aux_heads=True` | `@sauce` |
| **Strict Aux & Value Trunk Gradient Budgeting** | `aux_trunk_scale=0.35`, `value_trunk_scale=0.25`, `g_trunk(p,v,a)` logging (`train_v9.py`) | `@nessiedev`, `@MissingNoZero`, `@HSahovic`, `@cryolite` |
| **Privileged Training-Only Critic (`V_priv(s_full)`)** | Detached `priv_critic` + `--use-priv-gae` (`it ≥ 30`, strictly `adv_v`, never `tgt_v`) | `@xTimeCrystal`, `@batista`, `@cryolite` |
| **KataGo Turn-Outcome / Margin Aux Targets** | `turn_outcome` head (`v12_aux_heads`) + `katago` end-state margin heads | `@Shao`, `@wildfire`, KataGo |
| **Pairwise Joint Action-Value Matrix `Q(s, i, j)`** | `joint_q_head=True` (rank-32 dueling bilinear `[9×10]` in `loxias_model.py`) | `@heyo392`, `@open-cover` |
| **Decoupled Critic/Q Minibatches** | `--critic-steps 1 --critic-bs 4096 --critic-lr-mult 2.0` (`+22c` steps/iter in `train_v9.py`) | `@cryolite`, `@HSahovic`, `@open-cover` |
| **Weight-Straightness Audit + Split LR** | `diag_v11_v12.py` `S_m` probe (`0.80–0.92`); `emb_lr_mult=1.5` (`muon.py`) + `critic_lr_mult=2.0` | `@batista`, `@todo12345` |
| **High-RNG Discount & TD Schedule** | `gamma=0.9998`, `TD λ=0.6`, `GAE λ=0.7`, `--timeout-loss`, `--adv-winsor 3.0` | `@Shieldpoke`, `@MissingNoZero`, `@open-cover`, `@Dr. Perfidious` |
| **Hall-of-Fame League + WSD/SWA** | `HOF_SIZE=12` + `n=32` Elo-gated `40/40/20` league + WSD plateau + SWA | `@batista`, `@cryolite`, `@MissingNoZero` |
| **Half-Hearted Up-Distill + Decaying Teacher KL** | 150-iter Stage 0 up-distill from `v11/rl/swa.pt` + `TEACHER_KL=0.02 → 0` over 200 iters | `@cryolite`, `@HSahovic`, `@batista`, `@nessiedev` |
| **Pre-Transition `q_spread` Row Subsampling** | `--q-spread-keep 0.50 --q-spread-floor 0.12 --q-spread-warmup 15` (zero IPS weights) | `pokemon-labs/oak` |

### Inputs, ABI Extensions & Diagnostics (12 Shipped)
| Shipped Feature | Implementation in Codebase | Prior-Art Provenance |
| :--- | :--- | :--- |
| **`log(stats)` Transformation** | `v12_features` in `loxias_model.py` (`ln(HP, Atk, Def, Spc, Spe)`) | `@nessiedev` |
| **Switch-In-Aware `6×6` 1v1 Race & Max-Dmg-Before-Fainting** | `v12_features` in `loxias_model.py` | `@Fubwubs`, `@alche`, `@nessiedev` |
| **Hybrid Meta-Usage + Hard-Deduction Priors Into `belin@3`** | `gen1_priors` (`K=16` Bayesian set posterior) + dual-POV priors into `belin@3` | `@Shieldpoke`, `@wildfire` |
| **Gen 1 Mechanical Edge Cases** | Hyper Beam KO-skips-recharge, Freeze Clause, partial-trapping lock (`Wrap`/`Clamp`/`Fire Spin`), Gen 1 Counter (`v10–v12`) | Gen 1 OU mechanics audit |
| **PP-War & Recovery-Endgame Derived Features** | `v12_features` (`recovery_pp_left`, `blizzard_pp_left`, `total_attack_pp`, `can_pp_stall`) | `@Spreek`, `@Shieldpoke` |
| **2-Hit Switch-In Safety & Free Status Absorbers** | `v12_features` (incl. Gen 1 Normal-type Body Slam paralysis immunity) | Gen 1 OU mechanics audit |
| **Exact Gen 1 Crit Rate (`L200`) & 1-Boost Breakpoints** | `v11` `L200` crit calc + `v12` crit-ignores-boosts delta & 1-boost breakpoints | Gen 1 OU mechanics audit |
| **Full Public-Info Symmetry (`FLOATS=592`)** | `own_revealed_mon[6]`, `own_revealed_move[6,4]`, `own_unrevealed_frac`, `turns_since_progress` in `env.zig` | `@open-cover` (`rby5`) |
| **Compact Recent-Event Summary (`3×11` Ring Buffer)** | `3×11` public ring buffer + `hist_depth` in `env.zig` (`FLOATS=592`) | `@open-cover`, `@cryolite` |
| **Privileged Omniscient Critic `s_full` Framing** | Concatenated dual-POV tensors into detached `priv_critic` (`train_v9.py`) | `@xTimeCrystal`, `@batista` |
| **Turn-Count Anti-Shortcut & Random-Lead Curricula** | `pkrl_set_turn_offset_frac(0.10)`, `pkrl_set_random_lead_frac(0.15)` in `env.zig` | `@Spreek`, `@LordNimnim` |
| **Dead-Input, Counterfactual Mechanic & Team-Pool Audits** | `diag_v11_v12.py` (0 dead inputs, Gen 1 mechanic probes, 18,587-team sanitizer) | `@MissingNoZero`, `@open-cover` |
