# Exhaustive Session Handoff — Gen 1 OU (RBY) Self-Play Pokémon AI (`v1 → v12_oak`)

> **Generated:** 2026-12-21 | **Session Span:** 2026-12-07 through 2026-12-21  
> **Git Repo:** `/Users/macuser/mcts_better_eval/metamon` (`main`, `HEAD = cb9186f4`, synced with `origin/main`)  
> **Scope:** Complete technical handoff covering all project evolution from **`v1` onward** (excluding pre-`v1` work) and every experiment, bug fix, benchmark, research synthesis, and open action from this 14-day session.

---

## 1. Executive Status & Immediate State (Start Here)

### Where Everything Stands Right Now
- **Codebase (`origin/main` @ `cb9186f4`):** Fully updated with the **`v12` (`35.4M` total / `~25M` active)** `LoxiasModel`, backward-compatible `libpkrl` ABI (`FLOATS=592`), fused CUDA rollout/training kernels (`~6,750 dec/s` on 1× RTX 3090, `90–98%` GPU busy), tightened self-pruning league (`wr_cap=0.55` on both Uniform & PFSP, unpinned `s0`, `--pool-min-iter`), and the newly pushed **`oak`-matched clean RL recipe (`cb9186f4`)**.
- **Vast.ai RTX 3090 State (`/root/work/`):**
  - `/root/work/v11/rl/swa.pt` — Finished 8-ckpt SWA of 3,400-iter **`v11`** (`17.7M`, `53.1% T=1 / 51.0% T=0` vs `base` at `iter 3000`).
  - `/root/work/v12/rl/` — Completed `iter 0 → 2225` (including permanent `ema_800.pt`, `ema_1000.pt`, ..., `ema_2200.pt` and `latest.pt`).
    - Peaked vs `base` at `iter 600–800` (`51.7% / 51.6%` T=0, `50.0% / 50.3%` T=1) and vs `v11` at `iter 1000` (`59.6%` T=0 / `57.3%` T=1 — partially due to `s0` ancestor-farming in the old 80%-league pool).
    - After evicting `s0..s650` and turning off `MMD_KL` at `iter 1000`, `v12` plateaued from `iter 1350 → 2225` (`s1350: 50–51%` over 113k games; `T=0 vs base = 51.7%`, `T=1 vs base = 47.7%`, `T=0 vs v11 = 51.2%`) with entropy permanently stuck at **`H = 0.745` (`Hn = 0.392`)**.
  - **Root Cause Identified & Fixed (`cb9186f4`):** `v12` rescaled advantages `3×` down to `ADV_TARGET_RMS=0.15` while keeping `oak`'s full `KL_BEHAVIOR=0.10` and `ATTACK_SWITCH_MAGNET=0.005`, making **both** regularizers `3×` too strong and locking the QRE fixed point at `H ≈ 0.745`. Meanwhile `q_spread` (`sp=0.002, r=+0.02`) was dropping 50% of transitions nearly at random, and `T ∈ [0.4, 1.6]` + `opp_dropout` + `opp_param_noise` blurred equilibrium.
- **Immediate Ready-to-Run Launch Command (`v12_oak` branching cleanly from `ema_1000.pt`):**
  ```bash
  cd /root/metamon
  unset MMD_KL KL_BEHAVIOR ENTROPY_FLOOR ATTACK_SWITCH_MAGNET
  OUT=/root/work/v12 bash selfplay/launch_v12_vast.sh stop
  git pull
  OUT=/root/work/v12_oak \
  INIT=/root/work/v12/rl/ema_1000.pt \
  bash selfplay/launch_v12_vast.sh
  tail -f /root/work/v12_oak/vast.log
  ```
  *(Note: `/root/work/v12/rl/ema_800.pt` is also available and scored slightly higher vs `base` — `51.6% T=0 / 50.3% T=1` vs `ema_1000.pt`'s `49.7% / 48.9%` — if preferring to branch from `ema_800.pt`.)*

---

## 2. Project Evolution Summary (`v1 → v12_oak`)

### Benchmark Anchors Used Across All Runs
- **`w10000` (`selfplay/models/weights_10000.pt`):** Fixed `1.3M` recurrent reference anchor.
- **`v1` (`selfplay/models/v1_ema_5500.pt` / `selfplay_v1.pt`):** First `7.6M` recurrent self-play checkpoint.
- **`base` (`selfplay/models/soup_second_half.pt`):** Strongest recurrent `v2b` EMA weight-soup (**strictly held out of `v12`'s training league** as our primary out-of-distribution benchmark!).
- **`v11` (`/root/work/v11/rl/swa.pt` on Vast):** `17.7M` stateless SwiGLU `LoxiasModel` SWA checkpoint.

### Complete Generation Table (`v1 → v12_oak`)

| Gen | Script / Checkpoint | Params | Core Architecture & Features | Training Recipe & Key Breakthrough | Headline Benchmark |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **v1** | `train_selfplay.py`, `selfplay_v1.pt`, `v1_ema_5500.pt` | `7.6M` | Recurrent Transformer + battle-log reader over Zig `pkmn/engine` (`libpkrl`, `78dc891`) | First Ataraxos-style PPO self-play (`4096×16`), `--filter-quantile 0.5`, `kl_behavior=0.10`, uniform magnet `0.05/i^0.3`, `100%` latest SP | `~58%` vs `w10000` (`v1` anchor) |
| **v2 / v2b** | `run_v2.sh`, `soup_second_half.pt` (`base`) | `~8.0M` | `v1` + Gen 1 `--damage-matrix` + dedicated `3×512` value head | `--value-all`, `--chunk 16`, 30-iter 10× value warmup, 95th-pct winsorized adv + RMS rescale, `100%` latest SP, `kl_behavior=0.10`; `v2b` 70/30 `superpool`/`hl_05_26` + halved magnet (`~0.0045→0.003`); second-half EMA weight soup | Strongest recurrent model (**`base`** anchor) |
| **v3 – v4** | `run_v3_forks.sh`, `launch_v4.sh`, `launch_15m.sh` | `8M–15M` | Public extras, gated memory, 15M `grow_depth` test | Determinized Gumbel ExIt (found reverse-KL stable, forward-KL exploded entropy), AIVAT luck probe, R-NaD/PFSP, **MuonAdamW**, KataGo end-state aux, automated `bootstrap.sh` | Established Muon, KataGo aux, & PFSP |
| **v5 – v6.5** | `loxias_model.py`, `launch_v5.sh` → `launch_v65.sh` | `8.5M` | **Stateless** 19-token entity Transformer (`d=320, L=8, ff=896`, `pair_bias`, `QK-Norm`, `last_turn`, `belin@3`, softcap `30`) | Born-Again online DAgger distillation (`distill_v65.py`) → Anchored/MMD PPO, WSD+SWA, 3-way equal team pool (`superpool` 925 + `hl_05_26` 9,368 + `strong_teams2` 8,294 = 18,587 teams), scenarios + exact 1v1 rescoring | Replaced recurrent stack; 3× cleaner scaling & fast leaf evals |
| **v7 – v8.5** | `train_v7.py`, `launch_v8_5.sh` (`v8.5/rl/swa.pt`) | `8.5M–9.5M` | `v6.5` + shrink-and-perturb (`v8`) + `MoLE` residual actor head (`v8.5`, `98cd4c61`) | `v8.5` SWA (`iter 2399`, `logp` ensemble test): `53.2% T=0 / 52.5% T=1` vs `base`, `72.5%` vs `w10000` (standalone `v8.5` `iter 2399`: `50.5%` vs `base`, `51.8%` vs `v7`, `70.7%` vs `w10000`) | Strongest `8.5M` stateless checkpoint; exposed PPO searchability limits |
| **v9 / v9.5** | `train_v9.py`, `launch_v9_vast.sh` | `8.5M` | `LoxiasModel` + `K=4` Randomized-Prior MC value heads (`5be1392e`, `125af4aa`) | **7-part Searchability PPO:** `T ∈ [0.4, 1.6]`, `40/40/20` Elo-gated league, `Hn ≥ 0.25`, opp dropout + param noise, random-turn `T=3` bursts, EMA consistency `k=(1,2,4)`, 1% 1-ply CF Nash; `v9.5` tested 12% active 1-ply QRE ExIt | Plain `v9` `ema_2800`: `48.1%` vs `base`, jumped to **`53.8% ± 1.6`** (`+26.5 Elo`) under `pdeep_qre(d=3, w=8)`! |
| **v10** | `launch_v10_vast.sh` (`39cf7606`, `ce24e364`) | `17.5M` | `d=384, L=8, ff=1024`, **SwiGLU + Pre-RMSNorm**, `S_4×S_5` equivariance, `Q·K` policy, Gen 1 features, Expected SARSA `Q` | Up-distill from `base` → Muon PPO + Exp3 adaptive teams; solved PyTorch 2.14 / CUDA 13.4 (`nv26.08`) Inductor `amax`/`-inf` backward NaNs (`diag_v10_cuda.py`) | Scaled stateless net 2× cleanly; `47.7%` vs `base` at `it 400` before pivoting to `v11` |
| **v11** | `launch_v11_vast.sh` (`v11/rl/swa.pt`) | `17.7M` | `v10` + **`gen1_priors`**: **`true opp_act_mask` fix**, `S_6` opp symmetry, **`K=16` Bayesian set posterior**, `L200` crits, `6×6` speed order, 1v1 race & safe switch-in | Unbiased **`HT 35/25`** subsampling, disabled `forced_skip`/`async_collect`, raised `MMD_KL=0.04@0.9995` at `it 1000` to stop oscillation; trained 3,400 iters + 8-ckpt SWA | `iter 3000`: **`53.1%` T=1 / `51.0%` T=0** vs `base`, **`62.5%` / `60.3%`** vs `v1`, **`69.3%`** vs `w10000` |
| **v12** | `launch_v12_vast.sh` (`90b5d640` → `1ba60adc`) | `35.4M` (`~25M` active) | **`d=512, L=6, ff=1536`**, `manual_attn`, `val_layer=4` split, `side_pool`, `5 S_5` switch tokens (`N=24`), `opp_pol_10`, **51-bin HL-Gauss**, **rank-32 `joint_q [9×10]`**, `v12` aux + `priv_critic`, **`FLOATS=592`** public reveal symmetry + `3×11` ring buffer | Stage 0 up-distill from `v11/rl/swa.pt` → `oak` `q_spread` 50%, decoupled critic/Q minibatches, `priv_critic` GAE, `gamma=0.9998`, `TD λ=0.6`, HoF league, fused CUDA kernels (`90–98%` GPU busy, `6,750 dec/s`) | `it 800`: **`59.5%` T=0** vs `v11`, **`51.6%` T=0 / `50.3%` T=1** vs `base`, **`70.6%`** vs `w10000`; plateaued at `H=0.745` (`it 2200`: `51.7% T=0 / 47.7% T=1` vs `base`, `51.2%` vs `v11`) |
| **v12_oak** | `launch_v12_vast.sh` (`cb9186f4`, ready to launch) | `35.4M` (`~25M` active) | Same `v12` model initialized from `ema_1000.pt` (or `ema_800.pt`) | **`oak`-matched clean RL:** `ADV_TARGET_RMS=0.45`, `KL_BEHAVIOR=0.10`, `MMD_KL=0.0`, `as_mag=0.003`, `T=1.0`, zero opp noise, `MC_RAND=0.05`, unbiased `HT 35/25`, `70%` latest SP + `15/15` recent `n=8` pool (`wr_cap=0.55`) | Ready to launch into `/root/work/v12_oak` |

---

## 3. Detailed Chronological Log of This Session (Dec 7 – Dec 21, 2026)

### Phase A — `v8.5` Speedups, MoLE Actor Head, & Search Explorations on `v7` (Dec 7 – Dec 10)
1. **Zero-Drift Optimization Discipline (`1f9c5330` → `be866e32` → `5e289785`):**
   - An initial speedup patch accidentally altered training parameters and was immediately reverted; replaced with strictly zero-drift speedups (`5e289785`) reaching `~17k dec/s` on `v8.5`.
   - **Hard rule learned:** Never silently alter any training hyperparameter during an optimization pass.
2. **`v8.5` Residual MLP + MoLE Actor Head (`98cd4c61`):**
   - Added a Mixture-of-Logistic-Experts policy head with distillation warmup from `v7 ema_3199.pt`.
   - Reached `iter 2399` (`50.5%` vs `base`, `51.8%` vs `v7`, `55.2%` vs `v8`, `70.7%` vs `w10000`), then cooled down and built `v8.5/rl/swa.pt`.
   - Tested probability vs log-probability ensembling (`logp` ensemble of `v7 + v8.5` hit **`53.2% ± 0.8` T=0 / `52.5% ± 0.8` T=1** vs `base` and **`72.5%`** vs `w10000` over 4,000 games).
3. **Test-Time Search Studies on `v7` & Why Expectimax Failed (`889ab8d5`, `72da3eeb`, `e730e31d`):**
   - Tested PUCT, expectimax, progressive deepening, QRE, MMD, and `pikl` against `base` (`soup_second_half.pt`).
   - **Key finding:** Expectimax / naive best-response search improved `v7` vs `v7` (`+4–6%`) by exploiting `v7`'s own quirks, **but failed to transfer against orthogonal `base`**; discarded expectimax going forward and shifted focus to **non-exploiting equilibrium searches** (`pdeep_qre`, `pdeep_nash`, `oak` ExMMD) and fixing PPO's "exploitative policy" root cause.
4. **Weight-Space Optimization (`Theta`) Side Experiment (Dec 10):**
   - Tested `weightspacelabs.ai/theta` locally on `v7` and compared against extra Adam steps; cleaned up temporary experiment files afterward (leaving `~/Downloads/model.safetensor` untouched for user).

### Phase B — Pure ExIt on Colab & the Pivot to `v9`/`v9.5` Searchable PPO (Dec 11 – Dec 17)
1. **Pure ExIt on Google Colab (`train_exit.py`, `40fd2a6d` → `f5e66a86` → `2d184a5d`):**
   - Ran `v1_ema_5500_qre` (`500` iters): `T=0 vs v1` climbed to `54.7%` and search litmus (`EMA+search vs EMA`) hit `60.0%`, **but** `T=0 vs base` only reached `43.5%` (`T=1` `36.2%`) — far slower per GPU-hour than PPO.
   - Ran `base_soft_qre` (softened `soup_second_half` + entropy floor): reached `50.2% T=0` vs `base` at `iter 100`; under `pdeep_qre(d=3, w=8)` hit `52.4% ± 2.5` vs `base` (`48.9%` at `d=2, w=4`).
   - Built `eval_exit_search.py --sweep-robust` (12 non-exploiting search setups); `minimax_cvar` beat `asym_mmd_pikl` at `d=2` (`49.3%` vs `48.2%`).
   - **Conclusion:** Pure ExIt is too slow per compute dollar for raw policy improvement; use PPO for bulk training and reserve equilibrium search for test time (matching expert Discord consensus).
2. **`v9` 7-Part Searchability PPO (`4344f48e`, `5be1392e`, `af18ce89`):**
   - Built `train_v9.py` specifically to make PPO checkpoints **searchable**: `T ∈ [0.4, 1.6]`, `40/40/20` league (`n=32`), `Hn ≥ 0.25`, opp dropout + param noise, random-turn `T=3` bursts + `K=4` Randomized-Prior MC heads, multistep EMA consistency `k=(1,2,4)`, and 1% 1-ply counterfactual Nash (`cf1p`).
   - **Breakthrough search scaling on `v9 ema_2800.pt` (1,000 paired games vs `base`, unseen seed `77777`):**
     - Plain `v9`: `48.1–48.6% ± 1.6` vs `base`
     - `pdeep_nash(d=1, w=4, T=0)`: **`52.7% ± 1.6`** (`+18.5 Elo`, `37.7 ev/d`) — **but `pdeep_nash(d=2)` regressed to `49.1%`** due to discontinuous Nash sensitivity on noisy leaf values!
     - `pdeep_qre(d=2, w=4, T=0)`: **`52.6% ± 1.6`** (`+18.4 Elo`, `85.7 ev/d`)
     - `pdeep_qre(d=3, w=8, T=0)`: **`53.8% ± 1.6`** (`+26.5 Elo`, `332.1 ev/d`) — **`+5.7%` pure test-time search gain against an unseen orthogonal opponent!**
3. **`v9.5` Hybrid Active ExIt (`125af4aa`, `fe4ca281`, `dddb5181`):**
   - Tested 12% active 1-ply QRE searched games inside PPO (`iter 800` on Colab: `48.9% T=0 / 46.7% T=1` vs `base`, `69.3%` vs `w10000`), confirming active 1-ply ExIt didn't justify its slowdown vs scaling model + physics. Migrated off Colab onto Vast.ai RTX 3090.

### Phase C — `v10` Lever-2 Scaling & `v11` Gen 1 Physics (`17.7M`, `53.1%` vs `base`) (Dec 18 – Dec 20)
1. **`v10` Lever-2 (`39cf7606` → `21d03d84`):**
   - Scaled `LoxiasModel` 2× to **`17.5M`** (`d=384, L=8, ff=1024`) with Pre-RMSNorm SwiGLU, exact `S_4 × S_5` equivariance, `Q·K` matchup policy, zero-ABI Gen 1 features (`PP==0` cliff, 0-PP-masked damage, OHKO/2HKO/50%, Counter), Expected SARSA `Q`, and `TeamExp3` across all 18,587 teams.
   - **Critical CUDA Systems Bug Solved (`d64ff79c`, `dbfb7d69`, `ce24e364`):** Built `diag_v10_cuda.py` (5-second NaN pinpointer) and isolated a PyTorch `2.14` / CUDA `13.4` (`nv26.08`) TorchInductor `bf16` backward `NaN` caused specifically by `amax` + `-inf` masking under `torch.compile`. Fixed via finite masking + smooth self-gated pooling + `F.embedding` for `role_types` → 0 NaNs at full compiled `bf16` speed.
   - Replaced `SIGTERM` with `SIGKILL` in Vast launcher `stop` for instant process shutdown (`44b18394`).
2. **`v11` Gen 1 Priors, `opp_act_mask` Fix, & Anti-Oscillation (`ecb5e3be` → `6f15c62c`):**
   - Fixed major bug: in `rnative.zig`, opponent slots are species-sorted (NOT active-first!) → added `true opp_act_mask`, `S_6` opp symmetry, and true active opp token in `pol_q`.
   - Added pure-PyTorch `gen1_priors`: **`K=16` Bayesian RBY OU set posterior**, exact Gen 1 **`L200` crit calc**, min/max roll KO/2HKO, accuracy-weighted damage, `6×6` effective speed order, status immunities, 1v1 race, safe switch-in, sleep wake probabilities, and sweeper/boom features.
   - Added unbiased **`1/p` Horvitz-Thompson advantage subsampling (`35%` top `|adv|` + `25%` random rest → `~52%` kept)**; disabled `forced_skip` (GPU sync stall) and `async_collect` (1-iter lag KL bounce) (`84cf1800`).
   - Observed textbook oscillation at `iter 600 → 1000` (`T=1 vs base`: `51.0% → 49.0% → 50.9%`; `T=0 vs base`: `49.8% → 52.4% → 50.1%`). Fixed `MMD` slow-EMA resume init (`6f15c62c`) and raised `MMD_KL=0.04@0.9995` mid-run at `iter 1000`.
   - **Final `v11` Eval (`iter 3000`, 2,000 games/cell):**
     - `T=1 vs base`: **`53.1% ± 1.1`** (`1062-936-2`) | `T=0 vs base`: **`51.0% ± 1.1`** (`989-951-60`)
     - `T=1 vs v1`: **`62.5% ± 1.0`** | `T=0 vs v1`: **`60.3% ± 1.1`**
     - `T=1 vs w10000`: **`69.3% ± 1.0`** | `T=0 vs w10000`: **`62.4% ± 1.0`**
     - Averaged last 8 checkpoints into `/root/work/v11/rl/swa.pt`.

### Phase D — Deep Prior-Art Research, Bot Catalog, & Documentation Overhaul (Dec 19 – Dec 21)
1. **Fresh `pokemon-labs/oak` Pull (`/Users/macuser/mcts_better_eval/oak`):**
   - Cloned latest `oak` (`rby5` `18.8M` `d=512 L=6 ff=1024`, `train_rby5.py`, `oak/docs/search.md`, `oak/src/oak/search/mmd/solver.py`, `rby5.py`, `rd_rby5.py`).
   - Verified `oak` search results (`d4r4b1k3x3_team`: **`+228 Elo`** vs vanilla, `d4r4b2k1x1_team`: **`+181 Elo`**), verified Ataraxos paper used test-time search only (no train-time search), and analyzed `oak`'s pre-transition `q_spread` subsampling and pure `100%` self-play RL recipe.
2. **206-Repo GitHub Showdown Bot Catalog & 6 Cloned Elite Bots:**
   - Audited 206 non-duplicate GitHub Pokémon Showdown AI repos ([showdown_ai_bots_catalog.md](file:///Users/macuser/mcts_better_eval/showdown_ai_bots_catalog.md)), profiled `butter76/CatGPT` (Smolgen, Keel Norm, LKS, optimistic policy), then filtered strictly to non-baseline projects claiming `≥ 2300` Gen 9 Randbats or `≥ 55%` vs Foul Play/Tauros/Kakuna.
   - Cloned all **6 surviving repos + GitHub release model weights** into `/Users/macuser/mcts_better_eval/reference_bots/`:
     - `lhick2108_pokemon-showdown-bot` (+ paper PDF)
     - `Gurasees_pokemon-showdown-rl` (+ 6× `14.5M` `.pt` checkpoints incl. `learner_update_011850.pt`, `024381.pt`)
     - `harrison-barnes_metapodV0` (+ #1 Gen 1 OU `mpr2_00300.pt`, `spec2_00200.pt`, `v7_300.pt`)
     - `JGoodlad_gen3ai`, `phakeoA_Victory-Dance`, `Nolelle_pokemon-vgc-ai` (+ 5 `.pt` checkpoints).
3. **Full 66-Page Discord Archive Audit + 8 Unmined Expert Gists:**
   - Systematically parsed all 66 pages (32,044 messages, Nov 1 – Dec 19, 2026) of `/Users/macuser/Downloads/general/` via parallel subagents + downloaded 8 previously unmined expert GitHub gists (`@batista`/`pkmnbotguy` & `@wildfire111`: `v10_blueprint`, `brain_in_a_jar`, `active_search_training`, `exmmd_singles`, `coarse_to_fine_chance`, `whitebox_17models`, `aux_heads_ranked`, `speedup_26x`, plus *Making PPO Play Less Exploitatively*).
4. **Safe Human Exploitation Report (`974b3323`, `5c2baf60`):**
   - Authored [docs/REPORT_HUMAN_EXPLOITATION.md](file:///Users/macuser/mcts_better_eval/metamon/docs/REPORT_HUMAN_EXPLOITATION.md) with 21 verified academic links (`piKL`, `DiL-piKL`, `Cicero`, `Maia`, `Maia-2`, `Stylometry`, `RNR`, `DBR`, Ganzfried & Sandholm, Prime-Safe $\epsilon$-Equilibria, `CS-RNR`, `SAD` `arXiv:2608.09954`, `Bayes' Bluff`, Bard et al. AAMAS 2013, `MMD`, `Ataraxos`, `Metamon`, `PokéChamp`).
5. **Repo Docs Cleanup & Pruning (`7bf3291b`, `594be5b1`, `1e1e791b`, `5c2baf60`):**
   - Deleted upstream `metamon/README.md`, moved all project docs into `metamon/docs/`, created [docs/DEVLOG.md](file:///Users/macuser/mcts_better_eval/metamon/docs/DEVLOG.md), pruned all 30 already-shipped `v11`/`v12` items out of `REPORT_MODEL_ARCHITECTURE.md`, `REPORT_MODEL_INPUTS.md`, `TODO_ataraxos.md`, `MODEL_FEATURES_TODO.md`, and `SEARCH_VARIANTS_TODO.md` (archiving their provenance in `DEVLOG.md`), and merged 14 newly discovered gist + human-exploitation ideas into the active reports.
   - *(Note: User flagged an external paper read during the session as an impostor; 100% of references and scratch files were reverted and deleted in `594be5b1`.)*

### Phase E — `v12` Architecture Build, GPU Overhaul, Live Run (`iter 0 → 2225`), & `v12_oak` Diagnosis (Dec 20 – Dec 21)
1. **Stage 0 Diagnostic Audit (`diag_v11_v12.py` on `v11/rl/swa.pt`):**
   - `0` dead inputs across all 8 input layers; `0.0–0.1%` SwiGLU saturation; clean weight straightness (`S_m = 0.80–0.92`); `0` illegal teams across all 18,587 teams.
   - **Exposed two huge flaws in `v11`:** (1) `oppact`/`aux` trunk gradient was **`5.91× g_pol`** (`g_pol=0.744, g_val=0.008, g_aux=4.400`) → fixed in `v12` via `aux_trunk_scale=0.35`; (2) `v11`'s Expected SARSA `q_spread` was flat (`mean = 0.00142, r = 0.049`) → motivated decoupled critic/Q minibatches.
2. **`v12` Implementation (`90b5d640`, `811f502f`, `44835912`, `f1d165c7`, `2f5e9ae3`, `a9df803f`):**
   - **ABI v12 (`FLOATS=592`, 0 hidden-info leaks):** `own_revealed_mon[6]`, `own_revealed_move[6,4]`, `own_unrevealed_frac`, `turns_since_progress`, `3×11` public ring buffer + `hist_depth`, `random_lead_frac=0.15`, `turn_offset_frac=0.10`.
   - **`v12` Model (`35.44M` total / `~25M` active):** `d=512, L=6, ff=1536`, `manual_attn`, `val_layer=4` split (+ 33% faster `forward_value`), `side_pool`, `5 S_5` switch tokens (`N=24`), `opp_pol_10`, 51-bin HL-Gauss (`sigma_ratio=1.5`, excluded from Muon), rank-32 dueling bilinear `joint_q [9×10]`, `v12_aux_heads` (`pp_usage`, `pp_margin`, `turn_outcome`, `volatility`), and detached `priv_critic`.
   - **Throughput & Stability Fixes (`2f5e9ae3`, `a9df803f`):**
     - Fused learner+SP actor (`_act_forward_merged_q`), fused compiled EMA+`priv_critic`, compiled critic feature extraction + fused CUDA AdamW, `GAMES=6144×32` → **`90–99%` GPU busy on RTX 3090 (`6,240 → 6,780 dec/s`, `18.0 GiB` VRAM)**.
     - Fixed `priv_critic` pollution of student `tgt_v` (strictly `adv_v` only!), eliminated iter-11 TorchDynamo recompile, disabled 1-sided early resignation (asymmetric survival bias), smoothed HL-Gauss `sigma_ratio=1.5`.
   - **Vast GPU Cost Analysis:** Benchmarked RTX 3090 vs 4090/5090/L40S/A100/H100 and 5080/4080/5070Ti/3080; confirmed the cheap Vast RTX 3090 wins performance-per-dollar.
3. **Complete `v12` Live Eval Trajectory (`iter 0 → 2200`, 2,000 paired games/cell):**

| Iter | `T=1 vs v11` | `T=0 vs v11` | `T=1 vs base` | `T=0 vs base` | `T=1 vs v1` | `T=0 vs v1` | `T=1 vs w10000` | `T=0 vs w10000` | Key Notes |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **0** | 44.1% | 49.0% | 48.1% | 47.9% | 56.5% | 55.9% | 66.5% | 63.0% | Post-Stage-0 distill from `v11/rl/swa.pt` |
| **200** | 52.1% | 55.3% | 48.1% | 48.8% | 59.6% | 57.5% | 68.1% | 65.6% | Teacher KL `0.02→0` retired; `H=0.764` |
| **400** | 54.3% | 57.2% | 47.6% | 50.6% | — | — | — | — | Rapid climb vs `v11` (`s0` in 80% league!) |
| **600** | 56.2% | 58.6% | 50.0% | **51.7%** | 59.5% | 59.3% | 69.5% | 64.5% | Surpassed 3,000-iter `v11` `T=0 vs base` (`51.0%`) |
| **800** | 56.8% | 59.5% | **50.3%** | **51.6%** | 59.1% | **60.3%** | **70.6%** | 64.6% | Peak balanced snapshot (`ema_800.pt`) |
| **1000** | **57.3%** | **59.6%** | 48.9% | 49.7% | **60.5%** | — | — | — | Early `v11`-lineage drift; pruned `s0..s650`, `MMD_KL=0`, `KL_BEH=0.10`, `70%` SP |
| **2200** | 49.4% | 51.2% | 47.7% | **51.7%** | 58.5% | 60.0% | 69.6% | **65.4%** | **Stalled since `it 1350`** (`s1350=50%`, `H=0.745`, `cf` drifted `0.007→0.036`, `-4.0%` `T=1` lag!) |

4. **The Three Critical Diagnostic Findings From `iter 1000 → 2225`:**
   - **Finding 1 (`s0` Ancestor-Farming Confirmed):** Under the initial `40/40/20` league (`POOL_WR_CAP=0.62`, `s0` hard-pinned, PFSP not enforcing `wr_cap`), `v12` played hundreds of thousands of games against `s0..s200` (`v11` clones). The instant `s0..s650` were evicted at `iter 1000` (`f1435444`), `v12 vs v11` dropped from `59.6% → 51.2%` while `T=0 vs base` rebounded to `51.7%`. **Never use `vs v11` alone as a headline benchmark; trust strictly unseen anchors (`base`, `v1`, `w10000`, `MetapodV0`, `oak`).**
   - **Finding 2 (Why `H` Froze at `0.745` & `v12` Stalled `iter 1350 → 2225`):** Inspecting `train_v9.py` + `oak/src/oak/rl/train_rby5.py` proved that `ADV_TARGET_RMS=0.15` shrank advantages **`3×`** below `oak`'s raw `~0.45` RMS while keeping `KL_BEHAVIOR=0.10` and `as_mag=0.005` at full `oak` scale — **tripling** effective regularization and locking QRE entropy at `H = 0.745` (bleeding `-4.0%` on `T=1 vs base` relative to `T=0`!). Simultaneously, `q_spread` (`sp=0.002, r=+0.02`) was dropping 50% of transitions essentially at random.
   - **Finding 3 (`v12_oak` Fix Pushed in `cb9186f4`):** Set `ADV_TARGET_RMS=0.45`, `ATTACK_SWITCH_MAGNET=0.003`, `KL_BEHAVIOR=0.10`, `MMD_KL=0.0`, `TEMP_MIN=1.0`, `TEMP_MAX=1.0`, `OPP_DROPOUT_FRAC=0.0`, `OPP_PARAM_NOISE=0.0`, `MC_RAND_FRAC=0.05`, `Q_SPREAD_KEEP=0.0`, `HT_TOP_FRAC=0.35`, `HT_LOW_FRAC=0.25`, `LAMBDA_ADV=0.55`, `LAMBDA_VALUE=0.60`, `LR_MAX=6e-5`, `LR_WARMUP=20`, `70%` latest SP + `15/15` recent `n=8` pool (`wr_cap=0.55`), and auto `VALUE_WARMUP=0 / TEACHER_KL=0` when branching via `INIT`.

---

## 4. Workspace & Repository File Map

### Git-Tracked Core Files (`/Users/macuser/mcts_better_eval/metamon/`)
- **Training & Model Code:**
  - `selfplay/py/loxias_model.py` — `LoxiasModel` (`v5 → v12`), `v12_features`, `manual_attn`, `val_layer`, `side_pool`, `switch_tokens`, `opp_pol_10`, 51-bin HL-Gauss, rank-32 `joint_q`, `v12_aux_heads`, `priv_critic`.
  - `selfplay/py/train_v9.py` — Main RL trainer (`v9 → v12_oak`): fused actor/EMA/critic, `LeagueOpponentPool` with `prune()` + shared `wr_cap` on Uniform & PFSP, HT + `q_spread` subsampling, `priv_critic` GAE, `TeamExp3`, WSD + SWA.
  - `selfplay/py/distill_v65.py` — Stage 0 Born-Again DAgger distillation (compiled 50%-slice DAgger).
  - `selfplay/py/muon.py` — `MuonAdamW` with `emb_lr_mult`, `policy_lr_mult`, and HL-Gauss/calibrated-head exclusion.
  - `selfplay/py/gen1_tables.py` — Exact Gen 1 lookup tables + `K=16` canonical RBY OU set priors.
  - `selfplay/py/diag_v11_v12.py` — Stage 0 7-point diagnostic & 18,587-team sanitizer.
  - `selfplay/py/eval_exit_search.py` & `selfplay/py/exit_search.py` — Test-time search harness (ready for Phase 1 `oak` ExMMD upgrade).
  - `selfplay/zig/src/env.zig`, `selfplay/zig/src/rnative.zig`, `selfplay/py/pkrl.py` — Zig `pkmn/engine` (`78dc891`) wrapper (`FLOATS=592`).
  - `selfplay/launch_v12_vast.sh` — Production Vast launcher (`run|stage1|diag|status|stop|cooldown|swa|eval|search`), now defaulting to `v12_oak` (`cb9186f4`).
- **Living Documentation (`metamon/docs/`):**
  - [docs/DEVLOG.md](file:///Users/macuser/mcts_better_eval/metamon/docs/DEVLOG.md) — Complete `v0 → v12` evolution + 30-item shipped prior-art provenance appendix.
  - [docs/REPORT_MODEL_ARCHITECTURE.md](file:///Users/macuser/mcts_better_eval/metamon/docs/REPORT_MODEL_ARCHITECTURE.md) — Unimplemented `v13+` architecture, optimizer (`Split-NorMuon/CWD/DAPO`), AST, white-box Elo predictors, ranked aux heads, `16×64` Triton attn, and NFSP `π_avg` ideas.
  - [docs/REPORT_MODEL_INPUTS.md](file:///Users/macuser/mcts_better_eval/metamon/docs/REPORT_MODEL_INPUTS.md) — Unimplemented `v13+` input/ABI ideas.
  - [docs/REPORT_SEARCH.md](file:///Users/macuser/mcts_better_eval/metamon/docs/REPORT_SEARCH.md) — Complete test-time search blueprint (`oak` two-sided Bayesian Joint ExMMD, RD, opponent-uncertainty penalties, Batched Side-1 POV "Brain in a Jar" priors `+4.35–6.39%`, `exMMD` world-RNG clairvoyance fix, KO-boundary binary splits).
  - [docs/REPORT_HUMAN_EXPLOITATION.md](file:///Users/macuser/mcts_better_eval/metamon/docs/REPORT_HUMAN_EXPLOITATION.md) — Safe human exploitation roadmap (`piKL`, `DiL-piKL`, RNR, Gift-Accounted + Prime-Safe $\epsilon$-floor, `CS-RNR`, `SAD`, `Maia-2`, Stylometry, 21 verified papers).
  - [docs/TODO_ataraxos.md](file:///Users/macuser/mcts_better_eval/metamon/docs/TODO_ataraxos.md) — Pruned Ataraxos backlog.

### Workspace-Root Artifacts (`/Users/macuser/mcts_better_eval/`)
- [MODEL_FEATURES_TODO.md](file:///Users/macuser/mcts_better_eval/MODEL_FEATURES_TODO.md) & [SEARCH_VARIANTS_TODO.md](file:///Users/macuser/mcts_better_eval/SEARCH_VARIANTS_TODO.md) — Pruned, up-to-date master checklists.
- [DISCORD_RESEARCH_SYNTHESIS.md](file:///Users/macuser/mcts_better_eval/DISCORD_RESEARCH_SYNTHESIS.md) — Structured synthesis of the 66-page Discord archive.
- [showdown_ai_bots_catalog.md](file:///Users/macuser/mcts_better_eval/showdown_ai_bots_catalog.md) & `.json` — 206-repo GitHub catalog.
- `/Users/macuser/mcts_better_eval/oak/` — Fresh clone of `pokemon-labs/oak` (`rby5` + ExMMD/RD reference implementation).
- `/Users/macuser/mcts_better_eval/reference_bots/` — 6 cloned elite non-baseline bots + downloaded `.pt` release weights (`MetapodV0`, `Gurasees`, `lhick2108`, `JGoodlad`, `Victory-Dance`, `Nolelle`).

---

## 5. Pre-Existing Dirty Files & Operational Constraints (CRITICAL)

### Pre-Existing Dirty / Untracked Files in `metamon/` — **DO NOT TOUCH OR STAGE**
Never `git add -A` or `git checkout` in `metamon/`; always stage specific files by name. Leave all of these untouched:
- Modified: `duel/README.md`, `duel/harness/src/{main,public_state,rmodel,search,universe}.zig`, `duel/tools/check_rmodel.py`, `selfplay/launch_15m.sh`
- Untracked: `HANDOFF_recurrent_model_and_search.md`, `selfplay/exit_bench/`, `selfplay/py/{eval_exeggcute.py,exeggcute_batch_server.py,test_exeggcute_adapter.py,test_tree.py}`, `selfplay/teams/strong_teams2/`

### User Preferences & Operational Rules
1. **Multiline bash commands ONLY** when giving shell snippets to the user (never inline one-liners or fragile `python -c` inline file edits — commit & push real code changes cleanly).
2. **Never silently change training hyperparameters** during throughput/optimization edits.
3. **Never touch `base` (`soup_second_half.pt`) in the training league** — keep it strictly held out as our primary OOD benchmark.
4. **Local MacBook SSD note:** Checked on 2026-12-21 (`APPLE SSD AP0512Z`, 512 GB, SMART Verified, 0 errors): `8.504 TB` written over 32.8 days uptime (`~260 GB/day`, `2.48 GiB` swap active — worth keeping an eye on memory/swap pressure, not an emergency).

---

## 6. Prioritized Next-Session Roadmap

1. **Priority 1 — Launch & Monitor `v12_oak` (`OUT=/root/work/v12_oak`, `INIT=/root/work/v12/rl/ema_1000.pt` or `ema_800.pt`):**
   - Verify in `vast.log`: `x0.450` adv scale, `ht ...` (~52% kept), `T=[1,1]`, `league=15/15/70 (n=8,cap=0.55)`, `as_mag=0.003`, no `mmd=...` tag, `~6,700 dec/s`.
   - **Success gate (`iter 200 → 800`):** `H` glides smoothly down from `0.73 → ~0.50–0.60` (`p99` climbs `10% → ~18–25%`), `T=1 vs base` jumps past **`52–54%+`** (closing the `-4.0%` gap to `T=0`), `T=0 vs base` pushes **`53–55%+`**, and `lg(...)` stays strictly age-monotonic.
   - Run **WSD Cooldown (400 iters) + SWA (`launch_v12_vast.sh cooldown 400`)** once `v12_oak` peaks, then run a 4,000-game eval against `base`, `v11`, `v1`, `w10000` (and wire up `MetapodV0` as a new external benchmark!).
2. **Priority 2 — Build Phase 1 Test-Time Search on `v12` (`eval_exit_search.py`, Target `+120–228 Elo`):**
   - Implement `oak`-style **Two-Sided Bayesian Joint ExMMD** (`3×3` types `A0..A2 × B0..B2`, `rounds=4`, `budget=512..1024`, `eta=1.0`, `shrink=1` toward `v12` `joint_q [9×10]`, `val_layer=4` early-exit `forward_value`, `temp=1.0` + `p < 1/N` clipping).
   - **Mandatory Day-1 Upgrades from `REPORT_SEARCH.md` §6:**
     - Decouple world index and RNG rolls (`rolls_per_world >= 4` — eliminates the `exMMD` world-RNG clairvoyance bug!).
     - **Batched Side-1 POV Opponent Priors (`+4.35–6.39%`):** Flip every sampled world to Side-1 (`hidden=True`, propagating `FLOATS=592` `own_revealed_*` bits!) and evaluate `v12(side=1)` in one batched forward pass, blended with side-0 `opp_pol_10`.
     - Zero-variance median-roll + exact `P(KO)=k/39` KO-boundary binary splits + opponent-uncertainty penalties (KL-ball soft-min, asymmetric `foe_beta`).
   - Test both `swa.pt` and raw non-EMA `latest.pt` under search.
3. **Priority 3 — Safe Human Exploitation Pipeline (`REPORT_HUMAN_EXPLOITATION.md`):**
   - Curate RBY OU human replay corpus with strict 85/15 player-disjoint split → Phase 1 human meta set/team belief prior ($\epsilon=0.08$ floor) → Phase 2 Maia-2 dual-Elo `jar_pop` human BC head on frozen `v12` trunk → Phase 3 `DiL-piKL` + RNR + Gift-Accounted Prime-Safe search → Phase 4 Bo3 online Bayes + `CS-RNR` self-certification.
4. **Priority 4 — `v13` Architecture & Optimizer Upgrades (`REPORT_MODEL_ARCHITECTURE.md`):**
   - `Split-NorMuon` + `CWD=0.02` + `DAPO Clip-Higher` (`0.20/0.28`) + Batched BF16 Newton-Schulz in `muon.py`; custom `16×64` in-register Triton short-seq attention (`3.96×`); Active Search Training (`AST`) 4 blind-spot triggers; 17-model white-box Elo predictors (`late_brier`, `tok_cos_sim`, `field_flip`) in `diag_v11_v12.py`; ranked training-only aux heads (`pdmg`, `fnext`, `leave`, `surv`, `onext`).
