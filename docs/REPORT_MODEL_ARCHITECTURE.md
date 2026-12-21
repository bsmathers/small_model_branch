# Report 1 — Remaining Model Architecture, Auxiliary Heads & RL Ideas (`v13+`)

> **Scope:** Unimplemented architectural, tokenization, distillation, ensembling, auxiliary-head, and RL/optimization upgrades beyond our current **`v12`** model (`LoxiasModel`, `35.4M` total / `~25M` active inference, `d=512, L=6, ff=1536`, `N=24` w/ 5 `S_5` switch tokens, `manual_attn`, `val_layer=4` split + stop-grad value-to-policy feedback, `side_pool`, `opp_pol_10`, 51-bin HL-Gauss, rank-32 `joint_q [9×10]`, `v12` PP/turn-outcome/volatility aux + detached `priv_critic` GAE, `oak` `q_spread` subsampling, decoupled critic/Q minibatches, `gamma=0.9998`, `TD λ=0.6`, HoF-12 league).
>
> **Already Shipped in `v12` (18 sections pruned from this report):** See [`DEVLOG.md`](DEVLOG.md) (Phase 7 + Provenance Appendix) for full documentation of everything already implemented.
>
> **Sources:** Full audit of all 66 pages (32,044 messages, Nov 1 – Dec 19, 2026) of the `pkmn.ai` Discord `#general` archive, `butter76/CatGPT`, `pokemon-labs/oak`, and KataGo.
>
> **Companion Reports:**
> - [`REPORT_MODEL_INPUTS.md`](REPORT_MODEL_INPUTS.md)
> - [`REPORT_SEARCH.md`](REPORT_SEARCH.md)
> - [`REPORT_HUMAN_EXPLOITATION.md`](REPORT_HUMAN_EXPLOITATION.md)
> - [`DEVLOG.md`](DEVLOG.md)

---

## Executive Summary & Remaining `v13+` Rollout Tiers

| Tier | Remaining Unimplemented Upgrades | Expected Impact | Effort |
| :--- | :--- | :--- | :--- |
| **Tier 1 — High-ROI `v12` Follow-Ups & RL Upgrades** | **Split-NorMuon + CWD + DAPO Clip-Higher + Two-Timescale Cooldown Actor LR**, **Active Search Training (AST)** (4 blind-spot triggers), **17-Model White-Box Elo Predictors** (`late_brier`, `tok_cos_sim`, `field_flip`), Separate critic grad-clip/LR for `Q`/`MC`, Exhaustive `81×K` 1-ply Q-matrix supervision, Late-stage `q_spread` filter-disable curriculum + `300k` sliding window, 2-sided symmetric early resignation w/ `20%` crit safeguard, Search-policy as reverse-KL MMD magnet, **Explicit NFSP `π_avg` Head + Style-Biased & Human-Clone League** | `+40–100 Elo` value/policy sharpness + stability + throughput | Low–Med |
| **Tier 2 — Next-Gen `v13` Architecture, Kernels & Aux Heads** | **Custom `16×64` In-Register Triton Short-Seq Attn (`3.96×`) + Batched BF16 NS + `tensor._version` Audit**, **Ranked Aux Heads** (`pdmg` `[6,6]`, `fnext` `[13]`, `leave`, `surv`, `onext`), Typed-Token SwiGLU FFNs, Pairwise `(my_mon, their_mon)` Matchup Tokens, Smolgen dynamic attention bias, Register tokens, Short-horizon `V_8` + turns-remaining + speed-order aux, Aleatoric variance + optimistic policy head, Learned 1v1 Matchup Oracle fed back into trunk | `+40–100 Elo` raw policy & tactical depth + `2–4×` attn speed | Med–High |
| **Tier 3 — Search-Specific Nets, Ensembling & Research Frontiers** | Train Big → Distill Small (`1–4M`) + Quantized Zig MLP inside `rnative.zig` (`20–50 µs/eval`), Perfect-Info (`PI`) leaf evaluator, Cross-Architecture Ensembling (`+3%` WR), Root-Only Causal NTP Belief Encoder, Hierarchical Update-Wise Protocol Transformer, Directional Activation Steering, Backwards-Induction Endgame Seeding | `+80–200 Elo` end-to-end with search | Med–High |

---

## Section 1 — Backbone, Attention, Tokenization & Scaling Geometry (8 Remaining Ideas)

### 1.3 Deterministic Token-Class-Specific FFNs (Typed-Token SwiGLU Experts) `[P1 | Med Effort]`
- **Inspiring Comment(s):**
  - `@MissingNoZero` (12/14/2026 5:09–5:27 PM, `general-page-5.txt`):
    > "0.5M aux heads but I need to have a study session with Neon bc it's giving me details I don't fully understand. Something about not dense network and how each token only activates 2.7M tokens"
    > "Yup we pulled the session logs haha. We switched from single FFN to FFN per token class after reading his writeup"
    > "Yeah I'm trying to go hard on faster GPU and games/s vs just scaling up or trying more architecture tricks, so probably going to drop back to something denser to get more utilization / But who knows could be a null result. Few bucks of Vast spend will tell if worth keeping"
  - `@Xemor` (12/14/2026 5:10 PM, `general-page-5.txt`):
    > "jaxcalibur was a MoE so if yours is inspired by that at all, it'll be MoE"
- **What We Interpreted From It:**
  - Learned-router MoE fails in single-gen Pokémon (see §5.2), *but* our 19-token board has **fixed, known semantic token types** at fixed indices: `global` (`0`), `own_mon` (`1..6`), `opp_mon` (`7..12`), `active_moves` (`13..16`), `extras` (`17..18`). Giving each token class its own dedicated SwiGLU FFN buys `~3–4×` parameter capacity at **constant per-token FLOPs** with zero router collapse or load-balancing losses. Caveat from `@MissingNoZero`: slice GEMMs can slightly reduce GPU utilization if batches are tiny, so benchmark `g/s` on `B=4096`.
- **Concrete Design for `v11`/`v12`:**
  - Partition `x` along the fixed token-type slices `x[:, 0:1]`, `x[:, 1:7]`, `x[:, 7:13]`, `x[:, 13:17]`, `x[:, 17:19]` (sharing one mon FFN across `own_mon` + `opp_mon`, or splitting `own` vs `opp`) and apply dedicated SwiGLU MLPs per slice. Zero routing overhead, clean `torch.compile` lowering.

### 1.4 Interleaved Transformer–Dense-MLP Trunk `[P2 | Med Effort]`
- **Inspiring Comment(s):**
  - `@cryolite` (11/01/2026 7:30 AM, `general-page-65.txt`):
    > "my understanding was that it was something like a transformer block, some dense MLP layers, then another transformer block, then more dense layers"
    > "and then it branches out at the final embeddings to more MLPs for the output heads"
- **What We Interpreted From It:**
  - Alternating attention blocks with cross-token dense MLP mixers (a hybrid Transformer / MLP-Mixer trunk) injects extra cross-entity nonlinear interaction capacity per FLOP without paying for another attention softmax pass—and provides a genuinely distinct architectural family for Cross-Architecture Ensembling (§2.4).
- **Concrete Design for `v11`/`v12`:**
  - Build a second architecture family (`LoxiasMixer`): `AttnBlock → TokenMixerMLP(19→38→19) + ChannelSwiGLU → AttnBlock`, specifically to A/B against pure Transformer `v12` and to serve as an orthogonal ensemble partner.

### 1.6 Smolgen (Dynamic Input-Conditioned Pairwise Attention Bias) `[P2 | Med Effort]`
- **Inspiring Source:** `butter76/CatGPT` (Nikhil Reddy's public JAX/Flax Transformer repo, adapted from Leela Chess Zero / Lc0; `MiracleGPT 1.0.1` ADV #1 author).
- **What We Interpreted From It:**
  - Our `v11` `pair_bias` is a **static** linear projection of hand-engineered `19×19×15` matchup tables added identically across attention layers. Smolgen computes a **dynamic, layer-specific, state-conditioned** attention bias `[B, 19, 32] → flatten → MLP → [B, n_heads, 19, 19]` from the evolving hidden states `x` at each block, letting layer 5 route attention differently when a sweeper is paralyzed vs healthy.
- **Concrete Design for `v11`/`v12`:**
  - Add a shared-output Smolgen module inside `Block`: compress `x` via `Linear(d, 32)` → flatten `(B, 19*32=608)` → `Linear(608, 256) → SiLU → Linear(256, n_heads * 19 * 19)` (shared final weight matrix across layers as in Lc0 to keep params tiny, `~0.3M`), added on top of `pair_bias`.

### 1.7 Keel Normalization (`arXiv:2601.19895`) `[P2 | Low Effort]`
- **Inspiring Source:** `butter76/CatGPT` (GitHub).
- **What We Interpreted From It:**
  - Pre-LN RMSNorm can experience representation collapse / gradient imbalance when scaling past `L >= 12` layers. Keel normalization combines Post-LN expressivity with Pre-LN stability. Given the consensus in §1.2 that width beats depth in Pokémon (`L=6..8`), keep Keel queued strictly if we ever run a deep `L=12–16` experiment.

### 1.9 Dedicated Pairwise `(my_mon, their_mon)` Matchup Tokens `[P1 | Med Effort]`
- **Inspiring Comment(s):**
  - `@HSahovic` (12/07/2026 4:20–4:21 PM, `general-page-14.txt`):
    > "in the net, i have features for (my mon, their mon) pairs which include damage calcs, speed etc"
    > "treated as individual tokens"
  - `@wildfire` (11/26/2026 2:13 AM, `general-page-29.txt`):
    > "It's an 8x256 transformer (about 8m parameters), with an input token for each of the 12 mons, tokens encoding damage and ko% against all 6 of my opponents mons for both mons on the field, and a token for field conditions."
- **What We Interpreted From It:**
  - Our `v11` `pair_bias` only injects pairwise matchup calcs linearly into attention logits—it never passes through a SwiGLU FFN. Promoting the **active matchup pairs** (`6` tokens for `(own_active, opp_0..5)` and `6` for `(opp_active, own_0..5)`, or top `6` active-vs-opp pairs) into first-class sequence tokens lets full FFN layers compute nonlinear breakpoints (e.g., "can I 2HKO after taking 1 Body Slam + 30% para risk?").
- **Concrete Design for `v11`/`v12`:**
  - Test adding `6` `(own_active, opp_0..5)` matchup tokens (extending `L=19 → 25`, still blazing fast under manual `Q @ K^T` from §1.1), populated directly from `gen1_tables.py`'s switch-in-aware 1v1 damage/KO/speed tensor.

### 1.10 Learned Register Tokens (Global Scratchpad / Attention Sinks) `[P2 | Low Effort]`
- **Inspiring Comment(s):**
  - `@nessiedev` (11/18/2026 10:53 PM, `general-page-36.txt`):
    > "Has anyone tried register tokens? I don't really expect them to help much but I could believe they might help a little."
  - `@heyo392` (11/18/2026 11:10 PM, `general-page-36.txt`):
    > "for policy i dont imagine you need it? cls token can already do that. might be worth to try but i think the gains would be small"
- **What We Interpreted From It:**
  - Vision/entity transformers often repurpose unimportant entity tokens (like fainted Pokémon slots) as global attention sinks / scratchpads. Appending `2–4` learned register tokens gives the transformer clean scratchpad slots for global endgame/PP/Sleep-Clause bookkeeping without distorting entity token representations. Low cost, easy ablation alongside `v12`.
- **Concrete Design for `v11`/`v12`:**
  - Append `nn.Parameter(torch.randn(1, 2, d) * 0.02)` to the token sequence (`L=19 → 21`) with zero `pair_bias` rows/cols.

### 1.13 Decoupled Root-Only Causal NTP Battle-History Belief Encoder `[P2 | High Effort]`
- **Inspiring Comment(s):**
  - `@xTimeCrystal` (11/19/2026 8:31–8:51 AM, `general-page-36.txt`):
    > "its not possible to build an accurate GOFAI model of your opponents set. in high level human pokemon play, humans can guess each other’s team member’s sets based on how they play with revealed team members. so a model that can see the entire game history including opponent moves should have a real advantage"
    > "for OU bots and such, I was thinking of training an actual sequence model NTP-style to be the \"world-model\". though sadly we don't have perfect damage roll observations from any side in existing replays so theres no data 🙁"
  - `@MissingNoZero` (11/19/2026 8:55 AM, `general-page-36.txt`):
    > "you can put /exportinputlog your own bot's games once they end that has both teams and the seed so you can re-sim every exact roll / But your need to play games with your bot to get those logs"
  - `@cryolite` (11/18/2026 5:41–5:45 PM, `general-page-36.txt`):
    > "just passing the model 32 or 64 turns of battle history is way too slow"
    > "like if chansey didnt click ice beam vs unparalyzed opp chansey it prolly doesnt have it"
    > "if lax didnt click reflect t1 any time it was in its prolly reflect less"
- **What We Interpreted From It:**
  - Passing 32–64 turns of raw history into the **leaf** value/policy net kills search throughput, *yet* Gen 1 OU is full of behavioral non-action tells (Chansey not clicking Ice Beam, Snorlax not clicking Reflect T1). The clean architectural separation: keep the **leaf network** stateless/Markov (19–25 tokens, blazing fast), and run a **separate full-history causal Next-Token-Prediction (NTP) belief encoder** *once per turn at the search root* (trained on our own self-play trajectories where we HAVE exact seeds and exact damage rolls!). Its posterior feeds the root world sampler (`A0..A_{n_A-1}`, `B0..B_{n_B-1}`).
- **Concrete Design for `v11`/`v12`:**
  - Log `(turn_event_tokens, hidden_opp_team_labels)` from self-play games; train a lightweight causal Transformer (`d=256, L=4`, NTP + hidden-set head) offline; invoke once per turn at root in `eval_exit_search.py` to output context-aware `P(opp_team | full_history)`.

### 1.14 Hierarchical Update-Wise 3-Stage Protocol Transformer `[P2 | High Effort]`
- **Inspiring Comment(s):**
  - `@open-cover` (11/01/2026 7:35–7:40 AM, `general-page-65.txt`):
    > "1. Each log line gets split into its fields (action, user, target, move, species, HP, status), and each field gets embedded. The line becomes one vector. / 2. All the lines since its last decision, plus the request that ends them, go through a small transformer that outputs one vector for that turn. / 3. A second transformer attends over the last 32 of those turn vectors. / 4. A third combines that with the current request (active's moves and PP, all 6 mons) and a tracked state of what's been revealed about both teams. It outputs a score per legal choice and a win/draw/loss estimate."
    > "But its not turnwise its updatewise. So multiple updates per turn for replacement and batonpass"
- **What We Interpreted From It:**
  - If we build the decoupled root history encoder (§1.13), structuring it **update-wise** (decision boundary to decision boundary, so mid-turn KO replacements are cleanly separated from normal turns) via a 3-stage hierarchy (line MLP → bidirectional intra-update summarizer → causal cross-update transformer) cleanly solves variable-length Showdown logs without exploding sequence length.
- **Concrete Design for `v11`/`v12`:**
  - Adopt this exact 3-stage update-wise encoder as the architecture for the root-only belief encoder (§1.13) rather than cramming raw turn logs into the leaf `LoxiasModel`.

---

## Section 2 — Distillation, Ensembling & Inference-Time Steering (5 Ideas)

### 2.1 Train Big (`16–32M`) → Distill Small (`1–4M`) + Q-Head Distillation `[P0 | Med Effort]`
- **Inspiring Comment(s):**
  - `@open-cover` (11/26/2026 4:13 PM, `general-page-29.txt`):
    > "> The student is well ahead on raw policy: ckpt12500 beat ginger 3100 by 0.814 [0.802, 0.826] over 4096 games (3320 wins, 32 draws, 744 losses), with both sides playing their net's policy and no search. The run took 3 minutes."
    > "ginger was trained on like 64000 iteration search turns over weeks lmao"
  - `@open-cover` (11/25/2026 9:18 PM, `general-page-29.txt`):
    > "marginal gains but free? Since dood recommends that I add a Q-value head to the student network and train it to match the teacher's"
  - `@cryolite` (11/23/2026 5:55 PM & 11/27/2026 10:30 AM, `general-page-31.txt` & `general-page-26.txt`):
    > "its entirely possible that learning with a small net fails but distillation succeeds"
    > "like you can distill a kakuna or tauros model down to 1M and lose like 10 elo"
  - `@sauce` (11/10/2026 5:12 PM, `general-page-45.txt`):
    > "the base lean network has 1.86 million parameters against 8.12 million... A first CPU reading, taken beside the running fits, puts its value pass at about 0.17 ms a row against 1.01 ms for P52... Distilling from P52 is about 0.08 better at equal steps."
- **What We Interpreted From It:**
  - RL optimization requires overparameterization (`16–32M`) to avoid getting trapped in poor local optima, *not* because RBY needs `17.7M` parameters at inference time. Distilling our mature `v11`/`v12` teacher (`17–32M`) into a `1.5–4M` student loses `<10` Elo raw while multiplying search rollout budgets by **`6–10×`**, and matching the teacher's `sarsa_q` / `Q(s, i, j)` head during distillation adds free representation alignment.
- **Concrete Design for `v11`/`v12`:**
  - Once `v11` finishes RL, extend [`distill_v65.py`](file:///Users/macuser/mcts_better_eval/metamon/selfplay/py/distill_v65.py) to also distill `sarsa_q` (`MSE/KL`) and `mc_value_heads` into a `d=192, L=4` (`~2M`) search-student and benchmark equal-wall-clock search (`v11_17M @ 128 budget` vs `v11_2M @ 1024 budget`).

### 2.2 Cross-Family CPU Search Distillation: Transformer → Quantized MLP Inside `rnative.zig` `[P1 | High Effort]`
- **Inspiring Comment(s):**
  - `@open-cover` (11/18/2026 5:40 PM & 11/26/2026 12:53 PM, `general-page-36.txt` & `general-page-29.txt`):
    > "I tried benching 1M params on CPU with a transformer net d64L1 and at 400k params its 3x slower than my old MLP"
    > "maybe stockfish style is the wrong term for it. Its just a small MLP wit value/policy heads. I call it that because pre claude I just poached SF's quantized network code"
  - `@cryolite` (11/19/2026 12:43–12:45 PM, `general-page-36.txt`):
    > "20 microseconds for the 200k baby model btw"
    > "i am searching a few thousand nodes per turn"
  - `@pre` (11/21/2026 12:16 PM, `general-page-33.txt`):
    > "i literally just had my LLM take Metamon from close to 500MiB to 250MiB (no quantization) and 100Mib (with quantization but same strength) respectively"
- **What We Interpreted From It:**
  - Even tiny Transformers suffer `3×` worse CPU latency than equal-parameter MLPs due to attention gather/transpose/softmax overhead, and PyTorch↔Zig FFI kills small-batch search speed. Compiling a distilled `0.4M–1.5M` INT8/FP16 Stockfish-style MLP **directly inside `rnative.zig`** eliminates FFI completely and hits `~20–50 µs/eval` on CPU—unlocking multi-thousand-node ExMMD/DUCT trees even on CPU-only Showdown servers!
- **Concrete Design for `v11`/`v12`:**
  - Train a 3-layer residual SiLU/SCReLU MLP (`526 + derived → 512 → 512 → 256 → pol+val+opp_pol`) via DAgger distillation from `v11`, quantize weights to INT8/FP16, and export a flat binary loaded by a SIMD-vectorized Zig evaluator inside `selfplay/zig/`.

### 2.3 Perfect-Information (`PI`) Teacher → Determinized-World Leaf Evaluator `[P1 | Med Effort]`
- **Inspiring Comment(s):**
  - `@wildfire` (11/26/2026 3:52–3:53 PM, `general-page-29.txt`):
    > "I imagine that the bot always having perfect information to rely on sharpens it's decision making in a way that one that has learned to hedge does not, even when it's working with the same information"
    > "that's my intuitive understanding. obviously a perfect bot would make the same decisions with perfect information whether it was trained closed or open, but we know that it doesn't work like that"
  - `@open-cover` (11/25/2026 8:47 PM & 11/28/2026 2:25 PM, `general-page-29.txt` & `general-page-23.txt`):
    > "so obviously the test-time target is CTS but we do parallel perfect-info MCTS on various worlds"
    > "Also worth noting that rby4, which is not a perfect info net, is a better teacher than pi4. This is probably solely due to the fact that it was trained much more than pi4. The latter was not given as much time cus it only exists to distill"
- **What We Interpreted From It:**
  - During determinized multi-world search (`(A, B)` pairs), each world already instantiates the full hidden teams. Evaluating those determinized leaves with a CTS-trained net introduces **double-hedging** (the net still hedges against hidden moves that are already fixed in that world!). A dedicated **Perfect-Information (`Loxias-PI`)** leaf evaluator sees all 12 full sets cleanly—*provided* we train it to equal maturity as the CTS net (per `@open-cover`'s caveat on p.23).
- **Concrete Design for `v11`/`v12`:**
  - Keep `v11`/`v12` (CTS) for root policy priors and belief scoring, and optionally train a twin `Loxias-PI` (unmasked opponent obs + `own_revealed` dropped) used strictly to evaluate determinized leaf states inside `eval_exit_search.py`.

### 2.4 Cross-Architecture Ensembling (Distinct Model Families) `[P1 | Med Effort]`
- **Inspiring Comment(s):**
  - `@batista` (12/11/2026 6:49–7:09 PM, `general-page-9.txt`):
    > "turns out using totally different architecture gives huge, instant gains. i got like 3% win rate instantly"
    > "yeah i saw the same thing where adding wildfire's net gave a huge jump, then adding my past versions gave a small jump. seems like diversity is really rewarded"
  - `@cryolite` (12/11/2026 7:08 PM & 11/01/2026 9:05 AM, `general-page-9.txt` & `general-page-65.txt`):
    > "although my nets are pretty similar so i only saw +5-10 elo or something"
    > "ensembling different models at different temperatures and averaging the probabilities"
  - `@nessiedev` (11/06/2026 6:34 AM, `general-page-53.txt`):
    > "||ensemble w/ Hibiki net||, I saw some orthogonal value here, even though alone it's not very good."
  - `@sauce` (11/03/2026 4:33 PM, `general-page-59.txt`):
    > "i feel like if the nets are different enough it might give an advantage to just randomly switch which one you use between turns rather than trying to merge them into something predictable"
- **What We Interpreted From It:**
  - Same-lineage checkpoint averaging gives only `+5–10` Elo because blind spots are correlated. Combining **genuinely different architectures** (e.g., `v11` `384×8` pure Transformer + `v12` `512×6` Typed-FFN + a distilled `LoxiasMixer` or `soup_second_half.pt`) cancels uncorrelated value errors (directly fighting the Optimizer's Curse in search!) and produces an instant **`+3%` WR** jump—even when the secondary net is individually weaker!
- **Concrete Design for `v11`/`v12`:**
  - Immediately benchmark an inference ensemble of our already-trained `v11` (`17.7M`, SwiGLU/priors) + `soup_second_half.pt` (`8.2M`, older architecture/lineage) using temperature-weighted probability averaging (`0.75 * p_v11(T=1) + 0.25 * p_soup(T=0.7)`) and value averaging, and later pair `v12` wide-shallow with `LoxiasMixer` (§1.4).

### 2.5 Inference-Time Directional Activation Steering (Residual-Stream Concept Vectors) `[P2 | Low Effort]`
- **Inspiring Comment(s):**
  - `@batista` (11/06/2026 3:45–3:58 PM, `general-page-52.txt`):
    > "I tried directional steering to increase my protecting and switching, and it actually had an increase in strength against the unedited net, at least for the policy with no search"
    > "Well, it wasn't that it wasn't switching or protecting.It was just switching slightly not enough.And by the way, when I added both the switching and protecting it canceled out.So it really was just not playing defensive enough , just a little slightly"
    > "the results replicated increasing protecting and switching made my net perform stronger against the unedited version of itself."
- **What We Interpreted From It:**
  - Unlike direct neuron/weight surgery (which failed as noise, §5.3), adding a single calibrated difference-in-means steering vector `h' = h + α · v_steer` to a mid-late residual stream reliably shifts systematic RL policy biases (such as slight under-switching in Gen 1 OU) and beat the unedited net head-to-head. Critical caveat from `@batista`: apply **one** concept direction at a time—stacking multiple directions cancels out.
- **Concrete Design for `v11`/`v12`:**
  - Compute `v_switch = E[h_l | switch_chosen] - E[h_l | attack_chosen]` on 50k balanced states at layer 5 of `v11`, sweep tiny `α ∈ [-0.15, +0.15]` in `eval_exit_search.py` (0 training cost!) and check if our `T=0` policy beats unsteered `v11` and `base`.

---

## Section 3 — Auxiliary Heads & Loss Functions (3 Remaining Ideas)

### 3.6 Learned 1v1 Matchup Aux Oracle Fed Back Into the Trunk ("Nessie's Evil Singles Idea") `[P1 | High Effort]`
- **Inspiring Comment(s):**
  - `@nessiedev` (11/01/2026 12:13–12:22 PM, `general-page-65.txt`):
    > "my evil singles idea is closely related and ||seems to be working||"
    > "okay the evil idea is; / make a 1v1 model, make is really fast and really good / use it to consider all 1v1s of current non-dead pokemon (ally-foe pairs) / the main (6v6) net tries to predict these as aux targets / its predictions are fed back into the trunk"
    > "also it makes these predictions about unrevealed foes so it can say things like \"idk what this is, but it probably loses to alakazam\""
    > "I train with that. The expensive part is generating the labels (because they're searched). The inference is cheap compared to the attention trunk"
  - `@wildfire` (12/09/2026 2:55 PM, `general-page-12.txt`):
    > "woah ovo is crazy I never thought of that"
- **What We Interpreted From It:**
  - Computing exact 1v1 win probabilities across all `6×6 = 36` alive ally–foe pairs (accounting for paralysis, Sleep, Rest/Recover loops, Hyper Beam, Wrap, crits) is impossible for a static damage formula, *yet* knowing which mon sweeps the remaining enemy team is the core of Gen 1 OU. By training a tiny fast 1v1 oracle (or running async CPU 1v1 rollouts on sampled training positions), supervising a `6×6` `ovo_winprob` aux head at layer 3, and **injecting its predictions back into the trunk** (just like our existing `belin@3`!), the 6v6 network gets neural 1v1 foresight at negligible inference cost—even for *unrevealed* enemy slots!
- **Concrete Design for `v11`/`v12`:**
  - Stage A (cheap analytical surrogate first—see `REPORT_MODEL_INPUTS.md` §1.2): switch-in-aware analytical 1v1 race.
  - Stage B (true neural oracle): train a tiny 200k-param 1v1 Gen 1 net on `1v1` self-play in `libpkrl.so`; label `6×6` alive pairs asynchronously during `train_v9.py` rollouts; inject `ovo_winprob` at layer 3 alongside `belin@3` via a zero-initialized projection.

### 3.9 Short-Horizon Value (`V_8`), Turns-Remaining & Pairwise Speed-Order Aux Heads `[P1 | Low Effort]`
- **Inspiring Comment(s):**
  - `@wildfire` (12/09/2026 2:50 PM, `general-page-12.txt`):
    > "I have 12 and thought it was egregious, 6 for set belief, 3 for turn outcome (damage, kos, margin), opponent move, opponent mega, and pairwise speed."
  - `@Xemor` (12/14/2026 4:36 PM, `general-page-5.txt`):
    > "Mine is more 7.7M tho if you exclude the aux heads"
- **What We Interpreted From It:**
  - All training-only aux heads are stripped at inference time (zero runtime cost!). Predicting (a) `6×6` pairwise speed ordering (`P(own_i outspeeds opp_j)` including paralysis/Agility/ties), (b) `log(turns_remaining)`, and (c) 8-turn discounted HP/mon swing forces the trunk to encode tempo, speed control, and endgame horizon cleanly without hurting inference speed.
- **Concrete Design for `v11`/`v12`:**
  - Add `speed_order_aux` (`[B, 6, 6]` BCE), `turns_left_aux` (`[B, 1]` Huber on `log1p(T - t)`), and `v8_aux` (8-turn HP/alive swing) inside `train_v9.py`; delete these modules on checkpoint export for eval/search.

### 3.10 Aleatoric Value-Variance Head (`E[(V - z)²]`) + Optimistic Policy Head `[P2 | Low Effort]`
- **Inspiring Source:** KataGo value-uncertainty head + `butter76/CatGPT` (GitHub, Optimistic Policy head trained on positive-advantage / upside turns).
- **What We Interpreted From It:**
  - Our `v11` 4-head `mc_value_heads` ensemble (`sd_mc`) measures **epistemic** uncertainty (disagreement between ensemble heads), whereas an explicit aleatoric head predicting `(z - V_sg)²` separates irreducible Gen 1 coin-flip variance (crits/freezes) from OOD model uncertainty. Pairing with an Optimistic Policy head (weighting policy loss toward positive-advantage turns) gives an exploration-oriented policy prior useful for search widening.
- **Concrete Design for `v11`/`v12`:**
  - Add a 1-scalar `val_var_head` supervised via MSE/log-loss on `(z_target - V.detach())²`; use `sd_mc` (epistemic) for search widening and `val_var` (aleatoric) for risk-averse endgame detection.

---

## Section 4 — RL Optimization, Search-Guided RL, Curricula & Systems Architecture (9 Remaining Ideas)

### 4.3 Exponential Init-LR Doubling Probe `[P1 | Low Effort]` *(KL early-stop & `p99` probe already in `v12`)*
- **Inspiring Comment(s):**
  - `@HSahovic` (12/18/2026 6:56 PM, `general-page-1.txt`):
    > "like i'd double LR every 100k games at init"
  - `@Costa` (11/30/2026 12:59 PM, `general-page-20.txt`):
    > "- KL early stopping at 0.02 (typically completing 2-3 of 4 epochs per update)"
    > "Learning Rate | Win Rate | 95% CI: 3e-5 -> 28%, 1e-4 -> 51%, 3e-4 -> 57%"
  - `@ele` (12/08/2026 10:53–10:55 AM, `general-page-13.txt`):
    > "One thing I would look at is how often the chosen decision is >99% confidence"
    > "But once the model gets that confident it's hard for it to learn to make a different choice that may actually better"
- **What We Interpreted From It:**
  - Three cheap guardrails: (1) before launching a 100M-game `v12` run, do a 20-minute exponential LR-doubling sweep every 100k games to find the true Muon instability ceiling (often `2–3×` higher than conservative guesses); (2) if running `>1` PPO epoch, abort remaining epochs immediately if `KL > 0.02`; (3) log `%` of non-forced decisions with `max(π) > 0.99`—once that climbs too high, PPO gradients vanish (`p(1-p) → 0`) and the bot locks into suboptimal lines.
- **Concrete Design for `v11`/`v12`:**
  - Add `p99 = (probs.max(-1).values[non_forced] > 0.99).float().mean()` to `train_v9.py`'s per-iter log line, add `--kl-early-stop 0.02`, and run an LR-finder probe before committing to `v12` RL.

### 4.4 Late-Stage Filter-Disable Curriculum + RBY 32k Minibatch / 300k Window `[P1 | Low Effort]` *(winsorization & `oak` `q_spread` already in `v12`)*
- **Inspiring Comment(s):**
  - `@cryolite` (11/24/2026 10:12 PM & 12/08/2026 4:05 PM, `general-page-31.txt` & `general-page-13.txt`):
    > "ok winzorizing advantages helps denoising a ton"
    > "I found advantage filtering 0.5 helped early, i think it is neutral at best after the first 10M games"
    > "Any higher and you train on turns when chansey freezes starmie and shit"
  - `@heyo392` (12/08/2026 3:42 PM, `general-page-13.txt`):
    > "for games that require more precision (as in lower nash distance) you probably dont want it since it hurts the critic a lot. noisy gradients make it very hard to converge to nash."
  - `@wildfire` (12/08/2026 4:06 PM, `general-page-13.txt`):
    > "yeah advantage filtering seems like a good hack to get strong fast, then you can fine tune with it off plus search labels"
  - `@Scotteh` (12/13/2026 10:13 PM, `general-page-6.txt`):
    > "I will say that its value is definitely squeezed towards 50% (so it's underconfident in both directions) - I ran a full run with no advantage filtering and it was a lot better calibrated in this sense"
  - `@open-cover` (11/01/2026 10:50 AM & 11/04/2026 4:24 PM, `general-page-65.txt` & `general-page-56.txt`):
    > "Next RBY run I'm cranking the minibatch size up I think this gen has too much noise"
    > "I want to do like 32k batch with fuckload games per EMA iteration"
  - `@sauce` (11/07/2026 11:03–11:05 AM, `general-page-50.txt`):
    > "i recently saw gains by training on the 300k most recent games instead of 75k, but it might be a scheduler issue"
    > "also changing from grabbing half in the windows randomly to all in the window helped too"
- **What We Interpreted From It:**
  - Directly relevant to `v11`! Our Horvitz-Thompson advantage subsampling (`ht=0.35/0.25`) accelerated early training dramatically, *but* in late RL (`>10–20M` games), advantage filtering over-selects Gen 1 crit/freeze fluke turns, squeezes value predictions toward `50%`, and adds variance that blocks Nash convergence. Meanwhile, **winsorizing (clamping) extreme advantage tails** (`adv.clamp(-3.0, +3.0)` or 1st/99th percentile) denoises RBY crit/freeze spikes cleanly, and scaling policy minibatch to `32k` further dampens Gen 1 RNG noise.
- **Concrete Design for `v11`/`v12`:**
  - Add `--adv-winsor 3.0` in `train_v9.py`, schedule HT subsampling to anneal OFF (`ht_top=1.0`, full unbiased data) in the final polish phase (`iter > 1500` or cooldown), and test `ACCUM=4` (`32k` policy minibatch) with decoupled `4k` critic minibatches (§4.1).

### 4.7 Search-Improved Policy as Reverse-KL MMD Magnet Inside PPO (Replacing CE ExIt) `[P1 | Med Effort]`
- **Inspiring Comment(s):**
  - `@open-cover` (11/05/2026 1:25 PM & 11/04/2026 12:14 PM, `general-page-54.txt` & `general-page-57.txt`):
    > "and instead of learning the improved policy with CEL I should use the improved policy as the magnet in my existing PPO"
    > "> Is MMD used in training? Yes, in its PPO form. ataraxos/rl/train.py optimizes clipped PPO plus a reverse KL to the data policy (kl_coef 0.1), plus a reverse KL to a magnet (attack_switch) weighted by an annealed temperature"
- **What We Interpreted From It:**
  - Explains why our earlier ExIt CE run failed to beat `base`! Cross-entropy cloning (`forward KL`) of noisy search targets fights PPO's advantage updates and destabilizes policy entropy. Plugging `π_search` into our **already-implemented MMD reverse-KL magnet slot** (`L_PPO + c_data KL(π || π_old) + τ KL(π || π_search)`) gently pulls the policy toward search-discovered Nash equilibria without breaking PPO's trust region!
- **Concrete Design for `v11`/`v12`:**
  - On turns where selective search (§4.8) runs, substitute `π_search` as the per-state magnet target in `train_v9.py`'s existing reverse-KL MMD term instead of an unregularized CE loss.

### 4.8 Selective Post-Facto Search Distillation (High-$|A_t|$ / High-KL / Value-Collapse Turns) or Cold-Start ExIt → PPO `[P1 | Med Effort]`
- **Inspiring Comment(s):**
  - `@wildfire` (12/13/2026 12:43 AM, `general-page-8.txt`):
    > "Injecting the side attack into search will hopefully teach it to the policy because I'm training it partially on search labels, particularly the turn before value collapsed unexpectedly"
  - `@open-cover` (11/27/2026 4:30 PM, `general-page-26.txt`):
    > "What if you combine advantage filtering with search by only searching post facto on positions with large advantage and using those labels instead"
  - `@sauce` (11/16/2026 11:50 AM, `general-page-38.txt`):
    > "another metric might just be \"how much search did it take to overcome policy's top move and find the real best answer\""
  - `@LordNimnim` (11/28/2026 12:01 AM & 11/29/2026 9:06 AM, `general-page-24.txt` & `general-page-22.txt`):
    > "ei then ppo beats / ppo then ei for me"
    > "ppo using expert iter from nothing / then go till stagnation which for me was == to my pure ppo run / then ppo on top which has stagnated at about 58%"
- **What We Interpreted From It:**
  - Full-time ExIt loses equal-compute comparisons vs pure PPO because `97%` of Gen 1 turns don't need search to produce a good policy gradient. Instead: roll out cheaply at full speed with raw policy, identify the **top `1–3%` turns with huge unexpected value drop `V_{t+1} - V_t < -0.25`** (or large `|A_t|`), run Bayesian ExMMD **post-facto** only on those blind-spot turns, and inject them via the reverse-KL magnet (§4.7)!
- **Concrete Design for `v11`/`v12`:**
  - Add an async post-facto search queue in `train_v9.py` triggered on the top `1.5%` largest unexpected value-collapse turns per rollout (`~500` states/iter → `<1.5s` GPU), feeding `π_search` into the reverse-KL MMD magnet (§4.7).

### 4.9 Exhaustive 1-Ply Joint-Action Q-Matrix Label Rollouts (`81 × K` Repeats) `[P1 | Med Effort]`
- **Inspiring Comment(s):**
  - `@open-cover` (11/09/2026 8:20–8:23 AM, `general-page-47.txt`):
    > "But I wanna try and the first thing I'll do is just recording average Q values for each action pair at the root, maybe 1, 2, or 4 repeats per action pair"
    > "I guess thats not legible in VGC but singles its a fixed 81 * repeats multiplier on actor inference cost"
- **What We Interpreted From It:**
  - Singles has a massive structural advantage over VGC: at most `9 × 9 = 81` joint actions (typically `~35–50` legal pairs). On a `1%` subsample of turns, stepping **every** legal `(i, j)` pair `K ∈ {1, 2, 4}` times in `libpkrl.so` and scoring leaves with `V_ema` produces a **complete, zero-selection-bias `9×9` counterfactual Q-matrix** to supervise our pairwise `Q(s, i, j)` head (§3.8)—for only `~1.8×` total actor inference!
- **Concrete Design for `v11`/`v12`:**
  - Sample `128` root states per rollout in `train_v9.py`, fork all legal `(i, j)` pairs × `K=2` RNG seeds (`~12k` leaves, `<0.15s` GPU), and supervise all legal cells of `Q(s, i, j)` simultaneously.

### 4.11 Offline-RL / Advantage-Weighted Regression (AWR) Warm-Start + Local-Optimum Escape `[P2 | Med Effort]`
- **Inspiring Comment(s):**
  - `@sirpopiel` (11/17/2026 6:16 AM, `general-page-38.txt`):
    > "For randbats imitation/awr cannot structurally get as good as self play in playing. It is a good jump start for cutting self play iterations though it requires care not to get stuck in the imitation local optimum."
- **What We Interpreted From It:**
  - Whenever bootstrapping a new architecture or incorporating high-ELO human Gen 1 OU replays / deep search logs, **AWR** (`L = -exp(β A_t) log π(a_t | s_t)`) gives a stronger warm-start than plain BC, *but* you must explicitly drop imitation anchors and temporarily raise LR/entropy when transitioning to self-play RL so the net escapes the imitation basin.
- **Concrete Design for `v11`/`v12`:**
  - Keep as a clean warm-start recipe if we ever incorporate SPL/Smogon human Gen 1 OU replays alongside `v11` distillation.

### 4.12 Backwards-Induction Stage Curriculum + Human Endgame & Loss Seeding `[P1 | Med Effort]` *(300-turn timeout-as-loss & 15% random leads already in `v12`)*
- **Inspiring Comment(s):**
  - `@alche` (11/06/2026 7:40 AM, `general-page-53.txt`):
    > "2. i do stages of training, first a near end game state -> mid game -> early game etc. so search is smaller at the start."
  - `@Spreek` (11/02/2026 10:36–10:45 AM, `general-page-64.txt`):
    > "I'm a bit worried that the types of endgames that happen in self play are not super representative of what they should look like"
    > "e.g. a lot of times I find crucial PP has already been exhausted"
    > "Training from a ton of human endgames is fine/probably helpful though I think"
  - `@nessiedev` (11/02/2026 10:25–10:29 AM, `general-page-64.txt`):
    > "I did some \"seeding\" to handle perish because it couldn't see the threat. Basically I started some games from the middle, with perish counter on 1 or 2. After this it learned to play perish well from both sides"
    > "But you don't want to force it to click gravity and then train on something that came before you forced its hand. Because maybe pressing gravity was bad."
  - `@LordNimnim` (11/07/2026 6:42 PM & 11/11/2026 1:47 PM, `general-page-50.txt` & `general-page-44.txt`):
    > "i have a loop that is look at all our loss games and play em out on both sides from random positions / and it increased by 5-6 points in selfplay"
    > "have u guys tried random lead training"
  - `@Dr. Perfidious` (11/12/2026 5:02–5:03 PM, `general-page-43.txt`):
    > "I just truncate those games that pass a certain turn limit and count them as losses in training"
    > "training gets the truncation, live does not lol"
- **What We Interpreted From It:**
  - Self-play alone chronically under-samples critical Gen 1 OU regimes: sharp 2v2/3v3 endgames with intact PP, Wrap locks, Amnesia Slowbro sweeps, Freeze-war endgames, and non-standard lead matchups. Seeding `10–20%` of self-play episodes directly into (a) real human-replay 2v2/3v3 endgames, (b) rare mechanic states, (c) turn 2–3 of our own ladder/eval losses (training **strictly from the seeded turn onward** so pre-seed turns aren't corrupted!), and (d) shuffled lead slots (`15%`) directly attacks blind spots (`+5–6%` WR!). Truncating training stall loops at `300` turns as losses (while leaving eval/live uncapped) also saves wasted compute on degenerate switch dances.
- **Concrete Design for `v11`/`v12`:**
  - Extend `train_v9.py`'s `scenario` loader to mix `15%` seeded states (2v2/3v3 human endgames + Wrap/Amnesia/low-PP states + replay-loss states), add `15%` random-lead permutation, and set `--train-max-turns 300 --train-timeout-loss` (keeping `eval_max_turns=1000`).

### 4.13 Archetype Specialist → Generalist Cycling + RBY OU/Randbats Co-Training + Team Mutation & Pool Anti-Collapse `[P1 | Med Effort]`
- **Inspiring Comment(s):**
  - `@HSahovic` (11/10/2026 12:30 PM & 11/18/2026 5:29–5:34 PM, `general-page-46.txt` & `general-page-36.txt`):
    > "i'm training on 50% ou 50% randbats btw (secret sauce leakage)"
    > "my gen1 model topped both randbats and ou ladders"
    > "yeah 50/50 for training data+different priors in search/input representation"
  - `@Shieldpoke` (11/18/2026 4:48–5:05 PM, `general-page-36.txt`):
    > "Basically the only thing that separates them is a tier input code"
  - `@Ostro` (11/30/2026 11:36–11:44 PM, `general-page-20.txt`):
    > "No mutation, which might be the issue. I do training on a wide pool of tournament teams and seen teams on vgc.bot iirc"
    > "29% winrate when it's using teams submitted by everyone else"
  - `@heyo392` (12/19/2026 3:47–4:15 PM, `general-page-1.txt`):
    > "honestly in my mini MMD/ataraxos team building experiments, even 1% clip was better than 5%. i would try that first."
    > "I generate a new team pool every policy update"
    > "Updating every 5h probably starves the signal"
  - `@MissingNoZero` (12/11/2026 4:26 AM, `general-page-10.txt`):
    > "I had a LV 93 chansey on a gen1 OU team and also was training on meme teams it scraped and also little cup teams."
  - `@batista` (11/29/2026 5:41 PM, `general-page-21.txt`):
    > "when i fine tune for a specific team i keep a checkpoint of the general net, but once i start finetuning for a specific team, i only train with that team and don't care about overfitting, because that net is never going to play anything other than that team"
- **What We Interpreted From It:**
  - Five concrete team-distribution lessons: (1) audit our Gen 1 OU team pools (`925 + 9368 + 8294`) for Lv.<100 / meme / LC garbage; (2) mix `20–30%` mutated teams (plus optionally RBY Randbats with a `format_id` token) so the policy never collapses on unseen tournament teams (`29%` WR OOD catastrophe without mutation!); (3) keep EXP3 / co-trained team weights tightly clipped (`1%–5%`) and refreshed every update; (4) if fine-tuning a single-team tournament specialist, train **100%** on that team (don't dilute with 30% general pool); (5) cycle archetype specialists (e.g., Wrap/Agility, Amnesia Lax, Sing Chansey) back into the generalist via distillation.
- **Concrete Design for `v11`/`v12`:**
  - Run a quick sanitizer script over all 3 team directories, add a `format_id` embedding bit + `is_perturbed` bit (see `REPORT_MODEL_INPUTS.md` §3.3), and keep EXP3 `gamma` floor `>= 0.08` with per-team weight clipping.

### 4.14 2-Sided Symmetric Early Resignation (`20%` Crit-Safeguard) + Systems Throughput Stack `[P1 | Low–Med Effort]` *(FP32 master weights already active in `v12`)*
- **Inspiring Comment(s):**
  - `@todo12345` (12/14/2026 5:10 AM, `general-page-6.txt`):
    > "we were actually already at ~1070 g/s before adding resign (resign only gave the last ~10%)."
  - `@open-cover` (11/30/2026 10:39 AM, `general-page-20.txt`):
    > "win choice shouldn't be 100 percent if you are crit prone though.. Like 94% or w/e"
    > "Like the prob of starmie critting one of its tbolts vs last mon cune is like 55%"
  - `@Xemor` (12/09/2026 1:18 PM, `general-page-12.txt`):
    > "Are you guys using fp32 master weights during training?"
    > "there's a lot of pitfalls with training bf16 without that"
  - `@open-cover` (11/08/2026 3:50 PM, `general-page-48.txt`):
    > "So I guess optimal is using batistas for training and shaos for search ... cus unlikely sim innacuracies get lost in the crowd so to speak"
  - `@Stone` (12/18/2026 3:24 PM, `general-page-2.txt`):
    > "fork.arrays() returns the entire battle state as 3 raw int32 NumPy arrays ... in 1.0 µs — 575× faster than fork.state() ... drops search_tracker_diff from ~1,006 µs → ~5 µs per leaf"
  - `@pre` & `@ele` (12/17/2026 7:16–7:21 PM, `general-page-2.txt`):
    > "@pre: worth a cool 10% speedup... bc most people are on Rust they can just do true PGO"
    > "@ele: I got ~15% from PGO on my engine"
  - `@alche` (11/04/2026 7:17 AM, `general-page-58.txt`):
    > "1. detect plateu / 2. randomly change some hyper parameters. / 3. If you can't get out of the rut, it stops training and forks it to 4 diff setup, and kills them if they are still plateu"
- **What We Interpreted From It:**
  - High-leverage engineering discipline: (1) always keep **FP32 master weights** (already true in our PyTorch autocast bf16 path—verify Muon buffers stay FP32!); (2) add `V < 0.03` early resignation during self-play **with a `20%` no-resign safeguard** so Gen 1 crit/freeze miracle comebacks stay calibrated in the critic (`+10%` throughput); (3) keep our Zig `libpkrl.so` zero-copy flat array interface (`fork.arrays()` equivalent) and compile with `ReleaseFast` + branch hints (`@branchHint(.likely)`) for `+10%` sim speed; (4) automate plateau detection → 4-way hyperparameter fork (LR/magnet/entropy) when running long Vast sweeps.

### 4.15 Split-NorMuon (`arXiv:2510.05491`) + Cautious Weight Decay (`arXiv:2510.12402`) + DAPO Clip-Higher + Two-Timescale Cooldown Actor LR `[P0 | Low Effort]`
- **Inspiring Source:**
  - `@batista` gists [`pkmnbotguy/0fab9f6127cadce3fdd7310567206f04`](https://gist.github.com/pkmnbotguy/0fab9f6127cadce3fdd7310567206f04) (`v10` Blueprint) & [`pkmnbotguy/6c132e0cb6f15dedd835da667ae3086a`](https://gist.github.com/pkmnbotguy/6c132e0cb6f15dedd835da667ae3086a) (*Making PPO Play Less Exploitatively*).
  - Key findings: Fused `qkv` and SwiGLU `w12` matrices orthogonalized as a single giant block corrupt per-projection conditioning under Newton-Schulz; chunking fused matrices first + applying **NorMuon** neuron-wise RMS normalization with Frobenius-norm restoration (`arXiv:2510.05491`) + **Cautious Weight Decay** (`CWD=0.02`, decaying only coordinates where `dw * w_old < 0`, `arXiv:2510.12402`) consistently stabilizes late-stage RL.
  - Pair with **DAPO Clip-Higher** (`clip_low=0.20, clip_high=0.28`) so rare under-sampled tactical moves can still receive full positive gradient without collapsing entropy, and **Two-Timescale Cooldown** (`actor_lr = 0.50×` during WSD cooldown) so the critic finishes locking onto the final Nash equilibrium while the policy settles smoothly.
- **Concrete Design for `v12`/`v13`:**
  - In `selfplay/py/muon.py`: split fused `qkv` (`chunk(3, dim=0)`) and SwiGLU `w12` (`chunk(2, dim=0)`) before Newton-Schulz orthogonalization, add per-neuron RMS normalization with Frobenius restoration (`NorMuon`), and switch Muon weight decay to Cautious Weight Decay (`mask = (u * p) > 0`).
  - In `selfplay/py/train_v9.py`: expose `--clip-high 0.28` (asymmetric PPO upper clip) and `--cooldown-actor-lr-mult 0.50`.

### 4.16 Active Search Training (`AST`) — 4 Autonomous Blind-Spot Triggers `[P1 | Med Effort]`
- **Inspiring Source:**
  - `@batista` gist [`pkmnbotguy/87f8778ee839d433c652f59a87cfddda`](https://gist.github.com/pkmnbotguy/87f8778ee839d433c652f59a87cfddda) (*Active Search Training*).
  - Key insight: Uniform ExIt wastes `~95%` of search compute on routine turns where the policy is already right. Instead, run a cheap 2-network disagreement pass (`v12_cur` vs `v11`/EMA) and fire search **only** on 4 high-leverage autonomous blind-spot triggers:
    1. **Cross-Brain Disagreement + Candidate Union Trick:** Trigger when `|V_cur - V_ref| >= 0.20` or `TV(π_cur, π_ref) >= 0.55`; seed the search matrix with the **union** of top actions from both nets so neither net's blind spot gets pruned.
    2. **Non-RNG Value-Cliff Rewind:** Detect large negative value drops `ΔV <= -0.22` that cannot be explained by crit/miss/freeze/full-para, rewind to `t - 1`, and run deep search on the exact blunder turn.
    3. **High-Leverage Contested Turns:** Trigger on top `q_spread` + high epistemic `sd_mc` disagreement turns.
    4. **Offline Live-Replay Loss Harvester:** Harvest turns from real ladder/tournament losses where `V` collapsed and feed them alongside triggers 1–3 into a `15–25%` search-label training buffer.
- **Concrete Design for `v12`/`v13`:**
  - Reuse our existing `v12` vs `v11` / EMA forward pass + `sd_mc` + `q_spread` to tag the top `1–2%` trigger states per rollout batch, run `oak` ExMMD search asynchronously on those states, and supervise `π` via reverse-KL MMD magnet (§4.7) + `joint_q` targets.

### 4.17 17-Model White-Box Mechanistic Predictors of Elo `[P0 | Low Effort]`
- **Inspiring Source:**
  - `@batista` gist [`pkmnbotguy/351a95c35d8ab6dfc09377388e468334`](https://gist.github.com/pkmnbotguy/351a95c35d8ab6dfc09377388e468334) (*17-Model White-Box Mechanistic Audit*).
  - Empirical correlations across 17 competitive Pokémon checkpoints:
    - **`late_brier` (turns 6+)** is the **#1 single predictor of true Elo (`r = -0.979`)** — far more predictive than turn-1–5 Brier or overall training loss.
    - **`tok_cos_sim`** (mean off-diagonal cosine similarity across entity tokens) strongly tracks representation collapse (`ρ = -0.970` with Elo — lower cosine similarity = sharper entity disentanglement).
    - **`field_flip`** (sensitivity of value/policy to direct `Field` token perturbation, `ρ = +0.797`) shows that the global `Field` token is often under-supervised unless explicitly targeted.
    - **`pol_margin` (`lp1 - lp2`)** tracks decisiveness cleanly without confounding legal-action count.
- **Concrete Design for `diag_v11_v12.py` & `train_v9.py`:**
  - Add `late_brier (t >= 6)`, `tok_cos_sim`, `field_flip`, and `pol_margin` to `diag_v11_v12.py` and log `tok_cos_sim` + `late_brier` every 200 iters as cheap early-warning health checks alongside `g_trunk`.

### 4.18 New Ranked Auxiliary Heads Beyond `v12` (`pdmg`, `fnext`, `leave`, `surv`, `onext`) `[P1 | Low–Med Effort]`
- **Inspiring Source:**
  - `@batista` gist [`pkmnbotguy/446e1810bbea836e267a1e876c255520`](https://gist.github.com/pkmnbotguy/446e1810bbea836e267a1e876c255520) (*Auxiliary Heads Ranked*).
  - Concrete high-signal training-only aux heads not yet in `v12` (all stripped at inference for `0` runtime cost):
    1. **`pdmg` (`[6, 6]` bilinear attacker → target rest-of-game damage matrix):** Supervises every pair of Pokémon on how much total HP damage `own_i` will inflict on `opp_j` over the rest of the game — directly trains wallbreaking & check-removal geometry (`@Ostro` p.54).
    2. **`fnext` (`[13]` soft CE — which Pokémon faints next, 12 slots + none):** Sharpens short-horizon tactical tempo and sac recognition.
    3. **`leave` (turns until active mon leaves the field):** Forces the trunk to forecast imminent switches/faints.
    4. **`surv` (per-mon survival horizon `1..5+` turns):** Captures multi-turn durability (e.g., paralyzed Starmie vs healthy Chansey).
    5. **`onext` (opponent's action at our *next* decision):** Complementary to `v12`'s same-turn `opp_pol_10`, encouraging 1-ply lookahead inside the trunk.
- **Concrete Design for `v13`:**
  - Add all 5 as lightweight training-only heads under `v12`'s existing `aux_trunk_scale=0.35` gradient cap so they enrich trunk representations without starving policy/value gradients.

### 4.19 Custom `16×64` In-Register Triton Short-Sequence Attention (`3.96×`) + Batched BF16 Newton-Schulz + `tensor._version` Dynamo Audit `[P1 | Med Effort]`
- **Inspiring Source:**
  - `@batista` gist [`pkmnbotguy/4d2175ea1a58554f5e33e4a31c930381`](https://gist.github.com/pkmnbotguy/4d2175ea1a58554f5e33e4a31c930381) (*26× Training Speedup Engineering Log*).
  - Key systems breakthroughs applicable directly to our `N=24, d_head=64` `LoxiasModel` on RTX 3090:
    1. **Custom `16×64` / `32×64` In-Register Triton Attention Kernel:** Keeps the entire `[N, N]` attention matrix (`24×24`) + `pair_bias` + softcap `30` + softmax strictly in registers/SRAM (no HBM round-trip for `[B, H, 24, 24]`!), measured **`3.96×` faster than `torch.compile` manual `Q@K^T` attention**!
    2. **Batched BF16 Newton-Schulz in Muon:** Stack same-shape 2D trunk weight gradients across all `L=6` layers (`6× qkv`, `6× proj`, `6× w12`, `6× w3`) and run Newton-Schulz in 4 batched `bmm` launches in BF16 instead of 24+ sequential Python-looped FP32 GEMMs.
    3. **`tensor._version` Dynamo Graph-Break Audit:** Audit `train_v9.py` / `loxias_model.py` with `TORCH_LOGS="graph_breaks"` for any hidden `tensor._version` or in-place mutation fallbacks that silently break compiled regions.
- **Concrete Design for `v12`/`v13`:**
  - Prototype batched BF16 NS in `muon.py` first (30 lines, zero Triton risk), then benchmark a fused Triton `24×64` attention kernel with fused `pair_bias` + `tanh(x/30)*30` softcap against `manual_attn=True` on `B=4096, d=512, H=8`.

### 4.20 Explicit NFSP Average-Policy Head (`π_avg`) + Style-Biased & Human-Clone League Opponents + Dedicated Exploiter League `[P1 | Med Effort]`
- **Inspiring Source:**
  - `@batista` gist [`pkmnbotguy/6c132e0cb6f15dedd835da667ae3086a`](https://gist.github.com/pkmnbotguy/6c132e0cb6f15dedd835da667ae3086a) (*Making PPO Play Less Exploitatively*).
  - `@Spreek` (`general-page-1.txt`): Went positive against every top ADV SPL human player after mixing a **frozen human-replay clone** into self-play RL training.
  - Key idea: Even with `MMD_KL=0.04@0.9995`, a single PPO policy head oscillates slightly around the Nash frontier. Training a dedicated **NFSP-style Average-Policy Head (`π_avg`)** via supervised reservoir cloning of past best-response trajectories (evaluated directly at test time) + populating `--external-opponents` with **style-biased opponents** (hyper-aggro, hyper-switch, stall/recovery-heavy), **frozen human BC clones**, and **periodic dedicated exploiters** (short 150-iter PPO best-responses trained against frozen `v12` and then frozen into the league) systematically seals tactical leaks that symmetric self-play misses.
- **Concrete Design for `v12`/`v13`:**
  - Add an auxiliary `avg_policy_head` updated on a reservoir buffer of self-play `(obs, pi_old)` pairs (zero interference with PPO loss via stop-grad or tiny weight), and wire 1–2 dedicated periodic exploiters + frozen human BC clones (`REPORT_HUMAN_EXPLOITATION.md` Method 4) into `train_v9.py`'s `--external-opponents` pool.

---

## Section 5 — Proven Architectural & Training Dead Ends (Do NOT Waste Compute)

| Dead End | Verified Inspiring Quote | Why It Fails for Us |
| :--- | :--- | :--- |
| **Unclamped Luck-Adjusted CE Targets (>1 Epoch)** | `@nessiedev` (11/07/2026 11:54 AM & 12:09 PM, `p.50`): *"I used luck adjustment in gating but not in training"* / *"like there's no stationary point ... so if you give it the same data over and over it will explode, not just converge and memorise"*; `@sauce` (11/09/2026 7:17 PM, `p.46`): *"My mistake: you asked at the start whether luck correction might cause an issue. I said no because it's unbiased, and missed this."* | Targets outside `[0, 1]` make binary CE unbounded below and explode logits. Keep AIVAT luck adjustment **strictly in evaluation/gating**, never in training loss. |
| **Learned-Router MoE (Single-Gen)** | `@alche` (11/02/2026 3:43 PM, `p.62`): *"moe is not helping with anything ... no i attempted 1 gen with moe"*; `@MissingNoZero` (12/14/2026 5:24 PM, `p.5`): *"currently testing going back to dense and no more moe."* | Hurts GPU utilization and destabilizes single-gen RL. Use **deterministic typed-token FFNs** (§1.3) or plain wider dense blocks (§1.2) instead. |
| **Direct Neuron / Weight Surgery** | `@batista` (11/06/2026 2:45 PM, `p.52`): *"Never mind , the neuron editing stuff was just noise , sad face"*; `@heyo392` (11/06/2026 2:46 PM, `p.52`): *"Neuron editing is not real imo"* | Direct weight editing failed replication; if steering at inference, use residual-stream difference-in-means vectors (§2.5), not neuron ablation. |
| **VinePPO (`arXiv:2410.01679`)** | `@nessiedev` (11/18/2026 8:41 PM, `p.36`): *"I would lean towards this not being an improvement, because I think the value networks are pretty good in Pokemon, and replacing them with MC rollouts is unlikely to be an improvement (under reasonable cost constraints)."* | Neural critics in Pokémon already have strong ranking accuracy; MC rollout replacement wastes 10× compute. |
| **`arXiv:2605.19235`** | `@sauce` (11/03/2026 10:33 AM, `p.60`): *"tried this, didn't help"* | Independently tested and yielded zero gain. |
| **Win-Con Survivor Aux Head** | `@Ostro` (11/06/2026 12:41 AM, `p.54`): *"Protecting your wincon isn't as important as removing whatever it is standing in the way between it and winning"*; `@LordNimnim` (11/07/2026 11:52 AM, `p.50`): *"trying to get 2 mons to an endstate to win is not good afaik"* | Over-preserves a single mon at the expense of breaking its checks; use `ovo_winprob` (§3.6) instead. |
| **Full-Time Train-Time ExIt & RNaD vs PPO+MMD** | `@HSahovic` (11/23/2026 2:16 PM, `p.32`): *"ExIt is a psyop"*; `@open-cover` (11/17/2026 7:26 PM, `p.37`): *"but tbf Rnad is dogshit"*; `@cryolite` (12/12/2026 12:34 PM, `p.8`): *"i tried rnad, helps a little"* | Equal-compute PPO+MMD crushes full-time ExIt and RNaD. Only use **selective post-facto search magnets** (§4.7–§4.8) or **cold-start ExIt → PPO**. |
| **Over-Engineering Value Head Architecture Alone** | `@ele` (12/17/2026 10:10 AM & 3:19 PM, `p.3`): *"I tried a number of architectures for value heads and saw no significant benefits in playing strength."* / *"how accurate value prediction is isn’t that important as long as it can correctly predict if one position is better than another"* | Fancy value-head MLPs alone don't move Elo; trunk representation quality, width (§1.2), and ranking fidelity (`HL-Gauss` + `Q(s, i, j)`) are what matter. |
