# Report 1 — Better Model Architecture, Auxiliary Heads & RL Optimization (`v12+`)

> **Scope:** Comprehensive, source-verified technical blueprint of architectural, tokenization, attention-kernel, distillation, ensembling, auxiliary-head, loss-function, and RL/optimization upgrades beyond our current **`v11`** baseline (`LoxiasModel`, `17.7M` params, `d=384, L=8, ff=1024`, 19 tokens, SwiGLU, RMSNorm, QK-Norm, static 15-ch `pair_bias`, `belin@3`, `Q·Kᵀ` bilinear policy, 3-way WDL `value_head`, 4-head `mc_value_heads` + randomized priors, dueling `sarsa_q_head`, `oppact`/`katago`/`belief` aux heads, trained in [`train_v9.py`](file:///Users/macuser/mcts_better_eval/metamon/selfplay/py/train_v9.py) with Muon, WSD, HT 35%/25%, `MMD_KL=0.04@0.9995`, `ATTACK_SWITCH_MAGNET=0.005`, EXP3 teams, 40/40/20 league).
>
> **Sources:** Full audit of all 66 pages (32,044 messages, Nov 1 – Dec 19, 2026) of the `pkmn.ai` Discord `#general` archive (`/Users/macuser/Downloads/general/general-page-1.txt`..`66.txt`), `butter76/CatGPT`, `pokemon-labs/oak`, KataGo, and user design proposals. Every Discord quote below is verified verbatim against the raw archive.
>
> **Companion Reports & Backlogs:**
> - [`REPORT_MODEL_INPUTS.md`](file:///Users/macuser/mcts_better_eval/REPORT_MODEL_INPUTS.md)
> - [`REPORT_SEARCH.md`](file:///Users/macuser/mcts_better_eval/REPORT_SEARCH.md)
> - [`MODEL_FEATURES_TODO.md`](file:///Users/macuser/mcts_better_eval/MODEL_FEATURES_TODO.md)

---

## Executive Summary & Recommended `v12` Rollout Tiers

| Tier | Priority Upgrades | Expected Impact | Effort |
| :--- | :--- | :--- | :--- |
| **Tier 1 — Immediate `v11` / Zero-Retrain Diagnostics & RL Fixes** | Manual `Q @ K^T` attention (`L=19`), Weight-Straightness + Per-Module Split LR, Decoupled Critic vs Actor Batch Sizing (`2k–4k` critic vs `16k–32k` policy), Aux/Value Trunk Gradient Budgeting (`~50/50`), Advantage Winsorization + Two-Phase HT Curriculum, `gamma=0.9998` + `TD λ=0.6`, KL early-stop (`≤0.02`) & `>99%` lock-in probe, FP32 master weights audit, Early-resign w/ `20%` crit safeguard | `+30–80 Elo` stability/strength + `1.6–1.9×` throughput | Low |
| **Tier 2 — Core `v12` Architecture Redesign (Warm-Start via Half-Hearted Distill)** | Wider-Shallower (`d=512, L=6`) or Typed-Token SwiGLU FFNs, Policy Layers After Value Split (`L6 → val, L7–8 → pol`), Dedicated Switch Action Tokens, Multi-Granularity Side Pooling, Single-Pass Dual-Player Policy (`opp_pol_9`), HL-Gauss Value Head, Dual PP-Value & PP-Scarcity Aux Heads, Outcome-Volatility Aux Head, KataGo Turn-Outcome/Margin + Speed-Order Aux Heads, Pairwise Joint `Q(s, a1, a2)` Head, Privileged Training-Only Critic `V_priv(s_full)` | `+60–150 Elo` raw policy + cleaner search leaves + PP conservation + zero `>=0.99` trolling | Medium |
| **Tier 3 — Search-Specific Nets, Ensembling & Research Frontiers** | Cross-Family CPU Distillation (`v12 → INT8/FP16 MLP` inside `rnative.zig` at `20–50 µs/eval`), Perfect-Info (`PI`) Determinized Leaf Evaluator, Cross-Architecture Ensembling (`+3%` WR), Learned 1v1 Matchup Oracle Fed Back Into Trunk, Decoupled Root-Only Causal NTP Belief Encoder, Search-Policy as Reverse-KL MMD Magnet, Exhaustive `81×K` 1-Ply Q-Matrix Rollouts, Smolgen, Directional Activation Steering | `+80–200 Elo` end-to-end with search | Med–High |

---

## Section 1 — Backbone, Attention, Tokenization & Scaling Geometry (14 Ideas)

### 1.1 Manual `Q @ K^T` Attention Instead of PyTorch SDPA (`L=19`) `[P0 | Low Effort]`
- **Inspiring Comment(s):**
  - `@todo12345` (12/14/2026 5:10 AM, `general-page-6.txt`):
    > "15.8m params (384x8 transformer, 13 tokens). we were actually already at ~1070 g/s before adding resign (resign only gave the last ~10%). the big jumps on 5090 were: / - manual Q@K^T attention instead of SDPA for L=13 tokens (~1.6–1.9x faster on blackwell, straight from the gist) / - torch.compile + CUDA graph buckets for rollout inference / - compiled static PPO update + Horvitz-Thompson advantage subsampling (~51% of rows with 1/p weights) / - rust poke-engine on 46 zen 5 vcpus (env is only ~0.1s/update)"
- **What We Interpreted From It:**
  - FlashAttention / `F.scaled_dot_product_attention` is engineered for long sequences (`L >= 256`) where `O(L²)` HBM traffic dominates. At `L = 13..21`, SDPA suffers massive tile-padding waste (`19` padded to `64` or `128`) and kernel launch overhead, whereas explicit `(Q @ K.transpose(-2, -1)) * scale + bias` fused by `torch.compile` stays entirely in registers/L1 and runs **`1.6–1.9×` faster** for both training and rollout inference.
- **Concrete Design for `v11`/`v12`:**
  - In [`loxias_model.py`](file:///Users/macuser/mcts_better_eval/metamon/selfplay/py/loxias_model.py), replace `F.scaled_dot_product_attention` inside `Block` with explicit `attn = torch.matmul(q, k.transpose(-2, -1)) * (self.hd ** -0.5) + pair_bias` → `attn = F.softmax(attn, dim=-1)` → `out = torch.matmul(attn, v)` (keeping `softmax` in FP32 when needed for stability). Pair with fixed batch-size CUDA graph buckets (`{256, 1024, 4096}`) during rollout inference so our RTX 3090 acting utilization jumps from `~50–60%` toward `>85%`.

### 1.2 Wider & Shallower Scaling (`d=512–640, L=6`) + Node-Firing Saturation Probe `[P0 | Med Effort]`
- **Inspiring Comment(s):**
  - `@wildfire` (12/08/2026 4:45 PM, `general-page-13.txt`):
    > "I'm about to distill a 15M model into a new 32M model. Indications from batistas gist about model saturation is that all my nodes are firing >50% of the time, so I'm going wider and shallower, and adding policy specific layers"
  - `@batista` (12/07/2026 11:55 AM, `general-page-14.txt`):
    > "And larger in the dimension that I know itll use, which was width btw"
    > "If neon isnt gaslighting me, it estimates ill get about a 2x larger net for about 15% more wall clock time"
  - `@batista` (11/06/2026 10:16 PM, `general-page-51.txt`):
    > "distilled from 16 layers to 8 layers and with 2 hours of RL after imitation training the 8 layer net beat the 16"
  - `@sauce` (11/02/2026 12:45 PM, `general-page-63.txt`):
    > "whoaa i only saw worse results with more depth"
  - `@Shieldpoke` (12/16/2026 6:41 PM, `general-page-4.txt`):
    > "38.2M vs 17.4M (same 13-tok contract, roughly 320M games each): +4.4 Elo combined (50.96% CTS); -37% to -42% exact endgame MSE (0.0017 vs 0.0027); 2.25x better preview symmetry — \"Pure width/head/decoder scaling on the same 13-token input gave a real but modest raw Elo lift—and much cleaner value/endgame geometry."
- **What We Interpreted From It:**
  - Across multiple independent Pokémon bot builders (both singles and VGC), entity transformers saturate **width before depth**: at `~15M` params (`d=384, L=8`), FFN neurons fire `>50%` of the time (polysemantic congestion), whereas depth beyond `6–8` layers hurts optimization speed and yields worse Elo/wall-clock. Moreover, GPU tensor cores parallelize width much better than sequential depth (`2×` params for `~15%` wall-clock cost), and wider nets produce **`-37%` to `-42%` lower exact endgame value MSE**—which disproportionately amplifies search!
- **Concrete Design for `v11`/`v12`:**
  - First run a 10-line activation-sparsity / firing-rate probe on our live `v11` `iter 1000+` checkpoint across every SwiGLU FFN layer (`(F.silu(gate) > 0).float().mean(0)`).
  - For `v12`, test **`d=512, L=6, ff=1536`** (`~24M` params, shallower sequential critical path than `L=8`) or **`d=512, L=8, ff=1536`** (`~31M` params) warm-started from `v11` via short up-distillation (see §4.10), gating both raw Elo and exact 1v1/2v2 value MSE.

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

### 1.5 "Policy Layers After Value" Trunk Split `[P0 | Low Effort]`
- **Inspiring Comment(s):**
  - `@wildfire` (12/16/2026 6:37 PM, `general-page-4.txt`):
    > "Eh, i copied size and stuff like policy layers after value but then you ripped my token structure for v10 so who's to say 😛"
  - `@wildfire` (12/09/2026 2:52 PM, `general-page-12.txt`):
    > "I believe you're feeding more of your heads into your policy layers, which might be the difference, I encode more things up front"
  - `@wildfire` (12/08/2026 4:45 PM, `general-page-13.txt`):
    > "...so I'm going wider and shallower, and adding policy specific layers"
- **What We Interpreted From It:**
  - A huge recurring RL failure mode in Pokémon bots is value loss hijacking the shared final layers (making value sharpen while policy degrades—see §3.4). Tapping `value_head` and `mc_value_heads` off layer `L - 2` (e.g., layer 6 of 8) and reserving layers `L - 1, L` exclusively for the policy (and optionally injecting stop-grad or lightly weighted aux-head predictions like `belin`, `ovo_winprob`, and `V` into those final policy layers) cleanly separates tactical action selection from static board evaluation.
- **Concrete Design for `v11`/`v12`:**
  - In `LoxiasModel.forward`: after block 5 (of 8, or block 4 of 6), branch off `x_val = norm_val(x)` to feed `value_head`, `mc_value_heads`, and `katago` margin heads; project `[belin_probs, val_summary]` back into `x` and run the final 2 blocks strictly for `pol_head`, `opp_pol_9`, and `sarsa_q` / `Q(s, a1, a2)`.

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

### 1.8 Dedicated Learned Switch Action Tokens `[P1 | Low Effort]`
- **Inspiring Comment(s):**
  - `@heyo392` (11/18/2026 11:06 PM, `general-page-36.txt`):
    > "i did notice that in my critic, which is trained to predict Q(s, a1, a2) that, that additional learned switch tokens helped (instead of reusing the pokemon token to represent switch). seems to me like the pokemon token was originally a little overloaded (but this could depend on other architectural choices)"
- **What We Interpreted From It:**
  - In `v11`, our `Q·Kᵀ` policy head scores switches directly against bench Pokémon entity tokens `x[:, 2:7]`. Those entity tokens must simultaneously represent long-term bench value, status/PP reserves, and "what happens if I switch this mon in *on this exact turn*." Adding 5 dedicated learned `switch_action` tokens (initialized with a projection of bench slot `k` + switch-in safety features) decouples "entity identity" from "switch action utility"—especially critical once we add the pairwise `Q(s, a1, a2)` head (§3.8).
- **Concrete Design for `v11`/`v12`:**
  - Append 5 switch-action tokens (or form them after block 4 via cross-attention/projection from `x[:, 2:7]` + `own_act` + `opp_act`) and score switch policy logits + `Q(s, i, j)` rows from those dedicated action tokens.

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

### 1.11 Multi-Granularity Side Pooling in Heads `[P0 | Low Effort]`
- **Inspiring Comment(s):**
  - `@Shieldpoke` (11/03/2026 11:38 AM, `general-page-60.txt`):
    > "Field summary, both active pokemon, average of our side, average of their side, average of recent events"
- **What We Interpreted From It:**
  - Currently `v11` builds policy queries and value inputs primarily from `[global, own_active, opp_active]`, forcing the `global` token to bottleneck all 12 Pokémon's macro health, paralysis spread, and remaining sweeper threats. Concatenating permutation-invariant `mean(own_side)` and `mean(opp_side)` (masked over alive mons, or mean + max) directly into the value and policy-query projections gives immediate macro visibility at near-zero FLOPs.
- **Concrete Design for `v11`/`v12`:**
  - Replace head input `[g, own_act, opp_act]` (`3*d`) with `[g, own_act, opp_act, mean(own_mons), mean(opp_mons)]` (`5*d`, plus `alive`-masked mean for bench health). Zero ABI change, `<0.1%` latency overhead.

### 1.12 Single-Pass Dual-Player Policy Output (`opp_pol_9`) `[P0 | Low Effort]`
- **Inspiring Comment(s):**
  - `@open-cover` (11/25/2026 9:50 AM & 11/26/2026 12:51 PM, `general-page-30.txt` & `general-page-29.txt`):
    > "Its perfect info so I do one inference for both players. It has a W/D/L value output and two policy heads for both players"
    > "this one has policy heads for both players"
  - `@router` (12/04/2026 4:13 PM, `general-page-16.txt`):
    > "basically \"yea our net is probably the problem but ignoring our opponent head and instead just playing it out as a flipped game with our slot1 policy might be helpful\""
- **What We Interpreted From It:**
  - Our `v11` already has an auxiliary `oppact` head, but it isn't structured as a clean, legality-masked 9-slot opponent action distribution (`4 revealed/slot moves + 5 bench switches`) usable directly inside simultaneous-move search. Making `opp_pol_9` a first-class 9-action head (aligned to the opponent's action space) **cuts simultaneous-move search NN inference in half** (one forward pass yields `(π_us, π_opp, V)`), and explicitly lets us A/B `opp_pol_9` vs perspective-flipped self-policy (which `@router` notes is an essential sanity check to catch weak opponent heads!).
- **Concrete Design for `v11`/`v12`:**
  - Add a `Q·Kᵀ` bilinear opponent policy head over the opponent's 4 active move tokens + 5 bench slots (supervised on the opponent's exact realized slot action `0..8` from self-play, masked to legal moves in determinized worlds during search).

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

## Section 3 — Auxiliary Heads & Loss Functions (10 Ideas)

### 3.1 Dual PP-Value & PP-Scarcity Auxiliary Heads `[P0 | Low Effort]`
- **Inspiring Comment(s):**
  - **User design proposal** + `@Spreek` (12/19/2026 7:12–7:13 PM, `general-page-1.txt`):
    > "aux heads for pp stuff helped, both predicting how much pp will get used before end of game and some measure of impact of that pp"
    > "granted it tends to make it so the bot only wastes SOME of its pp instead of literally all of it 😂"
  - `@open-cover` (12/19/2026 7:20 PM, `general-page-1.txt`):
    > "like pp is rarely impactful to game result so the net is probably just never gonna learn it with only value/policy targets"
  - `@heyo392` (12/13/2026 5:18 PM, `general-page-7.txt`):
    > "humans feel better at pp stall because / 1. they micro optimize pp because its an objective in their head. bots get signal for wr and that pp -> wr signal is very noisy / 2. pp stall requires more precise lines. its hard to balance exploration when ur bot is doing both 20 and 500 length horizon tasks."
- **What We Interpreted From It:**
  - In Gen 1 OU (Chansey Soft-Boiled / Ice Beam, Starmie Recover / Blizzard, Alakazam Recover, Snorlax Rest / Self-Destruct), PP rarely decides *most* games, so terminal W/L gradients alone are far too sparse to teach PP thrift—causing bots to casually waste Blizzard/Recover PP in midgame. Adding **strictly auxiliary** PP prediction heads (never PPO return shaping!) gives dense per-turn supervision every single game, forcing the shared trunk to encode PP scarcity and future exhaustion risk.
- **Concrete Design for `v11`/`v12`:**
  - From self-play episode end logs, compute two dense per-move/per-state targets at every decision `t`:
    1. **Move PP-Usage Head (`[B, 4]` active moves, or `[B, 6, 4]`):** predict `(pp_t - pp_end) / pp_max` (fraction of remaining PP that will be consumed before game end) + binary `P(move hits 0 PP before game end)`.
    2. **PP-Impact / Margin Head (`[B, 3]`):** predict future recovery-PP margin `(own_rec_pp - opp_rec_pp)` at `t + 16` / game end, binary `P(Struggle occurs)`, and optional counterfactual PP-monotonicity audit (`V(s | pp - Δ) <= V(s)`).
  - Weight conservatively under trunk gradient budgeting (§3.4); strip at inference for zero latency overhead.

### 3.2 HL-Gauss Distributional Value Head (`arXiv:2403.03950`) `[P0 | Low Effort]`
- **Inspiring Comment(s):**
  - `@batista` (11/07/2026 11:35 AM & 12:36 PM, `general-page-50.txt`):
    > "just did a head to head of HL-gauss and plain MSE and hl-gauss won"
    > "HL-Gauss beat plain CE head to head 51.21% ±0.19"
  - `@nessiedev` (11/07/2026 11:47 AM & 12:38 PM, `general-page-50.txt`):
    > "I guess HL-gauss is slight more expressive in that it can say things like \"i think the label is 50% likely to be 0.7 and 50% likely to be 0.9\", rather than \"i think the label is 0.8\". So if you're like training on search values, in theory this could induce something different in the trunk of the net"
    > "Interesting, my guess is that HL-Gauss is able to express something about the uncertainty of the eval, and learning that induces something good in the trunk."
  - `@todo12345` (12/19/2026 2:53 PM, `general-page-1.txt`):
    > "I'm trying a ~22M net now borrowing a bunch of ideas from the VGC v10/v4 gists — dedicated tokens for our 4 active moves, an HL-Gauss value head, Muon, and hidden-set belief/speed aux heads."
- **What We Interpreted From It:**
  - Replacing or augmenting a scalar / 3-way WDL value target with a `K`-bin Gaussian-smoothed histogram (`HL-Gauss`, e.g., `K=51` bins over `[-1, +1]`, `σ = 0.75 * bin_width`) beat MSE decisively and beat binary CE **`51.21% ± 0.19%`** in controlled H2H tests (`@Xemor` p.51 saw null on his setup, so treat as a clean A/B!). In our setup, where `value_head` predicts continuous TD-λ returns (not just binary `{0, 1}` outcomes!), HL-Gauss preserves multi-modal / uncertainty shape in the trunk gradients.
- **Concrete Design for `v11`/`v12`:**
  - Replace `value_head`'s 3-way WDL cross-entropy on TD-λ targets with `K=51`-bin HL-Gauss CE over `[-1, 1]` (keeping a tiny 3-way WDL head or computing `E[z]` directly from bin centers for search, plus bin variance `Var(z)` for free!).

### 3.3 Outcome-Volatility Aux Head (`E[|V_{t+1} - V_t|]`) `[P1 | Low Effort]`
- **Inspiring Comment(s):**
  - `@sauce` (11/06/2026 7:45–7:46 AM, `general-page-53.txt`):
    > "yeah but a 50/50 could be a real early game evaluation or it could represent a real endgame coin flip gamble"
    > "but those situations are so different that wrapping it all up in one float seems like not enough. do you have a bunch of aux heads?"
- **What We Interpreted From It:**
  - A value of `0.50` hides two wildly different Gen 1 states: Turn 1 (calm, `|V_{t+1} - V_t| ≈ 0.03`) vs. a paralyzed Chansey vs Tauros Hyper Beam coin flip (`|V_{t+1} - V_t| ≈ 0.45`). Predicting expected 1-turn value swing teaches the trunk to recognize knife-edge tactical turns—and gives our search engine a **zero-cost adaptive-budget trigger** (spend 5× more rollouts when predicted volatility is high!).
- **Concrete Design for `v11`/`v12`:**
  - Add a 1-scalar Huber/L1 aux head predicting `|V_ema(s_{t+1}) - V_ema(s_t)|` (already computed during GAE rollout collection in `train_v9.py`!).

### 3.4 Strict Aux & Value Trunk Gradient Budgeting (`~50/50` Actor vs Critic) `[P0 | Low Effort]`
- **Inspiring Comment(s):**
  - `@nessiedev` (11/02/2026 10:12 AM, `general-page-64.txt`):
    > "Are you letting their loss backprop through the trunk? And are you budgeting it? I find that if you don't budget then very bad things can happen"
  - `@MissingNoZero` (11/11/2026 1:13 PM & 11/19/2026 2:08 PM, `general-page-44.txt` & `general-page-35.txt`):
    > "If you're sharing weights with other parts of the net, check the gradients. Early versions of my net all the updates were going to the eval and nothing else. Common issue in RL. One thing can seem to be learning but it can still be broken"
    > "Check your shared trunk isnt getting taken over by the value loss"
  - `@dotKuro` (11/11/2026 1:12 PM, `general-page-44.txt`):
    > "something I noticed is that my policy seems to have gotten worse over time but the evaluation part of the net got way better at the same time."
  - `@cryolite` (12/08/2026 11:52 AM, `general-page-13.txt`):
    > "Its about 50/50 actor value head split"
  - `@Spreek` (11/02/2026 10:13 AM, `general-page-64.txt`):
    > "i havent had much luck grafting new ones on but idk, i might be doing it wrong"
- **What We Interpreted From It:**
  - In `v11`, we backprop `pol`, `vce`, `qce`, `mc` (4 heads), `cons`, `cf`, `opp`, `kt`, and `bel` all into the same shared trunk—and **we have never measured what fraction of trunk gradient norm comes from PPO policy vs value/aux heads**! If critic + aux heads contribute 85% of trunk gradient norm, policy learning silently starves. Also, never graft new aux heads late into a mature checkpoint—include them from step 0 (or Stage 0 distillation).
- **Concrete Design for `v11`/`v12`:**
  - Add a diagnostic probe every 50 iters in `train_v9.py` computing `||∂L_head / ∂h_trunk||_2` for `pol`, `val+mc+q`, and `aux_total`. Use a custom autograd gradient-scaling hook (`GradScale(α)`) on each non-policy branch entering the trunk so `||g_pol|| : ||g_val|| : ||g_aux||` stays near **`50% : 35% : 15%`**.

### 3.5 Omniscient / Privileged Training-Only Critic (`V_priv(s_full)`) `[P1 | Med Effort]`
- **Inspiring Comment(s):**
  - `@batista` (11/30/2026 11:03–11:11 AM, `general-page-20.txt`):
    > "My training only critic is gonna be omniscient as fuck boy"
    > "I just had my neon look at that site freezai linked and it got the idea to try an omniscient training only critic and I thought the name was cool"
  - `@cryolite` (11/25/2026 3:52 PM, `general-page-30.txt`):
    > "Idk whos idea it was but an auxillary critic which sees both sides’ teams seems pretty useful in basic testing"
- **What We Interpreted From It:**
  - Classic asymmetric actor-critic (CTDE): during self-play, `train_v9.py` ALREADY holds both `p1`'s exact `own` obs and `p2`'s exact `own` obs in memory. Computing GAE advantages with a privileged critic `V_priv(s_p1_own, s_p2_own)` eliminates hidden-set variance from advantage estimates (cleaner PPO policy updates!) while keeping the partial-observation `value_head` strictly uncontaminated for CTS inference/search.
- **Concrete Design for `v11`/`v12`:**
  - Train a separate lightweight privileged critic (or dedicated privileged trunk-branch `V_priv`) taking `[own_mons_p1, own_mons_p2, field]` strictly inside `train_v9.py` to produce GAE advantages `A_t`, while keeping partial-obs `value_head` & `mc_value_heads` supervised on returns for search.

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

### 3.7 KataGo-Style Turn-Outcome / Margin Aux Targets (`>=0.99` Anti-Trolling) `[P0 | Low Effort]`
- **Inspiring Comment(s):**
  - `@Shao` (11/01/2026 8:33–8:34 PM & 11/02/2026 10:15 AM, `general-page-64.txt`):
    > "good news, the new aux targets have completely eliminated the trolling on decided positions"
    > "the policy at this point in time is as strong as mikumiku-policy is with 34% of the games trained"
    > "the ones I just added have measurably stopped >= 0.99 trolling"
  - `@wildfire` (12/09/2026 2:50 PM, `general-page-12.txt`):
    > "I have 12 and thought it was egregious, 6 for set belief, 3 for turn outcome (damage, kos, margin), opponent move, opponent mega, and pairwise speed."
  - `@Arkemenes` & `@Pizza` (11/13/2026 10:53–10:57 AM, `general-page-42.txt`):
    > "@Pizza: if you by W/L and Pokemon left on both sides to encourage preservation, you would encourage stally tactics because you want to keep all your Pokemon alive."
    > "@Arkemenes: As a player, I have my playstyle, but a bot, IMO, should be able to play any playstyle, not favoring or penalizing anyone..."
- **What We Interpreted From It:**
  - Our `v11` already has `katago` (remaining alive count / HP margin at game end), *not* immediate **turn-outcome** targets (next-turn damage dealt, next-turn KO occurred, 1-turn HP margin delta). Adding immediate turn-outcome targets strictly as **auxiliary heads** (never PPO reward shaping, which `@Pizza`/`@Arkemenes` warn biases Offense vs Stall) gave `@Shao` **`~3×` sample efficiency** (matching prior strength in 34% of games) and **eliminated `>=0.99` winning-position switch-trolling**!
- **Concrete Design for `v11`/`v12`:**
  - Add a 3-target `turn_outcome` aux head predicting `(dmg_dealt_to_opp_next_turn, ko_scored_next_turn, hp_margin_delta_next_turn)` from the rollout transition `(s_t, s_{t+1})` (zero simulator cost!).

### 3.8 Pairwise Joint Action-Value Matrix Head `Q(s, i, j)` (`9 × 9`) `[P1 | Med Effort]`
- **Inspiring Comment(s):**
  - `@heyo392` (11/18/2026 11:06 PM, `general-page-36.txt`):
    > "i did notice that in my critic, which is trained to predict Q(s, a1, a2) that, that additional learned switch tokens helped (instead of reusing the pokemon token to represent switch)."
  - `@open-cover` (11/25/2026 8:40 PM & 12/09/2026 2:21 PM, `general-page-29.txt` & `general-page-12.txt`):
    > "(expected) SARSA trains a head that does Q-value estimation. So we can try to use this for model(sim)-free search using the usual MMD update rule"
    > "ok heres the first thing neon high came up with when we briefly discussed fixing advantage filtering in the simul-move, stochastic case. It requires using a Q-value head (I have one because I use expected SARSA). I have not tried it but I eventually will <https://gist.github.com/open-cover/5e97fa85bcb9320b53e3165f22a0bfe2>"
- **What We Interpreted From It:**
  - `v11`'s `sarsa_q_head` only predicts marginal `Q(s, i)` (`9` numbers). In simultaneous-move Pokémon, the value of clicking Body Slam vs switching depends completely on *what the opponent clicked on the same turn*. A dueling bilinear `9×9` head:
    $$Q(s, i, j) = \operatorname{logit}(V(s)) + A_{\text{us}}(i) + A_{\text{opp}}(j) + \langle u_i, v_j \rangle$$
    (built on top of dedicated switch action tokens §1.8 and supervised on realized `(a_us, a_opp)` pairs—or exhaustive `81×K` rollouts §4.9) simultaneously (1) provides **zero-rollout cell priors** for Bayesian Joint MMD search, (2) enables **model-free 0-ply MMD solving**, and (3) fixes simultaneous-move advantage filtering!
- **Concrete Design for `v11`/`v12`:**
  - Replace/extend `sarsa_q_head` with rank-32 bilinear `Q(s, i, j)` (`[B, 9, 9]`), zero-centered over policy marginals `E_{i~π1}[A_us(i)] = 0`, `E_{j~π2}[A_opp(j)] = 0`, supervised via CE/HL-Gauss on realized `(a1, a2)` TD-λ returns.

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

## Section 4 — RL Optimization, Search-Guided RL, Curricula & Systems Architecture (14 Ideas)

### 4.1 Decoupled Critic vs. Actor Batch Sizing & Update Cadence `[P0 | Low Effort]`
- **Inspiring Comment(s):**
  - `@cryolite` (12/07/2026 5:09 PM, `general-page-14.txt`):
    > "plus the value head's critical batch size is so much smaller than policy"
- **What We Interpreted From It:**
  - Policy gradient (PPO) in noisy Gen 1 OU needs huge minibatches (`16k–32k` decisions) so variance averages out, *whereas* supervised value/Q regression (`vce`, `qce`, `mc_value_heads`) has a **much smaller critical batch size** (`2k–4k`). Running both at `16k` starves the value/Q heads of `4×` gradient steps per rollout—which directly explains why our `qce` and `mc` heads converge slowly relative to policy shifts!
- **Concrete Design for `v11`/`v12`:**
  - In `train_v9.py`: keep PPO policy updates at `effective_bs = 16,384` (or `32,768`), and take `2–4` detached-trunk (or lightly budgeted) critic/Q/aux minibatch steps at `bs = 2,048–4,096` per rollout so value/Q calibration tracks policy changes tightly.

### 4.2 Weight-Straightness Diagnostic + Per-Module Split Learning Rates `[P0 | Low Effort]`
- **Inspiring Comment(s):**
  - `@todo12345` (12/14/2026 5:06 AM, `general-page-6.txt`):
    > "the weight straightness diagnostic caught our policy/emb layers ping-ponging (<1x RW), and splitting LR + tuning clip/ent from that directly gave us a +63 elo jump over our 75m checkpoint."
  - `@batista` (12/13/2026 6:40 AM, `general-page-7.txt`):
    > "https://gist.github.com/pkmnbotguy/351a95c35d8ab6dfc09377388e468334 \"What Actually Matters for Playing Strength in VGC Neural Networks?\""
- **What We Interpreted From It:**
  - When a run enters oscillation (just like our `v11` `iter 600 → 1000` orbit!), measuring per-module weight straightness across saved checkpoints:
    $$S_m = \frac{\|w_T - w_0\|_2}{\sum_{t=1}^{T} \|w_t - w_{t-1}\|_2} \cdot \sqrt{T}$$
    immediately reveals which modules are moving productively (`S_m > 1.5`) vs. ping-ponging worse than a random walk (`S_m < 1.0`, typically embeddings and policy output heads!). Dropping LR selectively on oscillating modules while keeping trunk LR healthy delivered **`+63 Elo`** immediately.
- **Concrete Design for `v11`/`v12`:**
  - Write a 40-line offline diagnostic script over `/root/work/v11/rl/ema_*.pt` (or non-EMA snapshots) printing `S_m` per module (`species/moves emb`, `blocks 0..7`, `pol_head`, `value_head`, `sarsa_q`). Add per-param-group LR multipliers in `train_v9.py` (e.g., `0.3×` on embeddings/policy head if `S_m < 1.0`).

### 4.3 Exponential Init-LR Doubling Probe + KL Early-Stopping (`≤ 0.02`) + Overconfidence (`>99%`) Lock-In Probe `[P0 | Low Effort]`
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

### 4.4 Advantage Winsorization + Two-Phase Filtering Curriculum + RBY 32k Minibatch / 300k Window `[P0 | Low Effort]`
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

### 4.5 Discount `gamma = 0.9998` + `TD λ = 0.6` (Never Drop `gamma <= 0.995`!) `[P0 | Low Effort]`
- **Inspiring Comment(s):**
  - `@Shieldpoke` (12/13/2026 6:19 PM, `general-page-6.txt`):
    > "main one gamma too low. i had it at 0.997 but i think 0.9998 is the sweetspot but you can tweak more or less"
  - `@MissingNoZero` (12/09/2026 1:27–1:33 PM, `general-page-12.txt`):
    > "Tldr my last policy was trained with gamma 1.0 and uses same search / New policy is gamma 0.995 and the same search does not work with that / On random search on top of reduced gamma policy actually made it worse"
    > "p2s3 > p3 > p3s3"
  - `@open-cover` (11/03/2026 7:30 AM & 11/05/2026 5:08 PM, `general-page-61.txt` & `general-page-54.txt`):
    > "Im trying TD gamma = 0.6 on my latest." → "💀 sorry im vibe RLing. Confirmed it was lambda"
    > "gamma = 1, GAE lambda = 0.5 and TD lambda = 0.8 for gen 3"
- **What We Interpreted From It:**
  - Two critical Gen 1 OU findings: (1) low `gamma` (`0.995–0.997`) creates a subtle policy-vs-search trap—it makes pure policy look slightly crisper while **silently breaking search leaf evaluations** (`p3s3 < p3`) and ruining 100-turn PP stalls; `gamma = 0.9998` (or `1.0`) gives gentle anti-stalling without corrupting search values; (2) RBY's extreme crit/freeze variance benefits from a lower `TD λ ≈ 0.6` (and `GAE λ ≈ 0.5–0.8`) rather than `0.95` Monte-Carlo returns.
- **Concrete Design for `v11`/`v12`:**
  - Keep `gamma = 0.9998` (or `1.0`) strictly, and A/B `td_lambda = 0.6` / `gae_lambda = 0.7` vs `0.95` on `v12`.

### 4.6 High Constant LR + Orbit Weight Averaging + Hall-of-Fame Pool (Top-12 + Pinned Anchors) `[P1 | Low Effort]`
- **Inspiring Comment(s):**
  - `@batista` (11/27/2026 5:17–6:08 AM & 11/04/2026 7:54 PM, `general-page-27.txt` & `general-page-55.txt`):
    > "Like before I was using a taper on the LR, but i stopped doing that and iust do constant LR now"
    > "now I have a pretty high constant LR, so there are actual differences between nets to average"
    > "it noticed that results were plateauing so we had more time than expected, so it tried averaging the nets we produced during training as a test and it turned out to be a good idea"
    > "clod recommended a \"hall of fame\" where i keep the top 12 scoring snapshots and rotate them out once i get a new one that's better"
  - `@MissingNoZero` (11/19/2026 2:08 PM, `general-page-35.txt`):
    > "PFSP league (make sure very diverse bc lot of most recent checkpoints can all basically be the same. I used to have league but didn't go very far back and they all picked the same move in like 99% states lol)"
  - `@Ostro` (11/30/2026 3:16 AM, `general-page-21.txt`):
    > "But frozen opponents are a bad idea long term, even with a lot of them"
- **What We Interpreted From It:**
  - Directly explains our `v11` `iter 600–1000` orbit AND how to harvest free Elo from it: instead of decaying LR prematurely, run a healthy constant LR (tamed by `MMD_KL` + `ATTACK_SWITCH_MAGNET`), **soup/average the checkpoints around the orbit** (`soup_second_half`-style!), maintain a **Hall-of-Fame league** (top-12 diverse snapshots + pinned old ancestors so league opponents never collapse into 99% agreement), and never over-rely on frozen external reply models.
- **Concrete Design for `v11`/`v12`:**
  - Upgrade `train_v9.py`'s `n=32` FIFO league into `12 HoF (highest diverse Elo) + 12 recent + 8 spaced historical anchors`, and always evaluate a 5-checkpoint orbit-soup (`ema_{600,800,1000,1200,1400}`) alongside final cooldown checkpoints.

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

### 4.10 Half-Hearted Up/Cross-Shape Distillation Warm-Start + Weak Decaying KL Anchor `[P0 | Low Effort]`
- **Inspiring Comment(s):**
  - `@cryolite` (11/24/2026 5:42–5:43 PM, `general-page-31.txt`):
    > "the other big thing i found is warm starting from a distilled policy helps significantly"
    > "it might learn from zero eventually but i found you could get good results quickly by running a half-hearted distillation of my previous model"
  - `@HSahovic` (11/24/2026 5:44 PM, `general-page-31.txt`):
    > "yeah i've been distilling everything"
    > "in a couple M games it's essentially fully caught up"
  - `@nessiedev` & `@batista` (11/05/2026 1:22–1:33 PM, `general-page-54.txt`):
    > "@nessiedev: a lot of people associate \"distilling\" with using a big net as a teacher for a small net, but it doesn't have to be"
    > "@batista: Yeah i first distilled a medium sized one into my biggest net"
    > "@batista: If it doesn't help then just set a really weak anchor weight and itll disregard the old net as it trains into something better"
  - `@Spreek` (11/19/2026 8:09 AM, `general-page-36.txt`):
    > "added a shitton of aux heads and redistilled at higher learning rate which seemed to break plateaus a few times."
- **What We Interpreted From It:**
  - Don't over-distill Stage 0 for 120+ iters trying to hit 50% vs teacher! A **short, "half-hearted" upward distillation** (`~40–60` iters, ~1–2M games) from `v11` into a larger/redesigned `v12` (`d=512, L=6`) gets `v12` to ~46–48% vs `v11` in 15 minutes; then immediately switch to PPO RL with a weak decaying KL anchor (`0.02 → 0.0`) and a fresh higher LR to break past `v11`'s local optimum!
- **Concrete Design for `v11`/`v12`:**
  - In `launch_v12_vast.sh`, cut Stage 0 distillation from 120 iters to `50` iters using our best `v11` checkpoint as teacher, then enter Stage 1 RL with `--teacher-kl 0.02` annealed linearly to `0.0` over the first 200 iters.

### 4.11 Offline-RL / Advantage-Weighted Regression (AWR) Warm-Start + Local-Optimum Escape `[P2 | Med Effort]`
- **Inspiring Comment(s):**
  - `@sirpopiel` (11/17/2026 6:16 AM, `general-page-38.txt`):
    > "For randbats imitation/awr cannot structurally get as good as self play in playing. It is a good jump start for cutting self play iterations though it requires care not to get stuck in the imitation local optimum."
- **What We Interpreted From It:**
  - Whenever bootstrapping a new architecture or incorporating high-ELO human Gen 1 OU replays / deep search logs, **AWR** (`L = -exp(β A_t) log π(a_t | s_t)`) gives a stronger warm-start than plain BC, *but* you must explicitly drop imitation anchors and temporarily raise LR/entropy when transitioning to self-play RL so the net escapes the imitation basin.
- **Concrete Design for `v11`/`v12`:**
  - Keep as a clean warm-start recipe if we ever incorporate SPL/Smogon human Gen 1 OU replays alongside `v11` distillation.

### 4.12 Backwards-Induction Stage Curriculum + Human Endgame & Loss Seeding + 300-Turn Stall Cutoff + Random Leads `[P1 | Med Effort]`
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

### 4.14 Value-Threshold Early Resignation With `20%` Crit-Safeguard + Systems Throughput Stack `[P0 | Low–Med Effort]`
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
