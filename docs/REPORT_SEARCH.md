# Report 3 — Better Search, Opponent-Uncertainty Penalties, Belief Inference & Evaluation Science

> **Note (`v12` Prerequisites Shipped):** The `v12` checkpoint already provides `opp_pol_10`, `joint_q [9×10]`, `val_layer=4` early-exit `forward_value`, `manual_attn`, `4× MC` LCB heads, `belin@3`, and `bf16` inference (see [`DEVLOG.md`](DEVLOG.md)). All test-time search algorithms below remain unimplemented and ready to build on top of `v12`.
>
> **Scope:** Comprehensive, source-verified technical blueprint for upgrading our test-time search harness ([`eval_exit_search.py`](file:///Users/macuser/mcts_better_eval/metamon/selfplay/py/eval_exit_search.py)) beyond our current baseline (`pdeep_qre(d=3, w=8)` at `53.8%` vs `base`, where unconstrained `pdeep_nash(d=2)` regressed to `49.1%` due to value noise / discontinuous Nash sensitivity) on top of **`v11`/`v12`** (`LoxiasModel`, `belin@3`, `K=16` conditional set posterior, 4-head `mc_value_heads`, dueling `sarsa_q_head`).
>
> **Sources:** Full audit of all 66 pages (32,044 messages, Nov 1 – Dec 19, 2026) of the `pkmn.ai` Discord `#general` archive (`/Users/macuser/Downloads/general/general-page-1.txt`..`66.txt`), [`oak/docs/search.md`](file:///Users/macuser/mcts_better_eval/oak/docs/search.md) (`pokemon-labs/oak`), and `butter76/CatGPT`. Every Discord and repo quote below is verified verbatim.
>
> **Companion Reports & Backlogs:**
> - [`REPORT_MODEL_ARCHITECTURE.md`](REPORT_MODEL_ARCHITECTURE.md)
> - [`REPORT_MODEL_INPUTS.md`](REPORT_MODEL_INPUTS.md)
> - [`SEARCH_VARIANTS_TODO.md`](file:///Users/macuser/mcts_better_eval/SEARCH_VARIANTS_TODO.md)

---

## Executive Summary & Experiment Ladder

| Phase | Core Upgrades to Implement in [`eval_exit_search.py`](file:///Users/macuser/mcts_better_eval/metamon/selfplay/py/eval_exit_search.py) | Why Now / Expected Gain |
| :--- | :--- | :--- |
| **Phase 1 — Immediate High-ROI Search Engine** | `oak`-style **Two-Sided Bayesian Joint ExMMD** (`3×3` types, `budget=1024`, `rounds=4`, `shrink=1`, `eta=1`) + **Singles `exMMD` Clairvoyance Bug Fix** (`W_worlds × R_rolls` decoupled RNG!) + **Batched Side-1 POV Opponent Priors (`+4.35–6.39%`!) & "Brain in a Jar" Two-Stage Cloning** + **Empirical-Matrix RD** (`T=50/200/500`) + **Opponent-Model Uncertainty Penalties** (KL-ball soft-min, asymmetric `foe_alpha/foe_beta`, downside semideviation, safe `ε`-exploitation) + **`temp=1.0` w/ `<1/N` clipping** + **Non-EMA / Flatter checkpoint check** + **Wiring `belin@3` into per-turn fresh world redraws** | Directly fixes our `pdeep_nash(d=2)` regression (`49.1%`), prevents RNG-peeking & hidden-set blindness, and targets `oak`'s **`+120–228 Elo`** search lift |
| **Phase 2 — Deep Tree, Pruning, Endgame & Belief Precision** | **Zero-Variance KO-Boundary Binary Splits (`P(KO)=k/39`) + Lazy Best-First Additive RNG** (`min_path=0.05, max_leaves=6`) + **`KL(y_w* || pi_y,w)` Value-Net Exploit Audit**, **Asymmetric Opponent-Exhaustive Search + Node Merging**, **Equilibrium-in-Support**, **2-Ply Double Oracle + State-Hash Transpositions (`2×` fewer NN evals)**, **Iterative Nash-Weighted Selective Deepening + Dual-POV Leaf Averaging**, **Explicit Chance-Branch Enumeration (Plies 1–2)**, **Tactical Forced-Cell Seeding**, **Exact `2.4 µs` Bareiss Nash Solver**, **Exact 1v1/2v2 Asymmetric-Risk Endgame Solver** (`0%`-out minimax ahead + exact hail-mary mass behind), **Bayesian Action-Likelihood World Weighting + Forward-Replay Filter**, **Turn-1 Deep ExMMD Opening Book** | Unlocks depth 2–4 cleanly in high-RNG RBY, eliminates disproven-world, RNG-noise, & endgame blunders |
| **Phase 3 — Fast Gating, Diagnostics & Scaling** | **Two-Gate Fast Search Validator** (100 critical RBY puzzles + 500 random-pos KL gate), **Paired Team-Swapped Match Harness + AIVAT (`15–30%` variance cut) + Paired ΔBrier + 5-Cat Davidson MAP + Elo-Slope Exploitiness + Automated Search-Param League**, **BF16 / INT8-MLP (`rnative.zig`) `8–16×` Search Acceleration**, **Adaptive World/Depth + Pondering** | Makes every search experiment statistically trustworthy in minutes instead of days |

---

## Section 1 — Bayesian Joint MMD / ExMMD / RD & Matrix Solvers

### 1.1 Two-Sided Bayesian Joint MMD with Extragradient (Mirror-Prox) `[P0 | Med Effort]`
- **Inspiring Comment(s) & Repo Source:**
  - `@open-cover` (12/18/2026 6:56–6:58 PM, `general-page-1.txt`):
    > "im no1 in rby rn with basically vanilla ataraxos"
    > "and test-time search is ExtraGradient MMD/Repllilcator Dynamics over root bayesian game"
  - `@open-cover` (11/28/2026 9:01 PM, `general-page-23.txt`; 11/24/2026 3:06 PM, `general-page-31.txt`; 11/15/2026 11:05 AM, `general-page-39.txt`):
    > "Im doing 1024 rollouts on 3x3 worlds"
    > "And this is with 1x4 worlds which is not really the right use case for BayesNash since the bot can't bluff. It thinks the opp always knows its sets"
    > "32 worlds is crazyy... like you spread your search budget too thin like that. 4-8 is probably ideal"
  - `@batista` (12/18/2026 8:23–8:42 AM, `general-page-2.txt`):
    > "https://gist.github.com/pkmnbotguy/f233f5439051b843e6d17425dc4490ae gist about exmmd search, which also contains some code so hopefully you can just drop it into your own bot and see if it helps"
  - [`oak/docs/search.md`](file:///Users/macuser/mcts_better_eval/oak/docs/search.md) (§2.1–§2.6, §5, §8):
    > "Why our side needs types too: with only `A0`, the opponent's response would condition on our real hidden team. That is information it does not have, and it makes the search over-pessimistic."
    > "Plain MMD at a 'reasonable' step (`0.1–1`) **cycles silently**. It hits the iteration cap and returns an arbitrary point on the orbit. Use extragradient, or check the KKT residual."
    > "Never accumulate `q` across solves... Store the cell sums `total` and counts `count`, and recompute `q1, q2` from `Q_AB` at every solve."
    > "What we took from it: **rounds matter most** (`r4 > r2 > r1`, and `r1` was retired)... `d4r4b1k3x3_team`: +228 Elo vs vanilla (22-10); `d4r4b2k1x1_team`: +181 Elo (14-8)."
- **What We Interpreted From It:**
  - This is the single highest-conviction search upgrade available for Gen 1 OU. Our current `pdeep_qre` and `pdeep_nash` don't solve a two-sided Bayesian game (`A0..A_{n_A-1}` × `B0..B_{n_B-1}`), don't shrink empty/thin cells toward marginal priors, and either under-adapt to opponent responses or collapse discontinuously on noisy leaf values (`pdeep_nash(d=2) = 49.1%`). ExMMD solves the exact KL-regularized Bayesian equilibrium in the last iterate at linear rate (`eta = 1.0`, ~330–430 iters warm-started) while preserving bluffing via `n_A = 3` self-types.
- **Concrete Design for `eval_exit_search.py`:**
  - Implement `pdeep_exmmd` faithfully reproducing [`oak/docs/search.md`](file:///Users/macuser/mcts_better_eval/oak/docs/search.md) §2–§3 + all 5 unit tests in §7:
    - `n_A = 3` (`A0` = true own team, `A1..A2` = resampled own hidden info from foe's public view), `n_B ∈ {3, 4, 6}`.
    - Force both `(i, j)` at root, roll out `depth ∈ {2, 4}` turns, accumulate raw `(total[A,B,i,j], count[A,B,i,j])`, shrink empty/thin cells with `s = 1` toward `prior_ij = mean(row(i), col(j))` (or `v12`'s `Q(s, i, j)` head!).
    - Extragradient MMD (`alpha=0.002, beta=0.02, eta=1.0, tol=1e-5`, warm-started across `rounds=4`, `budget=1024`, `floor=0.25`).
    - Also test fast ablations: `1x1` Joint MMD (zero belief sampling, pure opponent-response table — `+181 Elo` in `oak`), `per_pair` mode, and `depth=1, budget=64`.

### 1.2 Empirical-Matrix Bayesian Replicator Dynamics (`rd_rby5`) `[P0 | Low Effort]`
- **Inspiring Comment(s) & Repo Source:**
  - `@open-cover` (12/10/2026 9:36–9:38 PM, `general-page-10.txt`):
    > "Yes — MMD is literally just Replicator Dynamics plus linear pull-back (weight decay) toward the magnet logits"
    > "Replicator Dynamics is implemented on logits and each step with just add, to each action's logit in each world the quantity `lr * advantage`"
  - [`oak/docs/search.md`](file:///Users/macuser/mcts_better_eval/oak/docs/search.md) (§4.1–§4.3):
    > "Always keep the empirical `Q` table. Sample-based bandit RD discards previous rounds' samples... Matrix RD (`rd_mat_500`) closely tracks `mmd_joint`... At high budget (`B = 2048`) under a bad prior, `rd_mat_500` slightly edges out `mmd_joint` (`0.163` vs `0.185`) because RD lets the bad prior wash out."
- **What We Interpreted From It:**
  - On the exact same `(total, count) → Q` empirical payoff table, running time-averaged logit-space RD initialized at `log(π)` acts as a *decaying* prior tether (`~1/(T·lr)`): `T=50` strongly trusts a good prior (winning at thin budgets `B=128–512`), while `T=500` washes out a bad prior (winning at high budgets `B=2048`). Trivial 20-line A/B sibling to ExMMD!
- **Concrete Design for `eval_exit_search.py`:**
  - Add `--solver {exmmd, rd_matrix}` over the exact same `cell_means` table and sweep `T ∈ {50, 200, 500}` alongside ExMMD's `beta ∈ {0.01, 0.02, 0.05}`.

### 1.3 Action Selection: `temp = 1.0` + Uniform-Threshold Clipping (`p < 1/N`) `[P0 | Low Effort]`
- **Inspiring Comment(s):**
  - `@open-cover` (11/01/2026 9:03 AM & 11/19/2026 10:11–10:12 AM, `general-page-65.txt` & `general-page-36.txt`):
    > "I use temp = 1 and I use a clipping param that (after temp/etc) zeros anything less than `k / num_actions`. I use k = 1 so pruning anything less than uniform"
    > "All my models used temp 1 with clipping"
    > "During test time. I don't like the idea of using temp in domain with mixed equilibrium"
  - `@cryolite` (11/19/2026 9:48–10:21 AM, `general-page-36.txt`):
    > "The main issue appears to be that the model is insufficiently decisive (argmax vs argmax tours are much better than temp 1 vs temp 1)"
    > "i think clipping is also fine for this yeah"
- **What We Interpreted From It:**
  - We already saw this phenomenon directly in our own `v11` logs (`T=0` vs `base` beating `T=1` on indecisive checkpoints, while `pdeep_nash(T=1)` dropped `1.5%` vs `T=0`!). Temperature sharpening (`T < 1`) distorts exact Nash mixing proportions (e.g., turning a `60/40` mix into `85/15`), whereas **threshold clipping (`p < k / num_legal`, `k ∈ {0.5, 1.0}`) followed by renormalized `T=1.0` sampling** cleanly deletes blunder tails (`1–10%` garbage moves) while preserving exact equilibrium mixing ratios among top moves!
- **Concrete Design for `eval_exit_search.py`:**
  - Add `--clip-k {0.0, 0.5, 1.0}` applied to `p1_A0` before `T=1.0` sampling (fallback to argmax if all actions `< k/N`), and benchmark `T=1 + clip(k=1.0)` vs `T=0` argmax and raw `T=1`.

### 1.4 Search-Specific Checkpoint Selection (Test Non-EMA & Flatter Checkpoints) `[P0 | Low Effort]`
- **Inspiring Comment(s):**
  - `@cryolite` (12/12/2026 12:17 PM, `general-page-8.txt`):
    > "the issue i am getting is that search does not benefit EMA models"
  - `@tinywater` (12/17/2026 6:53–6:55 AM, `general-page-3.txt`):
    > "one thing thats a bit counterintuitive is that the network best suited for search gets policymoggled by a pure policy bot"
    > "like i can gain a lot of strength by making my policy worse (i think move distribution gets flatter) so then search can find the actual good moves when policy is wrong"
  - `@sauce` (11/08/2026 6:11 AM, `general-page-49.txt`):
    > "my policy has to be strong but in a specific way with high entropy"
  - `@LordNimnim` (11/10/2026 3:22–3:25 PM, `general-page-45.txt`):
    > "its policy move choices are like 80-90+ each turn pre search ... like it very rarely overwrites it policy move"
- **What We Interpreted From It:**
  - Up until now we have ONLY evaluated `ema_*.pt` checkpoints under search! If a checkpoint has overly sharp priors (`80–95%` on one move) or over-smoothed EMA weights, `beta KL(p || pi)` prevents ExMMD/QRE from overriding bad policy priors—meaning the checkpoint that wins `T=0` raw policy evals is often NOT the checkpoint that wins *with search*!
- **Concrete Design for `eval_exit_search.py`:**
  - Always evaluate **both** `ema_*.pt` and raw `latest.pt` (non-EMA), plus test temperature-softening the root prior (`pi_root ∝ pi^{1/τ_prior}`, `τ_prior ∈ {1.0, 1.25, 1.5}`) before feeding it into ExMMD's magnet.

### 1.5 Growing-Tree ExMMD: Warm-Start, Depth-Scaled Magnets, Leverage Gating & Full-Tree Posterior Restart `[P1 | Med Effort]`
- **Inspiring Comment(s):**
  - `@open-cover` (12/18/2026 1:21–1:26 PM & 4:21 PM, `general-page-2.txt`):
    > "When we grow the tree by a node the rollouts will use the refined search policy at that point instead of the fixed prior. So its only really profitable if we have reason to believe a future turn is tricky or its value is partiularly important to the shallower nodes decision making"
    > "This is where softer methods like (ex)MMD or Replicator Dynamics shine but it probably requires some refinement, in the sense that you probably cant use the same magnet params/lr/etc on each node regardless of depth"
    > "My existing setup only does like 4/8 rounds which are analogous to CRM iterations. So when I add nodes I can actually afford to just restart the posterior update steps for entire tree"
- **What We Interpreted From It:**
  - Extending 1-ply root ExMMD to depth 2–3 fails if every interior node uses the same loose `beta = 0.02` magnet (too few rollouts per interior cell → noisy equilibria!). Instead: (1) only expand interior nodes that have high root leverage / high policy uncertainty, (2) scale the prior magnet **stronger** and step size **smaller** with depth (`beta(d) = beta_0 * 2^d`), and (3) after adding a new interior node, run a cheap 4–8 round full-tree logit-RD/ExMMD restart propagating the updated subgame values up to the root.
- **Concrete Design for `eval_exit_search.py`:**
  - Build a depth-2 growing-tree ExMMD variant expanding only the top-`K` (`K=4..8`) root cells `(i, j)` ranked by `p1(i) * p2(j) * H(child)`, with `beta(d=1) = 0.06` at child nodes and 4-round warm-started re-solves.

### 1.6 Dual-Factorized Policy Storage (Root Edge-Marginals vs. Ply-2+ Cell-Pairs) + True Average-Strategy Extraction `[P1 | Med Effort]`
- **Inspiring Comment(s):**
  - `@open-cover` (11/02/2026 12:24 PM, `general-page-63.txt`):
    > "So I imagine a say 3x3 type (team) matrix so the cells are determinizations of the public info. We can store players policies in two places: 1. Per player per type, along the edges or 2. Both players policies per type pair"
  - `@pmariglia` (11/08/2026 7:14–7:23 AM, `general-page-49.txt`):
    > "I believe your code is missing the crucial average strategy calculation. You need to calculate that in order to get the theoretical guarantees that regret-matching provides. Otherwise you're using the current strategy / argmax as the final decision."
    > "the strategy that you sample during a mcts selection step should _not_ be the same as the final strategy that has the theoretical guarantees."
  - `@heyo392` (11/08/2026 9:59 AM, `general-page-49.txt`):
    > "no-regret algorithms average strategy converges whereas your final strategy has cycles"
- **What We Interpreted From It:**
  - Two structural invariants: (1) At the **root**, policies MUST live along the **edges** (`π1(a1 | A)` and `π2(a2 | B)`) so neither player cheats using the other's private type; at **ply 2+**, switching to cell-local policies `(A, B)` keeps tree memory tractable (`O(1)` per leaf). (2) Whenever using non-contracting solvers (RD, CFR+, RM+), ALWAYS return the **iterate-weighted average strategy** (`bar_p`), NEVER the last cycling iterate!

### 1.7 Exact-Arithmetic `2.4 µs` 9×9 Zero-Sum Nash Solver (`lrsnash` Bareiss Mod-$2^{64}$) `[P2 | Med Effort]`
- **Inspiring Comment(s):**
  - `@open-cover` (11/24/2026 7:58–8:05 PM, `general-page-31.txt`):
    > "sloppy delicious knowledge <https://github.com/pokemon-labs/lrsnash/blob/rewrite/PERFORMANCE.md>"
    > "> Exact division is a multiplication. In lrs's integer dictionary every entry is a minor of the input matrix (Bareiss / Sylvester identity), so this division is always exact. Exact division by an odd number e equals multiplication by e⁻¹ modulo 2^64. Four Newton steps compute that inverse."
    > "But the biggest gain was that my hacky early stop (return one nash instead of all of them) was still enumerating all of p1's extreme nash"
- **What We Interpreted From It:**
  - Exact integer-arithmetic 9×9 zero-sum Nash via Bareiss mod-$2^{64}$ inverse multiplication + stopping at the **first** extreme Nash vertex runs in **`2.4 µs`** (`1,450×` faster than standard LP/simplex!). While pure unconstrained Nash is unsafe on noisy neural values (§6), an ultra-fast `2.4 µs` exact solver is *ideal* for **exact 1v1/2v2 terminal endgame tablebases** (§3.12) where leaf payoffs are exact probabilities, not noisy neural estimates!
- **Concrete Design for `eval_exit_search.py` / `rnative.zig`:**
  - Port the ~150-line integer Bareiss + first-vertex 9×9 zero-sum solver into Zig (`selfplay/zig/`) for our exact 1v1/2v2 endgame solver (§3.12).

### 1.8 Full-Width 1-Ply Simultaneous Expectimax + KL-Regularized 9×9 CFR+ / RM+ `[P1 | Low Effort]`
- **Inspiring Comment(s):**
  - `@batista` (11/27/2026 2:07 PM, `general-page-26.txt`):
    > "\"Gen 1 OU (what we just built): Full-width 1-ply simultaneous Expectimax + KL-regularized 9×9 Nash (CFR+ / Regret Matching+).\" Is my current plan for gen 1"
- **What We Interpreted From It:**
  - In Gen 1 OU singles, `9×9 = 81` cells is tiny enough that at depth 1 we can enumerate **all legal `(i, j)` pairs deterministically** (zero root-cell sampling noise!) across `3×3` worlds (or `1×4` worlds with `K` chance outcomes) and solve the regularized 9×9 game via **KL-regularized CFR+ / RM+** anchored to `v11`'s policy prior—giving a rock-solid, zero-variance A/B challenger to rollout-based ExMMD.
- **Concrete Design for `eval_exit_search.py`:**
  - Add `pdeep_cfr1p`: exhaustively step all legal `(i, j)` pairs at depth 1 (with explicit chance-branching §3.8), solve with KL-regularized CFR+ (returning average strategy `bar_p`), and benchmark directly against `pdeep_exmmd(d=1..4)`.

### 1.9 Equilibrium-in-Support Solving `[P0 | Low Effort]`
- **Inspiring Comment(s):**
  - `@Shao` (11/10/2026 11:22 AM & 12:37 PM, `general-page-46.txt`):
    > "1st place is solving for equilibrium in support"
    > "3rd place is solving for equilibrium unchanged"
    > "I put two versions of the same exact bot on the ots-random ladder, one solving for \"equilibrium\" and one solving for in-support and unsurprisingly the one that does in support wins more"
- **What We Interpreted From It:**
  - Unconstrained Nash over all 9 legal moves lets noisy low-prior trash actions creep into the equilibrium support (the Optimizer's Curse!). Restricting the matrix equilibrium solve to the **policy/candidate support** (e.g., actions with `π(a) >= τ_supp` or top-`k` plus tactical forced-cells §3.4) moved the **exact same neural network from #3 to #1** on the leaderboard!
- **Concrete Design for `eval_exit_search.py`:**
  - Add `--support-thresh {0.0, 0.02, 0.05}` filtering our action set `g1_A` (while keeping opponent's action set exhaustive per §3.1!) before solving ExMMD/RD/CFR+.

---

## Section 2 — Opponent-Model Uncertainty Penalties, Safe Exploitation & Opponent Regimes

> **Core Motivation:** `@Spreek` (11/19/2026 8:09 AM, `general-page-36.txt`):
> *"search wise adding some penalty terms to make it less confident in modelling opponents choices helped a lot."*

### 2.1 KL-Ball / Entropic-Risk (Soft-Min) Penalty Over Opponent Choices `[P0 | Low Effort]`
- **Inspiring Comment(s):**
  - `@Spreek` (11/19/2026 8:09 AM, `general-page-36.txt`):
    > "search wise adding some penalty terms to make it less confident in modelling opponents choices helped a lot."
- **What We Interpreted From It:**
  - Standard expected value `q1(i) = E_{j ~ p2}[Q(i, j)]` assumes our model of the opponent's reply distribution `p2` is exact—so search happily picks a "cute read" move that wins `+0.15` if the opponent plays the predicted switch, even if it loses `-0.80` on the opponent's unpredicted attack! The exact mathematical dual of a **distributionally robust KL-ball** around `p2` (`min_{p̃2 : KL(p̃2 || p2) <= δ} E_{p̃2}[Q(i, j)]`) is the **entropic-risk / soft-min** operator:
    $$q_1^{\text{rob}}(i) = -\frac{1}{\gamma} \log \sum_{j \in g_2} p_2(j)\,\exp\!\big(-\gamma\, Q(i, j)\big)$$
    As `γ → 0`, this recovers standard expectation; as `γ → ∞`, it recovers minimax worst-case; at moderate `γ ∈ [0.5, 4.0]`, it smoothly penalizes actions vulnerable to opponent-prediction errors!
- **Concrete Design for `eval_exit_search.py`:**
  - Replace/augment `q1_A(i)` inside `pdeep_qre` and `pdeep_exmmd` (for our side's response step or final action selection) with `q1_rob(i; gamma)` and sweep `gamma ∈ {0.0, 0.5, 1.0, 2.0, 4.0}`.

### 2.2 Asymmetric Foe Regularization, Temperature Flattening & Trembling-Hand Uniform Mix `[P0 | Low Effort]`
- **Inspiring Source:** `@Spreek` (11/19/2026 8:09 AM, `general-page-36.txt`, above) + [`oak/docs/search.md`](file:///Users/macuser/mcts_better_eval/oak/docs/search.md) §2.4 (`foe_beta` parameter already separated from `beta`!).
- **What We Interpreted From It:**
  - In ExMMD, we can make the solver systematically less overconfident about opponent replies via three orthogonal levers: (1) **higher `foe_alpha`** (stronger pull toward uniform/attack-switch entropy for the foe), (2) **lower `foe_beta`** (trusting our net's prediction `π2` less than our own `π1`), and (3) **flattened + trembling-hand foe prior**: `p2_soft = (1 - ε_u) * softmax(log(π2) / τ_opp) + ε_u * uniform(g2)`.
- **Concrete Design for `eval_exit_search.py`:**
  - Sweep `foe_beta / beta ∈ {0.25, 0.5, 1.0}`, `foe_alpha ∈ {0.002, 0.01, 0.03}`, `τ_opp ∈ {1.0, 1.25, 1.5, 2.0}`, and `ε_u ∈ {0.0, 0.05, 0.15}`.

### 2.3 Downside-Semideviation / CVaR Penalty Across Opponent Responses `[P0 | Low Effort]`
- **Inspiring Comment(s):**
  - `@Shao` (11/09/2026 8:47 AM, `general-page-47.txt`):
    > "I left it running overnight with a setting that discourages more risky lines even if the evaluation is good"
- **What We Interpreted From It:**
  - Unlike symmetric variance (which unfairly penalizes *upside* blowouts!), **downside semideviation** penalizes ONLY replies `j` where `Q(i, j)` drops sharply below our action's mean `μ_i`:
    $$U(i) = \mu_i - c_{\text{down}} \sqrt{\mathbb{E}_{j \sim p_2}\!\big[\max(0,\, \mu_i - Q(i, j))^2\big]}$$
    This directly suppresses brittle "50/50 guess-right-or-lose" lines in favor of solid Gen 1 plays (e.g., clicking Body Slam / Thunder Wave / safe Chansey pivot instead of gambling on a double-switch).
- **Concrete Design for `eval_exit_search.py`:**
  - Sweep `c_down ∈ {0.0, 0.15, 0.30, 0.50}` on top of the empirical `Q` matrix (zero extra rollouts!).

### 2.4 Safe $\varepsilon$-Exploitation Around the Nash Polytope `[P1 | Low Effort]`
- **Inspiring Comment(s):**
  - `@open-cover` (11/09/2026 10:58–11:00 AM, `general-page-47.txt`):
    > "The simplest example is if you have two nash strategies, say A and B. If you have some prediction of the opp's policy, you can pick the one that scores the best vs that prediction"
    > "Most constant sum matrices have a unique nash though"
    > "But for eps > 0, the region in your probability space with exploitability <= eps has dimension at least one"
    > "And so this is a region you can use to exploit your opp without giving up too much advantage, in the worst case"
- **What We Interpreted From It:**
  - Pure best-response to `π2` is dangerously exploitable (`Sing` into paralyzed Tauros!), while pure Nash leaves EV on the table against predictable opponents. Solving:
    $$\max_{p_1 \in \Delta(g_1)}\; p_1^\top Q\, \hat{p}_2 \quad \text{s.t.} \quad \min_{j \in g_2} (p_1^\top Q)_j \ge v_{\text{Nash}} - \varepsilon$$
    (a tiny 9-variable LP!) harvests maximum EV against our predicted opponent reply `p̂2` while **provably capping worst-case exploitability at `ε`** (e.g., `ε = 0.02` win-prob)!
- **Concrete Design for `eval_exit_search.py`:**
  - Add `--safe-exploit-eps {0.01, 0.02, 0.04}` post-processing the converged `Q` table via a 10-line LP / projected-gradient solve after finding `v_Nash`.

### 2.5 Behavioral Opponent-Type Mixture & Mixture-of-Predictors Calibration `[P1 | Low Effort]`
- **Inspiring Comment(s):**
  - `@HSahovic` (11/16/2026 12:54–12:55 PM, `general-page-38.txt`):
    > "if so i'd look into opp prediction calibration. if not maybe more into the value function calibration"
    > "i've have limited success at better calibration by mixing a couple of policies derived from my predictions"
  - `@Ostro` (11/06/2026 9:42–9:54 PM, `general-page-51.txt`):
    > "Strongbot. There aren't a ton of bots that get the weakbot reply model but I get a lot of games against them because they're extremely fast"
  - `@nessiedev` (11/06/2026 4:02 PM, `general-page-52.txt`):
    > "yomi is like an exploiting knife-fight. Nash is where you end up when both players respect each other and you take the idea to its conclusion. But there's no rule you have to respect your opponent."
- **What We Interpreted From It:**
  - At **zero extra rollout cost**, we can replicate the foe's type dimension in ExMMD across multiple **behavioral opponent priors** on the *same* `Q_AB(i, j)` table: e.g., `50%` equilibrium self-play net (`π2`), `25%` high-entropy flattened (`τ=2.0`), `25%` greedy/max-damage heuristic (`T=0.3` or fast Gen 1 damage-calc policy). That automatically hedges against both strong equilibrium bots and greedy damage-clicking opponents!

### 2.6 Interior-Node Rollout Softening & Pessimistic Cell-Count / `sd_mc` LCB `[P1 | Low Effort]`
- **Inspiring Source:** `@Spreek` (11/19/2026 8:09 AM, `general-page-36.txt`) + our own `v11` 4-head `mc_value_heads` (`sd_mc`).
- **What We Interpreted From It:**
  - Even with robust root solving, if interior rollout plies sample opponent moves greedily (`T=0`), rollouts still hallucinate an overly predictable opponent. Softening interior opponent rollouts (`opp_rollout_T = 1.25`) AND subtracting a tiny pessimistic LCB on thin/uncertain cells (`Q_lcb(i,j) = Q(i,j) - c_n / sqrt(count_ij + 1) - c_mc * sd_mc_ij`) prevents search from chasing lucky 1-sample or high-epistemic-uncertainty cells.

### 2.7 Wire `v12`'s `opp_pol_10` Into Search + Online MLE Reply Calibrator, Regime Switching (Nash vs MCTS) & Anti-Exploit Temp `[P1 | Med Effort]` *(neural `opp_pol_10` head already built in `v12`)*
- **Inspiring Comment(s):**
  - `@router` (12/04/2026 4:57 PM, `general-page-16.txt`):
    > "follow up: this actually didnt help, the opponent head is actually pretty good"
  - `@sirpopiel` (11/12/2026 3:17 PM, `general-page-43.txt`):
    > "a calibrator of the expected reply fit with maximum likelihood on previous games which can just change temperature/how much to trust network vs search/whether to just predict using foiul play (there are a lot of bots on the ladder which are much closer to foul play in predictions wrt my network predicts)"
  - `@wildfire` (12/15/2026 5:12–5:25 PM, `general-page-5.txt`):
    > "better than nash has to be hard reading greedy right, nash is only better if you'r enot sure"
    > "obviously it's not perfect, so that's why you don't hardread but shift your nash based on your prediction"
  - `@Shieldpoke` (11/13/2026 7:21 PM, `general-page-40.txt`):
    > "Okay i checked the numbers on my nash vs mcts, it seems nash is slightly better vs top level play and slightly worse vs lower level play"
  - `@Ostro` & `@batista` (11/13/2026 9:01–9:16 PM, `general-page-39.txt`):
    > "@Ostro: Then no, it's anti exploit tech ... It also does exploit a bit in a very indirect way"
    > "@batista: is it increasing temperature against opponents that it's losing against?"
- **What We Interpreted From It:**
  - Four complementary online adaptation tricks: (1) use our dedicated `opp_pol_9` head (§1.12 of Architecture Report) rather than perspective-flipped self-policy once validated; (2) use **ExMMD/Nash** against top-tier opponents, while shifting weight toward **safe `ε`-exploitation** if an opponent repeatedly plays 0%-Nash-weight moves mid-game; (3) over multi-game matches against a named opponent, fit a tiny 3-parameter MLE reply calibrator (temp, net-vs-heuristic mix, Nash-vs-exploit); (4) if losing a match to an exploiter, slightly raise root temperature / tighten toward Nash to kill predictability.

### 2.8 Surprise-Weighted Information-Hiding Penalty (`-λ · (-log P_opp(reveal))`) `[P2 | Low Effort]`
- **Inspiring Comment(s):**
  - `@obi` (11/02/2026 1:34 PM, `general-page-63.txt`):
    > "Technical Machine has a very naive implementation of information hiding. I'm planning on improving that quite a bit (a penalty for revealing team information the more surprising it is, instead of a flat penalty)."
- **What We Interpreted From It:**
  - In Gen 1 OU, revealing an expected Chansey Soft-Boiled costs almost zero info equity, whereas revealing a hidden 6th-slot `Tauros`, `Zapdos`, `Explosion` Snorlax, or `Counter` Chansey unnecessarily gives away massive strategic leverage! Adding a small surprise-weighted penalty `-λ · (-log P_opp(reveal | public_state))` (using our `K=16` set prior from the opponent's POV) protects surprise bluffs—especially in `1×N` or depth-1 searches where `n_A = 3` self-types don't capture multi-turn info value.

---

## Section 3 — Tree Search, Pruning, Chance-Branching, Endgame Solvers & Pondering

### 3.1 Asymmetric Opponent-Exhaustive Search + Similar-Node Merging `[P0 | Med Effort]`
- **Inspiring Comment(s):**
  - `@Shao` (11/03/2026 9:45 AM, `general-page-61.txt`):
    > "I was leaving too much on the table on the opponent side before"
    > "I build my own side from top policy actions since they tend to be pretty good already, but then I'm looking more exhaustively at the opponent side with some smarter pruning/merging of similar nodes before deepening them"
- **What We Interpreted From It:**
  - Symmetric top-`k` pruning (`top-4 × top-4`) is backwards! Our own top-`k` policy actions are usually strong, *but* pruning the opponent's low-prior moves causes catastrophic blind spots when the opponent has a rare killer refutation (e.g., Surprise Explosion, Counter, Amnesia, or raw switch to Rhydon!). Expanding **our side via policy support (`top-4..5` + forced cells)** while expanding **all legal opponent replies (`all <= 9`)**—and merging near-identical resulting states before ply 2—closes the blind spot at modest cost.
- **Concrete Design for `eval_exit_search.py`:**
  - In `pdeep_exmmd` / `pdeep_cfr1p`, prune `g1_A` to support (`π1 >= 0.02` or top-5) while keeping `g2_B` **100% exhaustive** (all legal opponent actions receive at least 1 probe/cell).

### 3.2 2-Ply Double Oracle with Lazy Expansion + State-Hash Transposition Compression `[P1 | Med Effort]`
- **Inspiring Comment(s):**
  - `@wildfire` (12/09/2026 7:57–7:58 PM & 12/10/2026 5:09 AM, `general-page-11.txt`):
    > "7500 turns/s, which is about 3750 unique leaves because I compress identical game states down to 1 eval by hashing them"
    > "straight up searching top 6 moves on each side according to policy is ~7800, double oracle with 2ply lazy expansion is the slowest at 7400"
    > "https://gist.github.com/wildfire111/6c9949afb0d17ae22150567a84d48423"
- **What We Interpreted From It:**
  - Two immediate wins: (1) **State-hash transposition deduplication** across batched search leaves cuts neural network forward passes **in half** (`7,500 → 3,750` unique leaves—huge in Gen 1 OU where switch-backs, missed moves, full-paras, and Recover loops produce identical board states!); (2) **2-ply lazy Double Oracle** starts with top policy actions and lazily adds best-response deviations only when a candidate beats the current equilibrium value.
- **Concrete Design for `eval_exit_search.py`:**
  - Hash every leaf observation tensor (64-bit xxhash/FNV on quantized `(hp, status, pp, active, revealed)`) inside each GPU batch before `model(obs)`, deduplicating identical leaves (`~1.5–2.0×` free search speedup immediately!).

### 3.3 Iterative Nash-Weighted Selective Deepening + Dual-Perspective Leaf Value Averaging `[P1 | Low Effort]`
- **Inspiring Comment(s):**
  - `@wildfire` (12/13/2026 6:19–6:20 AM, `general-page-7.txt`):
    > "For every pair of plans, in every world, we step into turn 1 so that we see intimidate weather etc. then we score those worlds averaged from both perspectives. Using those scores, we solve bayesian nash across all worlds. Then we have an optional step where we take the highest weight pairs and run a turn 1 proper search on them, replacing the old score with the new search one, and resolving the nash as it goes."
  - `@pre` (12/07/2026 9:41 PM, `general-page-14.txt`):
    > "consistent +13% to +27% P1-vs-P2 gap across ADV, SV, and RAND, in both match positions — strongly suggesting a P1/P2 asymmetry in foul-play/poke-engine itself rather than Showdown"
- **What We Interpreted From It:**
  - (1) Scoring leaves symmetrically as `V_sym(s) = 0.5 * (V(s_p1) + (1 - V(s_p2)))` cancels systematic P1/P2 seat bias in the value net (`2×` evals at ply 1, or free once we add a symmetric single-pass head). (2) Rather than wasting ply-2 compute uniformly across all 81 root cells, solve 1-ply Bayesian ExMMD first, then **iteratively deepen ONLY the highest `p1(i) * p2(j)` Nash-weight cells** and re-solve after each refinement!

### 3.4 Tactical Blind-Spot Candidate Injection Into Root Search ("Forced Cell Seeding") `[P0 | Low Effort]`
- **Inspiring Comment(s):**
  - `@wildfire` (12/13/2026 12:41–12:43 AM, `general-page-8.txt`):
    > "I've just started injecting appropriate side attacks into the search candidates so that that cell is at least explored, and if it's important enough will figure into the nash"
    > "Injecting the side attack into search will hopefully teach it to the policy because I'm training it partially on search labels, particularly the turn before value collapsed unexpectedly"
  - `@ButteredCat` (12/13/2026 12:07 AM, `general-page-8.txt`):
    > "My bot often doesn't even bring these mons together, and even when I force the leads, the combo doesn't make it into the search candidates in the first place."
- **What We Interpreted From It:**
  - Any policy-pruned search (`top-k` or `π >= 0.02`) is blind to rare high-leverage Gen 1 tactics when the raw policy prior assigns them `0.5%`. Always **force-seed** a short list of Gen 1 tactical moves into the root candidate set whenever legal: `Explosion / Self-Destruct`, `Counter` (vs Normal/Fighting attacker), `Rest`, `Sleep` moves (when Sleep Clause inactive), `Hyper Beam` (when `p_total_ko > 0.3`), and faster `Wrap/Clamp`. If the move is bad, ExMMD assigns it `0%`; if it's a game-winning refutation, search actually discovers it!

### 3.5 Cheap Unilateral-Deviation Exploitability Probing + Statistical Likelihood-Test Filter `[P2 | Med Effort]`
- **Inspiring Comment(s):**
  - `@open-cover` (11/02/2026 1:32 PM, `general-page-63.txt`):
    > "maybe you just check exploitability of the priors on some small percentage of turns. You could maybe even try to do it cheaply but sampling each unilateral devation in the action pairs once. Then repeat and have some sort of likelihood test that you are actually uncovering a refutation to either players prior"
- **What We Interpreted From It:**
  - Instead of spending `1,024` rollouts on every routine Gen 1 turn, first probe the **`O(A1 + A2) <= 18` single-step unilateral deviations** around the prior (`4.5×` cheaper than `9×9`). Only if a deviation passes a statistical likelihood test (filtering out single-rollout Gen 1 crits/freezes!) do we escalate the turn to full `1,024`-rollout ExMMD. Doubles effective search depth on critical turns for the same total game clock!

### 3.6 Epistemic-Uncertainty-Gated Progressive Widening (`σ_MC` Gating) `[P1 | Low Effort]`
- **Inspiring Comment(s):**
  - `@heyo392` (12/18/2026 4:26–4:27 PM, `general-page-2.txt`):
    > "i did something similar with progressive widening of the game tree and running cfr + regularizing towards policy prior"
    > "it helped when i made my bot pilot unfamiliar teams but hurt when it used its own teams"
  - `@pmariglia` (12/16/2026 8:33 AM, `general-page-4.txt`):
    > "rollouts vs no rollouts (dont do random rollouts pls lol), selection algo, damage roll clamping, progressive widening, etc etc"
- **What We Interpreted From It:**
  - Look closely at `@heyo392`'s nuance: loosening the prior magnet and widening search **helped on unfamiliar/OOD teams** but **hurt on familiar in-distribution positions**! Our `v11` ALREADY has a 4-head `mc_value_heads` epistemic uncertainty score `σ_MC` (plus randomized priors!). Scaling ExMMD's prior magnet inversely with `σ_MC` (`beta_eff = beta_base / (1 + k * σ_MC)`) keeps tight priors on familiar Gen 1 states while automatically widening search on OOD states!

### 3.7 Domain-Rule Search Action Pruning With Explicit Edge-Case Exception Lists `[P1 | Low Effort]`
- **Inspiring Comment(s):**
  - `@nessiedev` (11/23/2026 8:04 PM, `general-page-31.txt`):
    > "In Nessie, I prune side-targeting except in some (pretty long) list of cases... There's definitely both false positive and false negatives to my exception list. But it mostly avoids super wasteful search and I feel it identifies like >95% of the cases when self-targetting could be reasonable."
  - `@freezai` (11/12/2026 5:53 AM, `general-page-44.txt`):
    > "in early iterations of my singles bot it would try to get a 4th spike up, but I wasn't sure if I should block that as an option or otherwise influence it in some way because it might affect later situations where a 4th spike might make sense like vs a predicted rapid spin or in a pp stall"
- **What We Interpreted From It:**
  - Strictly at **depth >= 2** in test-time search (NEVER during RL training, per `@freezai`'s warning!), prune strictly dominated Gen 1 moves to concentrate branching factor: (a) Sleep moves when Sleep Clause is already active, (b) `Thunder Wave` / `Stun Spore` into a statused foe when opponent has 0 healthy switch-ins (exception: low-PP stall turn), (c) Ground into Flying / Normal into Ghost / Electric into Ground when opponent has 0 non-immune switch-ins (exception: PP stall / Counter / Hyper Beam recharge bait).

### 3.8 Explicit Chance-Branch Enumeration on Plies 1–2 (Additive/Expected Ply 3+) `[P0 | Med Effort]`
- **Inspiring Comment(s):**
  - `@batista` (11/30/2026 1:08 PM, `general-page-20.txt`):
    > "chance branch enumeration is really clever. Im gonna test it out but I cant imagine its not better than what im doing now"
  - `@wildfire` (12/09/2026 8:06–8:07 PM, `general-page-11.txt`):
    > "for my endgame solver I am testing using full rng (some approximation) for the first one or two plys, then switching to more abstraction the deeper I get"
    > "like I'm not using every damage roll for example, but I am splitting on hits and misses and burns/freezes, but from ply 3 and onwards I'm doing additive valuation instead of splitting"
  - `@nessiedev` (11/01/2026 10:30 AM, `general-page-65.txt`):
    > "This picture of a search is enough to understand like 90% of how Nessie searches (this pair of actions for each side has an usually high number of chance events, which is why this cell (A2-B2) has so many children"
- **What We Interpreted From It:**
  - Gen 1 OU is dominated by discrete binary/trinary chance events on ply 1: **hit vs miss** (`Blizzard 90%`, `Sleep Powder 75%`, `Hypnosis 60%`, `Hyper Beam 90%`), **crit vs non-crit** (`21–25%`!), **freeze (`10%`)**, **full paralysis (`25%`)**, **Body Slam para (`30%`)**, and **speed ties (`50%`)**. Estimating `Q_AB(i, j)` with 3 random MC rollouts has gigantic variance (`SE ~ 0.25`)! Explicitly enumerating the 2–6 major discrete chance branches (ignoring 16 damage rolls by using median roll or low/high split) on **ply 1** (and ply 2 in endgames) weighted by exact analytic probabilities **slashes cell-estimation variance to near zero**.
- **Concrete Design for `eval_exit_search.py` / `rnative.zig`:**
  - Expose deterministic outcome-override flags in `rnative.zig` (or stratify forced-event seeds on ply 1 for `{hit/miss, crit/nocrit, para/move, speed_tie}`) and compute exact probability-weighted expectation `Q(i, j) = Σ_c P(c) V(s_{i,j,c})` on ply 1!

### 3.9 High-Width DUCT / Vanilla PUCT + Actor Prior + Root Nash Pooling & Imperfect-Info Opponent-Search MCTS `[P1 | Med Effort]`
- **Inspiring Comment(s):**
  - `@cryolite` (11/19/2026 11:55 AM – 12:43 PM, `general-page-36.txt`):
    > "Try vanilla puct? Need to choose params correctly"
    > "It was hurting until i crossed a couple dozen nodes per turn tho"
    > "for me puct is like +150 elo"
    > "i am searching a few thousand nodes per turn"
  - `@xTimeCrystal` (11/13/2026 6:47–6:57 PM, `general-page-40.txt`):
    > "we try 32 different opponent worlds (each world is a randomly drawn set that is consistent with information thus far) and 256 simulations (each simulation has its own rng seed and opp choices)"
    > "idk the payoff matrix doesnt work so well ... i found plainer MCTS worked better"
- **What We Interpreted From It:**
  - Matrix ExMMD is not the only proven winner in Gen 1! `@cryolite` achieved **`+150 Elo`** in RBY using high-width DUCT / vanilla PUCT + actor prior + root Nash pooling once crossing a **minimum node floor** (a few dozen nodes/turn; below that, search hurts!), scaling up to several thousand nodes/turn with his distilled `20 µs` Zig model. Benchmark DUCT/PUCT head-to-head against ExMMD once we have fast batched inference (or the distilled Zig MLP).

### 3.10 KataGo Subtree Value Bias Correction (Countering the Optimizer's Curse) `[P1 | Med Effort]`
- **Inspiring Comment(s):**
  - `@batista` (11/15/2026 11:36 AM, `general-page-39.txt`):
    > "\"Tonight's discovery, in one sentence: the net's value scores have systematic errors, and the search — being an optimiser — systematically drives right into them. It's like grading your homework with a rubric you wrote yourself: the mistakes aren't random noise that averages out; they're the same blind spots, and the search exploits its own blind spots believing they're strengths.\""
  - `@MissingNoZero` (11/15/2026 11:43 AM, `general-page-39.txt`):
    > "it's a well-known effect, the optimizer's curse. The open question is the fix"
  - `@Mowatia` (12/11/2026 7:54 PM, `general-page-9.txt`, replying to `@open-cover`: *"subtracting the nets systematic bias in a given position"*):
    > "https://github.com/lightvector/KataGo/blob/master/docs/KataGoMethods.md#subtree-value-bias-correction"
- **What We Interpreted From It:**
  - Directly explains why deeper search often degrades when using a single imperfect value net: the net systematically overvalues certain tactical states (e.g., paralyzed setup mons or low-PP Chanseys), and search actively steers into those blind spots! KataGo's **Subtree Value Bias Correction** tracks the mean difference between raw neural leaf eval `V_raw(s)` and backed-up deeper search value `V_search(s)` per `(active_pair / action_key)` within the search tree and subtracts a shrunk fraction of that local bias from sibling leaves (complemented by Cross-Architecture Ensembling §4.5!).

### 3.11 Likelihood Search (LKS) & Dueling `Q(s, a)` / `Q(s, i, j)` Root-Cell Warm-Starting `[P2 | Low Effort]`
- **Inspiring Source:** `butter76/CatGPT` (Nikhil Reddy's GitHub repo: Likelihood Search / LKS — prioritizing expansion by `P(action_sequence)` likelihood rather than flat UCB exploration) + our `v11` `sarsa_q_head` & `v12` `Q(s, i, j)` (`@open-cover` p.29).
- **What We Interpreted From It:**
  - Instead of initializing empty root cells with generic `mean(row, col)` shrinkage (which fails completely on round 1 before cells are visited!), warm-start `prior_ij` directly from `v11`'s `sarsa_q_head` (and `v12`'s `9×9` `Q(s, i, j)`), and test LKS-style probability-product prioritization when expanding depth-2+ lines so search spends zero budget on `0.01%`-probability opponent lines.

### 3.12 Two-Stage Full Search + Exact 1v1/2v2 Memoized Endgame Solver (With Crits + Asymmetric Risk!) `[P1 | High Effort]`
- **Inspiring Comment(s):**
  - `@obi` (11/02/2026 4:32 PM, `general-page-62.txt`):
    > "My general search algorithm is: search n turns ahead with a normal full search. At the end, do a 1v1 evaluation for each Pokemon alive on each team. Do a search in each of those matchups m turns ahead... I can run n=2, m=1 very fast."
  - `@sauce` (11/29/2026 8:30 AM & 11/01/2026 7:07 PM, `general-page-22.txt` & `general-page-64.txt`):
    > "yeah my endgame solver doesn't account for crits unfortunately lol"
    > "enemy always crits, double protect always fails, etc"
  - `@Montana` (11/12/2026 9:09 PM, `general-page-42.txt`):
    > "Like they give their opponent a really low odds chance to wiggle out that they could have made 0, or they don't go for the better of two low odds hail mary plays on the losing end (ie I need a flinch to win vs I need a crit to win, or those + a double protect). / Something humans can logic out but bots need to do a lottt of simulations to get accurate."
  - `@freezai` (11/16/2026 11:54 AM, `general-page-38.txt`):
    > "The opponent 'cheats' and knows what moves you're clicking so it selects the best move vs you. The point being you have to prove your win is guaranteed"
  - `@wildfire` (12/10/2026 5:12 AM, `general-page-11.txt`):
    > "I've simultaneously been working on an endgame solver that looks for deterministic lines deeper than search using pessimistic rng. Initial findings are that it's a clear upgrade over just search, but not by much and it's a massive increase in compute... looking like .2-.3% winrate"
- **What We Interpreted From It:**
  - In Gen 1 OU `1v1` and `2v2` endgames, finite MC rollouts (`64–256` samples) systematically fail at both extremes:
    - **When ahead (`V > 0.85`):** MC rollouts can't distinguish a `100%` guaranteed win from a `96%` win that loses to one Starmie crit! Running an exact **pessimistic-RNG / "cheating opponent" minimax** (enemy always crits/max-rolls, we never crit/min-roll, moves can miss) certifies **0%-out guaranteed lines**!
    - **When behind (`V < 0.15`):** MC rollouts see `0/50` wins on both a `2%` crit-out and a `10%` Blizzard-freeze out, picking randomly! An **exact chance-probability memoized endgame solver** (with Gen 1 crits explicitly included—never omit crits like `@sauce` p.22!) deterministically maximizes exact survival probability mass.
    - **Note `@wildfire`'s ROI caveat (`+0.2–0.3%` WR):** keep the endgame solver scoped strictly to compact `1v1`/`2v2` memoized states in Zig (`rnative.zig`) using the `2.4 µs` Bareiss Nash solver (§1.7) so compute stays tiny!

### 3.13 Adaptive World/Depth Schedule, KL Stopping, Simultaneous Pondering & Time Banking `[P1 | Low–Med Effort]`
- **Inspiring Comment(s):**
  - `@Shieldpoke` (11/13/2026 7:30–7:32 PM, `general-page-40.txt`):
    > "More guesses and less deep at the start / And fewer guesses and more deep as more info is revealed"
    > "So if a human takes a while uve gone thru like a million sims"
  - `@MissingNoZero` (11/13/2026 7:27–7:33 PM, `general-page-40.txt`):
    > "did you notice harborlark27 is running some type of adaptive search? They had some turns at 90s vs me. Mostly mid game. Lower median beginning and end"
    > "Only downside is what of you waste your banked search just bc opp is doing it but it's not on a difficult turn and then you have less for the turns you wanted to search more for"
  - `@pre` (11/13/2026 7:33 PM, `general-page-40.txt`):
    > "on this note, im curious if we think pondering is any use in pokemon"
  - `@ilikenoms#5432` (11/10/2026 4:38–4:41 PM, `general-page-45.txt`):
    > "Like you could say if I search another step how much variance do I resolve"
    > "Or measure something else like KL between current distri and one more search step distri"
- **What We Interpreted From It:**
  - Static budgets (`budget=1024, worlds=3×3` every single turn) waste 80% of search compute on forced/obvious turns while starving razor-thin midgame pivots. Instead:
    1. **Adaptive worlds vs depth:** early game (`<=2` foe mons revealed) → `6–8` foe worlds × `depth 2`; late game (`5–6` revealed) → `1–2` worlds × `depth 4–6`!
    2. **KL / volatility early stopping:** stop adding ExMMD rounds once `KL(p_round || p_{round-1}) < 0.005` (or skip deep search when raw policy `max(π) > 0.96` AND `outcome_volatility` head < `0.05`).
    3. **Simultaneous pondering (on live Showdown):** after submitting `a1`, spend the opponent's think time pre-expanding `(a1, top_k_opp_replies)` so the next turn starts pre-solved!

### 3.14 Offline Gen 1 Turn-1 Deep ExMMD Opening Book + Pondering-Time Local 2v2 Tablebase `[P2 | Med Effort]`
- **Inspiring Comment(s):**
  - `@nessiedev` (11/01/2026 1:10–1:11 PM, `general-page-65.txt`):
    > "i thought about opening books in gen 1, i think you can have it for turn 1 but i think even turn 2 you can't/shouldn't fully cover"
    > "like if you play a team pool of like 50-100 teams and there's only like 20-30 leads in the game, there's not that many turn 1s from your perspective"
  - `@Spreek` (11/01/2026 12:10–12:11 PM, `general-page-65.txt`, important caveat on tablebases!):
    > "I tried something similar in singles and it was mid / search already figured out the easy endgames when they got close and the hard endgames it didnt get much better at"
- **What We Interpreted From It:**
  - Gen 1 OU has only ~10–15 serious leads (`Alakazam, Starmie, Jynx, Exeggutor, Gengar, Sing Chansey, Snorlax, Jolteon, Zapdos`). For our fixed ladder team(s), we can precompute **100× deeper Turn-1 Bayesian ExMMD equilibria** offline across every common opponent lead (`<1 ms` lookup online, zero risk of overfitting turn 2+!). Keep local 2v2 tablebases lower priority given `@Spreek`'s honest warning that search already solves easy endgames.

---

## Section 4 — Belief Inference, World Sampling & Search-Time Acceleration/Ensembling

### 4.1 Wire Already-Trained `belin@3` Belief Heads Into Per-Turn Fresh World Redraws (`P_usage × P_belin`) `[P0 | Low Effort]`
- **Inspiring Comment(s):**
  - `@batista` (11/25/2026 4:09 PM & 6:00 PM, `general-page-30.txt` & `general-page-29.txt`):
    > "neon caught that we just already had an aux head that predicted the opponent's brought pokemon pretty well and just were not using it at all outside of training"
    > "\"combined across all 3,493 pairs: ~51.2%, z ≈ +2.46, P > 99%) — and only costs 0.07 s/dec (40 ms extra per turn on GPU)!\""
  - `@wildfire` (12/18/2026 11:51 PM & 12/02/2026 8:02 PM, `general-page-1.txt` & `general-page-18.txt`):
    > "Every turn I redraw new sets for each world based on current evidence, weighted by how common the set is and by my belief head."
    > "you could even have an aux head predicting items and moves and blend that into usage stats to get an even better picture of their set!"
- **What We Interpreted From It:**
  - **FREE ELO SITTING ON THE TABLE RIGHT NOW!** Our `v11` ALREADY trains `belin@3` + `belief` aux heads (`bel = 0.0245` loss!) — and `eval_exit_search.py` currently does **NOT** weight its sampled worlds by `v11`'s neural belief head! Blending `P(world) ∝ P_corpus_usage(world) · P_belin(world | obs)^λ` and redrawing fresh evidence-consistent worlds every turn (avoiding sequential particle degeneracy!) gave `@batista` a statistically significant **`51.2%` WR (`z = +2.46, P > 99%`)** for only `40 ms/turn`!
- **Concrete Design for `eval_exit_search.py`:**
  - At every root turn, extract `v11`'s `belief` head probabilities for unrevealed opponent moves & unrevealed opponent species, multiply against our corpus team frequencies, and sample `n_B` fresh worlds (symmetrically run from opponent's POV to sample `A1..A_{n_A-1}`!).

### 4.2 Bayesian Action-Likelihood World Weighting + Importance Sampling + Never Deduplicate Unweighted `[P0 | Med Effort]`
- **Inspiring Comment(s):**
  - `@open-cover` (11/24/2026 9:41 PM, `general-page-31.txt`):
    > "For each opp team keep track of cumulative log prob where each turn you take the probability that that team would play the move that was observed"
  - `@Spreek` & `@nessiedev` (11/01/2026 1:07–1:08 PM, `general-page-65.txt`):
    > "@Spreek: i think importance sampling certain things makes a lot of sense ... if you are doing the multiple worlds approach"
    > "@nessiedev: I'm somewhat at the whim of a very simple system which could sometimes fail to sample a world where they outspeed us in some critical way, while also double-sampling defensive IVs of some pokemon on 2% hp."
  - `@wildfire` (11/29/2026 7:46 PM, `general-page-21.txt`):
    > "instead of weighting sets in worlds according to how common they are/my bots predictions, it just deduplicated them. So one world got the 32spe 32spa sash timid whimsicott set, the rest got like, occa berry sunny day variants and stuff lmao"
- **What We Interpreted From It:**
  - Three sharp belief rules:
    1. **Bayesian action-likelihood reweighting:** for each candidate opponent team `B`, accumulate `log w_B += log π_model(observed_opp_action_t | obs_opp(B, t))` over the game! If Chansey stayed in and clicked Seismic Toss instead of Ice Beam, worlds with Ice Beam Chansey automatically lose weight—capturing Gen 1 non-action tells mathematically!
    2. **Stratified / importance sampling:** explicitly ensure world draws cover game-deciding Gen 1 binary splits (e.g., *has Explosion* vs *no Explosion*, *has Counter* vs *no Counter*, *6th slot Tauros* vs *Zapdos*) weighted by their true prior `w2_B`, rather than wasting slots on duplicate low-impact variations.
    3. **Never deduplicate worlds without keeping their exact multiplicity/prior weight** (otherwise rare meme sets get equal weight to standard OU staples!).

### 4.3 Simulator-Instrumented Speed/Stat Deduction Hooks + Forward-Replay Consistency Filter `[P0 | Med Effort]`
- **Inspiring Comment(s):**
  - `@sauce` (11/10/2026 11:24 AM, `general-page-46.txt`):
    > "it seems 8/35 of the last searches assumed things about the opponent that were already disproven as impossible"
  - `@nessiedev` (11/07/2026 6:01–6:07 AM, `general-page-51.txt`):
    > "Yeah anywhere your sim reads speed is an opportunity to learn about speed, so you can just inject at those sites"
    > "basically wrap the code that reads/compares speed, and make it read speed and also do something else (emit a \"speed was read! speed was compared!\" log), and then you can fuzz to make sure you attempt to make inferences at those points"
  - `@spktrm` (11/01/2026 1:05 PM, `general-page-65.txt`):
    > "You can sample a world and replay it under the assumption it should produce a similar replay log, you can eliminate many worlds this way if you sample well enough"
  - `@Scotteh` (11/02/2026 6:19 PM, `general-page-61.txt`):
    > "at some point I did add a reverse damage calc thing vaguely inspired from pre's EPOké blurb"
- **What We Interpreted From It:**
  - `@sauce` caught **23% (8/35)** of his bot's searches silently assuming disproven facts! In Gen 1 OU, forward-replaying candidate worlds against observed move reveals, PP counts, status clauses, and exact speed/damage checks (with simulator hooks emitting every speed comparison) guarantees **0% log-inconsistent worlds** entering ExMMD.

### 4.4 Exact-Set Corpus Filtering & Conditional Teambuilder Rollouts for Joint 6-Mon Priors `[P1 | Low Effort]`
- **Inspiring Comment(s):**
  - `@batista` (11/08/2026 8:47 PM, `general-page-47.txt`):
    > "when i ID a mon's set i woudl then filter all the tournament teams that have that exact set, and then feed my belief net that team (or a mix of the teams) and even if i'm wrong on some of the mons, i'll be right more often. which I guess is like just having a really really good memory IRL and recalling all the tournament teams in existence"
  - `@liam` & `@open-cover` (11/08/2026 10:31 AM & 11/06/2026 3:35 AM, `general-page-49.txt` & `general-page-53.txt`):
    > "@liam: i wonder if you could use the teambuilding net to aid set prediction"
    > "@open-cover: The trajectories are really short so instead of a belief net I think you can just rollout the TB net with species forced"
- **What We Interpreted From It:**
  - Gen 1 OU teams have extreme team-level correlation (e.g., `Jynx` lead + `Snorlax` + `Chansey` + `Exeggutor` + `Starmie` + `Tauros` vs. `Zapdos` + `Rhydon` paralysis-spam vs. `Slowbro` + `Cloyster`). Filtering our 18k-team corpus by **all observed `(species, move-combo)` pairs jointly** (with smooth Laplace fallback when 0 exact teams match) produces far more synergy-coherent 6-mon worlds than sampling each unrevealed Pokémon independently!

### 4.5 Regularized Per-Search / Per-Game Adaptive Ensemble Mixture Weights `[P1 | Med Effort]`
- **Inspiring Comment(s):**
  - `@open-cover` (12/11/2026 7:33–7:36 PM, `general-page-9.txt`):
    > "you probably could put per search/per game params on the mixture weights"
    > "hard to imagine its worse if its regularized. so it can be tuned off"
  - `@batista` (12/11/2026 6:49 PM, `general-page-9.txt`):
    > "turns out using totally different architecture gives huge, instant gains. i got like 3% win rate instantly"
  - `@cryolite` (11/01/2026 9:05 AM, `general-page-65.txt`):
    > "ensembling different models at different temperatures and averaging the probabilities"
- **What We Interpreted From It:**
  - When running a cross-architecture ensemble inside search (e.g., `v11` + `v12` + `soup_second_half`), leaf values from diverse architectures directly cancel the Optimizer's Curse (§3.10), and regularizing per-game ensemble weights lets search lean slightly toward whichever architecture has lower Brier error on the current game's realized transitions!

### 4.6 Search Inference Acceleration: Zero-Copy `fork.arrays()`, CUDA Graphs, FP8-E4M3 & Distilled Zig MLP `[P0 | Low–High Effort]` *(`bf16`, `manual_attn`, `val_layer=4` early exit, & `opp_pol_10` single-pass already shipped in `v12`)*
- **Inspiring Comment(s):**
  - `@open-cover` (12/13/2026 4:50 PM, `general-page-7.txt`):
    > "with bf16 and more optimizations my clanker says 8x more search than current magpie (in terms of net inferences) should be possible on OM"
  - `@Stone` (12/18/2026 3:24 PM, `general-page-2.txt`):
    > "Replacing fork.state() + parse_snapshot with fork.arrays() ... drops search_tracker_diff from ~1,006 µs → ~5 µs per leaf"
  - `@Fubwubs` (12/03/2026 4:38 AM, `general-page-18.txt`):
    > "macos 27 added fp8 e4m3 tensor types with metal 4.1, which my engine can make use of for better speed"
  - `@cryolite` (11/19/2026 12:45 PM, `general-page-36.txt`):
    > "20 microseconds for the 200k baby model btw"
- **What We Interpreted From It:**
  - Search strength scales directly with batch throughput: we already run `bf16` + zero-copy `libpkrl.so` arrays on GPU; adding manual `Q @ K^T` + CUDA graphs (Report 1 §1.1), state-hash leaf deduplication (§3.2), `opp_pol_9` single-pass inference, and (for CPU deployment) a distilled quantized Zig MLP (`~20–50 µs/eval`) multiplies our rollout budget by **`4–16×`** at identical turn latency!

---

## Section 5 — Fast Search Gating, Diagnostics & Evaluation Science

### 5.1 Two-Gate Fast Search Validation: Curated Critical-Position Puzzle Suite + Random-Position KL Gate `[P0 | Low Effort]`
- **Inspiring Comment(s):**
  - `@open-cover` (12/18/2026 3:47–3:49 PM & 12/15/2026 1:59 PM, `general-page-2.txt` & `general-page-5.txt`):
    > "Games are too slow/expensive so I'll just come up with critical positions where the ability to parameterize the policy after the root is required to play correctly"
    > "Then parameterize the new features in a way that allows ablation. Then any settings that solve critical positions without significantly changing the output of random/typical positions are probably the safest hail marys"
    > "H2h is not fast enough on 4090 when using big search so I'm using probes and entropy and shit"
  - `@Shieldpoke` (12/02/2026 5:06 PM, `general-page-18.txt`):
    > "I actually made a puzzle suite so i could test search without doing 5 million hour search tests"
- **What We Interpreted From It:**
  - Running 1,000-game search H2H matches for every hyperparameter tweak burns 15–30 minutes of GPU per point! Instead, build a **`<30s` Two-Gate Fast Search Validator**:
    - **Gate 1 (Precision):** ~100 curated Gen 1 OU tactical puzzles (Sing/Sleep bluff traps, Tauros Hyper Beam KO, Counter reads, Explosion trades, Freeze/Wrap locks, low-PP Chansey endgames) where a search variant MUST increase solve rate.
    - **Gate 2 (Non-Regression):** 500 random ladder positions where mean `KL(π_new || π_baseline)` MUST stay below a tight bound so the tweak isn't corrupting normal play. Only variants passing both gates graduate to 1,200-game H2H!

### 5.2 Variance-Reduced Match Harness: Paired Team-Swaps, AIVAT (`15–30%` Cut), Paired ΔBrier & External Benchmarks `[P0 | Low Effort]`
- **Inspiring Comment(s):**
  - `@ele` (12/11/2026 11:42–11:54 AM, `general-page-9.txt`):
    > "It's called AIVAT (Action-Informed Value Assessment Tool) ... I got ~15-20% reduction in variance ... I'd guess you can get way better reduction if your value net has access to the full teams"
  - `@Spreek` (12/11/2026 11:47 AM, `general-page-9.txt`):
    > "about 30% variance reduction"
  - `@Dogs` (12/02/2026 11:27 AM, `general-page-19.txt`):
    > "a majority of bots have a better brier score than Chimera when restricted to games vs Chimera"
  - `@MissingNoZero` (11/18/2026 8:41–9:52 AM, `general-page-37.txt`):
    > "How many games do you play offline to test if change 'works'? Your own net+search or pure policy or FoulPlay?"
- **What We Interpreted From It:**
  - Four ironclad evaluation rules for `eval_exit_search.py`:
    1. **Always play paired team-swapped fixed-seed games** (`>= 1,200` games, reporting pentanomial `{WW, WD, WL/DD, LD, LL}` stats).
    2. **Add AIVAT luck-adjusted scoring strictly at eval time** (subtracting single-turn chance-luck deltas `V(s_after_chance) - E[V(s_after_chance)]` using a frozen external/privileged evaluator) for **`15–30%` free variance reduction** (equivalent to `1.4×` more eval games for free!).
    3. **Compute Paired ΔBrier** on shared games when evaluating value/belief heads (absolute Brier is confounded by opponent strength!).
    4. **Never trust `net + search` vs own `pure net` alone** (shared blind spots hide broken search); always benchmark against diverse external opponents (`base`, `v1`, `oak`, Foul Play at fixed `--max-iterations`).

### 5.3 Multi-Anchor Active Eval Ladder (5-Cat Davidson MAP), Thompson-Sampling Bandits, Elo-Slope Exploitiness & Search-Param League `[P1 | Med Effort]`
- **Inspiring Comment(s):**
  - `@pre` (12/04/2026 3:04 PM, `general-page-16.txt`):
    > "Switched ladders to a 5-category random-effects logistic model (modeling match-level team/seat spread σ_τ and tie weight κ) ... MAP Elo standings & `SE ≤ 30` gate"
  - `@Dogs` (11/30/2026 2:00 PM & 4:29 PM, `general-page-20.txt`):
    > "exploiter -> does better against lower rated opponents than their rating predicts / non-exploiter -> does worse against lower rated opponents than their rating predicts"
    > "The idea is that waker bots should be more exploitable, so overperforming more against them means you might be exploiting their play more"
  - `@HSahovic` & `@wildfire` (11/29/2026 5:41 PM & 12/02/2026 5:06 PM, `general-page-21.txt` & `general-page-18.txt`):
    > "@HSahovic: whats the most underated thing yall are doing on ladder -> bandits ... now it's running mostly thompson sampling"
    > "@wildfire: +1 for ladder bandits, they were very helpful for deciding on a couple of things that gave me ambiguous or incorrect results on self play"
  - `@open-cover` (11/04/2026 7:11 AM, `general-page-58.txt`):
    > "tired of training plateuing so I had it set up a league for different search parameters with 100% GPU utilization"
- **What We Interpreted From It:**
  - Build a local **7-anchor Gen 1 OU eval ladder** (`w10000`, `v1`, `soup_second_half`, `base`, `v11_policy`, `oak_mmd`, `foul_play`), scored with a 5-category Davidson MAP model (`SE <= 30`) + **Elo-slope Exploitiness** (catching search hacks that farm `w10000`/`v1` while losing to `base`/`oak`!), and run a 100%-GPU automated round-robin **Search-Param League** (with Thompson sampling allocating games to top contenders) to sweep `(beta, foe_beta, gamma_rob, c_down, rounds, depth)` cleanly.

### 5.4 Policy-Pathology, Exact-Endgame MSE, Held-Out Team & Tiered SPRT Diagnostic Suite `[P1 | Low Effort]`
- **Inspiring Comment(s):**
  - `@Shieldpoke` (12/16/2026 6:41 PM, `general-page-4.txt`):
    > "-37% to -42% exact endgame MSE (0.0017 vs 0.0027); 2.25x better preview symmetry"
  - `@MissingNoZero` (11/12/2026 7:14 AM, `general-page-44.txt`):
    > "my policy user thunder wave on ground type about the same percentage of time as humans on the ladder"
  - `@batista` (11/13/2026 10:33 AM, `general-page-42.txt`):
    > "I think the switch dancing is just old fashioned \"every option is 100 win rate so whatever\""
  - `@sirpopiel` (11/18/2026 10:08 AM, `general-page-37.txt`):
    > "sequential paired-match tests ... every 50 matches it checks whether the stopping condition is met"
- **What We Interpreted From It:**
  - Complement raw win-rate with 5 cheap diagnostic dashboards on every candidate model/search: (1) **exact 1v1/2v2 endgame value MSE**, (2) **mirror-state symmetry error** (`|V(s_p1) - (1 - V(s_p2))|`), (3) **move-category frequency profile** (switch rate, Thunder Wave into Ground switch-read rate, Hyper Beam/Explosion rate vs top human replays), (4) **`argmax` vs `temp=1` decisiveness gap**, and (5) **held-out SPL/Smogon unseen-team generalization** (eliminating `+5%` known-team overfitting bias) gated with **tiered paired-pentanomial SPRT checked every 50 pairs**.

---

## Section 6 — High-Leverage Singles Search & Opponent-Prior Discoveries (Deep Gist Audit)

### 6.1 "Brain in a Jar" Two-Stage Replay Cloning + Batched Side-1 POV Opponent Priors `[P0 | Med Effort]`
- **Inspiring Source:**
  - `@batista` gist [`pkmnbotguy/7f5ea0f97a6cffdb1e329e1cb10c91c8`](https://gist.github.com/pkmnbotguy/7f5ea0f97a6cffdb1e329e1cb10c91c8) (*Brain in a Jar — Opponent Prior Modeling in Determinized Search*).
  - Critical empirical discovery: Training a side-0 opponent-policy head (`RealOppHead`, like our `opp_pol_10` evaluated purely from side-0 hidden-sheet observations) yielded **only `+0.07%` WR** in search, because side-0 observations are structurally **blind to each sampled world $w$'s unrevealed opponent sets/moves**!
  - The breakthrough fix: For every sampled world $w$ in Bayesian search, **flip the observation to Side-1's POV** (`hidden=True`, revealing world $w$'s true opponent moves/team while hiding our own *unrevealed* moves/bench using our `FLOATS=592` `own_revealed_mon` / `own_revealed_move` flags!), and evaluate `self(side=1)` and/or a **"Brain in a Jar" two-stage human/population clone** (`jar_pop`: Stage 1 broad ladder pretrain → Stage 2 high-Elo / tournament replay fine-tune) in **one batched forward pass** over all worlds, blending:
    $$\pi_{y,w} = 0.33\,\pi_{\text{side0\_opp\_pol}} + 0.335\,\pi_{\text{self}(\text{side}=1, w)} + 0.335\,\pi_{\text{jar\_pop}(\text{side}=1, w)}$$
  - Measured empirical gain in singles search: **`+4.35%` to `+6.39%` WR (`z > 4.0`)**, retaining **`+3.47%` even strictly out-of-distribution** against unseen opponents!
- **Concrete Design for `v12` (`eval_exit_search.py`):**
  - Because `v12` (`FLOATS=592`) already tracks exact public-info symmetry (`own_revealed_mon[6]`, `own_revealed_move[6,4]`), we can construct exact Side-1 observations for every `(A, B)` world pair in `libpkrl` with zero engine rewrite and evaluate `v12(obs_side1)` in a single batched forward pass alongside `v12`'s `opp_pol_10` (and plug in `jar_pop` once Phase 2 of `REPORT_HUMAN_EXPLOITATION.md` is trained).

### 6.2 Singles Bayesian `exMMD` Clairvoyance Bug Fix + Zero-Variance KO-Boundary Binary Splits & Lazy Additive RNG + `KL(y_w* || pi_y,w)` Exploit Audit `[P0 | Low–Med Effort]`
- **Inspiring Source:**
  - `@batista` gist [`pkmnbotguy/f267a01dd05de9a6c4490ee46b2ce021`](https://gist.github.com/pkmnbotguy/f267a01dd05de9a6c4490ee46b2ce021) (*Singles `exMMD` Mechanics & Clairvoyance Pitfalls*).
  - `@wildfire111` gist [`wildfire111/61d5de2075ca7808e47570bd39d610be`](https://gist.github.com/wildfire111/61d5de2075ca7808e47570bd39d610be) (*Coarse-to-Fine Chance Enumeration for Pokémon Search*).
  - Three surgical fixes that eliminate silent bugs and cut variance dramatically in Gen 1 singles search:
    1. **Fix the `exMMD` World-RNG Clairvoyance Bug:** Never couple a single RNG seed $\xi_w$ 1-to-1 with world index $w$ inside per-world `exMMD`! If each world $w$ has only `R = 1` fixed roll, the opponent's per-world strategy $y_w$ sees which action gets the crit/miss in world $w$ and **cheats clairvoyantly** (picking moves that only work on that seed). Decoupling into **`3 worlds × 4 independent rolls` strictly outperforms `12 worlds × 1 roll`** at identical rollout cost!
    2. **Zero-Variance KO-Boundary Binary Splits + Lazy Best-First Additive RNG:** For non-KO damage in Gen 1, use the **deterministic median damage roll** (`zero` roll variance!). Whenever a move's `[min_roll, max_roll]` straddles a KO (or Substitute-break) threshold, split into **exactly 2 exact-probability branches**: `P(KO) = k / 39` vs `1 - k / 39` (for RBY's 39 damage rolls `217..255`). For accuracy/crit/secondary effects (Freeze/Para/Sleep), maintain a **lazy best-first chance queue** (`min_path_prob = 0.05`, `max_leaves = 6`) expanded *only* on contending top-mass `(i, j)` cells while non-contending cells stay at cheap 1-leaf median roll.
    3. **`KL(y_w* || pi_y,w)` Value-Net Exploit Audit:** Log the top turns with highest `KL(y_w* || pi_y,w)` (where the search opponent $y_w^*$ wildly deviates from the prior $\pi_{y,w}$ to exploit a hallucinated `V(s)` spike in our value net), and automatically trigger a 2-ply verification pass on those cells (and harvest them into Active Search Training, `REPORT_MODEL_ARCHITECTURE.md` §4.16).
- **Concrete Design for `eval_exit_search.py`:**
  - Enforce `rolls_per_world >= 4` (never `R=1`) in our `pdeep_exmmd` implementation, add median-roll + exact `k/39` KO-boundary splitting for ply-1 Gen 1 cells with a `min_path=0.05, max_leaves=6` best-first chance queue, and log `max_w KL(y_w* || pi_y,w)` as an automatic 2-ply audit trigger.

---

## Section 7 — Proven Search Dead Ends (Do NOT Waste Compute)

| Dead End | Verified Inspiring Quote | Why It Fails for Us |
| :--- | :--- | :--- |
| **Pure Unconstrained Nash on Noisy Neural Values** | `@open-cover` (11/24/2026 8:14 PM, `p.31`): *"pure nash solving is discontinous wrt entires in the value matrix that you solve ... that leads to all sorts of fuckery esp since its a high variance game and your network value has error"*; `@heyo392` (11/13/2026 6:58 PM, `p.40`): *"nash matrix is pretty sensitive to critic bias, esp. if you are dropping the policy prior"* | Already confirmed empirically by our own `pdeep_nash(d=2) = 49.1%` regression! Always anchor to the policy prior (ExMMD, RD, KL-CFR+, or Equilibrium-in-Support). |
| **Side-0-Only `RealOppHead` in Determinized Worlds** | `@batista` gist `7f5ea0f9`: Side-0 hidden-sheet opponent policy head yielded only **`+0.07%`** vs **`+4.35–6.39%`** for batched Side-1 POV evaluation. | Side-0 heads cannot see the sampled world's unrevealed moves/sets; always flip sampled worlds to Side-1 POV (`hidden=True`) and blend with side-0 `opp_pol_10` (§6.1). |
| **World-Coupled `R=1` RNG in Per-World `exMMD`** | `@batista` gist `f267a01d`: Coupling a single RNG seed with world index $w$ lets $y_w$ peek at the roll; `3 worlds × 4 rolls` strictly beats `12 × 1`. | Gives the simulated opponent clairvoyance over crits/misses; always average `>= 4` independent RNG rolls (or exact chance splits) per world (§6.2). |
| **Plain Simultaneous MMD (Without Extragradient)** | [`oak/docs/search.md`](file:///Users/macuser/mcts_better_eval/oak/docs/search.md) §8: *"Plain MMD at a 'reasonable' step (`0.1–1`) **cycles silently**. It hits the iteration cap and returns an arbitrary point on the orbit."* | Cycles forever at `eta=1`; always use extragradient lookahead or time-averaged RD. |
| **Regret Matching Inside PI MCTS** | `@open-cover` (11/08/2026 8:25–8:26 AM, `p.49`): *"tried FP's UCB impl : `RM still loses to ucb1-2.0, but this is the closest it's been.` ... -112, -280, -700 Elo is the (reversed) progression"* | Lost `-112` to `-700` Elo vs UCB1; keep RM/CFR+ strictly in full-width matrix solvers (§1.8), not inside PI-MCTS selection. |
| **Vanilla Fixed-Opponent Ataraxos Search** | [`oak/docs/search.md`](file:///Users/macuser/mcts_better_eval/oak/docs/search.md) §1: *"Our vanilla ladder bot kept using Sing into a paralyzed Tauros. The search was best-responding to a predicted switch, and the switch never came."* (`@open-cover` `p.63` L1367 confirms same!) | Commits hard to brittle "reads" whenever `π2` is confident and wrong; always tabularize the opponent's root response (Joint ExMMD) + uncertainty penalties (§2). |
| **`1 × N` One-Sided Worlds (Omitting Own Types `A1..A_{n_A-1}`)** | `@open-cover` (11/24/2026 3:06 PM, `p.31`): *"And this is with 1x4 worlds which is not really the right use case for BayesNash since the bot can't bluff. It thinks the opp always knows its sets"* | Makes the search assume an omniscient opponent and destroys all Gen 1 bluffing / hidden-6th-slot equity. Always use two-sided `n_A × n_B` (`3×3`). |
| **Human Opponent Reply Models Against Bots** | `@Shao` (11/02/2026 3:25 PM, `p.63`): *"it also destroyed mikumiku (with human opponent modeling) too"*; `@Hibiki` (11/03/2026 9:39–9:44 AM, `p.61`): *"maybe i need to take off the human reply model for bot arena lmao"*; `@Ostro` (11/02/2026 7:58 PM, `p.61`): *"Nessie afaik attempts to play to Nash equilibrium and it matches up well into bots that try to predict the opponent"* | Unanimously crushed in bot-vs-bot arenas. Use self-play / equilibrium opponent models + safe `ε`-exploitation (§2.4). |
| **Sample-Based Bandit RD (Discarding the Empirical `Q` Table)** | [`oak/docs/search.md`](file:///Users/macuser/mcts_better_eval/oak/docs/search.md) §4.3: *"Always keep the empirical `Q` table. Sample-based bandit RD discards previous rounds' samples, eats importance-weighting variance (`1 / s`), and stalls as budget grows"* | Stalls at high `NashConv` (`0.35–0.59`); always store raw `(total, count)` cells and solve on the empirical matrix. |
| **Low-`gamma` (`<= 0.995`) Models Under Search** | `@MissingNoZero` (12/09/2026 1:27–1:33 PM, `p.12`): *"New policy is gamma 0.995 and the same search does not work with that ... On random search on top of reduced gamma policy actually made it worse ... p2s3 > p3 > p3s3"* | Corrupts search leaf valuations; always train search-bound nets at `gamma = 0.9998` or `1.0`. |
| **Unweighted World Deduplication** | `@wildfire` (11/29/2026 7:46 PM, `p.21`): *"instead of weighting sets in worlds according to how common they are/my bots predictions, it just deduplicated them. So one world got the 32spe 32spa sash timid whimsicott set, the rest got like, occa berry sunny day variants"* | Overweights rare meme sets equally to standard OU sets; keep duplicates or weight explicitly by `w2_B`. |
