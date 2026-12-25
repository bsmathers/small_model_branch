"""GPU-batched, strictly leak-free test-time search variants for stateless OakRby5Model / LoxiasModel on libpkrl.

Implements 6 distinct search variants grounded in `oak/docs/search.md`, `@Spreek`'s opponent-uncertainty penalties,
and `SEARCH_VARIANTS_TODO.md`:

  1. `vanilla_ataraxos`  : Ataraxos paper rollout search (closed-form KL-regularized best response to net prior pi2).
  2. `oak_exmmd`         : `oak` multi-round adaptive cell-table Joint Bayesian Extragradient MMD (`eta=1.0`,
                           `alpha=0.002`, `beta=0.02`, `shrink=1`, `rounds=4`, `depth=4`, `clip_k=1.0`).
  3. `oak_rd_matrix`     : `oak` empirical-matrix Bayesian Replicator Dynamics (`T=250`, `lr=1.0`, initialized at
                           `log(pi)`, returning iterate-averaged policy `bar_p1`).
  4. `spreek_robust_mmd` : `@Spreek` opponent-model uncertainty penalties on Joint ExMMD: asymmetric foe regularization
                           (`foe_beta < beta`, higher `foe_alpha`), flattened trembling-hand foe prior, KL-ball
                           entropic-risk soft-min (`gamma`), downside-semideviation penalty (`c_down`), and softened
                           interior opponent rollouts (`opp_rollout_temp > 1`).
  5. `support_cfr1p`     : Full-width 1-ply simultaneous evaluation across W worlds x R CRN dice rolls,
                           Equilibrium-in-Support (`pi1 >= thresh` + Gen 1 tactical forced-cell seeding) vs
                           exhaustive opponent replies, dual-POV leaf value averaging (`0.5*(V_p1 - V_p2)`),
                           KL-regularized CFR+ average strategy, + exact 1v1 Zig Nash root solver.
  6. `safe_exploit_exmmd`: Multi-round Joint ExMMD with 3-component behavioral opponent mixture (equilibrium + flat +
                           greedy on the same Q table, zero extra rollouts), exact 1v1 Zig Nash root solver, and
                           Safe epsilon-Exploitation around the Nash polytope (`min_{B,j} (p1^T Q_B)_j >= v_nash - eps`).

Zero-leak contract:
  - Every world is determinized strictly from the searching player's view (`det_for = me`) with nonzero seeds.
  - Every chance transition uses fresh nonzero dice seeds (never live game RNG; decoupled from world index).
  - Opponent policies come exclusively from the determinized copies' opponent-POV observations.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import time
import warnings

import numpy as np
import torch
import torch.nn.functional as F

from oak_rby5_model import NEG_LOGIT, magnet_safe_logp


# --------------------------------------------------------------------------- #
# Configuration & Variant Registry
# --------------------------------------------------------------------------- #

@dataclass
class OakSearchConfig:
    variant: str = "oak_exmmd"
    # World & rollout budget
    worlds: int = 4                  # determinized foe worlds B = 0..W-1
    budget: int = 256                # total rollouts per root across all rounds (ignored by full-width 1-ply)
    rounds: int = 4                  # adaptive allocation rounds
    depth: int = 4                   # rollout turns before value_only leaf eval
    floor: float = 0.25              # uniform exploration floor per round in adaptive cell sampling
    shrink: float = 1.0              # empirical cell shrinkage pseudo-counts toward mean(row, col)
    # Regularization / magnet (exact oak defaults)
    alpha: float = 0.002             # training magnet weight (attack_switch)
    beta: float = 0.02               # net prior weight for us
    foe_alpha: float = -1.0          # foe magnet weight (< 0 -> alpha)
    foe_beta: float = -1.0           # foe prior weight (< 0 -> beta)
    magnet_kind: str = "attack_switch"
    # Extragradient MMD params
    eta: float = 1.0
    mmd_iters: int = 1000
    mmd_tol: float = 1e-4
    # Replicator Dynamics params (`oak_rd_matrix`)
    rd_iters: int = 250
    rd_lr: float = 1.0
    # Spreek opponent-model uncertainty penalties (`spreek_robust_mmd`)
    opp_prior_temp: float = 1.0      # >1 flattens foe prior pi2
    opp_uniform_mix: float = 0.0     # trembling-hand uniform mix into foe prior
    risk_gamma: float = 0.0          # KL-ball entropic-risk soft-min over foe replies (>0)
    downside_c: float = 0.0          # downside-semideviation penalty across foe replies (>0)
    opp_rollout_temp: float = 1.0    # >1 softens foe moves inside rollouts
    # Support / 1-ply full-width / CFR+ params (`support_cfr1p` & Round-2 Sequential Halving / 3x3 ExMMD)
    support_thresh: float = 0.0      # prune our root actions with pi1 < thresh (min 2 kept)
    support_max_k: int = 5           # max own actions when support_thresh > 0
    foe_support_thresh: float = 0.0  # prune foe root replies with pi2 < thresh (for compact 3x3 ExMMD)
    foe_support_max_k: int = 9       # max foe actions per world when foe_support_thresh > 0
    tactical_seed: bool = False      # force-include legal Explosion/Counter/Rest/Sleep moves in support
    crn_rolls: int = 2               # dice rolls per (world, i, j) cell in full-width 1-ply
    dual_pov_leaf: bool = False      # average 0.5 * (V_me - V_opp) at leaves
    cfr_iters: int = 400
    cfr_kl_lam: float = 0.015
    # Round-2 1D Ataraxos upgrades (Sequential Halving + CRN + @Spreek 3-regime + q_head shrinkage)
    sh_stages: int = 1               # 2 -> 2-stage Sequential Halving (top-K -> top-2) with CRN
    sh_keep_k2: int = 2              # surviving actions in Stage 2 of Sequential Halving
    spreek_regimes: bool = False     # 3-regime opponent mixture (50% T=1.0, 25% T=0.35, 25% T=1.5+5% unif)
    spreek_regime_c: float = 0.0     # cross-regime downside semideviation penalty weight (NOT cross-dice!)
    q_shrink_kappa: float = 0.0      # empirical-Bayes shrinkage pseudo-count toward net's scalar q_head
    # Round-3 upgrades: Simultaneous Info-Set PUCT + Anti-Determinization, Selective Deepening, Bayes World Weights
    own_prior_temp: float = 1.0      # >1 softens own root prior magnet so search can override sharp priors
    puct_c: float = 1.25             # PUCT exploration constant for searcher
    puct_opp_c: float = 1.25         # PUCT exploration constant for opponent
    puct_wave: int = 16              # leaf-parallel simulations per game per GPU wave in Simultaneous PUCT
    puct_antidet_prior_mix: float = 0.0  # prob opponent draws directly from softened prior instead of DUCT
    puct_root_mode: str = "spreek"   # 'spreek' (risk-penalized root Q/visits) or 'exmmd' (ExMMD over root table)
    selective_top_k: int = 0         # >0 -> 2-stage Iterative Nash-Weighted Selective Deepening on top-K cells
    bayes_world_weight: bool = False # reweight belief worlds by opponent action log-likelihood + consistency filter
    # Round-4 strategic middlegame upgrades (all <= 60 ms/dec on top of ataraxos_sh_crn_t0)
    quiesce_max: int = 0             # extend volatile leaves (faint/forced-sw/>35% hit) up to +N turns
    loop_tax: float = 0.0            # >0 penalizes strictly dominated same-matchup HP regression loops
    margin_stop_z: float = 0.0       # >0 early-stops Stage 2 when Stage-1 #1 beats #2 by > z * SE_paired
    stage2_budget: int = 0           # explicit Stage-2 rollout budget for close turns (0 -> budget - b1)
    stage2_depth: int = 0            # explicit Stage-2 depth (0 -> depth)
    adapt_wd: bool = False           # shift W=16,D=4 early -> W=6,D=6 late as opp mons reveal
    interior_opp_div: bool = False   # diversify opponent interior rollout temps (0.45 / 1.0 / 1.40) across CRN trials
    info_hide_lam: float = 0.0       # >0 adds -lam * (-log P_opp(reveal)) surprisal tax via belief.h_own
    do_probe: bool = False           # 1-ply Dual-POV Double-Oracle probe on pruned legal moves before Stage 2
    leaf_ensemble: bool = False      # average leaf V with optional secondary cross-architecture leaf_runner
    # Round-5 upgrades on top of the 3 Round-4 winners (all <= 50 ms/dec on RTX 3090)
    bayes_v2: bool = False           # ESS resampling + posterior-proportional rollout allocation + weighted 1v1
    info_hide_phase: bool = False    # scale info_hide_lam by own_unrevealed/5 and fade to 0 when own_alive <= 2
    do_probe_v2: bool = False        # unbiased pi2 sampling across posterior worlds + clean Stage-2 reset
    quiesce_v2: bool = False         # add fresh status infliction & critical <20% HP triggers to quiescence
    td_leaf_lam: float = 0.0         # >0 (e.g. 0.50) free TD(lam) interior trajectory value backup
    epistemic_lcb_c: float = 0.0     # >0 (e.g. 0.15) pessimistic Dual-POV LCB: 0.5*(V_me-V_opp) - c*|V_me+V_opp|
    # Safe epsilon-exploitation + behavioral foe mixture (`safe_exploit_exmmd`)
    behavioral_mix: bool = False     # 50% net + 25% flat(T=1.8) + 25% greedy(T=0.4) foe types on same Q
    safe_exploit_eps: float = 0.0    # >0 maximizes E[p1^T Q p2_hat] s.t. min_{B,j} (p1^T Q_B)_j >= v_nash - eps
    # Exact 1v1 Zig Nash root solver
    solve_1v1_budget: int = 0        # >0 solves 1v1 roots exactly via env.solve_1v1_nodes
    # Root action selection
    clip_k: float = 1.0              # prune p < clip_k / n_legal before T=1 sampling (0 -> raw, <0 -> argmax)
    sample_temp: float = 1.0         # <=0 -> argmax; 1.0 -> sample after clip_k
    # Inference batching
    eval_batch: int = 4096
    max_rollouts: int = 65536        # max concurrent rollouts per search wave (caps RAM cleanly at 100x-200x budgets!)
    whole_teams: bool = True         # env.set_team_det(True) for coherent Gen 1 OU determinizations
    # Causal belief-model determinization & symmetric A x B Bayesian types (oak 3x3)
    use_belief: bool = False         # use BatchedBeliefTracker + pkrl_tree_root_belief instead of pool rejection
    own_types: int = 1               # A: 1 = only real team A0; 3 = [A0 (real), A1, A2] opponent-POV own types
    # Round-6 (nano_v11) GPU-parallel branching tree / Gumbel-SH / Batched PUCT params
    d2_k: int = 4                    # top-k x k Depth-2 continuations per alive Depth-1 node
    d2_beta: float = 0.03            # prior regularization weight for exact backward Depth-2 Nash backup
    d2_net_blend: float = 0.15       # anchor blend with Depth-1 net value V_net(s1) for pruned tail actions
    d1_keep_k2: int = 4              # top-k2 opponent replies kept per (g, w, i) in D1-subtree parallel rollouts
    gumbel_rounds: int = 3           # Sequential Halving rounds for Gumbel-SH + online opponent BR
    gumbel_foe_eta: float = 4.0      # online opponent best-response tilt strength between Gumbel-SH rounds
    puct_use_bayes_w: bool = False   # sample belief worlds proportionally to Bayesian posterior in Batched PUCT


def make_variant_config(
    name: str,
    *,
    worlds: int = 0,
    budget: int = 0,
    depth: int = 0,
) -> OakSearchConfig:
    """Return a clean preset `OakSearchConfig` for any Round-1 or Round-2 search variant.

    Passing `worlds=0` / `budget=0` / `depth=0` uses each variant's tuned preset defaults.
    """
    def _w(default: int) -> int:
        return int(worlds) if worlds and worlds > 0 else default

    def _b(default: int) -> int:
        return int(budget) if budget and budget > 0 else default

    def _d(default: int) -> int:
        return int(depth) if depth and depth > 0 else default

    # --- Round 1 presets ---
    if name == "vanilla_ataraxos":
        return OakSearchConfig(
            variant="vanilla_ataraxos",
            worlds=_w(4), budget=_b(256), rounds=1, depth=_d(4),
            alpha=0.002, beta=0.02, clip_k=1.0, sample_temp=1.0,
        )
    if name == "oak_exmmd":
        return OakSearchConfig(
            variant="oak_exmmd",
            worlds=_w(4), budget=_b(256), rounds=4, depth=_d(4), floor=0.25, shrink=1.0,
            alpha=0.002, beta=0.02, foe_alpha=0.002, foe_beta=0.02,
            eta=1.0, mmd_iters=1000, mmd_tol=1e-4,
            clip_k=1.0, sample_temp=1.0,
        )
    if name == "oak_rd_matrix":
        return OakSearchConfig(
            variant="oak_rd_matrix",
            worlds=_w(4), budget=_b(256), rounds=4, depth=_d(4), floor=0.25, shrink=1.0,
            alpha=0.002, beta=0.02, rd_iters=250, rd_lr=1.0,
            clip_k=1.0, sample_temp=1.0,
        )
    if name == "spreek_robust_mmd":
        return OakSearchConfig(
            variant="spreek_robust_mmd",
            worlds=_w(4), budget=_b(256), rounds=4, depth=_d(4), floor=0.25, shrink=1.0,
            alpha=0.002, beta=0.025, foe_alpha=0.012, foe_beta=0.008,
            opp_prior_temp=1.5, opp_uniform_mix=0.08,
            risk_gamma=1.5, downside_c=0.25, opp_rollout_temp=1.25,
            eta=0.5, mmd_iters=600, mmd_tol=1e-4,
            clip_k=1.0, sample_temp=1.0,
        )
    if name == "support_cfr1p":
        return OakSearchConfig(
            variant="support_cfr1p",
            worlds=_w(4), budget=_b(256), rounds=1, depth=1,
            support_thresh=0.02, support_max_k=5, tactical_seed=True,
            crn_rolls=2, dual_pov_leaf=True,
            cfr_iters=400, cfr_kl_lam=0.015,
            solve_1v1_budget=4000,
            clip_k=1.0, sample_temp=1.0,
        )
    if name == "safe_exploit_exmmd":
        return OakSearchConfig(
            variant="safe_exploit_exmmd",
            worlds=_w(4), budget=_b(256), rounds=4, depth=_d(4), floor=0.25, shrink=1.0,
            alpha=0.002, beta=0.02, foe_alpha=0.004, foe_beta=0.015,
            behavioral_mix=True, safe_exploit_eps=0.025,
            solve_1v1_budget=4000,
            eta=1.0, mmd_iters=1000, mmd_tol=1e-4,
            clip_k=1.0, sample_temp=1.0,
        )

    # --- Round 2 presets (building directly on vanilla_ataraxos's 57.2% win) ---
    if name == "ataraxos_sh_crn":
        return OakSearchConfig(
            variant="ataraxos_sh_crn",
            worlds=_w(16), budget=_b(256), rounds=2, depth=_d(4),
            support_thresh=0.015, support_max_k=5, tactical_seed=True,
            sh_stages=2, sh_keep_k2=2,
            alpha=0.002, beta=0.02, solve_1v1_budget=4000,
            clip_k=1.0, sample_temp=1.0,
        )
    if name == "ataraxos_spreek":
        return OakSearchConfig(
            variant="ataraxos_spreek",
            worlds=_w(16), budget=_b(256), rounds=2, depth=_d(4),
            support_thresh=0.015, support_max_k=5, tactical_seed=True,
            sh_stages=2, sh_keep_k2=2,
            spreek_regimes=True, spreek_regime_c=0.20,
            alpha=0.002, beta=0.02, solve_1v1_budget=4000,
            clip_k=1.0, sample_temp=1.0,
        )
    if name == "ataraxos_d6_sh":
        return OakSearchConfig(
            variant="ataraxos_d6_sh",
            worlds=_w(16), budget=_b(256), rounds=2, depth=_d(6),
            support_thresh=0.015, support_max_k=5, tactical_seed=True,
            sh_stages=2, sh_keep_k2=2,
            alpha=0.002, beta=0.02, solve_1v1_budget=4000,
            clip_k=1.0, sample_temp=1.0,
        )
    if name == "ataraxos_d8_sh":
        return OakSearchConfig(
            variant="ataraxos_d8_sh",
            worlds=_w(16), budget=_b(192), rounds=2, depth=_d(8),
            support_thresh=0.015, support_max_k=5, tactical_seed=True,
            sh_stages=2, sh_keep_k2=2,
            alpha=0.002, beta=0.02, solve_1v1_budget=4000,
            clip_k=1.0, sample_temp=1.0,
        )
    if name == "ataraxos_greedy_1v1":
        return OakSearchConfig(
            variant="ataraxos_greedy_1v1",
            worlds=_w(16), budget=_b(256), rounds=2, depth=_d(4),
            support_thresh=0.015, support_max_k=5, tactical_seed=True,
            sh_stages=2, sh_keep_k2=2,
            alpha=0.002, beta=0.035, solve_1v1_budget=4000,
            clip_k=-1.0, sample_temp=0.0,
        )
    if name == "ataraxos_q_dual":
        return OakSearchConfig(
            variant="ataraxos_q_dual",
            worlds=_w(16), budget=_b(256), rounds=2, depth=_d(4),
            support_thresh=0.015, support_max_k=5, tactical_seed=True,
            sh_stages=2, sh_keep_k2=2,
            dual_pov_leaf=True, q_shrink_kappa=6.0,
            alpha=0.002, beta=0.02, solve_1v1_budget=4000,
            clip_k=1.0, sample_temp=1.0,
        )
    if name == "support_exmmd_3x3":
        return OakSearchConfig(
            variant="support_exmmd_3x3",
            worlds=_w(4), budget=_b(256), rounds=2, depth=_d(4), floor=0.20, shrink=0.5,
            support_thresh=0.03, support_max_k=3, tactical_seed=True,
            foe_support_thresh=0.03, foe_support_max_k=3,
            alpha=0.002, beta=0.035, foe_alpha=0.002, foe_beta=0.035,
            solve_1v1_budget=4000,
            eta=1.0, mmd_iters=1000, mmd_tol=1e-4,
            clip_k=1.0, sample_temp=1.0,
        )

    # --- Causal Belief-Model + True 3x3 A x B Bayesian presets ---
    if name == "vanilla_ataraxos_belief":
        return OakSearchConfig(
            variant="vanilla_ataraxos_belief",
            worlds=_w(4), budget=_b(256), rounds=1, depth=_d(4),
            alpha=0.002, beta=0.02, clip_k=1.0, sample_temp=1.0,
            use_belief=True, own_types=1,
        )
    if name == "ataraxos_sh_crn_belief":
        return OakSearchConfig(
            variant="ataraxos_sh_crn_belief",
            worlds=_w(16), budget=_b(256), rounds=2, depth=_d(4),
            support_thresh=0.015, support_max_k=5, tactical_seed=True,
            sh_stages=2, sh_keep_k2=2,
            alpha=0.002, beta=0.02, solve_1v1_budget=4000,
            clip_k=1.0, sample_temp=1.0,
            use_belief=True, own_types=1,
        )
    if name == "ataraxos_spreek_belief":
        return OakSearchConfig(
            variant="ataraxos_spreek_belief",
            worlds=_w(16), budget=_b(256), rounds=2, depth=_d(4),
            support_thresh=0.015, support_max_k=5, tactical_seed=True,
            sh_stages=2, sh_keep_k2=2,
            spreek_regimes=True, spreek_regime_c=0.20,
            alpha=0.002, beta=0.02, solve_1v1_budget=4000,
            clip_k=1.0, sample_temp=1.0,
            use_belief=True, own_types=1,
        )
    if name == "ataraxos_d6_sh_belief":
        return OakSearchConfig(
            variant="ataraxos_d6_sh_belief",
            worlds=_w(16), budget=_b(256), rounds=2, depth=_d(6),
            support_thresh=0.015, support_max_k=5, tactical_seed=True,
            sh_stages=2, sh_keep_k2=2,
            alpha=0.002, beta=0.02, solve_1v1_budget=4000,
            clip_k=1.0, sample_temp=1.0,
            use_belief=True, own_types=1,
        )
    if name == "ataraxos_q_dual_belief":
        return OakSearchConfig(
            variant="ataraxos_q_dual_belief",
            worlds=_w(16), budget=_b(256), rounds=2, depth=_d(4),
            support_thresh=0.015, support_max_k=5, tactical_seed=True,
            sh_stages=2, sh_keep_k2=2,
            dual_pov_leaf=True, q_shrink_kappa=6.0,
            alpha=0.002, beta=0.02, solve_1v1_budget=4000,
            clip_k=1.0, sample_temp=1.0,
            use_belief=True, own_types=1,
        )
    if name == "oak_exmmd_3x3_b256":
        return OakSearchConfig(
            variant="oak_exmmd_3x3_b256",
            worlds=_w(3), budget=_b(256), rounds=4, depth=_d(4), floor=0.25, shrink=1.0,
            alpha=0.002, beta=0.02, foe_alpha=0.002, foe_beta=0.02,
            solve_1v1_budget=4000,
            eta=1.0, mmd_iters=1000, mmd_tol=1e-4,
            clip_k=1.0, sample_temp=1.0,
            use_belief=True, own_types=3,
        )
    if name == "oak_exmmd_3x3":
        return OakSearchConfig(
            variant="oak_exmmd_3x3",
            worlds=_w(3), budget=_b(1024), rounds=4, depth=_d(4), floor=0.25, shrink=1.0,
            alpha=0.002, beta=0.02, foe_alpha=0.002, foe_beta=0.02,
            solve_1v1_budget=4000,
            eta=1.0, mmd_iters=1000, mmd_tol=1e-4,
            clip_k=1.0, sample_temp=1.0,
            use_belief=True, own_types=3,
        )

    # --- Round 3 presets (PUCT + Anti-Determinization, Selective Deepening, High-Budget/Greedy CRN, Bayes Weights) ---
    if name == "ataraxos_sh_crn_t0":
        return OakSearchConfig(
            variant="ataraxos_sh_crn_t0",
            worlds=_w(16), budget=_b(256), rounds=2, depth=_d(4),
            support_thresh=0.015, support_max_k=5, tactical_seed=True,
            sh_stages=2, sh_keep_k2=2,
            alpha=0.002, beta=0.03, solve_1v1_budget=4000,
            clip_k=-1.0, sample_temp=0.0,
            use_belief=True, own_types=1,
        )
    if name == "ataraxos_sh_crn_b1024":
        return OakSearchConfig(
            variant="ataraxos_sh_crn_b1024",
            worlds=_w(16), budget=_b(1024), rounds=2, depth=_d(4),
            support_thresh=0.015, support_max_k=5, tactical_seed=True,
            sh_stages=2, sh_keep_k2=2,
            alpha=0.002, beta=0.02, solve_1v1_budget=4000,
            clip_k=1.0, sample_temp=1.0,
            use_belief=True, own_types=1,
        )
    if name == "puct_antidet":
        return OakSearchConfig(
            variant="puct_antidet",
            worlds=_w(16), budget=_b(512), rounds=32, depth=_d(6),
            support_thresh=0.01, support_max_k=6, tactical_seed=True,
            puct_c=1.25, puct_opp_c=1.25, puct_wave=16,
            puct_antidet_prior_mix=0.25, puct_root_mode="spreek",
            opp_prior_temp=1.4, opp_uniform_mix=0.05,
            risk_gamma=1.5, downside_c=0.20,
            alpha=0.002, beta=0.02, solve_1v1_budget=4000,
            clip_k=1.0, sample_temp=1.0,
            use_belief=True, own_types=1,
        )
    if name == "puct_nash_pool":
        return OakSearchConfig(
            variant="puct_nash_pool",
            worlds=_w(16), budget=_b(512), rounds=32, depth=_d(6),
            support_thresh=0.01, support_max_k=6, tactical_seed=True,
            puct_c=1.25, puct_opp_c=1.25, puct_wave=16,
            puct_antidet_prior_mix=0.15, puct_root_mode="exmmd",
            opp_prior_temp=1.2, opp_uniform_mix=0.03,
            shrink=1.0, alpha=0.002, beta=0.02, foe_alpha=0.004, foe_beta=0.015,
            solve_1v1_budget=4000, eta=1.0, mmd_iters=1000, mmd_tol=1e-4,
            clip_k=1.0, sample_temp=1.0,
            use_belief=True, own_types=1,
        )
    if name == "nash_selective_deepen":
        return OakSearchConfig(
            variant="nash_selective_deepen",
            worlds=_w(8), budget=_b(256), rounds=2, depth=_d(4),
            support_thresh=0.02, support_max_k=4, tactical_seed=True,
            crn_rolls=2, dual_pov_leaf=True, selective_top_k=6, shrink=0.5,
            alpha=0.002, beta=0.025, foe_alpha=0.002, foe_beta=0.025,
            solve_1v1_budget=4000, eta=1.0, mmd_iters=1000, mmd_tol=1e-4,
            clip_k=1.0, sample_temp=1.0,
            use_belief=True, own_types=1,
        )
    if name == "support_exmmd_asym":
        return OakSearchConfig(
            variant="support_exmmd_asym",
            worlds=_w(8), budget=_b(512), rounds=4, depth=_d(4), floor=0.20, shrink=0.5,
            support_thresh=0.02, support_max_k=4, tactical_seed=True,
            foe_support_thresh=0.0, foe_support_max_k=9,
            alpha=0.002, beta=0.025, foe_alpha=0.002, foe_beta=0.025,
            solve_1v1_budget=4000, eta=1.0, mmd_iters=1000, mmd_tol=1e-4,
            clip_k=1.0, sample_temp=1.0,
            use_belief=True, own_types=1,
        )
    if name == "ataraxos_bayes_lcb":
        return OakSearchConfig(
            variant="ataraxos_bayes_lcb",
            worlds=_w(16), budget=_b(256), rounds=2, depth=_d(4),
            support_thresh=0.015, support_max_k=5, tactical_seed=True,
            sh_stages=2, sh_keep_k2=2,
            own_prior_temp=1.3, bayes_world_weight=True,
            alpha=0.002, beta=0.02, solve_1v1_budget=4000,
            clip_k=1.0, sample_temp=1.0,
            use_belief=True, own_types=1,
        )

    # --- Round 4 presets (Strategic Middlegame Upgrades on ataraxos_sh_crn_t0, ALL <= 60 ms/dec on RTX 3090) ---
    if name == "r4_quiesce_t0":
        return OakSearchConfig(
            variant="r4_quiesce_t0",
            worlds=_w(16), budget=_b(256), rounds=2, depth=_d(4),
            support_thresh=0.015, support_max_k=5, tactical_seed=True,
            sh_stages=2, sh_keep_k2=2,
            quiesce_max=2,
            alpha=0.002, beta=0.03, solve_1v1_budget=4000,
            clip_k=-1.0, sample_temp=0.0,
            use_belief=True, own_types=1,
        )
    if name == "r4_loop_tax_t0":
        return OakSearchConfig(
            variant="r4_loop_tax_t0",
            worlds=_w(16), budget=_b(256), rounds=2, depth=_d(4),
            support_thresh=0.015, support_max_k=5, tactical_seed=True,
            sh_stages=2, sh_keep_k2=2,
            loop_tax=0.25,
            alpha=0.002, beta=0.03, solve_1v1_budget=4000,
            clip_k=-1.0, sample_temp=0.0,
            use_belief=True, own_types=1,
        )
    if name == "r4_margin_b512_t0":
        return OakSearchConfig(
            variant="r4_margin_b512_t0",
            worlds=_w(16), budget=_b(256), rounds=2, depth=_d(4),
            support_thresh=0.015, support_max_k=5, tactical_seed=True,
            sh_stages=2, sh_keep_k2=2,
            margin_stop_z=2.5, stage2_budget=384, stage2_depth=5,
            alpha=0.002, beta=0.03, solve_1v1_budget=4000,
            clip_k=-1.0, sample_temp=0.0,
            use_belief=True, own_types=1,
        )
    if name == "r4_adapt_wd_t0":
        return OakSearchConfig(
            variant="r4_adapt_wd_t0",
            worlds=_w(16), budget=_b(256), rounds=2, depth=_d(4),
            support_thresh=0.015, support_max_k=5, tactical_seed=True,
            sh_stages=2, sh_keep_k2=2,
            adapt_wd=True, interior_opp_div=True,
            alpha=0.002, beta=0.03, solve_1v1_budget=4000,
            clip_k=-1.0, sample_temp=0.0,
            use_belief=True, own_types=1,
        )
    if name == "r4_info_hide_t0":
        return OakSearchConfig(
            variant="r4_info_hide_t0",
            worlds=_w(16), budget=_b(256), rounds=2, depth=_d(4),
            support_thresh=0.015, support_max_k=5, tactical_seed=True,
            sh_stages=2, sh_keep_k2=2,
            info_hide_lam=0.012, do_probe=True,
            alpha=0.002, beta=0.03, solve_1v1_budget=4000,
            clip_k=-1.0, sample_temp=0.0,
            use_belief=True, own_types=1,
        )
    if name == "r4_leaf_ens_t0":
        return OakSearchConfig(
            variant="r4_leaf_ens_t0",
            worlds=_w(16), budget=_b(256), rounds=2, depth=_d(4),
            support_thresh=0.015, support_max_k=5, tactical_seed=True,
            sh_stages=2, sh_keep_k2=2,
            leaf_ensemble=True,
            alpha=0.002, beta=0.03, solve_1v1_budget=4000,
            clip_k=-1.0, sample_temp=0.0,
            use_belief=True, own_types=1,
        )
    if name == "r4_combo_t0":
        return OakSearchConfig(
            variant="r4_combo_t0",
            worlds=_w(16), budget=_b(256), rounds=2, depth=_d(4),
            support_thresh=0.015, support_max_k=5, tactical_seed=True,
            sh_stages=2, sh_keep_k2=2,
            quiesce_max=2, loop_tax=0.20,
            margin_stop_z=2.5, stage2_budget=320, stage2_depth=4,
            interior_opp_div=True, info_hide_lam=0.010,
            leaf_ensemble=True,
            alpha=0.002, beta=0.03, solve_1v1_budget=4000,
            clip_k=-1.0, sample_temp=0.0,
            use_belief=True, own_types=1,
        )

    # --- Round 5 presets (Upgraded & Stacked Winners from Round 4, ALL 40-50 ms/dec on RTX 3090) ---
    if name == "r5_bayes_fixed_t1":
        return OakSearchConfig(
            variant="r5_bayes_fixed_t1",
            worlds=_w(16), budget=_b(256), rounds=2, depth=_d(4),
            support_thresh=0.015, support_max_k=5, tactical_seed=True,
            sh_stages=2, sh_keep_k2=2,
            own_prior_temp=1.3, bayes_world_weight=True, bayes_v2=True,
            alpha=0.002, beta=0.02, solve_1v1_budget=4000,
            clip_k=1.0, sample_temp=1.0,
            use_belief=True, own_types=1,
        )
    if name == "r5_bayes_fixed_t0":
        return OakSearchConfig(
            variant="r5_bayes_fixed_t0",
            worlds=_w(16), budget=_b(256), rounds=2, depth=_d(4),
            support_thresh=0.015, support_max_k=5, tactical_seed=True,
            sh_stages=2, sh_keep_k2=2,
            own_prior_temp=1.3, bayes_world_weight=True, bayes_v2=True,
            alpha=0.002, beta=0.02, solve_1v1_budget=4000,
            clip_k=-1.0, sample_temp=0.0,
            use_belief=True, own_types=1,
        )
    if name == "r5_bayes_softprior":
        return OakSearchConfig(
            variant="r5_bayes_softprior",
            worlds=_w(16), budget=_b(256), rounds=2, depth=_d(4),
            support_thresh=0.015, support_max_k=5, tactical_seed=True,
            sh_stages=2, sh_keep_k2=2,
            own_prior_temp=1.6, bayes_world_weight=True, bayes_v2=True,
            alpha=0.002, beta=0.015, solve_1v1_budget=4000,
            clip_k=-1.0, sample_temp=0.0,
            use_belief=True, own_types=1,
        )
    if name == "r5_super_stack":
        return OakSearchConfig(
            variant="r5_super_stack",
            worlds=_w(16), budget=_b(256), rounds=2, depth=_d(4),
            support_thresh=0.015, support_max_k=5, tactical_seed=True,
            sh_stages=2, sh_keep_k2=2,
            own_prior_temp=1.4, bayes_world_weight=True, bayes_v2=True,
            info_hide_lam=0.012, info_hide_phase=True,
            do_probe=True, do_probe_v2=True,
            quiesce_max=2, quiesce_v2=True,
            alpha=0.002, beta=0.02, solve_1v1_budget=4000,
            clip_k=-1.0, sample_temp=0.0,
            use_belief=True, own_types=1,
        )
    if name == "r5_super_tdlam":
        return OakSearchConfig(
            variant="r5_super_tdlam",
            worlds=_w(16), budget=_b(256), rounds=2, depth=_d(4),
            support_thresh=0.015, support_max_k=5, tactical_seed=True,
            sh_stages=2, sh_keep_k2=2,
            own_prior_temp=1.4, bayes_world_weight=True, bayes_v2=True,
            info_hide_lam=0.012, info_hide_phase=True,
            do_probe=True, do_probe_v2=True,
            quiesce_max=2, quiesce_v2=True,
            td_leaf_lam=0.50,
            alpha=0.002, beta=0.02, solve_1v1_budget=4000,
            clip_k=-1.0, sample_temp=0.0,
            use_belief=True, own_types=1,
        )
    if name == "r5_super_epistemic":
        return OakSearchConfig(
            variant="r5_super_epistemic",
            worlds=_w(16), budget=_b(256), rounds=2, depth=_d(4),
            support_thresh=0.015, support_max_k=5, tactical_seed=True,
            sh_stages=2, sh_keep_k2=2,
            own_prior_temp=1.4, bayes_world_weight=True, bayes_v2=True,
            info_hide_lam=0.012, info_hide_phase=True,
            do_probe=True, do_probe_v2=True,
            quiesce_max=2, quiesce_v2=True,
            epistemic_lcb_c=0.15,
            alpha=0.002, beta=0.02, solve_1v1_budget=4000,
            clip_k=-1.0, sample_temp=0.0,
            use_belief=True, own_types=1,
        )

    # --- Round 6 (nano_v11): 10,000+ Leaves/Dec & <=65ms/dec GPU-Parallel Suite for OakNano-1M vs v11 ---
    if name == "nano_d3_expectimax_10k":
        return OakSearchConfig(
            variant="nano_d3_expectimax_10k",
            worlds=_w(16), budget=_b(10240), rounds=1, depth=_d(3),
            support_thresh=0.015, support_max_k=4, tactical_seed=True,
            foe_support_thresh=0.025, foe_support_max_k=3,
            crn_rolls=1, d2_k=3, d2_beta=0.04, d2_net_blend=0.10,
            own_prior_temp=1.3, bayes_world_weight=True, bayes_v2=True,
            alpha=0.002, beta=0.02, solve_1v1_budget=4000,
            clip_k=-1.0, sample_temp=0.0, eval_batch=32768,
            use_belief=True, own_types=1,
        )
    if name == "nano_d3_epistemic_10k":
        return OakSearchConfig(
            variant="nano_d3_epistemic_10k",
            worlds=_w(16), budget=_b(10240), rounds=1, depth=_d(3),
            support_thresh=0.015, support_max_k=4, tactical_seed=True,
            foe_support_thresh=0.025, foe_support_max_k=3,
            crn_rolls=1, d2_k=3, d2_beta=0.04, d2_net_blend=0.10,
            epistemic_lcb_c=0.15,
            own_prior_temp=1.3, bayes_world_weight=True, bayes_v2=True,
            alpha=0.002, beta=0.02, solve_1v1_budget=4000,
            clip_k=-1.0, sample_temp=0.0, eval_batch=32768,
            use_belief=True, own_types=1,
        )
    if name == "nano_d2_expectimax_16k":
        return OakSearchConfig(
            variant="nano_d2_expectimax_16k",
            worlds=_w(16), budget=_b(16384), rounds=1, depth=_d(2),
            support_thresh=0.010, support_max_k=6, tactical_seed=True,
            foe_support_thresh=0.020, foe_support_max_k=5,
            crn_rolls=2, d2_k=4, d2_beta=0.04, d2_net_blend=0.15,
            quiesce_max=1, quiesce_v2=True, epistemic_lcb_c=0.15,
            own_prior_temp=1.3, bayes_world_weight=True, bayes_v2=True,
            alpha=0.002, beta=0.02, solve_1v1_budget=4000,
            clip_k=-1.0, sample_temp=0.0, eval_batch=32768,
            use_belief=True, own_types=1,
        )
    if name == "nano_d1_sub_d3_10k":
        return OakSearchConfig(
            variant="nano_d1_sub_d3_10k",
            worlds=_w(16), budget=_b(10240), rounds=1, depth=_d(3),
            support_thresh=0.010, support_max_k=6, tactical_seed=True,
            foe_support_thresh=0.020, foe_support_max_k=5, d1_keep_k2=4,
            own_prior_temp=1.3, bayes_world_weight=True, bayes_v2=True,
            alpha=0.002, beta=0.02, solve_1v1_budget=4000,
            clip_k=-1.0, sample_temp=0.0, eval_batch=32768,
            use_belief=True, own_types=1,
        )
    if name == "nano_ataraxos_d2_10k":
        return OakSearchConfig(
            variant="nano_ataraxos_d2_10k",
            worlds=_w(32), budget=_b(10240), rounds=2, depth=_d(2),
            support_thresh=0.010, support_max_k=6, tactical_seed=True,
            sh_stages=2, sh_keep_k2=2,
            own_prior_temp=1.3, bayes_world_weight=True, bayes_v2=True,
            alpha=0.002, beta=0.02, solve_1v1_budget=4000,
            clip_k=-1.0, sample_temp=0.0, eval_batch=32768,
            use_belief=True, own_types=1,
        )
    if name == "nano_ataraxos_d3_10k":
        return OakSearchConfig(
            variant="nano_ataraxos_d3_10k",
            worlds=_w(32), budget=_b(10240), rounds=2, depth=_d(3),
            support_thresh=0.010, support_max_k=6, tactical_seed=True,
            sh_stages=2, sh_keep_k2=2,
            own_prior_temp=1.3, bayes_world_weight=True, bayes_v2=True,
            alpha=0.002, beta=0.02, solve_1v1_budget=4000,
            clip_k=-1.0, sample_temp=0.0, eval_batch=32768,
            use_belief=True, own_types=1,
        )
    raise ValueError(f"Unknown search variant: {name!r}")


ROUND1_VARIANTS: tuple[str, ...] = (
    "vanilla_ataraxos",
    "oak_exmmd",
    "oak_rd_matrix",
    "spreek_robust_mmd",
    "support_cfr1p",
    "safe_exploit_exmmd",
)

ROUND2_VARIANTS: tuple[str, ...] = (
    "ataraxos_sh_crn",
    "ataraxos_spreek",
    "ataraxos_d6_sh",
    "ataraxos_d8_sh",
    "ataraxos_greedy_1v1",
    "ataraxos_q_dual",
    "support_exmmd_3x3",
)

BELIEF_VARIANTS: tuple[str, ...] = (
    "vanilla_ataraxos_belief",
    "ataraxos_sh_crn_belief",
    "ataraxos_spreek_belief",
    "ataraxos_d6_sh_belief",
    "ataraxos_q_dual_belief",
    "oak_exmmd_3x3_b256",
    "oak_exmmd_3x3",
)

ROUND3_VARIANTS: tuple[str, ...] = (
    "ataraxos_sh_crn_t0",
    "ataraxos_sh_crn_b1024",
    "puct_antidet",
    "puct_nash_pool",
    "nash_selective_deepen",
)

ROUND4_VARIANTS: tuple[str, ...] = (
    "ataraxos_bayes_lcb",
    "support_exmmd_asym",
    "r4_quiesce_t0",
    "r4_loop_tax_t0",
    "r4_margin_b512_t0",
    "r4_adapt_wd_t0",
    "r4_info_hide_t0",
    "r4_leaf_ens_t0",
    "r4_combo_t0",
)

ROUND5_VARIANTS: tuple[str, ...] = (
    "r5_bayes_fixed_t1",
    "r5_bayes_fixed_t0",
    "r5_bayes_softprior",
    "r5_super_stack",
    "r5_super_tdlam",
    "r5_super_epistemic",
)

NANO_V11_VARIANTS: tuple[str, ...] = (
    "nano_d3_expectimax_10k",
    "nano_d3_epistemic_10k",
    "nano_d2_expectimax_16k",
    "nano_d1_sub_d3_10k",
    "nano_ataraxos_d2_10k",
    "nano_ataraxos_d3_10k",
)

ALL_VARIANTS: tuple[str, ...] = (
    ROUND1_VARIANTS + ROUND2_VARIANTS + BELIEF_VARIANTS + ROUND3_VARIANTS
    + ROUND4_VARIANTS + ROUND5_VARIANTS + NANO_V11_VARIANTS
)


# --------------------------------------------------------------------------- #
# Pure NumPy / Math Solvers (Unit-Tested Against oak/docs/search.md §7)
# --------------------------------------------------------------------------- #

def _norm_logp_np(x: np.ndarray, legal: np.ndarray) -> np.ndarray:
    neg = -1e9
    l = np.where(legal, x, neg)
    m = l.max(axis=-1, keepdims=True)
    # Guard rows with all-False legal masks
    lse = m + np.log(np.maximum(np.where(legal, np.exp(l - m), 0.0).sum(axis=-1, keepdims=True), 1e-30))
    return np.where(legal, l - lse, neg)


def _softmax_np(x: np.ndarray, legal: np.ndarray) -> np.ndarray:
    lp = _norm_logp_np(x, legal)
    p = np.where(legal, np.exp(lp), 0.0)
    s = p.sum(axis=-1, keepdims=True)
    fallback = legal.astype(np.float64) / np.maximum(legal.sum(axis=-1, keepdims=True), 1.0)
    return np.where(s > 1e-20, p / np.maximum(s, 1e-30), fallback)


def magnet_logp_np(legal: np.ndarray, kind: str = "attack_switch") -> np.ndarray:
    """Attack/switch or uniform magnet log-probs over legal slots [..., 9]."""
    lf = legal.astype(np.float64)
    if kind == "uniform":
        p = lf / np.maximum(lf.sum(axis=-1, keepdims=True), 1.0)
    elif kind == "attack_switch":
        mv = lf[..., :4]
        sw = lf[..., 4:]
        nm = mv.sum(axis=-1, keepdims=True)
        ns = sw.sum(axis=-1, keepdims=True)
        groups = np.maximum((nm > 0).astype(np.float64) + (ns > 0).astype(np.float64), 1.0)
        p = np.concatenate([mv / np.maximum(nm, 1.0), sw / np.maximum(ns, 1.0)], axis=-1) / groups
    else:
        raise ValueError(f"unknown magnet kind: {kind!r}")
    return np.where(legal, np.log(np.maximum(p, 1e-30)), -1e9)


def combined_magnet_logp(
    pi: np.ndarray,
    legal: np.ndarray,
    *,
    alpha: float,
    beta: float,
    magnet_kind: str = "attack_switch",
    prior_temp: float = 1.0,
    uniform_mix: float = 0.0,
) -> tuple[np.ndarray, float]:
    """Build normalized combined magnet log-policy m = normalize((alpha*log(rho) + beta*log(pi)) / lam, legal)."""
    lam = float(alpha + beta)
    p = np.where(legal, np.maximum(pi, 1e-30), 0.0)
    p = p / np.maximum(p.sum(axis=-1, keepdims=True), 1e-30)
    if prior_temp != 1.0 and prior_temp > 0.0:
        lp_t = np.where(legal, np.log(np.maximum(p, 1e-30)) / float(prior_temp), -1e9)
        p = _softmax_np(lp_t, legal)
    if uniform_mix > 0.0:
        unif = legal.astype(np.float64) / np.maximum(legal.sum(axis=-1, keepdims=True), 1.0)
        p = (1.0 - uniform_mix) * p + uniform_mix * unif
    log_pi = np.where(legal, np.log(np.maximum(p, 1e-30)), -1e9)
    log_rho = magnet_logp_np(legal, magnet_kind)
    if lam <= 1e-12:
        return _norm_logp_np(log_pi, legal), 1e-12
    raw = (alpha * log_rho + beta * log_pi) / lam
    return _norm_logp_np(raw, legal), lam


def cell_means(total: np.ndarray, count: np.ndarray, legal: np.ndarray, shrink: float = 1.0) -> np.ndarray:
    """Exact oak/src/oak/search/mmd/solver.py cell_means over [G, A, B, C, C]."""
    with np.errstate(invalid="ignore", divide="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        rs, rc = total.sum(axis=-1, keepdims=True), count.sum(axis=-1, keepdims=True)
        cs, cc = total.sum(axis=-2, keepdims=True), count.sum(axis=-2, keepdims=True)
        bs, bc = total.sum(axis=(-2, -1), keepdims=True), count.sum(axis=(-2, -1), keepdims=True)
        block = np.where(bc > 0, bs / bc, 0.0)
        row = np.where(rc > 0, rs / rc, np.nan)
        col = np.where(cc > 0, cs / cc, np.nan)
        both = np.isfinite(row) & np.isfinite(col)
        prior = np.where(both, 0.5 * (row + col), np.where(np.isfinite(row), row, np.where(np.isfinite(col), col, block)))
        Q = (total + float(shrink) * prior) / np.maximum(count + float(shrink), 1e-12)
        return np.where(legal, Q, 0.0)


def exmmd_solve(
    Q: np.ndarray,
    w1: np.ndarray,
    w2: np.ndarray,
    m1: np.ndarray,
    m2: np.ndarray,
    lam1: float,
    lam2: float,
    legal1: np.ndarray,
    legal2: np.ndarray,
    *,
    l1: np.ndarray | None = None,
    l2: np.ndarray | None = None,
    eta: float = 1.0,
    iters: int = 1000,
    tol: float = 1e-5,
    extra: bool = True,
    risk_gamma: float = 0.0,
    downside_c: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Exact oak Joint Bayesian Extragradient MMD solver over [G, A, B, C, C] (with optional @Spreek risk penalty)."""
    m1 = _norm_logp_np(m1, legal1)
    m2 = _norm_logp_np(m2, legal2)
    l1 = m1.copy() if l1 is None else _norm_logp_np(l1, legal1)
    l2 = m2.copy() if l2 is None else _norm_logp_np(l2, legal2)
    Qw1 = Q * w1[None, :, None, None, None]
    w2_5d = w2[:, None, :, None, None] if w2.ndim == 2 else w2[None, None, :, None, None]
    w2_3d = w2[:, :, None] if w2.ndim == 2 else w2[None, :, None]
    Qw2 = Q * w2_5d
    inv1 = 1.0 / (1.0 + eta * lam1)
    inv2 = 1.0 / (1.0 + eta * lam2)
    em1 = eta * lam1 * m1
    em2 = eta * lam2 * m2
    use_risk = (risk_gamma > 1e-6) or (downside_c > 1e-6)
    # Precompute shifted exp(-gamma * Q) once outside the loop (10x speedup for @Spreek risk solver)
    if risk_gamma > 1e-6:
        q_scaled = -float(risk_gamma) * Q
        q_shift = q_scaled.max(axis=(2, 4), keepdims=True)  # [G, A, 1, Ci, 1]
        exp_q_shifted = np.exp(q_scaled - q_shift)
    else:
        q_shift = exp_q_shifted = None

    def _q1_of(p2_at):
        if not use_risk:
            return np.einsum("gabij,gbj->gai", Qw2, p2_at)
        pw = w2_3d * p2_at
        pw = pw / np.maximum(pw.sum(axis=(1, 2), keepdims=True), 1e-30)
        mu = np.einsum("gabij,gbj->gai", Q, pw)
        q_out = mu
        if risk_gamma > 1e-6:
            s_exp = np.einsum("gabij,gbj->gai", exp_q_shifted, pw)
            q_out = -(q_shift[:, :, 0, :, 0] + np.log(np.maximum(s_exp, 1e-30))) / float(risk_gamma)
        if downside_c > 1e-6:
            diff_down = np.maximum(0.0, mu[:, :, None, :, None] - Q)
            semi_var = np.einsum("gabij,gbj->gai", diff_down * diff_down, pw)
            q_out = q_out - float(downside_c) * (np.sqrt(np.maximum(semi_var, 0.0) + 1e-4) - 1e-2)
        return q_out

    def step(a1, a2, at1, at2):
        p2_at = np.where(legal2, np.exp(at2), 0.0)
        p1_at = np.where(legal1, np.exp(at1), 0.0)
        q1 = _q1_of(p2_at)
        q2 = -np.einsum("gabij,gai->gbj", Qw1, p1_at)
        return (
            _norm_logp_np((a1 + eta * q1 + em1) * inv1, legal1),
            _norm_logp_np((a2 + eta * q2 + em2) * inv2, legal2),
        )

    it = 0
    for it in range(1, iters + 1):
        p1 = np.where(legal1, np.exp(l1), 0.0)
        p2 = np.where(legal2, np.exp(l2), 0.0)
        h1, h2 = step(l1, l2, l1, l2)
        n1, n2 = step(l1, l2, h1, h2) if extra else (h1, h2)
        d = max(
            float(np.abs(np.where(legal1, np.exp(n1), 0.0) - p1).max()),
            float(np.abs(np.where(legal2, np.exp(n2), 0.0) - p2).max()),
        )
        l1, l2 = n1, n2
        if d < tol:
            break
    p1 = np.where(legal1, np.exp(l1), 0.0)
    p2 = np.where(legal2, np.exp(l2), 0.0)
    q1 = _q1_of(p2)
    q2 = -np.einsum("gabij,gai->gbj", Qw1, p1)
    return l1, l2, q1, q2, it


def rd_matrix_solve(
    Q: np.ndarray,
    w1: np.ndarray,
    w2: np.ndarray,
    init_l1: np.ndarray,
    init_l2: np.ndarray,
    legal1: np.ndarray,
    legal2: np.ndarray,
    *,
    iters: int = 250,
    lr: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact oak Empirical-Matrix Bayesian Replicator Dynamics (`oak/docs/search.md` §4.2).

    Returns iterate-averaged strategies `(bar_p1 [G, A, C], bar_p2 [G, B, C], q1 [G, A, C])`.
    """
    l1 = _norm_logp_np(init_l1, legal1)
    l2 = _norm_logp_np(init_l2, legal2)
    omega = w1[None, :, None] * w2[None, None, :]  # [1, A, B]
    p1_sum = np.zeros_like(l1)
    p2_sum = np.zeros_like(l2)
    for _ in range(max(1, iters)):
        p1 = np.where(legal1, np.exp(l1), 0.0)
        p2 = np.where(legal2, np.exp(l2), 0.0)
        p1_sum += p1
        p2_sum += p2
        r1 = np.einsum("gabij,gbj->gabi", Q, p2)       # [G, A, B, C]
        r2 = -np.einsum("gabij,gai->gabj", Q, p1)      # [G, A, B, C]
        v = np.einsum("gai,gabi->gab", p1, r1)         # [G, A, B]
        adv1 = np.einsum("gab,gabi->gai", omega, r1 - v[..., None])
        adv2 = np.einsum("gab,gabj->gbj", omega, r2 + v[..., None])
        l1 = _norm_logp_np(l1 + lr * adv1, legal1)
        l2 = _norm_logp_np(l2 + lr * adv2, legal2)
    bar_p1 = p1_sum / float(max(1, iters))
    bar_p2 = p2_sum / float(max(1, iters))
    q1 = np.einsum("gabij,b,gbj->gai", Q, w2, bar_p2)
    return bar_p1, bar_p2, q1


def spreek_robust_q1(
    Q: np.ndarray,
    w2: np.ndarray,
    p2: np.ndarray,
    legal2: np.ndarray,
    *,
    risk_gamma: float = 1.5,
    downside_c: float = 0.25,
) -> np.ndarray:
    """Compute @Spreek + @Shao opponent-uncertainty-penalized action values q1_rob [G, A, C].

    Combines:
      1. KL-ball entropic-risk soft-min over (B, j) with joint distribution w2_B * p2_B(j):
         q_ent(i) = -(1/gamma) * log( sum_{B,j} w2_B p2_B(j) exp(-gamma Q_{B}(i, j)) )
      2. Downside semideviation across (B, j):
         -c_down * sqrt( E_{B,j}[ max(0, mu_i - Q_{B}(i, j))^2 ] )
    """
    pw = w2[None, :, None] * np.where(legal2, p2, 0.0)  # [G, B, C]
    pw = pw / np.maximum(pw.sum(axis=(1, 2), keepdims=True), 1e-30)
    mu = np.einsum("gabij,gbj->gai", Q, pw)
    q_out = mu.copy()
    if risk_gamma > 1e-6:
        # Stable log-sum-exp over (B, j): shape [G, A, B, C_i, C_j] -> [G, A, C_i, B*C_j]
        G, A, B, Ci, Cj = Q.shape
        q_flat = np.transpose(Q, (0, 1, 3, 2, 4)).reshape(G, A, Ci, B * Cj)
        w_flat = pw.reshape(G, 1, 1, B * Cj)
        scaled = -float(risk_gamma) * q_flat
        valid_w = w_flat > 1e-15
        mx = np.where(valid_w, scaled, -1e9).max(axis=-1, keepdims=True)
        lse = mx[..., 0] + np.log(np.maximum((w_flat * np.where(valid_w, np.exp(scaled - mx), 0.0)).sum(axis=-1), 1e-30))
        q_out = -lse / float(risk_gamma)
    if downside_c > 1e-6:
        diff_down = np.maximum(0.0, mu[:, :, None, :, None] - Q)  # [G, A, B, Ci, Cj]
        semi_var = np.einsum("gabij,gbj->gai", diff_down * diff_down, pw)
        q_out = q_out - float(downside_c) * (np.sqrt(np.maximum(semi_var, 0.0) + 1e-4) - 1e-2)
    return q_out


def kl_cfr_plus_solve(
    Q: np.ndarray,
    w1: np.ndarray,
    w2: np.ndarray,
    m1: np.ndarray,
    m2: np.ndarray,
    legal1: np.ndarray,
    legal2: np.ndarray,
    *,
    lam: float = 0.015,
    iters: int = 400,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """KL-regularized Linear CFR+ / Regret Matching+ over [G, A, B, C, C], returning average strategy `bar_p1`."""
    p1 = _softmax_np(m1, legal1)
    p2 = _softmax_np(m2, legal2)
    m1_n = _norm_logp_np(m1, legal1)
    m2_n = _norm_logp_np(m2, legal2)
    Qw1 = Q * w1[None, :, None, None, None]
    w2_5d = w2[:, None, :, None, None] if w2.ndim == 2 else w2[None, None, :, None, None]
    w2_3d = w2[:, :, None] if w2.ndim == 2 else w2[None, :, None]
    Qw2 = Q * w2_5d

    r1 = np.zeros_like(p1)
    r2 = np.zeros_like(p2)
    s1 = np.zeros_like(p1)
    s2 = np.zeros_like(p2)
    w_tot = 0.0
    p1_prior = p1.copy()
    p2_prior = p2.copy()

    for t in range(1, max(1, iters) + 1):
        # Alternating Linear CFR+ with smooth KL tether (Farina/Brown-Sandholm style, avoids log(0) spikes)
        lp1 = np.where(legal1, np.log(np.maximum(p1, 1e-3)), 0.0)
        u1 = np.einsum("gabij,gbj->gai", Qw2, p2) - lam * (lp1 - m1_n)
        v1 = np.where(legal1, p1 * u1, 0.0).sum(axis=-1, keepdims=True)
        r1 = np.maximum(0.0, r1 + np.where(legal1, u1 - v1, 0.0))
        rs1 = r1.sum(axis=-1, keepdims=True)
        p1 = np.where(rs1 > 1e-12, r1 / np.maximum(rs1, 1e-30), p1_prior)

        lp2 = np.where(legal2, np.log(np.maximum(p2, 1e-3)), 0.0)
        u2 = -np.einsum("gabij,gai->gbj", Qw1, p1) - lam * (lp2 - m2_n)
        v2 = np.where(legal2, p2 * u2, 0.0).sum(axis=-1, keepdims=True)
        r2 = np.maximum(0.0, r2 + np.where(legal2, u2 - v2, 0.0))
        rs2 = r2.sum(axis=-1, keepdims=True)
        p2 = np.where(rs2 > 1e-12, r2 / np.maximum(rs2, 1e-30), p2_prior)

        wt = float(t)  # linear CFR+ weighting
        s1 += wt * p1
        s2 += wt * p2
        w_tot += wt

    bar_p1 = s1 / max(w_tot, 1e-12)
    bar_p2 = s2 / max(w_tot, 1e-12)
    q1 = np.einsum("gabij,gbj->gai", Qw2, bar_p2)
    return bar_p1, bar_p2, q1


def safe_exploit_solve(
    Q_0: np.ndarray,
    w2: np.ndarray,
    p1_nash: np.ndarray,
    p2_pred: np.ndarray,
    legal1: np.ndarray,
    legal2: np.ndarray,
    *,
    eps: float = 0.025,
    steps: int = 80,
) -> np.ndarray:
    """Safe epsilon-exploitation around the Nash polytope (`REPORT_SEARCH.md` §2.4).

    Q_0: [G, B, Ci, Cj] (for our real type A0), p1_nash: [G, Ci], p2_pred: [G, B, Cj].
    Maximizes E_{B, j~p2_pred}[p1^T Q_B e_j] subject to:
      min_{B, j in legal2} (p1^T Q_B)_j >= v_floor
    where v_floor = min_{B, j in legal2} (p1_nash^T Q_B)_j - eps.
    Solved cleanly via primal-dual Mirror Ascent on the 9-action simplex (guaranteed feasible at p1_nash).
    """
    G, B, Ci, Cj = Q_0.shape
    p = p1_nash.copy()
    if eps <= 0.0:
        return p
    # Expected value vector under predicted foe policy: [G, Ci]
    pw = w2[None, :, None] * np.where(legal2, p2_pred, 0.0)
    pw = pw / np.maximum(pw.sum(axis=(1, 2), keepdims=True), 1e-30)
    q_pred = np.einsum("gbij,gbj->gi", Q_0, pw)  # [G, Ci]

    # Payoffs vs every legal (B, j) reply under p1_nash: [G, B, Cj]
    nash_vs = np.einsum("gi,gbij->gbj", p1_nash, Q_0)
    nash_min = np.where(legal2, nash_vs, 1e9).min(axis=(1, 2))  # [G]
    v_floor = nash_min - float(eps)

    # Dual multipliers mu[G, B, Cj] >= 0 for safety constraints (p^T Q_B)_j >= v_floor
    mu = np.zeros((G, B, Cj), dtype=np.float64)
    best_p = p1_nash.copy()
    best_obj = (p1_nash * q_pred).sum(axis=-1)
    l = _norm_logp_np(np.log(np.maximum(p1_nash, 1e-12)), legal1)

    for t in range(1, steps + 1):
        eta_p = 1.5 / np.sqrt(float(t))
        eta_d = 4.0 / np.sqrt(float(t))
        # Primal gradient: q_pred + sum_{B,j} mu_{B,j} Q_{B}(:, j)
        grad = q_pred + np.einsum("gbj,gbij->gi", mu, Q_0)
        l = _norm_logp_np(l + eta_p * grad, legal1)
        p = np.where(legal1, np.exp(l), 0.0)

        # Dual update on constraint violation: viol = v_floor - (p^T Q_B)_j
        cur_vs = np.einsum("gi,gbij->gbj", p, Q_0)
        viol = np.where(legal2, v_floor[:, None, None] - cur_vs, 0.0)
        mu = np.maximum(0.0, mu + eta_d * viol)

        # Track best strictly-safe iterate (guarantees zero safety regression!)
        cur_min = np.where(legal2, cur_vs, 1e9).min(axis=(1, 2))
        cur_obj = (p * q_pred).sum(axis=-1)
        better = (cur_min >= v_floor - 1e-5) & (cur_obj > best_obj)
        if np.any(better):
            best_p[better] = p[better]
            best_obj[better] = cur_obj[better]
    return best_p


def select_root_action(
    probs: np.ndarray,
    legal: np.ndarray,
    rng: np.random.Generator,
    *,
    clip_k: float = 1.0,
    temp: float = 1.0,
) -> np.ndarray:
    """Apply `oak` / `@open-cover` uniform-threshold clipping (`p < clip_k / n_legal`) + T=1 sampling (or argmax)."""
    G, C = probs.shape
    p = np.where(legal, np.maximum(probs, 0.0), 0.0)
    p = p / np.maximum(p.sum(axis=-1, keepdims=True), 1e-30)
    if temp <= 0.0 or clip_k < 0.0:
        return np.where(legal, p, -1.0).argmax(axis=-1).astype(np.uint8)
    if temp != 1.0:
        lp = np.where(legal, np.log(np.maximum(p, 1e-30)) / float(temp), -1e9)
        p = _softmax_np(lp, legal)
    if clip_k > 0.0:
        n_leg = np.maximum(legal.sum(axis=-1, keepdims=True), 1.0)
        thresh = float(clip_k) / n_leg
        kept = legal & (p >= thresh)
        # Fallback to argmax if clipping removes everything
        any_kept = kept.any(axis=-1, keepdims=True)
        argmax_mask = np.zeros_like(legal)
        argmax_mask[np.arange(G), np.where(legal, p, -1.0).argmax(axis=-1)] = True
        kept = np.where(any_kept, kept, argmax_mask)
        p = np.where(kept, p, 0.0)
        p = p / np.maximum(p.sum(axis=-1, keepdims=True), 1e-30)
    # Vectorized categorical draw
    cdf = np.cumsum(p, axis=-1)
    cdf[:, -1] = 1.0
    u = rng.random((G, 1))
    act = (u > cdf).sum(axis=-1).clip(0, C - 1)
    return act.astype(np.uint8)


def _nonzero_seeds(shape: tuple[int, ...], rng: np.random.Generator) -> torch.Tensor:
    s = rng.integers(1, (1 << 62), size=shape, dtype=np.int64)
    return torch.from_numpy(s)


def _solve_d2_reg_nash(
    M: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    leg1: np.ndarray,
    leg2: np.ndarray,
    *,
    beta: float = 0.03,
    iters: int = 25,
    eta: float = 1.2,
) -> np.ndarray:
    """Vectorized exact regularized zero-sum Nash value solver for `N` simultaneous `k1 x k2` games at Depth 1.

    Solves `max_{x} min_{y} x^T M y - beta * KL(x || p1) + beta * KL(y || p2)` via batched Extragradient MMD.
    Returns equilibrium values `v_eq [N]` in [-1, 1].
    """
    N = M.shape[0]
    if N == 0:
        return np.zeros((0,), dtype=np.float64)
    b = max(float(beta), 1e-4)
    m1 = _norm_logp_np(np.log(np.maximum(p1, 1e-30)), leg1)
    m2 = _norm_logp_np(np.log(np.maximum(p2, 1e-30)), leg2)
    l1 = m1.copy()
    l2 = m2.copy()
    inv_d = 1.0 / (1.0 + eta * b)
    for _ in range(iters):
        x = np.where(leg1, np.exp(l1), 0.0)
        y = np.where(leg2, np.exp(l2), 0.0)
        g1 = np.einsum("nij,nj->ni", M, y)
        g2 = np.einsum("ni,nij->nj", x, M)
        l1_m = _norm_logp_np((l1 + eta * (g1 + b * m1)) * inv_d, leg1)
        l2_m = _norm_logp_np((l2 + eta * (-g2 + b * m2)) * inv_d, leg2)
        xm = np.where(leg1, np.exp(l1_m), 0.0)
        ym = np.where(leg2, np.exp(l2_m), 0.0)
        g1_m = np.einsum("nij,nj->ni", M, ym)
        g2_m = np.einsum("ni,nij->nj", xm, M)
        l1 = _norm_logp_np((l1 + eta * (g1_m + b * m1)) * inv_d, leg1)
        l2 = _norm_logp_np((l2 + eta * (-g2_m + b * m2)) * inv_d, leg2)
    xf = np.where(leg1, np.exp(l1), 0.0)
    yf = np.where(leg2, np.exp(l2), 0.0)
    return np.einsum("ni,nij,nj->n", xf, M, yf)


def _solve_expectimax(
    M: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    leg1: np.ndarray,
    leg2: np.ndarray,
    *,
    beta: float = 0.04,
) -> np.ndarray:
    """Fast vectorized non-paranoid Prior-Weighted Ataraxos/Expectimax backup for `N` simultaneous `k1 x k2` nodes.

    Opponent plays its neural prior `p2` (NO paranoid minimax exploitation of critic noise!); searcher plays
    prior-regularized softmax `x* = softmax(log p1 + Q1 / beta)` where `Q1(i) = sum_j p2(j) M(i, j)`.
    """
    if M.shape[0] == 0:
        return np.zeros((0,), dtype=np.float64)
    p2_n = np.where(leg2, p2, 0.0)
    p2_n = p2_n / np.maximum(p2_n.sum(axis=-1, keepdims=True), 1e-30)
    q1 = np.einsum("nij,nj->ni", M, p2_n)
    m1 = _norm_logp_np(np.log(np.maximum(p1, 1e-30)), leg1)
    x = _softmax_np(m1 + q1 / max(float(beta), 1e-4), leg1)
    return np.einsum("ni,ni->n", x, q1)


# --------------------------------------------------------------------------- #
# Batched Model Wrapper (OakRby5Model / LoxiasModel compiled fast paths)
# --------------------------------------------------------------------------- #

class StatelessNetRunner:
    """Compiled, dynamic-batch GPU evaluator for OakRby5Model / OakNanoModel / LoxiasModel."""

    def __init__(self, model: torch.nn.Module, device: torch.device, *, batch_size: int = 4096, compile_mode: str = "auto", seed: int = 12345):
        self.model = model.eval()
        self.device = device
        self.amp = device.type == "cuda"
        self.batch_size = int(batch_size)
        self.arch = getattr(model.cfg, "arch", "")
        self.compact_268 = self.arch in ("oak_nano", "oak_perceiver")
        self.eval_calls = 0
        self.eval_rows = 0
        self._gpu_gen = torch.Generator(device=device).manual_seed(int(seed))

        # Use fused Flash/CuDNN SDPA on CUDA for tiny 1M models (zero 85MB attention-matrix HBM writes!)
        if self.compact_268 and device.type == "cuda":
            for blk in getattr(model, "blocks", ()):
                blk.manual_attn = False
            for blk in getattr(model, "enc_blocks", ()):
                blk.manual_attn = False

        is_oak = self.arch in ("oak_rby5", "oak_nano", "oak_perceiver")
        amp = self.amp
        dev_type = device.type

        def _pol_step(ids: torch.Tensor, floats: torch.Tensor, legal_s: torch.Tensor) -> torch.Tensor:
            with torch.autocast(dev_type, dtype=torch.bfloat16, enabled=amp):
                lg, _ = model(ids, floats.bfloat16() if amp else floats.float(), legal_s, policy_only=True)
            return lg.float()

        def _val_step(ids: torch.Tensor, floats: torch.Tensor, legal_s: torch.Tensor) -> torch.Tensor:
            with torch.autocast(dev_type, dtype=torch.bfloat16, enabled=amp):
                if is_oak:
                    vl = model(ids, floats.bfloat16() if amp else floats.float(), legal_s, value_only=True)
                else:
                    _, vl = model(ids, floats.bfloat16() if amp else floats.float(), legal_s)
            pr = torch.softmax(vl.float(), dim=-1)
            return pr[:, 0] - pr[:, 1]

        def _pol_val_step(ids: torch.Tensor, floats: torch.Tensor, legal_s: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            with torch.autocast(dev_type, dtype=torch.bfloat16, enabled=amp):
                lg, vl = model(ids, floats.bfloat16() if amp else floats.float(), legal_s)
            pr = torch.softmax(vl.float(), dim=-1)
            return lg.float(), pr[:, 0] - pr[:, 1]

        self.use_compile = (compile_mode == "on") or (compile_mode == "auto" and device.type == "cuda")
        self._pol_fn = torch.compile(_pol_step, dynamic=True) if self.use_compile else _pol_step
        self._val_fn = torch.compile(_val_step, dynamic=True) if self.use_compile else _val_step
        self._pol_val_fn = torch.compile(_pol_val_step, dynamic=True) if self.use_compile else _pol_val_step

    @torch.no_grad()
    def warmup(self) -> None:
        """Pre-compile the 3 dynamic-batch graphs once at startup so zero recompiles occur during search."""
        if not self.use_compile:
            return
        f_dim = 268 if self.compact_268 else 592
        f_dt = torch.float16 if self.compact_268 else torch.float32
        for bs in (64, 128):
            i_d = torch.zeros((bs, 78), dtype=torch.int16, device=self.device)
            f_d = torch.zeros((bs, f_dim), dtype=f_dt, device=self.device)
            l_d = torch.ones((bs, 9), dtype=torch.uint8, device=self.device)
            _ = self._pol_fn(i_d, f_d, l_d)
            _ = self._val_fn(i_d, f_d, l_d)
            _ = self._pol_val_fn(i_d, f_d, l_d)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _to_compact_if_needed(self, f_d: torch.Tensor) -> torch.Tensor:
        if self.compact_268 and f_d.shape[-1] == 592:
            return torch.cat([f_d[:, :175], f_d[:, 463:556]], dim=-1).to(torch.float16)
        return f_d

    def _prep_chunk(
        self,
        ids: torch.Tensor,
        floats: torch.Tensor,
        legal: torch.Tensor,
        sl_rows: torch.Tensor | slice,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        # Fast GPU-gather path for pinned contiguous CPU buffers (avoids unpinned CPU fancy-indexing!)
        if isinstance(sl_rows, torch.Tensor) and self.device.type == "cuda" and floats.is_pinned():
            n = int(sl_rows.numel())
            r_min = int(sl_rows.min().item())
            r_max = int(sl_rows.max().item())
            span = r_max - r_min + 1
            if span <= max(2 * n + 64, 4096):
                rel_d = (sl_rows - r_min).to(self.device, non_blocking=True)
                i_d = ids[r_min : r_max + 1].to(self.device, non_blocking=True).index_select(0, rel_d)
                f_d = floats[r_min : r_max + 1].to(self.device, non_blocking=True).index_select(0, rel_d)
                f_d = self._to_compact_if_needed(f_d)
                l_d = legal[r_min : r_max + 1].to(self.device, non_blocking=True).index_select(0, rel_d)
                no_leg = l_d.sum(dim=-1) == 0
                l_d[:, 0] = torch.where(no_leg, torch.ones_like(l_d[:, 0]), l_d[:, 0])
                return i_d, f_d, l_d, n

        i_c = ids[sl_rows]
        f_c = floats[sl_rows]
        l_c = legal[sl_rows]
        n = int(i_c.shape[0])
        i_d = i_c.to(self.device, non_blocking=True)
        f_d = self._to_compact_if_needed(f_c.to(self.device, non_blocking=True))
        l_d = l_c.to(self.device, non_blocking=True)
        no_leg = l_d.sum(dim=-1) == 0
        if l_d.ndim == 2:
            l_d = l_d.clone()
            l_d[:, 0] = torch.where(no_leg, torch.ones_like(l_d[:, 0]), l_d[:, 0])
        return i_d, f_d, l_d, n

    @torch.no_grad()
    def policy(
        self,
        ids: torch.Tensor,
        floats: torch.Tensor,
        legal: torch.Tensor,
        rows: np.ndarray | torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return policy logits [N, 9] on CPU float32 using compiled `policy_only=True` fast path."""
        rows_t = None if rows is None else (rows if isinstance(rows, torch.Tensor) else torch.from_numpy(np.asarray(rows, dtype=np.int64)))
        N = int(ids.shape[0]) if rows_t is None else int(rows_t.numel())
        if N == 0:
            return torch.zeros((0, 9), dtype=torch.float32)
        out = torch.empty((N, 9), dtype=torch.float32)
        self.eval_rows += N
        for s in range(0, N, self.batch_size):
            e = min(N, s + self.batch_size)
            sl = slice(s, e) if rows_t is None else rows_t[s:e]
            i_d, f_d, l_d, n = self._prep_chunk(ids, floats, legal, sl)
            lg = self._pol_fn(i_d, f_d, l_d)
            out[s:e] = lg[:n].cpu()
            self.eval_calls += 1
        return out

    @torch.no_grad()
    def value(
        self,
        ids: torch.Tensor,
        floats: torch.Tensor,
        legal: torch.Tensor,
        rows: np.ndarray | torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return scalar values `P(win) - P(loss)` in [-1, 1] [N] on CPU float32 using compiled `value_only=True`."""
        rows_t = None if rows is None else (rows if isinstance(rows, torch.Tensor) else torch.from_numpy(np.asarray(rows, dtype=np.int64)))
        N = int(ids.shape[0]) if rows_t is None else int(rows_t.numel())
        if N == 0:
            return torch.zeros((0,), dtype=torch.float32)
        out = torch.empty((N,), dtype=torch.float32)
        self.eval_rows += N
        for s in range(0, N, self.batch_size):
            e = min(N, s + self.batch_size)
            sl = slice(s, e) if rows_t is None else rows_t[s:e]
            i_d, f_d, l_d, n = self._prep_chunk(ids, floats, legal, sl)
            v = self._val_fn(i_d, f_d, l_d)
            out[s:e] = v[:n].cpu()
            self.eval_calls += 1
        return out

    @torch.no_grad()
    def policy_and_value(
        self,
        ids: torch.Tensor,
        floats: torch.Tensor,
        legal: torch.Tensor,
        rows: np.ndarray | torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(policy_logits [N, 9], values [N])` in a single compiled trunk forward pass."""
        rows_t = None if rows is None else (rows if isinstance(rows, torch.Tensor) else torch.from_numpy(np.asarray(rows, dtype=np.int64)))
        N = int(ids.shape[0]) if rows_t is None else int(rows_t.numel())
        if N == 0:
            return torch.zeros((0, 9), dtype=torch.float32), torch.zeros((0,), dtype=torch.float32)
        out_lg = torch.empty((N, 9), dtype=torch.float32)
        out_v = torch.empty((N,), dtype=torch.float32)
        self.eval_rows += N
        for s in range(0, N, self.batch_size):
            e = min(N, s + self.batch_size)
            sl = slice(s, e) if rows_t is None else rows_t[s:e]
            i_d, f_d, l_d, n = self._prep_chunk(ids, floats, legal, sl)
            lg, v = self._pol_val_fn(i_d, f_d, l_d)
            out_lg[s:e] = lg[:n].cpu()
            out_v[s:e] = v[:n].cpu()
            self.eval_calls += 1
        return out_lg, out_v

    @torch.no_grad()
    def sample_actions(
        self,
        ids: torch.Tensor,
        floats: torch.Tensor,
        legal: torch.Tensor,
        rows: np.ndarray | torch.Tensor | None = None,
        *,
        inv_temps: np.ndarray | torch.Tensor | None = None,
        need_values: bool = False,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        """GPU-native masked softmax + multinomial action sampling (returns `[N] uint8` + optional `[N] f32` values).

        Eliminates 36x PCIe D2H logit traffic and CPU NumPy softmax/cumsum/RNG overhead at 25k-130k rows/turn.
        """
        rows_t = None if rows is None else (rows if isinstance(rows, torch.Tensor) else torch.from_numpy(np.asarray(rows, dtype=np.int64)))
        N = int(ids.shape[0]) if rows_t is None else int(rows_t.numel())
        if N == 0:
            return np.zeros((0,), dtype=np.uint8), (np.zeros((0,), dtype=np.float32) if need_values else None)
        inv_t_all = None
        if inv_temps is not None:
            inv_t_all = inv_temps if isinstance(inv_temps, torch.Tensor) else torch.from_numpy(np.asarray(inv_temps, dtype=np.float32))
        out_act = torch.empty((N,), dtype=torch.uint8)
        out_v = torch.empty((N,), dtype=torch.float32) if need_values else None
        self.eval_rows += N
        for s in range(0, N, self.batch_size):
            e = min(N, s + self.batch_size)
            sl = slice(s, e) if rows_t is None else rows_t[s:e]
            i_d, f_d, l_d, n = self._prep_chunk(ids, floats, legal, sl)
            if need_values:
                lg, v = self._pol_val_fn(i_d, f_d, l_d)
                out_v[s:e] = v[:n].cpu()
            else:
                lg = self._pol_fn(i_d, f_d, l_d)
            lg_n = lg[:n]
            leg_n = l_d[:n] > 0
            if inv_t_all is not None:
                it_d = inv_t_all[s:e].to(self.device, non_blocking=True).unsqueeze(-1)
                lg_n = lg_n * it_d
            lg_n = torch.where(leg_n, lg_n, torch.full_like(lg_n, -1e9))
            lg_n = torch.nan_to_num(lg_n, nan=-1e9, posinf=1e4, neginf=-1e9)
            probs = torch.softmax(lg_n, dim=-1)
            probs = torch.where(leg_n, probs, torch.zeros_like(probs))
            ps = probs.sum(dim=-1, keepdim=True)
            leg_f = leg_n.float()
            fallback = leg_f / leg_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
            probs = torch.where(ps > 1e-12, probs / ps.clamp_min(1e-12), fallback)
            act_d = torch.multinomial(probs, 1, generator=self._gpu_gen).squeeze(-1).to(torch.uint8)
            out_act[s:e] = act_d.cpu()
            self.eval_calls += 1
        return out_act.numpy(), (out_v.numpy() if out_v is not None else None)

    @torch.no_grad()
    def q_values(
        self,
        ids: torch.Tensor,
        floats: torch.Tensor,
        legal: torch.Tensor,
        rows: np.ndarray | torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        """Return scalar Expected-SARSA Q-values in [-1, 1] [N, 9] on CPU float32 if `q_head` exists, else None."""
        if not getattr(self.model.cfg, "q_head", False):
            return None
        rows_t = None if rows is None else (rows if isinstance(rows, torch.Tensor) else torch.from_numpy(np.asarray(rows, dtype=np.int64)))
        N = int(ids.shape[0]) if rows_t is None else int(rows_t.numel())
        if N == 0:
            return torch.zeros((0, 9), dtype=torch.float32)
        out = torch.empty((N, 9), dtype=torch.float32)
        for s in range(0, N, self.batch_size):
            e = min(N, s + self.batch_size)
            sl = slice(s, e) if rows_t is None else rows_t[s:e]
            i_c, f_c, l_c = ids[sl], floats[sl], legal[sl]
            n = int(i_c.shape[0])
            no_leg = l_c.sum(dim=-1) == 0
            if bool(no_leg.any()):
                l_c = l_c.clone()
                l_c[no_leg, 0] = 1
            i_d = i_c.to(self.device, non_blocking=True)
            f_d = f_c.to(self.device, non_blocking=True)
            l_d = l_c.to(self.device, non_blocking=True)
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.amp):
                res = self.model(i_d, f_d.bfloat16() if self.amp else f_d.float(), l_d, with_q=True)
            q_raw = res[2].float()
            out[s:e] = (2.0 * torch.sigmoid(q_raw) - 1.0)[:n].cpu()
        return out


class _InfoSetNode:
    """Shared public-history Information-Set node for Simultaneous PUCT / DUCT."""
    __slots__ = ("N", "N1", "W1", "VL1", "N2", "W2", "VL2", "pi1", "leg1", "pi2", "leg2", "children", "expanded")

    def __init__(self, pi1: np.ndarray, leg1: np.ndarray, pi2: np.ndarray, leg2: np.ndarray):
        self.N = 0
        self.N1 = np.zeros(9, dtype=np.int32)
        self.W1 = np.zeros(9, dtype=np.float64)
        self.VL1 = np.zeros(9, dtype=np.int32)
        self.N2 = np.zeros(9, dtype=np.int32)
        self.W2 = np.zeros(9, dtype=np.float64)
        self.VL2 = np.zeros(9, dtype=np.int32)
        self.pi1 = pi1
        self.leg1 = leg1
        self.pi2 = pi2
        self.leg2 = leg2
        self.children: dict[tuple[int, int], _InfoSetNode] = {}
        self.expanded = True


class _BayesWorldBank:
    """Zero-leak Bayesian action-likelihood particle filter over `W` opponent belief worlds per game.

    Tracks per-game `(opp_sp [W, 6], opp_mv [W, 6, 4], log_w [W])` + the previous turn's opponent
    root action distribution `prev_pi2 [W, 9]` and action IDs `(prev_mv_ids [W, 4], prev_sw_sp [W, 5])`.
    On each new turn:
      1. Drops any particle inconsistent with newly revealed opponent species/moves and replaces it
         with a fresh evidence-consistent sample from `BatchedBeliefTracker` (0% disproven worlds).
      2. Reweights surviving particles by `log(max(P(observed_opp_action | world), 0.03))`.
      3. Resamples any collapsed weights gently (floor `0.25 / W`, ESS rejuvenation) to prevent degeneracy.
    """

    def __init__(self, W: int, *, ess_resample: bool = False):
        self.W = int(W)
        self.ess_resample = bool(ess_resample)
        self._state: dict[int, dict] = {}

    @staticmethod
    def _is_consistent(sp_w: np.ndarray, mv_w: np.ndarray, rev_sp: np.ndarray, rev_mv: np.ndarray) -> bool:
        sp_set = {int(s) for s in sp_w if s > 0}
        for s_i in range(6):
            sid = int(rev_sp[s_i])
            if sid <= 0:
                continue
            if sid not in sp_set:
                return False
            # Locate slot in sp_w and check every revealed move is present
            w_slot = int(np.flatnonzero(sp_w == sid)[0])
            w_mvs = {int(m) for m in mv_w[w_slot] if m > 0}
            for j in range(4):
                mid = int(rev_mv[s_i, j])
                if mid > 0 and mid not in w_mvs:
                    return False
        return True

    def get_worlds_and_weights(
        self,
        belief,
        obs_live: dict,
        s_rows: np.ndarray,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return `(opp_sp [G, W, 6], opp_mv [G, W, 6, 4], w2_gw [G, W])` normalized per game."""
        G = len(s_rows)
        W = self.W
        t_rows = torch.from_numpy(s_rows)
        first_g = obs_live["first"][t_rows].numpy().astype(bool)
        ids_g = obs_live["ids"][t_rows].numpy().astype(np.int64)
        flt_g = obs_live["floats"][t_rows].numpy()
        rev_sp_g = ids_g[:, 36:42]                      # [G, 6]
        rev_mv_g = ids_g[:, 48:72].reshape(G, 6, 4)     # [G, 6, 4]
        # ID_SPLITS: last[0..5] @ 72..77 = [own_mv, opp_mv, own_sp, opp_sp, own_st, opp_st]
        last_opp_mv_g = ids_g[:, 73]                    # [G] true last opponent move!
        last_opp_sp_g = ids_g[:, 75]                    # [G] true last opponent species!
        opp_f_g = flt_g[:, 60:102].reshape(G, 6, 7)
        cur_opp_act_sp_g = rev_sp_g[np.arange(G), opp_f_g[:, :, 2].argmax(axis=1)]  # [G]

        # Fresh belief draw available for initial turn & replacing any inconsistent particles
        fresh_sp, fresh_mv = belief.sample_teams(obs_live, s_rows, target="opp", n_samples=W, rng=rng)
        out_sp = np.empty((G, W, 6), dtype=np.uint16)
        out_mv = np.empty((G, W, 6, 4), dtype=np.uint16)
        out_w = np.full((G, W), 1.0 / float(W), dtype=np.float64)

        for gi in range(G):
            game_id = int(s_rows[gi]) >> 1
            st = None if first_g[gi] else self._state.get(game_id)
            cur_act_sp = int(cur_opp_act_sp_g[gi])
            if st is None:
                out_sp[gi] = fresh_sp[gi]
                out_mv[gi] = fresh_mv[gi]
                self._state[game_id] = {
                    "sp": out_sp[gi].copy(),
                    "mv": out_mv[gi].copy(),
                    "log_w": np.zeros(W, dtype=np.float64),
                    "prev_act_sp": cur_act_sp,
                }
                continue

            sp_cur = st["sp"].copy()
            mv_cur = st["mv"].copy()
            lw = st["log_w"].copy()
            prev_pi2 = st.get("prev_pi2")
            prev_mv_ids = st.get("prev_mv_ids")
            prev_sw_sp = st.get("prev_sw_sp")
            prev_act_sp = int(st.get("prev_act_sp", 0))
            obs_mv = int(last_opp_mv_g[gi])
            obs_sp = int(last_opp_sp_g[gi])
            did_switch = (cur_act_sp > 0 and prev_act_sp > 0 and cur_act_sp != prev_act_sp)

            alive = np.zeros(W, dtype=bool)
            for w in range(W):
                if self._is_consistent(sp_cur[w], mv_cur[w], rev_sp_g[gi], rev_mv_g[gi]):
                    alive[w] = True
                    if prev_pi2 is not None and (obs_mv > 0 or did_switch or obs_sp > 0):
                        p_obs = 0.0
                        if did_switch:
                            # Opponent switched to cur_act_sp: check switch slots 4..8
                            for s_slot in range(5):
                                if int(prev_sw_sp[w, s_slot]) == cur_act_sp:
                                    p_obs += float(prev_pi2[w, 4 + s_slot])
                        elif obs_mv > 0:
                            for m_slot in range(4):
                                if int(prev_mv_ids[w, m_slot]) == obs_mv:
                                    p_obs += float(prev_pi2[w, m_slot])
                        elif obs_sp > 0:
                            for s_slot in range(5):
                                if int(prev_sw_sp[w, s_slot]) == obs_sp:
                                    p_obs += float(prev_pi2[w, 4 + s_slot])
                        if p_obs > 0.0:
                            lw[w] += math.log(max(p_obs, 0.03))
                        else:
                            # Mild penalty if action wasn't in predicted slot (e.g. forced/status turn)
                            lw[w] += math.log(0.15)

            n_alive = int(alive.sum())
            if n_alive == 0:
                sp_cur = fresh_sp[gi].copy()
                mv_cur = fresh_mv[gi].copy()
                lw[:] = 0.0
            else:
                med_lw = float(np.median(lw[alive]))
                # Replace any disproven particles with fresh belief samples at median surviving log-weight
                f_idx = 0
                for w in range(W):
                    if not alive[w]:
                        sp_cur[w] = fresh_sp[gi, f_idx]
                        mv_cur[w] = fresh_mv[gi, f_idx]
                        lw[w] = med_lw
                        f_idx = (f_idx + 1) % W

            # Center log-weights, apply gentle temperature (0.5x log-lik) + minimum floor 0.25/W to prevent collapse
            lw -= lw.max()
            lw = np.maximum(lw, -6.0)
            w_raw = np.exp(0.5 * lw)
            w_norm = w_raw / max(float(w_raw.sum()), 1e-30)

            # Optional SMC low-variance systematic resampling + 20% rejuvenation when ESS < W / 2
            if self.ess_resample and W >= 4:
                ess = 1.0 / max(float((w_norm * w_norm).sum()), 1e-12)
                if ess < 0.5 * float(W):
                    n_rejuv = max(1, W // 5)
                    n_keep = W - n_rejuv
                    cdf_r = np.cumsum(w_norm)
                    cdf_r[-1] = 1.0
                    u0 = float(rng.random()) / float(n_keep)
                    u_sys = u0 + np.arange(n_keep, dtype=np.float64) / float(n_keep)
                    pick_r = np.searchsorted(cdf_r, u_sys).clip(0, W - 1)
                    sp_new = np.empty_like(sp_cur)
                    mv_new = np.empty_like(mv_cur)
                    sp_new[:n_keep] = sp_cur[pick_r]
                    mv_new[:n_keep] = mv_cur[pick_r]
                    sp_new[n_keep:] = fresh_sp[gi, :n_rejuv]
                    mv_new[n_keep:] = fresh_mv[gi, :n_rejuv]
                    sp_cur, mv_cur = sp_new, mv_new
                    lw[:] = 0.0
                    w_norm = np.full(W, 1.0 / float(W), dtype=np.float64)

            floor_w = 0.25 / float(W)
            w_norm = np.maximum(w_norm, floor_w)
            w_norm /= float(w_norm.sum())

            out_sp[gi] = sp_cur
            out_mv[gi] = mv_cur
            out_w[gi] = w_norm
            st["sp"] = sp_cur
            st["mv"] = mv_cur
            st["log_w"] = lw
            st["prev_act_sp"] = cur_act_sp

        return out_sp, out_mv, out_w

    def record_turn_priors(self, s_rows: np.ndarray, root_obs: dict, root_ids_gw: np.ndarray, sides_r: np.ndarray, pi2: np.ndarray) -> None:
        """Store opponent root priors & slot move/switch IDs strictly from our belief worlds for next turn's update."""
        G_r, W = root_ids_gw.shape
        foe_rows = (2 * root_ids_gw + (1 - sides_r)[:, None]).reshape(-1)
        foe_ids = root_obs["ids"][foe_rows].numpy().reshape(G_r, W, -1)
        # In opponent POV: slots 0..5 are opponent's own party (0=active, 1..5=bench), 12..16 are active moves!
        foe_mv = foe_ids[:, :, 12:16].astype(np.uint16)   # [G_r, W, 4]
        foe_sw = foe_ids[:, :, 1:6].astype(np.uint16)     # [G_r, W, 5]
        for gi in range(G_r):
            game_id = int(s_rows[gi]) >> 1
            st = self._state.get(game_id)
            if st is not None:
                st["prev_pi2"] = pi2[gi].copy()
                st["prev_mv_ids"] = foe_mv[gi].copy()
                st["prev_sw_sp"] = foe_sw[gi].copy()


# --------------------------------------------------------------------------- #
# Main GPU-Batched Searcher
# --------------------------------------------------------------------------- #

class BatchedOakSearcher:
    """Runs any of the `OakSearchConfig` variants across `G` concurrent games in lockstep."""

    MAX_ROLLOUT_CHUNK = 65536

    def __init__(
        self,
        runner: StatelessNetRunner,
        cfg: OakSearchConfig,
        *,
        seed: int = 12345,
        leaf_runner: StatelessNetRunner | None = None,
    ):
        self.runner = runner
        self.leaf_runner = leaf_runner
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self._reserved_cap = 0
        self._bayes_bank = _BayesWorldBank(max(1, int(cfg.worlds)), ess_resample=bool(cfg.bayes_v2)) if cfg.bayes_world_weight else None
        # Load tactical move masks (Explosion/Self-Destruct/Counter/Rest/Sleep) for forced cell seeding
        self._tactical_ids: set[int] = set()
        if cfg.tactical_seed:
            try:
                from gen1_tables import load_gen1_tables
                g1 = load_gen1_tables()
                mm = g1["mv_meta"]  # [168, 12]: 2=rec, 3=boom, 5=sleep, 10=prio(-1=counter)
                for mid in range(1, mm.shape[0]):
                    if mm[mid, 3] > 0.5 or mm[mid, 5] > 0.5 or mm[mid, 10] < -0.5 or mm[mid, 2] > 0.5:
                        self._tactical_ids.add(mid)
            except Exception:
                pass

    def _ensure_tree(self, env, needed: int) -> None:
        if needed > self._reserved_cap:
            cap = max(needed, int(self._reserved_cap * 1.5) + 1024)
            env.tree_reserve(cap)
            self._reserved_cap = cap

    @staticmethod
    def _extract_board_snap(ids_np: np.ndarray, flt_np: np.ndarray) -> dict[str, np.ndarray]:
        """Extract vectorized public board summary for loop-regression tax & quiescence from own-POV rows [N]."""
        N = ids_np.shape[0]
        ar = np.arange(N)
        own_f = flt_np[:, 0:60].reshape(N, 6, 10)
        opp_f = flt_np[:, 60:102].reshape(N, 6, 7)
        own_st = ids_np[:, 6:12]
        opp_sp = ids_np[:, 36:42]
        opp_st = ids_np[:, 42:48]
        my_act_sp = ids_np[:, 0].astype(np.int32)
        opp_act_slot = opp_f[:, :, 2].argmax(axis=1)
        opp_act_sp = opp_sp[ar, opp_act_slot].astype(np.int32)
        # Crucial-piece weighted HP: healthy (nostatus) mons weighted 1.5x vs statused walls 1.0x
        own_w = np.where(own_st == 0, 1.5, 1.0)
        own_hp_w = (own_f[:, :, 0] * own_w).sum(axis=1)
        opp_seen = opp_f[:, :, 0] > 0.5
        opp_hp = np.where(opp_seen, opp_f[:, :, 1], 1.0)
        opp_w = np.where(opp_seen & (opp_st > 0), 1.0, 1.5)
        opp_hp_w = (opp_hp * opp_w).sum(axis=1)
        own_alive = np.rint(flt_np[:, 136 + 18] * 6.0).astype(np.int32)
        opp_alive = np.rint(flt_np[:, 136 + 19] * 6.0).astype(np.int32)
        opp_st_cnt = (opp_seen & (opp_st > 0) & (opp_f[:, :, 1] > 1e-6)).sum(axis=1).astype(np.int32)
        return {
            "my_act_sp": my_act_sp,
            "opp_act_sp": opp_act_sp,
            "own_hp_w": own_hp_w,
            "opp_hp_w": opp_hp_w,
            "own_alive": own_alive,
            "opp_alive": opp_alive,
            "opp_st_cnt": opp_st_cnt,
        }

    def _rollout_from_cells(
        self,
        env,
        root_ids: np.ndarray,
        sides: np.ndarray,
        a_me: np.ndarray,
        a_opp: np.ndarray,
        *,
        depth: int,
        base_slot: int,
        dual_pov_leaf: bool = False,
        opp_rollout_temp: float = 1.0,
        step_seeds: np.ndarray | None = None,
        opp_temps_per_rollout: np.ndarray | None = None,
        rollout_depths: np.ndarray | None = None,
        quiesce_max: int = 0,
        loop_tax: float = 0.0,
        root_snap: dict[str, np.ndarray] | None = None,
        roll_g_idx: np.ndarray | None = None,
        use_leaf_ens: bool = False,
        quiesce_v2: bool = False,
        td_leaf_lam: float = 0.0,
        epistemic_lcb_c: float = 0.0,
    ) -> np.ndarray:
        """Roll out `M` root cells `(parent_node, a_me, a_opp)` for `depth` turns, returning leaf values [M] in [-1, 1].

        Supports per-rollout target depths (`rollout_depths`), volatility-gated Quiescence extensions
        (`quiesce_max > 0`, `quiesce_v2`), free `TD(lam)` interior trajectory value backup (`td_leaf_lam > 0`),
        pessimistic Dual-POV Epistemic LCB (`epistemic_lcb_c > 0`), loop-regression tax, and dual-model leaf ensembling.
        """
        M_total = int(len(root_ids))
        if M_total == 0:
            return np.zeros((0,), dtype=np.float64)
        chunk = self.MAX_ROLLOUT_CHUNK
        if M_total > chunk:
            out = np.empty((M_total,), dtype=np.float64)
            for s in range(0, M_total, chunk):
                e = min(M_total, s + chunk)
                out[s:e] = self._rollout_from_cells(
                    env,
                    root_ids[s:e],
                    sides[s:e],
                    a_me[s:e],
                    a_opp[s:e],
                    depth=depth,
                    base_slot=base_slot,
                    dual_pov_leaf=dual_pov_leaf,
                    opp_rollout_temp=opp_rollout_temp,
                    step_seeds=None if step_seeds is None else step_seeds[s:e],
                    opp_temps_per_rollout=None if opp_temps_per_rollout is None else opp_temps_per_rollout[s:e],
                    rollout_depths=None if rollout_depths is None else rollout_depths[s:e],
                    quiesce_max=quiesce_max,
                    loop_tax=loop_tax,
                    root_snap=root_snap,
                    roll_g_idx=None if roll_g_idx is None else roll_g_idx[s:e],
                    use_leaf_ens=use_leaf_ens,
                    quiesce_v2=quiesce_v2,
                    td_leaf_lam=td_leaf_lam,
                    epistemic_lcb_c=epistemic_lcb_c,
                )
            return out

        M = M_total
        if base_slot + M > self._reserved_cap:
            raise RuntimeError(
                f"tree buffer too small ({self._reserved_cap} < {base_slot + M}); "
                "must pre-reserve BEFORE tree_root/tree_root_belief"
            )
        buf_a = np.arange(base_slot, base_slot + M, dtype=np.int32)

        vals = np.zeros((M,), dtype=np.float64)
        alive = np.ones((M,), dtype=bool)
        sides_t = sides.astype(np.int64)  # 0=P1, 1=P2
        target_d = rollout_depths.astype(np.int64) if rollout_depths is not None else np.full((M,), max(1, int(depth)), dtype=np.int64)
        max_base_d = int(target_d.max())
        q_ext = max(0, int(quiesce_max))
        max_steps = max_base_d + q_ext
        use_loop = (loop_tax > 0.0) and (root_snap is not None) and (roll_g_idx is not None)
        left_matchup = (a_me >= 4).copy() if use_loop else None
        prev_alive_tot = np.full((M,), 12, dtype=np.int32) if q_ext > 0 else None
        prev_st_tot = np.zeros((M,), dtype=np.int32) if (q_ext > 0 and quiesce_v2) else None
        use_td = float(td_leaf_lam) > 0.0
        td_lam = float(td_leaf_lam)
        td_num = np.zeros((M,), dtype=np.float64) if use_td else None
        td_den = np.zeros((M,), dtype=np.float64) if use_td else None

        # Turn 0: forced root actions (a_me, a_opp), optional CRN seeds -> fan out into distinct slots `buf_a`
        a1 = np.where(sides_t == 0, a_me, a_opp).astype(np.uint8)
        a2 = np.where(sides_t == 0, a_opp, a_me).astype(np.uint8)
        s0 = torch.from_numpy(step_seeds[:, 0].astype(np.int64)) if step_seeds is not None else _nonzero_seeds((M,), self.rng)
        obs = env.tree_step(
            torch.from_numpy(root_ids.astype(np.int32)),
            torch.from_numpy(buf_a),
            torch.from_numpy(a1),
            torch.from_numpy(a2),
            s0,
        )
        cur_buf = buf_a

        def _check_ended(obs_d, active_idx: np.ndarray) -> np.ndarray:
            ended = obs_d["ended"].numpy().astype(bool)
            if np.any(ended):
                out = obs_d["outcome"].numpy().astype(np.float64)  # P1 perspective: +1, -1, 0, (2=err->0)
                out = np.where(np.abs(out) <= 1.0, out, 0.0)
                s_act = sides_t[active_idx[ended]]
                vals[active_idx[ended]] = np.where(s_act == 0, out[ended], -out[ended])
                alive[active_idx[ended]] = False
            return ended

        active_idx = np.arange(M, dtype=np.int64)
        _check_ended(obs, active_idx)
        cur_obs = obs

        # Collect finished non-terminal leaves cleanly across variable depths & quiescence steps
        leaf_g_list: list[np.ndarray] = []
        leaf_ids_list: list[torch.Tensor] = []
        leaf_flt_list: list[torch.Tensor] = []
        leaf_leg_list: list[torch.Tensor] = []
        leaf_opp_ids_list: list[torch.Tensor] = []
        leaf_opp_flt_list: list[torch.Tensor] = []
        leaf_opp_leg_list: list[torch.Tensor] = []
        direct_leaf: tuple | None = None
        need_dual = bool(dual_pov_leaf or epistemic_lcb_c > 0.0 or (use_leaf_ens and self.leaf_runner is None))

        def _harvest_leaves(obs_d, act_idx: np.ndarray, step_done: int) -> None:
            still_loc = np.flatnonzero(alive[act_idx])
            if len(still_loc) == 0:
                return
            still_glob = act_idx[still_loc]
            my_r_np = 2 * still_loc + sides_t[still_glob]
            # Track whether trajectory ever left the root active matchup (for loop_tax)
            if use_loop and left_matchup is not None:
                ids_m = obs_d["ids"][my_r_np].numpy()
                flt_m = obs_d["floats"][my_r_np].numpy()
                my_sp = ids_m[:, 0].astype(np.int32)
                opp_f_m = flt_m[:, 60:102].reshape(len(still_loc), 6, 7)
                opp_sp_m = ids_m[:, 36:42][np.arange(len(still_loc)), opp_f_m[:, :, 2].argmax(axis=1)].astype(np.int32)
                rg = roll_g_idx[still_glob]
                left_matchup[still_glob] |= (my_sp != root_snap["my_act_sp"][rg]) | (opp_sp_m != root_snap["opp_act_sp"][rg])

            # Check which trajectories reached their target depth (or quiescence ceiling)
            at_or_past = step_done >= target_d[still_glob]
            if not np.any(at_or_past):
                if q_ext > 0 and prev_alive_tot is not None:
                    flt_q = obs_d["floats"][my_r_np].numpy()
                    prev_alive_tot[still_glob] = np.rint((flt_q[:, 136 + 18] + flt_q[:, 136 + 19]) * 6.0).astype(np.int32)
                    if prev_st_tot is not None:
                        ids_q = obs_d["ids"][my_r_np].numpy()
                        opp_f_q = flt_q[:, 60:102].reshape(len(still_loc), 6, 7)
                        opp_st_q = ids_q[:, 42:48][np.arange(len(still_loc)), opp_f_q[:, :, 2].argmax(axis=1)]
                        prev_st_tot[still_glob] = (ids_q[:, 6] > 0).astype(np.int32) + (opp_st_q > 0).astype(np.int32)
                return

            stop_mask = at_or_past.copy()
            if q_ext > 0:
                flt_q = obs_d["floats"][my_r_np].numpy()
                cur_alive_tot = np.rint((flt_q[:, 136 + 18] + flt_q[:, 136 + 19]) * 6.0).astype(np.int32)
                cur_st_tot = None
                if prev_st_tot is not None:
                    ids_q = obs_d["ids"][my_r_np].numpy()
                    opp_f_q = flt_q[:, 60:102].reshape(len(still_loc), 6, 7)
                    opp_act_s = opp_f_q[:, :, 2].argmax(axis=1)
                    ar_q = np.arange(len(still_loc))
                    opp_st_q = ids_q[:, 42:48][ar_q, opp_act_s]
                    cur_st_tot = (ids_q[:, 6] > 0).astype(np.int32) + (opp_st_q > 0).astype(np.int32)
                # Volatile if: forced switch, recent faint, >35% hit (+ in quiesce_v2: fresh status or <20% HP standoff)
                can_ext = at_or_past & (step_done < target_d[still_glob] + q_ext)
                if np.any(can_ext):
                    op_r_np = 2 * still_loc + (1 - sides_t[still_glob])
                    fr_m = obs_d["forced"][my_r_np].numpy().astype(bool)
                    fr_o = obs_d["forced"][op_r_np].numpy().astype(bool)
                    big_hit = (flt_q[:, 102 + 4] < -0.35) | (flt_q[:, 102 + 21] < -0.35)
                    just_fnt = (cur_alive_tot < prev_alive_tot[still_glob]) if prev_alive_tot is not None else np.zeros(len(still_loc), dtype=bool)
                    volatile = fr_m | fr_o | big_hit | just_fnt
                    if quiesce_v2 and cur_st_tot is not None:
                        fresh_st = cur_st_tot > prev_st_tot[still_glob]
                        my_act_hp = flt_q[:, 0]
                        opp_act_hp = opp_f_q[ar_q, opp_act_s, 1]
                        low_hp = ((my_act_hp > 1e-4) & (my_act_hp < 0.20)) | ((opp_act_hp > 1e-4) & (opp_act_hp < 0.20))
                        volatile = volatile | fresh_st | low_hp
                    stop_mask = at_or_past & (~(can_ext & volatile))
                if prev_alive_tot is not None:
                    prev_alive_tot[still_glob] = cur_alive_tot
                if prev_st_tot is not None and cur_st_tot is not None:
                    prev_st_tot[still_glob] = cur_st_tot

            if np.any(stop_mask):
                nonlocal direct_leaf
                st_sub = np.flatnonzero(stop_mask)
                st_loc = still_loc[st_sub]
                st_glob = still_glob[st_sub]
                alive[st_glob] = False
                my_r_t = torch.from_numpy((2 * st_loc + sides_t[st_glob]).astype(np.int64))
                op_r_t = torch.from_numpy((2 * st_loc + (1 - sides_t[st_glob])).astype(np.int64)) if need_dual else None
                # Zero-copy fast path: when ALL remaining trajectories finish on this step (100% of fixed-depth
                # rollouts and D2 trees!), skip .clone() + torch.cat completely since obs_d won't be overwritten!
                if not leaf_g_list and direct_leaf is None and not np.any(alive):
                    direct_leaf = (st_glob, my_r_t, op_r_t, obs_d)
                else:
                    leaf_g_list.append(st_glob)
                    leaf_ids_list.append(obs_d["ids"][my_r_t].clone())
                    leaf_flt_list.append(obs_d["floats"][my_r_t].clone())
                    leaf_leg_list.append(obs_d["legal"][my_r_t].clone())
                    if need_dual and op_r_t is not None:
                        leaf_opp_ids_list.append(obs_d["ids"][op_r_t].clone())
                        leaf_opp_flt_list.append(obs_d["floats"][op_r_t].clone())
                        leaf_opp_leg_list.append(obs_d["legal"][op_r_t].clone())

        # Harvest depth-1 leaves (or record step-1 tracking)
        _harvest_leaves(cur_obs, active_idx, step_done=1)

        # Turns 1..max_steps-1: sample both nets on remaining alive rollouts
        for _step in range(1, max_steps):
            sub_local = np.flatnonzero(alive[active_idx])
            if len(sub_local) == 0:
                break
            sub_global = active_idx[sub_local]
            K = len(sub_local)
            r1 = 2 * sub_local
            r2 = 2 * sub_local + 1
            rows_both = np.empty(2 * K, dtype=np.int64)
            rows_both[0::2] = r1
            rows_both[1::2] = r2

            valid_b = cur_obs["valid"][rows_both].numpy().astype(bool)
            forced_b = cur_obs["forced"][rows_both].numpy().astype(bool)
            need = valid_b & (~forced_b)

            act_both = np.zeros(2 * K, dtype=np.uint8)
            if np.any(need):
                need_pos = np.flatnonzero(need)
                need_rows = rows_both[need_pos]
                inv_temps = None
                if opp_temps_per_rollout is not None or opp_rollout_temp != 1.0:
                    inv_temps = np.ones(len(need_pos), dtype=np.float32)
                    roll_g = sub_global[need_pos >> 1]
                    is_opp = (need_pos & 1) != sides_t[roll_g]
                    if np.any(is_opp):
                        if opp_temps_per_rollout is not None:
                            inv_temps[is_opp] = 1.0 / np.maximum(opp_temps_per_rollout[roll_g[is_opp]], 1e-3)
                        else:
                            inv_temps[is_opp] = 1.0 / max(float(opp_rollout_temp), 1e-3)
                # GPU-native masked softmax + multinomial sampling (36x less D2H PCIe traffic!)
                sampled_act, v_int_f32 = self.runner.sample_actions(
                    cur_obs["ids"], cur_obs["floats"], cur_obs["legal"],
                    rows=need_rows, inv_temps=inv_temps, need_values=use_td,
                )
                act_both[need_pos] = sampled_act
                if use_td and v_int_f32 is not None:
                    v_int = v_int_f32.astype(np.float64)
                    roll_g_all = sub_global[need_pos >> 1]
                    is_mine = (need_pos & 1) == sides_t[roll_g_all]
                    if np.any(is_mine):
                        mg = roll_g_all[is_mine]
                        td_num[mg] = td_lam * td_num[mg] + v_int[is_mine]
                        td_den[mg] = td_lam * td_den[mg] + 1.0

            if step_seeds is not None and _step < step_seeds.shape[1]:
                s_k = torch.from_numpy(step_seeds[sub_global, _step].astype(np.int64))
            else:
                s_k = _nonzero_seeds((K,), self.rng)
            # In-place stepping on Turns 1..D-1: every active rollout owns a unique slot -> ZERO copyGame!
            step_slots = cur_buf[sub_local].copy()
            step_slots_t = torch.from_numpy(step_slots)
            cur_obs = env.tree_step(
                step_slots_t,
                step_slots_t,
                torch.from_numpy(act_both[0::2]),
                torch.from_numpy(act_both[1::2]),
                s_k,
            )
            cur_buf = step_slots
            active_idx = sub_global
            _check_ended(cur_obs, active_idx)
            _harvest_leaves(cur_obs, active_idx, step_done=_step + 1)

        # Single batched GPU leaf evaluation for ALL harvested non-terminal leaves
        if direct_leaf is not None or leaf_g_list:
            if direct_leaf is not None:
                ev_g, my_r_t, op_r_t, obs_f = direct_leaf
                v_me = self.runner.value(obs_f["ids"], obs_f["floats"], obs_f["legal"], rows=my_r_t).numpy()
                if use_leaf_ens and self.leaf_runner is not None:
                    v_alt = self.leaf_runner.value(obs_f["ids"], obs_f["floats"], obs_f["legal"], rows=my_r_t).numpy()
                    v_leaf = 0.5 * (v_me + v_alt)
                elif need_dual and op_r_t is not None:
                    v_opp = self.runner.value(obs_f["ids"], obs_f["floats"], obs_f["legal"], rows=op_r_t).numpy()
                    v_leaf = 0.5 * (v_me - v_opp)
                    if epistemic_lcb_c > 0.0:
                        v_leaf = v_leaf - float(epistemic_lcb_c) * np.abs(v_me + v_opp)
                else:
                    v_leaf = v_me
                ev_ids = obs_f["ids"][my_r_t] if (use_loop and left_matchup is not None) else None
                ev_flt = obs_f["floats"][my_r_t] if (use_loop and left_matchup is not None) else None
            else:
                ev_g = np.concatenate(leaf_g_list)
                ev_ids = torch.cat(leaf_ids_list, dim=0)
                ev_flt = torch.cat(leaf_flt_list, dim=0)
                ev_leg = torch.cat(leaf_leg_list, dim=0)
                v_me = self.runner.value(ev_ids, ev_flt, ev_leg).numpy()
                if use_leaf_ens and self.leaf_runner is not None:
                    v_alt = self.leaf_runner.value(ev_ids, ev_flt, ev_leg).numpy()
                    v_leaf = 0.5 * (v_me + v_alt)
                elif need_dual:
                    op_ids = torch.cat(leaf_opp_ids_list, dim=0)
                    op_flt = torch.cat(leaf_opp_flt_list, dim=0)
                    op_leg = torch.cat(leaf_opp_leg_list, dim=0)
                    v_opp = self.runner.value(op_ids, op_flt, op_leg).numpy()
                    v_leaf = 0.5 * (v_me - v_opp)
                    if epistemic_lcb_c > 0.0:
                        # Zero-sum inconsistency |V_me + V_opp| flags OOD critic hallucinations -> pessimistic LCB!
                        v_leaf = v_leaf - float(epistemic_lcb_c) * np.abs(v_me + v_opp)
                else:
                    v_leaf = v_me

            # Free TD(lam) trajectory backup: geometric blend putting highest weight on final quiescent leaf
            if use_td and td_num is not None and td_den is not None:
                v_leaf = (td_lam * td_num[ev_g] + v_leaf) / (td_lam * td_den[ev_g] + 1.0)

            # Optional strictly-dominated same-matchup regression tax
            if use_loop and left_matchup is not None:
                snap_l = self._extract_board_snap(ev_ids.numpy(), ev_flt.numpy())
                rg = roll_g_idx[ev_g]
                same_pair = (snap_l["my_act_sp"] == root_snap["my_act_sp"][rg]) & (snap_l["opp_act_sp"] == root_snap["opp_act_sp"][rg])
                no_prog = (snap_l["opp_alive"] >= root_snap["opp_alive"][rg]) & (snap_l["opp_st_cnt"] <= root_snap["opp_st_cnt"][rg])
                own_loss = root_snap["own_hp_w"][rg] - snap_l["own_hp_w"]
                opp_loss = root_snap["opp_hp_w"][rg] - snap_l["opp_hp_w"]
                deficit = np.maximum(0.0, (own_loss - opp_loss) - 0.08)
                pen = np.where(left_matchup[ev_g] & same_pair & no_prog & (deficit > 0.0), np.minimum(0.15, float(loop_tax) * deficit), 0.0)
                v_leaf = v_leaf - pen

            vals[ev_g] = v_leaf
        return vals

    def search(
        self,
        env,
        obs_live: dict,
        rows: torch.Tensor,
        *,
        belief=None,
    ) -> tuple[torch.Tensor, dict]:
        """Choose actions [len(rows)] uint8 for live rows `rows` using `self.cfg.variant`.

        Automatically enables Zig `skip_tree_damage` for current-position 1M models (`oak_nano`/`oak_perceiver`)
        and wave-chunks large batches (`G * budget > max_rollouts`) so 100x-200x budgets run in < 1.5 GB RAM.
        """
        cfg = self.cfg
        if self.runner.compact_268:
            if not (hasattr(env, "set_tree_compact_f16") and env.set_tree_compact_f16(True)):
                if hasattr(env, "set_skip_tree_damage"):
                    env.set_skip_tree_damage(True)

        rows_np = rows.cpu().numpy().astype(np.int64)
        N_all = len(rows_np)
        if N_all == 0:
            return torch.zeros((0,), dtype=torch.uint8), {"searched": 0, "solved_1v1": 0}

        legal_live = obs_live["legal"][rows].numpy().astype(bool)
        forced_live = obs_live["forced"][rows].numpy().astype(bool)
        n_leg_live = legal_live.sum(axis=-1)
        out_act = np.zeros(N_all, dtype=np.uint8)

        # Immediately handle forced / single-legal-action rows
        triv = forced_live | (n_leg_live <= 1)
        if np.any(triv):
            out_act[triv] = legal_live[triv].argmax(axis=-1).astype(np.uint8)

        search_pos = np.flatnonzero(~triv)
        G = len(search_pos)
        if G == 0:
            return torch.from_numpy(out_act), {"searched": 0, "solved_1v1": 0}

        # Wave-chunk concurrent games so peak tree nodes stay <= cfg.max_rollouts (~65k)
        if cfg.variant in ("nano_d3_expectimax_10k", "nano_d3_epistemic_10k"):
            per_g_est = max(1, int(cfg.worlds) * min(12, int(cfg.support_max_k) * int(cfg.foe_support_max_k)) * (int(cfg.d2_k) ** 2) * 6)
        elif cfg.variant == "nano_d2_expectimax_16k":
            per_g_est = max(1, int(cfg.worlds) * min(18, int(cfg.support_max_k) * int(cfg.foe_support_max_k)) * max(1, int(cfg.crn_rolls)) * (int(cfg.d2_k) ** 2))
        elif cfg.variant in ("puct_antidet", "puct_nash_pool"):
            per_g_est = max(1, int(cfg.puct_wave))
        elif cfg.sh_stages >= 2:
            per_g_est = max(1, int(cfg.budget) // int(cfg.sh_stages), int(cfg.stage2_budget))
        else:
            per_g_est = max(1, int(cfg.budget))
        max_r = max(1024, int(cfg.max_rollouts))
        wave_g = max(1, max_r // per_g_est)
        if G > wave_g:
            import time as _time
            tot_searched = 0
            tot_1v1 = 0
            t_w0 = _time.perf_counter()
            t_last = t_w0
            ge_last = 0
            rows_last = self.runner.eval_rows
            n_waves = (G + wave_g - 1) // wave_g
            for wi, gs in enumerate(range(0, G, wave_g), start=1):
                ge = min(G, gs + wave_g)
                sub_pos = search_pos[gs:ge]
                sub_acts, sub_st = self._search_wave(env, obs_live, rows_np[sub_pos], legal_live[sub_pos], belief=belief)
                out_act[sub_pos] = sub_acts
                tot_searched += int(sub_st["searched"])
                tot_1v1 += int(sub_st["solved_1v1"])
                now = _time.perf_counter()
                if (now - t_last) >= 10.0 and wi < n_waves:
                    dt_int = now - t_last
                    d_dec = max(ge - ge_last, 1)
                    d_rows = self.runner.eval_rows - rows_last
                    print(
                        f"      wave {wi:3d}/{n_waves} ({ge}/{G} dec) | "
                        f"{1000.0 * dt_int / d_dec:6.1f} ms/dec | "
                        f"{d_rows / max(dt_int, 1e-6) / 1e3:6.1f}k evals/s | {now - t_w0:.1f}s",
                        flush=True,
                    )
                    t_last = now
                    ge_last = ge
                    rows_last = self.runner.eval_rows
            return torch.from_numpy(out_act), {"searched": tot_searched, "solved_1v1": tot_1v1}

        wave_acts, wave_st = self._search_wave(env, obs_live, rows_np[search_pos], legal_live[search_pos], belief=belief)
        out_act[search_pos] = wave_acts
        return torch.from_numpy(out_act), wave_st

    def _search_wave(
        self,
        env,
        obs_live: dict,
        s_rows: np.ndarray,
        leg_live_wave: np.ndarray,
        *,
        belief=None,
    ) -> tuple[np.ndarray, dict]:
        cfg = self.cfg
        G = len(s_rows)
        out_wave = np.zeros(G, dtype=np.uint8)
        s_games = s_rows >> 1
        s_sides = s_rows & 1
        A = max(1, int(cfg.own_types))
        B = max(1, int(cfg.worlds))
        if A > 1 and not cfg.use_belief:
            raise ValueError("own_types > 1 requires use_belief=True and a BatchedBeliefTracker(track_own=True)")
        W_tot = A * B
        N_roots = G * W_tot
        # Pre-reserve enough tree slots for ALL roots + in-place rollout/tree buffers BEFORE tree_root!
        if cfg.variant == "support_cfr1p":
            est_M = G * B * 81 * max(1, int(cfg.crn_rolls))
            self._ensure_tree(env, N_roots + min(est_M, self.MAX_ROLLOUT_CHUNK) + 256)
        elif cfg.variant in ("nano_d3_expectimax_10k", "nano_d3_epistemic_10k"):
            est_d1 = G * B * min(81, int(cfg.support_max_k) * int(cfg.foe_support_max_k))
            est_d2 = est_d1 * (int(cfg.d2_k) ** 2)
            est_d3 = min(est_d2 * 6, self.MAX_ROLLOUT_CHUNK)
            self._ensure_tree(env, N_roots + est_d1 + est_d2 + est_d3 + 256)
        elif cfg.variant == "nano_d2_expectimax_16k":
            est_d1 = G * B * min(81, int(cfg.support_max_k) * int(cfg.foe_support_max_k)) * max(1, int(cfg.crn_rolls))
            est_d2 = min(est_d1 * (int(cfg.d2_k) ** 2), self.MAX_ROLLOUT_CHUNK)
            self._ensure_tree(env, N_roots + est_d1 + est_d2 + 256)
        elif cfg.variant == "nano_d1_sub_d3_10k":
            est_d1 = G * B * min(81, int(cfg.support_max_k) * int(cfg.foe_support_max_k))
            est_r = min(G * max(12, int(cfg.budget)), self.MAX_ROLLOUT_CHUNK)
            self._ensure_tree(env, N_roots + est_d1 + est_r + 256)
        elif cfg.variant in ("puct_antidet", "puct_nash_pool"):
            est_M = G * max(1, int(cfg.puct_wave))
            self._ensure_tree(env, N_roots + min(est_M, self.MAX_ROLLOUT_CHUNK) + 256)
        elif cfg.selective_top_k > 0:
            est_M = max(G * B * 81 * max(1, int(cfg.crn_rolls)), G * max(12, int(cfg.budget)))
            self._ensure_tree(env, N_roots + min(est_M, self.MAX_ROLLOUT_CHUNK) + 256)
        elif cfg.variant in ("vanilla_ataraxos", "vanilla_ataraxos_belief") or cfg.sh_stages >= 2:
            est_M = G * (max(12, int(cfg.budget), int(cfg.stage2_budget)) + 9)
            self._ensure_tree(env, N_roots + min(est_M, self.MAX_ROLLOUT_CHUNK) + 256)
        else:
            est_M = G * (max(8, int(cfg.budget) // max(1, int(cfg.rounds))) + 8)
            self._ensure_tree(env, N_roots + min(est_M, self.MAX_ROLLOUT_CHUNK) + 256)

        # 1. Create A x B determinized worlds per searching game strictly from searcher's POV
        root_ids = np.arange(N_roots, dtype=np.int32)
        det_games = np.repeat(s_games.astype(np.int32), W_tot)
        det_sides = np.repeat(s_sides.astype(np.uint8), W_tot)
        det_seeds = _nonzero_seeds((N_roots,), self.rng)
        w2_all_gw: np.ndarray | None = None
        if cfg.use_belief:
            if belief is None:
                raise RuntimeError("cfg.use_belief=True requires passing a BatchedBeliefTracker to search()")
            if self._bayes_bank is not None and A == 1:
                opp_sp_gb, opp_mv_gb, w2_all_gw = self._bayes_bank.get_worlds_and_weights(belief, obs_live, s_rows, self.rng)
            else:
                opp_sp_gb, opp_mv_gb = belief.sample_teams(obs_live, s_rows, target="opp", n_samples=B, rng=self.rng)
            # Share each opponent type B_b across all A own types (true A x B Bayesian product grid!)
            opp_sp_flat = np.broadcast_to(opp_sp_gb[:, None, :, :], (G, A, B, 6)).reshape(N_roots, 6).copy()
            opp_mv_flat = np.broadcast_to(opp_mv_gb[:, None, :, :, :], (G, A, B, 6, 4)).reshape(N_roots, 6, 4).copy()
            if A > 1:
                own_sp_alt, own_mv_alt = belief.sample_teams(obs_live, s_rows, target="own", n_samples=A - 1, rng=self.rng)
                own_ov_gab = np.zeros((G, A, B), dtype=np.uint8)
                own_ov_gab[:, 1:, :] = 1
                own_sp_gab = np.zeros((G, A, B, 6), dtype=np.uint16)
                own_mv_gab = np.zeros((G, A, B, 6, 4), dtype=np.uint16)
                # Share each own type A_a (a >= 1) across all B opponent types
                own_sp_gab[:, 1:, :, :] = own_sp_alt[:, :, None, :]
                own_mv_gab[:, 1:, :, :, :] = own_mv_alt[:, :, None, :, :]
                root_obs = env.tree_root_belief(
                    torch.from_numpy(root_ids),
                    torch.from_numpy(det_games),
                    det_seeds,
                    torch.from_numpy(det_sides),
                    torch.from_numpy(opp_sp_flat),
                    torch.from_numpy(opp_mv_flat),
                    torch.from_numpy(own_ov_gab.reshape(N_roots)),
                    torch.from_numpy(own_sp_gab.reshape(N_roots, 6)),
                    torch.from_numpy(own_mv_gab.reshape(N_roots, 6, 4)),
                )
            else:
                root_obs = env.tree_root_belief(
                    torch.from_numpy(root_ids),
                    torch.from_numpy(det_games),
                    det_seeds,
                    torch.from_numpy(det_sides),
                    torch.from_numpy(opp_sp_flat),
                    torch.from_numpy(opp_mv_flat),
                )
        else:
            root_obs = env.tree_root(
                torch.from_numpy(root_ids),
                torch.from_numpy(det_games),
                det_seeds,
                torch.from_numpy(det_sides),
            )

        # 2. Optional exact 1v1 Zig Nash root solver on real team A0's worlds (0 GPU rollouts, zero-leak!)
        solved_1v1_cnt = 0
        still_mask = np.ones(G, dtype=bool)
        root_ids_gab_all = root_ids.reshape(G, A, B)
        if cfg.solve_1v1_budget > 0:
            a0_ids = root_ids_gab_all[:, 0, :].reshape(-1)
            a0_sides = np.repeat(s_sides.astype(np.uint8), B)
            sol_ok, _, sol_pol, _ = env.solve_1v1_nodes(
                torch.from_numpy(a0_ids.copy()),
                torch.from_numpy(a0_sides),
                _nonzero_seeds((G * B,), self.rng),
                node_budget=cfg.solve_1v1_budget,
            )
            sol_ok_g = sol_ok.numpy().reshape(G, B)
            sol_pol_g = sol_pol.numpy().reshape(G, B, 9)
            any_sol = sol_ok_g.any(axis=1)
            if np.any(any_sol):
                for gi in np.flatnonzero(any_sol):
                    wm = sol_ok_g[gi]
                    if w2_all_gw is not None and cfg.bayes_v2:
                        ww = w2_all_gw[gi, wm]
                        ws = float(ww.sum())
                        if ws > 1e-12:
                            p_avg = (sol_pol_g[gi, wm] * (ww / ws)[:, None]).sum(axis=0, keepdims=True)
                        else:
                            p_avg = sol_pol_g[gi, wm].mean(axis=0, keepdims=True)
                    else:
                        p_avg = sol_pol_g[gi, wm].mean(axis=0, keepdims=True)
                    leg_g = leg_live_wave[gi : gi + 1]
                    out_wave[gi] = select_root_action(
                        p_avg, leg_g, self.rng, clip_k=cfg.clip_k, temp=cfg.sample_temp
                    )[0]
                    still_mask[gi] = False
                    solved_1v1_cnt += 1

        rem_g = np.flatnonzero(still_mask)
        if len(rem_g) == 0:
            return out_wave, {"searched": 0, "solved_1v1": solved_1v1_cnt}

        # Filter down to games still needing neural search
        G_r = len(rem_g)
        root_ids_gab = root_ids_gab_all[rem_g]        # [G_r, A, B]
        root_ids_gw = root_ids_gab[:, 0, :]           # [G_r, B] (for A=1 solvers)
        sides_r = s_sides[rem_g]                      # [G_r]
        s_rows_r = s_rows[rem_g]                      # [G_r]

        # 3. Evaluate root priors pi1_A [G_r, A, 9] and pi2_B [G_r, B, 9]
        t_rows_r = torch.from_numpy(s_rows_r)
        lg1_0 = self.runner.policy(obs_live["ids"][t_rows_r], obs_live["floats"][t_rows_r], obs_live["legal"][t_rows_r]).numpy()
        leg1_0 = obs_live["legal"][t_rows_r].numpy().astype(bool)  # [G_r, 9]
        pi1_0 = _softmax_np(lg1_0, leg1_0)                         # [G_r, 9]

        if A > 1:
            leg1_A = np.zeros((G_r, A, 9), dtype=bool)
            pi1_A = np.zeros((G_r, A, 9), dtype=np.float64)
            leg1_A[:, 0, :] = leg1_0
            pi1_A[:, 0, :] = pi1_0
            # Own types A1..A_{A-1} read from root_obs at world (a, 0) on searcher's own side
            alt_world_flat = root_ids_gab[:, 1:, 0].reshape(-1)
            alt_sides_flat = np.repeat(sides_r, A - 1)
            alt_rows_flat = 2 * alt_world_flat + alt_sides_flat
            alt_leg_raw = root_obs["legal"][alt_rows_flat].numpy().astype(bool)
            alt_leg = alt_leg_raw.copy()
            no_alt = alt_leg.sum(axis=-1) == 0
            if np.any(no_alt):
                alt_leg[no_alt, 0] = True
            lg1_alt = self.runner.policy(
                root_obs["ids"], root_obs["floats"], root_obs["legal"], rows=alt_rows_flat,
            ).numpy()
            pi1_alt = _softmax_np(lg1_alt, alt_leg)
            leg1_A[:, 1:, :] = alt_leg.reshape(G_r, A - 1, 9)
            pi1_A[:, 1:, :] = pi1_alt.reshape(G_r, A - 1, 9)
        else:
            leg1_A = leg1_0[:, None, :]
            pi1_A = pi1_0[:, None, :]

        # Opponent root observations inside `root_obs` (at world (0, b): identical across a=0..A-1!)
        foe_world_flat = root_ids_gab[:, 0, :].reshape(-1)
        foe_sides_flat = np.repeat(1 - sides_r, B)
        foe_rows_flat = 2 * foe_world_flat + foe_sides_flat
        foe_valid = root_obs["valid"][foe_rows_flat].numpy().astype(bool)
        foe_forced = root_obs["forced"][foe_rows_flat].numpy().astype(bool)
        foe_leg_raw = root_obs["legal"][foe_rows_flat].numpy().astype(bool)
        # If foe has no active decision (e.g. waiting during forceSwitch), give 1 dummy legal slot 0
        foe_leg = foe_leg_raw.copy()
        no_foe = (~foe_valid) | (foe_leg.sum(axis=-1) == 0)
        if np.any(no_foe):
            foe_leg[no_foe] = False
            foe_leg[no_foe, 0] = True
        need_foe = foe_valid & (~foe_forced) & (foe_leg_raw.sum(axis=-1) > 1)
        pi2_flat = foe_leg.astype(np.float64) / np.maximum(foe_leg.sum(axis=-1, keepdims=True), 1.0)
        if np.any(need_foe):
            nf_idx = np.flatnonzero(need_foe)
            nf_rows = foe_rows_flat[nf_idx]
            lg2 = self.runner.policy(root_obs["ids"], root_obs["floats"], root_obs["legal"], rows=nf_rows).numpy()
            pi2_flat[nf_idx] = _softmax_np(lg2, foe_leg[nf_idx])
        leg2 = foe_leg.reshape(G_r, B, 9)
        pi2 = pi2_flat.reshape(G_r, B, 9)
        w2_r = w2_all_gw[rem_g] if w2_all_gw is not None else None
        if self._bayes_bank is not None:
            self._bayes_bank.record_turn_priors(s_rows_r, root_obs, root_ids_gw, sides_r, pi2)

        # 4. Dispatch to variant solver
        if cfg.variant in ("vanilla_ataraxos", "vanilla_ataraxos_belief"):
            p_final = self._run_vanilla(env, root_ids_gw, sides_r, leg1_0, pi1_0, leg2, pi2, base_slot=N_roots)
        elif cfg.variant in ("nano_d3_expectimax_10k", "nano_d3_epistemic_10k"):
            own_mv_ids = obs_live["ids"][t_rows_r, 12:16].numpy()
            p_final = self._run_d3_parallel_expectimax(
                env, root_ids_gw, sides_r, leg1_0, pi1_0, leg2, pi2, own_mv_ids,
                world_weights=w2_r, base_slot=N_roots,
            )
        elif cfg.variant == "nano_d2_expectimax_16k":
            own_mv_ids = obs_live["ids"][t_rows_r, 12:16].numpy()
            p_final = self._run_d2_parallel_tree(
                env, root_ids_gw, sides_r, leg1_0, pi1_0, leg2, pi2, own_mv_ids,
                world_weights=w2_r, base_slot=N_roots,
            )
        elif cfg.variant == "nano_d1_sub_d3_10k":
            own_mv_ids = obs_live["ids"][t_rows_r, 12:16].numpy()
            p_final = self._run_d1_parallel_rollout(
                env, root_ids_gw, sides_r, leg1_0, pi1_0, leg2, pi2, own_mv_ids,
                world_weights=w2_r, base_slot=N_roots,
            )
        elif cfg.variant in ("puct_antidet", "puct_nash_pool"):
            own_mv_ids = obs_live["ids"][t_rows_r, 12:16].numpy()
            p_final = self._run_puct(
                env, root_ids_gw, sides_r, leg1_0, pi1_0, leg2, pi2, own_mv_ids,
                world_weights=w2_r, base_slot=N_roots,
            )
        elif cfg.selective_top_k > 0:
            own_mv_ids = obs_live["ids"][t_rows_r, 12:16].numpy()
            p_final = self._run_selective_deepen(
                env, root_ids_gw, sides_r, leg1_0, pi1_0, leg2, pi2, own_mv_ids, base_slot=N_roots,
            )
        elif cfg.sh_stages >= 2:
            own_mv_ids = obs_live["ids"][t_rows_r, 12:16].numpy()
            q_net = (
                self.runner.q_values(obs_live["ids"], obs_live["floats"], obs_live["legal"], rows=t_rows_r).numpy()
                if cfg.q_shrink_kappa > 0.0
                else None
            )
            ids_r_np = obs_live["ids"][t_rows_r].numpy()
            flt_r_np = obs_live["floats"][t_rows_r].numpy()
            root_snap = self._extract_board_snap(ids_r_np, flt_r_np) if cfg.loop_tax > 0.0 else None
            n_rev_opp = (ids_r_np[:, 36:42] > 0).sum(axis=1) if cfg.adapt_wd else None
            info_pen = (
                self._compute_info_hide_penalty(
                    belief, ids_r_np, flt_r_np, s_rows_r, leg1_0, phase_aware=cfg.info_hide_phase,
                )
                if (cfg.info_hide_lam > 0.0 and belief is not None and belief.h_own is not None)
                else None
            )
            p_final = self._run_ataraxos_sh_crn(
                env, root_ids_gw, sides_r, leg1_0, pi1_0, leg2, pi2, own_mv_ids,
                q_net=q_net, world_weights=w2_r, root_snap=root_snap,
                n_rev_opp=n_rev_opp, info_pen=info_pen, base_slot=N_roots,
            )
        elif cfg.variant == "support_cfr1p":
            own_mv_ids = obs_live["ids"][t_rows_r, 12:16].numpy()
            p_final = self._run_support_cfr1p(env, root_ids_gw, sides_r, leg1_0, pi1_0, leg2, pi2, own_mv_ids, base_slot=N_roots)
        else:
            own_mv_ids = obs_live["ids"][t_rows_r, 12:16].numpy() if (A == 1 and (cfg.support_thresh > 0.0 or cfg.tactical_seed)) else None
            p_final = self._run_matrix_rounds(
                env, root_ids_gab, sides_r, leg1_A, pi1_A, leg2, pi2, own_mv_ids=own_mv_ids, base_slot=N_roots,
            )

        acts_r = select_root_action(p_final, leg1_0, self.rng, clip_k=cfg.clip_k, temp=cfg.sample_temp)
        out_wave[rem_g] = acts_r
        return out_wave, {"searched": G_r, "solved_1v1": solved_1v1_cnt}

    # --- Variant 1: Vanilla Ataraxos paper rollout search (vectorized cell allocation) ---
    def _run_vanilla(self, env, root_ids_gw, sides_r, leg1, pi1, leg2, pi2, *, base_slot: int) -> np.ndarray:
        cfg = self.cfg
        G_r, W = root_ids_gw.shape
        budget = max(9, int(cfg.budget))
        g_list, i_list, w_list = [], [], []
        for g in range(G_r):
            leg_i = np.flatnonzero(leg1[g])
            n_i = len(leg_i)
            per_i = max(1, budget // n_i)
            n_tot = n_i * per_i
            g_list.append(np.full(n_tot, g, dtype=np.int64))
            i_list.append(np.repeat(leg_i, per_i))
            w_list.append(np.tile(np.arange(per_i, dtype=np.int64) % W, n_i))
        g_arr = np.concatenate(g_list)
        i_arr = np.concatenate(i_list)
        w_arr = np.concatenate(w_list)
        r_parents = root_ids_gw[g_arr, w_arr].astype(np.int32)
        r_sides = sides_r[g_arr].astype(np.int64)
        # Vectorized opponent action sampling from pi2[g_arr, w_arr]
        cdf2 = np.cumsum(pi2[g_arr, w_arr], axis=-1)
        cdf2[:, -1] = 1.0
        u2 = self.rng.random((len(g_arr), 1))
        j_arr = (u2 > cdf2).sum(axis=-1).clip(0, 8).astype(np.uint8)

        vals = self._rollout_from_cells(
            env, r_parents, r_sides, i_arr.astype(np.uint8), j_arr,
            depth=cfg.depth, base_slot=base_slot,
        )
        tot = np.zeros((G_r, 9), dtype=np.float64)
        cnt = np.zeros((G_r, 9), dtype=np.float64)
        np.add.at(tot, (g_arr, i_arr), vals)
        np.add.at(cnt, (g_arr, i_arr), 1.0)
        q1 = np.where(cnt > 0, tot / np.maximum(cnt, 1.0), 0.0)
        m1, lam1 = combined_magnet_logp(pi1, leg1, alpha=cfg.alpha, beta=cfg.beta, magnet_kind=cfg.magnet_kind)
        return _softmax_np(m1 + q1 / lam1, leg1)

    def _build_own_support(self, leg1: np.ndarray, pi1: np.ndarray, own_mv_ids: np.ndarray | None) -> np.ndarray:
        """Top-K own support pruning (`pi1 >= support_thresh`, min 2, max `support_max_k`) + Gen 1 tactical seeding."""
        cfg = self.cfg
        if cfg.support_thresh <= 0.0 and cfg.support_max_k >= 9:
            return leg1.copy()
        G_r = leg1.shape[0]
        supp1 = np.zeros_like(leg1)
        for g in range(G_r):
            order = np.argsort(np.where(leg1[g], pi1[g], -1.0))[::-1]
            kept: list[int] = []
            for idx in order:
                if not leg1[g, idx]:
                    continue
                if len(kept) < 2 or (len(kept) < cfg.support_max_k and pi1[g, idx] >= cfg.support_thresh):
                    kept.append(int(idx))
            if cfg.tactical_seed and own_mv_ids is not None and self._tactical_ids:
                for slot in range(4):
                    if leg1[g, slot] and int(own_mv_ids[g, slot]) in self._tactical_ids and slot not in kept:
                        kept.append(slot)
            supp1[g, kept] = True
        return supp1

    @staticmethod
    def _compute_info_hide_penalty(
        belief,
        ids_r_np: np.ndarray,
        flt_r_np: np.ndarray,
        s_rows_r: np.ndarray,
        leg1: np.ndarray,
        *,
        phase_aware: bool = False,
    ) -> np.ndarray:
        """Compute per-action surprisal penalty `[G_r, 9]` for revealing hidden own moves/mons under opponent's belief."""
        from model import BOARD_FLOATS, DAMAGE_FLOATS, EXTRA_FLOATS, V12_FLOATS
        G_r = len(s_rows_r)
        pen = np.zeros((G_r, 9), dtype=np.float64)
        games = s_rows_r >> 1
        g_t = torch.from_numpy(games).to(belief.device)
        sp_p, mv_p = belief.model.marginals(belief.h_own[g_t])
        sp_np = sp_p.cpu().numpy().astype(np.float64)   # [G_r, S]
        mv_np = mv_p.cpu().numpy().astype(np.float64)   # [G_r, S, M]
        v12_off = BOARD_FLOATS + DAMAGE_FLOATS + EXTRA_FLOATS
        v12_f = flt_r_np[:, v12_off : v12_off + V12_FLOATS]
        own_rev_mon = v12_f[:, 0:6] > 0.5               # [G_r, 6]
        own_rev_mv = v12_f[:, 6:30].reshape(G_r, 6, 4) > 0.5
        own_sp = ids_r_np[:, 0:6]
        own_act_mv = ids_r_np[:, 12:16]
        own_alive = (flt_r_np[:, 0:60:10] > 1e-4).sum(axis=1)
        rm_sp_to_b = belief.rm_sp_to_belief
        rm_mv_to_b = belief.rm_mv_to_belief
        for g in range(G_r):
            phase_scale = 1.0
            if phase_aware:
                if int(own_alive[g]) <= 2:
                    continue
                n_unrev = max(0, 6 - int(own_rev_mon[g].sum()))
                phase_scale = min(1.0, float(n_unrev) / 4.0)
                if phase_scale <= 0.0:
                    continue
            act_sid = int(own_sp[g, 0])
            act_bsi = int(rm_sp_to_b[act_sid]) if 0 < act_sid < len(rm_sp_to_b) else -1
            # Moves 0..3: penalize revealing an unrevealed move proportional to -log P_opp(move | active)
            if act_bsi >= 0:
                for j in range(4):
                    if leg1[g, j] and not own_rev_mv[g, 0, j]:
                        mid = int(own_act_mv[g, j])
                        bmi = int(rm_mv_to_b[mid]) if 0 < mid < len(rm_mv_to_b) else -1
                        if bmi >= 0:
                            p_m = max(float(mv_np[g, act_bsi, bmi]), 0.02)
                            pen[g, j] = phase_scale * min(-math.log(p_m), 4.0)
            # Switches 4..8 (bench slots 1..5): penalize revealing an unrevealed bench species
            for k in range(5):
                slot = 1 + k
                if leg1[g, 4 + k] and not own_rev_mon[g, slot]:
                    sid = int(own_sp[g, slot])
                    bsi = int(rm_sp_to_b[sid]) if 0 < sid < len(rm_sp_to_b) else -1
                    if bsi >= 0:
                        p_s = max(float(sp_np[g, bsi]), 0.02)
                        pen[g, 4 + k] = phase_scale * min(-math.log(p_s), 4.0)
        return pen

    # --- Round-2/3/4 1D Ataraxos: Sequential Halving + CRN + Strategic Middlegame Upgrades ---
    def _run_ataraxos_sh_crn(
        self,
        env,
        root_ids_gw: np.ndarray,
        sides_r: np.ndarray,
        leg1: np.ndarray,
        pi1: np.ndarray,
        leg2: np.ndarray,
        pi2: np.ndarray,
        own_mv_ids: np.ndarray | None,
        *,
        q_net: np.ndarray | None = None,
        world_weights: np.ndarray | None = None,
        root_snap: dict[str, np.ndarray] | None = None,
        n_rev_opp: np.ndarray | None = None,
        info_pen: np.ndarray | None = None,
        base_slot: int,
    ) -> np.ndarray:
        """2-stage Sequential Halving + Common Random Numbers on 1D Ataraxos.

        Supports all Round-2/3/4 upgrades:
          - `@Spreek` 3-regime opponent mixture + cross-regime downside semideviation
          - Bayesian action-likelihood world weights (`world_weights`)
          - Quiescence extensions (`cfg.quiesce_max`), Loop regression tax (`cfg.loop_tax`)
          - Margin-based Stage-2 early-stopping & escalation (`cfg.margin_stop_z`, `stage2_budget`, `stage2_depth`)
          - Adaptive `W -> D` world-to-depth shift (`cfg.adapt_wd`), interior opponent temp diversity (`cfg.interior_opp_div`)
          - Surprise-weighted info-hiding tax (`cfg.info_hide_lam`), Double-Oracle 1-ply probe (`cfg.do_probe`)
          - Cross-architecture dual-model leaf value ensemble (`cfg.leaf_ensemble`)
        """
        cfg = self.cfg
        G_r, W = root_ids_gw.shape
        D = max(1, int(cfg.depth))
        budget = max(12, int(cfg.budget))
        supp1 = self._build_own_support(leg1, pi1, own_mv_ids)
        m1_full, lam1 = combined_magnet_logp(
            pi1, leg1, alpha=cfg.alpha, beta=cfg.beta, magnet_kind=cfg.magnet_kind,
            prior_temp=cfg.own_prior_temp,
        )
        m1, _ = combined_magnet_logp(
            pi1, supp1, alpha=cfg.alpha, beta=cfg.beta, magnet_kind=cfg.magnet_kind,
            prior_temp=cfg.own_prior_temp,
        )

        # Adaptive W -> D schedule per game (early: wide W=16, D=4; late >=5 opp revealed: focused W=6, deep D=6)
        if cfg.adapt_wd and n_rev_opp is not None:
            w_eff_g = np.where(n_rev_opp >= 5, min(W, 6), np.where(n_rev_opp >= 4, min(W, 10), W)).astype(np.int64)
            d_eff_g = np.where(n_rev_opp >= 5, D + 2, np.where(n_rev_opp >= 4, D + 1, D)).astype(np.int64)
        else:
            w_eff_g = np.full((G_r,), W, dtype=np.int64)
            d_eff_g = np.full((G_r,), D, dtype=np.int64)

        # Build 3 opponent root distributions if @Spreek regimes are active
        if cfg.spreek_regimes:
            n_reg = 3
            reg_w = np.array([0.50, 0.25, 0.25], dtype=np.float64)
            reg_roll_temps = np.array([1.0, 0.50, 1.20], dtype=np.float32)
            lp2 = np.where(leg2, np.log(np.maximum(pi2, 1e-30)), -1e9)
            pi2_sharp = _softmax_np(lp2 / 0.35, leg2)
            pi2_broad = _softmax_np(lp2 / 1.50, leg2)
            unif2 = leg2.astype(np.float64) / np.maximum(leg2.sum(axis=-1, keepdims=True), 1.0)
            pi2_broad = 0.95 * pi2_broad + 0.05 * unif2
            pi2_reg = np.stack([pi2, pi2_sharp, pi2_broad], axis=0)  # [3, G_r, W, 9]
        else:
            n_reg = 1
            reg_w = np.array([1.0], dtype=np.float64)
            reg_roll_temps = np.array([1.0], dtype=np.float32)
            pi2_reg = pi2[None, ...]                                 # [1, G_r, W, 9]

        tot_r = np.zeros((G_r, n_reg, 9), dtype=np.float64)
        cnt_r = np.zeros((G_r, n_reg, 9), dtype=np.float64)

        def _score_actions(active_mask: np.ndarray) -> np.ndarray:
            cnt_tot = cnt_r.sum(axis=1)                              # [G_r, 9]
            if cfg.spreek_regimes:
                q_reg = np.where(cnt_r > 0, tot_r / np.maximum(cnt_r, 1.0), 0.0)
                obs_w = np.where(cnt_r > 0, reg_w[None, :, None], 0.0)
                obs_w = obs_w / np.maximum(obs_w.sum(axis=1, keepdims=True), 1e-30)
                q_mean = (obs_w * q_reg).sum(axis=1)
                if cfg.spreek_regime_c > 0.0:
                    shortfall = np.maximum(0.0, q_mean[:, None, :] - q_reg)
                    semi_var = (obs_w * (shortfall * shortfall)).sum(axis=1)
                    semi_std = np.sqrt(semi_var + 1e-4) - 1e-2
                    q_eff = q_mean - float(cfg.spreek_regime_c) * semi_std
                else:
                    q_eff = q_mean
            else:
                q_eff = np.where(cnt_tot > 0, tot_r[:, 0, :] / np.maximum(cnt_tot, 1.0), 0.0)

            if q_net is not None and cfg.q_shrink_kappa > 0.0:
                kap = float(cfg.q_shrink_kappa)
                q_eff = (cnt_tot * q_eff + kap * q_net) / np.maximum(cnt_tot + kap, 1.0)
            if info_pen is not None and cfg.info_hide_lam > 0.0:
                q_eff = q_eff - float(cfg.info_hide_lam) * info_pen
            return np.where(active_mask, q_eff, -1e9)

        def _eval_stage(
            active_mask: np.ndarray,
            stage_budget: int,
            stage_seed_offset: int,
            *,
            stage_depth_override: int = 0,
            return_paired: bool = False,
        ):
            g_list, i_list, w_list, reg_list, t_list, d_list, int_t_list = [], [], [], [], [], [], []
            trial_g_list, trial_w_list, trial_reg_list = [], [], []
            trial_offsets = np.zeros(G_r, dtype=np.int64)
            trial_counts = np.zeros(G_r, dtype=np.int64)
            cur_trial_tot = 0
            for g in range(G_r):
                acts = np.flatnonzero(active_mask[g])
                k = len(acts)
                if k == 0:
                    continue
                n_trials = max(1, stage_budget // k)
                trial_offsets[g] = cur_trial_tot
                trial_counts[g] = n_trials
                cur_trial_tot += n_trials
                t_local = np.arange(n_trials, dtype=np.int64)
                w_use = int(w_eff_g[g])
                if cfg.bayes_v2 and world_weights is not None:
                    # Low-variance stratified posterior world allocation (focuses rollouts on plausible teams!)
                    wg = world_weights[g, :w_use].astype(np.float64)
                    wg = wg / max(float(wg.sum()), 1e-30)
                    cdf_w = np.cumsum(wg)
                    cdf_w[-1] = 1.0
                    u_off = ((stage_seed_offset + g) % 17) / (17.0 * float(n_trials))
                    u_w = (u_off + (t_local.astype(np.float64) + 0.5) / float(n_trials)) % 1.0
                    w_trials = np.searchsorted(cdf_w, u_w).clip(0, w_use - 1).astype(np.int64)
                else:
                    w_trials = (t_local + stage_seed_offset + g) % w_use
                if n_reg == 3:
                    reg_trials = np.where((t_local & 3) < 2, 0, np.where((t_local & 3) == 2, 1, 2))
                else:
                    reg_trials = np.zeros(n_trials, dtype=np.int64)
                trial_g_list.append(np.full(n_trials, g, dtype=np.int64))
                trial_w_list.append(w_trials)
                trial_reg_list.append(reg_trials)

                n_tot = k * n_trials
                g_list.append(np.full(n_tot, g, dtype=np.int64))
                i_list.append(np.repeat(acts, n_trials))
                w_list.append(np.tile(w_trials, k))
                reg_list.append(np.tile(reg_trials, k))
                t_list.append(np.tile(t_local + trial_offsets[g], k))
                d_g = stage_depth_override if stage_depth_override > 0 else int(d_eff_g[g])
                d_list.append(np.full(n_tot, d_g, dtype=np.int64))
                if cfg.interior_opp_div and not cfg.spreek_regimes:
                    # Paired 2:1:1 interior opponent rollout temperatures (1.0, 0.45 sharp, 1.40 noisy)
                    it_tr = np.where((t_local & 3) < 2, 1.0, np.where((t_local & 3) == 2, 0.45, 1.40)).astype(np.float32)
                    int_t_list.append(np.tile(it_tr, k))

            if not g_list:
                return None
            tr_g = np.concatenate(trial_g_list)
            tr_w = np.concatenate(trial_w_list)
            tr_reg = np.concatenate(trial_reg_list)
            d_arr = np.concatenate(d_list)
            max_d_stage = int(d_arr.max())
            p2_tr = pi2_reg[tr_reg, tr_g, tr_w]
            cdf2 = np.cumsum(p2_tr, axis=-1)
            cdf2[:, -1] = 1.0
            u2 = self.rng.random((len(tr_g), 1))
            tr_j = (u2 > cdf2).sum(axis=-1).clip(0, 8).astype(np.uint8)
            tr_seeds = _nonzero_seeds((len(tr_g), max_d_stage + max(0, int(cfg.quiesce_max))), self.rng).numpy()

            g_arr = np.concatenate(g_list)
            i_arr = np.concatenate(i_list)
            w_arr = np.concatenate(w_list)
            reg_arr = np.concatenate(reg_list)
            t_arr = np.concatenate(t_list)

            r_parents = root_ids_gw[g_arr, w_arr].astype(np.int32)
            r_sides = sides_r[g_arr].astype(np.int64)
            j_arr = tr_j[t_arr]
            seeds_arr = tr_seeds[t_arr]
            if cfg.spreek_regimes:
                opp_temps = reg_roll_temps[reg_arr]
            elif int_t_list:
                opp_temps = np.concatenate(int_t_list)
            else:
                opp_temps = None

            vals = self._rollout_from_cells(
                env, r_parents, r_sides, i_arr.astype(np.uint8), j_arr,
                depth=max_d_stage, base_slot=base_slot, dual_pov_leaf=cfg.dual_pov_leaf,
                step_seeds=seeds_arr, opp_temps_per_rollout=opp_temps,
                rollout_depths=d_arr if (cfg.adapt_wd or stage_depth_override > 0) else None,
                quiesce_max=cfg.quiesce_max,
                loop_tax=cfg.loop_tax,
                root_snap=root_snap,
                roll_g_idx=g_arr,
                use_leaf_ens=cfg.leaf_ensemble,
                quiesce_v2=cfg.quiesce_v2,
                td_leaf_lam=cfg.td_leaf_lam,
                epistemic_lcb_c=cfg.epistemic_lcb_c,
            )
            if world_weights is not None and not cfg.bayes_v2:
                wt_arr = world_weights[g_arr, w_arr] * float(W)
                np.add.at(tot_r, (g_arr, reg_arr, i_arr), vals * wt_arr)
                np.add.at(cnt_r, (g_arr, reg_arr, i_arr), wt_arr)
            else:
                np.add.at(tot_r, (g_arr, reg_arr, i_arr), vals)
                np.add.at(cnt_r, (g_arr, reg_arr, i_arr), 1.0)
            if return_paired:
                return g_arr, i_arr, t_arr - trial_offsets[g_arr], vals, trial_counts
            return None

        # Stage 1: evaluate all support moves (~1/sh_stages budget)
        n_st = max(1, int(cfg.sh_stages))
        b1 = budget // n_st if n_st >= 2 else budget
        s1_paired = _eval_stage(supp1, b1, stage_seed_offset=0, return_paired=(cfg.margin_stop_z > 0.0))

        # Optional Unilateral Double-Oracle 1-Ply Probe on pruned legal moves (injects hidden gems into Stage 2!)
        if cfg.do_probe and cfg.sh_stages >= 2:
            pruned_mask = leg1 & (~supp1)
            if np.any(pruned_mask):
                q_s1_pre = _score_actions(supp1)
                sc_s1_pre = np.where(supp1, m1_full + q_s1_pre / lam1, -1e9)
                pg_l, pi_l, pw_l, pj_l = [], [], [], []
                n_pr = 8
                for g in range(G_r):
                    p_acts = np.flatnonzero(pruned_mask[g])
                    if len(p_acts) == 0:
                        continue
                    if cfg.do_probe_v2:
                        # Unbiased: draw worlds from Bayesian posterior & sample opponent reply from pi2
                        if world_weights is not None:
                            wg = world_weights[g] / max(float(world_weights[g].sum()), 1e-30)
                            cdf_w = np.cumsum(wg); cdf_w[-1] = 1.0
                            w_seq = np.searchsorted(cdf_w, (np.arange(n_pr) + 0.5) / float(n_pr)).clip(0, W - 1)
                        else:
                            w_seq = (np.arange(n_pr) + g) % W
                        cdf_p2 = np.cumsum(pi2[g, w_seq], axis=-1); cdf_p2[:, -1] = 1.0
                        j_seq = (self.rng.random((n_pr, 1)) > cdf_p2).sum(axis=-1).clip(0, 8)
                        for a_p in p_acts:
                            for t_k in range(n_pr):
                                pg_l.append(g)
                                pi_l.append(int(a_p))
                                pw_l.append(int(w_seq[t_k]))
                                pj_l.append(int(j_seq[t_k]))
                    else:
                        top_j_w = pi2[g].argmax(axis=-1).astype(np.uint8)  # [W]
                        for a_p in p_acts:
                            for t_k in range(n_pr):
                                w_p = (t_k + g) % W
                                pg_l.append(g)
                                pi_l.append(int(a_p))
                                pw_l.append(w_p)
                                pj_l.append(int(top_j_w[w_p]))
                if pg_l:
                    pg_a = np.asarray(pg_l, dtype=np.int64)
                    pi_a = np.asarray(pi_l, dtype=np.int64)
                    pw_a = np.asarray(pw_l, dtype=np.int64)
                    pj_a = np.asarray(pj_l, dtype=np.uint8)
                    pv = self._rollout_from_cells(
                        env, root_ids_gw[pg_a, pw_a].astype(np.int32), sides_r[pg_a].astype(np.int64),
                        pi_a.astype(np.uint8), pj_a, depth=1, base_slot=base_slot, dual_pov_leaf=True,
                    )
                    p_tot = np.zeros((G_r, 9), dtype=np.float64)
                    p_cnt = np.zeros((G_r, 9), dtype=np.float64)
                    np.add.at(p_tot, (pg_a, pi_a), pv)
                    np.add.at(p_cnt, (pg_a, pi_a), 1.0)
                    p_q = np.where(p_cnt > 0, p_tot / np.maximum(p_cnt, 1.0), -1e9)
                    if info_pen is not None and cfg.info_hide_lam > 0.0:
                        p_q = p_q - float(cfg.info_hide_lam) * info_pen
                    injected_pairs: list[tuple[int, int]] = []
                    for g in range(G_r):
                        cand_cur = np.flatnonzero(supp1[g])
                        if len(cand_cur) < 2:
                            continue
                        s_ord = np.sort(sc_s1_pre[g, cand_cur])[::-1]
                        thresh_2nd = float(s_ord[1])
                        p_acts = np.flatnonzero(pruned_mask[g])
                        if len(p_acts) == 0:
                            continue
                        p_sc = m1_full[g, p_acts] + p_q[g, p_acts] / lam1
                        best_p_idx = int(np.argmax(p_sc))
                        if float(p_sc[best_p_idx]) > thresh_2nd:
                            a_inj = int(p_acts[best_p_idx])
                            supp1[g, a_inj] = True
                            tot_r[g, 0, a_inj] = p_tot[g, a_inj]
                            cnt_r[g, 0, a_inj] = p_cnt[g, a_inj]
                            injected_pairs.append((g, a_inj))
                    # Re-normalize magnet over expanded supp1
                    m1, _ = combined_magnet_logp(
                        pi1, supp1, alpha=cfg.alpha, beta=cfg.beta, magnet_kind=cfg.magnet_kind,
                        prior_temp=cfg.own_prior_temp,
                    )
                else:
                    injected_pairs = []
            else:
                injected_pairs = []
        else:
            injected_pairs = []

        # Stage 2: halve to top `sh_keep_k2` moves (optionally early-stopping easy turns via paired-CRN SE!)
        if cfg.sh_stages >= 2:
            q_s1 = _score_actions(supp1)
            score_s1 = np.where(supp1, m1 + q_s1 / lam1, -1e9)
            k2 = max(2, int(cfg.sh_keep_k2))
            supp2 = np.zeros_like(supp1)

            # Build per-(g, a) paired trial table if margin_stop_z > 0
            paired_map: dict[tuple[int, int], np.ndarray] = {}
            if cfg.margin_stop_z > 0.0 and s1_paired is not None:
                pg, pi_p, pt_loc, pvals, tcnts = s1_paired
                for idx_r in range(len(pg)):
                    key = (int(pg[idx_r]), int(pi_p[idx_r]))
                    arr = paired_map.get(key)
                    if arr is None:
                        arr = np.zeros(int(tcnts[key[0]]), dtype=np.float64)
                        paired_map[key] = arr
                    arr[int(pt_loc[idx_r])] = float(pvals[idx_r])

            for g in range(G_r):
                cand = np.flatnonzero(supp1[g])
                if len(cand) <= 1:
                    continue
                ord_c = cand[np.argsort(score_s1[g, cand])[::-1]]
                if cfg.margin_stop_z > 0.0 and len(ord_c) >= 2:
                    a1, a2 = int(ord_c[0]), int(ord_c[1])
                    # Margin in Q units: (score_1 - score_2) * lam1
                    q_gap = float((score_s1[g, a1] - score_s1[g, a2]) * lam1)
                    v1 = paired_map.get((g, a1))
                    v2 = paired_map.get((g, a2))
                    if v1 is not None and v2 is not None and len(v1) >= 4:
                        diff = v1 - v2
                        se_12 = float(diff.std(ddof=1) / math.sqrt(len(diff)))
                        if q_gap > float(cfg.margin_stop_z) * max(se_12, 0.015):
                            # Clear move: skip Stage 2 and bank compute for close strategic turns!
                            continue
                top_local = ord_c[:k2] if len(ord_c) > k2 else ord_c
                supp2[g, top_local] = True

            if np.any(supp2):
                # In do_probe_v2, reset 1-ply probe accumulators for any injected move entering Stage 2
                # so Stage 2 evaluates it cleanly at full depth 4 on equal footing with Stage-1 survivors!
                if cfg.do_probe_v2 and injected_pairs:
                    for g_i, a_i in injected_pairs:
                        if supp2[g_i, a_i]:
                            tot_r[g_i, :, a_i] = 0.0
                            cnt_r[g_i, :, a_i] = 0.0
                b2 = int(cfg.stage2_budget) if cfg.stage2_budget > 0 else ((budget - b1) // max(1, n_st - 1))
                # If 3+ stages: Stage 2 keeps top-3 (halving), Stage 3 keeps final top-`sh_keep_k2` (2)!
                if n_st >= 3:
                    supp_mid = np.zeros_like(supp1)
                    for g in range(G_r):
                        cand = np.flatnonzero(supp1[g])
                        if len(cand) <= 1:
                            continue
                        ord_c = cand[np.argsort(score_s1[g, cand])[::-1]]
                        k_mid = max(k2 + 1, (len(ord_c) + 1) // 2)
                        supp_mid[g, ord_c[:min(len(ord_c), k_mid)]] = True
                    if np.any(supp_mid):
                        _eval_stage(supp_mid, b2, stage_seed_offset=W // 3, stage_depth_override=int(cfg.stage2_depth))
                    q_s2 = _score_actions(supp_mid)
                    score_s2 = np.where(supp_mid, m1 + q_s2 / lam1, -1e9)
                    supp_fin = np.zeros_like(supp1)
                    for g in range(G_r):
                        cand = np.flatnonzero(supp_mid[g])
                        if len(cand) <= 1:
                            continue
                        ord_c = cand[np.argsort(score_s2[g, cand])[::-1]]
                        supp_fin[g, ord_c[:min(len(ord_c), k2)]] = True
                    if np.any(supp_fin):
                        b3 = max(1, budget - b1 - b2)
                        _eval_stage(supp_fin, b3, stage_seed_offset=(2 * W) // 3, stage_depth_override=int(cfg.stage2_depth))
                else:
                    _eval_stage(supp2, b2, stage_seed_offset=W // 2, stage_depth_override=int(cfg.stage2_depth))

        q_fin = _score_actions(supp1)
        return _softmax_np(m1 + q_fin / lam1, supp1)

    # --- Round-3 / Round-6: Batched Simultaneous Info-Set PUCT / DUCT + Virtual Loss ---
    def _run_puct(
        self,
        env,
        root_ids_gw: np.ndarray,
        sides_r: np.ndarray,
        leg1: np.ndarray,
        pi1: np.ndarray,
        leg2: np.ndarray,
        pi2: np.ndarray,
        own_mv_ids: np.ndarray | None,
        *,
        world_weights: np.ndarray | None = None,
        base_slot: int,
    ) -> np.ndarray:
        """GPU-batched leaf-parallel Simultaneous Information-Set PUCT / DUCT.

        Anti-determinization design (`@cryolite` + `@Spreek`):
          - Maintains ONE shared public-history Info-Set tree per game across all `W` belief worlds.
          - Every simulation in every wave pairs with a fresh belief world `w` and fresh dice seeds,
            preventing strategy fusion / determinization cheating.
          - Opponent selection uses flattened trembling-hand priors (`opp_prior_temp`, `opp_uniform_mix`)
            and mixes `puct_antidet_prior_mix` pure-prior draws with `(1 - mix)` adversarial DUCT.
          - Root extraction supports either `@Spreek` risk-penalized Q (`puct_root_mode='spreek'`)
            or ExMMD over the PUCT-backed root `(total[i,j], count[i,j])` table (`'exmmd'`).
        """
        cfg = self.cfg
        G_r, W = root_ids_gw.shape
        D_max = max(1, int(cfg.depth))
        budget = max(16, int(cfg.budget))
        wave = max(1, min(int(cfg.puct_wave), budget))
        n_waves = max(1, budget // wave)
        c1 = float(cfg.puct_c)
        c2 = float(cfg.puct_opp_c)
        antidet_mix = float(cfg.puct_antidet_prior_mix)

        supp1 = self._build_own_support(leg1, pi1, own_mv_ids)
        # Soften + trembling-hand mix opponent root priors averaged across W worlds for the shared root node
        leg2_any = leg2.any(axis=1)  # [G_r, 9]
        pi2_avg = pi2.mean(axis=1)   # [G_r, 9]
        lp2_avg = np.where(leg2_any, np.log(np.maximum(pi2_avg, 1e-30)) / max(float(cfg.opp_prior_temp), 1e-3), -1e9)
        pi2_soft = _softmax_np(lp2_avg, leg2_any)
        if cfg.opp_uniform_mix > 0.0:
            u2 = leg2_any.astype(np.float64) / np.maximum(leg2_any.sum(axis=-1, keepdims=True), 1.0)
            pi2_soft = (1.0 - cfg.opp_uniform_mix) * pi2_soft + cfg.opp_uniform_mix * u2

        roots = [_InfoSetNode(pi1[g].copy(), supp1[g].copy(), pi2_soft[g].copy(), leg2_any[g].copy()) for g in range(G_r)]
        root_tot = np.zeros((G_r, 9, 9), dtype=np.float64)
        root_cnt = np.zeros((G_r, 9, 9), dtype=np.float64)

        def _select_own(node: _InfoSetNode) -> int:
            sqrt_n = math.sqrt(float(node.N + 1))
            n_eff = node.N1 + node.VL1
            mean_v = float(node.W1.sum() / node.N) if node.N > 0 else 0.0
            fpu = mean_v - 0.10
            q = np.where(node.N1 > 0, node.W1 / np.maximum(node.N1, 1), fpu)
            # Virtual loss penalty (-1.0 per in-flight sim) spreads wave across branches
            q_vl = np.where(n_eff > 0, (node.W1 - node.VL1.astype(np.float64)) / np.maximum(n_eff, 1), fpu)
            score = q_vl + c1 * node.pi1 * sqrt_n / (1.0 + n_eff)
            return int(np.where(node.leg1, score, -1e9).argmax())

        def _select_opp(node: _InfoSetNode, w_leg: np.ndarray | None) -> int:
            leg = node.leg2 if w_leg is None else (node.leg2 & w_leg)
            if not np.any(leg):
                leg = w_leg if (w_leg is not None and np.any(w_leg)) else node.leg2
            if antidet_mix > 0.0 and self.rng.random() < antidet_mix:
                p = np.where(leg, node.pi2, 0.0)
                ps = float(p.sum())
                p = (p / ps) if ps > 1e-12 else (leg.astype(np.float64) / max(float(leg.sum()), 1.0))
                return int(self.rng.choice(9, p=p))
            sqrt_n = math.sqrt(float(node.N + 1))
            n_eff = node.N2 + node.VL2
            mean_v = float(node.W2.sum() / node.N) if node.N > 0 else 0.0
            fpu_opp = -mean_v - 0.10
            q_opp = np.where(n_eff > 0, (-node.W2 - node.VL2.astype(np.float64)) / np.maximum(n_eff, 1), fpu_opp)
            score = q_opp + c2 * node.pi2 * sqrt_n / (1.0 + n_eff)
            return int(np.where(leg, score, -1e9).argmax())

        M = G_r * wave
        if base_slot + 2 * min(M, self.MAX_ROLLOUT_CHUNK) > self._reserved_cap:
            raise RuntimeError(f"tree buffer too small for PUCT ({self._reserved_cap} < {base_slot + 2 * M})")

        g_wave = np.repeat(np.arange(G_r, dtype=np.int64), wave)
        sides_wave = sides_r[g_wave].astype(np.int64)

        for wv in range(n_waves):
            # 1. Tree descent for all M = G_r * wave simulations in this wave
            paths: list[list[tuple[_InfoSetNode, int, int]]] = []
            w_arr = np.empty(M, dtype=np.int64)
            path_len = np.zeros(M, dtype=np.int64)
            a_me_path = np.zeros((M, D_max), dtype=np.uint8)
            a_opp_path = np.zeros((M, D_max), dtype=np.uint8)

            # Precompute stratified posterior world CDFs when Bayes world weighting is active
            w_cdf_g = None
            if cfg.puct_use_bayes_w and world_weights is not None:
                w_cdf_g = np.cumsum(world_weights / np.maximum(world_weights.sum(axis=-1, keepdims=True), 1e-30), axis=-1)
                w_cdf_g[:, -1] = 1.0

            for m_i in range(M):
                g = int(g_wave[m_i])
                if w_cdf_g is not None:
                    u_w = ((wv * wave + (m_i % wave) + 0.5) / float(max(1, n_waves * wave)) + g * 0.137) % 1.0
                    w_sim = int(np.searchsorted(w_cdf_g[g], u_w))
                    if w_sim >= W:
                        w_sim = W - 1
                else:
                    w_sim = int((wv * wave + (m_i % wave) + g) % W)
                w_arr[m_i] = w_sim
                node = roots[g]
                p_list: list[tuple[_InfoSetNode, int, int]] = []
                for d in range(D_max):
                    i_act = _select_own(node)
                    j_act = _select_opp(node, leg2[g, w_sim] if d == 0 else None)
                    node.VL1[i_act] += 1
                    node.VL2[j_act] += 1
                    p_list.append((node, i_act, j_act))
                    a_me_path[m_i, d] = i_act
                    a_opp_path[m_i, d] = j_act
                    child = node.children.get((i_act, j_act))
                    if child is None:
                        break
                    node = child
                paths.append(p_list)
                path_len[m_i] = len(p_list)

            # 2. Batched in-place replay along each simulation's selected path (chunked if M > MAX_ROLLOUT_CHUNK)
            leaf_vals = np.zeros(M, dtype=np.float64)
            leaf_expanded_ok = np.zeros(M, dtype=bool)
            leaf_pi1 = np.zeros((M, 9), dtype=np.float64)
            leaf_leg1 = np.zeros((M, 9), dtype=bool)
            leaf_pi2 = np.zeros((M, 9), dtype=np.float64)
            leaf_leg2 = np.zeros((M, 9), dtype=bool)

            chunk = self.MAX_ROLLOUT_CHUNK
            for cs in range(0, M, chunk):
                ce = min(M, cs + chunk)
                Mc = ce - cs
                buf_a = np.arange(base_slot, base_slot + Mc, dtype=np.int32)
                cur_parents = root_ids_gw[g_wave[cs:ce], w_arr[cs:ce]].astype(np.int32)
                s_loc = sides_wave[cs:ce]
                pl_loc = path_len[cs:ce]
                max_d_c = int(pl_loc.max())

                alive = np.ones(Mc, dtype=bool)
                need_eval = np.zeros(Mc, dtype=bool)
                diverged = np.zeros(Mc, dtype=bool)
                active_idx = np.arange(Mc, dtype=np.int64)
                cur_obs = None
                cur_buf = cur_parents

                # Collect (local_sim_id, ids, floats, legal) for sims finishing at each depth d
                done_eval_sims: list[np.ndarray] = []
                done_eval_ids: list[torch.Tensor] = []
                done_eval_flt: list[torch.Tensor] = []
                done_eval_leg: list[torch.Tensor] = []
                done_eval_opp_ids: list[torch.Tensor] = []
                done_eval_opp_flt: list[torch.Tensor] = []
                done_eval_opp_leg: list[torch.Tensor] = []
                done_eval_opp_valid: list[np.ndarray] = []

                for d in range(max_d_c):
                    step_mask_local = alive[active_idx] & (pl_loc[active_idx] > d)
                    sub_loc = np.flatnonzero(step_mask_local)
                    if len(sub_loc) == 0:
                        break
                    sub_glob = active_idx[sub_loc]
                    K = len(sub_loc)
                    am = a_me_path[cs + sub_glob, d].copy()
                    ao = a_opp_path[cs + sub_glob, d].copy()

                    if d >= 1 and cur_obs is not None:
                        s_sub = s_loc[sub_glob]
                        my_r = 2 * sub_loc + s_sub
                        op_r = 2 * sub_loc + (1 - s_sub)
                        my_leg = cur_obs["legal"][my_r].numpy().astype(bool)
                        op_leg = cur_obs["legal"][op_r].numpy().astype(bool)
                        my_ok = my_leg[np.arange(K), am]
                        op_ok = op_leg[np.arange(K), ao]
                        if not np.all(my_ok):
                            bad = np.flatnonzero(~my_ok)
                            am[bad] = my_leg[bad].argmax(axis=-1).astype(np.uint8)
                            diverged[sub_glob[bad]] = True
                        if not np.all(op_ok):
                            bad = np.flatnonzero(~op_ok)
                            ao[bad] = op_leg[bad].argmax(axis=-1).astype(np.uint8)
                            diverged[sub_glob[bad]] = True

                    a1 = np.where(s_loc[sub_glob] == 0, am, ao).astype(np.uint8)
                    a2 = np.where(s_loc[sub_glob] == 0, ao, am).astype(np.uint8)
                    if d == 0:
                        par_t = torch.from_numpy(cur_parents[sub_glob].astype(np.int32))
                        chl_arr = buf_a[:K].copy()
                        chl_t = torch.from_numpy(chl_arr)
                    else:
                        # In-place stepping on d >= 1: every active sim owns a unique slot -> ZERO copyGame!
                        chl_arr = cur_buf[sub_loc].copy()
                        par_t = torch.from_numpy(chl_arr)
                        chl_t = par_t
                    cur_obs = env.tree_step(
                        par_t,
                        chl_t,
                        torch.from_numpy(a1),
                        torch.from_numpy(a2),
                        _nonzero_seeds((K,), self.rng),
                    )
                    cur_buf = chl_arr
                    active_idx = sub_glob

                    # Terminal check
                    ended = cur_obs["ended"].numpy().astype(bool)
                    if np.any(ended):
                        out = cur_obs["outcome"].numpy().astype(np.float64)
                        out = np.where(np.abs(out) <= 1.0, out, 0.0)
                        e_glob = active_idx[ended]
                        leaf_vals[cs + e_glob] = np.where(s_loc[e_glob] == 0, out[ended], -out[ended])
                        alive[e_glob] = False

                    # Sims that reached their target leaf at depth `d + 1` (or diverged) and are still alive
                    reached = alive[active_idx] & ((pl_loc[active_idx] == d + 1) | diverged[active_idx])
                    if np.any(reached):
                        r_loc = np.flatnonzero(reached)
                        r_glob = active_idx[r_loc]
                        alive[r_glob] = False
                        need_eval[r_glob] = True
                        s_r = s_loc[r_glob]
                        my_r = torch.from_numpy((2 * r_loc + s_r).astype(np.int64))
                        op_r = torch.from_numpy((2 * r_loc + (1 - s_r)).astype(np.int64))
                        done_eval_sims.append(cs + r_glob)
                        done_eval_ids.append(cur_obs["ids"][my_r].clone())
                        done_eval_flt.append(cur_obs["floats"][my_r].clone())
                        done_eval_leg.append(cur_obs["legal"][my_r].clone())
                        done_eval_opp_ids.append(cur_obs["ids"][op_r].clone())
                        done_eval_opp_flt.append(cur_obs["floats"][op_r].clone())
                        done_eval_opp_leg.append(cur_obs["legal"][op_r].clone())
                        done_eval_opp_valid.append(cur_obs["valid"][op_r].numpy().astype(bool))

                # Single batched GPU eval for all reached leaves in this chunk
                if done_eval_sims:
                    ev_sims = np.concatenate(done_eval_sims)
                    ev_ids = torch.cat(done_eval_ids, dim=0)
                    ev_flt = torch.cat(done_eval_flt, dim=0)
                    ev_leg = torch.cat(done_eval_leg, dim=0)
                    lg_m, v_m = self.runner.policy_and_value(ev_ids, ev_flt, ev_leg)
                    v_me_np = v_m.numpy()
                    op_ids_all = torch.cat(done_eval_opp_ids, dim=0)
                    op_flt_all = torch.cat(done_eval_opp_flt, dim=0)
                    op_leg_all = torch.cat(done_eval_opp_leg, dim=0)
                    op_val_all = np.concatenate(done_eval_opp_valid)
                    if cfg.epistemic_lcb_c > 0.0:
                        lg_o_all, v_o_all = self.runner.policy_and_value(op_ids_all, op_flt_all, op_leg_all)
                        v_opp_np = v_o_all.numpy()
                        leaf_vals[ev_sims] = 0.5 * (v_me_np - v_opp_np) - float(cfg.epistemic_lcb_c) * np.abs(v_me_np + v_opp_np)
                    else:
                        lg_o_all = None
                        leaf_vals[ev_sims] = v_me_np

                    # Only expand a NEW non-diverged child (< D_max)
                    can_exp = (~diverged[ev_sims - cs]) & (path_len[ev_sims] < D_max)
                    if np.any(can_exp):
                        exp_idx = np.flatnonzero(can_exp)
                        exp_sims = ev_sims[exp_idx]
                        ml_np = ev_leg[exp_idx].numpy().astype(bool)
                        no_m = ml_np.sum(axis=-1) == 0
                        if np.any(no_m):
                            ml_np[no_m, 0] = True
                        leaf_leg1[exp_sims] = ml_np
                        leaf_pi1[exp_sims] = _softmax_np(lg_m[exp_idx].numpy(), ml_np)

                        op_leg_t = op_leg_all[exp_idx]
                        op_val = op_val_all[exp_idx]
                        ol_np = op_leg_t.numpy().astype(bool)
                        no_o = (~op_val) | (ol_np.sum(axis=-1) == 0)
                        if np.any(no_o):
                            ol_np[no_o] = False
                            ol_np[no_o, 0] = True
                        lg_o = lg_o_all[exp_idx].numpy() if lg_o_all is not None else self.runner.policy(op_ids_all[exp_idx], op_flt_all[exp_idx], op_leg_t).numpy()
                        if cfg.opp_prior_temp != 1.0:
                            lg_o = lg_o / max(float(cfg.opp_prior_temp), 1e-3)
                        p2_o = _softmax_np(lg_o, ol_np)
                        if cfg.opp_uniform_mix > 0.0:
                            u_o = ol_np.astype(np.float64) / np.maximum(ol_np.sum(axis=-1, keepdims=True), 1.0)
                            p2_o = (1.0 - cfg.opp_uniform_mix) * p2_o + cfg.opp_uniform_mix * u_o
                        leaf_leg2[exp_sims] = ol_np
                        leaf_pi2[exp_sims] = p2_o
                        leaf_expanded_ok[exp_sims] = True

            # 3. Clear virtual losses, expand newly reached nodes, and back up values
            for m_i in range(M):
                p_list = paths[m_i]
                v = float(leaf_vals[m_i])
                g = int(g_wave[m_i])
                for node, i_act, j_act in p_list:
                    node.VL1[i_act] -= 1
                    node.VL2[j_act] -= 1
                    node.N += 1
                    node.N1[i_act] += 1
                    node.W1[i_act] += v
                    node.N2[j_act] += 1
                    node.W2[j_act] += v
                # Accumulate root payoff matrix from PUCT backups
                _, i0, j0 = p_list[0]
                root_tot[g, i0, j0] += v
                root_cnt[g, i0, j0] += 1.0
                if leaf_expanded_ok[m_i]:
                    parent_node, li, lj = p_list[-1]
                    if (li, lj) not in parent_node.children:
                        parent_node.children[(li, lj)] = _InfoSetNode(
                            leaf_pi1[m_i].copy(), leaf_leg1[m_i].copy(),
                            leaf_pi2[m_i].copy(), leaf_leg2[m_i].copy(),
                        )

        # 4. Extract root policy from PUCT-backed root matrix
        m1, lam1 = combined_magnet_logp(
            pi1, supp1, alpha=cfg.alpha, beta=cfg.beta, magnet_kind=cfg.magnet_kind,
            prior_temp=cfg.own_prior_temp,
        )
        leg_cell = supp1[:, None, None, :, None] & leg2_any[:, None, None, None, :]
        Q_root = cell_means(root_tot[:, None, None, :, :], root_cnt[:, None, None, :, :], leg_cell, shrink=cfg.shrink)

        if cfg.puct_root_mode == "exmmd":
            foe_alpha = cfg.alpha if cfg.foe_alpha < 0.0 else cfg.foe_alpha
            foe_beta = cfg.beta if cfg.foe_beta < 0.0 else cfg.foe_beta
            m2_r, lam2_r = combined_magnet_logp(
                pi2_avg[:, None, :], leg2_any[:, None, :], alpha=foe_alpha, beta=foe_beta,
                magnet_kind=cfg.magnet_kind, prior_temp=cfg.opp_prior_temp, uniform_mix=cfg.opp_uniform_mix,
            )
            w_one = np.ones((1,), dtype=np.float64)
            l1_sol, _, _, _, _ = exmmd_solve(
                Q_root, w_one, w_one, m1[:, None, :], m2_r, lam1, lam2_r,
                supp1[:, None, :], leg2_any[:, None, :],
                eta=cfg.eta, iters=cfg.mmd_iters, tol=cfg.mmd_tol, extra=True,
            )
            return np.where(supp1, np.exp(l1_sol[:, 0, :]), 0.0)

        # `spreek` mode: blend empirical opponent visit distribution with softened prior + KL-ball/downside risk penalty
        p2_vis = np.zeros((G_r, 9), dtype=np.float64)
        for g in range(G_r):
            vis = roots[g].N2.astype(np.float64)
            vs = float(vis.sum())
            p_v = (vis / vs) if vs > 0 else pi2_soft[g]
            p2_vis[g] = 0.65 * p_v + 0.35 * pi2_soft[g]
        w_one = np.ones((1,), dtype=np.float64)
        q1_rob = spreek_robust_q1(
            Q_root, w_one, p2_vis[:, None, :], leg2_any[:, None, :],
            risk_gamma=cfg.risk_gamma, downside_c=cfg.downside_c,
        )[:, 0, :]  # [G_r, 9]
        return _softmax_np(m1 + q1_rob / lam1, supp1)

    # --- Round-3: Iterative Nash-Weighted Selective Deepening + Dual-POV Exhaustive-Foe 1-Ply ---
    def _run_selective_deepen(
        self,
        env,
        root_ids_gw: np.ndarray,
        sides_r: np.ndarray,
        leg1: np.ndarray,
        pi1: np.ndarray,
        leg2: np.ndarray,
        pi2: np.ndarray,
        own_mv_ids: np.ndarray | None,
        *,
        base_slot: int,
    ) -> np.ndarray:
        """2-stage Iterative Nash-Weighted Selective Deepening (`@wildfire` + `@Shao`):

          - Stage 1: Prune own side to top-K support (+ tactical seeds), keep ALL legal opponent replies
            exhaustive, evaluate every `(world, i, j)` cell at depth 1 with Dual-POV leaf averaging
            `0.5*(V_me - V_opp)` and `crn_rolls` CRN dice streams, and solve initial ExMMD `(p1, p2)`.
          - Stage 2: Pick ONLY the top-`selective_top_k` highest Nash-weight `(i, j)` cells (`p1(i)*p2(j)`)
            and spend `budget` deep `depth`-turn CRN rollouts exclusively on those contending cells,
            replace their matrix entries with the deep averages, and re-solve ExMMD!
        """
        cfg = self.cfg
        G_r, W = root_ids_gw.shape
        supp1 = self._build_own_support(leg1, pi1, own_mv_ids)
        R1 = max(1, int(cfg.crn_rolls))

        # Stage 1: full-width 1-ply (own support x exhaustive foe) across W worlds x R1 CRN rolls
        r_parents, r_sides, r_ame, r_aopp, r_g, r_w, r_i, r_j, r_seeds = [], [], [], [], [], [], [], [], []
        for g in range(G_r):
            my_acts = np.flatnonzero(supp1[g])
            for w in range(W):
                foe_acts = np.flatnonzero(leg2[g, w])
                rid = int(root_ids_gw[g, w])
                sd = int(sides_r[g])
                # Shared R1 dice seeds across all (i, j) cells in (g, w) (CRN!)
                gw_seeds = _nonzero_seeds((R1, 1), self.rng).numpy()
                for i_act in my_acts:
                    for j_act in foe_acts:
                        for r_k in range(R1):
                            r_parents.append(rid)
                            r_sides.append(sd)
                            r_ame.append(int(i_act))
                            r_aopp.append(int(j_act))
                            r_g.append(g)
                            r_w.append(w)
                            r_i.append(int(i_act))
                            r_j.append(int(j_act))
                            r_seeds.append(gw_seeds[r_k])

        vals1 = self._rollout_from_cells(
            env, np.asarray(r_parents, dtype=np.int32), np.asarray(r_sides, dtype=np.int64),
            np.asarray(r_ame, dtype=np.uint8), np.asarray(r_aopp, dtype=np.uint8),
            depth=1, base_slot=base_slot, dual_pov_leaf=cfg.dual_pov_leaf,
            step_seeds=np.asarray(r_seeds, dtype=np.int64),
        )
        tot = np.zeros((G_r, 1, W, 9, 9), dtype=np.float64)
        cnt = np.zeros((G_r, 1, W, 9, 9), dtype=np.float64)
        np.add.at(tot, (np.asarray(r_g), 0, np.asarray(r_w), np.asarray(r_i), np.asarray(r_j)), vals1)
        np.add.at(cnt, (np.asarray(r_g), 0, np.asarray(r_w), np.asarray(r_i), np.asarray(r_j)), 1.0)

        leg_cell = supp1[:, None, None, :, None] & leg2[:, None, :, None, :]
        Q = cell_means(tot, cnt, leg_cell, shrink=cfg.shrink)

        foe_alpha = cfg.alpha if cfg.foe_alpha < 0.0 else cfg.foe_alpha
        foe_beta = cfg.beta if cfg.foe_beta < 0.0 else cfg.foe_beta
        m1, lam1 = combined_magnet_logp(
            pi1[:, None, :], supp1[:, None, :], alpha=cfg.alpha, beta=cfg.beta,
            magnet_kind=cfg.magnet_kind, prior_temp=cfg.own_prior_temp,
        )
        m2, lam2 = combined_magnet_logp(
            pi2, leg2, alpha=foe_alpha, beta=foe_beta, magnet_kind=cfg.magnet_kind,
            prior_temp=cfg.opp_prior_temp, uniform_mix=cfg.opp_uniform_mix,
        )
        w1 = np.ones((1,), dtype=np.float64)
        w2 = np.full((W,), 1.0 / float(W), dtype=np.float64)

        l1, l2, _, _, _ = exmmd_solve(
            Q, w1, w2, m1, m2, lam1, lam2, supp1[:, None, :], leg2,
            eta=cfg.eta, iters=cfg.mmd_iters, tol=cfg.mmd_tol, extra=True,
        )
        p1 = np.where(supp1, np.exp(l1[:, 0, :]), 0.0)
        p2 = np.where(leg2, np.exp(l2), 0.0)

        # Stage 2: selectively deepen ONLY the top-K highest Nash-weight (i, j) cells to depth=cfg.depth
        K_top = max(1, int(cfg.selective_top_k))
        D_deep = max(2, int(cfg.depth))
        budget_deep = max(K_top * W, int(cfg.budget))
        p2_mean = p2.mean(axis=1)  # [G_r, 9]
        leg2_any = leg2.any(axis=1)

        d_parents, d_sides, d_ame, d_aopp, d_g, d_w, d_i, d_j, d_seeds = [], [], [], [], [], [], [], [], []
        for g in range(G_r):
            cell_wt = p1[g, :, None] * p2_mean[g, None, :]
            cell_wt = np.where(supp1[g, :, None] & leg2_any[g, None, :], cell_wt, -1.0)
            flat_ord = np.argsort(cell_wt.reshape(-1))[::-1]
            top_cells = [(int(idx // 9), int(idx % 9)) for idx in flat_ord[:K_top] if cell_wt.reshape(-1)[idx] > 0.0]
            if not top_cells:
                continue
            per_cell = max(W, budget_deep // len(top_cells))
            # Shared CRN depth-D streams per trial across the top contending cells
            n_tr = per_cell
            tr_seeds = _nonzero_seeds((n_tr, D_deep), self.rng).numpy()
            for i_act, j_act in top_cells:
                valid_ws = [w for w in range(W) if leg2[g, w, j_act]]
                if not valid_ws:
                    continue
                for t_k in range(n_tr):
                    w = valid_ws[t_k % len(valid_ws)]
                    d_parents.append(int(root_ids_gw[g, w]))
                    d_sides.append(int(sides_r[g]))
                    d_ame.append(i_act)
                    d_aopp.append(j_act)
                    d_g.append(g)
                    d_w.append(w)
                    d_i.append(i_act)
                    d_j.append(j_act)
                    d_seeds.append(tr_seeds[t_k])

        if d_parents:
            vals2 = self._rollout_from_cells(
                env, np.asarray(d_parents, dtype=np.int32), np.asarray(d_sides, dtype=np.int64),
                np.asarray(d_ame, dtype=np.uint8), np.asarray(d_aopp, dtype=np.uint8),
                depth=D_deep, base_slot=base_slot, dual_pov_leaf=cfg.dual_pov_leaf,
                step_seeds=np.asarray(d_seeds, dtype=np.int64),
            )
            tot2 = np.zeros_like(tot)
            cnt2 = np.zeros_like(cnt)
            np.add.at(tot2, (np.asarray(d_g), 0, np.asarray(d_w), np.asarray(d_i), np.asarray(d_j)), vals2)
            np.add.at(cnt2, (np.asarray(d_g), 0, np.asarray(d_w), np.asarray(d_i), np.asarray(d_j)), 1.0)
            # Replace deepened cells with blended deep estimate (heavy weight on deep rollouts, small 1-ply anchor)
            has_deep = cnt2 > 0
            Q_deep = np.where(has_deep, (tot2 + 1.0 * Q) / np.maximum(cnt2 + 1.0, 1.0), Q)
            l1, _, _, _, _ = exmmd_solve(
                Q_deep, w1, w2, m1, m2, lam1, lam2, supp1[:, None, :], leg2,
                l1=l1, l2=l2, eta=cfg.eta, iters=cfg.mmd_iters, tol=cfg.mmd_tol, extra=True,
            )
        return np.where(supp1, np.exp(l1[:, 0, :]), 0.0)

    # --- Variant 5: Full-Width 1-Ply Support-Restricted Exhaustive-Foe KL-CFR+ ---
    def _run_support_cfr1p(self, env, root_ids_gw, sides_r, leg1, pi1, leg2, pi2, own_mv_ids, *, base_slot: int) -> np.ndarray:
        cfg = self.cfg
        G_r, W = root_ids_gw.shape
        # Build pruned own support (pi1 >= thresh, top <= max_k, min 2) + tactical forced-cell seeding
        supp1 = np.zeros_like(leg1)
        for g in range(G_r):
            order = np.argsort(np.where(leg1[g], pi1[g], -1.0))[::-1]
            kept = []
            for idx in order:
                if not leg1[g, idx]:
                    continue
                if len(kept) < 2 or (len(kept) < cfg.support_max_k and pi1[g, idx] >= cfg.support_thresh):
                    kept.append(int(idx))
            if cfg.tactical_seed and self._tactical_ids:
                for slot in range(4):
                    if leg1[g, slot] and int(own_mv_ids[g, slot]) in self._tactical_ids and slot not in kept:
                        kept.append(slot)
            supp1[g, kept] = True

        # Exhaustively expand every (world w, our support i, ALL legal foe replies j) x crn_rolls
        R = max(1, int(cfg.crn_rolls))
        r_parents, r_sides, r_ame, r_aopp, r_g, r_w, r_i, r_j = [], [], [], [], [], [], [], []
        for g in range(G_r):
            my_acts = np.flatnonzero(supp1[g])
            for w in range(W):
                foe_acts = np.flatnonzero(leg2[g, w])
                rid = int(root_ids_gw[g, w])
                sd = int(sides_r[g])
                for i_act in my_acts:
                    for j_act in foe_acts:
                        for _ in range(R):
                            r_parents.append(rid)
                            r_sides.append(sd)
                            r_ame.append(int(i_act))
                            r_aopp.append(int(j_act))
                            r_g.append(g)
                            r_w.append(w)
                            r_i.append(int(i_act))
                            r_j.append(int(j_act))

        vals = self._rollout_from_cells(
            env, np.asarray(r_parents, dtype=np.int32), np.asarray(r_sides, dtype=np.int64),
            np.asarray(r_ame, dtype=np.uint8), np.asarray(r_aopp, dtype=np.uint8),
            depth=1, base_slot=base_slot, dual_pov_leaf=cfg.dual_pov_leaf,
        )
        tot = np.zeros((G_r, 1, W, 9, 9), dtype=np.float64)
        cnt = np.zeros((G_r, 1, W, 9, 9), dtype=np.float64)
        np.add.at(tot, (np.asarray(r_g), 0, np.asarray(r_w), np.asarray(r_i), np.asarray(r_j)), vals)
        np.add.at(cnt, (np.asarray(r_g), 0, np.asarray(r_w), np.asarray(r_i), np.asarray(r_j)), 1.0)

        leg_cell = supp1[:, None, None, :, None] & leg2[:, None, :, None, :]
        Q = cell_means(tot, cnt, leg_cell, shrink=0.0)
        m1, _ = combined_magnet_logp(pi1[:, None, :], supp1[:, None, :], alpha=0.0, beta=1.0, magnet_kind=cfg.magnet_kind)
        m2, _ = combined_magnet_logp(pi2, leg2, alpha=0.0, beta=1.0, magnet_kind=cfg.magnet_kind)
        w1 = np.ones((1,), dtype=np.float64)
        w2 = np.full((W,), 1.0 / float(W), dtype=np.float64)
        bar_p1, _, _ = kl_cfr_plus_solve(Q, w1, w2, m1, m2, supp1[:, None, :], leg2, lam=cfg.cfr_kl_lam, iters=cfg.cfr_iters)
        return bar_p1[:, 0, :]

    # --- Variants 2, 3, 4, 6 & True A x B Joint Bayesian ExMMD: Multi-Round Adaptive Cell-Table Solvers ---
    def _run_matrix_rounds(
        self,
        env,
        root_ids_gab,
        sides_r,
        leg1_A,
        pi1_A,
        leg2,
        pi2,
        *,
        own_mv_ids: np.ndarray | None = None,
        base_slot: int,
    ) -> np.ndarray:
        cfg = self.cfg
        G_r, A, W = root_ids_gab.shape
        foe_alpha = cfg.alpha if cfg.foe_alpha < 0.0 else cfg.foe_alpha
        foe_beta = cfg.beta if cfg.foe_beta < 0.0 else cfg.foe_beta

        # Optional compact support pruning on own and/or foe actions (e.g., 3x3 dense ExMMD)
        if cfg.support_thresh > 0.0 or cfg.support_max_k < 9:
            l1_leg = np.zeros_like(leg1_A)
            for a in range(A):
                l1_leg[:, a, :] = self._build_own_support(
                    leg1_A[:, a, :], pi1_A[:, a, :], own_mv_ids if a == 0 else None,
                )
        else:
            l1_leg = leg1_A
        if cfg.foe_support_thresh > 0.0 or cfg.foe_support_max_k < 9:
            eff_leg2 = np.zeros_like(leg2)
            for g in range(G_r):
                for w in range(W):
                    order = np.argsort(np.where(leg2[g, w], pi2[g, w], -1.0))[::-1]
                    kept = []
                    for idx in order:
                        if not leg2[g, w, idx]:
                            continue
                        if len(kept) < 2 or (len(kept) < cfg.foe_support_max_k and pi2[g, w, idx] >= cfg.foe_support_thresh):
                            kept.append(int(idx))
                    eff_leg2[g, w, kept] = True
            leg2 = eff_leg2

        # Own types A = 0..A-1 (A0 = real team, A1..A_{A-1} = opponent-POV belief types); foe types B = 0..W-1
        m1, lam1 = combined_magnet_logp(pi1_A, l1_leg, alpha=cfg.alpha, beta=cfg.beta, magnet_kind=cfg.magnet_kind)
        m2, lam2 = combined_magnet_logp(
            pi2, leg2, alpha=foe_alpha, beta=foe_beta, magnet_kind=cfg.magnet_kind,
            prior_temp=cfg.opp_prior_temp, uniform_mix=cfg.opp_uniform_mix,
        )
        w1 = np.full((A,), 1.0 / float(A), dtype=np.float64)
        w2 = np.full((W,), 1.0 / float(W), dtype=np.float64)

        tot = np.zeros((G_r, A, W, 9, 9), dtype=np.float64)
        cnt = np.zeros((G_r, A, W, 9, 9), dtype=np.float64)
        leg_cell = l1_leg[:, :, None, :, None] & leg2[:, None, :, None, :]

        l1_cur, l2_cur = None, None
        p1_cur = _softmax_np(m1, l1_leg)   # [G_r, A, 9]
        p2_cur = _softmax_np(m2, leg2)     # [G_r, W, 9]

        rounds = max(1, int(cfg.rounds))
        per_round = max(8, int(cfg.budget) // rounds)
        unif1 = l1_leg.astype(np.float64) / np.maximum(l1_leg.sum(axis=-1, keepdims=True), 1.0)
        unif2 = leg2.astype(np.float64) / np.maximum(leg2.sum(axis=-1, keepdims=True), 1.0)
        n_cells = A * W * 81

        for _rd in range(rounds):
            s1 = (1.0 - cfg.floor) * p1_cur + cfg.floor * unif1  # [G_r, A, 9]
            s2 = (1.0 - cfg.floor) * p2_cur + cfg.floor * unif2  # [G_r, W, 9]
            # Vectorized multinomial cell sampling over (a, b, i, j) across all G_r games at once
            P_cell = (
                w1[None, :, None, None, None]
                * w2[None, None, :, None, None]
                * s1[:, :, None, :, None]
                * s2[:, None, :, None, :]
            )  # [G_r, A, W, 9, 9]
            P_cell = np.where(leg_cell, P_cell, 0.0).reshape(G_r, n_cells)
            P_cell = P_cell / np.maximum(P_cell.sum(axis=-1, keepdims=True), 1e-30)
            cdf = np.cumsum(P_cell, axis=-1)
            cdf[:, -1] = 1.0
            u = self.rng.random((G_r, per_round))
            flat_idx = np.empty((G_r, per_round), dtype=np.int64)
            for g in range(G_r):
                flat_idx[g] = np.searchsorted(cdf[g], u[g]).clip(0, n_cells - 1)

            a_idx = flat_idx // (W * 81)
            rem_a = flat_idx % (W * 81)
            w_idx = rem_a // 81
            rem81 = rem_a % 81
            i_idx = rem81 // 9
            j_idx = rem81 % 9
            g_grid = np.broadcast_to(np.arange(G_r)[:, None], (G_r, per_round))

            r_parents = root_ids_gab[g_grid, a_idx, w_idx].reshape(-1)
            r_sides = np.broadcast_to(sides_r[:, None], (G_r, per_round)).reshape(-1)
            vals = self._rollout_from_cells(
                env, r_parents, r_sides, i_idx.reshape(-1).astype(np.uint8), j_idx.reshape(-1).astype(np.uint8),
                depth=cfg.depth, base_slot=base_slot, opp_rollout_temp=cfg.opp_rollout_temp,
            )
            np.add.at(tot, (g_grid.reshape(-1), a_idx.reshape(-1), w_idx.reshape(-1), i_idx.reshape(-1), j_idx.reshape(-1)), vals)
            np.add.at(cnt, (g_grid.reshape(-1), a_idx.reshape(-1), w_idx.reshape(-1), i_idx.reshape(-1), j_idx.reshape(-1)), 1.0)

            Q = cell_means(tot, cnt, leg_cell, shrink=cfg.shrink)

            if cfg.variant == "oak_rd_matrix":
                init_l1 = _norm_logp_np(np.log(np.maximum(pi1_A, 1e-30)), l1_leg)
                init_l2 = _norm_logp_np(np.log(np.maximum(pi2, 1e-30)), leg2)
                p1_cur, p2_cur, _ = rd_matrix_solve(Q, w1, w2, init_l1, init_l2, l1_leg, leg2, iters=cfg.rd_iters, lr=cfg.rd_lr)
            elif cfg.behavioral_mix:
                # Replicate Q across 3 behavioral foe types (50% net, 25% flat T=1.8, 25% sharp T=0.4) at zero rollout cost!
                Q_beh = np.concatenate([Q, Q, Q], axis=2)                      # [G_r, A, 3W, 9, 9]
                leg2_beh = np.concatenate([leg2, leg2, leg2], axis=1)          # [G_r, 3W, 9]
                m2_eq, _ = combined_magnet_logp(pi2, leg2, alpha=foe_alpha, beta=foe_beta, magnet_kind=cfg.magnet_kind, prior_temp=1.0)
                m2_fl, _ = combined_magnet_logp(pi2, leg2, alpha=foe_alpha, beta=foe_beta, magnet_kind=cfg.magnet_kind, prior_temp=1.8, uniform_mix=0.05)
                m2_sh, _ = combined_magnet_logp(pi2, leg2, alpha=foe_alpha, beta=foe_beta, magnet_kind=cfg.magnet_kind, prior_temp=0.4)
                m2_beh = np.concatenate([m2_eq, m2_fl, m2_sh], axis=1)
                w2_beh = np.concatenate([0.50 * w2, 0.25 * w2, 0.25 * w2], axis=0)
                l1_cur, l2_beh, _, _, _ = exmmd_solve(
                    Q_beh, w1, w2_beh, m1, m2_beh, lam1, lam2, l1_leg, leg2_beh,
                    l1=l1_cur, l2=None, eta=cfg.eta, iters=cfg.mmd_iters, tol=cfg.mmd_tol, extra=True,
                )
                p1_cur = np.where(l1_leg, np.exp(l1_cur), 0.0)
                p2_beh = np.where(leg2_beh, np.exp(l2_beh), 0.0)
                p2_cur = 0.50 * p2_beh[:, :W] + 0.25 * p2_beh[:, W : 2 * W] + 0.25 * p2_beh[:, 2 * W :]
            else:
                l1_cur, l2_cur, _, _, _ = exmmd_solve(
                    Q, w1, w2, m1, m2, lam1, lam2, l1_leg, leg2,
                    l1=l1_cur, l2=l2_cur, eta=cfg.eta, iters=cfg.mmd_iters, tol=cfg.mmd_tol, extra=True,
                    risk_gamma=cfg.risk_gamma, downside_c=cfg.downside_c,
                )
                p1_cur = np.where(l1_leg, np.exp(l1_cur), 0.0)
                p2_cur = np.where(leg2, np.exp(l2_cur), 0.0)

        # Final post-solve step for Safe epsilon-exploitation
        if cfg.safe_exploit_eps > 0.0:
            Q_fin = cell_means(tot, cnt, leg_cell, shrink=cfg.shrink)
            return safe_exploit_solve(
                Q_fin[:, 0], w2, p1_cur[:, 0], p2_cur, l1_leg[:, 0], leg2, eps=cfg.safe_exploit_eps,
            )
        return p1_cur[:, 0, :]

    # --- Round-6 Engine A: Exhaustive Depth-2 GPU-Parallel Matrix Tree + Exact Backward Regularized-Nash ---
    def _run_d2_parallel_tree(
        self,
        env,
        root_ids_gw: np.ndarray,
        sides_r: np.ndarray,
        leg1: np.ndarray,
        pi1: np.ndarray,
        leg2: np.ndarray,
        pi2: np.ndarray,
        own_mv_ids: np.ndarray | None,
        *,
        world_weights: np.ndarray | None = None,
        base_slot: int,
    ) -> np.ndarray:
        """GPU-parallel 2-ply simultaneous-move matrix tree with exact backward regularized-Nash backup.

        - Depth 1: Expands ALL `(world w, own support i, opp support j, CRN roll c)` in ONE Zig `tree_step`
          and evaluates all alive Depth-1 nodes in ONE batched GPU `policy_and_value` pass (~1k-3k nodes).
        - Depth 2: Expands top-`d2_k x d2_k` (4x4=16) continuations for EVERY alive Depth-1 node simultaneously
          (~20k-41k leaves/dec) in ONE chunked `_rollout_from_cells(..., depth=1)` pass (optionally with
          1-step `quiesce_v2` + Dual-POV Epistemic LCB `-c*|V_me + V_opp|`).
        - Backup: Solves exact vectorized `k x k` regularized-Nash at EVERY Depth-1 node, averages over `C1`
          CRN rolls, and solves root posterior-weighted Bayesian regularized-Nash (`exmmd_solve`).
        """
        cfg = self.cfg
        G_r, W = root_ids_gw.shape
        supp1 = self._build_own_support(leg1, pi1, own_mv_ids)
        # Build compact opponent root support per world
        supp2 = np.zeros_like(leg2)
        for g in range(G_r):
            for w in range(W):
                order = np.argsort(np.where(leg2[g, w], pi2[g, w], -1.0))[::-1]
                kept = []
                for idx in order:
                    if not leg2[g, w, idx]:
                        continue
                    if len(kept) < 2 or (len(kept) < cfg.foe_support_max_k and pi2[g, w, idx] >= cfg.foe_support_thresh):
                        kept.append(int(idx))
                if not kept:
                    kept = [int(np.argmax(leg2[g, w]))]
                supp2[g, w, kept] = True

        C1 = max(1, int(cfg.crn_rolls))
        d1_par, d1_side, d1_ame, d1_aopp, d1_g, d1_w, d1_i, d1_j, d1_seed = [], [], [], [], [], [], [], [], []
        for g in range(G_r):
            my_acts = np.flatnonzero(supp1[g])
            sd = int(sides_r[g])
            for w in range(W):
                foe_acts = np.flatnonzero(supp2[g, w])
                rid = int(root_ids_gw[g, w])
                # CRN seeds shared across own actions `i` for each `(g, w, j, c)`!
                seeds_jc = _nonzero_seeds((len(foe_acts), C1), self.rng).numpy()
                for ji, j_act in enumerate(foe_acts):
                    for c_idx in range(C1):
                        sc = int(seeds_jc[ji, c_idx])
                        for i_act in my_acts:
                            d1_par.append(rid)
                            d1_side.append(sd)
                            d1_ame.append(int(i_act))
                            d1_aopp.append(int(j_act))
                            d1_g.append(g)
                            d1_w.append(w)
                            d1_i.append(int(i_act))
                            d1_j.append(int(j_act))
                            d1_seed.append(sc)

        M1 = len(d1_par)
        if M1 == 0:
            return pi1
        d1_g_a = np.asarray(d1_g, dtype=np.int64)
        d1_w_a = np.asarray(d1_w, dtype=np.int64)
        d1_i_a = np.asarray(d1_i, dtype=np.int64)
        d1_j_a = np.asarray(d1_j, dtype=np.int64)
        d1_side_a = np.asarray(d1_side, dtype=np.int64)
        d1_ame_a = np.asarray(d1_ame, dtype=np.uint8)
        d1_aopp_a = np.asarray(d1_aopp, dtype=np.uint8)
        d1_slots = np.arange(base_slot, base_slot + M1, dtype=np.int32)
        if base_slot + M1 > self._reserved_cap:
            raise RuntimeError(f"d2_parallel_tree: reserved {self._reserved_cap} < d1 end {base_slot + M1}")

        a1_d1 = np.where(d1_side_a == 0, d1_ame_a, d1_aopp_a).astype(np.uint8)
        a2_d1 = np.where(d1_side_a == 0, d1_aopp_a, d1_ame_a).astype(np.uint8)
        obs_d1 = env.tree_step(
            torch.from_numpy(np.asarray(d1_par, dtype=np.int32)),
            torch.from_numpy(d1_slots),
            torch.from_numpy(a1_d1),
            torch.from_numpy(a2_d1),
            torch.from_numpy(np.asarray(d1_seed, dtype=np.int64)),
        )

        d1_vals = np.zeros(M1, dtype=np.float64)
        ended_d1 = obs_d1["ended"].numpy().astype(bool)
        if np.any(ended_d1):
            out1 = obs_d1["outcome"].numpy().astype(np.float64)
            out1 = np.where(np.abs(out1) <= 1.0, out1, 0.0)
            d1_vals[ended_d1] = np.where(d1_side_a[ended_d1] == 0, out1[ended_d1], -out1[ended_d1])

        alive_idx = np.flatnonzero(~ended_d1)
        N_al = len(alive_idx)
        if N_al > 0:
            my_r1 = 2 * alive_idx + d1_side_a[alive_idx]
            op_r1 = 2 * alive_idx + (1 - d1_side_a[alive_idx])
            lg1_d1_t, v1_d1_t = self.runner.policy_and_value(obs_d1["ids"], obs_d1["floats"], obs_d1["legal"], rows=my_r1)
            lg1_d1 = lg1_d1_t.numpy()
            v1_d1 = v1_d1_t.numpy().astype(np.float64)
            if cfg.epistemic_lcb_c > 0.0:
                lg2_d1_t, v2_d1_t = self.runner.policy_and_value(obs_d1["ids"], obs_d1["floats"], obs_d1["legal"], rows=op_r1)
                lg2_d1 = lg2_d1_t.numpy()
                v2_d1 = v2_d1_t.numpy().astype(np.float64)
                v_d1_net = 0.5 * (v1_d1 - v2_d1) - float(cfg.epistemic_lcb_c) * np.abs(v1_d1 + v2_d1)
            else:
                lg2_d1 = self.runner.policy(obs_d1["ids"], obs_d1["floats"], obs_d1["legal"], rows=op_r1).numpy()
                v_d1_net = v1_d1

            val1_b = obs_d1["valid"][my_r1].numpy().astype(bool)
            frc1_b = obs_d1["forced"][my_r1].numpy().astype(bool)
            leg1_d1 = obs_d1["legal"][my_r1].numpy().astype(bool)
            no_m1 = (~val1_b) | (leg1_d1.sum(axis=-1) == 0)
            if np.any(no_m1):
                leg1_d1[no_m1] = False
                leg1_d1[no_m1, 0] = True
            p1_d1 = _softmax_np(lg1_d1, leg1_d1)

            val2_b = obs_d1["valid"][op_r1].numpy().astype(bool)
            frc2_b = obs_d1["forced"][op_r1].numpy().astype(bool)
            leg2_d1 = obs_d1["legal"][op_r1].numpy().astype(bool)
            no_o1 = (~val2_b) | (leg2_d1.sum(axis=-1) == 0)
            if np.any(no_o1):
                leg2_d1[no_o1] = False
                leg2_d1[no_o1, 0] = True
            p2_d1 = _softmax_np(lg2_d1, leg2_d1)

            # Pick top-k1 x top-k2 actions at every alive Depth-1 node (fully vectorized top-k!)
            K_d2 = max(1, min(9, int(cfg.d2_k)))
            s1_key = np.where(leg1_d1, p1_d1, -1.0)
            s2_key = np.where(leg2_d1, p2_d1, -1.0)
            ord1 = np.argsort(s1_key, axis=-1)[:, ::-1][:, :K_d2]   # [N_al, K_d2]
            ord2 = np.argsort(s2_key, axis=-1)[:, ::-1][:, :K_d2]   # [N_al, K_d2]
            ar_al = np.arange(N_al)[:, None]
            sub_leg1 = leg1_d1[ar_al, ord1]                         # [N_al, K_d2]
            sub_leg2 = leg2_d1[ar_al, ord2]                         # [N_al, K_d2]
            # Collapse forced / no-decision players to a single slot so we don't waste Depth-2 leaves
            only1 = frc1_b | (~val1_b)
            only2 = frc2_b | (~val2_b)
            if np.any(only1):
                sub_leg1[only1, 1:] = False
            if np.any(only2):
                sub_leg2[only2, 1:] = False
            sub_p1 = np.where(sub_leg1, p1_d1[ar_al, ord1], 0.0)
            sub_p1 = sub_p1 / np.maximum(sub_p1.sum(axis=-1, keepdims=True), 1e-30)
            sub_p2 = np.where(sub_leg2, p2_d1[ar_al, ord2], 0.0)
            sub_p2 = sub_p2 / np.maximum(sub_p2.sum(axis=-1, keepdims=True), 1e-30)

            # Expand all valid (u, k1, k2) Depth-2 pairs in ONE vectorized pass!
            pair_mask = sub_leg1[:, :, None] & sub_leg2[:, None, :]  # [N_al, K_d2, K_d2]
            u_idx, k1_idx, k2_idx = np.nonzero(pair_mask)
            d2_par = d1_slots[alive_idx[u_idx]].astype(np.int32)
            d2_sides = d1_side_a[alive_idx[u_idx]].astype(np.int64)
            d2_ame = ord1[u_idx, k1_idx].astype(np.uint8)
            d2_aopp = ord2[u_idx, k2_idx].astype(np.uint8)
            # CRN dice seed per (u, k2) across k1 for ultra-low variance Depth-2 matrix comparison!
            seed_uk2 = _nonzero_seeds((N_al, K_d2, 1 + max(0, int(cfg.quiesce_max))), self.rng).numpy()
            d2_seeds = seed_uk2[u_idx, k2_idx]

            d2_vals = self._rollout_from_cells(
                env, d2_par, d2_sides, d2_ame, d2_aopp,
                depth=1, base_slot=base_slot + M1,
                step_seeds=d2_seeds,
                quiesce_max=cfg.quiesce_max,
                quiesce_v2=cfg.quiesce_v2,
                epistemic_lcb_c=cfg.epistemic_lcb_c,
            )

            M2_mat = np.zeros((N_al, K_d2, K_d2), dtype=np.float64)
            M2_mat[u_idx, k1_idx, k2_idx] = d2_vals
            # Non-paranoid prior-weighted Expectimax backup (avoids minimax critic-noise exploitation!)
            v_eq = _solve_expectimax(M2_mat, sub_p1, sub_p2, sub_leg1, sub_leg2, beta=cfg.d2_beta)
            nb = float(cfg.d2_net_blend)
            d1_vals[alive_idx] = (1.0 - nb) * v_eq + nb * v_d1_net

        # Aggregate Depth-1 backed values into root payoff tensor Q [G_r, W, 9, 9] & non-paranoid Expectimax root
        tot = np.zeros((G_r, W, 9, 9), dtype=np.float64)
        cnt = np.zeros((G_r, W, 9, 9), dtype=np.float64)
        np.add.at(tot, (d1_g_a, d1_w_a, d1_i_a, d1_j_a), d1_vals)
        np.add.at(cnt, (d1_g_a, d1_w_a, d1_i_a, d1_j_a), 1.0)
        Q_gw = np.where(cnt > 0, tot / np.maximum(cnt, 1.0), 0.0)
        p2_s = np.where(supp2, pi2, 0.0)
        p2_s = p2_s / np.maximum(p2_s.sum(axis=-1, keepdims=True), 1e-30)
        q_gw = np.einsum("gwij,gwj->gwi", Q_gw, p2_s)  # [G_r, W, 9]
        if world_weights is not None:
            ww = world_weights / np.maximum(world_weights.sum(axis=-1, keepdims=True), 1e-30)
            q_root = np.einsum("gw,gwi->gi", ww, q_gw)
        else:
            q_root = q_gw.mean(axis=1)
        m1, lam1 = combined_magnet_logp(
            pi1, supp1, alpha=cfg.alpha, beta=cfg.beta,
            magnet_kind=cfg.magnet_kind, prior_temp=cfg.own_prior_temp,
        )
        return _softmax_np(m1 + q_root / lam1, supp1)

    # --- Round-6 Engine A2: 10,000+-Leaf Depth-3 GPU-Parallel Expectimax Tree (1.37 NN evals/leaf!) ---
    def _run_d3_parallel_expectimax(
        self,
        env,
        root_ids_gw: np.ndarray,
        sides_r: np.ndarray,
        leg1: np.ndarray,
        pi1: np.ndarray,
        leg2: np.ndarray,
        pi2: np.ndarray,
        own_mv_ids: np.ndarray | None,
        *,
        world_weights: np.ndarray | None = None,
        base_slot: int,
    ) -> np.ndarray:
        """100%-vectorized 3-ply GPU-parallel Expectimax tree (~10,000-14,000 leaves in ~14k NN evals!).

        - Depth 1: `W=16` belief worlds x top-4 own x top-3 opp (~192 nodes/game) -> 1 Zig step + 1 GPU pol/val
        - Depth 2: top-3 own x top-3 opp per alive D1 node (~1,728 nodes/game) -> 1 Zig step + 1 GPU pol/val
        - Depth 3: top-3 own x top-2 opp per alive D2 node (~10,368 leaves/game!) -> 1 Zig step + 1 GPU value
        - Backup : Pure non-paranoid prior-weighted Ataraxos/Expectimax (D3 -> D2 -> D1 -> Root) in <2 ms!
        """
        cfg = self.cfg
        G_r, W = root_ids_gw.shape
        supp1 = self._build_own_support(leg1, pi1, own_mv_ids)
        supp2 = np.zeros_like(leg2)
        for g in range(G_r):
            for w in range(W):
                order = np.argsort(np.where(leg2[g, w], pi2[g, w], -1.0))[::-1]
                kept = []
                for idx in order:
                    if not leg2[g, w, idx]:
                        continue
                    if len(kept) < 2 or (len(kept) < cfg.foe_support_max_k and pi2[g, w, idx] >= cfg.foe_support_thresh):
                        kept.append(int(idx))
                if not kept:
                    kept = [int(np.argmax(leg2[g, w]))]
                supp2[g, w, kept] = True

        # --- Depth 1 expansion ---
        d1_par, d1_side, d1_ame, d1_aopp, d1_g, d1_w, d1_i, d1_j, d1_seed = [], [], [], [], [], [], [], [], []
        for g in range(G_r):
            my_acts = np.flatnonzero(supp1[g])
            sd = int(sides_r[g])
            for w in range(W):
                foe_acts = np.flatnonzero(supp2[g, w])
                rid = int(root_ids_gw[g, w])
                seeds_j = _nonzero_seeds((len(foe_acts),), self.rng).numpy()
                for ji, j_act in enumerate(foe_acts):
                    sj = int(seeds_j[ji])
                    for i_act in my_acts:
                        d1_par.append(rid)
                        d1_side.append(sd)
                        d1_ame.append(int(i_act))
                        d1_aopp.append(int(j_act))
                        d1_g.append(g)
                        d1_w.append(w)
                        d1_i.append(int(i_act))
                        d1_j.append(int(j_act))
                        d1_seed.append(sj)

        M1 = len(d1_par)
        if M1 == 0:
            return pi1
        d1_g_a = np.asarray(d1_g, dtype=np.int64)
        d1_w_a = np.asarray(d1_w, dtype=np.int64)
        d1_i_a = np.asarray(d1_i, dtype=np.int64)
        d1_j_a = np.asarray(d1_j, dtype=np.int64)
        d1_side_a = np.asarray(d1_side, dtype=np.int64)
        d1_ame_a = np.asarray(d1_ame, dtype=np.uint8)
        d1_aopp_a = np.asarray(d1_aopp, dtype=np.uint8)
        d1_slots = np.arange(base_slot, base_slot + M1, dtype=np.int32)

        obs_d1 = env.tree_step(
            torch.from_numpy(np.asarray(d1_par, dtype=np.int32)),
            torch.from_numpy(d1_slots),
            torch.from_numpy(np.where(d1_side_a == 0, d1_ame_a, d1_aopp_a).astype(np.uint8)),
            torch.from_numpy(np.where(d1_side_a == 0, d1_aopp_a, d1_ame_a).astype(np.uint8)),
            torch.from_numpy(np.asarray(d1_seed, dtype=np.int64)),
        )

        def _extract_topk(obs_x, al_idx, sides_al, k1_max: int, k2_max: int, *, dual_val: bool = False):
            N_a = len(al_idx)
            my_r = 2 * al_idx + sides_al
            op_r = 2 * al_idx + (1 - sides_al)
            lg1_t, v1_t = self.runner.policy_and_value(obs_x["ids"], obs_x["floats"], obs_x["legal"], rows=my_r)
            lg1 = lg1_t.numpy()
            v1 = v1_t.numpy().astype(np.float64)
            if dual_val and cfg.epistemic_lcb_c > 0.0:
                lg2_t, v2_t = self.runner.policy_and_value(obs_x["ids"], obs_x["floats"], obs_x["legal"], rows=op_r)
                lg2 = lg2_t.numpy()
                v2 = v2_t.numpy().astype(np.float64)
                v_net = 0.5 * (v1 - v2) - float(cfg.epistemic_lcb_c) * np.abs(v1 + v2)
            else:
                lg2 = self.runner.policy(obs_x["ids"], obs_x["floats"], obs_x["legal"], rows=op_r).numpy()
                v_net = v1

            v1_b = obs_x["valid"][my_r].numpy().astype(bool)
            f1_b = obs_x["forced"][my_r].numpy().astype(bool)
            l1_b = obs_x["legal"][my_r].numpy().astype(bool)
            nm1 = (~v1_b) | (l1_b.sum(axis=-1) == 0)
            if np.any(nm1):
                l1_b[nm1] = False
                l1_b[nm1, 0] = True
            p1_a = _softmax_np(lg1, l1_b)

            v2_b = obs_x["valid"][op_r].numpy().astype(bool)
            f2_b = obs_x["forced"][op_r].numpy().astype(bool)
            l2_b = obs_x["legal"][op_r].numpy().astype(bool)
            nm2 = (~v2_b) | (l2_b.sum(axis=-1) == 0)
            if np.any(nm2):
                l2_b[nm2] = False
                l2_b[nm2, 0] = True
            p2_a = _softmax_np(lg2, l2_b)

            ord1 = np.argsort(np.where(l1_b, p1_a, -1.0), axis=-1)[:, ::-1][:, :k1_max]
            ord2 = np.argsort(np.where(l2_b, p2_a, -1.0), axis=-1)[:, ::-1][:, :k2_max]
            ar = np.arange(N_a)[:, None]
            sl1 = l1_b[ar, ord1]
            sl2 = l2_b[ar, ord2]
            o1 = f1_b | (~v1_b)
            o2 = f2_b | (~v2_b)
            if np.any(o1):
                sl1[o1, 1:] = False
            if np.any(o2):
                sl2[o2, 1:] = False
            sp1 = np.where(sl1, p1_a[ar, ord1], 0.0)
            sp1 = sp1 / np.maximum(sp1.sum(axis=-1, keepdims=True), 1e-30)
            sp2 = np.where(sl2, p2_a[ar, ord2], 0.0)
            sp2 = sp2 / np.maximum(sp2.sum(axis=-1, keepdims=True), 1e-30)
            return ord1, ord2, sl1, sl2, sp1, sp2, v_net

        d1_vals = np.zeros(M1, dtype=np.float64)
        end1 = obs_d1["ended"].numpy().astype(bool)
        if np.any(end1):
            o1 = obs_d1["outcome"].numpy().astype(np.float64)
            o1 = np.where(np.abs(o1) <= 1.0, o1, 0.0)
            d1_vals[end1] = np.where(d1_side_a[end1] == 0, o1[end1], -o1[end1])

        al1 = np.flatnonzero(~end1)
        N1 = len(al1)
        if N1 > 0:
            K2 = max(1, min(9, int(cfg.d2_k)))
            ord1_d1, ord2_d1, sl1_d1, sl2_d1, sp1_d1, sp2_d1, v1_net = _extract_topk(obs_d1, al1, d1_side_a[al1], K2, K2)

            # --- Depth 2 expansion ---
            pm2 = sl1_d1[:, :, None] & sl2_d1[:, None, :]
            u1, k1_2, k2_2 = np.nonzero(pm2)
            M2 = len(u1)
            d2_slots = np.arange(base_slot + M1, base_slot + M1 + M2, dtype=np.int32)
            d2_side_a = d1_side_a[al1[u1]]
            d2_ame_a = ord1_d1[u1, k1_2].astype(np.uint8)
            d2_aopp_a = ord2_d1[u1, k2_2].astype(np.uint8)
            seeds_d2 = _nonzero_seeds((N1, K2), self.rng).numpy()[u1, k2_2]

            obs_d2 = env.tree_step(
                torch.from_numpy(d1_slots[al1[u1]]),
                torch.from_numpy(d2_slots),
                torch.from_numpy(np.where(d2_side_a == 0, d2_ame_a, d2_aopp_a).astype(np.uint8)),
                torch.from_numpy(np.where(d2_side_a == 0, d2_aopp_a, d2_ame_a).astype(np.uint8)),
                torch.from_numpy(seeds_d2.astype(np.int64)),
            )

            d2_vals = np.zeros(M2, dtype=np.float64)
            end2 = obs_d2["ended"].numpy().astype(bool)
            if np.any(end2):
                o2 = obs_d2["outcome"].numpy().astype(np.float64)
                o2 = np.where(np.abs(o2) <= 1.0, o2, 0.0)
                d2_vals[end2] = np.where(d2_side_a[end2] == 0, o2[end2], -o2[end2])

            al2 = np.flatnonzero(~end2)
            N2 = len(al2)
            if N2 > 0:
                K3_me, K3_opp = min(3, K2), min(2, K2)
                ord1_d2, ord2_d2, sl1_d2, sl2_d2, sp1_d2, sp2_d2, v2_net = _extract_topk(obs_d2, al2, d2_side_a[al2], K3_me, K3_opp)

                # --- Depth 3 leaf expansion (~10k-14k leaves/game -> 1 batched GPU value call!) ---
                pm3 = sl1_d2[:, :, None] & sl2_d2[:, None, :]
                u2, k1_3, k2_3 = np.nonzero(pm3)
                d3_par = d2_slots[al2[u2]]
                d3_sides = d2_side_a[al2[u2]]
                d3_ame = ord1_d2[u2, k1_3].astype(np.uint8)
                d3_aopp = ord2_d2[u2, k2_3].astype(np.uint8)
                seeds_d3 = _nonzero_seeds((N2, K3_opp, 1), self.rng).numpy()[u2, k2_3]

                d3_leaf_vals = self._rollout_from_cells(
                    env, d3_par, d3_sides, d3_ame, d3_aopp,
                    depth=1, base_slot=base_slot + M1 + M2,
                    step_seeds=seeds_d3,
                    epistemic_lcb_c=cfg.epistemic_lcb_c,
                )

                M3_mat = np.zeros((N2, K3_me, K3_opp), dtype=np.float64)
                M3_mat[u2, k1_3, k2_3] = d3_leaf_vals
                v2_backed = _solve_expectimax(M3_mat, sp1_d2, sp2_d2, sl1_d2, sl2_d2, beta=cfg.d2_beta)
                nb = float(cfg.d2_net_blend)
                d2_vals[al2] = (1.0 - nb) * v2_backed + nb * v2_net

            M2_mat = np.zeros((N1, K2, K2), dtype=np.float64)
            M2_mat[u1, k1_2, k2_2] = d2_vals
            v1_backed = _solve_expectimax(M2_mat, sp1_d1, sp2_d1, sl1_d1, sl2_d1, beta=cfg.d2_beta)
            nb = float(cfg.d2_net_blend)
            d1_vals[al1] = (1.0 - nb) * v1_backed + nb * v1_net

        # Root non-paranoid Expectimax over posterior-weighted worlds
        tot = np.zeros((G_r, W, 9, 9), dtype=np.float64)
        cnt = np.zeros((G_r, W, 9, 9), dtype=np.float64)
        np.add.at(tot, (d1_g_a, d1_w_a, d1_i_a, d1_j_a), d1_vals)
        np.add.at(cnt, (d1_g_a, d1_w_a, d1_i_a, d1_j_a), 1.0)
        Q_gw = np.where(cnt > 0, tot / np.maximum(cnt, 1.0), 0.0)
        p2_s = np.where(supp2, pi2, 0.0)
        p2_s = p2_s / np.maximum(p2_s.sum(axis=-1, keepdims=True), 1e-30)
        q_gw = np.einsum("gwij,gwj->gwi", Q_gw, p2_s)
        if world_weights is not None:
            ww = world_weights / np.maximum(world_weights.sum(axis=-1, keepdims=True), 1e-30)
            q_root = np.einsum("gw,gwi->gi", ww, q_gw)
        else:
            q_root = q_gw.mean(axis=1)
        m1, lam1 = combined_magnet_logp(
            pi1, supp1, alpha=cfg.alpha, beta=cfg.beta,
            magnet_kind=cfg.magnet_kind, prior_temp=cfg.own_prior_temp,
        )
        return _softmax_np(m1 + q_root / lam1, supp1)

    # --- Round-6 Engine B: Depth-1 Exact Branching + Bandit-Pruned Parallel D=3 Subtree Rollouts ---
    def _run_d1_parallel_rollout(
        self,
        env,
        root_ids_gw: np.ndarray,
        sides_r: np.ndarray,
        leg1: np.ndarray,
        pi1: np.ndarray,
        leg2: np.ndarray,
        pi2: np.ndarray,
        own_mv_ids: np.ndarray | None,
        *,
        world_weights: np.ndarray | None = None,
        base_slot: int,
    ) -> np.ndarray:
        """Treats every Depth-1 joint branch `(w, i, j)` as an independent parallel subtree:
          1. Exhaustively expands all `(w, i, j)` Depth-1 branches in ONE Zig step & scores with GPU `value`.
          2. Prunes dominated opponent replies per `(g, w, i)` keeping union of top-pi2 and worst-Q0 replies.
          3. Fans out `budget` (25,600) parallel `D - 1` (3-ply) subtree rollouts directly from Depth-1 slots.
          4. Backs up exact deep cell averages into root posterior-weighted regularized Nash (`exmmd_solve`).
        """
        cfg = self.cfg
        G_r, W = root_ids_gw.shape
        supp1 = self._build_own_support(leg1, pi1, own_mv_ids)
        supp2 = np.zeros_like(leg2)
        for g in range(G_r):
            for w in range(W):
                order = np.argsort(np.where(leg2[g, w], pi2[g, w], -1.0))[::-1]
                kept = []
                for idx in order:
                    if not leg2[g, w, idx]:
                        continue
                    if len(kept) < 2 or (len(kept) < cfg.foe_support_max_k and pi2[g, w, idx] >= cfg.foe_support_thresh):
                        kept.append(int(idx))
                if not kept:
                    kept = [int(np.argmax(leg2[g, w]))]
                supp2[g, w, kept] = True

        # 1. Exhaustive Depth-1 expansion
        d1_par, d1_side, d1_ame, d1_aopp, d1_g, d1_w, d1_i, d1_j, d1_seed = [], [], [], [], [], [], [], [], []
        for g in range(G_r):
            my_acts = np.flatnonzero(supp1[g])
            sd = int(sides_r[g])
            for w in range(W):
                foe_acts = np.flatnonzero(supp2[g, w])
                rid = int(root_ids_gw[g, w])
                seeds_j = _nonzero_seeds((len(foe_acts),), self.rng).numpy()
                for ji, j_act in enumerate(foe_acts):
                    sj = int(seeds_j[ji])
                    for i_act in my_acts:
                        d1_par.append(rid)
                        d1_side.append(sd)
                        d1_ame.append(int(i_act))
                        d1_aopp.append(int(j_act))
                        d1_g.append(g)
                        d1_w.append(w)
                        d1_i.append(int(i_act))
                        d1_j.append(int(j_act))
                        d1_seed.append(sj)

        M1 = len(d1_par)
        if M1 == 0:
            return pi1
        d1_g_a = np.asarray(d1_g, dtype=np.int64)
        d1_w_a = np.asarray(d1_w, dtype=np.int64)
        d1_i_a = np.asarray(d1_i, dtype=np.int64)
        d1_j_a = np.asarray(d1_j, dtype=np.int64)
        d1_side_a = np.asarray(d1_side, dtype=np.int64)
        d1_ame_a = np.asarray(d1_ame, dtype=np.uint8)
        d1_aopp_a = np.asarray(d1_aopp, dtype=np.uint8)
        d1_slots = np.arange(base_slot, base_slot + M1, dtype=np.int32)
        if base_slot + M1 > self._reserved_cap:
            raise RuntimeError(f"d1_parallel_rollout: reserved {self._reserved_cap} < d1 end {base_slot + M1}")

        a1_d1 = np.where(d1_side_a == 0, d1_ame_a, d1_aopp_a).astype(np.uint8)
        a2_d1 = np.where(d1_side_a == 0, d1_aopp_a, d1_ame_a).astype(np.uint8)
        obs_d1 = env.tree_step(
            torch.from_numpy(np.asarray(d1_par, dtype=np.int32)),
            torch.from_numpy(d1_slots),
            torch.from_numpy(a1_d1),
            torch.from_numpy(a2_d1),
            torch.from_numpy(np.asarray(d1_seed, dtype=np.int64)),
        )

        Q0 = np.zeros((G_r, W, 9, 9), dtype=np.float64)
        slot_map = np.full((G_r, W, 9, 9), -1, dtype=np.int32)
        alive_map = np.zeros((G_r, W, 9, 9), dtype=bool)
        ended_d1 = obs_d1["ended"].numpy().astype(bool)
        d1_v0 = np.zeros(M1, dtype=np.float64)
        if np.any(ended_d1):
            out1 = obs_d1["outcome"].numpy().astype(np.float64)
            out1 = np.where(np.abs(out1) <= 1.0, out1, 0.0)
            d1_v0[ended_d1] = np.where(d1_side_a[ended_d1] == 0, out1[ended_d1], -out1[ended_d1])

        al_idx = np.flatnonzero(~ended_d1)
        al_p1 = np.zeros((M1, 9), dtype=np.float64)
        al_p2 = np.zeros((M1, 9), dtype=np.float64)
        if len(al_idx) > 0:
            my_r1 = 2 * al_idx + d1_side_a[al_idx]
            op_r1 = 2 * al_idx + (1 - d1_side_a[al_idx])
            lg1_t, v1_t = self.runner.policy_and_value(obs_d1["ids"], obs_d1["floats"], obs_d1["legal"], rows=my_r1)
            lg2_t = self.runner.policy(obs_d1["ids"], obs_d1["floats"], obs_d1["legal"], rows=op_r1)
            d1_v0[al_idx] = v1_t.numpy().astype(np.float64)
            l1_m = obs_d1["legal"][my_r1].numpy().astype(bool)
            no_m = l1_m.sum(axis=-1) == 0
            if np.any(no_m):
                l1_m[no_m, 0] = True
            l2_m = obs_d1["legal"][op_r1].numpy().astype(bool)
            no_o = (~obs_d1["valid"][op_r1].numpy().astype(bool)) | (l2_m.sum(axis=-1) == 0)
            if np.any(no_o):
                l2_m[no_o] = False
                l2_m[no_o, 0] = True
            al_p1[al_idx] = _softmax_np(lg1_t.numpy(), l1_m)
            al_p2[al_idx] = _softmax_np(lg2_t.numpy(), l2_m)

        Q0[d1_g_a, d1_w_a, d1_i_a, d1_j_a] = d1_v0
        slot_map[d1_g_a, d1_w_a, d1_i_a, d1_j_a] = np.arange(M1, dtype=np.int32)
        alive_map[d1_g_a, d1_w_a, d1_i_a, d1_j_a] = ~ended_d1

        # 2. Allocate `budget` parallel D-1 subtree rollouts directly from alive Depth-1 slots
        rem_depth = max(1, int(cfg.depth) - 1)
        budget = max(16, int(cfg.budget))
        k2_keep = max(2, int(cfg.d1_keep_k2))
        r_par, r_side, r_ame, r_aopp, r_g, r_w, r_i, r_j = [], [], [], [], [], [], [], []
        for g in range(G_r):
            my_acts = np.flatnonzero(supp1[g])
            if len(my_acts) == 0:
                continue
            wg = world_weights[g] if world_weights is not None else np.full(W, 1.0 / float(W), dtype=np.float64)
            wg = wg / max(float(wg.sum()), 1e-30)
            # Build candidate alive Depth-1 subtrees `(w, i, j)` with importance weights
            cand_m1, cand_w, cand_i, cand_j, cand_wt = [], [], [], [], []
            for w in range(W):
                foe_acts = np.flatnonzero(supp2[g, w])
                if len(foe_acts) == 0:
                    continue
                for i_act in my_acts:
                    # Union of top-pi2 replies and worst-Q0 replies so tactical counters are NEVER pruned!
                    ord_pi = foe_acts[np.argsort(pi2[g, w, foe_acts])[::-1]]
                    ord_q = foe_acts[np.argsort(Q0[g, w, i_act, foe_acts])]
                    chosen: list[int] = []
                    for a in ord_pi[: max(1, k2_keep // 2)]:
                        if int(a) not in chosen:
                            chosen.append(int(a))
                    for a in ord_q:
                        if len(chosen) >= k2_keep:
                            break
                        if int(a) not in chosen:
                            chosen.append(int(a))
                    for j_act in chosen:
                        if alive_map[g, w, i_act, j_act]:
                            m1_idx = int(slot_map[g, w, i_act, j_act])
                            wt_ij = float(wg[w]) * (0.65 * float(pi2[g, w, j_act]) + 0.35 / float(len(chosen)))
                            cand_m1.append(m1_idx)
                            cand_w.append(w)
                            cand_i.append(int(i_act))
                            cand_j.append(j_act)
                            cand_wt.append(max(wt_ij, 1e-6))
            if not cand_m1:
                continue
            cw = np.asarray(cand_wt, dtype=np.float64)
            cw = cw / cw.sum()
            # Stratified integer allocation totaling `budget` across alive Depth-1 subtrees
            raw_cnt = cw * float(budget)
            n_alloc = np.floor(raw_cnt).astype(np.int64)
            n_alloc = np.maximum(n_alloc, 1)
            # Trim or top-up to hit ~budget cleanly
            if n_alloc.sum() > budget:
                scale = float(budget) / float(n_alloc.sum())
                n_alloc = np.maximum(1, np.rint(n_alloc * scale).astype(np.int64))
            tot_g = int(n_alloc.sum())
            rep_idx = np.repeat(np.arange(len(cand_m1), dtype=np.int64), n_alloc)
            m1_rep = np.asarray(cand_m1, dtype=np.int64)[rep_idx]
            # Sample first step of the D-1 subtree rollout from Depth-1 policies `al_p1`/`al_p2`
            cdf1 = np.cumsum(al_p1[m1_rep], axis=-1); cdf1[:, -1] = 1.0
            cdf2 = np.cumsum(al_p2[m1_rep], axis=-1); cdf2[:, -1] = 1.0
            a_m = (self.rng.random((tot_g, 1)) > cdf1).sum(axis=-1).clip(0, 8).astype(np.uint8)
            a_o = (self.rng.random((tot_g, 1)) > cdf2).sum(axis=-1).clip(0, 8).astype(np.uint8)
            r_par.append(d1_slots[m1_rep])
            r_side.append(np.full(tot_g, int(sides_r[g]), dtype=np.int64))
            r_ame.append(a_m)
            r_aopp.append(a_o)
            r_g.append(np.full(tot_g, g, dtype=np.int64))
            r_w.append(np.asarray(cand_w, dtype=np.int64)[rep_idx])
            r_i.append(np.asarray(cand_i, dtype=np.int64)[rep_idx])
            r_j.append(np.asarray(cand_j, dtype=np.int64)[rep_idx])

        tot = np.zeros((G_r, 1, W, 9, 9), dtype=np.float64)
        cnt = np.zeros((G_r, 1, W, 9, 9), dtype=np.float64)
        # Seed with Depth-1 evaluations (weight 1.0) so pruned/terminal branches have exact values
        tot[:, 0] = Q0
        cnt[:, 0] = np.where(supp1[:, None, :, None] & supp2[:, :, None, :], 1.0, 0.0)

        if r_par:
            rp_a = np.concatenate(r_par)
            rs_a = np.concatenate(r_side)
            rm_a = np.concatenate(r_ame)
            ro_a = np.concatenate(r_aopp)
            rg_a = np.concatenate(r_g)
            rw_a = np.concatenate(r_w)
            ri_a = np.concatenate(r_i)
            rj_a = np.concatenate(r_j)
            sub_vals = self._rollout_from_cells(
                env, rp_a, rs_a, rm_a, ro_a,
                depth=rem_depth, base_slot=base_slot + M1,
                epistemic_lcb_c=cfg.epistemic_lcb_c,
            )
            np.add.at(tot, (rg_a, 0, rw_a, ri_a, rj_a), sub_vals)
            np.add.at(cnt, (rg_a, 0, rw_a, ri_a, rj_a), 1.0)

        Q_gw = np.where(cnt[:, 0] > 0, tot[:, 0] / np.maximum(cnt[:, 0], 1.0), 0.0)
        p2_s = np.where(supp2, pi2, 0.0)
        p2_s = p2_s / np.maximum(p2_s.sum(axis=-1, keepdims=True), 1e-30)
        q_gw = np.einsum("gwij,gwj->gwi", Q_gw, p2_s)
        if world_weights is not None:
            ww = world_weights / np.maximum(world_weights.sum(axis=-1, keepdims=True), 1e-30)
            q_root = np.einsum("gw,gwi->gi", ww, q_gw)
        else:
            q_root = q_gw.mean(axis=1)
        m1, lam1 = combined_magnet_logp(
            pi1, supp1, alpha=cfg.alpha, beta=cfg.beta,
            magnet_kind=cfg.magnet_kind, prior_temp=cfg.own_prior_temp,
        )
        return _softmax_np(m1 + q_root / lam1, supp1)

    # --- Round-6 Engine C: Gumbel Sequential Halving + Online Opponent Best-Response (100% Parallel Rounds) ---
    def _run_gumbel_sh(
        self,
        env,
        root_ids_gw: np.ndarray,
        sides_r: np.ndarray,
        leg1: np.ndarray,
        pi1: np.ndarray,
        leg2: np.ndarray,
        pi2: np.ndarray,
        own_mv_ids: np.ndarray | None,
        *,
        world_weights: np.ndarray | None = None,
        base_slot: int,
    ) -> np.ndarray:
        """Gumbel Sequential Halving (Danihelka et al., ICLR 2022) + Online Opponent Best-Response.

        Runs `R` (3) 100%-parallel halving rounds (`6 -> 3 -> 2` actions) across `W=32` stratified posterior
        belief worlds with CRN seeds. Between rounds, tilts opponent root sampling `q2[g, w, j]` toward
        empirical worst-case punishing replies (`exp(-eta_foe * E_i[Q[g, w, i, j]])`), giving Ataraxos-level
        GPU parallelism WITH online opponent counterplay!
        """
        cfg = self.cfg
        G_r, W = root_ids_gw.shape
        D = max(1, int(cfg.depth))
        budget = max(16, int(cfg.budget))
        n_rounds = max(2, int(cfg.gumbel_rounds))
        foe_eta = float(cfg.gumbel_foe_eta)

        active = self._build_own_support(leg1, pi1, own_mv_ids)
        m1, lam1 = combined_magnet_logp(
            pi1, active, alpha=cfg.alpha, beta=cfg.beta,
            magnet_kind=cfg.magnet_kind, prior_temp=cfg.own_prior_temp,
        )
        # Optional Gumbel root noise when sampling stochastically (T > 0); deterministic prior when T = 0
        if cfg.sample_temp > 0.0:
            u_g = self.rng.uniform(1e-6, 1.0 - 1e-6, size=(G_r, 9))
            gumbel_noise = -np.log(-np.log(u_g))
        else:
            gumbel_noise = np.zeros((G_r, 9), dtype=np.float64)

        q2_cur = pi2.copy()  # adaptive opponent response [G_r, W, 9]
        cell_tot = np.zeros((G_r, W, 9, 9), dtype=np.float64)
        cell_cnt = np.zeros((G_r, W, 9, 9), dtype=np.float64)
        act_tot = np.zeros((G_r, 9), dtype=np.float64)
        act_cnt = np.zeros((G_r, 9), dtype=np.float64)

        per_round = max(8, budget // n_rounds)
        for rd in range(n_rounds):
            g_list, i_list, w_list, t_list = [], [], [], []
            tr_g_list, tr_w_list = [], []
            cur_tr = 0
            for g in range(G_r):
                acts = np.flatnonzero(active[g])
                k = len(acts)
                if k == 0:
                    continue
                n_tr = max(1, per_round // k)
                t_loc = np.arange(n_tr, dtype=np.int64)
                if world_weights is not None:
                    wg = world_weights[g] / max(float(world_weights[g].sum()), 1e-30)
                    cdf_w = np.cumsum(wg); cdf_w[-1] = 1.0
                    u_w = (((rd * 7 + g) % 19) / (19.0 * float(n_tr)) + (t_loc + 0.5) / float(n_tr)) % 1.0
                    w_tr = np.searchsorted(cdf_w, u_w).clip(0, W - 1).astype(np.int64)
                else:
                    w_tr = (t_loc + rd * 5 + g) % W
                tr_g_list.append(np.full(n_tr, g, dtype=np.int64))
                tr_w_list.append(w_tr)
                n_tot = k * n_tr
                g_list.append(np.full(n_tot, g, dtype=np.int64))
                i_list.append(np.repeat(acts, n_tr))
                w_list.append(np.tile(w_tr, k))
                t_list.append(np.tile(t_loc + cur_tr, k))
                cur_tr += n_tr

            if not g_list:
                break
            tr_g = np.concatenate(tr_g_list)
            tr_w = np.concatenate(tr_w_list)
            p2_tr = q2_cur[tr_g, tr_w]
            cdf2 = np.cumsum(p2_tr, axis=-1); cdf2[:, -1] = 1.0
            tr_j = (self.rng.random((len(tr_g), 1)) > cdf2).sum(axis=-1).clip(0, 8).astype(np.uint8)
            tr_seeds = _nonzero_seeds((len(tr_g), D + max(0, int(cfg.quiesce_max))), self.rng).numpy()

            g_arr = np.concatenate(g_list)
            i_arr = np.concatenate(i_list)
            w_arr = np.concatenate(w_list)
            t_arr = np.concatenate(t_list)
            j_arr = tr_j[t_arr]

            vals = self._rollout_from_cells(
                env, root_ids_gw[g_arr, w_arr].astype(np.int32), sides_r[g_arr].astype(np.int64),
                i_arr.astype(np.uint8), j_arr,
                depth=D, base_slot=base_slot,
                step_seeds=tr_seeds[t_arr],
                quiesce_max=cfg.quiesce_max, quiesce_v2=cfg.quiesce_v2,
                epistemic_lcb_c=cfg.epistemic_lcb_c,
            )
            np.add.at(cell_tot, (g_arr, w_arr, i_arr, j_arr), vals)
            np.add.at(cell_cnt, (g_arr, w_arr, i_arr, j_arr), 1.0)
            np.add.at(act_tot, (g_arr, i_arr), vals)
            np.add.at(act_cnt, (g_arr, i_arr), 1.0)

            # Completed-Q score + Online Opponent Best-Response tilt for next round
            q_act = np.where(act_cnt > 0, act_tot / np.maximum(act_cnt, 1.0), 0.0)
            # Blend empirical online-BR payoff on surviving moves
            if rd < n_rounds - 1:
                score_rd = np.where(active, gumbel_noise + m1 + q_act / lam1, -1e9)
                new_active = np.zeros_like(active)
                for g in range(G_r):
                    cand = np.flatnonzero(active[g])
                    if len(cand) <= 2:
                        new_active[g, cand] = True
                        continue
                    k_next = max(2, (len(cand) + 1) // 2)
                    ord_c = cand[np.argsort(score_rd[g, cand])[::-1]]
                    new_active[g, ord_c[:k_next]] = True
                active = new_active

                # Update opponent response q2[g, w, j] toward worst-case replies against surviving moves
                if foe_eta > 0.0:
                    surv_mask = active[:, None, :, None]  # [G_r, 1, 9, 1]
                    c_surv = np.where(surv_mask, cell_cnt, 0.0)
                    t_surv = np.where(surv_mask, cell_tot, 0.0)
                    j_cnt = c_surv.sum(axis=2)             # [G_r, W, 9]
                    j_mean = np.where(j_cnt > 0, t_surv.sum(axis=2) / np.maximum(j_cnt, 1.0), 0.0)
                    # Shrink toward 0 when j has few observations so noisy single rolls don't over-tilt
                    j_shrunk = j_mean * (j_cnt / (j_cnt + 4.0))
                    lp2_base = np.where(leg2, np.log(np.maximum(pi2, 1e-30)), -1e9)
                    q2_cur = _softmax_np(lp2_base - foe_eta * j_shrunk, leg2)

        q_fin = np.where(act_cnt > 0, act_tot / np.maximum(act_cnt, 1.0), 0.0)
        return _softmax_np(gumbel_noise + m1 + q_fin / lam1, active)
