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
    whole_teams: bool = True         # env.set_team_det(True) for coherent Gen 1 OU determinizations
    # Causal belief-model determinization & symmetric A x B Bayesian types (oak 3x3)
    use_belief: bool = False         # use BatchedBeliefTracker + pkrl_tree_root_belief instead of pool rejection
    own_types: int = 1               # A: 1 = only real team A0; 3 = [A0 (real), A1, A2] opponent-POV own types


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

ALL_VARIANTS: tuple[str, ...] = ROUND1_VARIANTS + ROUND2_VARIANTS + BELIEF_VARIANTS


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
    Qw2 = Q * w2[None, None, :, None, None]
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
        pw = w2[None, :, None] * p2_at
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
    Qw2 = Q * w2[None, None, :, None, None]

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


# --------------------------------------------------------------------------- #
# Batched Model Wrapper (OakRby5Model / LoxiasModel compiled fast paths)
# --------------------------------------------------------------------------- #

class StatelessNetRunner:
    """Compiled, static-bucketed GPU evaluator for OakRby5Model / LoxiasModel (`policy_only` + `value_only`)."""

    def __init__(self, model: torch.nn.Module, device: torch.device, *, batch_size: int = 4096, compile_mode: str = "auto"):
        self.model = model.eval()
        self.device = device
        self.amp = device.type == "cuda"
        self.batch_size = int(batch_size)
        self.arch = getattr(model.cfg, "arch", "")
        self.eval_calls = 0
        self.eval_rows = 0

        is_oak = self.arch == "oak_rby5"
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

        self.use_compile = (compile_mode == "on") or (compile_mode == "auto" and device.type == "cuda")
        self._pol_fn = torch.compile(_pol_step) if self.use_compile else _pol_step
        self._val_fn = torch.compile(_val_step) if self.use_compile else _val_step
        # Static power-of-2 padding buckets <= batch_size (at most 4 compiled graphs -> zero recompiles)
        self._buckets = tuple(b for b in (512, 1024, 2048, 4096, 8192) if b < self.batch_size) + (self.batch_size,)

    def _bucket_size(self, n: int) -> int:
        if not self.use_compile:
            return n
        for b in self._buckets:
            if n <= b:
                return b
        return self.batch_size

    def _prep_chunk(
        self,
        ids: torch.Tensor,
        floats: torch.Tensor,
        legal: torch.Tensor,
        sl_rows: torch.Tensor | slice,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        i_c = ids[sl_rows]
        f_c = floats[sl_rows]
        l_c = legal[sl_rows]
        n = int(i_c.shape[0])
        b = self._bucket_size(n)
        if b > n:
            pad = b - n
            i_c = F.pad(i_c, (0, 0, 0, pad))
            f_c = F.pad(f_c, (0, 0, 0, pad))
            l_c = F.pad(l_c, (0, 0, 0, pad))
        # Fix any all-zero legal masks (including padded rows) on CPU so we avoid GPU->CPU syncs
        no_leg = l_c.sum(dim=-1) == 0
        if bool(no_leg.any()):
            l_c = l_c.clone()
            l_c[no_leg, 0] = 1
        i_d = i_c.to(self.device, non_blocking=True)
        f_d = f_c.to(self.device, non_blocking=True)
        l_d = l_c.to(self.device, non_blocking=True)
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


# --------------------------------------------------------------------------- #
# Main GPU-Batched Searcher
# --------------------------------------------------------------------------- #

class BatchedOakSearcher:
    """Runs any of the `OakSearchConfig` variants across `G` concurrent games in lockstep."""

    MAX_ROLLOUT_CHUNK = 32768

    def __init__(self, runner: StatelessNetRunner, cfg: OakSearchConfig, *, seed: int = 12345):
        self.runner = runner
        self.cfg = cfg
        self.rng = np.random.default_rng(seed)
        self._reserved_cap = 0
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
    ) -> np.ndarray:
        """Roll out `M` root cells `(parent_node, a_me, a_opp)` for `depth` turns, returning leaf values [M] in [-1, 1].

        Chunks large batches at `MAX_ROLLOUT_CHUNK` (32768) so tree RAM stays <= ~1.5 GiB and NEVER calls
        `env.tree_reserve` after root nodes have been populated.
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
                )
            return out

        M = M_total
        if base_slot + 2 * M > self._reserved_cap:
            raise RuntimeError(
                f"tree buffer too small ({self._reserved_cap} < {base_slot + 2 * M}); "
                "must pre-reserve BEFORE tree_root/tree_root_belief"
            )
        buf_a = np.arange(base_slot, base_slot + M, dtype=np.int32)
        buf_b = np.arange(base_slot + M, base_slot + 2 * M, dtype=np.int32)

        vals = np.zeros((M,), dtype=np.float64)
        alive = np.ones((M,), dtype=bool)
        sides_t = sides.astype(np.int64)  # 0=P1, 1=P2

        # Turn 0: forced root actions (a_me, a_opp), optional CRN seeds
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
        nxt_buf = buf_b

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

        # Turns 1..depth-1: sample both nets on alive rollouts
        cur_obs = obs
        for _step in range(1, max(1, depth)):
            sub_local = np.flatnonzero(alive[active_idx])
            if len(sub_local) == 0:
                break
            sub_global = active_idx[sub_local]
            K = len(sub_local)
            # Extract valid & non-forced rows for P1 and P2 inside `cur_obs`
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
                lg = self.runner.policy(cur_obs["ids"], cur_obs["floats"], cur_obs["legal"], rows=need_rows).numpy()
                leg = cur_obs["legal"][need_rows].numpy().astype(bool)
                # Optionally adjust opponent rollout temperature (global or per-rollout Spreek regime)
                if opp_temps_per_rollout is not None or opp_rollout_temp != 1.0:
                    roll_g = sub_global[need_pos >> 1]
                    is_opp = (need_pos & 1) != sides_t[roll_g]
                    if np.any(is_opp):
                        if opp_temps_per_rollout is not None:
                            t_opp = opp_temps_per_rollout[roll_g[is_opp]][:, None]
                            lg[is_opp] = lg[is_opp] / t_opp
                        else:
                            lg[is_opp] = lg[is_opp] / float(opp_rollout_temp)
                probs = _softmax_np(lg, leg)
                cdf = np.cumsum(probs, axis=-1)
                cdf[:, -1] = 1.0
                u = self.rng.random((len(need_pos), 1))
                act_both[need_pos] = (u > cdf).sum(axis=-1).clip(0, 8).astype(np.uint8)

            s_k = (
                torch.from_numpy(step_seeds[sub_global, _step].astype(np.int64))
                if step_seeds is not None
                else _nonzero_seeds((K,), self.rng)
            )
            cur_obs = env.tree_step(
                torch.from_numpy(cur_buf[sub_local].astype(np.int32)),
                torch.from_numpy(nxt_buf[:K].astype(np.int32)),
                torch.from_numpy(act_both[0::2]),
                torch.from_numpy(act_both[1::2]),
                s_k,
            )
            cur_buf, nxt_buf = nxt_buf[:K], cur_buf
            active_idx = sub_global
            _check_ended(cur_obs, active_idx)

        # Leaf evaluation for still-alive rollouts
        rem_local = np.flatnonzero(alive[active_idx])
        if len(rem_local) > 0:
            rem_global = active_idx[rem_local]
            s_rem = sides_t[rem_global]
            my_rows = 2 * rem_local + s_rem
            v_me = self.runner.value(cur_obs["ids"], cur_obs["floats"], cur_obs["legal"], rows=my_rows).numpy()
            if dual_pov_leaf:
                opp_rows = 2 * rem_local + (1 - s_rem)
                v_opp = self.runner.value(cur_obs["ids"], cur_obs["floats"], cur_obs["legal"], rows=opp_rows).numpy()
                v_leaf = 0.5 * (v_me - v_opp)
            else:
                v_leaf = v_me
            vals[rem_global] = v_leaf
        return vals

    def search(
        self,
        env,
        obs_live: dict,
        rows: torch.Tensor,
        *,
        belief=None,
    ) -> tuple[torch.Tensor, dict]:
        """Choose actions [len(rows)] uint8 for live rows `rows` using `self.cfg.variant`."""
        cfg = self.cfg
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

        s_rows = rows_np[search_pos]
        s_games = s_rows >> 1
        s_sides = s_rows & 1
        A = max(1, int(cfg.own_types))
        B = max(1, int(cfg.worlds))
        if A > 1 and not cfg.use_belief:
            raise ValueError("own_types > 1 requires use_belief=True and a BatchedBeliefTracker(track_own=True)")
        W_tot = A * B
        N_roots = G * W_tot
        # Pre-reserve enough tree slots for ALL roots + 2x chunked rollout ping-pong buffers BEFORE
        # calling tree_root / tree_root_belief (calling tree_reserve afterward frees and wipes root nodes!).
        if cfg.variant == "support_cfr1p":
            est_M = G * B * 81 * max(1, int(cfg.crn_rolls))
        elif cfg.variant in ("vanilla_ataraxos", "vanilla_ataraxos_belief") or cfg.sh_stages >= 2:
            est_M = G * (max(12, int(cfg.budget)) + 9)
        else:
            est_M = G * (max(8, int(cfg.budget) // max(1, int(cfg.rounds))) + 8)
        self._ensure_tree(env, N_roots + 2 * min(est_M, self.MAX_ROLLOUT_CHUNK) + 128)

        # 1. Create A x B determinized worlds per searching game strictly from searcher's POV
        root_ids = np.arange(N_roots, dtype=np.int32)
        det_games = np.repeat(s_games.astype(np.int32), W_tot)
        det_sides = np.repeat(s_sides.astype(np.uint8), W_tot)
        det_seeds = _nonzero_seeds((N_roots,), self.rng)
        if cfg.use_belief:
            if belief is None:
                raise RuntimeError("cfg.use_belief=True requires passing a BatchedBeliefTracker to search()")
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
                    p_avg = sol_pol_g[gi, wm].mean(axis=0, keepdims=True)
                    leg_g = legal_live[search_pos[gi] : search_pos[gi] + 1]
                    out_act[search_pos[gi]] = select_root_action(
                        p_avg, leg_g, self.rng, clip_k=cfg.clip_k, temp=cfg.sample_temp
                    )[0]
                    still_mask[gi] = False
                    solved_1v1_cnt += 1

        rem_g = np.flatnonzero(still_mask)
        if len(rem_g) == 0:
            return torch.from_numpy(out_act), {"searched": 0, "solved_1v1": solved_1v1_cnt}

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

        # 4. Dispatch to variant solver
        if cfg.variant in ("vanilla_ataraxos", "vanilla_ataraxos_belief"):
            p_final = self._run_vanilla(env, root_ids_gw, sides_r, leg1_0, pi1_0, leg2, pi2, base_slot=N_roots)
        elif cfg.sh_stages >= 2:
            own_mv_ids = obs_live["ids"][t_rows_r, 12:16].numpy()
            q_net = (
                self.runner.q_values(obs_live["ids"], obs_live["floats"], obs_live["legal"], rows=t_rows_r).numpy()
                if cfg.q_shrink_kappa > 0.0
                else None
            )
            p_final = self._run_ataraxos_sh_crn(
                env, root_ids_gw, sides_r, leg1_0, pi1_0, leg2, pi2, own_mv_ids, q_net=q_net, base_slot=N_roots,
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
        out_act[search_pos[rem_g]] = acts_r
        return torch.from_numpy(out_act), {"searched": G_r, "solved_1v1": solved_1v1_cnt}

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

    # --- Round-2 1D Ataraxos: Sequential Halving + CRN + optional @Spreek 3-regime + q_head shrinkage ---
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
        base_slot: int,
    ) -> np.ndarray:
        """2-stage Sequential Halving + Common Random Numbers on 1D Ataraxos.

        When `cfg.spreek_regimes=True`, each paired CRN trial draws from a 3-regime opponent mixture:
          - Regime 0 (50%): self-play `pi2` (T=1.0)
          - Regime 1 (25%): sharp/greedy `pi2` (T=0.35)
          - Regime 2 (25%): broadened trembling-hand `pi2` (T=1.5) + 5% uniform
        Returns are averaged within each regime first (eliminating single-rollout crit noise), then
        scored with a smooth cross-regime downside semideviation penalty (`cfg.spreek_regime_c`).
        """
        cfg = self.cfg
        G_r, W = root_ids_gw.shape
        D = max(1, int(cfg.depth))
        budget = max(12, int(cfg.budget))
        supp1 = self._build_own_support(leg1, pi1, own_mv_ids)
        m1, lam1 = combined_magnet_logp(pi1, supp1, alpha=cfg.alpha, beta=cfg.beta, magnet_kind=cfg.magnet_kind)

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
                q_reg = np.where(cnt_r > 0, tot_r / np.maximum(cnt_r, 1.0), 0.0)  # [G_r, 3, 9]
                # Weight by regime probabilities normalized over observed regimes per (g, i)
                obs_w = np.where(cnt_r > 0, reg_w[None, :, None], 0.0)
                obs_w = obs_w / np.maximum(obs_w.sum(axis=1, keepdims=True), 1e-30)
                q_mean = (obs_w * q_reg).sum(axis=1)                 # [G_r, 9]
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
            return np.where(active_mask, q_eff, -1e9)

        def _eval_stage(active_mask: np.ndarray, stage_budget: int, stage_seed_offset: int) -> None:
            g_list, i_list, w_list, reg_list, t_list = [], [], [], [], []
            # Build paired CRN trials per game: each trial t shares (world w, regime r, foe move j, dice stream) across ALL active actions i!
            trial_g_list, trial_w_list, trial_reg_list = [], [], []
            trial_offsets = np.zeros(G_r, dtype=np.int64)
            cur_trial_tot = 0
            for g in range(G_r):
                acts = np.flatnonzero(active_mask[g])
                k = len(acts)
                if k == 0:
                    continue
                n_trials = max(1, stage_budget // k)
                trial_offsets[g] = cur_trial_tot
                cur_trial_tot += n_trials
                t_local = np.arange(n_trials, dtype=np.int64)
                w_trials = (t_local + stage_seed_offset + g) % W
                if n_reg == 3:
                    # Deterministic balanced 2:1:1 schedule (50% net, 25% sharp, 25% broad)
                    reg_trials = np.where((t_local & 3) < 2, 0, np.where((t_local & 3) == 2, 1, 2))
                else:
                    reg_trials = np.zeros(n_trials, dtype=np.int64)
                trial_g_list.append(np.full(n_trials, g, dtype=np.int64))
                trial_w_list.append(w_trials)
                trial_reg_list.append(reg_trials)

                # Tile each trial across all k active actions (CRN!)
                n_tot = k * n_trials
                g_list.append(np.full(n_tot, g, dtype=np.int64))
                i_list.append(np.repeat(acts, n_trials))
                w_list.append(np.tile(w_trials, k))
                reg_list.append(np.tile(reg_trials, k))
                t_list.append(np.tile(t_local + trial_offsets[g], k))

            if not g_list:
                return
            tr_g = np.concatenate(trial_g_list)
            tr_w = np.concatenate(trial_w_list)
            tr_reg = np.concatenate(trial_reg_list)
            # Sample ONE foe root move j and ONE depth-D dice seed stream per paired trial!
            p2_tr = pi2_reg[tr_reg, tr_g, tr_w]                      # [T_tot, 9]
            cdf2 = np.cumsum(p2_tr, axis=-1)
            cdf2[:, -1] = 1.0
            u2 = self.rng.random((len(tr_g), 1))
            tr_j = (u2 > cdf2).sum(axis=-1).clip(0, 8).astype(np.uint8)
            tr_seeds = _nonzero_seeds((len(tr_g), D), self.rng).numpy()  # [T_tot, D]

            g_arr = np.concatenate(g_list)
            i_arr = np.concatenate(i_list)
            w_arr = np.concatenate(w_list)
            reg_arr = np.concatenate(reg_list)
            t_arr = np.concatenate(t_list)

            r_parents = root_ids_gw[g_arr, w_arr].astype(np.int32)
            r_sides = sides_r[g_arr].astype(np.int64)
            j_arr = tr_j[t_arr]
            seeds_arr = tr_seeds[t_arr]
            opp_temps = reg_roll_temps[reg_arr] if cfg.spreek_regimes else None

            vals = self._rollout_from_cells(
                env, r_parents, r_sides, i_arr.astype(np.uint8), j_arr,
                depth=D, base_slot=base_slot, dual_pov_leaf=cfg.dual_pov_leaf,
                step_seeds=seeds_arr, opp_temps_per_rollout=opp_temps,
            )
            np.add.at(tot_r, (g_arr, reg_arr, i_arr), vals)
            np.add.at(cnt_r, (g_arr, reg_arr, i_arr), 1.0)

        # Stage 1: evaluate all support moves (~50% budget)
        b1 = budget // 2 if cfg.sh_stages >= 2 else budget
        _eval_stage(supp1, b1, stage_seed_offset=0)

        # Stage 2: halve to top `sh_keep_k2` moves by KL-regularized score `m1 + q1 / lam1` (~50% budget)
        if cfg.sh_stages >= 2:
            q_s1 = _score_actions(supp1)
            score_s1 = np.where(supp1, m1 + q_s1 / lam1, -1e9)
            k2 = max(2, int(cfg.sh_keep_k2))
            supp2 = np.zeros_like(supp1)
            for g in range(G_r):
                cand = np.flatnonzero(supp1[g])
                if len(cand) <= k2:
                    supp2[g, cand] = True
                else:
                    top_local = cand[np.argsort(score_s1[g, cand])[::-1][:k2]]
                    supp2[g, top_local] = True
            _eval_stage(supp2, budget - b1, stage_seed_offset=W // 2)

        q_fin = _score_actions(supp1)
        return _softmax_np(m1 + q_fin / lam1, supp1)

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
