"""Selective Shrink-and-Perturb (+ optional v5 -> v6.5 LoxiasModel architecture upgrade).

Applies Ash & Adams (NeurIPS 2020) Shrink-and-Perturb per module tier:
    theta_new = lam * theta_old + (1 - lam) * theta_init
keeping low-level Gen 1 embeddings/inputs/lower blocks mostly intact while resetting plasticity
in upper transformer blocks and value/policy/aux heads to escape converged RL local minima.

Usage:
    python selfplay/py/perturb_ckpt.py SRC_CKPT OUT_CKPT [options]
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
import sys

import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from loxias_model import LoxiasConfig, LoxiasModel, upgrade_policy_state_dict_to_mole  # noqa: E402
from model import count_parameters  # noqa: E402


def _tier_lambda(
    name: str,
    trunk_from: int,
    keep_low: float,
    keep_upper: float,
    keep_value: float,
    keep_policy: float,
    keep_aux: float,
) -> tuple[str, float]:
    if name.startswith("value_head.") or name == "global_token":
        return "value", keep_value
    if name.startswith(("move_head.", "switch_head.", "move_mlp.", "switch_mlp.", "policy_gate.")) or name == "role":
        return "policy", keep_policy
    if name.startswith(("oppact.", "katago_", "belief_species.", "belief_moves.")):
        return "aux", keep_aux
    if name.startswith(("belief_sp_in.", "belief_mv_in.")):
        # Preserve zero-init residual gates on fresh/upgraded belin modules cleanly
        return "belin_gate", 1.0
    if name == "final_norm" or name.startswith("final_norm."):
        return "upper", keep_upper
    if name.startswith("blocks."):
        idx = int(name.split(".")[1])
        if idx >= trunk_from:
            return "upper", keep_upper
        return "low", keep_low
    return "low", keep_low


def perturb_state_dict(
    src_cfg: dict,
    src_sd: dict[str, torch.Tensor],
    *,
    upgrade_v65: bool = True,
    belief_layer: int = 3,
    softcap: float = 30.0,
    trunk_from: int = 4,
    keep_low: float = 0.92,
    keep_upper: float = 0.55,
    keep_value: float = 0.35,
    keep_policy: float = 0.70,
    keep_aux: float = 0.50,
    policy_experts: int = 0,
    policy_hidden: int = 0,
    seed: int = 0,
) -> tuple[LoxiasConfig, dict[str, torch.Tensor], dict]:
    """Upgrade (if requested) and selectively shrink-and-perturb a LoxiasModel state dict."""
    if upgrade_v65:
        want_bel = True
        cfg_kw = {
            **src_cfg,
            "oppact_head": True,
            "katago_heads": True,
            "belief_heads": True,
            "last_token": True,
            "qk_norm": True,
            "belief_input": want_bel,
            "belief_layer": int(src_cfg.get("belief_layer", belief_layer)),
            "softcap": float(src_cfg.get("softcap", 0.0) or softcap),
        }
    else:
        cfg_kw = dict(src_cfg)
    if policy_experts > 1:
        cfg_kw["policy_experts"] = int(policy_experts)
        src_sd = upgrade_policy_state_dict_to_mole(src_sd, int(policy_experts), seed=seed)
    if policy_hidden > 0:
        cfg_kw["policy_hidden"] = int(policy_hidden)

    dst_cfg = LoxiasConfig(**cfg_kw)
    torch.manual_seed(seed)
    fresh = LoxiasModel(dst_cfg)
    fresh_sd = fresh.state_dict()
    out_sd: dict[str, torch.Tensor] = {}

    stats: dict[str, dict[str, float | int]] = {}
    for k, init_t in fresh_sd.items():
        tier, lam = _tier_lambda(k, trunk_from, keep_low, keep_upper, keep_value, keep_policy, keep_aux)
        st = stats.setdefault(tier, {"tensors": 0, "matched": 0, "norm_before": 0.0, "norm_after": 0.0})
        st["tensors"] += 1

        if k in src_sd and src_sd[k].shape == init_t.shape:
            old_t = src_sd[k].detach().cpu().float()
            new_t = (lam * old_t + (1.0 - lam) * init_t.detach().cpu().float()).to(init_t.dtype)
            st["matched"] += 1
            st["norm_before"] += float(old_t.norm())
            st["norm_after"] += float(new_t.float().norm())
            out_sd[k] = new_t
        elif k == "role" and k in src_sd and src_sd[k].ndim == 2 and init_t.ndim == 2 and src_sd[k].shape[1] == init_t.shape[1]:
            # Cleanly carry 18-token v5 role embeddings into 19-token v6.5 role table
            n_copy = min(src_sd[k].shape[0], init_t.shape[0])
            new_t = init_t.detach().cpu().float().clone()
            old_s = src_sd[k][:n_copy].detach().cpu().float()
            new_t[:n_copy] = lam * old_s + (1.0 - lam) * new_t[:n_copy]
            new_t = new_t.to(init_t.dtype)
            st["matched"] += 1
            st["norm_before"] += float(old_s.norm())
            st["norm_after"] += float(new_t.float().norm())
            out_sd[k] = new_t
        else:
            out_sd[k] = init_t.detach().cpu().clone()
            st["norm_after"] += float(init_t.float().norm())

    meta = {
        "upgrade_v65": upgrade_v65,
        "trunk_from": trunk_from,
        "lambdas": {
            "low": keep_low, "upper": keep_upper, "value": keep_value, "policy": keep_policy, "aux": keep_aux,
        },
        "seed": seed,
        "params": count_parameters(fresh),
        "tiers": stats,
    }
    return dst_cfg, out_sd, meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", help="source LoxiasModel checkpoint (ema_*.pt, swa.pt, latest.pt)")
    ap.add_argument("out", help="output perturbed {cfg, model} checkpoint")
    ap.add_argument("--upgrade-v65", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--belief-layer", type=int, default=3)
    ap.add_argument("--softcap", type=float, default=30.0)
    ap.add_argument("--trunk-from", type=int, default=4, help="first transformer block treated as upper trunk")
    ap.add_argument("--keep-low", type=float, default=0.92, help="lambda for embeddings, inputs, pair_bias, blocks < trunk-from")
    ap.add_argument("--keep-upper", type=float, default=0.55, help="lambda for blocks >= trunk-from and final_norm")
    ap.add_argument("--keep-value", type=float, default=0.35, help="lambda for value_head and global_token")
    ap.add_argument("--keep-policy", type=float, default=0.70, help="lambda for move_head, switch_head, role")
    ap.add_argument("--keep-aux", type=float, default=0.50, help="lambda for oppact, katago_*, belief_species/moves")
    ap.add_argument("--policy-experts", type=int, default=0, help="upgrade policy head to K-expert MoLE (>1 enables)")
    ap.add_argument("--policy-hidden", type=int, default=0, help="hidden width for global-conditioned policy residual MLP")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    out_p = Path(args.out)
    if out_p.exists() and not args.overwrite:
        raise SystemExit(f"{out_p} already exists (pass --overwrite)")

    ck = torch.load(args.src, map_location="cpu", weights_only=False)
    src_cfg = ck["cfg"]
    if src_cfg.get("arch") != "loxias":
        raise SystemExit(f"expected arch='loxias' checkpoint, got {src_cfg.get('arch')!r}")
    src_sd = ck.get("ema") or ck["model"]

    dst_cfg, out_sd, meta = perturb_state_dict(
        src_cfg, src_sd,
        upgrade_v65=args.upgrade_v65,
        belief_layer=args.belief_layer,
        softcap=args.softcap,
        trunk_from=args.trunk_from,
        keep_low=args.keep_low,
        keep_upper=args.keep_upper,
        keep_value=args.keep_value,
        keep_policy=args.keep_policy,
        keep_aux=args.keep_aux,
        policy_experts=args.policy_experts,
        policy_hidden=args.policy_hidden,
        seed=args.seed,
    )
    out_p.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"cfg": asdict(dst_cfg), "model": out_sd, "perturb_meta": {"src": str(args.src), **meta}}, out_p)
    print(f"wrote {out_p}: LoxiasModel {meta['params']:,} params from {args.src} (upgrade_v65={args.upgrade_v65})")
    for tier, s in meta["tiers"].items():
        print(f"  {tier:10s}: matched {s['matched']}/{s['tensors']} | norm {s['norm_before']:.1f} -> {s['norm_after']:.1f}")


if __name__ == "__main__":
    main()
