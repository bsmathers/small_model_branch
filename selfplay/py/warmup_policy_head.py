"""Stage 0 actor-head distillation warmup for v8.5 (Global-Conditioned Residual MLP + MoLE).

Freezes the trunk, value head, and auxiliary heads from a trained LoxiasModel checkpoint (e.g. v8 latest.pt)
and distills a freshly initialized complex actor head (`move_head` + `move_mlp` + `switch_head` + `switch_mlp`
+ `policy_gate`) to match the existing actor's policy via forward KL on live teacher self-play rollouts.

Because the trunk is frozen and identical between teacher and student, trunk features are computed ONCE per
rollout step and cached ([N, 10, d] for global + 4 moves + 5 switches), making head distillation ~50x faster
than full-network backprop.

Usage:
    python selfplay/py/warmup_policy_head.py SRC_CKPT OUT_CKPT --policy-experts 8 --policy-hidden 256
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import math
import os
from pathlib import Path
import sys
import time

import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from cpus import available_cpus  # noqa: E402
from distill_v65 import parse_team_mix  # noqa: E402
from loxias_model import LoxiasConfig, LoxiasModel, policy_head_param_names  # noqa: E402
from model import count_parameters  # noqa: E402
from train_selfplay import NEG, make_envs  # noqa: E402


@torch.no_grad()
def collect_teacher_tokens(
    teacher: LoxiasModel,
    envs: list,
    obs_list: list[dict],
    turns: int,
    device: torch.device,
    amp: bool,
    gen: torch.Generator,
    max_samples: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Roll out frozen teacher on `envs` and collect (tokens [N, 10, d] fp16, legal [N, 9] u8, t_logp [N, 9] fp16).

    Token slice order: [0]=global, [1:5]=4 active moves (x[:,2:6]), [5:10]=5 bench switches (x[:,7:12]).
    Only collects valid, unforced decisions so distillation focuses 100% on real choices.
    """
    teacher.eval()
    tok_chunks, leg_chunks, lp_chunks = [], [], []
    n_tot = 0
    for _ in range(turns):
        for i, env in enumerate(envs):
            raw = obs_list[i]
            ids = raw["ids"].clone() if device.type == "cpu" else raw["ids"].to(device, non_blocking=True)
            floats = raw["floats"].clone() if device.type == "cpu" else raw["floats"].to(device, non_blocking=True)
            leg_u8 = raw["legal"].clone() if device.type == "cpu" else raw["legal"].to(device, non_blocking=True)
            valid = (raw["valid"].bool().clone() if device.type == "cpu" else raw["valid"].to(device, non_blocking=True).bool())
            forced = (raw["forced"].bool().clone() if device.type == "cpu" else raw["forced"].to(device, non_blocking=True).bool())

            leg_in = leg_u8.clone()
            leg_in[~valid, 0] = 1
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                logits, _, x = teacher(ids, floats.bfloat16() if amp else floats, leg_in, features=True)
            logits = logits.float()
            leg_m = leg_in > 0
            bad = torch.isnan(logits).any(-1) | ~torch.isfinite(logits).any(-1)
            logits = torch.where(bad[:, None], torch.where(leg_m, 0.0, float("-inf")), logits)
            logp = torch.log_softmax(logits, -1)
            act = torch.multinomial(logp.exp(), 1, generator=gen).squeeze(-1)
            act_host = act.to(torch.uint8).cpu()

            keep = valid & ~forced & ~bad
            idx = torch.nonzero(keep, as_tuple=False).squeeze(1)
            if idx.numel() > 0:
                xk = x.index_select(0, idx)
                pol_tok = torch.cat([xk[:, 0:1], xk[:, 2:6], xk[:, 7:12]], dim=1).half().cpu()
                tok_chunks.append(pol_tok)
                leg_chunks.append(leg_u8.index_select(0, idx).cpu())
                lp_chunks.append(logp.index_select(0, idx).clamp_min(NEG).half().cpu())
                n_tot += int(idx.numel())

            env.step(act_host)
            if max_samples > 0 and n_tot >= max_samples:
                break
        if max_samples > 0 and n_tot >= max_samples:
            break

    if not tok_chunks:
        raise RuntimeError("collect_teacher_tokens collected 0 unforced decisions")
    toks = torch.cat(tok_chunks, dim=0)
    legs = torch.cat(leg_chunks, dim=0)
    lps = torch.cat(lp_chunks, dim=0)
    if max_samples > 0 and toks.shape[0] > max_samples:
        toks, legs, lps = toks[:max_samples], legs[:max_samples], lps[:max_samples]
    return toks, legs, lps


@torch.no_grad()
def evaluate_head(
    student: LoxiasModel,
    toks: torch.Tensor,
    legs: torch.Tensor,
    t_lps: torch.Tensor,
    device: torch.device,
    amp: bool,
    batch_size: int = 4096,
) -> dict[str, float]:
    """Compute held-out KL(teacher || student), top-1 agreement, and MoLE gating diagnostics."""
    student.eval()
    n = toks.shape[0]
    kl_sum = 0.0
    agree_sum = 0.0
    gate_ent_sum = 0.0
    gate_mean_acc = None
    for s in range(0, n, batch_size):
        tk = toks[s:s + batch_size].to(device, non_blocking=True)
        lg = legs[s:s + batch_size].to(device, non_blocking=True)
        tlp = t_lps[s:s + batch_size].to(device, non_blocking=True).float()
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
            tk_in = tk.bfloat16() if amp else tk.float()
            s_logits, gate_lp = student.policy_logits_from_tokens(
                tk_in[:, 0], tk_in[:, 1:5], tk_in[:, 5:10], lg, return_gate=True,
            )
        leg_m = lg > 0
        slp = torch.log_softmax(s_logits.float().masked_fill(~leg_m, NEG), -1)
        tp = tlp.exp().masked_fill(~leg_m, 0.0)
        kl = (tp * (tlp - slp)).masked_fill(~leg_m, 0.0).sum(-1)
        kl_sum += float(kl.sum())
        t_top = tlp.masked_fill(~leg_m, NEG).argmax(-1)
        s_top = slp.masked_fill(~leg_m, NEG).argmax(-1)
        agree_sum += float((t_top == s_top).float().sum())
        if gate_lp is not None:
            gp = gate_lp.exp()
            gate_ent_sum += float(-(gp * gate_lp).sum(-1).sum())
            gate_mean_acc = gp.sum(0) if gate_mean_acc is None else (gate_mean_acc + gp.sum(0))

    res = {
        "val_kl": kl_sum / max(n, 1),
        "top1_agree": agree_sum / max(n, 1),
        "gate_state_ent": 0.0,
        "gate_util": 0.0,
        "move_exp_cos": 1.0,
    }
    if gate_mean_acc is not None:
        k = gate_mean_acc.numel()
        gm = (gate_mean_acc / max(n, 1)).clamp_min(1e-12)
        res["gate_state_ent"] = gate_ent_sum / max(n, 1)
        res["gate_util"] = float(-(gm * gm.log()).sum()) / max(math.log(k), 1e-9)
        mw = student.move_head[1].weight.detach().float()
        if student.move_mlp is not None:
            mw = student.move_mlp[-1].weight.detach().float()
        mw_n = mw / mw.norm(dim=1, keepdim=True).clamp_min(1e-8)
        res["move_exp_cos"] = float((mw_n @ mw_n.T)[~torch.eye(k, dtype=torch.bool, device=mw.device)].mean())
    return res


def warmup_policy_head(
    src_path: str,
    out_path: str,
    *,
    policy_experts: int = 8,
    policy_hidden: int = 256,
    rounds: int = 12,
    games: int = 512,
    turns: int = 16,
    val_samples: int = 16384,
    epochs_per_round: int = 4,
    batch_size: int = 2048,
    lr: float = 1.5e-3,
    min_lr: float = 1.5e-4,
    weight_decay: float = 1e-4,
    gate_bal_weight: float = 0.02,
    kl_target: float = 0.005,
    min_rounds: int = 3,
    tables: str = "",
    teams_a: str = "",
    teams_b: str = "",
    teams_c: str = "",
    shares: str = "1,1,1",
    scenario_frac: float = 0.15,
    threads: int = 0,
    seed: int = 42,
    device_str: str = "",
    overwrite: bool = False,
) -> dict:
    out_p = Path(out_path)
    if out_p.exists() and not overwrite:
        raise SystemExit(f"{out_p} already exists (pass --overwrite)")

    if not device_str:
        device_str = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    device = torch.device(device_str)
    amp = device.type == "cuda"
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.manual_seed(seed)

    ck = torch.load(os.path.expanduser(src_path), map_location="cpu", weights_only=False)
    src_cfg_d = ck["cfg"]
    if src_cfg_d.get("arch") != "loxias":
        raise SystemExit(f"expected arch='loxias' checkpoint, got {src_cfg_d.get('arch')!r}")
    src_sd = ck.get("ema") or ck["model"]

    teacher_cfg = LoxiasConfig(**src_cfg_d)
    teacher = LoxiasModel(teacher_cfg).to(device).eval().requires_grad_(False)
    teacher.load_state_dict(src_sd)

    student_cfg = LoxiasConfig(**{
        **src_cfg_d,
        "policy_experts": int(policy_experts) if policy_experts > 1 else 0,
        "policy_hidden": int(policy_hidden) if policy_hidden > 0 else 0,
    })
    student = LoxiasModel(student_cfg).to(device)

    # Copy ALL frozen trunk / value / aux weights from teacher, keeping the new actor head freshly initialized
    pol_pfx = policy_head_param_names()
    trunk_sd = {k: v for k, v in src_sd.items() if not k.startswith(pol_pfx)}
    missing, unexpected = student.load_state_dict(trunk_sd, strict=False)
    if unexpected:
        raise RuntimeError(f"unexpected non-policy keys: {unexpected}")

    # Break symmetry on policy_gate output layer so experts specialize cleanly during distillation
    if student.policy_gate is not None:
        with torch.no_grad():
            nn.init.normal_(student.policy_gate[-1].weight, mean=0.0, std=0.02)
            nn.init.zeros_(student.policy_gate[-1].bias)

    head_params = []
    for name, p in student.named_parameters():
        if name.startswith(pol_pfx):
            p.requires_grad_(True)
            head_params.append(p)
        else:
            p.requires_grad_(False)

    n_total = count_parameters(student)
    n_head = sum(p.numel() for p in head_params)
    print(
        f"warmup_policy_head: {src_path} -> {out_p} | LoxiasModel {n_total:,} params "
        f"(trainable actor head: {n_head:,}, mole={student_cfg.policy_experts}, h={student_cfg.policy_hidden}) "
        f"on {device}",
        flush=True,
    )

    root = HERE.parents[1]
    tables = tables or str(root / "selfplay" / "data" / "tables")
    teams_a = teams_a or str(root / "selfplay" / "teams" / "superpool" / "gen1ou")
    teams_b = teams_b or str(root / "selfplay" / "data" / "teams" / "hl_05_26" / "gen1ou")
    teams_c = teams_c or str(root / "selfplay" / "teams" / "strong_teams2" / "gen1ou")
    team_dirs, team_shares = parse_team_mix(teams_a, teams_b, teams_c, shares)
    n_threads = threads or available_cpus()

    envs = make_envs(games, n_threads, seed, tables, team_dirs, lanes=1, shares=team_shares, scenario_frac=scenario_frac)
    for e in envs:
        e.set_skip_events(True)
    obs_list = [e.reset() for e in envs]
    roll_gen = torch.Generator(device=device).manual_seed(seed + 101)

    t0 = time.time()
    try:
        # Held-out validation batch (fresh games, never trained on)
        val_turns = max(4, math.ceil(val_samples / max(games * 1.5, 1)))
        val_toks, val_legs, val_lps = collect_teacher_tokens(
            teacher, envs, obs_list, val_turns, device, amp, roll_gen, max_samples=val_samples,
        )
        m0 = evaluate_head(student, val_toks, val_legs, val_lps, device, amp, batch_size=max(batch_size, 4096))
        print(
            f"  round  0/{rounds}: val_kl {m0['val_kl']:.5f} top1 {100*m0['top1_agree']:.1f}% | "
            f"gate_util {100*m0['gate_util']:.1f}% gate_ent {m0['gate_state_ent']:.3f} exp_cos {m0['move_exp_cos']:.3f}",
            flush=True,
        )

        decay_p = [p for p in head_params if p.ndim >= 2]
        nodecay_p = [p for p in head_params if p.ndim < 2]
        opt = torch.optim.AdamW([
            {"params": decay_p, "weight_decay": weight_decay},
            {"params": nodecay_p, "weight_decay": 0.0},
        ], lr=lr)

        total_seen = 0
        best_kl = float("inf")
        best_sd = None
        last_metrics = m0

        for rd in range(1, rounds + 1):
            tr_toks, tr_legs, tr_lps = collect_teacher_tokens(teacher, envs, obs_list, turns, device, amp, roll_gen)
            n_tr = tr_toks.shape[0]
            total_seen += n_tr

            # Cosine LR schedule across rounds
            prog = (rd - 1) / max(rounds - 1, 1)
            cur_lr = min_lr + 0.5 * (lr - min_lr) * (1.0 + math.cos(math.pi * prog))
            for g in opt.param_groups:
                g["lr"] = cur_lr

            student.train()
            tr_kl_acc = 0.0
            n_steps = 0
            for _ in range(epochs_per_round):
                perm = torch.randperm(n_tr)
                for s in range(0, n_tr, batch_size):
                    ix = perm[s:s + batch_size]
                    if ix.numel() < 16:
                        continue
                    tk = tr_toks[ix].to(device, non_blocking=True)
                    lg = tr_legs[ix].to(device, non_blocking=True)
                    tlp = tr_lps[ix].to(device, non_blocking=True).float()
                    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp):
                        # Keep requires_grad=True on cached input tokens to avoid PyTorch MPS LayerNorm backward bug
                        tk_in = (tk.bfloat16() if amp else tk.float()).requires_grad_(True)
                        s_logits, gate_lp = student.policy_logits_from_tokens(
                            tk_in[:, 0], tk_in[:, 1:5], tk_in[:, 5:10], lg, return_gate=True,
                        )
                    leg_m = lg > 0
                    slp = torch.log_softmax(s_logits.float().masked_fill(~leg_m, NEG), -1)
                    tp = tlp.exp().masked_fill(~leg_m, 0.0)
                    kl = (tp * (tlp - slp)).masked_fill(~leg_m, 0.0).sum(-1).mean()
                    loss = kl
                    if gate_lp is not None and gate_bal_weight > 0.0:
                        mean_gp = gate_lp.exp().mean(0).clamp_min(1e-8)
                        bal_ent = -(mean_gp * mean_gp.log()).sum()
                        max_ent = math.log(mean_gp.numel())
                        # Penalty >= 0: vanishes when average expert usage is balanced across the batch
                        loss = loss + gate_bal_weight * (max_ent - bal_ent)

                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    gn = torch.nn.utils.clip_grad_norm_(head_params, 1.0)
                    if bool(torch.isfinite(gn)) and bool(torch.isfinite(loss.detach())):
                        opt.step()
                        tr_kl_acc += float(kl.detach())
                        n_steps += 1

            m = evaluate_head(student, val_toks, val_legs, val_lps, device, amp, batch_size=max(batch_size, 4096))
            last_metrics = m
            if m["val_kl"] < best_kl:
                best_kl = m["val_kl"]
                best_sd = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
            print(
                f"  round {rd:2d}/{rounds} (seen {total_seen:,}): tr_kl {tr_kl_acc/max(n_steps,1):.5f} "
                f"val_kl {m['val_kl']:.5f} top1 {100*m['top1_agree']:.1f}% | "
                f"gate_util {100*m['gate_util']:.1f}% gate_ent {m['gate_state_ent']:.3f} "
                f"exp_cos {m['move_exp_cos']:.3f} | lr {cur_lr:.2e} ({time.time()-t0:.1f}s)",
                flush=True,
            )
            if rd >= min_rounds and m["val_kl"] <= kl_target:
                print(f"  reached kl_target={kl_target} at round {rd}; stopping warmup early.", flush=True)
                break
    finally:
        for e in envs:
            e.close()

    if best_sd is None:
        raise RuntimeError(f"warmup_policy_head failed to produce a finite checkpoint (best_val_kl={best_kl})")

    out_p.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "src": str(src_path),
        "policy_experts": student_cfg.policy_experts,
        "policy_hidden": student_cfg.policy_hidden,
        "seen": total_seen,
        "best_val_kl": best_kl,
        "final_metrics": last_metrics,
        "seconds": round(time.time() - t0, 1),
    }
    tmp_p = out_p.with_suffix(".tmp")
    torch.save({"cfg": asdict(student_cfg), "model": best_sd, "warmup_meta": meta}, tmp_p)
    os.replace(tmp_p, out_p)
    print(f"wrote {out_p} (best_val_kl={best_kl:.5f}, top1={100*last_metrics['top1_agree']:.1f}%, {meta['seconds']}s)", flush=True)
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", help="source LoxiasModel checkpoint (e.g. /root/work/v8/rl/latest.pt)")
    ap.add_argument("out", help="output warmed checkpoint {cfg, model, warmup_meta}")
    ap.add_argument("--policy-experts", type=int, default=8)
    ap.add_argument("--policy-hidden", type=int, default=256)
    ap.add_argument("--rounds", type=int, default=12)
    ap.add_argument("--games", type=int, default=512)
    ap.add_argument("--turns", type=int, default=16)
    ap.add_argument("--val-samples", type=int, default=16384)
    ap.add_argument("--epochs-per-round", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--min-lr", type=float, default=1.5e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--gate-bal-weight", type=float, default=0.02)
    ap.add_argument("--kl-target", type=float, default=0.005)
    ap.add_argument("--min-rounds", type=int, default=3)
    ap.add_argument("--tables", default="")
    ap.add_argument("--teams-a", default="")
    ap.add_argument("--teams-b", default="")
    ap.add_argument("--teams-c", default="")
    ap.add_argument("--shares", default="1,1,1")
    ap.add_argument("--scenario-frac", type=float, default=0.15)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    warmup_policy_head(
        args.src, args.out,
        policy_experts=args.policy_experts, policy_hidden=args.policy_hidden,
        rounds=args.rounds, games=args.games, turns=args.turns,
        val_samples=args.val_samples, epochs_per_round=args.epochs_per_round,
        batch_size=args.batch_size, lr=args.lr, min_lr=args.min_lr,
        weight_decay=args.weight_decay, gate_bal_weight=args.gate_bal_weight,
        kl_target=args.kl_target, min_rounds=args.min_rounds,
        tables=args.tables, teams_a=args.teams_a, teams_b=args.teams_b,
        teams_c=args.teams_c, shares=args.shares, scenario_frac=args.scenario_frac,
        threads=args.threads, seed=args.seed, device_str=args.device,
        overwrite=args.overwrite,
    )


if __name__ == "__main__":
    main()
