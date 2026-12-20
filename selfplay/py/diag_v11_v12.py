"""Stage 0 Diagnostic & Team-Pool Sanitizer for v11 / v12 LoxiasModel checkpoints.

Runs 7 actionable diagnostics on a trained checkpoint (v11 ema_3000+ or v12) and team pools:
  1. Dead-input weight column norm audit (flags columns < 5% of layer median norm)
  2. Counterfactual Gen 1 mechanic probes (Sleep, Freeze, low-HP KO, bench Para, 0-PP, opp-reveal)
  3. SwiGLU / FFN neuron-firing saturation per block (flags > 50% saturated/dead neurons)
  4. Per-module weight straightness S_m across checkpoints (--ckpts c0 c1 ... cT)
  5. Trunk gradient norm split ||g_pol|| / ||g_val|| / ||g_aux|| on a live rollout batch
  6. Expected SARSA Q health check (q_spread mean/p50/p90, |Q_bar - V|, r(A_Q, A_GAE))
  7. Team-pool sanitizer (Lv.<100, Species Clause, non-6-mon, duplicate/empty moves)

Usage:
    python selfplay/py/diag_v11_v12.py --ckpt /root/work/v11/rl/ema_3200.pt
    python selfplay/py/diag_v11_v12.py --ckpt /root/work/v11/rl/ema_3200.pt \
        --ckpts /root/work/v11/rl/ema_1000.pt /root/work/v11/rl/ema_2000.pt /root/work/v11/rl/ema_3200.pt
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pkrl  # noqa: E402
from loxias_model import LoxiasConfig, LoxiasModel  # noqa: E402
from model import count_parameters  # noqa: E402
from train_selfplay import make_envs, oppact_classes  # noqa: E402
from train_v9 import measure_trunk_grad_split  # noqa: E402


def load_loxias_ckpt(path: str, device: torch.device) -> tuple[LoxiasModel, dict]:
    ck = torch.load(os.path.expanduser(path), map_location=device, weights_only=False)
    cfg = LoxiasConfig(**ck["cfg"])
    model = LoxiasModel(cfg).to(device)
    sd = ck.get("ema") or ck.get("model")
    model.load_state_dict(sd, strict=False)
    model.eval()
    return model, ck


def audit_dead_input_columns(model: LoxiasModel, thresh_ratio: float = 0.05) -> dict:
    """Flag input projection columns whose L2 norm is < thresh_ratio * median column norm."""
    targets = ("move_in", "own_in", "opp_in", "field_in", "last_in", "pair_bias", "own_mv_pool", "opp_mv_pool")
    report = {}
    for name in targets:
        mod = getattr(model, name, None)
        if mod is None or not hasattr(mod, "weight"):
            continue
        w = mod.weight.detach().float()  # [out, in]
        col_norms = w.norm(dim=0)
        med = float(col_norms.median().item())
        dead_mask = col_norms < (thresh_ratio * max(med, 1e-8))
        dead_idx = torch.nonzero(dead_mask, as_tuple=False).squeeze(1).tolist()
        report[name] = {
            "in_dim": int(w.shape[1]),
            "median_norm": round(med, 5),
            "min_norm": round(float(col_norms.min().item()), 5),
            "p10_norm": round(float(torch.quantile(col_norms, 0.10).item()), 5),
            "max_norm": round(float(col_norms.max().item()), 5),
            "n_dead": len(dead_idx),
            "dead_cols_sample": dead_idx[:20],
        }
    return report


@torch.no_grad()
def collect_probe_batch(
    model: LoxiasModel,
    tables: str,
    team_dirs: list[str],
    device: torch.device,
    games: int = 128,
    warmup_turns: int = 12,
    seed: int = 42,
) -> dict:
    """Play `warmup_turns` turns with `model` to gather realistic mid-game observations + rollout returns."""
    envs = make_envs(games, 2, seed, tables, tuple(team_dirs), lanes=1, max_turns=300)
    env = envs[0]
    raw = env.reset()
    gen = torch.Generator(device=device).manual_seed(seed + 7)
    snaps = []
    try:
        for t in range(warmup_turns + 16):
            ids = raw["ids"].to(device)
            fl = raw["floats"].to(device)
            leg_u8 = raw["legal"].to(device)
            valid = raw["valid"].bool().to(device)
            forced = raw["forced"].bool().to(device)
            leg = leg_u8.clone()
            leg[~valid, 0] = 1
            lg, val, x = model(ids, fl, leg, features=True)
            lg, val = lg.float(), val.float()
            p = torch.softmax(lg.masked_fill(leg == 0, -1e9), dim=-1)
            act = torch.multinomial(p, 1, generator=gen).squeeze(-1)
            q_all = model.sarsa_q_all(x, v_wdl=val) if model.has_sarsa_q() else None
            opp_cls = oppact_classes(ids, valid, act, model.cfg.n_moves, model.cfg.n_species)
            if t >= warmup_turns:
                snaps.append({
                    "ids": ids.clone(), "floats": fl.clone(), "legal": leg.clone(),
                    "valid": valid.clone(), "forced": forced.clone(), "action": act.clone(),
                    "logits": lg.clone(), "value": val.clone(), "oppact": opp_cls.clone(),
                    "q_all": q_all.clone() if q_all is not None else None,
                })
            res = env.step(act.to(torch.uint8).cpu())
            if t >= warmup_turns:
                snaps[-1]["ended"] = res["ended"].bool().to(device)
                snaps[-1]["outcome"] = res["outcome"].to(device)
    finally:
        env.close()
    return {"snaps": snaps}


@torch.no_grad()
def run_counterfactual_probes(model: LoxiasModel, snap: dict) -> dict:
    """Perturb real mid-game observations to verify Gen 1 mechanic sensitivity (delta V & policy TV)."""
    mask = snap["valid"] & (~snap["forced"]) & (snap["legal"].sum(-1) > 1)
    if not bool(mask.any()):
        return {"error": "no non-forced probe states"}
    ids0 = snap["ids"][mask][:256].clone()
    fl0 = snap["floats"][mask][:256].clone()
    leg0 = snap["legal"][mask][:256].clone()

    lg0, v0 = model(ids0, fl0, leg0)
    p0 = torch.softmax(lg0.float().masked_fill(leg0 == 0, -1e9), dim=-1)
    vp0 = torch.softmax(v0.float(), dim=-1)
    vs0 = vp0[:, 0] - vp0[:, 1]

    def _measure(ids_p: torch.Tensor, fl_p: torch.Tensor, leg_p: torch.Tensor | None = None) -> dict:
        lg_p, v_p = model(ids_p, fl_p, leg0 if leg_p is None else leg_p)
        p_p = torch.softmax(lg_p.float().masked_fill((leg0 if leg_p is None else leg_p) == 0, -1e9), dim=-1)
        vp_p = torch.softmax(v_p.float(), dim=-1)
        vs_p = vp_p[:, 0] - vp_p[:, 1]
        dv = vs_p - vs0
        tv = 0.5 * (p_p - p0).abs().sum(dim=-1)
        return {
            "mean_dV": round(float(dv.mean().item()), 4),
            "abs_dV": round(float(dv.abs().mean().item()), 4),
            "mean_TV": round(float(tv.mean().item()), 4),
            "dP_switch": round(float((p_p[:, 4:].sum(-1) - p0[:, 4:].sum(-1)).mean().item()), 4),
        }

    probes = {}
    # 1. Own active put to sleep (ID_SPLITS: own_status[0] is at index 6 -> 1=SLP)
    i_slp = ids0.clone()
    i_slp[:, 6] = 1
    probes["own_active_sleep"] = _measure(i_slp, fl0)

    # 2. Own active frozen (rnative.zig Status: nostatus=0, slp=1, brn=2, frz=3, par=4, psn=5, tox=6, fnt=7)
    i_frz = ids0.clone()
    i_frz[:, 6] = 3
    probes["own_active_freeze"] = _measure(i_frz, fl0)

    # 3. Opp active low HP (0.12 vs 0.95)
    f_low = fl0.clone()
    f_hi = fl0.clone()
    opp_hp_cols = [61 + 7 * k for k in range(6)]
    opp_act_cols = [62 + 7 * k for k in range(6)]
    for k in range(6):
        is_act = fl0[:, opp_act_cols[k]] > 0.5
        f_low[:, opp_hp_cols[k]] = torch.where(is_act, torch.full_like(f_low[:, opp_hp_cols[k]], 0.12), f_low[:, opp_hp_cols[k]])
        f_hi[:, opp_hp_cols[k]] = torch.where(is_act, torch.full_like(f_hi[:, opp_hp_cols[k]], 0.95), f_hi[:, opp_hp_cols[k]])
    _, v_lo = model(ids0, f_low, leg0)
    _, v_hi = model(ids0, f_hi, leg0)
    d_hp = (torch.softmax(v_lo.float(), -1)[:, 0] - torch.softmax(v_lo.float(), -1)[:, 1]) - (
        torch.softmax(v_hi.float(), -1)[:, 0] - torch.softmax(v_hi.float(), -1)[:, 1]
    )
    probes["opp_active_hp_12_vs_95"] = {"mean_dV_low_minus_high": round(float(d_hp.mean().item()), 4)}

    # 4. Own bench paralyzed (own_status[1..5] at indices 7:12 -> status 4=PAR)
    i_bpar = ids0.clone()
    i_bpar[:, 7:12] = torch.where(ids0[:, 1:6] > 0, torch.full_like(i_bpar[:, 7:12], 4), i_bpar[:, 7:12])
    probes["own_bench_paralyzed"] = _measure(i_bpar, fl0)

    # 5. Active move 0 PP -> 0.0 vs 1.0 (keeping legal unchanged to isolate PP feature sensitivity)
    f_pp0 = fl0.clone()
    f_pp1 = fl0.clone()
    f_pp0[:, 6] = 0.0
    f_pp1[:, 6] = 1.0
    lg_pp0, v_pp0 = model(ids0, f_pp0, leg0)
    lg_pp1, v_pp1 = model(ids0, f_pp1, leg0)
    p_pp0 = torch.softmax(lg_pp0.float().masked_fill(leg0 == 0, -1e9), -1)
    p_pp1 = torch.softmax(lg_pp1.float().masked_fill(leg0 == 0, -1e9), -1)
    m0_leg = leg0[:, 0] > 0
    if bool(m0_leg.any()):
        probes["active_mv0_pp_0_vs_1"] = {
            "dP_mv0": round(float((p_pp0[m0_leg, 0] - p_pp1[m0_leg, 0]).mean().item()), 4),
            "abs_dV": round(float(((torch.softmax(v_pp0.float(), -1)[:, 0] - torch.softmax(v_pp1.float(), -1)[:, 0]).abs()).mean().item()), 4),
        }

    # 6. Freeze clause flag toggle (extra[59] -> index 463 + 59 = 522)
    if fl0.shape[1] > 522:
        f_fc = fl0.clone()
        f_fc[:, 522] = 1.0 - f_fc[:, 522]
        probes["opp_freeze_clause_toggle"] = _measure(ids0, f_fc)

    return probes


@torch.no_grad()
def probe_swiglu_saturation(model: LoxiasModel, snap: dict) -> dict:
    """Measure per-block FFN/SwiGLU neuron firing rates; flag blocks where >50% of neurons are saturated (>95% or <5% active)."""
    stats = {}
    hooks = []
    pos_counts = {}
    tot_counts = {}

    for bi, blk in enumerate(model.blocks):
        if hasattr(blk, "w12"):
            def _make_hook(idx):
                def _hook(_mod, _inp, out):
                    gate, _ = out.chunk(2, dim=-1)  # [B, N, ff]
                    act = (gate > 0).float().reshape(-1, gate.shape[-1])
                    pos_counts[idx] = pos_counts.get(idx, 0) + act.sum(dim=0)
                    tot_counts[idx] = tot_counts.get(idx, 0) + act.shape[0]
                return _hook
            hooks.append(blk.w12.register_forward_hook(_make_hook(bi)))
        elif hasattr(blk, "ff"):
            def _make_hook_ff(idx):
                def _hook(_mod, _inp, out):
                    act = (out > 0).float().reshape(-1, out.shape[-1])
                    pos_counts[idx] = pos_counts.get(idx, 0) + act.sum(dim=0)
                    tot_counts[idx] = tot_counts.get(idx, 0) + act.shape[0]
                return _hook
            hooks.append(blk.ff[0].register_forward_hook(_make_hook_ff(bi)))

    try:
        ids = snap["ids"][:256]
        fl = snap["floats"][:256]
        leg = snap["legal"][:256]
        model(ids, fl, leg)
    finally:
        for h in hooks:
            h.remove()

    for bi in sorted(pos_counts.keys()):
        rate = pos_counts[bi] / max(int(tot_counts[bi]), 1)
        dead = float((rate < 0.05).float().mean().item())
        always = float((rate > 0.95).float().mean().item())
        sat = dead + always
        stats[f"block_{bi}"] = {
            "mean_fire_rate": round(float(rate.mean().item()), 4),
            "dead_lt5pct": round(dead, 4),
            "always_gt95pct": round(always, 4),
            "total_saturated": round(sat, 4),
            "flag_gt50pct": sat > 0.50,
        }
    return stats


def compute_weight_straightness(ckpt_paths: list[str]) -> dict:
    """Compute per-module trajectory straightness S_m = ||theta_T - theta_0|| / sum_t ||theta_{t+1} - theta_t||."""
    if len(ckpt_paths) < 3:
        return {"skipped": "pass >= 3 checkpoints via --ckpts to compute weight straightness S_m"}
    sds = []
    for p in ckpt_paths:
        ck = torch.load(os.path.expanduser(p), map_location="cpu", weights_only=False)
        sds.append(ck.get("ema") or ck.get("model"))

    def _bucket(k: str) -> str:
        if any(k.startswith(p) for p in ("species.", "moves.", "status.", "role", "global_token")):
            return "embeddings"
        if any(k.startswith(p) for p in ("move_in.", "own_in.", "opp_in.", "field_in.", "last_in.", "pair_bias.", "own_mv_pool.", "opp_mv_pool.", "switch_tok_in.")):
            return "inputs"
        if ".qkv." in k:
            return "attn_qkv"
        if ".proj." in k:
            return "attn_proj"
        if ".w12." in k or ".w3." in k or ".ff." in k:
            return "ffn"
        if any(k.startswith(p) for p in ("pol_", "move_head.", "switch_head.", "opp_pol_")):
            return "policy_head"
        if any(k.startswith(p) for p in ("value_head.", "mc_value_head", "val_to_pol.")):
            return "value_head"
        if any(k.startswith(p) for p in ("q_move.", "q_switch.", "jq_")):
            return "q_head"
        return "aux_heads"

    keys = [k for k in sds[0].keys() if all(k in sd and sd[k].shape == sds[0][k].shape and sd[k].is_floating_point() for sd in sds[1:])]
    by_b: dict[str, list[str]] = {}
    for k in keys:
        by_b.setdefault(_bucket(k), []).append(k)

    out = {}
    for bname, bkeys in sorted(by_b.items()):
        net_sq = sum(float((sds[-1][k].float() - sds[0][k].float()).pow(2).sum()) for k in bkeys)
        net_d = math.sqrt(max(net_sq, 0.0))
        path_d = 0.0
        for t in range(len(sds) - 1):
            step_sq = sum(float((sds[t + 1][k].float() - sds[t][k].float()).pow(2).sum()) for k in bkeys)
            path_d += math.sqrt(max(step_sq, 0.0))
        s_m = net_d / max(path_d, 1e-12)
        out[bname] = {"S_m": round(s_m, 4), "net_delta": round(net_d, 4), "path_len": round(path_d, 4)}
    return out


@torch.no_grad()
def check_sarsa_q_health(snaps: list[dict]) -> dict:
    """Measure q_spread distribution, |Q_bar - V| calibration, and r(A_Q, A_TD) across rollout snaps."""
    if not snaps or snaps[0]["q_all"] is None:
        return {"skipped": "model has no sarsa_q_head"}
    q_sp_l, cal_l, aq_l, at_l = [], [], [], []
    for t in range(len(snaps) - 1):
        s0, s1 = snaps[t], snaps[t + 1]
        m = s0["valid"] & (~s0["forced"]) & (s0["legal"].sum(-1) > 1)
        if not bool(m.any()):
            continue
        leg = s0["legal"][m] > 0
        p1 = torch.softmax(s0["logits"][m].masked_fill(~leg, -1e9), dim=-1).masked_fill(~leg, 0.0)
        qp = torch.sigmoid(s0["q_all"][m])
        q_bar = (p1 * qp).sum(dim=-1)
        q_sp = 2.0 * (p1 * (qp - q_bar[:, None]).abs()).sum(dim=-1)
        vp0 = torch.softmax(s0["value"][m], dim=-1)
        v_wp0 = vp0[:, 0] + 0.5 * vp0[:, 2]
        q_sp_l.append(q_sp)
        cal_l.append((q_bar - v_wp0).abs())

        # 1-step TD advantage proxy vs Q advantage
        act = s0["action"][m]
        aq = (qp.gather(-1, act[:, None]).squeeze(-1) - q_bar) * 2.0
        vp1 = torch.softmax(s1["value"][m], dim=-1)
        v_s1 = vp1[:, 0] - vp1[:, 1]
        v_s0 = vp0[:, 0] - vp0[:, 1]
        rows = torch.nonzero(m, as_tuple=False).squeeze(1)
        g = rows // 2
        is_p1 = (rows & 1) == 0
        ended = s0["ended"][g]
        out_f = torch.where(is_p1, s0["outcome"][g].float(), -s0["outcome"][g].float())
        nv = torch.where(ended, out_f, v_s1)
        at = nv - v_s0
        aq_l.append(aq)
        at_l.append(at)
    if not q_sp_l:
        return {"error": "no valid transitions"}
    qsp = torch.cat(q_sp_l)
    cal = torch.cat(cal_l)
    aq = torch.cat(aq_l)
    at = torch.cat(at_l)
    aq_c, at_c = aq - aq.mean(), at - at.mean()
    corr = float((aq_c * at_c).sum() / (aq_c.norm() * at_c.norm()).clamp_min(1e-8))
    return {
        "q_spread_mean": round(float(qsp.mean().item()), 5),
        "q_spread_p50": round(float(qsp.median().item()), 5),
        "q_spread_p90": round(float(torch.quantile(qsp, 0.90).item()), 5),
        "q_spread_max": round(float(qsp.max().item()), 5),
        "cal_abs_Qbar_minus_V": round(float(cal.mean().item()), 5),
        "r_AQ_vs_A1step": round(corr, 4),
    }


def sanitize_team_pools(team_dirs: list[str]) -> dict:
    """Scan Showdown-format .gen1ou_team files for Lv.<100, non-6-mon, Species Clause, and duplicate/empty moves."""
    lc_suspects = {
        "abra", "bellsprout", "bulbasaur", "caterpie", "charmander", "diglett", "doduo", "drowzee",
        "eevee", "ekans", "exeggcute", "gastly", "geodude", "grimer", "growlithe", "horsea",
        "kabuto", "koffing", "krabby", "machop", "magikarp", "magnemite", "mankey", "meowth",
        "nidoran-f", "nidoran-m", "oddish", "omanyte", "paras", "pidgey", "pikachu", "poliwag",
        "ponyta", "psyduck", "rattata", "rhyhorn", "sandshrew", "seel", "shellder", "slowpoke",
        "spearow", "squirtle", "staryu", "tentacool", "venonat", "voltorb", "vulpix", "weedle", "zubat",
    }
    report = {}
    for d in team_dirs:
        p = Path(d)
        if not p.exists():
            report[d] = {"missing": True}
            continue
        files = sorted(p.glob("*.gen1ou_team"))
        n_total = len(files)
        bad_count = lv_lt100 = sp_dup = lc_cnt = dup_mv = empty_mv = 0
        examples = []
        for fp in files:
            txt = fp.read_text(errors="ignore").strip()
            blocks = [blk.strip() for blk in re.split(r"\n\s*\n", txt) if blk.strip()]
            file_bad = False
            if len(blocks) != 6:
                bad_count += 1
                file_bad = True
            seen_sp = set()
            for blk in blocks:
                lines = [ln.strip() for ln in blk.splitlines() if ln.strip()]
                if not lines:
                    continue
                head = lines[0].split("@")[0].strip()
                m_par = re.search(r"\(([^()]+)\)\s*$", head)
                sp_name = (m_par.group(1) if m_par else head).strip().lower()
                if sp_name in seen_sp:
                    sp_dup += 1
                    file_bad = True
                seen_sp.add(sp_name)
                if sp_name in lc_suspects:
                    lc_cnt += 1
                    file_bad = True
                mvs = []
                for ln in lines[1:]:
                    if ln.lower().startswith("level:"):
                        try:
                            lv = int(ln.split(":", 1)[1].strip())
                            if lv < 100:
                                lv_lt100 += 1
                                file_bad = True
                        except ValueError:
                            pass
                    elif ln.startswith("-"):
                        mv = ln[1:].strip().lower()
                        if mv:
                            mvs.append(mv)
                if not mvs:
                    empty_mv += 1
                    file_bad = True
                elif len(set(mvs)) < len(mvs):
                    dup_mv += 1
                    file_bad = True
            if file_bad and len(examples) < 5:
                examples.append(fp.name)
        report[d] = {
            "files": n_total,
            "non_6_mon": bad_count,
            "lv_lt_100": lv_lt100,
            "species_clause_dup": sp_dup,
            "lc_unevolved_mons": lc_cnt,
            "duplicate_move_mons": dup_mv,
            "empty_moveset_mons": empty_mv,
            "flagged_examples": examples,
        }
    return report


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="checkpoint to diagnose (e.g. /root/work/v11/rl/ema_3200.pt)")
    ap.add_argument("--ckpts", nargs="*", default=[], help="optional >=3 ordered checkpoints for weight straightness S_m")
    ap.add_argument("--tables", default=str(root / "selfplay" / "data" / "tables"))
    ap.add_argument("--teams-a", default=str(root / "selfplay" / "teams" / "superpool" / "gen1ou"))
    ap.add_argument("--teams-b", default=str(root / "selfplay" / "data" / "teams" / "hl_05_26" / "gen1ou"))
    ap.add_argument("--teams-c", default=str(root / "selfplay" / "teams" / "strong_teams2" / "gen1ou"))
    ap.add_argument("--games", type=int, default=128)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--json-out", default="", help="optional path to write full JSON diagnostic report")
    args = ap.parse_args()

    device = torch.device(args.device)
    team_dirs = [t for t in (args.teams_a, args.teams_b, args.teams_c) if t and t.lower() != "none" and Path(t).exists()]
    assert team_dirs, "no valid team directories found"

    model, _ = load_loxias_ckpt(args.ckpt, device)
    print(f"=== Stage 0 Diagnostic: {args.ckpt} ({count_parameters(model):,} params, d={model.cfg.d} L={model.cfg.layers}) ===")

    res = {}
    res["dead_inputs"] = audit_dead_input_columns(model)
    print("\n[1] Dead-Input Column Norm Audit (<5% median):")
    for k, v in res["dead_inputs"].items():
        flag = "  <-- FLAG" if v["n_dead"] > 0 else ""
        print(f"  {k:12s} dim={v['in_dim']:3d} med={v['median_norm']:.4f} min={v['min_norm']:.4f} dead={v['n_dead']}{flag}")

    probe_data = collect_probe_batch(model, args.tables, team_dirs, device, games=args.games)
    snaps = probe_data["snaps"]
    snap0 = snaps[0]

    res["counterfactuals"] = run_counterfactual_probes(model, snap0)
    print("\n[2] Counterfactual Gen 1 Mechanic Probes:")
    for k, v in res["counterfactuals"].items():
        print(f"  {k:26s} {v}")

    res["swiglu_saturation"] = probe_swiglu_saturation(model, snap0)
    print("\n[3] SwiGLU / FFN Neuron-Firing Saturation (>50% flagged):")
    for k, v in res["swiglu_saturation"].items():
        flag = "  <-- SATURATED!" if v["flag_gt50pct"] else ""
        print(f"  {k:9s} fire={v['mean_fire_rate']:.3f} dead(<5%)={v['dead_lt5pct']:.3f} always(>95%)={v['always_gt95pct']:.3f} tot={v['total_saturated']:.3f}{flag}")

    res["weight_straightness"] = compute_weight_straightness(args.ckpts)
    print("\n[4] Per-Module Weight Straightness S_m:")
    for k, v in res["weight_straightness"].items():
        print(f"  {k:14s} {v}")

    # 5. Trunk gradient norm split
    m_v = snap0["valid"] & (~snap0["forced"])
    idx_g = torch.nonzero(m_v, as_tuple=False).squeeze(1)[:256]
    if idx_g.numel() >= 16:
        # Use non-trivial binary outcome targets so g_val measures real value gradient norm (not CE(p, p) ~ 0)
        win_bit = (torch.arange(idx_g.numel(), device=device) % 2 == 0).float()
        tgt_v = torch.stack([win_bit, 1.0 - win_bit, torch.zeros_like(win_bit)], dim=-1)
        adv_p = torch.randn(idx_g.numel(), device=device) * 0.15
        gp, gv, ga = measure_trunk_grad_split(
            model, snap0["ids"][idx_g], snap0["floats"][idx_g], snap0["legal"][idx_g],
            snap0["action"][idx_g], adv_p, tgt_v, snap0["oppact"][idx_g], amp=(device.type == "cuda"),
        )
        res["trunk_grad_split"] = {
            "g_pol": round(gp, 4), "g_val": round(gv, 4), "g_aux": round(ga, 4),
            "ratio_val_over_pol": round(gv / max(gp, 1e-8), 3),
            "ratio_aux_over_pol": round(ga / max(gp, 1e-8), 3),
        }
        print(f"\n[5] Trunk Gradient Norm Split: g_pol={gp:.3f} g_val={gv:.3f} ({gv/max(gp,1e-8):.2f}x) g_aux={ga:.3f} ({ga/max(gp,1e-8):.2f}x)")

    res["sarsa_q"] = check_sarsa_q_health(snaps)
    print(f"\n[6] Expected SARSA Q Health: {res['sarsa_q']}")

    res["team_sanitizer"] = sanitize_team_pools(team_dirs)
    print("\n[7] Team-Pool Sanitizer:")
    for k, v in res["team_sanitizer"].items():
        print(f"  {Path(k).parent.name}/{Path(k).name}: {v}")

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(res, indent=2) + "\n")
        print(f"\nSaved JSON report to {args.json_out}")


if __name__ == "__main__":
    main()
