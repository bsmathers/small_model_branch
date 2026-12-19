"""5-second CUDA/PyTorch backward NaN pinpointer for v10 distill_v65 & train_v9."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "selfplay" / "py"))

import pkrl  # noqa: E402
from distill_v65 import flat_distill_step_v65  # noqa: E402
from loxias_model import LoxiasConfig, LoxiasModel  # noqa: E402


def run_case(label: str, cfg: LoxiasConfig, batch: tuple, device: torch.device, amp: bool, compile_on: bool, anomaly: bool = False):
    torch.manual_seed(0)
    m = LoxiasModel(cfg).to(device).train()
    ids, fl, leg, frc, tlp, tpr, opp, pid, pfl, ko, kom, kp, kpm, km, kok = batch
    fn = torch.compile(flat_distill_step_v65, dynamic=False) if compile_on else flat_distill_step_v65
    m.zero_grad(set_to_none=True)
    ctx = torch.autograd.detect_anomaly(check_nan=True) if anomaly else torch.enable_grad()
    try:
        with ctx:
            loss, pk, vc, op, kl_k, bl = fn(
                m, ids, fl, leg, frc, tlp, tpr, opp, pid, pfl,
                ko, kom, kp, kpm, km, kok,
                torch.tensor(0.3, device=device), amp, 1.0, 0.1, 0.15, 0.08,
            )
            loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0))
        bad = [n for n, p in m.named_parameters() if p.grad is not None and not bool(torch.isfinite(p.grad).all())]
        print(f"  [{label:26s}] loss={float(loss.detach()):.4f} pk={float(pk):.4f} gn={gn:.4g} n_bad={len(bad)} bad[:5]={bad[:5]}")
        return len(bad) == 0 and torch.isfinite(torch.tensor(gn))
    except Exception as e:  # noqa: BLE001
        print(f"  [{label:26s}] EXCEPTION: {type(e).__name__}: {e}")
        return False


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"torch={torch.__version__} cuda={torch.version.cuda} dev={device} gpu={torch.cuda.get_device_name(0) if device.type == 'cuda' else 'cpu'}")
    tables = str(ROOT / "selfplay" / "data" / "tables")
    teams = (str(ROOT / "selfplay" / "teams" / "superpool" / "gen1ou"),)
    env = pkrl.Env(256, 4, 0, tables, teams)
    obs = env.reset()
    for _ in range(4):
        obs = env.step(pkrl.random_actions(obs))
    v = obs["valid"].bool()
    ids = obs["ids"][v].to(device)
    fl = obs["floats"][v].half().to(device)
    leg = obs["legal"][v].to(device)
    frc = obs["forced"][v].bool().to(device)
    pid = obs["priv_ids"][v].to(device)
    pfl = obs["priv_floats"][v].half().to(device)
    env.close()

    B = ids.shape[0]
    tlp = torch.log_softmax(torch.where(leg > 0, 0.0, -1e4), -1).clamp_min(-1e4)
    tpr = torch.full((B, 3), 1.0 / 3.0, dtype=torch.float16, device=device)
    opp = torch.full((B,), 320, dtype=torch.int16, device=device)
    ko = torch.zeros((B, 6, 2), device=device)
    kom = torch.ones((B, 6), device=device)
    km = torch.zeros((B, 2), device=device)
    kok = torch.ones((B,), device=device)
    batch = (ids, fl, leg, frc, tlp, tpr, opp, pid, pfl, ko, kom, ko, kom, km, kok)
    print(f"batch B={B} any_zero_legal={(leg.sum(-1) == 0).any().item()} n_forced={int(frc.sum())}")

    base_kw = dict(d=384, layers=8, ff=1024, emb=32, last_token=True, qk_norm=True, belief_input=True, belief_layer=3, softcap=30.0)
    v10_cfg = LoxiasConfig(**base_kw, swiglu=True, equivariant_roles=True, gen1_features=True, qk_policy=True, sarsa_q_head=True)

    ok_e_fp32 = run_case("v10 eager fp32", v10_cfg, batch, device, amp=False, compile_on=False)
    ok_e_bf16 = run_case("v10 eager bf16", v10_cfg, batch, device, amp=True, compile_on=False)
    ok_c_fp32 = run_case("v10 compile fp32", v10_cfg, batch, device, amp=False, compile_on=True)
    ok_c_bf16 = run_case("v10 compile bf16", v10_cfg, batch, device, amp=True, compile_on=True)

    if not ok_e_bf16:
        print("--- anomaly trace on v10 eager bf16 ---")
        run_case("v10 eager bf16 anomaly", v10_cfg, batch, device, amp=True, compile_on=False, anomaly=True)

    if not (ok_e_bf16 and ok_c_bf16):
        print("--- flag ablation (compile bf16) ---")
        for name, kw in [
            ("v6.5 baseline", dict(swiglu=False, equivariant_roles=False, gen1_features=False, qk_policy=False)),
            ("only swiglu", dict(swiglu=True, equivariant_roles=False, gen1_features=False, qk_policy=False)),
            ("only eq_roles", dict(swiglu=False, equivariant_roles=True, gen1_features=False, qk_policy=False)),
            ("only gen1_feat", dict(swiglu=False, equivariant_roles=False, gen1_features=True, qk_policy=False)),
            ("only qk_policy", dict(swiglu=False, equivariant_roles=False, gen1_features=False, qk_policy=True)),
        ]:
            run_case(name, LoxiasConfig(**base_kw, **kw), batch, device, amp=True, compile_on=not ok_c_bf16)


if __name__ == "__main__":
    main()
