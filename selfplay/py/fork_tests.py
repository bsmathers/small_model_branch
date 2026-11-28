"""Fork tests: does a change break the model, or help it? Each variant trains from the same base for N iterations with one
change, then is checked and played. The base is either
  - model weights (a {"cfg", "model"} file such as selfplay/models/selfplay_v1.pt): each fork is a fresh run from them, at
    iteration 0 with a fresh optimizer (train_selfplay.py --init); or
  - a run state (a latest.pt): each fork continues it, optimizer and iteration count included.
The checks:
  - the run itself: finished, no stop, no skipped (non-finite) steps beyond 2%, entropy within ±40% of its start;
  - its EMA against the base state (4,000 paired games, ±0.8) and against the 1.3M reference (1,000 games);
  - against the control fork (the unchanged continuation, run first), when that exists: the effect of the change.
Verdicts: BROKEN (the run failed, or it lost more than 5 points against the base, or entropy moved more than 40%), WARN (lost
more than 1.5 points against the base), OK. Results: WORK/forks.jsonl and WORK/forks.md (a table), updated after each
variant. Resumable: a variant already finished is not rerun; one interrupted continues from its own latest.pt.

    python selfplay/py/fork_tests.py --base selfplay/models/selfplay_v1.pt --work /root/work/forks_v2 --iterations 250
    python selfplay/py/fork_tests.py --base ... --work ... --variants control G B --iterations 500

The base flags are v1's final settings (--base-flags to change them); a variant's flags come after them, so they override.
"""
from __future__ import annotations

import argparse
import gc
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import evaluate as evalmod  # noqa: E402

BASE_FLAGS = ("--games 4096 --turns 16 --batch-chunks 1024 --accum 3 --lr-scale 0.5 --adv-cap-quantile 0.95 --adv-rescale rms "
              "--start-iteration 307 --value-warmup 0")  # (v1's schedules where it ended: magnet 0.009, the lr at its ceiling)
VARIANTS = {
    "control": "",
    # v2 (V2_PLAN.md)
    "H_oppact": "--oppact-weight 0.1 --aux-warmup 10",
    "C_belief": "--belief-weight 1.0 --aux-warmup 10",
    "A_critic": "--critic --critic-warmup 25",
    "B_dice": "--dice-k 4",
    "G_lookahead": "--look-frac 0.1 --look-seeds 2 --look-eta 0.2 --look-weight 0.5",
    "D_burnin": "--burn-in 8",
    "D_chunk16": "--chunk 16 --batch-chunks 512",
    "K_cumulants": "--cumulant-weight 0.5 --aux-warmup 10",
    "M_damage": "--damage-matrix",
    "V_newvalue": "--new-value-head --value-warmup 30 --warmup-lr-mult 10",
    # v3: the search teacher (ExIt) on 20% of decisions; lambdas calibrated to the PPO term's gradient at the start
    # (X1-X5, X7 with the forward KL(target || pi): stopped; it raises the entropy without bound: the policy is pulled
    # toward the mean of noisy softmax targets, broader than any one, and each iteration's target starts from the new policy)
    "X1_kl": "--exit-frac 0.2 --exit-kl 1",
    "X6_epg": "--exit-frac 0.2 --exit-epg 1",  # the search's Q as a critic: an expected policy gradient (EPG, Muesli)
    # v3 imitation by the reverse KL(pi || target): the policy goes toward softmax(logits + E[sigma]); noise averages out
    "R1_rkl": "--exit-frac 0.2 --exit-rkl 1",  # (Muesli's CMPO / MPO direction; MMD / R-NaD)
    "R2_rkl2": "--exit-frac 0.2 --exit-rkl 2",  # twice as strong
    "R3_half": "--exit-frac 0.2 --exit-rkl 0.5",  # half as strong
    "R4_act": "--exit-frac 0.2 --exit-rkl 1 --exit-act",  # and the search plays the searched moves (out of PPO) (ExIt)
    "R5_decay": "--exit-frac 0.2 --exit-rkl 2 --exit-decay 250",  # 2 lambda falling to 0 over the run (kickstarting)
    "R6_value": "--exit-frac 0.2 --exit-rkl 1 --exit-value 1",  # and the value toward the search's value (MuZero)
    "R7_select": "--exit-frac 0.2 --exit-rkl 1 --exit-select entropy",  # R1, the most uncertain 20% searched (same compute)
    # v3, batch 2: the search as a critic only (the imitation variants all lost to the control: imitating a best response to
    # the current policy sharpens it toward an exploitable one); and the run-to-run noise of a 250-iteration run
    "control_s2": "--seed 1",
    # the exploiter: a best response to the frozen base (its 'vs base' score: how exploitable the base is), no magnet
    "XP_exploit": "--frozen-opponent {base} --magnet-scale 0",
    # the luck correction (luck.py): each turn re-run 4 times with fresh dice by the engine, g fitted online
    "L1_luck": "--luck",
    # regularization: the magnet x10 v2b's (0.5 -> 5: ~0.04, the 0.05-0.2 range of Rudolph et al. 2025's tuned PG methods)
    "M10_magnet": "--magnet-scale 5",
    # ExIt on top of the luck correction: full-width expectimax Q (unbiased, every move) as a critic on the 1% most
    # uncertain decisions; compare with L1_luck (the same, without search)
    # (~300 network evaluations a search: about +5 s an iteration at 1% of a fork's 124,000 decisions)
    "F1_fw": "--luck --exit-frac 0.01 --exit-select entropy --exit-epg 1 --exit-teacher fullwidth --exit-worlds 2 --exit-chance 2",
    # (~1,200 a search, 4 worlds x 4 dice: about +19 s an iteration: does the label quality matter?)
    "F2_fw44": "--luck --exit-frac 0.01 --exit-select entropy --exit-epg 1 --exit-teacher fullwidth --exit-worlds 4 --exit-chance 4",
    # plateau breakers (the Discord archive; mewstruck-vgc; Ash & Adams 2020): the learning rate down, up; plasticity
    "C1_cool": "--lr-cooldown 750",  # v2b's constant lr falling linearly to 5% over the 750 iterations
    "LR2_up": "--lr-scale 1.0",  # twice v2b's (the schedule's cap, 1e-4 at this batch): 'cutting the lr caused plateaus'
    "P1_shrink": "--shrink-perturb 0.8",  # v2b's weights x0.8 + a fresh initialization x0.2, then trained  # the control with other games and sampling: how far two identical runs differ
    "E1_sel": "--exit-frac 0.2 --exit-epg 1 --exit-select entropy",  # X6, the most uncertain 20% searched (same compute)
    "E2_part": "--exit-frac 0.2 --exit-epg 1 --exit-particles 4",  # X6, the search's worlds from 4 persistent particles
    "E3_epg2": "--exit-frac 0.2 --exit-epg 2",  # X6 at 2 lambda
    "E4_both": "--exit-frac 0.2 --exit-epg 1 --exit-select entropy --exit-particles 4",  # E1 and E2 together
    # E: flags
    "E_lr1": "--lr-scale 1",
    "E_filter75": "--filter-quantile 0.75",
    "E_valueall": "--value-all",
    "E_lam65": "--lambda-value 0.65",
}


def run_log(path: Path) -> dict:
    """Facts from a fork's log.txt: iterations, entropy at the start and the end, skipped steps, stops, speed, v2 notes."""
    it = re.compile(r"iter (\d+).*? entropy ([\d.]+).*? steps (\d+)(?: \(skipped (\d+))?.*?\(([\d,]+) decisions/s\)")
    rows = []
    stopped = False
    for line in path.read_text().splitlines() if path.exists() else []:
        if "stopping:" in line:
            stopped = True
        m = it.search(line)
        if m:
            rows.append((int(m.group(1)), float(m.group(2)), int(m.group(3)), int(m.group(4) or 0), int(m.group(5).replace(",", "")),
                         line.split("| v2: ")[1] if "| v2: " in line else ""))
    if not rows:
        return {"iterations": 0, "stopped": stopped}
    k = max(1, min(20, len(rows) // 5))
    ent0 = sum(r[1] for r in rows[:k]) / k
    ent1 = sum(r[1] for r in rows[-k:]) / k
    steps = sum(r[2] + r[3] for r in rows)
    return {"iterations": len(rows), "last_iteration": rows[-1][0], "entropy_start": ent0, "entropy_end": ent1,
            "skipped_share": sum(r[3] for r in rows) / max(steps, 1), "decisions_per_s": sum(r[4] for r in rows[-k:]) / k,
            "v2_last": rows[-1][5], "stopped": stopped}


def score(cand: str, opp: str, games: int, args, device) -> dict:
    r = evalmod.play(evalmod.make_player(cand, device), evalmod.make_player(opp, device), games=games, tables=args.tables,
                     teams=(args.teams_a, args.teams_b), threads=args.threads, seed=args.eval_seed, device=device)
    return {"score": r["score"], "se": r["se"], "games": r["games"]}


def verdict(rec: dict) -> str:
    run = rec["run"]
    if run.get("stopped") or run["iterations"] == 0 or rec.get("error"):
        return "BROKEN (the run failed)"
    if run["skipped_share"] > 0.02:
        return f"BROKEN ({100 * run['skipped_share']:.0f}% of steps not finite)"
    e0, e1 = run["entropy_start"], run["entropy_end"]
    if e0 > 0 and abs(e1 / e0 - 1) > 0.4:
        return f"BROKEN (entropy {e0:.3f} -> {e1:.3f})"
    s = rec["vs_base"]["score"]
    if s < 0.45:
        return f"BROKEN ({100 * s:.1f}% vs the base)"
    if s < 0.485:
        return f"WARN ({100 * s:.1f}% vs the base)"
    return "OK"


def write_table(work: Path, records: list) -> None:
    lines = ["| variant | flags | verdict | vs base | vs control | vs w10000 | entropy start -> end | decisions/s | v2 (last iteration) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in records:
        vc = r.get("vs_control")
        vb, vw, run = r["vs_base"], r["vs_ref"], r["run"]
        ctrl = f"{100 * vc['score']:.1f}% ± {100 * vc['se']:.1f}" if vc else "-"
        lines.append(f"| {r['variant']} | `{r['flags'] or '(none)'}` | {r['verdict']} | {100 * vb['score']:.1f}% ± {100 * vb['se']:.1f} | "
                     f"{ctrl} | "
                     f"{100 * vw['score']:.1f}% | {run.get('entropy_start', 0):.3f} -> {run.get('entropy_end', 0):.3f} | "
                     f"{run.get('decisions_per_s', 0):,.0f} | {run.get('v2_last', '')[:120]} |")
    (work / "forks.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, help="model weights to start each fork from at iteration 0 (selfplay/models/"
                                                  "selfplay_v1.pt), or a run state (latest.pt) to continue")
    ap.add_argument("--work", required=True)
    ap.add_argument("--variants", nargs="*", default=list(VARIANTS), help=f"names from: {', '.join(VARIANTS)} (default: all, control first)")
    ap.add_argument("--iterations", type=int, default=1000, help="iterations per fork")
    ap.add_argument("--base-flags", default=BASE_FLAGS)
    ap.add_argument("--extra", action="append", default=[], help="NAME=FLAGS: an extra variant (repeatable)")
    ap.add_argument("--control", default=None, help="an existing control fork's latest.pt to compare every variant with (instead of "
                                                    "the control variant of this run): it must have been trained from the same base with "
                                                    "the same base flags and number of iterations")
    ap.add_argument("--eval-games", type=int, default=4000)
    ap.add_argument("--ref-games", type=int, default=1000)
    ap.add_argument("--reference", default=f"pv:{evalmod.REFERENCE}")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--eval-seed", type=int, default=12345)
    ap.add_argument("--tables", default=str(REPO / "selfplay" / "data" / "tables"))
    ap.add_argument("--teams-a", default=str(REPO / "duel" / "teamset"))
    ap.add_argument("--teams-b", default=str(REPO / "selfplay" / "data" / "teams" / "hl_05_26" / "gen1ou"))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    variants = dict(VARIANTS)
    for spec in args.extra:
        name, _, flags = spec.partition("=")
        variants[name] = flags
    names = list(args.variants)
    for spec in args.extra:
        if spec.partition("=")[0] not in names:
            names.append(spec.partition("=")[0])
    if args.control and not Path(args.control).exists():
        raise SystemExit(f"--control {args.control}: no such file")
    if "control" in names:  # (the control first: the others are compared with it)
        names.remove("control")
        names.insert(0, "control")
    unknown = [n for n in names if n not in variants]
    if unknown:
        raise SystemExit(f"unknown variants {unknown}; known: {', '.join(variants)}")
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    base = Path(args.base)
    base_ck = torch.load(base, map_location="cpu", weights_only=False)
    fresh = "state" not in base_ck  # (weights: a fresh run from them; a run state: continued)
    base_it = 0 if fresh else base_ck["state"]["iteration"]
    del base_ck
    target = base_it + args.iterations
    device = torch.device(args.device)
    done = {}
    results = work / "forks.jsonl"
    if results.exists():
        for line in results.read_text().splitlines():
            r = json.loads(line)
            if r.get("error") and not (Path(work) / f"fork_{r['variant']}" / "latest.pt").exists():
                continue  # (a run that failed before saving anything: run again)
            done[r["variant"]] = r
    how = "fresh runs from the weights at iteration 0" if fresh else f"continuing the run state from iteration {base_it}"
    print(f"forks of {base} ({how}) for {args.iterations} iterations each: {', '.join(names)}", flush=True)
    for name in names:
        if name in done:
            print(f"{name}: done ({done[name]['verdict']})", flush=True)
            continue
        d = work / f"fork_{name}"
        d.mkdir(exist_ok=True)
        if not fresh and not (d / "latest.pt").exists():
            shutil.copy2(base, d / "latest.pt")
        flags = variants[name].replace("{base}", str(base))  # ({base}: the base weights, e.g. an exploiter's frozen opponent)
        cmd = ([sys.executable, str(HERE / "train_selfplay.py"), str(d)] + args.base_flags.split() + flags.split()
               + (["--init", str(base)] if fresh else [])
               + ["--iterations", str(target), "--eval-opponent", "none", "--eval-every", "0", "--eval-minutes", "0",
                  "--tables", args.tables, "--teams-a", args.teams_a, "--teams-b", args.teams_b]
               + (["--threads", str(args.threads)] if args.threads else []))
        t0 = time.time()
        print(f"{name}: training ({' '.join(flags.split()) or 'no change'}) -> {d}/train.log", flush=True)
        # (this process's evaluations leave memory cached on the GPU: given back before a training needs the card)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        with open(d / "train.log", "a") as f:
            code = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
        rec = {"variant": name, "flags": flags, "hours": round((time.time() - t0) / 3600, 2), "run": run_log(d / "log.txt")}
        if code != 0:
            rec["error"] = f"exit code {code} (see {d}/train.log)"
        cand = f"sp:{d / 'latest.pt'}"
        try:
            rec["vs_base"] = score(cand, f"sp:{base}", args.eval_games, args, device)
            rec["vs_ref"] = score(cand, args.reference, args.ref_games, args, device)
            ctrl = Path(args.control) if args.control else work / "fork_control" / "latest.pt"
            if name != "control" and (args.control or "control" in done) and ctrl.exists():
                rec["vs_control"] = score(cand, f"sp:{ctrl}", args.eval_games, args, device)
        except Exception as e:  # noqa: BLE001
            rec["error"] = (rec.get("error", "") + f"; evaluation failed: {type(e).__name__}: {e}").strip("; ")
            rec.setdefault("vs_base", {"score": 0.0, "se": 0.0, "games": 0})
            rec.setdefault("vs_ref", {"score": 0.0, "se": 0.0, "games": 0})
        rec["verdict"] = verdict(rec)
        done[name] = rec
        with open(results, "a") as f:
            f.write(json.dumps(rec) + "\n")
        write_table(work, [done[n] for n in names if n in done])
        vc = rec.get("vs_control")
        print(f"{name}: {rec['verdict']}; vs base {100 * rec['vs_base']['score']:.1f}%"
              + (f", vs control {100 * vc['score']:.1f}% ± {100 * vc['se']:.1f}" if vc else "")
              + f", vs w10000 {100 * rec['vs_ref']['score']:.1f}%; {rec['hours']} h", flush=True)
    print(f"summary: {work / 'forks.md'}", flush=True)


if __name__ == "__main__":
    main()
