#!/usr/bin/env python3
"""Resume isolated copies of one full checkpoint with controlled batch/LR/EMA changes.

No original checkpoint or trainer source is modified. Jobs run sequentially on one GPU.
Use --dry-run to inspect the exact recipe and commands before launching training.
"""
from __future__ import annotations

import argparse
import gc
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

from common import (REPO, arm_settings, checkpoint_args, digest, encode_flags,
                    path_options, save_json, trainer_options, validate_paths)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path, help="Full latest.pt, including live/EMA weights, optimizer, args and counters")
    p.add_argument("--out", required=True, type=Path, help="New output directory, or this suite's existing directory to resume")
    p.add_argument("--iterations", type=int, default=750, help="ADDITIONAL iterations for each arm")
    p.add_argument("--arms", nargs="+", choices=["control", "batch2", "batch4", "batch4_sqrt", "lr_half"],
                   default=["control", "batch2", "batch4", "batch4_sqrt", "lr_half"])
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    p.add_argument("--eval-seeds", type=int, nargs="+", default=[88001, 88003])
    p.add_argument("--eval-games", type=int, default=4000, help="Games per opponent per evaluation seed")
    p.add_argument("--eval-live", action="store_true", help="Also evaluate live weights, not only the EMA")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--batch-chunks", type=int, default=None, help="Required if saved run used auto batch size (0)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--dry-run", action="store_true", help="Snapshot checkpoint and write/print commands; no training/evaluation")
    path_options(p)
    args = p.parse_args()
    if args.iterations < 1 or args.eval_games < 4 or args.threads < 1:
        p.error("positive iterations/threads and at least four evaluation games required")
    if "control" not in args.arms or len(set(args.seeds)) != len(args.seeds):
        p.error("include control, and use distinct training seeds")
    import torch
    if args.device.startswith("cuda") and not torch.cuda.is_available() and not args.dry_run:
        p.error("CUDA unavailable")
    args.out = args.out.resolve()
    manifest_path = args.out / "manifest.json"
    source = args.out / "base.pt"
    old = json.loads(manifest_path.read_text()) if manifest_path.exists() else None
    if args.out.exists() and not old:
        p.error("Output directory already exists without this suite's manifest; choose a new directory")
    if not old:
        args.out.mkdir(parents=True)
        shutil.copy2(args.checkpoint, source)
    elif not source.exists() or digest(source) != old["base_sha256"]:
        p.error("Frozen base checkpoint is missing or changed; use a new output directory")
    ck = torch.load(source, map_location="cpu", weights_only=False)
    if not all(k in ck for k in ("cfg", "model", "ema", "opt", "state", "args")):
        p.error("Use a full latest.pt; weights-only initialization would confound this test with optimizer reset")
    a = checkpoint_args(ck, {k: getattr(args, k) for k in ["tables", "teams_a", "teams_b", "share_a", "batch_chunks"]})
    validate_paths(a)
    if a.batch_chunks <= 0:
        p.error("Saved batch_chunks is 0 (auto); pass the actual --batch-chunks from the run log")
    if getattr(a, "exit_decay", 0):
        p.error("exit_decay uses process-relative counters; this script cannot faithfully resume it. Use a checkpoint without it.")
    initial_it = int(ck["state"]["iteration"])
    target = initial_it + args.iterations
    cooldown_factor = 1.0
    if getattr(a, "lr_cooldown", 0):
        cooldown_factor = max(getattr(a, "lr_cooldown_floor", 0.05), min(1.0, (a.iterations-initial_it-1)/a.lr_cooldown))
    base = vars(a).copy()
    base.update(out=None, init=None, iterations=target, threads=args.threads, device=args.device,
                eval_opponent=["none"], eval_every=0, eval_minutes=0, value_warmup=0,
                aux_warmup=0, critic_warmup=0, shrink_perturb=1.0, ema_extra="", lr_cooldown=0,
                lr_scale=a.lr_scale*cooldown_factor)
    # Resume all other algorithm settings, optimizer moments, seen count and lr_mult.
    options = trainer_options()
    jobs = []
    arms = ["control"] + [x for x in args.arms if x != "control"]
    for seed in args.seeds:
        for arm in arms:
            settings = arm_settings(base, arm)
            settings["seed"] = seed
            folder = args.out / f"seed_{seed}" / arm
            cmd = [sys.executable, str(REPO / "selfplay/py/train_selfplay.py"), str(folder)] + encode_flags(settings, options)
            jobs.append(dict(seed=seed, arm=arm, folder=str(folder), settings=settings, command=cmd))
    manifest = dict(base_sha256=digest(source), original_source=str(args.checkpoint.resolve()), target_iteration=target,
                    initial_iteration=initial_it, cooldown_frozen_factor=cooldown_factor,
                    evaluation=dict(seeds=args.eval_seeds, games=args.eval_games, live=args.eval_live,
                                    teams=[a.teams_a, a.teams_b], share_a=a.share_a), jobs=jobs,
                    trainer_sha256=digest(REPO / "selfplay/py/train_selfplay.py"))
    if old and manifest != old:
        p.error("Resume settings/code differ from manifest.json; choose a new --out directory")
    save_json(manifest_path, manifest)
    print(f"Frozen base: {source}\n{len(jobs)} jobs, {args.iterations} additional iterations each.\n"
          f"Collection: {a.games} games × {a.turns} steps; nominal base update {a.batch_chunks*a.chunk*a.accum:,} decisions.", flush=True)
    if cooldown_factor != 1:
        print(f"Existing cooldown held at its current multiplier {cooldown_factor:g} for every arm.", flush=True)
    for j in jobs:
        s = j["settings"]
        print(f"seed {j['seed']}, {j['arm']}: accum={s['accum']} lr_scale={s['lr_scale']:.6g} ema={s['ema']:.9g}", flush=True)
    if args.dry_run:
        import shlex
        for j in jobs:
            print(shlex.join(j["command"]))
        return

    del ck
    sys.path.insert(0, str(REPO / "selfplay/py"))
    import evaluate as ev
    results_path = args.out / "results.json"
    results = json.loads(results_path.read_text()) if results_path.exists() else []
    done = {(r["seed"], r["arm"]) for r in results}

    def score(candidate, opponent, eval_seed):
        c = ev.make_player("sp:" + str(candidate), torch.device(args.device))
        o = ev.make_player("sp:" + str(opponent), torch.device(args.device))
        try:
            return ev.play(c, o, games=args.eval_games, tables=a.tables, teams=(a.teams_a, a.teams_b),
                           share_a=a.share_a, threads=args.threads, seed=eval_seed, temperature=1.0,
                           device=args.device, max_turns=a.max_turns)
        finally:
            del c, o
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def write_report():
        lines = ["Batch sweep: EMA scores unless weight=live. ± is ONE standard error from team-pair means.",
                 "Compare seed-matched control; evaluation seeds are not independent training replicas.",
                 "Runs have equal added collection iterations, approximately equal decisions; compare timings too.",
                 "Adam betas and adaptive KL controller are unchanged. Partial batches make nominal batch ratios approximate.",
                 "Resume restarts environment streams/memory (the original trainer does not save them).", ""]
        for r in results:
            lines.append(f"seed={r['seed']} arm={r['arm']} train_hours={r['train_seconds']/3600:.3f} "
                         f"added_decisions={r['added_decisions']:,}")
            for m in r["matches"]:
                v = m["result"]
                lines.append(f"  {m['weight']} vs {m['opponent']} eval_seed={m['eval_seed']}: "
                             f"{100*v['score']:.2f}% ± {100*v['se']:.2f}; "
                             f"cutoffs={v['cut_off']} invalid={v['invalid_actions']}")
        (args.out / "report.txt").write_text("\n".join(lines) + "\n")

    for j in jobs:
        if (j["seed"], j["arm"]) in done:
            continue
        folder = Path(j["folder"])
        folder.mkdir(parents=True, exist_ok=True)
        latest = folder / "latest.pt"
        if not latest.exists():
            shutil.copy2(source, latest)
        current = torch.load(latest, map_location="cpu", weights_only=False)
        current_it = int(current["state"]["iteration"])
        del current
        timing_path = folder / "suite_timing.json"
        elapsed = json.loads(timing_path.read_text())["seconds"] if timing_path.exists() else 0.0
        if current_it < target:
            print(f"Training seed={j['seed']} {j['arm']}; log: {folder / 'suite_train.log'}", flush=True)
            start = time.monotonic()
            try:
                with (folder / "suite_train.log").open("a") as f:
                    subprocess.run(j["command"], cwd=REPO, stdout=f, stderr=subprocess.STDOUT, check=True)
            finally:
                elapsed += time.monotonic() - start
                save_json(timing_path, {"seconds": elapsed})
        final = torch.load(latest, map_location="cpu", weights_only=False)
        if final["state"]["iteration"] < target:
            raise SystemExit(f"Training stopped before target: {folder}; rerun the same suite command to resume")
        base_state = torch.load(source, map_location="cpu", weights_only=False)["state"]
        added = int(final["state"]["seen"] - base_state["seen"])
        live = folder / "suite_live.pt"
        if args.eval_live:
            torch.save({"cfg": final["cfg"], "model": final["model"]}, live)
        del final
        matches = []
        candidates = [("ema", latest)] + ([("live", live)] if args.eval_live else [])
        opponents = [("base_ema", source)]
        if j["arm"] != "control":
            opponents.append(("control_ema", args.out / f"seed_{j['seed']}" / "control/latest.pt"))
        for weight, candidate in candidates:
            for name, opponent in opponents:
                for seed in args.eval_seeds:
                    r = score(candidate, opponent, seed)
                    matches.append(dict(weight=weight, opponent=name, eval_seed=seed, result=r))
                    print(f"  {weight} vs {name}, seed {seed}: {r['score']:.3%} ± {r['se']:.3%}", flush=True)
        results.append(dict(seed=j["seed"], arm=j["arm"], train_seconds=elapsed,
                            added_decisions=added, matches=matches))
        save_json(results_path, results)
        write_report()
    print(f"Done: {args.out / 'report.txt'}", flush=True)


if __name__ == "__main__":
    main()
