"""Stage 1 on one machine: distil Exeggcute into the self-play model, the starting point of the self-play run.

    python selfplay/distill.py --work /root/work/distill                       # everything, resumable
    python selfplay/distill.py --work /root/work/distill --games 30000     # (about 30k games per source)

Stages (each skipped when done; run the same command again after an interruption):
  1. setup        Zig, the pkmn engine, libpkrl (for the games against --eval-weights), the teams, the feature tables
                  (selfplay/launch.py's setup)
  2. data         per source (human, strong): the parsed games (bsmathers/labeled_gen1_retrajectories), Exeggcute's labels
                  (bsmathers/gen1ou-labels-backup <source>_labels.zip) and the raw logs (bsmathers/raw_replays), public; with
                  --games N, about N games per source (both points of view), the same games in all three
  3. events       selfplay/py/replay_events.py: each decision's battle-log rows
  4. build        metamon.recurrent.build --events: features, labels and rows per game (WORK/<source>/built_ev)
  5. train        selfplay/py/distill_selfplay.py (WORK/run): KL to Exeggcute's blend + the outcome for the value head
The model: WORK/run/weights_best.pt. Then on the GPU machine:
    python selfplay/launch.py --work /root/work/selfplay --init weights_best.pt
(both play the reference 1.3M model, selfplay/models/weights_10000.pt, during training)
Extra arguments after `--` go to distill_selfplay.py (e.g. -- --batch 128 --accum 2).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SP = REPO / "selfplay"
sys.path.insert(0, str(SP))
sys.path.insert(0, str(SP / "py"))
from cpus import available_cpus  # noqa: E402

SOURCES = {
    # source: (trajectories zip in --traj-repo, labels zip in --labels-repo, raw logs zip in --raw-repo)
    "human": ("human.zip", "human_labels.zip", "human_logs.zip"),
    "strong": ("strong_bot.zip", "strong_labels.zip", "strong_model_replays.zip"),
}


def say(text: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} distill: {text}", flush=True)


def run(cmd: list, env: dict | None = None) -> None:
    say("$ " + " ".join(str(c) for c in cmd))
    subprocess.run([str(c) for c in cmd], check=True, env=env)


def download(repo: str, name: str, work: Path, args) -> str:
    if args.zip_dir:  # (local copies of the archives: tests, or a machine without the network)
        return os.path.join(args.zip_dir, name)
    from huggingface_hub import hf_hub_download

    say(f"downloading {repo}/{name}")
    return hf_hub_download(repo_id=repo, repo_type="dataset", filename=name, local_dir=str(work / "hf"))


def members(path: str, suffixes: tuple[str, ...]):
    """A zip's files with these suffixes, by basename (no folders, no hidden files: nothing outside the destination)."""
    z = zipfile.ZipFile(path)
    out = [(os.path.basename(m), m) for m in z.namelist()
           if not m.endswith("/") and not m.startswith("__MACOSX") and not os.path.basename(m).startswith(".")
           and os.path.basename(m).endswith(suffixes)]
    return z, out


def _game(b: str) -> str:
    return b.split("_")[0]


def _raw_game(b: str) -> str:
    return b.rsplit(".", 1)[0].replace("_", "-")


def _extract(items, opener, dest: Path, keep: set, key, overwrite: bool = False) -> int:
    n = 0
    for b, ref in items:
        if key(b) not in keep or (not overwrite and (dest / b).exists()):
            continue
        with opener(ref) as f, open(dest / b, "wb") as o:  # (the basename only)
            o.write(f.read())
        n += 1
    return n


def _done_with(z, args) -> None:
    path = z.filename
    z.close()
    if not args.keep_zips and not args.zip_dir:
        os.remove(path)  # (each archive is deleted once extracted: the disk holds one big archive at a time)


def fetch_source(name: str, args, work: Path) -> Path:
    src = work / name
    traj, labels, raw = src / "trajectories", src / "labels", src / "raw"
    marker = src / ".data_done"
    if marker.exists():
        say(f"{name}: data already here ({marker.read_text().strip()})")
        return src
    for d in (traj, labels, raw):
        d.mkdir(parents=True, exist_ok=True)
    traj_zip, labels_zip, raw_zip = SOURCES[name]
    local = dict(x.split("=", 1) for x in args.local) if args.local else {}

    def pick(traj_names, raw_names) -> set:
        ids = sorted({_game(b) for b in traj_names} & {_raw_game(b) for b in raw_names})
        every = max(1, len(ids) // args.games) if args.games else 1
        keep = set(ids[::every])
        say(f"{name}: {len(ids)} games with both a parsed game and a raw log; keeping every {every}th ({len(keep)})")
        return keep

    counts = {}
    if name in local:
        t_dir, l_dir, r_dir = local[name].split(",")
        opener = lambda ref: open(ref, "rb")
        t = [(f, os.path.join(t_dir, f)) for f in os.listdir(t_dir) if f.endswith(".json.lz4")]
        l = [(f, os.path.join(l_dir, f)) for f in os.listdir(l_dir) if f.endswith(".npz")]
        r = [(f, os.path.join(r_dir, f)) for f in os.listdir(r_dir) if f.endswith((".log", ".json"))]
        keep = pick([b for b, _ in t], [b for b, _ in r])
        counts = {"traj": _extract(t, opener, traj, keep, _game), "labels": _extract(l, opener, labels, keep, _game),
                  "raw": _extract(r, opener, raw, keep, _raw_game)}
    else:
        # one archive on disk at a time (the strong source's parsed games are 14 GB): the raw logs' list first (small), then
        # the parsed games, extracted and deleted, then the labels (which replace any label file the games' archive had),
        # then the raw logs
        zr, mr = members(download(args.raw_repo, raw_zip, work, args), (".log", ".json"))
        zt, mt = members(download(args.traj_repo, traj_zip, work, args), (".json.lz4", ".npz"))
        keep = pick([b for b, _ in mt if b.endswith(".json.lz4")], [b for b, _ in mr])
        counts["traj"] = _extract([m for m in mt if m[0].endswith(".json.lz4")], zt.open, traj, keep, _game)
        _extract([m for m in mt if m[0].endswith(".npz")], zt.open, labels, keep, _game)
        _done_with(zt, args)
        zl, ml = members(download(args.labels_repo, labels_zip, work, args), (".npz",))
        counts["labels"] = _extract(ml, zl.open, labels, keep, _game, overwrite=True)
        _done_with(zl, args)
        counts["raw"] = _extract(mr, zr.open, raw, keep, _raw_game)
        _done_with(zr, args)
    marker.write_text(f"{len(keep)} games: {counts}\n")
    say(f"{name}: extracted {counts}")
    return src


def main() -> None:
    argv = sys.argv[1:]
    extra = argv[argv.index("--") + 1:] if "--" in argv else []
    argv = argv[: argv.index("--")] if "--" in argv else argv
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--work", default=os.path.expanduser("~/work/distill"))
    ap.add_argument("--mix", action="append", default=[], help="source=weight (default human=0.4, strong=0.6: the 1.3M recipe's)")
    ap.add_argument("--games", type=int, default=0, help="about this many games per source (0: all)")
    ap.add_argument("--eval-weights", default=str(SP / "models" / "weights_10000.pt"),
                    help="a 1.3M PolicyValueModel to play at every validation (default: the reference weights_10000.pt in the repository; "
                         "'none': no games)")
    ap.add_argument("--eval-games", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=available_cpus(), help="processes for parsing and building (default: the CPUs this container may use)")
    ap.add_argument("--traj-repo", default="bsmathers/labeled_gen1_retrajectories")
    ap.add_argument("--labels-repo", default="bsmathers/gen1ou-labels-backup")
    ap.add_argument("--raw-repo", default="bsmathers/raw_replays")
    ap.add_argument("--local", action="append", default=[], help="source=TRAJ_DIR,LABELS_DIR,RAW_DIR: local folders instead of the downloads")
    ap.add_argument("--keep-zips", action="store_true")
    ap.add_argument("--zip-dir", default=None, help="a folder with the archives already downloaded (their dataset names), instead of downloading")
    ap.add_argument("--skip-setup", action="store_true", help="(no engine or library: no games against --eval-weights)")
    args = ap.parse_args(argv)
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    mix = dict(m.split("=", 1) for m in args.mix) if args.mix else {"human": "0.4", "strong": "0.6"}
    py = sys.executable
    env = {**os.environ, "PYTHONPATH": f"{REPO}{os.pathsep}{os.environ.get('PYTHONPATH', '')}"}
    env.setdefault("METAMON_CACHE_DIR", str(work / "metamon-cache"))
    os.makedirs(env["METAMON_CACHE_DIR"], exist_ok=True)

    # 1. setup
    paths = None
    if not args.skip_setup:
        from launch import setup

        paths = setup(work)
    tables = SP / "data" / "tables" / "tables"
    if not (tables / "species_ids.json").exists():
        sys.path.insert(0, str(REPO))
        from metamon.recurrent.tables import Tables

        Tables.from_dex(1).write(tables)
    # the parser's usage statistics, once, before any parallel stage; then Hugging Face offline for the stages (as
    # metamon.recurrent.launch does): parallel first downloads race, and unauthenticated requests are rate-limited
    cache = Path(env["METAMON_CACHE_DIR"])
    if not (cache / ".usage_stats_done").exists():
        run([py, "-c", "from metamon.data.download import download_usage_stats; download_usage_stats(1)"], env)
        (cache / ".usage_stats_done").write_text("ok\n")
    offline = {**env, "HF_HUB_OFFLINE": "1"}
    # 2-4. data, events, build
    sources = []
    for name, weight in mix.items():
        if float(weight) <= 0:
            continue
        if name not in SOURCES:
            raise SystemExit(f"unknown source {name} (known: {', '.join(SOURCES)})")
        src = fetch_source(name, args, work)
        events, built = src / "events", src / "built_ev"
        def coverage() -> tuple[int, int]:
            """(points of view whose rows are there under the trajectory's own name, points of view)"""
            t = {n[: -len(".json.lz4")] for n in os.listdir(src / "trajectories") if n.endswith(".json.lz4")}
            e = {n[: -len(".npz")] for n in os.listdir(events) if n.endswith(".npz")} if events.exists() else set()
            return len(t & e), len(t)

        have, total = coverage()
        if not (src / ".events_done").exists() or have < 0.98 * total:  # (an earlier run's marker counted files, not names)
            for attempt in range(3):  # (each run only redoes the games still missing rows, and renames misnamed files)
                run([py, SP / "py" / "replay_events.py", src / "raw", events, "--workers", args.workers, "--only", src / "trajectories"], offline)
                have, total = coverage()
                say(f"{name}: rows for {have} of {total} points of view ({100 * have / max(total, 1):.1f}%)")
                if have >= 0.98 * total:
                    break
            else:
                raise SystemExit(f"{name}: rows for only {have} of {total} points of view after 3 tries: see the failure reasons above")
            (src / ".events_done").write_text(f"{have} of {total}\n")
            (src / ".built_done").unlink(missing_ok=True)  # (the build then adds the games that had no rows before)
        if not (src / ".built_done").exists():
            run([py, "-m", "metamon.recurrent.build", src / "trajectories", src / "labels", built, tables, "--workers", args.workers,
                 "--events", events], offline)
            (src / ".built_done").write_text("ok\n")
        sources += ["--source", f"{name}={built}:{weight}"]
    # 5. train
    cmd = [py, SP / "py" / "distill_selfplay.py", work / "run", *sources, "--workers", min(12, args.workers)]
    if args.skip_setup and args.eval_weights == ap.get_default("eval_weights"):
        args.eval_weights = "none"  # (no engine library: no games, unless asked for)
    if args.eval_weights and args.eval_weights != "none":
        if paths is None:
            raise SystemExit("--eval-weights needs the setup (the engine library): drop --skip-setup")
        cmd += ["--eval-opponent", f"w10000=pv:{os.path.abspath(args.eval_weights)}", "--eval-games", args.eval_games,
                "--tables", paths["tables"], "--teams-a", paths["teams_a"], "--teams-b", paths["teams_b"]]
    if not args.eval_weights or args.eval_weights == "none":
        cmd += ["--eval-opponent", "none"]
    run(cmd + extra, env)
    say(f"done: {work / 'run' / 'weights_best.pt'} (start self-play with train_selfplay.py --init on it)")


if __name__ == "__main__":
    main()
