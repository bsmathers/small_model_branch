"""The battle-log rows of every decision of parsed replays, for distilling into the self-play model.

The recurrent pipeline's trajectories (metamon.recurrent.parse) have one state per decision of the observer (its turns and its
forced switches). This re-parses each raw replay with the same parser and records where in the log each of those states is
made (a turn's state, the battle at the end of that turn, at the next |turn| line; a forced switch's at the replacement's
|switch|), then converts the log between one state
and the next (showdown_events.py, exact against the engine) into rows: the events since the observer's previous decision, the
latest MAX_EVENTS kept, as the self-play environment gives them.

One `<trajectory stem>.npz` per point of view: events uint8 [S, 32, 12], n_events uint8 [S], turn int16 [S], forced bool [S]
(S = the trajectory's states; turn and forced let the build check the alignment).

    python replay_events.py RAW_DIR OUT_DIR [--workers N]
"""
from __future__ import annotations

import argparse
import os
import random
import sys
import warnings
import zlib
from datetime import datetime
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
from showdown_events import ShowdownLog  # noqa: E402
from cpus import available_cpus  # noqa: E402

MAX_EVENTS = 32
FIELDS = 12

_POS = {"i": 0}  # the index of the log message being interpreted


def _install_stamps() -> None:
    """Each Turn made by the parser records where in the log it was made (`_cut`: the states' log boundaries)."""
    from metamon.backend.replay_parser import forward
    from metamon.backend.replay_parser.replay_state import Turn

    if getattr(Turn, "_stamped", False):
        return
    interpret = forward.SimProtocol.interpret_message

    def interpret_message(self, message):
        r = interpret(self, message)
        _POS["i"] += 1
        return r

    next_turn, subturn = Turn.create_next_turn, Turn.create_subturn

    def create_next_turn(self):
        # A Turn holds the battle at the end of its turn: its state is the decision of the next turn, made at the next |turn|
        # line, where the parser makes the next Turn (the last Turn's state, the end of the game, ends at the end of the log)
        t = next_turn(self)
        self._end = _POS["i"] + 1
        return t

    def create_subturn(self, force_switch):
        # a forced switch's state: a copy made at the replacement's |switch| line, which comes after its decision
        t = subturn(self, force_switch)
        t._sub_cut = _POS["i"]
        return t

    forward.SimProtocol.interpret_message = interpret_message
    Turn.create_next_turn, Turn.create_subturn = create_next_turn, create_subturn
    Turn._stamped = True


def trajectory_stems(only_dir: str | None) -> dict[str, list[str]]:
    """The trajectories' file stems by game id (both points of view)."""
    stems: dict[str, list[str]] = {}
    if only_dir:
        for n in os.listdir(only_dir):
            if n.endswith(".json.lz4"):
                stems.setdefault(n.split("_")[0], []).append(n[: -len(".json.lz4")])
    return stems


def match_stem(stem: str, candidates: list[str]) -> str:
    """The trajectory stem of the same game and point of view: the same id, players (observer first) and result. The date in
    a stem is the game's timestamp in the local time zone of the machine that parsed it, so it is not compared (a UTC
    machine names a quarter of the games a day later than the published trajectories)."""
    parts = stem.split("_")
    key = (parts[0], "_".join(parts[2:-2]), parts[-1])  # (id, "player_vs_opponent", result; rating and date left out)
    hits = [c for c in candidates if (c.split("_")[0], "_".join(c.split("_")[2:-2]), c.split("_")[-1]) == key]
    return hits[0] if len(hits) == 1 else stem


def _parser_class():
    from metamon.recurrent.parse import RecurrentReplayParser

    class EventsParser(RecurrentReplayParser):
        """parse.py's parser; instead of the trajectory, it writes each state's log rows."""

        def __init__(self, out_dir: str, stems: dict[str, list[str]] | None = None):
            super().__init__(replay_output_dir=None)
            self.events_dir = out_dir
            self.stems = stems or {}
            self.lines: list[str] = []
            self.written = 0

        def parse_data(self, gameid, data, pov_username=None):
            self.lines = ["|" + "|".join(m) for m in self.clean_log(data)]
            _POS["i"] = 0
            return super().parse_data(gameid, data, pov_username)

        def save_to_disk(self, replay, time_played, player_username, opponenent_username):
            if replay.result is None:
                return
            # parse.py's file name (the trajectory's stem)
            stem = f"{replay.gameid}_{replay.rating}_{player_username}_vs_{opponenent_username}_{time_played.strftime('%m-%d-%Y')}_{replay.result}"
            stem = match_stem(stem, self.stems.get(replay.gameid, []))  # (the trajectory's own name, whatever its date)
            viewer = "p1" if replay.from_p1_pov else "p2"
            turns = list(replay.povturnlist)
            log = ShowdownLog()
            S = len(turns)
            events = np.zeros((S, MAX_EVENTS, FIELDS), np.uint8)
            n_events = np.zeros(S, np.uint8)
            turn_no = np.zeros(S, np.int16)
            forced = np.zeros(S, bool)
            start = 0
            for i, t in enumerate(turns):
                cut = getattr(t, "_sub_cut", None) if getattr(t, "is_force_switch", False) else getattr(t, "_end", len(self.lines))
                if cut is None or cut < start:
                    raise ValueError(f"{stem}: state {i} has no log position")
                rows = log.update(self.lines[start:cut], viewer)[-MAX_EVENTS:]
                start = cut
                if rows:
                    events[i, : len(rows)] = np.asarray(rows, np.uint8)
                n_events[i] = len(rows)
                turn_no[i] = t.turn_number if t.turn_number is not None else -1
                forced[i] = bool(getattr(t, "is_force_switch", False))
            tmp = os.path.join(self.events_dir, stem + ".npz.partial")
            with open(tmp, "wb") as f:
                np.savez_compressed(f, events=events, n_events=n_events, turn=turn_no, forced=forced)
            os.replace(tmp, os.path.join(self.events_dir, stem + ".npz"))
            self.written += 1

    return EventsParser


_STEMS: dict[str, list[str]] = {}


def _init_worker(only_dir):
    global _STEMS
    _STEMS = trajectory_stems(only_dir)


def _work(job):
    path, out_dir = job
    _install_stamps()
    warnings.simplefilter("ignore")
    parser = _parser_class()(out_dir, _STEMS)
    try:
        ok = parser.parse_replay(path)
    except Exception as e:  # (one odd game must not stop the rest)
        return path, f"{type(e).__name__}: {e}"
    if ok:
        return path, parser.written
    kinds = [f"{k}/{name}" for k, v in parser.error_history.items() for name in v]
    return path, "parse failed: " + (", ".join(kinds) or "unknown")


def main() -> None:
    # (parse.py's reproducibility: a fixed hash seed, as it re-executes itself with)
    if os.environ.get("PYTHONHASHSEED") != "0":
        os.environ["PYTHONHASHSEED"] = "0"
        os.execv(sys.executable, [sys.executable, *sys.argv])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("raw_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--workers", type=int, default=available_cpus())
    ap.add_argument("--only", default=None, help="a trajectory folder: only the games it has")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    files = sorted(os.path.join(args.raw_dir, f) for f in os.listdir(args.raw_dir) if f.endswith((".log", ".json")))
    gid = lambda f: os.path.basename(f).rsplit(".", 1)[0].replace("_", "-")
    _init_worker(args.only)
    stems = _STEMS
    written = {n[: -len(".npz")] for n in os.listdir(args.out_dir) if n.endswith(".npz")}
    if args.only:
        # files written under another date (an earlier run's names: the parsing machine's time zone) take their
        # trajectory's name, so that nothing is parsed again
        renamed = 0
        for w in sorted(written):
            target = match_stem(w, stems.get(w.split("_")[0], []))
            if target != w and target not in written:
                os.replace(os.path.join(args.out_dir, w + ".npz"), os.path.join(args.out_dir, target + ".npz"))
                renamed += 1
        if renamed:
            print(f"renamed {renamed} files to their trajectory's name", flush=True)
            written = {n[: -len(".npz")] for n in os.listdir(args.out_dir) if n.endswith(".npz")}
        # a game is done when every one of its trajectories (its points of view) has its rows
        done = {g for g, ss in stems.items() if all(s in written for s in ss)}
        files = [f for f in files if gid(f) in stems and gid(f) not in done]
    else:
        done = {n.split("_")[0] for n in written}
        files = [f for f in files if gid(f) not in done]
    print(f"{len(files)} replays to read", flush=True)
    ok = 0
    retry = []
    if files:
        # one replay here first: it fills the parser's caches (Metamon's usage statistics, downloaded into METAMON_CACHE_DIR on
        # first use) before the workers start, so that they do not all fetch them at once into the same folder
        path, r = _work((files[0], args.out_dir))
        if isinstance(r, int):
            ok += r
        else:
            retry.append(path)
        files = files[1:]
    with Pool(args.workers, initializer=_init_worker, initargs=(args.only,)) as pool:
        for path, r in pool.imap_unordered(_work, [(f, args.out_dir) for f in files], chunksize=8):
            if isinstance(r, int):
                ok += r
            else:
                retry.append(path)
    # (a fresh METAMON_CACHE_DIR makes every worker fetch the usage statistics at once, and their first games can fail:
    # the failures get one more try here, one at a time)
    failed = 0
    reasons: dict[str, int] = {}
    for path in retry:
        _, r = _work((path, args.out_dir))
        if isinstance(r, int):
            ok += r
        else:
            failed += 1
            key = r.split(":")[0][:80]
            reasons[key] = reasons.get(key, 0) + 1
            if failed <= 10:
                print(f"  {os.path.basename(path)}: {r[:300]}", flush=True)
    print(f"wrote {ok} points of view; {failed} replays failed ({len(retry)} retried)", flush=True)
    for k, n in sorted(reasons.items(), key=lambda kv: -kv[1])[:8]:
        print(f"  {n} failed: {k}", flush=True)


if __name__ == "__main__":
    main()
