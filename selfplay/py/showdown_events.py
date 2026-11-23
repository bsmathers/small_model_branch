"""Pokémon Showdown protocol text -> the self-play model's battle-log rows (the rows selfplay/zig/src/events.zig makes from the
pkmn engine's binary log), so that games known only as Showdown logs (replays) give the model the same input as engine games.

A row: [kind, actor side, actor species, target side, target species, move, aux move, status, reason, hp, num, flags]
(events.zig's documentation), from one player's view: side 1 is the viewer's, 2 the opponent's. Kinds and reasons are the
engine's protocol enums (protocol_enums.zig); species, moves and types its identifiers (engine_ids.json, from
`pkrl-bench ids`). The input is what a spectator sees (a replay: HP as percentages, |split| secrets removed).

    log = ShowdownLog()                     # one per game
    rows = log.update(lines, viewer="p1")   # the rows of one update's lines (call it for every update, in order)

selfplay/py/test_showdown_events.py checks it against the engine on games replayed in Showdown.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

_IDS = json.loads((Path(__file__).resolve().parent / "engine_ids.json").read_text())


def to_id(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


SPECIES = {to_id(k): v for k, v in _IDS["species"].items() if v}
MOVES = {to_id(k): v for k, v in _IDS["moves"].items() if v}
TYPES = {to_id(k): v for k, v in _IDS["types"].items()}

# protocol_enums.zig ArgType
KIND = {name: i for i, name in enumerate(
    "None LastStill LastMiss Move Switch Cant Faint Turn Win Tie Damage Heal Status CureStatus Boost ClearAllBoost Fail Miss "
    "HitCount Prepare MustRecharge Activate FieldActivate Start End OHKO Crit SuperEffective Resisted Immune Transform".split())}
STATUS = {"": 0, "slp": 1, "psn": 2, "brn": 3, "frz": 4, "par": 5, "tox": 6}
CANT = {"slp": 0, "frz": 1, "par": 2, "partiallytrapped": 3, "flinch": 4, "disable": 5, "recharge": 6, "nopp": 7}
DAMAGE = {"": 0, "psn": 1, "tox": 1, "brn": 2, "confusion": 3, "leechseed": 4, "recoil": 5}  # (newer logs: "[from] tox")
HEAL = {"": 0, "silent": 1, "drain": 2}
BOOST = {"atk": 1, "def": 2, "spe": 3, "spa": 4, "spd": 5, "accuracy": 6, "evasion": 7}  # (0: Attack from Rage)
FAIL = {"": 0, "slp": 1, "psn": 2, "brn": 3, "frz": 4, "par": 5, "tox": 6, "substitute": 7}  # (8: Substitute, [weak])
ACTIVATE = {"bide": 0, "confusion": 1, "haze": 2, "mist": 3, "struggle": 4, "substitute": 5, "splash": 6}
START = {"bide": 0, "confusion": 1, "focusenergy": 3, "leechseed": 4, "lightscreen": 5, "mist": 6, "reflect": 7, "substitute": 8,
         "typechange": 9, "disable": 10, "mimic": 11}
END = {"disable": 0, "confusion": 1, "bide": 2, "substitute": 3}
END_SILENT = {"disable": 15, "confusion": 16, "mist": 17, "focusenergy": 18, "leechseed": 19, "toxiccounter": 20, "lightscreen": 21,
              "reflect": 22, "bide": 23}

_IDENT = re.compile(r"^(p[12])[a-z]?: (.*)$")


def _effect(text: str) -> str:
    """'move: Leech Seed' / '[from] move: Rest' / 'Leech Seed' -> 'leechseed'."""
    text = text.split("]", 1)[-1] if text.startswith("[") else text
    text = text.split(":", 1)[-1] if ":" in text else text
    return to_id(text)


def _pct(hp_text: str) -> tuple[int, int]:
    """'73/100 par' -> (73, status category); '0 fnt' -> (0, 0)."""
    parts = hp_text.split()
    if not parts:
        return 0, 0
    if parts[0] == "0":
        return 0, 0
    cur, _, mx = parts[0].partition("/")
    if mx == "100":
        pct = int(cur)
    else:  # (exact HP, as server-side logs have it: Showdown's public percentage, rounded up, 99 below full)
        hp, top = int(cur), max(int(mx), 1)
        pct = max(0, min(100, -(-hp * 100 // top)))
        if pct >= 100 and hp < top:
            pct = 99
    st = STATUS.get(parts[1], 0) if len(parts) > 1 and parts[1] != "fnt" else 0
    return pct, st


class ShowdownLog:
    def __init__(self):
        self.nick = {"p1": {}, "p2": {}}  # nickname -> species id, from |switch| lines
        self.names = {}  # player name -> "p1" / "p2"
        self.status = {}  # (side, species) -> status category: a fainted Pokemon's rows keep it (the engine's status byte does)

    def _ident(self, text: str):
        m = _IDENT.match(text.strip())
        if not m:
            return None, 0
        side, nick = m.group(1), m.group(2)
        return side, self.nick[side].get(nick, 0)

    def update(self, lines: list[str], viewer: str) -> list[list[int]]:
        """The rows of one update (Showdown's lines between two decisions) from `viewer`'s side ("p1" or "p2")."""
        rows: list[list[int]] = []
        side_code = lambda s: 0 if s is None else (1 if s == viewer else 2)

        def row(kind, actor=None, target=None, move=0, aux=0, status=0, reason=-1, hp=0, num=0):
            r = [KIND[kind], 0, 0, 0, 0, move, aux, status, reason + 1, hp, num, 0]
            if actor is not None:
                r[1], r[2] = side_code(actor[0]), actor[1] if actor[0] else 0
            if target is not None and target[0]:
                r[3], r[4] = side_code(target[0]), target[1]
            rows.append(r)
            return r

        for line in lines:
            if not line.startswith("|"):
                continue
            f = line.split("|")[1:]
            cmd, args = f[0], f[1:]
            kw = [a for a in args if a.startswith("[")]
            pos = [a for a in args if not a.startswith("[")]
            if cmd == "player" and len(args) >= 2 and args[1]:
                self.names[args[1]] = args[0]
            elif cmd in ("switch", "drag"):
                m = _IDENT.match(args[0])
                side, nick = m.group(1), m.group(2)
                details = args[1].split(", ")
                species = SPECIES.get(to_id(details[0]), 0)
                self.nick[side][nick] = species
                level = next((int(d[1:]) for d in details[1:] if re.fullmatch(r"L\d+", d)), 100)
                hp, st = _pct(args[2])
                self.status[(side, species)] = st
                row("Switch", actor=(side, species), status=st, reason=-1, hp=hp, num=level)
            elif cmd == "move":
                actor = self._ident(args[0])
                target = self._ident(pos[2]) if len(pos) > 2 and pos[2] else (None, 0)
                frm = next((k for k in kw if k.startswith("[from]")), None)
                move = MOVES.get(to_id(pos[1]), 0)
                aux = MOVES.get(_effect(frm), 0) if frm else 0
                if aux == move:
                    aux = 0  # (a trapping move's continuation, "[from]Clamp": the engine names no source)
                row("Move", actor=actor, target=target, move=move, aux=aux, reason=1 if aux else 0)
                if "[still]" in kw:
                    row("LastStill")
                if "[miss]" in kw:
                    row("LastMiss")
            elif cmd == "cant":
                reason = CANT.get(to_id(args[1]), -1)
                move = MOVES.get(to_id(args[2]), 0) if reason == CANT["disable"] and len(args) > 2 else 0
                row("Cant", actor=self._ident(args[0]), move=move, reason=reason)
            elif cmd == "faint":
                row("Faint", actor=self._ident(args[0]))
            elif cmd == "turn":
                row("Turn", num=min(int(args[0]), 255))
            elif cmd == "win":
                row("Win", num=1 if self.names.get(args[0]) == viewer else 2)
            elif cmd == "tie":
                row("Tie")
            elif cmd in ("-damage", "-heal"):
                hp, st = _pct(pos[1])
                who = self._ident(args[0])
                if hp == 0:
                    st = self.status.get(who, 0)  # ("0 fnt": the engine's row keeps the status it had)
                else:
                    self.status[who] = st
                frm = next((k for k in kw if k.startswith("[from]")), "")
                of = next((k for k in kw if k.startswith("[of]")), None)
                target = self._ident(of[4:].strip()) if of else None
                if cmd == "-damage":
                    reason = DAMAGE.get(_effect(frm), 0) if frm else 0
                    row("Damage", actor=self._ident(args[0]), target=target if reason == DAMAGE["recoil"] else None, status=st, reason=reason, hp=hp)
                else:
                    reason = HEAL["drain"] if frm and _effect(frm) == "drain" else HEAL["silent"] if "[silent]" in kw else 0
                    row("Heal", actor=self._ident(args[0]), target=target if reason == HEAL["drain"] else None, status=st, reason=reason, hp=hp)
            elif cmd == "-status":
                self.status[self._ident(args[0])] = STATUS.get(pos[1], 0)
                frm = next((k for k in kw if k.startswith("[from]")), None)
                aux = MOVES.get(_effect(frm), 0) if frm else 0
                reason = 2 if aux else (1 if "[silent]" in kw else 0)
                r = row("Status", actor=self._ident(args[0]), status=STATUS.get(pos[1], 0), aux=aux, reason=reason)
                if reason == 1 and pos[1] == "psn":
                    # (bad poison turning into poison on a switch-in: the engine logs it right after that switch; Showdown after
                    # the other side's switch of the same update)
                    j = len(rows) - 2
                    while j >= 0 and rows[j][0] == KIND["Switch"] and rows[j][1:3] != r[1:3]:
                        j -= 1
                    if j >= 0 and j < len(rows) - 2 and rows[j][0] == KIND["Switch"] and rows[j][1:3] == r[1:3]:
                        rows.insert(j + 1, rows.pop())
            elif cmd == "-curestatus":
                self.status[self._ident(args[0])] = 0
                row("CureStatus", actor=self._ident(args[0]), status=STATUS.get(pos[1], 0), reason=1 if "[silent]" in kw else 0)
            elif cmd in ("-boost", "-unboost"):
                amount = int(pos[2]) * (1 if cmd == "-boost" else -1)
                frm = next((k for k in kw if k.startswith("[from]")), None)
                reason = 0 if frm and _effect(frm) == "rage" else BOOST.get(pos[1], -1)
                row("Boost", actor=self._ident(args[0]), reason=reason, num=amount + 128)
            elif cmd == "-clearallboost":
                row("ClearAllBoost")
            elif cmd == "-fail":
                what = _effect(pos[1]) if len(pos) > 1 else ""
                reason = 8 if what == "substitute" and "[weak]" in kw else FAIL.get(what, 0)
                row("Fail", actor=self._ident(args[0]), reason=reason)
            elif cmd == "-miss":
                row("Miss", actor=self._ident(args[0]))
            elif cmd == "-hitcount":
                row("HitCount", actor=self._ident(args[0]), num=int(pos[1]))
            elif cmd == "-prepare":
                row("Prepare", actor=self._ident(args[0]), move=MOVES.get(to_id(pos[1]), 0))
            elif cmd == "-mustrecharge":
                row("MustRecharge", actor=self._ident(args[0]))
            elif cmd == "-activate":
                actor = self._ident(args[0]) if args[0] else (None, 0)
                what = next((_effect(a) for a in pos[1:] if a), "")
                if what in ACTIVATE:  # (newer Showdown versions add effects the Gen 1 engine has no event for: no row)
                    row("Activate", actor=actor, reason=ACTIVATE[what])
            elif cmd == "-fieldactivate":
                row("FieldActivate")
            elif cmd == "-start":
                what = _effect(pos[1])
                if what == "confusion" and "[silent]" in kw:
                    row("Start", actor=self._ident(args[0]), reason=2)
                elif what == "typechange":
                    types = [TYPES.get(to_id(t), 0) for t in pos[2].split("/")] if len(pos) > 2 else [0]
                    of = next((k for k in kw if k.startswith("[of]")), None)
                    row("Start", actor=self._ident(args[0]), target=self._ident(of[4:].strip()) if of else None, reason=9,
                        num=types[0] | (types[-1] << 4))
                elif what in START:
                    move = MOVES.get(to_id(pos[2]), 0) if what in ("disable", "mimic") and len(pos) > 2 else 0
                    row("Start", actor=self._ident(args[0]), move=move, reason=START[what])
            elif cmd == "-end":
                what = _effect(pos[1])
                reason = END_SILENT.get(what) if "[silent]" in kw else END.get(what)
                if reason is not None:  # (e.g. newer logs' "-end|...|Wrap|[partiallytrapped]": no engine event, no row)
                    row("End", actor=self._ident(args[0]), reason=reason)
            elif cmd == "-ohko":
                row("OHKO")
            elif cmd == "-crit":
                row("Crit", actor=self._ident(args[0]))
            elif cmd == "-supereffective":
                row("SuperEffective", actor=self._ident(args[0]))
            elif cmd == "-resisted":
                row("Resisted", actor=self._ident(args[0]))
            elif cmd == "-immune":
                row("Immune", actor=self._ident(args[0]), reason=1 if "[ohko]" in kw else 0)
            elif cmd == "-transform":
                row("Transform", actor=self._ident(args[0]), target=self._ident(args[1]))
            # (everything else is not a battle event: |t:|, |upkeep|, |start|, rules, chat, timers, |-hint|, |-message| ...)
        return rows
