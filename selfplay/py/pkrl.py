"""Python side of the self-play environment library (selfplay/zig, libpkrl): many Gen 1 OU games, stepped in Zig, writing
every pending decision into these preallocated tensors in place (pinned host memory when CUDA is available, so the copy to
the GPU is a single asynchronous transfer). One ctypes call per step; no copies, no serialization.

    env = Env(n_games=4096, threads=16, seed=0, tables="…/recurrent_native_stage1",
              teams=("…/duel/teamset", "…/selfplay/data/teams/hl_05_26/gen1ou"), share_a=0.5)
    obs = env.reset()                    # dict of tensors, rows 2g + p (game g, player p)
    obs = env.step(actions)              # actions: uint8 tensor [rows], a policy slot per valid row

Rows (see selfplay/zig/src/env.zig): valid, forced, first [R]; ids [R, IDS] int16; floats [R, FLOATS] float32; events
[R, MAX_EVENTS, FIELDS] uint8 with n_events [R]; legal [R, 9]. Per game: ended, outcome (P1's side: 1, -1, 0), turn.
The tensors are reused by the next call: copy (e.g. to the GPU) what must be kept.
"""
from __future__ import annotations

import ctypes
import os
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
DEFAULT_LIB = HERE.parent / "zig" / "zig-out" / "lib" / ("libpkrl.dylib" if os.uname().sysname == "Darwin" else "libpkrl.so")


class _Layout(ctypes.Structure):
    _fields_ = [(n, ctypes.c_uint32) for n in ("ids", "floats", "max_events", "fields", "slots", "priv_ids", "priv_floats")]


class _Buffers(ctypes.Structure):
    _fields_ = [(n, ctypes.c_void_p) for n in ("valid", "forced", "first", "ids", "floats", "events", "n_events", "legal",
                                                 "ended", "outcome", "turn", "priv_ids", "priv_floats")]


STAT_FIELDS = ("decisions", "games", "p1_wins", "ties", "cut_off", "invalid_actions", "dropped_events", "decode_errors",
               "engine_errors")


class _Stats(ctypes.Structure):
    _fields_ = [(n, ctypes.c_uint64) for n in STAT_FIELDS]


def _load(path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(path))
    lib.pkrl_layout.argtypes = [ctypes.POINTER(_Layout)]
    lib.pkrl_create.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_char_p, ctypes.c_char_p,
                                ctypes.c_char_p, ctypes.c_float, ctypes.c_uint32]
    lib.pkrl_create.restype = ctypes.c_void_p
    lib.pkrl_create_multi.argtypes = [ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_char_p,
                                      ctypes.c_uint32, ctypes.POINTER(ctypes.c_char_p), ctypes.POINTER(ctypes.c_float),
                                      ctypes.c_uint32]
    lib.pkrl_create_multi.restype = ctypes.c_void_p
    lib.pkrl_reset.argtypes = [ctypes.c_void_p, ctypes.POINTER(_Buffers)]
    lib.pkrl_reset.restype = ctypes.c_int32
    lib.pkrl_step.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(_Buffers)]
    lib.pkrl_step.restype = ctypes.c_int32
    lib.pkrl_step_resign.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(_Buffers)]
    lib.pkrl_step_resign.restype = ctypes.c_int32
    lib.pkrl_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(_Stats)]
    lib.pkrl_destroy.argtypes = [ctypes.c_void_p]
    lib.pkrl_error.restype = ctypes.c_char_p
    lib.pkrl_pool_sizes.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32 * 2)]
    lib.pkrl_pool_sizes_multi.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32 * 4)]
    lib.pkrl_set_paired.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    lib.pkrl_set_skip_events.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    lib.pkrl_set_team_det.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    lib.pkrl_set_scenario_frac.argtypes = [ctypes.c_void_p, ctypes.c_float]
    lib.pkrl_set_scenario_frac.restype = ctypes.c_int32
    if hasattr(lib, "pkrl_set_random_lead_frac"):
        lib.pkrl_set_random_lead_frac.argtypes = [ctypes.c_void_p, ctypes.c_float]
        lib.pkrl_set_random_lead_frac.restype = None
    if hasattr(lib, "pkrl_set_turn_offset_frac"):
        lib.pkrl_set_turn_offset_frac.argtypes = [ctypes.c_void_p, ctypes.c_float]
        lib.pkrl_set_turn_offset_frac.restype = None
    if hasattr(lib, "pkrl_set_skip_tree_damage"):
        lib.pkrl_set_skip_tree_damage.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        lib.pkrl_set_skip_tree_damage.restype = None
    if hasattr(lib, "pkrl_set_tree_compact_f16"):
        lib.pkrl_set_tree_compact_f16.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        lib.pkrl_set_tree_compact_f16.restype = None
    lib.pkrl_rescore_1v1.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p]
    lib.pkrl_rescore_1v1.restype = ctypes.c_uint32
    lib.pkrl_solve_1v1_nodes.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.pkrl_solve_1v1_nodes.restype = ctypes.c_uint32
    lib.pkrl_branch.argtypes = [ctypes.c_void_p, ctypes.c_uint32] + [ctypes.c_void_p] * 5 + [ctypes.POINTER(_Buffers)]
    lib.pkrl_branch.restype = ctypes.c_int32
    lib.pkrl_branch_det.argtypes = [ctypes.c_void_p, ctypes.c_uint32] + [ctypes.c_void_p] * 8 + [ctypes.POINTER(_Buffers)]
    lib.pkrl_branch_det.restype = ctypes.c_int32
    lib.pkrl_damage.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p]
    lib.pkrl_tree_node_bytes.restype = ctypes.c_uint64
    lib.pkrl_tree_reserve.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    lib.pkrl_tree_reserve.restype = ctypes.c_int32
    lib.pkrl_tree_root.argtypes = [ctypes.c_void_p, ctypes.c_uint32] + [ctypes.c_void_p] * 4 + [ctypes.POINTER(_Buffers)]
    lib.pkrl_tree_root.restype = ctypes.c_int32
    if hasattr(lib, "pkrl_tree_root_belief"):
        lib.pkrl_tree_root_belief.argtypes = [ctypes.c_void_p, ctypes.c_uint32] + [ctypes.c_void_p] * 9 + [ctypes.POINTER(_Buffers)]
        lib.pkrl_tree_root_belief.restype = ctypes.c_int32
    lib.pkrl_tree_step.argtypes = [ctypes.c_void_p, ctypes.c_uint32] + [ctypes.c_void_p] * 5 + [ctypes.POINTER(_Buffers)]
    lib.pkrl_tree_step.restype = ctypes.c_int32
    if hasattr(lib, "pkrl_snap_reserve"):
        lib.pkrl_snap_reserve.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        lib.pkrl_snap_reserve.restype = ctypes.c_int32
        lib.pkrl_snap_save.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p]
        lib.pkrl_snap_save.restype = ctypes.c_int32
        lib.pkrl_snap_restore.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(_Buffers)]
        lib.pkrl_snap_restore.restype = ctypes.c_int32
    if hasattr(lib, "pkrl_total_teams"):
        lib.pkrl_total_teams.argtypes = [ctypes.c_void_p]
        lib.pkrl_total_teams.restype = ctypes.c_uint32
        lib.pkrl_set_team_weights.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32]
        lib.pkrl_set_team_weights.restype = ctypes.c_int32
        lib.pkrl_read_ended_teams.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        lib.pkrl_read_ended_teams.restype = None
    if hasattr(lib, "pkrl_read_step_luck"):
        lib.pkrl_luck_dim.argtypes = []
        lib.pkrl_luck_dim.restype = ctypes.c_uint32
        lib.pkrl_read_step_luck.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        lib.pkrl_read_step_luck.restype = None
    if hasattr(lib, "pkrl_read_rby5_raw"):
        lib.pkrl_read_rby5_raw.argtypes = [ctypes.c_void_p] + [ctypes.c_void_p] * 5
        lib.pkrl_read_rby5_raw.restype = None
    return lib


class Env:
    def __init__(self, n_games: int, threads: int, seed: int, tables: str, teams: tuple[str, ...], share_a: float = 0.5,
                 max_turns: int = 1000, lib: str | None = None, pin: bool | None = None,
                 shares: tuple[float, ...] | None = None, scenario_frac: float = 0.0):
        self.lib = _load(Path(lib) if lib else DEFAULT_LIB)
        layout = _Layout()
        self.lib.pkrl_layout(ctypes.byref(layout))
        self.IDS, self.FLOATS, self.MAX_EVENTS, self.FIELDS, self.SLOTS = (layout.ids, layout.floats, layout.max_events,
                                                                            layout.fields, layout.slots)
        self.PRIV_IDS, self.PRIV_FLOATS = layout.priv_ids, layout.priv_floats
        active_teams = [str(t) for t in teams if t]
        if not active_teams:
            raise ValueError("at least one team directory is required")
        if len(active_teams) > 2 or shares is not None:
            if shares is None:
                w_list = [1.0 / len(active_teams)] * len(active_teams)
            else:
                w_list = [float(w) for w in shares[:len(active_teams)]]
                if len(w_list) < len(active_teams):
                    w_list += [1.0 / len(active_teams)] * (len(active_teams) - len(w_list))
            dirs_arr = (ctypes.c_char_p * len(active_teams))(*(t.encode() for t in active_teams))
            w_arr = (ctypes.c_float * len(active_teams))(*w_list)
            self.handle = self.lib.pkrl_create_multi(
                n_games, threads, seed, str(tables).encode(), len(active_teams), dirs_arr, w_arr, max_turns,
            )
        else:
            teams_a = active_teams[0].encode()
            teams_b = active_teams[1].encode() if len(active_teams) > 1 else b""
            self.handle = self.lib.pkrl_create(n_games, threads, seed, str(tables).encode(), teams_a, teams_b, share_a, max_turns)
        if not self.handle:
            raise RuntimeError(self.lib.pkrl_error().decode())
        self.n_games, self.rows = n_games, 2 * n_games
        self.pin = torch.cuda.is_available() if pin is None else pin
        self.obs = self._make_obs(self.rows, n_games)
        self._bufs = _Buffers(*(ctypes.c_void_p(self.obs[n].data_ptr()) for n, _ in _Buffers._fields_))
        self._actions = torch.zeros((self.rows,), dtype=torch.uint8, pin_memory=self.pin)
        self._resign = torch.zeros((self.n_games,), dtype=torch.int8)
        self._rescore_rows = torch.zeros((128,), dtype=torch.int32)
        self._rescore_vals = torch.zeros((128,), dtype=torch.float32)
        self._ended_teams = torch.full((self.n_games, 2), -1, dtype=torch.int32)
        self._ended_probs = torch.zeros((self.n_games, 2), dtype=torch.float32)
        self.LUCK_DIM = int(self.lib.pkrl_luck_dim()) if hasattr(self.lib, "pkrl_luck_dim") else 19
        self._step_luck = torch.zeros((self.n_games, self.LUCK_DIM), dtype=torch.float32)
        self._branch = None  # (scratch buffers for branch(), grown on demand)
        if scenario_frac > 0.0:
            self.set_scenario_frac(scenario_frac)

    def _make_obs(self, R: int, G: int) -> dict:
        def t(shape, dtype):
            return torch.zeros(shape, dtype=dtype, pin_memory=self.pin)

        return {
            "valid": t((R,), torch.uint8), "forced": t((R,), torch.uint8), "first": t((R,), torch.uint8),
            "ids": t((R, self.IDS), torch.int16), "floats": t((R, self.FLOATS), torch.float32),
            "events": t((R, self.MAX_EVENTS, self.FIELDS), torch.uint8), "n_events": t((R,), torch.uint8),
            "legal": t((R, self.SLOTS), torch.uint8),
            "ended": t((G,), torch.uint8), "outcome": t((G,), torch.int8), "turn": t((G,), torch.int16),
            "priv_ids": t((R, self.PRIV_IDS), torch.int16), "priv_floats": t((R, self.PRIV_FLOATS), torch.float32),
        }

    def reset(self) -> dict:
        if self.lib.pkrl_reset(self.handle, ctypes.byref(self._bufs)) != 0:
            raise RuntimeError(self.lib.pkrl_error().decode())
        return self.obs

    def step(self, actions: torch.Tensor, resign: torch.Tensor | None = None) -> dict:
        """actions: [rows] uint8 (a policy slot per valid, unforced row), on any device.
        Optional resign: [n_games] int8 (+1 = P1 wins, -1 = P2 wins, 0 = continue)."""
        act_ref = None
        if actions.device.type != "cpu" or actions.dtype != torch.uint8:
            self._actions.copy_(actions.to(torch.uint8), non_blocking=False)
            ptr = self._actions.data_ptr()
        else:
            act_ref = actions.contiguous()
            ptr = act_ref.data_ptr()
        res_ref = None
        if resign is not None:
            if resign.device.type != "cpu" or resign.dtype != torch.int8:
                self._resign.copy_(resign.to(torch.int8), non_blocking=False)
                rptr = self._resign.data_ptr()
            else:
                res_ref = resign.contiguous()
                rptr = res_ref.data_ptr()
            code = self.lib.pkrl_step_resign(self.handle, ctypes.c_void_p(ptr), ctypes.c_void_p(rptr), ctypes.byref(self._bufs))
        else:
            code = self.lib.pkrl_step(self.handle, ctypes.c_void_p(ptr), ctypes.byref(self._bufs))
        if code != 0:
            raise RuntimeError(self.lib.pkrl_error().decode())
        return self.obs

    def set_scenario_frac(self, frac: float) -> None:
        """Enable v6.5 mid/endgame scenario reservoir (0.0 disables)."""
        if self.lib.pkrl_set_scenario_frac(self.handle, float(frac)) != 0:
            raise RuntimeError(self.lib.pkrl_error().decode())

    def snap_reserve(self, cap: int) -> None:
        """Reserve `cap` snapshot archive slots for Python-managed PLR middlegame curriculum."""
        if not hasattr(self.lib, "pkrl_snap_reserve"):
            raise RuntimeError("libpkrl was built without pkrl_snap_reserve; rebuild libpkrl")
        if self.lib.pkrl_snap_reserve(self.handle, int(cap)) != 0:
            raise RuntimeError(self.lib.pkrl_error().decode())

    def snap_save(self, snap_ids: torch.Tensor, game_ids: torch.Tensor) -> None:
        """Save live games `game_ids` into archive slots `snap_ids` (int32/uint32 CPU tensors)."""
        n = int(snap_ids.numel())
        if n == 0:
            return
        s = snap_ids.detach().to("cpu", torch.int32).contiguous()
        g = game_ids.detach().to("cpu", torch.int32).contiguous()
        if self.lib.pkrl_snap_save(self.handle, n, ctypes.c_void_p(s.data_ptr()), ctypes.c_void_p(g.data_ptr())) != 0:
            raise RuntimeError(self.lib.pkrl_error().decode())

    def snap_restore(self, game_ids: torch.Tensor, snap_ids: torch.Tensor, seeds: torch.Tensor) -> dict:
        """Restore archive slots `snap_ids` into live games `game_ids` with fresh PRNG seeds, refreshing obs in place."""
        n = int(game_ids.numel())
        if n == 0:
            return self.obs
        g = game_ids.detach().to("cpu", torch.int32).contiguous()
        s = snap_ids.detach().to("cpu", torch.int32).contiguous()
        sd = seeds.detach().to("cpu", torch.int64).contiguous()
        if self.lib.pkrl_snap_restore(
            self.handle, n,
            ctypes.c_void_p(g.data_ptr()), ctypes.c_void_p(s.data_ptr()), ctypes.c_void_p(sd.data_ptr()),
            ctypes.byref(self._bufs),
        ) != 0:
            raise RuntimeError(self.lib.pkrl_error().decode())
        return self.obs

    def set_skip_tree_damage(self, on: bool) -> None:
        """Skip 6x6 damageMatrix + writePrivate on search-tree nodes only (live games keep full obs)."""
        if hasattr(self.lib, "pkrl_set_skip_tree_damage"):
            self.lib.pkrl_set_skip_tree_damage(self.handle, 1 if on else 0)

    def set_tree_compact_f16(self, on: bool) -> bool:
        """Pack search-tree floats into compact 268 x f16 (4.42x less PCIe & RAM) for OakNano/OakPerceiver."""
        if not hasattr(self.lib, "pkrl_set_tree_compact_f16"):
            return False
        on_b = bool(on)
        if getattr(self, "_tree_compact_f16", False) != on_b:
            self._tree = None  # reallocate tree scratch buffers with compact f16 layout
        self._tree_compact_f16 = on_b
        self.lib.pkrl_set_tree_compact_f16(self.handle, 1 if on_b else 0)
        return True

    def set_random_lead_frac(self, frac: float) -> None:
        """v12: Randomly permute lead slot 0 with a bench slot on `frac` of non-paired games."""
        if hasattr(self.lib, "pkrl_set_random_lead_frac"):
            self.lib.pkrl_set_random_lead_frac(self.handle, float(frac))

    def set_turn_offset_frac(self, frac: float) -> None:
        """v12: Randomly add visual turn offset 500..850 to turn/100 obs float on `frac` of non-paired games."""
        if hasattr(self.lib, "pkrl_set_turn_offset_frac"):
            self.lib.pkrl_set_turn_offset_frac(self.handle, float(frac))

    def rescore_1v1(self, max_positions: int = 32, node_budget: int = 8000) -> tuple[torch.Tensor, torch.Tensor]:
        """Solve up to `max_positions` active 1v1 games via simultaneous-move expectimax/Nash in Zig.
        Returns (row_indices [M] int64 CPU, expected_scores [M] float32 CPU in [0, 1])."""
        max_pos = min(int(max_positions), 64)
        n = int(self.lib.pkrl_rescore_1v1(
            self.handle, max_pos, int(node_budget),
            ctypes.c_void_p(self._rescore_rows.data_ptr()),
            ctypes.c_void_p(self._rescore_vals.data_ptr()),
        ))
        return self._rescore_rows[:n].long().clone(), self._rescore_vals[:n].clone()

    def branch(self, games: torch.Tensor, players: torch.Tensor, own: torch.Tensor, opp: torch.Tensor, seeds: torch.Tensor,
               det_seeds: torch.Tensor | None = None, det_for: torch.Tensor | None = None, observe: torch.Tensor | None = None) -> dict:
        """Counterfactual steps (env.zig pkrl_branch): job i steps a copy of game games[i] with player players[i] choosing slot
        own[i] and its opponent slot opp[i] (ignored for a player without a decision, or forced), under dice seed seeds[i]
        (0: the game's own dice). Returns the scratch buffers for the first n rows (CPU; valid only until the next call):
        each job's row is the player's next observation (valid 0 when the player has no decision then), or ended / outcome
        (P1's side) when the step ends the game. Call between steps, never during one.
        With det_seeds (env.zig pkrl_branch_det): job i's copy is first determinized from player det_for[i]'s view (what it
        cannot know about its opponent replaced by a consistent sample from the pools; seed 0: not); observe[i] = 1: no step,
        the row gets det_for[i]'s opponent's board observation in that copy (not its log events)."""
        n = int(games.numel())
        if n == 0:
            return {k: v[:0] for k, v in self._make_obs(0, 0).items()}
        if self._branch is None or self._branch["n"] < n:
            cap = max(n, 2 * (self._branch["n"] if self._branch else 1024))
            obs = self._make_obs(cap, cap)
            self._branch = {"n": cap, "obs": obs, "bufs": _Buffers(*(ctypes.c_void_p(obs[k].data_ptr()) for k, _ in _Buffers._fields_)),
                            "g": torch.zeros(cap, dtype=torch.int32), "p": torch.zeros(cap, dtype=torch.uint8),
                            "own": torch.zeros(cap, dtype=torch.uint8), "opp": torch.zeros(cap, dtype=torch.uint8),
                            "seed": torch.zeros(cap, dtype=torch.int64), "det": torch.zeros(cap, dtype=torch.int64),
                            "df": torch.zeros(cap, dtype=torch.uint8), "ob": torch.zeros(cap, dtype=torch.uint8)}
        br = self._branch
        for key, src, dt in (("g", games, torch.int32), ("p", players, torch.uint8), ("own", own, torch.uint8),
                             ("opp", opp, torch.uint8), ("seed", seeds, torch.int64)):
            br[key][:n].copy_(src.to("cpu", dt))
        ptr = [ctypes.c_void_p(br[k].data_ptr()) for k in ("g", "p", "own", "opp", "seed")]
        if det_seeds is None:
            code = self.lib.pkrl_branch(self.handle, n, *ptr, ctypes.byref(br["bufs"]))
        else:
            br["det"][:n].copy_(det_seeds.to("cpu", torch.int64))
            br["df"][:n].copy_((det_for if det_for is not None else players).to("cpu", torch.uint8))
            br["ob"][:n].copy_(observe.to("cpu", torch.uint8) if observe is not None else torch.zeros(n, dtype=torch.uint8))
            ptr += [ctypes.c_void_p(br[k].data_ptr()) for k in ("det", "df", "ob")]
            code = self.lib.pkrl_branch_det(self.handle, n, *ptr, ctypes.byref(br["bufs"]))
        if code != 0:
            raise RuntimeError(self.lib.pkrl_error().decode())
        return {k: v[:n] for k, v in br["obs"].items()}

    # ---- search trees (env.zig pkrl_tree_*): stored game states, node ids chosen by the caller

    def tree_reserve(self, capacity: int) -> int:
        """Room for `capacity` stored nodes (ids 0 .. capacity - 1); any earlier store is freed. Returns the bytes used."""
        if self.lib.pkrl_tree_reserve(self.handle, capacity) != 0:
            raise RuntimeError(self.lib.pkrl_error().decode())
        return capacity * int(self.lib.pkrl_tree_node_bytes())

    def _make_tree_obs(self, R: int, G: int, compact_f16: bool) -> dict:
        if not compact_f16:
            return self._make_obs(R, G)

        def t(shape, dtype):
            return torch.zeros(shape, dtype=dtype, pin_memory=self.pin)

        # Compact 268 x f16 tree buffer (536 B/row vs 2368 B/row) + tiny dummy events/priv (never touched in compact tree!)
        return {
            "valid": t((R,), torch.uint8), "forced": t((R,), torch.uint8), "first": t((R,), torch.uint8),
            "ids": t((R, self.IDS), torch.int16), "floats": t((R, 268), torch.float16),
            "events": torch.zeros((1, 1, 1), dtype=torch.uint8), "n_events": t((R,), torch.uint8),
            "legal": t((R, self.SLOTS), torch.uint8),
            "ended": t((G,), torch.uint8), "outcome": t((G,), torch.int8), "turn": t((G,), torch.int16),
            "priv_ids": torch.zeros((1, 1), dtype=torch.int16), "priv_floats": torch.zeros((1, 1), dtype=torch.float32),
        }

    def _tree_bufs(self, n: int) -> dict:
        compact = bool(getattr(self, "_tree_compact_f16", False))
        if getattr(self, "_tree", None) is None or self._tree["n"] < n or self._tree.get("compact", False) != compact:
            prev = self._tree["n"] if (getattr(self, "_tree", None) and self._tree.get("compact", False) == compact) else 0
            cap = max(n, min(2 * prev, prev + 32768)) if prev > 0 else max(n, 512)
            obs = self._make_tree_obs(2 * cap, cap, compact)
            self._tree = {"n": cap, "compact": compact, "obs": obs,
                          "bufs": _Buffers(*(ctypes.c_void_p(obs[k].data_ptr()) for k, _ in _Buffers._fields_))}
        return self._tree

    @staticmethod
    def _arr(x, dtype) -> torch.Tensor:
        return x.to("cpu", dtype).contiguous()

    def tree_root(self, ids: torch.Tensor, games: torch.Tensor, det_seeds: torch.Tensor, det_for: torch.Tensor) -> dict:
        """Node ids[i] = a copy of game games[i], determinized from player det_for[i]'s view with det_seeds[i] (0: the true
        state). Returns the scratch buffers (valid until the next tree call): rows 2i (P1) and 2i + 1 (P2), each player's
        board observation there (no log events)."""
        n = int(ids.numel())
        tb = self._tree_bufs(n)
        a = [self._arr(ids, torch.int32), self._arr(games, torch.int32), self._arr(det_seeds, torch.int64), self._arr(det_for, torch.uint8)]
        code = self.lib.pkrl_tree_root(self.handle, n, *[ctypes.c_void_p(x.data_ptr()) for x in a], ctypes.byref(tb["bufs"]))
        if code != 0:
            raise RuntimeError(self.lib.pkrl_error().decode())
        return {k: (v[: 2 * n] if v.shape[0] == 2 * tb["n"] else v[:n]) for k, v in tb["obs"].items()}

    def tree_root_belief(
        self,
        ids: torch.Tensor,
        games: torch.Tensor,
        det_seeds: torch.Tensor,
        det_for: torch.Tensor,
        opp_sp: torch.Tensor,
        opp_mv: torch.Tensor,
        own_override: torch.Tensor | None = None,
        own_sp: torch.Tensor | None = None,
        own_mv: torch.Tensor | None = None,
    ) -> dict:
        """Belief-sampled tree roots: fills opponent side `1 - det_for[i]` from `(opp_sp[i], opp_mv[i])`
        and, when `own_override[i] != 0`, also determinizes own side `det_for[i]` from `(own_sp[i], own_mv[i])`
        strictly preserving public knowledge on both sides."""
        if not hasattr(self.lib, "pkrl_tree_root_belief"):
            raise RuntimeError("libpkrl was built without pkrl_tree_root_belief; rebuild selfplay/zig first")
        n = int(ids.numel())
        tb = self._tree_bufs(n)
        ov = torch.zeros(n, dtype=torch.uint8) if own_override is None else self._arr(own_override, torch.uint8)
        osp = self._arr(opp_sp, torch.uint16).reshape(n, 6)
        omv = self._arr(opp_mv, torch.uint16).reshape(n, 6, 4)
        wsp = torch.zeros((n, 6), dtype=torch.uint16) if own_sp is None else self._arr(own_sp, torch.uint16).reshape(n, 6)
        wmv = torch.zeros((n, 6, 4), dtype=torch.uint16) if own_mv is None else self._arr(own_mv, torch.uint16).reshape(n, 6, 4)
        a = [
            self._arr(ids, torch.int32),
            self._arr(games, torch.int32),
            self._arr(det_seeds, torch.int64),
            self._arr(det_for, torch.uint8),
            osp,
            omv,
            ov,
            wsp,
            wmv,
        ]
        code = self.lib.pkrl_tree_root_belief(self.handle, n, *[ctypes.c_void_p(x.data_ptr()) for x in a], ctypes.byref(tb["bufs"]))
        if code != 0:
            raise RuntimeError(self.lib.pkrl_error().decode())
        return {k: (v[: 2 * n] if v.shape[0] == 2 * tb["n"] else v[:n]) for k, v in tb["obs"].items()}

    def tree_step(self, parents: torch.Tensor, children: torch.Tensor, a1: torch.Tensor, a2: torch.Tensor, seeds: torch.Tensor) -> dict:
        """Node children[i] = node parents[i] stepped with P1's slot a1[i], P2's slot a2[i], dice seeds[i] (0: the node's own).
        Returns the scratch buffers: rows 2i / 2i + 1 each player's next observation (with its events), ended[i] and
        outcome[i] (P1's side; 2: an engine error, scored as a tie)."""
        n = int(parents.numel())
        tb = self._tree_bufs(n)
        a = [self._arr(parents, torch.int32), self._arr(children, torch.int32), self._arr(a1, torch.uint8), self._arr(a2, torch.uint8),
             self._arr(seeds, torch.int64)]
        code = self.lib.pkrl_tree_step(self.handle, n, *[ctypes.c_void_p(x.data_ptr()) for x in a], ctypes.byref(tb["bufs"]))
        if code != 0:
            raise RuntimeError(self.lib.pkrl_error().decode())
        return {k: (v[: 2 * n] if v.shape[0] == 2 * tb["n"] else v[:n]) for k, v in tb["obs"].items()}

    def solve_1v1_nodes(
        self, node_ids: torch.Tensor, sides: torch.Tensor, seeds: torch.Tensor, node_budget: int = 4000
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Zero-leak exact 1v1 Nash solver on determinized tree nodes.
        Returns (solved [N] bool, vals [N] f32 in [0,1], pol [N, 9] f32, q [N, 9] f32 in [0,1])."""
        n = int(node_ids.numel())
        if n == 0:
            return (
                torch.zeros(0, dtype=torch.bool),
                torch.zeros(0, dtype=torch.float32),
                torch.zeros((0, 9), dtype=torch.float32),
                torch.zeros((0, 9), dtype=torch.float32),
            )
        nids = self._arr(node_ids, torch.int32)
        sd = self._arr(sides, torch.uint8)
        se = self._arr(seeds, torch.int64)
        out_solved = torch.zeros(n, dtype=torch.uint8)
        out_vals = torch.full((n,), 0.5, dtype=torch.float32)
        out_pol = torch.zeros((n, 9), dtype=torch.float32)
        out_q = torch.full((n, 9), 0.5, dtype=torch.float32)
        self.lib.pkrl_solve_1v1_nodes(
            self.handle, n, nids.data_ptr(), sd.data_ptr(), se.data_ptr(), int(node_budget),
            out_solved.data_ptr(), out_vals.data_ptr(), out_pol.data_ptr(), out_q.data_ptr(),
        )
        return out_solved.bool(), out_vals, out_pol, out_q

    def set_team_det(self, on: bool = True) -> None:
        """Determinization (pkrl_branch_det) samples whole pool teams first (off: Pokemon by Pokemon only)."""
        self.lib.pkrl_set_team_det(self.handle, 1 if on else 0)

    def set_paired(self, on: bool = True) -> None:
        """Evaluation mode (before reset): games 2k and 2k+1 play the same two teams with the sides swapped."""
        if on and self.n_games % 2:
            raise ValueError("paired games need an even number of games")
        self.lib.pkrl_set_paired(self.handle, 1 if on else 0)

    def set_skip_events(self, on: bool = True) -> None:
        """Skip battle protocol logging and event decoding (for stateless LoxiasModel without recurrent opponents)."""
        self.lib.pkrl_set_skip_events(self.handle, 1 if on else 0)

    def damage(self, specs: torch.Tensor) -> torch.Tensor:
        """The damage formula of the damage matrix (env.zig pkrl_damage, for tests): specs [n, 24] int32 -> HP points [n]."""
        specs = specs.to(torch.int32).contiguous()
        out = torch.zeros(specs.shape[0], dtype=torch.float64)
        self.lib.pkrl_damage(self.handle, specs.shape[0], specs.data_ptr(), out.data_ptr())
        return out

    def pool_sizes(self) -> tuple[int, int]:
        out = (ctypes.c_uint32 * 2)()
        self.lib.pkrl_pool_sizes(self.handle, ctypes.byref(out))
        return out[0], out[1]

    def pool_sizes_multi(self) -> tuple[int, ...]:
        out = (ctypes.c_uint32 * 4)()
        self.lib.pkrl_pool_sizes_multi(self.handle, ctypes.byref(out))
        return tuple(int(x) for x in out if x > 0)

    def total_teams(self) -> int:
        if hasattr(self.lib, "pkrl_total_teams"):
            return int(self.lib.pkrl_total_teams(self.handle))
        return sum(self.pool_sizes_multi())

    def set_team_weights(self, weights: torch.Tensor | None) -> None:
        """Set per-team Exp3 sampling weights [total_teams] float32 (or None to revert to pool_cdf + uniform)."""
        if not hasattr(self.lib, "pkrl_set_team_weights"):
            return
        if weights is None:
            code = self.lib.pkrl_set_team_weights(self.handle, ctypes.c_void_p(0), 0)
        else:
            w = weights.detach().to("cpu", torch.float32).contiguous()
            code = self.lib.pkrl_set_team_weights(self.handle, ctypes.c_void_p(w.data_ptr()), int(w.numel()))
        if code != 0:
            raise RuntimeError(self.lib.pkrl_error().decode())

    def read_ended_teams(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (ended_teams [n_games, 2] int32 CPU, ended_probs [n_games, 2] float32 CPU) from last step."""
        if hasattr(self.lib, "pkrl_read_ended_teams"):
            self.lib.pkrl_read_ended_teams(
                self.handle,
                ctypes.c_void_p(self._ended_teams.data_ptr()),
                ctypes.c_void_p(self._ended_probs.data_ptr()),
            )
        return self._ended_teams, self._ended_probs

    def read_step_luck(self) -> torch.Tensor:
        """Return exact zero-mean chance martingales [n_games, LUCK_DIM] float32 CPU (P1 POV) from last step."""
        if hasattr(self.lib, "pkrl_read_step_luck"):
            self.lib.pkrl_read_step_luck(self.handle, ctypes.c_void_p(self._step_luck.data_ptr()))
        else:
            self._step_luck.zero_()
        return self._step_luck

    def read_rby5_raw(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Export raw battle/log/choice arrays for exact external oak rby5 encoding."""
        if not hasattr(self.lib, "pkrl_read_rby5_raw"):
            raise RuntimeError("libpkrl was built without pkrl_read_rby5_raw; rebuild selfplay/zig")
        if not hasattr(self, "_rby5_raw"):
            self._rby5_raw = (
                torch.zeros((self.n_games, 384), dtype=torch.uint8),
                torch.zeros((self.n_games,), dtype=torch.uint8),
                torch.zeros((self.n_games, 4096), dtype=torch.uint8),
                torch.zeros((self.n_games,), dtype=torch.uint16),
                torch.zeros((self.rows, 9), dtype=torch.uint8),
            )
        b, r, lg, ll, sc = self._rby5_raw
        self.lib.pkrl_read_rby5_raw(
            self.handle,
            ctypes.c_void_p(b.data_ptr()),
            ctypes.c_void_p(r.data_ptr()),
            ctypes.c_void_p(lg.data_ptr()),
            ctypes.c_void_p(ll.data_ptr()),
            ctypes.c_void_p(sc.data_ptr()),
        )
        return self._rby5_raw

    def stats(self) -> dict:
        s = _Stats()
        self.lib.pkrl_stats(self.handle, ctypes.byref(s))
        return {n: getattr(s, n) for n in STAT_FIELDS}

    def close(self) -> None:
        if getattr(self, "handle", None):
            self.lib.pkrl_destroy(self.handle)
            self.handle = None

    def __del__(self):
        self.close()


def random_actions(obs: dict, generator: torch.Generator | None = None) -> torch.Tensor:
    """A uniformly random legal slot per row (rows without a legal slot get 0)."""
    legal = obs["legal"].bool()
    noise = torch.rand(legal.shape, generator=generator).masked_fill(~legal, -1.0)
    return noise.argmax(-1).to(torch.uint8)
