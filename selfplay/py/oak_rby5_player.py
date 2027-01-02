"""Exact pokemon-labs/oak rby5 player adapter for metamon's evaluate.py (oak:PATH).

Runs oak's unmodified C++ Showdown::PublicView + Bookkeeping + Binds + Encode::Rby5::encode
via `librby5_bridge.{dylib,so}` on libpkrl's raw pkmn battles/logs, and feeds the resulting
bit-exact `(u8[B,255], i16[B,162], legal[B,9])` tensors directly into oak's unmodified `Rby5Net`.
Maps rby5's 9 action slots (0..3 = move 1..4, 4..8 = switch 2..6) back to libpkrl's 9 sorted
policy slots via exact `pkmn_choice` byte matching.
"""
from __future__ import annotations

import ctypes
import os
import subprocess
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
BRIDGE_SRC = HERE / "oak_rby5_bridge.cpp"
SHIM_DIR = HERE / "oak_pkmn_shim"
LIB_EXT = "dylib" if os.uname().sysname == "Darwin" else "so"
BRIDGE_LIB = REPO / "selfplay" / "zig" / "zig-out" / "lib" / f"librby5_bridge.{LIB_EXT}"

U8_FIELDS = 255
I16_FIELDS = 162
ACTIONS = 9


def _find_oak_dir() -> Path:
    cands = []
    if os.environ.get("OAK_DIR"):
        cands.append(Path(os.environ["OAK_DIR"]))
    cands.extend([
        REPO.parent / "oak",
        Path("/root/oak"),
        Path.home() / "oak",
    ])
    for p in cands:
        if (p / "cpp" / "include" / "encode" / "tokens" / "rby5.h").is_file() and (
            p / "src" / "oak" / "nn" / "rby5.py"
        ).is_file():
            return p
    raise FileNotFoundError(
        "Could not locate pokemon-labs/oak repo (need cpp/include/encode/tokens/rby5.h & src/oak/nn/rby5.py). "
        "Clone https://github.com/pokemon-labs/oak.git next to metamon or set OAK_DIR=/path/to/oak."
    )


def _load_bridge() -> ctypes.CDLL:
    import shutil

    oak_dir = _find_oak_dir()
    need_build = (not BRIDGE_LIB.is_file()) or (BRIDGE_SRC.stat().st_mtime > BRIDGE_LIB.stat().st_mtime)
    if need_build:
        BRIDGE_LIB.parent.mkdir(parents=True, exist_ok=True)
        flags = [
            "-O3", "-std=c++23", "-shared", "-fPIC",
            f"-I{SHIM_DIR}",
            f"-I{oak_dir / 'cpp' / 'include'}",
            str(BRIDGE_SRC),
            "-o", str(BRIDGE_LIB),
        ]
        compilers: list[list[str]] = []
        if os.environ.get("CXX"):
            compilers.append([os.environ["CXX"]])
        if shutil.which("c++"):
            compilers.append(["c++"])
        zig_bin = shutil.which("zig") or ("/root/work/deps/zig/zig" if Path("/root/work/deps/zig/zig").is_file() else None)
        if zig_bin:
            compilers.append([zig_bin, "c++"])
        last_err = None
        for comp in compilers:
            try:
                subprocess.run(comp + flags, check=True)
                last_err = None
                break
            except Exception as e:
                last_err = e
        if last_err is not None:
            raise last_err
    lib = ctypes.CDLL(str(BRIDGE_LIB))
    lib.rby5_bridge_create.argtypes = [ctypes.c_uint32]
    lib.rby5_bridge_create.restype = ctypes.c_void_p
    lib.rby5_bridge_destroy.argtypes = [ctypes.c_void_p]
    lib.rby5_bridge_destroy.restype = None
    lib.rby5_bridge_update.argtypes = [ctypes.c_void_p] + [ctypes.c_void_p] * 9 + [ctypes.c_uint32]
    lib.rby5_bridge_update.restype = None
    return lib


def load_oak_rby5_net(path: str, device: torch.device, weights: str = "ema"):
    import importlib.util

    oak_dir = _find_oak_dir()
    rby5_py = oak_dir / "src" / "oak" / "nn" / "rby5.py"
    spec = importlib.util.spec_from_file_location("_oak_rby5_standalone", str(rby5_py))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["_oak_rby5_standalone"] = mod
    spec.loader.exec_module(mod)
    Rby5Net, SIZES = mod.Rby5Net, mod.SIZES

    ck = torch.load(os.path.expanduser(path), map_location="cpu", weights_only=False)
    size_name = ck.get("config", {}).get("size", "rby5") if isinstance(ck, dict) else "rby5"
    cfg = SIZES.get(size_name, SIZES["rby5"])
    net = Rby5Net(cfg)
    sd = ck.get(weights) or ck.get("ema") or ck.get("net") or ck.get("model") or ck
    net.load_state_dict(sd, strict=True)
    return net.to(device).eval()


# Choice byte lookup: pkmn_choice = type | (data << 2)
# rby5 slots 0..3 = Move(1..4) -> 1 | ((a+1)<<2) = 5, 9, 13, 17
# rby5 slots 4..8 = Switch(2..6) -> 2 | ((a-2)<<2) = 10, 14, 18, 22, 26
_CHOICE_TO_RBY5 = torch.full((256,), -1, dtype=torch.long)
for _a in range(4):
    _CHOICE_TO_RBY5[1 | ((_a + 1) << 2)] = _a
for _a in range(4, 9):
    _CHOICE_TO_RBY5[2 | ((_a - 2) << 2)] = _a


class OakRby5Player:
    """evaluate.py-compatible player running an exact oak Rby5Net checkpoint inside libpkrl."""

    def __init__(self, path: str, device: torch.device, weights: str = "ema"):
        self.lib = _load_bridge()
        self.net = load_oak_rby5_net(path, device, weights=weights)
        self.device = device
        self.d = 1
        self.stateless = True
        self.has_hist = False
        self.needs_events = True  # keeps env.skip_events=False so libpkrl emits exact raw pkmn protocol logs!
        self._env = None
        self._bridge = None
        self._n_games = 0
        self._threads = 4
        self._u8 = None
        self._i16 = None
        self._leg = None
        self._slot_choices = None
        self._step_num = 0

    def attach(self, env, R: int, device: torch.device) -> None:
        self._cleanup()
        self._env = env
        self._n_games = int(env.n_games)
        self._threads = max(1, min(8, os.cpu_count() or 4))
        self._bridge = self.lib.rby5_bridge_create(self._n_games)
        self._u8 = torch.zeros((R, U8_FIELDS), dtype=torch.uint8)
        self._i16 = torch.zeros((R, I16_FIELDS), dtype=torch.int16)
        self._leg = torch.zeros((R, ACTIONS), dtype=torch.uint8)
        self._slot_choices = torch.zeros((R, ACTIONS), dtype=torch.uint8)
        self._step_num = 0

    def _cleanup(self) -> None:
        if getattr(self, "_bridge", None):
            self.lib.rby5_bridge_destroy(self._bridge)
            self._bridge = None

    def __del__(self):
        self._cleanup()

    def pre_step(self, o: dict, valid: torch.Tensor, amp: bool) -> None:
        battles, results, logs, log_lens, slot_choices = self._env.read_rby5_raw()
        self._slot_choices.copy_(slot_choices)
        if self._step_num == 0:
            reset_flags = torch.ones((self._n_games,), dtype=torch.uint8)
        else:
            # In evaluate.py, obs['ended'] marks games that just finished & auto-reset on the previous env.step()
            reset_flags = self._env.obs["ended"].to(torch.uint8).contiguous()
        active_flags = (valid[0::2] | valid[1::2]).cpu().to(torch.uint8).contiguous()
        self.lib.rby5_bridge_update(
            self._bridge,
            ctypes.c_void_p(battles.data_ptr()),
            ctypes.c_void_p(results.data_ptr()),
            ctypes.c_void_p(logs.data_ptr()),
            ctypes.c_void_p(log_lens.data_ptr()),
            ctypes.c_void_p(reset_flags.data_ptr()),
            ctypes.c_void_p(active_flags.data_ptr()),
            ctypes.c_void_p(self._u8.data_ptr()),
            ctypes.c_void_p(self._i16.data_ptr()),
            ctypes.c_void_p(self._leg.data_ptr()),
            self._threads,
        )
        self._step_num += 1

    @torch.no_grad()
    def __call__(self, o: dict, rows: torch.Tensor, h: torch.Tensor, amp: bool):
        rows_cpu = rows.cpu()
        u8 = self._u8[rows_cpu].contiguous().to(self.device)
        i16 = self._i16[rows_cpu].contiguous().to(self.device)
        leg = (self._leg[rows_cpu] > 0).contiguous().to(self.device)

        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=amp):
            rby_logits = self.net(u8, i16, leg, policy_only=True)
        rby_logits = rby_logits.float().masked_fill(~leg, float("-inf"))

        # Map rby5 logits [B, 9] (Move 1..4, Switch 2..6) -> libpkrl policy slots [B, 9] (exact choice byte match)
        sc = self._slot_choices[rows_cpu].long()           # [B, 9] pkmn_choice bytes
        rby_idx = _CHOICE_TO_RBY5[sc].to(self.device)      # [B, 9] in -1..8
        pkrl_leg = o["legal"][rows] > 0                    # [B, 9]
        mapped_ok = (rby_idx >= 0) & pkrl_leg
        gathered = rby_logits.gather(1, rby_idx.clamp_min(0))
        out_logits = torch.where(mapped_ok, gathered, torch.full_like(gathered, float("-inf")))

        # Mirror Showdown::engine_choice() for locked/Fight/Struggle/hidden-bind requests:
        # rby5 puts the single locked move in slot 0 (Move 1, choice byte 5). If Move(1) is not
        # among libpkrl's legal move slots (e.g. Move(1) is 0 PP / Disabled while asleep, or locked
        # onto Move(2..4) / Struggle), place rby_logits[:, 0] on libpkrl's first legal move slot.
        sc_dev = sc.to(self.device)
        has_move1 = ((sc_dev == 5) & pkrl_leg).any(dim=-1)
        need_move0 = leg[:, 0] & (~has_move1)
        if bool(need_move0.any()):
            is_leg_move = ((sc_dev & 3) == 1) & pkrl_leg
            has_any_move = is_leg_move.any(dim=-1)
            fix_rows = torch.nonzero(need_move0 & has_any_move).squeeze(-1)
            if fix_rows.numel() > 0:
                first_move_slot = is_leg_move[fix_rows].to(torch.int8).argmax(dim=-1)
                out_logits[fix_rows, first_move_slot] = rby_logits[fix_rows, 0]

        # Guard any remaining degenerate single-choice rows (e.g. Pass)
        no_finite = ~torch.isfinite(out_logits).any(dim=-1)
        if bool(no_finite.any()):
            fallback = torch.where(pkrl_leg, torch.zeros_like(out_logits), torch.full_like(out_logits, float("-inf")))
            out_logits = torch.where(no_finite[:, None], fallback, out_logits)
        return out_logits, h
