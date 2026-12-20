#!/usr/bin/env bash
# Idempotent dependency bootstrap for selfplay v4 on a fresh Linux/macOS GPU machine.
# Called automatically by launch_v4.sh and run_v4_ablation.sh (skip with SKIP_SETUP=1).
#   1. Ensures git, curl, g++ (for torch.compile) on root Ubuntu/Debian containers.
#   2. Ensures PyTorch runs bf16 matmul/SDPA on the machine's CUDA GPU (auto-installs cu128 for RTX 50 / sm_120).
#   3. Ensures lightweight Python deps (numpy, huggingface_hub, orjson) and PYTHONPATH.
#   4. Downloads Zig 0.16.0, clones pkmn/engine at pinned commit, builds libpkrl.so, fetches hl_05_26 teams,
#      and generates selfplay/data/tables (via selfplay/launch.py:setup).
set -euo pipefail
[ "${SKIP_SETUP:-0}" = "1" ] && exit 0
cd "$(dirname "$0")/.."
say() { echo "$(date '+%F %T') bootstrap: $*"; }

DEPS_DIR=${DEPS_DIR:-/root/work/deps}
mkdir -p "$DEPS_DIR"

# 1. Minimal system packages on fresh root Linux containers (git, curl, g++ for torch.compile)
if [ "$(id -u)" = "0" ] && command -v apt-get >/dev/null 2>&1; then
  NEED_APT=""
  command -v git >/dev/null 2>&1 || NEED_APT="$NEED_APT git"
  command -v curl >/dev/null 2>&1 || NEED_APT="$NEED_APT curl ca-certificates"
  command -v g++ >/dev/null 2>&1 || NEED_APT="$NEED_APT g++"
  if [ -n "$NEED_APT" ]; then
    say "installing system packages:$NEED_APT"
    DEBIAN_FRONTEND=noninteractive apt-get update -qq && \
      DEBIAN_FRONTEND=noninteractive apt-get install -y -qq $NEED_APT
  fi
fi

PYTHON=${PYTHON:-$(command -v python || command -v python3)}
[ -n "$PYTHON" ] || { say "no python or python3 found"; exit 1; }
export PYTHONPATH="$PWD:${PYTHONPATH:-}"
PIP_EXTRA=""
if "$PYTHON" -m pip install --help 2>/dev/null | grep -q -- "--break-system-packages"; then
  PIP_EXTRA="--break-system-packages"
fi

# 2. PyTorch GPU compatibility check (installs cu128 wheel if torch is missing or lacks sm_120 / Blackwell support)
if ! "$PYTHON" - <<'PY' 2>/dev/null
import shutil, sys, torch
if shutil.which("nvidia-smi"):
    if not torch.cuda.is_available():
        sys.exit(1)
    dev = torch.device("cuda")
    x = torch.randn(64, 64, device=dev, dtype=torch.bfloat16)
    y = (x @ x).float().sum()
    q = torch.randn(2, 4, 8, 32, device=dev, dtype=torch.bfloat16)
    torch.nn.functional.scaled_dot_product_attention(q, q, q).float().sum()
    torch.multinomial(torch.softmax(torch.randn(16, 9, device=dev), -1), 1)
    torch.cuda.synchronize()
    assert torch.isfinite(y)
PY
then
  say "installing/upgrading PyTorch (cu128 for RTX 50 / modern CUDA GPUs)..."
  "$PYTHON" -m pip install --quiet $PIP_EXTRA --upgrade torch --index-url https://download.pytorch.org/whl/cu128
fi

# 3. Python packages required by selfplay, table generation & metamon/poke-env imports
MISSING_PY=$("$PYTHON" - <<'PY'
import importlib.util
need = [p for p in ("numpy", "huggingface_hub", "orjson", "termcolor", "gymnasium") if importlib.util.find_spec(p) is None]
print(" ".join(need))
PY
)
if [ -n "$MISSING_PY" ]; then
  say "installing Python packages: $MISSING_PY"
  "$PYTHON" -m pip install --quiet $PIP_EXTRA $MISSING_PY
fi
if ! "$PYTHON" -c "import importlib.metadata, poke_env; importlib.metadata.version('poke-env')" 2>/dev/null; then
  say "installing poke-env and its dependencies"
  "$PYTHON" -m pip install --quiet $PIP_EXTRA "git+https://github.com/UT-Austin-RPL/poke-env.git"
fi

# 4. Zig 0.16.0 + pkmn/engine + libpkrl.{so,dylib} + hl_05_26 teams + tables (all idempotent)
say "ensuring Zig 0.16.0, pkmn/engine, libpkrl, hl_05_26 teams, and feature tables..."
"$PYTHON" - "$DEPS_DIR" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))
from selfplay.launch import setup
setup(Path(sys.argv[1]))
PY

# 5. Quick layout check (<0.2s)
"$PYTHON" - <<'PY'
import sys
sys.path.insert(0, "selfplay/py")
import pkrl, model
lib = pkrl._load(pkrl.DEFAULT_LIB)
lay = pkrl._Layout()
lib.pkrl_layout(pkrl.ctypes.byref(lay))
want = model.BOARD_FLOATS + model.DAMAGE_FLOATS + model.EXTRA_FLOATS + model.V12_FLOATS
assert lay.floats == want, f"libpkrl FLOATS={lay.floats}, expected {want}"
print(f"libpkrl ready: {pkrl.DEFAULT_LIB} (FLOATS={lay.floats})", flush=True)
PY
say "environment ready"
