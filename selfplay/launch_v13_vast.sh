#!/usr/bin/env bash
# Config-driven Vast.ai / Linux GPU launcher for v13 (OakRby5Model ~19.4M + clean oak Expected-SARSA PPO).
#
# ALL hyperparameters and paths live in a TOML config file (default: selfplay/configs/v13_oak.toml).
# Shell environment variables for hyperparameters are intentionally IGNORED.
#
# Subcommands:
#   bash selfplay/launch_v13_vast.sh [run] [CONFIG]          # Stage 0 distill (if enabled) -> Stage 1 RL
#   bash selfplay/launch_v13_vast.sh stage1 [CONFIG]         # jump straight to Stage 1 RL
#   bash selfplay/launch_v13_vast.sh status [CONFIG]         # show PID, GPU, eval history, latest iters
#   bash selfplay/launch_v13_vast.sh stop [CONFIG]           # SIGKILL train_v13_oak.py for config's out_dir
#   bash selfplay/launch_v13_vast.sh cooldown [ITERS] [CFG]  # stop plateau, run sqrt cooldown + auto SWA
#   bash selfplay/launch_v13_vast.sh swa [LAST_K] [CONFIG]   # average last K ema_*.pt -> $OUT/rl/swa.pt
#   bash selfplay/launch_v13_vast.sh eval [CKPT] [CONFIG]    # paired eval (T=1 & T=0) vs config [eval].opponents
set -euo pipefail

SCRIPT_PATH="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"

unset PYTORCH_ALLOC_CONF
export PYTHONUNBUFFERED=1
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

PYTHON="$(command -v python || command -v python3 || true)"
[ -n "$PYTHON" ] || { echo "ERROR: no python or python3 found"; exit 1; }

DEFAULT_CFG="selfplay/configs/v13_oak_v3_adaptive.toml"

# --------------------------------------------------------------------------- #
# 1. Parse Subcommand + Config Path (strictly positional, zero env-var magic)
# --------------------------------------------------------------------------- #
CMD="${1:-run}"
ARG2="${2:-}"
ARG3="${3:-}"
CFG_FILE="$DEFAULT_CFG"
SUB_ARG=""

case "$CMD" in
  *.toml)
    CFG_FILE="$CMD"
    CMD="run"
    ;;
  run|stage1|status|stop)
    [ -n "$ARG2" ] && CFG_FILE="$ARG2"
    ;;
  cooldown|swa|eval)
    if [[ "$ARG2" == *.toml ]]; then
      CFG_FILE="$ARG2"
    else
      SUB_ARG="$ARG2"
      [ -n "$ARG3" ] && CFG_FILE="$ARG3"
    fi
    ;;
  *)
    echo "Usage: bash selfplay/launch_v13_vast.sh [run|stage1|status|stop|cooldown [ITERS]|swa [LAST_K]|eval [CKPT]] [CONFIG.toml]"
    exit 1
    ;;
esac

[ -f "$CFG_FILE" ] || { echo "ERROR: config file not found: $CFG_FILE"; exit 1; }
CFG_ABS="$(cd "$(dirname "$CFG_FILE")" && pwd)/$(basename "$CFG_FILE")"

# --------------------------------------------------------------------------- #
# 2. Strictly Validate TOML & Load Orchestration Fields
# --------------------------------------------------------------------------- #
eval "$("$PYTHON" - "$CFG_ABS" "$REPO_ROOT" <<'PY'
import os, shlex, sys
sys.path.insert(0, os.path.join(sys.argv[2], "selfplay", "py"))
from train_v13_oak import load_v13_config

raw, _ = load_v13_config(sys.argv[1], "rl")
load_v13_config(sys.argv[1], "distill")

paths = raw.get("paths", {})
rt = raw.get("runtime", {})
tm = raw.get("teams", {})
ds = raw.get("distill", {})
rl = raw.get("rl", {})
ev = raw.get("eval", {})

out_dir = str(paths.get("out_dir", "/root/work/v13"))
deps_dir = str(paths.get("deps_dir", "/root/work/deps"))
inductor_cache = str(paths.get("inductor_cache", "/root/work/inductor_cache"))
triton_cache = str(paths.get("triton_cache", "/root/work/triton_cache"))
if out_dir.startswith("/root") and not os.access("/root", os.W_OK):
    fb = os.path.join(sys.argv[2], ".work")
    out_dir = out_dir.replace("/root/work", fb, 1)
    deps_dir = deps_dir.replace("/root/work", fb, 1)
    inductor_cache = inductor_cache.replace("/root/work", fb, 1)
    triton_cache = triton_cache.replace("/root/work", fb, 1)

arch_cfg = raw.get("arch", {})
kv = {
    "OUT": out_dir,
    "ARCH_CFG": str(arch_cfg.get("arch", "oak_rby5")),
    "DEPS_DIR": deps_dir,
    "INDUCTOR_CACHE": inductor_cache,
    "TRITON_CACHE": triton_cache,
    "INIT_CFG": str(paths.get("init", "")),
    "BG": "1" if bool(rt.get("background", True)) else "0",
    "TEAMS_A": str(tm.get("teams_a", "selfplay/teams/superpool/gen1ou")),
    "TEAMS_B": str(tm.get("teams_b", "selfplay/data/teams/hl_05_26/gen1ou")),
    "TEAMS_C": str(tm.get("teams_c", "selfplay/teams/strong_teams2/gen1ou")),
    "SHARES": str(tm.get("shares", "1,1,1")),
    "DISTILL_ENABLED": "1" if bool(ds.get("enabled", True)) else "0",
    "DISTILL_TEACHER": str(ds.get("teacher", "selfplay/models/soup_second_half.pt")),
    "DISTILL_ITERS": str(int(ds.get("iterations", 50))),
    "DISTILL_GAMES": str(int(ds.get("games", 6144))),
    "DISTILL_MB": str(int(ds.get("microbatch", 4096))),
    "RL_GAMES": str(int(rl.get("games", 6144))),
    "RL_MB": str(int(rl.get("microbatch", 4096))),
    "COOLDOWN_FROM_CFG": str(int(rl.get("cooldown_from", 0))),
    "COOLDOWN_ITERS": str(int(rl.get("cooldown_iters", 400))),
    "STOP_AFTER_COOLDOWN": "1" if bool(rl.get("stop_after_cooldown", True)) else "0",
    "SWA_LAST": str(int(rl.get("swa_last", 8))),
    "EVAL_FINAL_GAMES": str(int(ev.get("final_games", 4000))),
    "RBY5C_TOUR": str(ev.get("rby5c_tour", "")),
}
for k, v in kv.items():
    print(f"{k}={shlex.quote(v)}")
opps = [str(x) for x in ev.get("opponents", [])]
print("EVAL_OPPS_CFG=(" + " ".join(shlex.quote(x) for x in opps) + ")")
PY
)"

export TORCHINDUCTOR_CACHE_DIR="$INDUCTOR_CACHE"
export TRITON_CACHE_DIR="$TRITON_CACHE"
mkdir -p "$OUT" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR"

DISTILL_DIR="$OUT/distill"
RL_DIR="$OUT/rl"
LOG="$OUT/vast.log"

say() { echo "$(date '+%F %T') [v13] $*"; }

stop_running() {
  local pids
  pids=$(pgrep -f "train_v13_oak\.py ($RL_DIR|$DISTILL_DIR)" || true)
  if [ -n "$pids" ]; then
    echo "sending SIGKILL to v13 process ($pids)..."
    kill -KILL $pids 2>/dev/null || true
    sleep 1
  fi
}

# --------------------------------------------------------------------------- #
# 3. Utility Subcommands (always foreground)
# --------------------------------------------------------------------------- #
CD_OVERRIDE_FROM=0
CD_OVERRIDE_ITERS=0

case "$CMD" in
  status)
    echo "=== CONFIG=$CFG_ABS | OUT=$OUT ==="
    pgrep -af "train_v13_oak\.py ($RL_DIR|$DISTILL_DIR)" || echo "(no active v13 training process for $OUT)"
    nvidia-smi --query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu --format=csv,noheader 2>/dev/null || true
    if [ -f "$RL_DIR/log.txt" ]; then
      echo "--- RL Eval History ---"
      grep "eval iter" "$RL_DIR/log.txt" | tail -n 20 || true
      echo "--- Latest RL Iterations ---"
      tail -n 5 "$RL_DIR/log.txt"
    elif [ -f "$DISTILL_DIR/log.txt" ]; then
      echo "--- Stage 0 Distillation ---"
      tail -n 10 "$DISTILL_DIR/log.txt"
    elif [ -f "$LOG" ]; then
      echo "--- Latest Log ($LOG) ---"
      tail -n 10 "$LOG"
    fi
    exit 0
    ;;
  stop)
    stop_running
    echo "stopped cleanly."
    exit 0
    ;;
  swa)
    K="${SUB_ARG:-$SWA_LAST}"
    say "building SWA checkpoint ($RL_DIR/swa.pt) from last $K ema_*.pt checkpoints..."
    exec "$PYTHON" selfplay/py/swa_ckpts.py "$RL_DIR/swa.pt" \
      --dir "$RL_DIR" --pattern "ema_*.pt" --last "$K" --overwrite
    ;;
  eval)
    DEPS_DIR="$DEPS_DIR" PYTHON="$PYTHON" bash selfplay/bootstrap.sh
    if [ "$TEAMS_C" != "none" ] && [ ! -d "$TEAMS_C" ]; then
      "$PYTHON" selfplay/py/fetch_strong_teams2.py || { TEAMS_C="none"; SHARES="1,1"; }
    fi
    CKPT="$SUB_ARG"
    if [ -z "$CKPT" ]; then
      if [ -f "$RL_DIR/swa.pt" ]; then CKPT="$RL_DIR/swa.pt"
      elif [ -f "$RL_DIR/latest.pt" ]; then CKPT="$RL_DIR/latest.pt"
      else echo "ERROR: no $RL_DIR/swa.pt or $RL_DIR/latest.pt found"; exit 1
      fi
    fi
    EVAL_OPPS=()
    for _spec in "${EVAL_OPPS_CFG[@]}"; do
      _rest="${_spec#*=}"; _p="${_rest#*:}"; _p="${_p%@*}"
      if [ -f "$_p" ]; then
        EVAL_OPPS+=(--opponent "$_spec")
      else
        say "skipping eval opponent '$_spec' (not found: $_p)"
      fi
    done
    EC="$TEAMS_C"; ES="$SHARES"
    if [ "$EC" = "none" ] || [ ! -d "$EC" ]; then EC="$TEAMS_A"; ES="1,1,0"; fi
    say "evaluating $CKPT ($EVAL_FINAL_GAMES games per matchup, T=1.0 & T=0.0)..."
    exec "$PYTHON" selfplay/py/eval_v7_swa.py --ckpt "$CKPT" \
      --games "$EVAL_FINAL_GAMES" --temps 1.0 0.0 \
      --teams-a "$TEAMS_A" --teams-b "$TEAMS_B" --teams-c "$EC" --shares "$ES" \
      "${EVAL_OPPS[@]}"
    ;;
  cooldown)
    CD_OVERRIDE_ITERS="${SUB_ARG:-$COOLDOWN_ITERS}"
    stop_running
    [ -f "$RL_DIR/latest.pt" ] || { echo "ERROR: no $RL_DIR/latest.pt to cool down from"; exit 1; }
    CUR_IT=$("$PYTHON" - "$RL_DIR/latest.pt" <<'PY'
import sys, torch
ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
print(int(ck["state"]["iteration"]))
PY
)
    CD_OVERRIDE_FROM=$((CUR_IT + 1))
    say "launching sqrt cooldown: iters $CD_OVERRIDE_FROM..$((CD_OVERRIDE_FROM + CD_OVERRIDE_ITERS - 1)) -> auto SWA($SWA_LAST)"
    CMD="stage1"
    ;;
  run|stage1)
    ;;
esac

# Detach into background when runtime.background = true
if [ "$BG" = "1" ] && [ -z "${_V13_IN_BG:-}" ]; then
  if pgrep -f "train_v13_oak\.py ($RL_DIR|$DISTILL_DIR)" >/dev/null 2>&1; then
    echo "ERROR: v13 job is already running for $OUT (run 'bash selfplay/launch_v13_vast.sh status $CFG_FILE' or 'stop' first)"
    exit 1
  fi
  _V13_IN_BG=1 _V13_CD_FROM="$CD_OVERRIDE_FROM" _V13_CD_ITERS="$CD_OVERRIDE_ITERS" \
    nohup "$SCRIPT_PATH" "$CMD" "$CFG_ABS" >> "$LOG" 2>&1 &
  echo "started v13 in background (PID $!) using $CFG_ABS"
  echo "  logs:   tail -f $LOG"
  echo "  status: bash selfplay/launch_v13_vast.sh status $CFG_FILE"
  exit 0
fi

CD_OVERRIDE_FROM="${_V13_CD_FROM:-$CD_OVERRIDE_FROM}"
CD_OVERRIDE_ITERS="${_V13_CD_ITERS:-$CD_OVERRIDE_ITERS}"

if [ "$BG" != "1" ] && [ -z "${_V13_LOG_TEE:-}" ]; then
  export _V13_LOG_TEE=1
  exec > >(tee -a "$LOG") 2>&1
fi

# Snapshot exact config used for this launch
cp -f "$CFG_ABS" "$OUT/config_used.toml"

# Prune older ema_*.pt checkpoints in previous runs to reclaim disk space
# (keeps the newest 5 ema_*.pt + any checkpoint referenced by init or eval opponents, e.g. ema_6900.pt).
for PREV_OUT in "/root/work/v13_oak_v4_midgame" "/root/work/v14_oak_mem"; do
  PREV_RL_DIR="$PREV_OUT/rl"
  if [ "$OUT" != "$PREV_OUT" ] && [ -d "$PREV_RL_DIR" ]; then
    PRUNE_MSG=$("$PYTHON" - "$PREV_RL_DIR" "$INIT_CFG" "${EVAL_OPPS_CFG[@]+"${EVAL_OPPS_CFG[@]}"}" <<'PY'
import os, re, sys
from pathlib import Path

rl_dir = Path(sys.argv[1])
init_p = sys.argv[2]
opp_specs = sys.argv[3:]

protected = set()
if init_p:
    protected.add(os.path.realpath(init_p))
for spec in opp_specs:
    rest = spec.split("=", 1)[-1]
    p = rest.split(":", 1)[-1].split("@", 1)[0]
    if p:
        protected.add(os.path.realpath(p))

emas = []
for p in rl_dir.iterdir():
    m = re.match(r"^ema_(\d+)\.pt$", p.name)
    if m and p.is_file():
        emas.append((int(m.group(1)), p))
emas.sort(key=lambda t: t[0])

keep = {os.path.realpath(str(p)) for _, p in emas[-5:]} | protected
removed, freed = 0, 0
for _, p in emas:
    if os.path.realpath(str(p)) in keep:
        continue
    try:
        sz = p.stat().st_size
        p.unlink()
        removed += 1
        freed += sz
    except OSError:
        pass
if removed > 0:
    print(f"pruned {removed} older ema_*.pt in {rl_dir} (freed {freed / (1024**3):.2f} GiB; kept {len(emas) - removed})")
PY
    )
    [ -n "$PRUNE_MSG" ] && say "$PRUNE_MSG"
  fi
done

# --------------------------------------------------------------------------- #
# 4. Hardware Probe & Automatic <18 GiB VRAM Safeguard
# --------------------------------------------------------------------------- #
GPU_INFO=$("$PYTHON" - <<'PY'
import os, torch
cpus = os.cpu_count() or 2
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print(f"cuda|{p.name}|{p.total_memory / (1024**3):.1f}|{cpus}")
else:
    print(f"cpu|none|0.0|{cpus}")
PY
)
IFS='|' read -r DEV_TYPE GPU_NAME GPU_GB CPU_CNT <<< "$GPU_INFO"
say "host: dev=$DEV_TYPE gpu='$GPU_NAME' (${GPU_GB} GiB) cpus=$CPU_CNT | config=$CFG_ABS | OUT=$OUT"

DISTILL_VRAM_ARGS=()
RL_VRAM_ARGS=()
if [ "$DEV_TYPE" = "cuda" ]; then
  GPU_INT=${GPU_GB%.*}
  if [ "$GPU_INT" -lt 18 ]; then
    [ "$DISTILL_MB" -gt 2048 ] && DISTILL_VRAM_ARGS+=(--microbatch 2048)
    [ "$DISTILL_GAMES" -gt 4096 ] && DISTILL_VRAM_ARGS+=(--games 4096)
    [ "$RL_MB" -gt 2048 ] && RL_VRAM_ARGS+=(--microbatch 2048)
    [ "$RL_GAMES" -gt 4096 ] && RL_VRAM_ARGS+=(--games 4096)
    say "detected <18 GiB GPU -> capping microbatch<=2048 and games<=4096"
  fi
fi

# --------------------------------------------------------------------------- #
# 5. Bootstrap Zig + libpkrl + Teams
# --------------------------------------------------------------------------- #
DEPS_DIR="$DEPS_DIR" PYTHON="$PYTHON" bash selfplay/bootstrap.sh

TEAM_OVERRIDE_ARGS=()
if [ "$TEAMS_C" != "none" ] && [ ! -d "$TEAMS_C" ]; then
  say "fetching strong_teams2 (8,294 Gen 1 OU ladder teams)..."
  "$PYTHON" selfplay/py/fetch_strong_teams2.py || {
    say "WARNING: fetch_strong_teams2 failed; falling back to 2-way teams"
    TEAM_OVERRIDE_ARGS+=(--teams-c none --shares 1,1)
  }
fi

# --------------------------------------------------------------------------- #
# 6. Stage 0: Distillation (controlled purely by [distill].enabled in TOML)
# --------------------------------------------------------------------------- #
RL_INIT="$INIT_CFG"
if [ -f "$RL_DIR/latest.pt" ]; then
  IS_V13_CK=$("$PYTHON" - "$RL_DIR/latest.pt" "$ARCH_CFG" <<'PY'
import sys, torch
ck = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
ck_arch = ck.get("cfg", {}).get("arch", "")
print("1" if ck_arch == sys.argv[2] and ck_arch in ("oak_rby5", "oak_nano", "oak_perceiver") else "0")
PY
)
  if [ "$IS_V13_CK" != "1" ]; then
    say "ERROR: $RL_DIR/latest.pt arch does not match [arch].arch='$ARCH_CFG' (check [paths].out_dir in $CFG_ABS)"
    exit 1
  fi
  say "Stage 0 skipped: resuming $ARCH_CFG RL directly from $RL_DIR/latest.pt"
elif [ -n "$RL_INIT" ]; then
  [ -f "$RL_INIT" ] || { say "ERROR: [paths].init='$RL_INIT' not found"; exit 1; }
  say "Stage 0 skipped: starting v13 RL from [paths].init=$RL_INIT"
elif [ "$DISTILL_ENABLED" != "1" ]; then
  say "Stage 0 skipped: [distill].enabled=false (starting v13 RL from scratch)"
elif [ "$CMD" = "stage1" ] && [ -f "$DISTILL_DIR/best.pt" ]; then
  RL_INIT="$DISTILL_DIR/best.pt"
  say "Stage 0 skipped (stage1): starting from $RL_INIT"
elif [ -f "$DISTILL_DIR/gate_passed.json" ] && [ -f "$DISTILL_DIR/best.pt" ]; then
  RL_INIT="$DISTILL_DIR/best.pt"
  say "Stage 0 already complete (gate_passed.json); starting from $RL_INIT"
else
  [ -f "$DISTILL_TEACHER" ] || { say "ERROR: [distill].teacher='$DISTILL_TEACHER' not found"; exit 1; }
  say "Stage 0: running ${DISTILL_ITERS}-iter distill from $DISTILL_TEACHER -> $DISTILL_DIR"
  "$PYTHON" selfplay/py/train_v13_oak.py "$DISTILL_DIR" \
    --config "$CFG_ABS" \
    --mode distill \
    ${DISTILL_VRAM_ARGS[@]+"${DISTILL_VRAM_ARGS[@]}"} \
    ${TEAM_OVERRIDE_ARGS[@]+"${TEAM_OVERRIDE_ARGS[@]}"}
  RL_INIT="$DISTILL_DIR/best.pt"
  [ -f "$RL_INIT" ] || RL_INIT="$DISTILL_DIR/latest.pt"
  [ -f "$RL_INIT" ] || { say "ERROR: Stage 0 did not produce a checkpoint"; exit 1; }
fi

# --------------------------------------------------------------------------- #
# 7. Stage 1: Clean oak Expected-SARSA PPO (100% from TOML config)
# --------------------------------------------------------------------------- #
mkdir -p "$RL_DIR"

# Optional one-time 2000-game pre-training tournament vs oak rby5c (T=0, T=1, T=1 top-3)
if [ -n "$RBY5C_TOUR" ] && [ -n "$RL_INIT" ] && [ ! -f "$RL_DIR/latest.pt" ] && [ ! -f "$OUT/rby5c_tour.done" ]; then
  if [ ! -d "$REPO_ROOT/../oak/cpp/include/encode" ] && [ ! -d "/root/oak/cpp/include/encode" ]; then
    OAK_DST="$( [ -w /root ] && echo /root/oak || echo "$REPO_ROOT/../oak" )"
    say "cloning pokemon-labs/oak (shallow) -> $OAK_DST for rby5c bridge..."
    git clone --depth 1 https://github.com/pokemon-labs/oak.git "$OAK_DST"
  fi
  say "running 2000-game rby5c tournament (T=0, T=1, T=1 top-3) vs $RL_INIT..."
  "$PYTHON" -u selfplay/py/tour_rby5c.py \
    --cand "$RL_INIT" --rby5c "$RBY5C_TOUR" --games 2000 --auto-swap --config "$CFG_ABS"
  touch "$OUT/rby5c_tour.done"
  cp -f "$CFG_ABS" "$OUT/config_used.toml"
fi

RL_EXTRA_ARGS=()
[ -n "$RL_INIT" ] && [ ! -f "$RL_DIR/latest.pt" ] && RL_EXTRA_ARGS+=(--init "$RL_INIT")
if [ "$CD_OVERRIDE_FROM" != "0" ]; then
  RL_EXTRA_ARGS+=(--cooldown-from "$CD_OVERRIDE_FROM" --cooldown-iters "$CD_OVERRIDE_ITERS" --stop-after-cooldown)
fi

say "Stage 1: launching v13 RL -> $RL_DIR (config: $CFG_ABS)"
"$PYTHON" selfplay/py/train_v13_oak.py "$RL_DIR" \
  --config "$CFG_ABS" \
  --mode rl \
  ${RL_EXTRA_ARGS[@]+"${RL_EXTRA_ARGS[@]}"} \
  ${RL_VRAM_ARGS[@]+"${RL_VRAM_ARGS[@]}"} \
  ${TEAM_OVERRIDE_ARGS[@]+"${TEAM_OVERRIDE_ARGS[@]}"}

if { [ "$CD_OVERRIDE_FROM" != "0" ] || [ "$COOLDOWN_FROM_CFG" != "0" ]; } && [ "$STOP_AFTER_COOLDOWN" = "1" ]; then
  if ls "$RL_DIR"/ema_*.pt >/dev/null 2>&1; then
    say "cooldown finished -> building SWA checkpoint ($RL_DIR/swa.pt, last $SWA_LAST ema_*.pt)..."
    "$PYTHON" selfplay/py/swa_ckpts.py "$RL_DIR/swa.pt" \
      --dir "$RL_DIR" --pattern "ema_*.pt" --last "$SWA_LAST" --overwrite
    say "DONE! SWA checkpoint saved to $RL_DIR/swa.pt"
  fi
fi
