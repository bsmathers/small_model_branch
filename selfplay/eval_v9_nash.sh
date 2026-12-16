#!/usr/bin/env bash
# Sequential Nash / QRE / KL-Nash search benchmark vs base (1,000 unseen-seed games by default).
# Auto-bootstraps libpkrl.so & strong_teams2 if missing, and tees output to $LOG.
#
# Usage:
#   bash selfplay/eval_v9_nash.sh [CKPT]
# Env overrides:
#   GAMES=1000 SEED=77777 MAX_BATCH=1024 LOG=/path/to/log.txt
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO_ROOT"
export PYTHONUNBUFFERED=1
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"

PYTHON=${PYTHON:-$(command -v python || command -v python3)}
CKPT="${1:-${CKPT:-/content/drive/MyDrive/metamon_v9/from_base_soft_v2/rl/ema_2800.pt}}"
GAMES="${GAMES:-1000}"
SEED="${SEED:-77777}"
MAX_BATCH="${MAX_BATCH:-1024}"
DEPS_DIR="${DEPS_DIR:-/content/deps}"

[ -f "$CKPT" ] || { echo "ERROR: checkpoint not found: $CKPT"; exit 1; }
LOG="${LOG:-$(dirname "$CKPT")/nash_eval_$(basename "$CKPT" .pt).log}"

if [ -z "${_NASH_TEE:-}" ]; then
  export _NASH_TEE=1
  exec > >(tee -a "$LOG") 2>&1
fi

echo "=== $(date '+%F %T') eval_v9_nash: ckpt=$CKPT games=$GAMES seed=$SEED log=$LOG ==="

# Ensure libpkrl.so & strong_teams2 exist (handles fresh Colab VMs)
if [ ! -f selfplay/zig/zig-out/lib/libpkrl.so ]; then
  DEPS_DIR="$DEPS_DIR" PYTHON="$PYTHON" bash selfplay/bootstrap.sh
fi
if [ ! -d selfplay/teams/strong_teams2/gen1ou ]; then
  "$PYTHON" selfplay/py/fetch_strong_teams2.py || true
fi

run_cfg() {
  local label="$1"; shift
  echo ""
  echo "--- [$(date '+%T')] $label ---"
  "$PYTHON" selfplay/py/eval_exit_search.py --ckpt "$CKPT" --games "$GAMES" --seed "$SEED" --max-batch "$MAX_BATCH" "$@"
}

# 1. Plain baseline + 1-ply 4x4 exact Nash (argmax, T=0)
run_cfg "1/5 plain + pdeep_nash(d=1, w=4, cand_T=0)" --preset pdeep_nash --depth 1 --worlds 4 --cand-temp 0.0 --also-plain

# 2. 1-ply 4x4 exact Nash played as mixed strategy (cand_T=1.0)
run_cfg "2/5 pdeep_nash(d=1, w=4, cand_T=1.0)" --preset pdeep_nash --depth 1 --worlds 4 --cand-temp 1.0

# 3. 1-ply 4x4 QRE (cand_T=0) for direct A/B vs 1-ply exact Nash
run_cfg "3/5 pdeep_qre(d=1, w=4, cand_T=0)" --preset pdeep_qre --depth 1 --worlds 4 --cand-temp 0.0

# 4. 2-ply 4x4 exact Nash (cand_T=0) vs earlier pdeep_qre(d=2)=52.6%
run_cfg "4/5 pdeep_nash(d=2, w=4, cand_T=0)" --preset pdeep_nash --depth 2 --worlds 4 --cand-temp 0.0

# 5. 2-ply 4x4 KL-regularized Nash / MMD-eq (cand_T=0)
run_cfg "5/5 pdeep_eq(d=2, w=4, cand_T=0)" --preset pdeep_eq --depth 2 --worlds 4 --cand-temp 0.0

echo ""
echo "=== $(date '+%F %T') eval_v9_nash COMPLETE (saved to $LOG) ==="
