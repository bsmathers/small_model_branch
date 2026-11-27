#!/usr/bin/env bash
# v3: the search teacher (ExIt, teacher.GumbelTeacher: honest, determinized) on 20% of decisions, in 7 variants, each 250
# iterations from v2b's final EMA weights with v2b's recipe, against a control with no teacher. Then each is played
# against the control and the base (8,000 games each, +-0.55) and the 1.3M reference. Results: $WORK/forks.md.
#   nohup selfplay/run_v3_forks.sh > /root/work/v3_forks.log 2>&1 &
# The variants (selfplay/py/fork_tests.py):
#   X1_kl     imitation KL(target || pi), lambda calibrated so its gradient matches PPO's policy term (Muesli, ExIt)
#   X2_kl2    the same, 2 lambda
#   X3_act    X1, and the search's move is played at searched decisions (those leave the PPO term) (ExIt self-play)
#   X4_decay  2 lambda falling linearly to 0 over the 250 iterations (kickstarting)
#   X5_value  X1, and the value head toward the search's value (MuZero)
#   X6_epg    no imitation: the search's Q as a critic, an expected policy gradient at searched decisions (EPG / Muesli)
#   X7_rkl    reverse KL(pi || target), mode-seeking (MMD / R-NaD-style)
# The checks first (pull, rebuild, the leak checks incl. determinization's), as run_v2_forks.sh. Resumable.
set -euo pipefail
cd "$(dirname "$0")/.."
export BASE=${BASE:-/root/work/v2run_b/ema_8300.pt}
export WORK=${WORK:-/root/work/forks_v3}
export VARIANTS=${VARIANTS:-"control X1_kl X2_kl2 X3_act X4_decay X5_value X6_epg X7_rkl"}
export ITERATIONS=${ITERATIONS:-250}
# (v2b's recipe from its weights: the schedules where v2b's were, ~ iteration 513; its value head is trained)
export BASE_FLAGS=${BASE_FLAGS:-"--games 4096 --turns 16 --chunk 16 --batch-chunks 512 --accum 3 --lr-scale 0.5 --adv-cap-quantile 0.95 --adv-rescale rms --start-iteration 513 --value-warmup 0 --value-all --share-a 0.7 --magnet-scale 0.5"}
export EXTRA_ARGS="--teams-a selfplay/teams/superpool/gen1ou --teams-b selfplay/data/teams/hl_05_26/gen1ou --eval-games ${EVAL_GAMES:-8000} ${EXTRA_ARGS:-}"
exec selfplay/run_v2_forks.sh "$@"
