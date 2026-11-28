"""Shared helpers; importing this module does not require torch."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def save_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def trainer_options(repo=None):
    """Read supported argument names/actions without importing or running training."""
    repo = REPO if repo is None else repo
    tree = ast.parse((repo / "selfplay/py/train_selfplay.py").read_text())
    options = {}
    for n in ast.walk(tree):
        if not isinstance(n, ast.Call) or not isinstance(n.func, ast.Attribute) or n.func.attr != "add_argument":
            continue
        flags = [a.value for a in n.args if isinstance(a, ast.Constant) and isinstance(a.value, str) and a.value.startswith("--")]
        if flags:
            action = next((k.value.value for k in n.keywords if k.arg == "action" and isinstance(k.value, ast.Constant)), None)
            options[flags[0][2:].replace("-", "_")] = (flags[0], action)
    return options


def encode_flags(settings, options):
    result = []
    for key, val in settings.items():
        if key not in options or val is None:
            continue
        flag, action = options[key]
        if action == "store_true":
            if val:
                result.append(flag)
        elif action == "store_false":
            if not val:
                result.append(flag)
        elif action == "append":
            for x in val:
                result.extend([flag, str(x)])
        else:
            result.extend([flag, str(val)])
    return result


def arm_settings(base, arm):
    """Freeze the existing cooldown at its current value; keep schedules/Adam state."""
    a = dict(base)
    k, lr_factor = {"control": (1, 1), "batch2": (2, 1), "batch4": (4, 1),
                    "batch4_sqrt": (4, 2), "lr_half": (1, 0.5)}[arm]
    a["accum"] = int(base["accum"]) * k
    a["lr_scale"] = float(base["lr_scale"]) * lr_factor / math.sqrt(k)
    a["ema"] = float(base["ema"]) ** k
    return a


def checkpoint_args(ck, overrides):
    # Only probe fallbacks. Batch sweep requires a full training checkpoint.
    defaults = dict(games=4096, turns=16, chunk=16, batch_chunks=512, accum=3, lr_scale=0.5,
                    ema=0.999, lambda_adv=0.5, lambda_value=0.8, filter_quantile=0.5,
                    filter_min=0.01, adv_cap_quantile=0.95, adv_rescale="rms", value_all=True,
                    value_weight=1.0, clip=0.2, kl_behavior=0.1, grad_clip=0.267,
                    start_iteration=513, magnet_scale=0.5, share_a=0.7, max_turns=1000,
                    tables=str(REPO / "selfplay/data/tables"),
                    teams_a=str(REPO / "selfplay/teams/superpool/gen1ou"),
                    teams_b=str(REPO / "selfplay/data/teams/hl_05_26/gen1ou"), burn_in=0)
    defaults.update(ck.get("args", {}))
    defaults.update({k: v for k, v in overrides.items() if v is not None})
    for key in ("tables", "teams_a", "teams_b"):
        p = Path(defaults[key]).expanduser()
        defaults[key] = str(p if p.is_absolute() else REPO / p)
    return argparse.Namespace(**defaults)


def path_options(p):
    for flag in ("tables", "teams-a", "teams-b"):
        p.add_argument("--" + flag, default=None)
    p.add_argument("--share-a", type=float, default=None)


def validate_paths(a):
    for key in ("tables", "teams_a", "teams_b"):
        if not Path(getattr(a, key)).is_dir():
            raise SystemExit(f"Missing {key}: {getattr(a, key)}; pass --{key.replace('_', '-')} for this machine.")


def jackknife_signal(gram):
    """Off-diagonal U-statistic and delete-one SE. Negative estimates remain negative.

    CI is an approximate t interval across independent collections, NOT a guaranteed
    bound. Near zero this degenerate U-statistic can have poor small-sample coverage.
    """
    n = len(gram)
    if n < 4:
        raise ValueError("at least four independent collections required")
    off = sum(sum(row) for row in gram) - sum(gram[i][i] for i in range(n))
    signal = off / (n * (n - 1))
    loo = [(off - 2 * (sum(gram[i]) - gram[i][i])) / ((n - 1) * (n - 2)) for i in range(n)]
    avg = sum(loo) / n
    se = math.sqrt((n - 1) / n * sum((x - avg) ** 2 for x in loo))
    # Conservative upper t critical from a small table; avoids a scipy dependency.
    tcrit = next(t for df, t in [(30, 2.043), (15, 2.132), (10, 2.229), (7, 2.365),
                               (5, 2.571), (4, 2.777), (3, 3.183)] if n - 1 >= df)
    diag = sum(gram[i][i] for i in range(n)) / n
    variance = max(0.0, diag - signal)
    low, high = signal - tcrit * se, signal + tcrit * se
    cos = [gram[i][j] / math.sqrt(max(gram[i][i] * gram[j][j], 1e-60))
           for i in range(n) for j in range(i)]
    return dict(signal_squared=signal, signal_se=se, approximate_95_interval=[low, high],
                gradient_variance=variance, snr=signal / variance if low > 0 and variance > 0 else None,
                mean_pair_cosine=sum(cos) / len(cos), mean_gradient_squared=diag,
                signal_resolved_heuristic=low > 0)
