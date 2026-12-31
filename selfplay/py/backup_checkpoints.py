#!/usr/bin/env python3
"""Collect useful RBY self-play model weights from /root/work into a single zip in ~/.

Usage:
    python selfplay/py/backup_checkpoints.py
    python selfplay/py/backup_checkpoints.py --dry-run
    python selfplay/py/backup_checkpoints.py --include-resume
    python selfplay/py/backup_checkpoints.py --out ~/my_backup.zip
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import time
import zipfile
from pathlib import Path

import torch

# (dir_name, short_label, rules)
# rules: "swa", "best_ema", "latest_ema", "ema_6900", "resume", "stoch_wm", "swa_or_latest"
KNOWN_RUNS: list[tuple[str, str, tuple[str, ...]]] = [
    ("v14_cooldown", "v14_cooldown", ("swa", "best_ema", "latest_ema", "resume")),
    ("v14_oak_mem", "v14_oak_mem", ("swa", "latest_ema")),
    ("v13_oak_v4_midgame", "v13_v4_midgame", ("swa", "ema_6900", "latest_ema", "resume")),
    ("v13_pure_oak", "v13_pure_oak", ("swa_or_latest",)),
    ("v11", "v11_loxias", ("swa_or_latest",)),
    ("oak_nano_1m", "oak_nano_1m", ("swa", "latest_ema")),
    ("oak_nano_jepa", "oak_nano_jepa", ("stoch_wm", "swa", "latest_ema")),
]


def _ema_iter(path: Path) -> int:
    m = re.match(r"^ema_(\d+)\.pt$", path.name)
    return int(m.group(1)) if m else -1


def _list_emas(rl_dir: Path) -> list[tuple[int, Path]]:
    if not rl_dir.is_dir():
        return []
    out = []
    for p in rl_dir.iterdir():
        it = _ema_iter(p)
        if it >= 0 and p.is_file():
            out.append((it, p))
    out.sort(key=lambda t: t[0])
    return out


def _best_eval_iter(eval_jsonl: Path) -> tuple[int | None, float | None]:
    """Return (iter, top3_mean) for the highest-scoring eval iteration in eval.jsonl."""
    if not eval_jsonl.is_file():
        return None, None
    by_iter: dict[int, list[float]] = {}
    try:
        for line in eval_jsonl.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            opp = str(row.get("opponent", ""))
            if opp not in ("v13p", "v11", "base"):
                continue
            it = int(row.get("iteration", -1))
            sc = float(row.get("score", -1.0))
            if it > 0 and sc >= 0.0:
                by_iter.setdefault(it, []).append(sc)
    except Exception:
        return None, None
    best_it, best_sc = None, -1.0
    for it, vals in by_iter.items():
        if len(vals) >= 4:  # at least 2 of 3 top opponents across T=1/T=0
            mean_sc = sum(vals) / len(vals)
            if mean_sc > best_sc:
                best_sc, best_it = mean_sc, it
    return best_it, (best_sc if best_it is not None else None)


def _inspect_ckpt(path: Path) -> dict:
    """Read lightweight metadata & build a short architecture tag for descriptive naming."""
    info = {"arch": "unknown", "params": 0, "tag": "weights", "iteration": None}
    try:
        ck = torch.load(path, map_location="cpu", weights_only=False)
    except Exception:
        return info
    if not isinstance(ck, dict):
        return info
    cfg = ck.get("cfg") if isinstance(ck.get("cfg"), dict) else {}
    sd = ck.get("ema") or ck.get("model") or {}
    n_params = sum(t.numel() for t in sd.values() if isinstance(t, torch.Tensor)) if isinstance(sd, dict) else 0
    arch = str(cfg.get("arch", "unknown"))
    st = ck.get("state") if isinstance(ck.get("state"), dict) else {}
    it = st.get("iteration") if "iteration" in st else ck.get("iter")

    parts = []
    if arch == "oak_rby5":
        parts.append(f"oak{round(n_params / 1e6)}m" if n_params >= 500_000 else "oak")
        hd = int(cfg.get("hist_gru_d", 0))
        pm = int(cfg.get("post_mem_d", 0))
        if hd > 0:
            parts.append(f"hist{hd}")
        elif pm == 0:
            parts.append("stateless")
        if pm > 0:
            parts.append(f"mem{pm}")
        if not cfg.get("q_head", True):
            parts.append("noq")
    elif arch in ("oak_nano", "oak_perceiver"):
        parts.append(f"{arch}{round(n_params / 1e6)}m" if n_params >= 500_000 else arch)
    elif arch != "unknown":
        parts.append(arch)
        if n_params >= 500_000:
            parts.append(f"{round(n_params / 1e6)}m")
    else:
        parts.append(path.stem)

    info["arch"] = arch
    info["params"] = int(n_params)
    info["tag"] = "_".join(parts)
    info["iteration"] = int(it) if isinstance(it, (int, float)) else None
    info["cfg_summary"] = {
        k: cfg[k]
        for k in ("arch", "d", "layers", "heads", "hist_gru_d", "post_mem_d", "q_head", "status_fnt_fix", "extra_obs_v2")
        if k in cfg
    }
    return info


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_items(work_dir: Path, include_resume: bool) -> tuple[list[dict], list[tuple[Path, str]]]:
    """Return (checkpoint_entries, meta_entries) to archive."""
    seen_real: dict[str, dict] = {}
    entries: list[dict] = []
    meta_files: list[tuple[Path, str]] = []
    known_names = {name for name, _, _ in KNOWN_RUNS}

    def add_ckpt(src: Path, run_label: str, role: str, eval_score: float | None = None) -> None:
        if not src.is_file():
            return
        rp = os.path.realpath(str(src))
        if rp in seen_real:
            # Combine role tag if same file selected for multiple roles (e.g. best + latest)
            if role not in seen_real[rp]["roles"]:
                seen_real[rp]["roles"].append(role)
            if eval_score is not None and seen_real[rp]["top3_mean"] is None:
                seen_real[rp]["top3_mean"] = eval_score
            return
        item = {
            "src": src,
            "run": run_label,
            "roles": [role],
            "top3_mean": eval_score,
            "size": src.stat().st_size,
        }
        seen_real[rp] = item
        entries.append(item)

    def add_meta(run_dir: Path, run_label: str) -> None:
        for rel, dst_name in (("config_used.toml", "config_used.toml"), ("rl/eval.jsonl", "eval.jsonl")):
            p = run_dir / rel
            if p.is_file():
                meta_files.append((p, f"meta/{run_label}/{dst_name}"))

    for dir_name, label, rules in KNOWN_RUNS:
        run_dir = work_dir / dir_name
        if not run_dir.is_dir():
            continue
        rl_dir = run_dir / "rl"
        emas = _list_emas(rl_dir)
        ema_by_it = {it: p for it, p in emas}
        best_it, best_sc = _best_eval_iter(rl_dir / "eval.jsonl")
        before = len(entries)

        for rule in rules:
            if rule == "swa":
                add_ckpt(rl_dir / "swa.pt", label, "swa")
            elif rule == "swa_or_latest":
                if (rl_dir / "swa.pt").is_file():
                    add_ckpt(rl_dir / "swa.pt", label, "swa")
                elif emas:
                    it, p = emas[-1]
                    add_ckpt(p, label, f"latest_ema_iter{it}")
            elif rule == "best_ema" and best_it is not None and best_it in ema_by_it:
                add_ckpt(ema_by_it[best_it], label, f"best_ema_iter{best_it}", eval_score=best_sc)
            elif rule == "latest_ema" and emas:
                it, p = emas[-1]
                sc = best_sc if best_it == it else None
                add_ckpt(p, label, f"latest_ema_iter{it}", eval_score=sc)
            elif rule == "ema_6900":
                add_ckpt(rl_dir / "ema_6900.pt", label, "bench_ema_iter6900")
            elif rule == "resume" and include_resume:
                add_ckpt(rl_dir / "latest.pt", label, "resume_latest")
            elif rule == "stoch_wm":
                add_ckpt(run_dir / "stoch_wm_ctrl.pt", label, "stoch_wm")

        if len(entries) > before:
            add_meta(run_dir, label)

    # Auto-discover any other run directory with rl/swa.pt
    if work_dir.is_dir():
        for d in sorted(work_dir.iterdir()):
            if not d.is_dir() or d.name in known_names:
                continue
            swa = d / "rl" / "swa.pt"
            if swa.is_file():
                add_ckpt(swa, d.name, "swa")
                add_meta(d, d.name)

    # Build final descriptive archive filenames
    used_names: set[str] = set()
    for e in entries:
        info = _inspect_ckpt(e["src"])
        e["info"] = info
        role_str = "_".join(e["roles"])
        # Avoid redundant iter duplication when e.g. best_ema_iter600 + latest_ema_iter600 merge
        m_dup = re.match(r"^best_ema_iter(\d+)_latest_ema_iter\1$", role_str)
        if m_dup:
            role_str = f"best_latest_ema_iter{m_dup.group(1)}"
        base = f"{e['run']}__{info['tag']}__{role_str}.pt"
        name = base
        idx = 2
        while name in used_names:
            name = f"{base[:-3]}_{idx}.pt"
            idx += 1
        used_names.add(name)
        e["arcname"] = name

    return entries, meta_files


def main() -> None:
    ap = argparse.ArgumentParser(description="Bundle useful RBY checkpoints into a single zip in ~/.")
    ap.add_argument("--work-dir", default="/root/work", help="Root work directory (default: /root/work)")
    ap.add_argument("--out", default="", help="Output zip path (default: ~/rby_checkpoints_<timestamp>.zip)")
    ap.add_argument("--include-resume", action="store_true", help="Also include full latest.pt (with optimizer state)")
    ap.add_argument("--compress", action="store_true", help="Use ZIP_DEFLATED (~10%% smaller, uses CPU)")
    ap.add_argument("--dry-run", action="store_true", help="List selected checkpoints and total size without writing")
    args = ap.parse_args()

    work_dir = Path(os.path.expanduser(args.work_dir))
    ts = time.strftime("%Y%m%d_%H%M%S")
    out_path = Path(os.path.expanduser(args.out)) if args.out else (Path.home() / f"rby_checkpoints_{ts}.zip")

    entries, meta_files = collect_items(work_dir, include_resume=args.include_resume)
    if not entries:
        raise SystemExit(f"No checkpoints found under {work_dir}")

    total_bytes = sum(e["size"] for e in entries) + sum(p.stat().st_size for p, _ in meta_files)
    print(f"Found {len(entries)} checkpoints + {len(meta_files)} metadata files ({total_bytes / (1024**2):.1f} MiB):")
    for e in entries:
        sc_str = f"  top3={100*e['top3_mean']:.2f}%" if e["top3_mean"] is not None else ""
        print(f"  {e['size'] / (1024**2):6.1f} MiB  {e['arcname']}{sc_str}")
        print(f"              <- {e['src']}")

    if args.dry_run:
        print(f"\n[dry-run] Would write: {out_path}")
        return

    out_path.parent.mkdir(parents=True, exist_ok=True)
    free_bytes = shutil.disk_usage(out_path.parent).free
    need_bytes = total_bytes + (512 << 20)
    if free_bytes < need_bytes:
        raise SystemExit(
            f"ERROR: low disk space in {out_path.parent}: "
            f"{free_bytes / (1024**3):.2f} GiB free, need >= {need_bytes / (1024**3):.2f} GiB"
        )

    comp = zipfile.ZIP_DEFLATED if args.compress else zipfile.ZIP_STORED
    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    manifest = {
        "created_at": ts,
        "work_dir": str(work_dir),
        "include_resume": bool(args.include_resume),
        "checkpoints": [],
        "meta_files": [arc for _, arc in meta_files],
    }

    try:
        with zipfile.ZipFile(tmp_path, "w", compression=comp, compresslevel=1 if args.compress else None) as zf:
            for e in entries:
                src: Path = e["src"]
                zf.write(src, arcname=e["arcname"])
                manifest["checkpoints"].append(
                    {
                        "archive_name": e["arcname"],
                        "source_path": str(src),
                        "size_bytes": e["size"],
                        "sha256": _sha256(src),
                        "run": e["run"],
                        "roles": e["roles"],
                        "top3_mean": e["top3_mean"],
                        "arch": e["info"]["arch"],
                        "params": e["info"]["params"],
                        "iteration": e["info"]["iteration"],
                        "cfg": e["info"].get("cfg_summary", {}),
                    }
                )
            for p, arc in meta_files:
                zf.write(p, arcname=arc)
            zf.writestr("MANIFEST.json", json.dumps(manifest, indent=2))
        os.replace(tmp_path, out_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

    final_mb = out_path.stat().st_size / (1024**2)
    print(f"\nWrote {out_path} ({final_mb:.1f} MiB)")


if __name__ == "__main__":
    main()
