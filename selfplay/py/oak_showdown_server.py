#!/usr/bin/env python3
"""Local HTTP/JSON inference server connecting the Showdown browser extension to the 19.5M OakRby5Model.

Zero third-party web framework dependencies (uses Python stdlib ThreadingHTTPServer + PyTorch).

Usage:
    python3 selfplay/py/oak_showdown_server.py \
        --ckpt /path/to/ema_4400.pt \
        --host 127.0.0.1 --port 8765
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from oak_showdown_adapter import DEFAULT_TABLES_DIR, OakShowdownAdapter  # noqa: E402


def _allowed_cors_origin(origin: str | None) -> str | None:
    if not origin:
        return None
    o = origin.strip()
    try:
        p = urlparse(o)
    except ValueError:
        return None
    if p.path or p.params or p.query or p.fragment or p.username or p.password:
        return None
    scheme = (p.scheme or "").lower()
    host = (p.hostname or "").lower()
    if scheme in ("chrome-extension", "moz-extension"):
        return o if p.netloc else None
    if scheme == "http" and host in ("127.0.0.1", "localhost"):
        return o
    if scheme in ("http", "https") and (host == "play.pokemonshowdown.com" or host.endswith(".psim.us")):
        return o
    return None


def make_handler(adapter: OakShowdownAdapter, lock: threading.Lock):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args) -> None:
            # Concise server logging
            sys.stderr.write(f"[oak-server] {self.address_string()} - {fmt % args}\n")

        def _send_cors_headers(self) -> None:
            allow = _allowed_cors_origin(self.headers.get("Origin"))
            if allow:
                self.send_header("Access-Control-Allow-Origin", allow)
                self.send_header("Vary", "Origin")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")

        def _send_json(self, code: int, payload: dict) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self._send_cors_headers()
            self.end_headers()
            self.wfile.write(raw)

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self._send_cors_headers()
            self.end_headers()

        def do_GET(self) -> None:
            if self.path.rstrip("/") in ("", "/health"):
                self._send_json(200, {
                    "status": "ok",
                    "arch": adapter.arch,
                    "params": adapter.n_params,
                    "hist_gru_d": adapter.hist_d,
                    "has_q": adapter.has_q,
                    "device": str(adapter.device),
                    "ckpt": Path(adapter.ckpt_path).name,
                    "temperature": adapter.temperature,
                    "min_prob": adapter.min_prob,
                })
                return
            self._send_json(404, {"status": "error", "message": f"Unknown route: {self.path}"})

        def do_POST(self) -> None:
            try:
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length) if length > 0 else b"{}"
                data = json.loads(body.decode("utf-8"))
            except Exception as e:
                self._send_json(400, {"status": "error", "message": f"Invalid JSON: {e}"})
                return
            if not isinstance(data, dict):
                self._send_json(400, {"status": "error", "message": "JSON body must be an object"})
                return

            route = self.path.rstrip("/")
            if route == "/reset":
                try:
                    with lock:
                        adapter.reset_battle(data.get("battle_id"))
                    self._send_json(200, {"status": "ok"})
                except Exception as e:
                    traceback.print_exc()
                    self._send_json(500, {"status": "error", "message": f"{type(e).__name__}: {e}"})
                return

            if route == "/predict":
                try:
                    battle_id = str(data.get("battle_id") or "default")
                    log_lines = data.get("log") or []
                    if isinstance(log_lines, str):
                        log_lines = log_lines.splitlines()
                    request = data.get("request")
                    side = data.get("side")
                    live_battle = data.get("live_battle")
                    with lock:
                        res = adapter.predict(
                            battle_id=battle_id,
                            log_lines=log_lines,
                            request=request,
                            side=side,
                            live_battle=live_battle,
                        )
                    if res.get("status") == "ok":
                        ss = res.get("state_summary") or {}
                        own_s = f"{ss.get('own_active') or '?'}({ss.get('own_hp_pct', 0)}%{(' ' + ss['own_status'].upper()) if ss.get('own_status') else ''})"
                        opp_s = f"{ss.get('opp_active') or '???'}({ss.get('opp_hp_pct', 0)}%{(' ' + ss['opp_status'].upper()) if ss.get('opp_status') else ''})"
                        pol = res.get("policy") or [{}]
                        chosen = next((r for r in pol if r.get("chosen")), pol[0])
                        top_s = f"{res.get('label', '?')} {chosen.get('prob', 0.0)*100:.1f}% (sp={chosen.get('sample_prob', chosen.get('prob', 0.0))*100:.0f}%)"
                        warn_s = f" WARN={ss['warning']}" if ss.get("warning") else ""
                        sys.stderr.write(
                            f"[oak-pred] {battle_id} T{res.get('turn', 0)} log={ss.get('log_lines', 0)} "
                            f"{own_s} vs {opp_s} | own_st={ss.get('own_statuses')} opp_st={ss.get('opp_statuses')} "
                            f"-> {top_s} | W={res.get('win_prob', 0.5)*100:.1f}% ({res.get('latency_ms', 0)}ms){warn_s}\n"
                        )
                    self._send_json(200, res)
                except Exception as e:
                    traceback.print_exc()
                    self._send_json(500, {"status": "error", "message": f"{type(e).__name__}: {e}"})
                return

            self._send_json(404, {"status": "error", "message": f"Unknown route: {self.path}"})

    return Handler


def create_server(
    ckpt: str | Path,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    device: str | None = None,
    tables_dir: str | Path = DEFAULT_TABLES_DIR,
    temperature: float = 1.0,
    min_prob: float = 0.1,
) -> tuple[ThreadingHTTPServer, OakShowdownAdapter]:
    adapter = OakShowdownAdapter(
        ckpt, device=device, tables_dir=tables_dir, temperature=temperature, min_prob=min_prob,
    )
    lock = threading.Lock()
    httpd = ThreadingHTTPServer((host, port), make_handler(adapter, lock))
    return httpd, adapter


def main() -> None:
    ap = argparse.ArgumentParser(description="Run local HTTP server for the 19.5M OakRby5Model Showdown browser extension")
    ap.add_argument("--ckpt", required=True, help="Path to OakRby5Model checkpoint (e.g. ema_4400.pt or latest.pt)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--device", default=None, help="cuda | mps | cpu (default: auto)")
    ap.add_argument("--tables", default=str(DEFAULT_TABLES_DIR))
    ap.add_argument("--temperature", type=float, default=1.0, help="Policy sampling temperature (0 for argmax, default: 1.0)")
    ap.add_argument("--min-prob", type=float, default=0.1, help="Mask out actions with prob < min_prob before sampling (default: 0.1)")
    args = ap.parse_args()

    print(f"Loading checkpoint {args.ckpt}...", flush=True)
    httpd, adapter = create_server(
        args.ckpt, host=args.host, port=args.port, device=args.device, tables_dir=args.tables,
        temperature=args.temperature, min_prob=args.min_prob,
    )
    print(
        f"Oak Showdown Server ready on http://{args.host}:{args.port} | "
        f"{adapter.arch} ({adapter.n_params:,} params, hist_gru_d={adapter.hist_d}, q={adapter.has_q}, "
        f"T={adapter.temperature}, min_p={adapter.min_prob}) on {adapter.device}",
        flush=True,
    )
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Oak Showdown Server.")
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
