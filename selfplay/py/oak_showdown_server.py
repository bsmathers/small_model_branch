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

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from oak_showdown_adapter import DEFAULT_TABLES_DIR, OakShowdownAdapter  # noqa: E402


def make_handler(adapter: OakShowdownAdapter, lock: threading.Lock):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args) -> None:
            # Concise server logging
            sys.stderr.write(f"[oak-server] {self.address_string()} - {fmt % args}\n")

        def _send_json(self, code: int, payload: dict) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.end_headers()
            self.wfile.write(raw)

        def do_OPTIONS(self) -> None:
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", "*")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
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

            route = self.path.rstrip("/")
            if route == "/reset":
                with lock:
                    adapter.reset_battle(data.get("battle_id"))
                self._send_json(200, {"status": "ok"})
                return

            if route == "/predict":
                try:
                    battle_id = str(data.get("battle_id") or "default")
                    log_lines = data.get("log") or []
                    if isinstance(log_lines, str):
                        log_lines = log_lines.splitlines()
                    request = data.get("request")
                    side = data.get("side")
                    with lock:
                        res = adapter.predict(
                            battle_id=battle_id,
                            log_lines=log_lines,
                            request=request,
                            side=side,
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
) -> tuple[ThreadingHTTPServer, OakShowdownAdapter]:
    adapter = OakShowdownAdapter(ckpt, device=device, tables_dir=tables_dir)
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
    args = ap.parse_args()

    print(f"Loading checkpoint {args.ckpt}...", flush=True)
    httpd, adapter = create_server(
        args.ckpt, host=args.host, port=args.port, device=args.device, tables_dir=args.tables,
    )
    print(
        f"Oak Showdown Server ready on http://{args.host}:{args.port} | "
        f"{adapter.arch} ({adapter.n_params:,} params, hist_gru_d={adapter.hist_d}, q={adapter.has_q}) on {adapter.device}",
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
