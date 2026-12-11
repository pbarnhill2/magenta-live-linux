#!/usr/bin/env python3
"""Launch the local Magenta RealTime 3 browser UI (HTTP + WebSocket on localhost).

Usage:
    MAGENTA_HOME=$PWD/home .venv/bin/python scripts/web_app.py
    # Then open http://127.0.0.1:8765 (opens automatically unless --no-browser).
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import threading
import time
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

if (ROOT / "home").exists():
    os.environ.setdefault("MAGENTA_HOME", str(ROOT / "home"))

from aiohttp import web

from magenta_live.server import MagentaWebApp


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Local web interface for live Magenta RealTime 3 jamming on Linux."
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765).")
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not automatically open the browser.",
    )
    parser.add_argument(
        "--no-model",
        action="store_true",
        help="Start UI in mock mode without loading MRT3 onto the GPU (for UI testing).",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")

    if args.host not in ("127.0.0.1", "localhost", "::1"):
        parser.error(
            "Only loopback hosts (127.0.0.1, localhost, ::1) are supported because this local server "
            "exposes live microphone capture without authentication."
        )

    url_host = f"[{args.host}]" if ":" in args.host else args.host
    url = f"http://{url_host}:{args.port}"
    print(f"\nMagenta RT 3 Live UI -> {url}\n", flush=True)

    if not args.no_browser:
        def _open():
            time.sleep(0.8)
            webbrowser.open(url)
        threading.Thread(target=_open, daemon=True).start()

    webapp = MagentaWebApp(load_model=not args.no_model, bind_port=args.port)
    web.run_app(webapp.create_app(), host=args.host, port=args.port, print=None)


if __name__ == "__main__":
    main()
