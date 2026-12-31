"""Start the local support Agent website."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import threading
import webbrowser

import uvicorn
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def main() -> int:
    config = yaml.safe_load(
        (PROJECT_ROOT / "config" / "web.yaml").read_text(encoding="utf-8")
    )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default=str(config["host"]))
    parser.add_argument("--port", type=int, default=int(config["port"]))
    parser.add_argument(
        "--open-browser",
        action="store_true",
        help="Open the local website after the server starts.",
    )
    args = parser.parse_args()

    if args.open_browser:
        browser_host = (
            "127.0.0.1" if args.host in {"0.0.0.0", "::"} else args.host
        )
        timer = threading.Timer(
            1.2,
            webbrowser.open,
            args=(f"http://{browser_host}:{args.port}/",),
        )
        timer.daemon = True
        timer.start()

    uvicorn.run(
        "server.app:app",
        host=args.host,
        port=args.port,
        log_level="info",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

