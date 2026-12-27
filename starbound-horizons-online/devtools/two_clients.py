"""Open two (or more) desktop clients side by side, each with settings and an account of its own.

    python -m devtools.two_clients                 two windows to play in yourself
    python -m devtools.two_clients --auto          they play the first milestone by themselves
    python -m devtools.two_clients -n 4 --auto     four of them

The service has to be running: ``python -m devtools.stack``.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def answers(url: str) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=2):
            return True
    except OSError:
        return False


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-n", type=int, default=2, help="how many windows")
    p.add_argument("--auto", action="store_true", help="sign up, crew up and fly by script")
    p.add_argument("--server", default="http://127.0.0.1:8600")
    p.add_argument("--mail", help="the mail catcher (found by itself on its usual ports)")
    p.add_argument("--shots", type=Path, help="with --auto: keep pictures of every screen in this folder")
    args = p.parse_args()
    args.mail = args.mail or next((u for u in ("http://127.0.0.1:8625", "http://127.0.0.1:8025") if answers(u)), "http://127.0.0.1:8625")
    if not answers(args.server + "/healthz"):
        sys.exit(f"Nothing answers at {args.server}. Start the service first: python -m devtools.stack")
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    procs, run = [], int(time.time()) % 10**6
    code = Path(tempfile.mkdtemp()) / "code"
    for i in range(args.n):
        place = f"{20 + (i % 2) * 900},{40 + (i // 2) * 500}"
        if args.auto:
            command = ["devtools.desktop_pilot", "--profile", f"auto{i}-{run}", "--email", f"auto{i}-{run}@test.example", "--callsign", f"Auto {i} {run}",
                       "--mail", args.mail, "--code-file", str(code), "--window", "880x495", "--position", place, *(["--lead", str(args.n)] if i == 0 else []),
                       *(["--shots", str(args.shots / str(i))] if args.shots else [])]
        else:
            command = ["starbound_online.client.main", "--profile", f"window{i + 1}", "--window", "880x495"]
        procs.append(subprocess.Popen([sys.executable, "-m", *command, "--server", args.server], cwd=ROOT, env=env))
    sys.exit(max(proc.wait() for proc in procs))


if __name__ == "__main__":
    main()
