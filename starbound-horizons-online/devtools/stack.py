"""The whole service on this machine: mail catcher, TURN relay (if coturn is installed), backend, and a worker for each region.

    python -m devtools.stack            start everything, and keep going until Ctrl+C
    python -m devtools.stack --docker   the database, mail catcher and TURN relay come from infra/docker-compose.yml

Without ``--docker`` a PostgreSQL has to be running already; point SHO_DATABASE_URL at it. Secrets are made up for each run,
except the ticket key, kept in ``.local/``.
"""

from __future__ import annotations

import argparse
import os
import secrets
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATABASE = "postgresql+asyncpg://sho:sho@127.0.0.1:5432/sho"
TURN_SECRET = "local-development-only-turn-secret"  # the same in infra/docker-compose.yml


class Stack:
    """Subprocesses with one shared environment. Tests start several, each with its own ports, database and folder."""

    def __init__(self, folder: Path, database: str = DATABASE, base: int = 8600, extra: dict[str, str] | None = None, turn: bool = True,
                 smtp: int | None = None, own_services: bool = True) -> None:
        self.folder, self.base = folder, base
        folder.mkdir(parents=True, exist_ok=True)
        self.url = f"http://127.0.0.1:{base}"
        self.mail_http = base + 25 if own_services else 8025
        self.turn_port = base + 78 if own_services else 3478
        self.procs: dict[str, subprocess.Popen] = {}
        self.logs: list = []
        self.turn = turn and (not own_services or shutil.which("turnserver") is not None)
        self.own_services = own_services
        key = folder / "ticket-key.pem"
        self.env = {
            **{k: v for k, v in os.environ.items() if not k.startswith("SHO_")}, "PYTHONPATH": str(ROOT), "PYTHONUNBUFFERED": "1",
            "SHO_DATABASE_URL": database, "SHO_TOKEN_SECRET": secrets.token_hex(24), "SHO_WORKER_SECRET": secrets.token_hex(24),
            "SHO_TICKET_KEY_FILE": str(key), "SHO_PORT": str(base), "SHO_BACKEND_URL": self.url,
            "SHO_SMTP_PORT": str(smtp or (base + 26 if own_services else 1025)), "SHO_WORKER_OUTBOX": str(folder / "outbox"),
            "SHO_RATE_LIMITS": "false",  # every pilot here comes from one address; the limits have tests of their own
            "SHO_TURN_SECRET": TURN_SECRET, "SHO_TURN_URLS": f"turn:127.0.0.1:{self.turn_port}?transport=udp" if self.turn else "",
            "SHO_COUNTRIES_FILE": str(self.countries()), **(extra or {})}
        if not key.exists():
            self.run("starbound_online.backend.admin", "make-key", str(key))

    def countries(self) -> Path:
        """The sample countries file with this stack's worker ports."""
        text = (ROOT / "config" / "countries.toml").read_text(encoding="utf-8")
        path = self.folder / "countries.toml"
        path.write_text(text.replace("8701", str(self.base + 1)).replace("8702", str(self.base + 2)), encoding="utf-8")
        return path

    def run(self, module: str, *args: str) -> str:
        return subprocess.run([sys.executable, "-m", module, *args], cwd=ROOT, env=self.env, check=True, capture_output=True, text=True).stdout

    def spawn(self, name: str, *command: str, **env: str) -> None:
        out = open(self.folder / f"{name}.log", "ab")  # noqa: SIM115
        self.logs.append(out)
        self.procs[name] = subprocess.Popen(command, cwd=ROOT, env={**self.env, **env}, stdout=out, stderr=out)

    def start(self) -> Stack:
        self.run("starbound_online.backend.admin", "migrate")
        if self.own_services:
            self.spawn("mail", sys.executable, "-m", "devtools.mailcatcher", "--smtp", self.env["SHO_SMTP_PORT"], "--http", str(self.mail_http))
            self.wait(f"http://127.0.0.1:{self.mail_http}/messages", "mail")
            if self.turn:
                low = 49152 + (self.base % 60) * 200
                self.spawn("turn", "turnserver", "-n", "--log-file=stdout", "--simple-log", f"--listening-port={self.turn_port}", "--listening-ip=127.0.0.1",
                           "--relay-ip=127.0.0.1", "--allow-loopback-peers", "--use-auth-secret", f"--static-auth-secret={TURN_SECRET}", "--realm=sho.local",
                           "--no-tls", "--no-dtls", "--no-cli", f"--min-port={low}", f"--max-port={low + 199}", f"--pidfile={self.folder / 'turn.pid'}",
                           f"--userdb={self.folder / 'turn.db'}")
        self.start_backend()
        self.start_worker("local-a", self.base + 1)
        self.start_worker("sim-b", self.base + 2, delay=60)
        return self

    def start_backend(self) -> None:
        self.spawn("backend", sys.executable, "-m", "starbound_online.backend.main")
        self.wait(self.url + "/healthz", "backend")

    def start_worker(self, region: str, port: int, delay: float = 0) -> None:
        self.spawn(f"worker-{region}", sys.executable, "-m", "starbound_online.worker.main", SHO_WORKER_ID=f"{region}-1", SHO_WORKER_REGION=region,
                   SHO_WORKER_PORT=str(port), SHO_SIMULATED_DELAY_MS=str(delay))
        self.wait(f"http://127.0.0.1:{port}/healthz", f"worker-{region}")

    def wait(self, url: str, name: str, seconds: float = 40) -> None:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            try:
                with urllib.request.urlopen(url, timeout=2):
                    return
            except (urllib.error.URLError, OSError):
                if self.procs[name].poll() is not None:
                    break
                time.sleep(0.15)
        self.stop()
        raise RuntimeError(f"{name} didn't start; its log:\n{(self.folder / f'{name}.log').read_text(encoding='utf-8')[-3000:]}")

    def kill(self, name: str) -> None:
        """Stop one part at once, as a crash would."""
        proc = self.procs.pop(name)
        proc.kill()
        proc.wait()

    def stop(self) -> None:
        for proc in self.procs.values():
            proc.terminate()
        for proc in self.procs.values():
            try:
                proc.wait(6)
            except subprocess.TimeoutExpired:
                proc.kill()
        self.procs.clear()
        for out in self.logs:
            out.close()
        self.logs.clear()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--docker", action="store_true", help="take the database, mail catcher and TURN relay from Docker Compose")
    args = parser.parse_args()
    if args.docker:
        subprocess.run(["docker", "compose", "-f", str(ROOT / "infra" / "docker-compose.yml"), "up", "-d", "--wait", "postgres", "mail", "turn"], check=True)
    stack = Stack(ROOT / ".local", os.environ.get("SHO_DATABASE_URL", DATABASE), own_services=not args.docker)
    stack.start()
    print(f"\nEverything is running. Backend {stack.url}, mail http://127.0.0.1:{stack.mail_http}, logs in {stack.folder}")
    print("TURN relay: " + ("on" if stack.turn else "OFF (coturn isn't installed): matches with strangers can't connect. Use --docker."))
    print("Now start two clients:  python -m devtools.two_clients\nCtrl+C stops everything.", flush=True)
    stopping = False

    def stop(*_: object) -> None:
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    while not stopping:
        time.sleep(0.5)
        for name, proc in stack.procs.items():
            if proc.poll() is not None:
                print(f"{name} stopped by itself; see {stack.folder / (name + '.log')}")
                stopping = True
    stack.stop()


if __name__ == "__main__":
    main()
