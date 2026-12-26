"""A private update server for the game: gives players the newest Windows installer in a folder.

    python -m starbound_server.updates                    # serve ~/StarboundUpdates and print the players' link
    python -m starbound_server.updates --address play.example.org
    python -m starbound_server.updates --new-key          # the old link stops working

Put ``StarboundHorizonsRemastered-<version>-windows-update.exe`` (or ``-setup.exe``) in the folder; no restart is needed.
A text file with the same name but ending in ``.txt`` has the notes players see. Only the installer with the highest
version is ever sent, and only to games that have the link (``starbound_remastered.net.updates`` explains how)."""

from __future__ import annotations

import argparse
import hashlib
import hmac
import ipaddress
import json
import logging
import re
import secrets
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from starbound_remastered.net.updates import (
    CLOCK_WINDOW, DEFAULT_PORT, INSTALLER, Release, sign_reply, sign_request, version_key)

log = logging.getLogger("starbound_server.updates")

MAX_CONNECTIONS = 32
KEY_FILE = "key.txt"


def load_key(folder: Path, new: bool = False) -> str:
    path = folder / KEY_FILE
    if not new and path.exists():
        key = path.read_text(encoding="utf-8").strip()
        if not re.fullmatch(r"[A-Za-z0-9_-]{16,200}", key):
            raise SystemExit(f"{path} holds no usable key; --new-key makes one")
        return key
    key = secrets.token_urlsafe(24)
    path.touch(mode=0o600)
    path.write_text(key + "\n", encoding="utf-8")
    return key


class Library:
    """The installers in the folder."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self._hashes: dict[str, tuple[tuple[int, int], str]] = {}
        self._lock = threading.Lock()

    def latest(self) -> Release | None:
        found = [(version_key(m[1]), m[2] == "update", path, m[1]) for path in self.folder.iterdir()
                 if (m := INSTALLER.fullmatch(path.name)) and path.is_file()]
        if not found:
            return None
        _, _, path, version = max(found, key=lambda f: f[:2])
        stat = path.stat()
        stamp = (stat.st_size, stat.st_mtime_ns)
        with self._lock:
            if self._hashes.get(path.name, (None,))[0] != stamp:
                with open(path, "rb") as file:
                    digest = hashlib.file_digest(file, "sha256").hexdigest() if hasattr(hashlib, "file_digest") \
                        else _digest(file)
                self._hashes = {path.name: (stamp, digest)}
                log.info("Version %s: %s, %.0f MB", version, path.name, stat.st_size / 1e6)
            digest = self._hashes[path.name][1]
        notes = path.with_suffix(".txt")
        text = notes.read_text(encoding="utf-8-sig", errors="replace").strip()[:2000] if notes.is_file() else ""
        return Release(version, path.name, stat.st_size, digest, text)


def _digest(file) -> str:  # type: ignore[no-untyped-def]  # Python 3.10
    digest = hashlib.sha256()
    while chunk := file.read(1 << 20):
        digest.update(chunk)
    return digest.hexdigest()


class Handler(BaseHTTPRequestHandler):
    server: "UpdateServer"
    server_version, sys_version = "Starbound", ""
    timeout = 30  # seconds a silent connection is kept

    def do_GET(self) -> None:
        if not self.server.slots.acquire(blocking=False):
            return self._refuse(503)
        try:
            self._answer()
        except (ConnectionError, TimeoutError):
            log.info("%s went away", self.client_address[0])
        except OSError:
            log.exception("Can't answer %s", self.client_address[0])
            self.close_connection = True
        finally:
            self.server.slots.release()

    def _answer(self) -> None:
        when, nonce = self.headers.get("X-Time", ""), self.headers.get("X-Nonce", "")
        # Behind a reverse proxy the players' link may have a path that the proxy takes off; the signed path has none.
        good = sign_request(self.server.key, self.path, when, nonce)
        if not hmac.compare_digest(self.headers.get("X-Auth", "").encode(), good.encode()):
            return self._refuse(401)
        if not when.isascii() or not when.isdigit() or abs(time.time() - int(when)) > CLOCK_WINDOW:
            return self._refuse(408)
        release = self.server.library.latest()
        if release is None:
            return self._refuse(404)
        if self.path == "/latest":
            body = json.dumps(vars(release))
            data = body.encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("X-Signature", sign_reply(self.server.key, nonce, body))
            self.end_headers()
            self.wfile.write(data)
        elif self.path == "/files/" + release.file:
            with open(self.server.library.folder / release.file, "rb") as file:
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(release.size))
                self.end_headers()
                left = release.size
                while left and (chunk := file.read(min(left, 1 << 18))):
                    self.wfile.write(chunk)
                    left -= len(chunk)
            log.info("%s has version %s", self.client_address[0], release.version)
        else:
            self._refuse(404)

    def _refuse(self, code: int) -> None:
        self.send_response(code)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def log_message(self, format: str, *args: object) -> None:
        log.info("%s %s", self.client_address[0], format % args)


class UpdateServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, host: str, port: int, folder: Path, key: str) -> None:
        self.key, self.library = key, Library(folder)
        self.slots = threading.BoundedSemaphore(MAX_CONNECTIONS)
        super().__init__((host, port), Handler)


def own_address() -> str:
    """This computer's address on its network (nothing is sent)."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("192.0.2.1", 9))
            return s.getsockname()[0]
        except OSError:
            return "127.0.0.1"


def make_link(address: str, port: int, key: str) -> str:
    """The players' link. ``address``: a host, host:port, or a whole http(s) address in front of this server."""
    address = address.rstrip("/")
    if "://" not in address:
        try:
            if ipaddress.ip_address(address.strip("[]")).version == 6:
                address = f"[{address.strip('[]')}]:{port}"
        except ValueError:
            pass
        if not re.search(r":\d+$", address):
            address += f":{port}"
        address = "http://" + address
    return f"{address}/#{key}"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m starbound_server.updates", description="Private update server.")
    p.add_argument("--folder", type=Path, default=Path.home() / "StarboundUpdates", help="where the installers are")
    p.add_argument("--host", default="0.0.0.0", help="address to listen on (127.0.0.1: only this computer)")
    p.add_argument("--port", type=int, default=DEFAULT_PORT)
    p.add_argument("--address", help="address for the players' link, if it isn't this computer's own: a name, "
                                     "host:port, or https://...")
    p.add_argument("--new-key", action="store_true", help="make a new key: the old link stops working")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    args.folder.mkdir(parents=True, exist_ok=True)
    key = load_key(args.folder, args.new_key)
    try:
        server = UpdateServer(args.host, args.port, args.folder, key)
    except (OSError, OverflowError) as error:
        print(f"Can't listen on {args.host}:{args.port}: {error}")
        return 1
    local = args.host in ("127.0.0.1", "localhost")
    print(f"Update folder: {args.folder}\n\nThe players' link (Settings > Updates in the game). Only give it to people "
          f"you trust:\n\n  {make_link(args.address or ('127.0.0.1' if local else own_address()), args.port, key)}\n",
          flush=True)
    with server:
        if server.library.latest() is None:
            log.info("No installer in the folder yet: put a ...-windows-update.exe there")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
