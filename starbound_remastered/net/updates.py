"""Updates from a private server (``python -m starbound_server.updates``): the wire format both sides share, and the
game's side of it.

The host gives players a link, ``http://host:port/#key``. The key stays on both computers: each request carries an
HMAC-SHA256 of itself instead, so only people with the link get an answer. The answer to ``/latest`` is signed the same
way, over the request's random nonce too, and names the installer's SHA-256. So without the link nobody on the
way can make the game run a file of theirs, even over plain HTTP. (They could read the traffic: use HTTPS or a VPN where
that matters. And everyone with the link shares the one key: give it only to people you trust.)

Only the standard library, because the server imports this."""

from __future__ import annotations

import hashlib
import hmac
import http.client
import json
import logging
import os
import re
import secrets
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

log = logging.getLogger(__name__)

DEFAULT_PORT = 47611
CLOCK_WINDOW = 3600  # seconds a request stays valid, and so how far apart the two clocks may be
MAX_REPLY = 64 * 1024
MAX_FILE = 4 << 30
TIMEOUT = 30.0
#: The installers: "update" has no HD textures (installed ones stay), "setup" has everything.
INSTALLER = re.compile(r"[A-Za-z0-9_]{1,60}-(\d{1,5}(?:\.\d{1,5}){1,3})-windows-(update|setup)\.exe")


class UpdateError(Exception):
    """Told to the player."""


# Both sides -------------------------------------------------------------------------------------------------
def version_key(version: str) -> tuple[int, ...]:
    """For comparing versions: 1.10 is after 1.9, and 1.10.0 is 1.10."""
    parts = [int(p) for p in version.split(".")]
    while parts and not parts[-1]:
        parts.pop()
    return tuple(parts)


def _hmac(key: str, *parts: str) -> str:
    return hmac.new(key.encode(), "\n".join(parts).encode(), hashlib.sha256).hexdigest()


def sign_request(key: str, path: str, when: str, nonce: str) -> str:
    return _hmac(key, "request", path, when, nonce)


def sign_reply(key: str, nonce: str, body: str) -> str:
    return _hmac(key, "reply", nonce, body)


# The game's side --------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Release:
    version: str
    file: str
    size: int
    sha256: str
    notes: str = ""


def parse_link(link: str) -> tuple[str, str]:
    """The server's address and the key in an update link."""
    link = link.strip()
    try:
        parts = urlsplit(link)
        good = parts.scheme in ("http", "https") and parts.hostname and (parts.port or 1) and not parts.query
    except ValueError:
        good = False
    if not good:
        raise UpdateError("that is not an update link (it looks like http://address:47611/#key)")
    if len(parts.fragment) < 16:
        raise UpdateError("the link has no key: copy all of it, with the part after #")
    return f"{parts.scheme}://{parts.netloc}{parts.path.rstrip('/')}", parts.fragment


def _open(link: str, path: str) -> tuple[Any, str, str]:
    base, key = parse_link(link)
    when, nonce = str(int(time.time())), secrets.token_hex(16)
    request = urllib.request.Request(base + path, headers={
        "User-Agent": "StarboundHorizons", "X-Time": when, "X-Nonce": nonce,
        "X-Auth": sign_request(key, path, when, nonce)})
    try:
        return urllib.request.urlopen(request, timeout=TIMEOUT), key, nonce
    except urllib.error.HTTPError as error:
        error.close()
        raise UpdateError({401: "the server doesn't accept this link: ask its host for the current one",
                           408: "this computer's clock and the server's differ by over an hour",
                           404: "the server has no version for Windows yet",
                           503: "the server is busy: try again in a while"}.get(
                               error.code, f"the server answered with error {error.code}")) from error
    except (OSError, http.client.HTTPException, ValueError) as error:
        raise UpdateError("the update server can't be reached") from error


def fetch_latest(link: str) -> Release:
    response, key, nonce = _open(link, "/latest")
    try:
        with response:
            body = response.read(MAX_REPLY + 1).decode("utf-8")
            signature = response.headers.get("X-Signature", "")
    except (OSError, http.client.HTTPException, ValueError) as error:
        raise UpdateError("the update server's answer was cut off") from error
    if not hmac.compare_digest(signature.encode(), sign_reply(key, nonce, body).encode()):
        raise UpdateError("the answer isn't from the server the link belongs to")
    try:
        d = json.loads(body)
        release = Release(str(d["version"]), str(d["file"]), int(d["size"]), str(d["sha256"]), str(d["notes"])[:2000])
        name = INSTALLER.fullmatch(release.file)
        if name is None or name[1] != release.version or not 0 < release.size <= MAX_FILE:
            raise ValueError(release)
    except (ValueError, KeyError, TypeError) as error:
        raise UpdateError("the server's answer makes no sense to this version of the game") from error
    return release


def installed_by_setup() -> bool:
    """Whether this is the installed Windows game, which an installer can update (not the zip, nor the source)."""
    return (sys.platform == "win32" and bool(getattr(sys, "frozen", False))
            and (Path(sys.executable).parent / "unins000.exe").exists())


class Updater:
    """Checks and downloads in the background; the screens read its fields."""

    def __init__(self, folder: Path, current: str) -> None:
        self.folder, self.current = folder, current
        #: "idle", "checking", "current", "available", "downloading", "ready" or "failed"
        self.state = "idle"
        self.error = ""
        self.release: Release | None = None
        self.done = 0  # bytes downloaded
        self.can_install = installed_by_setup()
        self._link = ""
        self._job = 0  # a newer job, or cancel(), makes older ones stop
        self._lock = threading.Lock()

    @property
    def busy(self) -> bool:
        return self.state in ("checking", "downloading")

    @property
    def available(self) -> bool:
        return self.release is not None and self.state in ("available", "downloading", "ready")

    @property
    def installer(self) -> Path:
        assert self.release is not None
        return self.folder / self.release.file

    def _start(self, state: str, work: Any) -> None:
        with self._lock:
            self._job += 1
            job = self._job
            self.state, self.error, self.done = state, "", 0

        def run() -> None:
            try:
                work(job)
            except UpdateError as error:
                self._finish(job, "failed", str(error))
            except OSError as error:
                log.warning("Update failed", exc_info=True)
                self._finish(job, "failed", f"the update couldn't be stored ({error.strerror or type(error).__name__})")
            except Exception as error:  # noqa: BLE001 - never leave the screen waiting
                log.exception("Update failed")
                self._finish(job, "failed", f"something went wrong ({type(error).__name__})")

        threading.Thread(target=run, name="updates", daemon=True).start()

    def _finish(self, job: int, state: str, error: str = "", release: Release | None = None) -> None:
        with self._lock:
            if job != self._job:
                return
            self.state, self.error = state, error
            if release is not None:
                self.release = release
        log.info("Updates: %s%s", state, f" ({error})" if error else f" {release.version}" if release else "")

    def stop_download(self) -> None:
        with self._lock:
            if self.state == "downloading":
                self._job += 1
                self.state = "available"

    def cancel(self) -> None:
        """Forget it all."""
        with self._lock:
            self._job += 1
            self.state, self.error, self.release = "idle", "", None

    def check(self, link: str) -> None:
        self.release, self._link = None, link

        def work(job: int) -> None:
            release = fetch_latest(link)
            newer = version_key(release.version) > version_key(self.current)
            self._finish(job, "available" if newer else "current", release=release)

        self._start("checking", work)

    def download(self) -> None:
        release = self.release
        if release is None or self.busy:
            return
        link = self._link

        def work(job: int) -> None:
            self.folder.mkdir(parents=True, exist_ok=True)
            for old in self.folder.iterdir():  # earlier updates
                if INSTALLER.fullmatch(old.name.removesuffix(".part")):
                    old.unlink(missing_ok=True)
            part = self.folder / (release.file + ".part")
            digest = hashlib.sha256()
            done = 0
            response, _, _ = _open(link, "/files/" + release.file)
            with response, open(part, "wb") as out:
                while job == self._job:
                    try:
                        chunk = response.read(1 << 18)
                    except (OSError, http.client.HTTPException) as error:
                        raise UpdateError("the download was cut off: try again") from error
                    if not chunk:
                        break
                    done += len(chunk)
                    if done > release.size:
                        break
                    out.write(chunk)
                    digest.update(chunk)
                    self.done = done
            if job != self._job:
                part.unlink(missing_ok=True)
                return
            if done != release.size or not hmac.compare_digest(digest.hexdigest(), release.sha256):
                part.unlink(missing_ok=True)
                raise UpdateError("the download arrived incomplete or changed: check for updates again")
            os.replace(part, self.folder / release.file)
            self._finish(job, "ready")

        self._start("downloading", work)

    def start_installer(self) -> None:
        """Start the downloaded installer; the game must then quit. It waits for that, updates the game and starts it."""
        if self.state != "ready" or not self.can_install:
            raise UpdateError("there is no update to install")
        # The new game must not take this one's unpacked files for its own.
        env = {k: v for k, v in os.environ.items() if not k.startswith("_PYI")} | {"PYINSTALLER_RESET_ENVIRONMENT": "1"}
        try:
            subprocess.Popen([str(self.installer), "/SILENT", "/NORESTART", "/relaunch=1"], env=env, cwd=self.folder,
                             close_fds=True)
        except OSError as error:
            raise UpdateError(f"the installer didn't start ({error.strerror or type(error).__name__})") from error
        log.info("Installing %s", self.installer.name)
