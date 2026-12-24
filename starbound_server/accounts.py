"""Pilot accounts: password hashing, the sqlite store and failed-login throttling."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import sqlite3
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

SALT_BYTES = 32
DIGEST_BYTES = 32


# Hashing ------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class HashParams:
    """scrypt cost (n, r, p); PBKDF2-SHA256 iterations where this Python has no scrypt."""

    n: int = 2 ** 14
    r: int = 8
    p: int = 1
    pbkdf2_iterations: int = 600_000


def _has_scrypt() -> bool:
    if not hasattr(hashlib, "scrypt"):
        return False
    try:
        hashlib.scrypt(b"x", salt=b"y", n=2, r=1, p=1, dklen=8)
    except (ValueError, OSError):
        return False
    return True


HAS_SCRYPT = _has_scrypt()


def _derive(password: str, salt: bytes, algo: str) -> bytes:
    kind, *nums = algo.split("$")
    secret = password.encode("utf-8")
    if kind == "scrypt":
        n, r, p = (int(v) for v in nums)
        return hashlib.scrypt(secret, salt=salt, n=n, r=r, p=p, dklen=DIGEST_BYTES,
                              maxmem=max(64 * 1024 * 1024, 256 * n * r))
    if kind == "pbkdf2_sha256":
        return hashlib.pbkdf2_hmac("sha256", secret, salt, int(nums[0]), dklen=DIGEST_BYTES)
    raise ValueError(f"unknown password hash {kind!r}")


def hash_password(password: str, params: HashParams = HashParams()) -> tuple[str, bytes, bytes]:
    """``(algorithm with its parameters, salt, digest)`` for a new password."""
    algo = (f"scrypt${params.n}${params.r}${params.p}" if HAS_SCRYPT
            else f"pbkdf2_sha256${params.pbkdf2_iterations}")
    salt = os.urandom(SALT_BYTES)
    return algo, salt, _derive(password, salt, algo)


def verify_password(password: str, algo: str, salt: bytes, digest: bytes) -> bool:
    try:
        candidate = _derive(password, salt, algo)
    except (ValueError, OverflowError, MemoryError):
        return False
    return hmac.compare_digest(candidate, digest)


# Store --------------------------------------------------------------------------------------------------------
@dataclass
class Account:
    name: str
    algo: str
    salt: bytes
    digest: bytes
    created: float
    last_login: float | None
    save: dict[str, Any] | None


class AccountStore:
    """The ``players`` table. Calls are short; the server runs them on one worker thread."""

    def __init__(self, path: Path | str) -> None:
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=NORMAL")
        self._db.execute(
            "CREATE TABLE IF NOT EXISTS players ("
            " name_key TEXT PRIMARY KEY,"          # lower-case name: names are unique ignoring case
            " name TEXT NOT NULL,"
            " algo TEXT NOT NULL, salt BLOB NOT NULL, hash BLOB NOT NULL,"
            " created REAL NOT NULL, last_login REAL,"
            " save_json TEXT)")
        self._db.commit()

    def get(self, name: str) -> Account | None:
        with self._lock:
            row = self._db.execute(
                "SELECT name, algo, salt, hash, created, last_login, save_json FROM players WHERE name_key = ?",
                (name.lower(),)).fetchone()
        if row is None:
            return None
        save = None
        if row[6]:
            try:
                save = json.loads(row[6])
            except ValueError:
                save = None
        return Account(row[0], row[1], bytes(row[2]), bytes(row[3]), row[4], row[5], save)

    def create(self, name: str, algo: str, salt: bytes, digest: bytes) -> bool:
        """Add a pilot; ``False`` if the name (ignoring case) is taken."""
        now = time.time()
        with self._lock:
            try:
                self._db.execute(
                    "INSERT INTO players (name_key, name, algo, salt, hash, created, last_login)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?)", (name.lower(), name, algo, salt, digest, now, now))
                self._db.commit()
            except sqlite3.IntegrityError:
                self._db.rollback()
                return False
        return True

    def touch_login(self, name: str) -> None:
        with self._lock:
            self._db.execute("UPDATE players SET last_login = ? WHERE name_key = ?", (time.time(), name.lower()))
            self._db.commit()

    def put_save(self, name: str, save_json: str) -> None:
        with self._lock:
            self._db.execute("UPDATE players SET save_json = ? WHERE name_key = ?", (save_json, name.lower()))
            self._db.commit()

    def count(self) -> int:
        with self._lock:
            return int(self._db.execute("SELECT COUNT(*) FROM players").fetchone()[0])

    def close(self) -> None:
        with self._lock:
            self._db.close()


# Throttling ---------------------------------------------------------------------------------------------------
class LoginThrottle:
    """Failed logins counted per address and per name; past a limit each key is locked for a time that
    doubles with every further failure. A successful login clears both counters."""

    def __init__(self, name_limit: int = 5, ip_limit: int = 20, base: float = 30.0, cap: float = 900.0,
                 registrations_per_hour: int = 10, clock: Callable[[], float] = time.monotonic) -> None:
        self.name_limit, self.ip_limit = name_limit, ip_limit
        self.base, self.cap = base, cap
        self.registrations_per_hour = registrations_per_hour
        self.clock = clock
        self._fails: dict[str, list[float]] = {}     # key -> [count, locked until, last failure]
        self._registrations: dict[str, deque[float]] = {}

    def blocked(self, ip: str, name: str) -> float:
        """Seconds until this address may try this name again (0: now)."""
        now = self.clock()
        wait = 0.0
        for key in (f"ip:{ip}", f"name:{name.lower()}"):
            entry = self._fails.get(key)
            if entry is not None:
                wait = max(wait, entry[1] - now)
        return wait

    def fail(self, ip: str, name: str) -> None:
        now = self.clock()
        if len(self._fails) > 10_000:
            self._fails = {k: v for k, v in self._fails.items() if now - v[2] < 3600 or v[1] > now}
        for key, limit in ((f"ip:{ip}", self.ip_limit), (f"name:{name.lower()}", self.name_limit)):
            entry = self._fails.setdefault(key, [0, 0.0, now])
            if now - entry[2] > 3600 and entry[1] <= now:
                entry[0] = 0                         # an hour quiet forgives old failures
            entry[0] += 1
            entry[2] = now
            if entry[0] >= limit:
                entry[1] = now + min(self.cap, self.base * 2 ** (entry[0] - limit))

    def success(self, ip: str, name: str) -> None:
        self._fails.pop(f"ip:{ip}", None)
        self._fails.pop(f"name:{name.lower()}", None)

    def allow_register(self, ip: str) -> bool:
        now = self.clock()
        times = self._registrations.setdefault(ip, deque())
        while times and now - times[0] > 3600:
            times.popleft()
        if len(times) >= self.registrations_per_hour:
            return False
        times.append(now)
        return True
