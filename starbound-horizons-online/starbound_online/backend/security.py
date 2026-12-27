"""Passwords, tokens, rate limits, and who is asking."""

from __future__ import annotations

import hashlib
import secrets
import time
import uuid
from collections import defaultdict
from dataclasses import dataclass
from datetime import timedelta
from functools import lru_cache
from pathlib import Path

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError
from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from ..protocol import tickets
from . import db
from .config import settings
from .errors import Refused

hasher = PasswordHasher()  # Argon2id, at the library's current recommended cost
_NOBODY = hasher.hash(secrets.token_hex())
ALPHABET = "ABCDEFGHJKMNPQRSTUVWXYZ23456789"  # nothing that looks like something else


def digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def new_code(length: int = 8) -> str:
    return "".join(secrets.choice(ALPHABET) for _ in range(length))


def password_ok(stored: str | None, given: str) -> bool:
    """Takes as long whether or not the account exists."""
    try:
        return hasher.verify(stored or _NOBODY, given) and stored is not None
    except (VerificationError, InvalidHashError):
        return False


def access_token(account: uuid.UUID, session: uuid.UUID) -> str:
    t = int(time.time())
    return jwt.encode({"sub": str(account), "sid": str(session), "iat": t, "exp": t + settings().access_minutes * 60, "aud": "sho-api"},
                      settings().token_secret, algorithm="HS256")


@lru_cache
def ticket_key() -> str:
    return Path(settings().ticket_key_file).read_text(encoding="utf-8")


@lru_cache
def ticket_public() -> str:
    return tickets.public_key(ticket_key())


@dataclass(frozen=True)
class Caller:
    account: db.Account
    session: uuid.UUID

    @property
    def id(self) -> uuid.UUID:
        return self.account.id


async def identify(token: str) -> Caller:
    """Who an access token belongs to. The session is looked up each time, so signing out counts at once."""
    try:
        claims = jwt.decode(token, settings().token_secret, algorithms=["HS256"], audience="sho-api")
        session_id = uuid.UUID(claims["sid"])
    except (jwt.PyJWTError, KeyError, ValueError) as error:
        raise Refused(401, "signed_out", "Please sign in again.") from error
    async with db.tx() as s:
        session = await s.get(db.AuthSession, session_id)
        account = await s.get(db.Account, session.account_id) if session is not None else None
    if session is None or account is None or session.revoked_at or session.expires_at < db.now() or account.disabled_at:
        raise Refused(401, "signed_out", "Please sign in again.")
    return Caller(account, session_id)


_bearer = HTTPBearer(auto_error=False)


async def caller(credentials: HTTPAuthorizationCredentials | None = Depends(_bearer)) -> Caller:
    if credentials is None:
        raise Refused(401, "signed_out", "Please sign in.")
    return await identify(credentials.credentials)


async def verified(who: Caller = Depends(caller)) -> Caller:
    if who.account.verified_at is None:
        raise Refused(403, "unverified", "Confirm your email address first: the code is in the mail we sent.")
    return who


async def admin(who: Caller = Depends(caller)) -> Caller:
    if who.account.role != "admin":
        raise Refused(404, "not_found", "There is nothing here.")
    return who


async def worker(request: Request) -> None:
    given = request.headers.get("x-worker-secret", "")
    if not secrets.compare_digest(given.encode(), settings().worker_secret.encode()):
        raise Refused(403, "forbidden", "Workers only.")


# --- rate limits (in this process: see docs/architecture.md for running several) ---
_buckets: dict[str, tuple[float, float]] = defaultdict(lambda: (0.0, 0.0))


def limit(key: str, amount: int, seconds: float) -> None:
    """Allow ``amount`` calls each ``seconds``, spread out; refuse with 429 past that."""
    if not settings().rate_limits:
        return
    t = time.monotonic()
    if len(_buckets) > 50_000:
        for old in [k for k, (_, at) in _buckets.items() if t - at > 3600]:
            del _buckets[old]
    used, at = _buckets[key]
    used = max(0.0, used - (t - at) * amount / seconds)
    if used + 1 > amount:
        raise Refused(429, "slow_down", "Too many tries. Wait a little, then try again.", retry_after=round(seconds / amount) + 1)
    _buckets[key] = (used + 1, t)


def address(request: Request) -> str:
    host = request.client.host if request.client else "?"
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded and host in [p.strip() for p in settings().trusted_proxies.split(",") if p.strip()]:
        return forwarded.split(",")[-1].strip()
    return host


def in_days(days: float) -> timedelta:
    return timedelta(days=days)
