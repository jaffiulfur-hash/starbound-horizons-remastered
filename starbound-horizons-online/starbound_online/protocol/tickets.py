"""Match tickets: short-lived signed passes. A pilot gets one per audience, so the one shown to a peer opens nothing else."""

from __future__ import annotations

import time
from dataclasses import dataclass

import jwt
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from .wire import ProtocolError

PEER, WORKER, PROBE = "sho-peer", "sho-worker", "sho-probe"
ISSUER = "sho-backend"
TICKET_SECONDS = 90


@dataclass(frozen=True)
class Ticket:
    account: str
    match: str
    slot: int
    role: str  # "host", "peer" or "pilot"
    build: str
    roster: str  # config_digest of the match
    generation: int
    expires: int


def new_private_key() -> str:
    return Ed25519PrivateKey.generate().private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()).decode()


def public_key(private_pem: str) -> str:
    key = serialization.load_pem_private_key(private_pem.encode(), None)
    return key.public_key().public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo).decode()


def issue(private_pem: str, audience: str, *, account: str, match: str, slot: int, role: str, build: str, roster: str,
          generation: int, seconds: int = TICKET_SECONDS) -> str:
    now = int(time.time())
    return jwt.encode({"iss": ISSUER, "aud": audience, "sub": account, "mid": match, "slot": slot, "role": role, "bld": build,
                       "ros": roster, "gen": generation, "iat": now, "exp": now + seconds}, private_pem, algorithm="EdDSA")


def verify(public_pem: str, audience: str, token: str) -> Ticket:
    if not isinstance(token, str) or len(token) > 2048:
        raise ProtocolError("bad ticket")
    try:
        c = jwt.decode(token, public_pem, algorithms=["EdDSA"], audience=audience, issuer=ISSUER,
                       options={"require": ["exp", "sub", "mid", "slot", "role", "bld", "ros", "gen"]})
        return Ticket(str(c["sub"]), str(c["mid"]), int(c["slot"]), str(c["role"]), str(c["bld"]), str(c["ros"]),
                      int(c["gen"]), int(c["exp"]))
    except jwt.ExpiredSignatureError as error:
        raise ProtocolError("ticket expired") from error
    except (jwt.PyJWTError, KeyError, TypeError, ValueError) as error:
        raise ProtocolError("ticket refused") from error


def issue_probe(private_pem: str, account: str, region: str) -> str:
    now = int(time.time())
    return jwt.encode({"iss": ISSUER, "aud": PROBE, "sub": account, "reg": region, "iat": now, "exp": now + 120}, private_pem,
                      algorithm="EdDSA")


def verify_probe(public_pem: str, token: str, region: str) -> bool:
    try:
        return jwt.decode(token, public_pem, algorithms=["EdDSA"], audience=PROBE, issuer=ISSUER)["reg"] == region
    except (jwt.PyJWTError, KeyError):
        return False
