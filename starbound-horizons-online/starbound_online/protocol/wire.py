"""What goes over a game connection: framing, limits and validation. See docs/protocol.md.

Two lanes. *Reliable* messages arrive in order; *transient* ones may be lost, and stale ones are thrown away. Every message
is a msgpack array that starts with its kind and the host generation. Anything malformed raises ``ProtocolError``: the
caller drops it and counts it against the sender.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any

import msgpack

from ..simulation.ships import AIM_STEPS, ALLOWED_BUTTONS, Input

PROTOCOL_VERSION = 1
MAX_TRANSIENT = 1200  # bytes: fits one datagram on any ordinary path
MAX_RELIABLE = 48 * 1024
MAX_INPUTS = 12  # ticks in one input message (the newest, and the ones before in case a packet went missing)
MAX_TICK = 30 * 60 * 60

# transient
INPUT, SNAPSHOT, PING, PONG = 1, 2, 3, 4
# reliable
HELLO, WELCOME, EVENTS, CHECKPOINT, RESULT, PAUSE, RESUME, BYE, BEGIN = 10, 11, 12, 13, 14, 15, 16, 17, 18
TRANSIENT = {INPUT, SNAPSHOT, PING, PONG}
KINDS = TRANSIENT | {HELLO, WELCOME, EVENTS, CHECKPOINT, RESULT, PAUSE, RESUME, BYE, BEGIN}


class ProtocolError(ValueError):
    pass


def encode(kind: int, gen: int, *body: Any) -> bytes:
    data = msgpack.packb([kind, gen, *body])
    limit = MAX_TRANSIENT if kind in TRANSIENT else MAX_RELIABLE
    if len(data) > limit:
        raise ProtocolError(f"message {kind} is {len(data)} bytes; the limit is {limit}")
    return data


def decode(data: bytes | str) -> list:
    """``[kind, generation, *body]``."""
    if not isinstance(data, bytes) or not 0 < len(data) <= MAX_RELIABLE:
        raise ProtocolError("bad frame")
    try:
        message = msgpack.unpackb(data, strict_map_key=False)
    except Exception as error:  # msgpack raises several kinds, some of them bare ValueErrors
        raise ProtocolError("not msgpack") from error
    if (not isinstance(message, list) or len(message) < 2 or type(message[0]) is not int or message[0] not in KINDS
            or type(message[1]) is not int or not 0 <= message[1] < 1000):
        raise ProtocolError("bad header")
    if message[0] in TRANSIENT and len(data) > MAX_TRANSIENT:
        raise ProtocolError("transient message too large")
    return message


def encode_inputs(gen: int, first_tick: int, inputs: list[Input]) -> bytes:
    flat: list[int] = []
    for buttons, aim in inputs[-MAX_INPUTS:]:
        flat += (buttons, aim)
    return encode(INPUT, gen, first_tick, flat)


def check_inputs(message: list) -> tuple[int, list[Input]]:
    """``(first tick, inputs)`` from an INPUT message, every value checked."""
    if len(message) != 4:
        raise ProtocolError("bad input message")
    first, flat = message[2], message[3]
    if type(first) is not int or not 0 < first < MAX_TICK or not isinstance(flat, list):
        raise ProtocolError("bad input tick")
    if not flat or len(flat) % 2 or len(flat) > 2 * MAX_INPUTS:
        raise ProtocolError("bad input count")
    out = []
    for i in range(0, len(flat), 2):
        buttons, aim = flat[i], flat[i + 1]
        if type(buttons) is not int or type(aim) is not int or buttons & ~ALLOWED_BUTTONS or buttons < 0 or not 0 <= aim < AIM_STEPS:
            raise ProtocolError("input out of range")
        out.append((buttons, aim))
    return first, out


def check_number(value: Any, lo: float, hi: float) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or not lo <= value <= hi:
        raise ProtocolError("number out of range")
    return value


def config_digest(config: dict) -> str:
    """Binds a ticket to the exact match: preset, seed, roster and loadouts."""
    return hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:32]
