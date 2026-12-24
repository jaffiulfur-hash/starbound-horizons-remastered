"""The multiplayer wire protocol, shared by the game client and the dedicated server (``starbound_server``).

Pure Python, standard library only (no pygame), so the server can import it without the game's
dependencies.

**Framing:** one JSON object per line (UTF-8, ``\\n``-terminated). Every message has a type field ``"t"``.
Lines longer than ``MAX_LINE`` bytes are a protocol error and close the connection.

**Session:**

1. Client -> ``hello {version}``. Server -> ``hello {version, server, motd, seed, galaxy}``, or
   ``error {code: "bad_version"}`` and the connection closes.
2. Client -> ``register {name, password}`` or ``login {name, password}``. Server -> ``welcome {id, name,
   seed, galaxy, save, players}`` (``save`` is the player's stored snapshot or ``null`` for a new
   pilot), or ``error``. Failed logins are throttled per address and per name.
3. In play:
   * Client -> ``state`` about ``STATE_HZ`` times a second: its ship (see :func:`clean_state`).
   * Server -> ``states {ships: [...]}`` at ``STATE_HZ``: other pilots near the receiver (same galaxy,
     within ``INTEREST_SECTORS`` sectors), each ``{id, name, fleet, ...state}``.
   * Server -> ``joined {id, name}`` / ``left {id, name}`` for anyone in the galaxy.
   * ``chat {channel, text, to?}`` both ways (the server adds ``from``). Channels: ``all`` (everyone on
     the server), ``local`` (pilots within ``LOCAL_CHAT_RANGE`` px), ``fleet``, ``whisper`` (``to`` a
     name).
   * Fleets: client -> ``fleet_invite {name}``, ``fleet_accept {from}``, ``fleet_leave {}``; server ->
     ``fleet_invite {from}`` to the invitee and ``fleet {leader, members}`` to every member on change
     (``members`` empty: you are not in a fleet).
   * Client -> ``save {data}``: the player's game snapshot (``core.saves`` format, at most ``MAX_SAVE``
     bytes encoded). Server -> ``saved {}``.
   * ``ping {n}`` / ``pong {n}`` keep-alive and latency; the server drops a client silent for
     ``IDLE_TIMEOUT`` seconds.
   * Client -> ``bye {}`` before closing.
4. Server -> ``error {code, text}`` for refusals; ``fatal`` codes are followed by the server closing.
"""

from __future__ import annotations

import json
import math
import re
from typing import Any

PROTOCOL_VERSION = 2  # 2: real-scale galaxy, positions as a floating-origin cell plus an offset in it
GAME_ID = "starbound-horizons-remastered"
DEFAULT_PORT = 47610
STATE_HZ = 10
INTEREST_SECTORS = 2          # pilots further apart than this many sectors don't see each other
LOCAL_CHAT_RANGE = 1.0e9      # m (a million kilometres: the same corner of a star system)
MAX_LINE = 4 * 1024 * 1024    # bytes per message line (a save is the biggest message)
MAX_SAVE = 2 * 1024 * 1024    # bytes of an encoded save
MAX_CHAT = 240                # characters
IDLE_TIMEOUT = 30.0           # seconds without any message
PING_INTERVAL = 5.0
NAME_RE = re.compile(r"^[A-Za-z0-9_\-]{3,16}$")
PASSWORD_MIN = 8
PASSWORD_MAX = 128
CELL = float(1 << 40)         # m: the floating-origin cell (``sim.frames.CELL``); positions are cell + offset
COORD_LIMIT = 4 * CELL        # m: an offset this far outside its cell is nonsense
CELL_LIMIT = 1 << 40          # cells: further than the galaxy reaches
SPEED_LIMIT = 1.0e17          # m/s: the cruise drive folds space at up to ~6e16

CHANNELS = ("all", "local", "fleet", "whisper")
#: Error codes. ``fatal`` ones close the connection.
ERRORS = {
    "bad_version": True, "bad_message": True, "too_big": True, "server_full": True, "timeout": True,
    "duplicate_login": True, "name_taken": False, "bad_name": False, "weak_password": False,
    "bad_login": False, "throttled": False, "not_logged_in": False, "no_such_pilot": False,
    "not_in_fleet": False, "fleet_full": False, "save_too_big": False, "rate_limited": False,
    # Added with the dedicated server (all backward compatible):
    "shutdown": True,          # the server is stopping
    "fleet_refused": False,    # invite/accept not possible (not the leader, invitation expired, ...)
    "bad_save": False,         # a save that isn't a snapshot of this server's universe
}
FLEET_MAX = 8
#: Ship flags in ``state``.
FLAGS = ("thrust", "warp", "spool", "mining", "landed", "docked", "lost")


class ProtocolError(ValueError):
    """A message that breaks the protocol. ``code`` is one of :data:`ERRORS`."""

    def __init__(self, code: str, text: str = "") -> None:
        super().__init__(text or code)
        self.code = code
        self.text = text or code


def encode(message: dict[str, Any]) -> bytes:
    """One message as a line of compact JSON (no NaN or infinities)."""
    data = json.dumps(message, separators=(",", ":"), allow_nan=False, ensure_ascii=False).encode("utf-8")
    if len(data) + 1 > MAX_LINE:
        raise ProtocolError("too_big", "message too big")
    return data + b"\n"


def decode(line: bytes | str) -> dict[str, Any]:
    """Parse one received line into a message dict with a string ``t``."""
    if isinstance(line, bytes):
        if len(line) > MAX_LINE:
            raise ProtocolError("too_big", "message too big")
        try:
            line = line.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ProtocolError("bad_message", "not UTF-8") from exc
    try:
        message = json.loads(line, parse_constant=_reject_constant)
    except (json.JSONDecodeError, RecursionError) as exc:
        raise ProtocolError("bad_message", "not JSON") from exc
    if not isinstance(message, dict) or not isinstance(message.get("t"), str):
        raise ProtocolError("bad_message", "not a message")
    return message


def _reject_constant(name: str) -> Any:
    raise ProtocolError("bad_message", f"{name} is not allowed")


def error(code: str, text: str = "") -> dict[str, Any]:
    return {"t": "error", "code": code, "text": text or code.replace("_", " "), "fatal": ERRORS.get(code, False)}


# Validation ---------------------------------------------------------------------------------------------------
def valid_name(name: Any) -> bool:
    return isinstance(name, str) and bool(NAME_RE.match(name))


def password_problem(password: Any) -> str:
    """Why a new password is refused (``""`` if it is fine)."""
    if not isinstance(password, str):
        return "password must be text"
    if len(password) < PASSWORD_MIN:
        return f"password must be at least {PASSWORD_MIN} characters"
    if len(password) > PASSWORD_MAX:
        return f"password must be at most {PASSWORD_MAX} characters"
    return ""


def _number(value: Any, limit: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ProtocolError("bad_message", "bad number")
    return max(-limit, min(limit, float(value)))


def clean_state(message: dict[str, Any]) -> dict[str, Any]:
    """The ship state fields of a ``state`` message, validated and clamped.

    ``cx, cy`` the galactic cell (integers, ``CELL`` metres each) and ``x, y`` the offset in it (metres), so
    positions are exact anywhere in the galaxy; ``vx, vy`` velocity (m/s), ``a`` heading (radians), ``bank``
    (-1..1), ``sx, sy`` sector, ``flags`` (subset of :data:`FLAGS`), ``beam`` (``[x, y]`` end of the mining
    beam in the same cell, or ``null``),
    ``place`` (short text: what the pilot is near, for the player list), ``galaxy`` (optional galaxy
    index, ``null`` if not sent: the server then assumes the pilot's saved or the server's galaxy)."""
    cx, cy = message.get("cx", 0), message.get("cy", 0)
    if isinstance(cx, bool) or isinstance(cy, bool) or not isinstance(cx, int) or not isinstance(cy, int):
        raise ProtocolError("bad_message", "bad cell")
    out: dict[str, Any] = {
        "cx": max(-CELL_LIMIT, min(CELL_LIMIT, cx)), "cy": max(-CELL_LIMIT, min(CELL_LIMIT, cy)),
        "x": _number(message.get("x"), COORD_LIMIT), "y": _number(message.get("y"), COORD_LIMIT),
        "vx": _number(message.get("vx", 0.0), SPEED_LIMIT), "vy": _number(message.get("vy", 0.0), SPEED_LIMIT),
        "a": _number(message.get("a", 0.0), 1e3) % (2 * math.pi), "bank": _number(message.get("bank", 0.0), 1.0),
    }
    sx, sy = message.get("sx", 0), message.get("sy", 0)
    if isinstance(sx, bool) or isinstance(sy, bool) or not isinstance(sx, int) or not isinstance(sy, int):
        raise ProtocolError("bad_message", "bad sector")
    out["sx"], out["sy"] = max(-10**6, min(10**6, sx)), max(-10**6, min(10**6, sy))
    flags = message.get("flags", [])
    if not isinstance(flags, list):
        raise ProtocolError("bad_message", "bad flags")
    out["flags"] = [f for f in FLAGS if f in flags]
    beam = message.get("beam")
    if beam is not None:
        if not isinstance(beam, list) or len(beam) != 2:
            raise ProtocolError("bad_message", "bad beam")
        beam = [_number(beam[0], COORD_LIMIT), _number(beam[1], COORD_LIMIT)]
    out["beam"] = beam
    place = message.get("place", "")
    out["place"] = place[:40] if isinstance(place, str) else ""
    galaxy = message.get("galaxy")
    if galaxy is not None:
        if isinstance(galaxy, bool) or not isinstance(galaxy, int):
            raise ProtocolError("bad_message", "bad galaxy")
        galaxy = max(0, min(10**6, galaxy))
    out["galaxy"] = galaxy
    return out


def state_distance(a: dict[str, Any], b: dict[str, Any]) -> float:
    """Metres between two cleaned states (exact: the cell difference is an integer)."""
    dx = (a["cx"] - b["cx"]) * CELL + (a["x"] - b["x"])
    dy = (a["cy"] - b["cy"]) * CELL + (a["y"] - b["y"])
    return math.hypot(dx, dy)


def clean_chat(text: Any) -> str:
    """Chat text: printable, single line, at most :data:`MAX_CHAT` characters (``""`` if nothing is left)."""
    if not isinstance(text, str):
        return ""
    text = "".join(ch for ch in text if ch.isprintable()).strip()
    return text[:MAX_CHAT]
