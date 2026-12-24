"""The game's side of a multiplayer session (shared galaxy).

:class:`Session` wraps a :class:`~.client.Connection` and keeps what the game shows:

* the other pilots near you, with motion smoothed between the server's 10 Hz updates;
* chat, including slash commands;
* your fleet and pending invites;
* the server's galaxy, and your saved flight.

It holds no pygame and no GL. The app pumps it once a frame with :meth:`Session.tick`, even while you are
docked, landed or in a menu, so the connection stays alive. The flight scene supplies the ship state it
sends.

Phases: ``connecting`` -> ``handshake`` -> ``login`` (waiting for name and password) -> ``auth``
-> ``online``, and ``closed`` at any point (``error`` says why).
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from starbound_remastered.net import protocol
from starbound_remastered.net.client import Connection
from starbound_remastered.sim.frames import GalacticPosition

log = logging.getLogger(__name__)

PILOT_RADIUS = 11.0        # m: the ship's size, for the autopilot's approach and orbit
SNAP_DISTANCE = 400.0      # m: further than this from the prediction, jump instead of gliding

#: Turns a state's galactic cell and offset into the plane position the game shows it at.
Locator = Callable[[int, int, float, float], "tuple[float, float]"]


def absolute_locator(cx: int, cy: int, x: float, y: float) -> tuple[float, float]:
    """Metres from the universe's origin (float64: fine for lists and ranges, not for drawing up close)."""
    return cx * protocol.CELL + x, cy * protocol.CELL + y


def world_locator(world) -> Locator:  # type: ignore[no-untyped-def]
    """Positions in ``world``'s local frame (metres from its floating origin), exact anywhere in the galaxy."""
    origin = world.origin

    def locate(cx: int, cy: int, x: float, y: float) -> tuple[float, float]:
        d = origin.to_local(GalacticPosition.at((cx, cy, 0), (x, y, 0.0)))
        return d[0], d[1]
    return locate


def in_cell(p: GalacticPosition, cell: tuple[int, int, int]) -> tuple[float, float]:
    """``p`` as an offset in metres from the corner of ``cell``."""
    d = GalacticPosition(cell, (0.0, 0.0, 0.0)).offset_to(p)
    return d[0], d[1]
SMOOTHING = 12.0           # 1/s: how quickly the shown position catches up with the prediction
STALE_SECONDS = 4.0        # a pilot with no update for this long is dropped from view
CHAT_KEEP = 80
INVITE_SECONDS = 60.0

HELP = ("/a text: everyone   /l text: local (nearby)   /f text: fleet   /w name text: whisper   "
        "/invite name   /accept   /leave   /who")


@dataclass
class RemotePilot:
    """Another player's ship, as last reported by the server and shown smoothly."""

    id: int
    name: str
    fleet: bool = False
    state: dict[str, Any] = field(default_factory=dict)
    received: float = 0.0
    x: float = 0.0
    y: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    angle: float = 0.0
    bank: float = 0.0
    shown: bool = False

    @property
    def flags(self) -> list[str]:
        return self.state.get("flags", [])

    def has(self, flag: str) -> bool:
        return flag in self.state.get("flags", ())

    @property
    def beam(self) -> tuple[float, float] | None:
        b = self.state.get("beam")
        return (b[0], b[1]) if b else None

    @property
    def place(self) -> str:
        return self.state.get("place", "")

    def update(self, state: dict[str, Any], now: float, locate: Locator = absolute_locator) -> None:
        """Take a cleaned state; its position (and beam) become plane positions through ``locate``."""
        state = dict(state)
        state["x"], state["y"] = locate(state["cx"], state["cy"], state["x"], state["y"])
        if state.get("beam") is not None:
            state["beam"] = list(locate(state["cx"], state["cy"], state["beam"][0], state["beam"][1]))
        self.state = state
        self.received = now
        if not self.shown:
            self.x, self.y, self.angle = state["x"], state["y"], state["a"]
            self.vx, self.vy = state["vx"], state["vy"]
            self.shown = True

    def shift(self, dx: float, dy: float) -> None:
        """The viewer's floating origin moved by ``(dx, dy)``: follow it, so nothing jumps."""
        self.x -= dx
        self.y -= dy
        if self.state:
            self.state["x"] -= dx
            self.state["y"] -= dy
            if self.state.get("beam") is not None:
                self.state["beam"] = [self.state["beam"][0] - dx, self.state["beam"][1] - dy]

    def advance(self, now: float, dt: float) -> None:
        """Glide towards where the pilot should be now (its last state carried forward by its velocity)."""
        s = self.state
        if not s:
            return
        ahead = min(now - self.received, 0.5)  # don't carry a stale state far
        tx, ty = s["x"] + s["vx"] * ahead, s["y"] + s["vy"] * ahead
        if math.hypot(tx - self.x, ty - self.y) > SNAP_DISTANCE or self.has("warp"):
            self.x, self.y = tx, ty
        else:
            k = 1.0 - math.exp(-SMOOTHING * dt)
            self.x += (tx - self.x) * k
            self.y += (ty - self.y) * k
        self.vx, self.vy = s["vx"], s["vy"]
        k = 1.0 - math.exp(-SMOOTHING * dt)
        self.angle += ((s["a"] - self.angle + math.pi) % (2 * math.pi) - math.pi) * k
        self.bank += (s.get("bank", 0.0) - self.bank) * k


@dataclass
class ChatLine:
    channel: str
    sender: str
    text: str
    to: str = ""
    at: float = 0.0
    system: bool = False  # a line from the game itself (joins, errors, help)


@dataclass
class NetEvent:
    """Something for the flight scene to announce: ``kind`` is notice, warning, error, chat, invite."""

    kind: str
    text: str


class Session:
    def __init__(self, address: str, host: str, port: int, tls: bool = False, ca_file: str = "",
                 clock: Callable[[], float] = time.monotonic,
                 connection: Connection | None = None) -> None:
        self.address = address
        self.clock = clock
        self.conn = connection or Connection(host, port, tls=tls, ca_file=ca_file)
        self.tls = tls
        self.phase = "connecting"
        self.error = ""
        self.server: dict[str, Any] = {}
        self.me_id: int | None = None
        self.me_name = ""
        self.save: dict[str, Any] | None = None
        self.roster: dict[int, str] = {}
        self.pilots: dict[int, RemotePilot] = {}
        self.locate: Locator = absolute_locator  # the flight scene sets its world's (``world_locator``)
        self.chat: list[ChatLine] = []
        self.fleet_leader: str | None = None
        self.fleet_members: list[str] = []
        self.invites: dict[str, float] = {}
        self.events: list[NetEvent] = []
        self.latency_ms: float | None = None
        self.state_source: Callable[[], dict[str, Any] | None] | None = None
        self._last_state = -1.0
        self._last_ping = 0.0
        self._ping_sent: dict[int, float] = {}
        self._ping_n = 0
        self._last_tick = clock()
        self._pending_saved = 0


    def shift(self, dx: float, dy: float) -> None:
        """The game's floating origin moved: shift every pilot shown in its frame."""
        for pilot in self.pilots.values():
            pilot.shift(dx, dy)
    def start(self) -> "Session":
        self.conn.start()
        return self

    # Properties --------------------------------------------------------------------------------------------
    @property
    def online(self) -> bool:
        return self.phase == "online"

    @property
    def closed(self) -> bool:
        return self.phase == "closed"

    @property
    def seed(self) -> int:
        return int(self.server.get("seed", 0))

    @property
    def galaxy(self) -> int:
        return int(self.server.get("galaxy", 0))

    @property
    def in_fleet(self) -> bool:
        return bool(self.fleet_members)

    @property
    def save_pending(self) -> bool:
        return self._pending_saved > 0

    # Commands from the game ---------------------------------------------------------------------------------
    def login(self, name: str, password: str, register: bool = False) -> None:
        if self.phase != "login":
            return
        self.phase = "auth"
        self.error = ""
        self.conn.send({"t": "register" if register else "login", "name": name, "password": password})

    def upload_save(self, data: dict[str, Any]) -> bool:
        if not self.online:
            return False
        if self.conn.send({"t": "save", "data": data}):
            self._pending_saved += 1
            return True
        return False

    def say(self, text: str) -> None:
        """A line typed in the chat box: plain text goes to everyone; slash commands do the rest."""
        text = protocol.clean_chat(text)
        if not text or not self.online:
            return
        if not text.startswith("/"):
            self._chat("all", text)
            return
        command, _, rest = text[1:].partition(" ")
        command, rest = command.lower(), rest.strip()
        if command in ("a", "all", "g"):
            self._chat("all", rest)
        elif command in ("l", "local"):
            self._chat("local", rest)
        elif command in ("f", "fleet"):
            if not self.in_fleet:
                self._system("You are not in a fleet. /invite name to start one.")
            else:
                self._chat("fleet", rest)
        elif command in ("w", "whisper", "msg", "tell"):
            to, _, body = rest.partition(" ")
            if not to or not body.strip():
                self._system("Whisper: /w name text")
            else:
                self.conn.send({"t": "chat", "channel": "whisper", "to": to, "text": body.strip()})
        elif command == "invite":
            if not protocol.valid_name(rest):
                self._system("Invite: /invite name")
            else:
                self.conn.send({"t": "fleet_invite", "name": rest})
                self._system(f"Fleet invite sent to {rest}.")
        elif command == "accept":
            self.accept_invite(rest or None)
        elif command == "leave":
            if self.in_fleet:
                self.conn.send({"t": "fleet_leave"})
            else:
                self._system("You are not in a fleet.")
        elif command in ("who", "players", "online"):
            names = sorted(self.roster.values(), key=str.lower)
            self._system(f"{len(names)} online: " + ", ".join(names))
        else:
            self._system(HELP)

    def _chat(self, channel: str, text: str) -> None:
        if text:
            self.conn.send({"t": "chat", "channel": channel, "text": text})

    def accept_invite(self, sender: str | None = None) -> None:
        now = self.clock()
        live = {k: v for k, v in self.invites.items() if now - v < INVITE_SECONDS}
        if not live:
            self._system("No fleet invite to accept.")
            return
        if sender is None:
            sender = max(live, key=live.get)  # type: ignore[arg-type]
        match = next((k for k in live if k.lower() == sender.lower()), None)
        if match is None:
            self._system(f"No invite from {sender}.")
            return
        self.invites.pop(match, None)
        self.conn.send({"t": "fleet_accept", "from": match})

    def close(self, reason: str = "") -> None:
        if self.phase != "closed" and self.conn.state == "open":
            self.conn.send({"t": "bye"})
        self.conn.close()
        self.phase = "closed"
        if reason and not self.error:
            self.error = reason

    # The pump ----------------------------------------------------------------------------------------------
    def tick(self) -> None:
        now = self.clock()
        dt = max(0.0, min(0.25, now - self._last_tick))
        self._last_tick = now
        if self.phase == "closed":
            return
        if self.phase == "connecting" and self.conn.state == "open":
            self.phase = "handshake"
            self.conn.send({"t": "hello", "version": protocol.PROTOCOL_VERSION, "game": protocol.GAME_ID})
        for message in self.conn.poll():
            try:
                self._handle(message, now)
            except (KeyError, TypeError, ValueError) as exc:
                log.warning("Ignoring malformed %r from server: %s", message.get("t"), exc)
        if self.conn.state == "closed" and self.phase != "closed":
            self.phase = "closed"
            self.error = self.error or self.conn.error or "disconnected"
            self.events.append(NetEvent("error", f"Disconnected: {self.error}"))
            return
        if self.online:
            self._send_state(now)
            if now - self._last_ping >= protocol.PING_INTERVAL:
                self._last_ping = now
                self._ping_n += 1
                self._ping_sent[self._ping_n] = now
                self.conn.send({"t": "ping", "n": self._ping_n})
            for pilot in list(self.pilots.values()):
                if now - pilot.received > STALE_SECONDS:
                    del self.pilots[pilot.id]
                else:
                    pilot.advance(now, dt)

    def _send_state(self, now: float) -> None:
        if self.state_source is None or now - self._last_state < 1.0 / protocol.STATE_HZ:
            return
        state = self.state_source()
        if state is None:
            return
        self._last_state = now
        self.conn.send({"t": "state", **state})

    # Incoming ------------------------------------------------------------------------------------------------
    def _system(self, text: str) -> None:
        self.chat.append(ChatLine("system", "", text, at=self.clock(), system=True))
        del self.chat[:-CHAT_KEEP]

    def _handle(self, m: dict[str, Any], now: float) -> None:
        kind = m["t"]
        if kind == "hello":
            if m.get("version") != protocol.PROTOCOL_VERSION:
                self.close(f"the server speaks protocol {m.get('version')}, this game {protocol.PROTOCOL_VERSION}")
                return
            self.server = {k: m.get(k) for k in ("server", "motd", "seed", "galaxy")}
            self.phase = "login"
        elif kind == "welcome":
            self.me_id, self.me_name = int(m["id"]), str(m["name"])
            self.server["seed"], self.server["galaxy"] = int(m["seed"]), int(m.get("galaxy", 0))
            save = m.get("save")
            self.save = save if isinstance(save, dict) else None
            self.roster = {int(p["id"]): str(p["name"]) for p in m.get("players", []) if isinstance(p, dict)}
            self.roster[self.me_id] = self.me_name
            self.phase = "online"
            motd = self.server.get("motd")
            name = self.server.get("server") or self.address
            self._system(f"Connected to {name}. {len(self.roster)} pilot(s) online. Press Enter to chat; /help.")
            if motd:
                self._system(str(motd))
        elif kind == "error":
            code, text = str(m.get("code", "")), str(m.get("text", ""))
            if self.phase == "auth":
                self.phase = "login"  # let the player try again
                self.error = text
            elif self.online:
                self._system(f"Server: {text}")
                if code in ("save_too_big", "bad_save"):
                    self._pending_saved = max(0, self._pending_saved - 1)
                    self.events.append(NetEvent("error", f"SERVER SAVE FAILED: {text.upper()[:40]}"))
            else:
                self.error = text
            if m.get("fatal"):
                self.error = text
                self.close(text)
                self.events.append(NetEvent("error", f"Disconnected: {text}"))
        elif kind == "states":
            seen = set()
            for ship in m.get("ships", []):
                pid = int(ship["id"])
                if pid == self.me_id:
                    continue
                try:
                    state = protocol.clean_state(ship)
                except protocol.ProtocolError:
                    continue
                pilot = self.pilots.get(pid)
                if pilot is None:
                    pilot = self.pilots[pid] = RemotePilot(pid, str(ship.get("name", "?")))
                pilot.name = str(ship.get("name", pilot.name))
                pilot.fleet = bool(ship.get("fleet"))
                pilot.update(state, now, self.locate)
                seen.add(pid)
            for pid in [p for p in self.pilots if p not in seen]:
                del self.pilots[pid]  # out of range now
        elif kind == "joined":
            pid, name = int(m["id"]), str(m["name"])
            if pid != self.me_id:
                self.roster[pid] = name
                self._system(f"{name} joined.")
        elif kind == "left":
            pid, name = int(m["id"]), str(m.get("name", "?"))
            self.roster.pop(pid, None)
            self.pilots.pop(pid, None)
            self._system(f"{name} left.")
        elif kind == "chat":
            text = protocol.clean_chat(m.get("text"))
            if text:
                line = ChatLine(str(m.get("channel", "all")), str(m.get("from", "?")), text, str(m.get("to", "")),
                                at=now)
                self.chat.append(line)
                del self.chat[:-CHAT_KEEP]
                if line.sender != self.me_name:
                    self.events.append(NetEvent("chat", text))
        elif kind == "fleet_invite":
            sender = str(m["from"])
            self.invites[sender] = now
            self._system(f"{sender} invites you to their fleet. Type /accept to join.")
            self.events.append(NetEvent("invite", f"FLEET INVITE FROM {sender.upper()} - ENTER, /accept"))
        elif kind == "fleet":
            members = [str(x) for x in m.get("members", [])]
            leader = m.get("leader")
            was = set(self.fleet_members)
            self.fleet_leader = str(leader) if leader and members else None
            self.fleet_members = members
            if not members and was:
                self._system("You left the fleet." if self.me_name in was else "The fleet broke up.")
            elif members:
                joined = [n for n in members if n not in was and n != self.me_name]
                gone = [n for n in was if n not in members]
                if not was:
                    self._system(f"Fleet: {', '.join(members)} (leader {self.fleet_leader}). /f to talk.")
                else:
                    for n in joined:
                        self._system(f"{n} joined the fleet.")
                    for n in gone:
                        self._system(f"{n} left the fleet.")
        elif kind == "saved":
            self._pending_saved = max(0, self._pending_saved - 1)
        elif kind == "ping":
            self.conn.send({"t": "pong", "n": m.get("n")})
        elif kind == "pong":
            sent = self._ping_sent.pop(m.get("n"), None)
            if sent is not None:
                self.latency_ms = (now - sent) * 1000.0
            self._ping_sent = {k: v for k, v in self._ping_sent.items() if now - v < 30}

    def drain_events(self) -> list[NetEvent]:
        events, self.events = self.events, []
        return events


def ship_state(world, *, landed: bool = False, docked: bool = False, bank: float = 0.0,
               place: str = "") -> dict[str, Any]:  # type: ignore[no-untyped-def]
    """The ``state`` fields for the player's ship in ``world``."""
    ship = world.ship
    sector = world.current_sector
    flags = []
    if ship.thrusting:
        flags.append("thrust")
    if world.warp.in_warp or world.cruise.folded:
        flags.append("warp")  # the cruise drive's fold looks the same to other pilots: snap, don't glide
    elif world.warp.active or world.cruise.active:
        flags.append("spool")
    if world.laser.firing:
        flags.append("mining")
    if landed:
        flags.append("landed")
    if docked:
        flags.append("docked")
    if world.systems.lost:
        flags.append("lost")
    at = world.ship_galactic
    beam = None
    if world.laser.firing:
        end = world.beam_end()
        b = in_cell(world.origin.to_galactic((end.x, end.y, 0.0)), at.cell)
        beam = [round(b[0], 2), round(b[1], 2)]
    return {"cx": at.cell[0], "cy": at.cell[1], "x": round(at.local[0], 3), "y": round(at.local[1], 3),
            "vx": round(ship.vel.x, 2),
            "vy": round(ship.vel.y, 2), "a": round(ship.angle % (2 * math.pi), 4), "bank": round(bank, 3),
            "sx": sector.x, "sy": sector.y, "galaxy": world.galaxy_index, "flags": flags, "beam": beam,
            "place": place[:40]}
