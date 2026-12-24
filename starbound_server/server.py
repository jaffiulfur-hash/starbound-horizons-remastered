"""The asyncio game server: sessions, accounts, state relay, chat and fleets."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import ssl
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable

from starbound_remastered.net import protocol
from starbound_remastered.net.protocol import ProtocolError, encode, error

from starbound_server import __version__
from starbound_server.accounts import AccountStore, LoginThrottle, hash_password, verify_password
from starbound_server.config import ServerConfig

log = logging.getLogger("starbound_server")


class Bucket:
    """Token bucket rate limiter."""

    def __init__(self, rate: float, capacity: float) -> None:
        self.rate, self.capacity = rate, capacity
        self.tokens = capacity
        self.last = time.monotonic()

    def take(self) -> bool:
        now = time.monotonic()
        self.tokens = min(self.capacity, self.tokens + (now - self.last) * self.rate)
        self.last = now
        if self.tokens < 1.0:
            return False
        self.tokens -= 1.0
        return True


class Fleet:
    def __init__(self, leader: "Session") -> None:
        self.leader = leader
        self.members: list[Session] = [leader]

    def message(self) -> dict[str, Any]:
        return {"t": "fleet", "leader": self.leader.name, "members": [m.name for m in self.members]}


NO_FLEET = {"t": "fleet", "leader": None, "members": []}


class Session:
    """One connection; a pilot once signed in."""

    def __init__(self, server: "GameServer", reader: asyncio.StreamReader, writer: asyncio.StreamWriter,
                 sid: int) -> None:
        cfg = server.cfg
        self.server, self.reader, self.writer, self.id = server, reader, writer, sid
        peer = writer.get_extra_info("peername")
        self.ip = str(peer[0]) if peer else "?"
        self.hello = False
        self.name: str | None = None
        self.key: str | None = None
        self.online = False
        self.state: dict[str, Any] | None = None
        self.galaxy = cfg.galaxy
        self.fleet: Fleet | None = None
        self.invites: dict[str, float] = {}          # inviter key -> expiry (monotonic)
        self.state_bucket = Bucket(cfg.state_rate, cfg.state_rate)
        self.chat_bucket = Bucket(cfg.chat_rate, cfg.chat_burst)
        self.closed = False

    def __repr__(self) -> str:
        return f"<{self.name or 'guest'}#{self.id} {self.ip}>"

    def send(self, message: dict[str, Any]) -> None:
        if self.closed:
            return
        try:
            self.writer.write(encode(message))
        except (ProtocolError, ConnectionError, RuntimeError, OSError) as exc:
            log.debug("send to %r failed: %s", self, exc)
            self.close()
            return
        transport = self.writer.transport
        if transport is not None and transport.get_write_buffer_size() > self.server.cfg.max_write_buffer:
            log.info("dropping %r: not reading (write buffer full)", self)
            self.close()

    def fatal(self, code: str, text: str = "") -> None:
        self.send(error(code, text))
        self.close()

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        try:
            self.writer.close()
        except (ConnectionError, RuntimeError, OSError):
            pass


class GameServer:
    def __init__(self, cfg: ServerConfig, clock: Callable[[], float] = time.monotonic) -> None:
        self.cfg = cfg
        self.clock = clock
        cfg.data_dir.mkdir(parents=True, exist_ok=True)
        self.store = AccountStore(cfg.db_path)
        self.throttle = LoginThrottle(cfg.name_fail_limit, cfg.ip_fail_limit, cfg.throttle_base, cfg.throttle_cap,
                                      cfg.registrations_per_hour, clock)
        self.sessions: set[Session] = set()
        self.pilots: dict[str, Session] = {}          # lower-case name -> session
        self._next_id = 1
        self._db_pool = ThreadPoolExecutor(1, thread_name_prefix="sbs-db")
        self._hash_pool = ThreadPoolExecutor(4, thread_name_prefix="sbs-hash")
        self._server: asyncio.base_events.Server | None = None
        self._tick: asyncio.Task | None = None
        self._handlers: set[asyncio.Task] = set()
        # A digest to verify unknown names against, so they take as long as known ones.
        self._dummy = hash_password("not a real password", cfg.hash_params)

    # Lifecycle -------------------------------------------------------------------------------------------------
    def ssl_context(self) -> ssl.SSLContext | None:
        if not self.cfg.tls:
            return None
        context = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH)
        context.minimum_version = ssl.TLSVersion.TLSv1_2
        context.load_cert_chain(str(self.cfg.tls_cert), str(self.cfg.tls_key) if self.cfg.tls_key else None)
        return context

    async def start(self) -> int:
        self._server = await asyncio.start_server(self._accept, self.cfg.host, self.cfg.port,
                                                  limit=self.cfg.max_line, ssl=self.ssl_context())
        self._tick = asyncio.create_task(self._relay_loop())
        return self.port

    @property
    def port(self) -> int:
        assert self._server is not None
        return int(self._server.sockets[0].getsockname()[1])

    async def stop(self, reason: str = "server shutting down") -> None:
        if self._server is not None:
            self._server.close()
        for session in list(self.sessions):
            session.fatal("shutdown", reason)
        if self._tick is not None:
            self._tick.cancel()
            try:
                await self._tick
            except asyncio.CancelledError:
                pass
        if self._handlers:
            await asyncio.wait(list(self._handlers), timeout=2.0)
        if self._server is not None:
            try:
                await asyncio.wait_for(self._server.wait_closed(), 2.0)
            except asyncio.TimeoutError:
                pass
        self._db_pool.shutdown(wait=True)
        self._hash_pool.shutdown(wait=False, cancel_futures=True)
        self.store.close()

    async def _db(self, fn: Callable[..., Any], *args: Any) -> Any:
        return await asyncio.get_running_loop().run_in_executor(self._db_pool, fn, *args)

    async def _hash(self, fn: Callable[..., Any], *args: Any) -> Any:
        return await asyncio.get_running_loop().run_in_executor(self._hash_pool, fn, *args)

    # Connections -----------------------------------------------------------------------------------------------
    async def _accept(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        task = asyncio.current_task()
        if task is not None:
            self._handlers.add(task)
        session = Session(self, reader, writer, self._next_id)
        self._next_id += 1
        try:
            if len(self.sessions) >= self.cfg.max_connections:
                session.fatal("server_full", "too many connections")
                return
            self.sessions.add(session)
            log.debug("connection %r", session)
            await self._read_loop(session)
        finally:
            self._drop(session)
            session.close()
            if task is not None:
                self._handlers.discard(task)

    async def _read_loop(self, s: Session) -> None:
        while not s.closed:
            try:
                line = await asyncio.wait_for(s.reader.readline(), self.cfg.idle_timeout)
            except asyncio.TimeoutError:
                s.fatal("timeout", f"nothing heard for {self.cfg.idle_timeout:g} s")
                return
            except ValueError:                       # longer than the stream limit
                s.fatal("too_big", "message too big")
                return
            except (ConnectionError, OSError, asyncio.IncompleteReadError):
                return
            if not line.endswith(b"\n"):             # closed (maybe mid-line)
                return
            try:
                await self._dispatch(s, protocol.decode(line))
            except ProtocolError as exc:
                if protocol.ERRORS.get(exc.code, True):
                    log.info("closing %r: %s", s, exc.text)
                    s.fatal(exc.code, exc.text)
                    return
                s.send(error(exc.code, exc.text))

    def _drop(self, s: Session) -> None:
        self._logout(s)
        self.sessions.discard(s)

    def _logout(self, s: Session) -> None:
        if not s.online:
            return
        s.online = False
        if self.pilots.get(s.key or "") is s:
            del self.pilots[s.key or ""]
        if s.fleet is not None:
            self._leave_fleet(s)
        s.invites.clear()
        log.info("%s left (%d online)", s.name, len(self.pilots))
        self._broadcast({"t": "left", "id": s.id, "name": s.name})

    def _broadcast(self, message: dict[str, Any], skip: Session | None = None) -> None:
        for pilot in list(self.pilots.values()):
            if pilot is not skip:
                pilot.send(message)

    # Messages --------------------------------------------------------------------------------------------------
    async def _dispatch(self, s: Session, msg: dict[str, Any]) -> None:
        kind = msg["t"]
        if kind == "ping":
            n = msg.get("n")
            s.send({"t": "pong", "n": n if isinstance(n, (int, float)) and not isinstance(n, bool) else None})
            return
        if kind == "bye":
            log.debug("%r said bye", s)
            s.close()
            return
        if not s.hello:
            if kind != "hello":
                raise ProtocolError("bad_message", "say hello first")
            self._on_hello(s, msg)
            return
        if kind in ("register", "login"):
            if s.online:
                raise ProtocolError("bad_message", "already signed in")
            await self._on_auth(s, msg, kind == "register")
            return
        if not s.online:
            s.send(error("not_logged_in", "sign in first"))
            return
        handler = self._play_handlers.get(kind)
        if handler is None:
            raise ProtocolError("bad_message", f"unknown message {kind[:32]!r}")
        result = handler(self, s, msg)
        if asyncio.iscoroutine(result):
            await result

    def _on_hello(self, s: Session, msg: dict[str, Any]) -> None:
        if msg.get("version") != protocol.PROTOCOL_VERSION:
            raise ProtocolError("bad_version", f"this server speaks protocol {protocol.PROTOCOL_VERSION}; "
                                               f"update the game")
        s.hello = True
        s.send({"t": "hello", "version": protocol.PROTOCOL_VERSION, "game": protocol.GAME_ID,
                "server": self.cfg.name, "motd": self.cfg.motd, "seed": self.cfg.seed, "galaxy": self.cfg.galaxy,
                "online": len(self.pilots), "max_players": self.cfg.max_players, "software": __version__})

    async def _on_auth(self, s: Session, msg: dict[str, Any], register: bool) -> None:
        name, password = msg.get("name"), msg.get("password")
        if not isinstance(name, str) or not isinstance(password, str):
            raise ProtocolError("bad_message", "name and password must be text")
        name = name.strip()[:64]
        wait = self.throttle.blocked(s.ip, name)
        if wait > 0:
            s.send(error("throttled", f"too many failed sign-ins; try again in {math.ceil(wait)} s"))
            return
        save: dict[str, Any] | None = None
        if register:
            if not protocol.valid_name(name):
                s.send(error("bad_name", "names are 3-16 letters, digits, _ or -"))
                return
            problem = protocol.password_problem(password)
            if problem:
                s.send(error("weak_password", problem))
                return
            if not self.throttle.allow_register(s.ip):
                s.send(error("throttled", "too many new pilots from your address; try again later"))
                return
            algo, salt, digest = await self._hash(hash_password, password, self.cfg.hash_params)
            if not await self._db(self.store.create, name, algo, salt, digest):
                s.send(error("name_taken", f"the name {name} is taken"))
                return
            log.info("new pilot %s registered from %s", name, s.ip)
        else:
            account = await self._db(self.store.get, name) if protocol.valid_name(name) else None
            if account is None or len(password) > protocol.PASSWORD_MAX:
                await self._hash(verify_password, password[:protocol.PASSWORD_MAX], *self._dummy)
                ok = False
            else:
                ok = await self._hash(verify_password, password, account.algo, account.salt, account.digest)
            if not ok:
                self.throttle.fail(s.ip, name)
                log.info("failed sign-in for %r from %s", name[:32], s.ip)
                s.send(error("bad_login", "wrong name or password"))
                return
            self.throttle.success(s.ip, name)
            name, save = account.name, account.save
            await self._db(self.store.touch_login, name)
        if s.closed or s.online:
            return
        self._sign_in(s, name, save)

    def _sign_in(self, s: Session, name: str, save: dict[str, Any] | None) -> None:
        key = name.lower()
        old = self.pilots.get(key)
        if old is None and len(self.pilots) >= self.cfg.max_players:
            s.fatal("server_full", f"the server is full ({self.cfg.max_players} pilots)")
            return
        if old is not None:
            # The newest sign-in wins: a pilot whose game crashed must be able to get back in.
            log.info("%s signed in again from %s; closing the old session", name, s.ip)
            old.fatal("duplicate_login", "you signed in from somewhere else")
            self._logout(old)
        s.name, s.key, s.online = name, key, True
        if save is not None and isinstance(save.get("galaxy"), int):
            s.galaxy = save["galaxy"]
        self.pilots[key] = s
        s.send({"t": "welcome", "id": s.id, "name": name, "seed": self.cfg.seed, "galaxy": self.cfg.galaxy,
                "save": save, "players": [{"id": p.id, "name": p.name} for p in self.pilots.values() if p is not s]})
        log.info("%s joined from %s (%d online)", name, s.ip, len(self.pilots))
        self._broadcast({"t": "joined", "id": s.id, "name": name}, skip=s)

    def _on_state(self, s: Session, msg: dict[str, Any]) -> None:
        if not s.state_bucket.take():
            return
        state = protocol.clean_state(msg)
        s.state = state
        if state["galaxy"] is not None:
            s.galaxy = state["galaxy"]

    def _on_chat(self, s: Session, msg: dict[str, Any]) -> None:
        channel = msg.get("channel")
        if channel not in protocol.CHANNELS:
            raise ProtocolError("bad_message", "unknown chat channel")
        text = protocol.clean_chat(msg.get("text"))
        if not text:
            return
        if not s.chat_bucket.take():
            s.send(error("rate_limited", "you're sending messages too fast"))
            return
        out = {"t": "chat", "channel": channel, "from": s.name, "text": text}
        if channel == "all":
            log.info("[all] %s: %s", s.name, text)
            self._broadcast(out)
        elif channel == "local":
            log.debug("[local] %s: %s", s.name, text)
            for pilot in self._near(s, protocol.LOCAL_CHAT_RANGE):
                pilot.send(out)
        elif channel == "fleet":
            if s.fleet is None:
                s.send(error("not_in_fleet", "you aren't in a fleet"))
                return
            log.debug("[fleet] %s: %s", s.name, text)
            for member in s.fleet.members:
                member.send(out)
        else:
            target = self._pilot(msg.get("to"))
            if target is None:
                s.send(error("no_such_pilot", f"{str(msg.get('to'))[:16]} isn't online"))
                return
            out["to"] = target.name
            log.debug("[whisper] %s -> %s: %s", s.name, target.name, text)
            s.send(out)
            if target is not s:
                target.send(out)

    def _near(self, s: Session, distance: float) -> list[Session]:
        """``s`` and the pilots within ``distance`` m of it in its galaxy."""
        out = [s]
        if s.state is None:
            return out
        for pilot in self.pilots.values():
            if pilot is s or pilot.state is None or pilot.galaxy != s.galaxy:
                continue
            if protocol.state_distance(pilot.state, s.state) <= distance:
                out.append(pilot)
        return out

    def _pilot(self, name: Any) -> Session | None:
        return self.pilots.get(name.strip().lower()) if isinstance(name, str) else None

    # Fleets ----------------------------------------------------------------------------------------------------
    def _on_fleet_invite(self, s: Session, msg: dict[str, Any]) -> None:
        target = self._pilot(msg.get("name"))
        if target is None:
            s.send(error("no_such_pilot", f"{str(msg.get('name'))[:16]} isn't online"))
            return
        if target is s:
            s.send(error("fleet_refused", "you can't invite yourself"))
            return
        if s.fleet is not None and s.fleet.leader is not s:
            s.send(error("fleet_refused", "only the fleet leader can invite"))
            return
        if s.fleet is not None and target.fleet is s.fleet:
            s.send(error("fleet_refused", f"{target.name} is already in your fleet"))
            return
        if s.fleet is not None and len(s.fleet.members) >= protocol.FLEET_MAX:
            s.send(error("fleet_full", f"a fleet holds {protocol.FLEET_MAX} pilots"))
            return
        target.invites[s.key or ""] = self.clock() + self.cfg.invite_seconds
        target.send({"t": "fleet_invite", "from": s.name})

    def _on_fleet_accept(self, s: Session, msg: dict[str, Any]) -> None:
        inviter = self._pilot(msg.get("from"))
        expiry = s.invites.pop(inviter.key or "", None) if inviter is not None else None
        if inviter is None or expiry is None or expiry < self.clock():
            s.send(error("fleet_refused", "that invitation has expired"))
            return
        if inviter.fleet is not None and inviter.fleet.leader is not inviter:
            s.send(error("fleet_refused", f"{inviter.name} no longer leads a fleet"))
            return
        if inviter.fleet is not None and s.fleet is inviter.fleet:
            return
        if inviter.fleet is not None and len(inviter.fleet.members) >= protocol.FLEET_MAX:
            s.send(error("fleet_full", f"a fleet holds {protocol.FLEET_MAX} pilots"))
            return
        if s.fleet is not None:
            self._leave_fleet(s)                     # accepting moves you to the new fleet
        if inviter.fleet is None:
            inviter.fleet = Fleet(inviter)
        fleet = inviter.fleet
        fleet.members.append(s)
        s.fleet = fleet
        log.info("%s joined %s's fleet", s.name, fleet.leader.name)
        self._fleet_changed(fleet)

    def _on_fleet_leave(self, s: Session, msg: dict[str, Any]) -> None:
        if s.fleet is None:
            s.send(error("not_in_fleet", "you aren't in a fleet"))
            return
        self._leave_fleet(s)

    def _leave_fleet(self, s: Session) -> None:
        fleet = s.fleet
        if fleet is None:
            return
        fleet.members.remove(s)
        s.fleet = None
        s.send(NO_FLEET)
        if fleet.leader is s and fleet.members:
            fleet.leader = fleet.members[0]
        if len(fleet.members) <= 1:
            for member in fleet.members:
                member.fleet = None
                member.send(NO_FLEET)
            fleet.members.clear()
            return
        self._fleet_changed(fleet)

    def _fleet_changed(self, fleet: Fleet) -> None:
        message = fleet.message()
        for member in fleet.members:
            member.send(message)

    # Saves -----------------------------------------------------------------------------------------------------
    async def _on_save(self, s: Session, msg: dict[str, Any]) -> None:
        data = msg.get("data")
        if not isinstance(data, dict):
            s.send(error("bad_save", "a save must be an object"))
            return
        seed = data.get("seed")
        if isinstance(seed, bool) or seed != self.cfg.seed:
            s.send(error("bad_save", "that save is from another universe"))
            return
        text = json.dumps(data, separators=(",", ":"), allow_nan=False, ensure_ascii=False)
        if len(text.encode("utf-8")) > protocol.MAX_SAVE:
            s.send(error("save_too_big", f"saves are limited to {protocol.MAX_SAVE // 1024} KiB"))
            return
        await self._db(self.store.put_save, s.name, text)
        log.debug("saved %s (%d bytes)", s.name, len(text))
        s.send({"t": "saved"})

    _play_handlers: dict[str, Callable[..., Any]] = {
        "state": _on_state, "chat": _on_chat, "fleet_invite": _on_fleet_invite,
        "fleet_accept": _on_fleet_accept, "fleet_leave": _on_fleet_leave, "save": _on_save,
    }

    # State relay -----------------------------------------------------------------------------------------------
    async def _relay_loop(self) -> None:
        interval = 1.0 / self.cfg.state_hz
        loop = asyncio.get_running_loop()
        next_at = loop.time()
        while True:
            next_at += interval
            await asyncio.sleep(max(0.0, next_at - loop.time()))
            if loop.time() - next_at > interval * 5:
                next_at = loop.time()                # fell far behind: don't burst
            try:
                self.relay_states()
            except Exception:                        # never let one bad tick stop the relay
                log.exception("state relay failed")

    def relay_states(self) -> None:
        reach = protocol.INTEREST_SECTORS
        flying = [p for p in self.pilots.values() if p.state is not None]
        for receiver in flying:
            here = receiver.state
            ships = []
            for p in flying:
                if p is receiver or p.galaxy != receiver.galaxy:
                    continue
                there = p.state
                if max(abs(there["sx"] - here["sx"]), abs(there["sy"] - here["sy"])) > reach:
                    continue
                ships.append({"id": p.id, "name": p.name,
                              "fleet": receiver.fleet is not None and p.fleet is receiver.fleet, **there})
            receiver.send({"t": "states", "ships": ships})
