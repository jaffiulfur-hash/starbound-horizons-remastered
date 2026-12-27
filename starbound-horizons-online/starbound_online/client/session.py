"""One match, from launch to result, whichever way it is run.

``dedicated``: ranked. One WebSocket to the worker, which is in charge.
``host``: this machine runs the live match for the others over WebRTC.
``peer``: another pilot's machine does.

In a verified match every pilot also keeps a WebSocket to the worker and sends it the same inputs. Its checkpoints correct the
host, and its result is the only one that counts.
"""

from __future__ import annotations

import asyncio
import hashlib
import time
from collections import deque
from collections.abc import Awaitable, Callable
from typing import Any

import websockets

from .. import BUILD
from ..netplay.client import MatchClient, read_checkpoint
from ..netplay.server import SNAPSHOT_EVERY, MatchServer
from ..protocol import tickets, wire
from ..simulation.ships import IDLE, TICK_RATE, Input
from .peers import PeerError, PeerLink, leaks

QUIET_SECONDS = 2.0  # hearing nothing from the host for this long freezes the match and reports it
PEER_QUIET = 6.0
TAKEOVER_SECONDS = 9.0  # what a newly named host gets to say something, before anyone complains about it too
CHECKPOINT_EVERY = 60  # ticks, in practice matches
GATHER_SECONDS = 15.0  # how long the host waits for everyone before beginning
REJOIN_SECONDS = 60.0
LOST_SECONDS = 45.0
Tell = Callable[[dict], Awaitable[None]]


class MatchSession:
    def __init__(self, launch: dict, tell: Tell, signals: list[dict] | None = None) -> None:
        self.launch, self.tell = launch, tell
        self.id: str = launch["match"]
        self.config: dict = launch["config"]
        self.slot: int = launch["slot"]
        self.host: int = launch["host"]
        self.generation: int = launch["generation"]
        self.dedicated: bool = launch["dedicated"]
        self.verified: bool = launch["verified"]
        self.relay_only: bool = launch["relay_only"]
        self.peer_ticket: str | None = launch["peer_ticket"]
        self.ice: list[dict] = launch["ice"]
        self.digest = wire.config_digest(self.config)
        self.client = MatchClient(self.config, self.slot, self.generation)
        self.server: MatchServer | None = None
        self.controls: Input = IDLE  # set by the game's own thread, read once a tick
        self.pilot: Callable[[Any], Input] | None = None  # a scripted pilot instead, for tests
        self.phase = "connecting"  # connecting, waiting, playing, frozen, over, failed
        self.note = "Connecting…"
        self.result: dict | None = None
        self.links: dict[int, PeerLink] = {}
        self.welcomed: set[int] = set()
        self.heard: dict[int, float] = {}
        self.gone: dict[int, float] = {}  # host: pilots missing, and since when
        self.early: deque[dict] = deque(signals or [])
        self.worker: websockets.ClientConnection | None = None
        self.worker_ok = False
        self.checkpoint: tuple[int, dict, str] | None = None
        self.takeover = False  # this machine should host, once it has the checkpoint
        self.rtt = 0.0
        self.worker_rtt = 0.0
        self.begun_at = 0.0
        self.launched = time.monotonic()
        self.lost_since = 0.0
        self.last_offer = -99.0
        self.last_report = -99.0
        self.bad = 0
        self.divergence = 0.0
        self.tasks: set[asyncio.Task] = set()
        self.stopped = False
        self.migrations = 0
        self.expected: set[int] = set()  # after a host change: who was still online
        self.host_spoke = False  # this host has shown play, in this generation

    # --- life ---
    def spawn(self, coroutine: Any) -> None:
        task = asyncio.create_task(coroutine)
        self.tasks.add(task)
        task.add_done_callback(self._ended)

    def _ended(self, task: asyncio.Task) -> None:
        self.tasks.discard(task)
        if not task.cancelled() and task.exception() is not None and not self.stopped:
            error = task.exception()
            self.fail(str(error) if isinstance(error, PeerError) else f"The match connection failed ({type(error).__name__}).")

    def fail(self, why: str) -> None:
        if self.phase not in ("over", "failed"):
            self.phase, self.note = "failed", why

    async def start(self) -> None:
        if self.launch["worker_ticket"]:
            self.spawn(self.worker_line())
        if not self.dedicated:
            if self.host == self.slot:
                self.become_host()
                if self.launch["rejoin"] and self.launch["started"]:
                    # This machine was hosting and lost its place: only a checkpoint can say where the match is.
                    self.server, self.takeover = None, True
                    if not self.verified:
                        self.fail("The match can't be picked up again.")
            while self.early:
                self.spawn(self.on_signal(self.early.popleft()))
        self.spawn(self.run())

    async def stop(self) -> None:
        self.stopped = True
        for task in list(self.tasks):
            task.cancel()
        await asyncio.gather(*(link.close() for link in self.links.values()), return_exceptions=True)
        if self.worker is not None:
            try:
                await asyncio.wait_for(self.worker.close(), 2)
            except TimeoutError:
                pass

    @property
    def hosting(self) -> bool:
        return self.server is not None

    @property
    def connection(self) -> str:
        """For the diagnostics: how this machine is connected, in words."""
        if self.dedicated:
            return "dedicated server"
        if self.hosting:
            kinds = sorted({link.kind for link in self.links.values() if link.kind})
            return "you are the host" + (f" ({', '.join(kinds)})" if kinds else "")
        link = self.links.get(self.host)
        return {"relay": "through a relay", "direct": "direct"}.get(link.kind if link else "", "connecting")

    # --- the main loop ---
    async def run(self) -> None:
        loop = asyncio.get_running_loop()
        next_input = next_host = loop.time()
        last_ping = 0.0
        while not self.stopped and self.phase != "failed":
            now = loop.time()
            if self.server is not None and self.phase == "playing" and self.result is None:
                if now - next_host > 1.0:
                    next_host = now - 1.0  # after a long stall, don't race through all of it
                while next_host <= now and self.server.world.result is None:
                    next_host += 1 / TICK_RATE
                    self.host_tick()
            else:
                next_host = now
            if now >= next_input:
                if now - next_input > 0.5:
                    next_input = now
                next_input += self.client.interval
                if self.phase == "playing":
                    self.input_tick(now)
            if now - last_ping > 0.5:
                last_ping = now
                self.send_host(wire.encode(wire.PING, self.generation, int(now * 1000) & 0x7FFFFFFF))
                self.send_worker(wire.encode(wire.PING, self.generation, int(now * 1000) & 0x7FFFFFFF))
                self.watch(now)
            await asyncio.sleep(max(0.001, min(next_input, next_host if self.server else next_input) - loop.time()))

    def input_tick(self, now: float) -> None:
        item = self.pilot(self) if self.pilot is not None else self.controls
        data = self.client.step(*item, time.monotonic())
        if data is None:
            return
        if self.server is not None:
            self.server.receive(self.slot, *wire.check_inputs(wire.decode(data)))
        else:
            self.send_host(data)
        self.send_worker(data)

    # --- hosting ---
    def become_host(self) -> None:
        self.server = MatchServer(self.config, self.generation)
        self.gone = {p["slot"]: time.monotonic() for p in self.config["roster"] if p["slot"] != self.slot}
        self.phase, self.note = "waiting", "Waiting for the others…"
        self.launched = time.monotonic()

    def host_tick(self) -> None:
        server = self.server
        assert server is not None
        now = time.monotonic()
        for slot, since in list(self.gone.items()):
            if now - since > REJOIN_SECONDS:
                server.leave(slot)
                del self.gone[slot]
        server.step()
        if server.tick % SNAPSHOT_EVERY == 0 or server.world.result is not None:
            self.show(now)
        if not self.verified:
            if server.tick % CHECKPOINT_EVERY == 0:
                data = server.checkpoint()
                self.broadcast(data)
                self.spawn(self.tell({"t": "match.mark", "match": self.id, "generation": self.generation, "tick": server.tick,
                                      "digest": server.world.digest()}))
            if server.world.result is not None:
                result = server.world.result.to_wire()
                self.broadcast(wire.encode(wire.RESULT, self.generation, result))
                self.finish(result)
                self.spawn(self.tell({"t": "match.practice_over", "match": self.id}))
        elif server.world.result is not None:
            self.note = "Checking the result…"

    def show(self, now: float) -> None:
        assert self.server is not None
        for slot in (self.slot, *self.welcomed):
            events = self.server.take_events(slot)
            snap = self.server.snapshot(slot)
            if slot == self.slot:
                self.client.on_snapshot(wire.decode(snap), now)
                if events:
                    self.client.on_events(wire.decode(events))
            elif (link := self.links.get(slot)) is not None:
                link.send(snap)
                if events:
                    link.send(events)

    def broadcast(self, data: bytes) -> None:
        for slot in self.welcomed:
            if (link := self.links.get(slot)) is not None:
                link.send(data)

    def begin(self) -> None:
        self.phase, self.note = "playing", ""
        self.begun_at = self.begun_at or time.monotonic()
        self.lost_since = 0.0
        self.send_worker(wire.encode(wire.BEGIN, self.generation))
        if not self.verified:
            self.spawn(self.tell({"t": "match.begin", "match": self.id}))
        self.broadcast(wire.encode(wire.RESUME, self.generation, self.server.tick if self.server else 0))

    def left(self, slot: int) -> None:
        """The backend says a pilot left for good."""
        if self.server is not None and slot in self.server.books:
            self.server.leave(slot)
            self.gone.pop(slot, None)

    # --- watching the lines ---
    def watch(self, now: float) -> None:
        clock = time.monotonic()
        if self.phase in ("over", "failed"):
            return
        if self.server is not None:
            for slot in list(self.welcomed):
                if clock - self.heard.get(slot, clock) > PEER_QUIET:
                    self.on_closed(slot)
            if self.phase == "waiting" and (not self.verified or self.worker_ok):
                waited = clock - self.launched
                missing = self.gone.keys() & self.expected if self.migrations else self.gone
                if not missing or waited > (6 if self.migrations else GATHER_SECONDS):
                    if self.gone and not self.migrations and len(self.gone) == len(self.config["roster"]) - 1 and len(self.config["roster"]) > 1:
                        self.fail("Nobody else could connect.")
                        return
                    self.begin()
            elif self.phase == "waiting" and clock - self.launched > 30:
                self.fail("The match server can't be reached.")
            return
        if self.dedicated:
            quiet = clock - self.heard.get(-1, self.launched) > QUIET_SECONDS
            if quiet and self.phase == "playing":
                self.phase, self.note, self.lost_since = "frozen", "Connection lost. Reconnecting…", clock
        elif not self.takeover:
            quiet_for = clock - self.heard.get(self.host, self.launched)
            if quiet_for > QUIET_SECONDS and self.phase == "playing":
                self.phase, self.note, self.lost_since = "frozen", "The host was lost. Finding another…", clock
            if self.phase in ("connecting", "waiting", "frozen"):
                link = self.links.get(self.host)
                since = clock - self.last_offer
                if link is None or link.closed or (since > 12 and not link.opened) or (self.phase == "frozen" and since > 8):
                    if since > 2:
                        self.last_offer = clock
                        self.spawn(self.connect_host())
                patience = QUIET_SECONDS if self.host_spoke else TAKEOVER_SECONDS
                if self.phase == "frozen" and clock - self.last_report > 1.5 and clock - self.launched > patience and quiet_for > QUIET_SECONDS:
                    self.last_report = clock
                    tick, digest = (self.checkpoint[0], self.checkpoint[2]) if self.checkpoint else (0, "")
                    self.spawn(self.tell({"t": "host.lost", "match": self.id, "generation": self.generation, "tick": tick, "digest": digest}))
        if self.phase == "frozen" and self.lost_since and clock - self.lost_since > LOST_SECONDS:
            self.fail("The match couldn't be recovered. Nothing was lost or won.")

    # --- links to other pilots ---
    def link_to(self, slot: int) -> PeerLink:
        old = self.links.pop(slot, None)
        if old is not None:
            self.spawn(old.close())
        link = PeerLink(slot, self.ice, self.relay_only, self.on_message, self.on_opened, self.on_closed)
        self.links[slot] = link
        return link

    async def connect_host(self) -> None:
        self.last_offer = time.monotonic()
        host, generation = self.host, self.generation
        link = self.link_to(host)
        desc = await link.offer()
        if link is self.links.get(host) and generation == self.generation:
            await self.tell({"t": "signal", "match": self.id, "generation": generation, "to": host, "desc": desc})

    async def on_signal(self, m: dict) -> None:
        """A connection description, relayed by the backend, which vouches for who sent it."""
        if m["generation"] != self.generation:
            if m["generation"] > self.generation:
                self.early.append(m)
            return
        slot, desc = m["from"], m["desc"]
        if self.relay_only and leaks(desc.get("sdp", "")):
            return
        if desc["type"] == "offer" and self.host == self.slot:
            link = self.link_to(slot)
            self.welcomed.discard(slot)
            answer = await link.answer(desc)
            await self.tell({"t": "signal", "match": self.id, "generation": self.generation, "to": slot, "desc": answer})
        elif desc["type"] == "answer" and slot == self.host and slot in self.links:
            await self.links[slot].accept(desc)

    def on_opened(self, slot: int) -> None:
        """Each side shows the other its ticket before anything else is listened to."""
        self.links[slot].send(wire.encode(wire.HELLO, self.generation, {"ticket": self.peer_ticket, "build": BUILD, "protocol": wire.PROTOCOL_VERSION}))

    def on_closed(self, slot: int) -> None:
        self.welcomed.discard(slot)
        if self.server is not None and slot not in self.gone and slot in self.server.books and not self.server.world.ships[slot].gone_player:
            self.gone[slot] = time.monotonic()
        link = self.links.get(slot)
        if link is not None and not link.closed:
            self.links.pop(slot)
            if not self.stopped:
                self.spawn(link.close())

    def check_hello(self, slot: int, body: Any) -> None:
        if not isinstance(body, dict) or body.get("protocol") != wire.PROTOCOL_VERSION or body.get("build") != BUILD:
            raise wire.ProtocolError("another version")
        ticket = tickets.verify(self.launch["public_key"], tickets.PEER, body.get("ticket", ""))
        role = "host" if slot == self.host else "peer"
        if (ticket.match, ticket.slot, ticket.roster, ticket.build) != (self.id, slot, self.digest, BUILD) or (role == "host" and ticket.role != "host"):
            raise wire.ProtocolError("that ticket is for someone else")

    def on_message(self, slot: int, data: bytes) -> None:
        try:
            m = wire.decode(data)
            if slot not in self.welcomed:
                if m[0] == wire.HELLO:
                    self.check_hello(slot, m[2] if len(m) > 2 else None)
                    self.welcomed.add(slot)
                    self.heard[slot] = time.monotonic()
                    if self.server is not None:
                        self.gone.pop(slot, None)
                        self.links[slot].send(wire.encode(wire.WELCOME, self.generation, {"tick": self.server.tick, "state": self.phase}))
                        if not self.verified and self.server.tick:
                            self.links[slot].send(self.server.checkpoint())
                return
            if m[1] != self.generation:
                self.client.stale += 1
                return
            self.heard[slot] = time.monotonic()
            if m[0] == wire.PING:
                self.links[slot].send(wire.encode(wire.PONG, self.generation, *m[2:3]))
            elif m[0] == wire.PONG:
                self.rtt = smooth(self.rtt, m[2])
            elif self.server is not None:
                if m[0] == wire.INPUT:
                    self.server.receive(slot, *wire.check_inputs(m))
                    if self.server.books[slot].refused > 2000:
                        self.on_closed(slot)
            elif slot == self.host:
                self.from_host(m)
        except (wire.ProtocolError, IndexError, TypeError, KeyError):
            self.bad += 1
            if self.bad > 200 and self.server is not None:
                self.bad = 0
                self.on_closed(slot)

    def from_host(self, m: list) -> None:
        kind = m[0]
        if kind == wire.SNAPSHOT:
            self.client.on_snapshot(m, time.monotonic())
            if self.phase in ("connecting", "waiting", "frozen"):
                self.playing()
        elif kind == wire.EVENTS:
            self.client.on_events(m)
        elif kind == wire.CHECKPOINT and not self.verified:
            tick, state = read_checkpoint(m)
            self.checkpoint = (tick, state, hashlib.sha256(m[3]).hexdigest()[:32])
        elif kind == wire.WELCOME and self.phase == "connecting":
            self.phase, self.note = "waiting", "Waiting for the others…"
        elif kind == wire.RESUME:
            self.playing()
        elif kind == wire.RESULT and not self.verified and isinstance(m[2], dict):
            self.finish(m[2])

    def playing(self) -> None:
        self.host_spoke = True
        self.phase, self.note, self.lost_since = "playing", "", 0.0
        self.begun_at = self.begun_at or time.monotonic()

    def finish(self, result: dict) -> None:
        self.result, self.phase, self.note = result, "over", ""

    # --- another host ---
    def new_host(self, m: dict) -> None:
        """The backend named a new host. Whatever the old one still says is from another generation, and ignored."""
        if m["generation"] <= self.generation or self.phase in ("over", "failed"):
            return
        self.generation, self.host, self.ice, self.peer_ticket = m["generation"], m["host"], m["ice"], m["peer_ticket"]
        self.migrations += 1
        self.expected, self.host_spoke = set(m.get("online", ())), False
        self.server = None
        for slot in list(self.links):
            self.spawn(self.links.pop(slot).close())
        self.welcomed.clear()
        self.heard.clear()
        self.client.new_generation(self.generation)
        self.phase, self.lost_since, self.launched = "frozen", time.monotonic(), time.monotonic()
        self.last_offer = -99.0
        self.note = "You are the new host. Resuming…" if self.host == self.slot else "A new host is taking over…"
        if self.host == self.slot:
            if self.verified:
                self.takeover = True  # the worker sends the moment to go on from
            elif self.checkpoint is not None and self.checkpoint[0] == m["checkpoint"]:
                self.take_over(self.checkpoint[0], self.checkpoint[1])
            else:
                self.fail("The match couldn't be recovered. Nothing was lost or won.")
                return
        for early in [e for e in self.early if e["generation"] == self.generation]:
            self.early.remove(early)
            self.spawn(self.on_signal(early))

    def take_over(self, tick: int, state: dict) -> None:
        self.takeover = False
        self.become_host()
        assert self.server is not None
        self.server.world.load(state)
        self.note = "Waiting for the others…"

    # --- the worker ---
    def send_worker(self, data: bytes) -> None:
        if self.worker_ok and self.worker is not None:
            self.spawn(self._send_worker(data))

    async def _send_worker(self, data: bytes) -> None:
        try:
            assert self.worker is not None
            await self.worker.send(data)
        except (websockets.ConnectionClosed, AssertionError):
            pass

    def send_host(self, data: bytes) -> None:
        if not self.dedicated and self.server is None and self.host in self.welcomed and self.host in self.links:
            self.links[self.host].send(data)

    async def worker_line(self) -> None:
        """The line to the trusted worker, reopened if it breaks (with a fresh ticket: the old one may have run out)."""
        ticket, tries = self.launch["worker_ticket"], 0
        url = self.launch["worker_url"].rstrip("/") + "/play"
        while not self.stopped and self.phase not in ("over", "failed"):
            try:
                async with websockets.connect(url, max_size=wire.MAX_RELIABLE + 1024, open_timeout=8, compression=None) as link:
                    await link.send(wire.encode(wire.HELLO, self.generation, {"ticket": ticket, "build": BUILD, "protocol": wire.PROTOCOL_VERSION}))
                    self.worker = link
                    async for data in link:
                        self.worker_ok, tries = True, 0
                        self.from_worker(data)
                        if self.phase == "over":
                            return
            except (OSError, websockets.WebSocketException):
                pass
            self.worker_ok, self.worker = False, None
            tries += 1
            if tries > 30:
                self.fail("The match server can't be reached.")
                return
            await asyncio.sleep(min(3, 0.4 * tries))
            fresh = await self.fresh_ticket()
            if fresh == "closed":
                await asyncio.sleep(1)
                if self.phase not in ("over", "failed"):
                    self.fail("The match has ended.")
                return
            ticket = fresh or ticket

    fresh_ticket: Callable[[], Awaitable[str | None]]

    def from_worker(self, data: bytes | str) -> None:
        try:
            m = wire.decode(data)
            if m[0] == wire.PONG:
                self.worker_rtt = smooth(self.worker_rtt, m[2])
                if self.dedicated:
                    self.rtt = self.worker_rtt
                    self.heard[-1] = time.monotonic()
            elif m[0] == wire.RESULT:
                self.finish(m[2])
            elif m[0] == wire.CHECKPOINT:
                self.on_checkpoint(m)
            elif self.dedicated:
                self.heard[-1] = time.monotonic()
                if m[0] == wire.SNAPSHOT:
                    self.client.on_snapshot(m, time.monotonic())
                    if self.phase != "playing":
                        self.playing()
                elif m[0] == wire.EVENTS:
                    self.client.on_events(m)
                elif m[0] == wire.WELCOME and self.phase == "connecting":
                    self.phase, self.note = "waiting", "Waiting for the others…"
        except (wire.ProtocolError, IndexError, TypeError):
            self.bad += 1

    def on_checkpoint(self, m: list) -> None:
        tick, state = read_checkpoint(m)
        if self.takeover and m[1] == self.generation:
            self.take_over(tick, state)
        elif self.server is not None and m[1] == self.generation:
            error = self.server.adopt(tick, state)
            self.divergence = max(self.divergence * 0.8, error)


def smooth(old: float, stamp: Any) -> float:
    if type(stamp) is not int:
        return old
    ms = ((int(asyncio.get_running_loop().time() * 1000) & 0x7FFFFFFF) - stamp) & 0x7FFFFFFF
    return old if ms > 10_000 else ms if not old else old + (ms - old) * 0.25
