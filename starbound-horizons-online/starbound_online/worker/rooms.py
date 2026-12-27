"""One match on a trusted worker.

``authority``: a ranked match. The worker's simulation is the match; pilots send inputs and get snapshots.

``judge``: a peer-hosted match that may pay out. A pilot hosts the live game, and every pilot also sends their inputs here.
The worker plays the same seed, rules and inputs itself, a moment behind, and only what *it* finds is ever rewarded. Its
checkpoints put the host right wherever the two differ.
"""

from __future__ import annotations

import asyncio
import time
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from ..logs import log
from ..netplay.server import SNAPSHOT_EVERY, MatchServer
from ..protocol import wire
from ..protocol.tickets import Ticket
from ..simulation.ships import TICK_RATE

DEADLINE = 15  # ticks (half a second) a judged tick waits for the inputs of everyone still connected
CHECKPOINT_EVERY = 45  # ticks
CONNECT_SECONDS = 25.0
BEGIN_SECONDS = 40.0
HANDOVER_SECONDS = 20.0
MAX_RATE = 90  # messages a second from one pilot
MAX_FAULTS = 40
RECORDED = {"wave", "scanned", "tow", "banked", "extracted", "downed", "restarted", "lost", "stolen", "delivered", "destroyed", "left", "over", "sudden_death"}


@dataclass
class Seat:
    """One pilot's connection: a queue of messages that must arrive, and room for just the newest snapshot."""

    send: Callable[[bytes], Awaitable[None]]
    close: Callable[[int], Awaitable[None]]
    reliable: deque[bytes] = field(default_factory=deque)
    snapshot: bytes | None = None
    wake: asyncio.Event = field(default_factory=asyncio.Event)
    faults: int = 0
    window: float = 0.0
    count: int = 0
    skipped: int = 0  # snapshots replaced before they could be sent

    def queue(self, data: bytes) -> None:
        if len(self.reliable) < 600:
            self.reliable.append(data)
            self.wake.set()

    def offer(self, data: bytes) -> None:
        self.skipped += self.snapshot is not None
        self.snapshot = data
        self.wake.set()

    async def pump(self) -> None:
        while True:
            await self.wake.wait()
            self.wake.clear()
            while self.reliable or self.snapshot is not None:
                if self.reliable:
                    data = self.reliable.popleft()
                else:
                    data, self.snapshot = self.snapshot, None
                await self.send(data)  # type: ignore[arg-type]

    def allow(self, now: float) -> bool:
        if now - self.window >= 1:
            self.window, self.count = now, 0
        self.count += 1
        return self.count <= MAX_RATE


class Room:
    def __init__(self, order: dict, clock: Callable[[], float] = time.monotonic) -> None:
        self.id: str = order["match"]
        self.config: dict = order["config"]
        self.authority: bool = order["authority"]
        self.accounts = {int(k): v for k, v in order["accounts"].items()}
        self.host: int = order["host"]
        self.rejoin: float = order["rejoin"]
        self.digest = wire.config_digest(self.config)
        self.server = MatchServer(self.config, order["generation"])
        self.clock = clock
        self.seats: dict[int, Seat] = {}
        self.away: dict[int, float] = {slot: clock() for slot in self.accounts}  # since when each pilot has been missing
        self.met: set[int] = set()  # who has ever connected
        self.state = "waiting"  # waiting, running, paused, done
        self.since = clock()
        self.start = 0.0
        self.log: list[list] = []
        self.failed = ""
        self.announced = False  # whether the backend was told that play began
        self.busy = 0.0  # seconds spent simulating
        self.steps = 0
        self.bytes_in = self.bytes_out = 0

    # --- connections ---
    def admit(self, ticket: Ticket) -> None:
        """Raise unless this ticket is for this very match and seat."""
        if ticket.match != self.id or ticket.roster != self.digest or ticket.build != self.config["build"]:
            raise wire.ProtocolError("ticket is for another match")
        if self.accounts.get(ticket.slot) != ticket.account or ticket.generation > self.server.generation:
            raise wire.ProtocolError("ticket is for another seat")
        if self.state == "done" or self.server.world.ships[ticket.slot].gone_player:
            raise wire.ProtocolError("that seat is closed")

    async def join(self, slot: int, seat: Seat) -> None:
        old = self.seats.get(slot)
        self.seats[slot] = seat
        self.met.add(slot)
        self.away.pop(slot, None)
        if old is not None:
            await old.close(4001)
        seat.queue(wire.encode(wire.WELCOME, self.server.generation, {"tick": self.server.tick, "state": self.state}))
        if not self.authority and self.server.tick:
            seat.queue(self.server.checkpoint())

    def drop(self, slot: int, seat: Seat) -> None:
        if self.seats.get(slot) is seat:
            del self.seats[slot]
            self.away[slot] = self.clock()

    def receive(self, slot: int, seat: Seat, data: bytes) -> None:
        self.bytes_in += len(data)
        if not seat.allow(self.clock()):
            raise wire.ProtocolError("too many messages")
        message = wire.decode(data)
        kind, generation = message[0], message[1]
        if kind == wire.PING:
            seat.queue(wire.encode(wire.PONG, self.server.generation, *message[2:3]))
        elif generation != self.server.generation:
            return  # from before a host change
        elif kind == wire.INPUT:
            if self.state == "running":
                self.server.receive(slot, *wire.check_inputs(message))
        elif kind == wire.BEGIN:
            if not self.authority and slot == self.host and self.state in ("waiting", "paused"):
                self.begin()
        else:
            raise wire.ProtocolError("unexpected message")

    # --- the match ---
    def begin(self) -> None:
        self.state = "running"
        self.start = self.clock() - self.server.tick / TICK_RATE
        self.since = self.clock()

    def hand_over(self, generation: int, host: int) -> None:
        """A new host. Play on as far as everyone's inputs reach, stop there, and send that moment to all."""
        if self.authority or self.state == "done" or generation <= self.server.generation:
            return
        if self.state == "running":
            present = self.playing()
            while present and self.server.world.result is None and self.server.ready(self.server.tick + 1, present):
                self.step()
        for book in self.server.books.values():  # beyond that moment, everyone starts afresh
            book.known = {t: i for t, i in book.known.items() if t <= self.server.tick}
            book.newest = self.server.tick
        self.server.generation, self.host = generation, host
        self.state, self.since = "paused", self.clock()
        self.broadcast(self.server.checkpoint())

    def playing(self) -> set[int]:
        return {s for s in self.seats if not self.server.world.ships[s].gone_player}

    def leave(self, slot: int) -> None:
        if slot in self.accounts:
            self.server.leave(slot)

    def broadcast(self, data: bytes) -> None:
        for seat in self.seats.values():
            self.bytes_out += len(data)
            seat.queue(data)

    def step(self) -> None:
        begun = time.perf_counter()
        self.server.step()
        self.busy += time.perf_counter() - begun
        self.steps += 1
        self.log += [[self.server.tick, *e] for e in self.server.world.events if e[0] in RECORDED]

    def update(self) -> str:
        """Do whatever is due. Returns ``"started"``, ``"over"``, ``"failed"`` or ``""``."""
        now, news = self.clock(), ""
        if self.state == "waiting":
            if self.authority and len(self.seats) == len(self.accounts):
                self.begin()
            elif now - self.since > (CONNECT_SECONDS if self.authority else BEGIN_SECONDS):
                return self.fail("Not everyone connected in time.")
            else:
                return ""
        elif self.state == "paused":
            return self.fail("The new host didn't take over in time.") if now - self.since > HANDOVER_SECONDS else ""
        elif self.state == "done":
            return ""
        if not self.announced:
            self.announced, news = True, "started"
        for slot, since in list(self.away.items()):
            if now - since > self.rejoin and not self.server.world.ships[slot].gone_player:
                self.leave(slot)
        due = int((now - self.start) * TICK_RATE)
        present = self.playing()
        for _ in range(TICK_RATE * 2):  # catching up after a stall is spread out, so other rooms get a turn
            tick = self.server.tick + 1
            if self.server.world.result is not None or tick > due:
                break
            if not self.authority and due - tick < DEADLINE and not (present and self.server.ready(tick, present)):
                break
            self.step()
            if self.authority:
                self.show()
            elif self.server.tick % CHECKPOINT_EVERY == 0:
                self.broadcast(self.server.checkpoint())
        if self.server.world.result is not None:
            self.state = "done"
            self.show(everything=True)
            self.broadcast(wire.encode(wire.RESULT, self.server.generation, self.server.world.result.to_wire()))
            return "over"
        return news

    def show(self, everything: bool = False) -> None:
        if not self.authority or (self.server.tick % SNAPSHOT_EVERY and not everything):
            return
        for slot, seat in self.seats.items():
            data = self.server.snapshot(slot)
            seat.offer(data)
            events = self.server.take_events(slot)
            self.bytes_out += len(data) + len(events or b"")
            if events:
                seat.queue(events)

    def fail(self, why: str) -> str:
        self.state, self.failed = "done", why
        log("room", "match failed", match=self.id, reason=why)
        return "failed"
