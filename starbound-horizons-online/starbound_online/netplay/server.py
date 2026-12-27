"""Running a match for others. The peer host, the verifier and the ranked worker all use this; none of it knows a transport."""

from __future__ import annotations

from collections import deque

from ..protocol import snapshots, wire
from ..simulation.presets import make_world
from ..simulation.ships import IDLE, TICK_RATE, Input
from ..simulation.world import PilotSpec, World

SNAPSHOT_EVERY = 2  # ticks: 15 a second
HISTORY = 12 * TICK_RATE
MAX_LEAD = 45  # ticks ahead of the match an input may be
REPEAT = 8  # ticks a missing input is taken to be the last one again; then the controls are let go


class InputBook:
    """One pilot's inputs by tick. The first input for a tick stands: nobody rewrites what they did."""

    def __init__(self) -> None:
        self.known: dict[int, Input] = {}
        self.newest = 0
        self.last: tuple[int, Input] = (0, IDLE)
        self.missed = self.late = self.refused = 0

    def add(self, first: int, inputs: list[Input], now: int) -> None:
        for i, item in enumerate(inputs):
            tick = first + i
            if tick in self.known:
                continue
            if tick > now + MAX_LEAD or tick <= now - HISTORY:
                self.refused += 1
                continue
            if tick <= now:
                self.late += 1  # too late to count here, but it helps when replaying from a checkpoint
            self.known[tick] = item
            self.newest = max(self.newest, tick)

    def take(self, tick: int) -> Input:
        item = self.known.get(tick)
        if item is not None:
            self.last = (tick, item)
            return item
        self.missed += 1
        return self.last[1] if tick - self.last[0] <= REPEAT else IDLE

    def trim(self, now: int) -> None:
        for tick in [t for t in self.known if t < now - HISTORY]:
            del self.known[tick]


class MatchServer:
    def __init__(self, config: dict, generation: int = 1) -> None:
        self.config = config
        self.roster = [PilotSpec.from_wire(p) for p in config["roster"]]
        self.world: World = make_world(config["preset"], config["seed"], self.roster)
        self.generation = generation
        self.books = {p.slot: InputBook() for p in self.roster}
        self.events: dict[int, list] = {p.slot: [] for p in self.roster}  # for each pilot, waiting to go out
        self.departures: deque[tuple[int, int]] = deque()  # (tick, slot): replayed like inputs
        self.corrections = 0
        self.worst_error = 0.0

    @property
    def tick(self) -> int:
        return self.world.tick

    def receive(self, slot: int, first: int, inputs: list[Input]) -> None:
        self.books[slot].add(first, inputs, self.world.tick)

    def ready(self, tick: int, slots: set[int]) -> bool:
        """Whether every one of these pilots' inputs for a tick has come."""
        return all(tick in self.books[s].known for s in slots)

    def leave(self, slot: int) -> None:
        self.departures.append((self.world.tick, slot))
        self.world.leave(slot)

    def step(self) -> None:
        tick = self.world.tick + 1
        self.world.step({slot: book.take(tick) for slot, book in self.books.items()})
        for slot, waiting in self.events.items():
            waiting += snapshots.events_for(self.world, slot)
        if tick % 60 == 0:
            for book in self.books.values():
                book.trim(tick)

    def snapshot(self, slot: int) -> bytes:
        blob = snapshots.encode_snapshot(self.world, slot, self.books[slot].newest - self.world.tick)
        return wire.encode(wire.SNAPSHOT, self.generation, blob)

    def take_events(self, slot: int) -> bytes | None:
        waiting, self.events[slot] = self.events[slot], []
        return wire.encode(wire.EVENTS, self.generation, self.world.tick, waiting[-200:]) if waiting else None

    def checkpoint(self) -> bytes:
        return wire.encode(wire.CHECKPOINT, self.generation, self.world.tick, self.world.pack())

    def adopt(self, tick: int, state: dict) -> float:
        """Take an authoritative checkpoint, then play the ticks since again. Returns how far off the ships were."""
        now = self.world.tick
        before = {s.id: (s.x, s.y) for s in self.world.pilots()}
        self.world.load(state)
        for left_at, slot in self.departures:
            if left_at <= tick:
                self.world.leave(slot)
        while self.world.tick < now and self.world.result is None:
            at = self.world.tick + 1
            for left_at, slot in self.departures:
                if left_at == self.world.tick and left_at > tick:
                    self.world.leave(slot)
            self.world.step({slot: self._again(book, at) for slot, book in self.books.items()})
        self.world.events = []
        error = max((abs(s.x - before[s.id][0]) + abs(s.y - before[s.id][1]) for s in self.world.pilots()), default=0.0)
        if tick <= now and error > 1.0:
            self.corrections += 1
            self.worst_error = max(self.worst_error, error)
        return error

    @staticmethod
    def _again(book: InputBook, tick: int) -> Input:
        for back in range(REPEAT + 1):
            item = book.known.get(tick - back)
            if item is not None:
                return item
        return IDLE
