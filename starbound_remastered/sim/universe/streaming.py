"""Sector streaming: load sectors around the player and unload distant ones.

Rings around the focus sector:

* **active** (radius ``active_radius``): must be present before the simulation
  uses them, so they are generated right away if missing. Normally they are
  already there because the prefetch ring got to them first.
* **prefetch** (radius ``prefetch_radius``): added to a bounded queue and
  generated a few per step, spreading the work over time.
* everything else is kept in an LRU cache of at most ``max_cached`` sectors.
  Beyond that it is evicted (unloaded). Since generation is deterministic, an
  evicted sector is just regenerated when it is needed again.
"""

from __future__ import annotations

import logging
import time
from collections import OrderedDict, deque
from collections.abc import Callable, Iterator
from dataclasses import dataclass

from starbound_remastered.sim.universe.objects import Sector, SectorCoord

log = logging.getLogger(__name__)

SectorFactory = Callable[[SectorCoord], Sector]
UnloadHook = Callable[[Sector], None]


@dataclass
class StreamingStats:
    generated: int = 0
    generated_sync: int = 0  # had to be built immediately (prefetch didn't get there first)
    evicted: int = 0
    cache_hits: int = 0
    last_generate_ms: float = 0.0


class SectorStreamer:
    def __init__(
        self,
        factory: SectorFactory,
        active_radius: int = 1,
        prefetch_radius: int = 2,
        max_cached: int = 49,
        max_queue: int = 32,
        on_unload: UnloadHook | None = None,
    ) -> None:
        if active_radius < 0 or prefetch_radius < active_radius:
            raise ValueError("need 0 <= active_radius <= prefetch_radius")
        must_hold = (2 * prefetch_radius + 1) ** 2
        if max_cached < must_hold:
            raise ValueError(f"max_cached must be at least {must_hold} to hold the prefetch area")
        self.factory = factory
        self.active_radius = active_radius
        self.prefetch_radius = prefetch_radius
        self.max_cached = max_cached
        self.max_queue = max_queue
        self.on_unload = on_unload
        self.focus: SectorCoord | None = None
        self._cache: OrderedDict[SectorCoord, Sector] = OrderedDict()
        self._queue: deque[SectorCoord] = deque()
        self._active: list[Sector] | None = None  # the active sectors, until the focus moves
        self.stats = StreamingStats()

    # Queries -----------------------------------------------------------------
    def __len__(self) -> int:
        return len(self._cache)

    def __contains__(self, coord: SectorCoord) -> bool:
        return coord in self._cache

    @property
    def queue_length(self) -> int:
        return len(self._queue)

    def loaded_coords(self) -> list[SectorCoord]:
        return list(self._cache)

    def peek(self, coord: SectorCoord) -> Sector | None:
        return self._cache.get(coord)

    def get(self, coord: SectorCoord) -> Sector:
        """Return a sector, generating it right away if it isn't loaded."""
        sector = self._cache.get(coord)
        if sector is not None:
            self._cache.move_to_end(coord)
            self.stats.cache_hits += 1
            return sector
        self.stats.generated_sync += 1
        return self._generate(coord)

    def active_sectors(self) -> Iterator[Sector]:
        """The sectors around the focus that the simulation reads from."""
        if self.focus is None:
            return iter(())
        if self._active is None:  # read many times a step; they stay loaded while the focus does
            self._active = [self.get(c) for c in self.focus.neighbours(self.active_radius)]
        return iter(self._active)

    # Streaming ------------------------------------------------------------------
    def set_focus(self, coord: SectorCoord) -> None:
        """Move the focus. Active sectors are loaded now and the prefetch ring is queued."""
        if coord == self.focus:
            return
        self.focus = coord
        self._active = None
        for c in coord.neighbours(self.active_radius):
            self.get(c)
        self._queue.clear()
        for c in coord.neighbours(self.prefetch_radius):
            if c not in self._cache and len(self._queue) < self.max_queue:
                self._queue.append(c)
        self._evict()

    def process(self, max_items: int = 1, budget_ms: float = 2.0) -> int:
        """Generate queued sectors, stopping at ``max_items`` or ``budget_ms``. Returns the number built."""
        built = 0
        start = time.perf_counter()
        while self._queue and built < max_items:
            coord = self._queue.popleft()
            if coord in self._cache:
                continue
            if self.focus is not None and self.focus.distance(coord) > self.prefetch_radius:
                continue  # stale request: the player has moved on
            self._generate(coord)
            built += 1
            if (time.perf_counter() - start) * 1000 >= budget_ms:
                break
        if built:
            self._evict()
        return built

    def _generate(self, coord: SectorCoord) -> Sector:
        t0 = time.perf_counter()
        sector = self.factory(coord)
        self.stats.last_generate_ms = (time.perf_counter() - t0) * 1000
        self.stats.generated += 1
        self._cache[coord] = sector
        self._cache.move_to_end(coord)
        return sector

    def _evict(self) -> None:
        if len(self._cache) <= self.max_cached:
            return
        protected = set(self.focus.neighbours(self.prefetch_radius)) if self.focus else set()
        for coord in list(self._cache):
            if len(self._cache) <= self.max_cached:
                break
            if coord in protected:
                continue
            sector = self._cache.pop(coord)
            self.stats.evicted += 1
            if self.on_unload is not None:
                try:
                    self.on_unload(sector)
                except Exception:  # noqa: BLE001 - a faulty hook must not break streaming
                    log.exception("Sector unload hook failed for %s", coord)

    def clear(self) -> None:
        self._cache.clear()
        self._queue.clear()
        self._active = None
        self.focus = None
