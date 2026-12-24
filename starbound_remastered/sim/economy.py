"""The galactic economy (SH-012): supply and demand, regional prices and market events over time.

**Stock and equilibrium.** Each station keeps a stock of every item it trades.
Stock relaxes exponentially (time constant ``RELAX_SECONDS``) towards an
*equilibrium* set by:

* what the station kind produces or consumes (``StationKindDef.supply``): a
  refinery sits on piles of volatiles and is always short of ore;
* a slow, seeded drift per station and item (about ±20% over roughly 40
  minutes), so prices move even in quiet times;
* **market events:** shortages and gluts that hit a whole region for a few
  minutes ("refinery fire in the Korva Reach: iron shortage").

Player trades move the stock directly; the market then recovers over time.
So selling a hundred units of iron in one place crashes its price there, and
the price comes back about ten minutes later.

**Price.** The mid price is the item's base value × a regional factor (smooth
noise across the galaxy per resource category, ±25%) × a small fixed
per-station factor × scarcity, ``sqrt(neutral stock / current stock)``,
clamped to 0.45–2.6. Stations sell above and buy below the mid price
(``content/stations.py``), and every unit is priced at the stock level it
leaves, so bulk trades walk the price.

**Lazy simulation.** Nothing is ticked for stations the player isn't at.
When a station's market is read, its stock is brought up to date from the
last time it was touched, one minute-long block of game time at a time (so
events and drift are followed, and the result does not depend on how often it
is read). History older than eight time constants collapses to the equilibrium. Everything is deterministic
from the universe seed, the station and game time; only player trades add
state. That state is bounded: one entry per station visited.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from pygame.math import Vector2

from starbound_remastered.sim.scale import SECTOR_SIZE

from starbound_remastered.content.items import item
from starbound_remastered.content.resources import RESOURCE_LIST, resource
from starbound_remastered.content.stations import StationKindDef
from starbound_remastered.core.rng import rng_for, string_seed, unit_float, value_noise
from starbound_remastered.sim.universe import names

RELAX_SECONDS = 600.0  # resources drift back towards equilibrium with this time constant
EQUIPMENT_RELAX_SECONDS = 1200.0  # shipyards restock more slowly
CATCH_UP_STEP = 60.0  # the equilibrium is held constant over fixed blocks of game time this long
FORGET_AFTER = 8.0  # time constants: older history (< 0.04% left) collapses to the equilibrium
NEUTRAL_STOCK = 100.0  # stock at which a common resource trades at its base value
NEUTRAL_STOCK_RARE = 12.0  # ... and a rare one (base value >= RARE_VALUE)
RARE_VALUE = 50
SCARCITY_RANGE = (0.45, 2.6)
DRIFT = 0.2  # ±20% slow wander of each equilibrium
DRIFT_PERIOD = (1800.0, 3600.0)  # seconds, per station and item
REGION_VARIATION = 0.25
REGION_SCALE = 40000.0 / 6144.0 * SECTOR_SIZE  # m: size of regional price features (about 6.5 sectors)
STATION_VARIATION = 0.08

EVENT_PERIOD = 300.0  # a region rolls for a new event this often
EVENT_CHANCE = 0.35
EVENT_MAX_EPOCHS = 3  # events last 1-3 periods
EVENT_CELL = 4 * SECTOR_SIZE  # m: a region is 4×4 sectors
SHORTAGE_FACTOR = 0.25
GLUT_FACTOR = 3.0
SHORTAGE_CAUSES = ("MINING ACCIDENT", "REFINERY FIRE", "PIRATE RAIDS ON CONVOYS", "QUARANTINE", "LABOUR STRIKE")
EVENT_CACHE_SIZE = 4096
GLUT_CAUSES = ("RICH NEW STRIKE", "CONVOY ARRIVAL", "OVERPRODUCTION", "SALVAGE HAUL")


@dataclass(frozen=True)
class MarketEvent:
    id: str
    kind: str  # shortage | glut
    resource: str
    cause: str
    region: str
    cell: tuple[int, int]
    start: float
    end: float

    @property
    def factor(self) -> float:
        return SHORTAGE_FACTOR if self.kind == "shortage" else GLUT_FACTOR

    @property
    def headline(self) -> str:
        what = f"{resource(self.resource).name.upper()} {'SHORTAGE' if self.kind == 'shortage' else 'GLUT'}"
        return f"{what}: {self.cause} IN THE {self.region}"


@dataclass
class MarketEntry:
    stock: float
    updated: float  # game time the stock was last brought up to date


@dataclass
class StationMarket:
    station_id: str
    seed: int
    kind: StationKindDef
    position: Vector2  # the system's position (prices are regional)
    entries: dict[str, MarketEntry] = field(default_factory=dict)


def neutral_stock(item_id: str) -> float:
    definition = item(item_id)
    if definition.category == "equipment":
        return 2.0
    return NEUTRAL_STOCK_RARE if definition.value >= RARE_VALUE else NEUTRAL_STOCK


class Economy:
    def __init__(self, seed: int) -> None:
        self.seed = seed & 0xFFFFFFFF
        self.markets: dict[str, StationMarket] = {}
        self._events: dict[tuple[tuple[int, int], int], MarketEvent | None] = {}

    # Markets ---------------------------------------------------------------------------------------
    def market(self, station, system_pos: Vector2, kind: StationKindDef, now: float) -> StationMarket:  # type: ignore[no-untyped-def]
        """The market of a station, created at its equilibrium the first time it is needed."""
        market = self.markets.get(station.id)
        if market is None:
            market = StationMarket(station.id, station.seed & 0xFFFFFFFF, kind, Vector2(system_pos))
            items = [r.id for r in RESOURCE_LIST if r.category in kind.stocked] + list(kind.equipment)
            for item_id in items:
                start = self.equilibrium(market, item_id, now)
                if item(item_id).category == "resource":
                    start *= 0.7 + 0.6 * unit_float(market.seed, string_seed(item_id), 0x57A)
                market.entries[item_id] = MarketEntry(start, now)
            self.markets[station.id] = market
        return market

    # Equilibrium and stock ----------------------------------------------------------------------------
    def equilibrium(self, market: StationMarket, item_id: str, now: float) -> float:
        definition = item(item_id)
        if definition.category == "equipment":
            return float(1 + int(unit_float(market.seed, string_seed(item_id), 0xE9) * 3))  # 1-3 in stock
        res = resource(item_id)
        level = neutral_stock(item_id) * market.kind.supply.get(res.category, 1.0)
        key = string_seed(item_id)
        period = DRIFT_PERIOD[0] + (DRIFT_PERIOD[1] - DRIFT_PERIOD[0]) * unit_float(market.seed, key, 0xD1)
        phase = unit_float(market.seed, key, 0xD2) * 2 * math.pi
        level *= 1.0 + DRIFT * math.sin(2 * math.pi * now / period + phase)
        for event in self.events_at(market.position, now):
            if event.resource == item_id:
                level *= event.factor
        return level

    def stock(self, market: StationMarket, item_id: str, now: float) -> float:
        """Current stock, brought up to date (and stored) for game time ``now``."""
        entry = market.entries.get(item_id)
        if entry is None:
            return 0.0
        if now <= entry.updated:
            return entry.stock
        tau = EQUIPMENT_RELAX_SECONDS if item(item_id).category == "equipment" else RELAX_SECONDS
        t = entry.updated
        if now - t > FORGET_AFTER * tau:  # long gone: history has washed out
            t = now - FORGET_AFTER * tau
            entry.stock = self.equilibrium(market, item_id, t)
        # Blocks are aligned to game time, so the result does not depend on how often the market is read.
        while t < now:
            block = math.floor(t / CATCH_UP_STEP)
            end = min(now, (block + 1) * CATCH_UP_STEP)
            target = self.equilibrium(market, item_id, (block + 0.5) * CATCH_UP_STEP)
            entry.stock = target + (entry.stock - target) * math.exp(-(end - t) / tau)
            t = end
        entry.updated = now
        return entry.stock

    def change_stock(self, market: StationMarket, item_id: str, delta: float, now: float) -> None:
        stock = self.stock(market, item_id, now)
        if stock + delta < -1e-9:
            raise ValueError("stock cannot go negative")
        market.entries[item_id].stock = max(0.0, stock + delta)

    # Prices ------------------------------------------------------------------------------------------------
    def region_factor(self, position: Vector2, category: str) -> float:
        n = value_noise(self.seed ^ string_seed(category), position.x / REGION_SCALE, position.y / REGION_SCALE)
        return 1.0 + REGION_VARIATION * (2 * n - 1)

    def mid_price(self, market: StationMarket, item_id: str, stock: float) -> float:
        """Mid-market price of one unit at the given stock level."""
        definition = item(item_id)
        local = 1.0 + STATION_VARIATION * (2 * unit_float(market.seed, string_seed(item_id), 0x9A1) - 1)
        if definition.category == "equipment":
            return definition.value * local
        scarcity = math.sqrt(neutral_stock(item_id) / max(stock, 0.5))
        scarcity = max(SCARCITY_RANGE[0], min(SCARCITY_RANGE[1], scarcity))
        return definition.value * self.region_factor(market.position, resource(item_id).category) * local * scarcity

    # Events -------------------------------------------------------------------------------------------------
    def region_name(self, cell: tuple[int, int]) -> str:
        return f"{names.word(rng_for(self.seed, 0x4E61, cell[0], cell[1]), 2, 2).upper()} REACH"

    @staticmethod
    def cell_of(position: Vector2) -> tuple[int, int]:
        return (math.floor(position.x / EVENT_CELL), math.floor(position.y / EVENT_CELL))

    def _event(self, cell: tuple[int, int], epoch: int) -> MarketEvent | None:
        key = (cell, epoch)
        if key not in self._events:
            if len(self._events) > EVENT_CACHE_SIZE:
                self._events.clear()
            self._events[key] = self._roll_event(cell, epoch)
        return self._events[key]

    def _roll_event(self, cell: tuple[int, int], epoch: int) -> MarketEvent | None:
        rng = rng_for(self.seed, 0xE7E7, cell[0], cell[1], epoch)
        if rng.random() >= EVENT_CHANCE:
            return None
        kind = "shortage" if rng.random() < 0.55 else "glut"
        common = [r for r in RESOURCE_LIST if r.base_value < RARE_VALUE]
        res = rng.choice(common)
        cause = rng.choice(SHORTAGE_CAUSES if kind == "shortage" else GLUT_CAUSES)
        length = rng.randint(1, EVENT_MAX_EPOCHS)
        start = epoch * EVENT_PERIOD
        return MarketEvent(f"{cell[0]}:{cell[1]}:{epoch}", kind, res.id, cause, self.region_name(cell), cell, start,
                           start + length * EVENT_PERIOD)

    def events_at(self, position: Vector2, now: float) -> list[MarketEvent]:
        """Events affecting the region containing ``position`` at game time ``now``."""
        return self.events_in_cell(self.cell_of(position), now)

    def events_in_cell(self, cell: tuple[int, int], now: float) -> list[MarketEvent]:
        epoch = math.floor(now / EVENT_PERIOD)
        found = []
        for e in range(epoch - EVENT_MAX_EPOCHS + 1, epoch + 1):
            event = self._event(cell, e)
            if event is not None and event.start <= now < event.end:
                found.append(event)
        return found

    def events_near(self, position: Vector2, now: float, cells: int = 1) -> list[MarketEvent]:
        """Events in the region around ``position`` and its neighbours (the station news feed)."""
        cx, cy = self.cell_of(position)
        found = []
        for dy in range(-cells, cells + 1):
            for dx in range(-cells, cells + 1):
                found += self.events_in_cell((cx + dx, cy + dy), now)
        home = (cx, cy)
        return sorted(found, key=lambda e: (e.cell != home, e.end))
