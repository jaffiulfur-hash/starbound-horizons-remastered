"""Docked at a space station (SH-011): services, the market, the equipment shop and missions.

:class:`StationVisit` wraps the space world and one station. Every transaction
is validated before anything changes and raises :class:`TradeError` (a short
message for the player) when refused, so credits, the station's stock and the
hold can never go negative. Stock and prices come from the galactic economy
(``SpaceWorld.economy``, SH-012), which survives sector streaming.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from starbound_remastered.content.items import item
from starbound_remastered.content.resources import RESOURCE_LIST, resource
from starbound_remastered.content.stations import BUY_MARGIN, EQUIPMENT_BUYBACK, SELL_MARGIN, STATION_KINDS
from starbound_remastered.content.upgrades import MAX_TIER, upgrade
from starbound_remastered.sim.missions import (
    COURIER_ITEM,
    CREW_ITEM,
    MAX_ACTIVE,
    Mission,
    RESCUE_SECONDS,
    TargetInfo,
    board_epoch,
    generate_board,
)
from starbound_remastered.sim.survival import RESERVE_FUEL

STANDING_SELL_DISCOUNT = 0.15  # at ±100 standing
STANDING_BUY_BONUS = 0.10
from starbound_remastered.sim.upgrades import UpgradeError

DOCK_RANGE = 150.0  # m from the station's hull (the start and undock positions are inside it; 45 before 1.9.0)
DOCK_SPEED = 80.0  # m/s relative to the station (40 before 1.9.0)
UNDOCK_OFFSET = 40.0
STARTING_CREDITS = 1000


class TradeError(Exception):
    """A refused transaction; ``str(error)`` is a short message for the player."""


@dataclass(frozen=True)
class ServiceQuote:
    name: str  # fuel | repair | oxygen | energy
    units: float  # how much is needed
    unit_price: float
    affordable_units: float

    @property
    def cost(self) -> int:
        return math.ceil(self.affordable_units * self.unit_price)

    @property
    def full_cost(self) -> int:
        return math.ceil(self.units * self.unit_price)


class StationVisit:
    def __init__(self, world, system, station) -> None:  # type: ignore[no-untyped-def]
        self.world = world
        self.system = system
        self.station = station
        self.kind = STATION_KINDS[station.kind]
        self.market = world.economy.market(station, system.galactic, self.kind, world.elapsed)
        #: The civilisation whose space the station is in (``None``: independent), SH-014.
        self.owner = world.civs.owner_at(system.galactic.x, system.galactic.y)

    # Standing (SH-014) ---------------------------------------------------------------------------------
    @property
    def standing(self) -> float:
        return self.world.diplomacy.standing(self.owner.id) if self.owner is not None else 0.0

    @property
    def sell_factor(self) -> float:
        """Price multiplier for what the station sells: allies pay up to 15% less, enemies more."""
        return 1.0 - STANDING_SELL_DISCOUNT * self.standing / 100.0

    @property
    def buy_factor(self) -> float:
        """Multiplier for what the station pays the player: up to 10% more from allies."""
        return 1.0 + STANDING_BUY_BONUS * self.standing / 100.0

    # Stock and prices -------------------------------------------------------------------------------
    def stock(self, item_id: str) -> int:
        """Whole units in stock now (0 for items the station doesn't stock)."""
        return int(self.world.economy.stock(self.market, item_id, self.world.elapsed) + 1e-6)

    def _mid(self, item_id: str, stock: float) -> float:
        return self.world.economy.mid_price(self.market, item_id, stock)

    def _current_stock(self, item_id: str) -> float:
        return self.world.economy.stock(self.market, item_id, self.world.elapsed)

    def sell_price(self, item_id: str) -> int:
        """What the station charges the player for the next unit."""
        return max(1, round(self._mid(item_id, self._current_stock(item_id) - 0.5) * SELL_MARGIN * self.sell_factor))

    def buy_price(self, item_id: str) -> int:
        """What the station pays the player for the next unit."""
        definition = item(item_id)
        if definition.category == "equipment":
            return max(1, round(definition.value * EQUIPMENT_BUYBACK * self.buy_factor))
        return max(1, round(self._mid(item_id, self._current_stock(item_id) + 0.5) * BUY_MARGIN * self.buy_factor
                            * self._premium(item_id)))

    def _premium(self, item_id: str) -> float:
        """The Vanecroft depots' premium on ore (``DEPOT_ORE_PREMIUM``); 1 elsewhere and for other goods."""
        if not self.depot or item(item_id).category != "resource":
            return 1.0
        from starbound_remastered.content.company import DEPOT_ORE_PREMIUM

        return DEPOT_ORE_PREMIUM

    def quote_buy(self, item_id: str, units: int) -> int:
        """Total cost of buying ``units``: each unit is priced at the stock level it leaves behind."""
        stock = self._current_stock(item_id)
        factor = SELL_MARGIN * self.sell_factor
        return sum(max(1, round(self._mid(item_id, stock - i - 0.5) * factor)) for i in range(units))

    def quote_sell(self, item_id: str, units: int) -> int:
        """Total paid for selling ``units``; each one pushes the price down a little."""
        if item(item_id).category == "equipment":
            return self.buy_price(item_id) * units
        stock = self._current_stock(item_id)
        factor = BUY_MARGIN * self.buy_factor * self._premium(item_id)
        return sum(max(1, round(self._mid(item_id, stock + i + 0.5) * factor)) for i in range(units))

    def price_trend(self, item_id: str) -> float:
        """Current mid price relative to the item's base value (1.0 = normal)."""
        return self._mid(item_id, self._current_stock(item_id)) / max(1, item(item_id).value)

    def trades(self, item_id: str) -> bool:
        """Whether the station deals in this item at all."""
        definition = item(item_id)
        if definition.category in ("mission", "kit"):
            return False
        if definition.category == "equipment":
            return True  # any shop buys used equipment; only some sell it
        return resource(item_id).category in self.kind.stocked

    def market_items(self) -> list[str]:
        """Resources this station trades, in catalogue order."""
        return [r.id for r in RESOURCE_LIST if r.category in self.kind.stocked]

    def shop_items(self) -> list[str]:
        return list(self.kind.equipment)

    # Exploration data (SH-016) ---------------------------------------------------------------------------
    @property
    def research(self) -> bool:
        return self.station.kind == "research"

    def data_value(self) -> int:
        return self.world.journal.sale_value(self.research)

    def sell_data(self) -> int:
        """Sell every unsold discovery's exploration data; research stations pay a bonus."""
        if self.data_value() <= 0:
            raise TradeError("NO NEW EXPLORATION DATA")
        credits = self.world.journal.sell_data(self.research)
        self.world.credits += credits
        return credits

    # Upgrades (SH-013) --------------------------------------------------------------------------
    def upgrade_status(self, track_id: str) -> tuple[int | None, str]:
        """``(next tier, "")`` if it can be bought here now, else ``(next tier or None, reason)``."""
        world = self.world
        current = world.upgrades.tier(track_id)
        nxt = current + 1 if current + 1 < MAX_TIER else None
        try:
            world.upgrades.check_purchase(track_id, self.station.kind, world.credits, world.ship.cargo,
                                          self.advanced_tier())
        except UpgradeError as error:
            return nxt, str(error)
        return nxt, ""

    def advanced_tier(self) -> int:
        """Highest tier (0-based) this station's civilisation fits for the player on top of the usual rules:
        advanced civilisations (tech 4+) share Mk III with friends, ascendant ones (tech 5) Mk IV with allies."""
        owner = self.owner
        if owner is None:
            return 0
        if owner.tech >= 5 and self.standing >= 50:
            return 3
        if owner.tech >= 4 and self.standing >= 15:
            return 2
        return 0

    def buy_upgrade(self, track_id: str) -> int:
        """Fit the next tier of a track: pays credits and materials, then refits. Returns the new tier."""
        world = self.world
        try:
            nxt = world.upgrades.check_purchase(track_id, self.station.kind, world.credits, world.ship.cargo,
                                                self.advanced_tier())
        except UpgradeError as error:
            raise TradeError(str(error)) from error
        tier = upgrade(track_id).tiers[nxt]
        for resource_id, units in tier.materials:
            world.ship.cargo.remove(resource_id, units)
        world.credits -= tier.credits
        world.upgrades.tiers[track_id] = nxt
        world.refit()
        return nxt

    # Transactions -------------------------------------------------------------------------------------
    def buy(self, item_id: str, units: int = 1) -> int:
        """Buy from the station. Returns the credits spent."""
        world = self.world
        definition = item(item_id)
        if units <= 0:
            raise TradeError("NOTHING TO BUY")
        if definition.category == "resource" and not self.trades(item_id):
            raise TradeError("NOT TRADED HERE")
        if definition.category == "equipment" and item_id not in self.kind.equipment:
            raise TradeError("NOT SOLD HERE")
        if self.stock(item_id) < units:
            raise TradeError("OUT OF STOCK")
        cost = self.quote_buy(item_id, units)
        if cost > world.credits:
            raise TradeError("NOT ENOUGH CREDITS")
        if not world.ship.cargo.can_fit(item_id, units):
            raise TradeError("NOT ENOUGH ROOM IN THE HOLD")
        world.ship.cargo.add(item_id, units)
        world.economy.change_stock(self.market, item_id, -units, world.elapsed)
        world.credits -= cost
        return cost

    def sell(self, item_id: str, units: int = 1) -> int:
        """Sell to the station. Returns the credits earned."""
        world = self.world
        if units <= 0:
            raise TradeError("NOTHING TO SELL")
        if not self.trades(item_id):
            raise TradeError("NOT BOUGHT HERE")
        if world.ship.cargo.units(item_id) < units:
            raise TradeError("NOT IN YOUR HOLD")
        earned = self.quote_sell(item_id, units)
        world.ship.cargo.remove(item_id, units)
        if item_id in self.market.entries:  # used parts a shop doesn't sell are scrapped, not restocked
            world.economy.change_stock(self.market, item_id, units, world.elapsed)
        world.credits += earned
        return earned

    def sell_all_resources(self) -> int:
        earned = 0
        for item_id, units in list(self.world.ship.cargo.items.items()):
            if item(item_id).category == "resource" and self.trades(item_id):
                earned += self.sell(item_id, units)
        if earned == 0:
            raise TradeError("NO RESOURCES THIS STATION BUYS")
        return earned

    # Services -----------------------------------------------------------------------------------------------
    def quote(self, service: str) -> ServiceQuote:
        systems = self.world.systems
        if service == "fuel":
            need = systems.fuel.capacity - systems.fuel.value + (RESERVE_FUEL - systems.reserve_fuel)
            price = self.kind.fuel_price
        elif service == "repair":
            need, price = systems.hull.capacity - systems.hull.value, self.kind.repair_price
        elif service == "oxygen":
            need, price = systems.oxygen.capacity - systems.oxygen.value, self.kind.oxygen_price
        elif service == "energy":
            need, price = systems.energy.capacity - systems.energy.value, self.kind.energy_price
        else:
            raise ValueError(f"unknown service {service!r}")
        need = max(0.0, need)
        price *= self.sell_factor
        affordable = min(need, self.world.credits / price) if price > 0 else need
        return ServiceQuote(service, need, price, affordable)

    def purchase(self, service: str) -> tuple[float, int]:
        """Top up as far as the credits allow. Returns (units, cost)."""
        q = self.quote(service)
        if q.units < 0.5:
            raise TradeError("ALREADY FULL" if service != "repair" else "HULL IS INTACT")
        if q.affordable_units < 0.5:
            raise TradeError("NOT ENOUGH CREDITS")
        units = q.affordable_units
        cost = q.cost
        if cost > self.world.credits:  # rounding up could tip it over: take a hair less
            units = (self.world.credits) / q.unit_price
            cost = math.floor(units * q.unit_price)
        systems = self.world.systems
        if service == "fuel":
            to_main = min(units, systems.fuel.capacity - systems.fuel.value)
            systems.fuel.add(to_main)
            systems.reserve_fuel = min(RESERVE_FUEL, systems.reserve_fuel + units - to_main)
        elif service == "repair":
            systems.hull.add(units)
        elif service == "oxygen":
            systems.oxygen.add(units)
            systems.suffocation = 0.0
        else:
            systems.energy.add(units)
        self.world.credits -= cost
        return units, cost

    # Mining rigs (Vanecroft depots only) -------------------------------------------------------------------
    @property
    def depot(self) -> bool:
        return self.station.kind == "mining_depot"

    def buy_rig(self) -> int:
        """Buy a packed mining rig into the hold; returns the price."""
        from starbound_remastered.content.company import RIG_ITEM, RIG_PRICE

        if not self.depot:
            raise TradeError("RIGS ARE SOLD AT VANECROFT DEPOTS")
        price = round(RIG_PRICE * self.sell_factor)
        if self.world.credits < price:
            raise TradeError(f"A RIG COSTS {price:,} CR")
        if not self.world.ship.cargo.can_fit(RIG_ITEM, 1):
            raise TradeError("NO ROOM IN THE HOLD FOR A RIG")
        self.world.credits -= price
        self.world.ship.cargo.add(RIG_ITEM, 1)
        return price

    def sell_rig(self) -> int:
        """Sell a packed rig back to the company (at the used-equipment rate); returns the credits."""
        from starbound_remastered.content.company import RIG_ITEM, RIG_PRICE

        if not self.depot:
            raise TradeError("RIGS ARE BOUGHT BACK AT VANECROFT DEPOTS")
        if self.world.ship.cargo.units(RIG_ITEM) <= 0:
            raise TradeError("NO PACKED RIG IN THE HOLD")
        credits = round(RIG_PRICE * EQUIPMENT_BUYBACK * self.buy_factor)
        self.world.ship.cargo.remove(RIG_ITEM, 1)
        self.world.credits += credits
        return credits

    # Missions --------------------------------------------------------------------------------------------
    def board(self) -> list[Mission]:
        world = self.world
        epoch = board_epoch(world.elapsed)
        here = self.station.position(self.system.pos, world.elapsed)
        stations: list[TargetInfo] = []
        worlds: list[TargetInfo] = []
        landable: list[TargetInfo] = []
        for system in world.nearby_systems():
            contents = world.system_contents(system)
            for st in contents.civil_stations:
                stations.append(TargetInfo(st.id, st.name, here.distance_to(st.position(system.pos, world.elapsed))))
            for planet in contents.planets:
                for body in (planet, *planet.moons):
                    info = TargetInfo(body.id, body.name, here.distance_to(system.pos))
                    worlds.append(info)
                    if body.profile is not None and body.profile.landable:
                        landable.append(info)
        pois = [TargetInfo(p.id, p.name, here.distance_to(p.pos)) for p in world.nearby_pois()
                if p.kind != "asteroid_field"]
        missions = generate_board(self.station.id, self.station.name, self.station.seed, self.kind.mission_kinds,
                                  self.kind.stocked, epoch, sorted(stations, key=lambda s: s.id),
                                  sorted(worlds, key=lambda w: w.id), sorted(pois, key=lambda p: p.id),
                                  sorted(landable, key=lambda w: w.id), tuple(world.galactic(here)))
        return [m for m in missions if m.id not in world.missions.taken]

    def accept(self, mission: Mission) -> None:
        log = self.world.missions
        if len(log.active) >= MAX_ACTIVE:
            raise TradeError(f"MAXIMUM {MAX_ACTIVE} ACTIVE MISSIONS")
        if mission.id in log.taken:
            raise TradeError("ALREADY TAKEN")
        if mission.kind == "courier":
            if not self.world.ship.cargo.can_fit(COURIER_ITEM, mission.quantity):
                raise TradeError("NOT ENOUGH ROOM IN THE HOLD FOR THE CRATES")
            self.world.ship.cargo.add(COURIER_ITEM, mission.quantity)
        mission.status = "active"
        mission.civ_id = self.owner.id if self.owner is not None else ""
        log.active.append(mission)
        log.taken.add(mission.id)

    def can_turn_in(self, mission: Mission) -> bool:
        cargo = self.world.ship.cargo
        if mission.kind == "supply":
            return mission.giver_id == self.station.id and cargo.units(mission.resource) >= mission.quantity
        if mission.kind == "courier":
            return mission.target_id == self.station.id and cargo.units(COURIER_ITEM) >= mission.quantity
        if mission.kind == "rescue":
            return (mission.giver_id == self.station.id and mission.progress >= RESCUE_SECONDS
                    and cargo.units(CREW_ITEM) >= mission.quantity)
        return False

    def turn_in(self, mission: Mission) -> int:
        if mission not in self.world.missions.active:
            raise TradeError("NOT AN ACTIVE MISSION")
        if not self.can_turn_in(mission):
            if mission.kind == "survey":
                raise TradeError("SURVEYS COMPLETE WHEN YOU SCAN THE WORLD")
            if mission.kind == "explore":
                raise TradeError("CHARTING COMPLETES WHEN YOU REACH THE TARGET")
            if mission.kind == "science":
                raise TradeError("SAMPLES COUNT WHEN YOU LIFT OFF FROM THE WORLD")
            if mission.kind == "rescue":
                if mission.progress < RESCUE_SECONDS:
                    raise TradeError("THE CREW ARE STILL ON THE WRECK")
                if mission.giver_id != self.station.id:
                    raise TradeError(f"RETURN THE CREW TO {mission.giver_name.upper()}")
                raise TradeError("THE CREW ARE NOT ABOARD")
            where = mission.giver_name if mission.kind == "supply" else mission.target_name
            if (mission.giver_id if mission.kind == "supply" else mission.target_id) != self.station.id:
                raise TradeError(f"DELIVER AT {where.upper()}")
            raise TradeError("YOU DON'T HAVE THE CARGO")
        item_id = {"supply": mission.resource, "courier": COURIER_ITEM, "rescue": CREW_ITEM}[mission.kind]
        self.world.ship.cargo.remove(item_id, mission.quantity)
        return self.world.complete_mission(mission)


# Vanecroft depots in the six-axis systems ---------------------------------------------------------------------
class SixAxisSystem:
    """What a station visit needs of a star system, for a depot in a six-axis system (Sol, ε Eridani)."""

    NAMES = {"sol": ("Sol", "G"), "epsilon-eridani": ("Epsilon Eridani", "K")}

    def __init__(self, system_id: str) -> None:
        from types import SimpleNamespace

        from pygame.math import Vector2

        from starbound_remastered.sim.universe.objects import STAR_CLASS_BY_CODE

        name, star_class = self.NAMES.get(system_id, (system_id.replace("-", " ").title(), "G"))
        self.id = system_id
        self.name = name
        self.pos = Vector2()
        self.galactic = Vector2()  # prices aren't regional here: one fixed region for the six-axis systems
        self.star = SimpleNamespace(star_class=star_class, info=STAR_CLASS_BY_CODE[star_class])


def six_axis_depot(system_id: str, field_id: str):  # type: ignore[no-untyped-def]
    """``(system, station)`` for the Vanecroft depot beside a six-axis asteroid field: the station screen's and the
    rig hauler's view of it (its market is kept under the depot's id, as any station's)."""
    from starbound_remastered.sim.sol.belts import depot_for
    from starbound_remastered.sim.universe.starsystem import Orbit, Station

    depot = depot_for(field_id)
    station = Station(id=depot.id, name=depot.name, radius=60.0, orbit=Orbit(1.0, 1.0, 0.0), seed=depot.seed,
                      kind="mining_depot")
    return SixAxisSystem(system_id), station
