"""Ship equipment slots and their effect on performance (SH-009).

The ship has five slots: mining, engine, scanner and two utility. Installing
moves an item out of the cargo hold into a slot; removing moves it back.
Every change is checked before anything moves, and a refused change raises
:class:`EquipmentError` with a message for the player. The ship's effective
numbers (thrust, top speed, cargo capacity, laser and scan range) are always
recomputed from the base spec plus what is installed, so they can't drift.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from starbound_remastered.content.items import ItemDef, item
from starbound_remastered.sim.cargo import Cargo

SLOT_LAYOUT: tuple[str, ...] = ("mining", "engine", "scanner", "utility", "utility")
STARTING_LOADOUT: tuple[str | None, ...] = ("laser_mk1", "engine_std", "scanner_basic", None, None)
#: Spare parts in the hold at the start, so refitting can be tried before stations sell parts (SH-011).
STARTING_SPARES: dict[str, int] = {"cargo_pod_s": 1, "heat_sink": 1}
NO_SCANNER_RANGE = 2.0e6  # m: without a scanner you only read a world from low orbit


class EquipmentError(Exception):
    """A refused refit; ``str(error)`` is a short message for the player."""


@dataclass(frozen=True)
class ShipStats:
    """Performance after equipment."""

    thrust_mult: float = 1.0
    speed_mult: float = 1.0
    cargo_bonus: float = 0.0
    scan_range: float = NO_SCANNER_RANGE
    laser: ItemDef | None = None
    cooling_bonus: float = 0.0
    fuel_use: float = 1.0
    fuel_bonus: float = 0.0
    energy_bonus: float = 0.0
    shield_bonus: float = 0.0


@dataclass
class Loadout:
    slots: list[str | None] = field(default_factory=lambda: list(STARTING_LOADOUT))

    def __post_init__(self) -> None:
        if len(self.slots) != len(SLOT_LAYOUT):
            raise ValueError(f"a loadout has {len(SLOT_LAYOUT)} slots")
        for index, item_id in enumerate(self.slots):
            if item_id is not None:
                self._check_fits(index, item(item_id))

    @staticmethod
    def slot_kind(index: int) -> str:
        if not 0 <= index < len(SLOT_LAYOUT):
            raise EquipmentError("NO SUCH SLOT")
        return SLOT_LAYOUT[index]

    def _check_fits(self, index: int, definition: ItemDef) -> None:
        if definition.slot != self.slot_kind(index):
            raise EquipmentError(f"{definition.name.upper()} DOES NOT FIT A {self.slot_kind(index).upper()} SLOT")

    def slot_for(self, item_id: str) -> int:
        """Best slot for an item: the first empty matching slot, else the first matching one."""
        kind = item(item_id).slot
        if kind is None:
            raise EquipmentError(f"{item(item_id).name.upper()} IS NOT EQUIPMENT")
        matching = [i for i, k in enumerate(SLOT_LAYOUT) if k == kind]
        empty = [i for i in matching if self.slots[i] is None]
        return (empty or matching)[0]

    def stats(self) -> ShipStats:
        installed = [item(i) for i in self.slots if i is not None]
        engine = next((d for d in installed if d.slot == "engine"), None)
        scanner = next((d for d in installed if d.slot == "scanner"), None)
        return ShipStats(
            thrust_mult=engine.stat("thrust", 1.0) if engine else 0.35,  # manoeuvring thrusters only
            speed_mult=engine.stat("max_speed", 1.0) if engine else 0.5,
            cargo_bonus=sum(d.stat("cargo_capacity") for d in installed),
            scan_range=scanner.stat("scan_range") if scanner else NO_SCANNER_RANGE,
            laser=next((d for d in installed if d.slot == "mining"), None),
            cooling_bonus=sum(d.stat("cooling_bonus") for d in installed),
            fuel_use=engine.stat("fuel_use", 1.0) if engine else 0.5,
            fuel_bonus=sum(d.stat("fuel_capacity") for d in installed),
            energy_bonus=sum(d.stat("energy_capacity") for d in installed),
            shield_bonus=sum(d.stat("shield_capacity") for d in installed),
        )


def install(loadout: Loadout, cargo: Cargo, item_id: str, index: int | None = None) -> str | None:
    """Move ``item_id`` from the hold into a slot (the best one if ``index`` is None).
    Anything already in the slot goes back to the hold. Returns the replaced item's id."""
    definition = item(item_id)
    if cargo.units(item_id) < 1:
        raise EquipmentError(f"NO {definition.name.upper()} IN THE HOLD")
    if definition.slot is None:
        raise EquipmentError(f"{definition.name.upper()} IS NOT EQUIPMENT")
    index = loadout.slot_for(item_id) if index is None else index
    loadout._check_fits(index, definition)
    old = loadout.slots[index]
    capacity_after = cargo.capacity + definition.stat("cargo_capacity") - (item(old).stat("cargo_capacity") if old else 0)
    mass_after = cargo.mass - definition.mass + (item(old).mass if old else 0.0)
    if mass_after > capacity_after + 1e-9:
        raise EquipmentError("NOT ENOUGH ROOM IN THE HOLD FOR THE REPLACED PART")
    cargo.remove(item_id, 1)
    loadout.slots[index] = item_id
    cargo.capacity = capacity_after
    if old is not None:
        cargo.items[old] = cargo.items.get(old, 0) + 1  # checked above, so it fits
    return old


def uninstall(loadout: Loadout, cargo: Cargo, index: int) -> str:
    """Move the item in slot ``index`` back to the hold; returns its id."""
    loadout.slot_kind(index)
    old = loadout.slots[index]
    if old is None:
        raise EquipmentError("THAT SLOT IS EMPTY")
    definition = item(old)
    capacity_after = cargo.capacity - definition.stat("cargo_capacity")
    if cargo.mass + definition.mass > capacity_after + 1e-9:
        raise EquipmentError("NOT ENOUGH ROOM IN THE HOLD")
    loadout.slots[index] = None
    cargo.capacity = capacity_after
    cargo.items[old] = cargo.items.get(old, 0) + 1
    return old


def scaled(spec, stats: ShipStats, base_capacity: float):  # type: ignore[no-untyped-def]
    """The base ship spec with equipment applied."""
    return replace(spec, thrust=spec.thrust * stats.thrust_mult, reverse_thrust=spec.reverse_thrust * stats.thrust_mult,
                   max_speed=spec.max_speed * stats.speed_mult, cargo_capacity=base_capacity + stats.cargo_bonus)
