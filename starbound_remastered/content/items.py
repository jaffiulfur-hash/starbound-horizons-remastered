"""Item catalogue (SH-009): every resource plus ship equipment, defined as data.

Resources (from ``content/resources.py``) become items automatically. Equipment
items name the slot they fit and carry their stats. ``sim/equipment.py``
turns those stats into the ship's actual performance.
"""

from __future__ import annotations

from dataclasses import dataclass

from starbound_remastered.content.resources import RESOURCE_LIST
from starbound_remastered.core import units

CATEGORIES = ("resource", "equipment", "mission", "kit")
SLOT_KINDS: tuple[str, ...] = ("mining", "engine", "scanner", "utility")
SLOT_LABELS = {"mining": "Mining", "engine": "Engine", "scanner": "Scanner", "utility": "Utility"}

#: Units per stack, by resource category: light volatiles pack densely, exotic crystals are fragile.
RESOURCE_STACK_SIZES = {"metal": 40, "mineral": 50, "volatile": 100, "organic": 50, "exotic": 20}


STAT_LABELS = {
    "laser_range": ("Beam range", "{:.0f} m"),
    "laser_rate": ("Extraction", "{:.1f} units/s"),
    "laser_heat": ("Heat build-up", "{:.0f}/s"),
    "laser_cooling": ("Cooling", "{:.0f}/s"),
    "thrust": ("Thrust", "x{:.2f}"),
    "max_speed": ("Cruise speed", "x{:.2f}"),
    "scan_range": ("Scan range", units.distance),
    "cargo_capacity": ("Cargo capacity", "+{:.0f} t"),
    "cooling_bonus": ("Laser cooling", "+{:.0%}"),
    "fuel_use": ("Fuel use", "x{:.2f}"),
    "fuel_capacity": ("Fuel tank", "+{:.0f}"),
    "energy_capacity": ("Battery", "+{:.0f}"),
    "shield_capacity": ("Shields", "+{:.0f}"),
}


@dataclass(frozen=True)
class ItemDef:
    id: str
    name: str
    category: str  # resource | equipment | mission | kit (a packed mining rig: carried, deployed, not traded)
    mass: float  # tonnes per unit
    stack_size: int
    value: int  # base credits per unit
    color: str  # palette name for the icon
    description: str
    slot: str | None = None  # equipment: which kind of slot it fits
    stats: tuple[tuple[str, float], ...] = ()

    def __post_init__(self) -> None:
        if self.category not in CATEGORIES:
            raise ValueError(f"{self.id}: unknown category {self.category!r}")
        if self.mass <= 0 or self.stack_size < 1 or self.value < 0:
            raise ValueError(f"{self.id}: mass, stack size and value must be positive")
        if (self.category == "equipment") != (self.slot is not None):
            raise ValueError(f"{self.id}: equipment, and only equipment, has a slot")
        if self.slot is not None and self.slot not in SLOT_KINDS:
            raise ValueError(f"{self.id}: unknown slot {self.slot!r}")
        unknown = [k for k, _ in self.stats if k not in STAT_LABELS]
        if unknown:
            raise ValueError(f"{self.id}: unknown stats {unknown}")

    def stat(self, key: str, default: float = 0.0) -> float:
        return next((v for k, v in self.stats if k == key), default)

    def stat_lines(self) -> list[str]:
        lines = []
        for key, value in self.stats:
            label, fmt = STAT_LABELS[key]
            lines.append(f"{label}: {fmt(value) if callable(fmt) else fmt.format(value)}")
        return lines


_RESOURCE_ITEMS = tuple(
    ItemDef(r.id, r.name, "resource", r.mass, RESOURCE_STACK_SIZES[r.category], r.base_value, r.color, r.description)
    for r in RESOURCE_LIST
)

_EQUIPMENT_ITEMS: tuple[ItemDef, ...] = (
    ItemDef("laser_mk1", "Mining laser Mk1", "equipment", 2.0, 1, 400, "cyan",
            "Standard-issue cutting laser. Reliable, if a little slow.", "mining",
            (("laser_range", 120), ("laser_rate", 3.0), ("laser_heat", 14), ("laser_cooling", 22))),
    ItemDef("laser_mk2", "Prospector laser Mk2", "equipment", 2.5, 1, 1600, "ice",
            "Longer focus and faster extraction, with better heat management.", "mining",
            (("laser_range", 150), ("laser_rate", 4.5), ("laser_heat", 11), ("laser_cooling", 26))),
    ItemDef("laser_deep", "Deep-core cutter", "equipment", 3.5, 1, 2800, "orange",
            "Brutal short-range cutter. Strips rock fast but runs hot.", "mining",
            (("laser_range", 95), ("laser_rate", 7.0), ("laser_heat", 20), ("laser_cooling", 30))),
    ItemDef("engine_std", "Standard ion drive", "equipment", 4.0, 1, 600, "steel",
            "Dependable main drive fitted to most light ships.", "engine",
            (("thrust", 1.0), ("max_speed", 1.0), ("fuel_use", 1.0))),
    ItemDef("engine_sprint", "Sprint drive", "equipment", 4.5, 1, 2200, "amber",
            "High-output drive for pilots in a hurry.", "engine",
            (("thrust", 1.3), ("max_speed", 1.15), ("fuel_use", 1.4))),
    ItemDef("scanner_basic", "Basic scanner", "equipment", 1.0, 1, 300, "teal",
            "Reads a world's surface conditions at close range.", "scanner",
            (("scan_range", 3.0e7),)),
    ItemDef("scanner_survey", "Survey scanner", "equipment", 1.5, 1, 1400, "lime",
            "Long-baseline array for reading worlds from further out.", "scanner",
            (("scan_range", 8.0e7),)),
    ItemDef("cargo_pod_s", "Cargo pod S", "equipment", 1.5, 1, 500, "clay",
            "Strap-on pressurised container.", "utility",
            (("cargo_capacity", 20),)),
    ItemDef("cargo_pod_l", "Cargo pod L", "equipment", 3.0, 1, 1500, "umber",
            "Large modular container for serious hauling.", "utility",
            (("cargo_capacity", 45),)),
    ItemDef("aux_tank", "Auxiliary fuel tank", "equipment", 2.0, 1, 900, "gold",
            "Extra tankage for long hauls between systems.", "utility",
            (("fuel_capacity", 60),)),
    ItemDef("battery_pack", "Battery pack", "equipment", 1.5, 1, 800, "lime",
            "Stores more power for long cutting sessions and shield recovery.", "utility",
            (("energy_capacity", 60),)),
    ItemDef("shield_booster", "Shield booster", "equipment", 2.0, 1, 1800, "violet",
            "Extra field emitters around the hull.", "utility",
            (("shield_capacity", 30),)),
    ItemDef("heat_sink", "Heat sink", "equipment", 1.0, 1, 700, "sky",
            "Radiator fins that bleed heat from the mining laser.", "utility",
            (("cooling_bonus", 0.4),)),
)

_MISSION_ITEMS: tuple[ItemDef, ...] = (
    ItemDef("courier_crate", "Sealed crate", "mission", 1.0, 20, 0, "amber",
            "Courier cargo, sealed and tagged. Deliver it to the station named in the mission."),
    ItemDef("rescued_crew", "Rescued crew", "mission", 0.1, 50, 0, "sky",
            "Survivors from a stranded ship, riding in the spare bunks. Take them home."),
)

_KIT_ITEMS: tuple[ItemDef, ...] = (
    ItemDef("mining_rig", "Vanecroft mining rig", "kit", 4.0, 5, 2400, "amber",
            "An automated miner, packed for the hold. Anchor it to an asteroid in a belt field and it cuts ore on "
            "its own, nonstop: the Vanecroft Mining Company hauls the ore to its depot and pays you for it, less "
            "a tenth as royalty, and moves the rig to a fresh rock when one is spent."),
)

ITEM_LIST: tuple[ItemDef, ...] = _RESOURCE_ITEMS + _EQUIPMENT_ITEMS + _MISSION_ITEMS + _KIT_ITEMS
ITEMS: dict[str, ItemDef] = {i.id: i for i in ITEM_LIST}
if len(ITEMS) != len(ITEM_LIST):  # pragma: no cover - guards the data tables
    raise ValueError("duplicate item ids")


def item(item_id: str) -> ItemDef:
    """Look up an item; raises ``KeyError`` with a clear message for unknown ids."""
    try:
        return ITEMS[item_id]
    except KeyError:
        raise KeyError(f"unknown item {item_id!r}") from None
