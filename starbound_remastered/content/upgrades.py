"""Permanent ship upgrades (SH-013). Pure data.

Upgrades are built into the hull, unlike the swappable equipment of SH-009:
they can't be removed, sold or lost, and they stack with whatever modules are
fitted. Each of seven tracks has four tiers. The first is what the ship
starts with (for weapons, no gun at all), and each later tier must be bought
in order at a station for credits plus materials from the hold.

Where a tier is sold:

* tier 2: at any station;
* tier 3: at shipyards and at stations of a kind that specialises in the
  track (see ``SPECIALISTS``);
* tier 4: at shipyards only.

Effects are named numbers that ``sim/upgrades.py`` turns into ship stats:

``thrust`` / ``max_speed`` / ``fuel_use`` / ``scan_range`` / ``laser_rate`` /
``laser_heat`` / ``shield_regen``: multipliers (1.0 = unchanged)
``fuel_capacity`` / ``cargo_capacity`` / ``shield_capacity``: added on top
``weapon_damage`` / ``weapon_cooldown`` / ``weapon_energy`` / ``weapon_speed``: the pulse cannon's numbers
(``weapon_damage`` 0 means no weapon is fitted)
"""

from __future__ import annotations

from dataclasses import dataclass

from starbound_remastered.content.resources import RESOURCES

MAX_TIER = 4
MULTIPLIER_EFFECTS = frozenset({"thrust", "max_speed", "fuel_use", "scan_range", "laser_rate", "laser_heat",
                                "shield_regen"})
ADDITIVE_EFFECTS = frozenset({"fuel_capacity", "cargo_capacity", "shield_capacity"})
WEAPON_EFFECTS = frozenset({"weapon_damage", "weapon_cooldown", "weapon_energy", "weapon_speed"})

#: Station kinds that sell tier 3 of a track (shipyards sell everything).
SPECIALISTS: dict[str, frozenset[str]] = {
    "trade_hub": frozenset({"cargo", "engine"}),
    "refinery": frozenset({"mining", "fuel"}),
    "research": frozenset({"sensors", "shields"}),
    "outpost": frozenset({"fuel", "cargo"}),
    "shipyard": frozenset(),  # everything, via the shipyard rule
}


@dataclass(frozen=True)
class UpgradeTier:
    name: str
    credits: int
    materials: tuple[tuple[str, int], ...]  # resource id, units
    effects: tuple[tuple[str, float], ...]

    def effect(self, key: str, default: float) -> float:
        for name, value in self.effects:
            if name == key:
                return value
        return default


@dataclass(frozen=True)
class UpgradeTrack:
    id: str
    name: str
    description: str
    tiers: tuple[UpgradeTier, ...]

    def __post_init__(self) -> None:
        if len(self.tiers) != MAX_TIER:
            raise ValueError(f"upgrade track {self.id} needs {MAX_TIER} tiers")
        known = MULTIPLIER_EFFECTS | ADDITIVE_EFFECTS | WEAPON_EFFECTS
        keys = {k for k, _ in self.tiers[-1].effects}
        for tier in self.tiers:
            if tier.credits < 0:
                raise ValueError(f"{self.id} {tier.name}: negative price")
            for resource_id, units in tier.materials:
                if resource_id not in RESOURCES or units <= 0:
                    raise ValueError(f"{self.id} {tier.name}: bad material {resource_id} x{units}")
            names = {k for k, _ in tier.effects}
            if names - known:
                raise ValueError(f"{self.id} {tier.name}: unknown effects {sorted(names - known)}")
            if names != keys:
                raise ValueError(f"{self.id} {tier.name}: every tier must set the same effects")
        if self.tiers[0].credits or self.tiers[0].materials:
            raise ValueError(f"{self.id}: the first tier is the starting fit and is free")


def _t(name: str, credits: int, materials: dict[str, int], **effects: float) -> UpgradeTier:
    return UpgradeTier(name, credits, tuple(materials.items()), tuple(effects.items()))


UPGRADE_TRACKS: tuple[UpgradeTrack, ...] = (
    UpgradeTrack("engine", "Engine tuning", "Reworked drive coils: more thrust, a higher top speed, less fuel.", (
        _t("Stock", 0, {}, thrust=1.0, max_speed=1.0, fuel_use=1.0),
        _t("Mk II", 1200, {"copper": 8}, thrust=1.12, max_speed=1.08, fuel_use=0.94),
        _t("Mk III", 3600, {"titanium": 12, "copper": 10}, thrust=1.26, max_speed=1.16, fuel_use=0.88),
        _t("Mk IV", 8500, {"platinum": 6, "titanium": 16}, thrust=1.42, max_speed=1.26, fuel_use=0.8),
    )),
    UpgradeTrack("fuel", "Fuel tanks", "Larger integral tanks for longer hops between stations.", (
        _t("Stock", 0, {}, fuel_capacity=0),
        _t("Mk II", 900, {"iron": 12}, fuel_capacity=40),
        _t("Mk III", 2600, {"nickel": 14, "iron": 10}, fuel_capacity=90),
        _t("Mk IV", 6200, {"titanium": 12, "nickel": 10}, fuel_capacity=150),
    )),
    UpgradeTrack("cargo", "Cargo hold", "Rebuilt internal hold: more tonnes without a module slot.", (
        _t("Stock", 0, {}, cargo_capacity=0),
        _t("Mk II", 1000, {"iron": 15}, cargo_capacity=25),
        _t("Mk III", 3000, {"titanium": 10, "iron": 15}, cargo_capacity=55),
        _t("Mk IV", 7000, {"titanium": 18, "carbon": 20}, cargo_capacity=90),
    )),
    UpgradeTrack("shields", "Shield generator", "Stronger emitters: a bigger shield that recovers faster.", (
        _t("Stock", 0, {}, shield_capacity=0, shield_regen=1.0),
        _t("Mk II", 1400, {"copper": 10}, shield_capacity=20, shield_regen=1.25),
        _t("Mk III", 4000, {"rare_earths": 6, "copper": 10}, shield_capacity=45, shield_regen=1.5),
        _t("Mk IV", 9500, {"rare_earths": 10, "platinum": 5}, shield_capacity=80, shield_regen=2.0),
    )),
    UpgradeTrack("sensors", "Sensor suite", "Better signal processing: every scanner reaches further.", (
        _t("Stock", 0, {}, scan_range=1.0),
        _t("Mk II", 800, {"silicates": 15}, scan_range=1.3),
        _t("Mk III", 2400, {"rare_earths": 5, "silicates": 10}, scan_range=1.6),
        _t("Mk IV", 6000, {"rare_earths": 10, "copper": 12}, scan_range=2.0),
    )),
    UpgradeTrack("mining", "Laser focusing", "Better beam optics: any mining laser cuts faster and runs cooler.", (
        _t("Stock", 0, {}, laser_rate=1.0, laser_heat=1.0),
        _t("Mk II", 1100, {"silicates": 12}, laser_rate=1.2, laser_heat=0.9),
        _t("Mk III", 3200, {"nickel": 10, "carbon": 12}, laser_rate=1.45, laser_heat=0.8),
        _t("Mk IV", 7800, {"platinum": 5, "uranium": 5}, laser_rate=1.75, laser_heat=0.7),
    )),
    UpgradeTrack("weapons", "Pulse cannon", "A forward-firing energy cannon. Shatters rock now; ready for hostiles.", (
        _t("None", 0, {}, weapon_damage=0, weapon_cooldown=1.0, weapon_energy=0, weapon_speed=0),
        _t("Mk I", 1500, {"copper": 10, "iron": 10}, weapon_damage=4, weapon_cooldown=0.36, weapon_energy=1.6,
           weapon_speed=380),
        _t("Mk II", 4200, {"uranium": 4, "copper": 12}, weapon_damage=6.5, weapon_cooldown=0.28, weapon_energy=1.8,
           weapon_speed=440),
        _t("Mk III", 9800, {"uranium": 8, "platinum": 4}, weapon_damage=10, weapon_cooldown=0.22, weapon_energy=2.0,
           weapon_speed=500),
    )),
)
UPGRADES: dict[str, UpgradeTrack] = {t.id: t for t in UPGRADE_TRACKS}


def upgrade(track_id: str) -> UpgradeTrack:
    try:
        return UPGRADES[track_id]
    except KeyError:
        raise KeyError(f"unknown upgrade track {track_id!r}") from None


def sold_at(station_kind: str, track_id: str, tier: int) -> bool:
    """Whether a station of ``station_kind`` sells tier ``tier`` (0-based) of a track."""
    if tier <= 0:
        return False  # the starting fit isn't sold
    if station_kind == "shipyard" or tier == 1:
        return True
    if tier == 2:
        return track_id in SPECIALISTS.get(station_kind, frozenset())
    return False
