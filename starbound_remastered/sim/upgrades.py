"""Permanent ship upgrades and the pulse cannon (SH-013).

:class:`ShipUpgrades` holds a tier per track (0 = the starting fit). Its
:meth:`ShipUpgrades.effects` folds them into one :class:`UpgradeEffects`, which
the world applies on top of the base ship and the fitted equipment whenever
it refits, so ship numbers are always recomputed, never accumulated.

Buying is validated in :meth:`ShipUpgrades.check_purchase` before anything
changes: next tier only, sold at this station, enough credits, all materials
in the hold. The purchase itself is :meth:`StationVisit.buy_upgrade`.

**Pulse cannon.** Bought on the weapons track, fired with the Fire action
(G or Left Ctrl). Each shot costs power and starts a cooldown. Bolts fly
straight, expire after ``BOLT_LIFETIME``, and hit asteroids and fragments.
Each rock has an integrity of ``INTEGRITY_PER_RADIUS`` × radius; when the
damage dealt reaches it, the rock shatters as if mined out. Big rocks leave
fragments with a fifth of their ore; small ones are lost. So the cannon clears
a path fast but wastes ore: mining stays the laser's job. Hostile ships come
with SH-015.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from pygame.math import Vector2

from starbound_remastered.content.upgrades import MAX_TIER, UPGRADE_TRACKS, sold_at, upgrade
from starbound_remastered.sim.universe.starsystem import STATION_LABELS

BOLT_LIFETIME = 1.1  # seconds
BOLT_RADIUS = 2.0
MAX_BOLTS = 8  # the fastest cannon has at most 5 in flight (lifetime / cooldown)
INTEGRITY_PER_RADIUS = 1.5  # damage needed to shatter a rock, per px of radius


def where_sold(track_id: str, tier: int) -> str:
    """Player-facing list of the station kinds that fit a tier, e.g. "A SHIPYARD OR REFINERY"."""
    kinds = [k for k in STATION_LABELS if k != "shipyard" and sold_at(k, track_id, tier)]
    if len(kinds) == len(STATION_LABELS) - 1:
        return "ANY STATION"
    names = ["SHIPYARD"] + [STATION_LABELS[k].upper() for k in kinds]
    return "A " + " OR ".join(names)


class UpgradeError(Exception):
    """A refused upgrade; ``str(error)`` is a short message for the player."""


@dataclass(frozen=True)
class UpgradeEffects:
    """Everything the upgrades do to the ship, folded together."""

    thrust: float = 1.0
    max_speed: float = 1.0
    fuel_use: float = 1.0
    scan_range: float = 1.0
    laser_rate: float = 1.0
    laser_heat: float = 1.0
    shield_regen: float = 1.0
    fuel_capacity: float = 0.0
    cargo_capacity: float = 0.0
    shield_capacity: float = 0.0
    weapon_damage: float = 0.0
    weapon_cooldown: float = 1.0
    weapon_energy: float = 0.0
    weapon_speed: float = 0.0


@dataclass
class ShipUpgrades:
    tiers: dict[str, int] = field(default_factory=lambda: {t.id: 0 for t in UPGRADE_TRACKS})

    def tier(self, track_id: str) -> int:
        upgrade(track_id)  # validates the id
        return self.tiers.get(track_id, 0)

    def effects(self) -> UpgradeEffects:
        values: dict[str, float] = {}
        for track in UPGRADE_TRACKS:
            for key, value in track.tiers[self.tier(track.id)].effects:
                values[key] = value
        return UpgradeEffects(**values)

    def check_purchase(self, track_id: str, station_kind: str, credits: int, cargo,  # type: ignore[no-untyped-def]
                       advanced_tier: int = 0) -> int:
        """The tier that would be bought next, or :class:`UpgradeError` saying why not.
        ``advanced_tier``: tiers up to this are also fitted here (friendly advanced civilisations, SH-014)."""
        track = upgrade(track_id)
        nxt = self.tier(track_id) + 1
        if nxt >= MAX_TIER:
            raise UpgradeError(f"{track.name.upper()} IS FULLY UPGRADED")
        tier = track.tiers[nxt]
        if not sold_at(station_kind, track_id, nxt) and nxt > advanced_tier:
            raise UpgradeError(f"{tier.name.upper()} {track.name.upper()} IS FITTED AT {where_sold(track_id, nxt)}")
        if credits < tier.credits:
            raise UpgradeError("NOT ENOUGH CREDITS")
        for resource_id, units in tier.materials:
            if cargo.units(resource_id) < units:
                raise UpgradeError("MISSING MATERIALS")
        return nxt


_EFFECT_TEXT = {
    "thrust": "THRUST x{:.2f}", "max_speed": "TOP SPEED x{:.2f}", "fuel_use": "FUEL USE x{:.2f}",
    "scan_range": "SCAN RANGE x{:.1f}", "laser_rate": "EXTRACTION x{:.2f}", "laser_heat": "LASER HEAT x{:.1f}",
    "shield_regen": "SHIELD RECOVERY x{:.2f}", "fuel_capacity": "FUEL TANK +{:.0f}",
    "cargo_capacity": "CARGO HOLD +{:.0f} T", "shield_capacity": "SHIELDS +{:.0f}",
}


def describe_tier(track_id: str, tier: int) -> list[str]:
    """Player-facing lines for what a tier gives (relative to a stock ship)."""
    definition = upgrade(track_id).tiers[tier]
    if track_id == "weapons":
        if definition.effect("weapon_damage", 0) <= 0:
            return ["NO WEAPON FITTED"]
        rate = 1.0 / definition.effect("weapon_cooldown", 1.0)
        return [f"DAMAGE {definition.effect('weapon_damage', 0):g} PER BOLT",
                f"{rate:.1f} SHOTS/S, {definition.effect('weapon_energy', 0):g} POWER EACH",
                f"BOLT SPEED {definition.effect('weapon_speed', 0):.0f}"]
    lines = [_EFFECT_TEXT[k].format(v) for k, v in definition.effects
             if (k in _EFFECT_TEXT) and v not in (0, 1.0)]
    return lines or ["STANDARD FIT"]


@dataclass
class Bolt:
    pos: Vector2
    vel: Vector2
    damage: float
    age: float = 0.0


@dataclass
class PulseCannon:
    damage: float = 0.0
    cooldown: float = 1.0
    energy: float = 0.0
    speed: float = 0.0
    timer: float = 0.0  # seconds until the next shot

    @property
    def installed(self) -> bool:
        return self.damage > 0

    def configure(self, effects: UpgradeEffects) -> None:
        self.damage = effects.weapon_damage
        self.cooldown = effects.weapon_cooldown
        self.energy = effects.weapon_energy
        self.speed = effects.weapon_speed


@dataclass(frozen=True)
class RockShattered:
    target_id: str
    pos: Vector2
    radius: float
    pieces: int


@dataclass(frozen=True)
class BoltHit:
    pos: Vector2
    damage: float


@dataclass(frozen=True)
class WeaponFired:
    pos: Vector2
