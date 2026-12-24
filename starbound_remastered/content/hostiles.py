"""Hostile and patrol ship classes (SH-015). Pure data; the designs are original.

Speeds are in m/s, accelerations in m/s² (a few g, like the player's drive), turn rates in rad/s, weapon
spread in radians (the aim error each shot may have) and ranges in m. Their pilots fly with flight
assist: ``max_speed`` is the speed they choose to fight at, not a limit of the drive.
Raiders are a little slower than the player's stock ship, so running away is
always a choice. Patrol numbers are scaled by their civilisation's tech
level (``tech_scale``).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class HostileClass:
    id: str
    name: str
    faction: str  # raiders | patrol
    hull: float
    shield: float
    accel: float
    max_speed: float
    turn_rate: float
    radius: float
    damage: float
    cooldown: float
    bolt_speed: float
    spread: float
    weapon_range: float
    preferred_range: float
    flee_below: float  # hull fraction at which it runs (0: never)
    bounty: int
    loot_units: tuple[int, int]  # salvage dropped when destroyed

    def __post_init__(self) -> None:
        for name in ("hull", "accel", "max_speed", "turn_rate", "radius", "damage", "cooldown", "bolt_speed",
                     "weapon_range", "preferred_range"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{self.id}.{name} must be positive")
        if self.preferred_range >= self.weapon_range:
            raise ValueError(f"{self.id}: it must want to be inside its weapon range")


HOSTILE_CLASSES: tuple[HostileClass, ...] = (
    HostileClass("raider", "Raider skiff", "raiders", hull=30, shield=10, accel=68, max_speed=205, turn_rate=3.2,
                 radius=6, damage=4.5, cooldown=0.85, bolt_speed=340, spread=0.10, weapon_range=260,
                 preferred_range=150, flee_below=0.25, bounty=300, loot_units=(3, 8)),
    HostileClass("gunship", "Raider gunship", "raiders", hull=60, shield=25, accel=45, max_speed=175, turn_rate=2.4,
                 radius=9, damage=7.0, cooldown=1.1, bolt_speed=320, spread=0.08, weapon_range=300,
                 preferred_range=200, flee_below=0.2, bounty=700, loot_units=(8, 16)),
    HostileClass("patrol", "Patrol cutter", "patrol", hull=50, shield=30, accel=62, max_speed=220, turn_rate=3.0,
                 radius=7, damage=6.0, cooldown=0.75, bolt_speed=380, spread=0.05, weapon_range=300,
                 preferred_range=170, flee_below=0.0, bounty=0, loot_units=(0, 0)),
)
HOSTILES: dict[str, HostileClass] = {h.id: h for h in HOSTILE_CLASSES}

#: Salvage raiders carry: common ship-building resources.
SALVAGE_RESOURCES: tuple[str, ...] = ("iron", "nickel", "copper", "titanium", "carbon", "hydrogen")


def tech_scale(tech: int) -> float:
    """Patrol toughness and firepower by tech level: 0.9 at tech 1 up to 1.3 at tech 5."""
    return 0.8 + 0.1 * max(1, min(5, tech))


# Sprites, nose pointing right. Letters map to colours in render/sprites.py; ``f`` is the faction colour.
HOSTILE_ROWS: dict[str, tuple[str, ...]] = {
    "raider": (
        "..dd.......",
        "..dfd......",
        "...dfdd....",
        ".edsssrrw..",
        "egsssssrrrw",
        ".edsssrrw..",
        "...dfdd....",
        "..dfd......",
        "..dd.......",
    ),
    "gunship": (
        ".dddd............",
        ".dffdd...........",
        "..dffddd.........",
        "...dsssddd.......",
        ".edssssssrrr.....",
        "egssssssssrrrrw..",
        "eggsssccsssrrrrww",
        "egssssssssrrrrw..",
        ".edssssssrrr.....",
        "...dsssddd.......",
        "..dffddd.........",
        ".dffdd...........",
        ".dddd............",
    ),
    "patrol": (
        "...ff..........",
        "...fsf.........",
        "....fssd.......",
        "..ddsssssd.....",
        ".esssccsssdd...",
        "egssscicssssfw.",
        ".esssccsssdd...",
        "..ddsssssd.....",
        "....fssd.......",
        "...fsf.........",
        "...ff..........",
    ),
}
