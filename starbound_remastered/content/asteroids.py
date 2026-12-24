"""Asteroid composition classes for mining (SH-008). Pure data."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AsteroidClassDef:
    id: str
    name: str
    resources: tuple[tuple[str, float], ...]  # (resource id, weight)
    tint: str  # palette name used to mark the asteroid's class in the HUD
    richness: float  # yield multiplier


ASTEROID_CLASS_LIST: tuple[AsteroidClassDef, ...] = (
    AsteroidClassDef("carbonaceous", "Carbonaceous", (("carbon", 5), ("silicates", 3), ("water_ice", 2), ("nickel", 1)),
                     "gunmetal", 1.0),
    AsteroidClassDef("silicate", "Silicate", (("silicates", 5), ("iron", 3), ("nickel", 1.5), ("copper", 1)),
                     "sand", 1.0),
    AsteroidClassDef("metallic", "Metallic", (("iron", 5), ("nickel", 3), ("titanium", 1.5), ("copper", 1.5),
                                              ("platinum", 0.5)), "silver", 0.85),
    AsteroidClassDef("icy", "Icy", (("water_ice", 6), ("methane_ice", 3), ("carbon", 1), ("helium3", 0.4)),
                     "ice", 1.2),
    AsteroidClassDef("radioactive", "Radioactive", (("uranium", 3), ("iron", 3), ("rare_earths", 1.5)),
                     "lime", 0.7),
    AsteroidClassDef("crystalline", "Crystalline", (("silicates", 3), ("rare_earths", 2), ("aurorite", 1)),
                     "orchid", 0.6),
)
ASTEROID_CLASSES: dict[str, AsteroidClassDef] = {c.id: c for c in ASTEROID_CLASS_LIST}
