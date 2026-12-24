"""Universe and galaxy descriptions.

A :class:`Universe` is fully described by its seed. Galaxies are small
records derived on demand from ``hash(seed, index)``. A galaxy's shape is a
density function over its sector grid, and sectors use that density to decide
how many stars and points of interest they contain.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cached_property, lru_cache

from starbound_remastered.core.rng import fractal_noise, rng_for
from starbound_remastered.sim.universe import names

GALAXY_KINDS: tuple[str, ...] = ("spiral", "elliptical", "irregular")
_GALAXY_SALT = 0x6A1A


@dataclass(frozen=True)
class Galaxy:
    universe_seed: int
    index: int
    name: str
    kind: str
    radius: int  # in sectors
    arms: int
    twist: float  # how tightly spiral arms wind
    rotation: float  # radians
    richness: float  # overall star-density multiplier
    #: Position on the intergalactic map (for navigation, SH-017), in arbitrary map units.
    map_x: float
    map_y: float

    @cached_property
    def seed(self) -> int:
        return hash_galaxy_seed(self.universe_seed, self.index)

    def density(self, sx: int, sy: int) -> float:
        """Relative star density in ``[0, 1]`` for the sector at ``(sx, sy)``."""
        x, y = sx + 0.5, sy + 0.5
        r = math.hypot(x, y) / self.radius
        if r > 1.25:
            return 0.0
        falloff = max(0.0, 1.0 - r * r)
        noise = fractal_noise(self.seed, x / 6.0, y / 6.0, octaves=3)
        if self.kind == "spiral":
            core = math.exp(-((r / 0.16) ** 2))
            theta = math.atan2(y, x) - self.rotation
            # Logarithmic-style spiral: the arm angle advances with radius.
            phase = self.arms * (theta - self.twist * math.log(r + 0.05))
            arm = ((math.cos(phase) + 1.0) / 2.0) ** 3
            value = core + arm * 0.85 * falloff + 0.12 * falloff + (noise - 0.5) * 0.25 * falloff
        elif self.kind == "elliptical":
            value = math.exp(-((r / 0.5) ** 2)) * 0.95 + (noise - 0.5) * 0.15 * falloff
        else:  # irregular
            value = max(0.0, noise - 0.35) * 1.8 * falloff + 0.05 * falloff
        return max(0.0, min(1.0, value * self.richness))


def hash_galaxy_seed(universe_seed: int, index: int) -> int:
    return rng_for(universe_seed, _GALAXY_SALT, index).getrandbits(63)


@lru_cache(maxsize=64)
def _make_galaxy(universe_seed: int, index: int) -> Galaxy:
    rng = rng_for(universe_seed, _GALAXY_SALT, index, 1)
    # The starting galaxy is always a spiral: a recognisable, well-populated home.
    kind = "spiral" if index == 0 else rng.choice(GALAXY_KINDS)
    angle = rng.uniform(0, 2 * math.pi)
    distance = 0.0 if index == 0 else 100.0 * index + rng.uniform(-30, 30)
    return Galaxy(
        universe_seed=universe_seed,
        index=index,
        name=names.galaxy_name(rng, kind),
        kind=kind,
        radius=rng.randint(48, 96) if kind != "irregular" else rng.randint(32, 64),
        arms=rng.randint(2, 4),
        twist=rng.uniform(2.2, 4.0) * rng.choice((-1, 1)),
        rotation=rng.uniform(0, 2 * math.pi),
        richness=rng.uniform(0.9, 1.15),
        map_x=math.cos(angle) * distance,
        map_y=math.sin(angle) * distance,
    )


@dataclass(frozen=True)
class Universe:
    seed: int

    @property
    def galaxy_count(self) -> int:
        return rng_for(self.seed, _GALAXY_SALT).randint(5, 9)

    def galaxy(self, index: int) -> Galaxy:
        if not 0 <= index < self.galaxy_count:
            raise IndexError(f"galaxy index {index} out of range 0..{self.galaxy_count - 1}")
        return _make_galaxy(self.seed, index)

    def galaxies(self) -> list[Galaxy]:
        return [self.galaxy(i) for i in range(self.galaxy_count)]
