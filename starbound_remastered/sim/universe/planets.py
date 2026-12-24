"""Planet generation (SH-006): type, biomes, atmosphere, temperature, gravity, resources, hazards.

A profile is a pure function of the body's seed and physical context (star
class, orbit distance, size, parent). The model is simple and tuned for play,
with the causes kept understandable:

1. **Equilibrium temperature** from stellar luminosity and orbital distance:
   ``T = 278 K · L^¼ / √AU · (1 − albedo)^¼``, with distances in metres (``AU_PX`` is metres per AU).
   Profiles are still generated from the compressed generator's draws (radius and orbit in its units),
   so every world keeps the type, air and deposits it always had.
2. **Type** from that temperature and the planet's size (giants are gaseous).
3. **Atmosphere** from type and size; the greenhouse effect then raises the
   surface temperature.
4. **Gravity, biomes, resource deposits and hazards** follow from the above.
"""

from __future__ import annotations

import math

from starbound_remastered.core.units import AU
import random
from dataclasses import dataclass
from functools import lru_cache

from starbound_remastered.content.biomes import ATMOSPHERE_LABELS, PLANET_TYPE_LABELS, biomes_for
from starbound_remastered.core.rng import rng_for

AU_PX = AU  # metres per astronomical unit (the name dates from the compressed map)
ALBEDO_FACTOR = 0.915  # (1 - 0.3)^0.25
#: Luminosity relative to a G-class star (compressed for gameplay variety).
STAR_LUMINOSITY = {"M": 0.06, "K": 0.35, "G": 1.0, "F": 2.2, "A": 8.0, "B": 40.0, "O": 150.0, "D": 0.02}
#: Temperature of a body with no star (rogue planets), in kelvin.
INTERSTELLAR_TEMPERATURE = 40.0
LEGACY_ORBIT_M = AU / 300.0  # metres per orbit unit of the compressed generator
ROGUE_RADIUS_M = (3.0e6, 7.5e6)  # rogue planets' real radii (sim.scale.POI_RADIUS_M)

FROZEN_MAX_K = 265.0
OCEANIC_MAX_K = 360.0

_SALT = 0x91A7E7


@dataclass(frozen=True)
class Atmosphere:
    kind: str  # none | thin | breathable | toxic | corrosive | dense
    pressure: float  # atmospheres at the surface (cloud tops for gas giants)
    composition: tuple[str, ...]

    @property
    def breathable(self) -> bool:
        return self.kind == "breathable"

    @property
    def label(self) -> str:
        return ATMOSPHERE_LABELS.get(self.kind, self.kind)


@dataclass(frozen=True)
class BiomeShare:
    biome: str
    coverage: float  # fraction of the surface, shares sum to 1


@dataclass(frozen=True)
class Deposit:
    resource: str
    abundance: float  # 0..1

    @property
    def richness(self) -> str:
        return "Rich" if self.abundance >= 0.66 else "Moderate" if self.abundance >= 0.33 else "Trace"


@dataclass(frozen=True)
class Hazard:
    kind: str
    severity: float  # 0..1


@dataclass(frozen=True)
class PlanetProfile:
    planet_type: str
    equilibrium_temperature: float  # kelvin, before greenhouse warming
    temperature: float  # kelvin, mean surface
    gravity: float  # in g
    atmosphere: Atmosphere
    biomes: tuple[BiomeShare, ...]
    deposits: tuple[Deposit, ...]
    hazards: tuple[Hazard, ...]
    has_rings: bool = False
    tidally_heated: bool = False

    @property
    def type_label(self) -> str:
        return PLANET_TYPE_LABELS[self.planet_type]

    @property
    def temperature_c(self) -> int:
        return round(self.temperature - 273.15)

    @property
    def landable(self) -> bool:
        """Solid surface to land on. Gas giants have none (SH-007 refuses landing)."""
        return self.planet_type != "gaseous"

    def hazard(self, kind: str) -> float:
        return next((h.severity for h in self.hazards if h.kind == kind), 0.0)

    @property
    def danger(self) -> float:
        """Overall danger, 0..1 (worst single hazard)."""
        return max((h.severity for h in self.hazards), default=0.0)

    @property
    def habitability(self) -> float:
        """How close the world is to comfortable for an unprotected human-like explorer, 0..1."""
        if not self.atmosphere.breathable:
            return 0.0
        temp_score = max(0.0, 1.0 - abs(self.temperature - 288.0) / 45.0)
        gravity_score = max(0.0, 1.0 - abs(self.gravity - 1.0) / 0.8)
        return round(temp_score * gravity_score * (1.0 - 0.5 * self.danger), 3)


# --- Generation -------------------------------------------------------------------------------


def equilibrium_temperature(star_class: str | None, distance: float | None) -> float:
    """Equilibrium temperature (K) at ``distance`` metres from a star of ``star_class``."""
    if star_class is None or distance is None:
        return INTERSTELLAR_TEMPERATURE
    luminosity = STAR_LUMINOSITY.get(star_class, 1.0)
    au = max(distance, 1e-3 * AU) / AU_PX
    return 278.0 * luminosity ** 0.25 / math.sqrt(au) * ALBEDO_FACTOR


def _choose_type(rng: random.Random, t_eq: float, size_class: str, is_moon: bool, tidal: bool) -> str:
    if size_class == "giant" and not is_moon:
        return "gaseous"
    if size_class == "large" and not is_moon and rng.random() < (0.6 if t_eq < 200 else 0.15):
        return "gaseous"
    if t_eq > 700:
        weights = {"volcanic": 0.6, "rocky": 0.4}
    elif t_eq > 400:
        weights = {"volcanic": 0.35, "desert": 0.4, "rocky": 0.25}
    elif t_eq > 300:
        weights = {"desert": 0.45, "oceanic": 0.25, "rocky": 0.2, "volcanic": 0.1}
    elif t_eq > 250:
        weights = {"oceanic": 0.5, "rocky": 0.3, "desert": 0.2}
    elif t_eq > 180:
        weights = {"frozen": 0.4, "rocky": 0.35, "oceanic": 0.15, "desert": 0.1}
    else:
        weights = {"frozen": 0.7, "rocky": 0.3}
    if size_class == "small" or is_moon:  # too little gravity to hold oceans under an atmosphere
        if "oceanic" in weights:
            weights["oceanic"] *= 0.25
    if tidal:
        weights["volcanic"] = weights.get("volcanic", 0.0) + 0.8
    kinds = list(weights)
    return rng.choices(kinds, weights=[weights[k] for k in kinds])[0]


_ATMOSPHERE_ODDS: dict[str, dict[str, float]] = {
    "rocky": {"none": 0.6, "thin": 0.35, "toxic": 0.05},
    "desert": {"none": 0.25, "thin": 0.5, "toxic": 0.25},
    "oceanic": {"breathable": 0.55, "toxic": 0.3, "thin": 0.15},
    "volcanic": {"toxic": 0.6, "corrosive": 0.3, "thin": 0.1},
    "frozen": {"none": 0.4, "thin": 0.5, "toxic": 0.1},
}
_COMPOSITIONS: dict[str, tuple[tuple[str, ...], ...]] = {
    "thin": (("carbon dioxide", "nitrogen"), ("nitrogen", "argon"), ("nitrogen", "methane")),
    "breathable": (("nitrogen", "oxygen", "argon"), ("nitrogen", "oxygen", "carbon dioxide")),
    "toxic": (("carbon dioxide", "sulfur dioxide"), ("methane", "ammonia"), ("nitrogen", "chlorine")),
    "corrosive": (("carbon dioxide", "sulfuric acid"), ("sulfur dioxide", "hydrogen sulfide")),
    "dense": (("hydrogen", "helium"), ("hydrogen", "helium", "methane")),
}
_GREENHOUSE = {"none": 0.0, "thin": 4.0, "breathable": 14.0, "toxic": 38.0, "corrosive": 70.0, "dense": 0.0}
_PRESSURE = {"thin": (0.02, 0.4), "breathable": (0.6, 2.2), "toxic": (0.5, 12.0), "corrosive": (8.0, 95.0)}


def _choose_atmosphere(rng: random.Random, planet_type: str, size_class: str, t_eq: float) -> Atmosphere:
    if planet_type == "gaseous":
        return Atmosphere("dense", round(rng.uniform(800, 3000)), rng.choice(_COMPOSITIONS["dense"]))
    odds = dict(_ATMOSPHERE_ODDS[planet_type])
    if size_class == "small":  # weak gravity loses most of its air
        odds["none"] = odds.get("none", 0.0) + 0.6
    if "breathable" in odds and not 235 <= t_eq <= 330:
        odds["toxic"] = odds.get("toxic", 0.0) + odds.pop("breathable")
    kinds = list(odds)
    kind = rng.choices(kinds, weights=[odds[k] for k in kinds])[0]
    if kind == "none":
        return Atmosphere("none", 0.0, ())
    lo, hi = _PRESSURE[kind]
    if planet_type == "oceanic":
        hi = min(hi, 2.5)  # keep the greenhouse effect from boiling the oceans away
    pressure = rng.uniform(lo, hi) * (0.4 if size_class == "small" else 1.0)
    return Atmosphere(kind, round(pressure, 3), rng.choice(_COMPOSITIONS[kind]))


_DENSITY = {"rocky": 1.0, "desert": 0.95, "oceanic": 0.9, "volcanic": 1.1, "frozen": 0.6, "gaseous": 0.9}


def _gravity(rng: random.Random, planet_type: str, radius: float) -> float:
    return round(_DENSITY[planet_type] * radius / 14.0 * rng.uniform(0.85, 1.15), 2)


def _choose_biomes(rng: random.Random, planet_type: str, temperature: float, atmosphere: Atmosphere
                   ) -> tuple[BiomeShare, ...]:
    candidates = list(biomes_for(planet_type))
    # Some biomes need suitable conditions.
    if atmosphere.kind in ("none", "corrosive") or not 260 <= temperature <= 330:
        candidates = [b for b in candidates if b.id != "oasis_basins"]  # oases need liquid water
    if planet_type == "oceanic":
        if temperature > 300:
            candidates = [b for b in candidates if b.id != "tundra_coast"]
        if not atmosphere.breathable:
            candidates = [b for b in candidates if b.id != "temperate_forest"]
    count = min(len(candidates), rng.randint(2, 4))
    chosen = rng.sample(candidates, count)
    if planet_type == "oceanic" and not any(b.id == "deep_ocean" for b in chosen):
        chosen[0] = next(b for b in biomes_for("oceanic") if b.id == "deep_ocean")
    weights = [rng.uniform(0.4, 1.0) for _ in chosen]
    if planet_type == "oceanic":  # oceans dominate ocean worlds
        weights = [w * (3.0 if b.id == "deep_ocean" else 1.0) for w, b in zip(weights, chosen)]
    total = sum(weights)
    shares = sorted(((b.id, w / total) for b, w in zip(chosen, weights)), key=lambda s: -s[1])
    return tuple(BiomeShare(b, round(c, 3)) for b, c in shares)


_DEPOSIT_WEIGHTS: dict[str, dict[str, float]] = {
    "rocky": {"iron": 3, "nickel": 2, "silicates": 3, "titanium": 1.2, "uranium": 0.8, "copper": 1.5,
              "rare_earths": 0.6, "platinum": 0.3},
    "desert": {"silicates": 3, "titanium": 1.5, "copper": 1.5, "rare_earths": 1.2, "iron": 1.5, "uranium": 0.6},
    "oceanic": {"water_ice": 2.5, "biomass": 2.5, "silicates": 1.5, "carbon": 1.5, "copper": 0.6},
    "volcanic": {"sulfur": 3, "iron": 2, "platinum": 1, "nickel": 1.2, "uranium": 1, "rare_earths": 0.6},
    "frozen": {"water_ice": 3, "methane_ice": 2.5, "carbon": 1, "nickel": 0.8, "silicates": 1},
    "gaseous": {"hydrogen": 3, "helium3": 1.5, "methane_ice": 1},
}


def _choose_deposits(rng: random.Random, planet_type: str, star_class: str | None,
                     atmosphere: Atmosphere) -> tuple[Deposit, ...]:
    weights = dict(_DEPOSIT_WEIGHTS[planet_type])
    if planet_type == "oceanic" and not atmosphere.breathable:
        weights["biomass"] *= 0.3
    # Aurorite forms only under intense radiation: hot stars, or worlds stripped of air.
    if star_class in ("O", "B", "A") or (atmosphere.kind == "none" and planet_type != "gaseous"):
        weights["aurorite"] = 0.4 if star_class in ("O", "B") else 0.15
    count = min(len(weights), rng.randint(2, 4))
    deposits: list[Deposit] = []
    pool = dict(weights)
    for _ in range(count):
        kinds = list(pool)
        pick = rng.choices(kinds, weights=[pool[k] for k in kinds])[0]
        del pool[pick]
        deposits.append(Deposit(pick, round(rng.uniform(0.1, 1.0), 2)))
    deposits.sort(key=lambda d: -d.abundance)
    return tuple(deposits)


def _hazards(rng: random.Random, planet_type: str, temperature: float, gravity: float, atmosphere: Atmosphere,
             star_class: str | None, t_eq: float, tidal: bool) -> tuple[Hazard, ...]:
    found: dict[str, float] = {}
    if temperature > 330:
        found["extreme_heat"] = (temperature - 330) / 400
    if temperature < 200:
        found["extreme_cold"] = (200 - temperature) / 150
    if atmosphere.kind == "toxic":
        found["toxic_atmosphere"] = rng.uniform(0.45, 0.8)
    if atmosphere.kind == "corrosive":
        found["corrosive_atmosphere"] = rng.uniform(0.75, 1.0)
    if atmosphere.pressure > 10:
        found["crushing_pressure"] = atmosphere.pressure / 90
    if gravity > 1.4 and planet_type != "gaseous":
        found["high_gravity"] = (gravity - 1.4) / 1.2
    if atmosphere.kind in ("none", "thin") and planet_type != "gaseous":
        stellar = 0.6 if star_class in ("O", "B") else 0.3 if star_class == "A" else 0.0
        found["radiation"] = stellar + max(0.0, (t_eq - 300) / 600)
    if planet_type == "volcanic" or tidal:
        found["volcanic_activity"] = rng.uniform(0.4, 1.0)
    if planet_type == "gaseous" or (atmosphere.pressure > 0.5 and rng.random() < 0.45):
        found["storms"] = rng.uniform(0.3, 0.9)
    if planet_type in ("rocky", "volcanic") and rng.random() < 0.35:
        found["seismic"] = rng.uniform(0.2, 0.8)
    hazards = [Hazard(k, round(min(1.0, v), 2)) for k, v in found.items() if v >= 0.15]
    hazards.sort(key=lambda h: -h.severity)
    return tuple(hazards)


def generate_profile(seed: int, radius: float, size_class: str, star_class: str | None,
                     orbit_px: float | None, parent_size_class: str | None = None) -> PlanetProfile:
    """Generate a world profile.

    ``orbit_px`` is the distance from the star (a moon uses its planet's). ``star_class``
    and ``orbit_px`` are ``None`` for rogue planets. ``parent_size_class`` is set for moons.
    """
    rng = rng_for(seed, _SALT)
    is_moon = parent_size_class is not None
    tidal = is_moon and parent_size_class in ("large", "giant") and rng.random() < 0.35
    t_eq = equilibrium_temperature(star_class, None if orbit_px is None else max(orbit_px, 1.0) * LEGACY_ORBIT_M)
    if tidal:
        t_eq += rng.uniform(15, 80)
    planet_type = _choose_type(rng, t_eq, size_class, is_moon, tidal)
    atmosphere = _choose_atmosphere(rng, planet_type, size_class, t_eq)
    temperature = t_eq + _GREENHOUSE[atmosphere.kind] * math.sqrt(atmosphere.pressure)
    # Simplified climate feedbacks keep the surface consistent with its type:
    # bright ice reflects sunlight, and oceans shed heat through evaporation.
    if planet_type == "frozen":
        temperature = min(temperature, FROZEN_MAX_K)
    elif planet_type == "oceanic":
        temperature = min(temperature, OCEANIC_MAX_K)
    gravity = _gravity(rng, planet_type, radius)
    biomes = _choose_biomes(rng, planet_type, temperature, atmosphere)
    deposits = _choose_deposits(rng, planet_type, star_class, atmosphere)
    hazards = _hazards(rng, planet_type, temperature, gravity, atmosphere, star_class, t_eq, tidal)
    has_rings = planet_type == "gaseous" and rng.random() < 0.35
    return PlanetProfile(
        planet_type=planet_type,
        equilibrium_temperature=round(t_eq, 1),
        temperature=round(temperature, 1),
        gravity=gravity,
        atmosphere=atmosphere,
        biomes=biomes,
        deposits=deposits,
        hazards=hazards,
        has_rings=has_rings,
        tidally_heated=tidal,
    )


@lru_cache(maxsize=256)
def rogue_planet_profile(seed: int, radius: float) -> PlanetProfile:
    """Profile for a starless rogue planet (always frigid). ``radius`` is real (metres); the profile is drawn
    from the size the compressed generator gave it, so it never changes."""
    legacy = _rogue_legacy_radius(radius)
    size = "small" if legacy < 30 else "medium" if legacy < 40 else "large"
    return generate_profile(seed, legacy, size, None, None)


def _rogue_legacy_radius(radius: float) -> float:
    lo, hi = ROGUE_RADIUS_M
    return round(26.0 + (min(max(radius, lo), hi) - lo) / (hi - lo) * 26.0)
