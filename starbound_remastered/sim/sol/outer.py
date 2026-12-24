"""Beyond Neptune (SHR-016): the heliosphere's boundaries, the interstellar medium, and the small bodies of the
Kuiper belt, the scattered disk and the Oort cloud.

**The heliosphere.** The solar wind leaves the Sun at about 400 km/s and thins as 1/r². It slows abruptly at
the *termination shock* (Voyager 1 crossed it at 94 AU in 2004, Voyager 2 at 84 AU in 2007), flows on hot and
slow through the *heliosheath*, and meets the interstellar medium at the *heliopause* (Voyager 1 at 121.6 AU in
2012, Voyager 2 at 119 AU in 2018). Both surfaces are nearest the Sun towards the *nose*, the direction the
interstellar wind comes from (ecliptic longitude 255.4°, latitude 5.2°: IBEX, McComas et al. 2015), and
stretch away from it. Here they are smooth surfaces of revolution about the nose, fitted to Voyager 1's
crossings (92 AU and 118 AU along its path); the north-south asymmetry that the interstellar magnetic field
causes is left out, so along Voyager 2's southern path they come about 13 AU and 8 AU too far out. Plasma values in each region are typical measured ones (Voyager plasma and
magnetometer data; the local interstellar cloud from Frisch et al. 2011).

**Small bodies** are generated, not catalogued: deterministic populations whose numbers per volume follow the
measured ones, built cell by cell around the ship, so that the space between them is as empty as it really is.

* *Kuiper belt* (30-50 AU): about 100,000 bodies larger than 100 km, sizes from a broken power law (N(>D) ∝
  D^-3 above 100 km, D^-2 below; Fraser et al. 2014), the classical belt's thin cold core and its hot,
  inclined population, and the plutinos in Neptune's 3:2 resonance at 39.4 AU. Their orbits are drawn as
  circles turning at Kepler's rate for their distance.
* *Scattered disk* (50-1000 AU): a sparse, highly inclined population thinning as r^-2.5.
* *Oort cloud* (2,000-100,000 AU): about 10^12 comet nuclei larger than a kilometre, density ∝ r^-3.5 (the
  inner cloud holds most of them), isotropic, at rest (their orbits take millions of years).

Only bodies of at least ``MIN_DIAMETER`` of each population are made; a body's brightness follows from its
size, albedo and distances, so nearly all are far below what the eye can see.
"""

from __future__ import annotations

import math
import zlib
from dataclasses import dataclass

import numpy as np

from starbound_remastered.core.units import AU, GM_SUN
from starbound_remastered.sim import astro

Vec3 = tuple[float, float, float]

# The heliosphere -------------------------------------------------------------------------------------------------
NOSE: Vec3 = astro.lonlat_to_vector(math.radians(255.4), math.radians(5.2))
TERMINATION_SHOCK_AU = 90.0  # at the nose
HELIOPAUSE_AU = 114.0  # at the nose
TS_STRETCH = 0.2  # how much farther the shock is towards the tail: r = r_nose (1 + k (1 - cos θ))
HP_STRETCH = 0.3
#: Interstellar wind and medium (the local interstellar cloud).
ISM_DENSITY = 0.07  # protons /cm³ (plus ~0.2 neutral hydrogen atoms)
ISM_NEUTRAL = 0.2
ISM_TEMPERATURE = 7500.0
ISM_SPEED = 26.0  # km/s, relative to the Sun
ISM_FIELD = 0.5  # nT


@dataclass(frozen=True)
class Region:
    name: str
    density: float  # protons /cm³
    temperature: float  # K
    speed: float  # km/s, bulk flow
    field: float  # nT
    cosmic_rays: float  # galactic cosmic-ray intensity (> 70 MeV) relative to that at 1 AU


def boundary(direction: Vec3, nose_au: float, stretch: float) -> float:
    """The radius (AU) of a heliospheric boundary in a direction (ecliptic unit vector)."""
    c = direction[0] * NOSE[0] + direction[1] * NOSE[1] + direction[2] * NOSE[2]
    return nose_au * (1.0 + stretch * (1.0 - c))


def region(pos: Vec3) -> Region:
    """The plasma environment at a heliocentric point (ecliptic, m)."""
    r = math.sqrt(pos[0] ** 2 + pos[1] ** 2 + pos[2] ** 2)
    if r <= 0:
        return Region("CORONA", 1e8, 1.5e6, 0.0, 1e5, 1.0)
    d = (pos[0] / r, pos[1] / r, pos[2] / r)
    au = r / AU
    ts = boundary(d, TERMINATION_SHOCK_AU, TS_STRETCH)
    hp = boundary(d, HELIOPAUSE_AU, HP_STRETCH)
    if au < ts:
        # Supersonic wind: density 5 /cm³ at 1 AU falling as 1/r², field ~5 nT at 1 AU falling as 1/r (Parker),
        # cosmic rays creeping up as the shielding thins (Voyager saw about 1.5x by the shock).
        return Region("SOLAR WIND", 5.0 / max(au, 0.01) ** 2, 1.2e5 * max(au, 0.01) ** -0.6, 400.0,
                      5.0 / max(au, 0.01), 1.0 + 0.5 * au / ts)
    if au < hp:
        k = (au - ts) / max(hp - ts, 1e-6)
        return Region("HELIOSHEATH", 0.002, 1.0e5, 100.0 * (1.0 - 0.8 * k), 0.15, 1.5 + 0.6 * k)
    return Region("INTERSTELLAR MEDIUM", ISM_DENSITY, ISM_TEMPERATURE, ISM_SPEED, ISM_FIELD, 2.4)


# Small bodies ----------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Population:
    name: str
    r_min_au: float
    r_max_au: float
    cell_au: float
    min_diameter_km: float


KUIPER = Population("KUIPER BELT", 30.0, 50.0, 1.0, 20.0)
SCATTERED = Population("SCATTERED DISK", 50.0, 1000.0, 8.0, 50.0)
OORT = Population("OORT CLOUD", 2000.0, 100_000.0, 20.0, 1.0)
POPULATIONS = (KUIPER, SCATTERED, OORT)
_SEEDS = {"KUIPER BELT": 0x4B42, "SCATTERED DISK": 0x5344, "OORT CLOUD": 0x4F43}

#: Kuiper belt surface density (bodies larger than 100 km per AU² of the ecliptic, all heights), by distance.
#: About 100,000 such bodies: most in the classical belt (42-47 AU), a ring of plutinos at 39.4 AU.
KUIPER_100KM_TOTAL = 1.0e5
#: Scattered disk: about 10^5 larger than 100 km between 50 and 1000 AU (Trujillo et al. 2000).
SCATTERED_100KM_TOTAL = 1.0e5
#: Oort cloud: about 10^12 nuclei larger than 1 km.
OORT_TOTAL = 1.0e12


def _kuiper_profile(r_au: np.ndarray) -> np.ndarray:
    """Relative surface density of the Kuiper belt by heliocentric distance (AU)."""
    classical = np.exp(-0.5 * ((r_au - 44.5) / 1.8) ** 2)
    hot = 0.35 * np.exp(-0.5 * ((r_au - 43.0) / 4.5) ** 2)
    plutinos = 0.45 * np.exp(-0.5 * ((r_au - 39.4) / 0.35) ** 2)
    inner = np.clip((r_au - 30.0) / 4.0, 0.0, 1.0)
    outer = np.where(r_au > 47.5, np.exp(-(r_au - 47.5) / 0.8), 1.0)  # the "Kuiper cliff"
    return (classical + hot + plutinos) * inner * outer


def _kuiper_norm() -> float:
    r = np.linspace(30.0, 50.0, 4001)
    area = np.trapezoid(_kuiper_profile(r) * 2.0 * np.pi * r, r)
    return KUIPER_100KM_TOTAL / area


_KUIPER_NORM = _kuiper_norm()


def _count_above(d_km: float, n_100: float) -> float:
    """Bodies larger than ``d_km`` given ``n_100`` larger than 100 km: N ∝ D^-3 above 100 km, D^-2 below."""
    if d_km >= 100.0:
        return n_100 * (100.0 / d_km) ** 3
    return n_100 * (100.0 / d_km) ** 2


def _sizes(rng: np.random.Generator, n: int, d_min: float) -> np.ndarray:
    """``n`` diameters (km) from the broken power law above ``d_min``."""
    u = rng.random(n)
    n_total = _count_above(d_min, 1.0)
    above = u * n_total  # the count of bodies larger than D, uniformly in rank
    d = np.where(above >= 1.0, 100.0 / np.sqrt(np.maximum(above, 1e-30)), 100.0 / np.cbrt(np.maximum(above, 1e-30)))
    return np.minimum(d, 900.0)


def _cell_rng(pop: Population, key: tuple[int, ...]) -> np.random.Generator:
    return np.random.default_rng(zlib.crc32(repr((pop.name, key)).encode()) ^ _SEEDS[pop.name])


@dataclass
class Bodies:
    """A batch of small bodies (numpy arrays): heliocentric positions (ecliptic, m), diameters (km),
    geometric albedos, population names and designations."""

    pos: np.ndarray
    diameter: np.ndarray
    albedo: np.ndarray
    population: list[str]
    designation: list[str]

    def __len__(self) -> int:
        return len(self.diameter)

    @staticmethod
    def empty() -> "Bodies":
        return Bodies(np.zeros((0, 3)), np.zeros(0), np.zeros(0), [], [])

    @staticmethod
    def concat(parts: list["Bodies"]) -> "Bodies":
        parts = [p for p in parts if len(p)]
        if not parts:
            return Bodies.empty()
        return Bodies(np.concatenate([p.pos for p in parts]), np.concatenate([p.diameter for p in parts]),
                      np.concatenate([p.albedo for p in parts]), sum((p.population for p in parts), []),
                      sum((p.designation for p in parts), []))

    def magnitudes(self, observer: np.ndarray) -> np.ndarray:
        """Apparent V magnitudes seen from ``observer`` (heliocentric, m): H from size and albedo, at zero
        phase (out here the phase angle is small)."""
        h = 5.0 * np.log10(1329.0 / (self.diameter * np.sqrt(self.albedo)))
        r = np.linalg.norm(self.pos, axis=1) / AU
        delta = np.linalg.norm(self.pos - observer, axis=1) / AU
        return h + 5.0 * np.log10(np.maximum(r * delta, 1e-12))


def _kuiper_cell(ir: int, ia: int, t: float) -> Bodies:
    """One Kuiper belt cell: ``ir`` AU rings, ``ia`` arcs of about one AU at J2000, turned to ``t``."""
    pop = KUIPER
    r0 = float(ir)
    arcs = max(1, int(2 * math.pi * r0))
    rng = _cell_rng(pop, (ir, ia))
    expected = float(_KUIPER_NORM * _kuiper_profile(np.array([r0 + 0.5]))[0] * 2 * math.pi * (r0 + 0.5) / arcs)
    n = rng.poisson(_count_above(pop.min_diameter_km, expected))
    if n == 0:
        return Bodies.empty()
    r = (r0 + rng.random(n)) * AU
    lon = (ia + rng.random(n)) / arcs * 2 * math.pi
    # Inclinations: a cold core (σ 2°) and a hot population (σ 15°); positions along each orbit at random.
    hot = rng.random(n) < 0.45
    inc = np.radians(np.abs(rng.normal(0.0, np.where(hot, 15.0, 2.0))))
    u = rng.random(n) * 2 * math.pi
    n_motion = np.sqrt(GM_SUN / r ** 3)
    lon = lon + n_motion * t
    z = r * np.sin(inc) * np.sin(u)
    rho = np.sqrt(np.maximum(r * r - z * z, 0.0))
    pos = np.stack([rho * np.cos(lon), rho * np.sin(lon), z], axis=1)
    d = _sizes(rng, n, pop.min_diameter_km)
    albedo = np.clip(rng.lognormal(math.log(0.09), 0.5, n), 0.03, 0.7)
    names = [f"KBO {ir:02d}{ia:03d}-{k}" for k in range(n)]
    return Bodies(pos, d, albedo, [pop.name] * n, names)


def _cube_cell(pop: Population, key: tuple[int, int, int], t: float) -> Bodies:
    """A cubic cell of the scattered disk or the Oort cloud."""
    rng = _cell_rng(pop, key)
    size = pop.cell_au * AU
    centre = (np.array(key, dtype=np.float64) + 0.5) * size
    r_au = float(np.linalg.norm(centre)) / AU
    if not pop.r_min_au <= r_au <= pop.r_max_au:
        return Bodies.empty()
    vol = pop.cell_au ** 3
    if pop is OORT:
        # n(r) = N0 r^-3.5 with ∫ 4π r² n dr = OORT_TOTAL over the cloud.
        k = 2.0 * (pop.r_min_au ** -0.5 - pop.r_max_au ** -0.5)
        n0 = OORT_TOTAL / (4.0 * math.pi * k)
        expected = n0 * r_au ** -3.5 * vol
    else:
        # n(r) ∝ r^-2.5 in a disk of half-thickness 0.35 r (inclinations up to ~40°).
        k = (2.0 * math.pi * 0.7) * (pop.r_max_au ** 0.5 - pop.r_min_au ** 0.5) / 0.5
        n0 = _count_above(pop.min_diameter_km, SCATTERED_100KM_TOTAL) / k
        z = abs(centre[2]) / AU
        expected = n0 * r_au ** -2.5 * vol if z < 0.35 * r_au else 0.0
    n = rng.poisson(expected)
    if n == 0:
        return Bodies.empty()
    pos = centre + (rng.random((n, 3)) - 0.5) * size
    if pop is SCATTERED:
        r = np.linalg.norm(pos[:, :2], axis=1)
        turn = np.sqrt(GM_SUN / np.maximum(np.linalg.norm(pos, axis=1), AU) ** 3) * t
        lon = np.arctan2(pos[:, 1], pos[:, 0]) + turn
        pos = np.stack([r * np.cos(lon), r * np.sin(lon), pos[:, 2]], axis=1)
        d = _sizes(rng, n, pop.min_diameter_km)
        albedo = np.clip(rng.lognormal(math.log(0.08), 0.5, n), 0.03, 0.7)
        names = [f"SDO {key[0]:+d}{key[1]:+d}{key[2]:+d}-{k}" for k in range(n)]
    else:
        # Comet nuclei: 1-20 km, N(>D) ∝ D^-1.9 (Snodgrass et al. 2011), dark (albedo ~0.04).
        u = rng.random(n)
        d = np.minimum(1.0 * (1.0 - u) ** (-1.0 / 1.9), 60.0)
        albedo = np.full(n, 0.04)
        names = [f"OORT {key[0]:+d}{key[1]:+d}{key[2]:+d}-{k}" for k in range(n)]
    return Bodies(pos, d, albedo, [pop.name] * n, names)


class SmallBodies:
    """The small bodies around a point, built cell by cell and cached (cells are deterministic)."""

    def __init__(self, max_cells: int = 4000) -> None:
        self._cells: dict[tuple, Bodies] = {}
        self.max_cells = max_cells

    def _cell(self, key: tuple, build) -> Bodies:  # type: ignore[no-untyped-def]
        hit = self._cells.get(key)
        if hit is None:
            if len(self._cells) > self.max_cells:
                self._cells.clear()
            hit = build()
            self._cells[key] = hit
        return hit

    def near(self, pos: Vec3, t: float, radius: float) -> Bodies:
        """Every generated body within ``radius`` metres of a heliocentric point (ecliptic) at ``t``."""
        p = np.asarray(pos, dtype=np.float64)
        r_au = float(np.linalg.norm(p)) / AU
        reach = radius / AU
        parts: list[Bodies] = []
        if KUIPER.r_min_au - reach <= r_au <= KUIPER.r_max_au + reach:
            # Cells are at their J2000 longitudes and turn at Kepler's rate; look where they came from.
            lon_now = math.atan2(p[1], p[0])
            for ir in range(max(int(KUIPER.r_min_au), int(r_au - reach) - 1),
                            min(int(KUIPER.r_max_au), int(r_au + reach) + 1) + 1):
                ring = ir + 0.5
                arcs = max(1, int(2 * math.pi * ir))
                turned = math.sqrt(GM_SUN / (ring * AU) ** 3) * t
                lon0 = (lon_now - turned) % (2 * math.pi)
                spread = (reach + 1.5) / max(ring, 1.0)
                a0 = int(math.floor((lon0 - spread) / (2 * math.pi) * arcs))
                a1 = int(math.floor((lon0 + spread) / (2 * math.pi) * arcs))
                for ia in range(a0, a1 + 1):
                    k = ia % arcs
                    cell = self._cell(("kb", ir, k, round(t / 86_400.0)), lambda ir=ir, k=k: _kuiper_cell(ir, k, t))
                    parts.append(cell)
        for pop in (SCATTERED, OORT):
            if not pop.r_min_au - reach <= r_au <= pop.r_max_au + reach:
                continue
            c = pop.cell_au * AU
            lo = np.floor((p - radius) / c).astype(int)
            hi = np.floor((p + radius) / c).astype(int)
            if np.prod(hi - lo + 1) > 512:
                continue  # too wide a search for this population's cells (the census caps its radius)
            day = round(t / 86_400.0) if pop is SCATTERED else 0
            for i in range(lo[0], hi[0] + 1):
                for j in range(lo[1], hi[1] + 1):
                    for k in range(lo[2], hi[2] + 1):
                        key = (pop.name, i, j, k, day)
                        parts.append(self._cell(key, lambda pop=pop, i=i, j=j, k=k: _cube_cell(pop, (i, j, k), t)))
        found = Bodies.concat(parts)
        if not len(found):
            return found
        keep = np.linalg.norm(found.pos - p, axis=1) <= radius
        idx = np.flatnonzero(keep)
        return Bodies(found.pos[idx], found.diameter[idx], found.albedo[idx],
                      [found.population[i] for i in idx], [found.designation[i] for i in idx])


@dataclass(frozen=True)
class Census:
    """What the ship's sensors count around it: the population it is in, how many bodies within
    ``radius`` and the nearest one."""

    population: str
    radius: float
    count: int
    nearest: str
    nearest_distance: float  # m, inf when none
    nearest_diameter: float  # km


def population_at(pos: Vec3) -> str:
    """The small-body population a heliocentric point is in ("" between them)."""
    r = math.sqrt(pos[0] ** 2 + pos[1] ** 2 + pos[2] ** 2) / AU
    for pop in POPULATIONS:
        if pop.r_min_au <= r <= pop.r_max_au:
            return pop.name
    return ""


def census(bodies: SmallBodies, pos: Vec3, t: float) -> Census:
    """Count the bodies around a heliocentric point: within 1 AU in the Kuiper belt and the scattered disk,
    within 20 AU in the Oort cloud (where they are farther apart)."""
    name = population_at(pos)
    if not name:
        return Census("", 0.0, 0, "", math.inf, 0.0)
    radius = (20.0 if name == OORT.name else 1.0) * AU
    found = bodies.near(pos, t, radius)
    if not len(found):
        return Census(name, radius, 0, "", math.inf, 0.0)
    d = np.linalg.norm(found.pos - np.asarray(pos), axis=1)
    i = int(np.argmin(d))
    return Census(name, radius, len(found), found.designation[i], float(d[i]), float(found.diameter[i]))
