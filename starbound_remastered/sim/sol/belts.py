"""Asteroid belts (SHR-020): the main belt and ε Eridani's two belts at their real emptiness, and dense rock
fields to fly into and mine.

**Populations.** As for the Kuiper belt (``sim.sol.outer``), the belts' small bodies are generated, not
catalogued: deterministic cells of a ring, built around the ship, whose numbers follow the measured ones.

* *The main belt* (2.1-3.3 AU): about 1.2 million bodies larger than 1 km (Tedesco & Desert 2002), sizes from
  a broken power law (N(>D) ∝ D^-2.1 from 1 to 10 km, D^-1.6 above: about 9,500 over 10 km and 240 over
  100 km, as the surveys count; Bottke et al. 2005). The Kirkwood gaps at Jupiter's 3:1, 5:2, 7:3 and 2:1
  resonances (2.50, 2.82, 2.96 and 3.28 AU) are nearly empty. Inclinations scatter by about 9°.
* *ε Eridani:* a cold outer ring at 62-76 AU (Booth et al. 2017, ALMA) and a warm inner belt inside the giant
  planet's orbit, near 2.4-3.0 AU (Backman et al. 2009). Their numbers are not measured: the outer ring is
  given the Kuiper belt's, the inner belt a tenth of the main belt's.

Only bodies of at least ``min_diameter_km`` are made. Even so the belts are empty to the eye: in the main belt
the nearest body over 2 km is typically a million kilometres away, as it is in reality.

**Fields.** A real belt has nothing to mine within reach of a ship. The fields are the game's: clumps of
``FIELD_ROCKS`` tumbling rocks a few metres to ``ROCK_MAX`` across, within ``FIELD_EXTENT`` of a centre that
orbits like a family member (``sim.sol.bodies.FIELDS``; ε Eridani's in ``sim.sol.systems``). The rocks keep
still relative to the centre (their mutual pull and drift are far below anything a pilot would notice in a
visit) and are built from the field's id, so every visit finds the same rocks, less what was mined
(``world.mining``: the planar game's mining state, keyed by the rocks' ids).
"""

from __future__ import annotations

import math
import zlib
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from starbound_remastered.core.units import AU, GM_SUN
from starbound_remastered.sim.sol import outer
from starbound_remastered.sim.sol.bodies import BY_ID

Vec3 = tuple[float, float, float]

# Populations ---------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Belt:
    """A ring of small bodies round ``star`` in the plane whose pole is ``pole`` (ecliptic unit vector)."""

    name: str
    system: str
    star: str
    r_min_au: float
    r_max_au: float
    n_1km: float  # bodies larger than 1 km
    slope_small: float  # cumulative size slope from 1 km to the break
    d_break_km: float
    slope_large: float  # and above it
    inc_deg: float  # spread of inclinations
    albedo: float  # median geometric albedo
    min_diameter_km: float  # the smallest body generated
    cell_au: float  # ring width and arc length of a cell
    census_au: float  # the sensors' counting radius
    peaks: tuple[tuple[float, float, float], ...]  # surface density: (centre AU, width AU, weight) bumps
    gaps: tuple[tuple[float, float, float], ...] = ()  # (centre AU, width AU, depth 0..1)
    pole: Vec3 = (0.0, 0.0, 1.0)
    designation: str = "MB"

    def profile(self, r_au: np.ndarray) -> np.ndarray:
        """Relative surface density by distance from the star (AU)."""
        d = np.zeros_like(r_au, dtype=np.float64)
        for c, w, k in self.peaks:
            d += k * np.exp(-0.5 * ((r_au - c) / w) ** 2)
        for c, w, depth in self.gaps:
            d *= 1.0 - depth * np.exp(-0.5 * ((r_au - c) / w) ** 2)
        edge = 0.04 * (self.r_max_au - self.r_min_au)
        d *= np.clip((r_au - self.r_min_au) / edge, 0.0, 1.0) * np.clip((self.r_max_au - r_au) / edge, 0.0, 1.0)
        return d

    def count_above(self, d_km: float, n_1km: float | None = None) -> float:
        """Bodies larger than ``d_km`` (the whole belt, or scaled from ``n_1km``)."""
        n = self.n_1km if n_1km is None else n_1km
        if d_km <= self.d_break_km:
            return n * d_km ** -self.slope_small
        return n * self.d_break_km ** -self.slope_small * (d_km / self.d_break_km) ** -self.slope_large

    def sizes(self, rng: np.random.Generator, n: int) -> np.ndarray:
        """``n`` diameters (km) above ``min_diameter_km`` from the broken power law (inverting N(>D))."""
        total = self.count_above(self.min_diameter_km, 1.0)
        above = np.maximum(rng.random(n) * total, 1e-30)  # rank: bodies larger than D
        at_break = self.count_above(self.d_break_km, 1.0)
        small = above ** (-1.0 / self.slope_small)
        large = self.d_break_km * (above / at_break) ** (-1.0 / self.slope_large)
        return np.minimum(np.where(above >= at_break, small, large), 200.0)

    @property
    def gm(self) -> float:
        return BY_ID[self.star].gm if self.star in BY_ID else GM_SUN

    def axes(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """In-plane unit vectors and the pole (ecliptic)."""
        n = np.asarray(self.pole, dtype=np.float64)
        n = n / np.linalg.norm(n)
        ref = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        u = ref - n * float(ref @ n)
        u /= np.linalg.norm(u)
        return u, np.cross(n, u), n


def _norm(belt: Belt) -> float:
    """Bodies over ``min_diameter_km`` per unit of profile-weighted area (AU²)."""
    r = np.linspace(belt.r_min_au, belt.r_max_au, 4001)
    area = float(np.trapezoid(belt.profile(r) * 2.0 * np.pi * r, r))
    return belt.count_above(belt.min_diameter_km) / max(area, 1e-30)


MAIN_BELT = Belt(
    "MAIN BELT", "sol", "sun", 2.06, 3.30, 1.2e6, 2.1, 10.0, 1.6, 9.0, 0.10, 2.0, 0.05, 0.1,
    peaks=((2.30, 0.18, 0.8), (2.70, 0.22, 1.0), (3.05, 0.18, 0.85)),
    gaps=((2.502, 0.012, 0.92), (2.825, 0.010, 0.85), (2.958, 0.008, 0.8), (3.279, 0.015, 0.95)),
    designation="MB")


def _epsilon_eridani_pole() -> Vec3:
    from starbound_remastered.sim import astro
    from starbound_remastered.sim.sol import systems

    sys = systems.SYSTEMS["epsilon-eridani"]
    return astro.equatorial_to_ecliptic(systems.orbit_normal(sys.ra_deg, sys.dec_deg,
                                                             sys.orbits["epsilon-eridani-b"]))


_EPS_POLE = _epsilon_eridani_pole()
EPS_INNER = Belt(
    "INNER BELT", "epsilon-eridani", "epsilon-eridani", 2.4, 3.0, 1.2e5, 2.1, 10.0, 1.6, 6.0, 0.08, 2.0, 0.05, 0.1,
    peaks=((2.7, 0.15, 1.0),), pole=_EPS_POLE, designation="EIB")
EPS_OUTER = Belt(
    "OUTER RING", "epsilon-eridani", "epsilon-eridani", 60.0, 78.0, 1.0e9, 2.0, 100.0, 3.0, 4.0, 0.09, 20.0, 1.0,
    1.0, peaks=((69.0, 3.5, 1.0),), pole=_EPS_POLE, designation="EOR")
BELTS: tuple[Belt, ...] = (MAIN_BELT, EPS_INNER, EPS_OUTER)
BY_SYSTEM: dict[str, tuple[Belt, ...]] = {}
for _belt in BELTS:
    BY_SYSTEM[_belt.system] = BY_SYSTEM.get(_belt.system, ()) + (_belt,)
_NORMS = {b.name + b.system: _norm(b) for b in BELTS}


def _cell(belt: Belt, ir: int, ia: int, t: float) -> outer.Bodies:
    """Ring ``ir`` (``cell_au`` wide from ``r_min_au``), arc ``ia`` of about ``cell_au``, turned to ``t``."""
    r0 = belt.r_min_au + ir * belt.cell_au
    rc = r0 + 0.5 * belt.cell_au
    arcs = max(1, int(2 * math.pi * rc / belt.cell_au))
    rng = np.random.default_rng(zlib.crc32(repr((belt.system, belt.name, ir, ia)).encode()))
    expected = float(_NORMS[belt.name + belt.system] * belt.profile(np.array([rc]))[0] * 2 * math.pi * rc
                     * belt.cell_au / arcs)
    n = rng.poisson(expected)
    if n == 0:
        return outer.Bodies.empty()
    r = (r0 + rng.random(n) * belt.cell_au) * AU
    lon = (ia + rng.random(n)) / arcs * 2 * math.pi + np.sqrt(belt.gm / r ** 3) * t
    inc = np.radians(np.abs(rng.normal(0.0, belt.inc_deg, n)))
    z = r * np.sin(inc) * np.sin(rng.random(n) * 2 * math.pi)
    rho = np.sqrt(np.maximum(r * r - z * z, 0.0))
    u, v, w = belt.axes()
    pos = (rho * np.cos(lon))[:, None] * u + (rho * np.sin(lon))[:, None] * v + z[:, None] * w
    d = belt.sizes(rng, n)
    albedo = np.clip(rng.lognormal(math.log(belt.albedo), 0.6, n), 0.03, 0.6)
    names = [f"{belt.designation} {rc:.2f}-{ia:03d}-{k}" for k in range(n)]
    return outer.Bodies(pos, d, albedo, [belt.name] * n, names)


class BeltBodies:
    """The belts' bodies around a point, built cell by cell and cached (cells are deterministic)."""

    def __init__(self, max_cells: int = 3000) -> None:
        self._cells: dict[tuple, outer.Bodies] = {}
        self.max_cells = max_cells

    def near(self, belt: Belt, pos: Vec3, t: float, radius: float) -> outer.Bodies:
        """Every generated body of ``belt`` within ``radius`` (m) of ``pos`` (from the star, ecliptic) at ``t``."""
        p = np.asarray(pos, dtype=np.float64)
        u, v, w = belt.axes()
        x, y = float(p @ u), float(p @ v)
        r_au = math.hypot(x, y) / AU
        reach = radius / AU
        parts = []
        day = round(t / 86_400.0)
        ir0 = max(0, int(math.floor((r_au - reach - belt.r_min_au) / belt.cell_au)))
        ir1 = min(int((belt.r_max_au - belt.r_min_au) / belt.cell_au), int((r_au + reach - belt.r_min_au) / belt.cell_au))
        lon_now = math.atan2(y, x)
        for ir in range(ir0, ir1 + 1):
            rc = belt.r_min_au + (ir + 0.5) * belt.cell_au
            arcs = max(1, int(2 * math.pi * rc / belt.cell_au))
            lon0 = (lon_now - math.sqrt(belt.gm / (rc * AU) ** 3) * t) % (2 * math.pi)
            spread = (reach + 1.5 * belt.cell_au) / rc
            for ia in range(int(math.floor((lon0 - spread) / (2 * math.pi) * arcs)),
                            int(math.floor((lon0 + spread) / (2 * math.pi) * arcs)) + 1):
                k = ia % arcs
                key = (belt.system, belt.name, ir, k, day)
                cell = self._cells.get(key)
                if cell is None:
                    if len(self._cells) > self.max_cells:
                        self._cells.clear()
                    cell = self._cells[key] = _cell(belt, ir, k, t)
                parts.append(cell)
        found = outer.Bodies.concat(parts)
        if not len(found):
            return found
        idx = np.flatnonzero(np.linalg.norm(found.pos - p, axis=1) <= radius)
        return outer.Bodies(found.pos[idx], found.diameter[idx], found.albedo[idx],
                            [found.population[i] for i in idx], [found.designation[i] for i in idx])


BELT_REACH = 0.12  # share of a belt's edges its eccentric members range beyond


def belt_at(system_id: str, pos: Vec3) -> Belt | None:
    """The belt a point (from the system's star, ecliptic) is in, if any."""
    for belt in BY_SYSTEM.get(system_id, ()):
        u, v, w = belt.axes()
        p = np.asarray(pos, dtype=np.float64)
        r_au = math.hypot(float(p @ u), float(p @ v)) / AU
        height = abs(float(p @ w)) / AU
        # Members on eccentric orbits range past the edges of the semi-major axes (the main belt's out to 3.6 AU).
        lo, hi = belt.r_min_au * (1.0 - BELT_REACH), belt.r_max_au * (1.0 + BELT_REACH)
        if lo <= r_au <= hi and height <= r_au * math.sin(math.radians(4.0 * belt.inc_deg)):
            return belt
    return None


def census(bodies: BeltBodies, belt: Belt, pos: Vec3, t: float) -> outer.Census:
    radius = belt.census_au * AU
    found = bodies.near(belt, pos, t, radius)
    if not len(found):
        return outer.Census(belt.name, radius, 0, "", math.inf, 0.0)
    d = np.linalg.norm(found.pos - np.asarray(pos), axis=1)
    i = int(np.argmin(d))
    return outer.Census(belt.name, radius, len(found), found.designation[i], float(d[i]), float(found.diameter[i]))


def min_size(population: str) -> float:
    for belt in BELTS:
        if belt.name == population:
            return belt.min_diameter_km
    return 0.0


# Fields --------------------------------------------------------------------------------------------------------
FIELD_EXTENT = 6000.0  # m: the rocks lie within this of the centre (most within half of it)
FIELD_ROCKS = 260
ROCK_MIN = 4.0  # m radius
ROCK_MAX = 120.0
ROCK_SLOPE = 1.7  # N(>r) ∝ r^-slope
ROCK_GAP = 25.0  # m between rocks' surfaces at least
FIELD_ACTIVE = FIELD_EXTENT * 4.0  # closer than this to the centre, the rocks are simulated and drawn
FIELD_EXIT = FIELD_EXTENT * 2.5  # where the warp drive drops out, from the centre
YIELD_RADIUS_MAX = 30.0  # m: ore is reckoned on at most this radius (a hold or two per big rock)
RESTITUTION = 0.3
STRIKE_LIMIT = 3.0  # m/s the hull takes against a rock


@dataclass(frozen=True)
class FieldRocks:
    """A field's rocks: offsets from the centre (ecliptic, m), radii (m), seeds, spin and ids."""

    field_id: str
    offsets: np.ndarray
    radii: np.ndarray
    seeds: tuple[int, ...]
    tilt: np.ndarray
    spin: np.ndarray
    ids: tuple[str, ...]
    temperature: float  # K at the field's orbit, for the rocks' make-up (``sim.mining.composition_for``)

    def __len__(self) -> int:
        return len(self.radii)


def field_temperature(field_id: str) -> float:
    """Equilibrium temperature at the field's mean distance from its star (278.6 K at 1 AU from the Sun)."""
    b = BY_ID[field_id]
    if b.elements is not None:
        a, lum = b.elements.a_au, 1.0
    else:
        from starbound_remastered.core.units import SOLAR_LUMINOSITY
        from starbound_remastered.sim.sol import systems

        sys = systems.SYSTEMS[b.system]
        o = sys.orbits[field_id]
        a, lum = o.a_au, BY_ID[o.primary].luminosity / SOLAR_LUMINOSITY
    return 278.6 * lum ** 0.25 / math.sqrt(max(a, 1e-3))


@lru_cache(maxsize=32)
def field_rocks(field_id: str) -> FieldRocks:
    """The rocks of a field, the same on every visit: denser towards the centre and flattened along the
    field's orbit plane, sizes from a power law, kept ``ROCK_GAP`` apart."""
    rng = np.random.default_rng(zlib.crc32(field_id.encode()) ^ 0xF1E1D)
    offsets: list[np.ndarray] = []
    radii: list[float] = []
    sizes = ROCK_MIN * (1.0 - rng.random(FIELD_ROCKS)) ** (-1.0 / ROCK_SLOPE)
    sizes = np.sort(np.minimum(sizes, ROCK_MAX))[::-1]  # the big ones placed first
    for r in sizes:
        if len(radii) >= FIELD_ROCKS:
            break
        for _ in range(24):
            o = rng.normal(0.0, FIELD_EXTENT * 0.35, 3) * np.array([1.0, 1.0, 0.45])
            if np.linalg.norm(o) > FIELD_EXTENT:
                continue
            if radii:
                gaps = np.linalg.norm(np.asarray(offsets) - o, axis=1) - np.asarray(radii) - r
                if float(gaps.min()) < ROCK_GAP:
                    continue
            offsets.append(o)
            radii.append(float(r))
            break
    n = len(radii)
    seeds = tuple(int(s) for s in rng.integers(0, 2 ** 31, n))
    return FieldRocks(field_id, np.asarray(offsets).reshape(n, 3), np.asarray(radii), seeds,
                      rng.uniform(0.0, 6.28, n), rng.uniform(-0.25, 0.25, n),
                      tuple(f"{field_id}:r{i}" for i in range(n)), field_temperature(field_id))


def composition(rocks: FieldRocks, i: int):  # type: ignore[no-untyped-def]
    from starbound_remastered.sim import mining

    return mining.composition_for(rocks.seeds[i], min(float(rocks.radii[i]), YIELD_RADIUS_MAX), rocks.temperature)


def live(rocks: FieldRocks, destroyed: set[str]) -> np.ndarray:
    """Indices of the rocks not yet mined away."""
    if not destroyed:
        return np.arange(len(rocks))
    return np.asarray([i for i, rid in enumerate(rocks.ids) if rid not in destroyed], dtype=np.int64)


def ray_hit(origin: np.ndarray, direction: np.ndarray, centres: np.ndarray, radii: np.ndarray,
            reach: float) -> tuple[int, float] | None:
    """The first sphere a ray meets within ``reach``: (index into the arrays, distance), or ``None``."""
    if not len(radii):
        return None
    to = centres - origin
    proj = to @ direction
    closest = np.einsum("ij,ij->i", to, to) - proj * proj
    r2 = radii * radii
    hit = (closest <= r2) & (proj + radii >= 0.0)
    if not hit.any():
        return None
    inside = np.einsum("ij,ij->i", to, to) <= r2
    dist = np.where(inside, 0.0, proj - np.sqrt(np.maximum(r2 - closest, 0.0)))
    dist = np.where(hit & (dist >= 0.0), dist, np.inf)
    i = int(np.argmin(dist))
    return (i, float(dist[i])) if dist[i] <= reach else None


@dataclass
class Strike:
    rock: str
    speed: float  # m/s into the rock


def collide(pos: np.ndarray, vel: np.ndarray, frame_vel: np.ndarray, ship_radius: float, centres: np.ndarray,
            radii: np.ndarray, ids: list[str]) -> tuple[np.ndarray, np.ndarray, list[Strike]]:
    """Push the ship out of any rock it overlaps and bounce its velocity relative to the field (the rocks
    are far heavier than the ship)."""
    strikes: list[Strike] = []
    if not len(radii):
        return pos, vel, strikes
    d = np.linalg.norm(centres - pos, axis=1)
    for i in np.flatnonzero(d < radii + ship_radius):
        n = pos - centres[i]
        length = float(np.linalg.norm(n))
        n = n / length if length > 1e-9 else np.array([0.0, 0.0, 1.0])
        pos = centres[i] + n * (float(radii[i]) + ship_radius)
        rel = vel - frame_vel
        into = float(rel @ n)
        if into < 0.0:
            rel = rel - (1.0 + RESTITUTION) * into * n
            vel = frame_vel + rel
            strikes.append(Strike(ids[int(i)], -into))
    return pos, vel, strikes


@dataclass
class FieldState:
    """The field the ship is in (or near) this step: its centre and the live rocks, placed (session frame)."""

    field_id: str
    centre: Vec3
    vel: Vec3
    rocks: FieldRocks
    index: np.ndarray  # live rocks (indices into ``rocks``)
    centres: np.ndarray  # their positions (session frame, m)
    distance: float  # from the ship to the centre
    mining: dict = field(default_factory=dict)

    @property
    def radii(self) -> np.ndarray:
        return self.rocks.radii[self.index]


def place(field_id: str, centre: Vec3, vel: Vec3, ship_pos: Vec3, destroyed: set[str]) -> FieldState:
    rocks = field_rocks(field_id)
    index = live(rocks, destroyed)
    c = np.asarray(centre, dtype=np.float64)
    return FieldState(field_id, centre, vel, rocks, index, c + rocks.offsets[index],
                      float(np.linalg.norm(c - np.asarray(ship_pos))))


# The Vanecroft Mining Company's depots (the miner update) ------------------------------------------------------
DEPOT_RADIUS = 160.0  # m: the asteroid the depot is built on, with its gantries (the collision sphere)
DEPOT_DISTANCE = FIELD_EXTENT + 2500.0  # m from the field's centre: clear of its rocks
DEPOT_DOCK_REACH = 7000.0  # m from the depot's surface where docking is allowed: a warp to the field drops out
#: on the depot's side about 6.3 km from it (``FIELD_EXIT`` - ``DEPOT_DISTANCE``), so it docks on arrival (600 before 1.9.0)
DEPOT_DOCK_SPEED = 20.0  # m/s relative to the depot, at most, to dock (6 before 1.9.0)
DEPOT_UNDOCK = 220.0  # m above the depot's surface where an undocked ship is left


@dataclass(frozen=True)
class Depot:
    id: str
    name: str
    field_id: str
    offset: tuple[float, float, float]  # from the field's centre (session frame, m)
    seed: int


@lru_cache(maxsize=None)
def depot_for(field_id: str) -> Depot:
    """The depot beside a field: a little out of the field's plane, on a side drawn from the field's id."""
    from starbound_remastered.content.company import depot_name
    from starbound_remastered.sim.sol.bodies import BY_ID

    key = zlib.crc32(f"{field_id}:depot".encode())
    a = (key % 3600) / 3600 * 2 * math.pi
    d = np.array([math.cos(a), math.sin(a), 0.18])
    d = d / np.linalg.norm(d) * DEPOT_DISTANCE
    return Depot(f"{field_id}:depot", depot_name(BY_ID[field_id].name, key), field_id,
                 (float(d[0]), float(d[1]), float(d[2])), key)


@lru_cache(maxsize=None)
def rock_index(field_id: str) -> dict[str, int]:
    """A field's rocks by id."""
    return {rid: i for i, rid in enumerate(field_rocks(field_id).ids)}


def nearest_field(places, ship_pos: Vec3) -> tuple[str, float] | None:  # type: ignore[no-untyped-def]
    """The nearest asteroid field of the system and the distance to its centre. ``places``: body id ->
    (position, velocity), or a ``SystemSnapshot``."""
    best = None
    items = places.bodies.items() if hasattr(places, "bodies") else places.items()
    for k, value in items:
        if not BY_ID[k].field:
            continue
        p = value.pos if hasattr(value, "pos") else value[0]
        d = math.dist(p, ship_pos)
        if best is None or d < best[1]:
            best = (k, d)
    return best
