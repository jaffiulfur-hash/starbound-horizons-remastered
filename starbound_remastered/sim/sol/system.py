"""The Solar System at an instant, and what it does to a ship: gravity, air, light and shadow.

:class:`SystemSnapshot` holds every body's state and orientation at one time. The session builds one at
the start and one at the end of each frame and :func:`interpolate` gives any moment in between (cubic
Hermite on positions and velocities: the error over a 1/60 s frame is far below a millimetre, over a time
warped frame of 1,000 s a few metres for the Moon), so the many integration substeps of a time-warped
frame cost no ephemeris evaluations.

**Gravity** is the sum of point masses (Sun, planets, Pluto, Moon). Oblateness (J2) and relativity are
left out: at the Earth J2 turns a low orbit's plane by about 5° a day, which is real, but it is the next
refinement, not part of this model (``docs/lunar-frontier.md``).

**Reference body.** The body whose sphere of influence (Laplace: ``a (m / M)^(2/5)``) holds the ship, the
smallest one that does: the Moon within ~66,000 km of it, the Earth within ~925,000 km, else the Sun. The
flight computer and the HUD give speeds, altitudes and orbits relative to it.

**Light.** Sunlight at a point is ``(AU / r)²`` solar constants, times the share of the Sun's disc left
uncovered by any body in between (a disc-overlap penumbra, so eclipses have soft edges).
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

from starbound_remastered.core.units import AU, SOLAR_LUMINOSITY
from starbound_remastered.sim.sol import ephemeris, systems
from starbound_remastered.sim.sol.bodies import BODIES, BY_ID, Body
from starbound_remastered.sim.sol.ephemeris import Mat3, Vec3

#: Sphere-of-influence radii (m): Laplace's ``a (m / M)^(2/5)`` with the parent's mass; the Moon's about
#: the Earth.
SOI: dict[str, float] = {}


def _soi() -> None:
    sun = BY_ID["sun"]
    for b in BODIES:
        if b.elements is not None:
            SOI[b.id] = b.elements.a_au * AU * (b.gm / sun.gm) ** 0.4
    SOI["moon"] = 384_400_000.0 * (BY_ID["moon"].gm / BY_ID["earth"].gm) ** 0.4
    # Other systems' planets about their stars (binary stars have none: the stronger pull decides).
    for sys in systems.SYSTEMS.values():
        for body_id, o in sys.orbits.items():
            if not o.binary:
                SOI[body_id] = o.a_au * AU * (BY_ID[body_id].gm / BY_ID[o.primary].gm) ** 0.4


_soi()


@dataclass(frozen=True)
class BodyNow:
    body: Body
    pos: Vec3
    vel: Vec3
    axes: Mat3  # body-fixed axes in the ecliptic frame (rows)


@dataclass(frozen=True)
class SystemSnapshot:
    t: float
    bodies: dict[str, BodyNow]

    @staticmethod
    def at(t: float, system_id: str = "sol", origin: Vec3 = (0.0, 0.0, 0.0)) -> "SystemSnapshot":
        """Every body of ``system_id`` at ``t``, placed relative to ``origin`` (the session frame's offset
        from the system's barycentre: far out, the frame follows the ship so that its coordinates stay small)."""
        st = systems.states(system_id, t)
        ox, oy, oz = origin
        return SystemSnapshot(t, {k: BodyNow(s.body, (s.pos[0] - ox, s.pos[1] - oy, s.pos[2] - oz), s.vel,
                                             ephemeris.orientation(s.body, t))
                                  for k, s in st.items()})

    def shifted(self, shift: Vec3) -> "SystemSnapshot":
        """The same instant with every position moved by ``-shift`` (the frame's origin moved by ``shift``)."""
        sx, sy, sz = shift
        return SystemSnapshot(self.t, {k: BodyNow(b.body, (b.pos[0] - sx, b.pos[1] - sy, b.pos[2] - sz), b.vel,
                                                  b.axes) for k, b in self.bodies.items()})

    def __getitem__(self, body_id: str) -> BodyNow:
        return self.bodies[body_id]


def _hermite(p0: float, v0: float, p1: float, v1: float, s: float, h: float) -> tuple[float, float]:
    s2, s3 = s * s, s * s * s
    h00, h10, h01, h11 = 2 * s3 - 3 * s2 + 1, s3 - 2 * s2 + s, -2 * s3 + 3 * s2, s3 - s2
    p = h00 * p0 + h10 * h * v0 + h01 * p1 + h11 * h * v1
    d00, d10, d01, d11 = 6 * s2 - 6 * s, 3 * s2 - 4 * s + 1, -6 * s2 + 6 * s, 3 * s2 - 2 * s
    v = (d00 * p0 + d01 * p1) / h + d10 * v0 + d11 * v1
    return p, v


def interpolate(a: SystemSnapshot, b: SystemSnapshot, t: float, with_axes: bool = False) -> dict[str, tuple[Vec3, Vec3]]:
    """Positions and velocities of every body at ``t`` between two snapshots."""
    h = b.t - a.t
    if h <= 0.0:
        return {k: (v.pos, v.vel) for k, v in a.bodies.items()}
    s = (t - a.t) / h
    out = {}
    for k, na in a.bodies.items():
        nb = b.bodies[k]
        px, vx = _hermite(na.pos[0], na.vel[0], nb.pos[0], nb.vel[0], s, h)
        py, vy = _hermite(na.pos[1], na.vel[1], nb.pos[1], nb.vel[1], s, h)
        pz, vz = _hermite(na.pos[2], na.vel[2], nb.pos[2], nb.vel[2], s, h)
        out[k] = ((px, py, pz), (vx, vy, vz))
    return out


GM = {b.id: b.gm for b in BY_ID.values()}
#: Black holes pull with the Paczyński-Wiita potential, GM / (r - r_s)², which puts the innermost stable
#: circular orbit at 3 r_s and the point of no return at r_s as general relativity does (Paczyński & Wiita
#: 1980); everything else is a Newtonian point mass.
HORIZON = {b.id: b.radius for b in BY_ID.values() if b.kind == "black hole"}


def gravity(pos: Vec3, places: dict[str, tuple[Vec3, Vec3]]) -> Vec3:
    """Gravitational acceleration (m/s²) at ``pos`` from every body."""
    ax = ay = az = 0.0
    for k, (p, _) in places.items():
        dx, dy, dz = p[0] - pos[0], p[1] - pos[1], p[2] - pos[2]
        r2 = dx * dx + dy * dy + dz * dz
        if r2 <= 1.0:
            continue
        r = math.sqrt(r2)
        rs = HORIZON.get(k)
        if rs is None:
            f = GM[k] / (r2 * r)
        else:
            f = GM[k] / (r * max(r - rs, rs * 0.01) ** 2)
        ax += f * dx
        ay += f * dy
        az += f * dz
    return (ax, ay, az)


def dominant_star(pos: Vec3, places: dict[str, tuple[Vec3, Vec3]]) -> str:
    """The star or remnant pulling hardest at ``pos`` (the reference outside every planet's sphere)."""
    best, best_g = "", -1.0
    for k, (p, _) in places.items():
        b = BY_ID[k]
        if not b.stellar:
            continue
        g = b.gm / max(math.dist(pos, p) ** 2, 1.0)
        if g > best_g:
            best, best_g = k, g
    return best or next(iter(places))


def reference_body(pos: Vec3, places: dict[str, tuple[Vec3, Vec3]]) -> str:
    """The smallest body whose sphere of influence holds ``pos`` (else the star pulling hardest)."""
    best, best_r = "", math.inf
    for k, (p, _) in places.items():
        radius = SOI.get(k)
        if radius is None:
            continue
        d = math.dist(pos, p)
        if d < radius and radius < best_r:
            best, best_r = k, radius
    return best or dominant_star(pos, places)


def nearest_surface(pos: Vec3, places: dict[str, tuple[Vec3, Vec3]]) -> tuple[str, float]:
    """The body whose surface (equatorial radius) is nearest, and the distance to it (m, negative inside)."""
    best, best_d = next(iter(places)), math.inf
    for k, (p, _) in places.items():
        if BY_ID[k].field:
            continue  # an asteroid field's centre is a place, not a surface
        d = math.dist(pos, p) - BY_ID[k].radius
        if d < best_d:
            best, best_d = k, d
    return best, best_d


def surface_radius(b: Body, axes: Mat3, rel: Vec3) -> float:
    """The ellipsoid's radius (m) under a point ``rel`` from the body's centre (geocentric latitude)."""
    if b.polar_radius == b.radius:
        return b.radius
    r = math.sqrt(rel[0] ** 2 + rel[1] ** 2 + rel[2] ** 2)
    if r == 0:
        return b.polar_radius
    pole = axes[2]
    sin_lat = (rel[0] * pole[0] + rel[1] * pole[1] + rel[2] * pole[2]) / r
    cos2 = max(0.0, 1.0 - sin_lat * sin_lat)
    a, c = b.radius, b.polar_radius
    return a * c / math.sqrt((c * c) * cos2 + (a * a) * sin_lat * sin_lat)


def altitude(b: Body, axes: Mat3, rel: Vec3) -> float:
    return math.sqrt(rel[0] ** 2 + rel[1] ** 2 + rel[2] ** 2) - surface_radius(b, axes, rel)


def light_sources(places: dict[str, tuple[Vec3, Vec3]]) -> list[str]:
    """The bodies in ``places`` that shine, brightest first."""
    return sorted((k for k in places if BY_ID[k].luminous), key=lambda k: -BY_ID[k].luminosity)


def star_light(pos: Vec3, places: dict[str, tuple[Vec3, Vec3]], star: str) -> float:
    """One star's light at ``pos``, unobstructed, in solar constants (the Sun's at 1 AU)."""
    p = places[star][0]
    r2 = (pos[0] - p[0]) ** 2 + (pos[1] - p[1]) ** 2 + (pos[2] - p[2]) ** 2
    return BY_ID[star].luminosity / SOLAR_LUMINOSITY * AU * AU / max(r2, 1.0)


def brightest_star(pos: Vec3, places: dict[str, tuple[Vec3, Vec3]]) -> str:
    """The star giving the most light at ``pos`` (``""`` where none shines, by a black hole alone)."""
    stars = light_sources(places)
    return max(stars, key=lambda k: star_light(pos, places, k)) if stars else ""


def insolation(pos: Vec3, places: dict[str, tuple[Vec3, Vec3]], occluders: Iterable[str] | None = None) -> float:
    """Starlight at ``pos`` in solar constants, every star's, with eclipses."""
    total = 0.0
    for star in light_sources(places):
        total += star_light(pos, places, star) * sunlit_fraction(pos, places, occluders, star)
    return total


def _disc_overlap(r1: float, r2: float, d: float) -> float:
    """Area shared by discs of angular radii r1 (the Sun) and r2 at separation d, over the first's area."""
    if d >= r1 + r2:
        return 0.0
    if d <= abs(r1 - r2):
        return 1.0 if r2 >= r1 else (r2 * r2) / (r1 * r1)
    a1 = r1 * r1 * math.acos(max(-1.0, min(1.0, (d * d + r1 * r1 - r2 * r2) / (2 * d * r1))))
    a2 = r2 * r2 * math.acos(max(-1.0, min(1.0, (d * d + r2 * r2 - r1 * r1) / (2 * d * r2))))
    k = 0.5 * math.sqrt(max(0.0, (-d + r1 + r2) * (d + r1 - r2) * (d - r1 + r2) * (d + r1 + r2)))
    return (a1 + a2 - k) / (math.pi * r1 * r1)


_FAMILY: dict[str, tuple[str, ...]] = {}
_FAMILY_SIZE = 0  # len(BY_ID) the cache was built for (galaxy systems register bodies as they are entered)


def family(body_id: str) -> tuple[str, ...]:
    """The bodies near enough to eclipse ``body_id``: the planet it orbits, its moons, and its sister moons
    (never stars or asteroid fields)."""
    global _FAMILY_SIZE
    if _FAMILY_SIZE != len(BY_ID):
        _FAMILY.clear()
        _FAMILY_SIZE = len(BY_ID)
    found = _FAMILY.get(body_id)
    if found is None:
        b = BY_ID[body_id]
        parent = BY_ID.get(b.parent)
        around_planet = parent is not None and not parent.stellar
        found = tuple(k for k, o in BY_ID.items()
                      if k != body_id and not o.stellar and not o.field and o.system == b.system
                      and (o.parent == body_id or (around_planet and (k == b.parent or o.parent == b.parent))))
        _FAMILY[body_id] = found
    return found


def shadow_casters(body_id: str, places: dict[str, tuple[Vec3, Vec3]], star_pos: Vec3, star_radius: float,
                   limit: int = 4) -> list[str]:
    """Which of a body's ``family`` have a shadow (umbra or penumbra) touching it now, lit from ``star_pos``;
    the most central first, at most ``limit``. This is what an eclipse is: a moon's shadow on its planet, a
    planet's on its moon, one moon's on another."""
    if body_id not in places:
        return []
    pos = places[body_id][0]
    sx, sy, sz = star_pos[0] - pos[0], star_pos[1] - pos[1], star_pos[2] - pos[2]
    sun_dist = math.sqrt(sx * sx + sy * sy + sz * sz)
    if sun_dist <= 0.0:
        return []
    sx, sy, sz = sx / sun_dist, sy / sun_dist, sz / sun_dist
    radius = BY_ID[body_id].radius
    spread = star_radius / sun_dist  # the penumbra widens by this much per metre behind the caster
    found = []
    for k in family(body_id):
        if k not in places:
            continue
        p = places[k][0]
        dx, dy, dz = p[0] - pos[0], p[1] - pos[1], p[2] - pos[2]
        along = dx * sx + dy * sy + dz * sz
        if along <= 0.0 or along >= sun_dist:
            continue  # behind the body as the star sees it, or beyond the star
        miss = math.sqrt(max(0.0, dx * dx + dy * dy + dz * dz - along * along))
        if miss < radius + BY_ID[k].radius + along * spread:
            found.append((miss, k))
    found.sort()
    return [k for _, k in found[:limit]]


def sunlit_fraction(pos: Vec3, places: dict[str, tuple[Vec3, Vec3]], occluders: Iterable[str] | None = None,
                    star: str = "sun") -> float:
    """The share of a star's disc visible from ``pos`` (1: full light, 0: total eclipse)."""
    sp = places[star][0] if star in places else (0.0, 0.0, 0.0)
    star_radius = BY_ID[star].radius
    rel = (sp[0] - pos[0], sp[1] - pos[1], sp[2] - pos[2])
    r_sun = math.sqrt(rel[0] ** 2 + rel[1] ** 2 + rel[2] ** 2)
    if r_sun <= star_radius:
        return 1.0
    sun_dir = (rel[0] / r_sun, rel[1] / r_sun, rel[2] / r_sun)
    ang_sun = math.asin(min(1.0, star_radius / r_sun))
    covered = 0.0
    for k in occluders if occluders is not None else places:
        if k == star or k not in places:
            continue
        p = places[k][0]
        dx, dy, dz = p[0] - pos[0], p[1] - pos[1], p[2] - pos[2]
        d = math.sqrt(dx * dx + dy * dy + dz * dz)
        b = BY_ID[k]
        if d >= r_sun or d <= 0.0:
            continue
        along = (dx * sun_dir[0] + dy * sun_dir[1] + dz * sun_dir[2]) / d
        # (Below a body's mean radius, down in a crater, it fills half the sky: the horizon.)
        ang = math.asin(min(1.0, b.radius / d))
        if along <= 0.0 and ang < math.pi / 2:
            continue
        sep = math.acos(max(-1.0, min(1.0, along)))
        covered = max(covered, _disc_overlap(ang_sun, ang, sep))
    return max(0.0, 1.0 - covered)
