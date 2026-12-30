"""A galaxy star system in the six-axis flight engine (``sim.sol``): its star, planets and moons as ``Body``
records of a 6DOF system registered on the fly, moving on their galaxy orbits and turning as the galaxy draws
them, with each world's terrain registered for the ground (``sim.planet.surface``).

**Frame.** The 6DOF frame is centred on the star with the galaxy plane as its ecliptic: a planar point
``(x, y)`` at height ``h`` (the galaxy renderer's ``(x, h, y)``) is ``(x, -y, h)``; the Sol renderer maps an
ecliptic vector ``e`` to render space as ``(e.x, e.z, -e.y)``, so the system looks the same in both views.

**Rotation.** The galaxy draws a world's maps at ``u_spin · render`` with ``u_spin = Ry(spin) Rx(tilt)``: the
pole tilted by ``tilt`` from the plane's normal, the world turning about it by ``spin`` (``rotation_angle``).
A body-fixed vector ``b`` (z on the pole) is the map direction ``(b.x, b.z, -b.y)`` - the same change of axes
as ecliptic to render - so the body axes are ``C⁻¹ · u_spin · C``.

**Air.** A world's atmosphere for drag, heating and the sky comes from its profile: pressure and
temperature, the scale height ``R T / (M g)`` from the mean molar mass of its gases, Rayleigh scattering
scaled from Earth's by the number density, and haze by kind (dust on thin air, yellow smog on toxic, an
orange haze on corrosive, a thick veil on dense).

Rogue planets form a system of one body with no star.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from pygame.math import Vector2

from starbound_remastered.sim.planet import rings
from starbound_remastered.core.units import AU, G, SOLAR_LUMINOSITY, SOLAR_RADIUS
from starbound_remastered.sim.sol.bodies import BY_ID, Atmosphere, Body, Rotation

PREFIX = "gx:"
G0 = 9.80665
R_GAS = 8.314462618
EARTH_RAYLEIGH = (5.8e-6, 13.5e-6, 33.1e-6)
MOLAR_MASS = {"nitrogen": 28.0, "oxygen": 32.0, "argon": 40.0, "carbon dioxide": 44.0, "methane": 16.0,
              "sulfur dioxide": 64.1, "ammonia": 17.0, "chlorine": 70.9, "sulfuric acid": 98.1,
              "hydrogen sulfide": 34.1, "hydrogen": 2.0, "helium": 4.0}
SHORT = {"nitrogen": "N₂", "oxygen": "O₂", "argon": "Ar", "carbon dioxide": "CO₂", "methane": "CH₄",
         "sulfur dioxide": "SO₂", "ammonia": "NH₃", "chlorine": "Cl₂", "sulfuric acid": "H₂SO₄",
         "hydrogen sulfide": "H₂S", "hydrogen": "H₂", "helium": "He"}
SHARES = (0.72, 0.21, 0.07)
#: Haze by atmosphere kind: Mie coefficient at the surface per atmosphere of pressure (1/m), its colour,
#: asymmetry and scale height share of the gas's.
HAZE = {"thin": (6.0e-4, None, 0.7, 1.0), "breathable": (4.0e-6, (1.0, 1.0, 1.0), 0.8, 0.14),
        "toxic": (1.4e-5, (0.92, 0.95, 0.45), 0.72, 0.6), "corrosive": (1.0e-5, (1.0, 0.7, 0.36), 0.7, 0.5),
        "dense": (2.4e-5, (1.0, 0.9, 0.7), 0.65, 0.5)}
ROGUE_DAY = 30.0 * 3600.0  # s: a rogue planet's day
STAR_TEMPERATURE = {"O": 35000, "B": 15000, "A": 8500, "F": 6600, "G": 5700, "K": 4600, "M": 3300, "D": 9000}


def gx(galaxy_id: str) -> str:
    return PREFIX + galaxy_id


def is_galaxy(body_or_system_id: str) -> bool:
    return body_or_system_id.startswith(PREFIX)


# Frames ------------------------------------------------------------------------------------------------------
def to_ecliptic(v: Vector2, h: float = 0.0) -> tuple[float, float, float]:
    return (float(v.x), -float(v.y), float(h))


def to_plane(e) -> tuple[Vector2, float]:  # type: ignore[no-untyped-def]
    """An ecliptic vector as a planar vector and its height above the plane."""
    return Vector2(float(e[0]), -float(e[1])), float(e[2])


def _rx(a: float):  # type: ignore[no-untyped-def]
    c, s = math.cos(a), math.sin(a)
    return ((1.0, 0.0, 0.0), (0.0, c, -s), (0.0, s, c))


def _ry(a: float):  # type: ignore[no-untyped-def]
    c, s = math.cos(a), math.sin(a)
    return ((c, 0.0, s), (0.0, 1.0, 0.0), (-s, 0.0, c))


def _mul(a, b):  # type: ignore[no-untyped-def]
    return tuple(tuple(sum(a[i][k] * b[k][j] for k in range(3)) for j in range(3)) for i in range(3))


_C = ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, -1.0, 0.0))  # ecliptic -> render, body -> map
_CT = ((1.0, 0.0, 0.0), (0.0, 0.0, -1.0), (0.0, 1.0, 0.0))


def tilt_of(seed: int) -> float:
    """The pole's tilt from the plane's normal (radians), as the galaxy view draws it."""
    return 0.25 + (seed % 5) * 0.06


def spin_matrix(spin: float, tilt: float):  # type: ignore[no-untyped-def]
    """``u_spin``: render direction -> map direction."""
    return _mul(_ry(spin), _rx(tilt))


def axes_for(spin: float, tilt: float):  # type: ignore[no-untyped-def]
    """Body axes (rows, ecliptic): ``body = M · ecliptic`` (``C⁻¹ · Ry(spin) Rx(tilt) · C``, written out)."""
    c, s = math.cos(spin), math.sin(spin)
    ct, st = math.cos(tilt), math.sin(tilt)
    # Ry Rx = [[c, s st, s ct], [0, ct, -st], [-s, c st, c ct]]; C reorders the columns (x, -z, y) and
    # C⁻¹ the rows (x, -z, y).
    return ((c, -s * ct, s * st), (s, c * ct, -c * st), (0.0, st, ct))


# Air ---------------------------------------------------------------------------------------------------------
def sol_atmosphere(profile, radius: float, colors=None) -> Atmosphere | None:  # type: ignore[no-untyped-def]
    a = profile.atmosphere
    if a.kind == "none" or a.pressure <= 0.0:
        return None
    gases = list(a.composition) or ["nitrogen"]
    shares = SHARES[:len(gases)]
    total = sum(shares)
    molar = sum(MOLAR_MASS.get(g, 30.0) * s for g, s in zip(gases, shares)) / total / 1000.0  # kg/mol
    temp = max(30.0, float(profile.temperature))
    g = max(0.05, float(profile.gravity)) * G0
    scale_height = R_GAS * temp / (molar * g)
    pressure_pa = float(a.pressure) * 101_325.0
    density = pressure_pa * molar / (R_GAS * temp)
    number = (pressure_pa / temp) / (101_325.0 / 288.15)  # relative to Earth's sea level
    rayleigh = tuple(c * number for c in EARTH_RAYLEIGH)
    mie_k, colour, mie_g, h_share = HAZE.get(a.kind, HAZE["breathable"])
    if colour is None:  # dust lofted from the ground: its colour, reddened
        base = colors[0] if colors else (0.5, 0.35, 0.25)
        m = max(base) or 1.0
        colour = (base[0] / m, max(0.3, base[1] / m * 0.85), max(0.2, base[2] / m * 0.7))
    mie = mie_k * min(float(a.pressure), 4.0) if a.kind == "thin" else mie_k * float(a.pressure) ** 0.5
    comp = tuple((SHORT.get(gname, gname), round(100.0 * s / total, 1)) for gname, s in zip(gases, shares))
    top = 11.0 if a.kind in ("breathable", "thin") else 9.0
    return Atmosphere(comp, pressure_pa / 100_000.0, scale_height, density, rayleigh=rayleigh, mie=mie,
                      mie_height=scale_height * h_share, mie_g=mie_g, mie_color=colour, top_heights=top)


# The registry ------------------------------------------------------------------------------------------------
@dataclass
class GalaxyBody:
    """What the 6DOF body of a galaxy world moves and turns by."""

    body: object  # sim.universe.starsystem.Body, or a rogue planet's point of interest
    tilt: float
    seed: int
    fixed: tuple[float, float, float] | None = None  # a rogue planet: where it is (ecliptic, about the frame)
    lights: bool = False  # outposts on the ground: night lights (``SystemContents.outpost_worlds``)


@dataclass
class GalaxySystem:
    id: str
    name: str
    bodies: tuple[str, ...]
    movers: dict[str, GalaxyBody] = field(default_factory=dict)
    #: The planar position of the frame's origin (the star, or the rogue planet) when registered.
    origin: Vector2 = field(default_factory=Vector2)
    star: str = ""


REGISTRY: dict[str, GalaxySystem] = {}
_OF_BODY: dict[str, GalaxySystem] = {}


def movers(body_id: str) -> GalaxyBody | None:
    sys = _OF_BODY.get(body_id)
    return None if sys is None else sys.movers.get(body_id)


def axes(b: Body, t: float):  # type: ignore[no-untyped-def]
    """A galaxy world's body axes at ``t`` (``ephemeris.orientation`` for ``Rotation.model == "galaxy"``)."""
    from starbound_remastered.sim.universe.starsystem import rotation_angle

    m = movers(b.id)
    if m is None:
        return ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
    spin = rotation_angle(m.body, t) if hasattr(m.body, "orbit") else (2 * math.pi * t / ROGUE_DAY) % (2 * math.pi)  # type: ignore[arg-type]
    return axes_for(spin, m.tilt)


def positions(system_id: str, t: float) -> dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]]:
    """Every body's (position, velocity) about the frame's origin (ecliptic)."""
    sys = REGISTRY[system_id]
    out = {}
    zero = Vector2()
    for bid, m in sys.movers.items():
        if m.fixed is not None:
            out[bid] = (m.fixed, (0.0, 0.0, 0.0))
            continue
        gb = m.body
        if gb is None:  # the star
            out[bid] = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
            continue
        out[bid] = (to_ecliptic(gb.position(zero, t)), to_ecliptic(gb.velocity(t)))  # type: ignore[attr-defined]
    return out


def _world_body(bid: str, gbody, profile, radius: float, gm: float, kind: str, parent: str, system_id: str,  # type: ignore[no-untyped-def]
                period: float) -> Body:
    from starbound_remastered.sim.planet.params import planet_params

    colors = planet_params(profile, gbody.seed)["colors"]
    air = sol_atmosphere(profile, radius, colors)
    albedo = 0.3 if profile.planet_type not in ("frozen", "oceanic") else 0.45
    v10 = -26.74 - 2.5 * math.log10(albedo * (radius / AU) ** 2)
    w_rate = -360.0 / (period / 86_400.0) if period else 0.0
    from starbound_remastered.sim.scale import mass_label

    facts = (("Type", profile.type_label), ("Mass", mass_label(gm / G)), ("Surface gravity", f"{profile.gravity:.2f} g"),
             ("Mean temperature", f"{profile.temperature_c} °C"), ("Atmosphere", profile.atmosphere.label))
    mat = "galaxy" if profile.planet_type != "gaseous" else "galaxy-gas"
    ringed = rings.design(gbody.seed, radius) if getattr(profile, "has_rings", False) else None
    return Body(bid, gbody.name, kind, gm, gm / G, radius, radius, gm / (radius * radius), period / 3600.0,
                math.degrees(tilt_of(gbody.seed)), Rotation(0.0, 90.0, 0.0, w_rate, model="galaxy"), albedo, v10,
                profile.type_label, air, None, parent=parent, temperature=profile.temperature, material=mat,
                facts=facts, system=system_id, rings=ringed)


def register_system(galaxy_system, contents) -> str:  # type: ignore[no-untyped-def]
    """Register a galaxy star system (``sim.universe.objects.StarSystem`` and its contents) as a 6DOF system;
    returns its id. Registering again refreshes it."""
    from starbound_remastered.sim import scale
    from starbound_remastered.sim.planet.surface import PlanetSurface
    from starbound_remastered.sim.sol import system as sol_system, systems, terrain
    from starbound_remastered.sim.universe.planets import STAR_LUMINOSITY
    from starbound_remastered.sim.universe.starsystem import rotation_period

    sid = gx(galaxy_system.id)
    star = galaxy_system.star
    star_id = gx(galaxy_system.id + ":star")
    gm_star = scale.star_gm(star.star_class)
    lum = STAR_LUMINOSITY.get(star.star_class, 1.0) * SOLAR_LUMINOSITY
    temp = float(getattr(star, "temperature", 0) or STAR_TEMPERATURE.get(star.star_class, 5700))
    star_body = Body(star_id, galaxy_system.name, "star" if star.star_class != "D" else "white dwarf", gm_star,
                     gm_star / G, float(star.radius), float(star.radius), gm_star / float(star.radius) ** 2, 600.0, 0.0,
                     Rotation(0.0, 90.0, 0.0, 14.0), 0.0, -26.74, "Plasma", None, None, parent="",
                     temperature=temp, material="star", luminosity=lum, star_class=star.star_class,
                     abs_mag=4.83 - 2.5 * math.log10(max(lum / SOLAR_LUMINOSITY, 1e-6)), system=sid)
    gsys = GalaxySystem(sid, galaxy_system.name, (), origin=Vector2(galaxy_system.pos), star=star_id)
    gsys.movers[star_id] = GalaxyBody(None, 0.0, 0)
    ids = [star_id]
    bodies = [star_body]
    settled = contents.outpost_worlds()
    for planet in contents.planets:
        if planet.profile is None:
            continue
        pid = gx(planet.id)
        kind = "gas giant" if planet.profile.planet_type == "gaseous" else "terrestrial"
        pb = _world_body(pid, planet, planet.profile, planet.radius, planet.gm, kind, star_id, sid,
                         rotation_period(planet))
        bodies.append(pb)
        ids.append(pid)
        gsys.movers[pid] = GalaxyBody(planet, tilt_of(planet.seed), planet.seed, lights=planet.id in settled)
        for moon in planet.moons:
            if moon.profile is None:
                continue
            mid = gx(moon.id)
            mgm = scale.body_gm(moon.profile.gravity, moon.radius)
            mb = _world_body(mid, moon, moon.profile, moon.radius, mgm, "moon", pid, sid, rotation_period(moon))
            bodies.append(mb)
            ids.append(mid)
            gsys.movers[mid] = GalaxyBody(moon, tilt_of(moon.seed), moon.seed)
    gsys.bodies = tuple(ids)
    _install(gsys, bodies, gm_star)
    for b in bodies:
        if b.solid and b.id != star_id:
            m = gsys.movers[b.id]
            prof = m.body.profile  # type: ignore[attr-defined]
            terrain.register(b.id, PlanetSurface.for_world(b.id, b.name, prof, m.seed, b.radius))
    # Spheres of influence: Laplace's a (m / M)^(2/5) about the parent.
    for b in bodies:
        m = gsys.movers[b.id]
        if m.body is None:
            continue
        parent = BY_ID.get(b.parent)
        if parent is not None and parent.gm > 0:
            a = abs(m.body.orbit.radius)  # type: ignore[attr-defined]
            sol_system.SOI[b.id] = a * (b.gm / parent.gm) ** 0.4
    systems.SYSTEM_OF.update({b: sid for b in ids})
    return sid


def register_rogue(poi, profile) -> str:  # type: ignore[no-untyped-def]
    """A rogue planet (a point of interest with no star): a system of one body."""
    from starbound_remastered.sim import scale
    from starbound_remastered.sim.planet.surface import PlanetSurface
    from starbound_remastered.sim.sol import system as sol_system, systems, terrain

    sid = gx("poi:" + poi.id)
    bid = gx(poi.id)
    gm = scale.body_gm(profile.gravity, poi.radius)

    _profile = profile

    class _Still:  # a rogue planet turns slowly (no orbit to lock it)
        seed = poi.seed
        name = poi.name
        profile = _profile

    b = _world_body(bid, _Still, profile, poi.radius, gm, "terrestrial", "", sid, ROGUE_DAY)
    gsys = GalaxySystem(sid, poi.name, (bid,), origin=Vector2(poi.pos), star="")
    gsys.movers[bid] = GalaxyBody(_Still, tilt_of(poi.seed), poi.seed, fixed=(0.0, 0.0, 0.0))
    _install(gsys, [b], 0.0)
    sol_system.SOI[bid] = 1.0e12
    terrain.register(bid, PlanetSurface.for_world(bid, poi.name, profile, poi.seed, poi.radius))
    systems.SYSTEM_OF[bid] = sid
    return sid


def _install(gsys: GalaxySystem, bodies: list[Body], gm_star: float) -> None:
    from starbound_remastered.sim.sol import systems

    from starbound_remastered.sim.sol import system as sol_system

    for b in bodies:
        BY_ID[b.id] = b
        _OF_BODY[b.id] = gsys
        sol_system.GM[b.id] = b.gm
    REGISTRY[gsys.id] = gsys
    systems.SYSTEMS[gsys.id] = systems.StarSystem(gsys.id, gsys.name, 0.0, 0.0, 0.0, gsys.bodies, kind="galaxy",
                                                  arrival_au=1.0)


def solar_radius() -> float:
    return SOLAR_RADIUS


__all__ = ["register_system", "register_rogue", "positions", "axes", "axes_for", "spin_matrix", "tilt_of",
           "to_ecliptic", "to_plane", "gx", "is_galaxy", "sol_atmosphere", "REGISTRY", "PREFIX"]
