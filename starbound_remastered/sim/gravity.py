"""Gravity on the ship: inverse-square pulls from stars, planets and moons (Newtonian, summed).

Bodies keep to their orbits on rails; only the ship (and what it carries) responds to gravity.

* **Stars:** inverse-square from the centre with the class's real mass (``scale.STAR_MASS_MSUN``): at
  1 AU from the Sun that is 5.9 mm/s², at its surface 274 m/s² (28 g, beyond the main drive: closer than
  ``escape_radius`` a ship can't climb out).
* **Planets and moons:** each profile's surface gravity (in g) at its real surface (``Planet.gm``).

Everything is at real scale (Lunar Frontier), so these are the real strengths.
"""

from __future__ import annotations

from typing import Any

from pygame.math import Vector2

from starbound_remastered.sim import scale
from starbound_remastered.sim.ship import G0
from starbound_remastered.sim.universe.starsystem import contents_of

PLANET_REACH = 400.0  # planet radii: beyond this a world's pull is ignored (under 1/160000 of its surface g)


FRAME_MIN = 5000.0  # m: a body's frame of reference reaches at least this far past its surface (proximity operations)
FRAME_RADII = 6.0  # ... or this many of its radii


FRAME_KEEP = 1.3  # the current frame is kept until the ship is this many reaches away (no flicker)
#: A station's frame reaches this far (m). It was the 5 km of proximity operations, which a 6 g ship leaves
#: in seconds: the frame then jumped to the planet, and the speed read 7 km/s, thrust seemed to do nothing,
#: the dust vanished and the camera swung - as if the ship had locked up.
STATION_REACH = 1.0e6
#: Within reach of several frames the ship works in the one it moves with (the lowest relative speed),
#: and changes only when another is clearly slower: under this share of the current relative speed and at
#: least FRAME_SWITCH_MIN m/s slower.
FRAME_SWITCH = 0.7
FRAME_SWITCH_MIN = 30.0


def local_frame(world: Any, pos: Vector2, current: str = "",
                vel: Vector2 | None = None) -> tuple[str, str, Vector2, Vector2]:
    """The frame of reference the flight computer works in at ``pos``: (body id, name, velocity,
    acceleration) of the station, planet, moon or asteroid field the ship is working around, or open space
    (``"", "", 0, 0``). The ``current`` frame's reach stretches by ``FRAME_KEEP`` (no flicker at the edge).

    With the ship's velocity ``vel``: of the frames in reach, the one the ship moves with (the lowest
    relative speed), changing from ``current`` only for one clearly slower (``FRAME_SWITCH``). Without it:
    a station in reach, else the body whose reach the ship is deepest inside."""
    system = world.current_system()
    if system is None:
        return "", "", Vector2(), Vector2()
    from starbound_remastered.sim.universe.starsystem import Station

    t = world.elapsed
    candidates: list[tuple[Any, float]] = []  # (body, depth into its reach)
    held = None
    contents = contents_of(system)
    # Asteroid fields count too: only one field in a belt has a depot, and round the others the flight computer
    # took the field's whole orbital speed for the ship's own ("stop" burned against 17 km/s).
    for body in (*contents.solid_bodies(), *contents.fields()):
        station = isinstance(body, Station)
        reach = STATION_REACH if station else max(FRAME_MIN, body.radius * FRAME_RADII)
        gap = body.position(system.pos, t).distance_to(pos) - body.radius
        if gap > reach * (FRAME_KEEP if body.id == current else 1.0):
            continue
        candidates.append((body, gap / reach - (1.0 if station else 0.0)))
        if body.id == current:
            held = body
    if not candidates:
        return "", "", Vector2(), Vector2()
    if vel is None:
        best = held if held is not None else min(candidates, key=lambda c: c[1])[0]
    else:
        def rel(body: Any) -> float:
            return (vel - body.velocity(t)).length()

        best = min(candidates, key=lambda c: rel(c[0]))[0]
        if held is not None and best is not held:
            now, other = rel(held), rel(best)
            if not (other < now * FRAME_SWITCH and now - other > FRAME_SWITCH_MIN):
                best = held
    h = 0.05
    accel = (best.velocity(t + h) - best.velocity(t - h)) / (2 * h)
    return best.id, best.name or best.id, best.velocity(t), accel


def star_gm(star: Any) -> float:
    return scale.star_gm(star.star_class)


def surface_gravity(star: Any) -> float:
    """m/s² at the star's surface."""
    return star_gm(star) / max(star.radius, 1.0) ** 2


def escape_radius(star: Any, thrust: float) -> float:
    """Distance from the star's centre inside which its pull exceeds ``thrust`` (m/s²)."""
    return (star_gm(star) / max(thrust, 1e-6)) ** 0.5


def acceleration(world: Any, pos: Vector2) -> Vector2:
    """The summed pull at ``pos``, m/s²."""
    total = Vector2()
    t = world.elapsed
    for system in world.nearby_systems():
        offset = system.pos - pos
        d2 = offset.length_squared()
        star = system.star
        contents = contents_of(system)
        r = max(d2 ** 0.5, star.radius)
        if d2 > 0:
            total += offset / (d2 ** 0.5) * (star_gm(star) / (r * r))
        if d2 > (contents.extent * 1.5) ** 2:
            continue
        for body in (*contents.planets, *contents.moons()):
            profile = getattr(body, "profile", None)
            if profile is None:
                continue
            c = body.position(system.pos, t)
            off = c - pos
            dist2 = off.length_squared()
            reach = body.radius * PLANET_REACH
            if dist2 > reach * reach or dist2 <= 0:
                continue
            dist = max(dist2 ** 0.5, body.radius)
            gm = profile.gravity * G0 * body.radius ** 2
            total += off / (dist2 ** 0.5) * (gm / (dist * dist))
    return total
