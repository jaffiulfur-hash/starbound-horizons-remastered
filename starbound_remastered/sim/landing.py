"""Landing and takeoff rules (SH-007).

Landing needs a world with a solid surface (planet, moon or rogue planet), the
ship close to that surface, and a low speed *relative to the world* (planets
move along their orbits). Everything else is refused, each with a reason the
HUD can show: gas giants, stars and asteroids. Stations are docked with
instead (SH-011, ``SpaceWorld.check_docking``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from pygame.math import Vector2

from starbound_remastered.sim.surface.generator import REGIONS
from starbound_remastered.sim.universe.starsystem import contents_of

LANDING_ALTITUDE = 2000.0  # max distance from the surface, m (the descent itself is flown in the surface scene)
LANDING_SPEED = 60.0  # max speed relative to the world, m/s
TAKEOFF_ALTITUDE = 1200.0  # where the ship reappears above the surface, m


@dataclass(frozen=True)
class LandingCheck:
    allowed: bool
    reason: str  # short, upper-case HUD text
    target_id: str = ""
    target_name: str = ""
    region: int = 0


def approach_region(world_pos: Vector2, ship_pos: Vector2) -> int:
    """Which of the world's landing regions lies under the ship (by approach angle)."""
    offset = ship_pos - world_pos
    angle = math.atan2(offset.y, offset.x)
    return round(angle / (2 * math.pi) * REGIONS) % REGIONS


def check_landing(world) -> LandingCheck:  # type: ignore[no-untyped-def]
    """Decide whether the ship may land right now, and on what."""
    ship = world.ship
    reading = world.nearest_world(LANDING_ALTITUDE)
    if reading is not None:
        if not reading.profile.landable:
            return LandingCheck(False, "NO SOLID SURFACE - CANNOT LAND", reading.id, reading.name)
        relative = (ship.vel - reading.velocity).length()
        if relative > LANDING_SPEED:
            return LandingCheck(False, f"TOO FAST TO LAND ({relative:.0f} > {LANDING_SPEED:.0f})",
                                reading.id, reading.name)
        return LandingCheck(True, f"E: LAND ON {reading.name.upper()}", reading.id, reading.name,
                            approach_region(reading.position, ship.pos))
    # Explain why other nearby objects are not landing sites.
    for system in world.nearby_systems():
        if ship.pos.distance_to(system.pos) - system.star.radius <= LANDING_ALTITUDE * 2:
            return LandingCheck(False, "CANNOT LAND ON A STAR")
        contents = contents_of(system)
        if ship.pos.distance_to(system.pos) > contents.extent + LANDING_ALTITUDE:
            continue
        for belt in contents.belts:
            d = ship.pos.distance_to(system.pos)
            if belt.inner - 1e4 <= d <= belt.outer + 1e4:
                return LandingCheck(False, "ASTEROIDS ARE TOO SMALL TO LAND ON")
    for sector in world.nearby_sectors():
        for rock in sector.asteroids:
            if rock.id in world.mining.destroyed:
                continue
            if ship.pos.distance_to(rock.pos) - rock.radius <= LANDING_ALTITUDE:
                return LandingCheck(False, "ASTEROIDS ARE TOO SMALL TO LAND ON")
    return LandingCheck(False, "")


def takeoff_state(world_pos: Vector2, world_vel: Vector2, world_radius: float, region: int
                  ) -> tuple[Vector2, Vector2, float]:
    """Ship position, velocity and heading after lifting off from ``region``: just above the
    surface on that side, moving with the world, nose pointing away from it."""
    angle = region * 2 * math.pi / REGIONS
    outward = Vector2(math.cos(angle), math.sin(angle))
    return world_pos + outward * (world_radius + TAKEOFF_ALTITUDE), Vector2(world_vel), angle
