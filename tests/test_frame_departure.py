"""Leaving a station at speed (reported after 1.6.0: "the ship stops mid air at 2 km/s and WASD does nothing").

The station's frame of reference reached 5 km. A 6 g ship crossed that in about 15 s, at about 850 m/s,
and the frame jumped to the planet the station orbits. The HUD speed went from 0.85 to 7.1 km/s. Thrust
then seemed to do nothing: it changed the planet-relative speed only by its share along the orbit. The
dust froze and the camera swung, so the ship looked locked."""

from __future__ import annotations

import math

from pygame.math import Vector2

from starbound_remastered.sim import gravity
from starbound_remastered.sim.ship import ShipControls
from starbound_remastered.sim.world import FRAME_BLEND, SpaceWorld

DT = 1 / 60


def test_a_burn_away_from_the_station_keeps_its_frame_and_the_speed_climbs_smoothly() -> None:
    world = SpaceWorld(seed=4242)
    station = world.home_station
    assert world.ship.frame_id == station.id
    previous = world.ship.rel_speed
    biggest = 0.0
    for _ in range(int(45 / DT)):
        world.step(ShipControls(thrust=True), DT)
        assert world.ship.frame_id == station.id
        biggest = max(biggest, abs(world.ship.rel_speed - previous))
        previous = world.ship.rel_speed
    assert world.ship.rel_speed > 2200.0  # past the reported 2 km/s, still gaining
    assert biggest < 70.0 * DT  # no jump: never more than the engines (and gravity) give in one step


def test_at_2_km_s_the_controls_still_answer() -> None:
    world = SpaceWorld(seed=4242)
    while world.ship.rel_speed < 2000.0:
        world.step(ShipControls(thrust=True), DT)
    gaining = world.ship.rel_speed
    for _ in range(60):
        world.step(ShipControls(thrust=True), DT)
    assert world.ship.rel_speed > gaining + 40.0  # W: about 54 m/s more each second
    heading = world.ship.angle
    for _ in range(60):
        world.step(ShipControls(rotate_right=True), DT)
    assert abs(world.ship.angle - heading) > 0.5  # D turns
    coasting = world.ship.rel_speed
    for _ in range(120):
        world.step(ShipControls(), DT)
    assert world.ship.rel_speed < coasting - 5.0  # flight assist brakes (the RCS: about 6 m/s²)


def test_a_change_of_frame_fades_in_instead_of_jumping() -> None:
    """Coasting along a planet's orbit, while still in its station's frame, the planet's frame is clearly
    slower and takes over. The reference velocity moves over FRAME_BLEND seconds, without a jump."""
    world = SpaceWorld(seed=4242)
    station = world.home_station
    planet = world.find_world(station.parent.id)
    up = (world.ship.pos - planet.position).normalize()
    r = planet.radius * 3.0
    v = math.sqrt(planet.profile.gravity * 9.80665 * planet.radius ** 2 / r)
    world.ship.pos.update(planet.position + up * r)
    world.ship.prev_pos.update(world.ship.pos)
    world.ship.vel.update(planet.velocity + Vector2(-up.y, up.x) * v)
    world.ship.frame_id = station.id  # where the pilot came from
    world.ship.frame_vel.update(station.velocity(world.elapsed))
    world.flown_pos = Vector2(world.ship.pos)  # it flew here (a moved ship drops straight into its frame)
    offset = (world.ship.frame_vel - planet.velocity).length()
    assert offset > 1000.0
    previous = Vector2(world.ship.frame_vel)
    steepest = 0.0
    for step in range(int((FRAME_BLEND + 1.0) / DT)):
        world.step(ShipControls(), DT)
        world.origin_shifts.clear()
        if step == 0:
            assert world.ship.frame_id == planet.id and world.ship.frame_blend > 0.0
        steepest = max(steepest, (world.ship.frame_vel - previous).length())
        previous = Vector2(world.ship.frame_vel)
    assert world.ship.frame_blend == 0.0 and world.ship.frame_gm > 0.0  # orbit keeping back once settled
    # Smoothstep: at most 1.5x the average rate, plus the planet's own orbital acceleration.
    assert steepest < offset * 1.5 / FRAME_BLEND * DT * 1.05 + 1.0
    now = world.find_world(planet.id)
    assert (world.ship.vel - now.velocity).length() == world.ship.rel_speed or \
        abs((world.ship.vel - now.velocity).length() - world.ship.rel_speed) < 1.0


def test_a_moved_ship_drops_straight_into_its_frame() -> None:
    """A move (warp, cruise, jump, tow, load) is not flight: the new frame applies at once, with no blend
    from the old frame's velocity."""
    world = SpaceWorld(seed=4242)
    world.step(ShipControls(), DT)
    planet = world.find_world(world.home_station.parent.id)
    up = (world.ship.pos - planet.position).normalize()
    world.ship.pos.update(planet.position + up * planet.radius * 3.0)
    world.ship.prev_pos.update(world.ship.pos)
    world.ship.vel.update(planet.velocity)
    world.step(ShipControls(), DT)
    assert world.ship.frame_id == planet.id and world.ship.frame_blend == 0.0
    assert world.ship.rel_speed < 5.0


def test_without_a_velocity_the_frame_is_picked_by_place() -> None:
    """Callers that only know a position (a moved ship before its velocity is set) still get a station
    first."""
    world = SpaceWorld(seed=4242)
    body_id, _, _, _ = gravity.local_frame(world, world.ship.pos)
    assert body_id == world.home_station.id
