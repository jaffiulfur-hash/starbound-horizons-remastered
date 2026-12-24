"""Bugs found after 1.5.0 (a review of the real-scale galaxy, the renderer's effects and the Solar System)."""

from __future__ import annotations

import math

import pytest
from pygame.math import Vector2

from starbound_remastered.sim.ship import ShipControls
from starbound_remastered.sim.sol.bodies import BY_ID
from starbound_remastered.sim.sol.flight import Controls6
from starbound_remastered.sim.world import SpaceWorld

DT = 1 / 60
SOL_DATE = 1798372800.0  # 2026-12-27 12:00 UTC


@pytest.fixture
def world() -> SpaceWorld:
    return SpaceWorld(seed=4242)


def _sol() -> SpaceWorld:
    w = SpaceWorld(seed=4242)
    w.enter_sol(now=SOL_DATE)
    return w


# The galaxy ---------------------------------------------------------------------------------------------------------
def test_a_new_flight_starts_at_rest_in_its_frame(world: SpaceWorld) -> None:
    """Before the first physics step the frame's velocity was zero, so the first frame drawn showed the ship's
    whole orbital speed round the star (11 km/s) as full-screen speed streaks."""
    assert world.ship.frame_id
    assert world.ship.rel_speed < 1.0
    from starbound_remastered.sim.snapshot import capture_world, restore_world

    loaded = restore_world(capture_world(world))
    assert loaded.ship.rel_speed < 1.0


def test_relocating_refreshes_the_frame(world: SpaceWorld) -> None:
    contents = world.system_contents(world.home)
    world.relocate(world.galactic(world.home_pos) + (contents.extent * 3.0, 0.0))
    assert world.ship.frame_id == "" and world.ship.frame_vel.length() == 0.0


def test_cruise_keeps_the_relative_velocity_into_the_new_frame(world: SpaceWorld) -> None:
    from starbound_remastered.sim import cruise

    drive = world.cruise
    world.ship.vel.update(world.ship.frame_vel + Vector2(5.0, 0.0))
    world.cruise.entry_vel = Vector2()
    world.refresh_frame()
    drive.entry_vel = Vector2(world.ship.rel_vel)
    assert drive.entry_vel.distance_to(Vector2(5.0, 0.0)) < 1e-6
    # Arriving elsewhere: the ship takes on the new frame's velocity plus the old relative one.
    drive.state, drive.timer, drive.drop_from = "drop", cruise.DROP_SECONDS, 0.0
    cruise.step(world, ShipControls(), DT)
    assert drive.state == "off"
    assert world.ship.rel_vel.distance_to(Vector2(5.0, 0.0)) < 1.0


def test_warping_to_a_route_world_stops_short_of_it(world: SpaceWorld) -> None:
    """The warp key with a world at the head of the route (the story puts its targets there) warped to the
    world's centre: the ship dropped out inside the planet at orbital speed and was destroyed."""
    from starbound_remastered.sim.autopilot import Autopilot, Order, TargetRef
    from starbound_remastered.sim.universe.starsystem import contents_of

    world.step(ShipControls(), DT)
    host = world.home_station.parent
    target = next(p for p in contents_of(world.home).planets if p is not host)
    autopilot = Autopilot()
    autopilot.command(Order("warp", TargetRef("body", target.id, target.name, landable=True)), world)
    for _ in range(60 * 40):
        world.step(autopilot.step(world, DT), DT)
        for shift in world.origin_shifts:
            autopilot.shift(shift)
        world.origin_shifts.clear()
        if autopilot.order is None:
            break
    reading = world.find_world(target.id)
    assert reading is not None and reading.distance > 1000.0
    assert (world.ship.vel - reading.velocity).length() < 100.0
    assert world.systems.hull.value == world.systems.hull.capacity


def test_the_flight_scene_builds_warp_targets_from_waypoints(world: SpaceWorld) -> None:
    from starbound_remastered.scenes.flight import FlightScene
    from starbound_remastered.sim.navigation import Waypoint

    scene = FlightScene.__new__(FlightScene)
    scene.world = world
    station = world.home_station
    ref = scene._waypoint_target(Waypoint(station.id, station.name, "station", 0.0, 0.0))
    assert ref is not None and ref.station and ref.id == station.id
    assert scene._waypoint_target(Waypoint("point:1:2", "Here", "point", 1.0, 2.0)) is None


def test_the_camera_stays_close_at_real_scale_speeds() -> None:
    from starbound_remastered.gfx.camera import HoverCamera

    cam = HoverCamera()
    cam.snap_to(0.0, 0.0, 0.0)
    x = 0.0
    for _ in range(120):
        x += 7000.0 * DT  # leaving a station's frame for a planet's: kilometres a second relative to it
        cam.follow(x, 0.0, 0.0, 230.0, DT)
    assert x - cam.x <= cam.MAX_LAG + 1e-6


def test_planar_dust_shows_motion_at_every_speed_without_strobing() -> None:
    """1.5.1 faded the dust out by 1.5 km/s so it wouldn't strobe. Then nothing moved on screen past that
    speed, and the ship looked frozen (reported after 1.6.1). Now the dust stays at any speed. Its tails
    are one frame's travel when fast (they meet up), capped, and dimmed rather than hidden."""
    from starbound_remastered.gfx import space

    for speed in (0.0, 100.0, 400.0, 1500.0, 2000.0, 2600.0, 5000.0, 20000.0):
        brightness, tail = space.dust_look(speed)
        assert space.DUST_DIM_FLOOR <= brightness <= 1.0
        assert speed * tail <= space.DUST_TAIL_FAST_MAX + 1e-9
        if 1500.0 <= speed <= space.DUST_TAIL_FAST_MAX / space.DUST_FRAME:
            assert speed * tail >= speed * space.DUST_FRAME - 1e-9  # no gaps between frames
    assert space.dust_look(100.0)[1] * 100.0 <= space.DUST_TAIL_MAX


# The Solar System ---------------------------------------------------------------------------------------------------
def test_arriving_in_sol_is_a_circular_orbit_that_survives_time_warp() -> None:
    w = _sol()
    s = w.sol
    s.step(w, Controls6(), DT)
    assert s.set_warp(7) == ""  # 100,000x
    low = math.inf
    for _ in range(1500):  # about 29 days
        s.step(w, Controls6(), DT)
        rel = [a - b for a, b in zip(s.ship.pos, s.snapshot["earth"].pos)]
        low = min(low, math.sqrt(sum(x * x for x in rel)) - BY_ID["earth"].radius)
    vel = [a - b for a, b in zip(s.ship.vel, s.snapshot["earth"].vel)]
    assert low > 1.0e8
    assert math.sqrt(sum(x * x for x in vel)) < 2000.0
    assert not w.systems.lost


def test_time_warp_slows_before_a_path_into_a_planet() -> None:
    w = _sol()
    s = w.sol
    s.step(w, Controls6(), DT)
    s.ship.vel = s.snapshot["earth"].vel  # at rest relative to the Earth: falling straight in
    assert s.set_warp(7) == ""
    slowed = []
    for _ in range(900):
        slowed += [e for e in s.step(w, Controls6(), DT) if "ON COURSE INTO EARTH" in getattr(e, "text", "")]
        if slowed:
            break
    assert slowed and s.warp <= 10
    rel = [a - b for a, b in zip(s.ship.pos, s.snapshot["earth"].pos)]
    assert math.sqrt(sum(x * x for x in rel)) > BY_ID["earth"].radius + 1.0e6


def test_saving_in_interstellar_transit_is_allowed() -> None:
    """1.5.1 refused it (a save in transit came back stranded); since 1.9.0 the save is settled at the
    destination (``tests/test_easier_rules.py`` loads one)."""
    w = _sol()
    s = w.sol
    s.destination = "sirius"
    w.systems.fuel.value = w.systems.fuel.capacity
    assert s.start_voyage(w) == ""
    assert w.save_blocker() == ""


def test_no_time_warp_while_the_warp_drive_aligns() -> None:
    w = _sol()
    s = w.sol
    s.target = "moon"
    s.step(w, Controls6(), DT)
    assert s.engage_warp(w) == ""
    assert s.trip is not None and s.trip.phase != "travel"
    assert s.set_warp(5) == "WARP DRIVE ALIGNING"


def test_sol_remembers_the_pilot_between_visits() -> None:
    from starbound_remastered.sim.snapshot import capture_world, restore_world
    from starbound_remastered.sim.sol.eva import Footprint

    w = _sol()
    s = w.sol
    s.landings.append("moon")
    s.crossings.append("termination shock")
    s.footprints.append(Footprint("moon", (1.0e6, 0.0, 0.0), (0.0, 1.0, 0.0), -1))
    w.leave_sol()
    assert w.sol is None and w.sol_history["landings"] == ["moon"]
    w = restore_world(capture_world(w))  # kept in the save while away
    w.enter_sol()
    assert w.sol.landings == ["moon"] and w.sol.crossings == ["termination shock"]
    assert len(w.sol.footprints) == 1


def test_cutscenes_keep_the_effects_moving_and_end_a_warp(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """The cutscene draws the paused flight: its effects ran on the flight scene's clock, which stopped, so
    engines, beacons and a warp tunnel that was showing as it began stayed frozen on screen."""
    from starbound_remastered.core.app import App
    from starbound_remastered.core.config import Config
    from starbound_remastered.scenes.cutscene import CutsceneScene
    from starbound_remastered.scenes.flight import FlightScene

    app = App(Config(), tmp_path / "data", sound=False, headless=True, legacy_dir=tmp_path / "legacy")
    app.init()
    try:
        app.start(FlightScene(app, 1234))
        app.scenes.apply_pending()
        flight = app.scenes.top
        flight.warp_level = 1.0
        flight.play_cutscene("c1", None)
        app.scenes.apply_pending()
        assert isinstance(app.scenes.top, CutsceneScene)
        t0 = flight.time
        for _ in range(120):
            app.scenes.top.update(DT)
        assert flight.time == pytest.approx(t0 + 2.0)
        assert flight.warp_level == 0.0
    finally:
        app.audio.shutdown()


def test_the_camera_stays_on_the_ship_after_a_rescue_tow(tmp_path) -> None:  # type: ignore[no-untyped-def]
    """A tow moves the floating origin; the snapped camera was then shifted by it a second time on the next
    update and swept back from millions of kilometres away."""
    from starbound_remastered.core.app import App
    from starbound_remastered.core.config import Config
    from starbound_remastered.scenes.flight import FlightScene

    app = App(Config(), tmp_path / "data", sound=False, headless=True, legacy_dir=tmp_path / "legacy")
    app.init()
    try:
        app.start(FlightScene(app, 1234))
        app.scenes.apply_pending()
        flight = app.scenes.top
        world = flight.world
        world.relocate(world.galactic(world.ship.pos) + (3.0e12, 0.0))
        flight.update(DT)
        world.rescue()
        flight.snap_camera()
        flight.update(DT)
        ship = world.ship.pos
        assert math.hypot(flight.camera.x - ship.x, flight.camera.y - ship.y) < 100.0
    finally:
        app.audio.shutdown()


def _planet_frame(world: SpaceWorld):  # type: ignore[no-untyped-def]
    host = world.home_station.parent
    reading = world.find_world(host.id)
    return host, reading


def test_flight_assist_keeps_an_orbit_round_a_planet(world: SpaceWorld) -> None:
    """Near a planet, flight assist keeps the ship's orbit instead of stopping it dead (which fought the
    planet's whole gravity with the RCS thrusters and bled the orbital speed away)."""
    host, reading = _planet_frame(world)
    up = (world.ship.pos - reading.position).normalize()
    r = reading.radius * 2.5
    v = math.sqrt(reading.profile.gravity * 9.80665 * reading.radius ** 2 / r)
    world.ship.pos.update(reading.position + up * r)
    world.ship.prev_pos.update(world.ship.pos)
    world.ship.vel.update(reading.velocity + Vector2(-up.y, up.x) * v)
    world.refresh_frame()
    assert world.ship.frame_id == host.id and world.ship.frame_gm > 0
    for _ in range(60 * 120):
        world.step(ShipControls(), DT)
        world.origin_shifts.clear()
    assert world.ship.orbit_keeping
    now = world.find_world(host.id)
    speed = (world.ship.vel - now.velocity).length()
    height = world.ship.pos.distance_to(now.position)
    assert speed == pytest.approx(v, rel=0.02)
    assert height == pytest.approx(r, rel=0.02)


def test_flight_assist_still_holds_still_when_slow_near_a_planet(world: SpaceWorld) -> None:
    host, reading = _planet_frame(world)
    up = (world.ship.pos - reading.position).normalize()
    world.ship.pos.update(reading.position + up * reading.radius * 3.5)
    world.ship.prev_pos.update(world.ship.pos)
    world.ship.vel.update(reading.velocity + Vector2(-up.y, up.x) * 20.0)
    world.refresh_frame()
    for _ in range(60 * 20):
        world.step(ShipControls(), DT)
        world.origin_shifts.clear()
    assert not world.ship.orbit_keeping
    assert world.ship.rel_speed < 5.0  # the 20 m/s round the planet is stopped (drift along the nose stays the pilot's)
