"""Realistic flight, the cruise drive, stellar physics and particle fluxes (see docs/remaster.md,
"Realism: flight, cruise, stars and particles")."""

import math

import pytest
from pygame.math import Vector2

from starbound_remastered.sim import cruise, gravity, stellar
from starbound_remastered.sim.ship import G0, ShipControls
from starbound_remastered.sim.universe.objects import Star
from starbound_remastered.sim.universe.planets import AU_PX
from starbound_remastered.sim.world import SpaceWorld
from starbound_remastered.ui import units

DT = 1 / 60


def run(world, controls, seconds):
    for _ in range(round(seconds / DT)):
        world.step(controls, DT)


def open_space(world):
    """Move the ship to a point with no mass lock."""
    for k in range(1, 80):
        probe = world.home_pos + Vector2(1, 0).rotate(k * 37) * (10 + 2 * k) * AU_PX
        world.ship.pos.update(probe)
        world.ship.prev_pos.update(probe)
        world.streamer.set_focus(world.current_sector)
        world.streamer.process(max_items=50)
        if not cruise.mass_lock(world, probe):
            world.ship.vel.update(0, 0)
            return probe
    pytest.skip("no open space found near home")


# Flight in the world ----------------------------------------------------------------------------------------
def test_gravity_points_at_the_star_and_falls_with_distance():
    world = SpaceWorld(seed=1234)
    system = world.home
    star = system.star
    centre = world.home_pos
    near = centre + Vector2(0, -0.1 * AU_PX)  # clear of the planets, which orbit in the plane
    far = centre + Vector2(0, -1.0 * AU_PX)
    a_near = gravity.acceleration(world, near)
    a_far = gravity.acceleration(world, far)
    assert a_near.y > 0  # towards the star
    assert a_near.length() == pytest.approx(gravity.star_gm(star) / (0.1 * AU_PX) ** 2, rel=0.01)
    assert a_near.length() == pytest.approx(100 * a_far.length(), rel=0.02)  # inverse square
    # Real strength: a few millimetres per second squared at an astronomical unit.
    assert a_far.length() < 0.01 * world.ship.spec.rcs_accel


def test_heavy_stars_have_a_point_of_no_return():
    thrust = 6.0 * G0
    from starbound_remastered.core.units import SOLAR_RADIUS

    o_star = Star("O", 20 * SOLAR_RADIUS, 40000)
    g_star = Star("G", SOLAR_RADIUS, 5772)
    # Real masses: even the Sun's surface pull (28 g) beats a 6 g drive; its point of no return lies about
    # two solar radii out. An O star of 25 suns pulls 5 times as far out, though its swollen surface lies
    # further still.
    assert g_star.radius < gravity.escape_radius(g_star, thrust) < 3 * g_star.radius
    assert gravity.escape_radius(o_star, thrust) == pytest.approx(5 * gravity.escape_radius(g_star, thrust))
    assert gravity.surface_gravity(g_star) == pytest.approx(274.0, rel=0.01)


def test_assist_holds_station_in_the_local_frame():
    world = SpaceWorld(seed=1234)
    station = world.home_station
    assert station is not None
    run(world, ShipControls(), 0.1)
    assert world.ship.frame_name  # the start is beside the home station
    before = world.ship.pos.distance_to(station.position(world.home_pos, world.elapsed))
    run(world, ShipControls(), 10.0)
    after = world.ship.pos.distance_to(station.position(world.home_pos, world.elapsed))
    assert abs(after - before) < 25.0  # kept pace with the station's orbit
    assert world.ship.rel_speed < 2.0
    assert world.recent_events == []


def test_flight_assist_toggle_and_fuel_use_follow_the_thrusters():
    world = SpaceWorld(seed=1234)
    open_space(world)
    fuel = world.systems.fuel.value
    run(world, ShipControls(), 2.0)
    idle = fuel - world.systems.fuel.value
    fuel = world.systems.fuel.value
    run(world, ShipControls(thrust=True), 2.0)
    burn = fuel - world.systems.fuel.value
    assert burn > idle * 5 and burn == pytest.approx(0.6 * 2.0, rel=0.1)
    assert world.ship.speed == pytest.approx(world.ship.spec.thrust * world.ship.mass_ratio * 2.0, rel=0.05)


def test_fuel_burnt_makes_the_ship_lighter():
    world = SpaceWorld(seed=1234)
    open_space(world)
    world.step(ShipControls(), DT)
    full = world.ship.mass
    world.systems.fuel.add(-60)
    world.step(ShipControls(), DT)
    assert world.ship.mass == pytest.approx(full - 60 * 0.12, abs=0.01)
    assert world.ship.mass_ratio > 1.0


# Cruise drive ----------------------------------------------------------------------------------------------
def test_cruise_engages_inside_a_system_and_carries_the_ship_out():
    """The easier rules (1.9.0): no mass lock where the drive engages; the system it leaves holds nothing."""
    world = SpaceWorld(seed=1234)
    home = world.home.id
    assert cruise.locking_system(world, world.ship.pos) == home
    assert cruise.engage(world) == ""
    assert world.cruise.leaving == home
    cleared = False
    for _ in range(round(30.0 / DT)):
        world.step(ShipControls(thrust=world.cruise.active), DT)
        if not cruise.mass_lock_of(world, home, world.ship.pos):
            cleared = True
            break
    assert cleared and world.cruise.active
    reasons = [e.reason for e in world.cruise_events if isinstance(e, cruise.CruiseDropped)]
    assert not reasons


def test_cruise_spools_builds_speed_and_drops_out_with_the_old_relative_velocity():
    world = SpaceWorld(seed=1234)
    start = open_space(world)
    world.ship.vel.update(12.0, 0.0)
    assert cruise.engage(world) == ""
    run(world, ShipControls(), cruise.SPOOL_SECONDS + 0.1)
    assert world.cruise.state == "cruise"
    events = list(world.cruise_events)
    assert any(isinstance(e, cruise.CruiseEngaged) for e in events)
    world.cruise_events.clear()
    cruise.mass_lock_saved = cruise.mass_lock
    try:
        cruise.mass_lock = lambda w, p, margin=0.0, ignore="": ""  # hold course for the test
        run(world, ShipControls(thrust=True), 8.0)
        drive = world.cruise
        assert drive.throttle == pytest.approx(cruise.BETA_MAX)
        assert 0.5 < drive.beta <= cruise.BETA_MAX
        assert drive.gamma == pytest.approx(1 / math.sqrt(1 - drive.beta ** 2))
        assert world.ship.pos.distance_to(start) > 3000  # folded space
        assert world.save_blocker() == ""  # the easier rules (1.9.0): saved dropped back to normal space
        fuel = world.systems.fuel.value
        run(world, ShipControls(brake=True), cruise.DROP_SECONDS + 0.2)
        assert world.cruise.state == "off" and world.cruise.beta == 0
        # The old velocity relative to the departure frame, now relative to wherever the ship arrived (at
        # real scale, a planet's frame there moves tens of km/s against the old one).
        assert world.ship.rel_vel.length() < 13.0
        assert fuel > world.systems.fuel.value
        assert any(isinstance(e, cruise.CruiseDropped) and e.reason == "" for e in world.cruise_events)
    finally:
        cruise.mass_lock = cruise.mass_lock_saved


def test_cruise_drops_out_before_a_system():
    world = SpaceWorld(seed=1234)
    open_space(world)
    home = next(s for s in world.nearby_systems() if s.id == world.home.id)
    to_home = (home.pos - world.ship.pos).normalize()
    world.ship.angle = world.ship.prev_angle = math.atan2(to_home.y, to_home.x)
    assert cruise.engage(world) == ""
    for _ in range(round(40.0 / DT)):
        world.step(ShipControls(thrust=world.cruise.active), DT)  # full throttle, then hands off
    assert not world.cruise.active
    reasons = [e.reason for e in world.cruise_events if isinstance(e, cruise.CruiseDropped)]
    assert reasons and reasons[-1].startswith("MASS LOCK")
    # It stopped short of the system's orbits.
    from starbound_remastered.sim.universe.starsystem import contents_of

    assert world.ship.pos.distance_to(home.pos) > contents_of(home).extent


# Units -----------------------------------------------------------------------------------------------------
def test_units_read_like_instruments():
    assert units.speed(42.4) == "42 m/s"
    assert units.speed(2500) == "2.50 km/s"
    assert units.speed(0.5 * units.C) == "0.500 c"
    assert units.accel(2 * G0) == "2.00 g"
    assert units.sci(4.1e17) == "4.1×10¹⁷"
    assert units.sci(0.08) == "0.08"


# Stars -----------------------------------------------------------------------------------------------------
def test_blackbody_colours_follow_temperature():
    sun = stellar.blackbody_rgb(5772)
    red = stellar.blackbody_rgb(3000)
    blue = stellar.blackbody_rgb(30000)
    assert max(sun) == pytest.approx(1.0) and min(sun) > 0.8  # a faintly warm white
    assert red[0] == 1.0 and red[2] < 0.4
    assert blue[2] == 1.0 and blue[0] < 0.8


def test_activity_by_class():
    act = stellar.ACTIVITY
    assert act["M"].flare_rate > act["G"].flare_rate > act["F"].flare_rate > act["A"].flare_rate == 0
    for code in "ABOD":
        assert act[code].spots == 0  # no convective envelope: no sunspots
    assert act["D"].neutrinos == 0 and act["D"].wind_kms == 0  # white dwarfs burn nothing
    assert act["O"].wind_kms > 1500 and act["G"].wind_kms == 400
    for a in act.values():
        assert all(0 <= u < 1 for u in a.limb)
        assert a.limb[0] <= a.limb[1] <= a.limb[2]  # limb darkening is stronger in the blue


def test_flares_are_deterministic_and_shaped_like_light_curves():
    star = Star("M", 25.0, 3200)
    a = stellar.flares(star, 77, 0.0, 3600.0)
    b = stellar.flares(star, 77, 0.0, 3600.0)
    assert a == b and len(a) > 20  # M dwarfs flare often
    f = a[0]
    assert f.light(f.start - 1) == 0
    peak = f.start + f.duration * 0.1
    assert f.light(peak) == pytest.approx(1.0)
    assert f.light(peak + f.duration) == pytest.approx(math.exp(-1), rel=1e-6)
    assert stellar.flares(Star("A", 50.0, 9000), 77, 0.0, 3600.0) == []


def test_fluxes_match_earth_at_one_au_of_a_sun_like_star():
    star = Star("G", 39.0, 5772)
    f = stellar.fluxes(star, 1, Vector2(), Vector2(AU_PX, 0), 0.0)
    assert f.light_w == pytest.approx(stellar.SOLAR_CONSTANT, rel=0.03)
    assert f.photons == pytest.approx(stellar.PHOTON_FLUX_1AU, rel=0.03)
    assert f.neutrinos == pytest.approx(stellar.NEUTRINO_FLUX_1AU, rel=0.03)
    assert f.wind_density == pytest.approx(5.0, rel=0.03)
    assert f.wind_protons == pytest.approx(5.0 * 400 * 1e5, rel=0.03)
    two = stellar.fluxes(star, 1, Vector2(), Vector2(2 * AU_PX, 0), 0.0)
    assert two.photons == pytest.approx(f.photons / 4, rel=0.01)  # inverse square


def test_energetic_particles_follow_the_field_line_from_a_flare():
    star = Star("G", 39.0, 5772)
    seed = 5
    flare = next(f for f in stellar.flares(star, seed, 0.0, 20000.0) if f.kind in ("M", "X"))
    d = 2 * AU_PX
    # Long after the front has passed this distance, where the spiral connects back to the flare site.
    t = flare.start + (d - star.radius) / stellar.SEP_SPEED_VIS + 10.0
    best = max(range(72), key=lambda k: stellar.connection(star, seed, flare, k * math.pi / 36, d, t))
    angle = best * math.pi / 36
    on = stellar.fluxes(star, seed, Vector2(), Vector2(math.cos(angle) * d, math.sin(angle) * d), t)
    off = stellar.fluxes(star, seed, Vector2(),
                         Vector2(math.cos(angle + math.pi) * d, math.sin(angle + math.pi) * d), t)
    assert on.sep_protons > 10 * off.sep_protons
    assert on.flare.startswith(flare.kind) or on.flare == ""


def test_the_scanner_reads_the_nearest_star():
    world = SpaceWorld(seed=1234)
    got = stellar.reading(world)
    assert got is not None
    system, f = got
    assert system.id == world.home.id
    assert f.photons > 0 and f.neutrinos > 0 and f.wind_kms > 0
