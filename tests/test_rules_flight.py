"""SH-003 flight model and collision primitives (world-level collisions: test_universe.py)."""

import math

import pytest
from pygame.math import Vector2

from starbound_remastered.sim.physics import circle_contact, circle_overlap, resolve_against_static
from starbound_remastered.sim.ship import G0, Ship, ShipControls, ShipSpec

DT = 1 / 60


def fly(ship, controls, seconds):
    for _ in range(round(seconds / DT)):
        ship.step(controls, DT)


def test_thrust_accelerates_along_heading():
    ship = Ship(angle=0.0)
    fly(ship, ShipControls(thrust=True), 0.5)
    assert ship.vel.x == pytest.approx(ship.spec.thrust * 0.5, rel=0.02)
    assert ship.vel.y == pytest.approx(0, abs=1e-6)
    assert ship.thrusting and ship.effort == pytest.approx(1.0)


def test_main_drive_is_a_few_g_and_rcs_about_one():
    spec = ShipSpec()
    assert 4 * G0 <= spec.thrust <= 8 * G0
    assert spec.reverse_thrust < spec.thrust and 0.8 * G0 <= spec.rcs_accel <= 2 * G0


def test_inertia_preserves_velocity_without_assist():
    ship = Ship(angle=0.0, vel=Vector2(40, -10), assist=False)
    fly(ship, ShipControls(), 2.0)
    assert ship.vel == Vector2(40, -10)
    assert ship.pos.x == pytest.approx(80, rel=1e-6)
    assert ship.effort == 0


def test_assist_damps_sideways_drift_but_keeps_forward_speed():
    ship = Ship(angle=0.0, vel=Vector2(40, -10))
    fly(ship, ShipControls(), 0.05)
    assert ship.vel.x == pytest.approx(40) and -10 < ship.vel.y < 0  # the RCS takes time: 1 g or so
    fly(ship, ShipControls(), 2.0)
    assert ship.vel == Vector2(40, 0)


def test_no_speed_limit_in_space():
    ship = Ship(angle=0.3)
    fly(ship, ShipControls(thrust=True), 10)
    assert ship.speed == pytest.approx(ship.spec.thrust * 10, rel=0.02)
    assert ship.speed > ship.spec.max_speed  # max_speed only paces the autopilot


def test_rotation_spins_up_with_inertia():
    ship = Ship(angle=0.0, assist=False)
    fly(ship, ShipControls(rotate_right=True), 0.25)
    assert ship.spin == pytest.approx(ship.spec.turn_accel * 0.25, rel=0.02)  # clockwise on screen (y down)
    spin = ship.spin
    fly(ship, ShipControls(), 1.0)
    assert ship.spin == pytest.approx(spin)  # nothing stops it without assist
    ship = Ship(angle=1.0)
    fly(ship, ShipControls(rotate_left=True, rotate_right=True), 1)
    assert ship.angle == pytest.approx(1.0)


def test_assist_flies_the_turn_rate_and_stops_the_turn():
    ship = Ship(angle=0.0)
    fly(ship, ShipControls(rotate_left=True), 1.0)
    assert ship.spin == pytest.approx(-ship.spec.turn_rate)
    fly(ship, ShipControls(), 1.0)
    assert ship.spin == 0  # held: the RCS thrusters stopped the spin
    stop = ship.spec.turn_rate ** 2 / (2 * ship.spec.turn_accel)
    assert stop < math.radians(25)  # it overshoots a little when let go, as a real ship does


def test_rotating_does_not_change_velocity():
    ship = Ship(angle=0.0, vel=Vector2(50, 0), assist=False)
    fly(ship, ShipControls(rotate_left=True), 1.0)
    assert ship.vel == Vector2(50, 0)


def test_reverse_thrust_is_weaker_and_opposite():
    ship = Ship(angle=0.0)
    fly(ship, ShipControls(reverse=True), 0.5)
    assert ship.vel.x == pytest.approx(-ship.spec.reverse_thrust * 0.5, rel=0.02)
    assert ship.spec.reverse_thrust < ship.spec.thrust
    ship = Ship()
    fly(ship, ShipControls(thrust=True, reverse=True), 0.5)
    assert ship.vel.length() == 0  # opposing inputs cancel


def test_mass_slows_a_loaded_ship():
    from starbound_remastered.sim.cargo import Cargo

    light, heavy = Ship(angle=0.0), Ship(angle=0.0, cargo=Cargo(capacity=60))
    heavy.cargo.add("iron", 40)
    assert heavy.mass > light.mass
    fly(light, ShipControls(thrust=True), 1.0)
    fly(heavy, ShipControls(thrust=True), 1.0)
    assert heavy.vel.x / light.vel.x == pytest.approx(light.mass / heavy.mass, rel=0.01)


def test_gravity_pulls_and_assist_holds_within_rcs():
    ship = Ship(angle=0.0, assist=False, gravity=Vector2(0, 3.0))
    fly(ship, ShipControls(), 1.0)
    assert ship.vel.y == pytest.approx(3.0, rel=0.02)
    held = Ship(angle=0.0, gravity=Vector2(0, 3.0))
    fly(held, ShipControls(), 1.0)
    assert held.vel.length() < 0.1 and held.effort > 0  # station-keeping costs fuel
    strong = Ship(angle=0.0, gravity=Vector2(0, 3 * G0))  # more than the RCS can hold
    fly(strong, ShipControls(), 1.0)
    assert strong.vel.y > 10


def test_brake_stops_without_overshoot():
    ship = Ship(vel=Vector2(30, 40))
    fly(ship, ShipControls(brake=True), 0.1)
    assert 0 < ship.speed < 50
    fly(ship, ShipControls(brake=True), 10)
    assert ship.speed < 1e-6
    assert not ship.braking  # nothing left to brake


def test_heading_degrees_is_compass_style():
    assert Ship(angle=-math.pi / 2).heading_degrees == pytest.approx(0)
    assert Ship(angle=0).heading_degrees == pytest.approx(90)
    assert Ship(angle=math.pi / 2).heading_degrees == pytest.approx(180)


def test_interpolation_uses_short_way_round():
    ship = Ship(angle=0.001)
    ship.step(ShipControls(rotate_left=True), DT)  # wraps to ~2π
    ship.step(ShipControls(rotate_left=True), DT)
    _, mid = ship.interpolated(0.5)
    difference = (mid - 0.01 + math.pi) % (2 * math.pi) - math.pi
    assert abs(difference) < ship.spec.turn_rate * DT * 2


def test_invalid_spec_rejected():
    with pytest.raises(ValueError):
        ShipSpec(thrust=0)
    with pytest.raises(ValueError):
        ShipSpec(restitution=2)


# --- Collisions -----------------------------------------------------------------------


def test_circle_contact_and_resolution():
    pos, vel = Vector2(9, 0), Vector2(-50, 10)
    assert circle_overlap(pos, 5, Vector2(0, 0), 5)
    contact = circle_contact(pos, vel, 5, Vector2(0, 0), 5)
    assert contact is not None
    assert contact.normal == Vector2(1, 0)
    assert contact.depth == pytest.approx(1)
    assert contact.impact_speed == pytest.approx(50)
    resolve_against_static(pos, vel, contact, restitution=0.5, friction=0.0)
    assert pos.x > 10  # pushed out (in place)
    assert vel.x == pytest.approx(25)  # bounced with restitution
    assert vel.y == pytest.approx(10)  # tangential motion kept


def test_no_contact_when_separated_or_separating():
    assert circle_contact(Vector2(20, 0), Vector2(), 5, Vector2(), 5) is None
    contact = circle_contact(Vector2(9, 0), Vector2(10, 0), 5, Vector2(), 5)
    assert contact.impact_speed == 0
    pos, vel = Vector2(9, 0), Vector2(10, 0)
    resolve_against_static(pos, vel, contact, restitution=0.5)
    assert vel == Vector2(10, 0)  # moving away: velocity untouched


def test_no_tunnelling_at_any_speed() -> None:
    """With no speed limit, the world sweeps the ship's path in pieces shorter than the ship."""
    from starbound_remastered.sim.world import SpaceWorld

    world = SpaceWorld(seed=5)
    ship = world.ship
    rock = min((a for sector in world.nearby_sectors() for a in sector.asteroids if a.radius >= 9),
               key=lambda a: a.pos.distance_to(ship.pos))
    ship.pos.update(rock.pos)
    world.rebase(force=True)  # the origin to the rock, so the offsets below are exact
    centre = Vector2(rock.pos)
    ship.pos.update(centre + Vector2(rock.radius + 300, 0))
    ship.prev_pos.update(ship.pos)
    ship.vel.update(-36000.0, 0)  # 600 m a step: straight through the rock without the sweep
    ship.angle = math.pi
    world.step(ShipControls(), DT)
    assert world.recent_events, "the path crossed the rock: it must hit"
    assert ship.pos.x > centre.x  # stopped on the near side, not through it
