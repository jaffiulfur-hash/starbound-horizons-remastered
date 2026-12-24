"""On-foot locomotion: gait by Froude number, gravity-limited speed, traction, slopes, stamina, the lope."""

import pytest
from pygame.math import Vector2

from starbound_remastered.sim.surface import session as s
from starbound_remastered.sim.surface.body import Body
from starbound_remastered.sim.surface.generator import generate_surface
from starbound_remastered.sim.surface.session import SurfaceControls, SurfaceSession
from starbound_remastered.sim.surface.tiles import TILE_INFO, Tile
from starbound_remastered.sim.universe.planets import generate_profile

DT = 1 / 60


def test_gait_speeds_follow_gravity():
    earth = s.gait_speed(1.0, False)
    assert earth == pytest.approx(s.RUN_SPEED)
    moon = s.gait_speed(0.165, False)
    assert 1.6 < moon < 2.4  # the Apollo crews' lope
    mars = s.gait_speed(0.38, False)
    assert moon < mars < earth
    heavy = s.gait_speed(2.0, False)
    assert heavy == pytest.approx(s.RUN_SPEED / 2 ** 0.5)
    assert s.gait_speed(1.0, True) > earth
    # The walk sits under the walk-run transition (Froude 0.5) on every world.
    for g in (0.1, 0.38, 1.0, 2.5):
        assert s.froude(s.walk_speed(g), g) < s.WALK_FROUDE


def test_friction_and_slopes():
    assert s.friction_coefficient(TILE_INFO[Tile.ICE].friction) < 0.1
    assert 0.6 < s.friction_coefficient(10.0) < 0.8
    assert s.slope_factor(0.1) == pytest.approx(1 / 1.26)
    assert s.slope_factor(-0.05) > 1.0
    assert s.slope_factor(-0.4) < 1.0


def make_session(gravity: float):
    import dataclasses

    profile = generate_profile(42, 14, "medium", "G", 300.0)
    profile = dataclasses.replace(profile, gravity=gravity)
    surface = generate_surface(profile, 42, "test:world", 0, size=48)
    session = SurfaceSession(surface, profile, 42)
    session.wind.update(0, 0)
    session._blocked = lambda pos: False  # open ground: these tests are about the legs, not the walls
    session.tile_under = lambda: Tile.GROUND
    return session


def accelerate(session, controls, seconds):
    for _ in range(round(seconds / DT)):
        session._move(controls, DT)


def test_running_on_earth_and_the_moon():
    earth = make_session(1.0)
    accelerate(earth, SurfaceControls(move=Vector2(1, 0)), 0.5)
    early = earth.explorer.speed_ms
    assert early < 2.5  # the legs take time: no instant top speed
    accelerate(earth, SurfaceControls(move=Vector2(1, 0)), 3.0)
    ex = earth.explorer
    tile = TILE_INFO[earth.tile_under()]
    assert ex.speed_ms == pytest.approx(s.RUN_SPEED * tile.speed, rel=0.05)
    assert ex.gait == "run"
    moon = make_session(0.165)
    accelerate(moon, SurfaceControls(move=Vector2(1, 0)), 6.0)
    assert moon.explorer.gait == "lope"
    assert moon.explorer.speed_ms < 2.4
    assert moon.lope_hop() > 0
    assert earth.lope_hop() == 0


def test_low_gravity_takes_longer_to_stop():
    results = {}
    for g in (1.0, 0.165):
        session = make_session(g)
        session.explorer.vel.update(1.8 / s.METRES_PER_UNIT, 0)
        steps = 0
        while session.explorer.speed_ms > 0.05 and steps < 2000:
            session._move(SurfaceControls(), DT)
            steps += 1
        results[g] = steps
    assert results[0.165] > results[1.0] * 2  # μ·g: little grip on a light world


def test_a_light_touch_walks():
    session = make_session(1.0)
    accelerate(session, SurfaceControls(move=Vector2(0.4, 0)), 3.0)
    assert session.explorer.gait == "walk"
    assert session.explorer.speed_ms < s.WALK_SPEED + 0.01


def test_sprinting_tires_the_explorer():
    session = make_session(1.0)
    ex = session.explorer
    accelerate(session, SurfaceControls(move=Vector2(1, 0), sprint=True), 4.0)
    assert ex.gait == "sprint" and ex.speed_ms > s.RUN_SPEED
    accelerate(session, SurfaceControls(move=Vector2(1, 0), sprint=True), 12.0)
    assert ex.winded and ex.stamina < 0.2  # spent (and already recovering: it is no longer sprinting)
    accelerate(session, SurfaceControls(move=Vector2(1, 0), sprint=True), 3.0)
    assert ex.gait == "run"  # spent: the sprint key does nothing until the breath is back
    accelerate(session, SurfaceControls(), 10.0)
    assert not ex.winded


def test_body_hop_launches_without_a_crouch():
    body = Body(gravity_g=0.165)
    body.place(0.0, 0.0, 0.0)
    assert body.hop(3.0)
    assert not body.grounded and body.vh == 3.0
    assert not body.hop(3.0)
