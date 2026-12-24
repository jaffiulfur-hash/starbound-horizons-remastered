"""Planetfall: flying down to a galaxy world in six axes, landing anywhere on it and walking its whole surface
(``sim.planet``)."""

import json
import math

import pytest
from pygame.math import Vector2

from starbound_remastered.sim.planet import autoland, planetfall
from starbound_remastered.sim.planet import system as S
from starbound_remastered.sim.sol import ephemeris
from starbound_remastered.sim.sol.bodies import BY_ID
from starbound_remastered.sim.sol.flight import Controls6
from starbound_remastered.sim.world import PlanetfallBegan, SpaceWorld
from starbound_remastered.sim.ship import ShipControls


def _over_home_world(altitude: float = 290e3, seed: int = 4242):  # type: ignore[no-untyped-def]
    """A world with the ship in a circular orbit ``altitude`` over the home station's world."""
    world = SpaceWorld(seed=seed)
    reading = world.find_world(world.home_station.parent.id)
    r = reading.radius + altitude
    gm = reading.profile.gravity * 9.80665 * reading.radius ** 2
    world.ship.pos = reading.position + Vector2(r, 0)
    world.ship.vel = reading.velocity + Vector2(0, math.sqrt(gm / r))
    return world, reading


def _entered(altitude: float = 290e3):  # type: ignore[no-untyped-def]
    world, reading = _over_home_world(altitude)
    world.step(ShipControls(), 1 / 60)
    assert any(isinstance(e, PlanetfallBegan) for e in world.nav_events)
    assert world.sol is not None and world.planetfall is not None
    return world, reading, world.sol


def _place_low(session, height: float) -> None:  # type: ignore[no-untyped-def]
    """Put the ship ``height`` m over the ground straight below it, moving with the surface."""
    body = session.target
    p, v = session.body_state(body)
    up = tuple(session.ship.pos[i] - p[i] for i in range(3))
    n = math.sqrt(sum(x * x for x in up))
    up = tuple(x / n for x in up)
    b = BY_ID[body]
    ground = session.ground.radius(b, session.snapshot[body].axes, up, 0, "radar")
    pos = tuple(p[i] + up[i] * (ground + height) for i in range(3))
    session.ship.pos = session.ship.prev_pos = pos
    sv = ephemeris.surface_velocity(b, session.snapshot[body].axes, tuple(up[i] * (ground + height) for i in range(3)))
    session.ship.vel = tuple(v[i] + sv[i] for i in range(3))


# The frames ----------------------------------------------------------------------------------------------------
def test_body_axes_closed_form_matches_matrix_product():
    for spin, tilt in ((0.3, 0.31), (2.1, 0.49), (5.0, 0.25)):
        a = S.axes_for(spin, tilt)
        b = S._mul(S._CT, S._mul(S.spin_matrix(spin, tilt), S._C))
        assert max(abs(a[i][j] - b[i][j]) for i in range(3) for j in range(3)) < 1e-12


def test_ecliptic_mapping_round_trips():
    e = S.to_ecliptic(Vector2(3.0, -4.0), 2.5)
    assert e == (3.0, 4.0, 2.5)
    back = S.to_plane(e)
    assert (back[0].x, back[0].y, back[1]) == (3.0, -4.0, 2.5)


# Entering and leaving ------------------------------------------------------------------------------------------
def test_descending_below_entry_altitude_begins_planetfall_where_the_ship_was():
    world, reading, session = _entered()
    body = S.gx(reading.id)
    assert session.system.startswith(S.PREFIX) and session.galaxy
    assert session.target == body
    assert session.altitude == pytest.approx(290e3, rel=0.02)
    # The orbit carries over: the speed relative to the world is the planar orbit's.
    rel, vel = session.relative(body)
    gm = reading.profile.gravity * 9.80665 * reading.radius ** 2
    r = math.sqrt(sum(c * c for c in rel))
    assert math.sqrt(sum(c * c for c in vel)) == pytest.approx(math.sqrt(gm / r), rel=0.01)


def test_planetfall_not_begun_when_disallowed_or_high():
    world, _ = _over_home_world(400e3)
    world.step(ShipControls(), 1 / 60)
    assert world.sol is None
    world, _ = _over_home_world()
    world.planetfall_allowed = False  # multiplayer: the classic landing
    world.step(ShipControls(), 1 / 60)
    assert world.sol is None and world.planetfall is None


def test_climbing_out_returns_to_the_galaxy_over_the_same_world():
    world, reading, session = _entered()
    body = S.gx(reading.id)
    p, v = session.body_state(body)
    rel = tuple(session.ship.pos[i] - p[i] for i in range(3))
    n = math.sqrt(sum(c * c for c in rel))
    up = tuple(c / n for c in rel)
    r = BY_ID[body].radius + planetfall.EXIT_ALTITUDE + 5e3
    session.ship.pos = session.ship.prev_pos = tuple(p[i] + up[i] * r for i in range(3))
    session.ship.vel = tuple(v[i] + up[i] * 200.0 for i in range(3))
    session.step(world, Controls6(), 1 / 60)
    assert world.sol is None and world.planetfall is None
    after = world.find_world(reading.id)
    assert after.distance == pytest.approx(planetfall.EXIT_ALTITUDE + 5e3, rel=0.02)
    radial = (world.ship.vel - after.velocity).dot((world.ship.pos - after.position).normalize())
    assert radial == pytest.approx(200.0, abs=15.0)


def test_drives_wait_for_the_climb_out():
    world, _, session = _entered()
    assert "CLIMB OUT" in session.warp_status(world)
    assert "CLIMB OUT" in session.jump_status(world)


# The autoland ----------------------------------------------------------------------------------------------------
def test_autoland_refuses_where_the_thrusters_cannot_hover():
    class Perf:
        main = 6 * 9.80665
        rcs = 1.2 * 9.80665

    assert autoland.feasible(0.8 * 9.80665, Perf) == ""
    assert "RCS" in autoland.feasible(1.2 * 9.80665, Perf)


@pytest.mark.parametrize("dt", [1 / 60, 1 / 15])
def test_autoland_sets_down_from_low_altitude(dt):
    """Also at a long frame: a fast-turning world must turn under the ship substep by substep (the contact
    once used the frame's end orientation and the ship slid along the ground)."""
    world, reading, session = _entered()
    _place_low(session, 1200.0)
    session._update_environment(session.places())
    assert session.toggle_autoland(world) == ""
    t, texts = 0.0, []
    while t < 90 and session.landed is None:
        texts += [e.text for e in session.step(world, Controls6(), dt)]
        t += dt
    assert session.landed is not None, texts[-6:]
    assert world.systems.hull.value == pytest.approx(100.0)
    assert any(text.startswith("TOUCHDOWN") for text in texts)
    assert session.autoland == ""
    assert reading.id in world.planetfall.touchdowns
    assert f"landing:{reading.id}" in world.journal.entries


def test_autoland_from_orbit_through_the_air():
    world, reading, session = _entered()
    assert session.toggle_autoland(world) == ""
    t, dt = 0.0, 1 / 15
    while t < 900 and session.landed is None:
        session.step(world, Controls6(), dt)
        t += dt
    assert session.landed is not None
    assert world.systems.hull.value > 90.0
    assert world.planetfall.touchdowns == [reading.id]


def test_control_input_cancels_the_autoland():
    world, _, session = _entered()
    session.toggle_autoland(world)
    assert session.autoland
    session.step(world, Controls6(throttle=1.0), 1 / 60)
    assert session.autoland == ""


# On foot -------------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def landed():  # type: ignore[no-untyped-def]
    world, reading, session = _entered()
    _place_low(session, 1200.0)
    session._update_environment(session.places())
    session.toggle_autoland(world)
    t = 0.0
    while t < 90 and session.landed is None:
        session.step(world, Controls6(), 1 / 15)
        t += 1 / 15
    assert session.landed is not None
    return world, reading, session


def test_walking_out_onto_a_galaxy_world_brings_its_expedition(landed):
    from starbound_remastered.sim.sol.eva import EvaControls

    world, reading, session = landed
    assert session.start_eva(world) == ""
    exp = session.eva.expedition
    assert exp is not None and exp.suit == pytest.approx(100.0)
    for _ in range(120):
        session.step(world, Controls6(), 1 / 60, EvaControls(forward=1.0))
    assert session.eva.speed >= 0.0
    # The structure scanner covers the whole world, not a landing zone: something within 25 km or nothing.
    found = exp.scan(session.eva.pos)
    if found is not None:
        assert found[1] <= 25_000.0
    texts = [e.text for e in session.eva.take_sample()]
    assert any(t.startswith("SAMPLE") for t in texts)


def test_save_and_restore_mid_planetfall_keeps_the_walker_outside(landed):
    from starbound_remastered.sim.snapshot import capture_world, restore_world

    world, reading, session = landed
    if session.eva is None:
        assert session.start_eva(world) == ""
    data = json.loads(json.dumps(capture_world(world)))
    again = restore_world(data)
    assert again.planetfall is not None and again.planetfall.world_id == reading.id
    assert again.sol is not None and again.sol.galaxy
    assert again.sol.eva is not None and again.sol.eva.expedition is not None
    assert again.sol.region is again.changes_for(f"{reading.id}:planet")
    assert not getattr(again, "migration_note", "")


def test_expedition_state_round_trips():
    from starbound_remastered.sim.planet.expedition import Expedition

    world, reading = _over_home_world()
    exp = Expedition(S.gx(reading.id), reading.profile, reading.seed, set(), set())
    exp.suit, exp.carried, exp.time = 42.5, {"iron_ore": 3}, 17.0
    again = Expedition(S.gx(reading.id), reading.profile, reading.seed, set(), set())
    again.restore(json.loads(json.dumps(exp.to_dict())))
    assert (again.suit, again.carried, again.time) == (42.5, {"iron_ore": 3}, 17.0)
    bad = Expedition(S.gx(reading.id), reading.profile, reading.seed, set(), set())
    bad.restore({"suit": float("nan")})
    assert bad.suit == pytest.approx(100.0)


# The terrain worker --------------------------------------------------------------------------------------------------
def test_planet_chunks_pack_in_the_worker_format():
    from starbound_remastered.sim.planet.surface import PlanetSurface
    from starbound_remastered.sim.sol.terrain_jobs import pack_chunk

    world, reading = _over_home_world()
    surf = PlanetSurface.for_world(S.gx(reading.id), reading.name, reading.profile, reading.seed, reading.radius)
    key, centre, radius, lo, hi, spacing, verts = pack_chunk((0, 2, 1, 1), surf)
    assert key == (0, 2, 1, 1)
    assert len(verts) % 52 == 0 and len(verts) > 0  # pos3 normal3 colour3 material4, float32
    assert lo <= hi and spacing > 0 and radius > 0


# The surface -------------------------------------------------------------------------------------------------
def _surface():  # type: ignore[no-untyped-def]
    from starbound_remastered.sim.planet.surface import PlanetSurface

    world, reading = _over_home_world()
    return PlanetSurface.for_world(S.gx(reading.id), reading.name, reading.profile, reading.seed, reading.radius)


def test_walking_detail_shape_from_tiles_matches_the_direct_evaluation():
    import numpy as np

    surf = _surface()
    rng = np.random.default_rng(7)
    for _ in range(12):
        d = rng.normal(size=3)
        d /= np.linalg.norm(d)
        pts = d[None] + rng.normal(size=(40, 3)) * 2e-5
        pts /= np.linalg.norm(pts, axis=1, keepdims=True)
        tiled = surf._shape_tiled(pts)
        direct = surf._shape(pts, surf.shape_finest * 0.5)
        assert np.max(np.abs(tiled.ground - direct.ground)) * surf.relief < 0.03  # m
        assert np.max(np.abs(tiled.albedo - direct.albedo)) < 1e-3


def test_features_are_the_same_wherever_they_are_looked_up_from():
    surf = _surface()
    d = (0.48, 0.6, 0.64)
    n = math.sqrt(sum(x * x for x in d))
    d = tuple(x / n for x in d)
    a = {x.id for x in surf.deposits_near(d, 5_000.0)}
    b = {x.id for x in surf.deposits_near(d, 5_000.0)}
    assert a == b
    sites = {x.id for x in surf.structures_near(d, 60_000.0)}
    again = {x.id for x in _surface().structures_near(d, 60_000.0)}
    assert sites == again


def test_a_rescue_during_planetfall_ends_the_descent_and_leaves_sol_alone():
    """The tow home used Sol's way out: it overwrote the real Sol's saved history and clock offset with the
    planet's session and left the descent's state behind."""
    world, reading, session = _entered()
    history, offset = world.sol_history, world.sol_offset
    world.systems.hull.value = 0.0
    world.rescue()
    assert world.sol is None and world.planetfall is None
    assert world.sol_history == history and world.sol_offset == offset
    assert not world.systems.lost
    world.step(ShipControls(), 1 / 60)  # back at the home station, well above planetfall height
    assert world.sol is None
