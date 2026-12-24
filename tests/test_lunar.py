"""The Lunar Frontier, Phase 4: the Moon's terrain, landing, the spacewalk, dust (the rules, no GL)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from starbound_remastered.gfx.dust import Dust
from starbound_remastered.sim.sol import ephemeris, landing, terrain
from starbound_remastered.sim.sol.bodies import BY_ID
from starbound_remastered.sim.sol.eva import (
    BOARD_RANGE,
    JUMP_SPEED,
    LOPE_SPEED,
    MAX_FOOTPRINTS,
    SAMPLE_SPACING,
    SUIT_O2,
    WALK_SPEED,
    Eva,
    EvaControls,
    Recalled,
    SampleTaken,
    SuitAlarm,
    can_walk_on,
)
from starbound_remastered.sim.sol.flight import Controls6, from_axes
from starbound_remastered.sim.sol.session import SolSession
from starbound_remastered.sim.sol.system import sunlit_fraction
from starbound_remastered.sim.sol.terrain_jobs import chunk_indices, pack_chunk
from starbound_remastered.sim.world import SpaceWorld

SOL_DATE = 1798372800.0
DT = 1 / 60
MOON = BY_ID["moon"]


# Terrain ---------------------------------------------------------------------------------------------------------
def test_terrain_is_deterministic() -> None:
    a = terrain.build_chunk(2, 5, 7, 11)
    b = terrain.build_chunk(2, 5, 7, 11)
    assert np.array_equal(a.positions, b.positions)
    assert np.array_equal(a.albedo, b.albedo)
    rng = np.random.default_rng(1)
    p = rng.normal(size=(50, 3))
    p /= np.linalg.norm(p, axis=1, keepdims=True)
    assert np.array_equal(terrain.heights(p), terrain.heights(p))


def _absolute(chunk) -> np.ndarray:  # type: ignore[no-untyped-def]
    return chunk.positions + np.asarray(chunk.centre)


def test_neighbouring_chunks_share_their_edge() -> None:
    left = _absolute(terrain.build_chunk(0, 3, 2, 4))
    right = _absolute(terrain.build_chunk(0, 3, 3, 4))
    assert np.abs(left[-1, :, :] - right[0, :, :]).max() < 0.05  # m


def test_faces_meet_without_a_seam() -> None:
    # Face 0 (+x) at u = 1 and face 2 (+y) at v = 1 are the same edge (x = y).
    a = _absolute(terrain.build_chunk(0, 1, 1, 1))[-1]  # u = 1, v from 0 to 1
    b = _absolute(terrain.build_chunk(2, 1, 1, 1))[:, -1]  # v = 1, u from 0 to 1
    for p in a[::8]:
        d = np.linalg.norm(b - p, axis=1).min()
        assert d < 1.0, d  # the same ground on both faces (coarse features interpolated on each)


def test_crater_shapes_follow_pike() -> None:
    depth, rim, floor, peak = terrain.crater_shape(np.array([1000.0, 50_000.0]), np.array([0.0, 0.0]))
    assert depth[0] == pytest.approx(200.0) and rim[0] == pytest.approx(36.0)
    assert floor[0] == 0.0 and peak[0] == 0.0
    assert depth[1] == pytest.approx(1044.0 * 50 ** 0.301) and rim[1] == pytest.approx(236.0 * 50 ** 0.399)
    assert 0.25 <= floor[1] <= 0.6 and peak[1] > 0.0  # a flat floor and a central peak
    old_depth = terrain.crater_shape(np.array([1000.0]), np.array([1.0]))[0][0]
    assert old_depth < depth[0] * 0.5  # infilled with age


def test_relief_is_plausible() -> None:
    rng = np.random.default_rng(7)
    p = rng.normal(size=(4000, 3))
    p /= np.linalg.norm(p, axis=1, keepdims=True)
    h = terrain.heights(p, min_size=2000.0)
    assert -9500.0 < h.min() and h.max() < 11_000.0
    assert 500.0 < h.std() < 4000.0


def test_height_cache_matches_the_exact_ground() -> None:
    cache = terrain.HeightCache(size=3)
    rng = np.random.default_rng(3)
    d0 = rng.normal(size=3)
    d0 /= np.linalg.norm(d0)
    east = np.cross([0.0, 0.0, 1.0], d0)
    east /= np.linalg.norm(east)
    north = np.cross(d0, east)
    errs = []
    for _ in range(40):
        q = d0 * terrain.MOON_RADIUS + east * rng.uniform(-6, 6) + north * rng.uniform(-6, 6)
        d = q / np.linalg.norm(q)
        exact = float(terrain.heights(d[None, :], terrain.FINEST)[0])
        errs.append(abs(cache.height(tuple(d), terrain.FINEST, "test") - exact))
    assert np.median(errs) < 0.05 and max(errs) < 0.5


def test_geology_names_the_rock() -> None:
    names = {terrain.geology(tuple(v)) for v in np.eye(3)} | {terrain.geology((0.0, -1.0, 0.0))}
    assert names <= {"mare basalt", "highland anorthosite", "impact breccia"}


def test_packed_chunks_carry_skirts() -> None:
    key, centre, radius, min_h, max_h, spacing, data = pack_chunk((1, 4, 3, 9))
    verts = np.frombuffer(data, dtype="f4").reshape(-1, 9)
    n = terrain.CHUNK_QUADS
    assert len(verts) == (n + 1) ** 2 + 4 * (n + 1)
    idx = chunk_indices()
    assert idx.max() == len(verts) - 1
    assert len(idx) == 6 * n * n + 4 * 6 * n
    up = np.asarray(centre) / np.linalg.norm(centre)
    skirt = verts[(n + 1) ** 2:, :3]
    edge = verts[: (n + 1), :3]
    assert float((edge[0] - skirt[0]) @ up) > spacing * 3  # skirts hang below their edges


# Ephemeris consistency (the ground mustn't slide under a parked ship) -----------------------------------------
def test_body_velocities_are_the_derivatives_of_their_positions() -> None:
    t = 8.5e8
    for k in ("earth", "moon", "mars", "jupiter"):
        a = ephemeris.states(t - 1.0)[k].pos
        b = ephemeris.states(t + 1.0)[k].pos
        v = ephemeris.states(t)[k].vel
        fd = [(b[i] - a[i]) / 2.0 for i in range(3)]
        assert math.dist(fd, v) < 0.01, k


def test_the_ground_below_hides_the_sun_at_night() -> None:
    world = SpaceWorld(seed=5)
    world.enter_sol(now=SOL_DATE)
    s = world.sol
    places = s.places()
    c = places["moon"][0]
    sun = [-x for x in c]
    n = math.sqrt(sum(x * x for x in sun))
    night = tuple(c[i] - sun[i] / n * (MOON.radius - 300.0) for i in range(3))  # down in a crater, at night
    assert sunlit_fraction(night, places, ["moon"]) == pytest.approx(0.0)
    day = tuple(c[i] + sun[i] / n * (MOON.radius - 300.0) for i in range(3))
    assert sunlit_fraction(day, places, ["moon"]) == pytest.approx(1.0)


# Landing ---------------------------------------------------------------------------------------------------------
def moon_world(sun_angle: float = 60.0, lift: float = 15.0) -> tuple[SpaceWorld, SolSession, tuple]:
    world = SpaceWorld(seed=21)
    world.enter_sol(now=SOL_DATE)
    s = world.sol
    s._prev_snap = None
    snap = s.snapshot["moon"]
    c = snap.pos
    sun = [-x for x in c]
    n = math.sqrt(sum(x * x for x in sun))
    sun = [x / n for x in sun]
    pole = snap.axes[2]
    side = [pole[1] * sun[2] - pole[2] * sun[1], pole[2] * sun[0] - pole[0] * sun[2], pole[0] * sun[1] - pole[1] * sun[0]]
    k = math.sqrt(sum(x * x for x in side))
    side = [x / k for x in side]
    a, b = math.radians(sun_angle), math.radians(lift)
    up = [(math.cos(a) * sun[i] + math.sin(a) * side[i]) * math.cos(b) + pole[i] * math.sin(b) for i in range(3)]
    k = math.sqrt(sum(x * x for x in up))
    return world, s, tuple(x / k for x in up)


def place(s: SolSession, up: tuple, height: float, vertical: float = 0.0, gear: bool = True) -> None:
    snap = s.snapshot["moon"]
    rel = tuple(u * MOON.radius for u in up)
    ground = s.ground.radius(MOON, snap.axes, rel, terrain.FINEST, "ship")
    rel = tuple(u * (ground + height) for u in up)
    ship = s.ship
    ship.pos = ship.prev_pos = tuple(snap.pos[i] + rel[i] for i in range(3))
    sv = ephemeris.surface_velocity(MOON, snap.axes, rel)
    ship.vel = tuple(snap.vel[i] + sv[i] + up[i] * vertical for i in range(3))
    pole = snap.axes[2]
    east = [pole[1] * up[2] - pole[2] * up[1], pole[2] * up[0] - pole[0] * up[2], pole[0] * up[1] - pole[1] * up[0]]
    k = math.sqrt(sum(x * x for x in east))
    ship.q = ship.prev_q = from_axes(tuple(x / k for x in east), up)
    ship.omega = (0.0, 0.0, 0.0)
    s.gear_down, s.gear_level = gear, 1.0 if gear else 0.0


def integrity(world: SpaceWorld) -> float:
    return world.systems.hull.value + world.systems.shield.value  # damage takes the shield first


def settle(world: SpaceWorld, s: SolSession, seconds: float = 20.0) -> None:
    for _ in range(int(seconds / DT)):
        s.step(world, Controls6(), DT)
        if s.landed is not None:
            return


def test_a_gentle_touchdown_on_the_gear_lands_without_damage() -> None:
    world, s, up = moon_world()
    place(s, up, 6.0, -1.0)
    settle(world, s)
    assert s.landed is not None and s.landed.body == "moon"
    assert world.systems.hull.value == pytest.approx(world.systems.hull.capacity)
    assert "moon" in s.landings
    assert any(e.name.startswith("MOON: FIRST LANDING") for e in world.journal.entries.values())


def test_a_hard_touchdown_damages_the_ship() -> None:
    world, s, up = moon_world()
    place(s, up, 5.0, -12.0)
    hull = integrity(world)
    settle(world, s)
    assert integrity(world) < hull


def test_landing_with_the_gear_up_scrapes_the_hull() -> None:
    world, s, up = moon_world(40.0, -10.0)
    place(s, up, 3.5, -2.0, gear=False)
    hull = integrity(world)
    settle(world, s)
    assert integrity(world) < hull


def test_the_gear_cannot_be_stowed_while_standing_on_it() -> None:
    world, s, up = moon_world()
    place(s, up, 5.0, -0.5)
    settle(world, s)
    assert s.toggle_gear() != ""
    assert s.gear_down


def test_gear_deploys_over_time() -> None:
    world, s, up = moon_world()
    place(s, up, 400.0, gear=False)
    assert s.toggle_gear() == ""
    s.step(world, Controls6(), DT)
    assert 0.0 < s.gear_level < 1.0
    for _ in range(int(landing.GEAR_TIME / DT) + 5):
        s.step(world, Controls6(), DT)
    assert s.gear_level == 1.0


def test_instruments_warn_of_a_fast_descent_with_the_gear_up() -> None:
    world, s, up = moon_world()
    place(s, up, 150.0, -25.0, gear=False)
    s.step(world, Controls6(), DT)
    inst = s.instruments
    assert inst is not None and inst.body == "moon"
    assert inst.radar == pytest.approx(150.0 - landing.BELLY_DEPTH, abs=6.0)
    assert "SINK RATE" in inst.warnings and "GEAR UP" in inst.warnings
    assert inst.time_to_impact is not None and 4.0 < inst.time_to_impact < 8.0


def test_hover_holds_the_height() -> None:
    world, s, up = moon_world()
    place(s, up, 40.0)
    s.ship.assist, s.ship.hold = True, "hover"
    for _ in range(int(8 / DT)):
        s.step(world, Controls6(), DT)
    inst = s.instruments
    assert inst is not None and abs(inst.vertical) < 0.3
    assert 25.0 < inst.radar < 45.0


# The spacewalk ---------------------------------------------------------------------------------------------------
def landed_world() -> tuple[SpaceWorld, SolSession]:
    world, s, up = moon_world()
    place(s, up, 5.0, -0.5)
    settle(world, s)
    assert s.landed is not None
    return world, s


def walk(world: SpaceWorld, s: SolSession, controls: EvaControls, seconds: float) -> list:
    out = []
    for _ in range(int(seconds / DT)):
        out += s.step(world, Controls6(), DT, controls)
    return out


def test_going_outside_needs_a_landed_ship() -> None:
    world, s, up = moon_world()
    place(s, up, 500.0)
    assert s.start_eva(world) != ""
    assert s.eva is None
    assert can_walk_on(BY_ID["jupiter"]) and can_walk_on(BY_ID["venus"]) and not can_walk_on(MOON)


def test_walking_and_loping_in_lunar_gravity() -> None:
    world, s = landed_world()
    assert s.start_eva(world) == ""
    eva = s.eva
    assert eva is not None and eva.grounded
    p0 = eva.pos
    walk(world, s, EvaControls(forward=1.0), 6.0)
    assert eva.speed == pytest.approx(WALK_SPEED, abs=0.1)
    walk(world, s, EvaControls(forward=1.0, lope=True), 6.0)
    assert WALK_SPEED * 1.3 < eva.distance_to(p0) / 12.0 < LOPE_SPEED
    assert len(s.footprints) > 6
    walk(world, s, EvaControls(), 4.0)
    assert eva.speed < 0.05 and eva.grounded


def test_a_jump_in_a_sixth_of_a_gee() -> None:
    world, s = landed_world()
    s.start_eva(world)
    eva = s.eva
    r0 = math.sqrt(sum(x * x for x in eva.pos))
    top, air = 0.0, 0
    for i in range(int(3 / DT)):
        s.step(world, Controls6(), DT, EvaControls(jump=i == 0))
        top = max(top, math.sqrt(sum(x * x for x in eva.pos)) - r0)
        air += not eva.grounded
    g = MOON.gm / MOON.radius ** 2
    assert top == pytest.approx(JUMP_SPEED ** 2 / (2 * g), rel=0.15)
    assert air * DT == pytest.approx(2 * JUMP_SPEED / g, rel=0.15)


def test_samples_go_to_the_hold_and_the_journal_on_boarding() -> None:
    world, s = landed_world()
    s.start_eva(world)
    eva = s.eva
    events = eva.take_sample()
    assert isinstance(events[0], SampleTaken)
    again = eva.take_sample()
    assert again[0].kind == "warning"  # too close to the first site
    walk(world, s, EvaControls(forward=1.0), SAMPLE_SPACING / WALK_SPEED + 3.0)
    assert isinstance(eva.take_sample()[0], SampleTaken)
    resources = [smp.resource for smp in eva.samples]
    assert s.board(world) != ""  # far from the ladder
    ship = s.ship_on_ground()
    eva.pos = tuple(ship[0][i] + ship[1][0][i] * 2.0 + ship[1][1][i] * (5.5 + BOARD_RANGE * 0.5) for i in range(3))
    eva.pos = tuple(x / math.sqrt(sum(y * y for y in eva.pos)) * eva.surface().radius(eva.pos) for x in eva.pos)
    held = {r: world.ship.cargo.items.get(r, 0) for r in resources}
    assert s.board(world) == ""
    assert s.eva is None
    for r in set(resources):
        assert world.ship.cargo.items.get(r, 0) == held[r] + resources.count(r)
    assert sum("SAMPLE" in e.name for e in world.journal.entries.values()) == 2


def test_the_suit_runs_out_and_recalls_the_walker() -> None:
    world, s = landed_world()
    s.start_eva(world)
    eva = s.eva
    eva.take_sample()
    eva.o2 = SUIT_O2 * 0.26
    alarms = [e for e in walk(world, s, EvaControls(), 2.0) if isinstance(e, SuitAlarm)]
    assert not alarms
    eva.o2 = SUIT_O2 * 0.25
    events = walk(world, s, EvaControls(), 0.5)
    assert any(isinstance(e, SuitAlarm) and e.level == "low" for e in events)
    eva.o2 = 0.01
    events = walk(world, s, EvaControls(), 0.5)
    assert any(isinstance(e, Recalled) for e in events)
    assert s.eva is None


def test_the_lamp_drains_the_battery() -> None:
    world, s = landed_world()
    s.start_eva(world)
    eva = s.eva
    p = eva.power
    walk(world, s, EvaControls(), 10.0)
    plain = p - eva.power
    assert eva.toggle_lamp() == ""
    p = eva.power
    walk(world, s, EvaControls(), 10.0)
    assert p - eva.power > plain * 1.4


def test_no_time_warp_on_foot() -> None:
    world, s = landed_world()
    s.start_eva(world)
    assert s.set_warp(3) != ""


def test_footprints_are_saved_and_capped() -> None:
    world, s = landed_world()
    s.start_eva(world)
    walk(world, s, EvaControls(forward=1.0), 8.0)
    data = s.to_dict()
    assert data["eva"] is not None and len(data["footprints"]) == len(s.footprints) > 4
    again = SolSession.from_dict(data)
    assert again.eva is not None and len(again.footprints) == len(s.footprints)
    assert again.eva.footprints is again.footprints
    assert math.dist(again.eva.pos, s.eva.pos) < 0.5
    eva = Eva("moon", s.eva.pos, s.eva.heading)
    for _ in range(MAX_FOOTPRINTS + 50):
        eva._print(1)
    assert len(eva.footprints) == MAX_FOOTPRINTS


# Dust --------------------------------------------------------------------------------------------------------------
def test_dust_flies_ballistic_arcs() -> None:
    g = MOON.gm / MOON.radius ** 2
    dust = Dust(seed=3)
    at = np.array([MOON.radius, 0.0, 0.0])
    dust.step_kick("moon", at, np.array([0.0, 1.0, 0.0]), 1.5, g)
    n = len(dust)
    assert n > 5
    life = dust.life.copy()
    v0 = dust.v.copy()
    up_speed = v0 @ dust.up
    assert np.allclose(life, 2.0 * up_speed / g + 0.05, rtol=1e-6)
    t = 0.0
    while len(dust):
        dust.step(1 / 120, g)
        t += 1 / 120
    assert t == pytest.approx(life.max(), abs=0.02)


def test_the_plume_raises_dust_only_near_the_ground() -> None:
    g = MOON.gm / MOON.radius ** 2
    dust = Dust()
    at = np.array([MOON.radius, 0.0, 0.0])
    dust.plume("moon", at, 80.0, 1.0, 0.1, g)
    assert len(dust) == 0
    dust.plume("moon", at, 8.0, 1.0, 0.1, g)
    assert len(dust) > 50
    horiz = np.linalg.norm(dust.v - np.outer(dust.v @ dust.up, dust.up), axis=1)
    assert np.median(horiz) > 20.0  # a fast, flat sheet
    assert np.all(dust.v @ dust.up < horiz * math.tan(math.radians(5.5)))
