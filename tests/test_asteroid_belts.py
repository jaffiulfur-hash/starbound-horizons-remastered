"""Asteroid belts in six-axis space (SHR-020): the main belt and ε Eridani's belts at real density, the main
belt's four largest bodies, and the asteroid fields to fly into and mine."""

from __future__ import annotations

import math

import numpy as np
import pytest

from starbound_remastered.core.units import AU
from starbound_remastered.sim.snapshot import capture_world, restore_world
from starbound_remastered.sim.sol import belts, systems
from starbound_remastered.sim.sol.bodies import BY_ID, FIELDS
from starbound_remastered.sim.sol.flight import Controls6, from_axes
from starbound_remastered.sim.sol.session import exit_distance
from starbound_remastered.sim.world import SpaceWorld

DT = 1 / 60
DATE = 1798372800.0  # 2026-12-27 12:00 UTC
FIELD = "field-koronis"


def _sol() -> SpaceWorld:
    w = SpaceWorld(seed=4242)
    w.enter_sol(now=DATE)
    return w


def _beside_biggest_rock(w: SpaceWorld, gap: float, field_id: str = FIELD) -> tuple[int, np.ndarray]:
    s = w.sol
    rocks = belts.field_rocks(field_id)
    i = int(np.argmax(rocks.radii))
    rock = np.asarray(s.snapshot[field_id].pos) + rocks.offsets[i]
    pos = rock + np.array([0.0, 0.0, rocks.radii[i] + gap])
    s.ship.pos = s.ship.prev_pos = tuple(float(x) for x in pos)
    s.ship.vel = tuple(s.snapshot[field_id].vel)
    s.ship.q = from_axes((0.0, 0.0, -1.0), (1.0, 0.0, 0.0))  # nose down at the rock
    return i, rock


# The populations -------------------------------------------------------------------------------------------------
def test_the_main_belt_has_the_measured_numbers_and_the_kirkwood_gaps() -> None:
    b = belts.MAIN_BELT
    assert b.count_above(1.0) == pytest.approx(1.2e6)
    assert b.count_above(10.0) == pytest.approx(9500, rel=0.05)
    assert b.count_above(100.0) == pytest.approx(240, rel=0.1)
    profile = b.profile(np.array([2.45, 2.502, 2.56, 2.78, 2.825, 2.87]))
    assert profile[1] < 0.2 * min(profile[0], profile[2])  # the 3:1 gap
    assert profile[4] < 0.3 * min(profile[3], profile[5])  # the 5:2 gap


def test_the_belt_is_empty_to_the_eye_as_it_really_is() -> None:
    bodies = belts.BeltBodies()
    c = belts.census(bodies, belts.MAIN_BELT, (2.7 * AU, 0.0, 0.0), 0.0)
    assert c.population == "MAIN BELT" and 30 < c.count < 1000
    assert c.nearest_distance > 1.0e8  # the nearest body over 2 km is far beyond sight
    again = belts.census(belts.BeltBodies(), belts.MAIN_BELT, (2.7 * AU, 0.0, 0.0), 0.0)
    assert (again.count, again.nearest) == (c.count, c.nearest)  # generated, but always the same


def test_the_four_largest_asteroids_orbit_where_they_should() -> None:
    w = _sol()
    snap = w.sol.snapshot
    for k in ("ceres", "vesta", "pallas", "hygiea"):
        b = BY_ID[k]
        el = b.elements
        r = math.dist(snap[k].pos, snap["sun"].pos) / AU
        assert el.a_au * (1 - el.e) - 0.01 <= r <= el.a_au * (1 + el.e) + 0.01
        assert b.solid and not b.field
        assert belts.belt_at("sol", tuple(snap[k].pos[i] - snap["sun"].pos[i] for i in range(3))) is not None \
            or k == "pallas"  # Pallas's 35° orbit takes it far out of the belt's plane
    assert BY_ID["ceres"].kind == "dwarf planet" and BY_ID["vesta"].kind == "asteroid"
    assert BY_ID["ceres"].gravity == pytest.approx(0.28, rel=0.05)


def test_epsilon_eridani_has_its_two_belts_and_a_field_in_each() -> None:
    sys = systems.SYSTEMS["epsilon-eridani"]
    st = systems.states("epsilon-eridani", 0.0)
    star = st["epsilon-eridani"].pos
    found = {belts.belt_at("epsilon-eridani", tuple(st[f].pos[i] - star[i] for i in range(3))).name
             for f in ("field-eps-inner", "field-eps-outer")}
    assert found == {"INNER BELT", "OUTER RING"}
    assert {"field-eps-inner", "field-eps-outer"} <= set(sys.bodies)


# The fields ------------------------------------------------------------------------------------------------------
def test_fields_are_places_not_bodies() -> None:
    for f in FIELDS:
        assert f.field and not f.solid and not f.stellar and f.gm == 0.0
        assert exit_distance(f) == belts.FIELD_EXIT
    w = _sol()
    _beside_biggest_rock(w, 200.0)
    w.sol.step(w, Controls6(), DT)
    assert not BY_ID[w.sol.surface_body].field and not BY_ID[w.sol.reference].field
    assert w.sol.rock_field is not None and w.sol.rock_field.field_id == FIELD
    assert w.sol.census is not None and w.sol.census.population == "MAIN BELT"


def test_a_field_is_the_same_rocks_on_every_visit_and_they_never_overlap() -> None:
    a = belts.field_rocks(FIELD)
    belts.field_rocks.cache_clear()
    b = belts.field_rocks(FIELD)
    assert np.array_equal(a.offsets, b.offsets) and a.ids == b.ids
    assert len(a) == belts.FIELD_ROCKS
    assert np.linalg.norm(a.offsets, axis=1).max() <= belts.FIELD_EXTENT
    assert belts.ROCK_MIN <= a.radii.min() and a.radii.max() <= belts.ROCK_MAX
    d = np.linalg.norm(a.offsets[:, None, :] - a.offsets[None, :, :], axis=2)
    gaps = d - a.radii[:, None] - a.radii[None, :]
    np.fill_diagonal(gaps, np.inf)
    assert gaps.min() >= belts.ROCK_GAP - 1e-6


def test_the_warp_drive_drops_out_beside_a_field() -> None:
    w = _sol()
    s = w.sol
    s.target = FIELD
    for _ in range(600):  # turn onto the target and reach the warp drive's alignment
        if s.engage_warp(w) == "":
            break
        s.step(w, Controls6(), DT)
    for _ in range(60 * 120):
        s.step(w, Controls6(), DT)
        if s.trip is None:
            break
    assert s.trip is None
    d = math.dist(s.ship.pos, s.snapshot[FIELD].pos)
    assert d == pytest.approx(belts.FIELD_EXIT, rel=0.25)
    assert s.rock_field is not None


def test_the_ship_bounces_off_a_rock_and_a_hard_strike_hurts() -> None:
    w = _sol()
    s = w.sol
    i, rock = _beside_biggest_rock(w, 300.0)
    s.ship.vel = tuple(np.asarray(s.ship.vel) + np.array([0.0, 0.0, -20.0]))
    s.ship.assist = False
    shield, hull = w.systems.shield.value, w.systems.hull.value
    texts = []
    lowest = shield + hull
    for _ in range(60 * 25):
        texts += [e.text for e in s.step(w, Controls6(), DT)]
        lowest = min(lowest, w.systems.shield.value + w.systems.hull.value)
    rock_now = np.asarray(s.snapshot[FIELD].pos) + belts.field_rocks(FIELD).offsets[i]
    assert np.linalg.norm(np.asarray(s.ship.pos) - rock_now) > belts.field_rocks(FIELD).radii[i]  # never inside
    rel = np.asarray(s.ship.vel) - np.asarray(s.snapshot[FIELD].vel)
    assert rel[2] > 3.0  # bounced back up (restitution 0.3: about 6 m/s)
    assert any("STRUCK AN ASTEROID AT 20" in t for t in texts)
    assert lowest < shield + hull - 30.0  # (20 - 3) m/s over the rating: 42 points, the shield first


def test_the_laser_mines_a_rock_out_and_it_stays_gone_after_a_load() -> None:
    from starbound_remastered.sim.mining import AsteroidDepleted, OreExtracted

    w = _sol()
    s = w.sol
    rocks = belts.field_rocks(FIELD)
    i = int(np.argmin(np.abs(rocks.radii - 8.0)))  # a small rock: a few dozen units
    rock = np.asarray(s.snapshot[FIELD].pos) + rocks.offsets[i]
    s.ship.pos = s.ship.prev_pos = tuple(float(x) for x in rock + np.array([0.0, 0.0, rocks.radii[i] + 40.0]))
    s.ship.vel = tuple(s.snapshot[FIELD].vel)
    s.ship.q = from_axes((0.0, 0.0, -1.0), (1.0, 0.0, 0.0))
    held = sum(w.ship.cargo.items.values())
    got = []
    for _ in range(60 * 120):
        s.step(w, Controls6(mine=True), DT)
        got += s.mining_events
        if rocks.ids[i] in w.mining.destroyed:
            break
    assert rocks.ids[i] in w.mining.destroyed
    ore = [e for e in got if isinstance(e, OreExtracted) and e.stored]
    assert len(ore) == belts.composition(rocks, i).total
    assert sum(w.ship.cargo.items.values()) == held + len(ore)
    assert any(isinstance(e, AsteroidDepleted) for e in got)
    s.step(w, Controls6(), DT)
    assert rocks.ids[i] not in [rocks.ids[k] for k in s.rock_field.index]
    loaded = restore_world(capture_world(w))
    assert rocks.ids[i] in loaded.mining.destroyed


def test_the_laser_heats_up_and_cools_and_does_nothing_at_time_warp() -> None:
    w = _sol()
    s = w.sol
    _beside_biggest_rock(w, 60.0)
    for _ in range(60 * 3):
        s.step(w, Controls6(mine=True), DT)
    assert w.laser.heat > 20.0 and s.laser_rock >= 0
    for _ in range(60 * 6):
        s.step(w, Controls6(), DT)
    assert w.laser.heat < 5.0
    s.warp_index = 2
    s.step(w, Controls6(mine=True), DT)
    assert not w.laser.firing


def test_the_mining_key_does_not_clash_in_six_axis_flight() -> None:
    from starbound_remastered.core import config

    assert "sol_mine" in config.SOL_ACTIONS and "sol_mine" in config.REBINDABLE_ACTIONS
    taken = {k for a in config.exclusive_group("sol_mine") if a != "sol_mine"
             for k in config.DEFAULT_BINDINGS.get(a, [])}
    assert not set(config.DEFAULT_BINDINGS["sol_mine"]) & taken
