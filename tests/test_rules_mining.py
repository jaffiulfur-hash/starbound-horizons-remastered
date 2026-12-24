"""SH-008 mining: cargo hold, compositions, the laser, extraction, depletion and fragments."""

import math

import pytest
from pygame.math import Vector2

from starbound_remastered.content.asteroids import ASTEROID_CLASS_LIST, ASTEROID_CLASSES
from starbound_remastered.content.resources import RESOURCES
from starbound_remastered.sim.cargo import Cargo
from starbound_remastered.sim.mining import (
    FRAGMENT_DESPAWN_DISTANCE,
    MAX_FRAGMENTS,
    AsteroidDepleted,
    CargoFull,
    Composition,
    LaserOverheated,
    MiningLaser,
    MiningState,
    MiningTarget,
    OreExtracted,
    base_yield,
    composition_for,
    ray_circle,
)
from starbound_remastered.sim.ship import ShipControls
from starbound_remastered.sim.universe import generate_sector
from starbound_remastered.sim.universe.starsystem import contents_of
from starbound_remastered.sim.world import SpaceWorld

DT = 1 / 60
MINE = ShipControls(mine=True)
IDLE = ShipControls()


# --- Cargo ----------------------------------------------------------------------------------------------


def test_cargo_capacity_by_mass():
    cargo = Cargo(capacity=10.0)
    assert cargo.add("iron", 4) == 4 and cargo.mass == pytest.approx(4.0)
    assert cargo.add("hydrogen", 100) == 20  # 0.3 t each: 6 t free
    assert cargo.free_mass < 0.3 and not cargo.can_fit("iron")
    assert cargo.add("platinum", 1) == 0
    assert cargo.remove("iron", 10) == 4 and "iron" not in cargo.items
    assert cargo.units("hydrogen") == 20 and cargo.fill == pytest.approx(0.6)
    assert cargo.total_value() == 20 * RESOURCES["hydrogen"].base_value
    with pytest.raises(ValueError):
        cargo.add("iron", -1)
    with pytest.raises(ValueError):
        cargo.remove("iron", -1)
    with pytest.raises(KeyError):
        cargo.add("unobtainium", 1)
    with pytest.raises(ValueError):
        Cargo(capacity=0)
    with pytest.raises(KeyError):
        Cargo(items={"nope": 1})


def test_every_resource_has_mass_and_classes_are_valid():
    assert all(r.mass > 0 for r in RESOURCES.values())
    for c in ASTEROID_CLASS_LIST:
        assert all(r in RESOURCES and w > 0 for r, w in c.resources) and c.richness > 0


# --- Compositions -------------------------------------------------------------------------------------------


def test_compositions_are_deterministic_and_follow_the_frost_line():
    assert composition_for(5, 12.0, 150) == composition_for(5, 12.0, 150)

    def classes(temperature):
        return [composition_for(seed, 9.0, temperature).asteroid_class for seed in range(400)]

    cold, hot = classes(None), classes(400)
    assert cold.count("icy") > 150
    assert "icy" not in hot
    assert set(cold) | set(hot) == set(ASTEROID_CLASSES)
    assert composition_for(1, 19.0, 250).total > composition_for(1, 5.0, 250).total
    assert base_yield(19) == round(19 * 19 * 0.12)


def test_resource_sequence_matches_the_class():
    comp = composition_for(77, 15.0, 250)
    picks = [comp.resource_at(77, i) for i in range(200)]
    assert set(picks) <= {r for r, _ in comp.resources}
    assert picks == [comp.resource_at(77, i) for i in range(200)]
    main = comp.main_resources(1)[0]
    assert picks.count(main) == max(picks.count(r) for r in set(picks))


def test_ray_circle():
    o, d = Vector2(0, 0), Vector2(1, 0)
    assert ray_circle(o, d, Vector2(10, 0), 2) == pytest.approx(8)
    assert ray_circle(o, d, Vector2(10, 3), 2) is None
    assert ray_circle(o, d, Vector2(-10, 0), 2) is None  # behind
    assert ray_circle(o, d, Vector2(1, 0), 2) == 0.0  # inside
    assert ray_circle(o, d, Vector2(10, 2), 2) == pytest.approx(10, abs=0.01)  # grazing


# --- Laser and extraction in the world ------------------------------------------------------------------


def field_rock(world, min_radius=0.0):
    rocks = [a for s in world.nearby_sectors() for a in s.asteroids if a.radius >= min_radius]
    assert rocks, "seed 1234 has asteroid fields near home"
    return min(rocks, key=lambda a: a.pos.distance_to(world.ship.pos))


def aim_at(world, rock, gap=8.0):
    # Move the floating origin to the rock first, so the offset below is exact however far away it lies.
    world.ship.pos.update(rock.pos)
    world.rebase(force=True)
    world.ship.pos.update(rock.pos + Vector2(-(rock.radius + gap + world.ship.spec.radius), 0))
    world.ship.prev_pos.update(world.ship.pos)
    world.ship.vel.update(0, 0)
    world.ship.angle = world.ship.prev_angle = 0.0


def run(world, controls, seconds):
    events = []
    for _ in range(round(seconds / DT)):
        world.step(controls, DT)
        events += world.mining_events
    return events


@pytest.fixture
def world():
    w = SpaceWorld(seed=1234, starter_kit=False)
    w.step(IDLE, DT)
    return w


def test_asteroid_ids_are_unique_and_stable(world):
    rock = field_rock(world)
    ids = [a.id for s in world.nearby_sectors() for a in s.asteroids]
    assert len(ids) == len(set(ids)) and all(ids)
    sector = next(s for s in world.nearby_sectors() if rock in s.asteroids)
    again = generate_sector(world.galaxy, sector.coord.x, sector.coord.y)
    assert [a.id for a in again.asteroids] == [a.id for a in sector.asteroids]


def test_targeting(world):
    rock = field_rock(world, 9)
    aim_at(world, rock)
    target = world.find_mining_target()
    assert target is not None and target.id == rock.id and target.kind == "field"
    assert target.distance == pytest.approx(8, abs=0.1)
    world.ship.angle = math.pi  # facing away
    assert world.find_mining_target() is None or world.find_mining_target().id != rock.id
    world.ship.angle = 0.0
    aim_at(world, rock, gap=world.laser.range + 30)
    assert world.find_mining_target() is None or world.find_mining_target().id != rock.id


def test_firing_extracts_ore_into_cargo_and_heats_the_laser(world):
    rock = field_rock(world, 9)
    aim_at(world, rock)
    events = run(world, MINE, 2.0)
    ore = [e for e in events if isinstance(e, OreExtracted)]
    assert len(ore) == pytest.approx(2.0 * world.laser.rate, abs=1)
    assert all(e.stored for e in ore)
    assert sum(world.ship.cargo.items.values()) == len(ore)
    assert world.mining.mined[rock.id] == len(ore)
    assert world.laser.heat == pytest.approx(2.0 * world.laser.heat_rate, abs=1)
    run(world, IDLE, 5.0)
    assert world.laser.heat == 0 and not world.laser.firing


def test_overheating_locks_the_laser_until_it_cools():
    w = SpaceWorld(seed=1234)
    events = run(w, MINE, 30.0)  # firing at nothing heats slowly
    assert any(isinstance(e, LaserOverheated) for e in events)
    w.laser.heat, w.laser.overheated = 100.0, True
    run(w, MINE, 0.5)
    assert w.laser.overheated and not w.laser.firing  # holding the trigger doesn't help
    run(w, IDLE, (100 - w.laser.resume_heat) / w.laser.cool_rate + 0.1)
    assert not w.laser.overheated
    run(w, MINE, 0.1)
    assert w.laser.firing


def test_depletion_breaks_big_asteroids_into_fragments(world):
    world.laser.heat_rate = 0.01  # keep cutting
    rock = field_rock(world, 12)
    aim_at(world, rock)
    total = composition_for(rock.seed, rock.radius, None).total
    events = run(world, MINE, total / world.laser.rate + 1.0)
    ore = [e for e in events if isinstance(e, OreExtracted)]
    depleted = [e for e in events if isinstance(e, AsteroidDepleted) and e.id == rock.id]
    assert len(depleted) == 1 and depleted[0].fragments in (2, 3)
    assert len([e for e in ore if e.position.distance_to(rock.pos) < rock.radius + 10]) >= total - 1
    assert world.mining.is_destroyed(rock.id) and rock.id not in world.mining.mined
    assert all(f.radius < rock.radius for f in world.mining.fragments)
    # The rock is gone from collisions and targeting, and stays gone if its sector is rebuilt.
    sector = next(s for s in world.nearby_sectors() if rock in s.asteroids)
    assert (rock.pos, rock.radius) not in sector.obstacles(skip=world.mining.destroyed)
    assert all(t != rock.id for t in [getattr(world.find_mining_target(), "id", None)])


def test_small_asteroids_shatter_without_fragments():
    state = MiningState()
    comp = Composition("silicate", ASTEROID_CLASSES["silicate"].resources, 3)
    target = MiningTarget("a", "field", Vector2(), Vector2(), 5.0, 1, comp, 0.0)
    assert state.break_apart(target) == 0 and state.fragments == []
    big = MiningTarget("b", "field", Vector2(), Vector2(3, 0), 19.0, 2, comp, 0.0)
    assert state.break_apart(big) == 3
    frag = state.fragments[0]
    assert frag.composition.total >= 1 and frag.id.startswith("b:f")
    fragment_target = MiningTarget(frag.id, "fragment", frag.pos, frag.vel, frag.radius, frag.seed, frag.composition, 0)
    assert state.break_apart(fragment_target) == 0 and len(state.fragments) == 2


def test_fragments_drift_slow_down_and_are_bounded():
    state = MiningState()
    comp = Composition("metallic", ASTEROID_CLASSES["metallic"].resources, 40)
    for i in range(30):
        state.break_apart(MiningTarget(f"r{i}", "belt", Vector2(), Vector2(10, 0), 19.0, i, comp, 0.0))
    assert len(state.fragments) == MAX_FRAGMENTS
    f = state.fragments[-1]
    start = Vector2(f.pos)
    for _ in range(600):
        state.step_fragments(DT, Vector2())
    assert f.pos != start
    assert f.vel.distance_to(Vector2(10, 0)) < 2.0  # settles to the parent's motion
    state.step_fragments(DT, Vector2(FRAGMENT_DESPAWN_DISTANCE * 3, 0))
    assert state.fragments == []


def test_full_hold_loses_ore_and_warns(world):
    rock = field_rock(world, 9)
    aim_at(world, rock)
    world.ship.cargo.add("uranium", 1000)
    events = run(world, MINE, 1.0)
    assert any(isinstance(e, CargoFull) for e in events)
    assert all(not e.stored for e in events if isinstance(e, OreExtracted))


def test_mining_belt_rocks():
    world = SpaceWorld(seed=1234, starter_kit=False)
    belt = contents_of(world.home).belts[0]
    rock = max(belt.rocks, key=lambda r: r.radius)
    world.ship.pos.update(rock.position(world.home_pos, world.elapsed))
    world.rebase(force=True)
    pos = rock.position(world.home_pos, world.elapsed)
    world.ship.pos.update(pos + Vector2(-(rock.radius + 14), 0))
    world.ship.vel.update(rock.velocity(world.elapsed))
    world.ship.angle = 0.0
    world.step(IDLE, DT)
    target = world.find_mining_target()
    assert target is not None and target.kind == "belt"
    run(world, MINE, 1.0)
    assert sum(world.ship.cargo.items.values()) >= 1


def test_laser_rejects_bad_specs():
    with pytest.raises(ValueError):
        MiningLaser(rate=0)
