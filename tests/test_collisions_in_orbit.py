"""Collisions, bolts and the autopilot among things that move at orbital speed.

A ship in an asteroid field moves about 300 m a step along with the rocks. The collision sweep tested its path
against where the rocks ended the step, so it "hit" rocks it was safely ahead of: it was dragged back to them, or
held against nothing at full thrust, which looked like lag."""

from __future__ import annotations

import math

import pytest
from pygame.math import Vector2

from starbound_remastered.sim.autopilot import Autopilot, Order, TargetRef, resolve
from starbound_remastered.sim.combat import EnemyBolt
from starbound_remastered.sim.physics import sweep_circle
from starbound_remastered.sim.ship import ShipControls
from starbound_remastered.sim.survival import HullDamaged
from starbound_remastered.sim.universe.starsystem import contents_of
from starbound_remastered.sim.world import SpaceWorld

DT = 1 / 60


class Belt:
    """A ship matched with rock ``index`` of a belt, ``gap`` m clear of it on the side ``angle`` degrees from the
    way they orbit."""

    def __init__(self, index: int = 0, gap: float = 40.0, angle: float = 0.0) -> None:
        self.world = world = SpaceWorld(seed=2)
        world.combat.encounter_timer = 1e9
        self.system, self.belt = next((s, b) for s in world.nearby_systems() for b in contents_of(s).belts if b.rocks)
        self.rock = self.belt.rocks[index]
        self.out = self.rock.velocity(0.0).normalize().rotate(angle)
        ship = world.ship
        ship.pos.update(self.rock.position(self.system.pos, 0.0))
        world.rebase(force=True)  # the origin here first: from light-years away, floats only resolve metres
        ship.pos.update(self.rock.position(self.system.pos, 0.0)
                        + self.out * (self.rock.radius + ship.spec.radius + gap))
        ship.prev_pos.update(ship.pos)
        world.flown_pos = None
        world.streamer.set_focus(world.current_sector)
        ship.vel.update(self.rock.velocity(0.0))
        world.refresh_frame()

    @property
    def rel(self) -> Vector2:
        return self.world.ship.pos - self.rock.position(self.system.pos, self.world.elapsed)

    @property
    def gap(self) -> float:
        return self.rel.length() - self.rock.radius - self.world.ship.spec.radius


@pytest.mark.parametrize("angle", [0, 90, 180, 270])
def test_no_phantom_collision_with_a_rock_moving_alongside(angle: int) -> None:
    b = Belt(angle=angle)
    b.world.ship.assist = False
    b.world.ship.vel += b.out * 20.0  # drifting away from it
    before = b.rel
    for _ in range(60):
        assert not b.world.step(ShipControls(), DT)
        assert (b.rel - before).length() < 1.0  # never yanked
        before = b.rel
    assert b.gap == pytest.approx(60.0, abs=3.0)


def test_a_real_hit_bounces_once_without_a_jump() -> None:
    b = Belt()
    b.world.ship.assist = False
    b.world.ship.vel -= b.out * 40.0
    hits, before = [], b.rel
    for _ in range(90):
        hits += b.world.step(ShipControls(), DT)
        assert (b.rel - before).length() < 1.0
        assert b.gap > -0.01
        before = b.rel
    assert len(hits) == 1
    assert hits[0].impact_speed == pytest.approx(40.0, abs=0.5)
    assert (b.world.ship.vel - b.rock.velocity(b.world.elapsed)).dot(b.out) == pytest.approx(18.0, abs=1.0)


def test_leaning_on_a_rock_is_not_a_string_of_impacts() -> None:
    b = Belt(gap=1.0)
    ship = b.world.ship
    ship.angle = ship.prev_angle = math.atan2(-b.out.y, -b.out.x)
    hull = b.world.systems.hull.value
    hits = []
    for _ in range(120):
        hits += b.world.step(ShipControls(thrust=True), DT)
        assert b.gap > -0.01
    assert len(hits) <= 1
    assert b.world.systems.hull.value == hull


def test_sweep_circle() -> None:
    assert sweep_circle(Vector2(100, 0), Vector2(-200, 0), 10) == pytest.approx(0.45)
    assert sweep_circle(Vector2(100, 0), Vector2(-50, 0), 10) is None  # doesn't get there
    assert sweep_circle(Vector2(100, 20), Vector2(-200, 0), 10) is None  # passes by
    assert sweep_circle(Vector2(100, 0), Vector2(200, 0), 10) is None  # going away
    assert sweep_circle(Vector2(5, 0), Vector2(-1, 0), 10) is None  # already inside


def test_every_field_is_a_frame_of_reference() -> None:
    b = Belt(index=1, gap=300.0)  # a field without a depot
    ship = b.world.ship
    assert ship.frame_name and ship.rel_speed < 1.0
    ship.vel += b.out * 50.0
    ap = Autopilot()
    ap.command(Order("stop"), b.world)
    for _ in range(int(10 / DT)):
        b.world.step(ap.step(b.world, DT), DT)
    assert not ap.active  # stopped, in seconds
    assert (ship.vel - b.rock.velocity(b.world.elapsed)).length() < 2.0


def test_rescue_and_rebase_with_a_rock_in_the_beam() -> None:
    b = Belt()
    ship = b.world.ship
    ship.angle = ship.prev_angle = math.atan2(-b.out.y, -b.out.x)
    b.world.step(ShipControls(), DT)
    target = b.world.mining_target
    assert target is not None
    offset = target.pos - ship.pos
    b.world.rebase(force=True)
    assert (target.pos - ship.pos).distance_to(offset) < 1e-3
    b.world.rescue()  # crashed: the target's position is moved with the origin


@pytest.mark.parametrize("away", [False, True])
def test_enemy_bolts_hit_only_what_they_reach(away: bool) -> None:
    world = SpaceWorld(seed=2)
    world.combat.encounter_timer = 1e9
    ship = world.ship
    assert ship.frame_vel.length() > 5000.0
    along = ship.frame_vel.normalize()
    start = ship.pos + along * 30.0 if away else ship.pos + along * 150.0
    world.combat.bolts.append(EnemyBolt(start, ship.vel + along * (300.0 if away else -300.0), 5.0, "x"))
    hit = None
    for i in range(60):
        world.step(ShipControls(), DT)
        if any(isinstance(e, HullDamaged) for e in world.survival_events):
            hit = i
            break
    assert hit is None if away else hit is not None and 26 <= hit <= 31


@pytest.mark.parametrize("load", [0, 55])
@pytest.mark.parametrize("kind", ["approach", "orbit"])
def test_autopilot_holds_station_without_ramming_it(kind: str, load: int) -> None:
    """A full hold halves the brakes; the autopilot planned its stops as if empty."""
    world = SpaceWorld(seed=1234)
    world.combat.encounter_timer = 1e9
    ref = TargetRef("body", world.home_station.id, "station", station=True)
    ship = world.ship
    if load:
        ship.cargo.add("iron", load)
    track = resolve(world, ref)
    ship.pos.update(track.pos + (ship.pos - track.pos).normalize() * 2000.0)
    ship.vel.update(track.vel)
    world.flown_pos = None
    world.refresh_frame()
    ap = Autopilot()
    ap.command(Order(kind, ref), world)
    for _ in range(int(40 / DT)):
        assert not world.step(ap.step(world, DT), DT)
    track = resolve(world, ref)
    gap = ship.pos.distance_to(track.pos) - track.radius - ship.spec.radius
    assert gap == pytest.approx(22.0 if kind == "approach" else 45.0, abs=8.0)
    if kind == "approach":
        assert (ship.vel - track.vel).length() < 0.5  # settled, not hunting to and fro
