"""Traffic at stations (``sim.traffic``): timetables from the seed and the clock, flight paths, goods, and what
happens when the player fires on a ship."""

from __future__ import annotations

import math

import pytest
from pygame.math import Vector2

from starbound_remastered.content.stations import STATION_KINDS
from starbound_remastered.gfx import meshes
from starbound_remastered.sim import traffic
from starbound_remastered.sim.scale import STATION_RADIUS
from starbound_remastered.sim.ship import ShipControls
from starbound_remastered.sim.station import DOCK_RANGE
from starbound_remastered.sim.world import SpaceWorld

SEED = 4242
DT = 1 / 60


def local_home(world):  # type: ignore[no-untyped-def]
    """The home system as the world has it now, with its position in local metres (``world.home``'s is galactic)."""
    return next(s for s in world.nearby_systems() if s.id == world.home.id)


def home(world):  # type: ignore[no-untyped-def]
    contents = world.system_contents(world.home)
    return local_home(world), world.home_station, tuple(s.name for s in contents.stations if s is not world.home_station)


def some_calls(world, count: int = 40):  # type: ignore[no-untyped-def]
    _, station, others = home(world)
    found = [traffic.call(world.seed, station, b, n, others) for b in range(traffic.berths(station))
             for n in range(count)]
    return [c for c in found if c is not None]


def test_a_call_is_the_same_whenever_it_is_asked_for() -> None:
    a, b = SpaceWorld(seed=SEED), SpaceWorld(seed=SEED)
    assert some_calls(a) == some_calls(b)
    assert some_calls(a) != some_calls(SpaceWorld(seed=SEED + 1))
    calls = some_calls(a)
    assert 0.6 * 40 < len(calls) / traffic.berths(a.home_station) <= 40  # most periods have a ship, not all
    assert {c.cls.id for c in calls} <= {m[0] for m in traffic.MIX[a.home_station.kind]}
    assert len({c.name for c in calls}) > 10


def test_every_station_kind_has_ships_and_berths() -> None:
    assert set(traffic.MIX) == set(STATION_KINDS) == set(traffic.BERTHS)
    for mix in traffic.MIX.values():
        assert all(cls in traffic.CLASSES for cls, _ in mix)


def test_calls_at_a_berth_never_overlap_and_keep_their_order() -> None:
    world = SpaceWorld(seed=SEED)
    _, station, others = home(world)
    for berth in range(traffic.berths(station)):
        calls = [c for n in range(-5, 60) if (c := traffic.call(world.seed, station, berth, n, others))]
        for c in calls:
            assert c.start < c.parked < c.leave < c.gone
            assert c.parked - c.start == pytest.approx(traffic.APPROACH_TIME)
            assert c.leave - c.parked >= traffic.TURN_TIME
        for first, second in zip(calls, calls[1:]):
            assert first.gone <= second.start
    for t in (0.0, 77.0, 1234.5, 99999.0):
        now = traffic.calls_at(world.seed, station, t, others)
        assert len({c.berth for c in now}) == len(now)
        assert all(c.start <= t < c.gone for c in now)


def test_berths_are_apart_and_clear_of_the_docking_range() -> None:
    world = SpaceWorld(seed=SEED)
    for system in world.nearby_systems():
        for station in world.system_contents(system).stations:
            spots = [traffic.berth_spot(station, b) for b in range(traffic.berths(station))]
            biggest = max(c.radius for c in traffic.CLASSES.values())
            for i, spot in enumerate(spots):
                assert spot.length() - biggest > STATION_RADIUS + DOCK_RANGE  # the player's own way in is free
                for other in spots[i + 1:]:
                    assert spot.distance_to(other) > 4 * biggest


def test_a_ship_flies_in_stops_turns_and_flies_out_without_a_jump() -> None:
    world = SpaceWorld(seed=SEED)
    for c in some_calls(world, 12):
        offset, vel, angle, phase = traffic.place(c, c.start)
        assert phase == "arriving" and offset.distance_to(c.spot) == pytest.approx(traffic.APPROACH_RANGE)
        assert vel.dot(c.dir_in) < -100  # coming in fast, towards the berth
        assert Vector2(math.cos(angle), math.sin(angle)).dot(c.dir_in) == pytest.approx(1.0)  # drive first
        offset, vel, _, phase = traffic.place(c, c.parked)
        assert phase == "berthed" and offset == c.spot and vel.length() == 0
        offset, vel, angle, _ = traffic.place(c, c.leave)
        assert offset == c.spot and vel.length() == pytest.approx(0.0)
        assert Vector2(math.cos(angle), math.sin(angle)).dot(c.dir_out) == pytest.approx(1.0)  # turned to leave
        offset, vel, _, phase = traffic.place(c, c.gone - 1e-6)
        assert phase == "leaving" and offset.distance_to(c.spot) == pytest.approx(traffic.APPROACH_RANGE, rel=1e-3)
        # No jumps, the velocity is the path's own slope, and it never comes nearer the station than its berth.
        t, last = c.start, traffic.place(c, c.start)
        while t < c.gone - 0.25:
            t += 0.25
            here = traffic.place(c, t)
            moved = here[0] - last[0]
            assert moved.length() <= max(here[1].length(), last[1].length()) * 0.25 + 1e-6
            assert abs((here[2] - last[2] + math.pi) % math.tau - math.pi) < 0.2
            assert here[0].length() >= c.spot.length() - 1e-6
            last = here


def test_a_ship_that_is_fired_on_leaves_at_once() -> None:
    world = SpaceWorld(seed=SEED)
    for c in some_calls(world, 6):
        for fled in (c.start + 20.0, c.parked + 5.0, c.leave + 3.0):
            assert traffic.gone_at(c, fled) <= max(c.gone, fled + traffic.DEPART_TIME)
            before = traffic.place(c, fled - 1e-4, fled)
            after = traffic.place(c, fled + 1e-4, fled)
            assert before[0].distance_to(after[0]) < 0.5  # it turns away from where it is
            end = traffic.place(c, traffic.gone_at(c, fled) - 1e-6, fled)
            assert end[3] == "leaving" and end[0].length() > 1000
        assert traffic.gone_at(c, c.parked + 5.0) == pytest.approx(c.parked + 5.0 + traffic.DEPART_TIME)


def fly_until(world, wanted, limit: float = 1500.0):  # type: ignore[no-untyped-def]
    """Step the world, parked beside its home station, until ``wanted(world)`` is true."""
    steps = 0
    while not wanted(world):
        world.step(ShipControls(), 0.5)
        world.ship.pos = world.home_station.position(local_home(world).pos, world.elapsed) + Vector2(0, 120)
        world.ship.vel = Vector2(world.home_station.velocity(world.elapsed))
        steps += 1
        assert steps * 0.5 < limit, "nothing happened"
    return world


def test_the_world_flies_the_ships_near_the_player_and_none_far_away() -> None:
    world = SpaceWorld(seed=SEED)
    world.story.enabled = False
    seen: set[str] = set()
    phases: set[str] = set()

    def enough(w) -> bool:  # type: ignore[no-untyped-def]
        for ship in w.traffic.ships:
            seen.add(ship.call.name)
            phases.add(ship.phase)
            centre = w.home_station.position(local_home(w).pos, w.elapsed)
            offset, _, _, _ = traffic.place(ship.call, w.elapsed)
            assert ship.pos.distance_to(centre + offset) < 1e-3  # where the timetable says, round the station
            assert ship.status
        return len(seen) >= 3 and phases == {"arriving", "berthed", "leaving"}

    fly_until(world, enough)
    world.ship.pos = world.home_station.position(local_home(world).pos, world.elapsed) + Vector2(traffic.NEAR * 3, 0)
    world.step(ShipControls(), DT)
    assert world.traffic.ships == []


def test_freighters_move_goods_at_markets_that_exist_and_make_none() -> None:
    world = SpaceWorld(seed=SEED)
    world.story.enabled = False
    station = world.home_station
    fly_until(world, lambda w: w.elapsed > 900)
    assert station.id not in world.economy.markets  # watching the traffic did not open the market
    assert not any(isinstance(e, (traffic.GoodsDelivered, traffic.GoodsLoaded)) for e in world.traffic_events)

    market = world.economy.market(station, world.home.galactic, STATION_KINDS[station.kind], world.elapsed)
    seen: list = []

    def traded(w) -> bool:  # type: ignore[no-untyped-def]
        if any(isinstance(e, traffic.GoodsDelivered) for e in w.traffic_events):
            seen.extend(w.traffic_events)
            return True
        w.before = {k: w.economy.stock(market, k, w.elapsed) for k in market.entries}
        return False

    fly_until(world, traded, limit=4000.0)
    delivery = next(e for e in seen if isinstance(e, traffic.GoodsDelivered))
    assert delivery.station_id == station.id and delivery.units > 0
    gained = world.economy.stock(market, delivery.resource, world.elapsed) - world.before[delivery.resource]
    assert gained == pytest.approx(delivery.units, abs=1.0)  # less the market's own drift over half a second


def test_firing_on_a_ship_stops_the_bolt_and_sends_it_away(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    world = SpaceWorld(seed=SEED)
    world.story.enabled = False
    fly_until(world, lambda w: any(s.phase == "berthed" and s.call.leave - w.elapsed > 60 for s in w.traffic.ships))
    target = next(s for s in world.traffic.ships if s.phase == "berthed")
    owner = world.civs.civilisations[0] if hasattr(world.civs, "civilisations") else next(iter(world.civs.by_id.values()))
    monkeypatch.setattr(type(world.civs), "owner_at", lambda self, x, y: owner)
    before = world.diplomacy.reputation.get(owner.id, 0.0)

    hit = world.traffic.hit_on_ray(target.pos + Vector2(-40, 0), Vector2(1, 0), 100.0, 1.0)
    assert hit is not None and hit[0] is target and hit[1] == pytest.approx(40 - target.call.cls.radius)
    assert world.traffic.hit_on_ray(target.pos + Vector2(-40, 60), Vector2(1, 0), 100.0, 1.0) is None
    first = world.traffic.shot(world, target, Vector2(target.pos))
    again = world.traffic.shot(world, target, Vector2(target.pos))
    assert first.civ_id == owner.id and first.changes[owner.id] == pytest.approx(-traffic.SHOT_REPUTATION)
    assert again.changes == {}  # one loss of standing per ship, however many bolts
    assert world.diplomacy.reputation[owner.id] == pytest.approx(before - traffic.SHOT_REPUTATION)

    key, fled = target.call.key, world.elapsed
    fly_until(world, lambda w: all(s.call.key != key for s in w.traffic.ships), limit=traffic.DEPART_TIME + 5)
    assert world.elapsed - fled == pytest.approx(traffic.DEPART_TIME, abs=1.5)
    assert not any(isinstance(e, traffic.GoodsLoaded) and e.ship == target.call.name for e in world.traffic_events)


@pytest.mark.parametrize("class_id", sorted(traffic.CLASSES))
def test_every_class_has_a_model(class_id: str) -> None:
    mesh = meshes.traffic_ship(class_id, 3)
    xs = [v[0] for v in mesh.positions] if hasattr(mesh, "positions") else None
    assert mesh.vertex_count > 50 if hasattr(mesh, "vertex_count") else mesh is not None
    if xs:
        assert 14 < max(xs) - min(xs) < 22  # about the hostile ships' 18 units, so ``radius / 6`` sizes it
    assert meshes.traffic_ship(class_id, 3 + len(meshes.TRAFFIC_LIVERIES)) is not None
