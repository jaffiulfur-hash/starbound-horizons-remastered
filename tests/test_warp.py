"""Warp drive: refusals, the order flow, the speed curve and the scene's handling."""

from __future__ import annotations

from pygame.math import Vector2

from starbound_remastered.sim import warp
from starbound_remastered.sim.autopilot import Autopilot, Order, TargetRef, orders_for, resolve
from starbound_remastered.sim.ship import ShipControls
from starbound_remastered.sim.world import SpaceWorld

DT = 1 / 60


def other_star(world: SpaceWorld):  # type: ignore[no-untyped-def]
    here = world.current_system()
    others = [s for s in world.nearby_systems() if here is None or s.id != here.id]
    return min(others, key=lambda s: s.pos.distance_to(world.ship.pos))


def fly(world: SpaceWorld, ap: Autopilot, seconds: float) -> list:
    events = []
    for _ in range(int(seconds / DT)):
        world.step(ap.step(world, DT), DT)
        events += ap.take_events()
        if not ap.active:
            break
    return events


def home_star(world: SpaceWorld):  # type: ignore[no-untyped-def]
    return next(s for s in world.nearby_systems() if s.id == world.home.id)


def test_warp_to_the_home_star_arrives_clear_of_its_heat() -> None:
    from starbound_remastered.sim.survival import star_standoff

    world = SpaceWorld(seed=1234)
    star = home_star(world)
    ref = TargetRef("star", star.id, star.name)
    assert orders_for(ref, world)[0] == "warp"
    fuel = world.systems.fuel.value
    ap = Autopilot()
    ap.command(Order("warp", ref), world)
    seen = set()
    for _ in range(int(40 / DT)):
        world.step(ap.step(world, DT), DT)
        seen.add(world.warp.phase)
        if not ap.active:
            break
    events = ap.take_events()
    assert events[-1].good and "ARRIVED" in events[-1].text
    assert {"spool", "warp"} <= seen
    track = resolve(world, ref)
    gap = world.ship.pos.distance_to(track.pos) - track.radius
    assert 0.9 * star_standoff(star.star) < gap < 1.1 * star_standoff(star.star)
    assert world.systems.hull.value == 100
    assert world.systems.fuel.value < fuel
    assert world.ship.rel_speed < world.ship.spec.max_speed


def test_another_star_is_too_far_to_warp() -> None:
    world = SpaceWorld(seed=1234)
    star = other_star(world)
    assert "warp" not in orders_for(TargetRef("star", star.id, star.name), world)
    assert "TOO FAR TO WARP" in warp.refusal(world, star.pos)


def test_warp_to_a_moving_station_drops_out_beside_it_in_its_frame() -> None:
    """The home station circles its planet at kilometres a second: the drive follows it and the ship drops
    out matching its velocity."""
    world = SpaceWorld(seed=1234)
    station = world.home_station
    ship = world.ship
    ship.pos.update(ship.pos + Vector2(4.0e8, 0))  # 400,000 km away, at rest in the system
    ship.prev_pos.update(ship.pos)
    ship.vel.update(0, 0)
    ref = TargetRef("body", station.id, station.name, station=True)
    ap = Autopilot()
    ap.command(Order("warp", ref), world)
    events: list = []
    for _ in range(int(60 / DT)):
        world.step(ap.step(world, DT), DT)
        events += ap.take_events()
        if any("WARP COMPLETE" in e.text for e in events):
            break
    assert events and events[-1].good and "DOCKING AT" in events[-1].text, [e.text for e in events]
    track = resolve(world, ref)
    assert world.ship.pos.distance_to(track.pos) - track.radius < 2 * warp.EXIT_GAP
    assert (world.ship.vel - track.vel).length() < 0.2 * ship.spec.max_speed
    # The easier rules (1.9.0): the autopilot carries on and brings the ship in to dock.
    assert ap.order is not None and ap.order.kind == "dock"
    for _ in range(int(240 / DT)):
        world.step(ap.step(world, DT), DT)
        events += ap.take_events()
        if any(e.kind == "dock" for e in events):
            break
    assert any(e.kind == "dock" for e in events), [e.text for e in events]
    assert world.check_docking().allowed


def test_warp_turns_the_ship_itself_and_needs_range() -> None:
    """The easier rules (1.9.0): no lining up first; the drive brings the nose round from a standstill."""
    import math

    world = SpaceWorld(seed=1234)
    ship = world.ship
    near = ship.pos + Vector2(200, 0)
    assert warp.refusal(world, near) == "TOO CLOSE TO WARP"
    assert "JUMP DRIVE" in warp.refusal(world, ship.pos + Vector2(warp.WARP_MAX + 100, 0))
    far = ship.pos + Vector2(3.0e5, 0)
    ship.vel.update(0, 0)
    ship.angle = math.pi  # facing away
    assert warp.start(world, far) == ""
    assert world.warp.phase == "spool"
    assert abs(ship.angle) < 1e-9


def test_hostiles_no_longer_disrupt_warp(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    world = SpaceWorld(seed=1234)
    enemy = type("E", (), {"hostile": True, "pos": world.ship.pos + Vector2(300, 0)})()
    monkeypatch.setattr(world.combat, "enemies", [enemy])
    assert warp.refusal(world, world.ship.pos + Vector2(3.0e5, 0)) == ""


def test_speed_curve_is_smooth_and_ends_at_the_destination() -> None:
    world = SpaceWorld(seed=1234)
    ship = world.ship
    ship.pos.update(ship.pos + Vector2(4.0e7, 4.0e7))  # clear of the station and its planet
    ship.prev_pos.update(ship.pos)
    dest = ship.pos + Vector2(5.0e8, 0)
    ship.angle = 0.0
    ship.vel.update(ship.spec.max_speed, 0)
    assert warp.start(world, dest) == ""
    speeds = []
    for _ in range(int(20 / DT)):
        world.step(ShipControls(), DT)
        if world.warp.in_warp:
            speeds.append(world.warp.speed)
            dest_g = world.origin.to_galactic((world.warp.end.x, world.warp.end.y, 0.0))
        if not world.warp.active and speeds:
            break
    assert world.ship_galactic.distance_to(dest_g) < 1e-3
    assert speeds[0] < 0.01 * max(speeds) and speeds[-1] < 0.01 * max(speeds)  # log-distance: slow at both ends
    jumps = [abs(b - a) for a, b in zip(speeds, speeds[1:])]
    assert max(jumps) < max(speeds) * 0.08  # no sudden lurches
    assert world.save_blocker() == ""


def test_saves_but_cannot_jump_in_warp() -> None:
    world = SpaceWorld(seed=1234)
    world.warp.phase = "warp"
    assert world.save_blocker() == ""  # the easier rules (1.9.0): the save is settled at the drop-out
    assert world.start_jump() == "CAN'T JUMP IN WARP"


def test_warp_key_without_target_explains(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from starbound_remastered.core.app import App
    from starbound_remastered.core.config import Config
    from starbound_remastered.scenes.flight import FlightScene

    app = App(Config(), tmp_path / "data", sound=False, headless=True, legacy_dir=tmp_path / "legacy")
    app.init()
    app.start(FlightScene(app, 1234))
    app.scenes.apply_pending()
    scene = app.scenes.top
    scene.handle_action("warp")
    assert "NOTHING TO WARP TO" in scene.notices[-1].text
    star = other_star(scene.world)
    scene.mouse.select(TargetRef("star", star.id, star.name))
    scene.handle_action("warp")
    assert scene.autopilot.order is not None and scene.autopilot.order.kind == "warp"
    app.audio.shutdown()
