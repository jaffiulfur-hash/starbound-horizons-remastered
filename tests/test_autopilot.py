"""Mouse flight: the autopilot's orders (rules level) and the click/menu layer (headless)."""

from __future__ import annotations

import math

import pygame
import pytest
from pygame.math import Vector2

from starbound_remastered.sim.autopilot import (
    Autopilot,
    Order,
    TargetRef,
    avoid,
    obstacles_near,
    orders_for,
    resolve,
    steer,
)
from starbound_remastered.sim.ship import Ship
from starbound_remastered.sim.universe.starsystem import contents_of
from starbound_remastered.sim.ship import ShipControls
from starbound_remastered.sim.world import SpaceWorld

DT = 1 / 60


def run(world: SpaceWorld, ap: Autopilot, seconds: float) -> list:
    events = []
    for _ in range(int(seconds / DT)):
        world.step(ap.step(world, DT), DT)
        events += ap.take_events()
        if not ap.active:
            break
    return events


def park(world: SpaceWorld, pos: Vector2, vel: Vector2 | None = None) -> None:
    """Put the ship at ``pos`` moving with ``vel`` (at rest by default): real orbital speeds are kilometres a
    second, so a moved ship must not keep the velocity it had beside the station."""
    world.ship.pos.update(pos)
    world.ship.prev_pos.update(pos)
    world.ship.vel.update(vel if vel is not None else Vector2())


def nearest_field_rock(world: SpaceWorld):  # type: ignore[no-untyped-def]
    rocks = [r for s in world.nearby_sectors() for r in s.asteroids]
    return min(rocks, key=lambda r: r.pos.distance_to(world.ship.pos))


def system_with(world: SpaceWorld, need) -> tuple:  # type: ignore[no-untyped-def]
    for system in world.nearby_systems():
        if need(contents_of(system)):
            return system, contents_of(system)
    pytest.skip("no suitable system near the start")


def test_steer_turns_towards_and_thrusts_when_lined_up() -> None:
    ship = Ship()
    ship.angle = 0.0
    c = steer(ship, Vector2(0, 100), DT)  # wanted: +y, which is a clockwise (right) turn from +x
    assert c.rotate_right and not c.thrust
    ship.angle = math.pi / 2
    c = steer(ship, Vector2(0, 100), DT)
    assert c.thrust and not (c.rotate_left or c.rotate_right)


def test_steer_brakes_to_stop() -> None:
    ship = Ship()
    ship.vel.update(120, 0)
    c = steer(ship, Vector2(), DT)
    assert c.brake and not c.thrust


def test_mine_order_flies_in_cuts_and_finishes() -> None:
    world = SpaceWorld(seed=1234)
    rock = nearest_field_rock(world)
    park(world, rock.pos + Vector2(260, 140))
    before = world.ship.cargo.mass
    ap = Autopilot()
    ap.command(Order("mine", TargetRef("rock", rock.id, "rock")), world)
    events = run(world, ap, 120)
    assert world.ship.cargo.mass > before
    assert rock.id in world.mining.destroyed
    assert events and events[-1].kind == "done" and events[-1].good
    assert not world.laser.overheated


def test_mine_stops_when_hold_is_full() -> None:
    world = SpaceWorld(seed=1234)
    rock = nearest_field_rock(world)
    park(world, rock.pos + Vector2(120, 0))
    world.ship.cargo.capacity = world.ship.cargo.mass + 1e-9
    ap = Autopilot()
    ap.command(Order("mine", TargetRef("rock", rock.id, "rock")), world)
    events = run(world, ap, 5)
    assert events and "FULL" in events[-1].text and not ap.active


def test_mine_without_laser_is_refused() -> None:
    world = SpaceWorld(seed=1234)
    world.laser.installed = False
    rock = nearest_field_rock(world)
    ap = Autopilot()
    ap.command(Order("mine", TargetRef("rock", rock.id, "rock")), world)
    events = run(world, ap, 1)
    assert events[0].text == "NO MINING LASER FITTED"


def test_mine_a_moving_belt_rock() -> None:
    world = SpaceWorld(seed=1234)
    system, contents = system_with(world, lambda c: c.belts)
    rock = contents.belts[0].rocks[0]
    park(world, rock.position(system.pos, world.elapsed) + Vector2(300, 0), rock.velocity(world.elapsed))
    ap = Autopilot()
    ap.command(Order("mine", TargetRef("rock", rock.id, "belt rock")), world)
    run(world, ap, 90)
    assert rock.id in world.mining.destroyed


def test_land_and_dock_orders_end_in_position() -> None:
    world = SpaceWorld(seed=1234)
    system, contents = system_with(world, lambda c: c.stations and any(p.profile and p.profile.landable
                                                                     for p in c.planets))
    planet = next(p for p in contents.planets if p.profile and p.profile.landable)
    surface = planet.position(system.pos, world.elapsed) + Vector2(planet.radius + 900, 300)
    park(world, surface, planet.velocity(world.elapsed))
    ap = Autopilot()
    ap.command(Order("land", TargetRef("body", planet.id, planet.name, landable=True)), world)
    events = run(world, ap, 60)
    assert events[-1].kind == "land"
    station = contents.stations[0]
    park(world, station.position(system.pos, world.elapsed) + Vector2(-700, 400), station.velocity(world.elapsed))
    ap.command(Order("dock", TargetRef("body", station.id, station.name, station=True)), world)
    events = run(world, ap, 60)
    assert events[-1].kind == "dock"


def test_orbit_holds_the_distance() -> None:
    world = SpaceWorld(seed=1234)
    system, contents = system_with(world, lambda c: c.planets)
    planet = contents.planets[0]
    park(world, planet.position(system.pos, world.elapsed) + Vector2(planet.radius + 400, 0),
         planet.velocity(world.elapsed))
    ap = Autopilot()
    ref = TargetRef("body", planet.id, planet.name)
    ap.command(Order("orbit", ref, distance=60.0), world)
    run(world, ap, 30)
    gaps = []
    for _ in range(int(10 / DT)):
        world.step(ap.step(world, DT), DT)
        track = resolve(world, ref)
        gaps.append(world.ship.pos.distance_to(track.pos) - track.radius - world.ship.spec.radius)
    assert ap.active
    assert 25 < sum(gaps) / len(gaps) < 110


def test_stop_and_fly_in_direction() -> None:
    world = SpaceWorld(seed=1234)
    start = Vector2(world.ship.pos)
    for k in range(1, 40):  # somewhere with nothing in the way
        spot = start + Vector2(k * 1500.0, -k * 900.0)
        if not obstacles_near(world, spot, 1600.0):
            break
    park(world, spot)
    for _ in range(6):  # settle into the local frame, at rest in it
        world.step(ShipControls(), DT)
        world.ship.vel.update(world.ship.frame_vel)
    ap = Autopilot()
    ap.command(Order("align", direction=Vector2(1, 1)), world)
    run(world, ap, 6)
    v = world.ship.rel_vel
    assert v.length() > 150 and abs(math.atan2(v.y, v.x) - math.pi / 4) < 0.15
    ap.command(Order("stop"), world)
    events = run(world, ap, 6)
    assert world.ship.rel_speed < 1.0 and events[-1].text == "SHIP STOPPED"


def test_mine_through_a_crowded_field_without_collisions() -> None:
    world = SpaceWorld(seed=4242)
    first = nearest_field_rock(world)
    rocks = [r for s in world.nearby_sectors() for r in s.asteroids if r.parent == first.parent]
    rock = max(rocks, key=lambda r: r.radius)
    # In among the field's rocks.
    park(world, rock.pos + Vector2(0, 260))
    ap = Autopilot()
    ap.command(Order("mine", TargetRef("rock", rock.id, "rock")), world)
    for _ in range(int(12 / DT)):
        world.step(ap.step(world, DT), DT)
        if ap.phase == "cutting":
            break
    assert ap.phase == "cutting"
    assert world.collisions <= 2


def test_avoid_leaves_a_clear_path_alone() -> None:
    world = SpaceWorld(seed=1234)
    world.ship.pos.update(world.ship.pos + Vector2(30000, 30000))
    v = Vector2(100, 0)
    if not obstacles_near(world, world.ship.pos, 400):
        assert avoid(world, world.ship, v) == v


def test_orders_offered_per_target() -> None:
    assert orders_for(TargetRef("rock", "r"))[0] == "mine"
    assert orders_for(TargetRef("body", "s", station=True))[0] == "dock"
    assert orders_for(TargetRef("body", "p", landable=True))[0] == "land"
    assert "land" not in orders_for(TargetRef("body", "g"))
    assert orders_for(None) == ["align", "stop"]


# Flight scene --------------------------------------------------------------------------------------------------
@pytest.fixture
def flight(tmp_path):  # type: ignore[no-untyped-def]
    from starbound_remastered.core.app import App
    from starbound_remastered.core.config import Config
    from starbound_remastered.scenes.flight import FlightScene

    app = App(Config(), tmp_path / "data", sound=False, headless=True, legacy_dir=tmp_path / "legacy")
    app.init()
    app.start(FlightScene(app, 1234))
    app.scenes.apply_pending()
    yield app.scenes.top
    app.audio.shutdown()


def test_keys_take_manual_control(flight) -> None:  # type: ignore[no-untyped-def]
    from starbound_remastered.sim.ship import ShipControls

    flight.autopilot.command(Order("align", direction=Vector2(1, 0)), flight.world)
    flight.read_controls = lambda: ShipControls(thrust=True)
    flight.update(DT)
    assert not flight.autopilot.active


def test_right_click_menu_and_double_click(flight) -> None:  # type: ignore[no-untyped-def]
    from starbound_remastered.gfx.camera import FrameView

    flight.read_controls = lambda: __import__("starbound_remastered.sim.ship", fromlist=["x"]).ShipControls()
    flight.update(DT)
    flight.camera.set_viewport((1600, 900))
    view = flight.camera.frame(1.0, (1600, 900))
    flight.view = view
    assert isinstance(view, FrameView)
    # Empty space: right click gives "fly here" and "stop".
    flight.mouse.pick = lambda v, x, y: None  # type: ignore[method-assign]
    down = pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=3, pos=(1200, 700))
    up = pygame.event.Event(pygame.MOUSEBUTTONUP, button=3, pos=(1200, 700))
    flight.handle_mouse(down)
    flight.handle_mouse(up)
    assert flight.mouse.menu is not None and flight.mouse.menu.items == ["align", "stop"]
    flight.mouse.menu.rects = [pygame.Rect(1200, 700, 100, 20), pygame.Rect(1200, 720, 100, 20)]
    flight.handle_mouse(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(1210, 705)))
    assert flight.mouse.menu is None
    assert flight.autopilot.order is not None and flight.autopilot.order.kind == "align"
    # A drag turns the camera instead of clicking.
    yaw = flight.camera.target_yaw
    flight.handle_mouse(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(800, 450)))
    flight.handle_mouse(pygame.event.Event(pygame.MOUSEMOTION, pos=(900, 450), rel=(100, 0), buttons=(1, 0, 0)))
    flight.handle_mouse(pygame.event.Event(pygame.MOUSEBUTTONUP, button=1, pos=(900, 450)))
    assert flight.camera.target_yaw != yaw


def test_screen_to_plane_round_trip(flight) -> None:  # type: ignore[no-untyped-def]
    view = flight.camera.frame(1.0, (1600, 900))
    ship = flight.world.ship.pos
    target = (ship.x + 120.0, ship.y - 80.0)
    s = view.project_world(*target)
    back = view.screen_to_plane(s[0], s[1])
    assert back is not None and math.dist(back, target) < 0.5


def test_mouse_flight_draws_headless(flight) -> None:  # type: ignore[no-untyped-def]
    from starbound_remastered.ui.canvas import Canvas

    rock = nearest_field_rock(flight.world)
    flight.mouse.select(TargetRef("rock", rock.id, "rock"))
    flight.autopilot.command(Order("mine", TargetRef("rock", rock.id, "rock")), flight.world)
    view = flight.camera.frame(1.0, (1600, 900))
    canvas = Canvas(pygame.Surface((1600, 900), pygame.SRCALPHA))
    flight.mouse.open_menu(view, (800, 450))
    flight.mouse.draw(canvas, view, 1.0)
    assert flight.mouse._panel is not None and flight.mouse._buttons
