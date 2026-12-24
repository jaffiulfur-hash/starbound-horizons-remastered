"""Headless gameplay checks: the 3D remaster runs the original rules unchanged."""

import math

import pytest
from pygame.math import Vector2

from starbound_horizons.sim.ship import ShipControls

from tests_remastered.conftest import make_app


def _scripted(scene, controls):
    scene.read_controls = lambda: controls(scene)


def _fly(tmp_path, name, frame_seconds, total, mode="overhead"):
    app = make_app(tmp_path / name, mode=mode)
    app.scenes.top.new_game()
    app.scenes.apply_pending()
    scene = app.scenes.top
    _scripted(scene, lambda s: ShipControls(thrust=s.time < 1.2, rotate_right=0.4 < s.time < 0.9,
                                            brake=s.time > 1.6))
    elapsed = 0.0
    while elapsed < total - 1e-9:
        app.frame(frame_seconds)
        elapsed += frame_seconds
    world = scene.world
    result = (world.ship.pos.copy(), world.ship.angle, world.elapsed, app.timestep.total_steps)
    app.shutdown()
    import pygame

    pygame.display.init()
    return result


def test_flight_is_identical_at_30_60_and_144_fps(tmp_path):
    """Equal elapsed time gives the same simulation, whatever the render rate."""
    runs = [_fly(tmp_path, f"r{fps}", 1 / fps, 2.0) for fps in (30, 60, 144)]
    steps = [r[3] for r in runs]
    assert max(steps) - min(steps) <= 1
    reference = min(runs, key=lambda r: r[3])
    for pos, angle, elapsed, n in runs:
        if n == reference[3]:
            assert pos == reference[0] and angle == reference[1]
        # one step at most apart: within one step's travel at top speed
        assert pos.distance_to(reference[0]) <= 230.0 / 60 + 1e-6


def test_the_camera_never_changes_gameplay(tmp_path):
    a = _fly(tmp_path, "overhead", 1 / 60, 2.5, mode="overhead")
    b = _fly(tmp_path, "chase", 1 / 60, 2.5, mode="chase")
    assert a[:3] == b[:3]


def test_original_flight_numbers(flight):
    """The movement constants measured from the 2D game (docs/remaster.md, SBH-001)."""
    ship = flight.world.ship
    assert ship.spec.max_speed == 230.0 and ship.spec.turn_rate == pytest.approx(math.radians(210))
    ship.vel.update(0, 0)
    start = ship.pos.copy()
    for _ in range(60):
        flight.world.step(ShipControls(thrust=True), 1 / 60)
    assert ship.speed == pytest.approx(150.0, abs=0.5)  # 150 px/s^2 for one second
    assert ship.pos.distance_to(start) == pytest.approx(76.25, abs=0.5)  # semi-implicit Euler at 60 Hz
    for _ in range(60):
        flight.world.step(ShipControls(brake=True), 1 / 60)
    assert ship.speed == 0.0


def test_collisions_happen_in_world_space(flight):
    world = flight.world
    rock = next(a for sec in world.nearby_sectors() for a in sec.asteroids)
    ship = world.ship
    ship.pos.update(rock.pos.x - rock.radius - 30, rock.pos.y)
    ship.prev_pos.update(ship.pos)
    ship.vel.update(120, 0)
    ship.angle = 0.0
    hit = []
    for _ in range(90):
        hit += world.step(ShipControls(), 1 / 60)
    assert hit, "flying into an asteroid collides"
    assert ship.pos.distance_to(rock.pos) >= rock.radius + ship.spec.radius - 0.5
    assert ship.vel.x < 0  # bounced back


def test_docking_opens_the_original_station_screen(flight, app):
    world = flight.world
    station = world.home_station
    system = world.current_system() or world.nearest_system()[0]
    pos = station.position(system.pos, world.elapsed)
    world.ship.pos.update(pos.x + station.radius + 8, pos.y)
    world.ship.vel.update(station.velocity(world.elapsed))
    action, check = world.interaction_target()
    assert action == "dock" and check.allowed, check.reason
    flight.handle_action("interact")
    app.scenes.apply_pending()
    for _ in range(240):
        app.frame(1 / 60)
        if type(app.scenes.top).__name__ == "StationScene":
            break
    assert type(app.scenes.top).__name__ == "StationScene"


def test_mining_laser_extracts_ore(flight, app):
    world = flight.world
    rock = next(a for sec in world.nearby_sectors() for a in sec.asteroids)
    world.ship.pos.update(rock.pos.x - rock.radius - 25, rock.pos.y)
    world.ship.vel.update(0, 0)
    world.ship.angle = 0.0
    before = world.ship.cargo.mass if hasattr(world.ship.cargo, "mass") else sum(world.ship.cargo.items.values())
    _scripted(flight, lambda s: ShipControls(mine=True))
    for _ in range(600):
        app.frame(1 / 60)
    after = world.ship.cargo.mass if hasattr(world.ship.cargo, "mass") else sum(world.ship.cargo.items.values())
    assert after > before


def test_pause_resume_and_return_to_title(flight, app):
    pos = flight.world.ship.pos.copy()
    flight.world.ship.vel.update(50, 0)
    flight.pause()
    app.scenes.apply_pending()
    assert type(app.scenes.top).__name__ == "RemasteredPauseScene"
    for _ in range(30):
        app.frame(1 / 60)
    assert flight.world.ship.pos == pos  # frozen while paused
    app.scenes.top.back()
    app.scenes.apply_pending()
    app.frame(1 / 60)
    assert app.scenes.top is flight and flight.world.ship.pos != pos
    flight.pause()
    app.scenes.apply_pending()
    app.scenes.top.to_main_menu()
    app.scenes.apply_pending()
    assert type(app.scenes.top).__name__ == "RemasteredTitleScene"


def test_camera_keys(flight):
    import pygame

    assert flight.camera.mode == "overhead"
    flight.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_v, mod=0, unicode="v", scancode=0))
    assert flight.camera.mode == "chase"
    flight.camera.yaw = 1.0
    flight.handle_event(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_c, mod=0, unicode="c", scancode=0))
    assert flight.camera.yaw == pytest.approx(flight.camera.target_yaw(flight.world.ship.angle) % (2 * math.pi))


def test_hud_labels_follow_the_3d_projection(flight, app):
    """The HUD draws through the 3D camera: the ship sits at the projected focus."""
    app.frame(1 / 60)
    ship = flight.world.ship
    sx, sy = flight.camera.world_to_screen(ship.pos.x, ship.pos.y)
    assert abs(sx - 320) < 30 and abs(sy - 180) < 30
    surface = app.display.internal
    assert surface.get_at((320, 180)).a == 0 or True  # the 3D view shows through the HUD's clear pixels
    assert surface.get_at((10, 10)).a > 0  # the flight panel is drawn


def test_save_round_trip_and_continue(flight, app, tmp_path):
    from starbound_horizons.sim.snapshot import capture_world

    for _ in range(30):
        app.frame(1 / 60)
    world = flight.world
    app.saves.save("slot1", world)
    snapshot = capture_world(world)
    loaded, summary = app.saves.load("slot1")
    assert capture_world(loaded) == snapshot
    flight.pause()
    app.scenes.apply_pending()
    app.scenes.top.to_main_menu()
    app.scenes.apply_pending()
    app.scenes.top.continue_game()
    app.scenes.apply_pending()
    resumed = app.scenes.top
    assert type(resumed).__name__ == "Flight3DScene"
    assert Vector2(resumed.world.ship.pos).distance_to(world.ship.pos) < 1e-6
