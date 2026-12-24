"""Headless tests of the Sol scenes (frame.r is None): the flight, its HUD and map, and the hand-overs with
the galaxy's flight scene (the jump in and out, a tow after the ship is lost, loading a save made in Sol)."""

from __future__ import annotations

import pygame
import pytest

from starbound_remastered.core.app import App
from starbound_remastered.core.config import (
    DEFAULT_BINDINGS,
    NOT_IN_SOL,
    REBINDABLE_ACTIONS,
    SOL_ACTIONS,
    config_path,
    load_config,
)
from starbound_remastered.core.saves import AUTOSAVE
from starbound_remastered.platform import current as current_platform
from starbound_remastered.scenes.flight import FlightScene
from starbound_remastered.scenes.solflight import SolFlightScene
from starbound_remastered.scenes.solmap import SolMapScene
from starbound_remastered.sim.sol.flight import Controls6
from starbound_remastered.sim.world import SpaceWorld
from tests.conftest import key_event

DT = 1 / 60
SOL_DATE = 1798372800.0


@pytest.fixture
def app(tmp_path):
    config = load_config(config_path(tmp_path), current_platform())
    application = App(config, tmp_path, seed=1234, save_config_on_exit=False, sound=False, headless=True)
    application.init()
    yield application
    application.shutdown()


def sol_game(app: App) -> SolFlightScene:
    world = SpaceWorld(seed=1234)
    world.enter_sol(now=SOL_DATE)
    scene = SolFlightScene(app, world)
    app.start(scene)
    for _ in range(3):
        app.frame(DT)
    return scene


def press(app: App, key: int) -> None:
    app.handle_event(key_event(key, True))
    app.handle_event(key_event(key, False))
    app.scenes.apply_pending()


def key_of(app: App, action: str) -> int:
    return pygame.key.key_code(app.config.controls.bindings[action][0])


def test_sol_flight_runs_and_draws(app: App) -> None:
    scene = sol_game(app)
    held = key_of(app, "thrust")
    app.handle_event(key_event(held, True))
    for _ in range(30):
        app.frame(DT)
    app.handle_event(key_event(held, False))
    s = scene.world.sol
    _, vel = s.relative("earth")
    assert sum(v * v for v in vel) ** 0.5 > 1.0  # it burned (half a second at the main engine)
    assert scene._hud is not None  # the HUD drew every frame (headless: the canvas without the 3D view)
    assert "earth" in scene._hud.marker_positions  # the arrival faces the Earth


def test_actions_in_sol(app: App) -> None:
    scene = sol_game(app)
    s = scene.world.sol
    press(app, key_of(app, "target_next"))
    assert s.target != "earth"
    press(app, key_of(app, "hold_mode"))
    assert s.ship.hold == "prograde"
    press(app, key_of(app, "time_warp_up"))
    assert s.warp == 5
    press(app, key_of(app, "time_warp_down"))
    assert s.warp == 1
    press(app, key_of(app, "camera_view"))
    assert scene.camera.mode == "cockpit" and scene.cockpit
    press(app, key_of(app, "flight_assist"))
    assert not s.ship.assist


def test_map_targets_and_warps(app: App) -> None:
    scene = sol_game(app)
    press(app, key_of(app, "map"))
    top = app.scenes.top
    assert isinstance(top, SolMapScene)
    app.frame(DT)
    press(app, pygame.K_DOWN)
    assert scene.world.sol.target == "moon"
    top.handle_action("warp")
    app.scenes.apply_pending()
    assert app.scenes.top is scene
    assert scene.world.sol.trip is not None


def test_jump_home_hands_over_to_the_galaxy(app: App) -> None:
    scene = sol_game(app)
    world = scene.world
    press(app, key_of(app, "jump"))
    assert world.sol.jump_charge is not None
    for _ in range(int(9.5 / DT)):
        app.frame(DT)
        if world.sol is None:
            break
    app.scenes.apply_pending()
    assert world.sol is None
    assert isinstance(app.scenes.top, FlightScene) and app.scenes.top.world is world
    for _ in range(3):
        app.frame(DT)


def test_jump_to_sol_from_the_galaxy(app: App) -> None:
    from starbound_remastered.sim.navigation import JumpCompleted

    flight = FlightScene(app, 1234)
    app.start(flight)
    app.frame(DT)
    world = flight.world
    leg = world.sol_leg()
    world._perform_jump(leg)
    world.nav_events = [JumpCompleted(leg)]
    flight._nav_effects()
    app.scenes.apply_pending()
    assert isinstance(app.scenes.top, SolFlightScene)
    assert world.sol is not None


def test_lost_in_sol_is_towed_home(app: App) -> None:
    from starbound_remastered.scenes.rescue import RescueScene

    scene = sol_game(app)
    world = scene.world
    world.systems.damage(world.systems.hull.value + world.systems.shield.value + 5.0, "collision")
    app.frame(DT)
    app.scenes.apply_pending()
    assert isinstance(app.scenes.top, RescueScene)
    app.scenes.top.handle_action("ui_confirm")
    app.scenes.apply_pending()
    app.frame(DT)
    app.scenes.apply_pending()
    assert world.sol is None
    assert isinstance(app.scenes.top, FlightScene)


def test_title_starts_a_pilot_in_sol(app: App) -> None:
    from starbound_remastered.scenes.title import TitleScene

    title = TitleScene(app)
    app.start(title)
    app.frame(DT)
    item = next(i for i in title.build_items() if i.key == "sol")
    item.action()
    app.scenes.apply_pending()
    assert isinstance(app.scenes.top, SolFlightScene)
    app.frame(DT)


def test_loading_a_save_made_in_sol(app: App) -> None:
    from starbound_remastered.scenes.saves import start_loaded_game

    scene = sol_game(app)
    for _ in range(10):
        app.frame(DT)
    assert scene.autosave()
    assert start_loaded_game(app, AUTOSAVE) is None
    app.scenes.apply_pending()
    top = app.scenes.top
    assert isinstance(top, SolFlightScene) and top is not scene
    assert top.world.sol.t == pytest.approx(scene.world.sol.t)


def test_navmap_sets_the_sol_course(app: App) -> None:
    from starbound_remastered.scenes.navmap import NavMapScene

    flight = FlightScene(app, 1234)
    app.start(flight)
    app.frame(DT)
    app.scenes.push(NavMapScene(app, flight))
    app.scenes.apply_pending()
    press(app, pygame.K_g)
    assert flight.world.sol_course
    leg, _ = flight.world.jump_status()
    assert leg is not None and leg.kind == "intergalactic"
    press(app, pygame.K_g)
    assert not flight.world.sol_course


def test_sol_bindings() -> None:
    for action in SOL_ACTIONS:
        assert action in REBINDABLE_ACTIONS and DEFAULT_BINDINGS.get(action)
    from starbound_remastered.core.config import exclusive_group

    # Sol's keys are free in Sol, and the keys they share belong to galaxy-only actions.
    for action in SOL_ACTIONS:
        group = exclusive_group(action)
        for other in group:
            if other == action:
                continue
            shared = set(DEFAULT_BINDINGS[action]) & set(DEFAULT_BINDINGS.get(other, []))
            assert not shared, (action, other, shared)
    assert "mine" in NOT_IN_SOL


def test_controls_read_from_keys(app: App) -> None:
    scene = sol_game(app)
    for action, check in (("pitch_up", lambda c: c.pitch == 1.0), ("roll_right", lambda c: c.roll == 1.0),
                          ("strafe_up", lambda c: c.strafe[2] == 1.0), ("reverse", lambda c: c.throttle == -1.0)):
        code = key_of(app, action)
        app.handle_event(key_event(code, True))
        assert check(scene.read_controls()), action
        app.handle_event(key_event(code, False))
    assert scene.read_controls() == Controls6()


def test_spacewalk_keys(app: App) -> None:
    from tests.test_lunar import moon_world, place, settle

    world, s, up = moon_world()
    place(s, up, 5.0, -0.5)
    settle(world, s)
    assert s.landed is not None
    scene = SolFlightScene(app, world)
    app.start(scene)
    app.frame(DT)
    press(app, key_of(app, "eva"))
    assert s.eva is not None
    target = s.target
    press(app, key_of(app, "flashlight"))
    assert s.eva.lamp
    assert s.target == target  # the lamp's key also targets in flight: on foot it only lights the lamp
    press(app, key_of(app, "camera_view"))
    assert scene.eva_camera.helmet
    press(app, key_of(app, "interact"))  # at the ladder: boards
    assert s.eva is None
    press(app, key_of(app, "eva"))
    assert s.eva is not None
    from starbound_remastered.sim.sol.eva import EvaControls

    scene.read_eva_controls = lambda: EvaControls(forward=1.0)  # type: ignore[method-assign]
    for _ in range(int(10 / DT)):
        app.frame(DT)  # the walk, its HUD and its sounds run headless
    press(app, key_of(app, "interact"))  # away from the ladder: a sample
    assert len(s.eva.samples) == 1
    press(app, key_of(app, "landing_gear"))
    assert s.gear_down  # can't be stowed while standing on it
    press(app, key_of(app, "eva"))  # boarding needs the ladder
    assert s.eva is not None


def test_telescope_key_zooms_tracks_and_closes(app: App) -> None:
    scene = sol_game(app)
    assert "telescope" in SOL_ACTIONS and DEFAULT_BINDINGS["telescope"]
    press(app, key_of(app, "telescope"))
    tel = scene.telescope
    assert tel.active
    zoom = tel.magnification
    press(app, key_of(app, "time_warp_up"))
    assert tel.magnification > zoom
    # The catalogue key slews to an object and follows it.
    press(app, key_of(app, "target_next"))
    assert tel.tracking
    for _ in range(5):
        app.frame(DT)
    assert tel.identified is not None
    # The ship holds still while the telescope has the controls.
    assert scene.read_controls() == Controls6()
    press(app, key_of(app, "telescope"))
    assert not tel.active


def test_star_chart_sets_a_destination_and_engages_the_drive(app: App) -> None:
    scene = sol_game(app)
    s = scene.world.sol
    s.ship.pos = s.ship.prev_pos = (0.0, 0.0, 3.0e11)  # 2 AU above the ecliptic: weak gravity
    s.ship.vel = (0.0, 0.0, 0.0)
    s._prev_snap = None
    app.frame(DT)
    press(app, key_of(app, "map"))
    top = app.scenes.top
    assert isinstance(top, SolMapScene)
    top.handle_action("ui_right")
    assert top.tab == "stars"
    app.frame(DT)
    top.handle_action("ui_down")  # the nearest other system: Proxima
    top.handle_action("ui_confirm")
    assert s.destination == "proxima"
    top.handle_action("jump")
    app.scenes.apply_pending()
    assert app.scenes.top is scene
    assert s.voyage is not None and s.voyage.destination == "proxima"
