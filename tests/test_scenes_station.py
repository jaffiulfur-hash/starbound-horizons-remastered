"""Docking, the station screen, the inventory overlay and the rescue screen, headless."""

import pygame
import pytest
from pygame.math import Vector2

from starbound_remastered.core.app import App
from starbound_remastered.core.config import Config
from starbound_remastered.platform.desktop import DesktopPlatform
from starbound_remastered.sim.missions import COURIER_ITEM
from starbound_remastered.sim.station import STARTING_CREDITS
from tests.conftest import key_event


@pytest.fixture
def app(tmp_path):
    from starbound_remastered.scenes.title import TitleScene

    application = App(Config(), tmp_path, seed=1234, sound=False, platform=DesktopPlatform({}, "linux"),
                      headless=True, save_config_on_exit=False)
    application.init()
    application.start(TitleScene(application))
    yield application
    application.shutdown()
    pygame.display.init()  # App.shutdown() calls pygame.quit(); keep the session usable


def press(application, key):
    application.handle_event(key_event(key, True))
    application.handle_event(key_event(key, False))
    application.scenes.apply_pending()


def frames(application, n):
    for _ in range(n):
        application.frame(1 / 60)


def start_flight(app):
    from starbound_remastered.scenes.flight import FlightScene

    press(app, pygame.K_RETURN)  # New Flight (Continue is disabled without saves)
    game = app.scenes.top
    assert isinstance(game, FlightScene)
    return game


def dock(app):
    from starbound_remastered.scenes.station import StationScene

    game = start_flight(app)
    frames(app, 1)
    press(app, pygame.K_e)
    frames(app, 60)
    screen = app.scenes.top
    assert isinstance(screen, StationScene)
    return game, screen


def test_dock_trade_and_undock_in_the_game(app):
    game, screen = dock(app)
    world = game.world
    assert app.saves.latest() is not None  # docking autosaves
    world.systems.fuel.value = 20
    press(app, pygame.K_RETURN)  # refuel
    assert world.systems.fuel.value == 100 and world.credits < STARTING_CREDITS
    assert "REFUEL" in screen.message
    for _ in range(4):
        press(app, pygame.K_RIGHT)
        frames(app, 1)  # every tab renders
    assert screen.tab == 4
    press(app, pygame.K_RETURN)  # accept the first mission
    assert len(world.missions.active) == 1
    press(app, pygame.K_i)
    assert app.scenes.top.name == "InventoryScene"
    frames(app, 2)
    press(app, pygame.K_ESCAPE)
    assert app.scenes.top is screen
    press(app, pygame.K_ESCAPE)  # undock
    frames(app, 60)
    assert app.scenes.top is game
    assert world.check_docking().allowed  # placed beside the station


def test_market_buy_sell_and_sell_all(app):
    game, screen = dock(app)
    world = game.world
    press(app, pygame.K_RIGHT)  # market
    rows = screen.rows()
    assert rows[0] == ("sell_all",) and len(rows) > 1
    press(app, pygame.K_DOWN)
    item_id = screen.selected()[1]
    before = world.credits
    press(app, pygame.K_RETURN)
    assert world.ship.cargo.units(item_id) == 1 and world.credits < before
    press(app, pygame.K_x)
    assert world.ship.cargo.units(item_id) == 0
    world.ship.cargo.add(item_id, 3)
    press(app, pygame.K_UP)
    before = world.credits
    press(app, pygame.K_RETURN)
    assert world.ship.cargo.units(item_id) == 0 and world.credits > before


def test_refused_trade_shows_an_error(app):
    game, screen = dock(app)
    game.world.credits = 0
    press(app, pygame.K_RIGHT)
    press(app, pygame.K_DOWN)
    press(app, pygame.K_RETURN)
    from starbound_remastered.ui.theme import UI

    assert screen.message_timer > 0 and screen.message_color == UI["danger"]
    assert game.world.credits == 0


def test_abandon_needs_a_second_press(app):
    game, screen = dock(app)
    world = game.world
    screen.tab = 4
    screen._clamp()
    press(app, pygame.K_RETURN)
    assert len(world.missions.active) == 1
    assert screen.selected()[0] == "active"
    press(app, pygame.K_x)
    assert len(world.missions.active) == 1 and "AGAIN" in screen.message
    press(app, pygame.K_x)
    assert len(world.missions.active) == 0 and screen.message == "MISSION ABANDONED"


def test_mouse_selects_tabs_and_rows(app):
    game, screen = dock(app)
    frames(app, 1)  # lays out the tabs and rows
    tab = screen._tab_rects[1]
    screen.handle_mouse(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=tab.center))
    assert screen.tab == 1
    frames(app, 1)
    i, rect = screen._row_rects[2]
    screen.handle_mouse(pygame.event.Event(pygame.MOUSEMOTION, pos=rect.center, rel=(0, 0), buttons=(0, 0, 0)))
    assert screen.index[1] == i


def test_inventory_fit_remove_and_jettison(app):
    from starbound_remastered.scenes.inventory import InventoryScene

    game = start_flight(app)
    world = game.world
    world.ship.cargo.add("iron", 4)
    press(app, pygame.K_i)
    screen = app.scenes.top
    assert isinstance(screen, InventoryScene) and screen.overlay
    frames(app, 1)
    stack = next(i for i, s in enumerate(screen.stacks) if s.item_id == "iron")
    screen.hold_index = stack
    press(app, pygame.K_x)
    assert world.ship.cargo.units("iron") == 4 and "AGAIN" in screen.message
    press(app, pygame.K_x)
    assert world.ship.cargo.units("iron") == 0 and "JETTISONED" in screen.message
    # Remove a fitted part to the hold, then fit it again.
    press(app, pygame.K_RIGHT)
    slot = next(i for i, s in enumerate(world.ship.loadout.slots) if s is not None)
    screen.slot_index = slot
    part = world.ship.loadout.slots[slot]
    press(app, pygame.K_RETURN)
    assert world.ship.loadout.slots[slot] is None and world.ship.cargo.units(part) == 1
    press(app, pygame.K_LEFT)
    screen.hold_index = next(i for i, s in enumerate(screen.stacks) if s.item_id == part)
    press(app, pygame.K_RETURN)
    assert world.ship.loadout.slots[slot] == part
    frames(app, 1)
    press(app, pygame.K_i)
    assert app.scenes.top is game


def test_mission_cargo_cannot_be_jettisoned(app):
    game = start_flight(app)
    game.world.ship.cargo.add(COURIER_ITEM, 2)
    press(app, pygame.K_i)
    screen = app.scenes.top
    screen.hold_index = next(i for i, s in enumerate(screen.stacks) if s.item_id == COURIER_ITEM)
    press(app, pygame.K_x)
    press(app, pygame.K_x)
    assert game.world.ship.cargo.units(COURIER_ITEM) == 2 and "CANNOT" in screen.message


def test_ship_loss_shows_the_rescue_screen(app):
    from starbound_remastered.scenes.rescue import RescueScene

    game = start_flight(app)
    world = game.world
    world.systems.hull.value, world.systems.shield.value = 0.01, 0
    world.ship.pos.update(world.home_pos + Vector2(world.home.star.radius + 5, 0))
    frames(app, 10)
    screen = app.scenes.top
    assert isinstance(screen, RescueScene) and screen.cause == "hull"
    press(app, pygame.K_ESCAPE)
    assert app.scenes.top is screen  # not optional
    frames(app, 1)
    press(app, pygame.K_RETURN)
    assert app.scenes.top is game and not world.systems.lost
    assert any("TOWED TO" in n.text for n in game.notices)
    frames(app, 1)


def test_stranded_pilot_may_decline_the_tug(app):
    from starbound_remastered.scenes.rescue import RescueScene

    game = start_flight(app)
    app.scenes.push(RescueScene(app, game, "stranded"))
    app.scenes.apply_pending()
    screen = app.scenes.top
    assert screen.optional
    frames(app, 1)
    press(app, pygame.K_ESCAPE)
    assert app.scenes.top is game
    with pytest.raises(ValueError):
        RescueScene(app, game, "boredom")


def test_rescue_button_click_calls_the_tug(app):
    from starbound_remastered.scenes.rescue import RescueScene

    game = start_flight(app)
    game.world.ship.cargo.add("iron", 5)
    app.scenes.push(RescueScene(app, game, "stranded"))
    app.scenes.apply_pending()
    screen = app.scenes.top
    assert screen.fee()[0] == 5
    frames(app, 1)
    screen.handle_mouse(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=screen._call_rect.center))
    app.scenes.apply_pending()
    assert app.scenes.top is game and game.world.ship.cargo.units("iron") == 0


def test_hangar_meshes_build():
    from starbound_remastered.gfx import hangar

    for build in (hangar.structure, hangar.trim, hangar.hazard):
        mesh = build()
        assert mesh.vertex_count > 0 and len(mesh.indices) % 3 == 0
        assert max(mesh.indices) < mesh.vertex_count
    view = hangar.HangarView("research").camera(10.0, (1920, 1080), 0.2)
    eye = view.eye
    assert abs(eye[0]) < hangar.HALF_LENGTH and abs(eye[2]) < hangar.HALF_WIDTH and 0 < eye[1] < hangar.HEIGHT
