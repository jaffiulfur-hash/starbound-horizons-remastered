"""Headless tests for the navigation map, journal and comms scenes (frame.r is None)."""

from __future__ import annotations

import math

import pygame
import pytest
from pygame.math import Vector2

from starbound_remastered.content.civilisations import temperament
from starbound_remastered.core.app import App
from starbound_remastered.core.config import config_path, load_config
from starbound_remastered.platform import current as current_platform
from starbound_remastered.scenes.comms import ALIEN_SCRIPT, CommsScene, alien_text
from starbound_remastered.scenes.flight import FlightScene
from starbound_remastered.scenes.journal import PAGES, JournalScene
from starbound_remastered.scenes.navmap import LEVELS, NavMapScene
from starbound_remastered.sim.civilisations import ALIEN_GLYPH_BASE
from starbound_remastered.sim.navigation import SECTOR_SIZE
from starbound_remastered.sim.universe.generator import sector_of
from tests.conftest import key_event

DT = 1 / 60


@pytest.fixture
def app(tmp_path):
    config = load_config(config_path(tmp_path), current_platform())
    application = App(config, tmp_path, seed=1234, save_config_on_exit=False, sound=False, headless=True)
    application.init()
    yield application
    application.shutdown()


@pytest.fixture
def game(app):
    scene = FlightScene(app, 1234)
    app.start(scene)
    for _ in range(3):
        app.frame(DT)
    return scene


def press(app: App, key: int) -> None:
    app.handle_event(key_event(key, True))
    app.handle_event(key_event(key, False))
    app.scenes.apply_pending()


def mouse(app: App, kind: int, **fields) -> None:  # type: ignore[no-untyped-def]
    app.handle_event(pygame.event.Event(kind, **fields))
    app.scenes.apply_pending()


def move_into(world, civ):  # type: ignore[no-untyped-def]
    """Put the ship at rest in the middle of the nearest sector ``civ`` owns."""
    s = sector_of(world.home.galactic.x, world.home.galactic.y)
    sx, sy = s.x, s.y
    target = min(((x, y) for x in range(sx - 25, sx + 26) for y in range(sy - 25, sy + 26)
                  if world.civs.owner_of_sector(x, y) is civ), key=lambda c: math.dist(c, (sx, sy)))
    world.relocate(Vector2((target[0] + 0.5) * SECTOR_SIZE, (target[1] + 0.5) * SECTOR_SIZE))
    world.ship.vel.update(0, 0)
    world.streamer.set_focus(world.current_sector)


# Navigation map ------------------------------------------------------------------------------------------
def test_navmap_route_zoom_and_system_view(app, game):
    world = game.world
    press(app, pygame.K_m)
    scene = app.scenes.top
    assert isinstance(scene, NavMapScene)
    home = world.home
    # Enter on the home star: the destination.
    scene.cursor.update(home.pos.x / SECTOR_SIZE, home.pos.y / SECTOR_SIZE)
    press(app, pygame.K_RETURN)
    assert [w.id for w in world.nav.route] == [home.id]
    assert scene.status.startswith("DESTINATION")
    # Space on empty space: a map point.
    scene.cursor.update(home.pos.x / SECTOR_SIZE + 9.5, home.pos.y / SECTOR_SIZE + 9.5)
    press(app, pygame.K_SPACE)
    assert world.nav.route[-1].kind == "point" and len(world.nav.route) == 2
    app.frame(DT)  # draws the route
    press(app, pygame.K_BACKSPACE)
    assert len(world.nav.route) == 1
    # Every zoom level renders.
    for _ in range(len(LEVELS)):
        press(app, pygame.K_x)
        app.frame(DT)
    assert scene.level == 0
    for _ in range(len(LEVELS)):
        press(app, pygame.K_z)
        app.frame(DT)
    assert scene.level == len(LEVELS) - 1
    # The mouse wheel zooms too.
    mouse(app, pygame.MOUSEWHEEL, x=0, y=-1, flipped=False)
    assert scene.level == len(LEVELS) - 2
    # The system view: pick a world and add it.
    press(app, pygame.K_f)
    scene.cursor.update(home.pos.x / SECTOR_SIZE, home.pos.y / SECTOR_SIZE)
    press(app, pygame.K_TAB)
    assert scene.system is not None and scene.system.id == home.id
    app.frame(DT)
    press(app, pygame.K_DOWN)
    press(app, pygame.K_SPACE)
    assert world.nav.route[-1].kind == "world"
    for _ in range(5):
        app.frame(DT)
    assert scene._body_screens  # labels projected the bodies
    press(app, pygame.K_TAB)
    assert scene.system is None
    press(app, pygame.K_c)
    assert world.nav.route == [] and scene.status == "ROUTE CLEARED"
    press(app, pygame.K_BACKSPACE)
    assert scene.status == "THE ROUTE IS EMPTY"
    press(app, pygame.K_m)
    assert app.scenes.top is game


def test_navmap_cursor_moves_relative_to_the_camera(app, game):
    press(app, pygame.K_m)
    scene = app.scenes.top
    before = Vector2(scene.cursor)
    app.handle_event(key_event(pygame.K_RIGHT, True))
    for _ in range(30):
        app.frame(DT)
    app.handle_event(key_event(pygame.K_RIGHT, False))
    assert scene.cursor.x > before.x and abs(scene.cursor.y - before.y) < 1e-6
    # Turn the view half round: right now moves the other way.
    for _ in range(8):  # eight eighth-turns: half round
        press(app, pygame.K_q)
    for _ in range(120):
        app.frame(DT)
    before = Vector2(scene.cursor)
    app.handle_event(key_event(pygame.K_RIGHT, True))
    for _ in range(30):
        app.frame(DT)
    app.handle_event(key_event(pygame.K_RIGHT, False))
    assert scene.cursor.x < before.x
    # Tilt stays within limits.
    for _ in range(30):
        press(app, pygame.K_r)
    assert scene.camera.pitch_goal <= scene.camera.max_pitch


def test_navmap_mouse_click_selects_a_star_and_drag_rotates(app, game):
    world = game.world
    press(app, pygame.K_m)
    scene = app.scenes.top
    scene.camera.snap()
    app.frame(DT)
    home = world.home
    p = scene.view.project((home.pos.x / SECTOR_SIZE, 0.0, home.pos.y / SECTOR_SIZE))
    assert p is not None
    scene.cursor.update(scene.cursor.x + 3, scene.cursor.y + 3)
    mouse(app, pygame.MOUSEBUTTONDOWN, pos=(round(p[0]) + 3, round(p[1]) - 2), button=1)
    mouse(app, pygame.MOUSEBUTTONUP, pos=(round(p[0]) + 3, round(p[1]) - 2), button=1)
    assert scene.cursor == Vector2(home.pos.x / SECTOR_SIZE, home.pos.y / SECTOR_SIZE)
    picked = scene.picked_system()
    assert picked is not None and picked.id == home.id
    yaw = scene.camera.yaw_goal
    mouse(app, pygame.MOUSEBUTTONDOWN, pos=(500, 400), button=1)
    mouse(app, pygame.MOUSEMOTION, pos=(560, 400), rel=(60, 0), buttons=(1, 0, 0))
    mouse(app, pygame.MOUSEBUTTONUP, pos=(560, 400), button=1)
    assert scene.camera.yaw_goal != yaw
    assert scene.cursor == Vector2(home.pos.x / SECTOR_SIZE, home.pos.y / SECTOR_SIZE)  # a drag is not a click


def test_navmap_chart_builds(app, game):
    press(app, pygame.K_m)
    scene = app.scenes.top
    for _ in range(600):
        if scene.chart.done:
            break
        scene.update(DT)
    assert scene.chart.done and scene.chart.puffs


# Journal -------------------------------------------------------------------------------------------------
def test_journal_pages_and_close(app, game):
    world = game.world
    press(app, pygame.K_j)
    scene = app.scenes.top
    assert isinstance(scene, JournalScene)
    for page in range(len(PAGES)):
        assert scene.page == page
        app.frame(DT)
        if PAGES[page] == "system":
            rows = scene.rows()
            assert len(rows) == len(world.journal.by_category("system"))
            if rows:
                assert "worth" in rows[0][2][-1][0].lower() or "sold" in rows[0][2][-1][0].lower()
        press(app, pygame.K_RIGHT)
    assert scene.page == 0
    press(app, pygame.K_LEFT)
    assert scene.page == len(PAGES) - 1
    # Clicking a tab selects it.
    app.frame(DT)
    page, rect = scene._tab_rects[1]
    mouse(app, pygame.MOUSEBUTTONDOWN, pos=rect.center, button=1)
    assert scene.page == page == 1
    press(app, pygame.K_j)
    assert app.scenes.top is game


# Comms ---------------------------------------------------------------------------------------------------
def test_alien_script_is_drawable():
    garbled = chr(ALIEN_GLYPH_BASE) + chr(ALIEN_GLYPH_BASE + 15) + " ok"
    out = alien_text(garbled)
    assert out[0] in ALIEN_SCRIPT and out[1] in ALIEN_SCRIPT and out.endswith(" ok")


def test_first_contact_talk_and_contacts(app, game):
    world = game.world
    press(app, pygame.K_h)
    assert "NO CIVILISATIONS" in game._notice[0]
    civ = world.civs.civs[0]
    move_into(world, civ)
    game.camera.snap_to(world.ship.pos.x, world.ship.pos.y)
    for _ in range(3):
        app.frame(DT)
    screen = app.scenes.top
    assert isinstance(screen, CommsScene) and screen.mode == "first_contact" and screen.civ is civ
    app.frame(DT)
    press(app, pygame.K_ESCAPE)  # stay silent
    assert app.scenes.top is game and civ.id in world.diplomacy.contacted
    mood = temperament(civ.temperament)
    assert world.diplomacy.standing(civ.id) == mood.base_reputation + mood.contact["silence"]
    press(app, pygame.K_h)
    screen = app.scenes.top
    assert isinstance(screen, CommsScene) and screen.mode == "talk"
    press(app, pygame.K_RETURN)  # greet
    for _ in range(3):
        app.frame(DT)
    assert screen.transcript[-1][0] == "them" or any(s == "them" for s, _, _ in screen.transcript[1:])
    # Clicking an option says it (the first click finishes their line).
    app.frame(DT)
    i, rect = screen._option_rects[0]
    n = len(screen.transcript)
    for _ in range(2):
        mouse(app, pygame.MOUSEBUTTONDOWN, pos=rect.center, button=1)
    assert len(screen.transcript) > n
    press(app, pygame.K_h)
    assert app.scenes.top is game
    world.ship.pos.update(world.home.pos + Vector2(0, -300))  # back home: unclaimed
    world.ship.prev_pos.update(world.ship.pos)
    for _ in range(2):
        app.frame(DT)
    press(app, pygame.K_h)
    screen = app.scenes.top
    assert isinstance(screen, CommsScene) and screen.mode == "contacts" and screen.civ is civ
    app.frame(DT)
    assert screen._contact_rects
    press(app, pygame.K_ESCAPE)
    assert app.scenes.top is game


def test_first_contact_answer_in_peace(app, game):
    world = game.world
    civ = world.civs.civs[0]
    screen = CommsScene(app, game, "first_contact", civ)
    app.scenes.push(screen)
    app.scenes.apply_pending()
    world.pending_contact = civ.id
    screen.typed = 1e9
    press(app, pygame.K_RETURN)  # "answer in peace"
    assert screen.answered and civ.id in world.diplomacy.contacted
    assert screen.options() == [("close", "CLOSE CHANNEL")]
    app.frame(DT)
    screen.typed = 1e9
    press(app, pygame.K_RETURN)
    assert app.scenes.top is game


def test_bad_mode_is_rejected(app, game):
    with pytest.raises(ValueError):
        CommsScene(app, game, "gossip")


def test_navmap_ignores_typed_text(app, game):
    """Typing on the star map sends TEXTINPUT events too; they used to crash it (no ``key``)."""
    press(app, pygame.K_m)
    assert isinstance(app.scenes.top, NavMapScene)
    mouse(app, pygame.TEXTINPUT, text="w")
    app.frame(DT)
    assert isinstance(app.scenes.top, NavMapScene)


def test_a_charted_star_is_drawn_from_its_systems_seed(game):
    """The map's summaries carry no seed: the picked star's look comes from the system itself, as in flight."""
    from starbound_remastered.scenes.navmap import star_seed
    from starbound_remastered.sim.navigation import SystemSummary

    nav, home = game.world.nav, game.world.home
    summary = SystemSummary(home.id, home.name, home.pos.x, home.pos.y, home.star.star_class)
    assert not hasattr(summary, "seed") and star_seed(nav, summary) == home.seed
    lost = SystemSummary("g9:0:0:s0", "Elsewhere", 0.0, 0.0, "G")  # not in this galaxy: still a stable seed
    assert star_seed(nav, lost) == star_seed(nav, lost) > 0
