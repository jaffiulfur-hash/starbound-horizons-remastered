"""Photo mode, milestones and the paint shop, headless."""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

import pygame
import pytest

from starbound_remastered.content.milestones import MILESTONES
from starbound_remastered.content.paints import DEFAULT_PAINT, PAINTS, STARTING_PAINTS
from starbound_remastered.gfx import mathx, meshes
from starbound_remastered.scenes.photo import DISTANCE, PhotoScene
from starbound_remastered.sim.milestones import MEASURES, MilestoneLog, paint_source
from starbound_remastered.sim.snapshot import capture_world, restore_world
from starbound_remastered.sim.world import SpaceWorld
from tests.test_scenes_station import app, dock, frames, press, start_flight  # noqa: F401 - app is a fixture


@pytest.fixture(scope="module")
def world():
    return SpaceWorld(1234)


def test_every_milestone_can_be_measured_and_every_paint_can_be_had(world):
    assert len({m.id for m in MILESTONES}) == len(MILESTONES)
    for m in MILESTONES:
        assert m.goal > 0 and m.credits > 0 and MEASURES[m.measure](world) == 0
        assert not m.paint or m.paint in PAINTS
    assert {m.paint for m in MILESTONES if m.paint} | set(STARTING_PAINTS) == set(PAINTS)
    assert all((paint_source(p) is None) == (p in STARTING_PAINTS) for p in PAINTS)


def test_a_milestone_pays_once_and_unlocks_its_paint():
    w = SpaceWorld(1234)
    log = w.milestones
    assert log.check(w) == [] and not log.set_paint("midnight")
    log.kills = 30
    before = w.credits
    assert [m.id for m in log.check(w)] == ["kills_5", "kills_30"]
    assert w.credits == before + 4000
    assert log.check(w) == [] and w.credits == before + 4000
    assert log.set_paint("midnight") and log.paint == "midnight"


def test_milestones_and_paint_are_saved_and_older_saves_load():
    w = SpaceWorld(1234)
    w.milestones.kills = 31
    w.milestones.check(w)
    w.milestones.set_paint("midnight")
    w.mining.cut = 77
    data = json.loads(json.dumps(capture_world(w)))
    back = restore_world(data)
    assert back.milestones == w.milestones and back.mining.cut == 77
    del data["milestones"], data["mining"]["cut"]
    data["mining"]["mined"] = {"rock": 12}
    old = restore_world(data)
    assert old.milestones == MilestoneLog() and old.mining.cut == 12
    # A paint that is unknown, or not earned, falls back.
    assert MilestoneLog.from_dict({"paint": "laureate"}).paint == DEFAULT_PAINT
    assert MilestoneLog.from_dict({"done": {"gone": 1.0}, "paint": "x"}).done == {}


def test_ore_still_counts_after_its_rock_is_gone(world):
    w = SpaceWorld(1234)
    w.mining.cut, w.mining.mined = 500, {}
    assert "ore_500" in {m.id for m in w.milestones.check(w)}


def test_paint_changes_the_hull_and_nothing_else():
    plain, gold = meshes.player_ship(), meshes.player_ship(paint="laureate")
    assert len(plain.vertices) == len(gold.vertices) and plain.vertices != gold.vertices
    assert meshes.player_ship(paint=DEFAULT_PAINT).vertices == plain.vertices


def test_the_flight_announces_a_milestone(app):  # noqa: F811
    game = start_flight(app)
    said = []
    game.notify = lambda text, *a, **k: said.append(text)
    game.world.milestones.kills = 5
    game.rig_schedule()
    assert any("STEADY AIM" in s for s in said)
    said.clear()
    game.rig_schedule()
    assert said == []


def test_the_paint_shop_previews_and_refuses_locked_paint(app):  # noqa: F811
    from starbound_remastered.scenes.paint import PaintScene

    game, station = dock(app)
    station.index[0] = station.rows().index(("paint",))
    press(app, pygame.K_RETURN)
    shop = app.scenes.top
    assert isinstance(shop, PaintScene)
    press(app, pygame.K_DOWN)
    assert station.preview_paint == "glacier" and game.world.milestones.paint == DEFAULT_PAINT
    press(app, pygame.K_RETURN)
    assert game.world.milestones.paint == "glacier"
    shop.menu.select_key("midnight")
    press(app, pygame.K_RETURN)
    assert game.world.milestones.paint == "glacier" and station.preview_paint == "midnight"
    frames(app, 1)
    press(app, pygame.K_ESCAPE)
    assert app.scenes.top is station and station.preview_paint == ""


def test_photo_mode_opens_by_key_and_from_the_pause_menu(app):  # noqa: F811
    game = start_flight(app)
    frames(app, 2)
    press(app, pygame.K_F12)
    photo = app.scenes.top
    assert isinstance(photo, PhotoScene) and game.photo is photo
    steps = game.world.steps
    frames(app, 5)
    assert game.world.steps == steps  # the flight stands still
    press(app, pygame.K_ESCAPE)
    assert app.scenes.top is game and game.photo is None
    press(app, pygame.K_ESCAPE)
    pause = app.scenes.top
    pause.menu.select_key("photo")
    press(app, pygame.K_RETURN)
    assert isinstance(app.scenes.top, PhotoScene) and pause not in app.scenes.stack


def test_the_photo_camera_looks_at_the_ship_however_it_is_turned(app):  # noqa: F811
    game = start_flight(app)
    frames(app, 2)
    press(app, pygame.K_F12)
    photo = app.scenes.top
    base = game.camera.frame(0.4, (1280, 720))
    ship, _ = game.world.ship.interpolated(0.4)
    target = base.rel(ship.x, ship.y)
    for yaw, pitch, roll in ((0.0, 0.3, 0.0), (2.0, -1.2, 0.5), (-3.0, 1.5, -1.0)):
        photo.yaw, photo.pitch, photo.roll, photo.distance = yaw, pitch, roll, 40.0
        view = photo.view(base, 0.4)
        assert math.dist(view.eye, target) == pytest.approx(40.0)
        x, y, _, w = mathx.transform(view.view_proj, target)
        assert w > 0 and abs(x / w) < 1e-3 and abs(y / w) < 1e-3
    photo.handle_mouse(SimpleNamespace(type=pygame.MOUSEWHEEL, y=1))
    assert photo.distance < 40.0
    photo.distance = 1e9
    photo._limit()
    assert photo.distance == DISTANCE[1]


def test_a_photo_is_taken_without_the_interface(app):  # noqa: F811
    start_flight(app)
    frames(app, 2)
    press(app, pygame.K_F12)
    photo = app.scenes.top

    class Canvas:
        def __getattr__(self, name):
            raise AssertionError("the interface was drawn on the photo")

    window = SimpleNamespace(exposure=1.0, letterbox=False, capture_next=None)
    photo.exposure = 1.0
    press(app, pygame.K_SPACE)
    photo.render(SimpleNamespace(window=window, r=None, ui=Canvas()), 1.0)
    assert window.exposure == 2.0
    assert window.capture_next.parent == app.data_dir / "photos" and window.capture_next.suffix == ".png"
    assert photo.pending == window.capture_next
