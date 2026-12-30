"""Headless tests of the save/load/import, settings, controls and credits screens."""

from __future__ import annotations

from pathlib import Path

import pygame
import pytest

from conftest import key_event
from starbound_remastered.core.app import App, Frame
from starbound_remastered.core.config import ACTION_LABELS, Config, DEFAULT_BINDINGS, load_config, config_path
from starbound_remastered.core.saves import SaveManager
from starbound_remastered.sim.world import SpaceWorld


@pytest.fixture
def app(tmp_path: Path) -> App:
    a = App(Config(), tmp_path / "data", sound=False, headless=True, legacy_dir=tmp_path / "legacy")
    a.init()
    yield a
    a.audio.shutdown()


def settle(app: App) -> None:
    app.scenes.apply_pending()


def act(app: App, *actions: str) -> None:
    for action in actions:
        app.scenes.handle_action(action)
        settle(app)


def draw(app: App, frames: int = 2) -> None:
    for _ in range(frames):
        app.scenes.update(1 / 60)
        app.window.begin_frame()
        app.canvas.bind(app.window.ui_surface)
        app.scenes.render(Frame(None, app.canvas, app.window, app.time), 1.0)


def title(app: App):  # type: ignore[no-untyped-def]
    from starbound_remastered.scenes.title import TitleScene

    app.start(TitleScene(app))
    return app.scenes.top


def choose(app: App, key: str) -> None:
    """Select the top scene's menu item ``key`` and press Enter."""
    app.scenes.top.menu.select_key(key)
    act(app, "ui_confirm")


# Title screen entries ------------------------------------------------------------------------------------------
def test_every_title_entry_opens_its_screen(app: App) -> None:
    from starbound_remastered.scenes.info import ControlsScene, CreditsScene
    from starbound_remastered.scenes.saves import ImportSavesScene, SaveSlotScene
    from starbound_remastered.scenes.settings import SettingsScene

    title(app)
    for key, kind in (("load", SaveSlotScene), ("import", ImportSavesScene), ("settings", SettingsScene),
                      ("controls", ControlsScene), ("credits", CreditsScene)):
        choose(app, key)
        assert isinstance(app.scenes.top, kind), key
        assert not app.scenes.top.overlay
        draw(app)
        act(app, "ui_back")
        if isinstance(app.scenes.top, SettingsScene):
            act(app, "ui_back")
        assert type(app.scenes.top).__name__ == "TitleScene", key


def test_continue_loads_the_latest_save(app: App) -> None:
    from starbound_remastered.scenes.flight import FlightScene

    app.saves.save("slot2", SpaceWorld(seed=77))
    scene = title(app)
    scene.refresh_items()
    choose(app, "continue")
    top = app.scenes.top
    assert isinstance(top, FlightScene) and top.world.seed == 77
    assert len(app.scenes) == 1
    assert "LOADED SLOT 2" in top.notices[-1].text
    draw(app)


# Saving and loading ------------------------------------------------------------------------------------------------
def test_load_screen_loads_and_reports_errors(app: App) -> None:
    from starbound_remastered.scenes.flight import FlightScene
    from starbound_remastered.scenes.saves import SaveSlotScene, start_loaded_game

    assert start_loaded_game(app, "slot1") == "Slot 1 is empty"
    app.saves.save("slot3", SpaceWorld(seed=5))
    app.saves.path("slot1").parent.mkdir(parents=True, exist_ok=True)
    app.saves.path("slot1").write_text("junk", encoding="utf-8")
    title(app)
    app.scenes.push(SaveSlotScene(app, "load"))
    settle(app)
    scene = app.scenes.top
    assert scene.describe("slot1") == "Damaged"
    assert scene.describe("slot2") == "Empty"
    draw(app)
    choose(app, "slot2")
    assert app.scenes.top is scene and "empty" in scene._toast[0]
    choose(app, "slot1")
    assert app.scenes.top is scene and "damaged" in scene._toast[0].lower()
    choose(app, "slot3")
    assert isinstance(app.scenes.top, FlightScene) and app.scenes.top.world.seed == 5


def test_save_screen_writes_and_confirms_overwrites(app: App) -> None:
    from starbound_remastered.scenes.flight import FlightScene
    from starbound_remastered.scenes.pause import PauseScene
    from starbound_remastered.scenes.saves import SaveSlotScene

    app.start(FlightScene(app, 3))
    game = app.scenes.top
    game.world.credits = 4321
    app.scenes.push(PauseScene(app, game))
    settle(app)
    # PauseScene's Save item tests `save_blocker() is None`, but it returns "" when saving is allowed,
    # so the item is always disabled (reported); open the screen the way that item does.
    app.scenes.top.save_game()
    settle(app)
    scene = app.scenes.top
    assert isinstance(scene, SaveSlotScene) and scene.overlay and scene.mode == "save"
    assert [i.key for i in scene.menu.items] == ["slot1", "slot2", "slot3", "back"]
    choose(app, "slot1")
    assert app.saves.summary("slot1").credits == 4321
    game.world.credits = 1
    choose(app, "slot1")  # occupied: asks first
    assert scene.confirm == "slot1" and scene.describe("slot1").startswith("Press Enter again")
    assert app.saves.summary("slot1").credits == 4321
    draw(app)
    act(app, "ui_down", "ui_up")  # moving away cancels the question
    assert scene.confirm is None
    act(app, "ui_confirm", "ui_confirm")
    assert app.saves.summary("slot1").credits == 1
    assert app.saves.backup_path("slot1").exists()


def test_save_blocked_during_combat(app: App, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    from starbound_remastered.scenes.saves import SaveSlotScene

    world = SpaceWorld(seed=4)
    monkeypatch.setattr(world, "save_blocker", lambda: "CAN'T SAVE DURING COMBAT")
    app.start(SaveSlotScene(app, "save", world))
    choose(app, "slot1")
    assert app.saves.summary("slot1") is None
    assert app.scenes.top._toast[0] == "Can't save during combat"


def test_load_from_pause_is_an_overlay(app: App) -> None:
    from starbound_remastered.scenes.flight import FlightScene
    from starbound_remastered.scenes.saves import SaveSlotScene

    app.start(FlightScene(app, 3))
    app.scenes.push(SaveSlotScene(app, "load"))
    settle(app)
    assert app.scenes.top.overlay
    draw(app)


# Importing ---------------------------------------------------------------------------------------------------------
def _make_legacy(root: Path) -> None:
    legacy = SaveManager(root / "saves")
    legacy.save("slot1", SpaceWorld(seed=101))
    legacy.save("autosave", SpaceWorld(seed=202))
    (root / "saves" / "slot2.json").write_text("{", encoding="utf-8")


def test_import_screen_copies_into_a_free_slot(app: App, tmp_path: Path) -> None:
    from starbound_remastered.scenes.saves import ImportSavesScene

    _make_legacy(tmp_path / "legacy")
    before = {p.name: p.read_bytes() for p in (tmp_path / "legacy" / "saves").iterdir()}
    app.saves.save("slot1", SpaceWorld(seed=9))  # a collision: slot1 is taken here
    title(app)
    choose(app, "import")
    scene = app.scenes.top
    assert isinstance(scene, ImportSavesScene)
    assert [i.key for i in scene.menu.items] == ["slot1", "slot2", "autosave", "back"]
    draw(app)
    choose(app, "slot2")  # damaged: refused
    assert scene.source is None and "can't be imported" in scene._toast[0]
    choose(app, "slot1")
    assert scene.source is not None and scene.menu.current.key == "slot2"  # the free slot is suggested
    draw(app)
    act(app, "ui_confirm")
    assert scene.source is None and scene.imported == [("slot1", "slot2")]
    assert app.saves.summary("slot2").seed == 101
    assert app.saves.summary("slot1").seed == 9
    draw(app)
    # The autosave into the occupied slot1: a second Enter overwrites.
    choose(app, "autosave")
    scene.menu.select_key("slot1")
    act(app, "ui_confirm")
    assert scene.confirm == "slot1" and app.saves.summary("slot1").seed == 9
    act(app, "ui_confirm")
    assert app.saves.summary("slot1").seed == 202
    after = {p.name: p.read_bytes() for p in (tmp_path / "legacy" / "saves").iterdir()}
    assert after == before
    act(app, "ui_back")
    assert type(app.scenes.top).__name__ == "TitleScene"
    assert app.scenes.top.menu.items[0].is_enabled  # Continue now available


def test_import_cancel_and_empty_legacy(app: App) -> None:
    from starbound_remastered.scenes.saves import ImportSavesScene

    title(app)
    choose(app, "import")
    scene = app.scenes.top
    assert isinstance(scene, ImportSavesScene) and [i.key for i in scene.menu.items] == ["back"]
    assert "No saves" in scene.empty_message()
    draw(app)


def test_import_with_every_slot_taken_asks(app: App, tmp_path: Path) -> None:
    from starbound_remastered.scenes.saves import ImportSavesScene

    _make_legacy(tmp_path / "legacy")
    for slot in ("slot1", "slot2", "slot3"):
        app.saves.save(slot, SpaceWorld(seed=1))
    app.start(ImportSavesScene(app))
    scene = app.scenes.top
    choose(app, "slot1")
    assert scene.source is not None and "Every slot" in scene._toast[0]
    act(app, "ui_back")
    assert scene.source is None and app.scenes.top is scene


# Settings ------------------------------------------------------------------------------------------------------------------
def settings(app: App, in_game: bool = False):  # type: ignore[no-untyped-def]
    from starbound_remastered.scenes.settings import SettingsScene

    app.start(SettingsScene(app, in_game=in_game))
    return app.scenes.top


def open_section(scene, key: str) -> None:  # type: ignore[no-untyped-def]
    scene.menu.select_key(key)
    scene.handle_action("ui_confirm")
    assert scene.focus == "items" and scene.section == key


def adjust(scene, key: str, *actions: str) -> None:  # type: ignore[no-untyped-def]
    scene.items.select_key(key)
    for a in actions:
        scene.handle_action(a)


def test_settings_graphics_and_display(app: App, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    calls = []
    original = app.graphics_changed
    monkeypatch.setattr(app, "graphics_changed", lambda: (calls.append(1), original()))
    scene = settings(app)
    d = app.config.display
    open_section(scene, "display")
    adjust(scene, "resolution", "ui_right")
    assert (d.width, d.height) == (1920, 1080) and app.window.size == (1920, 1080)
    adjust(scene, "fps_cap", "ui_right")
    assert d.fps_cap == 165
    adjust(scene, "ui_scale", "ui_right")
    assert d.ui_scale == pytest.approx(1.05) and app.canvas.ui_scale == pytest.approx(1.05)
    adjust(scene, "show_fps", "ui_right")
    assert app.show_debug and d.show_fps
    adjust(scene, "fullscreen", "ui_confirm")
    assert d.fullscreen
    # In fullscreen, Resolution picks the resolution the game draws at (stretched to the screen).
    screen = scene.screen_size()
    assert "native" in scene.resolution_label() and d.fullscreen_height == 0
    adjust(scene, "resolution", "ui_left")
    if screen[1] > 720:
        assert 0 < d.fullscreen_height < screen[1] and "native" not in scene.resolution_label()
        adjust(scene, "resolution", "ui_right")
    assert d.fullscreen_height == 0
    adjust(scene, "vsync", "ui_left")
    assert not d.vsync
    draw(app)
    scene.handle_action("ui_back")
    assert scene.focus == "sections"
    open_section(scene, "graphics")
    adjust(scene, "msaa", "ui_right")
    assert d.msaa == 8
    adjust(scene, "render_scale", "ui_left", "ui_left")
    assert d.render_scale == pytest.approx(0.9)
    adjust(scene, "quality", "ui_right")
    assert d.quality == "ultra"
    adjust(scene, "fov", "ui_right")
    assert d.fov == pytest.approx(64.0)
    adjust(scene, "bloom_strength", "ui_right")
    assert d.bloom_strength == pytest.approx(0.7)
    adjust(scene, "bloom", "ui_right")
    assert not d.bloom
    assert not next(i for i in scene.items.items if i.key == "bloom_strength").is_enabled
    adjust(scene, "camera_shake", "ui_right")
    assert not d.camera_shake
    assert calls
    draw(app)


def test_settings_audio_gameplay_defaults_and_save(app: App) -> None:
    scene = settings(app)
    a, g = app.config.audio, app.config.gameplay
    open_section(scene, "audio")
    adjust(scene, "music_volume", "ui_left", "ui_left")
    assert a.music_volume == pytest.approx(0.4)
    adjust(scene, "master_volume", "ui_right", "ui_right", "ui_right")
    assert a.master_volume == pytest.approx(1.0)
    adjust(scene, "ambience_volume", "ui_left")
    adjust(scene, "ui_volume", "ui_left", "ui_left", "ui_left")
    assert a.ambience_volume == pytest.approx(0.7) and a.ui_volume == pytest.approx(0.5)
    assert a.sfx_volume == pytest.approx(0.8)  # each has its own setting
    scene.handle_action("ui_back")
    open_section(scene, "gameplay")
    adjust(scene, "camera_lookahead", "ui_right")
    assert not g.camera_lookahead
    scene.handle_action("ui_back")
    app.config.display.msaa = 0
    scene.menu.select_key("defaults")
    scene.handle_action("ui_confirm")
    assert app.config.display.msaa == 4 and a.music_volume == pytest.approx(0.6)
    assert not g.camera_lookahead  # gameplay is not reset, as in the original
    act(app, "ui_back")
    assert not app.scenes.stack
    saved = load_config(config_path(app.data_dir))
    assert saved.gameplay.camera_lookahead is False


def test_settings_in_game_is_an_overlay(app: App) -> None:
    scene = settings(app, in_game=True)
    assert scene.overlay
    draw(app)


def test_settings_mouse(app: App) -> None:
    scene = settings(app)
    draw(app)
    _, rect = scene._section_rects[3]
    scene.handle_mouse(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=rect.center))
    assert scene.section == "audio" and scene.focus == "items"
    scene.handle_mouse(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=3, pos=(0, 0)))
    assert scene.focus == "sections"


def test_key_rebinding(app: App) -> None:
    from starbound_remastered.scenes.settings import KeyBindingsScene

    scene = settings(app)
    open_section(scene, "controls")
    adjust(scene, "rebind", "ui_confirm")
    settle(app)
    rebinder = app.scenes.top
    assert isinstance(rebinder, KeyBindingsScene)
    draw(app)
    rebinder.menu.select_key("thrust")
    act(app, "ui_confirm")
    assert rebinder.capturing == "thrust"
    act(app, "ui_down")  # ignored while capturing
    assert rebinder.menu.current.key == "thrust"
    draw(app)
    assert rebinder.handle_event(key_event(pygame.K_t))
    bindings = app.config.controls.bindings
    assert bindings["thrust"][0] == "t"
    assert "thrust" in app.input_map.actions_for_key(pygame.K_t)
    # The secondary slot; taking a key from another action moves it.
    act(app, "ui_right", "ui_confirm")
    rebinder.handle_event(key_event(pygame.K_e))
    assert bindings["thrust"] == ["t", "e"] and "e" not in bindings["interact"]
    assert "moved from" in rebinder._toast[0]
    # Escape cancels, except for Pause, which may take it.
    act(app, "ui_confirm")
    rebinder.handle_event(key_event(pygame.K_ESCAPE))
    assert bindings["thrust"] == ["t", "e"] and rebinder.capturing is None
    rebinder.menu.select_key("pause")
    rebinder.slot = 1
    act(app, "ui_confirm")
    rebinder.handle_event(key_event(pygame.K_ESCAPE))
    assert "escape" in bindings["pause"]
    choose(app, "reset")
    assert bindings["thrust"] == DEFAULT_BINDINGS["thrust"]
    act(app, "ui_back")
    assert app.scenes.top is scene
    assert load_config(config_path(app.data_dir)).controls.bindings["thrust"] == DEFAULT_BINDINGS["thrust"]


def test_capture_goes_through_the_app_event_path(app: App) -> None:
    from starbound_remastered.scenes.settings import KeyBindingsScene

    app.start(KeyBindingsScene(app))
    rebinder = app.scenes.top
    rebinder.menu.select_key("jump")
    app.handle_event(key_event(pygame.K_RETURN))
    app.handle_event(key_event(pygame.K_RETURN, down=False))
    assert rebinder.capturing == "jump"
    app.handle_event(key_event(pygame.K_l))
    assert app.config.controls.bindings["jump"][0] == "l" and rebinder.capturing is None


# Controls reference and credits ----------------------------------------------------------------------------------------------
def test_controls_reference_lists_every_action(app: App) -> None:
    from starbound_remastered.scenes.info import ControlsScene, key_label
    from starbound_remastered.scenes.settings import KeyBindingsScene

    app.start(ControlsScene(app))
    scene = app.scenes.top
    labels = [label for _, rows in scene.rows() for label, _ in rows]
    assert sorted(labels) == sorted(ACTION_LABELS.values())
    assert key_label("left shift") == "L Shift" and key_label("f11") == "F11" and key_label("up") == "↑"
    app.config.controls.bindings["map"] = ["n"]
    assert dict(dict(scene.rows())["Screens"])["Navigation map"] == ["n"]
    draw(app)
    act(app, "ui_confirm")
    assert isinstance(app.scenes.top, KeyBindingsScene)
    act(app, "ui_back")
    act(app, "ui_back")
    assert not app.scenes.stack


def test_controls_overlay_from_pause(app: App) -> None:
    from starbound_remastered.scenes.flight import FlightScene
    from starbound_remastered.scenes.info import ControlsScene
    from starbound_remastered.scenes.pause import PauseScene

    app.start(FlightScene(app, 3))
    app.scenes.push(PauseScene(app, app.scenes.top))
    settle(app)
    choose(app, "controls")
    assert isinstance(app.scenes.top, ControlsScene) and app.scenes.top.overlay
    draw(app)
    choose_settings = app.scenes.top
    act(app, "ui_back")
    assert isinstance(app.scenes.top, PauseScene) and choose_settings is not app.scenes.top
    choose(app, "settings")
    assert app.scenes.top.overlay and app.scenes.top.in_game
    draw(app)


def test_credits_scroll_and_close(app: App) -> None:
    from starbound_remastered.scenes.info import CREDITS, CreditsScene

    text = " ".join(t for _, t in CREDITS)
    for needle in ("Quicksand", "SIL Open Font License 1.1", "DejaVu", "Bitstream", "Pygame", "ModernGL",
                   "procedural", "starbound-horizons 0.1.0"):
        assert needle in text
    app.start(CreditsScene(app))
    scene = app.scenes.top
    draw(app, 30)
    assert scene.offset > 0
    before = scene.offset
    act(app, "ui_down")
    draw(app, 30)
    assert scene.offset > before + 100
    act(app, "ui_back")
    assert not app.scenes.stack
