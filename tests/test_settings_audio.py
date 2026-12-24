"""The Lunar Frontier's graphics settings (SHR-020) and realistic space audio (SHR-019)."""

from __future__ import annotations

import math

import pytest

from starbound_remastered.core.app import App
from starbound_remastered.core.config import (
    DETAIL_CHOICES,
    DETAIL_SETTINGS,
    QUALITY_LEVELS,
    AudioConfig,
    DisplayConfig,
    config_path,
    detail,
    load_config,
    save_config,
)
from starbound_remastered.platform import current as current_platform

DT = 1 / 60
SOL_DATE = 1798372800.0


@pytest.fixture
def app(tmp_path):
    config = load_config(config_path(tmp_path), current_platform())
    application = App(config, tmp_path, seed=99, save_config_on_exit=False, sound=False, headless=True)
    application.init()
    yield application
    application.shutdown()


class Recorder:
    """Stands in for the audio manager: records what a scene asks for."""

    def __init__(self) -> None:
        self.played: list[tuple[str, float]] = []
        self.loops: dict[str, float] = {}
        self.radio = False

    def play(self, name: str, volume: float = 1.0, pan: float = 0.0) -> None:
        self.played.append((name, volume))

    def loop(self, name: str, level: float = 1.0) -> None:
        self.loops[name] = max(level, self.loops.get(name, 0.0))


# Graphics settings ---------------------------------------------------------------------------------------------
def test_individual_settings_follow_the_preset_until_set() -> None:
    d = DisplayConfig(quality="medium")
    for key in DETAIL_SETTINGS:
        assert getattr(d, key) == "auto"
        assert d.level(key) == detail(d, key) == "medium"
    assert not d.custom
    d.lensing = "ultra"
    assert d.level("lensing") == "ultra" and d.level("atmosphere") == "medium"
    assert d.custom
    d.apply_preset("low")
    assert not d.custom and all(d.level(k) == "low" for k in DETAIL_SETTINGS)


def test_detail_works_on_any_display_config() -> None:
    class Bare:  # e.g. a config from before the individual settings: it follows its quality
        quality = "ultra"

    assert detail(Bare(), "star_density") == "ultra"
    assert detail(object(), "star_density") == "high"


def test_settings_persist_and_bad_values_fall_back(tmp_path) -> None:  # type: ignore[no-untyped-def]
    path = config_path(tmp_path)
    config = load_config(path, current_platform())
    d = config.display
    d.apply_preset("medium")
    d.terrain_detail, d.lensing, d.view_distance = "ultra", "low", "high"
    d.adaptation_speed, d.hdr_buffers = 2.0, "compact"
    config.audio.vacuum = "cinematic"
    assert save_config(config, path)
    back = load_config(path, current_platform())
    assert back.display.quality == "medium"
    assert (back.display.terrain_detail, back.display.lensing, back.display.view_distance) == ("ultra", "low", "high")
    assert back.display.atmosphere == "auto" and back.display.custom
    assert back.display.adaptation_speed == 2.0 and back.display.hdr_buffers == "compact"
    assert back.audio.vacuum == "cinematic"
    text = path.read_text()
    path.write_text(text.replace('"compact"', '"sparkly"').replace('"cinematic"', '"loud"'))
    worse = load_config(path, current_platform())
    assert worse.display.hdr_buffers == "full" and worse.audio.vacuum == "realistic"


def test_the_detail_section_sets_and_resets_settings(app: App, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    from starbound_remastered.scenes.settings import SettingsScene

    changed = []
    monkeypatch.setattr(app, "graphics_changed", lambda: changed.append(1))
    app.start(SettingsScene(app))
    scene = app.scenes.top
    d = app.config.display
    d.apply_preset("high")
    keys = [i.key for i in scene.detail_items()]
    assert keys == ["quality_preset", *DETAIL_SETTINGS]
    scene.adjust_detail("shadow_quality", 1)
    assert d.shadow_quality == DETAIL_CHOICES[1] and d.custom
    assert scene.quality_label() == "Custom (High base)"
    assert scene.detail_label("atmosphere") == "Auto (High)"
    scene.adjust_quality(1)  # from Custom: back to the preset it was based on
    assert d.quality == "high" and not d.custom
    scene.adjust_quality(1)
    assert d.quality == QUALITY_LEVELS[QUALITY_LEVELS.index("high") + 1]
    scene.adjust_adaptation_speed(1)
    assert d.adaptation_speed == 2.0
    scene.adjust_adaptation_speed(10)
    assert d.adaptation_speed == 4.0
    scene.toggle_hdr_buffers(1)
    assert d.hdr_buffers == "compact"
    assert len(changed) >= 4


def test_every_level_has_its_parameters() -> None:
    from starbound_remastered.gfx import blackhole, lunar, solshaders
    from starbound_remastered.scenes.surface import REACH_SCALE

    levels = [c for c in DETAIL_CHOICES if c != "auto"]
    for table in (blackhole.LENSING, lunar.MAX_CHUNKS_BY_DISTANCE, lunar.FOOTPRINT_RANGES,
                  solshaders.ATMO_STEPS_BY_LEVEL, REACH_SCALE):
        assert set(levels) <= set(table), table
    steps = [solshaders.ATMO_STEPS_BY_LEVEL[k] for k in levels]
    assert steps == sorted(steps) and len(set(steps)) == len(steps)
    assert solshaders.body_fs(4) != solshaders.body_fs(20)  # the march length is compiled into the shader
    assert blackhole.LENSING["low"][1] == 0  # no ray march on Low: the analytic weak-field bend only
    assert blackhole.LENSING["ultra"][1] >= blackhole.LENSING["medium"][1]


# Space audio ---------------------------------------------------------------------------------------------------
def galaxy_flight(app: App):  # type: ignore[no-untyped-def]
    from starbound_remastered.scenes.flight import FlightScene

    scene = FlightScene(app, 4321)
    app.start(scene)
    app.frame(DT)
    return scene


def test_vacuum_carries_no_sound_from_outside(app: App) -> None:
    scene = galaxy_flight(app)
    rec = Recorder()
    app.audio = rec  # type: ignore[assignment]
    far = (scene.world.ship.pos[0] + 300.0, scene.world.ship.pos[1])
    app.config.audio.vacuum = "realistic"
    scene.sfx("explosion", 1.0, far)  # outside: the sensors' alert, not a bang
    scene.sfx("enemy_shoot", 1.0, far)
    scene.sfx("pickup", 1.0, far)  # nothing the sensors report: silence
    scene.sfx("laser", 1.0)  # the ship's own: through the hull
    assert [n for n, _ in rec.played] == ["sensor_big", "sensor", "laser"]
    rec.played.clear()
    app.config.audio.vacuum = "cinematic"
    scene.sfx("explosion", 1.0, far)
    assert [n for n, _ in rec.played] == ["explosion"]


def test_every_vacuum_cue_is_a_sound() -> None:
    from starbound_remastered.content.sounds import SOUNDS
    from starbound_remastered.scenes.flight import VACUUM_SENSOR

    for source, (cue, volume) in VACUUM_SENSOR.items():
        assert source in SOUNDS and cue in SOUNDS and 0 < volume <= 1


def sol_scene(app: App):  # type: ignore[no-untyped-def]
    from starbound_remastered.scenes.solflight import SolFlightScene
    from starbound_remastered.sim.world import SpaceWorld

    world = SpaceWorld(seed=99)
    world.enter_sol(now=SOL_DATE)
    scene = SolFlightScene(app, world)
    app.start(scene)
    for _ in range(3):
        app.frame(DT)
    return scene


def test_the_cockpit_sounds_its_own_systems(app: App) -> None:
    scene = sol_scene(app)
    rec = Recorder()
    scene.sound_frame(rec)
    assert rec.radio  # comms through the speakers
    assert {"hum", "lifesupport"} <= set(rec.loops)
    assert "engine" not in rec.loops and "wind" not in rec.loops
    scene.session.ship.main_level = 1.0
    scene.session.ship.rcs_levels = (0.5, 0.0, 0.0)
    rec = Recorder()
    scene.sound_frame(rec)
    assert rec.loops["engine"] == pytest.approx(1.0) and "rcs" in rec.loops


def test_the_suit_sounds_on_a_moonwalk(app: App) -> None:
    from tests.test_lunar import moon_world, place, settle

    scene = sol_scene(app)
    world, s, up = moon_world()
    place(s, up, 5.0, -0.5)
    settle(world, s)
    assert s.landed is not None
    scene.world = world
    assert scene.music == "surface"
    assert s.start_eva(world) == ""
    rec = Recorder()
    scene.sound_frame(rec)
    assert {"suit_fan", "breath"} <= set(rec.loops)
    assert not {"engine", "hum", "lifesupport"} & set(rec.loops)
    scene.exertion = 1.0  # after a long lope: hard breathing
    rec = Recorder()
    scene.sound_frame(rec)
    assert "breath_hard" in rec.loops and "breath" not in rec.loops


def test_music_follows_the_approach(app: App) -> None:
    from starbound_remastered.sim.sol.bodies import BY_ID

    scene = sol_scene(app)
    s = scene.session
    assert scene.music == "space" and scene.music_crossfade > 2.0
    moon = s.snapshot["moon"]
    out = tuple(x / math.sqrt(sum(y * y for y in moon.pos)) for x in moon.pos)
    s.ship.pos = s.ship.prev_pos = tuple(moon.pos[i] - out[i] * BY_ID["moon"].radius * 1.5 for i in range(3))
    s.ship.vel = moon.vel
    s._prev_snap = None
    for _ in range(3):
        app.frame(DT)
    assert scene.music == "approach"
    s.ship.pos = s.ship.prev_pos = tuple(moon.pos[i] - out[i] * BY_ID["moon"].radius * 3.5 for i in range(3))
    app.frame(DT)
    assert scene.music == "approach"  # 2.5 radii up: kept (hysteresis) until three radii up
    s.ship.pos = s.ship.prev_pos = tuple(moon.pos[i] - out[i] * BY_ID["moon"].radius * 4.5 for i in range(3))
    app.frame(DT)
    assert scene.music == "space"
    s.ship.pos = s.ship.prev_pos = tuple(moon.pos[i] - out[i] * BY_ID["moon"].radius * 3.5 for i in range(3))
    app.frame(DT)
    assert scene.music == "space"  # and not re-entered until two radii up


def test_a_radio_line_ends_with_a_squelch() -> None:
    from starbound_remastered.audio.manager import AudioManager

    m = AudioManager(AudioConfig(), "/nonexistent", enabled=False)
    calls: list[str] = []
    m.play = lambda name, volume=1.0, pan=0.0: calls.append(name)  # type: ignore[method-assign]
    playing = [True]
    type(m).voice_playing = property(lambda self: playing[0])  # type: ignore[assignment]
    try:
        m.radio = True
        m._update_radio()
        assert calls == []
        playing[0] = False
        m.radio = True
        m._update_radio()
        assert calls == ["radio"]
        playing[0] = True
        m._update_radio()  # no scene asked for the radio this frame (e.g. a menu): no squelch
        playing[0] = False
        m._update_radio()
        assert calls == ["radio"]
    finally:
        del type(m).voice_playing


def test_airless_worlds_have_suit_footsteps(app: App) -> None:
    from starbound_remastered.scenes.surface import SurfaceScene

    class Atmo:
        def __init__(self, p: float) -> None:
            self.pressure = p

    class Fake:
        def __init__(self, p: float) -> None:
            self.reading = type("R", (), {"profile": type("P", (), {"atmosphere": Atmo(p)})()})()

    assert SurfaceScene.airless.fget(Fake(0.0))  # type: ignore[attr-defined]
    assert not SurfaceScene.airless.fget(Fake(1.0))  # type: ignore[attr-defined]
    thin, thick = Fake(0.0), Fake(1.0)
    thin.airless, thick.airless = True, False  # type: ignore[attr-defined]
    assert SurfaceScene.step_sound.fget(thin) == "suit_step"  # type: ignore[attr-defined]
    assert SurfaceScene.step_sound.fget(thick) == "step"  # type: ignore[attr-defined]


def test_the_approach_track_is_part_of_the_score() -> None:
    from starbound_remastered.content.music import TRACKS

    approach = TRACKS["approach"]
    assert approach.name == "approach" and 60 <= approach.duration <= 200
    assert approach.seed != TRACKS["space"].seed


def test_the_effects_setting_sets_the_dust_budget() -> None:
    import numpy as np

    from starbound_remastered.gfx.dust import BUDGET, Dust

    at = np.array([0.0, 0.0, 1_737_400.0])
    counts = {}
    for level in ("low", "medium", "high", "ultra"):
        d = Dust(seed=1)
        d.set_level(level)
        for _ in range(60):
            d.plume("moon", at, 5.0, 1.0, 1 / 60, 1.62)
        counts[level] = len(d)
        assert len(d) <= BUDGET[level][1]
    assert counts["low"] < counts["medium"] < counts["high"] < counts["ultra"]
    d.set_level("low")  # turning it down drops the oldest grains
    assert len(d) == min(counts["ultra"], BUDGET["low"][1])
