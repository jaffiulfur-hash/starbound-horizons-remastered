"""The story campaign: content, the story engine against a real world, saving, voices, the comms panel and
the cutscene scene."""

import json
from pathlib import Path

import numpy as np
import pytest
from pygame.math import Vector2

from starbound_remastered.audio import dsp, voice
from starbound_remastered.content import story as content
from starbound_remastered.content.story import CHAPTERS, CHARACTERS, CUTSCENES, SCRIPTS, voice_names
from starbound_remastered.sim import story
from starbound_remastered.sim.ship import ShipControls

pytestmark = pytest.mark.campaign


def make_world(seed: int = 4321):  # type: ignore[no-untyped-def]
    from starbound_remastered.sim.world import SpaceWorld

    return SpaceWorld(seed=seed)


def run(world, seconds: float, controls: ShipControls | None = None) -> list:  # type: ignore[no-untyped-def]
    events = []
    for _ in range(int(seconds * 60)):
        world.step(controls or ShipControls(), 1 / 60)
        events += world.story.drain()
    return events


def park_at(world, pos: Vector2) -> None:  # type: ignore[no-untyped-def]
    world.ship.pos.update(pos)
    world.ship.vel.update(0, 0)


# Content -----------------------------------------------------------------------------------------------
def test_campaign_content_is_complete_and_consistent() -> None:
    content.validate()
    assert len(CHAPTERS) == 40
    assert [c.number for c in CHAPTERS] == list(range(1, 41))
    assert len({c.id for c in CHAPTERS}) == 40
    assert CHAPTERS[0].steps[0].kind == "cutscene" and CHAPTERS[0].delay == 0
    assert all(c.steps[0].kind == "cutscene" for c in CHAPTERS)
    # Only the last chapter ends the campaign; the others end a part.
    assert [c.id for c in CUTSCENES.values() if c.finale] == ["c40end"]
    assert content.number_words(1) == "One" and content.number_words(37) == "Thirty-Seven"
    assert CUTSCENES["c23"].shots[0].caption == "Chapter Twenty-Three"
    # Rewards grow through each part.
    rewards = [c.reward for c in CHAPTERS]
    assert rewards[-1] == max(rewards)
    names = voice_names()
    assert len(names) == sum(len(lines) for lines in SCRIPTS.values()) == len(set(names))
    # Every speaker in a script is cast, with a distinct voice (except the same person on a failing beacon).
    voices = {}
    for character in CHARACTERS.values():
        voices.setdefault(character.voice, set()).add(character.name)
    assert all(len(people) == 1 for people in voices.values())


def test_voice_cache_names_follow_the_text_and_the_casting() -> None:
    a = voice.cache_name("voice:t1a:0")
    assert a.startswith("voice-t1a-0-v") and a.endswith(".pcm") and a == voice.cache_name("voice:t1a:0")
    assert a != voice.cache_name("voice:t1a:1")
    with pytest.raises(KeyError):
        voice.parse("voice:t1a:99")


# The story engine --------------------------------------------------------------------------------------
def test_targets_resolve_to_real_distinct_places_deterministically() -> None:
    a, b = make_world(77), make_world(77)
    roles = ("home", "signal", "kestrel", "haven", "envoy", "archive", "backup", "staging", "gate", "lantern",
             "colony", "bastion", "drift", "wellspring", "picket", "hollow", "heart")
    for role in roles:
        a.story.resolve(a, role)
        b.story.resolve(b, role)
    assert a.story.targets == b.story.targets
    ids = [t.get("id") for r, t in a.story.targets.items() if r != "envoy"]
    assert len(ids) == len(set(ids))
    assert a.story.targets["home"]["kind"] == "station"
    assert a.story.targets["haven"]["kind"] == "world"
    home = Vector2(a.story.targets["home"]["x"], a.story.targets["home"]["y"])
    gate = Vector2(a.story.targets["gate"]["x"], a.story.targets["gate"]["y"])
    signal = Vector2(a.story.targets["signal"]["x"], a.story.targets["signal"]["y"])
    assert home.distance_to(signal) < home.distance_to(gate)  # the story heads outward
    heart = Vector2(a.story.targets["heart"]["x"], a.story.targets["heart"]["y"])
    assert home.distance_to(gate) < home.distance_to(heart)  # and keeps going past the gate
    assert a.story.targets["colony"]["kind"] == "world" and a.story.targets["bastion"]["kind"] == "station"


def test_the_whole_campaign_can_be_played_through() -> None:
    world = make_world()
    st = world.story
    assert st.enabled
    seen = run(world, 0.5)
    kinds = [type(e).__name__ for e in seen]
    assert kinds[:4] == ["ChapterStarted", "CutsceneStarted", "Transmission", "ObjectiveChanged"]
    credits = world.credits
    for chapter in CHAPTERS:
        assert st.chapter == chapter.number - 1
        st.skip_chapter_wait()
        guard = 0
        while st.chapter == chapter.number - 1:
            guard += 1
            assert guard < 40, f"stuck in chapter {chapter.number} at step {st.step}"
            seen += run(world, 0.3)
            step = st.current_step
            if step is None:
                continue
            wp = st.waypoint(step.target) if step.target else None
            if step.kind in ("goto", "hold", "destroy"):
                park_at(world, st.target_position(world))
            if step.kind == "hold":
                seen += run(world, step.amount + 1)
                world.combat.enemies.clear()
            elif step.kind == "destroy":
                for _ in range(10):
                    seen += run(world, 0.3)
                    if st.current_step is not step:
                        break
                    ids = list(st.wave_ids)
                    world.combat.enemies = [e for e in world.combat.enemies if e.id not in ids]
                    st.step_world(world, 0.1, ids)
                    seen += st.drain()
            elif step.kind == "dock":
                st.notify(world, "docked", wp.id)
            elif step.kind == "land":
                st.notify(world, "landed", wp.id)
            elif step.kind == "collect":
                world.ship.cargo.add(step.resource, int(step.amount))
            elif step.kind == "deliver":
                assert world.ship.cargo.units(step.resource) >= step.amount
                st.notify(world, "docked", wp.id)
                assert world.ship.cargo.units(step.resource) == 0  # handed over
            elif step.kind == "contact":
                world.diplomacy.contacted.add(st.targets[step.target]["civ"])
    assert st.finished and st.completed == list(range(1, 41))
    assert world.credits - credits >= sum(c.reward for c in CHAPTERS)
    assert sum(isinstance(e, story.ChapterCompleted) for e in seen) == 40
    cutscenes = [e.cutscene for e in seen if isinstance(e, story.CutsceneStarted)]
    assert cutscenes[0] == "c1" and cutscenes[-1] == "c40end" and len(cutscenes) == 44
    assert {"c10end", "c20end", "c30end"} <= set(cutscenes)
    transmissions = {e.script for e in seen if isinstance(e, story.Transmission)}
    assert {"t1a", "t4b", "t9a", "t10a", "t11a", "t20a", "t25a", "t39b", "t40a"} <= transmissions
    assert st.objective(world) == ""  # free play


def test_docking_elsewhere_or_delivering_short_does_not_count() -> None:
    world = make_world()
    st = world.story
    run(world, 0.3)
    st.notify(world, "docked", "some-other-station")
    assert st.chapter == 0 and st.current_step.kind == "dock"
    st.chapter, st.started, st.step, st.step_began = 2, False, 0, False
    st.skip_chapter_wait()
    run(world, 0.3)
    world.ship.cargo.add("iron", 12)
    run(world, 0.3)
    step = st.current_step
    assert step.kind == "deliver"
    world.ship.cargo.remove("iron", 5)
    st.notify(world, "docked", st.waypoint("home").id)
    assert st.current_step is step and world.ship.cargo.units("iron") == 7
    assert any(isinstance(e, story.StoryNotice) for e in st.drain())


def test_hold_needs_the_ship_slow_and_close() -> None:
    world = make_world()
    st = world.story
    st.chapter, st.started = 1, False
    st.skip_chapter_wait()
    run(world, 0.3)
    park_at(world, st.target_position(world))
    run(world, 0.5)
    assert st.current_step.kind == "hold"
    before = st.progress
    park_at(world, st.target_position(world) + Vector2(story.HOLD_RANGE + 5000, 0))
    run(world, 3)
    assert st.progress == before  # too far: paused, not reset
    park_at(world, st.target_position(world))
    to_limit = story.HOLD_SPEED / world.ship.spec.thrust  # seconds of full thrust to pass the hold speed
    run(world, to_limit + 2, ShipControls(thrust=True))
    assert st.progress - before < to_limit + 1  # too fast once it gets going
    park_at(world, st.target_position(world))
    progress = st.progress
    run(world, 3)
    assert st.progress - progress >= 2.5


def test_story_survives_a_save_and_old_saves_start_it() -> None:
    from starbound_remastered.sim.snapshot import capture_world, restore_world

    world = make_world()
    st = world.story
    run(world, 0.3)
    st.notify(world, "docked", st.waypoint("home").id)
    data = json.loads(json.dumps(capture_world(world)))
    back = restore_world(data)
    assert back.story.chapter == 1 and back.story.targets == st.targets and back.story.completed == [1]
    del data["story"]  # a save from before the campaign
    old = restore_world(data)
    assert old.story.chapter == 0 and not old.story.started


def test_multiplayer_worlds_do_not_run_the_story() -> None:
    world = make_world()
    world.story_running = False
    assert run(world, 1.0) == [] and not world.story.started


def test_tests_elsewhere_get_no_campaign(request) -> None:  # type: ignore[no-untyped-def]
    assert story.AUTO_START  # this module opts in; conftest turns it off for every other test


# Voices --------------------------------------------------------------------------------------------------
def test_voice_processing_for_every_treatment() -> None:
    t = np.arange(voice.MODEL_RATE) / voice.MODEL_RATE
    raw = (np.sin(2 * np.pi * 140 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 3 * t))).astype(np.float32) * 0.6
    for fx in sorted(content.FX):
        character = content.Character("x", "X", "", 1, fx, "sky", "human")
        out = voice.process(raw, character, 7, raw if fx == "chorus" else None)
        assert out.ndim == 2 and out.shape[0] == 2 and out.shape[1] >= dsp.SR * 0.9
        assert np.all(np.isfinite(out)) and np.max(np.abs(out)) <= 1.0
    env = voice.envelope(dsp.to_pcm16(voice.process(raw, CHARACTERS["varga"], 1)))
    assert len(env) > 20 and max(env) == pytest.approx(1.0, abs=0.01) and min(env) >= 0


def test_resample_keeps_pitch_and_length() -> None:
    t = np.arange(22050) / 22050
    x = np.sin(2 * np.pi * 440 * t).astype(np.float32)
    y = voice.to_rate(x)
    assert len(y) == 44100
    peak = np.argmax(np.abs(np.fft.rfft(y)))
    assert abs(peak - 440) <= 1


@pytest.mark.skipif(not (Path.home() / ".local/share/starbound-horizons-remastered/cache/voices"
                         / f"{voice.MODEL}.onnx").exists(), reason="voice model not downloaded")
def test_a_real_line_is_spoken() -> None:
    pytest.importorskip("piper_tts")
    folder = Path.home() / ".local/share/starbound-horizons-remastered/cache/voices"
    out = voice.render_line("voice:t3b:0", folder)
    assert out.shape[0] == 2 and 1.5 < out.shape[1] / dsp.SR < 8 and np.all(np.isfinite(out))


# The comms panel and the cutscene ------------------------------------------------------------------------
class SilentAudio:
    available = False
    voice_failed = True

    def __init__(self) -> None:
        self.played: list[str] = []

    def request_voice(self, name: str) -> None:
        pass

    def play_voice(self, name: str):  # type: ignore[no-untyped-def]
        return None

    def stop_voice(self) -> None:
        pass

    def mouth(self) -> float:
        return 0.0

    def play(self, name: str, volume: float = 1.0, pan: float = 0.0):  # type: ignore[no-untyped-def]
        self.played.append(name)


def test_transmissions_play_unvoiced_with_chatter_and_queue_up() -> None:
    from starbound_remastered.ui.transmission import TransmissionPanel

    audio = SilentAudio()
    panel = TransmissionPanel(audio)
    panel.push("t1a")
    panel.push("t3b")
    panel.push("t1a")  # already queued
    assert len(panel.queue) == 2
    scripts = []
    for _ in range(60 * 40):
        panel.update(1 / 60)
        if panel.current is not None and (not scripts or scripts[-1] != panel.current.script):
            scripts.append(panel.current.script)
    assert scripts == ["t1a", "t3b"] and not panel.active
    assert "hail" in audio.played and audio.played.count("blip") > 10


def test_new_game_opens_with_the_story_cutscene_and_then_the_transmission(tmp_path: Path) -> None:
    from tests.test_engine import make_app
    from starbound_remastered.scenes.cutscene import CutsceneScene
    from starbound_remastered.scenes.flight import FlightScene
    from starbound_remastered.scenes.title import TitleScene

    app = make_app(tmp_path)
    try:
        app.start(TitleScene(app))
        app.scenes.top.new_game()  # type: ignore[union-attr]
        app.scenes.apply_pending()
        game = app.scenes.top
        assert isinstance(game, FlightScene)
        for _ in range(30):
            app.frame(1 / 60)
        scene = app.scenes.top
        assert isinstance(scene, CutsceneScene) and scene.cut.id == "c1"
        assert app.scenes.music() == "title"
        for _ in range(300):
            app.frame(1 / 60)
        assert scene.t > 4.0 and scene.shot_at(scene.t)[0].kind != "card"
        scene.handle_action("ui_back")  # skip
        for _ in range(60):
            app.frame(1 / 60)
        assert app.scenes.top is game
        for _ in range(60):
            app.frame(1 / 60)
        assert game.transmissions.active and game.world.story.objective(game.world).startswith("Dock at")
    finally:
        app.shutdown()


def test_every_shot_gives_a_sane_camera() -> None:
    from starbound_remastered.scenes.cutscene import CutsceneScene

    scene = CutsceneScene.__new__(CutsceneScene)
    scene.heading, scene.toward = Vector2(1, 0), Vector2(0.6, 0.8)
    for kind in content.SHOT_KINDS:
        for u in (0.0, 0.5, 1.0, 1.6):
            eye, look, fov = scene.camera(content.Shot(kind, 5.0), u)
            d = Vector2(eye[0], eye[2]).length()
            assert 5 < np.hypot(d, eye[1]) < 400, (kind, u, eye)
            assert np.linalg.norm(np.subtract(eye, look)) > 1 and 30 < fov < 80


def test_a_cutscene_holds_its_closing_card_while_long_narration_finishes(tmp_path: Path, monkeypatch) -> None:
    """Regression: the opening ends on a chapter card; narration that ran past the shots made the card's
    fade negative and crashed the game when drawing it."""
    from tests.test_engine import make_app
    from starbound_remastered.scenes.cutscene import CutsceneScene
    from starbound_remastered.scenes.title import TitleScene
    from starbound_remastered.ui import transmission

    monkeypatch.setattr(transmission, "READ_SPEED", 4.0)  # unvoiced lines that take far longer than the shots
    app = make_app(tmp_path)
    try:
        app.start(TitleScene(app))
        app.scenes.top.new_game()  # type: ignore[union-attr]
        app.scenes.apply_pending()
        game = app.scenes.top
        for _ in range(30):
            app.frame(1 / 60)
        scene = app.scenes.top
        assert isinstance(scene, CutsceneScene) and scene.cut.shots[-1].kind == "card"
        held = False
        for _ in range(1500):
            app.frame(0.1)
            if app.scenes.top is not scene:
                break
            held = held or scene.t > scene.total + 2
        assert held and app.scenes.top is game
    finally:
        app.shutdown()
