"""Timestep, scene manager, input mapping and deterministic RNG."""

import pygame
import pytest

from starbound_remastered.core.input import InputMap, InputState, rebind
from starbound_remastered.core.rng import fractal_noise, fractal_noise_grid, hash_ints, rng_for, string_seed, unit_float
from starbound_remastered.core.scene import Scene, SceneManager
from starbound_remastered.core.timestep import FixedTimestep
from tests.conftest import key_event

# --- FixedTimestep -----------------------------------------------------------------


def test_timestep_accumulates_partial_frames():
    ts = FixedTimestep(step=0.01)
    assert ts.advance(0.004) == 0
    assert ts.advance(0.004) == 0
    assert ts.advance(0.004) == 1
    assert ts.alpha == pytest.approx(0.2)


def test_timestep_runs_multiple_steps_for_slow_frames():
    ts = FixedTimestep(step=0.01)
    assert ts.advance(0.035) == 3
    assert ts.alpha == pytest.approx(0.5)


def test_timestep_clamps_huge_frames_and_drops_backlog():
    ts = FixedTimestep(step=0.01, max_frame_time=0.25, max_steps=5)
    assert ts.advance(10.0) == 5
    assert 0.0 <= ts.alpha < 1.0


def test_timestep_ignores_negative_time_and_validates():
    ts = FixedTimestep(step=0.01)
    assert ts.advance(-1) == 0
    with pytest.raises(ValueError):
        FixedTimestep(step=0)


def test_timestep_total_simulated_time_matches_real_time():
    ts = FixedTimestep(step=1 / 60)
    steps = sum(ts.advance(1 / 144) for _ in range(144 * 3))
    assert steps == pytest.approx(180, abs=1)


# --- SceneManager -------------------------------------------------------------------


class RecordingScene(Scene):
    def __init__(self, name, log, overlay=False):
        super().__init__(app=None)  # type: ignore[arg-type]
        self._name, self.log, self.overlay = name, log, overlay
        self.alphas = []

    def on_enter(self):
        self.log.append(f"enter {self._name}")

    def on_exit(self):
        self.log.append(f"exit {self._name}")

    def on_pause(self):
        self.log.append(f"pause {self._name}")

    def on_resume(self):
        self.log.append(f"resume {self._name}")

    def update(self, dt):
        self.log.append(f"update {self._name}")

    def render(self, surface, alpha):
        self.log.append(f"render {self._name}")
        self.alphas.append(alpha)


def test_scene_transitions_are_deferred_and_ordered():
    log = []
    sm = SceneManager()
    a, b = RecordingScene("a", log), RecordingScene("b", log)
    sm.push(a)
    assert sm.top is None  # deferred
    sm.apply_pending()
    sm.push(b)
    sm.apply_pending()
    assert sm.top is b
    sm.update(0.1)
    sm.pop()
    sm.apply_pending()
    assert log == ["enter a", "pause a", "enter b", "update b", "exit b", "resume a"]


def test_scene_replace_and_reset():
    log = []
    sm = SceneManager()
    a, b, c = (RecordingScene(n, log) for n in "abc")
    sm.push(a)
    sm.push(b)
    sm.apply_pending()
    sm.replace(c)
    sm.apply_pending()
    assert sm.stack == (a, c)
    sm.reset(RecordingScene("d", log))
    sm.apply_pending()
    assert len(sm) == 1 and log[-3:] == ["exit c", "exit a", "enter d"]


def test_pop_on_empty_stack_is_harmless():
    sm = SceneManager()
    sm.pop()
    sm.apply_pending()
    assert sm.top is None


def test_overlay_rendering_draws_scene_below_with_frozen_alpha():
    log = []
    sm = SceneManager()
    base, opaque, overlay = RecordingScene("base", log), RecordingScene("game", log), \
        RecordingScene("pause", log, overlay=True)
    for s in (base, opaque, overlay):
        sm.push(s)
    sm.apply_pending()
    log.clear()
    sm.render(pygame.Surface((4, 4)), 0.5)
    assert log == ["render game", "render pause"]
    assert opaque.alphas == [1.0] and overlay.alphas == [0.5]


# --- Input --------------------------------------------------------------------------


def test_input_map_and_held_state():
    imap = InputMap({"thrust": ["w", "up"], "ui_up": ["up"]})
    state = InputState(imap)
    pressed = state.process_event(key_event(pygame.K_UP))
    assert pressed == {"thrust", "ui_up"}
    assert state.is_held("thrust")
    # Key repeat does not re-trigger presses.
    assert state.process_event(key_event(pygame.K_UP)) == frozenset()
    state.process_event(key_event(pygame.K_UP, down=False))
    assert not state.is_held("thrust")


def test_input_reset_releases_keys():
    state = InputState(InputMap({"thrust": ["w"]}))
    state.process_event(key_event(pygame.K_w))
    state.reset()
    assert state.held_actions() == frozenset()


def test_unknown_key_names_are_ignored():
    imap = InputMap({"thrust": ["definitely not a key", "w"]})
    assert imap.actions_for_key(pygame.K_w) == {"thrust"}


def test_rebind_displaces_conflicts_within_group():
    bindings = {"thrust": ["w", "up"], "brake": ["x"], "ui_up": ["up"]}
    displaced = rebind(bindings, "brake", 0, "up", ["thrust", "brake"])
    assert displaced == ["thrust"]
    assert bindings == {"thrust": ["w"], "brake": ["up"], "ui_up": ["up"]}
    rebind(bindings, "brake", 1, "b", ["thrust", "brake"])
    assert bindings["brake"] == ["up", "b"]
    # Rebinding a key already in the same action does not duplicate it.
    rebind(bindings, "brake", 1, "up", ["thrust", "brake"])
    assert bindings["brake"] == ["b", "up"]


# --- RNG / noise --------------------------------------------------------------------


def test_hashing_is_deterministic_and_distinct():
    assert hash_ints(1, 2, 3) == hash_ints(1, 2, 3)
    assert hash_ints(1, 2, 3) != hash_ints(3, 2, 1)
    assert string_seed("abc") == string_seed("abc") != string_seed("abd")
    assert rng_for(5, -7).random() == rng_for(5, -7).random()
    values = [unit_float(9, i) for i in range(1000)]
    assert all(0.0 <= v < 1.0 for v in values)
    assert 0.4 < sum(values) / len(values) < 0.6


def test_noise_grid_matches_pointwise_noise():
    grid = fractal_noise_grid(77, -3.2, 5.5, 6, 5, 0.37, octaves=3)
    for j in range(5):
        for i in range(6):
            expected = fractal_noise(77, -3.2 + i * 0.37, 5.5 + j * 0.37, octaves=3)
            assert grid[j][i] == pytest.approx(expected, abs=1e-9)
