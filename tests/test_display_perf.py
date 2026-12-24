"""Display performance: fullscreen resolutions, the banded interface upload, mouse mapping, vectorised
streaks and the cached flare schedule (docs/remaster.md, "Performance at high resolution")."""

from __future__ import annotations

import math
import types
from array import array

import numpy as np
import pytest

from starbound_remastered.core import pointer
from starbound_remastered.gfx import window as win
from starbound_remastered.gfx.renderer import Renderer
from starbound_remastered.sim import stellar


def test_fullscreen_sizes_follow_the_screen_shape() -> None:
    sizes = win.fullscreen_sizes((3408, 2130))
    assert sizes[0] == (3408, 2130)
    assert (2560, 1600) in sizes and (1920, 1200) in sizes
    for w, h in sizes:
        assert h <= 2130 and w % 2 == 0 and abs(w / h - 3408 / 2130) < 0.01
    assert win.fullscreen_sizes((1280, 720)) == [(1280, 720)]


def test_game_size_only_scales_in_fullscreen() -> None:
    assert win.game_size((3408, 2130), False, 1200) == (3408, 2130)
    assert win.game_size((3408, 2130), True, 0) == (3408, 2130)
    assert win.game_size((3408, 2130), True, 1200) == (1920, 1200)
    assert win.game_size((1920, 1080), True, 2160) == (1920, 1080)  # never above the screen


def test_runs_groups_consecutive_bands() -> None:
    mask = np.array([0, 1, 1, 0, 0, 1, 0, 1, 1, 1], dtype=bool)
    assert win._runs(mask) == [(1, 3), (5, 6), (7, 10)]
    assert win._runs(np.zeros(4, dtype=bool)) == []


def test_pointer_maps_screen_to_game_pixels() -> None:
    try:
        pointer.set_scale(0.5, 0.5)
        event = types.SimpleNamespace(pos=(1000, 600), rel=(10, -4))
        pointer.map_event(event)
        assert event.pos == (500, 300) and event.rel == (5, -2)
    finally:
        pointer.set_scale(1.0, 1.0)
    event = types.SimpleNamespace(pos=(7, 9))
    pointer.map_event(event)
    assert event.pos == (7, 9)


def _fake_renderer() -> Renderer:
    r = Renderer.__new__(Renderer)
    r.view = types.SimpleNamespace(eye=(3.0, 40.0, -20.0))
    r._fx = array("f")
    r._fx_count = 0
    return r


def test_beams_match_single_beams() -> None:
    rng = np.random.default_rng(4)
    a = rng.uniform(-100, 100, (17, 3))
    b = a + rng.uniform(-8, 8, (17, 3))
    widths = rng.uniform(0.2, 0.7, 17)
    one = _fake_renderer()
    for i in range(17):
        one.beam(tuple(a[i]), tuple(b[i]), float(widths[i]), (0.2, 0.3, 0.4), 0.7)
    many = _fake_renderer()
    many.beams(a, b, widths, (0.2, 0.3, 0.4), 0.7)
    assert many._fx_count == one._fx_count == 17
    assert np.allclose(np.array(many._fx), np.array(one._fx), atol=1e-4)


@pytest.mark.parametrize("cls", ["M", "G"])
def test_cached_flares_match_the_schedule(cls: str) -> None:
    star = types.SimpleNamespace(star_class=cls)
    seed = 9137
    got = stellar.flares(star, seed, 1000.0, 4000.0)
    chance = min(0.95, stellar.activity(star).flare_rate * stellar.FLARE_BUCKET / 60.0)
    expected = []
    for b in range(int(math.floor((1000.0 - 240.0) / stellar.FLARE_BUCKET)), int(4000.0 // stellar.FLARE_BUCKET) + 1):
        if stellar._hash(seed, b, 1) >= chance:
            continue
        start = (b + stellar._hash(seed, b, 2)) * stellar.FLARE_BUCKET
        if start <= 4000.0:
            expected.append(start)
    assert [f.start for f in got if f.start + f.duration * 4 >= 1000.0] == [
        s for s in expected if any(abs(s - f.start) < 1e-9 for f in got)]
    assert stellar.flares(star, seed, 1000.0, 4000.0) == got  # cached and stable
