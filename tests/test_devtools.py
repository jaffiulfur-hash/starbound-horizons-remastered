"""Developer tools (core/devtools.py): off by default, the simulation pause and step, and the measurements."""

from __future__ import annotations

from pathlib import Path

import pygame
import pytest

from starbound_remastered.core import devtools
from starbound_remastered.core.app import App
from starbound_remastered.core.config import Config
from starbound_remastered.core.scene import Scene
from starbound_remastered.core.timestep import FixedTimestep
from starbound_remastered.main import build_parser
from tests.conftest import key_event


class Counting(Scene):
    def __init__(self, app: App) -> None:
        super().__init__(app)
        self.updates = 0
        self.keys: list[int] = []

    def update(self, dt: float) -> None:
        self.updates += 1

    def handle_event(self, event: pygame.event.Event) -> bool:
        self.keys.append(event.key)
        return True


def make_app(tmp_path: Path, **kwargs) -> tuple[App, Counting]:  # type: ignore[no-untyped-def]
    app = App(Config(), tmp_path / "data", sound=False, headless=True, **kwargs)
    app.init()
    scene = Counting(app)
    app.start(scene)
    return app, scene


def test_off_unless_asked_for(tmp_path: Path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    monkeypatch.delenv(devtools.ENV_FLAG, raising=False)
    assert not build_parser().parse_args([]).dev and build_parser().parse_args(["--dev"]).dev
    app, scene = make_app(tmp_path)
    assert app.dev is None
    app.handle_event(key_event(devtools.PAUSE_KEY))  # the key belongs to the game
    app.frame(1 / 60)
    assert scene.keys == [devtools.PAUSE_KEY] and scene.updates == 1
    app.audio.shutdown()
    monkeypatch.setenv(devtools.ENV_FLAG, "1")
    assert App(Config(), tmp_path / "data2", sound=False, headless=True).dev is not None


def test_pause_and_single_step(tmp_path: Path) -> None:
    app, scene = make_app(tmp_path, dev=True)
    app.frame(1 / 60)
    assert scene.updates == 1
    app.handle_event(key_event(devtools.PAUSE_KEY))
    assert app.dev.paused and scene.keys == []  # the tools take their keys before the scene
    for _ in range(5):
        app.frame(1 / 60)
    assert scene.updates == 1 and app.stats.steps_last_frame == 0
    app.handle_event(key_event(devtools.STEP_KEY))
    app.frame(1 / 60)
    app.frame(1 / 60)
    assert scene.updates == 2  # one step for one press
    app.handle_event(key_event(devtools.PAUSE_KEY))
    app.frame(0.2)  # the long pause is not caught up on
    assert not app.dev.paused and scene.updates <= 2 + app.timestep.max_steps
    app.audio.shutdown()


def test_paused_steps_leave_no_backlog() -> None:
    dev, timestep = devtools.DevTools(paused=True), FixedTimestep()
    assert dev.steps(timestep, 0.2) == 0 and timestep.accumulator == 0.0
    dev.handle_key(devtools.STEP_KEY)
    dev.handle_key(devtools.STEP_KEY)
    assert dev.steps(timestep, 0.0) == 2 and timestep.total_steps == 2
    assert not dev.handle_key(pygame.K_a)


def test_frame_statistics_and_memory() -> None:
    dev = devtools.DevTools()
    for ms in [5.0] * 98 + [20.0, 80.0]:
        dev.record(ms / 1000, sample_memory=False)
    median, p95, p99, worst = dev.frame_summary()
    assert median == 5.0 and p95 == 5.0 and p99 == 20.0 and worst == 80.0
    assert dev.graph_ceiling() == pytest.approx(4000 / 30)  # doubled until the 80 ms frame fits
    dev.record(1.2, sample_memory=False)  # a loading hitch is clipped, not allowed to flatten the graph
    assert dev.graph_ceiling() == pytest.approx(4000 / 30)
    dev.frame_ms.pop()
    assert dev.objects == 0  # memory is only sampled while the overlay shows
    dev.record(0.016, sample_memory=True)
    assert dev.objects > 1000 and len(dev.gc_runs) == 3
    rss = devtools.resident_bytes()
    assert rss is None or rss > 2 ** 20
    assert devtools.percentile([], 0.5) == 0.0
    assert len(dev.lines()) == 3 and "running" in dev.lines()[2]
    for _ in range(devtools.HISTORY * 2):
        dev.record(0.01, sample_memory=False)
    assert len(dev.frame_ms) == devtools.HISTORY


def test_the_overlay_draws_with_the_graph(tmp_path: Path) -> None:
    app, _ = make_app(tmp_path, dev=True)
    app.show_debug = True
    for _ in range(3):
        app.frame(1 / 60)
    app.canvas.bind(app.window.ui_surface)
    app._draw_diagnostics()
    app.audio.shutdown()
