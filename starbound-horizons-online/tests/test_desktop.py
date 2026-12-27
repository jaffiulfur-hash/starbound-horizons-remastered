"""The desktop client, pressed and typed into like a person would (without a display: SDL's dummy driver draws to memory)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pygame  # noqa: E402

from devtools.desktop_pilot import Hands  # noqa: E402
from devtools.stack import ROOT, Stack  # noqa: E402
from starbound_online.client import autopilot  # noqa: E402
from starbound_online.client.core import EMPTY_SAVE, merge_saves  # noqa: E402
from starbound_online.client.main import App  # noqa: E402
from starbound_online.client.store import Store  # noqa: E402
from starbound_online.client.tutorial import STEPS  # noqa: E402
from starbound_online.client.ui import BASE_H, BASE_W  # noqa: E402


@pytest.fixture
def app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("SHO_DATA_DIR", str(tmp_path))
    pygame.init()
    a = App(Store("t", use_keyring=False), "http://127.0.0.1:9")  # nothing answers there
    yield a
    a.close()


def key(code: int, mod: int = 0) -> None:
    pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=code, mod=mod, unicode=""))


def test_offline_says_so_and_offers_what_still_works(app):
    hands = Hands(app)
    hands.until(lambda: app.errors.get("connect"), 15)
    hands.frames(2)
    assert "Try again" in app.ui.hits
    hands.press("Take a tutorial offline")
    assert app.flight is not None


@pytest.mark.parametrize("mode", ["blackout", "heist", "ranked"])
def test_each_tutorial_can_be_finished(app, mode):
    """A script flies it; every step has to recognise what it asked for."""
    hands = Hands(app, fps=0)
    app.start_tutorial(mode)
    t = app.tutorial
    s = t.session
    s.pilot = lambda x: autopilot.fly(x)
    clock = time.monotonic()
    seen = set()
    for _ in range(9000):
        clock += 1 / 30
        s.update(clock)
        # the script never stops or fires on request, so those two steps get a hand
        text = t.steps[t.at][0]
        seen.add(t.at)
        if "to stop" in text:
            s.pilot = lambda x: (16, 0)
            t.since -= 1
        elif "Aim with" in text:
            s.pilot = lambda x: (32, 0)
        elif "armoury" in text or "place you" in text or "come straight back" in text:
            t.next_pressed = True
        else:
            s.pilot = lambda x: autopilot.fly(x)
        if t.woken:
            t.since -= 1
        t.update(s.client.view(clock))
        if t.done:
            break
    assert t.done and seen == set(range(len(STEPS[mode])))
    hands.frames(3)
    hands.press("Back to the station")
    assert app.tutorial is None


def test_everything_can_be_reached_from_the_keyboard(app):
    hands = Hands(app)
    app.go("signin")
    hands.frames(2)
    for name in ("account:in", "account:new", "email"):
        key(pygame.K_TAB)
        hands.frames(1)
        assert app.ui.focus == name
    pygame.event.post(pygame.event.Event(pygame.TEXTINPUT, text="me@test.exampleX"))
    hands.frames(1)
    key(pygame.K_BACKSPACE)
    hands.frames(1)
    assert app.ui.fields["email"].text == "me@test.example"


def test_controls_can_be_changed_and_are_kept(app, tmp_path):
    hands = Hands(app)
    app.go("signin")
    hands.press("Settings")
    hands.press("settings:keys")
    hands.press("bind:brake")
    key(pygame.K_SPACE)
    hands.frames(2)
    assert app.bindings["brake"] == "space"
    assert json.loads((tmp_path / "t" / "settings.json").read_text())["keys"] == {"brake": "space"}
    hands.press("bind:fire")
    key(pygame.K_ESCAPE)
    hands.frames(2)
    assert app.bindings["fire"] == "mouse 1" and app.screen == "settings"
    hands.press("Back to the usual keys")
    assert app.bindings["brake"] == "left shift"


@pytest.mark.parametrize("size", [(1280, 720), (1920, 1080), (1024, 768), (2560, 1080), (880, 495)])
def test_every_window_shape_has_room(app, size):
    """Nothing pressable falls outside the window, whatever its shape."""
    app.size = size
    app.window()
    app.ui.resize(pygame.display.get_surface())
    assert app.ui.w >= BASE_W - 1 and app.ui.h >= BASE_H - 1
    hands = Hands(app)
    for screen in ("signin", "connect"):
        app.go(screen)
        hands.frames(2)
        for name, rect in app.ui.hits.items():
            assert pygame.Rect(0, 0, *size).contains(rect), (screen, name, rect)


def test_two_devices_changes_are_joined():
    base = {**EMPTY_SAVE, "loadouts": [{"name": "a", "x": 1}, {"name": "b", "x": 1}]}
    mine = {"preferences": {**base["preferences"], "hud_scale": 1.2}, "tutorials": {"heist": True}, "loadouts": [{"name": "a", "x": 2}]}
    theirs = {"preferences": {**base["preferences"], "palette": "contrast"}, "tutorials": {"blackout": True}, "loadouts": [*base["loadouts"], {"name": "c", "x": 3}]}
    out = merge_saves(mine, base, theirs)
    assert out["preferences"]["hud_scale"] == 1.2 and out["preferences"]["palette"] == "contrast"
    assert out["tutorials"] == {"blackout": True, "heist": True}
    assert out["loadouts"] == [{"name": "a", "x": 2}, {"name": "c", "x": 3}]


def test_two_desktop_clients_fly_the_first_milestone(database, tmp_path):
    """Two separate game processes: accounts, pilots, Iceland, a crew, a real peer session, a rescue, home again."""
    stack = Stack(tmp_path / "stack", database, base=7000 + int(os.environ.get("SHO_TEST_PORTS", 7)) * 100, turn=False)
    env = {**os.environ, "PYTHONPATH": str(ROOT), "SHO_DATA_DIR": str(tmp_path / "data")}
    code, run = tmp_path / "code", os.getpid()
    try:
        stack.start()
        procs = [subprocess.Popen(
            [sys.executable, "-m", "devtools.desktop_pilot", "--server", stack.url, "--mail", f"http://127.0.0.1:{stack.mail_http}", "--profile", f"d{i}",
             "--email", f"d{i}-{run}@test.example", "--callsign", f"Desk {i} {run}", "--code-file", str(code), *(["--lead", "2", "--tour"] if not i else [])],
            cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) for i in range(2)]
        said = [p.communicate(timeout=150)[0] for p in procs]
        assert [p.returncode for p in procs] == [0, 0], said
        results = [json.loads(s.strip().splitlines()[-1]) for s in said]
        assert results[0]["match"] == results[1]["match"] and all(r["verified"] and r["outcome"] == "success" and r["xp"] for r in results)
        assert {r["hosted"] for r in results} == {True, False}
    finally:
        stack.stop()
