"""The landing cutscene: its timeline, first-landing detection, locked controls, skipping, boarding."""

from __future__ import annotations

import pygame
import pytest

from starbound_remastered.gfx import meshes
from starbound_remastered.scenes.arrival import MAX_AIRTIME, Timeline, airtime, jump_speed
from starbound_remastered.sim.surface.session import SurfaceControls

from test_scenes_surface import DT, app, flight, land, step  # noqa: F401  (fixtures)


# Timeline ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("g", [0.12, 0.45, 1.0, 1.6])
def test_timeline_lengths(g):
    first, again = Timeline(True, g, 6.3), Timeline(False, g, 6.3)
    assert 8.5 <= first.end <= 10.6
    assert 3.5 <= again.end <= 5.5
    names = [n for _, n in first.beats]
    for beat in ("touchdown", "canopy", "climb", "crouch", "jump", "land", "look", "step", "card", "end"):
        assert beat in names
    times = [t for t, _ in first.beats]
    assert times == sorted(times)
    assert "card" not in [n for _, n in again.beats]


def test_jump_is_ballistic_and_capped():
    light, heavy = Timeline(True, 0.3, 6.3), Timeline(True, 1.5, 6.3)
    assert light.air <= MAX_AIRTIME + 1e-6
    assert heavy.air < light.air
    # Off the hull, up, and down to the ground at the landing time.
    t = heavy.jump_at + heavy.air * 0.3
    _, up, _ = heavy.jump(t)
    assert up > 0.0
    u, up_end, _ = heavy.jump(heavy.land_at - 1e-4)
    assert u == pytest.approx(1.0, abs=0.01)
    assert up_end == pytest.approx(-6.3, abs=0.05)
    # Speed is only lowered where the fall would drag on.
    assert jump_speed(6.3, 1.5 * 34) > jump_speed(6.3, 0.2 * 34)
    assert airtime(6.3, jump_speed(6.3, 0.3 * 34), 0.3 * 34) <= MAX_AIRTIME + 1e-6


def test_ship_settles_and_canopy_opens_in_order():
    cut = Timeline(True, 1.0, 6.3)
    assert cut.ship_lift(0.0) > 40.0
    assert abs(cut.ship_lift(cut.touch + 2.0)) < 0.05
    assert cut.jets(0.5) > 0.5 and cut.jets(cut.touch + cut.spool + 0.1) == 0.0
    assert cut.canopy(cut.canopy_at - 0.01) == 0.0 and cut.canopy(cut.canopy_at + cut.canopy_len) == 1.0
    assert not cut.explorer_shown(cut.climb_at - 0.2) and cut.explorer_shown(cut.climb_at + 0.01)
    assert cut.awe(cut.shade_at + 0.5) > 0.5
    assert Timeline(False, 1.0, 6.3).awe(3.0) == 0.0


# The scene -----------------------------------------------------------------------------------------------
def test_first_landing_plays_the_discovery_and_locks_controls(app, flight):  # noqa: F811
    reading, _, surface = land(app, flight, skip=False)
    assert surface.first_landing and surface.cutting
    assert surface.cut.first
    assert not any("LANDED ON" in t.text for t in surface.toasts)
    assert any("LANDED ON" in t.text for t in surface._held_toasts)
    # Movement input is ignored while the cutscene runs; the session doesn't step.
    surface.read_controls = lambda: SurfaceControls(up=True, speed=1.5)
    clock = surface.session.time if hasattr(surface.session, "time") else None
    surface.handle_action("cargo")  # (not a skip key: ignored)
    surface.handle_action("map")
    step(app, 30)
    assert surface.cutting and app.scenes.top is surface
    if clock is not None:
        assert surface.session.time == clock
    # Played through, control is handed back where the explorer stands.
    surface.read_controls = lambda: SurfaceControls()
    for _ in range(int(surface.cut.end / DT) + 10):
        step(app)
    assert not surface.cutting
    assert any("LANDED ON" in t.text for t in surface.toasts)
    ex = surface.session.explorer
    assert ex.pos.distance_to(surface.session.ship_pos) > 6.0


@pytest.mark.parametrize("how", ["leap", "ui_confirm", "pause", "click"])
def test_skip_jumps_to_the_end_state(app, flight, how):  # noqa: F811
    _, _, surface = land(app, flight, skip=False)
    step(app, 20)
    if how == "click":
        assert surface.handle_mouse(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(10, 10)))
    else:
        surface.handle_action(how)
    assert not surface.cutting
    assert surface.canopy_open() == 1.0
    assert any("NEW WORLD DISCOVERED" in t.text for t in surface.toasts)
    assert any("LANDED ON" in t.text for t in surface.toasts)
    # The skip key doesn't also act in play: no pause menu, and the explorer is free.
    assert app.scenes.top is surface
    surface.read_controls = lambda: SurfaceControls(up=True)
    before = surface.session.explorer.pos.copy()
    step(app, 20)
    assert surface.session.explorer.pos.distance_to(before) > 0.5


def test_revisit_is_short_and_has_no_card(app, flight):  # noqa: F811
    from starbound_remastered.scenes.surface import TakeoffScene

    reading, _, surface = land(app, flight)
    session = surface.session
    session.explorer.pos.update(session.ship_pos)
    session.explorer.prev_pos.update(session.ship_pos)
    surface.handle_action("interact")
    assert surface.cutting and surface.canopy_open() == 1.0
    for _ in range(600):
        if isinstance(app.scenes.top, TakeoffScene):
            break
        step(app)
    assert isinstance(app.scenes.top, TakeoffScene)
    assert surface.canopy_open() == 0.0  # closed for the take-off
    for _ in range(2000):
        step(app)
        if app.scenes.top is flight:
            break
    assert app.scenes.top is flight
    _, _, again = land(app, flight, skip=False)
    assert again.reading.id == reading.id
    assert not again.first_landing and not again.cut.first
    assert again.cut.end <= 6.2
    again.handle_action("leap")
    assert not any("NEW WORLD DISCOVERED" in t.text for t in again.toasts)


def test_cutscene_off_gives_control_at_once(app, flight):  # noqa: F811
    from starbound_remastered.scenes.surface import SurfaceScene

    _, landing, surface = land(app, flight)
    plain = SurfaceScene(app, flight, surface.reading, surface.region, landing.builder.result, cutscene=False)
    assert not plain.cutting


# The ship model ------------------------------------------------------------------------------------------
def test_player_ship_is_unchanged_and_canopy_is_separable():
    whole = meshes.player_ship()
    bare = meshes.player_ship(canopy=False)
    canopy = meshes.ship_canopy()
    assert len(whole.vertices) == len(bare.vertices) + len(canopy.vertices)
    landed, opened = meshes.landed_ship(), meshes.landed_ship(canopy=False)
    assert len(opened.vertices) > len(landed.vertices) - len(canopy.vertices)  # the cockpit tub is inside
    assert 1.4 < meshes.CANOPY_OPEN < 2.3
