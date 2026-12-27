"""The warp drive's effects: what they remember between frames, and that both kinds of flight ask for them."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest

from starbound_remastered.gfx import mathx, warpfx
from starbound_remastered.gfx.warpfx import WarpState, adaptation, flow_speed, rings, sky_beta


def test_the_tunnel_never_jumps_when_the_speed_changes():
    state = WarpState(time=100.0)
    last, t = state.flow, 100.0
    for speed in (0.0, 1e3, 3e11, 3e11, 5.0, 1e8):
        t += 1 / 60
        state.step(t, speed, True, 1.0)
        assert 0 < state.flow - last <= flow_speed(speed) / 60 + 1e-9 < 30.0
        last = state.flow
    state.step(t, 1e9, True, 1.0)  # paused: the clock stands still, and so does the tunnel
    assert state.flow == last


def test_the_rings_burst_once_on_the_way_in_and_out():
    state = WarpState()
    state.step(0.1, 0.0, False, 0.3)
    assert rings(state) == ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    state.step(0.2, 1e6, True, 0.5)
    state.step(0.3, 1e6, True, 0.6)
    entry, leave = rings(state)
    assert entry[2] > 0 and entry[1] < 0 and leave[2] == 0  # back along the hull
    for i in range(20):
        state.step(0.4 + i * 0.1, 1e6, True, 1.0)
    assert rings(state)[0][2] == 0
    state.step(2.4, 0.0, False, 1.0)
    state.step(2.5, 0.0, False, 0.8)
    entry, leave = rings(state)
    assert entry[2] == 0 and leave[2] > 0 and leave[1] > 0  # and ahead of it


def test_the_sky_and_the_eye_are_as_ever_out_of_warp():
    assert sky_beta(0.0) == sky_beta(0.35) == 0.0 and sky_beta(1.0) == pytest.approx(warpfx.SKY_BETA)
    assert adaptation(0.0, 16.0) == (1.0, 16.0) and adaptation(1.0, 16.0) == (1.0, 1.0)


class _Renderer:
    def __init__(self) -> None:
        self.tunnels: list = []

    def warp_tunnel(self, *args) -> None:
        self.tunnels.append(args)

    def glow(self, *args) -> None: ...

    def beam(self, *args, **kwargs) -> None: ...


@pytest.mark.parametrize("phase, level, drawn", [("", 0.0, False), ("align", 0.0, False), ("spool", 0.2, True),
                                                 ("travel", 1.0, True)])
def test_six_axis_flight_shows_it_along_the_nose(phase, level, drawn):
    trip = SimpleNamespace(phase=phase, timer=0.45, speed=1e9) if phase else None
    scene = SimpleNamespace(time=5.0, warp_level=level, world=SimpleNamespace(sol=SimpleNamespace(trip=trip)))
    r = _Renderer()
    model = mathx.rotate_z(0.7)
    warpfx.draw_sol(r, scene, None, model)
    assert bool(r.tunnels) is drawn
    if drawn:
        _, axis, tunnel, spool, *_ = r.tunnels[0]
        assert math.dist(axis, mathx.transform(model, (1.0, 0.0, 0.0))[:3]) < 1e-9
        assert (tunnel == 0.0 and spool == pytest.approx(0.5)) if phase == "spool" else (tunnel == 1.0 and spool == 0.0)
