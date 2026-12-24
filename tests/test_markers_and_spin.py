"""Fixes after 1.5.0: HUD markers that jumped about at real scale, and planets that spun once a minute."""

from __future__ import annotations

import math

import pytest

from starbound_remastered.gfx.camera import look_view
from starbound_remastered.sim.universe.starsystem import (
    TIDAL_LOCK_ORBIT,
    rotation_angle,
    rotation_period,
)
from starbound_remastered.sim.world import SpaceWorld, contents_of

HOUR, DAY = 3600.0, 86400.0


@pytest.fixture
def world() -> SpaceWorld:
    return SpaceWorld(seed=4242)


def test_edge_arrows_turn_smoothly_round_the_camera() -> None:
    """A target circling the camera at eye height: the edge arrow's direction never jumps (it used to flip
    from one side of the screen to the other as the target crossed the camera's side plane)."""
    view = look_view((0.0, 20.0, 0.0), (0.0, 20.0, -100.0), 60.0, (1600, 900))
    previous = None
    for k in range(721):
        a = math.radians(k * 0.5)
        x, y = math.sin(a) * 300.0, -math.cos(a) * 300.0  # plane (x, y) -> camera-relative (x, h, y)
        dx, dy, on = view.screen_direction(x, y, 20.0)
        assert abs(math.hypot(dx, dy) - 1.0) < 1e-9
        if on:  # on screen it gets a diamond, not an edge arrow
            previous = None
            continue
        if previous is not None:
            assert math.hypot(dx - previous[0], dy - previous[1]) < 0.2, k
        previous = (dx, dy)
    # In front and to the right: points right; behind: leans to the bottom edge.
    assert view.screen_direction(300.0, -100.0, 20.0)[0] > 0.9
    assert view.screen_direction(0.0, 300.0, 20.0)[1] > 0.9


def test_story_marker_follows_the_drawn_station(world: SpaceWorld) -> None:
    """Markers on orbiting bodies are placed at the time the scene is drawn at (interpolated between physics
    steps), not at the last step: at real scale a station moves ~200 m a step, so the marker jumped about
    whenever the screen's refresh rate differed from the simulation's."""
    from starbound_remastered.sim.ship import ShipControls

    world.story.enabled = True
    for _ in range(3):
        world.step(ShipControls(), 1 / 60)
    found = world.find_station(world.home_station.id)
    assert found is not None
    system, station = found
    for alpha in (0.0, 0.3, 0.9):
        t = world.render_time(alpha)
        expected = station.position(system.pos, t)
        wp = world.story.waypoint(world.story.current_step.target) if world.story.current_step else None
        if wp is not None and wp.kind == "station" and wp.id == station.id:
            assert world.story.target_position(world, t).distance_to(expected) < 1e-6
        assert world.mission_target_position.__code__.co_varnames[:3] == ("self", "mission", "at")
    # Between two steps the station moves far enough for the old behaviour to show.
    a = station.position(system.pos, world.render_time(0.0))
    b = station.position(system.pos, world.render_time(1.0))
    assert a.distance_to(b) > 50.0


def test_planets_turn_in_hours_and_moons_are_locked(world: SpaceWorld) -> None:
    periods = []
    for system in world.nearby_systems():
        for planet in contents_of(system).planets:
            p = rotation_period(planet)
            if abs(planet.orbit.radius) < TIDAL_LOCK_ORBIT:
                assert p == planet.orbit.period
            elif planet.profile is not None and planet.profile.planet_type == "gaseous":
                assert 9 * HOUR <= p <= 17 * HOUR
            else:
                assert 16 * HOUR <= p <= 40 * HOUR or -250 * DAY <= p <= -100 * DAY
            periods.append(p)
            for moon in planet.moons:
                assert rotation_period(moon) == moon.orbit.period
    assert periods
    # Slow: no planet turns more than a few degrees a minute (the old spin was a turn every 1.4-2.6 min).
    planet = next(p for s in world.nearby_systems() for p in contents_of(s).planets)
    turn = (rotation_angle(planet, 60.0) - rotation_angle(planet, 0.0)) % (2 * math.pi)
    assert min(turn, 2 * math.pi - turn) < math.radians(1.0)
    assert rotation_angle(planet, 1234.5) == rotation_angle(planet, 1234.5)


def test_nvidia_prime_laptops_draw_on_the_nvidia_gpu(tmp_path) -> None:  # type: ignore[no-untyped-def]
    from starbound_remastered.core import gpu

    drm = tmp_path / "drm"
    for card, vendor in (("card0", "0x8086"), ("card1", "0x10de"), ("card1-eDP-1", "")):
        (drm / card / "device").mkdir(parents=True)
        if vendor:
            (drm / card / "device" / "vendor").write_text(vendor + "\n")
    proc = tmp_path / "version"
    proc.write_text("NVRM")
    lib = tmp_path / "libGLX_nvidia.so.0"
    lib.write_text("")
    assert gpu.display_gpu_vendors(drm) == ["0x8086", "0x10de"]
    assert gpu.offload_available(drm, proc, (str(lib),))
    available = lambda: gpu.offload_available(drm, proc, (str(lib),))  # noqa: E731
    env: dict[str, str] = {}
    assert gpu.prefer_discrete(env, "linux", available) and env["__GLX_VENDOR_LIBRARY_NAME"] == "nvidia"
    # Never overrides a choice already made, the opt-out, other systems, or desktops with one GPU.
    for given in ({"DRI_PRIME": "1"}, {"SBH_GPU": "integrated"}, {"__NV_PRIME_RENDER_OFFLOAD": "0"}):
        env = dict(given)
        assert not gpu.prefer_discrete(env, "linux", available) and "__GLX_VENDOR_LIBRARY_NAME" not in env
    assert not gpu.prefer_discrete({}, "win32", available)
    (drm / "card0" / "device" / "vendor").write_text("0x10de\n")
    assert not gpu.offload_available(drm, proc, (str(lib),))
    proc.unlink()
    assert not gpu.offload_available(drm, proc, (str(lib),))
