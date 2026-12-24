"""The Lunar Frontier's integration route (SHR-023), flown end to end in one game, headless:

1. launch the game (the title's Sol shortcut); 2. fly past the Earth; 3. approach the Moon; 4. enter lunar
orbit; 5. descend toward the surface; 6. land safely; 7. leave the ship; 8. explore a crater; 9. return to the
ship; 10. take off; 11. travel into deep space; 12. observe the Milky Way; 13. save and restore.

Every step is simulated by the game's own physics and rules: the flyby by gravity, the approach by the warp
drive, the descent by a suicide-burn pilot on the main engine and then the hover hold, the walk by the
spacewalk's locomotion. Nothing is teleported except where the test says so (the start of the flyby).
"""

from __future__ import annotations

import math

import pytest

from starbound_remastered.core.app import App
from starbound_remastered.core.config import config_path, load_config
from starbound_remastered.core.saves import AUTOSAVE
from starbound_remastered.platform import current as current_platform
from starbound_remastered.scenes.solflight import SolFlightScene
from starbound_remastered.sim.sol import terrain
from starbound_remastered.sim.sol.bodies import BY_ID
from starbound_remastered.sim.sol.eva import BOARD_RANGE, HATCH, EvaControls
from starbound_remastered.sim.sol.flight import Controls6, from_axes
from starbound_remastered.sim.sol.landing import SAFE_TOUCHDOWN
from starbound_remastered.sim.sol.session import Arrived, SolSession, Touchdown, WarpDropped

DT = 1 / 60
SOL_DATE = 1798372800.0


def _len(v) -> float:  # type: ignore[no-untyped-def]
    return math.sqrt(sum(x * x for x in v))


def _sub(a, b):  # type: ignore[no-untyped-def]
    return tuple(a[i] - b[i] for i in range(3))


def _dot(a, b) -> float:  # type: ignore[no-untyped-def]
    return sum(a[i] * b[i] for i in range(3))


def _unit(v):  # type: ignore[no-untyped-def]
    n = _len(v)
    return tuple(x / n for x in v)


@pytest.fixture
def app(tmp_path):
    config = load_config(config_path(tmp_path), current_platform())
    application = App(config, tmp_path, seed=777, save_config_on_exit=False, sound=False, headless=True)
    application.init()
    yield application
    application.shutdown()


def _fly(world, s: SolSession, seconds: float, controls: Controls6 | None = None, until=None) -> list:  # type: ignore[no-untyped-def]
    events: list = []
    for _ in range(int(seconds / DT)):
        events += s.step(world, controls or Controls6(), DT)
        if until is not None and until():
            break
    return events


def _surface_frame(s: SolSession, body: str):  # type: ignore[no-untyped-def]
    """The ship's position and velocity relative to the ground under it, and the local up."""
    from starbound_remastered.sim.sol import ephemeris

    snap = s.snapshot[body]
    rel = _sub(s.ship.pos, snap.pos)
    surf = tuple(snap.vel[i] + ephemeris.surface_velocity(BY_ID[body], snap.axes, rel)[i] for i in range(3))
    return rel, _sub(s.ship.vel, surf), _unit(rel)


def test_the_lunar_frontier_route(app: App, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    # 1. Launch: the title screen's shortcut starts a pilot in the Solar System. It starts at the computer's
    # date; the test pins it (2026-12-27) so the Moon's geometry, and so every step below, is the same each run.
    import time as _time

    monkeypatch.setattr(_time, "time", lambda: SOL_DATE)
    from starbound_remastered.scenes.title import TitleScene
    from starbound_remastered.sim import story

    story.AUTO_START = False
    try:
        title = TitleScene(app)
        app.start(title)
        app.frame(DT)
        next(i for i in title.build_items() if i.key == "sol").action()
        app.scenes.apply_pending()
        scene = app.scenes.top
        assert isinstance(scene, SolFlightScene)
        for _ in range(5):
            app.frame(DT)
    finally:
        story.AUTO_START = True
        monkeypatch.undo()
    world = scene.world
    s = world.sol
    earth = BY_ID["earth"]

    # 2. Past the Earth: inbound from 80,000 km at 4 km/s, aimed 30,000 km off its centre. Gravity bends the
    # path into a hyperbola with its periapsis near 14,000 km, turning it by some 80 degrees.
    e = s.snapshot["earth"]
    side = _unit((-e.pos[1], e.pos[0], 0.0))
    inward = _unit(tuple(-x for x in e.pos))
    s.ship.pos = s.ship.prev_pos = tuple(e.pos[i] - inward[i] * 8.0e7 + side[i] * 3.0e7 for i in range(3))
    s.ship.vel = tuple(e.vel[i] + inward[i] * 4000.0 for i in range(3))
    s.ship.q = s.ship.prev_q = from_axes(inward, (0.0, 0.0, 1.0))
    s.ship.omega = (0.0, 0.0, 0.0)
    s._prev_snap = None
    s.target = "earth"
    v_in = _unit(_sub(s.ship.vel, e.vel))
    assert s.set_warp(4) == ""  # 100x
    closest = math.inf
    for _ in range(int(9 * 3600 / (100 * DT))):
        s.step(world, Controls6(), DT)
        d = _len(_sub(s.ship.pos, s.snapshot["earth"].pos))
        closest = min(closest, d)
        if closest < 5.0e7 and d > 8.0e7:  # past and away again
            break
    s.set_warp(0)
    v_out = _unit(_sub(s.ship.vel, s.snapshot["earth"].vel))
    assert 1.0e7 < closest < 2.0e7  # pulled in from the 30,000 km aim
    assert math.degrees(math.acos(max(-1.0, min(1.0, _dot(v_in, v_out))))) > 45.0  # deflected
    assert world.systems.hull.value == pytest.approx(world.systems.hull.capacity)
    _resupply(world)

    # 3-4. The Moon: the warp drive's approach drops into a circular orbit.
    s.target = "moon"
    assert s.engage_warp(world) == ""
    dropped = [ev for ev in _fly(world, s, 120.0, until=lambda: s.trip is None) if isinstance(ev, WarpDropped)]
    assert dropped and s.trip is None
    orbit = s.orbit("moon")
    assert s.reference == "moon" and orbit["e"] < 0.01
    for _ in range(3):
        app.frame(DT)  # the HUD and map draw in orbit
    _resupply(world)

    # 5. Descent: retrograde burns on the main engine whenever the speed exceeds what the engine can still stop
    # over the height left (a suicide-burn pilot), then the hover hold lowers the ship onto its gear.
    moon = BY_ID["moon"]
    if not s.gear_down:
        assert s.toggle_gear() == ""
    perf = s.performance(world)
    s.ship.assist, s.ship.hold = True, "retrograde"
    s.warp_index = 0
    # The deorbit burn: periapsis down to about 15 km.
    _fly(world, s, 15.0)  # turn to retrograde
    _fly(world, s, 120.0, Controls6(throttle=1.0), until=lambda: s.orbit("moon")["periapsis"] < moon.radius + 15_000)
    assert s.orbit("moon")["periapsis"] < moon.radius + 20_000
    # Coast down the transfer ellipse at 100x.
    assert s.set_warp(4) == ""
    _fly(world, s, 120.0, until=lambda: s.altitude < 40_000.0)
    s.set_warp(0)
    assert s.altitude < 45_000.0
    touch: list = []
    descent_start = s.t
    for _ in range(int(1200 / DT)):
        rel, vel, up = _surface_frame(s, "moon")
        alt = s.altitude
        speed = _len(vel)
        if alt > 600.0 or speed > 25.0:
            s.ship.hold = "retrograde"
            allowed = math.sqrt(2.0 * (perf.main * 0.5 - moon.gravity) * max(alt - 250.0, 0.0)) + 20.0
            aligned = _dot(_ship_forward(s), _unit(vel)) < -0.95
            throttle = 1.0 if speed > allowed and aligned else 0.0
            controls = Controls6(throttle=throttle)
        elif s.instruments.radar is not None and s.instruments.radar < 0.5:
            s.ship.hold = "stability"  # on the gear: thrusters off, let it settle
            controls = Controls6()
        else:
            s.ship.hold = "hover"
            radar = s.instruments.radar
            down = -1.0 if radar is None or radar > 80.0 else -0.35  # 4 m/s down, 1.4 m/s for the touchdown
            controls = Controls6(strafe=(0.0, 0.0, down))
        touch += [ev for ev in s.step(world, controls, DT) if isinstance(ev, Touchdown)]
        if s.landed is not None:
            break

    # 6. Landed safely on the gear.
    assert not world.systems.lost
    assert s.landed is not None and s.landed.body == "moon"
    assert touch and touch[-1].speed < SAFE_TOUCHDOWN
    assert s.t - descent_start < 600.0  # the descent from 40 km: deorbit coast excluded
    assert world.systems.hull.value == pytest.approx(world.systems.hull.capacity)
    assert "moon" in s.landings
    for _ in range(3):
        app.frame(DT)

    # 7. Outside.
    s.ship.hold = "stability"
    assert s.start_eva(world) == ""
    eva = s.eva
    start = eva.pos

    # 8. A crater: walk down to the lowest ground within 200 m (a crater floor) and take a sample there.
    crater = _nearest_crater(start, moon.radius)
    walked = _walk_to(world, s, crater, 15.0, 300.0)
    assert _flat_distance(eva.pos, crater) < 15.0, "never reached the crater floor"
    assert walked > 30.0 and len(s.footprints) > 10
    taken = eva.take_sample()
    assert taken and taken[0].kind != "warning"

    # 9. Back to the ladder and aboard.
    # Round the nose (forward, left in the ship's frame) to the ladder's foot, just clear of the hull beside
    # the hatch: the way a player walks round a ship rather than into it.
    def at(forward: float, left: float):  # type: ignore[no-untyped-def]
        return tuple(ship_pos[i] + axes[0][i] * forward + axes[1][i] * left for i in range(3))

    ship_pos, axes = s.ship_on_ground()
    if _dot(_sub(eva.pos, ship_pos), axes[1]) < HATCH[1]:  # not already on the hatch's side
        _walk_to(world, s, at(18.0, 0.0), 3.0, 200.0)
        _walk_to(world, s, at(14.0, 9.0), 3.0, 120.0)
    ladder = at(HATCH[0], HATCH[1] + BOARD_RANGE * 0.5)
    _walk_to(world, s, ladder, BOARD_RANGE * 0.3, 120.0)
    assert eva.near_hatch(*s.ship_on_ground())
    samples = len(eva.samples)
    assert s.board(world) == ""
    assert s.eva is None and samples == 1
    assert any("SAMPLE" in e.name for e in world.journal.entries.values())

    _resupply(world)

    # 10. Take off: the hover hold lifts the ship on its thrusters, then the main engine climbs away.
    up = _unit(_sub(s.ship.pos, s.snapshot["moon"].pos))
    s.ship.hold = "hover"
    _fly(world, s, 12.0, Controls6(strafe=(0.0, 0.0, 1.0)))
    assert s.landed is None and s.altitude > 30.0
    s.ship.hold = "radial-out"
    _fly(world, s, 6.0)
    _fly(world, s, 10.0, Controls6(throttle=1.0))
    assert s.altitude > 1000.0

    # 11. Deep space: climb clear, then the interstellar drive to Alpha Centauri.
    world.systems.fuel.add(100)
    world.systems.energy.add(100)
    s.ship.pos = s.ship.prev_pos = tuple(s.snapshot["moon"].pos[i] + up[i] * 2.0e9 for i in range(3))  # placed:
    s.ship.vel = s.snapshot["moon"].vel  # a long climb out of the Earth-Moon system, not flown here
    s._prev_snap = None
    _fly(world, s, DT)
    s.destination = "alpha-centauri"
    assert s.start_voyage(world) == ""
    arrived = [ev for ev in _fly(world, s, 40.0, until=lambda: s.system == "alpha-centauri" and s.voyage is None)
               if isinstance(ev, Arrived)]
    _fly(world, s, 0.5)
    assert arrived and s.system == "alpha-centauri"
    for _ in range(3):
        app.frame(DT)

    # 12. The Milky Way: the telescope on the galactic centre identifies Sagittarius A* and logs it.
    tel = scene.telescope
    scene.toggle_telescope()
    tel.zoom_index = 1
    tel.point_at(tel.direction_of(s, scene.catalogue(), "sgr-a"))
    tel.tracking = "sgr-a"
    for _ in range(int(1.5 / DT)):
        app.frame(DT)
    assert tel.identified is not None and tel.identified.key == "sgr-a"
    assert any("SAGITTARIUS" in e.name for e in world.journal.entries.values())
    scene.toggle_telescope()

    # 13. Save and restore.
    from starbound_remastered.scenes.saves import start_loaded_game

    journal = set(world.journal.entries)
    assert scene.autosave()
    assert start_loaded_game(app, AUTOSAVE) is None
    app.scenes.apply_pending()
    top = app.scenes.top
    assert isinstance(top, SolFlightScene) and top is not scene
    back = top.world.sol
    assert back.system == "alpha-centauri" and "alpha-centauri" in back.visited
    assert back.landings == s.landings
    assert set(top.world.journal.entries) == journal
    assert back.t == pytest.approx(s.t)
    assert _len(_sub(back.ship.pos, s.ship.pos)) < 1.0
    app.frame(DT)


def _flat_distance(a, b) -> float:  # type: ignore[no-untyped-def]
    """Distance along the ground (heights ignored)."""
    up = _unit(a)
    d = _sub(b, a)
    return _len(_sub(d, tuple(x * _dot(d, up) for x in up)))


def _walk_to(world, s: SolSession, goal, within: float, seconds: float) -> float:  # type: ignore[no-untyped-def]
    """Walk the astronaut to ``goal`` (body-fixed) as a player would: face it, lope when far, and side-step
    round whatever stops progress (a rock or a slope too steep to climb). Returns the distance covered."""
    eva = s.eva
    walked = 0.0
    detour = 0.0
    side = 1.0
    attempts = 0
    check_pos, check_t = eva.pos, 0.0
    for k in range(int(seconds / DT)):
        if _flat_distance(eva.pos, goal) < within:
            break
        up = _unit(eva.pos)
        to = _sub(goal, eva.pos)
        flat = _unit(_sub(to, tuple(x * _dot(to, up) for x in up)))
        if detour > 0.0:  # turn 70 degrees off the line for a while
            across = (up[1] * flat[2] - up[2] * flat[1], up[2] * flat[0] - up[0] * flat[2], up[0] * flat[1] - up[1] * flat[0])
            c, sn = math.cos(math.radians(70)), math.sin(math.radians(70)) * side
            flat = _unit(tuple(flat[i] * c + across[i] * sn for i in range(3)))
            detour -= DT
        eva.heading = flat
        before = eva.pos
        far = _flat_distance(eva.pos, goal) > 20.0
        s.step(world, Controls6(), DT, EvaControls(forward=1.0, lope=far))
        walked += _len(_sub(eva.pos, before))
        if k * DT - check_t >= 2.0:  # under a metre in two seconds: stuck
            if _flat_distance(eva.pos, check_pos) < 1.0 and detour <= 0.0:
                attempts += 1  # try either side in turn, each time for longer, so detours can't cancel out
                detour, side = 2.0 + 2.0 * attempts, -side
            check_pos, check_t = eva.pos, k * DT
    for _ in range(int(4 / DT)):  # stop and stand (a lope is mostly in the air)
        s.step(world, Controls6(), DT, EvaControls())
        if eva.grounded:
            break
    assert eva.grounded
    return walked


def _resupply(world) -> None:  # type: ignore[no-untyped-def]
    """Top up the ship's fuel and power between stages (in play the refinery, scooping and stations do this),
    so each stage starts from the same state. Oxygen is not topped up: Sol's closed-loop life support must
    carry the crew through the whole route by itself. The ship must not have been lost before it."""
    assert not world.systems.lost
    assert world.systems.oxygen.fraction > 0.9, world.systems.oxygen.value
    for gauge in (world.systems.fuel, world.systems.energy):
        gauge.add(gauge.capacity)


def _ship_forward(s: SolSession):  # type: ignore[no-untyped-def]
    from starbound_remastered.sim.sol.flight import qrotate

    return qrotate(s.ship.q, (1.0, 0.0, 0.0))


def _nearest_crater(start, radius: float):  # type: ignore[no-untyped-def]
    """The floor of a crater 40-200 m from ``start`` (body-fixed): the lowest point of the terrain's own height
    field in that ring."""
    import numpy as np

    up = np.array(_unit(start))
    a = np.cross(up, [0.0, 0.0, 1.0])
    if np.linalg.norm(a) < 0.1:
        a = np.cross(up, [1.0, 0.0, 0.0])
    a /= np.linalg.norm(a)
    b = np.cross(up, a)
    best, best_h = None, math.inf
    for r_m in np.linspace(40.0, 200.0, 12):
        for ang in np.linspace(0.0, 2 * math.pi, 24, endpoint=False):
            d = up * radius + (a * math.cos(ang) + b * math.sin(ang)) * r_m
            d /= np.linalg.norm(d)
            h = float(terrain.heights(d[None, :])[0])
            if h < best_h:
                best, best_h = d, h
    assert best is not None
    return tuple(float(x) * radius for x in best)
