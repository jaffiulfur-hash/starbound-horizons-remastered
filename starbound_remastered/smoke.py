"""Real-GPU smoke test and benchmark.

    python -m starbound_remastered.smoke --out .smoke            # every screen, screenshots + checks
    python -m starbound_remastered.smoke --bench 30 --out .bench # scripted flight, frame-time statistics
    python -m starbound_remastered.smoke --bench 30 --route sol  # the same in the Solar System

Each smoke stage builds the scenes it needs on a real OpenGL window, runs frames, saves a PNG, and checks
the image is not blank. Results go to ``<out>/report.json``. Uses a throwaway data directory inside
``<out>``, never the player's own.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform as py_platform
import shutil
import sys
import time
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

SEED = 4242


def _make_app(data: Path, size: tuple[int, int], display: dict[str, Any] | None = None):  # type: ignore[no-untyped-def]
    from starbound_remastered.core.app import App
    from starbound_remastered.core.config import config_path, load_config
    from starbound_remastered.platform import current

    data.mkdir(parents=True, exist_ok=True)
    disp = {"width": size[0], "height": size[1], "fullscreen": False, "vsync": False, "fps_cap": 240}
    disp.update(display or {})
    (data / "config.json").write_text(json.dumps({"gameplay": {"pause_on_focus_loss": False}, "display": disp}))
    config = load_config(config_path(data), current())
    app = App(config, data, seed=SEED, save_config_on_exit=False, sound=False, platform=current())
    app.init()
    return app


def _run(app, frames: int) -> list[float]:  # type: ignore[no-untyped-def]
    times = []
    for _ in range(frames):
        t0 = time.perf_counter()
        app.frame(1 / 60)
        times.append((time.perf_counter() - t0) * 1000)
    return times


def _flight(app):  # type: ignore[no-untyped-def]
    from starbound_remastered.scenes.flight import FlightScene

    scene = FlightScene(app, SEED)
    app.scenes.reset(scene)
    app.scenes.apply_pending()
    return scene


def _sunlit_view(scene, radii: float = 2.6):  # type: ignore[no-untyped-def]
    """Put the ship on the day side of the home station's planet, moving with it, nose towards it: at real
    scale the start (beside the station) can be on the night side, and a screenshot of that is all black."""
    import math

    from starbound_remastered.sim.ship import ShipControls

    world = scene.world
    contents = world.system_contents(world.home)
    station_pos = world.home_station.position(world.home_pos, world.elapsed)
    planet = min(contents.planets, key=lambda p: p.position(world.home_pos, world.elapsed).distance_to(station_pos))
    centre = planet.position(world.home_pos, world.elapsed)
    sunward = (world.home_pos - centre).normalize().rotate(28)  # a little off the sub-solar point: a crescent edge
    ship = world.ship
    ship.pos.update(centre + sunward * planet.radius * radii)
    ship.prev_pos.update(ship.pos)
    ship.vel.update(planet.velocity(world.elapsed))
    ship.angle = ship.prev_angle = math.atan2(-sunward.y, -sunward.x)
    scene.camera.snap_to(ship.pos.x, ship.pos.y, ship.angle)
    world.rebase(force=True)
    scene._follow_origin()
    scene.read_controls = lambda: ShipControls()
    return scene


def image_stats(path: Path) -> dict[str, Any]:
    """Distinct colours and mean brightness of a saved screenshot (blank-frame check)."""
    import pygame

    surf = pygame.image.load(str(path))
    w, h = surf.get_size()
    data = pygame.image.tobytes(surf, "RGB")
    step = max(1, (w * h) // 20000) * 3
    samples = {data[i:i + 3] for i in range(0, len(data) - 2, step)}
    values = data[::step]
    return {"distinct_colours": len(samples), "mean": round(sum(values) / max(1, len(values)), 2), "size": [w, h]}


# Stages: name -> setup(app) returning the number of frames to run before the screenshot.
def stage_title(app) -> int:  # type: ignore[no-untyped-def]
    from starbound_remastered.scenes.title import TitleScene

    app.scenes.reset(TitleScene(app))
    return 90


def stage_flight(app) -> int:  # type: ignore[no-untyped-def]
    from starbound_remastered.sim.ship import ShipControls

    scene = _sunlit_view(_flight(app))
    scene.read_controls = lambda: ShipControls(thrust=True, mine=True)
    return 150


def stage_pause(app) -> int:  # type: ignore[no-untyped-def]
    from starbound_remastered.scenes.pause import PauseScene

    scene = _sunlit_view(_flight(app))
    _run(app, 20)
    app.scenes.push(PauseScene(app, scene))
    return 30


def stage_photo(app) -> int:  # type: ignore[no-untyped-def]
    scene = _sunlit_view(_flight(app))
    _run(app, 20)
    scene.open_photo()
    app.scenes.apply_pending()
    photo = app.scenes.top
    photo.yaw, photo.pitch, photo.roll, photo.distance, photo.bars = 2.2, 0.25, 0.1, 32.0, True
    photo.pan = [0.4, -0.1]
    return 10


def stage_paint(app) -> int:  # type: ignore[no-untyped-def]
    from starbound_remastered.scenes.paint import PaintScene

    frames = stage_station(app)
    app.scenes.apply_pending()
    _run(app, 90)  # past the fade in
    paint = PaintScene(app, app.scenes.top)
    paint.menu.select_key("aurora")
    paint.preview()
    app.scenes.push(paint)
    return frames


def stage_milestones(app) -> int:  # type: ignore[no-untyped-def]
    from starbound_remastered.scenes.journal import PAGES, JournalScene

    scene = _flight(app)
    scene.world.milestones.kills = 7
    scene.world.milestones.check(scene.world)
    journal = JournalScene(app, scene)
    journal.page = PAGES.index("milestones")
    app.scenes.push(journal)
    return 20


def stage_warp(app) -> int:  # type: ignore[no-untyped-def]
    """In warp across the home system: the tunnel, the bubble and the ring of engaging."""
    from starbound_remastered.sim import warp

    scene = _sunlit_view(_flight(app))
    world = scene.world
    planets = world.system_contents(world.home).planets
    far = max(planets, key=lambda p: p.position(world.home_pos, world.elapsed).distance_to(world.ship.pos))
    centre = far.position(world.home_pos, world.elapsed)
    refused = warp.start(world, centre + (world.ship.pos - centre).normalize() * far.radius * 3, far.name)
    if refused:
        raise RuntimeError(refused)
    for _ in range(300):
        if world.warp.in_warp:
            return 25
        app.frame(1 / 60)
    raise RuntimeError("the warp never engaged")


def stage_sol_warp(app) -> int:  # type: ignore[no-untyped-def]
    """In warp from Saturn to Jupiter."""
    scene = _sol(app)
    _sol_place(scene, "saturn", 7.0e8, 30.0, lift=-14.0)
    session = scene.world.sol
    session.target = "jupiter"
    refused = session.engage_warp(scene.world)
    if refused:
        raise RuntimeError(refused)
    for _ in range(1500):
        if session.trip is not None and session.trip.phase == "travel":
            return 40
        scene.update(1 / 60)
    raise RuntimeError("the warp never engaged")


def stage_navmap(app) -> int:  # type: ignore[no-untyped-def]
    from starbound_remastered.scenes.navmap import NavMapScene

    scene = _flight(app)
    _run(app, 5)
    app.scenes.push(NavMapScene(app, scene))
    return 60


def stage_station(app) -> int:  # type: ignore[no-untyped-def]
    from starbound_remastered.scenes.station import StationScene

    scene = _flight(app)
    world = scene.world
    system = world.home if world.home is not None else world.current_system()
    contents = world.system_contents(system)
    app.scenes.push(StationScene(app, scene, system, contents.stations[0]))
    return 90


def stage_surface(app) -> int:  # type: ignore[no-untyped-def]
    """Land on the first landable world near the start and walk onto the surface."""
    from starbound_remastered.scenes.surface import LandingScene, SurfaceScene

    scene = _flight(app)
    world = scene.world
    reading = None
    for system in world.nearby_systems():
        for planet in world.system_contents(system).planets:
            for body in (planet, *planet.moons):
                if body.profile is not None and body.profile.landable:
                    reading = world.find_world(body.id)
                    break
            if reading is not None:
                break
        if reading is not None:
            break
    if reading is None:
        raise RuntimeError("no landable world near the start")
    app.scenes.push(LandingScene(app, scene, reading, 0))
    app.scenes.apply_pending()
    for _ in range(900):
        if isinstance(app.scenes.top, SurfaceScene):
            break
        app.frame(1 / 60)
    if not isinstance(app.scenes.top, SurfaceScene):
        raise RuntimeError("the landing never reached the surface")
    return 90


def stage_inventory(app) -> int:  # type: ignore[no-untyped-def]
    from starbound_remastered.scenes.inventory import InventoryScene

    scene = _flight(app)
    app.scenes.push(InventoryScene(app, scene.world, scene))
    return 30


def stage_journal(app) -> int:  # type: ignore[no-untyped-def]
    from starbound_remastered.scenes.journal import JournalScene

    scene = _flight(app)
    app.scenes.push(JournalScene(app, scene))
    return 30


def stage_settings(app) -> int:  # type: ignore[no-untyped-def]
    from starbound_remastered.scenes.settings import SettingsScene

    app.scenes.reset(SettingsScene(app))
    return 40


def stage_credits(app) -> int:  # type: ignore[no-untyped-def]
    from starbound_remastered.scenes.info import CreditsScene

    scene = CreditsScene(app)
    scene.offset = 700.0  # the creator's credit
    app.scenes.reset(scene)
    return 120


def stage_resize(app) -> int:  # type: ignore[no-untyped-def]
    import pygame

    _flight(app)
    _run(app, 10)
    pygame.display.set_mode((1280, 720), pygame.OPENGL | pygame.DOUBLEBUF | pygame.RESIZABLE)
    app.window.handle_resize()
    return 20


def stage_cutscene(app) -> int:  # type: ignore[no-untyped-def]
    scene = _flight(app)
    world = scene.world
    world.story.resolve(world, "kestrel")
    scene.play_cutscene("c4", world.story.target_position_for(world, "kestrel"))
    return 60 * 6  # past the chapter card, into the reveal


def _story_at_far_goto(world) -> None:  # type: ignore[no-untyped-def]
    """Play the campaign forward headlessly (its waits skipped, its steps done as if flown) to the first
    objective far enough away for a story jump."""
    from starbound_remastered.sim.ship import ShipControls

    story = world.story
    story.enabled = True
    for _ in range(400):
        if not story.begun:
            story.wait = 0.0
        step = story.current_step
        if step is not None and step.kind == "goto" and world.story_jump_status() == (world.story_jump_status()[0], "") \
                and world.story_jump_status()[0] is not None:
            break
        if step is None or step.kind in ("talk", "cutscene", "wait"):
            for _ in range(30):
                world.step(ShipControls(), 1 / 30)
        else:
            wp = story.waypoint(step.target) if step.target else None
            if step.kind in ("dock", "land") and wp is not None:
                story.notify(world, "docked" if step.kind == "dock" else "landed", wp.id)
            else:
                story._complete_step(world, story.current, step)
                world.combat.clear()
        story.drain()
    story.drain()
    world.nav_events.clear()


def stage_story_jump(app) -> int:  # type: ignore[no-untyped-def]
    """The story jump on offer under the route's jump hint, with the story objective far away."""
    scene = _sunlit_view(_flight(app))
    _story_at_far_goto(scene.world)
    return 60


def stage_story_jump_charge(app) -> int:  # type: ignore[no-untyped-def]
    """A story jump charging: its gold bar and the destination."""
    scene = _sunlit_view(_flight(app))
    _story_at_far_goto(scene.world)
    scene.world.start_story_jump()
    return 150  # 2.5 s of the 6 s charge


def stage_cutscene_card(app) -> int:  # type: ignore[no-untyped-def]
    scene = _flight(app)
    scene.play_cutscene("c2")
    return 60 * 2


def stage_transmission(app) -> int:  # type: ignore[no-untyped-def]
    scene = _flight(app)
    scene.transmissions.push("t6a")
    return 60 * 4


def _side_quest(app, kind: str = "bounty"):  # type: ignore[no-untyped-def]
    from pygame.math import Vector2

    from starbound_remastered.content.sidequests import make_id
    from starbound_remastered.sim.sidequests import bind

    scene = _sunlit_view(_flight(app))
    world = scene.world
    station = world.home_station
    giver = world.nav.body_waypoint(world.home, station.id, station.name, "station")
    return scene, bind(world, make_id(kind, 0x5EED), giver, Vector2(world.home.galactic), "hail")


def stage_side_cinematic(app) -> int:  # type: ignore[no-untyped-def]
    scene, quest = _side_quest(app)
    scene.world.sidequests.accept(scene.world, quest)
    return 60 * 8  # the world steps, the cinematic starts: past its title card


def stage_side_card(app) -> int:  # type: ignore[no-untyped-def]
    scene, quest = _side_quest(app, "salvage")
    scene.play_cutscene(quest.definition.cutscene.id, quest.target_position_for(scene.world, "site"))
    return 60 * 2


def stage_hail(app) -> int:  # type: ignore[no-untyped-def]
    from starbound_remastered.scenes.hail import HailScene
    from starbound_remastered.sim import sidequests

    scene, quest = _side_quest(app, "missing")
    scene.world.sidequests.hail, scene.world.sidequests.hail_left = quest, sidequests.HAIL_WAIT
    app.scenes.push(HailScene(app, scene))
    return 60 * 3


def stage_side_station(app) -> int:  # type: ignore[no-untyped-def]
    from starbound_remastered.scenes.station import SIDE_TAB

    frames = stage_station(app)
    app.scenes.apply_pending()
    for _ in range(frames):
        app.frame(1 / 60)
    app.scenes.top.select_tab(SIDE_TAB)
    return 30


def stage_hulls(app) -> int:  # type: ignore[no-untyped-def]
    """The texture pack's hull plating on screen at once: an alien patrol and a silent ship of the Quiet beside
    the ship, the dead zone's wrecks drifting around them, and the home station as the Ninefold Bastion."""
    from pygame.math import Vector2

    from starbound_remastered.sim.combat import make_enemy
    from starbound_remastered.sim.navigation import Navigation

    scene = _flight(app)
    world = scene.world
    st = world.story
    station = world.home_station
    home = world.nav.body_waypoint(world.home, station.id, station.name, "station")
    pos = world.ship.pos
    g = world.galactic(pos + Vector2(60, -120))  # waypoints are galactic
    zone = Navigation.point_waypoint(g.x, g.y, "THE DEAD ZONE")
    st.chapter, st.started = 29, True  # 29 finished: chapter 30, the silent fleet in the dead zone
    st.targets = {"bastion": vars(home), "hollow": vars(zone)}
    civ = world.civs.civs[0]
    world.combat.enemies.append(make_enemy("patrol", pos + Vector2(70, -40), Vector2(world.ship.vel), 11, False, civ, 0))
    step = next(i for i, s in enumerate(st.current.steps) if s.kind == "destroy")
    st.step, st.step_began = step, False  # the story spawns the silent fleet around the dead zone
    return 60 * 2


def _near_star(app, gap: float | None = None, flare_kind: str = "M"):  # type: ignore[no-untyped-def]
    """The ship parked off the home star, nose towards it, at a moment when a flare of ``flare_kind`` (or
    bigger) shines."""
    import math

    from pygame.math import Vector2

    from starbound_remastered.sim import stellar
    from starbound_remastered.sim.ship import ShipControls

    from starbound_remastered.sim.survival import star_standoff

    scene = _flight(app)
    world = scene.world
    system = next(s for s in world.nearby_systems() if s.id == world.home.id)  # the local copy
    star = system.star
    for k in range(4000):
        t = 60.0 + k * 2.0
        flare, light = stellar.brightest_flare(star, system.seed, t)
        if flare is not None and flare.kind in ("M", "X")[("M", "X").index(flare_kind):] and light > 0.45:
            world.elapsed = t
            break
    direction = Vector2(1, 0).rotate(-25)
    distance = star_standoff(star) if gap is None else gap * star.radius
    world.ship.pos.update(system.pos + direction * (star.radius + distance))
    world.ship.prev_pos.update(world.ship.pos)
    world.ship.vel.update(0, 0)
    world.ship.angle = world.ship.prev_angle = math.atan2(-direction.y, -direction.x) + 0.3
    world.ship.gravity.update(0, 0)
    world.ship.assist = True
    scene.read_controls = lambda: ShipControls(brake=True)
    cam = scene.camera
    cam.snap_to(world.ship.pos.x, world.ship.pos.y, world.ship.angle)
    cam.orbit_yaw = cam.prev_orbit_yaw = cam.target_yaw = world.ship.angle
    cam.orbit_pitch = cam.prev_orbit_pitch = cam.target_pitch = 0.22
    return scene


def stage_sun(app) -> int:  # type: ignore[no-untyped-def]
    """The home star close up during a flare: granulation, spots, limb darkening, chromosphere, prominences,
    corona and the faint wind."""
    _near_star(app)
    return 30


def stage_scanner(app) -> int:  # type: ignore[no-untyped-def]
    """The particle scanner on near the home star: every particle kind colour-coded, with the flux readout."""
    scene = _near_star(app, gap=4.0)  # four star radii from the surface
    scene.scanner = True
    return 30


def stage_cruise(app) -> int:  # type: ignore[no-untyped-def]
    """The cruise drive at 0.8 c in open space: aberration and Doppler shift in the starlight."""
    from pygame.math import Vector2

    from starbound_remastered.sim import cruise
    from starbound_remastered.sim.ship import ShipControls

    scene = _flight(app)
    world = scene.world
    # Find open space: walk away from home until nothing locks the drive.
    pos = Vector2(world.ship.pos)
    for k in range(1, 60):
        probe = world.home_pos + Vector2(1, 0).rotate(k * 37) * (10 + 2 * k) * 1.495978707e11
        world.ship.pos.update(probe)
        world.streamer.set_focus(world.current_sector)
        world.streamer.process(max_items=50)
        if not cruise.mass_lock(world, probe):
            break
    else:
        world.ship.pos.update(pos)
    world.ship.prev_pos.update(world.ship.pos)
    drive = world.cruise
    drive.state, drive.beta, drive.throttle = "cruise", 0.8, 0.8
    cruise.mass_lock = lambda world, pos, margin=0.0, ignore="": ""  # hold the speed for the picture
    scene.read_controls = lambda: ShipControls()
    return 20


def stage_deep_space(app) -> int:  # type: ignore[no-untyped-def]
    """Interstellar space in the astronomical style: half a light year out, the eye dark-adapts and the
    galaxy's own light, its stars by magnitude and the neighbouring systems show."""
    from pygame.math import Vector2

    from starbound_remastered.core.units import LIGHT_YEAR
    from starbound_remastered.sim.ship import ShipControls

    scene = _flight(app)
    world = scene.world
    home = world.galactic(world.home_pos)
    world.relocate(home + Vector2(1, 0).rotate(40) * 0.5 * LIGHT_YEAR)
    world.ship.vel.update(world.ship.frame_vel)
    scene.camera.snap_to(world.ship.pos.x, world.ship.pos.y, world.ship.angle)
    scene._follow_origin()
    scene.read_controls = lambda: ShipControls()
    return 240  # four seconds: the eye's dark adaptation


# Sol (the Lunar Frontier): a fixed date, so every run shows the same sky.
SOL_DATE = 1798372800.0  # 2026-12-27 12:00 UTC (Unix)


def _sol(app, date: float = SOL_DATE):  # type: ignore[no-untyped-def]
    from starbound_remastered.gfx.solar import EARTH_MAP
    from starbound_remastered.scenes.solflight import SolFlightScene
    from starbound_remastered.sim.sol import geography
    from starbound_remastered.sim.sol.flight import Controls6
    from starbound_remastered.sim.world import SpaceWorld

    from starbound_remastered.core.config import detail

    geography.earth_maps(EARTH_MAP.get(detail(app.config.display, "texture_quality"), 2048))  # ready for the first frame (cached)
    world = SpaceWorld(seed=SEED)
    world.enter_sol(now=date)
    scene = SolFlightScene(app, world)
    scene.read_controls = lambda: Controls6()
    scene.jump_flash = 0.0
    app.scenes.reset(scene)
    app.scenes.apply_pending()
    return scene


def _sol_place(scene, body_id: str, altitude: float, sun_angle: float, look: str = "body",  # type: ignore[no-untyped-def]
               lift: float = 0.0, orbit: bool = False) -> None:
    """Put the ship ``altitude`` metres above a body, ``sun_angle`` degrees from the point under the Sun
    (towards the body's north for ``lift`` degrees), moving with it (or in a circular orbit), nose at the body
    (``look="body"``) or level along the surface (``"horizon"``)."""
    import math

    from starbound_remastered.sim.sol.bodies import BY_ID
    from starbound_remastered.sim.sol.flight import from_axes

    session = scene.world.sol
    session._prev_snap = None
    snap = session.snapshot
    b = BY_ID[body_id]
    c, v = snap[body_id].pos, snap[body_id].vel
    sun = [-x for x in c] if body_id != "sun" else list(snap["earth"].pos)  # the Sun: from the Earth's side
    n = math.sqrt(sum(x * x for x in sun))
    sun = [x / n for x in sun]
    pole = snap[body_id].axes[2]
    side = [pole[1] * sun[2] - pole[2] * sun[1], pole[2] * sun[0] - pole[0] * sun[2], pole[0] * sun[1] - pole[1] * sun[0]]
    k = math.sqrt(sum(x * x for x in side)) or 1.0
    side = [x / k for x in side]
    a, l = math.radians(sun_angle), math.radians(lift)
    # Sunward made perpendicular to the pole first, so latitude ``lift`` is measured from the equator.
    d = sum(sun[i] * pole[i] for i in range(3))
    eq = [sun[i] - pole[i] * d for i in range(3)]
    k = math.sqrt(sum(x * x for x in eq)) or 1.0
    eq = [x / k for x in eq]
    up = [(math.cos(a) * eq[i] + math.sin(a) * side[i]) * math.cos(l) + pole[i] * math.sin(l) for i in range(3)]
    k = math.sqrt(sum(x * x for x in up))
    up = [x / k for x in up]
    r = b.radius + altitude
    pos = tuple(c[i] + up[i] * r for i in range(3))
    tangent = [up[1] * pole[2] - up[2] * pole[1], up[2] * pole[0] - up[0] * pole[2], up[0] * pole[1] - up[1] * pole[0]]
    k = math.sqrt(sum(x * x for x in tangent)) or 1.0
    tangent = [-x / k for x in tangent]  # eastward: with the rotation
    vel = list(v)
    if orbit:
        vc = math.sqrt(b.gm / r)
        vel = [v[i] + tangent[i] * vc for i in range(3)]
    ship = session.ship
    ship.pos = ship.prev_pos = pos
    ship.vel = tuple(vel)
    if look == "body":
        q = from_axes(tuple(-x for x in up), tuple(pole))
    else:
        q = from_axes(tuple(tangent), tuple(up))
    ship.q = ship.prev_q = q
    ship.omega = (0.0, 0.0, 0.0)
    session.target = body_id
    scene.camera.snap_to()


def stage_sol_field(app) -> int:  # type: ignore[no-untyped-def]
    """An asteroid field in the main belt (the Koronis family's): beside its biggest rock, half lit by the Sun,
    the mining laser cutting it."""
    import numpy as np

    from starbound_remastered.sim.sol import belts
    from starbound_remastered.sim.sol.flight import Controls6, from_axes

    scene = _sol(app)
    s = scene.world.sol
    fid = "field-koronis"
    c, v = s.snapshot[fid].pos, s.snapshot[fid].vel
    rocks = belts.field_rocks(fid)
    i = int(np.argmax(rocks.radii))
    rock = np.asarray(c) + rocks.offsets[i]
    sun = -rock / np.linalg.norm(rock)
    side = np.cross(sun, np.array([0.0, 0.0, 1.0]))
    away = side / np.linalg.norm(side) + 0.7 * sun
    away /= np.linalg.norm(away)
    pos = rock + away * (rocks.radii[i] + 70.0)
    s.ship.pos = s.ship.prev_pos = (float(pos[0]), float(pos[1]), float(pos[2]))
    s.ship.vel = tuple(v)
    s.ship.q = s.ship.prev_q = from_axes(tuple(-away), (0.0, 0.0, 1.0))
    s.target = fid
    scene.read_controls = lambda: Controls6(mine=True)
    return 150


def stage_sol_depot(app) -> int:  # type: ignore[no-untyped-def]
    """The miner update: a Vanecroft depot beside the Koronis field, sunlit, with a rig of the player's on a rock
    between the ship and the depot."""
    import numpy as np

    from starbound_remastered.content.company import RIG_ITEM
    from starbound_remastered.sim.sol import belts
    from starbound_remastered.sim.sol.flight import Controls6, from_axes

    scene = _sol(app)
    world = scene.world
    s = world.sol
    fid = "field-koronis"
    s.step(world, Controls6(), 1 / 60)
    c = np.asarray(s.snapshot[fid].pos)
    depot = c + np.asarray(belts.depot_for(fid).offset)
    sun = -depot / np.linalg.norm(depot)
    side = np.cross(sun, np.array([0.0, 0.0, 1.0]))
    away = side / np.linalg.norm(side) * 0.8 + 0.6 * sun + np.array([0.0, 0.0, 0.25])
    away /= np.linalg.norm(away)
    pos = depot + away * (belts.DEPOT_RADIUS + 900.0)
    s.ship.pos = s.ship.prev_pos = (float(pos[0]), float(pos[1]), float(pos[2]))
    s.ship.vel = tuple(s.snapshot[fid].vel)
    s.ship.q = s.ship.prev_q = from_axes(tuple(-away), (0.0, 0.0, 1.0))
    s.step(world, Controls6(), 1 / 60)
    # A rig on the live rock nearest the ship.
    fs = s.rock_field
    if fs is not None and len(fs.index):
        k = int(np.argmin(np.linalg.norm(fs.centres - np.asarray(s.ship.pos), axis=1)))
        world.ship.cargo.add(RIG_ITEM, 1)
        s.anchor_rig(world, int(fs.index[k]))
    s.target = fid
    return 60


def stage_depot(app) -> int:  # type: ignore[no-untyped-def]
    """The miner update in the galaxy: beside a Vanecroft depot built onto a belt asteroid, sunlit."""
    import math

    from pygame.math import Vector2

    scene = _flight(app)
    world = scene.world
    system = next(s for s in world.nearby_systems() if world.system_contents(s).depots)
    depot = world.system_contents(system).depots[0]
    p = depot.position(system.pos, world.elapsed)
    sun = (system.pos - p).normalize()
    out = sun.rotate(35)
    world.ship.pos.update(p + out * 150.0)
    world.ship.prev_pos.update(world.ship.pos)
    world.ship.vel.update(depot.velocity(world.elapsed))
    world.ship.angle = world.ship.prev_angle = math.atan2(-out.y, -out.x)
    world.streamer.set_focus(world.current_sector)
    world.refresh_frame()
    scene.snap_camera()
    scene.camera.zoom_by(12.0)  # pulled back to the widest view: the depot is several ship-lengths across
    return 60


def stage_traffic(app) -> int:
    """Beside a ship of the traffic at its berth at the home station (``sim.traffic``), labelled on the HUD."""
    import math

    from starbound_remastered.sim import traffic

    scene = _flight(app)
    world = scene.world
    world.story.enabled = False  # its opening cutscene would stop the clock
    station = world.home_station
    contents = world.system_contents(world.home)
    others = tuple(s.name for s in contents.stations if s is not station)
    # The first moment a ship has a minute at its berth ahead of it.
    t, call = world.elapsed, None
    while call is None:
        call = next((c for c in traffic.calls_at(world.seed, station, t, others) if c.parked <= t < c.leave - 60), None)
        t += 0.0 if call else 5.0
    world.elapsed = t
    centre = station.position(world.home_pos, world.elapsed)
    out = call.spot.normalize().rotate(25)
    world.ship.pos.update(centre + call.spot + out * 70.0)
    world.ship.prev_pos.update(world.ship.pos)
    world.ship.vel.update(station.velocity(world.elapsed))
    world.ship.angle = world.ship.prev_angle = math.atan2(-out.y, -out.x)
    world.streamer.set_focus(world.current_sector)
    world.refresh_frame()
    scene.snap_camera()
    scene.camera.zoom_by(4.0)
    return 60


def stage_depot_station(app) -> int:  # type: ignore[no-untyped-def]
    """Docked at a Vanecroft depot, on its rigs tab (with one rig at work)."""
    from pygame.math import Vector2

    from starbound_remastered.content.company import RIG_ITEM
    from starbound_remastered.scenes.station import RIGS_TAB, StationScene

    scene = _flight(app)
    world = scene.world
    system = next(s for s in world.nearby_systems() if world.system_contents(s).depots)
    contents = world.system_contents(system)
    belt = contents.belts[0]
    rock = max(belt.rocks[:40], key=lambda r: r.radius)
    world.ship.pos.update(rock.position(system.pos, world.elapsed) + Vector2(rock.radius + 50, 0))
    world.ship.cargo.add(RIG_ITEM, 1)
    near = world._rigs_rock_near()
    if near is not None:
        world.anchor_rig(near)
        world.advance_clock(2.5 * 3600)
    world.place_beside_station(system, contents.depots[0])
    station = StationScene(app, scene, system, contents.depots[0])
    station.tab = RIGS_TAB
    app.scenes.push(station)
    return 60


def stage_navmap_belt(app) -> int:  # type: ignore[no-untyped-def]
    """The map's system view of the nearest charted system with a belt (B), its Vanecroft depot picked."""
    from starbound_remastered.scenes.navmap import NavMapScene

    scene = _flight(app)
    _run(app, 5)
    nav = NavMapScene(app, scene)
    app.scenes.push(nav)
    nav.next_mining_site()
    return 60


def stage_sol_arrival(app) -> int:  # type: ignore[no-untyped-def]
    """Arriving in Sol: Earth ahead on its day side, the Moon beyond, the real sky behind."""
    _sol(app)
    return 120


def stage_sol_earth(app) -> int:  # type: ignore[no-untyped-def]
    """Low Earth orbit over the day side near the terminator: continents, clouds, the blue limb."""
    scene = _sol(app)
    _sol_place(scene, "earth", 420_000.0, 62.0, look="horizon", lift=20.0, orbit=True)
    return 90


def stage_sol_earth_disc(app) -> int:  # type: ignore[no-untyped-def]
    """The whole Earth from 12,000 km over the day side: continents, oceans, clouds, the sun glint."""
    scene = _sol(app)
    _sol_place(scene, "earth", 1.2e7, 35.0, lift=25.0)
    return 60


def stage_sol_moon(app) -> int:  # type: ignore[no-untyped-def]
    """Three kilometres over the Moon near the terminator: craters in long shadows."""
    scene = _sol(app)
    _sol_place(scene, "moon", 3_000.0, 78.0, look="horizon", lift=10.0)
    scene.camera.height = 18.0
    return 90


def stage_sol_moon_disc(app) -> int:  # type: ignore[no-untyped-def]
    """The whole Moon from 9,000 km: maria, bright rayed craters."""
    scene = _sol(app)
    _sol_place(scene, "moon", 9.0e6, 25.0)
    return 60


def _moon_up(scene, sun_angle: float, lift: float) -> tuple[float, float, float]:  # type: ignore[no-untyped-def]
    """The unit direction from the Moon's centre (ecliptic) that ``_sol_place`` would use."""
    import math

    _sol_place(scene, "moon", 0.0, sun_angle, look="horizon", lift=lift)
    session = scene.world.sol
    c = session.snapshot["moon"].pos
    rel = [session.ship.pos[i] - c[i] for i in range(3)]
    n = math.sqrt(sum(x * x for x in rel))
    return (rel[0] / n, rel[1] / n, rel[2] / n)


def _moon_set_down(scene, up, heading_deg: float = 0.0, height: float = 4.4) -> None:  # type: ignore[no-untyped-def]
    """Stand the ship on its gear on the ground at ``up`` (from the Moon's centre, ecliptic) and let it
    settle until the session holds it landed."""
    import math

    from starbound_remastered.sim.sol import ephemeris, terrain
    from starbound_remastered.sim.sol.bodies import BY_ID
    from starbound_remastered.sim.sol.flight import Controls6, from_axes

    session = scene.world.sol
    world = scene.world
    session._prev_snap = None
    snap = session.snapshot["moon"]
    b = BY_ID["moon"]
    rel = tuple(u * b.radius for u in up)
    ground = session.ground.radius(b, snap.axes, rel, terrain.FINEST, "ship")
    rel = tuple(u * (ground + height) for u in up)
    ship = session.ship
    ship.pos = ship.prev_pos = tuple(snap.pos[i] + rel[i] for i in range(3))
    sv = ephemeris.surface_velocity(b, snap.axes, rel)
    ship.vel = tuple(snap.vel[i] + sv[i] for i in range(3))
    pole = snap.axes[2]
    east = [pole[1] * up[2] - pole[2] * up[1], pole[2] * up[0] - pole[0] * up[2], pole[0] * up[1] - pole[1] * up[0]]
    k = math.sqrt(sum(x * x for x in east)) or 1.0
    east = [x / k for x in east]
    north = [up[1] * east[2] - up[2] * east[1], up[2] * east[0] - up[0] * east[2], up[0] * east[1] - up[1] * east[0]]
    a = math.radians(heading_deg)
    fwd = tuple(north[i] * math.cos(a) + east[i] * math.sin(a) for i in range(3))
    ship.q = ship.prev_q = from_axes(fwd, tuple(up))
    ship.omega = (0.0, 0.0, 0.0)
    session.gear_down, session.gear_level = True, 1.0
    session.target = "earth"
    for _ in range(1200):
        session.step(world, Controls6(), 1 / 60)
        if session.landed is not None:
            break
    session.events.clear()
    scene.camera.snap_to()


def stage_sol_moon_approach(app) -> int:  # type: ignore[no-untyped-def]
    """Forty kilometres over the Moon's terminator: the terrain streamed in from orbit, no loading screen."""
    scene = _sol(app)
    _sol_place(scene, "moon", 40_000.0, 80.0, look="horizon", lift=-20.0, orbit=True)
    scene.camera.height = 14.0
    return 120


def stage_sol_moon_landing(app) -> int:  # type: ignore[no-untyped-def]
    """Hovering twelve metres up on the thrusters, gear down: the exhaust blasts a sheet of dust outward."""
    from starbound_remastered.sim.sol.flight import Controls6

    scene = _sol(app)
    up = _moon_up(scene, 55.0, 15.0)
    _moon_set_down(scene, up, 40.0, height=16.0)
    session = scene.world.sol
    session.landed = None
    ship = session.ship
    ship.assist, ship.hold = True, "hover"
    scene.read_controls = lambda: Controls6()
    scene.camera.orbit_yaw, scene.camera.orbit_pitch = 0.9, 0.15
    return 90


def stage_sol_moon_landed(app) -> int:  # type: ignore[no-untyped-def]
    """Down on the Moon: the ship on its four legs, its shadow, the rocks and craters around it."""
    scene = _sol(app)
    up = _moon_up(scene, 62.0, 18.0)
    _moon_set_down(scene, up, 120.0)
    return 60


def stage_sol_eva(app) -> int:  # type: ignore[no-untyped-def]
    """On foot beside the landed ship: the suit loping away, its footprints behind."""
    from starbound_remastered.sim.sol.eva import EvaControls

    scene = _sol(app)
    up = _moon_up(scene, 58.0, 12.0)
    _moon_set_down(scene, up, 200.0)
    session = scene.world.sol
    session.start_eva(scene.world)
    scene.read_eva_controls = lambda: EvaControls(forward=1.0, turn=0.25, lope=True)
    scene.eva_camera.yaw, scene.eva_camera.pitch, scene.eva_camera.distance = 2.4, -0.3, 6.0
    return 240


def stage_sol_eva_night(app) -> int:  # type: ignore[no-untyped-def]
    """Lunar night under a nearly full Earth: earthshine, the helmet lamp and the ship's landing lights."""
    import math

    from starbound_remastered.sim.sol.eva import EvaControls

    scene = _sol(app, SOL_DATE - 15 * 86400.0)
    session = scene.world.sol
    snap = session.snapshot
    c, e = snap["moon"].pos, snap["earth"].pos
    d = [e[i] - c[i] for i in range(3)]
    n = math.sqrt(sum(x * x for x in d))
    pole = snap["moon"].axes[2]
    up = [d[i] / n * 0.94 + pole[i] * 0.34 for i in range(3)]
    k = math.sqrt(sum(x * x for x in up))
    up = [x / k for x in up]
    _moon_set_down(scene, tuple(up), 30.0)
    session.start_eva(scene.world)
    session.eva.lamp = True
    scene.read_eva_controls = lambda: EvaControls(forward=1.0, turn=-0.15)
    scene.eva_camera.yaw, scene.eva_camera.pitch, scene.eva_camera.distance = 0.5, -0.3, 6.0
    return 150


def _frontier(app, site: str, mission: int, built: int = 0, spot: str = "", away: float = 30.0, bearing: float = 0.0,  # type: ignore[no-untyped-def]
              hours: float = 0.0):
    """The Lunar Frontier at a site by day: the ship on its pad, the pilot ``away`` metres from a spot, facing it."""
    import math

    from starbound_remastered.content.frontier import MISSIONS, MODULES
    from starbound_remastered.sim.sol import frontier as F
    from starbound_remastered.sim.sol.flight import Controls6

    scene = _sol(app)
    world, session = scene.world, scene.world.sol
    f = world.frontier
    f.join()
    f.told, f.rover, f.mission, f.built = True, True, mission, list(MODULES)[:built]
    f.ending_seen = mission >= len(MISSIONS)
    pad = F.pad(site)
    session.set_down(pad)
    session.wait(world, F.daylight_in(session, pad) + hours * 3600.0)
    session.step(world, Controls6(), 1 / 60)
    session.start_eva(world)
    eva = session.eva
    if spot:
        goal = F.spot_point(site, spot)
        up = [v / math.dist(goal, (0, 0, 0)) for v in goal]
        east = [-up[1], up[0], 0.0]
        n = math.hypot(*east)
        east = [v / n for v in east]
        north = [up[1] * east[2] - up[2] * east[1], up[2] * east[0] - up[0] * east[2],
                 up[0] * east[1] - up[1] * east[0]]
        a = math.radians(bearing)
        p = [goal[i] + (north[i] * math.cos(a) + east[i] * math.sin(a)) * away for i in range(3)]
        k = eva.surface().radius(tuple(p)) / math.dist(p, (0, 0, 0))
        eva.pos = eva.prev_pos = tuple(v * k for v in p)
        h = [goal[i] - eva.pos[i] for i in range(3)]
        rise = sum(a * b for a, b in zip(h, up))
        h = [h[i] - rise * up[i] for i in range(3)]
        n = math.hypot(*h)
        eva.heading = eva.prev_heading = tuple(v / n for v in h)
    scene.eva_camera.yaw, scene.eva_camera.pitch, scene.eva_camera.distance = 0.35, -0.12, 5.0
    scene.notices.clear()
    return scene


def stage_sol_frontier_apollo(app) -> int:  # type: ignore[no-untyped-def]
    """Beside the Eagle's descent stage in the Sea of Tranquillity."""
    _frontier(app, "tranquility", 1, spot="landmark", away=14.0, bearing=200.0, hours=40.0)
    return 12


def stage_sol_frontier_rover(app) -> int:  # type: ignore[no-untyped-def]
    """Driving the rover at Hadley Rille, past the ship."""
    from starbound_remastered.sim.sol.eva import EvaControls

    scene = _frontier(app, "hadley", 4, hours=40.0)
    eva = scene.session.eva
    eva.pos = eva.prev_pos = eva.rover.pos
    eva.driving = eva.lamp = True
    scene.read_eva_controls = lambda: EvaControls(forward=1.0, turn=0.15, lope=True)
    return 60


def stage_sol_frontier_base(app) -> int:  # type: ignore[no-untyped-def]
    """Port Selene, every module built, from beside the habitat."""
    _frontier(app, "selene", 13, built=9, spot="habitat", away=30.0, bearing=130.0)
    return 12


def stage_sol_frontier_screen(app) -> int:  # type: ignore[no-untyped-def]
    """The Lunar Frontier screen over the flight."""
    scene = _frontier(app, "selene", 7, built=1)
    scene.open_frontier()
    return 12


def stage_sol_frontier_ending(app) -> int:  # type: ignore[no-untyped-def]
    """The ending: the camera going round the finished town."""
    from starbound_remastered.scenes.frontier import FrontierEndingScene

    scene = _frontier(app, "selene", 13, built=9)
    ending = FrontierEndingScene(app, scene)
    ending.time = 2.0
    app.scenes.push(ending)
    return 10


def _sol_portrait(app, body_id: str, radii: float, sun: float, lift: float) -> int:  # type: ignore[no-untyped-def]
    from starbound_remastered.sim.sol.bodies import BY_ID

    scene = _sol(app)
    _sol_place(scene, body_id, BY_ID[body_id].radius * radii, sun, lift=lift)
    return 30


def stage_sol_mars(app) -> int:  # type: ignore[no-untyped-def]
    """Mars: its dark regions, polar cap and thin air."""
    return _sol_portrait(app, "mars", 2.2, 30.0, 12.0)


def stage_sol_venus(app) -> int:  # type: ignore[no-untyped-def]
    """Venus under its cloud deck."""
    return _sol_portrait(app, "venus", 2.2, 35.0, 5.0)


def stage_sol_neptune(app) -> int:  # type: ignore[no-untyped-def]
    """Neptune's bands and storms."""
    return _sol_portrait(app, "neptune", 2.4, 25.0, -10.0)


def stage_sol_saturn(app) -> int:  # type: ignore[no-untyped-def]
    """Saturn and its rings from 700,000 km, a little above the ring plane."""
    scene = _sol(app)
    _sol_place(scene, "saturn", 7.0e8, 30.0, lift=-14.0)  # the rings' sunlit (southern) face in 2026
    return 60


def stage_sol_jupiter(app) -> int:  # type: ignore[no-untyped-def]
    """Jupiter from 400,000 km: belts, zones and the Great Red Spot."""
    scene = _sol(app)
    _sol_place(scene, "jupiter", 4.0e8, 15.0, lift=-12.0)
    return 60


def stage_sol_sun(app) -> int:  # type: ignore[no-untyped-def]
    """Fifteen solar radii from the Sun."""
    scene = _sol(app)
    _sol_place(scene, "sun", 14 * 6.957e8, 0.0)
    return 60


def _visit(app, system_id: str, body_id: str, distance: float, lift: float = 10.0, turn: float = 35.0,  # type: ignore[no-untyped-def]
           orbit: bool = True):
    """In another system of the Milky Way: ``distance`` from ``body_id`` (centre), ``turn`` degrees round
    from the line to the system's brightest star and ``lift`` above the body's equator, looking at it."""
    from starbound_remastered.sim.sol import systems
    from starbound_remastered.sim.sol.bodies import BY_ID
    from starbound_remastered.sim.sol.flight import from_axes
    from starbound_remastered.sim.sol.system import brightest_star

    scene = _sol(app)
    session = scene.world.sol
    session.system = system_id
    session.origin = (0.0, 0.0, 0.0)
    session.visited.append(system_id)
    session._snap = session._prev_snap = None
    snap = session.snapshot
    c = snap[body_id].pos
    places = {k: (b.pos, b.vel) for k, b in snap.bodies.items()}
    star = brightest_star(c, {k: v for k, v in places.items() if k != body_id}) or systems.SYSTEMS[system_id].bodies[0]
    sp = snap[star].pos if star != body_id else (c[0] + 1.0, c[1], c[2])
    to_star = [sp[i] - c[i] for i in range(3)]
    n = math.sqrt(sum(x * x for x in to_star)) or 1.0
    to_star = [x / n for x in to_star]
    pole = snap[body_id].axes[2]
    d = sum(to_star[i] * pole[i] for i in range(3))
    eq = [to_star[i] - pole[i] * d for i in range(3)]
    k = math.sqrt(sum(x * x for x in eq)) or 1.0
    eq = [x / k for x in eq]
    side = [pole[1] * eq[2] - pole[2] * eq[1], pole[2] * eq[0] - pole[0] * eq[2], pole[0] * eq[1] - pole[1] * eq[0]]
    a, l = math.radians(turn), math.radians(lift)
    up = [(math.cos(a) * eq[i] + math.sin(a) * side[i]) * math.cos(l) + pole[i] * math.sin(l) for i in range(3)]
    ship = session.ship
    ship.pos = ship.prev_pos = tuple(c[i] + up[i] * distance for i in range(3))
    # A circular orbit, prograde about the body's pole.
    along = [pole[1] * up[2] - pole[2] * up[1], pole[2] * up[0] - pole[0] * up[2], pole[0] * up[1] - pole[1] * up[0]]
    k = math.sqrt(sum(x * x for x in along)) or 1.0
    vc = math.sqrt(BY_ID[body_id].gm / distance) if orbit else 0.0
    ship.vel = tuple(snap[body_id].vel[i] + along[i] / k * vc for i in range(3))
    ship.q = ship.prev_q = from_axes(tuple(-x for x in up), tuple(pole))
    ship.omega = (0.0, 0.0, 0.0)
    session.target = body_id
    session._update_environment(session.places())
    scene.camera.snap_to()
    return scene


def stage_sol_alpha_cen(app) -> int:  # type: ignore[no-untyped-def]
    """Alpha Centauri A from 1 AU, B beside it, the Sun a bright star in Cassiopeia behind."""
    _visit(app, "alpha-centauri", "alpha-cen-a", 1.5e11, lift=5.0, turn=160.0)
    return 90


def stage_sol_proxima(app) -> int:  # type: ignore[no-untyped-def]
    """Proxima b from 40,000 km, lit red by its flare star."""
    _visit(app, "proxima", "proxima-b", 4.0e7, lift=8.0, turn=40.0)
    return 60


def stage_sol_cygnus(app) -> int:  # type: ignore[no-untyped-def]
    """Cygnus X-1 from 4 million km, 20 degrees above its disk (outside it): the disk across 18 degrees of sky."""
    _visit(app, "cygnus-x1", "cygnus-x1", 4.0e9, lift=20.0, turn=120.0, orbit=False)
    return 60  # long enough for the eye to stop down


def stage_sol_gaia_bh1(app) -> int:  # type: ignore[no-untyped-def]
    """Gaia BH1 from 12,000 km: no disk; its companion star, nearly behind it, lensed into arcs."""
    _visit(app, "gaia-bh1", "gaia-bh1", 1.2e7, lift=1.0, turn=178.0, orbit=False)
    return 8


def stage_sol_vela(app) -> int:  # type: ignore[no-untyped-def]
    """The Vela pulsar from a million kilometres, its radio beams drawn as an overlay."""
    _visit(app, "vela-pulsar", "vela-pulsar", 1.0e9, lift=20.0)
    return 40


def stage_sol_betelgeuse(app) -> int:  # type: ignore[no-untyped-def]
    """Betelgeuse from five of its radii: a few giant convection cells across its face."""
    from starbound_remastered.sim.sol.bodies import BY_ID as ids

    _visit(app, "betelgeuse", "betelgeuse", ids["betelgeuse"].radius * 5.0, lift=10.0)
    return 40


def stage_sol_arrokoth(app) -> int:  # type: ignore[no-untyped-def]
    """Arrokoth in the Kuiper belt from 80 km, lit by a Sun 44 AU away."""
    scene = _sol(app)
    _sol_place(scene, "arrokoth", 8.0e4, 50.0, lift=10.0)
    return 40


def stage_sol_vesta(app) -> int:  # type: ignore[no-untyped-def]
    """Vesta in the main belt from 900 km: the Rheasilvia side, lit by a Sun 2.3 AU away."""
    scene = _sol(app)
    _sol_place(scene, "vesta", 9.0e5, 55.0, lift=-25.0)
    return 40


def _telescope(app, key: str, zoom: int, exposure: int, frames: int = 50) -> int:  # type: ignore[no-untyped-def]
    scene = app.scenes.top
    tel = scene.telescope
    scene.toggle_telescope()
    tel.zoom_index, tel.exposure_index = zoom, exposure
    tel.point_at(tel.direction_of(scene.session, scene.catalogue(), key))
    tel.tracking = key
    return frames


def stage_sol_telescope(app) -> int:  # type: ignore[no-untyped-def]
    """The Andromeda galaxy through the telescope: 4x, a simulated exposure of 10 times the eye's."""
    _sol(app)
    return _telescope(app, "m31", 1, 2)


def stage_sol_telescope_orion(app) -> int:  # type: ignore[no-untyped-def]
    """The Orion Nebula at 16x, exposure 10."""
    _sol(app)
    return _telescope(app, "m42", 2, 2)


def stage_sol_telescope_crab(app) -> int:  # type: ignore[no-untyped-def]
    """The Crab Nebula at 64x, exposure 3."""
    _sol(app)
    return _telescope(app, "m1", 3, 1)


def stage_sol_telescope_horsehead(app) -> int:  # type: ignore[no-untyped-def]
    """The Horsehead against IC 434 at 256x, exposure 100: far below the eye's reach."""
    _sol(app)
    return _telescope(app, "b33", 4, 4)


def stage_sol_telescope_hole(app) -> int:  # type: ignore[no-untyped-def]
    """Cygnus X-1 from 4 million km at 4096x: the shadow (8 arcseconds), the photon ring, the lensed inner disk."""
    _visit(app, "cygnus-x1", "cygnus-x1", 4.0e9, lift=20.0, turn=120.0, orbit=False)
    return _telescope(app, "cygnus-x1", 6, 0, 60)


def stage_sol_map(app) -> int:  # type: ignore[no-untyped-def]
    from starbound_remastered.scenes.solmap import SolMapScene

    scene = _sol(app)
    app.scenes.push(SolMapScene(app, scene))
    return 30


def stage_sol_star_chart(app) -> int:  # type: ignore[no-untyped-def]
    """The star chart: the systems the interstellar drive reaches, Proxima picked as the destination."""
    from starbound_remastered.scenes.solmap import SolMapScene

    scene = _sol(app)
    m = SolMapScene(app, scene)
    app.scenes.push(m)
    m.handle_action("ui_right")
    m.handle_action("ui_down")
    m.handle_action("ui_confirm")
    return 30


# Planetfall (``sim.planet``): a galaxy world flown down to in six axes --------------------------------------------
def _planetfall(app, altitude: float = 290_000.0):  # type: ignore[no-untyped-def]
    """The home station's world, the ship ``altitude`` over it in a circular orbit: planetfall begins on the first
    step and the six-axis scene takes over (``FlightScene.enter_planetfall``)."""
    from pygame.math import Vector2

    from starbound_remastered.scenes.solflight import SolFlightScene
    from starbound_remastered.sim.ship import ShipControls
    from starbound_remastered.sim.sol.flight import Controls6
    from starbound_remastered.sim.world import SpaceWorld

    world = SpaceWorld(seed=SEED)
    reading = world.find_world(world.home_station.parent.id)
    r = reading.radius + altitude
    gm = reading.profile.gravity * 9.80665 * reading.radius ** 2
    # Over the dayside, the star high: the sky and the ground in daylight.
    system = world.current_system()
    toward = (system.pos - reading.position) if system is not None else Vector2(1, 0)
    toward = toward.normalize() if toward.length() > 0 else Vector2(1, 0)
    world.ship.pos = reading.position + toward * r
    world.ship.vel = reading.velocity + Vector2(-toward.y, toward.x) * math.sqrt(gm / r)
    world.step(ShipControls(), 1 / 60)
    assert world.sol is not None, "planetfall did not begin"
    scene = SolFlightScene(app, world)
    scene.read_controls = lambda: Controls6()
    scene.jump_flash = 0.0
    app.scenes.reset(scene)
    app.scenes.apply_pending()
    return scene


def _planetfall_low(scene, height: float) -> None:  # type: ignore[no-untyped-def]
    """The ship ``height`` m over the ground below it, moving with the turning surface, nose to the horizon."""
    from starbound_remastered.sim.sol import ephemeris
    from starbound_remastered.sim.sol.bodies import BY_ID
    from starbound_remastered.sim.sol.flight import from_axes

    session = scene.world.sol
    body = session.target
    p, v = session.body_state(body)
    up = tuple(session.ship.pos[i] - p[i] for i in range(3))
    n = math.sqrt(sum(x * x for x in up))
    up = tuple(x / n for x in up)
    b = BY_ID[body]
    axes = session.snapshot[body].axes
    ground = session.ground.radius(b, axes, up, 0, "radar")
    rel = tuple(up[i] * (ground + height) for i in range(3))
    session.ship.pos = session.ship.prev_pos = tuple(p[i] + rel[i] for i in range(3))
    sv = ephemeris.surface_velocity(b, axes, rel)
    session.ship.vel = tuple(v[i] + sv[i] for i in range(3))
    side = (0.0, 0.0, 1.0) if abs(up[2]) < 0.9 else (1.0, 0.0, 0.0)
    fwd = (side[1] * up[2] - side[2] * up[1], side[2] * up[0] - side[0] * up[2], side[0] * up[1] - side[1] * up[0])
    f = math.sqrt(sum(x * x for x in fwd))
    session.ship.q = session.ship.prev_q = from_axes(tuple(x / f for x in fwd), up)
    session.ship.omega = (0.0, 0.0, 0.0)
    session._update_environment(session.places())


def _planetfall_down(scene) -> None:  # type: ignore[no-untyped-def]
    """Land by autoland from a kilometre up, stepped headless (the scene draws the result)."""
    from starbound_remastered.sim.sol.flight import Controls6

    _planetfall_low(scene, 1200.0)
    world = scene.world
    session = world.sol
    session.toggle_autoland(world)
    t = 0.0
    while t < 120 and session.landed is None:
        session.step(world, Controls6(), 1 / 15)
        t += 1 / 15
    assert session.landed is not None, "the autoland did not land"
    session.events.clear()


def stage_planetfall_orbit(app) -> int:  # type: ignore[no-untyped-def]
    """Planetfall begun 290 km over a galaxy world: the same world the galaxy view draws, now in six axes."""
    scene = _planetfall(app)
    scene.camera.orbit_yaw, scene.camera.orbit_pitch = 0.6, 0.35
    return 120


def stage_planetfall_air(app) -> int:  # type: ignore[no-untyped-def]
    """Eight kilometres up in the world's air: its sky, the haze over the ground, the terrain streaming in."""
    scene = _planetfall(app)
    _planetfall_low(scene, 8000.0)
    session = scene.world.sol
    session.ship.assist, session.ship.hold = True, "hover"
    return 180


def stage_planetfall_landed(app) -> int:  # type: ignore[no-untyped-def]
    """Set down by the autoland anywhere on the world: the ship on its legs, the ground around it."""
    scene = _planetfall(app)
    _planetfall_down(scene)
    scene.camera.orbit_yaw, scene.camera.orbit_pitch = 2.2, 0.25
    return 120


def stage_planetfall_eva(app) -> int:  # type: ignore[no-untyped-def]
    """On foot on the world: the suit's integrity, the structure scanner, footprints behind."""
    from starbound_remastered.sim.sol.eva import EvaControls

    scene = _planetfall(app)
    _planetfall_down(scene)
    scene.world.sol.start_eva(scene.world)
    scene.read_eva_controls = lambda: EvaControls(forward=1.0, turn=0.2, lope=True)
    scene.eva_camera.yaw, scene.eva_camera.pitch, scene.eva_camera.distance = 2.4, -0.3, 6.0
    return 240


def _bench_planetfall(app, out: Path, size: tuple[int, int], seconds: float, display: dict[str, Any]) -> int:  # type: ignore[no-untyped-def]
    """A galaxy world: in its air 8 km up, landed, then a walk beside the ship, a third of the time each."""
    from starbound_remastered.sim.sol.eva import EvaControls
    from starbound_remastered.sim.sol.flight import Controls6

    scene = _planetfall(app)

    def air() -> None:
        _planetfall_low(scene, 8000.0)
        scene.world.sol.ship.assist, scene.world.sol.ship.hold = True, "hover"
        scene.read_controls = lambda: Controls6(yaw=0.15)

    def landed() -> None:
        _planetfall_down(scene)
        scene.read_controls = lambda: Controls6()

    def walk() -> None:
        scene.world.sol.start_eva(scene.world)
        scene.read_eva_controls = lambda: EvaControls(forward=1.0, turn=0.2, lope=True)

    return _bench_legs(app, out, size, seconds, display, "planetfall",
                       (("air 8 km", air), ("landed", landed), ("on foot", walk)),
                       "Real measurement on this machine; vsync off; a galaxy world's terrain streamed by workers.")


STAGES: dict[str, Callable[[Any], int]] = {
    "title": stage_title, "flight": stage_flight, "story_jump": stage_story_jump, "story_jump_charge": stage_story_jump_charge, "pause": stage_pause, "photo": stage_photo, "paint": stage_paint,
    "milestones": stage_milestones, "warp": stage_warp, "sol_warp": stage_sol_warp, "navmap": stage_navmap,
    "station": stage_station, "surface": stage_surface, "inventory": stage_inventory, "journal": stage_journal,
    "settings": stage_settings, "credits": stage_credits, "cutscene": stage_cutscene,
    "cutscene_card": stage_cutscene_card, "transmission": stage_transmission, "side_cinematic": stage_side_cinematic,
    "side_card": stage_side_card, "hulls": stage_hulls, "sun": stage_sun, "scanner": stage_scanner,
    "cruise": stage_cruise, "deep_space": stage_deep_space, "sol_field": stage_sol_field, "sol_depot": stage_sol_depot, "depot": stage_depot, "traffic": stage_traffic,
    "depot_station": stage_depot_station, "navmap_belt": stage_navmap_belt, "sol_vesta": stage_sol_vesta, "hail": stage_hail, "side_station": stage_side_station,
    "sol_arrival": stage_sol_arrival, "sol_earth": stage_sol_earth, "sol_earth_disc": stage_sol_earth_disc, "sol_moon": stage_sol_moon,
    "sol_moon_disc": stage_sol_moon_disc, "sol_moon_approach": stage_sol_moon_approach,
    "sol_moon_landing": stage_sol_moon_landing, "sol_moon_landed": stage_sol_moon_landed, "sol_eva": stage_sol_eva,
    "sol_eva_night": stage_sol_eva_night, "sol_frontier_apollo": stage_sol_frontier_apollo,
    "sol_frontier_rover": stage_sol_frontier_rover, "sol_frontier_base": stage_sol_frontier_base,
    "sol_frontier_screen": stage_sol_frontier_screen, "sol_frontier_ending": stage_sol_frontier_ending,
    "sol_mars": stage_sol_mars, "sol_venus": stage_sol_venus, "sol_neptune": stage_sol_neptune, "sol_saturn": stage_sol_saturn, "sol_jupiter": stage_sol_jupiter,
    "sol_sun": stage_sol_sun, "sol_map": stage_sol_map, "sol_alpha_cen": stage_sol_alpha_cen,
    "sol_proxima": stage_sol_proxima, "sol_cygnus": stage_sol_cygnus, "sol_gaia_bh1": stage_sol_gaia_bh1,
    "sol_vela": stage_sol_vela, "sol_betelgeuse": stage_sol_betelgeuse, "sol_arrokoth": stage_sol_arrokoth,
    "sol_telescope": stage_sol_telescope, "sol_telescope_orion": stage_sol_telescope_orion,
    "sol_telescope_crab": stage_sol_telescope_crab, "sol_telescope_horsehead": stage_sol_telescope_horsehead, "sol_telescope_hole": stage_sol_telescope_hole,
    "sol_star_chart": stage_sol_star_chart,
    "planetfall_orbit": stage_planetfall_orbit, "planetfall_air": stage_planetfall_air,
    "planetfall_landed": stage_planetfall_landed, "planetfall_eva": stage_planetfall_eva,
    "resize": stage_resize,
}


def smoke(out: Path, size: tuple[int, int], only: list[str] | None, display: dict[str, Any] | None = None) -> int:
    from starbound_remastered.sim import story

    from starbound_remastered.sim import sidequests

    os.environ.setdefault("SBH_TERRAIN_SYNC", "1")  # the Moon's terrain built in step: the same picture every run
    story.AUTO_START = False  # the screens under test, not the campaign's opening cutscene
    sidequests.HAILS = False  # nor a random hail
    out.mkdir(parents=True, exist_ok=True)
    data = out / "data"
    shutil.rmtree(data, ignore_errors=True)
    app = _make_app(data, size, display)
    report: dict[str, Any] = {"gl": app.window.gl_info, "size": list(size), "stages": {}}
    failures = 0
    try:
        for name, setup in STAGES.items():
            if only and name not in only:
                continue
            entry: dict[str, Any] = {}
            try:
                frames = setup(app)
                app.scenes.apply_pending()
                times = _run(app, frames)
                shot = out / f"{name}.png"
                app.window.capture_next = shot
                app.frame(1 / 60)
                stats = image_stats(shot)
                times.sort()
                # Real-scale space is mostly black (a ship against the stars has a mean near 2), so a frame
                # counts as drawn when it has some brightness and many colours; a blank one has neither.
                entry.update(ok=stats["distinct_colours"] > 150 and stats["mean"] > 1.5, screenshot=str(shot),
                             median_ms=round(times[len(times) // 2], 2), **stats)
                if not entry["ok"]:
                    entry["error"] = "image looks blank"
            except Exception as exc:  # noqa: BLE001 - every stage is reported, the run continues
                entry.update(ok=False, error=f"{type(exc).__name__}: {exc}", trace=traceback.format_exc(limit=6))
            failures += not entry["ok"]
            report["stages"][name] = entry
            print(f"{'PASS' if entry['ok'] else 'FAIL'} {name:10s} {entry.get('median_ms', '-')} ms "
                  f"{entry.get('error', '')}", flush=True)
            if not app.running and name != "resize":
                app.running = True
    finally:
        app.shutdown()
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(f"{len(report['stages']) - failures}/{len(report['stages'])} stages passed; report: {out / 'report.json'}")
    return 1 if failures else 0


SOL_BENCH_LEGS = (("earth", 420_000.0, 40.0, "horizon", 0.0, True), ("moon", 3_000.0, 75.0, "horizon", 10.0, False),
                  ("saturn", 3.0e8, 20.0, "body", -14.0, False))


def bench(out: Path, size: tuple[int, int], seconds: float, display: dict[str, Any], route: str = "galaxy") -> int:
    """Fly a fixed scripted route and measure real frame times (vsync off). ``route="sol"``: low Earth orbit,
    low over the Moon's terminator, then Saturn, a third of the time each, turning and burning."""
    from starbound_remastered.sim.ship import ShipControls
    from starbound_remastered.sim import story

    story.AUTO_START = False

    out.mkdir(parents=True, exist_ok=True)
    data = out / "data"
    shutil.rmtree(data, ignore_errors=True)
    app = _make_app(data, size, display)
    try:
        step = [0]
        if route in ("sol", "moon", "deep"):
            from starbound_remastered.sim.sol.flight import Controls6

            scene = _sol(app)
            _sol_place(scene, *SOL_BENCH_LEGS[0])

            def controls() -> Controls6:  # type: ignore[misc]
                n = step[0]
                step[0] += 1
                phase = (n // 180) % 4
                return Controls6(throttle=0.3 if phase == 0 else 0.0, yaw=0.6 if phase == 1 else 0.0,
                                 pitch=0.4 if phase == 2 else 0.0, roll=0.8 if phase == 3 else 0.0)
        else:
            scene = _flight(app)

            def controls() -> ShipControls:  # type: ignore[misc]
                n = step[0]
                step[0] += 1
                phase = (n // 240) % 4
                return ShipControls(thrust=phase != 3, rotate_left=phase == 1, rotate_right=phase == 2,
                                    brake=phase == 3, mine=n % 300 > 200)

        if route == "moon":
            return _bench_moon(app, out, size, seconds, display)
        if route == "planetfall":
            return _bench_planetfall(app, out, size, seconds, display)
        if route == "deep":
            return _bench_deep(app, out, size, seconds, display)
        scene.read_controls = controls  # type: ignore[method-assign]
        _run(app, 120)  # warm up caches and shaders
        legs = [time.perf_counter() + seconds * k / 3 for k in (1, 2)] if route == "sol" else []
        leg = 0
        times: list[float] = []
        gpu: list[float] = []
        end = time.perf_counter() + seconds
        while time.perf_counter() < end:
            if leg < len(legs) and time.perf_counter() > legs[leg]:
                leg += 1
                _sol_place(scene, *SOL_BENCH_LEGS[leg])
                _run(app, 10)
            t0 = time.perf_counter()
            app.frame(max(1 / 240, (times[-1] / 1000) if times else 1 / 60))
            times.append((time.perf_counter() - t0) * 1000)
            gpu.append(app.window.gpu_frame_ms)
        times.sort()
        gpu.sort()
        n = len(times)
        result = {
            "gl": app.window.gl_info, "size": list(size), "display": display, "frames": n, "seconds": seconds,
            "fps_mean": round(n / (sum(times) / 1000), 1), "median_ms": round(times[n // 2], 2),
            "p95_ms": round(times[int(n * 0.95)], 2), "p99_ms": round(times[int(n * 0.99)], 2),
            "gpu_median_ms": round(gpu[n // 2], 2), "game_size": list(app.window.size),
            "render_size": list(app.window.render_size),
            "python": py_platform.python_version(), "machine": py_platform.machine(),
            "route": route,
            "note": "Real measurement on this machine; vsync off; " + (
                "Sol: low Earth orbit, low over the Moon, Saturn; turns and burns." if route == "sol"
                else "scripted flight with mining and turns."),
        }
    finally:
        app.shutdown()
    (out / "bench.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return 0


def _bench_deep(app, out: Path, size: tuple[int, int], seconds: float, display: dict[str, Any]) -> int:  # type: ignore[no-untyped-def]
    """Phase 5's costliest views, a third of the time each: Cygnus X-1's disk from outside it (the lensing pass
    over the whole screen, weak field), Gaia BH1 from 100,000 km (the strong-field integration over the middle of the screen),
    and the telescope on the Orion Nebula at 16x with a long exposure (the deep-sky pass)."""
    from starbound_remastered.sim.sol.flight import Controls6

    scene = _sol(app)
    scene.read_controls = lambda: Controls6(yaw=0.05)

    def cygnus() -> None:
        _visit(app, "cygnus-x1", "cygnus-x1", 4.0e9, lift=20.0, turn=120.0, orbit=False)

    def gaia() -> None:
        # 100,000 km: the strong-field integration covers a disc 13 degrees across; the ship falls 6,000 km
        # in the leg's ten seconds (closer, it would fall in during the measurement).
        _visit(app, "gaia-bh1", "gaia-bh1", 1.0e8, lift=1.0, turn=178.0, orbit=False)

    def orion() -> None:
        _sol(app)
        _telescope(app, "m42", 2, 2)

    return _bench_legs(app, out, size, seconds, display, "deep",
                       (("cygnus x-1 disk", cygnus), ("gaia bh1 close", gaia), ("telescope m42", orion)),
                       "Real measurement on this machine; vsync off; black-hole lensing and the telescope.")


def _bench_legs(app, out: Path, size: tuple[int, int], seconds: float, display: dict[str, Any], route: str,  # type: ignore[no-untyped-def]
                legs, note: str) -> int:  # type: ignore[no-untyped-def]
    result: dict[str, Any] = {"gl": app.window.gl_info, "size": list(size), "display": display, "route": route,
                              "seconds": seconds, "legs": {}}
    try:
        for name, setup in legs:
            setup()
            app.scenes.apply_pending()
            _run(app, 60)  # settling: the eye adapts, shaders warm up
            times: list[float] = []
            gpu: list[float] = []
            end = time.perf_counter() + seconds / len(legs)
            while time.perf_counter() < end:
                t0 = time.perf_counter()
                app.frame(max(1 / 240, (times[-1] / 1000) if times else 1 / 60))
                times.append((time.perf_counter() - t0) * 1000)
                gpu.append(app.window.gpu_frame_ms)
            times.sort()
            gpu.sort()
            n = len(times)
            result["legs"][name] = {
                "frames": n, "fps_mean": round(n / (sum(times) / 1000), 1), "median_ms": round(times[n // 2], 2),
                "p95_ms": round(times[int(n * 0.95)], 2), "p99_ms": round(times[int(n * 0.99)], 2),
                "gpu_median_ms": round(gpu[n // 2], 2)}
        result.update(python=py_platform.python_version(), machine=py_platform.machine(), note=note)
    finally:
        app.shutdown()
    (out / "bench.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return 0


def _bench_moon(app, out: Path, size: tuple[int, int], seconds: float, display: dict[str, Any]) -> int:  # type: ignore[no-untyped-def]
    """The Moon: an orbit at 40 km over the terminator, the ship landed, then a walk beside it, a third of the
    time each. The terrain streams as in play (worker processes); each leg starts after a short settling."""
    from starbound_remastered.sim.sol.eva import EvaControls
    from starbound_remastered.sim.sol.flight import Controls6

    scene = _sol(app)
    scene.read_controls = lambda: Controls6(yaw=0.15)

    def orbit() -> None:
        _sol_place(scene, "moon", 40_000.0, 80.0, look="horizon", lift=-20.0, orbit=True)

    def landed() -> None:
        _moon_set_down(scene, _moon_up(scene, 62.0, 18.0), 120.0)
        scene.read_controls = lambda: Controls6()
        scene.camera.look_yaw = 0.0

    def walk() -> None:
        scene.world.sol.start_eva(scene.world)
        scene.read_eva_controls = lambda: EvaControls(forward=1.0, turn=0.2, lope=True)

    legs = (("orbit 40 km", orbit), ("landed", landed), ("on foot", walk))
    result: dict[str, Any] = {"gl": app.window.gl_info, "size": list(size), "display": display, "route": "moon",
                              "seconds": seconds, "legs": {}}
    try:
        for name, setup in legs:
            setup()
            _run(app, 180)  # streaming in and shaders warming up
            times: list[float] = []
            gpu: list[float] = []
            end = time.perf_counter() + seconds / 3
            while time.perf_counter() < end:
                t0 = time.perf_counter()
                app.frame(max(1 / 240, (times[-1] / 1000) if times else 1 / 60))
                times.append((time.perf_counter() - t0) * 1000)
                gpu.append(app.window.gpu_frame_ms)
            times.sort()
            gpu.sort()
            n = len(times)
            sv = scene._solview
            lt = sv.moon.terrain if sv is not None else None
            result["legs"][name] = {
                "frames": n, "fps_mean": round(n / (sum(times) / 1000), 1), "median_ms": round(times[n // 2], 2),
                "p95_ms": round(times[int(n * 0.95)], 2), "p99_ms": round(times[int(n * 0.99)], 2),
                "gpu_median_ms": round(gpu[n // 2], 2),
                "chunks_selected": len(lt.selected) if lt else 0, "chunks_drawn": lt.drawn if lt else 0,
                "select_ms": round(lt.select_ms, 2) if lt else 0.0}
        result.update(python=py_platform.python_version(), machine=py_platform.machine(),
                      note="Real measurement on this machine; vsync off; the Moon's terrain streamed by workers.")
    finally:
        app.shutdown()
    (out / "bench.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m starbound_remastered.smoke")
    parser.add_argument("--out", default=".smoke", help="directory for screenshots and the report")
    parser.add_argument("--size", default="1920x1080")
    parser.add_argument("--only", nargs="*", help=f"stages to run: {' '.join(STAGES)}")
    parser.add_argument("--bench", type=float, metavar="SECONDS", help="benchmark instead of smoke test")
    parser.add_argument("--route", choices=("galaxy", "sol", "moon", "deep", "planetfall"), default="galaxy", help="the benchmark's route")
    parser.add_argument("--display", default="{}", help='display overrides as JSON, e.g. {"msaa": 0}')
    args = parser.parse_args(argv)
    w, h = (int(v) for v in args.size.lower().split("x"))
    if args.bench:
        return bench(Path(args.out), (w, h), args.bench, json.loads(args.display), args.route)
    return smoke(Path(args.out), (w, h), args.only, json.loads(args.display))


if __name__ == "__main__":
    sys.exit(main())
