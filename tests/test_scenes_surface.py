"""Landing, surface and takeoff scenes (headless): the rules flow, the HUD, and the terrain model."""

from __future__ import annotations

import math

import pytest

from starbound_remastered.core.app import App, Frame
from starbound_remastered.core.config import Config
from starbound_remastered.gfx import terrain as terrain_mod
from starbound_remastered.sim.surface.session import SurfaceControls
from starbound_remastered.sim.surface.tiles import PASSABLE, TILE_SIZE, Tile

SEED = 777
DT = 1 / 60


@pytest.fixture()
def app(tmp_path):
    config = Config()
    config.gameplay.pause_on_focus_loss = False
    a = App(config, tmp_path, seed=SEED, save_config_on_exit=False, sound=False, headless=True)
    a.init()
    yield a
    a.shutdown()


@pytest.fixture()
def flight(app):
    from starbound_remastered.scenes.flight import FlightScene

    scene = FlightScene(app, SEED)
    app.start(scene)
    return scene


def landable_reading(flight, kind: str | None = None):
    world = flight.world
    for system in world.nearby_systems():
        for planet in world.system_contents(system).planets:
            for body in (planet, *planet.moons):
                if body.profile is not None and body.profile.landable and \
                        (kind is None or body.profile.planet_type == kind):
                    return world.find_world(body.id)
    raise AssertionError("no landable world near the start")


def frame_for(app) -> Frame:
    return Frame(None, app.canvas, app.window, app.time)


def land(app, flight, region: int = 0, skip: bool = True):
    """Land and (by default) skip the arrival cutscene, so the explorer is under control."""
    from starbound_remastered.scenes.surface import LandingScene, SurfaceScene

    reading = landable_reading(flight)
    landing = LandingScene(app, flight, reading, region)
    app.scenes.push(landing)
    app.scenes.apply_pending()
    for _ in range(3000):
        app.scenes.update(DT)
        landing.render(frame_for(app), 0.5)
        app.scenes.apply_pending()
        if isinstance(app.scenes.top, SurfaceScene):
            break
    surface = app.scenes.top
    assert isinstance(surface, SurfaceScene)
    surface.read_controls = lambda: SurfaceControls()
    if skip:
        surface.handle_action("leap")
        assert not surface.cutting
    return reading, landing, surface


def step(app, n: int = 1) -> None:
    for _ in range(n):
        app.scenes.update(DT)
        app.scenes.apply_pending()


# Landing ------------------------------------------------------------------------------------------------
def test_landing_generates_the_zone_and_hands_over(app, flight):
    reading, landing, surface = land(app, flight)
    assert landing.time >= 2.0  # the descent plays at least its minimum length
    assert surface.extra_time == pytest.approx(landing.time)
    assert surface.map is landing.builder.result
    assert surface.arrival > 0
    # The opening view's terrain was built during the descent.
    focus = surface.opening_focus()
    assert surface.terrain.missing_near(*focus, 300.0) is None
    assert any("LANDED ON" in t.text for t in surface.toasts)
    assert surface.music == "surface"


# Surface rules --------------------------------------------------------------------------------------------
def test_walking_moves_the_explorer_and_the_camera(app, flight):
    _, _, surface = land(app, flight)
    ex = surface.session.explorer
    start = ex.pos.copy()
    surface.read_controls = lambda: SurfaceControls(left=True)
    step(app, 150)  # 2.5 s: the legs need about a second to reach a run
    assert ex.pos.x < start.x - 8
    cx, _ = surface.camera.view_center()
    assert cx < start.x
    assert surface.walk_tick > 0


def test_collecting_a_sample(app, flight):
    _, _, surface = land(app, flight)
    session = surface.session
    node = session.remaining_nodes()[0]
    ex = session.explorer
    ex.pos.update(*node.centre_px())
    ex.prev_pos.update(ex.pos)
    step(app)
    assert ex.carried.get(node.resource) == node.amount
    assert node.id in flight.world.changes_for(surface.map.region_id).collected
    assert any(t.text.startswith(f"+{node.amount} ") for t in surface.toasts)


def test_surveying_a_structure_records_a_discovery(app, flight):
    _, _, surface = land(app, flight)
    session = surface.session
    s = surface.map.structures[0]
    ex = session.explorer
    ex.pos.update(*s.centre_px())
    ex.prev_pos.update(ex.pos)
    surface.handle_action("interact")
    assert s.id in flight.world.discoveries
    assert surface.discovery is not None and surface.discovery[0].id == s.id
    surface.handle_action("interact")
    assert any("ALREADY SURVEYED" in t.text for t in surface.toasts)


def test_pause_opens_the_pause_menu(app, flight):
    from starbound_remastered.scenes.pause import PauseScene

    _, _, surface = land(app, flight)
    surface.handle_action("pause")
    app.scenes.apply_pending()
    assert isinstance(app.scenes.top, PauseScene)


def test_hud_renders_headless_in_all_states(app, flight):
    _, _, surface = land(app, flight)
    session = surface.session
    session.storm_active = True
    session.quake_active = True
    surface.toast("TEST", (255, 255, 255))
    s = surface.map.structures[0]
    session.explorer.pos.update(*s.centre_px())
    surface.handle_action("interact")
    for alpha in (0.0, 0.5, 1.0):
        surface.render(frame_for(app), alpha)
    # Far from the ship: the pointer back to it is drawn without errors too.
    session.explorer.pos.update(40.0 * TILE_SIZE, 40.0 * TILE_SIZE)
    surface.render(frame_for(app), 1.0)
    assert surface.view is not None
    assert surface.diagnostics()[0].startswith("SURFACE")


# Takeoff ---------------------------------------------------------------------------------------------------
def test_takeoff_banks_samples_and_returns_to_flight(app, flight):
    from starbound_remastered.scenes.flight import FlightScene
    from starbound_remastered.scenes.surface import TakeoffScene

    reading, _, surface = land(app, flight)
    session = surface.session
    node = session.remaining_nodes()[0]
    session.explorer.pos.update(*node.centre_px())
    step(app)
    carried = dict(session.explorer.carried)
    assert carried
    before = {k: flight.world.ship.cargo.units(k) for k in carried}
    clock = flight.world.elapsed
    session.explorer.pos.update(session.ship_pos)
    session.explorer.prev_pos.update(session.ship_pos)
    surface.handle_action("interact")
    app.scenes.apply_pending()
    assert surface.cutting  # climbing aboard: a jump up onto the hull, into the cockpit, canopy closes
    for _ in range(600):
        if isinstance(app.scenes.top, TakeoffScene):
            break
        step(app)
    takeoff = app.scenes.top
    assert isinstance(takeoff, TakeoffScene)
    assert takeoff.placed
    assert flight.world.elapsed > clock
    for k, n in carried.items():
        assert flight.world.ship.cargo.units(k) == before[k] + n
    assert any("STORED IN CARGO" in n.text for n in flight.notices)
    assert app.saves.latest() is not None  # autosaved on the way up
    for _ in range(400):
        takeoff.render(frame_for(app), 0.5)
        step(app)
        if isinstance(app.scenes.top, FlightScene):
            break
    assert app.scenes.top is flight
    assert not flight.landed()


def test_takeoff_only_once(app, flight):
    _, _, surface = land(app, flight)
    surface.take_off()
    surface.take_off()
    assert len([op for op in app.scenes._pending if op[0] == "replace"]) == 1


# Terrain model -----------------------------------------------------------------------------------------------
def test_terrain_heights_follow_the_tiles(app, flight):
    _, _, surface = land(app, flight)
    t = surface.terrain
    m = surface.map
    px, py = m.pad_px()
    # The pad is flat.
    hs = [t.height_at(px + dx, py + dy) for dx in (-12, 0, 12) for dy in (-12, 0, 12)]
    assert max(hs) - min(hs) < 0.05
    # Walkable ground sits below the crags next to it.
    rock = [(x, y) for y in range(2, m.size - 2) for x in range(2, m.size - 2) if m.tile(x, y) == Tile.ROCK]
    for x, y in rock[:20]:
        top = t.height_at((x + 0.5) * TILE_SIZE, (y + 0.5) * TILE_SIZE)
        for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if PASSABLE[m.tile(nx, ny)]:
                assert t.height_at((nx + 0.5) * TILE_SIZE, (ny + 0.5) * TILE_SIZE) < top
    # Heights are continuous (no cracks between lattice cells).
    for k in range(200):
        x = 300.0 + k * 1.7
        assert abs(t.height_at(x, 500.0) - t.height_at(x + 0.05, 500.0)) < 0.5


def test_terrain_chunks_have_valid_meshes(app, flight):
    _, _, surface = land(app, flight)
    t = surface.terrain
    key = next(iter(t.chunks))
    verts, idx = t.chunks[key]
    assert len(verts) % terrain_mod.STRIDE == 0
    count = len(verts) // terrain_mod.STRIDE
    assert max(idx) < count and len(idx) % 3 == 0
    # Normals are unit length; liquid flags are 0, 1 or 2.
    for v in range(0, len(verts), terrain_mod.STRIDE * 97):
        n = verts[v + 3:v + 6]
        assert math.isclose(math.sqrt(sum(c * c for c in n)), 1.0, rel_tol=1e-3)
        assert verts[v + 11] in (0.0, 1.0, 2.0)


def test_terrain_builds_within_its_budget(app, flight):
    import time

    _, _, surface = land(app, flight)
    t = terrain_mod.TerrainModel(surface.map, 99)
    worst = 0.0
    for _ in range(400):
        t0 = time.perf_counter()
        more = t.build_step(*surface.map.pad_px(), 260.0, 3.0)
        worst = max(worst, time.perf_counter() - t0)
        if not more:
            break
    assert not more
    assert worst < 0.05  # a slice, never a whole map


def test_sky_looks_for_every_atmosphere():
    from starbound_remastered.sim.universe.planets import Atmosphere

    class P:
        temperature = 290.0
        planet_type = "rocky"

        def __init__(self, kind: str, pressure: float) -> None:
            self.atmosphere = Atmosphere(kind, pressure, ())

    for kind, pressure in (("none", 0.0), ("thin", 0.1), ("breathable", 1.0), ("toxic", 2.0), ("corrosive", 4.0),
                           ("dense", 60.0)):
        look = terrain_mod.SkyLook(P(kind, pressure), ("barren_plains",), 3)
        assert look.airless == (kind == "none")
        assert all(c >= 0 for c in look.horizon + look.zenith + look.fog)
        assert look.fog_density > 0
        fog, density = look.storm(1.0)
        assert density > look.fog_density


# Gravity, jumping and the camera ---------------------------------------------------------------------------
def test_jumping_on_the_surface_leaves_and_returns_to_the_ground(app, flight):
    _, _, surface = land(app, flight)
    step(app, 5)
    body = surface.body
    ground = surface.terrain.height_at(*surface.session.explorer.pos)
    assert body.grounded and body.h == pytest.approx(ground)
    surface.handle_action("leap")  # the jump key on foot
    step(app, 15)
    assert not body.grounded and body.h > ground + 0.5
    step(app, int(body.jump_airtime * 60) + 30)
    assert body.grounded


def test_walking_keys_follow_the_camera_heading(app, flight):
    from starbound_remastered.core.input import key_code

    _, _, surface = land(app, flight)
    del surface.read_controls  # the real controls, from held keys
    surface.camera.heading = 0.0  # looking along +x
    app.input._held_keys.add(key_code("w"))
    ex = surface.session.explorer
    start = ex.pos.copy()
    step(app, 120)  # 2 s: realistic legs take about a second to reach a run
    app.input.reset()
    assert ex.pos.x > start.x + 8 and abs(ex.pos.y - start.y) < 3


def test_right_drag_orbits_and_wheel_zooms(app, flight):
    import pygame

    _, _, surface = land(app, flight)
    cam = surface.camera
    heading, zoom = cam.heading, cam.zoom
    surface.handle_mouse(pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=3, pos=(0, 0)))
    surface.handle_mouse(pygame.event.Event(pygame.MOUSEMOTION, rel=(100, -40), buttons=(0, 0, 1), pos=(0, 0)))
    surface.handle_mouse(pygame.event.Event(pygame.MOUSEBUTTONUP, button=3, pos=(0, 0)))
    assert cam.heading != heading
    surface.handle_mouse(pygame.event.Event(pygame.MOUSEMOTION, rel=(100, 0), buttons=(0, 0, 0), pos=(0, 0)))
    after = cam.heading
    surface.handle_mouse(pygame.event.Event(pygame.MOUSEWHEEL, x=0, y=1))
    assert cam.heading == after and cam.zoom < zoom
