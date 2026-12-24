"""Planet surfaces in the remaster: the original rules and flow, with 3D terrain."""

from pygame.math import Vector2

from starbound_horizons.render.surface_art import CHUNK_TILES
from starbound_horizons.sim.surface.generator import SurfaceBuilder
from starbound_horizons.sim.surface.session import SurfaceControls, SurfaceSession
from starbound_horizons.sim.surface.tiles import TILE_INFO, TILE_SIZE, Tile

from remastered.gfx.terrain import TERRAIN_STRIDE, TILE_HEIGHT, chunk_count, chunk_mesh, height_at


def _land(flight, app, rocky: bool = False):  # type: ignore[no-untyped-def]
    world = flight.world
    system = world.current_system() or world.nearest_system()[0]
    planets = [p for p in world.system_contents(system).planets
               if p.profile and p.profile.planet_type != "gaseous"]
    planet = next((p for p in planets if p.profile.planet_type == "rocky"), planets[0]) if rocky else planets[0]
    pos = planet.position(system.pos, world.elapsed)
    flight.read_controls = lambda: __import__("starbound_horizons.sim.ship", fromlist=["ShipControls"]).ShipControls()
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):  # an approach side away from any station
        world.ship.pos.update(pos.x + dx * (planet.radius + 12), pos.y + dy * (planet.radius + 12))
        world.ship.vel.update(planet.velocity(world.elapsed))
        if world.interaction_target()[0] == "land":
            break
    assert world.interaction_target()[0] == "land"
    flight.try_land()
    app.scenes.apply_pending()
    assert type(app.scenes.top).__name__ == "Landing3DScene"
    for _ in range(600):
        app.frame(1 / 60)
        if type(app.scenes.top).__name__ == "Surface3DScene":
            return app.scenes.top
    raise AssertionError(f"never reached the surface: {type(app.scenes.top).__name__}")


def _surface_map(seed: int = 99):  # type: ignore[no-untyped-def]
    from starbound_horizons.sim.universe.planets import generate_profile

    profile = generate_profile(seed, 40, "medium", "G", 300)
    builder = SurfaceBuilder(profile, seed, "test:world", 0)
    while not builder.done:
        builder.advance(50.0)
    return builder.result, profile


def test_terrain_heights_follow_the_rules():
    # Impassable tiles are walls or pits; walkable ground stays within a step of zero.
    for tile in Tile:
        h = TILE_HEIGHT[int(tile)]
        if TILE_INFO[tile].passable:
            assert -2.0 <= h <= 1.5, tile
        else:
            assert h >= 9.0 or h <= -3.0, tile


def test_chunk_mesh_covers_every_tile_once():
    smap, _ = _surface_map()
    n = chunk_count(smap)
    assert n * CHUNK_TILES >= smap.size
    verts, idx = chunk_mesh(smap, 1, 1)
    assert len(verts) % TERRAIN_STRIDE == 0 and len(idx) % 6 == 0
    # Upward faces: their total area equals the chunk's area (runs merge but never overlap).
    area = 0.0
    for q in range(0, len(idx), 6):
        a, b, c = (verts[idx[q + k] * TERRAIN_STRIDE: idx[q + k] * TERRAIN_STRIDE + 6] for k in range(3))
        if a[4] == 1.0:
            area += abs((b[0] - a[0]) * (c[2] - a[2]) - (b[2] - a[2]) * (c[0] - a[0]))
    assert abs(area - (CHUNK_TILES * TILE_SIZE) ** 2) < 1e-3
    # Every vertex lies on its tile grid's heights.
    heights = set(TILE_HEIGHT.values())
    assert all(verts[i + 1] in heights for i in range(0, len(verts), TERRAIN_STRIDE))


def test_explorer_stands_on_the_terrain_height():
    smap, profile = _surface_map()
    session = SurfaceSession(smap, profile, 7)
    ex = session.explorer
    assert height_at(smap, ex.pos.x, ex.pos.y) == TILE_HEIGHT[int(session.tile_under())]


def test_landing_walking_and_takeoff(flight, app):
    surface = _land(flight, app, rocky=True)
    session = surface.session
    assert surface.camera.pitch > 0.6  # the tilted surface camera
    start = Vector2(session.explorer.pos)
    surface.read_controls = lambda: SurfaceControls(down=True)  # walk away from the ship
    for _ in range(90):
        app.frame(1 / 60)
    assert session.explorer.pos.distance_to(start) > 10
    # Same rules as the original: the explorer never enters an impassable tile.
    tile = session.tile_under()
    assert TILE_INFO[tile].passable
    # Back to the ship and take off: the visit is applied and flight resumes in 3D.
    session.explorer.pos.update(session.ship_pos.x, session.ship_pos.y + 4)
    session.explorer.prev_pos.update(session.explorer.pos)
    surface.read_controls = lambda: SurfaceControls()
    surface.handle_action("interact")
    app.scenes.apply_pending()
    for _ in range(120):
        app.frame(1 / 60)
        if type(app.scenes.top).__name__ == "Flight3DScene":
            break
    assert type(app.scenes.top).__name__ == "Flight3DScene"


def test_pausing_on_the_surface_uses_the_remastered_pause(flight, app):
    surface = _land(flight, app)
    surface.handle_action("pause")
    app.scenes.apply_pending()
    assert type(app.scenes.top).__name__ == "RemasteredPauseScene"
    frozen = surface.time
    for _ in range(30):
        app.frame(1 / 60)
    assert surface.time == frozen


def test_surface_matches_the_original_session(flight, app):
    """The same inputs give the same positions as a bare original SurfaceSession."""
    surface = _land(flight, app)
    reference = SurfaceSession(surface.map, surface.reading.profile, surface.session.seed,
                               set(surface.session.collected), set(surface.session.discovered))
    reference.explorer.pos.update(surface.session.explorer.pos)
    reference.explorer.vel.update(surface.session.explorer.vel)
    reference.time = surface.session.time
    controls = SurfaceControls(right=True, up=True)
    surface.read_controls = lambda: controls
    for _ in range(60):
        app.frame(1 / 60)
        reference.step(controls, 1 / 60)
    assert surface.session.explorer.pos.distance_to(reference.explorer.pos) < 1e-6
