"""Planet-surface relief: the original tile map as a height field. Pure Python (no GPU).

Each tile keeps the original rules (``sim/surface/tiles.py``); only its height is new, chosen so
the 3D shape says what the tile does: rock and the zone boundary are impassable cliffs, deep water
is sunk below the shore, and slow ground (dunes, shallows) sits slightly raised or lowered.

The terrain is built per 32x32-tile chunk, the original renderer's chunk size, so each chunk's mesh
pairs with the chunk texture the original ``SurfaceRenderer`` paints. Vertices are
``position(3) normal(3) uv(2)``. The uv addresses the chunk texture (0..1 across 256 px), and walls
reuse the texels of the tile they belong to.
"""

from __future__ import annotations

from starbound_horizons.render.surface_art import CHUNK_TILES
from starbound_horizons.sim.surface.tiles import TILE_SIZE, Tile

TERRAIN_FORMAT = "3f 3f 2f"
TERRAIN_STRIDE = 8

#: Height of each tile's top, in world units (original pixels; a tile is 8 wide).
TILE_HEIGHT: dict[int, float] = {
    Tile.GROUND: 0.0, Tile.GROUND_ALT: 0.0, Tile.ROCK: 9.0, Tile.DEEP_WATER: -3.0, Tile.SHALLOW_WATER: -1.5,
    Tile.LAVA: -1.0, Tile.ICE: 0.0, Tile.VEGETATION: 0.6, Tile.CRYSTAL: 0.8, Tile.VENT: 0.5, Tile.DUNE: 1.2,
    Tile.CRATER: -1.2, Tile.BOUNDARY: 14.0, Tile.PAD: 0.3,
}
CHUNK_UNITS = CHUNK_TILES * TILE_SIZE


def tile_height(surface_map, x: int, y: int) -> float:  # type: ignore[no-untyped-def]
    return TILE_HEIGHT[int(surface_map.tile(x, y))]


def height_at(surface_map, px: float, py: float) -> float:  # type: ignore[no-untyped-def]
    """Ground height under a world point (what the explorer stands on)."""
    return tile_height(surface_map, int(px // TILE_SIZE), int(py // TILE_SIZE))


def chunk_mesh(surface_map, cx: int, cy: int) -> tuple[list[float], list[int]]:  # type: ignore[no-untyped-def]
    """Vertices and indices for one chunk. Runs of equal height in a row share one top quad."""
    verts: list[float] = []
    idx: list[int] = []
    x0, y0 = cx * CHUNK_TILES, cy * CHUNK_TILES
    inv = 1.0 / CHUNK_UNITS

    def quad(corners, normal, uvs) -> None:  # type: ignore[no-untyped-def]
        base = len(verts) // TERRAIN_STRIDE
        for (px, py, pz), (u, v) in zip(corners, uvs):
            verts.extend((px, py, pz, *normal, u, v))
        idx.extend((base, base + 1, base + 2, base, base + 2, base + 3))

    for ty in range(CHUNK_TILES):
        y = y0 + ty
        tx = 0
        while tx < CHUNK_TILES:
            x = x0 + tx
            h = tile_height(surface_map, x, y)
            run = 1
            while tx + run < CHUNK_TILES and tile_height(surface_map, x + run, y) == h:
                run += 1
            # Top: world X = x * 8, Z = y * 8; uv in the chunk texture (v runs down the image = +Z).
            wx0, wx1 = x * TILE_SIZE, (x + run) * TILE_SIZE
            wz0, wz1 = y * TILE_SIZE, (y + 1) * TILE_SIZE
            u0, u1 = tx * TILE_SIZE * inv, (tx + run) * TILE_SIZE * inv
            v0, v1 = ty * TILE_SIZE * inv, (ty + 1) * TILE_SIZE * inv
            quad(((wx0, h, wz1), (wx1, h, wz1), (wx1, h, wz0), (wx0, h, wz0)), (0.0, 1.0, 0.0),
                 ((u0, v1), (u1, v1), (u1, v0), (u0, v0)))
            tx += run
        # Walls, tile by tile, wherever the neighbour is lower.
        for tx in range(CHUNK_TILES):
            x = x0 + tx
            h = tile_height(surface_map, x, y)
            wx0, wx1 = x * TILE_SIZE, (x + 1) * TILE_SIZE
            wz0, wz1 = y * TILE_SIZE, (y + 1) * TILE_SIZE
            u0, u1 = tx * TILE_SIZE * inv, (tx + 1) * TILE_SIZE * inv
            v0, v1 = ty * TILE_SIZE * inv, (ty + 1) * TILE_SIZE * inv
            for nx, ny, normal in ((x + 1, y, (1.0, 0.0, 0.0)), (x - 1, y, (-1.0, 0.0, 0.0)),
                                   (x, y + 1, (0.0, 0.0, 1.0)), (x, y - 1, (0.0, 0.0, -1.0))):
                hn = tile_height(surface_map, nx, ny)
                if hn >= h:
                    continue
                uvs = ((u0, v1), (u1, v1), (u1, v0), (u0, v0))
                if normal[0] > 0:
                    corners = ((wx1, hn, wz1), (wx1, hn, wz0), (wx1, h, wz0), (wx1, h, wz1))
                elif normal[0] < 0:
                    corners = ((wx0, hn, wz0), (wx0, hn, wz1), (wx0, h, wz1), (wx0, h, wz0))
                elif normal[2] > 0:
                    corners = ((wx0, hn, wz1), (wx1, hn, wz1), (wx1, h, wz1), (wx0, h, wz1))
                else:
                    corners = ((wx1, hn, wz0), (wx0, hn, wz0), (wx0, h, wz0), (wx1, h, wz0))
                quad(corners, normal, uvs)
    return verts, idx


def chunk_count(surface_map) -> int:  # type: ignore[no-untyped-def]
    return -(-surface_map.size // CHUNK_TILES)
