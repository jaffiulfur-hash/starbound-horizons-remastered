"""Planet surfaces in 3D: the landing zone's tile map as smooth lit terrain, plus its sky.

CPU side (:class:`TerrainModel`, pure Python, no GL): every tile type gets a height that says what
it does (rock and the zone boundary are impassable crags and mountains, water and lava sit in
hollows under a flat liquid surface, dunes ripple, the pad is flat). Heights live on a lattice of
half-tile spacing (a vertex at every tile centre, edge and corner), so a lone boulder is a peak
and a cliff face stays inside its rock tile; walkable tiles only average walkable neighbours, so
the explorer never climbs a crag. A gentle low-frequency swell rolls the whole zone except the pad.

The terrain is split into chunks (16x16 tiles), built incrementally under a time budget so the
landing descent and the first seconds on the ground never hitch. Vertices use the shared 12-float
format, drawn with the renderer's ``terrain`` program: ``in_mat`` = (metal, roughness, liquid)
with liquid 1 = water and 2 = lava, which the shader animates.

GPU side (:class:`TerrainPainter`, one per renderer, kept in ``Renderer.extras``): uploads chunks,
draws them with distance fog, and draws an atmospheric sky (gradient, sun disc, haze) and soft
contact shadows with two tiny programs of its own.
"""

from __future__ import annotations

import math
import struct
import time
from array import array
from collections.abc import Iterator
from typing import Any

import moderngl

from starbound_remastered.core.config import detail
from starbound_remastered.content.biomes import BIOMES
from starbound_remastered.gfx import depth, mathx
from starbound_remastered.gfx import materials as mats
from starbound_remastered.gfx import texpack
from starbound_remastered.gfx.camera import FrameView
from starbound_remastered.gfx.meshes import STRIDE
from starbound_remastered.sim.surface.tiles import PASSABLE, TILE_SIZE, Tile
from starbound_remastered.ui.theme import PALETTE, lerp_color, linear

HALF = TILE_SIZE / 2  # vertex spacing in world units
CHUNK_TILES = 16
CHUNK_UNITS = CHUNK_TILES * TILE_SIZE
CHUNK_VERTS = CHUNK_TILES * 2  # lattice cells per chunk side
MARGIN_TILES = 32  # mountains built beyond the zone's edge
WATER_LEVEL = -0.9
LAVA_LEVEL = -0.55
PAD_CALM = (48.0, 140.0)  # the swell fades in between these distances from the pad

LEVEL: dict[int, float] = {
    Tile.GROUND: 0.0, Tile.GROUND_ALT: 0.35, Tile.ROCK: 9.5, Tile.DEEP_WATER: -6.0, Tile.SHALLOW_WATER: -2.0,
    Tile.LAVA: -1.3, Tile.ICE: 0.15, Tile.VEGETATION: 0.45, Tile.CRYSTAL: 0.5, Tile.VENT: 2.2, Tile.DUNE: 2.2,
    Tile.CRATER: -1.8, Tile.BOUNDARY: 16.0, Tile.PAD: 0.2,
}
ROUGH: dict[int, float] = {
    Tile.GROUND: 0.3, Tile.GROUND_ALT: 0.4, Tile.ROCK: 3.2, Tile.DEEP_WATER: 0.8, Tile.SHALLOW_WATER: 0.3,
    Tile.LAVA: 0.2, Tile.ICE: 0.12, Tile.VEGETATION: 0.45, Tile.CRYSTAL: 0.6, Tile.VENT: 0.3, Tile.DUNE: 0.3,
    Tile.CRATER: 0.5, Tile.BOUNDARY: 7.0, Tile.PAD: 0.0,
}
# (metal, roughness) per tile type.
SURFACE: dict[int, tuple[float, float]] = {
    Tile.ICE: (0.0, 0.32), Tile.PAD: (0.35, 0.55), Tile.CRYSTAL: (0.1, 0.45), Tile.SHALLOW_WATER: (0.0, 0.6),
    Tile.DEEP_WATER: (0.0, 0.6), Tile.LAVA: (0.0, 0.7),
}
LIQUID = {Tile.DEEP_WATER: 1, Tile.SHALLOW_WATER: 1, Tile.LAVA: 2}


def _hash01(i: int, j: int, seed: int) -> float:
    h = (i * 73856093) ^ (j * 19349663) ^ (seed * 83492791)
    h = (h ^ (h >> 13)) * 1274126177
    return ((h ^ (h >> 16)) & 0xFFFF) / 65535.0


def _vnoise(x: float, y: float, seed: int) -> float:
    """Smooth value noise in -1..1."""
    xi, yi = math.floor(x), math.floor(y)
    fx, fy = x - xi, y - yi
    fx, fy = fx * fx * (3 - 2 * fx), fy * fy * (3 - 2 * fy)
    a = _hash01(xi, yi, seed)
    b = _hash01(xi + 1, yi, seed)
    c = _hash01(xi, yi + 1, seed)
    d = _hash01(xi + 1, yi + 1, seed)
    return ((a + (b - a) * fx) * (1 - fy) + (c + (d - c) * fx) * fy) * 2.0 - 1.0


# --- Atmosphere ------------------------------------------------------------------------------------------
class SkyLook:
    """Colours of the sky, the fog and the light for a world (all linear HDR)."""

    def __init__(self, profile: Any, biome_ids: tuple[str, ...], seed: int) -> None:
        atmo = profile.atmosphere
        kind = atmo.kind
        pressure = max(0.0, float(getattr(atmo, "pressure", 0.0)))
        temp = profile.temperature
        self.airless = kind == "none" or pressure < 0.02
        horizon: tuple[int, int, int]
        zenith: tuple[int, int, int]
        if kind == "breathable":
            horizon, zenith = (176, 206, 236), (58, 112, 206)
        elif kind == "thin":
            horizon, zenith = (150, 160, 178), (22, 30, 58)
        elif kind == "toxic":
            horizon, zenith = (214, 206, 120), (120, 134, 54)
        elif kind == "corrosive":
            horizon, zenith = (238, 168, 96), (140, 70, 40)
        elif kind == "dense":
            horizon, zenith = (236, 206, 150), (170, 120, 70)
        else:
            horizon, zenith = (36, 38, 48), (2, 3, 8)
        if not self.airless and temp > 380:
            horizon = lerp_color(horizon, PALETTE["orange"], 0.35)
        elif not self.airless and temp < 220:
            horizon = lerp_color(horizon, PALETTE["ice"], 0.3)
        # The ground's main colour bleeds into the haze a little.
        base = PALETTE[BIOMES[biome_ids[0]].colors[0]] if biome_ids else (128, 128, 128)
        horizon = lerp_color(horizon, base, 0.12)
        haze = 0.0 if self.airless else min(1.0, 0.35 + 0.4 * math.sqrt(pressure))
        brightness = 1.0 if not self.airless else 1.0
        self.horizon = linear(horizon, 0.95 * brightness)
        self.zenith = linear(zenith, 0.9 * brightness)
        self.haze = haze
        self.stars = 1.0 if self.airless else 0.35 if kind == "thin" else 0.0
        # Sun: a fixed, pleasant angle (the rules have no time of day).
        angle = (seed % 628) / 100.0
        # From the side and a little behind the follow camera, so faces towards the viewer are lit.
        side = 1.0 if seed % 2 else -1.0
        self.sun_dir = mathx.normalize((side * (0.55 + 0.25 * math.sin(angle)), 0.6 if not self.airless else 0.5,
                                        0.35 + 0.2 * math.cos(angle)))
        warm = (1.0, 0.95, 0.86)
        if kind in ("toxic", "dense"):
            warm = (1.0, 0.92, 0.7)
        elif kind == "corrosive":
            warm = (1.0, 0.8, 0.6)
        sun_gain = 1.75 if self.airless else 1.9 - 0.6 * min(1.0, pressure / 4.0)
        self.sun_color = (warm[0] * sun_gain, warm[1] * sun_gain, warm[2] * sun_gain)
        # Ambient: sky light from above, bounce from the ground below.
        if self.airless:
            self.ambient_sky = (0.05, 0.055, 0.07)
        else:
            self.ambient_sky = tuple(c * 0.28 for c in self.horizon)  # type: ignore[assignment]
        g = linear(base, 0.12)
        self.ambient_ground = (g[0], g[1], g[2])
        # Fog: thicker in denser air; airless worlds fade gently to black at the horizon.
        self.fog = self.horizon if not self.airless else (0.012, 0.013, 0.018)
        self.fog_density = 0.0011 if self.airless else 0.0011 + 0.0011 * min(1.0, math.sqrt(pressure / 3.0))

    def storm(self, amount: float) -> tuple[tuple[float, float, float], float]:
        """Fog colour and density during a storm (``amount`` 0..1)."""
        grey = (0.25, 0.24, 0.23)
        f = tuple(a + (b - a) * amount * 0.6 for a, b in zip(self.fog, grey))
        return f, self.fog_density * (1.0 + 2.2 * amount)  # type: ignore[return-value]


# --- CPU terrain ---------------------------------------------------------------------------------------
class TerrainModel:
    """Heights, colours and chunk meshes for one landing zone."""

    def __init__(self, surface_map: Any, seed: int) -> None:
        self.map = surface_map
        self.seed = seed & 0xFFFF
        size = surface_map.size
        self.size = size
        self.span = size + 2 * MARGIN_TILES  # tiles per side of the padded tables
        self.ready = False
        self.chunks: dict[tuple[int, int], tuple[array, array]] = {}
        self.generation = 0  # bumps whenever chunks change (the painter re-uploads)
        lo = -MARGIN_TILES // CHUNK_TILES
        hi = (size + MARGIN_TILES + CHUNK_TILES - 1) // CHUNK_TILES
        self.chunk_range = (lo, hi)
        self.all_keys = [(cx, cy) for cy in range(lo, hi) for cx in range(lo, hi)]
        self._prep: Iterator[None] | None = None
        self._heights: dict[tuple[int, int], float] = {}
        self._job: tuple[tuple[int, int], Iterator[None]] | None = None
        rng_phase = [_hash01(k, 7, self.seed) * 6.283 for k in range(4)]
        self._phase = rng_phase
        px, py = surface_map.pad_px()
        self.pad = (px, py)

    # Tables -------------------------------------------------------------------------------------------
    def _prepare_steps(self) -> Iterator[None]:
        m = self.map
        size, span, margin = self.size, self.span, MARGIN_TILES
        tiles = m.tiles
        biome = m.biome
        palette_cache: dict[tuple[int, int], tuple[float, float, float]] = {}
        self.t_level = array("f", bytes(4 * span * span))
        self.t_pass = bytearray(span * span)
        self.t_rough = array("f", bytes(4 * span * span))
        self.t_color = array("f", bytes(12 * span * span))
        self.t_mat = array("f", bytes(8 * span * span))
        self.t_kind = bytearray(span * span)
        self.t_material = bytearray(span * span)  # index into materials.MATERIALS
        material_cache: dict[tuple[int, int], int] = {}
        for ty in range(span):
            y = ty - margin
            for tx in range(span):
                x = tx - margin
                k = ty * span + tx
                inside = 0 <= x < size and 0 <= y < size
                if inside:
                    tile = tiles[y * size + x]
                    b = biome[y * size + x]
                else:
                    tile = Tile.BOUNDARY
                    b = biome[min(size - 1, max(0, y)) * size + min(size - 1, max(0, x))]
                level = LEVEL[tile]
                rough = ROUGH[tile]
                if not inside:
                    out = max(-x, x - size + 1, -y, y - size + 1)
                    level += min(46.0, out * 2.2) + 8.0 * math.sin(x * 0.21 + self._phase[0]) * math.sin(y * 0.17)
                    rough += min(5.0, out * 0.25)
                self.t_level[k] = level
                self.t_pass[k] = PASSABLE[tile]
                self.t_rough[k] = rough
                self.t_kind[k] = tile
                mkey = (b, tile)
                mat = material_cache.get(mkey)
                if mat is None:
                    ids = m.biome_ids
                    mat = material_cache[mkey] = mats.tile_material(tile, BIOMES[ids[min(b, len(ids) - 1)]])
                self.t_material[k] = mat
                key = (b, tile)
                col = palette_cache.get(key)
                if col is None:
                    col = self._tile_color(b, tile)
                    palette_cache[key] = col
                self.t_color[k * 3:k * 3 + 3] = array("f", col)
                metal, roughness = SURFACE.get(tile, (0.0, 0.9))
                self.t_mat[k * 2] = metal
                self.t_mat[k * 2 + 1] = roughness
            if ty % 24 == 23:
                yield None
        # Lone rocks are boulders; rock among rock rises into crags and cliffs.
        kinds, level = self.t_kind, self.t_level
        for k in range(span + 1, span * span - span - 1):
            if kinds[k] != Tile.ROCK:
                continue
            n = sum(1 for d in (-span - 1, -span, -span + 1, -1, 1, span - 1, span, span + 1)
                    if not PASSABLE[kinds[k + d]])
            level[k] = 3.6 + 0.8 * n
        # Rock is always there: cliffs, boulders, the zone's walls and every steep slope.
        self.materials = sorted(set(self.t_material) | {mats.ROCK})
        yield None
        self.ready = True
        _prebake(self)

    def _tile_color(self, biome_index: int, tile: int) -> tuple[float, float, float]:
        ids = self.map.biome_ids
        bdef = BIOMES[ids[min(biome_index, len(ids) - 1)]]
        base, accent = PALETTE[bdef.colors[0]], PALETTE[bdef.colors[1]]
        if tile == Tile.GROUND:
            c = base
        elif tile == Tile.GROUND_ALT:
            c = lerp_color(base, accent, 0.45)
        elif tile == Tile.ROCK:
            c = lerp_color(lerp_color(accent, base, 0.3), (70, 68, 72), 0.35)
        elif tile == Tile.BOUNDARY:
            c = lerp_color(lerp_color(accent, base, 0.5), (84, 82, 88), 0.45)
        elif tile == Tile.DEEP_WATER:
            c = lerp_color(base, (24, 34, 52), 0.7)
        elif tile == Tile.SHALLOW_WATER:
            c = lerp_color(base, PALETTE["sand"], 0.35)
        elif tile == Tile.LAVA:
            c = (60, 26, 18)
        elif tile == Tile.ICE:
            c = lerp_color(PALETTE["ice"], base, 0.25)
        elif tile == Tile.VEGETATION:
            c = lerp_color(PALETTE["moss"], accent if "vegetation" in bdef.features else base, 0.35)
        elif tile == Tile.CRYSTAL:
            c = lerp_color(base, PALETTE["orchid"], 0.35)
        elif tile == Tile.VENT:
            c = lerp_color(PALETTE["umber"], (28, 24, 22), 0.6)
        elif tile == Tile.DUNE:
            c = lerp_color(base, PALETTE["sand"], 0.25)
            c = lerp_color(c, (255, 255, 255), 0.08)
        elif tile == Tile.CRATER:
            c = lerp_color(base, (30, 30, 34), 0.35)
        elif tile == Tile.PAD:
            c = (92, 98, 110)
        else:
            c = base
        return linear(c, 0.78)

    def prepare(self, budget_ms: float = 1e9) -> bool:
        """Build the per-tile tables, a slice at a time. Returns ``True`` once ready."""
        if self.ready:
            return True
        if self._prep is None:
            self._prep = self._prepare_steps()
        deadline = time.perf_counter() + budget_ms / 1000.0
        for _ in self._prep:
            if time.perf_counter() > deadline:
                return self.ready
        return self.ready

    # Heights ------------------------------------------------------------------------------------------
    def swell(self, x: float, y: float) -> float:
        """The low-frequency roll of the land, calm around the pad."""
        p = self._phase
        s = 2.6 * math.sin(x * 0.0105 + p[1]) * math.sin(y * 0.0123 + p[2]) + 1.2 * math.sin((x * 0.6 + y) * 0.021 + p[3])
        d = math.hypot(x - self.pad[0], y - self.pad[1])
        lo, hi = PAD_CALM
        if d < hi:
            t = max(0.0, (d - lo) / (hi - lo))
            s *= t * t * (3 - 2 * t)
        return s

    def vertex_height(self, i: int, j: int) -> float:
        """Height of lattice vertex ``(i, j)`` (world x = ``i * HALF``, y = ``j * HALF``)."""
        span, m = self.span, MARGIN_TILES
        xs = ((i - 1) // 2,) if i & 1 else (i // 2 - 1, i // 2)
        ys = ((j - 1) // 2,) if j & 1 else (j // 2 - 1, j // 2)
        tot_p = tot_a = 0.0
        n_p = n_a = 0
        rough_p = rough_a = 0.0
        dune = pad = False
        for ty in ys:
            yy = min(span - 1, max(0, ty + m)) * span
            for tx in xs:
                k = yy + min(span - 1, max(0, tx + m))
                level = self.t_level[k]
                r = self.t_rough[k]
                tot_a += level
                n_a += 1
                if r > rough_a:
                    rough_a = r
                if self.t_pass[k]:
                    tot_p += level
                    n_p += 1
                    if r > rough_p:
                        rough_p = r
                kind = self.t_kind[k]
                if kind == Tile.PAD:
                    pad = True
                elif kind == Tile.DUNE:
                    dune = True
        x, y = i * HALF, j * HALF
        if n_p:
            h = tot_p / n_p
            if n_p < n_a:  # the foot of a rock or a drop-off: lean a little towards it
                h += 0.22 * ((tot_a - tot_p) / (n_a - n_p) - h)
            amp = rough_p
        else:
            h = tot_a / n_a
            amp = rough_a
        if pad:
            amp = 0.0
        elif amp > 0:
            h += amp * (0.7 * _vnoise(i * 0.31, j * 0.31, self.seed) + 0.3 * (_hash01(i, j, self.seed) * 2.0 - 1.0))
        if dune:
            h += 0.9 * math.sin(x * 0.16 + y * 0.05 + self._phase[0])
        return h + self.swell(x, y)

    def height_at(self, px: float, py: float) -> float:
        """Ground height under a world point (bilinear over the lattice)."""
        if not self.ready:
            self.prepare()
        fx, fy = px / HALF, py / HALF
        i, j = math.floor(fx), math.floor(fy)
        u, v = fx - i, fy - j
        cache = self._heights
        if len(cache) > 60000:
            cache.clear()
        h = []
        for key in ((i, j), (i + 1, j), (i, j + 1), (i + 1, j + 1)):
            value = cache.get(key)
            if value is None:
                value = cache[key] = self.vertex_height(*key)
            h.append(value)
        h00, h10, h01, h11 = h
        return (h00 * (1 - u) + h10 * u) * (1 - v) + (h01 * (1 - u) + h11 * u) * v

    def liquid_at(self, px: float, py: float) -> tuple[int, float] | None:
        """``(kind, surface height)`` of the liquid on the tile under a point, if any."""
        kind = LIQUID.get(int(self.map.tile(int(px // TILE_SIZE), int(py // TILE_SIZE))))
        if kind is None:
            return None
        return kind, (WATER_LEVEL if kind == 1 else LAVA_LEVEL) + self.swell(px, py)

    # Chunks -------------------------------------------------------------------------------------------
    def chunk_centre(self, key: tuple[int, int]) -> tuple[float, float]:
        return ((key[0] + 0.5) * CHUNK_UNITS, (key[1] + 0.5) * CHUNK_UNITS)

    def _chunk_steps(self, key: tuple[int, int]) -> Iterator[None]:
        cx, cy = key
        n = CHUNK_VERTS
        i0, j0 = cx * n, cy * n
        span, m = self.span, MARGIN_TILES
        w = n + 3  # heights with a one-vertex border for normals
        heights = array("f", bytes(4 * w * w))
        vh = self.vertex_height
        for b in range(w):
            j = j0 - 1 + b
            row = b * w
            for a in range(w):
                heights[row + a] = vh(i0 - 1 + a, j)
            if b % 8 == 7:
                yield None
        verts = array("f")
        idx = array("I")
        t_color, t_mat = self.t_color, self.t_mat
        inv = 1.0 / (2 * HALF)
        for b in range(n + 1):
            j = j0 + b
            ys = ((j - 1) // 2,) if j & 1 else (j // 2 - 1, j // 2)
            row = (b + 1) * w
            for a in range(n + 1):
                i = i0 + a
                xs = ((i - 1) // 2,) if i & 1 else (i // 2 - 1, i // 2)
                r = g = bl = metal = rough = 0.0
                cnt = 0
                for ty in ys:
                    yy = min(span - 1, max(0, ty + m)) * span
                    for tx in xs:
                        k = yy + min(span - 1, max(0, tx + m))
                        r += t_color[k * 3]
                        g += t_color[k * 3 + 1]
                        bl += t_color[k * 3 + 2]
                        metal += t_mat[k * 2]
                        rough += t_mat[k * 2 + 1]
                        cnt += 1
                c = 1.0 / cnt
                h = heights[row + a + 1]
                dx = (heights[row + a + 2] - heights[row + a]) * inv
                dz = (heights[row + w + a + 1] - heights[row - w + a + 1]) * inv
                ln = 1.0 / math.sqrt(dx * dx + 1.0 + dz * dz)
                # Steep faces read as bare rock: darken and grey them.
                steep = min(1.0, max(0.0, (math.sqrt(dx * dx + dz * dz) - 0.7) * 0.8))
                shade = 1.0 - 0.3 * steep
                verts.extend((i * HALF, h, j * HALF, -dx * ln, ln, -dz * ln,
                              (r * c * (1 - steep * 0.5) + 0.05 * steep) * shade,
                              (g * c * (1 - steep * 0.5) + 0.05 * steep) * shade,
                              (bl * c * (1 - steep * 0.5) + 0.05 * steep) * shade,
                              metal * c, rough * c, 0.0))
            if b % 8 == 7:
                yield None
        stride = n + 1
        # Rows from the south (nearest the follow camera, which looks north) first: front to back.
        for b in range(n - 1, -1, -1):
            for a in range(n):
                v00 = b * stride + a
                v10 = v00 + 1
                v01 = v00 + stride
                v11 = v01 + 1
                if (a + b) & 1:
                    idx.extend((v00, v01, v10, v10, v01, v11))
                else:
                    idx.extend((v00, v01, v11, v00, v11, v10))
        yield None
        # Liquid surfaces: half-cells on or next to a liquid tile, slightly overlapping the shore.
        kinds = self.t_kind
        base = len(verts) // STRIDE
        bed = idx
        idx = array("I")
        water_col = self._water_color()
        lava_col = linear((70, 24, 12))
        for b in range(n):
            j = j0 + b
            for a in range(n):
                i = i0 + a
                kind = 0
                for dj in (0, -1, 1):
                    for di in (0, -1, 1):
                        tx, ty = (i + di) >> 1, (j + dj) >> 1
                        k = min(span - 1, max(0, ty + m)) * span + min(span - 1, max(0, tx + m))
                        kind = LIQUID.get(kinds[k], 0)
                        if kind:
                            break
                    if kind:
                        break
                if not kind:
                    continue
                level = WATER_LEVEL if kind == 1 else LAVA_LEVEL
                col = water_col if kind == 1 else lava_col
                rough = 0.1 if kind == 1 else 0.75
                for (ci, cj) in ((i, j), (i, j + 1), (i + 1, j), (i + 1, j + 1)):
                    x, y = ci * HALF, cj * HALF
                    verts.extend((x, level + self.swell(x, y), y, 0.0, 1.0, 0.0, *col, 0.0, rough, float(kind)))
                idx.extend((base, base + 1, base + 2, base + 2, base + 1, base + 3))
                base += 4
        # Liquid first: the sunken bed under it then fails the depth test instead of being shaded twice.
        idx.extend(bed)
        self.chunks[key] = (verts, idx)
        self.generation += 1

    def _water_color(self) -> tuple[float, float, float]:
        ids = self.map.biome_ids
        if any(i in ("reef_shallows", "archipelago") for i in ids):
            return linear((30, 120, 130))
        if any(i in ("frozen_sea", "tundra_coast") for i in ids):
            return linear((60, 100, 130))
        return linear((22, 58, 104))

    def missing_near(self, x: float, y: float, radius: float) -> tuple[int, int] | None:
        """The nearest unbuilt chunk within ``radius`` of a point."""
        best, best_d = None, radius * radius
        for key in self.all_keys:
            if key in self.chunks:
                continue
            cx, cy = self.chunk_centre(key)
            d = (cx - x) ** 2 + (cy - y) ** 2
            if d < best_d:
                best, best_d = key, d
        return best

    def build_step(self, x: float, y: float, radius: float, budget_ms: float) -> bool:
        """Spend up to ``budget_ms`` building the chunks nearest ``(x, y)``. Returns ``True`` while work
        remains inside ``radius``."""
        deadline = time.perf_counter() + budget_ms / 1000.0
        if not self.prepare(budget_ms):
            return True
        while time.perf_counter() < deadline:
            if self._job is None:
                key = self.missing_near(x, y, radius)
                if key is None:
                    return False
                self._job = (key, self._chunk_steps(key))
            for _ in self._job[1]:
                if time.perf_counter() > deadline:
                    return True
            self._job = None
        return self.missing_near(x, y, radius) is not None or self._job is not None

    def build_chunk_now(self, key: tuple[int, int]) -> None:
        self.prepare()
        if self._job is not None and self._job[0] == key:
            for _ in self._job[1]:
                pass
            self._job = None
            return
        for _ in self._chunk_steps(key):
            pass


# --- GPU -----------------------------------------------------------------------------------------------
SKY_VS = """
#version 330 core
out vec2 v_ndc;
void main() {
    vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2) * 2.0 - 1.0;
    v_ndc = p;
    gl_Position = vec4(p, 1.0, 1.0);
}
"""

SKY_FS = """
#version 330 core
uniform vec3 u_right;
uniform vec3 u_up;
uniform vec3 u_forward;
uniform vec2 u_tan;
uniform vec3 u_zenith;
uniform vec3 u_horizon;
uniform vec3 u_sun_dir;
uniform vec3 u_sun_color;
uniform float u_haze;
uniform float u_glow;      // descent: plasma glow over everything
uniform vec3 u_glow_color;
uniform float u_stars;     // airless and thin skies show the stars
in vec2 v_ndc;
out vec4 f_color;
void main() {
    vec3 d = normalize(u_forward + u_right * v_ndc.x * u_tan.x + u_up * v_ndc.y * u_tan.y);
    float h = d.y;
    float t = pow(clamp(h, 0.0, 1.0), 0.55);
    vec3 c = mix(u_horizon, u_zenith, t);
    c = mix(c, u_horizon * 0.85, smoothstep(0.0, -0.25, h));
    float s = max(dot(d, normalize(u_sun_dir)), 0.0);
    c += u_sun_color * (pow(s, 2200.0) * 14.0 + pow(s, 260.0) * 0.9 * (0.35 + u_haze));
    c += u_sun_color * pow(s, 10.0) * 0.12 * u_haze;
    c += u_horizon * exp(-abs(h) * 14.0) * 0.18 * u_haze;
    c += u_glow_color * u_glow * (0.6 + 0.4 * (1.0 - abs(h)));
    if (u_stars > 0.0 && h > -0.05) {
        vec3 q = d * 340.0;
        vec3 cell = floor(q);
        vec3 f = fract(q) - 0.5;
        float n = fract(sin(dot(cell, vec3(127.1, 311.7, 74.7))) * 43758.5453);
        if (n > 0.985) {
            float b = (n - 0.985) / 0.015;
            float core = exp(-dot(f, f) * 40.0);
            vec3 tint = mix(vec3(1.0, 0.85, 0.7), vec3(0.75, 0.85, 1.0), fract(n * 91.7));
            c += tint * core * (0.3 + b * b * 4.0) * u_stars * smoothstep(-0.05, 0.15, h);
        }
    }
    f_color = vec4(c, 1.0);
}
"""

SHADOW_VS = """
#version 330 core
uniform mat4 u_vp;
in vec4 in_pos;   // xyz, strength
in vec2 in_uv;
out vec2 v_uv;
out float v_k;
void main() {
    v_uv = in_uv;
    v_k = in_pos.w;
    gl_Position = u_vp * vec4(in_pos.xyz, 1.0);
}
"""

SHADOW_FS = """
#version 330 core
in vec2 v_uv;
in float v_k;
out vec4 f_color;
void main() {
    float r = length(v_uv);
    float a = clamp(1.0 - r, 0.0, 1.0);
    f_color = vec4(0.0, 0.0, 0.0, a * a * v_k);
}
"""

GPU_CHUNKS = 200
SHADOW_CAPACITY = 64


class GpuChunk:
    def __init__(self, ctx: moderngl.Context, prog: moderngl.Program, verts: array, idx: array) -> None:
        from starbound_remastered.gfx.renderer import layout

        self.vbo = ctx.buffer(verts.tobytes())
        self.ibo = ctx.buffer(idx.tobytes())
        self.vao = ctx.vertex_array(prog, [(self.vbo, *layout(prog))], index_buffer=self.ibo, index_element_size=4)
        self.count = len(idx)

    def release(self) -> None:
        self.vao.release()
        self.vbo.release()
        self.ibo.release()


class TerrainPainter:
    """Draws terrain chunks, the sky and contact shadows. Get it with :func:`painter_for`."""

    def __init__(self, r: Any) -> None:
        from starbound_remastered.gfx.renderer import LRU

        self.r = r
        ctx = r.ctx
        self.ctx = ctx
        self.prog = r.terrain_prog
        self.sky_prog = ctx.program(vertex_shader=SKY_VS, fragment_shader=SKY_FS)
        self.sky_vao = ctx.vertex_array(self.sky_prog, [])
        self.shadow_prog = ctx.program(vertex_shader=SHADOW_VS, fragment_shader=SHADOW_FS)
        self.shadow_vbo = ctx.buffer(reserve=SHADOW_CAPACITY * 6 * 6 * 4, dynamic=True)
        self.shadow_vao = ctx.vertex_array(self.shadow_prog, [(self.shadow_vbo, "4f 2f", "in_pos", "in_uv")])
        self.chunks = LRU(GPU_CHUNKS, lambda c: c[1].release())
        self.last_chunks_drawn = 0
        self.bank = mats.MaterialBank(ctx, r.bakery, detail(r.config, "texture_quality"))
        # 4-channel value noise for the border wobble: two warp octaves per fetch instead of one.
        import random as _random

        self.noise4 = ctx.texture((256, 256), 4, _random.Random(0x7E4A).randbytes(256 * 256 * 4))
        self.noise4.repeat_x = self.noise4.repeat_y = True
        self.noise4.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
        self.noise4.build_mipmaps()
        # (model, material set, per-tile texture (colour, layer, kind), pad bounding box)
        self._tiles: tuple[Any, Any, Any, Any] | None = None

    def release(self) -> None:
        self.chunks.release_all()
        if self._tiles is not None:
            self._tiles[2].release()
            self._tiles = None
        self.bank.release()
        self.noise4.release()
        for obj in (self.sky_vao, self.sky_prog, self.shadow_vao, self.shadow_vbo, self.shadow_prog):
            obj.release()

    # Sky ----------------------------------------------------------------------------------------------
    def sky(self, view: FrameView, look: SkyLook, glow: float = 0.0, glow_color: tuple = (0.0, 0.0, 0.0),
            additive: bool = False, sky_scale: float = 1.0, stars: float = 0.0) -> None:
        from starbound_remastered.gfx.renderer import set_uniform

        ctx = self.ctx
        ctx.disable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)
        if additive:
            ctx.enable(moderngl.BLEND)
            ctx.blend_func = moderngl.ONE, moderngl.ONE
        p = self.sky_prog
        aspect = view.size[0] / max(1, view.size[1])
        t = math.tan(view.fov / 2)
        set_uniform(p, "u_right", view.right)
        set_uniform(p, "u_up", view.up)
        set_uniform(p, "u_forward", view.forward)
        set_uniform(p, "u_tan", (t * aspect, t))
        zen = (0.0, 0.0, 0.0) if additive else tuple(c * sky_scale for c in look.zenith)
        hor = (0.0, 0.0, 0.0) if additive else tuple(c * sky_scale for c in look.horizon)
        set_uniform(p, "u_zenith", zen)
        set_uniform(p, "u_horizon", hor)
        set_uniform(p, "u_sun_dir", look.sun_dir)
        set_uniform(p, "u_sun_color", look.sun_color)
        set_uniform(p, "u_haze", look.haze)
        set_uniform(p, "u_glow", glow)
        set_uniform(p, "u_glow_color", glow_color)
        set_uniform(p, "u_stars", stars)
        self.sky_vao.render(moderngl.TRIANGLES, vertices=3)
        self.r.draw_calls += 1
        if additive:
            ctx.disable(moderngl.BLEND)
        ctx.enable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)

    # Terrain ------------------------------------------------------------------------------------------
    def terrain(self, model: TerrainModel, view: FrameView, time_s: float, fog: tuple[float, float, float],
                fog_density: float, reach: float, sync_budget: int = 1) -> None:
        """Draw every built chunk within ``reach`` of the camera and in view. Up to ``sync_budget`` missing
        visible chunks are built on the spot (normally the scene has built them ahead of time)."""
        from starbound_remastered.gfx.renderer import set_uniform

        ctx = self.ctx
        ctx.enable(moderngl.DEPTH_TEST | moderngl.CULL_FACE)
        ctx.disable(moderngl.BLEND)
        p = self.prog
        ox, oy = view.origin
        set_uniform(p, "u_offset", (-ox, 0.0, -oy))
        set_uniform(p, "u_time", time_s)
        set_uniform(p, "u_fog", fog)
        set_uniform(p, "u_fog_density", fog_density)
        set_uniform(p, "u_noise", 6)
        self.r.noise_tex.use(6)
        self._bind_materials(model)
        ex, ez = view.eye[0] + ox, view.eye[2] + oy
        region = model.map.region_id
        drawn = 0
        radius = CHUNK_UNITS * 0.75 + 30.0
        todo = []
        for key in model.all_keys:
            cx, cy = model.chunk_centre(key)
            d2 = (cx - ex) ** 2 + (cy - ez) ** 2
            if d2 > (reach + radius) ** 2:
                continue
            if not view.in_view((cx - ox, 4.0, cy - oy), radius):
                continue
            todo.append((d2, key))
        todo.sort()  # front to back: hidden terrain fails the depth test before shading
        for _, key in todo:
            data = model.chunks.get(key)
            if data is None:
                if sync_budget <= 0:
                    continue
                sync_budget -= 1
                model.build_chunk_now(key)
                data = model.chunks.get(key)
                if data is None:
                    continue
            gkey = (region, key)
            entry = self.chunks.get(gkey)
            if entry is None or entry[0] is not data:
                if entry is not None:
                    entry[1].release()
                    del self.chunks[gkey]
                entry = self.chunks.fetch(gkey, lambda: (data, GpuChunk(ctx, p, data[0], data[1])))
            else:
                self.chunks.move_to_end(gkey)
            gpu = entry[1]
            gpu.vao.render(moderngl.TRIANGLES, vertices=gpu.count)
            drawn += 1
            self.r.draw_calls += 1
            self.r.triangles += gpu.count // 3
        self.last_chunks_drawn = drawn

    def _bind_materials(self, model: TerrainModel) -> None:
        """Bind the zone's baked materials (unit 11), its per-tile table (12) and the wobble noise (13)."""
        from starbound_remastered.gfx.renderer import set_uniform

        p = self.prog
        if not model.prepare(0.0):
            set_uniform(p, "u_mat_ready", 0.0)
            return
        self.bank.quality = detail(self.r.config, "texture_quality")
        self.bank.aniso_quality = detail(self.r.config, "anisotropy")
        self.bank.pack = texpack.active(self.r.config)
        mset = self.bank.for_zone(model.map.region_id, model.materials, model.seed)
        if self._tiles is None or self._tiles[0] is not model or self._tiles[1] is not mset:
            if self._tiles is not None:
                self._tiles[2].release()
            tex, box = self._tile_textures(model, mset)
            self._tiles = (model, mset, tex, box)
            set_uniform(p, "u_pad_box", box)
            layer = mset.layer
            n = mats.MAX_LAYERS
            ms = [mats.MATERIALS[m] for m in mset.materials]
            pad = [ms[-1]] * (n - len(ms))
            set_uniform(p, "u_mat_lo", [m.lo for m in ms + pad])
            set_uniform(p, "u_mat_hi", [m.hi for m in ms + pad])
            set_uniform(p, "u_mat_rough", [m.rough for m in ms + pad])
            set_uniform(p, "u_rock_layer", float(layer[mats.ROCK]))
            set_uniform(p, "u_table", (float(MARGIN_TILES), float(model.span)))
            set_uniform(p, "u_tile_size", float(TILE_SIZE))
            set_uniform(p, "u_mat_span", mats.SPAN)
        # Anisotropic filtering follows quality, which can change mid-game: off on low (about 1 ms on an iGPU).
        aniso = mats.anisotropy(detail(self.r.config, "anisotropy"), self.bank.bakery.integrated)
        if mset.pack is not None:
            # The texture pack's compressed maps: albedo + height on 11, the normal on 14.
            if getattr(mset, "_aniso", None) != aniso:
                for a in mset.pack:
                    a.set_anisotropy(aniso)
                mset._aniso = aniso
            mset.pack[0].use(11)
            mset.pack[1].use(14)
            set_uniform(p, "u_pack", 1.0)
            set_uniform(p, "u_mat_shift", mset.shift)
        else:
            if mset.array.anisotropy != aniso:
                mset.array.anisotropy = aniso
            mset.array.use(11)
            set_uniform(p, "u_pack", 0.0)
            set_uniform(p, "u_mat_shift", (0.0, 0.0))
        self._tiles[2].use(12)
        self.noise4.use(13)
        set_uniform(p, "u_mats_n", 14)
        set_uniform(p, "u_mats", 11)
        set_uniform(p, "u_tiles", 12)
        set_uniform(p, "u_noise4", 13)
        set_uniform(p, "u_mat_ready", 1.0)
        set_uniform(p, "u_mat_simple", 1.0 if detail(self.r.config, "terrain_detail") == "low" else 0.0)

    def _tile_textures(self, model: TerrainModel, mset: Any) -> tuple[Any, tuple[float, float, float, float]]:
        """One RGBA16F texel per tile of the padded zone table: the tile's linear colour (rgb), and in alpha
        ``layer * 4 + kind`` where kind is 2 for the landing pad (metal 0.35), 1 for crystal (metal 0.1),
        else 0. The shader blends colour across the same noisy, height-aware borders as the materials, so
        colour edges are as crisp as the texture instead of being smeared across a tile by the vertices.
        Also returns the pad's bounding box in table tiles (the shader only looks for pad edges near it)."""
        layer = mset.layer
        span = model.span
        n = span * span
        rgba = array("f", bytes(16 * n))
        rgba[0::4] = model.t_color[0::3]
        rgba[1::4] = model.t_color[1::3]
        rgba[2::4] = model.t_color[2::3]
        codes = array("f", bytes(4 * n))
        x0 = y0 = span
        x1 = y1 = -1
        for k, (m, kind) in enumerate(zip(model.t_material, model.t_kind)):
            code = 2 if kind == Tile.PAD else 1 if kind == Tile.CRYSTAL else 0
            codes[k] = float(layer[m] * 4 + code)
            if code == 2:
                tx, ty = k % span, k // span
                x0, y0, x1, y1 = min(x0, tx), min(y0, ty), max(x1, tx), max(y1, ty)
        rgba[3::4] = codes
        # Half floats: colours need no more, and the codes (< 4 * MAX_LAYERS) are exact. Half the fetch
        # bandwidth of f4, which an iGPU notices on a texture read twice per pixel.
        tex = self.ctx.texture((span, span), 4, struct.pack(f"<{4 * n}e", *rgba), dtype="f2")
        tex.filter = (moderngl.NEAREST, moderngl.NEAREST)
        box = (float(x0), float(y0), float(x1 + 1), float(y1 + 1)) if x1 >= 0 else (-99.0, -99.0, -98.0, -98.0)
        return tex, box

    def prebake(self, model: TerrainModel, boost_ms: float = 0.0, boost_frames: int = 0) -> bool:
        """Start baking a landing zone's ground materials before its terrain is drawn (during the descent),
        so the ground is at full resolution by touchdown. ``True`` once the zone's materials exist."""
        if not model.prepare(0.0):
            return False
        self.bank.quality = detail(self.r.config, "texture_quality")
        self.bank.aniso_quality = detail(self.r.config, "anisotropy")
        self.bank.pack = texpack.active(self.r.config)
        self.bank.for_zone(model.map.region_id, model.materials, model.seed)
        if boost_frames > 0:
            self.bank.bakery.boost(boost_ms, boost_frames)
        return True

    # Shadows ------------------------------------------------------------------------------------------
    def shadows(self, view: FrameView, blobs: list[tuple[tuple[float, float, float], float, float]]) -> None:
        """Soft dark discs on the ground: ``(camera-relative centre, radius, strength)``."""
        from starbound_remastered.gfx.renderer import set_uniform

        if not blobs:
            return
        data = array("f")
        for (x, y, z), rad, k in blobs[:SHADOW_CAPACITY]:
            c = ((x - rad, z - rad, -1.0, -1.0), (x + rad, z - rad, 1.0, -1.0), (x + rad, z + rad, 1.0, 1.0),
                 (x - rad, z + rad, -1.0, 1.0))
            for n in (0, 1, 2, 0, 2, 3):
                px, pz, u, v = c[n]
                data.extend((px, y, pz, k, u, v))
        ctx = self.ctx
        ctx.enable(moderngl.BLEND | moderngl.DEPTH_TEST)
        ctx.disable(moderngl.CULL_FACE)
        ctx.blend_func = moderngl.SRC_ALPHA, moderngl.ONE_MINUS_SRC_ALPHA
        ctx.fbo.depth_mask = False
        set_uniform(self.shadow_prog, "u_vp", mathx.to_bytes(depth.gpu(ctx, view.view_proj)))
        self.shadow_vbo.write(data.tobytes())
        self.shadow_vao.render(moderngl.TRIANGLES, vertices=len(data) // 6)
        ctx.fbo.depth_mask = True
        ctx.disable(moderngl.BLEND)
        ctx.enable(moderngl.CULL_FACE)
        self.r.draw_calls += 1


PREBAKE_BOOST_MS = 7.0     # the bake's GPU budget per frame while a zone is prebaked (the descent is cheap)
PREBAKE_BOOST_FRAMES = 300


def _prebake(model: TerrainModel) -> None:
    """A zone's tables are ready (normally during the landing descent): start baking its ground materials
    now, with a larger budget, instead of when the first terrain frame is drawn."""
    from starbound_remastered.gfx.renderer import Renderer

    ref = Renderer.current
    r = ref() if ref is not None else None
    if r is None or getattr(r, "ctx", None) is None:
        return
    try:
        painter_for(r).prebake(model, PREBAKE_BOOST_MS, PREBAKE_BOOST_FRAMES)
    except Exception:  # noqa: BLE001 - never let a bake problem stop a landing
        import logging

        logging.getLogger(__name__).exception("Ground prebake failed")


def painter_for(r: Any) -> TerrainPainter:
    """The renderer's terrain painter (created on first use, released with the renderer)."""
    for extra in r.extras:
        if isinstance(extra, TerrainPainter):
            return extra
    painter = TerrainPainter(r)
    r.extras.append(painter)
    return painter


def fog_tint(view: FrameView, p: tuple[float, float, float], fog: tuple[float, float, float],
             density: float) -> tuple[tuple[float, float, float], float, tuple[float, float, float]]:
    """Distance fog for a lit mesh drawn with ``Renderer.model``: returns ``(tint, flash, flash_color)``
    that blend the shaded colour towards the fog colour like the terrain shader does."""
    f = 1.0 - math.exp(-view.distance_to(p) * density)
    k = 1.0 - f
    return (k, k, k), f, fog
