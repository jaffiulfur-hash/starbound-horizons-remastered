"""Mesh builders. Pure Python and GPU-free, so they can be tested headless.

Every builder returns a :class:`MeshData`: interleaved float vertices and triangle indices.
The lit format is ``position(3) normal(3) colour(3)``; colours are linear 0-1 floats.

The game's sprites are rebuilt as 3D forms from their own pixel designs (:func:`voxel_mesh`):
each opaque pixel becomes a column whose height grows towards the middle of the silhouette,
so the ship seen from above is the original sprite, and from an angle a solid hull.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Sequence

from starbound_horizons.core.rng import rng_for

Color = tuple[int, int, int]
LIT_FORMAT = "3f 3f 3f"
LIT_ATTRS = ("in_pos", "in_normal", "in_color")
LIT_STRIDE = 9


@dataclass
class MeshData:
    vertices: list[float] = field(default_factory=list)
    indices: list[int] = field(default_factory=list)
    stride: int = LIT_STRIDE

    @property
    def vertex_count(self) -> int:
        return len(self.vertices) // self.stride

    @property
    def triangle_count(self) -> int:
        return len(self.indices) // 3

    def add_vertex(self, *values: float) -> int:
        self.vertices.extend(values)
        return self.vertex_count - 1

    def add_quad(self, corners: Sequence[tuple[float, float, float]], normal: tuple[float, float, float],
                 color: tuple[float, float, float]) -> None:
        """Four corners in counter-clockwise order seen from the side the normal points to."""
        base = self.vertex_count
        for c in corners:
            self.vertices.extend((*c, *normal, *color))
        self.indices.extend((base, base + 1, base + 2, base, base + 2, base + 3))

    def merge(self, other: "MeshData") -> None:
        base = self.vertex_count
        self.vertices.extend(other.vertices)
        self.indices.extend(i + base for i in other.indices)

    def bounds(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        s = self.stride
        xs, ys, zs = self.vertices[0::s], self.vertices[1::s], self.vertices[2::s]
        return (min(xs), min(ys), min(zs)), (max(xs), max(ys), max(zs))


def rgb(color: Color, factor: float = 1.0) -> tuple[float, float, float]:
    return (min(1.0, color[0] / 255 * factor), min(1.0, color[1] / 255 * factor), min(1.0, color[2] / 255 * factor))


# Voxel rebuilds of sprites ---------------------------------------------------------------------------
def _edge_distance(mask: list[list[bool]]) -> list[list[int]]:
    """Chebyshev distance of every opaque cell to the nearest transparent cell (or the border)."""
    h, w = len(mask), len(mask[0]) if mask else 0
    big = w + h
    dist = [[0 if not mask[y][x] else big for x in range(w)] for y in range(h)]
    changed = True
    while changed:
        changed = False
        for y in range(h):
            for x in range(w):
                if not mask[y][x]:
                    continue
                best = dist[y][x]
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        nx, ny = x + dx, y + dy
                        n = 0 if not (0 <= nx < w and 0 <= ny < h) else dist[ny][nx]
                        if n + 1 < best:
                            best = n + 1
                if best != dist[y][x]:
                    dist[y][x] = best
                    changed = True
    return dist


def voxel_mesh(pixels: Sequence[Sequence[Color | None]], unit: float = 1.0, base: float = 0.6,
               rise: float = 0.9, max_height: float = 4.0,
               raised: Callable[[Color], float] | None = None) -> MeshData:
    """Extrude a pixel grid (rows of colours, ``None`` = empty) into a closed, symmetric slab.

    The pixel at (x, y) becomes a column over world X = x, Z = y (one ``unit`` per pixel), centred on
    the grid's centre, from -h to +h where h grows with the distance to the silhouette's edge.
    ``raised(color)`` adds height to particular colours (a cockpit canopy, say).
    """
    h_px = len(pixels)
    w_px = max((len(r) for r in pixels), default=0)
    mask = [[x < len(pixels[y]) and pixels[y][x] is not None for x in range(w_px)] for y in range(h_px)]
    dist = _edge_distance(mask)
    heights = [[0.0] * w_px for _ in range(h_px)]
    for y in range(h_px):
        for x in range(w_px):
            if mask[y][x]:
                extra = raised(pixels[y][x]) if raised is not None else 0.0  # type: ignore[arg-type]
                heights[y][x] = min(max_height, base + rise * (dist[y][x] - 1) + extra) * unit
    cx, cz = w_px / 2.0, h_px / 2.0
    mesh = MeshData()

    def hgt(x: int, y: int) -> float:
        return heights[y][x] if 0 <= x < w_px and 0 <= y < h_px else 0.0

    for y in range(h_px):
        for x in range(w_px):
            if not mask[y][x]:
                continue
            h = heights[y][x]
            col = rgb(pixels[y][x])  # type: ignore[arg-type]
            side = rgb(pixels[y][x], 0.8)  # type: ignore[arg-type]
            x0, x1 = (x - cx) * unit, (x + 1 - cx) * unit
            z0, z1 = (y - cz) * unit, (y + 1 - cz) * unit
            mesh.add_quad(((x0, h, z1), (x1, h, z1), (x1, h, z0), (x0, h, z0)), (0.0, 1.0, 0.0), col)
            mesh.add_quad(((x0, -h, z0), (x1, -h, z0), (x1, -h, z1), (x0, -h, z1)), (0.0, -1.0, 0.0), side)
            # Side walls where the neighbour is lower; each covers [-h, -hn] and [hn, h].
            for nx, ny, normal in ((x + 1, y, (1.0, 0.0, 0.0)), (x - 1, y, (-1.0, 0.0, 0.0)),
                                   (x, y + 1, (0.0, 0.0, 1.0)), (x, y - 1, (0.0, 0.0, -1.0))):
                hn = hgt(nx, ny)
                if hn >= h:
                    continue
                for lo, hi in ((hn, h), (-h, -hn)):
                    if normal[0] > 0:
                        quad = ((x1, lo, z1), (x1, lo, z0), (x1, hi, z0), (x1, hi, z1))
                    elif normal[0] < 0:
                        quad = ((x0, lo, z0), (x0, lo, z1), (x0, hi, z1), (x0, hi, z0))
                    elif normal[2] > 0:
                        quad = ((x0, lo, z1), (x1, lo, z1), (x1, hi, z1), (x0, hi, z1))
                    else:
                        quad = ((x1, lo, z0), (x0, lo, z0), (x0, hi, z0), (x1, hi, z0))
                    mesh.add_quad(quad, normal, side)
    return mesh


def pixels_from_surface(surface, min_alpha: int = 128) -> list[list[Color | None]]:  # type: ignore[no-untyped-def]
    """Read a pygame sprite into a pixel grid (only the colours; faint pixels count as empty)."""
    w, h = surface.get_size()
    rows: list[list[Color | None]] = []
    for y in range(h):
        row: list[Color | None] = []
        for x in range(w):
            c = surface.get_at((x, y))
            row.append((c.r, c.g, c.b) if c.a >= min_alpha else None)
        rows.append(row)
    return rows


# Spheres and rocks ------------------------------------------------------------------------------------
def uv_sphere(segments: int = 32, rings: int = 16, color: tuple[float, float, float] = (1.0, 1.0, 1.0)) -> MeshData:
    """Unit sphere; normals equal positions."""
    mesh = MeshData()
    for r in range(rings + 1):
        phi = math.pi * r / rings
        y, ring_r = math.cos(phi), math.sin(phi)
        for s in range(segments + 1):
            theta = 2 * math.pi * s / segments
            x, z = ring_r * math.cos(theta), ring_r * math.sin(theta)
            mesh.vertices.extend((x, y, z, x, y, z, *color))
    row = segments + 1
    for r in range(rings):
        for s in range(segments):
            a, b = r * row + s, (r + 1) * row + s
            mesh.indices.extend((a, a + 1, b, a + 1, b + 1, b))
    return mesh


def icosphere(subdivisions: int = 2) -> tuple[list[tuple[float, float, float]], list[tuple[int, int, int]]]:
    t = (1.0 + math.sqrt(5.0)) / 2.0
    verts = [(-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
             (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1)]
    points = [tuple(c / math.sqrt(1 + t * t) for c in v) for v in verts]
    faces = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2),
             (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11),
             (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    for _ in range(subdivisions):
        cache: dict[tuple[int, int], int] = {}

        def midpoint(a: int, b: int) -> int:
            key = (min(a, b), max(a, b))
            if key not in cache:
                pa, pb = points[a], points[b]
                m = ((pa[0] + pb[0]) / 2, (pa[1] + pb[1]) / 2, (pa[2] + pb[2]) / 2)
                length = math.sqrt(sum(c * c for c in m))
                points.append(tuple(c / length for c in m))  # type: ignore[arg-type]
                cache[key] = len(points) - 1
            return cache[key]

        new_faces = []
        for a, b, c in faces:
            ab, bc, ca = midpoint(a, b), midpoint(b, c), midpoint(c, a)
            new_faces += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        faces = new_faces
    return points, faces  # type: ignore[return-value]


def rock_mesh(variant: int, subdivisions: int = 2) -> MeshData:
    """A lumpy unit-radius asteroid. Vertex colour is a shade (crevices darker); the tint comes per instance.

    Normals are left to the shader (flat shading from screen-space derivatives), which gives the
    faceted, low-poly look and keeps the mesh indexed with shared vertices.
    """
    rng = rng_for(0xA57E401D, variant)
    points, faces = icosphere(subdivisions)
    bumps = [(rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(0.08, 0.22),
              rng.uniform(1.5, 3.5)) for _ in range(7)]
    squash = (rng.uniform(0.85, 1.1), rng.uniform(0.65, 0.85), rng.uniform(0.85, 1.1))
    mesh = MeshData()
    for p in points:
        r = 1.0
        for bx, by, bz, amp, freq in bumps:
            r += amp * math.sin(freq * (p[0] * bx + p[1] * by + p[2] * bz) * math.pi)
        r = max(0.6, min(1.25, r * 0.92))
        shade = 0.7 + 0.3 * (r - 0.6) / 0.65
        x, y, z = p[0] * r * squash[0], p[1] * r * squash[1], p[2] * r * squash[2]
        mesh.vertices.extend((x, y, z, *p, shade, shade, shade))
    for a, b, c in faces:
        mesh.indices.extend((a, b, c))  # counter-clockwise seen from outside
    return mesh


def asteroid_tones(seed: int, radius: int) -> tuple[Color, ...]:
    """The four tones the original ``make_asteroid_sprite`` picks for this rock (same RNG sequence)."""
    from starbound_horizons.render.palette import PALETTE

    rng = rng_for(seed, radius)
    for _ in range(6):
        rng.uniform(0.0, 1.0)  # lobes (3) and amplitudes (3)
    for _ in range(3):
        rng.randint(2, 5)  # frequencies
    if rng.random() < 0.4:
        return PALETTE["gunmetal"], PALETTE["steel"], PALETTE["slate"], PALETTE["silver"]
    return PALETTE["umber"], PALETTE["rust"], PALETTE["clay"], PALETTE["sand"]


# Stations -----------------------------------------------------------------------------------------------
STATION_TRIMS = {"trade_hub": "gold", "refinery": "orange", "research": "cyan", "outpost": "lime",
                 "shipyard": "sky"}


def _add_box(mesh: MeshData, centre: tuple[float, float, float], half: tuple[float, float, float],
             color: tuple[float, float, float], yaw: float = 0.0) -> None:
    cx, cy, cz = centre
    hx, hy, hz = half
    c, s = math.cos(yaw), math.sin(yaw)

    def rot(x: float, y: float, z: float) -> tuple[float, float, float]:
        return (cx + x * c + z * s, cy + y, cz - x * s + z * c)

    def rn(n: tuple[float, float, float]) -> tuple[float, float, float]:
        return (n[0] * c + n[2] * s, n[1], -n[0] * s + n[2] * c)

    faces = (
        ((0, 1, 0), ((-hx, hy, hz), (hx, hy, hz), (hx, hy, -hz), (-hx, hy, -hz))),
        ((0, -1, 0), ((-hx, -hy, -hz), (hx, -hy, -hz), (hx, -hy, hz), (-hx, -hy, hz))),
        ((1, 0, 0), ((hx, -hy, hz), (hx, -hy, -hz), (hx, hy, -hz), (hx, hy, hz))),
        ((-1, 0, 0), ((-hx, -hy, -hz), (-hx, -hy, hz), (-hx, hy, hz), (-hx, hy, -hz))),
        ((0, 0, 1), ((-hx, -hy, hz), (hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz))),
        ((0, 0, -1), ((hx, -hy, -hz), (-hx, -hy, -hz), (-hx, hy, -hz), (hx, hy, -hz))),
    )
    for normal, corners in faces:
        mesh.add_quad([rot(*p) for p in corners], rn(normal), color)  # type: ignore[arg-type]


def torus(mesh: MeshData, major: float, minor: float, color: tuple[float, float, float], segments: int = 32,
          sides: int = 8, y: float = 0.0) -> None:
    base = mesh.vertex_count
    for i in range(segments + 1):
        u = 2 * math.pi * i / segments
        cu, su = math.cos(u), math.sin(u)
        for j in range(sides + 1):
            v = 2 * math.pi * j / sides
            cv, sv = math.cos(v), math.sin(v)
            nx, ny, nz = cu * cv, sv, su * cv
            mesh.vertices.extend(((major + minor * cv) * cu, y + minor * sv, (major + minor * cv) * su,
                                  nx, ny, nz, *color))
    row = sides + 1
    for i in range(segments):
        for j in range(sides):
            a, b = base + i * row + j, base + (i + 1) * row + j
            mesh.indices.extend((a, a + 1, b, a + 1, b + 1, b))


def cylinder(mesh: MeshData, radius: float, half_height: float, color: tuple[float, float, float],
             segments: int = 16, y: float = 0.0) -> None:
    base = mesh.vertex_count
    for i in range(segments + 1):
        a = 2 * math.pi * i / segments
        c, s = math.cos(a), math.sin(a)
        mesh.vertices.extend((radius * c, y - half_height, radius * s, c, 0.0, s, *color))
        mesh.vertices.extend((radius * c, y + half_height, radius * s, c, 0.0, s, *color))
    for i in range(segments):
        a = base + i * 2
        mesh.indices.extend((a, a + 1, a + 2, a + 1, a + 3, a + 2))
    for sign in (1.0, -1.0):  # caps
        centre = mesh.add_vertex(0.0, y + sign * half_height, 0.0, 0.0, sign, 0.0, *color)
        ring = mesh.vertex_count
        for i in range(segments + 1):
            a = 2 * math.pi * i / segments
            mesh.vertices.extend((radius * math.cos(a), y + sign * half_height, radius * math.sin(a),
                                  0.0, sign, 0.0, *color))
        for i in range(segments):
            if sign > 0:
                mesh.indices.extend((centre, ring + i + 1, ring + i))
            else:
                mesh.indices.extend((centre, ring + i, ring + i + 1))


def station_mesh(kind: str) -> MeshData:
    """A ring station after the original sprite: silver hub and spokes, slate ring, trim in the kind's colour.

    Unit size: the ring's outer edge is at radius 1 (scale by the station's radius).
    """
    from starbound_horizons.render.palette import PALETTE

    trim = rgb(PALETTE[STATION_TRIMS.get(kind, "teal")])
    silver, slate, steel = rgb(PALETTE["silver"]), rgb(PALETTE["slate"]), rgb(PALETTE["steel"])
    mesh = MeshData()
    torus(mesh, 0.82, 0.13, slate, segments=40, sides=8)
    cylinder(mesh, 0.24, 0.22, silver, segments=16)
    cylinder(mesh, 0.17, 0.36, steel, segments=12)
    for i in range(4):  # spokes, like the sprite's cross
        yaw = i * math.pi / 2
        _add_box(mesh, (0.5 * math.cos(yaw), 0.0, -0.5 * math.sin(yaw)), (0.3, 0.05, 0.06), silver, yaw)
    for i in range(4):  # trim pods on the ring between the spokes
        yaw = math.pi / 4 + i * math.pi / 2
        _add_box(mesh, (0.82 * math.cos(yaw), 0.0, -0.82 * math.sin(yaw)), (0.09, 0.17, 0.16), trim, yaw)
    _add_box(mesh, (0.0, 0.42, 0.0), (0.06, 0.08, 0.06), trim)  # mast beacon housing
    return mesh


def cube_mesh(color: tuple[float, float, float] = (1.0, 1.0, 1.0)) -> MeshData:
    mesh = MeshData()
    _add_box(mesh, (0.0, 0.0, 0.0), (0.5, 0.5, 0.5), color)
    return mesh


# Unlit helper geometry ------------------------------------------------------------------------------------
def ring_strip(segments: int = 128) -> list[float]:
    """Triangle-strip vertices ``(angle, side)`` for a ring; the shader places them at a radius ± width."""
    out: list[float] = []
    for i in range(segments + 1):
        a = 2 * math.pi * i / segments
        out.extend((a, -1.0, a, 1.0))
    return out


def fibonacci_directions(count: int, seed: int = 0x57A2) -> list[tuple[float, float, float]]:
    """Evenly spread unit directions with a little seeded jitter (the starfield)."""
    rng = rng_for(seed, count)
    golden = math.pi * (3.0 - math.sqrt(5.0))
    out = []
    for i in range(count):
        y = 1.0 - (i + 0.5) / count * 2.0
        r = math.sqrt(max(0.0, 1.0 - y * y))
        theta = golden * i + rng.uniform(-0.3, 0.3)
        out.append((r * math.cos(theta), y, r * math.sin(theta)))
    return out
