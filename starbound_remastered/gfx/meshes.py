"""Procedural, smooth-shaded models (pure Python; no assets).

Vertices are ``position(3) normal(3) albedo(3, linear) material(3: metal, roughness, emissive)``.
Model space: +X forward (the ship's heading), +Y up, +Z to the right of the heading's left... i.e.
the renderer's ``mathx.model`` yaw maps +X onto the original heading. One unit is one original
pixel, so a ship whose collision radius is 6 is about 16 units long.
"""

from __future__ import annotations

import math
import random
from array import array
from dataclasses import dataclass, field

from starbound_remastered.content.paints import PAINTS
from starbound_remastered.ui.theme import linear

STRIDE = 12
MESH_FORMAT = "3f 3f 3f 3f"
Material = tuple[float, float, float]  # metal, roughness, emissive

PAINT: Material = (0.15, 0.38, 0.0)
METAL: Material = (0.9, 0.32, 0.0)
DARK_METAL: Material = (0.8, 0.5, 0.0)
GLASS: Material = (0.0, 0.06, 0.0)
GLOW: Material = (0.0, 0.5, 1.0)
MATTE: Material = (0.0, 0.85, 0.0)


@dataclass
class MeshData:
    vertices: array = field(default_factory=lambda: array("f"))
    indices: array = field(default_factory=lambda: array("I"))
    #: Hull plating on hard-surface models: 0 none; 1 a ship's (the shader's own panel lines, or the texture
    #: pack's plating when installed); 1.25 a ship's from the pack only; 2 a station's, from the pack only.
    panels: float = 0.0

    @property
    def vertex_count(self) -> int:
        return len(self.vertices) // STRIDE

    def add_vertex(self, p, n, color, mat) -> int:  # type: ignore[no-untyped-def]
        self.vertices.extend((p[0], p[1], p[2], n[0], n[1], n[2], color[0], color[1], color[2],
                              mat[0], mat[1], mat[2]))
        return self.vertex_count - 1

    def tri(self, a: int, b: int, c: int) -> None:
        self.indices.extend((a, b, c))

    def merge(self, other: "MeshData") -> "MeshData":
        base = self.vertex_count
        self.vertices.extend(other.vertices)
        self.indices.extend(i + base for i in other.indices)
        return self

    def transformed(self, fn_pos, fn_normal) -> "MeshData":  # type: ignore[no-untyped-def]
        out = MeshData()
        v = self.vertices
        for i in range(0, len(v), STRIDE):
            p = fn_pos((v[i], v[i + 1], v[i + 2]))
            n = _norm(fn_normal((v[i + 3], v[i + 4], v[i + 5])))
            out.vertices.extend((*p, *n, *v[i + 6:i + 12]))
        out.indices = array("I", self.indices)
        return out

    def moved(self, dx: float = 0.0, dy: float = 0.0, dz: float = 0.0, sx: float = 1.0, sy: float = 1.0,
              sz: float = 1.0, yaw: float = 0.0, pitch: float = 0.0, roll: float = 0.0) -> "MeshData":
        """Scale, then rotate (roll about X, pitch about Z, yaw about Y), then translate."""
        def rot(p):  # type: ignore[no-untyped-def]
            x, y, z = p
            if roll:
                c, s = math.cos(roll), math.sin(roll)
                y, z = y * c - z * s, y * s + z * c
            if pitch:
                c, s = math.cos(pitch), math.sin(pitch)
                x, y = x * c - y * s, x * s + y * c
            if yaw:
                c, s = math.cos(yaw), math.sin(yaw)
                x, z = x * c + z * s, -x * s + z * c
            return (x, y, z)

        def fp(p):  # type: ignore[no-untyped-def]
            x, y, z = rot((p[0] * sx, p[1] * sy, p[2] * sz))
            return (x + dx, y + dy, z + dz)

        def fn(n):  # type: ignore[no-untyped-def]
            return rot((n[0] / sx, n[1] / sy, n[2] / sz))

        return self.transformed(fp, fn)

    def mirrored_z(self) -> "MeshData":
        out = self.transformed(lambda p: (p[0], p[1], -p[2]), lambda n: (n[0], n[1], -n[2]))
        idx = out.indices
        for i in range(0, len(idx), 3):
            idx[i + 1], idx[i + 2] = idx[i + 2], idx[i + 1]
        return out


def _norm(v):  # type: ignore[no-untyped-def]
    length = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]) or 1.0
    return (v[0] / length, v[1] / length, v[2] / length)


def _sub(a, b):  # type: ignore[no-untyped-def]
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _cross(a, b):  # type: ignore[no-untyped-def]
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def smooth_normals(mesh: MeshData) -> MeshData:
    """Recompute vertex normals by area-weighted face normals (welded by shared indices)."""
    v = mesh.vertices
    n = [[0.0, 0.0, 0.0] for _ in range(mesh.vertex_count)]
    idx = mesh.indices
    for i in range(0, len(idx), 3):
        a, b, c = idx[i], idx[i + 1], idx[i + 2]
        pa, pb, pc = (v[a * STRIDE:a * STRIDE + 3], v[b * STRIDE:b * STRIDE + 3], v[c * STRIDE:c * STRIDE + 3])
        fn = _cross(_sub(pb, pa), _sub(pc, pa))
        for k in (a, b, c):
            n[k][0] += fn[0]
            n[k][1] += fn[1]
            n[k][2] += fn[2]
    for k, nn in enumerate(n):
        u = _norm(nn)
        v[k * STRIDE + 3:k * STRIDE + 6] = array("f", u)
    return mesh


# Primitives ---------------------------------------------------------------------------------------------
def loft(sections: list[tuple[float, float, float, float, float]], segments: int, color, mat,  # type: ignore[no-untyped-def]
         cap_front: bool = True, cap_back: bool = True, squareness: float = 0.0) -> MeshData:
    """A smooth body along +X through elliptical sections ``(x, y_centre, half_height, half_width, flat)``.

    ``squareness`` (0..1) pushes the ellipses towards rounded rectangles; ``flat`` flattens the
    underside of a section (0 = elliptical, 1 = flat belly)."""
    mesh = MeshData()
    rings = []
    for x, yc, hh, hw, flat in sections:
        ring = []
        for j in range(segments):
            a = j / segments * 2 * math.pi
            ca, sa = math.cos(a), math.sin(a)
            if squareness:
                e = 2.0 / (2.0 + squareness * 6.0)
                ca = math.copysign(abs(ca) ** e, ca)
                sa = math.copysign(abs(sa) ** e, sa)
            y = sa * hh
            if y < 0:
                y *= 1.0 - flat * 0.7
            ring.append(mesh.add_vertex((x, yc + y, ca * hw), (0.0, sa, ca), color, mat))
        rings.append(ring)
    for r in range(len(rings) - 1):
        a, b = rings[r], rings[r + 1]
        for j in range(segments):
            k = (j + 1) % segments
            mesh.tri(a[j], b[k], a[k])
            mesh.tri(a[j], b[j], b[k])
    smooth_normals(mesh)
    for ring, cap, sign in ((rings[0], cap_back, -1.0), (rings[-1], cap_front, 1.0)):
        if not cap:
            continue
        v = mesh.vertices
        cx = sum(v[i * STRIDE] for i in ring) / len(ring)
        cy = sum(v[i * STRIDE + 1] for i in ring) / len(ring)
        centre = mesh.add_vertex((cx, cy, 0.0), (sign, 0.0, 0.0), color, mat)
        edge = [mesh.add_vertex(tuple(v[i * STRIDE:i * STRIDE + 3]), (sign, 0.0, 0.0), color, mat) for i in ring]
        for j in range(segments):
            k = (j + 1) % segments
            if sign > 0:
                mesh.tri(centre, edge[k], edge[j])
            else:
                mesh.tri(centre, edge[j], edge[k])
    return mesh


def uv_sphere(rings: int = 32, segments: int = 64, color=(1.0, 1.0, 1.0), mat: Material = MATTE) -> MeshData:  # type: ignore[no-untyped-def]
    mesh = MeshData()
    for i in range(rings + 1):
        phi = math.pi * i / rings
        y, r = math.cos(phi), math.sin(phi)
        for j in range(segments + 1):
            th = 2 * math.pi * j / segments
            p = (r * math.cos(th), y, r * math.sin(th))
            mesh.add_vertex(p, p, color, mat)
    for i in range(rings):
        for j in range(segments):
            a = i * (segments + 1) + j
            b = a + segments + 1
            mesh.tri(a, a + 1, b)
            mesh.tri(a + 1, b + 1, b)
    return mesh


def icosphere(subdivisions: int = 2, color=(1.0, 1.0, 1.0), mat: Material = MATTE) -> MeshData:  # type: ignore[no-untyped-def]
    t = (1.0 + math.sqrt(5.0)) / 2.0
    verts = [_norm(p) for p in ((-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0), (0, -1, t), (0, 1, t),
                                (0, -1, -t), (0, 1, -t), (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1))]
    faces = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2),
             (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11),
             (6, 2, 10), (8, 6, 7), (9, 8, 1)]
    for _ in range(subdivisions):
        cache: dict[tuple[int, int], int] = {}

        def mid(a: int, b: int) -> int:
            key = (min(a, b), max(a, b))
            if key not in cache:
                pa, pb = verts[a], verts[b]
                verts.append(_norm(((pa[0] + pb[0]) / 2, (pa[1] + pb[1]) / 2, (pa[2] + pb[2]) / 2)))
                cache[key] = len(verts) - 1
            return cache[key]

        new = []
        for a, b, c in faces:
            ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
            new += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        faces = new
    mesh = MeshData()
    for p in verts:
        mesh.add_vertex(p, p, color, mat)
    for a, b, c in faces:
        mesh.tri(a, b, c)  # counter-clockwise seen from outside
    return mesh


def cylinder(radius: float, length: float, segments: int, color, mat: Material, r2: float | None = None,  # type: ignore[no-untyped-def]
             caps: bool = True) -> MeshData:
    """Along +X from 0 to ``length``; ``r2`` tapers the far end."""
    r2 = radius if r2 is None else r2
    return loft([(0.0, 0.0, radius, radius, 0.0), (length, 0.0, r2, r2, 0.0)], segments, color, mat,
                cap_front=caps, cap_back=caps)


def box(sx: float, sy: float, sz: float, color, mat: Material) -> MeshData:  # type: ignore[no-untyped-def]
    mesh = MeshData()
    hx, hy, hz = sx / 2, sy / 2, sz / 2
    faces = [((1, 0, 0), [(hx, -hy, -hz), (hx, hy, -hz), (hx, hy, hz), (hx, -hy, hz)]),
             ((-1, 0, 0), [(-hx, -hy, hz), (-hx, hy, hz), (-hx, hy, -hz), (-hx, -hy, -hz)]),
             ((0, 1, 0), [(-hx, hy, -hz), (-hx, hy, hz), (hx, hy, hz), (hx, hy, -hz)]),
             ((0, -1, 0), [(-hx, -hy, hz), (-hx, -hy, -hz), (hx, -hy, -hz), (hx, -hy, hz)]),
             ((0, 0, 1), [(hx, -hy, hz), (hx, hy, hz), (-hx, hy, hz), (-hx, -hy, hz)]),
             ((0, 0, -1), [(-hx, -hy, -hz), (-hx, hy, -hz), (hx, hy, -hz), (hx, -hy, -hz)])]
    for n, quad in faces:
        i = [mesh.add_vertex(p, n, color, mat) for p in quad]
        mesh.tri(i[0], i[1], i[2])
        mesh.tri(i[0], i[2], i[3])
    return mesh


def torus(major: float, minor: float, seg_major: int, seg_minor: int, color, mat: Material) -> MeshData:  # type: ignore[no-untyped-def]
    """In the XZ plane around the Y axis."""
    mesh = MeshData()
    for i in range(seg_major + 1):
        a = 2 * math.pi * i / seg_major
        ca, sa = math.cos(a), math.sin(a)
        for j in range(seg_minor + 1):
            b = 2 * math.pi * j / seg_minor
            cb, sb = math.cos(b), math.sin(b)
            n = (ca * cb, sb, sa * cb)
            p = ((major + minor * cb) * ca, minor * sb, (major + minor * cb) * sa)
            mesh.add_vertex(p, n, color, mat)
    for i in range(seg_major):
        for j in range(seg_minor):
            a = i * (seg_minor + 1) + j
            b = a + seg_minor + 1
            mesh.tri(a, a + 1, b)
            mesh.tri(a + 1, b + 1, b)
    return mesh


def wing(root_x: tuple[float, float], tip_x: tuple[float, float], span: float, thickness: float,  # type: ignore[no-untyped-def]
         z0: float, y: float, color, mat: Material, dihedral: float = 0.0) -> MeshData:
    """A tapered, swept slab from the body side (z0) out to +Z (span); ``root_x``/``tip_x`` = (back, front)."""
    mesh = MeshData()
    zt = z0 + span
    yt = y + span * dihedral
    ht, hr = thickness * 0.35, thickness * 0.5
    top = [(root_x[0], y + hr * 0.4, z0), (root_x[1], y + hr, z0), (tip_x[1], yt + ht, zt), (tip_x[0], yt + ht * 0.4, zt)]
    bot = [(p[0], p[1] - (hr if p[2] == z0 else ht) * 1.4, p[2]) for p in top]
    quads = [(top[0], top[1], top[2], top[3]), (bot[3], bot[2], bot[1], bot[0]),
             (bot[1], bot[2], top[2], top[1]), (bot[3], bot[0], top[0], top[3]),
             (bot[2], bot[3], top[3], top[2])]
    for q in quads:
        nrm = _norm(_cross(_sub(q[1], q[0]), _sub(q[2], q[0])))
        i = [mesh.add_vertex(p, nrm, color, mat) for p in q]
        mesh.tri(i[0], i[2], i[1])
        mesh.tri(i[0], i[3], i[2])
    return mesh


# Models ------------------------------------------------------------------------------------------------
# The player ship's fitted points, in model space (+X nose, +Y up, +Z starboard), for effects.
MINING_EMITTER = (8.05, -1.45, 0.0)  # the chin turret's lens: the mining beam starts here
NOZZLES = ((-9.9, 0.3, 3.6), (-9.9, 0.3, -3.6))  # the twin main engine bells
CORE_NOZZLE = (-8.45, 0.35, 0.0)  # the small centreline sustainer
NAV_LIGHTS = {  # position, colour name (ui.theme.PALETTE); port red, starboard green, white strobes on the fins
    "starboard": ((-3.0, -0.55, 9.9), "lime"),
    "port": ((-3.0, -0.55, -9.9), "red"),
    "fin_starboard": ((-8.7, 4.45, 4.55), "white"),
    "fin_port": ((-8.7, 4.45, -4.55), "white"),
}
#: Reaction-control ports: (position, outward direction). Turning to starboard fires the nose's port
#: ports and the tail's starboard ports, and the other way round.
RCS_PORTS = (
    ((6.2, 0.45, 1.45), (0.0, 0.0, 1.0)), ((6.2, 0.45, -1.45), (0.0, 0.0, -1.0)),
    ((-6.2, 0.3, 4.95), (0.0, 0.0, 1.0)), ((-6.2, 0.3, -4.95), (0.0, 0.0, -1.0)),
)

_HULL = [(-8.0, 0.25, 1.5, 2.3, 0.6), (-6.5, 0.25, 2.0, 2.9, 0.6), (-3.5, 0.3, 2.35, 3.0, 0.55),
         (-0.5, 0.35, 2.35, 2.75, 0.5), (2.5, 0.25, 2.0, 2.2, 0.45), (5.5, 0.05, 1.45, 1.5, 0.35),
         (8.0, -0.1, 0.8, 0.85, 0.3), (9.6, -0.2, 0.3, 0.32, 0.2), (10.1, -0.2, 0.06, 0.07, 0.0)]


def _section_at(sections, x: float):  # type: ignore[no-untyped-def]
    """A loft section linearly interpolated at ``x``."""
    for a, b in zip(sections, sections[1:]):
        if a[0] <= x <= b[0]:
            t = (x - a[0]) / ((b[0] - a[0]) or 1.0)
            return tuple(a[i] + (b[i] - a[i]) * t for i in range(5))
    return sections[0] if x < sections[0][0] else sections[-1]


def band(sections, x: float, width: float, grow: float, segments: int, color, mat,  # type: ignore[no-untyped-def]
         squareness: float = 0.0) -> MeshData:
    """A thin collar hugging a lofted body at ``x``: armour seams, frames and ribs."""
    rows = []
    for xx in (x - width / 2, x + width / 2):
        _, yc, hh, hw, flat = _section_at(sections, xx)
        rows.append((xx, yc, hh + grow, hw + grow, flat))
    return loft(rows, segments, color, mat, squareness=squareness)


def player_ship(canopy: bool = True, paint: str = "survey") -> MeshData:
    """The survey cutter: a white armoured hull with a framed canopy, amber livery, a chin mining turret,
    side intakes, ribbed twin engine nacelles with flared bells, canted fins and wingtip sensor pods."""
    colours = PAINTS[paint]
    white, grey, stripe = linear(colours.hull), linear(colours.trim), linear(colours.stripe)
    dark, gun = linear((40, 46, 58)), linear((78, 86, 100))
    glass, glow = linear((18, 36, 64)), linear((120, 220, 255))
    mesh = MeshData()
    mesh.panels = 1.0
    mesh.merge(loft(_HULL, 24, white, PAINT, squareness=0.3))
    # Armour seams around the hull, a raised dorsal saddle and a ventral keel plate.
    for x, w in ((-5.6, 0.22), (-2.6, 0.22), (6.6, 0.2)):
        mesh.merge(band(_HULL, x, w, 0.05, 24, dark, DARK_METAL, squareness=0.3))
    saddle = [(-7.4, 0.75, 1.55, 1.7, 1.0), (-5.5, 0.8, 2.0, 2.0, 1.0), (-2.6, 0.85, 2.05, 2.0, 1.0),
              (-0.9, 0.7, 1.85, 1.6, 1.0)]
    mesh.merge(loft(saddle, 20, grey, PAINT, squareness=0.55))
    keel = [(-7.0, -0.35, 1.55, 1.8, 0.0), (-3.0, -0.45, 1.85, 2.1, 0.0), (2.0, -0.35, 1.55, 1.5, 0.0),
            (4.6, -0.25, 1.15, 1.0, 0.0)]
    mesh.merge(loft(keel, 18, gun, DARK_METAL, squareness=0.5))
    # Livery: a dorsal stripe on the saddle and twin chevrons on the nose.
    mesh.merge(box(6.0, 0.16, 0.55, stripe, PAINT).moved(dx=-4.1, dy=2.88))
    for s in (1, -1):
        mesh.merge(box(2.4, 0.12, 0.28, stripe, PAINT).moved(dx=6.6, dy=1.3, dz=0.55 * s, yaw=0.32 * s, roll=0.5 * s))
    # Canopy with frame hoops and a centre bar (a separate part on the landed ship, where it opens).
    if canopy:
        mesh.merge(ship_canopy())
    # Sensor dome and a swept antenna behind the canopy.
    mesh.merge(icosphere(1, gun, METAL).moved(dx=-1.6, dy=2.75, sx=0.45, sy=0.3, sz=0.45))
    mesh.merge(cylinder(0.05, 1.5, 6, gun, METAL, r2=0.03).moved(dx=-3.2, dy=2.85, pitch=math.pi / 2 + 0.6))
    # Chin mining turret with its lens.
    pod = [(4.4, -1.15, 0.35, 0.45, 0.0), (5.2, -1.3, 0.55, 0.6, 0.0), (7.2, -1.35, 0.45, 0.5, 0.0),
           (7.8, -1.42, 0.3, 0.33, 0.0)]
    mesh.merge(loft(pod, 14, dark, DARK_METAL))
    mesh.merge(band(pod, 6.1, 0.18, 0.04, 14, stripe, PAINT))
    mesh.merge(cylinder(0.24, 0.25, 12, glow, GLOW).moved(dx=7.75, dy=MINING_EMITTER[1]))
    # Paired parts, built for starboard (+Z) and mirrored to port.
    nacelle = [(-9.0, 0.0, 1.15, 1.15, 0.0), (-8.4, 0.0, 1.35, 1.35, 0.0), (-4.0, 0.0, 1.3, 1.3, 0.0),
               (-2.2, 0.0, 1.05, 1.05, 0.0), (-1.4, 0.0, 0.65, 0.65, 0.0)]
    side = MeshData()
    nz, ny = NOZZLES[0][2], NOZZLES[0][1]
    side.merge(loft(nacelle, 16, dark, DARK_METAL).moved(dy=ny, dz=nz))
    for x in (-7.7, -7.1, -6.5):
        side.merge(band(nacelle, x, 0.18, 0.06, 16, gun, METAL).moved(dy=ny, dz=nz))
    side.merge(band(nacelle, -3.0, 0.35, 0.04, 16, stripe, PAINT).moved(dy=ny, dz=nz))
    side.merge(cylinder(1.25, 0.9, 16, gun, METAL, r2=1.05, caps=False).moved(dx=-9.9, dy=ny, dz=nz))
    side.merge(cylinder(0.95, 0.15, 16, glow, GLOW).moved(dx=-9.75, dy=ny, dz=nz))
    # Side intake ahead of the wing root.
    intake = [(-1.4, 0.2, 0.5, 0.3, 0.0), (0.2, 0.25, 0.75, 0.48, 0.0), (1.5, 0.3, 0.7, 0.42, 0.0)]
    side.merge(loft(intake, 12, grey, PAINT, squareness=0.5).moved(dz=2.75))
    side.merge(box(0.12, 1.05, 0.6, dark, DARK_METAL).moved(dx=1.5, dy=0.3, dz=2.75))
    # Main wing, a darker leading-edge glove and the amber tip.
    side.merge(wing((-7.8, -2.4), (-7.0, -4.6), 6.6, 0.85, 3.3, -0.2, white, PAINT, dihedral=-0.05))
    side.merge(wing((-2.9, -1.8), (-4.9, -4.3), 6.2, 0.7, 3.6, -0.12, gun, DARK_METAL, dihedral=-0.05))
    side.merge(box(2.2, 0.32, 0.45, stripe, PAINT).moved(dx=-5.6, dy=-0.55, dz=9.4))
    # Wingtip sensor pod (hardpoint) on a short pylon.
    side.merge(cylinder(0.34, 4.6, 10, grey, PAINT, r2=0.16).moved(dx=-7.6, dy=-0.55, dz=9.9))
    side.merge(box(2.2, 0.35, 0.2, gun, DARK_METAL).moved(dx=-5.6, dy=-0.6, dz=9.7))
    # Canted tail fin on the nacelle.
    fin = wing((-9.3, -6.4), (-9.0, -8.1), 3.2, 0.35, 0.0, 0.0, white, PAINT)
    side.merge(fin.moved(roll=-(math.pi / 2 - 0.3), dy=1.5, dz=nz))
    side.merge(box(1.0, 0.14, 0.38, stripe, PAINT).moved(dx=-8.55, dy=3.9, dz=4.4, roll=-(math.pi / 2 - 0.3)))
    # Reaction-control nubs.
    for (px, py, pz), _ in RCS_PORTS[0::2]:
        side.merge(box(0.45, 0.35, 0.22, gun, METAL).moved(dx=px, dy=py, dz=pz - 0.11))
    mesh.merge(side).merge(side.mirrored_z())
    # Centreline sustainer.
    mesh.merge(cylinder(1.0, 0.7, 14, gun, METAL, r2=0.85, caps=False).moved(dx=-8.8, dy=CORE_NOZZLE[1]))
    mesh.merge(cylinder(0.8, 0.12, 14, glow, GLOW).moved(dx=-8.6, dy=CORE_NOZZLE[1]))
    return mesh


HOSTILE_STYLES = {
    "raider": ((150, 60, 50), (60, 50, 50), (255, 120, 60)),
    "gunship": ((120, 50, 50), (50, 44, 44), (255, 90, 50)),
    "patrol": ((210, 216, 226), (60, 70, 90), (120, 200, 255)),
}


#: Paint for the ships of the traffic (``sim.traffic``): (hull, trim) pairs; a ship's name picks one.
TRAFFIC_LIVERIES = (((196, 188, 170), (170, 80, 50)), ((150, 164, 176), (60, 110, 150)),
                    ((176, 170, 120), (70, 70, 76)), ((206, 208, 212), (50, 130, 110)),
                    ((140, 132, 126), (190, 150, 60)), ((168, 180, 160), (110, 60, 110)))


def traffic_ship(class_id: str, livery: int = 0) -> MeshData:
    """Working ships, nose along +X, about 18 units long like the hostile ships. Freighters: a spine of cargo
    boxes behind a small bridge. Shuttles: a rounded cabin with stub wings. Survey ships: a slim hull with a
    dish and a sensor boom. Ore haulers: an open frame round three hoppers."""
    body_c, trim_c = TRAFFIC_LIVERIES[livery % len(TRAFFIC_LIVERIES)]
    body, trim, dark, glow = linear(body_c), linear(trim_c), linear((58, 60, 66)), linear((255, 190, 120))
    mesh = MeshData()
    if class_id == "freighter":
        mesh.merge(box(15.0, 0.9, 0.9, dark, DARK_METAL).moved(dx=-0.5))  # the spine
        for i in range(4):  # containers, in two alternating paints
            mesh.merge(box(2.9, 2.6, 4.4, trim if i % 2 else body, PAINT).moved(dx=-5.6 + i * 3.2))
        mesh.merge(loft([(6.0, 0.3, 1.5, 1.9, 0.5), (8.0, 0.4, 1.3, 1.6, 0.4), (9.4, 0.3, 0.6, 0.9, 0.3)],
                        10, body, PAINT, squareness=0.5))  # the bridge
        mesh.merge(box(1.6, 2.2, 3.6, dark, DARK_METAL).moved(dx=-8.0))  # the drive block
        for z in (-1.1, 1.1):
            mesh.merge(cylinder(0.8, 0.4, 10, glow, GLOW).moved(dx=-9.2, dz=z))
    elif class_id == "hauler":
        for z in (-2.4, 2.4):  # the frame
            mesh.merge(box(14.0, 0.5, 0.5, dark, DARK_METAL).moved(dx=-1.0, dz=z))
        for i in range(3):  # the hoppers
            mesh.merge(cylinder(2.0, 3.4, 10, trim, PAINT, r2=1.5).moved(dx=-6.6 + i * 4.0))
        mesh.merge(box(3.0, 2.0, 3.0, body, PAINT).moved(dx=7.2, dy=0.3))  # the cab
        mesh.merge(box(1.4, 2.4, 5.2, dark, DARK_METAL).moved(dx=-8.2))
        for z in (-1.6, 1.6):
            mesh.merge(cylinder(0.9, 0.4, 10, glow, GLOW).moved(dx=-9.3, dz=z))
    elif class_id == "surveyor":
        mesh.merge(loft([(-7, 0, 1.2, 1.5, 0.5), (-2, 0.1, 1.6, 1.8, 0.5), (4, 0.1, 1.2, 1.3, 0.4), (7, 0, 0.4, 0.5, 0.3)],
                        14, body, PAINT, squareness=0.2))
        mesh.merge(cylinder(0.14, 5.5, 6, dark, DARK_METAL).moved(dx=6.5))  # the sensor boom
        mesh.merge(cylinder(2.4, 0.5, 14, trim, PAINT, r2=0.5).moved(dx=-2.6, dy=2.6))  # the dish
        mesh.merge(box(0.3, 1.4, 0.3, dark, DARK_METAL).moved(dx=-2.4, dy=1.8))
        for z in (-3.6, 3.6):  # solar panels
            mesh.merge(box(3.0, 0.15, 4.2, trim, PAINT).moved(dx=-3.6, dz=z))
        mesh.merge(cylinder(1.0, 0.4, 12, glow, GLOW).moved(dx=-7.4))
    else:  # shuttle
        mesh.merge(loft([(-6, 0, 1.8, 2.2, 0.6), (-1, 0.2, 2.2, 2.6, 0.6), (4, 0.2, 1.8, 2.2, 0.5), (7.5, 0, 0.7, 1.0, 0.3)],
                        14, body, PAINT, squareness=0.45))
        mesh.merge(box(7.0, 0.35, 0.5, trim, PAINT).moved(dx=0.0, dy=0.9, dz=2.5))  # the cheat line, each side
        mesh.merge(box(7.0, 0.35, 0.5, trim, PAINT).moved(dx=0.0, dy=0.9, dz=-2.5))
        for z in (-3.6, 3.6):  # stub wings
            mesh.merge(box(3.2, 0.4, 3.0, body, PAINT).moved(dx=-3.6, dy=-0.4, dz=z))
        mesh.merge(box(2.4, 2.0, 0.3, trim, PAINT).moved(dx=-4.8, dy=2.4))  # the fin
        for z in (-1.0, 1.0):
            mesh.merge(cylinder(0.8, 0.4, 10, glow, GLOW).moved(dx=-6.4, dz=z))
    mesh.panels = 1.25
    return mesh


def hostile_ship(class_id: str, accent: tuple[int, int, int] | None = None) -> MeshData:
    """Raiders: angular, rust-red, forward prongs. Gunships: heavier, with turrets. Patrols: civil cutters."""
    mesh = _hostile_ship(class_id, accent)
    mesh.panels = 1.25  # hull plating from the texture pack only
    return mesh


def _hostile_ship(class_id: str, accent: tuple[int, int, int] | None = None) -> MeshData:
    body_c, dark_c, glow_c = HOSTILE_STYLES.get(class_id, HOSTILE_STYLES["raider"])
    if accent is not None and class_id == "patrol":
        body_c = tuple(int(c * 0.5 + 0.5 * a) for c, a in zip(body_c, accent))  # type: ignore[assignment]
    body, dark, glow = linear(body_c), linear(dark_c), linear(glow_c)
    if class_id == "gunship":
        hull = loft([(-9, 0, 2.2, 3.6, 0.5), (-4, 0.2, 3.2, 4.6, 0.5), (3, 0.2, 2.8, 3.8, 0.4), (9, 0, 1.4, 2.0, 0.3)],
                    8, body, PAINT, squareness=0.7)
        mesh = MeshData().merge(hull)
        for z in (-4.5, 4.5):
            pod = cylinder(1.6, 9.0, 10, dark, DARK_METAL, r2=1.2).moved(dx=-9.5, dz=z)
            gun = cylinder(0.45, 5.0, 8, dark, DARK_METAL).moved(dx=6.0, dy=0.8, dz=z * 0.55)
            nozzle = cylinder(1.3, 0.4, 10, glow, GLOW).moved(dx=-9.9, dz=z)
            mesh.merge(pod).merge(gun).merge(nozzle)
        turret = icosphere(1, dark, DARK_METAL).moved(dy=3.0, sx=1.6, sy=1.0, sz=1.6)
        return mesh.merge(turret)
    if class_id == "patrol":
        hull = loft([(-7, 0, 1.6, 2.2, 0.5), (-2, 0.2, 2.2, 2.6, 0.5), (4, 0.1, 1.5, 1.8, 0.4), (8.5, 0, 0.3, 0.4, 0.3)],
                    16, body, PAINT, squareness=0.3)
        mesh = MeshData().merge(hull)
        w = wing((-6.0, -2.0), (-5.5, -4.5), 5.5, 0.7, 2.0, 0.0, body, PAINT, dihedral=0.15)
        fin = box(3.0, 2.4, 0.3, dark, DARK_METAL).moved(dx=-5.0, dy=2.0)
        light = box(0.8, 0.3, 0.8, glow, GLOW).moved(dx=-5.5, dy=0.2, dz=7.4)
        nozzle = cylinder(1.2, 0.4, 12, glow, GLOW).moved(dx=-7.4)
        for part in (w, light):
            mesh.merge(part).merge(part.mirrored_z())
        return mesh.merge(fin).merge(nozzle)
    # Raider skiff.
    hull = loft([(-6, 0, 1.4, 2.0, 0.4), (-1, 0.1, 1.8, 2.4, 0.5), (4, 0, 1.0, 1.4, 0.4), (6.5, 0, 0.4, 0.5, 0.2)],
                8, body, PAINT, squareness=0.8)
    mesh = MeshData().merge(hull)
    prong = loft([(0, 0, 0.6, 0.6, 0.0), (8.5, 0, 0.15, 0.2, 0.0)], 6, dark, DARK_METAL).moved(dz=2.6)
    w = wing((-5.5, -1.0), (-6.0, -5.0), 5.0, 0.6, 1.8, 0.0, body, PAINT, dihedral=-0.2)
    nozzle = cylinder(1.0, 0.4, 10, glow, GLOW).moved(dx=-6.3)
    for part in (prong, w):
        mesh.merge(part).merge(part.mirrored_z())
    return mesh.merge(nozzle)


STATION_TRIMS = {"trade_hub": (240, 170, 60), "refinery": (250, 110, 60), "research": (90, 210, 240),
                 "outpost": (150, 220, 110), "shipyard": (200, 150, 255), "mining_depot": (246, 168, 40)}


def _painted(mesh: MeshData, color, mat: Material) -> MeshData:
    """``mesh`` with every vertex recoloured (and given ``mat``)."""
    v = mesh.vertices
    for i in range(0, len(v), STRIDE):
        v[i + 6], v[i + 7], v[i + 8] = color
        v[i + 9], v[i + 10], v[i + 11] = mat
    return mesh


def _lattice(height: float, half: float, color, mat: Material, rungs: int = 5) -> MeshData:
    """A square lattice tower ``height`` tall, ``2 * half`` across, standing on the origin (up +Y)."""
    mesh = MeshData()
    for sx, sz in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
        mesh.merge(cylinder(half * 0.12, height, 6, color, mat).moved(pitch=math.pi / 2).moved(dx=sx * half,
                                                                                               dz=sz * half))
    for k in range(1, rungs + 1):
        y = height * k / (rungs + 1)
        mesh.merge(box(2 * half, half * 0.14, half * 0.14, color, mat).moved(dy=y, dz=half))
        mesh.merge(box(2 * half, half * 0.14, half * 0.14, color, mat).moved(dy=y, dz=-half))
        mesh.merge(box(half * 0.14, half * 0.14, 2 * half, color, mat).moved(dy=y, dx=half))
        mesh.merge(box(half * 0.14, half * 0.14, 2 * half, color, mat).moved(dy=y, dx=-half))
    return mesh


def mining_depot() -> MeshData:
    """A Vanecroft Mining Company depot (the miner update), unit radius: a company works an asteroid it has built
    onto. Habitat and control tower on top, a drilling derrick, ore silos, a conveyor gantry out to a loading
    hopper, a docking ring, solar wings and amber hazard lights (the company's livery: amber on charcoal)."""
    from starbound_remastered.content.company import AMBER, CHARCOAL, STEEL

    amber, charcoal, steel = linear(AMBER), linear(CHARCOAL), linear(STEEL)
    rock, dark, panel = linear((112, 100, 88)), linear((40, 46, 60)), linear((30, 50, 110))
    mesh = MeshData()
    mesh.merge(_painted(asteroid(0x7A3E, 3), rock, MATTE).moved(sx=0.62, sy=0.5, sz=0.58, dy=-0.12))
    # Habitat block and control tower, bolted onto the rock's top.
    mesh.merge(box(0.52, 0.16, 0.30, charcoal, PAINT).moved(dy=0.40, dx=-0.08))
    mesh.merge(box(0.54, 0.035, 0.31, amber, PAINT).moved(dy=0.49, dx=-0.08))  # the hazard stripe
    mesh.merge(cylinder(0.06, 0.24, 14, steel, METAL).moved(pitch=math.pi / 2).moved(dx=-0.28, dy=0.46))
    mesh.merge(cylinder(0.10, 0.06, 18, steel, GLASS).moved(pitch=math.pi / 2).moved(dx=-0.28, dy=0.70))
    # The drilling derrick, with its drill string down into the rock.
    mesh.merge(_lattice(0.62, 0.07, steel, METAL).moved(dx=0.22, dy=0.32))
    mesh.merge(cylinder(0.025, 0.9, 8, dark, DARK_METAL).moved(pitch=math.pi / 2).moved(dx=0.22, dy=0.0))
    mesh.merge(box(0.2, 0.05, 0.2, amber, PAINT).moved(dx=0.22, dy=0.95))
    # Ore silos along the far side.
    for k in range(3):
        mesh.merge(cylinder(0.075, 0.34, 16, steel, METAL).moved(pitch=math.pi / 2).moved(dx=-0.2 + k * 0.17,
                                                                                         dy=0.18, dz=-0.42))
        mesh.merge(icosphere(1, steel, METAL).moved(sx=0.075, sy=0.05, sz=0.075, dx=-0.2 + k * 0.17, dy=0.52,
                                                     dz=-0.42))
    # The conveyor gantry out to the loading hopper (where ore haulers and the player load).
    mesh.merge(box(0.9, 0.05, 0.08, charcoal, DARK_METAL).moved(dx=0.75, dy=0.24, dz=0.22))
    for k in range(4):
        mesh.merge(box(0.03, 0.12, 0.1, steel, METAL).moved(dx=0.4 + k * 0.22, dy=0.15, dz=0.22))
    mesh.merge(cylinder(0.12, 0.2, 12, amber, PAINT, r2=0.05).moved(pitch=-math.pi / 2).moved(dx=1.18, dy=0.36,
                                                                                            dz=0.22))
    # Docking ring on the near side.
    mesh.merge(torus(0.2, 0.03, 32, 8, steel, METAL).moved(roll=math.pi / 2).moved(dz=0.62, dy=0.05))
    mesh.merge(torus(0.2, 0.012, 32, 6, amber, GLOW).moved(roll=math.pi / 2).moved(dz=0.64, dy=0.05))
    # Solar wings off the habitat.
    for s in (1, -1):
        mesh.merge(cylinder(0.012, 0.36, 6, dark, DARK_METAL).moved(yaw=s * math.pi / 2).moved(dx=-0.5, dy=0.44))
        mesh.merge(box(0.3, 0.012, 0.22, panel, (0.6, 0.25, 0.0)).moved(dx=-0.5, dy=0.44, dz=s * 0.42))
    # Hazard lights round the works.
    for x, y, z in ((0.22, 1.0, 0.0), (-0.28, 0.78, 0.0), (1.18, 0.5, 0.22), (0.3, 0.5, 0.55), (-0.5, 0.5, -0.4),
                    (0.0, 0.1, 0.7), (0.6, 0.3, -0.35)):
        mesh.merge(box(0.035, 0.035, 0.035, amber, GLOW).moved(dx=x, dy=y, dz=z))
    mesh.panels = PANELS["station"]
    return mesh


def mining_rig() -> MeshData:
    """The player's Vanecroft mining rig (the miner update), about one unit tall, standing on the origin (up +Y):
    three anchor legs, the drill column, an ore hopper, a solar panel and an amber beacon."""
    from starbound_remastered.content.company import AMBER, CHARCOAL, STEEL

    amber, charcoal, steel = linear(AMBER), linear(CHARCOAL), linear(STEEL)
    dark, panel = linear((40, 46, 60)), linear((30, 50, 110))
    mesh = MeshData()
    for k in range(3):
        a = k * 2 * math.pi / 3
        mesh.merge(cylinder(0.035, 0.62, 6, dark, DARK_METAL).moved(pitch=math.radians(62)).moved(yaw=a)
                   .moved(dx=-0.29 * math.cos(-a), dz=-0.29 * math.sin(-a), dy=-0.05))
    mesh.merge(cylinder(0.07, 0.95, 10, steel, METAL).moved(pitch=math.pi / 2).moved(dy=-0.25))
    mesh.merge(box(0.34, 0.26, 0.3, charcoal, PAINT).moved(dy=0.42))
    mesh.merge(box(0.36, 0.05, 0.32, amber, PAINT).moved(dy=0.57))
    mesh.merge(cylinder(0.015, 0.3, 6, dark, DARK_METAL).moved(pitch=math.pi / 2).moved(dx=0.12, dy=0.58))
    mesh.merge(box(0.42, 0.015, 0.26, panel, (0.6, 0.25, 0.0)).moved(dx=0.12, dy=0.9, roll=0.3))
    mesh.merge(box(0.06, 0.06, 0.06, amber, GLOW).moved(dx=-0.12, dy=0.64))
    mesh.panels = PANELS["station"]
    return mesh


def station(kind: str) -> MeshData:
    """A spinning ring station, unit radius: hub, spokes, habitat ring, solar arrays and lights."""
    if kind == "mining_depot":
        return mining_depot()
    metal, white, dark = linear((180, 188, 200)), linear((224, 228, 234)), linear((40, 46, 60))
    trim = linear(STATION_TRIMS.get(kind, (120, 200, 220)))
    panel = linear((30, 50, 110))
    mesh = MeshData()
    mesh.merge(cylinder(0.16, 0.7, 20, white, PAINT).moved(dx=-0.35, roll=0.0).moved(pitch=math.pi / 2))
    mesh.merge(icosphere(2, metal, METAL).moved(sx=0.22, sy=0.22, sz=0.22))
    mesh.merge(torus(0.82, 0.075, 64, 12, white, PAINT))
    mesh.merge(torus(0.82, 0.03, 64, 6, trim, (0.0, 0.4, 0.9)).moved(dy=0.07))
    for i in range(4):
        a = i * math.pi / 2
        mesh.merge(cylinder(0.035, 0.62, 8, dark, DARK_METAL).moved(dx=0.18, yaw=a))
    if kind in ("refinery", "outpost"):
        for i in range(6):
            a = i * math.pi / 3 + 0.3
            mesh.merge(cylinder(0.08, 0.25, 12, metal, METAL).moved(dx=0.4, dy=-0.1, yaw=a, pitch=math.pi / 2))
    if kind in ("research", "trade_hub", "shipyard"):
        for s in (1, -1):
            mesh.merge(box(0.02, 0.9, 0.32, panel, (0.6, 0.25, 0.0)).moved(dy=s * 0.85))
            mesh.merge(cylinder(0.015, 0.5, 6, dark, DARK_METAL).moved(pitch=s * math.pi / 2, dy=s * 0.1))
    if kind == "shipyard":
        mesh.merge(box(1.3, 0.06, 0.06, metal, METAL).moved(dx=0.65, dz=0.25))
        mesh.merge(box(1.3, 0.06, 0.06, metal, METAL).moved(dx=0.65, dz=-0.25))
    for i in range(12):
        a = i * math.pi / 6
        mesh.merge(box(0.04, 0.04, 0.04, trim, GLOW).moved(dx=0.9 * math.cos(a), dz=0.9 * math.sin(a)))
    mesh.panels = 2.0  # station plating (2: the larger panels, ribs and pipe runs)
    return mesh


#: Hull plating codes (``MeshData.panels``, MESH_FS ``u_panels``): which texture pack layer, at what size.
PANELS = {"ship": 1.0, "hostile": 1.25, "station": 2.0, "derelict": 3.0, "alien": 4.0, "bastion": 5.0, "quiet": 6.0}


def derelict(seed: int) -> MeshData:
    """A broken hull: scorched plates around a torn spine."""
    rng = random.Random(seed)
    burnt, dark = linear((70, 64, 60)), linear((32, 30, 30))
    mesh = MeshData()
    mesh.merge(loft([(-10, 0, 2.4, 3.0, 0.4), (-2, 0.3, 3.0, 3.6, 0.4), (4, 0.2, 2.0, 2.4, 0.3)], 10, burnt,
                    (0.6, 0.7, 0.0), squareness=0.6, cap_front=False))
    for _ in range(7):
        mesh.merge(box(rng.uniform(2, 5), rng.uniform(0.2, 0.5), rng.uniform(1.5, 3.5), dark, DARK_METAL).moved(
            dx=rng.uniform(-9, 6), dy=rng.uniform(-3, 3), dz=rng.uniform(-4, 4), yaw=rng.uniform(-1, 1),
            roll=rng.uniform(-1, 1)))
    mesh.panels = PANELS["derelict"]  # burned, torn plating
    return mesh


def beacon() -> MeshData:
    dark, glow = linear((60, 66, 80)), linear((160, 255, 120))
    mesh = MeshData()
    mesh.merge(cylinder(0.6, 6.0, 10, dark, DARK_METAL, r2=0.3).moved(pitch=math.pi / 2, dy=-3.0))
    mesh.merge(icosphere(1, glow, GLOW).moved(dy=3.4, sx=0.9, sy=0.9, sz=0.9))
    for a in (0.0, 2.1, 4.2):
        mesh.merge(cylinder(0.2, 3.0, 6, dark, DARK_METAL).moved(dy=-2.5, yaw=a, pitch=-0.6))
    return mesh


def cargo_pod() -> MeshData:
    shell, band = linear((220, 170, 70)), linear((50, 50, 56))
    return MeshData().merge(box(3.0, 2.0, 2.0, shell, PAINT)).merge(box(3.2, 0.5, 2.2, band, DARK_METAL))


def asteroid(seed: int, detail: int = 3) -> MeshData:
    """A lumpy unit rock: an icosphere displaced by layered noise, with smooth normals."""
    rng = random.Random(seed)
    mesh = icosphere(detail)
    bumps = [(_norm((rng.uniform(-1, 1), rng.uniform(-1, 1), rng.uniform(-1, 1))), rng.uniform(0.25, 0.6),
              rng.uniform(0.08, 0.28)) for _ in range(14)]
    stretch = (rng.uniform(0.85, 1.3), rng.uniform(0.7, 1.0), rng.uniform(0.85, 1.2))
    v = mesh.vertices
    for i in range(0, len(v), STRIDE):
        p = (v[i], v[i + 1], v[i + 2])
        r = 1.0
        for d, width, depth in bumps:
            dd = p[0] * d[0] + p[1] * d[1] + p[2] * d[2]
            if dd > 1.0 - width:
                t = (dd - (1.0 - width)) / width
                r -= depth * (t * t * (3 - 2 * t)) * (1.0 if depth < 0.2 else -0.4)
        r += 0.06 * math.sin(p[0] * 7.1 + seed) * math.sin(p[1] * 6.3) * math.sin(p[2] * 5.7 + seed * 0.3)
        v[i] = p[0] * r * stretch[0]
        v[i + 1] = p[1] * r * stretch[1]
        v[i + 2] = p[2] * r * stretch[2]
    return smooth_normals(mesh)


def explorer() -> MeshData:
    """The surface explorer in a suit: about 4 units tall (the collision box is 6 wide)."""
    suit, visor, pack, glow = linear((232, 236, 240)), linear((30, 60, 90)), linear((70, 80, 96)), linear((255, 170, 60))
    mesh = MeshData()
    mesh.merge(loft([(0.0, 0, 0.55, 0.7, 0), (1.2, 0, 0.75, 0.85, 0), (2.4, 0, 0.7, 0.8, 0), (2.8, 0, 0.3, 0.4, 0)],
                    14, suit, PAINT).moved(pitch=math.pi / 2, dy=1.0))
    mesh.merge(icosphere(2, suit, PAINT).moved(dy=4.05, sx=0.62, sy=0.62, sz=0.62))
    mesh.merge(icosphere(2, visor, GLASS).moved(dy=4.1, dx=0.28, sx=0.42, sy=0.36, sz=0.48))
    mesh.merge(box(0.7, 1.4, 1.2, pack, DARK_METAL).moved(dx=-0.75, dy=2.7))
    mesh.merge(box(0.12, 0.3, 0.6, glow, GLOW).moved(dx=-1.12, dy=2.9))
    for s in (1, -1):
        mesh.merge(cylinder(0.26, 1.3, 10, suit, PAINT, r2=0.22).moved(pitch=-math.pi / 2, dy=1.3, dz=0.35 * s))
        mesh.merge(cylinder(0.2, 1.2, 10, suit, PAINT, r2=0.17).moved(pitch=-math.pi / 2 - 0.15, dy=3.35, dz=0.95 * s))
    return mesh


_CANOPY = [(-0.4, 1.55, 0.25, 0.95, 0.0), (0.8, 1.8, 0.95, 1.25, 0.0), (2.4, 1.75, 0.95, 1.15, 0.0),
           (3.8, 1.45, 0.65, 0.85, 0.0), (5.1, 0.95, 0.18, 0.35, 0.0)]
#: The canopy is a clamshell hinged along its port (-Z) edge: it swings up and over to port about the
#: ship's long axis (+X), so it lies open as a long, low lid beside the cockpit, clear of the starboard
#: step the explorer jumps from. (Hinged at the back it stood up as a tall dark cone.)
CANOPY_HINGE = (2.35, 1.72, -1.22)
CANOPY_OPEN = 1.95  # radians when fully open (a little past upright, leaning out over the port wing)
#: Inside the cockpit (where the explorer stands up), and the step on the starboard hull they jump from.
COCKPIT_FLOOR = (1.3, -1.2, 0.0)
COCKPIT_STAND = (1.3, 0.25, 0.0)
HULL_STEP = (1.2, 2.2, 1.55)
COCKPIT_LIGHT = (1.6, 2.0, 0.0)  # warm interior glow spilling out of the open cockpit


def ship_canopy() -> MeshData:
    """The framed glass canopy, in ship model space (draw it about :data:`CANOPY_HINGE` to open it)."""
    glass, dark = linear((18, 36, 64)), linear((40, 46, 58))
    mesh = MeshData()
    mesh.merge(loft(_CANOPY, 18, glass, GLASS))
    for x in (1.0, 2.7):
        mesh.merge(band(_CANOPY, x, 0.16, 0.04, 18, dark, DARK_METAL))
    mesh.merge(box(4.4, 0.1, 0.14, dark, DARK_METAL).moved(dx=2.2, dy=2.72, pitch=-0.12))
    return mesh


def cockpit_interior() -> MeshData:
    """What shows under the open canopy: a dark cockpit well with a seat, a lit console and a sill."""
    well, dark = linear((22, 24, 30)), linear((40, 46, 58))
    seat, glow, amber = linear((70, 74, 86)), linear((120, 220, 255)), linear((255, 170, 70))
    mesh = MeshData()
    tub = [(-0.3, 1.6, 0.2, 0.88, 0.0), (0.8, 1.83, 0.9, 1.18, 0.0), (2.4, 1.78, 0.9, 1.08, 0.0),
           (3.75, 1.47, 0.6, 0.78, 0.0), (5.0, 0.97, 0.15, 0.3, 0.0)]
    mesh.merge(loft(tub, 18, well, MATTE))
    mesh.merge(band(_CANOPY, -0.32, 0.14, 0.06, 18, dark, DARK_METAL))  # the sill the canopy closes on
    mesh.merge(box(0.35, 1.3, 1.0, seat, DARK_METAL).moved(dx=0.15, dy=2.2))  # seat back
    mesh.merge(box(0.9, 0.25, 0.9, seat, DARK_METAL).moved(dx=0.65, dy=1.95))  # seat pan
    mesh.merge(box(0.7, 0.35, 1.5, dark, DARK_METAL).moved(dx=3.1, dy=2.25, pitch=0.5))  # console
    mesh.merge(box(0.45, 0.06, 1.2, glow, GLOW).moved(dx=3.05, dy=2.45, pitch=0.5))  # screens
    for z in (0.62, -0.62):
        mesh.merge(box(2.4, 0.05, 0.05, amber, GLOW).moved(dx=1.4, dy=2.62, dz=z))  # sill lights
    return mesh


def landed_ship(canopy: bool = True, paint: str = "survey") -> MeshData:
    """The player's ship resting on landing legs (struts with a hydraulic sleeve and a broad foot).
    Without ``canopy``: the open cockpit (the canopy is drawn on its own, see :func:`ship_canopy`)."""
    mesh = player_ship(canopy, paint)
    if not canopy:
        mesh.merge(cockpit_interior())
    dark, gun = linear((60, 66, 80)), linear((110, 118, 132))
    for x, z in ((3.0, 0.0), (-5.2, 3.6), (-5.2, -3.6)):
        mesh.merge(cylinder(0.42, 1.2, 8, dark, DARK_METAL).moved(dx=x, dy=-0.5, dz=z, pitch=-math.pi / 2))
        mesh.merge(cylinder(0.26, 1.8, 8, gun, METAL).moved(dx=x, dy=-1.5, dz=z, pitch=-math.pi / 2))
        mesh.merge(cylinder(0.85, 0.25, 12, dark, DARK_METAL, r2=0.7).moved(dx=x, dy=-3.25, dz=z, pitch=math.pi / 2))
    return mesh


def structure(kind: str, w: float, h: float, seed: int) -> MeshData:
    """Surface structures (ruins, monoliths, crash sites...): a family of shapes sized to the footprint."""
    rng = random.Random(seed)
    stone, dark, glow = linear((150, 140, 130)), linear((60, 60, 70)), linear((120, 230, 255))
    mesh = MeshData()
    k = kind.lower()
    if "monolith" in k or "obelisk" in k or "spire" in k:
        mesh.merge(box(w * 0.35, h * 1.8, w * 0.2, dark, (0.3, 0.2, 0.0)).moved(dy=h * 0.9))
        mesh.merge(box(w * 0.37, 0.4, w * 0.22, glow, GLOW).moved(dy=h * 1.2))
    elif "wreck" in k or "crash" in k:
        mesh.merge(derelict(seed).moved(sx=w / 22, sy=w / 22, sz=w / 22, dy=1.0, roll=0.4))
    elif "cave" in k or "crater" in k:
        mesh.merge(asteroid(seed, 2).moved(sx=w * 0.5, sy=h * 0.3, sz=w * 0.5))
    else:  # ruins, outposts, labs, anything else: broken walls and columns
        for _ in range(5 + int(w / 6)):
            mesh.merge(box(rng.uniform(1.0, w * 0.35), rng.uniform(2.0, 7.0), rng.uniform(1.0, 2.0), stone,
                           MATTE).moved(dx=rng.uniform(-w / 2, w / 2), dz=rng.uniform(-h / 2, h / 2), dy=2.0,
                                        yaw=rng.choice((0.0, math.pi / 2)) + rng.uniform(-0.1, 0.1)))
        mesh.merge(box(1.0, 0.4, 1.0, glow, GLOW).moved(dy=0.6))
    return mesh


def crystal(seed: int, tint: tuple[int, int, int]) -> MeshData:
    rng = random.Random(seed)
    col = linear(tint)
    mesh = MeshData()
    for _ in range(4):
        mesh.merge(loft([(0, 0, 0.5, 0.5, 0), (2.2, 0, 0.45, 0.45, 0), (3.0, 0, 0.02, 0.02, 0)], 6, col,
                        (0.0, 0.1, 0.35)).moved(pitch=math.pi / 2 + rng.uniform(-0.5, 0.5), yaw=rng.uniform(0, 6.3),
                                                sx=rng.uniform(0.8, 1.6)))
    return mesh
