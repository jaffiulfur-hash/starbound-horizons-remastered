"""A galaxy world's shape and colour at any direction: the planet maps' bake shader (``gfx.planetmaps``)
ported to numpy, so the ground under the boots is the planet drawn from orbit.

The functions follow the GLSL line for line: the same PCG hash on the integer lattice (``pcg3``, in
wrapping 32-bit arithmetic), value noise with smoothstep weights, fbm with a lacunarity of 2.03, ridged
noise, cellular craters and volcanic cones, and per kind the dunes and mesas, lava rivers and lakes, ice
crevasses, seas and polar caps. Directions are *map* directions: unit vectors with +Y on the pole (the
octahedral maps' frame; a body-fixed vector ``b`` with z on the pole is the map direction
``(b.x, b.z, -b.y)``).

``octaves`` plays the role of the shader's ``u_octaves`` (the bake chooses it from the map's size): the
noise sums that follow it get finer with more. The GPU stops at 12; here a sum may go on (``extra``), for
the ground's finer levels of detail. ``tests/test_planet_shape.py`` bakes a map on the GPU and compares.

Outputs (``Shape``): ``h``, the shader's height (about 0 to 1.4: the sea is flattened to its level, as the
maps are); ``ground``, the same before the sea flattens it (the seabed); ``t``, the continent value; the
linear albedo (RGB), roughness, the lava glow, and the sea's depth below its surface (0 on land).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_U32 = np.uint32


# Hashing and noise -----------------------------------------------------------------------------------------
def pcg3(ix: np.ndarray, iy: np.ndarray, iz: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The shader's ``pcg3`` on integer lattice points (any signed ints: reinterpreted as uint32)."""
    with np.errstate(over="ignore"):
        x = (np.asarray(ix).astype(np.int64) & 0xFFFFFFFF).astype(_U32)
        y = (np.asarray(iy).astype(np.int64) & 0xFFFFFFFF).astype(_U32)
        z = (np.asarray(iz).astype(np.int64) & 0xFFFFFFFF).astype(_U32)
        a, c = _U32(1664525), _U32(1013904223)
        x = x * a + c
        y = y * a + c
        z = z * a + c
        x = x + y * z
        y = y + z * x
        z = z + x * y
        s = _U32(16)
        x ^= x >> s
        y ^= y >> s
        z ^= z >> s
        x = x + y * z
        y = y + z * x
        z = z + x * y
    return x, y, z


_F24 = 1.0 / 16777216.0


def h1(ix: np.ndarray, iy: np.ndarray, iz: np.ndarray) -> np.ndarray:
    return (pcg3(ix, iy, iz)[0] >> _U32(8)).astype(np.float64) * _F24


def h3(ix: np.ndarray, iy: np.ndarray, iz: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x, y, z = pcg3(ix, iy, iz)
    e = _U32(8)
    return ((x >> e).astype(np.float64) * _F24, (y >> e).astype(np.float64) * _F24, (z >> e).astype(np.float64) * _F24)


def vn3(p: np.ndarray) -> np.ndarray:
    """3D value noise in [0, 1] at points ``p`` (N, 3): trilinear over the lattice with smoothstep weights."""
    fl = np.floor(p)
    i = fl.astype(np.int64)
    f = p - fl
    u = f * f * (3.0 - 2.0 * f)
    ix, iy, iz = i[:, 0], i[:, 1], i[:, 2]
    ux, uy, uz = u[:, 0], u[:, 1], u[:, 2]
    c000 = h1(ix, iy, iz)
    c100 = h1(ix + 1, iy, iz)
    c010 = h1(ix, iy + 1, iz)
    c110 = h1(ix + 1, iy + 1, iz)
    c001 = h1(ix, iy, iz + 1)
    c101 = h1(ix + 1, iy, iz + 1)
    c011 = h1(ix, iy + 1, iz + 1)
    c111 = h1(ix + 1, iy + 1, iz + 1)
    x00 = c000 + (c100 - c000) * ux
    x10 = c010 + (c110 - c010) * ux
    x01 = c001 + (c101 - c001) * ux
    x11 = c011 + (c111 - c011) * ux
    y0 = x00 + (x10 - x00) * uy
    y1 = x01 + (x11 - x01) * uy
    return y0 + (y1 - y0) * uz


_FBM_SHIFT = np.array([1.7, 9.2, 3.1])
_RIDGE_SHIFT = np.array([4.1, 2.3, 7.7])


def fbm3(p: np.ndarray, octaves: int, first: int = 0) -> np.ndarray:
    """The shader's ``fbm3``: octaves ``first`` .. ``octaves - 1`` (the earlier ones' sum left out)."""
    a, s = 0.5, np.zeros(len(p))
    q = p
    for i in range(octaves):
        if i >= first:
            s = s + a * vn3(q)
        q = q * 2.03 + _FBM_SHIFT
        a *= 0.5
    return s


def ridged3(p: np.ndarray, octaves: int) -> np.ndarray:
    a, s = 0.5, np.zeros(len(p))
    w = np.ones(len(p))
    q = p
    for _ in range(octaves):
        r = 1.0 - np.abs(vn3(q) * 2.0 - 1.0)
        r = r * r * w
        w = np.clip(r * 1.6, 0.0, 1.0)
        s = s + a * r
        q = q * 2.07 + _RIDGE_SHIFT
        a *= 0.5
    return s


def smoothstep(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _cells(p: np.ndarray):  # type: ignore[no-untyped-def]
    fl = np.floor(p)
    return fl.astype(np.int64), p - fl


def craters(p: np.ndarray, density: float) -> tuple[np.ndarray, np.ndarray]:
    """Bowls with raised rims and bright skirts, every cell's summed: (height, brightness)."""
    i, f = _cells(p)
    hh = np.zeros(len(p))
    bb = np.zeros(len(p))
    for z in (-1, 0, 1):
        for y in (-1, 0, 1):
            for x in (-1, 0, 1):
                cx, cy, cz = i[:, 0] + x, i[:, 1] + y, i[:, 2] + z
                ident = h1(cx + 91, cy + 17, cz + 53)
                on = ident <= density
                if not on.any():
                    continue
                r = 0.16 + 0.2 * np.mod(ident * 7.13, 1.0)
                ox, oy, oz = h3(cx, cy, cz)
                dx, dy, dz = x + ox - f[:, 0], y + oy - f[:, 1], z + oz - f[:, 2]
                q = np.sqrt(dx * dx + dy * dy + dz * dz) / r
                on &= q <= 2.5
                if not on.any():
                    continue
                inside = (q <= 1.0).astype(np.float64)
                outside = (q >= 1.0).astype(np.float64)
                bowl = -(1.0 - q * q) * inside
                rim = np.exp(-((q - 1.0) / 0.22) ** 2) * 0.55
                skirt = np.exp(-np.maximum(q - 1.0, 0.0) * 3.0) * outside * smoothstep(2.5, 1.6, q)
                hh += np.where(on, bowl + rim, 0.0)
                bb += np.where(on, 0.12 * skirt + 0.08 * rim - 0.06 * inside, 0.0)
    return hh, bb


def cones(p: np.ndarray, density: float) -> tuple[np.ndarray, np.ndarray]:
    """Volcanic cones with a caldera on top: (height, caldera mask)."""
    i, f = _cells(p)
    hh = np.zeros(len(p))
    cal = np.zeros(len(p))
    for z in (-1, 0, 1):
        for y in (-1, 0, 1):
            for x in (-1, 0, 1):
                cx, cy, cz = i[:, 0] + x, i[:, 1] + y, i[:, 2] + z
                on = h1(cx + 13, cy + 71, cz + 29) <= density
                if not on.any():
                    continue
                ox, oy, oz = h3(cx, cy, cz)
                dx, dy, dz = x + ox - f[:, 0], y + oy - f[:, 1], z + oz - f[:, 2]
                q = np.sqrt(dx * dx + dy * dy + dz * dz)
                on &= q <= 0.45
                if not on.any():
                    continue
                cone = (1.0 - q / 0.45) ** 2
                caldera = smoothstep(0.08, 0.04, q)
                hh += np.where(on, cone * 0.25 - caldera * 0.12, 0.0)
                cal += np.where(on, caldera, 0.0)
    return hh, cal


# The world --------------------------------------------------------------------------------------------------
@dataclass
class Shape:
    h: np.ndarray  # the maps' height (sea flattened)
    ground: np.ndarray  # the height of the ground (the seabed under the sea)
    t: np.ndarray  # continent value 0..1
    albedo: np.ndarray  # (N, 3) linear
    rough: np.ndarray
    glow: np.ndarray  # lava 0..1
    sea: np.ndarray  # depth of the sea below its surface, in height units (0 on land)
    ice: np.ndarray  # 0..1: ice (polar caps, ice sheets)


def _mix(a, b, k):  # type: ignore[no-untyped-def]
    return a + (b - a) * k


def evaluate(d: np.ndarray, params: dict, airless: bool, octaves: int, extra: int = 0) -> Shape:
    """The bake shader's ``main`` at map directions ``d`` (N, 3, unit). ``extra`` continues the sums that
    follow ``octaves`` past the GPU's twelve (finer ground; 0 reproduces the bake)."""
    d = np.asarray(d, dtype=np.float64).reshape(-1, 3)
    n = len(d)
    kind = int(params["kind"])
    seed = float(params["seed"])
    c0, c1, c2, c3 = (np.asarray(c, dtype=np.float64) for c in params["colors"])
    water = float(params["water"])
    sp = d * 2.2 + seed
    oc = min(octaves, 12) + extra  # the shader's loops stop at 12
    warp = np.stack([fbm3(sp * 0.9 + 7.1, 4), fbm3(sp * 0.9 + 3.3, 4), fbm3(sp * 0.9 + 1.9, 4)], axis=1) - 0.5
    cont = fbm3(sp + warp * 0.9, 5)
    detail = fbm3(sp * 6.0, max(min(octaves - 2, 12), 3) + extra)
    t = np.clip(cont * 1.25 - 0.1 + (detail - 0.5) * 0.12, 0.0, 1.0)
    mount = ridged3(sp * 2.4 + warp, oc) * smoothstep(0.42, 0.7, t)
    h = t + mount * 0.35 + (detail - 0.5) * 0.08
    st = smoothstep(0.35, 0.65, t)[:, None]
    albedo = _mix(c0, c1, st)
    albedo = _mix(albedo, c2, smoothstep(0.62, 0.85, t)[:, None] * 0.8)
    albedo = _mix(albedo, _mix(c2, np.array([0.32, 0.31, 0.3]), 0.45), smoothstep(0.15, 0.5, mount)[:, None] * 0.6)
    albedo = albedo * (0.85 + 0.3 * detail)[:, None]
    rough = np.full(n, 0.85)
    glow = np.zeros(n)
    ice = np.zeros(n)
    if kind in (0, 4):
        k = 1.0 if airless else 0.3
        a1, b1 = craters(sp * 2.5, 0.35)
        a2, b2 = craters(sp * 9.0 + 11.0, 0.5)
        a3, b3 = craters(sp * 31.0 + 5.0, 0.6)
        h = h + k * (a1 * 0.12 + a2 * 0.05 + a3 * 0.018)
        albedo = albedo * (1.0 + k * (b1 + b2 + b3 * 0.5))[:, None]
    if kind == 1:
        a = seed * 2.1
        axis = np.array([np.cos(a), 0.25, np.sin(a)])
        axis /= np.linalg.norm(axis)
        phase = (sp @ axis) * 30.0 + (fbm3(sp * 3.0, 4) - 0.5) * 5.0
        dune = 1.0 - np.abs(np.sin(phase))
        dune = dune * smoothstep(0.35, 0.55, fbm3(sp * 2.0 + 13.0, 4))
        lowland = smoothstep(0.55, 0.35, t)
        h = h + dune * dune * 0.03 * lowland
        albedo = albedo * (1.0 + (dune - 0.5) * 0.08 * lowland)[:, None]
        terr = smoothstep(0.55, 0.72, t)
        hs = h * 6.0
        plateau = (np.floor(hs) + smoothstep(0.55, 1.0, hs - np.floor(hs))) / 6.0
        h = _mix(h, plateau, terr * 0.7)
        band = _mix(c1, c2, (0.5 + 0.5 * np.sin(h * 70.0))[:, None])
        albedo = _mix(albedo, band, (terr * 0.25)[:, None])
    if kind == 3:
        albedo = _mix(albedo * 0.45, np.array([0.03, 0.028, 0.026]), 0.5)
        river = smoothstep(0.018, 0.0, np.abs(fbm3(sp * 2.5, oc - 1) - 0.5)) * smoothstep(0.6, 0.4, t)
        vein = smoothstep(0.008, 0.0, np.abs(fbm3(sp * 9.0 + 3.0, oc - 2) - 0.5)) * 0.45
        lake = smoothstep(0.24, 0.19, t)
        cn, cal = cones(sp * 1.6 + 21.0, 0.45)
        caldera = np.minimum(cal, 1.0)
        h = h + cn
        glow = np.maximum(np.maximum(river, vein), np.maximum(lake, caldera))
        h = h - glow * 0.05
        albedo = _mix(albedo, np.array([0.25, 0.06, 0.02]), glow[:, None])
        rough = _mix(0.9, 0.6, glow)
    if kind == 4:
        crev = (smoothstep(0.012, 0.0, np.abs(fbm3(sp * 5.0 + 9.0, oc - 1) - 0.5))
                * smoothstep(0.45, 0.6, fbm3(sp * 1.5 + 2.0, 3)))
        albedo = _mix(albedo, np.array([0.62, 0.72, 0.8]), 0.35)
        albedo = _mix(albedo, np.array([0.25, 0.4, 0.52]), (crev * 0.5)[:, None])
        h = h - crev * 0.04
        rough = np.full(n, 0.45)
        ice = np.full(n, 1.0)
    ground = h.copy()
    sea = np.zeros(n)
    if water > 0.0:
        under = t < water
        depth = (water - t) / max(water, 1e-3)
        wet = _mix(c3 * 1.25, c3 * 0.4, smoothstep(0.0, 0.5, depth)[:, None])
        wet = _mix(wet, np.array([0.55, 0.75, 0.7]) * c3 * 2.0, (smoothstep(0.08, 0.0, depth) * 0.6)[:, None])
        beach = smoothstep(0.03, 0.0, t - water)
        dry = _mix(albedo, np.array([0.62, 0.55, 0.4]), (beach * 0.6)[:, None])
        albedo = np.where(under[:, None], wet, dry)
        sea = np.where(under, water - ground, 0.0)
        sea = np.maximum(sea, 0.0)
        h = np.where(under, water, h)
        rough = np.where(under, 0.12, rough)
    polar = smoothstep(0.78, 0.9, np.abs(d[:, 1]) + (detail - 0.5) * 0.15)
    if kind != 3:
        albedo = _mix(albedo, np.array([0.85, 0.9, 0.95]), (polar * (0.3 if kind == 4 else 0.8))[:, None])
        rough = _mix(rough, 0.5, polar)
        ice = np.maximum(ice, np.where(sea > 0, 0.0, polar))
    return Shape(h, ground, t, np.maximum(albedo, 0.0), rough, glow, sea, ice)


#: The cell sizes (in units of the world's radius) of each noise sum's first octave, and its lacunarity,
#: for choosing how many octaves a level of detail needs.
FINEST_SUM = (1.0 / (2.2 * 2.4), 2.07)  # the ridged mountains: the finest sum that follows ``octaves``


def octaves_for_spacing(spacing: float, radius: float) -> tuple[int, int]:
    """(octaves, extra) for samples ``spacing`` metres apart on a world of ``radius``: octaves until the
    finest sum's cells are about two samples across."""
    cell0, lac = FINEST_SUM
    cell = cell0 * radius
    count = 0
    while cell > 2.0 * spacing and count < 40:
        cell /= lac
        count += 1
    count = max(5, count)
    return min(count, 12), max(0, count - 12)


__all__ = ["Shape", "evaluate", "fbm3", "ridged3", "vn3", "h1", "h3", "pcg3", "craters", "cones", "smoothstep",
           "octaves_for_spacing"]
