"""The Moon's surface: one deterministic height and albedo function for rendering, collision and walking.

Everything is a function of a body-fixed unit direction (numpy, float64), so the view from orbit, the
ground under the landing legs and the soil under the boots are the same surface, with no seams at the cube
faces or the poles and nothing stored.

**Layers**, largest first:

* *Named features* (``geography.MOON_FEATURES``): the maria are lava plains about 1.8 km below the
  highlands, with noisy shores; South Pole-Aitken is a 4 km deep basin; Tycho, Copernicus, Kepler,
  Aristarchus, Langrenus, Plato, Grimaldi and Clavius are complex craters of their real size (depth and rim
  from Pike 1980), the young ones bright.
* *Relief*: value-noise fractal relief from 600 km down to the detail asked for, amplitude ``a(λ) =
  0.02 λ^0.85`` metres (a few kilometres at the largest scale, centimetres at a metre); the maria are
  smoother.
* *Craters*: one level per halving of radius, from 50 km down to 0.4 m. A level scatters at most one
  crater per cubic cell of ``CELL`` radii that straddles the surface, so the craters' cumulative density
  falls as ``D^-2``, the saturation equilibrium of the lunar highlands (Gault 1970); the maria have fewer
  large ones (they are younger). Bowl-shaped simple craters below 15 km (depth 0.2 D, rim 0.036 D), flat
  floors and central peaks above (Pike 1980), ejecta falling off as ``r^-3`` out to 2.7 radii. Each
  crater has an age: old ones are shallow and soft, the rare young ones have bright floors and ejecta
  and boulders on their rims.

**Detail.** A query names the smallest feature it needs (``min_size``, m): levels and octaves smaller than
that are left out. Grids (``grid_heights``) evaluate the levels much larger than their spacing on a
coarse grid and interpolate (the same surface to centimetres, at a fraction of the cost).

**Rocks** (``rocks_near``) are scattered by the same hashing: a few everywhere, many on the rims of young
craters; the renderer draws them and the walker collides with them.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

from starbound_remastered.sim.sol import geography
from starbound_remastered.sim.sol.bodies import BY_ID

VERSION = 1  # bump when the surface changes (cached maps are keyed by it)
MOON_RADIUS = BY_ID["moon"].radius
SEED = 0x4D4F4F4E

# Relief
RELIEF_MAX = 6.0e5  # m, the longest wavelength
RELIEF_K = 0.02
RELIEF_H = 0.85
MARE_SMOOTH = 0.3  # the maria's relief between 100 m and 50 km, relative to the highlands'
# Maria and basins
MARE_DEPTH = 1800.0
BASIN_DEPTH = 4000.0
# Craters
CRATER_MAX = 5.0e4  # m, radius of the largest procedural level
CRATER_MIN = 0.4
CELL = 5.4  # cell size in level radii: a crater's reach (2.7 of its largest radius) stays inside half a cell
EJECTA_REACH = 2.7
DENSITY = 0.55  # chance that a cell has a crater (highlands)
FRESH_AGE = 0.12  # younger than this: bright and rocky
SMALL_CRATER = 150.0  # m: below this radius craters are mostly worn down
SMALL_DENSITY = 0.4

_U64 = np.uint64
_MASK24 = _U64(0xFFFFFF)
_F24 = 1.0 / float(1 << 24)


# Hashing and noise ------------------------------------------------------------------------------------------
def _hash(ix: np.ndarray, iy: np.ndarray, iz: np.ndarray, seed: int) -> np.ndarray:
    """A 64-bit hash of integer lattice points (splitmix-style finaliser), the same on every machine."""
    with np.errstate(over="ignore"):
        h = (ix.astype(np.int64).view(np.uint64) * _U64(0x9E3779B185EBCA87)
             ^ iy.astype(np.int64).view(np.uint64) * _U64(0xC2B2AE3D27D4EB4F)
             ^ iz.astype(np.int64).view(np.uint64) * _U64(0x165667B19E3779F9)
             ^ _U64((seed * 0x27D4EB2F165667C5) & 0xFFFFFFFFFFFFFFFF))
        h ^= h >> _U64(31)
        h *= _U64(0xBF58476D1CE4E5B9)
        h ^= h >> _U64(27)
        h *= _U64(0x94D049BB133111EB)
        h ^= h >> _U64(31)
    return h


def _unit(h: np.ndarray, k: int) -> np.ndarray:
    """The ``k``-th uniform number in [0, 1) from a hash (k = 0, 1: from its bits; more: rehashed)."""
    if k < 2:
        return ((h >> _U64(24 * k)) & _MASK24).astype(np.float64) * _F24
    with np.errstate(over="ignore"):
        g = (h + _U64(k) * _U64(0x9E3779B97F4A7C15)) * _U64(0xBF58476D1CE4E5B9)
        g ^= g >> _U64(29)
    return ((g >> _U64(8)) & _MASK24).astype(np.float64) * _F24


def _unique_cells(i0: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The distinct rows of an (N, 3) integer array and each row's index among them (rows packed into one
    integer relative to their minimum, so this is a 1-D unique)."""
    lo = i0.min(axis=0)
    rel = i0 - lo
    ext = rel.max(axis=0) + 1
    key = (rel[:, 0] * ext[1] + rel[:, 1]) * ext[2] + rel[:, 2]
    uniq, first, inverse = np.unique(key, return_index=True, return_inverse=True)
    return i0[first], inverse


def value_noise(p: np.ndarray, wavelength: float, seed: int) -> np.ndarray:
    """Smooth value noise in [-1, 1] at points ``p`` (N, 3, metres) with lattice spacing ``wavelength``."""
    g = p / wavelength
    i0f = np.floor(g)
    f = g - i0f
    w = f * f * f * (f * (f * 6.0 - 15.0) + 10.0)
    cells, inv = _unique_cells(i0f.astype(np.int64))
    ix, iy, iz = cells[:, 0], cells[:, 1], cells[:, 2]
    out = np.zeros(len(p))
    wx, wy, wz = w[:, 0], w[:, 1], w[:, 2]
    for dx in (0, 1):
        ax = wx if dx else 1.0 - wx
        for dy in (0, 1):
            ay = wy if dy else 1.0 - wy
            for dz in (0, 1):
                az = wz if dz else 1.0 - wz
                out += ax * ay * az * _unit(_hash(ix + dx, iy + dy, iz + dz, seed), 0)[inv]
    return out * 2.0 - 1.0


def relief_amplitude(wavelength: float) -> float:
    return RELIEF_K * wavelength ** RELIEF_H


def _octaves(lo: float, hi: float) -> list[float]:
    """Relief wavelengths from ``RELIEF_MAX`` down, those in [lo, hi)."""
    out = []
    lam = RELIEF_MAX
    while lam >= max(lo, 0.25):
        if lam < hi:
            out.append(lam)
        lam *= 0.5
    return out


def crater_radii(lo: float, hi: float) -> list[tuple[int, float]]:
    """(level, radius) of the procedural crater levels with radius in [lo, hi)."""
    out = []
    k, r = 0, CRATER_MAX
    while r >= max(lo, CRATER_MIN):
        if r < hi:
            out.append((k, r))
        k += 1
        r = CRATER_MAX / 2.0 ** k
    return out


# Features ------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Feature:
    centre: tuple[float, float, float]
    cos_radius: float
    radius_m: float
    albedo: float
    kind: int  # 0 mare, 1 young rayed crater, 2 dark-floored crater, 3 basin or old large crater


def _features() -> list[Feature]:
    out = []
    for lat, lon, radius, k, kind in geography.MOON_FEATURES:
        la, lo = math.radians(lat), math.radians(lon)
        c = (math.cos(la) * math.cos(lo), math.cos(la) * math.sin(lo), math.sin(la))
        out.append(Feature(c, math.cos(math.radians(radius)), math.radians(radius) * MOON_RADIUS, k, kind))
    return out


FEATURES = _features()


def _ang(p: np.ndarray, c: tuple[float, float, float]) -> np.ndarray:
    """Angular distance (rad) from ``c`` to each unit vector of ``p``."""
    d = p[:, 0] * c[0] + p[:, 1] * c[1] + p[:, 2] * c[2]
    return np.arccos(np.clip(d, -1.0, 1.0))


def _smoothstep(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def crater_shape(D: np.ndarray, age: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Depth below the rim crest's base level, rim height, floor share of the radius and central-peak
    height for craters of diameter ``D`` (m) and age 0..1 (Pike 1980: simple below 15 km)."""
    km = D / 1000.0
    simple = D < 15_000.0
    depth = np.where(simple, 0.2 * D, 1044.0 * np.maximum(km, 1e-6) ** 0.301)
    rim = np.where(simple, 0.036 * D, 236.0 * np.maximum(km, 1e-6) ** 0.399)
    floor = np.where(simple, 0.0, np.clip(0.25 + 0.2 * np.log10(np.maximum(km, 15.0) / 15.0), 0.25, 0.6))
    peak = np.where((D > 20_000.0) & (D < 175_000.0), 0.3 * depth, 0.0)
    return depth * (1.0 - 0.7 * age), rim * (1.0 - 0.55 * age), floor, peak * (1.0 - 0.6 * age)


def crater_profile(x: np.ndarray, D: np.ndarray, age: np.ndarray) -> np.ndarray:
    """Height (m) at ``x`` = distance / radius from a crater's centre."""
    depth, rim, floor, peak = crater_shape(D, age)
    t = np.clip((x - floor) / np.maximum(1.0 - floor, 1e-6), 0.0, 1.0)
    soft = 2.0 - 0.8 * age  # old walls are gentler
    inside = -depth + (depth + rim) * t ** soft + peak * np.exp(-(x / 0.13) ** 2)
    k3 = EJECTA_REACH ** -3
    outside = rim * (np.maximum(x, 1.0) ** -3 - k3) / (1.0 - k3)
    # Old rims are rounded: blend across the crest.
    blend = _smoothstep(1.0 - 0.15 * age - 0.02, 1.0 + 0.15 * age + 0.02, x)
    h = inside * (1.0 - blend) + outside * blend
    return np.where(x < EJECTA_REACH, h, 0.0)


@dataclass
class Sample:
    """What the surface is at some points."""

    height: np.ndarray  # m above MOON_RADIUS
    albedo: np.ndarray  # multiplier of the Moon's mean albedo (about 1)
    mare: np.ndarray  # 0 highland .. 1 mare
    fresh: np.ndarray  # 0 .. 1: young crater floor or ejecta (bright, rocky)
    base: np.ndarray | None = None  # albedo before freshness and tone (to recombine grids)
    tone: np.ndarray | None = None

    def with_fresh(self, fresh: np.ndarray) -> "Sample":
        """The same sample with more freshness (from scales evaluated elsewhere)."""
        assert self.base is not None and self.tone is not None
        f = np.maximum(self.fresh, fresh)
        return Sample(self.height, _albedo(self.base, f, self.tone), self.mare, f, self.base, self.tone)


def _albedo(base: np.ndarray, fresh: np.ndarray, tone: np.ndarray) -> np.ndarray:
    return np.clip((base + 0.45 * fresh) * tone, 0.25, 2.6)


def _named(p: np.ndarray, noise_edge: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Height, albedo change, mare share and freshness from the named features."""
    n = len(p)
    h = np.zeros(n)
    alb = np.zeros(n)
    mare = np.zeros(n)
    fresh = np.zeros(n)
    mid = p.mean(axis=0)
    mid /= max(np.linalg.norm(mid), 1e-12)
    spread = float(_ang(p, (mid[0], mid[1], mid[2])).max())
    for i, f in enumerate(FEATURES):
        reach = {0: 1.6, 1: 12.0, 2: EJECTA_REACH, 3: EJECTA_REACH}[f.kind]
        if math.acos(max(-1.0, min(1.0, float(mid @ f.centre)))) - spread > math.acos(f.cos_radius) * reach:
            continue
        if f.kind == 0:
            ang = _ang(p, f.centre)
            rad = math.acos(f.cos_radius)
            x = ang / rad + 0.22 * noise_edge
            m = 1.0 - _smoothstep(0.75, 1.1, x)
            mare = np.maximum(mare, m)
            alb += f.albedo * m
            continue
        ang = _ang(p, f.centre)
        rad = math.acos(f.cos_radius)
        x = ang / rad
        if f.kind == 3 and f.radius_m > 3.0e5:  # a giant basin: a broad, deep depression
            h -= BASIN_DEPTH * (1.0 - _smoothstep(0.3, 1.05, x + 0.1 * noise_edge))
            alb += f.albedo * (1.0 - _smoothstep(0.5, 1.0, x))
            continue
        D = np.full(n, 2.0 * f.radius_m)
        age = np.full(n, 0.02 if f.kind == 1 else 0.45 if f.kind == 3 else 0.3)
        near = x < EJECTA_REACH
        if near.any():
            h[near] += crater_profile(x[near], D[near], age[near])
        if f.kind == 1:  # young: bright floor, rays out to about ten radii
            core = 1.0 - _smoothstep(0.85, 1.35, x)
            fresh = np.maximum(fresh, core)
            t1 = np.cross(f.centre, (0.0, 0.0, 1.0) if abs(f.centre[2]) < 0.9 else (1.0, 0.0, 0.0))
            t1 /= np.linalg.norm(t1)
            t2 = np.cross(f.centre, t1)
            az = np.arctan2(p @ t2, p @ t1)
            streak = (0.5 + 0.5 * value_noise(np.stack([np.cos(az), np.sin(az), np.full(n, float(i))], 1) * 9.0,
                                              1.0, SEED + 77)) ** 3
            reach = np.exp(-np.maximum(x - 1.0, 0.0) / 4.0) * (x < 12.0)
            alb += f.albedo * (core + 0.6 * streak * reach * (1.0 - core))
        elif f.kind == 2:  # a lava-flooded floor
            floor = 1.0 - _smoothstep(0.75, 0.9, x)
            alb += f.albedo * floor
            mare = np.maximum(mare, floor)
        else:
            alb += f.albedo * (1.0 - _smoothstep(0.8, 1.0, x))
    return h, alb, mare, fresh


def _relief(P: np.ndarray, mare: np.ndarray, lo: float, hi: float) -> np.ndarray:
    h = np.zeros(len(P))
    for lam in _octaves(lo, hi):
        a = relief_amplitude(lam)
        if 100.0 <= lam <= 5.0e4:
            a = a * (1.0 - (1.0 - MARE_SMOOTH) * mare)
        h += a * value_noise(P, lam, SEED + int(math.log2(RELIEF_MAX / lam)) * 7919)
    return h


def _craters(p: np.ndarray, mare: np.ndarray, lo: float, hi: float) -> tuple[np.ndarray, np.ndarray]:
    """Height and freshness from the procedural crater levels with radius in [lo, hi)."""
    n = len(p)
    h = np.zeros(n)
    fresh = np.zeros(n)
    P = p * MOON_RADIUS
    for level, r0 in crater_radii(lo, hi):
        c = CELL * r0
        cells, inv = _unique_cells(np.floor(P / c - 0.5).astype(np.int64))
        big = r0 > 2000.0
        chance = (DENSITY if r0 > SMALL_CRATER else SMALL_DENSITY) * (1.0 - (0.6 if big else 0.25) * mare)
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    ix, iy, iz = cells[:, 0] + dx, cells[:, 1] + dy, cells[:, 2] + dz
                    hs = _hash(ix, iy, iz, SEED + 1000 + level)
                    cen = np.stack([(ix + 0.15 + 0.7 * _unit(hs, 0)), (iy + 0.15 + 0.7 * _unit(hs, 1)),
                                    (iz + 0.15 + 0.7 * _unit(hs, 2))], 1) * c
                    rc = np.linalg.norm(cen, axis=1)
                    in_shell = np.abs(rc - MOON_RADIUS) < c * 0.5
                    if not in_shell.any():
                        continue
                    roll = _unit(hs, 3)
                    present = in_shell[inv] & (roll[inv] < chance)
                    if not present.any():
                        continue
                    surf = (cen / rc[:, None] * MOON_RADIUS)[inv]
                    radius = (r0 * (0.75 + 0.58 * _unit(hs, 4)))[inv]
                    d = np.linalg.norm(P - surf, axis=1)
                    x = d / radius
                    hit = present & (x < EJECTA_REACH)
                    if not hit.any():
                        continue
                    # Small craters wear away fast (micrometeorites, later impacts): most are old and soft.
                    age = _unit(hs, 5)[inv][hit] ** (0.35 if r0 > SMALL_CRATER else 0.15)
                    h[hit] += crater_profile(x[hit], 2.0 * radius[hit], age)
                    young = age < FRESH_AGE
                    if young.any():
                        k = (1.0 - age[young] / FRESH_AGE) * (1.0 - _smoothstep(0.8, 2.2, x[hit][young]))
                        idx = np.flatnonzero(hit)[young]
                        fresh[idx] = np.maximum(fresh[idx], k)
    return h, fresh


def sample(p: np.ndarray, min_size: float = CRATER_MIN, max_size: float = math.inf) -> Sample:
    """The surface at unit directions ``p`` (N, 3, body-fixed), with features from ``min_size`` up to
    ``max_size`` metres (the heights of the excluded scales are zero)."""
    p = np.asarray(p, dtype=np.float64).reshape(-1, 3)
    P = p * MOON_RADIUS
    edge = value_noise(P, 4.0e4, SEED + 3) * 0.6 + value_noise(P, 1.2e4, SEED + 4) * 0.4
    full = max_size == math.inf
    if full:
        h, alb, mare, fresh = _named(p, edge)
        h = h - MARE_DEPTH * mare
    else:
        n = len(p)
        _, alb, mare, fresh = _named(p, edge)
        h = np.zeros(n)
    h += _relief(P, mare, min_size, max_size)
    hc, fc = _craters(p, mare, min_size, max_size)
    h += hc
    fresh = np.maximum(fresh, fc)
    tone = 0.92 + 0.16 * (0.5 + 0.5 * value_noise(P, 2.5e4, SEED + 5))
    base = 1.0 + alb
    return Sample(h, _albedo(base, fresh, tone), mare, fresh, base, tone)


def heights(p: np.ndarray, min_size: float = CRATER_MIN) -> np.ndarray:
    return sample(p, min_size).height


# Grids --------------------------------------------------------------------------------------------------
def grid_sample(p: np.ndarray, spacing: float) -> Sample:
    """The surface on a regular grid of directions ``p`` (n, n, 3) about ``spacing`` metres apart: features
    smaller than the spacing are left out, and those more than ``COARSE`` spacings across are evaluated on a
    grid a quarter as dense and interpolated."""
    n = p.shape[0]
    flat = p.reshape(-1, 3)
    min_size = max(CRATER_MIN, spacing * 0.75)
    split = spacing * COARSE
    fine = sample(flat, min_size, split)
    if n >= 9 and split < RELIEF_MAX * 2:
        # Coarse nodes every 4 samples from the second row to the second last (a chunk's edges, inside its
        # apron), so neighbours interpolate along their shared edge from the same nodes and meet exactly.
        idx = np.unique(np.concatenate([[0], np.arange(1, n - 1, 4), [n - 2, n - 1]]))
        coarse_dirs = p[np.ix_(idx, idx)].reshape(-1, 3)
        coarse = sample(coarse_dirs, split)
        m = len(idx)
        full_h = _bilinear(coarse.height.reshape(m, m), idx, n)
        full_f = _bilinear(coarse.fresh.reshape(m, m), idx, n)
    else:
        coarse = sample(flat, split)
        full_h = coarse.height.reshape(n, n)
        full_f = coarse.fresh.reshape(n, n)
    out = fine.with_fresh(full_f.reshape(-1))
    out.height = fine.height + full_h.reshape(-1)
    return out


COARSE = 24.0


def _bilinear(c: np.ndarray, idx: np.ndarray, n: int) -> np.ndarray:
    """Interpolate a coarse grid ``c`` given at rows/columns ``idx`` up to n × n."""
    t = np.arange(n, dtype=np.float64)
    j = np.clip(np.searchsorted(idx, t, side="right") - 1, 0, len(idx) - 2)
    f = (t - idx[j]) / (idx[j + 1] - idx[j])
    rows = c[j] * (1.0 - f)[:, None] + c[j + 1] * f[:, None]  # (n, m)
    return rows[:, j] * (1.0 - f)[None, :] + rows[:, j + 1] * f[None, :]


# The cube sphere ------------------------------------------------------------------------------------------
#: (normal, u axis, v axis) of the six faces; u × v = normal, so every face winds the same way.
FACES = (
    ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
    ((-1.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, 1.0, 0.0)),
    ((0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)),
    ((0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    ((0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0)),
    ((0.0, 0.0, -1.0), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0)),
)


def cube_dirs(face: int, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Unit directions at face coordinates ``u``, ``v`` in [-1, 1] (equal-angle mapping)."""
    nrm, ua, va = (np.asarray(a) for a in FACES[face])
    tu = np.tan(u * (math.pi / 4.0))
    tv = np.tan(v * (math.pi / 4.0))
    d = nrm + tu[..., None] * ua + tv[..., None] * va
    return d / np.linalg.norm(d, axis=-1, keepdims=True)


def dir_to_face(d: tuple[float, float, float]) -> tuple[int, float, float]:
    """Face and face coordinates of a direction (the inverse of ``cube_dirs``)."""
    best, best_dot = 0, -2.0
    for i, (nrm, _, _) in enumerate(FACES):
        k = d[0] * nrm[0] + d[1] * nrm[1] + d[2] * nrm[2]
        if k > best_dot:
            best, best_dot = i, k
    nrm, ua, va = FACES[best]
    pu = (d[0] * ua[0] + d[1] * ua[1] + d[2] * ua[2]) / best_dot
    pv = (d[0] * va[0] + d[1] * va[1] + d[2] * va[2]) / best_dot
    return best, math.atan(pu) * 4.0 / math.pi, math.atan(pv) * 4.0 / math.pi


CHUNK_QUADS = 64
ROOT_EDGE = MOON_RADIUS * math.pi / 2.0  # a face's edge along the surface


@dataclass
class ChunkData:
    """A chunk of the cube sphere's quadtree: (n+1)² vertices, body-fixed, relative to ``centre``."""

    key: tuple[int, int, int, int]  # face, level, i, j
    centre: tuple[float, float, float]  # m, body-fixed
    positions: np.ndarray  # (n+1, n+1, 3) float64, relative to centre
    normals: np.ndarray  # (n+1, n+1, 3)
    albedo: np.ndarray  # (n+1, n+1)
    fresh: np.ndarray
    mare: np.ndarray
    radius: float  # bounding sphere about centre
    spacing: float  # m between vertices
    min_h: float
    max_h: float


def chunk_spacing(level: int, n: int = CHUNK_QUADS) -> float:
    return ROOT_EDGE / (2 ** level) / n


def build_chunk(face: int, level: int, i: int, j: int, n: int = CHUNK_QUADS) -> ChunkData:
    """Heights, normals and colour of one chunk (normals from an apron one vertex wide, so neighbours
    agree on their shared edge)."""
    size = 2.0 / (2 ** level)
    k = np.arange(-1, n + 2, dtype=np.float64) / n
    u = -1.0 + size * (i + k)
    v = -1.0 + size * (j + k)
    U, V = np.meshgrid(u, v, indexing="ij")
    dirs = cube_dirs(face, U, V)
    spacing = chunk_spacing(level, n)
    s = grid_sample(dirs, spacing)
    m = n + 3
    h = s.height.reshape(m, m)
    pos = dirs * (MOON_RADIUS + h)[..., None]
    du = pos[2:, 1:-1] - pos[:-2, 1:-1]
    dv = pos[1:-1, 2:] - pos[1:-1, :-2]
    nrm = np.cross(du, dv)
    nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
    inner = pos[1:-1, 1:-1]
    mid = inner[n // 2, n // 2]
    centre = (float(mid[0]), float(mid[1]), float(mid[2]))
    rel = inner - mid
    return ChunkData(
        key=(face, level, i, j), centre=centre, positions=rel, normals=nrm,
        albedo=s.albedo.reshape(m, m)[1:-1, 1:-1], fresh=s.fresh.reshape(m, m)[1:-1, 1:-1],
        mare=s.mare.reshape(m, m)[1:-1, 1:-1], radius=float(np.linalg.norm(rel, axis=-1).max()),
        spacing=spacing, min_h=float(h[1:-1, 1:-1].min()), max_h=float(h[1:-1, 1:-1].max()))


# Local height patches (collision) -------------------------------------------------------------------------
PATCH_N = 33


@dataclass
class Patch:
    anchor: np.ndarray  # unit direction at the centre
    east: np.ndarray
    north: np.ndarray
    spacing: float
    heights: np.ndarray  # (PATCH_N, PATCH_N): [ix, iy] at x = (ix - c) * spacing east, y north
    radius: float = MOON_RADIUS  # the surface's reference radius (heights are above it)

    @property
    def n(self) -> int:
        return self.heights.shape[0]

    def covers(self, d: np.ndarray, margin: float = 0.25) -> bool:
        x, y = self._xy(d)
        half = (self.n - 1) * 0.5 * self.spacing * (1.0 - margin)
        return abs(x) < half and abs(y) < half

    def _xy(self, d: np.ndarray) -> tuple[float, float]:
        k = float(d @ self.anchor)
        if k <= 0:
            return math.inf, math.inf
        return float(d @ self.east) / k * self.radius, float(d @ self.north) / k * self.radius

    def height(self, d: np.ndarray) -> float:
        x, y = self._xy(d)
        n = self.n
        c = (n - 1) * 0.5
        gx = min(max(x / self.spacing + c, 0.0), n - 1.000001)
        gy = min(max(y / self.spacing + c, 0.0), n - 1.000001)
        ix, iy = int(gx), int(gy)
        fx, fy = gx - ix, gy - iy
        h = self.heights
        return float((h[ix, iy] * (1 - fx) + h[ix + 1, iy] * fx) * (1 - fy)
                     + (h[ix, iy + 1] * (1 - fx) + h[ix + 1, iy + 1] * fx) * fy)


def patch_normal(p: Patch, d: np.ndarray) -> np.ndarray:
    """The ground's unit normal (body-fixed) at ``d`` from a patch's slope over one sample either way."""
    east, north = _tangent(d)
    e = p.spacing
    k = e / p.radius
    hx1, hx0 = p.height(_n(d + east * k)), p.height(_n(d - east * k))
    hy1, hy0 = p.height(_n(d + north * k)), p.height(_n(d - north * k))
    nrm = d - east * ((hx1 - hx0) / (2 * e)) - north * ((hy1 - hy0) / (2 * e))
    return nrm / np.linalg.norm(nrm)


def _tangent(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ref = np.array((0.0, 0.0, 1.0)) if abs(a[2]) < 0.95 else np.array((1.0, 0.0, 0.0))
    east = np.cross(ref, a)
    east /= np.linalg.norm(east)
    return east, np.cross(a, east)


def make_patch(d: np.ndarray, spacing: float, n: int = PATCH_N, surface: "Surface | None" = None) -> Patch:
    surf = MOON if surface is None else surface
    a = np.asarray(d, dtype=np.float64)
    a = a / np.linalg.norm(a)
    east, north = _tangent(a)
    c = (n - 1) * 0.5
    t = (np.arange(n) - c) * spacing / surf.radius
    X, Y = np.meshgrid(t, t, indexing="ij")
    dirs = a + X[..., None] * east + Y[..., None] * north
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
    s = surf.grid_sample(dirs, spacing)
    return Patch(a, east, north, spacing, s.height.reshape(n, n), surf.radius)


#: The finest detail anything uses (m between samples): the deepest chunks of the renderer's quadtree, so
#: what is drawn and what is stood on are the same surface.
FINEST = ROOT_EDGE / 2 ** 16 / CHUNK_QUADS


def quantise(spacing: float, finest: float = FINEST) -> float:
    """A detail level: ``finest`` (the surface's finest chunk spacing) times a power of two."""
    k = max(0, round(math.log2(max(spacing, finest) / finest)))
    return finest * 2.0 ** min(k, 15)


class HeightCache:
    """Ground heights for collision and walking from a few local patches, each rebuilt as its user moves
    away or needs other detail (a patch of 33 × 33 samples builds in a few milliseconds)."""

    def __init__(self, size: int = 4, surface: "Surface | None" = None) -> None:
        self._patches: OrderedDict[tuple, Patch] = OrderedDict()
        self.size = size
        self.builds = 0
        self.surface = MOON if surface is None else surface

    def patch(self, d, spacing: float, user: str = "ship", n: int = PATCH_N) -> Patch:  # type: ignore[no-untyped-def]
        dv = np.asarray(d, dtype=np.float64)
        dv = dv / np.linalg.norm(dv)
        spacing = quantise(spacing, self.surface.finest)
        key = (user, spacing, n)
        p = self._patches.get(key)
        if p is None or not p.covers(dv):
            p = make_patch(dv, spacing, n, self.surface)
            self.builds += 1
            self._patches[key] = p
            while len(self._patches) > self.size:
                self._patches.popitem(last=False)
        else:
            self._patches.move_to_end(key)
        return p

    def height(self, d, spacing: float, user: str = "ship", n: int = PATCH_N) -> float:  # type: ignore[no-untyped-def]
        """Height (m above the surface's radius) at body-fixed direction ``d`` with detail ``spacing`` metres."""
        dv = np.asarray(d, dtype=np.float64)
        return self.patch(dv, spacing, user, n).height(dv / np.linalg.norm(dv))

    def normal(self, d, spacing: float, user: str = "ship", n: int = PATCH_N) -> np.ndarray:  # type: ignore[no-untyped-def]
        """The ground's unit normal (body-fixed), from the patch's slope over one sample either way."""
        dv = np.asarray(d, dtype=np.float64)
        dv = dv / np.linalg.norm(dv)
        return patch_normal(self.patch(dv, spacing, user, n), dv)


def _n(v: np.ndarray) -> np.ndarray:
    return v / np.linalg.norm(v)


def detail_for(altitude: float, finest: float = FINEST) -> float:
    """Collision detail (m) for something ``altitude`` metres up: the finest near the ground."""
    return max(finest, min(2.0e4, altitude / 12.0))


# Rocks ------------------------------------------------------------------------------------------------------
ROCK_CELLS = ((3.0, 0.08, 0.3, 0.05, 0.4), (9.0, 0.3, 1.4, 0.015, 0.25))  # cell m, min r, max r, base, fresh chance


@dataclass(frozen=True)
class Rock:
    direction: tuple[float, float, float]  # body-fixed unit
    radius: float
    seed: int


def rocks_near(d, radius: float, min_rock: float = 0.0) -> list[Rock]:  # type: ignore[no-untyped-def]
    """Every rock within ``radius`` metres of direction ``d`` (body-fixed): a sparse scatter everywhere and
    fields around young craters (more where the surface is ``fresh``)."""
    a = np.asarray(d, dtype=np.float64)
    a = a / np.linalg.norm(a)
    P = a * MOON_RADIUS
    out: list[Rock] = []
    for level, (cell, rmin, rmax, base, boost) in enumerate(ROCK_CELLS):
        if rmax < min_rock:
            continue
        lo = np.floor((P - radius) / cell).astype(np.int64) - 1
        hi = np.floor((P + radius) / cell).astype(np.int64) + 1
        rng = [np.arange(lo[i], hi[i] + 1) for i in range(3)]
        if rng[0].size * rng[1].size * rng[2].size > 400_000:
            continue
        IX, IY, IZ = np.meshgrid(*rng, indexing="ij")
        ix, iy, iz = IX.ravel(), IY.ravel(), IZ.ravel()
        hs = _hash(ix, iy, iz, SEED + 5000 + level)
        cen = np.stack([ix + _unit(hs, 0), iy + _unit(hs, 1), iz + _unit(hs, 2)], 1) * cell
        rc = np.linalg.norm(cen, axis=1)
        keep = np.abs(rc - MOON_RADIUS) < cell * 0.5
        dirs = cen[keep] / rc[keep][:, None]
        hs = hs[keep]
        near = np.linalg.norm(dirs * MOON_RADIUS - P, axis=1) < radius
        dirs, hs = dirs[near], hs[near]
        if len(dirs) == 0:
            continue
        s = sample(dirs, 30.0)
        chance = base + boost * s.fresh
        take = _unit(hs, 3) < chance
        r = rmin * (rmax / rmin) ** (_unit(hs, 4) ** 2.2)
        for dd, rr, hh in zip(dirs[take], r[take], hs[take]):
            if rr >= min_rock:
                out.append(Rock((float(dd[0]), float(dd[1]), float(dd[2])), float(rr), int(hh & _U64(0xFFFFFFF))))
    return out


# Samples (geology at a spot) -----------------------------------------------------------------------------------
def geology(d) -> str:  # type: ignore[no-untyped-def]
    """What a sample taken here is: the rock type the surface is made of."""
    s = sample(np.asarray(d, dtype=np.float64).reshape(1, 3), 50.0)
    if s.fresh[0] > 0.35:
        return "impact breccia"
    if s.mare[0] > 0.5:
        return "mare basalt"
    return "highland anorthosite"


# Surfaces ---------------------------------------------------------------------------------------------------
class Surface:
    """The terrain protocol: what the ground, the walker and the renderer ask of a body's surface. The Moon's
    (``MOON``, the functions of this module) and the galaxy's worlds' (``sim.planet.surface.PlanetSurface``)
    implement it. Directions are body-fixed unit vectors; heights are metres above ``radius``."""

    key: str
    radius: float
    lowest: float
    highest: float
    root_edge: float
    max_level: int
    finest: float

    def chunk_spacing(self, level: int, n: int = CHUNK_QUADS) -> float:
        return self.root_edge / (2 ** level) / n

    def sample(self, p: np.ndarray, min_size: float = CRATER_MIN, max_size: float = math.inf):  # type: ignore[no-untyped-def]
        raise NotImplementedError

    def grid_sample(self, p: np.ndarray, spacing: float):  # type: ignore[no-untyped-def]
        raise NotImplementedError

    def heights(self, p: np.ndarray, min_size: float = CRATER_MIN) -> np.ndarray:
        return self.sample(p, min_size).height

    def rocks_near(self, d, radius: float, min_rock: float = 0.0) -> list[Rock]:  # type: ignore[no-untyped-def]
        raise NotImplementedError

    def geology(self, d) -> str:  # type: ignore[no-untyped-def]
        raise NotImplementedError


class MoonSurface(Surface):
    key = "moon"
    radius = MOON_RADIUS
    lowest = -9500.0
    highest = 11000.0
    root_edge = ROOT_EDGE
    max_level = 16
    finest = FINEST

    def sample(self, p: np.ndarray, min_size: float = CRATER_MIN, max_size: float = math.inf) -> Sample:
        return sample(p, min_size, max_size)

    def grid_sample(self, p: np.ndarray, spacing: float) -> Sample:
        return grid_sample(p, spacing)

    def rocks_near(self, d, radius: float, min_rock: float = 0.0) -> list[Rock]:  # type: ignore[no-untyped-def]
        return rocks_near(d, radius, min_rock)

    def geology(self, d) -> str:  # type: ignore[no-untyped-def]
        return geology(d)

    def build_chunk(self, face: int, level: int, i: int, j: int, n: int = CHUNK_QUADS) -> ChunkData:
        return build_chunk(face, level, i, j, n)

    def __reduce__(self):  # type: ignore[no-untyped-def]
        return (_moon, ())


def _moon() -> MoonSurface:
    return MOON


MOON = MoonSurface()
#: The surfaces of the bodies that have terrain, by body id (the galaxy's worlds register theirs while the
#: ship is in their system: ``sim.planet.system``).
SURFACES: dict[str, Surface] = {"moon": MOON}


def surface_for(body_id: str) -> Surface | None:
    return SURFACES.get(body_id)


def register(body_id: str, surface: Surface) -> None:
    SURFACES[body_id] = surface
