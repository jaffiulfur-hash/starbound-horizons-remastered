"""Terrain jobs for worker processes (``gfx.lunar`` streams a body's terrain with them): no GL, no pygame, so
a spawned worker starts quickly and stays small.

The Moon's chunks pack position, normal and tone (albedo, freshness, mare); a galaxy world's
(``sim.planet.surface``) position, normal, colour (linear RGB) and material (roughness, lava glow, ice,
water depth). A job names its surface (``None``: the Moon); each worker keeps the surfaces it has seen."""

from __future__ import annotations

import os

import numpy as np

from starbound_remastered.sim.sol import terrain

N = terrain.CHUNK_QUADS
SKIRT = 6.0  # skirt depth, in vertex spacings


def _edges(n: int) -> list[np.ndarray]:
    k = np.arange(n + 1)
    return [k * (n + 1), k * (n + 1) + n, k, n * (n + 1) + k]


_SURFACES: dict = {}


def _surface(surface):  # type: ignore[no-untyped-def]
    """The worker's copy of a job's surface (its biome table and caches are built once per worker)."""
    if surface is None:
        return None
    kept = _SURFACES.get(surface.key)
    if kept is None or kept != surface:
        _SURFACES[surface.key] = kept = surface
    return kept


def pack_chunk(key: tuple[int, int, int, int], surface=None) -> tuple:  # type: ignore[no-untyped-def]
    """Build a chunk and pack its vertices with skirts: runs in a worker."""
    surf = _surface(surface)
    if surf is not None and surf.key != "moon":
        return _pack_planet(key, surf)
    face, level, i, j = key
    d = terrain.build_chunk(face, level, i, j)
    n = d.positions.shape[0] - 1
    pos = d.positions.reshape(-1, 3)
    nrm = d.normals.reshape(-1, 3)
    tone = np.stack([d.albedo.ravel(), d.fresh.ravel(), d.mare.ravel()], axis=-1)
    centre = np.asarray(d.centre)
    skirt_p, skirt_n, skirt_t = [], [], []
    drop = d.spacing * SKIRT
    for e in _edges(n):
        p = pos[e]
        up = centre + p
        up /= np.linalg.norm(up, axis=-1, keepdims=True)
        skirt_p.append(p - up * drop)
        skirt_n.append(nrm[e])
        skirt_t.append(tone[e])
    allp = np.concatenate([pos, *skirt_p])
    alln = np.concatenate([nrm, *skirt_n])
    allt = np.concatenate([tone, *skirt_t])
    verts = np.concatenate([allp, alln, allt], axis=-1).astype(np.float32)
    return (key, d.centre, d.radius + drop, d.min_h, d.max_h, d.spacing, verts.tobytes())


def _pack_planet(key: tuple[int, int, int, int], surf) -> tuple:  # type: ignore[no-untyped-def]
    face, level, i, j = key
    d = surf.build_chunk(face, level, i, j)
    n = d.positions.shape[0] - 1
    pos = d.positions.reshape(-1, 3)
    nrm = d.normals.reshape(-1, 3)
    col = d.color.reshape(-1, 3)
    mat = np.stack([d.rough.ravel(), d.glow.ravel(), d.ice.ravel(), d.sea.ravel()], axis=-1)
    centre = np.asarray(d.centre)
    attrs = np.concatenate([nrm, col, mat], axis=-1)
    skirt_p, skirt_a = [], []
    drop = d.spacing * SKIRT
    for e in _edges(n):
        p = pos[e]
        up = centre + p
        up /= np.linalg.norm(up, axis=-1, keepdims=True)
        skirt_p.append(p - up * drop)
        skirt_a.append(attrs[e])
    verts = np.concatenate([np.concatenate([pos, *skirt_p]), np.concatenate([attrs, *skirt_a])], axis=-1)
    return (key, d.centre, d.radius + drop, d.min_h, d.max_h, d.spacing, verts.astype(np.float32).tobytes())


def chunk_indices(n: int = N) -> np.ndarray:
    a, b = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    v00 = a * (n + 1) + b
    v10 = (a + 1) * (n + 1) + b
    v01 = a * (n + 1) + b + 1
    v11 = (a + 1) * (n + 1) + b + 1
    grid = np.stack([v00, v10, v11, v00, v11, v01], axis=-1).reshape(-1)
    base = (n + 1) * (n + 1)
    skirts = []
    for s, e in enumerate(_edges(n)):
        sk = base + s * (n + 1) + np.arange(n + 1)
        quads = np.stack([e[:-1], e[1:], sk[1:], e[:-1], sk[1:], sk[:-1]], axis=-1).reshape(-1)
        skirts.append(quads)
    return np.concatenate([grid, *skirts]).astype(np.uint32)


def pack_rocks(d: tuple[float, float, float], radius: float, min_rock: float, surface=None) -> list[tuple]:  # type: ignore[no-untyped-def]
    """Rocks near a direction with their ground heights: runs in a worker."""
    surf = _surface(surface)
    if surf is not None and surf.key != "moon":
        rocks = surf.rocks_near(d, radius, min_rock)
        if not rocks:
            return []
        h = surf.heights(np.array([r.direction for r in rocks]), surf.finest)
        return [(r.direction, r.radius, r.seed, float(hh)) for r, hh in zip(rocks, h)]
    rocks = terrain.rocks_near(d, radius, min_rock)
    if not rocks:
        return []
    dirs = np.array([r.direction for r in rocks])
    h = terrain.heights(dirs, terrain.FINEST)
    return [(r.direction, r.radius, r.seed, float(hh)) for r, hh in zip(rocks, h)]


def _watch_parent(parent: int) -> None:
    """Exit when the game is gone (a crash or a hard exit doesn't shut the pool down)."""
    import time

    while True:
        time.sleep(1.0)
        if os.getppid() != parent:
            os._exit(0)


def _init_worker() -> None:
    import threading

    try:
        os.nice(5)  # behind the game's own thread
    except (AttributeError, OSError):
        pass
    threading.Thread(target=_watch_parent, args=(os.getppid(),), daemon=True, name="parent-watch").start()
