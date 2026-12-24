"""A galaxy world's surface in metres: the ground of the whole sphere, for flying low, landing and walking.

**Shape.** The large scales are the planet maps' own function (``sim.planet.shape``): continents, mountains,
craters, dunes and mesas, lava, crevasses, seas and polar caps, so the world seen from orbit and the
ground under the boots agree. Its height (about 0 to 1.4) becomes metres with ``relief``: a few kilometres
per unit, less on heavy worlds, up to 14 km on large ones, measured from the sea's surface (``datum``; the
middle of the range on dry worlds).

**Detail** below the maps' finest octaves (a few hundred metres) is fractal value noise from 1.6 km down
to 0.25 m with amplitude ``K λ^0.85`` (``FINE_K`` by kind: dunes and ice smooth, lava fields rough), the
law of real terrain's roughness spectrum (the Moon's ``sim.sol.terrain`` uses the same with K = 0.02).

**Seas** are flat at elevation 0: the ship floats on them; the walker wades up to ``WADE_DEPTH``. The
seabed is the shape's height before the maps flatten the sea.

**Biomes** follow the world's profile: thresholds on the continent value from quantiles of a fixed sample
of directions, so each biome covers about its share, ordered as the landing zones were (water lowest,
cliffs and ice highest).

**Features** are scattered by hashed cells of a 3D lattice on the sphere (no seams, nothing stored, the
same everywhere every visit): rocks (``rocks_near``), resource deposits from the world's own deposits
(``deposits_near``), structures to survey (``structures_near``, about one every 20 km), and vents in the
vent biomes (``vents_near``). None sits in the sea or in lava.

**Frames.** Directions here are *body-fixed* (z on the pole, as in ``sim.sol``); the maps' frame has +Y on
the pole: map = ``(b.x, b.z, -b.y)``.

A ``PlanetSurface`` is a small frozen record (it pickles into the terrain workers) and implements the
terrain protocol of ``sim.sol.terrain``.
"""

from __future__ import annotations

import functools
import math
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np

from starbound_remastered.sim.planet import shape
from starbound_remastered.sim.sol import terrain as T

VERSION = 1
FINE_K = {0: 0.022, 1: 0.010, 2: 0.014, 3: 0.028, 4: 0.009}
FINE_H = 0.85
FINE_MAX = 1600.0  # m: the longest wavelength of the fine detail
FINE_MIN = 0.25
WADE_DEPTH = 0.6  # m of water the walker wades through
#: The shape is evaluated on a grid this many times coarser and interpolated when its own finest features
#: (about the radius / 31,000) span more than ``SHAPE_SMOOTH`` of those coarse cells.
SHAPE_COARSE = 4
SHAPE_SMOOTH = 8.0
# Below the shape's finest detail its values come from tiles on the cube sphere (``_shape_tiled``): a lattice
# SHAPE_SMOOTH times finer than that detail (the interpolation the coarse grid already relies on), TILE_CELLS
# cells a side, evaluated once and kept (TILES_KEPT, across every world in the process).
TILE_CELLS = 16
TILES_KEPT = 48
_TILES: "OrderedDict[tuple, np.ndarray]" = OrderedDict()
CHUNK_QUADS = T.CHUNK_QUADS
#: Rocks: (cell m, min radius, max radius, base chance, extra chance on rough ground).
ROCK_CELLS = ((3.5, 0.08, 0.35, 0.04, 0.25), (11.0, 0.3, 1.6, 0.012, 0.2))
DEPOSIT_CELL = 45.0  # m
STRUCTURE_CELL = 6000.0
STRUCTURE_CHANCE = 0.12
VENT_CELL = 140.0
VENT_CHANCE = 0.3
_ELEVATION_ORDER = {"water": 0, "reefs": 0, "islands": 1, "flat": 1, "dust": 1, "lava": 1, "vegetation": 2,
                    "dunes": 2, "crystals": 2, "vents": 2, "hills": 2, "craters": 2, "boulders": 2, "canyons": 3,
                    "cliffs": 3, "ice": 3}
ROUGH_FEATURES = {"boulders": 1.0, "craters": 0.7, "cliffs": 0.8, "canyons": 0.6, "lava": 0.5, "crystals": 0.4,
                  "hills": 0.4, "vents": 0.5}


def body_to_map(d: np.ndarray) -> np.ndarray:
    d = np.asarray(d, dtype=np.float64).reshape(-1, 3)
    return np.stack([d[:, 0], d[:, 2], -d[:, 1]], axis=1)


def map_to_body(m: np.ndarray) -> np.ndarray:
    m = np.asarray(m, dtype=np.float64).reshape(-1, 3)
    return np.stack([m[:, 0], -m[:, 2], m[:, 1]], axis=1)


@dataclass
class GroundSample:
    """What the ground is at some points (body-fixed directions)."""

    height: np.ndarray  # m above ``radius`` (the seabed under the sea)
    color: np.ndarray  # (N, 3) linear albedo
    rough: np.ndarray
    glow: np.ndarray  # lava 0..1
    ice: np.ndarray  # 0..1
    sea: np.ndarray  # m of water above the ground (0 on land)
    t: np.ndarray  # continent value (biomes)

    @property
    def albedo(self) -> np.ndarray:  # the Moon's protocol: a scalar albedo
        return self.color @ np.array([0.2126, 0.7152, 0.0722])


@dataclass(frozen=True)
class Deposit:
    id: str
    direction: tuple[float, float, float]
    resource: str
    amount: int
    seed: int


@dataclass(frozen=True)
class Site:
    """A structure to survey."""

    id: str
    direction: tuple[float, float, float]
    kind: str
    finding: str
    seed: int


@dataclass(frozen=True)
class Vent:
    id: str
    direction: tuple[float, float, float]
    period: float  # s between eruptions
    phase: float
    seed: int


@dataclass(frozen=True)
class PlanetSurface:
    key: str  # "gx:<galaxy body id>"
    name: str
    radius: float
    kind: int  # the maps' kind (0 rocky .. 4 frozen)
    colors: tuple[tuple[float, float, float], ...]
    water: float
    param_seed: float
    airless: bool
    seed: int
    gravity: float  # m/s²
    planet_type: str
    biomes: tuple[tuple[str, float], ...]
    deposits: tuple[tuple[str, float], ...]

    # Construction ---------------------------------------------------------------------------------------
    @staticmethod
    def for_world(key: str, name: str, profile, seed: int, radius: float) -> "PlanetSurface":  # type: ignore[no-untyped-def]
        from starbound_remastered.sim.planet.params import planet_params

        p = planet_params(profile, seed)
        return PlanetSurface(
            key=key, name=name, radius=float(radius), kind=int(p["kind"]),
            colors=tuple(tuple(float(x) for x in c) for c in p["colors"]), water=float(p["water"]),
            param_seed=float(p["seed"]), airless=p["atmo_strength"] <= 0.0, seed=int(seed),
            gravity=float(profile.gravity) * 9.80665, planet_type=profile.planet_type,
            biomes=tuple((b.biome, float(b.coverage)) for b in profile.biomes),
            deposits=tuple((d.resource, float(d.abundance)) for d in profile.deposits))

    @property
    def params(self) -> dict:
        return {"kind": self.kind, "colors": self.colors, "water": self.water, "seed": self.param_seed}

    # Scales ------------------------------------------------------------------------------------------------
    @property
    def relief(self) -> float:
        """Metres per unit of the shape's height."""
        g = max(self.gravity / 9.80665, 0.3)
        return max(3000.0, min(14000.0, 0.0016 * self.radius / math.sqrt(g)))

    @property
    def datum(self) -> float:
        return self.water if self.water > 0.0 else 0.45

    @property
    def has_sea(self) -> bool:
        return self.water > 0.0

    @property
    def lowest(self) -> float:
        return (-0.2 - self.datum) * self.relief - 200.0

    @property
    def highest(self) -> float:
        return (1.6 - self.datum) * self.relief + 200.0

    @property
    def root_edge(self) -> float:
        return self.radius * math.pi / 2.0

    @property
    def max_level(self) -> int:
        """Quadtree levels down to about 0.7 m between vertices (the Moon's is 16, 0.65 m)."""
        return max(12, min(20, math.ceil(math.log2(self.root_edge / CHUNK_QUADS / 0.7))))

    @property
    def finest(self) -> float:
        return self.root_edge / 2 ** self.max_level / CHUNK_QUADS

    def chunk_spacing(self, level: int, n: int = CHUNK_QUADS) -> float:
        return self.root_edge / (2 ** level) / n

    @property
    def fine_k(self) -> float:
        return FINE_K.get(self.kind, 0.02)

    @property
    def shape_finest(self) -> float:
        return self.radius / 31_000.0

    # Sampling ----------------------------------------------------------------------------------------------
    def _shape(self, d: np.ndarray, spacing: float) -> shape.Shape:
        octaves, extra = shape.octaves_for_spacing(max(spacing, self.shape_finest * 0.5), self.radius)
        return shape.evaluate(body_to_map(d), self.params, self.airless, octaves, min(extra, 2))

    def _shape_tiled(self, d: np.ndarray) -> shape.Shape:
        """The shape at ``d`` (N, 3) for detail finer than it has (every octave): interpolated from tiles on
        the cube sphere's faces, each evaluated once. A walker crosses a tile (hundreds of metres) in a minute
        or two; one evaluation costs as much as a whole ground patch did."""
        d = np.asarray(d, dtype=np.float64).reshape(-1, 3)
        cell = self.shape_finest / SHAPE_SMOOTH / self.radius  # face units (gnomonic: at most this on the ground)
        span = cell * TILE_CELLS
        a = np.abs(d)
        face = np.argmax(a, axis=1)
        major = d[np.arange(len(d)), face]
        sign = np.where(major >= 0, 1, -1)
        uv = np.empty((len(d), 2))
        for f in range(3):
            m = face == f
            if m.any():
                o = [k for k in range(3) if k != f]
                uv[m] = d[m][:, o] / np.abs(major[m])[:, None]
        tile = np.floor(uv / span).astype(np.int64)
        out = np.empty((len(d), 10))
        keys = np.stack([face, sign, tile[:, 0], tile[:, 1]], axis=1)
        for key in np.unique(keys, axis=0):
            m = np.all(keys == key, axis=1)
            f, sg, ti, tj = (int(x) for x in key)
            grid = self._tile(f, sg, ti, tj, cell, span)
            g = (uv[m] - np.array([ti, tj]) * span) / cell
            g = np.clip(g, 0.0, TILE_CELLS - 1e-9)
            i0 = g.astype(np.int64)
            fx, fy = (g - i0).T
            i, j = i0.T
            v = (grid[i, j] * ((1 - fx) * (1 - fy))[:, None] + grid[i + 1, j] * (fx * (1 - fy))[:, None]
                 + grid[i, j + 1] * ((1 - fx) * fy)[:, None] + grid[i + 1, j + 1] * (fx * fy)[:, None])
            out[m] = v
        return shape.Shape(out[:, 0], out[:, 1], out[:, 2], out[:, 3:6], out[:, 6], out[:, 7], out[:, 8], out[:, 9])

    def _tile(self, f: int, sign: int, ti: int, tj: int, cell: float, span: float) -> np.ndarray:
        key = (self.key, self.seed, f, sign, ti, tj)
        grid = _TILES.get(key)
        if grid is not None:
            _TILES.move_to_end(key)
            return grid
        k = TILE_CELLS + 1
        t = np.arange(k) * cell
        U, V = np.meshgrid(ti * span + t, tj * span + t, indexing="ij")
        o = [x for x in range(3) if x != f]
        dirs = np.empty((k, k, 3))
        dirs[..., f] = float(sign)
        dirs[..., o[0]] = U
        dirs[..., o[1]] = V
        dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
        s = self._shape(dirs.reshape(-1, 3), self.shape_finest * 0.5)
        grid = np.concatenate([s.h[:, None], s.ground[:, None], s.t[:, None], s.albedo, s.rough[:, None],
                               s.glow[:, None], s.sea[:, None], s.ice[:, None]], axis=1).reshape(k, k, 10)
        _TILES[key] = grid
        while len(_TILES) > TILES_KEPT:
            _TILES.popitem(last=False)
        return grid

    def _fine(self, d: np.ndarray, lo: float, hi: float, rough: np.ndarray | None = None) -> np.ndarray:
        P = np.asarray(d, dtype=np.float64).reshape(-1, 3) * self.radius
        h = np.zeros(len(P))
        lam = FINE_MAX
        k = self.fine_k
        i = 0
        while lam >= max(lo, FINE_MIN):
            if lam < hi:
                h += k * lam ** FINE_H * T.value_noise(P, lam, (self.seed * 31 + i * 7919) & 0x7FFFFFFF)
            lam *= 0.5
            i += 1
        if rough is not None:
            h *= 0.6 + 0.8 * rough
        return h

    def _assemble(self, s: shape.Shape, fine: np.ndarray) -> GroundSample:
        relief = self.relief
        ground = (s.ground - self.datum) * relief
        dry = s.sea <= 0.0
        # The fine detail on land; under water, gentler (sediment), and never through the sea's surface.
        height = ground + np.where(dry, fine, fine * 0.3)
        if self.has_sea:
            height = np.where(dry, np.maximum(height, 0.05), np.minimum(height, -0.05))
        sea = np.maximum(0.0, -height) * (~dry)
        return GroundSample(height, s.albedo, s.rough, s.glow, s.ice, sea, s.t)

    def sample(self, p: np.ndarray, min_size: float = FINE_MIN, max_size: float = math.inf) -> GroundSample:
        """The ground at body-fixed unit directions ``p`` (N, 3), with detail down to ``min_size`` metres."""
        p = np.asarray(p, dtype=np.float64).reshape(-1, 3)
        s = self._shape(p, min_size)
        rough = self._roughness(s.t)
        return self._assemble(s, self._fine(p, max(min_size, FINE_MIN), max_size, rough))

    def heights(self, p: np.ndarray, min_size: float = FINE_MIN) -> np.ndarray:
        return self.sample(p, min_size).height

    def grid_sample(self, p: np.ndarray, spacing: float) -> GroundSample:
        """The ground on a regular grid of directions ``p`` (n, n, 3) about ``spacing`` metres apart: the shape
        on a grid ``SHAPE_COARSE`` times coarser and interpolated where it is smooth at that scale, the fine
        detail at every sample."""
        n = p.shape[0]
        flat = p.reshape(-1, 3)
        coarse_ok = n >= 9 and spacing * SHAPE_COARSE * SHAPE_SMOOTH < self.shape_finest
        if coarse_ok:
            idx = np.unique(np.concatenate([[0], np.arange(1, n - 1, SHAPE_COARSE), [n - 2, n - 1]]))
            cd = p[np.ix_(idx, idx)].reshape(-1, 3)
            cs = self._shape_tiled(cd) if spacing < self.shape_finest * 0.5 else self._shape(cd, spacing)
            m = len(idx)

            def up(a: np.ndarray) -> np.ndarray:
                return T._bilinear(a.reshape(m, m), idx, n).reshape(-1)

            alb = np.stack([up(cs.albedo[:, i]) for i in range(3)], axis=1)
            s = shape.Shape(up(cs.h), up(cs.ground), up(cs.t), alb, up(cs.rough), up(cs.glow), up(cs.sea), up(cs.ice))
        else:
            s = self._shape(flat, spacing)
        rough = self._roughness(s.t)
        return self._assemble(s, self._fine(flat, max(FINE_MIN, spacing * 0.75), math.inf, rough))

    # Biomes ------------------------------------------------------------------------------------------------
    @functools.cached_property
    def _biome_table(self) -> tuple[tuple[str, ...], np.ndarray, np.ndarray]:
        """Biomes in elevation order, their thresholds on the continent value, and each one's roughness."""
        from starbound_remastered.content.biomes import BIOMES

        shares = [b for b in self.biomes if b[0] in BIOMES] or [("barren_plains", 1.0)]
        ordered = sorted(shares, key=lambda b: min(_ELEVATION_ORDER.get(f, 2) for f in BIOMES[b[0]].features))
        dirs = _fibonacci(1500)
        t = np.sort(shape.evaluate(body_to_map(dirs), self.params, self.airless, 5).t)
        cum, thresholds = 0.0, []
        total = sum(c for _, c in ordered) or 1.0
        for _, c in ordered[:-1]:
            cum += c / total
            thresholds.append(float(t[min(len(t) - 1, int(cum * len(t)))]))
        rough = np.array([max([ROUGH_FEATURES.get(f, 0.0) for f in BIOMES[b].features] + [0.0]) for b, _ in ordered])
        return tuple(b for b, _ in ordered), np.array(thresholds), rough

    def biome_index(self, t: np.ndarray) -> np.ndarray:
        _, thr, _ = self._biome_table
        return np.searchsorted(thr, np.asarray(t), side="right")

    def biome_at(self, d) -> str:  # type: ignore[no-untyped-def]
        s = shape.evaluate(body_to_map(np.asarray(d).reshape(1, 3)), self.params, self.airless, 6)
        names, _, _ = self._biome_table
        return names[int(self.biome_index(s.t)[0])]

    def _roughness(self, t: np.ndarray) -> np.ndarray:
        _, _, rough = self._biome_table
        return rough[self.biome_index(t)]

    # Features ----------------------------------------------------------------------------------------------
    def _cells(self, d, radius: float, cell: float, salt: int):  # type: ignore[no-untyped-def]
        """Lattice cells near ``d`` whose hashed point lies on the sphere within ``radius`` m: (directions,
        hashes, cell indices)."""
        a = np.asarray(d, dtype=np.float64).reshape(3)
        a = a / np.linalg.norm(a)
        P = a * self.radius
        lo = np.floor((P - radius) / cell).astype(np.int64) - 1
        hi = np.floor((P + radius) / cell).astype(np.int64) + 1
        rng = [np.arange(lo[i], hi[i] + 1) for i in range(3)]
        if rng[0].size * rng[1].size * rng[2].size > 400_000:
            return np.zeros((0, 3)), np.zeros(0, dtype=np.uint64), np.zeros((0, 3), dtype=np.int64)
        IX, IY, IZ = np.meshgrid(*rng, indexing="ij")
        ix, iy, iz = IX.ravel(), IY.ravel(), IZ.ravel()
        hs = T._hash(ix, iy, iz, (self.seed * 977 + salt) & 0x7FFFFFFF)
        cen = np.stack([ix + T._unit(hs, 0), iy + T._unit(hs, 1), iz + T._unit(hs, 2)], 1) * cell
        rc = np.linalg.norm(cen, axis=1)
        keep = np.abs(rc - self.radius) < cell * 0.5
        dirs = cen[keep] / rc[keep][:, None]
        hs = hs[keep]
        cells = np.stack([ix, iy, iz], 1)[keep]
        near = np.linalg.norm(dirs * self.radius - P, axis=1) < radius
        return dirs[near], hs[near], cells[near]

    def _dry(self, dirs: np.ndarray, min_size: float = 50.0) -> np.ndarray:
        if len(dirs) == 0:
            return np.zeros(0, dtype=bool)
        s = self.sample(dirs, min_size)
        return (s.sea <= 0.0) & (s.glow < 0.35)

    def rocks_near(self, d, radius: float, min_rock: float = 0.0) -> list[T.Rock]:  # type: ignore[no-untyped-def]
        out: list[T.Rock] = []
        for level, (cell, rmin, rmax, base, boost) in enumerate(ROCK_CELLS):
            if rmax < min_rock:
                continue
            dirs, hs, _ = self._cells(d, radius, cell, 5000 + level)
            if len(dirs) == 0:
                continue
            s = self.sample(dirs, 30.0)
            chance = (base + boost * self._roughness(s.t)) * ((s.sea <= 0) & (s.glow < 0.35))
            take = T._unit(hs, 3) < chance
            r = rmin * (rmax / rmin) ** (T._unit(hs, 4) ** 2.2)
            for dd, rr, hh in zip(dirs[take], r[take], hs[take]):
                if rr >= min_rock:
                    out.append(T.Rock((float(dd[0]), float(dd[1]), float(dd[2])), float(rr),
                                      int(hh & np.uint64(0xFFFFFFF))))
        return out

    def deposits_near(self, d, radius: float) -> list[Deposit]:  # type: ignore[no-untyped-def]
        """Resource deposits within ``radius`` m: the world's deposits, more of the abundant ones."""
        if not self.deposits:
            return []
        dirs, hs, cells = self._cells(d, radius, DEPOSIT_CELL, 6100)
        if len(dirs) == 0:
            return []
        richest = max(a for _, a in self.deposits)
        chance = 0.1 + 0.25 * richest
        take = T._unit(hs, 3) < chance
        dirs, hs, cells = dirs[take], hs[take], cells[take]
        dry = self._dry(dirs)
        weights = np.array([0.2 + a for _, a in self.deposits])
        cum = np.cumsum(weights) / weights.sum()
        out = []
        for dd, hh, cc, ok in zip(dirs, hs, cells, dry):
            if not ok:
                continue
            u = float(T._unit(np.array([hh], dtype=np.uint64), 5)[0])
            res, ab = self.deposits[int(np.searchsorted(cum, u, side="right").clip(0, len(cum) - 1))]
            amount = 1 + int(float(T._unit(np.array([hh], dtype=np.uint64), 6)[0]) * (1 + 3 * ab))
            out.append(Deposit(f"{self.key}:d:{cc[0]}:{cc[1]}:{cc[2]}", (float(dd[0]), float(dd[1]), float(dd[2])),
                               res, amount, int(hh & np.uint64(0xFFFFFFF))))
        return out

    def structures_near(self, d, radius: float) -> list[Site]:  # type: ignore[no-untyped-def]
        """Structures within ``radius`` m (about one every 20 km), the kinds this world's type allows."""
        from starbound_remastered.content.structures import STRUCTURE_LIST

        kinds = [s for s in STRUCTURE_LIST if self.planet_type in s.planet_types]
        if not kinds:
            return []
        dirs, hs, cells = self._cells(d, radius, STRUCTURE_CELL, 6200)
        if len(dirs) == 0:
            return []
        take = T._unit(hs, 3) < STRUCTURE_CHANCE
        dirs, hs, cells = dirs[take], hs[take], cells[take]
        dry = self._dry(dirs)
        weights = np.cumsum([k.weight for k in kinds])
        weights /= weights[-1]
        out = []
        for dd, hh, cc, ok in zip(dirs, hs, cells, dry):
            if not ok:
                continue
            arr = np.array([hh], dtype=np.uint64)
            k = kinds[int(np.searchsorted(weights, float(T._unit(arr, 5)[0]), side="right").clip(0, len(kinds) - 1))]
            finding = k.findings[int(float(T._unit(arr, 6)[0]) * len(k.findings)) % len(k.findings)]
            out.append(Site(f"{self.key}:s:{cc[0]}:{cc[1]}:{cc[2]}", (float(dd[0]), float(dd[1]), float(dd[2])),
                            k.id, finding, int(hh & np.uint64(0xFFFFFFF))))
        return out

    def vents_near(self, d, radius: float) -> list[Vent]:  # type: ignore[no-untyped-def]
        """Vents within ``radius`` m, in the biomes that have them."""
        from starbound_remastered.content.biomes import BIOMES

        names, _, _ = self._biome_table
        venting = [i for i, b in enumerate(names) if "vents" in BIOMES[b].features]
        if not venting:
            return []
        dirs, hs, cells = self._cells(d, radius, VENT_CELL, 6300)
        if len(dirs) == 0:
            return []
        take = T._unit(hs, 3) < VENT_CHANCE
        dirs, hs, cells = dirs[take], hs[take], cells[take]
        if len(dirs) == 0:
            return []
        s = self.sample(dirs, 50.0)
        here = np.isin(self.biome_index(s.t), venting) & (s.sea <= 0)
        out = []
        for dd, hh, cc, ok in zip(dirs, hs, cells, here):
            if ok:
                arr = np.array([hh], dtype=np.uint64)
                out.append(Vent(f"{self.key}:v:{cc[0]}:{cc[1]}:{cc[2]}", (float(dd[0]), float(dd[1]), float(dd[2])),
                                9.0 + 14.0 * float(T._unit(arr, 5)[0]), float(T._unit(arr, 6)[0]),
                                int(hh & np.uint64(0xFFFFFFF))))
        return out

    def geology(self, d) -> str:  # type: ignore[no-untyped-def]
        """What a sample of the ground here is: the biome's ground."""
        from starbound_remastered.content.biomes import BIOMES

        s = self.sample(np.asarray(d, dtype=np.float64).reshape(1, 3), 50.0)
        if s.glow[0] > 0.35:
            return "cooled lava"
        if s.ice[0] > 0.5:
            return "ice"
        names, _, _ = self._biome_table
        return BIOMES[names[int(self.biome_index(s.t)[0])]].name.lower()

    # The terrain protocol ----------------------------------------------------------------------------------
    def build_chunk(self, face: int, level: int, i: int, j: int, n: int = CHUNK_QUADS) -> "PlanetChunk":
        size = 2.0 / (2 ** level)
        k = np.arange(-1, n + 2, dtype=np.float64) / n
        u = -1.0 + size * (i + k)
        v = -1.0 + size * (j + k)
        U, V = np.meshgrid(u, v, indexing="ij")
        dirs = T.cube_dirs(face, U, V)
        spacing = self.chunk_spacing(level, n)
        s = self.grid_sample(dirs, spacing)
        m = n + 3
        h = s.height.reshape(m, m)
        if self.has_sea:  # drawn at the water's surface (the ship floats on it; the walker wades below it)
            h = np.maximum(h, 0.0)
        pos = dirs * (self.radius + h)[..., None]
        du = pos[2:, 1:-1] - pos[:-2, 1:-1]
        dv = pos[1:-1, 2:] - pos[1:-1, :-2]
        nrm = np.cross(du, dv)
        nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
        inner = pos[1:-1, 1:-1]
        mid = inner[n // 2, n // 2]
        rel = inner - mid

        def cut(a: np.ndarray) -> np.ndarray:
            return a.reshape(m, m, *a.shape[1:])[1:-1, 1:-1]

        return PlanetChunk(
            key=(face, level, i, j), centre=(float(mid[0]), float(mid[1]), float(mid[2])), positions=rel, normals=nrm,
            color=cut(s.color), rough=cut(s.rough), glow=cut(s.glow), ice=cut(s.ice), sea=cut(s.sea),
            radius=float(np.linalg.norm(rel, axis=-1).max()), spacing=spacing,
            min_h=float(h[1:-1, 1:-1].min()), max_h=float(h[1:-1, 1:-1].max()))


@dataclass
class PlanetChunk:
    key: tuple[int, int, int, int]
    centre: tuple[float, float, float]
    positions: np.ndarray
    normals: np.ndarray
    color: np.ndarray  # (n+1, n+1, 3)
    rough: np.ndarray
    glow: np.ndarray
    ice: np.ndarray
    sea: np.ndarray  # m of water over the ground
    radius: float
    spacing: float
    min_h: float
    max_h: float


def _fibonacci(n: int) -> np.ndarray:
    i = np.arange(n) + 0.5
    z = 1.0 - 2.0 * i / n
    r = np.sqrt(1.0 - z * z)
    phi = i * math.pi * (3.0 - math.sqrt(5.0))
    return np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=1)


__all__ = ["PlanetSurface", "GroundSample", "Deposit", "Site", "Vent", "PlanetChunk", "body_to_map", "map_to_body",
           "WADE_DEPTH"]
