"""Procedural planetary surfaces (SH-007).

A landing zone is a bounded tile map built from the world's SH-006 profile:

* **Elevation noise** places the biomes. Thresholds come from quantiles of a
  coarse sample, so each biome covers about its profile share (water lowest,
  ridges and ice highest, the same order the planet art uses).
* **Detail noise and a per-row RNG** turn each biome's terrain features into
  tiles: water, lava, cliffs, dunes, ice, vegetation, crystals, vents, craters.
* A cleared **landing pad** in the centre, a **boundary** ring, and a flood
  fill that marks which tiles can be reached on foot.
* **Structures** and **resource sample nodes** are placed on reachable land.

Generation runs as a Python generator that yields between row bands, so the
landing animation can spread the work over several frames
(:class:`SurfaceBuilder`). The result is a pure function of
``(world seed, region)``.
"""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass, field

from starbound_remastered.content.biomes import BIOMES
from starbound_remastered.content.structures import STRUCTURE_LIST, StructureDef
from starbound_remastered.core.rng import fractal_noise_grid, hash_ints, rng_for
from starbound_remastered.sim.surface.tiles import PASSABLE, TILE_SIZE, Tile
from starbound_remastered.sim.universe.planets import PlanetProfile

MAP_SIZE = 160  # tiles per side
PAD_RADIUS = 3  # cleared tiles around the landing site
REGIONS = 8  # landing regions around a world (chosen by approach direction)
ROW_BAND = 8  # rows generated per yield (~5 ms of work)
_ELEVATION_ORDER = {"water": 0, "reefs": 0, "islands": 1, "flat": 1, "dust": 1, "lava": 1, "vegetation": 2,
                    "dunes": 2, "crystals": 2, "vents": 2, "hills": 2, "craters": 2, "boulders": 2, "canyons": 3,
                    "cliffs": 3, "ice": 3}


@dataclass
class Structure:
    id: str
    kind: str
    x: int  # top-left tile
    y: int
    w: int
    h: int
    finding: str

    @property
    def definition(self) -> StructureDef:
        from starbound_remastered.content.structures import STRUCTURES

        return STRUCTURES[self.kind]

    def centre_px(self) -> tuple[float, float]:
        return ((self.x + self.w / 2) * TILE_SIZE, (self.y + self.h / 2) * TILE_SIZE)


@dataclass
class SampleNode:
    id: str
    resource: str
    amount: int
    x: int  # tile
    y: int

    def centre_px(self) -> tuple[float, float]:
        return ((self.x + 0.5) * TILE_SIZE, (self.y + 0.5) * TILE_SIZE)


@dataclass
class SurfaceMap:
    region_id: str
    size: int
    tiles: bytearray  # Tile values, row-major
    biome: bytearray  # index into ``biome_ids`` per tile
    biome_ids: tuple[str, ...]
    reachable: bytearray = field(default_factory=bytearray)
    structures: list[Structure] = field(default_factory=list)
    nodes: list[SampleNode] = field(default_factory=list)
    vents: list[tuple[int, int]] = field(default_factory=list)

    @property
    def pad(self) -> tuple[int, int]:
        return (self.size // 2, self.size // 2)

    def pad_px(self) -> tuple[float, float]:
        cx, cy = self.pad
        return ((cx + 0.5) * TILE_SIZE, (cy + 0.5) * TILE_SIZE)

    def tile(self, x: int, y: int) -> Tile:
        if not (0 <= x < self.size and 0 <= y < self.size):
            return Tile.BOUNDARY
        return Tile(self.tiles[y * self.size + x])

    def is_reachable(self, x: int, y: int) -> bool:
        return 0 <= x < self.size and 0 <= y < self.size and bool(self.reachable[y * self.size + x])

    def structure_at(self, x: int, y: int) -> Structure | None:
        for s in self.structures:
            if s.x <= x < s.x + s.w and s.y <= y < s.y + s.h:
                return s
        return None


def region_id(world_id: str, region: int) -> str:
    return f"{world_id}:r{region % REGIONS}"


def generate_steps(profile: PlanetProfile, world_seed: int, world_id: str, region: int,
                   size: int = MAP_SIZE) -> Iterator[SurfaceMap | None]:
    """Yield ``None`` between bands of work; the final item is the finished :class:`SurfaceMap`."""
    if not profile.landable:
        raise ValueError("cannot generate a surface for a world without a solid surface")
    rid = region_id(world_id, region)
    seed = hash_ints(world_seed, 0x5E4F, region % REGIONS) & 0xFFFFFFFF
    ordered = sorted(profile.biomes, key=lambda b: min(_ELEVATION_ORDER.get(f, 2) for f in BIOMES[b.biome].features))
    biome_ids = tuple(b.biome for b in ordered)

    # Elevation thresholds from quantiles of a coarse sample.
    scale = 1.0 / 26.0  # elevation features span roughly 26 tiles
    sample = fractal_noise_grid(seed, 0.0, 0.0, 40, 40, size * scale / 40, octaves=4)
    values = sorted(v for row in sample for v in row)
    thresholds: list[float] = []
    cumulative = 0.0
    for share in ordered[:-1]:
        cumulative += share.coverage
        thresholds.append(values[min(len(values) - 1, int(cumulative * len(values)))])
    thresholds.append(2.0)
    yield None

    tiles = bytearray(size * size)
    biome = bytearray(size * size)
    vent_boost = 1.0 + 3.0 * profile.hazard("volcanic_activity")
    for band in range(0, size, ROW_BAND):
        rows = min(ROW_BAND, size - band)
        elev = fractal_noise_grid(seed, 0.0, band * scale, size, rows, scale, octaves=4)
        detail = fractal_noise_grid(seed ^ 0xD37A, 0.0, band * scale * 3, size, rows, scale * 3, octaves=2)
        for j in range(rows):
            y = band + j
            rng = rng_for(seed, 0x7011, y)
            erow, drow = elev[j], detail[j]
            for x in range(size):
                e, d = erow[x], drow[x]
                b = 0
                while e > thresholds[b]:
                    b += 1
                lo = thresholds[b - 1] if b else values[0]
                hi = thresholds[b] if b < len(thresholds) - 1 else values[-1]
                t = (e - lo) / (hi - lo) if hi > lo else 0.5
                roll = rng.random()
                tiles[y * size + x] = _classify(BIOMES[biome_ids[b]].features, biome_ids[b], t, d, roll, vent_boost)
                biome[y * size + x] = b
        yield None

    surface = SurfaceMap(rid, size, tiles, biome, biome_ids)
    _finish_map(surface)
    yield None
    _flood_fill(surface)
    yield None
    rng = rng_for(seed, 0x57C7)
    _place_structures(surface, profile, rng)
    _place_nodes(surface, profile, rng)
    surface.vents = [(i % size, i // size) for i, v in enumerate(surface.tiles) if v == Tile.VENT]
    yield surface


def _classify(features: tuple[str, ...], biome_id: str, t: float, d: float, roll: float, vent_boost: float) -> int:
    """Map one tile's biome position ``t`` (0 low .. 1 high), detail ``d`` and random ``roll`` to a tile."""
    for feature in features:
        if feature == "water":
            if biome_id == "reef_shallows":
                return Tile.VEGETATION if d > 0.66 else Tile.SHALLOW_WATER
            if biome_id == "oasis_basins":
                if t < 0.25:
                    return Tile.SHALLOW_WATER if t > 0.12 else Tile.DEEP_WATER
                continue
            if biome_id == "frozen_sea":
                return Tile.ICE if d > 0.35 else Tile.SHALLOW_WATER
            return Tile.DEEP_WATER if t < 0.8 else Tile.SHALLOW_WATER
        if feature == "islands":
            return Tile.GROUND_ALT if d > 0.56 else Tile.SHALLOW_WATER if d > 0.45 else Tile.DEEP_WATER
        if feature == "lava" and d > 0.55:
            return Tile.LAVA
        if feature in ("cliffs", "canyons") and d > 0.68:
            return Tile.ROCK
        if feature == "craters" and d > 0.7:
            return Tile.CRATER
        if feature == "boulders" and roll < 0.025:
            return Tile.ROCK
        if feature == "vegetation" and d > 0.45:
            return Tile.VEGETATION
        if feature == "ice" and d > 0.42:
            return Tile.ICE
        if feature == "dunes" and d > 0.55:
            return Tile.DUNE
        if feature == "crystals" and roll < 0.02:
            return Tile.CRYSTAL
        if feature == "vents" and roll < 0.004 * vent_boost:
            return Tile.VENT
    if "lava" in features and roll < 0.002 * vent_boost:
        return Tile.VENT
    return Tile.GROUND_ALT if d > 0.52 else Tile.GROUND


def _finish_map(surface: SurfaceMap) -> None:
    size = surface.size
    for i in range(size):
        for x, y in ((i, 0), (i, size - 1), (0, i), (size - 1, i)):
            surface.tiles[y * size + x] = Tile.BOUNDARY
    cx, cy = surface.pad
    for y in range(cy - PAD_RADIUS, cy + PAD_RADIUS + 1):
        for x in range(cx - PAD_RADIUS, cx + PAD_RADIUS + 1):
            if (x - cx) ** 2 + (y - cy) ** 2 <= PAD_RADIUS ** 2 + 1:
                surface.tiles[y * size + x] = Tile.PAD


def _flood_fill(surface: SurfaceMap) -> None:
    size = surface.size
    reach = bytearray(size * size)
    start = surface.pad[1] * size + surface.pad[0]
    reach[start] = 1
    queue = deque([start])
    tiles = surface.tiles
    while queue:
        i = queue.popleft()
        x = i % size
        for n in (i - 1 if x > 0 else -1, i + 1 if x < size - 1 else -1, i - size, i + size):
            if 0 <= n < size * size and not reach[n] and PASSABLE[tiles[n]]:
                reach[n] = 1
                queue.append(n)
    surface.reachable = reach


_LAND = {Tile.GROUND, Tile.GROUND_ALT, Tile.VEGETATION, Tile.DUNE, Tile.CRATER, Tile.ICE, Tile.CRYSTAL}


def _land_candidates(surface: SurfaceMap, min_pad_distance: int) -> list[int]:
    size = surface.size
    cx, cy = surface.pad
    out = []
    for i in range(size * size):
        if surface.reachable[i] and surface.tiles[i] in _LAND:
            x, y = i % size, i // size
            if (x - cx) ** 2 + (y - cy) ** 2 >= min_pad_distance ** 2:
                out.append(i)
    return out


def _place_structures(surface: SurfaceMap, profile: PlanetProfile, rng) -> None:  # type: ignore[no-untyped-def]
    size = surface.size
    candidates = _land_candidates(surface, 14)
    if not candidates:
        return
    allowed = [s for s in STRUCTURE_LIST if profile.planet_type in s.planet_types]
    wanted = rng.randint(2, 4)
    for index in range(wanted * 6):
        if len(surface.structures) >= wanted:
            break
        definition = rng.choices(allowed, weights=[s.weight for s in allowed])[0]
        start = rng.choice(candidates)
        x, y = start % size, start // size
        w, h = definition.size
        footprint = [(x + dx, y + dy) for dy in range(h) for dx in range(w)]
        if not all(surface.is_reachable(fx, fy) and surface.tile(fx, fy) in _LAND for fx, fy in footprint):
            continue
        if any(abs(s.x - x) < 12 and abs(s.y - y) < 12 for s in surface.structures):
            continue  # keep sites apart
        for fx, fy in footprint:
            surface.tiles[fy * size + fx] = Tile.GROUND
        surface.structures.append(Structure(
            id=f"{surface.region_id}:x{len(surface.structures)}", kind=definition.id, x=x, y=y, w=w, h=h,
            finding=rng.choice(definition.findings)))


def _place_nodes(surface: SurfaceMap, profile: PlanetProfile, rng) -> None:  # type: ignore[no-untyped-def]
    if not profile.deposits:
        return
    size = surface.size
    candidates = _land_candidates(surface, 6)
    if not candidates:
        return
    total = round(6 + 10 * sum(d.abundance for d in profile.deposits) / len(profile.deposits))
    resources = [d.resource for d in profile.deposits]
    weights = [d.abundance for d in profile.deposits]
    taken: set[int] = set()
    for _ in range(total * 4):
        if len(surface.nodes) >= total:
            break
        i = rng.choice(candidates)
        x, y = i % size, i // size
        if i in taken or surface.structure_at(x, y) is not None:
            continue
        taken.add(i)
        surface.nodes.append(SampleNode(
            id=f"{surface.region_id}:n{len(surface.nodes)}", resource=rng.choices(resources, weights=weights)[0],
            amount=rng.randint(1, 3), x=x, y=y))


def generate_surface(profile: PlanetProfile, world_seed: int, world_id: str, region: int,
                     size: int = MAP_SIZE) -> SurfaceMap:
    """Generate a surface in one go (tests and tools)."""
    result: SurfaceMap | None = None
    for result in generate_steps(profile, world_seed, world_id, region, size):
        pass
    assert result is not None
    return result


class SurfaceBuilder:
    """Runs :func:`generate_steps` a little at a time within a per-frame time budget."""

    def __init__(self, profile: PlanetProfile, world_seed: int, world_id: str, region: int,
                 size: int = MAP_SIZE) -> None:
        self._steps = generate_steps(profile, world_seed, world_id, region, size)
        self.result: SurfaceMap | None = None
        self.steps_done = 0

    @property
    def done(self) -> bool:
        return self.result is not None

    def advance(self, budget_ms: float = 4.0) -> bool:
        """Do work until the budget runs out or generation finishes; returns ``done``."""
        deadline = time.perf_counter() + budget_ms / 1000.0
        while self.result is None:
            item = next(self._steps)
            self.steps_done += 1
            if item is not None:
                self.result = item
                break
            if time.perf_counter() >= deadline:
                break
        return self.done

    def finish(self) -> SurfaceMap:
        while not self.advance(budget_ms=1000.0):
            pass
        assert self.result is not None
        return self.result
