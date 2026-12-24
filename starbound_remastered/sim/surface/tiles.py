"""Surface tile types and their gameplay properties."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

TILE_SIZE = 8  # world pixels per surface tile


class Tile(IntEnum):
    GROUND = 0
    GROUND_ALT = 1
    ROCK = 2  # cliffs, boulders: impassable
    DEEP_WATER = 3  # impassable
    SHALLOW_WATER = 4  # slow
    LAVA = 5  # passable but burns
    ICE = 6  # slippery
    VEGETATION = 7
    CRYSTAL = 8
    VENT = 9  # erupts periodically
    DUNE = 10  # slow
    CRATER = 11
    BOUNDARY = 12  # edge of the landing zone: impassable
    PAD = 13  # the landing pad around the ship


@dataclass(frozen=True)
class TileInfo:
    passable: bool = True
    speed: float = 1.0  # movement speed multiplier
    friction: float = 10.0  # how quickly the explorer stops (lower = slides)
    damage: float = 0.0  # suit damage per second while standing on it


TILE_INFO: dict[Tile, TileInfo] = {
    Tile.GROUND: TileInfo(),
    Tile.GROUND_ALT: TileInfo(),
    Tile.ROCK: TileInfo(passable=False),
    Tile.DEEP_WATER: TileInfo(passable=False),
    Tile.SHALLOW_WATER: TileInfo(speed=0.55),
    Tile.LAVA: TileInfo(speed=0.7, damage=30.0),
    Tile.ICE: TileInfo(speed=1.1, friction=1.2),
    Tile.VEGETATION: TileInfo(speed=0.85),
    Tile.CRYSTAL: TileInfo(speed=0.9),
    Tile.VENT: TileInfo(speed=0.9),
    Tile.DUNE: TileInfo(speed=0.7),
    Tile.CRATER: TileInfo(speed=0.9),
    Tile.BOUNDARY: TileInfo(passable=False),
    Tile.PAD: TileInfo(),
}

PASSABLE = bytes(1 if TILE_INFO[Tile(i)].passable else 0 for i in range(len(Tile)))
