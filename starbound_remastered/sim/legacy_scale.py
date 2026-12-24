"""Upgrading world snapshots made at the compressed scale (game versions before the Lunar Frontier update).

Old snapshots hold positions in the compressed map's units: a sector was 6,144 units across. Galaxy-scale
places (waypoints, the story's and side quests' sites, rescue beacons, markets) keep their place in the
galaxy: they scale with the sector, so every system, sector and territory reference still points at the
same thing (``scale.SECTOR_SCALE`` metres per old unit).

The ship cannot be placed so simply: inside a system the old map was compressed far more than between
systems, so its old position no longer means anything. It is moved beside the nearest station (or, if
none is close, to the edge of the nearest system) with its velocity matched, and the world carries a note
saying so (``SpaceWorld.migration_note``). Nothing else the player owns or has done is changed.

Snapshots are upgraded wherever they come from: save files (``core.saves`` migration 1 -> 2) and the
multiplayer server's stored worlds (``snapshot.restore_world``), so neither path can load an old world
at the wrong scale.
"""

from __future__ import annotations

import copy
from typing import Any

from starbound_remastered.sim.scale import SECTOR_SCALE

#: Snapshots at real scale carry ``"scale": SCALE_VERSION``; older ones have no ``scale`` key.
SCALE_VERSION = 2
RELOCATION_NOTE = ("NAVIGATION RECALIBRATED FOR THE REAL-SCALE GALAXY: YOUR SHIP HAS BEEN MOVED BESIDE THE "
                   "NEAREST STATION. CARGO, CREDITS, MISSIONS AND DISCOVERIES ARE UNCHANGED.")


def is_legacy(data: dict[str, Any]) -> bool:
    return "scale" not in data


def upgrade(data: dict[str, Any]) -> dict[str, Any]:
    """A real-scale copy of a compressed-scale snapshot (the input is not changed)."""
    if not is_legacy(data):
        return data
    out = copy.deepcopy(data)
    galaxy = _galaxy(int(out["seed"]), int(out.get("galaxy", 0)))
    ship = out["ship"]
    x, y = (float(v) for v in ship.pop("pos"))
    from starbound_remastered.sim.frames import GalacticPosition

    ship["at"] = GalacticPosition.from_absolute(x * SECTOR_SCALE, y * SECTOR_SCALE).to_json()
    ship["vel"] = [0.0, 0.0]
    missions = out.get("missions", {})
    for group in ("active", "history"):
        for mission in missions.get(group, []):
            if mission.get("target_pos") is not None:
                mission["target_pos"] = [float(v) * SECTOR_SCALE for v in mission["target_pos"]]
    navigation = out.get("navigation", {})
    navigation["route"] = [_place(raw, galaxy) for raw in navigation.get("route", [])]
    story = out.get("story")
    if isinstance(story, dict):
        story["targets"] = {role: _place(raw, galaxy) for role, raw in story.get("targets", {}).items()}
    quests = out.get("sidequests")
    if isinstance(quests, dict):
        for quest in quests.get("active", []):
            if isinstance(quest.get("targets"), dict):
                quest["targets"] = {role: _place(raw, galaxy) for role, raw in quest["targets"].items()}
    for market in out.get("markets", []):
        market["position"] = [float(v) * SECTOR_SCALE for v in market["position"]]
    out["scale"] = SCALE_VERSION
    out["relocate"] = True
    return out


def _galaxy(seed: int, index: int):  # type: ignore[no-untyped-def]
    from starbound_remastered.sim.universe import Universe

    return Universe(seed).galaxy(index)


def _place(raw: Any, galaxy) -> Any:  # type: ignore[no-untyped-def]
    """A stored place (a waypoint's fields, or a civilisation contact point) at real scale."""
    if not isinstance(raw, dict) or "x" not in raw or "y" not in raw:
        return raw
    place = dict(raw)
    place["x"] = float(raw["x"]) * SECTOR_SCALE
    place["y"] = float(raw["y"]) * SECTOR_SCALE
    if "standoff" in raw:
        place["standoff"] = standoff_for(place, galaxy)
    if place.get("kind") == "point" and str(place.get("id", "")).startswith("point:"):
        place["id"] = f"point:{place['x']:.0f}:{place['y']:.0f}"
    return place


def standoff_for(place: dict[str, Any], galaxy) -> float:  # type: ignore[no-untyped-def]
    """Where a jump towards ``place`` stops short, worked out again at real scale."""
    from starbound_remastered.sim.navigation import POI_STANDOFF, STANDOFF_MARGIN
    from starbound_remastered.sim.universe.starsystem import contents_of

    kind = place.get("kind", "")
    if kind == "point":
        return 0.0
    sector = _sector_of_id(str(place.get("system_id") or place.get("id", "")), galaxy)
    if sector is None:
        return STANDOFF_MARGIN if kind != "poi" else POI_STANDOFF
    if kind == "poi":
        for poi in sector.pois:
            if poi.id == place.get("id"):
                return poi.radius + POI_STANDOFF
        return POI_STANDOFF
    for system in sector.systems:
        if system.id == place.get("system_id") or system.id == place.get("id"):
            return contents_of(system).extent + system.star.radius + STANDOFF_MARGIN
    return STANDOFF_MARGIN


def _sector_of_id(object_id: str, galaxy):  # type: ignore[no-untyped-def]
    """The generated sector an id like ``g0:12:-4:s1`` (or a body inside it) belongs to."""
    from starbound_remastered.sim.universe import generate_sector

    parts = object_id.split(":")
    if len(parts) < 3 or not parts[0].startswith("g"):
        return None
    try:
        sx, sy = int(parts[1]), int(parts[2])
    except ValueError:
        return None
    return generate_sector(galaxy, sx, sy)
