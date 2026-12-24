"""Mining sites (the easier rules, 1.9.0): where the asteroid belts' fields and the Vanecroft Mining Company's
depots are, for the course key (``mining_site``, 3 by default), the flight markers and the galaxy map's B.

At real scale a belt is a thin ring astronomical units across and a depot a speck in it, so the game finds
them for the pilot:

* **The galaxy** (:func:`galaxy_sites`): every depot and field of the loaded systems with a belt, nearest the
  ship first, then the depot of each charted system with a belt within ``MINING_SEARCH`` sectors, nearest
  first. Each site carries the route waypoint that sets the course (a jump there if it is far, then the warp).
* **Six axes** (:func:`sol_sites`): the fields of the system the session is in (Sol's main belt, ε Eridani's
  two belts), nearest first. Each field has its depot beside it (``sim.sol.belts.depot_for``), and a warp to a
  field drops out on the depot's side, within docking reach.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from pygame.math import Vector2

from starbound_remastered.sim.navigation import Waypoint, sector_coords_of
from starbound_remastered.sim.universe.starsystem import contents_of

MINING_SEARCH = 12  # sectors round the ship searched for charted systems with a belt


@dataclass(frozen=True)
class Site:
    """A place to mine or sell ore: ``kind`` is ``depot`` (a Vanecroft depot) or ``field`` (a belt's field)."""

    kind: str
    name: str
    system_name: str
    distance: float  # m from the ship when found
    waypoint: Waypoint | None = None  # the galaxy: the course to set
    body_id: str = ""  # six axes: the field's body id (the target to warp to)

    @property
    def label(self) -> str:
        return "VANECROFT DEPOT" if self.kind == "depot" else "ASTEROID FIELD"


def has_belt(system: Any) -> bool:
    """Whether a galaxy star system has an asteroid belt (its contents are generated once and kept)."""
    return bool(contents_of(system).belts)


def charted_belt_systems(nav: Any, here: Vector2, search: int = MINING_SEARCH) -> list:
    """Charted star systems with an asteroid belt (so a Vanecroft depot) within ``search`` sectors of ``here``
    (galactic metres), nearest first."""
    sx, sy = sector_coords_of(here.x, here.y)
    found = []
    for cx, cy in nav.charted:
        if abs(cx - sx) > search or abs(cy - sy) > search:
            continue
        for system in nav.sector(cx, cy).systems:
            if has_belt(system):
                found.append((here.distance_to(system.galactic), system.id, system))
    found.sort(key=lambda f: (f[0], f[1]))
    return [f[2] for f in found]


def galaxy_sites(world: Any, charted: bool = True) -> list[Site]:
    """The mining sites for the galaxy's course key: the loaded systems' depots and fields by distance, then
    (``charted``) the depots of farther charted systems with a belt."""
    ship = world.ship.pos
    t = world.elapsed
    near: list[Site] = []
    loaded: set[str] = set()
    for system in world.nearby_systems():
        contents = contents_of(system)
        if not contents.belts:
            continue
        loaded.add(system.id)
        for depot in contents.depots:
            near.append(Site("depot", depot.name, system.name, ship.distance_to(depot.position(system.pos, t)),
                             world.nav.body_waypoint(system, depot.id, depot.name, "station")))
        for f in contents.fields():
            near.append(Site("field", f.name, system.name, ship.distance_to(f.position(system.pos, t)),
                             world.nav.body_waypoint(system, f.id, f.name, "field")))
    near.sort(key=lambda s: (s.distance, s.waypoint.id if s.waypoint else ""))
    if not charted:
        return near
    here = world.galactic(ship)
    far: list[Site] = []
    for system in charted_belt_systems(world.nav, here):
        if system.id in loaded:
            continue
        for depot in contents_of(system).depots[:1]:
            far.append(Site("depot", depot.name, system.name, here.distance_to(system.galactic),
                            world.nav.body_waypoint(system, depot.id, depot.name, "station")))
    return near + far


def nearest(sites: list[Site], kind: str) -> Site | None:
    return next((s for s in sites if s.kind == kind), None)


def sol_sites(session: Any) -> list[Site]:
    """The asteroid fields of the six-axis system the session is in, nearest the ship first."""
    from starbound_remastered.sim.sol.bodies import BY_ID

    ship = session.ship.pos
    out = []
    for body_id, state in session.snapshot.bodies.items():
        b = BY_ID[body_id]
        if b.field:
            out.append(Site("field", b.name, "", math.dist(state.pos, ship), body_id=body_id))
    out.sort(key=lambda s: (s.distance, s.body_id))
    return out


def next_after(sites: list[Site], current: str) -> int:
    """The index of the site after the one whose waypoint or body id is ``current`` (the first if none is)."""
    for i, s in enumerate(sites):
        if current and current in ((s.waypoint.id if s.waypoint else ""), s.body_id):
            return (i + 1) % len(sites)
    return 0
