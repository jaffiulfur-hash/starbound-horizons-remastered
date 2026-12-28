"""World snapshots (SH-019): a :class:`SpaceWorld` to plain JSON-ready data and back.

The universe is regenerated from its seed, so a snapshot holds only what the
player has changed. The ``"world"`` dictionary has these keys:

* ``scale``: 2 for real-scale snapshots (older ones are upgraded by ``sim.legacy_scale``)
* ``seed``, ``galaxy``, ``elapsed``, ``steps``, ``collisions``
* ``ship``: exact galactic position (``at``: cell and offset), velocity, heading, fitted equipment, cargo
* every other position (waypoints, sites, beacons, markets) is galactic metres
* ``systems``: gauge levels, the reserve tank, repair progress, refinery switch
* ``laser``: heat; ``upgrades``: tiers; ``credits``
* ``missions``: active, taken, completed, earned, history
* ``discoveries`` and ``regions``: surveyed surface sites and region changes
* ``mining``: what was mined, destroyed and damaged
* ``diplomacy``: reputation, contacts, comprehension, recent greetings, ore taken
* ``journal`` and ``navigation``: their own dictionary forms (SH-016, SH-017)
* ``milestones``: the goals reached, hostiles destroyed and the ship's paint (optional)
* ``frontier``: the Lunar Frontier's campaign and base (optional; none before 1.15.0 or for a pilot who hasn't joined)
* ``markets``: every market the player has visited, with stock levels
* ``sol``: the flight in the real Solar System when the ship is there (``SolSession.to_dict``: TT time,
  heliocentric position and velocity, orientation, spin, flight computer, target, landing), ``sol_offset``
  (the Sol clock against ``elapsed``) and ``sol_course``. Optional: a snapshot without them is a ship in
  the galaxy that has not been to Sol yet. The planar ``ship`` is where the ship jumped out.

The game saves anywhere (the easier rules, 1.9.0); what is in motion is settled first (``_ship_state``):

* In warp (the galaxy's, or Sol's warp trip): the ship is saved where it drops out, as if it had arrived.
* In cruise: where it is, back in normal space with the speed it engaged at (as dropping out leaves it).
* On an interstellar voyage: at the destination system's arrival point.

Some things are deliberately not stored:
* Fights: the hostiles are not saved (a load starts clear of them).
* A charging jump or drive: it is dropped (its fuel is spent only when it goes).
* Floating rock fragments: they are transient debris.

:func:`restore_world` raises :class:`SnapshotError` on missing or malformed
data, so a damaged save is reported, never half-loaded.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import Any

from pygame.math import Vector2

from starbound_remastered.content.stations import STATION_KINDS
from starbound_remastered.sim.rigs import RigLog
from starbound_remastered.sim import legacy_scale
from starbound_remastered.sim.economy import MarketEntry, StationMarket
from starbound_remastered.sim.frames import FloatingOrigin, GalacticPosition
from starbound_remastered.sim.journal import Journal
from starbound_remastered.sim.milestones import MilestoneLog
from starbound_remastered.sim.sol.frontier import Frontier
from starbound_remastered.sim.missions import Mission, MissionLog
from starbound_remastered.sim.navigation import Navigation
from starbound_remastered.sim.sidequests import SideQuestLog
from starbound_remastered.sim.story import StoryState

GAUGES = ("fuel", "energy", "hull", "shield", "oxygen")


class SnapshotError(ValueError):
    """The snapshot is missing data or holds something impossible."""


def _vec(v: Vector2) -> list[float]:
    return [float(v.x), float(v.y)]


def _mission(m: Mission) -> dict[str, Any]:
    data = asdict(m)
    data["target_pos"] = list(m.target_pos) if m.target_pos is not None else None
    return data


def _mission_from(data: dict[str, Any]) -> Mission:
    data = dict(data)
    if data.get("target_pos") is not None:
        data["target_pos"] = (float(data["target_pos"][0]), float(data["target_pos"][1]))
    return Mission(**data)


def _ship_state(world) -> tuple[GalacticPosition, Vector2]:  # type: ignore[no-untyped-def]
    """The planar ship's galactic position and velocity to save: a warp in progress settled at its drop-out
    point, a cruise dropped back to normal-space speed."""
    from starbound_remastered.sim import gravity, warp

    ship = world.ship
    if world.warp.active:  # spooling too: the fuel is already spent
        end, end_vel = warp.arrival(world)
        return world.origin.to_galactic((end.x, end.y, 0.0)), end_vel
    if world.cruise.folded:
        frame_vel = gravity.local_frame(world, ship.pos, ship.frame_id, ship.vel)[2]
        return world.ship_galactic, world.cruise.entry_vel + frame_vel
    return world.ship_galactic, Vector2(ship.vel)


def capture_world(world) -> dict[str, Any]:  # type: ignore[no-untyped-def]
    """Everything needed to rebuild ``world`` (plain dicts, lists, strings and numbers)."""
    ship, systems = world.ship, world.systems
    at, vel = _ship_state(world)
    return {
        "scale": legacy_scale.SCALE_VERSION,
        "seed": world.seed,
        "galaxy": world.galaxy_index,
        "elapsed": world.elapsed,
        "steps": world.steps,
        "collisions": world.collisions,
        "ship": {"at": at.to_json(), "vel": _vec(vel), "angle": ship.angle,
                 "loadout": list(ship.loadout.slots), "cargo": dict(ship.cargo.items)},
        "systems": {"levels": {name: getattr(systems, name).value for name in GAUGES},
                    "reserve_fuel": systems.reserve_fuel, "refinery_enabled": systems.refinery_enabled,
                    "repair_timer": systems.repair_timer, "suffocation": systems.suffocation},
        "laser": {"heat": world.laser.heat, "overheated": world.laser.overheated},
        "upgrades": dict(world.upgrades.tiers),
        "credits": world.credits,
        "missions": {"active": [_mission(m) for m in world.missions.active],
                     "taken": sorted(world.missions.taken), "completed": world.missions.completed,
                     "earned": world.missions.earned, "history": [_mission(m) for m in world.missions.history]},
        "discoveries": [asdict(d) for d in world.discoveries.values()],
        "regions": {rid: {"collected": sorted(c.collected), "discovered": sorted(c.discovered)}
                    for rid, c in world.region_changes.items()},
        "mining": {"mined": dict(world.mining.mined), "destroyed": sorted(world.mining.destroyed),
                   "damage": dict(world.mining.damage), "fragments_made": world.mining.fragments_made,
                   "cut": world.mining.cut},
        "diplomacy": {"reputation": dict(world.diplomacy.reputation),
                      "contacted": sorted(world.diplomacy.contacted),
                      "comprehension": dict(world.diplomacy.comprehension),
                      "last_greeting": dict(world.diplomacy.last_greeting),
                      "mined_in": dict(world.diplomacy.mined_in)},
        "journal": world.journal.to_dict(),
        "navigation": world.nav.to_dict(),
        "story": world.story.to_dict(),
        "sidequests": world.sidequests.to_dict(),
        "rigs": world.rigs.to_dict(),
        "milestones": world.milestones.to_dict(),
        "frontier": world.frontier.to_dict(),
        "markets": [{"station": m.station_id, "seed": m.seed, "kind": m.kind.id, "position": _vec(m.position),
                     "entries": {i: [e.stock, e.updated] for i, e in m.entries.items()}}
                    for m in world.economy.markets.values()],
        "sol": world.sol.save_dict() if world.sol is not None else None,
        "sol_offset": world.sol_offset,
        "sol_history": world.sol_history,
        "sol_course": world.sol_course,
        "planetfall": world.planetfall.to_dict() if world.planetfall is not None else None,  # type: ignore[attr-defined]
        "planet_prints": list(world.planet_prints),
        "planet_landings": list(world.planet_landings),
    }


def _restore_planetfall(world, pf_data: dict, sol_data: dict) -> None:  # type: ignore[no-untyped-def]
    """A save made during planetfall: the six-axis system is built again around the world (it is the galaxy's
    own, from its seed) before the session is read. If the world can't be found, the ship is back in the
    galaxy where planetfall began."""
    from starbound_remastered.sim.planet import planetfall
    from starbound_remastered.sim.sol.session import SolSession

    try:
        pf = planetfall.Planetfall.from_dict(pf_data)
        reg = planetfall.register(world, pf.world_id)
        if reg is None:
            raise ValueError(f"planetfall world {pf.world_id!r} not found")
        pf.system_id = reg[0]
        session = SolSession.from_dict(sol_data)
        if session.system != pf.system_id:
            raise ValueError("planetfall session in another system")
    except (KeyError, TypeError, ValueError) as error:
        # The rest of the save is good: keep it, with the ship where planetfall began (and say so).
        import logging

        logging.getLogger(__name__).warning("Planetfall not restored: %s", error)
        world.migration_note = "THE DESCENT COULDN'T BE RESTORED - BACK IN ORBIT WHERE IT BEGAN"
        return
    session.region = world.changes_for(f"{pf.world_id}:planet")
    world.sol = session
    world.planetfall = pf
    planetfall.attach_expedition(world, session)


def restore_world(data: dict[str, Any]):  # type: ignore[no-untyped-def]
    """Rebuild a world from :func:`capture_world` output. Raises :class:`SnapshotError` if it can't."""
    from starbound_remastered.sim.world import Discovery, RegionChanges, SpaceWorld

    try:
        data = legacy_scale.upgrade(data)
        world = SpaceWorld(seed=int(data["seed"]), galaxy_index=int(data["galaxy"]), place_ship=False,
                           starter_kit=False)
        world.elapsed = float(data["elapsed"])
        world.steps = int(data["steps"])
        world.collisions = int(data["collisions"])

        ship = data["ship"]
        world.origin = FloatingOrigin(GalacticPosition.from_json(ship["at"]))
        world.ship.pos.update(0.0, 0.0)
        world.ship.prev_pos = Vector2(world.ship.pos)
        world.streamer.clear()  # sectors streamed around the home origin are placed afresh
        world.ship.vel.update(*ship["vel"])
        world.ship.angle = world.ship.prev_angle = float(ship["angle"])
        world.ship.loadout.slots = [s if s is None else str(s) for s in ship["loadout"]]
        world.ship.cargo.items.clear()

        world.upgrades.tiers.update({str(k): int(v) for k, v in data["upgrades"].items()})
        world.refit()  # capacities from the equipment and upgrades
        for item_id, count in ship["cargo"].items():
            if int(count) <= 0:
                raise SnapshotError(f"impossible cargo count for {item_id}")
            world.ship.cargo.items[str(item_id)] = int(count)  # as saved, even if over capacity

        systems = data["systems"]
        for name in GAUGES:
            gauge = getattr(world.systems, name)
            gauge.value = max(0.0, min(gauge.capacity, float(systems["levels"][name])))
        world.systems.reserve_fuel = float(systems["reserve_fuel"])
        world.systems.refinery_enabled = bool(systems["refinery_enabled"])
        world.systems.repair_timer = float(systems["repair_timer"])
        world.systems.suffocation = float(systems["suffocation"])
        world.laser.heat = float(data["laser"]["heat"])
        world.laser.overheated = bool(data["laser"]["overheated"])
        world.credits = int(data["credits"])

        missions = data["missions"]
        world.missions = MissionLog([_mission_from(m) for m in missions["active"]], set(missions["taken"]),
                                    int(missions["completed"]), int(missions["earned"]),
                                    [_mission_from(m) for m in missions["history"]])
        world.discoveries = {d["id"]: Discovery(**d) for d in data["discoveries"]}
        world.region_changes = {rid: RegionChanges(set(c["collected"]), set(c["discovered"]))
                                for rid, c in data["regions"].items()}
        mining = data["mining"]
        world.mining.mined = {k: int(v) for k, v in mining["mined"].items()}
        world.mining.destroyed = set(mining["destroyed"])
        world.mining.damage = {k: float(v) for k, v in mining["damage"].items()}
        world.mining.fragments_made = int(mining["fragments_made"])
        world.mining.cut = int(mining.get("cut", sum(world.mining.mined.values())))  # older saves: what is known

        dip = data["diplomacy"]
        known = world.civs.by_id
        for key in ("reputation", "comprehension", "last_greeting", "mined_in"):
            if any(civ_id not in known for civ_id in dip[key]):
                raise SnapshotError(f"diplomacy refers to an unknown civilisation ({key})")
        world.diplomacy.reputation = {k: float(v) for k, v in dip["reputation"].items()}
        world.diplomacy.contacted = set(dip["contacted"])
        world.diplomacy.comprehension = {k: float(v) for k, v in dip["comprehension"].items()}
        world.diplomacy.last_greeting = {k: float(v) for k, v in dip["last_greeting"].items()}
        world.diplomacy.mined_in = {k: int(v) for k, v in dip["mined_in"].items()}

        world.journal = Journal.from_dict(data["journal"])
        world.nav = Navigation.from_dict(world.galaxy, data["navigation"])
        world.story = StoryState.from_dict(data.get("story"))  # older saves (and server saves) have none
        world.sidequests = SideQuestLog.from_dict(data.get("sidequests"))
        world.rigs = RigLog.from_dict(data.get("rigs"))  # older saves: none
        world.milestones = MilestoneLog.from_dict(data.get("milestones"))
        world.frontier = Frontier.from_dict(data.get("frontier"))

        world.economy.markets.clear()
        for raw in data["markets"]:
            market = StationMarket(str(raw["station"]), int(raw["seed"]), STATION_KINDS[raw["kind"]],
                                   Vector2(*raw["position"]))
            market.entries = {i: MarketEntry(float(s), float(u)) for i, (s, u) in raw["entries"].items()}
            world.economy.markets[market.station_id] = market

        planetfall_data = data.get("planetfall") if isinstance(data.get("planetfall"), dict) else None
        if data.get("sol") and planetfall_data is None:
            from starbound_remastered.sim.sol.session import SolSession

            world.sol = SolSession.from_dict(data["sol"])
        world.planet_prints = [f for f in data.get("planet_prints", []) if isinstance(f, list)]
        world.planet_landings = [str(b) for b in data.get("planet_landings", [])]
        offset = data.get("sol_offset")
        world.sol_offset = None if offset is None else float(offset)
        history = data.get("sol_history")
        world.sol_history = history if isinstance(history, dict) else {}
        world.sol_course = bool(data.get("sol_course", False))
    except SnapshotError:
        raise
    except (KeyError, TypeError, ValueError, IndexError, AttributeError) as error:
        raise SnapshotError(f"damaged world data: {type(error).__name__}: {error}") from error
    world.streamer.set_focus(world.current_sector)
    world.streamer.process(max_items=9)
    if planetfall_data is not None and data.get("sol"):
        _restore_planetfall(world, planetfall_data, data["sol"])
    if data.get("relocate"):
        world.move_beside_nearest_station()
        world.migration_note = legacy_scale.RELOCATION_NOTE
    world.chart_here()
    world.refresh_frame()
    return world
