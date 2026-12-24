"""Station mission boards (SH-011, SH-016).

Each station posts a few missions, regenerated every ``BOARD_PERIOD`` seconds
of game time. They are deterministic for (station, period), so the same board
shows each time you dock. Six kinds:

* **Supply:** bring N units of a resource to the giving station.
* **Courier** (delivery): carry sealed crates (taken into the hold when you
  accept) to another station in range.
* **Survey:** scan a named world from close range (within your scanner's
  range). Paid as soon as the scan completes.
* **Exploration** (SH-016): chart a named point of interest by flying
  within ``CHART_RANGE`` of it. Paid on arrival.
* **Rescue** (SH-016): a ship is stranded at a distress beacon in open
  space. Hold position beside the wreck (within ``RESCUE_RANGE``, nearly at
  rest) for ``RESCUE_SECONDS`` to take the crew aboard, then bring them back
  to the giving station. Some beacons are raider ambushes.
* **Scientific survey** (SH-016): land on a named world and bring
  ``quantity`` surface samples from it back to orbit. Paid at liftoff.

At most ``MAX_ACTIVE`` missions run at once. Abandoning one removes its crates
or crew from the hold. Missions have no deadlines.
"""

from __future__ import annotations

import math

from starbound_remastered.sim.scale import legacy_units, lerp_range
from dataclasses import dataclass, field

from starbound_remastered.content.resources import RESOURCE_LIST, resource
from starbound_remastered.core.rng import rng_for
from starbound_remastered.sim.universe import names

WRECK_CLASSES = ("FREIGHTER", "PROSPECTOR", "SURVEY SHIP", "HAULER", "TUG", "PILGRIM SHIP")
BOARD_PERIOD = 600.0  # seconds of game time between new boards
MAX_ACTIVE = 3
COURIER_ITEM = "courier_crate"
CREW_ITEM = "rescued_crew"
CHART_RANGE = 1.0e7  # m from a point of interest's edge
RESCUE_RANGE = 45.0  # m from the wreck
RESCUE_SPEED = 30.0  # m/s relative: hold nearly still
RESCUE_SECONDS = 2.0
#: How far from the giving station a wreck lies: drawn on the compressed map's scale (rewards are tuned on
#: it), placed at the matching real distance in ``RESCUE_DISTANCE_M``.
RESCUE_DISTANCE = (6000.0, 18000.0)
RESCUE_DISTANCE_M = (2.0e9, 6.0e10)
AMBUSH_CHANCE = 0.35
MISSION_KINDS = ("supply", "courier", "survey", "explore", "rescue", "science")
HISTORY_LIMIT = 50
MAX_TARGET_DISTANCE = 26000.0  # on the compressed map's scale (scale.legacy_units): within the streamed area


@dataclass
class Mission:
    id: str
    kind: str  # one of MISSION_KINDS
    giver_id: str
    giver_name: str
    target_id: str
    target_name: str
    reward: int
    resource: str = ""
    quantity: int = 0
    status: str = "available"  # available | active | done
    civ_id: str = ""  # the civilisation of the giving station, set on acceptance (SH-014)
    target_pos: tuple[float, float] | None = None  # rescue: where the wreck drifts
    progress: float = 0.0  # science: samples brought up; rescue: seconds holding position
    ambush: bool = False  # rescue: raiders wait at the beacon
    sprung: bool = False  # rescue: the ambush has happened
    completed_at: float = 0.0
    @property
    def title(self) -> str:
        if self.kind == "supply":
            return f"SUPPLY {self.quantity} {resource(self.resource).name.upper()}"
        if self.kind == "courier":
            return f"COURIER {self.quantity} CRATES TO {self.target_name.upper()}"
        if self.kind == "explore":
            return f"CHART {self.target_name.upper()}"
        if self.kind == "rescue":
            return f"RESCUE THE {self.target_name.upper()}"
        if self.kind == "science":
            return f"SAMPLES FROM {self.target_name.upper()}"
        return f"SURVEY {self.target_name.upper()}"

    @property
    def description(self) -> str:
        if self.kind == "supply":
            return (f"{self.giver_name} needs {self.quantity} units of {resource(self.resource).name.lower()}. "
                    f"Deliver them here.")
        if self.kind == "courier":
            return (f"Carry {self.quantity} sealed crates ({self.quantity} t) to {self.target_name}. "
                    f"Crates are loaded when you accept.")
        if self.kind == "explore":
            return f"Fly to {self.target_name} and chart it. Paid on arrival."
        if self.kind == "rescue":
            return (f"The {self.target_name} is stranded with {self.quantity} crew aboard. Find its distress beacon, "
                    f"hold position beside the wreck to take them aboard, and bring them back here.")
        if self.kind == "science":
            return (f"Land on {self.target_name} and bring {self.quantity} surface samples back to orbit. "
                    f"Paid when you lift off with them.")
        return f"Fly close to {self.target_name} and scan it. Paid on the spot when the scan completes."

    @property
    def objective(self) -> str:
        """The next step, for the HUD and the journal."""
        if self.kind == "supply":
            return f"DELIVER {self.quantity} {resource(self.resource).name.upper()} TO {self.giver_name.upper()}"
        if self.kind == "courier":
            return f"DELIVER CRATES TO {self.target_name.upper()}"
        if self.kind == "rescue":
            if self.progress >= RESCUE_SECONDS:
                return f"RETURN THE CREW TO {self.giver_name.upper()}"
            return "REACH THE DISTRESS BEACON AND HOLD POSITION"
        if self.kind == "science":
            return f"LAND ON {self.target_name.upper()}: SAMPLES {int(self.progress)}/{self.quantity}"
        if self.kind == "explore":
            return f"FLY TO {self.target_name.upper()}"
        return f"SCAN {self.target_name.upper()}"


@dataclass(frozen=True)
class TargetInfo:
    id: str
    name: str
    distance: float  # metres from the giving station

    @property
    def units(self) -> float:
        """The distance on the compressed map's scale, which the board's rewards and reach are tuned on."""
        return legacy_units(self.distance)


@dataclass
class MissionLog:
    active: list[Mission] = field(default_factory=list)
    taken: set[str] = field(default_factory=set)  # ids accepted from boards (never offered again)
    completed: int = 0
    earned: int = 0
    history: list[Mission] = field(default_factory=list)  # finished missions, newest last (bounded)

    def finish(self, mission: Mission, time: float) -> None:
        mission.status = "done"
        mission.completed_at = time
        self.completed += 1
        self.earned += mission.reward
        self.history.append(mission)
        del self.history[:-HISTORY_LIMIT]


def board_epoch(elapsed: float) -> int:
    return int(elapsed // BOARD_PERIOD)


def generate_board(station_id: str, station_name: str, station_seed: int, kinds: tuple[str, ...],
                   stocked: tuple[str, ...], epoch: int, stations: list[TargetInfo],
                   worlds: list[TargetInfo], pois: list[TargetInfo] | None = None,
                   landable: list[TargetInfo] | None = None,
                   origin: tuple[float, float] = (0.0, 0.0)) -> list[Mission]:
    """The missions a station offers during ``epoch``. ``stations``, ``worlds`` (any planet or moon),
    ``pois`` and ``landable`` (worlds with a solid surface) are possible targets; ``origin`` is where the
    station is (galactic metres), for placing rescue beacons."""
    pois = pois or []
    landable = landable or []
    rng = rng_for(station_seed, 0x3155, epoch)
    others = [s for s in stations if s.id != station_id and s.units <= MAX_TARGET_DISTANCE]
    reachable_worlds = [w for w in worlds if w.units <= MAX_TARGET_DISTANCE]
    resources = [r for r in RESOURCE_LIST if r.category in stocked and r.base_value <= 60] or list(RESOURCE_LIST[:3])
    missions: list[Mission] = []
    for index in range(rng.randint(3, 4)):
        kind = rng.choice(kinds)
        mission_id = f"{station_id}:m{epoch}:{index}"
        if kind == "courier" and others:
            target = rng.choice(others)
            crates = rng.randint(2, 6)
            reward = round(150 + target.units * 0.12 + crates * 30, -1)
            missions.append(Mission(mission_id, "courier", station_id, station_name, target.id, target.name,
                                    int(reward), COURIER_ITEM, crates))
        elif kind == "explore" and pois:
            target = rng.choice([p for p in pois if p.units <= MAX_TARGET_DISTANCE] or pois)
            reward = round(200 + target.units * 0.06, -1)
            missions.append(Mission(mission_id, "explore", station_id, station_name, target.id, target.name,
                                    int(reward)))
        elif kind == "rescue":
            angle = rng.uniform(0, 2 * math.pi)
            distance = rng.uniform(*RESCUE_DISTANCE)
            metres = lerp_range(distance, *RESCUE_DISTANCE, RESCUE_DISTANCE_M)
            pos = (origin[0] + math.cos(angle) * metres, origin[1] + math.sin(angle) * metres)
            crew = rng.randint(2, 6)
            ship_name = f"{rng.choice(WRECK_CLASSES)} {names.word(rng, 2, 2).upper()}"
            reward = round(300 + distance * 0.05 + crew * 40, -1)
            missions.append(Mission(mission_id, "rescue", station_id, station_name, f"{mission_id}:wreck",
                                    ship_name, int(reward), CREW_ITEM, crew, target_pos=pos,
                                    ambush=rng.random() < AMBUSH_CHANCE))
        elif kind == "science" and landable:
            target = rng.choice([w for w in landable if w.units <= MAX_TARGET_DISTANCE] or landable)
            samples = rng.randint(3, 8)
            reward = round(250 + target.units * 0.06 + samples * 35, -1)
            missions.append(Mission(mission_id, "science", station_id, station_name, target.id, target.name,
                                    int(reward), "", samples))
        elif kind == "survey" and reachable_worlds:
            target = rng.choice(reachable_worlds)
            reward = round(120 + target.units * 0.08, -1)
            missions.append(Mission(mission_id, "survey", station_id, station_name, target.id, target.name,
                                    int(reward)))
        else:
            res = rng.choice(resources)
            quantity = rng.randint(5, 20) if res.base_value < 30 else rng.randint(2, 8)
            reward = round(quantity * res.base_value * 1.6 + 100, -1)
            missions.append(Mission(mission_id, "supply", station_id, station_name, station_id, station_name,
                                    int(reward), res.id, quantity))
    return missions
