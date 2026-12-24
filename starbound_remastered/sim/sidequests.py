"""Side quests: offered by contacts at stations and by hails in flight, run like story chapters.

A :class:`SideQuest` is a :class:`~starbound_remastered.sim.story.StepRunner` over the chapter that
``content/sidequests.py`` generates from the quest's id, so every objective kind the campaign has (goto,
hold, destroy, dock, land, collect, deliver) works the same way here. Its first step is the quest's
procedural cinematic, so the cinematic plays as soon as a quest is received: at once for a hail answered
in flight, or on undocking for one taken at a station (the world is paused while docked).

:class:`SideQuestLog` (``SpaceWorld.sidequests``, saved under ``"sidequests"``):

* :meth:`~SideQuestLog.offers_at` lists a station's contacts and their quests: one to three, regenerated
  every :data:`OFFER_PERIOD` seconds, deterministic for (galaxy, station, period);
* a hail comes in every few minutes of quiet flight (no enemies about, no story fight, room for another
  quest). It waits :data:`HAIL_WAIT` seconds for an answer (the hail key), then the caller gives up;
* up to :data:`MAX_ACTIVE` quests run at once. Abandoning one costs nothing but the reward.

Places are bound when a quest is offered (``targets``: ``giver``, ``site``, ``site2``) and saved with it.
"""

from __future__ import annotations

import math
import zlib
from dataclasses import asdict, dataclass, field
from typing import Any

from pygame.math import Vector2

from starbound_remastered.content import sidequests as content
from starbound_remastered.content.story import Chapter
from starbound_remastered.core.rng import hash_ints, rng_for, string_seed
from starbound_remastered.sim.navigation import Navigation, sector_coords_of
from starbound_remastered.sim.story import ObjectiveChanged, StepRunner, StoryNotice, Transmission
from starbound_remastered.sim.navigation import POI_STANDOFF
from starbound_remastered.sim.scale import legacy_units
from starbound_remastered.sim.universe.generator import SECTOR_SIZE
from starbound_remastered.sim.universe.starsystem import contents_of

SIDE_VERSION = 1
MAX_ACTIVE = 3
OFFER_PERIOD = 900.0  # seconds of game time between new contacts at a station
HAIL_FIRST = (150.0, 300.0)  # seconds of flight before the first hail
HAIL_EVERY = (240.0, 480.0)  # and between hails
HAIL_WAIT = 45.0  # seconds a caller waits for an answer
HAIL_QUIET = 3000.0  # px: no hail with an enemy this close
SITE_RANGE = (0.3, 2.2)  # sectors from the giver where a quest's site is looked for
SITE2_RANGE = 3.0  # sectors: the farthest a second station or world may be
HISTORY_LIMIT = 30
#: Whether contacts hail the player in flight. The test suite turns this off (hails would interrupt the
#: scenes under test); the side-quest tests turn it back on.
HAILS = True


# Events --------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class SideQuestAccepted:
    quest_id: str
    title: str


@dataclass(frozen=True)
class SideQuestCompleted:
    quest_id: str
    title: str
    reward: int


@dataclass(frozen=True)
class HailIncoming:
    quest_id: str
    caller: str


@dataclass(frozen=True)
class HailEnded:
    caller: str


# A quest -------------------------------------------------------------------------------------------------
@dataclass
class SideQuest(StepRunner):
    id: str = ""
    reward: int = 0
    giver_id: str = ""  # the station quests are turned in at
    giver_name: str = ""
    status: str = "offered"  # offered | active | done
    source: str = "station"  # station | hail

    @property
    def definition(self) -> content.SideQuestDef:
        return content.quest(self.id)

    @property
    def title(self) -> str:
        return self.definition.title

    @property
    def current(self) -> Chapter | None:
        return self.definition.chapter if self.status == "active" and self.step < len(self.definition.chapter.steps) \
            else None

    @property
    def running(self) -> bool:
        return self.status == "active"

    def _spawn_salt(self) -> int:
        return zlib.crc32(self.id.encode()) & 0xFFFF

    def _steps_done(self, world: Any, chapter: Chapter) -> None:
        self.status = "done"
        world.credits += self.reward
        world.sidequests.completed += 1
        world.sidequests.earned += self.reward
        self.emit(SideQuestCompleted(self.id, self.title, self.reward))

    def to_dict(self) -> dict:
        data = asdict(self)
        data.pop("events")
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "SideQuest":
        fields = {k: v for k, v in data.items() if k in cls.__dataclass_fields__ and k != "events"}
        quest = cls(**fields)
        quest.wave_spawned, quest.wave_ids = False, []  # enemies are not saved
        return quest


# The log -------------------------------------------------------------------------------------------------
@dataclass
class SideQuestLog:
    active: list[SideQuest] = field(default_factory=list)
    taken: list[str] = field(default_factory=list)  # ids accepted or declined: never offered again
    history: list[dict] = field(default_factory=list)  # finished: {"id", "title", "reward"}, newest last
    completed: int = 0
    earned: int = 0
    hail: SideQuest | None = None  # a caller waiting for an answer
    hail_left: float = 0.0
    hail_timer: float = -1.0  # seconds until the next hail (-1: not yet scheduled)
    events: list = field(default_factory=list)  # pending events (not saved)

    # Offers --------------------------------------------------------------------------------------------
    def offers_at(self, world: Any, system: Any, station: Any) -> list[SideQuest]:
        """The quests a station's contacts offer this period (not ones already taken or declined)."""
        epoch = int(world.elapsed // OFFER_PERIOD)
        rng = rng_for(world.seed, string_seed(station.id), epoch, 0x51DE)
        out = []
        for index in range(rng.randint(1, 3)):
            kind = rng.choice(content.KINDS)
            quest_id = content.make_id(kind, hash_ints(world.seed, string_seed(station.id), epoch, index))
            if quest_id in self.taken or any(q.id == quest_id for q in self.active):
                continue
            giver = world.nav.body_waypoint(system, station.id, station.name, "station")
            quest = bind(world, quest_id, giver, Vector2(system.galactic), "station")
            if quest is not None:
                out.append(quest)
        return out

    def can_accept(self) -> str:
        """Why another quest can't be taken now (empty if it can)."""
        if len(self.active) >= MAX_ACTIVE:
            return f"YOU ALREADY HAVE {MAX_ACTIVE} SIDE QUESTS"
        return ""

    def accept(self, world: Any, quest: SideQuest) -> None:
        reason = self.can_accept()
        if reason:
            raise ValueError(reason)
        if quest.id in self.taken:
            raise ValueError("ALREADY TAKEN")
        quest.status = "active"
        quest.step, quest.step_began, quest.progress = 0, False, 0.0
        self.active.append(quest)
        self.taken.append(quest.id)
        del self.taken[:-200]
        self.events.append(SideQuestAccepted(quest.id, quest.title))

    def abandon(self, world: Any, quest: SideQuest) -> None:
        if quest not in self.active:
            return
        self.active.remove(quest)
        for role in ("site", "site2", "giver"):
            wp = quest.waypoint(role)
            if wp is not None and world.nav.route and world.nav.route[0].id == wp.id:
                world.nav.route.pop(0)
                break

    # Hails ---------------------------------------------------------------------------------------------
    def answer_hail(self, world: Any) -> SideQuest | None:
        """Accept the waiting hail's quest (its cinematic follows). ``None`` if no one is calling."""
        quest = self.hail
        if quest is None:
            return None
        self.hail = None
        self.accept(world, quest)
        return quest

    def decline_hail(self) -> None:
        if self.hail is not None:
            self.taken.append(self.hail.id)
            self.events.append(HailEnded(self.hail.definition.giver.name))
            self.hail = None

    def _hail_quiet(self, world: Any) -> bool:
        if self.can_accept() or world.warp.in_warp or world.jump_charge is not None:
            return False
        ship = world.ship.pos
        if any(ship.distance_to(e.pos) < HAIL_QUIET for e in world.combat.enemies):
            return False
        step = world.story.current_step if world.story.enabled else None
        return step is None or step.kind not in ("destroy", "hold", "cutscene")

    def _make_hail(self, world: Any) -> SideQuest | None:
        found = nearest_station(world, world.galactic(world.ship.pos))
        if found is None:
            return None
        system, station = found
        n = len(self.taken) + self.completed
        rng = rng_for(world.seed, int(world.elapsed), n, 0x4A11)
        kind = rng.choice(content.KINDS)
        quest_id = content.make_id(kind, hash_ints(world.seed, int(world.elapsed), n, 0x4A11))
        if quest_id in self.taken:
            return None
        giver = world.nav.body_waypoint(system, station.id, station.name, "station")
        return bind(world, quest_id, giver, world.galactic(world.ship.pos), "hail")

    # Running -------------------------------------------------------------------------------------------
    def step_world(self, world: Any, dt: float, kills: list[str]) -> None:
        for quest in list(self.active):
            quest.run_steps(world, dt, kills)
            self.events += quest.drain()
        self._retire_done()
        if self.hail is not None:
            self.hail_left -= dt
            if self.hail_left <= 0:
                self.decline_hail()
            return
        if not HAILS:
            return
        if self.hail_timer < 0:
            self.hail_timer = rng_for(world.seed, 0x4A12).uniform(*HAIL_FIRST)
        self.hail_timer -= dt
        if self.hail_timer > 0 or not self._hail_quiet(world):
            return
        self.hail_timer = rng_for(world.seed, int(world.elapsed), 0x4A13).uniform(*HAIL_EVERY)
        quest = self._make_hail(world)
        if quest is not None:
            self.hail, self.hail_left = quest, HAIL_WAIT
            self.events.append(HailIncoming(quest.id, quest.definition.giver.name))

    def notify(self, world: Any, what: str, target_id: str) -> None:
        for quest in list(self.active):
            quest.notify(world, what, target_id)
            self.events += quest.drain()
        self._retire_done()

    def _retire_done(self) -> None:
        for quest in [q for q in self.active if q.status == "done"]:
            self.active.remove(quest)
            self.history.append({"id": quest.id, "title": quest.title, "reward": quest.reward})
            del self.history[:-HISTORY_LIMIT]

    def drain(self) -> list:
        out, self.events = self.events, []
        return out

    # Queries -------------------------------------------------------------------------------------------
    def objectives(self, world: Any) -> list[tuple[SideQuest, str]]:
        return [(q, q.objective(world)) for q in self.active if q.objective(world)]

    # Saving --------------------------------------------------------------------------------------------
    def to_dict(self) -> dict:
        return {"version": SIDE_VERSION, "active": [q.to_dict() for q in self.active], "taken": list(self.taken),
                "history": list(self.history), "completed": self.completed, "earned": self.earned,
                "hail_timer": self.hail_timer}

    @classmethod
    def from_dict(cls, data: dict | None) -> "SideQuestLog":
        if not data:
            return cls()
        log = cls(taken=list(data.get("taken", [])), history=list(data.get("history", [])),
                  completed=int(data.get("completed", 0)), earned=int(data.get("earned", 0)),
                  hail_timer=float(data.get("hail_timer", -1.0)))
        for raw in data.get("active", []):
            try:
                content.quest(raw.get("id", ""))
            except KeyError:
                continue  # from a newer or older generator: drop it rather than fail the load
            log.active.append(SideQuest.from_dict(raw))
        return log


# Places --------------------------------------------------------------------------------------------------
def bind(world: Any, quest_id: str, giver: Any, origin: Vector2, source: str) -> SideQuest | None:
    """A quest offer with its places found in this galaxy: ``None`` if the galaxy has nowhere fitting.
    ``origin`` and the places are galactic (absolute) metres."""
    definition = content.quest(quest_id)
    quest = SideQuest(id=quest_id, giver_id=giver.id, giver_name=giver.name, source=source)
    quest.targets["giver"] = asdict(giver)
    rng = rng_for(string_seed(quest_id), world.seed)
    far = 0.0
    if definition.site_kinds:
        site = _find_site(world, origin, definition.site_kinds, rng)
        quest.targets["site"] = asdict(site)
        far = max(far, origin.distance_to(Vector2(site.x, site.y)))
    if definition.site2_kind:
        site2 = _find_place(world, origin, definition.site2_kind, {giver.id}, rng)
        if site2 is None:
            return None
        quest.targets["site2"] = asdict(site2)
        far = max(far, origin.distance_to(Vector2(site2.x, site2.y)))
    story_bonus = 30 * min(getattr(world.story, "chapter", 0), 40)
    quest.reward = int(round(definition.base_reward + legacy_units(far) * 0.06 + definition.amount * 25 + story_bonus, -1))
    return quest


def _find_site(world: Any, origin: Vector2, kinds: tuple[str, ...], rng: Any) -> Any:
    lo, hi = SITE_RANGE
    candidates = []
    for sector in _sectors_around(world, origin, hi):
        for poi in sector.pois:
            d = origin.distance_to(poi.pos) / SECTOR_SIZE
            if poi.kind in kinds and lo <= d <= hi:
                candidates.append(poi)
    if candidates and kinds != ("point",):
        candidates.sort(key=lambda p: p.id)
        poi = rng.choice(candidates)
        from starbound_remastered.sim.navigation import Waypoint

        return Waypoint(poi.id, poi.name, "poi", poi.pos.x, poi.pos.y, poi.radius + POI_STANDOFF)
    angle = rng.uniform(0, 2 * math.pi)
    distance = rng.uniform(0.6, 1.5) * SECTOR_SIZE
    x, y = origin.x + math.cos(angle) * distance, origin.y + math.sin(angle) * distance
    return Navigation.point_waypoint(x, y, rng.choice(("MARKED COORDINATES", "RENDEZVOUS POINT",
                                                       "CONTACT'S COORDINATES")))


def _find_place(world: Any, origin: Vector2, kind: str, exclude: set, rng: Any) -> Any:
    """The nearest few stations (or landable worlds) within reach, one picked at random."""
    found = []
    for sector in _sectors_around(world, origin, SITE2_RANGE):
        for system in sector.systems:
            d = origin.distance_to(system.pos)
            if d > SITE2_RANGE * SECTOR_SIZE:
                continue
            contents = contents_of(system)
            if kind == "station":
                for station in contents.civil_stations:
                    if station.id not in exclude:
                        found.append((d, world.nav.body_waypoint(system, station.id, station.name, "station")))
            else:
                for planet in contents.planets:
                    if planet.profile is not None and planet.profile.landable and planet.id not in exclude:
                        found.append((d, world.nav.body_waypoint(system, planet.id, planet.name, "world")))
    if not found:
        return None
    found.sort(key=lambda item: (item[0], item[1].id))
    return rng.choice(found[:4])[1]


def _sectors_around(world: Any, origin: Vector2, radius_sectors: float) -> list:
    sx, sy = sector_coords_of(origin.x, origin.y)
    reach = math.ceil(radius_sectors)
    return [world.nav.sector(x, y) for y in range(sy - reach, sy + reach + 1) for x in range(sx - reach, sx + reach + 1)]


def nearest_station(world: Any, pos: Vector2) -> tuple[Any, Any] | None:
    best = None
    for sector in _sectors_around(world, pos, 1.5):
        for system in sector.systems:
            stations = contents_of(system).civil_stations
            if stations:
                d = pos.distance_to(system.pos)
                if best is None or d < best[0]:
                    best = (d, system, stations[0])
    return None if best is None else (best[1], best[2])


__all__ = ["HailEnded", "HailIncoming", "MAX_ACTIVE", "ObjectiveChanged", "SideQuest", "SideQuestAccepted",
           "SideQuestCompleted", "SideQuestLog", "StoryNotice", "Transmission", "bind", "nearest_station"]
