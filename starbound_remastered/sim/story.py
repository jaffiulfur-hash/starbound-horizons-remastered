"""The story engine: runs the campaign of ``content/story.py`` against the player's world.

:class:`StoryState` is saved with the world. Each chapter is a list of steps, run one at a time:

* ``cutscene`` and ``talk`` emit :class:`CutsceneStarted` / :class:`Transmission` and complete at once (the
  flight scene plays them; a transmission queues behind any playing one);
* ``goto`` completes within arrival range of the target, ``dock`` on docking there, ``land`` on landing
  there, ``hold`` after ``amount`` seconds slow and close to the target (progress pauses, never resets),
  ``destroy`` when every wave has been shot down, ``collect`` with ``amount`` units in the hold,
  ``deliver`` on docking at the target with them (they are handed over), ``contact`` once the target
  civilisation has been contacted, ``wait`` after ``amount`` seconds.

Targets are roles, resolved to real places in this galaxy the first time a chapter needs them, by a
deterministic search outward from the home system (so two players with the same seed get the same
places), and kept in the save. While a step has a place, it is the head of the nav route, so the map, the
jump drive and the autopilot all take the player there.

Docking and landing happen outside the simulation step; the scenes report them with :meth:`notify`.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

from pygame.math import Vector2

from starbound_remastered.content.story import CHAPTERS, Chapter, Step
from starbound_remastered.sim.navigation import ARRIVAL_RANGE, POI_STANDOFF, Navigation, Waypoint
from starbound_remastered.sim.universe.generator import SECTOR_SIZE
from starbound_remastered.sim.universe.starsystem import contents_of

STORY_VERSION = 1
#: Whether new worlds run the campaign. The test suite turns this off (its scenes expect no cutscenes);
#: the story tests turn it back on for their worlds.
AUTO_START = True
HOLD_RANGE = ARRIVAL_RANGE  # m from the target that counts as "holding position"
HOLD_SPEED = 90.0  # m/s relative to the local frame
WAVE_RANGE = 2 * ARRIVAL_RANGE  # m: a destroy step's enemies appear when the ship is this close to the target
SPAWN_DISTANCE = 700.0  # m from the ship
REWARD_STANDING = 5.0

# Where each role is searched for: (kinds, min sectors, max sectors from home).
ROLE_SEARCH: dict[str, tuple[tuple[str, ...], float, float]] = {
    "signal": (("signal", "anomaly", "derelict", "nebula_pocket"), 1.5, 3.5),
    "kestrel": (("derelict", "comet", "asteroid_field"), 2.5, 4.8),
    "haven": (("landable",), 1.5, 4.5),
    "archive": (("anomaly", "signal", "nebula_pocket"), 4.5, 7.5),
    "backup": (("station",), 1.5, 5.0),
    "staging": (("point",), 7.0, 8.0),
    "gate": (("anomaly", "signal", "rogue_planet"), 9.0, 11.5),
    # Beyond the gate (Parts Two to Four): further out, so the story keeps heading outward.
    "lantern": (("signal", "anomaly", "comet"), 10.5, 13.0),
    "colony": (("landable",), 11.0, 14.0),
    "bastion": (("station",), 10.5, 13.5),
    "drift": (("derelict", "comet", "asteroid_field"), 11.5, 14.5),
    "wellspring": (("nebula_pocket", "anomaly"), 13.0, 16.0),
    "picket": (("point",), 11.0, 12.5),
    "hollow": (("anomaly", "rogue_planet", "signal"), 14.0, 17.0),
    "heart": (("anomaly", "rogue_planet", "nebula_pocket", "signal"), 16.0, 19.0),
}
#: Names of the roles that are only a point in open space.
POINT_NAMES = {"staging": "SYNDICATE STAGING POINT", "picket": "CONCORD PICKET LINE"}


# Events --------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Transmission:
    script: str


@dataclass(frozen=True)
class CutsceneStarted:
    cutscene: str
    target: Vector2 | None  # where the cutscene's subject is, when known


@dataclass(frozen=True)
class ObjectiveChanged:
    text: str


@dataclass(frozen=True)
class ChapterStarted:
    number: int
    title: str


@dataclass(frozen=True)
class ChapterCompleted:
    number: int
    title: str
    reward: int


@dataclass(frozen=True)
class StoryNotice:
    text: str


StoryEvent = Transmission | CutsceneStarted | ObjectiveChanged | ChapterStarted | ChapterCompleted | StoryNotice


@dataclass
class StepRunner:
    """Runs the steps of one :class:`Chapter` against the world: the campaign's current chapter
    (:class:`StoryState`) or a side quest (``sim/sidequests.py``). Subclasses say which chapter is running
    (:attr:`current`), whether it has begun (:attr:`started`) and what happens when its last step is done
    (:meth:`_steps_done`)."""

    step: int = 0
    progress: float = 0.0  # hold/wait seconds, or destroy kills
    wave: int = 0
    wave_ids: list[str] = field(default_factory=list)  # enemies of the current wave
    wave_spawned: bool = False
    targets: dict[str, dict] = field(default_factory=dict)  # role -> Waypoint fields (or a civ id)
    step_began: bool = False  # the current step's opening transmission has been sent
    events: list = field(default_factory=list)  # pending StoryEvents (not saved)

    # Subclass hooks ------------------------------------------------------------------------------------------
    @property
    def current(self) -> Chapter | None:
        raise NotImplementedError

    @property
    def started(self) -> bool:  # type: ignore[override]
        return True

    @property
    def running(self) -> bool:
        return True

    def _steps_done(self, world: Any, chapter: Chapter) -> None:
        raise NotImplementedError

    def _spawn_salt(self) -> int:
        return 0

    # Queries -------------------------------------------------------------------------------------------
    @property
    def current_step(self) -> Step | None:
        chapter = self.current
        if chapter is None or not self.started or self.step >= len(chapter.steps):
            return None
        return chapter.steps[self.step]

    def waypoint(self, role: str) -> Waypoint | None:
        raw = self.targets.get(role)
        if raw is None or "civ" in raw:
            return None
        return Waypoint(**raw)

    def target_name(self, role: str, world: Any = None) -> str:
        raw = self.targets.get(role)
        if raw is None:
            return ""
        if "civ" in raw:
            civ = world.civs.by_id.get(raw["civ"]) if world is not None else None
            return civ.species.title() if civ is not None else raw.get("name", "")
        return str(raw.get("name", ""))

    def objective(self, world: Any = None) -> str:
        """The current objective line, with progress (empty between chapters)."""
        step = self.current_step
        if step is None or step.kind in ("talk", "cutscene", "wait"):
            return ""
        text = step.text.replace("{target}", self.target_name(step.target, world) or "the marked location")
        if step.kind == "hold":
            text += f" ({min(step.amount, self.progress):.0f}/{step.amount:.0f} s)"
        elif step.kind == "destroy":
            text += f" (wave {min(self.wave + 1, len(step.waves))}/{len(step.waves)})"
        elif step.kind in ("collect", "deliver") and world is not None:
            have = world.ship.cargo.units(step.resource)
            text += f" ({min(have, int(step.amount))}/{int(step.amount)})"
        return text

    def target_position(self, world: Any, at: float | None = None) -> Vector2 | None:
        """Where the current step wants the player (for the HUD marker; ``at`` as in
        ``SpaceWorld.waypoint_position``)."""
        step = self.current_step
        if step is None or not step.target:
            return None
        wp = self.waypoint(step.target)
        if wp is not None:
            return world.waypoint_position(wp, at)
        raw = self.targets.get(step.target)
        if raw is not None and "civ" in raw:
            return world.local(Vector2(raw["x"], raw["y"]))  # targets are galactic
        return None

    # Running -----------------------------------------------------------------------------------------------
    def emit(self, event: StoryEvent) -> None:
        self.events.append(event)

    def drain(self) -> list[StoryEvent]:
        out, self.events = self.events, []
        return out

    def run_steps(self, world: Any, dt: float, kills: list[str]) -> None:
        """Advance the running chapter's steps; ``kills`` are the enemy ids destroyed since the last call."""
        chapter = self.current
        for _ in range(8):  # instant steps (talk, cutscene) chain within one update
            step = self.current_step
            if step is None or chapter is None:
                return
            if not self.step_began:
                self._begin_step(world, step)
            if not self._check(world, step, dt, kills):
                return
            dt, kills = 0.0, []
            self._complete_step(world, chapter, step)
            if not self.started or self.current is not chapter:
                return

    def notify(self, world: Any, what: str, target_id: str) -> None:
        """Something happened outside the step: ``docked`` at a station or ``landed`` on a world."""
        step = self.current_step
        if step is None or not self.running:
            return
        chapter = self.current
        assert chapter is not None
        wp = self.waypoint(step.target) if step.target else None
        if what == "docked" and step.kind in ("dock", "deliver") and wp is not None and wp.id == target_id:
            if step.kind == "deliver":
                have = world.ship.cargo.units(step.resource)
                need = int(step.amount)
                if have < need:
                    from starbound_remastered.content.resources import resource

                    self.emit(StoryNotice(f"BRING {need - have} MORE {resource(step.resource).name.upper()}"))
                    return
                world.ship.cargo.remove(step.resource, need)
            self._complete_step(world, chapter, step)
        elif what == "landed" and step.kind == "land" and wp is not None and wp.id == target_id:
            self._complete_step(world, chapter, step)

    # Internals ---------------------------------------------------------------------------------------------
    def _begin_step(self, world: Any, step: Step) -> None:
        self.step_began = True
        if step.kind == "cutscene":
            self.emit(CutsceneStarted(step.script, self.target_position_for(world, step.target)))
            return
        if step.script:
            self.emit(Transmission(step.script))
        objective = self.objective(world)
        if objective:
            self.emit(ObjectiveChanged(objective))
        wp = self.waypoint(step.target) if step.target else None
        if wp is not None and step.kind in ("goto", "dock", "land", "hold", "destroy", "deliver", "contact"):
            route = world.nav.route
            if not route or route[0].id != wp.id:
                world.nav.set_destination(wp)
        elif step.target and step.kind == "contact":
            raw = self.targets.get(step.target)
            if raw is not None and "civ" in raw:
                world.nav.set_destination(Navigation.point_waypoint(raw["x"], raw["y"], raw.get("name", "")))

    def target_position_for(self, world: Any, role: str) -> Vector2 | None:
        if not role:
            return None
        wp = self.waypoint(role)
        if wp is not None:
            return Vector2(world.waypoint_position(wp))
        raw = self.targets.get(role)
        return world.local(Vector2(raw["x"], raw["y"])) if raw is not None and "x" in raw else None

    def _complete_step(self, world: Any, chapter: Chapter, step: Step) -> None:
        if step.done:
            self.emit(Transmission(step.done))
        wp = self.waypoint(step.target) if step.target else None
        if wp is not None and world.nav.route and world.nav.route[0].id == wp.id and step.kind != "goto":
            world.nav.route.pop(0)
        self.step += 1
        self.progress, self.wave, self.step_began = 0.0, 0, False
        self.wave_spawned, self.wave_ids = False, []
        if self.step >= len(chapter.steps):
            self._steps_done(world, chapter)

    def _check(self, world: Any, step: Step, dt: float, kills: list[str]) -> bool:
        kind = step.kind
        if kind in ("talk", "cutscene"):
            return True
        if kind == "wait":
            self.progress += dt
            return self.progress >= step.amount
        if kind == "collect":
            return world.ship.cargo.units(step.resource) >= step.amount
        if kind == "contact":
            raw = self.targets.get(step.target)
            return raw is None or raw.get("civ") in world.diplomacy.contacted
        if kind in ("dock", "land", "deliver"):
            return False  # completed by notify()
        pos = self.target_position(world)
        if pos is None:
            return False
        wp = self.waypoint(step.target)
        size = max(0.0, wp.standoff - POI_STANDOFF) if wp is not None and wp.kind == "poi" else 0.0  # its radius
        distance = max(0.0, world.ship.pos.distance_to(pos) - size)
        if kind == "goto":
            return distance <= ARRIVAL_RANGE + 150
        if kind == "hold":
            if step.waves and not self.wave_spawned and distance <= WAVE_RANGE:
                self._spawn_wave(world, step.waves[0])
            if distance <= HOLD_RANGE and world.ship.rel_speed <= HOLD_SPEED:
                self.progress += dt
            return self.progress >= step.amount
        if kind == "destroy":
            return self._fight(world, step, distance, kills)
        return False

    def _fight(self, world: Any, step: Step, distance: float, kills: list[str]) -> bool:
        if self.wave >= len(step.waves):
            return True
        for enemy_id in kills:
            if enemy_id in self.wave_ids:
                self.wave_ids.remove(enemy_id)
                self.progress += 1
        alive = {e.id for e in world.combat.enemies}
        if self.wave_spawned and not self.wave_ids:
            self.wave += 1  # this wave is down
            self.wave_spawned = False
            if self.wave >= len(step.waves):
                return True
            self.emit(StoryNotice("MORE CONTACTS INBOUND"))
            self.emit(ObjectiveChanged(self.objective(world)))
        if self.wave_spawned and not (set(self.wave_ids) & alive):
            self.wave_spawned = False  # they escaped, or a jump cleared them: they come back
        if not self.wave_spawned and distance <= WAVE_RANGE:
            remaining = list(step.waves[self.wave])
            self._spawn_wave(world, tuple(remaining))
        return False

    def _spawn_wave(self, world: Any, classes: tuple[str, ...]) -> None:
        from starbound_remastered.sim.combat import EncounterStarted, make_enemy
        from starbound_remastered.content.hostiles import HOSTILES

        ship = world.ship
        seed = (world.seed * 7919 + self._spawn_salt() * 131 + self.step * 17 + self.wave * 5
                + int(world.elapsed)) & 0xFFFFFFFF
        angle = (seed % 6283) / 1000.0
        out = Vector2(math.cos(angle), math.sin(angle))
        centre = ship.pos + out * SPAWN_DISTANCE
        made = []
        for i, class_id in enumerate(classes):
            pos = centre + Vector2(-out.y, out.x) * (i * 45 - 22 * (len(classes) - 1))
            vel = (ship.pos - pos).normalize() * HOSTILES[class_id].max_speed * 0.6 + ship.vel
            made.append(make_enemy(class_id, pos, vel, seed + i * 977, True, None, i))
        world.combat.enemies += made
        world.combat_events.append(EncounterStarted(tuple(e.cls.name for e in made), True))
        self.wave_ids = [e.id for e in made]
        self.wave_spawned = True


@dataclass
class StoryState(StepRunner):
    """The campaign: which chapter is running, the wait between chapters, and what has been earned."""

    enabled: bool = field(default_factory=lambda: AUTO_START)
    chapter: int = 0  # index into CHAPTERS; len(CHAPTERS) once the campaign is complete
    begun: bool = False  # the current chapter has begun (it waits ``delay`` after the previous one)
    wait: float = 0.0  # seconds until the next chapter opens
    completed: list[int] = field(default_factory=list)  # chapter numbers
    earned: int = 0

    @property
    def started(self) -> bool:  # type: ignore[override]
        return self.begun

    @started.setter
    def started(self, value: bool) -> None:
        self.begun = value

    @property
    def running(self) -> bool:
        return self.enabled

    @property
    def finished(self) -> bool:
        return self.chapter >= len(CHAPTERS)

    @property
    def current(self) -> Chapter | None:
        return None if self.finished else CHAPTERS[self.chapter]

    def _spawn_salt(self) -> int:
        return self.chapter

    # Saving ------------------------------------------------------------------------------------------------
    def to_dict(self) -> dict:
        data = asdict(self)
        data.pop("events")
        data["started"] = data.pop("begun")
        data["version"] = STORY_VERSION
        return data

    @classmethod
    def from_dict(cls, data: dict | None) -> "StoryState":
        if not data:
            return cls()
        data = dict(data)
        if "started" in data:
            data["begun"] = data.pop("started")
        fields = {k: v for k, v in data.items() if k in cls.__dataclass_fields__ and k != "events"}
        state = cls(**fields)
        state.chapter = max(0, min(len(CHAPTERS), int(state.chapter)))
        state.wave_spawned = False  # enemies are not saved: a loaded fight starts its wave again
        state.wave_ids = []
        return state

    def step_world(self, world: Any, dt: float, kills: list[str]) -> None:
        """Advance the story; ``kills`` are the enemy ids destroyed since the last call."""
        if not self.enabled or self.finished:
            return
        chapter = CHAPTERS[self.chapter]
        if not self.started:
            self.wait -= dt
            if self.wait > 0:
                return
            self._begin_chapter(world, chapter)
        self.run_steps(world, dt, kills)

    def skip_chapter_wait(self) -> None:
        if not self.started:
            self.wait = 0.0

    def _begin_chapter(self, world: Any, chapter: Chapter) -> None:
        self.started, self.step, self.progress, self.wave = True, 0, 0.0, 0
        self.step_began, self.wave_spawned, self.wave_ids = False, False, []
        for step in chapter.steps:
            if step.target:
                self.resolve(world, step.target)
        self.emit(ChapterStarted(chapter.number, chapter.title))

    def _steps_done(self, world: Any, chapter: Chapter) -> None:
        world.credits += chapter.reward
        self.earned += chapter.reward
        self.completed.append(chapter.number)
        self.emit(ChapterCompleted(chapter.number, chapter.title, chapter.reward))
        self.chapter += 1
        self.started, self.step = False, 0
        if not self.finished:
            self.wait = CHAPTERS[self.chapter].delay

    # Places ------------------------------------------------------------------------------------------------
    def resolve(self, world: Any, role: str) -> None:
        """Find (once) the real place a role stands for in this galaxy."""
        if not role or role in self.targets:
            return
        if role == "home":
            station = world.home_station
            if station is not None and world.home is not None:
                wp = world.nav.body_waypoint(world.home, station.id, station.name, "station")
                self.targets[role] = asdict(wp)
            elif world.home is not None:
                self.targets[role] = asdict(world.nav.system_waypoint(world.home))
            return
        if role == "envoy":
            self.targets[role] = self._nearest_civ(world)
            return
        kinds, lo, hi = ROLE_SEARCH[role]
        used = {raw.get("id") for raw in self.targets.values()}
        found = _search(world, role, kinds, lo, hi, used)
        self.targets[role] = asdict(found)

    def _nearest_civ(self, world: Any) -> dict:
        home = Vector2(world.home.galactic) if world.home is not None else Vector2()
        best = None
        for civ in world.civs.civs:
            centre = Vector2((civ.home[0] + 0.5) * SECTOR_SIZE, (civ.home[1] + 0.5) * SECTOR_SIZE)
            d = home.distance_to(centre)
            if best is None or d < best[0]:
                best = (d, civ, centre)
        if best is None:
            return {"civ": "", "name": "unknown", "x": home.x, "y": home.y}
        d, civ, centre = best
        # Contact happens at the border: aim just inside the edge of their territory, on the side facing home.
        inside = max(0.0, d - civ.radius * SECTOR_SIZE * 0.8)
        point = home + (centre - home).normalize() * inside if d > 0 else centre
        return {"civ": civ.id, "name": civ.species.title(), "x": point.x, "y": point.y}


def _search(world: Any, role: str, kinds: tuple[str, ...], lo: float, hi: float, used: set) -> Waypoint:
    """The first matching place in a ring ``lo``..``hi`` sectors from home, in a seeded order."""
    nav: Navigation = world.nav
    home = Vector2(world.home.galactic) if world.home is not None else world.galactic(world.ship.pos)
    hx, hy = home.x / SECTOR_SIZE, home.y / SECTOR_SIZE
    salt = sum(ord(ch) * (i + 1) for i, ch in enumerate(role))
    reach = math.ceil(hi)
    cells = []
    for sy in range(math.floor(hy) - reach, math.floor(hy) + reach + 1):
        for sx in range(math.floor(hx) - reach, math.floor(hx) + reach + 1):
            d = math.hypot(sx + 0.5 - hx, sy + 0.5 - hy)
            if lo <= d <= hi:
                cells.append((((sx * 73856093) ^ (sy * 19349663) ^ (world.seed * 83492791) ^ salt) & 0xFFFFFF, sx, sy))
    cells.sort()
    if kinds == ("point",):
        _, sx, sy = cells[0] if cells else (0, math.floor(hx) + int(lo), math.floor(hy))
        x, y = (sx + 0.5) * SECTOR_SIZE, (sy + 0.5) * SECTOR_SIZE
        return Navigation.point_waypoint(x, y, POINT_NAMES.get(role, role.upper()))
    for kind in kinds:
        for _, sx, sy in cells[:160]:
            sector = nav.sector(sx, sy)
            if kind in ("station", "landable"):
                for system in sector.systems:
                    contents = contents_of(system)
                    if kind == "station":
                        for station in contents.civil_stations:
                            if station.id not in used:
                                return nav.body_waypoint(system, station.id, station.name, "station")
                    else:
                        for planet in contents.planets:
                            if planet.profile is not None and planet.profile.landable and planet.id not in used:
                                return nav.body_waypoint(system, planet.id, planet.name, "world")
                continue
            for poi in sector.pois:
                if poi.kind == kind and poi.id not in used:
                    return Waypoint(poi.id, poi.name, "poi", poi.pos.x, poi.pos.y, poi.radius + POI_STANDOFF)
    # Nothing suitable charted: a point in empty space on the ring.
    _, sx, sy = cells[0] if cells else (0, math.floor(hx) + int(lo), math.floor(hy))
    return Navigation.point_waypoint((sx + 0.5) * SECTOR_SIZE, (sy + 0.5) * SECTOR_SIZE, role.upper())
