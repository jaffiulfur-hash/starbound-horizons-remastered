"""The Lunar Frontier: the campaign's state and rules (its content is ``content.frontier``).

**Ground.** A site's landing pad is the flattest ground a short walk from the site's own coordinates, found once and
the same every time (:func:`pad`); its spots stand at a bearing and a distance from the pad, moved a few metres to
level ground (:func:`spot`). All are body-fixed directions and points on the Moon.

**Progress.** One mission runs at a time: the story's next one, or the contract taken instead of it. Its steps are
done in order; :meth:`Frontier.after_step` watches the session each step for the current one. A step that is work on
foot (``work``, assembling a module) is started with :meth:`Frontier.interact` and done after a few seconds beside it.

**The base.** Modules are ordered from the Frontier screen for credits and materials (missions, contracts and rock
samples give materials); a crate then waits on the module's plot, to be assembled on foot. What stands gives its
service: supplies, repairs, fuel, credits a day (held at the base until fetched, five days' worth at most).

The state belongs to the world (``SpaceWorld.frontier``) and is saved with it; it is inactive until the pilot joins.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import numpy as np

from starbound_remastered.content import frontier as content
from starbound_remastered.content.frontier import BASE, MISSIONS, MODULES, SITES, Mission, Step
from starbound_remastered.sim.sol import ephemeris, terrain

Vec3 = tuple[float, float, float]

LAND_NEAR = 700.0  # m from the pad: landed at the site
SITE_NEAR = 4000.0  # m: samples count for the site, and take its geology
VISIT_REACH = 14.0  # m
WORK_REACH = 6.0
WORK_SECONDS = 4.0
BUILD_SECONDS = 7.0
DOOR_REACH = 9.0  # m from the habitat's centre: its airlock
INCOME_DAYS = 5.0  # the most income that waits at the base
DAY = 86400.0
SAMPLE_MATERIALS = 1
BUY_FACTOR = 1.25  # the base pays more than the galaxy's stations for what is in the hold
SERVICE_CREDITS = 250  # supplies at the base before it makes its own
RECENT = 8  # props left at sites that are kept drawn, besides the missions'
DAYLIGHT = 14.0  # degrees of Sun worth waiting for (less where it never gets that high)
TRACK, TRACK_STEP = 120, 6 * 3600.0  # how far ahead daylight is looked for
#: Props that stand in the way of the walker and the rover: their radius, m.
PROPS = {"lm": 2.6, "lm_rover": 2.6, "surveyor": 1.4, "lunokhod": 1.3, "seismometer": 0.5, "drill": 1.4, "dish": 2.2,
         "relay": 0.9, "crates": 1.4, "crate": 1.6, "wreck": 4.0, "stranded": 0.4, "habitat": 5.6, "solar": 1.2,
         "isru": 4.2, "reactor": 5.0, "mast": 1.8, "pad": 0.0, "dome": 8.2, "garage": 4.8, "observatory": 4.2}


# Ground ------------------------------------------------------------------------------------------------------------
def direction(lat: float, lon: float) -> Vec3:
    a, b = math.radians(lon), math.radians(lat)
    return (math.cos(b) * math.cos(a), math.cos(b) * math.sin(a), math.sin(b))


def _north_east(d: Vec3) -> tuple[np.ndarray, np.ndarray]:
    u = np.asarray(d)
    east = np.cross((0.0, 0.0, 1.0), u)
    east /= np.linalg.norm(east)
    return np.cross(u, east), east


def _offset(d: Vec3, north: np.ndarray, east: np.ndarray) -> np.ndarray:
    """Unit directions ``north`` and ``east`` metres (arrays) from ``d`` over the ground."""
    n, e = _north_east(d)
    p = np.asarray(d) + (np.asarray(north)[:, None] * n + np.asarray(east)[:, None] * e) / terrain.MOON_RADIUS
    return p / np.linalg.norm(p, axis=1, keepdims=True)


def _relief(d: Vec3, half: float, step: float) -> tuple[float, float]:
    """(height range, tilt in m/m) of the ground within ``half`` metres of ``d``."""
    k = np.arange(-half, half + 0.1, step)
    n, e = (g.ravel() for g in np.meshgrid(k, k, indexing="ij"))
    h = terrain.heights(_offset(d, n, e))
    fit = np.linalg.lstsq(np.stack([n, e, np.ones_like(n)], axis=1), h, rcond=None)[0]
    return float(np.ptp(h)), float(math.hypot(fit[0], fit[1]))


@lru_cache(maxsize=None)
def pad(site_id: str) -> Vec3:
    """Where ships land at a site: level, clear of rocks, 90 to 190 m from the site's coordinates."""
    site = SITES[site_id]
    d = direction(site.lat, site.lon)
    k = np.arange(-190.0, 190.1, 10.0)
    n, e = (g.ravel() for g in np.meshgrid(k, k, indexing="ij"))
    side = len(k)
    h = terrain.heights(_offset(d, n, e)).reshape(side, side)
    rough = np.full((side, side), np.inf)
    for i in range(2, side - 2):
        for j in range(2, side - 2):
            rough[i, j] = np.ptp(h[i - 2:i + 3, j - 2:j + 3])
    far = np.hypot(n, e).reshape(side, side)
    rough[(far < 90.0) | (far > 170.0)] = np.inf
    best: tuple[float, Vec3] | None = None
    for i in np.argsort(rough, axis=None)[:10]:
        at = _offset(d, n[i:i + 1], e[i:i + 1])[0]
        here = (float(at[0]), float(at[1]), float(at[2]))
        span, _ = _relief(here, 12.0, 2.0)
        rocks = len(terrain.rocks_near(here, 14.0, 0.45))
        score = span + rocks * 0.6
        if best is None or score < best[0]:
            best = (score, here)
    assert best is not None
    return best[1]


@lru_cache(maxsize=512)
def spot(site_id: str, spot_id: str) -> Vec3:
    """A body-fixed point on the ground: a site's landmark, one of its spots, a module's plot (``module:<id>``) or a
    contract's (``@bearing,distance``)."""
    site = SITES[site_id]
    if spot_id == "landmark":
        base, bearing, distance = direction(site.lat, site.lon), 0.0, 0.0
    else:
        base = pad(site_id)
        if spot_id.startswith("@"):
            bearing, distance = (float(v) for v in spot_id[1:].split(","))
        else:
            s = MODULES[spot_id[7:]].spot if spot_id.startswith("module:") else site.spots[spot_id]
            bearing, distance = s.bearing, s.distance
    if spot_id == "module:pad":
        return ground(base)
    a = math.radians(bearing)
    north, east = distance * math.cos(a), distance * math.sin(a)
    # 25 places on a 5 m grid, each with a 12 m square of ground around it, in one look at the terrain.
    k = np.arange(-10.0, 10.1, 5.0)
    dn, de = (g.ravel() for g in np.meshgrid(k, k, indexing="ij"))
    q = np.arange(-6.0, 6.1, 3.0)
    qn, qe = (g.ravel() for g in np.meshgrid(q, q, indexing="ij"))
    h = terrain.heights(_offset(base, (north + dn[:, None] + qn).ravel(), (east + de[:, None] + qe).ravel()))
    score = np.ptp(h.reshape(len(dn), len(qn)), axis=1) + 0.04 * np.hypot(dn, de)
    i = int(np.argmin(score))
    at = _offset(base, np.array([north + dn[i]]), np.array([east + de[i]]))[0]
    return ground((float(at[0]), float(at[1]), float(at[2])))


def ground(d: Vec3) -> Vec3:
    u = np.asarray(d, dtype=np.float64)
    u = u / np.linalg.norm(u)
    p = u * (terrain.MOON_RADIUS + float(terrain.heights(u[None])[0]))
    return (float(p[0]), float(p[1]), float(p[2]))


@lru_cache(maxsize=None)
def ground_of(site_id: str) -> Vec3:
    """The point on the ground at a site's pad."""
    return ground(pad(site_id))


def spot_label(site_id: str, spot_id: str) -> str:
    site = SITES[site_id]
    if spot_id == "landmark":
        return site.landmark_name
    if spot_id in site.spots:
        return site.spots[spot_id].label
    if spot_id.startswith("module:"):
        return MODULES[spot_id[7:]].name
    if spot_id in MODULES:
        return MODULES[spot_id].name
    return "Beacon"


def spot_point(site_id: str, spot_id: str) -> Vec3:
    return spot(site_id, f"module:{spot_id}" if spot_id in MODULES else spot_id)


def _dist(a: Any, b: Any) -> float:
    return math.dist(a, b)


def near_site(p: Vec3, reach: float) -> str:
    """The site within ``reach`` metres of a body-fixed point (by its coordinates: no ground is worked out)."""
    r = math.sqrt(sum(v * v for v in p)) or 1.0
    for site in SITES.values():
        if _dist((p[0] / r, p[1] / r, p[2] / r), direction(site.lat, site.lon)) * terrain.MOON_RADIUS < reach:
            return site.id
    return ""


def site_geology(p: Vec3) -> str:
    """The rock at the site ``p`` is near, ``""`` far from all of them."""
    here = near_site(p, SITE_NEAR)
    return SITES[here].geology if here else ""


# Light ---------------------------------------------------------------------------------------------------------------
def sun_track(session: Any) -> list[Vec3]:
    """The way to the Sun in the Moon's own frame, every six hours for thirty days from now."""
    out = []
    for i in range(TRACK):
        snap = session._at(session.t + i * TRACK_STEP)
        moon, sun = snap["moon"], snap["sun"]
        to = tuple(sun.pos[k] - moon.pos[k] for k in range(3))
        n = math.sqrt(sum(v * v for v in to))
        out.append(ephemeris.to_body(moon.axes, tuple(v / n for v in to)))
    return out


def sun_elevation(session: Any, d: Vec3, t: float | None = None) -> float:
    """Degrees the Sun stands over the level horizon at body-fixed direction ``d`` on the Moon."""
    snap = session.snapshot if t is None else session._at(t)
    moon, sun = snap["moon"], snap["sun"]
    to = tuple(sun.pos[i] - moon.pos[i] for i in range(3))
    n = math.sqrt(sum(v * v for v in to))
    s = ephemeris.to_body(moon.axes, tuple(v / n for v in to))
    r = math.sqrt(sum(v * v for v in d)) or 1.0
    return math.degrees(math.asin(max(-1.0, min(1.0, sum(s[i] * d[i] for i in range(3)) / r))))


def daylight_in(session: Any, d: Vec3, track: list[Vec3] | None = None) -> float:
    """Seconds until the Sun is well up at body-fixed unit direction ``d``: 0 while it is."""
    height = np.degrees(np.arcsin(np.clip(np.asarray(track or sun_track(session)) @ np.asarray(d), -1.0, 1.0)))
    enough = min(DAYLIGHT, 0.85 * float(height.max()))
    return float(np.argmax(height >= enough)) * TRACK_STEP


# State -----------------------------------------------------------------------------------------------------------------
@dataclass
class Placed:
    """Something left standing at a site."""

    kind: str
    site: str
    spot: str


@dataclass
class Work:
    kind: str  # "step" or "build"
    module: str
    pos: Vec3
    left: float
    total: float


@dataclass
class Frontier:
    active: bool = False
    mission: int = 0  # of MISSIONS; past the end, the campaign is finished
    step: int = 0
    count: float = 0.0
    contract: Mission | None = None
    contract_step: int = 0
    contract_count: float = 0.0
    contracts_done: int = 0
    materials: int = 0
    built: list[str] = field(default_factory=list)
    ordered: list[str] = field(default_factory=list)  # crates waiting on their plots
    rover: bool = False
    suit: int = 0  # of SUITS
    crew: int = 0
    aboard: list[str] = field(default_factory=list)  # passengers in the ship
    placed: list[Placed] = field(default_factory=list)
    visited: list[str] = field(default_factory=list)  # heritage sites walked up to
    store: float = 0.0  # credits waiting at the base
    finished_at: float = 0.0  # game time the campaign ended, 0 before
    ending_seen: bool = False
    told: bool = False  # the current mission's intro has been spoken
    # Not saved:
    scripts: list[str] = field(default_factory=list, repr=False)  # to speak, drained by the flight scene
    work: Work | None = field(default=None, repr=False)
    _income_at: float = field(default=-1.0, repr=False)

    # What is under way --------------------------------------------------------------------------------------------
    @property
    def finished(self) -> bool:
        return self.mission >= len(MISSIONS)

    @property
    def current(self) -> Mission | None:
        if not self.active:
            return None
        return self.contract or (None if self.finished else MISSIONS[self.mission])

    @property
    def current_step(self) -> Step | None:
        m = self.current
        if m is None:
            return None
        return m.steps[min(self.contract_step if self.contract else self.step, len(m.steps) - 1)]

    @property
    def progress(self) -> float:
        return self.contract_count if self.contract else self.count

    def goal(self) -> tuple[str, str]:
        """(site, spot) of the current step; ("", "") when it is anywhere (or in orbit)."""
        s = self.current_step
        if s is None or not s.site:
            return "", ""
        if s.kind == "build":
            return s.site, f"module:{s.module}"
        return s.site, s.spot

    def hint(self, session: Any) -> str:
        """What to do now for the current step, in a few words."""
        s = self.current_step
        if s is None:
            return ""
        here = self.site_here(session)
        if s.kind == "orbit":
            return "HOLD THIS ORBIT" if self.count_live(session, s) else f"SET COURSE FOR {s.body.upper()}"
        if s.kind == "build":
            if s.module not in self.ordered:
                return "ORDER IT ON THE FRONTIER SCREEN"
            if here != s.site:
                return f"SET COURSE FOR {SITES[s.site].name.upper()}"
            return "ASSEMBLE IT ON FOOT" if session.eva is not None else "GO OUTSIDE TO ASSEMBLE IT"
        if s.site and here != s.site:
            return f"SET COURSE FOR {SITES[s.site].name.upper()}"
        if s.kind in ("visit", "work", "sample", "drive") and session.eva is None:
            return "GO OUTSIDE" if session.landed is not None else "LAND ON THE MOON"
        if s.kind == "drive" and not session.eva.driving:
            return "BOARD THE ROVER"
        if s.kind == "board":
            return "WALK TO THE LADDER"
        return ""

    @staticmethod
    def site_here(session: Any) -> str:
        """The site the ship stands at, ``""`` when it isn't at one."""
        landed = session.landed
        if landed is None or landed.body != "moon":
            return ""
        here = near_site(landed.rel, SITE_NEAR)
        return here if here and _dist(landed.rel, ground_of(here)) < LAND_NEAR else ""

    def equip(self, eva: Any, ship: Any) -> None:
        """The pilot steps out: the suit they own, and the rover beside the ship."""
        factor = content.SUITS[self.suit][1]
        eva.o2_max *= factor
        eva.power_max *= factor
        eva.o2, eva.power = eva.o2_max, eva.power_max
        if self.rover and eva.body == "moon" and ship is not None:
            from starbound_remastered.sim.sol.eva import ROVER_SPEED

            eva.park_rover(*ship, ROVER_SPEED * (1.5 if "garage" in self.built else 1.0))

    # Joining -----------------------------------------------------------------------------------------------------------
    def join(self) -> None:
        if not self.active:
            self.active = True
            self.told = False

    def script(self, script_id: str) -> None:
        if script_id:
            self.scripts.append(script_id)

    # Each step ----------------------------------------------------------------------------------------------------------
    def after_step(self, world: Any, session: Any, events: list, dt: float) -> list:
        """Watch one step of the flight in Sol; returns what to announce."""
        from starbound_remastered.sim.sol.eva import SampleTaken
        from starbound_remastered.sim.sol.session import SolEvent

        if session.system != "sol":
            return []
        out: list = []
        eva = session.eva
        if eva is not None and eva.body == "moon":
            self._heritage(world, eva, out)
        if not self.active:
            return out
        self._income(session)
        mission = self.current
        if mission is not None and not self.told:
            self.told = True
            self.script(mission.intro)
        if self.work is not None:
            self._work(world, session, dt, out)
        samples = [e for e in events if isinstance(e, SampleTaken)]
        if samples:
            self.materials += SAMPLE_MATERIALS * len(samples)
        step = self.current_step
        if step is None:
            return out
        count = self._watch(step, session, samples, dt)
        need = step.amount or 1.0
        if count >= need:
            self._advance(world, step, out)
        elif count != self.progress:
            whole = int(count) != int(self.progress)
            self._set_count(count)
            if whole and step.kind == "sample":
                out.append(SolEvent(f"{step.text.split(':')[0].upper()}: {int(count)} OF {int(need)}", "good"))
        return out

    def _set_count(self, value: float) -> None:
        if self.contract:
            self.contract_count = value
        else:
            self.count = value

    def count_live(self, session: Any, step: Step) -> bool:
        """An ``orbit`` step's condition: in space by the body."""
        from starbound_remastered.sim.sol.bodies import BY_ID
        from starbound_remastered.sim.sol.session import exit_distance

        if session.trip is not None or session.voyage is not None or session.landed is not None:
            return False
        rel, _ = session.relative(step.body)
        return math.sqrt(sum(v * v for v in rel)) < exit_distance(BY_ID[step.body]) * 1.5

    def _watch(self, step: Step, session: Any, samples: list, dt: float) -> float:
        """The current step's count after this frame."""
        n = self.progress
        eva = session.eva
        if step.kind == "orbit":
            if not self.count_live(session, step):
                return n
            return n + dt if step.amount else 1.0
        if step.kind == "land":
            return 1.0 if self.site_here(session) == step.site else n
        if step.kind == "eva":
            return 1.0 if eva is not None and self.site_here(session) == step.site else n
        if step.kind == "visit":
            if eva is None or not eva.grounded:
                return n
            near = _dist(eva.pos, spot_point(step.site, step.spot))
            return 1.0 if near < VISIT_REACH + PROPS.get(step.spot, 0.0) else n
        if step.kind == "sample":
            for s in samples:
                if step.site and near_site(s.pos, SITE_NEAR) != step.site:
                    continue
                if (step.geology and s.geology != step.geology) or (step.resource and s.resource != step.resource):
                    continue
                n += 1.0
            return n
        if step.kind == "drive":
            return n + (eva.speed * dt if eva is not None and eva.driving else 0.0)
        if step.kind == "build":
            return 1.0 if step.module in self.built else n
        if step.kind == "board":
            return 1.0 if eva is None else n
        return n  # "work" is finished by ``_work``

    def _advance(self, world: Any, step: Step, out: list) -> None:
        from starbound_remastered.sim.sol.session import SolEvent

        mission = self.current
        assert mission is not None
        self.script(step.done)
        self._set_count(0.0)
        if self.contract:
            self.contract_step += 1
            at = self.contract_step
        else:
            self.step += 1
            at = self.step
        if step.kind == "orbit" and step.body == "earth":
            self.aboard.append("passengers")
        if at < len(mission.steps):
            out.append(SolEvent(f"NEXT: {mission.steps[at].text.upper()}", "good"))
            if mission.gives == "rover" and at == 1:
                self.rover = True
            return
        self._complete(world, mission, out)

    def _complete(self, world: Any, mission: Mission, out: list) -> None:
        from starbound_remastered.sim.sol.session import SolEvent

        pay = self.pay(mission)
        world.credits += pay
        self.materials += mission.materials
        self.crew += mission.crew
        self.aboard.clear()
        if mission.gives == "rover":
            self.rover = True
        self.script(mission.outro)
        got = f"+{pay:,} CR" + (f" · +{mission.materials} MATERIALS" if mission.materials else "")
        out.append(SolEvent(f"{mission.name.upper()} COMPLETE  {got}", "good"))
        if self.contract:
            self.contract, self.contract_step = None, 0
            self.contracts_done += 1
        else:
            self.mission += 1
            self.step = 0
            if self.finished:
                self.finished_at = world.elapsed or 1.0
        self.told = False

    def pay(self, mission: Mission) -> int:
        """A mission's credits: contracts pay a quarter more once the mast stands."""
        return round(mission.credits * (1.25 if mission.id.startswith("contract:") and "mast" in self.built else 1.0))

    def _heritage(self, world: Any, eva: Any, out: list) -> None:
        from starbound_remastered.sim.sol.session import SolEvent

        here = near_site(eva.pos, 400.0)
        if not here or here in self.visited or not SITES[here].heritage:
            return
        if _dist(eva.pos, spot(here, "landmark")) < VISIT_REACH:
            self.visited.append(here)
            site = SITES[here]
            world.record_heritage(site.landmark_name, site.heritage)
            out.append(SolEvent(f"HERITAGE SITE: {site.landmark_name.upper()} ({len(self.visited)} OF "
                                f"{len(content.HERITAGE)})", "good"))

    def _income(self, session: Any) -> None:
        a_day = sum(MODULES[m].income for m in self.built)
        if self._income_at >= 0.0 and a_day:
            days = max(0.0, session.t - self._income_at) / DAY
            self.store = min(a_day * INCOME_DAYS, self.store + a_day * days)
        self._income_at = session.t

    # Work on foot -------------------------------------------------------------------------------------------------------
    def prompt(self, session: Any) -> tuple[str, str]:
        """What the interact key does here on foot, beyond a sample and the ladder: (kind, words). Kinds: ``leave``,
        ``drive``, ``work``, ``build``, ``base``, or ``""``."""
        eva = session.eva
        if eva is None or eva.body != "moon":
            return "", ""
        if self.work is not None:
            return "busy", ""
        if eva.driving:
            return "leave", "LEAVE THE ROVER"
        if self.active:
            step = self.current_step
            if step is not None and step.kind == "work" and near_site(eva.pos, SITE_NEAR) == step.site and \
                    _dist(eva.pos, spot_point(step.site, step.spot)) < WORK_REACH:
                return "work", step.task
            if near_site(eva.pos, SITE_NEAR) == BASE:
                for m in self.ordered:
                    if _dist(eva.pos, spot_point(BASE, m)) < WORK_REACH + PROPS["crate"]:
                        return "build", f"ASSEMBLE: {MODULES[m].name.upper()}"
                if eva.near_rover:
                    return "drive", "DRIVE THE ROVER"
                if "habitat" in self.built and _dist(eva.pos, spot_point(BASE, "habitat")) < DOOR_REACH:
                    return "base", "ENTER THE HABITAT"
        return ("drive", "DRIVE THE ROVER") if eva.near_rover else ("", "")

    def interact(self, session: Any) -> str:
        """Do it; returns the prompt's kind (``""``: nothing here for the key)."""
        kind, _ = self.prompt(session)
        eva = session.eva
        if kind == "leave":
            eva.leave_rover()
        elif kind == "drive":
            eva.driving = True
            eva.vel = (0.0, 0.0, 0.0)
        elif kind == "work":
            step = self.current_step
            assert step is not None
            self.work = Work("step", "", spot_point(step.site, step.spot), WORK_SECONDS, WORK_SECONDS)
        elif kind == "build":
            m = min(self.ordered, key=lambda k: _dist(eva.pos, spot_point(BASE, k)))
            self.work = Work("build", m, spot_point(BASE, m), BUILD_SECONDS, BUILD_SECONDS)
        elif kind == "base":
            eva.o2, eva.power = eva.o2_max, eva.power_max
            eva.alarms.clear()
        return kind

    def _work(self, world: Any, session: Any, dt: float, out: list) -> None:
        from starbound_remastered.sim.sol.session import SolEvent

        work = self.work
        assert work is not None
        eva = session.eva
        if eva is None or _dist(eva.pos, work.pos) > WORK_REACH + 4.0 or eva.driving:
            self.work = None
            out.append(SolEvent("WORK STOPPED - STAY BESIDE IT", "warning"))
            return
        work.left -= dt
        if work.left > 0.0:
            return
        self.work = None
        if work.kind == "build":
            self.ordered.remove(work.module)
            self.built.append(work.module)
            out.append(SolEvent(f"{MODULES[work.module].name.upper()} BUILT", "good"))
            if work.module == "pad":
                eva.sites.clear()
            return
        step = self.current_step
        if step is None or step.kind != "work":
            return
        if step.prop:
            keep = self.contract is None
            self.placed.append(Placed(step.prop, step.site, step.spot))
            if not keep:
                loose = [p for p in self.placed if p.spot.startswith("@")]
                if len(loose) > RECENT:
                    self.placed.remove(loose[0])
        else:  # someone who needed air
            self.aboard.append("prospector")
        out.append(SolEvent(f"{step.text.upper()}: DONE", "good"))
        self._advance(world, step, out)

    # The base -------------------------------------------------------------------------------------------------------------
    def order_status(self, world: Any, module_id: str) -> str:
        """Why a module can't be ordered, or ``""``."""
        m = MODULES[module_id]
        if module_id in self.built:
            return "BUILT"
        if module_id in self.ordered:
            return "WAITING TO BE ASSEMBLED"
        if self.mission < next(i for i, x in enumerate(MISSIONS) if x.id == "groundbreaking"):
            return "FIND WATER FIRST"
        if m.needs and m.needs not in self.built:
            return f"NEEDS THE {MODULES[m.needs].name.upper()}"
        credits, materials = self.cost(module_id)
        if world.credits < credits:
            return f"NEEDS {credits:,} CR"
        if self.materials < materials:
            return f"NEEDS {materials} MATERIALS"
        return ""

    def cost(self, module_id: str) -> tuple[int, int]:
        """A module's price: the programme pays for the ones its missions ask for."""
        m = MODULES[module_id]
        mission = None if self.finished else MISSIONS[self.mission]
        if mission is not None and any(s.module == module_id for s in mission.steps):
            return 0, 0
        return m.credits, m.materials

    def order(self, world: Any, module_id: str) -> str:
        reason = self.order_status(world, module_id)
        if reason:
            return reason
        credits, materials = self.cost(module_id)
        world.credits -= credits
        self.materials -= materials
        self.ordered.append(module_id)
        return ""

    def at_base(self, session: Any) -> bool:
        return "habitat" in self.built and self.site_here(session) == BASE

    def service_cost(self) -> int:
        return 0 if "isru" in self.built else SERVICE_CREDITS

    def service(self, world: Any, session: Any) -> str:
        """Fill the tanks, charge and repair the ship at the base; why not, or ``""``."""
        if not self.at_base(session):
            return "LAND AT PORT SELENE FIRST"
        if world.credits < self.service_cost():
            return f"NEEDS {self.service_cost()} CR"
        world.credits -= self.service_cost()
        world.systems.restore()
        return ""

    def sell_value(self, world: Any) -> tuple[int, int]:
        """(units, credits) for the resources in the hold."""
        from starbound_remastered.content.items import item
        from starbound_remastered.content.resources import RESOURCES

        cargo = {i: n for i, n in world.ship.cargo.items.items() if i in RESOURCES and n > 0}
        return sum(cargo.values()), round(sum(item(i).value * n for i, n in cargo.items()) * BUY_FACTOR)

    def sell(self, world: Any, session: Any) -> int:
        """Sell the hold's resources to the base; returns the credits."""
        from starbound_remastered.content.resources import RESOURCES

        if not self.at_base(session):
            return 0
        units, value = self.sell_value(world)
        if units:
            for i, n in list(world.ship.cargo.items.items()):
                if i in RESOURCES:
                    world.ship.cargo.remove(i, n)
            world.credits += value
        return value

    def collect(self, world: Any, session: Any) -> int:
        if not self.at_base(session):
            return 0
        value = int(self.store)
        self.store -= value
        world.credits += value
        return value

    def suit_status(self, world: Any, session: Any) -> str:
        if self.suit + 1 >= len(content.SUITS):
            return "THE BEST THERE IS"
        if not self.at_base(session):
            return "SOLD AT PORT SELENE"
        cost = content.SUITS[self.suit + 1][2]
        return "" if world.credits >= cost else f"NEEDS {cost:,} CR"

    def buy_suit(self, world: Any, session: Any) -> str:
        reason = self.suit_status(world, session)
        if reason:
            return reason
        self.suit += 1
        world.credits -= content.SUITS[self.suit][2]
        return ""

    # Contracts --------------------------------------------------------------------------------------------------------------
    def offers(self, seed: int) -> list[Mission]:
        """The three contracts on the board: new ones after each that is done. Open once the base is."""
        if not self.active or "habitat" not in self.built:
            return []
        rng = random.Random((seed & 0xFFFF_FFFF) * 1009 + self.contracts_done * 7919)
        kinds = rng.sample([c[0] for c in content.CONTRACTS], 3)
        places = [s for s in SITES if s != BASE]
        out = []
        for kind in kinds:
            pool = content.HERITAGE if kind == "tour" else places
            out.append(content.contract(kind, rng.choice(list(pool)), float(rng.randrange(0, 360, 10)),
                                        float(rng.randrange(260, 700, 20))))
        return out

    def take(self, mission: Mission) -> str:
        if self.contract is not None:
            return "FINISH OR DROP THE CONTRACT YOU HAVE"
        self.contract, self.contract_step, self.contract_count = mission, 0, 0.0
        self.aboard.clear()
        self.told = False
        return ""

    def drop(self) -> None:
        """Give the contract up: another set is offered."""
        if self.contract is not None:
            self.contract, self.contract_step, self.contract_count = None, 0, 0.0
            self.contracts_done += 1
            self.aboard.clear()
            self.told = True

    # What stands on the Moon ----------------------------------------------------------------------------------------------------
    def props(self, p: Vec3, reach: float) -> list[tuple[str, Vec3, float]]:
        """(kind, body-fixed ground point, turn in radians) of everything standing near a body-fixed point."""
        here = near_site(p, reach)
        if not here:
            return []
        out: list[tuple[str, Vec3, float]] = []
        site = SITES[here]
        if site.landmark:
            out.append((site.landmark, spot(here, "landmark"), site.lon * 0.7))
        for item in self.placed:
            if item.site == here:
                out.append((item.kind, spot_point(here, item.spot), 0.6))
        if here == BASE:
            for m in self.built:
                out.append((m, spot_point(BASE, m), -math.radians(MODULES[m].spot.bearing)))
            for m in self.ordered:
                out.append(("crate", spot_point(BASE, m), 0.4))
        step = self.current_step
        mission = self.current
        if mission is not None and step is not None:
            if mission.id == "distress" and here == "aristarchus":
                out.append(("wreck", spot_point(here, "wreck"), 1.1))
            if step.kind == "work" and not step.prop and step.site == here:
                out.append(("stranded", spot_point(here, step.spot), 0.0))
        return out

    # Saving ---------------------------------------------------------------------------------------------------------------------
    def to_dict(self) -> dict[str, Any] | None:
        if not self.active and not self.visited:
            return None
        return {"active": self.active, "mission": self.mission, "step": self.step, "count": self.count,
                "contract": self.contract.id if self.contract else "", "contract_step": self.contract_step,
                "contract_count": self.contract_count, "contracts_done": self.contracts_done,
                "materials": self.materials, "built": list(self.built), "ordered": list(self.ordered),
                "rover": self.rover, "suit": self.suit, "crew": self.crew, "aboard": list(self.aboard),
                "placed": [[p.kind, p.site, p.spot] for p in self.placed], "visited": list(self.visited),
                "store": self.store, "finished_at": self.finished_at, "ending_seen": self.ending_seen,
                "told": self.told}

    @classmethod
    def from_dict(cls, data: Any) -> "Frontier":
        """Saves from before the campaign have none: it starts inactive. Anything unknown is left out."""
        f = cls()
        if not isinstance(data, dict):
            return f

        def number(key: str, low: float = 0.0, high: float = 1e12) -> float:
            value = float(data.get(key, 0.0))
            return max(low, min(high, value)) if math.isfinite(value) else low

        f.active = bool(data.get("active", False))
        f.mission = int(number("mission", 0, len(MISSIONS)))
        if not f.finished:
            f.step = int(number("step", 0, len(MISSIONS[f.mission].steps) - 1))
        f.count = number("count")
        try:
            f.contract = content.contract_from_id(str(data["contract"])) if data.get("contract") else None
        except (KeyError, ValueError):
            f.contract = None
        if f.contract is not None:
            f.contract_step = int(number("contract_step", 0, len(f.contract.steps) - 1))
            f.contract_count = number("contract_count")
        f.contracts_done, f.materials = int(number("contracts_done")), int(number("materials"))
        f.built = [str(m) for m in data.get("built", []) if m in MODULES]
        f.ordered = [str(m) for m in data.get("ordered", []) if m in MODULES and m not in f.built]
        f.rover = bool(data.get("rover", False))
        f.suit, f.crew = int(number("suit", 0, len(content.SUITS) - 1)), int(number("crew"))
        f.aboard = [str(a) for a in data.get("aboard", [])]
        for kind, site, where in data.get("placed", []):
            if kind in PROPS and site in SITES and (where in SITES[site].spots or str(where).startswith("@")):
                f.placed.append(Placed(str(kind), str(site), str(where)))
        f.visited = [str(s) for s in data.get("visited", []) if s in SITES]
        f.store, f.finished_at = number("store"), number("finished_at")
        f.ending_seen, f.told = bool(data.get("ending_seen", False)), bool(data.get("told", False))
        return f


__all__ = ["Frontier", "PROPS", "Placed", "daylight_in", "direction", "ground", "near_site", "pad", "site_geology",
           "spot", "spot_label", "spot_point", "sun_elevation"]
