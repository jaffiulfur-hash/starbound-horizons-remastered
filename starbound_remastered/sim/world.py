"""The simulated world: the player's ship flying through a streamed procedural galaxy.

Contains no rendering code; scenes read its state.

Coordinates (real scale, Lunar Frontier): the galaxy is hundreds of thousands of light-years across, more
than a float64 can resolve to the metre, so there are two kinds of position:

* **Galactic** (absolute) positions, plain ``Vector2`` metres from the galaxy's centre: what the generators
  produce and what the galaxy-scale code (charts, routes, territories, the story's and quests' sites,
  missions) keeps and saves. Their float quantisation (hundreds of metres out at the rim) never matters
  because they are only ever compared at that scale or converted exactly (``FloatingOrigin.local_xy``).
* **Local** positions, metres from the floating ``origin``: the ship and everything simulated around it.
  The streamed sectors are local copies (``pos`` local, ``gpos`` galactic; asteroid-field rocks are placed
  from their field by ``rel``, so they keep their exact spacing). When the ship gets ``REBASE_DISTANCE``
  from the origin (or after a jump, landing or load) the origin moves to the ship and every local position
  shifts by the same amount; the shift is posted in ``origin_shifts`` for the scenes' own state.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

from pygame.math import Vector2

from starbound_remastered.sim.landing import LANDING_ALTITUDE, LandingCheck, check_landing
from starbound_remastered.sim.journal import (
    CIVILISATION_VALUE,
    LIFE_BONUS,
    POI_DISCOVERY_RANGE,
    POI_VALUE,
    RINGS_BONUS,
    SOL_LANDING_VALUE,
    SOL_SYSTEM_VALUE,
    SOL_OBSERVATION_VALUE,
    SOL_SAMPLE_VALUE,
    STRUCTURE_VALUE,
    SYSTEM_VALUE,
    WORLD_VALUE,
    Journal,
    JournalEntry,
)
from starbound_remastered.sim.navigation import (
    ARRIVAL_RANGE,
    JUMP_CHARGE,
    JUMP_SECONDS_PER_SECTOR,
    POI_STANDOFF,
    STANDOFF_MARGIN,
    STORY_JUMP_CHARGE,
    STORY_JUMP_FUEL,
    STORY_JUMP_GAP,
    STORY_JUMP_PARK,
    JumpCancelled,
    JumpCompleted,
    JumpStarted,
    Leg,
    NavEvent,
    Navigation,
    RoutePlan,
    Waypoint,
    WaypointReached,
    plan_route,
    sector_coords_of,
)
from starbound_remastered.sim.milestones import MilestoneLog
from starbound_remastered.sim.sol.frontier import Frontier
from starbound_remastered.sim.missions import (
    CHART_RANGE,
    COURIER_ITEM,
    CREW_ITEM,
    RESCUE_RANGE,
    RESCUE_SECONDS,
    RESCUE_SPEED,
    Mission,
    MissionLog,
)
from starbound_remastered.content.civilisations import (
    FIRST_CONTACT_GIFT,
    TALK_GIFT,
    body_plan,
    temperament,
)
from starbound_remastered.sim.civilisations import (
    COMPREHENSION_PER_EXCHANGE,
    Civilisation,
    CivilisationMap,
    Diplomacy,
    relation_label,
)
from starbound_remastered.core.rng import hash_ints
from starbound_remastered.core.units import AU
from starbound_remastered.sim.combat import Combat, CombatEvent, EnemyDestroyed
from starbound_remastered.sim.sidequests import SideQuestLog
from starbound_remastered.sim.rigs import Rig, RigError, RigLog
from starbound_remastered.sim.story import StoryState
from starbound_remastered.sim.economy import Economy
from starbound_remastered.sim.upgrades import (
    BOLT_LIFETIME,
    BOLT_RADIUS,
    INTEGRITY_PER_RADIUS,
    MAX_BOLTS,
    Bolt,
    BoltHit,
    PulseCannon,
    RockShattered,
    ShipUpgrades,
    WeaponFired,
)
from starbound_remastered.sim.traffic import Traffic
from starbound_remastered.sim.station import DOCK_RANGE, DOCK_SPEED, STARTING_CREDITS, UNDOCK_OFFSET
from starbound_remastered.sim.equipment import STARTING_SPARES, install, uninstall
from starbound_remastered.sim.survival import (
    BASE_ENERGY,
    BASE_FUEL,
    BASE_SHIELD,
    RepairRefused,
    ShipSystems,
    SurvivalEvent,
    SystemsInput,
)
from starbound_remastered.content.resources import RESOURCES
from starbound_remastered.sim.frames import FloatingOrigin, GalacticPosition
from starbound_remastered.sim.physics import circle_contact, resolve_against_static, sweep_circle
from starbound_remastered.sim import cruise, gravity, stellar, warp
from starbound_remastered.sim.cruise import CruiseDrive
from starbound_remastered.sim.warp import WarpDrive
from starbound_remastered.sim.ship import FUEL_MASS, G0, Ship, ShipControls
from starbound_remastered.sim.universe.generator import SECTOR_SIZE
from starbound_remastered.sim.universe import (
    PointOfInterest,
    Sector,
    SectorCoord,
    SectorStreamer,
    StarSystem,
    Universe,
    find_home_system,
    generate_sector,
    sector_of,
)
from starbound_remastered.sim.mining import (
    AsteroidDepleted,
    CargoFull,
    Composition,
    LaserOverheated,
    MiningEvent,
    MiningLaser,
    MiningState,
    MiningTarget,
    OreExtracted,
    composition_for,
    ray_circle,
)
from starbound_remastered.sim.universe.planets import PlanetProfile, equilibrium_temperature, rogue_planet_profile
from starbound_remastered.sim.universe.starsystem import Body, SystemContents, contents_of

#: A world (planet, moon or rogue planet) is scanned when the ship is within this distance of its surface.
SCAN_RANGE = 3.0e7
#: Within this distance of a gas giant's cloud tops the ship scoops fuel.
SCOOP_ALTITUDE = 5.0e5
#: Survey missions are checked every this many steps (a scan takes a moment).
SURVEY_CHECK_STEPS = 10


#: Seconds planetfall waits after the pilot leaves it for the galaxy's drives (``SpaceWorld.planetfall_hold``).
PLANETFALL_HOLD = 6.0

@dataclass(frozen=True)
class WorldReading:
    """What the ship's instruments report about a nearby world."""

    id: str
    name: str
    kind: str  # "planet" | "moon" | "rogue planet"
    profile: PlanetProfile
    distance: float  # from the ship to the world's surface
    position: Vector2
    velocity: Vector2
    radius: float
    seed: int

    @property
    def mass(self) -> float:
        """The world's mass in kg (from its surface gravity and radius, as its pull on the ship is)."""
        from starbound_remastered.sim.scale import body_mass

        return body_mass(self.profile.gravity, self.radius)

#: Where the ship starts when its home has no station: this many star radii from the star's centre.
HOME_START_RADII = 40.0
#: Where the ship starts relative to the home station.
STATION_START_OFFSET = 40.0


@dataclass(frozen=True)
class PlanetfallBegan:
    """The ship went below planetfall height over a world: the flight goes on in six axes."""

    world_id: str
    world_name: str


@dataclass(frozen=True)
class CollisionEvent:
    position: Vector2
    impact_speed: float


@dataclass(frozen=True)
class MissionCompleted:
    mission: Mission
    reward: int



WeaponEvent = WeaponFired | BoltHit | RockShattered


@dataclass(frozen=True)
class CrewRescued:
    mission: Mission


@dataclass(frozen=True)
class RescueBlocked:
    mission: Mission  # no room in the hold for the crew


@dataclass(frozen=True)
class AmbushSprung:
    mission: Mission


MissionEvent = MissionCompleted | CrewRescued | RescueBlocked | AmbushSprung
AMBUSH_RANGE = 900.0  # px from a trapped wreck when the raiders show themselves


@dataclass(frozen=True)
class TerritoryEntered:
    civ: Civilisation | None  # None: unclaimed space
    previous: Civilisation | None


@dataclass(frozen=True)
class FirstContact:
    civ: Civilisation


@dataclass(frozen=True)
class MiningObjection:
    civ: Civilisation


CivEvent = TerritoryEntered | FirstContact | MiningObjection


@dataclass(frozen=True)
class ContactOutcome:
    lines: list[str]  # their reply
    changes: dict[str, float]  # reputation changes by civilisation id


MISSION_REPUTATION = (3.0, 10.0)  # standing gained for a mission, by reward
ABANDON_REPUTATION = 4.0
HOSTILE_DOCKING = -50.0  # at or below this standing, stations refuse docking
#: Seconds over which a change of the ship's frame of reference (station, planet, open space) is blended:
#: the speed on the HUD, the dust, the chase camera and flight assist follow the new frame smoothly.
FRAME_BLEND = 3.0
#: Collisions: the most bounces followed in one step, and the closing speed (m/s) below which a touch is resting
#: contact rather than an impact (a step of full thrust is about 1 m/s).
MAX_BOUNCES = 4
REST_SPEED = 2.0
MINING_OFFENCE_UNITS = 20  # each this many units mined in a mining-averse civilisation's space costs 1 standing
GREETING_COOLDOWN = 120.0
GREETING_REPUTATION = 2.0


@dataclass(frozen=True)
class DockingCheck:
    allowed: bool
    reason: str
    station_id: str = ""
    station_name: str = ""
    distance: float = 0.0  # from the station's hull


@dataclass(frozen=True)
class Discovery:
    """A surveyed surface structure, kept for the journal (SH-016) and saves (SH-019)."""

    id: str
    kind: str
    name: str
    world_name: str
    finding: str
    time: float


@dataclass
class RegionChanges:
    """Changes made to a landing region; reapplied whenever it is generated again."""

    collected: set[str] = field(default_factory=set)
    discovered: set[str] = field(default_factory=set)


@dataclass
class SpaceWorld:
    seed: int
    galaxy_index: int = 0
    ship: Ship = field(default_factory=Ship)
    elapsed: float = 0.0
    collisions: int = 0
    home: StarSystem | None = None
    streamer: SectorStreamer = field(init=False)
    universe: Universe = field(init=False)
    recent_events: list[CollisionEvent] = field(default_factory=list)
    place_ship: bool = True
    step_dt: float = 1 / 60  # length of the last simulation step, for render interpolation
    #: Where the ship ended its last step of normal flight; a step starting anywhere else follows a move
    #: (warp, cruise, jump, tow, load), and its change of frame is not blended.
    flown_pos: Vector2 | None = field(default=None, repr=False)
    #: Discoveries and changes to the world, by id. (Saving is SH-019.)
    discoveries: dict[str, Discovery] = field(default_factory=dict)
    region_changes: dict[str, RegionChanges] = field(default_factory=dict)
    #: Mining (SH-008): the ship's laser and everything mining has changed.
    laser: MiningLaser = field(default_factory=MiningLaser)
    mining: MiningState = field(default_factory=MiningState)
    mining_target: MiningTarget | None = None  # what the beam points at (even when not firing)
    mining_events: list[MiningEvent] = field(default_factory=list)
    #: Put the starting spare parts in the hold (SH-009). Tests that count cargo turn this off.
    starter_kit: bool = True
    scan_range: float = SCAN_RANGE
    #: Survival systems (SH-010).
    systems: ShipSystems = field(default_factory=ShipSystems)
    survival_events: list[SurvivalEvent] = field(default_factory=list)
    #: Stations, credits and missions (SH-011).
    credits: int = STARTING_CREDITS
    economy: Economy = field(init=False)
    missions: MissionLog = field(default_factory=MissionLog)
    mission_events: list[MissionEvent] = field(default_factory=list)
    pending_mission_events: list[MissionEvent] = field(default_factory=list)  # from outside a step (liftoff)
    #: The discovery journal (SH-016).
    journal: Journal = field(default_factory=Journal)
    #: Navigation (SH-017): charted space, the route and the jump drive.
    nav: Navigation = field(init=False)
    nav_events: list[NavEvent] = field(default_factory=list)
    pending_nav_events: list[NavEvent] = field(default_factory=list)  # from outside a step (the jump key)
    jump_charge: float | None = None  # seconds charged, while the jump drive charges
    jump_leg: Leg | None = None
    story_jump_to: Waypoint | None = None  # the objective a charging story jump goes to (never saved)
    discovery_events: list[JournalEntry] = field(default_factory=list)
    steps: int = 0
    scooping: bool = False  # skimming a gas giant's clouds for fuel
    star_distance: float | None = None  # m from the nearest star's surface
    insolation: float = 0.0  # starlight at the ship, solar constants
    #: Permanent upgrades and the pulse cannon (SH-013).
    upgrades: ShipUpgrades = field(default_factory=ShipUpgrades)
    cannon: PulseCannon = field(default_factory=PulseCannon)
    bolts: list[Bolt] = field(default_factory=list)
    weapon_events: list[WeaponEvent] = field(default_factory=list)
    #: Alien civilisations and the player's standing with them (SH-014).
    civs: CivilisationMap = field(init=False)
    diplomacy: Diplomacy = field(default_factory=Diplomacy)
    territory: Civilisation | None = None  # whose space the ship is in
    civ_events: list[CivEvent] = field(default_factory=list)
    pending_contact: str = ""  # a civilisation whose first hail is waiting for an answer
    #: Space combat (SH-015).
    combat: Combat = field(init=False)
    combat_events: list[CombatEvent] = field(default_factory=list)
    weapon_hits: list[CombatEvent] = field(default_factory=list)  # from the player's bolts, this step
    #: Warp drive: fast travel within the loaded area (``sim.warp``). Not saved: saving waits for the exit.
    warp: WarpDrive = field(default_factory=WarpDrive)
    warp_events: list = field(default_factory=list)
    #: Cruise drive: effective relativistic speed in open space (``sim.cruise``). Not saved.
    cruise: CruiseDrive = field(default_factory=CruiseDrive)
    cruise_events: list = field(default_factory=list)
    #: Other players' ships in multiplayer (id -> autopilot Track), kept by the flight scene; never saved.
    pilots: dict = field(default_factory=dict)
    #: The story campaign (``sim.story``): its state is saved; its events are drained by the flight scene.
    story: StoryState = field(default_factory=StoryState)
    #: Side quests (``sim.sidequests``): offers, hails and the quests running. Saved; events drained by flight.
    sidequests: SideQuestLog = field(default_factory=SideQuestLog)
    #: The player's mining rigs (the miner update, ``sim.rigs``): saved.
    rigs: RigLog = field(default_factory=RigLog)
    #: Long-term goals reached, and the ship's paint (``sim.milestones``): saved.
    milestones: MilestoneLog = field(default_factory=MilestoneLog)
    #: The Lunar Frontier's campaign and base (``sim.sol.frontier``): saved.
    frontier: Frontier = field(default_factory=Frontier)
    #: Where the last rescue took the ship.
    towed_to: str = ""
    _story_kills: list = field(default_factory=list, repr=False)
    story_running: bool = True  # False in multiplayer (never saved)
    #: The floating origin of local coordinates, and the shifts applied since the scenes last looked
    #: (each a ``Vector2`` subtracted from every local position).
    origin: FloatingOrigin = field(default_factory=FloatingOrigin)
    origin_shifts: list = field(default_factory=list)
    #: A message for the pilot after loading an upgraded old save (shown once by the flight scene).
    migration_note: str = ""
    #: The real Solar System (``sim.sol``), in its own galaxy, the Milky Way: the session while the ship
    #: is there (the planar ship waits where it jumped out), the course the jump drive is set on, the Sol
    #: clock's offset from ``elapsed`` (set on the first visit) and whether the flight may go (not in a
    #: shared multiplayer galaxy).
    sol: object | None = None
    sol_course: bool = False
    sol_offset: float | None = None
    #: Sol's memory of the pilot while the ship is away (``SolSession.history``): footprints on the Moon,
    #: landings, systems visited, boundaries crossed. Saved.
    sol_history: dict = field(default_factory=dict)
    sol_allowed: bool = True
    #: Planetfall (``sim.planet.planetfall``): the descent to a galaxy world in six axes, while it lasts
    #: (``sol`` then holds its session), and what the galaxy's worlds remember of the walks (saved).
    planetfall: object | None = None
    planet_prints: list = field(default_factory=list)
    planet_landings: list = field(default_factory=list)
    planetfall_allowed: bool = True
    #: Seconds of flight before planetfall may begin again after the pilot left it for the galaxy's drives or
    #: map (``leave_planetfall(hold=True)``): the ship is still low over the world, and would drop straight back.
    planetfall_hold: float = 0.0

    def __post_init__(self) -> None:
        self.universe = Universe(self.seed)
        self.economy = Economy(self.seed)
        self.combat = Combat(self.seed)
        self.traffic = Traffic(self.seed)
        self.traffic_events: list = []
        self.traffic_hits: list = []  # ships of the traffic struck by the player's bolts this step
        self.galaxy = self.universe.galaxy(self.galaxy_index)
        self.streamer = SectorStreamer(self._build_sector)
        if self.home is None:
            self.home = find_home_system(self.universe, self.galaxy_index)
        if self.home is not None:
            self.origin = FloatingOrigin(GalacticPosition.from_absolute(self.home.galactic.x, self.home.galactic.y))
        if self.place_ship and self.home is not None:
            start = self.start_position()
            self.ship.pos = Vector2(start)
            self.ship.prev_pos = Vector2(start)
            if self.home_station is not None:
                # Match the station's orbital motion so the ship doesn't drift into its path.
                self.ship.vel = self.home_station.velocity(self.elapsed)
        self.streamer.set_focus(self.current_sector)
        start = sector_of(self.home.galactic.x, self.home.galactic.y) if self.home is not None else SectorCoord(0, 0, 0)
        self.civs = CivilisationMap(self.galaxy, (start.x, start.y))
        self.nav = Navigation(self.galaxy)
        self.chart_here()
        if self.starter_kit:
            for item_id, count in STARTING_SPARES.items():
                self.ship.cargo.add(item_id, count)
        self.refit()
        self.refresh_frame()

    # Equipment (SH-009) ------------------------------------------------------------------
    def refit(self) -> None:
        """Apply the installed equipment and the upgrades to the ship, laser, scanner, systems and cannon."""
        effects = self.upgrades.effects()
        self.ship.upgrade_effects = effects
        self.ship.refit()
        stats = self.ship.loadout.stats()
        self.laser.configure(stats.laser, stats.cooling_bonus, effects.laser_rate, effects.laser_heat)
        self.scan_range = stats.scan_range * effects.scan_range
        self.systems.configure(BASE_FUEL + stats.fuel_bonus + effects.fuel_capacity, BASE_ENERGY + stats.energy_bonus,
                               BASE_SHIELD + stats.shield_bonus + effects.shield_capacity,
                               stats.fuel_use * effects.fuel_use, effects.shield_regen)
        self.cannon.configure(effects)

    def install(self, item_id: str, index: int | None = None) -> str | None:
        """Fit an item from the hold (raises :class:`EquipmentError` if refused); returns the replaced item."""
        old = install(self.ship.loadout, self.ship.cargo, item_id, index)
        self.refit()
        return old

    def uninstall(self, index: int) -> str:
        old = uninstall(self.ship.loadout, self.ship.cargo, index)
        self.refit()
        return old

    def jettison(self, item_id: str, units: int) -> int:
        """Throw cargo out of the airlock (it is lost). Returns how many units went."""
        return self.ship.cargo.remove(item_id, units)

    def _build_sector(self, coord: SectorCoord) -> Sector:
        sector = generate_sector(self.universe.galaxy(coord.galaxy), coord.x, coord.y)
        for system in sector.systems:
            system.gpos = Vector2(system.pos)
            contents_of(system)  # build system contents within the streaming budget
        for poi in sector.pois:
            poi.gpos = Vector2(poi.pos)
        self._localise(sector)
        return sector

    # Coordinates (see the module docstring) -----------------------------------------------------------
    def local(self, galactic: Vector2) -> Vector2:
        """A galactic (absolute) position in local metres (exact)."""
        return Vector2(self.origin.local_xy(galactic.x, galactic.y))

    def galactic(self, local: Vector2) -> Vector2:
        """A local position as galactic (absolute) metres."""
        return Vector2(self.origin.absolute_xy(local.x, local.y))

    @property
    def ship_galactic(self) -> GalacticPosition:
        """The ship's exact position in the galaxy."""
        return self.origin.to_galactic((self.ship.pos.x, self.ship.pos.y, 0.0))

    def _localise(self, sector: Sector) -> None:
        """Place a streamed sector's objects around the current origin."""
        for system in sector.systems:
            system.pos = self.local(system.galactic)
        fields: dict[str, Vector2] = {}
        for poi in sector.pois:
            poi.pos = self.local(poi.galactic)
            fields[poi.id] = poi.pos
        for rock in sector.asteroids:
            centre = fields.get(rock.parent)
            if centre is not None:
                rock.pos = centre + rock.rel

    def rebase(self, force: bool = False) -> Vector2 | None:
        """Move the floating origin to the ship when it has drifted far (or ``force``). Shifts every local
        position held by the world; returns the shift, or ``None`` when nothing moved."""
        ship = self.ship
        focus = (ship.pos.x, ship.pos.y, 0.0)
        if force:
            if ship.pos.length_squared() == 0.0:
                return None
            self.origin.origin = self.origin.origin.moved(focus)
            self.origin.rebases += 1
            moved = focus
        else:
            moved = self.origin.rebase(focus)
            if moved == (0.0, 0.0, 0.0):
                return None
        shift = Vector2(moved[0], moved[1])
        self.shift_local(shift)
        return shift

    def shift_local(self, shift: Vector2) -> None:
        """Subtract ``shift`` from every local position the world holds (the origin has already moved)."""
        ship = self.ship
        ship.pos -= shift
        ship.prev_pos -= shift
        if self.flown_pos is not None:
            self.flown_pos -= shift
        for enemy in self.combat.enemies:
            enemy.pos -= shift
            enemy.prev_pos -= shift
        for item in (*self.combat.bolts, *self.combat.loot, *self.bolts, *self.mining.fragments):
            item.pos -= shift
            prev = getattr(item, "prev_pos", None)
            if prev is not None:
                prev -= shift
        if self.mining_target is not None:
            self.mining_target.pos.update(self.mining_target.pos - shift)  # in place: the target is frozen
        if self.warp.active:
            self.warp.start -= shift
            self.warp.end -= shift
        for coord in self.streamer.loaded_coords():
            sector = self.streamer.peek(coord)
            if sector is not None:
                self._localise(sector)
        for track in self.pilots.values():
            for name in ("pos", "prev_pos"):
                v = getattr(track, name, None)
                if isinstance(v, Vector2):
                    v -= shift
        self.origin_shifts.append(Vector2(shift))

    def chart_here(self) -> None:
        g = self.galactic(self.ship.pos)
        self.nav.chart_around(g.x, g.y, self.scan_range_factor)

    @property
    def home_pos(self) -> Vector2 | None:
        """The home star, in local metres."""
        return None if self.home is None else self.local(self.home.galactic)

    @property
    def home_station(self) -> Body | None:
        if self.home is None:
            return None
        stations = contents_of(self.home).civil_stations
        return stations[0] if stations else None

    def start_position(self) -> Vector2:
        assert self.home is not None
        station = self.home_station
        home = self.local(self.home.galactic)
        if station is not None:
            pos = station.position(home, self.elapsed)
            parent = station.parent.position(home, self.elapsed) if station.parent is not None else home
            outward = pos - parent
            outward = outward.normalize() if outward.length_squared() > 0 else Vector2(1, 0)
            return pos + outward * (station.radius + STATION_START_OFFSET)
        # No station: start well clear of the star (inside its first planet's orbit).
        return home + Vector2(self.home.star.radius * HOME_START_RADII, 0)

    # Queries -------------------------------------------------------------------
    @property
    def current_sector(self) -> SectorCoord:
        g = self.galactic(self.ship.pos)
        return sector_of(g.x, g.y, self.galaxy_index)

    def nearby_sectors(self) -> list[Sector]:
        return list(self.streamer.active_sectors())

    def nearby_systems(self) -> list[StarSystem]:
        return [s for sector in self.nearby_sectors() for s in sector.systems]

    def system_contents(self, system: StarSystem) -> SystemContents:
        return contents_of(system)

    def current_system(self) -> StarSystem | None:
        """The system whose orbital region the ship is inside, if any."""
        for system in self.nearby_systems():
            limit = contents_of(system).extent + system.star.radius + 150
            if self.ship.pos.distance_squared_to(system.pos) < limit * limit:
                return system
        return None

    def nearest_world(self, max_distance: float | None = None) -> WorldReading | None:
        """Closest planet, moon or rogue planet whose surface is within ``max_distance``
        (default: the installed scanner's range)."""
        if max_distance is None:
            max_distance = self.scan_range
        best: WorldReading | None = None
        ship = self.ship.pos
        t = self.elapsed
        for system in self.nearby_systems():
            contents = contents_of(system)
            if ship.distance_to(system.pos) > contents.extent + max_distance:
                continue
            for planet in contents.planets:
                for body, kind in [(planet, "planet"), *((m, "moon") for m in planet.moons)]:
                    pos = body.position(system.pos, t)
                    d = ship.distance_to(pos) - body.radius
                    if d <= max_distance and (best is None or d < best.distance) and body.profile is not None:
                        best = WorldReading(body.id, body.name, kind, body.profile, max(0.0, d), pos,
                                            body.velocity(t), body.radius, body.seed)
        for poi in self.nearby_pois():
            if poi.kind == "rogue_planet":
                d = ship.distance_to(poi.pos) - poi.radius
                if d <= max_distance and (best is None or d < best.distance):
                    best = WorldReading(poi.id, poi.name, "rogue planet", rogue_planet_profile(poi.seed, poi.radius),
                                        max(0.0, d), Vector2(poi.pos), Vector2(), poi.radius, poi.seed)
        return best

    def nearby_pois(self) -> list[PointOfInterest]:
        return [p for sector in self.nearby_sectors() for p in sector.pois]

    def nearest_system(self) -> tuple[StarSystem, float] | None:
        """Closest star system within the loaded area, with the distance from the ship."""
        best: tuple[StarSystem, float] | None = None
        for system in self.nearby_systems():
            d = self.ship.pos.distance_to(system.pos)
            if best is None or d < best[1]:
                best = (system, d)
        return best

    def nearest_poi(self) -> tuple[PointOfInterest, float] | None:
        best: tuple[PointOfInterest, float] | None = None
        for poi in self.nearby_pois():
            d = max(0.0, self.ship.pos.distance_to(poi.pos) - poi.radius)
            if best is None or d < best[1]:
                best = (poi, d)
        return best

    # Simulation ---------------------------------------------------------------------
    def refresh_frame(self, blend: bool = False) -> None:
        """Find the ship's local frame (the station, planet or moon it works around) and its velocity.

        Called every step (``blend``: a change of frame fades in over ``FRAME_BLEND``), and whenever the
        world is built, restored or the ship is moved (straight into the frame). Until then the frame's
        velocity is zero, so ``rel_vel`` is the ship's whole orbital speed round the star (tens of km/s at
        real scale), and the first frame of a new flight or a load drew full-screen speed streaks and an
        11 km/s speed."""
        ship = self.ship
        before_id, before_vel = ship.frame_id, Vector2(ship.frame_vel)
        ship.frame_id, ship.frame_name, frame_vel, frame_accel = gravity.local_frame(
            self, ship.pos, ship.frame_id, ship.vel)
        if not blend:
            ship.frame_offset.update(0.0, 0.0)
            ship.frame_blend = 0.0
        elif ship.frame_id != before_id:
            ship.frame_offset.update(before_vel - frame_vel)  # from where the reference was (mid-blend too)
            ship.frame_blend = FRAME_BLEND
        if ship.frame_blend > 0.0:
            # Smoothstep from the old frame's velocity to the new one's; its rate joins the frame's acceleration.
            s = ship.frame_blend / FRAME_BLEND
            w = s * s * (3.0 - 2.0 * s)
            dw = -6.0 * s * (1.0 - s) / FRAME_BLEND
            frame_vel = frame_vel + ship.frame_offset * w
            frame_accel = frame_accel + ship.frame_offset * dw
            ship.frame_blend = max(0.0, ship.frame_blend - self.step_dt)
        ship.frame_vel.update(frame_vel)
        ship.frame_accel.update(frame_accel)
        # A planet or moon: its centre and pull, for flight assist's orbit keeping (stations: none; not while
        # blending into it, when the reference isn't yet the body's).
        ship.frame_gm = 0.0
        if ship.frame_id and ship.frame_blend <= 0.0 and self.find_station(ship.frame_id) is None:
            reading = self.find_world(ship.frame_id)
            if reading is not None and reading.profile is not None and reading.kind != "rogue planet":
                ship.frame_center.update(reading.position)
                ship.frame_gm = reading.profile.gravity * G0 * reading.radius ** 2

    def step(self, controls: ShipControls, dt: float) -> list[CollisionEvent]:
        """Advance one fixed step and return the collisions that happened."""
        self.elapsed += dt
        self.step_dt = dt
        systems = self.systems
        if systems.lost:
            controls = ShipControls()  # a wreck drifts
        elif not systems.can_thrust:
            controls = replace(controls, thrust=False, reverse=False, brake=False)  # tanks dry: turning only
        if not systems.can_fire_laser:
            controls = replace(controls, mine=False, fire=False)
        if self.warp.active or self.cruise.folded:
            controls = replace(controls, mine=False, fire=False, evade=False)
        warped = warp.step(self, dt) or cruise.step(self, controls, dt)
        if not warped:
            ship = self.ship
            ship.load_mass = systems.fuel.value * FUEL_MASS
            ship.gravity = gravity.acceleration(self, ship.pos)
            flown = self.flown_pos
            self.refresh_frame(blend=flown is not None and flown.distance_squared_to(ship.pos) < 1.0)
            ship.step(controls, dt)
        else:
            self.ship.effort = 0.0
        if not self.warp.in_warp:
            self.rebase()
        self.streamer.set_focus(self.current_sector)
        self.streamer.process(max_items=3 if warped else 1)
        self.mining.step_fragments(dt, self.ship.pos)
        events = [] if warped else self._collide()
        self.collisions += len(events)
        self.recent_events = events
        self.mining_events = self._mine(controls.mine, dt)
        self.weapon_events = self._fire(controls.fire, dt)
        self.civ_events = []
        self._update_environment()
        self._mining_offence()
        turning = (1 if controls.rotate_right else 0) - (1 if controls.rotate_left else 0)
        combat_events, hits = self.combat.step(self, dt, controls.evade, turning)
        self.combat_events = self.weapon_hits + combat_events
        self.weapon_hits = []
        self.traffic_events = self.traffic_hits + self.traffic.step(self, dt)
        self.traffic_hits = []
        self.steps += 1
        destroyed = [e.enemy_id for e in self.combat_events if isinstance(e, EnemyDestroyed)]
        self._story_kills += destroyed
        self.milestones.kills += len(destroyed)
        self.nav_events = self._step_jump(dt)
        self.planetfall_hold = max(0.0, self.planetfall_hold - dt)
        if self.planetfall_allowed and not warped and self.planetfall_hold <= 0.0:
            self.nav_events += self._check_planetfall()
        self.mission_events, self.pending_mission_events = self.pending_mission_events, []
        self.discovery_events = []
        if self.steps % SURVEY_CHECK_STEPS == 0:
            self.mission_events += self._check_surveys()
            self.mission_events += self._check_field_missions(dt * SURVEY_CHECK_STEPS)
            self._check_discoveries()
            self.chart_here()
            self.nav_events += self._check_waypoints()
            kills, self._story_kills = self._story_kills, []
            if self.story_running:
                self.story.step_world(self, dt * SURVEY_CHECK_STEPS, kills)
                self.sidequests.step_world(self, dt * SURVEY_CHECK_STEPS, kills)
        self.survival_events = hits + systems.step(dt, SystemsInput(
            thrusting=self.ship.thrusting, reversing=self.ship.reversing, braking=self.ship.braking,
            effort=self.ship.effort, laser_firing=self.laser.firing, impacts=tuple(e.impact_speed for e in events),
            insolation=self.insolation, scooping=self.scooping), self.ship.cargo)
        self.flown_pos = None if warped else Vector2(self.ship.pos)
        return events

    def _update_environment(self) -> None:
        ship = self.ship.pos
        self.star_distance = min((ship.distance_to(s.pos) - s.star.radius for s in self.nearby_systems()),
                                 default=None)
        self.insolation = sum(stellar.insolation(s.star, ship.distance_to(s.pos)) for s in self.nearby_systems())
        reading = self.nearest_world(SCOOP_ALTITUDE) if self.current_system() is not None else None
        self.scooping = reading is not None and reading.profile.planet_type == "gaseous"
        g = self.galactic(ship)
        owner = self.civs.owner_at(g.x, g.y)
        if owner is not self.territory:
            self.civ_events.append(TerritoryEntered(owner, self.territory))
            self.territory = owner
        if owner is not None and owner.id not in self.diplomacy.contacted and self.pending_contact != owner.id:
            self.pending_contact = owner.id
            self.civ_events.append(FirstContact(owner))

    # Stations and missions (SH-011) ---------------------------------------------------------
    def find_station(self, station_id: str):  # type: ignore[no-untyped-def]
        """``(system, station)`` for a station in the loaded area, or ``None``."""
        for system in self.nearby_systems():
            for station in contents_of(system).stations:
                if station.id == station_id:
                    return system, station
        return None

    def check_docking(self) -> DockingCheck:
        """Whether the ship can dock right now, and where."""
        ship = self.ship
        best = None
        for system in self.nearby_systems():
            contents = contents_of(system)
            if ship.pos.distance_to(system.pos) > contents.extent + DOCK_RANGE + 20:
                continue
            for station in contents.stations:
                d = ship.pos.distance_to(station.position(system.pos, self.elapsed)) - station.radius
                if d <= DOCK_RANGE and (best is None or d < best[0]):
                    best = (d, station, system)
        if best is None:
            return DockingCheck(False, "")
        station, station_system = best[1], best[2]
        relative = (ship.vel - station.velocity(self.elapsed)).length()
        distance = max(0.0, best[0])
        owner = self.civs.owner_at(station_system.galactic.x, station_system.galactic.y)
        if owner is not None and owner.id not in self.diplomacy.contacted:
            return DockingCheck(False, f"ANSWER THE {owner.species} HAIL BEFORE DOCKING", station.id, station.name,
                                distance)
        if owner is not None and self.diplomacy.standing(owner.id) <= HOSTILE_DOCKING:
            return DockingCheck(False, f"DOCKING DENIED: THE {owner.name} CONSIDER YOU HOSTILE", station.id,
                                station.name, distance)
        if relative > DOCK_SPEED:
            return DockingCheck(False, f"TOO FAST TO DOCK ({relative:.0f} > {DOCK_SPEED:.0f})", station.id,
                                station.name, distance)
        if self.systems.lost:
            return DockingCheck(False, "", station.id, station.name, distance)
        return DockingCheck(True, f"E: DOCK AT {station.name.upper()}", station.id, station.name, distance)

    def interaction_target(self) -> tuple[str, DockingCheck | LandingCheck]:
        """What E would do here: ``("dock", check)``, ``("land", check)`` or ``("none", check)``.
        When both a station and a world are in reach, the nearer one wins."""
        dock = self.check_docking()
        land = check_landing(self)
        if dock.station_id and land.target_id:
            reading = self.nearest_world(LANDING_ALTITUDE)
            world_distance = reading.distance if reading is not None else float("inf")
            return ("dock", dock) if dock.distance <= world_distance else ("land", land)
        if dock.station_id:
            return "dock", dock
        return ("land" if land.target_id or land.reason else "none"), land

    def place_beside_station(self, system, station) -> None:  # type: ignore[no-untyped-def]
        """Put the ship just outside a station, matching its motion and facing away from what it orbits
        (its planet, else the star), so the station is the nearest thing to dock or land at."""
        pos = station.position(system.pos, self.elapsed)
        centre = station.parent.position(system.pos, self.elapsed) if station.parent is not None else system.pos
        outward = pos - centre
        outward = outward.normalize() if outward.length_squared() > 0 else Vector2(1, 0)
        start = pos + outward * (station.radius + UNDOCK_OFFSET)
        self.ship.pos.update(start)
        self.ship.prev_pos.update(start)
        self.ship.vel.update(station.velocity(self.elapsed))
        self.ship.angle = self.ship.prev_angle = math.atan2(outward.y, outward.x)
        self.streamer.set_focus(self.current_sector)
        self.refresh_frame()

    def complete_mission(self, mission: Mission) -> int:
        """Pay out and close an active mission; returns the reward."""
        log = self.missions
        if mission not in log.active:
            raise ValueError("mission is not active")
        log.active.remove(mission)
        log.finish(mission, self.elapsed)
        self.credits += mission.reward
        if mission.civ_id in self.diplomacy.contacted:
            gain = max(MISSION_REPUTATION[0], min(MISSION_REPUTATION[1], mission.reward / 80))
            self.diplomacy.change(self.civs, mission.civ_id, gain)
        return mission.reward

    def abandon_mission(self, mission: Mission) -> None:
        if mission not in self.missions.active:
            raise ValueError("mission is not active")
        self.missions.active.remove(mission)
        if mission.kind == "courier":
            self.ship.cargo.remove(COURIER_ITEM, mission.quantity)
        if mission.kind == "rescue" and mission.progress >= RESCUE_SECONDS:
            self.ship.cargo.remove(CREW_ITEM, min(mission.quantity, self.ship.cargo.units(CREW_ITEM)))
        if mission.civ_id in self.diplomacy.contacted:
            self.diplomacy.change(self.civs, mission.civ_id, -ABANDON_REPUTATION)

    def _check_surveys(self) -> list[MissionCompleted]:
        surveys = [m for m in self.missions.active if m.kind == "survey"]
        if not surveys:
            return []
        reading = self.nearest_world()
        done = []
        for mission in surveys:
            if reading is not None and reading.id == mission.target_id:
                done.append(MissionCompleted(mission, self.complete_mission(mission)))
        return done

    def _check_field_missions(self, dt: float) -> list[MissionEvent]:
        """Exploration arrivals and rescues (checked every few steps; ``dt`` is the time since the last check)."""
        events: list[MissionEvent] = []
        ship = self.ship
        for mission in list(self.missions.active):
            if mission.kind == "explore":
                poi = self.find_poi(mission.target_id)
                if poi is not None and ship.pos.distance_to(poi.pos) - poi.radius <= CHART_RANGE:
                    events.append(MissionCompleted(mission, self.complete_mission(mission)))
            elif mission.kind == "rescue" and mission.progress < RESCUE_SECONDS and mission.target_pos is not None:
                wreck = self.local(Vector2(mission.target_pos))  # saved galactic
                distance = ship.pos.distance_to(wreck)
                if mission.ambush and not mission.sprung and distance < AMBUSH_RANGE:
                    mission.sprung = True
                    self.combat.spawn(self, "raiders", hash_ints(self.seed, len(mission.id), int(wreck.x)))
                    events.append(AmbushSprung(mission))
                if distance <= RESCUE_RANGE and ship.rel_speed <= RESCUE_SPEED:
                    mission.progress += dt
                    if mission.progress >= RESCUE_SECONDS:
                        if self.ship.cargo.can_fit(CREW_ITEM, mission.quantity):
                            self.ship.cargo.add(CREW_ITEM, mission.quantity)
                            mission.progress = RESCUE_SECONDS
                            events.append(CrewRescued(mission))
                        else:
                            mission.progress = 0.0
                            events.append(RescueBlocked(mission))
                elif mission.progress > 0:
                    mission.progress = 0.0  # drifted off: start again
        return events

    def find_poi(self, poi_id: str) -> PointOfInterest | None:
        for poi in self.nearby_pois():
            if poi.id == poi_id:
                return poi
        return None

    # Saving (SH-019) -------------------------------------------------------------------------------------
    def save_blocker(self) -> str:
        """Why the game can't be saved right now (``""`` if it can). Since 1.9.0 (the easier rules) the game saves
        anywhere: in warp, cruise or transit (``sim.snapshot`` settles the drive as if it had arrived), in a fight
        (the hostiles aren't saved) and while a jump charges (the charge is dropped). Only a disabled ship can't
        be saved: the save would load straight into the rescue."""
        if self.systems.lost:
            return "CAN'T SAVE A DISABLED SHIP"
        return ""

    # Planetfall (``sim.planet``) ----------------------------------------------------------------------------
    def _check_planetfall(self) -> list:
        from starbound_remastered.sim.planet import planetfall

        reading = planetfall.candidate(self)
        if reading is None or not self.enter_planetfall(reading):
            return []
        return [PlanetfallBegan(reading.id, reading.name)]

    def enter_planetfall(self, reading: WorldReading) -> bool:
        """Begin the six-axis descent to ``reading``'s world (``sim.planet.planetfall.enter``)."""
        from starbound_remastered.sim.planet import planetfall

        return planetfall.enter(self, reading)

    def leave_planetfall(self, hold: bool = False) -> bool:
        """Climb back out into the galaxy's plane (``sim.planet.planetfall.leave``). ``hold``: the pilot asked for
        the galaxy's drives or map from low over the world (the easier rules, 1.9.0: no climb out first), so
        planetfall waits ``PLANETFALL_HOLD`` seconds of flight before it can begin again."""
        from starbound_remastered.sim.planet import planetfall

        placed = planetfall.leave(self)
        if hold:
            self.planetfall_hold = PLANETFALL_HOLD
        return placed

    # The Solar System (``sim.sol``) ------------------------------------------------------------------------
    def enter_sol(self, now: float | None = None) -> None:
        """Arrive in Sol from this galaxy. The planar ship stays where it jumped out, for the way back. The Sol
        clock starts at the real date (``now``, a Unix time; default: the computer's clock) on the first
        visit and runs with the galaxy's afterwards."""
        import time

        from starbound_remastered.sim.sol import ephemeris
        from starbound_remastered.sim.sol.session import SolSession

        if self.sol_offset is None:
            start = ephemeris.clamp_epoch(ephemeris.from_unix(time.time() if now is None else now))
            self.sol_offset = start - self.elapsed
        self.combat.clear()
        self.bolts.clear()
        self.mining_target = None
        self.jump_charge, self.jump_leg = None, None
        self.ship.vel.update(0.0, 0.0)
        self.ship.spin = 0.0
        self.sol_course = False
        self.sol = SolSession.arriving(self.elapsed + self.sol_offset)
        if self.sol_history:  # back again: the prints left on the Moon are still there
            self.sol.restore_history(self.sol_history)  # type: ignore[attr-defined]

    def record_sol_sample(self, body_name: str, geology: str, lat: float, lon: float) -> None:
        """A rock sample from a body in Sol, for the journal (its worth is paid at a station like any
        discovery's)."""
        place = (f"{body_name.upper()} {abs(lat):.2f}°{'N' if lat >= 0 else 'S'} "
                 f"{abs(lon):.2f}°{'E' if lon >= 0 else 'W'}")
        self._discover(JournalEntry(f"sol:sample:{body_name.lower()}:{lat:.4f}:{lon:.4f}", "poi",
                                    f"{geology.upper()} SAMPLE", place, "SOL · MILKY WAY", self.elapsed,
                                    SOL_SAMPLE_VALUE))

    def record_heritage(self, name: str, text: str) -> None:
        """A historic spacecraft on the Moon, walked up to."""
        self._discover(JournalEntry(f"sol:heritage:{name.lower()}", "poi", name.upper(), text, "THE MOON · SOL",
                                    self.elapsed, SOL_LANDING_VALUE))

    def record_sol_system(self, system_name: str, distance_ly: float) -> None:
        """The first arrival in a star system of the Milky Way by the interstellar drive."""
        self._discover(JournalEntry(f"sol:system:{system_name.lower()}", "world", f"ARRIVED: {system_name.upper()}",
                                    f"{distance_ly:,.1f} LIGHT YEARS FROM THE SUN", "MILKY WAY", self.elapsed,
                                    SOL_SYSTEM_VALUE))

    def record_sol_observation(self, name: str, kind: str) -> None:
        """The first identification of an object through the telescope (``sim.telescope``)."""
        what = {"dso": "DEEP-SKY OBJECT", "star": "STAR", "system star": "STAR", "body": "BODY"}.get(kind, kind.upper())
        self._discover(JournalEntry(f"sol:observed:{name.lower()}", "world", f"OBSERVED: {name.upper()}",
                                    f"{what} IDENTIFIED THROUGH THE TELESCOPE", "MILKY WAY", self.elapsed,
                                    SOL_OBSERVATION_VALUE))

    def record_sol_boundary(self, name: str, au: float) -> None:
        """The first crossing of a boundary of the heliosphere, outwards."""
        self._discover(JournalEntry(f"sol:boundary:{name.lower()}", "world", f"{name.upper()} CROSSED",
                                    f"{au:.1f} AU FROM THE SUN", "SOL · MILKY WAY", self.elapsed, SOL_LANDING_VALUE))

    def record_sol_landing(self, body_name: str) -> None:
        self._discover(JournalEntry(f"sol:landing:{body_name.lower()}", "world", f"{body_name.upper()}: FIRST LANDING",
                                    "SET DOWN ON ITS SURFACE", "SOL · MILKY WAY", self.elapsed, SOL_LANDING_VALUE))

    def leave_sol(self) -> None:
        """Back to this galaxy, where the ship jumped out (``sol_offset`` keeps the two clocks together). In
        planetfall (a galaxy world's six-axis session, not Sol) it ends the descent instead: Sol's clock offset
        and its saved history are the real Sol's and must not be overwritten by the planet's session."""
        sol = self.sol
        if sol is None:
            return
        if self.planetfall is not None:
            self.leave_planetfall()
            return
        self.sol_offset = sol.t - self.elapsed  # type: ignore[attr-defined]
        self.sol_history = sol.history()  # type: ignore[attr-defined]
        self.sol = None
        self.ship.prev_pos.update(self.ship.pos)
        self.streamer.set_focus(self.current_sector)
        self.streamer.process(max_items=9)
        self.chart_here()
        # At rest in whatever frame it comes back to (a planet or station there has moved on meanwhile).
        self.refresh_frame()
        self.ship.vel.update(self.ship.frame_vel)

    # Navigation (SH-017) --------------------------------------------------------------------------------
    @property
    def scan_range_factor(self) -> float:
        """The sensor upgrade's multiplier, which also widens the charting radius."""
        return self.upgrades.effects().scan_range

    def _live_waypoint(self, waypoint: Waypoint) -> Waypoint:
        """The waypoint with its live (galactic) position, for worlds, stations and points of interest in the
        loaded area."""
        if waypoint.kind in ("system", "point"):
            return waypoint
        pos = self.galactic(self.waypoint_position(waypoint))
        return replace(waypoint, x=pos.x, y=pos.y)

    def waypoint_position(self, waypoint: Waypoint, at: float | None = None) -> Vector2:
        """Where a waypoint is now, in local metres: live for loaded worlds, stations and points of interest
        (``Waypoint.pos`` is galactic). ``at``: the simulation time (default now); the HUD passes
        ``render_time(alpha)`` so a marker on an orbiting body moves with the drawn, interpolated scene."""
        if waypoint.kind == "world":
            reading = self.find_world(waypoint.id, at)
            if reading is not None:
                return Vector2(reading.position)
        elif waypoint.kind == "station":
            found = self.find_station(waypoint.id)
            if found is not None:
                system, station = found
                return station.position(system.pos, self.elapsed if at is None else at)
        elif waypoint.kind == "poi":
            poi = self.find_poi(waypoint.id)
            if poi is not None:
                return Vector2(poi.pos)
        elif waypoint.kind == "field":
            found = self.find_field(waypoint.id, at)
            if found is not None:
                return found[1].position(found[0].pos, self.elapsed if at is None else at)
        return self.local(waypoint.pos)

    def route_plan(self) -> RoutePlan:
        """The route from the ship, in galactic coordinates."""
        spec = self.ship.spec
        return plan_route(self.galactic(self.ship.pos), [self._live_waypoint(w) for w in self.nav.route],
                          spec.max_speed, spec.thrust, self.systems.fuel_use)

    def sol_leg(self) -> Leg:
        """The intergalactic jump to the Milky Way's Sol, as a route leg (for the jump drive's events)."""
        from starbound_remastered.sim.sol.session import INTERGALACTIC_FUEL, JUMP_CHARGE

        here = self.galactic(self.ship.pos)
        return Leg("intergalactic", here, here, 0.0, INTERGALACTIC_FUEL, JUMP_CHARGE, "Sol (Milky Way)")

    def jump_status(self) -> tuple[Leg | None, str]:
        """The next jump on the route and ``""``, or ``None`` and why the drive can't jump now."""
        if self.sol_course:
            leg = self.sol_leg()
            if not self.sol_allowed:
                return None, "SOL IS SINGLE-PLAYER ONLY"
            if self.systems.lost:
                return None, "SHIP DISABLED"
            if self.systems.fuel.value < leg.fuel:
                return leg, f"NOT ENOUGH FUEL: THE INTERGALACTIC JUMP NEEDS {leg.fuel:.0f}"
            return leg, ""
        if not self.nav.route:
            return None, "NO ROUTE - SET ONE ON THE MAP (M)"
        plan = self.route_plan()
        leg = plan.legs[0] if plan.legs else None
        if leg is None or leg.kind != "jump":
            return None, "DESTINATION IN CRUISE RANGE - FLY THERE"
        if self.systems.lost:
            return None, "SHIP DISABLED"
        if self.systems.fuel.value < leg.fuel:
            return leg, f"NOT ENOUGH FUEL: JUMP NEEDS {leg.fuel:.0f}"
        return leg, ""

    # The story jump --------------------------------------------------------------------------------------
    def story_objective(self) -> tuple[str, Waypoint] | None:
        """``("STORY" | "SIDE QUEST", waypoint)``: the campaign's current objective, else the first side quest's
        with a place to go. Waypoints are galactic (a world or station's is its star's)."""
        runners: list[tuple[str, Any]] = []
        if self.story_running and self.story.enabled:
            runners.append(("STORY", self.story))
        runners += [("SIDE QUEST", q) for q in self.sidequests.active]
        for label, runner in runners:
            step = runner.current_step
            if step is None or not step.target:
                continue
            wp = runner.waypoint(step.target)
            if wp is None:
                raw = runner.targets.get(step.target)
                if raw is not None and "x" in raw:  # a civilisation to contact: its territory's centre
                    wp = Navigation.point_waypoint(raw["x"], raw["y"], raw.get("name", ""))
            if wp is not None:
                return label, wp
        return None

    def story_jump_status(self) -> tuple[Leg | None, str]:
        """The story jump to the current objective and ``""``, or why it can't go now."""
        found = self.story_objective()
        if self.sol is not None or self.planetfall is not None:
            return None, "STORY JUMPS ARE MADE FROM THE GALAXY'S PLANE"
        if found is None:
            return None, "NO STORY OR SIDE-QUEST OBJECTIVE TO JUMP TO"
        _, wp = found
        here = self.galactic(self.ship.pos)
        distance = here.distance_to(wp.pos)
        leg = Leg("story", here, Vector2(wp.pos), distance / SECTOR_SIZE, STORY_JUMP_FUEL, STORY_JUMP_CHARGE,
                  wp.name)
        if self.jump_charge is None and self._story_jump_arrived(wp):
            return None, "ALREADY AT THE OBJECTIVE"
        if self.systems.lost:
            return None, "SHIP DISABLED"
        if self.systems.fuel.value < leg.fuel:
            return leg, f"NOT ENOUGH FUEL: THE STORY JUMP NEEDS {leg.fuel:.0f}"
        return leg, ""

    def _story_jump_arrived(self, wp: Waypoint) -> bool:
        if wp.kind == "system":
            return self._waypoint_reached(wp)
        if wp.kind in ("world", "station", "poi"):
            loaded = (self.find_world(wp.id) if wp.kind == "world" else self.find_station(wp.id)
                      if wp.kind == "station" else self.find_poi(wp.id))
            return loaded is not None and self._waypoint_reached(wp)
        return self.ship.pos.distance_to(self.local(wp.pos)) <= ARRIVAL_RANGE

    def start_story_jump(self) -> str:
        """Begin charging a story jump to the current objective; returns why not, or ``""``."""
        if self.jump_charge is not None:
            return "JUMP DRIVE ALREADY CHARGING"
        if self.warp.active:
            return "CAN'T JUMP IN WARP"
        if self.cruise.active:
            return "DROP OUT OF CRUISE FIRST"
        leg, reason = self.story_jump_status()
        if leg is None or reason:
            return reason
        found = self.story_objective()
        assert found is not None
        self.jump_charge, self.jump_leg, self.story_jump_to = 0.0, leg, found[1]
        self.pending_nav_events.append(JumpStarted(leg))
        return ""

    @property
    def jump_charge_needed(self) -> float:
        """Seconds the charging jump takes to charge (for the HUD's bar)."""
        leg = self.jump_leg
        return leg.seconds if leg is not None and leg.kind in ("intergalactic", "story") else JUMP_CHARGE

    def _arrive_at_objective(self, wp: Waypoint, leg: Leg) -> None:
        """End a story jump beside the objective: alongside a station, in orbit around a world, just off a point
        of interest, or outside a system's orbits as an ordinary jump would."""
        self.advance_clock(leg.sectors * JUMP_SECONDS_PER_SECTOR)  # first: where things are on arrival
        ship = self.ship
        target = Vector2(wp.pos)
        if wp.kind in ("system", "point"):
            target = self.safe_arrival(target)
        self.relocate(target)
        self.streamer.set_focus(self.current_sector)
        ship.vel.update(0, 0)
        if wp.kind == "station" and (found := self.find_station(wp.id)) is not None:
            self.place_beside_station(*found)
        elif wp.kind == "world" and (reading := self.find_world(wp.id)) is not None:
            self._park_in_orbit(reading)
        elif wp.kind == "poi" and (poi := self.find_poi(wp.id)) is not None:
            out = Vector2(1, 0).rotate_rad(self.rng_angle(wp.id))
            ship.pos.update(Vector2(poi.pos) + out * (poi.radius + STORY_JUMP_GAP))
            ship.prev_pos.update(ship.pos)
            ship.angle = ship.prev_angle = math.atan2(-out.y, -out.x)
        self.rebase(force=True)
        self.refresh_frame()
        ship.vel.update(ship.vel if wp.kind in ("station", "world") else ship.frame_vel)

    @staticmethod
    def rng_angle(key: str) -> float:
        import zlib

        return (zlib.crc32(key.encode()) % 3600) / 3600 * 2 * math.pi

    def _park_in_orbit(self, reading: WorldReading) -> None:
        """Put the ship in a circular orbit ``STORY_JUMP_PARK`` above a world, on its sunward side, moving
        with it."""
        from starbound_remastered.sim.ship import G0

        ship = self.ship
        system = self.current_system()
        sun = system.pos if system is not None else reading.position + Vector2(1, 0)
        out = sun - reading.position
        out = out.normalize() if out.length_squared() > 0 else Vector2(1, 0)
        r = reading.radius + STORY_JUMP_PARK
        gm = max(0.05, float(reading.profile.gravity)) * G0 * reading.radius ** 2
        ship.pos.update(reading.position + out * r)
        ship.prev_pos.update(ship.pos)
        ship.vel.update(Vector2(reading.velocity) + out.rotate(90) * math.sqrt(gm / r))
        ship.angle = ship.prev_angle = math.atan2(out.y, out.x) + math.pi / 2
        self.streamer.set_focus(self.current_sector)

    def start_jump(self) -> str:
        """Begin charging the jump drive for the next jump leg; returns why not, or ``""``."""
        if self.jump_charge is not None:
            return "JUMP DRIVE ALREADY CHARGING"
        if self.warp.active:
            return "CAN'T JUMP IN WARP"
        if self.cruise.active:
            return "DROP OUT OF CRUISE FIRST"
        leg, reason = self.jump_status()
        if leg is None or reason:
            return reason
        self.jump_charge, self.jump_leg = 0.0, leg
        self.pending_nav_events.append(JumpStarted(leg))
        return ""

    def cancel_jump(self, reason: str = "JUMP CANCELLED") -> list[NavEvent]:
        if self.jump_charge is None:
            return []
        self.jump_charge, self.jump_leg, self.story_jump_to = None, None, None
        return [JumpCancelled(reason)]

    def _step_jump(self, dt: float) -> list[NavEvent]:
        events, self.pending_nav_events = self.pending_nav_events, []
        if self.jump_charge is None:
            return events
        assert self.jump_leg is not None
        story = self.jump_leg.kind == "story"
        _, reason = self.story_jump_status() if story else self.jump_status()
        if story and not reason:
            found = self.story_objective()
            if found is None or found[1].id != (self.story_jump_to.id if self.story_jump_to else ""):
                reason = "THE OBJECTIVE CHANGED"
        if reason:
            return events + self.cancel_jump(f"JUMP CANCELLED: {reason}")
        self.jump_charge += dt
        if self.jump_charge < self.jump_charge_needed:
            return events
        leg = self.jump_leg
        assert leg is not None
        self.jump_charge, self.jump_leg = None, None
        self._perform_jump(leg)
        return events + [JumpCompleted(leg)]

    def _perform_jump(self, leg: Leg) -> None:
        self.systems.fuel.value = max(0.0, self.systems.fuel.value - leg.fuel)
        if leg.kind == "intergalactic":
            self.enter_sol()
            return
        if leg.kind == "story":
            wp, self.story_jump_to = self.story_jump_to, None
            assert wp is not None
            self.combat.clear()
            self.bolts.clear()
            self.mining_target = None
            self._arrive_at_objective(wp, leg)
            self.chart_here()
            return
        target = self.safe_arrival(leg.end)
        ship = self.ship
        direction = leg.end - leg.start
        self.combat.clear()
        self.bolts.clear()
        self.mining_target = None
        self.relocate(target)
        ship.vel.update(0, 0)
        if direction.length_squared() > 0:
            ship.angle = ship.prev_angle = math.atan2(direction.y, direction.x)
        self.advance_clock(leg.sectors * JUMP_SECONDS_PER_SECTOR)
        self.streamer.set_focus(self.current_sector)
        self.streamer.process(max_items=9)
        self.chart_here()

    def move_beside_nearest_station(self, rings: int = 3) -> bool:
        """Move the ship beside the station nearest it (searching ``rings`` sectors out), or else just outside
        the nearest system. Returns ``False`` if there is no star system in reach at all."""
        here = self.galactic(self.ship.pos)
        sx, sy = sector_coords_of(here.x, here.y)
        best_station = best_system = None
        for ny in range(sy - rings, sy + rings + 1):
            for nx in range(sx - rings, sx + rings + 1):
                for system in self.nav.sector(nx, ny).systems:
                    d = here.distance_to(system.pos)
                    if contents_of(system).civil_stations and (best_station is None or d < best_station[0]):
                        best_station = (d, system)
                    if best_system is None or d < best_system[0]:
                        best_system = (d, system)
        chosen = best_station or best_system
        if chosen is None:
            return False
        system = chosen[1]
        self.relocate(Vector2(system.pos))
        self.streamer.clear()
        self.streamer.set_focus(self.current_sector)
        self.streamer.process(max_items=9)
        local = next((s for s in self.nearby_systems() if s.id == system.id), None)
        if local is None:
            return False
        stations = contents_of(local).civil_stations
        if best_station is not None and stations:
            self.place_beside_station(local, stations[0])
        else:
            edge = contents_of(local).extent + local.star.radius + STANDOFF_MARGIN
            self.ship.pos.update(local.pos + Vector2(edge, 0))
            self.ship.prev_pos.update(self.ship.pos)
            self.ship.vel.update(0, 0)
        self.rebase(force=True)
        return True

    def relocate(self, galactic: Vector2) -> None:
        """Put the ship at a galactic position (a jump, a load): the origin moves there with it."""
        self.ship.pos.update(self.local(galactic))
        self.ship.prev_pos.update(self.ship.pos)
        self.rebase(force=True)
        self.refresh_frame()

    def safe_arrival(self, pos: Vector2) -> Vector2:
        """Move a jump's arrival point (galactic) out of any star system's orbits and clear of solid bodies and
        fields."""
        pos = Vector2(pos)
        sx, sy = sector_coords_of(pos.x, pos.y)
        for nsy in range(sy - 1, sy + 2):
            for nsx in range(sx - 1, sx + 2):
                sector = self.nav.sector(nsx, nsy)
                for system in sector.systems:
                    limit = contents_of(system).extent + system.star.radius + STANDOFF_MARGIN / 3
                    if pos.distance_to(system.pos) < limit:
                        out = pos - system.pos
                        out = out.normalize() if out.length_squared() > 0 else Vector2(1, 0)
                        pos = system.pos + out * (contents_of(system).extent + system.star.radius + STANDOFF_MARGIN)
                for poi in sector.pois:
                    if pos.distance_to(poi.pos) < poi.radius + POI_STANDOFF:
                        out = pos - poi.pos
                        out = out.normalize() if out.length_squared() > 0 else Vector2(1, 0)
                        pos = poi.pos + out * (poi.radius + 1.5 * POI_STANDOFF)
        return pos

    def _check_waypoints(self) -> list[NavEvent]:
        route = self.nav.route
        if not route or not self._waypoint_reached(route[0]):
            return []
        waypoint = route.pop(0)
        return [WaypointReached(waypoint, not route)]

    def _waypoint_reached(self, waypoint: Waypoint) -> bool:
        ship = self.ship.pos
        if waypoint.kind == "system":
            system = self.current_system()
            return system is not None and system.id == waypoint.id
        if waypoint.kind == "poi":
            poi = self.find_poi(waypoint.id)
            return poi is not None and ship.distance_to(poi.pos) - poi.radius <= ARRIVAL_RANGE
        if waypoint.kind == "world":
            reading = self.find_world(waypoint.id)
            return reading is not None and reading.distance <= ARRIVAL_RANGE
        if waypoint.kind == "station" and self.find_station(waypoint.id) is None:
            return False  # not loaded yet
        if waypoint.kind == "field":
            found = self.find_field(waypoint.id)
            return found is not None and ship.distance_to(
                found[1].position(found[0].pos, self.elapsed)) <= found[1].radius + ARRIVAL_RANGE
        return ship.distance_to(self.waypoint_position(waypoint)) <= ARRIVAL_RANGE

    # Discoveries (SH-016) --------------------------------------------------------------------------
    def _location(self, pos: Vector2) -> str:
        """Where a local position is, for the journal."""
        g = self.galactic(pos)
        return f"SECTOR {sector_of(g.x, g.y, self.galaxy_index).label()}"

    def _discover(self, entry: JournalEntry) -> None:
        if self.journal.add(entry):
            self.discovery_events.append(entry)

    def _check_discoveries(self) -> None:
        """First sightings: the system we're in, the world we can scan, points of interest close by."""
        system = self.current_system()
        if system is not None and not self.journal.knows(system.id):
            star = system.star
            self._discover(JournalEntry(system.id, "system", system.name, f"{star.info.label.upper()} SYSTEM",
                                        self._location(system.pos), self.elapsed,
                                        SYSTEM_VALUE.get(star.star_class, 50)))
        reading = self.nearest_world()
        if reading is not None and not self.journal.knows(reading.id):
            profile = reading.profile
            value = WORLD_VALUE.get(profile.planet_type, 40)
            if any(d.resource == "biomass" for d in profile.deposits):
                value += LIFE_BONUS
            if profile.has_rings:
                value += RINGS_BONUS
            self._discover(JournalEntry(reading.id, "world", reading.name,
                                        f"{profile.type_label.upper()} WORLD, {profile.temperature_c:+d}C",
                                        self._location(reading.position), self.elapsed, value))
        ship = self.ship.pos
        for poi in self.nearby_pois():
            if not self.journal.knows(poi.id) and ship.distance_to(poi.pos) - poi.radius <= POI_DISCOVERY_RANGE:
                self._discover(JournalEntry(poi.id, "poi", poi.name, poi.label.upper(), self._location(poi.pos),
                                            self.elapsed, POI_VALUE.get(poi.kind, 50)))

    def mission_target_position(self, mission: Mission, at: float | None = None) -> Vector2 | None:
        """Where an active mission's next step is, if it is in the loaded area (``at``: as in
        ``waypoint_position``)."""
        if mission.kind == "rescue":
            if mission.progress < RESCUE_SECONDS and mission.target_pos is not None:
                return self.local(Vector2(mission.target_pos))
            target = mission.giver_id
        elif mission.kind == "explore":
            poi = self.find_poi(mission.target_id)
            return Vector2(poi.pos) if poi is not None else None
        else:
            target = mission.giver_id if mission.kind == "supply" else mission.target_id
        found = self.find_station(target)
        if found is not None:
            system, station = found
            return station.position(system.pos, self.elapsed if at is None else at)
        reading = self.find_world(target, at)
        return reading.position if reading is not None else None

    # Survival (SH-010) ------------------------------------------------------------------
    def start_repair(self) -> RepairRefused | None:
        """Begin a field repair with metal ore from the hold; returns the reason if refused."""
        return self.systems.start_repair(self.ship.cargo, self.ship.rel_speed)

    def stranded(self) -> bool:
        return self.systems.stranded(self.ship.cargo)

    def surface_visit(self, seconds: float, breathable: bool) -> None:
        """Effects of time spent landed: the reactor recharges, and breathable air refills the tanks."""
        self.systems.idle(seconds)
        if breathable:
            self.systems.oxygen.value = self.systems.oxygen.capacity

    def rescue(self) -> dict[str, int]:
        """Tow the ship back beside the home station. All resources in the hold are lost (the tug's fee
        and salvage); equipment, spare parts included, is kept. Returns what was lost."""
        cargo = self.ship.cargo
        self.towed_to = ""
        stays = self.sol is not None and self.frontier.active and self.planetfall is None \
            and self.sol.system == "sol"  # type: ignore[attr-defined]
        if stays:
            self._tow_in_sol()  # the Lunar Frontier's own tug
        elif self.sol is not None:
            self.leave_sol()  # the tug brings the ship home across the intergalactic gap too
        lost = {i: n for i, n in cargo.items.items() if i in RESOURCES}
        for item_id in lost:
            cargo.remove(item_id, lost[item_id])
        self.systems.restore()
        self.laser.heat, self.laser.overheated, self.laser.firing = 0.0, False, False
        self.bolts.clear()
        self.combat.clear()
        self.jump_charge, self.jump_leg = None, None
        if stays:
            return lost
        if self.home is not None:
            start = self.start_position()
            self.ship.pos.update(start)
            self.ship.prev_pos.update(start)
            self.rebase(force=True)
            station = self.home_station
            self.ship.vel.update(station.velocity(self.elapsed) if station is not None else Vector2())
        self.streamer.set_focus(self.current_sector)
        self.mining_target = None
        return lost

    def _tow_in_sol(self) -> None:
        """The programme's tug: to Port Selene once it has a habitat, else to the Earth. The mission stays."""
        from starbound_remastered.sim.sol import frontier
        from starbound_remastered.sim.sol.session import SolSession

        sol = self.sol
        history = sol.history()  # type: ignore[attr-defined]
        new = SolSession.arriving(sol.t)  # type: ignore[attr-defined]
        new.restore_history(history)
        self.sol = new
        self.towed_to = "EARTH ORBIT"
        if "habitat" in self.frontier.built:
            new.set_down(frontier.pad(frontier.BASE))
            new.target = "earth"
            self.towed_to = "PORT SELENE"
        self.frontier.work = None
        self.frontier.script("lf.tow")

    def _collide(self) -> list[CollisionEvent]:
        """Collisions along this step's path. With no speed limit the ship can cover many times its own size in
        a step, so the path is swept: each obstacle's first touch is solved for exactly.

        The sweep is relative to each obstacle's own motion over the step. At real scale a ship in an asteroid
        field moves hundreds of metres a step along with the rocks: swept against where the rocks end up, it
        "hit" every rock it was safely ahead of, and was dragged back to it or held against nothing.

        After a hit the rest of the step is flown with the new velocity, up to ``MAX_BOUNCES`` times."""
        ship = self.ship
        dt = self.step_dt
        end = Vector2(ship.pos)
        start = Vector2(ship.prev_pos)
        static, moving = self._collision_candidates(start, end)
        if not static and not moving:
            return []
        t = self.elapsed
        # (where it was at the step's start, its velocity, how far it moves in the step, touching distance)
        size = ship.spec.radius
        obstacles: list[tuple[Vector2, Vector2, Vector2, float]] = []
        for centre, radius, velocity in static:
            velocity = velocity or Vector2()
            obstacles.append((centre - velocity * dt, velocity, velocity * dt, radius + size))
        for body, system in moving:
            before = body.position(system.pos, t - dt)
            obstacles.append((before, body.velocity(t), body.position(system.pos, t) - before, body.radius + size))
        events: list[CollisionEvent] = []
        pos, move = start, end - start  # ``move``: what is left of the path from ``pos``
        done = 0.0  # share of the step flown
        for _ in range(MAX_BOUNCES):
            left = 1.0 - done
            first = None
            for obstacle in obstacles:
                before, _, travel, touch = obstacle
                hit = sweep_circle(pos - before - travel * done, move - travel * left, touch)
                if hit is not None and (first is None or hit < first[0]):
                    first = (hit, obstacle)
            if first is None:
                break
            hit, (before, velocity, travel, touch) = first
            pos = pos + move * hit
            done += left * hit
            ship.pos.update(pos)
            self._resolve(before + travel * done, touch - size, velocity, events, touching=True)
            pos = Vector2(ship.pos)
            move = ship.vel * dt * (1.0 - done)
        else:
            move = velocity * dt * (1.0 - done)  # wedged: finish the step riding along with the last one it touched
        ship.pos.update(pos + move)
        # Whatever it still overlaps at the step's end (it began the step inside, or was wedged): push it out.
        for before, velocity, travel, touch in obstacles:
            self._resolve(before + travel, touch - size, velocity, events)
        return events

    def _collision_candidates(self, start: Vector2, end: Vector2) -> tuple[list, list]:
        """What the ship could touch anywhere along ``start``-``end`` this step: static circles
        ``(centre, radius, velocity)`` and moving ones ``(body, system)`` (orbiting bodies and belt rocks)."""
        r = self.ship.spec.radius
        reach = r + 100  # margin: anything clearly out of range is skipped
        lo_x, hi_x = min(start.x, end.x) - reach, max(start.x, end.x) + reach
        lo_y, hi_y = min(start.y, end.y) - reach, max(start.y, end.y) + reach
        destroyed = self.mining.destroyed
        static: list[tuple[Vector2, float, Vector2 | None]] = []
        moving: list[tuple[Any, StarSystem]] = []
        for sector in self.nearby_sectors():
            for centre, radius in sector.obstacles(skip=destroyed):
                if lo_x - radius <= centre.x <= hi_x + radius and lo_y - radius <= centre.y <= hi_y + radius:
                    static.append((centre, radius, None))
            for system in sector.systems:
                self._system_candidates(system, start, end, moving)
        for fragment in self.mining.fragments:
            radius = fragment.radius
            if lo_x - radius <= fragment.pos.x <= hi_x + radius and lo_y - radius <= fragment.pos.y <= hi_y + radius:
                static.append((fragment.pos, radius, fragment.vel))
        return static, moving

    def _system_candidates(self, system: StarSystem, start: Vector2, end: Vector2, out: list) -> None:
        contents = contents_of(system)
        a, b = start.distance_to(system.pos), end.distance_to(system.pos)
        # The path's distances from the star lie within [near, far] (near can dip below both ends).
        far = max(a, b)
        seg = end - start
        near = min(a, b)
        if seg.length_squared() > 0:
            t = max(0.0, min(1.0, (system.pos - start).dot(seg) / seg.length_squared()))
            near = (start + seg * t).distance_to(system.pos)
        if near > contents.extent + 60:
            return  # the path stays outside this system's orbits
        r = self.ship.spec.radius
        for planet in contents.planets:
            band = planet.radius + r
            if planet.moons:
                band = max(band, planet.moon_extent + r)
            if near - band <= planet.orbit.radius <= far + band:
                out.append((planet, system))
                out.extend((moon, system) for moon in planet.moons)
        for station in contents.stations:
            parent = station.parent
            orbit = parent.orbit.radius if parent is not None and parent.parent is None else station.orbit.radius
            band = (station.orbit.radius + station.radius if parent is not None else station.radius) + r
            if parent is not None and parent.parent is not None:  # around a moon: follow the planet's band
                orbit, band = parent.parent.orbit.radius, parent.parent.moon_extent + station.orbit.radius + r
            if near - band <= orbit <= far + band:
                out.append((station, system))
        destroyed = self.mining.destroyed
        for belt in contents.belts:
            if belt.inner - r - 15 <= far and near <= belt.outer + r + 15:
                for rock in belt.rocks:
                    if near - rock.radius - r <= rock.orbit.radius <= far + rock.radius + r \
                            and rock.id not in destroyed:
                        out.append((rock, system))

    def _resolve(self, centre: Vector2, radius: float, velocity: Vector2,
                 events: list[CollisionEvent], touching: bool = False) -> None:
        """Push the ship out of a circle and bounce it off. ``touching``: the sweep put it exactly on the edge."""
        ship = self.ship
        contact = circle_contact(ship.pos, ship.vel, ship.spec.radius + (1e-3 if touching else 0.0), centre, radius,
                                 velocity)
        if contact is None:
            return
        # Leaning on a rock is not a string of impacts: no bounce, and little grip, so the ship slides off.
        gentle = contact.impact_speed < REST_SPEED
        resolve_against_static(ship.pos, ship.vel, contact, 0.0 if gentle else ship.spec.restitution,
                               friction=0.01 if gentle else 0.1, obstacle_vel=velocity)
        if contact.impact_speed > 5.0:
            events.append(CollisionEvent(Vector2(ship.pos - contact.normal * ship.spec.radius),
                                         contact.impact_speed))

    # Mining (SH-008) -----------------------------------------------------------------------
    def find_mining_target(self, max_range: float | None = None) -> MiningTarget | None:
        """The first asteroid (field rock, belt rock or fragment) along the beam's line, within range."""
        ship = self.ship
        direction = ship.heading
        origin = ship.pos + direction * ship.spec.radius
        reach = self.laser.range if max_range is None else max_range
        return self.rock_on_ray(origin, direction, reach)

    def rock_on_ray(self, origin: Vector2, direction: Vector2, reach: float,
                    pad: float = 0.0) -> MiningTarget | None:
        """The first asteroid or fragment hit by a ray (``direction`` normalised), within ``reach``.
        ``pad`` widens every rock (a bolt's radius)."""
        best: MiningTarget | None = None
        destroyed = self.mining.destroyed

        def consider(target_id: str, kind: str, pos: Vector2, vel: Vector2, radius: float, seed: int,
                     temperature: float | None, composition=None) -> None:  # type: ignore[no-untyped-def]
            nonlocal best
            if abs(pos.x - origin.x) > reach + radius or abs(pos.y - origin.y) > reach + radius:
                return
            hit = ray_circle(origin, direction, pos, radius + pad)
            if hit is None or hit > reach or (best is not None and hit >= best.distance):
                return
            comp = composition or composition_for(seed, radius, temperature)
            best = MiningTarget(target_id, kind, Vector2(pos), Vector2(vel), radius, seed, comp, hit)

        for sector in self.nearby_sectors():
            for rock in sector.asteroids:
                if rock.id not in destroyed:
                    consider(rock.id, "field", rock.pos, Vector2(), rock.radius, rock.seed, None)
            for system in sector.systems:
                contents = contents_of(system)
                d = origin.distance_to(system.pos)
                t = self.elapsed
                for belt in contents.belts:
                    if not belt.inner - reach <= d <= belt.outer + reach:
                        continue
                    temperature = round(equilibrium_temperature(system.star.star_class, (belt.inner + belt.outer) / 2))
                    for rock in belt.rocks:
                        if abs(rock.orbit.radius - d) <= reach + rock.radius and rock.id not in destroyed:
                            consider(rock.id, "belt", rock.position(system.pos, t), rock.velocity(t), rock.radius,
                                     rock.seed, temperature)
        for fragment in self.mining.fragments:
            consider(fragment.id, "fragment", fragment.pos, fragment.vel, fragment.radius, fragment.seed, None,
                     fragment.composition)
        return best

    def beam_end(self) -> Vector2:
        """Where the laser beam ends: on the target, or at full range."""
        ship = self.ship
        origin = ship.pos + ship.heading * ship.spec.radius
        target = self.mining_target
        return origin + ship.heading * (target.distance if target is not None else self.laser.range)

    def _mine(self, firing: bool, dt: float) -> list[MiningEvent]:
        laser = self.laser
        events: list[MiningEvent] = []
        if not laser.installed:
            self.mining_target = None
            return events
        self.mining_target = self.find_mining_target()
        target = self.mining_target
        laser.firing = firing and not laser.overheated
        if not laser.firing:
            laser.heat = max(0.0, laser.heat - laser.cool_rate * dt)
            laser.progress = 0.0 if not firing else laser.progress
            if laser.overheated and laser.heat <= laser.resume_heat:
                laser.overheated = False
            return events
        laser.heat += (laser.heat_rate if target is not None else laser.idle_heat_rate) * dt
        if laser.heat >= 100.0:
            laser.heat = 100.0
            laser.overheated = True
            laser.firing = False
            events.append(LaserOverheated())
            return events
        if target is None:
            laser.progress = 0.0
            return events
        laser.progress += laser.rate * dt
        hit = self.beam_end()
        cargo = self.ship.cargo
        mining = self.mining
        while laser.progress >= 1.0:
            laser.progress -= 1.0
            remaining = mining.remaining(target.id, target.composition)
            if remaining <= 0:
                break
            index = mining.mined.get(target.id, 0)
            resource_id = target.composition.resource_at(target.seed, index)
            mining.mined[target.id] = index + 1
            mining.cut += 1
            stored = cargo.add(resource_id, 1) == 1
            events.append(OreExtracted(resource_id, stored, Vector2(hit)))
            if not stored:
                events.append(CargoFull(resource_id))
            if remaining - 1 <= 0:
                pieces = mining.break_apart(target)
                events.append(AsteroidDepleted(target.id, Vector2(target.pos), target.radius, pieces))
                self.mining_target = None
                laser.progress = 0.0
                break
        return events

    # Combat support (SH-015) -------------------------------------------------------------------
    # Mining rigs (the miner update) ------------------------------------------------------------------------
    def find_field(self, field_id: str, at: float | None = None):  # type: ignore[no-untyped-def]
        """``(system, field)`` for a belt field in the loaded area, or ``None``."""
        for system in self.nearby_systems():
            for f in contents_of(system).fields():
                if f.id == field_id:
                    return system, f
        return None

    def belt_rock(self, rock_id: str):  # type: ignore[no-untyped-def]
        """``(system, belt, index, rock)`` for a galaxy belt rock in the loaded area, or ``None``."""
        belt_id, _, number = rock_id.rpartition(":r")
        if not number.isdigit():
            return None
        for system in self.nearby_systems():
            if not belt_id.startswith(system.id + ":"):
                continue
            for belt in contents_of(system).belts:
                if belt.id == belt_id and int(number) < len(belt.rocks):
                    return system, belt, int(number), belt.rocks[int(number)]
        return None

    def rig_position(self, rig: Rig, at: float | None = None) -> Vector2 | None:
        """Where a galaxy rig is now (on its rock), if its system is loaded."""
        if rig.place != "galaxy":
            return None
        found = self.belt_rock(rig.rock_id)
        if found is None:
            return None
        system, _, _, rock = found
        return rock.position(system.pos, self.elapsed if at is None else at)

    def _rigs_rock_near(self):  # type: ignore[no-untyped-def]
        """The nearest belt rock in a field that a rig could take: ``(distance, system, belt, index, rock)``."""
        from starbound_remastered.content.company import RIG_REACH

        return self.nearest_rig_rock(RIG_REACH)

    def nearest_rig_rock(self, reach: float = math.inf, free: bool = False):  # type: ignore[no-untyped-def]
        """The nearest galaxy belt rock big enough for a rig within ``reach`` of the ship (its surface):
        ``(gap, system, belt, index, rock)`` or ``None``. ``free``: leave out rocks spent or already rigged (the
        HUD's "anchor here" marker, 1.9.1). Only the belts of the system the ship is in are searched."""
        from starbound_remastered.content.company import RIG_MIN_ROCK

        ship, t, best = self.ship.pos, self.elapsed, None
        claimed = {r.rock_id for r in self.rigs.rigs} if free else set()
        for system in self.nearby_systems():
            contents = contents_of(system)
            d = ship.distance_to(system.pos)
            if not contents.belts or d > contents.extent + AU:
                continue
            for belt in contents.belts:
                if not belt.fields:
                    continue
                for i, rock in enumerate(belt.rocks):
                    limit = min(reach, best[0] if best is not None else math.inf)
                    if abs(rock.orbit.radius - d) > limit + rock.radius or rock.radius < RIG_MIN_ROCK \
                            or rock.id in self.mining.destroyed or rock.id in claimed:
                        continue
                    gap = ship.distance_to(rock.position(system.pos, t)) - rock.radius
                    if gap <= reach and (best is None or gap < best[0]):
                        best = (gap, system, belt, i, rock)
        return best

    def rig_interaction(self) -> tuple[str, Any, str]:
        """What the interact key would do with rigs here: ``("collect", rig, hint)``, ``("anchor", rock, hint)``
        or ``("", None, why-not or "")``."""
        from starbound_remastered.content.company import RIG_ITEM, RIG_REACH

        if self.sol is not None:
            return "", None, ""
        for rig in self.rigs.rigs:
            pos = self.rig_position(rig)
            if pos is not None and self.ship.pos.distance_to(pos) <= RIG_REACH + rig.rock_radius:
                self.rigs.update(self)
                what = "PACK UP THE RIG" if rig.worked_out and rig.spent(self.mining) and not rig.held else \
                    f"COLLECT {rig.held} ORE FROM THE RIG"
                return "collect", rig, what
        if self.ship.cargo.units(RIG_ITEM) <= 0:
            return "", None, ""
        near = self._rigs_rock_near()
        if near is None:
            return "", None, ""
        reason = self.rigs.can_anchor(self, near[4].id)
        return ("anchor", near, "ANCHOR A MINING RIG TO THIS ROCK") if not reason else ("", None, reason)

    @staticmethod
    def rig_composition(system, belt, rock) -> Composition:  # type: ignore[no-untyped-def]
        """A galaxy belt rock's make-up for a rig (the laser's, from the belt's temperature)."""
        temperature = round(equilibrium_temperature(system.star.star_class, (belt.inner + belt.outer) / 2))
        return composition_for(rock.seed, rock.radius, temperature)

    def anchor_rig(self, near) -> Rig:  # type: ignore[no-untyped-def]
        """Anchor a rig from the hold to a belt rock found by :meth:`rig_interaction`."""
        _, system, belt, i, rock = near
        f = belt.fields[i % len(belt.fields)]
        comp = self.rig_composition(system, belt, rock)
        g = system.galactic
        return self.rigs.anchor(self, place="galaxy", field_id=f.id, field_name=f.name, rock_id=rock.id,
                                rock_seed=rock.seed, rock_radius=rock.radius, composition=comp, system_id=system.id,
                                gx=g.x, gy=g.y)

    def near_station(self, distance: float) -> bool:
        ship = self.ship.pos
        for system in self.nearby_systems():
            contents = contents_of(system)
            if ship.distance_to(system.pos) > contents.extent + distance:
                continue
            for station in contents.stations:
                if ship.distance_to(station.position(system.pos, self.elapsed)) <= distance:
                    return True
        return False

    def rocks_near(self, pos: Vector2, reach: float) -> list[tuple[Vector2, float]]:
        """Field rocks and fragments within ``reach`` of ``pos`` (belt rocks are left out: they are sparse
        and enemies rarely fight inside belts)."""
        found = []
        destroyed = self.mining.destroyed
        for sector in self.nearby_sectors():
            for rock in sector.asteroids:
                if abs(rock.pos.x - pos.x) <= reach + rock.radius and abs(rock.pos.y - pos.y) <= reach + rock.radius \
                        and rock.id not in destroyed:
                    found.append((rock.pos, rock.radius))
        for fragment in self.mining.fragments:
            if fragment.pos.distance_to(pos) <= reach + fragment.radius:
                found.append((fragment.pos, fragment.radius))
        return found

    # Civilisations (SH-014) ------------------------------------------------------------------
    def _mining_offence(self) -> None:
        """Civilisations that dislike mining in their space lose patience as ore is taken."""
        civ = self.territory
        if civ is None or civ.id not in self.diplomacy.contacted or not temperament(civ.temperament).dislikes_mining:
            return
        taken = sum(1 for e in self.mining_events if isinstance(e, OreExtracted) and e.stored)
        if not taken:
            return
        before = self.diplomacy.mined_in.get(civ.id, 0)
        after = before + taken
        self.diplomacy.mined_in[civ.id] = after
        if before == 0:
            self.civ_events.append(MiningObjection(civ))
        offences = after // MINING_OFFENCE_UNITS - before // MINING_OFFENCE_UNITS
        if offences:
            self.diplomacy.change(self.civs, civ.id, -offences)

    def answer_first_contact(self, civ_id: str, answer: str) -> ContactOutcome:
        """Answer a civilisation's first hail; raises ``ValueError`` if refused (e.g. a gift you can't afford)."""
        civ = self.civs.by_id[civ_id]
        mood = temperament(civ.temperament)
        if civ_id in self.diplomacy.contacted:
            raise ValueError("already in contact")
        if answer not in mood.contact:
            raise ValueError(f"unknown answer {answer!r}")
        if answer == "gift":
            if self.credits < FIRST_CONTACT_GIFT:
                raise ValueError("NOT ENOUGH CREDITS")
            self.credits -= FIRST_CONTACT_GIFT
        self.diplomacy.make_contact(civ, mood.base_reputation)
        self._discover(JournalEntry(civ.id, "civilisation", civ.name,
                                    f"{body_plan(civ.body_plan).noun.upper()}, {civ.tech_label}",
                                    self._location(self.ship.pos), self.elapsed, CIVILISATION_VALUE))
        delta = float(mood.contact[answer])
        if answer == "charts" and delta > 0:
            delta *= min(1.5, 0.5 + len(self.discoveries) / 10)  # more charted worlds, more interest
        changes = self.diplomacy.change(self.civs, civ_id, delta)
        self.diplomacy.learn(civ_id)
        if self.pending_contact == civ_id:
            self.pending_contact = ""
        return ContactOutcome([mood.replies[answer]], changes)

    def can_talk(self, civ_id: str) -> bool:
        return self.territory is not None and self.territory.id == civ_id and civ_id in self.diplomacy.contacted

    def talk(self, civ_id: str, topic: str) -> ContactOutcome:
        """One exchange on the comms channel. Raises ``ValueError`` if refused."""
        civ = self.civs.by_id[civ_id]
        if not self.can_talk(civ_id):
            raise ValueError("OUT OF COMMS RANGE")
        diplomacy = self.diplomacy
        mood = temperament(civ.temperament)
        changes: dict[str, float] = {}
        if topic == "greet":
            last = diplomacy.last_greeting.get(civ_id)
            if last is not None and self.elapsed - last < GREETING_COOLDOWN:
                lines = ["WE HAVE ALREADY GREETED YOU."]
            else:
                diplomacy.last_greeting[civ_id] = self.elapsed
                changes = diplomacy.change(self.civs, civ_id, GREETING_REPUTATION)
                lines = [mood.greeting[-1].format(name=civ.name)]
            diplomacy.learn(civ_id)
        elif topic == "people":
            plan = body_plan(civ.body_plan)
            lines = [f"WE ARE THE {civ.species}, {plan.noun.upper()}.", plan.description.upper(),
                     f"WE ARE GOVERNED AS A {civ.government.upper()}.",
                     f"OUR WORKS ARE {civ.tech_label}. WE ARE {mood.adjective.upper()}."]
            home = civ.home
            lines.append(f"OUR HOME LIES AT SECTOR {home[0]:+d}:{home[1]:+d}.")
            diplomacy.learn(civ_id, COMPREHENSION_PER_EXCHANGE / 2)
        elif topic == "neighbours":
            known = [c for c in self.civs.civs if c.id != civ_id and c.id in diplomacy.contacted]
            lines = [f"THE {c.species}: {relation_label(self.civs.relation(civ_id, c.id))}." for c in known]
            unknown = len(self.civs.civs) - 1 - len(known)
            if unknown:
                lines.append(f"AND {unknown} PEOPLES YOU HAVE NOT MET.")
            diplomacy.learn(civ_id, COMPREHENSION_PER_EXCHANGE / 2)
        elif topic == "gift":
            if self.credits < TALK_GIFT:
                raise ValueError("NOT ENOUGH CREDITS")
            self.credits -= TALK_GIFT
            changes = diplomacy.change(self.civs, civ_id, mood.gift_factor * TALK_GIFT / 100)
            lines = [mood.replies["gift"]]
        else:
            raise ValueError(f"unknown topic {topic!r}")
        return ContactOutcome(lines, changes)

    # Pulse cannon (SH-013) ------------------------------------------------------------------
    def _fire(self, trigger: bool, dt: float) -> list[WeaponEvent]:
        cannon = self.cannon
        events: list[WeaponEvent] = []
        cannon.timer = max(0.0, cannon.timer - dt)
        alive: list[Bolt] = []
        # Paths are tested in the local frame: a bolt fired in orbit moves hundreds of metres a step along with
        # everything round it, and only its motion past them can hit. (Rocks have moved this step; the enemies,
        # stepped later, haven't.)
        carry = self.ship.frame_vel * dt
        for bolt in self.bolts:
            bolt.age += dt
            step = bolt.vel * dt
            path = step - carry
            length = path.length()
            if bolt.age > BOLT_LIFETIME:
                continue
            if length == 0:  # not moving relative to its surroundings (or a zero step): nothing to hit
                bolt.pos += step
                alive.append(bolt)
                continue
            direction = path / length
            target = self.rock_on_ray(bolt.pos + carry, direction, length, BOLT_RADIUS)
            enemy_hit = self.combat.hit_enemy_on_ray(bolt.pos, direction, length, BOLT_RADIUS)
            if enemy_hit is not None and (target is None or enemy_hit[1] < target.distance):
                enemy, distance = enemy_hit
                self.weapon_hits += self.combat.damage_enemy(self, enemy, bolt.damage,
                                                             bolt.pos + direction * distance)
                continue
            bystander = self.traffic.hit_on_ray(bolt.pos, direction, length, BOLT_RADIUS)
            if bystander is not None and (target is None or bystander[1] < target.distance):
                self.traffic_hits.append(self.traffic.shot(self, bystander[0], bolt.pos + direction * bystander[1]))
                continue
            if target is None:
                bolt.pos += step
                alive.append(bolt)
                continue
            hit = bolt.pos + carry + direction * target.distance
            events.append(BoltHit(Vector2(hit), bolt.damage))
            events += self._damage_rock(target, bolt.damage)
        self.bolts = alive
        # Fired after the others move: a new bolt leaves the muzzle where the ship is now.
        ship = self.ship
        if trigger and cannon.installed and cannon.timer <= 0 and self.systems.energy.value >= cannon.energy:
            self.systems.energy.add(-cannon.energy)
            cannon.timer = cannon.cooldown
            muzzle = ship.pos + ship.heading * (ship.spec.radius + 2)
            if len(self.bolts) >= MAX_BOLTS:
                self.bolts.pop(0)
            direction = self.combat.assisted_aim(muzzle, ship.vel, ship.heading, cannon.speed, dt)
            self.bolts.append(Bolt(Vector2(muzzle), ship.vel + direction * cannon.speed, cannon.damage))
            events.append(WeaponFired(Vector2(muzzle)))
        return events

    def _damage_rock(self, target: MiningTarget, damage: float) -> list[WeaponEvent]:
        mining = self.mining
        taken = mining.damage.get(target.id, 0.0) + damage
        if taken < target.radius * INTEGRITY_PER_RADIUS:
            mining.damage[target.id] = taken
            return []
        if self.mining_target is not None and self.mining_target.id == target.id:
            self.mining_target = None
        pieces = mining.break_apart(target)
        return [RockShattered(target.id, Vector2(target.pos), target.radius, pieces)]

    # Surface visits (SH-007) ------------------------------------------------------------
    def find_world(self, world_id: str, at: float | None = None) -> WorldReading | None:
        """Look up a planet, moon or rogue planet in the loaded area by id, at the current time (or ``at``)."""
        t = self.elapsed if at is None else at
        for system in self.nearby_systems():
            for planet in contents_of(system).planets:
                for body, kind in [(planet, "planet"), *((m, "moon") for m in planet.moons)]:
                    if body.id == world_id and body.profile is not None:
                        pos = body.position(system.pos, t)
                        return WorldReading(body.id, body.name, kind, body.profile,
                                            self.ship.pos.distance_to(pos) - body.radius, pos,
                                            body.velocity(t), body.radius, body.seed)
        for poi in self.nearby_pois():
            if poi.id == world_id:
                return WorldReading(poi.id, poi.name, "rogue planet", rogue_planet_profile(poi.seed, poi.radius),
                                    self.ship.pos.distance_to(poi.pos) - poi.radius, Vector2(poi.pos), Vector2(),
                                    poi.radius, poi.seed)
        return None

    def changes_for(self, region_id: str) -> RegionChanges:
        return self.region_changes.setdefault(region_id, RegionChanges())

    def record_discovery(self, discovery: Discovery) -> bool:
        """Store a discovery; returns ``False`` if it was already known."""
        if discovery.id in self.discoveries:
            return False
        self.discoveries[discovery.id] = discovery
        self._discover(JournalEntry(discovery.id, "structure", discovery.name.upper(),
                                    f"ON {discovery.world_name.upper()}: {discovery.finding.upper()}",
                                    self._location(self.ship.pos), discovery.time, STRUCTURE_VALUE))
        return True

    def bank_samples(self, carried: dict[str, int], world_id: str = "") -> dict[str, int]:
        """Move surface samples into the cargo hold; returns what did not fit. Samples from ``world_id``
        count towards scientific survey missions there (SH-016), stored or not."""
        if any(amount < 0 for amount in carried.values()):
            raise ValueError("sample amounts cannot be negative")
        brought = sum(carried.values())
        for mission in list(self.missions.active):
            if mission.kind == "science" and world_id and mission.target_id == world_id and brought:
                mission.progress += brought
                if mission.progress >= mission.quantity:
                    self.pending_mission_events.append(MissionCompleted(mission, self.complete_mission(mission)))
        left: dict[str, int] = {}
        for resource_id, amount in carried.items():
            stored = self.ship.cargo.add(resource_id, amount)
            if stored < amount:
                left[resource_id] = amount - stored
        return left

    def advance_clock(self, seconds: float) -> None:
        """Let time pass without flying (orbits keep moving while the player is on a surface)."""
        if seconds < 0:
            raise ValueError("time cannot run backwards")
        self.elapsed += seconds

    def place_after_takeoff(self, world_id: str, region: int) -> bool:
        """Put the ship just above ``world_id`` on the side of ``region``. Returns ``False`` if not found."""
        from starbound_remastered.sim.landing import takeoff_state

        reading = self.find_world(world_id)
        if reading is None:
            return False
        pos, vel, angle = takeoff_state(reading.position, reading.velocity, reading.radius, region)
        self.ship.pos.update(pos)
        self.ship.prev_pos.update(pos)
        self.ship.vel.update(vel)
        self.ship.angle = self.ship.prev_angle = angle
        self.streamer.set_focus(self.current_sector)
        return True

    def render_time(self, alpha: float) -> float:
        """Simulation time matching the interpolated render state (orbits are functions of time)."""
        return self.elapsed - (1.0 - alpha) * self.step_dt

    def distance_to_home(self) -> float:
        return math.inf if self.home is None else self.ship.pos.distance_to(self.local(self.home.galactic))
