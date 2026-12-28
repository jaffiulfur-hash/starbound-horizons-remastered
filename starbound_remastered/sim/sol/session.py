"""A flight in the Solar System: the 6DOF ship among the real bodies, with time warp and the warp drive.

The planar galaxy (``sim.world.SpaceWorld``) keeps everything that is the player's (the ship's fittings,
cargo, gauges, credits, story, journal); :class:`SolSession` holds only what is spatial in Sol and is
stepped instead of the planar world while the ship is here (``SpaceWorld.sol``).

**Time.** ``t`` is TT seconds since J2000 (``sim.sol.ephemeris``). The galaxy's clock advances with it,
time warp included, so one timeline runs everywhere.

**Time warp** (``WARP_LEVELS``) runs the simulation faster without changing it: each frame is cut into as
many leapfrog substeps as the reference body's orbital timescale needs (``SUBSTEP_SHARE`` of it, at most
``MAX_SUBSTEPS``; past that the warp level is lowered). Above ``PHYSICS_WARP`` the ship is on rails: no
thrust, no computer; a thrust key drops the warp to normal. Warp stops by itself on entering an
atmosphere, near a surface, on a sphere-of-influence change, near the ephemeris' validity limit, and
when warp drive or jump drive engage. Life support, power and repairs keep the normal clock, so a warped
month does not suffocate the crew. Fuel is spent only by burns. Here the ship's life support is a closed
loop (``sim.survival.CLOSED_LOOP_RECOVERY``): a full cabin tank lasts about 12 real hours instead of the
galaxy's 15 minutes, as long as there is power.

**The warp drive** (``WarpTrip``) is faster-than-light travel and is kept outside the physics: aligned on a
body, the ship spools up, leaves normal space, and drops out ``exit_distance`` from the body's centre into
a circular orbit around it. The path's distance shrinks geometrically (the same logarithmic travel as the
galaxy's warp drive, ``sim.warp``), so Mercury and Pluto are both seconds away. A body in the way refuses
the trip.

**Surfaces.** The Moon has its terrain, the other solid bodies their IAU ellipsoids
(``sim.sol.landing``). The ship meets the ground on its landing gear (spring-damper struts with friction)
or its hull, the forces and torques acting on the 6DOF body; struts hit faster than their rating, and the
hull, are damaged. A ship still on the ground is held in the body's rotating frame. Gas giants have no
surface: deeper than ``CRUSH_HEIGHTS`` scale heights below the 1 bar level the pressure crushes the hull.
Diving into the Sun is fatal.

**Hover** (a hold mode, with flight assist): the computer keeps the ship level, holds the vertical speed
the strafe up/down keys ask for (zero: a hover) against gravity, and stops sideways drift.

**Air.** Drag ``½ ρ v² C_d A`` against the air co-rotating with the body (isothermal exponential profiles,
``sim.sol.bodies.Atmosphere``) and Sutton-Graves stagnation heating, which damages the hull past
``HEAT_LIMIT``. In a giant's thin upper air the scoop refuels in proportion to the mass flow through it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

from starbound_remastered.core.units import AU, C, LIGHT_YEAR
from starbound_remastered.sim.sol import belts, ephemeris, landing, outer, systems, terrain
from starbound_remastered.sim.sol.bodies import BY_ID, Body
from starbound_remastered.sim.sol.ephemeris import Vec3
from starbound_remastered.sim.sol.flight import (
    Controls6,
    Performance,
    Quat,
    Ship6,
    TORQUE_SHARE,
    from_axes,
    hold_direction,
    qconj,
    qmul,
    qrotate,
)
from starbound_remastered.sim.sol.system import (
    BodyNow,
    SystemSnapshot,
    brightest_star,
    gravity,
    insolation,
    interpolate,
    reference_body,
    sunlit_fraction,
    surface_radius,
)

WARP_LEVELS: tuple[int, ...] = (1, 5, 10, 50, 100, 1_000, 10_000, 100_000)
PHYSICS_WARP = 10  # the highest warp at which the ship can thrust
SUBSTEP_SHARE = 1.0 / 400.0  # substep length as a share of the reference orbit's timescale 2π sqrt(r³/GM)
MAX_SUBSTEPS = 240
MAX_STEP = 1.0 / 60.0  # s: the longest substep at normal speed
#: Contact.
CONTACT_RANGE = 40.0  # m above the ground: closer, the ground's push is computed
TERRAIN_ALTITUDE = 2.0e5  # m: closer to the Moon, altitude is over its terrain
HOVER_RANGE = 5.0e4  # m: the hover hold works below this
AUTOLAND_RANGE = 4.0e5  # m: the autoland takes the ship down from below this (planetfall begins at 300 km)
AIRBORNE_AFTER = 0.5  # s off the ground before the next contact is a new touchdown
CRUSH_HEIGHTS = 3.0
CRUSH_DAMAGE = 40.0  # hull per second
#: Air.
DRAG_COEFFICIENT = 1.1
NOSE_RADIUS = 3.0  # m, for stagnation heating
SUTTON_GRAVES = 1.7415e-4  # kg^0.5 m^-1 (air; used for every atmosphere)
HEAT_LIMIT = 4.0e5  # W/m² the hull takes indefinitely
HEAT_DAMAGE = 3.0  # hull per second at twice the limit
PHYSICAL_TOP_HEIGHTS = 25.0  # air thinner than e^-25 of the reference density is ignored
SCOOP_FLOW = 1.0e-8 * 2.0e4  # kg/m² per second of mass flow that fills the scoop at its full rate
SCOOP_RATE = 3.0  # fuel per second at full flow (``sim.survival.SCOOP_RATE``)
#: Warp drive.
ALIGN_ANGLE = 0.14  # rad
SPOOL_SECONDS = 0.9
WARP_ENERGY = 12.5  # halved in 1.9.0 (the easier rules), as the galaxy's
WARP_MIN = 2.0e4  # m
SUN_EXIT_RADII = 20.0
#: Intergalactic jump back to the galaxy.
JUMP_CHARGE = 8.0  # s
INTERGALACTIC_FUEL = 20.0  # halved in 1.9.0
#: Where the ship arrives from the galaxy: this far from the Earth, on its sunlit side.
ARRIVAL_DISTANCE = 6.0e8
#: The interstellar drive (between the systems of ``sim.sol.systems``): faster-than-light travel kept outside the
#: physics like the warp drive. It (and the intergalactic jump) charges anywhere: since 1.8.2 no gravity well holds
#: it, and since 1.9.0 the warp drive works inside an atmosphere too.
VOYAGE_CHARGE = 6.0  # s
VOYAGE_GRAVITY_LIMIT = 0.1  # m/s²: arrival points stay this clear of planets' wells (no longer a drive limit)
VOYAGE_ENERGY = 20.0  # halved in 1.9.0
#: The floating frame: past this distance from the session's origin the origin moves to the ship (float64 keeps
#: about 2 mm here), and within ``HOME_DISTANCE`` of the barycentre it returns there.
REBASE_DISTANCE = 1.0e13
HOME_DISTANCE = 5.0e12
REBASE_STEP = 2.0 ** 24  # m: the origin moves in exact multiples of this
#: Tides: the difference in gravity along the hull (m/s² over ``TIDAL_LENGTH``) the structure takes.
TIDAL_LENGTH = 20.0
TIDAL_LIMIT = 50.0
TIDAL_DAMAGE = 20.0  # hull per second at twice the limit

LASER_NOSE = 8.0  # m ahead of the ship's centre the mining laser leaves the nose


def galaxy_date(t: float) -> str:
    """The galaxy's clock (seconds since the flight began) as a mission day and time."""
    t = max(0.0, t)
    day = int(t // 86_400)
    rest = t - day * 86_400
    return f"DAY {day + 1}, {int(rest // 3600):02d}:{int(rest % 3600 // 60):02d}"


def voyage_seconds(distance: float) -> float:
    """How long the interstellar drive takes for ``distance`` metres (gameplay: logarithmic in distance)."""
    return 8.0 + 3.0 * math.log10(1.0 + distance / LIGHT_YEAR)


def voyage_fuel(distance: float) -> float:
    return 4.0 + 3.0 * math.log10(1.0 + distance / LIGHT_YEAR)  # halved in 1.9.0


# Events -------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class SolEvent:
    text: str
    kind: str = "info"  # info, good, warning, danger


@dataclass(frozen=True)
class Touchdown(SolEvent):
    speed: float = 0.0
    body: str = ""


@dataclass(frozen=True)
class WarpDropped(SolEvent):
    pass


@dataclass(frozen=True)
class Callout(SolEvent):
    """The radar altitude crossing a callout on the way down."""

    altitude: float = 0.0


@dataclass(frozen=True)
class GroundContact(SolEvent):
    """Something new touched the ground (a pad or the hull), with its speed into the ground."""

    speed: float = 0.0
    part: str = ""
    point: Vec3 = (0.0, 0.0, 0.0)  # where, relative to the ship (ecliptic)


@dataclass(frozen=True)
class JumpOut(SolEvent):
    pass


# Warp drive ----------------------------------------------------------------------------------------------
@dataclass
class WarpTrip:
    target: str
    phase: str = "align"  # align, spool, travel
    timer: float = 0.0
    duration: float = 0.0
    start_distance: float = 0.0
    exit_distance: float = 0.0
    direction: Vec3 = (1.0, 0.0, 0.0)  # from the target towards the ship (fixed at engagement)
    fuel: float = 0.0
    progress: float = 0.0
    speed: float = 0.0  # m/s along the path, for the HUD
    #: To an asteroid field: the way out from its centre to its Vanecroft depot (1.9.0). The path swings round
    #: (through ``mid``) so the ship drops out on the depot's side, within docking reach.
    arrive: Vec3 | None = None
    mid: Vec3 = (0.0, 0.0, 1.0)
    #: To a site on the ground (the Lunar Frontier): the drive ends at rest over it. ``hop``: from low over the same
    #: body or from its ground, an arc over the surface from ``hop[0]`` to ``hop[1]`` (body-fixed points).
    label: str = ""
    site: bool = False
    hop: tuple[Vec3, Vec3] | None = None

    def heading(self, s: float) -> Vec3:
        """From the target towards the ship at path share ``s`` (0 at engagement, 1 at the drop-out)."""
        if self.arrive is None:
            return self.direction
        a, m, b = self.direction, self.mid, self.arrive
        k0, k1, k2 = (1 - s) ** 2, 2 * s * (1 - s), s * s
        return _unit((k0 * a[0] + k1 * m[0] + k2 * b[0], k0 * a[1] + k1 * m[1] + k2 * b[1],
                      k0 * a[2] + k1 * m[2] + k2 * b[2]))


def _swing(a: Vec3, b: Vec3) -> Vec3:
    """A direction to pass through on the way round from ``a`` to ``b``."""
    both = _add(a, b)
    if _len(both) > 0.2:
        return _unit(both)
    side = _cross(a, (0.0, 0.0, 1.0))
    return _unit(side if _len(side) >= 0.2 else _cross(a, (1.0, 0.0, 0.0)))


def _dist_over(a: Vec3, b: Vec3, radius: float) -> float:
    """Metres over the ground between two directions."""
    return math.acos(max(-1.0, min(1.0, _dot(_unit(a), _unit(b))))) * radius


# The Lunar Frontier's flights to a site (gameplay, like the warp drive).
SITE_ARRIVAL = 3.0e3  # m over the ground where a site trip ends
CLEAR_HEIGHT = 3.0e4  # m: lower than this, a course to another world lifts the ship to orbit first
SITE_HERE = 300.0  # m
SITE_STEER = 2.5e4  # m from the site the autoland steers in from
HOP_RANGE = 6.0e6  # m from the Moon's centre: a hop; farther, the warp drive
HOP_FUEL = 1.0
HOP_SECONDS = 7.0
HOP_SECONDS_ROUND = 9.0  # more, for half way round the Moon
HOP_HEIGHT = 2.0e5  # m
STAND_HEIGHT = 3.6  # m from the ground to the ship's centre on its gear
DAY_SECONDS = 86400.0


def exit_distance(b: Body) -> float:
    """Where the warp drive drops out: from the body's centre, clear of its air, in a high orbit; by a black
    hole or a neutron star far outside the reach of its tides; outside an asteroid field, in sight of it."""
    if b.field:
        return belts.FIELD_EXIT
    if b.kind in ("black hole", "neutron star"):
        return 1.0e8
    if b.kind == "white dwarf":
        return max(b.radius * 200.0, 5.0e7)
    if b.kind in ("giant", "supergiant"):
        return b.radius * 3.0
    if b.stellar:
        return b.radius * SUN_EXIT_RADII
    air = b.atmosphere.top if b.atmosphere is not None and b.atmosphere.surface_density > 0 else 0.0
    rings = b.rings.outer * 1.15 if b.rings is not None and b.rings.bands[-1][2] > 0.1 else 0.0
    return max(b.radius + max(0.5 * b.radius, 3.0 * air, 2.0e5), rings)


def terrain_detail(altitude: float) -> float:
    from starbound_remastered.sim.sol.terrain import detail_for

    return detail_for(altitude)


def warp_seconds(distance: float) -> float:
    from starbound_remastered.sim import warp as galaxy_warp

    return galaxy_warp.warp_seconds(distance)


def warp_fuel(distance: float) -> float:
    from starbound_remastered.sim import warp as galaxy_warp

    return galaxy_warp.warp_fuel(distance)


@dataclass
class Voyage:
    """A trip by the interstellar drive to another system: charging, then travelling outside normal space."""

    destination: str
    phase: str = "charge"  # charge, travel
    timer: float = 0.0
    duration: float = 0.0
    distance: float = 0.0  # m between the systems
    fuel: float = 0.0
    start: Vec3 = (0.0, 0.0, 0.0)  # where it left from (the source system's barycentre frame)
    direction: Vec3 = (1.0, 0.0, 0.0)  # ecliptic, towards the destination
    progress: float = 0.0
    speed: float = 0.0  # m/s, apparent


@dataclass(frozen=True)
class Arrived(SolEvent):
    """The interstellar drive dropped out in another system."""

    system: str = ""


# The session ---------------------------------------------------------------------------------------------
@dataclass
class Landed:
    body: str
    rel: Vec3  # body-fixed position (m)
    q_rel: tuple[float, float, float, float]  # ship orientation relative to the body's axes


def _sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _add(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _scale(a: Vec3, k: float) -> Vec3:
    return (a[0] * k, a[1] * k, a[2] * k)


def _dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a: Vec3, b: Vec3) -> Vec3:
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _len(a: Vec3) -> float:
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def _unit(a: Vec3) -> Vec3:
    n = _len(a)
    return (1.0, 0.0, 0.0) if n == 0 else (a[0] / n, a[1] / n, a[2] / n)


def _body_quat(axes) -> tuple[float, float, float, float]:  # type: ignore[no-untyped-def]
    """The quaternion turning body-fixed vectors into ecliptic ones (columns = the axes' rows)."""
    return from_axes(axes[0], axes[2])


class _Frame:
    """A substep's view of the bodies: the step's end snapshot, but each body's axes at the substep's own time.
    A world turning fast (a galaxy planet's surface moves at hundreds of m/s) moves tens of metres under the
    ship within one frame, so ground contact and a parked ship must turn with it substep by substep."""

    __slots__ = ("snap", "t", "_now")

    def __init__(self, snap: SystemSnapshot, t: float) -> None:
        self.snap = snap
        self.t = t
        self._now: dict[str, BodyNow] = {}

    def __getitem__(self, body_id: str) -> BodyNow:
        now = self._now.get(body_id)
        if now is None:
            b = self.snap[body_id]
            now = BodyNow(b.body, b.pos, b.vel, ephemeris.orientation(b.body, self.t))
            self._now[body_id] = now
        return now

    def __getattr__(self, name: str):  # type: ignore[no-untyped-def]
        return getattr(self.snap, name)


@dataclass
class SolSession:
    t: float
    ship: Ship6 = field(default_factory=Ship6)
    target: str = ""
    warp_index: int = 0
    trip: WarpTrip | None = None
    landed: Landed | None = None
    jump_charge: float | None = None
    eva: "Any" = None  # sim.sol.eva.Eva while the pilot is outside
    footprints: list = field(default_factory=list)  # sim.sol.eva.Footprint, every walk's (saved)
    landings: list = field(default_factory=list)  # bodies landed on (the first landing goes in the journal)
    first_landings: list = field(default_factory=list, repr=False)  # new this step, for the world's journal
    events: list[SolEvent] = field(default_factory=list)
    system: str = "sol"  # the star system the frame is in (``sim.sol.systems``)
    origin: Vec3 = (0.0, 0.0, 0.0)  # the frame's origin, from the system's barycentre (ecliptic, m)
    destination: str = ""  # the system the interstellar drive is set for
    voyage: Voyage | None = None
    visited: list = field(default_factory=list)  # systems arrived in (the first visit goes in the journal)
    first_visits: list = field(default_factory=list, repr=False)
    #: Where the autoland steers to, a body-fixed direction on the Moon (a Lunar Frontier site's pad), and its name.
    landing_site: Vec3 | None = None
    landing_name: str = ""
    autoland: str = ""  # the autoland's phase while it flies (``sim.planet.autoland``), "" off
    #: In planetfall: the world's memory of the place (``World.region_changes``: deposits taken, structures
    #: surveyed), for drawing. Not saved (the world keeps it).
    region: Any = field(default=None, repr=False)
    _blocks_at: float = field(default=0.0, repr=False)
    _final_at: float = field(default=-1e9, repr=False)  # when the autoland last called its final descent
    # Derived each step (not saved):
    reference: str = "earth"
    altitude: float = 0.0
    surface_body: str = "earth"
    insolation: float = 1.0
    sunlit: float = 1.0
    density: float = 0.0
    heat_flux: float = 0.0
    scooping: bool = False
    gravity_now: Vec3 = (0.0, 0.0, 0.0)
    star: str = "sun"  # the star whose light is strongest here ("" by a black hole alone)
    tidal: float = 0.0  # m/s² of tidal stretch along the hull
    dilation: float = 1.0  # clock rate here relative to far away (the nearest compact object's)
    space: outer.Region | None = None  # the plasma around the ship (the heliosphere's regions, in Sol)
    census: outer.Census | None = None  # the small bodies around it: a belt's, or beyond Neptune
    #: The asteroid field the ship is near (``sim.sol.belts``), its live rocks placed; ``None`` far from any.
    rock_field: belts.FieldState | None = None
    #: The Vanecroft depot beside the field the ship is near: ``(depot, position, velocity)`` (session frame).
    depot_here: tuple | None = None
    #: The mining laser this step: the planar game's events (``sim.mining``), the rock under the beam (its
    #: index in ``rock_field``'s live rocks) and where the beam ends (session frame), for the HUD and the renderer.
    mining_events: list = field(default_factory=list)
    laser_rock: int = -1
    laser_end: Vec3 | None = None
    crossings: list = field(default_factory=list)  # heliospheric boundaries crossed (journal)
    substeps: int = 1
    _snap: SystemSnapshot | None = field(default=None, repr=False)
    _prev_snap: SystemSnapshot | None = field(default=None, repr=False)
    _impacts: list = field(default_factory=list, repr=False)
    _crushed: bool = field(default=False, repr=False)
    _scoop_share: float = field(default=0.0, repr=False)
    _tidal_excess: float = field(default=0.0, repr=False)
    _horizon: str = field(default="", repr=False)
    _small: outer.SmallBodies = field(default_factory=outer.SmallBodies, repr=False)
    _belt_bodies: belts.BeltBodies = field(default_factory=belts.BeltBodies, repr=False)
    _strikes: list = field(default_factory=list, repr=False)
    _census_at: float = field(default=-math.inf, repr=False)
    _new_crossings: list = field(default_factory=list, repr=False)
    # The ground and the landing gear:
    gear_down: bool = False
    gear_level: float = 0.0  # 0 stowed .. 1 deployed
    ground: landing.Ground = field(default_factory=landing.Ground, repr=False)
    instruments: landing.Instruments = field(default_factory=landing.Instruments)
    contact: landing.ContactResult | None = None  # last substep's, while touching
    _touching: dict = field(default_factory=dict, repr=False)
    _air_time: float = field(default=1.0, repr=False)
    _rest: float = field(default=0.0, repr=False)
    _scrape: float = field(default=0.0, repr=False)
    _airborne: bool = field(default=True, repr=False)
    _settle: float = field(default=0.0, repr=False)

    # Places ------------------------------------------------------------------------------------------
    def _at(self, t: float) -> SystemSnapshot:
        return SystemSnapshot.at(t, self.system, self.origin)

    @property
    def snapshot(self) -> SystemSnapshot:
        if self._snap is None or self._snap.t != self.t:
            self._snap = self._at(self.t)
        return self._snap

    @property
    def star_system(self) -> systems.StarSystem:
        return systems.SYSTEMS[self.system]

    def observer_pc(self, alpha: float = 1.0) -> Vec3:
        """Where the ship is in the Galaxy: parsecs from the Sun (equatorial), for the sky's parallax."""
        pos, _ = self.ship.interpolated(alpha)
        o = self.origin
        return systems.observer_pc(self.system, (o[0] + pos[0], o[1] + pos[1], o[2] + pos[2]))

    def from_barycentre(self) -> Vec3:
        """The ship's position from the system's barycentre (ecliptic, m)."""
        return _add(self.origin, self.ship.pos)

    def places(self) -> dict[str, tuple[Vec3, Vec3]]:
        return {k: (v.pos, v.vel) for k, v in self.snapshot.bodies.items()}

    def body_state(self, body_id: str) -> tuple[Vec3, Vec3]:
        b = self.snapshot[body_id]
        return b.pos, b.vel

    def relative(self, body_id: str) -> tuple[Vec3, Vec3]:
        """The ship's position and velocity relative to a body."""
        p, v = self.body_state(body_id)
        return _sub(self.ship.pos, p), _sub(self.ship.vel, v)

    @property
    def warp(self) -> int:
        return WARP_LEVELS[self.warp_index]

    @property
    def galaxy(self) -> bool:
        """In one of the home galaxy's star systems (planetfall, ``sim.planet``), not the Milky Way."""
        return self.system.startswith("gx:")

    @property
    def date(self) -> str:
        if self.galaxy:
            return galaxy_date(self.t)
        return ephemeris.format_utc(self.t)

    # Construction ------------------------------------------------------------------------------------------
    @staticmethod
    def planetfall(t: float, system_id: str, pos: Vec3, vel: Vec3, q, omega: Vec3 = (0.0, 0.0, 0.0),  # type: ignore[no-untyped-def]
                   target: str = "", assist: bool = True, hold: str = "stability") -> "SolSession":
        """A session in a galaxy star system (registered by ``sim.planet.system``) for a ship descending on
        one of its worlds: the galaxy's own clock (no ephemeris limits), the ship where the galaxy had it."""
        session = SolSession(t=t)
        session.system = system_id
        ship = session.ship
        ship.pos = ship.prev_pos = pos
        ship.vel = vel
        ship.q = ship.prev_q = q
        ship.omega = omega
        ship.assist = assist
        ship.hold = hold
        session.target = target
        session.reference = reference_body(pos, session.places())
        session._update_environment(session.places())
        return session

    @staticmethod
    def arriving(t: float) -> "SolSession":
        """A session for a ship arriving from the galaxy at ``t``: beside the Earth on its day side, in a
        circular orbit about it, nose towards it (and the Moon in view beyond)."""
        session = SolSession(t=ephemeris.clamp_epoch(t))
        snap = session.snapshot
        earth = snap["earth"]
        sun_dir = _unit(_scale(earth.pos, -1.0))
        moon_dir = _unit(_sub(snap["moon"].pos, earth.pos))
        side = _unit(_cross(sun_dir, (0.0, 0.0, 1.0)))
        # Between the Sun and the Earth, a little to the side and above the ecliptic: the Earth lit.
        offset = _unit(_add(_add(_scale(sun_dir, 0.8), _scale(side, 0.45)), (0.0, 0.0, 0.25)))
        if _dot(offset, moon_dir) > 0.97:  # not straight in front of the Moon
            offset = _unit(_add(offset, _scale(side, 0.6)))
        session.ship.pos = _add(earth.pos, _scale(offset, ARRIVAL_DISTANCE))
        session.ship.prev_pos = session.ship.pos
        # In a circular orbit about the Earth (prograde, in the ecliptic as near as the offset allows): at
        # rest relative to it the ship fell straight in, and through the planet on time warp.
        along = _cross((0.0, 0.0, 1.0), offset)
        along = _unit(along) if _len(along) > 1e-9 else _unit(_cross(side, offset))
        circular = math.sqrt(BY_ID["earth"].gm / ARRIVAL_DISTANCE)
        session.ship.vel = _add(earth.vel, _scale(along, circular))
        session.ship.q = session.ship.prev_q = from_axes(_scale(offset, -1.0), (0.0, 0.0, 1.0))
        session.target = "earth"
        session._update_environment(session.places())
        return session

    # Performance -------------------------------------------------------------------------------------------
    @staticmethod
    def performance(world) -> Performance:  # type: ignore[no-untyped-def]
        ship = world.ship
        spec = ship.spec
        k = ship.mass_ratio
        alpha = tuple(spec.turn_accel * k * share for share in TORQUE_SHARE)
        return Performance(spec.thrust * k, spec.reverse_thrust * k, spec.rcs_accel * k, alpha, ship.mass)  # type: ignore[arg-type]

    # Controls ------------------------------------------------------------------------------------------------
    def set_warp(self, index: int) -> str:
        """Change the time warp level; returns why not, or ``""``."""
        index = max(0, min(len(WARP_LEVELS) - 1, index))
        if index > self.warp_index:
            reason = self.warp_blocker(WARP_LEVELS[index])
            if reason:
                return reason
        self.warp_index = index
        return ""

    def warp_blocker(self, level: int) -> str:
        if self.eva is not None and level > 1:
            return "NO TIME WARP ON FOOT"
        if self.trip is not None:
            # Also while aligning and spooling: on rails the computer can't turn the ship, and the drive sat
            # "ALIGNING" until the time warp was lowered by hand.
            return "IN WARP" if self.trip.phase == "travel" else "WARP DRIVE ALIGNING"
        if self.voyage is not None and level > 1:
            return "INTERSTELLAR DRIVE ENGAGED"
        if self.jump_charge is not None:
            return "JUMP DRIVE CHARGING"
        if not self.galaxy and self.t + level * 2.0 >= ephemeris.EPOCH_RANGE[1]:
            return "TIME WARP STOPS AT 2050 (EPHEMERIS LIMIT)"
        if self.density > 0.0 and level > 5:
            return "IN AN ATMOSPHERE: TIME WARP UP TO 5x"
        if self.landed is None and self.altitude < 2.0e4 and level > PHYSICS_WARP:
            return "TOO CLOSE TO THE SURFACE"
        return ""

    def cycle_target(self, step: int = 1) -> str:
        ids = list(self.snapshot.bodies)
        if self.target not in ids:
            self.target = ids[0]
        else:
            self.target = ids[(ids.index(self.target) + step) % len(ids)]
        return self.target

    # Warp drive ----------------------------------------------------------------------------------------------
    def warp_status(self, world) -> str:  # type: ignore[no-untyped-def]
        """Why the warp drive can't go to the target now, or ``""``."""
        if self.galaxy:
            return "CLIMB OUT OF ORBIT FOR THE GALAXY'S DRIVES"
        if not self.target:
            return "NO TARGET - CYCLE TARGETS OR PICK ONE ON THE MAP"
        if world.systems.lost:
            return "SHIP DISABLED"
        if self.jump_charge is not None:
            return "JUMP DRIVE CHARGING"
        if self.voyage is not None:
            return "INTERSTELLAR DRIVE ENGAGED"
        if self.landed is not None:
            return "LIFT OFF FIRST"
        if self.target not in self.snapshot.bodies:
            return "TARGET IN ANOTHER SYSTEM - USE THE INTERSTELLAR DRIVE"
        target = BY_ID[self.target]
        rel, _ = self.relative(self.target)
        d = _len(rel)
        if d < exit_distance(target) * 1.05 or d - target.radius < WARP_MIN:
            return f"ALREADY AT {target.name.upper()}"
        if world.systems.energy.value < WARP_ENERGY:
            return "NOT ENOUGH POWER FOR WARP"
        if world.systems.fuel.value < warp_fuel(d):
            return f"NOT ENOUGH FUEL: WARP NEEDS {warp_fuel(d):.1f}"
        blocker = "" if self.trip is not None and self.trip.site else self._in_the_way(self.target)
        if blocker:
            return f"{BY_ID[blocker].name.upper()} IN THE WAY"
        return ""

    def _in_the_way(self, target_id: str) -> str:
        places = self.places()
        a = self.ship.pos
        b = places[target_id][0]
        ab = _sub(b, a)
        length2 = _dot(ab, ab)
        for k, (p, _) in places.items():
            if k == target_id:
                continue
            ap = _sub(p, a)
            s = max(0.0, min(1.0, _dot(ap, ab) / length2)) if length2 > 0 else 0.0
            closest = _add(a, _scale(ab, s))
            r = BY_ID[k].radius * (4.0 if BY_ID[k].stellar else 1.2)
            if 0.0 < s < 1.0 and _len(_sub(p, closest)) < r:
                return k
        return ""

    def engage_warp(self, world) -> str:  # type: ignore[no-untyped-def]
        """Start (or cancel) a warp to the target; returns why not, or ``""``."""
        if self.trip is not None:
            if self.trip.phase != "travel":
                self.trip = None
                self.events.append(SolEvent("WARP CANCELLED", "warning"))
                return ""
            self._drop_out(early=True)
            return ""
        reason = self.warp_status(world)
        if reason:
            return reason
        self.warp_index = 0
        self.trip = WarpTrip(self.target)
        self.events.append(SolEvent(f"WARP: ALIGNING ON {BY_ID[self.target].name.upper()}"))
        return ""

    # Sites on the ground (the Lunar Frontier) ---------------------------------------------------------------------
    def engage_site(self, world, direction: Vec3, name: str) -> str:  # type: ignore[no-untyped-def]
        """Fly to a place on the Moon: by the warp drive from afar, by a hop over the ground from near it (or from
        standing on it). The ship arrives at rest over it with the autoland on. Returns why not, or ``""``."""
        if self.trip is not None:
            return "DRIVE ENGAGED"
        if self.eva is not None:
            return "BOARD THE SHIP FIRST"
        if self.system != "sol" or "moon" not in self.snapshot.bodies:
            return "THE MOON IS IN ANOTHER STAR SYSTEM"
        moon = BY_ID["moon"]
        p, _ = self.body_state("moon")
        rel = _sub(self.ship.pos, p)
        if _len(rel) < HOP_RANGE:
            if self.landed is not None and _dist_over(self.landed.rel, direction, moon.radius) < SITE_HERE:
                return f"ALREADY AT {name.upper()}"
            for reason in (world.systems.lost and "SHIP DISABLED",
                           self.jump_charge is not None and "JUMP DRIVE CHARGING",
                           world.systems.fuel.value < HOP_FUEL and "NOT ENOUGH FUEL"):
                if reason:
                    return reason
            a = ephemeris.to_body(self.snapshot["moon"].axes, rel)
            b = _scale(_unit(direction), self._site_radius(direction))
            angle = math.acos(max(-1.0, min(1.0, _dot(_unit(a), _unit(b)))))
            world.systems.fuel.add(-HOP_FUEL)
            self.trip = WarpTrip("moon", "travel", duration=HOP_SECONDS + HOP_SECONDS_ROUND * angle / math.pi,
                                 fuel=HOP_FUEL, label=name, site=True, hop=(a, b))
            self.landed, self.contact, self.autoland = None, None, ""
            self.gear_down = False
            self.events.append(SolEvent(f"HOP TO {name.upper()}", "good"))
        else:
            if self.landed is not None:
                return "LIFT OFF FIRST"
            before, self.target = self.target, "moon"
            self.trip = WarpTrip("moon", label=name, site=True)
            reason = self.warp_status(world)
            if reason:
                self.trip, self.target = None, before
                return reason
            self.events.append(SolEvent(f"COURSE SET: {name.upper()}", "good"))
        self.warp_index = 0
        self.target = "moon"
        self.landing_site, self.landing_name = _unit(direction), name
        return ""

    def lift_clear(self) -> None:
        """Off the ground for the warp drive: a ship standing on a body, or low over it, is put in a low orbit."""
        body_id = self.landed.body if self.landed is not None else self.surface_body
        if self.eva is not None or (self.landed is None and self.altitude > CLEAR_HEIGHT):
            return
        b = BY_ID[body_id]
        p, v = self.body_state(body_id)
        out = _unit(_sub(self.ship.pos, p))
        air = b.atmosphere.top if b.atmosphere is not None and b.atmosphere.surface_density > 0 else 0.0
        ship = self.ship
        ship.pos = ship.prev_pos = _add(p, _scale(out, b.radius + air + 2.0 * CLEAR_HEIGHT))
        ship.vel = self._circular_velocity(body_id, ship.pos, p, v)
        ship.omega = (0.0, 0.0, 0.0)
        self.landed = self.contact = None
        self.autoland = ""
        self.landing_site, self.landing_name = None, ""
        self.gear_down = False
        self._update_environment(self.places())

    def _site_radius(self, direction: Vec3) -> float:
        """Where a site trip ends, from the Moon's centre."""
        d = _unit(direction)
        ground = self.ground.cache_for("moon").height(d, terrain_detail(SITE_ARRIVAL), "radar")
        return BY_ID["moon"].radius + ground + SITE_ARRIVAL

    def _site_state(self) -> tuple[Vec3, Vec3, Quat]:
        """(position, velocity, attitude) at rest over the landing site, level."""
        assert self.landing_site is not None
        p, v = self.body_state("moon")
        axes = self.snapshot["moon"].axes
        out = ephemeris.from_body(axes, self.landing_site)
        rel = _scale(out, self._site_radius(self.landing_site))
        ahead = _sub(qrotate(self.ship.q, (1.0, 0.0, 0.0)), _scale(out, _dot(qrotate(self.ship.q, (1.0, 0.0, 0.0)), out)))
        if _len(ahead) < 0.1:
            ahead = _cross(out, axes[2]) if abs(_dot(out, axes[2])) < 0.99 else _cross(out, axes[0])
        return (_add(p, rel), _add(v, ephemeris.surface_velocity(BY_ID["moon"], axes, rel)),
                from_axes(_unit(ahead), out))

    def _arrive_over_site(self, world) -> None:  # type: ignore[no-untyped-def]
        """The end of a site trip: at rest over the pad, the autoland flying."""
        ship = self.ship
        self.trip = None
        ship.pos, ship.vel, ship.q = self._site_state()
        ship.prev_pos, ship.prev_q, ship.omega = ship.pos, ship.q, (0.0, 0.0, 0.0)
        ship.assist = True
        self.surface_body = "moon"
        self.altitude = SITE_ARRIVAL
        self.events.append(WarpDropped(f"DROPPED OUT OVER {self.landing_name.upper()}", "good"))
        reason = self.toggle_autoland(world) if not self.autoland else ""
        if reason:
            self.events.append(SolEvent(reason, "warning"))

    def _step_hop(self, world, dt: float) -> bool:  # type: ignore[no-untyped-def]
        trip = self.trip
        assert trip is not None and trip.hop is not None
        trip.timer += dt
        u = min(1.0, trip.timer / trip.duration)
        s = u * u * (3 - 2 * u)
        a, b = trip.hop
        ua, ub = _unit(a), _unit(b)
        angle = math.acos(max(-1.0, min(1.0, _dot(ua, ub))))
        side = _sub(ub, _scale(ua, _dot(ua, ub)))
        if _len(side) < 1e-9:
            side = _cross(ua, (0.0, 0.0, 1.0)) if abs(ua[2]) < 0.9 else _cross(ua, (1.0, 0.0, 0.0))
        side = _unit(side)
        d = _add(_scale(ua, math.cos(angle * s)), _scale(side, math.sin(angle * s)))
        ahead = _add(_scale(ua, -math.sin(angle * s)), _scale(side, math.cos(angle * s)))
        top = min(HOP_HEIGHT, max(4.0e3, angle * _len(b) * 0.2))
        r = _len(a) + (_len(b) - _len(a)) * s + top * math.sin(math.pi * u) ** 1.5
        axes = self.snapshot["moon"].axes
        p, v = self.body_state("moon")
        ship = self.ship
        ship.prev_pos, ship.prev_q = ship.pos, ship.q
        was = ship.pos
        ship.pos = _add(p, ephemeris.from_body(axes, _scale(d, r)))
        out, fwd = ephemeris.from_body(axes, d), ephemeris.from_body(axes, ahead)
        # The nose swings round to the way ahead over the first moments.
        k = min(1.0, 3.0 * dt + max(0.0, u - 0.25))
        now = qrotate(ship.q, (1.0, 0.0, 0.0))
        nose = _add(_scale(now, 1.0 - k), _scale(fwd, k))
        nose = _sub(nose, _scale(out, _dot(nose, out)))
        ship.q = from_axes(_unit(nose) if _len(nose) > 1e-3 else fwd, out)
        trip.speed = _len(_sub(ship.pos, was)) / dt if dt > 0 else 0.0
        ship.vel = v
        ship.omega = (0.0, 0.0, 0.0)
        ship.main_level, ship.effort = 0.0, 0.0
        trip.progress = u
        if u >= 1.0:
            self._arrive_over_site(world)
        return True

    def wait(self, world, seconds: float) -> str:  # type: ignore[no-untyped-def]
        """Let time pass where the ship is (the Lunar Frontier's rest until daylight): on the ground it turns with
        the body, in space it keeps its place beside the reference body. Returns why not, or ``""``."""
        if self.eva is not None:
            return "BOARD THE SHIP FIRST"
        if self.trip is not None or self.voyage is not None or self.jump_charge is not None:
            return "DRIVES ENGAGED"
        if self.autoland or (self.landed is None and self.altitude < 2.0e4):
            return "LAND OR CLIMB AWAY FIRST"
        t = min(self.t + max(0.0, seconds), ephemeris.EPOCH_RANGE[1] - DAY_SECONDS)
        passed = max(0.0, t - self.t)
        rel, vel = self.relative(self.reference)
        self.t += passed
        self._prev_snap, self._snap = None, self._at(self.t)
        ship = self.ship
        if self.landed is not None:
            now = self.snapshot[self.landed.body]
            rel = ephemeris.from_body(now.axes, self.landed.rel)
            ship.pos = _add(now.pos, rel)
            ship.vel = _add(now.vel, ephemeris.surface_velocity(BY_ID[self.landed.body], now.axes, rel))
            ship.q = qmul(_body_quat(now.axes), self.landed.q_rel)
        else:
            p, v = self.body_state(self.reference)
            ship.pos, ship.vel = _add(p, rel), _add(v, vel)
        ship.prev_pos, ship.prev_q = ship.pos, ship.q
        world.advance_clock(passed)
        self._update_environment(self.places())
        return ""

    def set_down(self, direction: Vec3) -> None:
        """Stand the ship on the Moon at a body-fixed direction (the tug's delivery): held there, engines safe."""
        now = self.snapshot["moon"]
        d = _unit(direction)
        n = self.ground.cache_for("moon").normal(d, terrain.FINEST, "ship")
        up = _unit(_add(_scale(d, 0.3), _scale((float(n[0]), float(n[1]), float(n[2])), 0.7)))
        out, up_e = ephemeris.from_body(now.axes, d), ephemeris.from_body(now.axes, up)
        g = self.ground.radius(BY_ID["moon"], now.axes, _scale(out, BY_ID["moon"].radius), terrain.FINEST, "ship")
        rel = _scale(out, g + STAND_HEIGHT)
        east = _cross(now.axes[2], up_e) if abs(_dot(now.axes[2], up_e)) < 0.99 else _cross(now.axes[0], up_e)
        ship = self.ship
        ship.pos = ship.prev_pos = _add(now.pos, rel)
        ship.vel = _add(now.vel, ephemeris.surface_velocity(BY_ID["moon"], now.axes, rel))
        ship.q = ship.prev_q = from_axes(_unit(_cross(up_e, east)), up_e)
        ship.omega = (0.0, 0.0, 0.0)
        self.trip = self.voyage = self.jump_charge = self.contact = None
        self.autoland, self.warp_index = "", 0
        self.gear_down, self.gear_level = True, 1.0
        self.landed = Landed("moon", ephemeris.to_body(now.axes, rel), qmul(qconj(_body_quat(now.axes)), ship.q))
        self._prev_snap = None
        self._update_environment(self.places())

    def _trip_starts(self, world, dt: float) -> bool:  # type: ignore[no-untyped-def]
        """Advance the align and spool phases (in normal space); True once the ship leaves it this frame."""
        if self.trip is None or self.trip.phase == "travel":
            return False
        return self._step_trip(world, dt)

    def _step_trip(self, world, dt: float) -> bool:  # type: ignore[no-untyped-def]
        """Advance a warp trip; True while the ship is out of normal space (physics suspended)."""
        trip = self.trip
        if trip is None:
            return False
        if trip.hop is not None:
            return self._step_hop(world, dt)
        if trip.phase in ("align", "spool"):
            reason = self.warp_status(world)
            if reason:
                self.trip = None
                self.events.append(SolEvent(f"WARP CANCELLED: {reason}", "warning"))
                return False
            rel, _ = self.relative(trip.target)
            to_target = _unit(_scale(rel, -1.0))
            aligned = _dot(self.ship.forward, to_target) > math.cos(ALIGN_ANGLE)
            if trip.phase == "align":
                if aligned:
                    trip.phase, trip.timer = "spool", 0.0
                    self.events.append(SolEvent("WARP DRIVE SPOOLING"))
                return False
            if not aligned:
                trip.phase = "align"
                return False
            trip.timer += dt
            if trip.timer < SPOOL_SECONDS:
                return False
            target = BY_ID[trip.target]
            d = _len(rel)
            trip.start_distance = d
            trip.exit_distance = exit_distance(target)
            trip.direction = _unit(rel)
            if target.field:
                out = _unit(belts.depot_for(target.id).offset)
                trip.arrive, trip.mid = out, _swing(trip.direction, out)
            if trip.site and self.landing_site is not None:
                trip.exit_distance = self._site_radius(self.landing_site)
                trip.arrive = self._site_out()
                trip.mid = _swing(trip.direction, trip.arrive)
            trip.duration = warp_seconds(d)
            trip.fuel = warp_fuel(d)
            trip.phase, trip.timer = "travel", 0.0
            world.systems.fuel.add(-trip.fuel)
            world.systems.energy.add(-WARP_ENERGY)
            self.warp_index = 0
            self.events.append(SolEvent(f"WARP TO {target.name.upper()}", "good"))
            return True
        # Travel: the distance to the target shrinks geometrically, eased at both ends.
        trip.timer += dt
        u = min(1.0, trip.timer / trip.duration)
        s = u * u * (3 - 2 * u)
        d0, d1 = trip.start_distance, trip.exit_distance
        dist = d0 * (d1 / d0) ** s
        ds = (6 * u * (1 - u)) / trip.duration
        trip.speed = abs(dist * math.log(d1 / d0) * ds)
        trip.progress = u
        p, v = self.body_state(trip.target)
        ship = self.ship
        ship.prev_pos = ship.pos
        ship.prev_q = ship.q
        if trip.site and self.landing_site is not None:
            trip.arrive = self._site_out()  # the Moon turns under the way there
        out = trip.heading(s)
        ship.pos = _add(p, _scale(out, dist))
        ship.vel = _add(v, _scale(out, -trip.speed))
        ship.omega = (0.0, 0.0, 0.0)
        ship.q = from_axes(_scale(out, -1.0), qrotate(ship.q, (0.0, 0.0, 1.0)))
        ship.main_level, ship.effort = 0.0, 0.0
        if u >= 1.0:
            if trip.site:
                self._arrive_over_site(world)
            else:
                self._drop_out(early=False)
        return True

    def _site_out(self) -> Vec3:
        """The way out from the Moon's centre over the landing site, now."""
        assert self.landing_site is not None
        return ephemeris.from_body(self.snapshot["moon"].axes, self.landing_site)

    def _circular_velocity(self, centre_id: str, pos: Vec3, p: Vec3, v: Vec3) -> Vec3:
        """The velocity of a circular orbit about ``centre_id`` (at ``p``, moving at ``v``) through ``pos``,
        round the body's own pole where it can."""
        rel = _sub(pos, p)
        r = _len(rel)
        pole = self.snapshot[centre_id].axes[2]
        along = _cross(pole, _unit(rel))
        if _len(along) < 0.2:
            along = _cross((0.0, 0.0, 1.0), _unit(rel))
        if _len(along) < 0.2:
            along = _cross((1.0, 0.0, 0.0), _unit(rel))
        vc = math.sqrt(BY_ID[centre_id].gm / r) if r > 0 else 0.0
        return _add(v, _scale(_unit(along), vc))

    def _drop_out(self, early: bool) -> None:
        """Back into normal space, in a circular orbit about the target (early: about the reference body
        at the current point)."""
        trip = self.trip
        assert trip is not None
        self.trip = None
        places = self.places()
        ship = self.ship
        centre_id = trip.target if not early else reference_body(ship.pos, places)
        p, v = places[centre_id]
        r = _len(_sub(ship.pos, p))
        b = BY_ID[centre_id]
        ship.vel = self._circular_velocity(centre_id, ship.pos, p, v)
        ship.prev_pos = ship.pos
        ship.omega = (0.0, 0.0, 0.0)
        self.events.append(WarpDropped(f"DROPPED OUT AT {b.name.upper()} - CIRCULAR ORBIT, "
                                       f"{(r - b.radius) / 1000:,.0f} KM UP", "good"))

    # The interstellar drive --------------------------------------------------------------------------------------
    def voyage_status(self, world) -> str:  # type: ignore[no-untyped-def]
        """Why the interstellar drive can't go to ``destination`` now, or ``""``."""
        if self.galaxy:
            return "CLIMB OUT OF ORBIT FOR THE GALAXY'S DRIVES"
        dest = self.destination
        if not dest:
            return "NO DESTINATION - PICK A STAR SYSTEM ON THE MAP"
        if dest == self.system:
            return f"ALREADY IN {systems.SYSTEMS[dest].name.upper()}"
        if world.systems.lost:
            return "SHIP DISABLED"
        if self.trip is not None:
            return "DROP OUT OF WARP FIRST"
        if self.jump_charge is not None:
            return "JUMP DRIVE CHARGING"
        if self.landed is not None:
            return "LIFT OFF FIRST"
        d = systems.distance_between(self.system, dest)
        if world.systems.energy.value < VOYAGE_ENERGY:
            return "NOT ENOUGH POWER FOR THE INTERSTELLAR DRIVE"
        if world.systems.fuel.value < voyage_fuel(d):
            return f"NOT ENOUGH FUEL: THE VOYAGE NEEDS {voyage_fuel(d):.1f}"
        return ""

    def start_voyage(self, world) -> str:  # type: ignore[no-untyped-def]
        """Charge the interstellar drive for ``destination`` (or cancel a charge); returns why not, or ``""``."""
        if self.voyage is not None:
            if self.voyage.phase == "charge":
                self.voyage = None
                self.events.append(SolEvent("INTERSTELLAR DRIVE CANCELLED", "warning"))
                return ""
            return "IN TRANSIT"
        reason = self.voyage_status(world)
        if reason:
            return reason
        self.warp_index = 0
        self.voyage = Voyage(self.destination)
        self.events.append(SolEvent(f"INTERSTELLAR DRIVE CHARGING - {systems.SYSTEMS[self.destination].name.upper()}",
                                    "good"))
        return ""

    def _step_voyage(self, world, dt: float) -> bool:  # type: ignore[no-untyped-def]
        """Advance the interstellar drive; True while the ship is out of normal space."""
        v = self.voyage
        if v is None:
            return False
        if v.phase == "charge":
            reason = self.voyage_status(world)
            if reason:
                self.voyage = None
                self.events.append(SolEvent(f"INTERSTELLAR DRIVE CANCELLED: {reason}", "warning"))
                return False
            v.timer += dt
            if v.timer < VOYAGE_CHARGE:
                return False
            src, dst = systems.SYSTEMS[self.system], systems.SYSTEMS[v.destination]
            here = self.from_barycentre()
            target = _sub(_sub(dst.position_ecliptic, src.position_ecliptic), here)
            v.distance = _len(target)
            v.direction = _unit(target)
            v.start = here
            v.duration = voyage_seconds(v.distance)
            v.fuel = voyage_fuel(v.distance)
            v.phase, v.timer = "travel", 0.0
            world.systems.fuel.add(-v.fuel)
            world.systems.energy.add(-VOYAGE_ENERGY)
            self.landed = None
            self.events.append(SolEvent(f"INTERSTELLAR DRIVE - {dst.name.upper()}, "
                                        f"{v.distance / LIGHT_YEAR:,.2f} LIGHT YEARS", "good"))
            return True
        # Travel: the distance covered grows geometrically, eased at both ends (as the warp drive's path).
        v.timer += dt
        u = min(1.0, v.timer / v.duration)
        s = u * u * (3 - 2 * u)
        d0 = 1.0e9
        along = 0.0 if s <= 0 else d0 * (v.distance / d0) ** s - d0 * (1 - s)
        along = max(0.0, min(v.distance, along))
        v.progress = u
        v.speed = abs(along - _len(_sub(self.from_barycentre(), v.start))) / max(dt, 1e-6)
        ship = self.ship
        self.origin = _add(v.start, _scale(v.direction, along))
        ship.pos = ship.prev_pos = (0.0, 0.0, 0.0)
        ship.vel = (0.0, 0.0, 0.0)
        ship.omega = (0.0, 0.0, 0.0)
        ship.prev_q = ship.q
        ship.main_level, ship.effort = 0.0, 0.0
        if u >= 1.0:
            self._arrive(world)
        return True

    def _arrive(self, world) -> None:  # type: ignore[no-untyped-def]
        """Drop out of the interstellar drive at the destination, in a wide orbit, facing its primary."""
        v = self.voyage
        assert v is not None
        self.voyage = None
        self.system = v.destination
        self.origin = (0.0, 0.0, 0.0)
        sys = self.star_system
        pos, vel = systems.arrival_point(sys.id)
        ship = self.ship
        ship.pos = ship.prev_pos = pos
        ship.vel = vel
        self._snap = self._prev_snap = None
        primary = self.snapshot[sys.bodies[0]].pos
        ship.q = ship.prev_q = from_axes(_unit(_sub(primary, pos)), (0.0, 0.0, 1.0))
        self.target = sys.bodies[0]
        self.destination = ""
        self.trip = None
        self.landed = None
        self.reference = reference_body(ship.pos, self.places())
        dist_ly = systems.distance_between("sol", sys.id) / LIGHT_YEAR
        self.events.append(Arrived(f"ARRIVED: {sys.name.upper()} - {dist_ly:,.1f} LIGHT YEARS FROM THE SUN", "good",
                                   sys.id))
        if sys.id not in self.visited:
            self.visited.append(sys.id)
            self.first_visits.append(sys.id)

    def _rebase(self) -> None:
        """Keep the frame's coordinates small: move the origin to the ship when it is far from it, and back to
        the barycentre when it comes home (snapshots are shifted with it, so interpolation carries on)."""
        ship = self.ship
        shift: Vec3 | None = None
        if _len(ship.pos) > REBASE_DISTANCE:
            shift = tuple(round(x / REBASE_STEP) * REBASE_STEP for x in ship.pos)  # type: ignore[assignment]
        elif self.origin != (0.0, 0.0, 0.0) and _len(self.from_barycentre()) < HOME_DISTANCE:
            shift = _scale(self.origin, -1.0)
        if shift is None:
            return
        self.origin = _add(self.origin, shift)
        if _len(self.origin) < 1.0:
            self.origin = (0.0, 0.0, 0.0)
        ship.pos = _sub(ship.pos, shift)
        ship.prev_pos = _sub(ship.prev_pos, shift)
        if self._snap is not None:
            self._snap = self._snap.shifted(shift)
        if self._prev_snap is not None:
            self._prev_snap = self._prev_snap.shifted(shift)

    # Jump back to the galaxy ----------------------------------------------------------------------------------
    def jump_status(self, world) -> str:  # type: ignore[no-untyped-def]
        if self.galaxy:
            return "CLIMB OUT OF ORBIT FOR THE GALAXY'S DRIVES"
        if world.systems.lost:
            return "SHIP DISABLED"
        if self.trip is not None:
            return "DROP OUT OF WARP FIRST"
        if self.voyage is not None:
            return "INTERSTELLAR DRIVE ENGAGED"
        if self.landed is not None:
            return "LIFT OFF FIRST"
        if world.systems.fuel.value < INTERGALACTIC_FUEL:
            return f"NOT ENOUGH FUEL: THE JUMP HOME NEEDS {INTERGALACTIC_FUEL:.0f}"
        return ""

    def start_jump(self, world) -> str:  # type: ignore[no-untyped-def]
        if self.jump_charge is not None:
            self.jump_charge = None
            self.events.append(SolEvent("JUMP CANCELLED", "warning"))
            return ""
        reason = self.jump_status(world)
        if reason:
            return reason
        self.warp_index = 0
        self.jump_charge = 0.0
        self.events.append(SolEvent("JUMP DRIVE CHARGING - INTERGALACTIC JUMP", "good"))
        return ""

    def _step_jump(self, world, dt: float) -> None:  # type: ignore[no-untyped-def]
        if self.jump_charge is None:
            return
        reason = self.jump_status(world)
        if reason:
            self.jump_charge = None
            self.events.append(SolEvent(f"JUMP CANCELLED: {reason}", "warning"))
            return
        self.jump_charge += dt
        if self.jump_charge >= JUMP_CHARGE:
            self.jump_charge = None
            world.systems.fuel.add(-INTERGALACTIC_FUEL)
            self.events.append(JumpOut("INTERGALACTIC JUMP", "good"))

    # Stepping ---------------------------------------------------------------------------------------------------
    def step(self, world, controls: Controls6, dt: float, eva_controls=None) -> list[SolEvent]:  # type: ignore[no-untyped-def]
        """Advance one frame of ``dt`` real seconds (times the warp). Returns the events. While the pilot is
        outside, ``eva_controls`` walk them and the ship stays held."""
        firing = controls.mine and self.eva is None and not world.systems.lost
        if self.eva is not None:
            self.warp_index = 0
            controls = Controls6()
            self.events += self.step_eva(world, eva_controls, dt) if eva_controls is not None else []
        if world.systems.lost:
            controls = Controls6()
        elif not world.systems.can_thrust:  # tanks dry: the RCS can still turn the ship
            controls = Controls6(roll=controls.roll, pitch=controls.pitch, yaw=controls.yaw)
        if controls.any and self.warp > PHYSICS_WARP:
            self.warp_index = 0
            self.events.append(SolEvent("TIME WARP OFF - MANUAL CONTROL", "warning"))
        if self.autoland and (controls.any or self.landed is not None or self.trip is not None or self.eva is not None):
            if controls.any:
                self.events.append(SolEvent("AUTOLAND OFF - MANUAL CONTROL", "warning"))
            self.autoland = ""
        warp = self.warp
        total = dt * warp
        if not self.galaxy and self.t + total >= ephemeris.EPOCH_RANGE[1] and warp > 1:
            self.warp_index = 0
            warp, total = 1, dt
        perf = self.performance(world)
        effort = 0.0
        in_transit = self._step_voyage(world, dt) if self.voyage is not None else False
        if in_transit:
            # Outside normal space: the clock runs, the frame moves with the ship (``_step_voyage``).
            self.t += dt
            world.advance_clock(dt)
            self._prev_snap = self._at(self.t - dt)
            self._snap = self._at(self.t)
        elif self.trip is not None and self.trip.phase == "travel" or self._trip_starts(world, dt):
            start = self.snapshot
            self.t += dt
            self._prev_snap, self._snap = start, self._at(self.t)
            self._step_trip(world, dt)
            world.advance_clock(dt)
        else:
            start = self.snapshot
            if self.warp > PHYSICS_WARP and self.landed is None:
                ahead = self._rails_guard(start, total)
                if ahead:
                    self.warp_index = WARP_LEVELS.index(PHYSICS_WARP)
                    total = dt * self.warp
                    self.events.append(WarpDropped(f"TIME WARP SLOWED: ON COURSE INTO {ahead.upper()}", "warning"))
            end = self._at(self.t + total)
            n = self._substeps(start, total)
            if n > MAX_SUBSTEPS and self.warp_index > 0:
                while n > MAX_SUBSTEPS and self.warp_index > 0:
                    self.warp_index -= 1
                    total = dt * self.warp
                    end = self._at(self.t + total)
                    n = self._substeps(start, total)
                self.events.append(SolEvent(f"TIME WARP LIMITED TO {self.warp}x HERE", "warning"))
            n = min(n, MAX_SUBSTEPS)
            self.substeps = n
            h = total / n
            near = belts.nearest_field(start, self.ship.pos) if self.landed is None else None
            rocks_here = near[0] if near is not None and near[1] < belts.FIELD_ACTIVE else ""
            ref_before = self.reference
            on_rails = self.warp > PHYSICS_WARP
            for k in range(n):
                t0 = self.t + k * h
                p0 = interpolate(start, end, t0)
                p1 = interpolate(start, end, t0 + h)
                if self.landed is not None:
                    self._hold_landed(p1, end, t0 + h, controls, perf)
                    continue
                if on_rails:
                    self.ship.coast(self._accel_fn(p0, p1, perf.mass), h)
                    self.contact = None
                else:
                    ref = self.reference
                    rp, rv = p0[ref]
                    rel_pos, rel_vel = _sub(self.ship.pos, rp), _sub(self.ship.vel, rv)
                    brake_ref = self._brake_reference(p0)
                    bv = p0[brake_ref][1] if brake_ref else rv
                    if brake_ref and self.landed is None and not BY_ID[brake_ref].stellar:
                        bpos = p0[brake_ref][0]
                        axes = start[brake_ref].axes if k == 0 else end[brake_ref].axes
                        if _len(_sub(self.ship.pos, bpos)) < BY_ID[brake_ref].radius * 1.05:
                            bv = _add(bv, ephemeris.surface_velocity(BY_ID[brake_ref], axes, _sub(self.ship.pos, bpos)))
                    target_rel = None
                    if self.target:
                        target_rel = _sub(p0[self.target][0], self.ship.pos)
                    aim = None
                    up_aim = None
                    step_controls = controls
                    if self.trip is not None and self.trip.phase in ("align", "spool"):
                        aim = _unit(target_rel) if target_rel is not None else None
                    elif self.autoland:
                        aim, up_aim, step_controls = self._autoland_step(p0, perf, h)
                    elif self.ship.assist and self.ship.hold == "hover":
                        aim, up_aim, step_controls = self._hover(controls, p0, perf)
                    elif self.ship.assist:
                        aim = hold_direction(self.ship.hold, rel_pos, rel_vel, target_rel)
                    # On its pads with the stick centred, the computer lets the ship settle onto all of them.
                    standing = self.contact is not None and any(self.contact.pads)
                    relax = standing and not (controls.roll or controls.pitch or controls.yaw)
                    if relax and self.ship.hold == "hover" and controls.strafe[2] <= 0 and not controls.throttle:
                        step_controls = Controls6(strafe=(0.0, step_controls.strafe[1] if controls.strafe[1] else 0.0, 0.0),
                                                  brake=controls.brake)
                        aim = up_aim = None
                    contact = self._ground_contact(p0, _Frame(end, t0), perf.mass)
                    extra = (0.0, 0.0, 0.0)
                    alpha_ext = (0.0, 0.0, 0.0)
                    if contact is not None:
                        m = perf.mass * 1000.0
                        extra = _scale(contact.force, 1.0 / m)
                        alpha_ext = landing.angular_accel(contact.torque_body, perf.mass)
                    self.ship.step(step_controls, perf, self._accel_fn(p0, p1, perf.mass, extra), h,
                                   rel_vel=_sub(self.ship.vel, bv), aim=aim, up_aim=up_aim, ext_alpha=alpha_ext,
                                   relax=relax)
                    effort += self.ship.effort * h
                    self._after_contact(contact, controls, _Frame(end, t0 + h), p1, h)
                self._contact(p1, end, world)
                if rocks_here:
                    self._rock_contact(world, rocks_here, p1)
                self.reference = reference_body(self.ship.pos, p1)
            self.t += total
            self._prev_snap, self._snap = start, end
            world.advance_clock(total)
            if self.reference != ref_before:
                self.events.append(SolEvent(f"ENTERED {BY_ID[self.reference].name.upper()}'S SPHERE OF INFLUENCE"))
                if self.warp > 50:
                    self.warp_index = WARP_LEVELS.index(50)
                    self.events.append(WarpDropped("TIME WARP SLOWED: SPHERE OF INFLUENCE CHANGE", "warning"))
        self._rebase()
        self._step_gear(dt)
        for body_id in self.first_landings:
            if not body_id.startswith("gx:"):  # a galaxy world's first landing is the world's (``planet_touchdown``)
                world.record_sol_landing(BY_ID[body_id].name)
        self.first_landings = []
        for name, au in self._new_crossings:
            world.record_sol_boundary(name, au)
        self._new_crossings = []
        for system_id in self.first_visits:
            sys = systems.SYSTEMS[system_id]
            world.record_sol_system(sys.name, systems.distance_between("sol", system_id) / LIGHT_YEAR)
        self.first_visits = []
        places = self.places()
        self._update_environment(places)
        self._update_field(world, places)
        self.mining_events = self._mine(world, firing and self.warp == 1, dt)
        self._safety_warp_stops()
        self._step_jump(world, dt)
        self._systems(world, dt, effort / dt if dt > 0 else 0.0)
        out_events, self.events = self.events, []
        frontier = getattr(world, "frontier", None)
        if frontier is not None and not self.galaxy:
            out_events += frontier.after_step(world, self, out_events, dt)
        if self.galaxy and getattr(world, "planetfall", None) is not None:
            from starbound_remastered.sim.planet import planetfall

            planetfall.after_step(world, self, out_events, total if not in_transit else dt)
        return out_events

    def _approach(self, snap: SystemSnapshot, body_id: str) -> tuple[float, float]:
        """(distance, closest approach) of the ship to ``body_id``'s centre on its two-body path: the
        periapsis when the ship is closing on it, else the distance now."""
        now = snap[body_id]
        rel, vel = _sub(self.ship.pos, now.pos), _sub(self.ship.vel, now.vel)
        r = _len(rel)
        if _dot(rel, vel) >= 0.0:
            return r, r
        peri = ephemeris.osculating(rel, vel, BY_ID[body_id].gm)["periapsis"]
        return r, min(r, peri) if math.isfinite(peri) else r

    def _rails_guard(self, snap: SystemSnapshot, total: float) -> str:
        """On rails nothing touches the ground and a frame can cover tens of thousands of kilometres: the
        body (if any) whose surface or air the ship's path dips into within the next few frames. Checked
        before the frame, so warp is lowered before the ship passes through a planet."""
        for body_id in snap.bodies:
            body = BY_ID.get(body_id)
            if body is None or body.gm <= 0.0:
                continue
            now = snap[body_id]
            speed = _len(_sub(self.ship.vel, now.vel))
            floor = body.radius + (body.atmosphere.top if body.atmosphere is not None else 0.0) + 2.0e4
            r, closest = self._approach(snap, body_id)
            if closest < floor and r - floor < speed * total * 3.0:
                return body.name
        return ""

    def _substeps(self, snap: SystemSnapshot, total: float) -> int:
        if total <= MAX_STEP:
            return 1
        ref = self.reference
        # The orbit's timescale at its closest approach, not where the ship is now: a path falling almost
        # straight in was integrated in steps sized for its far end and blew up near the body's centre.
        r = max(self._approach(snap, ref)[1], BY_ID[ref].radius)
        timescale = 2 * math.pi * math.sqrt(r ** 3 / BY_ID[ref].gm)
        h = max(MAX_STEP, timescale * SUBSTEP_SHARE)
        if self.warp <= PHYSICS_WARP:
            h = min(h, MAX_STEP)
        return max(1, math.ceil(total / h))

    def _brake_reference(self, places: dict) -> str:
        """What braking stops the ship relative to: the target when it is within 1,000 km, else the
        reference body."""
        if self.target and self.target in places:
            if _len(_sub(places[self.target][0], self.ship.pos)) - BY_ID[self.target].radius < 1.0e6:
                return self.target
        return self.reference

    def _accel_fn(self, p0: dict, p1: dict, mass_t: float, extra: Vec3 = (0.0, 0.0, 0.0)):  # type: ignore[no-untyped-def]
        calls = [0]

        def accel(pos: Vec3, vel: Vec3) -> Vec3:
            places = p0 if calls[0] == 0 else p1
            calls[0] += 1
            g = gravity(pos, places)
            drag = self._drag(pos, vel, places, mass_t)
            return (g[0] + drag[0] + extra[0], g[1] + drag[1] + extra[1], g[2] + drag[2] + extra[2])

        return accel

    def _air_at(self, pos: Vec3, places: dict) -> tuple[str, float, Vec3]:
        """The body whose air the point is in, the density and the air's velocity (co-rotating)."""
        for k, (p, v) in places.items():
            b = BY_ID[k]
            air = b.atmosphere
            if air is None or air.surface_density <= 0:
                continue
            rel = _sub(pos, p)
            r = _len(rel)
            alt = r - b.radius
            if alt > air.scale_height * PHYSICAL_TOP_HEIGHTS:
                continue
            rho = air.surface_density * math.exp(-max(alt, -20 * air.scale_height) / air.scale_height)
            axes = self.snapshot[k].axes
            return k, rho, _add(v, ephemeris.surface_velocity(b, axes, rel))
        return "", 0.0, (0.0, 0.0, 0.0)

    def _drag(self, pos: Vec3, vel: Vec3, places: dict, mass_t: float) -> Vec3:
        k, rho, wind = self._air_at(pos, places)
        if rho <= 0.0:
            return (0.0, 0.0, 0.0)
        v_rel = _sub(vel, wind)
        speed = _len(v_rel)
        if speed == 0:
            return (0.0, 0.0, 0.0)
        area = math.pi * NOSE_RADIUS * NOSE_RADIUS * 4.0
        f = 0.5 * rho * speed * DRAG_COEFFICIENT * area / (mass_t * 1000.0)
        return (-f * v_rel[0], -f * v_rel[1], -f * v_rel[2])

    # Surfaces ----------------------------------------------------------------------------------------------------
    # Asteroid fields ------------------------------------------------------------------------------------------
    def _rock_contact(self, world, field_id: str, places: dict) -> None:  # type: ignore[no-untyped-def]
        """Keep the ship out of the field's rocks (a substep's), bouncing off them."""
        import numpy as np

        centre, fvel = places[field_id]
        rocks = belts.field_rocks(field_id)
        index = belts.live(rocks, world.mining.destroyed)
        if not len(index):
            return
        c = np.asarray(centre, dtype=np.float64)
        pos = np.asarray(self.ship.pos, dtype=np.float64)
        offsets = rocks.offsets[index]
        radii = rocks.radii[index]
        ids = [rocks.ids[i] for i in index]
        depot = belts.depot_for(field_id)
        offsets = np.vstack([offsets, np.asarray(depot.offset)])  # the depot's asteroid is solid too
        radii = np.append(radii, belts.DEPOT_RADIUS)
        ids.append(depot.id)
        reach = float(np.linalg.norm(pos - c)) - belts.DEPOT_DISTANCE - world.ship.spec.radius - belts.DEPOT_RADIUS
        if reach > 0.0:
            return
        new_pos, new_vel, strikes = belts.collide(pos, np.asarray(self.ship.vel, dtype=np.float64),
                                                  np.asarray(fvel, dtype=np.float64), world.ship.spec.radius,
                                                  c + offsets, radii, ids)
        if strikes or new_pos is not pos:
            self.ship.pos = (float(new_pos[0]), float(new_pos[1]), float(new_pos[2]))
            self.ship.vel = (float(new_vel[0]), float(new_vel[1]), float(new_vel[2]))
            self._strikes += strikes

    def _update_field(self, world, places: dict) -> None:  # type: ignore[no-untyped-def]
        """The field the ship is near this frame, its live rocks placed (``None`` far from every field)."""
        near = belts.nearest_field(places, self.ship.pos) if self.eva is None else None
        if near is None or near[1] > belts.FIELD_ACTIVE:
            self.rock_field = None
            self.depot_here = None
            return
        centre, vel = places[near[0]]
        self.rock_field = belts.place(near[0], centre, vel, self.ship.pos, world.mining.destroyed)
        depot = belts.depot_for(near[0])
        self.depot_here = (depot, _add(centre, depot.offset), tuple(vel))

    # The Vanecroft depots and the player's rigs (the miner update) -----------------------------------------------
    def dock_status(self) -> tuple[object | None, str]:
        """``(depot, "")`` when the ship may dock at the depot beside this field now, else ``(depot or None,
        why not)``."""
        here = self.depot_here
        if here is None or self.landed is not None or self.eva is not None:
            return None, ""
        depot, pos, vel = here
        gap = _len(_sub(self.ship.pos, pos)) - belts.DEPOT_RADIUS
        if gap > belts.DEPOT_DOCK_REACH:
            return depot, ""
        rel = _len(_sub(self.ship.vel, vel))
        if rel > belts.DEPOT_DOCK_SPEED:
            return depot, f"TOO FAST TO DOCK ({rel:.0f} > {belts.DEPOT_DOCK_SPEED:.0f} M/S)"
        if self.warp != 1:
            return depot, "LEAVE TIME WARP TO DOCK"
        return depot, ""

    def can_dock(self) -> bool:
        depot, reason = self.dock_status()
        if depot is None or reason:
            return False
        _, pos, _ = self.depot_here
        return _len(_sub(self.ship.pos, pos)) - belts.DEPOT_RADIUS <= belts.DEPOT_DOCK_REACH

    def place_beside_depot(self) -> None:
        """Leave the ship just off the depot it docked at, at rest beside it, nose away from it."""
        from starbound_remastered.sim.sol.flight import from_axes

        if self.depot_here is None:
            return
        depot, pos, vel = self.depot_here
        out = _sub(self.ship.pos, pos)
        n = _len(out)
        out = _scale(out, 1.0 / n) if n > 1e-6 else (1.0, 0.0, 0.0)
        p = _add(pos, _scale(out, belts.DEPOT_RADIUS + belts.DEPOT_UNDOCK))
        self.ship.pos = self.ship.prev_pos = p
        self.ship.vel = tuple(vel)
        up = (0.0, 0.0, 1.0) if abs(out[2]) < 0.9 else (1.0, 0.0, 0.0)
        self.ship.q = from_axes(out, up)

    def rig_rock_position(self, rig) -> Vec3 | None:  # type: ignore[no-untyped-def]
        """Where one of this system's rigs is (its rock, session frame), when its field is the one simulated."""
        fs = self.rock_field
        if fs is None or rig.place != self.system or rig.field_id != fs.field_id:
            return None
        i = belts.rock_index(fs.field_id).get(rig.rock_id)
        if i is None:
            return None
        o = fs.rocks.offsets[i]
        return _add(fs.centre, (float(o[0]), float(o[1]), float(o[2])))

    def rig_interaction(self, world) -> tuple[str, object, str]:  # type: ignore[no-untyped-def]
        """As ``SpaceWorld.rig_interaction``, in the six-axis fields: ``("collect", rig, hint)``,
        ``("anchor", rock index, hint)`` or ``("", None, why not or "")``."""
        import numpy as np

        from starbound_remastered.content.company import RIG_ITEM, RIG_MIN_ROCK, RIG_REACH

        fs = self.rock_field
        if fs is None or self.landed is not None or self.eva is not None:
            return "", None, ""
        for rig in world.rigs.rigs:
            p = self.rig_rock_position(rig)
            if p is not None and _len(_sub(self.ship.pos, p)) <= RIG_REACH + rig.rock_radius:
                world.rigs.update(world)
                what = "PACK UP THE RIG" if rig.worked_out and rig.spent(world.mining) and not rig.held else \
                    f"COLLECT {rig.held} ORE FROM THE RIG"
                return "collect", rig, what
        if world.ship.cargo.units(RIG_ITEM) <= 0 or not len(fs.index):
            return "", None, ""
        gaps = np.linalg.norm(fs.centres - np.asarray(self.ship.pos), axis=1) - fs.radii
        gaps[fs.radii < RIG_MIN_ROCK] = np.inf
        k = int(np.argmin(gaps))
        if gaps[k] > RIG_REACH:
            return "", None, ""
        i = int(fs.index[k])
        reason = world.rigs.can_anchor(world, fs.rocks.ids[i])
        return ("anchor", i, "ANCHOR A MINING RIG TO THIS ROCK") if not reason else ("", None, reason)

    def anchor_rig(self, world, i: int):  # type: ignore[no-untyped-def]
        """Anchor a rig from the hold to rock ``i`` of the field being simulated."""
        fs = self.rock_field
        assert fs is not None
        return world.rigs.anchor(world, place=self.system, field_id=fs.field_id,
                                 field_name=BY_ID[fs.field_id].name, rock_id=fs.rocks.ids[i],
                                 rock_seed=int(fs.rocks.seeds[i]), rock_radius=float(fs.rocks.radii[i]),
                                 composition=belts.composition(fs.rocks, i))

    def laser_origin(self) -> tuple[Vec3, Vec3]:
        """Where the mining laser leaves the nose, and its direction (session frame)."""
        f = self.ship.forward
        return _add(self.ship.pos, _scale(f, LASER_NOSE)), f

    def _mine(self, world, firing: bool, dt: float) -> list:  # type: ignore[no-untyped-def]
        """The mining laser on the field's rocks: the planar game's laser, heat and hold, in three dimensions.
        A rock mined out is gone (no fragments: they would need three-dimensional drift of their own)."""
        import numpy as np
        from pygame.math import Vector2

        from starbound_remastered.sim.mining import AsteroidDepleted, CargoFull, LaserOverheated, OreExtracted

        laser = world.laser
        events: list = []
        self.laser_rock, self.laser_end = -1, None
        if not laser.installed:
            return events
        fs = self.rock_field
        hit = None
        origin, direction = self.laser_origin()
        if fs is not None and len(fs.index):
            hit = belts.ray_hit(np.asarray(origin), np.asarray(direction), fs.centres, fs.radii, laser.range)
        laser.firing = firing and not laser.overheated
        if not laser.firing:
            laser.heat = max(0.0, laser.heat - laser.cool_rate * dt)
            laser.progress = 0.0 if not firing else laser.progress
            if laser.overheated and laser.heat <= laser.resume_heat:
                laser.overheated = False
            if hit is not None:
                self.laser_rock = hit[0]
            return events
        self.laser_end = _add(origin, _scale(direction, hit[1] if hit is not None else laser.range))
        laser.heat += (laser.heat_rate if hit is not None else laser.idle_heat_rate) * dt
        if laser.heat >= 100.0:
            laser.heat, laser.overheated, laser.firing = 100.0, True, False
            events.append(LaserOverheated())
            return events
        if hit is None:
            laser.progress = 0.0
            return events
        self.laser_rock = hit[0]
        assert fs is not None
        i = int(fs.index[hit[0]])
        rid = fs.rocks.ids[i]
        comp = belts.composition(fs.rocks, i)
        mining = world.mining
        laser.progress += laser.rate * dt
        while laser.progress >= 1.0:
            laser.progress -= 1.0
            remaining = mining.remaining(rid, comp)
            if remaining <= 0:
                break
            n = mining.mined.get(rid, 0)
            resource_id = comp.resource_at(fs.rocks.seeds[i], n)
            mining.mined[rid] = n + 1
            mining.cut += 1
            stored = world.ship.cargo.add(resource_id, 1) == 1
            events.append(OreExtracted(resource_id, stored, Vector2()))
            if not stored:
                events.append(CargoFull(resource_id))
            if remaining - 1 <= 0:
                mining.destroyed.add(rid)
                mining.mined.pop(rid, None)
                events.append(AsteroidDepleted(rid, Vector2(), float(fs.rocks.radii[i]), 0))
                laser.progress = 0.0
                self._update_field(world, self.places())
                self.laser_rock = -1
                break
        return events

    def _contact(self, places: dict, snap: SystemSnapshot, world) -> None:  # type: ignore[no-untyped-def]
        """Stars, the giants' depths, tides and event horizons (solid ground pushes back through
        ``_ground_contact``)."""
        ship = self.ship
        for k, (p, _) in places.items():
            b = BY_ID[k]
            if b.solid or b.field:
                continue
            rel = _sub(ship.pos, p)
            r = _len(rel)
            if b.kind in ("black hole", "neutron star", "white dwarf"):
                # The pull differs along the hull by 2 GM L / r³: past the limit the structure is torn.
                tide = 2.0 * b.gm * TIDAL_LENGTH / max(r, b.radius) ** 3
                self._tidal_excess = max(self._tidal_excess, tide / TIDAL_LIMIT - 1.0)
            if r > b.radius * 1.2:
                continue
            ground = surface_radius(b, snap[k].axes, rel)
            if b.stellar:
                if r < ground:
                    if b.kind == "black hole":
                        self._horizon = b.name
                        world.systems.damage(1.0e6, "the event horizon")
                    else:
                        world.systems.damage(1.0e4, b.name)
                continue
            air = b.atmosphere
            assert air is not None
            if r < ground - CRUSH_HEIGHTS * air.scale_height:
                self._crushed = True

    def _solid_near(self, places: dict) -> tuple[str, Vec3, Vec3] | None:
        """The solid body the ship is within reach of the ground of (its id, position and velocity)."""
        for k, (p, v) in places.items():
            b = BY_ID[k]
            if not b.solid:
                continue
            rel = _sub(self.ship.pos, p)
            high = landing.highest(b)
            if _len(rel) - surface_radius(b, self.snapshot[k].axes, rel) < high + CONTACT_RANGE:
                return k, p, v
        return None

    def _ground_contact(self, places: dict, snap: SystemSnapshot, mass_t: float) -> landing.ContactResult | None:
        near = self._solid_near(places)
        if near is None:
            self._touching.clear()
            return None
        k, p, v = near
        b = BY_ID[k]
        axes = snap[k].axes
        rel = _sub(self.ship.pos, p)
        # Cheap rejection: well above the ground under the ship.
        ground_r = self.ground.radius(b, axes, rel, terrain_detail(max(0.0, self.altitude)), "radar")
        if _len(rel) - ground_r > CONTACT_RANGE:
            self._touching.clear()
            return None

        def surf_vel(r: Vec3) -> Vec3:
            return _add(v, ephemeris.surface_velocity(b, axes, r))

        return landing.contacts(self.ground, b, axes, p, surf_vel, self.ship.pos, self.ship.vel, self.ship.q,
                                self.ship.omega, mass_t, self.gear_level, self._touching)

    def _after_contact(self, contact: landing.ContactResult | None, controls: Controls6, snap: SystemSnapshot,
                       places: dict, h: float) -> None:
        """Impacts, scraping and coming to rest after a substep."""
        self.contact = contact
        if contact is None or not (any(contact.pads) or contact.hull):
            self._rest = 0.0
            self._air_time += h
            if self._air_time > AIRBORNE_AFTER:
                self._airborne = True
            return
        self._air_time = 0.0
        near = self._solid_near(places)
        body = near[0] if near else self.surface_body
        for part, speed in contact.impacts:
            kind, name = part.split(":", 1)
            off = dict(landing.pad_offsets(self.gear_level)).get(name) if kind == "pad" else dict(landing.HULL).get(name)
            point = qrotate(self.ship.q, off) if off is not None else (0.0, 0.0, 0.0)
            self.events.append(GroundContact("", "info", speed, part, point))
            limit = landing.SAFE_TOUCHDOWN if kind == "pad" else landing.HULL_SAFE
            self._impacts.append((body, speed, limit, kind))
        if self._airborne and any(contact.pads):
            self._airborne = False
            speed = max((sp for part, sp in contact.impacts if part.startswith("pad:")), default=0.0)
            good = speed <= landing.SAFE_TOUCHDOWN
            self.events.append(Touchdown(f"TOUCHDOWN {speed:.1f} M/S" if good else f"HARD LANDING {speed:.1f} M/S",
                                         "good" if good else "danger", speed, body))
        self._scrape = max(self._scrape, contact.scrape if contact.hull else 0.0)
        p, v = places[body]
        rel = _sub(self.ship.pos, p)
        surf = _add(v, ephemeris.surface_velocity(BY_ID[body], snap[body].axes, rel))
        still = (_len(_sub(self.ship.vel, surf)) < landing.REST_SPEED and _len(self.ship.omega) < landing.REST_SPIN
                 and not controls.any)
        settled = sum(contact.pads) >= 3 if self.gear_level > 0.5 else bool(contact.hull)
        self._rest = self._rest + h if still and settled else 0.0
        if self._rest >= landing.REST_TIME:
            self._rest = 0.0
            self._land(body, snap, p)

    def hover_available(self) -> bool:
        """The hover hold works over solid ground within ``HOVER_RANGE``."""
        b = BY_ID[self.surface_body]
        return b.solid and self.altitude <= HOVER_RANGE

    def _hover(self, controls: Controls6, places: dict, perf: Performance) -> tuple[Vec3 | None, Vec3 | None, Controls6]:
        """The hover hold: level, holding the asked-for vertical speed, not drifting."""
        k = self.surface_body
        b = BY_ID[k]
        if not self.hover_available():
            return None, None, controls
        p, v = places[k]
        rel = _sub(self.ship.pos, p)
        up = _unit(rel)
        surf = _add(v, ephemeris.surface_velocity(b, self.snapshot[k].axes, rel))
        vel_rel = _sub(self.ship.vel, surf)
        g = _len(gravity(self.ship.pos, places))
        aim, up_aim = landing.level_aim(self.ship.q, up)
        strafe = landing.hover_strafe(self.ship.q, up, vel_rel, g, perf.rcs, controls.strafe[2],
                                      (controls.strafe[1], 0.0), controls.strafe[0])
        if controls.yaw or controls.pitch:
            aim = None  # the stick turns the ship; levelling resumes when it is let go
        return aim, up_aim, Controls6(throttle=controls.throttle, roll=controls.roll, pitch=controls.pitch,
                                      yaw=controls.yaw, strafe=strafe, brake=controls.brake)

    # The autoland -------------------------------------------------------------------------------------------
    def autoland_status(self, world) -> str:  # type: ignore[no-untyped-def]
        """Why the autoland can't take the ship down now, or ``""``."""
        from starbound_remastered.sim.planet import autoland as A

        if self.landed is not None:
            return "ALREADY LANDED"
        if self.eva is not None:
            return "BOARD THE SHIP FIRST"
        if world.systems.lost:
            return "SHIP DISABLED"
        if self.trip is not None or self.voyage is not None or self.jump_charge is not None:
            return "DRIVES ENGAGED"
        b = BY_ID[self.surface_body]
        if not b.solid:
            return "NO SOLID SURFACE BELOW"
        if self.altitude > AUTOLAND_RANGE:
            return f"TOO HIGH FOR THE AUTOLAND - BELOW {AUTOLAND_RANGE / 1000:,.0f} KM"
        g = b.gm / (b.radius * b.radius)
        return A.feasible(g, self.performance(world))

    def toggle_autoland(self, world) -> str:  # type: ignore[no-untyped-def]
        """Engage or cancel the autoland; returns why not, or ``""``."""
        if self.autoland:
            self.autoland = ""
            self.events.append(SolEvent("AUTOLAND OFF", "warning"))
            return ""
        reason = self.autoland_status(world)
        if reason:
            return reason
        self.autoland = "brake"
        self.warp_index = min(self.warp_index, WARP_LEVELS.index(PHYSICS_WARP))
        self.events.append(SolEvent(f"AUTOLAND ENGAGED - {BY_ID[self.surface_body].name.upper()}", "good"))
        return ""

    def _autoland_step(self, places: dict, perf: Performance, h: float) -> tuple[Vec3 | None, Vec3 | None, Controls6]:
        from starbound_remastered.sim.planet import autoland as A

        k = self.surface_body
        b = BY_ID[k]
        if not b.solid:
            self.autoland = ""
            return None, None, Controls6()
        p, v = places[k]
        rel = _sub(self.ship.pos, p)
        up = _unit(rel)
        surf = _add(v, ephemeris.surface_velocity(b, self.snapshot[k].axes, rel))
        vel_rel = _sub(self.ship.vel, surf)
        g = _len(gravity(self.ship.pos, places))
        standing = self.contact is not None and any(self.contact.pads)
        height = max(0.0, self.instruments.radar if self.instruments.radar is not None and self.altitude < 5.0e3
                     else self.altitude)
        if self.landing_site is not None and k == "moon" and not standing:
            # Steer to the site: a sideways velocity towards it that dies out over it is what the autoland holds.
            pad = ephemeris.from_body(self.snapshot[k].axes, self.landing_site)
            off = _sub(pad, _scale(up, _dot(pad, up)))
            away = _len(off) * _len(rel)
            if away < SITE_STEER:
                fastest = 60.0 if height > A.HOVER_FROM else 5.0
                vel_rel = _sub(vel_rel, _scale(_unit(off), min(fastest, away * 0.12)) if away > 0.5 else (0.0, 0.0, 0.0))
        phase, aim, up_aim, ctl = A.controls(self.ship.q, up, vel_rel, height, g, perf, standing)
        if phase in ("hover", "settle"):
            self.ship.hold = "hover"  # on the pads the hover hold lets the ship settle onto all of them
        if phase == "settle":
            # The computer calls it landed once the ship has stood nearly still on its pads for a moment (a
            # ship rocking a little on three pads of a slope never meets the strict rest check).
            pads = sum(self.contact.pads) if self.contact is not None else 0
            if pads >= 3 and _len(vel_rel) < A.SETTLE_SPEED and _len(self.ship.omega) < A.SETTLE_SPIN:
                self._settle += h
                if self._settle >= A.SETTLE_TIME:
                    self._settle = 0.0
                    self._land(k, self.snapshot, p)
                    return None, None, Controls6()
            else:
                self._settle = 0.0
        if phase != self.autoland:
            if phase == "hover" and not 0.0 <= self.t - self._final_at < 60.0:  # once, though the phase may waver
                self._final_at = self.t
                self.events.append(SolEvent("AUTOLAND: FINAL DESCENT", "info"))
            self.autoland = phase
        if height < A.GEAR_AT and not self.gear_down:
            self.toggle_gear()
        return aim, up_aim, ctl

    def _land(self, body_id: str, snap: SystemSnapshot, centre: Vec3) -> None:
        axes = snap[body_id].axes
        ship = self.ship
        rel = _sub(ship.pos, centre)
        q_body = _body_quat(axes)
        self.landed = Landed(body_id, ephemeris.to_body(axes, rel), qmul(qconj(q_body), ship.q))
        self.autoland = ""
        self.landing_site, self.landing_name = None, ""
        ship.omega = (0.0, 0.0, 0.0)
        self.warp_index = min(self.warp_index, WARP_LEVELS.index(PHYSICS_WARP))
        self.events.append(SolEvent(f"LANDED ON {BY_ID[body_id].name.upper()} - ENGINES SAFE", "good"))
        if body_id not in self.landings:
            self.landings.append(body_id)
            self.first_landings.append(body_id)

    def _hold_landed(self, places: dict, snap: SystemSnapshot, t: float, controls: Controls6, perf: Performance) -> None:
        """Keep a landed ship in the body's rotating frame until its engines lift it."""
        landed = self.landed
        assert landed is not None
        p, v = places[landed.body]
        axes = ephemeris.orientation(BY_ID[landed.body], t)
        ship = self.ship
        ship.prev_pos, ship.prev_q = ship.pos, ship.q
        rel = ephemeris.from_body(axes, landed.rel)
        ship.pos = _add(p, rel)
        ship.vel = _add(v, ephemeris.surface_velocity(BY_ID[landed.body], axes, rel))
        ship.q = qmul(_body_quat(axes), landed.q_rel)
        ship.main_level, ship.effort = 0.0, 0.0
        ship.rcs_levels = ship.torque_levels = (0.0, 0.0, 0.0)
        if controls.any and self.eva is None:
            # Any input hands the ship back to the physics: the struts hold it until the thrust lifts it.
            self.landed = None
            self._rest = 0.0
            self._airborne = False
            self.events.append(SolEvent("ENGINES LIVE", "info"))

    # Environment -----------------------------------------------------------------------------------------------
    def _update_environment(self, places: dict) -> None:
        ship = self.ship
        self.gravity_now = gravity(ship.pos, places)
        self.reference = reference_body(ship.pos, places)
        best, best_alt = next(iter(places)), math.inf
        for k, (p, _) in places.items():
            b = BY_ID[k]
            if b.field:
                continue  # an asteroid field's centre: no surface to be above
            rel = _sub(ship.pos, p)
            alt = _len(rel) - surface_radius(b, self.snapshot[k].axes, rel)
            if alt < best_alt:
                best, best_alt = k, alt
        b = BY_ID[best]
        if landing.has_terrain(b) and best_alt < TERRAIN_ALTITUDE:
            p = places[best][0]
            rel = _sub(ship.pos, p)
            best_alt = _len(rel) - self.ground.radius(b, self.snapshot[best].axes, rel,
                                                      terrain_detail(max(best_alt, 0.0)), "radar")
        self.surface_body, self.altitude = best, best_alt
        self._update_instruments(places)
        near = [k for k in places if not BY_ID[k].luminous]
        self.star = brightest_star(ship.pos, places)
        self.sunlit = sunlit_fraction(ship.pos, places, near, self.star) if self.star else 0.0
        self.insolation = insolation(ship.pos, places, near)
        self.tidal, self.dilation = 0.0, 1.0
        for k, (p, _) in places.items():
            b = BY_ID[k]
            if b.kind in ("black hole", "neutron star", "white dwarf"):
                r = max(_len(_sub(ship.pos, p)), b.radius)
                self.tidal = max(self.tidal, 2.0 * b.gm * TIDAL_LENGTH / r ** 3)
                self.dilation = min(self.dilation, math.sqrt(max(0.0, 1.0 - 2.0 * b.gm / (r * C * C))))
        self._update_space()
        k, rho, wind = self._air_at(ship.pos, places)
        self.density = rho
        speed = _len(_sub(ship.vel, wind)) if rho > 0 else 0.0
        self.heat_flux = SUTTON_GRAVES * math.sqrt(rho / NOSE_RADIUS) * speed ** 3 if rho > 0 else 0.0
        self.scooping = bool(k) and BY_ID[k].kind in ("gas giant", "ice giant") and rho * speed > SCOOP_FLOW * 0.02
        self._scoop_share = min(1.0, rho * speed / SCOOP_FLOW) if self.scooping else 0.0

    def _update_space(self) -> None:
        """The plasma region and, now and then, the small-body census (Sol's heliosphere and belts; around
        another star the ship is in its astrosphere, whose size is not modelled: the interstellar values are
        shown past 100 AU of it)."""
        here = self.from_barycentre()
        if self.system == "sol":
            region = outer.region(here)
        else:
            region = outer.region(here) if _len(here) < 100.0 * AU else outer.Region(
                "INTERSTELLAR MEDIUM", outer.ISM_DENSITY, outer.ISM_TEMPERATURE, outer.ISM_SPEED, outer.ISM_FIELD, 2.4)
            if region.name != "INTERSTELLAR MEDIUM":
                region = outer.Region("STELLAR WIND", region.density, region.temperature, region.speed,
                                      region.field, region.cosmic_rays)
        before = self.space.name if self.space is not None else ""
        self.space = region
        if self.system == "sol" and before and region.name != before:
            boundary = {("SOLAR WIND", "HELIOSHEATH"): "TERMINATION SHOCK",
                        ("HELIOSHEATH", "INTERSTELLAR MEDIUM"): "HELIOPAUSE"}.get((before, region.name))
            inward = {("HELIOSHEATH", "SOLAR WIND"): "TERMINATION SHOCK",
                      ("INTERSTELLAR MEDIUM", "HELIOSHEATH"): "HELIOPAUSE"}.get((before, region.name))
            name = boundary or inward
            if name:
                au = _len(here) / AU
                self.events.append(SolEvent(f"CROSSED THE {name} AT {au:.1f} AU - "
                                            f"{'NOW IN ' + region.name if boundary else 'BACK IN ' + region.name}",
                                            "good"))
                if boundary and name not in self.crossings:
                    self.crossings.append(name)
                    self._new_crossings.append((name, au))
        belt = None
        star = BY_ID[self.star] if self.star in BY_ID else None
        if star is not None and belts.BY_SYSTEM.get(self.system):
            sp = self.snapshot.bodies.get(self.star)
            if sp is not None:
                belt = belts.belt_at(self.system, _sub(self.ship.pos, sp.pos))
        population = belt.name if belt is not None else outer.population_at(here) if self.system == "sol" else ""
        if population:
            if abs(self.t - self._census_at) > 3600.0 or self.census is None or self.census.population != population:
                self._census_at = self.t
                if belt is not None:
                    sp = self.snapshot.bodies[self.star]
                    self.census = belts.census(self._belt_bodies, belt, _sub(self.ship.pos, sp.pos), self.t)
                else:
                    self.census = outer.census(self._small, here, self.t)
        else:
            self.census = None

    def _update_instruments(self, places: dict) -> None:
        b = BY_ID[self.surface_body]
        before = self.instruments.radar
        if not b.solid or self.altitude > landing.RADAR_RANGE * 1.5:
            self.instruments = landing.Instruments(body=b.id)
            return
        p, v = places[b.id]
        axes = self.snapshot[b.id].axes
        rel = _sub(self.ship.pos, p)
        surf = _add(v, ephemeris.surface_velocity(b, axes, rel))
        self.instruments = landing.instruments(self.ground, b, axes, p, self.ship.pos, _sub(self.ship.vel, surf),
                                               self.ship.q, self.gear_level, self.landed is not None)
        c = landing.callout(before, self.instruments.radar)
        if c is not None and self.landed is None:
            self.events.append(Callout(f"{c:,.0f}", "callout", c))

    def night_side(self) -> bool:
        """Whether what hides the Sun is the body under the ship (night), rather than another (an eclipse)."""
        body = self.surface_body
        if BY_ID[body].stellar or not self.star or self.altitude > BY_ID[body].radius:
            return False
        places = self.places()
        others = [k for k in places if k != body and not BY_ID[k].luminous]
        return sunlit_fraction(self.ship.pos, places, others, self.star) > self.sunlit + 0.02

    # Extravehicular activity ---------------------------------------------------------------------------------------
    def eva_status(self, world) -> str:  # type: ignore[no-untyped-def]
        """Why the pilot can't go outside now, or ``""``."""
        from starbound_remastered.sim.sol.eva import can_walk_on

        if self.eva is not None:
            return "ALREADY OUTSIDE"
        if world.systems.lost:
            return "SHIP DISABLED"
        if self.landed is None:
            return "LAND FIRST - THE SHIP MUST BE STANDING STILL"
        return can_walk_on(BY_ID[self.landed.body])

    def ship_on_ground(self) -> tuple[Vec3, tuple[Vec3, Vec3, Vec3]] | None:
        """The landed ship's centre and axes (forward, left, up) in its body's frame."""
        if self.landed is None:
            return None
        q = self.landed.q_rel
        return self.landed.rel, (qrotate(q, (1.0, 0.0, 0.0)), qrotate(q, (0.0, 1.0, 0.0)), qrotate(q, (0.0, 0.0, 1.0)))

    def start_eva(self, world) -> str:  # type: ignore[no-untyped-def]
        from starbound_remastered.sim.sol.eva import Eva

        reason = self.eva_status(world)
        if reason:
            return reason
        assert self.landed is not None
        pos, axes = self.ship_on_ground()  # type: ignore[misc]
        eva = Eva.leaving(self.landed.body, pos, axes)
        if eva.ground is not None:
            eva.ground.cache = self.ground.cache_for(eva.body)  # one set of patches for the ship and the walker
        eva.footprints = self.footprints
        self.eva = eva
        frontier = getattr(world, "frontier", None)
        if frontier is not None and frontier.active:
            frontier.equip(eva, self.ship_on_ground())
        self.warp_index = 0
        if self.galaxy and world.planetfall is not None:
            from starbound_remastered.sim.planet import planetfall

            planetfall.attach_expedition(world, self)  # the suit's rules from the first step outside
        self.events.append(SolEvent(f"OUTSIDE ON {BY_ID[self.landed.body].name.upper()}", "good"))
        return ""

    def board(self, world) -> str:  # type: ignore[no-untyped-def]
        """Climb back aboard; samples go into the hold and the journal. Returns why not, or ``""``."""
        eva = self.eva
        if eva is None:
            return "NOT OUTSIDE"
        ship = self.ship_on_ground()
        if ship is None or not eva.near_hatch(*ship):
            return "GET TO THE LADDER FIRST"
        self._end_eva(world, keep_samples=True)
        self.events.append(SolEvent("ABOARD - SUIT RECHARGING", "good"))
        return ""

    def _end_eva(self, world, keep_samples: bool) -> None:  # type: ignore[no-untyped-def]
        eva = self.eva
        self.eva = None
        if eva is None:
            return
        galaxy = eva.body.startswith("gx:")
        if eva.expedition is not None:
            if not keep_samples:
                eva.expedition.carried.clear()
            else:
                from starbound_remastered.sim.planet import planetfall

                found, lost = planetfall.bank_finds(world, eva)
                if found or lost:
                    text = f"{found} FIND{'S' if found != 1 else ''} STOWED IN THE HOLD"
                    if lost:
                        text += f" - {lost} LEFT OUTSIDE: THE HOLD IS FULL"
                    self.events.append(SolEvent(text, "good" if not lost else "warning"))
        if not keep_samples or not eva.samples:
            return
        carried: dict[str, int] = {}
        for sample in eva.samples:
            carried[sample.resource] = carried.get(sample.resource, 0) + 1
            if not galaxy:  # a galaxy world's samples count for its science missions instead
                world.record_sol_sample(BY_ID[eva.body].name, sample.geology, sample.lat, sample.lon)
        left = world.bank_samples(carried, eva.body[3:] if galaxy else "")
        stored = len(eva.samples) - sum(left.values())
        text = f"{stored} SAMPLE{'S' if stored != 1 else ''} STOWED IN THE HOLD"
        if left:
            text += f" - {sum(left.values())} LEFT OUTSIDE: THE HOLD IS FULL"
        self.events.append(SolEvent(text, "good" if not left else "warning"))

    def step_eva(self, world, controls, dt: float) -> list:  # type: ignore[no-untyped-def]
        """One step on foot (the ship stays held on the ground). Returns the walk's events."""
        from starbound_remastered.sim.sol.eva import Recalled

        eva = self.eva
        if eva is None:
            return []
        ship = self.ship_on_ground()
        if eva.body == "moon":
            self._place_blocks(world, eva)
        events = eva.step(controls, dt, *(ship if ship else (None, None)))
        if any(isinstance(e, Recalled) for e in events):
            self._end_eva(world, keep_samples=False)
        return events

    def _place_blocks(self, world, eva) -> None:  # type: ignore[no-untyped-def]
        """What stands around the walker (landers, the base), looked up twice a second."""
        if eva.blocks and self.t - self._blocks_at < 0.5 and self.t >= self._blocks_at:
            return
        from starbound_remastered.sim.sol.frontier import PROPS, SITE_NEAR

        self._blocks_at = self.t
        frontier = getattr(world, "frontier", None)
        props = frontier.props(eva.pos, SITE_NEAR) if frontier is not None else []
        eva.blocks = [(p, PROPS[kind]) for kind, p, _ in props if PROPS[kind] > 0.0] or [((0.0, 0.0, 0.0), 0.0)]

    # The landing gear ---------------------------------------------------------------------------------------------
    def toggle_gear(self) -> str:
        """Deploy or stow the landing gear; returns why not, or ``""``."""
        if self.gear_down:
            if self.landed is not None or (self.contact is not None and any(self.contact.pads)):
                return "GEAR LOCKED - THE SHIP IS STANDING ON IT"
            self.gear_down = False
            self.events.append(SolEvent("GEAR UP", "info"))
        else:
            self.gear_down = True
            self.events.append(SolEvent("GEAR DOWN", "info"))
        return ""

    def _step_gear(self, dt: float) -> None:
        target = 1.0 if self.gear_down else 0.0
        if self.gear_level != target:
            step = dt / landing.GEAR_TIME
            self.gear_level = min(target, self.gear_level + step) if target > self.gear_level else max(target, self.gear_level - step)

    def _safety_warp_stops(self) -> None:
        if self.warp <= 1:
            return
        if self.density > 0.0 and self.warp > 5:
            self.warp_index = WARP_LEVELS.index(5)
            self.events.append(WarpDropped("TIME WARP SLOWED: ATMOSPHERE", "warning"))
        elif self.landed is None and self.altitude < 2.0e4 and self.warp > PHYSICS_WARP:
            self.warp_index = WARP_LEVELS.index(PHYSICS_WARP)
            self.events.append(WarpDropped("TIME WARP SLOWED: SURFACE NEAR", "warning"))

    def _systems(self, world, dt: float, effort: float) -> None:  # type: ignore[no-untyped-def]
        """Damage from this step and the planar systems' step; their events go to ``world.survival_events``
        as in the galaxy (warnings, damage, repairs, the ship lost)."""
        from starbound_remastered.sim.survival import SystemsInput

        hits = []
        if self._crushed:
            hits.append(world.systems.damage(CRUSH_DAMAGE * dt, "pressure"))
            self.events.append(SolEvent("HULL BUCKLING UNDER THE PRESSURE - CLIMB", "danger"))
            self._crushed = False
        if self._tidal_excess > 0.0:
            hits.append(world.systems.damage(TIDAL_DAMAGE * self._tidal_excess * dt * max(1, self.warp), "tides"))
            self.events.append(SolEvent(f"TIDAL STRESS {self.tidal:,.0f} M/S² ALONG THE HULL - PULL AWAY", "danger"))
        self._tidal_excess = 0.0
        if self._horizon:
            self.events.append(SolEvent(f"CROSSED THE EVENT HORIZON OF {self._horizon.upper()}", "danger"))
            self._horizon = ""
        hull_hit = 0.0
        for k, speed, limit, part in self._impacts:
            if speed > limit:
                hits.append(world.systems.damage((speed - limit) * landing.TOUCHDOWN_DAMAGE, "collision"))
                if part == "hull":
                    hull_hit = max(hull_hit, speed)
        if hull_hit > 0.0:
            self.events.append(SolEvent(f"HULL STRUCK THE GROUND AT {hull_hit:.1f} M/S", "danger"))
        self._impacts = []
        rock_hit = max((s.speed for s in self._strikes), default=0.0)
        for s in self._strikes:
            if s.speed > belts.STRIKE_LIMIT:
                hits.append(world.systems.damage((s.speed - belts.STRIKE_LIMIT) * landing.TOUCHDOWN_DAMAGE,
                                                 "collision"))
        if rock_hit > belts.STRIKE_LIMIT:
            self.events.append(SolEvent(f"HULL STRUCK AN ASTEROID AT {rock_hit:.1f} M/S", "danger"))
        elif rock_hit > 0.3:
            self.events.append(SolEvent(f"BUMPED AN ASTEROID AT {rock_hit:.1f} M/S", "warning"))
        self._strikes = []
        if self._scrape > 0.3:
            hits.append(world.systems.damage(landing.SCRAPE_DAMAGE * self._scrape * dt, "collision"))
        self._scrape = 0.0
        if self.heat_flux > HEAT_LIMIT:
            hits.append(world.systems.damage(HEAT_DAMAGE * (self.heat_flux / HEAT_LIMIT - 1.0) * dt * max(1, self.warp),
                                             "entry heat"))
        if self.scooping:
            world.systems.fuel.add((SCOOP_RATE * self._scoop_share - SCOOP_RATE) * dt)  # step() adds the full rate
        # Planar systems step at the normal clock (see the module docstring); fuel by the burns' effort.
        world.survival_events = [h for h in hits if h is not None] + world.systems.step(
            dt, SystemsInput(effort=effort, insolation=self.insolation, scooping=self.scooping,
                             braking=self.ship.braking, closed_loop=True), world.ship.cargo)

    # Information ---------------------------------------------------------------------------------------------
    def orbit(self, body_id: str | None = None) -> dict[str, float]:
        """The ship's two-body orbit about ``body_id`` (default: the reference body)."""
        body_id = body_id or self.reference
        rel, vel = self.relative(body_id)
        return ephemeris.osculating(rel, vel, BY_ID[body_id].gm)

    def surface_speed(self) -> tuple[float, float, float]:
        """Speed relative to the surface below (co-rotating), the vertical and the horizontal parts."""
        b = BY_ID[self.surface_body]
        p, v = self.body_state(b.id)
        rel = _sub(self.ship.pos, p)
        axes = self.snapshot[b.id].axes
        surf = _add(v, ephemeris.surface_velocity(b, axes, rel)) if not b.stellar else v
        vr = _sub(self.ship.vel, surf)
        up = _unit(rel)
        vertical = _dot(vr, up)
        horizontal = _len(_sub(vr, _scale(up, vertical)))
        return _len(vr), vertical, horizontal

    def light_time(self, body_id: str) -> float:
        rel, _ = self.relative(body_id)
        return _len(rel) / C

    def render_state(self, alpha: float) -> tuple[float, Vec3, Quat, dict[str, tuple[Vec3, Vec3]]]:
        """What a frame shows, between the last two steps: (time, ship position, ship orientation, every
        body's position and velocity), all at the same interpolated instant."""
        ship_pos, q = self.ship.interpolated(alpha)
        prev, snap = self._prev_snap, self._snap
        if prev is not None and snap is not None and prev.t < snap.t:
            t = prev.t + (snap.t - prev.t) * max(0.0, min(1.0, alpha))
            return t, ship_pos, q, interpolate(prev, snap, t)
        return self.t, ship_pos, q, self.places()

    def body_rel_render(self, body_id: str, alpha: float = 1.0) -> Vec3:
        """A body's position relative to the ship (ecliptic), interpolated for rendering."""
        ship_pos, _ = self.ship.interpolated(alpha)
        if self._prev_snap is not None and self._snap is not None and self._prev_snap.t < self._snap.t:
            t = self._prev_snap.t + (self._snap.t - self._prev_snap.t) * alpha
            p = interpolate(self._prev_snap, self._snap, t)[body_id][0]
        else:
            p = self.snapshot[body_id].pos
        return _sub(p, ship_pos)

    # Saving -------------------------------------------------------------------------------------------------------
    def to_dict(self) -> dict:
        s = self.ship
        return {
            "t": self.t, "pos": list(s.pos), "vel": list(s.vel), "q": list(s.q), "omega": list(s.omega),
            "assist": s.assist, "hold": s.hold, "target": self.target,
            "landed": None if self.landed is None else {"body": self.landed.body, "rel": list(self.landed.rel),
                                                        "q": list(self.landed.q_rel)},
            "gear": {"down": self.gear_down, "level": self.gear_level},
            "eva": None if self.eva is None else self.eva.to_dict(),
            "footprints": [f.to_list() for f in self.footprints],
            "landings": list(self.landings),
            "system": self.system, "origin": list(self.origin), "destination": self.destination,
            "visited": list(self.visited), "crossings": list(self.crossings), "autoland": self.autoland,
            "landing": None if self.landing_site is None else [list(self.landing_site), self.landing_name],
        }

    def save_dict(self) -> dict:
        """``to_dict`` for a save, with a drive in mid-trip settled as if it had arrived (the easier rules,
        1.9.0: the game saves anywhere). A warp trip is saved dropped out at its target, in orbit; an
        interstellar voyage at the destination system's arrival point, where ``_arrive`` would leave it. A
        charging drive isn't saved (it is dropped, its fuel not yet spent)."""
        data = self.to_dict()
        trip, voyage = self.trip, self.voyage
        if trip is not None and trip.phase == "travel" and trip.site:
            pos, vel, q = self._site_state()
            data.update(pos=list(pos), vel=list(vel), q=list(q), omega=[0.0, 0.0, 0.0], autoland="brake")
        elif trip is not None and trip.phase == "travel":
            p, v = self.body_state(trip.target)
            out = trip.heading(1.0)
            pos = _add(p, _scale(out, trip.exit_distance))
            q = from_axes(_scale(out, -1.0), qrotate(self.ship.q, (0.0, 0.0, 1.0)))
            data.update(pos=list(pos), vel=list(self._circular_velocity(trip.target, pos, p, v)),
                        q=list(q), omega=[0.0, 0.0, 0.0])
        elif voyage is not None and voyage.phase == "travel":
            sys = systems.SYSTEMS[voyage.destination]
            pos, vel = systems.arrival_point(sys.id)
            q = from_axes(_unit(_scale(pos, -1.0)), (0.0, 0.0, 1.0))  # facing the system's centre
            data.update(system=sys.id, origin=[0.0, 0.0, 0.0], pos=list(pos), vel=list(vel), q=list(q),
                        omega=[0.0, 0.0, 0.0], target=sys.bodies[0], destination="")
        return data

    HISTORY = ("footprints", "landings", "visited", "crossings")

    def history(self) -> dict:
        """What the Solar System remembers of the pilot between visits: footprints, landings, systems visited
        and boundaries crossed (kept by the world when the ship leaves, ``restore_history`` on return)."""
        data = self.to_dict()
        return {key: data[key] for key in self.HISTORY}

    def restore_history(self, data: dict) -> None:
        from starbound_remastered.sim.sol.eva import MAX_FOOTPRINTS, Footprint

        self.footprints = [Footprint.from_list(f) for f in data.get("footprints", [])[-MAX_FOOTPRINTS:]]
        self.landings = [str(b) for b in data.get("landings", []) if str(b) in BY_ID]
        self.visited = [str(v) for v in data.get("visited", []) if str(v) in systems.SYSTEMS]
        self.crossings = [str(v) for v in data.get("crossings", [])]

    @staticmethod
    def from_dict(data: dict) -> "SolSession":
        from starbound_remastered.sim.sol.flight import HOLD_MODES, qnorm

        def vec(v) -> Vec3:  # type: ignore[no-untyped-def]
            if len(v) != 3:
                raise ValueError("a vector needs three components")
            out = (float(v[0]), float(v[1]), float(v[2]))
            if not all(math.isfinite(x) for x in out):
                raise ValueError("non-finite vector")
            return out

        system_id = str(data.get("system", "sol"))
        if system_id not in systems.SYSTEMS:  # a galaxy system is registered before (``World.from_planetfall``)
            raise ValueError(f"an unknown star system {system_id!r}")
        t = float(data["t"])
        if not math.isfinite(t):
            raise ValueError("a non-finite time")
        session = SolSession(t=t if system_id.startswith("gx:") else ephemeris.clamp_epoch(t))
        session.system = system_id
        session.origin = vec(data.get("origin", [0, 0, 0]))
        dest = str(data.get("destination", ""))
        session.destination = dest if dest in systems.SYSTEMS else ""
        session.visited = [str(v) for v in data.get("visited", []) if str(v) in systems.SYSTEMS]
        session.crossings = [str(v) for v in data.get("crossings", [])]
        autoland = str(data.get("autoland", ""))
        session.autoland = autoland if autoland in ("brake", "hover", "settle") else ""
        landing_at = data.get("landing")
        if landing_at and system_id == "sol":
            session.landing_site, session.landing_name = _unit(vec(landing_at[0])), str(landing_at[1])
        ship = session.ship
        ship.pos = ship.prev_pos = vec(data["pos"])
        ship.vel = vec(data["vel"])
        q = data["q"]
        if len(q) != 4:
            raise ValueError("an orientation needs four components")
        ship.q = ship.prev_q = qnorm((float(q[0]), float(q[1]), float(q[2]), float(q[3])))
        ship.omega = vec(data.get("omega", [0, 0, 0]))
        ship.assist = bool(data.get("assist", True))
        hold = str(data.get("hold", "stability"))
        ship.hold = hold if hold in HOLD_MODES else "stability"
        target = str(data.get("target", ""))
        session.target = target if target in BY_ID and systems.SYSTEM_OF.get(target) == system_id else ""
        landed = data.get("landed")
        if landed:
            if landed["body"] not in BY_ID or systems.SYSTEM_OF.get(landed["body"]) != system_id:
                raise ValueError(f"landed on an unknown body {landed['body']!r}")
            lq = landed["q"]
            session.landed = Landed(str(landed["body"]), vec(landed["rel"]),
                                    qnorm((float(lq[0]), float(lq[1]), float(lq[2]), float(lq[3]))))
        gear = data.get("gear")
        if isinstance(gear, dict):
            session.gear_down = bool(gear.get("down", False))
            level = float(gear.get("level", 1.0 if session.gear_down else 0.0))
            session.gear_level = max(0.0, min(1.0, level)) if math.isfinite(level) else 0.0
        elif session.landed is not None:  # landed before the gear existed (1.4 Phase 3): standing on it
            session.gear_down, session.gear_level = True, 1.0
        from starbound_remastered.sim.sol.eva import MAX_FOOTPRINTS, Eva, Footprint

        session.footprints = [Footprint.from_list(f) for f in data.get("footprints", [])[-MAX_FOOTPRINTS:]]
        session.landings = [str(b) for b in data.get("landings", []) if str(b) in BY_ID]
        if data.get("eva") and session.landed is not None:
            session.eva = Eva.from_dict(data["eva"])
            session.eva.footprints = session.footprints
            if session.eva.ground is not None:
                session.eva.ground.cache = session.ground.cache_for(session.eva.body)
        session._update_environment(session.places())
        return session

