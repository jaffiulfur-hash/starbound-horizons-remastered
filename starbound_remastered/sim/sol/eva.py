"""Extravehicular activity: the pilot on foot on a solid body (the Moon above all), in a pressure suit.

**Frame.** The astronaut lives in the body's rotating, body-fixed frame (metres from its centre), where the
ground stands still; at the Moon's rotation the frame's own forces are a few millionths of a metre per
second squared and are left out. Gravity is the body's ``GM / r²`` along the local vertical.

**Moving.** On the ground the boots can only push as hard as friction allows (``BOOT_GRIP`` × the weight),
so in a sixth of a gee the astronaut starts, stops and turns slowly, the way the Apollo crews did. Walking
tops out near ``WALK_SPEED``; sprinting is the lope (``LOPE_SPEED``): every stride is a low hop. A jump
leaves the ground at ``JUMP_SPEED``: half a metre up on the Moon, two seconds in the air. Slopes steeper
than ``MAX_SLOPE`` can't be climbed and are slid down. Rocks larger than ``ROCK_BLOCK`` are obstacles.

**Suit.** Oxygen and battery run down with time (the battery faster with the helmet lamp on), with warnings
at ``SUIT_LOW`` and ``SUIT_CRITICAL``. Back aboard, the ship refills both. If the oxygen runs out the suit's
emergency recall returns the astronaut to the ship and the samples carried are lost.

**Samples** are taken from the ground underfoot (one per ``SAMPLE_SPACING`` of ground): its rock type
(``terrain.geology``) and what it yields for the hold; mature regolith sometimes holds helium-3 implanted by
the solar wind. They go into the hold, and the journal, on boarding.

**Footprints** are left at every stride, alternating feet, and kept (the newest ``MAX_FOOTPRINTS``) by the
session and in the save: there is no wind on the Moon to erase them.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from starbound_remastered.sim.sol import terrain
from starbound_remastered.sim.sol.bodies import BY_ID, Body

Vec3 = tuple[float, float, float]

WALK_SPEED = 1.0  # m/s
LOPE_SPEED = 2.2
BACK_SPEED = 0.6
TURN_RATE = math.radians(110.0)  # rad/s
BOOT_GRIP = 0.9  # traction: the push the boots get, as a share of the weight
AIR_CONTROL = 0.05  # m/s² of steering in the air (wriggling)
JUMP_SPEED = 1.3  # m/s off the ground: 0.52 m up on the Moon
LOPE_HOP = 0.55  # m/s: each loping stride's hop
MAX_SLOPE = 32.0  # degrees the boots hold on
STEP_UP = 0.35  # m: ground rising less than this in a step is walked up
HEIGHT = 1.8  # m, the suited astronaut
EYE = 1.62  # m, eye height
BODY_RADIUS = 0.35  # m, for rocks and the ship
ROCK_BLOCK = 0.25  # m: smaller rocks are stepped over
STRIDE_WALK = 1.4  # m per two steps walking (Apollo: about 0.7 m a step)
STRIDE_LOPE = 3.2  # m per two strides loping
FOOT_SPREAD = 0.14  # m, the prints' offset either side of the path
MAX_FOOTPRINTS = 800

SUIT_O2 = 1800.0  # s of oxygen
SUIT_POWER = 2400.0  # s of battery
LAMP_DRAIN = 0.6  # extra battery use with the lamp on
SUIT_LOW = 0.25
SUIT_CRITICAL = 0.1

SAMPLE_SPACING = 12.0  # m between sample sites
WADE_DEPTH = 0.6  # m of water the suit wades through (``sim.planet.surface.WADE_DEPTH``)
WADE_SLOW = 0.5  # speed share at the wading limit
HELIUM3_CHANCE = 0.25
YIELDS = {"mare basalt": "titanium", "highland anorthosite": "silicates", "impact breccia": "silicates",
          "regolith": "silicates", "icy regolith": "water_ice"}

# The rover (the Lunar Frontier): stood on, not sat in; it feeds the suit from its own tanks and battery.
ROVER_SPEED = 9.0  # m/s (the Apollo rover's record is 5.0)
ROVER_REVERSE = 3.0
ROVER_ACCEL = 2.4  # m/s²
ROVER_BRAKE = 4.5
ROVER_TURN = math.radians(55.0)  # rad/s at speed
ROVER_SLOPE = 27.0  # degrees it climbs
ROVER_BOUNCE = 1.1  # m/s: the most a bump throws it up
ROVER_RADIUS = 1.5  # m, for rocks and the ship
ROVER_ROCK = 0.45  # m: smaller rocks go under the wheels
ROVER_DECK = 0.62  # m: where the driver stands
ROVER_REACH = 3.6  # m to climb on
ROVER_O2 = 0.15  # the suit's oxygen use while driving
#: Where the rover waits beside the ship when the pilot steps out, in the ship's body frame (FLU).
ROVER_PARK = (-3.0, 13.0)

#: The hatch: where the ladder meets the ground beside the ship, in the ship's body frame (FLU).
HATCH = (2.0, 5.5, 0.0)
BOARD_RANGE = 4.0  # m from the hatch
#: The hull, for walking into it: ellipse half-axes along and across the ship (m), body frame.
HULL_HALF = (9.0, 3.0)


# Events ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class EvaEvent:
    text: str = ""
    kind: str = "info"


@dataclass(frozen=True)
class Footstep(EvaEvent):
    side: int = 1
    pos: Vec3 = (0.0, 0.0, 0.0)  # body-fixed
    speed: float = 0.0


@dataclass(frozen=True)
class EvaLanded(EvaEvent):
    impact: float = 0.0
    pos: Vec3 = (0.0, 0.0, 0.0)


@dataclass(frozen=True)
class SampleTaken(EvaEvent):
    geology: str = ""
    resource: str = ""
    pos: Vec3 = (0.0, 0.0, 0.0)


@dataclass(frozen=True)
class SuitAlarm(EvaEvent):
    level: str = "low"  # "low" | "critical"
    what: str = "oxygen"


@dataclass(frozen=True)
class Recalled(EvaEvent):
    pass


@dataclass
class EvaControls:
    forward: float = 0.0  # -1..1
    strafe: float = 0.0  # + left
    turn: float = 0.0  # + left (counter-clockwise seen from above)
    lope: bool = False
    jump: bool = False


@dataclass(frozen=True)
class Footprint:
    body: str
    pos: Vec3  # body-fixed, on the ground
    heading: Vec3  # body-fixed unit tangent
    side: int  # -1 left, 1 right

    def to_list(self) -> list:
        return [self.body, *self.pos, *self.heading, self.side]

    @staticmethod
    def from_list(v: list) -> "Footprint":
        body = str(v[0])
        if body not in BY_ID:
            raise ValueError(f"footprint on an unknown body {body!r}")
        nums = [float(x) for x in v[1:7]]
        if not all(math.isfinite(x) for x in nums):
            raise ValueError("non-finite footprint")
        return Footprint(body, (nums[0], nums[1], nums[2]), (nums[3], nums[4], nums[5]), 1 if float(v[7]) > 0 else -1)


@dataclass
class SampleRecord:
    geology: str
    resource: str
    lat: float
    lon: float


@dataclass
class Rover:
    """The rover outside: where it stands (body-fixed, on the ground) and which way it faces."""

    pos: Vec3
    heading: Vec3
    top: float = ROVER_SPEED


def _add(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _scale(a: Vec3, k: float) -> Vec3:
    return (a[0] * k, a[1] * k, a[2] * k)


def _dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a: Vec3, b: Vec3) -> Vec3:
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _len(a: Vec3) -> float:
    return math.sqrt(_dot(a, a))


def _unit(a: Vec3) -> Vec3:
    n = _len(a)
    return (1.0, 0.0, 0.0) if n == 0 else (a[0] / n, a[1] / n, a[2] / n)


def _tangent(v: Vec3, up: Vec3) -> Vec3:
    return _sub(v, _scale(up, _dot(v, up)))


def lat_lon(p: Vec3) -> tuple[float, float]:
    r = _len(p)
    return math.degrees(math.asin(max(-1.0, min(1.0, p[2] / r)))), math.degrees(math.atan2(p[1], p[0]))


def place_name(body: Body, p: Vec3) -> str:
    lat, lon = lat_lon(p)
    return (f"{body.name.upper()} {abs(lat):.2f}°{'N' if lat >= 0 else 'S'} "
            f"{abs(lon):.2f}°{'E' if lon >= 0 else 'W'}")


class SurfaceGround:
    """The ground in a body's own frame for the walker: the body's terrain (the Moon, a galaxy world), or the
    ellipsoid."""

    def __init__(self, body: Body, cache: terrain.HeightCache | None = None) -> None:
        self.body = body
        self.surface = terrain.surface_for(body.id)
        self.cache = cache if cache is not None else terrain.HeightCache(size=4, surface=self.surface)
        self._rock_cache: tuple[Vec3, list[terrain.Rock]] | None = None

    @property
    def finest(self) -> float:
        return terrain.FINEST if self.surface is None else self.surface.finest

    def radius(self, d: Vec3, user: str = "eva") -> float:
        """The ground's distance from the centre along ``d``. ``user`` names the patch (``HeightCache``): one
        caller querying metres away from another (the third-person camera) keeps its own, or the two would
        rebuild the one between them every frame."""
        b = self.body
        if self.surface is not None:
            return self.surface.radius + self.cache.height(d, self.finest, user)
        n = _unit(d)
        if b.polar_radius == b.radius:
            return b.radius
        a, c = b.radius, b.polar_radius
        s2 = n[2] * n[2]
        return a * c / math.sqrt(c * c * (1.0 - s2) + a * a * s2)

    def normal(self, d: Vec3, user: str = "eva") -> Vec3:
        if self.surface is not None:
            n = self.cache.normal(d, self.finest, user)
            return (float(n[0]), float(n[1]), float(n[2]))
        return _unit(d)

    def water(self, d: Vec3) -> float:
        """Metres of water over the ground here (0 on land, or on a world without seas)."""
        if self.surface is None or not getattr(self.surface, "has_sea", False):
            return 0.0
        return max(0.0, -self.cache.height(d, self.finest, "eva"))

    def rocks(self, p: Vec3) -> list[terrain.Rock]:
        """Rocks big enough to block within a few metres (cached while the walker stays near)."""
        if self.surface is None:
            return []
        if self._rock_cache is None or _len(_sub(self._rock_cache[0], p)) > 4.0:
            self._rock_cache = (p, self.surface.rocks_near(p, 10.0, ROCK_BLOCK))
        return self._rock_cache[1]


# The astronaut -------------------------------------------------------------------------------------------
@dataclass
class Eva:
    body: str
    pos: Vec3  # body-fixed, the soles (m from the centre)
    heading: Vec3  # body-fixed unit tangent the astronaut faces
    vel: Vec3 = (0.0, 0.0, 0.0)
    grounded: bool = True
    o2: float = SUIT_O2
    power: float = SUIT_POWER
    lamp: bool = False
    samples: list[SampleRecord] = field(default_factory=list)
    #: Where the prints go: the session's list, so they outlast the walk (``SolSession.footprints``).
    footprints: list[Footprint] = field(default_factory=list)
    elapsed: float = 0.0
    # Not saved:
    prev_pos: Vec3 = (0.0, 0.0, 0.0)
    prev_heading: Vec3 = (1.0, 0.0, 0.0)
    air_time: float = 0.0
    stride: float = 0.0  # distance into the current stride (m)
    next_side: int = -1
    alarms: set = field(default_factory=set)
    sites: list[Vec3] = field(default_factory=list)  # where samples were taken (spacing)
    ground: SurfaceGround | None = field(default=None, repr=False)
    #: On a galaxy world: the suit's integrity, its hazards and finds (``sim.planet.expedition``; saved).
    expedition: Any = field(default=None, repr=False)
    near_ship: bool = False
    #: The suit's tanks (better suits hold more: ``content.frontier.SUITS``).
    o2_max: float = SUIT_O2
    power_max: float = SUIT_POWER
    rover: Rover | None = None  # out here with the walker; under them while ``driving``
    driving: bool = False
    hop: float = 0.0  # m/s upwards: the rover over a bump
    blocks: Any = field(default=(), repr=False)  # (point, radius) of what stands near (set by the session)
    saved_expedition: Any = field(default=None, repr=False)  # from a save, until the session rebuilds it
    _glow: tuple = field(default=((0.0, 0.0, 0.0), 0.0), repr=False)  # (where, the ground's glow there)

    def __post_init__(self) -> None:
        self.prev_pos = self.pos
        self.prev_heading = self.heading

    # Construction -------------------------------------------------------------------------------------
    @staticmethod
    def leaving(body_id: str, ship_rel_body: Vec3, ship_axes_body: tuple[Vec3, Vec3, Vec3]) -> "Eva":
        """The astronaut at the foot of the ladder beside a landed ship: ``ship_rel_body`` is the ship's
        centre (body-fixed), ``ship_axes_body`` its forward, left and up axes (body-fixed)."""
        f, left, up = ship_axes_body
        p = _add(ship_rel_body, _add(_scale(f, HATCH[0]), _scale(left, HATCH[1])))
        g = SurfaceGround(BY_ID[body_id])
        r = g.radius(p)
        p = _scale(_unit(p), r)
        local_up = _unit(p)
        heading = _unit(_tangent(left, local_up))  # facing away from the ship
        eva = Eva(body_id, p, heading)
        eva.ground = g
        return eva

    @property
    def body_def(self) -> Body:
        return BY_ID[self.body]

    def surface(self) -> SurfaceGround:
        if self.ground is None:
            self.ground = SurfaceGround(self.body_def)
        return self.ground

    @property
    def up(self) -> Vec3:
        return _unit(self.pos)

    @property
    def gravity(self) -> float:
        return self.body_def.gm / _dot(self.pos, self.pos)

    @property
    def speed(self) -> float:
        return _len(_tangent(self.vel, self.up))

    # Stepping ------------------------------------------------------------------------------------------
    def step(self, controls: EvaControls, dt: float, ship_pos: Vec3 | None = None,
             ship_axes: tuple[Vec3, Vec3, Vec3] | None = None) -> list[EvaEvent]:
        """Advance ``dt`` seconds. ``ship_pos``/``ship_axes`` (body-fixed) keep the walker out of the hull."""
        events: list[EvaEvent] = []
        self.prev_pos, self.prev_heading = self.pos, self.heading
        self.elapsed += dt
        ground = self.surface()
        up = self.up
        g = self.gravity
        # Turning.
        rate = TURN_RATE
        if self.driving:  # wheels turn the rover only while they roll
            along = _dot(self.vel, self.heading)
            rate = ROVER_TURN * max(-1.0, min(1.0, along / 2.0))
        if controls.turn:
            a = controls.turn * rate * dt
            h = self.heading
            side = _cross(up, h)  # left of the heading
            self.heading = _unit(_add(_scale(h, math.cos(a)), _scale(side, math.sin(a))))
        self.heading = _unit(_tangent(self.heading, up))
        left = _cross(up, self.heading)
        if self.driving:
            events += self._drive_step(controls, dt, up, g, ground)
        elif self.grounded:
            events += self._ground_step(controls, dt, up, left, g, ground)
        else:
            events += self._air_step(controls, dt, up, left, g, ground)
        self._obstacles(ground, ship_pos, ship_axes)
        events += self._suit(dt)
        self.near_ship = ship_pos is not None and _len(_sub(self.pos, ship_pos)) < _ship_recharge()
        if self.expedition is not None:
            events += self._expedition(dt)
        return events

    def _expedition(self, dt: float) -> list[EvaEvent]:
        from starbound_remastered.sim.planet import expedition as X

        where, glow = self._glow
        if _len(_sub(where, self.pos)) > 1.0:
            surf = self.surface().surface
            glow = float(surf.sample(np.array([_unit(self.pos)]), 2.0).glow[0]) if surf is not None else 0.0
            self._glow = (self.pos, glow)
        out: list[EvaEvent] = []
        for e in self.expedition.step(self.pos, self.grounded, self.near_ship, dt, glow):
            if isinstance(e, X.SuitBreach):
                lost = len(self.samples)
                self.samples = []
                text = e.text if not lost else e.text.replace("SHIP", f"SHIP ({lost} SAMPLE{'S' if lost != 1 else ''} LOST)", 1)
                out.append(Recalled(text, "danger"))
            else:
                out.append(EvaEvent(e.text, e.kind))
        return out

    def _ground_step(self, c: EvaControls, dt: float, up: Vec3, left: Vec3, g: float,
                     ground: SurfaceGround) -> list[EvaEvent]:
        events: list[EvaEvent] = []
        n = ground.normal(self.pos)
        slope = math.degrees(math.acos(max(-1.0, min(1.0, _dot(n, up)))))
        top = LOPE_SPEED if c.lope else WALK_SPEED
        fwd = c.forward * (top if c.forward > 0 else BACK_SPEED)
        want = _add(_scale(self.heading, fwd), _scale(left, c.strafe * WALK_SPEED * 0.7))
        speed_cap = top if c.forward >= 0 else BACK_SPEED
        if _len(want) > speed_cap:
            want = _scale(_unit(want), speed_cap)
        v = _tangent(self.vel, up)
        downhill = _unit(_tangent(_scale(n, -1.0), up)) if slope > 0.5 else (0.0, 0.0, 0.0)
        if slope > MAX_SLOPE:
            # Too steep to hold: slide, the boots braking what they can.
            a_slide = g * (math.sin(math.radians(slope)) - 0.4 * math.cos(math.radians(slope)))
            v = _add(v, _scale(_scale(downhill, -1.0), -max(0.0, a_slide) * dt))
        else:
            # Uphill costs speed (the legs lift the body), downhill a little less so.
            grade = -_dot(_unit(want) if _len(want) > 0 else (0.0, 0.0, 0.0), downhill) * math.tan(math.radians(slope))
            want = _scale(want, max(0.25, 1.0 - 0.9 * max(0.0, grade)))
            a_max = BOOT_GRIP * g
            dv = _sub(want, v)
            k = _len(dv)
            if k > a_max * dt:
                dv = _scale(dv, a_max * dt / k)
            v = _add(v, dv)
        new = _add(self.pos, _scale(v, dt))
        depth = ground.water(new)
        if depth > WADE_DEPTH:
            # Too deep to wade: the walker stops at the water's edge (swimming in a suit is not survivable).
            v = _scale(_tangent(v, up), 0.0)
            new = self.pos
            if self.expedition is not None and ("water", "low") not in self.alarms:
                self.alarms.add(("water", "low"))
                events.append(EvaEvent("TOO DEEP TO WADE", "warning"))
        elif depth > 0.0:
            slow = 1.0 - (1.0 - WADE_SLOW) * depth / WADE_DEPTH
            new = _add(self.pos, _scale(v, dt * slow))
        elif ("water", "low") in self.alarms:
            self.alarms.discard(("water", "low"))
        target = ground.radius(new)
        r = _len(new)
        nu = _unit(new)
        moved = _len(_sub(new, self.pos))
        if r - target > STEP_UP + moved * 0.6:
            # The ground fell away (a ledge, a crater's rim): off the edge.
            self.pos = new
            self.vel = v
            self.grounded = False
            self.air_time = 0.0
            return events
        self.pos = _scale(nu, target)
        self.vel = v
        steps = self._strides(moved, c.lope)
        events += steps
        # The lope: every stride pushes off into a low hop (a jump on request).
        if c.jump or (c.lope and _len(v) > WALK_SPEED * 1.2 and steps):
            hop = JUMP_SPEED if c.jump else LOPE_HOP
            self.vel = _add(v, _scale(_unit(self.pos), hop))
            self.grounded = False
            self.air_time = 0.0
        return events

    def _drive_step(self, c: EvaControls, dt: float, up: Vec3, g: float, ground: SurfaceGround) -> list[EvaEvent]:
        """The rover under the pilot: throttle, brakes, slopes and bumps. The driver's place is the rover's."""
        rover = self.rover
        if rover is None:
            self.driving = False
            return []
        v = _dot(self.vel, self.heading)
        top = rover.top * (1.0 if c.lope else 0.65)
        want = c.forward * (top if c.forward > 0 else ROVER_REVERSE)
        n = ground.normal(self.pos)
        climb = math.degrees(math.asin(max(-1.0, min(1.0, -_dot(n, self.heading))))) * (1.0 if want >= 0 else -1.0)
        want *= max(0.0, min(1.0, (ROVER_SLOPE - climb) / 12.0))
        limit = (ROVER_BRAKE if abs(want) < abs(v) or want * v < 0 else ROVER_ACCEL) * dt
        v += max(-limit, min(limit, want - v))
        old = _len(self.pos)
        new = _add(self.pos, _scale(self.heading, v * dt))
        target = ground.radius(new)
        flying = old + self.hop * dt - 0.5 * g * dt * dt
        if flying > target + 0.015 and abs(v) > 2.0:
            r = flying
            self.hop -= g * dt
        else:
            r = target
            self.hop = max(-ROVER_BOUNCE, min(ROVER_BOUNCE, (target - old) / dt)) if dt > 0 else 0.0
        self.pos = _scale(_unit(new), r)
        self.heading = _unit(_tangent(self.heading, _unit(new)))
        self.vel = _scale(self.heading, v)
        self.grounded = True
        rover.pos, rover.heading = self.pos, self.heading
        self.stride += abs(v) * dt
        if self.stride < 0.7:
            return []
        self.stride = 0.0
        left = _cross(up, self.heading)
        side = self.next_side = -self.next_side
        wheel = _add(self.pos, _add(_scale(self.heading, -1.1), _scale(left, -side * 0.9)))
        return [Footstep(side=side, pos=wheel, speed=abs(v))]

    def park_rover(self, ship_pos: Vec3, ship_axes: tuple[Vec3, Vec3, Vec3], top: float = ROVER_SPEED) -> None:
        """Stand the rover beside the ship."""
        f, left, _ = ship_axes
        p = _add(ship_pos, _add(_scale(f, ROVER_PARK[0]), _scale(left, ROVER_PARK[1])))
        p = _scale(_unit(p), self.surface().radius(p, "rover"))
        self.rover = Rover(p, _unit(_tangent(f, _unit(p))), top)

    @property
    def near_rover(self) -> bool:
        return self.rover is not None and not self.driving and self.grounded and \
            _len(_sub(self.rover.pos, self.pos)) < ROVER_REACH

    def leave_rover(self) -> None:
        """Step off to the rover's left."""
        if not self.driving or self.rover is None:
            return
        self.driving = False
        self.vel, self.hop, self.stride = (0.0, 0.0, 0.0), 0.0, 0.0
        left = _cross(self.up, self.heading)
        p = _add(self.pos, _scale(left, 2.2))
        self.pos = _scale(_unit(p), self.surface().radius(p))
        self.prev_pos = self.pos
        rover = self.rover
        rover.pos = _scale(_unit(rover.pos), self.surface().radius(rover.pos))

    def _air_step(self, c: EvaControls, dt: float, up: Vec3, left: Vec3, g: float,
                  ground: SurfaceGround) -> list[EvaEvent]:
        events: list[EvaEvent] = []
        self.air_time += dt
        steer = _add(_scale(self.heading, c.forward), _scale(left, c.strafe))
        v = _add(self.vel, _scale(up, -g * dt))
        if _len(steer) > 0:
            v = _add(v, _scale(_unit(steer), AIR_CONTROL * dt))
        new = _add(self.pos, _scale(v, dt))
        target = ground.radius(new)
        if _len(new) <= target:
            nu = _unit(new)
            vn = _dot(v, nu)
            self.pos = _scale(nu, target)
            self.vel = _tangent(v, nu)
            self.grounded = True
            if self.air_time > 0.15:
                events.append(EvaLanded(impact=max(0.0, -vn), pos=self.pos))
                # Both boots come down: a pair of prints.
                events += self._print(-1)
                events += self._print(1)
            self.air_time = 0.0
        else:
            self.pos = new
            self.vel = v
        return events

    def _strides(self, moved: float, lope: bool) -> list[EvaEvent]:
        """A footprint every half stride (a hop's landing makes its own)."""
        if moved <= 0.0:
            return []
        stride = (STRIDE_LOPE if lope and self.speed > WALK_SPEED * 1.2 else STRIDE_WALK) * 0.5
        self.stride += moved
        out: list[EvaEvent] = []
        while self.stride >= stride:
            self.stride -= stride
            out += self._print(self.next_side)
            self.next_side = -self.next_side
        return out

    def _print(self, side: int) -> list[EvaEvent]:
        up = self.up
        left = _cross(up, self.heading)
        p = _add(self.pos, _scale(left, -side * FOOT_SPREAD))
        self.footprints.append(Footprint(self.body, p, self.heading, side))
        if len(self.footprints) > MAX_FOOTPRINTS:
            del self.footprints[: len(self.footprints) - MAX_FOOTPRINTS]
        return [Footstep(side=side, pos=p, speed=self.speed)]

    def _obstacles(self, ground: SurfaceGround, ship_pos: Vec3 | None, ship_axes) -> None:  # type: ignore[no-untyped-def]
        """Stay out of rocks and the ship's hull (pushed back to their edge, sliding along it)."""
        up = self.up
        body = ROVER_RADIUS if self.driving else BODY_RADIUS
        rover = self.rover
        blocks = [*self.blocks, *([(rover.pos, 1.1)] if rover is not None and not self.driving else [])]
        for at, radius in blocks:
            d = _tangent(_sub(self.pos, at), up)
            dist = _len(d)
            if dist < radius + body and _len(_sub(self.pos, at)) < radius + body + 8.0:
                push = _unit(d) if dist > 1e-6 else self.heading
                self.pos = _add(self.pos, _scale(push, radius + body - dist))
                self.vel = _sub(self.vel, _scale(push, min(0.0, _dot(self.vel, push))))
        for rock in ground.rocks(self.pos):
            if self.driving and rock.radius < ROVER_ROCK:
                continue
            c = _scale(rock.direction, _len(self.pos))
            d = _tangent(_sub(self.pos, c), up)
            dist = _len(d)
            reach = rock.radius * 0.85 + body
            if dist < reach and _len(_sub(self.pos, c)) < reach + rock.radius:
                push = _unit(d) if dist > 1e-6 else _unit(_cross(up, self.heading))
                self.pos = _add(self.pos, _scale(push, reach - dist))
                self.vel = _sub(self.vel, _scale(push, min(0.0, _dot(self.vel, push))))
        if ship_pos is not None and ship_axes is not None:
            f, left, _ = ship_axes
            d = _tangent(_sub(self.pos, ship_pos), up)
            x, y = _dot(d, f), _dot(d, left)
            a, b = HULL_HALF[0] + body, HULL_HALF[1] + body
            k = (x / a) ** 2 + (y / b) ** 2
            if k < 1.0 and k > 0:
                scale = 1.0 / math.sqrt(k)
                out = _add(_scale(f, x * scale), _scale(left, y * scale))
                self.pos = _add(_sub(self.pos, d), out)
                n = _unit(_add(_scale(f, x / (a * a)), _scale(left, y / (b * b))))
                self.vel = _sub(self.vel, _scale(n, min(0.0, _dot(self.vel, n))))

    def _suit(self, dt: float) -> list[EvaEvent]:
        events: list[EvaEvent] = []
        self.o2 = max(0.0, self.o2 - dt * (ROVER_O2 if self.driving else 1.0))
        if not self.driving:
            self.power = max(0.0, self.power - dt * (1.0 + (LAMP_DRAIN if self.lamp else 0.0)))
        if self.power <= 0.0:
            self.lamp = False
        for what, share in (("oxygen", self.o2 / self.o2_max), ("power", self.power / self.power_max)):
            for level, limit in (("critical", SUIT_CRITICAL), ("low", SUIT_LOW)):
                key = (what, level)
                if share <= limit and key not in self.alarms:
                    self.alarms.add(key)
                    if level == "critical":
                        self.alarms.add((what, "low"))
                    minutes = (self.o2 if what == "oxygen" else self.power) / 60.0
                    events.append(SuitAlarm(f"SUIT {what.upper()} {level.upper()} - {minutes:.0f} MIN LEFT",
                                            "danger" if level == "critical" else "warning", level, what))
                    break
        if self.o2 <= 0.0:
            lost = len(self.samples)
            self.samples = []
            events.append(Recalled("OXYGEN EXHAUSTED - THE SUIT'S EMERGENCY RECALL GOT YOU BACK TO THE SHIP"
                                   + (f" ({lost} SAMPLE{'S' if lost != 1 else ''} LOST)" if lost else ""), "danger"))
        return events

    # Actions -------------------------------------------------------------------------------------------
    def can_sample(self) -> str:
        if self.driving:
            return "STEP OFF THE ROVER FIRST"
        if not self.grounded:
            return "FEET ON THE GROUND FIRST"
        for site in self.sites:
            if _len(_sub(site, self.pos)) < SAMPLE_SPACING:
                return "ALREADY SAMPLED HERE - WALK ON A FEW METRES"
        return ""

    def take_sample(self) -> list[EvaEvent]:
        reason = self.can_sample()
        if reason:
            return [EvaEvent(reason, "warning")]
        surf = self.surface().surface
        if self.body == "moon":
            from starbound_remastered.sim.sol import frontier

            geology = frontier.site_geology(self.pos) or terrain.geology(self.pos)
        elif surf is not None:
            geology = surf.geology(_unit(self.pos))
        else:
            geology = "regolith"
        resource = YIELDS.get(geology, "silicates")
        if surf is not None and self.body != "moon":
            resource = galaxy_yield(surf, geology, self.pos)
        # Mature regolith holds solar-wind helium-3 (a hash of the place, so the same spot always does).
        h = int(terrain._hash(np.array([int(self.pos[0] // 3)]), np.array([int(self.pos[1] // 3)]),
                              np.array([int(self.pos[2] // 3)]), terrain.SEED + 77)[0] & np.uint64(0xFFFF))
        if self.body == "moon" and geology not in ("impact breccia", "icy regolith") and h / 65536.0 < HELIUM3_CHANCE:
            resource = "helium3"
        lat, lon = lat_lon(self.pos)
        self.samples.append(SampleRecord(geology, resource, lat, lon))
        self.sites.append(self.pos)
        return [SampleTaken(f"SAMPLE: {geology.upper()}", "good", geology, resource, self.pos)]

    def toggle_lamp(self) -> str:
        if not self.lamp and self.power <= 0.0:
            return "SUIT BATTERY FLAT"
        self.lamp = not self.lamp
        return ""

    def near_hatch(self, ship_pos: Vec3, ship_axes: tuple[Vec3, Vec3, Vec3]) -> bool:
        f, left, _ = ship_axes
        hatch = _add(ship_pos, _add(_scale(f, HATCH[0]), _scale(left, HATCH[1])))
        return _len(_tangent(_sub(self.pos, hatch), self.up)) < BOARD_RANGE and self.grounded

    def distance_to(self, p: Vec3) -> float:
        return _len(_sub(p, self.pos))

    def interpolated(self, alpha: float) -> tuple[Vec3, Vec3]:
        a = max(0.0, min(1.0, alpha))
        p = tuple(self.prev_pos[i] + (self.pos[i] - self.prev_pos[i]) * a for i in range(3))
        h = _unit(tuple(self.prev_heading[i] + (self.heading[i] - self.prev_heading[i]) * a for i in range(3)))  # type: ignore[arg-type]
        return p, h  # type: ignore[return-value]

    # Saving --------------------------------------------------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "body": self.body, "pos": list(self.pos), "heading": list(self.heading), "vel": list(self.vel),
            "grounded": self.grounded, "o2": self.o2, "power": self.power, "lamp": self.lamp,
            "elapsed": self.elapsed,
            "samples": [[s.geology, s.resource, s.lat, s.lon] for s in self.samples],
            "sites": [list(p) for p in self.sites],
            "stride": self.stride, "next_side": self.next_side,
            "expedition": None if self.expedition is None else self.expedition.to_dict(),
            "tanks": [self.o2_max, self.power_max],
            "rover": None if self.rover is None else [list(self.rover.pos), list(self.rover.heading), self.rover.top],
            "driving": self.driving,
            "alarms": sorted([what, level] for what, level in self.alarms),
        }

    @staticmethod
    def from_dict(data: dict) -> "Eva":
        def vec(v) -> Vec3:  # type: ignore[no-untyped-def]
            out = (float(v[0]), float(v[1]), float(v[2]))
            if not all(math.isfinite(x) for x in out):
                raise ValueError("non-finite vector")
            return out

        body = str(data["body"])
        if body not in BY_ID:
            raise ValueError(f"EVA on an unknown body {body!r}")
        tanks = [max(full, min(4.0 * full, float(v))) for v, full in
                 zip(data.get("tanks", (SUIT_O2, SUIT_POWER)), (SUIT_O2, SUIT_POWER), strict=True)]
        eva = Eva(body, vec(data["pos"]), _unit(vec(data["heading"])), vel=vec(data.get("vel", (0, 0, 0))),
                  grounded=bool(data.get("grounded", True)), o2=max(0.0, min(tanks[0], float(data.get("o2", SUIT_O2)))),
                  power=max(0.0, min(tanks[1], float(data.get("power", SUIT_POWER)))),
                  o2_max=tanks[0], power_max=tanks[1],
                  lamp=bool(data.get("lamp", False)), elapsed=float(data.get("elapsed", 0.0)))
        for s in data.get("samples", []):
            eva.samples.append(SampleRecord(str(s[0]), str(s[1]), float(s[2]), float(s[3])))
        eva.sites = [vec(p) for p in data.get("sites", [])]
        eva.stride = max(0.0, float(data.get("stride", 0.0)))
        eva.next_side = -1 if int(data.get("next_side", -1)) < 0 else 1
        # The suit's warnings already given are not repeated after a load.
        eva.alarms = {(str(a[0]), str(a[1])) for a in data.get("alarms", [])
                      if str(a[0]) in ("oxygen", "power") and str(a[1]) in ("low", "critical")}
        eva.saved_expedition = data.get("expedition") if isinstance(data.get("expedition"), dict) else None
        # A save is never made mid-air: put the walker back on the ground.
        eva.grounded = True
        eva.vel = (0.0, 0.0, 0.0)
        eva.pos = _scale(_unit(eva.pos), eva.surface().radius(eva.pos))
        eva.prev_pos, eva.prev_heading = eva.pos, eva.heading
        rover = data.get("rover")
        if rover:
            at = vec(rover[0])
            eva.rover = Rover(_scale(_unit(at), eva.surface().radius(at, "rover")), _unit(vec(rover[1])),
                              max(ROVER_SPEED, min(2.0 * ROVER_SPEED, float(rover[2]))))
            eva.driving = bool(data.get("driving", False))
            if eva.driving:
                eva.rover.pos, eva.rover.heading = eva.pos, eva.heading
        return eva


def galaxy_yield(surf, geology: str, pos: Vec3) -> str:  # type: ignore[no-untyped-def]
    """What a geology sample of a galaxy world gives: one of the world's deposits, most often its most abundant,
    by a hash of the spot (the same spot always gives the same), else silicates; ice gives water ice."""
    if geology == "ice":
        return "water_ice"
    deps = list(getattr(surf, "deposits", ()))
    if not deps:
        return "silicates"
    h = int(terrain._hash(np.array([int(pos[0] // 3)]), np.array([int(pos[1] // 3)]),
                          np.array([int(pos[2] // 3)]), (getattr(surf, "seed", 0) + 91) & 0xFFFFFFFF)[0]
            & np.uint64(0xFFFF)) / 65536.0
    weights = [0.2 + a for _, a in deps]
    total = sum(weights) + 0.6  # the rest: plain rock
    acc = 0.0
    for (res, _), w in zip(deps, weights):
        acc += w / total
        if h < acc:
            return str(res)
    return "silicates"


def _ship_recharge() -> float:
    from starbound_remastered.sim.planet.expedition import SHIP_RECHARGE

    return SHIP_RECHARGE


def can_walk_on(b: Body) -> str:
    """Why the suit can't go outside on a body, or ``""``."""
    if not b.solid:
        return "NO SURFACE"
    if b.id.startswith("gx:"):
        # The home galaxy's worlds: the expedition suit (``sim.planet.expedition``) takes any of them, its
        # hazards draining its integrity outside.
        return ""
    air = b.atmosphere
    if air is not None and air.surface_bar > 5.0:
        return f"OUTSIDE: {air.surface_bar:.0f} BAR - THE SUIT WOULD BE CRUSHED"
    if b.temperature > 420.0:
        return f"OUTSIDE: {b.temperature - 273.15:.0f} °C - BEYOND THE SUIT'S RATING"
    return ""
