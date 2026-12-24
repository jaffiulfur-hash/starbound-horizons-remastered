"""The landing cutscene's timeline: touchdown, the canopy, the explorer climbing out and jumping down,
and (on a world nobody has landed on before) a moment of wonder. Pure timing and motion, no drawing:
:class:`~starbound_remastered.scenes.surface.SurfaceScene` poses the ship, the canopy, the explorer and
the camera from it.

Beats (first landing / revisit):

========================  =============  ===========
touchdown (ship settles)  0 - 2.2 s      0 - 1.5 s
engines spool down        + 0.9 s        + 0.5 s
canopy opens (+0.55 s)    0.9 s          0.6 s
explorer stands, steps    0.75 s         0.6 s
crouch, jump, land        0.3 s + arc    0.2 s + arc
look around               1.4 s          -
step forward              0.7 s          -
shade the eyes, take in   1.8 s          -
========================  =============  ===========

The jump is a real ballistic arc under the planet's gravity, from the hull down to the ground: long and
floaty on a low-gravity moon, a short heavy drop on a massive world. Its take-off speed is lowered on
light worlds so the fall never takes longer than :data:`MAX_AIRTIME`. All told a first landing runs about
9-10 s and a revisit 4-5 s.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from starbound_remastered.sim.surface.body import G_UNITS, JUMP_SPEED, MIN_GRAVITY

MAX_AIRTIME = 1.6
LAND_SETTLE = 0.45  # seconds standing after the landing before the next beat
STEP_LEN = 0.7  # the steps forward after looking around


def smooth(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3 - 2 * t)


def airtime(drop: float, vh0: float, g: float) -> float:
    """Seconds to fall ``drop`` units after leaving at vertical speed ``vh0`` under gravity ``g``."""
    return (vh0 + math.sqrt(vh0 * vh0 + 2.0 * g * max(0.0, drop))) / g


def jump_speed(drop: float, g: float) -> float:
    """The take-off speed for the jump down: a lively hop, reduced on light worlds to cap the airtime."""
    vh0 = 0.55 * JUMP_SPEED
    while vh0 > 0.0 and airtime(drop, vh0, g) > MAX_AIRTIME:
        vh0 -= 0.5
    return max(0.0, vh0)


@dataclass
class Timeline:
    first: bool
    gravity_g: float
    drop: float  # height from the hull step down to the ground, world units
    touch: float = 0.0
    spool: float = 0.0
    canopy_at: float = 0.0
    canopy_len: float = 0.0
    climb_at: float = 0.0
    climb_len: float = 0.0
    crouch_len: float = 0.0
    jump_at: float = 0.0
    air: float = 0.0
    vh0: float = 0.0
    land_at: float = 0.0
    look_at: float = 0.0
    step_at: float = 0.0
    shade_at: float = 0.0
    end: float = 0.0
    start_height: float = 0.0
    beats: list[tuple[float, str]] = field(default_factory=list)

    def __post_init__(self) -> None:
        first = self.first
        self.touch = 2.2 if first else 1.5
        self.start_height = 58.0 if first else 26.0
        self.spool = 0.9 if first else 0.5
        self.canopy_at = self.touch + (0.55 if first else 0.3)
        self.canopy_len = 0.9 if first else 0.6
        self.climb_at = self.canopy_at + self.canopy_len * 0.55
        self.climb_len = 0.75 if first else 0.6
        self.crouch_len = 0.3 if first else 0.2
        self.jump_at = self.climb_at + self.climb_len + self.crouch_len
        self.vh0 = jump_speed(self.drop, self.gravity)
        self.air = airtime(self.drop, self.vh0, self.gravity)
        self.land_at = self.jump_at + self.air
        if first:
            self.look_at = self.land_at + LAND_SETTLE
            # On the lightest worlds even stepping off the hull falls for longer than MAX_AIRTIME; the
            # wonder afterwards gives back some of that time so the whole stays near ten seconds.
            over = max(0.0, self.air - MAX_AIRTIME)
            self.step_at = self.look_at + 1.4 - min(0.45, over)
            self.shade_at = self.step_at + STEP_LEN
            self.end = self.shade_at + 1.8 - min(0.35, max(0.0, over - 0.45))
        else:
            self.look_at = self.step_at = self.shade_at = self.end = self.land_at + LAND_SETTLE
        self.beats = sorted([(self.touch, "touchdown"), (self.canopy_at, "canopy"), (self.climb_at, "climb"),
                             (self.jump_at - self.crouch_len, "crouch"), (self.jump_at, "jump"),
                             (self.land_at, "land"), (self.end, "end")]
                            + ([(self.look_at, "look"), (self.step_at, "step"), (self.shade_at, "card")] if first else []))

    @property
    def gravity(self) -> float:
        return max(MIN_GRAVITY, self.gravity_g) * G_UNITS

    def crossed(self, before: float, now: float) -> list[str]:
        """The beats reached in ``(before, now]``."""
        return [name for t, name in self.beats if before < t <= now]

    # The ship --------------------------------------------------------------------------------------------
    def ship_lift(self, t: float) -> float:
        """Height of the ship above its resting place: a decelerating descent, then a settle on the legs."""
        if t < self.touch:
            u = t / self.touch
            return self.start_height * (1.0 - u) ** 2.4
        k = t - self.touch
        return -0.4 * math.exp(-5.5 * k) * math.sin(13.0 * k)

    def jets(self, t: float) -> float:
        """Landing burn 0..1: full on the way down, spooling down after touchdown."""
        if t < self.touch:
            return 0.75 + 0.25 * smooth(t / self.touch)
        return max(0.0, 1.0 - (t - self.touch) / self.spool) ** 1.5

    def canopy(self, t: float) -> float:
        """0 closed .. 1 open."""
        return smooth((t - self.canopy_at) / self.canopy_len)

    # The explorer ------------------------------------------------------------------------------------------
    def explorer_shown(self, t: float) -> bool:
        return t >= self.climb_at - 0.05

    def climb(self, t: float) -> tuple[float, float]:
        """Through the climb: (rise 0..1 out of the cockpit, step 0..1 onto the hull)."""
        u = (t - self.climb_at) / self.climb_len
        return smooth(u / 0.6), smooth((u - 0.55) / 0.45)

    def in_air(self, t: float) -> bool:
        return self.jump_at <= t < self.land_at

    def jump(self, t: float) -> tuple[float, float, float]:
        """Through the jump: (share of the way across 0..1, height above the hull step, vertical speed)."""
        k = max(0.0, min(self.air, t - self.jump_at))
        return k / self.air, self.vh0 * k - 0.5 * self.gravity * k * k, self.vh0 - self.gravity * k

    @property
    def impact(self) -> float:
        """Downward speed on landing."""
        return -(self.vh0 - self.gravity * self.air)

    def landing_severity(self) -> float:
        return max(0.0, min(1.0, (self.impact / JUMP_SPEED) * 0.55 * math.sqrt(max(MIN_GRAVITY, self.gravity_g))))

    def look(self, t: float) -> float:
        """The gaze sweep (-1 left .. 1 right) while looking around."""
        if not self.first or not self.look_at <= t < self.step_at + 0.3:
            return 0.0
        u = (t - self.look_at) / (self.step_at - self.look_at)
        return -0.9 * math.sin(math.pi * min(1.0, u * 1.25)) if u < 0.45 else 0.85 * math.sin(math.pi * (u - 0.4) / 0.6)

    def step(self, t: float) -> float:
        """0..1 through the steps forward after looking around."""
        if not self.first:
            return 0.0
        return smooth((t - self.step_at) / STEP_LEN)

    def shade(self, t: float) -> float:
        """The hand raised to the visor, and the left arm pointing out, while taking in the view."""
        if not self.first or t < self.shade_at:
            return 0.0
        u = (t - self.shade_at) / (self.end - self.shade_at)
        return smooth(u / 0.2) * (1.0 - smooth((u - 0.78) / 0.22))

    def awe(self, t: float) -> float:
        if not self.first or t < self.look_at:
            return 0.0
        return smooth((t - self.look_at) / 0.8) * (1.0 - smooth((t - self.end + 0.5) / 0.5))

    def letterbox(self, t: float) -> float:
        """0..1: how far the cinema bars are in."""
        return smooth(t / 0.5) * (1.0 - smooth((t - self.end + 0.6) / 0.6))
