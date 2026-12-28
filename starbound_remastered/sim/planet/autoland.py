"""The autoland: from orbit to standing on the ground under the ship, with no input.

Three phases, by the ship's speed over the ground and its height above it:

* **brake** - the main engine steers the velocity over the turning ground towards straight down at the
  speed of a stopping profile ``v(h) = V_FLOOR + sqrt(2 a (h - FLOOR_AT))`` (``a`` a share of what the
  engine gives against gravity; never less than ``TURN_SECONDS`` from the ground), with gravity cancelled: high up that kills the orbital speed, then the
  ship falls and is braked again as the ground comes up, arriving slow a few hundred metres up;
* **hover** - below ``HOVER_FROM`` and slow: level, on the hover hold's RCS controller, the descent rate
  shrinking with height to ``TOUCH_RATE``, the gear down;
* **settle** - on the pads: everything off, the session's own rest check lands the ship.

It needs the RCS to hold the ship against gravity (the hover); where it can't, it says so and the pilot
lands by hand.
"""

from __future__ import annotations

import math

from starbound_remastered.sim.sol import landing
from starbound_remastered.sim.sol.flight import Controls6, qrotate

Vec3 = tuple[float, float, float]

BRAKE_SHARE = 0.5  # of the engine's margin over gravity the profile plans on
V_FLOOR = 6.0  # m/s: the profile's speed at ``FLOOR_AT``
FLOOR_AT = 150.0  # m above the ground
GAIN = 1.0  # 1/s
GUARD_FROM = 0.6  # of the engine: the stopping guard steps in once stopping takes this much: how fast the velocity error is closed
TURN_SECONDS = 18.0  # s: the profile leaves at least this long to the ground at any height
COAST_BELOW = 0.4  # m/s²: commands under this leave the engine off
HOVER_FROM = 450.0  # m above the ground
HOVER_SPEED = 22.0  # m/s: slow enough to hand to the hover
TOUCH_RATE = 1.4  # m/s: the last metres' descent
GEAR_AT = 4_000.0  # m: the gear goes down
ALIGN = 0.985  # cos: the burn waits for the nose to be within ~10° of the burn direction
RCS_MARGIN = 0.9  # the hover needs gravity under this share of the RCS
SETTLE_SPEED = 0.5  # m/s: still enough on the pads to call it landed
SETTLE_SPIN = 0.05  # rad/s
SETTLE_TIME = 2.0  # s


def _sub(a: Vec3, b: Vec3) -> Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _scale(a: Vec3, k: float) -> Vec3:
    return (a[0] * k, a[1] * k, a[2] * k)


def _dot(a: Vec3, b: Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _len(a: Vec3) -> float:
    return math.sqrt(_dot(a, a))


def _unit(a: Vec3) -> Vec3:
    n = _len(a)
    return _scale(a, 1.0 / n) if n > 0 else (0.0, 0.0, 1.0)


#: The HUD's names for the phases.
PHASE_NAMES = {"brake": "BRAKING", "hover": "FINAL DESCENT", "settle": "SETTLING"}


def feasible(gravity: float, perf) -> str:  # type: ignore[no-untyped-def]
    """Why the autoland can't land here, or ``""``."""
    if perf.rcs < gravity / RCS_MARGIN:
        return f"AUTOLAND UNAVAILABLE: {gravity / 9.80665:.2f} G - THE RCS CAN'T HOVER HERE, LAND BY HAND"
    if perf.main < gravity * 1.3:
        return "AUTOLAND UNAVAILABLE: THE ENGINE CAN'T BRAKE AGAINST THIS GRAVITY"
    return ""


def stopping_speed(height: float, gravity: float, main: float) -> float:
    a = max(0.5, BRAKE_SHARE * (main - gravity))
    above = max(0.0, height - FLOOR_AT)
    # Low down the ship needs time to turn round for the braking burn: from a few kilometres up it dived too fast.
    return min(math.sqrt(2.0 * a * above), above / TURN_SECONDS) + V_FLOOR


def phase_for(height: float, speed: float, standing: bool) -> str:
    if standing:
        return "settle"
    if height < HOVER_FROM and speed < HOVER_SPEED:
        return "hover"
    return "brake"


def controls(q, up: Vec3, vel_rel: Vec3, height: float, gravity: float, perf, standing: bool  # type: ignore[no-untyped-def]
             ) -> tuple[str, Vec3 | None, Vec3 | None, Controls6]:
    """(phase, aim, up aim, controls) for one step: ``up`` the local vertical, ``vel_rel`` the ship's velocity
    over the ground under it, ``height`` above that ground."""
    speed = _len(vel_rel)
    phase = phase_for(height, speed, standing)
    if phase == "settle":
        return phase, None, None, Controls6()
    if phase == "hover":
        aim, up_aim = landing.level_aim(q, up)
        rate = -min(landing.HOVER_RATE * 4.0, max(TOUCH_RATE, height * 0.09))
        strafe = landing.hover_strafe(q, up, vel_rel, gravity, perf.rcs, rate / landing.HOVER_RATE, (0.0, 0.0), 0.0)
        return phase, aim, up_aim, Controls6(strafe=strafe)
    # Brake: the acceleration that closes on the profile's velocity (straight down), gravity cancelled.
    target = _scale(up, -stopping_speed(height, gravity, perf.main))
    want = _sub(target, vel_rel)
    a_cmd = (want[0] * GAIN + up[0] * gravity, want[1] * GAIN + up[1] * gravity, want[2] * GAIN + up[2] * gravity)
    # Never less upward push than stopping the fall above ``FLOOR_AT`` takes (v² / 2d, and gravity).
    falling = -_dot(vel_rel, up)
    if falling > V_FLOOR:
        stop = (falling * falling - V_FLOOR * V_FLOOR) / (2.0 * max(height - FLOOR_AT, 5.0)) + gravity
        short = stop - _dot(a_cmd, up)
        if short > 0.0 and stop > GUARD_FROM * perf.main:  # only near the limit: high up, fall freely
            a_cmd = (a_cmd[0] + up[0] * short, a_cmd[1] + up[1] * short, a_cmd[2] + up[2] * short)
    need = _len(a_cmd)
    aim = _unit(a_cmd) if need > 1e-6 else up
    # Keep the belly towards the ground through the burn: the up aim is the vertical away from the nose.
    side = _sub(up, _scale(aim, _dot(up, aim)))
    up_aim = _unit(side) if _len(side) > 1e-3 else None
    throttle = 0.0
    forward = qrotate(q, (1.0, 0.0, 0.0))
    if need > COAST_BELOW and _dot(forward, aim) > ALIGN:
        throttle = min(1.0, need / perf.main)
    return phase, aim, up_aim, Controls6(throttle=throttle)
