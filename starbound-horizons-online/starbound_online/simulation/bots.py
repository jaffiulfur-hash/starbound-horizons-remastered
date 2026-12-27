"""Scripted pilots. They see only a world, and answer with the buttons a person could press."""

from __future__ import annotations

import math

from .blackout import GATE, GATE_RADIUS, TOW_RANGE, BlackoutWorld
from .heist import UPLINKS, HeistWorld
from .ships import (ABILITY, ACTIVE, AIM_STEPS, BRAKE, DOWN, DOWNED, FIRE, INTERACT, LEFT, RIGHT, SCAN, TAU, UP, IDLE, Input,
                    Ship)
from .world import World


def aim_at(angle: float) -> int:
    return int(angle % TAU / TAU * AIM_STEPS) % AIM_STEPS


def go(world: World, ship: Ship, x: float, y: float, slow: float = 0.0) -> int:
    """Direction keys that take a ship to a point round the rocks. ``slow``: brake inside this distance."""
    ox, oy = x - ship.x, y - ship.y
    d = math.hypot(ox, oy) or 1.0
    if slow and d < slow:
        return BRAKE
    speed = min(400.0, d * 1.1)
    wx, wy = ox / d * speed - ship.vx * 0.9, oy / d * speed - ship.vy * 0.9
    for rx, ry, rr, _, _ in world.rocks_at(world.tick):
        ax, ay = rx - ship.x, ry - ship.y
        gap = math.hypot(ax, ay)
        near = rr + ship.stats.radius + 60
        if gap < near + 130 and ax * ox + ay * oy > 0 and gap < d + rr:
            side = 1 if ax * oy - ay * ox > 0 else -1
            push = 420 * max(0.0, 1 - (gap - near) / 130) + 100
            wx += -ay / gap * push * side - ax / gap * push * 0.4
            wy += ax / gap * push * side - ay / gap * push * 0.4
    buttons, size = 0, math.hypot(wx, wy)
    if size < 25:
        return 0
    if abs(wx) > size * 0.38:
        buttons |= RIGHT if wx > 0 else LEFT
    if abs(wy) > size * 0.38:
        buttons |= DOWN if wy > 0 else UP
    return buttons


def target(world: World, ship: Ship, reach: float) -> tuple[Ship | None, int]:
    best, best_d = None, reach
    for other in world.ships.values():
        if other.team != ship.team and other.state == ACTIVE:
            d = math.hypot(other.x - ship.x, other.y - ship.y)
            if d < best_d:
                best, best_d = other, d
    if best is None:
        return None, aim_at(math.atan2(ship.vy, ship.vx)) if ship.vx or ship.vy else 0
    lead = best_d / ship.stats.shot_speed
    return best, aim_at(math.atan2(best.y + best.vy * lead - ship.y, best.x + best.vx * lead - ship.x))


def pilot(world: World, slot: int, greedy: bool = False) -> Input:
    """What this pilot would press now. ``greedy``: stay for a second wave before leaving."""
    ship = world.ships.get(slot)
    if ship is None or ship.state != ACTIVE:
        return IDLE
    foe, aim = target(world, ship, 620)
    buttons = FIRE if foe is not None and not ship.hot and ship.heat < 82 else 0
    if isinstance(world, HeistWorld):
        return buttons | heist(world, ship), aim
    assert isinstance(world, BlackoutWorld)
    return buttons | blackout(world, ship, greedy), aim


def heist(world: HeistWorld, ship: Ship) -> int:
    if world.carrier == ship.id:
        return go(world, ship, *UPLINKS[ship.team])
    if world.carrier >= 0:
        carrier = world.ships[world.carrier]
        if carrier.team == ship.team:
            return go(world, ship, carrier.x + 120, carrier.y + 90)
        return go(world, ship, carrier.x, carrier.y)
    return go(world, ship, world.core[0], world.core[1])


def blackout(world: BlackoutWorld, ship: Ship, greedy: bool) -> int:
    tap = INTERACT if world.tick % 24 < 3 else 0  # over a network it takes a moment to see that a press worked
    if ship.carry:
        return go(world, ship, *GATE)
    for mate in world.pilots():
        if mate.state == DOWNED and mate.id != ship.id:
            near = math.hypot(mate.x - ship.x, mate.y - ship.y)
            return go(world, ship, mate.x, mate.y, 80) | (INTERACT if near < 105 else 0)
    enough = world.banked and (not greedy or world.wave >= 2 and max(world.banked) >= 2)
    if enough:
        inside = math.hypot(ship.x - GATE[0], ship.y - GATE[1]) < GATE_RADIUS * 0.7
        return BRAKE | INTERACT if inside else go(world, ship, *GATE)
    heal = ABILITY if ship.hull < ship.stats.hull * 0.6 else 0
    loose = [p for p in world.pods if not p.banked and p.carrier < 0]
    if loose:
        pod = min(loose, key=lambda p: math.hypot(p.x - ship.x, p.y - ship.y))
        near = math.hypot(pod.x - ship.x, pod.y - ship.y) < TOW_RANGE * 0.85
        return go(world, ship, pod.x, pod.y, 60) | (tap if near else 0) | heal
    todo = [w for w in world.wrecks if w.scan < 1]
    if todo:
        todo.sort(key=lambda w: math.hypot(w.x - ship.x, w.y - ship.y))
        wreck = todo[ship.id % len(todo)] if world.crew > 1 else todo[0]
        return go(world, ship, wreck.x, wreck.y, 200) | SCAN | heal
    towing = [p for p in world.pods if p.carrier >= 0]
    if towing:
        return go(world, ship, towing[0].x + 150, towing[0].y + 80) | heal
    return go(world, ship, *GATE, 160) | heal
