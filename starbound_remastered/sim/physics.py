"""Collision detection and response primitives (pure simulation, no rendering)."""

from __future__ import annotations

import math
from dataclasses import dataclass

from pygame.math import Vector2


@dataclass(frozen=True)
class Contact:
    normal: Vector2  # unit vector pointing from the obstacle towards the body
    depth: float  # penetration depth
    impact_speed: float  # closing speed along the normal before the response


def circle_overlap(a_pos: Vector2, a_radius: float, b_pos: Vector2, b_radius: float) -> bool:
    return a_pos.distance_squared_to(b_pos) < (a_radius + b_radius) ** 2


def circle_contact(body_pos: Vector2, body_vel: Vector2, body_radius: float,
                   obstacle_pos: Vector2, obstacle_radius: float,
                   obstacle_vel: Vector2 | None = None) -> Contact | None:
    """Return contact info if a moving circle overlaps an obstacle circle."""
    offset = body_pos - obstacle_pos
    dist_sq = offset.length_squared()
    min_dist = body_radius + obstacle_radius
    if dist_sq >= min_dist * min_dist:
        return None
    dist = math.sqrt(dist_sq)
    normal = offset / dist if dist > 1e-9 else Vector2(1, 0)
    relative = body_vel - (obstacle_vel or Vector2())
    closing = -relative.dot(normal)
    return Contact(normal=normal, depth=min_dist - dist, impact_speed=max(0.0, closing))


def resolve_against_static(body_pos: Vector2, body_vel: Vector2, contact: Contact, restitution: float,
                           friction: float = 0.1, obstacle_vel: Vector2 | None = None) -> None:
    """Push the body out of the obstacle and bounce it (obstacle treated as immovable).

    Mutates ``body_pos`` and ``body_vel`` in place.
    """
    body_pos += contact.normal * (contact.depth + 0.01)
    base = obstacle_vel or Vector2()
    relative = body_vel - base
    vn = relative.dot(contact.normal)
    if vn < 0:  # only respond if moving into the obstacle
        normal_part = contact.normal * vn
        tangent_part = relative - normal_part
        relative = tangent_part * (1.0 - friction) - normal_part * restitution
        body_vel.update(base + relative)
