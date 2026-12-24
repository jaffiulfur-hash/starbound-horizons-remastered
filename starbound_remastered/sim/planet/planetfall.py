"""Planetfall: the seamless way down to a galaxy world and back (``docs/planetfall.md``).

Below ``ENTRY_ALTITUDE`` over a world with a surface, the world's star system becomes a six-axis system
(``sim.planet.system``) and the flight carries on in it (``SpaceWorld.sol`` holds the session, as in Sol):
the ship where the galaxy had it, at the speed it had, its nose the same way. The planar world waits (its
clock runs with the session's). Above ``EXIT_ALTITUDE`` the ship climbs back out into the galaxy's plane at
the same distance from the world, at the same speed, on the side it was over.

While down, the world's rules for a landed visit apply: the first touchdown notifies the story and side
quests and goes in the journal; on boarding the samples and finds go into the hold and count for science
missions; structures surveyed are discoveries; deposits taken and structures surveyed are remembered.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from pygame.math import Vector2

ENTRY_ALTITUDE = 300_000.0  # m: below the stations (400-2,000 km up), above any air
EXIT_ALTITUDE = 360_000.0  # m: the climb out (a margin so the two don't flicker)
MAX_PRINTS = 1_600  # footprints kept across the galaxy's worlds
FIRST_LANDING_VALUE = 900  # credits the journal's first-landing entry is worth


@dataclass
class Planetfall:
    world_id: str  # the galaxy world (planet, moon or rogue planet)
    world_name: str
    world_kind: str  # planet, moon, rogue planet
    system_id: str  # the six-axis system's id
    host_id: str  # the galaxy star system's id, or the rogue planet's
    entered_at: float
    touchdowns: list = field(default_factory=list)  # bodies touched down on this time (story notified)
    seconds_down: float = 0.0  # time spent landed (the reactor, the air: ``World.surface_visit``)

    def to_dict(self) -> dict:
        return {"world": self.world_id, "name": self.world_name, "kind": self.world_kind, "system": self.system_id,
                "host": self.host_id, "entered": self.entered_at, "touchdowns": list(self.touchdowns),
                "down": self.seconds_down}

    @staticmethod
    def from_dict(data: dict) -> "Planetfall":
        entered = float(data.get("entered", 0.0))
        down = float(data.get("down", 0.0))
        return Planetfall(str(data["world"]), str(data.get("name", "")), str(data.get("kind", "planet")),
                          str(data["system"]), str(data["host"]), entered if math.isfinite(entered) else 0.0,
                          [str(b) for b in data.get("touchdowns", [])], down if math.isfinite(down) and down > 0 else 0.0)


# Where the world is ------------------------------------------------------------------------------------------
def find_host(world, world_id: str):  # type: ignore[no-untyped-def]
    """(galaxy star system, its contents) holding ``world_id``, or (rogue planet POI, None), or None."""
    from starbound_remastered.sim.universe.starsystem import contents_of

    for system in world.nearby_systems():
        contents = contents_of(system)
        for planet in contents.planets:
            if planet.id == world_id or any(m.id == world_id for m in planet.moons):
                return system, contents
    for poi in world.nearby_pois():
        if poi.id == world_id:
            return poi, None
    return None


def register(world, world_id: str) -> tuple[str, str, Vector2] | None:  # type: ignore[no-untyped-def]
    """Register the six-axis system around ``world_id``: (system id, host id, the frame's planar origin)."""
    from starbound_remastered.sim.planet import system as S
    from starbound_remastered.sim.universe.planets import rogue_planet_profile

    host = find_host(world, world_id)
    if host is None:
        return None
    obj, contents = host
    if contents is not None:
        return S.register_system(obj, contents), obj.id, Vector2(obj.pos)
    return S.register_rogue(obj, rogue_planet_profile(obj.seed, obj.radius)), obj.id, Vector2(obj.pos)


def candidate(world):  # type: ignore[no-untyped-def]
    """The world the ship is low enough over to begin planetfall, or ``None``."""
    if world.sol is not None or world.warp.active or world.cruise.active or world.jump_charge is not None:
        return None
    reading = world.nearest_world(ENTRY_ALTITUDE)
    if reading is None or reading.profile is None or not reading.profile.landable:
        return None
    if reading.distance > ENTRY_ALTITUDE:
        return None
    return reading


# Galaxy -> six axes --------------------------------------------------------------------------------------------
def enter(world, reading) -> bool:  # type: ignore[no-untyped-def]
    """Begin planetfall over ``reading``'s world. Returns whether it began."""
    from starbound_remastered.sim.planet import system as S
    from starbound_remastered.sim.sol.eva import Footprint
    from starbound_remastered.sim.sol.flight import from_axes
    from starbound_remastered.sim.sol.session import SolSession

    reg = register(world, reading.id)
    if reg is None:
        return False
    sid, host_id, origin = reg
    ship = world.ship
    pos = S.to_ecliptic(ship.pos - origin)
    vel = S.to_ecliptic(ship.vel)
    forward = S.to_ecliptic(Vector2(math.cos(ship.angle), math.sin(ship.angle)))
    q = from_axes(forward, (0.0, 0.0, 1.0))
    # The planar spin (+ clockwise on the screen) is a yaw about the plane's normal: down on the ecliptic.
    omega = (0.0, 0.0, -ship.spin)
    target = S.gx(reading.id)
    session = SolSession.planetfall(world.elapsed, sid, pos, vel, q, target=target, assist=ship.assist)
    session.ship.omega = _to_body_rate(session.ship.q, omega)
    session.footprints = [Footprint.from_list(f) for f in world.planet_prints[-MAX_PRINTS:]
                          if isinstance(f, list) and len(f) >= 3]
    session.landings = [b for b in world.planet_landings]
    world.combat.clear()
    world.bolts.clear()
    world.mining_target = None
    world.jump_charge, world.jump_leg = None, None
    session.region = world.changes_for(f"{reading.id}:planet")
    world.sol = session
    world.planetfall = Planetfall(reading.id, reading.name, reading.kind, sid, host_id, world.elapsed)
    return True


def _to_body_rate(q, omega_world):  # type: ignore[no-untyped-def]
    from starbound_remastered.sim.sol.flight import qconj, qrotate

    return qrotate(qconj(q), omega_world)


# Six axes -> galaxy --------------------------------------------------------------------------------------------
def should_leave(session, pf: Planetfall) -> bool:  # type: ignore[no-untyped-def]
    from starbound_remastered.sim.planet import system as S

    if session.landed is not None or session.eva is not None or session.trip is not None:
        return False
    body = S.gx(pf.world_id)
    if body not in session.snapshot.bodies:
        return True
    from starbound_remastered.sim.sol.bodies import BY_ID

    rel, _ = session.relative(body)
    return math.sqrt(sum(c * c for c in rel)) - BY_ID[body].radius > EXIT_ALTITUDE


def _planar(v) -> Vector2:  # type: ignore[no-untyped-def]
    return Vector2(float(v[0]), -float(v[1]))


def leave(world) -> bool:  # type: ignore[no-untyped-def]
    """Back into the galaxy's plane (see the module's notes). Returns whether the ship was placed."""
    from starbound_remastered.sim.planet import system as S
    from starbound_remastered.sim.sol.flight import qrotate

    session, pf = world.sol, world.planetfall
    if session is None or pf is None:
        return False
    body = S.gx(pf.world_id)
    world.planet_prints = [f.to_list() for f in session.footprints][-MAX_PRINTS:]
    world.planet_landings = list(session.landings)
    placed = False
    reading = world.find_world(pf.world_id)
    if body in session.snapshot.bodies and reading is not None:
        rel3, vrel3 = session.relative(body)
        r = math.sqrt(sum(c * c for c in rel3))
        u3 = tuple(c / r for c in rel3) if r > 0 else (1.0, 0.0, 0.0)
        flat = _planar(rel3)
        if flat.length() < 0.05 * r:  # straight over a pole: out along the way it was moving
            flat = _planar(vrel3)
        if flat.length() < 1e-6:
            flat = Vector2(1.0, 0.0)
        radial = flat.normalize()
        vr = sum(a * b for a, b in zip(vrel3, u3))
        tang3 = tuple(a - vr * b for a, b in zip(vrel3, u3))
        tang_speed = math.sqrt(sum(c * c for c in tang3))
        t2 = _planar(tang3)
        t2 -= radial * t2.dot(radial)
        if t2.length() < 1e-6 and tang_speed > 0:
            t2 = Vector2(-radial.y, radial.x)
        t2 = t2.normalize() * tang_speed if t2.length() > 0 else Vector2()
        ship = world.ship
        ship.pos = reading.position + radial * r
        ship.prev_pos.update(ship.pos)
        ship.vel = reading.velocity + radial * vr + t2
        nose = _planar(qrotate(session.ship.q, (1.0, 0.0, 0.0)))
        if nose.length() < 0.2:
            nose = ship.vel - reading.velocity
        if nose.length() > 1e-6:
            ship.angle = ship.prev_angle = math.atan2(nose.y, nose.x)
        ship.spin = 0.0
        ship.assist = session.ship.assist
        placed = True
    world.sol = None
    world.planetfall = None
    world.streamer.set_focus(world.current_sector)
    world.streamer.process(max_items=9)
    world.chart_here()
    world.refresh_frame()
    return placed


# While down ------------------------------------------------------------------------------------------------------
def on_touchdown(world, body_id: str) -> list[str]:  # type: ignore[no-untyped-def]
    """The ship stands on a galaxy world (``body_id``, a six-axis id): the story and side quests hear of it,
    and the first landing goes in the journal. Returns notices for the HUD."""
    from starbound_remastered.sim.planet import system as S
    from starbound_remastered.sim.journal import JournalEntry

    pf = world.planetfall
    if pf is None or not body_id.startswith(S.PREFIX):
        return []
    galaxy_id = body_id[len(S.PREFIX):]
    if galaxy_id not in pf.touchdowns:
        pf.touchdowns.append(galaxy_id)
    if world.story_running:  # every touchdown: a "land" step may have begun since the last one
        world.story.notify(world, "landed", galaxy_id)
        world.sidequests.notify(world, "landed", galaxy_id)
    from starbound_remastered.sim.sol.bodies import BY_ID

    name = BY_ID[body_id].name if body_id in BY_ID else galaxy_id
    key = f"landing:{galaxy_id}"
    if key in world.journal.entries:
        return []
    world._discover(JournalEntry(key, "world", f"{name.upper()}: FIRST LANDING", "SET DOWN ON ITS SURFACE",
                                 world._location(world.ship.pos), world.elapsed, FIRST_LANDING_VALUE))
    return [f"FIRST LANDING ON {name.upper()}"]


def attach_expedition(world, session) -> None:  # type: ignore[no-untyped-def]
    """Give the walker on a galaxy world the expedition's rules, with the world's memory of the place."""
    from starbound_remastered.sim.planet import system as S
    from starbound_remastered.sim.planet.expedition import Expedition

    eva = session.eva
    if eva is None or not eva.body.startswith(S.PREFIX) or eva.expedition is not None:
        return
    galaxy_id = eva.body[len(S.PREFIX):]
    reading = world.find_world(galaxy_id)
    if reading is None:
        return
    changes = world.changes_for(f"{galaxy_id}:planet")
    exp = Expedition(eva.body, reading.profile, reading.seed, changes.collected, changes.discovered)
    if eva.saved_expedition:
        exp.restore(eva.saved_expedition)
        eva.saved_expedition = None
    eva.expedition = exp


def record_surveys(world, session) -> None:  # type: ignore[no-untyped-def]
    """Structures surveyed on foot since the last step: discoveries (the journal pays for them)."""
    from starbound_remastered.sim.world import Discovery

    eva = session.eva
    exp = getattr(eva, "expedition", None) if eva is not None else None
    if exp is None or not exp.surveyed_now:
        return
    pf = world.planetfall
    name = pf.world_name if pf is not None else ""
    for site, definition in exp.surveyed_now:
        world.record_discovery(Discovery(site.id, site.kind, definition.name, name, site.finding, world.elapsed))
    exp.surveyed_now = []


def bank_finds(world, eva) -> tuple[int, int]:  # type: ignore[no-untyped-def]
    """The expedition's carried deposits into the hold (science missions count them): (stored, left)."""
    exp = getattr(eva, "expedition", None)
    if exp is None or not exp.carried:
        return 0, 0
    galaxy_id = eva.body[3:] if eva.body.startswith("gx:") else eva.body
    carried = dict(exp.carried)
    exp.carried.clear()
    left = world.bank_samples(carried, galaxy_id)
    return sum(carried.values()) - sum(left.values()), sum(left.values())


def after_step(world, session, events: list, seconds: float) -> None:  # type: ignore[no-untyped-def]
    """The galaxy's rules after a six-axis step in planetfall (``SolSession.step`` calls it): touchdowns,
    the expedition on foot, surveys, the air, and the climb out. Appends to ``events``."""
    from starbound_remastered.sim.sol.session import SolEvent

    pf = world.planetfall
    if pf is None:
        return
    landed = session.landed
    if landed is not None:
        pf.seconds_down += seconds
        for text in on_touchdown(world, landed.body):
            events.append(SolEvent(text, "good"))
        galaxy_id = landed.body[3:] if landed.body.startswith("gx:") else landed.body
        reading = world.find_world(galaxy_id)
        if reading is not None and reading.profile.atmosphere.breathable:
            world.systems.oxygen.value = world.systems.oxygen.capacity  # the vents open to breathable air
    if session.eva is not None:
        attach_expedition(world, session)
        record_surveys(world, session)
    if should_leave(session, pf):
        name = pf.world_name
        leave(world)
        events.append(SolEvent(f"CLEAR OF {name.upper()} - BACK IN THE GALAXY'S PLANE", "good"))
