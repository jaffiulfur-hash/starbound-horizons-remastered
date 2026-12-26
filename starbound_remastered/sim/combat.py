"""Space combat (SH-015): hostile ships, their AI, enemy fire, salvage, encounters and evasive manoeuvres.

**Enemies.** Each :class:`Enemy` is built from a :class:`HostileClass` (see
``content/hostiles.py``). Raiders attack on sight. Civilisation patrols attack
only if your standing with their civilisation is hostile, or if you shoot
them first. The AI, which only steers (no pathfinding), runs these states:

* ``cruise``: a neutral patrol flying a straight course past you;
* ``approach``: closing on the player;
* ``attack``: circling at its preferred range, nose on a lead-predicted aim
  point, firing when the aim is close enough. Shots have a little spread;
* ``flee``: badly damaged raiders run, and get away if they reach
  ``ESCAPE_DISTANCE``.

Every enemy also **jinks** sideways when one of your bolts is about to hit it
(a cooldown keeps it from dodging everything). Enemies don't pass through
asteroids: they are pushed out of them.

**Projectiles.** Enemy bolts fly like yours. They are stopped by asteroids
(rocks are cover, for both sides) and hit the player's shields, then hull,
through the existing damage model. Your bolts hit enemies too: whichever of an
enemy or a rock is nearer along the bolt's path takes the hit.

**Targeting.** The player's cannon has a targeting computer: an enemy within
about 9° of the nose is led (bolts aim at its predicted position). Enemy shots
are led too, with a little spread.

**Defensive manoeuvre.** The Evade action (Q) fires a sideways burst: to
the side you're turning towards, otherwise away from the nearest incoming
enemy bolt. It costs fuel and has a cooldown.

**Destruction.** An enemy at zero hull explodes. A raider pays its bounty,
plus a little standing with the civilisation whose space you're in, and
leaves a salvage pod that the ship's tractor field picks up when you pass
close. Destroying a patrol costs standing with its civilisation.

**Encounters** are rolled every ``ENCOUNTER_CHECK`` seconds of flight, with
a chance that depends on where you are:

* none within ``SAFE_SECTORS`` of the start or near a station;
* raiders in unclaimed space (gunships further out);
* fewer raiders in civilised space (they keep order);
* patrols hunting you where your standing is hostile;
* now and then a neutral patrol passing by.

Encounters stay occasional (minutes apart), and never while enemies are
already present.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from pygame.math import Vector2

from starbound_remastered.content.hostiles import HOSTILES, SALVAGE_RESOURCES, HostileClass, tech_scale
from starbound_remastered.core.rng import rng_for
from starbound_remastered.sim.mining import ray_circle
from starbound_remastered.sim.universe.generator import SECTOR_SIZE

ENCOUNTER_CHECK = 60.0  # seconds of flight between encounter rolls
SAFE_SECTORS = 3.0  # no hostile spawns this close to the starting system's sector (sectors)
STATION_SAFE_DISTANCE = 1500.0  # px: nor near stations
SPAWN_DISTANCE = (650.0, 800.0)  # px from the ship: just out of view
DESPAWN_DISTANCE = 2600.0  # enemies further than this are gone
ESCAPE_DISTANCE = 1400.0  # a fleeing enemy this far away has escaped
MAX_ENEMIES = 3
MAX_ENEMY_BOLTS = 24
ENEMY_BOLT_LIFETIME = 1.4
AIM_TOLERANCE = 0.18  # rad: enemies fire when the nose is this close to the aim point
AIM_ASSIST = 0.16  # rad: the player's cannon leads an enemy this close to the nose
AIM_ASSIST_RANGE = 420.0
ORBIT_SPEED = 0.35  # share of top speed used to circle the player
JINK_SPEED = 120.0
JINK_COOLDOWN = 2.5
JINK_WARNING = 0.45  # seconds before impact that an enemy notices a bolt
SHIELD_REGEN_DELAY = 4.0
ENEMY_SHIELD_REGEN = 4.0  # per second, after the delay
LOOT_PICKUP_RADIUS = 28.0
LOOT_LIFETIME = 90.0
MAX_LOOT = 12
EVADE_IMPULSE = 160.0  # px/s sideways
EVADE_COOLDOWN = 2.5
EVADE_FUEL = 3.0
PROVOKE_REPUTATION = 10.0  # standing lost for first firing on a neutral patrol
PATROL_KILL_REPUTATION = 20.0
RAIDER_KILL_REPUTATION = 2.0  # standing gained with the local civilisation for each raider destroyed

#: Encounter chance per roll, by situation.
CHANCE_UNCLAIMED = 0.3
CHANCE_CIVILISED_RAIDERS = 0.1
CHANCE_HOSTILE_PATROL = 0.6
CHANCE_PASSING_PATROL = 0.15
GUNSHIP_FROM_SECTORS = 8.0  # gunships only appear this far from the start


@dataclass
class Enemy:
    id: str
    cls: HostileClass
    pos: Vector2
    vel: Vector2
    angle: float
    hull: float
    shield: float
    max_hull: float
    max_shield: float
    damage: float
    hostile: bool
    civ_id: str = ""
    color: str = "crimson"
    state: str = "approach"
    cooldown: float = 0.0
    jink_cooldown: float = 0.0
    since_hit: float = 99.0
    orbit_sign: int = 1
    provoked: bool = False
    seed: int = 0
    shots: int = 0
    prev_pos: Vector2 = field(default_factory=Vector2)
    prev_angle: float = 0.0
    thrusting: bool = False

    def __post_init__(self) -> None:
        self.prev_pos = Vector2(self.pos)
        self.prev_angle = self.angle

    @property
    def heading(self) -> Vector2:
        return Vector2(math.cos(self.angle), math.sin(self.angle))

    def take(self, damage: float) -> None:
        absorbed = min(self.shield, damage)
        self.shield -= absorbed
        self.hull = max(0.0, self.hull - (damage - absorbed))
        self.since_hit = 0.0


@dataclass
class EnemyBolt:
    pos: Vector2
    vel: Vector2
    damage: float
    owner: str
    age: float = 0.0


@dataclass
class Loot:
    pos: Vector2
    vel: Vector2
    items: dict[str, int]
    age: float = 0.0
    base_vel: Vector2 = field(default_factory=Vector2)  # the frame it was dropped in; drag acts relative to it


# --- Events ----------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class EncounterStarted:
    names: tuple[str, ...]
    hostile: bool


@dataclass(frozen=True)
class EnemyHit:
    enemy_id: str
    pos: Vector2
    shield: bool  # absorbed by its shield


@dataclass(frozen=True)
class EnemyFired:
    enemy_id: str
    pos: Vector2


@dataclass(frozen=True)
class EnemyDestroyed:
    enemy_id: str
    name: str
    pos: Vector2
    bounty: int
    reputation: dict[str, float]


@dataclass(frozen=True)
class EnemyEscaped:
    name: str


@dataclass(frozen=True)
class PatrolProvoked:
    civ_id: str


@dataclass(frozen=True)
class LootCollected:
    items: dict[str, int]
    lost: dict[str, int]  # what didn't fit


@dataclass(frozen=True)
class Evaded:
    direction: Vector2


CombatEvent = (EncounterStarted | EnemyHit | EnemyFired | EnemyDestroyed | EnemyEscaped | PatrolProvoked
               | LootCollected | Evaded)


def make_enemy(class_id: str, pos: Vector2, vel: Vector2, seed: int, hostile: bool = True, civ=None,  # type: ignore[no-untyped-def]
               index: int = 0) -> Enemy:
    cls = HOSTILES[class_id]
    scale = tech_scale(civ.tech) if civ is not None else 1.0
    rng = rng_for(seed, 0xE4E1)
    return Enemy(id=f"enemy{seed & 0xFFFFFF:x}:{index}", cls=cls, pos=Vector2(pos), vel=Vector2(vel),
                 angle=math.atan2(vel.y, vel.x) if vel.length_squared() else 0.0,
                 hull=cls.hull * scale, shield=cls.shield * scale, max_hull=cls.hull * scale,
                 max_shield=cls.shield * scale, damage=cls.damage * scale, hostile=hostile,
                 civ_id=civ.id if civ is not None else "", color=civ.color if civ is not None else "crimson",
                 state="approach" if hostile else "cruise", orbit_sign=rng.choice((-1, 1)), seed=seed)


def _turn_towards(angle: float, target: float, max_step: float) -> float:
    diff = (target - angle + math.pi) % (2 * math.pi) - math.pi
    return angle + max(-max_step, min(max_step, diff))


def lead_target(shooter: Vector2, target: Vector2, target_vel: Vector2, shooter_vel: Vector2,
                speed: float) -> Vector2:
    """Where to aim so a bolt (which inherits the shooter's velocity) meets a target moving straight on."""
    rel = target - shooter
    rv = target_vel - shooter_vel
    a = rv.dot(rv) - speed * speed
    b = 2 * rel.dot(rv)
    c = rel.dot(rel)
    t = 0.0
    if abs(a) < 1e-6:
        t = -c / b if b < 0 else 0.0
    else:
        disc = b * b - 4 * a * c
        if disc >= 0:
            roots = [(-b - math.sqrt(disc)) / (2 * a), (-b + math.sqrt(disc)) / (2 * a)]
            positive = [r for r in roots if r > 0]
            t = min(positive) if positive else 0.0
    return target + rv * t


class Combat:
    """All combat state. Owned by :class:`SpaceWorld`, which calls :meth:`step` once per simulation step."""

    def __init__(self, seed: int) -> None:
        self.seed = seed & 0xFFFFFFFF
        self.enemies: list[Enemy] = []
        self.bolts: list[EnemyBolt] = []
        self.loot: list[Loot] = []
        self.encounter_timer = ENCOUNTER_CHECK
        self.encounters = 0
        self.rolls = 0
        self.evade_cooldown = 0.0
        self.kills = 0

    def clear(self) -> None:
        """Drop every enemy, bolt and pod (after a rescue)."""
        self.enemies.clear()
        self.bolts.clear()
        self.loot.clear()
        self.encounter_timer = ENCOUNTER_CHECK

    @property
    def hostiles(self) -> list[Enemy]:
        return [e for e in self.enemies if e.hostile]

    # Encounters -----------------------------------------------------------------------------------------
    def encounter_chances(self, world) -> list[tuple[float, str]]:  # type: ignore[no-untyped-def]
        """``(chance, kind)`` for an encounter roll where the ship is now; kinds: raiders | patrol | passing."""
        ship = world.galactic(world.ship.pos)
        start = world.civs.start
        from_start = math.dist((ship.x / SECTOR_SIZE, ship.y / SECTOR_SIZE),
                               (start[0] + 0.5, start[1] + 0.5))
        if from_start < SAFE_SECTORS or world.near_station(STATION_SAFE_DISTANCE):
            return []
        civ = world.territory
        if civ is None:
            return [(CHANCE_UNCLAIMED, "raiders")]
        if civ.id in world.diplomacy.contacted and world.diplomacy.label(civ.id) == "HOSTILE":
            return [(CHANCE_HOSTILE_PATROL, "patrol")]
        return [(CHANCE_CIVILISED_RAIDERS, "raiders"), (CHANCE_PASSING_PATROL, "passing")]

    def roll_encounter(self, world) -> list[CombatEvent]:  # type: ignore[no-untyped-def]
        self.rolls += 1
        rng = rng_for(self.seed, 0xE7C0, self.rolls)
        roll = rng.random()
        for chance, kind in self.encounter_chances(world):
            if roll < chance:
                return self.spawn(world, kind, rng.getrandbits(32))
            roll -= chance
        return []

    def spawn(self, world, kind: str, seed: int) -> list[CombatEvent]:  # type: ignore[no-untyped-def]
        rng = rng_for(seed, 0x5A7)
        ship = world.ship
        angle = rng.uniform(0, 2 * math.pi)
        out = Vector2(math.cos(angle), math.sin(angle))
        centre = ship.pos + out * rng.uniform(*SPAWN_DISTANCE)
        civ = world.territory
        classes: list[str]
        hostile = True
        if kind == "raiders":
            here = world.galactic(ship.pos)
            far = math.dist((here.x / SECTOR_SIZE, here.y / SECTOR_SIZE),
                            world.civs.start) >= GUNSHIP_FROM_SECTORS
            classes = rng.choice([["raider"], ["raider"], ["raider", "raider"]] + ([["gunship"]] if far else []))
            civ = None
        elif kind == "patrol":
            classes = ["patrol"] * rng.choice((1, 2))
        else:
            classes = ["patrol"]
            hostile = False
        made = []
        for i, class_id in enumerate(classes[:MAX_ENEMIES - len(self.enemies)]):
            pos = centre + Vector2(-out.y, out.x) * (i * 40 - 20 * (len(classes) - 1))
            if hostile:
                vel = (ship.pos - pos).normalize() * HOSTILES[class_id].max_speed * 0.6 + ship.vel
            else:  # passing by: a course across the player's path
                vel = Vector2(-out.y, out.x) * HOSTILES[class_id].max_speed * 0.5 + ship.vel
            enemy = make_enemy(class_id, pos, vel, seed, hostile, civ if class_id == "patrol" else None, i)
            made.append(enemy)
        if not made:
            return []
        self.enemies += made
        self.encounters += 1
        return [EncounterStarted(tuple(e.cls.name for e in made), hostile)]

    # The step ------------------------------------------------------------------------------------------------
    def step(self, world, dt: float, evade: bool, turning: int) -> tuple[list[CombatEvent], list]:  # type: ignore[no-untyped-def]
        """Advance combat one step. Returns (combat events, hits on the player as ``HullDamaged`` events)."""
        events: list[CombatEvent] = []
        hits: list = []
        ship = world.ship
        self.evade_cooldown = max(0.0, self.evade_cooldown - dt)
        if evade:
            events += self._evade(world, turning)
        if not world.systems.lost:
            if self.enemies:
                self.encounter_timer = ENCOUNTER_CHECK  # no new encounter mid-fight
            else:
                self.encounter_timer -= dt
                if self.encounter_timer <= 0:
                    self.encounter_timer = ENCOUNTER_CHECK
                    events += self.roll_encounter(world)
        self._move_bolts(world, dt, hits)  # before anyone fires: a new bolt starts at its muzzle's place now
        for enemy in self.enemies:
            self._think(world, enemy, dt, events)
            self._keep_out_of_rocks(world, enemy)
        events += self._collect_loot(world, dt)
        kept = []
        for enemy in self.enemies:
            distance = enemy.pos.distance_to(ship.pos)
            if enemy.state == "flee" and distance > ESCAPE_DISTANCE:
                events.append(EnemyEscaped(enemy.cls.name))
            elif distance > DESPAWN_DISTANCE:
                continue
            else:
                kept.append(enemy)
        self.enemies = kept
        return events, hits

    def _evade(self, world, turning: int) -> list[CombatEvent]:  # type: ignore[no-untyped-def]
        ship = world.ship
        systems = world.systems
        if self.evade_cooldown > 0 or systems.lost or systems.fuel.value < EVADE_FUEL:
            return []
        side = Vector2(-ship.heading.y, ship.heading.x)  # the ship's right
        if turning:
            direction = side * (1 if turning > 0 else -1)
        else:
            threat = min(self.bolts, key=lambda b: b.pos.distance_squared_to(ship.pos), default=None)
            if threat is not None and threat.vel.length_squared() > 0:
                across = Vector2(-threat.vel.y, threat.vel.x).normalize()
                direction = across if across.dot(ship.pos - threat.pos) >= 0 else -across
            else:
                direction = -side
        ship.vel += direction * EVADE_IMPULSE
        systems.fuel.add(-EVADE_FUEL)
        self.evade_cooldown = EVADE_COOLDOWN
        return [Evaded(direction)]

    def _think(self, world, enemy: Enemy, dt: float, events: list) -> None:  # type: ignore[no-untyped-def]
        ship = world.ship
        cls = enemy.cls
        enemy.prev_pos.update(enemy.pos)
        enemy.prev_angle = enemy.angle
        # Move first: the ship and the bolts have already moved this step, and in orbit a step is hundreds of
        # metres, so aiming from the last step's place missed.
        enemy.pos += enemy.vel * dt
        enemy.cooldown = max(0.0, enemy.cooldown - dt)
        enemy.jink_cooldown = max(0.0, enemy.jink_cooldown - dt)
        enemy.since_hit += dt
        if enemy.since_hit > SHIELD_REGEN_DELAY:
            enemy.shield = min(enemy.max_shield, enemy.shield + ENEMY_SHIELD_REGEN * dt)
        to_player = ship.pos - enemy.pos
        distance = to_player.length() or 1e-6
        toward = to_player / distance
        if enemy.hostile and enemy.state != "flee" and enemy.hull < enemy.max_hull * cls.flee_below:
            enemy.state = "flee"
        if enemy.state == "approach" and distance < cls.preferred_range * 1.3:
            enemy.state = "attack"
        elif enemy.state == "attack" and distance > cls.weapon_range * 1.6:
            enemy.state = "approach"
        aim = None
        # Enemies fly in the player's local frame (a planet's or station's orbital motion is shared, not
        # speed): every velocity below is relative to it, and so is their top speed.
        frame = Vector2(ship.frame_vel)
        own = enemy.vel - frame
        player = ship.vel - frame
        if enemy.state == "cruise":
            desired = own.normalize() * cls.max_speed * 0.5 if own.length_squared() else Vector2()
        elif enemy.state == "flee":
            desired = -toward * cls.max_speed
        elif enemy.state == "approach":
            desired = toward * cls.max_speed + player * 0.5
        else:  # attack: circle at the preferred range
            tangent = Vector2(-toward.y, toward.x) * enemy.orbit_sign
            radial = toward * (distance - cls.preferred_range) * 1.2
            desired = player + tangent * cls.max_speed * ORBIT_SPEED + radial
            aim = lead_target(enemy.pos, ship.pos, ship.vel, enemy.vel, cls.bolt_speed)
        if desired.length() > cls.max_speed:
            desired.scale_to_length(cls.max_speed)
        desired += frame
        change = desired - enemy.vel
        step = cls.accel * dt
        enemy.thrusting = change.length() > step * 0.5
        if change.length() > step:
            change.scale_to_length(step)
        enemy.vel += change
        self._jink(world, enemy)
        face = aim - enemy.pos if aim is not None else (enemy.vel if enemy.vel.length_squared() > 1 else toward)
        enemy.angle = _turn_towards(enemy.angle, math.atan2(face.y, face.x), cls.turn_rate * dt)
        if aim is not None and enemy.hostile and not world.systems.lost:
            error = abs((math.atan2(face.y, face.x) - enemy.angle + math.pi) % (2 * math.pi) - math.pi)
            if error < AIM_TOLERANCE and distance < cls.weapon_range and enemy.cooldown <= 0:
                self._fire(enemy, events)

    def _jink(self, world, enemy: Enemy) -> None:  # type: ignore[no-untyped-def]
        """Dodge a player bolt about to hit."""
        if enemy.jink_cooldown > 0 or enemy.state == "cruise":
            return
        for bolt in world.bolts:
            rel = enemy.pos - bolt.pos
            closing = bolt.vel - enemy.vel
            speed2 = closing.length_squared()
            if speed2 < 1:
                continue
            t = rel.dot(closing) / speed2
            if 0 < t < JINK_WARNING:
                miss = (bolt.pos + closing * t - enemy.pos).length()
                if miss < enemy.cls.radius + 4:
                    across = Vector2(-closing.y, closing.x).normalize()
                    if across.dot(rel) < 0:
                        across = -across
                    enemy.vel += across * JINK_SPEED
                    enemy.jink_cooldown = JINK_COOLDOWN
                    return

    def _fire(self, enemy: Enemy, events: list) -> None:
        cls = enemy.cls
        enemy.shots += 1
        rng = rng_for(enemy.seed, 0xF14E, enemy.shots)
        angle = enemy.angle + rng.uniform(-cls.spread, cls.spread)
        direction = Vector2(math.cos(angle), math.sin(angle))
        muzzle = enemy.pos + direction * (cls.radius + 2)
        if len(self.bolts) >= MAX_ENEMY_BOLTS:
            self.bolts.pop(0)
        self.bolts.append(EnemyBolt(Vector2(muzzle), enemy.vel + direction * cls.bolt_speed, enemy.damage, enemy.id))
        enemy.cooldown = cls.cooldown
        events.append(EnemyFired(enemy.id, Vector2(muzzle)))

    def _keep_out_of_rocks(self, world, enemy: Enemy) -> None:  # type: ignore[no-untyped-def]
        for rock_pos, rock_radius in world.rocks_near(enemy.pos, enemy.cls.radius + 30):
            offset = enemy.pos - rock_pos
            d = offset.length()
            limit = rock_radius + enemy.cls.radius
            if 0 < d < limit:
                normal = offset / d
                enemy.pos = rock_pos + normal * limit
                inward = enemy.vel.dot(normal)
                if inward < 0:
                    enemy.vel -= normal * inward

    def _move_bolts(self, world, dt: float, hits: list) -> None:  # type: ignore[no-untyped-def]
        ship = world.ship
        systems = world.systems
        alive = []
        carry = ship.frame_vel * dt  # tested in the local frame, like the player's bolts (``SpaceWorld._fire``)
        for bolt in self.bolts:
            bolt.age += dt
            if bolt.age > ENEMY_BOLT_LIFETIME:
                continue
            move = bolt.vel * dt
            path = move - carry
            length = path.length()
            if length == 0:
                bolt.pos += move
                alive.append(bolt)
                continue
            direction = path / length
            to_ship = ray_circle(bolt.pos + carry, direction, ship.pos, ship.spec.radius + 1)
            rock = world.rock_on_ray(bolt.pos + carry, direction, length, 1.0)
            if to_ship is not None and to_ship <= length and not systems.lost and \
                    (rock is None or to_ship < rock.distance):
                hit = systems.damage(bolt.damage, "weapon")
                if hit is not None:
                    hits.append(hit)
                continue
            if rock is not None:
                continue  # rocks are cover
            bolt.pos += move
            alive.append(bolt)
        self.bolts = alive

    def assisted_aim(self, muzzle: Vector2, ship_vel: Vector2, heading: Vector2, bolt_speed: float,
                     lag: float = 0.0) -> Vector2:
        """The player's targeting computer: if an enemy is within ``AIM_ASSIST`` of the nose and in range,
        aim at where it will be; otherwise straight ahead. ``lag``: how long ago the enemies' positions are
        from (they step after the ship)."""
        best = None
        for enemy in self.enemies:
            to_enemy = enemy.pos + enemy.vel * lag - muzzle
            distance = to_enemy.length()
            if distance == 0 or distance > AIM_ASSIST_RANGE:
                continue
            off = abs(heading.angle_to(to_enemy) + 180) % 360 - 180
            if abs(off) <= math.degrees(AIM_ASSIST) and (best is None or abs(off) < best[0]):
                best = (abs(off), enemy)
        if best is None:
            return Vector2(heading)
        enemy = best[1]
        aim = lead_target(muzzle, enemy.pos + enemy.vel * lag, enemy.vel, ship_vel, bolt_speed) - muzzle
        if aim.length_squared() == 0 or abs((heading.angle_to(aim) + 180) % 360 - 180) > math.degrees(AIM_ASSIST) * 2:
            return Vector2(heading)
        return aim.normalize()

    def hit_enemy_on_ray(self, origin: Vector2, direction: Vector2, length: float,
                         pad: float) -> tuple[Enemy, float] | None:
        """The first enemy a player bolt's path crosses, with the distance along it."""
        best = None
        for enemy in self.enemies:
            d = ray_circle(origin, direction, enemy.pos, enemy.cls.radius + pad)
            if d is not None and d <= length and (best is None or d < best[1]):
                best = (enemy, d)
        return best

    def damage_enemy(self, world, enemy: Enemy, damage: float, pos: Vector2) -> list[CombatEvent]:  # type: ignore[no-untyped-def]
        """A player bolt hits ``enemy``."""
        events: list[CombatEvent] = []
        shielded = enemy.shield >= damage
        enemy.take(damage)
        events.append(EnemyHit(enemy.id, Vector2(pos), shielded))
        if not enemy.hostile:  # firing on a neutral patrol
            enemy.hostile = True
            enemy.state = "attack"
            if enemy.civ_id and not enemy.provoked:
                enemy.provoked = True
                world.diplomacy.change(world.civs, enemy.civ_id, -PROVOKE_REPUTATION)
                events.append(PatrolProvoked(enemy.civ_id))
            for other in self.enemies:  # its wingmates join in
                if other.civ_id == enemy.civ_id and not other.hostile:
                    other.hostile, other.state = True, "attack"
        if enemy.hull <= 0:
            events.append(self._destroy(world, enemy))
        return events

    def _destroy(self, world, enemy: Enemy) -> EnemyDestroyed:  # type: ignore[no-untyped-def]
        self.enemies.remove(enemy)
        self.kills += 1
        changes: dict[str, float] = {}
        cls = enemy.cls
        if cls.faction == "patrol" and enemy.civ_id and enemy.civ_id in world.diplomacy.contacted:
            changes = world.diplomacy.change(world.civs, enemy.civ_id, -PATROL_KILL_REPUTATION)
        elif cls.faction == "raiders":
            world.credits += cls.bounty
            local = world.territory
            if local is not None and local.id in world.diplomacy.contacted:
                changes = world.diplomacy.change(world.civs, local.id, RAIDER_KILL_REPUTATION)
            if cls.loot_units[1] > 0:
                rng = rng_for(enemy.seed, 0x1007, self.kills)
                units = rng.randint(*cls.loot_units)
                items: dict[str, int] = {}
                for _ in range(units):
                    resource_id = rng.choice(SALVAGE_RESOURCES)
                    items[resource_id] = items.get(resource_id, 0) + 1
                if len(self.loot) >= MAX_LOOT:
                    self.loot.pop(0)
                frame = Vector2(world.ship.frame_vel)
                self.loot.append(Loot(Vector2(enemy.pos), frame + (enemy.vel - frame) * 0.3, items, base_vel=frame))
        return EnemyDestroyed(enemy.id, cls.name, Vector2(enemy.pos), cls.bounty if cls.faction == "raiders" else 0,
                              changes)

    def _collect_loot(self, world, dt: float) -> list[CombatEvent]:  # type: ignore[no-untyped-def]
        events: list[CombatEvent] = []
        ship = world.ship
        kept = []
        for pod in self.loot:
            pod.age += dt
            pod.vel = pod.base_vel + (pod.vel - pod.base_vel) * math.exp(-0.5 * dt)
            pod.pos += pod.vel * dt
            if pod.age > LOOT_LIFETIME:
                continue
            if pod.pos.distance_to(ship.pos) <= LOOT_PICKUP_RADIUS and not world.systems.lost:
                taken: dict[str, int] = {}
                lost: dict[str, int] = {}
                for item_id, units in pod.items.items():
                    stored = ship.cargo.add(item_id, units)
                    if stored:
                        taken[item_id] = stored
                    if stored < units:
                        lost[item_id] = units - stored
                events.append(LootCollected(taken, lost))
                continue
            kept.append(pod)
        self.loot = kept
        return events
