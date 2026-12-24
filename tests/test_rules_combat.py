"""SH-015 space combat: hostiles, AI, projectiles, damage, destruction, evasion and encounters."""

import math

import pygame
import pytest
from pygame.math import Vector2

from starbound_remastered.content.hostiles import HOSTILE_CLASSES, HOSTILES, tech_scale
from starbound_remastered.core.rng import rng_for
from starbound_remastered.sim.combat import (
    CHANCE_UNCLAIMED,
    ENCOUNTER_CHECK,
    ESCAPE_DISTANCE,
    EVADE_COOLDOWN,
    EVADE_FUEL,
    EVADE_IMPULSE,
    PATROL_KILL_REPUTATION,
    PROVOKE_REPUTATION,
    EncounterStarted,
    EnemyBolt,
    EnemyDestroyed,
    EnemyEscaped,
    EnemyFired,
    Evaded,
    LootCollected,
    PatrolProvoked,
    lead_target,
    make_enemy,
)
from starbound_remastered.sim.ship import ShipControls, ShipSpec
from starbound_remastered.sim.survival import HullDamaged, ShipLost
from starbound_remastered.sim.universe.generator import SECTOR_SIZE
from starbound_remastered.sim.upgrades import Bolt
from starbound_remastered.sim.world import SpaceWorld

DT = 1 / 60


def open_space(world):
    """Empty, unclaimed space 5-6 sectors from the start: outside the safe zone, nobody's territory,
    away from stations, star systems and rocks."""
    sx, sy = world.civs.start
    for radius in (5.0, 5.5, 6.0):
        for angle in range(0, 360, 10):
            x = sx + 0.5 + radius * math.cos(math.radians(angle))
            y = sy + 0.5 + radius * math.sin(math.radians(angle))
            if world.civs.owner_of_sector(math.floor(x), math.floor(y)) is not None:
                continue
            world.relocate(Vector2(x * SECTOR_SIZE, y * SECTOR_SIZE))  # galactic: the origin moves with it
            world.streamer.set_focus(world.current_sector)
            world.streamer.process(max_items=50)
            if world.current_system() is None and not world.near_station(3000) and \
                    not world.rocks_near(world.ship.pos, 400):
                break
        else:
            continue
        break
    else:
        raise AssertionError("no open space found")
    world.ship.prev_pos.update(world.ship.pos)
    world.ship.vel.update(0, 0)
    world.mining.fragments.clear()
    world.streamer.set_focus(world.current_sector)
    world.combat.encounter_timer = 1e9  # no random encounters unless a test asks
    world._update_environment()


@pytest.fixture
def world():
    w = SpaceWorld(seed=1234, starter_kit=False)
    open_space(w)
    return w


def add_enemy(world, class_id="raider", offset=Vector2(150, 0), hostile=True, civ=None):
    enemy = make_enemy(class_id, world.ship.pos + offset, Vector2(), 99 + len(world.combat.enemies), hostile, civ,
                       len(world.combat.enemies))
    world.combat.enemies.append(enemy)
    return enemy


def run(world, seconds, controls=None):
    events, survival = [], []
    for _ in range(int(seconds / DT)):
        world.step(controls or ShipControls(), DT)
        events += world.combat_events
        survival += world.survival_events
    return events, survival


def aim_at(world, target):
    d = target - world.ship.pos
    world.ship.angle = world.ship.prev_angle = math.atan2(d.y, d.x)


def armed(world, tier=1):
    world.upgrades.tiers["weapons"] = tier
    world.refit()
    world.systems.energy.capacity = world.systems.energy.value = 1e6


# --- Content and maths ----------------------------------------------------------------------------------------


def test_hostile_classes():
    player_top = ShipSpec().max_speed
    for cls in HOSTILE_CLASSES:
        assert cls.preferred_range < cls.weapon_range
    assert all(h.max_speed < player_top for h in HOSTILE_CLASSES if h.faction == "raiders")  # you can run
    assert HOSTILES["patrol"].bounty == 0 and HOSTILES["raider"].bounty > 0
    assert tech_scale(5) > tech_scale(1)


def test_lead_target_meets_a_moving_target():
    shooter, target, vel, speed = Vector2(0, 0), Vector2(200, 0), Vector2(0, 80), 400.0
    aim = lead_target(shooter, target, vel, Vector2(), speed)
    t = aim.distance_to(shooter) / speed
    assert (target + vel * t).distance_to(aim) < 1.0


# --- Enemy behaviour -----------------------------------------------------------------------------------------


def test_raiders_close_in_circle_and_fire(world):
    enemy = add_enemy(world, offset=Vector2(700, 0))
    events, survival = run(world, 12)
    assert enemy.state == "attack"
    assert abs(enemy.pos.distance_to(world.ship.pos) - enemy.cls.preferred_range) < 60
    assert sum(isinstance(e, EnemyFired) for e in events) >= 6
    hits = [e for e in survival if isinstance(e, HullDamaged) and e.source == "weapon"]
    assert hits and hits[0].absorbed > 0  # shields take it first
    assert world.systems.shield.value < world.systems.shield.capacity


def test_rocks_are_cover(world):
    rock = min((a for s in world.nearby_sectors() for a in s.asteroids if a.radius >= 12),
               key=lambda a: a.pos.distance_to(world.ship.pos))
    world.ship.pos.update(rock.pos + Vector2(rock.radius + 30, 0))
    world.ship.prev_pos.update(world.ship.pos)
    shot_from = rock.pos - Vector2(rock.radius + 30, 0)
    world.combat.bolts.append(EnemyBolt(Vector2(shot_from), Vector2(400, 0), 10.0, "x"))
    shield = world.systems.shield.value
    run(world, 0.5)
    assert world.systems.shield.value >= shield and world.combat.bolts == []


def test_damaged_raiders_flee_and_escape(world):
    enemy = add_enemy(world)
    enemy.hull = enemy.max_hull * 0.1
    run(world, 0.1)
    assert enemy.state == "flee"
    enemy.pos = world.ship.pos + Vector2(ESCAPE_DISTANCE + 10, 0)
    events, _ = run(world, 0.05)
    assert any(isinstance(e, EnemyEscaped) for e in events) and world.combat.enemies == []


def test_enemies_jink_away_from_bolts(world):
    armed(world)
    enemy = add_enemy(world, offset=Vector2(120, 0))
    enemy.state = "attack"
    world.bolts.append(Bolt(world.ship.pos + Vector2(20, 0), Vector2(400, 0), 4.0))
    before = Vector2(enemy.vel)
    world.combat._jink(world, enemy)
    assert (enemy.vel - before).length() == pytest.approx(120.0) and enemy.jink_cooldown > 0


# --- Player weapons, destruction and salvage ----------------------------------------------------------------


def test_shooting_down_a_raider_pays_and_drops_salvage(world):
    armed(world, 3)
    enemy = add_enemy(world, offset=Vector2(130, 0))
    credits = world.credits
    destroyed = []
    for _ in range(int(20 / DT)):
        if enemy in world.combat.enemies:
            aim_at(world, enemy.pos)
        world.step(ShipControls(fire=True), DT)
        destroyed += [e for e in world.combat_events if isinstance(e, EnemyDestroyed)]
        if destroyed:
            break
    assert destroyed and world.credits == credits + HOSTILES["raider"].bounty
    assert len(world.combat.loot) == 1
    pod = world.combat.loot[0]
    expected = dict(pod.items)
    world.ship.pos.update(pod.pos)
    events, _ = run(world, 0.05)
    collected = [e for e in events if isinstance(e, LootCollected)]
    assert collected and collected[0].items == expected and not collected[0].lost
    assert all(world.ship.cargo.units(i) >= n for i, n in expected.items())


def test_salvage_that_does_not_fit_is_lost(world):
    armed(world, 3)
    enemy = add_enemy(world)
    world.combat._destroy(world, enemy)
    world.ship.cargo.capacity = 0.0
    world.ship.pos.update(world.combat.loot[0].pos)
    events, _ = run(world, 0.05)
    collected = [e for e in events if isinstance(e, LootCollected)][0]
    assert collected.lost and not collected.items


def test_aim_assist_leads_targets_near_the_nose(world):
    enemy = add_enemy(world, offset=Vector2(200, 0))
    enemy.vel.update(0, 100)
    heading = Vector2(1, 0)
    aimed = world.combat.assisted_aim(world.ship.pos, Vector2(), heading, 380)
    assert aimed.y > 0.05  # leads the crossing target
    enemy.pos = world.ship.pos + Vector2(0, 200)  # 90 degrees off: no help
    assert world.combat.assisted_aim(world.ship.pos, Vector2(), heading, 380) == heading


# --- Patrols and reputation ------------------------------------------------------------------------------------


def test_neutral_patrols_ignore_you_until_provoked(world):
    civ = world.civs.civs[0]
    world.diplomacy.make_contact(civ, 10.0)
    patrol = add_enemy(world, "patrol", Vector2(150, 0), hostile=False, civ=civ)
    patrol.state = "cruise"
    events, _ = run(world, 3)
    assert not any(isinstance(e, EnemyFired) for e in events)
    events = world.combat.damage_enemy(world, patrol, 1.0, patrol.pos)
    assert patrol.hostile and any(isinstance(e, PatrolProvoked) for e in events)
    assert world.diplomacy.standing(civ.id) == pytest.approx(10.0 - PROVOKE_REPUTATION)
    world.combat.damage_enemy(world, patrol, 1.0, patrol.pos)  # only the first shot costs standing
    assert world.diplomacy.standing(civ.id) == pytest.approx(10.0 - PROVOKE_REPUTATION)
    world.combat.damage_enemy(world, patrol, 1e6, patrol.pos)
    assert world.diplomacy.standing(civ.id) == pytest.approx(10.0 - PROVOKE_REPUTATION - PATROL_KILL_REPUTATION)
    assert world.credits == 1000  # no bounty on patrols


def test_patrols_scale_with_tech(world):
    from dataclasses import replace

    civ = world.civs.civs[0]
    weak = make_enemy("patrol", Vector2(), Vector2(), 1, True, replace(civ, tech=1))
    strong = make_enemy("patrol", Vector2(), Vector2(), 1, True, replace(civ, tech=5))
    assert strong.max_hull > weak.max_hull and strong.damage > weak.damage


# --- Evasion ---------------------------------------------------------------------------------------------


def test_evasive_burst(world):
    fuel = world.systems.fuel.value
    world.ship.angle = world.ship.prev_angle = 0.0  # nose right; the ship's right is +y
    events, _ = run(world, DT, ShipControls(evade=True, rotate_right=True))
    assert any(isinstance(e, Evaded) for e in events)
    assert world.ship.vel.y == pytest.approx(EVADE_IMPULSE, rel=0.05)
    assert world.systems.fuel.value <= fuel - EVADE_FUEL
    vel = Vector2(world.ship.vel)
    run(world, DT, ShipControls(evade=True))
    assert (world.ship.vel - vel).length() < 5  # cooling down
    run(world, EVADE_COOLDOWN)
    world.ship.vel.update(0, 0)
    world.combat.bolts.append(EnemyBolt(world.ship.pos + Vector2(-100, -5), Vector2(400, 0), 1.0, "x"))
    run(world, DT, ShipControls(evade=True))
    assert world.ship.vel.y > 50  # away from the bolt passing just above


# --- Encounters ----------------------------------------------------------------------------------------------


def test_where_encounters_happen(world):
    combat = world.combat
    home = SpaceWorld(seed=1234, starter_kit=False)
    assert home.combat.encounter_chances(home) == []  # safe at the start (and near the station)
    assert combat.encounter_chances(world) == [(CHANCE_UNCLAIMED, "raiders")]
    civ = world.civs.civs[0]
    sx, sy = world.civs.start
    target = min(((x, y) for x in range(sx - 25, sx + 26) for y in range(sy - 25, sy + 26)
                  if world.civs.owner_of_sector(x, y) is civ), key=lambda c: math.dist(c, (sx, sy)))
    world.relocate(Vector2((target[0] + 0.5) * SECTOR_SIZE, (target[1] + 0.5) * SECTOR_SIZE))
    world._update_environment()
    world.diplomacy.make_contact(civ, 0.0)
    kinds = [k for _, k in combat.encounter_chances(world)]
    assert kinds == ["raiders", "passing"]
    world.diplomacy.reputation[civ.id] = -80
    assert [k for _, k in combat.encounter_chances(world)] == ["patrol"]
    events = combat.spawn(world, "patrol", 5)
    assert events and all(e.civ_id == civ.id and e.hostile for e in combat.enemies)


def test_encounters_are_occasional_and_never_stack(world):
    world.combat.encounter_timer = ENCOUNTER_CHECK
    started = 0
    for _ in range(200):
        world.combat.enemies.clear()
        started += sum(isinstance(e, EncounterStarted) for e in world.combat.roll_encounter(world))
    assert 0.18 < started / 200 < 0.42  # about CHANCE_UNCLAIMED
    world.combat.enemies.clear()
    add_enemy(world)
    world.combat.encounter_timer = 0.01
    events, _ = run(world, 1.0)
    assert not any(isinstance(e, EncounterStarted) for e in events)


def test_an_encounter_starts_after_a_check_interval(world):
    world.combat.encounter_timer = ENCOUNTER_CHECK
    # Start the roll counter just before a roll that succeeds.
    world.combat.rolls = next(i for i in range(1000)
                              if rng_for(world.combat.seed, 0xE7C0, i + 1).random() < CHANCE_UNCLAIMED)
    events, _ = run(world, ENCOUNTER_CHECK + 1)
    started = [e for e in events if isinstance(e, EncounterStarted)]
    assert len(started) == 1 and started[0].hostile
    assert all(e.pos.distance_to(world.ship.pos) > 300 for e in world.combat.enemies)


def test_enemy_fire_can_destroy_the_ship_and_the_rescue_clears_the_fight(world):
    world.systems.shield.value = 0
    world.systems.hull.value = 3
    world.combat.bolts.append(EnemyBolt(world.ship.pos + Vector2(-30, 0), Vector2(400, 0), 10.0, "x"))
    add_enemy(world, offset=Vector2(400, 0))
    _, survival = run(world, 0.2)
    assert any(isinstance(e, ShipLost) and e.cause == "hull" for e in survival)
    world.rescue()
    assert not world.combat.enemies and not world.combat.bolts


# --- Scenes ---------------------------------------------------------------------------------------------------


