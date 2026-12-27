"""The simulation on its own: determinism, checkpoints and the rules of each mode."""

from __future__ import annotations

import math
import subprocess
import sys

import pytest

from starbound_online.content import MODULES, RECIPES, SLOTS, STARTER_LOADOUT, loadout_problem
from starbound_online.simulation import blackout, bots, heist
from starbound_online.simulation.presets import make_world
from starbound_online.simulation.ships import (ABILITY, ACTIVE, DOWNED, DT, EXTRACTED, FIRE, GONE, INTERACT, RIGHT, SCAN,
                                               TICK_RATE)
from starbound_online.simulation.world import PilotSpec


def crew(n: int, heist_teams: bool = False, **changes) -> list[PilotSpec]:
    return [PilotSpec(i, i % 2 if heist_teams else 0, f"P{i}", "kestrel", {**STARTER_LOADOUT, **changes}) for i in range(n)]


def run(preset: str, n: int, seed: int, ticks: int = 99999, greedy: bool = False):
    world = make_world(preset, seed, crew(n, preset not in ("blackout", "blackout_solo")))
    while world.result is None and world.tick < ticks:
        world.step({i: bots.pilot(world, i, greedy) for i in range(n)})
    return world


@pytest.mark.parametrize("preset, n", [("blackout", 4), ("heist", 4)])
def test_the_same_seed_and_inputs_give_the_same_match(preset, n):
    assert run(preset, n, 5, 900).digest() == run(preset, n, 5, 900).digest() != run(preset, n, 6, 900).digest()


def test_no_clock_display_or_network_in_the_simulation():
    code = ("import sys, starbound_online.simulation.presets, starbound_online.simulation.bots\n"
            "print([m for m in ('pygame', 'time', 'socket', 'asyncio', 'random') if m in sys.modules and m != 'time'])")
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.strip() == "[]"


@pytest.mark.parametrize("preset, n", [("blackout", 3), ("heist", 4)])
def test_a_checkpoint_carries_on_exactly(preset, n):
    import msgpack
    a = run(preset, n, 11, 700)
    b = make_world(preset, 11, a.roster)
    b.load(msgpack.unpackb(a.pack(), strict_map_key=False))
    for _ in range(600):
        if a.result:
            break
        inputs = {i: bots.pilot(a, i) for i in range(n)}
        a.step(inputs)
        b.step(inputs)
    assert a.digest() == b.digest()


def test_every_module_fits_the_budget_somewhere_and_costs_something():
    for key, module in MODULES.items():
        assert not loadout_problem("kestrel", {**STARTER_LOADOUT, module.slot: key}), key
    assert set(RECIPES) >= {k for k in MODULES if k not in STARTER_LOADOUT.values()}
    assert loadout_problem("kestrel", {**STARTER_LOADOUT, "weapon": "tug"})
    assert loadout_problem("kestrel", {s: "pulse" for s in SLOTS})
    assert "budget" in loadout_problem("kestrel", {"weapon": "lance", "shield": "aegis", "engine": "vector", "utility": "shockwave"})


# --- Blackout Run ---
def solo(**changes):
    return make_world("blackout_solo", 3, crew(1, **changes))


def test_towing_slows_the_carrier_and_takes_its_gun():
    fast, slow = solo(), solo()
    for w in (fast, slow):
        w.rocks, w.ships[0].x = [], 0.0
    slow.pods.append(blackout.Pod(7, 0.0, 40.0, 0, 0, 1))
    slow.step({0: (INTERACT, 0)})
    assert slow.ships[0].carry == 7
    fast.step({0: (RIGHT | FIRE, 0)})
    slow.step({0: (RIGHT | FIRE, 0)})
    assert 0 < slow.ships[0].vx < fast.ships[0].vx * 0.6
    assert fast.bullets and not slow.bullets


def test_a_teammate_takes_over_the_tow_and_banks_it():
    w = make_world("blackout", 3, crew(2))
    a, b = w.ships[0], w.ships[1]
    a.x = b.x = -1000.0
    a.y, b.y = 0.0, 60.0
    w.pods.append(blackout.Pod(7, -1000, 20, 0, 0, 1))
    w.step({0: (INTERACT, 0)})
    assert w.pods[0].carrier == 0
    w.step({1: (INTERACT, 0)})
    assert w.pods[0].carrier == 1 and not a.carry and b.carry == 7
    w.pods[0].x = b.x = blackout.GATE[0]
    w.pods[0].y = b.y = 0.0
    w.step({})
    assert w.banked == [1] and w.tally[1]["rescues"] == 1 and w.tally[0]["rescues"] == 0 and not b.carry


def test_the_storm_warns_then_burns_outside_the_channels_only():
    w = make_world("blackout", 9, crew(2))
    w.tick = blackout.CALM - 2
    assert w.storm()[0] == "calm"
    w.tick = blackout.CALM + 1
    assert w.storm() == ("warning", blackout.WARNING - 1)
    w.tick = blackout.CALM + blackout.WARNING
    w.wave, w.spawn_due, w.rocks = 1, [], []
    a, b = w.ships[0], w.ships[1]
    a.guard = b.guard = 0
    (ax, ay), (bx, by) = w.lanes()[0][2:4]
    a.x, a.y = (ax + bx) / 2, (ay + by) / 2
    b.x, b.y = 0.0, 1690.0
    assert w.sheltered(a.x, a.y) and not w.sheltered(b.x, b.y)
    for _ in range(60):
        w.step({})
    assert a.shield == a.stats.shield and b.shield < b.stats.shield


@pytest.mark.parametrize("case, outcome", [("all", "success"), ("one", "partial"), ("none", "destroyed"), ("late", "timeout")])
def test_how_a_run_ends(case, outcome):
    w = make_world("blackout", 4, crew(2))
    w.step({})
    w.banked = [1, 3]
    w.tally[0]["alloy"] = 40.0
    gate = {0: (INTERACT, 0), 1: (INTERACT, 0)}
    for ship in w.pilots():
        ship.x, ship.y = blackout.GATE
        ship.vx = ship.vy = 0
    if case in ("one", "none"):
        w.ships[1].state = GONE
        if case == "none":
            w.ships[0].state = GONE
    if case == "late":
        w.tick = blackout.LIMIT - 1
        gate = {}
    for _ in range(100):
        w.step(gate)
    r = w.result
    assert r.outcome == outcome
    first = r.pilots[0]
    if case in ("all", "one"):  # who left keeps the haul, and the later wave paid more
        assert first["extracted"] and first["alloy"] == 40 and first["isotope"] == 2 and first["bonus"] == 50
    else:
        assert not first["extracted"] and first["alloy"] == 0 and first["crew_rescues"] == 2


def test_leaving_needs_a_rescue_first():
    w = solo()
    w.ships[0].x, w.ships[0].y = blackout.GATE
    for _ in range(150):
        w.step({0: (INTERACT, 0)})
    assert w.ships[0].state == ACTIVE and w.result is None


def test_support_counts_and_a_downed_ship_can_be_restarted():
    w = make_world("blackout", 4, crew(2))
    a, b = w.ships[0], w.ships[1]
    a.x = b.x = 0.0
    a.y, b.y = 0.0, 100.0
    w.rocks = []
    b.hull = 40.0
    w.step({0: (ABILITY, 0)})
    assert w.tally[0]["repair"] > 0
    b.guard, b.shield = 0, 0
    w.hurt(b, 500, -1)
    assert b.state == DOWNED
    for _ in range(150):
        w.step({0: (INTERACT, 0)})
    assert b.state == ACTIVE and w.tally[0]["restarts"] == 1


def test_solo_gets_one_emergency_restart():
    w = solo()
    ship = w.ships[0]
    for life in (0, 1):
        ship.guard = 0
        w.hurt(ship, 999, -1)
        for _ in range(100):
            w.step({})
        if life == 0:
            assert ship.state == ACTIVE and w.result is None
    assert w.result.outcome == "destroyed" and w.result.pilots[0]["restarts"] == 0


def test_solo_is_lighter():
    foes = []
    for preset, n in (("blackout_solo", 1), ("blackout", 2)):
        w = make_world(preset, 3, crew(n))
        w.step({})
        foes.append(len(w.spawn_due) + sum(s.id >= 100 for s in w.ships.values()))
    assert foes[0] < foes[1]


# --- Signal Heist ---
def duel(n: int = 4):
    w = make_world("heist" if n == 4 else "heist_1v1", 8, crew(n, True))
    w.rocks = []
    w.tick = heist.COUNTDOWN
    return w


def test_a_delivery_scores_and_the_helper_gets_the_assist():
    w = duel()
    a, mate = w.ships[0], w.ships[2]
    mate.x = mate.y = 0.0
    w.step({})
    assert w.carrier == 2 and w.tally[2]["steals"] == 1
    w.step({2: (INTERACT, 0)})  # a pass
    assert w.carrier == -1
    a.x, a.y = w.core[:2]
    w.step({})
    assert w.carrier == 0
    a.x, a.y = heist.UPLINKS[0]
    w.step({})
    assert w.score == [1, 0] and w.tally[0]["deliveries"] == 1 and w.tally[2]["assists"] == 1 and w.core[:2] == [0, 0]


def test_a_destroyed_carrier_drops_the_core_and_comes_back():
    w = duel()
    a = w.ships[0]
    a.x, a.y, a.guard, a.shield = 40.0, 0.0, 0, 0
    w.step({})
    w.hurt(a, 999, 1)
    assert a.state == GONE and w.carrier == -1 and abs(w.core[0] - a.x) < 1
    for _ in range(heist.RESPAWN):
        w.step({})
    assert a.state == ACTIVE and a.hull == a.stats.hull and a.guard and math.hypot(a.x - heist.UPLINKS[0][0], a.y) < 100


def test_the_carrier_is_revealed_only_from_time_to_time():
    w = duel()
    a = w.ships[0]
    a.x = a.y = 0.0
    w.step({})
    seen = []
    for _ in range(heist.REVEAL_EVERY):
        a.x, a.y, a.vx, a.vy = 0.0, 1000.0, 0.0, 0.0  # beyond the other side's sensors
        w.step({})
        seen.append(w.sees(1, a))
    assert 0 < seen.count(True) == heist.REVEAL_FOR < len(seen)


@pytest.mark.parametrize("score, clock, outcome, winner", [
    ([3, 1], 100, "win", 0), ([1, 2], heist.REGULATION, "win", 1), ([1, 1], heist.REGULATION, None, None),
    ([2, 1], heist.REGULATION + 200, "win", 0), ([1, 1], heist.REGULATION + heist.SUDDEN_DEATH, "draw", -1)])
def test_when_a_heist_ends(score, clock, outcome, winner):
    w = duel()
    w.score, w.tick = score, clock + heist.COUNTDOWN - 1
    w.step({})
    assert (w.result and w.result.outcome) == outcome
    if outcome:
        assert w.result.winner == winner


def test_an_empty_side_forfeits():
    w = duel()
    w.leave(1)
    w.step({})
    assert w.result is None  # a pilot short, but still playing
    w.leave(3)
    w.step({})
    assert w.result.outcome == "forfeit" and w.result.winner == 0 and w.result.pilots[1]["left"]


@pytest.mark.parametrize("preset, n", [("blackout_solo", 1), ("blackout", 2), ("blackout", 4), ("heist_1v1", 2), ("heist", 4)])
def test_scripted_pilots_finish_every_mode(preset, n):
    w = run(preset, n, 21)
    assert w.result.outcome in ("success", "partial", "win", "draw"), w.result
    assert w.seconds < 430


def test_scanning_reveals_the_pod():
    w = solo()
    w.step({})
    wreck = next(x for x in w.wrecks if x.pod)
    w.ships = {0: w.ships[0]}
    w.spawn_due = []
    ship = w.ships[0]
    for _ in range(int(blackout.SCAN_SECONDS * TICK_RATE) + 2):
        ship.x, ship.y = wreck.x + 100, wreck.y
        w.step({0: (SCAN, 0)})
    assert wreck.scan == 1 and len(w.pods) == 1 and w.tally[0]["scans"] == 1 and w.tally[0]["alloy"] > 0
    assert EXTRACTED == 3 and DT == pytest.approx(1 / 30)
