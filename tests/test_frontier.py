"""The Lunar Frontier: the campaign played from its first mission to its last, the base, the rover, contracts, saves."""

from __future__ import annotations

import math

import pytest

from starbound_remastered.content import frontier as content
from starbound_remastered.content.story import character, has_script, lines_of
from starbound_remastered.sim import snapshot
from starbound_remastered.sim.sol import frontier as F
from starbound_remastered.sim.sol.bodies import BY_ID
from starbound_remastered.sim.sol.ephemeris import to_unix, from_utc
from starbound_remastered.sim.sol.eva import EvaControls
from starbound_remastered.sim.sol.flight import Controls6
from starbound_remastered.sim.world import SpaceWorld

DT = 1 / 30
NOW = to_unix(from_utc(2026, 9, 1, 12))


@pytest.fixture
def world():
    w = SpaceWorld(seed=11)
    w.enter_sol(now=NOW)
    w.frontier.join()
    return w


def run(world, seconds: float, until=None, walk: EvaControls | None = None, dt: float = DT) -> list:
    events = []
    for _ in range(int(seconds / dt)):
        s = world.sol
        events += s.step(world, Controls6(), dt, walk or (EvaControls() if s.eva is not None else None))
        assert not world.systems.lost
        if until is not None and until():
            return events
    assert until is None, f"never happened: {[e.text for e in events if e.text][-6:]}"
    return events


def fly_to(world, site: str) -> None:
    s = world.sol
    world.systems.fuel.value = world.systems.fuel.capacity
    world.systems.energy.value = world.systems.energy.capacity
    assert s.engage_site(world, F.pad(site), content.SITES[site].name) == ""
    run(world, 300.0, lambda: world.sol.landed is not None)
    assert math.dist(s.landed.rel, F.ground(F.pad(site))) < 25.0, site
    assert world.frontier.site_here(s) == site


def stand_at(world, point) -> None:
    """Put the walker (or the rover they drive) beside a point: walking there is ``test_walking_between``'s."""
    eva = world.sol.eva
    up = [v / math.dist(point, (0, 0, 0)) for v in point]
    side = (up[1], -up[0], 0.0)
    n = math.hypot(*side) or 1.0
    eva.pos = tuple(point[i] + side[i] / n * 5.0 for i in range(3))
    eva.pos = eva.prev_pos = tuple(v * eva.surface().radius(eva.pos) / math.dist(eva.pos, (0, 0, 0)) for v in eva.pos)
    eva.vel = (0.0, 0.0, 0.0)
    eva.grounded = True


def go_out(world) -> None:
    if world.sol.eva is None:
        assert world.sol.start_eva(world) == ""


def go_in(world) -> None:
    s = world.sol
    if s.eva is not None:
        from starbound_remastered.sim.sol.eva import HATCH

        s.eva.leave_rover()
        pos, (f, left, _) = s.ship_on_ground()
        stand_at(world, tuple(pos[i] + f[i] * HATCH[0] + left[i] * (HATCH[1] + 1.0) for i in range(3)))
        s.eva.pos = tuple(pos[i] + f[i] * HATCH[0] + left[i] * HATCH[1] for i in range(3))
        assert s.board(world) == ""


def do_step(world) -> None:
    """Do the current step the way a player would, with the walks shortened."""
    f, s = world.frontier, world.sol
    step = f.current_step
    before = (f.mission, f.step, f.contracts_done, f.contract_step)

    def moved() -> bool:
        return (f.mission, f.step, f.contracts_done, f.contract_step) != before

    if step.kind in ("visit", "work", "sample", "eva", "drive", "build") and step.site and f.site_here(s) != step.site:
        go_in(world)
        fly_to(world, step.site)
    if step.kind == "orbit":
        go_in(world)
        if s.landed is not None:  # up, off the ground
            s.landed = None
            p, v = s.body_state("moon")
            out = tuple((s.ship.pos[i] - p[i]) for i in range(3))
            s.ship.pos = tuple(p[i] + out[i] * 1.5 for i in range(3))
            s.ship.vel = s._circular_velocity("moon", s.ship.pos, p, v)
            run(world, 0.2)
        world.systems.restore()
        s.target = step.body
        assert s.engage_warp(world) == ""
        run(world, 120.0, moved)
    elif step.kind == "land":
        go_in(world)
        if f.site_here(s) != step.site:
            fly_to(world, step.site)
    elif step.kind == "eva":
        go_out(world)
    elif step.kind == "visit":
        go_out(world)
        stand_at(world, F.spot_point(step.site, step.spot))
    elif step.kind == "sample":
        go_out(world)
        f_here = F.pad(step.site or f.site_here(s))
        for k in range(200):
            if moved():
                break
            a, r = k * 2.4, 40.0 + 9.0 * math.sqrt(k) * 2
            at = F._offset(f_here, [r * math.cos(a)], [r * math.sin(a)])[0]
            stand_at(world, tuple(float(v) * BY_ID["moon"].radius for v in at))
            s.events += s.eva.take_sample()
            run(world, 0.1)
    elif step.kind == "drive":
        go_out(world)
        stand_at(world, s.eva.rover.pos)
        run(world, 0.1)
        s.eva.pos = s.eva.rover.pos
        assert f.interact(s) == "drive"
        run(world, 60.0, moved, EvaControls(forward=1.0, lope=True, turn=0.2))
        s.eva.leave_rover()
    elif step.kind in ("work", "build"):
        go_out(world)
        if step.kind == "build":
            if step.module not in f.ordered:
                assert f.order(world, step.module) == ""
            stand_at(world, F.spot_point(step.site, step.module))
        else:
            stand_at(world, F.spot_point(step.site, step.spot))
        assert f.interact(s) == step.kind
        run(world, 12.0, moved)
    elif step.kind == "board":
        go_out(world) if s.eva is None else None
        go_in(world)
    if not moved():
        run(world, 3.0, moved)


def test_the_whole_campaign(world) -> None:
    f = world.frontier
    spoken = []
    for _ in range(120):
        if f.finished:
            break
        do_step(world)
        spoken += f.scripts
        f.scripts.clear()
    assert f.finished
    assert f.crew == sum(m.crew for m in content.MISSIONS)
    assert {"habitat", "solar", "isru", "reactor", "mast", "pad"} <= set(f.built)
    assert f.rover and f.finished_at > 0
    for m in content.MISSIONS:
        assert m.intro in spoken and m.outro in spoken
    saved_the_same(world)


def saved_the_same(world) -> None:
    data = snapshot.capture_world(world)
    assert F.Frontier.from_dict(data["frontier"]).to_dict() == world.frontier.to_dict()


def citizen(world, site: str = content.BASE) -> F.Frontier:
    """The campaign finished, the base built, the ship standing at a site."""
    f = world.frontier
    f.mission, f.told, f.rover = len(content.MISSIONS), True, True
    f.built = list(content.MODULES)
    world.sol.set_down(F.pad(site))
    run(world, 0.1)
    return f


@pytest.mark.parametrize("kind", [c[0] for c in content.CONTRACTS])
def test_contracts(world, kind: str) -> None:
    f = citizen(world)
    money = world.credits
    assert f.take(content.contract(kind, "taurus", 120.0, 300.0)) == ""
    saved_the_same(world)
    for _ in range(6):
        if f.contract is None:
            break
        do_step(world)
    assert f.contracts_done == 1 and world.credits > money
    saved_the_same(world)


def walk_to(world, point, prompt: str, seconds: float = 150.0) -> None:
    """Walk or drive the way a player does, steering at a point, until the interact key offers ``prompt``."""
    s, f = world.sol, world.frontier
    for _ in range(int(seconds / DT)):
        eva = s.eva
        if f.prompt(s)[0] == prompt:
            return
        away = math.dist(eva.pos, point)
        if eva.driving and away < 13.0:
            f.interact(s)
        to = [point[i] - eva.pos[i] for i in range(3)]
        up, h = eva.up, eva.heading
        side = (up[1] * h[2] - up[2] * h[1], up[2] * h[0] - up[0] * h[2], up[0] * h[1] - up[1] * h[0])
        ahead, left = sum(a * b for a, b in zip(to, h)), sum(a * b for a, b in zip(to, side))
        turn = max(-1.0, min(1.0, 2.0 * math.atan2(left, ahead)))
        s.step(world, Controls6(), DT, EvaControls(forward=1.0 if abs(turn) < 0.9 or eva.driving else 0.0, turn=turn,
                                                   lope=True))
    raise AssertionError(f"no {prompt!r} {math.dist(s.eva.pos, point):.1f} m from it: {f.prompt(s)}")


def test_the_habitat_and_the_crates_can_be_walked_up_to(world) -> None:
    f = citizen(world)
    f.built.remove("garage")
    f.ordered.append("garage")
    go_out(world)
    walk_to(world, F.spot_point(content.BASE, "habitat"), "base")
    world.sol.eva.o2 = 5.0
    assert f.interact(world.sol) == "base" and world.sol.eva.o2 == world.sol.eva.o2_max
    walk_to(world, F.spot_point(content.BASE, "garage"), "build")
    assert f.interact(world.sol) == "build"
    run(world, 9.0, lambda: "garage" in f.built)


@pytest.mark.parametrize("mission, step", [(i, k) for i, m in enumerate(content.MISSIONS)
                                           for k, s in enumerate(m.steps) if s.kind in ("work", "visit")])
def test_every_place_of_the_campaign_can_be_driven_to(world, mission: int, step: int) -> None:
    f = citizen(world)
    what = content.MISSIONS[mission].steps[step]
    f.built = list(content.MODULES) if what.site == content.BASE else []
    world.sol.set_down(F.pad(what.site))
    f.mission, f.step = mission, step
    go_out(world)
    eva = world.sol.eva
    eva.pos = eva.prev_pos = eva.rover.pos
    assert f.interact(world.sol) == "drive"
    if what.kind == "work":
        walk_to(world, F.spot_point(what.site, what.spot), "work", 220.0)
        return
    with pytest.raises(AssertionError):  # a visit has no key: it is done on arrival, on foot
        walk_to(world, F.spot_point(what.site, what.spot), "arrived", 90.0)
    assert (f.mission, f.step) != (mission, step)


def test_the_base_sells_repairs_and_pays(world) -> None:
    f = citizen(world)
    s = world.sol
    run(world, 0.2)
    assert s.wait(world, 3 * 86400.0) == ""
    run(world, 0.2)
    income = sum(content.MODULES[m].income for m in f.built)
    assert f.store == pytest.approx(3 * income, rel=0.01)
    before = world.credits
    assert f.collect(world, s) == pytest.approx(3 * income, rel=0.01) and world.credits > before
    world.ship.cargo.add("water_ice", 3)
    units, value = f.sell_value(world)
    assert units == 3 and f.sell(world, s) == value > 0 and f.sell_value(world) == (0, 0)
    world.systems.fuel.value = 1.0
    assert f.service(world, s) == "" and world.systems.fuel.value == world.systems.fuel.capacity
    world.credits = 100000
    assert f.buy_suit(world, s) == "" and f.buy_suit(world, s) == "" and f.buy_suit(world, s) != ""
    go_out(world)
    assert s.eva.o2 == s.eva.o2_max > 2.0 * 1800 * 0.9


def test_orders_need_money_and_their_turn(world) -> None:
    f = world.frontier
    assert f.order(world, "habitat") == "FIND WATER FIRST"
    f.mission = len(content.MISSIONS)
    world.credits, f.materials = 0, 0
    assert "CR" in f.order(world, "habitat")
    world.credits = 100000
    assert "MATERIALS" in f.order(world, "habitat")
    f.materials = 500
    assert f.order(world, "isru") == "NEEDS THE SOLAR ARRAY"
    assert f.order(world, "habitat") == "" and f.ordered == ["habitat"]
    assert f.order(world, "habitat") == "WAITING TO BE ASSEMBLED"


def test_waiting_brings_the_sun_up(world) -> None:
    f = citizen(world, "hadley")
    del f
    s = world.sol
    d = F.pad("hadley")
    for _ in range(2):
        left = F.daylight_in(s, d)
        if left > 0:
            break
        s.wait(world, 15 * 86400.0)
    assert 0 < left < 30 * 86400.0
    assert s.wait(world, left) == "" and s.landed is not None
    assert F.daylight_in(s, d) == 0.0 and F.sun_elevation(s, d) > 5.0
    go_out(world)
    assert s.wait(world, 10.0) == "BOARD THE SHIP FIRST"


def test_a_lost_ship_is_towed_within_the_frontier(world) -> None:
    world.rescue()
    assert world.towed_to == "EARTH ORBIT" and world.sol is not None and world.sol.landed is None
    f = world.frontier
    f.mission, f.built = 9, ["habitat"]
    world.rescue()
    assert world.towed_to == "PORT SELENE" and f.site_here(world.sol) == content.BASE and f.mission == 9
    run(world, 0.5)
    assert world.sol.landed is not None


def test_an_old_save_has_no_campaign_and_a_bad_one_is_mended() -> None:
    f = F.Frontier.from_dict(None)
    assert not f.active and f.to_dict() is None
    f = F.Frontier.from_dict({"active": True, "mission": 999, "step": -4, "count": float("nan"), "built": ["castle"],
                              "contract": "contract:nonsense", "placed": [["dish", "atlantis", "x"]], "suit": 77})
    assert f.finished and f.contract is None and not f.built and not f.placed and f.suit == len(content.SUITS) - 1


def test_the_course_home_lifts_off_first(world) -> None:
    f = citizen(world)
    s = world.sol
    s.target = "earth"
    s.lift_clear()
    assert s.landed is None and s.altitude > 3.0e4
    assert s.engage_warp(world) == ""
    f.mission = 11
    run(world, 120.0, lambda: s.trip is None)
    assert s.reference == "earth"


def test_every_script_has_a_speaker() -> None:
    for name in content.SCRIPTS:
        assert has_script(name) and all(character(line.speaker).name for line in lines_of(name))
    used = [m.intro for m in content.MISSIONS] + [m.outro for m in content.MISSIONS]
    used += [s.done for m in content.MISSIONS for s in m.steps if s.done]
    assert all(u in content.SCRIPTS for u in used)


@pytest.mark.parametrize("site", list(content.SITES))
def test_pads_are_level(site: str) -> None:
    d = F.pad(site)
    near = [tuple(float(v) for v in F._offset(d, [6.0 * math.cos(a)], [6.0 * math.sin(a)])[0]) for a in range(6)]
    heights = [math.dist(F.ground(p), (0, 0, 0)) for p in near]
    assert max(heights) - min(heights) < 2.6


def test_the_ground_is_not_rebuilt_every_frame_on_foot(world) -> None:
    """The ship, its radar, the walker, the parked rover and the cameras each keep a patch of ground."""
    citizen(world)
    go_out(world)
    s, eva = world.sol, world.sol.eva
    stand_at(world, F.spot_point(content.BASE, "mast"))
    cache = eva.surface().cache
    assert cache is s.ground.cache_for("moon")

    def frame() -> None:
        run(world, DT)
        eva.surface().normal(eva.rover.pos, "rover")
        eva.surface().radius(eva.pos, "eva_camera")
        for detail in (34.8, 209.0, 2.0):
            cache.height(eva.pos, detail, f"camera{detail}")

    for _ in range(3):
        frame()
    before = cache.builds
    for _ in range(20):
        frame()
    assert cache.builds - before <= 1
