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
    # And then it goes on: one of each contract.
    go_in(world)
    for kind in ("survey", "station", "supplies", "rescue", "tour"):
        before, money = f.contracts_done, world.credits
        assert f.take(content.contract(kind, "taurus", 120.0, 300.0)) == ""
        for _ in range(6):
            if f.contract is None:
                break
            do_step(world)
        assert f.contracts_done == before + 1 and world.credits > money, kind
        go_in(world)
    # Saved and loaded, it is all still there.
    data = snapshot.capture_world(world)
    again = F.Frontier.from_dict(data["frontier"])
    assert again.to_dict() == f.to_dict()
