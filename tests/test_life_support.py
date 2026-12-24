"""Closed-loop life support in the Solar System: the cabin air is recycled while there is power, so a full
tank lasts about 12 hours there instead of the galaxy's 15 minutes."""

from __future__ import annotations

import pytest

from starbound_remastered.sim import survival as S
from starbound_remastered.sim.cargo import Cargo
from starbound_remastered.sim.sol.flight import Controls6
from starbound_remastered.sim.world import SpaceWorld

SOL_DATE = 1798372800.0  # 2026-12-27 12:00 UTC


def _run(systems: S.ShipSystems, seconds: float, closed_loop: bool, dt: float = 1.0) -> None:
    cargo = Cargo(100)
    for _ in range(int(seconds / dt)):
        systems.step(dt, S.SystemsInput(closed_loop=closed_loop), cargo)


def test_the_galaxy_keeps_its_fifteen_minute_tank() -> None:
    systems = S.ShipSystems()
    _run(systems, 899.0, closed_loop=False)
    assert 0.0 < systems.oxygen.value < 0.5
    assert not systems.recycling and not systems.recycler_down
    _run(systems, 31.0 + S.OXYGEN_GRACE, closed_loop=False)
    assert systems.lost


def test_the_closed_loop_makes_a_tank_last_about_twelve_hours() -> None:
    systems = S.ShipSystems()
    _run(systems, 3600.0, closed_loop=True)
    assert systems.recycling and not systems.lost
    hours = systems.oxygen.capacity / -systems.oxygen_rate / 3600.0
    assert 12.0 < hours < 13.0
    assert systems.oxygen.value == pytest.approx(100.0 - S.OXYGEN_USE * (1 - S.CLOSED_LOOP_RECOVERY) * 3600.0)
    assert not systems.alerts()


def test_the_loop_draws_power_and_stops_without_it() -> None:
    open_loop, closed = S.ShipSystems(), S.ShipSystems()
    for systems in (open_loop, closed):
        systems.energy.value = 50.0
    _run(open_loop, 10.0, closed_loop=False)
    _run(closed, 10.0, closed_loop=True)
    assert open_loop.energy.value - closed.energy.value == pytest.approx(S.CLOSED_LOOP_POWER * 10.0)
    # Power drained (the mining laser outdraws the reactor): the loop stops, the tank drains at the full rate
    # and the HUD is told.
    closed.energy.value = 0.0
    closed.step(1.0, S.SystemsInput(closed_loop=True, laser_firing=True), Cargo(100))
    assert closed.recycler_down and not closed.recycling
    assert closed.oxygen_rate == pytest.approx(-S.OXYGEN_USE)


def test_breathable_air_needs_no_recycler() -> None:
    systems = S.ShipSystems()
    systems.oxygen.value = 40.0
    systems.step(1.0, S.SystemsInput(closed_loop=True, breathable=True), Cargo(100))
    assert systems.oxygen.value == systems.oxygen.capacity
    assert not systems.recycling and not systems.recycler_down


def test_sol_flights_recycle_the_air() -> None:
    world = SpaceWorld(seed=4242)
    world.enter_sol(now=SOL_DATE)
    s = world.sol
    for _ in range(600):  # ten seconds
        s.step(world, Controls6(), 1 / 60)
    assert world.systems.recycling
    assert world.systems.oxygen_rate == pytest.approx(-S.OXYGEN_USE * (1 - S.CLOSED_LOOP_RECOVERY), rel=1e-6)
