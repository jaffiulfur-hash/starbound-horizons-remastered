"""1.8.2: the drives have no gravity-well blocker. The jump drive works from inside a star system (beside a
station), and so do six-axis Sol's interstellar drive and jump home (tested in ``test_interstellar``)."""

from __future__ import annotations

from starbound_remastered.sim.navigation import JumpCompleted
from starbound_remastered.sim.ship import ShipControls
from starbound_remastered.sim.world import SpaceWorld

DT = 1 / 60


def test_the_jump_drive_works_beside_a_station():
    w = SpaceWorld(seed=4242)
    home = next(s for s in w.nearby_systems() if s.id == w.home.id)  # in local coordinates
    station = next(st for st in w.system_contents(home).stations if st.id == w.home_station.id)
    w.place_beside_station(home, station)
    assert w.current_system() is not None and w.current_system().id == home.id  # deep in the system's gravity well
    g = w.galactic(w.ship.pos)
    far = w.nav.point_waypoint(g.x + 6.0e17, g.y, "Far point")
    w.nav.add_waypoint(far)
    leg, reason = w.jump_status()
    assert leg is not None and leg.kind == "jump"
    assert reason == ""
    assert w.start_jump() == ""
    done = []
    for _ in range(int((w.jump_charge_needed + 2.0) / DT)):
        w.step(ShipControls(), DT)
        done += [e for e in w.nav_events if isinstance(e, JumpCompleted)]
        if done:
            break
    assert done, "the jump never completed"
    assert w.galactic(w.ship.pos).distance_to(g) > 1.0e16
