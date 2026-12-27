"""A scripted pilot for a real client: it plays from the snapshots the client received, and knows nothing else."""

from __future__ import annotations

from ..netplay.client import MatchClient
from ..simulation import bots
from ..simulation.blackout import BlackoutWorld, Pod, Wreck
from ..simulation.heist import HeistWorld
from ..simulation.ships import ENEMY_STATS, IDLE, Input, Ship
from ..simulation.world import ENEMY_TEAM
from .session import MatchSession


def sync(client: MatchClient) -> bool:
    """Bring the client's own copy of the world up to its newest snapshot. False before the first one."""
    if not client.snaps:
        return False
    snap, world = client.snaps[-1], client.world
    world.tick = snap.tick
    for id in [i for i in world.ships if i not in snap.ships and i not in client.roster]:
        del world.ships[id]
    for view in snap.ships.values():
        if view.id == client.slot:
            continue
        ship = world.ships.get(view.id)
        if ship is None:
            ship = world.ships[view.id] = Ship(view.id, ENEMY_TEAM, view.kind, ENEMY_STATS[view.kind])
        ship.x, ship.y, ship.vx, ship.vy, ship.angle, ship.state = view.x, view.y, view.vx, view.vy, view.angle, view.state
        ship.hull = view.hull * ship.stats.hull
    for slot in client.roster:  # someone the sensors don't have isn't a target
        if slot not in snap.ships and slot != client.slot:
            world.ships[slot].state = 2
    me = snap.ships.get(client.slot)
    if me is not None:
        client.ship.hull, client.ship.heat, client.ship.hot = me.hull * client.ship.stats.hull, me.heat * 100, me.hot
    mode = snap.mode
    if isinstance(world, HeistWorld):
        world.score, world.carrier = list(mode["score"]), max(-1, mode["carrier"])
        world.core = [*mode["core"], 0.0, 0.0]
    elif isinstance(world, BlackoutWorld):
        world.wave, world.banked = mode["wave"], list(mode["banked"])
        world.wrecks = [Wreck(i, x, y, world.wave, pod == 1, scan / 100) for i, x, y, scan, pod in mode["wrecks"]]
        world.pods = [Pod(i, x, y, 0, 0, 1, False, carrier) for i, x, y, carrier in mode["pods"]]
    return True


def fly(session: MatchSession, greedy: bool = False) -> Input:
    client = session.client
    return bots.pilot(client.world, client.slot, greedy) if sync(client) else IDLE


def take_over(session: MatchSession) -> None:
    session.pilot = fly
