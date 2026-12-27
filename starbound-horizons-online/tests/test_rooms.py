"""The trusted worker's rooms, on a clock the test controls. No network, no database."""

from __future__ import annotations

import pytest

from starbound_online import BUILD
from starbound_online.content import STARTER_LOADOUT
from starbound_online.netplay.client import read_checkpoint
from starbound_online.netplay.server import MatchServer
from starbound_online.protocol import tickets, wire
from starbound_online.simulation import bots
from starbound_online.simulation.world import PilotSpec
from starbound_online.worker.rooms import BEGIN_SECONDS, HANDOVER_SECONDS, MAX_RATE, Room, Seat

KEY = tickets.new_private_key()
PUBLIC = tickets.public_key(KEY)


class Table:
    """A room, a clock, and seats that keep what they were sent."""

    def __init__(self, preset: str = "blackout", n: int = 2, authority: bool = False, rejoin: float = 5) -> None:
        self.now = 100.0
        teams = preset not in ("blackout", "blackout_solo")
        roster = [PilotSpec(i, i % 2 if teams else 0, f"P{i}", "kestrel", dict(STARTER_LOADOUT)).to_wire() for i in range(n)]
        self.config = {"preset": preset, "seed": 5, "build": BUILD, "roster": roster}
        self.room = Room({"match": "m1", "config": self.config, "authority": authority, "accounts": {str(i): f"acct{i}" for i in range(n)},
                          "host": 0, "rejoin": rejoin, "generation": 1}, clock=lambda: self.now)
        self.seats: dict[int, Seat] = {}
        self.news: list[str] = []

    async def sit(self, slot: int) -> Seat:
        async def nothing(_: object) -> None: ...

        self.seats[slot] = seat = Seat(nothing, nothing)
        await self.room.join(slot, seat)
        return seat

    def say(self, slot: int, kind: int, *body: object, generation: int | None = None) -> None:
        self.room.receive(slot, self.seats[slot], wire.encode(kind, generation or self.room.server.generation, *body))

    def inputs(self, slot: int, first: int, items: list, generation: int | None = None) -> None:
        self.room.receive(slot, self.seats[slot], wire.encode_inputs(generation or self.room.server.generation, first, items))

    def advance(self, seconds: float) -> None:
        self.now += seconds
        if news := self.room.update():
            self.news.append(news)

    def got(self, slot: int, kind: int) -> list[list]:
        return [m for m in map(wire.decode, self.seats[slot].reliable) if m[0] == kind]


def ticket(slot: int = 0, account: str = "acct0", match: str = "m1", config: dict | None = None, audience: str = tickets.WORKER, **more) -> tickets.Ticket:
    token = tickets.issue(KEY, audience, account=account, match=match, slot=slot, role="peer", build=more.pop("build", BUILD),
                          roster=wire.config_digest(config or {}), generation=more.pop("generation", 1))
    return tickets.verify(PUBLIC, audience, token)


def test_a_ticket_opens_only_its_own_seat():
    t = Table()
    t.room.admit(ticket(config=t.config))
    for wrong in (ticket(config=t.config, match="m2"), ticket(1, config=t.config), ticket(config=t.config, account="acct1"),
                  ticket(config={**t.config, "seed": 6}), ticket(config=t.config, build="old"), ticket(config=t.config, generation=2)):
        with pytest.raises(wire.ProtocolError):
            t.room.admit(wrong)


def test_expired_and_tampered_tickets_are_refused(monkeypatch):
    real = tickets.time.time
    monkeypatch.setattr(tickets.time, "time", lambda: real() - tickets.TICKET_SECONDS - 60)
    old = tickets.issue(KEY, tickets.WORKER, account="a", match="m", slot=0, role="peer", build=BUILD, roster="r", generation=1)
    monkeypatch.undo()
    with pytest.raises(wire.ProtocolError):
        tickets.verify(PUBLIC, tickets.WORKER, old)
    good = tickets.issue(KEY, tickets.WORKER, account="a", match="m", slot=0, role="peer", build=BUILD, roster="r", generation=1)
    head, body, mark = good.split(".")
    for bad in (good[:-6] + "AAAAAA", f"{head}.{body[:-2]}xx.{mark}", "", "a.b.c", f"{head}.{body}."):
        with pytest.raises(wire.ProtocolError):
            tickets.verify(PUBLIC, tickets.WORKER, bad)
    other = tickets.public_key(tickets.new_private_key())
    with pytest.raises(wire.ProtocolError):
        tickets.verify(other, tickets.WORKER, good)


async def test_a_judged_match_says_it_began_once_and_again_if_asked():
    t = Table()
    await t.sit(0)
    await t.sit(1)
    t.say(1, wire.BEGIN)
    t.advance(0.1)
    assert t.room.state == "waiting" and t.news == []  # only the host begins
    t.say(0, wire.BEGIN)
    t.advance(0.1)
    t.advance(0.1)
    assert t.news == ["started"]
    t.room.announced = False  # as after the backend was away
    t.advance(0.1)
    assert t.news == ["started", "started"]


async def test_the_judge_waits_half_a_second_for_inputs_and_no_longer():
    t = Table()
    await t.sit(0)
    await t.sit(1)
    t.say(0, wire.BEGIN)
    t.advance(0.0)
    t.inputs(0, 1, [(1, 0)] * 12)
    t.advance(0.4)
    assert t.room.server.tick == 0  # pilot 1's are missing
    t.inputs(1, 1, [(1, 0)] * 5)
    t.advance(0.01)
    assert t.room.server.tick == 5
    t.advance(0.6)
    assert t.room.server.tick >= 14  # and then it goes on without


async def test_the_judge_reaches_the_same_result_as_the_live_game():
    """Same seed, rules and inputs, played a moment later: the same ending to the last digit."""
    t = Table("blackout", 2)
    live = MatchServer(t.config)
    for s in (0, 1):
        await t.sit(s)
    t.say(0, wire.BEGIN)
    while live.world.result is None:
        for s in (0, 1):
            item = bots.pilot(live.world, s)
            live.receive(s, live.tick + 1, [item])
            t.inputs(s, live.tick + 1, [item])
        live.step()
        t.advance(1 / 30)
    t.advance(0.2)
    assert t.news[-1] == "over" and t.room.server.world.result.to_wire() == live.world.result.to_wire()
    assert t.got(1, wire.RESULT)[0][2] == live.world.result.to_wire()


async def test_handing_over_stops_at_a_shared_moment_and_ignores_the_old_host():
    t = Table()
    for s in (0, 1):
        await t.sit(s)
    t.say(0, wire.BEGIN)
    t.advance(0.0)
    t.inputs(0, 1, [(1, 0)] * 12)
    t.inputs(1, 1, [(1, 0)] * 9)
    t.advance(0.35)
    t.room.drop(0, t.seats[0])
    t.room.hand_over(2, 1)
    tick, _ = read_checkpoint(t.got(1, wire.CHECKPOINT)[-1])
    assert t.room.state == "paused" and tick == t.room.server.tick >= 9
    t.say(1, wire.BEGIN, generation=1)  # said about the old arrangement
    assert t.room.state == "paused"
    t.room.hand_over(2, 0)  # a repeat of old news
    assert t.room.host == 1
    t.advance(3)
    t.say(1, wire.BEGIN)
    t.inputs(1, tick + 1, [(1, 0)] * 6)
    t.advance(0.2)
    assert t.room.state == "running" and t.room.server.tick == tick + 6  # the pause didn't count as time


async def test_what_never_happens_runs_out():
    t = Table()
    t.advance(BEGIN_SECONDS + 1)
    assert t.news == ["failed"]
    t = Table()
    await t.sit(0)
    await t.sit(1)
    t.say(0, wire.BEGIN)
    t.advance(0.1)
    t.room.hand_over(2, 1)
    t.advance(HANDOVER_SECONDS + 1)
    assert t.news[-1] == "failed"


async def test_ranked_needs_everyone_and_forgives_a_short_absence():
    t = Table("ranked", 4, authority=True, rejoin=5)
    for s in range(3):
        await t.sit(s)
    t.advance(1)
    assert t.room.state == "waiting"
    await t.sit(3)
    t.advance(0.1)
    t.advance(0.1)
    assert t.news == ["started"] and t.seats[0].snapshot
    t.say(0, wire.BEGIN)  # means nothing here
    t.room.drop(2, t.seats[2])
    t.advance(1.5)
    t.advance(1.5)
    assert not t.room.server.world.ships[2].gone_player
    await t.sit(2)
    t.advance(1.9)
    t.advance(1.9)
    t.advance(1.9)
    assert not t.room.server.world.ships[2].gone_player
    t.room.drop(2, t.seats[2])
    for _ in range(4):
        t.advance(1.5)
    assert t.room.server.world.ships[2].gone_player
    with pytest.raises(wire.ProtocolError):
        t.room.admit(ticket(2, "acct2", config=t.config))


async def test_a_flood_or_an_unknown_message_is_a_fault():
    t = Table()
    await t.sit(0)
    with pytest.raises(wire.ProtocolError):
        for _ in range(MAX_RATE + 1):
            t.say(0, wire.PING, 1)
    t.now += 2
    for kind in (wire.SNAPSHOT, wire.CHECKPOINT, wire.RESULT):  # nobody tells the worker how things stand
        with pytest.raises(wire.ProtocolError):
            t.say(0, kind, {})
