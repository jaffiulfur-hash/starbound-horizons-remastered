"""Prediction, correction and checkpoints over a simulated bad network. (No real sockets: see test_webrtc.py for those.)"""

from __future__ import annotations

import heapq
import random

import pytest

from starbound_online.content import STARTER_LOADOUT
from starbound_online.netplay.client import MatchClient, read_checkpoint
from starbound_online.netplay.server import MatchServer
from starbound_online.protocol import wire
from starbound_online.protocol.snapshots import decode_snapshot, encode_snapshot
from starbound_online.simulation import bots
from starbound_online.simulation.presets import make_world
from starbound_online.simulation.ships import DT, RIGHT
from starbound_online.simulation.world import PilotSpec


def config(preset: str = "blackout", n: int = 2, seed: int = 5) -> dict:
    teams = preset not in ("blackout", "blackout_solo")
    return {"preset": preset, "seed": seed,
            "roster": [PilotSpec(i, i % 2 if teams else 0, f"P{i}", "kestrel", dict(STARTER_LOADOUT)).to_wire() for i in range(n)]}


class Wire:
    """A link with delay, jitter and loss, on a made-up clock."""

    def __init__(self, delay: float, jitter: float, loss: float, seed: int = 1) -> None:
        self.delay, self.jitter, self.loss, self.rng = delay, jitter, loss, random.Random(seed)
        self.queue: list = []
        self.n = 0

    def send(self, now: float, data: bytes, reliable: bool = False) -> None:
        if not reliable and self.rng.random() < self.loss:
            return
        self.n += 1
        heapq.heappush(self.queue, (now + self.delay + self.rng.random() * self.jitter, self.n, data))

    def due(self, now: float) -> list[bytes]:
        out = []
        while self.queue and self.queue[0][0] <= now:
            out.append(heapq.heappop(self.queue)[2])
        return out


def play(delay: float, jitter: float, loss: float, seconds: float, verifier: bool = False, preset: str = "blackout"):
    """A host and a remote pilot; optionally a trusted verifier that hears both and corrects the host."""
    cfg = config(preset)
    host, remote = MatchServer(cfg), MatchClient(cfg, 1)
    judge = MatchServer(cfg) if verifier else None
    up, down, up_judge, judge_down = (Wire(delay, jitter, loss, s) for s in range(4))
    host_next = 0.0
    client_next = 0.0
    gaps, errors = [], []
    now = 0.0
    while now < seconds and host.world.result is None:
        now += 1 / 240
        for data in up.due(now):
            host.receive(1, *wire.check_inputs(wire.decode(data)))
        for data in down.due(now):
            remote.on_snapshot(wire.decode(data), now)
        if judge is not None:
            for data in up_judge.due(now):
                judge.receive(1, *wire.check_inputs(wire.decode(data)))
            for data in judge_down.due(now):
                errors.append(host.adopt(*read_checkpoint(wire.decode(data))))
        if now >= host_next:
            host_next += DT
            mine = bots.pilot(host.world, 0)
            host.receive(0, host.tick + 1, [mine])
            if judge is not None:
                judge.receive(0, host.tick + 1, [mine])
            host.step()
            if host.tick % 2 == 0:
                down.send(now, host.snapshot(1))
            if judge is not None:
                while judge.tick < host.tick - 12:  # the input deadline
                    judge.step()
                    if judge.tick % 60 == 0:
                        judge_down.send(now, judge.checkpoint(), reliable=True)
        if now >= client_next:
            buttons, aim = bots.pilot(host.world, 1)
            data = remote.step(buttons, aim, now)
            client_next += remote.interval
            if data:
                up.send(now, data)
                if judge is not None:
                    up_judge.send(now, data)
            if remote.snaps and now > 2:
                view = remote.view(now)
                ship = host.world.ships[1]
                if host.world.ships[1].state == 0:
                    gaps.append(abs(view.me.x - ship.x) + abs(view.me.y - ship.y))
    return host, remote, judge, gaps, errors


@pytest.mark.parametrize("delay, jitter, loss", [(0.0, 0.0, 0.0), (0.04, 0.01, 0.0), (0.09, 0.03, 0.05), (0.15, 0.04, 0.12)])
def test_a_remote_pilot_plays_smoothly_through_a_bad_network(delay, jitter, loss):
    host, remote, _, gaps, _ = play(delay, jitter, loss, 14)
    assert remote.latest > 300
    book = host.books[1]
    assert book.missed < 14 * 30 * (0.02 + loss * 0.5) + 25, (book.missed, book.late)
    # What the pilot sees of their own ship leads the host by about one trip, so it is ahead by speed x delay and little more.
    assert sum(gaps) / len(gaps) < 25 + 700 * (delay * 2 + jitter + 0.12)


def test_the_first_input_for_a_tick_stands_and_far_ones_are_refused():
    server = MatchServer(config())
    server.receive(1, 1, [(RIGHT, 0)])
    server.receive(1, 1, [(0, 99)])
    assert server.books[1].take(1) == (RIGHT, 0)
    server.receive(1, 500, [(RIGHT, 0)])
    assert server.books[1].refused == 1 and 500 not in server.books[1].known


def test_a_verifier_corrects_a_host_that_missed_inputs():
    host, _, judge, _, errors = play(0.06, 0.02, 0.10, 16, verifier=True)
    assert judge is not None and len(errors) >= 6
    replay = make_world("blackout", 5, judge.world.roster)
    replay.load(judge.world.dump())
    assert max(errors[2:]) < 160  # it never strays far, and each checkpoint puts it right


def test_adopting_a_checkpoint_replays_to_the_same_place():
    a, b = MatchServer(config()), MatchServer(config())
    for tick in range(1, 200):
        for slot in (0, 1):
            item = bots.pilot(a.world, slot)
            a.receive(slot, tick, [item])
            if not (slot == 1 and 90 < tick < 100):  # b never hears these in time
                b.receive(slot, tick, [item])
        a.step()
        b.step()
        if tick == 120:
            saved = read_checkpoint(wire.decode(a.checkpoint()))
    assert a.world.digest() != b.world.digest()
    assert b.adopt(*saved) > 1
    assert a.world.digest() == b.world.digest() and b.corrections == 1


@pytest.mark.parametrize("preset, n", [("blackout", 4), ("heist", 4)])
def test_snapshots_fit_a_datagram_and_read_back(preset, n):
    world = make_world(preset, 3, MatchServer(config(preset, n)).roster)
    largest = 0
    for _ in range(2400):
        world.step({i: (bots.pilot(world, i, True)[0] | 32, i * 9000) for i in range(n)})
        if world.result:
            break
        data = encode_snapshot(world, 0, 3)
        largest = max(largest, len(data))
        snap = decode_snapshot(data)
        me = world.ships[0]
        assert abs(snap.ships[0].x - me.x) < 0.06 and snap.tick == world.tick
    assert 200 < largest <= wire.MAX_TRANSIENT - 40


def test_a_hidden_ship_is_not_in_the_snapshot():
    world = make_world("heist", 3, MatchServer(config("heist", 4)).roster)
    world.step({})
    snap = decode_snapshot(encode_snapshot(world, 0, 0))
    assert set(snap.ships) == {0, 2}  # the other side is across the field


@pytest.mark.parametrize("data", [b"", b"\xff" * 20, wire.msgpack.packb([99, 1]), wire.msgpack.packb([1, -1, 5, [0, 0]]),
                                  wire.msgpack.packb({"a": 1}), "text", b"\x91\x01", b"\x00" * 60000])
def test_malformed_frames_are_refused(data):
    with pytest.raises(wire.ProtocolError):
        wire.decode(data)


@pytest.mark.parametrize("body", [[0, [0, 0]], [5, []], [5, [0]], [5, [1 << 12, 0]], [5, [0, 65536]], [5, [0, -1]],
                                  [5, [True, 0]], [5, [0.5, 0]], ["5", [0, 0]], [5, [0, 0] * 13], [5]])
def test_bad_inputs_are_refused(body):
    with pytest.raises(wire.ProtocolError):
        wire.check_inputs([wire.INPUT, 1, *body])


def test_messages_from_an_old_host_are_dropped():
    cfg = config()
    host, client = MatchServer(cfg), MatchClient(cfg, 1)
    for _ in range(4):
        host.step()
    client.on_snapshot(wire.decode(host.snapshot(1)), 0.0)
    assert client.latest == 4
    client.new_generation(2)
    host.step()
    client.on_snapshot(wire.decode(host.snapshot(1)), 0.1)
    assert client.stale == 1 and client.latest == 0
