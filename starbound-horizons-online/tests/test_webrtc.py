"""Real data channels between two real peers on this machine: direct, and forced through a real coturn."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import shutil
import subprocess
import time

import pytest

from starbound_online.client.peers import PeerError, PeerLink, leaks
from starbound_online.protocol import wire

SECRET = "webrtc-test-only"


async def link_up(ice: list[dict], relay_only: bool) -> tuple[PeerLink, PeerLink, list, list[str]]:
    got: list = []
    opened = {0: asyncio.Event(), 1: asyncio.Event()}
    a = PeerLink(1, ice, relay_only, lambda s, d: got.append(("a", d)), lambda s: opened[0].set(), lambda s: None)
    b = PeerLink(0, ice, relay_only, lambda s, d: got.append(("b", d)), lambda s: opened[1].set(), lambda s: None)
    offer = await a.offer()
    answer = await b.answer(offer)
    await a.accept(answer)
    await asyncio.wait_for(asyncio.gather(*(e.wait() for e in opened.values())), 20)
    return a, b, got, [offer["sdp"], answer["sdp"]]


async def exchange(a: PeerLink, b: PeerLink, got: list) -> None:
    a.send(wire.encode(wire.EVENTS, 1, 5, [["hi"]]))
    b.send(wire.encode_inputs(1, 1, [(1, 0)]))
    for _ in range(100):
        if len(got) == 2:
            break
        await asyncio.sleep(0.02)
    assert {who: wire.decode(d)[0] for who, d in got} == {"b": wire.EVENTS, "a": wire.INPUT}


async def test_a_direct_link():
    a, b, got, _ = await link_up([], False)
    try:
        await exchange(a, b, got)
        assert a.kind == b.kind == "direct"
        assert a.reliable.ordered and not a.transient.ordered and a.transient.maxRetransmits == 0
    finally:
        await asyncio.gather(a.close(), b.close())


@pytest.mark.skipif(shutil.which("turnserver") is None, reason="coturn isn't installed")
async def test_a_relay_only_link_gives_no_address_away(tmp_path):
    port = 13478
    turn = subprocess.Popen([  # noqa: ASYNC220
        "turnserver", "-n", "--log-file=stdout", f"--listening-port={port}", "--listening-ip=127.0.0.1", "--relay-ip=127.0.0.1",
                             "--allow-loopback-peers", "--use-auth-secret", f"--static-auth-secret={SECRET}", "--realm=t", "--no-tls", "--no-dtls",
                             "--no-cli", "--min-port=63000", "--max-port=63099", f"--pidfile={tmp_path / 'pid'}", f"--userdb={tmp_path / 'db'}"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def ice(until: float) -> list[dict]:
        name = f"{int(until)}:x"
        password = base64.b64encode(hmac.new(SECRET.encode(), name.encode(), hashlib.sha1).digest()).decode()
        return [{"urls": [f"turn:127.0.0.1:{port}?transport=udp"], "username": name, "credential": password}]

    try:
        await asyncio.sleep(1)
        a, b, got, texts = await link_up(ice(time.time() + 60), True)
        try:
            await exchange(a, b, got)
            assert a.kind == b.kind == "relay"
            for sdp in texts:
                lines = [x for x in sdp.splitlines() if x.startswith("a=candidate")]
                assert lines and all(" typ relay" in x for x in lines) and not leaks(sdp)
        finally:
            await asyncio.gather(a.close(), b.close())
        with pytest.raises((PeerError, TimeoutError, ConnectionError, Exception)):  # noqa: B017 (yesterday's credentials open nothing)
            await link_up(ice(time.time() - 60), True)
    finally:
        turn.terminate()
        turn.wait()


async def test_relay_only_without_a_relay_refuses_to_start():
    with pytest.raises(PeerError):
        PeerLink(0, [], True, lambda *_: None, lambda *_: None, lambda *_: None)
