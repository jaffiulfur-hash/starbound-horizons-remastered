"""Two pilots behind restrictive home routers, with the kernel's own NAT: each in a network namespace of its own, behind a router
namespace that gives every connection a random outside port (symmetric NAT) and lets nothing in that wasn't asked for.

A simulated network, but real packets, a real firewall, a real coturn and the game's own peer code. Needs root and iproute2.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import shutil
import subprocess
import sys
import time

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "linux" or os.geteuid() != 0 or not all(shutil.which(x) for x in ("ip", "iptables", "turnserver")),
                                reason="needs root, iproute2, iptables and coturn")
SECRET = "nat-test-only"
PEER = '''
import asyncio, json, sys
from starbound_online.client.peers import PeerLink
from starbound_online.protocol import wire
async def line():
    return json.loads(await asyncio.get_running_loop().run_in_executor(None, sys.stdin.readline))
def say(x): print(json.dumps(x), flush=True)
async def main():
    setup = await line(); up, got = asyncio.Event(), asyncio.Queue()
    link = PeerLink(1, setup["ice"], setup["relay_only"], lambda s, d: got.put_nowait(d), lambda s: up.set(), lambda s: None)
    if setup["offers"]:
        say(await link.offer()); await link.accept(await line())
    else:
        say(await link.answer(await line()))
    try:
        await asyncio.wait_for(up.wait(), 25)
    except TimeoutError:
        say({"up": False}); return
    link.send(wire.encode(wire.EVENTS, 1, 5, [["hello"]]))
    say({"up": wire.decode(await asyncio.wait_for(got.get(), 10))[0] == wire.EVENTS, "kind": link.kind, "relay": link.answered})
    await asyncio.sleep(0.5); await link.close()
asyncio.run(main())
'''


def sh(command: str) -> None:
    subprocess.run(command, shell=True, check=True, capture_output=True, text=True)


@pytest.fixture
def world(tmp_path):
    """net (10.99.0.1, the relay) - two routers (10.99.0.11/.12) - a pilot behind each, both at 192.168.7.2."""
    tag = f"sho{os.getpid() % 10000}"
    names = [f"{tag}{x}" for x in ("net", "r1", "r2", "p1", "p2")]
    turn = None
    try:
        for n in names:
            sh(f"ip netns add {n} && ip -n {n} link set lo up")
        net = names[0]
        sh(f"ip -n {net} link add br0 type bridge && ip -n {net} addr add 10.99.0.1/24 dev br0 && ip -n {net} link set br0 up")
        # A way out for everything else, as any real server has: without one, a packet for a pilot's inside address is an error to coturn.
        sh(f"ip -n {net} link add out type veth peer name far && ip -n {net} link set far up && ip -n {net} link set out up && ip -n {net} addr add 10.98.0.1/24 dev out && ip -n {net} route add default via 10.98.0.2")
        for i in (1, 2):
            router, pilot = names[i], names[i + 2]
            sh(f"ip -n {net} link add v{i} type veth peer name wan netns {router} && ip -n {net} link set v{i} master br0 up")
            sh(f"ip -n {router} addr add 10.99.0.1{i}/24 dev wan && ip -n {router} link set wan up")
            sh(f"ip -n {router} link add lan type veth peer name eth0 netns {pilot} && ip -n {router} addr add 192.168.7.1/24 dev lan && ip -n {router} link set lan up")
            sh(f"ip -n {pilot} addr add 192.168.7.2/24 dev eth0 && ip -n {pilot} link set eth0 up && ip -n {pilot} route add default via 192.168.7.1")
            x = f"ip netns exec {router}"
            sh(f"{x} sysctl -qw net.ipv4.ip_forward=1 && {x} iptables -P FORWARD DROP && {x} iptables -A FORWARD -i lan -o wan -j ACCEPT && "
               f"{x} iptables -A FORWARD -m conntrack --ctstate ESTABLISHED,RELATED -j ACCEPT && {x} iptables -t nat -A POSTROUTING -o wan -j MASQUERADE --random-fully")
        turn = subprocess.Popen(["ip", "netns", "exec", net, "turnserver", "-n", "--log-file=stdout", "--listening-port=3478", "--listening-ip=10.99.0.1",
                                 "--relay-ip=10.99.0.1", "--use-auth-secret", f"--static-auth-secret={SECRET}", "--realm=t", "--no-tls", "--no-dtls", "--no-cli",
                                 f"--pidfile={tmp_path / 'pid'}", f"--userdb={tmp_path / 'db'}"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        time.sleep(1)
        yield names
    finally:
        if turn:
            turn.terminate()
            turn.wait()
        for n in names:
            subprocess.run(["ip", "netns", "del", n], capture_output=True)


def meet(names: list[str], relay_only: bool, relays: bool = True) -> list[dict]:
    user = f"{int(time.time()) + 600}:t"
    ice = [{"urls": ["stun:10.99.0.1:3478"]}]
    if relays:
        ice.append({"urls": ["turn:10.99.0.1:3478?transport=udp", "turn:10.99.0.1:3478?transport=tcp"], "username": user,
                    "credential": base64.b64encode(hmac.new(SECRET.encode(), user.encode(), hashlib.sha1).digest()).decode()})
    peers = [subprocess.Popen(["ip", "netns", "exec", n, sys.executable, "-c", PEER], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                              env={**os.environ, "PYTHONPATH": os.getcwd()}) for n in names[3:]]
    try:
        def tell(p: subprocess.Popen, x: dict) -> None:
            p.stdin.write(json.dumps(x) + "\n")  # type: ignore[union-attr]
            p.stdin.flush()  # type: ignore[union-attr]

        for p, offers in zip(peers, (True, False), strict=True):
            tell(p, {"ice": ice, "relay_only": relay_only, "offers": offers})
        tell(peers[1], json.loads(peers[0].stdout.readline()))  # type: ignore[union-attr]
        tell(peers[0], json.loads(peers[1].stdout.readline()))  # type: ignore[union-attr]
        return [json.loads(p.stdout.readline()) for p in peers]  # type: ignore[union-attr]
    finally:
        for p in peers:
            p.kill()
            p.wait()


def test_two_symmetric_nats_meet_through_the_relay_and_only_there(world):
    assert [r["up"] for r in meet(world, False, relays=False)] == [False, False]  # so the firewall really is restrictive
    assert [(r["up"], r["kind"]) for r in meet(world, False)] == [(True, "relay")] * 2


def test_a_network_that_blocks_udp_uses_the_relay_over_tcp(world):
    for router in world[1:3]:
        sh(f"ip netns exec {router} iptables -I FORWARD -p udp -j DROP")
    out = meet(world, True)
    assert [(r["up"], r["kind"]) for r in out] == [(True, "relay")] * 2
    assert all("tcp" in r["relay"][0] for r in out)
