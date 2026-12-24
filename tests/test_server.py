"""The dedicated multiplayer server, driven over real sockets on 127.0.0.1."""

from __future__ import annotations

import argparse
import asyncio
import json
import shutil
import sqlite3
import ssl
import subprocess
from pathlib import Path

import pytest

from starbound_remastered.net import protocol
from starbound_server.accounts import HashParams, LoginThrottle, hash_password, verify_password
from starbound_server.cli import load_settings
from starbound_server.config import ServerConfig
from starbound_server.server import GameServer

SEED = 424242
FAST_HASH = HashParams(n=2 ** 4, r=1, p=1, pbkdf2_iterations=1000)
PASSWORD = "correct horse"


def make_config(tmp_path: Path, **overrides) -> ServerConfig:
    values = dict(data_dir=tmp_path, seed=SEED, host="127.0.0.1", port=0, hash_params=FAST_HASH, state_hz=40.0)
    values.update(overrides)
    return ServerConfig(**values)


class Client:
    def __init__(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        self.reader, self.writer = reader, writer

    @classmethod
    async def open(cls, port: int, hello: bool = True, **kw) -> "Client":
        reader, writer = await asyncio.open_connection("127.0.0.1", port, limit=protocol.MAX_LINE, **kw)
        client = cls(reader, writer)
        if hello:
            await client.send({"t": "hello", "version": protocol.PROTOCOL_VERSION})
            assert (await client.recv("hello"))["seed"] == SEED
        return client

    async def send(self, message: dict) -> None:
        self.writer.write(protocol.encode(message))
        await self.writer.drain()

    async def recv(self, *kinds: str, timeout: float = 3.0) -> dict:
        """The next message of one of ``kinds`` (anything else is skipped); any type if none given."""
        async def read() -> dict:
            while True:
                line = await self.reader.readline()
                if not line:
                    raise EOFError("connection closed")
                message = protocol.decode(line)
                if not kinds or message["t"] in kinds:
                    return message
        return await asyncio.wait_for(read(), timeout)

    async def closed(self, timeout: float = 3.0) -> bool:
        async def drain() -> bool:
            while await self.reader.readline():
                pass
            return True
        return await asyncio.wait_for(drain(), timeout)

    async def join(self, name: str, register: bool = True, password: str = PASSWORD) -> dict:
        await self.send({"t": "register" if register else "login", "name": name, "password": password})
        return await self.recv("welcome", "error")

    async def state(self, x: float, y: float, sx: int = 0, sy: int = 0, **extra) -> None:
        await self.send({"t": "state", "x": x, "y": y, "vx": 1.0, "vy": 0.0, "a": 0.5, "sx": sx, "sy": sy,
                         "flags": ["thrust"], **extra})

    def close(self) -> None:
        self.writer.close()


def serve(tmp_path: Path, body, **overrides) -> None:
    async def main() -> None:
        server = GameServer(make_config(tmp_path, **overrides))
        port = await server.start()
        try:
            await body(server, port)
        finally:
            await server.stop()
    asyncio.run(main())


# Handshake and accounts ---------------------------------------------------------------------------------------
def test_version_mismatch_is_refused(tmp_path):
    async def body(server, port):
        client = await Client.open(port, hello=False)
        await client.send({"t": "hello", "version": protocol.PROTOCOL_VERSION + 1})
        reply = await client.recv()
        assert reply["code"] == "bad_version" and reply["fatal"]
        assert await client.closed()
    serve(tmp_path, body)


def test_messages_before_hello_or_login(tmp_path):
    async def body(server, port):
        client = await Client.open(port)
        await client.state(0, 0)
        assert (await client.recv("error"))["code"] == "not_logged_in"
        other = await Client.open(port, hello=False)
        await other.send({"t": "login", "name": "Nova", "password": PASSWORD})
        assert (await other.recv())["code"] == "bad_message"
        assert await other.closed()
    serve(tmp_path, body)


def test_register_validation_and_welcome(tmp_path):
    async def body(server, port):
        client = await Client.open(port)
        assert (await client.join("x!"))["code"] == "bad_name"
        assert (await client.join("Nova", password="short"))["code"] == "weak_password"
        welcome = await client.join("Nova")
        assert welcome["t"] == "welcome"
        assert welcome["name"] == "Nova" and welcome["seed"] == SEED and welcome["galaxy"] == 0
        assert welcome["save"] is None and welcome["players"] == [] and isinstance(welcome["id"], int)

        other = await Client.open(port)
        assert (await other.join("nova"))["code"] == "name_taken"       # names ignore case
        welcome2 = await other.join("Vega")
        assert welcome2["players"] == [{"id": welcome["id"], "name": "Nova"}]
        joined = await client.recv("joined")
        assert joined == {"t": "joined", "id": welcome2["id"], "name": "Vega"}

        other.close()
        left = await client.recv("left")
        assert left["name"] == "Vega"
    serve(tmp_path, body)


def test_login_and_throttling(tmp_path):
    async def body(server, port):
        first = await Client.open(port)
        assert (await first.join("Nova"))["t"] == "welcome"
        await first.send({"t": "bye"})
        assert await first.closed()

        client = await Client.open(port)
        assert (await client.join("Nova", register=False, password="wrong password"))["code"] == "bad_login"
        assert (await client.join("Ghost", register=False))["code"] == "bad_login"     # unknown name
        assert (await client.join("Nova", register=False, password="wrong again"))["code"] == "bad_login"
        # Two failures for Nova: locked, even with the right password.
        reply = await client.join("Nova", register=False)
        assert reply["code"] == "throttled" and not reply["fatal"]
        await asyncio.sleep(0.25)
        welcome = await client.join("NOVA", register=False)                  # any case signs in
        assert welcome["t"] == "welcome" and welcome["name"] == "Nova"
    serve(tmp_path, body, name_fail_limit=2, ip_fail_limit=50, throttle_base=0.2)


def test_passwords_are_hashed(tmp_path):
    async def body(server, port):
        client = await Client.open(port)
        await client.join("Nova")
    serve(tmp_path, body)
    db = sqlite3.connect(tmp_path / "accounts.sqlite3")
    row = db.execute("SELECT name, algo, salt, hash FROM players").fetchone()
    db.close()
    assert row[0] == "Nova"
    assert PASSWORD.encode() not in bytes(row[2]) + bytes(row[3]) and PASSWORD not in row[1]
    assert len(bytes(row[2])) == 32 and verify_password(PASSWORD, row[1], bytes(row[2]), bytes(row[3]))
    assert not verify_password("correct horsE", row[1], bytes(row[2]), bytes(row[3]))


def test_hash_defaults_are_strong():
    algo, salt, digest = hash_password("a password", HashParams(n=2 ** 4, r=1, p=1))
    assert algo.startswith(("scrypt$", "pbkdf2_sha256$")) and len(salt) == 32 and len(digest) == 32
    params = HashParams()
    assert (params.n, params.r, params.p, params.pbkdf2_iterations) == (2 ** 14, 8, 1, 600_000)


def test_throttle_backoff_grows():
    now = [0.0]
    throttle = LoginThrottle(name_limit=3, ip_limit=100, base=10.0, cap=25.0, clock=lambda: now[0])
    for _ in range(2):
        throttle.fail("1.2.3.4", "nova")
    assert throttle.blocked("1.2.3.4", "Nova") == 0
    throttle.fail("1.2.3.4", "nova")
    assert throttle.blocked("9.9.9.9", "NOVA") == pytest.approx(10.0)    # per name, from any address
    now[0] = 11.0
    assert throttle.blocked("1.2.3.4", "nova") == 0
    throttle.fail("1.2.3.4", "nova")
    assert throttle.blocked("1.2.3.4", "nova") == pytest.approx(20.0)
    throttle.fail("1.2.3.4", "nova")
    assert throttle.blocked("1.2.3.4", "nova") == pytest.approx(25.0)    # capped
    throttle.success("1.2.3.4", "nova")
    assert throttle.blocked("1.2.3.4", "nova") == 0
    throttle.registrations_per_hour = 2
    assert throttle.allow_register("5.5.5.5") and throttle.allow_register("5.5.5.5")
    assert not throttle.allow_register("5.5.5.5")


def test_duplicate_login_kicks_the_old_session(tmp_path):
    async def body(server, port):
        old = await Client.open(port)
        await old.join("Nova")
        watcher = await Client.open(port)
        await watcher.join("Vega")
        new = await Client.open(port)
        welcome = await new.join("Nova", register=False)
        assert welcome["t"] == "welcome"
        kicked = await old.recv("error")
        assert kicked["code"] == "duplicate_login" and kicked["fatal"]
        assert await old.closed()
        assert (await watcher.recv("left"))["name"] == "Nova"
        assert (await watcher.recv("joined"))["id"] == welcome["id"]
        assert list(server.pilots) == ["vega", "nova"] or set(server.pilots) == {"vega", "nova"}
    serve(tmp_path, body)


def test_server_full(tmp_path):
    async def body(server, port):
        a = await Client.open(port)
        assert (await a.join("Nova"))["t"] == "welcome"
        b = await Client.open(port)
        reply = await b.join("Vega")
        assert reply["code"] == "server_full" and reply["fatal"]
        assert await b.closed()
    serve(tmp_path, body, max_players=1)


# Play ---------------------------------------------------------------------------------------------------------
def test_state_relay_respects_interest_range(tmp_path):
    async def body(server, port):
        a, b, c = await Client.open(port), await Client.open(port), await Client.open(port)
        wa, wb, wc = await a.join("Alpha"), await b.join("Bravo"), await c.join("Charlie")
        await a.state(100.0, 50.0, sx=0, sy=0)
        await b.state(9000.0, 7000.0, sx=2, sy=-1, beam=[9010.0, 7000.0], place="Belt")
        await c.state(30000.0, 0.0, sx=5, sy=0)

        async def ships_for(client, want):
            for _ in range(50):
                states = await client.recv("states")
                if len(states["ships"]) == want:
                    return states["ships"]
            raise AssertionError("no states with the expected ships")

        seen_by_a = await ships_for(a, 1)
        assert seen_by_a[0]["id"] == wb["id"] and seen_by_a[0]["name"] == "Bravo"
        assert seen_by_a[0]["x"] == 9000.0 and seen_by_a[0]["beam"] == [9010.0, 7000.0]
        assert seen_by_a[0]["place"] == "Belt" and seen_by_a[0]["fleet"] is False
        assert {s["id"] for s in await ships_for(b, 1)} == {wa["id"]}
        assert await ships_for(c, 0) == []                                   # 3+ sectors from both
        # Another galaxy at the same coordinates is out of sight too.
        await c.state(100.0, 50.0, sx=0, sy=0, galaxy=3)
        await asyncio.sleep(0.1)
        assert await ships_for(c, 0) == []
        assert all(s["id"] != wc["id"] for s in (await a.recv("states"))["ships"])
    serve(tmp_path, body)


def test_bad_state_closes_the_connection(tmp_path):
    async def body(server, port):
        client = await Client.open(port)
        await client.join("Nova")
        await client.send({"t": "state", "x": "far", "y": 0})
        assert (await client.recv("error"))["code"] == "bad_message"
        assert await client.closed()
    serve(tmp_path, body)


def test_chat_channels(tmp_path):
    async def body(server, port):
        a, b, c = await Client.open(port), await Client.open(port), await Client.open(port)
        await a.join("Alpha"), await b.join("Bravo"), await c.join("Charlie")
        await a.state(0.0, 0.0)
        await b.state(1000.0, 0.0)
        await c.state(5.0e9, 0.0, sx=8)  # five million km: out of local chat range
        await asyncio.sleep(0.1)

        await a.send({"t": "chat", "channel": "all", "text": "  hello\x07 everyone  ", "from": "Spoof"})
        for client in (a, b, c):
            msg = await client.recv("chat")
            assert msg == {"t": "chat", "channel": "all", "from": "Alpha", "text": "hello everyone"}

        await a.send({"t": "chat", "channel": "local", "text": "anyone near?"})
        assert (await a.recv("chat"))["channel"] == "local"
        assert (await b.recv("chat"))["text"] == "anyone near?"

        await c.send({"t": "chat", "channel": "whisper", "to": "alpha", "text": "psst"})
        whisper = {"t": "chat", "channel": "whisper", "from": "Charlie", "to": "Alpha", "text": "psst"}
        assert await a.recv("chat") == whisper and await c.recv("chat") == whisper
        await c.send({"t": "chat", "channel": "whisper", "to": "Nobody", "text": "hi"})
        assert (await c.recv("error"))["code"] == "no_such_pilot"

        await b.send({"t": "chat", "channel": "fleet", "text": "fleet?"})
        assert (await b.recv("error"))["code"] == "not_in_fleet"
        # Charlie never heard the local line: the next chat Charlie gets is this one.
        await b.send({"t": "chat", "channel": "all", "text": "marker"})
        assert (await c.recv("chat"))["text"] == "marker"
    serve(tmp_path, body)


def test_chat_rate_limit(tmp_path):
    async def body(server, port):
        client = await Client.open(port)
        await client.join("Nova")
        for i in range(3):
            await client.send({"t": "chat", "channel": "all", "text": f"spam {i}"})
        assert (await client.recv("chat"))["text"] == "spam 0"
        assert (await client.recv("chat"))["text"] == "spam 1"
        reply = await client.recv("error", "chat")
        assert reply["t"] == "error" and reply["code"] == "rate_limited" and not reply["fatal"]
    serve(tmp_path, body, chat_burst=2, chat_rate=0.01)


def test_fleets(tmp_path):
    async def body(server, port):
        a, b, c = await Client.open(port), await Client.open(port), await Client.open(port)
        await a.join("Alpha"), await b.join("Bravo"), await c.join("Charlie")

        await b.send({"t": "fleet_accept", "from": "Alpha"})
        assert (await b.recv("error"))["code"] == "fleet_refused"          # no invitation yet
        await a.send({"t": "fleet_invite", "name": "bravo"})
        assert await b.recv("fleet_invite") == {"t": "fleet_invite", "from": "Alpha"}
        await b.send({"t": "fleet_accept", "from": "Alpha"})
        fleet = {"t": "fleet", "leader": "Alpha", "members": ["Alpha", "Bravo"]}
        assert await a.recv("fleet") == fleet and await b.recv("fleet") == fleet

        await b.send({"t": "fleet_invite", "name": "Charlie"})
        assert (await b.recv("error"))["code"] == "fleet_refused"          # only the leader invites
        await a.send({"t": "fleet_invite", "name": "Charlie"})
        await c.recv("fleet_invite")
        await c.send({"t": "fleet_accept", "from": "Alpha"})
        fleet3 = {"t": "fleet", "leader": "Alpha", "members": ["Alpha", "Bravo", "Charlie"]}
        for client in (a, b, c):
            assert await client.recv("fleet") == fleet3

        await a.state(0.0, 0.0), await b.state(10.0, 0.0), await c.state(20.0, 0.0)
        for _ in range(50):
            ships = (await a.recv("states"))["ships"]
            if len(ships) == 2:
                break
        assert all(s["fleet"] for s in ships)

        await c.send({"t": "chat", "channel": "fleet", "text": "form up"})
        for client in (a, b, c):
            assert (await client.recv("chat"))["text"] == "form up"

        await a.send({"t": "fleet_leave"})                                  # the leader leaves
        assert await a.recv("fleet") == {"t": "fleet", "leader": None, "members": []}
        handed = {"t": "fleet", "leader": "Bravo", "members": ["Bravo", "Charlie"]}
        assert await b.recv("fleet") == handed and await c.recv("fleet") == handed

        c.close()                                                           # down to one: dissolved
        assert await b.recv("fleet") == {"t": "fleet", "leader": None, "members": []}
        await b.send({"t": "fleet_leave"})
        assert (await b.recv("error"))["code"] == "not_in_fleet"
    serve(tmp_path, body)


def test_fleet_invitation_expires(tmp_path):
    async def body(server, port):
        a, b = await Client.open(port), await Client.open(port)
        await a.join("Alpha"), await b.join("Bravo")
        await a.send({"t": "fleet_invite", "name": "Bravo"})
        await b.recv("fleet_invite")
        await asyncio.sleep(0.15)
        await b.send({"t": "fleet_accept", "from": "Alpha"})
        assert (await b.recv("error"))["code"] == "fleet_refused"
    serve(tmp_path, body, invite_seconds=0.1)


def test_save_and_restore(tmp_path):
    save = {"seed": SEED, "galaxy": 1, "elapsed": 12.5, "ship": {"credits": 900, "cargo": {"ore": 4}}}

    async def body(server, port):
        client = await Client.open(port)
        await client.join("Nova")
        await client.send({"t": "save", "data": {**save, "seed": SEED + 1}})
        assert (await client.recv("error"))["code"] == "bad_save"
        await client.send({"t": "save", "data": "nope"})
        assert (await client.recv("error"))["code"] == "bad_save"
        await client.send({"t": "save", "data": {**save, "blob": "x" * (protocol.MAX_SAVE + 1)}})
        assert (await client.recv("error"))["code"] == "save_too_big"
        await client.send({"t": "save", "data": save})
        assert await client.recv("saved") == {"t": "saved"}
        await client.send({"t": "bye"})
        assert await client.closed()

        again = await Client.open(port)
        welcome = await again.join("Nova", register=False)
        assert welcome["save"] == save
    serve(tmp_path, body)

    async def restart(server, port):                                        # survives a restart
        client = await Client.open(port)
        assert (await client.join("Nova", register=False))["save"] == save
    serve(tmp_path, restart)


def test_ping_and_idle_timeout(tmp_path):
    async def body(server, port):
        client = await Client.open(port)
        await client.join("Nova")
        await client.send({"t": "ping", "n": 7})
        assert await client.recv("pong") == {"t": "pong", "n": 7}
        reply = await client.recv("error", timeout=2.0)
        assert reply["code"] == "timeout" and reply["fatal"]
        assert await client.closed()
        assert not server.pilots
    serve(tmp_path, body, idle_timeout=0.3)


def test_oversize_line_closes_the_connection(tmp_path):
    async def body(server, port):
        client = await Client.open(port)
        client.writer.write(b'{"t":"chat","text":"' + b"x" * 100_000 + b'"}\n')
        await client.writer.drain()
        reply = await client.recv()
        assert reply["code"] == "too_big"
        assert await client.closed()
    serve(tmp_path, body, max_line=64 * 1024)


def test_shutdown_tells_pilots(tmp_path):
    async def main():
        server = GameServer(make_config(tmp_path))
        port = await server.start()
        client = await Client.open(port)
        await client.join("Nova")
        await server.stop()
        reply = await client.recv("error")
        assert reply["code"] == "shutdown" and reply["fatal"]
        assert await client.closed()
    asyncio.run(main())


@pytest.mark.skipif(shutil.which("openssl") is None, reason="needs the openssl command")
def test_tls(tmp_path):
    cert, key = tmp_path / "cert.pem", tmp_path / "key.pem"
    subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "1", "-subj",
                    "/CN=localhost", "-keyout", str(key), "-out", str(cert)], check=True, capture_output=True)
    context = ssl.create_default_context(cafile=str(cert))
    context.check_hostname = False

    async def body(server, port):
        client = await Client.open(port, ssl=context)
        assert (await client.join("Nova"))["t"] == "welcome"
    serve(tmp_path, body, tls_cert=cert, tls_key=key)


# Command line -------------------------------------------------------------------------------------------------
def _args(tmp_path, **kw):
    values = dict(data_dir=tmp_path, seed=None, galaxy=None, name=None, motd=None, max_players=None,
                  tls_cert=None, tls_key=None, host="0.0.0.0", port=protocol.DEFAULT_PORT)
    values.update(kw)
    return argparse.Namespace(**values)


def test_seed_is_kept_in_the_data_dir(tmp_path):
    first = load_settings(_args(tmp_path, seed=777, name="Home"))
    assert first.seed == 777 and first.name == "Home"
    second = load_settings(_args(tmp_path))
    assert second.seed == 777 and second.name == "Home"
    assert json.loads((tmp_path / "server.json").read_text())["seed"] == 777
    with pytest.raises(SystemExit):
        load_settings(_args(tmp_path, seed=778))
    fresh = load_settings(_args(tmp_path / "other"))
    assert 0 <= fresh.seed < 2 ** 31
