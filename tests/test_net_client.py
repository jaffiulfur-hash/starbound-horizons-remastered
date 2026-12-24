"""The game's multiplayer client (net.client, net.session) against the real dedicated server, on 127.0.0.1."""

from __future__ import annotations

import asyncio
import math
import threading
import time
from pathlib import Path

import pytest

from starbound_remastered.net import protocol
from starbound_remastered.net.client import AddressError, is_local, parse_address
from starbound_remastered.net.session import Session, ship_state
from starbound_remastered.sim.snapshot import capture_world, restore_world
from starbound_remastered.sim.world import SpaceWorld
from starbound_server.accounts import HashParams
from starbound_server.config import ServerConfig
from starbound_server.server import GameServer

SEED = 515151
PASSWORD = "nebula-runner"


class ServerThread:
    """The asyncio server running in a thread of its own, like a separate program would."""

    def __init__(self, tmp_path: Path) -> None:
        cfg = ServerConfig(data_dir=tmp_path, seed=SEED, host="127.0.0.1", port=0, name="Test Server",
                           motd="Fly safe", hash_params=HashParams(n=2 ** 4, r=1, p=1, pbkdf2_iterations=1000),
                           state_hz=30.0)
        self.server = GameServer(cfg)
        self.loop = asyncio.new_event_loop()
        self.port = 0
        ready = threading.Event()

        def run() -> None:
            asyncio.set_event_loop(self.loop)
            self.port = self.loop.run_until_complete(self.server.start())
            ready.set()
            self.loop.run_forever()

        self.thread = threading.Thread(target=run, daemon=True)
        self.thread.start()
        assert ready.wait(5)

    def stop(self) -> None:
        asyncio.run_coroutine_threadsafe(self.server.stop(), self.loop).result(5)
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join(5)


@pytest.fixture
def server(tmp_path):
    s = ServerThread(tmp_path)
    yield s
    s.stop()


def wait(sessions, condition, timeout: float = 5.0) -> None:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        for s in sessions:
            s.tick()
        if condition():
            return
        time.sleep(0.01)
    raise AssertionError("timed out")


def connect(server: ServerThread, name: str, register: bool = True, password: str = PASSWORD) -> Session:
    s = Session(f"127.0.0.1:{server.port}", "127.0.0.1", server.port).start()
    wait([s], lambda: s.phase == "login" or s.closed)
    assert s.server["seed"] == SEED and s.server["server"] == "Test Server"
    s.login(name, password, register=register)
    wait([s], lambda: s.online or s.phase == "login" and bool(s.error) or s.closed)
    return s


def test_addresses():
    assert parse_address("example.org") == ("example.org", protocol.DEFAULT_PORT)
    assert parse_address("10.0.0.5:5000") == ("10.0.0.5", 5000)
    assert parse_address("[::1]:7000") == ("::1", 7000)
    assert parse_address("::1") == ("::1", protocol.DEFAULT_PORT)
    for bad in ("", "host:0", "host:99999", "host:abc", "[::1"):
        with pytest.raises(AddressError):
            parse_address(bad)
    assert is_local("127.0.0.1") and is_local("192.168.1.20") and is_local("localhost")
    assert not is_local("8.8.8.8") and not is_local("example.org")


def test_register_login_and_save_roundtrip(server):
    a = connect(server, "Vega")
    assert a.online and a.me_name == "Vega" and a.save is None and a.seed == SEED
    assert any("Fly safe" in line.text for line in a.chat)
    world = SpaceWorld(seed=a.seed, galaxy_index=a.galaxy)
    world.credits = 4321
    assert a.upload_save(capture_world(world))
    wait([a], lambda: not a.save_pending)
    a.close()
    # Wrong password: back to the login step with the reason, the connection stays usable.
    b = connect(server, "Vega", register=False, password="not-the-password")
    assert b.phase == "login" and b.error
    b.error = ""
    b.login("Vega", PASSWORD)
    wait([b], lambda: b.online or b.closed)
    assert b.online and b.save is not None
    assert restore_world(b.save).credits == 4321
    b.close()


def test_name_taken_is_reported(server):
    connect(server, "Altair").close()
    s = connect(server, "altair")  # names are case-insensitive
    assert not s.online and s.phase == "login" and s.error
    s.close()


def test_pilots_see_each_other_and_chat(server):
    a, b = connect(server, "Deneb"), connect(server, "Rigel")
    wa, wb = SpaceWorld(seed=SEED), SpaceWorld(seed=SEED)
    wb.ship.pos.update(wa.ship.pos.x + 120, wa.ship.pos.y)
    from starbound_remastered.net.session import world_locator

    a.locate = world_locator(wa)  # Deneb sees Rigel in its own local frame
    a.state_source = lambda: ship_state(wa, place="home")
    b.state_source = lambda: ship_state(wb)
    both = [a, b]
    wait(both, lambda: b.me_id in a.pilots and a.me_id in b.pilots)
    seen = a.pilots[b.me_id]
    wait(both, lambda: math.hypot(seen.x - wb.ship.pos.x, seen.y - wb.ship.pos.y) < 2.0)
    assert seen.name == "Rigel" and not seen.fleet
    assert b.pilots[a.me_id].place == "home"
    # Chat: plain text to everyone, /w whispers, unknown commands print the help.
    b.say("hello there")
    wait(both, lambda: any(line.text == "hello there" and line.sender == "Rigel" for line in a.chat))
    a.say("/w Rigel psst")
    wait(both, lambda: any(line.channel == "whisper" and line.text == "psst" for line in b.chat))
    a.say("/nonsense")
    assert a.chat[-1].system and "/invite" in a.chat[-1].text
    # Fleets: invite, accept, fleet chat, leave.
    a.say("/invite Rigel")
    wait(both, lambda: "Deneb" in b.invites)
    b.say("/accept")
    wait(both, lambda: sorted(a.fleet_members) == ["Deneb", "Rigel"] == sorted(b.fleet_members))
    assert a.fleet_leader == "Deneb"
    wait(both, lambda: a.pilots[b.me_id].fleet)
    b.say("/f on my way")
    wait(both, lambda: any(line.channel == "fleet" and line.text == "on my way" for line in a.chat))
    b.say("/leave")
    wait(both, lambda: not a.in_fleet and not b.in_fleet)
    # Leaving the server.
    b.close()
    wait([a], lambda: b.me_id not in a.roster and b.me_id not in a.pilots)
    a.close()


def test_server_shutdown_closes_the_session(server):
    a = connect(server, "Sirius")
    asyncio.run_coroutine_threadsafe(server.server.stop(), server.loop).result(5)
    wait([a], lambda: a.closed)
    assert a.error
    assert any(e.kind == "error" for e in a.drain_events())


def test_refused_connection_reports_why(tmp_path):
    import socket

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    s = Session(f"127.0.0.1:{port}", "127.0.0.1", port).start()
    wait([s], lambda: s.closed)
    assert "refused" in s.error


def test_game_flow_against_the_server(server, tmp_path):
    """The real screens: Multiplayer -> flight (saves go to the server, never the local slots) ->
    the server goes away -> Connection lost."""
    from starbound_remastered.core.app import App
    from starbound_remastered.core.config import Config
    from starbound_remastered.scenes.flight import FlightScene
    from starbound_remastered.scenes.multiplayer import ConnectionLostScene, MultiplayerScene
    from starbound_remastered.scenes.pause import PauseScene
    from starbound_remastered.scenes.title import TitleScene

    app = App(Config(), tmp_path / "game", sound=False, headless=True, legacy_dir=tmp_path / "legacy")
    app.init()
    try:
        app.start(TitleScene(app))
        mp = MultiplayerScene(app)
        app.scenes.push(mp)
        app.scenes.apply_pending()
        mp.server.set(f"127.0.0.1:{server.port}")
        mp.pilot.set("Capella")
        mp.password.set(PASSWORD)
        mp.submit(register=True)
        end = time.monotonic() + 5
        while not isinstance(app.scenes.top, FlightScene) and time.monotonic() < end:
            app.frame(1 / 60)
            time.sleep(0.005)
        game = app.scenes.top
        assert isinstance(game, FlightScene) and game.multiplayer and app.net is not None and app.net.online
        assert app.config.network.pilot == "Capella"
        assert PASSWORD not in str(app.config.to_dict())  # the password is never stored
        # The new pilot's flight was stored on the server; the local save slots stay untouched.
        wait([app.net], lambda: not app.net.save_pending)
        assert game.autosave()
        assert app.saves.latest() is None
        # The pause menu talks about the server, not the local slots.
        app.scenes.push(PauseScene(app, game))
        app.scenes.apply_pending()
        keys = [item.key for item in app.scenes.top.menu.items]
        assert "save" in keys and "load" not in keys and "who" in keys
        app.scenes.pop()
        app.scenes.apply_pending()
        # The server stops: the flight offers to reconnect and still never writes a local save.
        asyncio.run_coroutine_threadsafe(server.server.stop(), server.loop).result(5)
        end = time.monotonic() + 5
        while not isinstance(app.scenes.top, ConnectionLostScene) and time.monotonic() < end:
            app.frame(1 / 60)
            time.sleep(0.005)
        assert isinstance(app.scenes.top, ConnectionLostScene) and app.net is None
        game.on_quit()
        assert app.saves.latest() is None
    finally:
        app.shutdown()


@pytest.mark.skipif(__import__("shutil").which("openssl") is None, reason="needs openssl")
def test_tls_with_a_self_signed_certificate(tmp_path):
    import subprocess

    cert, key = tmp_path / "cert.pem", tmp_path / "key.pem"
    subprocess.run(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "2", "-subj", "/CN=test",
                    "-addext", "subjectAltName=IP:127.0.0.1", "-keyout", str(key), "-out", str(cert)],
                   check=True, capture_output=True)
    s = ServerThread.__new__(ServerThread)
    cfg = ServerConfig(data_dir=tmp_path / "srv", seed=SEED, host="127.0.0.1", port=0, tls_cert=cert, tls_key=key,
                       hash_params=HashParams(n=2 ** 4, r=1, p=1, pbkdf2_iterations=1000))
    s.server = GameServer(cfg)
    s.loop = asyncio.new_event_loop()
    ready = threading.Event()

    def run() -> None:
        asyncio.set_event_loop(s.loop)
        s.port = s.loop.run_until_complete(s.server.start())
        ready.set()
        s.loop.run_forever()

    s.thread = threading.Thread(target=run, daemon=True)
    s.thread.start()
    assert ready.wait(5)
    try:
        trusted = Session("tls", "127.0.0.1", s.port, tls=True, ca_file=str(cert)).start()
        wait([trusted], lambda: trusted.phase == "login" or trusted.closed)
        assert trusted.phase == "login"
        trusted.login("Mira", PASSWORD, register=True)
        wait([trusted], lambda: trusted.online or trusted.closed)
        assert trusted.online
        trusted.close()
        untrusted = Session("tls", "127.0.0.1", s.port, tls=True).start()
        wait([untrusted], lambda: untrusted.closed)
        assert "not trusted" in untrusted.error
        plain = Session("plain", "127.0.0.1", s.port, tls=False).start()
        wait([plain], lambda: plain.closed, timeout=12)
    finally:
        s.stop()
