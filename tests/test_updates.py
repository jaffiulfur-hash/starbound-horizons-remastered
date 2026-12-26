"""The private update server and the game's updater, over real local connections."""

from __future__ import annotations

import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pygame
import pytest

from conftest import key_event
from starbound_remastered.core.app import App
from starbound_remastered.core.config import Config
from starbound_remastered.net import updates
from starbound_remastered.net.updates import UpdateError, Updater, fetch_latest, parse_link, version_key
from starbound_server.updates import UpdateServer, load_key, make_link

KEY = "k" * 32
NEW = b"the new game" * 50_000


def put(folder: Path, version: str, data: bytes = NEW, kind: str = "update") -> Path:
    path = folder / f"StarboundHorizonsRemastered-{version}-windows-{kind}.exe"
    path.write_bytes(data)
    return path


@pytest.fixture
def host(tmp_path):  # type: ignore[no-untyped-def]
    folder = tmp_path / "host"
    folder.mkdir()
    server = UpdateServer("127.0.0.1", 0, folder, KEY)
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
    server.link = make_link("127.0.0.1", server.server_address[1], KEY)
    server.folder = folder
    yield server
    server.shutdown()
    server.server_close()


def wait(updater: Updater) -> str:
    end = time.monotonic() + 20
    while updater.busy and time.monotonic() < end:
        time.sleep(0.01)
    return updater.state


def test_versions_compare_as_numbers() -> None:
    assert version_key("1.10") > version_key("1.9.9") and version_key("1.10.0") == version_key("1.10")


@pytest.mark.parametrize("link", ["", "hello", "ftp://a/#" + KEY, "http://a:1/", "http://a:1/#short", "file:///x#" + KEY,
                                  "http://a:99999/#" + KEY])
def test_bad_links(link: str) -> None:
    with pytest.raises(UpdateError):
        parse_link(link)


def test_links() -> None:
    assert parse_link(make_link("10.0.0.5", 47611, KEY)) == ("http://10.0.0.5:47611", KEY)
    assert make_link("::1", 5, KEY).startswith("http://[::1]:5/#")
    assert make_link("play.example.org:80", 5, KEY).startswith("http://play.example.org:80/#")
    assert parse_link(make_link("https://example.org/game/", 5, KEY)) == ("https://example.org/game", KEY)


def test_the_newest_installer_is_offered_with_its_notes(host) -> None:  # type: ignore[no-untyped-def]
    with pytest.raises(UpdateError, match="no version"):
        fetch_latest(host.link)
    put(host.folder, "1.9.0")
    put(host.folder, "1.10.0", b"everything", "setup")
    new = put(host.folder, "1.10.0")
    new.with_suffix(".txt").write_text("Faster rocks", encoding="utf-8")
    (host.folder / "other.exe").write_bytes(b"x")
    release = fetch_latest(host.link)
    assert (release.version, release.file, release.size, release.notes) == ("1.10.0", new.name, len(NEW), "Faster rocks")
    new.write_bytes(b"replaced")
    assert fetch_latest(host.link).sha256 != release.sha256


def test_download(host, tmp_path) -> None:  # type: ignore[no-untyped-def]
    new = put(host.folder, "2.0.0")
    u = Updater(tmp_path / "updates", "1.0.0")
    u.folder.mkdir()
    old = put(u.folder, "0.9.0")
    keep = u.folder / "mine.txt"
    keep.write_text("x")
    u.check(host.link)
    assert wait(u) == "available" and u.available
    u.download()
    assert wait(u) == "ready" and u.installer.read_bytes() == NEW and u.installer.name == new.name
    assert not old.exists() and keep.exists() and not list(u.folder.glob("*.part"))


@pytest.mark.parametrize("current", ["2.0.0", "2.0.1"])
def test_nothing_newer(host, tmp_path, current) -> None:  # type: ignore[no-untyped-def]
    put(host.folder, "2.0.0")
    u = Updater(tmp_path, current)
    u.check(host.link)
    assert wait(u) == "current" and not u.available


def test_only_the_link_gets_in(host) -> None:  # type: ignore[no-untyped-def]
    new = put(host.folder, "2.0.0")
    with pytest.raises(UpdateError, match="doesn't accept"):
        fetch_latest(host.link.replace(KEY, "x" * 32))
    base = f"http://127.0.0.1:{host.server_address[1]}"
    for path in ("/latest", "/files/" + new.name, "/key.txt", "/"):
        with pytest.raises(urllib.error.HTTPError) as error:
            urllib.request.urlopen(base + path, timeout=5)
        assert error.value.code == 401


def test_only_the_installer_is_served(host) -> None:  # type: ignore[no-untyped-def]
    put(host.folder, "2.0.0")
    old = put(host.folder, "1.0.0")
    load_key(host.folder)
    for path in ("/files/key.txt", "/key.txt", "/files/../key.txt", "/files/" + old.name):
        with pytest.raises(UpdateError, match="no version"):
            updates._open(host.link, path)


def test_an_old_request_is_refused(host, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    put(host.folder, "2.0.0")
    now = time.time()
    monkeypatch.setattr(updates.time, "time", lambda: now - 2 * updates.CLOCK_WINDOW if threading.current_thread()
                        is threading.main_thread() else now)
    with pytest.raises(UpdateError, match="clock"):
        fetch_latest(host.link)


def test_a_forged_answer_is_refused(host, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    put(host.folder, "2.0.0")
    monkeypatch.setattr("starbound_server.updates.sign_reply", lambda key, nonce, body: updates.sign_reply(key, "old", body))
    with pytest.raises(UpdateError, match="isn't from the server"):
        fetch_latest(host.link)


def test_a_changed_file_is_not_kept(host, tmp_path) -> None:  # type: ignore[no-untyped-def]
    new = put(host.folder, "2.0.0")
    u = Updater(tmp_path / "updates", "1.0.0")
    u.check(host.link)
    wait(u)
    new.write_bytes(NEW[:-1] + b"!")
    u.download()
    assert wait(u) == "failed" and "changed" in u.error and not list(u.folder.iterdir())


def test_a_server_that_is_off(host, tmp_path) -> None:  # type: ignore[no-untyped-def]
    u = Updater(tmp_path, "1.0.0")
    u.check("http://127.0.0.1:1/#" + KEY)
    assert wait(u) == "failed" and "reached" in u.error


def test_a_forgotten_check_changes_nothing(host, tmp_path) -> None:  # type: ignore[no-untyped-def]
    put(host.folder, "2.0.0")
    u = Updater(tmp_path, "1.0.0")
    u.check(host.link)
    u.cancel()
    time.sleep(0.2)
    assert u.state == "idle" and u.release is None


def test_the_installer_starts_in_a_clean_environment(tmp_path, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    u = Updater(tmp_path, "1.0.0")
    with pytest.raises(UpdateError):
        u.start_installer()
    u.release, u.state, u.can_install = updates.Release("2.0.0", "a.exe", 1, ""), "ready", True
    monkeypatch.setenv("_PYI_ARCHIVE_FILE", "old")
    calls = []
    monkeypatch.setattr(subprocess, "Popen", lambda args, **kw: calls.append((args, kw)))
    u.start_installer()
    (args, kw), = calls
    assert args == [str(tmp_path / "a.exe"), "/SILENT", "/NORESTART", "/relaunch=1"]
    assert "_PYI_ARCHIVE_FILE" not in kw["env"] and "PATH" in kw["env"]


def test_the_key_stays_until_a_new_one_is_asked_for(tmp_path) -> None:  # type: ignore[no-untyped-def]
    key = load_key(tmp_path)
    assert len(key) >= 32 and load_key(tmp_path) == key and load_key(tmp_path, new=True) != key


def test_the_command(tmp_path) -> None:  # type: ignore[no-untyped-def]
    p = subprocess.Popen([sys.executable, "-m", "starbound_server.updates", "--folder", str(tmp_path / "u"), "--host",
                          "127.0.0.1", "--port", "0"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    try:
        lines = [p.stdout.readline() for _ in range(5)]
    finally:
        p.kill()
        p.communicate()
    assert "http://127.0.0.1:0/#" + (tmp_path / "u" / "key.txt").read_text().strip() in "".join(lines)


# The screens --------------------------------------------------------------------------------------------------
@pytest.fixture
def app(tmp_path):  # type: ignore[no-untyped-def]
    a = App(Config(), tmp_path / "data", sound=False, headless=True, legacy_dir=tmp_path / "legacy")
    a.init()
    yield a
    a.audio.shutdown()


def test_from_the_link_to_the_installer(app, host, monkeypatch) -> None:  # type: ignore[no-untyped-def]
    from starbound_remastered.scenes.title import TitleScene
    from starbound_remastered.scenes.updates import UpdatesScene

    put(host.folder, "99.0.0")
    app.updates.can_install = True
    title = TitleScene(app)
    app.start(title)
    assert title.menu.items[0].key == "continue"
    scene = UpdatesScene(app)
    app.scenes.push(scene)
    app.scenes.apply_pending()
    app.handle_event(pygame.event.Event(pygame.TEXTINPUT, text=host.link))
    app.handle_event(key_event(pygame.K_RETURN))
    assert app.config.network.update_link == host.link
    assert wait(app.updates) == "available"
    scene.update(0.01)
    scene.menu.select_key("go")
    app.scenes.handle_action("ui_confirm")
    assert wait(app.updates) == "ready"
    scene.update(0.01)
    started = []
    monkeypatch.setattr(app.updates, "start_installer", lambda: started.append(True))
    app.running = True
    app.scenes.handle_action("ui_confirm")
    assert started and not app.running
    app.scenes.handle_action("ui_back")
    app.scenes.apply_pending()
    app.scenes.update(0.01)
    assert title.menu.items[0].key == "update"


def test_a_flight_is_not_interrupted(app) -> None:  # type: ignore[no-untyped-def]
    from starbound_remastered.scenes.updates import UpdatesScene

    app.updates.release, app.updates.state = updates.Release("99.0.0", "a.exe", 1, ""), "ready"
    app.updates.can_install = True
    scene = UpdatesScene(app, in_game=True)
    assert not next(i for i in scene.menu.items if i.key == "go").is_enabled


def test_an_emptied_link_turns_checking_off(app) -> None:  # type: ignore[no-untyped-def]
    from starbound_remastered.scenes.updates import UpdatesScene

    app.config.network.update_link = "http://127.0.0.1:1/#" + KEY
    scene = UpdatesScene(app)
    scene.field.clear()
    scene.back()
    assert app.config.network.update_link == ""
