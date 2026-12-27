"""The real thing: backend, workers, mail catcher and TURN relay as separate processes, and scripted pilots as others, on this
machine's network. Real WebRTC, real PostgreSQL, real SIGKILLs. (Everything is local: it says nothing about real internet lines.)
"""

from __future__ import annotations

import asyncio
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator

import pytest

from devtools.stack import ROOT, Stack
from starbound_online.client import autopilot
from starbound_online.client.core import Core
from starbound_online.client.headless import read_code
from starbound_online.client.store import Store

PASSWORD = "correct horse battery"
relay = pytest.mark.skipif(shutil.which("turnserver") is None, reason="coturn isn't installed")
FAST = {"SHO_WIDEN_SECONDS": "2", "SHO_FILL_SECONDS": "2", "SHO_READY_SECONDS": "10", "SHO_REJOIN_SECONDS": "12"}


@pytest.fixture(scope="module")
def stack(database: str, tmp_path_factory: pytest.TempPathFactory, worker_id: str) -> Iterator[Stack]:
    """One whole service for this file. Placement takes a single game here, so a ranked test can reach the boards."""
    folder = tmp_path_factory.mktemp("stack")
    rules = folder / "progression.toml"
    rules.write_text((ROOT / "config" / "progression.toml").read_text().replace("placements = 5", "placements = 1"))
    n = int(os.environ.get("SHO_TEST_PORTS", worker_id[2:] if worker_id.startswith("gw") else 0))
    s = Stack(folder, database, base=9200 + n * 100, extra={**FAST, "SHO_PROGRESSION_FILE": str(rules)})
    try:
        yield s.start()
    finally:
        s.stop()


@pytest.fixture(scope="module", autouse=True)
def data(tmp_path_factory: pytest.TempPathFactory) -> None:
    os.environ["SHO_DATA_DIR"] = str(tmp_path_factory.mktemp("clients"))


class Bot:
    """A scripted pilot in a process of its own."""

    count = 0

    def __init__(self, stack: Stack, *args: str) -> None:
        Bot.count += 1
        self.email = f"bot{Bot.count}-{os.getpid()}@test.example"
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "starbound_online.client.headless", "--server", stack.url, "--mail", f"http://127.0.0.1:{stack.mail_http}",
             "--email", self.email, "--password", PASSWORD, "--register", "--callsign", f"Bot {Bot.count} {os.getpid()}", "--profile", f"bot{Bot.count}",
             "--timeout", "100", *args], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        self.lines: list[dict] = []
        self.raw: list[str] = []
        self.inbox: queue.Queue = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        assert self.proc.stdout
        for line in self.proc.stdout:
            self.raw.append(line)
            try:
                self.inbox.put(json.loads(line))
            except ValueError:
                pass

    def wait(self, want: Callable[[dict], bool], seconds: float = 60) -> dict:
        for line in self.lines:
            if want(line):
                return line
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            try:
                line = self.inbox.get(timeout=0.2)
            except queue.Empty:
                if self.proc.poll() is not None and self.inbox.empty():
                    break
                continue
            self.lines.append(line)
            if want(line):
                return line
        raise AssertionError(f"{self.email} never got there; it said:\n{''.join(self.raw)[-3000:]}")

    def event(self, name: str, seconds: float = 60, **fields: object) -> dict:
        return self.wait(lambda m: m.get("event") == name and all(m.get(k) == v for k, v in fields.items()), seconds)

    def stop(self) -> None:
        if self.proc.poll() is None:
            self.proc.kill()
        self.proc.wait()


@pytest.fixture
def bots(stack: Stack) -> Iterator[Callable[..., Bot]]:
    made: list[Bot] = []

    def make(*args: str) -> Bot:
        made.append(Bot(stack, *args))
        return made[-1]

    yield make
    for b in made:
        b.stop()


async def player(stack: Stack, name: str, email: str | None = None) -> Core:
    """A client in this process, signed in with a pilot. With ``email``: another device of an account that exists."""
    core = Core(Store(name, use_keyring=False), stack.url)
    core.on_match = autopilot.take_over
    await core.open()
    if email:
        await core.login(email, PASSWORD, name)
    else:
        address = f"{name}-{os.getpid()}@test.example"
        await core.register(address, PASSWORD, name)
        await core.verify(await asyncio.to_thread(read_code, f"http://127.0.0.1:{stack.mail_http}", address))
        await core.create_pilot(f"{name[:9]} {os.getpid()}")
    await core.choose_pilot(core.pilots[0]["id"])
    await until(lambda: core.online)
    return core


async def until(ready: Callable[[], object], seconds: float = 60) -> None:
    end = time.monotonic() + seconds
    while not ready():
        assert time.monotonic() < end, "waited too long"
        await asyncio.sleep(0.05)


async def play_out(*cores: Core, seconds: float = 90) -> None:
    async def one(core: Core) -> None:
        await until(lambda: core.match and core.match.phase in ("over", "failed"), seconds)
        assert core.match.phase == "over", core.match.note
        if core.match.verified:
            await until(lambda: core.receipt, 25)

    async def readies() -> None:
        while True:
            for core in cores:
                if core.ready and not core.ready["answered"]:
                    await core.answer_ready(True)
            await asyncio.sleep(0.05)

    task = asyncio.create_task(readies())
    try:
        await asyncio.gather(*(one(c) for c in cores))
    finally:
        task.cancel()


@pytest.mark.xdist_group("coop")
async def test_two_pilots_rescue_a_pod_and_keep_what_they_earned(stack):
    """Milestones 1 and 2: separate accounts, a crew, a real peer session, one receipt each, a fitted unlock, a second device. The
    backend is killed while they fly, and comes back before the result does."""
    a, b = await player(stack, "alpha"), await player(stack, "beta")
    try:
        assert a.pings["local-a"] < 40 < a.pings["sim-b"]  # measured, and the pretend distance shows
        party = await a.http.post("/party", {"character_id": a.pilot_id})
        await b.http.post("/party/join", {"character_id": b.pilot_id, "code": party["code"]})
        await a.join_queue("blackout", fill=False)
        flight = asyncio.create_task(play_out(a, b))
        await until(lambda: a.match and b.match and a.match.phase == b.match.phase == "playing" and b.match.client.latest > 60)
        assert {a.match.hosting, b.match.hosting} == {True, False}
        guest = b if a.match.hosting else a
        assert guest.match.connection == "direct" and guest.match.verified  # friends who chose each other
        await asyncio.to_thread(stack.kill, "backend")
        await asyncio.sleep(1)
        await asyncio.to_thread(stack.start_backend)
        await flight
        assert a.receipt["match"] == b.receipt["match"] and a.receipt["verified"] and a.receipt["score"][0] >= 1
        again = await a.http.get(f"/matches/{a.receipt['match']}/receipt")
        assert again["xp"] == a.receipt["xp"] and a.receipt["next_unlock"]
        await a.refresh_pilot()
        assert a.pilot["xp"] == a.receipt["xp"] > 0
        assert guest.match.client.largest_correction < 120
        # spend it, fit it, and look from another device
        made = await a.act("craft", recipe="tug")
        tug = next(i["id"] for i in made["items"] if i["module"] == "tug")
        await a.act("equip", ship_id=made["ships"][0]["id"], slot="engine", item_id=tug)
        a.edit_save(lambda d: d["tutorials"].update(blackout=True))
        await until(lambda: a.sync == "saved" and a.save["revision"] == 1)
        tablet = await player(stack, "tablet", f"alpha-{os.getpid()}@test.example")
        try:
            assert tablet.pilot == a.pilot and tablet.pilot["ships"][0]["slots"]["engine"]["module"] == "tug"
            assert tablet.save["data"]["tutorials"] == {"blackout": True}
            await until(lambda: a.superseded)  # one device plays at a time
        finally:
            await tablet.close()
        career = await b.http.get(f"/pilots/{b.pilot_id}/career")
        assert career["pve"]["runs"] == 1 and career["season"]["games"] == 0
    finally:
        await a.close()
        await b.close()


@relay
@pytest.mark.xdist_group("heist")
def test_four_strangers_play_through_a_relay_and_survive_the_hosts_death(stack, bots):
    """Milestone 3: four processes, relays only, the host killed mid-match, and a result from the worker all the same."""
    four = [bots("--preset", "heist") for _ in range(4)]
    playing = [b.event("match", phase="playing") for b in four]
    host = next(b for b, line in zip(four, playing, strict=True) if line["hosting"])
    guests = [b for b in four if b is not host]
    for g in guests:
        assert g.wait(lambda m: m.get("connection") in ("through a relay", "direct"))["connection"] == "through a relay"
    time.sleep(3)
    host.proc.kill()
    back = [g.wait(lambda m: m.get("phase") == "playing" and m["generation"] == 2, 25) for g in guests]
    assert [line["hosting"] for line in back].count(True) == 1
    results = [g.event("result", 90) for g in guests]
    receipts = [r["receipt"] for r in results]
    assert len({r["match"] for r in receipts}) == 1 and all(r["verified"] and r["xp"] > 0 for r in receipts)
    assert all(r["migrations"] == 1 for r in results)
    log = "".join((stack.folder / f"{name}.log").read_text() for name in ("backend", "worker-local-a"))
    assert "host changed" in log
    for secret in ("candidate:", "a=ice", "fingerprint", "eyJ", PASSWORD, "@test.example"):
        assert secret not in log, secret


@pytest.mark.xdist_group("ranked")
def test_ranked_reaches_the_boards_and_practice_does_not(stack, bots):
    """Milestone 4: four pilots on the worker's own simulation; then the same boards after a practice match."""
    four = [bots("--preset", "ranked", "--country", "IS") for _ in range(4)]
    for b in four:
        line = b.event("match", phase="playing")
        assert line["dedicated"] and line["connection"] == "dedicated server" and not line["hosting"]
    results = [b.event("result", 95)["receipt"] for b in four]
    assert all(r["rating"]["placed"] for r in results) and len({r["match"] for r in results}) == 1
    if results[0]["outcome"] == "win":
        assert {r["rating"]["after"] > 1200 for r in results} == {True, False}

    async def look() -> None:
        c = await player(stack, "watcher")
        try:
            board = await c.http.get("/boards/ranked")
            names = {b.event("signed_in")["callsign"] for b in four}
            assert names <= {r["callsign"] for r in board["rows"]}
            one, two = bots("--lobby", "heist_1v1"), None
            two = bots("--join", one.event("party")["code"])
            assert not (await asyncio.to_thread(one.event, "result", 95))["receipt"]
            assert (await asyncio.to_thread(two.event, "result", 20))["result"]["outcome"] in ("win", "draw")
            assert (await c.http.get("/boards/ranked"))["rows"] == board["rows"]
        finally:
            await c.close()

    asyncio.run(look())


@pytest.mark.xdist_group("ranked")
async def test_a_broken_line_to_a_ranked_match_mends(stack, bots):
    """The worker keeps the seat, and a new connection with a new ticket takes it up again."""
    three = [bots("--preset", "ranked") for _ in range(3)]
    me = await player(stack, "mender")
    try:
        await me.join_queue("ranked")
        flight = asyncio.create_task(play_out(me))
        await until(lambda: me.match and me.match.phase == "playing" and me.match.client.latest > 90)
        phases = []
        await me.match.worker.close()
        await me.socket.close()  # and the live connection with it
        before = me.match.client.latest
        for _ in range(100):
            phases.append(me.match.phase)
            if me.match.client.latest > before + 60:
                break
            await asyncio.sleep(0.1)
        assert me.match.client.latest > before + 60, phases
        await flight
        assert me.receipt["rating"] and not me.receipt["left_early"]
    finally:
        await me.close()
    for b in three:
        b.event("result", 30)


@pytest.mark.xdist_group("coop")
async def test_a_solo_route_is_verified_too(stack):
    a = await player(stack, "solo")
    try:
        await a.join_queue("blackout_solo")
        await play_out(a)
        assert a.receipt["verified"] and a.receipt["outcome"] == "success"
    finally:
        await a.close()


@pytest.mark.xdist_group("coop")
async def test_an_outdated_game_is_told_so(stack):
    from starbound_online.client.api import ApiError
    core = Core(Store("old", use_keyring=False), stack.url, build="sho-0.0.1")
    with pytest.raises(ApiError, match="Update"):
        await core.open()
    await core.close()


@pytest.mark.xdist_group("coop")
async def test_play_goes_on_as_practice_without_a_worker(stack):
    """With no worker to check it, a match still runs, says it is practice, and leaves nothing behind."""
    await asyncio.to_thread(stack.kill, "worker-local-a")
    await asyncio.sleep(1)
    a, b = await player(stack, "prac1"), await player(stack, "prac2")
    try:
        party = await a.http.post("/party", {"character_id": a.pilot_id})
        await b.http.post("/party/join", {"character_id": b.pilot_id, "code": party["code"]})
        await a.join_queue("blackout", fill=False)
        await play_out(a, b)
        assert not a.match.verified and a.match.result["outcome"] == "success" and a.receipt is None
        await a.refresh_pilot()
        assert a.pilot["xp"] == 0
    finally:
        await a.close()
        await b.close()
        await asyncio.to_thread(stack.start_worker, "local-a", stack.base + 1)


