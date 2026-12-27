"""The game without its screens: signing in, pilots, the live connection, queues and matches.

The desktop client, the headless pilots and the tests all drive this same object. It lives on one asyncio loop; ``state`` is
replaced, never half-changed, so the drawing thread can read it freely.
"""

from __future__ import annotations

import asyncio
import copy
import json
import time
from collections import deque
from collections.abc import Callable
from typing import Any

import httpx
import websockets

from .. import BUILD
from ..content import STARTER_LOADOUT
from ..protocol.wire import PROTOCOL_VERSION
from ..simulation.presets import make_world
from ..simulation.world import PilotSpec
from .api import Api, ApiError, Offline
from .session import MatchSession
from .store import Store

SAVE_SCHEMA = 1
EMPTY_SAVE: dict = {"preferences": {"palette": "deep", "hud_scale": 1.0, "aim_line": True, "tips": True}, "tutorials": {}, "loadouts": []}


def merge_saves(mine: dict, base: dict, theirs: dict) -> dict:
    """Join two devices' changes: whatever this one changed since ``base`` wins; the rest is the other's. A tutorial once done
    stays done."""
    out = copy.deepcopy(theirs)
    out.setdefault("preferences", {})
    for name, value in mine.get("preferences", {}).items():
        if value != base.get("preferences", {}).get(name):
            out["preferences"][name] = value
    out["tutorials"] = {**theirs.get("tutorials", {}), **{k: v for k, v in mine.get("tutorials", {}).items() if v}}
    if mine.get("loadouts") != base.get("loadouts"):
        names = {x["name"] for x in mine.get("loadouts", [])}
        removed = {x["name"] for x in base.get("loadouts", [])} - names
        out["loadouts"] = (mine.get("loadouts", []) + [x for x in theirs.get("loadouts", []) if x["name"] not in names | removed])[:6]
    return out


def measure_cpu() -> float:
    """Milliseconds this machine takes over one simulated tick (it decides who hosts)."""
    world = make_world("blackout", 1, [PilotSpec(i, 0, "x", "kestrel", dict(STARTER_LOADOUT)) for i in range(4)])
    start = time.perf_counter()
    for _ in range(60):
        world.step({i: (0b100001, i * 9000) for i in range(4)})
    return (time.perf_counter() - start) / 60 * 1000


class Core:
    def __init__(self, store: Store, server: str | None = None, build: str = BUILD) -> None:
        self.store = store
        self.server = server or store.settings["server"]
        self.build = build
        self.api: Api | None = None
        self.account: dict | None = None
        self.pilots: list[dict] = []
        self.pilot_id: str | None = None
        self.party: dict | None = None
        self.queue: dict | None = None
        self.widen: dict | None = None
        self.capacity_note = ""
        self.ready: dict | None = None
        self.match: MatchSession | None = None
        self.receipt: dict | None = None
        self.closed_note = ""
        self.friends: dict = {"friends": [], "incoming": [], "outgoing": [], "blocked": []}
        self.invites: list[dict] = []
        self.geo: dict = {"countries": [], "regions": []}
        self.pings: dict[str, float] = {}
        self.save: dict = {"revision": 0, "data": copy.deepcopy(EMPTY_SAVE)}
        self.sync = "saved"  # saved, pending, failed
        self.sync_note = ""
        self.online = False
        self.superseded = False
        self.notices: deque[tuple[str, str]] = deque(maxlen=20)  # (kind, text) for the screens to show
        self.socket: websockets.ClientConnection | None = None
        self.live_task: asyncio.Task | None = None
        self.tasks: set[asyncio.Task] = set()
        self.signals: dict[str, list[dict]] = {}
        self.cpu = 1.0
        self.on_match: Callable[[MatchSession], None] | None = None  # tests put a scripted pilot in here
        self.relay_ok = True

    # --- small things ---
    def spawn(self, coroutine: Any) -> asyncio.Task:
        task = asyncio.create_task(coroutine)
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)
        return task

    def say(self, text: str, kind: str = "info") -> None:
        self.notices.append((kind, text))

    @property
    def pilot(self) -> dict | None:
        return next((p for p in self.pilots if p["id"] == self.pilot_id), None)

    def update_pilot(self, pilot: dict) -> dict:
        self.pilots = [pilot if p["id"] == pilot["id"] else p for p in self.pilots]
        return pilot

    # --- getting in ---
    async def open(self) -> dict:
        """Reach the server and check the versions agree."""
        if self.api is not None:
            await self.api.close()
        server = self.server
        self.api = Api(server, lambda token: self.store.keep_refresh(server, token))
        meta = await self.api.call("GET", "/meta", auth=False)
        if meta["build"] != self.build or meta["protocol"] != PROTOCOL_VERSION:
            raise ApiError("version", f"This game is {self.build}; the servers run {meta['build']}. Update to play online.")
        return meta

    @property
    def http(self) -> Api:
        assert self.api is not None, "open() first"
        return self.api

    async def restore(self) -> bool:
        """Sign in again with what the system's credential store kept."""
        token = self.store.refresh_token(self.server)
        if not token:
            return False
        self.http.refresh = token
        try:
            self.account = await self.http.renew()
        except ApiError as error:
            if isinstance(error, Offline):
                raise
            return False
        await self.arrive()
        return True

    async def register(self, email: str, password: str, device: str = "") -> None:
        await self.http.call("POST", "/auth/register", {"email": email, "password": password, "device": device}, auth=False)
        await self.login(email, password, device)

    async def login(self, email: str, password: str, device: str = "") -> None:
        self.account = self.http.signed_in(await self.http.call("POST", "/auth/login", {"email": email, "password": password, "device": device},
                                                                auth=False))
        await self.arrive()

    async def verify(self, code: str) -> None:
        await self.http.post("/auth/verify", {"code": code})
        self.account = await self.http.get("/auth/me")

    async def arrive(self) -> None:
        """Signed in: fetch what the screens need, and open the live connection."""
        self.pilots = await self.http.get("/pilots")
        self.geo = await self.http.get("/countries")
        self.superseded = False
        self.cpu = await asyncio.to_thread(measure_cpu)
        if self.live_task is None or self.live_task.done():
            self.live_task = asyncio.create_task(self.live())
        await self.probe()

    async def logout(self) -> None:
        try:
            await self.http.post("/auth/logout")
        except ApiError:
            pass
        await self.hang_up()
        self.http.forget()
        self.account, self.pilots, self.pilot_id, self.party, self.queue = None, [], None, None, None

    async def hang_up(self) -> None:
        if self.match is not None:
            await self.match.stop()
            self.match = None
        if self.live_task is not None:
            self.live_task.cancel()
            await asyncio.gather(self.live_task, return_exceptions=True)
            self.live_task = None
        self.online = False

    async def close(self) -> None:
        await self.hang_up()
        for task in list(self.tasks):
            task.cancel()
        if self.api is not None:
            await self.api.close()

    # --- pilots ---
    async def create_pilot(self, callsign: str) -> dict:
        pilot = await self.http.post("/pilots", {"callsign": callsign})
        self.pilots = [*self.pilots, pilot]
        return pilot

    async def choose_pilot(self, pilot_id: str) -> None:
        self.pilot_id = pilot_id
        await self.load_save()

    async def act(self, what: str, **body: Any) -> dict:
        """Something that changes the pilot (equip, craft, salvage, skill, paint, ship, ranked-loadout)."""
        return self.update_pilot(await self.http.post(f"/pilots/{self.pilot_id}/{what}", body))

    async def refresh_pilot(self) -> None:
        if self.pilot_id:
            self.update_pilot(await self.http.get(f"/pilots/{self.pilot_id}"))

    async def set_account(self, **changes: Any) -> None:
        self.account = await self.http.call("PATCH", "/auth/me", changes)

    # --- cloud saves ---
    async def load_save(self) -> None:
        pilot = self.pilot_id
        assert pilot is not None
        cloud = await self.http.get(f"/pilots/{pilot}/cloud")
        self.save, self.sync = cloud, "saved"
        waiting = self.store.pending(pilot)
        if waiting:  # changes made before the last sync got through
            self.save = {**cloud, "data": merge_saves(waiting["data"], waiting["base"], cloud["data"])}
            await self.push_save(cloud["data"])

    def edit_save(self, change: Callable[[dict], None]) -> None:
        """Change the save here and now, and send it when possible."""
        base = copy.deepcopy(self.save["data"])
        data = copy.deepcopy(self.save["data"])
        change(data)
        if data != base:
            self.save = {**self.save, "data": data}
            self.spawn(self.push_save(base))

    async def push_save(self, base: dict) -> None:
        pilot = self.pilot_id
        assert pilot is not None
        waiting = self.store.pending(pilot)
        base = waiting["base"] if waiting else base
        self.store.keep_pending(pilot, {"base": base, "data": self.save["data"]})
        self.sync = "pending"
        wait = 1.0
        for _ in range(8):
            sent = copy.deepcopy(self.save["data"])
            try:
                cloud = await self.http.call("PUT", f"/pilots/{pilot}/cloud", {"base_revision": self.save["revision"], "schema_version": SAVE_SCHEMA,
                                                                              "data": sent})
                if self.pilot_id != pilot:
                    return
                if self.save["data"] == sent:
                    self.save, self.sync, self.sync_note = cloud, "saved", ""
                    self.store.keep_pending(pilot, None)
                    return
                self.save = {**cloud, "data": self.save["data"]}  # it changed again while that was on its way
                base = sent
            except ApiError as error:
                if error.code == "save_conflict":
                    theirs = error.data["current"]
                    self.save = {**theirs, "data": merge_saves(self.save["data"], base, theirs["data"])}
                    base = theirs["data"]
                elif isinstance(error, Offline) or error.status in (429, 500, 502, 503):
                    self.sync_note = "Not synced yet. Trying again."
                    await asyncio.sleep(wait)
                    wait = min(20, wait * 2)
                else:
                    self.sync, self.sync_note = "failed", error.message
                    return
            self.store.keep_pending(pilot, {"base": base, "data": self.save["data"]})
        self.sync, self.sync_note = "failed", "Couldn't sync. Your changes are kept on this device."

    # --- measuring the lines ---
    async def probe(self) -> None:
        """Round trips to every region, over a connection that is already open."""
        async def one(region: dict) -> None:
            best, lost = [], 0
            try:
                async with httpx.AsyncClient(timeout=3) as http:
                    for i in range(5):
                        start = time.perf_counter()
                        try:
                            r = await http.get(region["probe_url"] + "/probe", headers={"authorization": f"Bearer {region['probe']}"})
                        except httpx.HTTPError:
                            lost += 1
                            if lost > 1:
                                break
                            continue
                        if r.status_code == 204 and i:  # the first one also opened the connection
                            best.append((time.perf_counter() - start) * 1000)
            except httpx.HTTPError:
                pass
            if best:
                self.pings = {**self.pings, region["id"]: round(sorted(best)[len(best) // 2], 1)}
            else:
                self.pings = {k: v for k, v in self.pings.items() if k != region["id"]}
        await asyncio.gather(*(one(r) for r in self.geo["regions"]))
        await self.send_facts()

    async def send_facts(self) -> None:
        await self.tell({"t": "facts", "rtts": self.pings, "cpu": round(self.cpu, 3), "relay_ok": self.relay_ok})

    # --- the live connection ---
    async def tell(self, message: dict) -> None:
        if self.socket is not None:
            try:
                await self.socket.send(json.dumps(message))
            except websockets.ConnectionClosed:
                pass

    async def live(self) -> None:
        wait = 0.5
        while True:
            try:
                token = await self.http.token()
                url = self.server.replace("http", "ws", 1) + "/ws"
                async with websockets.connect(url, additional_headers={"authorization": f"Bearer {token}", "x-build": self.build},
                                              open_timeout=8, max_size=1 << 18) as socket:
                    self.socket, self.online, wait = socket, True, 0.5
                    self.spawn(self.catch_up())
                    async for text in socket:
                        await self.on_live(json.loads(text))
            except (OSError, websockets.WebSocketException, ApiError) as error:
                if isinstance(error, ApiError) and error.status == 401:
                    self.online, self.socket, self.account = False, None, None
                    self.say("You were signed out.", "error")
                    return
            self.online, self.socket = False, None
            if self.superseded:
                self.say("This account is now playing on another device.", "error")
                return
            await asyncio.sleep(wait)
            wait = min(8, wait * 1.7)

    async def catch_up(self) -> None:
        """After (re)connecting: what happened in the meantime?"""
        try:
            await self.send_facts()
            self.party = await self.http.get("/party")
            self.queue = await self.http.get("/queue")
            self.friends = await self.http.get("/friends")
            current = await self.http.get("/matches/current")
            if current is not None and (self.match is None or self.match.id != current["match"]):
                await self.enter(current)
            elif current is None and self.match is not None and self.receipt is None:
                await self.fetch_receipt(self.match.id)
        except ApiError:
            pass

    async def on_live(self, m: dict) -> None:
        kind = m.get("t")
        if kind == "superseded":
            self.superseded = True
        elif kind == "party":
            self.party = m["party"]
        elif kind == "party.invite":
            self.invites = [*[i for i in self.invites if i["code"] != m["code"]], m][-4:]
            self.say(f"{m['from']} invites you to their crew.", "invite")
        elif kind == "friends":
            self.spawn(self.load_friends())
        elif kind == "queue":
            self.queue, self.widen, self.capacity_note = m["ticket"], None, ""
            if m.get("reason") not in (None, "cancelled"):
                self.say({"expired": "You left the queue: the connection was gone too long.", "ready check missed": "You left the queue: the ready check was missed.",
                          "back in the queue": "Someone wasn't ready. You are back in your old place in the queue."}.get(m["reason"], m["reason"]))
        elif kind == "queue.widen":
            self.widen, self.queue = m, m["ticket"]
        elif kind == "queue.capacity":
            self.capacity_note = m["message"]
        elif kind == "match.ready":
            self.ready, self.queue = {**m, "until": time.monotonic() + m["seconds"], "answered": False}, None
        elif kind == "match.readied" and self.ready:
            self.ready = {**self.ready, "ready": m["ready"]}
        elif kind == "match.launch":
            await self.enter(m)
        elif kind == "signal":
            if self.match is not None and self.match.id == m["match"]:
                self.match.spawn(self.match.on_signal(m))
            else:
                self.signals.setdefault(m["match"], []).append(m)
        elif kind == "match.host" and self.match is not None and self.match.id == m["match"]:
            self.match.new_host(m)
        elif kind == "match.left" and self.match is not None and self.match.id == m["match"]:
            self.match.left(m["slot"])
        elif kind == "match.receipt" and self.match is not None and self.match.id == m["match"]:
            self.receipt = m["receipt"]
            self.spawn(self.refresh_pilot())
        elif kind == "match.closed":
            await self.on_closed(m)
        elif kind == "refused" and m.get("message"):
            self.say(m["message"], "error")

    async def load_friends(self) -> None:
        self.friends = await self.http.get("/friends")

    # --- playing ---
    async def join_queue(self, preset: str, fill: bool = True) -> None:
        self.receipt, self.closed_note, self.widen, self.capacity_note = None, "", None, ""
        await self.probe()
        ticket = await self.http.post("/queue", {"character_id": self.pilot_id, "preset": preset, "build": self.build, "fill": fill})
        if self.ready is None and self.match is None:  # it may have found a match while this answer was on its way
            self.queue = ticket

    async def leave_queue(self) -> None:
        await self.http.call("DELETE", "/queue")
        self.queue = self.widen = None

    async def answer_widen(self, accept: bool) -> None:
        self.widen = None
        await self.http.post("/queue/widen", {"accept": accept})

    async def answer_ready(self, accept: bool) -> None:
        if self.ready is not None:
            match = self.ready["match"]
            self.ready = {**self.ready, "answered": True} if accept else None
            await self.http.post(f"/matches/{match}/ready", {"accept": accept})

    async def enter(self, launch: dict) -> None:
        if self.match is not None:
            await self.match.stop()
        self.ready, self.queue, self.receipt, self.closed_note = None, None, None, ""
        session = MatchSession(launch, self.tell, self.signals.pop(launch["match"], None))
        self.signals.clear()
        session.fresh_ticket = lambda: self.fresh_ticket(launch["match"])  # type: ignore[method-assign]
        if self.on_match is not None:
            self.on_match(session)
        self.match = session
        await session.start()

    async def fresh_ticket(self, match: str) -> str | None:
        try:
            current = await self.http.get("/matches/current")
        except ApiError:
            return None
        return current["worker_ticket"] if current is not None and current["match"] == match else "closed"

    async def on_closed(self, m: dict) -> None:
        if self.ready is not None and self.ready["match"] == m["match"]:
            self.ready = None
            self.say(m["reason"])
        if self.match is not None and self.match.id == m["match"] and m["reason"] != "practice":
            self.closed_note = m["reason"]
            self.match.fail(m["reason"])

    async def fetch_receipt(self, match: str) -> None:
        """Ask for the receipt until there is one: it is the same however often it is asked for."""
        for _ in range(12):
            try:
                self.receipt = await self.http.get(f"/matches/{match}/receipt")
                await self.refresh_pilot()
                return
            except ApiError as error:
                if not isinstance(error, Offline) and error.code != "pending":
                    return
            await asyncio.sleep(1)

    async def leave_match(self) -> None:
        """Out of the match. Before it is over, this gives the seat up for good."""
        session, self.match = self.match, None
        if session is None:
            return
        if session.phase not in ("over",):
            try:
                await self.http.post(f"/matches/{session.id}/leave")
            except ApiError:
                pass
        await session.stop()
        self.spawn(self.refresh_pilot())
