"""The headless match worker: ranked matches, the checking of peer-hosted ones, and the region's latency probe.

It keeps one connection to the backend, takes the matches it is given, and hands results in until they are acknowledged.
A result waiting to be handed in is on disk, so a restart doesn't lose it.
"""

from __future__ import annotations

import asyncio
import json
import logging
import sys
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import uvicorn
import websockets
from fastapi import FastAPI, Request, Response, WebSocket, WebSocketDisconnect
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic_settings import BaseSettings, SettingsConfigDict

from .. import BUILD, logs
from ..logs import log
from ..protocol import tickets, wire
from ..simulation.ships import DT
from .rooms import MAX_FAULTS, Room, Seat

ROOMS = Gauge("sho_worker_rooms", "Matches running")
TICK_MS = Histogram("sho_worker_pass_ms", "Milliseconds for one pass over every room", buckets=(0.5, 1, 2, 4, 8, 16, 33, 66, 150))
LATE = Counter("sho_worker_late_passes_total", "Passes that began more than a tick late")
RESULTS = Counter("sho_worker_results_total", "Results handed in", ["how"])
TRAFFIC = Counter("sho_worker_bytes_total", "Game traffic", ["way"])


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="SHO_", env_file=".env", extra="ignore")

    worker_id: str = ""
    worker_region: str = "local-a"
    worker_host: str = "127.0.0.1"
    worker_port: int = 8701
    worker_url: str = ""  # how players reach it, e.g. wss://is1.example.org
    worker_capacity: int = 40
    worker_outbox: str = "outbox"
    worker_secret: str = ""
    backend_url: str = "http://127.0.0.1:8600"
    simulated_delay_ms: float = 0.0  # for a pretend far-away region in local tests


class Worker:
    def __init__(self, settings: Settings) -> None:
        self.s = settings
        self.id = settings.worker_id or f"{settings.worker_region}-{uuid.uuid4().hex[:8]}"
        self.url = settings.worker_url or f"ws://{settings.worker_host}:{settings.worker_port}"
        self.rooms: dict[str, Room] = {}
        self.key = ""
        self.link: websockets.ClientConnection | None = None
        self.outbox = Path(settings.worker_outbox) / self.id
        self.outbox.mkdir(parents=True, exist_ok=True)
        self.tasks: set[asyncio.Task] = set()

    def spawn(self, coroutine: object) -> None:
        task = asyncio.create_task(coroutine)  # type: ignore[arg-type]
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)

    async def tell(self, **message: object) -> None:
        if self.link is not None:
            try:
                await self.link.send(json.dumps(message))
            except websockets.ConnectionClosed:
                pass

    @property
    def active(self) -> int:
        return sum(r.state != "done" for r in self.rooms.values())

    async def control(self) -> None:
        """Stay connected to the backend, whatever it takes."""
        url = self.s.backend_url.replace("http", "ws", 1) + "/internal/worker"
        wait = 0.5
        while True:
            try:
                async with websockets.connect(url, additional_headers={"x-worker-secret": self.s.worker_secret}, max_size=1 << 20) as link:
                    held = [*self.rooms, *(p.stem for p in self.outbox.glob("*.json"))]
                    await link.send(json.dumps({"id": self.id, "region": self.s.worker_region, "url": self.url, "build": BUILD,
                                                "capacity": self.s.worker_capacity, "active": self.active, "matches": held}))
                    self.link, wait = link, 0.5
                    for room in self.rooms.values():
                        room.announced = False  # it may have missed the first time
                    status = asyncio.create_task(self.report())
                    try:
                        async for text in link:
                            self.order(json.loads(text))
                    finally:
                        status.cancel()
            except (OSError, websockets.WebSocketException) as error:
                log("worker", "backend connection lost", logging.WARNING, kind=type(error).__name__)
            self.link = None
            await asyncio.sleep(wait)
            wait = min(10, wait * 2)

    async def report(self) -> None:
        while True:
            await self.tell(t="status", active=self.active)
            await asyncio.sleep(3)

    def order(self, m: dict) -> None:
        kind, room = m["t"], self.rooms.get(m.get("match", ""))
        if kind == "welcome":
            self.key = m["public_key"]
        elif kind == "refused":
            sys.exit(f"the backend refused this worker: {m['reason']}")
        elif kind == "allocate" and room is None:
            self.rooms[m["match"]] = Room(m)
        elif room is not None and kind == "host":
            room.hand_over(m["generation"], m["host"])
        elif room is not None and kind == "left":
            room.leave(m["slot"])
        elif room is not None and kind == "cancel":
            room.state = "done"
            self.spawn(self.retire(room, 0))

    async def run(self) -> None:
        """Every room, 60 times a second: each does only what its own clock says is due."""
        loop = asyncio.get_running_loop()
        due = loop.time()
        while True:
            due += DT / 2
            late = loop.time() - due
            if late > DT:
                LATE.inc()
                due = loop.time()
            await asyncio.sleep(max(0, due - loop.time()))
            begun = loop.time()
            for room in list(self.rooms.values()):
                try:
                    news = room.update()
                except Exception as error:
                    log("worker", "room crashed", logging.ERROR, match=room.id, kind=type(error).__name__, detail=str(error)[:300])
                    news = room.fail("The match server had a problem.")
                if news == "started":
                    self.spawn(self.tell(t="started", match=room.id))
                elif news == "failed":
                    self.spawn(self.tell(t="aborted", match=room.id, reason=room.failed))
                    self.spawn(self.retire(room, 1))
                elif news == "over":
                    self.spawn(self.hand_in(room))
            TICK_MS.observe((loop.time() - begun) * 1000)

    async def hand_in(self, room: Room) -> None:
        assert room.server.world.result is not None
        body = {"worker": self.id, "result": room.server.world.result.to_wire(), "events": room.log[-2000:]}
        path = self.outbox / f"{room.id}.json"
        path.write_text(json.dumps(body), encoding="utf-8")
        log("worker", "match over", match=room.id, outcome=body["result"]["outcome"], ticks=room.server.tick,
            tick_ms=round(room.busy / max(1, room.steps) * 1000, 3), kb_in=room.bytes_in // 1024, kb_out=room.bytes_out // 1024)
        await self.deliver(path)
        await self.retire(room, 8)

    async def deliver(self, path: Path) -> None:
        """Keep handing a result in until the backend has it."""
        wait = 0.5
        async with httpx.AsyncClient(timeout=10) as http:
            while True:
                try:
                    r = await http.post(f"{self.s.backend_url}/internal/matches/{path.stem}/result", content=path.read_bytes(),
                                        headers={"x-worker-secret": self.s.worker_secret, "content-type": "application/json"})
                    if r.status_code == 200:
                        RESULTS.labels("settled").inc()
                        break
                    if r.status_code in (403, 404, 409, 422):  # it will never be taken
                        log("worker", "result refused", logging.ERROR, match=path.stem, status=r.status_code, why=r.json().get("error"))
                        RESULTS.labels("refused").inc()
                        break
                except httpx.HTTPError:
                    pass
                await asyncio.sleep(wait)
                wait = min(15, wait * 2)
        path.unlink(missing_ok=True)

    async def retire(self, room: Room, after: float) -> None:
        await asyncio.sleep(after)
        self.rooms.pop(room.id, None)
        TRAFFIC.labels("in").inc(room.bytes_in)
        TRAFFIC.labels("out").inc(room.bytes_out)
        for seat in list(room.seats.values()):
            await seat.close(1000)

    async def play(self, socket: WebSocket) -> None:
        await socket.accept()
        try:
            hello = wire.decode(await asyncio.wait_for(socket.receive_bytes(), 10))
            if hello[0] != wire.HELLO or not isinstance(hello[2], dict):
                raise wire.ProtocolError("say hello first")
            if hello[2].get("protocol") != wire.PROTOCOL_VERSION or hello[2].get("build") != BUILD:
                raise wire.ProtocolError("another version")
            ticket = tickets.verify(self.key, tickets.WORKER, hello[2].get("ticket", ""))
            room = self.rooms.get(ticket.match)
            if room is None:
                raise wire.ProtocolError("no such match here")
            room.admit(ticket)
        except (wire.ProtocolError, IndexError, TimeoutError, WebSocketDisconnect, KeyError) as error:
            log("worker", "connection refused", why=str(error)[:80])
            await self.shut(socket, 4403)
            return
        seat = Seat(socket.send_bytes, lambda code: self.shut(socket, code))
        pump = asyncio.create_task(seat.pump())
        await room.join(ticket.slot, seat)
        try:
            while True:
                data = await socket.receive_bytes()
                try:
                    room.receive(ticket.slot, seat, data)
                except wire.ProtocolError:
                    seat.faults += 1
                    if seat.faults > MAX_FAULTS:
                        log("worker", "pilot disconnected for bad messages", logging.WARNING, match=room.id, slot=ticket.slot)
                        await self.shut(socket, 4400)
                        break
        except (WebSocketDisconnect, RuntimeError, KeyError):
            pass
        finally:
            pump.cancel()
            room.drop(ticket.slot, seat)

    @staticmethod
    async def shut(socket: WebSocket, code: int) -> None:
        try:
            await socket.close(code)
        except RuntimeError:
            pass


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()
    worker = Worker(settings)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        for path in worker.outbox.glob("*.json"):
            worker.spawn(worker.deliver(path))
        tasks = [asyncio.create_task(worker.control()), asyncio.create_task(worker.run())]
        yield
        for task in tasks:
            task.cancel()

    app = FastAPI(title="Starbound Horizons Online worker", lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.state.worker = worker

    @app.get("/probe")
    async def probe(request: Request) -> Response:
        """For measuring the line to this region. Needs a pass from the backend, so it's no use to anyone else."""
        if settings.simulated_delay_ms:
            await asyncio.sleep(settings.simulated_delay_ms / 1000)
        token = request.headers.get("authorization", "").removeprefix("Bearer ")
        ok = bool(worker.key) and tickets.verify_probe(worker.key, token, settings.worker_region)
        return Response(status_code=204 if ok else 403)

    @app.get("/healthz")
    async def health(response: Response) -> dict:
        response.status_code = 200 if worker.link is not None else 503
        return {"ok": worker.link is not None, "region": settings.worker_region, "active": worker.active, "capacity": settings.worker_capacity}

    @app.get("/metrics")
    async def metrics() -> Response:
        ROOMS.set(worker.active)
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.websocket("/play")
    async def play(socket: WebSocket) -> None:
        await worker.play(socket)

    return app


def main() -> None:
    logs.setup()
    settings = Settings()
    if len(settings.worker_secret) < 32:
        sys.exit("configuration: SHO_WORKER_SECRET must be at least 32 characters")
    uvicorn.run(create_app(settings), host=settings.worker_host, port=settings.worker_port, log_config=None, ws_max_size=8192,
                ws_ping_interval=5, ws_ping_timeout=8, server_header=False)


if __name__ == "__main__":
    main()
