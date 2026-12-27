"""Shared fixtures. Database tests need PostgreSQL: SHO_TEST_DATABASE names a server where they may create databases
(default ``postgresql+asyncpg://sho:sho@127.0.0.1:5432/sho``). Without one they are skipped, and say so."""

from __future__ import annotations

import asyncio
import itertools
import os
import secrets
import uuid
from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass, field

import httpx
import pytest

SERVER = os.environ.get("SHO_TEST_DATABASE", "postgresql+asyncpg://sho:sho@127.0.0.1:5432/sho")
numbers = itertools.count(1)


async def _admin(sql: str) -> None:
    import asyncpg
    connection = await asyncpg.connect(SERVER.replace("+asyncpg", ""), timeout=5)
    try:
        await connection.execute(sql)
    finally:
        await connection.close()


@pytest.fixture(scope="session")
def database() -> Iterator[str]:
    """An empty database of this run's own, dropped afterwards."""
    name = f"sho_test_{secrets.token_hex(5)}"
    try:
        asyncio.run(_admin(f'create database "{name}"'))
    except (OSError, TimeoutError) as error:
        if os.environ.get("CI"):
            raise
        pytest.skip(f"no PostgreSQL at SHO_TEST_DATABASE ({type(error).__name__})")
    yield SERVER.rsplit("/", 1)[0] + "/" + name
    asyncio.run(_admin(f'drop database "{name}" with (force)'))


@pytest.fixture(scope="session")
def migrated(database: str, tmp_path_factory: pytest.TempPathFactory) -> str:
    from starbound_online.backend import config, security
    from starbound_online.backend.migrate import upgrade
    from starbound_online.protocol.tickets import new_private_key
    key = tmp_path_factory.mktemp("keys") / "ticket.pem"
    key.write_text(new_private_key())
    os.environ.update({"SHO_DATABASE_URL": database, "SHO_TOKEN_SECRET": secrets.token_hex(24), "SHO_WORKER_SECRET": secrets.token_hex(24),
                       "SHO_TICKET_KEY_FILE": str(key), "SHO_RATE_LIMITS": "false", "SHO_TURN_SECRET": "turn-secret", "SHO_TURN_URLS": "turn:127.0.0.1:3478"})
    config.settings.cache_clear()
    security.ticket_key.cache_clear()
    security.ticket_public.cache_clear()
    upgrade(database)
    return database


class FakeSocket:
    """Stands in for a live connection, and keeps what was said to it."""

    def __init__(self) -> None:
        self.got: list[dict] = []

    async def send_json(self, message: dict) -> None:
        self.got.append(message)

    async def close(self, code: int = 1000) -> None: ...

    def last(self, kind: str) -> dict | None:
        return next((m for m in reversed(self.got) if m["t"] == kind), None)


@dataclass
class Person:
    """An account with one pilot, seen through the public API."""

    http: httpx.AsyncClient
    id: uuid.UUID
    email: str
    headers: dict
    refresh: str
    pilot: dict = field(default_factory=dict)
    socket: FakeSocket = field(default_factory=FakeSocket)

    async def call(self, method: str, path: str, body: object = None, expect: int | None = None, **params: object) -> dict:
        r = await self.http.request(method, path, json=body, headers=self.headers, params=params)
        if expect is not None:
            assert r.status_code == expect, (r.status_code, r.text)
        return r.json()

    async def get(self, path: str, expect: int = 200, **params: object) -> dict:
        return await self.call("GET", path, None, expect, **params)

    async def post(self, path: str, body: object = None, expect: int = 200) -> dict:
        return await self.call("POST", path, body or {}, expect)

    @property
    def path(self) -> str:
        return f"/pilots/{self.pilot['id']}"


@pytest.fixture
async def http(migrated: str, monkeypatch: pytest.MonkeyPatch) -> AsyncIterator[httpx.AsyncClient]:
    """The backend in this process, with an empty database and no matchmaker loop of its own."""
    from sqlalchemy import text

    from starbound_online.backend import coordinator, db, mail
    from starbound_online.backend.hub import hub
    from starbound_online.backend.main import create_app
    from starbound_online.backend.migrate import seed
    sent: list[tuple[str, str]] = []

    async def catch(to: str, subject: str, body: str) -> None:
        sent.append((to, body))

    monkeypatch.setattr(mail, "send", catch)
    db.connect(migrated)
    async with db.tx() as s:
        tables = ", ".join(f'"{t.name}"' for t in db.Base.metadata.sorted_tables if t.name != "item_definitions")
        await s.execute(text(f"truncate {tables} restart identity cascade"))
    await seed()
    for d in (hub.links, hub.drops, coordinator.workers.links, coordinator.votes, coordinator.marks):
        d.clear()
    transport = httpx.ASGITransport(create_app())
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        client.mail = sent  # type: ignore[attr-defined]
        yield client
    await db.close()


@pytest.fixture
def person(http: httpx.AsyncClient):
    """Make a signed-in, confirmed player with a pilot and (by default) a live connection."""
    from starbound_online.backend import db
    from starbound_online.backend.hub import Link, hub

    async def make(online: bool = True, rtts: dict | None = None, **account: object) -> Person:
        n = next(numbers)
        email = f"pilot{n}@test.example"
        body = {"email": email, "password": "correct horse battery"}
        assert (await http.post("/auth/register", json=body)).status_code == 201
        signed = (await http.post("/auth/login", json=body)).json()
        p = Person(http, uuid.UUID(signed["account"]["id"]), email, {"authorization": f"Bearer {signed['access']}"}, signed["refresh"])
        async with db.tx() as s:
            row = await s.get(db.Account, p.id)
            assert row is not None
            row.verified_at = db.now()
            for name, value in account.items():
                setattr(row, name, value)
        p.pilot = await p.post("/pilots", {"callsign": f"Pilot {n}"}, 201)
        if online:
            hub.links[p.id] = Link(p.socket, "", rtts=rtts or {"local-a": 20.0, "sim-b": 80.0})  # type: ignore[arg-type]
        return p

    return make


@pytest.fixture
def worker(http: httpx.AsyncClient):
    """A pretend match worker the backend can give matches to."""
    from starbound_online import BUILD
    from starbound_online.backend import coordinator, db

    async def make(region: str = "local-a", capacity: int = 10) -> FakeSocket:
        socket = FakeSocket()
        async with db.tx() as s:
            s.add(db.WorkerNode(id=f"w-{region}", region=region, url="ws://w", build=BUILD, capacity=capacity, active=0))
        coordinator.workers.links[f"w-{region}"] = socket
        return socket

    return make


@pytest.fixture(scope="session")
def worker_id(request: pytest.FixtureRequest) -> str:
    return getattr(request.config, "workerinput", {}).get("workerid", "master")
