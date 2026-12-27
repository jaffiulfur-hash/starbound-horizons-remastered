"""The backend: accounts, pilots, matchmaking and records over HTTPS, and one live WebSocket for each player.

Run it behind a TLS proxy (docs/operations.md). One process: rate limits and live connections are held in memory.
"""

from __future__ import annotations

import asyncio
import logging
import sys
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from sqlalchemy import func, select, text
from starlette.exceptions import HTTPException

from .. import __version__, logs
from . import admin, auth, boards, coordinator, db, internal, pilots, play, social
from .config import geography, progression, settings
from .errors import Refused
from .hub import hub
from ..logs import log

REQUESTS = Counter("sho_requests_total", "HTTP requests", ["route", "status"])
SECONDS = Histogram("sho_request_seconds", "HTTP request time", ["route"], buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5))
ONLINE = Gauge("sho_online_accounts", "Accounts with a live connection")
WAITING = Gauge("sho_queue_waiting", "Queue tickets waiting", ["preset"])
OPEN = Gauge("sho_matches_open", "Matches not finished", ["status"])


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    problems = settings().problems()
    if problems:
        raise SystemExit("configuration: " + "; ".join(problems))
    geography(), progression()  # a mistake in either should stop the start, not a match
    db.connect(settings().database_url)
    from .migrate import seed
    await seed()
    stop = asyncio.Event()
    task = asyncio.create_task(coordinator.run_forever(stop))
    log("backend", "started", version=__version__)
    yield
    stop.set()
    await task
    await db.close()


def create_app() -> FastAPI:
    app = FastAPI(title="Starbound Horizons Online", version=__version__, lifespan=lifespan, docs_url=None, redoc_url=None)

    @app.middleware("http")
    async def measure(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        start = time.perf_counter()
        response = await call_next(request)
        route = getattr(request.scope.get("route"), "path", "other")
        REQUESTS.labels(route, response.status_code).inc()
        SECONDS.labels(route).observe(time.perf_counter() - start)
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.exception_handler(HTTPException)
    async def refused(request: Request, error: HTTPException) -> JSONResponse:
        detail = error.detail if isinstance(error.detail, dict) else {"error": "http", "message": str(error.detail)}
        return JSONResponse(detail, error.status_code)

    @app.exception_handler(RequestValidationError)
    async def invalid(request: Request, error: RequestValidationError) -> JSONResponse:
        first = error.errors()[0]  # say what was wrong, never what was sent: it might be a password
        return JSONResponse({"error": "invalid", "message": f"{'.'.join(str(p) for p in first['loc'][1:])}: {first['msg']}"}, 422)

    @app.exception_handler(Exception)
    async def broken(request: Request, error: Exception) -> JSONResponse:
        log("backend", "unexpected error", logging.ERROR, route=getattr(request.scope.get("route"), "path", "?"), kind=type(error).__name__,
            detail=str(error)[:300])
        return JSONResponse({"error": "server", "message": "Something went wrong on our side. Try again."}, 500)

    @app.get("/healthz")
    async def health() -> dict:
        """Alive, and able to reach the database."""
        try:
            async with db.tx() as s:
                await s.execute(text("select 1"))
        except Exception as error:
            raise Refused(503, "database", "The database can't be reached.") from error
        return {"ok": True, "version": __version__, "workers": len(coordinator.workers.links)}

    @app.get("/metrics")
    async def metrics() -> Response:
        """For Prometheus. Keep it off the public address (the example proxy does)."""
        async with db.tx() as s:
            queue = dict((await s.execute(select(db.QueueTicket.preset, func.count()).where(db.QueueTicket.status == "waiting")
                                          .group_by(db.QueueTicket.preset))).tuples().all())
            open_ = dict((await s.execute(select(db.Match.status, func.count()).where(db.Match.status.in_(("ready", "launching", "active")))
                                          .group_by(db.Match.status))).tuples().all())
        ONLINE.set(len(hub.links))
        for preset in coordinator.PRESETS:
            WAITING.labels(preset).set(queue.get(preset, 0))
        for status in ("ready", "launching", "active"):
            OPEN.labels(status).set(open_.get(status, 0))
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    for module in (auth, pilots, social, play, boards, internal, admin):
        app.include_router(module.router)
    return app


def main() -> None:
    logs.setup()
    problems = settings().problems()
    if problems:
        sys.exit("configuration:\n  " + "\n  ".join(problems))
    uvicorn.run(create_app(), host=settings().host, port=settings().port, log_config=None, ws_max_size=32_768, ws_ping_interval=15,
                ws_ping_timeout=15, proxy_headers=False, server_header=False)


if __name__ == "__main__":
    main()
