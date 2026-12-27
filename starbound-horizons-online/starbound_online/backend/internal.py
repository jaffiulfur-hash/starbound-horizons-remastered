"""What match workers use: a control connection, and a place to hand in results."""

from __future__ import annotations

import logging
import secrets
import uuid

from fastapi import APIRouter, Depends, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert

from . import coordinator, db
from .config import geography, settings
from .hub import hub
from ..logs import log
from .security import ticket_public, worker
from .settlement import settle

router = APIRouter(prefix="/internal", tags=["internal"])


class ResultIn(BaseModel):
    worker: str = Field(max_length=64)
    result: dict
    events: list[list] = Field(default_factory=list, max_length=2000)


@router.post("/matches/{match_id}/result", dependencies=[Depends(worker)])
async def result(match_id: uuid.UUID, body: ResultIn) -> dict:
    """Safe to send again and again: a worker repeats it until it gets this answer."""
    new, receipts = await settle(match_id, body.worker, body.result, body.events)
    if new:
        for account, receipt in receipts.items():
            await hub.tell(account, {"t": "match.receipt", "match": str(match_id), "receipt": receipt})
    return {"settled": True, "new": new}


@router.websocket("/worker")
async def control(socket: WebSocket) -> None:
    given = socket.headers.get("x-worker-secret", "")
    if not secrets.compare_digest(given.encode(), settings().worker_secret.encode()):
        await socket.close(4403)
        return
    await socket.accept()
    worker_id = ""
    try:
        hello = await socket.receive_json()
        worker_id = str(hello["id"])[:64]
        if hello["region"] not in geography().regions:
            await socket.send_json({"t": "refused", "reason": f"region {hello['region']} isn't in the countries file"})
            return
        row = {"id": worker_id, "region": hello["region"], "url": str(hello["url"])[:200], "build": str(hello["build"])[:32],
               "capacity": int(hello["capacity"]), "active": int(hello["active"]), "seen_at": db.now()}
        async with db.tx() as s:
            await s.execute(insert(db.WorkerNode).values(row).on_conflict_do_update(index_elements=["id"], set_=row))
            open_ = list(await s.scalars(select(db.Match).where(db.Match.worker_id == worker_id, db.Match.status.in_(("launching", "active")))))
        coordinator.workers.links[worker_id] = socket
        await socket.send_json({"t": "welcome", "public_key": ticket_public()})
        held = set(hello.get("matches", []))
        for match in open_:
            if str(match.id) not in held:  # it restarted, and what it was running is gone
                await coordinator.abort(match.id, "The match server restarted.")
        log("workers", "worker joined", worker=worker_id, region=row["region"], capacity=row["capacity"])
        while True:
            message = await socket.receive_json()
            if message["t"] == "status":
                async with db.tx() as s:
                    node = await s.get(db.WorkerNode, worker_id)
                    if node is not None:
                        node.active, node.seen_at = int(message["active"]), db.now()
            elif message["t"] == "started":
                await coordinator.started(uuid.UUID(message["match"]), None)
            elif message["t"] == "aborted":
                await coordinator.abort(uuid.UUID(message["match"]), str(message.get("reason", "The match couldn't be verified."))[:80])
    except WebSocketDisconnect:
        pass
    except (KeyError, ValueError, TypeError) as error:
        log("workers", "bad message from a worker", logging.WARNING, worker=worker_id, kind=type(error).__name__)
    finally:
        if coordinator.workers.links.get(worker_id) is socket:
            del coordinator.workers.links[worker_id]
