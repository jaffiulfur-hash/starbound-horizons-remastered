"""The playing side of the API: pools, queues, lobbies, and the live connection."""

from __future__ import annotations

import logging
import math
import uuid

from fastapi import APIRouter, Depends, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field

from .. import BUILD
from ..protocol import tickets
from ..protocol.wire import PROTOCOL_VERSION
from . import coordinator, db
from .config import geography, settings
from .errors import Refused
from .hub import Link, hub
from ..logs import log
from .security import Caller, caller, identify, limit, ticket_key, verified
from .social import tell_party

router = APIRouter(tags=["play"])
MAX_MESSAGE = 16_000


class Enqueue(BaseModel):
    character_id: uuid.UUID
    preset: str = Field(max_length=16)
    build: str = Field(max_length=32)
    fill: bool = True


class Start(BaseModel):
    build: str = Field(max_length=32)


class Answer(BaseModel):
    accept: bool


@router.get("/meta")
async def meta() -> dict:
    """What a client needs before signing in: is it the right version?"""
    return {"name": "Starbound Horizons Online", "build": BUILD, "protocol": PROTOCOL_VERSION, "relay": bool(settings().turn_urls)}


@router.get("/countries")
async def countries(who: Caller = Depends(caller)) -> dict:
    """Pools, where each is really hosted, and a pass for measuring the line to it."""
    geo = geography()
    return {"countries": [{"code": c.code, "name": c.name, "region": c.region, "wider": list(c.wider)} for c in geo.countries.values()],
            "regions": [{"id": r.id, "name": r.name, "location": r.location, "simulated": r.simulated, "probe_url": r.probe_url,
                         "probe": tickets.issue_probe(ticket_key(), str(who.id), r.id)} for r in geo.regions.values()]}


@router.post("/queue", status_code=201)
async def join_queue(body: Enqueue, who: Caller = Depends(verified)) -> dict:
    limit(f"queue:{who.id}", 30, 60)
    return await coordinator.enqueue(who.id, body.character_id, body.preset, body.build, body.fill)


@router.get("/queue")
async def queue(who: Caller = Depends(caller)) -> dict | None:
    async with db.tx() as s:
        ticket = await coordinator.my_ticket(s, who.id)
        return coordinator.show_ticket(ticket) if ticket else None


@router.delete("/queue")
async def leave_queue(who: Caller = Depends(caller)) -> dict:
    return {"cancelled": await coordinator.cancel_queue(who.id)}


@router.post("/queue/widen")
async def widen(body: Answer, who: Caller = Depends(caller)) -> dict:
    await coordinator.answer_widen(who.id, body.accept)
    return {"message": "Noted."}


@router.post("/party/start")
async def start_lobby(body: Start, who: Caller = Depends(verified)) -> dict:
    return await coordinator.start_lobby(who.id, body.build)


@router.post("/matches/{match_id}/ready")
async def ready(match_id: uuid.UUID, body: Answer, who: Caller = Depends(caller)) -> dict:
    await coordinator.answer_ready(who.id, match_id, body.accept)
    return {"message": "Noted."}


@router.get("/matches/current")
async def current(who: Caller = Depends(caller)) -> dict | None:
    return await coordinator.rejoin(who.id)


@router.post("/matches/{match_id}/leave")
async def leave_match(match_id: uuid.UUID, who: Caller = Depends(caller)) -> dict:
    await coordinator.give_up(match_id, who.id)
    return {"message": "You left the match."}


def number(value: object, lo: float, hi: float) -> float:
    if type(value) not in (int, float) or not math.isfinite(value):  # type: ignore[arg-type]
        raise ValueError("not a number")
    return max(lo, min(hi, float(value)))  # type: ignore[arg-type]


async def handle(who: Caller, link: Link, m: dict) -> None:
    kind = m.get("t")
    if kind == "ping":
        await hub.tell(who.id, {"t": "pong", "n": m.get("n")})
    elif kind == "facts":  # what this machine measured about itself; it only affects who hosts and which region is offered
        link.rtts = {r: round(number(v, 0, 5000), 1) for r, v in dict(m.get("rtts", {})).items() if r in geography().regions}
        link.loss, link.cpu, link.relay_ok = number(m.get("loss", 0), 0, 1), number(m.get("cpu", 1), 0, 1000), bool(m.get("relay_ok", True))
    elif kind == "signal":
        limit(f"signal:{who.id}", 40, 60)
        await coordinator.signal(who.id, m)
    elif kind == "match.begin":
        await coordinator.started(uuid.UUID(m["match"]), who.id)
    elif kind == "match.practice_over":
        await coordinator.practice_over(uuid.UUID(m["match"]), who.id)
    elif kind == "match.mark":
        await coordinator.mark_checkpoint(who.id, uuid.UUID(m["match"]), int(m["generation"]), int(m["tick"]), str(m["digest"]))
    elif kind == "host.lost":
        await coordinator.host_lost(who.id, uuid.UUID(m["match"]), int(m["generation"]), int(m["tick"]), str(m["digest"]))
    else:
        raise ValueError("unknown kind")


@router.websocket("/ws")
async def live(socket: WebSocket) -> None:
    """One live connection for each account. The access token comes in the Authorization header, never the address."""
    header = socket.headers.get("authorization", "")
    try:
        who = await identify(header.removeprefix("Bearer "))
    except Refused:
        await socket.close(4401)
        return
    await socket.accept()
    link = Link(socket, socket.headers.get("x-build", ""))
    await hub.join(who.id, link)
    await party_changed(who.id)
    try:
        await hub.tell(who.id, {"t": "hello", "build": BUILD})
        while True:
            text = await socket.receive_text()
            if len(text) > MAX_MESSAGE:
                await socket.close(1009)
                break
            try:
                message = _parse(text)
                await handle(who, link, message)
            except Refused as refused:
                await hub.tell(who.id, {"t": "refused", "about": message.get("t"), **refused.detail})  # type: ignore[dict-item]
            except (ValueError, KeyError, TypeError):
                await hub.tell(who.id, {"t": "refused", "error": "bad_message", "message": "That message made no sense."})
    except WebSocketDisconnect:
        pass
    except RuntimeError as error:
        log("ws", "connection dropped", logging.DEBUG, kind=type(error).__name__)
    finally:
        if hub.leave(who.id, link):
            await party_changed(who.id)


def _parse(text: str) -> dict:
    import json
    message = json.loads(text)
    if not isinstance(message, dict):
        raise ValueError("not an object")
    return message


async def party_changed(account: uuid.UUID) -> None:
    async with db.tx() as s:
        member = await s.get(db.PartyMember, account)
    if member is not None:
        await tell_party(member.party_id)
