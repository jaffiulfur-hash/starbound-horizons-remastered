"""Administration: a few guarded routes, and the command line. Every action that changes something is written to the audit log."""

from __future__ import annotations

import argparse
import asyncio
import json
import uuid
from datetime import datetime, timedelta
from pathlib import Path

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field
from sqlalchemy import func, select

from ..protocol.tickets import new_private_key
from . import db
from .config import settings
from .errors import Refused
from .security import Caller, admin
from .settlement import recalculate

router = APIRouter(prefix="/admin", tags=["admin"], include_in_schema=False)


class Reason(BaseModel):
    reason: str = Field(min_length=3, max_length=200)


async def invalidate(match_id: uuid.UUID, actor: str, reason: str) -> dict:
    """Take a match out of the boards. Rewards already given stay; the season's table is worked out again."""
    async with db.tx() as s:
        match = await s.get(db.Match, match_id, with_for_update=True)
        if match is None or match.status != "settled":
            raise Refused(404, "not_found", "No such settled match.")
        match.invalidated_at = match.invalidated_at or db.now()
        s.add(db.Audit(actor=actor, action="invalidate", target=f"match:{match_id}", detail={"reason": reason}))
        season = match.season_id
    return await recalculate(season, actor) if season is not None else {}


@router.post("/matches/{match_id}/invalidate")
async def invalidate_route(match_id: uuid.UUID, body: Reason, who: Caller = Depends(admin)) -> dict:
    return await invalidate(match_id, f"account:{who.id}", body.reason)


@router.post("/seasons/{season_id}/recalculate")
async def recalculate_route(season_id: int, who: Caller = Depends(admin)) -> dict:
    return await recalculate(season_id, f"account:{who.id}")


@router.post("/accounts/{account_id}/disable")
async def disable(account_id: uuid.UUID, body: Reason, who: Caller = Depends(admin)) -> dict:
    async with db.tx() as s:
        account = await s.get(db.Account, account_id, with_for_update=True)
        if account is None:
            raise Refused(404, "not_found", "No such account.")
        account.disabled_at = db.now()
        s.add(db.Audit(actor=f"account:{who.id}", action="disable", target=f"account:{account_id}", detail={"reason": body.reason}))
    return {"message": "Disabled."}


@router.get("/audit")
async def audit(before: int | None = None, who: Caller = Depends(admin)) -> list[dict]:
    async with db.tx() as s:
        query = select(db.Audit).order_by(db.Audit.id.desc()).limit(100)
        rows = await s.scalars(query.where(db.Audit.id < before) if before else query)
        return [{"id": r.id, "at": r.created_at.isoformat(), "actor": r.actor, "action": r.action, "target": r.target, "detail": r.detail} for r in rows]


# --- the command line ---
async def _run(args: argparse.Namespace) -> object:
    db.connect(settings().database_url)
    actor = f"cli:{args.actor}"
    try:
        if args.command == "recalculate":
            return await recalculate(args.season, actor)
        if args.command == "invalidate":
            return await invalidate(uuid.UUID(args.match), actor, args.reason)
        async with db.tx() as s:
            if args.command == "grant-admin":
                account = await s.scalar(select(db.Account).where(func.lower(db.Account.email) == args.email.lower()).with_for_update())
                if account is None:
                    raise SystemExit("no such account")
                account.role = "player" if args.revoke else "admin"
                s.add(db.Audit(actor=actor, action="role", target=f"account:{account.id}", detail={"role": account.role}))
                return {"role": account.role}
            starts = datetime.fromisoformat(args.starts)
            last = await s.scalar(select(func.max(db.Season.ends_at)))
            if starts.tzinfo is None or (last and starts < last):
                raise SystemExit(f"the start needs a UTC offset, and must not be before {last}")
            season = db.Season(name=args.name, starts_at=starts, ends_at=starts + timedelta(days=args.days))
            s.add(season)
            await s.flush()
            s.add(db.Audit(actor=actor, action="season", target=f"season:{season.id}", detail={"name": args.name, "days": args.days}))
            return {"season": season.id}
    finally:
        await db.close()


def main() -> None:
    parser = argparse.ArgumentParser(prog="starbound-online-admin")
    parser.add_argument("--actor", default="operator", help="who is doing this, for the audit log")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("make-key", help="write a new match-ticket key").add_argument("file")
    sub.add_parser("migrate", help="bring the database up to date")
    p = sub.add_parser("recalculate", help="work a season's boards out again")
    p.add_argument("--season", type=int, required=True)
    p = sub.add_parser("invalidate", help="take a match out of the boards")
    p.add_argument("match")
    p.add_argument("--reason", required=True)
    p = sub.add_parser("grant-admin")
    p.add_argument("email")
    p.add_argument("--revoke", action="store_true")
    p = sub.add_parser("add-season", help="schedule a season after the last one")
    p.add_argument("name")
    p.add_argument("--starts", required=True)
    p.add_argument("--days", type=int, default=90)
    args = parser.parse_args()
    if args.command == "make-key":
        path = Path(args.file)
        if path.exists():
            raise SystemExit(f"{path} already exists; tickets made with it would stop working")
        path.touch(mode=0o600)
        path.write_text(new_private_key(), encoding="utf-8")
        print(f"wrote {path}")
        return
    if args.command == "migrate":
        from .migrate import seed, upgrade

        async def fill() -> None:
            db.connect(settings().database_url)
            await seed()
            await db.close()

        upgrade(settings().database_url)
        asyncio.run(fill())
        print("database is up to date")
        return
    print(json.dumps(asyncio.run(_run(args)), default=str))


if __name__ == "__main__":
    main()
