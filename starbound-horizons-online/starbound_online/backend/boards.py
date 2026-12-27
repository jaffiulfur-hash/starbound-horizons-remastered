"""Careers, leaderboards and seasons."""

from __future__ import annotations

import uuid
from typing import Literal

from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel, Field
from sqlalchemy import and_, func, or_, select

from . import db
from .config import geography, progression
from .coordinator import current_season
from .errors import Refused
from .pilots import own
from .security import Caller, caller
from .settlement import season_entry
from .social import friend_ids

router = APIRouter(tags=["boards"])
E_ = db.SeasonEntry
Kind = Literal["ranked", "rescues"]


class Affiliation(BaseModel):
    country: str = Field(max_length=2)


def rate(part: int, whole: int) -> float | None:
    """A share, or None with nothing to divide by: the game shows a dash, not 0%."""
    return round(part / whole, 3) if whole else None


@router.get("/pilots/{pilot_id}/career")
async def career(pilot_id: uuid.UUID, who: Caller = Depends(caller)) -> dict:
    async with db.tx() as s:
        pilot = await own(s, pilot_id, who)
        c = await s.get(db.Career, pilot_id) or db.Career(**{k.name: 0 for k in db.Career.__table__.columns if k.name != "character_id"})
        season = await current_season(s)
        entry = await s.get(E_, (season.id, who.id))
        past = (await s.execute(select(db.Season.name, E_).join(E_, E_.season_id == db.Season.id).where(E_.account_id == who.id)
                                .order_by(db.Season.id.desc()).limit(12))).all()
        recent = (await s.execute(select(db.Match, db.Participant.receipt).join(db.Participant, db.Participant.match_id == db.Match.id).where(
            db.Participant.character_id == pilot_id, db.Match.status == "settled").order_by(db.Match.ended_at.desc()).limit(10))).all()
    played = c.pvp_wins + c.pvp_losses + c.pvp_draws
    need = progression().raw["rating"]["placements"]
    return {
        "callsign": pilot.callsign, "level": pilot.level,
        # win rate: wins out of every PvP match finished, draws included. Completion: runs you came home from, out of runs begun.
        "pvp": {"games": played, "wins": c.pvp_wins, "losses": c.pvp_losses, "draws": c.pvp_draws, "win_rate": rate(c.pvp_wins, played),
                "deliveries": c.deliveries, "assists": c.assists},
        "pve": {"runs": c.pve_runs, "completed": c.pve_completed, "completion_rate": rate(c.pve_completed, c.pve_runs), "rescues": c.rescues,
                "extractions": c.extractions, "repairs": c.repairs, "restarts": c.restarts},
        "season": {"id": season.id, "name": season.name, "ends_at": season.ends_at.isoformat(), "placements": need,
                   "games": entry.games if entry else 0, "rating": round(entry.rating) if entry and entry.games >= need else None,
                   "country": entry.country if entry else None, "country_locked": bool(entry and entry.country_locked)},
        "history": [{"season": name, "rating": round(e.rating) if e.games >= need else None, "games": e.games, "wins": e.wins, "losses": e.losses,
                     "draws": e.draws, "rescues": e.rescues} for name, e in past],
        "recent": [{"match": str(m.id), "preset": m.preset, "outcome": m.result["outcome"], "winner": m.result["winner"], "team": r["team"],
                    "xp": r["xp"], "ended_at": m.ended_at.isoformat(), "invalidated": m.invalidated_at is not None} for m, r in recent]}


@router.get("/seasons")
async def seasons(who: Caller = Depends(caller)) -> list[dict]:
    async with db.tx() as s:
        now = await current_season(s)
        rows = await s.scalars(select(db.Season).order_by(db.Season.id.desc()).limit(50))
        return [{"id": r.id, "name": r.name, "starts_at": r.starts_at.isoformat(), "ends_at": r.ends_at.isoformat(), "current": r.id == now.id} for r in rows]


@router.put("/seasons/current/country")
async def affiliate(body: Affiliation, who: Caller = Depends(caller)) -> dict:
    """The country a pilot stands for on this season's boards. It says nothing about where they live or which pool they use."""
    if body.country not in geography().countries:
        raise Refused(422, "bad_country", "There is no board for that country yet.")
    async with db.tx() as s:
        season = await current_season(s)
        entry = await season_entry(s, season.id, who.id)
        if entry.country_locked and entry.country not in (None, body.country):
            raise Refused(409, "locked", "Your country is fixed until next season: a result already counts for it.")
        entry.country = body.country
    return {"season": season.name, "country": body.country}


@router.get("/boards/{kind}")
async def board(kind: Kind, scope: Literal["global", "country", "friends"] = "global", country: str | None = Query(None, max_length=2),
                season: int | None = None, page: int = Query(1, ge=1, le=10_000), size: int = Query(20, ge=1, le=50),
                who: Caller = Depends(caller)) -> dict:
    """Ties: ranked goes to more wins, then whoever reached the rating first; rescues to more extractions, then the earlier. The
    account id settles anything still level, so the order never changes between two looks."""
    need = progression().raw["rating"]["placements"]
    async with db.tx() as s:
        chosen = await s.get(db.Season, season) if season else await current_season(s)
        if chosen is None:
            raise Refused(404, "not_found", "There is no such season.")
        mates = await friend_ids(s, who.id)
        conditions = [E_.season_id == chosen.id, db.Account.disabled_at.is_(None)]
        conditions.append(E_.games >= need if kind == "ranked" else E_.rescues > 0)
        if scope == "friends":
            conditions.append(or_(E_.account_id == who.id, and_(E_.account_id.in_(mates), db.Account.visibility != "private")))
        else:
            conditions.append(or_(db.Account.visibility == "public", E_.account_id == who.id,
                                  and_(db.Account.visibility == "friends", E_.account_id.in_(mates))))
        if scope == "country":
            mine = await s.get(E_, (chosen.id, who.id))
            country = country or (mine.country if mine else None)
            if country is None:
                raise Refused(409, "no_country", "Choose a country to stand for first, or pick one to look at.")
            conditions.append(E_.country == country)
        order = ((E_.rating.desc(), E_.wins.desc(), E_.reached_at, E_.account_id) if kind == "ranked"
                 else (E_.rescues.desc(), E_.extractions.desc(), E_.rescued_at, E_.account_id))
        ranks = (select(E_.account_id, func.row_number().over(order_by=order).label("rank")).join(db.Account, db.Account.id == E_.account_id)
                 .where(*conditions).subquery())
        total = await s.scalar(select(func.count()).select_from(ranks)) or 0
        rows = (await s.execute(select(ranks.c.rank, E_, db.Character.callsign).join(E_, and_(E_.account_id == ranks.c.account_id, E_.season_id == chosen.id))
                                .outerjoin(db.Character, db.Character.id == E_.character_id).order_by(ranks.c.rank)
                                .offset((page - 1) * size).limit(size))).all()
        my_rank = await s.scalar(select(ranks.c.rank).where(ranks.c.account_id == who.id))
    return {"kind": kind, "scope": scope, "country": country, "season": {"id": chosen.id, "name": chosen.name}, "page": page,
            "pages": max(1, -(-total // size)), "total": total, "my_rank": my_rank,
            "rows": [{"rank": rank, "callsign": name or "?", "country": e.country, "you": e.account_id == who.id,
                      **({"rating": round(e.rating), "wins": e.wins, "losses": e.losses, "draws": e.draws} if kind == "ranked"
                         else {"rescues": e.rescues, "extractions": e.extractions})} for rank, e, name in rows]}


@router.get("/matches/{match_id}/receipt")
async def receipt(match_id: uuid.UUID, who: Caller = Depends(caller)) -> dict:
    """The same receipt every time, however often it is asked for."""
    async with db.tx() as s:
        seat = await s.scalar(select(db.Participant).where(db.Participant.match_id == match_id, db.Participant.account_id == who.id))
        if seat is None:
            raise Refused(404, "not_found", "No such match.")
        if seat.receipt is None:
            match = await s.get(db.Match, match_id)
            assert match is not None
            if match.status in ("practice", "aborted"):
                return {"match": str(match_id), "status": match.status, "reason": match.reason, "verified": False}
            raise Refused(425, "pending", "That match isn't settled yet.")
        seat.seen_at = seat.seen_at or db.now()
        return {"status": "settled", **seat.receipt}
