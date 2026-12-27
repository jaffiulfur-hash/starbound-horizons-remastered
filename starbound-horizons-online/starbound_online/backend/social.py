"""Friends, blocks, parties and private lobbies."""

from __future__ import annotations

import uuid
from datetime import timedelta

from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field
from sqlalchemy import delete, func, or_, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from ..simulation.presets import PRESETS
from . import db
from .errors import Refused
from .hub import hub
from .pilots import own
from .security import Caller, caller, limit, new_code, verified

router = APIRouter(tags=["social"])
PARTY_HOURS = 3
MAX_PARTY = 4


def pair(a: uuid.UUID, b: uuid.UUID) -> tuple[uuid.UUID, uuid.UUID]:
    return (a, b) if a < b else (b, a)


async def blocked_pairs(s: AsyncSession, accounts: list[uuid.UUID]) -> set[tuple[uuid.UUID, uuid.UUID]]:
    rows = await s.execute(select(db.Block.account_id, db.Block.blocked_id).where(db.Block.account_id.in_(accounts), db.Block.blocked_id.in_(accounts)))
    return {pair(a, b) for a, b in rows}


async def friend_ids(s: AsyncSession, account: uuid.UUID) -> list[uuid.UUID]:
    rows = await s.execute(select(db.Friendship.low_id, db.Friendship.high_id).where(
        or_(db.Friendship.low_id == account, db.Friendship.high_id == account), db.Friendship.accepted_at.is_not(None)))
    return [b if a == account else a for a, b in rows]


async def callsigns(s: AsyncSession, accounts: list[uuid.UUID]) -> dict[uuid.UUID, str]:
    """The most recent pilot each account made, to name it by."""
    rows = await s.execute(select(db.Character.account_id, db.Character.callsign).where(db.Character.account_id.in_(accounts))
                           .order_by(db.Character.created_at))
    return dict(rows.tuples().all())


class ByCallsign(BaseModel):
    callsign: str = Field(max_length=16)


class ByAccount(BaseModel):
    account: uuid.UUID


async def find(s: AsyncSession, callsign: str) -> uuid.UUID:
    account = await s.scalar(select(db.Character.account_id).where(func.lower(db.Character.callsign) == callsign.strip().lower()))
    if account is None:
        raise Refused(404, "not_found", "No pilot has that callsign.")
    return account


@router.get("/friends")
async def friends(who: Caller = Depends(caller)) -> dict:
    async with db.tx() as s:
        rows = (await s.scalars(select(db.Friendship).where(or_(db.Friendship.low_id == who.id, db.Friendship.high_id == who.id)))).all()
        blocked = (await s.scalars(select(db.Block.blocked_id).where(db.Block.account_id == who.id))).all()
        others = [r.high_id if r.low_id == who.id else r.low_id for r in rows]
        names = await callsigns(s, [*others, *blocked])
    out: dict[str, list] = {"friends": [], "incoming": [], "outgoing": [], "blocked": [{"account": str(b), "callsign": names.get(b, "?")} for b in blocked]}
    for row, other in zip(rows, others, strict=True):
        entry = {"account": str(other), "callsign": names.get(other, "?")}
        if row.accepted_at:
            out["friends"].append({**entry, "online": hub.online(other)})
        else:
            out["outgoing" if row.requested_by == who.id else "incoming"].append(entry)
    return out


@router.post("/friends/request")
async def request_friend(body: ByCallsign, who: Caller = Depends(verified)) -> dict:
    limit(f"friend:{who.id}", 30, 3600)
    async with db.tx() as s:
        other = await find(s, body.callsign)
        if other == who.id:
            raise Refused(422, "self", "That's you.")
        answer = {"message": "Request sent."}
        if await s.scalar(select(db.Block.account_id).where(or_(
                (db.Block.account_id == other) & (db.Block.blocked_id == who.id), (db.Block.account_id == who.id) & (db.Block.blocked_id == other)))):
            return answer  # being blocked isn't something to find out this way
        low, high = pair(who.id, other)
        row = await s.get(db.Friendship, (low, high), with_for_update=True)
        if row is None:
            s.add(db.Friendship(low_id=low, high_id=high, requested_by=who.id))
        elif row.accepted_at is None and row.requested_by == other:
            row.accepted_at = db.now()  # they had asked too
            answer = {"message": "You are now friends."}
    await hub.tell(other, {"t": "friends"})
    return answer


@router.post("/friends/accept")
async def accept_friend(body: ByAccount, who: Caller = Depends(verified)) -> dict:
    async with db.tx() as s:
        row = await s.get(db.Friendship, pair(who.id, body.account), with_for_update=True)
        if row is None or row.requested_by == who.id:
            raise Refused(404, "not_found", "There is no request from them.")
        row.accepted_at = row.accepted_at or db.now()
    await hub.tell(body.account, {"t": "friends"})
    return {"message": "You are now friends."}


@router.post("/friends/remove")
async def remove_friend(body: ByAccount, who: Caller = Depends(caller)) -> dict:
    low, high = pair(who.id, body.account)
    async with db.tx() as s:
        await s.execute(delete(db.Friendship).where(db.Friendship.low_id == low, db.Friendship.high_id == high))
    return {"message": "Removed."}


@router.post("/blocks")
async def block(body: ByAccount, who: Caller = Depends(caller)) -> dict:
    if body.account == who.id:
        raise Refused(422, "self", "That's you.")
    low, high = pair(who.id, body.account)
    async with db.tx() as s:
        if await s.get(db.Account, body.account) is None:
            raise Refused(404, "not_found", "No such pilot.")
        await s.execute(delete(db.Friendship).where(db.Friendship.low_id == low, db.Friendship.high_id == high))
        if await s.get(db.Block, (who.id, body.account)) is None:
            s.add(db.Block(account_id=who.id, blocked_id=body.account))
    return {"message": "Blocked. You won't be matched together."}


@router.post("/blocks/remove")
async def unblock(body: ByAccount, who: Caller = Depends(caller)) -> dict:
    async with db.tx() as s:
        await s.execute(delete(db.Block).where(db.Block.account_id == who.id, db.Block.blocked_id == body.account))
    return {"message": "Unblocked."}


# --- parties ---
class NewParty(BaseModel):
    character_id: uuid.UUID
    preset: str | None = Field(None, max_length=16)  # for a private lobby


class Join(BaseModel):
    character_id: uuid.UUID
    code: str = Field(min_length=4, max_length=12)


class Team(BaseModel):
    team: int = Field(ge=0, le=1)


async def party_of(s: AsyncSession, account: uuid.UUID, lock: bool = False) -> db.Party | None:
    member = await s.get(db.PartyMember, account)
    if member is None:
        return None
    party = await s.get(db.Party, member.party_id, with_for_update=lock)
    if party is not None and party.expires_at < db.now():
        await s.delete(party)
        await s.flush()
        return None
    return party


async def members_of(s: AsyncSession, party: db.Party) -> list[db.PartyMember]:
    return list((await s.scalars(select(db.PartyMember).where(db.PartyMember.party_id == party.id)
                                 .order_by(db.PartyMember.joined_at, db.PartyMember.account_id))).all())


async def show_party(s: AsyncSession, party: db.Party | None) -> dict | None:
    if party is None:
        return None
    members = await members_of(s, party)
    names = dict((await s.execute(select(db.Character.id, db.Character.callsign).where(
        db.Character.id.in_([m.character_id for m in members])))).tuples().all())
    levels = dict((await s.execute(select(db.Character.id, db.Character.level).where(
        db.Character.id.in_([m.character_id for m in members])))).tuples().all())
    accounts = {a.id: a for a in await s.scalars(select(db.Account).where(db.Account.id.in_([m.account_id for m in members])))}
    return {"id": str(party.id), "code": party.code, "leader": str(party.leader_id), "preset": party.preset,
            "expires_at": party.expires_at.isoformat(),
            "members": [{"account": str(m.account_id), "callsign": names[m.character_id], "level": levels[m.character_id], "team": m.team,
                         "country": accounts[m.account_id].country, "strict": accounts[m.account_id].strict,
                         "online": hub.online(m.account_id)} for m in members]}


async def tell_party(party_id: uuid.UUID, extra: list[uuid.UUID] | None = None) -> None:
    async with db.tx() as s:
        party = await s.get(db.Party, party_id)
        shown = await show_party(s, party)
        accounts = [m.account_id for m in await members_of(s, party)] if party else []
    await hub.tell_all(accounts, {"t": "party", "party": shown})
    await hub.tell_all(extra or [], {"t": "party", "party": None})


async def not_queued(s: AsyncSession, party: db.Party | None, account: uuid.UUID) -> None:
    accounts = [m.account_id for m in await members_of(s, party)] if party else [account]
    if await s.scalar(select(db.QueueMember.ticket_id).where(db.QueueMember.account_id.in_(accounts), db.QueueMember.active).limit(1)):
        raise Refused(409, "queued", "Leave the queue before changing the crew.")


async def leave_party(s: AsyncSession, account: uuid.UUID) -> uuid.UUID | None:
    party = await party_of(s, account, lock=True)
    if party is None:
        return None
    await not_queued(s, party, account)
    await s.execute(delete(db.PartyMember).where(db.PartyMember.account_id == account))
    rest = await members_of(s, party)
    if not rest:
        await s.delete(party)
    elif party.leader_id == account:
        party.leader_id = rest[0].account_id
    return party.id


@router.get("/party")
async def get_party(who: Caller = Depends(caller)) -> dict | None:
    async with db.tx() as s:
        return await show_party(s, await party_of(s, who.id))


@router.post("/party", status_code=201)
async def new_party(body: NewParty, who: Caller = Depends(verified)) -> dict | None:
    if body.preset is not None and (body.preset not in PRESETS or PRESETS[body.preset].authority == "worker" or PRESETS[body.preset].seats < 2):
        raise Refused(422, "bad_preset", "That can't be played in a private lobby.")
    async with db.tx() as s:
        await own(s, body.character_id, who)
        old = await leave_party(s, who.id)
        party = db.Party(id=uuid.uuid4(), leader_id=who.id, code=new_code(6), preset=body.preset, expires_at=db.now() + timedelta(hours=PARTY_HOURS))
        s.add(party)
        await s.flush()
        s.add(db.PartyMember(account_id=who.id, party_id=party.id, character_id=body.character_id))
        await s.flush()
        shown = await show_party(s, party)
    if old:
        await tell_party(old)
    return shown


@router.post("/party/join")
async def join_party(body: Join, who: Caller = Depends(verified)) -> dict | None:
    limit(f"join:{who.id}", 20, 60)
    gone = Refused(404, "bad_invite", "That invite code is wrong or has expired.")
    try:
        async with db.tx() as s:
            await own(s, body.character_id, who)
            party = await s.scalar(select(db.Party).where(db.Party.code == body.code.strip().upper()).with_for_update())
            if party is None or party.expires_at < db.now():
                raise gone
            members = await members_of(s, party)
            if who.id in [m.account_id for m in members]:
                return await show_party(s, party)
            if len(members) >= (PRESETS[party.preset].seats if party.preset else MAX_PARTY):
                raise Refused(409, "full", "That crew is full.")
            if await blocked_pairs(s, [who.id, *(m.account_id for m in members)]):
                raise gone
            await not_queued(s, party, who.id)
            old = await leave_party(s, who.id)
            teams = [m.team for m in members]
            team = 1 if party.preset and PRESETS[party.preset].teams == 2 and teams.count(1) < teams.count(0) else 0
            s.add(db.PartyMember(account_id=who.id, party_id=party.id, character_id=body.character_id, team=team))
            await s.flush()
            shown = await show_party(s, party)
    except IntegrityError as error:
        raise Refused(409, "busy", "Try that again.") from error
    if old:
        await tell_party(old)
    await tell_party(party.id)
    return shown


@router.post("/party/leave")
async def leave(who: Caller = Depends(caller)) -> dict:
    async with db.tx() as s:
        party = await leave_party(s, who.id)
    if party:
        await tell_party(party, [who.id])
    return {"message": "You left the crew."}


@router.post("/party/kick")
async def kick(body: ByAccount, who: Caller = Depends(caller)) -> dict:
    async with db.tx() as s:
        party = await party_of(s, who.id, lock=True)
        if party is None or party.leader_id != who.id or body.account == who.id:
            raise Refused(403, "not_leader", "Only the crew's leader can do that.")
        await not_queued(s, party, who.id)
        await s.execute(delete(db.PartyMember).where(db.PartyMember.account_id == body.account, db.PartyMember.party_id == party.id))
    await tell_party(party.id, [body.account])
    return {"message": "Removed from the crew."}


@router.post("/party/invite")
async def invite(body: ByAccount, who: Caller = Depends(verified)) -> dict:
    limit(f"invite:{who.id}", 20, 60)
    async with db.tx() as s:
        party = await party_of(s, who.id)
        if party is None:
            raise Refused(409, "no_party", "Start a crew first.")
        if body.account not in await friend_ids(s, who.id):
            raise Refused(403, "not_friends", "You can only invite friends; give anyone else the code.")
        name = (await callsigns(s, [who.id])).get(who.id, "?")
    sent = await hub.tell(body.account, {"t": "party.invite", "from": name, "code": party.code, "preset": party.preset})
    return {"message": "Invited." if sent else "They aren't online."}


@router.post("/party/team")
async def team(body: Team, who: Caller = Depends(caller)) -> dict:
    async with db.tx() as s:
        party = await party_of(s, who.id, lock=True)
        if party is None or party.preset is None or PRESETS[party.preset].teams != 2:
            raise Refused(409, "no_lobby", "That only means something in a lobby with two sides.")
        if [m.team for m in await members_of(s, party) if m.account_id != who.id].count(body.team) >= PRESETS[party.preset].team_size:
            raise Refused(409, "full", "That side is full.")
        await s.execute(update(db.PartyMember).where(db.PartyMember.account_id == who.id).values(team=body.team))
    await tell_party(party.id)
    return {"message": "Changed sides."}
