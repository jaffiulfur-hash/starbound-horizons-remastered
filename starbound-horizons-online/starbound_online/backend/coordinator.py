"""Queues, ready checks, launching, signaling and host changes.

The database holds everything that has to survive a restart (tickets, matches, who hosts, which generation). Only live
connections and votes about a lost host are in memory, and both come back by themselves when clients reconnect.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import logging
import re
import secrets
import time
import uuid
from datetime import timedelta
from typing import Any

from sqlalchemy import func, select, text, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from .. import BUILD
from ..content import HULLS
from ..protocol import tickets, wire
from ..simulation.presets import PRESETS, Preset
from . import db
from .config import geography, progression, settings
from .errors import Refused
from .hub import hub
from ..logs import log
from .matchmaking import Group, HostCandidate, Seeker, elect_host, find_groups
from .pilots import flight_problem
from .security import ticket_key, ticket_public
from .settlement import season_entry
from .social import blocked_pairs, members_of, party_of

MATCH_SECONDS = {"blackout": 420, "heist": 540}
WORKER_FRESH = 15
CANDIDATE = re.compile(r"^a=candidate:.*? typ (\w+)(.*)$", re.M)
MAX_SDP = 12_000


# --- seasons ---
async def current_season(s: AsyncSession) -> db.Season:
    """The season now; a new one follows by itself when the last has ended."""
    t = db.now()
    season = await s.scalar(select(db.Season).where(db.Season.starts_at <= t, db.Season.ends_at > t).order_by(db.Season.id.desc()).limit(1))
    if season is None:
        await s.execute(text("select pg_advisory_xact_lock(7001)"))
        season = await s.scalar(select(db.Season).where(db.Season.starts_at <= t, db.Season.ends_at > t).order_by(db.Season.id.desc()).limit(1))
    if season is None:
        number = (await s.scalar(select(func.count()).select_from(db.Season)) or 0) + 1
        season = db.Season(name=f"Season {number}", starts_at=t, ends_at=t + timedelta(days=90))
        s.add(season)
        await s.flush()
    return season


# --- the workers, as the backend sees them ---
class Workers:
    """Control connections from match workers. Their capacity is in the database, for the matchmaker."""

    def __init__(self) -> None:
        self.links: dict[str, Any] = {}

    async def tell(self, worker_id: str | None, message: dict) -> bool:
        link = self.links.get(worker_id or "")
        if link is None:
            return False
        try:
            await link.send_json(message)
            return True
        except Exception as error:  # a worker that went away; its matches time out
            log("workers", "send failed", logging.WARNING, worker=worker_id, kind=type(error).__name__)
            return False

    async def free(self, s: AsyncSession, region: str) -> db.WorkerNode | None:
        rows = await s.scalars(select(db.WorkerNode).where(
            db.WorkerNode.region == region, db.WorkerNode.build == BUILD, db.WorkerNode.active < db.WorkerNode.capacity,
            db.WorkerNode.seen_at > db.now() - timedelta(seconds=WORKER_FRESH)).order_by(db.WorkerNode.active, db.WorkerNode.id))
        return next((w for w in rows if w.id in self.links), None)


workers = Workers()


# --- queueing ---
async def eligibility(s: AsyncSession, preset: Preset, members: list[tuple[db.Account, db.Character]], build: str) -> list[str]:
    """Every reason this crew can't queue, in words for the crew."""
    why = []
    if build != BUILD:
        why.append(f"Your game is {build}; the servers run {BUILD}. Update to play.")
    if len(members) > (preset.team_size if preset.teams == 2 else preset.seats):
        why.append(f"{preset.name} takes a crew of at most {preset.team_size}; yours has {len(members)}.")
    strict = {a.country for a, _ in members if a.strict}
    if len(strict) > 1:
        why.append("Two of you ask for only your own country's pool, and they differ: " + " and ".join(sorted(strict)) + ".")
    for account, pilot in members:
        if account.verified_at is None:
            why.append(f"{pilot.callsign} hasn't confirmed an email address.")
        problem, _, _ = await flight_problem(s, pilot, preset.key == "ranked")
        if problem:
            why.append(f"{pilot.callsign}'s ship isn't ready: {problem}.")
    return why


async def crew_of(s: AsyncSession, who: uuid.UUID, character: uuid.UUID) -> tuple[db.Party | None, list[tuple[db.Account, db.Character]]]:
    party = await party_of(s, who, lock=True)
    pairs = [(m.account_id, m.character_id) for m in await members_of(s, party)] if party else [(who, character)]
    out = []
    for account_id, character_id in pairs:
        account, pilot = await s.get(db.Account, account_id), await s.get(db.Character, character_id)
        if account is None or pilot is None or pilot.account_id != account_id:
            raise Refused(404, "not_found", "You have no such pilot.")
        out.append((account, pilot))
    return party, out


async def enqueue(who: uuid.UUID, character: uuid.UUID, preset_key: str, build: str, fill: bool) -> dict:
    preset = PRESETS.get(preset_key)
    if preset is None:
        raise Refused(422, "bad_preset", "There is no such mode.")
    try:
        async with db.tx() as s:
            party, crew = await crew_of(s, who, character)
            if party and party.leader_id != who:
                raise Refused(403, "not_leader", "Only the crew's leader can start the queue.")
            if party and party.preset:
                raise Refused(409, "lobby", "This is a private lobby: start it from there, or leave it.")
            why = await eligibility(s, preset, crew, build)
            if len(crew) < preset.min_pilots and not fill and preset.teams == 1:
                why.append(f"{preset.name} needs at least {preset.min_pilots} pilots, or allow others to join.")
            if why:
                raise Refused(409, "ineligible", why[0], reasons=why)
            accounts = [a for a, _ in crew]
            if await s.scalar(select(db.Participant.match_id).where(db.Participant.account_id.in_([a.id for a in accounts]), db.Participant.active).limit(1)):
                raise Refused(409, "in_match", "Someone in your crew is still in a match.")
            leader = next(a for a in accounts if a.id == who)
            strict = next((a for a in accounts if a.strict), None)
            rating = float(progression().raw["rating"]["start"])
            if preset.key == "ranked":
                season = await current_season(s)
                rating = sum([(await season_entry(s, season.id, a.id)).rating for a in accounts]) / len(accounts)
            ticket = db.QueueTicket(id=uuid.uuid4(), leader_id=who, party_id=party.id if party else None, preset=preset_key, build=build,
                                    country=(strict or leader).country, strict=strict is not None, fill=fill, size=len(crew), rating=rating)
            s.add(ticket)
            await s.flush()
            for account, pilot in crew:
                link = hub.links.get(account.id)
                s.add(db.QueueMember(ticket_id=ticket.id, account_id=account.id, character_id=pilot.id, rtts=dict(link.rtts) if link else {}))
            await s.flush()
            shown = show_ticket(ticket)
            ids = [a.id for a in accounts]
    except IntegrityError as error:
        raise Refused(409, "queued", "Someone in your crew is already in a queue.") from error
    await hub.tell_all(ids, {"t": "queue", "ticket": shown})
    return shown


def show_ticket(t: db.QueueTicket) -> dict:
    return {"id": str(t.id), "preset": t.preset, "country": t.country, "strict": t.strict, "size": t.size, "status": t.status, "wide": t.wide,
            "waited": round((db.now() - t.enqueued_at).total_seconds())}


async def my_ticket(s: AsyncSession, account: uuid.UUID, lock: bool = False) -> db.QueueTicket | None:
    query = select(db.QueueTicket).join(db.QueueMember, db.QueueMember.ticket_id == db.QueueTicket.id).where(
        db.QueueMember.account_id == account, db.QueueMember.active)
    return await s.scalar(query.with_for_update(of=db.QueueTicket) if lock else query)


async def ticket_accounts(s: AsyncSession, ticket: uuid.UUID) -> list[uuid.UUID]:
    return list(await s.scalars(select(db.QueueMember.account_id).where(db.QueueMember.ticket_id == ticket)))


async def close_ticket(s: AsyncSession, ticket: db.QueueTicket, status: str) -> list[uuid.UUID]:
    ticket.status = status
    await s.execute(update(db.QueueMember).where(db.QueueMember.ticket_id == ticket.id).values(active=False))
    return await ticket_accounts(s, ticket.id)


async def cancel_queue(account: uuid.UUID) -> bool:
    async with db.tx() as s:
        ticket = await my_ticket(s, account, lock=True)
        if ticket is None or ticket.status != "waiting":
            return False
        accounts = await close_ticket(s, ticket, "cancelled")
    await hub.tell_all(accounts, {"t": "queue", "ticket": None, "reason": "cancelled"})
    return True


async def answer_widen(account: uuid.UUID, accept: bool) -> None:
    """A wider search needs every member's yes; one no settles it."""
    async with db.tx() as s:
        ticket = await my_ticket(s, account, lock=True)
        if ticket is None or ticket.wide != "asked" or ticket.strict:
            raise Refused(409, "not_asked", "There is nothing to agree to right now.")
        accounts = await ticket_accounts(s, ticket.id)
        if not accept:
            ticket.wide = "refused"
        else:
            ticket.consents = sorted({*ticket.consents, str(account)})
            if set(ticket.consents) >= {str(a) for a in accounts}:
                ticket.wide = "yes"
        shown = show_ticket(ticket)
    await hub.tell_all(accounts, {"t": "queue", "ticket": shown})


async def match_once() -> int:
    """One pass of the matchmaker. An advisory lock keeps two backends from doing it at the same time."""
    s_ = settings()
    made, notices = [], []
    async with db.tx() as s:
        if not await s.scalar(text("select pg_try_advisory_xact_lock(7000)")):
            return 0
        t = db.now()
        rows = (await s.scalars(select(db.QueueTicket).where(db.QueueTicket.status == "waiting").with_for_update(skip_locked=True))).all()
        members: dict[uuid.UUID, list[db.QueueMember]] = {}
        for m in await s.scalars(select(db.QueueMember).where(db.QueueMember.ticket_id.in_([r.id for r in rows]))):
            members.setdefault(m.ticket_id, []).append(m)
        waiting: dict[tuple[str, str], list[Seeker]] = {}
        for ticket in rows:
            crew = members.get(ticket.id, [])
            accounts = [m.account_id for m in crew]
            if any(hub.online(a) for a in accounts):
                ticket.seen_at = t
            if (t - ticket.seen_at).total_seconds() > s_.ticket_stale_seconds:
                notices.append((await close_ticket(s, ticket, "expired"), {"t": "queue", "ticket": None, "reason": "expired"}))
                continue
            for m in crew:  # fresh measurements, if there are any
                link = hub.links.get(m.account_id)
                if link and link.rtts and link.rtts != m.rtts:
                    m.rtts = dict(link.rtts)
            waited = (t - ticket.enqueued_at).total_seconds()
            country = geography().countries.get(ticket.country)
            if country is None:
                notices.append((await close_ticket(s, ticket, "expired"), {"t": "queue", "ticket": None, "reason": "pool closed"}))
                continue
            rtts = {r: max(m.rtts.get(r, 250.0) for m in crew) for r in (country.region, *country.wider)}
            if ticket.wide == "no" and not ticket.strict and country.wider and waited >= s_.widen_seconds and PRESETS[ticket.preset].seats > 1:
                ticket.wide = "asked"
                offer = [{"region": r, "name": geography().regions[r].name, "ping": round(rtts[r])} for r in country.wider]
                notices.append((accounts, {"t": "queue.widen", "regions": offer, "ticket": show_ticket(ticket)}))
            seeker = Seeker(ticket.id, tuple(sorted(accounts)), ticket.country, ticket.strict, ticket.wide == "yes", ticket.fill, ticket.rating,
                            waited, rtts)
            waiting.setdefault((ticket.preset, ticket.build), []).append(seeker)
        blocked = await blocked_pairs(s, [m.account_id for crew in members.values() for m in crew])
        for (preset_key, build), seekers in waiting.items():
            for group in find_groups(preset_key, seekers, geography(), blocked, s_.fill_seconds):
                worker = await workers.free(s, group.region)
                if PRESETS[preset_key].authority == "worker" and worker is None:
                    ids = [a for g in group.seekers for a in g.accounts]
                    notices.append((ids, {"t": "queue.capacity", "message": "Opponents found. Waiting for a free match server."}))
                    continue  # ranked play waits for a server; it is never handed to a pilot
                characters = {m.account_id: m.character_id for g in group.seekers for m in members[g.id]}
                async with s.begin_nested():
                    made.append(await make_match(s, preset_key, build, group, characters, worker, [str(g.id) for g in group.seekers]))
                    for g in group.seekers:
                        ticket = await s.get(db.QueueTicket, g.id)
                        assert ticket is not None
                        await close_ticket(s, ticket, "matched")
    for accounts, message in notices:
        await hub.tell_all(accounts, message)
    for match_id in made:
        await announce(match_id)
    return len(made)


# --- making and launching a match ---
async def make_match(s: AsyncSession, preset_key: str, build: str, group: Group, characters: dict[uuid.UUID, uuid.UUID],
                     worker: db.WorkerNode | None, tickets_: list[str], private: bool = False) -> uuid.UUID:
    """Reserve everyone's seat. The unique index on active seats refuses anyone who already has one."""
    preset = PRESETS[preset_key]
    season = await current_season(s)
    roster, seats, slot = [], [], 0
    match_id = uuid.uuid4()
    # Slots go round the sides in turn: 0 and 2 on one, 1 and 3 on the other.
    order = [(team, accounts[i]) for i in range(max(map(len, group.teams))) for team, accounts in enumerate(group.teams) if i < len(accounts)]
    for team, account_id in order:
        pilot = await s.get(db.Character, characters[account_id])
        assert pilot is not None
        ranked = preset.key == "ranked"
        problem, hull, modules = await flight_problem(s, pilot, ranked)
        if problem:
            raise Refused(409, "ineligible", f"{pilot.callsign}'s ship isn't ready: {problem}.")
        assert hull in HULLS
        roster.append({"slot": slot, "team": team, "callsign": pilot.callsign, "hull": hull, "modules": modules,
                       "skills": [] if ranked else list(pilot.skills), "paint": pilot.paint})
        seats.append(db.Participant(match_id=match_id, slot=slot, account_id=account_id, character_id=pilot.id, team=team))
        slot += 1
    accounts = list(await s.scalars(select(db.Account).where(db.Account.id.in_([a for _, a in order]))))
    friends = private or len(group.seekers) == 1  # everyone chose everyone
    relay_only = not friends or any(a.connection == "relay" for a in accounts)
    config = {"match": str(match_id), "preset": preset_key, "seed": secrets.randbits(48), "roster": roster, "build": build}
    verified = preset.rewards and worker is not None
    match = db.Match(id=match_id, preset=preset_key, build=build, seed=config["seed"], country=group.country, region=group.region,
                     worker_id=worker.id if verified and worker else None, config=config, tickets=tickets_, private=private, verified=verified,
                     relay_only=relay_only, season_id=season.id if verified else None, generation=1,
                     deadline=db.now() + timedelta(seconds=settings().ready_seconds))
    if len(seats) == 1:
        seats[0].ready = True  # nobody to wait for
    s.add(match)
    await s.flush()
    match.host_slot = choose_host(match, seats) or 0
    s.add_all(seats)
    await s.flush()
    if worker is not None and verified:
        worker.active += 1  # held until its next report
    return match_id


def choose_host(match: db.Match, seats: list[db.Participant], without: int | None = None) -> int | None:
    candidates = []
    for seat in seats:
        link = hub.links.get(seat.account_id)
        if seat.slot != without and link is not None:
            candidates.append(HostCandidate(seat.slot, link.rtts.get(match.region, 250.0), link.loss, link.drops, link.cpu, link.relay_ok))
    return elect_host(candidates)


async def load(s: AsyncSession, match_id: uuid.UUID, lock: bool = False) -> tuple[db.Match, list[db.Participant]]:
    match = await s.get(db.Match, match_id, with_for_update=lock)
    if match is None:
        raise Refused(404, "not_found", "No such match.")
    seats = (await s.scalars(select(db.Participant).where(db.Participant.match_id == match_id).order_by(db.Participant.slot))).all()
    return match, list(seats)


async def announce(match_id: uuid.UUID) -> None:
    async with db.tx() as s:
        match, seats = await load(s, match_id)
    if all(p.ready for p in seats):
        await launch(match_id)
        return
    region = geography().regions[match.region]
    message = {"t": "match.ready", "match": str(match.id), "preset": match.preset, "country": match.country, "region": region.name,
               "seconds": settings().ready_seconds, "verified": match.verified, "relay_only": match.relay_only,
               "ready": [bool(p.ready) for p in seats], "names": [r["callsign"] for r in match.config["roster"]]}
    await hub.tell_all([p.account_id for p in seats], message)


async def answer_ready(account: uuid.UUID, match_id: uuid.UUID, yes: bool) -> None:
    async with db.tx() as s:
        match, seats = await load(s, match_id, lock=True)
        seat = next((p for p in seats if p.account_id == account), None)
        if seat is None:
            raise Refused(404, "not_found", "No such match.")
        if match.status != "ready":
            return
        seat.ready = yes
        everyone = all(p.ready for p in seats)
    if not yes:
        await call_off(match_id, "Someone declined.")
    elif everyone:
        await launch(match_id)
    else:
        await hub.tell_all([p.account_id for p in seats], {"t": "match.readied", "match": str(match_id), "ready": [bool(p.ready) for p in seats]})


async def call_off(match_id: uuid.UUID, why: str) -> None:
    """A ready check failed. Whoever was ready goes back to their old place in the queue; whoever wasn't leaves it."""
    back, out = [], []
    async with db.tx() as s:
        match, seats = await load(s, match_id, lock=True)
        if match.status != "ready":
            return
        match.status, match.reason, match.ended_at = "aborted", why, db.now()
        ready = {p.account_id for p in seats if p.ready}
        for p in seats:
            p.active = False
        await s.flush()
        for ticket_id in match.tickets:
            ticket = await s.get(db.QueueTicket, uuid.UUID(ticket_id), with_for_update=True)
            assert ticket is not None
            accounts = await ticket_accounts(s, ticket.id)
            if set(accounts) <= ready:
                try:
                    async with s.begin_nested():
                        await s.execute(update(db.QueueMember).where(db.QueueMember.ticket_id == ticket.id).values(active=True))
                        ticket.status, ticket.seen_at = "waiting", db.now()
                    back.append((accounts, show_ticket(ticket)))
                    continue
                except IntegrityError:
                    pass  # they queued for something else in the meantime
            out.append(accounts)
    everyone = [p.account_id for p in seats]
    await hub.tell_all(everyone, {"t": "match.closed", "match": str(match_id), "reason": why})
    for accounts, shown in back:
        await hub.tell_all(accounts, {"t": "queue", "ticket": shown, "reason": "back in the queue"})
    for accounts in out:
        await hub.tell_all(accounts, {"t": "queue", "ticket": None, "reason": "ready check missed"})


def ice_servers() -> list[dict]:
    """STUN and TURN, with TURN credentials that expire and don't name the account."""
    s = settings()
    out: list[dict] = [{"urls": [u.strip()]} for u in s.stun_urls.split(",") if u.strip()]
    urls = [u.strip() for u in s.turn_urls.split(",") if u.strip()]
    if urls and s.turn_secret:
        name = f"{int(time.time()) + s.turn_seconds}:{secrets.token_hex(6)}"
        password = base64.b64encode(hmac.new(s.turn_secret.encode(), name.encode(), hashlib.sha1).digest()).decode()
        out.append({"urls": urls, "username": name, "credential": password})
    return out


async def launch(match_id: uuid.UUID) -> None:
    async with db.tx() as s:
        match, seats = await load(s, match_id, lock=True)
        if match.status != "ready":
            return
        match.status, match.deadline = "launching", db.now() + timedelta(seconds=settings().launch_seconds)
        host = choose_host(match, seats)
        match.host_slot = host if host is not None else match.host_slot
    if match.worker_id and not await workers.tell(match.worker_id, allocation(match, seats)):
        await abort(match_id, "The match server went away.")
        return
    for seat in seats:
        await hub.tell(seat.account_id, await launch_message(match, seat))
    log("coordinator", "match launched", match=str(match_id), preset=match.preset, region=match.region, verified=match.verified,
        relay_only=match.relay_only)


def allocation(match: db.Match, seats: list[db.Participant]) -> dict:
    return {"t": "allocate", "match": str(match.id), "config": match.config, "generation": match.generation, "host": match.host_slot,
            "authority": PRESETS[match.preset].authority == "worker", "accounts": {str(p.slot): str(p.account_id) for p in seats},
            "rejoin": settings().rejoin_seconds}


async def launch_message(match: db.Match, seat: db.Participant, rejoin: bool = False) -> dict:
    """Everything one pilot needs to take part. Tickets name the pilot, the seat, the exact match and how long they last."""
    worker_url = None
    if match.worker_id:
        async with db.tx() as s:
            node = await s.get(db.WorkerNode, match.worker_id)
            worker_url = node.url if node else None
    dedicated = PRESETS[match.preset].authority == "worker"
    role = "pilot" if dedicated else "host" if seat.slot == match.host_slot else "peer"
    common = {"account": str(seat.account_id), "match": str(match.id), "slot": seat.slot, "role": role, "build": match.build,
              "roster": wire.config_digest(match.config), "generation": match.generation}
    region = geography().regions[match.region]
    return {"t": "match.launch", "match": str(match.id), "config": match.config, "slot": seat.slot, "generation": match.generation,
            "host": match.host_slot, "dedicated": dedicated, "verified": match.verified, "relay_only": match.relay_only, "private": match.private,
            "country": match.country, "region": region.name, "location": region.location, "rejoin": rejoin, "started": match.started_at is not None,
            "ice": [] if dedicated else ice_servers(), "public_key": ticket_public(), "worker_url": worker_url,
            "peer_ticket": None if dedicated else tickets.issue(ticket_key(), tickets.PEER, **common),
            "worker_ticket": tickets.issue(ticket_key(), tickets.WORKER, **common) if match.worker_id else None}


async def rejoin(account: uuid.UUID) -> dict | None:
    """A pilot coming back: fresh tickets for the match they still have a seat in."""
    async with db.tx() as s:
        seat = await s.scalar(select(db.Participant).where(db.Participant.account_id == account, db.Participant.active))
        match = await s.get(db.Match, seat.match_id) if seat else None
    if match is None or seat is None or match.status not in ("launching", "active"):
        return None
    return await launch_message(match, seat, rejoin=True)


async def started(match_id: uuid.UUID, account: uuid.UUID | None) -> None:
    """The host (or the worker, with ``account`` None) says play has begun."""
    async with db.tx() as s:
        match, seats = await load(s, match_id, lock=True)
        if account is not None and (match.verified or seats[match.host_slot].account_id != account):
            return
        if match.status == "launching":
            match.status, match.started_at = "active", db.now()
            match.deadline = db.now() + timedelta(seconds=MATCH_SECONDS[PRESETS[match.preset].mode] + 90)


async def practice_over(match_id: uuid.UUID, account: uuid.UUID) -> None:
    """A practice match ended. It leaves no rewards, records or rating, so the host's word is enough to close it."""
    async with db.tx() as s:
        match, seats = await load(s, match_id, lock=True)
        if match.verified or match.status != "active" or seats[match.host_slot].account_id != account:
            return
        match.status, match.ended_at = "practice", db.now()
        for p in seats:
            p.active = False
    await hub.tell_all([p.account_id for p in seats], {"t": "match.closed", "match": str(match_id), "reason": "practice"})


async def give_up(match_id: uuid.UUID, account: uuid.UUID) -> None:
    """A pilot leaves a match for good, on purpose."""
    async with db.tx() as s:
        match, seats = await load(s, match_id, lock=True)
        seat = next((p for p in seats if p.account_id == account and p.active), None)
        if seat is None:
            return
        rest = [p for p in seats if p.active and p is not seat]
        seat.abandoned, seat.active = True, False
    if match.status == "ready":
        await call_off(match_id, "Someone left.")
    elif not rest and not match.verified:
        await abort(match_id, "Everyone left.")
    else:
        await workers.tell(match.worker_id, {"t": "left", "match": str(match_id), "slot": seat.slot})
        await hub.tell_all([p.account_id for p in rest], {"t": "match.left", "match": str(match_id), "slot": seat.slot})


async def abort(match_id: uuid.UUID, why: str) -> None:
    """End a match with no result: no rewards, no losses, nothing invented."""
    async with db.tx() as s:
        match, seats = await load(s, match_id, lock=True)
        if match.status not in ("ready", "launching", "active"):
            return
        match.status, match.reason, match.ended_at = "aborted", why[:80], db.now()
        for p in seats:
            p.active = False
    votes.pop(match_id, None)
    marks.pop(match_id, None)
    await workers.tell(match.worker_id, {"t": "cancel", "match": str(match_id)})
    await hub.tell_all([p.account_id for p in seats], {"t": "match.closed", "match": str(match_id), "reason": why})
    log("coordinator", "match aborted", match=str(match_id), reason=why)


# --- signaling ---
def check_description(desc: object, relay_only: bool) -> dict:
    """Refuse anything but a plausible description, and any address but a relay's in a relay-only match."""
    if not isinstance(desc, dict) or desc.get("type") not in ("offer", "answer") or not isinstance(desc.get("sdp"), str):
        raise Refused(422, "bad_signal", "That isn't a connection description.")
    sdp = desc["sdp"]
    if len(sdp) > MAX_SDP or "a=fingerprint:" not in sdp:
        raise Refused(422, "bad_signal", "That isn't a connection description.")
    if relay_only:
        for kind, rest in CANDIDATE.findall(sdp):
            related = re.search(r"raddr (\S+)", rest)
            if kind != "relay" or (related and related.group(1) not in ("0.0.0.0", "::")):
                raise Refused(403, "relay_only", "This match uses relays only; a direct address was offered.")
    return {"type": desc["type"], "sdp": sdp}


async def signal(account: uuid.UUID, message: dict) -> None:
    """Pass a connection description between the host and one other pilot in the same match and generation."""
    async with db.tx() as s:
        match, seats = await load(s, uuid.UUID(str(message.get("match"))))
    me = next((p for p in seats if p.account_id == account and p.active), None)
    to = next((p for p in seats if p.slot == message.get("to") and p.active), None)
    if me is None or to is None or me is to or match.status not in ("launching", "active") or PRESETS[match.preset].authority == "worker":
        raise Refused(403, "forbidden", "You can't signal that pilot.")
    if message.get("generation") != match.generation or match.host_slot not in (me.slot, to.slot):
        raise Refused(409, "stale", "The host has changed since.")
    desc = check_description(message.get("desc"), match.relay_only)
    await hub.tell(to.account_id, {"t": "signal", "match": str(match.id), "generation": match.generation, "from": me.slot, "desc": desc})


# --- a lost host ---
votes: dict[uuid.UUID, dict[int, tuple[int, str]]] = {}  # match -> slot -> (their last checkpoint's tick, its digest)
marks: dict[uuid.UUID, dict[int, str]] = {}  # practice matches: tick -> digest of each checkpoint the host announced


async def mark_checkpoint(account: uuid.UUID, match_id: uuid.UUID, generation: int, tick: int, digest: str) -> None:
    async with db.tx() as s:
        match, seats = await load(s, match_id)
    if match.generation == generation and seats[match.host_slot].account_id == account and match.status == "active" and len(digest) <= 64:
        known = marks.setdefault(match_id, {})
        known[tick] = digest
        for old in sorted(known)[:-10]:
            del known[old]


async def host_lost(account: uuid.UUID, match_id: uuid.UUID, generation: int, tick: int, digest: str) -> None:
    """A pilot can't hear the host. With enough of them saying so, someone else takes over, or the match closes."""
    outgoing = []
    async with db.tx() as s:
        match, seats = await load(s, match_id, lock=True)
        me = next((p for p in seats if p.account_id == account and p.active), None)
        if me is None or match.status != "active" or match.generation != generation or me.slot == match.host_slot:
            return
        given = votes.setdefault(match_id, {})
        given[me.slot] = (tick, digest)
        host_online = hub.online(seats[match.host_slot].account_id)
        others = [p for p in seats if p.active and p.slot != match.host_slot and hub.online(p.account_id)]
        if len([p for p in others if p.slot in given]) * 2 <= len(others) * (1 if host_online else 0.5):
            return
        # In a verified match the worker holds the checkpoint. In practice, only one the old host had announced will do.
        known = marks.get(match_id, {})
        able = [p for p in others if match.verified or (p.slot in given and known.get(given[p.slot][0]) == given[p.slot][1])]
        chosen = choose_host(match, able, without=match.host_slot)
        votes.pop(match_id, None)
        if chosen is None:
            why = "The host was lost and nobody had a checkpoint that could be confirmed."
        else:
            why = ""
            match.generation += 1
            match.host_slot = chosen
            message = {"t": "match.host", "match": str(match_id), "generation": match.generation, "host": chosen,
                       "checkpoint": None if match.verified else given[chosen][0], "ice": ice_servers(),
                       "online": [p.slot for p in others]}
            for p in seats:
                if p.active:
                    role = "host" if p.slot == chosen else "peer"
                    ticket = tickets.issue(ticket_key(), tickets.PEER, account=str(p.account_id), match=str(match_id), slot=p.slot, role=role,
                                           build=match.build, roster=wire.config_digest(match.config), generation=match.generation)
                    outgoing.append((p.account_id, {**message, "peer_ticket": ticket}))
    for account_id, note in outgoing:
        await hub.tell(account_id, note)
    if why:
        await abort(match_id, why)
    else:
        await workers.tell(match.worker_id, {"t": "host", "match": str(match_id), "generation": match.generation, "host": match.host_slot})
        log("coordinator", "host changed", match=str(match_id), generation=match.generation)


# --- lobbies ---
async def start_lobby(who: uuid.UUID, build: str) -> dict:
    async with db.tx() as s:
        party, crew = await crew_of(s, who, uuid.UUID(int=0)) if await party_of(s, who) else (None, [])
        if party is None or party.preset is None:
            raise Refused(409, "no_lobby", "Make a private lobby first.")
        if party.leader_id != who:
            raise Refused(403, "not_leader", "Only the lobby's leader can start it.")
        preset = PRESETS[party.preset]
        members = await members_of(s, party)
        teams = tuple(tuple(m.account_id for m in members if m.team == team) for team in range(preset.teams))
        why = [w for w in await eligibility(s, Preset(**{**preset.__dict__, "team_size": preset.seats}), crew, build)]
        if len(members) < preset.min_pilots or (preset.teams == 2 and any(len(t) != preset.team_size for t in teams)):
            why.append(f"{preset.name} needs " + (f"{preset.team_size} on each side." if preset.teams == 2 else f"{preset.min_pilots} pilots."))
        if why:
            raise Refused(409, "ineligible", why[0], reasons=why)
        leader = next(a for a, _ in crew if a.id == who)
        country = geography().countries[leader.country]
        seeker = Seeker(uuid.uuid4(), tuple(m.account_id for m in members), leader.country, False, False, False, 1200, 0)
        worker = await workers.free(s, country.region) if preset.rewards and preset.teams == 1 else None  # private heists are practice
        try:
            async with s.begin_nested():
                match_id = await make_match(s, preset.key, build, Group((seeker,), teams, leader.country, country.region, False),
                                            {m.account_id: m.character_id for m in members}, worker, [], private=True)
        except IntegrityError as error:
            raise Refused(409, "in_match", "Someone here is still in a match.") from error
    await announce(match_id)
    return {"match": str(match_id)}


# --- keeping house ---
async def sweep() -> None:
    """Close whatever ran past its deadline, and follow up on workers that vanished."""
    async with db.tx() as s:
        t = db.now()
        late = [(m.id, m.status) for m in await s.scalars(select(db.Match).where(db.Match.status.in_(("ready", "launching", "active")), db.Match.deadline < t))]
        lost = [m for m in await s.scalars(select(db.Match.id).join(db.WorkerNode, db.WorkerNode.id == db.Match.worker_id).where(
            db.Match.status.in_(("launching", "active")), db.WorkerNode.seen_at < t - timedelta(seconds=90)))]
    for match_id, status in late:
        if status == "ready":
            await call_off(match_id, "Not everyone was ready in time.")
        else:
            await abort(match_id, "The match didn't start." if status == "launching" else "The match ran past its time.")
    for match_id in lost:
        await abort(match_id, "The match server was lost.")


async def run_forever(stop: asyncio.Event) -> None:
    n = 0
    while not stop.is_set():
        try:
            await match_once()
            if n % 3 == 0:
                await sweep()
        except Exception as error:  # one bad pass must not stop the queue
            log("coordinator", "matchmaker pass failed", logging.ERROR, kind=type(error).__name__, detail=str(error)[:300])
        n += 1
        try:
            await asyncio.wait_for(stop.wait(), 1.0)
        except TimeoutError:
            pass


