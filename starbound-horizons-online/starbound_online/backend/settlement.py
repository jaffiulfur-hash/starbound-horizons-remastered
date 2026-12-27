"""Turning a verified result into rewards, records and ratings: exactly once, all together.

Everything for a match commits in one transaction. The match row is locked first, and each reward's ledger key is unique, so
a result that arrives again (a retry, a restarted worker) finds the receipts already written and returns them.
"""

from __future__ import annotations

import hashlib
import json
import logging
import uuid

from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession

from ..content import MATERIALS, PAINTS
from ..simulation.presets import PRESETS
from . import db
from .config import progression
from .errors import Refused
from ..logs import log
from .pilots import change_credits, change_stack

OUTCOMES = {"blackout": {"success", "partial", "destroyed", "timeout"}, "heist": {"win", "draw", "forfeit", "abandoned"}}


def digest(result: dict) -> str:
    return hashlib.sha256(json.dumps(result, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def rewards(preset: str, result: dict, pilot: dict) -> tuple[int, int, dict[str, int]]:
    """``(xp, credits, materials)`` one pilot earned. A pilot who left for good earns nothing."""
    if pilot["left"]:
        return 0, 0, {}
    p = progression().raw
    if PRESETS[preset].mode == "heist":
        r, outcome = p["heist"], result["outcome"]
        won = outcome in ("win", "forfeit") and pilot["team"] == result["winner"]
        how = "win" if won else "draw" if outcome == "draw" else "loss"
        xp = r[how] + r["delivery"] * pilot["deliveries"] + r["assist"] * pilot["assists"] + r["kill"] * pilot["kills"]
        return round(xp), r[f"credits_{how}"], {}
    r = p["blackout"]
    share = r["solo"] if preset == "blackout_solo" else 1.0
    crew = pilot["crew_rescues"]
    xp = (r["rescue"] * pilot["rescues"] + r["crew_rescue"] * crew + r["scan"] * pilot["scans"] + r["kill"] * pilot["kills"]
          + r["restart"] * pilot["restarts"] + r["repair"] * pilot["repair"] + r["escort"] * pilot["escort"]
          + r["extracted"] * pilot["extracted"] + r["success"] * (result["outcome"] == "success"))
    credits = (r["credits_per_rescue"] * crew + pilot["bonus"]) if pilot["extracted"] else 0
    return round(xp * share), round(credits * share), {k: int(pilot[k]) for k in MATERIALS if pilot[k] > 0}


def rating_changes(entries: dict[int, tuple[int, float, int]], winner: int, left: set[int]) -> dict[int, float]:
    """Slot -> rating change. ``entries``: slot -> (team, rating, games played). ``winner``: a team, or -1 for a draw."""
    r = progression().raw["rating"]
    mean = {}
    for team in (0, 1):
        ratings = [rating for t, rating, _ in entries.values() if t == team]
        mean[team] = sum(ratings) / len(ratings)
    out = {}
    for slot, (team, _, games) in entries.items():
        expected = 1 / (1 + 10 ** ((mean[1 - team] - mean[team]) / 400))
        score = 0.5 if winner < 0 else float(team == winner)
        k = r["k_placement"] if games < r["placements"] else r["k"]
        change = k * (score - expected)
        if slot in left:
            change = min(change, k * (0 - expected))  # leaving counts as losing, whatever the others managed
        elif change < 0 and any(entries[o][0] == team for o in left):
            change = 0.0  # nobody pays for a teammate who left
        out[slot] = change
    return out


async def previous_rating(s: AsyncSession, season: int, account: uuid.UUID) -> float:
    """A new season starts halfway between the last one's rating and the middle."""
    start = float(progression().raw["rating"]["start"])
    last = await s.scalar(select(db.SeasonEntry.rating).where(db.SeasonEntry.account_id == account, db.SeasonEntry.season_id < season,
                                                              db.SeasonEntry.games > 0).order_by(db.SeasonEntry.season_id.desc()).limit(1))
    return start if last is None else (last + start) / 2


async def season_entry(s: AsyncSession, season: int, account: uuid.UUID) -> db.SeasonEntry:
    entry = await s.get(db.SeasonEntry, (season, account), with_for_update=True)
    if entry is None:
        entry = db.SeasonEntry(season_id=season, account_id=account, rating=await previous_rating(s, season, account), games=0, wins=0,
                               losses=0, draws=0, rescues=0, extractions=0, country_locked=False, reached_at=db.now(), rescued_at=db.now())
        s.add(entry)
        await s.flush()
    return entry


async def pay(s: AsyncSession, pilot: uuid.UUID, source: str, kind: str, amount: int) -> None:
    s.add(db.Reward(character_id=pilot, source=source, kind=kind, amount=amount))


async def level_up(s: AsyncSession, pilot: db.Character, xp: int) -> list[str]:
    """Add XP, and hand over whatever the new levels unlock (once: the unlock's own key sees to that)."""
    p = progression()
    before = pilot.level
    pilot.xp += xp
    pilot.level = p.level(pilot.xp)
    given = []
    for level in range(before + 1, pilot.level + 1):
        key = p.unlocks.get(level)
        if key is None or await s.get(db.Unlock, (pilot.id, key)) is not None:
            continue
        s.add(db.Unlock(character_id=pilot.id, key=key))
        await pay(s, pilot.id, f"level:{level}", key, 1)
        if not key.startswith("paint:"):
            s.add(db.Item(character_id=pilot.id, def_key=key, source=f"level {level}"))
        else:
            assert key.split(":")[1] in PAINTS
        given.append(key)
    return given


def check_result(match: db.Match, result: dict) -> None:
    preset = PRESETS[match.preset]
    slots = {str(p["slot"]) for p in match.config["roster"]}
    if result.get("outcome") not in OUTCOMES[preset.mode] or set(result.get("pilots", {})) != slots or result.get("winner") not in (-1, 0, 1):
        raise Refused(422, "bad_result", "That isn't a result for this match.")


async def settle(match_id: uuid.UUID, worker_id: str, result: dict, events: list[list]) -> tuple[bool, dict[uuid.UUID, dict]]:
    """Commit a verified result. Returns whether this call did it, and everyone's receipt."""
    given = digest(result)
    async with db.tx() as s:
        match = await s.get(db.Match, match_id, with_for_update=True)
        if match is None:
            raise Refused(404, "not_found", "No such match.")
        seats = list((await s.scalars(select(db.Participant).where(db.Participant.match_id == match_id).order_by(db.Participant.slot))).all())
        if match.status == "settled":
            if match.result_digest != given:
                log("settlement", "a different result for a settled match was refused", logging.WARNING, match=str(match_id), worker=worker_id)
                raise Refused(409, "settled", "This match is already settled with another result.")
            return False, {p.account_id: p.receipt or {} for p in seats}
        if match.worker_id != worker_id or not match.verified:
            raise Refused(403, "forbidden", "This worker isn't verifying that match.")
        if match.status not in ("launching", "active"):
            raise Refused(409, "closed", "This match is closed.")
        check_result(match, result)
        preset = PRESETS[match.preset]
        ranked = match.preset == "ranked"
        left = {p.slot for p in seats if result["pilots"][str(p.slot)]["left"]}
        void = result["outcome"] == "abandoned"
        # Lock every row in one order (by id), so two matches settling at once can't wait on each other.
        pilots = {}
        for pilot_id in sorted(p.character_id for p in seats):
            pilots[pilot_id] = await s.get(db.Character, pilot_id, with_for_update=True)
        entries = {}
        if match.season_id is not None:
            for account in sorted(p.account_id for p in seats):
                entries[account] = await season_entry(s, match.season_id, account)
        changes: dict[int, float] = {}
        if ranked and not void:
            changes = rating_changes({p.slot: (p.team, entries[p.account_id].rating, entries[p.account_id].games) for p in seats},
                                     result["winner"], left)
        t = db.now()
        receipts = {}
        for seat in seats:
            mine, pilot = result["pilots"][str(seat.slot)], pilots[seat.character_id]
            assert pilot is not None
            xp, credits, materials = (0, 0, {}) if void else rewards(match.preset, result, mine)
            source, before = f"match:{match_id}", pilot.level
            got = {}
            if xp:
                await pay(s, pilot.id, source, "xp", xp)
            unlocked = await level_up(s, pilot, xp)
            if credits:
                await change_credits(s, pilot.id, credits)
                await pay(s, pilot.id, source, "credits", credits)
            for key, amount in sorted(materials.items()):
                got[key] = await change_stack(s, pilot.id, key, amount)
                await pay(s, pilot.id, source, key, got[key])
            if not void:
                await count(s, preset.mode, seat, mine, result)
            seat.abandoned = seat.slot in left
            p = progression()
            receipt = {"match": str(match_id), "preset": match.preset, "verified": True, "outcome": result["outcome"], "winner": result["winner"],
                       "score": result["score"], "seconds": round(result["ticks"] / 30), "team": seat.team, "xp": xp, "credits": credits,
                       "materials": got, "level_before": before, "level": pilot.level, "xp_total": pilot.xp, "next_at": p.needed(pilot.level + 1),
                       "level_at": p.needed(pilot.level), "unlocked": unlocked, "next_unlock": p.next_unlock(pilot.level),
                       "left_early": seat.slot in left, "you": mine, "crew": {k: v for k, v in result["pilots"].items()},
                       "names": {str(r["slot"]): r["callsign"] for r in match.config["roster"]}}
            if match.season_id is not None and not void:
                entry = entries[seat.account_id]
                receipt["rating"] = await record_season(s, entry, seat, mine, result, changes.get(seat.slot), t)
            seat.receipt, seat.active = receipt, False
            receipts[seat.account_id] = receipt
        s.add_all(db.MatchEvent(match_id=match_id, tick=int(e[0]), kind=str(e[1])[:16], data=list(e[2:])) for e in events[:400])
        match.status, match.result, match.result_digest, match.ended_at = "settled", result, given, t
    log("settlement", "match settled", match=str(match_id), preset=match.preset, outcome=result["outcome"])
    return True, receipts


async def count(s: AsyncSession, mode: str, seat: db.Participant, mine: dict, result: dict) -> None:
    career = await s.get(db.Career, seat.character_id, with_for_update=True)
    if career is None:
        career = db.Career(character_id=seat.character_id)
        s.add(career)
        await s.flush()
    if mode == "heist":
        if result["outcome"] == "draw" and not mine["left"]:
            career.pvp_draws += 1
        elif seat.team == result["winner"] and not mine["left"]:
            career.pvp_wins += 1
        else:
            career.pvp_losses += 1
        career.deliveries += int(mine["deliveries"])
        career.assists += int(mine["assists"])
    else:
        career.pve_runs += 1
        career.pve_completed += bool(mine["extracted"])
        career.rescues += int(mine["rescues"])
        career.extractions += bool(mine["extracted"])
        career.repairs += int(mine["repair"])
        career.restarts += int(mine["restarts"])


async def record_season(s: AsyncSession, entry: db.SeasonEntry, seat: db.Participant, mine: dict, result: dict, change: float | None,
                        at: object) -> dict | None:
    """Season totals. The first result that counts locks the country the pilot chose to stand for."""
    entry.character_id = seat.character_id
    entry.country_locked = True
    if change is None:
        if "rescues" in mine and mine["rescues"] and result["outcome"] in OUTCOMES["blackout"]:
            entry.rescued_at = at  # type: ignore[assignment]
            entry.rescues += int(mine["rescues"])
        entry.extractions += bool(mine.get("extracted"))
        return None
    before, placements = entry.rating, progression().raw["rating"]["placements"]
    entry.rating = max(100.0, before + change)
    entry.games += 1
    if result["outcome"] == "draw" and not mine["left"]:
        entry.draws += 1
    elif seat.team == result["winner"] and not mine["left"]:
        entry.wins += 1
    else:
        entry.losses += 1
    entry.reached_at = at  # type: ignore[assignment]
    return {"before": round(before), "after": round(entry.rating), "games": entry.games, "placements": placements, "placed": entry.games >= placements}


async def recalculate(season_id: int, actor: str) -> dict:
    """Work a season's table out again from its settled matches, leaving out invalidated ones. Audited."""
    async with db.tx() as s:
        await s.execute(text("select pg_advisory_xact_lock(7002)"))
        old = {e.account_id: e for e in await s.scalars(select(db.SeasonEntry).where(db.SeasonEntry.season_id == season_id).with_for_update())}
        before = {a: (e.rating, e.games, e.wins, e.rescues) for a, e in old.items()}
        for account, e in old.items():
            e.rating, e.games, e.wins, e.losses, e.draws = await previous_rating(s, season_id, account), 0, 0, 0, 0
            e.rescues, e.extractions = 0, 0
        await s.flush()
        matches = (await s.scalars(select(db.Match).where(db.Match.season_id == season_id, db.Match.status == "settled",
                                                          db.Match.invalidated_at.is_(None)).order_by(db.Match.ended_at, db.Match.id))).all()
        for match in matches:
            result = match.result or {}
            if result.get("outcome") == "abandoned":
                continue
            seats = (await s.scalars(select(db.Participant).where(db.Participant.match_id == match.id))).all()
            left = {p.slot for p in seats if result["pilots"][str(p.slot)]["left"]}
            entries = {p.slot: old[p.account_id] for p in seats}
            changes = rating_changes({p.slot: (p.team, entries[p.slot].rating, entries[p.slot].games) for p in seats},
                                     result["winner"], left) if match.preset == "ranked" else {}
            for p in seats:
                await record_season(s, entries[p.slot], p, result["pilots"][str(p.slot)], result, changes.get(p.slot), match.ended_at)
        changed = sum(before[a] != (e.rating, e.games, e.wins, e.rescues) for a, e in old.items())
        detail = {"matches": len(matches), "entries": len(old), "changed": changed}
        s.add(db.Audit(actor=actor, action="recalculate", target=f"season:{season_id}", detail=detail))
    return detail
