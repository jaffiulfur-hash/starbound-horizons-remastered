"""Pilots, their ships and inventory, crafting, and cloud saves. Every route starts from the caller's own rows.

Anything that changes what a pilot owns locks the pilot's row first, so two requests at once take turns.
"""

from __future__ import annotations

import re
import uuid
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sqlalchemy import delete, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from ..content import (HULLS, ITEM_CAPACITY, MODULES, PAINTS, RECIPES, SALVAGE_VALUE, SKILL_LEVELS, SKILLS, SLOTS, STACK_LIMIT,
                       STARTER_HULL, STARTER_LOADOUT, loadout_problem)
from . import db
from .config import progression
from .errors import Refused
from .security import Caller, caller, limit

router = APIRouter(prefix="/pilots", tags=["pilots"])
MAX_PILOTS = 6
CALLSIGN = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9 _-]{1,14})[A-Za-z0-9]$")
SAVE_SCHEMA = 1
HISTORY_KEPT = 10
Slot = Literal["weapon", "shield", "engine", "utility"]


class NewPilot(BaseModel):
    callsign: str


class Equip(BaseModel):
    ship_id: uuid.UUID
    slot: Slot
    item_id: uuid.UUID | None  # None takes out what is there


class Craft(BaseModel):
    recipe: str = Field(max_length=32)


class Salvage(BaseModel):
    item_id: uuid.UUID


class Choice(BaseModel):
    key: str = Field(max_length=32)


class ActiveShip(BaseModel):
    ship_id: uuid.UUID


class RankedLoadout(BaseModel):
    hull: str = Field(max_length=32)
    modules: dict[Slot, str]


# --- cloud saves: what may be in one, and nothing else ---
class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SavedPreferences(Strict):
    palette: Literal["deep", "contrast"] = "deep"
    hud_scale: Annotated[float, Field(ge=0.8, le=1.4)] = 1.0
    aim_line: bool = True
    tips: bool = True


class SavedLoadout(Strict):
    name: str = Field(min_length=1, max_length=20)
    ship_id: uuid.UUID
    modules: dict[Slot, uuid.UUID]


class SaveData(Strict):
    preferences: SavedPreferences = SavedPreferences()
    tutorials: dict[Annotated[str, Field(max_length=16)], bool] = Field(default_factory=dict, max_length=8)
    loadouts: list[SavedLoadout] = Field(default_factory=list, max_length=6)


class PutSave(BaseModel):
    base_revision: int = Field(ge=0)
    schema_version: int
    data: dict[str, Any]


class Restore(BaseModel):
    base_revision: int = Field(ge=0)
    revision: int = Field(ge=1)


async def own(s: AsyncSession, pilot_id: uuid.UUID, who: Caller, lock: bool = False) -> db.Character:
    """The caller's pilot. Somebody else's looks exactly like one that doesn't exist."""
    pilot = await s.get(db.Character, pilot_id, with_for_update=lock)
    if pilot is None or pilot.account_id != who.id:
        raise Refused(404, "not_found", "You have no such pilot.")
    return pilot


async def change_stack(s: AsyncSession, pilot: uuid.UUID, key: str, amount: int) -> int:
    """Add to (or take from) a stack; call with the pilot locked. Returns the change made: a full stack takes no more."""
    row = await s.get(db.Stack, (pilot, key), with_for_update=True)
    have = row.quantity if row else 0
    if have + amount < 0:
        raise Refused(409, "not_enough", f"You need {-amount} {key}; you have {have}.")
    new = min(STACK_LIMIT, have + amount)
    if row is None:
        s.add(db.Stack(character_id=pilot, def_key=key, quantity=new))
    else:
        row.quantity = new
    return new - have


async def change_credits(s: AsyncSession, pilot: uuid.UUID, amount: int) -> None:
    row = await s.get(db.Balance, (pilot, "credits"), with_for_update=True)
    have = row.amount if row else 0
    if have + amount < 0:
        raise Refused(409, "not_enough", f"You need {-amount} credits; you have {have}.")
    if row is None:
        s.add(db.Balance(character_id=pilot, currency="credits", amount=have + amount))
    else:
        row.amount = have + amount


async def item_count(s: AsyncSession, pilot: uuid.UUID) -> int:
    return await s.scalar(select(func.count()).select_from(db.Item).where(db.Item.character_id == pilot)) or 0


def add_ship(s: AsyncSession, pilot: uuid.UUID, hull: str) -> db.Ship:
    ship = db.Ship(id=uuid.uuid4(), character_id=pilot, hull_key=hull)
    s.add(ship)
    return ship


async def fitted(s: AsyncSession, ship: uuid.UUID) -> dict[str, tuple[uuid.UUID, str]]:
    rows = await s.execute(select(db.Loadout.slot, db.Item.id, db.Item.def_key).join(db.Item, db.Item.id == db.Loadout.item_id)
                           .where(db.Loadout.ship_id == ship))
    return {slot: (item, kind) for slot, item, kind in rows}


async def flight_problem(s: AsyncSession, pilot: db.Character, ranked: bool) -> tuple[str, str, dict[str, str]]:
    """``(problem, hull, modules)`` for what this pilot would fly now."""
    if ranked:
        chosen = pilot.ranked_loadout or {"hull": STARTER_HULL, "modules": STARTER_LOADOUT}
        return loadout_problem(chosen["hull"], chosen["modules"]), chosen["hull"], dict(chosen["modules"])
    ship = await s.get(db.Ship, pilot.ship_id) if pilot.ship_id else None
    if ship is None:
        return "no ship chosen", STARTER_HULL, {}
    modules = {slot: kind for slot, (_, kind) in (await fitted(s, ship.id)).items()}
    missing = [slot for slot in SLOTS if slot not in modules]
    problem = f"the {missing[0]} slot is empty" if missing else loadout_problem(ship.hull_key, modules)
    return problem, ship.hull_key, modules


async def describe(s: AsyncSession, pilot: db.Character) -> dict:
    p = progression()
    ships = (await s.scalars(select(db.Ship).where(db.Ship.character_id == pilot.id).order_by(db.Ship.hull_key))).all()
    items = (await s.scalars(select(db.Item).where(db.Item.character_id == pilot.id).order_by(db.Item.created_at, db.Item.id))).all()
    where = dict((await s.execute(select(db.Loadout.item_id, db.Loadout.ship_id).join(db.Ship, db.Ship.id == db.Loadout.ship_id)
                                  .where(db.Ship.character_id == pilot.id))).tuples().all())
    stacks = dict((await s.execute(select(db.Stack.def_key, db.Stack.quantity).where(db.Stack.character_id == pilot.id))).tuples().all())
    unlocks = (await s.scalars(select(db.Unlock.key).where(db.Unlock.character_id == pilot.id))).all()
    credits = await s.scalar(select(db.Balance.amount).where(db.Balance.character_id == pilot.id, db.Balance.currency == "credits"))
    return {
        "id": str(pilot.id), "callsign": pilot.callsign, "level": pilot.level, "xp": pilot.xp, "level_at": p.needed(pilot.level),
        "next_at": p.needed(pilot.level + 1), "next_unlock": p.next_unlock(pilot.level), "skills": pilot.skills,
        "skill_choices": sum(pilot.level >= lv for lv in SKILL_LEVELS) - len(pilot.skills), "paint": pilot.paint,
        "paints": ["dusk", *sorted(u.split(":")[1] for u in unlocks if u.startswith("paint:"))],
        "active_ship": str(pilot.ship_id) if pilot.ship_id else None, "credits": credits or 0, "materials": stacks,
        "ships": [{"id": str(x.id), "hull": x.hull_key, "slots": {slot: {"item": str(i), "module": k}
                                                                  for slot, (i, k) in (await fitted(s, x.id)).items()}} for x in ships],
        "items": [{"id": str(i.id), "module": i.def_key, "ship": str(where[i.id]) if i.id in where else None} for i in items],
        "capacity": ITEM_CAPACITY, "ranked_loadout": pilot.ranked_loadout or {"hull": STARTER_HULL, "modules": STARTER_LOADOUT}}


@router.get("")
async def pilots(who: Caller = Depends(caller)) -> list[dict]:
    async with db.tx() as s:
        rows = (await s.scalars(select(db.Character).where(db.Character.account_id == who.id).order_by(db.Character.created_at))).all()
        return [await describe(s, row) for row in rows]


@router.post("", status_code=201)
async def create(body: NewPilot, who: Caller = Depends(caller)) -> dict:
    limit(f"pilot:{who.id}", 12, 3600)
    name = " ".join(body.callsign.split())
    if not CALLSIGN.match(name):
        raise Refused(422, "bad_callsign", "A callsign is 3 to 16 letters, numbers, spaces, dashes or underscores.")
    start = progression().raw["start"]
    try:
        async with db.tx() as s:
            await s.get(db.Account, who.id, with_for_update=True)
            if (await s.scalar(select(func.count()).select_from(db.Character).where(db.Character.account_id == who.id)) or 0) >= MAX_PILOTS:
                raise Refused(409, "too_many", f"An account can have {MAX_PILOTS} pilots.")
            pilot = db.Character(id=uuid.uuid4(), account_id=who.id, callsign=name)
            s.add(pilot)
            await s.flush()
            ship = add_ship(s, pilot.id, STARTER_HULL)
            items = {slot: db.Item(id=uuid.uuid4(), character_id=pilot.id, def_key=kind, source="starter")
                     for slot, kind in STARTER_LOADOUT.items()}
            s.add_all(items.values())
            await s.flush()
            s.add_all(db.Loadout(ship_id=ship.id, slot=slot, item_id=item.id) for slot, item in items.items())
            s.add_all([db.Career(character_id=pilot.id), db.Balance(character_id=pilot.id, currency="credits", amount=start["credits"]),
                       db.Stack(character_id=pilot.id, def_key="alloy", quantity=start["alloy"])])
            pilot.ship_id = ship.id
            await s.flush()
            return await describe(s, pilot)
    except IntegrityError as error:
        raise Refused(409, "taken", "Another pilot has that callsign.") from error


@router.get("/{pilot_id}")
async def show(pilot_id: uuid.UUID, who: Caller = Depends(caller)) -> dict:
    async with db.tx() as s:
        return await describe(s, await own(s, pilot_id, who))


@router.post("/{pilot_id}/equip")
async def equip(pilot_id: uuid.UUID, body: Equip, who: Caller = Depends(caller)) -> dict:
    async with db.tx() as s:
        pilot = await own(s, pilot_id, who, lock=True)
        ship = await s.get(db.Ship, body.ship_id)
        if ship is None or ship.character_id != pilot.id:
            raise Refused(404, "not_found", "That ship isn't yours.")
        if body.item_id is None:
            await s.execute(delete(db.Loadout).where(db.Loadout.ship_id == ship.id, db.Loadout.slot == body.slot))
        else:
            item = await s.get(db.Item, body.item_id)
            if item is None or item.character_id != pilot.id:
                raise Refused(404, "not_found", "That module isn't yours.")
            module = MODULES.get(item.def_key)
            if module is None or module.slot != body.slot:
                raise Refused(422, "wrong_slot", f"That doesn't fit the {body.slot} slot.")
            others = {slot: kind for slot, (_, kind) in (await fitted(s, ship.id)).items() if slot != body.slot}
            if set(others) == set(SLOTS) - {body.slot}:
                problem = loadout_problem(ship.hull_key, {**others, body.slot: item.def_key})
                if problem:
                    raise Refused(422, "bad_loadout", f"That loadout {problem}.")
            await s.execute(delete(db.Loadout).where((db.Loadout.item_id == item.id)
                                                     | ((db.Loadout.ship_id == ship.id) & (db.Loadout.slot == body.slot))))
            s.add(db.Loadout(ship_id=ship.id, slot=body.slot, item_id=item.id))
        await s.flush()
        return await describe(s, pilot)


@router.post("/{pilot_id}/ship")
async def choose_ship(pilot_id: uuid.UUID, body: ActiveShip, who: Caller = Depends(caller)) -> dict:
    async with db.tx() as s:
        pilot = await own(s, pilot_id, who, lock=True)
        ship = await s.get(db.Ship, body.ship_id)
        if ship is None or ship.character_id != pilot.id:
            raise Refused(404, "not_found", "That ship isn't yours.")
        pilot.ship_id = ship.id
        return await describe(s, pilot)


@router.post("/{pilot_id}/craft")
async def craft(pilot_id: uuid.UUID, body: Craft, who: Caller = Depends(caller)) -> dict:
    recipe = RECIPES.get(body.recipe)
    if recipe is None:
        raise Refused(404, "not_found", "There is no such recipe.")
    async with db.tx() as s:
        pilot = await own(s, pilot_id, who, lock=True)
        if pilot.level < recipe.level:
            raise Refused(403, "level", f"That needs level {recipe.level}.")
        if recipe.makes in HULLS:
            if await s.scalar(select(db.Ship.id).where(db.Ship.character_id == pilot.id, db.Ship.hull_key == recipe.makes)):
                raise Refused(409, "owned", "You already have that ship.")
        elif await item_count(s, pilot.id) >= ITEM_CAPACITY:
            raise Refused(409, "full", "Your hold is full: salvage something first.")
        await change_credits(s, pilot.id, -recipe.credits)
        for key, amount in sorted(recipe.materials.items()):
            await change_stack(s, pilot.id, key, -amount)
        if recipe.makes in HULLS:
            add_ship(s, pilot.id, recipe.makes)
        else:
            s.add(db.Item(character_id=pilot.id, def_key=recipe.makes, source="crafted"))
        await s.flush()
        return await describe(s, pilot)


@router.post("/{pilot_id}/salvage")
async def salvage(pilot_id: uuid.UUID, body: Salvage, who: Caller = Depends(caller)) -> dict:
    async with db.tx() as s:
        pilot = await own(s, pilot_id, who, lock=True)
        item = await s.get(db.Item, body.item_id)
        if item is None or item.character_id != pilot.id:
            raise Refused(404, "not_found", "That module isn't yours.")
        if item.source == "starter":
            raise Refused(409, "starter", "Starter modules can't be salvaged.")
        if await s.scalar(select(db.Loadout.slot).where(db.Loadout.item_id == item.id)):
            raise Refused(409, "in_use", "Take it out of the ship first.")
        await s.delete(item)
        for key, amount in SALVAGE_VALUE.items():
            await change_stack(s, pilot.id, key, amount)
        await s.flush()
        return await describe(s, pilot)


@router.post("/{pilot_id}/skill")
async def skill(pilot_id: uuid.UUID, body: Choice, who: Caller = Depends(caller)) -> dict:
    if body.key not in SKILLS:
        raise Refused(404, "not_found", "There is no such skill.")
    async with db.tx() as s:
        pilot = await own(s, pilot_id, who, lock=True)
        wanted = SKILLS[body.key]
        if pilot.level < wanted.level:
            raise Refused(403, "level", f"That needs level {wanted.level}.")
        # one at each level: choosing the other one at that level swaps them
        pilot.skills = [k for k in pilot.skills if SKILLS[k].level != wanted.level] + [body.key]
        return await describe(s, pilot)


@router.post("/{pilot_id}/paint")
async def paint(pilot_id: uuid.UUID, body: Choice, who: Caller = Depends(caller)) -> dict:
    if body.key not in PAINTS:
        raise Refused(404, "not_found", "There is no such paint.")
    async with db.tx() as s:
        pilot = await own(s, pilot_id, who, lock=True)
        if body.key != "dusk" and await s.get(db.Unlock, (pilot.id, f"paint:{body.key}")) is None:
            raise Refused(403, "locked", "You haven't unlocked that paint.")
        pilot.paint = body.key
        return await describe(s, pilot)


@router.post("/{pilot_id}/ranked-loadout")
async def ranked_loadout(pilot_id: uuid.UUID, body: RankedLoadout, who: Caller = Depends(caller)) -> dict:
    """Ranked ships come from a shared armoury: anything within the budget, owned or not."""
    problem = loadout_problem(body.hull, dict(body.modules))
    if problem:
        raise Refused(422, "bad_loadout", f"That loadout {problem}.")
    async with db.tx() as s:
        pilot = await own(s, pilot_id, who, lock=True)
        pilot.ranked_loadout = {"hull": body.hull, "modules": dict(body.modules)}
        return await describe(s, pilot)


# --- cloud saves ---
def upgrade_save(version: int, data: dict) -> dict:
    """Bring a save written by an older client up to ``SAVE_SCHEMA``. (Version 1 is the first.)"""
    if version > SAVE_SCHEMA or version < 1:
        raise Refused(409, "save_version", "That save comes from a newer version of the game. Update to use it.", schema_version=SAVE_SCHEMA)
    return data


async def check_save(s: AsyncSession, pilot: uuid.UUID, version: int, data: dict) -> dict:
    """Only known fields, and only ships and modules this pilot owns. Never XP, items, money or rank."""
    try:
        save = SaveData.model_validate(upgrade_save(version, data))
    except ValidationError as error:
        first = error.errors()[0]
        raise Refused(422, "bad_save", f"The save has something it shouldn't: {'.'.join(map(str, first['loc']))}.") from error
    ships = dict((await s.execute(select(db.Ship.id, db.Ship.hull_key).where(db.Ship.character_id == pilot))).tuples().all())
    items = dict((await s.execute(select(db.Item.id, db.Item.def_key).where(db.Item.character_id == pilot))).tuples().all())
    kept = []
    for loadout in save.loadouts:
        kinds = {slot: items.get(item) for slot, item in loadout.modules.items()}
        if loadout.ship_id not in ships:
            raise Refused(403, "not_yours", "A saved loadout names a ship you don't have.")
        if any(k is None or MODULES[k].slot != slot for slot, k in kinds.items()):
            continue  # a module salvaged since: that loadout is gone, and the rest still count
        kept.append(loadout)
    save.loadouts = kept
    return save.model_dump(mode="json")


def show_save(row: db.CloudSave | None) -> dict:
    if row is None:
        return {"revision": 0, "schema_version": SAVE_SCHEMA, "data": SaveData().model_dump(mode="json"), "updated_at": None}
    return {"revision": row.revision, "schema_version": row.schema_version, "data": row.data, "updated_at": row.updated_at.isoformat()}


async def write_save(s: AsyncSession, pilot: uuid.UUID, base: int, data: dict) -> dict:
    row = await s.get(db.CloudSave, pilot)
    current = row.revision if row else 0
    if base != current:
        raise Refused(409, "save_conflict", "Another device saved first.", current=show_save(row))
    if row is None:
        row = db.CloudSave(character_id=pilot, revision=0, schema_version=SAVE_SCHEMA, data={})
        s.add(row)
    row.revision, row.schema_version, row.data, row.updated_at = current + 1, SAVE_SCHEMA, data, db.now()
    s.add(db.CloudHistory(character_id=pilot, revision=row.revision, schema_version=SAVE_SCHEMA, data=data))
    await s.flush()
    await s.execute(delete(db.CloudHistory).where(db.CloudHistory.character_id == pilot, db.CloudHistory.revision <= row.revision - HISTORY_KEPT))
    return show_save(row)


@router.get("/{pilot_id}/cloud")
async def get_save(pilot_id: uuid.UUID, who: Caller = Depends(caller)) -> dict:
    async with db.tx() as s:
        await own(s, pilot_id, who)
        return show_save(await s.get(db.CloudSave, pilot_id))


@router.put("/{pilot_id}/cloud")
async def put_save(pilot_id: uuid.UUID, body: PutSave, who: Caller = Depends(caller)) -> dict:
    limit(f"cloud:{who.id}", 60, 60)
    async with db.tx() as s:
        await own(s, pilot_id, who, lock=True)
        return await write_save(s, pilot_id, body.base_revision, await check_save(s, pilot_id, body.schema_version, body.data))


@router.get("/{pilot_id}/cloud/history")
async def save_history(pilot_id: uuid.UUID, who: Caller = Depends(caller)) -> list[dict]:
    async with db.tx() as s:
        await own(s, pilot_id, who)
        rows = await s.scalars(select(db.CloudHistory).where(db.CloudHistory.character_id == pilot_id).order_by(db.CloudHistory.revision.desc()))
        return [{"revision": r.revision, "created_at": r.created_at.isoformat()} for r in rows]


@router.post("/{pilot_id}/cloud/restore")
async def restore_save(pilot_id: uuid.UUID, body: Restore, who: Caller = Depends(caller)) -> dict:
    """Bring an earlier snapshot back, as a new revision."""
    async with db.tx() as s:
        await own(s, pilot_id, who, lock=True)
        old = await s.get(db.CloudHistory, (pilot_id, body.revision))
        if old is None:
            raise Refused(404, "not_found", "That snapshot isn't kept any more.")
        return await write_save(s, pilot_id, body.base_revision, await check_save(s, pilot_id, old.schema_version, old.data))
