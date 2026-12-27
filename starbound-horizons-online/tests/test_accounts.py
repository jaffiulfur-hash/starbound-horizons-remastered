"""Accounts, sessions, pilots, inventory and cloud saves, against a real PostgreSQL."""

from __future__ import annotations

import asyncio
import re
import uuid
from datetime import timedelta

import pytest
from sqlalchemy import func, select

from starbound_online.backend import db
from starbound_online.backend.config import settings
from starbound_online.backend.security import limit
from starbound_online.backend.errors import Refused

PASSWORD = "correct horse battery"


def code_for(http, email: str) -> str:
    return next(re.search(r"code is (\w+)", body).group(1) for to, body in reversed(http.mail) if to == email and "code is" in body)


async def test_signing_up_confirming_and_signing_in(http):
    body = {"email": "New.Pilot@test.example", "password": PASSWORD}
    first = await http.post("/auth/register", json=body)
    again = await http.post("/auth/register", json=body)
    assert first.status_code == again.status_code == 201 and first.json() == again.json()  # it doesn't say who has an account
    signed = (await http.post("/auth/login", json={**body, "email": "new.pilot@test.example"})).json()
    h = {"authorization": f"Bearer {signed['access']}"}
    pilot = (await http.post("/pilots", json={"callsign": "Newcomer"}, headers=h)).json()
    queue = {"character_id": pilot["id"], "preset": "blackout_solo", "build": "x"}
    assert (await http.post("/queue", json=queue, headers=h)).json()["error"] == "unverified"
    assert (await http.post("/auth/verify", json={"code": "WRONG123"}, headers=h)).status_code == 400
    code = code_for(http, "new.pilot@test.example")
    assert (await http.post("/auth/verify", json={"code": code.lower()}, headers=h)).status_code == 200
    assert (await http.post("/auth/verify", json={"code": code}, headers=h)).status_code == 400  # once only
    assert (await http.get("/auth/me", headers=h)).json()["verified"] is True


async def test_a_wrong_password_and_an_unknown_address_look_the_same(http, person):
    p = await person()
    a = await http.post("/auth/login", json={"email": p.email, "password": "wrong wrong wrong"})
    b = await http.post("/auth/login", json={"email": "nobody@test.example", "password": "wrong wrong wrong"})
    assert a.status_code == b.status_code == 401 and a.json() == b.json()
    r1 = await http.post("/auth/reset/request", json={"email": p.email})
    r2 = await http.post("/auth/reset/request", json={"email": "nobody@test.example"})
    assert r1.json() == r2.json()


async def test_passwords_are_argon2id_and_never_echoed(http, person):
    p = await person()
    async with db.tx() as s:
        assert (await s.get(db.Account, p.id)).password_hash.startswith("$argon2id$")
    r = await http.post("/auth/register", json={"email": "a@test.example", "password": "short-pw"})
    assert r.status_code == 422 and "short-pw" not in r.text


async def test_refresh_tokens_rotate_and_a_stolen_one_ends_the_session(http, person):
    p = await person()
    one = (await http.post("/auth/refresh", json={"refresh": p.refresh})).json()
    # The answer may get lost: for a moment the one before still works.
    two = await http.post("/auth/refresh", json={"refresh": p.refresh})
    assert two.status_code == 200
    async with db.tx() as s:
        session = await s.scalar(select(db.AuthSession).where(db.AuthSession.account_id == p.id))
        session.rotated_at -= timedelta(minutes=5)
    assert (await http.post("/auth/refresh", json={"refresh": one["refresh"]})).status_code == 401  # old, and used again
    assert (await http.post("/auth/refresh", json={"refresh": two.json()["refresh"]})).status_code == 401  # so it is all over
    assert (await http.get("/pilots", headers=p.headers)).status_code == 401  # at once, access token and all


async def test_signing_out_and_revoking_a_device_count_at_once(http, person):
    p = await person()
    other = (await http.post("/auth/login", json={"email": p.email, "password": PASSWORD, "device": "Laptop"})).json()
    h = {"authorization": f"Bearer {other['access']}"}
    listed = await p.get("/auth/sessions")
    laptop = next(x for x in listed if x["device"] == "Laptop")
    stranger = await person()
    await stranger.call("DELETE", f"/auth/sessions/{laptop['id']}", None, 404)
    await p.call("DELETE", f"/auth/sessions/{laptop['id']}", None, 200)
    assert (await http.get("/auth/me", headers=h)).status_code == 401
    await p.post("/auth/logout")
    await p.get("/auth/me", 401)


async def test_a_reset_changes_the_password_and_signs_everyone_out(http, person):
    p = await person()
    await http.post("/auth/reset/request", json={"email": p.email})
    code = code_for(http, p.email)
    new = {"email": p.email, "code": code, "password": "another fine password"}
    assert (await http.post("/auth/reset", json={**new, "code": "AAAAAAAA"})).status_code == 400
    assert (await http.post("/auth/reset", json=new)).status_code == 200
    assert (await http.post("/auth/reset", json=new)).status_code == 400
    await p.get("/auth/me", 401)
    assert (await http.post("/auth/login", json={"email": p.email, "password": PASSWORD})).status_code == 401
    assert (await http.post("/auth/login", json={"email": p.email, "password": "another fine password"})).status_code == 200


async def test_an_expired_code_is_refused(http, person):
    p = await person()
    await http.post("/auth/reset/request", json={"email": p.email})
    async with db.tx() as s:
        for row in await s.scalars(select(db.MailCode)):
            row.expires_at = db.now() - timedelta(seconds=1)
    assert (await http.post("/auth/reset", json={"email": p.email, "code": code_for(http, p.email), "password": PASSWORD})).status_code == 400


async def test_recovery_codes_get_back_in_without_the_mailbox(http, person):
    p = await person()
    assert (await p.call("POST", "/auth/recovery-codes", {"password": "not it at all"}, 403))["error"] == "bad_login"
    codes = (await p.post("/auth/recovery-codes", {"password": PASSWORD}))["codes"]
    assert len(set(codes)) == 10
    body = {"email": p.email, "code": codes[3], "password": "recovered password"}
    assert (await http.post("/auth/recover", json=body)).status_code == 200
    assert (await http.post("/auth/recover", json=body)).status_code == 400


async def test_a_disabled_account_is_out(http, person):
    p = await person()
    async with db.tx() as s:
        (await s.get(db.Account, p.id)).disabled_at = db.now()
    await p.get("/auth/me", 401)


def test_rate_limits_refuse_and_recover(monkeypatch):
    monkeypatch.setattr(settings(), "rate_limits", True)
    for _ in range(5):
        limit("test", 5, 60)
    with pytest.raises(Refused) as error:
        limit("test", 5, 60)
    assert error.value.status_code == 429


# --- pilots and what they own ---
async def test_a_new_pilot_has_a_ship_that_can_fly(person):
    p = await person()
    assert p.pilot["level"] == 1 and p.pilot["next_at"] == 200 and p.pilot["next_unlock"] == {"level": 2, "key": "scatter", "xp": 200}
    assert set(p.pilot["ships"][0]["slots"]) == {"weapon", "shield", "engine", "utility"}
    second = await p.post("/pilots", {"callsign": "Another One"}, 201)
    assert len(await p.get("/pilots")) == 2 and second["id"] != p.pilot["id"]
    assert (await p.call("POST", "/pilots", {"callsign": "another ONE"}, 409))["error"] == "taken"
    for bad in ("ab", "x" * 17, "<b>hi</b>", " - "):
        await p.call("POST", "/pilots", {"callsign": bad}, 422)


async def test_nobody_can_touch_anyone_elses_things(person):
    a, b = await person(), await person()
    ship, item = b.pilot["ships"][0]["id"], b.pilot["items"][0]["id"]
    for method, path, body in (
            ("GET", b.path, None), ("GET", f"{b.path}/cloud", None), ("GET", f"{b.path}/career", None), ("POST", f"{b.path}/craft", {"recipe": "tug"}),
            ("POST", f"{b.path}/salvage", {"item_id": item}), ("POST", f"{b.path}/skill", {"key": "medic"}), ("POST", f"{b.path}/paint", {"key": "dusk"}),
            ("POST", f"{b.path}/equip", {"ship_id": ship, "slot": "weapon", "item_id": item}), ("POST", f"{b.path}/ship", {"ship_id": ship}),
            ("PUT", f"{b.path}/cloud", {"base_revision": 0, "schema_version": 1, "data": {}}),
            # their item and ship ids through my own pilot
            ("POST", f"{a.path}/salvage", {"item_id": item}), ("POST", f"{a.path}/ship", {"ship_id": ship}),
            ("POST", f"{a.path}/equip", {"ship_id": a.pilot["ships"][0]["id"], "slot": "weapon", "item_id": item}),
            ("POST", f"{a.path}/equip", {"ship_id": ship, "slot": "weapon", "item_id": a.pilot["items"][0]["id"]})):
        await a.call(method, path, body, 404)
    assert await b.get(b.path) == b.pilot


async def test_every_route_wants_a_caller(http):
    from starbound_online.backend.main import create_app
    open_ = {"/auth/register", "/auth/login", "/auth/refresh", "/auth/reset/request", "/auth/reset", "/auth/recover", "/meta", "/healthz", "/metrics"}
    checked = 0
    for path, methods in create_app().openapi()["paths"].items():
        for method in methods:
            if path not in open_:
                r = await http.request(method, re.sub(r"\{(\w+)\}", lambda m: "ranked" if m[1] == "kind" else str(uuid.uuid4()), path), json={})
                assert r.status_code in (401, 403), (method, path, r.status_code)
                checked += 1
    assert checked > 45


async def give(p, xp: int = 0, credits: int = 0, **stacks: int) -> None:
    from starbound_online.backend.pilots import change_credits, change_stack
    from starbound_online.backend.settlement import level_up
    async with db.tx() as s:
        pilot = await s.get(db.Character, uuid.UUID(p.pilot["id"]), with_for_update=True)
        await level_up(s, pilot, xp)
        await change_credits(s, pilot.id, credits)
        for key, amount in stacks.items():
            await change_stack(s, pilot.id, key, amount)


async def test_crafting_fitting_and_salvage(person):
    p = await person()
    before = p.pilot
    assert (await p.call("POST", f"{p.path}/craft", {"recipe": "lance"}, 403))["error"] == "level"
    after = await p.post(f"{p.path}/craft", {"recipe": "tug"})
    assert after["credits"] == before["credits"] - 80 and after["materials"]["alloy"] == 0
    assert (await p.call("POST", f"{p.path}/craft", {"recipe": "tug"}, 409))["error"] == "not_enough"
    assert (await p.get(p.path))["credits"] == after["credits"]  # a refusal takes nothing
    tug = next(i for i in after["items"] if i["module"] == "tug")
    ship = after["ships"][0]["id"]
    assert (await p.call("POST", f"{p.path}/equip", {"ship_id": ship, "slot": "weapon", "item_id": tug["id"]}, 422))["error"] == "wrong_slot"
    fitted = await p.post(f"{p.path}/equip", {"ship_id": ship, "slot": "engine", "item_id": tug["id"]})
    assert fitted["ships"][0]["slots"]["engine"]["module"] == "tug"
    assert (await p.call("POST", f"{p.path}/salvage", {"item_id": tug["id"]}, 409))["error"] == "in_use"
    empty = await p.post(f"{p.path}/equip", {"ship_id": ship, "slot": "engine", "item_id": None})
    assert "engine" not in empty["ships"][0]["slots"]
    sold = await p.post(f"{p.path}/salvage", {"item_id": tug["id"]})
    assert sold["materials"] == {"alloy": 6, "circuits": 1} and tug["id"] not in [i["id"] for i in sold["items"]]
    starter = sold["items"][0]
    assert (await p.call("POST", f"{p.path}/salvage", {"item_id": starter["id"]}, 409))["error"] == "starter"


async def test_two_crafts_at_once_cannot_spend_the_same_materials(person):
    p = await person()
    await give(p, credits=1000)  # money for many, alloy for one
    results = await asyncio.gather(*(p.call("POST", f"{p.path}/craft", {"recipe": "tug"}) for _ in range(6)))
    assert sum("callsign" in r for r in results) == 1 and sum(r.get("error") == "not_enough" for r in results) == 5
    now = await p.get(p.path)
    assert now["materials"]["alloy"] == 0 and [i["module"] for i in now["items"]].count("tug") == 1


async def test_a_loadout_over_the_power_budget_is_refused(person):
    p = await person()
    await give(p, xp=2000, credits=2000, alloy=400, circuits=100, isotope=10)
    await p.post(f"{p.path}/craft", {"recipe": "lance"})
    owned = await p.post(f"{p.path}/craft", {"recipe": "shockwave"})
    ship = owned["ships"][0]["id"]
    ids = {i["module"]: i["id"] for i in owned["items"]}
    await p.post(f"{p.path}/equip", {"ship_id": ship, "slot": "weapon", "item_id": ids["lance"]})
    assert (await p.call("POST", f"{p.path}/equip", {"ship_id": ship, "slot": "utility", "item_id": ids["shockwave"]}, 422))["error"] == "bad_loadout"


async def test_levels_unlock_things_once(person):
    p = await person()
    await give(p, xp=1000)
    pilot = await p.get(p.path)
    assert pilot["level"] == 4 and pilot["paints"] == ["dusk", "aurora"]
    assert {"scatter", "capacitor"} <= {i["module"] for i in pilot["items"]}
    assert (await p.post(f"{p.path}/paint", {"key": "aurora"}))["paint"] == "aurora"
    assert (await p.call("POST", f"{p.path}/paint", {"key": "ember"}, 403))["error"] == "locked"
    assert (await p.post(f"{p.path}/skill", {"key": "medic"}))["skills"] == ["medic"]
    assert (await p.post(f"{p.path}/skill", {"key": "hauler"}))["skills"] == ["hauler"]  # one at each level
    assert (await p.call("POST", f"{p.path}/skill", {"key": "salvor"}, 403))["error"] == "level"
    async with db.tx() as s:
        assert await s.scalar(select(func.count()).select_from(db.Reward).where(db.Reward.kind == "scatter")) == 1


async def test_the_database_itself_refuses_negative_amounts(person):
    from sqlalchemy.exc import IntegrityError
    p = await person()
    for row in (db.Balance(character_id=uuid.UUID(p.pilot["id"]), currency="gems", amount=-1),
                db.Stack(character_id=uuid.UUID(p.pilot["id"]), def_key="isotope", quantity=-1)):
        with pytest.raises(IntegrityError):
            async with db.tx() as s:
                s.add(row)


# --- cloud saves ---
def save(revision: int, **data) -> dict:
    return {"base_revision": revision, "schema_version": 1, "data": data}


async def test_a_stale_save_conflicts_and_shows_the_newer_one(person):
    p = await person()
    one = await p.call("PUT", f"{p.path}/cloud", save(0, tutorials={"blackout": True}), 200)
    assert one["revision"] == 1
    stale = await p.call("PUT", f"{p.path}/cloud", save(0, tutorials={"heist": True}), 409)
    assert stale["error"] == "save_conflict" and stale["current"]["data"]["tutorials"] == {"blackout": True}
    assert (await p.call("PUT", f"{p.path}/cloud", save(1, tutorials={"blackout": True, "heist": True}), 200))["revision"] == 2


@pytest.mark.parametrize("data", [{"xp": 99999}, {"credits": 5}, {"rating": 3000}, {"preferences": {"items": []}}, {"inventory": ["lance"]},
                                  {"preferences": {"hud_scale": 40}}, {"loadouts": "all"}])
async def test_a_save_cannot_carry_what_only_the_server_decides(person, data):
    p = await person()
    assert (await p.call("PUT", f"{p.path}/cloud", save(0, **data), 422))["error"] == "bad_save"
    assert (await p.get(p.path)) == p.pilot


async def test_a_saved_loadout_must_use_your_own_ship_and_modules(person):
    a, b = await person(), await person()
    mine, theirs = a.pilot["ships"][0], b.pilot["ships"][0]
    modules = {slot: x["item"] for slot, x in mine["slots"].items()}
    await a.call("PUT", f"{a.path}/cloud", save(0, loadouts=[{"name": "x", "ship_id": theirs["id"], "modules": modules}]), 403)
    stolen = {slot: x["item"] for slot, x in theirs["slots"].items()}
    saved = await a.call("PUT", f"{a.path}/cloud", save(0, loadouts=[{"name": "ok", "ship_id": mine["id"], "modules": modules},
                                                                  {"name": "no", "ship_id": mine["id"], "modules": stolen}]), 200)
    assert [x["name"] for x in saved["data"]["loadouts"]] == ["ok"]


async def test_earlier_saves_can_come_back_and_newer_formats_are_left_alone(person):
    p = await person()
    for i in range(12):
        await p.call("PUT", f"{p.path}/cloud", save(i, preferences={"hud_scale": 0.8 + i / 100}), 200)
    history = await p.get(f"{p.path}/cloud/history")
    assert [h["revision"] for h in history] == list(range(12, 2, -1))
    back = await p.post(f"{p.path}/cloud/restore", {"base_revision": 12, "revision": 5})
    assert back["revision"] == 13 and back["data"]["preferences"]["hud_scale"] == pytest.approx(0.84)
    await p.call("POST", f"{p.path}/cloud/restore", {"base_revision": 13, "revision": 1}, 404)
    assert (await p.call("PUT", f"{p.path}/cloud", {**save(13), "schema_version": 9}, 409))["error"] == "save_version"
