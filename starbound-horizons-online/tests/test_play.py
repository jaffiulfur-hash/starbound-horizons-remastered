"""Queues, matches, settlement, seasons and boards, against a real PostgreSQL. (Workers and connections are stand-ins here;
test_end_to_end.py uses the real ones.)"""

from __future__ import annotations

import asyncio
import json
import uuid
from datetime import timedelta

import pytest
from sqlalchemy import func, select, update

from starbound_online import BUILD
from starbound_online.backend import coordinator, db
from starbound_online.backend.config import progression, settings
from starbound_online.backend.errors import Refused
from starbound_online.backend.hub import hub
from starbound_online.backend.settlement import rating_changes, recalculate, settle
from starbound_online.protocol import tickets, wire
from starbound_online.backend.security import ticket_public

DIRECT = "v=0\r\na=fingerprint:sha-256 AA\r\na=candidate:1 1 udp 2130706431 192.168.1.5 50000 typ host\r\n"
RELAY = "v=0\r\na=fingerprint:sha-256 AA\r\na=candidate:1 1 udp 1000 203.0.113.9 50000 typ relay raddr 0.0.0.0 rport 0\r\n"


def queue(p, preset="heist", **more) -> dict:
    return {"character_id": p.pilot["id"], "preset": preset, "build": BUILD, **more}


async def rewind(seconds: float) -> None:
    async with db.tx() as s:
        await s.execute(update(db.QueueTicket).values(enqueued_at=db.QueueTicket.enqueued_at - timedelta(seconds=seconds)))


async def crew(*people, preset: str | None = None) -> dict:
    party = await people[0].post("/party", {"character_id": people[0].pilot["id"], "preset": preset}, 201)
    for p in people[1:]:
        await p.post("/party/join", {"character_id": p.pilot["id"], "code": party["code"]})
    return await people[0].get("/party")


async def ready_all(people) -> str:
    match = people[0].socket.last("match.ready")["match"]
    for p in people:
        await p.post(f"/matches/{match}/ready", {"accept": True})
    return match


async def start(people, preset: str) -> tuple[uuid.UUID, db.Match]:
    """Queue these people, and take their match as far as play."""
    for p in people:
        await p.post("/queue", queue(p, preset), 201)
    await rewind(60)
    assert await coordinator.match_once() == 1
    if len(people) > 1:
        await ready_all(people)
    async with db.tx() as s:
        match = await s.scalar(select(db.Match).order_by(db.Match.created_at.desc()).limit(1))
    await coordinator.started(match.id, None)
    return match.id, match


def result(match: db.Match, outcome: str = "win", winner: int = 0, left=(), **changes) -> dict:
    heist = match.preset in ("heist", "ranked")
    base = {"rescues": 1.0, "scans": 2.0, "tows": 1.0, "damage": 50.0, "kills": 1.0, "deaths": 0.0, "repair": 30.0, "restarts": 1.0, "escort": 10.0,
            "deliveries": 0.0, "assists": 0.0, "steals": 0.0, "alloy": 12.0, "circuits": 2.0, "isotope": 1.0, "bonus": 25.0}
    pilots = {}
    for r in match.config["roster"]:
        extra = {"team": r["team"]} if heist else {"extracted": True, "crew_rescues": 2}
        pilots[str(r["slot"])] = {**base, **extra, "left": r["slot"] in left, **changes}
        if heist:
            pilots[str(r["slot"])].update(deliveries=1.0, assists=1.0)
    return {"outcome": outcome, "winner": winner if heist else -1, "ticks": 3000, "score": [3, 1] if heist else [2], "pilots": pilots}


# --- queueing ---
async def test_one_ticket_each_even_when_asked_twice_at_once(person):
    p = await person()
    answers = await asyncio.gather(*(p.call("POST", "/queue", queue(p)) for _ in range(5)))
    assert sum("id" in a for a in answers) == 1 and sum(a.get("error") == "queued" for a in answers) == 4
    assert (await p.call("DELETE", "/queue"))["cancelled"] is True
    assert (await p.call("DELETE", "/queue"))["cancelled"] is False
    await p.post("/queue", queue(p), 201)


async def test_why_a_crew_cannot_queue(person):
    a, b, c = await person(strict=True), await person(country="ZZ", strict=True), await person()
    await crew(a, b, c)
    why = (await a.call("POST", "/queue", queue(a, "ranked"), 409))["reasons"]
    assert any("at most 2" in w for w in why) and any("only your own country" in w for w in why)
    assert (await b.call("POST", "/queue", queue(b), 403))["error"] == "not_leader"
    await a.post("/party/kick", {"account": str(b.id)})
    assert (await a.call("POST", "/queue", {**queue(a), "build": "sho-0.0.0"}, 409))["reasons"][0].startswith("Your game is")
    ship = c.pilot["ships"][0]["id"]
    await c.post(f"{c.path}/equip", {"ship_id": ship, "slot": "weapon", "item_id": None})
    assert "weapon slot is empty" in (await a.call("POST", "/queue", queue(a), 409))["reasons"][0]


async def test_a_match_forms_and_everyone_gets_their_own_tickets(person, worker):
    control = await worker()
    people = [await person() for _ in range(4)]
    for p in people:
        await p.post("/queue", queue(p), 201)
    assert await coordinator.match_once() == 1 and await coordinator.match_once() == 0
    match = await ready_all(people)
    order = control.last("allocate")
    assert order["match"] == match and not order["authority"]
    seen = set()
    for p in people:
        launch = p.socket.last("match.launch")
        assert launch["verified"] and launch["relay_only"]  # strangers: relays only
        peer = tickets.verify(ticket_public(), tickets.PEER, launch["peer_ticket"])
        assert (peer.account, peer.match, peer.slot, peer.roster) == (str(p.id), match, launch["slot"], wire.config_digest(launch["config"]))
        assert peer.role == ("host" if launch["slot"] == launch["host"] else "peer")
        with pytest.raises(wire.ProtocolError):  # what a peer gets to see opens nothing at the worker
            tickets.verify(ticket_public(), tickets.WORKER, launch["peer_ticket"])
        assert p.headers["authorization"].split()[1] not in json.dumps(launch)
        name, password = launch["ice"][-1]["username"], launch["ice"][-1]["credential"]
        assert int(name.split(":")[0]) > 0 and str(p.id) not in name and password
        seen.add(launch["slot"])
    assert seen == {0, 1, 2, 3}


async def test_a_declined_check_puts_the_others_back_in_their_place(person):
    people = [await person() for _ in range(4)]
    for p in people:
        await p.post("/queue", queue(p), 201)
    await rewind(30)
    await coordinator.match_once()
    match = people[0].socket.last("match.ready")["match"]
    for p in people[:3]:
        await p.post(f"/matches/{match}/ready", {"accept": True})
    await people[3].post(f"/matches/{match}/ready", {"accept": False})
    for p in people[:3]:
        assert (await p.get("/queue"))["waited"] >= 30  # not sent to the back
    assert await people[3].get("/queue") is None
    fifth = await person()
    await fifth.post("/queue", queue(fifth), 201)
    assert await coordinator.match_once() == 1


async def test_a_ready_check_runs_out(person):
    people = [await person() for _ in range(2)]
    for p in people:
        await p.post("/queue", queue(p, "heist_1v1"), 201)
    await coordinator.match_once()
    match = people[0].socket.last("match.ready")["match"]
    await people[0].post(f"/matches/{match}/ready", {"accept": True})
    async with db.tx() as s:
        await s.execute(update(db.Match).values(deadline=db.now() - timedelta(seconds=1)))
    await coordinator.sweep()
    assert (await people[0].get("/queue"))["status"] == "waiting" and await people[1].get("/queue") is None
    assert people[1].socket.last("match.closed")["match"] == match


async def test_nobody_gets_two_seats_when_passes_overlap(person):
    people = [await person() for _ in range(12)]
    await asyncio.gather(*(p.post("/queue", queue(p), 201) for p in people))
    await asyncio.gather(*(coordinator.match_once() for _ in range(6)))
    await coordinator.match_once()
    async with db.tx() as s:
        seats = list(await s.scalars(select(db.Participant.account_id).where(db.Participant.active)))
    assert len(seats) == len(set(seats)) == 12
    assert (await people[0].call("POST", "/queue", queue(people[0]), 409))["error"] == "in_match"


async def test_a_wider_search_needs_everyone_and_strict_is_never_asked(person):
    a, b = await person(), await person()
    strict, far = await person(strict=True), await person(country="ZZ")
    await crew(a, b)
    for p in (a, strict, far):
        await p.post("/queue", queue(p), 201)
    await rewind(settings().widen_seconds + 1)
    await coordinator.match_once()
    offer = b.socket.last("queue.widen")
    assert offer["regions"][0] == {"region": "sim-b", "name": "Simulated region B", "ping": 80}
    assert strict.socket.last("queue.widen") is None and (await strict.get("/queue"))["wide"] == "no"
    await a.post("/queue/widen", {"accept": True})
    assert (await a.get("/queue"))["wide"] == "asked"  # b hasn't said
    await b.post("/queue/widen", {"accept": True})
    assert (await a.get("/queue"))["wide"] == "yes"
    await far.post("/queue/widen", {"accept": True})
    assert await coordinator.match_once() == 0  # a, b and far make three; the fourth is strict
    await strict.call("POST", "/queue/widen", {"accept": True}, 409)
    fourth = await person(country="ZZ")
    await fourth.post("/queue", queue(fourth), 201)
    await rewind(settings().widen_seconds + 1)
    await coordinator.match_once()
    await fourth.post("/queue/widen", {"accept": True})
    assert await coordinator.match_once() == 1
    assert (await strict.get("/queue"))["status"] == "waiting"


async def test_one_no_keeps_a_crew_at_home(person):
    a, b = await person(), await person()
    await crew(a, b)
    await a.post("/queue", queue(a), 201)
    await rewind(60)
    await coordinator.match_once()
    await a.post("/queue/widen", {"accept": True})
    await b.post("/queue/widen", {"accept": False})
    assert (await a.get("/queue"))["wide"] == "refused"


async def test_ranked_waits_for_a_server_rather_than_a_pilot(person, worker):
    people = [await person() for _ in range(4)]
    for p in people:
        await p.post("/queue", queue(p, "ranked"), 201)
    assert await coordinator.match_once() == 0
    assert "match server" in people[0].socket.last("queue.capacity")["message"]
    assert (await people[0].get("/queue"))["status"] == "waiting"
    assert (await people[0].call("DELETE", "/queue"))["cancelled"]
    await people[0].post("/queue", queue(people[0], "ranked"), 201)
    await worker()
    assert await coordinator.match_once() == 1
    await ready_all(people)
    launch = people[0].socket.last("match.launch")
    assert launch["dedicated"] and launch["peer_ticket"] is None and launch["ice"] == []
    assert all(r["skills"] == [] for r in launch["config"]["roster"])


async def test_a_ticket_left_behind_expires_but_survives_a_short_absence(person):
    p = await person(online=False)
    await p.post("/queue", queue(p), 201)
    await coordinator.match_once()
    assert await p.get("/queue") is not None
    async with db.tx() as s:
        await s.execute(update(db.QueueTicket).values(seen_at=db.now() - timedelta(seconds=settings().ticket_stale_seconds + 1)))
    await coordinator.match_once()
    assert await p.get("/queue") is None


async def test_without_a_worker_a_match_is_practice(person):
    p = await person()
    await p.post("/queue", queue(p, "blackout_solo"), 201)
    await coordinator.match_once()
    launch = p.socket.last("match.launch")
    assert launch["verified"] is False and launch["worker_ticket"] is None
    match = uuid.UUID(launch["match"])
    await coordinator.started(match, p.id)
    await coordinator.practice_over(match, p.id)
    r = await p.get(f"/matches/{match}/receipt")
    assert r["status"] == "practice" and not r["verified"]
    assert (await p.get(p.path))["xp"] == 0 and (await p.get(f"{p.path}/career"))["pve"]["runs"] == 0
    with pytest.raises(Refused):
        await settle(match, "w-local-a", {"outcome": "success"}, [])


# --- parties and lobbies ---
async def test_a_private_lobby_plays_two_a_side_without_rewards(person, worker):
    await worker()
    people = [await person() for _ in range(4)]
    lobby = await crew(*people, preset="heist")
    assert sorted(m["team"] for m in lobby["members"]) == [0, 0, 1, 1]
    assert (await people[0].call("POST", "/queue", queue(people[0]), 409))["error"] == "lobby"
    await people[1].post("/party/start", {"build": BUILD}, 403)
    await people[0].post("/party/start", {"build": BUILD})
    await ready_all(people)
    launch = people[2].socket.last("match.launch")
    assert launch["private"] and not launch["verified"] and not launch["relay_only"]  # they all chose each other
    fifth = await person()
    await fifth.post("/party/join", {"character_id": fifth.pilot["id"], "code": lobby["code"]}, 409)


async def test_one_pilot_asking_for_relays_makes_it_relay_only(person):
    a, b = await person(), await person(connection="relay")
    await crew(a, b)
    await a.post("/queue", queue(a, "blackout", fill=False), 201)
    await coordinator.match_once()
    await ready_all([a, b])
    assert a.socket.last("match.launch")["relay_only"]


async def test_invites_expire_and_blocks_look_like_a_wrong_code(person):
    a, b = await person(), await person()
    party = await crew(a)
    await a.post("/blocks", {"account": str(b.id)})
    blocked = await b.call("POST", "/party/join", {"character_id": b.pilot["id"], "code": party["code"]}, 404)
    wrong = await b.call("POST", "/party/join", {"character_id": b.pilot["id"], "code": "ZZZZZZ"}, 404)
    assert blocked == wrong
    await a.post("/blocks/remove", {"account": str(b.id)})
    async with db.tx() as s:
        await s.execute(update(db.Party).values(expires_at=db.now() - timedelta(seconds=1)))
    await b.post("/party/join", {"character_id": b.pilot["id"], "code": party["code"]}, 404)
    assert await a.get("/party") is None


async def test_friends_have_to_agree(person):
    a, b = await person(), await person()
    await a.post("/friends/request", {"callsign": b.pilot["callsign"]})
    assert (await a.get("/friends"))["friends"] == [] and len((await b.get("/friends"))["incoming"]) == 1
    await a.post("/friends/accept", {"account": str(b.id)}, 404)  # not yours to accept
    await b.post("/friends/accept", {"account": str(a.id)})
    assert (await a.get("/friends"))["friends"][0]["callsign"] == b.pilot["callsign"]
    await b.post("/blocks", {"account": str(a.id)})
    assert (await a.get("/friends"))["friends"] == []
    assert (await a.post("/friends/request", {"callsign": b.pilot["callsign"]}))["message"] == "Request sent."  # and nothing gives it away
    assert (await b.get("/friends"))["incoming"] == []


# --- signaling ---
def offer(match, to: int, sdp: str = RELAY, generation: int = 1) -> dict:
    return {"match": str(match), "generation": generation, "to": to, "desc": {"type": "offer", "sdp": sdp}}


async def test_signaling_is_for_the_host_and_its_pilots_only(person, worker):
    await worker()
    people = [await person() for _ in range(4)]
    match, row = await start(people, "heist")
    by_slot = {p.socket.last("match.launch")["slot"]: p for p in people}
    host = by_slot[0].socket.last("match.launch")["host"]
    others = [s for s in range(4) if s != host]
    await coordinator.signal(by_slot[others[0]].id, offer(match, host))
    got = by_slot[host].socket.last("signal")
    assert got["from"] == others[0] and got["desc"]["sdp"] == RELAY
    outsider = await person()
    for who, message in ((outsider.id, offer(match, host)), (by_slot[others[0]].id, offer(match, others[1])),
                         (by_slot[others[0]].id, offer(match, host, generation=2)), (by_slot[others[0]].id, offer(match, host, DIRECT)),
                         (by_slot[others[0]].id, offer(match, host, RELAY.replace("0.0.0.0", "192.168.1.5"))),
                         (by_slot[others[0]].id, offer(match, host, "x" * 13_000)), (by_slot[others[0]].id, offer(match, 9))):
        with pytest.raises(Refused):
            await coordinator.signal(who, message)


# --- losing the host ---
async def test_a_new_host_is_elected_and_the_old_one_is_history(person, worker):
    control = await worker()
    people = [await person() for _ in range(4)]
    match, _ = await start(people, "heist")
    slots = {p.socket.last("match.launch")["slot"]: p for p in people}
    host = people[0].socket.last("match.launch")["host"]
    others = [s for s in slots if s != host]
    await coordinator.host_lost(slots[others[0]].id, match, 1, 0, "")
    assert people[0].socket.last("match.host") is None  # one voice, with the host still connected, isn't enough
    del hub.links[slots[host].id]
    await coordinator.host_lost(slots[others[1]].id, match, 1, 0, "")
    news = slots[others[0]].socket.last("match.host")
    assert news["generation"] == 2 and news["host"] in others and control.last("host")["host"] == news["host"]
    with pytest.raises(Refused):
        await coordinator.signal(slots[others[0]].id, offer(match, host, generation=1))
    await coordinator.host_lost(slots[others[2]].id, match, 1, 0, "")  # a late complaint about the old host
    async with db.tx() as s:
        assert (await s.get(db.Match, match)).generation == 2
    back = await coordinator.rejoin(slots[host].id)
    assert back["generation"] == 2 and back["host"] == news["host"] and back["rejoin"]
    assert tickets.verify(ticket_public(), tickets.PEER, back["peer_ticket"]).role == "peer"


@pytest.mark.parametrize("honest", [True, False])
async def test_a_practice_match_goes_on_only_from_a_confirmed_checkpoint(person, honest):
    a, b = await person(), await person()
    await crew(a, b, preset="heist_1v1")
    await a.post("/party/start", {"build": BUILD})
    match = uuid.UUID(await ready_all([a, b]))
    launch = a.socket.last("match.launch")
    host, other = (a, b) if launch["host"] == launch["slot"] else (b, a)
    await coordinator.started(match, host.id)
    await coordinator.mark_checkpoint(host.id, match, 1, 300, "good")
    await coordinator.mark_checkpoint(other.id, match, 1, 360, "forged")  # only the host's word counts
    del hub.links[host.id]
    await coordinator.host_lost(other.id, match, 1, *((300, "good") if honest else (360, "forged")))
    if honest:
        assert other.socket.last("match.host")["checkpoint"] == 300
    else:
        assert "couldn't" in other.socket.last("match.closed")["reason"] or "nobody" in other.socket.last("match.closed")["reason"]
        async with db.tx() as s:
            assert (await s.get(db.Match, match)).status == "aborted"


# --- settling ---
async def test_a_result_pays_once_however_often_it_arrives(person, worker):
    await worker()
    p = await person()
    match, row = await start([p], "blackout_solo")
    given = result(row, "success")
    answers = await asyncio.gather(*(settle(match, "w-local-a", given, [[5, "banked", 0]]) for _ in range(6)))
    assert sum(new for new, _ in answers) == 1
    assert len({json.dumps(r[p.id], sort_keys=True) for _, r in answers}) == 1
    after = await p.get(p.path)
    receipt = await p.get(f"/matches/{match}/receipt")
    assert after["xp"] == receipt["xp"] > 0 and after["materials"] == {"alloy": 32, "circuits": 2, "isotope": 1}
    assert receipt == await p.get(f"/matches/{match}/receipt")  # asked for again after a disconnect: the same one
    async with db.tx() as s:
        kinds = list(await s.scalars(select(db.Reward.kind).where(db.Reward.source == f"match:{match}")))
    assert sorted(kinds) == ["alloy", "circuits", "credits", "isotope", "xp"]
    career = await p.get(f"{p.path}/career")
    assert career["pve"]["runs"] == career["pve"]["completed"] == 1 and career["pve"]["completion_rate"] == 1.0 and career["pvp"]["win_rate"] is None


async def test_a_different_or_forged_result_changes_nothing(http, person, worker):
    await worker()
    p = await person()
    match, row = await start([p], "blackout_solo")
    good = result(row, "success")
    for who, what in (("w-other", good), ("w-local-a", {**good, "pilots": {}}), ("w-local-a", {**good, "outcome": "win"})):
        with pytest.raises(Refused):
            await settle(match, who, what, [])
    body = {"worker": "w-local-a", "result": good, "events": []}
    assert (await http.post(f"/internal/matches/{match}/result", json=body, headers=p.headers)).status_code == 403
    assert (await p.get(p.path))["xp"] == 0
    secret = {"x-worker-secret": settings().worker_secret}
    assert (await http.post(f"/internal/matches/{match}/result", json=body, headers=secret)).json() == {"settled": True, "new": True}
    assert (await http.post(f"/internal/matches/{match}/result", json=body, headers=secret)).json() == {"settled": True, "new": False}
    richer = result(row, "success", alloy=900.0)
    assert (await http.post(f"/internal/matches/{match}/result", json={**body, "result": richer}, headers=secret)).status_code == 409
    assert (await p.get(p.path))["materials"]["alloy"] == 32


async def test_a_stranger_cannot_read_a_receipt(person, worker):
    await worker()
    p, other = await person(), await person()
    match, row = await start([p], "blackout_solo")
    assert (await p.call("GET", f"/matches/{match}/receipt", None, 425))["error"] == "pending"
    await settle(match, "w-local-a", result(row, "success"), [])
    await other.get(f"/matches/{match}/receipt", 404)


async def test_an_aborted_match_is_nobodys_loss(person, worker):
    await worker()
    people = [await person() for _ in range(4)]
    match, _ = await start(people, "ranked")
    await coordinator.abort(match, "The match server was lost.")
    for p in people:
        career = await p.get(f"{p.path}/career")
        assert career["pvp"]["games"] == 0 and career["season"]["games"] == 0
        await p.post("/queue", queue(p), 201)  # and they are free again


# --- ranked, seasons and boards ---
def test_rating_changes():
    even = {0: (0, 1200.0, 9), 2: (0, 1200.0, 9), 1: (1, 1200.0, 9), 3: (1, 1200.0, 9)}
    assert rating_changes(even, 0, set()) == {0: 12, 2: 12, 1: -12, 3: -12}
    assert set(rating_changes(even, -1, set()).values()) == {0}
    assert rating_changes({**even, 0: (0, 1200.0, 0)}, 0, set())[0] == 32  # placement games move further
    upset = rating_changes({0: (0, 1000.0, 9), 1: (1, 1400.0, 9)}, 0, set())
    assert upset[0] > 20 and upset[1] == -upset[0]
    left = rating_changes(even, 1, {0})
    assert left[0] == -12 and left[2] == 0 and left[1] == 12  # the one who left pays; their teammate doesn't
    assert rating_changes(even, 0, {0})[0] < 0  # leaving loses even when the others win


async def ranked(people, winner: int, worker_id: str = "w-local-a", **kw) -> uuid.UUID:
    match, row = await start(people, "ranked")
    await settle(match, worker_id, result(row, "win", winner, **kw), [])
    return match


async def test_ranked_results_reach_the_right_boards_and_casual_ones_do_not(person, worker):
    await worker()
    people = [await person() for _ in range(4)]
    await people[0].call("PUT", "/seasons/current/country", {"country": "IS"}, 200)
    await people[1].call("PUT", "/seasons/current/country", {"country": "ZZ"}, 200)
    assert (await people[0].get("/boards/ranked"))["rows"] == []
    casual, row = await start(people, "heist")
    await settle(casual, "w-local-a", result(row, "win", 0), [])
    assert (await people[0].get(f"{people[0].path}/career"))["season"]["games"] == 0  # casual counts in the career, not the season's rating
    assert (await people[0].get(f"{people[0].path}/career"))["pvp"]["games"] == 1
    for _ in range(progression().raw["rating"]["placements"]):
        assert (await people[0].get("/boards/ranked"))["total"] == 0  # not before the placement games are done
        await ranked(people, 0)
    board = await people[0].get("/boards/ranked")
    assert board["total"] == 4 and [r["rank"] for r in board["rows"]] == [1, 2, 3, 4] and board["my_rank"] in (1, 2, 3, 4)
    assert board["rows"][0]["rating"] > 1200 > board["rows"][-1]["rating"]
    iceland = await people[2].get("/boards/ranked", scope="country", country="IS")
    assert [r["callsign"] for r in iceland["rows"]] == [people[0].pilot["callsign"]]
    pages = [await people[0].get("/boards/ranked", page=n, size=3) for n in (1, 2)]
    assert [len(p["rows"]) for p in pages] == [3, 1] and pages[0]["pages"] == 2
    assert (await people[0].get("/boards/rescues"))["total"] == 0


async def test_ties_always_come_out_the_same_way(person):
    people = [await person() for _ in range(4)]
    at = db.now()
    async with db.tx() as s:
        season = await coordinator.current_season(s)
        for i, p in enumerate(people):  # the same rating: more wins first, then who got there first
            s.add(db.SeasonEntry(season_id=season.id, account_id=p.id, character_id=uuid.UUID(p.pilot["id"]), rating=1300, games=9,
                                 wins=5 if i == 2 else 4, reached_at=at - timedelta(hours=[0, 5, 0, 1][i])))
    names = [p.pilot["callsign"] for p in people]
    for _ in range(3):
        rows = (await people[0].get("/boards/ranked"))["rows"]
        assert [r["callsign"] for r in rows] == [names[2], names[1], names[3], names[0]]


async def test_profile_visibility(person):
    a, b, c = await person(visibility="friends"), await person(), await person(visibility="private")
    async with db.tx() as s:
        season = await coordinator.current_season(s)
        for p in (a, b, c):
            s.add(db.SeasonEntry(season_id=season.id, account_id=p.id, character_id=uuid.UUID(p.pilot["id"]), rating=1300, games=9))
    assert (await b.get("/boards/ranked"))["total"] == 1
    assert (await c.get("/boards/ranked"))["total"] == 2  # you always see yourself
    await a.post("/friends/request", {"callsign": b.pilot["callsign"]})
    await b.post("/friends/accept", {"account": str(a.id)})
    assert (await b.get("/boards/ranked"))["total"] == 2
    assert {r["callsign"] for r in (await b.get("/boards/ranked", scope="friends"))["rows"]} == {a.pilot["callsign"], b.pilot["callsign"]}


async def test_the_country_locks_with_the_first_result_until_next_season(person, worker):
    await worker()
    p = await person()
    await p.call("PUT", "/seasons/current/country", {"country": "IS"}, 200)
    await p.call("PUT", "/seasons/current/country", {"country": "ZZ"}, 200)  # still free to change
    match, row = await start([p], "blackout_solo")
    await settle(match, "w-local-a", result(row, "success"), [])
    assert (await p.call("PUT", "/seasons/current/country", {"country": "IS"}, 409))["error"] == "locked"
    async with db.tx() as s:
        await s.execute(update(db.Season).values(starts_at=db.now() - timedelta(days=90), ends_at=db.now()))
    await p.call("PUT", "/seasons/current/country", {"country": "IS"}, 200)


async def test_a_match_counts_for_the_season_it_began_in(person, worker):
    await worker()
    people = [await person() for _ in range(4)]
    await ranked(people, 0)
    match, row = await start(people, "ranked")
    async with db.tx() as s:  # midnight passes while they play
        await s.execute(update(db.Season).values(starts_at=db.now() - timedelta(days=90), ends_at=db.now()))
    await settle(match, "w-local-a", result(row, "win", 0), [])
    seasons = await people[0].get("/seasons")
    assert [x["name"] for x in seasons] == ["Season 2", "Season 1"] and seasons[0]["current"]
    career = await people[0].get(f"{people[0].path}/career")
    assert career["season"]["games"] == 0 and career["history"][0]["games"] == 2
    await ranked(people, 0)  # and the new season starts halfway back to the middle
    async with db.tx() as s:
        entries = {e.season_id: e for e in await s.scalars(select(db.SeasonEntry).where(db.SeasonEntry.account_id == people[0].id))}
    assert entries[2].games == 1 and entries[2].rating == pytest.approx((entries[1].rating + 1200) / 2, abs=33)


async def test_invalidated_matches_leave_the_boards_and_it_is_written_down(http, person, worker):
    await worker()
    people = [await person() for _ in range(4)]
    first = await ranked(people, 0)
    await ranked(people, 1)
    async with db.tx() as s:
        before = {e.account_id: (e.rating, e.wins, e.games) for e in await s.scalars(select(db.SeasonEntry))}
    same = await recalculate(1, "test")
    assert same["matches"] == 2 and same["changed"] == 0  # the sums agree with what was added up as it happened
    async with db.tx() as s:
        assert {e.account_id: (e.rating, e.wins, e.games) for e in await s.scalars(select(db.SeasonEntry))} == before
    boss = await person(role="admin")
    await people[0].post(f"/admin/matches/{first}/invalidate", {"reason": "collusion"}, 404)  # not for players
    await boss.post(f"/admin/matches/{first}/invalidate", {"reason": "collusion"})
    async with db.tx() as s:
        assert set(await s.scalars(select(db.SeasonEntry.games))) == {1}
    log = await boss.get("/admin/audit")
    assert {"invalidate", "recalculate"} <= {x["action"] for x in log} and log[-1]["actor"] == "test"


async def test_someone_who_leaves_a_ranked_match_loses(person, worker):
    await worker()
    people = [await person() for _ in range(4)]
    match, row = await start(people, "ranked")
    quitter = next(p for p in people if p.socket.last("match.launch")["slot"] == 0)
    await quitter.post(f"/matches/{match}/leave")
    await settle(match, "w-local-a", result(row, "win", 0, left=(0,)), [])
    receipt = await quitter.get(f"/matches/{match}/receipt")
    assert receipt["xp"] == 0 and receipt["left_early"] and receipt["rating"]["after"] < receipt["rating"]["before"]
    async with db.tx() as s:
        assert await s.scalar(select(func.count()).select_from(db.Participant).where(db.Participant.abandoned)) == 1


def test_logs_leave_out_secrets_and_addresses():
    from starbound_online.logs import redact
    text = json.dumps(redact({"password": "hunter22", "peer_ticket": "abc", "sdp": DIRECT, "event": f"from 192.168.1.5 a@b.example Bearer xyz\n{DIRECT}",
                              "nested": [{"candidate": "1.2.3.4"}], "url": "postgresql://sho:secretpw@db/sho", "ok": "fine"}))
    for leak in ("hunter22", "abc", "192.168", "a@b", "xyz", "50000", "1.2.3.4", "secretpw", "fingerprint"):
        assert leak not in text
    assert "fine" in text
