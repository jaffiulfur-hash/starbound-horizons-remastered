"""A pilot without a screen: signs in, joins a crew or a queue, plays by script, and says what happens as JSON lines.

For repeatable tests, for load, and for filling seats while trying a mode by yourself:

    python -m starbound_online.client.headless --email bot1@test.example --password "..." --register --preset ranked
"""

from __future__ import annotations

import argparse
import asyncio
import json
import secrets
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from typing import Any

from . import autopilot
from .api import ApiError
from .core import Core
from .store import Store


def out(**what: object) -> None:
    print(json.dumps(what), flush=True)


def read_code(url: str, email: str, seconds: float = 15) -> str:
    """The newest confirmation code in the development mail catcher: this project's own, or the Mailpit of infra/docker-compose.yml."""
    def letters() -> Iterator[tuple[str, str]]:
        def get(path: str) -> Any:
            with urllib.request.urlopen(url + path, timeout=5) as r:
                return json.load(r)

        try:
            for m in get("/messages"):
                yield " ".join(m["to"]) if isinstance(m["to"], list) else m["to"], m["body"]
        except urllib.error.HTTPError:
            for m in get("/api/v1/messages?limit=50")["messages"]:
                to = " ".join(x["Address"] for x in m["To"])
                if email in to:
                    yield to, get(f"/api/v1/message/{m['ID']}")["Text"]

    end = time.monotonic() + seconds
    while time.monotonic() < end:
        for to, body in letters():
            if email in to and "code is " in body:
                return body.split("code is ")[1].split()[0]
        time.sleep(0.1)
    raise SystemExit("no confirmation mail came")


async def sign_in(core: Core, args: argparse.Namespace) -> None:
    await core.open()
    if args.register:
        await core.register(args.email, args.password, "headless")
        if args.mail:
            await core.verify(await asyncio.to_thread(read_code, args.mail, args.email))
    else:
        await core.login(args.email, args.password, "headless")
    changes = {k: v for k, v in (("country", args.country), ("strict", args.strict or None), ("connection", args.connection)) if v}
    if changes:
        await core.set_account(**changes)
    if not core.pilots:
        await core.create_pilot(args.callsign or f"Bot {secrets.randbelow(10**9)}")
    await core.choose_pilot(core.pilots[0]["id"])
    while not core.online:  # noqa: ASYNC110
        await asyncio.sleep(0.05)
    out(event="signed_in", callsign=core.pilot["callsign"], account=core.account["id"], pings=core.pings)  # type: ignore[index]


async def play(core: Core, args: argparse.Namespace) -> bool:
    """Until this match (or the attempt at one) is over. Whether it ended with a result."""
    last: tuple = ()
    start = time.monotonic()
    ready_for = ""
    while time.monotonic() - start < args.timeout:
        if core.widen is not None:
            out(event="widen_offer", regions=core.widen["regions"])
            await core.answer_widen(args.wide)
        if core.ready is not None and core.ready["match"] != ready_for:
            ready_for = core.ready["match"]
            await core.answer_ready(True)
        m = core.match
        if m is not None:
            now = (m.phase, m.hosting, m.generation, m.connection)
            if now != last:
                last = now
                out(event="match", phase=m.phase, hosting=m.hosting, generation=m.generation, connection=m.connection, slot=m.slot, match=m.id,
                    tick=m.client.latest, note=m.note, verified=m.verified, dedicated=m.dedicated)
            if m.phase == "over" and (core.receipt is not None or not m.verified):
                out(event="result", result=m.result, receipt=core.receipt, rtt=round(m.rtt, 1), correction=round(m.client.largest_correction, 1),
                    lost=m.client.lost, stale=m.client.stale, migrations=m.migrations)
                core.match = None
                await m.stop()
                return True
            if m.phase == "failed":
                out(event="failed", why=m.note)
                await core.leave_match()
                return False
        while core.notices:
            kind, text = core.notices.popleft()
            out(event="notice", kind=kind, text=text)
        await asyncio.sleep(0.05)
    out(event="timeout")
    return False


async def run(args: argparse.Namespace) -> int:
    core = Core(Store(args.profile, use_keyring=False), args.server)
    core.on_match = autopilot.take_over
    ended = 0
    try:
        await sign_in(core, args)
        if args.join:
            await core.http.post("/party/join", {"character_id": core.pilot_id, "code": args.join})
        if args.lobby or args.crew:
            party = await core.http.post("/party", {"character_id": core.pilot_id, "preset": args.lobby})
            out(event="party", code=party["code"])
            while len((core.party or party)["members"]) < (args.crew or 2):  # noqa: ASYNC110
                await asyncio.sleep(0.05)
        for _ in range(args.matches):
            if args.lobby:
                await core.http.post("/party/start", {"build": core.build})
            elif args.preset and not args.join:
                await core.join_queue(args.preset, fill=not args.crew)
                out(event="queued", preset=args.preset)
            ended += await play(core, args)
    except ApiError as error:
        out(event="error", code=error.code, message=error.message, reasons=error.data.get("reasons"))
        return 1
    finally:
        await core.close()
    return 0 if ended == args.matches else 1


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--server", default="http://127.0.0.1:8600")
    p.add_argument("--email", required=True)
    p.add_argument("--password", required=True)
    p.add_argument("--register", action="store_true", help="make the account first")
    p.add_argument("--mail", default="http://127.0.0.1:8625", help="the development mail catcher, for the confirmation code")
    p.add_argument("--callsign")
    p.add_argument("--profile", default="headless")
    p.add_argument("--preset", help="queue for this: blackout, blackout_solo, heist, heist_1v1 or ranked")
    p.add_argument("--crew", type=int, help="make a crew, wait for this many, then queue without strangers")
    p.add_argument("--lobby", metavar="PRESET", help="make a private lobby for this mode")
    p.add_argument("--join", metavar="CODE", help="join a crew or lobby")
    p.add_argument("--country")
    p.add_argument("--strict", action="store_true")
    p.add_argument("--connection", choices=("auto", "relay"))
    p.add_argument("--wide", action="store_true", help="agree when a wider search is offered")
    p.add_argument("--matches", type=int, default=1)
    p.add_argument("--timeout", type=float, default=600)
    sys.exit(asyncio.run(run(p.parse_args())))


if __name__ == "__main__":
    main()
