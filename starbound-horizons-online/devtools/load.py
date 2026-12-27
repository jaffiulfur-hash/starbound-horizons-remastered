"""What the match worker costs: several rooms at once, played by scripted pilots over real local WebSockets.

    python -m devtools.load --rooms 1 5 10 20 --seconds 12

Prints, for each number of rooms: the tick time, how late ticks ran, the worker's CPU, and each pilot's traffic. Ranked rooms
(the worker's own simulation) and judged rooms (a second copy of a peer match) are measured apart. The pilots run in other
processes, so the worker's CPU is its own.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import multiprocessing
import os
import resource
import secrets
import time

import uvicorn
import websockets

from starbound_online import BUILD
from starbound_online.content import STARTER_LOADOUT
from starbound_online.protocol import tickets, wire
from starbound_online.simulation.world import PilotSpec
from starbound_online.worker import rooms as rooms_module


def order(i: int, authority: bool) -> dict:
    roster = [PilotSpec(s, s % 2 if authority else 0, f"P{s}", "kestrel", dict(STARTER_LOADOUT)).to_wire() for s in range(4)]
    config = {"preset": "ranked" if authority else "blackout", "seed": 100 + i, "build": BUILD, "roster": roster}
    return {"t": "allocate", "match": f"load-{i}", "config": config, "authority": authority, "accounts": {str(s): f"a{i}-{s}" for s in range(4)}, "host": 0,
            "rejoin": 60, "generation": 1}


def pilots(port: int, key: str, orders: list[dict], seconds: float, out: multiprocessing.Queue) -> None:
    """Every pilot of these rooms: 30 inputs a second each, sent as the game sends them."""
    async def one(o: dict, slot: int) -> dict:
        got = {"in": 0, "snaps": 0, "gaps": [], "out": 0, "largest": 0}
        ticket = tickets.issue(key, tickets.WORKER, account=f"a{o['match'][5:]}-{slot}", match=o["match"], slot=slot, role="pilot", build=BUILD,
                               roster=wire.config_digest(o["config"]), generation=1)
        async with websockets.connect(f"ws://127.0.0.1:{port}/play", compression=None, max_size=1 << 20) as link:
            await link.send(wire.encode(wire.HELLO, 1, {"ticket": ticket, "build": BUILD, "protocol": wire.PROTOCOL_VERSION}))
            await asyncio.sleep(0.5)
            if slot == 0 and not o["authority"]:
                await link.send(wire.encode(wire.BEGIN, 1))
            begun = time.perf_counter()

            async def send() -> None:
                tick, due = 3, time.perf_counter()
                recent: list = []
                while time.perf_counter() - begun < seconds:
                    tick += 1
                    recent = [*recent, (1 << (tick // 40 % 4) | 32 * (tick % 3 == 0), tick * 700 % 65536)][-5:]
                    data = wire.encode_inputs(1, tick - len(recent) + 1, recent)
                    got["out"] += len(data)
                    await link.send(data)
                    due += 1 / 30
                    await asyncio.sleep(max(0, due - time.perf_counter()))

            async def read() -> None:
                last = 0.0
                async for data in link:
                    got["in"] += len(data)
                    if wire.decode(data)[0] == wire.SNAPSHOT:
                        now = time.perf_counter()
                        got["largest"] = max(got["largest"], len(data))
                        got["snaps"] += 1
                        if last:
                            got["gaps"].append(now - last)
                        last = now

            reading = asyncio.create_task(read())
            await send()
            reading.cancel()
        got["seconds"] = seconds
        return got

    async def run() -> list[dict]:
        return await asyncio.gather(*(one(o, s) for o in orders for s in range(4)))

    out.put(asyncio.run(run()))


async def measure(rooms: int, authority: bool, seconds: float, port: int) -> dict:
    os.environ.update(SHO_WORKER_SECRET=secrets.token_hex(16), SHO_WORKER_ID="load", SHO_WORKER_CAPACITY="500", SHO_BACKEND_URL="http://127.0.0.1:9",
                      SHO_WORKER_OUTBOX="/tmp/sho-load-outbox")
    from starbound_online.worker import main as w
    key = tickets.new_private_key()
    app = w.create_app()
    worker = app.state.worker
    worker.key = tickets.public_key(key)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error", ws_max_size=4096))
    task = asyncio.create_task(server.serve())
    while not server.started:  # noqa: ASYNC110
        await asyncio.sleep(0.05)
    orders = [order(i, authority) for i in range(rooms)]
    for o in orders:
        worker.order(o)
    out: multiprocessing.Queue = multiprocessing.get_context("spawn").Queue()
    n = min(3, rooms)
    crowd = [multiprocessing.get_context("spawn").Process(target=pilots, args=(port, key, orders[i::n], seconds, out)) for i in range(n)]
    for p in crowd:
        p.start()
    while not all(r.server.tick for r in worker.rooms.values()):  # noqa: ASYNC110
        await asyncio.sleep(0.05)
    lag = []
    begun, used = time.perf_counter(), resource.getrusage(resource.RUSAGE_SELF)
    while time.perf_counter() - begun < seconds - 1.5:
        at = time.perf_counter()
        await asyncio.sleep(0.01)
        lag.append(time.perf_counter() - at - 0.01)
    after, took = resource.getrusage(resource.RUSAGE_SELF), time.perf_counter() - begun
    steps, busy = sum(r.steps for r in worker.rooms.values()), sum(r.busy for r in worker.rooms.values())
    done = []
    for _ in crowd:
        done += await asyncio.get_running_loop().run_in_executor(None, out.get)
    for p in crowd:
        p.join()
    server.should_exit = True
    await task
    lag.sort()
    gaps = sorted(g for d in done for g in d["gaps"])
    return {"kind": "ranked" if authority else "judged", "rooms": rooms, "cpu_percent": round((after.ru_utime + after.ru_stime - used.ru_utime - used.ru_stime) / took * 100, 1),
            "tick_ms": round(busy / max(1, steps) * 1000, 3), "loop_late_p99_ms": round(lag[int(len(lag) * 0.99)] * 1000, 1),
            "down_kbit_s": round(sum(d["in"] for d in done) / len(done) / seconds * 8 / 1000, 1), "up_kbit_s": round(sum(d["out"] for d in done) / len(done) / seconds * 8 / 1000, 1),
            **({"snapshots_s": round(sum(d["snaps"] for d in done) / len(done) / seconds, 1), "gap_p99_ms": round(gaps[int(len(gaps) * 0.99)] * 1000, 1),
                "largest_snapshot": max(d["largest"] for d in done)} if gaps else {})}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--rooms", type=int, nargs="+", default=[1, 5, 10, 20])
    p.add_argument("--seconds", type=float, default=12)
    p.add_argument("--kind", choices=("ranked", "judged"))
    p.add_argument("--every", type=int, default=2, help="ticks between snapshots (2 is what the game uses)")
    p.add_argument("--port", type=int, default=8790)
    a = p.parse_args()
    rooms_module.SNAPSHOT_EVERY = a.every
    for kind in ([a.kind] if a.kind else ["ranked", "judged"]):
        for i, rooms in enumerate(a.rooms):
            print(json.dumps(asyncio.run(measure(rooms, kind == "ranked", a.seconds, a.port + i))), flush=True)


if __name__ == "__main__":
    main()
