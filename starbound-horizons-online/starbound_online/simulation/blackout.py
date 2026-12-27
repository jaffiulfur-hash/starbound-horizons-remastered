"""Blackout Run: scan wrecks, tow the pods that hold survivors to the gate, and choose when to leave.

A storm cycle is a wave: calm, a visible countdown, then the storm, which burns every ship outside the safe channels.
How it ends, for the crew:

* ``success``: at least one pod was banked and every pilot who stayed connected got out.
* ``partial``: someone got out and someone didn't.
* ``destroyed``: nobody got out, and every ship was lost.
* ``timeout``: the clock ran out with nobody out.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .ships import ACTIVE, DOWNED, DT, ENEMY_STATS, EXTRACTED, GONE, INTERACT, SCAN, TICK_RATE, Ship
from .world import ENEMY_TEAM, Result, Rng, Rock, World

CALM, WARNING, STORM = 36 * TICK_RATE, 12 * TICK_RATE, 18 * TICK_RATE
CYCLE = CALM + WARNING + STORM
WAVES = 4
LIMIT = CYCLE * WAVES + 60 * TICK_RATE
GATE = (-2050.0, 0.0)
GATE_RADIUS = 230.0
SCAN_RANGE, SCAN_SECONDS = 360.0, 3.0
TOW_RANGE = 130.0
CHANNEL_HALF = 125.0
DOWN_SECONDS = 40
EXTRACT_SECONDS = 3.0
STORM_DAMAGE = 7.0  # a second in the first storm
STORM_GROWTH = 3.5


@dataclass
class Wreck:
    id: int
    x: float
    y: float
    wave: int
    pod: bool
    scan: float = 0.0  # 0..1

    def dump(self) -> list:
        return [self.id, self.x, self.y, self.wave, self.pod, self.scan]


@dataclass
class Pod:
    id: int
    x: float
    y: float
    vx: float
    vy: float
    wave: int
    banked: bool = False
    carrier: int = -1

    def dump(self) -> list:
        return [self.id, self.x, self.y, self.vx, self.vy, self.wave, self.banked, self.carrier]


class BlackoutWorld(World):
    mode = "blackout"
    bounds = (2600.0, 1700.0)

    def build(self, rng: Rng) -> None:
        self.solo = self.preset == "blackout_solo"
        self.crew = len(self.roster)
        self.wrecks: list[Wreck] = []
        self.pods: list[Pod] = []
        self.banked: list[int] = []  # the wave of each rescued pod
        self.wave = 0
        self.spawn_due: list[int] = []  # ticks at which another raider arrives
        self.exits: dict[int, dict] = {}  # slot -> the haul as it stood when they left
        spots = []
        while len(self.rocks) < 46:
            x, y, r = rng.range(-1500, 2500), rng.range(-1600, 1600), rng.range(34, 96)
            if all(math.hypot(x - a, y - b) > r + c + 90 for a, b, c in spots):
                spots.append((x, y, r))
                self.rocks.append(Rock(x, y, rng.range(5, 26), rng.range(0, 6.28), rng.range(-0.25, 0.25), r))
        # Where each wave's wrecks and safe channels go is fixed by the seed, so nobody has to send it.
        self.plan: list[list[tuple[float, float, bool]]] = []
        self.channels: list[list[list[tuple[float, float]]]] = []
        for wave in range(1, WAVES + 1):
            count = 2 + self.crew // 2 + (wave > 1)
            pods = 1 if self.solo else min(count, 1 + (self.crew >= 3) + (wave > 2))
            places: list[tuple[float, float, bool]] = []
            taken = [(x, y) for older in self.plan for x, y, _ in older]
            while len(places) < count:
                x, y = rng.range(-250 + 380 * wave, 760 + 420 * wave), rng.range(-1350, 1350)
                if (all(math.hypot(x - a, y - b) > c + 110 for a, b, c in spots)
                        and all(math.hypot(x - a, y - b) > 420 for a, b, *_ in [*places, *taken])):
                    places.append((x, y, len(places) < pods))
            self.plan.append(places)
            lanes = []
            for side in (-1, 1):
                points = [GATE]
                for i in range(1, 6):
                    points.append((GATE[0] + i * 880.0, side * rng.range(150, 1050)))
                lanes.append(points)
            self.channels.append(lanes)

    def place(self, ship: Ship) -> None:
        ship.x, ship.y = GATE[0] - 60, GATE[1] + (ship.id - (self.crew - 1) / 2) * 90
        ship.guard = 60
        ship.spares = 1 if self.solo else 0

    # --- the storm ---
    def storm(self) -> tuple[str, int]:
        """The phase, and the ticks left in it."""
        if self.tick >= CYCLE * WAVES:
            return "storm", LIMIT - self.tick  # after the last wave it never lets up
        at = self.tick % CYCLE
        if at < CALM:
            return "calm", CALM - at
        if at < CALM + WARNING:
            return "warning", CALM + WARNING - at
        return "storm", CYCLE - at

    def lanes(self) -> list[list[tuple[float, float]]]:
        return self.channels[max(0, min(WAVES, self.wave) - 1)]

    def sheltered(self, x: float, y: float) -> bool:
        if math.hypot(x - GATE[0], y - GATE[1]) < GATE_RADIUS:
            return True
        for lane in self.lanes():
            for (ax, ay), (bx, by) in zip(lane, lane[1:], strict=False):
                ux, uy = bx - ax, by - ay
                t = max(0.0, min(1.0, ((x - ax) * ux + (y - ay) * uy) / (ux * ux + uy * uy)))
                if math.hypot(x - ax - ux * t, y - ay - uy * t) < CHANNEL_HALF:
                    return True
        return False

    # --- the rules ---
    def can_fire(self, ship: Ship) -> bool:
        return not ship.carry  # a pod in tow takes the primary weapon's power

    def rules(self, pressed: dict[int, int], held: dict[int, int]) -> None:
        self.waves()
        crew = [s for s in self.pilots() if s.state == ACTIVE]
        for ship in crew:
            if held.get(ship.id, 0) & SCAN:
                self.scan(ship)
            if pressed.get(ship.id, 0) & INTERACT:
                self.grab(ship)
        self.haul(crew)
        self.downed(crew, held)
        phase, left = self.storm()
        if phase == "storm":
            burn = (STORM_DAMAGE + STORM_GROWTH * (self.wave - 1)) * (0.6 if self.solo else 1.0)
            for ship in crew:
                if not self.sheltered(ship.x, ship.y):
                    self.hurt(ship, burn * ship.stats.storm * DT, -1)
        for ship in crew:
            if ship.state == ACTIVE:
                self.leaving(ship, held.get(ship.id, 0))
        self.check_end()

    def waves(self) -> None:
        wave = min(WAVES, self.tick // CYCLE + 1)
        if wave != self.wave:
            self.wave = wave
            for x, y, pod in self.plan[wave - 1]:
                self.wrecks.append(Wreck(self.new_id(), x, y, wave, pod))
                if pod or not self.solo:  # someone else is picking the wreck over
                    self.add_foe("raider", x + 120, y, hunting=False)
            raiders = wave if self.solo else self.crew + wave
            start = self.tick + (14 if wave == 1 else 5) * TICK_RATE
            self.spawn_due += [start + i * 7 * TICK_RATE for i in range(raiders)]
            self.emit("wave", wave)
        if self.spawn_due and self.tick >= self.spawn_due[0]:
            self.spawn_due.pop(0)
            if sum(s.id >= 100 for s in self.ships.values()) < 12:
                hunters = 0 if self.solo and self.wave < 3 else 0.18 * (self.wave - 1)
                kind = "hunter" if self.rng.random() < hunters else "raider"
                self.add_foe(kind, self.bounds[0] - 40, self.rng.range(-1400, 1400), hunting=True)

    def add_foe(self, kind: str, x: float, y: float, hunting: bool) -> None:
        foe = Ship(self.new_id(), ENEMY_TEAM, kind, ENEMY_STATS[kind])
        foe.x, foe.y, foe.angle, foe.hold = x, y, math.pi, float(hunting)
        self.ships[foe.id] = foe

    def think(self, ship: Ship) -> tuple[int, float, float, float]:
        best, best_d = None, 1e9 if ship.hold else 720.0  # a guard waits until someone comes near, or shoots it
        if not ship.hold and ship.last_hit_by >= 0:
            ship.hold = 1.0
        for other in self.pilots():
            if other.state != ACTIVE or math.hypot(other.x - GATE[0], other.y - GATE[1]) < GATE_RADIUS:
                continue
            d = math.hypot(other.x - ship.x, other.y - ship.y) * (0.6 if other.carry else 1.0)  # they want the pod
            if d < best_d:
                best, best_d = other, d
        if best is None:
            return 0, 0.0, 0.0, ship.angle
        return self.chase(ship, best, 260)

    def scan(self, ship: Ship) -> None:
        for wreck in self.wrecks:
            if wreck.scan < 1 and math.hypot(wreck.x - ship.x, wreck.y - ship.y) < SCAN_RANGE:
                wreck.scan += ship.stats.scan * DT / SCAN_SECONDS
                if wreck.scan >= 1:
                    wreck.scan = 1.0
                    self.count(ship.id, "scans")
                    self.count(ship.id, "alloy", round((6 + 3 * wreck.wave) * ship.stats.salvage))
                    self.count(ship.id, "circuits", 1 + wreck.wave // 2)
                    if wreck.pod:
                        self.pods.append(Pod(self.new_id(), wreck.x + 46, wreck.y, 0.0, 0.0, wreck.wave))
                    self.emit("scanned", ship.id, wreck.id, wreck.pod)
                return

    def grab(self, ship: Ship) -> None:
        if ship.carry:
            self.drop(ship)
            return
        near = [(math.hypot(p.x - ship.x, p.y - ship.y), p) for p in self.pods if not p.banked]
        near = [(d, p) for d, p in near if d < TOW_RANGE + (60 if p.carrier >= 0 else 0)]
        if not near:
            return
        pod = min(near, key=lambda item: (item[0], item[1].id))[1]
        if pod.carrier >= 0:  # taking over the tow from a teammate
            self.ships[pod.carrier].carry = 0
        pod.carrier, ship.carry = ship.id, pod.id
        self.count(ship.id, "tows")
        self.emit("tow", ship.id, pod.id)

    def drop(self, ship: Ship) -> None:
        for pod in self.pods:
            if pod.id == ship.carry:
                pod.carrier = -1
                self.emit("dropped", ship.id, pod.id)
        ship.carry = 0

    def haul(self, crew: list[Ship]) -> None:
        for pod in self.pods:
            if pod.banked:
                continue
            carrier = self.ships.get(pod.carrier)
            if carrier is not None and carrier.state == ACTIVE:
                # the pod trails behind on a short line
                ox, oy = pod.x - carrier.x, pod.y - carrier.y
                d = math.hypot(ox, oy) or 1.0
                want = 52.0
                pod.vx = carrier.vx + (ox / d * want - ox) * 6
                pod.vy = carrier.vy + (oy / d * want - oy) * 6
                for mate in crew:
                    if mate is not carrier and math.hypot(mate.x - carrier.x, mate.y - carrier.y) < 520:
                        self.count(mate.id, "escort", DT)
            else:
                pod.carrier = -1
                pod.vx *= 0.97
                pod.vy *= 0.97
            pod.x += pod.vx * DT
            pod.y += pod.vy * DT
            if math.hypot(pod.x - GATE[0], pod.y - GATE[1]) < GATE_RADIUS * 0.8:
                pod.banked = True
                self.banked.append(pod.wave)
                if carrier is not None:
                    carrier.carry = 0
                    self.count(carrier.id, "rescues")
                pod.carrier = -1
                self.emit("banked", carrier.id if carrier is not None else -1, pod.id, pod.wave)

    def on_destroyed(self, ship: Ship, by: int) -> None:
        self.drop(ship)
        if ship.id >= 100:
            self.count(by, "alloy", 3 if ship.kind == "raider" else 6)
            ship.state = GONE
            del self.ships[ship.id]
        elif self.solo and not ship.spares:
            ship.state = GONE
        else:  # out of action until someone restarts it (alone, the one emergency restart does)
            ship.state, ship.restart, ship.timer = DOWNED, 0.0, DOWN_SECONDS * TICK_RATE
            self.emit("downed", ship.id)

    def downed(self, crew: list[Ship], held: dict[int, int]) -> None:
        for ship in self.pilots():
            if ship.state != DOWNED:
                continue
            ship.timer -= 1
            if self.solo and ship.timer < (DOWN_SECONDS - 3) * TICK_RATE:
                ship.spares -= 1
                self.add_restart(ship, ship, 100)
                self.tally[ship.id]["restarts"] = 0.0  # the ship did that, not the pilot
                ship.guard = 90
                continue
            for mate in crew:  # anyone can restart a ship by holding Interact beside it
                if held.get(mate.id, 0) & INTERACT and math.hypot(mate.x - ship.x, mate.y - ship.y) < 110:
                    self.add_restart(ship, mate, 26 * mate.stats.repair * DT)
                    if ship.state == ACTIVE:
                        break
            if ship.state == DOWNED and ship.timer <= 0:
                ship.state = GONE
                self.emit("lost", ship.id)

    def leaving(self, ship: Ship, buttons: int) -> None:
        inside = math.hypot(ship.x - GATE[0], ship.y - GATE[1]) < GATE_RADIUS
        if inside and self.banked and not ship.carry and buttons & INTERACT:
            ship.hold += DT
            if ship.hold >= EXTRACT_SECONDS:
                ship.state, ship.hold = EXTRACTED, 0.0
                self.exits[ship.id] = {"rescued": len(self.banked), "waves": list(self.banked), "tick": self.tick}
                self.emit("extracted", ship.id)
        else:
            ship.hold = max(0.0, ship.hold - 2 * DT)

    def check_end(self) -> None:
        crew = self.pilots()
        out = [s for s in crew if s.state == EXTRACTED]
        flying = [s for s in crew if s.state in (ACTIVE, DOWNED)]
        restartable = any(s.state == ACTIVE for s in crew) or self.solo
        late = self.tick >= LIMIT
        if flying and restartable and not late:
            return
        stayed = [s for s in crew if not s.gone_player]
        if out:
            outcome = "success" if stayed and all(s.state == EXTRACTED for s in stayed) else "partial"
        else:
            outcome = "timeout" if late and flying else "destroyed"
        self.finish(outcome)

    def finish(self, outcome: str) -> None:
        pilots = {}
        for ship in self.pilots():
            tally = dict(self.tally[ship.id])
            exit = self.exits.get(ship.id)
            waves = exit["waves"] if exit else list(self.banked)
            if exit:
                # A pod counts for more the later its wave: what staying was for.
                tally["isotope"] = float(sum(wave - 1 for wave in waves))
                tally["bonus"] = float(sum(25 * (wave - 1) for wave in waves))
            else:  # lost or out of time: the rescues stand, the salvage doesn't
                tally["alloy"] = tally["circuits"] = 0.0
            pilots[ship.id] = {**{k: round(v, 1) for k, v in tally.items()}, "extracted": exit is not None,
                               "crew_rescues": len(waves), "left": ship.gone_player}
        self.result = Result(outcome, -1, self.tick, [len(self.banked)], pilots)
        self.emit("over", outcome)

    def dump_mode(self) -> dict:
        return {"wrecks": [w.dump() for w in self.wrecks], "pods": [p.dump() for p in self.pods], "banked": self.banked[:],
                "wave": self.wave, "spawn": self.spawn_due[:], "exits": {str(k): v for k, v in self.exits.items()}}

    def load_mode(self, data: dict) -> None:
        self.wrecks = [Wreck(*row) for row in data["wrecks"]]
        self.pods = [Pod(*row) for row in data["pods"]]
        self.banked, self.wave, self.spawn_due = list(data["banked"]), data["wave"], list(data["spawn"])
        self.exits = {int(k): v for k, v in data["exits"].items()}
