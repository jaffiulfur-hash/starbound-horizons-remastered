"""Signal Heist: take the core from the middle of the debris field to your own uplink. First to three wins.

Ends as ``win`` (three deliveries, a lead at six minutes, or the next delivery in sudden death), ``draw`` (still level a
minute later) or ``forfeit`` (one side has nobody left).
"""

from __future__ import annotations

import math

from .ships import ACTIVE, DT, GONE, INTERACT, TICK_RATE, Ship
from .world import Result, Rng, Rock, World

TARGET = 3
REGULATION = 6 * 60 * TICK_RATE
SUDDEN_DEATH = 60 * TICK_RATE
COUNTDOWN = 3 * TICK_RATE
RESPAWN = 5 * TICK_RATE
UPLINKS = ((-1380.0, 0.0), (1380.0, 0.0))
UPLINK_RADIUS = 130.0
SENSOR_RANGE = 950.0
REVEAL_EVERY, REVEAL_FOR = 8 * TICK_RATE, 2 * TICK_RATE
CORE_RADIUS = 46.0
CORE_RETURN = 12 * TICK_RATE
ASSIST_WINDOW = 10 * TICK_RATE
CORE_ID = 1


class HeistWorld(World):
    mode = "heist"
    bounds = (1600.0, 1050.0)

    def build(self, rng: Rng) -> None:
        self.score = [0, 0]
        self.core = [0.0, 0.0, 0.0, 0.0]  # x, y, vx, vy
        self.carrier = -1
        self.idle = 0  # ticks the core has lain loose away from the middle
        self.held_since = 0
        self.no_grab: list[int] = [-1, 0]  # who just let go of it, and until when they can't take it back
        self.helpers: dict[int, int] = {}  # slot -> tick of the last thing they did for this run
        for ring, (radius, count, size) in enumerate(((330, 6, 34), (560, 9, 46), (800, 10, 42))):
            rate = rng.range(0.05, 0.09) * (1 if ring % 2 else -1)
            for i in range(count):
                self.rocks.append(Rock(0, 0, radius + rng.range(-40, 40), math.tau * i / count + rng.range(-0.18, 0.18),
                                       rate, size * rng.range(0.7, 1.3)))

    def place(self, ship: Ship) -> None:
        x, y = UPLINKS[ship.team]
        mates = [p.slot for p in self.roster if p.team == ship.team]
        ship.x, ship.y = x, y + (mates.index(ship.id) - (len(mates) - 1) / 2) * 110
        ship.angle = 0.0 if x < 0 else math.pi
        ship.vx = ship.vy = 0.0
        ship.guard = 60

    def frozen(self) -> bool:
        return self.tick <= COUNTDOWN

    @property
    def clock(self) -> int:
        """Ticks played since the countdown."""
        return max(0, self.tick - COUNTDOWN)

    def revealed(self) -> bool:
        return self.carrier >= 0 and (self.tick - self.held_since) % REVEAL_EVERY < REVEAL_FOR

    def sees(self, team: int, ship: Ship) -> bool:
        """Whether a team's sensors have this ship. Anything they don't have never leaves the server."""
        if ship.team == team or (ship.id == self.carrier and self.revealed()):
            return True
        return any(mate.team == team and mate.state == ACTIVE and math.hypot(mate.x - ship.x, mate.y - ship.y) < SENSOR_RANGE
                   for mate in self.pilots())

    def rules(self, pressed: dict[int, int], held: dict[int, int]) -> None:
        for ship in self.pilots():
            if ship.state == GONE and not ship.gone_player:
                ship.timer -= 1
                if ship.timer <= 0:
                    ship.state, ship.hull, ship.shield = ACTIVE, ship.stats.hull, ship.stats.shield
                    ship.heat, ship.hot, ship.charge = 0.0, False, 100.0
                    self.place(ship)
                    self.emit("respawn", ship.id)
        if self.carrier >= 0:
            self.carry(self.ships[self.carrier], pressed)
        else:
            self.loose()
        self.check_end()

    def carry(self, ship: Ship, pressed: dict[int, int]) -> None:
        if pressed.get(ship.id, 0) & INTERACT:  # a pass: it keeps the ship's speed and a push forward
            self.release(ship, math.cos(ship.angle) * 380, math.sin(ship.angle) * 380)
            return
        self.core = [ship.x, ship.y, ship.vx, ship.vy]
        ux, uy = UPLINKS[ship.team]
        if math.hypot(ship.x - ux, ship.y - uy) < UPLINK_RADIUS:
            self.score[ship.team] += 1
            self.count(ship.id, "deliveries")
            for slot, tick in self.helpers.items():
                if slot != ship.id and self.ships[slot].team == ship.team and self.tick - tick < ASSIST_WINDOW:
                    self.count(slot, "assists")
            self.emit("delivered", ship.id, ship.team, self.score[0], self.score[1])
            ship.carry, self.carrier = 0, -1
            self.reset_core()

    def loose(self) -> None:
        x, y, vx, vy = self.core
        self.core = [x + vx * DT, y + vy * DT, vx * 0.975, vy * 0.975]
        self.core[0] = max(-self.bounds[0], min(self.bounds[0], self.core[0]))
        self.core[1] = max(-self.bounds[1], min(self.bounds[1], self.core[1]))
        if math.hypot(*self.core[:2]) > 5:
            self.idle += 1
            if self.idle > CORE_RETURN:
                self.reset_core()
                self.emit("core_reset")
        if self.frozen():
            return
        best, best_d = None, 1e9
        for ship in self.pilots():
            if ship.state != ACTIVE or (ship.id == self.no_grab[0] and self.tick < self.no_grab[1]):
                continue
            d = math.hypot(ship.x - self.core[0], ship.y - self.core[1])
            if d < CORE_RADIUS + ship.stats.radius and d < best_d:
                best, best_d = ship, d
        if best is not None:
            self.carrier, best.carry, self.held_since, self.idle = best.id, CORE_ID, self.tick, 0
            self.count(best.id, "steals")
            self.helpers = {k: v for k, v in self.helpers.items() if self.ships[k].team == best.team}
            self.emit("stolen", best.id)

    def reset_core(self) -> None:
        self.core, self.idle, self.helpers = [0.0, 0.0, 0.0, 0.0], 0, {}

    def release(self, ship: Ship, px: float = 0.0, py: float = 0.0) -> None:
        if self.carrier != ship.id:
            return
        self.core = [ship.x, ship.y, ship.vx + px, ship.vy + py]
        self.carrier, ship.carry, self.idle = -1, 0, 0
        self.no_grab = [ship.id, self.tick + 20]
        self.helpers[ship.id] = self.tick
        self.emit("core_loose", ship.id)

    def drop(self, ship: Ship) -> None:
        self.release(ship)

    def on_destroyed(self, ship: Ship, by: int) -> None:
        self.release(ship)
        if by in self.stats:
            self.helpers[by] = self.tick
        ship.state, ship.timer = GONE, RESPAWN

    def check_end(self) -> None:
        a, b = self.score
        present = {s.team for s in self.pilots() if not s.gone_player}
        if len(present) < 2:
            self.finish("forfeit" if present else "abandoned", present.pop() if present else -1)
        elif max(a, b) >= TARGET or (self.clock >= REGULATION and a != b):
            self.finish("win", 0 if a > b else 1)
        elif self.clock >= REGULATION + SUDDEN_DEATH:
            self.finish("draw", -1)
        elif self.clock == REGULATION:
            self.emit("sudden_death")

    def finish(self, outcome: str, winner: int) -> None:
        pilots = {s.id: {**{k: round(v, 1) for k, v in self.tally[s.id].items()}, "team": s.team, "left": s.gone_player}
                  for s in self.pilots()}
        self.result = Result(outcome, winner, self.tick, self.score[:], pilots)
        self.emit("over", outcome, winner)

    def dump_mode(self) -> dict:
        return {"score": self.score[:], "core": self.core[:], "carrier": self.carrier, "idle": self.idle,
                "since": self.held_since, "no_grab": self.no_grab[:], "helpers": {str(k): v for k, v in self.helpers.items()}}

    def load_mode(self, data: dict) -> None:
        self.score, self.core, self.carrier, self.idle = list(data["score"]), list(data["core"]), data["carrier"], data["idle"]
        self.held_since, self.no_grab = data["since"], list(data["no_grab"])
        self.helpers = {int(k): v for k, v in data["helpers"].items()}
