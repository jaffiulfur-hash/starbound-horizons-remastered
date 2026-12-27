"""A short first flight for each mode. It runs the real rules on this machine alone: no server, no rewards."""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from ..content import STARTER_LOADOUT
from ..netplay.client import MatchClient, View
from ..netplay.server import SNAPSHOT_EVERY, MatchServer
from ..protocol import wire
from ..simulation import bots
from ..simulation.presets import PRESETS
from ..simulation.ships import ACTIVE, DT, IDLE
from ..simulation.world import PilotSpec

if TYPE_CHECKING:
    from .main import App


class LocalSession:
    """What the flight screen needs of a match, without a network."""

    dedicated = verified = worker_ok = False
    hosting = True
    rtt = worker_rtt = divergence = 0.0
    bad = host = slot = 0
    generation = 1
    connection = "none: this machine only"
    note = ""

    def __init__(self, preset: str, name: str, paint: str = "dusk") -> None:
        teams = PRESETS[preset].teams
        roster = [PilotSpec(0, 0, name, "kestrel", dict(STARTER_LOADOUT), paint=paint)]
        if teams == 2:
            roster.append(PilotSpec(1, 1, "Practice drone", "heron", dict(STARTER_LOADOUT)))
        self.config = {"preset": preset, "seed": 12, "roster": [p.to_wire() for p in roster]}
        self.server, self.client = MatchServer(self.config), MatchClient(self.config, 0)
        self.controls = IDLE
        self.pilot: Callable[[Any], Any] | None = None
        self.phase, self.result = "playing", None
        self.welcomed: set[int] = set()
        self.drone = False  # whether the other side does anything yet
        self.next = self.next_input = time.monotonic()

    def update(self, now: float) -> None:
        if now - self.next > 0.5:
            self.next = self.next_input = now
        while self.next_input <= now:
            self.next_input += self.client.interval
            data = self.client.step(*(self.pilot(self) if self.pilot else self.controls), now)
            if data:
                self.server.receive(0, *wire.check_inputs(wire.decode(data)))
        while self.next <= now and self.phase == "playing":
            self.next += DT
            if self.drone and 1 in self.server.books:
                self.server.receive(1, self.server.tick + 1, [bots.pilot(self.server.world, 1)])
            self.server.step()
            if self.server.tick % SNAPSHOT_EVERY == 0 or self.server.world.result:
                self.client.on_snapshot(wire.decode(self.server.snapshot(0)), now)
                events = self.server.take_events(0)
                if events:
                    self.client.on_events(wire.decode(events))
            if self.server.world.result:
                self.result, self.phase = self.server.world.result.to_wire(), "over"


Step = tuple[str, str, Callable[["Tutorial", View], bool]]  # what to do, why, and whether it is done


def _moved(t: Tutorial, v: View) -> bool:
    return v.me is not None and math.hypot(v.me.x - t.start[0], v.me.y - t.start[1]) > 320


def _stopped(t: Tutorial, v: View) -> bool:
    return v.me is not None and math.hypot(v.me.vx, v.me.vy) < 25 and t.age > 0.5


FLY: list[Step] = [
    ("Fly with {up} {left} {down} {right}", "There is no friction out here: let go, and you keep drifting.", _moved),
    ("Hold {brake} to stop", "Braking works from any speed. Use it before you reach things.", _stopped),
]
BLACKOUT: list[Step] = [
    *FLY,
    ("Aim with the mouse and hold {fire}", "Watch the heat bar: at the top your weapon locks until it has cooled.", lambda t, v: v.me is not None and v.me.heat > 0.3),
    ("Follow a wreck marker, get close, and hold {scan}", "A scan takes a few seconds. Every wreck gives salvage; some hold a pod.", lambda t, v: bool(v.mode["pods"])),
    ("Press {interact} beside the pod to tow it", "Towing slows you down and switches your weapon off. In a crew, someone else can cover you or take over.",
     lambda t, v: v.me is not None and v.me.carry),
    ("Tow the pod to the extraction gate", "When the storm clock turns bright, get into a channel marked with arrows. Outside one, a storm burns your hull.",
     lambda t, v: bool(v.mode["banked"])),
    ("Hold {interact} at the gate to leave", "This is the choice in every run: go home with your salvage, or stay for a richer wave and a worse storm. Lose the ship, "
     "and you lose the salvage.", lambda t, v: False),
]
HEIST: list[Step] = [
    *FLY,
    ("Fly into the signal core in the middle", "It moves with the debris field. Touch it, and it is yours.", lambda t, v: v.mode["carrier"] == 0),
    ("Carry it to your uplink on the left", "Every eight seconds the carrier shows up on everyone's sensors. {interact} throws the core ahead, to a teammate or out of trouble.",
     lambda t, v: v.mode["score"][0] >= 1),
    ("Now the drone wakes up. Take the core from it", "Destroy a carrier and it drops the core. A destroyed ship is back after five seconds. First to three deliveries wins.",
     lambda t, v: t.woken and t.age > 1 and v.mode["score"][0] >= 2),
]


def _read(t: Tutorial, v: View) -> bool:
    return t.next_pressed


RANKED: list[Step] = [
    ("Ranked ships come from a shared armoury", "Everyone picks any hull and modules within the same power budget, owned or not, and skills are off. Set yours up in the hangar.", _read),
    ("Your first five games place you", "Your rating shows after that. It moves by who you beat, and leaving a match counts as a loss for you alone.", _read),
    ("If your connection drops, come straight back", "The match runs on a dedicated server, which holds your place for sixty seconds.", _read),
    ("Make one delivery to finish", "Take the core in the middle and carry it to your uplink on the left.", lambda t, v: v.mode["score"][0] >= 1),
]
STEPS = {"blackout": BLACKOUT, "heist": HEIST, "ranked": RANKED}
FLOWN = {"blackout": "blackout_solo", "heist": "heist_1v1", "ranked": "heist_1v1"}


class Tutorial:
    def __init__(self, app: App, mode: str, session: LocalSession) -> None:
        self.app, self.mode, self.session = app, mode, session
        self.steps, self.at = STEPS[mode], 0
        self.since = time.monotonic()
        self.start = (session.server.world.ships[0].x, session.server.world.ships[0].y)
        self.next_pressed = self.woken = self.done = False

    @property
    def age(self) -> float:
        return time.monotonic() - self.since

    def update(self, view: View) -> None:
        if self.session.phase == "over":
            self.done = True
        if self.done or not view.mode or view.me is None:
            return
        if view.me.state == ACTIVE and self.steps[self.at][2](self, view):
            self.at, self.since, self.next_pressed = self.at + 1, time.monotonic(), False
            self.app.sounds.play("scan")
            if self.at >= len(self.steps):
                self.done, self.at = True, len(self.steps) - 1
            elif "drone wakes" in self.steps[self.at][0]:
                self.session.drone = self.woken = True

    def draw(self, view: View) -> None:
        ui, t = self.app.ui, self.app.ui.t
        self.update(view)
        if self.done:
            x, y = ui.dialog(520, 220)
            ui.text(x + 30, y + 24, "You know enough to fly this", 25, t.text, True)
            ui.wrap(x + 30, y + 68, "Tutorials give no rewards. You can take this one again from the station whenever you like.", 460, 16, t.dim)
            if ui.button("Back to the station", (x + 30, y + 150, 220, 42), "main") or ui.enter:
                self.app.finish_tutorial(self.mode)
            return
        what, why, _ = self.steps[self.at]
        from .flight import key_label
        keys = {name: key_label(key) for name, key in self.app.bindings.items()}
        w = 330
        ui.panel((20, 96, w, 196), t.panel, t.signal)
        ui.text(36, 106, f"Tutorial: {self.at + 1} of {len(self.steps)}", 13, t.dim)
        y = ui.wrap(36, 126, what.format(**keys), w - 32, 18, t.signal, 1.25)
        ui.wrap(36, y + 4, why.format(**keys), w - 32, 14, t.text, 1.3)
        if self.steps[self.at][2] is _read and ui.button("Next", (36, 248, 110, 32), "main"):
            self.next_pressed = True
        if ui.button("Skip", (w - 74, 252, 80, 28), "quiet", size=14):
            self.app.finish_tutorial(self.mode)
