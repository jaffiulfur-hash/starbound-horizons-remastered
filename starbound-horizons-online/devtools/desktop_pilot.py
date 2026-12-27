"""Plays the desktop game through its own buttons and fields, as a person would, except for the flying (a script does that).

It registers, reads its code from the mail catcher, makes a pilot, picks a country, makes or joins a crew, flies, and looks
round the station. Used by ``two_clients --auto`` and by the tests; ``--shots`` keeps a picture of every screen.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable
from pathlib import Path

import pygame

from starbound_online.client import autopilot
from starbound_online.client.headless import read_code
from starbound_online.client.main import App
from starbound_online.client.store import Store


class Hands:
    def __init__(self, app: App, shots: Path | None = None, fps: int = 60) -> None:
        self.app, self.shots, self.fps, self.taken = app, shots, fps, 0

    def frames(self, n: int = 1) -> None:
        for _ in range(n):
            self.app.frame()
            self.app.clock.tick(self.fps)

    def until(self, ready: Callable[[], object], seconds: float = 30, what: str = "") -> None:
        end = time.monotonic() + seconds
        while not ready():
            if time.monotonic() > end:
                self.shot("stuck")
                raise SystemExit(f"waited too long for {what or 'something'}; on {self.app.screen}, showing {sorted(self.app.ui.hits)}, errors {self.app.errors}")
            self.frames()

    def press(self, name: str, seconds: float = 20) -> None:
        self.until(lambda: name in self.app.ui.hits, seconds, f"the button {name!r}")
        at = self.app.ui.hits[name].center
        pygame.event.post(pygame.event.Event(pygame.MOUSEBUTTONDOWN, pos=at, button=1))
        self.frames(2)

    def write(self, name: str, text: str) -> None:
        self.press(name)
        self.app.ui.fields[name].text, self.app.ui.fields[name].cursor = "", 0
        pygame.event.post(pygame.event.Event(pygame.TEXTINPUT, text=text))
        self.frames(2)

    def on(self, screen: str, seconds: float = 30) -> None:
        self.until(lambda: self.app.screen == screen and self.app.flight is None, seconds, f"the {screen} screen")
        self.frames(2)

    def shot(self, name: str) -> None:
        if self.shots:
            self.taken += 1
            self.frames(2)
            pygame.image.save(pygame.display.get_surface(), self.shots / f"{self.taken:02}-{name}.png")

    # --- longer things ---
    def sign_up(self, email: str, password: str, mail: str, callsign: str, country: str = "IS") -> None:
        self.on("signin")
        self.shot("sign-in")
        self.press("account:new")
        self.write("email", email)
        self.write("password", password)
        self.press("submit")
        self.on("verify")
        self.shot("verify")
        self.write("code", read_code(mail, email))
        self.press("Confirm")
        self.on("pilots")
        self.write("callsign", callsign)
        self.shot("pilots")
        self.press("Create")
        self.on("station")
        self.until(lambda: self.app.core.online and self.app.core.pings, what="the live connection")
        self.press("tab:network")
        self.press(f"country:{country}")
        self.until(lambda: "account" not in self.app.busy)
        self.shot("network")
        self.press("tab:station")

    def tour(self) -> None:
        for tab in ("station", "hangar", "crew", "career", "boards", "settings"):
            self.press(f"tab:{tab}")
            self.until(lambda: all(v[0] != "loading" for v in self.app.fetched.values()), what=f"{tab} to load")
            self.shot(tab)
        self.press("settings:keys")
        self.shot("controls")
        self.press("tab:hangar")
        for part in ("craft", "skills", "ranked"):
            self.press(f"hangar:{part}")
            self.shot(f"hangar-{part}")
        self.press("tab:station")

    def fly(self, seconds: float = 120, shots_at: tuple[float, ...] = (4, 14, 24, 36)) -> None:
        """Answer the ready check and see the match through to the debrief."""
        app = self.app
        self.until(lambda: app.core.ready or app.flight, 60, "a match")
        if app.core.ready and not app.core.ready["answered"]:
            self.shot("ready")
            self.press("Ready")
        self.until(lambda: app.flight, 30, "the flight to open")
        self.until(lambda: app.flight and app.flight.session.phase == "playing", 40, "play to begin")
        begun, waiting = time.monotonic(), list(shots_at)
        while app.flight is not None:
            self.frames()
            if waiting and time.monotonic() - begun > waiting[0]:
                self.shot(f"flight-{waiting.pop(0):.0f}s")
            if time.monotonic() - begun > seconds or app.flight and app.flight.session.phase == "failed":
                self.shot("flight-stuck")
                raise SystemExit("the match didn't finish")
        self.on("debrief")
        self.until(lambda: app.core.receipt or not app.core.match.verified, 30, "the receipt")
        self.shot("debrief")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--server", default="http://127.0.0.1:8600")
    p.add_argument("--mail", default="http://127.0.0.1:8625")
    p.add_argument("--profile", required=True)
    p.add_argument("--email", required=True)
    p.add_argument("--callsign", required=True)
    p.add_argument("--code-file", type=Path, required=True, help="where the leader leaves the crew's code for the others")
    p.add_argument("--lead", type=int, default=0, help="make the crew, and wait for this many in it")
    p.add_argument("--preset", default="blackout")
    p.add_argument("--shots", type=Path)
    p.add_argument("--window", default="1280x720")
    p.add_argument("--position", help="x,y of the window")
    p.add_argument("--tour", action="store_true")
    a = p.parse_args()
    pygame.init()
    if a.shots:
        a.shots.mkdir(parents=True, exist_ok=True)
    app = App(Store(a.profile, use_keyring=False), a.server, tuple(int(x) for x in a.window.split("x")))  # type: ignore[arg-type]
    if a.position:
        pygame.display.set_window_position(tuple(int(x) for x in a.position.split(",")))
    app.core.on_match = autopilot.take_over
    hands = Hands(app, a.shots)
    hands.sign_up(a.email, "correct horse battery", a.mail, a.callsign)
    if a.tour:
        hands.tour()
    hands.press("tab:crew")
    if a.lead:
        hands.press("Make a crew")
        hands.until(lambda: app.core.party, what="the crew")
        a.code_file.write_text(app.core.party["code"])  # type: ignore[index]
        hands.until(lambda: app.core.party and len(app.core.party["members"]) == a.lead, 60, "the crew to fill")
        hands.shot("crew-full")
        hands.press("tab:station")
        hands.press(f"Launch crew of {a.lead}")
    else:
        hands.until(lambda: a.code_file.exists() and len(a.code_file.read_text()) == 6, 60, "the crew's code")
        hands.write("join", a.code_file.read_text())
        hands.press("Join")
        hands.until(lambda: app.core.party, what="the crew")
    hands.fly()
    receipt, match = app.core.receipt, app.core.match
    assert match is not None
    print(json.dumps({"pilot": a.callsign, "match": match.id, "verified": match.verified, "outcome": match.result["outcome"],  # type: ignore[index]
                      "xp": receipt["xp"] if receipt else 0, "hosted": match.hosting, "connection": match.connection}), flush=True)
    hands.press("Back to the station")
    hands.on("station")
    if a.tour:
        hands.press("tab:career")
        hands.until(lambda: all(v[0] != "loading" for v in app.fetched.values()))
        hands.shot("career-after")
    app.close()


if __name__ == "__main__":
    sys.exit(main())
