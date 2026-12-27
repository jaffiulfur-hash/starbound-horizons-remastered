"""The desktop game: a window, the screens, and the network on a thread of its own.

    starbound-online [--server URL] [--profile NAME] [--window 1280x720]
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Callable
from concurrent.futures import Future
from typing import Any

import pygame

from .. import __version__
from . import art, autopilot, screens
from .api import ApiError
from .core import Core
from .flight import Flight, bindings
from .runtime import Runtime
from .sound import Sounds
from .store import Store
from .tutorial import FLOWN, LocalSession, Tutorial
from .ui import THEMES, UI

HUB = {"station", "hangar", "crew", "network", "career", "boards", "settings", "queue"}


class App:
    def __init__(self, store: Store, server: str | None = None, size: tuple[int, int] = (1280, 720)) -> None:
        self.store = store
        self.core = Core(store, server)
        self.net = Runtime()
        self.size = size
        self.window()
        pygame.display.set_caption("Starbound Horizons Online")
        pygame.display.set_icon(art.icon(64))
        pygame.key.set_repeat(400, 35)
        self.ui = UI(pygame.display.get_surface())
        self.sounds = Sounds(store.settings["volume"])
        self.ui.on_press = lambda: self.sounds.play("press")
        self.sky = art.Sky(self.ui.t, store.settings["effects"])
        self.screen = "connect"
        self.state: dict[str, Any] = {}
        self.busy: dict[str, tuple[Future, Callable | None]] = {}
        self.errors: dict[str, str] = {}
        self.toasts: list[tuple[float, str, str]] = []
        self.fetched: dict[str, tuple[str, Any, str]] = {}
        self.flight: Flight | None = None
        self.tutorial: Tutorial | None = None
        self.focused = self.running = True
        self.queue_seen: tuple[str, float] = ("", 0.0)
        self.was_ready = False
        self.clock = pygame.time.Clock()
        self.bindings = bindings(store.settings)
        self.ui.set_field("server", self.core.server)
        self.connect()

    def window(self) -> None:
        flags = pygame.FULLSCREEN if self.store.settings["fullscreen"] else pygame.RESIZABLE
        pygame.display.set_mode((0, 0) if self.store.settings["fullscreen"] else self.size, flags)

    # --- starting things, and hearing how they went ---
    def do(self, key: str, start: Callable[[], Any], then: Callable[[Any], Any] | None = None) -> None:
        if key in self.busy:
            return
        self.errors[key] = ""
        self.busy[key] = (self.net.start(start()), then)

    def settle(self) -> None:
        for key, (future, then) in list(self.busy.items()):
            if not future.done():
                continue
            del self.busy[key]
            error = future.exception()
            if error is None:
                if then is not None:
                    then(future.result())
            else:
                self.errors[key] = explain(error)
                if key not in ("connect", "signin", "reset", "verify", "pilot", "act", "party", "friends", "queue", "account", "codes", "restore"):
                    self.toast(self.errors[key], "error")
        for key, (state, future, _) in list(self.fetched.items()):
            if state == "loading" and future.done():
                error = future.exception()
                self.fetched[key] = ("error", None, explain(error)) if error else ("ok", future.result(), "")

    def fetch(self, key: str, load: Callable[[], Any]) -> tuple[str, Any]:
        if key not in self.fetched:
            if len(self.fetched) > 40:
                self.fetched.clear()
            self.fetched[key] = ("loading", self.net.start(load()), "")
        state, data, _ = self.fetched[key]
        return state, None if state == "loading" else data

    def toast(self, words: str, kind: str = "info") -> None:
        self.toasts.append((time.monotonic() + 6, words, kind))

    # --- getting in ---
    def connect(self) -> None:
        async def begin() -> bool:
            await self.core.open()
            return await self.core.restore()

        self.screen = "connect"
        self.do("connect", begin, lambda back: self.arrived() if back else self.go("signin"))

    def use_server(self, address: str) -> None:
        self.core.server = self.store.settings["server"] = address.strip().rstrip("/")
        self.store.save()
        self.connect()

    def sign_in(self, email: str, password: str, new: bool) -> None:
        self.do("signin", lambda: (self.core.register if new else self.core.login)(email, password, screens.DEVICE), lambda _: self.arrived())

    def arrived(self) -> None:
        self.ui.set_field("password")
        self.ui.set_field("code")
        if self.core.account and not self.core.account["verified"]:
            self.go("verify")
        else:
            self.go("pilots")

    def after_reset(self, answer: dict) -> None:
        self.toast(answer["message"])
        self.ui.set_field("password")
        self.ui.set_field("code")
        self.state["signin"] = "in"

    def choose_pilot(self, pilot: str) -> None:
        def ready(_: Any) -> None:
            self.store.settings["pilot"] = pilot
            self.store.save()
            self.state.pop("ranked", None)
            self.state.pop("ship", None)
            self.apply_prefs()
            self.go("station")

        self.do("pilot", lambda: self.core.choose_pilot(pilot), ready)

    def go(self, screen: str) -> None:
        if screen != self.screen:
            self.fetched = {k: v for k, v in self.fetched.items() if k == "seasons"}
            self.ui.focus = ""
            self.state["binding"] = None
        self.screen = screen

    # --- settings ---
    def pref(self, name: str) -> Any:
        return self.core.save["data"].get("preferences", {}).get(name, {"palette": "deep", "hud_scale": 1.0, "aim_line": True, "tips": True}[name])

    def change_setting(self, name: str, value: Any) -> None:
        if self.store.settings[name] == value:
            return
        self.store.settings[name] = value
        self.store.save()
        if name == "keys":
            self.bindings = bindings(self.store.settings)
        elif name == "volume":
            self.sounds.volume = value
        elif name == "effects":
            self.sky = art.Sky(self.ui.t, value)
        elif name == "fullscreen":
            self.window()
            self.ui.resize(pygame.display.get_surface())

    def core_edit(self, change: Callable[[dict], Any]) -> None:
        self.net.call(self.core.edit_save, change)

    def change_pref(self, name: str, value: Any) -> None:
        if self.pref(name) != value:
            self.core_edit(lambda d: d.setdefault("preferences", {}).update({name: value}))

    def apply_prefs(self) -> None:
        theme = THEMES[self.pref("palette")]
        if theme is not self.ui.t:
            self.ui.t = theme
            self.ui.cache.clear()
            self.sky = art.Sky(theme, self.store.settings["effects"])

    # --- the station ---
    def act(self, what: str, **body: Any) -> None:
        self.do("act", lambda: self.core.act(what, **body))

    def use_loadout(self, ship: dict, entry: dict) -> None:
        async def fit() -> None:
            # Taking everything out first: moving one module at a time could pass through a fitting that is over the budget.
            for slot, item in entry["modules"].items():
                if ship["slots"].get(slot, {}).get("item") != item:
                    await self.core.act("equip", ship_id=ship["id"], slot=slot, item_id=None)
            for slot, item in entry["modules"].items():
                if ship["slots"].get(slot, {}).get("item") != item:
                    await self.core.act("equip", ship_id=ship["id"], slot=slot, item_id=item)

        self.do("act", fit)

    def on_party(self, party: dict | None) -> None:
        self.core.party = party
        self.ui.set_field("join")

    def join_queue(self, preset: str, fill: bool = True) -> None:
        self.state["asked_receipt"] = False
        self.do("queue", lambda: self.core.join_queue(preset, fill), lambda _: self.go("queue") if self.core.queue else None)

    def queued_for(self) -> float:
        q = self.core.queue
        if q is None:
            return 0.0
        if self.queue_seen[0] != q["id"]:
            self.queue_seen = (q["id"], time.monotonic() - q["waited"])
        return time.monotonic() - self.queue_seen[1]

    def copy(self, words: str) -> None:
        try:
            pygame.scrap.put_text(words)
            self.toast("Copied.")
        except (pygame.error, AttributeError):
            self.toast("This system wouldn't let the game copy that.", "error")

    def show_codes(self, answer: dict) -> None:
        self.state["codes"] = answer["codes"]
        self.ui.set_field("confirm")

    # --- flying ---
    def start_tutorial(self, mode: str) -> None:
        name = self.core.pilot["callsign"] if self.core.pilot else "You"
        session = LocalSession(FLOWN[mode], name, self.core.pilot["paint"] if self.core.pilot else "dusk")
        self.tutorial = Tutorial(self, mode, session)
        self.flight = Flight(self, session, self.tutorial)

    def finish_tutorial(self, mode: str) -> None:
        self.flight = self.tutorial = None
        if self.core.pilot is not None:
            self.core_edit(lambda d: d.setdefault("tutorials", {}).update({mode: True}))
        self.screen = "station" if self.core.pilot else "connect"

    def leave_match(self, then: Callable[[], None] | None = None) -> None:
        if self.tutorial is not None:
            self.finish_tutorial(self.tutorial.mode)
            return
        self.flight = None
        self.go("station" if self.core.pilot else "pilots")
        self.do("leave", self.core.leave_match, lambda _: then() if then else None)

    def follow_core(self) -> None:
        """Go where the network's side of the game says."""
        core = self.core
        while core.notices:
            kind, words = core.notices.popleft()
            self.toast(words, kind)
        if core.account is None and self.screen in HUB - {"settings"} | {"pilots", "verify"} and "signout" not in self.busy:
            self.flight = None
            self.go("signin")
        ready = core.ready is not None
        if ready and not self.was_ready:
            self.sounds.play("ready")
        self.was_ready = ready
        if self.tutorial is not None:
            if core.match is None and not ready:
                return
            self.finish_tutorial(self.tutorial.mode)
        match = core.match
        if match is None or "leave" in self.busy:
            if self.flight is not None:
                self.flight = None
                self.go("station")
            return
        if self.flight is None and self.screen != "debrief":
            self.flight = Flight(self, match)
            self.state["asked_receipt"] = False
        elif self.flight is not None and self.flight.session is not match:
            self.flight = Flight(self, match)
        if self.flight is not None and match.phase == "over" and self.flight.over_at and time.monotonic() - self.flight.over_at > 2.6:
            self.flight = None
            self.screen = "debrief"
            if core.receipt and core.receipt.get("level", 0) > core.receipt.get("level_before", 9999):
                self.sounds.play("level")

    # --- the loop ---
    def frame(self) -> None:
        events = []
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
            elif event.type in (pygame.WINDOWFOCUSGAINED, pygame.WINDOWFOCUSLOST):
                self.focused = event.type == pygame.WINDOWFOCUSGAINED
            elif event.type == pygame.VIDEORESIZE and not self.store.settings["fullscreen"]:
                self.size = event.size
                self.ui.resize(pygame.display.get_surface())
            elif screens.capture_binding(self, event):
                continue
            else:
                events.append(event)
                if self.flight is not None:
                    self.flight.handle(event)
        self.settle()
        self.follow_core()
        self.apply_prefs()
        self.ui.begin(events)
        now = time.monotonic()
        if self.tutorial is not None:
            self.tutorial.session.update(now)
        if self.flight is not None:
            self.flight.draw(now)
        else:
            screens.SCREENS[self.screen](self)
            if self.screen in HUB:
                screens.dialogs(self)
        screens.notices(self)
        pygame.display.flip()

    def run(self) -> None:
        while self.running:
            self.frame()
            self.clock.tick(self.store.settings["fps"])
        self.close()

    def close(self) -> None:
        try:
            self.net.start(self.core.close()).result(5)
        except Exception:  # it is going away either way
            pass
        self.net.stop()
        pygame.quit()


def explain(error: BaseException) -> str:
    if isinstance(error, ApiError):
        reasons = error.data.get("reasons") if error.data else None
        return " ".join(reasons) if reasons else error.message
    return f"Something went wrong ({type(error).__name__})."


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--server", help="the backend's address (kept in the settings otherwise)")
    parser.add_argument("--profile", default="default", help="separate settings and sign-in, to run several on one machine")
    parser.add_argument("--window", default="1280x720")
    parser.add_argument("--autopilot", action="store_true", help="let a script fly in matches (you still use the screens)")
    parser.add_argument("--smoke-test", action="store_true", help="open, draw the first screens, and leave: for checking a build")
    parser.add_argument("--version", action="version", version=__version__)
    args = parser.parse_args()
    pygame.init()
    w, h = (int(x) for x in args.window.lower().split("x"))
    app = App(Store(args.profile, use_keyring=not args.smoke_test), args.server, (w, h))
    if args.autopilot:
        app.core.on_match = autopilot.take_over
    if args.smoke_test:
        sys.exit(smoke(app))
    app.run()


def smoke(app: App) -> int:
    """Everything a build could be missing: the font, the sounds, the rules, WebRTC and its codecs, the screens and a flight."""
    from .peers import PeerLink

    async def offer() -> bool:
        link = PeerLink(0, [], False, lambda *_: None, lambda *_: None, lambda *_: None)
        sdp = (await link.offer())["sdp"]
        await link.close()
        return "webrtc-datachannel" in sdp

    ok = app.net.start(offer()).result(20)
    for _ in range(20):
        app.frame()
    app.start_tutorial("blackout")
    app.tutorial.session.pilot = autopilot.fly  # type: ignore[union-attr]
    end = time.monotonic() + 4
    while time.monotonic() < end:
        app.frame()
        app.clock.tick(60)
    moved = app.tutorial is not None and app.tutorial.at > 0
    app.close()
    print(f"smoke test: webrtc {'ok' if ok else 'FAILED'}, flight {'ok' if moved else 'FAILED'}, version {__version__}", flush=True)
    return 0 if ok and moved else 1


if __name__ == "__main__":
    main()
