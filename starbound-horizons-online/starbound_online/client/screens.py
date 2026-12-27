"""Every screen but the flight itself. Each is a function of the app: it draws what is so, and starts what was pressed."""

from __future__ import annotations

import math
import platform
import time
from collections.abc import Callable
from typing import TYPE_CHECKING

import pygame

from .. import __version__
from ..content import HULLS, MATERIALS, MODULES, PAINTS, POWER_BUDGET, RECIPES, SKILL_LEVELS, SKILLS, SLOTS, loadout_problem
from ..simulation.presets import PRESETS
from . import art
from .flight import ACTIONS, clock, key_label, outcome_words, pressed_name
from .ui import mix

if TYPE_CHECKING:
    from .main import App

TABS = (("station", "Station"), ("hangar", "Hangar"), ("crew", "Crew"), ("network", "Network"), ("career", "Career"), ("boards", "Boards"), ("settings", "Settings"))
SLOT_NAMES = {"weapon": "Weapon", "shield": "Shield", "engine": "Engine", "utility": "Utility"}
MODE_CARDS = (("blackout", "storm", "Blackout Run", "Rescue research pods from the wrecks. Then leave with your salvage, or stay for a richer wave and a worse storm.",
               "Co-op, 1–4 pilots"),
              ("heist", "core", "Signal Heist", "Steal the core from the moving debris and carry it home. The other side sees the carrier every few seconds.",
               "Casual, 2 against 2"),
              ("ranked", "rank", "Ranked Signal Heist", "The same heist on a dedicated server, with equal equipment and a rating for the season.", "Competitive, 2 against 2"))


def ping_words(app: App, region: str) -> str:
    ms = app.core.pings.get(region)
    return f"{ms:.0f} ms" if ms is not None else "no answer"


def where(region: dict) -> str:
    """Where a region really is, only as far as whoever set it up has said."""
    words = region["location"] or "location not stated"
    return words + (", simulated distance" if region["simulated"] else "")


# --- before signing in ---
def backdrop(app: App) -> None:
    ui = app.ui
    now = time.monotonic()
    app.sky.draw(ui.surface, now * 14, now * 4, ui.s)
    art.station(ui.surface, ui.surface.get_width() * 0.84, ui.surface.get_height() * 0.6, ui.h * 0.62 * ui.s, now, ui.t)


def title(app: App) -> None:
    ui = app.ui
    ui.text(60, 44, "STARBOUND HORIZONS", 34, ui.t.text, True)
    ui.text(60, 84, "ONLINE", 22, ui.t.signal, True)
    ui.text(60, ui.h - 34, f"Version {__version__}", 13, ui.t.dim)


def error_line(app: App, key: str, x: float, y: float, width: float) -> None:
    if app.errors.get(key):
        art.symbol(app.ui.surface, "down", (x + 8) * app.ui.s, (y + 9) * app.ui.s, 7 * app.ui.s, app.ui.t.foe)
        app.ui.wrap(x + 24, y, app.errors[key], width - 24, 15, app.ui.t.foe)


def connect(app: App) -> None:
    ui, t = app.ui, app.ui.t
    backdrop(app)
    title(app)
    ui.panel((60, 160, 520, 300), t.panel, t.line)
    if "connect" in app.busy:
        ui.spinner(98, 206)
        ui.text(124, 194, "Reaching the servers…", 20)
        ui.text(124, 226, app.core.server, 14, t.dim)
        return
    ui.text(90, 184, "Can't play online right now", 24, t.text, True)
    error_line(app, "connect", 90, 224, 460)
    address = ui.input("server", "Server address", (90, 310, 460, 40))
    if ui.button("Try again", (90, 372, 200, 44), "main") or ui.enter:
        app.use_server(address)
    if ui.button("Take a tutorial offline", (306, 372, 244, 44)):
        app.start_tutorial("blackout")


def signin(app: App) -> None:
    ui, t = app.ui, app.ui.t
    backdrop(app)
    title(app)
    x, w = 60, 440
    ui.panel((x, 140, w, 440), t.panel, t.line)
    x, w = x + 30, w - 60
    mode = app.state.setdefault("signin", "in")
    if mode in ("in", "new"):
        new = ui.choice("account", [("in", "Sign in"), ("new", "Create account")], mode, x, 164, w)
        if new != mode:
            app.state["signin"], app.errors["signin"] = new, ""
        email = ui.input("email", "Email address", (x, 240, w, 42))
        password = ui.input("password", "Password" if mode == "in" else "Password, at least 10 characters", (x, 316, w, 42), secret=True)
        busy = "signin" in app.busy
        label = ("Signing in…" if mode == "in" else "Creating…") if busy else ("Sign in" if mode == "in" else "Create account")
        if ui.button(label, (x, 380, w, 46), "main", not busy, name="submit") or (ui.enter and not busy):
            app.sign_in(email.strip(), password, mode == "new")
        error_line(app, "signin", x, 440, w)
        if ui.button("Forgot your password?", (x, 512, 200, 30), "quiet", size=14):
            app.state["signin"], app.errors["signin"] = "reset", ""
        if ui.button("Settings", (x + w - 100, 512, 100, 30), "quiet", size=14):
            app.go("settings")
        if not app.store.remembers:
            ui.wrap(60, 592, "This system has no credential store the game can use, so you will need to sign in each time.", 440, 13, t.dim)
        return
    # getting back in: a code by mail, or one of the recovery codes
    ui.text(x, 162, "Get back in", 24, t.text, True)
    ui.wrap(x, 196, "Ask for a code by mail, or use one of your recovery codes if you can't read that mailbox.", w, 14, t.dim)
    email = ui.input("email", "Email address", (x, 266, w - 140, 40))
    if ui.button("Send code", (x + w - 130, 266, 130, 40), enabled="reset" not in app.busy):
        app.do("reset", lambda: app.core.http.call("POST", "/auth/reset/request", {"email": email.strip()}, auth=False), lambda r: app.toast(r["message"]))
    code = ui.input("code", "Code", (x, 336, w, 40), limit=20)
    password = ui.input("password", "New password, at least 10 characters", (x, 406, w, 40), secret=True)
    if ui.button("Change password", (x, 462, w, 42), "main", "reset" not in app.busy) or ui.enter:
        long = len(code.replace("-", "").strip()) > 8
        app.do("reset", lambda: app.core.http.call("POST", "/auth/recover" if long else "/auth/reset", {"email": email.strip(), "code": code.strip(), "password": password},
                                                   auth=False), app.after_reset)
    error_line(app, "reset", x, 512, w)
    if ui.button("Back", (x, 544, 80, 28), "quiet", size=14) or ui.escape:
        app.state["signin"] = "in"


def verify(app: App) -> None:
    ui, t = app.ui, app.ui.t
    backdrop(app)
    title(app)
    x = 90
    ui.panel((60, 150, 480, 330), t.panel, t.line)
    ui.text(x, 174, "Confirm your address", 24, t.text, True)
    ui.wrap(x, 210, f"We sent a code to {app.core.account['email'] if app.core.account else ''}. Until it is confirmed you can look around, but not play online.", 420, 15, t.dim)
    code = ui.input("code", "Code", (x, 300, 220, 42), limit=12)
    if ui.button("Confirm", (x + 236, 300, 184, 42), "main", "verify" not in app.busy) or ui.enter:
        app.do("verify", lambda: app.core.verify(code.strip()), lambda _: app.go("pilots"))
    error_line(app, "verify", x, 354, 420)
    if ui.button("Send another", (x, 420, 150, 34), "plain", size=14):
        app.do("resend", lambda: app.core.http.post("/auth/verify/resend"), lambda r: app.toast(r["message"]))
    if ui.button("Later", (x + 164, 420, 100, 34), "quiet", size=14):
        app.go("pilots")


def pilots(app: App) -> None:
    ui, t = app.ui, app.ui.t
    backdrop(app)
    title(app)
    ui.text(60, 134, "Who is flying?", 26, t.text, True)
    y = 180.0
    for p in app.core.pilots:
        if ui.row(f"pilot:{p['callsign']}", (60, y, 460, 66), p["id"] == app.store.settings.get("pilot"), "pilot" not in app.busy):
            app.choose_pilot(p["id"])
        hull = next((s["hull"] for s in p["ships"] if s["id"] == p["active_ship"]), "kestrel")
        art.ship(ui.surface, hull, 100 * ui.s, (y + 33) * ui.s, 15 * ui.s, -0.4, art.PAINT[p["paint"]], t.text)
        ui.text(146, y + 10, p["callsign"], 20, t.text, True)
        ui.text(146, y + 37, f"Level {p['level']}, {HULLS[hull].name}", 14, t.dim)
        y += 74
    if not app.core.pilots:
        ui.wrap(60, y, "No pilots yet. A pilot has a level, ships and a career of their own; you can have several.", 460, 16, t.dim)
        y += 60
    if len(app.core.pilots) < 6:
        ui.panel((60, y, 460, 124), t.panel, t.line)
        name = ui.input("callsign", "New pilot's callsign, 3 to 16 letters or digits", (80, y + 32, 280, 40), limit=16)
        if ui.button("Create", (374, y + 32, 126, 40), "main" if not app.core.pilots else "plain", "pilot" not in app.busy) or ui.enter:
            app.do("pilot", lambda: app.core.create_pilot(name.strip()), lambda p: (ui.set_field("callsign"), app.choose_pilot(p["id"])))
        error_line(app, "pilot", 80, y + 82, 420)
    if ui.button("Sign out", (60, ui.h - 80, 120, 34), "quiet", size=14):
        app.do("signout", app.core.logout, lambda _: app.go("signin"))


# --- the frame round the station's screens ---
def frame(app: App, screen: str) -> None:
    ui, t, p = app.ui, app.ui.t, app.core.pilot
    now = time.monotonic()
    app.sky.draw(ui.surface, now * 6, now * 2, ui.s)
    ui.panel((0, 0, ui.w, 62), t.panel, None, 0)
    x = 20.0
    for key, label in TABS:
        w = ui.measure(label, 16) + 26
        _, focused, pressed = ui.hot(f"tab:{key}", (x, 12, w, 40))
        on = key == screen
        if on or focused:
            pygame.draw.rect(ui.surface, t.signal if on else t.text, ui.px((x + 13, 48, w - 26, 3)))
        ui.text(x + 13, 20, label, 16, t.text if on else t.dim)
        if pressed:
            app.go(key)
        x += w
    if p is None:
        return
    # who, how far to the next level, what is in the hold
    right = ui.w - 20
    online = app.core.online
    words, color = ("Online", t.good) if online else ("Reconnecting…", t.foe)
    pygame.draw.circle(ui.surface, color, ((right - 6) * ui.s, 21 * ui.s), 5 * ui.s, 0 if online else 2)
    ui.text(right - 18, 12, words, 13, color, align="right")
    sync = {"saved": "", "pending": "Syncing…", "failed": "Not synced"}[app.core.sync]
    if sync:
        ui.text(right, 34, sync, 13, t.signal if app.core.sync == "pending" else t.foe, align="right")
        if app.core.sync == "failed" and ui.hot("retry-sync", (right - 90, 32, 90, 20))[2]:
            app.do("sync", lambda: app.core.push_save(app.core.save["data"]))
    name_x = right - 330
    ui.text(name_x, 10, p["callsign"], 17, t.text, True, width=200)
    ui.text(name_x, 33, f"Level {p['level']}", 13, t.dim)
    ui.bar((name_x + 62, 39, 128, 6), (p["xp"] - p["level_at"]) / max(1, p["next_at"] - p["level_at"]), t.signal)


def notices(app: App) -> None:
    ui, t = app.ui, app.ui.t
    y = 76.0
    now = time.monotonic()
    app.toasts = [n for n in app.toasts if now < n[0]]
    for _, words, kind in app.toasts[-3:]:
        w = min(560, ui.measure(words, 15) + 48)
        color = t.foe if kind == "error" else t.friend
        ui.panel((ui.w / 2 - w / 2, y, w, 36), t.panel, color, 9)
        art.symbol(ui.surface, "down" if kind == "error" else "mate", (ui.w / 2 - w / 2 + 18) * ui.s, (y + 18) * ui.s, 6 * ui.s, color)
        ui.text(ui.w / 2 - w / 2 + 34, y + 8, words, 15, t.text, width=w - 44)
        y += 42


def stock(app: App, x: float, y: float) -> None:
    ui, t, p = app.ui, app.ui.t, app.core.pilot
    assert p is not None
    for amount, label in ((p["credits"], "credits"), *((p["materials"].get(k, 0), name.lower()) for k, name in MATERIALS.items())):
        x = ui.text(x, y, str(amount), 17, t.text, True) + 6
        x = ui.text(x, y + 2, label, 14, t.dim) + 22


# --- the station ---
def station(app: App) -> None:
    ui, t, core, p = app.ui, app.ui.t, app.core, app.core.pilot
    assert p is not None
    frame(app, "station")
    now = time.monotonic()
    left = ui.w - 600
    art.station(ui.surface, left * 0.5 * ui.s, (ui.h * 0.47) * ui.s, min(left * 0.42, ui.h * 0.33) * ui.s, now, t)
    ship = next((s for s in p["ships"] if s["id"] == p["active_ship"]), p["ships"][0])
    art.ship(ui.surface, ship["hull"], left * 0.5 * ui.s, (ui.h * 0.47 + math.sin(now) * 4) * ui.s, 34 * ui.s, -math.pi / 2, art.PAINT[p["paint"]], t.text)
    ui.text(left * 0.5, ui.h - 134, f"{p['callsign']}'s {HULLS[ship['hull']].name}", 18, t.text, True, "center")
    stock(app, 40, ui.h - 96)
    if p["next_unlock"]:
        key = p["next_unlock"]["key"]
        what = PAINTS[key[6:]] + " paint" if key.startswith("paint:") else MODULES[key].name
        ui.text(40, ui.h - 66, f"Next unlock: {what} at level {p['next_unlock']['level']}, {p['next_unlock']['xp'] - p['xp']} XP away", 14, t.dim)
    if p["skill_choices"] > 0:
        ui.text(40, ui.h - 44, "You have a skill to choose in the hangar.", 14, t.signal)

    x, w, y = ui.w - 580, 560, 84.0
    ui.text(x, y, "Contracts", 24, t.text, True)
    ui.text(x + w, y + 8, country_line(app), 14, t.dim, align="right")
    y += 40
    party = core.party
    size = len(party["members"]) if party else 1
    done = core.save["data"].get("tutorials", {})
    ok = core.online and core.account is not None and core.account["verified"]
    for key, mark, name, words, kind in MODE_CARDS:
        ui.panel((x, y, w, 168), t.panel, t.line)
        art.symbol(ui.surface, mark, (x + 36) * ui.s, (y + 38) * ui.s, 17 * ui.s, t.storm if mark == "storm" else t.signal, max(2, int(2.5 * ui.s)))
        ui.text(x + 70, y + 14, name, 21, t.text, True)
        ui.text(x + w - 18, y + 18, kind, 14, t.dim, align="right")
        ui.wrap(x + 70, y + 46, words, w - 96, 15, t.dim)
        by, bx = y + 116, x + 70
        if not done.get(key):
            if ui.button("Take the tutorial first", (bx, by, 210, 38), "main", name=f"tutorial:{key}"):
                app.start_tutorial(key)
            bx += 220
        elif ui.button("Tutorial", (x + w - 98, by + 4, 80, 30), "quiet", name=f"tutorial:{key}", size=14):
            app.start_tutorial(key)
        main = "main" if done.get(key) else "plain"
        if key == "blackout":
            if size == 1:
                if ui.button("Fly solo", (bx, by, 110, 38), "plain", ok):
                    app.join_queue("blackout_solo")
                if ui.button("Find a crew", (bx + 120, by, 130, 38), main, ok):
                    app.join_queue("blackout")
            else:
                if ui.button(f"Launch crew of {size}", (bx, by, 180, 38), main, ok):
                    app.join_queue("blackout", fill=False)
                if size < 4 and done.get("blackout") and ui.button("Fill the crew", (bx + 190, by, 130, 38), "plain", ok):
                    app.join_queue("blackout")
        elif key == "heist":
            if ui.button("Find a match", (bx, by, 140, 38), main, ok, name="queue:heist"):
                app.join_queue("heist")
            if ui.button("1 v 1 practice", (bx + 150, by, 140, 38), "plain", ok and size == 1):
                app.join_queue("heist_1v1")
        elif ui.button("Find a ranked match", (bx, by, 190, 38), main, ok, name="queue:ranked"):
            app.join_queue("ranked")
        y += 178
    if not ok:
        words = "Confirm your email address to play online." if core.account and not core.account["verified"] else "Reconnecting: contracts open again when you are back online."
        ui.text(x, y + 2, words, 14, t.signal)
        if core.account and not core.account["verified"] and ui.button("Enter code", (x + w - 110, y - 4, 110, 30), size=14):
            app.go("verify")
    error_line(app, "queue", x, y + 2, w)
    queue_strip(app)


def country_line(app: App) -> str:
    a, geo = app.core.account, app.core.geo
    country = next((c for c in geo["countries"] if a and c["code"] == a["country"]), None)
    return f"{country['name']}{', only' if a['strict'] else ''}: {ping_words(app, country['region'])}" if country and a else ""


# --- waiting for a match ---
def queue_strip(app: App) -> None:
    """Along the bottom of every station screen while there is a ticket."""
    ui, t, q = app.ui, app.ui.t, app.core.queue
    if q is None or app.screen == "queue":
        return
    ui.panel((20, ui.h - 62, ui.w - 40, 50), t.panel, t.signal, 10)
    ui.spinner(48, ui.h - 37, 9)
    ui.text(70, ui.h - 48, f"Looking for a match: {PRESETS[q['preset']].name}", 16, t.text, True)
    ui.text(ui.w / 2 + 40, ui.h - 48, clock(app.queued_for()), 18, t.signal, True)
    if ui.button("Open", (ui.w - 260, ui.h - 54, 100, 34), name="open-queue"):
        app.go("queue")
    if ui.button("Cancel search", (ui.w - 152, ui.h - 54, 120, 34), "danger", size=14):
        app.do("queue", app.core.leave_queue)


def queue(app: App) -> None:
    ui, t, core = app.ui, app.ui.t, app.core
    frame(app, "station")
    q = core.queue
    if q is None:
        app.go("station")
        return
    x, y, w = ui.w / 2 - 330, 110, 660
    ui.panel((x, y, w, 400), t.panel, t.line)
    ui.spinner(x + 54, y + 62, 18)
    ui.text(x + 96, y + 30, PRESETS[q["preset"]].name, 27, t.text, True)
    ui.text(x + 96, y + 66, "Looking for a match" + (f" for your crew of {q['size']}" if q["size"] > 1 else ""), 16, t.dim)
    ui.text(x + w - 30, y + 34, clock(app.queued_for()), 38, t.signal, True, "right")
    ui.rule(x + 30, y + 108, w - 60)
    country = next((c for c in core.geo["countries"] if c["code"] == q["country"]), {"name": q["country"], "region": ""})
    region = next((r for r in core.geo["regions"] if r["id"] == country["region"]), None)
    rows = [("Pool", country["name"] + (", and nowhere else" if q["strict"] else ", your own first"))]
    if region:
        rows.append(("Played on", f"{region['name']} ({where(region)}), {ping_words(app, region['id'])} from you"))
    rows.append(("Wider search", {"no": "never: you asked for your own country only" if q["strict"] else "not yet", "asked": "waiting for everyone's answer", "yes": "on: everyone agreed",
                                  "refused": "off: someone preferred not to"}.get(q["wide"], q["wide"])))
    rows.append(("Place", "kept if you lose your connection for a short while"))
    for i, (label, words) in enumerate(rows):
        ui.text(x + 30, y + 128 + i * 32, label, 15, t.dim)
        ui.text(x + 170, y + 128 + i * 32, words, 15, t.text, width=w - 200)
    if core.capacity_note:
        art.symbol(ui.surface, "down", (x + 40) * ui.s, (y + 274) * ui.s, 7 * ui.s, t.signal)
        ui.wrap(x + 58, y + 264, core.capacity_note, w - 90, 15, t.signal)
    if ui.button("Cancel search", (x + 30, y + 336, 180, 42), "danger") or ui.escape:
        app.do("queue", core.leave_queue, lambda _: app.go("station"))
    if ui.button("Look around the station", (x + 224, y + 336, 230, 42)):
        app.go("station")


def dialogs(app: App) -> None:
    """What needs an answer now, on top of any station screen."""
    ui, t, core = app.ui, app.ui.t, app.core
    r = core.ready
    if r is not None:
        x, y = ui.dialog(560, 330)
        left = max(0.0, r["until"] - time.monotonic())
        ui.text(x + 30, y + 22, "Match found", 28, t.signal, True)
        ui.text(x + 530, y + 26, f"{math.ceil(left)} s", 24, t.text, True, "right")
        ui.text(x + 30, y + 62, f"{PRESETS[r['preset']].name}, on {r['region']}", 16, t.dim)
        ui.bar((x + 30, y + 92, 500, 5), left / r["seconds"], t.signal)
        for i, (name, yes) in enumerate(zip(r["names"], r["ready"], strict=True)):
            cx, cy = x + 30 + (i % 2) * 250, y + 112 + (i // 2) * 30
            ui.text(cx, cy, "ready" if yes else "waiting", 13, t.good if yes else t.dim)
            ui.text(cx + 62, cy - 3, name, 17, t.text, width=180)
        relay = "Everyone connects through a relay, so no one sees anyone's network address." if r["relay_only"] else \
            "You chose each other, so your machines may connect directly: the others could learn your network address. Relay-only is under Network."
        if PRESETS[r["preset"]].authority == "worker":
            relay = "Played on a dedicated match server."
        words = "Rewards count: a match server checks the result." if r["verified"] else "Practice: no rewards and no record."
        ui.wrap(x + 30, y + 182, f"{words} {relay}", 500, 14, t.dim)
        if r["answered"]:
            ui.spinner(x + 48, y + 288, 10)
            ui.text(x + 70, y + 276, "Waiting for the others…", 17, t.text)
        else:
            if ui.button("Ready", (x + 30, y + 264, 300, 46), "main") or ui.enter:
                app.do("ready", lambda: core.answer_ready(True))
            if ui.button("Decline", (x + 344, y + 264, 186, 46), "danger"):
                app.do("ready", lambda: core.answer_ready(False))
        return
    if core.widen is not None:
        x, y = ui.dialog(560, 270 + 30 * len(core.widen["regions"]))
        ui.text(x + 30, y + 22, "Look further away?", 26, t.text, True)
        ui.wrap(x + 30, y + 60, "Nobody suitable is waiting in your own country yet. You could also be matched here, if everyone in your crew agrees:", 500, 15, t.dim)
        at = y + 118
        for region in core.widen["regions"]:
            ui.text(x + 30, at, region["name"], 17, t.text, True)
            ui.text(x + 530, at, f"about {region['ping']:.0f} ms" if region["ping"] is not None else "not measured", 17, t.signal, align="right")
            at += 30
        ui.text(x + 30, at + 4, "Say no, and the search goes on as it is.", 14, t.dim)
        if ui.button("Look further", (x + 30, at + 44, 240, 44), "main") or ui.enter:
            app.do("widen", lambda: core.answer_widen(True))
        if ui.button("Stay in my country", (x + 290, at + 44, 240, 44)):
            app.do("widen", lambda: core.answer_widen(False))
        return
    if core.invites and core.match is None:
        invite = core.invites[-1]
        x, y = ui.dialog(460, 180)
        ui.text(x + 30, y + 24, f"{invite['from']} invites you", 23, t.text, True)
        ui.text(x + 30, y + 60, "Join their crew? You would leave the one you are in.", 15, t.dim)
        if ui.button("Join", (x + 30, y + 112, 190, 42), "main"):
            core.invites = []
            app.do("party", lambda: core.http.post("/party/join", {"character_id": core.pilot_id, "code": invite["code"]}), app.on_party)
        if ui.button("No thanks", (x + 236, y + 112, 190, 42)):
            core.invites = core.invites[:-1]


# --- the hangar ---
def effect_words(key: str) -> str:
    v = MODULES[key].values
    slot = MODULES[key].slot
    if slot == "weapon":
        return f"{v['damage'] * v['pellets']:.0f} a shot, {30 / v['cooldown']:.1f} shots a second, {v['heat']:.0f} heat"
    if slot == "shield":
        return f"{v['shield']:.0f} shield, {v['regen']:.0f} a second back after {v['delay'] / 30:.1f} s"
    if slot == "engine":
        return f"thrust {v['accel']:.0%}, top speed {v['top']:.0%}, {v['tow']:.0%} while towing"
    return MODULES[key].blurb


def hangar(app: App) -> None:
    ui, t, core, p = app.ui, app.ui.t, app.core, app.core.pilot
    assert p is not None
    frame(app, "hangar")
    view = ui.choice("hangar", [("ship", "Ship"), ("craft", "Workshop"), ("skills", "Skills and paint"), ("ranked", "Ranked ship")], app.state.get("hangar", "ship"), 40, 80, 620)
    app.state["hangar"] = view
    stock(app, 700, 86)
    error_line(app, "act", 40, ui.h - 96, ui.w - 80)
    busy = "act" in app.busy
    if view == "ship":
        hangar_ship(app, p, busy)
    elif view == "craft":
        hangar_craft(app, p, busy)
    elif view == "skills":
        hangar_skills(app, p, busy)
    else:
        hangar_ranked(app, p, busy)
    queue_strip(app)
    _ = (t, core)


def hangar_ship(app: App, p: dict, busy: bool) -> None:
    ui, t = app.ui, app.ui.t
    chosen = app.state.get("ship") or p["active_ship"]
    ship = next((s for s in p["ships"] if s["id"] == chosen), p["ships"][0])
    y = 132.0
    for s in p["ships"]:
        hull = HULLS[s["hull"]]
        if ui.row(f"ship:{s['hull']}", (40, y, 270, 62), s["id"] == ship["id"]):
            app.state["ship"] = s["id"]
        art.ship(ui.surface, s["hull"], 78 * ui.s, (y + 31) * ui.s, 14 * ui.s, -0.5, art.PAINT[p["paint"]], t.text)
        ui.text(118, y + 9, hull.name, 18, t.text, True)
        ui.text(118, y + 34, "flying this one" if s["id"] == p["active_ship"] else "in the hangar", 13, t.good if s["id"] == p["active_ship"] else t.dim)
        y += 70
    ui.wrap(40, y + 4, "More hulls can be built in the workshop.", 270, 13, t.dim)
    if ship["id"] != p["active_ship"] and ui.button("Fly this ship", (40, y + 36, 270, 40), "main", not busy):
        app.act("ship", ship_id=ship["id"])

    x, hull = 340, HULLS[ship["hull"]]
    ui.panel((x, 132, 420, 470), t.panel, t.line)
    ui.text(x + 24, 146, hull.name, 24, t.text, True)
    ui.wrap(x + 24, 178, hull.blurb, 370, 14, t.dim)
    for i, (label, value, top) in enumerate((("Hull", hull.hull, 130), ("Thrust", hull.accel, 640), ("Top speed", hull.top, 470), ("Turning", hull.turn, 7.5))):
        ui.text(x + 24, 220 + i * 21, label, 13, t.dim)
        ui.bar((x + 110, 226 + i * 21, 280, 6), value / top, t.friend)
    slots = {slot: ship["slots"].get(slot) for slot in SLOTS}
    power = sum(MODULES[s["module"]].power for s in slots.values() if s)
    slot = app.state.setdefault("slot", "weapon")
    for i, name in enumerate(SLOTS):
        at = 316 + i * 58
        if ui.row(f"slot:{name}", (x + 20, at, 380, 52), name == slot):
            app.state["slot"] = slot = name
        fitted = slots[name]
        ui.text(x + 34, at + 6, SLOT_NAMES[name], 13, t.dim)
        ui.text(x + 34, at + 23, MODULES[fitted["module"]].name if fitted else "Empty: this ship can't fly", 17, t.text if fitted else t.foe, True)
        if fitted:
            ui.text(x + 386, at + 16, f"{MODULES[fitted['module']].power} power", 14, t.dim, align="right")
    over = power > POWER_BUDGET
    ui.text(x + 24, 556, f"Power {power} of {POWER_BUDGET}", 15, t.foe if over else t.text, True)
    ui.bar((x + 160, 563, 230, 7), power / POWER_BUDGET, t.foe if over else t.signal)

    x = 790
    ui.text(x, 132, f"{SLOT_NAMES[slot]} modules you own", 18, t.text, True)
    y = 164.0
    mine = [i for i in p["items"] if MODULES[i["module"]].slot == slot]
    kinds: dict[str, list[dict]] = {}
    for i in mine:
        kinds.setdefault(i["module"], []).append(i)
    names = {s["id"]: HULLS[s["hull"]].name for s in p["ships"]}
    for key, items in kinds.items():
        here = next((i for i in items if i["ship"] == ship["id"]), None)
        free = next((i for i in items if i["ship"] is None), None)
        ui.panel((x, y, ui.w - x - 40, 92), t.panel, t.good if here else t.line, 10)
        ui.text(x + 16, y + 9, MODULES[key].name, 17, t.text, True)
        ui.text(ui.w - 56, y + 11, f"{MODULES[key].power} power" + (f", {len(items)} owned" if len(items) > 1 else ""), 13, t.dim, align="right")
        ui.text(x + 16, y + 33, effect_words(key), 13, t.dim, width=ui.w - x - 76)
        if here:
            ui.text(x + 16, y + 60, "fitted", 14, t.good)
        elif free:
            if ui.button("Fit", (x + 16, y + 54, 90, 30), "main", not busy, name=f"fit:{key}", size=14):
                app.act("equip", ship_id=ship["id"], slot=slot, item_id=free["id"])
            if ui.button("Break down", (ui.w - 166, y + 54, 110, 30), "quiet", not busy, name=f"salvage:{key}", size=13):
                app.state["salvage"] = free
        else:
            ui.text(x + 16, y + 60, f"in your {names.get(items[0]['ship'], 'other ship')}", 14, t.dim)
        y += 100
    ui.text(x, y + 4, f"{len(p['items'])} of {p['capacity']} modules held", 13, t.dim)
    loadouts(app, p, ship, x, y + 34, busy)
    doomed = app.state.get("salvage")
    if doomed:
        dx, dy = ui.dialog(460, 180)
        ui.text(dx + 30, dy + 24, f"Break down this {MODULES[doomed['module']].name}?", 21, t.text, True)
        ui.text(dx + 30, dy + 58, "You get 6 hull alloy and 1 circuit. It can't be undone.", 15, t.dim)
        if ui.button("Break it down", (dx + 30, dy + 112, 190, 42), "danger"):
            app.act("salvage", item_id=doomed["id"])
            app.state["salvage"] = None
        if ui.button("Keep it", (dx + 236, dy + 112, 190, 42)) or ui.escape:
            app.state["salvage"] = None


def loadouts(app: App, p: dict, ship: dict, x: float, y: float, busy: bool) -> None:
    """Named fittings for this ship, kept in the cloud save and so on every device."""
    ui, t = app.ui, app.ui.t
    kept = [x for x in app.core.save["data"].get("loadouts", []) if x["ship_id"] == ship["id"]]
    ui.text(x, y, "Saved fittings for this ship", 16, t.text, True)
    y += 28
    for entry in kept[:3]:
        ui.text(x, y + 4, entry["name"], 15, t.text)
        if ui.button("Use", (x + 200, y, 70, 28), "plain", not busy, name=f"use:{entry['name']}", size=13):
            app.use_loadout(ship, entry)
        if ui.button("Forget", (x + 278, y, 80, 28), "quiet", name=f"forget:{entry['name']}", size=13):
            app.core_edit(lambda d, n=entry["name"]: d.update(loadouts=[x for x in d["loadouts"] if x["name"] != n]))
        y += 33
    if len(kept) < 3 and len(app.core.save["data"].get("loadouts", [])) < 6 and len(ship["slots"]) == 4:
        if ui.button("Save this fitting", (x, y, 170, 30), size=14):
            taken = {x["name"] for x in app.core.save["data"].get("loadouts", [])}
            name = next(f"{HULLS[ship['hull']].name} {i}" for i in range(1, 9) if f"{HULLS[ship['hull']].name} {i}" not in taken)
            entry = {"name": name, "ship_id": ship["id"], "modules": {slot: v["item"] for slot, v in ship["slots"].items()}}
            app.core_edit(lambda d: d["loadouts"].append(entry))


def hangar_craft(app: App, p: dict, busy: bool) -> None:
    ui, t = app.ui, app.ui.t
    have = {"credits": p["credits"], **p["materials"]}
    owned = {s["hull"] for s in p["ships"]}
    w = (ui.w - 100) / 2
    for i, (key, r) in enumerate(RECIPES.items()):
        x, y = 40 + (i % 2) * (w + 20), 134 + (i // 2) * 116
        thing = MODULES.get(key) or HULLS[key]
        locked, got = p["level"] < r.level, key in owned
        ui.panel((x, y, w, 106), t.panel, t.line, 10)
        if key in HULLS:
            art.ship(ui.surface, key, (x + 36) * ui.s, (y + 34) * ui.s, 13 * ui.s, -0.5, art.PAINT[p["paint"]], t.text)
        else:
            ui.text(x + 16, y + 14, SLOT_NAMES[MODULES[key].slot], 12, t.dim)
        ui.text(x + 78, y + 10, thing.name, 18, t.text, True)
        ui.text(x + 78, y + 34, thing.blurb, 13, t.dim, width=w - 100)
        at = x + 78
        for name, need in (("credits", r.credits), *r.materials.items()):
            enough = have.get(name, 0) >= need
            at = ui.text(at, y + 66, f"{need} {MATERIALS.get(name, name).lower()}", 14, t.text if enough else t.foe) + 16
        label = "Owned" if got else f"Level {r.level}" if locked else "Build"
        can = not (busy or got or locked) and all(have.get(k, 0) >= v for k, v in {"credits": r.credits, **r.materials}.items())
        if ui.button(label, (x + w - 106, y + 62, 90, 32), "main" if can else "plain", can, name=f"craft:{key}", size=14):
            app.act("craft", recipe=key)


def hangar_skills(app: App, p: dict, busy: bool) -> None:
    ui, t = app.ui, app.ui.t
    ui.text(40, 132, "Skills", 20, t.text, True)
    ui.text(40, 160, "Choose one at each of three levels. They work in Blackout Run and casual heists, and are off in ranked.", 14, t.dim)
    y = 190.0
    for level in SKILL_LEVELS:
        pair = [(k, s) for k, s in SKILLS.items() if s.level == level]
        taken = next((k for k, _ in pair if k in p["skills"]), None)
        ui.text(40, y + 24, f"Level {level}", 16, t.text if p["level"] >= level else t.dim, True)
        for i, (key, skill) in enumerate(pair):
            x = 130 + i * 330
            ui.panel((x, y, 316, 76), t.panel, t.good if key in p["skills"] else t.line, 10)
            ui.text(x + 14, y + 8, skill.name, 16, t.text, True)
            ui.text(x + 14, y + 30, skill.blurb, 13, t.dim)
            if key in p["skills"]:
                ui.text(x + 14, y + 50, "chosen", 13, t.good)
            elif taken is None and p["level"] >= level and ui.button("Choose", (x + 218, y + 42, 86, 28), "main", not busy, name=f"skill:{key}", size=13):
                app.act("skill", key=key)
        y += 86
    ui.text(40, y + 14, "Paint", 20, t.text, True)
    for i, (key, name) in enumerate(PAINTS.items()):
        x, own = 40 + i * 232, key in p["paints"]
        if ui.row(f"paint:{key}", (x, y + 48, 220, 84), p["paint"] == key, own and not busy):
            app.act("paint", key=key)
        ship = next((s["hull"] for s in p["ships"] if s["id"] == p["active_ship"]), "kestrel")
        art.ship(ui.surface, ship, (x + 44) * ui.s, (y + 90) * ui.s, 18 * ui.s, -0.5, art.PAINT[key] if own else t.raised, t.text if own else t.line)
        ui.text(x + 90, y + 66, name, 15, t.text if own else t.dim, True)
        ui.text(x + 90, y + 90, "in use" if p["paint"] == key else "yours" if own else {"aurora": "level 4", "ember": "level 6", "ivory": "level 8"}.get(key, "locked"), 13, t.dim)


def hangar_ranked(app: App, p: dict, busy: bool) -> None:
    ui, t = app.ui, app.ui.t
    draft = app.state.setdefault("ranked", {"hull": p["ranked_loadout"]["hull"], "modules": dict(p["ranked_loadout"]["modules"])})
    ui.wrap(40, 130, "In ranked matches everyone chooses from the same shared armoury within the same power budget. Nothing you own or have unlocked matters here, and skills are off.",
            ui.w - 80, 15, t.dim)
    ui.text(40, 176, "Hull", 16, t.text, True)
    draft["hull"] = ui.choice("rhull", [(k, h.name) for k, h in HULLS.items()], draft["hull"], 40, 202, 460, 38)
    ui.text(520, 210, HULLS[draft["hull"]].blurb, 14, t.dim)
    y = 258.0
    for slot in SLOTS:
        keys = [k for k, m in MODULES.items() if m.slot == slot]
        ui.text(40, y, SLOT_NAMES[slot], 16, t.text, True)
        draft["modules"][slot] = ui.choice(f"r{slot}", [(k, f"{MODULES[k].name} ({MODULES[k].power})") for k in keys], draft["modules"][slot], 40, y + 26, 200 * len(keys), 38, 14)
        ui.text(56 + 200 * len(keys), y + 36, effect_words(draft["modules"][slot]), 13, t.dim, width=ui.w - 100 - 200 * len(keys))
        y += 78
    problem = loadout_problem(draft["hull"], draft["modules"])
    power = sum(MODULES[k].power for k in draft["modules"].values())
    ui.text(40, y + 8, f"Power {power} of {POWER_BUDGET}", 17, t.foe if problem else t.text, True)
    same = draft == {"hull": p["ranked_loadout"]["hull"], "modules": p["ranked_loadout"]["modules"]}
    if ui.button("Saved" if same else "Save ranked ship", (220, y, 200, 40), "main", not (busy or problem or same), name="save-ranked"):
        app.act("ranked-loadout", **draft)


# --- the crew ---
def crew(app: App) -> None:
    ui, t, core = app.ui, app.ui.t, app.core
    frame(app, "crew")
    party, me = core.party, core.account["id"] if core.account else ""
    x, w = 40, 580
    ui.text(x, 84, "Your crew", 24, t.text, True)
    ok = "party" not in app.busy and core.online
    if party is None:
        ui.panel((x, 126, w, 220), t.panel, t.line)
        ui.wrap(x + 24, 142, "Make a crew and give friends its code, or join with theirs. A crew stays together through queues and matches.", w - 48, 15, t.dim)
        if ui.button("Make a crew", (x + 24, 196, 200, 42), "main", ok):
            app.do("party", lambda: core.http.post("/party", {"character_id": core.pilot_id}), app.on_party)
        code = ui.input("join", "Crew or lobby code", (x + 24, 280, 200, 42), limit=8)
        if ui.button("Join", (x + 236, 280, 110, 42), "plain", ok) or (ui.enter and code):
            app.do("party", lambda: core.http.post("/party/join", {"character_id": core.pilot_id, "code": code.strip().upper()}), app.on_party)
        ui.text(x + w - 24, 176, "", 14)
        ui.text(x, 366, "Private lobby", 18, t.text, True)
        ui.wrap(x, 392, "Choose who plays, with a code. Private heists are practice: no rewards, no record.", w, 14, t.dim)
        for i, (key, label) in enumerate((("blackout", "Blackout Run"), ("heist", "Heist 2 v 2"), ("heist_1v1", "Heist 1 v 1"))):
            if ui.button(label, (x + i * 190, 424, 180, 40), "plain", ok, name=f"lobby:{key}"):
                app.do("party", lambda k=key: core.http.post("/party", {"character_id": core.pilot_id, "preset": k}), app.on_party)
    else:
        lead = party["leader"] == me
        ui.panel((x, 126, w, 420), t.panel, t.line)
        ui.text(x + 24, 140, PRESETS[party["preset"]].name + ", private lobby" if party["preset"] else "Crew", 18, t.text, True)
        ui.text(x + 24, 168, "Code", 14, t.dim)
        ui.text(x + 66, 160, party["code"], 26, t.signal, True)
        if ui.button("Copy", (x + 200, 162, 76, 30), size=14):
            app.copy(party["code"])
        two = party["preset"] and PRESETS[party["preset"]].teams == 2
        for i, m in enumerate(party["members"]):
            y = 208 + i * 54
            ui.panel((x + 24, y, w - 48, 48), mix(t.panel, t.raised, 0.4), None, 9)
            art.symbol(ui.surface, "mate" if not m["team"] else "foe", (x + 44) * ui.s, (y + 24) * ui.s, 7 * ui.s, t.friend if not m["team"] else t.foe)
            ui.text(x + 62, y + 5, m["callsign"] + (" (you)" if m["account"] == me else ""), 17, t.text, True)
            ui.text(x + 62, y + 27, ", ".join([f"Level {m['level']}", m["country"] + (" only" if m["strict"] else ""), *(["leads"] if m["account"] == party["leader"] else []),
                                               *([] if m["online"] else ["offline"])]), 13, t.dim if m["online"] else t.foe)
            if two and m["account"] == me and ui.button("Change sides", (x + w - 250, y + 8, 110, 32), "plain", ok, size=13):
                app.do("party", lambda m=m: core.http.post("/party/team", {"team": 1 - m["team"]}))
            if lead and m["account"] != me and ui.button("Remove", (x + w - 130, y + 8, 90, 32), "quiet", ok, name=f"kick:{m['callsign']}", size=13):
                app.do("party", lambda m=m: core.http.post("/party/kick", {"account": m["account"]}))
        y = 484
        if party["preset"] and lead and ui.button("Start", (x + 24, y, 180, 42), "main", ok, name="start-lobby"):
            app.do("party", lambda: core.http.post("/party/start", {"build": core.build}))
        elif party["preset"] and not lead:
            ui.text(x + 24, y + 12, "Whoever leads the lobby starts it.", 14, t.dim)
        elif not party["preset"]:
            ui.text(x + 24, y + 12, "The leader picks a contract at the station." if not lead else "Pick a contract at the station when everyone is here.", 14, t.dim)
        if ui.button("Leave crew", (x + w - 164, y, 140, 42), "danger", ok):
            app.do("party", lambda: core.http.post("/party/leave"), lambda _: setattr(core, "party", None))
    error_line(app, "party", x, 558, w)

    x, w = 660, ui.w - 700
    ui.text(x, 84, "Friends", 24, t.text, True)
    name = ui.input("friend", "Add by callsign", (x, 144, w - 130, 38), limit=16)
    if ui.button("Send request", (x + w - 122, 144, 122, 38), size=14) or (ui.enter and name and party is not None):
        app.do("friends", lambda: core.http.post("/friends/request", {"callsign": name.strip()}), lambda r: (app.toast(r["message"]), ui.set_field("friend")))
    error_line(app, "friends", x, 188, w)
    y, f = 216.0, core.friends

    def send(path: str, account: str) -> None:
        app.do("friends", lambda: core.http.post(path, {"account": account}), lambda r: (app.toast(r["message"]), app.do("friends", core.load_friends)))

    for e in f["incoming"]:
        ui.text(x, y + 6, f"{e['callsign']} wants to be friends", 16, t.signal)
        if ui.button("Accept", (x + w - 170, y, 80, 30), "main", name=f"accept:{e['callsign']}", size=13):
            send("/friends/accept", e["account"])
        if ui.button("Decline", (x + w - 84, y, 84, 30), "quiet", name=f"decline:{e['callsign']}", size=13):
            send("/friends/remove", e["account"])
        y += 38
    for e in f["friends"][:9]:
        pygame.draw.circle(ui.surface, t.good if e["online"] else t.dim, ((x + 7) * ui.s, (y + 16) * ui.s), 5 * ui.s, 0 if e["online"] else 2)
        ui.text(x + 22, y + 5, e["callsign"], 16, t.text, width=w - 290)
        if party is not None and e["online"] and ui.button("Invite", (x + w - 254, y, 74, 30), "plain", name=f"invite:{e['callsign']}", size=13):
            send("/party/invite", e["account"])
        if ui.button("Remove", (x + w - 172, y, 84, 30), "quiet", name=f"unfriend:{e['callsign']}", size=13):
            send("/friends/remove", e["account"])
        if ui.button("Block", (x + w - 84, y, 84, 30), "quiet", name=f"block:{e['callsign']}", size=13):
            send("/blocks", e["account"])
        y += 36
    for e in f["outgoing"][:3]:
        ui.text(x + 22, y + 5, f"{e['callsign']}: request sent", 14, t.dim)
        y += 28
    for e in f["blocked"][:4]:
        ui.text(x + 22, y + 5, f"{e['callsign']}: blocked", 14, t.dim)
        if ui.button("Unblock", (x + w - 84, y, 84, 28), "quiet", name=f"unblock:{e['callsign']}", size=13):
            send("/blocks/remove", e["account"])
        y += 32
    if not any(f.values()):
        ui.wrap(x, y, "Nobody yet. Friends see when you are online, can be invited straight into your crew, and have a leaderboard of their own.", w, 15, t.dim)
    queue_strip(app)


# --- countries and connections ---
def network(app: App) -> None:
    ui, t, core = app.ui, app.ui.t, app.core
    frame(app, "network")
    a = core.account
    if a is None:
        return
    x, w = 40, 620
    ui.text(x, 84, "Country pool", 24, t.text, True)
    ui.wrap(x, 118, "Whom you are matched with first. It is only a preference, and other pilots aren't told where you are.", w, 14, t.dim)
    y = 166.0
    regions = {r["id"]: r for r in core.geo["regions"]}
    for c in core.geo["countries"]:
        r = regions[c["region"]]
        if ui.row(f"country:{c['code']}", (x, y, w, 78), c["code"] == a["country"], "account" not in app.busy):
            app.do("account", lambda c=c: core.set_account(country=c["code"]))
        ui.text(x + 20, y + 12, c["code"], 24, t.signal if c["code"] == a["country"] else t.dim, True)
        ui.text(x + 76, y + 10, c["name"], 19, t.text, True)
        ui.text(x + 76, y + 37, f"Played on: {r['name']}", 14, t.dim)
        ui.text(x + 76, y + 55, f"Hosted: {where(r)}", 13, t.dim)
        ms = core.pings.get(r["id"])
        ui.text(x + w - 20, y + 14, ping_words(app, r["id"]), 21, t.dim if ms is None else t.good if ms < 60 else t.signal if ms < 140 else t.foe, True, "right")
        ui.text(x + w - 20, y + 44, "measured just now" if ms is not None else "couldn't be measured", 12, t.dim, align="right")
        y += 86
    if ui.button("Measuring…" if "probe" in app.busy else "Measure again", (x, y + 4, 150, 34), "plain", "probe" not in app.busy, name="probe", size=14):
        app.do("probe", core.probe)
    strict = ui.toggle("Only my own country", x, y + 56, a["strict"], "You are never asked to look further, however long it takes.", w)
    if strict != a["strict"]:
        app.do("account", lambda: core.set_account(strict=strict))
    error_line(app, "account", x, y + 124, w)

    x, w = 700, ui.w - 740
    ui.text(x, 84, "How you connect to other pilots", 24, t.text, True)
    ui.panel((x, 126, w, 356), t.panel, t.line)
    ui.wrap(x + 22, 142, "In co-op and casual matches one pilot's machine hosts for the others.", w - 44, 15, t.text)
    way = ui.choice("connection", [("auto", "Direct with my crew"), ("relay", "Relay only")], a["connection"], x + 22, 196, w - 44, 40)
    if way != a["connection"]:
        app.do("account", lambda: core.set_account(connection=way))
    at = ui.wrap(x + 22, 252, "A direct connection is quicker, but it shows your network address to the pilots at the other end, and theirs to you. An address can give away roughly where you "
                              "are and who your internet provider is.", w - 44, 14, t.dim)
    at = ui.wrap(x + 22, at + 8, "With strangers the game always uses a relay, whatever you choose here. Direct connections are only used when everyone in a match came by the same crew or lobby code.",
                 w - 44, 14, t.dim)
    ui.wrap(x + 22, at + 8, "Relay only hides your address from your crew too, for some extra delay.", w - 44, 14, t.dim)
    ui.text(x, 500, "Connection details in flight: " + key_label(app.bindings["diagnostics"]), 14, t.dim)
    queue_strip(app)


# --- records ---
def fetched(app: App, key: str, load: Callable, x: float, y: float) -> dict | list | None:
    """Something to fetch for this screen: the data, or None while it loads or after it failed (and says so)."""
    ui, t = app.ui, app.ui.t
    state, data = app.fetch(key, load)
    if state == "loading" and data is None:
        ui.spinner(x + 12, y + 14)
        ui.text(x + 36, y + 3, "Loading…", 16, t.dim)
    elif state == "error" and data is None:
        ui.text(x, y, data if isinstance(data, str) else app.fetched[key][2], 16, t.foe)
        if ui.button("Try again", (x, y + 32, 120, 34), name=f"again:{key}"):
            app.fetched.pop(key)
        return None
    return data


def percent(value: float | None) -> str:
    return "–" if value is None else f"{value:.0%}"


def career(app: App) -> None:
    ui, t, core, p = app.ui, app.ui.t, app.core, app.core.pilot
    assert p is not None
    frame(app, "career")
    ui.text(40, 84, f"{p['callsign']}'s career", 24, t.text, True)
    c = fetched(app, f"career:{p['id']}", lambda: core.http.get(f"/pilots/{p['id']}/career"), 40, 130)
    queue_strip(app)
    if not isinstance(c, dict):
        return
    w = (ui.w - 120) / 3
    pve, pvp, season = c["pve"], c["pvp"], c["season"]

    def card(i: int, mark: str, head: str, big: str, under: str, rows: list[tuple[str, object]]) -> None:
        x = 40 + i * (w + 20)
        ui.panel((x, 126, w, 276), t.panel, t.line)
        art.symbol(ui.surface, mark, (x + 30) * ui.s, 156 * ui.s, 12 * ui.s, t.signal)
        ui.text(x + 54, 143, head, 18, t.text, True)
        ui.text(x + 22, 178, big, 36, t.signal, True)
        ui.text(x + 22, 222, under, 13, t.dim, width=w - 40)
        for j, (label, value) in enumerate(rows):
            ui.text(x + 22, 250 + j * 24, label, 14, t.dim)
            ui.text(x + w - 22, 249 + j * 24, str(value), 16, t.text, True, "right")

    card(0, "storm", "Blackout Run", percent(pve["completion_rate"]), "of runs begun, you came home from" if pve["runs"] else "no runs yet",
         [("Runs", pve["runs"]), ("Pods rescued", pve["rescues"]), ("Extractions", pve["extractions"]), ("Hull repaired for others", pve["repairs"]), ("Crewmates restarted", pve["restarts"])])
    card(1, "core", "Signal Heist", percent(pvp["win_rate"]), "of finished matches won, draws included" if pvp["games"] else "no matches yet",
         [("Won, lost, drawn", f"{pvp['wins']}, {pvp['losses']}, {pvp['draws']}"), ("Deliveries", pvp["deliveries"]), ("Assists", pvp["assists"])])
    left = season["placements"] - season["games"]
    card(2, "rank", season["name"], str(season["rating"]) if season["rating"] is not None else "Unplaced",
         "your rating" if season["rating"] is not None else f"{left} more ranked {'game' if left == 1 else 'games'} to a rating",
         [("Ranked games", season["games"]), ("Ends", season["ends_at"][:10]), ("Standing for", season["country"] or "no country")])
    x = 40 + 2 * (w + 20)
    if not season["country_locked"]:
        for i, country in enumerate(core.geo["countries"][:4]):
            if country["code"] != season["country"] and ui.button(country["code"], (x + 22 + i * 62, 356, 56, 30), name=f"stand:{country['code']}", size=14):
                app.do("stand", lambda c=country: core.http.call("PUT", "/seasons/current/country", {"country": c["code"]}), lambda _: app.fetched.clear())
        ui.text(x + w - 22, 334, "Choose whom to stand for", 12, t.dim, align="right")
    else:
        ui.text(x + 22, 366, "Locked until next season by your first result.", 12, t.dim)
    ui.text(40, 418, "Last matches", 18, t.text, True)
    if not c["recent"]:
        ui.text(40, 448, "Matches that count will show up here.", 15, t.dim)
    for i, m in enumerate(c["recent"][:6]):
        y = 448 + i * 27
        heist = PRESETS[m["preset"]].mode == "heist"
        head = outcome_words({"outcome": m["outcome"], "winner": m["winner"]}, m["team"], heist)[0]
        ui.text(40, y, head + (" (struck out)" if m["invalidated"] else ""), 15, t.dim if m["invalidated"] else t.text)
        ui.text(220, y, PRESETS[m["preset"]].name, 15, t.dim, width=220)
        ui.text(520, y, f"+{m['xp']} XP", 15, t.text, align="right")
        ui.text(640, y, m["ended_at"][:10], 14, t.dim, align="right")
    ui.text(700, 418, "Seasons", 18, t.text, True)
    if not c["history"]:
        ui.text(700, 448, "Your seasons will be listed here.", 15, t.dim)
    for i, h in enumerate(c["history"][:6]):
        y = 448 + i * 27
        ui.text(700, y, h["season"], 15, t.text)
        ui.text(880, y, str(h["rating"]) if h["rating"] is not None else "unplaced", 15, t.signal if h["rating"] else t.dim, True, "right")
        ui.text(900, y, f"{h['wins']} won, {h['losses']} lost, {h['draws']} drawn; {h['rescues']} rescued", 14, t.dim, width=ui.w - 940)


def boards(app: App) -> None:
    ui, t, core = app.ui, app.ui.t, app.core
    frame(app, "boards")
    s = app.state.setdefault("board", {"kind": "ranked", "scope": "global", "page": 1, "country": None, "season": None})
    before = (s["kind"], s["scope"], s["country"], s["season"])
    s["kind"] = ui.choice("board", [("ranked", "Ranked rating"), ("rescues", "Pods rescued")], s["kind"], 40, 84, 340)
    s["scope"] = ui.choice("scope", [("global", "Everyone"), ("country", "Country"), ("friends", "Friends")], s["scope"], 400, 84, 360)
    seasons = app.fetch("seasons", lambda: core.http.get("/seasons"))[1] or []
    if len(seasons) > 1:
        s["season"] = int(ui.choice("season", [(str(x["id"]), x["name"]) for x in seasons[:4]], str(s["season"] or seasons[0]["id"]), 780, 84, min(460, 115 * len(seasons[:4]))))
    if s["scope"] == "country":
        for i, c in enumerate(core.geo["countries"][:10]):
            if ui.button(c["code"], (40 + i * 66, 126, 60, 30), "main" if s["country"] == c["code"] else "plain", name=f"board:{c['code']}", size=14):
                s["country"] = c["code"]
    if before != (s["kind"], s["scope"], s["country"], s["season"]):
        s["page"] = 1
    params = {k: v for k, v in s.items() if v is not None and k != "kind" and (k != "country" or s["scope"] == "country")}
    key = f"board:{s['kind']}:{sorted(params.items())}"
    y = 170.0
    ui.panel((40, y, ui.w - 80, 480), t.panel, t.line)
    b = fetched(app, key, lambda: core.http.get(f"/boards/{s['kind']}", **params), 64, y + 24)
    queue_strip(app)
    if not isinstance(b, dict):
        return
    ranked = s["kind"] == "ranked"
    heads = [("Rank", 110, "right"), ("Pilot", 140, "left"), ("Country", 520, "left"), ("Rating" if ranked else "Rescued", 740, "right"),
             ("Won, lost, drawn" if ranked else "Extractions", 960, "right")]
    for label, x, align in heads:
        ui.text(x, y + 14, label, 13, t.dim, align=align)
    ui.rule(64, y + 38, ui.w - 128)
    if not b["rows"]:
        ui.wrap(140, y + 60, {"friends": "None of your friends has a result here yet.", "country": "Nobody stands for this country here yet."}.get(
            s["scope"], "Nobody has finished their placement games yet." if ranked else "Nobody has rescued a pod yet this season."), 700, 17, t.dim)
    for i, r in enumerate(b["rows"][:20]):
        at = y + 46 + i * 19.6
        if r["you"]:
            pygame.draw.rect(ui.surface, t.raised, ui.px((60, at - 1, ui.w - 120, 20)))
        color = t.signal if r["you"] else t.text
        ui.text(110, at, str(r["rank"]), 15, color, True, "right")
        ui.text(140, at, r["callsign"] + (" (you)" if r["you"] else ""), 15, color, width=340)
        ui.text(520, at, r["country"] or "–", 15, t.dim)
        ui.text(740, at, str(r["rating"] if ranked else r["rescues"]), 15, color, True, "right")
        ui.text(960, at, f"{r['wins']}, {r['losses']}, {r['draws']}" if ranked else str(r["extractions"]), 15, t.dim, align="right")
    foot = y + 446
    ui.text(64, foot, f"You are number {b['my_rank']} of {b['total']}." if b["my_rank"] else f"{b['total']} on this board. You aren't on it yet.", 15, t.dim)
    if b["pages"] > 1:
        ui.text(ui.w - 200, foot, f"Page {b['page']} of {b['pages']}", 14, t.dim, align="right")
        if ui.button("Back", (ui.w - 190, foot - 6, 60, 30), "plain", b["page"] > 1, name="page-back", size=13):
            s["page"] -= 1
        if ui.button("Next", (ui.w - 124, foot - 6, 60, 30), "plain", b["page"] < b["pages"], name="page-next", size=13):
            s["page"] += 1


# --- after a match ---
def debrief(app: App) -> None:
    ui, t, core = app.ui, app.ui.t, app.core
    now = time.monotonic()
    app.sky.draw(ui.surface, now * 6, now * 2, ui.s)
    m = core.match
    if m is None or m.result is None:
        app.leave_match()
        return
    preset = PRESETS[m.config["preset"]]
    heist = preset.mode == "heist"
    team = m.client.roster[m.slot].team
    result, r = m.result, core.receipt
    mine = result["pilots"].get(str(m.slot)) or result["pilots"].get(m.slot) or {}
    head, words = outcome_words(result, team, heist, mine)
    ui.text(60, 40, head, 46, t.signal, True)
    ui.text(60, 98, words, 18, t.text)
    score = f"{result['score'][team]} – {result['score'][1 - team]}" if heist else f"{result['score'][0]} rescued"
    ui.text(ui.w - 60, 44, score, 42, t.text, True, "right")
    ui.text(ui.w - 60, 100, f"{preset.name}, {clock(result['ticks'] / 30)}", 15, t.dim, align="right")

    # everyone's part in it, support included
    columns = ([("Deliveries", "deliveries"), ("Assists", "assists"), ("Steals", "steals"), ("Damage", "damage"), ("Destroyed", "kills"), ("Repaired", "repair"), ("Lost", "deaths")] if heist else
               [("Rescued", "rescues"), ("Towed", "tows"), ("Scans", "scans"), ("Escort, s", "escort"), ("Repaired", "repair"), ("Restarts", "restarts"), ("Damage", "damage")])
    ui.panel((60, 140, 720, 80 + 42 * len(m.client.roster)), t.panel, t.line)
    for i, (label, _) in enumerate(columns):
        ui.text(330 + i * 70, 154, label, 12, t.dim, align="right")
    for i, (slot, spec) in enumerate(m.client.roster.items()):
        y = 182 + i * 42
        row = result["pilots"].get(str(slot)) or result["pilots"].get(slot) or {}
        art.symbol(ui.surface, "mate" if spec.team == team else "foe", 82 * ui.s, (y + 11) * ui.s, 6 * ui.s, t.friend if spec.team == team else t.foe)
        ui.text(98, y - 4, spec.callsign, 16, t.signal if slot == m.slot else t.text, slot == m.slot, width=170)
        note = "left early" if row.get("left") else "" if heist else "came home" if row.get("extracted") else "lost"
        ui.text(98, y + 15, note, 12, t.dim)
        best = {key: max((q.get(key, 0) for q in result["pilots"].values()), default=0) for _, key in columns}
        for j, (_, key) in enumerate(columns):
            value = row.get(key, 0)
            ui.text(330 + j * 70, y, f"{value:.0f}", 16, t.text if value else t.dim, bool(value) and value == best[key], "right")

    x, w = 810, ui.w - 870
    ui.panel((x, 140, w, 400), t.panel, t.line)
    if not m.verified:
        ui.text(x + 24, 158, "Practice", 24, t.text, True)
        ui.wrap(x + 24, 196, "No match server checked this one, so it gives no XP, loot or rating, and leaves your records as they were.", w - 48, 16, t.dim)
    elif r is None:
        ui.spinner(x + 40, 182)
        ui.text(x + 66, 170, "The match server is settling this…", 17, t.text)
        ui.wrap(x + 24, 210, "You can go back to the station: whatever you earned arrives by itself, once.", w - 48, 14, t.dim)
        if not app.state.get("asked_receipt"):
            app.state["asked_receipt"] = True
            app.do("receipt", lambda: core.fetch_receipt(m.id))
    elif r.get("status") not in (None, "settled"):
        ui.text(x + 24, 158, "This match didn't count", 22, t.text, True)
        ui.wrap(x + 24, 196, r.get("reason") or "Its result couldn't be confirmed.", w - 48, 16, t.dim)
    else:
        rewards(app, r, x, w)
    if ui.button("Back to the station", (60, ui.h - 84, 240, 46), "main") or ui.enter or ui.escape:
        app.leave_match()
    again = m.config["preset"]
    solo = core.party is None or core.party["leader"] == (core.account or {}).get("id")
    if not m.launch["private"] and solo and ui.button("Fly again", (314, ui.h - 84, 160, 46), "plain", core.online):
        crewed = core.party is not None and len(core.party["members"]) > 1
        app.leave_match(then=lambda: app.join_queue(again, fill=not (crewed and again == "blackout")))


def rewards(app: App, r: dict, x: float, w: float) -> None:
    ui, t = app.ui, app.ui.t
    ui.text(x + 24, 156, f"+{r['xp']} XP", 34, t.signal, True)
    up = r["level"] > r["level_before"]
    ui.text(x + w - 24, 168, f"Level {r['level']}" + (", up from " + str(r["level_before"]) if up else ""), 16, t.good if up else t.text, up, "right")
    ui.bar((x + 24, 206, w - 48, 8), (r["xp_total"] - r["level_at"]) / max(1, r["next_at"] - r["level_at"]), t.signal)
    ui.text(x + 24, 220, f"{r['next_at'] - r['xp_total']} XP to level {r['level'] + 1}", 13, t.dim)
    y = 252.0
    for amount, name in ((r["credits"], "credits"), *((v, MATERIALS[k].lower()) for k, v in r["materials"].items())):
        if amount:
            ui.text(x + 24, y, f"+{amount} {name}", 17, t.text)
            y += 26
    if r["left_early"]:
        y = ui.wrap(x + 24, y, "You left early, so your share stayed behind.", w - 48, 14, t.foe)

    def words(key: str) -> str:
        return PAINTS[key[6:]] + " paint" if key.startswith("paint:") else MODULES[key].name

    for key in r["unlocked"]:
        ui.text(x + 24, y + 4, f"Unlocked: {words(key)}", 18, t.good, True)
        y += 30
    if r["next_unlock"]:
        ui.text(x + 24, y + 6, f"Next: {words(r['next_unlock']['key'])} at level {r['next_unlock']['level']}", 14, t.dim)
        y += 28
    rating = r.get("rating")
    if rating:
        ui.rule(x + 24, y + 8, w - 48)
        if rating.get("placed"):
            change = rating["after"] - rating["before"]
            ui.text(x + 24, y + 18, f"Rating {rating['after']}", 22, t.text, True)
            ui.text(x + w - 24, y + 22, f"{change:+d}", 20, t.good if change > 0 else t.foe if change < 0 else t.dim, True, "right")
        else:
            ui.text(x + 24, y + 20, f"Placement game {rating.get('games', '')} done: your rating shows after five.", 14, t.dim)


# --- settings ---
def settings(app: App) -> None:
    ui, t, core = app.ui, app.ui.t, app.core
    signed = core.pilot is not None
    if signed:
        frame(app, "settings")
    else:
        backdrop(app)
        if ui.button("Back", (40, 20, 90, 34)) or ui.escape:
            app.go("signin")
    parts = [("play", "Picture and sound"), ("keys", "Controls")] + ([("account", "Account"), ("devices", "Devices and saves")] if signed else [])
    part = ui.choice("settings", parts, app.state.get("settings", "play"), 40, 80, 190 * len(parts))
    app.state["settings"] = part
    {"play": settings_play, "keys": settings_keys, "account": settings_account, "devices": settings_devices}[part](app)
    if signed:
        queue_strip(app)
    _ = t


def settings_play(app: App) -> None:
    ui, t, s = app.ui, app.ui.t, app.store.settings
    ui.panel((40, 132, 560, 440), t.panel, t.line)
    x = 64
    ui.text(x, 146, "On this device", 18, t.text, True)
    ui.text(x, 182, "Effects", 15, t.dim)
    app.change_setting("effects", ui.choice("effects", [("low", "Low"), ("medium", "Medium"), ("high", "High")], s["effects"], x + 150, 176, 330))
    ui.text(x, 228, "Frames a second", 15, t.dim)
    app.change_setting("fps", int(ui.choice("fps", [("30", "30"), ("60", "60"), ("120", "120"), ("144", "144")], str(s["fps"]), x + 150, 222, 330)))
    ui.text(x, 274, "Sound", 15, t.dim)
    app.change_setting("volume", ui.slider("volume", x + 150, 268, 330, s["volume"], 0, 1, 0.1))
    app.change_setting("fullscreen", ui.toggle("Full screen", x, 316, s["fullscreen"]))
    app.change_setting("shake", ui.toggle("Shake the view when hit", x, 356, s["shake"]))
    app.change_setting("flashes", ui.toggle("Lightning flashes in storms", x, 396, s["flashes"]))
    app.change_setting("diagnostics", ui.toggle("Connection details in flight", x, 436, s["diagnostics"]))
    if app.core.pilot is None:
        return
    x = 640
    ui.panel((x - 24, 132, ui.w - x - 16, 330), t.panel, t.line)
    ui.text(x, 146, "For this pilot, on every device", 18, t.text, True)
    pref = app.core.save["data"].get("preferences", {})
    ui.text(x, 182, "Colours", 15, t.dim)
    app.change_pref("palette", ui.choice("palette", [("deep", "Deep space"), ("contrast", "High contrast")], pref.get("palette", "deep"), x + 150, 176, 330))
    ui.text(x + 150, 214, "High contrast uses blue and orange for sides.", 13, t.dim)
    ui.text(x, 252, "Instrument size", 15, t.dim)
    app.change_pref("hud_scale", ui.slider("hud", x + 150, 246, 330, pref.get("hud_scale", 1.0), 0.8, 1.4, 0.1))
    app.change_pref("aim_line", ui.toggle("Aiming line", x, 296, pref.get("aim_line", True)))
    note = {"saved": "Synced.", "pending": "Syncing…", "failed": "Not synced: " + app.core.sync_note}[app.core.sync]
    ui.wrap(x, 420, note, ui.w - x - 60, 14, t.dim if app.core.sync != "failed" else t.foe)


def settings_keys(app: App) -> None:
    ui, t = app.ui, app.ui.t
    waiting = app.state.get("binding")
    ui.text(40, 132, "Press a control, then the key or mouse button you want for it. Esc gives up.", 15, t.dim)
    used: dict[str, int] = {}
    for key in app.bindings.values():
        used[key] = used.get(key, 0) + 1
    for i, (name, label, _, default) in enumerate(ACTIONS):
        x, y = 40 + (i // 5) * 560, 170 + (i % 5) * 62
        key = app.bindings[name]
        if ui.row(f"bind:{name}", (x, y, 540, 54), waiting == name):
            app.state["binding"] = name
        ui.text(x + 20, y + 15, label, 17, t.text)
        ui.text(x + 520, y + 14, "press a key…" if waiting == name else key_label(key), 18, t.signal if waiting == name else t.foe if used[key] > 1 else t.text, True, "right")
        _ = default
    if any(n > 1 for n in used.values()):
        ui.text(40, 494, "A key in red does two things at once.", 15, t.foe)
    ui.text(40, 524, "Aim with the mouse. Esc opens the menu in flight.", 15, t.dim)
    if ui.button("Back to the usual keys", (40, 556, 220, 38)):
        app.change_setting("keys", {})


def capture_binding(app: App, event: pygame.event.Event) -> bool:
    """While a control waits for its new key, that key goes nowhere else."""
    waiting = app.state.get("binding")
    if not waiting or app.screen != "settings":
        return False
    name = pressed_name(event)
    if not name:
        return False
    if name != "escape":
        app.change_setting("keys", {**app.store.settings["keys"], waiting: name})
    app.state["binding"] = None
    return True


def settings_account(app: App) -> None:
    ui, t, core = app.ui, app.ui.t, app.core
    a = core.account
    if a is None:
        return
    ui.panel((40, 132, 580, 440), t.panel, t.line)
    x = 64
    ui.text(x, 148, a["email"], 18, t.text, True)
    ui.text(x, 174, "confirmed" if a["verified"] else "not confirmed yet", 14, t.good if a["verified"] else t.foe)
    ui.text(x, 212, "Who sees you on leaderboards", 15, t.dim)
    seen = ui.choice("visibility", [("public", "Everyone"), ("friends", "Friends"), ("private", "Nobody")], a["visibility"], x, 238, 420)
    if seen != a["visibility"]:
        app.do("account", lambda: core.set_account(visibility=seen))
    ui.text(x, 296, "Recovery codes", 17, t.text, True)
    ui.wrap(x, 322, "Ten single-use codes that get you back in if you lose your mailbox. Making new ones cancels the old.", 520, 14, t.dim)
    password = ui.input("confirm", "Your password", (x, 390, 260, 38), secret=True)
    if ui.button("Make codes", (x + 272, 390, 140, 38), "plain", "codes" not in app.busy):
        app.do("codes", lambda: core.http.post("/auth/recovery-codes", {"password": password}), app.show_codes)
    error_line(app, "codes", x, 436, 520)
    if ui.button("Another pilot", (x, 510, 150, 38)):
        app.go("pilots")
    if ui.button("Sign out", (x + 164, 510, 130, 38), "danger"):
        app.do("signout", core.logout, lambda _: app.go("signin"))
    codes = app.state.get("codes")
    if codes:
        x, y = ui.dialog(520, 360)
        ui.text(x + 30, y + 22, "Your recovery codes", 24, t.text, True)
        ui.text(x + 30, y + 56, "Write them down now. They won't be shown again.", 15, t.signal)
        for i, code in enumerate(codes):
            ui.text(x + 30 + (i % 2) * 240, y + 92 + (i // 2) * 32, code, 19, t.text, True)
        if ui.button("Copy all", (x + 30, y + 290, 160, 42)):
            app.copy("\n".join(codes))
        if ui.button("I have them", (x + 206, y + 290, 284, 42), "main"):
            app.state["codes"] = None


def settings_devices(app: App) -> None:
    ui, t, core = app.ui, app.ui.t, app.core
    ui.text(40, 132, "Signed in on", 18, t.text, True)
    rows = fetched(app, "sessions", lambda: core.http.get("/auth/sessions"), 40, 164)
    for i, s in enumerate(rows[:8] if isinstance(rows, list) else []):
        y = 164 + i * 48
        ui.panel((40, y, 560, 42), t.panel, t.line, 9)
        ui.text(56, y + 10, s["device"] + (" (this one)" if s["this_one"] else ""), 16, t.text, width=280)
        ui.text(450, y + 12, s["last_used"][:16].replace("T", " "), 13, t.dim, align="right")
        if not s["this_one"] and ui.button("Sign out", (490, y + 6, 100, 30), "danger", name=f"revoke:{i}", size=13):
            app.do("sessions", lambda s=s: core.http.call("DELETE", f"/auth/sessions/{s['id']}"), lambda _: app.fetched.pop("sessions", None))
    x = 660
    ui.text(x, 132, "Earlier saves of this pilot's settings", 18, t.text, True)
    ui.wrap(x, 158, "Settings, tutorials and saved fittings. XP, items and rating aren't part of these.", ui.w - x - 40, 14, t.dim)
    history = fetched(app, f"history:{core.save['revision']}", lambda: core.http.get(f"/pilots/{core.pilot_id}/cloud/history"), x, 206)
    if isinstance(history, list) and not history:
        ui.text(x, 206, "Nothing saved yet.", 15, t.dim)
    for i, h in enumerate(history[:8] if isinstance(history, list) else []):
        y = 206 + i * 40
        ui.text(x, y + 6, f"Save {h['revision']}", 16, t.text)
        ui.text(x + 280, y + 7, str(h.get("saved_at") or h.get("created_at") or "")[:16].replace("T", " "), 13, t.dim, align="right")
        if h["revision"] != core.save["revision"] and ui.button("Bring back", (x + 300, y, 110, 32), name=f"restore:{h['revision']}", size=13):
            app.do("restore", lambda h=h: core.http.post(f"/pilots/{core.pilot_id}/cloud/restore", {"base_revision": core.save["revision"], "revision": h["revision"]}),
                   lambda r: (setattr(core, "save", r), app.apply_prefs(), app.toast("Brought back.")))
    error_line(app, "restore", x, 540, 400)


DEVICE = f"{platform.system()} {platform.machine()}"
SCREENS: dict[str, Callable] = {"connect": connect, "signin": signin, "verify": verify, "pilots": pilots, "station": station, "queue": queue, "hangar": hangar, "crew": crew,
                                "network": network, "career": career, "boards": boards, "debrief": debrief, "settings": settings}
