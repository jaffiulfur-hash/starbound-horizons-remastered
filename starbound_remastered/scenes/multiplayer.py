"""Multiplayer: connect to a ``starbound_server`` and sign in (or create a pilot), then fly in its galaxy.

The server keeps each pilot's flight, so after the welcome this screen builds the world from the save
the server sent (or a new flight in the server's galaxy) and hands over to the flight scene, with
``app.net`` holding the session.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Callable

import pygame

from starbound_remastered.core.scene import Scene
from starbound_remastered.net import protocol
from starbound_remastered.net.client import AddressError, is_local, parse_address
from starbound_remastered.net.session import Session
from starbound_remastered.ui.canvas import ease_out
from starbound_remastered.ui.textfield import TextField
from starbound_remastered.ui.theme import UI

from starbound_remastered.scenes.common import MenuScene, footer_hint
from starbound_remastered.ui.widgets import Item

log = logging.getLogger(__name__)


@dataclass
class Row:
    key: str
    label: str
    field: TextField | None = None
    action: Callable[[], None] | None = None
    value: Callable[[], str] | None = None


class MultiplayerScene(Scene):
    ui_sounds = True
    music = "title"

    def __init__(self, app, message: str = "") -> None:  # type: ignore[no-untyped-def]
        super().__init__(app)
        net = app.config.network
        self.time = 0.0
        self.server = TextField("Server", net.server, max_length=120, placeholder="host or host:port")
        self.pilot = TextField("Pilot name", net.pilot, max_length=16, placeholder="3-16 letters, digits, _ or -")
        self.password = TextField("Password", "", max_length=protocol.PASSWORD_MAX, secret=True,
                                  placeholder=f"at least {protocol.PASSWORD_MIN} characters")
        self.rows = [
            Row("server", "Server", self.server),
            Row("pilot", "Pilot name", self.pilot),
            Row("password", "Password", self.password),
            Row("tls", "Encryption", action=self.toggle_tls, value=lambda: "TLS" if self.tls else "Off"),
            Row("login", "Log in", action=lambda: self.submit(False)),
            Row("register", "Create pilot", action=lambda: self.submit(True)),
            Row("back", "Back", action=self.back),
        ]
        self.focus = 1 if net.server and not net.pilot else 2 if net.server and net.pilot else 0
        self.session: Session | None = None
        self._session_key: tuple | None = None
        self._pending: tuple[str, str, bool] | None = None
        self.status = message
        self.status_color = UI["warning"] if message else UI["text_dim"]
        self._row_rects: list[tuple[int, pygame.Rect]] = []
        self._backdrop = None

    @property
    def tls(self) -> bool:
        return self.app.config.network.tls == "on"

    def toggle_tls(self) -> None:
        self.app.config.network.tls = "off" if self.tls else "on"

    # Input -----------------------------------------------------------------------------------------------
    @property
    def row(self) -> Row:
        return self.rows[self.focus]

    def move(self, step: int) -> None:
        self.focus = (self.focus + step) % len(self.rows)
        self.app.audio.play("ui_move")

    def handle_event(self, event: pygame.event.Event) -> bool:
        field = self.row.field
        if event.type == pygame.TEXTINPUT:
            return field.handle_event(event) if field is not None else False
        if event.type != pygame.KEYDOWN:
            return False
        key = event.key
        if key == pygame.K_TAB:
            self.move(-1 if event.mod & pygame.KMOD_SHIFT else 1)
            return True
        if key in (pygame.K_UP, pygame.K_DOWN):
            self.move(-1 if key == pygame.K_UP else 1)
            return True
        if key in (pygame.K_RETURN, pygame.K_KP_ENTER):
            if field is not None:
                # Enter in the password box logs in; in the other boxes it moves on.
                if self.row.key == "password":
                    self.submit(False)
                else:
                    self.move(1)
            elif self.row.action is not None:
                self.app.audio.play("ui_select")
                self.row.action()
            return True
        if key == pygame.K_ESCAPE:
            self.back()
            return True
        if field is not None:
            return field.handle_event(event)
        if key in (pygame.K_LEFT, pygame.K_RIGHT, pygame.K_SPACE) and self.row.key == "tls":
            self.toggle_tls()
            return True
        return False

    def handle_action(self, action: str) -> None:
        if action == "ui_back":
            self.back()

    def handle_mouse(self, event: pygame.event.Event) -> bool:
        if event.type == pygame.MOUSEMOTION:
            for i, rect in self._row_rects:
                if rect.collidepoint(event.pos) and self.rows[i].field is None:
                    self.focus = i
            return True
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            for i, rect in self._row_rects:
                if rect.collidepoint(event.pos):
                    self.focus = i
                    if self.rows[i].action is not None:
                        self.app.audio.play("ui_select")
                        self.rows[i].action()
                    return True
        if event.type == pygame.MOUSEBUTTONDOWN and event.button == 3:
            self.back()
            return True
        return False

    def back(self) -> None:
        if self.session is not None:
            self.session.close()
            self.session = None
        self.app.save_config()
        self.app.scenes.pop()

    # Connecting ----------------------------------------------------------------------------------------------
    def submit(self, register: bool) -> None:
        name, password = self.pilot.text.strip(), self.password.text
        try:
            host, port = parse_address(self.server.text)
        except AddressError as exc:
            return self._say(f"Server: {exc}", UI["danger"], focus="server")
        if not protocol.valid_name(name):
            return self._say("Pilot names are 3-16 letters, digits, _ or -.", UI["danger"], focus="pilot")
        problem = protocol.password_problem(password) if register else ("" if password else "enter your password")
        if problem:
            return self._say(problem[0].upper() + problem[1:] + ".", UI["danger"], focus="password")
        net = self.app.config.network
        net.server, net.pilot = self.server.text.strip(), name
        key = (host, port, self.tls, net.ca_file)
        if self.session is None or self.session.closed or self._session_key != key:
            if self.session is not None:
                self.session.close()
            self.session = Session(f"{host}:{port}", host, port, tls=self.tls, ca_file=net.ca_file).start()
            self._session_key = key
        self._pending = (name, password, register)
        self._say(f"Connecting to {host}:{port}...", UI["text"])

    def _say(self, text: str, color, focus: str | None = None) -> None:  # type: ignore[no-untyped-def]
        self.status, self.status_color = text, color
        if color == UI["danger"]:
            self.app.audio.play("ui_error")
        if focus is not None:
            self.focus = next(i for i, r in enumerate(self.rows) if r.key == focus)

    def update(self, dt: float) -> None:
        self.time += dt
        s = self.session
        if s is None:
            return
        s.tick()
        if s.closed:
            self._pending = None
            self.session = None
            self._say(_sentence(s.error or "disconnected"), UI["danger"])
            return
        if s.phase == "login" and self._pending is not None:
            name, password, register = self._pending
            self._pending = None
            s.login(name, password, register)
            self._say("Creating your pilot..." if register else "Signing in...", UI["text"])
        elif s.phase == "login" and s.error:
            self._say(_sentence(s.error), UI["danger"], focus="password")
            s.error = ""
        elif s.online:
            self.password.clear()
            self.enter_galaxy(s)

    def enter_galaxy(self, session: Session) -> None:
        from starbound_remastered.scenes.flight import FlightScene
        from starbound_remastered.sim.snapshot import SnapshotError, restore_world
        from starbound_remastered.sim.world import SpaceWorld

        world = None
        if session.save is not None:
            try:
                world = restore_world(session.save)
            except (SnapshotError, KeyError, TypeError, ValueError) as exc:
                log.warning("Server save unusable (%s); starting a new flight", exc)
        if world is not None and (world.seed != session.seed or world.galaxy_index != session.galaxy):
            log.warning("Server save is for another galaxy; starting a new flight")
            world = None
        fresh = world is None
        if world is None:
            world = SpaceWorld(seed=session.seed, galaxy_index=session.galaxy)
        self.session = None
        self.app.save_config()
        self.app.net = session
        game = FlightScene(self.app, world.seed, world=world)
        self.app.scenes.reset(game)
        where = session.server.get("server") or session.address
        game.notify(f"{'WELCOME' if fresh else 'WELCOME BACK'}, {session.me_name.upper()} - {str(where).upper()}",
                    UI["good"])
        if fresh:
            game.autosave(quiet=True)  # store the new pilot's flight on the server straight away

    # Drawing ---------------------------------------------------------------------------------------------------
    def render(self, frame: Any, alpha: float) -> None:
        c = frame.ui
        if frame.r is not None:
            from starbound_remastered.scenes.title import TitleBackdrop

            if self._backdrop is None:
                self._backdrop = TitleBackdrop()
            view, focus = self._backdrop.draw(frame.r, self.app.time + 20.0, frame.window.render_size)
            frame.window.cinema_shot(view, focus)
        c.dim(90)
        t = ease_out(self.time / 0.25)
        w, h = c.px(720), c.px(640)
        rect = pygame.Rect(c.width // 2 - w // 2, c.height // 2 - h // 2 + round((1 - t) * c.px(30)), w, h)
        c.panel(rect, alpha=215, glow=True)
        x = rect.x + c.px(36)
        c.text("Multiplayer", (x, rect.y + c.px(28)), 34, UI["text_bright"], "display")
        c.text("A shared galaxy: other pilots, chat and fleets. The server keeps your flight.",
               (x, rect.y + c.px(76)), 16, UI["text_dim"], max_width=rect.width - c.px(72))
        y = rect.y + c.px(126)
        self._row_rects = []
        label_w = c.px(170)
        for i, row in enumerate(self.rows):
            focused = i == self.focus
            if row.field is not None or row.key == "tls":
                r = pygame.Rect(x, y, rect.width - c.px(72), c.px(48))
                c.text(row.label, (x, r.centery), 18, UI["highlight"] if focused else UI["text"], "medium",
                       valign="middle")
                box = pygame.Rect(x + label_w, r.y + c.px(4), r.width - label_w, r.height - c.px(8))
                if row.field is not None:
                    row.field.draw(c, box, focused, self.time)
                else:
                    c.fill_rect(box, UI["panel_light"] if focused else UI["panel"], 235, radius=6)
                    c.text(f"‹  {row.value()}  ›" if focused else row.value(), (box.x + c.px(12), box.centery), 19,
                           UI["text_bright"], valign="middle")
                    warn = self._security_note()
                    if warn:
                        c.text(warn, (box.right - c.px(12), box.centery), 14, UI["warning"], align="right",
                               valign="middle")
                self._row_rects.append((i, r))
                y += c.px(56)
            else:
                if row.key == "login":
                    y += c.px(10)
                bw = (rect.width - c.px(72) - c.px(24)) // 3
                col = ("login", "register", "back").index(row.key)
                r = pygame.Rect(x + col * (bw + c.px(12)), y, bw, c.px(50))
                accent = row.key == "login"
                c.fill_rect(r, UI["accent"] if accent and focused else UI["panel_light"] if focused else UI["panel"],
                            240 if focused else 200, radius=8)
                if focused and not accent:
                    c.line((r.x + c.px(8), r.bottom - 1), (r.right - c.px(8), r.bottom - 1), UI["highlight"], 2)
                c.text(row.label, r.center, 19, (20, 14, 6) if accent and focused else UI["text_bright"], "medium",
                       align="center", valign="middle")
                self._row_rects.append((i, r))
                if row.key == "back":
                    y += c.px(66)
        s = self.session
        status, color = self.status, self.status_color
        if s is not None and s.phase in ("connecting", "handshake"):
            status, color = f"Connecting to {s.address}{'.' * (1 + int(self.time * 3) % 3)}", UI["text"]
        if status:
            c.paragraph(status, pygame.Rect(x, y, rect.width - c.px(72), c.px(70)), 17, color)
        motd = s.server.get("motd") if s is not None else None
        if motd:
            c.text(str(motd)[:90], (x, rect.bottom - c.px(40)), 15, UI["text_dim"], max_width=rect.width - c.px(72))
        footer_hint(c, [("Tab", "next"), ("Enter", "confirm"), ("Esc", "back")])

    def _security_note(self) -> str:
        if self.tls:
            return "encrypted"
        try:
            host, _ = parse_address(self.server.text)
        except AddressError:
            return ""
        return "" if is_local(host) else "password sent unencrypted!"


def _sentence(text: str) -> str:
    text = text.strip()
    if not text:
        return text
    text = text[0].upper() + text[1:]
    return text if text.endswith((".", "!", "?")) else text + "."


class ConnectionLostScene(MenuScene):
    """Over the frozen flight when the server goes away. The flight can't be saved anywhere now (it
    belongs to the server), so the choices are to sign in again (the server has your last save) or leave."""

    overlay = True
    title = "Connection lost"
    panel_width = 640

    def __init__(self, app, reason: str) -> None:  # type: ignore[no-untyped-def]
        self.reason = reason
        self.subtitle = _sentence(reason) + " Your flight is safe on the server up to its last save."
        super().__init__(app)

    def build_items(self) -> list[Item]:
        return [
            Item("Reconnect", self.reconnect, hint="Sign in again and carry on from the server's save", key="reconnect"),
            Item("Main Menu", self.main_menu, hint="Back to the title screen", key="menu"),
            Item("Quit to Desktop", self.app.quit, hint="Close the game", key="quit"),
        ]

    def reconnect(self) -> None:
        from starbound_remastered.scenes.title import TitleScene

        self.app.scenes.reset(TitleScene(self.app))
        self.app.scenes.push(MultiplayerScene(self.app, "Connection lost: " + _sentence(self.reason)))

    def main_menu(self) -> None:
        from starbound_remastered.scenes.title import TitleScene

        self.app.scenes.reset(TitleScene(self.app))

    def back(self) -> None:
        pass  # there is no flight to go back to
