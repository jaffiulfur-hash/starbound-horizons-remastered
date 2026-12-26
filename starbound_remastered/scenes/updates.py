"""Settings > Updates: the private update server's link, checking, downloading and installing."""

from __future__ import annotations

from typing import Any

import pygame

from starbound_remastered.net.updates import UpdateError, parse_link
from starbound_remastered.ui.textfield import TextField
from starbound_remastered.ui.theme import UI
from starbound_remastered.ui.widgets import Item

from starbound_remastered.scenes.common import MenuScene
from starbound_remastered.scenes.info import draw_menu_backdrop


class UpdatesScene(MenuScene):
    title = "Updates"
    subtitle = "From a private update server. Paste the link its host gave you with Ctrl+V."
    panel_width = 820

    def __init__(self, app, in_game: bool = False) -> None:  # type: ignore[no-untyped-def]
        self.in_game = self.overlay = in_game
        self.field = TextField("Link", app.config.network.update_link, max_length=400,
                               placeholder="http://address:47611/#key")
        self._shown = ""
        super().__init__(app)
        if self.field.text:
            self.menu.select_key("go")

    # What to do -------------------------------------------------------------------------------------------
    def build_items(self) -> list[Item]:
        u = self.app.updates
        items = [Item("Link", key="link")]
        if u.state == "available" and u.can_install:
            items.append(Item(f"Download version {u.release.version}", u.download, key="go"))
        elif u.state == "ready":
            items.append(Item("Install and restart", self.install, key="go", enabled=not self.in_game))
        elif u.state == "downloading":
            items.append(Item("Cancel the download", u.stop_download, key="go"))
        else:
            items.append(Item("Check for updates", self.check, key="go", enabled=u.state != "checking"))
        self._shown = u.state
        return items + [Item("Back", self.back, key="back")]

    def status(self) -> tuple[str, tuple[int, ...]]:
        u = self.app.updates
        if u.state == "failed":
            return f"{u.error[0].upper()}{u.error[1:]}.", UI["danger"]
        if u.state == "checking":
            return "Asking the server...", UI["text"]
        if u.state == "current":
            return f"You have the newest version ({u.current}).", UI["good"]
        if u.release is None:
            return f"This is version {u.current}. With a link here the game looks for updates when it starts.", UI["text_dim"]
        size = u.release.size / 1e6
        if u.state == "downloading":
            return f"Downloading: {u.done / 1e6:.0f} of {size:.0f} MB ({100 * u.done // u.release.size}%)", UI["text"]
        if u.state == "ready":
            return ("Save, then go to the title screen to install it." if self.in_game else
                    "Downloaded and checked. The game closes, updates itself and starts again."), UI["good"]
        text = f"Version {u.release.version} is out ({size:.0f} MB)."
        if not u.can_install:
            text += " This copy of the game wasn't installed with the Windows installer: ask the host for the new version."
        return f"{text} {u.release.notes}", UI["highlight"]

    def check(self) -> None:
        link = self.field.text.strip()
        try:
            parse_link(link)
        except UpdateError as error:
            self.app.updates.cancel()
            self.flash(f"{str(error)[0].upper()}{str(error)[1:]}.", UI["danger"])
            return
        self.app.config.network.update_link = link
        self.app.save_config()
        self.app.updates.check(link)

    def install(self) -> None:
        if self.in_game:
            return
        try:
            self.app.updates.start_installer()
        except UpdateError as error:
            self.flash(f"{str(error)[0].upper()}{str(error)[1:]}.", UI["danger"])
        else:
            self.app.quit()

    def back(self) -> None:
        if not self.field.text.strip():  # emptied: no more checking
            self.app.config.network.update_link = ""
            self.app.updates.cancel()
        self.app.save_config()
        super().back()

    # Input and drawing --------------------------------------------------------------------------------------
    def handle_event(self, event: pygame.event.Event) -> bool:
        if self.menu.current is None or self.menu.current.key != "link":
            return False
        if event.type == pygame.KEYDOWN:
            if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                self.check()
                return True
            if event.key in (pygame.K_UP, pygame.K_DOWN, pygame.K_ESCAPE, pygame.K_TAB):
                return False
        return self.field.handle_event(event)

    def update(self, dt: float) -> None:
        super().update(dt)
        if self._shown != self.app.updates.state:
            self.refresh_items()

    def draw_backdrop(self, frame: Any, alpha: float) -> None:
        draw_menu_backdrop(frame, self.app, False)

    def panel_rect(self, c) -> pygame.Rect:  # type: ignore[no-untyped-def]
        w, h = c.px(self.panel_width), c.px(520)
        return pygame.Rect(c.width // 2 - w // 2, c.height // 2 - h // 2, w, h)

    def draw_panel(self, c) -> pygame.Rect:  # type: ignore[no-untyped-def]
        rect = super().draw_panel(c)
        row = self.menu.row_rect("link")
        if row is not None:
            box = pygame.Rect(row.x + c.px(110), row.y + c.px(5), row.width - c.px(124), row.height - c.px(10))
            self.field.draw(c, box, self.menu.current.key == "link", self.time)
        text, color = self.status()
        c.paragraph(text, pygame.Rect(rect.x + c.px(36), rect.bottom - c.px(190), rect.width - c.px(72), c.px(130)), 18, color)
        return rect
