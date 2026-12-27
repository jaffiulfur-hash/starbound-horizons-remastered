"""The pause menu: the game freezes behind a blurred, dimmed view."""

from __future__ import annotations

from typing import Any

from starbound_remastered.ui.theme import UI
from starbound_remastered.ui.widgets import Item

from starbound_remastered.scenes.common import MenuScene


class PauseScene(MenuScene):
    overlay = True
    title = "Paused"
    panel_width = 560

    def __init__(self, app, game: Any = None) -> None:  # type: ignore[no-untyped-def]
        self.game = game
        super().__init__(app)
        world = getattr(game, "world", None)
        if world is not None:
            self.subtitle = f"{world.galaxy.name} · {world.credits:,} CR · {world.elapsed / 60:.0f} min flown"

    def build_items(self) -> list[Item]:
        items = [Item("Resume", self.back, hint="Back to the game", key="resume")]
        world = getattr(self.game, "world", None)
        online = getattr(self.game, "multiplayer", False)
        if world is not None and online:
            items.append(Item("Save to Server", self.save_to_server, hint="The server keeps your flight", key="save",
                              enabled=lambda: not world.save_blocker() and self.app.net is not None))
            items.append(Item("Pilots Online", self.who, hint="Who is flying on this server", key="who"))
        elif world is not None:
            items.append(Item("Save Game", self.save_game, hint="Write the flight to a save slot", key="save",
                              enabled=lambda: not world.save_blocker()))
            items.append(Item("Load Game", self.load_game, hint="Replace this flight with a saved one", key="load"))
        if getattr(self.game, "open_photo", None) is not None:
            items.append(Item("Photo Mode", self.photo, hint="A free camera round your ship, and pictures to keep", key="photo"))
        items += [
            Item("Settings", self.open_settings, hint="Graphics, display, audio and controls", key="settings"),
            Item("Controls", self.open_controls, hint="Every key at a glance", key="controls"),
            Item("Leave Server" if online else "Main Menu", self.main_menu,
                 hint="Saves to the server, disconnects and returns to the title screen" if online
                 else "Autosaves and returns to the title screen", key="menu"),
            Item("Quit to Desktop", self.quit, hint="Autosaves and closes the game", key="quit"),
        ]
        return items

    def save_to_server(self) -> None:
        if self.game.save_to_server(quiet=False):
            self.flash("Saved to the server", UI["good"])
        else:
            self.flash("Could not save: not connected", UI["danger"])

    def who(self) -> None:
        net = self.app.net
        if net is None:
            return
        names = sorted(net.roster.values(), key=str.lower)
        self.flash(f"{len(names)} online: " + ", ".join(names)[:90], UI["text"])

    def save_game(self) -> None:
        from starbound_remastered.scenes.saves import SaveSlotScene

        self.app.scenes.push(SaveSlotScene(self.app, "save", self.game.world))

    def load_game(self) -> None:
        from starbound_remastered.scenes.saves import SaveSlotScene

        self.app.scenes.push(SaveSlotScene(self.app, "load"))

    def photo(self) -> None:
        self.app.scenes.pop()
        self.game.open_photo()

    def open_settings(self) -> None:
        from starbound_remastered.scenes.settings import SettingsScene

        self.app.scenes.push(SettingsScene(self.app, in_game=True))

    def open_controls(self) -> None:
        from starbound_remastered.scenes.info import ControlsScene

        self.app.scenes.push(ControlsScene(self.app, overlay=True))

    def _autosave(self) -> None:
        for scene in reversed(self.app.scenes.stack):
            if hasattr(scene, "on_quit") and scene is not self:
                scene.on_quit()

    def main_menu(self) -> None:
        from starbound_remastered.scenes.title import TitleScene

        self._autosave()
        self.app.disconnect()
        self.app.scenes.reset(TitleScene(self.app))

    def quit(self) -> None:
        self._autosave()
        self.app.disconnect()
        self.app.quit()

    def handle_action(self, action: str) -> None:
        if action == "pause":
            self.back()
            return
        super().handle_action(action)
