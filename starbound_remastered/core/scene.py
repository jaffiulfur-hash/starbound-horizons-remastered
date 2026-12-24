"""Scene base class and stack-based scene manager.

Scenes form a stack. Only the top scene receives input and updates; rendering
starts at the highest *opaque* scene so overlays (such as the pause menu) are
drawn on top of the scene beneath them. Stack changes requested during event
handling or updates are deferred and applied between frames, so a scene is
never removed while its own code is still running.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import pygame

if TYPE_CHECKING:
    from starbound_remastered.core.app import App
    from starbound_remastered.core.touch import PointerEvent

log = logging.getLogger(__name__)


INHERIT = "inherit"


class Scene:
    """Base class for all scenes. Override the hooks you need."""

    #: When ``True`` the scene below is rendered first (but not updated).
    overlay: bool = False
    #: Menu-style scenes click and beep on menu actions (SH-018).
    ui_sounds: bool = False
    #: On touch screens the app draws a close button for this scene (SHM-005), at :meth:`close_rect`.
    close_button: bool = False
    #: The button's label: "X", or a word where closing does something more (e.g. "UNDOCK").
    close_label: str = "X"

    @property
    def music(self) -> str | None:
        """The music track this scene wants: a track name, ``None`` for silence, or ``INHERIT`` (the default)
        to keep whatever the scene below wants."""
        return INHERIT

    def __init__(self, app: "App") -> None:
        self.app = app

    @property
    def name(self) -> str:
        return type(self).__name__

    # Lifecycle ---------------------------------------------------------------
    def on_enter(self) -> None:
        """Called when the scene is pushed onto the stack."""

    def on_exit(self) -> None:
        """Called when the scene is removed from the stack."""

    def on_pause(self) -> None:
        """Called when another scene is pushed above this one."""

    def on_resume(self) -> None:
        """Called when the scene above this one is removed."""

    def on_focus_lost(self) -> None:
        """Called when the game window loses input focus or is minimised."""

    def on_background(self, top: bool) -> None:
        """The app went to the background on a platform that suspends it (SHM-001): every scene is told,
        top first; ``top`` says whether this one is on top. Pause, and save what must survive."""

    # Frame ---------------------------------------------------------------------
    def handle_action(self, action: str) -> None:
        """A bound action was just pressed."""

    def handle_event(self, event: pygame.event.Event) -> bool:
        """Raw event hook. Return ``True`` to consume it (suppressing action mapping)."""
        return False

    def handle_pointer(self, event: "PointerEvent") -> bool:
        """Unused in the remastered edition (no touch screens); kept for the shared scene stack."""
        return False

    def handle_mouse(self, event: pygame.event.Event) -> bool:
        """Mouse motion, buttons and wheel, in window pixels. Return ``True`` if used."""
        return False

    @property
    def view_size(self) -> tuple[int, int]:
        """The window size in pixels."""
        window = getattr(self.app, "window", None)
        return window.size if window is not None else (1600, 900)

    def close(self) -> None:
        """The close button was tapped: by default the same as Escape/Back."""
        self.handle_action("ui_back")

    def update(self, dt: float) -> None:
        """Advance the simulation by one fixed step of ``dt`` seconds."""

    def on_quit(self) -> None:
        """The window is being closed (every scene on the stack is told, top first): last chance to save (SH-019)."""

    def sound_frame(self, audio) -> None:  # type: ignore[no-untyped-def]
        """Once per frame while this is the top scene: ask for ambient loops with ``audio.loop`` (SH-018)."""

    def render(self, frame, alpha: float) -> None:  # type: ignore[no-untyped-def]
        """Draw this scene: 3D through ``frame.r`` (``None`` when headless), the interface on ``frame.ui``.
        ``alpha`` is the interpolation factor between the last two simulation steps."""


class SceneManager:
    """Owns the scene stack and applies deferred transitions."""

    def music(self) -> str | None:
        """The track the topmost scene with an opinion wants (``None`` if none has one)."""
        for scene in reversed(self.stack):
            wanted = scene.music
            if wanted != INHERIT:
                return wanted
        return None

    def __init__(self) -> None:
        self._stack: list[Scene] = []
        self._pending: list[tuple[str, Any]] = []

    # Queries ---------------------------------------------------------------
    @property
    def top(self) -> Scene | None:
        return self._stack[-1] if self._stack else None

    @property
    def stack(self) -> tuple[Scene, ...]:
        return tuple(self._stack)

    def __len__(self) -> int:
        return len(self._stack)

    @property
    def has_pending(self) -> bool:
        return bool(self._pending)

    # Requests (deferred) ------------------------------------------------------
    def push(self, scene: Scene) -> None:
        self._pending.append(("push", scene))

    def pop(self) -> None:
        self._pending.append(("pop", None))

    def replace(self, scene: Scene) -> None:
        """Replace the top scene."""
        self._pending.append(("replace", scene))

    def reset(self, scene: Scene) -> None:
        """Clear the whole stack and start fresh with ``scene``."""
        self._pending.append(("reset", scene))

    def clear(self) -> None:
        self._pending.append(("clear", None))

    # Application ------------------------------------------------------------
    def apply_pending(self) -> None:
        while self._pending:
            op, scene = self._pending.pop(0)
            handler: Callable[[Any], None] = getattr(self, f"_do_{op}")
            handler(scene)

    def _do_push(self, scene: Scene) -> None:
        if self._stack:
            self._stack[-1].on_pause()
        self._stack.append(scene)
        log.debug("Scene push: %s", scene.name)
        scene.on_enter()

    def _do_pop(self, _: None) -> None:
        if not self._stack:
            log.warning("Scene pop requested on empty stack")
            return
        scene = self._stack.pop()
        log.debug("Scene pop: %s", scene.name)
        scene.on_exit()
        if self._stack:
            self._stack[-1].on_resume()

    def _do_replace(self, scene: Scene) -> None:
        if self._stack:
            old = self._stack.pop()
            old.on_exit()
        self._stack.append(scene)
        log.debug("Scene replace: %s", scene.name)
        scene.on_enter()

    def _do_reset(self, scene: Scene) -> None:
        self._do_clear(None)
        self._do_push(scene)

    def _do_clear(self, _: None) -> None:
        while self._stack:
            self._stack.pop().on_exit()

    # Frame dispatch -----------------------------------------------------------
    def handle_action(self, action: str) -> None:
        if self.top is not None:
            self.top.handle_action(action)

    def handle_event(self, event: pygame.event.Event) -> bool:
        return self.top.handle_event(event) if self.top is not None else False

    def handle_pointer(self, event: "PointerEvent") -> bool:
        return self.top.handle_pointer(event) if self.top is not None else False

    def update(self, dt: float) -> None:
        if self.top is not None:
            self.top.update(dt)

    def focus_lost(self) -> None:
        if self.top is not None:
            self.top.on_focus_lost()

    def background(self) -> None:
        stack = list(reversed(self._stack))
        for i, scene in enumerate(stack):
            scene.on_background(top=i == 0)

    def handle_mouse(self, event: pygame.event.Event) -> bool:
        return self.top.handle_mouse(event) if self.top is not None else False

    def render(self, surface, alpha: float) -> None:  # type: ignore[no-untyped-def]
        if not self._stack:
            return
        start = len(self._stack) - 1
        while start > 0 and self._stack[start].overlay:
            start -= 1
        top = self._stack[-1]
        for scene in self._stack[start:]:
            # Scenes below the top are frozen; interpolating them would make them jitter.
            scene.render(surface, alpha if scene is top else 1.0)
