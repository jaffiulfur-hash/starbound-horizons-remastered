"""The platform interface and the parts shared by every platform (SHM-001)."""

from __future__ import annotations

import enum
import logging
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import pygame

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class DisplaySettings:
    """How the platform shows the game."""

    windowed: bool  # False: the game always fills the screen (no window, no fullscreen toggle)
    resizable: bool
    orientation: str = "any"  # "landscape" on phones
    #: Let SDL's renderer enlarge the 640x360 frame on the GPU (``pygame.SCALED``) instead of
    #: ``transform.scale`` on the CPU. Needed on phones (CPU scaling alone took 9.6 ms a frame on
    #: the Galaxy A17). It fits the screen without whole-number steps and has no CRT overlay.
    gpu_scaling: bool = False
    #: The main way to point is touch (a phone), not a mouse.
    touch_primary: bool = False
    #: Widen the view to the screen's shape (up to about 21:9) instead of showing bars beside a
    #: 16:9 picture. Only with ``gpu_scaling``, where the view size is chosen once at start.
    fill_screen: bool = False


@dataclass(frozen=True)
class AudioSettings:
    """How the mixer is opened."""

    buffer: int  # samples per mixer buffer: lower is snappier, higher survives slow frames
    threaded_render: bool = True  # synthesise sounds on a background thread


@dataclass(frozen=True)
class PerformanceDefaults:
    """First-run display settings (a saved config always wins)."""

    fps_cap: int = 144
    background_fps: int = 10
    quality: str = "high"


class LifecycleSignal(enum.Enum):
    """What the OS says is happening to the app, whatever the platform."""

    BACKGROUND = "background"  # hidden: stop drawing, pause the simulation and audio, save
    FOREGROUND = "foreground"  # visible again: resume, forget stale input
    FOCUS_LOST = "focus_lost"  # still visible but not receiving input (desktop window switching)
    FOCUS_GAINED = "focus_gained"
    LOW_MEMORY = "low_memory"  # trim caches
    TERMINATING = "terminating"  # the OS is ending the app: last chance to save


@dataclass
class Lifecycle:
    """Turns SDL window and application events into :class:`LifecycleSignal` s.

    Desktop systems report minimise and restore through window events. Android
    reports the activity's state through SDL's APP_* events. Signals are
    de-duplicated: Android sends both "will" and "did" events, and SDL may also
    send window events, but the game hears BACKGROUND once per trip.
    """

    background: bool = False
    focused: bool = True
    _seen: list[LifecycleSignal] = field(default_factory=list, repr=False)

    BACKGROUND_EVENTS = frozenset({pygame.APP_WILLENTERBACKGROUND, pygame.APP_DIDENTERBACKGROUND,
                                   pygame.WINDOWMINIMIZED, pygame.WINDOWHIDDEN})
    FOREGROUND_EVENTS = frozenset({pygame.APP_WILLENTERFOREGROUND, pygame.APP_DIDENTERFOREGROUND,
                                   pygame.WINDOWRESTORED, pygame.WINDOWSHOWN, pygame.WINDOWMAXIMIZED,
                                   pygame.WINDOWEXPOSED})

    EVENTS = BACKGROUND_EVENTS | FOREGROUND_EVENTS | {pygame.WINDOWFOCUSLOST, pygame.WINDOWFOCUSGAINED,
                                                       pygame.APP_LOWMEMORY, pygame.APP_TERMINATING}

    def translate(self, event: pygame.event.Event) -> LifecycleSignal | None:
        """The signal an event means, or ``None`` (not a lifecycle event, or a repeat)."""
        etype = event.type
        if etype in self.BACKGROUND_EVENTS:
            if self.background:
                return None
            self.background = True
            self.focused = False
            return LifecycleSignal.BACKGROUND
        if etype in self.FOREGROUND_EVENTS:
            if not self.background:
                return None
            self.background = False
            return LifecycleSignal.FOREGROUND
        if etype == pygame.WINDOWFOCUSLOST:
            if not self.focused:
                return None
            self.focused = False
            return LifecycleSignal.FOCUS_LOST
        if etype == pygame.WINDOWFOCUSGAINED:
            if self.focused:
                return None
            self.focused = True
            return LifecycleSignal.FOCUS_GAINED
        if etype == pygame.APP_LOWMEMORY:
            return LifecycleSignal.LOW_MEMORY
        if etype == pygame.APP_TERMINATING:
            return LifecycleSignal.TERMINATING
        return None


class Platform:
    """Everything shared game code needs to know about the system it runs on.

    Subclasses override the class attributes and the hooks. Nothing here opens
    a window or a device; :meth:`prepare` only sets SDL hints, which must
    happen before ``pygame.display.init()``.
    """

    name = "generic"
    is_mobile = False
    #: Keyboard shortcuts such as F11 make sense (hints on screen mention them).
    keyboard_shortcuts = True
    #: The OS has a system "back" control (Android's Back gesture or button).
    has_back_button = False
    display = DisplaySettings(windowed=True, resizable=True)
    audio = AudioSettings(buffer=1024)
    performance = PerformanceDefaults()
    #: Going to the background pauses the game, suspends audio and saves (phones: the OS may end a
    #: backgrounded app without warning). Desktops keep the older "minimised" behaviour.
    suspend_in_background = False
    #: Extra key bindings the player can't change, added to the configurable ones.
    fixed_bindings: Mapping[str, tuple[str, ...]] = {}

    def __init__(self, environ: Mapping[str, str] | None = None) -> None:
        self.environ: Mapping[str, str] = os.environ if environ is None else environ

    def __repr__(self) -> str:
        return f"<{type(self).__name__} {self.name}>"

    # Filesystem -------------------------------------------------------------------------------------
    def default_data_dir(self) -> Path:
        """Where config, logs and saves go by default (not created here)."""
        raise NotImplementedError

    def data_dir(self, override: str | os.PathLike[str] | None = None) -> Path:
        """The data directory, created if needed: ``override``, then ``$SBH_REMASTERED_DATA_DIR``, then the default."""
        from starbound_remastered.core.paths import ENV_DATA_DIR

        if override is not None:
            path = Path(override)
        elif self.environ.get(ENV_DATA_DIR):
            path = Path(self.environ[ENV_DATA_DIR])
        else:
            path = self.default_data_dir()
        path = path.expanduser()
        path.mkdir(parents=True, exist_ok=True)
        return path

    # SDL --------------------------------------------------------------------------------------------
    def sdl_hints(self) -> dict[str, str]:
        """SDL hints (as environment variables) to set before SDL starts."""
        return {}

    def prepare(self) -> None:
        """Apply :meth:`sdl_hints` without overriding values the user set themselves."""
        for key, value in self.sdl_hints().items():
            if key not in os.environ:
                os.environ[key] = value
        log.debug("Platform %s prepared", self.name)

    # Window -----------------------------------------------------------------------------------------
    def window_mode(self, fullscreen: bool, windowed_size: tuple[int, int]) -> tuple[tuple[int, int], int]:
        """``(size, flags)`` for ``pygame.display.set_mode`` given the player's choice."""
        if not self.display.windowed or fullscreen:
            return (0, 0), pygame.FULLSCREEN
        return windowed_size, (pygame.RESIZABLE if self.display.resizable else 0)

    def safe_margin(self) -> int:
        """Screen pixels to keep clear at the left and right edges (a camera notch), 0 if none."""
        return 0

    def leave_app(self) -> bool:
        """Send the app to the background (Back at the top level of a phone app). ``False``: not possible."""
        return False

    # Settings ---------------------------------------------------------------------------------------
    def apply_first_run_defaults(self, config) -> None:  # type: ignore[no-untyped-def]
        """Adjust a brand-new config to suit the platform (never called on a loaded one)."""
        perf = self.performance
        d = config.display
        d.fps_cap = perf.fps_cap
        d.background_fps = perf.background_fps
        d.quality = perf.quality
        if not self.display.windowed:
            d.fullscreen = True
