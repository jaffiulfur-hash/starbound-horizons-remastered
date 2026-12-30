"""Application lifecycle and the main loop of the remastered edition.

Loop (one iteration per rendered frame)::

    frame limiter (sleeps; never busy-waits)
    OS events -> actions / mouse -> top scene
    N fixed 60 Hz simulation steps (accumulator, bounded catch-up)
    deferred scene transitions
    render: 3D into the HDR target, interface onto the canvas, post-process, present

While minimised nothing is drawn and the loop throttles to ``background_fps``.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pygame

from starbound_remastered import GAME_TITLE, __version__
from starbound_remastered.audio.manager import AudioManager
from starbound_remastered.core import devtools, gpu
from starbound_remastered.net.updates import Updater
from starbound_remastered.core.config import Config, config_path, save_config
from starbound_remastered.core.input import InputMap, InputState
from starbound_remastered.core.saves import SaveManager
from starbound_remastered.core.scene import Scene, SceneManager
from starbound_remastered.core.timestep import FixedTimestep
from starbound_remastered.gfx.window import GLWindow
from starbound_remastered.platform import Lifecycle, LifecycleSignal, Platform
from starbound_remastered.platform import current as current_platform
from starbound_remastered.ui.canvas import Canvas
from starbound_remastered.ui.theme import UI
from starbound_remastered.core import pointer

log = logging.getLogger(__name__)

SIM_HZ = 60
UI_SOUNDS = {"ui_up": "ui_move", "ui_down": "ui_move", "ui_left": "ui_move", "ui_right": "ui_move",
             "ui_confirm": "ui_select", "ui_back": "ui_back"}
MOUSE_EVENTS = frozenset({pygame.MOUSEMOTION, pygame.MOUSEBUTTONDOWN, pygame.MOUSEBUTTONUP, pygame.MOUSEWHEEL})


@dataclass
class FrameStats:
    fps: float = 0.0
    frame_ms: float = 0.0
    update_ms: float = 0.0
    render_ms: float = 0.0
    ui_ms: float = 0.0
    post_ms: float = 0.0
    steps_last_frame: int = 0
    frames: int = 0
    _samples: list[float] = field(default_factory=list, repr=False)

    def record(self, frame_seconds: float) -> None:
        self._samples.append(frame_seconds)
        if len(self._samples) > 60:
            self._samples.pop(0)
        avg = sum(self._samples) / len(self._samples)
        self.frame_ms = avg * 1000
        self.fps = 1.0 / avg if avg > 0 else 0.0


@dataclass
class Frame:
    """What a scene's ``render`` gets: the 3D renderer (``None`` when headless), the canvas, the window."""

    r: Any
    ui: Canvas
    window: GLWindow
    time: float

    @property
    def size(self) -> tuple[int, int]:
        return self.window.size


class App:
    def __init__(self, config: Config, data_dir: Path, seed: int | None = None, save_config_on_exit: bool = True,
                 sound: bool = True, platform: Platform | None = None, headless: bool = False,
                 legacy_dir: Path | None = None, dev: bool = False) -> None:
        self.platform = platform if platform is not None else current_platform()
        self.lifecycle = Lifecycle()
        self.config = config
        self.data_dir = data_dir
        self.legacy_dir = legacy_dir
        self.start_seed = seed
        self.save_config_on_exit = save_config_on_exit
        self.headless = headless
        self.running = False
        self.minimized = False
        self.focused = True
        self.show_debug = config.display.show_fps
        #: Developer tools (``--dev`` or ``SBH_DEV=1``): ``None`` in a normal run (core/devtools.py).
        self.dev: devtools.DevTools | None = devtools.DevTools() if dev or devtools.enabled_by_environment() else None
        self.timestep = FixedTimestep(step=1.0 / SIM_HZ)
        self.scenes = SceneManager()
        self.input_map: InputMap | None = None
        self.input: InputState | None = None
        self.window: GLWindow | None = None
        self.canvas: Canvas | None = None
        self.stats = FrameStats()
        self.gpu_notice = ""  # shown on the title screen: the game runs on the slower of two GPUs
        self.audio = AudioManager(config.audio, data_dir / "cache" / "audio", enabled=sound,
                                  threaded=self.platform.audio.threaded_render, buffer=self.platform.audio.buffer)
        self.saves = SaveManager(data_dir / "saves")
        self.net = None  # the multiplayer Session while connected (net.session), else None
        self.updates = Updater(data_dir / "updates", __version__)
        self.time = 0.0
        self.touch_active = False  # the shared rules check this; there are no touch controls here
        self._clock: pygame.time.Clock | None = None
        self._initialized = False
        self._discard_elapsed = False

    # Lifecycle ------------------------------------------------------------------------------------------
    @property
    def renderer(self) -> Any:
        return self.window.renderer if self.window is not None else None

    def init(self) -> None:
        log.info("Starting %s %s (pygame %s, SDL %s)", GAME_TITLE, __version__, pygame.version.ver,
                 ".".join(map(str, pygame.get_sdl_version())))
        self.platform.prepare()
        pygame.display.init()
        pygame.font.init()
        self.window = GLWindow(self.config.display, f"{GAME_TITLE}", headless=self.headless)
        self.window.open()
        if self.window.ctx is not None:
            from starbound_remastered.gfx import texpack
            from starbound_remastered.gfx.renderer import Renderer

            texpack.set_data_dir(self.data_dir)

            self.window.renderer = Renderer(self.window.ctx, self.config.display)
            self._check_gpu(self.window.renderer.gpu)
        self.canvas = Canvas(self.window.ui_surface, self.config.display.ui_scale)
        pygame.key.set_repeat(0)
        self.input_map = InputMap(self.config.controls.bindings, fixed=self.platform.fixed_bindings)
        self.input = InputState(self.input_map)
        self.audio.init()
        self._clock = pygame.time.Clock()
        self._initialized = True
        if self.config.network.update_link and not self.headless:
            self.updates.check(self.config.network.update_link)

    def _check_gpu(self, used: gpu.Gpu) -> None:
        """Log the graphics card, and keep a notice for the title screen when the PC has a faster one."""
        log.info("Graphics card: %s%s", used.summary(), " (ray-tracing cores)" if used.rtx else "")
        better = gpu.better_adapter(used, gpu.windows_adapters())
        if better is not None:
            self.gpu_notice = gpu.WINDOWS_GPU_HELP.format(used=used.name, better=better.name)
            log.warning("%s", self.gpu_notice)

    def start(self, scene: Scene) -> None:
        self.scenes.push(scene)
        self.scenes.apply_pending()

    def quit(self) -> None:
        log.info("Quit requested")
        self.running = False

    def shutdown(self) -> None:
        if not self._initialized:
            return
        self._initialized = False
        try:
            self.scenes.clear()
            self.scenes.apply_pending()
        except Exception:  # noqa: BLE001
            log.exception("Error while closing scenes")
        self.disconnect()
        if self.save_config_on_exit:
            self.save_config()
        try:
            self.audio.shutdown()
        except Exception:  # noqa: BLE001
            log.exception("Error while stopping audio")
        if self.window is not None:
            try:
                self.window.release()
            except Exception:  # noqa: BLE001
                log.exception("Error while releasing graphics")
        pygame.quit()
        log.info("Shutdown complete")

    def disconnect(self, reason: str = "") -> None:
        """Leave the multiplayer server (queued saves are sent first)."""
        net, self.net = self.net, None
        if net is not None:
            try:
                net.close(reason)
            except Exception:  # noqa: BLE001
                log.exception("Error while disconnecting")
            log.info("Left server %s", net.address)

    def save_config(self) -> bool:
        return save_config(self.config, config_path(self.data_dir))

    def apply_bindings(self) -> None:
        assert self.input_map is not None and self.input is not None
        self.input_map.set_bindings(self.config.controls.bindings)
        self.input.reset()

    def graphics_changed(self) -> None:
        """Settings changed MSAA, render scale, vsync or the UI scale."""
        if self.window is not None:
            self.window.settings_changed()
        if self.canvas is not None and self.window is not None:
            self.canvas.bind(self.window.ui_surface, self.config.display.ui_scale)

    # Loop --------------------------------------------------------------------------------------------------
    def frame_cap(self) -> int:
        cap = self.config.display.fps_cap
        if self.minimized:
            return min(self.config.display.background_fps, cap)
        if not self.focused:
            return min(30, cap)
        return cap

    def run(self, max_frames: int | None = None) -> None:
        if not self._initialized:
            self.init()
        assert self._clock is not None
        self.running = True
        self._clock.tick()
        try:
            while self.running:
                elapsed_ms = self._clock.tick(self.frame_cap())
                self.frame(elapsed_ms / 1000.0)
                if max_frames is not None and self.stats.frames >= max_frames:
                    log.info("Reached frame limit (%d)", max_frames)
                    self.running = False
        except KeyboardInterrupt:
            log.info("Interrupted")
        finally:
            self.shutdown()

    def frame(self, frame_seconds: float) -> None:
        assert self.window is not None and self.canvas is not None
        if self._discard_elapsed:
            self._discard_elapsed = False
            frame_seconds = min(frame_seconds, self.timestep.step)
        self.stats.record(frame_seconds)
        if self.dev is not None:
            self.dev.record(frame_seconds, sample_memory=self.show_debug)
        self.stats.frames += 1
        self.process_events()
        # Scene changes asked for by input happen before any update: a scene that asked to close is never
        # updated again (it could ask a second time, and the stack would pop the scene below it).
        if self.scenes.has_pending:
            self.scenes.apply_pending()
        if self.net is not None:
            self.net.tick()  # every frame, whichever scene is showing: keeps the connection alive
        t0 = time.perf_counter()
        steps = self.timestep.advance(frame_seconds) if self.dev is None else self.dev.steps(self.timestep, frame_seconds)
        for _ in range(steps):
            self.scenes.update(self.timestep.step)
            self.time += self.timestep.step
            if self.scenes.has_pending:
                self.scenes.apply_pending()
        self.scenes.apply_pending()
        self.audio.set_music(self.scenes.music(), getattr(self.scenes.top, "music_crossfade", None))
        top = self.scenes.top
        if top is not None:
            top.sound_frame(self.audio)
        self.audio.update(frame_seconds)
        self.stats.steps_last_frame = steps
        t1 = time.perf_counter()
        self.stats.update_ms = (t1 - t0) * 1000
        if not self.scenes.stack:
            self.running = False
            return
        if self.minimized:
            return
        window = self.window
        window.begin_frame()
        self.canvas.bind(window.ui_surface)
        frame = Frame(window.renderer, self.canvas, window, self.time)
        self.scenes.render(frame, self.timestep.alpha)
        if self.show_debug:
            self._draw_diagnostics()
        t2 = time.perf_counter()
        window.end_frame()
        t3 = time.perf_counter()
        window.present()
        t4 = time.perf_counter()
        self.stats.render_ms = (t2 - t1) * 1000
        self.stats.post_ms = (t3 - t2) * 1000
        self.stats.ui_ms = (t4 - t3) * 1000

    def process_events(self) -> None:
        for event in pygame.event.get():
            self.handle_event(event)

    def handle_event(self, event: pygame.event.Event) -> None:
        assert self.input is not None and self.window is not None
        etype = event.type
        if etype == pygame.QUIT:
            for scene in reversed(self.scenes.stack):
                try:
                    scene.on_quit()
                except Exception:  # noqa: BLE001
                    log.exception("Error while closing %s", type(scene).__name__)
            self.quit()
            return
        if etype in (pygame.VIDEORESIZE, pygame.WINDOWSIZECHANGED):
            self.window.handle_resize()
            return
        if etype in Lifecycle.EVENTS:
            signal = self.lifecycle.translate(event)
            if signal is not None:
                self.handle_lifecycle(signal)
            return
        if etype in MOUSE_EVENTS:
            pointer.map_event(event)  # screen pixels to game pixels (fullscreen at a lower resolution)
            self.scenes.handle_mouse(event)
            return
        if etype == pygame.TEXTINPUT:
            self.scenes.handle_event(event)  # typed text, for text boxes (login, chat)
            return
        if etype not in (pygame.KEYDOWN, pygame.KEYUP):
            return
        if etype == pygame.KEYDOWN and self.dev is not None and self.dev.handle_key(event.key):
            log.info("Developer tools: simulation %s", "paused" if self.dev.paused else "running")
            return
        if etype == pygame.KEYDOWN and self.scenes.handle_event(event):
            return
        for action in sorted(self.input.process_event(event)):
            self.play_ui_sound(action)
            if action == "toggle_fullscreen":
                self.window.toggle_fullscreen()
            elif action == "toggle_debug":
                self.show_debug = not self.show_debug
            else:
                self.scenes.handle_action(action)
            if self.scenes.has_pending:
                break

    def play_ui_sound(self, action: str) -> None:
        top = self.scenes.top
        if top is not None and top.ui_sounds and action in UI_SOUNDS:
            self.audio.play(UI_SOUNDS[action])

    def handle_lifecycle(self, signal: LifecycleSignal) -> None:
        log.info("Lifecycle: %s", signal.value)
        if signal is LifecycleSignal.BACKGROUND:
            self.minimized = True
            self._lose_focus()
        elif signal is LifecycleSignal.FOREGROUND:
            self.minimized = False
            if self.input is not None:
                self.input.reset()
            self.timestep.reset()
            self._discard_elapsed = True
            if self.window is not None:
                self.window.handle_resize()
        elif signal is LifecycleSignal.FOCUS_LOST:
            self._lose_focus()
        elif signal is LifecycleSignal.FOCUS_GAINED:
            self.focused = True
        elif signal is LifecycleSignal.TERMINATING:
            for scene in reversed(self.scenes.stack):
                try:
                    scene.on_quit()
                except Exception:  # noqa: BLE001
                    log.exception("Error while closing %s", type(scene).__name__)
            self.quit()

    @property
    def pause_on_focus_loss(self) -> bool:
        return self.config.gameplay.pause_on_focus_loss

    def _lose_focus(self) -> None:
        assert self.input is not None
        was_focused, self.focused = self.focused, False
        self.input.reset()
        if was_focused:
            self.scenes.focus_lost()

    def leave(self) -> None:
        self.quit()

    # Diagnostics -------------------------------------------------------------------------------------------
    def _draw_diagnostics(self) -> None:
        c = self.canvas
        assert c is not None and self.window is not None
        s = self.stats
        r = self.window.renderer
        lines = [f"{s.fps:5.1f} FPS   {s.frame_ms:5.2f} ms",
                 f"update {s.update_ms:4.1f}   scene {s.render_ms:4.1f}   post+ui {s.post_ms:4.1f}   flip {s.ui_ms:4.1f} ms",
                 f"steps {s.steps_last_frame}   draws {getattr(r, 'draw_calls', 0)}   tris {getattr(r, 'triangles', 0)}",
                 f"3D {self.window.render_size[0]}x{self.window.render_size[1]}   MSAA {self.config.display.msaa}x   "
                 f"game {self.window.size[0]}x{self.window.size[1]}   "
                 f"screen {self.window.screen_size[0]}x{self.window.screen_size[1]}",
                 f"GPU {self.window.gpu_frame_ms:4.1f} ms   UI rows sent {self.window.ui_upload_rows}",
                 r.gpu.summary() if r is not None else "headless"]
        top = self.scenes.top
        extra = top.diagnostics() if top is not None and hasattr(top, "diagnostics") else []
        if self.dev is not None:
            extra = [*extra, *self.dev.lines()]
        x, y = c.px(16), c.height - c.px(16) - c.px(22) * (len(lines) + len(extra))
        panel = pygame.Rect(x - c.px(8), y - c.px(8), c.px(640), c.px(22) * (len(lines) + len(extra)) + c.px(16))
        c.fill_rect(panel, (0, 0, 0), 150, radius=6)
        for i, line in enumerate(lines + list(extra)):
            c.text(line, (x, y + i * c.px(22)), 15, UI["good"] if i == 0 else UI["text"], "condensed")
        if self.dev is not None:
            graph = pygame.Rect(panel.left, panel.top - c.px(8) - c.px(96), panel.width, c.px(96))
            self.dev.draw_graph(c, graph, UI["good"], UI["warning"], UI["danger"], UI["text"])
