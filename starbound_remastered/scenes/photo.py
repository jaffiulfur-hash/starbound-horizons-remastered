"""Photo mode: the flight stands still while a free camera goes round the ship, and pictures are saved as PNG files.

The flight scene below draws the 3D scene, through this scene's camera (:meth:`PhotoScene.view`) and without its HUD."""

from __future__ import annotations

import logging
import math
import os
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable

import pygame

from starbound_remastered.core.scene import Scene
from starbound_remastered.gfx import mathx
from starbound_remastered.gfx.camera import NEAR, FrameView, depth_far
from starbound_remastered.scenes.common import footer_hint
from starbound_remastered.ui.canvas import Canvas
from starbound_remastered.ui.theme import UI

log = logging.getLogger(__name__)

DISTANCE = (12.0, 900.0)  # m from the ship
FOV = (12.0, 100.0)
EXPOSURE = (-3.0, 3.0)
PITCH = 1.5
Vec = tuple[float, float, float]


def _mix(*parts: tuple[float, Vec]) -> Vec:
    return tuple(sum(k * v[i] for k, v in parts) for i in range(3))  # type: ignore[return-value]


def _dot(a: Vec, b: Vec) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a: Vec, b: Vec) -> Vec:
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


class PhotoScene(Scene):
    overlay = True

    def __init__(self, app, game, up: Vec | None = None, pivot: Vec | None = None, above: bool = False,
                 follow: Callable[[FrameView, float], Vec] | None = None) -> None:  # type: ignore[no-untyped-def]
        """``up``: which way is up (the flight's own view's by default). ``pivot``: what the camera goes round,
        relative to the view's origin; by default a point ahead of the camera. ``above``: stay above it (landed).
        ``follow``: where the ship is drawn in a view: at orbital speed that moves far between two instants."""
        super().__init__(app)
        self.game = game
        self.above = above
        self.follow = follow
        base = game.view
        self.up = mathx.normalize(up or base.up)
        self.pivot = pivot or _mix((1.0, base.eye), (4.0, base.forward))
        out = _mix((1.0, base.eye), (-1.0, self.pivot))
        self._start_distance = max(DISTANCE[0] if pivot else 1.5, math.sqrt(_dot(out, out)))
        level = _mix((1.0, base.forward), (-_dot(base.forward, self.up), self.up))
        if _dot(level, level) < 1e-6:
            level = _mix((1.0, base.up), (-_dot(base.up, self.up), self.up))
        self.ahead = mathx.normalize(level)
        self.side = _cross(self.ahead, self.up)
        rise = _dot(out, self.up) / max(1e-6, math.sqrt(_dot(out, out)))
        self._start_pitch = math.asin(max(-1.0, min(1.0, rise)))
        self._start_fov = math.degrees(base.fov)
        self.reset()
        self.hidden = False
        self.focus = False
        self.bars = False
        self.shoot = False
        self.pending: Path | None = None  # saved at the end of the last frame
        self.last: Path | None = None
        self.message, self.message_left = "", 0.0
        self.flash = 0.0
        self._drag = 0

    def reset(self) -> None:
        self.yaw, self.pitch, self.roll = 0.0, self._start_pitch, 0.0
        self.distance, self.fov, self.exposure = self._start_distance, self._start_fov, 0.0
        self.pan = [0.0, 0.0]  # how far the ship is from the picture's middle, in half heights
        self._limit()

    def on_enter(self) -> None:
        self.game.photo = self

    def on_exit(self) -> None:
        self.game.photo = None
        if self.app.window is not None:
            self.app.window.exposure = 1.0

    def _limit(self) -> None:
        near = min(DISTANCE[0], self._start_distance)
        self.pitch = max(0.03 if self.above else -PITCH, min(PITCH, self.pitch))
        self.distance = max(near, min(DISTANCE[1], self.distance))
        self.fov = max(FOV[0], min(FOV[1], self.fov))
        self.exposure = max(EXPOSURE[0], min(EXPOSURE[1], self.exposure))
        self.pan = [max(-1.5, min(1.5, p)) for p in self.pan]

    # The camera -----------------------------------------------------------------------------------------------
    def view(self, base: FrameView, alpha: float = 1.0) -> FrameView:
        if self.follow is not None:
            self.pivot = self.follow(base, alpha)
        cy, sy, cp, sp = math.cos(self.yaw), math.sin(self.yaw), math.cos(self.pitch), math.sin(self.pitch)
        back = _mix((-cy * cp, self.ahead), (-sy * cp, self.side), (sp, self.up))
        eye = _mix((1.0, self.pivot), (self.distance, back))
        forward = _mix((-1.0, back))
        right = mathx.normalize(_cross(forward, self.up))
        up = _cross(right, forward)
        half = math.tan(math.radians(self.fov) / 2)
        aim = mathx.normalize(_mix((1.0, forward), (-self.pan[0] * half, right), (-self.pan[1] * half, up)))
        right = mathx.normalize(_cross(aim, self.up))
        up = _cross(right, aim)
        cr, sr = math.cos(self.roll), math.sin(self.roll)
        up = _mix((cr, up), (sr, right))
        fov = math.radians(self.fov)
        view = mathx.look_at(eye, _mix((1.0, eye), (1.0, aim)), up)
        far = depth_far()
        proj = mathx.perspective(fov, base.size[0] / max(1, base.size[1]), NEAR, far)
        return replace(base, eye=eye, view=view, proj=proj, view_proj=mathx.mul(proj, view),
                       right=(view[0], view[4], view[8]), up=(view[1], view[5], view[9]),
                       forward=(-view[2], -view[6], -view[10]), fov=fov, near=NEAR, far=far)

    # Input ------------------------------------------------------------------------------------------------------
    def handle_action(self, action: str) -> None:
        if action in ("ui_back", "photo", "pause"):
            self.app.scenes.pop()
        elif action == "ui_confirm":
            self.shoot = True

    def handle_event(self, event: pygame.event.Event) -> bool:
        if event.type != pygame.KEYDOWN:
            return False
        if event.key == pygame.K_h:
            self.hidden = not self.hidden
        elif event.key == pygame.K_f:
            self.focus = not self.focus
        elif event.key == pygame.K_b:
            self.bars = not self.bars
        elif event.key == pygame.K_r:
            self.reset()
        elif event.key == pygame.K_o:
            self.open_folder()
        else:
            return False
        return True

    def handle_mouse(self, event: pygame.event.Event) -> bool:
        if event.type == pygame.MOUSEWHEEL:
            self.distance *= 0.88 if event.y > 0 else 1.14
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button in (1, 2, 3):
            self._drag = event.button
        elif event.type == pygame.MOUSEBUTTONUP:
            self._drag = 0
        elif event.type == pygame.MOUSEMOTION and self._drag:
            dx, dy = event.rel
            if self._drag == 1:
                self.yaw -= dx * 0.005
                self.pitch += dy * 0.005
            else:
                self.pan[0] += dx * 0.003
                self.pan[1] -= dy * 0.003
        else:
            return False
        self._limit()
        return True

    def update(self, dt: float) -> None:
        self.message_left = max(0.0, self.message_left - dt)
        self.flash = max(0.0, self.flash - dt * 4.0)
        keys = pygame.key.get_pressed()

        def axis(plus: tuple[int, ...], minus: tuple[int, ...]) -> float:
            return float(any(keys[k] for k in plus)) - float(any(keys[k] for k in minus))

        self.yaw += axis((pygame.K_d, pygame.K_RIGHT), (pygame.K_a, pygame.K_LEFT)) * dt * 1.1
        self.pitch += axis((pygame.K_w, pygame.K_UP), (pygame.K_s, pygame.K_DOWN)) * dt * 0.8
        self.roll += axis((pygame.K_e,), (pygame.K_q,)) * dt * 0.8
        self.fov *= math.exp(axis((pygame.K_x,), (pygame.K_z,)) * dt * 0.9)
        self.exposure += axis((pygame.K_v,), (pygame.K_c,)) * dt * 1.2
        self._limit()

    # Pictures ---------------------------------------------------------------------------------------------------
    @property
    def folder(self) -> Path:
        return self.app.data_dir / "photos"

    def _new_file(self) -> Path | None:
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
        except OSError:
            log.exception("No folder for photos")
            return None
        name = time.strftime("%Y-%m-%d_%H-%M-%S")
        for n in range(1, 100):
            path = self.folder / (f"{name}.png" if n == 1 else f"{name}_{n}.png")
            if not path.exists():
                return path
        return None

    def open_folder(self) -> None:
        if sys.platform == "win32" and self.folder.is_dir():
            try:
                os.startfile(self.folder)  # type: ignore[attr-defined]
                return
            except OSError:
                log.exception("Can't open the photo folder")
        self.message, self.message_left = f"Photos are in {self.folder}", 6.0

    def render(self, frame: Any, alpha: float) -> None:
        w = frame.window
        w.exposure = 2.0 ** self.exposure
        w.letterbox = self.bars
        if self.focus and frame.r is not None:
            w.cinema_shot(self.game.view, self.distance)
        if self.pending is not None:
            saved = self.pending.exists()
            if saved:
                self.last = self.pending
            self.message = f"Saved {self.pending.name}" if saved else "The photo could not be saved"
            self.message_left, self.pending = 4.0, None
        if self.shoot:
            self.shoot = False
            path = self._new_file()
            if path is None:
                self.message, self.message_left = "The photo could not be saved", 4.0
            else:
                w.capture_next = path  # this frame, which has no interface on it
                self.pending, self.flash = path, 1.0
                self.app.audio.play("ui_select")
                return
        c: Canvas = frame.ui
        if self.flash > 0:
            c.fill_rect(pygame.Rect(0, 0, c.width, c.height), (255, 255, 255), int(120 * self.flash))
        if self.message_left > 0:
            c.text(self.message, (c.width // 2, c.px(60)), 20, UI["good"], "medium", align="center", shadow=True)
        if self.hidden:
            return
        c.text("PHOTO MODE", (c.px(56), c.px(44)), 30, UI["text_bright"], "display", shadow=True)
        state = (f"Lens {self.fov:.0f}°   ·   Exposure {self.exposure:+.1f}   ·   Focus {'ship' if self.focus else 'everything'}"
                 f"   ·   Bars {'on' if self.bars else 'off'}")
        c.text(state, (c.px(56), c.px(88)), 17, UI["text"], "medium", shadow=True)
        footer_hint(c, [("Drag", "turn"), ("Right drag", "move"), ("Wheel", "distance"), ("Q E", "tilt"), ("Z X", "lens"),
                        ("C V", "exposure"), ("F", "focus"), ("B", "bars"), ("R", "reset"), ("H", "hide this")],
                    c.height - c.px(84))
        footer_hint(c, [("Space", "take the photo"), ("O", "photo folder"), ("Esc", "back to the flight")])
