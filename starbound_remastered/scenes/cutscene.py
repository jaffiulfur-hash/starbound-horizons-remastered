"""Story cutscenes: in-engine camera shots of the player's ship and the story's target, with voiced lines.

A :class:`CutsceneScene` is pushed over the flight scene, which it freezes (only the top scene updates).
It draws the real 3D space view from its own cinematic cameras, one per :class:`~starbound_remastered.
content.story.Shot`:

* ``card``: a slow drift far out, darkened, under a chapter title card;
* ``wide``: a long establishing view that circles the ship;
* ``orbit``: a close sweep round the ship;
* ``chase``: low behind the ship, looking where it is heading;
* ``flyby``: the camera passes close along the hull;
* ``reveal``: from the ship's nose, swinging round to look past it towards the story's target;
* ``target``: over the ship's shoulder, at the target.

The voiced script starts with the first non-card shot. If the lines run longer than the shots, the last
shot holds (its motion keeps going) until they finish. Cinema bars, subtitles and a skip hint are drawn
on top. Any skip key ends the scene (a second press if the first only skipped a line).
"""

from __future__ import annotations

import math

import pygame
from pygame.math import Vector2

from starbound_remastered.content.story import Cutscene, Shot, character, cutscene_of, lines_of
from starbound_remastered.core.scene import INHERIT, Scene
from starbound_remastered.gfx.camera import look_view
from starbound_remastered.ui.canvas import Canvas
from starbound_remastered.ui.theme import PALETTE, UI
from starbound_remastered.ui.transmission import Dialogue

SKIP_ACTIONS = ("ui_back", "pause", "ui_confirm", "interact", "leap")
BARS = 0.13  # cinema bar height, fraction of the screen
FADE = 0.6  # fade in/out, seconds
FOV = 50.0


def smooth(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3 - 2 * t)


class CutsceneScene(Scene):
    def __init__(self, app, flight, cutscene_id: str, target: Vector2 | None = None) -> None:  # type: ignore[no-untyped-def]
        super().__init__(app)
        self.flight = flight
        self.cut: Cutscene = cutscene_of(cutscene_id)
        self.target = Vector2(target) if target is not None else None
        self.t = 0.0
        self.prev_t = 0.0
        self.dialogue: Dialogue | None = None
        self.ending = 0.0  # >0: fading out
        self.skip_presses = 0
        starts, at = [], 0.0
        for shot in self.cut.shots:
            starts.append(at)
            at += shot.seconds
        self.starts = starts
        self.total = at
        self.voice_at = next((s for s, shot in zip(starts, self.cut.shots) if shot.kind != "card"), 1.0)
        ship = flight.world.ship
        self.heading = Vector2(ship.heading)
        self.origin = Vector2(ship.pos)
        if self.target is not None and (self.target - self.origin).length_squared() > 1:
            self.toward = (self.target - self.origin).normalize()
        else:
            self.toward = Vector2(self.heading)
        if self.cut.script:
            for i in range(len(lines_of(self.cut.script))):
                app.audio.request_voice(f"voice:{self.cut.script}:{i}")

    @property
    def music(self) -> str | None:
        return self.cut.music if self.cut.music is not None else INHERIT

    # Flow ------------------------------------------------------------------------------------------------
    @property
    def finished(self) -> bool:
        shots_done = self.t >= self.total
        talk_done = not self.cut.script or (self.dialogue is not None and self.dialogue.done)
        return shots_done and talk_done

    def update(self, dt: float) -> None:
        self.prev_t = self.t
        self.t += dt
        # The world is paused under the cutscene, but its presentation keeps running: engine flicker, beacons,
        # station spin and shader time follow the flight scene's clock, which only the top scene advances (it
        # froze them all). A warp that ended as the cutscene began fades out rather than staying drawn.
        flight = self.flight
        if hasattr(flight, "time"):
            flight.time += dt
        if getattr(flight, "warp_level", 0.0) > 0.0 and not flight.world.warp.active:
            flight.warp_level = max(0.0, flight.warp_level - dt * 1.5)
        if self.cut.script and self.dialogue is None and self.t >= self.voice_at:
            self.dialogue = Dialogue(self.app.audio, self.cut.script)
        if self.dialogue is not None:
            self.dialogue.update(dt)
        if self.ending > 0:
            self.ending -= dt
            if self.ending <= 0:
                self._close()
        elif self.finished:
            self.ending = FADE

    def handle_action(self, action: str) -> None:
        if action not in SKIP_ACTIONS or self.ending > 0:
            return
        self.skip_presses += 1
        if action == "ui_confirm" and self.dialogue is not None and not self.dialogue.done and self.skip_presses < 3:
            self.dialogue.next()  # Enter skips a line; Esc (or a third press) skips the scene
            return
        if self.dialogue is not None:
            self.dialogue.stop()
        self.ending = FADE * 0.5

    def _close(self) -> None:
        if self.dialogue is not None:
            self.dialogue.stop()
        self.app.scenes.pop()
        on_end = getattr(self.flight, "cutscene_finished", None)
        if on_end is not None:
            on_end(self.cut)

    def on_exit(self) -> None:
        if self.dialogue is not None:
            self.dialogue.stop()

    # Cameras ---------------------------------------------------------------------------------------------
    def shot_at(self, t: float) -> tuple[Shot, float, float]:
        """The shot at time ``t``, how far through it (0-1, beyond 1 when the last shot holds) and its time."""
        index = 0
        for i, start in enumerate(self.starts):
            if t >= start:
                index = i
        shot = self.cut.shots[index]
        local = t - self.starts[index]
        return shot, local / shot.seconds, local

    def camera(self, shot: Shot, u: float) -> tuple[tuple[float, float, float], tuple[float, float, float], float]:
        """Eye, look-at point (ship-relative 3D: x, up, z = plane y) and field of view for a shot."""
        h, d = self.heading, self.toward
        hx, hz, dx, dz = h.x, h.y, d.x, d.y
        base = math.atan2(hz, hx)
        e = smooth(u) if u <= 1 else 1 + (u - 1) * 0.3
        kind = shot.kind
        if kind == "card":
            a = base + 2.4 + u * 0.25
            return (math.cos(a) * 260, 90 + u * 10, math.sin(a) * 260), (0, 0, 0), 55
        if kind == "wide":
            a = base + 2.2 + e * 0.9
            dist = 190 - 40 * e
            return (math.cos(a) * dist, 55 + 20 * e, math.sin(a) * dist), (0, 4, 0), 48
        if kind == "orbit":
            a = base + 0.7 + e * 1.9
            return (math.cos(a) * 52, 12 + 6 * math.sin(e * 3), math.sin(a) * 52), (0, 2, 0), FOV
        if kind == "chase":
            back, side = 38 - 8 * e, 9 * math.sin(e * 2.2)
            eye = (-hx * back - hz * side, 8 + 3 * e, -hz * back + hx * side)
            return eye, (hx * 40, 3, hz * 40), FOV + 6
        if kind == "flyby":
            s = -60 + 120 * e  # along the hull, nose to tail
            eye = (hx * s - hz * 16, 5, hz * s + hx * 16)
            return eye, (0, 1, 0), 58
        if kind == "reveal":
            start = (hx * 46, 6, hz * 46)  # in front of the nose, looking back at the ship
            end = (-dx * 36 - dz * 10, 12, -dz * 36 + dx * 10)  # behind it, looking at the target
            eye = tuple(a + (b - a) * e for a, b in zip(start, end))
            look = tuple(a + (b - a) * smooth((u - 0.25) / 0.75) for a, b in zip((0, 2, 0), (dx * 600, 0, dz * 600)))
            return eye, look, FOV  # type: ignore[return-value]
        # target: over the shoulder
        eye = (-dx * 30 + dz * (12 + 4 * e), 9, -dz * 30 - dx * (12 + 4 * e))
        return eye, (dx * 900, 10 - 10 * e, dz * 900), FOV - 6 * e

    # Drawing ---------------------------------------------------------------------------------------------
    def render(self, frame, alpha: float) -> None:  # type: ignore[no-untyped-def]
        from starbound_remastered.gfx.space import SpaceView

        t = self.prev_t + (self.t - self.prev_t) * alpha
        shot, u, local = self.shot_at(t)
        eye, look, fov = self.camera(shot, u)
        view = look_view(eye, look, fov, frame.size, (self.origin.x, self.origin.y))
        if frame.r is not None:
            space = getattr(self.flight, "_space_view", None)
            if space is None:
                space = self.flight._space_view = SpaceView()
            space.draw(frame.r, self.flight, view, 1.0)  # the world is paused: its last state, not between two
            # The cinematic camera's focus: the ship (at the origin), or what a shot looks out at.
            far = shot.kind in ("target",) or (shot.kind == "reveal" and u > 0.6)
            frame.window.cinema_shot(view, math.dist(eye, look) if far else math.dist(eye, (0.0, 1.0, 0.0)))
        self.draw_ui(frame.ui, t, shot, local)

    def draw_ui(self, c: Canvas, t: float, shot: Shot, local: float) -> None:
        w, h = c.size
        fade_in = smooth(t / FADE)
        fade_out = smooth(self.ending / FADE) if self.ending > 0 else 1.0
        # A card fades out at its end, unless it is the last shot holding while the voices finish: then it
        # stays up until the scene fades out.
        left = shot.seconds - local
        if shot is self.cut.shots[-1] and not self.finished and self.ending <= 0:
            left = max(left, 1.0)
        if shot.kind == "card":
            c.dim(int(150 * max(0.0, min(1.0, local / 0.5, left / 0.5 + 0.3))))
        bar = round(h * BARS * smooth(t / 0.8))
        c.fill_rect(pygame.Rect(0, 0, w, bar), (0, 0, 0), 255)
        c.fill_rect(pygame.Rect(0, h - bar, w, bar), (0, 0, 0), 255)
        if shot.kind == "card" and shot.caption:
            a = int(255 * max(0.0, min(1.0, local / 0.8, left / 0.6)))
            c.text(shot.caption.upper(), (w / 2, h / 2 - c.px(46)), 18, UI["accent"], "condensed", align="center",
                   alpha=a)
            c.text(shot.caption2, (w / 2, h / 2 - c.px(20)), 54, UI["text_bright"], "display", align="center",
                   shadow=True, alpha=a)
            lw = c.px(260) * smooth(local / 1.2)
            c.line((w / 2 - lw, h / 2 + c.px(50)), (w / 2 + lw, h / 2 + c.px(50)), UI["accent"], 1, alpha=a)
        self._subtitle(c, bar)
        if t > 1.0 and self.ending <= 0:
            cap = c.key_cap("Esc", (w - c.px(130), h - bar / 2 - c.px(12)), 14)
            c.text("skip", (cap.right + c.px(8), h - bar / 2 - c.px(10)), 15, UI["text_dim"], "medium", alpha=150)
        black = int(255 * (1 - min(fade_in, fade_out)))
        if black > 0:
            c.dim(black)

    def _subtitle(self, c: Canvas, bar: int) -> None:
        d = self.dialogue
        if d is None or d.line is None or d.length is None:
            return
        w, h = c.size
        speaker = character(d.line.speaker)
        a = int(255 * max(0.0, min(1.0, d.t / 0.25, (d.length + 0.4 - d.t) / 0.3)))
        if a <= 0:
            return
        width = min(c.px(900), w - c.px(120))
        lines = c.wrap(d.line.text, width, 22, "medium")
        y = h - bar - c.px(24) - len(lines) * c.px(30)
        if speaker.name:
            color = PALETTE.get(speaker.color, UI["accent"])
            c.text(speaker.name.upper(), (w / 2, y - c.px(26)), 15, color, "condensed", align="center", alpha=a)
        for i, text in enumerate(lines):
            c.text(text, (w / 2, y + i * c.px(30)), 22, UI["text_bright"], "medium", align="center", shadow=True,
                   alpha=a)
