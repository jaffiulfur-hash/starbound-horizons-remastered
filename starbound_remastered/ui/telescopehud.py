"""The telescope's overlay (``sim.telescope``): the reticle, the SIMULATED IMAGE label with the
magnification, field and exposure, what is identified at the centre, tracking, a pulsar's folded light curve,
and the controls."""

from __future__ import annotations

from typing import Any

import pygame

from starbound_remastered.gfx.camera import FrameView
from starbound_remastered.sim import telescope as tsim
from starbound_remastered.ui.canvas import Canvas
from starbound_remastered.ui.hud import key_for
from starbound_remastered.ui.theme import PALETTE, UI


def draw_telescope(c: Canvas, scene: Any, view: FrameView) -> None:
    from starbound_remastered.scenes.solflight import _field

    tel = scene.telescope
    w, h = c.width, c.height
    cx, cy = w / 2, h / 2
    colour = PALETTE["sky"]
    # The reticle: a ring with ticks, open at the centre.
    r = c.px(34)
    c.circle((cx, cy), r, colour, width=max(1, c.px(1)), alpha=170)
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        c.line((cx + dx * r * 0.45, cy + dy * r * 0.45), (cx + dx * r * 1.6, cy + dy * r * 1.6), colour, 1)
    # The label: always on, so no picture from here passes for a real one.
    m = c.px(28)
    c.text("TELESCOPE · SIMULATED IMAGE", (m, m), 18, UI["text_bright"], "display", shadow=True)
    c.text(f"MAGNIFICATION {tel.magnification:,}x · FIELD {_field(tel.fov_degrees)} · "
           + (f"LONG EXPOSURE x{tel.exposure:,} THE EYE, SKY BACKGROUND SUBTRACTED" if tel.exposure > 1
              else "EXPOSURE: THE EYE'S"),
           (m, m + c.px(26)), 13, UI["text"], "medium",
           shadow=True)
    px_arcsec = tel.fov_degrees * 3600.0 / max(1, view.size[1])
    limit = tsim.diffraction_limit_arcsec()
    note = f'{px_arcsec:,.2f}"/PIXEL · 0.5 M APERTURE, {limit:.2f}" DIFFRACTION LIMIT'
    c.text(note, (m, m + c.px(46)), 11, UI["text_dim"], "condensed", shadow=True)
    if tel.tracking:
        c.text("TRACKING", (m, m + c.px(66)), 13, UI["good"], "bold", shadow=True)
    # What is centred.
    found = tel.identified
    if found is not None:
        pw = c.px(400)
        rows = found.rows[:8]
        ph = c.px(54) + len(rows) * c.px(19)
        rect = pygame.Rect(w - m - pw, m, pw, ph)
        c.panel(rect, alpha=170)
        x, right = rect.x + c.px(18), rect.right - c.px(18)
        c.text(found.name.upper(), (x, rect.y + c.px(12)), 17, UI["title"], "display", max_width=pw - c.px(36))
        logged = found.key in tel.logged
        sub = "IN THE JOURNAL" if logged else ("HOLD TO LOG" if found.log else "")
        if sub:
            c.text(sub, (right, rect.y + c.px(16)), 11, UI["good"] if logged else UI["text_dim"], "condensed",
                   align="right")
        y = rect.y + c.px(40)
        for label, value in rows:
            c.text(str(label), (x, y), 12, UI["text_dim"], "condensed")
            c.text(str(value), (right, y), 12, UI["text"], "medium", align="right", max_width=pw - c.px(170))
            y += c.px(19)
        _light_curve(c, tel, found, pygame.Rect(rect.x, rect.bottom + c.px(10), pw, c.px(110)))
    # Controls.
    from starbound_remastered.scenes.common import footer_hint

    app = scene.app
    footer_hint(c, [(f"{key_for(app, 'rotate_left')} {key_for(app, 'rotate_right')} "
                     f"{key_for(app, 'pitch_up')} {key_for(app, 'pitch_down')}", "Slew"),
                    (f"{key_for(app, 'time_warp_down')} {key_for(app, 'time_warp_up')}", "Zoom"),
                    (f"{key_for(app, 'roll_left')} {key_for(app, 'roll_right')}", "Exposure"),
                    (key_for(app, "hold_mode"), "Track"), (key_for(app, "target_next"), "Catalogue"),
                    (key_for(app, "camera_view"), "Save image"), (key_for(app, "telescope"), "Close")])


def _light_curve(c: Canvas, tel: Any, found: Any, rect: pygame.Rect) -> None:
    """A pulsar's light folded on its rotation period (the timing the photometer does)."""
    from starbound_remastered.sim.sol.bodies import BY_ID

    if found.kind != "body" or BY_ID[found.key].kind != "neutron star":
        return
    curve = tel.curve()
    if not any(curve):
        return
    c.panel(rect, alpha=160)
    c.text("PULSE PROFILE · FOLDED ON 89.33 MS (SIMULATED PHOTOMETRY)", (rect.x + c.px(12), rect.y + c.px(8)), 11,
           UI["text_dim"], "condensed")
    top = max(curve) or 1.0
    x0, y0 = rect.x + c.px(12), rect.bottom - c.px(12)
    span_w, span_h = rect.width - c.px(24), rect.height - c.px(40)
    pts = []
    for i, v in enumerate(curve):
        if v <= 0:
            continue
        pts.append((x0 + span_w * (i + 0.5) / len(curve), y0 - span_h * v / top))
    for a, b in zip(pts, pts[1:]):
        c.line(a, b, PALETTE["sky"], 2)
    filled = sum(1 for v in curve if v > 0)
    c.text(f"{filled}/{len(curve)} PHASE BINS", (rect.right - c.px(12), rect.y + c.px(8)), 11, UI["text_dim"],
           "condensed", align="right")
