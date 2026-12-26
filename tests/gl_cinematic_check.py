"""GPU checks of the cinematic style, run in a subprocess by ``test_gl_cinematic.py`` (it needs a display).

Prints one JSON object with the measurements; the test asserts on them. The window draws below the screen's
resolution (render scale 0.75), so the finished image sits in a texture (``Targets.ldr``) that can be read back.
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np


def _ldr(w) -> np.ndarray:  # type: ignore[no-untyped-def]
    t = w.targets
    data = np.frombuffer(t.ldr.read(), dtype=np.uint8).reshape(t.size[1], t.size[0], 4)
    return data[::-1, :, :3].astype(np.float64)  # top row first


def _hdr(tex) -> np.ndarray:  # type: ignore[no-untyped-def]
    comps = tex.components
    data = np.frombuffer(tex.read(), dtype=np.float16).astype(np.float64)
    return data.reshape(tex.size[1], tex.size[0], comps)[::-1, :, :3]


def main() -> None:
    from starbound_remastered import smoke
    from starbound_remastered.gfx import mathx, meshes
    from starbound_remastered.gfx.camera import look_view
    from starbound_remastered.gfx.renderer import sky_layout
    from starbound_remastered.gfx.window import CINE_APERTURE

    out: dict = {}
    size = (1280, 720)
    app = smoke._make_app(Path(tempfile.mkdtemp()) / "data", size,
                          {"msaa": 4, "render_scale": 0.75, "fov": 60.0, "visual_style": "cinematic",
                           "film_grain": False})
    w = app.window
    r = w.renderer
    cfg = app.config.display
    rsize = w.targets.size

    def frame(eye, target, *, star=None, ship_at=None, shot_focus=None, letterbox=False):  # type: ignore[no-untyped-def]
        view = look_view(eye, target, 60.0, rsize, near=1.0, far=1e6)
        w.begin_frame()
        r.begin(view, 0.0, ((0.0, 1.0, 0.0), (3.0, 3.0, 3.0)))
        r.sky(view, 17, ("indigo", "nebula_pink"), 1.0)
        if star is not None:
            r.star(star, 400.0, "gold", "amber", 3)
        if ship_at is not None:
            mesh = r.model_mesh("ship", meshes.player_ship)
            for p in ship_at:
                r.model(mesh, mathx.model(*p))
        r.finish()
        if shot_focus is not None:
            w.cinema_shot(view, shot_focus)
        w.letterbox = letterbox
        w.end_frame()
        return view

    # 1. Light shafts: a star on screen casts them; one behind the camera does not.
    frame((0, 0, 0), (0, 0, -1), star=(1500.0, 600.0, -9000.0))
    out["star_lights"] = len(r.lights)
    out["shafts_on"] = w.shafts_strength
    out["shafts_energy"] = float(_hdr(w.targets.shafts).mean())
    frame((0, 0, 0), (0, 0, -1), star=(1500.0, 600.0, 9000.0))
    out["shafts_behind"] = w.shafts_strength

    # 2. The depth copy reads true distances: ships at 40 m and 400 m on the axis.
    frame((0, 0, 0), (0, 0, -1), ship_at=[(0.0, 0.0, -40.0)], shot_focus=40.0)
    t = w.targets
    assert t.depth_copy is not None
    d = t.depth_copy.read()
    centre = float(d.max())  # the nearest point of the ship
    from starbound_remastered.gfx import depth as depth_mod

    if depth_mod.reversed_z(w.ctx):
        out["centre_distance"] = 1.0 / centre if centre > 0 else math.inf  # near = 1
    else:
        z = centre * 2 - 1
        out["centre_distance"] = 2 * 1.0 * 1e6 / (1e6 + 1.0 - z * (1e6 - 1.0))
    out["reversed_z"] = depth_mod.reversed_z(w.ctx)

    # 3. Depth of field: focused on a near ship, a far one blurs; focused on the far one, the near one does.
    ships = [(-3.0, 0.0, -30.0), (150.0, 30.0, -400.0)]  # the far one clear of the near one on screen

    def sharpness(img: np.ndarray, box: tuple[int, int, int, int]) -> float:
        x0, y0, x1, y1 = box
        g = img[y0:y1, x0:x1].mean(axis=2)
        return float(np.abs(np.diff(g, axis=0)).mean() + np.abs(np.diff(g, axis=1)).mean())

    view = look_view((0, 0, 0), (0, 0, -1), 60.0, rsize, near=1.0, far=1e6)

    def box_of(p, half):  # type: ignore[no-untyped-def]
        sx, sy, _ = view.project(p)
        return (max(0, int(sx - half)), max(0, int(sy - half)), int(sx + half), int(sy + half))

    near_box, far_box = box_of(ships[0], 60), box_of(ships[1], 16)
    cfg.depth_of_field, cfg.motion_blur = False, False
    frame((0, 0, 0), (0, 0, -1), ship_at=ships, shot_focus=30.0)
    sharp = _ldr(w)
    cfg.depth_of_field = True
    frame((0, 0, 0), (0, 0, -1), ship_at=ships, shot_focus=30.0)
    near_focus = _ldr(w)
    frame((0, 0, 0), (0, 0, -1), ship_at=ships, shot_focus=400.0)
    far_focus = _ldr(w)
    out["dof_far_ratio_near_focus"] = sharpness(near_focus, far_box) / max(1e-9, sharpness(sharp, far_box))
    out["dof_near_ratio_near_focus"] = sharpness(near_focus, near_box) / max(1e-9, sharpness(sharp, near_box))
    out["dof_near_ratio_far_focus"] = sharpness(far_focus, near_box) / max(1e-9, sharpness(sharp, near_box))
    out["aperture"] = CINE_APERTURE

    # 4. Motion blur: a camera turning 4 degrees a frame smears the image; a still one doesn't.
    cfg.depth_of_field = False
    cfg.motion_blur = True
    still = []
    for _ in range(2):
        frame((0, 0, 0), (0, 0, -1), ship_at=[(0.0, 0.0, -30.0)], shot_focus=30.0)
        still.append(_ldr(w))
    out["motion_still_diff"] = float(np.abs(still[1] - still[0]).mean())
    turning = []
    for k in range(3):
        a = math.radians(4.0 * k)
        frame((0, 0, 0), (math.sin(a), 0, -math.cos(a)), ship_at=[(0.0, 0.0, -30.0)], shot_focus=30.0)
        turning.append(_ldr(w))
    cfg.motion_blur = False
    a = math.radians(8.0)
    frame((0, 0, 0), (math.sin(a), 0, -math.cos(a)), ship_at=[(0.0, 0.0, -30.0)], shot_focus=30.0)
    unblurred = _ldr(w)

    def hsharp(img: np.ndarray) -> float:
        g = img.mean(axis=2)
        return float(np.abs(np.diff(g, axis=1)).mean())

    out["motion_blur_ratio"] = hsharp(turning[-1]) / max(1e-9, hsharp(unblurred))

    # 5. Letterbox: black bars at the top and bottom of the picture, only when asked.
    frame((0, 0, 0), (0, 0, -1), star=(1500.0, 600.0, -9000.0), letterbox=True)
    img = _ldr(w)
    out["letterbox_top"] = float(img[:8].max())
    out["letterbox_middle"] = float(img[img.shape[0] // 2 - 4:img.shape[0] // 2 + 4].mean())
    frame((0, 0, 0), (0, 0, -1), star=(1500.0, 600.0, -9000.0))
    out["no_letterbox_top"] = float(_ldr(w)[:8].mean())

    # 6. The dramatic sky: a bright, warm galactic core, dark space off the band, and more nebulae.
    frame((0, 0, 0), (0, 0, -1))
    lay = sky_layout(17, True)

    def patch(direction) -> np.ndarray:  # type: ignore[no-untyped-def]
        """The mean colour of the sky within about 17 degrees of a direction."""
        d = np.array(direction)
        total, weight = np.zeros(3), 0.0
        n = r.sky_cube.size[0]
        c = (np.arange(n) + 0.5) / n * 2 - 1
        for face, (forward, right, up) in enumerate(r._CUBE_FACES):
            rays = np.array(forward) + c[None, :, None] * np.array(right) + c[:, None, None] * np.array(up)
            near = rays @ d / np.linalg.norm(rays, axis=2) > 0.956
            colour = np.frombuffer(r.sky_cube.read(face), dtype=np.float16).reshape(n, n, 3).astype(np.float64)
            total += colour[near].sum(axis=0)
            weight += near.sum()
        return total / weight

    core = patch(lay["centre"])
    out["sky_core"], out["sky_core_colour"] = float(core.mean()), core.tolist()
    out["sky_off_band"] = float(patch(tuple(-c for c in lay["pole"])).mean())
    out["sky_cinematic_face"] = r.sky_cube.size[0]
    out["nebulae_dramatic"] = len(sky_layout(17, True)["nebulae"])
    out["nebulae_plain"] = len(sky_layout(17)["nebulae"])

    print(json.dumps(out))
    sys.stdout.flush()
    app.shutdown()


if __name__ == "__main__":
    main()
