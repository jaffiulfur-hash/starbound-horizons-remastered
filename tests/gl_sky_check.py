"""GPU checks of the astronomical sky, run in a subprocess by ``test_gl_sky.py`` (it needs a display).

Prints one JSON object with the measurements; the test asserts on them.
"""

from __future__ import annotations

import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np


def main() -> None:
    from starbound_remastered import smoke
    from starbound_remastered.gfx.astrosky import CUBE_FACES
    from starbound_remastered.gfx.camera import look_view
    from starbound_remastered.sim import astro, sky

    out: dict = {}
    size = (640, 360)
    app = smoke._make_app(Path(tempfile.mkdtemp()) / "data", size, {"msaa": 0, "render_scale": 1.0, "fov": 60.0,
                                                                   "visual_style": "astronomical"})
    w = app.window
    r = w.renderer
    model = sky.milky_way()

    # 1. The GPU bake equals the numpy model (luminance; the bake's desaturation keeps it).
    spec = sky.SkySpec(("check",), model, sky.SkyStars(np.zeros((0, 3)), np.zeros(0), np.zeros((0, 3))))
    view0 = look_view((0, 0, 0), (1, 0, 0), 60.0, size, near=1.0, far=1e5)
    w.begin_frame()
    r.begin(view0, 0.0, ((0, 1, 0), (0, 0, 0)))
    r.astro_sky(view0, spec, stars=False)
    w.end_frame()
    cube = r.astro.front
    n = cube.size[0]
    rng = np.random.default_rng(7)
    ratios = []
    luma = np.array([0.2126, 0.7152, 0.0722])
    for face, (fwd, right, up) in enumerate(CUBE_FACES):
        data = np.frombuffer(cube.read(face), dtype=np.float16).astype(np.float64).reshape(n, n, 3)
        for _ in range(60):
            i, j = int(rng.integers(n)), int(rng.integers(n))
            x, y = (i + 0.5) / n * 2 - 1, (j + 0.5) / n * 2 - 1
            d = np.array(fwd) + np.array(right) * x + np.array(up) * y
            d /= np.linalg.norm(d)
            gpu = float(data[j, i] @ luma) / sky.SKY_GAIN
            cpu = float(model.luminance(d[None])[0])
            ratios.append(gpu / cpu)
    out["bake_ratio_min"], out["bake_ratio_max"] = min(ratios), max(ratios)

    # 2. Drawn through the cubemap, the sky is where it belongs (not mirrored): the centre pixel looking at
    # asymmetric landmarks matches the model.
    def gal(l_deg: float, b_deg: float) -> tuple:
        return astro.equatorial_to_render(astro.galactic_to_equatorial(
            astro.lonlat_to_vector(math.radians(l_deg), math.radians(b_deg))))

    centre = {}
    for name, (l_deg, b_deg) in {"lmc": (280.5, -32.9), "coalsack": (301.0, -1.0), "sgr_cloud": (8.0, -9.0),
                                 "cygnus_rift": (75.0, 1.0), "aquila": (28.0, 3.0), "pole": (0.0, 89.0)}.items():
        d = gal(l_deg, b_deg)  # none of these is near render up (the ecliptic pole), where look_at degenerates
        view = look_view((0, 0, 0), d, 60.0, size, near=1.0, far=1e5)
        w.begin_frame()
        r.begin(view, 0.0, ((0, 1, 0), (0, 0, 0)))
        r.astro_sky(view, spec, stars=False)
        px = np.frombuffer(w.targets.color.read(), dtype=np.float16).reshape(size[1], size[0], 4)
        got = float(px[size[1] // 2, size[0] // 2, :3].astype(np.float64) @ luma)
        w.end_frame()
        want = float(model.luminance(np.array([d]))[0]) * sky.SKY_GAIN
        centre[name] = got / want
    out["centre_ratio"] = centre

    # 3. A star's sprite carries exactly its flux.
    dark = sky.DiskModel(observer=(0.0, 0.0, 0.0), to_model=sky.GAME_TO_MODEL, unit_m=1.0, j0=0.0, r_cut=1.0, z_h=1.0)
    energies = {}
    for mag in (5.0, 0.0, -6.0):
        one = sky.SkyStars(np.array([[1.0, 0.0, 0.0]]), np.array([astro.flux(mag)]), np.array([sky.colour_of(5772)]))
        spec1 = sky.SkySpec(("star", mag), dark, one)
        w.begin_frame()
        r.begin(view0, 0.0, ((0, 1, 0), (0, 0, 0)))
        r.astro_sky(view0, spec1)
        for _ in range(6):  # a new sky bakes a face a frame; draw until this one shows
            r.astro_sky(view0, spec1)
        px = np.frombuffer(w.targets.color.read(), dtype=np.float16).reshape(size[1], size[0], 4)
        total = float(px[..., :3].astype(np.float64).sum(axis=(0, 1)) @ luma)
        w.end_frame()
        from starbound_remastered.gfx.astrosky import STAR_PX

        scale = sky.star_flux_scale(STAR_PX * max(1.0, size[1] / 1080.0))
        expect = scale * astro.flux(max(mag, sky.BRIGHTEST_DRAWN))
        energies[str(mag)] = total / expect
    out["star_energy_ratio"] = energies

    # 4. Eye adaptation: dark frames open the eye to the range's top; light closes it to 1; outside space
    # (no range) it stays 1.
    def frames(seconds: float, colour: float, rng_: tuple[float, float]) -> float:
        end = time.perf_counter() + seconds
        while time.perf_counter() < end:
            w.begin_frame()
            w.ctx.clear(colour, colour, colour, 1.0)
            w.adapt_range = rng_
            w.end_frame()
            time.sleep(0.01)
        return w.adapted_exposure()

    out["adapt_dark"] = frames(9.0, 0.0, (1.0, sky.ADAPT_MAX))
    out["adapt_light"] = frames(2.5, 0.5, (1.0, sky.ADAPT_MAX))
    out["adapt_none"] = frames(1.0, 0.0, (1.0, 1.0))
    w.config.eye_adaptation = False
    out["adapt_manual_rising"] = frames(1.5, 0.5, (1.0, sky.ADAPT_MAX))
    print(json.dumps(out), flush=True)
    os._exit(0)  # the texture pack's streaming thread would hold the exit


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    main()
