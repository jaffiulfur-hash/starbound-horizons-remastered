"""GPU check of the planet shape port, run in a subprocess by ``test_planet_shape.py`` (it needs a display).

Bakes the planet maps' height and albedo on the GPU for one world of each kind and evaluates
``sim.planet.shape`` at the same texel centres. Prints one JSON object with the differences.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np


def octa_decode(uv: np.ndarray) -> np.ndarray:
    p = uv * 2.0 - 1.0
    n = np.stack([p[:, 0], 1.0 - np.abs(p[:, 0]) - np.abs(p[:, 1]), p[:, 1]], axis=1)
    t = np.maximum(-n[:, 1], 0.0)
    n[:, 0] += np.where(n[:, 0] >= 0.0, -t, t)
    n[:, 2] += np.where(n[:, 2] >= 0.0, -t, t)
    return n / np.linalg.norm(n, axis=1, keepdims=True)


def main() -> None:
    import moderngl

    from starbound_remastered import smoke
    from starbound_remastered.gfx import bake, planetmaps
    from starbound_remastered.gfx.renderer import set_uniform
    from starbound_remastered.sim.planet import params as pparams, shape
    from starbound_remastered.sim.universe.planets import AU_PX, generate_profile

    app = smoke._make_app(Path(tempfile.mkdtemp()) / "data", (320, 240), {"msaa": 0, "render_scale": 1.0})
    ctx = app.window.renderer.ctx
    prog = ctx.program(vertex_shader=bake.BAKE_VS, fragment_shader=planetmaps.PLANET_BAKE_FS)
    vao = ctx.vertex_array(prog, [])
    size = 128
    out: dict = {}
    found: dict[int, tuple] = {}
    for seed in range(1, 4000):
        star = "MKGFAB"[seed % 6]
        prof = generate_profile(seed * 7919, 6.0e6, ("small", "medium", "large")[seed % 3], star,
                                AU_PX * (0.05 + (seed % 23) * 0.15))
        if prof.planet_type == "gaseous":
            continue
        p = pparams.planet_params(prof, seed)
        if p["kind"] not in found:
            found[p["kind"]] = (p, p["atmo_strength"] <= 0.0)
        if len(found) == 5:
            break
    # Kinds the sampled orbits didn't produce: the same parameters with the kind (and sea) changed, so every
    # branch of the shader is compared.
    base = next(iter(found.values()))[0]
    for kind, water in ((1, 0.3), (2, 0.58), (3, 0.0)):
        if kind not in found:
            found[kind] = ({**base, "kind": kind, "water": water, "seed": base["seed"] + kind * 1.37}, kind == 3)
    for kind, (p, airless) in sorted(found.items()):
        albedo = ctx.texture((size, size), 4, dtype="f4")
        height = ctx.texture((size, size), 2, dtype="f4")
        fbo = ctx.framebuffer(color_attachments=[albedo, height])
        fbo.use()
        ctx.viewport = (0, 0, size, size)
        ctx.disable(moderngl.BLEND | moderngl.DEPTH_TEST | moderngl.CULL_FACE)
        octaves = planetmaps.octaves_for(size)
        set_uniform(prog, "u_size", float(size))
        set_uniform(prog, "u_kind", int(p["kind"]))
        for i in range(4):
            set_uniform(prog, f"u_c{i}", p["colors"][i])
        set_uniform(prog, "u_seed", float(p["seed"]))
        set_uniform(prog, "u_water", float(p["water"]))
        set_uniform(prog, "u_airless", 1.0 if airless else 0.0)
        set_uniform(prog, "u_octaves", octaves)
        vao.render(moderngl.TRIANGLES, vertices=3)
        a = np.frombuffer(albedo.read(), dtype="f4").reshape(size, size, 4)
        h = np.frombuffer(height.read(), dtype="f4").reshape(size, size, 2)
        ys, xs = np.mgrid[0:size, 0:size]
        uv = np.stack([(xs.ravel() + 0.5) / size, (ys.ravel() + 0.5) / size], axis=1)
        d = octa_decode(uv)
        cpu = shape.evaluate(d, p, airless, octaves)
        dh = np.abs(cpu.h - h[..., 0].ravel())
        da = np.abs(np.sqrt(cpu.albedo) - a[..., :3].reshape(-1, 3)).max(axis=1)
        dg = np.abs(cpu.glow - h[..., 1].ravel())
        out[str(kind)] = {"h_median": float(np.median(dh)), "h_p99": float(np.percentile(dh, 99)),
                          "albedo_median": float(np.median(da)), "albedo_p99": float(np.percentile(da, 99)),
                          "glow_p99": float(np.percentile(dg, 99)), "h_range": float(np.ptp(cpu.h))}
        fbo.release()
        albedo.release()
        height.release()
    print(json.dumps(out))


if __name__ == "__main__":
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    main()
