"""The baked galaxy sky, its point stars, and the animated mining beam."""

from __future__ import annotations

import math
import random
import struct

import pytest

from starbound_remastered.gfx import shaders
from starbound_remastered.gfx.renderer import SKY_FACE, sky_layout, sky_stars
from starbound_remastered.gfx.space import SpaceView


def _length(v) -> float:  # type: ignore[no-untyped-def]
    return math.sqrt(sum(c * c for c in v))


# --- Layout ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("seed", [0, 1, 99, 1234, 4242, 2 ** 31 - 1])
def test_layout_is_deterministic_and_fits_the_shader(seed: int) -> None:
    a, b = sky_layout(seed), sky_layout(seed)
    assert a == b
    assert 1 <= len(a["nebulae"]) <= shaders.SKY_NEBULAE
    assert 1 <= len(a["galaxies"]) <= shaders.SKY_GALAXIES
    assert len(a["hot"]) <= shaders.SKY_HOT_STARS
    assert abs(_length(a["pole"]) - 1) < 1e-6 and abs(_length(a["centre"]) - 1) < 1e-6
    # The galactic centre lies in the galactic plane.
    assert abs(sum(p * c for p, c in zip(a["pole"], a["centre"]))) < 1e-6
    for d, radius, mix in a["nebulae"]:
        assert abs(_length(d) - 1) < 1e-6 and 0 < radius < 1.5 and len(mix) == 4
    for d, size, shape in a["galaxies"]:
        assert abs(_length(d) - 1) < 1e-6 and 0 < size < 0.1 and len(shape) == 4
        # Far galaxies are seen through the clear sky away from the band, not through its dust.
        assert abs(sum(p * c for p, c in zip(a["pole"], d))) >= 0.35


def test_layouts_differ_between_seeds() -> None:
    poles = {tuple(round(c, 6) for c in sky_layout(s)["pole"]) for s in range(20)}
    assert len(poles) == 20


def test_nebulae_lie_near_the_galactic_plane() -> None:
    lats = []
    for seed in range(40):
        lay = sky_layout(seed)
        lats += [abs(sum(p * c for p, c in zip(lay["pole"], d))) for d, _, _ in lay["nebulae"]]
    assert sum(lats) / len(lats) < 0.3


# --- Point stars -------------------------------------------------------------------------------------------
def _stars(seed: int, count: int = 4000) -> list[tuple[float, ...]]:
    data = sky_stars(seed, sky_layout(seed), count)
    assert len(data) == count * 7
    return [tuple(data[i * 7:(i + 1) * 7]) for i in range(count)]


def test_stars_have_a_realistic_magnitude_spread() -> None:
    stars = _stars(4242)
    lums = sorted(max(s[3:6]) for s in stars)
    for s in stars:
        assert abs(_length(s[:3]) - 1) < 1e-4
        assert all(math.isfinite(c) and c >= 0 for c in s[3:])
    # Most stars sit near the faint limit; only a few are bright (counts grow towards faint magnitudes).
    median, top = lums[len(lums) // 2], lums[int(len(lums) * 0.99)]
    assert top > 8 * median
    assert sum(1 for x in lums if x > lums[-1] * 0.25) < len(lums) * 0.03


def test_stars_crowd_towards_the_galactic_band() -> None:
    lay = sky_layout(77)
    stars = _stars(77)
    near = sum(1 for s in stars if abs(sum(p * c for p, c in zip(lay["pole"], s[:3]))) < 0.2)
    # A uniform sky would put ~20% of stars within |latitude| < 0.2 (sin); the band roughly doubles that.
    assert near / len(stars) > 0.35


def test_star_colours_span_temperatures() -> None:
    stars = _stars(5)
    warm = sum(1 for s in stars if s[3] > s[5] * 1.15)
    cool = sum(1 for s in stars if s[5] > s[3] * 1.05)
    assert warm > 100 and cool > 100


def test_larger_sky_only_on_high_quality() -> None:
    assert SKY_FACE["low"] < SKY_FACE["high"] <= SKY_FACE["ultra"]


# --- Mining beam presentation ------------------------------------------------------------------------------
def test_beam_charges_before_firing_and_fades_after() -> None:
    view = SpaceView()
    t = 10.0
    view.update_beam(t, False, 40.0, True)
    assert view._beam_power == 0.0 and view._beam_charge == 0.0
    # Charging: no beam yet for the first frames.
    t += 1 / 60
    view.update_beam(t, True, 40.0, True)
    assert 0 < view._beam_charge < 1 and view._beam_power == 0.0
    for _ in range(30):
        t += 1 / 60
        view.update_beam(t, True, 40.0, True)
    assert view._beam_charge == 1.0 and view._beam_power == 1.0
    # Stopping: the beam fades over a few frames rather than vanishing.
    t += 1 / 60
    view.update_beam(t, False, 40.0, True)
    assert 0.5 < view._beam_power < 1.0
    for _ in range(30):
        t += 1 / 60
        view.update_beam(t, False, 40.0, True)
    assert view._beam_power == 0.0 and view._beam_charge == 0.0


def test_beam_state_survives_time_jumps() -> None:
    view = SpaceView()
    view.update_beam(1000.0, True, 40.0, False)  # first frame after a long time: step is capped
    assert view._beam_charge <= 0.1 / 0.18 + 1e-9
    view.update_beam(5.0, True, 40.0, False)  # a new scene's clock restarted: no negative step
    assert view._beam_charge >= 0


# --- GPU ---------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def ctx():  # type: ignore[no-untyped-def]
    moderngl = pytest.importorskip("moderngl")
    try:
        context = moderngl.create_standalone_context(require=330)
    except Exception as exc:  # noqa: BLE001 - no GPU or driver here
        pytest.skip(f"no OpenGL 3.3 context: {exc}")
    yield context
    context.release()


def _set(prog, name, value) -> None:  # type: ignore[no-untyped-def]
    try:
        member = prog[name]
    except KeyError:
        return
    if isinstance(value, bytes):
        member.write(value)
    else:
        member.value = value


def _vec4s(rows, n: int) -> bytes:  # type: ignore[no-untyped-def]
    flat = [c for row in rows[:n] for c in row]
    flat += [0.0] * (4 * n - len(flat))
    return struct.pack(f"{4 * n}f", *flat)


def _basis(forward):  # type: ignore[no-untyped-def]
    up = (0.0, 1.0, 0.0) if abs(forward[1]) < 0.9 else (1.0, 0.0, 0.0)
    right = (forward[1] * up[2] - forward[2] * up[1], forward[2] * up[0] - forward[0] * up[2],
             forward[0] * up[1] - forward[1] * up[0])
    n = _length(right)
    right = tuple(c / n for c in right)
    up = (right[1] * forward[2] - right[2] * forward[1], right[2] * forward[0] - right[0] * forward[2],
          right[0] * forward[1] - right[1] * forward[0])
    return right, up


def _render_sky(ctx, seed: int, forward, size: int = 96) -> list[tuple[float, float, float]]:  # type: ignore[no-untyped-def]
    prog = ctx.program(vertex_shader=shaders.SKY_VS, fragment_shader=shaders.SKY_FS)
    n = shaders.NOISE3D_SIZE
    noise = ctx.texture3d((n, n, n), 1, random.Random(0x3D5E).randbytes(n * n * n))
    noise.repeat_x = noise.repeat_y = noise.repeat_z = True
    noise.use(7)
    lay = sky_layout(seed)
    right, up = _basis(forward)
    for name, value in (("u_noise3d", 7), ("u_tan", (0.3, 0.3)), ("u_seed", 1.5), ("u_gal_pole", lay["pole"]),
                        ("u_gal_centre", lay["centre"]), ("u_band", lay["band"]), ("u_detail", 1),
                        ("u_texel", (math.pi / 2) / 1024), ("u_neb_a", (0.08, 0.02, 0.06)),
                        ("u_neb_b", (0.01, 0.05, 0.06)), ("u_neb_strength", 1.0), ("u_forward", forward),
                        ("u_right", right), ("u_up", up),
                        ("u_neb", _vec4s([(*d, r) for d, r, _ in lay["nebulae"]], shaders.SKY_NEBULAE)),
                        ("u_neb_mix", _vec4s([m for _, _, m in lay["nebulae"]], shaders.SKY_NEBULAE)),
                        ("u_gal", _vec4s([(*d, r) for d, r, _ in lay["galaxies"]], shaders.SKY_GALAXIES)),
                        ("u_gal_shape", _vec4s([s for _, _, s in lay["galaxies"]], shaders.SKY_GALAXIES)),
                        ("u_hot", _vec4s([(*d, r) for d, r in lay["hot"]], shaders.SKY_HOT_STARS))):
        _set(prog, name, value)
    tex = ctx.texture((size, size), 3, dtype="f4")
    fbo = ctx.framebuffer(color_attachments=[tex])
    fbo.use()
    ctx.vertex_array(prog, []).render(vertices=3)
    raw = struct.unpack(f"{size * size * 3}f", fbo.read(components=3, dtype="f4"))
    for obj in (fbo, tex, noise, prog):
        obj.release()
    return [raw[i:i + 3] for i in range(0, len(raw), 3)]


def test_nebula_glows_where_the_layout_puts_it(ctx) -> None:  # type: ignore[no-untyped-def]
    lay = sky_layout(4242)
    neb_dir = lay["nebulae"][0][0]
    away = tuple(-c for c in lay["pole"])  # straight out of the galactic plane: dark sky
    on = _render_sky(ctx, 4242, neb_dir)
    off = _render_sky(ctx, 4242, away)
    for px in on + off:
        assert all(math.isfinite(c) and c >= 0 for c in px)
    mean_on = sum(sum(px) for px in on) / len(on)
    mean_off = sum(sum(px) for px in off) / len(off)
    assert mean_on > 3 * mean_off
    # Emission nebulae are red-dominant on average (H-alpha), not a grey fog.
    red = sum(px[0] for px in on) / len(on)
    green = sum(px[1] for px in on) / len(on)
    assert red > green


def test_mining_beam_shader_has_a_hot_core(ctx) -> None:  # type: ignore[no-untyped-def]
    prog = ctx.program(vertex_shader=shaders.FX_VS, fragment_shader=shaders.FX_FS)
    _set(prog, "u_vp", struct.pack("16f", *(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1)))
    _set(prog, "u_time", 3.21)
    colour = (0.1, 0.8, 0.7, 4.0 + 60.0 / 1000.0)
    quad = [(-1, -1, 0, 0), (1, -1, 1, 0), (1, 1, 1, 1), (-1, -1, 0, 0), (1, 1, 1, 1), (-1, 1, 0, 1)]
    data = struct.pack("54f", *[v for x, y, u, w in quad for v in (x, y, 0.0, u, w, *colour)])
    vbo = ctx.buffer(data)
    vao = ctx.vertex_array(prog, [(vbo, "3f 2f 4f", "in_pos", "in_uv", "in_color")])
    size = 64
    tex = ctx.texture((size, size), 3, dtype="f4")
    fbo = ctx.framebuffer(color_attachments=[tex])
    fbo.use()
    fbo.clear()
    vao.render()
    raw = struct.unpack(f"{size * size * 3}f", fbo.read(components=3, dtype="f4"))
    column = [raw[(y * size + size // 2) * 3:(y * size + size // 2) * 3 + 3] for y in range(size)]
    centre = max(column, key=lambda px: px[1])
    edge = column[1]
    assert all(math.isfinite(c) for px in column for c in px)
    # Whiter at the core (red comes up towards green), dark at the quad's edge.
    assert centre[0] > 0.5 * centre[1]
    assert sum(edge) < 0.1 * sum(centre)
    for obj in (fbo, tex, vao, vbo, prog):
        obj.release()
