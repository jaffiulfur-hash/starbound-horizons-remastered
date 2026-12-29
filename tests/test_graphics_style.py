"""The stylised-realism lighting: wrapped diffuse, coloured shade, a cool rim, soft highlights, the grade."""

from __future__ import annotations

import math
import struct

import pytest

from starbound_remastered.gfx import renderer, shaders


# --- Parameters --------------------------------------------------------------------------------------------
def test_every_lit_program_has_a_style() -> None:
    assert set(renderer.STYLE) == {"mesh", "rock", "planet", "terrain"}
    for wrap, rim in renderer.STYLE.values():
        assert 0.0 <= wrap <= 0.4 and 0.0 <= rim <= 1.0
    # Planets stay close to physical: a hard-ish terminator and almost no rim (the atmosphere draws the limb).
    assert renderer.STYLE["planet"][0] < renderer.STYLE["mesh"][0]
    assert renderer.STYLE["planet"][1] < 0.25
    # Ground seen at grazing angles must not glow.
    assert renderer.STYLE["terrain"][1] == 0.0


def test_rim_is_cool_in_space_and_follows_the_sky_on_a_planet() -> None:
    space = renderer.rim_color(renderer.SPACE_SKY)
    assert space[2] > space[1] > space[0] > 0.0                    # blue
    assert max(space) < 0.2                                        # a hint, not a halo
    dusty = renderer.rim_color((0.20, 0.12, 0.05))                 # orange sky
    assert dusty[0] / dusty[2] > space[0] / space[2]               # pulled towards the sky's hue
    assert max(dusty) > max(space)                                 # brighter under a bright sky


def test_reflections_and_relief_are_cheaper_on_low() -> None:
    assert renderer.ENV_REFLECT["low"] == 0.0 and renderer.ROCK_BUMP["low"] == 0.0
    for table in (renderer.ENV_REFLECT, renderer.ROCK_BUMP):
        assert table["ultra"] >= table["high"] >= table["medium"] >= table["low"]


def test_shaders_declare_the_style_inputs() -> None:
    for name in ("u_rim_color", "u_wrap", "u_paint"):
        assert name in shaders.LIGHTING
    assert "u_env_cube" in shaders.MESH_FS and "u_env" in shaders.MESH_FS
    assert "u_bump" in shaders.ROCK_FS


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


# One pixel per sample: the normal swings from facing the light (x = 0) to facing away (x = N - 1), in the
# plane the light and the eye share. The eye looks straight down -z at the origin; the light comes from +x.
PROBE_FS = """
#version 330 core
""" + shaders.LIGHTING + """
uniform float u_count;
uniform float u_rough;
uniform float u_metal;
uniform int u_mode;   // 0: sweep the normal from the light to away from it; 1: sweep from the eye to edge-on
out vec4 f_color;
void main() {
    float t = (floor(gl_FragCoord.x) + 0.5) / u_count;
    vec3 n;
    if (u_mode == 0) {
        float a = t * 3.14159;
        n = vec3(cos(a), 0.0, sin(a));
    } else {
        float a = t * 1.5707;
        n = vec3(0.0, sin(a), cos(a));
    }
    f_color = vec4(shade(vec3(0.5), normalize(n), vec3(0.0), u_metal, u_rough, vec3(0.0)), 1.0);
}
"""

PROBE_VS = """
#version 330 core
void main() {
    vec2 p = vec2((gl_VertexID << 1) & 2, gl_VertexID & 2) * 2.0 - 1.0;
    gl_Position = vec4(p, 0.0, 1.0);
}
"""


def _probe(ctx, mode: int = 0, count: int = 64, paint: float = 1.0, wrap: float = 0.2,  # type: ignore[no-untyped-def]
           rim=(0.03, 0.05, 0.09), rough: float = 0.6, metal: float = 0.0, light=(1.0, 0.0, 0.0),
           light_color=(3.0, 3.0, 3.0)) -> list[tuple[float, float, float]]:
    prog = ctx.program(vertex_shader=PROBE_VS, fragment_shader=PROBE_FS)
    values = {"u_light_dir": light, "u_light_color": light_color, "u_sky_color": (0.02, 0.024, 0.04),
              "u_ground_color": (0.006, 0.006, 0.01), "u_eye": (0.0, 0.0, 5.0), "u_rim_color": rim,
              "u_wrap": wrap, "u_paint": paint, "u_count": float(count), "u_rough": rough, "u_metal": metal,
              "u_mode": mode}
    for name, value in values.items():
        try:
            prog[name].value = value
        except KeyError:
            pass
    tex = ctx.texture((count, 1), 3, dtype="f4")
    fbo = ctx.framebuffer(color_attachments=[tex])
    fbo.use()
    ctx.vertex_array(prog, []).render(vertices=3)
    raw = struct.unpack(f"{count * 3}f", fbo.read(components=3, dtype="f4"))
    for obj in (fbo, tex, prog):
        obj.release()
    return [raw[i:i + 3] for i in range(0, len(raw), 3)]


def _lum(px) -> float:  # type: ignore[no-untyped-def]
    return 0.2126 * px[0] + 0.7152 * px[1] + 0.0722 * px[2]


def test_light_falls_off_smoothly_without_reversing(ctx) -> None:  # type: ignore[no-untyped-def]
    row = _probe(ctx, rim=(0.0, 0.0, 0.0))
    lum = [_lum(px) for px in row]
    assert all(math.isfinite(v) and v >= 0 for v in lum)
    # The painted bands only bunch the tones: brightness never rises as the surface turns from the light
    # (beyond the sliver the specular lobe adds where the half-vector passes).
    for a, b in zip(lum, lum[1:]):
        assert b <= a * 1.02 + 1e-4
    assert lum[0] > 20 * lum[-1]


def test_wrap_carries_light_past_the_terminator(ctx) -> None:  # type: ignore[no-untyped-def]
    count = 64
    just_past = int(count * 0.56)  # normal a little beyond 90 degrees from the light
    hard = _probe(ctx, count=count, wrap=0.0, paint=0.0, rim=(0.0, 0.0, 0.0))
    soft = _probe(ctx, count=count, wrap=0.3, paint=0.0, rim=(0.0, 0.0, 0.0))
    assert _lum(soft[just_past]) > 2 * _lum(hard[just_past])


def test_shade_side_is_coloured_not_black(ctx) -> None:  # type: ignore[no-untyped-def]
    flat = _probe(ctx, paint=0.0, rim=(0.0, 0.0, 0.0))[-2]
    styled = _probe(ctx, paint=1.0)[-2]
    assert _lum(styled) > 1.3 * _lum(flat)
    assert styled[2] > styled[0]  # the fill is cool


def test_rim_lights_the_silhouette(ctx) -> None:  # type: ignore[no-untyped-def]
    # The light comes from straight behind the camera, so without a rim the edge-on normal is unlit.
    row = _probe(ctx, mode=1, light=(0.0, 0.0, 1.0), wrap=0.0)
    plain = _probe(ctx, mode=1, light=(0.0, 0.0, 1.0), wrap=0.0, rim=(0.0, 0.0, 0.0))
    assert row[-1][2] > plain[-1][2] + 0.02
    # Facing the viewer the rim adds nothing.
    assert abs(_lum(row[0]) - _lum(plain[0])) < 1e-3


def test_glossy_highlights_roll_off(ctx) -> None:  # type: ignore[no-untyped-def]
    # Light and eye both along +z: the facing pixel sits in the mirror highlight.
    row = _probe(ctx, mode=1, light=(0.0, 0.0, 1.0), rough=0.04, metal=1.0, light_color=(4.0, 4.0, 4.0))
    peak = max(max(px) for px in row)
    assert math.isfinite(peak)
    # Unclamped GGX at this roughness peaks near a thousand times the light; the roll-off keeps it a bright
    # glint under about 17x.
    assert 2.0 < peak < 17.0 * 4.0 + 1.0


def test_grade_keeps_black_dark_and_cool(ctx) -> None:  # type: ignore[no-untyped-def]
    prog = ctx.program(vertex_shader=shaders.FULLSCREEN_VS, fragment_shader=shaders.POST_FS)
    black = ctx.texture((4, 4), 3, data=bytes(4 * 4 * 3 * 4), dtype="f4")  # zeros: a new texture is undefined
    for unit, name in enumerate(("u_scene", "u_bloom", "u_flare_tex")):
        black.use(unit)
        prog[name].value = unit
    for name, value in (("u_bloom_strength", 0.0), ("u_exposure", 1.0), ("u_grade", 1.0), ("u_aspect", (1.0, 1.0)),
                        ("u_flare", 0.0), ("u_aberration", 0.0), ("u_blur", 0.0), ("u_fade", 0.0),
                        ("u_flash", (0.0, 0.0, 0.0)), ("u_time", 0.0)):
        try:
            prog[name].value = value
        except KeyError:
            pass
    out = ctx.texture((8, 8), 3, dtype="f4")
    fbo = ctx.framebuffer(color_attachments=[out])
    fbo.use()
    ctx.vertex_array(prog, []).render(vertices=3)
    raw = struct.unpack("192f", fbo.read(components=3, dtype="f4"))
    centre = raw[(4 * 8 + 4) * 3:(4 * 8 + 4) * 3 + 3]
    for obj in (fbo, out, black, prog):
        obj.release()
    # sRGB output: lifted a hair (a painted night, not a void) but well short of grey, and bluish.
    assert max(centre) < 26 / 255
    assert centre[2] > centre[0]
