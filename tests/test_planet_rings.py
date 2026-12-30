"""The rings of procedural gas giants: one definition for the galaxy view and six-axis flight, and the
shadows the rings and their planet cast on each other in the galaxy view."""

from __future__ import annotations

import math
import struct

import pytest

from starbound_remastered.gfx import mathx, shaders
from starbound_remastered.sim.planet import rings
from starbound_remastered.sim.planet import system as planet_system
from starbound_remastered.sim.sol.bodies import BY_ID
from starbound_remastered.sim.world import SpaceWorld


# --- The definition ---------------------------------------------------------------------------------------
def test_the_design_is_the_seeds_and_spans_the_same_radii_as_the_galaxy_view() -> None:
    a, b = rings.design(77, 6.0e7), rings.design(77, 6.0e7)
    assert a == b and rings.design(78, 6.0e7).bands == a.bands  # the seed picks the colours, not the bands
    assert (a.inner, a.outer) == pytest.approx(rings.span(6.0e7))
    assert rings.span(6.0e7) == pytest.approx((8.1e7, 13.5e7))
    assert all(lo < hi for lo, hi, _, _ in a.bands)
    assert all(x[1] == pytest.approx(y[0]) for x, y in zip(a.bands, a.bands[1:]))  # no holes between bands
    assert all(0.0 < c <= 1.0 for c in a.color)
    assert rings.palette(77) in rings.PALETTES and rings.palette(77) == rings.palette(77)


def test_the_bands_have_the_shaders_gaps_and_edges() -> None:
    r = rings.design(5, 1.0)
    inner, outer = rings.span(1.0)

    def depth(t: float) -> float:
        return r.optical_depth(inner + (outer - inner) * t)

    dense = depth(0.45)
    assert dense == pytest.approx(-math.log(1.0 - rings.MEAN_OPACITY), rel=0.05)
    assert depth(rings.GAP) < 0.25 * dense  # the wide gap is nearly empty
    assert 0.5 * dense < depth(rings.MINOR_GAP) < 0.9 * dense  # the fainter one only thins
    assert depth(0.01) < 0.3 * dense and depth(0.99) < 0.3 * dense  # both edges fade
    assert r.optical_depth(inner * 0.99) == 0.0 and r.optical_depth(outer * 1.01) == 0.0
    assert rings.profile(-0.1) == rings.profile(1.1) == 0.0


def test_the_shader_and_the_design_agree_on_where_the_gaps_are() -> None:
    """``RING_PROFILE`` (GLSL) and ``sim.planet.rings`` describe the same rings; the numbers live in both."""
    src = shaders.RING_PROFILE
    assert f"abs(t - {rings.GAP})" in src and f"abs(t - {rings.MINOR_GAP:.1f})" in src
    assert f"smoothstep(0.0, {rings.EDGE_IN}, t)" in src and f"smoothstep(1.0, {rings.EDGE_OUT}, t)" in src
    assert shaders.RING_PROFILE in shaders.DISC_FS and shaders.RING_PROFILE in shaders.PLANET_FS


# --- Six-axis flight --------------------------------------------------------------------------------------
def ringed_home(max_seed: int = 60):  # type: ignore[no-untyped-def]
    for seed in range(1, max_seed):
        world = SpaceWorld(seed=seed)
        contents = world.system_contents(world.home)
        if any(p.profile is not None and p.profile.has_rings for p in contents.planets):
            return world, contents
    raise AssertionError("no ringed giant in any home system tried")


def test_a_ringed_giant_keeps_its_rings_in_six_axis_flight() -> None:
    world, contents = ringed_home()
    planet_system.register_system(world.home, contents)
    seen = 0
    for planet in contents.planets:
        if planet.profile is None:
            continue
        body = BY_ID[planet_system.gx(planet.id)]
        if planet.profile.has_rings:
            seen += 1
            assert body.rings is not None
            assert (body.rings.inner, body.rings.outer) == pytest.approx(rings.span(planet.radius))
            assert body.rings == rings.design(planet.seed, planet.radius)
        else:
            assert body.rings is None
        for moon in planet.moons:
            if moon.profile is not None:
                assert BY_ID[planet_system.gx(moon.id)].rings is None
    assert seen


# --- The galaxy view's shadows, on a GPU ------------------------------------------------------------------
@pytest.fixture(scope="module")
def ctx():  # type: ignore[no-untyped-def]
    moderngl = pytest.importorskip("moderngl")
    try:
        context = moderngl.create_standalone_context(require=330)
    except Exception as exc:  # noqa: BLE001 - no GPU or driver here
        pytest.skip(f"no OpenGL 3.3 context: {exc}")
    yield context
    context.release()


SIZE = 64


def noise(ctx):  # type: ignore[no-untyped-def]
    """A flat 3D "noise" of 0.6: every ring band the same, so only the shadows vary across the picture."""
    n = shaders.NOISE3D_SIZE
    tex = ctx.texture3d((n, n, n), 1, struct.pack("f", 0.6) * n ** 3, dtype="f4")
    tex.repeat_x = tex.repeat_y = tex.repeat_z = True
    return tex


def pixel(raw: bytes, x: float, y: float) -> tuple[float, float, float, float]:
    """The pixel at clip coordinates (x, y)."""
    col, row = int((x * 0.5 + 0.5) * SIZE), int((y * 0.5 + 0.5) * SIZE)
    return struct.unpack_from("4f", raw, (row * SIZE + col) * 16)


def test_the_planet_shades_its_rings(ctx) -> None:  # type: ignore[no-untyped-def]
    prog = ctx.program(vertex_shader=shaders.RING_VS, fragment_shader=shaders.DISC_FS)
    tex = noise(ctx)
    tex.use(0)
    strip = b"".join(struct.pack("4f", i / 96, -1.0, i / 96, 1.0) for i in range(97))
    vbo = ctx.buffer(strip)
    vao = ctx.vertex_array(prog, [(vbo, "2f", "in_pos")])
    out = ctx.texture((SIZE, SIZE), 4, dtype="f4")
    fbo = ctx.framebuffer(color_attachments=[out])
    # The ring plane turned to face the camera: model z becomes screen y. The star is to the right (+x).
    values = {"u_vp": mathx.to_bytes(mathx.IDENTITY), "u_model": mathx.to_bytes(mathx.rotate_x(math.pi / 2)),
              "u_radius": 0.7, "u_half_width": 0.2, "u_color": (1.0, 1.0, 1.0, 1.0), "u_color2": (1.0, 1.0, 1.0),
              "u_seed": 3.0, "u_light_color": (1.0, 1.0, 1.0), "u_light_dir": (1.0, 0.0, 0.0), "u_noise3d": 0,
              "u_centre": (0.0, 0.0, 0.0), "u_planet_radius": 0.3, "u_normal": (0.0, 0.0, 1.0),
              "u_eye": (0.0, 0.0, 5.0)}

    def draw(**changes):  # type: ignore[no-untyped-def]
        for name, value in {**values, **changes}.items():
            if isinstance(value, bytes):
                prog[name].write(value)
            else:
                prog[name].value = value
        fbo.use()
        fbo.clear(0.0, 0.0, 0.0, 0.0)
        vao.render(ctx.TRIANGLE_STRIP)
        return fbo.read(components=4, dtype="f4")

    raw = draw()
    lit, top, shadow = pixel(raw, 0.7, 0.0), pixel(raw, 0.0, 0.7), pixel(raw, -0.7, 0.0)
    assert lit[3] > 0.1 and shadow[3] == pytest.approx(lit[3])  # the rings are there on both sides
    assert lit[0] > 0.05 and top[0] == pytest.approx(lit[0], rel=0.05)  # beside the planet: in full light
    assert shadow[0] < 0.1 * lit[0]  # behind it: in its shadow
    assert pixel(raw, 0.0, 0.0)[3] == 0.0  # nothing drawn inside the rings
    # The shadow follows the star, and without a planet there is none.
    raw = draw(u_light_dir=(-1.0, 0.0, 0.0))
    assert pixel(raw, 0.7, 0.0)[0] < 0.1 * lit[0] and pixel(raw, -0.7, 0.0)[0] == pytest.approx(lit[0], rel=0.05)
    raw = draw(u_planet_radius=0.0)
    assert pixel(raw, -0.7, 0.0)[0] == pytest.approx(lit[0], rel=0.05)
    # Seen from the side the star doesn't light (the star now behind the plane), the rings are dimmer.
    raw = draw(u_planet_radius=0.0, u_light_dir=(0.3, 0.0, -1.0))
    assert 0.1 * lit[0] < pixel(raw, 0.7, 0.0)[0] < 0.8 * lit[0]
    for obj in (fbo, out, vao, vbo, tex, prog):
        obj.release()
